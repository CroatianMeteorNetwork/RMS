""" Tests for reading the GMN star catalog: the format version from the header, the fields requested by the
    caller, and which load errors make the full catalog be deleted and downloaded again.
"""

from __future__ import print_function, division, absolute_import

import hashlib
import json
import logging
import socket
import struct
import threading
import zlib

import numpy as np
import pytest

import RMS.Formats.StarCatalog as StarCatalog
from RMS.Formats.StarCatalog import gmnCatalogDtype, GMN_CATALOG_DTYPE_V1, GMN_CATALOG_DTYPE_V2


def _writeCatalog(path, num_columns, payload, num_rows=1):
    """ Write a GMN-style catalog file: the header (size, rows, columns, column names) and the payload.

    Arguments:
        path: [str] Path of the file to write.
        num_columns: [int] Number of columns declared in the header.
        payload: [bytes] Data written after the header (the compressed rows of a real catalog).

    Keyword arguments:
        num_rows: [int] Number of rows declared in the header. 1 by default.
    """

    header_size = 64
    with open(path, 'wb') as f:
        f.write(struct.pack('<III', header_size, num_rows, num_columns))
        f.write(b'\0'*(header_size - 12))
        f.write(payload)


def _clearCatalogCache(catalog_file):
    """ Forget the decompressed rows of a catalog, which loadGMNStarCatalog keeps per file name.

    Arguments:
        catalog_file: [str] File name the catalog was loaded with.
    """

    cache_name = "_catalog_data_{:s}".format(catalog_file.replace(".", "_"))
    if hasattr(StarCatalog.loadGMNStarCatalog, cache_name):
        delattr(StarCatalog.loadGMNStarCatalog, cache_name)


def _runLoadGMNCatalog(monkeypatch, tmp_path, full_name, loader_error=None):
    """ Run loadGMNCatalog on a full catalog in tmp_path with the download and the fallback load stubbed.

    Arguments:
        monkeypatch: [pytest fixture]
        tmp_path: [pathlib.Path] Directory of the catalog.
        full_name: [str] File name of the full catalog.

    Keyword arguments:
        loader_error: [Exception or None] If given, raised by every load of the full catalog in place of the
            real reader.

    Return:
        calls: [dict] 'downloads' is the number of download attempts, 'result' the returned value.
    """

    calls = {'downloads': 0}
    real_loader = StarCatalog.loadGMNStarCatalog

    # The full catalog is read by the real reader (or fails as asked), the fallback returns a marker
    def loader(file_path, catalog_file='', **kwargs):
        if catalog_file == 'fallback.bin':
            return 'fallback'
        if loader_error is not None:
            raise loader_error
        return real_loader(file_path, catalog_file=catalog_file, **kwargs)

    # Count the download attempts, which never succeed (no network in the tests)
    def download(url, dir_path, file_name):
        calls['downloads'] += 1
        return False

    monkeypatch.setattr(StarCatalog, 'loadGMNStarCatalog', loader)
    monkeypatch.setattr(StarCatalog, 'downloadCatalog', download)

    try:
        calls['result'] = StarCatalog.loadGMNCatalog(str(tmp_path), True, full_name, 'http://localhost/x',
            'fallback.bin', {})
    finally:
        _clearCatalogCache(full_name)

    return calls


def testGmnCatalogDtypeV1():
    """ 18 declared columns select the legacy v1 layout. """

    assert gmnCatalogDtype(18) is GMN_CATALOG_DTYPE_V1
    assert len(GMN_CATALOG_DTYPE_V1.names) == 18


def testGmnCatalogDtypeV2():
    """ 20 declared columns select the v2 layout with the extra name columns. """

    assert gmnCatalogDtype(20) is GMN_CATALOG_DTYPE_V2
    assert len(GMN_CATALOG_DTYPE_V2.names) == 20


@pytest.mark.parametrize("num_columns", [0, 17, 19, 21, 25])
def testGmnCatalogDtypeUnknownRaises(num_columns):
    """ Any other number of columns is an unknown format and must fail instead of being misread with one of
        the known layouts.
    """

    with pytest.raises(StarCatalog.UnsupportedCatalogVersionError):
        gmnCatalogDtype(num_columns)

    # Callers which catch ValueError still see the error
    assert issubclass(StarCatalog.UnsupportedCatalogVersionError, ValueError)


def testUnknownRequestedFieldWarns(tmp_path, capsys):
    """ A requested field no GMN catalog version has is reported, a v2 field missing from a v1 file is
        skipped quietly, and the known fields are returned.
    """

    # A v1 catalog with two stars
    rows = np.zeros(2, dtype=GMN_CATALOG_DTYPE_V1)
    rows['ra'] = [10.0, 20.0]
    rows['dec'] = [5.0, -5.0]
    rows['V'] = [3.0, 4.0]
    rows['preferred_name'] = [b'Alpha', b'Beta']

    catalog_file = 'test_v1_fields_catalog.bin'
    path = tmp_path/catalog_file
    _writeCatalog(str(path), 18, zlib.compress(rows.tobytes()), num_rows=len(rows))

    try:
        _, _, _, extras = StarCatalog.loadGMNStarCatalog(str(path), years_from_J2000=16,
            catalog_file=catalog_file, additional_fields=('preferred_name', 'common_name', 'prefered_name'))
    finally:
        _clearCatalogCache(catalog_file)

    out = capsys.readouterr().out

    # The misspelled field is named in the warning, the v2-only field of the v1 file is not
    assert 'prefered_name' in out
    assert 'common_name' not in out

    # Only the field the file has is returned (stars sorted by descending declination)
    assert sorted(extras.keys()) == ['preferred_name']
    assert extras['preferred_name'].tolist() == [b'Alpha', b'Beta']


@pytest.mark.parametrize('lim_mag, n_stars', [(None, 3), (8.0, 2)])
def testLimitingMagnitudeIsOptional(tmp_path, lim_mag, n_stars):
    """ All stars are returned without a limiting magnitude (the default), also when the magnitudes are computed
        from the band ratios.

    Arguments:
        tmp_path: [pytest fixture] Temporary directory.
        lim_mag: [float] Limiting magnitude, or None.
        n_stars: [int] Number of stars which should be returned.
    """

    # Three stars of magnitudes 5, 7 and 9 in the G band
    rows = np.zeros(3, dtype=GMN_CATALOG_DTYPE_V1)
    rows['ra'], rows['dec'], rows['phot_g_mean_mag'] = [10, 20, 30], [40, 30, 20], [5, 7, 9]

    path = tmp_path/'lim_mag_catalog.bin'
    _writeCatalog(str(path), 18, zlib.compress(rows.tobytes()), num_rows=3)

    try:
        catalog = StarCatalog.loadGMNStarCatalog(str(path), lim_mag=lim_mag, mag_band_ratios=[0, 0, 0, 0, 1, 0, 0],
                                                 catalog_file=path.name)[0]
    finally:
        _clearCatalogCache(path.name)

    assert len(catalog) == n_stars
    assert np.allclose(catalog[:, 2], [5, 7, 9][:n_stars])


@pytest.mark.parametrize('mag_band_ratios, mags', [
    (None, [5.0, 4.0]),                          # V only
    ((0, 0.5, 0.5, 0, 0, 0, 0), [5.0, 4.0]),     # Mix of V and R
    ((0, 0, 0, 0, 1, 0, 0), [6.0, 4.0]),         # G only
])
def testStarsWithoutTheRequestedBandsAreKept(tmp_path, mag_band_ratios, mags):
    """ A star which has none of the requested bands, e.g. a very red giant, stays in the catalog with its magnitude
        in the G band.

    Arguments:
        tmp_path: [pytest fixture] Temporary directory.
        mag_band_ratios: [tuple] Ratios of the bands, or None.
        mags: [list] Magnitudes of the two stars which should be returned.
    """

    # Two stars, the second one only has the magnitude in the G band
    rows = np.zeros(2, dtype=GMN_CATALOG_DTYPE_V2)
    rows['ra'], rows['dec'], rows['phot_g_mean_mag'] = [10, 20], [40, 30], [6, 4]
    for band in ('B', 'V', 'R', 'Ic', 'phot_bp_mean_mag', 'phot_rp_mean_mag'):
        rows[band] = [5, np.nan]

    path = tmp_path/'missing_bands_catalog.bin'
    _writeCatalog(str(path), 20, zlib.compress(rows.tobytes()), num_rows=2)

    try:
        for lim_mag in (None, 6.5):
            catalog = StarCatalog.loadGMNStarCatalog(str(path), lim_mag=lim_mag, mag_band_ratios=mag_band_ratios,
                                                     catalog_file=path.name)[0]
            assert np.allclose(catalog[:, 2], mags)
    finally:
        _clearCatalogCache(path.name)


def testUnsupportedCatalogVersionIsKept(monkeypatch, tmp_path):
    """ An intact catalog with an unknown number of columns is a newer version: it is kept, not downloaded
        again, and the bundled catalog is used.
    """

    full_name = 'future_version_catalog.bin'
    _writeCatalog(str(tmp_path/full_name), 25, zlib.compress(b'\0'*1000))

    calls = _runLoadGMNCatalog(monkeypatch, tmp_path, full_name)

    assert calls['result'] == 'fallback'
    assert calls['downloads'] == 0
    assert (tmp_path/full_name).exists()


def testCorruptCatalogWithBadHeaderIsRepaired(monkeypatch, tmp_path):
    """ A garbled header with data that does not decompress is corruption: the file is deleted and downloaded
        again.
    """

    full_name = 'corrupt_catalog.bin'
    _writeCatalog(str(tmp_path/full_name), 25, b'not zlib data')

    calls = _runLoadGMNCatalog(monkeypatch, tmp_path, full_name)

    assert calls['result'] == 'fallback'
    assert calls['downloads'] == 1
    assert not (tmp_path/full_name).exists()


def testUnreadableCatalogIsNotDeleted(monkeypatch, tmp_path):
    """ A permission error does not mean that the catalog is corrupt, so the file is kept. """

    full_name = 'no_permission_catalog.bin'
    (tmp_path/full_name).write_bytes(b'data')

    calls = _runLoadGMNCatalog(monkeypatch, tmp_path, full_name,
        loader_error=PermissionError("Permission denied"))

    assert calls['result'] == 'fallback'
    assert calls['downloads'] == 0
    assert (tmp_path/full_name).exists()


@pytest.mark.parametrize("reply", [b'', b'HTTP/1.0 200 OK\r\nContent-Length: 1000\r\n\r\nfirst bytes'])
def testDownloadFromASilentServerIsGivenUp(monkeypatch, tmp_path, reply):
    """ A server which takes the connection and doesn't answer, or stops in the middle of the file, can't block the
        program forever. """

    timeouts, connections = [], []
    urlopen = StarCatalog.urlopen

    def _urlopen(url, timeout=None):
        """ The request with its time limit recorded, and given one if it has none, so the test ends. """
        timeouts.append(timeout)
        return urlopen(url, timeout=5 if timeout is None else timeout)

    def _answer(server):
        """ Send the reply and keep the connection open. """
        connections.append(server.accept()[0])
        connections[0].sendall(reply)

    monkeypatch.setattr(StarCatalog, 'urlopen', _urlopen)
    monkeypatch.setattr(StarCatalog, 'DOWNLOAD_TIMEOUT', 0.5, raising=False)

    server = socket.socket()
    try:
        server.bind(('127.0.0.1', 0))
        server.listen(1)
        threading.Thread(target=_answer, args=(server,), daemon=True).start()
        url = 'http://127.0.0.1:{:d}/catalog.bin'.format(server.getsockname()[1])
        assert StarCatalog.downloadCatalog(url, str(tmp_path), 'catalog.bin') is False
    finally:
        for connection in connections + [server]:
            connection.close()

    # The time limit was used, and nothing is left of the download
    assert timeouts == [0.5]
    assert list(tmp_path.iterdir()) == []


def _versionedCatalog(version, num_columns=20, rows=None, md5=None):
    """ Build the bytes of a one-star GMN catalog with the identity block in its header.

    Arguments:
        version: [int or None] The catalog_version. None leaves the identity block out.

    Keyword arguments:
        num_columns: [int] Number of columns declared in the header.
        rows: [bytes] Uncompressed rows. One empty v2 row by default.
        md5: [str] The recorded content_md5. The correct one by default.

    Return:
        [bytes] Contents of the catalog file.
    """

    rows = b'\0'*GMN_CATALOG_DTYPE_V2.itemsize if rows is None else rows
    header = struct.pack('<III', 1024, 1, num_columns) + b'designation,ra,dec\0'

    if version is not None:
        metadata = {'catalog_version': version, 'content_md5': md5 or hashlib.md5(rows).hexdigest()}
        header += StarCatalog.GMN_METADATA_MAGIC + b'\0' + json.dumps(metadata).encode('utf-8')

    return header.ljust(1024, b'\0') + zlib.compress(rows)


def testGmnCatalogContentValid(tmp_path):
    """ Only a catalog whose rows don't match the recorded checksum, or which is cut off, is rejected. A catalog
        without a checksum, or in a format this RMS version does not know, is not corrupt.
    """

    path = tmp_path/'cat.bin'

    for contents, valid in [(_versionedCatalog(2), True), (_versionedCatalog(None), True),
                            (_versionedCatalog(2, md5='0'*32), False), (_versionedCatalog(3, num_columns=21), True)]:

        path.write_bytes(contents)
        assert StarCatalog.gmnCatalogContentValid(str(path)) is valid

    # Without the last 4 bytes all the rows are still there, but the catalog cannot be loaded
    path.write_bytes(_versionedCatalog(2)[:-4])
    assert StarCatalog.gmnCatalogContentValid(str(path)) is False


@pytest.mark.parametrize("block", [b'', b'[1, 2]', b'{"catalog_version": ', b'\xff\xfe'])
def testUnreadableMetadata(tmp_path, block):
    """ A header without metadata, or with metadata which can't be read, is the same as an old build. """

    path = tmp_path/'cat.bin'
    header = struct.pack('<III', 1024, 1, 20) + (StarCatalog.GMN_METADATA_MAGIC + b'\0' + block if block else b'')
    path.write_bytes(header.ljust(1024, b'\0') + zlib.compress(b'\0'*GMN_CATALOG_DTYPE_V2.itemsize))

    assert StarCatalog.gmnCatalogMetadata(str(path)) is None
    assert StarCatalog.gmnCatalogVersion(str(path)) is None
    assert StarCatalog.gmnCatalogContentValid(str(path)) is True


@pytest.mark.parametrize("local, server, downloads, final", [
    (None, 2, 1, 2),    # Local copy without a version is replaced
    (1, 2, 1, 2),       # Older local copy is replaced
    (2, 2, 0, 2),       # Current copy is kept
    (3, 2, 0, 3),       # Newer copy is kept
    (1, None, 1, None), # Server not updated yet, fetched only once
])
def testOutdatedFullCatalog(monkeypatch, tmp_path, local, server, downloads, final):
    """ The full catalog is downloaded again only if it is older than the bundled one, and an outdated server
        copy is not downloaded again on the next run. The station log says that it is outdated.
    """

    full_path, bundled_path = tmp_path/'full.bin', tmp_path/'bundled.bin'
    full_path.write_bytes(_versionedCatalog(local))
    bundled_path.write_bytes(_versionedCatalog(2))

    calls = []

    def download(url, dir_path, file_name):
        calls.append(url)
        full_path.write_bytes(_versionedCatalog(server))
        return True

    monkeypatch.setattr(StarCatalog, 'downloadCatalog', download)
    monkeypatch.setattr(StarCatalog, 'catalogServerInfo', lambda url: ('server-copy', 1000))

    # Collect the warnings on the RMS logger itself, which may not pass them on to the root logger
    warnings = []
    handler = logging.Handler(level=logging.WARNING)
    handler.emit = lambda record: warnings.append(record.getMessage())
    StarCatalog.log.addHandler(handler)

    # Two runs of RMS
    try:
        for _ in range(2):
            monkeypatch.setattr(StarCatalog, 'STALENESS_CHECKED', set())
            StarCatalog.obtainFullCatalog(str(full_path), 'http://localhost/x', str(bundled_path))
    finally:
        StarCatalog.log.removeHandler(handler)

    assert len(calls) == downloads
    assert StarCatalog.gmnCatalogVersion(str(full_path)) == final

    # Both runs warn about an outdated server copy, and nothing else is a warning
    assert len(warnings) == (2 if server is None else 0)
