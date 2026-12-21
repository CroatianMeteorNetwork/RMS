""" Partial-plane reads of FF FITS files (FFfits.read(planes=...)) return the same data as a full
    read, and prefetch the file exactly up to the end of the last wanted plane.

    Run with:
        python -m pytest Tests/test_FFPartialRead.py
"""

from __future__ import print_function, division, absolute_import

import itertools
import os

import numpy as np
import pytest
from astropy.io import fits

from RMS.Formats import FFfits
from RMS.Formats.FFStruct import FFStruct, FF_PLANES


# Stand-ins for the advice constants on platforms without posix_fadvise (macOS, Windows)
FADV_RANDOM = getattr(os, 'POSIX_FADV_RANDOM', 1)
FADV_WILLNEED = getattr(os, 'POSIX_FADV_WILLNEED', 3)

ARRAYS = FF_PLANES + ('avepixel16', 'stdpixel16')

# Every non-empty subset of the four planes
PLANE_SETS = [subset for n in range(1, len(FF_PLANES) + 1)
    for subset in itertools.combinations(FF_PLANES, n)]


def makeFF(dtype=np.uint8, full_precision=True, shape=(72, 128)):
    """ Construct an FF structure with sky-like planes, optionally with the 16-bit average and sigma. """

    rng = np.random.default_rng(7)

    ff = FFStruct()
    ff.nrows, ff.ncols = shape
    ff.nbits = 8 if dtype == np.uint8 else 16
    ff.nframes = 256
    ff.first = 0
    ff.camno = 'XX0001'
    ff.fps = 25.0
    ff.starttime = '2026-01-01T00:00:00.000000'

    top = 255 if dtype == np.uint8 else 4095
    sky = np.clip(np.rint(40 + rng.normal(0, 3, shape)), 0, top)
    ff.maxpixel = np.clip(sky + rng.integers(8, 20, shape), 0, top).astype(dtype)
    ff.maxframe = rng.integers(0, 256, shape).astype(np.uint8)
    ff.avepixel = sky.astype(dtype)
    ff.stdpixel = rng.integers(2, 5, shape).astype(dtype)

    if full_precision:
        ff.avepixel16 = (256*sky + rng.integers(-128, 128, shape)).astype(np.uint16)
        ff.stdpixel16 = rng.integers(128, 5*256, shape).astype(np.uint16)
        ff.avegamma = 1.0

    return ff


@pytest.fixture
def fadvise(monkeypatch):
    """ Record the posix_fadvise calls, and make the partial-read path run on platforms without
        posix_fadvise. Returns the list of (offset, length, advice) calls.
    """

    calls = []
    real = getattr(os, 'posix_fadvise', None)

    def recorder(fd, offset, length, advice):
        calls.append((offset, length, advice))
        if real is not None:
            real(fd, offset, length, advice)

    monkeypatch.setattr(os, 'posix_fadvise', recorder, raising=False)
    monkeypatch.setattr(os, 'POSIX_FADV_RANDOM', FADV_RANDOM, raising=False)
    monkeypatch.setattr(os, 'POSIX_FADV_WILLNEED', FADV_WILLNEED, raising=False)
    monkeypatch.setattr(os, 'POSIX_FADV_DONTNEED', getattr(os, 'POSIX_FADV_DONTNEED', 4),
        raising=False)

    return calls


def wantedEnd(file_path, planes, residuals):
    """ Byte after the last HDU a partial read needs, from astropy's own HDU offsets. """

    with fits.open(file_path, memmap=False) as hdulist:
        head = hdulist[0].header

        names = [name.upper() for name in planes]
        if residuals and ('avepixel' in planes) and head.get('AVEFRAC', 0):
            names += list(FFfits.AVERESID_NAMES)
        if residuals and ('stdpixel' in planes) and head.get('STDFRAC', 0):
            names += list(FFfits.STDRESID_NAMES)

        return max(hdu.fileinfo()['datLoc'] + hdu.fileinfo()['datSpan']
            for hdu in hdulist[1:] if hdu.name in names)


@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
@pytest.mark.parametrize('full_precision', [True, False])
@pytest.mark.parametrize('compress', [False, True])
def testPartialReadMatchesFullRead(tmp_path, fadvise, dtype, full_precision, compress):

    # The 8.8 fixed-point planes only exist for 8-bit cameras
    if full_precision and (dtype != np.uint8):
        pytest.skip('no full-precision planes on 16-bit files')

    file_name = 'FF_XX0001_20260101_000000_000_0000000.fits'
    FFfits.write(makeFF(dtype, full_precision), str(tmp_path), file_name, compress=compress)
    file_path = os.path.join(str(tmp_path), file_name)
    file_size = os.path.getsize(file_path)

    full = FFfits.read(str(tmp_path), file_name)
    assert not fadvise, 'a full read takes the plain path'
    for name in ARRAYS:
        expected = full_precision or (name in FF_PLANES)
        assert (getattr(full, name) is not None) == expected, name

    for planes in PLANE_SETS:
        for residuals in (True, False):
            for drop_cache in (False, True):

                del fadvise[:]
                part = FFfits.read(str(tmp_path), file_name, planes=planes, residuals=residuals,
                    drop_cache=drop_cache)
                label = (planes, residuals, drop_cache)

                # Same data, dtype and shape as the full read for what was asked, None otherwise
                wanted = set(planes)
                if residuals and full_precision:
                    wanted |= set(name + '16' for name in ('avepixel', 'stdpixel') if name in planes)

                for name in ARRAYS:
                    got = getattr(part, name)
                    if name not in wanted:
                        assert got is None, (label, name)
                        continue

                    ref = getattr(full, name)
                    assert got.dtype == ref.dtype, (label, name)
                    assert got.shape == ref.shape, (label, name)
                    assert got.tobytes() == ref.tobytes(), (label, name)

                for name in ('nrows', 'ncols', 'nbits', 'nframes', 'first', 'camno', 'fps',
                        'starttime'):
                    assert getattr(part, name) == getattr(full, name), (label, name)

                # Readahead off on the whole file, then prefetches from the start of the file, the
                # last one ending exactly after the last wanted plane (the whole file when
                # compressed)
                assert fadvise[0] == (0, 0, FADV_RANDOM), label
                prefetches = [call for call in fadvise if call[2] == FADV_WILLNEED]
                assert prefetches, label
                assert all(offset == 0 for offset, _, _ in prefetches), label

                end = file_size if compress else wantedEnd(file_path, planes, residuals)
                assert prefetches[-1][1] == end, label

                # The first guess takes every plane to be as large as the first, which holds for
                # 8-bit files. The 16-bit files here have an 8-bit maxframe, so the guess can
                # overshoot there, by less than one plane
                longest = max(length for _, length, _ in prefetches)
                if dtype == np.uint8:
                    assert longest == end, label
                else:
                    assert end <= longest < end + full.maxpixel.nbytes, label


def testPrefetchFallsBackToWholeFile(tmp_path, fadvise):
    """ A file whose layout cannot be walked is prefetched whole, and the read goes on. """

    file_name = 'FF_XX0001_20260101_000000_000_0000000.fits'
    FFfits.write(makeFF(), str(tmp_path), file_name)

    def broken(fd, planes, residuals=True):
        raise ValueError('layout not understood')

    full = FFfits.read(str(tmp_path), file_name)

    original = FFfits._prefetchPlanes
    FFfits._prefetchPlanes = broken
    try:
        part = FFfits.read(str(tmp_path), file_name, planes=('maxpixel',))
    finally:
        FFfits._prefetchPlanes = original

    assert (0, 0, FADV_WILLNEED) in fadvise
    assert part.maxpixel.tobytes() == full.maxpixel.tobytes()
