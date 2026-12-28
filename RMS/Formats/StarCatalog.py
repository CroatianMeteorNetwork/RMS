""" Reading the custom star catalog. """

from __future__ import print_function, division, absolute_import

import hashlib
import json
import os
import zlib
import sys
import tempfile

# Import the requests library for downloading the GMN star catalog
try:
    from urllib.request import urlopen, Request  # Python 3
    from urllib.error import URLError, HTTPError
except ImportError:
    from urllib2 import urlopen, Request  # Python 2
    from urllib2 import URLError, HTTPError

import numpy as np

from RMS.Decorators import memoizeSingle
from RMS.Logger import getLogger
from RMS.Misc import RmsDateTime
from datetime import datetime

# Get the logger from the main module
log = getLogger("rmslogger")


# A download is given up if the server doesn't send anything for this long (s)
DOWNLOAD_TIMEOUT = 60


# Data structure for the GMN catalog (v1 - 18 columns, legacy format)
GMN_CATALOG_DTYPE_V1 = np.dtype([
    ('designation', 'S30'),
    ('ra', 'f8'),
    ('dec', 'f8'),
    ('pmra', 'f8'),
    ('pmdec', 'f8'),
    ('phot_g_mean_mag', 'f4'),
    ('phot_bp_mean_mag', 'f4'),
    ('phot_rp_mean_mag', 'f4'),
    ('classprob_dsc_specmod_star', 'f4'),
    ('classprob_dsc_specmod_binarystar', 'f4'),
    ('spectraltype_esphs', 'S8'),
    ('B', 'f4'),
    ('V', 'f4'),
    ('R', 'f4'),
    ('Ic', 'f4'),
    ('oid', 'i4'),
    ('preferred_name', 'S30'),
    ('Simbad_OType', 'S30')
])

# Data structure for the GMN catalog (v2 - 20 columns, with common_name and bayer_name)
GMN_CATALOG_DTYPE_V2 = np.dtype([
    ('designation', 'S30'),
    ('ra', 'f8'),
    ('dec', 'f8'),
    ('pmra', 'f8'),
    ('pmdec', 'f8'),
    ('phot_g_mean_mag', 'f4'),
    ('phot_bp_mean_mag', 'f4'),
    ('phot_rp_mean_mag', 'f4'),
    ('classprob_dsc_specmod_star', 'f4'),
    ('classprob_dsc_specmod_binarystar', 'f4'),
    ('spectraltype_esphs', 'S8'),
    ('B', 'f4'),
    ('V', 'f4'),
    ('R', 'f4'),
    ('Ic', 'f4'),
    ('oid', 'i4'),
    ('preferred_name', 'S30'),
    ('common_name', 'S30'),
    ('bayer_name', 'S30'),
    ('Simbad_OType', 'S30')
])


# Names of the columns of all known GMN catalog versions
GMN_CATALOG_FIELD_NAMES = set(GMN_CATALOG_DTYPE_V1.names) | set(GMN_CATALOG_DTYPE_V2.names)


class UnsupportedCatalogVersionError(ValueError):
    """ The GMN catalog file is intact, but in a format (number of columns) this reader does not know, e.g. a
        catalog version newer than this RMS version. Such a file is not corrupt and must not be deleted and
        downloaded again, as the same file would come back on every start.
    """


# Errors which mean that this process may not read the catalog file, although the file itself may be fine
#   (e.g. wrong permissions), so it must not be deleted. PermissionError does not exist in Python 2
try:
    CATALOG_ACCESS_ERRORS = (PermissionError,)
except NameError:
    CATALOG_ACCESS_ERRORS = ()


def gmnCatalogDtype(num_columns):
    """ Select the GMN catalog dtype based on the number of columns declared in the header.

    Arguments:
        num_columns: [int] Number of columns declared in the header of the binary catalog.

    Return:
        dtype: [np.dtype] Structured dtype of one catalog row.
    """

    # v1 - the legacy 18-column format
    if num_columns == 18:
        return GMN_CATALOG_DTYPE_V1

    # v2 - the 20-column format with common_name and bayer_name
    if num_columns == 20:
        return GMN_CATALOG_DTYPE_V2

    # Any other number of columns is a format this reader cannot decode
    raise UnsupportedCatalogVersionError("Unsupported GMN star catalog format: {:d} columns declared in the "
        "header (18 expected for v1, 20 for v2)".format(num_columns))


# Faintest magnitude covered by the bundled GMN catalog. Fainter requests need the full
# (LM+12.0) catalog, a ~170 MB download that takes ~500 MB of memory once loaded.
GMN_BUNDLED_LIM_MAG = 9.0


# Percentile of the detections' catalog magnitudes taken as the depth of the detections
DETECTION_DEPTH_PERCENTILE = 95

# Matched catalog stars reach about this far past the 95th percentile of the calibrated detection
# magnitudes (USV001, 300 frames: at most +1.1 mag on 95% of frames in G, +1.3 in a BVRI mix). It is
# also the margin NNalign has always added when inferring the catalog limit from the detections.
DETECTION_DEPTH_MARGIN = 1.0


def detectedStarsLimMag(intensities, mag_lev, mag_lev_stddev):
    """ Catalog limiting magnitude that the detected stars themselves call for.

    Arguments:
        intensities: [array] Integrated intensities of the detected stars (e.g. from CALSTARS).
        mag_lev: [float] Photometric zero point of the platepar.
        mag_lev_stddev: [float] Scatter of the photometric fit.

    Return:
        [float or None] The 95th percentile of the detections' catalog magnitudes plus
            DETECTION_DEPTH_MARGIN, or None if the photometry is not calibrated or nothing was
            detected.
    """

    if (mag_lev == 1.0) or not (mag_lev_stddev > 0):
        return None

    intensities = np.asarray(intensities, dtype=np.float64)
    intensities = intensities[intensities > 0]
    if len(intensities) == 0:
        return None

    est_cat_mags = -2.5*np.log10(intensities) + mag_lev

    return float(np.percentile(est_cat_mags, DETECTION_DEPTH_PERCENTILE) + DETECTION_DEPTH_MARGIN)


def automaticCatalogLimMag(config, lim_mag, detected_lim_mag=None):
    """ Gate a catalog limiting magnitude chosen automatically (a margin added to a configured or
    displayed limit, or the end of a search) at the bundled GMN catalog's depth, unless the
    station is a deep one.

    A station is deep when its detected stars call for a catalog deeper than the bundled one
    (see detectedStarsLimMag), or when the catalog_mag_limit set in its config file plus the
    usual margin is. Deep stations get the requested limit unchanged; the others never pull in
    the full GMN catalog because of a margin alone. Limits for other catalogs, which need no
    download, are returned unchanged.

    Arguments:
        config: [Config instance]
        lim_mag: [float] Automatically chosen limiting magnitude.

    Keyword arguments:
        detected_lim_mag: [float or None] Output of detectedStarsLimMag for the data at hand, or
            None if it is not available.

    Return:
        [float] The limiting magnitude to use.
    """

    if "GMN_StarCatalog".lower() not in config.star_catalog_file.lower():
        return lim_mag

    if lim_mag <= GMN_BUNDLED_LIM_MAG:
        return lim_mag

    configured_deep = (config.catalog_mag_limit_configured + DETECTION_DEPTH_MARGIN) > GMN_BUNDLED_LIM_MAG
    detected_deep = (detected_lim_mag is not None) and (detected_lim_mag > GMN_BUNDLED_LIM_MAG)

    if configured_deep or detected_deep:
        return lim_mag

    return GMN_BUNDLED_LIM_MAG


# Marker introducing the JSON identity block in the GMN catalog header. It sits after the
# column names, inside the padding that every reader skips, so it is invisible to readers
# that predate it.
GMN_METADATA_MAGIC = b'GMNSC-META'


def gmnCatalogMetadata(file_path):
    """ Read the identity block from a GMN catalog header.

    Catalogs built from September 2026 on record which build they are, so a stale local copy
    can be told from a current one. Keys: format_version (the column layout), catalog_version
    (the data, incremented on every rebuild that changes it), build_date, n_stars, lim_mag,
    columns and source.

    Arguments:
        file_path: [str] Path to a GMN catalog binary.

    Return:
        [dict or None] The metadata, or None for builds made before it was added, for a
            header that does not contain it, or if the file or the metadata cannot be read.
    """

    try:
        with open(file_path, 'rb') as fid:
            header_size = int(np.fromfile(fid, dtype=np.uint32, count=1)[0])

            # Guard against a corrupt or absurd header size before allocating
            if not (12 < header_size <= 1024*1024):
                return None

            fid.seek(0)
            header = fid.read(header_size)

    except (IOError, OSError, ValueError, IndexError):
        return None

    pos = header.find(GMN_METADATA_MAGIC)
    if pos < 0:
        return None

    start = pos + len(GMN_METADATA_MAGIC) + 1
    end = header.find(b'\x00', start)
    if end < 0:
        return None

    try:
        metadata = json.loads(header[start:end].decode('utf-8'))

    except (ValueError, UnicodeDecodeError):
        return None

    return metadata if isinstance(metadata, dict) else None


def gmnCatalogContentValid(file_path):
    """ Check a GMN catalog's star records against the content_md5 recorded in its header.

    The records are decompressed and hashed in chunks, so memory use stays small even for the full
    catalog. Builds that predate content_md5 cannot be checked and are accepted. So are builds in a
    format this RMS version does not know: they are not corrupt, and rejecting them would download
    the same file again on every run.

    Arguments:
        file_path: [str] Path to a GMN catalog binary.

    Return:
        [bool] False if the records do not match the recorded checksum or cannot be read.
    """

    expected = (gmnCatalogMetadata(file_path) or {}).get('content_md5')
    if expected is None:
        return True

    try:
        with open(file_path, 'rb') as fid:
            header_size, num_rows, num_columns = (int(x) for x in np.fromfile(fid, dtype=np.uint32, count=3))
            fid.seek(header_size)

            # The checksum covers exactly the declared records
            remaining = num_rows*gmnCatalogDtype(num_columns).itemsize

            decompressor = zlib.decompressobj()
            md5 = hashlib.md5()

            # Read to the end of the compressed stream, as the loading does: a file cut off after its last
            #   record still has all the records, but it cannot be loaded
            while not decompressor.eof:
                compressed = fid.read(1024*1024)
                if not compressed:
                    return False

                records = decompressor.decompress(compressed)
                md5.update(records[:remaining])
                remaining -= len(records[:remaining])

            if remaining > 0:
                return False

    # Not corrupt, only unknown to this RMS version (must come before the ValueError it derives from)
    except UnsupportedCatalogVersionError:
        return True

    except (CORRUPT_CATALOG_ERRORS + (TypeError,)):
        return False

    return md5.hexdigest() == expected


def removeFileSilently(path):
    """ Remove a file, ignoring the error if it does not exist. """
    try:
        os.remove(path)
    except OSError:
        pass


def downloadCatalog(url, dir_path, file_name):
    """ Download a catalog file from a given URL and save it to the specified directory.

    The file is first written to a unique temporary ".part" file in the same directory and only
    moved into its final location once the download has completed (and, when the server reports a
    Content-Length, once the full size has been received). This guarantees that an interrupted
    download can never leave a partial/corrupt catalog at the destination path. The temp name is
    made unique (via tempfile.mkstemp) so concurrent processes downloading the same catalog do not
    clobber each other's temp file.

    Note: if the server reports no Content-Length and closes the connection cleanly but early, the
    truncation cannot be detected here (there is no expected size to check against).
    """

    dest_path = os.path.join(dir_path, file_name)

    # Create a unique temp file in the same directory (so os.replace stays atomic on one filesystem).
    # Close the descriptor immediately and reopen by path below, so an early failure cannot leak the fd.
    tmp_fd, tmp_path = tempfile.mkstemp(prefix=file_name + ".", suffix=".part", dir=dir_path)
    os.close(tmp_fd)

    try:
        response = urlopen(url, timeout=DOWNLOAD_TIMEOUT)
        total_size = int(response.info().get('Content-Length', 0))
        block_size = 1024 * 1024  # 1 MB
        downloaded_size = 0

        with open(tmp_path, 'wb') as f:
            while True:
                data = response.read(block_size)
                if not data:
                    break
                downloaded_size += len(data)
                f.write(data)
                if total_size > 0:
                    print("\rDownloading: {:.2f}%".format(100 * float(downloaded_size) / total_size), end='')
                    sys.stdout.flush()

        # If the server declared the size, make sure the whole file was received
        if (total_size > 0) and (downloaded_size != total_size):
            print()
            log.warning("Incomplete download: received {} of {} bytes.".format(downloaded_size, total_size))
            removeFileSilently(tmp_path)
            return False

        # Check the records against the header checksum before they can replace a working catalog
        if not gmnCatalogContentValid(tmp_path):
            print()
            log.warning("Downloaded catalog failed its checksum - discarded.")
            removeFileSilently(tmp_path)
            return False

        # Atomically move the completed file into place (atomic when on the same filesystem)
        try:
            os.replace(tmp_path, dest_path)
        except AttributeError:
            # Python 2 fallback: os.replace is unavailable, emulate the overwrite
            removeFileSilently(dest_path)
            os.rename(tmp_path, dest_path)

        print(" - Done!")  # Move to the next line after download completes

        return True

    except HTTPError as e:
        log.warning("HTTP Error: {} {}".format(e.code, url))
        removeFileSilently(tmp_path)
        return False

    except URLError as e:
        log.warning("URL Error: {} {}".format(e.reason, url))
        removeFileSilently(tmp_path)
        return False

    except Exception as e:
        # Any other failure (e.g. a connection reset mid-stream) must not leave a partial file
        print()
        log.warning("Error downloading catalog: {}".format(e))
        removeFileSilently(tmp_path)
        return False


# Exceptions raised by loadGMNStarCatalog when the catalog file is truncated or corrupt
# (bad header, failed zlib decompression, buffer smaller than the declared record count, etc.).
CORRUPT_CATALOG_ERRORS = (zlib.error, ValueError, OSError, EOFError, IndexError)


# Full catalogs already checked for staleness in this run. The check, and any re-download it
# triggers, happens at most once per run.
STALENESS_CHECKED = set()


def gmnCatalogVersion(file_path):
    """ Return the catalog_version recorded in a GMN catalog header, or None if there is none. """

    metadata = gmnCatalogMetadata(file_path)
    if metadata is None:
        return None

    try:
        return int(metadata['catalog_version'])

    except (KeyError, TypeError, ValueError):
        return None


def catalogServerInfo(url):
    """ Identify the file currently served at a URL without downloading it.

    Return:
        (server_id, size): [tuple] An identifier built from the HTTP validators (ETag,
            Last-Modified, Content-Length) and the size in bytes, or (None, None) if the server
            cannot be reached.
    """

    try:
        request = Request(url)
        request.get_method = lambda: 'HEAD'
        response = urlopen(request, timeout=30)

        try:
            headers = response.info()
        finally:
            response.close()

    except Exception:
        return None, None

    size = headers.get('Content-Length')
    server_id = "{}|{}|{}".format(headers.get('ETag'), headers.get('Last-Modified'), size)

    return server_id, (int(size) if size else None)


def obtainFullCatalog(full_path, full_url, reference_path):
    """ Download the full catalog if it is missing or an older build than the bundled catalog.

    The bundled LM+9.0 catalog and the downloadable LM+12.0 catalog are built together and share
    a catalog_version, so the bundled copy defines the expected version. A local full catalog
    with no version (built before versioning) or a lower version is stale; a higher one is left
    alone. No version check is made if the bundled catalog itself carries no version.

    The version check, and any download it triggers, is made at most once per run. The download
    replaces the file atomically, so a failed one keeps the old catalog. If the downloaded file
    is still stale, the server has not been updated yet: the file is used, and a marker records
    which server copy was fetched, so that later runs download again only once the server copy
    changes rather than on every start-up.

    Arguments:
        full_path: [str] Path to the local full catalog.
        full_url: [str] URL to download the full catalog from.
        reference_path: [str] Path to the bundled catalog that defines the expected version.
    """

    dir_path, full_name = os.path.split(full_path)

    # Download the full catalog if it is not present yet
    if not os.path.exists(full_path):
        log.info("The full catalog ({}) is being downloaded from the GMN server...".format(full_name))
        server_id, _ = catalogServerInfo(full_url)
        downloaded = downloadCatalog(full_url, dir_path, full_name)

    elif full_path in STALENESS_CHECKED:
        return

    else:
        server_id = None
        downloaded = False

    STALENESS_CHECKED.add(full_path)

    expected_version = gmnCatalogVersion(reference_path)
    if (expected_version is None) or (not os.path.exists(full_path)):
        return

    marker_path = full_path + ".stale"

    def versionStr(version):
        return "unversioned" if version is None else "version {}".format(version)

    def isCurrent(version):
        return (version is not None) and (version >= expected_version)

    local_version = gmnCatalogVersion(full_path)

    # Replace an outdated local copy, unless it is what the server still has
    if (not downloaded) and (not isCurrent(local_version)):

        server_id, server_size = catalogServerInfo(full_url)

        try:
            with open(marker_path) as f:
                marker = json.load(f)
        except (IOError, OSError, ValueError):
            marker = None

        if isinstance(marker, dict) and (marker.get('expected_version') == expected_version) \
                and ((server_id is None) or (server_id == marker.get('server_id'))):

            log.warning("Star catalog '{}' is outdated ({}, expected version {}), but the GMN server has "
                "not been updated since it was last downloaded - using it.".format(
                    full_name, versionStr(local_version), expected_version))
            return

        size_str = "" if server_size is None else " ({:.0f} MB)".format(server_size/1024**2)
        log.info("Star catalog '{}' is outdated ({}, expected version {}) - downloading the current "
            "catalog{} once from the GMN server...".format(
                full_name, versionStr(local_version), expected_version, size_str))

        if not downloadCatalog(full_url, dir_path, full_name):
            log.warning("Could not download the current star catalog - using the outdated one.")
            return

        local_version = gmnCatalogVersion(full_path)
        if isCurrent(local_version):
            log.info("Star catalog '{}' updated to version {}.".format(full_name, local_version))

    if isCurrent(local_version):
        removeFileSilently(marker_path)
        return

    log.warning("The star catalog on the GMN server is outdated ({}, expected version {}). "
        "Using it; it will be downloaded again once the server copy changes.".format(
            versionStr(local_version), expected_version))

    try:
        with open(marker_path, 'w') as f:
            json.dump({'expected_version': expected_version, 'server_id': server_id}, f)
    except (IOError, OSError):
        pass


def loadGMNCatalog(dir_path, use_full_catalog, full_name, full_url, fallback_name, load_kwargs):
    """ Load the GMN star catalog, lazily downloading and repairing the full catalog as needed.

    The full (LM+12.0) catalog is downloaded if it is missing, or replaced if it is an older build
    than the bundled LM+9.0 catalog (see obtainFullCatalog). Integrity is checked lazily:
    the file is simply loaded, and only if the load fails (a truncated/corrupt file, e.g. from an
    interrupted download) is it deleted and downloaded once more. This avoids reading and
    decompressing the catalog twice on every start-up, which matters on worn SD cards. If the full
    catalog still cannot be loaded, the bundled LM+9.0 catalog is used instead.

    Arguments:
        dir_path: [str] Directory holding the catalog files.
        use_full_catalog: [bool] Whether the full (LM+12.0) catalog is required.
        full_name: [str] File name of the full (LM+12.0) catalog.
        full_url: [str] URL to download the full catalog from.
        fallback_name: [str] File name of the catalog to use if the full one is unavailable.
        load_kwargs: [dict] Keyword arguments passed through to loadGMNStarCatalog.

    Return:
        Whatever loadGMNStarCatalog returns for the catalog that was successfully loaded.
    """

    if use_full_catalog:

        full_path = os.path.join(dir_path, full_name)

        # Download the full catalog if it is missing or an outdated build
        obtainFullCatalog(full_path, full_url, os.path.join(dir_path, fallback_name))

        # Try to load the full catalog; repair it once if the load reveals corruption
        if os.path.exists(full_path):

            try:
                return loadGMNStarCatalog(full_path, catalog_file=full_name, **load_kwargs)

            # An unsupported (e.g. newer) catalog version or a file this process may not read is not corrupt,
            #   so keep it and fall back to the bundled catalog
            except (UnsupportedCatalogVersionError,) + CATALOG_ACCESS_ERRORS as e:
                log.warning("Full star catalog '{}' cannot be used ({}), keeping the file.".format(full_name, e))

            except CORRUPT_CATALOG_ERRORS as e:
                log.warning("Full star catalog '{}' is corrupt ({}) - re-downloading.".format(full_name, e))
                removeFileSilently(full_path)

                if downloadCatalog(full_url, dir_path, full_name):
                    try:
                        return loadGMNStarCatalog(full_path, catalog_file=full_name, **load_kwargs)

                    # The downloaded file is intact but cannot be used, keep it
                    except (UnsupportedCatalogVersionError,) + CATALOG_ACCESS_ERRORS as e2:
                        log.warning("Re-downloaded catalog cannot be used ({}), keeping the file.".format(e2))

                    except CORRUPT_CATALOG_ERRORS as e2:
                        log.warning("Re-downloaded catalog still unreadable ({}).".format(e2))
                        removeFileSilently(full_path)

        log.warning("Could not obtain the full catalog, loading '{}' instead.".format(fallback_name))

    # Load the fallback (LM+9.0) catalog
    fallback_path = os.path.join(dir_path, fallback_name)
    return loadGMNStarCatalog(fallback_path, catalog_file=fallback_name, **load_kwargs)

@memoizeSingle
def readBSC(file_path, file_name, years_from_J2000=0):
    """ Import the Bright Star Catalog in a numpy array. 
    
    Arguments:
        file_path: [str] Path to the catalog file.
        file_name: [str] Name of the catalog file.

    Keyword arguments:
        years_from_J2000: [float] Decimal years elapsed from the J2000 epoch (for applying proper motion 
            correction, leave at 0 to read non-corrected coordinates).
    
    Return:
        BSC_data: [ndarray] Array of (RA, dec, mag) parameters for each star in the BSC corrected for
            proper motion, coordinates are in degrees.
    """
    
    bsc_path = os.path.join(file_path, file_name)

    # Check if the BSC file exits
    if not os.path.isfile(bsc_path):
        return False

    with open(os.path.join(file_path, file_name), 'rb') as fid:

        ### Define data types for reading the file
        
        # 32-bit integer
        int_32d = np.dtype('<i4')

        # 8-bit integer
        int_8d = np.dtype('<i2')

        # 32-bit float
        float_32d = np.dtype('<f4')

        # 64-bit float
        float_64d = np.dtype('<f8')

        # 8-bit char
        char_8d = np.dtype('<a2')

        ###

        # Read the header
        star_seq_offset = np.fromfile(fid, dtype=int_32d, count = 1)[0]
        star_first = np.fromfile(fid, dtype=int_32d, count = 1)[0]
        star_num = -np.fromfile(fid, dtype=int_32d, count = 1)[0]
        star_id_status = np.fromfile(fid, dtype=int_32d, count = 1)[0]
        star_proper_motion = np.fromfile(fid, dtype=int_32d, count = 1)[0]
        magnitudes = np.fromfile(fid, dtype=int_32d, count = 1)[0]
        bytes_per_entry = np.fromfile(fid, dtype=int_32d, count = 1)[0]

        # Make an array for storing the star values (RA, dec, mag)
        BSC_data = np.zeros(shape=(star_num, 3), dtype=float_64d)

        # Read entries
        c = 0
        for _ in range(star_num):

            # Read the entry for each star
            catalog_No = np.fromfile(fid, dtype=float_32d, count=1)[0]
            RA = np.fromfile(fid, dtype=float_64d, count=1)[0]
            dec = np.fromfile(fid, dtype=float_64d, count=1)[0]
            spectral = np.fromfile(fid, dtype=char_8d, count=1)[0]
            mag = np.fromfile(fid, dtype=int_8d, count=1)[0].astype(float)/100
            RA_proper = np.fromfile(fid, dtype=float_32d, count=1)[0]
            dec_proper = np.fromfile(fid, dtype=float_32d, count=1)[0]

            # Skip RA/Dec = (zero, zero) entries
            if (RA == 0) and (dec == 0):
                continue

            # print(catalog_No, np.degrees(RA), np.degrees(dec), spectral, mag, RA_proper, dec_proper)

            # Assign data to array and apply the proper motion correction
            BSC_data[c][0] = np.degrees(RA + RA_proper*years_from_J2000)
            BSC_data[c][1] = np.degrees(dec + dec_proper*years_from_J2000)
            BSC_data[c][2] = mag

            c += 1


    # Cut the list to the number of stars actually added
    BSC_data = BSC_data[:c]

    # Sort stars by descending declination
    BSC_data = BSC_data[BSC_data[:,1].argsort()[::-1]]

    return BSC_data



def loadGaiaCatalog(dir_path, file_name, lim_mag=None):
    """ Read star data from the GAIA catalog in the .npy format. 
    
    Arguments:
        dir_path: [str] Path to the directory where the catalog file is located.
        file_name: [str] Name of the catalog file.

    Keyword arguments:
        lim_mag: [float] Faintest magnitude to return. None by default, which will return all stars.

    Return:
        results: [2d ndarray] Rows of (ra, dec, mag), angular values are in degrees.
    """

    file_path = os.path.join(dir_path, file_name)

    # Read the catalog
    results = np.load(str(file_path), allow_pickle=False)


    # Filter by limiting magnitude
    if lim_mag is not None:

        results = results[results[:, 2] <= lim_mag]


    # Sort stars by descending declination
    results = results[results[:,1].argsort()[::-1]]


    return results


@memoizeSingle
def loadGMNStarCatalog(file_path,
                       years_from_J2000=0,
                       lim_mag=None,
                       mag_band_ratios=None,
                       catalog_file='',
                       additional_fields=False
                       ):
    """
    Reads in the GMN Star Catalog from a compressed binary file, applying proper motion correction,
    magnitude limiting, and synthetic magnitude computation. Adjusts the RA/Dec positions to the J2000 epoch.

    Arguments:
        file_path: [str] Path to the binary file.

    Keyword arguments:
        years_from_J2000: [float] Years elapsed since J2000 for proper motion correction (default: No correction added).
        lim_mag: [float] Limiting magnitude for filtering stars (default: None).
        mag_band_ratios: [list] Relative contributions of photometric bands [B, V, R, I]
            to compute synthetic magnitudes (default: None).
        catalog_file: [str] Name of the catalog file (default: ''). Used for caching purposes.
        additional_fields: [str | list | bool]  
            - False (default) - return only the basic three columns (RA, Dec, Mag).  
            - 'all' - include every extra column present in the catalog.  
            - list/tuple of column names - include exactly those extras.  
            In either non-False case the extras are returned in a dict as the 4th value.

    Returns:
        filtered_data: [ndarray] A filtered and corrected catalog contained as a structured NumPy array 
            (currently outputs only: ra, dec, mag)
        mag_band_string: [str] A string describing the magnitude band of the catalog.
        mag_band_ratios: [list] A list of BVRI magnitude band ratios for the given catalog.
        additional_fields: [dict - optional] A dictionary of additional fields requested by the user.
    """

    # Catalog data used for caching
    cache_name = "_catalog_data_{:s}".format(catalog_file.replace(".", "_"))

    # Step 1: Cache the catalog data to avoid repeated decompression
    if not hasattr(loadGMNStarCatalog, cache_name):

        with open(file_path, 'rb') as fid:

            # Read the catalog header
            declared_header_size = int(np.fromfile(fid, dtype=np.uint32, count=1)[0])
            num_rows = int(np.fromfile(fid, dtype=np.uint32, count=1)[0])
            num_columns = int(np.fromfile(fid, dtype=np.uint32, count=1)[0])
            fid.read(declared_header_size - 12)  # Skip column names

            # Select data types based on number of columns (v1=18, v2=20). An unknown number of columns is
            #   only reported as an unsupported version if the data itself is intact (decompresses), a garbled
            #   header of a corrupt file must still be reported as corruption
            try:
                data_types = gmnCatalogDtype(num_columns)
                unsupported_error = None
            except UnsupportedCatalogVersionError as e:
                data_types = None
                unsupported_error = e

            # Read and decompress the catalog data
            compressed_data = fid.read()
            decompressed_data = zlib.decompress(compressed_data)

            # The file is intact, but its format is not supported
            if unsupported_error is not None:
                raise unsupported_error

            catalog_data = np.frombuffer(decompressed_data, dtype=data_types, count=num_rows)

        # Cache the catalog data for future use
        setattr(loadGMNStarCatalog, cache_name, catalog_data)
    
    else:
        catalog_data = getattr(loadGMNStarCatalog, cache_name)


    # Step 2: Compute synthetic magnitudes if required
    #   The catalog has the G magnitude of every star, but not the other bands of all of them, e.g. of very red
    #   giants, which are bright on the cameras. Their magnitude in G is used if they have none of the requested
    #   bands, so that they stay in the catalog
    g_mag = catalog_data['phot_g_mean_mag']
    if mag_band_ratios is not None:

        # Validate band_ratios length - GMN catalog expects 7 bands [B, V, R, I, G, BP, RP]
        if len(mag_band_ratios) != 7:
            # If wrong length, fall back to V band only
            print("Warning: GMN catalog expects 7 band ratios (B,V,R,I,G,BP,RP), "
                  "got {}. Using V band only.".format(len(mag_band_ratios)))
            mag_band_ratios = None

    if mag_band_ratios is not None:
        # Compute synthetic magnitudes by combining fluxes (not magnitudes).
        # The camera integrates photon flux across its bandpass, so the correct
        # combination is: m = -2.5*log10(sum(r_i * 10^(-0.4*m_i)))
        total_ratio = sum(mag_band_ratios)
        rb, rv, rr, ri, rg, rbp, rrp = [x/total_ratio for x in mag_band_ratios]

        band_mags = [
            (rb,  catalog_data['B']),
            (rv,  catalog_data['V']),
            (rr,  catalog_data['R']),
            (ri,  catalog_data['Ic']),
            (rg,  catalog_data['phot_g_mean_mag']),
            (rbp, catalog_data['phot_bp_mean_mag']),
            (rrp, catalog_data['phot_rp_mean_mag']),
        ]

        # Sum weighted fluxes from all bands with nonzero ratios.
        # Skip bands where magnitude is 0.0 (old sentinel for missing data) or NaN,
        # and renormalize the remaining ratios per-star so that missing bands don't
        # artificially brighten or dim the synthetic magnitude.
        total_flux = np.zeros(len(catalog_data), dtype=np.float64)
        valid_ratio_sum = np.zeros(len(catalog_data), dtype=np.float64)

        for ratio, mags in band_mags:
            if ratio > 0:
                valid = np.isfinite(mags) & (mags != 0.0)
                total_flux += np.where(valid, ratio * np.power(10, -0.4 * mags), 0.0)
                valid_ratio_sum += np.where(valid, ratio, 0.0)

        # Renormalize for stars with missing bands
        missing = valid_ratio_sum <= 0
        valid_ratio_sum = np.maximum(valid_ratio_sum, 1e-30)
        total_flux /= valid_ratio_sum

        # Convert combined flux back to magnitude
        total_flux = np.maximum(total_flux, 1e-30)
        synthetic_mag = -2.5 * np.log10(total_flux)
        synthetic_mag[missing] = g_mag[missing]

    else:
        synthetic_mag = np.where(np.isfinite(catalog_data['V']), catalog_data['V'], g_mag)

    # Step 3: Filter stars based on limiting magnitude
    if lim_mag is not None:
        
        # Generate a mask for stars fainter than the limiting magnitude
        mag_mask = synthetic_mag <= lim_mag

        # Apply the magnitude filter
        catalog_data = catalog_data[mag_mask]
        synthetic_mag = synthetic_mag[mag_mask]
        

    # Step 4: Apply proper motion correction
    mas_to_deg = 1/(3.6e6)  # Conversion factor for mas/yr to degrees/year
    
    # GMN catalog is relative to the J2016 epoch (from GAIA DR3)
    time_elapsed = years_from_J2000 - 16

    # Gaia DR3 stores pmra* (pmra already multiplied by cos_dec).
    # Convert it back to true delta RA by dividing by cos_dec before
    # turning mas/yr into degrees.
    cos_dec = np.cos(np.deg2rad(catalog_data['dec']))
    
    # Numerical safety: guard against |cos_dec| so small that 1/cos dec blows up.
    eps = 1e-6
    mask = np.abs(cos_dec) < eps
    cos_dec[mask] = eps
    corrected_ra = catalog_data['ra'] + (catalog_data['pmra']/cos_dec)*time_elapsed*mas_to_deg
    corrected_dec = catalog_data['dec'] + catalog_data['pmdec']*time_elapsed*mas_to_deg
    
    # Ensure RA stays within [0, 360) after proper-motion shift
    corrected_ra = np.mod(corrected_ra, 360.0)

    # Step 5: build core numeric arrays & optional extras dict ----------------
    ra_arr  = corrected_ra.astype(np.float64)
    dec_arr = corrected_dec.astype(np.float64)
    mag_arr = synthetic_mag.astype(np.float32)

    extras_dict = {}

    if additional_fields:
        # Determine which extra columns to keep
        if additional_fields == 'all':
            requested = [n for n in catalog_data.dtype.names
                         if n not in ('ra', 'dec')]
        else:
            requested = list(additional_fields)

        # Filter to only fields that exist in this catalog version (backward compatibility)
        valid = set(catalog_data.dtype.names)
        available = [n for n in requested if n in valid]

        # Warn about requested fields which no GMN catalog version has (e.g. a typo), as they would be
        #   dropped silently. Fields of a newer version missing from an older file are expected and skipped
        unknown = [n for n in requested if n not in GMN_CATALOG_FIELD_NAMES]
        if unknown:
            print("Warning: requested star catalog fields not present in any GMN catalog version: {:s}".format(
                ", ".join(unknown)))

        # Populate dict with available fields only
        for name in available:
            extras_dict[name] = catalog_data[name]

    # Stack core fields for legacy callers
    core_data = np.column_stack((ra_arr, dec_arr, mag_arr))
    # Sort by descending declination
    sort_idx = np.argsort(core_data[:, 1])[::-1]
    core_data = core_data[sort_idx]
    for k in extras_dict:
        extras_dict[k] = extras_dict[k][sort_idx]

    # Step 7: Generate the magnitude band string
    if mag_band_ratios is None:
        mag_band_string = "GMN V band"
    else:
        # Generate the magnitude band string
        bands = ['B', 'V', 'R', 'I', 'G', 'BP', 'RP']
        mag_band_string = "GMN "
        count = 0
        for i, band in enumerate(bands):
            if mag_band_ratios[i] > 0:
                if count > 0:
                    mag_band_string += "+ "
                mag_band_string += "{:.2f}{} ".format(mag_band_ratios[i], band)
                count += 1
        mag_band_string = mag_band_string.strip()

    # Step 8: Return the filtered data, magnitude band string, and band ratios
    # GMN catalog uses 7 bands: B, V, R, I, G, BP, RP - default to V band only
    default_gmn_ratios = [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    if additional_fields:
        return core_data, mag_band_string, tuple(mag_band_ratios or default_gmn_ratios), extras_dict
    else:
        return core_data, mag_band_string, tuple(mag_band_ratios or default_gmn_ratios)


def readStarCatalog(dir_path, file_name, years_from_J2000=0, lim_mag=None,
                   mag_band_ratios=None, additional_fields=None):
    """ Import the star catalog into a numpy array.
    
    Arguments:
        dir_path: [str] Path to the directory where the catalog file is located.
        file_name: [str] Name of the catalog file.

    Keyword arguments:
        years_from_J2000: [float] Decimal years elapsed from the J2000 epoch. Used for proper motion 
            correction.
        lim_mag: [float] Limiting magnitude. Stars fainter than this magnitude will be filtered out. None by
            default.
        mag_band_ratios: [list] A list of relative contributions of every photometric band to the
            final camera-bandpass magnitude. For the GMN catalog, 7 numbers: [B, V, R, I, G, BP, RP].
            Legacy catalogs use only the first 4 elements [B, V, R, I].
        additional_fields: [list | str | None] Extra GMN column names to return, or "all".
            Passed straight through to `loadGMNStarCatalog`. Ignored for other catalog types.
    
    Return:
        If additional_fields is False  
            star_data          : [ndarray]  shape (N,3) - columns (RA, Dec, Mag) in degrees.  
            mag_band_string    : [str]      description of the magnitude band.  
            mag_band_ratios    : [list]     BVRI band ratios used.
        
        If additional_fields is not False  
            star_data          : [ndarray]  shape (N,3) - (RA, Dec, Mag).  
            mag_band_string    : [str]  
            mag_band_ratios    : [list]  
            extras_dict        : [dict]     mapping {column_name: ndarray}.
    """

    # Use the BSC star catalog if BSC is given
    if 'BSC' in file_name:

        # Load all BSC stars
        BSC_data = readBSC(dir_path, file_name, years_from_J2000=years_from_J2000)

        # Filter out stars fainter than the limiting magnitude, if it was given
        if lim_mag is not None:
            BSC_data = BSC_data[BSC_data[:, 2] < lim_mag]

        return BSC_data, 'BSC5 V band', [0.0, 1.0, 0.0, 0.0]


    # Use the GAIA star catalog
    if 'gaia' in file_name.lower():
        return loadGaiaCatalog(dir_path, file_name, lim_mag=lim_mag), 'GAIA G band', [0.45, 0.70, 0.72, 0.50]

    # Use the GMN star catalog
    if "GMN_StarCatalog".lower() in file_name.lower():

        # Define catalog names for the bright and faint stars
        gmn_starcat_lm9 = "GMN_StarCatalog_LM9.0.bin"
        gmn_starcat_lm12 = "GMN_StarCatalog_LM12.0.bin"

        # Ensure mag_band_ratios is a tuple for caching
        if (mag_band_ratios is not None) and isinstance(mag_band_ratios, list):
            mag_band_ratios = tuple(mag_band_ratios)

        # --- make additional_fields hashable so memoizeSingle works ----------
        if (additional_fields is not None) and isinstance(additional_fields, list):
            additional_fields = tuple(additional_fields)

        # URL to the LM+12.0 catalog
        gmn_starcat_lm12_url = "https://globalmeteornetwork.org/projects/gmn_star_catalog/GMN_StarCatalog_LM12.0.bin"

        # The full (LM+12.0) catalog is only needed when stars fainter than the bundled one are requested
        use_full_catalog = (lim_mag is None) or (lim_mag > GMN_BUNDLED_LIM_MAG)

        # Lazily load the catalog: the full catalog is downloaded if missing, and re-downloaded
        # only if a load attempt reveals it is corrupt (e.g. an interrupted download), falling
        # back to the LM+9.0 catalog if it cannot be obtained.
        load_kwargs = dict(
            years_from_J2000=years_from_J2000,
            lim_mag=lim_mag,
            mag_band_ratios=mag_band_ratios,
            additional_fields=additional_fields,
        )

        return loadGMNCatalog(dir_path, use_full_catalog, gmn_starcat_lm12,
                              gmn_starcat_lm12_url, gmn_starcat_lm9, load_kwargs)


    ### Default to loading the SKY2000 catalog ###

    file_path = os.path.join(dir_path, file_name)

    # Check if the star catalog exits
    if not os.path.isfile(file_path):
        return False


    with open(file_path) as f:

        star_data = []

        for line in f:

            line = line.replace('\n', '')

            if not line:
                continue

            # Skip lines which do not begin with a number
            try:
                float(line[0:4])

            except:
                continue


            # Unpack star parameters
            ra, dec, mag_v, mag_bv, mag_r, mag_i = list(map(float, line.split()))


            # Use visual magnitude by default
            mag_spectrum = mag_v

            # Calculate the camera-bandpass magnitude if given
            if mag_band_ratios is not None:

                # Only take the first 4 ratios
                if len(mag_band_ratios) > 4:
                    mag_band_ratios = mag_band_ratios[:4]


                if len(mag_band_ratios) == 4:

                    # If all ratios are zero, use the visual magnitude
                    if sum(mag_band_ratios) == 0:
                        mag_band_ratios = [0, 1.0, 0, 0]
                    
                    # Calculate the B band magnitude
                    mag_b = mag_v + mag_bv

                    rb, rv, rr, ri = mag_band_ratios

                    ratio_sum = sum(mag_band_ratios)

                    # Make sure the ratios are normalized to 1.0
                    rb /= ratio_sum
                    rv /= ratio_sum
                    rr /= ratio_sum
                    ri /= ratio_sum

                    # Calculate the camera-band magnitude by combining fluxes
                    total_flux = 0
                    for ratio, mag in [(rb, mag_b), (rv, mag_v), (rr, mag_r), (ri, mag_i)]:
                        if ratio > 0:
                            total_flux += ratio * 10**(-0.4 * mag)
                    mag_spectrum = -2.5 * np.log10(max(total_flux, 1e-30))


                else:
                    mag_band_ratios = [0, 1.0, 0, 0]


            else:
                mag_band_ratios = [0, 1.0, 0, 0]


            # Skip the star if it fainter then the given limiting magnitude
            if lim_mag is not None:
                if mag_spectrum > lim_mag:
                    continue

            star_data.append([ra, dec, mag_spectrum])


    # Convert the data to a numpy array
    star_data = np.array(star_data).astype(np.float64)

    # Sort stars by descending declination
    star_data = star_data[star_data[:,1].argsort()[::-1]]


    mag_band_string = "Sky2000 {:.2f}B + {:.2f}V + {:.2f}R + {:.2f}I".format(*mag_band_ratios)

    return star_data, mag_band_string, mag_band_ratios




if __name__ == "__main__":

    import RMS.ConfigReader as cr

    # Load the configuration file
    config = cr.parse(".config")

    # Test open the file
    print(readStarCatalog(config.star_catalog_path, config.star_catalog_file, \
        mag_band_ratios=config.star_catalog_band_ratios))
