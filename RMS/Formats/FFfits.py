

from __future__ import print_function, division, absolute_import

import contextlib
import os

import numpy as np
from astropy.io import fits

from RMS.Formats.FFStruct import FFStruct, FF_PLANES, selectPlanes
import datetime



# Optional per-block photometric provenance cards (RMSP SEI): FF attribute -> FITS keyword
_SEI_CARDS = (('exptime', 'EXPTIME'), ('expmin', 'EXPMIN'), ('expmax', 'EXPMAX'),
              ('again', 'AGAIN'), ('dgain', 'DGAIN'), ('ispdgain', 'ISPDGAIN'),
              ('seistabl', 'SEISTABL'), ('qpmean', 'QPMEAN'), ('qpmax', 'QPMAX'),
              ('wbr', 'WBR'), ('wbb', 'WBB'), ('seinfrm', 'SEINFRM'),
              ('againmin', 'AGAINMIN'), ('againmax', 'AGAINMAX'), ('dgainmin', 'DGAINMIN'),
              ('dgainmax', 'DGAINMAX'), ('ispdgmin', 'ISPDGMIN'), ('ispdgmax', 'ISPDGMAX'),
              ('gainexct', 'GAINEXCT'), ('wbg', 'WBG'), ('trowns', 'TROWNS'), ('vmax', 'VMAX'),
              ('seqfirst', 'SEQFIRST'), ('seqlast', 'SEQLAST'), ('seqlost', 'SEQLOST'))


def filenameToDatetimeStr(file_name, iso8601=False):
    """ Converts FS and FF bin file name to a datetime object.

    Arguments:
        file_name: [str] Name of a FF or FS file.

    Keyword arguments:
        iso8601: [bool] True if the output should be in ISO 8601 format. False by default.

    Return:
        [datetime object] Date and time of the first frame in the FS or FF file.

    """

    # e.g.  FF499_20170626_020520_353_0005120.bin
    # or FF_CA0001_20170626_020520_353_0005120.fits
    # or FS_US9999_20240318_011731_867370_1054720_fieldsum.bin

    file_name = file_name.split('_')

    # Check the number of list elements, and the new fits format has one more underscore
    i = 0
    if len(file_name[0]) == 2:
        i = 1

    date = file_name[i + 1]
    year = int(date[:4])
    month = int(date[4:6])
    day = int(date[6:8])

    time = file_name[i + 2]
    hour = int(time[:2])
    minute = int(time[2:4])
    seconds = int(time[4:6])

    # Determine if the time fraction is in milliseconds or microseconds
    time_fraction_str = file_name[i + 3]
    if len(time_fraction_str) == 3:  # Milliseconds, need to convert to microseconds
        microseconds = int(time_fraction_str) * 1000
    else:  # Assuming microseconds directly
        microseconds = int(time_fraction_str)


    if iso8601:
        dt_str = datetime.datetime(year, month, day, hour, minute, seconds, microseconds).isoformat(timespec='microseconds')

    else:
        dt_str = datetime.datetime(year, month, day, hour, minute, seconds, microseconds).strftime("%Y-%m-%d %H:%M:%S.%f")

    return dt_str



# Names of the optional HDUs carrying the signed sub-ADU residuals of the 8.8 fixed-point average and
# standard deviation, appended after the four legacy planes. The first name is the one written; the
# others are older names still accepted on read (alpha2 test-station files called them *FRAC)
AVERESID_NAMES = ('AVERESID', 'AVEFRAC')
STDRESID_NAMES = ('STDRESID', 'STDFRAC')


# Planes stored RICE_1 tile-compressed when the FF file is written with compression. Measured on
# 720p night FFs: MAXPIXEL, AVEPIXEL and STDPIXEL compress to 0.28-0.43 of their size; MAXFRAME
# (a random frame index wherever nothing moved) and the two residual planes (noise below one code)
# do not compress at all - RICE grows them by 2% and costs as much time as on the others - so they
# stay plain image HDUs
COMPRESSED_PLANES = ('MAXPIXEL', 'AVEPIXEL', 'STDPIXEL')


def imageHDU(data, name, compress=False):
    """ Make the image HDU of one FF plane, RICE_1 tile-compressed (lossless) when compress is set
        and the plane is one that compresses (COMPRESSED_PLANES).
    """

    if compress and (name in COMPRESSED_PLANES):
        return fits.CompImageHDU(data, name=name, compression_type='RICE_1')

    return fits.ImageHDU(data, name=name)


def findExtraHDU(hdulist, names):
    """ Return the data of the first HDU after the four legacy planes whose name is in names, or None. """

    for hdu in hdulist[len(FF_PLANES) + 1:]:
        if hdu.name in names:
            return hdu.data

    return None


def splitAvepixel16(avepixel16):
    """ Split the 8.8 fixed-point average into the two planes stored in the FF file.

    Arguments:
        avepixel16: [2D ndarray uint16] Average in units of 1/256 ADU.

    Return:
        (avepixel, averesid):
            - avepixel: [2D ndarray uint8] The average rounded to whole ADU, i.e. the legacy plane.
            - averesid: [2D ndarray uint8] Signed residual avepixel16 - 256*avepixel, in 1/256 ADU
                and stored as its two's complement byte (equivalently, the low byte of avepixel16).
    """

    avepixel16 = np.asarray(avepixel16)

    avepixel = np.clip((avepixel16.astype(np.uint32) + 128) >> 8, 0, 255).astype(np.uint8)
    averesid = (avepixel16 & 0xFF).astype(np.uint8)

    return avepixel, averesid


def joinAvepixel16(avepixel, averesid):
    """ Reassemble the 8.8 fixed-point average from the planes stored in the FF file, the exact
        inverse of splitAvepixel16.

    Arguments:
        avepixel: [2D ndarray uint8] Average rounded to whole ADU.
        averesid: [2D ndarray uint8] Two's complement byte of the sub-ADU residual.

    Return:
        [2D ndarray uint16] Average in units of 1/256 ADU.
    """

    avepixel16 = (np.asarray(avepixel).astype(np.int32) << 8) \
        + np.asarray(averesid).astype(np.uint8).view(np.int8).astype(np.int32)

    return np.clip(avepixel16, 0, 65535).astype(np.uint16)


# Floor of the 8.8 fixed-point standard deviation: half a code. The legacy 8-bit STDPIXEL plane was
# always floored at 1 (a divide-by-zero guard), and (std16 + 128) >> 8 reproduces that floor exactly
# when std16 >= 128. The floor also makes the split below invertible: once the 8-bit plane reads 1,
# a fractional byte alone could not tell a 0.2 code sigma from a 1.2 code one
STD16_FLOOR = 128


def splitStdpixel16(stdpixel16):
    """ Split the 8.8 fixed-point standard deviation into the two planes stored in the FF file,
        mirroring splitAvepixel16.

    Arguments:
        stdpixel16: [2D ndarray uint16] Standard deviation in units of 1/256 code.

    Return:
        (stdpixel, stdresid):
            - stdpixel: [2D ndarray uint8] The legacy plane: sigma rounded to whole codes, >= 1.
            - stdresid: [2D ndarray uint8] Low byte of stdpixel16 (two's complement of the residual
                stdpixel16 - 256*stdpixel).
    """

    stdpixel16 = np.maximum(np.asarray(stdpixel16).astype(np.uint32), STD16_FLOOR)

    stdpixel = np.clip((stdpixel16 + 128) >> 8, 1, 255).astype(np.uint8)
    stdresid = (stdpixel16 & 0xFF).astype(np.uint8)

    return stdpixel, stdresid


def joinStdpixel16(stdpixel, stdresid):
    """ Reassemble the 8.8 fixed-point standard deviation from the planes stored in the FF file,
        the exact inverse of splitStdpixel16.

    Arguments:
        stdpixel: [2D ndarray uint8] Standard deviation rounded to whole codes.
        stdresid: [2D ndarray uint8] Two's complement byte of the sub-code residual.

    Return:
        [2D ndarray uint16] Standard deviation in units of 1/256 code.
    """

    stdpixel16 = (np.asarray(stdpixel).astype(np.int32) << 8) \
        + np.asarray(stdresid).astype(np.uint8).view(np.int8).astype(np.int32)

    return np.clip(stdpixel16, 0, 65535).astype(np.uint16)



def dropFileCache(file_path):
    """ Ask the kernel to drop the cached pages of a file (POSIX_FADV_DONTNEED). Does nothing where
        posix_fadvise is not available (Windows, macOS) or the call fails.
    """

    if not hasattr(os, 'posix_fadvise'):
        return

    try:
        fd = os.open(file_path, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)

    except OSError:
        pass


# Size of a FITS block: headers and data units are padded to a multiple of it
FITS_BLOCK = 2880


def _prefetchPlanes(fd, planes, residuals=True):
    """ Prefetch an FF file from its start to the end of the last of the given planes
        (POSIX_FADV_WILLNEED), including the residual plane of the average and of the standard
        deviation when residuals is set, the plane they belong to is among those given and the
        file has them.

        The end is found by walking the HDU headers. The walk itself must not cost one disk
        request per header, so after the first plane's header the following HDUs are assumed to be
        as large as the first and that range is prefetched; the next headers are then served from
        the page cache. A final prefetch up to the end actually found covers files whose HDUs
        differ in size. A file with a tile-compressed plane (a binary table, of a size that varies
        from one HDU to the next) is prefetched whole.

    Arguments:
        fd: [int] File descriptor.
        planes: [iterable of str] Names of the wanted planes, out of FF_PLANES.

    Keyword arguments:
        residuals: [bool] Include the residual planes that go with the wanted planes.

    Return:
        [int] Byte after the data of the last wanted HDU, i.e. the number of bytes prefetched.
    """

    file_size = os.fstat(fd).st_size
    willneed = getattr(os, 'POSIX_FADV_WILLNEED', None)

    def prefetch(length):
        length = min(length, file_size)
        if (willneed is not None) and (length > 0):
            os.posix_fadvise(fd, 0, length, willneed)

    # The first read takes the primary header and the header of the first plane in one request
    chunk = os.pread(fd, 4*FITS_BLOCK, 0)

    def readBlock(offset):
        if offset + FITS_BLOCK <= len(chunk):
            return chunk[offset:offset + FITS_BLOCK]
        return os.pread(fd, FITS_BLOCK, offset)

    def readHeader(offset):
        """ Cards of the header at the offset as {keyword: value string}, and the header size. """

        cards = {}
        size = 0
        while True:
            block = readBlock(offset + size)
            if len(block) < FITS_BLOCK:
                raise ValueError('Truncated FITS header')
            size += FITS_BLOCK

            for i in range(0, FITS_BLOCK, 80):
                card = block[i:i + 80].decode('ascii', 'replace')
                key = card[:8].strip()
                if key == 'END':
                    return cards, size
                if card[8:10] == '= ':
                    cards[key] = card[10:].split('/')[0].strip().strip("'").strip()

    def dataSize(cards):
        """ Size of the data unit that follows a header, padded to whole blocks. """

        naxis = int(cards['NAXIS'])
        if naxis == 0:
            return 0
        n_elements = 1
        for i in range(1, naxis + 1):
            n_elements *= int(cards['NAXIS{:d}'.format(i)])
        size = abs(int(cards['BITPIX']))//8*int(cards.get('GCOUNT', 1)) \
            *(int(cards.get('PCOUNT', 0)) + n_elements)
        return -(-size//FITS_BLOCK)*FITS_BLOCK

    # HDU indices of the wanted legacy planes, and for every wanted residual plane (found by name
    # past the legacy planes, known once the primary header is read) the names it may have
    plane_indices = set(i for i, plane in enumerate(FF_PLANES, start=1) if plane in planes)
    extra_names = []

    end = 0
    offset = 0
    hdu_index = 0
    while offset < file_size:

        cards, header_size = readHeader(offset)
        hdu_end = offset + header_size + dataSize(cards)

        if hdu_index == 0:
            if residuals:
                if ('avepixel' in planes) and int(float(cards.get('AVEFRAC', 0) or 0)):
                    extra_names.append(AVERESID_NAMES)
                if ('stdpixel' in planes) and int(float(cards.get('STDFRAC', 0) or 0)):
                    extra_names.append(STDRESID_NAMES)

        # Tile-compressed plane: take the whole file
        elif cards.get('XTENSION') == 'BINTABLE':
            prefetch(file_size)
            return file_size

        if hdu_index in plane_indices:
            plane_indices.discard(hdu_index)
            end = hdu_end

        elif hdu_index > len(FF_PLANES):
            for names in extra_names:
                if cards.get('EXTNAME') in names:
                    extra_names.remove(names)
                    end = hdu_end
                    break

        if not (plane_indices or extra_names):
            break

        # Prefetch up to the last wanted HDU, if all are as large as the first plane and the
        # residual planes directly follow the legacy ones
        if hdu_index == 1:
            n_expected = (len(FF_PLANES) + len(extra_names)) if extra_names else max(plane_indices)
            prefetch(offset + n_expected*(hdu_end - offset))

        offset = hdu_end
        hdu_index += 1

    prefetch(end)

    return end


@contextlib.contextmanager
def _fitsSource(file_path, random_access=False, drop_cache=False, planes=(), residuals=True):
    """ Yield what fits.open should open: the file path, or with random_access a file object
        prepared for reading only the given planes. Its kernel readahead is turned off
        (POSIX_FADV_RANDOM), so that nothing past the wanted planes is read from the disk, and the
        bytes from the start of the file to the end of the last wanted plane are prefetched in one
        go (POSIX_FADV_WILLNEED), so that the many small reads of astropy (every header block and
        every plane) are served from the page cache instead of each being a disk request. On exit
        the file object is closed if astropy did not close it, and with drop_cache the file is
        dropped from the page cache.
    """

    file_obj = None

    try:
        if random_access:
            # Unbuffered, or Python's own read buffer fetches past every header it reads
            file_obj = open(file_path, 'rb', buffering=0)
            fd = file_obj.fileno()
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_RANDOM)
            except OSError:
                pass

            try:
                _prefetchPlanes(fd, planes, residuals)
            except (OSError, ValueError, KeyError):
                # Layout not understood: prefetch the whole file
                try:
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_WILLNEED)
                except (OSError, AttributeError):
                    pass

        yield file_path if file_obj is None else file_obj

    finally:
        if (file_obj is not None) and (not file_obj.closed):
            file_obj.close()

        if drop_cache:
            dropFileCache(file_path)


def read(directory, filename, array=False, full_filename=False, memmap=True, planes=None,
        drop_cache=False, residuals=True):
    """ Read a FF structure from a FITS file. 
    
    Arguments:
        directory: [str] Path to directory containing file
        filename: [str] Name of FF*.fits file (either with FF and extension or without)

    Keyword arguments:
        array: [ndarray] True in order to populate structure's array element (default is False)
        full_filename: [bool] True if full file name is given explicitly, a name which may differ from the
            usual FF*.fits format. False by default.
        memmap: [bool] Open the FITS with memory mapping. True by default.
        planes: [iterable of str] Names of the image planes to load, out of 'maxpixel', 'maxframe',
            'avepixel', 'stdpixel'. None by default, which loads all four. Planes not listed are left
            as None on the structure. Ignored when array is True, as the array needs all planes.
        drop_cache: [bool] Drop the file from the page cache after reading it (POSIX_FADV_DONTNEED),
            for bulk passes over a whole night that will not read the file again. False by default.
        residuals: [bool] Read the AVERESID and STDRESID planes that go with the requested planes,
            to build ff.avepixel16 and ff.stdpixel16. True by default. With False they are left as
            None, which saves reading one more plane per FF for readers of the 8-bit planes only.
    
    Return:
        [ff structure]

    """

    # Make sure the file starts with "FF_"
    if (filename.startswith('FF') and ('.fits' in filename)) or full_filename:
        file_path = os.path.join(directory, filename)
    else:
        file_path = os.path.join(directory, "FF_" + filename + ".fits")

    # Init an empty FF structure
    ff = FFStruct()

    # Resolve which planes to load
    load_all, planes = selectPlanes(planes, array)

    # When only some planes are wanted, turn off the kernel readahead on the file and read it
    # without memory mapping (mapped reads ignore the advice). The readahead of a data HDD can be
    # larger than the whole FF (8 MB vs 5.55 MB), so the first read would otherwise pull every
    # plane from the disk, wanted or not. With the readahead off, every header block and plane
    # astropy reads would be a disk request of its own, and an HDD is bound by seeks, not bytes,
    # so the file is prefetched in one go from its start to the end of the last wanted plane
    # (see _fitsSource). Measured on an HDD with 6 processes reading at once, maxpixel + avepixel
    # without the residuals: 24 FF/s in 3.3 disk requests per FF, against 17 FF/s in 8.2 requests
    # without the prefetch and 8.5 FF/s for a memory-mapped read with the readahead on. A plain
    # read also handles the BZERO scaling of 16-bit planes
    random_access = (not load_all) and hasattr(os, 'posix_fadvise')
    if random_access:
        memmap = False

    # Unsigned 16-bit planes (native 16-bit camera files) carry BZERO scaling, which astropy
    # refuses to read lazily from an explicitly requested memory map. Fall back to a plain read
    # for such files - all planes are copied out below anyway, so nothing is lost. 8-bit files
    # keep the memmap path
    if memmap:
        with fits.open(file_path, memmap=True) as hdulist:
            if any(('BZERO' in hdu.header) or ('BSCALE' in hdu.header) or ('BLANK' in hdu.header)
                    for hdu in hdulist[1:]):
                memmap = False

    # Read in the FITS. Pass the path (not a pre-opened handle) so astropy owns and closes
    # the file, and use a context manager so the file/memmap is always released, even on
    # error. The image data is copied out of the HDUs (below) so it stays valid after the
    # file is closed. Without the copy, returning memmap-backed views keeps a file handle
    # open per FF; reading many FFs in sequence and retaining the arrays then exhausts the
    # process file descriptor limit ("too many open files"). See issue #406.
    with _fitsSource(file_path, random_access=random_access, drop_cache=drop_cache,
            planes=(planes or ()), residuals=residuals) as fits_source, \
            fits.open(fits_source, memmap=memmap) as hdulist:

        # Read the header
        head = hdulist[0].header

        # Read in the data from the header
        ff.nrows = head['NROWS']
        ff.ncols = head['NCOLS']
        ff.nbits = head['NBITS']
        ff.nframes = head['NFRAMES']
        ff.first = head['FIRST']
        ff.camno = head['CAMNO']
        ff.fps = head['FPS']

        # Optional camera SoC die temperature [degC] (SEI provenance); absent on cameras without it
        ff.soctemp = head.get('SOCTEMP', None)

        # Optional per-block photometric provenance (SEI); absent on cameras without it
        for attr, key in _SEI_CARDS:
            setattr(ff, attr, head.get(key, None))
        ff.timesrc = head.get('TIMESRC', None)
        ff.timeoffs = head.get('TIMEOFFS', None)
        ff.timeinterp = head.get('TIMEITRP', None)

        # Check for the DATE-OBS field and read datetime from filename it if it doesn't exist
        if 'DATE-OBS' in head:
            ff.starttime = head['DATE-OBS']
        else:
            ff.starttime = filenameToDatetimeStr(filename, iso8601=True)

        # Read in the image data, copying it so it remains valid (and detached from the
        # memmap) after the file is closed. Only the requested planes are read; skipping a plane
        # skips its I/O entirely, which is what makes bulk readers (e.g. stacking) cheap.
        for hdu_index, plane in enumerate(FF_PLANES, start=1):
            if load_all or (plane in planes):
                setattr(ff, plane, hdulist[hdu_index].data.copy())

        # Full-precision average. The AVEPIXEL plane is the legacy 8-bit average (rounded), and
        # the optional AVERESID HDU carries the signed sub-ADU residual of the 8.8 fixed-point mean,
        # so avepixel16 = 256*avepixel + residual. Readers that only know the four legacy planes
        # never see the extra HDU
        avefrac = head.get('AVEFRAC', 0)
        averesid = findExtraHDU(hdulist, AVERESID_NAMES) \
            if (residuals and avefrac and (ff.avepixel is not None)) else None
        if (ff.avepixel is not None) and (averesid is not None):
            ff.avepixel16 = joinAvepixel16(ff.avepixel, averesid)
            ff.avegamma = head.get('AVEGAMMA', 1.0)
            ff.averesp = head.get('AVERESP', '')

        # Transitional: files from the first draft of this format stored the 8.8 fixed-point mean
        # as a uint16 AVEPIXEL plane. Derive the legacy 8-bit view from it. This path only exists
        # for the test-station files written by that draft
        elif avefrac and (ff.avepixel is not None) and (ff.avepixel.dtype.itemsize == 2) \
                and (ff.nbits <= 8):
            ff.avepixel16 = ff.avepixel
            ff.avegamma = head.get('AVEGAMMA', 1.0)
            ff.averesp = head.get('AVERESP', '')
            ff.avepixel = splitAvepixel16(ff.avepixel16)[0]

        # Full-precision standard deviation, stored like the average: the STDPIXEL plane is the
        # legacy 8-bit value and an optional STDRESID HDU carries the signed sub-code residual of
        # the 8.8 fixed-point sigma. Readers that only know the four legacy planes never see it
        stdresid = findExtraHDU(hdulist, STDRESID_NAMES) \
            if (residuals and head.get('STDFRAC', 0) and (ff.stdpixel is not None)) else None
        if (ff.stdpixel is not None) and (stdresid is not None):
            ff.stdpixel16 = joinStdpixel16(ff.stdpixel, stdresid)

    if array:
        ff.array = np.dstack([ff.maxpixel, ff.maxframe, ff.avepixel, ff.stdpixel])

        ff.array = np.swapaxes(ff.array, 0, 1)
        ff.array = np.swapaxes(ff.array, 0, 2)

    return ff



def write(ff, directory, filename, compress=False):
    """ Write a FF structure to a FITS file in specified directory.
    
    Arguments:
        ff: [ff bin struct] FF bin file loaded in the FF structure
        directory: [str] path to the directory where the file will be written
        filename: [str] name of the file which will be written

    Keyword arguments:
        compress: [bool] Store the planes that compress (COMPRESSED_PLANES) as RICE_1 tile-
            compressed HDUs (lossless). The planes keep their names and order, and astropy
            decompresses them transparently on read, so older RMS readers are unaffected, but
            FITS software without tile-compression support cannot open the file
    
    Return:
        None

    """

    # Make sure the file starts with "FF"
    if filename[:3] == "FF_":
        file_path = os.path.join(directory, filename)

    else:
        file_path = os.path.join(directory, "FF_" + filename + ".fits")

    # Create a new FITS file
    
    # Create the header
    head = fits.Header()
    head['NROWS'] = ff.nrows
    head['NCOLS'] = ff.ncols
    head['NBITS'] = ff.nbits
    head['NFRAMES'] = ff.nframes
    head['FIRST'] = ff.first
    head['CAMNO'] = ff.camno
    head['FPS'] = ff.fps
    head['DATE-OBS'] = ff.starttime

    # Optional: camera SoC die temperature [degC] from the RMSP provenance SEI. A proxy for
    # housing/ambient (NOT lens) temperature; lets recalibration correlate distortion, plate scale
    # and dark current with temperature. Written only when known, so older readers and cameras
    # without the SEI are unaffected
    if getattr(ff, 'soctemp', None) is not None:
        head['SOCTEMP'] = (float(ff.soctemp), 'camera SoC die temperature [degC] (SEI)')

    # Optional per-block photometric provenance from the RMSP SEI. Photometry assumes the block
    # is stationary, so besides means we record the exposure extremes and a stability flag; QP
    # is the encoder's actual quantiser (near the floor = clean, toward the cap = bitrate-
    # ceiling limited, faint flux quantised). AGAIN/DGAIN/ISPDGAIN are sensor/ISP multipliers,
    # deliberately NOT the FITS 'GAIN' (e-/ADU) keyword. Written only when known
    if getattr(ff, 'exptime', None) is not None:
        head['EXPTIME'] = (round(float(ff.exptime), 6), 'block mean frame exposure [s] (SEI)')
        head['EXPMIN'] = (round(float(ff.expmin), 6), 'min frame exposure in block [s]')
        head['EXPMAX'] = (round(float(ff.expmax), 6), 'max frame exposure in block [s]')
    if getattr(ff, 'again', None) is not None:
        head['AGAIN'] = (round(float(ff.again), 4), 'sensor analog gain, x (block mean)')
        head['DGAIN'] = (round(float(ff.dgain), 4), 'sensor digital gain, x (block mean)')
        head['ISPDGAIN'] = (round(float(ff.ispdgain), 4), 'ISP digital gain, x (block mean)')
    if getattr(ff, 'againmin', None) is not None:
        head['AGAINMIN'] = (round(float(ff.againmin), 4), 'min sensor analog gain in block, x')
        head['AGAINMAX'] = (round(float(ff.againmax), 4), 'max sensor analog gain in block, x')
        head['DGAINMIN'] = (round(float(ff.dgainmin), 4), 'min sensor digital gain in block, x')
        head['DGAINMAX'] = (round(float(ff.dgainmax), 4), 'max sensor digital gain in block, x')
        head['ISPDGMIN'] = (round(float(ff.ispdgmin), 4), 'min ISP digital gain in block, x')
        head['ISPDGMAX'] = (round(float(ff.ispdgmax), 4), 'max ISP digital gain in block, x')
    # Frames whose gains are their own (looked up by the frame's PTS on the camera); the rest were
    # read from the ISP at encode time, which can lag an exposure change by a frame or two
    if getattr(ff, 'gainexct', None) is not None:
        head['GAINEXCT'] = (int(ff.gainexct), 'frames with frame-exact gains (rest polled)')
    if getattr(ff, 'seistabl', None) is not None:
        head['SEISTABL'] = (bool(ff.seistabl), 'exposure and gains constant within block')
    if getattr(ff, 'qpmean', None) is not None:
        head['QPMEAN'] = (round(float(ff.qpmean), 2), 'H.264 mean QP over block (codec loss)')
        head['QPMAX'] = (int(ff.qpmax), 'H.264 max frame QP in block')
    if getattr(ff, 'wbr', None) is not None:
        head['WBR'] = (round(float(ff.wbr), 4), 'white balance R gain, x (colour term)')
        head['WBB'] = (round(float(ff.wbb), 4), 'white balance B gain, x (colour term)')
    if getattr(ff, 'wbg', None) is not None:
        head['WBG'] = (round(float(ff.wbg), 4), 'white balance G gain, x (colour term)')
    # Rolling shutter: row r of a frame starts integrating r*TROWNS ns after row 0
    if getattr(ff, 'trowns', None) is not None:
        head['TROWNS'] = (int(ff.trowns), 'sensor line period [ns] (rolling shutter)')
    if getattr(ff, 'vmax', None) is not None:
        head['VMAX'] = (int(ff.vmax), 'sensor lines per frame incl. blanking')
    # Camera frame sequence range of the block and the camera frames missing up to its last frame
    # (frame_seq gaps: lost between the camera encoder and RMS)
    if getattr(ff, 'seqfirst', None) is not None:
        head['SEQFIRST'] = (int(ff.seqfirst), 'camera frame_seq of first frame in block')
        head['SEQLAST'] = (int(ff.seqlast), 'camera frame_seq of last frame in block')
        head['SEQLOST'] = (int(ff.seqlost), 'camera frames not received (frame_seq gaps)')
    if getattr(ff, 'seinfrm', None) is not None:
        head['SEINFRM'] = (int(ff.seinfrm), 'frames with SEI provenance in block')

    # Timing provenance: whether this block's frame times are the camera's SEI integration-
    # start (us-class) or the legacy GStreamer origin (~30 ms-class), the SEI-minus-legacy
    # block-median offset, and how many frames used an interpolated SEI time
    if getattr(ff, 'timesrc', None) is not None:
        head['TIMESRC'] = (str(ff.timesrc), 'frame-time source: sei int-start or legacy')
        head['TIMEOFFS'] = (round(float(ff.timeoffs), 3), 'SEI minus legacy time, block median [ms]')
        head['TIMEITRP'] = (int(ff.timeinterp), 'frames with interpolated SEI time in block')

    # Deconstruct the 3D array into individual images
    if ff.array is not None:
        ff.maxpixel, ff.maxframe, ff.avepixel, ff.stdpixel = np.split(ff.array, 4, axis=0)
        ff.maxpixel = ff.maxpixel[0]
        ff.maxframe = ff.maxframe[0]
        ff.avepixel = ff.avepixel[0]
        ff.stdpixel = ff.stdpixel[0]

    # Full-precision average: the AVEPIXEL plane stays the legacy 8-bit average, and the sub-ADU
    # residual of the 8.8 fixed-point mean goes into a fifth HDU. The four legacy planes keep
    # their position and dtype, so readers that predate the residual plane read the file as before
    # and simply never look past the fourth HDU. Both planes are derived from avepixel16 so they
    # always agree
    avepixel = ff.avepixel
    averesid = None
    if getattr(ff, 'avepixel16', None) is not None:
        avepixel, averesid = splitAvepixel16(ff.avepixel16)
        head['AVEFRAC'] = (8, 'fraction bits of the mean (AVERESID HDU)')
        head['AVEGAMMA'] = (float(getattr(ff, 'avegamma', 1.0) or 1.0),
            'gamma used for linear-domain averaging')
        if getattr(ff, 'averesp', ''):
            head['AVERESP'] = (str(ff.averesp), 'camera response table id (camera_response.json)')

    # Full-precision standard deviation, the same way: STDPIXEL stays the legacy 8-bit plane
    # (derived from stdpixel16, so the two always agree) and the signed residual goes into a
    # STDRESID HDU appended after the legacy planes (and after AVERESID when present)
    stdpixel = ff.stdpixel
    stdresid = None
    if getattr(ff, 'stdpixel16', None) is not None:
        stdpixel, stdresid = splitStdpixel16(ff.stdpixel16)
        head['STDFRAC'] = (8, 'fraction bits of stdpixel (STDRESID HDU)')

    # Create the primary part
    prim = fits.PrimaryHDU(header=head)

    # Combine everything into into FITS
    hdulist = fits.HDUList([prim,
        imageHDU(ff.maxpixel, 'MAXPIXEL', compress),
        imageHDU(ff.maxframe, 'MAXFRAME', compress),
        imageHDU(avepixel, 'AVEPIXEL', compress),
        imageHDU(stdpixel, 'STDPIXEL', compress)])

    if averesid is not None:
        hdulist.append(imageHDU(averesid, AVERESID_NAMES[0], compress))

    if stdresid is not None:
        hdulist.append(imageHDU(stdresid, STDRESID_NAMES[0], compress))

    # Save the FITS
    hdulist.writeto(file_path, overwrite=True)






if __name__ == "__main__":

    dir_path = '.'
    file_name = 'FF_test.fits'

    wid = 720
    ht = 576


    ff = FFStruct()

    ff.ncols = wid
    ff.nrows = ht
    ff.nbits = 8
    ff.nframes = 256
    ff.first = 0
    ff.camno = 1
    ff.fps = 25.0
    ff.starttime = "2022-02-26T18:17:11.737000"

    # ff.maxpixel = np.zeros((ht, wid), dtype=np.uint8)
    # ff.avepixel = np.zeros((ht, wid), dtype=np.uint8) + 10
    # ff.stdpixel = np.zeros((ht, wid), dtype=np.uint8) + 20
    # ff.maxframe = np.zeros((ht, wid), dtype=np.uint8) + 30

    maxpixel = np.zeros((ht, wid), dtype=np.uint8)
    avepixel = np.zeros((ht, wid), dtype=np.uint8) + 10
    stdpixel = np.zeros((ht, wid), dtype=np.uint8) + 20
    maxframe = np.zeros((ht, wid), dtype=np.uint8) + 30

    ff.array = np.stack([maxpixel, maxframe, avepixel, stdpixel], axis=0)

    # Write the FF to FITS
    write(ff, dir_path, file_name)

    # Read the FITS
    ff = read(dir_path, file_name)

    print(ff)
    print(ff.maxpixel)
    print(ff.maxframe)
    print(ff.avepixel)
    print(ff.stdpixel)
