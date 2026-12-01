""" Tests of reading and writing FF files in the FITS format. """

import numpy as np

from RMS.Formats import FFfile, FFfits
from RMS.Formats.FFStruct import FFStruct


FF_NAME = "FF_XX0001_20260101_000000_000_0000000.fits"


def makeFF(dtype, nbits):
    """ Make a small FF structure with distinct values in every image.

    Arguments:
        dtype: [numpy dtype] Type of the images.
        nbits: [int] Bit depth written into the header.

    Return:
        ff: [FFStruct] The FF structure.
    """

    ff = FFStruct()
    ff.nrows, ff.ncols, ff.nbits, ff.nframes = 4, 5, nbits, 256
    ff.first, ff.camno, ff.fps = 0, 1, 25.0
    ff.starttime = "2026-01-01T00:00:00.000000"

    # Values spanning the whole range of the type, so the 16-bit images need BZERO in the file
    top = np.iinfo(dtype).max
    for i, name in enumerate(("maxpixel", "maxframe", "avepixel", "stdpixel")):
        img = (np.arange(20).reshape(4, 5)*(top//19) + i) % (top + 1)
        setattr(ff, name, img.astype(dtype))

    return ff


def checkSameImages(ff_read, ff):
    """ Check that the images read back are the ones written, with the same type. """

    for name in ("maxpixel", "maxframe", "avepixel", "stdpixel"):
        assert getattr(ff_read, name).dtype == getattr(ff, name).dtype
        assert np.array_equal(getattr(ff_read, name), getattr(ff, name))


def testRead16BitWithDefaultMemmap(tmp_path):
    """ A 16-bit FF file is read with the default memmap=True, directly and through FFfile.read. """

    ff = makeFF(np.uint16, 16)
    FFfits.write(ff, str(tmp_path), FF_NAME)

    # Read with the defaults of FFfits.read
    ff_read = FFfits.read(str(tmp_path), FF_NAME)
    checkSameImages(ff_read, ff)
    assert ff_read.nbits == 16

    # Read with the defaults of FFfile.read, which the tools use
    ff_read = FFfile.read(str(tmp_path), FF_NAME)
    checkSameImages(ff_read, ff)


def testRead8BitUnchanged(tmp_path):
    """ Guard: an 8-bit FF file is read the same with and without the memmap. """

    ff = makeFF(np.uint8, 8)
    FFfits.write(ff, str(tmp_path), FF_NAME)

    for memmap in (True, False):
        ff_read = FFfits.read(str(tmp_path), FF_NAME, memmap=memmap)
        checkSameImages(ff_read, ff)
        assert ff_read.starttime == ff.starttime
