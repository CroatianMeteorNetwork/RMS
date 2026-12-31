""" Tests of reading and writing FF files in the FITS format. """

import os

import numpy as np
import pytest
from astropy.io import fits

import RMS.ConfigReader as cr
from RMS.Formats import FFfile, FFfits
from RMS.Formats.FFStruct import FFStruct
from Utils.ConvertCompressedFits import convertDirectoryFits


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


def isCompressed(file_path):
    """ Check if the images in a FITS file are compressed. """

    with fits.open(file_path) as hdulist:
        return [isinstance(hdu, fits.CompImageHDU) for hdu in hdulist[1:]] == 4*[True]


@pytest.mark.parametrize("dtype, nbits", [(np.uint8, 8), (np.uint16, 16)])
def testCompressionIsLossless(tmp_path, dtype, nbits):
    """ The compressed file gives the same images and header values through the usual reading. """

    ff = makeFF(dtype, nbits)
    FFfile.write(ff, str(tmp_path), FF_NAME, fmt='fits', compress=True)
    assert isCompressed(str(tmp_path/FF_NAME))

    ff_read = FFfile.read(str(tmp_path), FF_NAME)
    checkSameImages(ff_read, ff)

    for name in ("nrows", "ncols", "nbits", "nframes", "first", "camno", "fps", "starttime"):
        assert getattr(ff_read, name) == getattr(ff, name)


def testCompressionIsOffByDefault(tmp_path):
    """ Files are compressed only if it is asked for, in the code and in the config. """

    ff = makeFF(np.uint8, 8)
    FFfile.write(ff, str(tmp_path), FF_NAME, fmt='fits')
    assert not isCompressed(str(tmp_path/FF_NAME))

    # The config template and a config file without the option
    template = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".config")
    assert cr.parse(template).hdu_compress is False
    assert cr.Config().hdu_compress is False

    # The option turns it on
    with open(template) as f:
        text = f.read()
    config_path = tmp_path/".config"
    config_path.write_text(text.replace("hdu_compress: false", "hdu_compress: true"))
    assert cr.parse(str(config_path)).hdu_compress is True


def testConvertBothWays(tmp_path):
    """ The converter keeps the images and the folders, and does not write over its input. """

    ff = makeFF(np.uint8, 8)
    plain, packed, unpacked = [str(tmp_path/name) for name in ("plain", "packed", "unpacked")]
    os.makedirs(os.path.join(plain, "night"))
    FFfits.write(ff, os.path.join(plain, "night"), FF_NAME)

    assert convertDirectoryFits(plain, packed, compress=True) == (1, 0)
    assert isCompressed(os.path.join(packed, "night", FF_NAME))

    assert convertDirectoryFits(packed, unpacked, compress=False) == (1, 0)
    assert not isCompressed(os.path.join(unpacked, "night", FF_NAME))
    checkSameImages(FFfits.read(os.path.join(unpacked, "night"), FF_NAME), ff)

    with pytest.raises(ValueError):
        convertDirectoryFits(plain, plain, compress=True)


def testDamagedCompressedFileIsCorrupted(tmp_path):
    """ A compressed file with a damaged block can't be decompressed. It is reported as a corrupted file (None), which
        the programs skip, and does not stop them. """

    ff = makeFF(np.uint8, 8)
    ff.nrows, ff.ncols = 64, 64
    rng = np.random.RandomState(1)
    for name in ("maxpixel", "maxframe", "avepixel", "stdpixel"):
        setattr(ff, name, rng.randint(0, 256, (64, 64)).astype(np.uint8))
    FFfits.write(ff, str(tmp_path), FF_NAME, compress=True)

    # Overwrite a part of the third image, behind the table with the positions of its rows
    file_path = str(tmp_path/FF_NAME)
    with fits.open(file_path) as hdulist:
        start = hdulist.fileinfo(3)['datLoc'] + 64*8
    with open(file_path, 'r+b') as f:
        f.seek(start + 1000)
        f.write(1000*b'\0')

    assert FFfile.read(str(tmp_path), FF_NAME, verbose=False) is None

    with pytest.raises(IOError):
        FFfits.read(str(tmp_path), FF_NAME)


@pytest.mark.parametrize("compress", [False, True])
def testFileWithMissingImageIsCorrupted(tmp_path, compress):
    """ A file which was cut between two images is reported as a corrupted file (None). """

    FFfits.write(makeFF(np.uint8, 8), str(tmp_path), FF_NAME, compress=compress)

    file_path = str(tmp_path/FF_NAME)
    with fits.open(file_path) as hdulist:
        end = hdulist.fileinfo(4)['hdrLoc']
    with open(file_path, 'r+b') as f:
        f.truncate(end)

    assert FFfile.read(str(tmp_path), FF_NAME, verbose=False) is None
