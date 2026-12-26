""" Loading of the mask file. """

import struct
import zipfile

import numpy as np
import pytest

from RMS.Routines.MaskImage import loadMask


def makeBMP(pixels, palette, compression=0, header_size=40):
    """ Bytes of an 8-bit BMP image. The width has to be a multiple of 4. """

    height, width = pixels.shape
    offset = 14 + header_size + 4*len(palette)

    header = struct.pack('<IiiHHIIiiII', header_size, width, height, 1, 8, compression, pixels.size, 0, 0,
        len(palette), 0).ljust(header_size, b'\0')
    colors = b''.join(struct.pack('4B', grey, grey, grey, 0) for grey in palette)

    # The first row in the file is the bottom of the image
    return struct.pack('<2sIHHI', b'BM', offset + pixels.size, 0, 0, offset) + header + colors \
        + pixels[::-1].astype(np.uint8).tobytes()


def writeMasks(dir_path, data):
    """ Write the mask as a file, and into an archive as it's stored with every night. """

    plain, zipped = str(dir_path/'mask.bmp'), str(dir_path/'mask.zip')

    with open(plain, 'wb') as f:
        f.write(data)

    with zipfile.ZipFile(zipped, 'w') as archive:
        archive.writestr('mask.bmp', data)

    return plain, zipped


@pytest.mark.parametrize('palette', [
    list(range(256)),

    # Some programs only write a part of the palette, although the pixels also use the colors which are missing
    [0]*249 + [255]
])
def test_zipped_mask(tmp_path, palette):
    """ The mask in the archive of the night is the same as the mask which the station used. """

    pixels = np.full((72, 128), 255, dtype=np.uint8)
    pixels[60:, 10:50] = 0

    for mask_path in writeMasks(tmp_path, makeBMP(pixels, palette)):
        mask = loadMask(mask_path)

        np.testing.assert_array_equal(mask.img, pixels)
        assert (mask.height, mask.width) == (72, 128)


@pytest.mark.parametrize('data', [
    b'',

    # A header with bit fields isn't allowed for 8-bit images
    makeBMP(np.zeros((72, 128)), list(range(256)), compression=3, header_size=124)
])
def test_unreadable_mask(tmp_path, data):
    """ There is no mask if the file can't be read. """

    for mask_path in writeMasks(tmp_path, data):
        assert loadMask(mask_path) is None


def test_missing_mask(tmp_path):
    """ There is no mask if the file doesn't exist or if the archive is empty. """

    assert loadMask(str(tmp_path/'mask.bmp')) is None

    with zipfile.ZipFile(str(tmp_path/'mask.zip'), 'w'):
        pass

    assert loadMask(str(tmp_path/'mask.zip')) is None
