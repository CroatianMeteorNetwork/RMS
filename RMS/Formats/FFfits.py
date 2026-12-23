

from __future__ import print_function, division, absolute_import

import os

import numpy as np
from astropy.io import fits

from RMS.Formats.FFStruct import FFStruct
import datetime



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



def _readImage(hdulist, index):
    """ Get a copy of one image of an open FF FITS file, which remains valid after the file is closed.

    Arguments:
        hdulist: [HDUList] The open file.
        index: [int] Index of the image in the file.

    Return:
        [ndarray] The image. An IOError is raised if the file is damaged.
    """

    try:
        return hdulist[index].data.copy()

    # The functions which read the file handle these errors
    except (IOError, TypeError, ValueError):
        raise

    # All other errors come from a damaged file: the image or a part of its header is missing, or it can't be
    #   decompressed (this error is not derived from a standard one, and its name depends on the astropy version)
    except Exception as e:
        raise IOError("The image {:d} of the FF file can't be read: {:s} {}".format(index, type(e).__name__, e))


def _readHDUs(ff, file_path, filename, memmap):
    """ Read the header and the images of a FF FITS file into the given FF structure.

    Arguments:
        ff: [FFStruct] FF structure which is filled in.
        file_path: [str] Full path to the FITS file.
        filename: [str] Name of the file, used for the time if the header has no DATE-OBS.
        memmap: [bool] Memory-map the image data.

    Return:
        None
    """

    with fits.open(file_path, memmap=memmap) as hdulist:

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

        # Check for the DATE-OBS field and read datetime from filename it if it doesn't exist
        if 'DATE-OBS' in head:
            ff.starttime = head['DATE-OBS']
        else:
            ff.starttime = filenameToDatetimeStr(filename, iso8601=True)

        # Read in the image data, copying it so it remains valid (and detached from the
        # memmap) after the file is closed
        ff.maxpixel = _readImage(hdulist, 1)
        ff.maxframe = _readImage(hdulist, 2)
        ff.avepixel = _readImage(hdulist, 3)
        ff.stdpixel = _readImage(hdulist, 4)



def read(directory, filename, array=False, full_filename=False, memmap=True):
    """ Read a FF structure from a FITS file. 
    
    Arguments:
        directory: [str] Path to directory containing file
        filename: [str] Name of FF*.fits file (either with FF and extension or without)

    Keyword arguments:
        array: [ndarray] True in order to populate structure's array element (default is False)
        full_filename: [bool] True if full file name is given explicitly, a name which may differ from the
            usual FF*.fits format. False by default.
        memmap: [bool] Memory-map the image data. A file which cannot be memory-mapped (16-bit images) is
            read without it. True by default.
    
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

    # Read in the FITS. Pass the path (not a pre-opened handle) so astropy owns and closes
    # the file, and use a context manager so the file/memmap is always released, even on
    # error. The image data is copied out of the HDUs (below) so it stays valid after the
    # file is closed. Without the copy, returning memmap-backed views keeps a file handle
    # open per FF; reading many FFs in sequence and retaining the arrays then exhausts the
    # process file descriptor limit ("too many open files"). See issue #406.
    try:
        _readHDUs(ff, file_path, filename, memmap)

    # 16-bit images are stored as signed integers with BZERO = 32768, which astropy cannot
    #   memory-map (it raises a ValueError), so such a file is read again without the memmap
    except ValueError:
        if not memmap:
            raise

        _readHDUs(ff, file_path, filename, False)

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
        compress: [bool] Compress the images without loss (RICE_1). The file is read in the same way. False by default.
    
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

    # Deconstruct the 3D array into individual images
    if ff.array is not None:
        ff.maxpixel, ff.maxframe, ff.avepixel, ff.stdpixel = np.split(ff.array, 4, axis=0)
        ff.maxpixel = ff.maxpixel[0]
        ff.maxframe = ff.maxframe[0]
        ff.avepixel = ff.avepixel[0]
        ff.stdpixel = ff.stdpixel[0]

    # Add the images to the list. The order of the HDUs is the same with and without the compression
    if compress:
        maxpixel_hdu = fits.CompImageHDU(ff.maxpixel, name='MAXPIXEL', compression_type='RICE_1')
        maxframe_hdu = fits.CompImageHDU(ff.maxframe, name='MAXFRAME', compression_type='RICE_1')
        avepixel_hdu = fits.CompImageHDU(ff.avepixel, name='AVEPIXEL', compression_type='RICE_1')
        stdpixel_hdu = fits.CompImageHDU(ff.stdpixel, name='STDPIXEL', compression_type='RICE_1')
    
    else:
        maxpixel_hdu = fits.ImageHDU(ff.maxpixel, name='MAXPIXEL')
        maxframe_hdu = fits.ImageHDU(ff.maxframe, name='MAXFRAME')
        avepixel_hdu = fits.ImageHDU(ff.avepixel, name='AVEPIXEL')
        stdpixel_hdu = fits.ImageHDU(ff.stdpixel, name='STDPIXEL')

    # Create the primary part
    prim = fits.PrimaryHDU(header=head)
    
    # Combine everything into into FITS
    hdulist = fits.HDUList([prim, maxpixel_hdu, maxframe_hdu, avepixel_hdu, stdpixel_hdu])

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
