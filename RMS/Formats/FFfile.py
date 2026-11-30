""" Functions for reading/writing FF files with respect to the their format (.bin for .fits). """


from __future__ import print_function, division, absolute_import

import datetime
import os

import cv2
import numpy as np

from RMS.Formats.FFbin import read as readFFbin
from RMS.Formats.FFbin import write as writeFFbin
from RMS.Formats.FFfits import read as readFFfits
from RMS.Formats.FFfits import write as writeFFfits
from RMS.Formats.FFStruct import FFStruct
from RMS.Formats import FFpng
from RMS.Decorators import memoizeSingle


def readFFpng(directory, filename, full_filename=False):
    """ Read a PNG image and return it as a pseudo-FF structure.

    For single images like PNG, the avepixel is set to the image data,
    and maxpixel/stdpixel are approximated.

    Arguments:
        directory: [str] Path to the directory containing the PNG file.
        filename: [str] Name of the PNG file.

    Keyword arguments:
        full_filename: [bool] True if the full path is given in filename.

    Return:
        ff: [FFStruct] FF structure with PNG image data.
    """

    if full_filename:
        file_path = filename
    else:
        file_path = os.path.join(directory, filename)

    # Read the image using OpenCV
    img = cv2.imread(file_path, cv2.IMREAD_UNCHANGED)

    if img is None:
        return None

    # Convert BGR to grayscale if needed
    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    return ffStructFromImage(img)


def ffStructFromImage(img):
    """ Make a pseudo-FF structure from a single grayscale image.

    The avepixel and the maxpixel are set to the image, the stdpixel and the maxframe to zeros.

    Arguments:
        img: [ndarray] 2D uint8 or uint16 image.

    Return:
        ff: [FFStruct] FF structure with the image data.
    """

    # Create an FF structure
    ff = FFStruct()
    ff.nrows = img.shape[0]
    ff.ncols = img.shape[1]
    ff.nframes = 1
    ff.fps = 25.0  # Default FPS

    # Determine dtype based on image bit depth
    if img.dtype == np.uint16:
        # 16-bit image - keep as uint16 for avepixel
        ff.avepixel = img.astype(np.uint16)
        ff.maxpixel = img.astype(np.uint16)
    else:
        # 8-bit image - keep as uint8
        ff.avepixel = img.astype(np.uint8)
        ff.maxpixel = img.astype(np.uint8)

    # Estimate stdpixel as zeros (no temporal variation in a single image)
    ff.stdpixel = np.zeros_like(img, dtype=np.uint8)

    # Maxframe is all zeros for a single image
    ff.maxframe = np.zeros_like(img, dtype=np.uint8)

    return ff


#@memoizeSingle
def read(directory, filename, fmt=None, array=False, full_filename=False, verbose=True, memmap=True):
    """ Read FF file from the specified directory and choose the proper format for reading.
    
    Arguments:
        directory: [str] Path to directory containing file
        filename: [str] Name of FF file (either with FF and extension or without)

    Keyword arguments:
        fmt: [str] Format for reading the file: 'bin', 'fits' or 'png' (a single image or an FFpng image
            pair). If it is not given, the format will be guessed from the extension.
        array: [ndarray] True in order to populate structure's array element (default is False)
        full_filename: [bool] True if full file name is given explicitly, a name which may differ from the
            usual FF*.fits format. False by default.
        verbose: [bool] Print error verbose. True by default.
    
    Return:
        [ff structure]

    """


    # If the reading format was not given, try to guess the proper format
    if fmt is None:

        # Try to guess the format from the file extension
        extens = os.path.splitext(filename)[1]
        if (extens.lower() == '.bin') or (extens.lower() == '.fits'):
            fmt = extens.replace('.', '')

        elif extens.lower() == '.png':
            fmt = 'png'

        else:
            # If the extension is not given, try to load the file in one of the formats

            # Try reading the file as FITS
            try:
                ff = readFFfits(directory, filename, array=array)
                fmt = 'fits'

            except IOError:

                # Try reading the file as a .bin file
                try:
                    ff = readFFbin(directory, filename, array=array)
                    fmt = 'bin'

                except:
                    ff = None
                    fmt = None


    if fmt == 'bin':

        # Read the file as bin
        ff = readFFbin(directory, filename, array=array, full_filename=full_filename)


    elif fmt == 'fits':

        try:
            # Read the file as FITS
            ff = readFFfits(directory, filename, array=array, full_filename=full_filename, memmap=memmap)

        except IOError:
            if verbose:
                print('File {:s} is corrupted!'.format(filename))

            return None

        except TypeError:
            if verbose:
                print('File {:s} is corrupted!'.format(filename))

            return None

    elif fmt == 'png':

        # Read a max pixel/average pixel image pair
        if FFpng.isPairMaxName(os.path.basename(filename)):
            ff = FFpng.readPair(directory, filename, full_filename=full_filename, verbose=verbose)

        # Read a single PNG image
        else:
            ff = readFFpng(directory, filename, full_filename=full_filename)

    else:
        ff = None


    return ff





def write(ff, directory, filename, fmt=None):
    """ Write a FF structure to a FITS file in specified directory.
    
    Arguments:
        ff: [ff bin struct] FF file loaded in the FF structure.
        directory: [str] Path to the directory where the file will be written.
        filename: [str] Name of the file which will be written.

    Keyword arguments:
        fmt: [str] Format for writing the file. It should either be 'bin' or 'fits'. If it is not given,
            the format will be guessed. By default, the format will be 'fits'.
    
    Return:
        None

    """

    # If the reading format was not given, try to guess the proper format
    if fmt is None:

        # Try to guess the format from the file extension
        extens = os.path.splitext(filename)[1]
        if (extens.lower() == '.bin') or (extens.lower() == '.fits'):
            fmt = extens.replace('.', '')

        else:

            # Set the default format to FITS
            fmt = 'fits'


    # New CAMS format version by default
    if fmt == 'bin':
        writeFFbin(ff, directory, filename, version=2)

    # Old CAMS format
    elif fmt == 'bin1':
        writeFFbin(ff, directory, filename, version=1)

    # RMS fits format
    elif fmt == 'fits':
        writeFFfits(ff, directory, filename)


def reconstructFrame(ff, frame_no, avepixel=False):
    """ Reconstruct just a given frame from an FF file.
    
    Arguments:
        ff: [ff bin struct] FF file loaded in the FF structure.
        frame_no: [int] Frame index, from 0 to 255 (inclusive).

    Keyword arguments:
        avepixel: [bool] If True, the average pixel image will be the background. False by default, which
            will use a black background.
    
    Return:
        frame: [ndarray] Reconstructed frame.
    """

    # Init the empty frame
    if avepixel:
        frame = np.copy(ff.avepixel)
    else:
        frame = np.zeros_like(ff.maxpixel)

    # Find where the max values occurred for this frame
    indices = np.where(ff.maxframe == int(frame_no))
    frame[indices] = ff.maxpixel[indices]

    return frame


def reconstruct(ff):
    """ Reconstruct video frames from the FF file. 
    
    Arguments:
        ff: [ff bin struct] FF file loaded in the FF structure.
    
    Return:
        frames: [ndarray] an array of reconstructed video frames (255 x nrows x ncols)
    """

    # Try to read the number of frames from the FF file itself
    if ff.nframes > 0:
        nframes = ff.nframes

    else:
        nframes = 256
    
    frames = np.zeros((nframes, ff.nrows, ff.ncols), np.uint8)
    
    if ff.array is not None:
        ff.maxpixel = ff.array[0]
        ff.maxframe = ff.array[1]
    
    for i in range(nframes):
        indices = np.where(ff.maxframe == i)
        frames[i][indices] = ff.maxpixel[indices]
    
    return frames



def selectFFFrames(img_input, ff, frame_min, frame_max):
    """ Select only pixels in a given frame range. 
    
    Arguments:
        img_input: [2D ndarray] Input image.
        ff: [FF object] FF image object
        frame_min: [int] first frame in a range to take
        frame_max: [int] last frame in a range to take
    
    Return:
        [ndarray] image with pixels only from the given frame range
    """

    # Get the indices of image positions with times corresponding to the subdivision
    indices = np.where((ff.maxframe >= frame_min) & (ff.maxframe <= frame_max))

    # Reconstruct the image with given indices
    img = np.zeros_like(img_input)
    img[indices] = img_input[indices]

    return img




def filenameToDatetime(file_name, microseconds='auto'):
    """ Converts FF bin file name to a datetime object.

    Arguments:
        file_name: [str] Name of a FF file.

    Keyword arguments:
        microseconds: [str/bool] If auto, the function will try to guess if the last number in the file name
            is in milliseconds or microseconds. If True, the file name contains microseconds instead of 
            milliseconds.

    Return:
        [datetime object] Date and time of the first frame in the FF file.

    """

    # e.g.  FF499_20170626_020520_353_0005120.bin
    # or FF_CA0001_20170626_020520_353_0005120.fits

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

    # Read the last number (either ms or us)
    ms_us_str = file_name[i + 3]

    # Check if the last number is in milliseconds or microseconds
    if microseconds == 'auto':
        if len(ms_us_str) == 6:
            microseconds = True
        else:
            microseconds = False

    if microseconds:
        us = int(file_name[i + 3])
    
    else:
        us = 1000*int(file_name[i + 3])


    return datetime.datetime(year, month, day, hour, minute, seconds, us)



def getMiddleTimeFF(ff_name, fps, ret_milliseconds=True, ff_frames=256, dt_obj=False):
    """ Converts a CAMS format FF file name to datetime object of its recording time. 

    Arguments:
        ff_name: [str] name of the FF file
        fps: [float] Frames per second of the video compressed in the FF file.

    Keyword arguments:
        ret_milliseconds: [bool] If True, the last number returned will be in milliseconds. Otherwise, it will
            be in microseconds.
        ff_frames: [int] Number of frames that were compressed in the FF file.
        UT_corr: [float] UT correction (hours).
        dt_obj: [bool] If True, the function will return a datetime object instead of individual values.
    
    Return:
        [tuple] (year, month, day, hour, minute, second, microsecond/millisecond)

    """

    # Extract date and time of the FF file from its name
    dt = filenameToDatetime(ff_name)

    # Time in seconds from the middle of the FF file
    middle_diff = datetime.timedelta(seconds=ff_frames/2.0/fps)

    # Add the difference in time
    dt = dt + middle_diff

    if dt_obj:
        return dt
    
    else:

        # Unpack datetime to individual values
        year, month, day, hour, minute, second, microsecond = (dt.year, dt.month, dt.day, dt.hour, 
            dt.minute, dt.second, dt.microsecond)

        if ret_milliseconds:
            return (year, month, day, hour, minute, second, microsecond/1000)
        else:
            return (year, month, day, hour, minute, second, microsecond)


def constructFFName(station_code, beg_dt, ext='fits', frame=0):
    """ Construct a name for an FF file using the station code and the given datetime.

    Arguments:
        station_code: [str] Station code.
        beg_dt: [datetime] Time of the first frame.

    Keyword arguments:
        ext: [str] File extension. 'fits' by default. If None, the name has no extension (e.g. the base name
            of an FFpng image pair).
        frame: [int] Frame number written in the name. 0 by default.

    Return:
        [str] FF file name.
    """

    # Remove all underscores from the station code
    station_code = station_code.replace("_", "")

    # Remove all spaces and colones from the station code
    station_code = station_code.replace(" ", "").replace(":", "")


    # Construct a fake FF file name
    ff_name_ftp = "FF_{:s}_".format(station_code) + beg_dt.strftime("%Y%m%d_%H%M%S_") \
                + "{:03d}".format(int(beg_dt.microsecond//1000)) + "_{:07d}".format(int(frame))

    if ext is not None:
        ff_name_ftp += "." + ext
    
    return ff_name_ftp


def validFFName(ff_file, fmt=None):
    """ Checks if the given file is an FF file.

    Arguments:
        ff_file: [str] Name of the FF file

    Keyword arguments:
        fmt: [str] Format of the FF file. If not given, it will tried to be determined from the file name
            (bin, fits, or the max pixel image of a PNG image pair, see FFpng). Other PNG pseudo-FF files are
            only accepted with an explicit fmt='png', so the directory scans never take a PNG image (e.g. made
            by BatchFFtoImage) for an FF file.

    Return:
        [bool] True if the name is the name of an FF file in the given format.
    """

    # Determine the format from the file name, only the FF formats recorded by RMS are inferred
    if fmt is None:
        if ff_file.endswith('.bin'):
            fmt = 'bin'

        # The max pixel image of a PNG image pair written as an FF file (FFpng.writePair)
        elif FFpng.isPairMaxName(ff_file):
            fmt = 'png'

        else:
            fmt = 'fits'

    # Only the max pixel image of an image pair is listed as the FF file, the average pixel image is its
    #   companion
    if FFpng.isPairAveName(ff_file):
        return False

    # Make sure the file starts with FF
    if ff_file.startswith('FF'):

        # Check that the format corresponds to the given file
        if (fmt == 'bin') and (ff_file.endswith('.bin')):
            return True

        elif (fmt == 'fits') and (ff_file.endswith('.fits')):
            return True

        elif (fmt == 'png') and (ff_file.endswith('.png')):
            return True

        else:
            return False


    return False


def convertFRNameToFF(fr_name):
    """ Convert the FR name format to an FF format. """

    if fr_name.startswith("FR_") and fr_name.endswith(".bin"):
        fr_name = fr_name.replace("FR_", "FF_", 1).replace(".bin", ".fits")

    return fr_name


if __name__ == '__main__':

    ### TEST ###

    # Load a .bin file
    dir_path = "D:/Dropbox/RPi_Meteor_Station/samples/sample_bins"

    file_name = 'FF453_20150620_201239_920_0058880.bin'

    # Read the FF file
    ff = read(dir_path, file_name)

    print(ff)

    # file_name_fits = file_name.replace('.bin', '.fits')

    # # Write the read FF file as FITS
    # write(ff, dir_path, file_name_fits, fmt='fits')

    # # Read the FFfits
    # ff = read(dir_path, file_name_fits)


    # Save as new CAMS format
    file_name_new_bin = file_name[:-5] + '_new.bin'

    write(ff, dir_path, file_name_new_bin, fmt='bin')

    # Read the newly written file
    ff = read(dir_path, file_name_new_bin)


    import matplotlib.pyplot as plt

    plt.imshow(ff.maxpixel, cmap='gray', vmin=0, vmax=255)
    plt.show()

    print(ff)
