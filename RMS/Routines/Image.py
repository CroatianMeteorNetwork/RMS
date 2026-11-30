""" Image processing routines. """

from __future__ import print_function, division, absolute_import

import os
import sys
import math
import time

import numpy as np
import scipy.misc
import cv2

from PIL import Image, ImageFont, ImageDraw 
import datetime

# Check which imread function to use
try:
    imread = scipy.misc.imread
    imsave = scipy.misc.imsave
    USING_SCIPY_IMREAD = True
except AttributeError:
    import imageio
    imread = imageio.imread
    imsave = imageio.imwrite
    USING_SCIPY_IMREAD = False


# Rawpy for DFN images
try:
    import rawpy
except ImportError:
    pass


from RMS.Decorators import memoizeSingle, memoizeManualKeyCache

# Cython init
import pyximport
pyximport.install(setup_args={'include_dirs':[np.get_include()]})
import RMS.Routines.MorphCy as morph
from RMS.Routines.BinImageCy import binImage as binImageCy



class CoordinateFilter:
    def __init__(self, image_shape, mask, border):
        """
        Initializes the CoordinateFilter with image properties for filtering coordinates
        that are too close to the image border or inside the mask.

        Arguments:
            image_shape: [tuple] Shape of the image (height, width).
            mask: [MaskStructure or None] Mask structure with .img attribute where
                black (0) = masked out, white (255) = clear.
            border: [float] Distance threshold in pixels from the image edge.
        """
        self.h, self.w = image_shape
        self.border = border

        # Extract the mask image array from the MaskStructure object (if given)
        if mask is not None and hasattr(mask, 'img'):
            self.mask_img = mask.img
        elif mask is not None and isinstance(mask, np.ndarray):
            self.mask_img = mask
        else:
            self.mask_img = None

    def filterCoordinates(self, coords):
        """
        Filters out coordinates that are too close to the image border or inside the mask.

        Arguments:
            coords: [array-like] Array of (x, y) coordinates to filter, shape (N, 2).

        Returns:
            (filtered_coords, valid_flags):
                - np.ndarray: Filtered array of coordinates.
                - np.ndarray: Boolean flags indicating which coordinates are valid.
        """

        coords_array = np.array(coords)
        if coords_array.size == 0:
            return coords_array, np.zeros(0, dtype=bool)
        coords_int = coords_array.astype(np.int32)

        x_vals = coords_int[:, 0]
        y_vals = coords_int[:, 1]

        # Check border distance
        valid_flags = (
            (x_vals >= self.border) & (x_vals < self.w - self.border) &
            (y_vals >= self.border) & (y_vals < self.h - self.border)
        )

        # Check mask (only for coordinates that passed the border check)
        if self.mask_img is not None:
            xs_valid = x_vals[valid_flags]
            ys_valid = y_vals[valid_flags]

            in_bounds = (
                (ys_valid >= 0) & (ys_valid < self.mask_img.shape[0]) &
                (xs_valid >= 0) & (xs_valid < self.mask_img.shape[1])
            )

            mask_ok = np.ones_like(xs_valid, dtype=bool)
            if np.any(in_bounds):
                mask_vals = self.mask_img[ys_valid[in_bounds], xs_valid[in_bounds]]
                mask_ok[in_bounds] = mask_vals != 0

            valid_flags[valid_flags] &= mask_ok

        filtered_coords = coords_array[valid_flags]

        return filtered_coords, valid_flags



def loadRaw(img_path):
    """ Load a raw images such as the DFN NEF or Canon CR2 image. 
    
        Arguments:
            img_path: [str] Path to the image.
    """

    if 'rawpy' in sys.modules:

        # Get raw data from .nef file and get image from it
        # Disable automated levels scaling and image orientation
        raw = rawpy.imread(img_path)
        frame = raw.postprocess(gamma=(1,1), output_bps=16, no_auto_bright=True, no_auto_scale=True, \
            output_color=rawpy.ColorSpace.sRGB, user_flip=0)

        # Convert the image to grayscale
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)

        return frame

    else:
        print("WARNING! Rawpy not installed, cannot load raw images! To enable, run:\npip install rawpy")
        print()
        return None


def loadImage(img_path, flatten=-1):
    """
    Load the given image. Handle loading it using different libraries.

    Arguments:
        img_path: [str] Path to the image.

    Keyword arguments:
        flatten: [int] Convert color image to grayscale if -1. -1 by default.
    """

    if USING_SCIPY_IMREAD:
        img = imread(img_path, flatten)

    else:

        try:
            img = imread(img_path)

            # Convert to grayscale
            if flatten == -1:

                # Convert RGB images to grayscale
                if img.ndim == 3:
                    img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

                # Handle 16 bit images
                elif (img.ndim == 2) and ((img.dtype == np.uint16) or (img.dtype == np.int32)):
                    img = img.astype(np.uint16)

                # Otherwise, just convert the time to 8 bit
                else:
                    img = img.astype(np.uint8)

        except TypeError:
            
            img = imread(img_path)

            # If there more than 16 bits, convert to uint16
            if img.nbytes >= 2**16:
                img = img.astype("uint16")

            # Convert the time to grayscale, making sure to preserve the bit depth
            if img.shape == 3 and flatten == -1:
                img = img.mean(axis=2).astype(img.dtype)

    return img


def saveImage(img_path, img, add_timestamp=False):
    """ Save image to disk.

    Arguments:
        img_path: [str] Image path.
        img: [ndarray] Image as numpy array.
        add_timestamp: [boolean] optionally add a timestamp title to the image

    """

    imsave(img_path, img)
    if add_timestamp is True: 
        my_image = Image.open(img_path)
        try:
            _, height = my_image.size
            image_editable = ImageDraw.Draw(my_image)
            _, fname = os.path.split(img_path)
            splits = fname.split('_')
            dtstr = splits[2] + '_' + splits[3] + '.' + splits[4]
            imgdt = datetime.datetime.strptime(dtstr, '%Y%m%d_%H%M%S.%f')
            title = splits[1] + ' ' + imgdt.strftime('%Y-%m-%d %H:%M:%S UTC') 
            #fnt = ImageFont.truetype("arial.ttf", 15)
            fnt = ImageFont.load_default()
            image_editable.text((15,height-20), title, font=fnt, fill=(255))
        except:
            print('unable to add title')
        my_image.save(img_path)


def binImage(img, bin_factor, method='avg'):
    """ Bin the given image. The binning has to be a factor of 2, e.g. 2, 4, 8, etc.
    This is just a wrapper function for a cythonized function that does the binning.
    
    Arguments:
        img: [ndarray] Numpy array representing an image.
        bin_factor: [int] The binning factor. Has to be a factor of 2 (e.g. 2, 4, 8).

    Keyword arguments:
        method: [str] Binning method.  'avg' by default.
            - 'sum' will sum all values in the binning window and assign it to the new pixel.
            - 'avg' will take the average.

    Return:
        out_img: [ndarray] Binned image.
    """

    input_type = img.dtype

    # Make sure the input image is of the correct type
    if img.dtype != np.uint16:
        img = img.astype(np.uint16)
    
    # Perform the binning
    img = binImageCy(img, bin_factor, method=method)

    # Convert the image back to the input type
    img = img.astype(input_type)

    return img




# Define the fallback function using NumPy
def applyThresholdNumpy(img_avg_sub, stdpixel, k1, j1):
    """Apply thresholding to the image using NumPy.
    
    Arguments:
        img_avg_sub: [ndarray] Image with average subtracted.
        stdpixel: [float] Standard deviation of pixels.
        k1: [float] Multiplication factor for standard deviation.
        j1: [float] Constant to add to the threshold.
    """

    threshold = k1*stdpixel + j1
    img_thresh = np.greater(img_avg_sub, threshold)

    return img_thresh

# Try importing Numba and define the Numba-optimized function if possible
try:
    from numba import njit, prange

    @njit(parallel=True, fastmath=True) # Enable multicore and faster math
    def applyThresholdNumba(img_avg_sub, stdpixel, k1, j1):
        """Apply thresholding to the image using Numba for JIT compilation.
        
        Arguments:
            img_avg_sub: [ndarray] Image with average subtracted.
            stdpixel: [float] Standard deviation of pixels.
            k1: [float] Multiplication factor for standard deviation.
            j1: [float] Constant to add to the threshold.
        """

        height, width = img_avg_sub.shape
        img_thresh = np.empty((height, width), dtype=np.uint8)

        for i in prange(height): # Parallelize outer loop
            for j in range(width):

                threshold = k1*stdpixel[i, j] + j1

                if img_avg_sub[i, j] > threshold:
                    img_thresh[i, j] = 1
                else:
                    img_thresh[i, j] = 0

        return img_thresh

    # If Numba is available, use the Numba-optimized function
    applyImgThreshold = applyThresholdNumba

except ImportError:

    # If Numba is not available, use the fallback NumPy function
    applyImgThreshold = applyThresholdNumpy




def thresholdImg(img, avepixel, stdpixel, k1, j1, ff=False, mask=None, mask_ave_bright=True, border=0):
    """ Threshold the image with given parameters.
    
    Arguments:
        img: [2D ndarray]
        avepixel: [2D ndarray]
        stdpixel: [2D ndarray]
        k1: [float] relative thresholding factor (how many standard deviations above mean the maxpixel image 
            should be)
        j1: [float] absolute thresholding factor (how many minimum absolute levels above mean the maxpixel 
            image should be)

    Keyword arguments:
        ff: [bool] If true, it indicated that the FF file is being thresholded.
        mask: [ndarray] Mask image. None by default.
        mask_ave_bright: [bool] Mask out regions that are 5 sigma brighter in avepixel than the median.
            This gets rid of very bright stars, saturating regions, static bright parts, etc.
        border: [int] Number of pixels to mask out from the border of the image.
    
    Return:
        [ndarray] thresholded 2D image
    """

    # If the FF file is used, then values in max will always be larger than values in average
    if ff:
        img_avg_sub = img - avepixel
    else:
        
        # Subtract input image and average, making sure there are no values below 0 which will wrap around
        img_avg_sub = applyDark(img, avepixel)

    # Compute the thresholded image
    img_thresh = applyImgThreshold(img_avg_sub, stdpixel, k1, j1)

    # Mask out regions that are very bright in stdpixel
    if mask_ave_bright:

        # Use cached star mask if the same stdpixel array is being used
        if (thresholdImg._star_mask_cache is not None 
                and thresholdImg._star_mask_cache_id == id(stdpixel)):
            star_mask = thresholdImg._star_mask_cache
        else:
            # Create a mask for stars (regions that are 3 sigma brighter in stdpixel than the median AND 2 sigma brighter in avepixel than the median)
            star_mask = (stdpixel >= np.min([np.median(stdpixel) + 3*np.std(stdpixel), np.iinfo(stdpixel.dtype).max])) & (avepixel >= np.min([np.median(avepixel) + 2*np.std(avepixel), np.iinfo(avepixel.dtype).max]))

            # Dilate the star mask 2x
            input_type = star_mask.dtype
            star_mask = morph.morphApply(star_mask.astype(np.uint8), [5, 5, 5]).astype(input_type)

            # Cache (only keep one to avoid memory accumulation)
            thresholdImg._star_mask_cache = star_mask
            thresholdImg._star_mask_cache_id = id(stdpixel)

        img_thresh = img_thresh & ~star_mask


    # If the mask was given, set all areas of the thresholded image covered by the mask to false
    if mask is not None:
        if img_thresh.shape == mask.img.shape:
            img_thresh[mask.img == 0] = False

    # Black out pixels near the image border
    if border > 0:
        img_thresh[:border, :] = 0
        img_thresh[-border:, :] = 0
        img_thresh[:, :border] = 0
        img_thresh[:, -border:] = 0

    # The thresholded image is always 8 bit
    return img_thresh.astype(np.uint8)


def thresholdImgWithWeights(img, avepixel, stdpixel, k1, j1, ff=False, mask=None, mask_ave_bright=True, border=0):
    """ Threshold the image with given parameters and also return the signal strength weights.
    
    Arguments:
        img: [2D ndarray]
        avepixel: [2D ndarray]
        stdpixel: [2D ndarray]
        k1: [float] relative thresholding factor (how many standard deviations above mean the maxpixel image 
            should be)
        j1: [float] absolute thresholding factor (how many minimum absolute levels above mean the maxpixel 
            image should be)

    Keyword arguments:
        ff: [bool] If true, it indicated that the FF file is being thresholded.
        mask: [ndarray] Mask image. None by default.
        mask_ave_bright: [bool] Mask out regions that are 5 sigma brighter in avepixel than the median.
            This gets rid of very bright stars, saturating regions, static bright parts, etc.
        border: [int] Number of pixels to mask out from the border of the image.
    
    Return:
        (img_thresh, weights):
            img_thresh: [ndarray] thresholded 2D image
            weights: [ndarray] signal strength image (float32)
    """

    # If the FF file is used, then values in max will always be larger than values in average
    if ff:
        img_avg_sub = img - avepixel
    else:
        
        # Subtract input image and average, making sure there are no values below 0 which will wrap around
        img_avg_sub = applyDark(img, avepixel)

    # Compute the thresholded image
    img_thresh = applyImgThreshold(img_avg_sub, stdpixel, k1, j1)

    # Compute weights: (max - avg)/stdpixel
    stdpixel_safe = np.copy(stdpixel)
    stdpixel_safe[stdpixel_safe == 0] = 1
    weights = img_avg_sub.astype(np.float32)/stdpixel_safe.astype(np.float32)

    # Mask out regions that are very bright in stdpixel
    if mask_ave_bright:

        # Use cached star mask if the same stdpixel array is being used
        if (thresholdImg._star_mask_cache is not None 
                and thresholdImg._star_mask_cache_id == id(stdpixel)):
            star_mask = thresholdImg._star_mask_cache
        else:
            # Create a mask for stars (regions that are 3 sigma brighter in stdpixel than the median) and 2 sigma brighter in avepixel than the median
            star_mask = (stdpixel >= np.min([np.median(stdpixel) + 3*np.std(stdpixel), np.iinfo(stdpixel.dtype).max])) & (avepixel >= np.min([np.median(avepixel) + 2*np.std(avepixel), np.iinfo(avepixel.dtype).max]))

            # Dilate the star mask 2x
            input_type = star_mask.dtype
            star_mask = morph.morphApply(star_mask.astype(np.uint8), [5, 5, 5]).astype(input_type)

            # Cache (only keep one to avoid memory accumulation)
            thresholdImg._star_mask_cache = star_mask
            thresholdImg._star_mask_cache_id = id(stdpixel)

        img_thresh = img_thresh & ~star_mask


    # If the mask was given, set all areas of the thresholded image covered by the mask to false
    if mask is not None:
        if img_thresh.shape == mask.img.shape:
            img_thresh[mask.img == 0] = False

    # Black out pixels near the image border
    if border > 0:
        img_thresh[:border, :] = 0
        img_thresh[-border:, :] = 0
        img_thresh[:, :border] = 0
        img_thresh[:, -border:] = 0

    # The thresholded image is always 8 bit
    return img_thresh.astype(np.uint8), weights

# Initialize star mask cache on the function object
thresholdImg._star_mask_cache = None
thresholdImg._star_mask_cache_id = None
# This decorator caches the thresholded images based on their input parameters
# In addition to the normal parameters, the first argument should be the key which is used a cache key
# To reset the cache, call thresholdImgMemoCache.clearCache()
thresholdImgMemoCache = memoizeManualKeyCache(thresholdImg)
thresholdImgWithWeightsMemoCache = memoizeManualKeyCache(thresholdImgWithWeights)


@memoizeSingle
def thresholdFF(ff, k1, j1, mask=None, mask_ave_bright=False, border=0):
    """ Threshold the FF with given parameters.
    
    Arguments:
        ff: [FF object] input FF image object on which the thresholding will be applied
        k1: [float] relative thresholding factor (how many standard deviations above mean the maxpixel image 
            should be)
        j1: [float] absolute thresholding factor (how many minimum absolute levels above mean the maxpixel 
            image should be)

    Keyword arguments:
        mask: [ndarray] Mask image. None by default.
        mask_ave_bright: [bool] Mask out regions that are 5 sigma brighter in avepixel than the mean.
            This gets rid of very bright stars, saturating regions, static bright parts, etc.
        border: [int] Number of pixels to mask out from the border of the image.
    
    Return:
        [ndarray] thresholded 2D image
    """

    return thresholdImg(ff.maxpixel, ff.avepixel, ff.stdpixel, k1, j1, ff=True, mask=mask, \
        mask_ave_bright=mask_ave_bright, border=border)



def effectiveBitDepth(img, bit_depth):
    """ Return the bit depth that the given image data can actually have.

    The configured bit depth describes the camera, but the data may be stored at a lower depth (e.g. live
    capture always produces 8-bit FF files). Scaling thresholds, cutoffs or the gamma white point with a
    bit depth larger than the image data type can hold would make every pixel look faint, so for integer
    images the bit depth is capped at the number of bits of the data type. Floating-point images carry no
    such information, so the configured value is used for them.

    Arguments:
        img: [ndarray] Image data.
        bit_depth: [int] Configured bit depth (e.g. config.bit_depth).

    Return:
        [int] Effective bit depth of the image data.
    """

    # Cap the bit depth at the size of the integer data type
    if np.issubdtype(img.dtype, np.integer):
        return min(int(bit_depth), 8*img.dtype.itemsize)

    # Floating-point images keep the configured bit depth
    return int(bit_depth)


def gammaCorrectionScalar(intensity, gamma, bp=0, wp=255):
    """ Correct the given intensity for gamma on individual scalar values.
        
    Arguments:
        intensity: [int] Pixel intensity
        gamma: [float] Gamma.

    Keyword arguments:
        bp: [int] Black point.
        wp: [int] White point.

    Return:
        [float] Gamma corrected image intensity.
    """

    if intensity < 0:
        intensity = 0

    x = (intensity - bp)/(wp - bp)

    if x > 0:

        # Compute the corrected intensity
        out = bp + (wp - bp)*(x**(1.0/gamma))

    else:
        out = bp

    return out


def gammaCorrectionImage(intensity, gamma, bp=0, wp=255, out_type=None):
    """ Correct the given image for gamma on numpy arrays (faster than the single pixel function).

    Arguments:
        intensity: [ndarray] Image array.
        gamma: [float] Gamma.

    Keyword arguments:
        bp: [int] Black point.
        wp: [int] White point.
        out_type: [data-type] If given, the output image will be converted to this type. None by default,
            which means the output type will be the same as the input type.

    """

    # If the intensity is a numpy array, save the original type
    orig_type = None
    if isinstance(intensity, np.ndarray):
        orig_type = intensity.dtype

        # Convert the intensity to float if it's not already
        intensity = intensity.astype(np.float32)

    # Clip intensities < 0 to 0
    intensity[intensity < 0] = 0

    # Scale the intensity to 0-1 range
    x = (intensity - bp)/(wp - bp)

    # Scale the gamma to the given range
    out = np.zeros_like(intensity) + bp
    out[x > 0] = bp + (wp - bp)*(x[x > 0]**(1.0/gamma))


    # If the intensity was a numpy array, convert it back to the original type
    if (orig_type is not None) and (out_type is None):

        # Clip the range to the range of the original type if the type is integer (leave float as is)
        if np.issubdtype(orig_type, np.integer):
            out = np.clip(out, 0, np.iinfo(orig_type).max)
        
        # Convert the intensity back to the original type
        out = out.astype(orig_type)

    elif out_type is not None:
        out = out.astype(out_type)

    return out


def applyBrightnessAndContrast(img, brightness, contrast):
    """ Applies brightness and contrast corrections to the image. 
    
    Arguments:
        img: [2D ndarray] Image array.
        brightness: [int] A number in the range -255 to 255.
        contrast: [float] A number in the range -255 to 255.

    Return:
        img: [2D ndarray] Image array with the brightness applied.
    """

    contrast = float(contrast)

    # Compute the contrast factor
    f = (259.0*(contrast + 255.0))/(255*(259 - contrast))

    img_type = img.dtype

    # Convert image to float
    img = img.astype(np.float32)

    # Apply brightness
    img = img + brightness

    # Apply contrast
    img = f*(img - 128.0) + 128.0

    # Clip the values to 0-255 range
    img = np.clip(img, 0, 255)

    # Preserve image type
    img = img.astype(img_type)

    return img 



def displayLevels(images, low_percentile=0.5, high_percentile=99.9):
    """ Compute display levels common to a series of images, as the median of their percentiles. Using the
        same levels for every image avoids the flickering of individually stretched images (e.g. in a
        timelapse) and keeps the changes of the sky brightness visible.

    Arguments:
        images: [list of ndarray] Images, e.g. a sample of the images in the series.

    Keyword arguments:
        low_percentile: [float] Percentile mapped to 0. 0.5 by default.
        high_percentile: [float] Percentile mapped to 255. 99.9 by default.

    Return:
        (low, high): [tuple of float] Display levels.
    """

    levels = [np.percentile(img, [low_percentile, high_percentile]) for img in images]

    return tuple(np.median(levels, axis=0))


def ffDisplayLevels(dir_path, ff_list, n_samples=20):
    """ Compute display levels common to the max pixel images of the given FF files with more than 8 bits,
        from a sample of evenly spaced FF files (see displayLevels).

    Arguments:
        dir_path: [str] Directory with the FF files.
        ff_list: [list] Names of the FF files.

    Keyword arguments:
        n_samples: [int] Number of sampled FF files. 20 by default.

    Return:
        [tuple] (low, high) display levels, None for 8-bit images or if no FF file could be read.
    """

    # Imported here to avoid a circular import
    from RMS.Formats.FFfile import read as readFF

    if not ff_list:
        return None

    ff_sample = [readFF(dir_path, ff_name) for ff_name in ff_list[::max(1, len(ff_list)//n_samples)]]
    images = [ff.maxpixel for ff in ff_sample if ff is not None]

    if (not images) or (images[0].dtype == np.uint8):
        return None

    return displayLevels(images)


def to8bitDisplay(img, levels=None):
    """ Convert an image to 8 bits for display by stretching it between the given levels. 8-bit images are
        returned unchanged.

    Arguments:
        img: [ndarray] Input image.

    Keyword arguments:
        levels: [tuple] (low, high) levels mapped to 0 and 255, see displayLevels. If None, the levels are
            computed from the image itself.

    Return:
        [ndarray] 8-bit image.
    """

    if img.dtype == np.uint8:
        return img

    if levels is None:
        levels = displayLevels([img])

    low, high = levels

    # Avoid division by zero on flat images
    if high <= low:
        high = low + 1

    img_scaled = (img.astype(np.float32) - low)/(high - low)*255

    return np.clip(img_scaled, 0, 255).astype(np.uint8)


def adjustLevels(img_array, minv, gamma, maxv, nbits=None, scaleto8bits=False):
    """ Adjusts levels on image with given parameters.

    Arguments:
        img_array: [ndarray] Input image array.
        minv: [int] Minimum level.
        gamma: [float] gamma value
        Mmaxv: [int] maximum level.

    Keyword arguments:
        nbits: [int] Image bit depth.
        scaleto8bits: [bool] If True, the maximum value will be scaled to 255 and the image will be converted
            to 8 bits.

    Return:
        [ndarray] Image with adjusted levels.

    """

    if nbits is None:
        
        # Get the bit depth from the image type
        nbits = 8*img_array.itemsize


    input_type = img_array.dtype

    # Calculate maximum image level
    max_lvl = 2**nbits - 1.0

    # Limit the maximum level
    if maxv > max_lvl:
        maxv = max_lvl

    # Check that the image adjustment values are in fact given
    if (minv is None) or (gamma is None) or (maxv is None):
        return img_array

    minv = minv/max_lvl
    maxv = maxv/max_lvl
    interval = maxv - minv
    invgamma = 1.0/gamma

    # Make sure the interval is at least 10 levels of difference
    if interval*max_lvl < 10:

        minv *= 0.9
        maxv *= 1.1

        interval = maxv - minv
        


    # Make sure the minimum and maximum levels are in the correct range
    if minv < 0:
        minv = 0

    if maxv*max_lvl > max_lvl:
        maxv = 1.0
    

    img_array = img_array.astype(np.float64)

    # Reduce array to 0-1 values
    img_array = np.divide(img_array, max_lvl)

    # Calculate new levels
    img_array = np.divide((img_array - minv), interval)

    # Cut values lower than 0
    img_array[img_array < 0] = 0

    img_array = np.power(img_array, invgamma)

    img_array = np.multiply(img_array, max_lvl)

    # Convert back to 0-maxval values
    img_array = np.clip(img_array, 0, max_lvl)


    # Scale the image to 8 bits so the maximum value is set to 255
    if scaleto8bits:
        img_array *= 255.0/np.max(img_array)
        img_array = img_array.astype(np.uint8)

    else:

        # Convert the image back to input type
        img_array = img_array.astype(input_type)


    return img_array




class FlatStruct(object):
    def __init__(self, flat_img, dark=None):
        """ Structure containing the flat field.

        Arguments:
            flat_img: [ndarray] Flat field.

        """

        # Convert the flat to float64
        self.flat_img = flat_img.astype(np.float64)

        # Store the original flat
        self.flat_img_raw = np.copy(self.flat_img)

        # Apply the dark, if given
        self.applyDark(dark)

        # Compute the flat median
        self.computeAverage()

        # Fix values close to 0
        self.fixValues()


    def applyDark(self, dark):
        """ Apply a dark to the flat. """

        # Apply a dark frame to the flat, if given
        if dark is not None:
            self.flat_img = applyDark(self.flat_img_raw, dark)
            self.dark_applied = True

        else:
            self.flat_img = np.copy(self.flat_img_raw)
            self.dark_applied = False

        # Compute flat median
        self.computeAverage()

        # Fix values close to 0
        self.fixValues()


    def computeAverage(self):
        """ Compute the reference level. """


        # Bin the flat by a factor of 4 using the average method
        flat_binned = binImage(self.flat_img, 4, method='avg')

        # Take the maximum average level of pixels that are in a square of 1/4*height from the centre
        radius = flat_binned.shape[0]//4
        img_h_half = flat_binned.shape[0]//2
        img_w_half = flat_binned.shape[1]//2
        self.flat_avg = np.max(flat_binned[img_h_half-radius:img_h_half+radius, \
            img_w_half-radius:img_w_half+radius])

        # Make sure the self.flat_avg value is relatively high
        if self.flat_avg < 1:
            self.flat_avg = 1


    def fixValues(self):
        """ Handle values close to 0 on flats. """

        # Make sure there are no values close to 0, as images are divided by flats
        self.flat_img[(self.flat_img < self.flat_avg/10) | (self.flat_img < 10)] = self.flat_avg


    def binFlat(self, binning_factor, binning_method):
        """ Bin the flat. """

        # Bin the processed flat
        self.flat_img = binImage(self.flat_img, binning_factor, binning_method)

        # Bin the raw flat image
        self.flat_img_raw = binImage(self.flat_img_raw, binning_factor, binning_method)



def loadFlat(dir_path, file_name, dtype=None, byteswap=False, dark=None):
    """ Load the flat field image. 

    Arguments:
        dir_path: [str] Directory where the flat image is.
        file_name: [str] Name of the flat field file.

    Keyword arguments:
        dtype: [bool] A given file type fill be force if given (e.g. np.uint16).
        byteswap: [bool] Byteswap the flat image. False by default.

    Return:
        flat_struct: [Flat struct] Structure containing the flat field info.
    """

    # Load the flat image
    flat_img = loadImage(os.path.join(dir_path, file_name), -1)

    # Change the file type if given
    if dtype is not None:
        flat_img = flat_img.astype(dtype)

    # If the flat isn't a 8 bit integer, convert it to uint16
    elif flat_img.dtype != np.uint8:
        flat_img = flat_img.astype(np.uint16)


    if byteswap:
        flat_img = flat_img.byteswap()
        

    # Init a new Flat structure
    flat_struct = FlatStruct(flat_img, dark=dark)

    return flat_struct





def applyFlat(img, flat_struct):
    """ Apply a flat field to the image.

    Arguments:
        img: [ndarray] Image to flat field.
        flat_struct: [Flat struct] Structure containing the flat field.
        

    Return:
        [ndarray] Flat corrected image.

    """

    # Check that the input image and the flat have the same dimensions, otherwise do not apply it
    if img.shape != flat_struct.flat_img.shape:
        return img

    input_type = img.dtype

    # Apply the flat
    img = flat_struct.flat_avg*img.astype(np.float64)/flat_struct.flat_img

    # Limit the image values to image type range
    if np.issubdtype(input_type, np.integer):
        info = np.iinfo(input_type)
    elif np.issubdtype(input_type, np.floating):
        info = np.finfo(input_type)
    else:
        raise TypeError(f"Unsupported dtype: {input_type}")
    img = np.clip(img, info.min, info.max)

    # Make sure the output array is the same as the input type
    img = img.astype(input_type)

    return img



def loadDark(dir_path, file_name, dtype=None, byteswap=False):
    """ Load the dark frame. 

    Arguments:
        dir_path: [str] Path to the directory which contains the dark frame.
        file_name: [str] Name of the dark frame file.

    Keyword arguments:
        dtype: [bool] A given file type fill be force if given (e.g. np.uint16).
        byteswap: [bool] Byteswap the dark. False by default.
    
    Return:
        dark: [ndarray] Dark frame.

    """

    try:

        # If the image is a raw file, load it as such
        if file_name.lower().endswith(".nef") or file_name.lower().endswith(".cr2"):

            # Load the dark from a raw file
            dark = loadRaw(os.path.join(dir_path, file_name))

        else:

            # Load the dark image
            dark = loadImage(os.path.join(dir_path, file_name), -1)

    except OSError as e:
        print('Dark could not be loaded:', e)
        return None


    # Change the file type if given
    if dtype is not None:
        dark = dark.astype(dtype)

    # If the flat isn't a 8 bit integer, convert it to uint16
    if dark.dtype != np.uint8:
        dark = dark.astype(np.uint16)


    if byteswap:
        dark = dark.byteswap()


    return dark



def applyDark(img, dark_img):
    """ Apply the dark frame to an image. 
    
    Arguments:
        img: [ndarray] Input image.
        dark_img: [ndarray] Dark frame.
    """

    # Check that the image sizes are the same
    if img.shape != dark_img.shape:
        return img
    
    # Make sure that the dark is the same dtype as the input image
    if dark_img.dtype != img.dtype:
        dark_img = dark_img.astype(img.dtype)

    # Use cv2.subtract to subtract the images and ensure no negative values
    img = cv2.subtract(img, dark_img)


    return img





def deinterlaceOdd(img):
    """ Deinterlaces the numpy array image by duplicating the odd frame. 
    """
    
    # Deepcopy img to new array
    deinterlaced_image = np.copy(img) 

    deinterlaced_image[1::2, :] = deinterlaced_image[:-1:2, :]

    # Move the image one row up
    deinterlaced_image[:-1, :] = deinterlaced_image[1:, :]
    deinterlaced_image[-1, :] = 0

    return deinterlaced_image



def deinterlaceEven(img):
    """ Deinterlaces the numpy array image by duplicating the even frame. 
    """
    
    # Deepcopy img to new array
    deinterlaced_image = np.copy(img)

    deinterlaced_image[:-1:2, :] = deinterlaced_image[1::2, :]

    return deinterlaced_image



def blendLighten(arr1, arr2):
    """ Blends two image array with lighen method (only takes the lighter pixel on each spot).
    """

    # Store input type
    input_type = arr1.dtype

    arr1 = arr1.astype(np.int64)

    temp = arr1 - arr2
    temp[temp > 0] = 0

    new_arr = arr1 - temp
    new_arr = new_arr.astype(input_type)

    return  new_arr




def deinterlaceBlend(img):
    """ Deinterlaces the image by making an odd and even frame, then blends them by lighten method.
    """

    img_odd_d = deinterlaceOdd(img)
    img_even = deinterlaceEven(img)

    proc_img = blendLighten(img_odd_d, img_even)

    return proc_img




def fillCircle(photom_mask, x_cent, y_cent, radius):

    y_min = math.floor(y_cent - 1.41*radius)
    y_max = math.ceil(y_cent + 1.41*radius)

    if y_min < 0: y_min = 0
    if y_max > photom_mask.shape[0]: y_max = photom_mask.shape[0]

    x_min = math.floor(x_cent - 1.41*radius)
    x_max = math.ceil(x_cent + 1.41*radius)

    if x_min < 0: x_min = 0
    if x_max > photom_mask.shape[1]: x_max = photom_mask.shape[1]

    for y in range(y_min, y_max):
        for x in range(x_min, x_max):

            if ((x - x_cent)**2 + (y - y_cent)**2) <= radius**2:
                photom_mask[y, x] = 1

    return photom_mask



def thickLine(img_h, img_w, x_cent, y_cent, length, rotation, radius):
    """ Given the image size, return the mask where indices which are inside a thick rounded line are 1s, and
    the rest are 0s. The Bresenham algorithm is used to compute line indices.

    Arguments:
        img_h: [int] Image height (px).
        img_w: [int] Image width (px).
        x_cent: [float] X centroid.
        y_cent: [float] Y centroid.
        length: [float] Length of the line segment (px).
        rotation: [float] Rotation of the line (deg).
        radius: [float] Aperture radius (px).

    Return:
        photom_mask: [ndarray] Photometric mask.
    """

    rotation = np.radians(rotation)

    # Compute the bounding box
    x0 = math.floor(x_cent - np.cos(rotation)*length/2.0)
    y0 = math.floor(y_cent - np.sin(rotation)*length/2.0)

    y1 = math.ceil(y_cent + np.sin(rotation)*length/2.0)
    x1 = math.ceil(x_cent + np.cos(rotation)*length/2.0)

    # Init the photom_mask array
    photom_mask = np.zeros((img_h, img_w), dtype=np.uint8)


    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    x, y = x0, y0
    sx = -1 if x0 > x1 else 1
    sy = -1 if y0 > y1 else 1

    if dx > dy:
        err = dx/2.0
        while x != x1:

            photom_mask = fillCircle(photom_mask, int(x), int(y), radius)

            err -= dy
            if err < 0:
                y += sy
                err += dx
            x += sx
    else:
        err = dy/2.0

        while y != y1:

            photom_mask = fillCircle(photom_mask, int(x), int(y), radius)

            err -= dx
            if err < 0:
                x += sx
                err += dy
            y += sy        

    photom_mask = fillCircle(photom_mask, int(x), int(y), radius)

    return photom_mask


def sigmaClippedStd(values, sigma=3.0, max_iter=5):
    """ Robust standard deviation via iterative sigma clipping.

        The plain np.std of a background annulus is inflated by neighbouring stars, cosmic
        rays or hot pixels that leak into the annulus, which corrupts the SNR. Iteratively
        rejecting points more than `sigma` standard deviations from the median yields a
        background noise estimate resistant to such outliers.

    Arguments:
        values: [ndarray] Background pixel values (any shape; flattened internally).

    Keyword arguments:
        sigma: [float] Clipping threshold in standard deviations. Default 3.0.
        max_iter: [int] Maximum clipping iterations. Default 5.

    Return:
        [float] Robust standard deviation. Returns 0.0 if there are no finite values.
    """

    v = np.asarray(values, dtype=np.float64).ravel()
    v = v[np.isfinite(v)]

    if v.size == 0:
        return 0.0

    for _ in range(max_iter):
        med = np.median(v)
        std = np.std(v)

        if std == 0:
            break

        keep = np.abs(v - med) <= sigma*std

        # Stop if nothing was clipped or too few points remain to estimate a std
        if keep.all() or (np.count_nonzero(keep) < 2):
            break

        v = v[keep]

    return float(np.std(v))


def signalToNoise(source_intens, source_px_count, bg_median, bg_std):
    """ Compute the signal to noise ratio using the "CCD equation" (Howell et al., 1989).

    Arguments:
        source_intens: [float] Source intensity (integrated, background subtracted).
        source_px_count: [int] Number of source pixels.
        bg_median: [float] Background median.
        bg_std: [float] Background standard deviation.

    Return:
        [float] Signal to noise ratio.

    Note on stacked images:
        When measured on an avepixel (a per-frame mean/median of N stacked frames),
        source_intens is a per-frame-scaled flux (its sqrt is per-frame source shot noise)
        while bg_std is the noise of the N-frame-averaged background (lower by ~sqrt(N)).
        The two noise terms therefore correspond to different effective exposures, so the
        returned value is neither the single-frame nor the full-integration SNR - it is an
        intermediate measure that is consistent across stars on the same stack and is used
        relatively (fit weighting, the log10(S/N) vs mag trend). It is not an absolute
        radiometric SNR. See the single-frame LM correction in SkyFit photometry for how the
        stack depth is folded back in.
    """

    # Compute the SNR using the "CCD equation" (Howell et al., 1989)
    snr = source_intens/(math.sqrt(source_intens + source_px_count*(bg_median + bg_std**2)))

    return snr



if __name__ == "__main__":

    import time

    import matplotlib.pyplot as plt

    from RMS.Formats import FFfile
    import RMS.ConfigReader as cr


    # Load config file
    config = cr.parse(".config")

    # Generate image data
    img_data = np.zeros(shape=(256, 256))
    for i in range(256):
        img_data[:, i] += i


    plt.imshow(img_data, cmap='gray')
    plt.show()

    # Adjust levels
    img_data = adjustLevels(img_data, 100, 1.2, 240)

    plt.imshow(img_data, cmap='gray')
    plt.show()



    #### Apply the flat

    # Load an FF file
    dir_path = "/home/dvida/Dropbox/Apps/Elginfield RPi RMS data/ArchivedFiles/CA0001_20171018_230520_894458_detected"
    file_name = "FF_CA0001_20171019_092744_161_1118976.fits"

    ff = FFfile.read(dir_path, file_name)

    # Load the default flat
    flat_struct = loadFlat(config.config_file_path, config.flat_file)


    t1 = time.clock()

    # Apply the flat
    img = applyFlat(ff.maxpixel, flat_struct)

    print('Flat time:', time.clock() - t1)

    plt.imshow(img, cmap='gray', vmin=0, vmax=255)
    plt.show()



    ### TEST THICK LINE

    x_cent = 20.1
    y_cent = 20

    rotation = 90
    length = 0
    radius = 2


    indices = thickLine(200, 200, x_cent, y_cent, length, rotation, radius)


    plt.imshow(indices)
    plt.show()