
# RPi Meteor Station
# Copyright (C) 2016 Denis Vida
# 
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
# 
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
# 
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.

from __future__ import print_function, division, absolute_import

import copy
import time
import sys
import os
import argparse
import multiprocessing
import multiprocessing.connection
import signal
import threading

import cv2
import matplotlib.pyplot as plt
import numpy as np
import scipy.optimize as opt
import scipy.ndimage as ndimage
import scipy.ndimage.filters as filters
from scipy.spatial import cKDTree

# RMS imports
import RMS.ConfigReader as cr
from RMS.Formats import FFfile
from RMS.Formats import CALSTARS
from RMS.DetectionTools import loadImageCalibration, binImageCalibration
from RMS.Logger import getLogger
from RMS.Routines import MaskImage
from RMS.Routines import Image
from RMS.Routines.PSFFitCy import twoDGaussianResidual
from RMS.Routines import SkyNoise
from RMS.QueuedPool import QueuedPool
from RMS.Misc import setMultiprocessingStartMethod

# Morphology - Cython init
import pyximport
pyximport.install(setup_args={'include_dirs':[np.get_include()]})
#import RMS.Routines.MorphCy as morph
from RMS.Routines.DynamicFTPCompressionCy import FFMimickInterface
from RMS.Formats.FrameBuffer import chunkImages


# Get the logger from the main module
log = getLogger("rmslogger")


# Reference background noise (robust sigma, in ADU) below which the detection intensity
# thresholds are not inflated. The base thresholds are tuned for ~8-bit sky noise; for higher
# bit depth images the thresholds are scaled by how much noisier the background actually is
# relative to this reference, so the detection adapts to the real signal range rather than the
# nominal container bit depth (e.g. low-signal 16-bit EMCCD data is not over-suppressed).
INTENS_THRESH_REF_SIGMA = 100.0



def extractStars(img, img_median=None, mask=None, gamma=1.0, max_star_candidates=1000, border=10,
                 neighborhood_size=10, intensity_threshold=18,
                 segment_radius=4, roundness_threshold=0.5, max_feature_ratio=0.8, bit_depth=8, debug=False,
                 extra_info=None, show_candidates=False):
    """ Extracts stars on a given image by searching for local maxima and applying PSF fit for star 
        confirmation.

    Arguments:
        img: [ndarray] Image data.

    Keyword arguments:
        img_median: [float] Median value of the image. If not given, it will be computed.
        mask: [ndarray] Mask image. None by default.
        gamma: [float] Gamma correction factor for the image.
        max_star_candidates: [int] Maximum number of star candidates to process. If the number of 
            candidates is larger than this number, the image will be skipped.
        border: [int] apply a mask on the detections by removing all that are too close to the given image 
            border (in pixels)
        neighborhood_size: [int] size of the neighbourhood for the maximum search (in pixels)
        intensity_threshold: [float] a threshold for cutting the detections which are too faint (0-255)
        segment_radius: [int] Radius (in pixels) of image segment around the detected star on which to 
            perform the fit.
        roundness_threshold: [float] Minimum ratio of 2D Gaussian sigma X and sigma Y to be taken as a stars
            (hot pixels are narrow, while stars are round).
        max_feature_ratio: [float] Maximum ratio between 2 sigma of the star and the image segment area.
        bit_depth: [int] Bit depth of the image. 8 bits by default. For integer images it is capped at the
            size of the data type (see Image.effectiveBitDepth).
        debug: [bool] Log the number of threshold passers, candidates and fitted stars. False by default.
        show_candidates: [bool] Show the raw star candidates before PSF fitting and the successfully fitted
            stars afterwards. False by default.
    
    Return:
        x2, y2, background, intensity, fwhm: [list of ndarrays]
            - x2: X axis coordinates of the star
            - y2: Y axis coordinates of the star
            - background: background intensity
            - intensity: intensity of the star
            - Gaussian Full width at half maximum (FWHM) of fitted stars

    """


    # Compute the image median if not given
    if img_median is None:
        img_median = np.median(img)

    # Apply a mean filter to the image to reduce noise
    img_convolved = ndimage.filters.convolve(img, weights=np.full((2, 2), 1.0/4))

    # Locate local maxima on the image
    img_max = filters.maximum_filter(img_convolved, neighborhood_size)
    maxima = (img_convolved == img_max)
    img_min = filters.minimum_filter(img_convolved, neighborhood_size)

    # Cap the bit depth at what the image data type can hold (e.g. 8-bit data with a larger config value)
    bit_depth = Image.effectiveBitDepth(img, bit_depth)

    # Scale the detection threshold to the image's actual background noise rather than the
    # nominal container bit depth. The base thresholds are tuned for ~8-bit sky noise; for
    # higher bit depth images they are inflated in proportion to how much noisier the background
    # actually is, so low-signal high-bit-depth data (e.g. 16-bit EMCCD) is not over-suppressed.
    # 8-bit images keep their original thresholds exactly.
    if bit_depth > 8:
        bg_sigma = 1.4826*np.median(np.abs(img.astype(np.float32) - img_median))
        threshold_scale = max(1.0, bg_sigma/INTENS_THRESH_REF_SIGMA)
    else:
        threshold_scale = 1.0

    intensity_threshold_scaled = intensity_threshold*threshold_scale
    diff = ((img_max - img_min) > intensity_threshold_scaled)
    
    if debug:
        log.debug(f"[extractStars] Threshold passer pixels (intensity difference > {intensity_threshold_scaled}): {np.sum(diff)}")

    maxima[diff == 0] = 0

    # Apply a border mask. The masked pixels are set to False directly and not with MaskImage.applyMask,
    #   which sets them to the mean of the unmasked ones: maxima is a boolean array, so that mean is a
    #   small positive number and the masked pixels would be marked as maxima instead of being removed.
    maxima[:border,:] = False
    maxima[-border:,:] = False
    maxima[:,:border] = False
    maxima[:,-border:] = False

    # Remove all detections close to the mask image
    if mask is not None:
        erosion_kernel = np.ones((5, 5), mask.img.dtype)
        mask_eroded = cv2.erode(mask.img, erosion_kernel, iterations=1)

        # The mask is skipped when it has another size, as MaskImage.maskImage does
        if mask_eroded.shape == maxima.shape:
            maxima[mask_eroded == 0] = False


    # Find and label the maxima
    labeled, num_objects = ndimage.label(maxima)

    if debug:
        log.debug(f"[extractStars] Star candidates (local maxima) to fit: {num_objects} (limit {max_star_candidates})")

    # Store the raw candidate count if requested
    if extra_info is not None:
        extra_info['num_candidates'] = num_objects

    # Skip the image early if there are too many maxima and no candidate plot was requested
    if (num_objects > max_star_candidates) and (not show_candidates):
        log.warning('Too many candidate stars to process! {:d}/{:d}'.format(num_objects, max_star_candidates))
        return False

    # Find centres of mass of each labeled objects
    xy = np.array(ndimage.center_of_mass(img_convolved, labeled, range(1, num_objects + 1)))

    # Remove all detection on the border
    #xy = xy[np.where((xy[:, 1] > border) & (xy[:,1] < ff.ncols - border) & (xy[:,0] > border) & (xy[:,0] < ff.nrows - border))]

    # Unpack star coordinates
    y_init, x_init = np.hsplit(xy, 2)

    # Compensate for half-pixel shift caused by the 2x2 mean filter
    # Flatten to get scalars - hsplit returns (n,1) column arrays
    x_init = x_init.flatten() + 0.5
    y_init = y_init.flatten() + 0.5

    # Plot all raw candidates before the PSF fit
    if show_candidates:
        plotStars(
            img, x_init, y_init, bit_depth=bit_depth,
            title='Star candidates before PSF fitting ({:d})'.format(num_objects)
        )

    # Skip PSF fitting if the diagnostic plot showed more candidates than the configured limit
    if num_objects > max_star_candidates:
        log.warning('Too many candidate stars to process! {:d}/{:d}'.format(num_objects, max_star_candidates))
        return False

    # Fit a PSF to each star on the raw image
    (
        x_arr, y_arr, amplitude, intensity, 
        sigma_y_fitted, sigma_x_fitted, background, snr, saturated_count
    ) = fitPSF(
        img, img_median, x_init, y_init, 
        gamma=gamma,
        segment_radius=segment_radius, roundness_threshold=roundness_threshold, 
        max_feature_ratio=max_feature_ratio, bit_depth=bit_depth
        )

    # Compare all raw candidates with the stars which passed PSF fitting
    if show_candidates:
        plotStars(
            img, x_init, y_init, bit_depth=bit_depth,
            title='PSF fitting result ({:d}/{:d} fitted)'.format(len(x_arr), num_objects),
            x_fitted=x_arr, y_fitted=y_arr
        )
    
    # x_arr, y_arr, amplitude, intensity = list(x), list(y), [], [] # Skip PSF fit

    # # Plot stars after PSF fit filtering
    # plotStars(ff, x_arr, y_arr)
    

    # The FWHM of a round star with the mean (quadratic) sigma of the two axes. (The square root of the sum of
    #   the squares, without the factor of 2, gave a FWHM larger by sqrt(2), see CALSTARS.writeCALSTARS)
    sigma_x_fitted = np.array(sigma_x_fitted)
    sigma_y_fitted = np.array(sigma_y_fitted)
    sigma_fitted = np.sqrt((sigma_x_fitted**2 + sigma_y_fitted**2)/2.0)
    fwhm = 2.355*sigma_fitted

    if debug:
        log.debug(f"[extractStars] Successfully fitted stars (survived PSF fit): {len(x_arr)}")

    return x_arr, y_arr, amplitude, intensity, fwhm, background, snr, saturated_count


def extractStarsAuto(img, mask=None, 
        max_star_candidates=1500, segment_radius=8, 
        min_stars_detect=50, max_stars_detect=150,
        bit_depth=8,
        verbose=False
        ):
    """ Automatically tried to extract stars from the given image by trying different intensity thresholds.
    
    Arguments:
        img: [ndarray] Image data.

    Keyword arguments:
        mask: [ndarray] Mask image. None by default.
        max_star_candidates: [int] Maximum number of star candidates when trying an intensity threshold.
            If there are too many, PSF fitting would take too long.
        segment_radius: [int] Radius (in pixels) of image segment around the detected star on which to 
            perform the fit.
        min_stars_detect: [int] Minimum number of stars retrieved with a given intensity threshold before
            a new one is tried.
        max_stars_detect: [int] Maximum number of stars to be detected before the process is stopped.
        bit_depth: [int] Bit depth of the image. 8 bits by default.
        verbose: [bool] Print verbose output.
    
    """

    # Precompute the median of the image
    img_median = np.median(img)

    x_data = []
    y_data = []
    amplitude = []
    intensity = []
    fwhm = []

    # Try different intensity thresholds until the greatest number of stars is found.
    # These are the 8-bit reference thresholds; extractStars() scales them to the image's
    # background noise internally (see INTENS_THRESH_REF_SIGMA), so they must not be scaled here.
    intens_thresh_list = [70, 50, 40, 30, 20, 10, 5]

    # Repeat the process until the number of returned stars falls within the range
    min_stars_detect = 50
    max_stars_detect = 150
    for intens_thresh in intens_thresh_list:

        if verbose:
            print("Detecting stars with intensity threshold (8-bit reference): ", intens_thresh)

        status = extractStars(img, img_median=img_median, mask=mask, 
                                max_star_candidates=max_star_candidates, segment_radius=segment_radius, 
                                intensity_threshold=intens_thresh, bit_depth=bit_depth)

        if status == False:
            continue

        x_data, y_data, amplitude, intensity, fwhm, background, snr, saturated_count = status
        x_data = np.array(x_data)
        y_data = np.array(y_data)

        if len(x_data) < min_stars_detect:

            if verbose:
                print("Skipping, the number of stars {:d} outside {:d} - {:d} range".format(
                    len(x_data), min_stars_detect, max_stars_detect))
            
            continue
        
        elif len(x_data) > max_stars_detect:
            
            # If too many stars are found even with the first very high threshold, take that solution
            break

        else:
            break


    return x_data, y_data, amplitude, intensity, fwhm, background, snr, saturated_count


def extractStarsFF(
        ff_dir, ff_name,
        flat_struct=None, dark=None, mask=None,
        config=None,
        border=10,
        max_global_intensity=150,
        neighborhood_size=10, intensity_threshold=18,
        segment_radius=4, roundness_threshold=0.5, max_feature_ratio=0.8,
        extra_info=None, show_candidates=False
        ):
    """ Extracts stars on a given FF bin by searching for local maxima and applying PSF fit for star 
        confirmation.

        Source of one part of the code: 
    http://stackoverflow.com/questions/9111711/get-coordinates-of-local-maxima-in-2d-array-above-certain-value
    
    Arguments:
        ff_dir: [str] Path to directory where FF files are.
        ff_name: [str] Name of the FF file.
        config: [config object] configuration object (loaded from the .config file)
        max_global_intensity: [int] maximum mean intensity of an image before it is discarded as too bright
        border: [int] apply a mask on the detections by removing all that are too close to the given image 
            border (in pixels)
        neighborhood_size: [int] size of the neighbourhood for the maximum search (in pixels)
        intensity_threshold: [float] a threshold for cutting the detections which are too faint (0-255)
        flat_struct: [Flat struct] Structure containing the flat field. None by default.
        dark: [ndarray] Dark frame. None by default.
        mask: [ndarray] Mask image. None by default.
        show_candidates: [bool] Show the raw star candidates before PSF fitting and the successfully fitted
            stars afterwards. False by default.
        extra_info: [dict] If given, filled with the number of star candidates ('num_candidates') and the S/N of
            the stars against the sky with a noise factor of 1 ('snr_sky', SkyNoise.backgroundLimitedSNR: the
            intensity over the scatter of the sky around the star times the square root of the star area). The
            S/N of a CALSTARS file of version CALSTARS.SNR_VERSION is it divided by the noise factor of the
            night (measureNightSkyNoise). The returned S/N is the one of the CCD equation, as before.

    Return:
        x2, y2, background, intensity, fwhm: [list of ndarrays]
            - x2: X axis coordinates of the star
            - y2: Y axis coordinates of the star
            - background: background intensity
            - intensity: intensity of the star
            - Gaussian Full width at half maximum (FWHM) of fitted stars
    """

    # This will be returned if there was an error
    error_return = [[], [], [], [], [], [], [], [], []]

    # Load parameters from config if given
    if config is not None:
        max_global_intensity = config.max_global_intensity
        border = config.border
        neighborhood_size = config.neighborhood_size
        intensity_threshold = config.intensity_threshold
        segment_radius = config.segment_radius
        roundness_threshold = config.roundness_threshold
        max_feature_ratio = config.max_feature_ratio
        
    # Load the FF bin file
    ff = FFfile.read(ff_dir, ff_name)


    # If the FF file could not be read, skip star extraction
    if ff is None:
        return error_return


    # Apply the dark frame
    if dark is not None:
        ff.avepixel = Image.applyDark(ff.avepixel, dark)

    # Apply the flat
    if flat_struct is not None:
        ff.avepixel = Image.applyFlat(ff.avepixel, flat_struct)

    # The calibrated average before the mask, for the scatter of the sky around the stars (the masked pixels are
    #   zero)
    avepixel_calibrated = np.copy(ff.avepixel)

    # Mask the FF file
    if mask is not None:
        ff = MaskImage.applyMask(ff, mask, ff_flag=True)


    # Calculate image mean and stddev
    img_median = np.median(ff.avepixel)

    # Get the bit depth of the image data (capped at the data type size) before converting it to float
    bit_depth = Image.effectiveBitDepth(ff.avepixel, config.bit_depth)

    # Check if the image is too bright and skip the image (scale the cutoff to the image bit depth)
    if img_median > max_global_intensity*(2**(bit_depth - 8)):
        return error_return

    # Get the image data from the average pixel image
    img = ff.avepixel.astype(np.float32)


    # Find the stars in the image
    status = extractStars(
        img, img_median=img_median,
        mask=mask, gamma=config.gamma,
        max_star_candidates=config.max_stars, border=border,
        neighborhood_size=neighborhood_size, intensity_threshold=intensity_threshold,
        segment_radius=segment_radius, roundness_threshold=roundness_threshold,
        max_feature_ratio=max_feature_ratio, bit_depth=bit_depth,
        extra_info=extra_info, show_candidates=show_candidates
    )

    # If the star extraction failed, return an empty list
    if status is False:
        return error_return
    
    # Unpack the star data
    x_arr, y_arr, amplitude, intensity, fwhm, background, snr, saturated_count = status

    # The S/N of the stars against the sky with a noise factor of 1, for the S/N of the CALSTARS file
    if extra_info is not None:
        extra_info['snr_sky'] = [float(value) for value in SkyNoise.backgroundLimitedSNR(avepixel_calibrated,
            x_arr, y_arr, intensity, fwhm, gamma=config.gamma, bit_depth=bit_depth, noise_factor=1.0)]


    log.debug('extracted ' + str(len(x_arr)) + ' stars from ' + ff_name)
    return ff_name, x_arr, y_arr, amplitude, intensity, fwhm, background, snr, saturated_count


def chunkStartTime(img_handle):
    """ Return the time of the first frame of the current chunk of the image handle.

    Arguments:
        img_handle: [FrameInterface instance] Image data handle.

    Return:
        [datetime] Time of the first frame of the current chunk.
    """

    # Read the time of the first frame of the chunk directly where possible, as the chunk time computed by
    #   currentTime goes through a float and can be off by a microsecond (which changes the FF name)
    if hasattr(img_handle, 'chunk_frames'):
        first_frame = img_handle.current_frame_chunk*img_handle.chunk_frames
        return img_handle.currentFrameTime(frame_no=first_frame, dt_obj=True)

    return img_handle.currentTime(dt_obj=True, beginning=True)


def extractStarsImgHandle(img_handle,
        flat_struct=None, dark=None, mask=None,
        config=None, 
        border=10,
        max_global_intensity=150, 
        neighborhood_size=10, intensity_threshold=18, 
        segment_radius=4, roundness_threshold=0.5, max_feature_ratio=0.8,
        debug=False, chunk_callback=None, chunk_range=None, extra_info=None
    ):

    """ Extracts stars on a given image handle by searching for local maxima and applying PSF fit for star 
        confirmation.

    Arguments:
        img_handle: [FrameInterface instance] Image data handle.

    Keyword arguments:
        flat_struct: [Flat struct] Structure containing the flat field. None by default.
        dark: [ndarray] Dark frame. None by default.
        mask: [ndarray] Mask image. None by default.
        config: [config object] configuration object (loaded from the .config file)
        max_global_intensity: [int] maximum mean intensity of an image before it is discarded as too bright
        border: [int] apply a mask on the detections by removing all that are too close to the given image 
            border (in pixels)
        neighborhood_size: [int] size of the neighbourhood for the maximum search (in pixels)
        intensity_threshold: [float] a threshold for cutting the detections which are too faint (0-255)
        segment_radius: [int] Radius (in pixels) of image segment around the detected star on which to 
            perform the fit.
        roundness_threshold: [float] Minimum ratio of 2D Gaussian sigma X and sigma Y to be taken as a stars
            (hot pixels are narrow, while stars are round).
        max_feature_ratio: [float] Maximum ratio between 2 sigma of the star and the image segment area.
        chunk_callback: [callable] Called as chunk_callback(img_handle, ff) after every chunk is loaded,
            before any calibration is applied. If it returns a name, that name is used as the FF name of the
            chunk. None by default.
        chunk_range: [tuple] (first chunk, end chunk) of the chunks to extract the stars from, e.g. those of a
            segment of the input (see RMS.Formats.FrameBuffer). None by default (all chunks).
        extra_info: [dict] If given, the S/N of the stars is the S/N against the sky with the noise of the star
            extractor measured on the chunks (for a CALSTARS file of version CALSTARS.SNR_VERSION), and
            'snr_noise' is set to that noise (the snr_noise of CALSTARS.writeCALSTARS), or to None if it could
            not be measured (the S/N of the CCD equation is kept). None by default.

    Return:
        star_list: [list] Stars of every chunk in the CALSTARS format: [[ff_name, [(Y, X, IntensSum, Ampltd,
            FWHM, BgLvl, SNR, NSatPx), ...]], ...]. Empty if no stars were found.
    """

    # Load parameters from config if given
    if config is not None:
        max_global_intensity = config.max_global_intensity
        border = config.border
        neighborhood_size = config.neighborhood_size
        intensity_threshold = config.intensity_threshold
        segment_radius = config.segment_radius
        roundness_threshold = config.roundness_threshold
        max_feature_ratio = config.max_feature_ratio

    # The settings of the extraction of every chunk, and the calibration as the chunks are binned
    settings = {
        'max_global_intensity': max_global_intensity, 'border': border, 'neighborhood_size': neighborhood_size,
        'intensity_threshold': intensity_threshold, 'segment_radius': segment_radius,
        'roundness_threshold': roundness_threshold, 'max_feature_ratio': max_feature_ratio, 'debug': debug,
    }
    settings, mask, dark, flat_struct = chunkSettings(img_handle, config, settings, mask=mask, dark=dark,
                                                      flat_struct=flat_struct)


    star_list = []

    # The chunks to go through, all of them by default
    first_chunk, end_chunk = chunk_range if (chunk_range is not None) else (0, img_handle.total_fr_chunks)

    # The S/N of the stars against the sky of every chunk with stars, and the noise factors and flux floors of the
    #   star extractor measured on up to max_noise_chunks chunks spread evenly over the chunks (if requested)
    snr_sky_list = []
    factors = []
    floors = []
    max_noise_chunks = 20
    noise_attempts = 0
    missed_samples = 0
    n_chunks = end_chunk - first_chunk
    if n_chunks > 0:
        sample_indices = set(np.round(np.linspace(first_chunk, end_chunk - 1,
            min(n_chunks, max_noise_chunks))).astype(int))
    else:
        sample_indices = set()

    # Start from the first chunk
    img_handle.setFrame(first_chunk*getattr(img_handle, 'chunk_frames', 0))
    if hasattr(img_handle, 'current_frame_chunk'):
        img_handle.current_frame_chunk = first_chunk

    # Go through the chunks in the image handle
    for chunk_no in range(first_chunk, end_chunk):

        # Advance to the next chunk at the top of the loop, so skipped chunks can never be loaded twice
        if chunk_no > first_chunk:
            img_handle.nextChunk()

        print("Processing chunk {:d}/{:d}".format(chunk_no+1, img_handle.total_fr_chunks))

        # Load one video frame chunk
        ff_tmp = img_handle.loadChunk()

        # Pass the uncalibrated chunk to the callback (e.g. to save its images)
        chunk_name = None
        if chunk_callback is not None:
            chunk_name = chunk_callback(img_handle, ff_tmp)

        # The stars of the chunk, kept in the CALSTARS format
        status = chunkStars(ff_tmp.avepixel, config, settings, dark=dark, flat_struct=flat_struct, mask=mask)
        entry = chunkStarEntry(img_handle, config, settings, status, chunk_name)
        if entry is not None:
            star_list.append(entry)

        # Measure the background-limited S/N of the stars (noise_factor=1) and sample chunks for the extractor sky
        #   noise, if the S/N against the sky was requested
        if extra_info is not None:

            # Sample evenly across the chunks, bounded strictly to <= max_noise_chunks attempts. If a scheduled
            #   chunk has too few usable stars (or none), carry that slot forward to the next eligible chunk
            scheduled = chunk_no in sample_indices
            measure_noise = False
            if entry is not None:
                fwhm_arr = np.asarray(status[4], dtype=np.float64)
                sat_arr = np.asarray(status[7], dtype=np.float64)
                good = (fwhm_arr > 0) & (sat_arr <= 0)
                measure_noise = (scheduled or (missed_samples > 0)) and (len(fwhm_arr) >= 5) and np.any(good) \
                    and (noise_attempts < max_noise_chunks)

            if measure_noise and (not scheduled):
                missed_samples -= 1
            elif (not measure_noise) and scheduled:
                missed_samples += 1

            if entry is not None:
                snr_sky, noise = chunkSkySNR(ff_tmp.avepixel, config, settings, status, dark=dark,
                    flat_struct=flat_struct, mask=mask, measure_noise=measure_noise, seed=noise_attempts)
                snr_sky_list.append(snr_sky)

                if measure_noise:
                    noise_attempts += 1
                    if np.isfinite(noise['noise_factor']):
                        factors.append(noise['noise_factor'])
                        floors.append(noise['flux_floor'] if np.isfinite(noise['flux_floor'])
                                      else SkyNoise.FLUX_FLOOR_FF)


    # Go back to the first chunk (the chunk counter wraps around)
    img_handle.nextChunk()

    # Replace the CCD-equation S/N with background-limited S/N when extra_info was requested and noise
    #   could be measured on the sampled chunks
    if extra_info is not None:
        if factors and hasSkySNR(star_list, snr_sky_list):
            snr_noise = {
                'noise_factor': float(np.median(factors)),
                'flux_floor': float(np.median(floors)),
                'n_ff': len(factors)
            }
            log.info("Noise factor {:.3f}, flux floor {:.3f} ({:d} chunks)".format(
                snr_noise['noise_factor'], snr_noise['flux_floor'], snr_noise['n_ff']))
            star_list = applyNightSkyNoise(star_list, snr_sky_list, snr_noise['noise_factor'])
            extra_info['snr_noise'] = snr_noise
        else:
            extra_info['snr_noise'] = None

    # Replace the CCD-equation S/N with background-limited S/N when extra_info was requested and noise
    #   could be measured on the sampled chunks
    if extra_info is not None:
        if factors and hasSkySNR(star_list, snr_sky_list):
            snr_noise = {
                'noise_factor': float(np.median(factors)),
                'flux_floor': float(np.median(floors)),
                'n_ff': len(factors)
            }
            log.info("Noise factor {:.3f}, flux floor {:.3f} ({:d} chunks)".format(
                snr_noise['noise_factor'], snr_noise['flux_floor'], snr_noise['n_ff']))
            star_list = applyNightSkyNoise(star_list, snr_sky_list, snr_noise['noise_factor'])
            extra_info['snr_noise'] = snr_noise
        else:
            extra_info['snr_noise'] = None

    return star_list


def chunkSettings(img_handle, config, settings, mask=None, dark=None, flat_struct=None):
    """ The settings of the star extraction of the chunks of an input with the scales of its images, and the
        calibration as its chunks are binned.

    Arguments:
        img_handle: [FrameInterface instance] Image data handle.
        config: [Config] Configuration object.
        settings: [dict] The settings of the extraction (see extractStarsImgHandle).

    Keyword arguments:
        mask, dark, flat_struct: Calibration, at the full image size. None by default.

    Return:
        settings, mask, dark, flat_struct: The settings with the scales ('bin_factor', 'intens_factor',
            'level_factor', 'bit_depth'), and the calibration as the chunks are binned.
    """

    settings = dict(settings)

    # Frame interface inputs are binned for detection, so bin copies of the calibration images to match them
    #   (the originals are also used by the meteor detection, which bins them itself)
    bin_factor = 1
    if (img_handle.input_type != 'ff') and (config.detection_binning_factor > 1):
        bin_factor = config.detection_binning_factor
        mask, dark, flat_struct = binImageCalibration(config, copy.deepcopy(mask), dark,
                                                      copy.deepcopy(flat_struct))

    # The integrated intensity of stars on averaged binned images is reduced by the number of binned pixels,
    #   the pixel levels of summed binned images are increased by it
    intens_factor = bin_factor**2 if config.detection_binning_method == 'avg' else 1
    level_factor = bin_factor**2 if config.detection_binning_method == 'sum' else 1

    # Summed binned images have more bits than the data (e.g. 4 more for 4x4), which sets the saturation level
    bit_depth = config.bit_depth + int(round(np.log2(level_factor)))

    settings.update({'bin_factor': bin_factor, 'intens_factor': intens_factor, 'level_factor': level_factor,
                     'bit_depth': bit_depth})

    return settings, mask, dark, flat_struct


def chunkStars(avepixel, config, settings, dark=None, flat_struct=None, mask=None):
    """ Extract the stars of a chunk from its average image, with the dark, the flat and the mask applied.

    Arguments:
        avepixel: [ndarray] The average image of the chunk (not changed).
        config: [Config] Configuration object.
        settings: [dict] The settings of the extraction (see chunkSettings).

    Keyword arguments:
        dark, flat_struct, mask: Calibration, as the chunk is binned. None by default.

    Return:
        The stars as extractStars returns them, False if the extraction failed, None if the image is too bright.
    """

    # Extract the image to work on. Copy it, as masking modifies the image in place and the chunk may be
    # cached by the image handle
    avepixel = np.copy(avepixel)


    # Apply the dark frame
    if dark is not None:
        avepixel = Image.applyDark(avepixel, dark)

    # Apply the flat
    if flat_struct is not None:
        avepixel = Image.applyFlat(avepixel, flat_struct)

    # Mask the FF file
    if mask is not None:
        avepixel = MaskImage.applyMask(avepixel, mask, ff_flag=False)


    # Calculate image mean and stddev
    img_median = np.median(avepixel)

    # The limit of the median brightness, scaled to the bit depth of the image data (capped at the data type size,
    #   e.g. 8-bit data with a larger config value) and to summed binned pixels
    data_bit_depth = Image.effectiveBitDepth(avepixel, config.bit_depth)
    max_median = settings['max_global_intensity']*(2**(data_bit_depth - 8))*settings['level_factor']

    if settings['debug']:
        log.debug(f"[extractStarsImgHandle] Image median brightness: {img_median:.2f} (max allowed: "
                  f"{max_median})")

    # Check if the image is too bright and skip the image
    if img_median > max_median:
        return None

    # Get the image data from the average pixel image
    img = avepixel.astype(np.float32)

    # Extract stars from the average pixel image
    return extractStars(
        img, img_median=img_median,
        mask=mask, gamma=config.gamma,
        max_star_candidates=config.max_stars, border=settings['border'],
        neighborhood_size=settings['neighborhood_size'], intensity_threshold=settings['intensity_threshold'],
        segment_radius=settings['segment_radius'], roundness_threshold=settings['roundness_threshold'],
        max_feature_ratio=settings['max_feature_ratio'], bit_depth=settings['bit_depth'], debug=settings['debug']
    )


def chunkStarEntry(img_handle, config, settings, status, chunk_name=None):
    """ The stars of a chunk in the CALSTARS format, at the full image size, under the name of the chunk.

    Arguments:
        img_handle: [FrameInterface instance] Image data handle, at the chunk (for its time).
        config: [Config] Configuration object.
        settings: [dict] The settings of the extraction (see chunkSettings).
        status: The stars as chunkStars returns them.

    Keyword arguments:
        chunk_name: [str] Name of the chunk, e.g. given by the chunk callback. None by default (an FF name from
            the time of the chunk).

    Return:
        [list] [ff_name, [(Y, X, IntensSum, Ampltd, FWHM, BgLvl, SNR, NSatPx), ...]], None if the image is too
            bright or the extraction failed.
    """

    # A chunk too bright, or the extraction failed
    if status is None:
        print("    Image too bright, skipping chunk.")
        return None
    if status is False:
        return None

    # Unpack the star data
    x_arr, y_arr, amplitude, intensity, fwhm, background, snr, saturated_count = status


    # Use the name given by the callback, otherwise construct an FF name from the chunk time
    if chunk_name is not None:
        ff_name = chunk_name
    else:
        ff_name = FFfile.constructFFName(config.stationID, chunkStartTime(img_handle))

    # One line per chunk. The stars are not printed, as the continuous processing of video files would
    #   write tens of thousands of lines per file into the system log
    print("{:s}: {:d} stars in {} frames".format(ff_name, len(x_arr), getattr(img_handle, 'chunk_frames',
                                                                               'N/A')))


    # Rescale the stars extracted on binned images to the full image size, as the meteor centroids.
    #   Pixel centres are at integer coordinates, so the binned pixel i covers the full size pixels
    #   bin_factor*i to bin_factor*i + bin_factor - 1 and its centre is offset by (bin_factor - 1)/2
    bin_factor = settings['bin_factor']
    bin_offset = (bin_factor - 1)/2.0
    y_arr = np.array(y_arr)*bin_factor + bin_offset
    x_arr = np.array(x_arr)*bin_factor + bin_offset
    fwhm = np.array(fwhm)*bin_factor
    intensity = np.array(intensity)*settings['intens_factor']

    # The peak and background levels of the full size pixels
    amplitude = np.array(amplitude)/settings['level_factor']
    background = np.array(background)/settings['level_factor']

    # CALSTARS format: Y(0) X(1) IntensSum(2) Ampltd(3) FWHM(4) BgLvl(5) SNR(6) NSatPx(7)
    # Note: intensity=IntensSum (integrated), amplitude=Ampltd (peak)
    return [ff_name, list(zip(y_arr, x_arr, intensity, amplitude, fwhm, background, snr, saturated_count))]


def chunkSkySNR(avepixel, config, settings, status, dark=None, flat_struct=None, mask=None, measure_noise=False,
        seed=0):
    """ The S/N against the sky (with a noise factor of 1) of the stars of a chunk, and optionally the noise of the
        star extractor measured on the chunk, for a CALSTARS file with the S/N against the sky.

    Arguments:
        avepixel: [ndarray] The average image of the chunk, as given to chunkStars (not changed).
        config: [Config] Configuration object.
        settings: [dict] The settings of the extraction (see chunkSettings).
        status: The stars of the chunk as chunkStars returns them (on the image of the chunk).

    Keyword arguments:
        dark, flat_struct, mask: Calibration, as the chunk is binned. None by default.
        measure_noise: [bool] Measure the noise of the star extractor on the chunk (SkyNoise.extractorNoise).
            False by default.
        seed: [int] Seed of the test stars of the noise measurement. 0 by default.

    Return:
        (snr_sky, noise): [tuple] The S/N of every star against the sky (list), and the result of
            SkyNoise.extractorNoise (None if not measured).
    """

    x_arr, y_arr, _, intensity, fwhm, _, _, saturated_count = status

    # The calibrated image the stars were measured on, before the mask
    raw_img = avepixel
    img = np.copy(avepixel)
    if dark is not None:
        img = Image.applyDark(img, dark)
    if flat_struct is not None:
        img = Image.applyFlat(img, flat_struct)

    # Measure on a float copy, as chunkStars extracts the stars from one: the bit depth of the settings is then not
    #   capped at the data type (see Image.effectiveBitDepth), so the S/N against the sky is on the same gamma scale
    #   (white point) as the intensities of the stars
    img = img.astype(np.float32)
    bit_depth = int(settings['bit_depth'])

    # The S/N of every star against the sky with a noise factor of 1
    snr_sky = [float(value) for value in SkyNoise.backgroundLimitedSNR(img, x_arr, y_arr, intensity, fwhm,
        gamma=config.gamma, bit_depth=bit_depth, noise_factor=1.0)]

    # The noise of the star extractor, with test stars of the median size of the unsaturated stars put away
    #   from the stars
    noise = None
    if measure_noise:
        fwhm_arr = np.asarray(fwhm, dtype=np.float64)
        good = (fwhm_arr > 0) & (np.asarray(saturated_count, dtype=np.float64) <= 0)
        sigma = float(np.median(fwhm_arr[good]))/2.355
        noise = SkyNoise.extractorNoise(img, sigma, settings['segment_radius'],
            x_avoid=np.asarray(x_arr, dtype=np.float64), y_avoid=np.asarray(y_arr, dtype=np.float64),
            mask=mask, gamma=config.gamma, bit_depth=bit_depth,
            roundness_threshold=settings['roundness_threshold'], max_feature_ratio=settings['max_feature_ratio'],
            seed=seed, raw_img=raw_img, dark=dark, flat_struct=flat_struct)

    return snr_sky, noise




# The state of a worker of the star extraction of the chunks in memory (see ChunkStarsPool), set when it starts
_CHUNK_STARS_STATE = None

# Seconds between the checks of a worker of the star extraction that the process which started it is there
CHUNK_STARS_PARENT_CHECK = 2.0

# Longest wait for the stars of the chunks of a collection from the workers (s, a chunk takes about a second): a
#   worker which hangs never gives them, the chunks are then made by the process which waits for them (a worker
#   which dies is seen right away)
CHUNK_STARS_TIMEOUT = 120.0

# Seconds between the looks of the reader of the results of the workers at whether the pool is closed
CHUNK_STARS_POLL = 0.5


def _chunkStarsInit(state):
    """ Start a worker of the star extraction of the chunks in memory (see ChunkStarsPool): keep its state, let
        SIGTERM end it right away and SIGINT to its parent, and end it when the process which started it is gone
        (e.g. killed), so it is never left behind.

    Arguments:
        state: [dict] The frames in memory and the settings of the extraction, inherited (not copied) as the
            worker is forked.
    """

    global _CHUNK_STARS_STATE
    _CHUNK_STARS_STATE = state

    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    signal.signal(signal.SIGINT, signal.SIG_IGN)

    # The worker ends when its parent is gone (it is not its parent any more)
    parent_pid = state['parent_pid']

    def _watch():
        while True:
            time.sleep(CHUNK_STARS_PARENT_CHECK)
            try:
                os.kill(parent_pid, 0)
                alive = os.getppid() == parent_pid
            except OSError:
                alive = False

            if not alive:
                os._exit(1)

    threading.Thread(target=_watch, daemon=True).start()


def _chunkStarsWork(index, n):
    """ The images and the stars of a chunk of frames in memory, in a worker of the star extraction (see
        ChunkStarsPool).

    Arguments:
        index: [int] Place of the first frame of the chunk in memory.
        n: [int] Number of frames of the chunk.

    Return:
        [tuple] The images of the chunk (maxpixel, avepixel, stdpixel, maxframe), its number of frames, the type of
            its images, and its stars as chunkStars returns them.
    """

    state = _CHUNK_STARS_STATE
    buffer = state['buffer']

    # The images of the chunk as the segment in memory makes them, and the stars on its average image
    ff = chunkImages(buffer.frames[index:index + n], buffer)
    status = chunkStars(ff.avepixel, state['config'], state['settings'], dark=state['dark'],
                        flat_struct=state['flat_struct'], mask=state['mask'])

    return ff.maxpixel, ff.avepixel, ff.stdpixel, ff.maxframe, ff.nframes, ff.dtype, status


def _chunkStarsLoop(tasks, results, state):
    """ A worker of the star extraction (see ChunkStarsPool): the chunks come on its own pipe, one after the other,
        and their stars go back on its own pipe, until the pipe closes. Nothing is shared with the other workers,
        so a worker which dies leaves nothing behind which blocks them or the pool.

    Arguments:
        tasks: [Connection] The chunks, (task number, place of the first frame in memory, number of frames).
        results: [Connection] The results, (task number, success, the result of _chunkStarsWork or the error).
        state: [dict] The state of the worker (see _chunkStarsInit).
    """

    _chunkStarsInit(state)

    while True:

        # The next chunk, none once the pipe closes
        try:
            task = tasks.recv()
        except (EOFError, OSError):
            break
        if task is None:
            break

        # Its stars, or the error, back to the pool
        task_id, index, n = task
        try:
            out = (task_id, True, _chunkStarsWork(index, n))
        except Exception as e:
            out = (task_id, False, repr(e))
        results.send(out)


class PendingChunkStars(object):
    def __init__(self, pool, first_chunk, end_chunk, jobs, chunk_callback):
        """ The stars of chunks which a ChunkStarsPool extracts (see ChunkStarsPool.submit), collected in order
            (see result).

        Arguments:
            pool: [ChunkStarsPool] The pool.
            first_chunk, end_chunk: [int] The chunks.
            jobs: [list] For every chunk, (first frame, number of frames, the number of its task in the pool or
                (images, stars) made in this process).
            chunk_callback: [callable] Called for every chunk with its images (see extractStarsImgHandle).
        """

        self.pool = pool
        self.first_chunk, self.end_chunk = first_chunk, end_chunk
        self.jobs = jobs
        self.chunk_callback = chunk_callback


    def result(self):
        """ The stars of the chunks, as extractStarsImgHandle gives them: every chunk is made the current one of the
            segment in memory (as it is when the chunks are extracted one after the other), given to the callback
            with its images, and named; the current frame and chunk of the segment are kept. If the workers fail
            (one died, gave an error, or the stars didn't come within CHUNK_STARS_TIMEOUT), the chunks which they
            didn't give are made here, from the frames which are still in memory, and the pool is marked failed.

        Return:
            [list] The stars of the chunks in the CALSTARS format (see extractStarsImgHandle).
        """

        pool = self.pool
        buffer, config, settings = pool.buffer, pool.config, pool.settings
        position = (buffer.current_frame, buffer.current_frame_chunk)

        # One deadline for all chunks of the collection
        deadline = time.time() + CHUNK_STARS_TIMEOUT

        star_list = []
        for chunk_no, (first_frame, n, job) in zip(range(self.first_chunk, self.end_chunk), self.jobs):

            # The images and the stars of the chunk made here (a chunk not all in memory), or from a worker (its
            #   images in an FF structure as they are made here)
            ff = None
            if isinstance(job, tuple):
                ff, status = job
            else:
                result = pool.wait(job, deadline)
                if result is not None:
                    maxpixel, avepixel, stdpixel, maxframe, nframes, dtype, status = result
                    ff = FFMimickInterface(maxpixel.shape[0], maxpixel.shape[1], dtype, res_size=1)
                    ff.maxpixel, ff.avepixel, ff.stdpixel, ff.maxframe = maxpixel, avepixel, stdpixel, maxframe
                    ff.nframes, ff.dtype, ff.successful = nframes, dtype, True

            # A chunk which the workers didn't give (they failed): made here at once, from the frames which are
            #   still in memory
            if ff is None:
                ff = buffer.loadChunk(first_frame=first_frame, read_nframes=n)
                status = chunkStars(ff.avepixel, config, settings, dark=pool.dark, flat_struct=pool.flat_struct,
                                    mask=pool.mask)

            # The chunk is the current one, as when it is loaded (see SegmentBuffer.loadChunk)
            buffer.current_frame_chunk = chunk_no
            buffer.chunkLoaded(first_frame, n, ff)

            # The callback with the uncalibrated chunk, and the stars under the name of the chunk
            chunk_name = None
            if self.chunk_callback is not None:
                chunk_name = self.chunk_callback(buffer, ff)
            entry = chunkStarEntry(buffer, config, settings, status, chunk_name)
            if entry is not None:
                star_list.append(entry)

        # The current frame and chunk of the segment as they were
        buffer.current_frame, buffer.current_frame_chunk = position
        self.jobs = []

        return star_list



class ChunkStarsPool(object):
    def __init__(self, buffer, config, workers, flat_struct=None, dark=None, mask=None, debug=False):
        """ A pool of processes which extract the stars of the chunks of a segment of an input in memory (see
            SegmentBuffer, with shared=True), as extractStarsImgHandle does one chunk after the other, with the
            same results: a worker makes the images of a chunk from its frames in memory (shared with it, not
            copied) and extracts the stars from its average image, and only the images of the chunk and its stars
            come back. The chunks are extracted while the caller goes on (see submit), and their stars are
            collected in order (see PendingChunkStars.result), before the frames in memory change.

            Every worker has its own pipes for its chunks and their results, and a thread of the pool reads the
            results as they come. Nothing is shared by the workers (no queue, no lock), so a worker which dies
            (e.g. killed when the memory runs out), at work or idle, leaves nothing which blocks the others or the
            pool: the pool sees it right away (failed), the caller makes the chunks which it didn't give, and the
            pool is stopped by killing its workers (see close), which can't hang.

            The workers are forked (the frames in memory and the calibration are inherited, so the pool needs the
            fork start method, see available), they end with the pool and when the process which started them is
            gone.

        Arguments:
            buffer: [SegmentBuffer] The frames in memory, shared, with its first frames read.
            config: [Config] Configuration object.
            workers: [int] Number of worker processes.

        Keyword arguments:
            flat_struct, dark, mask: Calibration, at the full image size (see extractStarsImgHandle). None by
                default.
            debug: [bool] Log the steps of the extraction. False by default.
        """

        self.buffer = buffer
        self.config = config

        # The settings of the extraction of every chunk and the calibration as the chunks are binned, as
        #   extractStarsImgHandle makes them
        settings = {
            'max_global_intensity': config.max_global_intensity, 'border': config.border,
            'neighborhood_size': config.neighborhood_size, 'intensity_threshold': config.intensity_threshold,
            'segment_radius': config.segment_radius, 'roundness_threshold': config.roundness_threshold,
            'max_feature_ratio': config.max_feature_ratio, 'debug': debug,
        }
        self.settings, self.mask, self.dark, self.flat_struct = chunkSettings(buffer, config, settings, mask=mask,
                                                                              dark=dark, flat_struct=flat_struct)

        # The results of the tasks by task number, whether the workers failed (see fail), and whether the pool is
        #   closed
        self.cond = threading.Condition()
        self.results = {}
        self.next_task = 0
        self.failed = False
        self.closed = False

        # The workers, forked with the state they work with, each with its pipe of chunks and its pipe of results
        #   (the ends of the worker are closed here once it is forked, so the next workers don't inherit them)
        ctx = multiprocessing.get_context('fork')
        state = {'buffer': buffer, 'config': config, 'settings': self.settings, 'mask': self.mask,
                 'dark': self.dark, 'flat_struct': self.flat_struct, 'parent_pid': os.getpid()}
        self.workers = []
        try:
            for _ in range(int(workers)):
                task_reader, task_writer = ctx.Pipe(duplex=False)
                result_reader, result_writer = ctx.Pipe(duplex=False)
                proc = ctx.Process(target=_chunkStarsLoop, args=(task_reader, result_writer, state), daemon=True)
                proc.start()
                task_reader.close()
                result_writer.close()
                self.workers.append({'process': proc, 'tasks': task_writer, 'results': result_reader,
                                     'busy': 0})
        except Exception:
            self.close()
            raise

        # The thread which reads the results of the workers as they come
        self.reader = threading.Thread(target=self.readResults, name='chunk-stars-results', daemon=True)
        self.reader.start()


    @staticmethod
    def available():
        """ Whether the workers can be forked: the start method of the processes of RMS is fork (see
            RMS.Misc.setMultiprocessingStartMethod), and this process can start processes (it is not a daemon). """

        return (multiprocessing.get_start_method(allow_none=True) == 'fork') \
            and (not multiprocessing.current_process().daemon)


    def fail(self, reason):
        """ The workers failed (logged once, not when the pool is being closed): the chunks which they didn't give
            are made by the caller (see PendingChunkStars.result), and the pool is not given chunks any more.

        Arguments:
            reason: [str] Why.
        """

        with self.cond:
            if (not self.failed) and (not self.closed):
                log.warning('The workers of the star extraction failed ({:s}), the stars of their chunks are '
                            'extracted one chunk after the other'.format(reason))
            self.failed = True
            self.cond.notify_all()


    def readResults(self):
        """ The thread of the pool: read the results of the workers as they come (so a worker never waits to give
            a result), and see a worker which is gone (the pool has failed then). Ends when the pool is closed or
            has failed. """

        connections = {w['results']: w for w in self.workers}
        sentinels = {w['process'].sentinel: w for w in self.workers}

        while not (self.closed or self.failed):

            # The results which came, and the workers which are gone
            try:
                ready = multiprocessing.connection.wait(list(connections) + list(sentinels),
                                                        timeout=CHUNK_STARS_POLL)
            except (OSError, ValueError):
                break
            if self.closed:
                break

            # The results first (a worker which gave its result and then died), then the workers which are gone
            for obj in sorted(ready, key=lambda r: r not in connections):
                if obj in connections:
                    try:
                        task_id, success, payload = obj.recv()
                    except Exception as e:
                        self.fail('a result could not be read: {:s}'.format(repr(e)))
                        return
                    with self.cond:
                        self.results[task_id] = (success, payload)
                        connections[obj]['busy'] -= 1
                        self.cond.notify_all()
                else:
                    self.fail('worker {:d} is gone'.format(sentinels[obj]['process'].pid))
                    return


    def wait(self, task_id, deadline):
        """ The result of a task, waited for until the deadline (the pool fails then).

        Arguments:
            task_id: [int] The number of the task.
            deadline: [float] The latest time to wait until (as time.time()).

        Return:
            [tuple] The result of _chunkStarsWork, None if the workers failed to give it.
        """

        with self.cond:
            while (task_id not in self.results) and (not self.failed):
                left = deadline - time.time()
                if left <= 0:
                    break
                self.cond.wait(min(left, CHUNK_STARS_POLL))
            success, payload = self.results.pop(task_id, (None, None))

        # A result which didn't come in time, or an error of the worker
        if success is None:
            if not self.failed:
                self.fail('the stars did not come in {:.0f} s'.format(CHUNK_STARS_TIMEOUT))
            return None
        if not success:
            self.fail('an error in a worker: {:s}'.format(payload))
            return None

        return payload


    def submit(self, first_chunk, end_chunk, chunk_callback=None):
        """ Start the extraction of the stars of the chunks of the segment in memory, each chunk by the least busy
            worker. A chunk whose frames are not all in memory, and every chunk once the workers failed, is
            extracted here. The current frame and chunk of the segment are left after the chunks, as
            extractStarsImgHandle leaves them.

        Arguments:
            first_chunk, end_chunk: [int] The chunks (the first one and the one after the last one).

        Keyword arguments:
            chunk_callback: [callable] Called for every chunk with its images when the stars are collected (see
                extractStarsImgHandle). None by default.

        Return:
            [PendingChunkStars] The stars of the chunks, to be collected before the frames in memory change.
        """

        buffer = self.buffer
        chunk_frames = buffer.chunk_frames

        # Start from the first chunk, as extractStarsImgHandle does
        buffer.setFrame(first_chunk*chunk_frames)
        buffer.current_frame_chunk = first_chunk

        jobs = []
        for chunk_no in range(first_chunk, end_chunk):
            if chunk_no > first_chunk:
                buffer.nextChunk()
            print("Processing chunk {:d}/{:d}".format(chunk_no + 1, buffer.total_fr_chunks))

            # The frames of the chunk, at most until the end of the input (see SegmentBuffer.loadChunk)
            first_frame = chunk_no*chunk_frames
            n = max(min(chunk_frames, buffer.total_frames - first_frame), 0)

            # A chunk in memory goes to the least busy worker (if it can't be sent, the pool has failed)
            job = None
            if (n > 0) and (buffer.first <= first_frame) and (first_frame + n <= buffer.end) and (not self.failed):
                with self.cond:
                    worker = min(self.workers, key=lambda w: w['busy'])
                    task_id = self.next_task
                    self.next_task += 1
                    worker['busy'] += 1
                try:
                    worker['tasks'].send((task_id, first_frame - buffer.first, n))
                    job = task_id
                except (OSError, ValueError) as e:
                    self.fail('a chunk could not be sent: {:s}'.format(repr(e)))

            # Another chunk is made here
            if job is None:
                ff = buffer.loadChunk()
                job = (ff, chunkStars(ff.avepixel, self.config, self.settings, dark=self.dark,
                                      flat_struct=self.flat_struct, mask=self.mask))
            jobs.append((first_frame, n, job))

        # The chunk after the last one, as extractStarsImgHandle leaves the segment
        buffer.nextChunk()

        return PendingChunkStars(self, first_chunk, end_chunk, jobs, chunk_callback)


    def close(self):
        """ Stop the workers: they are killed (they hold nothing which anything waits for), and reaped; the stars
            which are not collected are dropped. It never waits for a worker. """

        if self.closed:
            return

        with self.cond:
            self.closed = True
            self.cond.notify_all()

        # The workers, killed and reaped
        for w in self.workers:
            try:
                w['process'].kill()
            except Exception:
                continue
        for w in self.workers:
            w['process'].join(5)

        # The thread of the results (it ends at its next look), and the pipes
        reader = getattr(self, 'reader', None)
        if reader is not None:
            reader.join(5)
        for w in self.workers:
            for conn in (w['tasks'], w['results']):
                try:
                    conn.close()
                except Exception:
                    continue



def fitPSF(img, img_median, x_init, y_init, gamma=1.0, segment_radius=4, roundness_threshold=0.5, 
           max_feature_ratio=0.8, bit_depth=8):
    """ Fit a 2D Gaussian to the star candidate cutout to check if it's a star.
    
    Arguments:
        img: [ndarray] Image data.
        x_init: [list] A list of estimated star position (X axis).
        y_init: [list] A list of estimated star position (Y axis).
        
    Keyword arguments:
        gamma: [float] Gamma correction factor for the image.
        segment_radius: [int] Radius (in pixels) of image segment around the detected star on which to 
            perform the fit.
        roundness_threshold: [float] Minimum ratio of 2D Gaussian sigma X and sigma Y to be taken as a stars
            (hot pixels are narrow, while stars are round).
        max_feature_ratio: [float] Maximum ratio between 2 sigma of the star and the image segment area.
        bit_depth: [int] Bit depth of the image. For integer images it is capped at the size of the data
            type (see Image.effectiveBitDepth).

    """


    x_fitted = []
    y_fitted = []
    amplitude_fitted = []
    intensity_fitted = []
    sigma_y_fitted = []
    sigma_x_fitted = []
    background_fitted = []
    snr_fitted = []
    saturated_count_fitted = []

    # Initial guess for positions and sigmas (amplitude and offset are seeded per-star
    # below from the actual segment, so the fit converges at any bit depth).
    init_pos_sigma = (segment_radius, segment_radius, 1.0, 1.0, 0.0)

    # Get the image dimensions
    nrows, ncols = img.shape

    # Cap the bit depth at what the image data type can hold
    bit_depth = Image.effectiveBitDepth(img, bit_depth)

    # Threshold for the reported numbers of saturated pixels (98% of the dynamic range)
    saturation_threshold_report = int(round(0.98*(2**bit_depth - 1)))
    
    
    # Go through all stars
    for star in zip(list(y_init), list(x_init)):

        y, x = star

        y_min = y - segment_radius
        y_max = y + segment_radius
        x_min = x - segment_radius
        x_max = x + segment_radius

        if y_min < 0:
            y_min = 0
        if y_max > nrows:
            y_max = nrows
        if x_min < 0:
            x_min = 0
        if x_max > ncols:
            x_max = ncols

        # Check if any of these values is NaN and skip the star
        if np.any(np.isnan([x_min, x_max, y_min, y_max])):
            continue

        x_min = int(x_min)
        x_max = int(x_max)
        y_min = int(y_min)
        y_max = int(y_max)

        # Extract an image segment around each star
        star_seg = img[y_min:y_max, x_min:x_max]

        # Skip empty segments (can happen at the very edge of the image)
        if star_seg.size == 0:
            continue

        # Pixel coordinates of the segment (first along the rows) and the pixel values, flattened
        y_ind, x_ind = np.indices(star_seg.shape, dtype=np.float64)
        y_ind = y_ind.ravel()
        x_ind = x_ind.ravel()
        seg_values = star_seg.astype(np.float64).ravel()

        # Estimate saturation level from image type
        saturation = float(2**bit_depth - 1)

        # Seed the amplitude from this segment's peak so the fit converges regardless of bit
        # depth. A fixed amplitude guess (e.g. 30, an 8-bit value) starts ~1000x too low on
        # 16-bit data, so bright stars never converge within maxfev and are silently dropped.
        amp_guess = max(float(np.max(star_seg)) - img_median, 1.0)
        initial_guess = (amp_guess,) + init_pos_sigma + (img_median,)

        # Fit a PSF to the star with the limited number of function evaluations - this reduces the
        #   processing time and most of the bad star candidates take more evaluations to fit. This is the
        #   least squares fit of scipy's curve_fit (MINPACK through leastsq), with the model evaluated in
        #   compiled code, which is several times faster
        popt, ier = opt.leastsq(twoDGaussianResidual, np.array(initial_guess, dtype=np.float64),
                                args=(y_ind, x_ind, saturation, seg_values), maxfev=200)

        # Skip stars that can't be fitted in 200 evaluations
        if ier not in (1, 2, 3, 4):
            continue

        # Unpack fitted gaussian parameters
        amplitude, yo, xo, sigma_y, sigma_x, theta, offset = popt

        # Take absolute values of some parameters
        amplitude = abs(amplitude)
        sigma_x = abs(sigma_x)
        sigma_y = abs(sigma_y)

        # Filter hot pixels by looking at the ratio between x and y sigmas (HPs are very narrow)
        if min(sigma_y/sigma_x, sigma_x/sigma_y) < roundness_threshold:
            # Skip if it is a hot pixel
            continue

        # Reject the star candidate if it is too large 
        if (4*sigma_x*sigma_y/segment_radius**2 > max_feature_ratio):
            continue


        ### If the fitting was successful, compute the star intensity

        # Crop the star segment to take 3 sigma portion around the star
        crop_y_min = int(yo - 3*sigma_y) + 1
        if crop_y_min < 0: crop_y_min = 0
        
        crop_y_max = int(yo + 3*sigma_y) + 1
        if crop_y_max >= star_seg.shape[0]: crop_y_max = star_seg.shape[0] - 1

        crop_x_min = int(xo - 3*sigma_x) + 1
        if crop_x_min < 0: crop_x_min = 0

        crop_x_max = int(xo + 3*sigma_x) + 1
        if crop_x_max >= star_seg.shape[1]: crop_x_max = star_seg.shape[1] - 1

        # If the segment is too small, set a fixed size
        if (y_max - y_min) < 3:
            crop_y_min = int(yo - 2)
            crop_y_max = int(yo + 2)

        if (x_max - x_min) < 3:
            crop_x_min = int(xo - 2)
            crop_x_max = int(xo + 2)


        star_seg_crop = star_seg[crop_y_min:crop_y_max, crop_x_min:crop_x_max]

        # Skip the star if the shape is too small
        if (star_seg_crop.shape[0] == 0) or (star_seg_crop.shape[1] == 0):
            continue

        # White point for gamma correction (scales with the image bit depth)
        gamma_wp = 2**bit_depth - 1

        # Gamma correct the star segment
        star_seg_crop_corr = Image.gammaCorrectionImage(star_seg_crop.astype(np.float32), gamma,
                                                        wp=gamma_wp, out_type=np.float32)

        # Correct the background for gamma
        bg_corrected = Image.gammaCorrectionScalar(offset, gamma, wp=gamma_wp)

        # Subtract the background from the star segment and compute the total intensity
        intensity = np.sum(star_seg_crop_corr - bg_corrected)

        # Skip stars with zero intensity
        if intensity <= 0:
            continue


        ### Compute the star's SNR

        # Compute the number of pixels inside the 3 sigma ellipse around the star
        star_px_area = np.pi*(3*sigma_x)*(3*sigma_y)

        # Estimate the standard deviation of the background from the segment area outside the star.
        # The crop indices are in the full-segment frame, so gamma correct the full segment and
        # NaN out the 3 sigma star region, leaving only the surrounding sky.
        star_seg_corr = Image.gammaCorrectionImage(star_seg.astype(np.float32), gamma,
                                                   wp=gamma_wp, out_type=np.float32)
        star_seg_bg = np.copy(star_seg_corr)
        star_seg_bg[crop_y_min:crop_y_max, crop_x_min:crop_x_max] = np.nan
        bg_std = np.nanstd(star_seg_bg)

        # Make sure the background standard deviation is not zero
        if (bg_std <= 0) or np.isnan(bg_std):
            bg_std = 1

        # Compute the SNR
        snr = Image.signalToNoise(intensity, star_px_area, bg_corrected, bg_std)

        ###


        ### Determine the number of saturated pixels ###

        # Count the number of saturated pixels (before gamma correction)
        saturated_count = np.sum(star_seg_crop >= saturation_threshold_report)

        ###


        # print(intensity)
        # plt.imshow(star_seg_crop - bg_corrected, cmap='gray', vmin=0, vmax=255)
        # plt.show()


        ###

        # Calculate the intensity (as a volume under the 2D Gaussian) (OLD, before gamma correction)
        # intensity = 2*np.pi*amplitude*sigma_x*sigma_y



        # # Skip if the star intensity is below background level
        # if intensity < offset:
        #     continue

        # Add stars to the final list
        x_fitted.append(x_min + xo)
        y_fitted.append(y_min + yo)
        amplitude_fitted.append(amplitude)
        intensity_fitted.append(intensity)
        sigma_y_fitted.append(sigma_y)
        sigma_x_fitted.append(sigma_x)
        background_fitted.append(bg_corrected)
        snr_fitted.append(snr)
        saturated_count_fitted.append(saturated_count)

        # # Plot fitted stars
        # data_fitted = twoDGaussian((y_ind, x_ind), *popt) - offset

        # fig, ax = plt.subplots(1, 1)
        # ax.hold(True)
        # plt.title('Center Y: '+str(y_min[0])+', X:'+str(x_min[0]))
        # ax.imshow(star_seg.reshape(segment_radius*2, segment_radius*2), cmap=plt.cm.inferno, origin='bottom',
        #     extent=(x_ind.min(), x_ind.max(), y_ind.min(), y_ind.max()))
        # # ax.imshow(data_fitted.reshape(segment_radius*2, segment_radius*2), cmap=plt.cm.jet, origin='bottom')
        # ax.contour(x_ind, y_ind, data_fitted.reshape(segment_radius*2, segment_radius*2), 8, colors='w')

        # plt.show()
        # plt.clf()
        # plt.close()

    # Deduplicate detections that converged to the same position after PSF fitting.
    # This happens when a bright star with a wide PSF produces multiple local maxima
    # (spaced > neighborhood_size apart) whose PSF fits all converge to the same center.
    if len(x_fitted) > 1:
        x_arr_f = np.array(x_fitted)
        y_arr_f = np.array(y_fitted)
        intens_arr_f = np.array(intensity_fitted)
        keep = np.ones(len(x_fitted), dtype=bool)

        # Find all pairs within segment_radius using a KD-tree
        tree = cKDTree(np.column_stack([x_arr_f, y_arr_f]))
        pairs = tree.query_pairs(segment_radius, output_type='ndarray')
        # Process pairs: for each duplicate pair, discard the fainter detection
        for i, j in pairs:
            if not keep[i] or not keep[j]:
                continue
            if intens_arr_f[j] > intens_arr_f[i]:
                keep[i] = False
            else:
                keep[j] = False

        n_dupes = np.sum(~keep)
        if n_dupes > 0:
            indices = np.where(keep)[0]
            x_fitted = [x_fitted[i] for i in indices]
            y_fitted = [y_fitted[i] for i in indices]
            amplitude_fitted = [amplitude_fitted[i] for i in indices]
            intensity_fitted = [intensity_fitted[i] for i in indices]
            sigma_y_fitted = [sigma_y_fitted[i] for i in indices]
            sigma_x_fitted = [sigma_x_fitted[i] for i in indices]
            background_fitted = [background_fitted[i] for i in indices]
            snr_fitted = [snr_fitted[i] for i in indices]
            saturated_count_fitted = [saturated_count_fitted[i] for i in indices]

    return (
            x_fitted, y_fitted,
            amplitude_fitted, intensity_fitted,
            sigma_y_fitted, sigma_x_fitted,
            background_fitted, snr_fitted, saturated_count_fitted
            )




def printStarTable(star_data):
    """ Print the extracted stars of one FF file as a table.

    Arguments:
        star_data: [list] Star rows in the CALSTARS column order: Y (row), X (column), IntensSum, Ampltd,
            FWHM, BgLvl, SNR, NSatPx.

    Return:
        None
    """

    # Print the header and one row per star, with the amplitude before the integrated intensity
    print('  ROW     COL       amp  intens FWHM Bg SNR SatCount')
    for y, x, intensity, amplitude, fwhm, background, snr, saturated_count in star_data:
        print(' {:7.2f} {:7.2f} {:6d} {:6d} {:5.2f} {:6d} {:5.2f} {:6d}'.format(round(y, 2), round(x, 2),
            int(amplitude), int(intensity), fwhm, int(background), snr, int(saturated_count)))


def plotStars(img, x2, y2, bit_depth=None, title=None, x_fitted=None, y_fitted=None):
    """ Plots detected stars on the input image.

    Arguments:
        img: [ndarray or FF structure] Input image or FF structure containing an average pixel image.
        x2: [array-like] Star X coordinates.
        y2: [array-like] Star Y coordinates.

    Keyword arguments:
        bit_depth: [int] Image bit depth. Inferred for integer images if not given. Floating-point images
            default to 8 bits because their source bit depth cannot be inferred from the data type.
        title: [str] Optional plot title.
        x_fitted: [array-like] Successfully fitted star X coordinates. None by default.
        y_fitted: [array-like] Successfully fitted star Y coordinates. None by default.
    """

    # Preserve compatibility with callers passing an FF structure
    if hasattr(img, 'avepixel'):
        img = img.avepixel

    if bit_depth is None:
        if np.issubdtype(img.dtype, np.integer):
            bit_depth = np.iinfo(img.dtype).bits
        else:
            bit_depth = 8

    # Automatically stretch the average-pixel background while retaining bright stars
    max_level = 2**bit_depth - 1
    min_level = np.percentile(img, 1.0)
    max_display_level = np.percentile(img, 99.99)

    # Fall back to the full range for flat images where percentile levels are identical
    if max_display_level <= min_level:
        min_level = 0
        max_display_level = max_level

    adjusted_img = Image.adjustLevels(
        img, min_level, 1.3, max_display_level, nbits=bit_depth
    )
    fig, ax = plt.subplots()
    ax.imshow(adjusted_img, cmap='gray')

    # Plot stars
    for i, star in enumerate(zip(list(y2), list(x2))):
        y, x = star
        label = 'Raw candidates' if i == 0 else None
        c = plt.Circle((x, y), 5, fill=False, color='r', label=label)
        ax.add_patch(c)

    # Mark the successfully fitted stars separately so rejected candidates remain visible in red
    if (x_fitted is not None) and (y_fitted is not None):
        ax.plot(
            list(x_fitted), list(y_fitted), linestyle='None', marker='+', markersize=8,
            markeredgewidth=1.5, color='lime', label='PSF-fitted stars'
        )

    if len(x2) or ((x_fitted is not None) and len(x_fitted)):
        ax.legend(loc='upper right')

    if title is not None:
        ax.set_title(title)

    plt.show(block=True)
    plt.close(fig)




def extractStarsFFSkySNR(ff_dir, ff_name, **kwargs):
    """ extractStarsFF with the S/N of the stars against the sky with a noise factor of 1 added to its result, for
        a pool of workers (which return the results only).

    Arguments:
        ff_dir: [str] Path to directory where FF files are.
        ff_name: [str] Name of the FF file.

    Keyword arguments:
        The keyword arguments of extractStarsFF.

    Return:
        The result of extractStarsFF, and the S/N of the stars against the sky with a noise factor of 1 (see
            extractStarsFF, extra_info['snr_sky']) as the last element.
    """

    extra_info = {}
    result = extractStarsFF(ff_dir, ff_name, extra_info=extra_info, **kwargs)

    return tuple(result) + (extra_info.get('snr_sky', []),)



def measureNightSkyNoise(ff_dir, star_list, config, flat_struct=None, dark=None, mask=None, n_ff=20):
    """ The noise factor of the star extractor (SkyNoise.extractorNoiseFactor) and the flux floor (relative flux
        scatter of the extractor and the flat, SkyNoise.extractorFluxFloor) of a night, for the S/N of the
        CALSTARS file and the magnitude errors.

        They are measured on n_ff FF files spread over the night which have enough stars (SkyNoise.extractorNoise),
        with test stars put into the average pixel as the light of real stars (the rounding of its pixels, the
        dark and the flat as in the star extraction), and the medians over the files are taken.

    Arguments:
        ff_dir: [str] Path to the directory of the FF files.
        star_list: [list] [ff_name, star_data] of the extracted stars (CALSTARS columns), to choose the files and
            to put the test stars away from the stars.
        config: [Config] Configuration (gamma, bit depth and the settings of the star fit).

    Keyword arguments:
        flat_struct: [FlatStruct] The flat of the extraction. None by default.
        dark: [ndarray] The dark of the extraction. None by default.
        mask: [MaskStructure] The mask of the extraction. None by default.
        n_ff: [int] Number of FF files to measure on. 20 by default: the factor of a night measured on 20 files
            is stable to 2-3 %, on 5 files it scatters by about 10 % (the factor of single files varies by 5-15 %).

    Return:
        [dict] 'noise_factor', 'flux_floor' and 'n_ff' (the number of files measured on), None if they could
            not be measured on any file.
    """

    # The files with enough stars (20, else 5), in time order, and n_ff of them spread over the night
    star_list = sorted([entry for entry in star_list if len(entry) > 1], key=lambda entry: entry[0])
    candidates = [entry for entry in star_list if len(entry[1]) >= 20]
    if len(candidates) < n_ff:
        candidates = [entry for entry in star_list if len(entry[1]) >= 5]
    if not candidates:
        return None
    indices = sorted(set(np.round(np.linspace(0, len(candidates) - 1, n_ff)).astype(int)))

    factors = []
    floors = []
    for seed, i in enumerate(indices):
        ff_name, star_data = candidates[i]

        # The average pixel of the file, and the calibrated image the stars were measured on
        ff = FFfile.read(ff_dir, ff_name)
        if ff is None:
            continue
        raw_img = ff.avepixel
        img = raw_img
        if dark is not None:
            img = Image.applyDark(img, dark)
        if flat_struct is not None:
            img = Image.applyFlat(img, flat_struct)

        # The median size of the unsaturated stars of the file
        stars = np.array(star_data, dtype=np.float64)
        good = (stars[:, 4] > 0) & (stars[:, 7] <= 0)
        if not np.any(good):
            continue
        sigma = np.median(stars[good, 4])/2.355

        # The settings of the measurements: the stars of the file avoided, the calibration of the extraction
        kwargs = dict(x_avoid=stars[:, 1], y_avoid=stars[:, 0], mask=mask, gamma=config.gamma,
            bit_depth=config.bit_depth, roundness_threshold=config.roundness_threshold,
            max_feature_ratio=config.max_feature_ratio, seed=seed, raw_img=raw_img, dark=dark,
            flat_struct=flat_struct)

        # The factor and the floor of the file
        noise = SkyNoise.extractorNoise(img, sigma, config.segment_radius, **kwargs)
        if not np.isfinite(noise['noise_factor']):
            continue

        factors.append(noise['noise_factor'])
        floors.append(noise['flux_floor'] if np.isfinite(noise['flux_floor']) else SkyNoise.FLUX_FLOOR_FF)

    if not factors:
        return None

    return {'noise_factor': float(np.median(factors)), 'flux_floor': float(np.median(floors)),
            'n_ff': len(factors)}



def hasSkySNR(star_list, snr_sky_list):
    """ Whether every file of a star list has the S/N of its stars against the sky (extractStarsFF,
        extra_info['snr_sky']), which a CALSTARS file of version CALSTARS.SNR_VERSION needs.

    Arguments:
        star_list: [list] [ff_name, star_data] of the extracted stars.
        snr_sky_list: [list] For each file of star_list, the S/N of its stars against the sky, None where not
            known.

    Return:
        [bool] True if there are stars and every file has the S/N of each of its stars.
    """

    return bool(star_list) and (len(snr_sky_list) == len(star_list)) and all(
        (snr_sky is not None) and (len(snr_sky) == len(stars))
        for (_, stars), snr_sky in zip(star_list, snr_sky_list))



def applyNightSkyNoise(star_list, snr_sky_list, noise_factor):
    """ Replace column 6 (SNR) of each star row with snr_sky/noise_factor (0.0 where snr_sky is non-finite).

    Arguments:
        star_list: [list] [ff_name, star_data] of the extracted stars (CALSTARS columns).
        snr_sky_list: [list] For each entry of star_list, the per-star background-limited S/N with
            noise_factor=1.
        noise_factor: [float] Measured extractor sky noise factor.

    Return:
        [list] New star_list with background-limited S/N in column 6.
    """

    sky_star_list = []
    for (ff_name, stars), snr_sky in zip(star_list, snr_sky_list):
        rows = []
        for star, snr in zip(stars, snr_sky):
            snr = snr/noise_factor if np.isfinite(snr) else 0.0
            rows.append(tuple(star[:6]) + (snr,) + tuple(star[7:]))
        sky_star_list.append([ff_name, rows])

    return sky_star_list



def skySNRStarList(star_list, snr_sky_list, ff_dir, config, flat_struct=None, dark=None, mask=None):
    """ Replace the S/N of the stars by the S/N against the sky, with the noise factor of the night, if every file
        has it, for a CALSTARS file of version CALSTARS.SNR_VERSION.

    Arguments:
        star_list: [list] [ff_name, star_data] of the extracted stars (CALSTARS columns, the S/N of the CCD
            equation).
        snr_sky_list: [list] For each file of star_list, the S/N of its stars against the sky with a noise factor
            of 1 (extractStarsFF, extra_info['snr_sky']), None where not known.
        ff_dir: [str] Path to the directory of the FF files.
        config: [Config] Configuration.

    Keyword arguments:
        flat_struct: [FlatStruct] The flat of the extraction. None by default.
        dark: [ndarray] The dark of the extraction. None by default.
        mask: [MaskStructure] The mask of the extraction. None by default.

    Return:
        (star_list, snr_noise): [tuple] The stars with the S/N against the sky and the noise of the night (see
            measureNightSkyNoise, the snr_noise of CALSTARS.writeCALSTARS), or the stars as given and None if a
            file has no S/N against the sky (results of an older version) or the noise could not be measured.
    """

    # Every file needs the S/N against the sky, aligned with its stars
    if not hasSkySNR(star_list, snr_sky_list):
        if star_list:
            log.info("Not every image has the S/N of its stars against the sky, the CALSTARS file keeps the S/N "
                "of the CCD equation")
        return star_list, None

    # The noise of the night
    snr_noise = measureNightSkyNoise(ff_dir, star_list, config, flat_struct=flat_struct, dark=dark, mask=mask)
    if snr_noise is None:
        log.warning("The noise of the night could not be measured, the CALSTARS file keeps the S/N of the CCD "
            "equation")
        return star_list, None

    log.info("Noise factor of the night {:.3f}, flux floor {:.3f} ({:d} files)".format(snr_noise['noise_factor'],
        snr_noise['flux_floor'], snr_noise['n_ff']))

    # The S/N against the sky: the one with a noise factor of 1 over the factor of the night (NaN, where the sky
    #   could not be measured, becomes 0)
    sky_star_list = applyNightSkyNoise(star_list, snr_sky_list, snr_noise['noise_factor'])

    return sky_star_list, snr_noise



def extractStarsAndSave(config, ff_dir, show_candidates=False):
    """ Extract stars in the given folder and save the CALSTARS file. 
    
    Arguments:
        config: [config object] configuration object (loaded from the .config file)
        ff_dir: [str] Path to directory where FF files are.

    Keyword arguments:
        show_candidates: [bool] Show raw star candidates before PSF fitting, show successfully fitted stars
            afterwards, and process FF files sequentially. False by default.

    Return:
        star_list: [list] A list of [ff_name, star_data] entries, where star_data contains a list of 
            (column, row, amplitude, intensity, fwhm) values for every star.

    """




    time_start = time.time()

    # Load mask, dark, flat
    mask, dark, flat_struct = loadImageCalibration(ff_dir, config)
    

    extraction_list = []

    # Go through all files in the directory and add them to the detection list
    for ff_name in sorted(os.listdir(ff_dir)):

        # Check if the given file is a valid FF file
        if not FFfile.validFFName(ff_name):
            continue

        extraction_list.append(ff_name)


    # Interactive plots must run in the main process, so candidate display uses sequential extraction
    workpool = None
    if (len(extraction_list) == 1) or show_candidates:
        results = []

        for ff_name in extraction_list:
            log.info('Extracting stars from ' + ff_name)

            # Run the extraction, with the S/N of the stars against the sky
            result = extractStarsFFSkySNR(
                ff_dir, ff_name, flat_struct=flat_struct, dark=dark, mask=mask,
                config=config, show_candidates=show_candidates
            )

            results.append(result)


    else:

        # The number of workers should be the minimum of cores and the number of tasks, so we don't have too many
        # workers waiting for the tasks to finish
        num_cores = min(config.num_cores, len(extraction_list))

        # Run the QueuedPool for detection. The calibration is the same for every file, so it is given to
        # the workers once instead of being pickled into every queued job (the mask alone is ~0.9 MB per
        # FF file at 720p, a flat adds ~15 MB, and all jobs are queued before the pool starts)
        workpool = QueuedPool(extractStarsFFSkySNR, cores=num_cores, backup_dir=ff_dir, input_queue_maxsize=None,
            func_kwargs={'flat_struct': flat_struct, 'dark': dark, 'mask': mask, 'config': config},
            config=config)


        # Add jobs for the pool
        for ff_name in extraction_list:
            log.info('Adding for extraction: ' + ff_name)
            workpool.addJob([ff_dir, ff_name])


        log.info('Starting pool...')

        # Start the detection
        workpool.startPool()


        log.info('Waiting for the detection to finish...')

        # Wait for the detector to finish and close it
        workpool.closePool()

        results = workpool.getResults()
        workpool.shutdownManager()


    # Get extraction results, with the S/N of the stars against the sky (a noise factor of 1) where given
    star_list = []
    snr_sky_list = []
    for result in results:

        # The S/N against the sky is the last element of the results of extractStarsFFSkySNR (results of
        #   extractStarsFF backed up by an older version have none)
        snr_sky = None
        if len(result) == 10:
            snr_sky = result[-1]
            result = result[:-1]

        try:
            ff_name, x2, y2, amplitude, intensity, fwhm_data, background, snr, saturated_count = result
            
        except ValueError:
            ff_name, x2, y2, amplitude, intensity, fwhm_data = result
            background = np.zeros_like(x2)
            snr = np.zeros_like(x2)
            saturated_count = np.zeros_like(x2)

        # Skip if no stars were found
        if not x2:
            continue


        # Construct the table of the star parameters
        # CALSTARS format: Y(0) X(1) IntensSum(2) Ampltd(3) FWHM(4) BgLvl(5) SNR(6) NSatPx(7)
        # Note: intensity=IntensSum (integrated), amplitude=Ampltd (peak)
        star_data = list(zip(y2, x2, intensity, amplitude, fwhm_data, background, snr, saturated_count))

        # Add star info to the star list
        star_list.append([ff_name, star_data])
        snr_sky_list.append(snr_sky)


    # The S/N against the sky, with the noise of the night, if every file has it
    star_list, snr_noise = skySNRStarList(star_list, snr_sky_list, ff_dir, config, flat_struct=flat_struct,
        dark=dark, mask=mask)


    dir_name = os.path.basename(os.path.abspath(ff_dir))
    if dir_name.startswith(config.stationID):
        prefix = dir_name
    else:
        prefix = "{:s}_{:s}".format(config.stationID, dir_name)

    # Generate the name for the CALSTARS file
    calstars_name = 'CALSTARS_' + prefix + '.txt'


    # Write detected stars to the CALSTARS file. FF input has no per-frame timestamps, so record the
    #   config fps for the timing reconstruction.
    CALSTARS.writeCALSTARS(star_list, ff_dir, calstars_name, config.stationID, config.height, config.width,
        fps=config.fps, snr_noise=snr_noise)

    # Delete QueuedPool backed up files
    if workpool is not None:
        workpool.deleteBackupFiles()

    log.info('Total time taken: {:.2f} s'.format(time.time() - time_start))


    return star_list




if __name__ == "__main__":

    # Pin the multiprocessing start method for consistent behavior across Python versions
    # (3.6-3.14). Must be done before any Process/Pool is created.
    setMultiprocessingStartMethod()

    ### COMMAND LINE ARGUMENTS

    # Init the command line arguments parser
    arg_parser = argparse.ArgumentParser(description="Extract stars on FF files in the given folder.")

    arg_parser.add_argument('dir_path', nargs=1, metavar='DIR_PATH', type=str, \
        help='Path to the folder with FF files.')

    arg_parser.add_argument('-c', '--config', nargs=1, metavar='CONFIG_PATH', type=str, \
        help="Path to a config file which will be used instead of the default one.")

    arg_parser.add_argument('-s', '--showstd', action="store_true", help="""Show a histogram of stddevs of PSFs of all detected stars. """)

    arg_parser.add_argument('--show-candidates', action="store_true", help="""Show raw star candidates
        before PSF fitting and successfully fitted stars afterwards. Files are processed sequentially and
        each window must be closed to continue. """)

    # Parse the command line arguments
    cml_args = arg_parser.parse_args()

    #########################

    # Load the config file
    config = cr.loadConfigFromDirectory(cml_args.config, cml_args.dir_path)

    # Get paths to every FF bin file in a directory 
    ff_dir = os.path.abspath(cml_args.dir_path[0])
    ff_list = [ff_name for ff_name in os.listdir(ff_dir) if FFfile.validFFName(ff_name)]

    # Check if there are any file in the directory
    if len(ff_list) is None:
        log.warning("No files found!")
        sys.exit()



    # Run extraction and save the resulting CALSTARS file
    star_list = extractStarsAndSave(config, ff_dir, show_candidates=cml_args.show_candidates)


    fwhm_list = []
    intensity_list = []
    x_list = []
    y_list = []
    background_list = []
    snr_list = []
    saturated_count_list = []


    # Print found stars
    for ff_name, star_data in star_list:

        print()
        print(ff_name)
        printStarTable(star_data)

        # Unpack the CALSTARS columns: Y X IntensSum Ampltd FWHM BgLvl SNR NSatPx
        y2, x2, intensity, amplitude, fwhm_data, background, snr, saturated_count = np.array(star_data).T

        # Store the star info to list        
        x_list += x2.tolist()
        y_list += y2.tolist()
        intensity_list += intensity.tolist()
        fwhm_list += fwhm_data.tolist()
        background_list += background.tolist()
        snr_list += snr.tolist()
        saturated_count_list += saturated_count.tolist()


        # # Show stars if there are only more then 10 of them
        # if len(x2) < 20:
        #     continue

        # # Load the FF bin file
        # ff = FFfile.read(ff_dir, ff_name)

        # plotStars(ff, x2, y2)


    


    # Show the histogram of PSF FWHMs
    if cml_args.showstd:

        print('Median FWHM: {:.3f}'.format(np.median(fwhm_list)))

        # Compute the bin number
        nbins = int(np.ceil(np.sqrt(len(fwhm_list))))
        if nbins < 10:
            nbins = 10

        plt.hist(fwhm_list, bins=nbins)

        plt.xlabel('PSF FWHM')
        plt.ylabel('Count')

        plt.savefig(os.path.join(ff_dir, 'PSF_FWHM_hist.png'), dpi=300)

        plt.show()


        # Plot stddev by intensity
        
        hexbin_grid = int(1.0/np.sqrt(2)*nbins)
        lsp_list = -2.5*np.log10(np.array(intensity_list))
        fwhm_list = np.array(fwhm_list)

        # Compute plot limits
        x_min = np.percentile(lsp_list[~np.isnan(lsp_list)], 0.5)
        x_max = np.percentile(lsp_list[~np.isnan(lsp_list)], 99.5)
        y_min = np.percentile(fwhm_list[~np.isnan(fwhm_list)], 0.5)
        y_max = np.percentile(fwhm_list[~np.isnan(fwhm_list)], 99.5)

        plt.hexbin(lsp_list, fwhm_list, gridsize=(hexbin_grid, hexbin_grid), extent=(x_min, x_max, \
            y_min, y_max))
        plt.xlabel('Uncalibrated magnitude')
        plt.ylabel('PSF FWHM')

        plt.xlim(x_min, x_max)
        plt.ylim(y_min, y_max)

        plt.gca().invert_xaxis()

        plt.savefig(os.path.join(ff_dir, 'PSF_FWHM_vs_mag.png'), dpi=300)

        plt.show()


        # Plot stddev by X and Y
        fig, (ax1, ax2) = plt.subplots(nrows=2)

        x_min = np.min(x_list)
        x_max = np.max(x_list)
        ax1.hexbin(x_list, fwhm_list, gridsize=(hexbin_grid, hexbin_grid), extent=(x_min, x_max, \
            y_min, y_max))

        
        ax1.set_ylabel('PSF FWHM')
        ax1.set_xlabel('X')

        ax1.set_xlim(x_min, x_max)
        ax1.set_ylim(y_min, y_max)


        x_min = np.min(y_list)
        x_max = np.max(y_list)
        ax2.hexbin(y_list, fwhm_list, gridsize=(hexbin_grid, hexbin_grid), extent=(x_min, x_max, \
            y_min, y_max))

        ax2.set_ylabel('PSF FWHM')
        ax2.set_xlabel('Y')

        ax2.set_xlim(x_min, x_max)
        ax2.set_ylim(y_min, y_max)

        plt.tight_layout()

        plt.savefig(os.path.join(ff_dir, 'PSF_xy_vs_FWHM.png'), dpi=300)

        plt.show()


        # Plot stddev by radius from centre
        x_list = np.array(x_list)
        y_list = np.array(y_list)
        radius_list = np.hypot(x_list - config.width/2, y_list - config.height/2)

        radius_min = 0
        radius_max = np.hypot(config.width/2, config.height/2)

        plt.hexbin(radius_list, np.array(fwhm_list), gridsize=(hexbin_grid, hexbin_grid), \
            extent=(radius_min, radius_max, y_min, y_max))


        plt.xlabel("Radius from center (px)")
        plt.ylabel("PSF FWHM (px)")

        plt.xlim(radius_min, radius_max)
        plt.ylim(y_min, y_max)

        plt.tight_layout()

        plt.savefig(os.path.join(ff_dir, 'PSF_radius_vs_FWHM.png'), dpi=300)

        plt.show()



