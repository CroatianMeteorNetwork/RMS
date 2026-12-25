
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

import time
import sys
import os
import argparse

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
from RMS.DetectionTools import loadImageCalibration
from RMS.HotPixels import matchHotPixels
from RMS.Logger import getLogger
from RMS.Math import twoDGaussian
from RMS.Routines import MaskImage
from RMS.Routines import Image
from RMS.Routines.Response import responseOf
from RMS.QueuedPool import QueuedPool
from RMS.Misc import setMultiprocessingStartMethod

# Morphology - Cython init
import pyximport
pyximport.install(setup_args={'include_dirs':[np.get_include()]})
#import RMS.Routines.MorphCy as morph

# The Cython 2D Gaussian is a numerical drop-in for RMS.Math.twoDGaussian. curve_fit evaluates
# the model hundreds of times per star, so the C implementation speeds up the PSF fitting
# several times. Fall back to the Python implementation if the module cannot be built.
try:
    from RMS.ExtractStarsCy import twoDGaussian as twoDGaussianModel
    from RMS.ExtractStarsCy import twoDGaussianResiduals
    from RMS.ExtractStarsCy import twoDGaussianResidualsEncoded
    CYTHON_PSF = True
except ImportError:
    twoDGaussianModel = twoDGaussian
    twoDGaussianResiduals = None
    twoDGaussianResidualsEncoded = None
    CYTHON_PSF = False


# Get the logger from the main module
log = getLogger("rmslogger")



# Noise-adaptive candidate gate: the star-candidacy statistic (local max - local min of
# the smoothed image) rides on the image noise - every candidate's measured contrast is
# its amplitude PLUS the ~4-5 sigma noise spread the extremes collect. Compared against
# a FIXED ADU threshold this is backwards twice over: on very quiet dark-site avepixels
# (sigma ~0.6 ADU) the default 12-18 ADU gate demands a ~20 sigma peak and silently
# discards decisively significant faint stars, and when twilight (or moonlight) raises
# the noise, every star's contrast statistic grows while its true significance falls -
# so detections SURGE at the dawn/dusk edges (validated on a 6-camera dark site over 16
# nights: surges lock to sun altitude -15 +/- 2 deg on every camera regardless of
# pointing). The fix thresholds the statistic against its own measured background level:
# the median of the contrast field is noise-dominated (star neighborhoods are a tiny
# minority of pixels), so NOISE_CONTRAST_FACTOR times the median tracks the noise floor
# with a constant false-admission margin - the gate deepens on quiet cameras and RISES
# with the noise (twilight, moonlight), both in the statistically correct direction.
# The configured intensity_threshold is NOT applied on the adaptive path (station
# validation showed capping the gate at the configured value reintroduces the twilight
# surge the moment noise exceeds it). There is no fixed-threshold path; the configured
# value is retained in signatures for API compatibility only.
#
# The noise level is measured on usable pixels only: masked pixels (zeroed, plus the band
# where the contrast window reaches into the mask) and clipped pixels (black or saturated)
# carry no noise information, and counting them drags the median toward zero - a heavily
# masked camera would otherwise lose its gate. The gate holds no absolute ADU number: the
# only floor is a few quantization steps of the image actually used (1/256 ADU for the
# 16-bit avepixel, 1 ADU for the 8-bit one), below which a measured noise level means
# nothing. An ADU floor does not survive camera changes - a 4 ADU floor never acted on a
# heavily noise-reduced firmware (avepixel noise ~0.5 ADU, gate ~12 ADU) but took the gate
# over on an NR-off one with lower gain (avepixel noise ~0.1 ADU: 4 ADU = 2x the intended
# gate, ~3x fewer stars).
NOISE_CONTRAST_FACTOR = 3.0
MIN_CONTRAST_FLOOR_STEPS = 2.0   # floor in quantization steps of the image - only guards a
                                 # flat image (near-zero contrast) from opening the gate
MIN_VALID_FRACTION = 0.05        # fewer usable pixels than this (mostly masked or clipped
                                 # frame) - no noise measurement, star extraction is skipped


def adaptiveContrastThreshold(contrast, bit_depth=8, factor=None, valid=None, quant_step=None):
    """ Noise-adaptive candidate threshold for the local-contrast statistic.

    Arguments:
        contrast: [ndarray] The (local max - local min) contrast field of the smoothed
            image, in image ADU.

    Keyword arguments:
        bit_depth: [int] Image bit depth, sets the default quantization step.
        factor: [float] Gate as a multiple of the contrast-field median (the sensitivity
            knob, config option star_gate_factor). None uses NOISE_CONTRAST_FACTOR.
        valid: [ndarray of bool] Pixels to measure the noise on (see extractStars). None or
            an all-False map uses the whole field.
        quant_step: [float] Quantization step of the image in image ADU (1/256 of the 8-bit
            step for the 16-bit avepixel). None uses one step of the image bit depth.

    Return:
        threshold: [float] Contrast threshold in image ADU.
    """

    if factor is None:
        factor = NOISE_CONTRAST_FACTOR

    if quant_step is None:
        quant_step = 2.0**(bit_depth - 8)

    if (valid is not None) and np.any(valid):
        noise_level = float(np.median(contrast[valid]))
    else:
        noise_level = float(np.median(contrast))

    return max(factor*noise_level, MIN_CONTRAST_FLOOR_STEPS*quant_step)


def starGate(img, mask=None, border=10, neighborhood_size=10, bit_depth=8, factor=None, quant_step=None):
    """ The star candidate gate of extractStars: the noise-adaptive threshold on the local contrast
        (local max - local min) of the 2x2-smoothed image. Shared with the flux noise term
        (RMS.MeteorNoise), which compares it with the meteor detection threshold.

    Arguments:
        img: [ndarray] Image (the prepared average, see starImageFF).

    Keyword arguments:
        mask: [MaskStructure] Mask, or None.
        border: [int] Border excluded from the noise measurement (px).
        neighborhood_size: [int] Size of the local max/min window (px).
        bit_depth: [int] Image bit depth.
        factor: [float] Gate as a multiple of the median contrast (config star_gate_factor).
        quant_step: [float] Quantization step of img in ADU.

    Return:
        (threshold, img_convolved, img_max, img_min), or None if too few pixels are usable.
    """

    # Apply a mean filter to the image to reduce noise
    img_convolved = ndimage.filters.convolve(img, weights=np.full((2, 2), 1.0/4))

    # Local maxima and minima
    img_max = filters.maximum_filter(img_convolved, neighborhood_size)
    img_min = filters.minimum_filter(img_convolved, neighborhood_size)
    contrast = img_max - img_min

    # Usable pixels for the noise measurement: inside the border, unmasked, and not clipped
    # (black or saturated). Pixels whose contrast window reaches into the mask or the border
    # are dropped too - the zeroed mask makes their contrast an edge, not noise
    valid = np.ones(img.shape, dtype=bool)

    if border > 0:
        valid[:border, :] = False
        valid[-border:, :] = False
        valid[:, :border] = False
        valid[:, -border:] = False

    if (mask is not None) and (mask.img.shape == img.shape):
        valid &= (mask.img > 0)

    valid = filters.minimum_filter(valid.astype(np.uint8), neighborhood_size + 1).astype(bool)

    saturation_level = 0.98*(2**bit_depth - 1)
    valid &= (img > 0) & (img < saturation_level)

    if np.count_nonzero(valid) < MIN_VALID_FRACTION*valid.size:
        return None

    # Noise-adaptive gate (see adaptiveContrastThreshold): deepens on quiet images and
    # rises with the noise - there is no fixed-threshold path
    threshold = adaptiveContrastThreshold(contrast, bit_depth=bit_depth,
        factor=factor, valid=valid, quant_step=quant_step)

    return threshold, img_convolved, img_max, img_min


def extractStars(img, img_median=None, mask=None, gamma=1.0, max_star_candidates=1000, border=10,
                 neighborhood_size=10, intensity_threshold=18,
                 segment_radius=4, roundness_threshold=0.5, max_feature_ratio=0.8, bit_depth=8,
                 extra_info=None, gate_factor=None, show_candidates=False,
                 hot_pixels=None, hot_pixels_radius=2.0, quant_step=None):
    """ Extracts stars on a given image by searching for local maxima and applying PSF fit for star 
        confirmation.

    Arguments:
        img: [ndarray] Image data.

    Keyword arguments:
        img_median: [float] Median value of the image. If not given, it will be computed.
        mask: [ndarray] Mask image. None by default.
        gamma: [float] Gamma correction factor for the image.
        max_star_candidates: [int] Maximum number of star candidates to process. If more candidates
            are found (e.g. the image is flooded with noise or glare around the Moon), only the
            max_star_candidates most prominent ones are kept.
        border: [int] apply a mask on the detections by removing all that are too close to the given image 
            border (in pixels)
        neighborhood_size: [int] size of the neighbourhood for the maximum search (in pixels)
        intensity_threshold: [float] IGNORED - the candidate gate is derived from the
            measured image noise (see adaptiveContrastThreshold). Retained for API
            compatibility only.
        gate_factor: [float] Sensitivity knob: gate as a multiple of the measured noise
            contrast (config star_gate_factor). None uses the module default.
        segment_radius: [int] Radius (in pixels) of image segment around the detected star on which to 
            perform the fit.
        roundness_threshold: [float] Minimum ratio of 2D Gaussian sigma X and sigma Y to be taken as a stars
            (hot pixels are narrow, while stars are round).
        max_feature_ratio: [float] Maximum ratio between 2 sigma of the star and the image segment area.
        bit_depth: [int] Bit depth of the image. 8 bits by default.
        show_candidates: [bool] Show the raw star candidates before PSF fitting and the successfully fitted
            stars afterwards. False by default.
        hot_pixels: [ndarray] Nx2 array of blacklisted (x, y) hot pixel positions. Candidates within
            hot_pixels_radius of one are dropped before the candidate cap and PSF fit, and their
            (x, y) positions are stored in extra_info['hot_pixel_hits']. None by default (no
            filtering).
        hot_pixels_radius: [float] Match radius for hot_pixels (in pixels).
        quant_step: [float] Quantization step of img in image ADU - 1/256 of the 8-bit step when
            img is the 16-bit avepixel scaled to 8-bit units. Sets the gate floor. None uses one
            step of bit_depth.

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

    # Smoothed image, local maxima and the noise-adaptive candidate gate (see starGate)
    gate = starGate(img, mask=mask, border=border, neighborhood_size=neighborhood_size,
        bit_depth=bit_depth, factor=gate_factor, quant_step=quant_step)

    # A mostly masked or clipped frame leaves no noise to measure - skip it rather than
    # guess a gate
    if gate is None:
        log.debug('Too few usable pixels for the noise measurement, skipping star extraction')
        return False

    threshold, img_convolved, img_max, img_min = gate
    maxima = (img_convolved == img_max)
    contrast = img_max - img_min

    # Report the gate actually applied - the tuner and the station logs need the ADU value,
    # which depends on the frame's own noise and cannot be recovered from the factor alone
    if extra_info is not None:
        extra_info['gate_adu'] = float(threshold)

    diff = (contrast > threshold)
    maxima[diff == 0] = 0

    # Apply a border mask
    border_mask = np.ones_like(maxima)*255
    border_mask[:border,:] = 0
    border_mask[-border:,:] = 0
    border_mask[:,:border] = 0
    border_mask[:,-border:] = 0
    maxima = MaskImage.applyMask(maxima, border_mask, image=True)

    # Remove all detections close to the mask image
    if mask is not None:
        erosion_kernel = np.ones((5, 5), mask.img.dtype)
        mask_eroded = cv2.erode(mask.img, erosion_kernel, iterations=1)

        maxima = MaskImage.applyMask(maxima, mask_eroded, image=True)


    # Find and label the maxima
    labeled, num_objects = ndimage.label(maxima)

    # Store the raw candidate count if requested
    if extra_info is not None:
        extra_info['num_candidates'] = num_objects

    label_index = list(range(1, num_objects + 1))

    # Drop candidates at blacklisted hot pixel positions before the candidate cap. Hot pixels are
    # sharp and bright, so they outrank faint stars in the prominence ranking below and fill the
    # budget (a camera without in-camera defect correction shows hundreds per frame) - and fitting
    # them only to discard them later wastes the PSF budget the cap exists to bound. Their
    # positions are returned in extra_info so the nightly blacklist analysis can still run its
    # stationarity tests on them (refreshing an entry on mere presence would make a wrongly
    # blacklisted slow star permanent)
    com_all = None
    if (hot_pixels is not None) and (num_objects > 0) and len(hot_pixels):

        # Centres of mass of every candidate, kept so the survivors' are looked up below rather
        # than computed in a second full-image pass (a label's centre does not depend on which
        # other labels are requested)
        com_all = np.array(ndimage.center_of_mass(img_convolved, labeled, label_index))
        cand_yx = com_all + 0.5
        is_hot = matchHotPixels(cand_yx[:, 1], cand_yx[:, 0], hot_pixels, hot_pixels_radius)

        if extra_info is not None:

            # The candidate position is the centre of the winning 2x2 mean-filter block, i.e. a
            # pixel corner up to 0.5 px off a single-pixel source in each axis. Report the
            # brightest raw pixel of that block instead, which matches the PSF fit positions the
            # blacklist entries come from
            hot_yx = cand_yx[is_hot]
            y0 = np.clip(np.floor(hot_yx[:, 0] - 0.5).astype(int), 0, img.shape[0] - 2)
            x0 = np.clip(np.floor(hot_yx[:, 1] - 0.5).astype(int), 0, img.shape[1] - 2)
            block = np.stack([img[y0, x0], img[y0, x0 + 1], img[y0 + 1, x0], img[y0 + 1, x0 + 1]])
            brightest = np.argmax(block, axis=0)

            extra_info['hot_pixel_hits'] = [(float(x + b%2), float(y + b//2))
                for y, x, b in zip(y0, x0, brightest)]

        label_index = [label for label, hot in zip(label_index, is_hot) if not hot]

    elif extra_info is not None:
        extra_info['hot_pixel_hits'] = []

    # If there are too many candidates (e.g. the image is flooded with sensor noise or glare around
    # the Moon), subsample them instead of skipping the image. The PSF fit below rejects the
    # non-star candidates. This bounds the PSF fitting cost to max_star_candidates.
    if len(label_index) > max_star_candidates:

        log.warning('Too many candidate stars ({:d}/{:d}), keeping the {:d} most prominent ones'.format(
            len(label_index), max_star_candidates, max_star_candidates))

        # Rank the candidates by their peak height above the local background (white top-hat,
        # i.e. the image minus its morphological opening). Unlike the raw pixel value, this is
        # insensitive to brightness gradients, so stars rank above noise on glare or clouds.
        opening = filters.maximum_filter(img_min, neighborhood_size)
        tophat = img_convolved - opening
        prominence = np.array(ndimage.maximum(tophat, labeled, label_index))

        # Stratify the selection on a spatial grid so that the sample stays spatially uniform.
        # A purely global prominence ranking would bias the sample toward the image centre
        # (vignetting dims the stars near the edges) and let noisy regions (e.g. around the
        # Moon) crowd out real stars elsewhere. Each tile gets an equal share of the budget,
        # filled by local prominence; any unused share goes to the most prominent leftovers.
        # Size the grid so each tile's share stays meaningful (at least ~4 candidates).
        n_tiles = int(np.clip(np.sqrt(max_star_candidates/4.0), 2, 8))
        positions = np.array(ndimage.maximum_position(tophat, labeled, label_index))
        tile_y = np.clip(positions[:, 0]*n_tiles//img.shape[0], 0, n_tiles - 1)
        tile_x = np.clip(positions[:, 1]*n_tiles//img.shape[1], 0, n_tiles - 1)
        tile_id = (tile_y*n_tiles + tile_x).astype(int)

        tile_quota = max(1, max_star_candidates//(n_tiles*n_tiles))
        tile_counts = np.zeros(n_tiles*n_tiles, dtype=int)

        selected = []
        leftover = []
        for i in np.argsort(prominence)[::-1]:
            if (tile_counts[tile_id[i]] < tile_quota) and (len(selected) < max_star_candidates):
                tile_counts[tile_id[i]] += 1
                selected.append(i)
            else:
                leftover.append(i)

        # Fill any remaining budget with the most prominent unselected candidates
        selected.extend(leftover[:max_star_candidates - len(selected)])

        # Convert positional indices to labels
        label_index = [label_index[i] for i in selected]

    # Find centres of mass of each labeled objects (labels are 1..num_objects, so label - 1 indexes
    # the array computed for the hot pixel check)
    if com_all is not None:
        xy = com_all[np.asarray(label_index, dtype=np.intp) - 1].reshape(-1, 2)
    else:
        xy = np.array(ndimage.center_of_mass(img_convolved, labeled, label_index))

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
    

    # Compute the FWHM from the RMS mean of the two axis sigmas, so it collapses to the standard
    # 2.355*sigma for a circular star. The previous quadrature sum sqrt(sigma_x^2 + sigma_y^2)
    # overestimated the FWHM by a factor of sqrt(2), and disagreed with the moment-based FWHM
    # measured by SkyFit2 on manually picked stars.
    sigma_x_fitted = np.array(sigma_x_fitted)
    sigma_y_fitted = np.array(sigma_y_fitted)
    sigma_fitted = np.sqrt((sigma_x_fitted**2 + sigma_y_fitted**2)/2)
    fwhm = 2.355*sigma_fitted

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

    # The historical intensity-threshold sweep is obsolete: the candidate gate is
    # noise-adaptive, so a single extraction already operates at the depth the image
    # statistically supports
    background = snr = saturated_count = None

    status = extractStars(img, img_median=img_median, mask=mask,
                            max_star_candidates=max_star_candidates,
                            segment_radius=segment_radius, bit_depth=bit_depth)

    if status is not False:
        x_data, y_data, amplitude, intensity, fwhm, background, snr, saturated_count = status
        x_data = np.array(x_data)
        y_data = np.array(y_data)

        if verbose:
            print("Adaptive gate found {:d} stars".format(len(x_data)))

    return x_data, y_data, amplitude, intensity, fwhm, background, snr, saturated_count


def starImageFF(ff, config, dark=None, flat_struct=None, mask=None):
    """ The average image of an FF that star extraction works on: the full-precision average if
        the FF carries one, dark subtracted, flat fielded and masked. Shared with the flux noise
        term (RMS.MeteorNoise).

    Arguments:
        ff: [FF struct] FF file.
        config: [Config]

    Keyword arguments:
        dark: [ndarray] Dark frame, or None.
        flat_struct: [Flat struct] Flat field, or None.
        mask: [MaskStructure] Mask, or None.

    Return:
        (avepixel, quant_step): the image and its quantization step in ADU.
    """

    # Use the full-precision average if the FF file carries one (16-bit fixed point, 1/256 ADU
    # units), otherwise the 8-bit avepixel. The extra precision reduces the photometric scatter
    # of faint stars, whose per-pixel signal is comparable to the 1 ADU quantization step
    quant_step = 2.0**(config.bit_depth - 8)
    if getattr(ff, 'avepixel16', None) is not None:
        avepixel = ff.avepixel16.astype(np.float32)/256.0
        quant_step /= 256.0
    else:
        avepixel = ff.avepixel

    # Apply the dark frame
    if dark is not None:
        avepixel = Image.applyDark(avepixel, dark)

        # cv2.subtract only clips at zero for integer types; do the same on the float path
        if avepixel.dtype != np.uint8:
            avepixel = np.clip(avepixel, 0, None)

    # Apply the flat
    if flat_struct is not None:
        avepixel = Image.applyFlat(avepixel, flat_struct)

    # Mask the image
    if mask is not None:
        avepixel = MaskImage.applyMask(avepixel, mask)

    return avepixel, quant_step


def extractStarsFF(
        ff_dir, ff_name,
        flat_struct=None, dark=None, mask=None,
        config=None,
        border=10,
        max_global_intensity=230,
        neighborhood_size=10, intensity_threshold=18,
        segment_radius=4, roundness_threshold=0.5, max_feature_ratio=0.8,
        extra_info=None, show_candidates=False, hot_pixels=None
        ):
    """ Extracts stars on a given FF bin by searching for local maxima and applying PSF fit for star 
        confirmation.

        Source of one part of the code: 
    http://stackoverflow.com/questions/9111711/get-coordinates-of-local-maxima-in-2d-array-above-certain-value
    
    Arguments:
        ff_dir: [str] Path to directory where FF files are.
        ff_name: [str] Name of the FF file.
        config: [config object] configuration object (loaded from the .config file)
        max_global_intensity: [int] maximum median intensity of an image before it is discarded as too bright. 230 by default.
        border: [int] apply a mask on the detections by removing all that are too close to the given image 
            border (in pixels)
        neighborhood_size: [int] size of the neighbourhood for the maximum search (in pixels)
        intensity_threshold: [float] a threshold for cutting the detections which are too faint (0-255)
        flat_struct: [Flat struct] Structure containing the flat field. None by default.
        dark: [ndarray] Dark frame. None by default.
        mask: [ndarray] Mask image. None by default.
        show_candidates: [bool] Show the raw star candidates before PSF fitting and the successfully fitted
            stars afterwards. False by default.
        hot_pixels: [ndarray] Nx2 array of blacklisted (x, y) hot pixel positions, dropped before the
            candidate cap (see extractStars). None by default.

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
        gate_factor = getattr(config, 'star_gate_factor', None)
    else:
        gate_factor = None

    # Load the FF bin file
    ff = FFfile.read(ff_dir, ff_name)


    # If the FF file could not be read, skip star extraction
    if ff is None:
        return error_return


    # The average image star extraction works on (see starImageFF)
    avepixel, quant_step = starImageFF(ff, config, dark=dark, flat_struct=flat_struct, mask=mask)


    # Calculate image mean and stddev
    img_median = np.median(avepixel)

    # Check if the image is too bright and skip the image (scale the cutoff to the image bit depth)
    max_global_intensity_scaled = max_global_intensity*(2**(config.bit_depth - 8))
    if img_median > max_global_intensity_scaled:
        log.info('{:s} is too bright, skipping star extraction (median {:.0f} > {:d})'.format(
            ff_name, img_median, max_global_intensity_scaled))
        return error_return

    # Get the image data from the average pixel image
    img = avepixel.astype(np.float32)


    # Find the stars in the image
    status = extractStars(
        img, img_median=img_median,
        mask=mask, gamma=responseOf(config),
        max_star_candidates=config.max_stars, border=border,
        neighborhood_size=neighborhood_size, intensity_threshold=intensity_threshold,
        segment_radius=segment_radius, roundness_threshold=roundness_threshold,
        max_feature_ratio=max_feature_ratio, bit_depth=config.bit_depth,
        extra_info=extra_info, gate_factor=gate_factor, show_candidates=show_candidates,
        hot_pixels=hot_pixels, hot_pixels_radius=getattr(config, 'hot_pixels_radius', 2.0),
        quant_step=quant_step
    )

    # If the star extraction failed, return an empty list
    if status is False:
        return error_return
    
    # Unpack the star data
    x_arr, y_arr, amplitude, intensity, fwhm, background, snr, saturated_count = status


    log.debug('extracted ' + str(len(x_arr)) + ' stars from ' + ff_name)
    return ff_name, x_arr, y_arr, amplitude, intensity, fwhm, background, snr, saturated_count


def extractStarsImgHandle(img_handle,
        flat_struct=None, dark=None, mask=None,
        config=None, 
        border=10,
        max_global_intensity=230,
        neighborhood_size=10, intensity_threshold=18,
        segment_radius=4, roundness_threshold=0.5, max_feature_ratio=0.8,
        hot_pixels=None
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
        max_global_intensity: [int] maximum median intensity of an image before it is discarded as too bright. 230 by default.
        border: [int] apply a mask on the detections by removing all that are too close to the given image 
            border (in pixels)
        neighborhood_size: [int] size of the neighbourhood for the maximum search (in pixels)
        intensity_threshold: [float] a threshold for cutting the detections which are too faint (0-255)
        segment_radius: [int] Radius (in pixels) of image segment around the detected star on which to 
            perform the fit.
        roundness_threshold: [float] Minimum ratio of 2D Gaussian sigma X and sigma Y to be taken as a stars
            (hot pixels are narrow, while stars are round).
        max_feature_ratio: [float] Maximum ratio between 2 sigma of the star and the image segment area.
        hot_pixels: [ndarray] Nx2 array of blacklisted (x, y) hot pixel positions, dropped before the
            candidate cap (see extractStars). None by default.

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
        gate_factor = getattr(config, 'star_gate_factor', None)
    else:
        gate_factor = None


    star_list = []


    # Set the reference frame to 0
    img_handle.setFrame(0)

    # Go through all the chunks in the image handle
    for chunk_no in range(img_handle.total_fr_chunks):

        # Load one video frame chunk
        ff_tmp = img_handle.loadChunk()

        # Extract the image to work on, preferring the full-precision average if the chunk
        # carries one (16-bit fixed point, 1/256 ADU units)
        quant_step = 2.0**(config.bit_depth - 8)
        if getattr(ff_tmp, 'avepixel16', None) is not None:
            avepixel = ff_tmp.avepixel16.astype(np.float32)/256.0
            quant_step /= 256.0
        else:
            avepixel = ff_tmp.avepixel


        # Apply the dark frame
        if dark is not None:
            avepixel = Image.applyDark(avepixel, dark)

            # cv2.subtract only clips at zero for integer types; do the same on the float path
            if avepixel.dtype != np.uint8:
                avepixel = np.clip(avepixel, 0, None)

        # Apply the flat
        if flat_struct is not None:
            avepixel = Image.applyFlat(avepixel, flat_struct)

        # Mask the FF file
        if mask is not None:
            avepixel = MaskImage.applyMask(avepixel, mask, ff_flag=False)


        # Calculate image mean and stddev
        img_median = np.median(avepixel)

        # Check if the chunk is too bright and skip it (scale the cutoff to the image bit depth).
        # Only this chunk is skipped - other chunks in the image handle are still processed.
        max_global_intensity_scaled = max_global_intensity*(2**(config.bit_depth - 8))
        if img_median > max_global_intensity_scaled:
            log.info('Chunk {:d} is too bright, skipping star extraction (median {:.0f} > {:d})'.format(
                chunk_no, img_median, max_global_intensity_scaled))

            img_handle.nextChunk()
            continue

        # Get the image data from the average pixel image
        img = avepixel.astype(np.float32)

        # Extract stars from the average pixel image
        status = extractStars(
            img, img_median=img_median,
            mask=mask, gamma=responseOf(config),
            max_star_candidates=config.max_stars, border=border,
            neighborhood_size=neighborhood_size, intensity_threshold=intensity_threshold,
            segment_radius=segment_radius, roundness_threshold=roundness_threshold,
            max_feature_ratio=max_feature_ratio, bit_depth=config.bit_depth,
            hot_pixels=hot_pixels, hot_pixels_radius=getattr(config, 'hot_pixels_radius', 2.0),
            quant_step=quant_step
        )

        # If the star extraction failed, skip this chunk
        if status is False:
            img_handle.nextChunk()
            continue

        # Unpack the star data
        x_arr, y_arr, amplitude, intensity, fwhm, background, snr, saturated_count = status


        # Construct an FF name from the chunk time
        ff_name = FFfile.constructFFName(
            config.stationID, img_handle.currentTime(dt_obj=True, beginning=True)
            )

        # Print the results
        print()
        print("FF name:", ff_name)
        print("Num frames:", img_handle.chunk_frames)
        print("Number of stars:", len(x_arr))
        for x, y, a, i, f, bg, s, satcnt in zip(x_arr, y_arr, amplitude, intensity, fwhm, background, snr, saturated_count):
            print("{:7.2f} {:7.2f} {:9d} {:6d} {:5.2f} {:6d} {:5.2f} {:6d}".format(
                round(y, 2), round(x, 2), 
                int(a), int(i), f, int(bg), s, int(satcnt)
                )
            )


        # CALSTARS format: Y(0) X(1) IntensSum(2) Ampltd(3) FWHM(4) BgLvl(5) SNR(6) NSatPx(7)
        # Note: intensity=IntensSum (integrated), amplitude=Ampltd (peak)
        star_list.append(
            [ff_name, list(zip(y_arr, x_arr, intensity, amplitude, fwhm, background, snr, saturated_count))]
             )

        # Go to the next chunk
        img_handle.nextChunk()
    

    # If the star list is empty, return the error return
    if not star_list:
        return error_return

    return star_list




def psfDecodeLUT(gamma, wp):
    """ The decode table (code -> linear, in 0..wp units) the PSF fit encodes its model through, or None
        for a linear response.

    A star is a Gaussian in LIGHT. On a non-linear camera (a gamma, or the camera's own response
    table) the codes are not, so fitPSF fits a linear-light Gaussian passed through this table to the
    codes. For gamma 1.0 there is nothing to encode and the original fit runs unchanged.

    Arguments:
        gamma: [float or ResponseCurve] The station's gamma, or the camera's response table.
        wp: [int] White point (2**bit_depth - 1).

    Return:
        lut: [ndarray or None] Strictly increasing, wp + 1 entries, lut[wp] = wp.
    """

    table = Image._cameraTable(gamma)
    if table is not None:
        return np.ascontiguousarray(table.decodeLUT(wp), dtype=np.float64)

    g = float(Image._gammaValue(gamma))
    if g == 1.0:
        return None

    return wp*(np.arange(wp + 1, dtype=np.float64)/wp)**(1.0/g)


def psfEncodeIndex(lut, bins_per_code=16):
    """ The interval index the Cython encoded-Gaussian residual inverts lut with: on a uniform grid
        of M + 1 linear values, the last code whose linear value is at or below each one.

    Return:
        (lut_index, index_scale): [ndarray int32, float] with index_scale = M/lut[-1].
    """

    m = bins_per_code*(len(lut) - 1)
    grid = np.arange(m + 1, dtype=np.float64)*(lut[-1]/m)
    lut_index = np.clip(np.searchsorted(lut, grid, side='right') - 1, 0, len(lut) - 2).astype(np.int32)

    return lut_index, m/lut[-1]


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
        bit_depth: [int] Bit depth of the image.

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

    # Threshold for the reported numbers of saturated pixels (98% of the dynamic range)
    saturation_threshold_report = int(round(0.98*(2**bit_depth - 1)))

    # On a non-linear camera the Gaussian is fitted in linear light and encoded through the response
    # (see psfDecodeLUT): the codes of a star are not a Gaussian, and fitting them as one inflated the
    # FWHM of bright stars by up to 17% and moved their centres by ~0.1 px (US05E1, 2026-10-05).
    # None = linear response = the original fit.
    decode_lut = psfDecodeLUT(gamma, 2**bit_depth - 1)
    if decode_lut is not None:
        code_axis = np.arange(len(decode_lut), dtype=np.float64)
        decode = lambda c: np.interp(c, code_axis, decode_lut)
        encode = lambda v: np.interp(v, decode_lut, code_axis)
        img_median_lin = float(decode(img_median))
        lut_index, index_scale = psfEncodeIndex(decode_lut)
    
    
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

        # Create x and y indices
        y_ind, x_ind = np.indices(star_seg.shape, dtype=np.int32)

        # Estimate saturation level from image type
        saturation = (2**bit_depth - 1)*np.ones_like(y_ind)

        # Skip empty segments (can happen at the very edge of the image)
        if star_seg.size == 0:
            continue

        # Seed the amplitude from this segment's peak so the fit converges regardless of bit
        # depth. A fixed amplitude guess (e.g. 30, an 8-bit value) starts ~1000x too low on
        # 16-bit data, so bright stars never converge within maxfev and are silently dropped.
        amp_guess = max(float(np.max(star_seg)) - img_median, 1.0)
        initial_guess = (amp_guess,) + init_pos_sigma + (img_median,)

        if decode_lut is not None:

            # Linear-light Gaussian encoded through the response, fitted to the codes. The amplitude
            # and offset are in linear units (the scale of decode_lut).
            amp_guess_lin = max(float(decode(float(np.max(star_seg)))) - img_median_lin, 1e-3)
            initial_guess = (amp_guess_lin,) + init_pos_sigma + (img_median_lin,)

            if CYTHON_PSF:
                popt, cov_x, infodict, mesg, ier = opt.leastsq(
                    twoDGaussianResidualsEncoded, np.asarray(initial_guess, dtype=np.float64),
                    args=(y_ind.astype(np.float64), x_ind.astype(np.float64), decode_lut, lut_index,
                          index_scale, star_seg.ravel().astype(np.float64)),
                    maxfev=200, full_output=True)

                if ier not in (1, 2, 3, 4):
                    continue

            else:
                saturation_lin = decode_lut[-1]*np.ones_like(y_ind)
                encoded_model = lambda params, *p: encode(twoDGaussian(params, *p))
                try:
                    popt, pcov = opt.curve_fit(encoded_model, (y_ind, x_ind, saturation_lin),
                        star_seg.ravel(), p0=initial_guess, maxfev=200)
                except RuntimeError:
                    continue

        # Fit the 2D Gaussian with the limited number of iterations - this reduces the processing
        # time and most of the bad star candidates take more iterations to fit
        elif CYTHON_PSF:

            # Call leastsq directly with the C residual function. This is the same LM engine with
            # the same tolerances and iteration limit as the curve_fit call below, minus the
            # per-call Python wrapper around the model, which dominates the run time once the
            # model evaluation itself is fast.
            popt, cov_x, infodict, mesg, ier = opt.leastsq(
                twoDGaussianResiduals, np.asarray(initial_guess, dtype=np.float64),
                args=(y_ind.astype(np.float64), x_ind.astype(np.float64),
                      float(2**bit_depth - 1), star_seg.ravel().astype(np.float64)),
                maxfev=200, full_output=True)

            # Skip stars that can't be fitted in 200 iterations (the same set of success
            # statuses that curve_fit accepts)
            if ier not in (1, 2, 3, 4):
                continue

        else:
            try:
                popt, pcov = opt.curve_fit(twoDGaussianModel, (y_ind, x_ind, saturation),
                    star_seg.ravel(), p0=initial_guess, maxfev=200)
            except RuntimeError:
                # Skip stars that can't be fitted in 200 iterations
                continue

        # Unpack fitted gaussian parameters
        amplitude, yo, xo, sigma_y, sigma_x, theta, offset = popt

        # Take absolute values of some parameters
        amplitude = abs(amplitude)

        # Encoded fit: the background is already linear; report the amplitude in codes (peak minus
        # background), as the code-domain fit did, so CALSTARS keeps its units
        offset_lin = None
        if decode_lut is not None:
            offset_lin = max(float(offset), 0.0)
            amplitude = float(encode(offset_lin + amplitude) - encode(offset_lin))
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

        # Correct the background for gamma (the encoded fit's background is linear already)
        if offset_lin is not None:
            bg_corrected = offset_lin
        else:
            bg_corrected = Image.gammaCorrectionScalar(offset, gamma, wp=gamma_wp)

        # Subtract the background from the star segment and compute the total intensity
        intensity = np.sum(star_seg_crop_corr - bg_corrected)

        # Skip stars with zero intensity
        if intensity <= 0:
            continue


        ### Compute the star's SNR

        # Number of pixels that were summed into the intensity (the crop, not the 3 sigma ellipse)
        star_px_count = star_seg_crop.size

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
        snr = Image.signalToNoise(intensity, star_px_count, bg_corrected, bg_std)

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




def extractStarsFFHotPixels(ff_dir, ff_name, flat_struct, dark, mask, config, hot_pixels):
    """ Pool worker for extractStarsAndSave: extractStarsFF with the hot pixel blacklist applied
        before the candidate cap.

    Return:
        (result, hot_pixel_hits): the extractStarsFF result and the list of (x, y) positions of the
            candidates dropped as blacklisted hot pixels (see extractStars).
    """

    extra_info = {}

    result = extractStarsFF(ff_dir, ff_name, flat_struct=flat_struct, dark=dark, mask=mask,
        config=config, extra_info=extra_info, hot_pixels=hot_pixels)

    return result, extra_info.get('hot_pixel_hits', [])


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

    # Blacklisted hot pixels are dropped before the candidate cap; their positions are collected
    # for the blacklist update below
    hot_pixels = None
    if getattr(config, 'hot_pixels_filter', True):
        from RMS import HotPixels
        hot_pixels = HotPixels.loadHotPixelCoords(ff_dir, config)
    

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

            # Run the extraction
            extra_info = {}
            result = extractStarsFF(
                ff_dir, ff_name, flat_struct=flat_struct, dark=dark, mask=mask,
                config=config, show_candidates=show_candidates, extra_info=extra_info,
                hot_pixels=hot_pixels
            )

            results.append((result, extra_info.get('hot_pixel_hits', [])))


    else:

        # The number of workers should be the minimum of cores and the number of tasks, so we don't have too many
        # workers waiting for the tasks to finish
        num_cores = min(config.num_cores, len(extraction_list))

        # Run the QueuedPool for detection. The calibration and the hot pixels are the same for every file,
        # so they are given to the workers once instead of being pickled into every queued job (the mask
        # alone is ~0.9 MB per FF file at 720p, a flat adds ~15 MB, and all jobs are queued before the pool
        # starts)
        workpool = QueuedPool(extractStarsFFHotPixels, cores=num_cores, backup_dir=ff_dir,
            input_queue_maxsize=None,
            func_kwargs={'flat_struct': flat_struct, 'dark': dark, 'mask': mask, 'config': config,
                'hot_pixels': hot_pixels})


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


    # Get extraction results
    star_list = []
    hot_pixel_hits = []
    for result, hits in results:

        # Candidates dropped at blacklisted hot pixel positions, as CALSTARS-style (y, x) rows
        if hits:
            hot_pixel_hits.append([result[0], [(y, x) for x, y in hits]])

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



    dir_name = os.path.basename(os.path.abspath(ff_dir))
    if dir_name.startswith(config.stationID):
        prefix = dir_name
    else:
        prefix = "{:s}_{:s}".format(config.stationID, dir_name)

    # Generate the name for the CALSTARS file
    calstars_name = 'CALSTARS_' + prefix + '.txt'

    # Update the hot pixel blacklist from this night's stationary detections and remove all
    # blacklisted pixels before writing CALSTARS - same curation the nightly pipeline applies
    # in saveDetections, so re-extraction paths (AutoPlatepar, Flux, SkyFit2) stay clean
    if getattr(config, 'hot_pixels_filter', True):
        from RMS import HotPixels
        star_list = HotPixels.applyHotPixels(star_list, ff_dir, config,
            hot_pixel_hits=hot_pixel_hits)

    # Write detected stars to the CALSTARS file
    CALSTARS.writeCALSTARS(star_list, ff_dir, calstars_name, config.stationID, config.height, config.width,
        examined=len(results))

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
        print('  ROW     COL       amp  intens FWHM Bg SNR SatCount')
        for x, y, max_ampl, level, fwhm, background, snr, saturated_count in star_data:
            print(' {:7.2f} {:7.2f} {:6d} {:6d} {:5.2f} {:6d} {:5.2f} {:6d}'.format(round(y, 2), round(x, 2), int(max_ampl), \
                int(level), fwhm, int(background), snr, saturated_count))


        x2, y2, amplitude, intensity, fwhm_data, background, snr, saturated_count = np.array(star_data).T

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



