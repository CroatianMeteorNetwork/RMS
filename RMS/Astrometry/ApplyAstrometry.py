""" This module contains procedures for applying astrometry and field corrections to meteor data.
"""

# The MIT License

# Copyright (c) 2016 Denis Vida

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

from __future__ import (absolute_import, division, print_function,
                        unicode_literals)

import argparse
import copy
import datetime
import os
import shutil
import sys

import numpy as np


import RMS.Formats.Platepar
import scipy.optimize
from RMS.Astrometry.AtmosphericExtinction import atmosphericExtinctionCorrection
from RMS.Astrometry.Conversions import (trueOfDateRaDec2J2000,
                                        date2JD, 
                                        jd2Date, 
                                        raDec2AltAz,
                                        trueRaDec2ApparentAltAz,
                                        AEGeoidH2LatLonAlt,
                                        geo2Cartesian,
                                        vector2RaDec,
                                        latLonAlt2ENU,
                                        enu2LatLonAlt,
                                        enHeight2Up
                                        )
from RMS.Formats.FFfile import filenameToDatetime
from RMS.Formats.FTPdetectinfo import (findFTPdetectinfoFile,
                                       readFTPdetectinfo, writeFTPdetectinfo)
from RMS.Logger import getLogger
from RMS.Math import angularSeparation, cartesianToPolar, polarToCartesian
from RMS.Misc import RmsDateTime
from RMS.Routines.SphericalPolygonCheck import sphericalPolygonCheck

# Import Cython functions
import pyximport
pyximport.install(setup_args={'include_dirs':[np.get_include()]})
from RMS.Astrometry.CyFunctions import (cyraDecToXY, cyTrueRaDec2ApparentAltAz,
                                        cyTrueRaDec2ApparentAltAz_vect,
                                        cyAltAzHeight2ENU,
                                        cyTargetRefraction, cyTargetRefractionRange,
                                        cyXYToRADec,
                                        eqRefractionApparentToTrue, eqRefractionTrueToApparent,
                                        refractionScale, removeAberration,
                                        trueOfDateFromJ2000)

# Handle Python 2/3 compatibility
if sys.version_info.major == 3:
    unicode = str

# Get the logger from the main module
log = getLogger("rmslogger")


# The minimum number of stars that has to remain in the robust photometric fit. Rejecting below this
#   number makes the fit degenerate (the standard deviation of a fit on 0 or 1 stars is not defined)
MIN_PHOTOM_FIT_STARS = 3


def limitVignettingCoefficient(x_res, y_res, vignetting_coeff, delta_mag=2.5):
    """ Limit the vignetting coefficient so that the drop in brightness in the corner of the image is not
        does not exceed delta_mag magnitudes.
        
    Arguments:
        x_res: [int] Image width (px).
        y_res: [int] Image height (px).
        vignetting_coeff: [float] Vignetting coefficient (rad/px).

    Keyword arguments:
        delta_mag: [float] Maximum drop in brightness in the corner of the image (magnitudes). Default: 2.5.

    Return:
        vignetting_coeff: [float] Limited vignetting coefficient (rad/px).

    """

    # Take an absolute value of the vignetting coefficient to make sure it is positive
    vignetting_coeff = abs(vignetting_coeff)

    # Compute the distance from the center to the corner of the image
    radius = np.sqrt((x_res/2)**2 + (y_res/2)**2)

    # Restrict the vignetting coefficient to have a maximum drop of delta_mag magnitudes in the corner of 
    # the image
    vignetting_coeff_max = np.arccos((10**(-0.4*delta_mag))**(1/4))/radius

    # Limit the vignetting coefficient
    if vignetting_coeff > vignetting_coeff_max:
        vignetting_coeff = vignetting_coeff_max

    return vignetting_coeff



def correctVignetting(px_sum, radius, vignetting_coeff):
    """ Given a pixel sum, radius from focal plane centre and the vignetting coefficient, correct the pixel
        sum for the vignetting effect.
    Arguments:
        px_sum: [float] Pixel sum.
        radius: [float] Radius (px) from focal plane centre.
        vignetting_coeff: [float] Vignetting coefficient (rad/px).
    Return:
        px_sum_corr: [float] Corrected pixel sum.
    """

    # Make sure the vignetting coefficient is a number
    if vignetting_coeff is None:
        vignetting_coeff = 0.0

    return px_sum/(np.cos(vignetting_coeff*radius)**4)


def extinctionCorrectionTrueToApparent(catalog_mags, ra_data, dec_data, jd, platepar):
    """ Compute apparent magnitudes by applying extinction correction to catalog magnitudes. 

    Arguments:
        catalog_mags: [list] A list of catalog magnitudes.
        ra_data: [list] A list of catalog right ascensions (J2000) in degrees.
        dec_data: [list] A list of catalog declinations (J2000) in degrees.
        jd: [float] Julian date.
        platepar: [Platepar object]

    Return:
        corrected_catalog_mags: [list] Extinction corrected catalog magnitudes.

    """


    ### Compute star elevations above the horizon (epoch of date, true) ###

    # Compute elevation above the horizon (precession and nutation to the true equator and equinox of date,
    #   the frame of the sidereal time, evaluated once for all stars)
    _, elevation_data = trueRaDec2ApparentAltAz(np.array(ra_data, dtype=np.float64), \
        np.array(dec_data, dtype=np.float64), jd, platepar.lat, platepar.lon, refraction=False)

    elevation_data[elevation_data < 0] = 0

    ### ###

    # Correct catalog magnitudes for extinction
    extinction_correction = atmosphericExtinctionCorrection(np.array(elevation_data), platepar.elev) \
        - atmosphericExtinctionCorrection(90, platepar.elev)
    corrected_catalog_mags = np.array(catalog_mags) + platepar.extinction_scale*extinction_correction

    return corrected_catalog_mags



def extinctionCorrectionApparentToTrue(mags, x_data, y_data, jd, platepar):
    """ Compute true magnitudes by applying extinction correction to apparent magnitudes. 
    
    Arguments:
        mags: [list] A list of apparent magnitudes.
        x_data: [list] A list of pixel columns.
        y_data: [list] A list of pixel rows.
        jd: [float] Julian date.
        platepar: [Platepar object]

    Return:
        corrected_mags: [list] A list of extinction corrected magnitudes.

    """


    ### Compute star elevations above the horizon (epoch of date, true) ###

    # Compute RA/Dec in J2000
    _, ra_data, dec_data, _ = xyToRaDecPP(len(x_data)*[jd2Date(jd)], x_data, y_data, len(x_data)*[1], \
        platepar, extinction_correction=False, precompute_pointing_corr=True)

    # Compute elevation above the horizon (precession and nutation to the true equator and equinox of date,
    #   the frame of the sidereal time, evaluated once for all points)
    _, elevation_data = trueRaDec2ApparentAltAz(np.array(ra_data, dtype=np.float64), \
        np.array(dec_data, dtype=np.float64), jd, platepar.lat, platepar.lon, refraction=False)

    elevation_data[elevation_data < 0] = 0

    ### ###

    # Correct catalog magnitudes for extinction
    extinction_correction = atmosphericExtinctionCorrection(np.array(elevation_data), platepar.elev) \
        - atmosphericExtinctionCorrection(90, platepar.elev)
    corrected_mags = np.array(mags) - platepar.extinction_scale*extinction_correction

    return corrected_mags



def photomLine(input_params, photom_offset, vignetting_coeff):
    """ Line used for photometry, the slope is fixed to -2.5, only the photometric offset is given.

    Arguments:
        input_params: [tuple]
            - px_sum: [float] sum of pixel intensities.
            - radius: [float] Radius from the centre of the focal plane to the centroid.
        photom_offset: [float] The photometric offset.
        vignetting_coeff: [float] Vignetting coefficient (rad/px).
    Return:
        [float] Magnitude.
    """

    px_sum, radius = input_params

    # Apply the vignetting correction and compute the LSP
    lsp = np.log10(correctVignetting(px_sum, radius, vignetting_coeff))

    # The slope is fixed to -2.5, this comes from the definition of magnitude
    return -2.5*lsp + photom_offset



def photomLineMinimize(params, px_sum, radius, catalog_mags, fixed_vignetting, weights):
    """ Modified photomLine function used for minimization. The function uses the L1 norm for minimization.

    Arguments:
        params: [tuple]
            - photom_offset: [float] The photometric offset.
            - vignetting_coeff: [float] Vignetting coefficient (rad/px).
        px_sum: [ndarray] Sums of pixel intensities.
        radius: [ndarray] Radii from the focal plane centre (px).
        catalog_mags: [ndarray] Catalog magnitudes.
        fixed_vignetting: [float] Fixed vignetting coefficient. None by default, in which case it will be
            computed.
        weights: [ndarray] Weights for the fit.

    """

    photom_offset, vignetting_coeff = params

    if fixed_vignetting is not None:
        vignetting_coeff = fixed_vignetting

    # Compute the sum of squred residuals
    return np.sum(
        weights*np.abs(catalog_mags - photomLine((px_sum, radius), photom_offset, vignetting_coeff))
        )



# The S/N saved in the CALSTARS and FTPdetectinfo files is capped at this value
CALSTARS_SNR_CAP = 99.99


def limitingMagnitudeExcludeMask(snr_arr, saturated=None, snr_cap=CALSTARS_SNR_CAP):
    """ Flag the stars whose S/N does not follow their flux, to leave them out of the limiting magnitude fit.

        The S/N saved in the CALSTARS files is capped at CALSTARS_SNR_CAP, so the brightest stars all have the
        same S/N, and the flux of saturated stars is clipped and their measured size grows. The S/N and the
        magnitude of these stars do not follow each other like those of the other stars. SkyFit2 and the
        calibration report use the same exclusion, so they report the same limiting magnitude for the same
        stars.

    Arguments:
        snr_arr: [ndarray] Signal-to-noise ratio per star.

    Keyword arguments:
        saturated: [ndarray] Per star, a flag or the number of saturated pixels (saturated if > 0; the CALSTARS
            files without that column give -1). None (default) if unknown.
        snr_cap: [float] The cap of the S/N of the CALSTARS file (CALSTARS.readCALSTARSSNRInfo: 99.99 for the
            S/N of the CCD equation of the older files, 999.9 for the S/N against the sky). CALSTARS_SNR_CAP by
            default.

    Return:
        exclude_mask: [ndarray of bool] True for the stars to leave out of the fit.
    """

    # Stars at the S/N cap
    exclude_mask = np.array(snr_arr, dtype=np.float64) >= snr_cap

    # Saturated stars
    if saturated is not None:
        exclude_mask |= np.array(saturated, dtype=np.float64) > 0

    return exclude_mask



def limitingMagnitude(mags, snr_arr, snr_targets=(5, 10), exclude_mask=None, n_frames=None, n_eff=None):
    """ Compute the limiting magnitudes at given S/N targets from the magnitudes and the S/N of stars.

        With the S/N against the noise of the sky (Image.backgroundLimitedSNR), the S/N is proportional to the
        flux, flux = 10**(-0.4*mag), so log10(S/N) = -0.4*mag + b, with the slope set by physics. Every star
        gives the magnitude a star like it would have at the target S/N, mag + 2.5*log10(S/N/target), and the
        limiting magnitude is the median of these. The slope is not fitted: the stars span only a few
        magnitudes and their S/N scatters with the noise and the star size, so a fitted slope comes out too
        flat, and the target S/N, which lies at or beyond the faintest stars, then lands far too bright.

    Arguments:
        mags: [ndarray] Apparent (vignetting + extinction corrected) magnitudes per star.
        snr_arr: [ndarray] Signal-to-noise ratio per star, against the noise of the sky (see
            Image.backgroundLimitedSNR; the S/N of the CALSTARS files counts the background level as noise
            and is too low).

    Keyword arguments:
        snr_targets: [tuple] S/N values at which to report the limiting magnitude.
        exclude_mask: [ndarray of bool] True = exclude star from the fit (e.g. saturated, see
            limitingMagnitudeExcludeMask).
        n_frames: [int] Number of frames stacked into the measurement image (the displayed
            stack depth, shown as "N=...fr"). If given and > 1, a single-frame correction is
            reported: the stack's background noise is lower than a single frame, so the LM is
            correspondingly deeper. None by default (no correction).
        n_eff: [float] Noise-equivalent frame count used to size the correction:
            delta_lm = 2.5*log10(sqrt(n_eff)). Defaults to n_frames (true mean stack,
            noise ~sqrt(n_frames)). Pass a smaller value when the stack is noisier per frame
            than an ideal mean - e.g. a median over m samples has the noise of a mean of
            m*2/pi frames, so callers pass n_eff = m*2/pi.

    Return:
        [dict] or None if there are fewer than 3 usable stars. Keys:
            'slope', 'intercept' : coefficients a, b of log10(S/N) = a*mag + b (a = -0.4)
            'scatter'            : robust standard deviation of the limiting magnitudes of the single stars
            'n_stars'            : number of stars used
            'lm'                 : dict {snr_target: limiting_magnitude}
            'eqn_str'            : multi-line annotation string for the plot
            'n_frames'           : the n_frames argument (None if not given)
            'n_eff'              : the noise-equivalent frame count used (None if not given)
            'single_frame_delta' : single-frame LM correction in mag, or None
            'single_frame_str'   : single-frame correction annotation line, or None
    """

    mags = np.array(mags, dtype=np.float64)
    snr_arr = np.array(snr_arr, dtype=np.float64)

    # Keep only finite magnitudes and positive S/N (log10 requires S/N > 0)
    mask = np.isfinite(mags) & np.isfinite(snr_arr) & (snr_arr > 0)

    # Exclude flagged stars (e.g. saturated), whose flux is capped and breaks the log-linear trend
    if exclude_mask is not None:
        mask &= ~np.array(exclude_mask, dtype=bool)

    # Need at least 3 stars for a meaningful estimate
    n_stars = int(np.sum(mask))
    if n_stars < 3:
        return None

    # The magnitude at which each star would have S/N = 1, i.e. the intercept of its line with the slope -0.4
    #   in magnitudes
    slope = -0.4
    mag_snr1 = mags[mask] + 2.5*np.log10(snr_arr[mask])

    # The median over the stars, and the scatter of the single stars (scaled median absolute deviation)
    d = np.median(mag_snr1)
    scatter = 1.4826*np.median(np.abs(mag_snr1 - d))

    # The limiting magnitude at the target S/N: LM = d - 2.5*log10(S/N)
    lm = {target: d - 2.5*np.log10(target) for target in snr_targets}

    # Single-frame correction: the measurement image stacks n_frames frames, so its
    # background noise is lower and the LM is deeper than a single frame by
    # 2.5*log10(sqrt(n_eff)), where n_eff is the noise-equivalent frame count.
    delta_lm = None
    single_frame_str = None
    if (n_frames is not None) and (n_frames > 1):
        if n_eff is None:
            n_eff = n_frames
        delta_lm = 2.5*np.log10(np.sqrt(n_eff))
        single_frame_str = "1-frame ΔLM = +{:.2f} mag".format(delta_lm)

    # Model equation line, with the stacking frame count when known
    if (n_frames is not None) and (n_frames > 1):
        eqn_str = "LM = {:.2f} - 2.5 log10(S/N) ({:d} stars, scatter {:.2f} mag, N={:d}fr)".format(d, n_stars,
            scatter, int(n_frames))
    else:
        eqn_str = "LM = {:.2f} - 2.5 log10(S/N) ({:d} stars, scatter {:.2f} mag)".format(d, n_stars, scatter)
    for target in snr_targets:
        eqn_str += "\nLM = {:.2f} mag @ S/N = {:g}".format(lm[target], target)
    if single_frame_str is not None:
        eqn_str += "\n" + single_frame_str

    return {'slope': slope, 'intercept': -slope*d, 'scatter': scatter, 'n_stars': n_stars, 'lm': lm,
            'eqn_str': eqn_str, 'n_frames': n_frames, 'n_eff': n_eff, 'single_frame_delta': delta_lm,
            'single_frame_str': single_frame_str}



def usablePhotometryStars(px_intens_list, radius_list, catalog_mags):
    """ Mark the stars which can be used in the photometric fit.

        The fit is done on the logarithm of the intensity, so an intensity <= 0 cannot be fitted (e.g. an
        integer IntensSum of 0 in CALSTARS). A single star with such an intensity, or with a non-finite
        value, makes the cost of the fit infinite or NaN everywhere. The optimizer then returns the initial
        guess (mag_lev = 10) as if it were a fit.

    Arguments:
        px_intens_list: [list] A list of sums of pixel intensities.
        radius_list: [list] A list of radii from the focal plane centre (px).
        catalog_mags: [list] A list of corresponding catalog magnitudes of stars.

    Return:
        [ndarray of bool] True for the stars with a finite, positive intensity and a finite radius and
            catalog magnitude.
    """

    # Convert everything to numpy arrays
    px_intens_arr = np.array(px_intens_list, dtype=np.float64)
    radius_arr = np.array(radius_list, dtype=np.float64)
    catalog_mags_arr = np.array(catalog_mags, dtype=np.float64)

    # A star can be fitted if its intensity has a logarithm and all its values are finite
    return np.isfinite(px_intens_arr) & (px_intens_arr > 0) & np.isfinite(radius_arr) \
        & np.isfinite(catalog_mags_arr)



def photometryFit(px_intens_list, radius_list, catalog_mags, fixed_vignetting=None, weights=None,
                  exclude_list=None):
    """ Fit the photometry on given data.

    Arguments:
        px_intens_list: [list] A list of sums of pixel intensities.
        radius_list: [list] A list of radii from the focal plane centre (px).
        catalog_mags: [list] A list of corresponding catalog magnitudes of stars.

    Keyword arguments:
        fixed_vignetting: [float] Fixed vignetting coefficient. None by default, in which case it will be
            computed.
        weights: [list] Weights for the fit. None by default, in which case the weights will be equal to 1.
        exclude_list: [list] A mask for excluding certain data points from the fit. None by default, in which
            case all data points will be used. The data points which cannot be fitted (see
            usablePhotometryStars) are always left out.

    Return:
        (photom_offset, fit_stddev, fit_resid):
            photom_params: [list]
                - photom_offset: [float] The photometric offset.
                - vignetting_coeff: [float] Vignetting coefficient (rad/px).
            fit_stddev: [float] The standard deviation of the fit.
            fit_resid: [float] Magnitude fit residuals (not finite for the data points which could not be
                fitted).
    """

    # If the weights are not given, set them to 1
    if weights is None:
        weights = np.ones(len(px_intens_list))
    else:
        # Normalize the weights to have a sum of 1
        weights = np.array(weights)
        weight_sum = np.sum(weights)
        if weight_sum > 0:
            weights = weights / weight_sum
        else:
            # Fall back to equal weights if sum is zero
            weights = np.ones(len(px_intens_list)) / len(px_intens_list)

    # If the exclude list is not given, set it to an empty list
    if exclude_list is None:
        exclude_list = np.zeros(len(px_intens_list), dtype=np.int32)
    else:
        exclude_list = np.array(exclude_list, dtype=np.int32)


    # Select the data points used for the fit: skip the ones which are marked for exclusion and the ones
    #   which cannot be fitted (an intensity <= 0, or a non-finite value)
    px_intens_arr = np.array(px_intens_list, dtype=np.float64)
    radius_arr = np.array(radius_list, dtype=np.float64)
    catalog_mags_arr = np.array(catalog_mags, dtype=np.float64)
    fit_mask = (exclude_list == 0) & usablePhotometryStars(px_intens_arr, radius_arr, catalog_mags_arr)

    # Filter the data points
    px_intens_list_fit = px_intens_arr[fit_mask]
    radius_list_fit = radius_arr[fit_mask]
    catalog_mags_fit = catalog_mags_arr[fit_mask]
    weights_fit = np.array(weights)[fit_mask]

    # Fit a line to the star data, where only the intercept has to be estimated
    p0 = [10.0, 0.0]
    res = scipy.optimize.minimize(photomLineMinimize, p0, args=(px_intens_list_fit, \
        radius_list_fit, catalog_mags_fit, fixed_vignetting, weights_fit), method='Nelder-Mead')
    photom_offset, vignetting_coeff = res.x

    # Handle the vignetting coeff
    vignetting_coeff = np.abs(vignetting_coeff)
    if fixed_vignetting is not None:
        vignetting_coeff = fixed_vignetting

    photom_params = (photom_offset, vignetting_coeff)

    # Calculate the fit residuals (not finite for the data points which could not be fitted)
    with np.errstate(divide='ignore', invalid='ignore'):
        fit_resids = catalog_mags_arr - photomLine((px_intens_arr, radius_arr), *photom_params)
    
    # Compute the fit standard deviation of the fitted data points, including the weights
    #fit_stddev = np.std(fit_resids[exclude_list == 0])
    fit_stddev = np.sqrt(np.sum(weights_fit*(fit_resids[fit_mask])**2)/np.sum(weights_fit))

    return photom_params, fit_stddev, fit_resids



def photometryFitRobust(px_intens_list, radius_list, catalog_mags, fixed_vignetting=None):
    """ Fit the photometry on given data robustly by rejecting 2 sigma residuals several times. The stars
        which cannot be fitted (see usablePhotometryStars) are left out first.

    Arguments:
        px_intens_list: [list] A list of sums of pixel intensities.
        radius_list: [list] A list of radii from the focal plane centre (px).
        catalog_mags: [list] A list of corresponding catalog magnitudes of stars.
    Keyword arguments:
        fixed_vignetting: [float] Fixed vignetting coefficient. None by default, in which case it will be
            computed.
    Return:
        (photom_offset, fit_stddev, fit_resid, px_intens_list, radius_list, catalog_mags):
            photom_params: [list]
                - photom_offset: [float] The photometric offset.
                - vignetting_coeff: [float] Vignetting coefficient (rad/px).
            fit_stddev: [float] The standard deviation of the fit.
            fit_resid: [float] Magnitude fit residuals.
            px_intens_list: [ndarray] A list of filtered pixel intensities.
            radius_list: [ndarray] A list of filtered radii.
            catalog_mags: [ndarray] A list of filtered catalog magnitudes.
    """

    # Convert everything to numpy arrays
    px_intens_list = np.array(px_intens_list)
    radius_list = np.array(radius_list)
    catalog_mags = np.array(catalog_mags)

    # Leave out the stars which cannot be fitted (an intensity <= 0, or a non-finite value), so that they
    #   are not counted as stars of the fit and are not among the returned stars
    usable = usablePhotometryStars(px_intens_list, radius_list, catalog_mags)
    px_intens_list = px_intens_list[usable]
    radius_list = radius_list[usable]
    catalog_mags = catalog_mags[usable]


    # Reject outliers and re-fit the photometry several times
    reject_iters = 5
    for i in range(reject_iters):

        # Fit the photometry on automated star intensities (use the fixed vignetting coeff)
        photom_params, fit_stddev, fit_resid = photometryFit(px_intens_list, radius_list, catalog_mags, \
            fixed_vignetting=fixed_vignetting)

        # Skip the rejection in the last iteration
        if i < reject_iters - 1:

            # If the fit is degenerate (e.g. a single star, or a perfect fit), the rejection threshold is
            #   zero or undefined and would reject every star, leaving nothing to fit in the next
            #   iteration (which produces a NaN standard deviation). Keep the current fit instead.
            if (not np.isfinite(fit_stddev)) or (fit_stddev <= 0):
                break

            # Reject all 2 sigma residuals and all larger than 1.0 mag, and re-fit the photometry
            filter_indices = (np.abs(fit_resid) < 2*fit_stddev) & (np.abs(fit_resid) < 1.0)

            # Don't reject if too few stars would remain for a meaningful fit
            if np.count_nonzero(filter_indices) < min(MIN_PHOTOM_FIT_STARS, len(px_intens_list)):
                break

            px_intens_list = px_intens_list[filter_indices]
            radius_list = radius_list[filter_indices]
            catalog_mags = catalog_mags[filter_indices]


    # Make sure that a non-finite standard deviation is never returned, as it would poison every
    #   computation downstream (e.g. the photometric offset plots and the averaging of the offset
    #   between neighbouring FF files). A zero standard deviation is treated as "not calibrated"
    #   by the callers, which is the correct interpretation of a degenerate fit.
    if not np.isfinite(fit_stddev):
        fit_stddev = 0.0

    return photom_params, fit_stddev, fit_resid, px_intens_list, radius_list, catalog_mags



def computeFOVSize(platepar):
    """ Computes the size of the FOV in deg from the given platepar.

    Arguments:
        platepar: [Platepar instance]
    Return:
        fov_h: [float] Horizontal FOV in degrees.
        fov_v: [float] Vertical FOV in degrees.
    """

    # Construct points on the middle of every side of the image
    x_data = np.array([               0,  platepar.X_res,  platepar.X_res/2, platepar.X_res/2, platepar.X_res/2.0])
    y_data = np.array([platepar.Y_res/2, platepar.Y_res/2,                0, platepar.Y_res,   platepar.Y_res/2.0])
    time_data = np.array(len(x_data)*[jd2Date(platepar.JD)])
    level_data = np.ones(len(x_data))

    # Compute RA/Dec of the points
    _, ra_data, dec_data, _ = xyToRaDecPP(time_data, x_data, y_data, level_data, platepar, \
        extinction_correction=False)

    ra1, ra2, ra3, ra4, ra_mid = ra_data
    dec1, dec2, dec3, dec4, dec_mid = dec_data

    # Compute horizontal FOV
    fov_hl = np.degrees(angularSeparation(np.radians(ra1), np.radians(dec1), np.radians(ra_mid), \
        np.radians(dec_mid)))
    fov_hr = np.degrees(angularSeparation(np.radians(ra2), np.radians(dec2), np.radians(ra_mid), \
        np.radians(dec_mid)))
    fov_h = fov_hl + fov_hr

    # Compute vertical FOV
    fov_vu = np.degrees(angularSeparation(np.radians(ra3), np.radians(dec3), np.radians(ra_mid), \
        np.radians(dec_mid)))
    fov_vd = np.degrees(angularSeparation(np.radians(ra4), np.radians(dec4), np.radians(ra_mid), \
        np.radians(dec_mid)))
    fov_v = fov_vu + fov_vd

    return fov_h, fov_v



def getFOVSelectionRadius(platepar):
    """ Get a radius around the centre of the FOV which includes the FOV, but excludes stars outside the FOV.
    Arguments:
        platepar: [Platepar instance]

    Return:
        fov_radius: [float] Radius in degrees.
    """

    # Construct points on the middle of every side of the image
    x_data = np.array([0, platepar.X_res, platepar.X_res,              0, platepar.X_res/2.0])
    y_data = np.array([0, platepar.Y_res,              0, platepar.Y_res, platepar.Y_res/2.0])
    time_data = np.array(len(x_data)*[jd2Date(platepar.JD)])
    level_data = np.ones(len(x_data))

    # Compute RA/Dec of the points
    _, ra_data, dec_data, _ = xyToRaDecPP(time_data, x_data, y_data, level_data, platepar, \
        extinction_correction=False)

    ra1, ra2, ra3, ra4, ra_mid = ra_data
    dec1, dec2, dec3, dec4, dec_mid = dec_data

    # Angular separation between the centre of the FOV and corners
    ul_sep = np.degrees(angularSeparation(np.radians(ra1), np.radians(dec1), np.radians(ra_mid), np.radians(dec_mid)))
    lr_sep = np.degrees(angularSeparation(np.radians(ra2), np.radians(dec2), np.radians(ra_mid), np.radians(dec_mid)))
    ur_sep = np.degrees(angularSeparation(np.radians(ra3), np.radians(dec3), np.radians(ra_mid), np.radians(dec_mid)))
    ll_sep = np.degrees(angularSeparation(np.radians(ra4), np.radians(dec4), np.radians(ra_mid), np.radians(dec_mid)))

    # Take the maximum radius to include all corners
    fov_radius = np.max([ul_sep, lr_sep, ur_sep, ll_sep])

    return fov_radius



def rotationWrtHorizon(platepar):
    """ Given the platepar, compute the rotation of the FOV with respect to the horizon.

    Arguments:
        platepar: [Platepar object] Input platepar.
    Return:
        rot_angle: [float] Rotation w.r.t. horizon (degrees).
    """

    # Image coordinates of the center
    img_mid_w = platepar.X_res/2
    img_mid_h = platepar.Y_res/2

    # Image coordinate slightly right of the center (horizontal)
    img_up_w = img_mid_w + 10
    img_up_h = img_mid_h

    # Compute apparent alt/az in the epoch of date from X,Y
    jd_arr, ra_arr, dec_arr, _ = xyToRaDecPP(2*[jd2Date(platepar.JD)], [img_mid_w, img_up_w], \
        [img_mid_h, img_up_h], [1, 1], platepar, extinction_correction=False, precompute_pointing_corr=True)
    refr_scale = refractionScale(platepar.elev)
    azim_mid, alt_mid = cyTrueRaDec2ApparentAltAz(np.radians(ra_arr[0]), np.radians(dec_arr[0]), jd_arr[0], \
        np.radians(platepar.lat), np.radians(platepar.lon), platepar.refraction, refr_scale)
    azim_up, alt_up = cyTrueRaDec2ApparentAltAz(np.radians(ra_arr[1]), np.radians(dec_arr[1]), jd_arr[1], \
        np.radians(platepar.lat), np.radians(platepar.lon), platepar.refraction, refr_scale)

    # Compute the azimuth difference, wrapping across the 0/360 deg boundary. Without this, a FOV centre
    # pointing near due north (azimuth ~ 0/360 deg) puts the two sample points on opposite sides of the
    # wrap, producing a spurious ~360 deg difference that pins the rotation near +/-180 deg and makes it
    # insensitive to the true camera roll.
    d_azim = (azim_up - azim_mid + np.pi)%(2*np.pi) - np.pi

    # Compute the rotation wrt horizon (deg)
    rot_angle = np.degrees(np.arctan2(alt_up - alt_mid, d_azim))

    # Wrap output to <-180, 180] range
    if rot_angle > 180:
        rot_angle -= 360

    return rot_angle



def screenNudgeToAzAltDelta(platepar, screen_dx, screen_dy, key_increment, screen_y_sign=-1, h_px=10):
    """ Map a requested on-screen nudge direction to a change in the apparent reference azimuth and
        altitude, so that pressing a pan key always moves the view in the apparent screen direction
        regardless of the camera roll (rotation w.r.t. horizon) or FOV size.

        The screen direction is sampled at the FOV centre as a 3D tangent on the sky, and the pointing
        is then advanced by rotating its unit vector along the corresponding great circle by exactly
        key_increment degrees. This automatically absorbs the camera roll and lens distortion, keeps
        every step an equal angular size regardless of pointing, and carries the pointing cleanly over
        the zenith (no alt = 90 deg singularity). The raw-space rotationWrtHorizon angle is only used as
        a fallback when the sampling is degenerate.

    Arguments:
        platepar: [Platepar object] Input platepar.
        screen_dx: [float] Requested screen direction X (+1 = right, -1 = left, 0 = none).
        screen_dy: [float] Requested screen direction Y (+1 = up, -1 = down, 0 = none).
        key_increment: [float] Desired angular step size (deg).

    Keyword arguments:
        screen_y_sign: [int] Sign mapping the image +Y axis to the screen vertical. -1 when the image
            view is Y-inverted for display (SkyFit2 calls img_frame.invertY()), i.e. image +Y is screen
            down. Default: -1.
        h_px: [float] Finite-difference pixel step used to sample the local Jacobian. Default: 10.

    Return:
        (delta_az, delta_alt): [tuple of float] Degrees to add to az_centre/alt_centre. Returns
            (0.0, 0.0) when the nudge is degenerate or non-finite (no-op).
    """

    # Numerical safety constants
    NORM_EPS = 1e-12                        # threshold below which a sampled direction is treated as null
    AZ_DELTA_CAP = 45.0                     # max azimuth step (deg) applied in the degenerate fallback


    def _wrap(d):
        # Wrap an angle difference (radians) to the (-pi, pi] range
        return (d + np.pi)%(2*np.pi) - np.pi


    def _vec(x, y):
        # Unit pointing vector (horizontal Cartesian: North, East, Up) of an image pixel
        jd_arr, ra_arr, dec_arr, _ = xyToRaDecPP([jd2Date(platepar.JD)], [x], [y], [1], platepar, \
            extinction_correction=False, precompute_pointing_corr=True)
        az, alt = cyTrueRaDec2ApparentAltAz(np.radians(ra_arr[0]), np.radians(dec_arr[0]), jd_arr[0], \
            np.radians(platepar.lat), np.radians(platepar.lon), platepar.refraction, \
            refractionScale(platepar.elev))
        ca = np.cos(alt)
        return np.array([ca*np.cos(az), ca*np.sin(az), np.sin(alt)])


    # Requested direction in image-pixel space (screen up maps to image -Y when the view is Y-inverted)
    dX = screen_dx
    dY = screen_y_sign*screen_dy

    # Sample at the distortion centre (optical axis) and one h_px step in the requested screen direction,
    # as 3D unit vectors. The reference az_centre/alt_centre track the optical axis (not the image
    # midpoint when force_distortion_centre is False), so the screen tangent must be sampled there too,
    # otherwise on a distorted wide field the nudge direction is taken from the wrong part of the image.
    # Working in 3D (rather than with az/alt gradients) keeps the screen direction well-defined right up
    # to the zenith, where the az/alt parametrisation is singular.
    xc, yc = platepar.getDistortionCentre()
    p_c = _vec(xc, yc)
    p_d = _vec(xc + h_px*dX, yc + h_px*dY)

    # Tangent at the centre toward the requested screen direction (component of p_d perpendicular to p_c)
    t = p_d - np.dot(p_d, p_c)*p_c
    tn = np.linalg.norm(t)

    # Degenerate sampling -> fall back to rotating the legacy raw command by the rotation w.r.t. horizon
    if (tn < NORM_EPS) or (not np.isfinite(tn)):
        theta = np.radians(rotationWrtHorizon(platepar))
        cmd_az = key_increment*screen_dx
        cmd_alt = key_increment*screen_dy
        d_az = np.cos(theta)*cmd_az - np.sin(theta)*cmd_alt
        d_alt = np.sin(theta)*cmd_az + np.cos(theta)*cmd_alt
        if not (np.isfinite(d_az) and np.isfinite(d_alt)):
            return 0.0, 0.0
        return float(np.clip(d_az, -AZ_DELTA_CAP, AZ_DELTA_CAP)), float(d_alt)

    t = t/tn

    # Great-circle normal for the requested screen motion
    k = np.cross(p_c, t)
    kn = np.linalg.norm(k)
    if (kn < NORM_EPS) or (not np.isfinite(kn)):
        return 0.0, 0.0
    k = k/kn

    # Rotate the reference pointing about k by the step angle (Rodrigues). This advances the pointing an
    # exact `key_increment` degrees of arc anywhere on the sky and carries it straight over the zenith --
    # azimuth flips by 180 deg and the elevation turns back down -- without sticking at alt = 90 deg.
    az_c = np.radians(platepar.az_centre)
    alt_c = np.radians(platepar.alt_centre)
    ca, sa = np.cos(alt_c), np.sin(alt_c)
    cz, sz = np.cos(az_c), np.sin(az_c)
    p_ref = np.array([ca*cz, ca*sz, sa])

    theta = np.radians(key_increment)
    ct, st = np.cos(theta), np.sin(theta)
    p2 = p_ref*ct + np.cross(k, p_ref)*st + k*np.dot(k, p_ref)*(1.0 - ct)

    alt2 = np.arcsin(np.clip(p2[2], -1.0, 1.0))
    az2 = np.arctan2(p2[1], p2[0])

    d_alt = np.degrees(alt2 - alt_c)
    d_az = np.degrees(_wrap(az2 - az_c))

    if not (np.isfinite(d_az) and np.isfinite(d_alt)):
        return 0.0, 0.0

    return float(d_az), float(d_alt)



def fovCentreZenithDirection(platepar, h_px=10, centre=None):
    """ Compute the on-screen direction toward the zenith and the apparent elevation at the FOV centre.

        The altitude gradient of the projection is sampled at the FOV centre and expressed in screen
        coordinates (so it already accounts for the camera roll and the lens distortion). This is used
        to draw a zenith pointer at the optical-axis marker in SkyFit2.

    Arguments:
        platepar: [Platepar object] Input platepar.

    Keyword arguments:
        h_px: [float] Finite-difference pixel step. Default: 10.
        centre: [tuple or None] (x, y) image pixel to evaluate at. Defaults to the image centre; pass the
            distortion centre (optical axis) to match the indicator that is pinned there.

    Return:
        (angle_screen_deg, east_screen_deg, azimuth_deg, elevation_deg, valid):
            angle_screen_deg: [float] Direction toward the zenith measured in screen coordinates
                (0 = right, 90 = up), degrees.
            east_screen_deg: [float] Direction of increasing azimuth (East along the horizon) measured in
                the same screen coordinates, degrees.
            azimuth_deg: [float] Apparent azimuth of the FOV centre, degrees (0-360, +E of due N).
            elevation_deg: [float] Apparent elevation (altitude) of the FOV centre, degrees.
            valid: [bool] False when the zenith direction is ill-defined (FOV centre near the zenith,
                where the altitude gradient vanishes).
    """

    NORM_EPS = 1e-9             # below this the altitude gradient is treated as null
    ELEV_VALID_MAX = 89.5       # above this elevation the zenith direction is meaningless

    def _wrap(d):
        return (d + np.pi)%(2*np.pi) - np.pi

    def _azalt(x, y):
        # Return the apparent (azimuth, altitude) in radians of an image pixel
        jd_arr, ra_arr, dec_arr, _ = xyToRaDecPP([jd2Date(platepar.JD)], [x], [y], [1], platepar, \
            extinction_correction=False, precompute_pointing_corr=True)
        az, alt = cyTrueRaDec2ApparentAltAz(np.radians(ra_arr[0]), np.radians(dec_arr[0]), jd_arr[0], \
            np.radians(platepar.lat), np.radians(platepar.lon), platepar.refraction, \
            refractionScale(platepar.elev))
        return az, alt

    if centre is None:
        xc, yc = platepar.X_res/2, platepar.Y_res/2
    else:
        xc, yc = centre

    az0, alt0 = _azalt(xc, yc)
    azx, altx = _azalt(xc + h_px, yc)
    azy, alty = _azalt(xc, yc + h_px)

    azimuth_deg = np.degrees(az0)%360.0
    elevation_deg = np.degrees(alt0)

    # Altitude gradient in image space (per +h_px step). It points toward increasing altitude,
    # i.e. toward the zenith.
    gx = altx - alt0
    gy = alty - alt0

    # Azimuth gradient in image space (wrapped across the 0/360 boundary). Points toward increasing
    # azimuth, i.e. East along the horizon.
    ax = _wrap(azx - az0)
    ay = _wrap(azy - az0)

    # Convert to screen coordinates. The SkyFit2 image view is Y-inverted for display, so image +Y is
    # screen down; the screen-up component is therefore -gy / -ay.
    norm = np.hypot(gx, gy)
    valid = bool((norm > NORM_EPS) and (elevation_deg < ELEV_VALID_MAX) and np.isfinite(norm))

    angle_screen_deg = np.degrees(np.arctan2(-gy, gx))
    east_screen_deg = np.degrees(np.arctan2(-ay, ax))

    return angle_screen_deg, float(east_screen_deg), float(azimuth_deg), float(elevation_deg), valid



def rotationWrtHorizonToPosAngle(platepar, rot_angle):
    """ Given the rotation angle w.r.t horizon, numerically compute the position angle.

    Arguments:
        platepar: [Platepar object] Input platepar.
        rot_angle: [float] The rotation angle w.r.t. horizon (deg).
    Return:
        pos_angle: [float] Position angle (deg).
    """

    platepar = copy.deepcopy(platepar)
    rot_angle = rot_angle%360


    def _rotAngleResidual(params, rot_angle):

        # Set the given position angle to the platepar
        platepar.pos_angle_ref = params[0]

        # Compute the rotation angle with the given guess of the position angle
        rot_angle_computed = rotationWrtHorizon(platepar)%360

        # Compute the deviation between computed and desired angle
        return 180 - abs(abs(rot_angle - rot_angle_computed) - 180)



    # Numerically find the position angle
    res = scipy.optimize.minimize(_rotAngleResidual, [platepar.pos_angle_ref], args=(rot_angle), \
        method='Nelder-Mead')


    return res.x[0]%360




def rotationWrtStandard(platepar):
    """ Given the platepar, compute the rotation from the celestial meridian passing through the centre of
        the FOV.

    Arguments:
        platepar: [Platepar object] Input platepar.
    Return:
        rot_angle: [float] Rotation from the meridian (degrees).
    """

    # Image coordinates of the center
    img_mid_w = platepar.X_res/2
    img_mid_h = platepar.Y_res/2

    # Image coordinate slightly right of the centre
    img_up_w = img_mid_w + 10
    img_up_h = img_mid_h

    # Compute ra/dec
    _, ra, dec, _ = xyToRaDecPP(2*[jd2Date(platepar.JD)], [img_mid_w, img_up_w], [img_mid_h, img_up_h], \
        2*[1], platepar, precompute_pointing_corr=True)
    ra_mid = ra[0]
    dec_mid = dec[0]
    ra_up = ra[1]
    dec_up = dec[1]

    # Compute the RA difference, wrapping across the 0/360 deg boundary so a FOV centre near RA ~ 0 deg
    # does not produce a spurious ~360 deg difference (same failure mode as the azimuth wrap in
    # rotationWrtHorizon).
    d_ra = (np.radians(ra_mid) - np.radians(ra_up) + np.pi)%(2*np.pi) - np.pi

    # Compute the equatorial orientation
    rot_angle = np.degrees(np.arctan2(np.radians(dec_mid) - np.radians(dec_up), d_ra))

    # Wrap output to 0-360 range
    rot_angle = rot_angle%360

    return rot_angle




def rotationWrtStandardToPosAngle(platepar, rot_angle):
    """ Given the rotation angle w.r.t standard, numerically compute the position angle.

    Arguments:
        platepar: [Platepar object] Input platepar.
        rot_angle: [float] The rotation angle w.r.t. standard (deg).
    Return:
        pos_angle: [float] Position angle (deg).
    """

    platepar = copy.deepcopy(platepar)
    rot_angle = rot_angle%360


    def _rotAngleResidual(params, rot_angle):

        # Set the given position angle to the platepar
        platepar.pos_angle_ref = params[0]

        # Compute the rotation angle with the given guess of the position angle
        rot_angle_computed = rotationWrtStandard(platepar)%360

        # Compute the deviation between computed and desired angle
        return 180 - abs(abs(rot_angle - rot_angle_computed) - 180)



    # Numerically find the position angle
    res = scipy.optimize.minimize(_rotAngleResidual, [platepar.pos_angle_ref], args=(rot_angle), \
        method='Nelder-Mead')


    return res.x[0]%360



def calculateMagnitudes(px_sum_arr, radius_arr, photom_offset, vignetting_coeff):
    """ Calculate the magnitude of the data points with given magnitude calibration parameters.

    Arguments:
        px_sum_arr: [ndarray] Sum of pixel intensities of the meteor centroid (arbitrary units).
        radius_arr: [ndarray] A list of radii from image centre (px).
        photom_offset: [float] Magnitude intercept, i.e. the photometric offset.
        vignetting_coeff: [float] Vignetting coefficient (rad/px).
    Return:
        magnitude_data: [ndarray] Apparent magnitude.
    """

    magnitude_data = np.zeros_like(px_sum_arr, dtype=np.float64)

    # Go through all levels of a meteor
    for i, (px_sum, radius) in enumerate(zip(px_sum_arr, radius_arr)):

        # Make sure the pixel sum is a number
        if px_sum is None:
            px_sum = 1

        # Correct vignetting
        px_sum_corr = correctVignetting(px_sum, radius, vignetting_coeff)

        # Save magnitude data to the output array
        magnitude_data[i] = -2.5*np.log10(px_sum_corr) + photom_offset


    return magnitude_data



def xyToRaDecPP(time_data, X_data, Y_data, level_data, platepar, extinction_correction=True, \
    measurement=False, jd_time=False, precompute_pointing_corr=False, aberration=None, horizontal=False):
    """ Converts image XY to RA,Dec, but it takes a platepar instead of individual parameters. 

    Arguments:
        time_data: [2D ndarray] Numpy array containing either: 
            if jd_time is False - time tuples of each data point (year, month, day,hour, minute, second, 
                millisecond).
            if jd_time is True - Julian dates.
        X_data: [ndarray] 1D numpy array containing the image X component.
        Y_data: [ndarray] 1D numpy array containing the image Y component.
        level_data: [ndarray] Levels of the meteor centroid. None skips the photometry, for points whose
            directions only are needed (the magnitudes are then returned as None).
        platepar: [Platepar structure] Astrometry parameters.

    Keyword arguments:
        extinction_correction: [bool] Apply extinction correction. True by default. False is set to prevent 
            infinite recursion in extinctionCorrectionApparentToTrue when set to True.
        measurement: [bool] Indicates if the given image values are image measurements (meteor centroids,
            picks) rather than stars. False by default. Used for correcting celestial coordinates for
            refraction if the refraction was not taken into account during plate fitting, and to decide
            about the annual aberration: stars (False) have it removed so the output is a catalog direction,
            while an object in the atmosphere (True) is not aberrated and the output is its geometric direction
            in the Earth's frame, which is what a trajectory solver uses.
        jd_time: [bool] If True, time_data is expected as a list of Julian dates. False by default.
        precompute_pointing_corr: [bool] Precompute the pointing correction. False by default. This is used
            to speed up the calculation when the input JD is the same for all data points, e.g. during
            plate solving.
        aberration: [bool or None] Remove the annual aberration so the output is a catalog direction. None
            (default) means "not measurement". Set it to False for a direction fixed to the Earth (a
            ground reference, a landmark, an object at a finite distance that moves with the Earth): its
            light is not aberrated, and the measurement flag must not be used for that, since on an
            unrefracted plate measurement=True also triggers the post-hoc refraction correction.
            Never done for a plate fitted without the aberration modelled (platepar.aberration False),
            which has absorbed it.
        horizontal: [bool] Return the azimuth (+east of due north) and the altitude at the dates (deg) in
            place of RA and Dec: the direction the light arrives from in the frame of the Earth, without the
            refraction of a star, the post-hoc measurement correction or the annual aberration taken out.
            False by default.

    Return:
        (JD_data, RA_data, dec_data, magnitude_data): [tuple of ndarrays]
            JD_data: [ndarray] Julian date of each data point.
            RA_data: [ndarray] Right ascension of each point (deg).
            dec_data: [ndarray] Declination of each point (deg).
            magnitude_data: [ndarray] Array of meteor's lightcurve apparent magnitudes, None without
                level_data.
    """


    # Convert time to Julian date
    if jd_time:
        JD_data = np.array(time_data)
    else:
        JD_data = np.array([date2JD(*time_data_entry) for time_data_entry in time_data], dtype=np.float64)

    # Convert x,y to RA/Dec using a fast cython function
    RA_data, dec_data = cyXYToRADec(JD_data, np.array(X_data, dtype=np.float64), \
        np.array(Y_data, dtype=np.float64), float(platepar.lat), float(platepar.lon), float(platepar.X_res), \
        float(platepar.Y_res), float(platepar.Ho), float(platepar.JD), float(platepar.RA_d), 
        float(platepar.dec_d), float(platepar.pos_angle_ref), float(platepar.F_scale), platepar.x_poly_fwd, 
        platepar.y_poly_fwd, unicode(platepar.distortion_type), refraction=platepar.refraction, \
        equal_aspect=platepar.equal_aspect, force_distortion_centre=platepar.force_distortion_centre, \
        asymmetry_corr=platepar.asymmetry_corr, precompute_pointing_corr=precompute_pointing_corr,
        decentering_corr=getattr(platepar, "decentering_corr", False),
        refraction_scale=refractionScale(platepar.elev), \
        aberration=plateAberration(platepar, measurement, aberration), horizontal=horizontal)

    # Correct the coordinates for refraction if it wasn't taken into account during the astrometry calibration
    #   procedure
    if (not horizontal) and (not platepar.refraction) and measurement \
        and platepar.measurement_apparent_to_true_refraction:

        refr_scale = refractionScale(platepar.elev)

        for i, entry in enumerate(zip(JD_data, RA_data, dec_data)):
            jd, ra, dec = entry
            ra, dec = eqRefractionApparentToTrue(np.radians(ra), np.radians(dec), jd, \
                np.radians(platepar.lat), np.radians(platepar.lon), refr_scale)

            RA_data[i] = np.degrees(ra)
            dec_data[i] = np.degrees(dec)
            

    # Without levels only the directions are wanted
    if level_data is None:
        return JD_data, RA_data, dec_data, None

    # Compute radii from image centre
    radius_arr = np.hypot(np.array(X_data) - platepar.X_res/2, np.array(Y_data) - platepar.Y_res/2)

    # Calculate magnitudes
    magnitude_data = calculateMagnitudes(level_data, radius_arr, platepar.mag_lev, platepar.vignetting_coeff)

    # Extinction correction
    if extinction_correction:
        magnitude_data = extinctionCorrectionApparentToTrue(magnitude_data, X_data, Y_data, JD_data[0], \
            platepar)


    return JD_data, RA_data, dec_data, magnitude_data





def raDecToXYPP(RA_data, dec_data, jd, platepar, measurement=False, aberration=None, horizontal=False):
    """ Converts RA, Dec to image coordinates, but the platepar is given instead of individual parameters.
    Arguments:
        RA: [ndarray] Array of right ascensions (degrees).
        dec: [ndarray] Array of declinations (degrees).
        jd: [float or ndarray] Julian date, or the Julian date of every point (an array of the same length as
            RA), which gives the same coordinates as a call per point at its own date.
        platepar: [Platepar structure] Astrometry parameters.

    Keyword arguments:
        measurement: [bool] False (default) for catalog directions of stars, which are displaced by the annual
            aberration before projection. True for directions in the Earth's frame (e.g. a meteor position
            from a trajectory), which are not aberrated.
        aberration: [bool or None] Apply the annual aberration before projecting. None (default) means
            "not measurement". Set it to False for a direction fixed to the Earth (ground reference,
            landmark), see xyToRaDecPP.
            Never done for a plate fitted without the aberration modelled (platepar.aberration False),
            which has absorbed it.
        horizontal: [bool] RA_data and dec_data are the azimuth (+east of due north) and the altitude at jd
            (deg): the direction the light arrives from in the frame of the Earth, which is neither refracted nor
            aberrated. False by default.

    Return:
        (x, y): [tuple of ndarrays] Image X and Y coordinates. With platepar.exact_reverse set, the exact inverse
            of xyToRaDecPP, through the forward distortion; otherwise through the reverse distortion.
    """

    # The exact inverse of the forward mapping, or the separately fitted reverse distortion
    exact_reverse = getattr(platepar, "exact_reverse", False)

    # A date per point
    jd_data = None
    if np.ndim(jd) > 0:
        jd_data = np.ascontiguousarray(jd, dtype=np.float64)
        if len(jd_data) != len(RA_data):
            raise ValueError("raDecToXYPP: {:d} dates for {:d} points".format(len(jd_data), len(RA_data)))
        jd = jd_data[0] if len(jd_data) else 0.0

    # Use the cythonized function instead of the Python function
    X_data, Y_data = cyraDecToXY(RA_data, dec_data, float(jd), float(platepar.lat), float(platepar.lon),
        float(platepar.X_res), float(platepar.Y_res), float(platepar.Ho), float(platepar.JD),  
        float(platepar.RA_d), float(platepar.dec_d), float(platepar.pos_angle_ref), platepar.F_scale, 
        platepar.x_poly_fwd if exact_reverse else platepar.x_poly_rev,
        platepar.y_poly_fwd if exact_reverse else platepar.y_poly_rev, unicode(platepar.distortion_type), 
        refraction=platepar.refraction, equal_aspect=platepar.equal_aspect, 
        force_distortion_centre=platepar.force_distortion_centre, asymmetry_corr=platepar.asymmetry_corr,
        decentering_corr=getattr(platepar, "decentering_corr", False), invert_forward=exact_reverse,
        jd_data=jd_data, refraction_scale=refractionScale(platepar.elev), \
        aberration=plateAberration(platepar, measurement, aberration), horizontal=horizontal)

    return X_data, Y_data



def plateAberration(platepar, measurement, aberration):
    """ Whether the kernels have to model the annual aberration for the given plate and directions (see
        xyToRaDecPP and raDecToXYPP).

    Arguments:
        platepar: [Platepar] Astrometry parameters.
        measurement: [bool] The directions are measurements of an object in the atmosphere, not stars.
        aberration: [bool or None] Choice of the caller, None to decide from measurement.

    Return:
        [bool] True if the aberration is applied (raDecToXYPP) or removed (xyToRaDecPP).
    """

    # A plate fitted without the aberration modelled has absorbed it, so it is never applied to it. Plates
    #   older than the flag (e.g. pickled ones) are such plates
    if not getattr(platepar, 'aberration', False):
        return False

    # Catalog directions of stars are aberrated, measurements of an object in the atmosphere are not,
    #   unless the caller says otherwise
    if aberration is None:
        return not measurement

    return bool(aberration)




# The intensity (ADU) the intensity basis of the brightness-dependent centroid shift is measured in units of (see
#   correctBrightShift)
BRIGHT_SHIFT_INTENSITY_UNIT = 1e5


def correctBrightShift(x_data, y_data, magnitudes, bright_shift, mag_limit=3.0, intensities=None, basis='magnitude',
                       knees=(0.0, 0.0), intensity_limit=2.5e5, position=None, image_size=None):
    """ Remove the brightness-dependent shift of measured centroids: a bright source is measured off its true
        position along each image axis by an amount that grows with its brightness, given by one of two models
        (basis):
        - 'magnitude': A*F + C*F^2 pixels, with F = 10^(-0.4*(mag - 5)) the brightness relative to magnitude 5.
        - 'intensity': A*u + C*v^2 pixels, with u = (I - k_lin)/1e5 and v = (I - k_quad)/1e5 the intensity of the
          measurement (the sum of its pixels above the background in a frame, ADU) above the knee of each term (0
          below it). The shift is made by the charge in the sensor, which the intensity measures directly; the
          magnitude also carries the photometric zero point, which changes with the conditions. The knees let the
          model follow a shift that grows from faint levels (knees at 0) or sets in at a level, and leave the
          measurements below them as they are.
        On some sensors the shift also depends on where the source is in the image (e.g. it is large in some
        columns and small in others). The shift of either model can be scaled by a factor of the position
        (position), a cubic polynomial along each axis: w = 1 + B_x1*xn + B_x2*xn^2 + B_x3*xn^3 + B_y1*yn +
        B_y2*yn^2 + B_y3*yn^3, with xn and yn the image coordinates relative to the centre, from -1 at the left
        (top) edge to +1 at the right (bottom) edge. The factor isn't allowed below 0, so the model never shifts a
        source the other way. Without the position coefficients (or with all of them zero) the factor is 1.

    Arguments:
        x_data: [ndarray] Measured X image coordinates (px).
        y_data: [ndarray] Measured Y image coordinates (px).
        magnitudes: [ndarray] Magnitudes of the measurements (the magnitude basis). A measurement without a finite
            magnitude is not corrected.
        bright_shift: [list] The coefficients [A_x, C_x, A_y, C_y] (px).

    Keyword arguments:
        mag_limit: [float] Magnitude basis: sources brighter than this magnitude get the shift at this magnitude,
            to keep the model inside the range of brightness it was measured on. 3.0 by default.
        intensities: [ndarray] Intensities of the measurements (ADU), for the intensity basis. A measurement without
            a finite positive intensity is not corrected. None by default.
        basis: [str] 'magnitude' (default) or 'intensity', see above.
        knees: [tuple] Intensity basis: the intensities (ADU) above which the linear and the quadratic terms grow
            (k_lin, k_quad). (0, 0) by default.
        intensity_limit: [float] Intensity basis: measurements brighter than this (ADU) get the shift at this
            intensity, to keep the model inside the range it was measured on. 2.5e5 by default.
        position: [list] The coefficients [B_x1, B_x2, B_x3, B_y1, B_y2, B_y3] of the position factor, see above.
            None (or all zero) by default: the shift doesn't depend on the position.
        image_size: [tuple] The width and the height of the image (px), which the position is relative to. Needed
            with the position coefficients. None by default.

    Return:
        (x_corr, y_corr): [tuple of ndarrays] The corrected image coordinates.
    """

    x_data = np.asarray(x_data, dtype=np.float64)
    y_data = np.asarray(y_data, dtype=np.float64)
    a_x, c_x, a_y, c_y = [float(v) for v in bright_shift]

    if basis == 'intensity':

        # The intensity held at the limit, above the knee of each term, in units of 1e5 ADU; no shift without a
        #   positive intensity
        k_lin, k_quad = [float(v) for v in knees]
        inten = np.asarray(intensities, dtype=np.float64)
        valid = np.isfinite(inten) & (inten > 0)
        held = np.minimum(np.where(valid, inten, 0.0), intensity_limit)
        f = np.where(valid, np.maximum(held - k_lin, 0.0), 0.0)/BRIGHT_SHIFT_INTENSITY_UNIT
        g = np.where(valid, np.maximum(held - k_quad, 0.0), 0.0)/BRIGHT_SHIFT_INTENSITY_UNIT

    elif basis == 'magnitude':

        # The brightness relative to magnitude 5, held at the limiting magnitude; no shift without a magnitude
        mags = np.asarray(magnitudes, dtype=np.float64)
        finite = np.isfinite(mags)
        f = np.zeros_like(mags)
        f[finite] = 10**(-0.4*(np.maximum(mags[finite], mag_limit) - 5.0))
        g = f

    else:
        raise ValueError("Unknown basis of the brightness shift: {}".format(basis))

    shift_x = a_x*f + c_x*g**2
    shift_y = a_y*f + c_y*g**2

    # The factor of the position in the image, from the coordinates relative to the centre (-1 to +1 from edge to
    #   edge); it isn't allowed below 0, so a source is never shifted the other way
    if (position is not None) and np.any(np.asarray(position, dtype=np.float64) != 0):

        if image_size is None:
            raise ValueError("The position factor of the brightness shift needs the size of the image")

        b_x1, b_x2, b_x3, b_y1, b_y2, b_y3 = [float(v) for v in position]
        half_w, half_h = float(image_size[0])/2, float(image_size[1])/2
        xn = (x_data - half_w)/half_w
        yn = (y_data - half_h)/half_h
        factor = np.maximum(1.0 + b_x1*xn + b_x2*xn**2 + b_x3*xn**3 + b_y1*yn + b_y2*yn**2 + b_y3*yn**3, 0.0)

        shift_x = shift_x*factor
        shift_y = shift_y*factor

    return x_data - shift_x, y_data - shift_y


def brightShiftOptions(config):
    """ The arguments of applyPlateparToCentroids and applyAstrometryFTPdetectinfo for the brightness-dependent
        centroid shift of a camera, from its config (centroid_bright_shift*).

    Arguments:
        config: [Config] Configuration object.

    Return:
        [dict] bright_shift, bright_shift_mag_limit, bright_shift_basis, bright_shift_knees,
            bright_shift_intensity_limit and bright_shift_position.
    """

    # (a config made before an option existed has its default)
    return dict(bright_shift=getattr(config, 'centroid_bright_shift', None),
                bright_shift_mag_limit=getattr(config, 'centroid_bright_shift_mag_limit', 3.0),
                bright_shift_basis=getattr(config, 'centroid_bright_shift_basis', 'magnitude'),
                bright_shift_knees=getattr(config, 'centroid_bright_shift_knees', [0.0, 0.0]),
                bright_shift_intensity_limit=getattr(config, 'centroid_bright_shift_intensity_limit', 2.5e5),
                bright_shift_position=getattr(config, 'centroid_bright_shift_position', [0.0]*6))


def applyPlateparToCentroids(ff_name, fps, meteor_meas, platepar, add_calstatus=False, exp_mag_corr=0.0,
                             bright_shift=None, bright_shift_mag_limit=3.0, bright_shift_basis='magnitude',
                             bright_shift_knees=(0.0, 0.0), bright_shift_intensity_limit=2.5e5,
                             bright_shift_position=None):
    """ Given the meteor centroids and a platepar file, compute meteor astrometry and photometry (RA/Dec,
        alt/az, mag).
    
    Arguments:
        ff_name: [str] Name of the FF file with the meteor.
        fps: [float] Frames per second of the video.
        meteor_meas: [list] A list of [calib_status, frame_n, x, y, ra, dec, azim, elev, inten, mag].
        platepar: [Platepar instance] Platepar which will be used for astrometry and photometry.

    Keyword arguments:
        add_calstatus: [bool] Add a column with calibration status at the beginning. False by default.
        exp_mag_corr: [float] Magnitude correction to apply to the computed magnitudes (e.g. for exposure
            time correction). 0.0 by default.
        bright_shift: [list] Coefficients [A_x, C_x, A_y, C_y] of the brightness-dependent centroid shift
            (see correctBrightShift), removed before the astrometry. None (or all zero) by default: no
            correction. The returned image coordinates are the measured ones.
        bright_shift_mag_limit: [float] Magnitude brighter than which the shift is held at its value at that
            magnitude. 3.0 by default.
        bright_shift_basis: [str] 'magnitude' (default) or 'intensity' (from the intensity of every centroid),
            see correctBrightShift.
        bright_shift_knees: [tuple] Intensity basis: the knees of the linear and the quadratic terms (ADU). (0, 0)
            by default.
        bright_shift_intensity_limit: [float] Intensity basis: the intensity (ADU) above which the shift is held
            at its value there. 2.5e5 by default.
        bright_shift_position: [list] Coefficients [B_x1, B_x2, B_x3, B_y1, B_y2, B_y3] of the factor of the
            position in the image which scales the shift (see correctBrightShift), relative to the image size of the
            platepar. None (or all zero) by default: the shift doesn't depend on the position.

    Return:
        meteor_picks: [ndarray] A numpy 2D array of: [frames, X_data, Y_data, RA_data, dec_data, az_data,
        alt_data, level_data, magnitudes, background_data, snr_data, saturated_data]. The rows without a
        positive intensity are left out (unless all are zero), so there may be none.
    """


    meteor_meas = np.array(meteor_meas)

    # Add a line which is indicating the calibration status
    if add_calstatus:
        meteor_meas = np.c_[np.ones((meteor_meas.shape[0], 1)), meteor_meas]


    # Remove all entries where levels are equal to or smaller than 0, unless all are zero
    level_data = meteor_meas[:, 8]
    if np.any(level_data):
        meteor_meas = meteor_meas[level_data > 0, :]

    # A magnitude needs a positive intensity, so nothing is left if all of them are negative
    if len(meteor_meas) == 0:
        return np.empty((0, 12))

    # Extract frame number, x, y, intensity, background, SNR, and saturated count
    frames = meteor_meas[:, 1]
    X_data = meteor_meas[:, 2]
    Y_data = meteor_meas[:, 3]
    level_data = meteor_meas[:, 8]
    background_data = meteor_meas[:, 10]
    snr_data = meteor_meas[:, 11]
    saturated_data = meteor_meas[:, 12]

    # Get the beginning time of the FF file
    time_beg = filenameToDatetime(ff_name)

    # Calculate time data of every point
    time_data = []
    for frame_n in frames:

        t = time_beg + datetime.timedelta(seconds=frame_n/fps)
        time_data.append([t.year, t.month, t.day, t.hour, t.minute, t.second, int(t.microsecond/1000)])



    # Convert image coordinates to RA and Dec, and do the photometry
    JD_data, RA_data, dec_data, magnitudes = xyToRaDecPP(np.array(time_data), X_data, Y_data, \
        level_data, platepar, measurement=True)
    

    # Apply exposure time magnitude correction
    magnitudes += exp_mag_corr

    # Remove the brightness-dependent shift of the centroids, which needs the magnitudes or the intensities, and
    #   redo the astrometry with the corrected coordinates (the magnitudes are kept, the shift of a fraction of a
    #   pixel doesn't change them); the output keeps the measured image coordinates, so the correction is made
    #   again from the same numbers whenever the astrometry is redone
    if (bright_shift is not None) and np.any(np.asarray(bright_shift, dtype=np.float64) != 0):

        X_corr, Y_corr = correctBrightShift(X_data, Y_data, magnitudes, bright_shift,
                                            mag_limit=bright_shift_mag_limit, intensities=level_data,
                                            basis=bright_shift_basis, knees=bright_shift_knees,
                                            intensity_limit=bright_shift_intensity_limit,
                                            position=bright_shift_position,
                                            image_size=(platepar.X_res, platepar.Y_res))

        _, RA_data, dec_data, _ = xyToRaDecPP(np.array(time_data), X_corr, Y_corr, level_data, platepar,
                                              measurement=True)

    # Compute azimuth and altitude of centroids
    az_data = np.zeros_like(RA_data)
    alt_data = np.zeros_like(RA_data)

    for i in range(len(az_data)):

        jd = JD_data[i]
        ra_tmp = RA_data[i]
        dec_tmp = dec_data[i]

        # Precession and nutation: J2000 -> true equator and equinox of date, the frame of the sidereal time
        ra_tmp, dec_tmp = trueOfDateFromJ2000(jd, np.radians(ra_tmp), np.radians(dec_tmp))

        # Alt/Az are apparent (in the epoch of date, corresponding to geographical azimuths)
        az_tmp, alt_tmp = raDec2AltAz(np.degrees(ra_tmp), np.degrees(dec_tmp), jd, platepar.lat, platepar.lon)

        az_data[i] = az_tmp
        alt_data[i] = alt_tmp


    # print(ff_name, cam_code, meteor_No, fps)
    # print(X_data, Y_data)
    # print(RA_data, dec_data)
    # print('------------------------------------------')

    # Construct the meteor measurements array
    meteor_picks = np.c_[frames, X_data, Y_data, RA_data, dec_data, az_data, alt_data, level_data, \
        magnitudes, background_data, snr_data, saturated_data]


    return meteor_picks


def applyPlateparToRaDecCentroids(ff_name, fps, meteor_meas, platepar, add_calstatus=False, exp_mag_corr=0.0):
    """ Given the meteor centroids in RA and Dec, compute X,Y image coordiantes and Alt/Az, as well as the
        photometry. 

    Arguments:
        ff_name: [str] Name of the FF file with the meteor.
        fps: [float] Frames per second of the video.
        meteor_meas: [list] A list of [calib_status, frame_n, x, y, ra, dec, azim, elev, inten, mag].
        platepar: [Platepar instance] Platepar which will be used for astrometry and photometry.

    Keyword arguments:
        add_calstatus: [bool] Add a column with calibration status at the beginning. False by default.
        exp_mag_corr: [float] Magnitude correction to apply to the computed magnitudes (e.g. for exposure
            time correction). 0.0 by default.

    Return:
        meteor_picks: [ndarray] A numpy 2D array of: [frames, X_data, Y_data, RA_data, dec_data, az_data,
            alt_data, level_data, magnitudes, background_data, snr_data, saturated_data]. The rows without a
            positive intensity are left out (unless all are zero), so there may be none.

    """


    meteor_meas = np.array(meteor_meas)

    # Add a line which is indicating the calibration status
    if add_calstatus:
        meteor_meas = np.c_[np.ones((meteor_meas.shape[0], 1)), meteor_meas]


    # Remove all entries where levels are equal to or smaller than 0, unless all are zero
    level_data = meteor_meas[:, 8]
    if np.any(level_data):
        meteor_meas = meteor_meas[level_data > 0, :]

    # A magnitude needs a positive intensity, so nothing is left if all of them are negative
    if len(meteor_meas) == 0:
        return np.empty((0, 12))

    # Extract frame number, x, y, intensity, background, SNR, and saturated count
    frames = meteor_meas[:, 1]
    RA_data = meteor_meas[:, 4]
    dec_data = meteor_meas[:, 5]
    level_data = meteor_meas[:, 8]
    background_data = meteor_meas[:, 10]
    snr_data = meteor_meas[:, 11]
    saturated_data = meteor_meas[:, 12]

    # Get the beginning time of the FF file
    time_beg = filenameToDatetime(ff_name)

    # Map RA/Dec to X, Y coordinates
    time_data = []
    X_data = []
    Y_data = []
    for i in range(len(frames)):

        frame_n = frames[i]
        ra = RA_data[i]
        dec = dec_data[i]

        t = time_beg + datetime.timedelta(seconds=frame_n/fps)
        t_list = [t.year, t.month, t.day, t.hour, t.minute, t.second, int(t.microsecond/1000)]
        time_data.append(t_list)

        # Convert RA/Dec to image coordinates. They are measured directions of the meteor (as xyToRaDecPP
        #   gives them with measurement=True), which are not aberrated
        x, y = raDecToXYPP(np.array([ra]), np.array([dec]), date2JD(*t_list), platepar, measurement=True)
        X_data.append(x[0])
        Y_data.append(y[0])

    # Do the photometry
    JD_data, _, _, magnitudes = xyToRaDecPP(np.array(time_data), X_data, Y_data, \
                                            level_data, platepar, measurement=True)
    
    # Apply exposure time magnitude correction
    magnitudes += exp_mag_corr

    # Compute azimuth and altitude of centroids
    az_data = np.zeros_like(RA_data)
    alt_data = np.zeros_like(RA_data)

    for i in range(len(az_data)):

        jd = JD_data[i]
        ra_tmp = RA_data[i]
        dec_tmp = dec_data[i]

        # Precession and nutation: J2000 -> true equator and equinox of date, the frame of the sidereal time
        ra_tmp, dec_tmp = trueOfDateFromJ2000(jd, np.radians(ra_tmp), np.radians(dec_tmp))

        # Alt/Az are apparent (in the epoch of date, corresponding to geographical azimuths)
        az_tmp, alt_tmp = raDec2AltAz(np.degrees(ra_tmp), np.degrees(dec_tmp), jd, platepar.lat, platepar.lon)

        az_data[i] = az_tmp
        alt_data[i] = alt_tmp

    # Construct the meteor measurements array
    meteor_picks = np.c_[frames, X_data, Y_data, RA_data, dec_data, az_data, alt_data, level_data, \
        magnitudes, background_data, snr_data, saturated_data]


    return meteor_picks


def xyHt2Geo(platepar, x, y, h):
    """ Given pixel coordinates on the image and a height of the target above the WGS84 ellipsoid,
        compute geo coordinates of the point. The assumption is that the target is close enough for the
        refraction not to be needed to be applied: the point is placed along the arrival direction of the
        light at the pixel.

    Arguments:
        platepar: [Platepar object]
        x: [float or ndarray] Image X coordinate
        y: [float or ndarray] Image Y coordinate
        h: [float or ndarray] elevation of the target in meters (WGS84)

    Return:
        (lat, lon): [tuple of ndarrays] latitude in degrees (+north), longitude in degrees (+east), one
            element per pixel (also for scalar inputs). NaN where the line of sight never reaches the
            height h.

    """

    # Switch the plate to the refraction-free representation. Clearing the refraction flag on its own is
    #   not enough: that leaves the reference pointing at the true direction of the camera axis while the
    #   camera actually looks along the apparent one, which offsets the whole field by the refraction at
    #   the FOV centre. switchToGroundPicks() re-derives the reference pointing from the apparent alt/az,
    #   so the plate maps a pixel straight onto the arrival direction of the light, which for a target on
    #   the ground is taken as its true direction (its terrestrial refraction is not modelled).
    platepar = copy.deepcopy(platepar)
    platepar.updateRefAltAz()
    platepar.switchToGroundPicks()

    # If any of the input parameters are arrays, get their length
    arr_len = None
    if isinstance(x, np.ndarray) or isinstance(x, list):
        arr_len = len(x)
    elif isinstance(y, np.ndarray) or isinstance(y, list):
        arr_len = len(y)
    elif isinstance(h, np.ndarray) or isinstance(h, list):
        arr_len = len(h)

    # If there are arrays as inputs but one is not an array, convert it to an array
    if arr_len is not None:
        if not isinstance(x, np.ndarray) or isinstance(x, list):
            x = np.array([x]*arr_len)
        if not isinstance(y, np.ndarray) or isinstance(y, list):
            y = np.array([y]*arr_len)
        if not isinstance(h, np.ndarray) or isinstance(h, list):
            h = np.array([h]*arr_len)


    # Convert x and y to arrays if they're not already
    if not isinstance(x, np.ndarray) or isinstance(y, list):
        x = np.array([x])
    if not isinstance(y, np.ndarray) or isinstance(y, list):
        y = np.array([y])
    if not isinstance(h, np.ndarray) or isinstance(h, list):
        h = np.array([h])

    # Convert the pixel coordinates to RA/Dec
    jd_arr, ra_arr, dec_arr, _ = xyToRaDecPP(
        [platepar.JD]*len(x), x, y, [1]*len(x),
        platepar, 
        extinction_correction=False, precompute_pointing_corr=True, jd_time=True,
        measurement=False, # No post-hoc refraction correction: the plate is already refraction-free
        aberration=False   # A direction fixed to the Earth is not aberrated
        )
        
    # Apparent alt/az of every pixel, without refraction (the plate is in the ground representation)
    azim_arr, elev_arr = cyTrueRaDec2ApparentAltAz_vect(np.radians(ra_arr), np.radians(dec_arr), \
        np.asarray(jd_arr, dtype=np.float64), np.radians(platepar.lat), np.radians(platepar.lon), False)

    # Project every line of sight onto the given height, solved on the WGS84 ellipsoid
    lat_arr, lon_arr = AEGeoidH2LatLonAlt(np.degrees(azim_arr), np.degrees(elev_arr), h, \
        platepar.lat, platepar.lon, platepar.height_wgs84)

    return lat_arr, lon_arr



def geoHt2RaDec(platepar, jd, lat, lon, h):
    """ Given geo coordinates of the target and a height of the target above the WGS84 ellipsoid,
        compute equatorial coordinates of the target.

        The direction is built in Earth-fixed geometry rotated by the apparent sidereal time, which is the
        true equator and equinox of date; nutation and precession are then taken out so that the result is
        an ordinary J2000 direction the plate can be given at the same jd.

    Arguments:
        platepar: [Platepar object]
        jd: [float] Julian date.
        lat: [float] latitude in degrees (+north).
        lon: [float] longitude in degrees (+east).
        h: [float] elevation of the target in meters (WGS84).

    Return:
        (ra, dec): [tuple of floats] Right ascension and declination in degrees (J2000)

    """

    # Compute the ECI coordinates of the target and the station, both with heights above the ellipsoid (the
    #   elevation in the platepar is above sea level)
    vector_target = np.array(geo2Cartesian(lat, lon, h, jd))
    vector_station = np.array(geo2Cartesian(platepar.lat, platepar.lon, platepar.height_wgs84, jd))

    # Compute the pointing vector from the station to the target
    pointing_vector = vector_target - vector_station

    # Compute the RA and Dec of the pointing vector (true of date)
    ra, dec = vector2RaDec(pointing_vector)

    # To J2000
    ra, dec = trueOfDateRaDec2J2000(ra, dec, jd)

    return ra, dec


def targetRaDecToPlateRaDec(ra_data, dec_data, jd, platepar, refraction_fraction=0.0, aberration=True):
    """ Convert the true J2000 direction of a target whose light is refracted by only a fraction of a
        star's refraction into the coordinates that have to be given to the plate as a fit reference.

        The plate maps a catalog direction to an image position by first refracting it as if it were a
        star, which is correct for a star and for anything else outside the atmosphere. A target inside or
        below the atmosphere is bent by less than that: a ground reference only by the terrestrial
        refraction along its low path (tens of arcsec over 10 km and more, not modelled here), and a target
        at a finite height only by the fraction returned by refractionTargetFraction(). Handing the plate
        the true direction of such a target therefore places it where a star in that direction would be
        seen, not where the target is seen, and a fit made against it absorbs the difference into the
        pointing and the distortion.

        Let T be the plate's true-to-apparent refraction at the station height. The target is seen at
        T(true_dir, fraction*scale), while the plate maps an input to T(input, scale), so the input that
        makes the plate reproduce the arrival direction of the target is

            input = T^-1(T(true_dir, fraction*scale), scale)

        With fraction = 0 that is just the plate's own refraction removed. The plate also displaces its
        input by the annual aberration before refracting it (the star path: aberrate, refract, project),
        and a target fixed to the Earth is not aberrated, so that displacement is taken out as well:

            input = A^-1(T^-1(T(true_dir, fraction*scale), scale))

        A plate fitted against such references is an ordinary refraction-on plate: measurements of meteors
        and stars made with it come out as true J2000 coordinates through xyToRaDecPP(), and ground picks
        through Platepar.switchToGroundPicks().

    Arguments:
        ra_data: [ndarray] True J2000 right ascensions of the targets (deg).
        dec_data: [ndarray] True J2000 declinations of the targets (deg).
        jd: [float] Julian date.
        platepar: [Platepar object] Astrometry parameters.

    Keyword arguments:
        refraction_fraction: [float] Fraction of a star's refraction that the target's light undergoes,
            from RMS.Astrometry.CyFunctions.refractionTargetFraction(). 0.0 by default, the value used for
            a ground reference, whose terrestrial refraction is not modelled.
        aberration: [bool] The plate will be used through the star path, which aberrates its input, so the
            aberration is taken out of the plate coordinates. True by default. False if the plate is used
            with aberration=False.

    Return:
        (ra_plate, dec_plate): [tuple of ndarrays] Coordinates to hand to the plate (deg, J2000).

    """

    # The directions as arrays
    ra_data = np.atleast_1d(np.array(ra_data, dtype=np.float64))
    dec_data = np.atleast_1d(np.array(dec_data, dtype=np.float64))

    # Station
    lat = np.radians(platepar.lat)
    lon = np.radians(platepar.lon)

    # A plate fitted without the aberration modelled (or older than the flag) does not apply it, so there is
    #   nothing to take out
    aberration = aberration and getattr(platepar, 'aberration', False)

    # A plate fitted without refraction maps the arrival direction directly, so only the aberration has to
    #   be undone
    if not platepar.refraction:
        if not aberration:
            return ra_data, dec_data
        out = np.array([removeAberration(np.radians(r), np.radians(d), jd) \
            for r, d in zip(ra_data, dec_data)])
        return np.degrees(out[:, 0])%360, np.degrees(out[:, 1])

    # The refraction scale of the station height, the same as the plate uses
    refr_scale = refractionScale(platepar.elev)

    # Every target converted on its own
    ra_plate = np.zeros_like(ra_data)
    dec_plate = np.zeros_like(dec_data)

    for i, (ra, dec) in enumerate(zip(ra_data, dec_data)):

        ra, dec = np.radians(ra), np.radians(dec)

        # Refract the true direction by the part of the refraction the target's light actually undergoes,
        #   which gives the direction the target is seen in. A ground reference is seen in its true
        #   direction, so this step does nothing for it.
        if refraction_fraction != 0.0:
            ra, dec = eqRefractionTrueToApparent(ra, dec, jd, lat, lon, \
                refraction_fraction*refr_scale)

        # Remove the refraction the plate will apply, so that the plate maps this back onto the arrival
        #   direction of the target
        ra, dec = eqRefractionApparentToTrue(ra, dec, jd, lat, lon, refr_scale)

        # Remove the aberration the plate will apply
        if aberration:
            ra, dec = removeAberration(ra, dec, jd)

        ra_plate[i] = np.degrees(ra)%360
        dec_plate[i] = np.degrees(dec)

    return ra_plate, dec_plate


def geoHt2XY(platepar, lat, lon, h):
    """ Given geo coordinates of the target and a height of the target above the WGS84 ellipsoid,
        compute pixel coordinates on the image.

    Arguments:
        platepar: [Platepar object]
        lat: [float] latitude in degrees (+north)
        lon: [float] longitude in degrees (+east)
        h: [float] elevation of the target in meters (WGS84)

    Return:
        (x, y): [tuple of floats] Image X and Y coordinates

    """

    # Switch the plate to the refraction-free representation. Clearing the refraction flag on its own is
    #   not enough: that leaves the reference pointing at the true direction of the camera axis while the
    #   camera actually looks along the apparent one, which offsets the whole field by the refraction at
    #   the FOV centre. switchToGroundPicks() re-derives the reference pointing from the apparent alt/az,
    #   so the plate maps a pixel straight onto the arrival direction of the light, which for a target on
    #   the ground is taken as its true direction (its terrestrial refraction is not modelled).
    platepar = copy.deepcopy(platepar)
    platepar.updateRefAltAz()
    platepar.switchToGroundPicks()

    # geoHt2RaDec returns J2000, so any time works; the plate's own reference time is the natural one
    ra, dec = geoHt2RaDec(platepar, platepar.JD, lat, lon, h)

    # If Ra and Dec are not arrays, convert them to arrays
    if not isinstance(ra, np.ndarray):
        ra = np.array([ra])
        dec = np.array([dec])

    # Project the RA/Dec to the image
    # A ground target is fixed to the Earth: its direction is not aberrated
    x, y = raDecToXYPP(ra, dec, platepar.JD, platepar, aberration=False)
    
    return x, y


def fovEdgePolygon(platepar, jd, side_sample=10, trim_px=2, aberration=None):
    """ Compute the polygon describing the edges of the FOV in RA and Dec, with side_sample points on each 
        side. The FOV polygon is trimmed on each end to minimize the effect of the distortion near the edges.

    Arguments:
        platepar: [Platepar object].
        jd: [float] Julian date.

    Keyword arguments:
        side_sample: [int] Number of points on each side of the FOV. 10 by default.
        trim_px: [int] Number of pixels to trim on each side. 2 by default.
        aberration: [bool] Given to xyToRaDecPP: None (the default) gives the edges as catalog directions,
            in the frame of the stars; False gives them as geometric directions in the Earth's frame, the
            frame of targets on the ground or in the atmosphere.

    Return:
        (x_vert, y_vert, ra_vert, dec_vert): [tuple of ndarrays] Image X and Y coordinates and RA/Dec of the
            FOV polygon.

    """

    x = platepar.X_res - trim_px
    y = platepar.Y_res - trim_px

    # Scale the number of points with the shape of the image, so there are side_points on the longest side
    longer_side, shorter_side = (x, y) if x > y else (y, x)
    longer_samples = side_sample
    shorter_samples = int(side_sample*shorter_side/longer_side)

    # Make sure there are at least 3 points on each side
    longer_samples = max(3, longer_samples)
    shorter_samples = max(3, shorter_samples)

    x_samples = longer_samples if x > y else shorter_samples
    y_samples = shorter_samples if x > y else longer_samples

    # Compute the polygon describing the edges of the FOV, with side_sample points on each side
    x_vert = []
    y_vert = []

    # Top side
    x_vert += [i*x/x_samples + trim_px for i in range(x_samples)]
    y_vert += [trim_px]*x_samples

    # Right side
    x_vert += [x]*y_samples
    y_vert += [i*y/y_samples + trim_px for i in range(y_samples)]

    # Bottom side
    x_vert += reversed([i*x/x_samples for i in range(1, x_samples + 1)])
    y_vert += [y]*(x_samples)
    x_vert += [trim_px]
    y_vert += [y]

    # Left side (make sure to close the polygon)
    x_vert += [trim_px]*y_samples
    y_vert += reversed([i*y/y_samples for i in range(y_samples)])

    # Convert the polygon to RA/Dec, in the frame the caller compares it in
    _, ra_vert, dec_vert, _ = xyToRaDecPP(
        [float(jd)]*len(x_vert), x_vert, y_vert, [1]*len(x_vert), platepar, 
        extinction_correction=False, jd_time=True, precompute_pointing_corr=True, aberration=aberration
        )

    return x_vert, y_vert, ra_vert, dec_vert


def geoHt2XYInsideFOV(platepar, lat_arr, lon_arr, h_att, side_sample=10):
    """ Given geo coordinates of the target and a height of the target above the WGS84 ellipsoid,
        compute pixel coordinates on the image. The function will return the pixel coordinates only if
        the coordinates are inside the camera field of view.

    Arguments:
        platepar: [Platepar object]
        lat_arr: [ndarray] Array of latitudes in degrees (+north).
        lon_arr: [ndarray] Array of longitudes in degrees (+east).
        h_att: [ndarray] Array of elevations of the target in meters (WGS84).

    Return:
        (x, y, inside_indices): [tuple of floats] Image X and Y coordinates and the mask

    """

    # Switch the plate to the refraction-free representation. Clearing the refraction flag on its own is
    #   not enough: that leaves the reference pointing at the true direction of the camera axis while the
    #   camera actually looks along the apparent one, which offsets the whole field by the refraction at
    #   the FOV centre. switchToGroundPicks() re-derives the reference pointing from the apparent alt/az,
    #   so the plate maps a pixel straight onto the arrival direction of the light, which for a target on
    #   the ground is taken as its true direction (its terrestrial refraction is not modelled).
    platepar = copy.deepcopy(platepar)
    platepar.updateRefAltAz()
    platepar.switchToGroundPicks()

    # If any of the input parameters is an iterable but the rest are not, convert them them all to arrays
    arr_len = None
    if isinstance(lat_arr, np.ndarray) or isinstance(lat_arr, list):
        arr_len = len(lat_arr)
    elif isinstance(lon_arr, np.ndarray) or isinstance(lon_arr, list):
        arr_len = len(lon_arr)
    elif isinstance(h_att, np.ndarray) or isinstance(h_att, list):
        arr_len = len(h_att)

    # If there are arrays as inputs but one is not an array, convert it to an array
    if arr_len is None:
        arr_len = 1

    # If there are arrays as inputs but one is not an array, convert it to an array
    if arr_len is not None:
        if not isinstance(lat_arr, np.ndarray) or isinstance(lat_arr, list):
            lat_arr = np.array([lat_arr]*arr_len)
        if not isinstance(lon_arr, np.ndarray) or isinstance(lon_arr, list):
            lon_arr = np.array([lon_arr]*arr_len)
        if not isinstance(h_att, np.ndarray) or isinstance(h_att, list):
            h_att = np.array([h_att]*arr_len)


    # Compute the polygon describing the edges of the FOV, with side_sample points on each side, as geometric
    #   directions in the Earth's frame like the targets below (geoHt2RaDec), so the two are compared in one
    #   frame
    _, _, ra_vert, dec_vert = fovEdgePolygon(platepar, platepar.JD, side_sample=side_sample, aberration=False)

    # Compute the ra, dec of the target
    ra_arr = []
    dec_arr = []

    for i in range(len(lat_arr)):
        ra, dec = geoHt2RaDec(platepar, platepar.JD, lat_arr[i], lon_arr[i], h_att[i])
        ra_arr.append(ra)
        dec_arr.append(dec)

    ra_arr = np.array(ra_arr)
    dec_arr = np.array(dec_arr)


    # Define the polygon as [[ra1, dec1], [ra2, dec2], ...]
    fov_polygon = np.c_[ra_vert, dec_vert]

    # Define the points as [[ra1, dec1], [ra2, dec2], ...]
    target_points = np.c_[ra_arr, dec_arr]

    # Compute the mask
    inside_indices = sphericalPolygonCheck(fov_polygon, target_points)

    # Select only the points inside the FOV
    ra_inside, dec_inside = ra_arr[inside_indices], dec_arr[inside_indices]

    # If there are no points inside the FOV, return empty arrays
    if len(ra_inside) == 0:
        return np.array([]), np.array([]), inside_indices
    
    # Convert the points to image coordinates
    x, y = raDecToXYPP(ra_inside, dec_inside, platepar.JD, platepar, aberration=False)

    return x, y, inside_indices



### Image coordinates <-> directions and points around the station ###

# The functions below map the image through the plate (xyToRaDecPP and raDecToXYPP in the horizontal frame) at the
#   reference time of the platepar, so they follow every part of its model, the sky to the image through the exact
#   inverse or the reverse distortion as the platepar says (exact_reverse); the camera is fixed to the ground, so
#   the mapping holds at any time. Directions are in the frame of the Earth (a target in the atmosphere moves with
#   the Earth, so its light is not aberrated). East, north, up coordinates are relative to the station, along its
#   local horizon (geodetic vertical). Heights are above the WGS84 ellipsoid, the station at Platepar.height_wgs84.
#   Elevation limits (min_el_deg) apply to the straight line from the station.
#
# Refraction: the image gives the direction the light arrives from (xyToAltAzPP). The light of a star crosses the
#   whole atmosphere, that of a target inside it only the air below the target, so the straight line to the target
#   is bent from the arrival direction by only a part of the refraction of a star (refractionTargetFraction()):
#   seen from sea level 0.21 of it for a target at 5 km and 0.38 at 10 km, i.e. 2.0 of the 5.4 arcmin of a star at
#   10 deg elevation. The first version of these functions (#986) took the whole refraction of a star out of every
#   line of sight, which puts a target at 11 km seen at 10 deg elevation about 300 m too far, and kilometers too
#   far near the horizon. targetRefractionApparentToTrue() and targetRefractionTrueToApparent() apply the
#   refraction of a target at a known height or range, and the functions that know the height use them. They are
#   valid as refractionTargetFraction() is: within 2% of a ray trace below 30 km at any elevation.


def plateRefractionScale(platepar):
    """ Scale of the refraction of a star, relative to sea level, that the directions of the plate in the
        horizontal frame lack against the direction the light arrives from.

    Arguments:
        platepar: [Platepar structure] Astrometry parameters.

    Return:
        [float] The refraction scale of the station height for a plate fitted to the directions of the stars
            without refraction, 0 for any other plate: with refraction on, the plate maps the arrival direction
            and takes the refraction out separately; with the measurements corrected for refraction afterwards
            (measurement_apparent_to_true_refraction), the plate maps the arrival direction itself.

    """

    # Only a plate fitted without refraction to the directions of the stars as they are gives their direction
    if (not platepar.refraction) and (not getattr(platepar, 'measurement_apparent_to_true_refraction', False)):
        return refractionScale(platepar.elev)

    # Any other plate maps the arrival direction
    return 0.0


def xyToPlateAltAz(X_data, Y_data, platepar):
    """ Direction the light seen at image coordinates arrives from, as azimuth and elevation at the reference time
        of the platepar, in the frame of the Earth.

    Arguments:
        X_data: [ndarray] Image X coordinates.
        Y_data: [ndarray] Image Y coordinates, one per X.
        platepar: [Platepar structure] Astrometry parameters.

    Return:
        (azim, elev): [tuple of ndarrays] Azimuth (+east of due north) and elevation (deg).

    """

    # The points as flat arrays
    X_data = np.atleast_1d(np.asarray(X_data, dtype=np.float64)).ravel()
    Y_data = np.atleast_1d(np.asarray(Y_data, dtype=np.float64)).ravel()

    # No points, nothing to compute
    if len(X_data) == 0:
        return np.array([]), np.array([])

    # Directions through the plate in the horizontal frame of its reference time
    _, azim, elev, _ = xyToRaDecPP(np.full(len(X_data), float(platepar.JD)), X_data, Y_data, None, platepar,
        extinction_correction=False, jd_time=True, precompute_pointing_corr=True, horizontal=True)

    # A plate fitted to the stars without refraction gives their directions: the refraction of a star is put back
    if plateRefractionScale(platepar) > 0:
        elev = np.degrees(cyTargetRefraction(np.radians(elev), np.full(len(elev), np.inf), float(platepar.elev),
            apparent_to_true=False))

    return azim, elev


def plateAltAzToXY(azim, elev, platepar):
    """ Image coordinates at which light arriving from the given directions is seen (the inverse of
        xyToPlateAltAz), through raDecToXYPP: the exact inverse with platepar.exact_reverse, otherwise the reverse
        distortion fitted with the plate, whose fit error then limits the round trips.

    Arguments:
        azim: [ndarray] Azimuth (+east of due north) (deg).
        elev: [ndarray] Elevation (deg), NaN for points that are not projected.
        platepar: [Platepar structure] Astrometry parameters.

    Return:
        (x, y): [tuple of ndarrays] Image X and Y coordinates. NaN for NaN directions and, with the exact inverse,
            for directions beyond the edge of the distortion model.

    """

    # The directions as flat arrays
    azim = np.atleast_1d(np.asarray(azim, dtype=np.float64)).ravel()
    elev = np.atleast_1d(np.asarray(elev, dtype=np.float64)).ravel()

    # Only the directions that are given are projected, the others stay NaN
    x = np.full(len(azim), np.nan)
    y = np.full(len(azim), np.nan)
    valid = np.isfinite(azim) & np.isfinite(elev)
    if not np.any(valid):
        return x, y

    azim, elev = azim[valid], elev[valid]

    # A plate fitted to the stars without refraction takes their directions: the refraction of a star is taken out
    if plateRefractionScale(platepar) > 0:
        elev = np.degrees(cyTargetRefraction(np.radians(elev), np.full(len(elev), np.inf), float(platepar.elev)))

    # Through the plate in the horizontal frame of its reference time
    x[valid], y[valid] = raDecToXYPP(azim, elev, platepar.JD, platepar, horizontal=True)

    return x, y


def targetRefractionArrays(elev_data, platepar, ht_data, range_data, azim_data):
    """ The arguments of targetRefractionApparentToTrue and targetRefractionTrueToApparent as flat arrays.

    Arguments:
        elev_data: [float or ndarray] Elevations (deg).
        platepar: [Platepar structure] Astrometry parameters, for the station.
        ht_data: [float, ndarray or None] Heights above the WGS84 ellipsoid (m).
        range_data: [float, ndarray or None] Ranges from the station (m).
        azim_data: [float, ndarray or None] Azimuths (deg), needed with the ranges.

    Return:
        (elev, dist, azim, shape, scalar): [tuple] Elevations (radians); heights above sea level (m) or ranges
            (m); azimuths (radians) or None with heights; the broadcast shape; whether all inputs were scalars.

    """

    # Exactly one way of giving the distance of the targets, and the direction with a range
    if (ht_data is None) == (range_data is None):
        raise ValueError("Give either the heights or the ranges of the targets.")

    if (range_data is not None) and (azim_data is None):
        raise ValueError("The azimuths are needed with the ranges.")

    # Every target as flat arrays of one shape
    dist_data = ht_data if ht_data is not None else range_data
    arrays = np.broadcast_arrays(*[np.asarray(v, dtype=np.float64) for v in (elev_data, dist_data,
        azim_data if azim_data is not None else 0.0)])
    shape, scalar = arrays[0].shape, (arrays[0].ndim == 0)
    elev, dist, azim = [np.ascontiguousarray(v, dtype=np.float64).ravel() for v in arrays]

    # Heights above the ellipsoid to heights above sea level, with the geoid height of the station
    if ht_data is not None:
        return np.radians(elev), dist - (float(platepar.height_wgs84) - platepar.elev), None, shape, scalar

    return np.radians(elev), dist, np.radians(azim), shape, scalar


def targetRefraction(elev_data, platepar, ht_data, range_data, azim_data, apparent_to_true):
    """ The refraction of targets at a known height or range, see targetRefractionApparentToTrue.

    Arguments:
        elev_data: [float or ndarray] Elevations (deg).
        platepar: [Platepar structure] Astrometry parameters, for the station.
        ht_data: [float, ndarray or None] Heights above the WGS84 ellipsoid (m).
        range_data: [float, ndarray or None] Ranges from the station (m).
        azim_data: [float, ndarray or None] Azimuths (deg), needed with the ranges.
        apparent_to_true: [bool] Take the refraction out (True) or put it in (False).

    Return:
        [float or ndarray] Converted elevations (deg).

    """

    elev, dist, azim, shape, scalar = targetRefractionArrays(elev_data, platepar, ht_data, range_data, azim_data)

    # By height or by range along the line of sight
    if azim is None:
        elev = cyTargetRefraction(elev, dist, float(platepar.elev), apparent_to_true=apparent_to_true)
    else:
        elev = cyTargetRefractionRange(azim, elev, dist, float(platepar.lat), float(platepar.lon),
            float(platepar.height_wgs84), float(platepar.elev), apparent_to_true=apparent_to_true)

    elev = np.degrees(elev)

    return float(elev[0]) if scalar else elev.reshape(shape)


def targetRefractionApparentToTrue(elev_data, platepar, ht_data=None, range_data=None, azim_data=None):
    """ Take the refraction out of the apparent elevation of a target inside the atmosphere (e.g. a contrail or an
        aircraft) at a known height or range, giving the elevation of the straight line from the station to it.
        Its light is bent only by the air between it and the station: refractionTargetFraction() of the
        refraction of a star (Bennett's formula at the refraction scale of the station height, refractionScale()),
        0.38 of it at 10 km seen from sea level, none at the station height, all of it far above the atmosphere.
        Use it on the altitude of a pixel from xyToAltAzPP when the range or height of the target is known.
        Valid as refractionTargetFraction() is: within 2% of a ray trace below 30 km at any elevation, while
        targets at 100 km and higher should not be taken much below 15 to 20 deg elevation.

    Arguments:
        elev_data: [float or ndarray] Apparent elevations, the direction the light arrives from (deg).
        platepar: [Platepar structure] Astrometry parameters, for the station.

    Keyword arguments:
        ht_data: [float or ndarray] Heights of the targets above the WGS84 ellipsoid (m).
        range_data: [float or ndarray] Ranges of the targets from the station (m), instead of the heights. The
            height then follows on the WGS84 ellipsoid from the range along the line of sight, which needs its
            azimuth.
        azim_data: [float or ndarray] Azimuths of the lines of sight (deg, +east of due north), with the ranges.

    Return:
        [float or ndarray] Elevations of the straight lines to the targets (deg).

    """

    return targetRefraction(elev_data, platepar, ht_data, range_data, azim_data, True)


def targetRefractionTrueToApparent(elev_data, platepar, ht_data=None, range_data=None, azim_data=None):
    """ Refract the elevation of the straight line from the station to a target inside the atmosphere at a known
        height or range, giving the direction its light arrives from. The inverse of
        targetRefractionApparentToTrue, valid alike.

    Arguments:
        elev_data: [float or ndarray] Elevations of the straight lines to the targets (deg).
        platepar: [Platepar structure] Astrometry parameters, for the station.

    Keyword arguments:
        ht_data: [float or ndarray] Heights of the targets above the WGS84 ellipsoid (m).
        range_data: [float or ndarray] Ranges of the targets from the station (m), instead of the heights.
        azim_data: [float or ndarray] Azimuths of the lines of sight (deg, +east of due north), with the ranges.

    Return:
        [float or ndarray] Apparent elevations (deg).

    """

    return targetRefraction(elev_data, platepar, ht_data, range_data, azim_data, False)


def enuHtToXY(E_data, N_data, U_data, ht_data, platepar, min_el_deg):
    """ Image coordinates of points given by their east, north, up coordinates relative to the station and their
        heights. The inverse of xyHtToENUPP.

    Arguments:
        E_data: [ndarray] East coordinates (meters).
        N_data: [ndarray] North coordinates (meters).
        U_data: [ndarray] Up coordinates (meters).
        ht_data: [ndarray] Heights of the points above the WGS84 ellipsoid (meters).
        platepar: [Platepar structure] Astrometry parameters.
        min_el_deg: [float] Minimum elevation of the line of sight in degrees, lower points are NaN.

    Return:
        (x, y): [tuple of ndarrays] Image X and Y coordinates.

    """

    # Direction of the straight line from the station to every point
    azim = np.degrees(np.arctan2(E_data, N_data))
    elev = np.degrees(np.arctan2(U_data, np.hypot(E_data, N_data)))

    # Points below the elevation limit are not projected
    with np.errstate(invalid='ignore'):
        elev[elev < min_el_deg] = np.nan

    # The direction the light of every point arrives from
    elev = targetRefractionTrueToApparent(elev, platepar, ht_data=ht_data)

    return plateAltAzToXY(azim, elev, platepar)


def xyToAltAzPP(X_data, Y_data, platepar):
    """ Converts image XY to Alt, Az, but it takes a platepar instead of individual parameters. The direction is
        the one the light seen at the pixel arrives from (the apparent direction, refracted), at the reference time
        of the platepar, in the frame of the Earth (without the annual aberration). For the direction of a target
        at a known height or range seen there, give the altitude (and with a range the azimuth) to
        targetRefractionApparentToTrue; for a star, to pyRefractionApparentToTrue with the refraction scale of the
        station height.

    Arguments:
        X_data: [ndarray] 1D numpy array containing the image X component.
        Y_data: [ndarray] 1D numpy array containing the image Y component.
        platepar: [Platepar structure] Astrometry parameters.

    Return:
        (Alt_data, Az_data): [tuple of ndarrays]
            Alt_data: [ndarray] Apparent altitude of each point (deg).
            Az_data: [ndarray] Azimuth of each point (deg, +east of due north).
    """

    # The direction the light seen at every pixel arrives from
    azim, elev = xyToPlateAltAz(X_data, Y_data, platepar)

    return elev, azim


def xyHtToENUPP(X_data, Y_data, ht_wgs84_m, platepar, min_el_deg=0.0):
    """ Converts image XY to East-North-Up coordinates at a given WGS-84 height. The light seen at every pixel is
        followed back to the height: its arrival direction (xyToAltAzPP) less the refraction of a target at that
        height (targetRefractionApparentToTrue) gives the straight line from the station, which is taken to the
        height on the WGS84 ellipsoid.

    Arguments:
        X_data: [ndarray] 1D numpy array containing the image X component.
        Y_data: [ndarray] 1D numpy array containing the image Y component.
        ht_wgs84_m: [float or ndarray] Target WGS-84 ellipsoid height(s) in meters.
        platepar: [Platepar structure] Astrometry parameters.

    Keyword arguments:
        min_el_deg: [float] Minimum elevation of the line of sight in degrees. Points below this will return
            NaN. Default: 0.0.

    Return:
        (E, N, U, Eu, Nu, Uu, az, el): [tuple of ndarrays]
            E, N, U: [ndarrays] East, North, Up coordinates of intersection point (meters), relative to the
                station. NaN below min_el_deg and where the line of sight never reaches the height.
            Eu, Nu, Uu: [ndarrays] East, North, Up unit vector components of the ray direction.
            az, el: [ndarrays] Azimuth (+east of due north, -pi to pi) and elevation of the ray (radians).
    """

    # Every pixel with its height, as flat arrays
    X_data, Y_data, ht_data = (np.ascontiguousarray(arr).ravel() for arr in np.broadcast_arrays(
        np.atleast_1d(np.asarray(X_data, dtype=np.float64)), np.atleast_1d(np.asarray(Y_data, dtype=np.float64)),
        np.atleast_1d(np.asarray(ht_wgs84_m, dtype=np.float64))))

    # The direction the light arrives from, less the refraction of a target at the height
    azim, elev = xyToPlateAltAz(X_data, Y_data, platepar)
    elev = targetRefractionApparentToTrue(elev, platepar, ht_data=ht_data)

    # Lines of sight below the elevation limit are not followed
    with np.errstate(invalid='ignore'):
        elev[elev < min_el_deg] = np.nan
    azim, elev = np.radians(azim), np.radians(elev)

    # The point where every line of sight reaches the height, solved on the WGS84 ellipsoid (NaN if never)
    E, N, U = cyAltAzHeight2ENU(azim, elev, ht_data, float(platepar.lat), float(platepar.lon),
        float(platepar.height_wgs84))

    # Unit vector, azimuth and elevation of every line of sight that reaches the height
    reached = np.isfinite(E)
    Eu = np.where(reached, np.cos(elev)*np.sin(azim), np.nan)
    Nu = np.where(reached, np.cos(elev)*np.cos(azim), np.nan)
    Uu = np.where(reached, np.sin(elev), np.nan)
    az = np.arctan2(Eu, Nu)
    el = np.where(reached, elev, np.nan)

    return E, N, U, Eu, Nu, Uu, az, el


def geoToENUPP(lat_geo_deg, lon_geo_deg, h_geo_m, platepar):
    """ Convert geodetic coordinates to East-North-Up (ENU) coordinates relative to the station. Unlike geoToXYPP,
        this does not go through the camera projection and works for any point, not just those in the field of
        view.

    Arguments:
        lat_geo_deg: [float or ndarray] Target geodetic latitude(s) in degrees.
        lon_geo_deg: [float or ndarray] Target geodetic longitude(s) in degrees.
        h_geo_m: [float or ndarray] Target WGS-84 ellipsoid height(s) in meters.
        platepar: [Platepar structure] Platepar object containing station coordinates.

    Return:
        (E, N, U): [tuple of floats or ndarrays] East, North, Up coordinates in meters relative to station.
            Floats if all inputs are scalars.
    """

    # Position relative to the station
    E, N, U = latLonAlt2ENU(lat_geo_deg, lon_geo_deg, h_geo_m, platepar.lat, platepar.lon,
        float(platepar.height_wgs84))

    # Scalars in, scalars out
    if np.isscalar(lat_geo_deg) and np.isscalar(lon_geo_deg) and np.isscalar(h_geo_m):
        return float(E), float(N), float(U)

    return np.atleast_1d(E), np.atleast_1d(N), np.atleast_1d(U)


def geoToXYPP(lat_data, lon_data, h_data, platepar, min_el_deg=0.0):
    """ Converts WGS-84 geodetic coordinates to image coordinates: the straight line from the station to the point,
        refracted as the light of a target at its height (targetRefractionTrueToApparent), through the plate. The
        inverse of xyHtToENUPP for points given by geodetic coordinates.

    Arguments:
        lat_data: [ndarray] Array of geodetic latitudes (degrees).
        lon_data: [ndarray] Array of geodetic longitudes (degrees).
        h_data: [ndarray] Array of WGS-84 ellipsoid heights (meters).
        platepar: [Platepar structure] Astrometry parameters.

    Keyword arguments:
        min_el_deg: [float] Minimum elevation angle of the line of sight in degrees. Points below this are
            returned as NaN.

    Return:
        (x, y): [tuple of ndarrays] Image X and Y coordinates. NaN below min_el_deg and, on a platepar with
            exact_reverse, for directions beyond the edge of the distortion model (see plateAltAzToXY).
    """

    # Every point as flat arrays
    lat_data, lon_data, h_data = (np.ascontiguousarray(arr).ravel() for arr in np.broadcast_arrays(
        np.atleast_1d(np.asarray(lat_data, dtype=np.float64)),
        np.atleast_1d(np.asarray(lon_data, dtype=np.float64)),
        np.atleast_1d(np.asarray(h_data, dtype=np.float64))))

    # Position relative to the station
    E_data, N_data, U_data = latLonAlt2ENU(lat_data, lon_data, h_data, platepar.lat, platepar.lon,
        float(platepar.height_wgs84))

    return enuHtToXY(E_data, N_data, U_data, h_data, platepar, min_el_deg)


def enuToXYPP(E_data, N_data, U_data, platepar, min_el_deg=0.0):
    """ Converts East-North-Up coordinates to image XY coordinates: the straight line from the station to the
        point, refracted as the light of a target at its height (targetRefractionTrueToApparent), through the
        plate. The inverse of xyHtToENUPP.

    Arguments:
        E_data: [ndarray] Array of East coordinates in meters.
        N_data: [ndarray] Array of North coordinates in meters.
        U_data: [ndarray] Array of Up coordinates in meters.
        platepar: [Platepar structure] Astrometry parameters.

    Keyword arguments:
        min_el_deg: [float] Minimum elevation of the line of sight in degrees. Points below this will return
            NaN. Default: 0.0.

    Return:
        (x, y): [tuple of ndarrays] Image X and Y coordinates. NaN below min_el_deg and, on a platepar with
            exact_reverse, for directions beyond the edge of the distortion model (see plateAltAzToXY).
    """

    # Every point as flat arrays
    E_data, N_data, U_data = (np.ascontiguousarray(arr).ravel() for arr in np.broadcast_arrays(
        np.atleast_1d(np.asarray(E_data, dtype=np.float64)),
        np.atleast_1d(np.asarray(N_data, dtype=np.float64)),
        np.atleast_1d(np.asarray(U_data, dtype=np.float64))))

    # Height of every point, for its refraction
    _, _, ht_data = enu2LatLonAlt(E_data, N_data, U_data, platepar.lat, platepar.lon,
        float(platepar.height_wgs84))

    return enuHtToXY(E_data, N_data, U_data, ht_data, platepar, min_el_deg)


def enHtToXYPP(E_data, N_data, Ht_data, platepar, min_el_deg=0.0):
    """ Converts East-North coordinates at specified heights to image XY coordinates. The Up coordinate that puts
        every point at its height is solved for on the WGS84 ellipsoid, then the point is projected as by
        enuToXYPP.

    Arguments:
        E_data: [ndarray] Array of East coordinates in meters (from station).
        N_data: [ndarray] Array of North coordinates in meters (from station).
        Ht_data: [float or ndarray] Target WGS-84 ellipsoidal height(s) in meters.
        platepar: [Platepar structure] Astrometry parameters.

    Keyword arguments:
        min_el_deg: [float] Minimum elevation of the line of sight in degrees. Points below this will return
            NaN. Default: 0.0.

    Return:
        (x, y): [tuple of ndarrays] Image X and Y coordinates.
    """

    # Every point as flat arrays
    E_data, N_data, Ht_data = (np.ascontiguousarray(arr).ravel() for arr in np.broadcast_arrays(
        np.atleast_1d(np.asarray(E_data, dtype=np.float64)),
        np.atleast_1d(np.asarray(N_data, dtype=np.float64)),
        np.atleast_1d(np.asarray(Ht_data, dtype=np.float64))))

    # The up coordinate at the height
    U_data = enHeight2Up(E_data, N_data, Ht_data, platepar.lat, platepar.lon, float(platepar.height_wgs84))

    return enuHtToXY(E_data, N_data, U_data, Ht_data, platepar, min_el_deg)


def enHt0ToEnHt1(E0_data, N0_data, Ht0_data, Ht1_data, platepar):
    """ Convert ENHt coordinates at one height to ENHt at a different height, maintaining the same line of sight
        from the station: the point at the new height is seen at the same pixel, the light arriving from the same
        direction, but its refraction is the one of the new height (targetRefractionTrueToApparent and
        targetRefractionApparentToTrue), so the two points are not on one straight line from the station.

    Arguments:
        E0_data: [ndarray or float] ENU east coordinate(s) at height Ht0 (meters).
        N0_data: [ndarray or float] ENU north coordinate(s) at height Ht0 (meters).
        Ht0_data: [ndarray or float] WGS-84 ellipsoidal height(s) of input points (meters).
        Ht1_data: [ndarray or float] WGS-84 ellipsoidal height(s) of output points (meters).
        platepar: [Platepar object] Platepar object with station coordinates.

    Return:
        (E1, N1, U1): [tuple of ndarrays] ENU coordinates at height Ht1 that lie on the same line of sight,
            where U1 is the Up component in the ENU system. NaN where the line of sight never reaches Ht1.
    """

    # Every point as flat arrays
    E0_data, N0_data, Ht0_data, Ht1_data = (np.ascontiguousarray(arr).ravel() for arr in np.broadcast_arrays(
        np.atleast_1d(np.asarray(E0_data, dtype=np.float64)),
        np.atleast_1d(np.asarray(N0_data, dtype=np.float64)),
        np.atleast_1d(np.asarray(Ht0_data, dtype=np.float64)),
        np.atleast_1d(np.asarray(Ht1_data, dtype=np.float64))))

    # The point at the first height, and the straight line to it
    h_station = float(platepar.height_wgs84)
    U0_data = enHeight2Up(E0_data, N0_data, Ht0_data, platepar.lat, platepar.lon, h_station)
    azim = np.arctan2(E0_data, N0_data)
    elev = np.degrees(np.arctan2(U0_data, np.hypot(E0_data, N0_data)))

    # The direction its light arrives from, and the straight line to a target at the second height seen there
    elev = targetRefractionTrueToApparent(elev, platepar, ht_data=Ht0_data)
    elev = np.radians(targetRefractionApparentToTrue(elev, platepar, ht_data=Ht1_data))

    # The point where the line of sight reaches the second height, solved on the WGS84 ellipsoid
    return cyAltAzHeight2ENU(azim, elev, Ht1_data, float(platepar.lat), float(platepar.lon), h_station)



def applyAstrometryFTPdetectinfo(dir_path, ftp_detectinfo_file, platepar_file, 
                                 UT_corr=0, platepar=None, radec_input=False, exp_mag_corr=0.0,
                                 bright_shift=None, bright_shift_mag_limit=3.0, bright_shift_basis='magnitude',
                                 bright_shift_knees=(0.0, 0.0), bright_shift_intensity_limit=2.5e5,
                                 bright_shift_position=None):
    """ Use the given platepar to calculate the celestial coordinates of detected meteors from a FTPdetectinfo
        file and save the updates values.

    Arguments:
        dir_path: [str] Path to the night.
        ftp_detectinfo_file: [str] Name of the FTPdetectinfo file.
        platepar_file: [str] Name of the platepar file.

    Keyword arguments:
        UT_corr: [float] Difference of time from UTC in hours.
        platepar: [Platepar obj] Loaded platepar. None by default. If given, the platepar file won't be read,
            but this platepar structure will be used instead.
        radec_input: [bool] If True, the FTPdetectinfo file is expected to contain RA and Dec coordinates 
            which will be used to compute image coordinates and the photometry. If False, the FTPdetectinfo 
            file is expected to contain X and Y coordinates which will be used as input.
        exp_mag_corr: [float] Magnitude correction to be applied to the computed magnitudes (e.g. for
            exposure time correction between stars on long exposure images and meteors on short segments). 
            0.0 by default.
        bright_shift: [list] Coefficients [A_x, C_x, A_y, C_y] of the brightness-dependent centroid shift
            (config.centroid_bright_shift, see correctBrightShift), used with image coordinates as input. None
            by default: no correction.
        bright_shift_mag_limit: [float] Magnitude brighter than which the shift is held at its value at that
            magnitude. 3.0 by default.
        bright_shift_basis: [str] 'magnitude' (default) or 'intensity', see correctBrightShift.
        bright_shift_knees: [tuple] Intensity basis: the knees of the linear and the quadratic terms (ADU). (0, 0)
            by default.
        bright_shift_intensity_limit: [float] Intensity basis: the intensity (ADU) above which the shift is held
            at its value there. 2.5e5 by default.
        bright_shift_position: [list] Coefficients [B_x1, B_x2, B_x3, B_y1, B_y2, B_y3] of the factor of the
            position in the image which scales the shift, see correctBrightShift. None (or all zero) by default.

    Return:
        None
    """

    # If the FTPdetectinfo file does not exist, skip everything
    if not os.path.isfile(os.path.join(dir_path, ftp_detectinfo_file)):
        print('The given FTPdetectinfo file does not exist:', os.path.join(dir_path, ftp_detectinfo_file))
        print('The astrometry was not computed!')
        return None

    # Save a copy of the uncalibrated FTPdetectinfo
    ftp_detectinfo_copy = "".join(ftp_detectinfo_file.split('.')[:-1]) + "_uncalibrated.txt"

    # Back up the original FTPdetectinfo, only if a backup does not exist already
    if not os.path.isfile(os.path.join(dir_path, ftp_detectinfo_copy)):
        shutil.copy2(os.path.join(dir_path, ftp_detectinfo_file), os.path.join(dir_path, ftp_detectinfo_copy))

    # Load platepar from file if not given
    if platepar is None:

        # Load the platepar
        platepar = RMS.Formats.Platepar.Platepar()
        platepar.read(os.path.join(dir_path, platepar_file), use_flat=None)


    # Load the FTPdetectinfo file
    meteor_data = readFTPdetectinfo(dir_path, ftp_detectinfo_file)

    # List for final meteor data
    meteor_list = []

    # Go through every meteor
    for meteor in meteor_data:

        ff_name, cam_code, meteor_No, n_segments, fps, hnr, mle, binn, px_fm, rho, phi, meteor_meas = meteor

        # Apply the platepar to the given centroids
        if radec_input:

            # If RA/Dec are given, convert them to X,Y, alt/az, and compute the photometry
            meteor_picks = applyPlateparToRaDecCentroids(ff_name, fps, meteor_meas, platepar, 
                                                         exp_mag_corr=exp_mag_corr)

        else:
            # Use X, Y coordinates as input to compute spherical coordinates and photometry
            meteor_picks = applyPlateparToCentroids(ff_name, fps, meteor_meas, platepar, 
                                                    exp_mag_corr=exp_mag_corr, bright_shift=bright_shift,
                                                    bright_shift_mag_limit=bright_shift_mag_limit,
                                                    bright_shift_basis=bright_shift_basis,
                                                    bright_shift_knees=bright_shift_knees,
                                                    bright_shift_intensity_limit=bright_shift_intensity_limit,
                                                    bright_shift_position=bright_shift_position)

        # Leave out a detection without a single positive intensity, it can't be calibrated
        if len(meteor_picks) == 0:
            log.info('No positive intensities in detection {:d} on {:s}, leaving it out'.format(
                int(meteor_No), ff_name))
            continue

        # Add the calculated values to the final list
        meteor_list.append([ff_name, meteor_No, rho, phi, meteor_picks])


    # Calibration string to be written to the FTPdetectinfo file
    calib_str = 'Calibrated with RMS on: ' + str(RmsDateTime.utcnow()) + ' UTC'

    # If no meteors were detected, set dummpy parameters
    if len(meteor_list) == 0:
        cam_code = ''
        fps = 0

    # Save the updated FTPdetectinfo
    writeFTPdetectinfo(meteor_list, dir_path, ftp_detectinfo_file, dir_path, cam_code, fps, 
        calibration=calib_str, celestial_coords_given=True)



if __name__ == "__main__":
    
    import Utils.RMS2UFO

    ### COMMAND LINE ARGUMENTS
    # Init the command line arguments parser
    arg_parser = argparse.ArgumentParser(
        description="Apply the platepar to the given FTPdetectinfo file. X, Y coordinates will be mapped to spherical coordinates, \
            and the magnitudes will be computed. The platepar file has to be in the same directory as the FTPdetectinfo file."
    )

    arg_parser.add_argument('ftpdetectinfo_path', nargs=1, metavar='FTPDETECTINFO_PATH', type=str, \
        help='Path to the FTPdetectinfo file.')
    
    arg_parser.add_argument('--radec', action='store_true', \
        help='If set, the FTPdetectinfo file is expected to contain RA and Dec coordinates instead of X and Y. \
            The platepar will be used to convert the coordinates to image coordinates and compute the photometry. \
            The output FTPdetectinfo file will contain X, Y, RA, Dec, Azimuth, Altitude, and Magnitudes.')

    # Parse the command line arguments
    cml_args = arg_parser.parse_args()

    #########################

    ftpdetectinfo_path = cml_args.ftpdetectinfo_path[0]
    ftpdetectinfo_path = findFTPdetectinfoFile(ftpdetectinfo_path)

    # Extract the directory path
    dir_path, ftp_detectinfo_file = os.path.split(os.path.abspath(ftpdetectinfo_path))

    if not ftp_detectinfo_file.endswith('.txt'):
        print("Please provide a FTPdetectinfo file! It has to end with .txt")
        sys.exit()

    # Find the platepar file
    platepar_file = None
    for file_name in os.listdir(dir_path):
        if 'platepar_' in file_name:
            platepar_file = file_name
            break

    if platepar_file is None:
        print('ERROR! Could not find the platepar file!')
        sys.exit()


    # Apply the astrometry to the given FTPdetectinfo file
    applyAstrometryFTPdetectinfo(dir_path, ftp_detectinfo_file, platepar_file, radec_input=cml_args.radec)


    # Recompute the UFOOrbit file
    Utils.RMS2UFO.FTPdetectinfo2UFOOrbitInput(dir_path, ftp_detectinfo_file, os.path.join(dir_path, \
        platepar_file))

    print('Done!')



    # sys.exit()


    # # TEST CONVERSION FUNCTIONS

    # # Load the platepar
    # platepar = RMS.Formats.Platepar.Platepar()
    # platepar.read("/home/dvida/Desktop/HR000A_20181214_170136_990012_detected/platepar_cmn2010.cal")

    # from RMS.Formats.FFfile import getMiddleTimeFF
    # from RMS.Astrometry.Conversions import date2JD, jd2Date
    # time = getMiddleTimeFF('FF_HR000A_20181215_015724_739_0802560.fits', 25)

    # # Convert time to UT
    # #time = jd2Date(date2JD(*time, UT_corr=platepar.UT_corr))

    # # Star
    # star_x = 435.0
    # star_y = 285.0

    # print('Star X, Y:', star_x, star_y)

    # jd, ra_array, dec_array, mag = xyToRaDecPP(np.array([time, time]), np.array([star_x, 100]), np.array([star_y, 100]), np.array([1, 1]), platepar)

    # print(ra_array, dec_array)
    # ra = ra_array[0]
    # dec = dec_array[0]

    # ra_h = int(ra/15)
    # ra_min = int((ra/15 - ra_h)*60)
    # ra_sec = ((ra/15 - ra_h)*60 - ra_min)*60

    # dec_d = int(dec)
    # dec_min = int((dec - dec_d)*60)
    # dec_sec = ((dec - dec_d)*60 - dec_min)*60

    # print('Computed RA, Dec:')
    # print(ra_h, ra_min, ra_sec)
    # print(dec_d, dec_min, dec_sec)


    # # Convert the coordinates back to image coordinates
    # # ra_star = (6 + (45 + 8/60)/60)*15
    # # dec_star = -(16 + (43 + 21/60)/60)
    # ra_star = ra
    # dec_star = dec
    # x_star, y_star = raDecToXYPP(np.array([ra_star]), np.array([dec_star]), \
    #     np.array([date2JD(*time)]), platepar)

    # print('Star X, Y computed:', x_star, y_star)
