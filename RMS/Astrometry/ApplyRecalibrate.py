""" Recalibrate the platepar for every FF with detections and compute the astrometry with recalibrated
    values. 
"""

from __future__ import absolute_import, division, print_function

import argparse
import copy
import datetime
import json
import os
import shutil
import sys
import traceback
import logging
from collections import OrderedDict

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import RMS.ConfigReader as cr
import scipy.optimize
import Utils.CalibrationReport
import Utils.RMS2UFO
from RMS.Astrometry import CheckFit
from RMS.Astrometry.ApplyAstrometry import (
    CALIB_ERROR_KEYS,
    applyAstrometryFTPdetectinfo,
    applyPlateparToCentroids,
    calibrationErrorMeta,
    extinctionCorrectionTrueToApparent,
    getFOVSelectionRadius,
    photometryFitRobust,
    raDecToXYPP,
    rotationWrtHorizon,
    xyToRaDecPP,
)
from RMS.Astrometry.CyFunctions import subsetCatalog
from RMS.Astrometry.Conversions import date2JD, datetime2JD, jd2Date
from RMS.Astrometry.NNalign import alignPlatepar
from RMS.Formats import CALSTARS, FFfile, FTPdetectinfo, Platepar, StarCatalog
from RMS.Formats.FTPdetectinfo import findFTPdetectinfoFile, validDefaultFTPdetectinfo
from RMS.Math import angularSeparation
from RMS.Logger import LoggingManager, getLogger
from RMS.Misc import RmsDateTime

# Neighbourhood size around individual FFs with detections which will be takes for recalibration
#   A size of e.g. 3 means that an FF before, the FF with the detection, an an FF after will be taken
RECALIBRATE_NEIGHBOURHOOD_SIZE = 3

# Label of the fit record of a recalibration with the search of the offsets of the pointing (the rescue of a failed
#   recalibration with the search of earlier versions)
RECALIBRATE_OFFSETS_FIT_BY = 'recalibrateFF' + Platepar.OFFSETS_FIT_BY_SUFFIX

# Least squares refinement of the pointing: at most this many rounds of matching and fitting, and the largest
#   change of the star positions (px) at which the refinement has converged
LSQ_REFINE_MAX_ROUNDS = 5
LSQ_REFINE_CONVERGED_PX = 0.01

# Least squares refinement of the pointing: the first round fits the stars matched within this many times the fit
#   radius, so that the stars near the edge of the fit radius do not tie the result to the starting pointing
LSQ_REFINE_WIDE_FACTOR = 3.0

# Least squares refinement of the pointing: the number of matched stars which the refined pointing may lose
#   (move out of the match radius) and still be used, as a fraction of the matched stars, and the least number
LSQ_REFINE_MAX_LOST_FRACTION = 0.02
LSQ_REFINE_MIN_LOST = 1

# Get the logger from the main module
log = getLogger("rmslogger", level="INFO")


def loadRecalibratedPlatepar(dir_path, config, file_list=None, type='meteor'):
    """
    Gets recalibrated platepars. If they were already computed, load them, otherwise compute them and save

    Arguments:
        dir_path: [str] Path to the directory which contains the platepar and recalibrated platepars
            from ftpdetectinfo
        config: [config object]

    Keyword arguments:
        type: [str] 'meteor' or 'flux'

    Return:
        recalibrated_platepars: [dict] If platepar doesn't exist returns None

    """
    if type == 'meteor':
        platepar_file_name = config.platepars_recalibrated_name
    else:
        platepar_file_name = config.platepars_flux_recalibrated_name

    if not file_list:
        file_list = os.listdir(dir_path)

    # Find and load recalibrated platepars
    if platepar_file_name in file_list:
        with open(os.path.join(dir_path, platepar_file_name)) as f:

            try:
                # Load the JSON file with recalibrated platepars
                recalibrated_platepars_dict = json.load(f)
            
            except json.decoder.JSONDecodeError:
                return None

            log.info("Recalibrated platepars loaded!")
            # Convert the dictionary of recalibrated platepars to a dictionary of Platepar objects
            recalibrated_platepars = {}
            for ff_name in recalibrated_platepars_dict:
                pp = Platepar.Platepar()
                pp.loadFromDict(recalibrated_platepars_dict[ff_name], use_flat=config.use_flat)

                recalibrated_platepars[ff_name] = pp

        return recalibrated_platepars

    return None


def warnOlderAstrometryModel(platepar, name):
    """ Warn that the detections of an image are computed with a platepar used as it is (its recalibration
        on the image failed or was not done) which was fitted with an older astrometric model than the one of
        the kernels (Platepar.ASTROMETRY_MODEL). Its coefficients don't mean what the kernels take them to
        mean, as on the first night after an upgrade which changed the model, so the detections have to be
        computed again once a platepar fitted with the current model exists.

    Arguments:
        platepar: [Platepar instance] Platepar used for the image.
        name: [str] Name of the image (FF file) or of the file of the detections, for the log.

    Return:
        [bool] True if the platepar is of an older model and the warning was logged.
    """

    # The model of the distortion fit of the platepar, against the one of the kernels
    model = platepar.astrometryModel()
    if model >= Platepar.ASTROMETRY_MODEL:
        return False

    log.warning('{:s}: the platepar used without recalibration was fitted with the astrometric model {:d}, '
                'older than the current {:d}; compute these detections again once a platepar fitted with the '
                'current model exists'.format(name, model, Platepar.ASTROMETRY_MODEL))

    return True


def coverageMatchFraction(n_matched, n_detected, catalog_stars, jd, platepar, n_detected_all=None):
    """ Compute the fraction of the stars which could have been matched that actually were matched.

        Stars can only be matched to catalog stars down to the limiting magnitude, so the number of possible
        matches is the smaller of the number of detected stars and the number of catalog stars which project
        inside the image. Dividing by the number of detections alone would reject every fit of a camera which
        detects stars fainter than the catalog limit. When only a random sample of the detected stars is used
        for the fit, on average only the same share of the catalog stars has its detection in the sample. The
        number of possible matches is then an expected number, so the fraction can be slightly above 1.

    Arguments:
        n_matched: [int] Number of matched stars.
        n_detected: [int] Number of detected stars used for matching.
        catalog_stars: [ndarray] Catalog stars (ra, dec, mag, ...), already limited to the limiting magnitude
            used for matching.
        jd: [float] Julian date of the image.
        platepar: [Platepar instance] Platepar used to project the catalog stars.

    Keyword arguments:
        n_detected_all: [int] Number of detected stars on the image, if only a sample of n_detected of them
            was used for matching. None by default, which means that all detected stars were used.

    Return:
        (match_fraction, n_possible): [tuple]
            - match_fraction: [float] Fraction of the possible matches which were matched.
            - n_possible: [float] Number of possible matches (the denominator of the fraction).
    """

    # Count the catalog stars which project inside the image at the time of the image
    n_catalog_in_image = 0
    if len(catalog_stars):
        cat_x, cat_y = raDecToXYPP(catalog_stars[:, 0], catalog_stars[:, 1], jd, platepar)
        n_catalog_in_image = int(np.count_nonzero((cat_x >= 0) & (cat_x < platepar.X_res)
                                                  & (cat_y >= 0) & (cat_y < platepar.Y_res)))

    # The share of the detected stars which were used for matching
    sample_share = 1.0
    if (n_detected_all is not None) and (n_detected_all > 0):
        sample_share = min(1.0, n_detected/float(n_detected_all))

    # The number of possible matches is limited both by the detections and by the catalog stars whose
    #   detections were used
    n_possible = min(float(n_detected), sample_share*n_catalog_in_image)

    # Nothing could have been matched
    if n_possible <= 0:
        return 0.0, n_possible

    return n_matched/n_possible, n_possible


def refinePointingLSQ(config, platepar, jd, star_dict_ff, catalog_stars, fit_radius, check_radius, n_check,
                      lim_mag=None, polish=False):
    """ Refine the pointing (reference RA, Dec, position angle and scale) of a recalibrated platepar by least
        squares on the matched stars.

        The search in recalibrateFF minimizes a cost which changes in steps as stars enter and leave the match
        radius, so it stops within its tolerance (about dist_check_threshold) and keeps a part of a pixel of the
        error of the platepar it started from. With the pairs of image and catalog stars fixed, the positions
        change smoothly with the pointing and least squares finds the exact optimum. The stars are matched again
        with the refined pointing and the fit is repeated until the pointing no longer changes, so the choice of
        the stars doesn't tie the result to the starting pointing.

        The calibration check (CheckFit.autoCheckFit) uses it on the stars of several images, with jd None.

    Arguments:
        config: [Config instance]
        platepar: [Platepar instance] Recalibrated platepar.
        jd: [float] Julian date of the stars, or None for the stars of all images in star_dict_ff.
        star_dict_ff: [dict] A dictionary where the keys are the Julian dates of the images and the values the
            lists of star coordinates (one entry for the recalibration of an image).
        catalog_stars: [ndarray] Catalog stars (ra, dec, mag).
        fit_radius: [float] Radius (px) within which the stars are matched for the fit.
        check_radius: [float] Radius (px) of the matched stars which are used after the recalibration (the
            coverage check and the photometry).
        n_check: [int] Number of stars matched within check_radius with the given platepar.

    Keyword arguments:
        lim_mag: [float] Override the limiting magnitude from config. None by default.
        polish: [bool] Fit the first round on the stars within LSQ_REFINE_WIDE_FACTOR times the fit radius, and let
            the stars at the edge of a fit radius smaller than the check radius come and go (see below), as the
            searches of the offsets of the pointing do. False by default, which refines as earlier versions did.

    Return:
        (platepar, matched_stars): [tuple] The refined platepar and its matched stars within check_radius, or
            (None, None) if the refinement isn't used: too few stars, more matched stars lost than allowed
            (LSQ_REFINE_MAX_LOST_FRACTION of them, at least LSQ_REFINE_MIN_LOST), or a higher loss (the robust
            one of the fit) on the stars matched with the given platepar.
    """

    # The stars matched with the given platepar, the pairs which the refinement must fit better. Too few stars
    #   can't constrain the four parameters
    def _matchedPairs(matched):
        """ The matched image and catalog stars of the image (or of all images, jd None), with the Julian date of
            every pair, or None if the image has no matched stars. """

        if jd is not None:
            if jd not in matched:
                return None
            img, cat, _ = matched[jd]
            return img, cat, np.full(len(img), jd)

        if not matched:
            return None
        jds = sorted(matched)
        return (np.concatenate([matched[j][0] for j in jds]), np.concatenate([matched[j][1] for j in jds]),
                np.concatenate([np.full(len(matched[j][0]), j) for j in jds]))

    n_start, _, _, matched = CheckFit.matchStarsResiduals(config, platepar, catalog_stars, star_dict_ff,
                                                          fit_radius, ret_nmatch=True, lim_mag=lim_mag)
    pairs = _matchedPairs(matched)
    if (n_start < config.min_matched_stars) or (pairs is None):
        log.debug('Least squares refinement of the pointing not used: {:d} stars within {:.2f} px'.format(
            n_start, fit_radius))
        return None, None

    img_start, cat_start, jd_start = pairs


    def _positions(pp, cat_stars, pair_jds):
        """ Image positions (x, y) of catalog stars with the platepar, each at the time of its image. """

        x, y = np.zeros(len(cat_stars)), np.zeros(len(cat_stars))
        for pair_jd in np.unique(pair_jds):
            sel = pair_jds == pair_jd
            x[sel], y[sel] = raDecToXYPP(cat_stars[sel, 0], cat_stars[sel, 1], pair_jd, pp)

        return x, y


    # Scale of the robust loss (px): distances well below it count as squares, larger ones about linearly
    f_scale = fit_radius/2.0


    def _robustCost(pp, img_stars, cat_stars, pair_jds):
        """ The loss which the fit minimizes (soft L1 of the distances of the image stars from their catalog
            stars), to compare two pointings on the same pairs. """

        x_cat, y_cat = _positions(pp, cat_stars, pair_jds)
        z = ((img_stars[:, 1] - x_cat)**2 + (img_stars[:, 0] - y_cat)**2)/f_scale**2

        return np.sum(2*(np.sqrt(1 + z) - 1))


    # The fitted parameters, on a copy of the platepar (the given one is kept if the refinement isn't used)
    refined = copy.deepcopy(platepar)

    # Fit the pointing on the matched pairs, match the stars again with it and repeat until it converges. The
    #   first round fits the stars within a wider radius (the robust loss keeps the wrong pairs among them from
    #   pulling much), so that the rounds within the fit radius start near the optimum whichever pointing within
    #   the radius the search stopped at
    img_stars, cat_stars, pair_jds = img_start, cat_start, jd_start
    if polish:
        n_wide, _, _, matched_wide = CheckFit.matchStarsResiduals(config, platepar, catalog_stars, star_dict_ff,
                                                                  LSQ_REFINE_WIDE_FACTOR*fit_radius,
                                                                  ret_nmatch=True, lim_mag=lim_mag)
        pairs_wide = _matchedPairs(matched_wide)
        if (pairs_wide is not None) and (n_wide >= n_start):
            img_stars, cat_stars, pair_jds = pairs_wide
    for _ in range(LSQ_REFINE_MAX_ROUNDS):

        # The pointing and the scale are fitted as offsets (px) from those at the start of the round (see
        #   Platepar.PointingOffsets), which move the stars by about one pixel each (the rotation and the scale
        #   at a quarter of the image diagonal) wherever the camera points, so the fit is equally well
        #   conditioned in all of them
        pointing = Platepar.PointingOffsets(refined)

        # Where the pointing at the start of the round puts the stars
        x_before, y_before = _positions(refined, cat_stars, pair_jds)

        def _residuals(q):
            """ Distances of the image stars from their catalog stars (px) with the offsets q. """

            pointing.apply(refined, q)
            x_cat, y_cat = _positions(refined, cat_stars, pair_jds)

            return np.concatenate([img_stars[:, 1] - x_cat, img_stars[:, 0] - y_cat])

        # The fit has a robust loss, so a wrong pair pulls the pointing less than its share of the stars
        #   (the derivatives step the offsets by a fixed fraction of a pixel, see Platepar.offsetsJacobian)
        fit = scipy.optimize.least_squares(_residuals, np.zeros(4), loss='soft_l1', f_scale=f_scale,
                                           jac=Platepar.offsetsJacobian(_residuals))
        pointing.apply(refined, fit.x)

        # Converged when the stars no longer move
        x_after, y_after = _positions(refined, cat_stars, pair_jds)
        if np.max(np.hypot(x_after - x_before, y_after - y_before)) < LSQ_REFINE_CONVERGED_PX:
            break

        # Match the stars again with the refined pointing
        n_round, _, _, matched = CheckFit.matchStarsResiduals(config, refined, catalog_stars, star_dict_ff,
                                                              fit_radius, ret_nmatch=True, lim_mag=lim_mag)
        pairs = _matchedPairs(matched)
        if (n_round < config.min_matched_stars) or (pairs is None):
            log.debug('Least squares refinement of the pointing not used: {:d} stars within {:.2f} px after a '
                      'round'.format(n_round, fit_radius))
            return None, None
        img_stars, cat_stars, pair_jds = pairs

    # The number of the matched stars which the refined pointing may lose. A star near the edge of the match
    #   radius can move out of it when the pointing gets better, as the radius is about as large as the
    #   error which the refinement removes, so losing one or a few stars is no sign of a worse fit. Losing
    #   more than a small fraction of them is taken as a sign of a wrong fit
    max_lost_fit = max(LSQ_REFINE_MIN_LOST, LSQ_REFINE_MAX_LOST_FRACTION*n_start)
    max_lost_check = max(LSQ_REFINE_MIN_LOST, LSQ_REFINE_MAX_LOST_FRACTION*n_check)

    # The refinement is used only if it loses at most the allowed number of the matched stars, both for the
    #   fit and for the checks after the recalibration, and has a lower loss on the stars matched with the
    #   given platepar
    n_fit, _, _, _ = CheckFit.matchStarsResiduals(config, refined, catalog_stars, star_dict_ff, fit_radius,
                                                  ret_nmatch=True, lim_mag=lim_mag)
    n_refined, _, _, matched_check = CheckFit.matchStarsResiduals(config, refined, catalog_stars, star_dict_ff,
                                                                  check_radius, ret_nmatch=True, lim_mag=lim_mag)
    cost_start = _robustCost(platepar, img_start, cat_start, jd_start)
    cost_refined = _robustCost(refined, img_start, cat_start, jd_start)

    # With a fit radius smaller than the check radius (the recalibration fits within half a pixel), the stars at
    #   the edge of the fit radius come and go with their noise wherever the search stopped: losing more of them
    #   is no sign of a wrong fit if the refined pointing keeps every star within the check radius
    lost_fit_ok = ((n_start - n_fit) <= max_lost_fit) \
        or (polish and (check_radius > fit_radius) and (n_refined >= n_check))

    if (not lost_fit_ok) or ((n_check - n_refined) > max_lost_check) \
            or (_matchedPairs(matched_check) is None) or (cost_refined > cost_start):

        log.info('Least squares refinement of the pointing not used: stars within {:.2f} px {:d} (before {:d}), '
                 'within {:.2f} px {:d} (before {:d}), loss on the first pairs {:.3f} (before {:.3f})'.format(
                     fit_radius, n_fit, n_start, check_radius, n_refined, n_check, cost_refined, cost_start))

        return None, None

    # The change of the pointing, for the log
    log.info('Pointing refined by least squares on {:d} stars: RA {:+.4f}, Dec {:+.4f}, rotation {:+.4f} deg, '
             'scale {:+.6f} px/deg'.format(len(img_stars), refined.RA_d - platepar.RA_d,
                                           refined.dec_d - platepar.dec_d,
                                           refined.pos_angle_ref - platepar.pos_angle_ref,
                                           refined.F_scale - platepar.F_scale))

    # Record the pointing fit
    refined.recordFit(pointing=True, fit_by='refinePointingLSQ')

    return refined, matched_check


def recalibrateFF(
    config,
    working_platepar,
    jd,
    star_dict_ff,
    catalog_stars,
    max_match_radius=None,
    force_platepar_save=False,
    lim_mag=None,
    ignore_distance_threshold=False,
    ignore_max_stars=False,
    min_match_fraction=None,
    reference_platepar=None,
    rescue=True,
):
    """Given the platepar and a list of stars on one image, try to recalibrate the platepar to achieve
        the best match by brute force star matching.
    Arguments:
        config: [Config instance]
        working_platepar: [Platepar instance] Platepar to recalibrate.
        jd: [float] Julian date of the star positions.
        star_dict_ff: [dict] A dictionary with only one entry, where the key is 'jd' and the value is the
            list of star coordinates.
        catalog_stars: [ndarray] A numpy array of catalog stars which should be on the image.
    Keyword arguments:
        max_match_radius: [float] Maximum radius used for star matching. None by default, which uses all 
            hardcoded values.
        force_platepar_save: [bool] Skip the goodness of fit check and save the platepar. Note that
            the star coverage gate (min_match_fraction) still applies, so a fit that matched only a
            small fraction of the possible star matches is rejected even when this is True.
        ignore_distance_threshold: [bool] Don't consider the recalib as failed if the median distance
            is larger than the threshold.
        ignore_max_stars: [bool] Ignore the maximum number of image stars for recalibration.
        min_match_fraction: [float] Minimum fraction of the possible star matches (see
            coverageMatchFraction) that the fit must match to be accepted. None by default, which uses
            config.recalibration_min_match_fraction. Set to 0 to disable the coverage gate (e.g. for
            interactive use).
        reference_platepar: [Platepar instance] The platepar used for the image if the recalibration fails, which
            a recalibration with the search of the offsets has to match at least as well (see closeStarsFewer).
            None by default, which uses working_platepar.
        rescue: [bool] Run the search of the offsets if the search of earlier versions fails (rescueRecalibration).
            True by default.

    The pointing and the scale are first searched as earlier versions did (CheckFit.SearchRaDec), so a
    recalibration which succeeded before gives the same platepar at the same cost. If it fails, the recalibration
    is run again with the search of the offsets of the pointing (CheckFit.SearchOffsets), from the coarse alignment
    of the stars, which reaches pointings further off and near the poles, and its result is used.

    Return:
        result: [?] A Platepar instance if refinement is successful, None if it failed.
        min_match_radius: [float] Minimum radius that successfully matched the stars (pixels).
    """

    args = (config, working_platepar, jd, star_dict_ff, catalog_stars)
    kwargs = dict(max_match_radius=max_match_radius, force_platepar_save=force_platepar_save, lim_mag=lim_mag,
                  ignore_distance_threshold=ignore_distance_threshold, ignore_max_stars=ignore_max_stars,
                  min_match_fraction=min_match_fraction)

    # The search of earlier versions first, so a recalibration which succeeded before is the same, and only if it
    #   fails the search of the offsets, which reaches pointings further off and near the poles
    result, min_match_radius, failure = _recalibrateEarlier(*args, **kwargs)
    if (result is not None) or (not rescue):
        return result, min_match_radius

    result_offsets, min_match_radius_offsets = rescueRecalibration(*args, failure=failure,
                                                                   reference_platepar=reference_platepar, **kwargs)
    if result_offsets is not None:
        return result_offsets, min_match_radius_offsets

    return result, min_match_radius


def _recalibrateEarlier(config, working_platepar, jd, star_dict_ff, catalog_stars, **kwargs):
    """ The recalibration of recalibrateFF with the search of earlier versions (CheckFit.SearchRaDec), its result
        reflected back onto the sphere if the search stepped the declination past a pole.

    Return:
        (result, min_match_radius, failure): See _recalibrateSearch.
    """

    result, min_match_radius, failure = _recalibrateSearch(config, working_platepar, jd, star_dict_ff,
                                                           catalog_stars, search_class=CheckFit.SearchRaDec,
                                                           **kwargs)
    if result is not None:
        CheckFit.SearchRaDec.normalize(result)

    return result, min_match_radius, failure


def rescueRecalibration(config, working_platepar, jd, star_dict_ff, catalog_stars, failure='other',
                        reference_platepar=None, **kwargs):
    """ The rescue of a recalibration which failed with the search of earlier versions: the search of the offsets
        of the pointing (CheckFit.SearchOffsets) from the same platepar. Its result is recorded as
        RECALIBRATE_OFFSETS_FIT_BY.

    Arguments:
        config, working_platepar, jd, star_dict_ff, catalog_stars: See recalibrateFF.

    Keyword arguments:
        failure: [str] Why the search of earlier versions failed (see _recalibrateSearch). 'other' by default.
        reference_platepar: [Platepar instance] See recalibrateFF.
        kwargs: The other keyword arguments of recalibrateFF.

    Return:
        (result, min_match_radius): The rescued platepar and its match radius, or (None, None).
    """

    # If the search of earlier versions ended near the stars but not within the distance threshold, the search of
    #   the offsets runs from the same platepar (it ends elsewhere within its tolerance, and its least squares
    #   refinement is polished). If it matched the stars but too few of the possible ones (the coverage check),
    #   it does not run: the search of the offsets ends on the same stars. Otherwise (no stars matched, too few)
    #   it runs only from a better pointing of the coarse alignment. On 15 real nights, from the same platepar it
    #   rescued 5 of about 2700 failures of these two kinds, and it took more time than the failed searches of
    #   earlier versions
    if failure == 'coverage':
        return None, None

    log.info('Recalibration with the search of RA, Dec and rotation failed, running the search of the offsets '
             'of the pointing...')
    result, min_match_radius, _ = _recalibrateSearch(config, working_platepar, jd, star_dict_ff, catalog_stars,
                                                     search_class=CheckFit.SearchOffsets,
                                                     require_alignment=(failure != 'distance'), **kwargs)

    # The recalibration with the offsets is used only if it matches at least as many stars within half a pixel
    #   (scaled to the resolution) as the reference platepar, which is used for the FF when the recalibration
    #   fails: a recalibration which the checks accepted with fewer such stars was worse on real FFs than the
    #   platepar before
    if (result is None) or closeStarsFewer(config, result, reference_platepar or working_platepar, catalog_stars,
                                           star_dict_ff, lim_mag=kwargs.get('lim_mag')):
        return None, None

    return result, min_match_radius


def closeStarsFewer(config, platepar, reference_platepar, catalog_stars, star_dict_ff, lim_mag=None):
    """ Whether a platepar matches fewer image stars within half a pixel (scaled to the resolution) than a
        reference platepar, the test of a rescue by the fits of the offsets of the pointing.

    Arguments:
        config: [Config instance]
        platepar: [Platepar instance] The rescued platepar.
        reference_platepar: [Platepar instance] The platepar used for the FF if the rescue is not.
        catalog_stars: [ndarray] Catalog stars (ra, dec, mag).
        star_dict_ff: [dict] Julian date of the image and its stars.

    Keyword arguments:
        lim_mag: [float] Override the limiting magnitude from config. None by default.

    Return:
        [bool] True if the platepar matches fewer such stars.
    """

    radius = 0.5*max(1.0, np.hypot(config.width, config.height)/np.hypot(1280, 720))
    n_platepar, _, _, _ = CheckFit.matchStarsResiduals(config, platepar, catalog_stars, star_dict_ff, radius,
                                                       ret_nmatch=True, lim_mag=lim_mag)
    n_reference, _, _, _ = CheckFit.matchStarsResiduals(config, reference_platepar, catalog_stars, star_dict_ff,
                                                        radius, ret_nmatch=True, lim_mag=lim_mag)
    if n_platepar < n_reference:
        log.info('The rescue by the offsets matches {:d} stars within {:.2f} px, the reference platepar {:d}: it '
                 'is not used'.format(n_platepar, radius, n_reference))
        return True

    return False


def _recalibrateSearch(
    config,
    working_platepar,
    jd,
    star_dict_ff,
    catalog_stars,
    max_match_radius=None,
    force_platepar_save=False,
    lim_mag=None,
    ignore_distance_threshold=False,
    ignore_max_stars=False,
    min_match_fraction=None,
    search_class=None,
    require_alignment=False,
):
    """ The recalibration of recalibrateFF with the given search (see recalibrateFF for the other arguments).

    Keyword arguments:
        search_class: [class] CheckFit.SearchOffsets or CheckFit.SearchRaDec.
        require_alignment: [bool] With CheckFit.SearchOffsets, run the search only from a better pointing of the
            coarse alignment (not with the quick fit, nor if the alignment finds none). False by default.

    Return:
        (result, min_match_radius, failure): The result and the radius as recalibrateFF returns them, and why the
            recalibration failed: 'distance' if the matched stars were not within the distance threshold (in the
            search or in the final goodness check), 'coverage' if too few of the possible stars matched, 'other'
            otherwise (no stars matched, too few), None if it succeeded.
    """

    working_platepar = copy.deepcopy(working_platepar)

    # The recalibration models the aberration. A plate that had absorbed it instead has to be refitted
    #   at least once before it can be accepted, however well it matches the stars already
    aberration_refit = not working_platepar.aberration
    working_platepar.aberration = True

    # Resolve the coverage gate threshold from the config unless explicitly given
    if min_match_fraction is None:
        min_match_fraction = config.recalibration_min_match_fraction

    # The number of detected stars on the image, before any sampling, for the coverage gate
    n_detected_all = len(star_dict_ff[jd])

    # If there more stars than a set limit, sample them randomly using the same seed for reproducibility
    if not ignore_max_stars and len(star_dict_ff[jd]) > config.recalibration_max_stars:

        # Make a copy so that the original star dictionary is not modified
        star_dict_ff = copy.deepcopy(star_dict_ff)

        # Python 3+
        if hasattr(np.random, 'default_rng'):

            # Use the newer Generator-based RNG
            rng = np.random.default_rng(seed=0)

            # Sample the stars and store them in a copy of the star dictionary
            star_dict_ff = {jd: rng.choice(star_dict_ff[jd], config.recalibration_max_stars, replace=False)}
        
        # Python 2
        else:

            # Use the older RandomState-based RNG
            rng = np.random.RandomState(seed=0)

            # RandomState.choice requires indices for complex data types
            indices = rng.choice(
                len(star_dict_ff[jd]),
                config.recalibration_max_stars,
                replace=False
            )

            # Use the indices to select the stars
            star_dict_ff[jd] = [star_dict_ff[jd][i] for i in indices]


    # A list of matching radiuses to try
    min_radius = 0.5
    max_radius = 10
    radius_list = [max_radius, 5, 3, 1.5, min_radius]

    # Scale these values to the image resolution, taking 720p as the base resolution
    scaling_factor = np.hypot(config.width, config.height)/np.hypot(1280, 720)
    if scaling_factor < 1: 
        scaling_factor = 1.0
    radius_list = [scaling_factor*r for r in radius_list]


    # Calculate the function tolerance, so the desired precision can be reached (the number is calculated
    # in the same regard as the cost function)
    fatol, _ = CheckFit.computeMinimizationTolerances(config, working_platepar, len(star_dict_ff))

    ### If the initial match is good enough, do only quick recalibration ###

    # Match the stars and calculate the residuals
    n_matched, avg_dist, cost, _ = CheckFit.matchStarsResiduals(
        config, working_platepar, catalog_stars, star_dict_ff, min_radius, ret_nmatch=True, lim_mag=lim_mag
    )

    log.info(
        'Initially matched stars within {:.1f} px: {:d}/{:d}'.format(min_radius, n_matched, len(star_dict_ff[jd]))
    )

    # If at least half the stars are matched with the smallest radius
    # Check if the average distance with the tightest radius is close
    if (n_matched >= 0.5*len(star_dict_ff[jd])) and (avg_dist < config.dist_check_quick_threshold):
        # Use a reduced set of initial radius values
        radius_list = [1.5, min_radius]

        log.info('Using a quick fit...')

    else:
        log.info(
            'Initial match failed, using radiuses: {}'.format(radius_list)
        )

    ##########

    # Pre-filter catalog to FOV region. This avoids re-subsetting the full catalog (potentially
    # 50k+ stars) on every optimizer iteration. Safe because matched stars are always well inside
    # the FOV boundary — stars aren't detected within ~15 px of image edges and the max match
    # radius is 10 px, so stars entering/leaving the subset boundary can never affect matching.
    fov_radius = getFOVSelectionRadius(working_platepar)
    _, RA_c, dec_c, _ = xyToRaDecPP(
        [jd2Date(jd)], [working_platepar.X_res/2], [working_platepar.Y_res/2], [1],
        working_platepar, extinction_correction=False
    )
    effective_lim_mag = lim_mag if lim_mag is not None else config.catalog_mag_limit
    _, catalog_stars = subsetCatalog(
        catalog_stars, RA_c[0], dec_c[0], jd,
        working_platepar.lat, working_platepar.lon,
        fov_radius, effective_lim_mag
    )

    log.info('Pre-filtered catalog to {:d} stars within {:.1f} deg FOV radius'.format(
        len(catalog_stars), fov_radius))

    # Without the quick fit, bring the pointing onto the stars first if clearly more of them agree with the coarse
    #   alignment than with the platepar (with the search of the offsets). If the search has to start from it and
    #   there is none, it is not run
    aligned = None
    if (radius_list[0] != 1.5) and (search_class is CheckFit.SearchOffsets):
        aligned = CheckFit.coarseAlignStars(config, working_platepar, catalog_stars, star_dict_ff,
                                            lim_mag=effective_lim_mag)
        if aligned is not None:
            log.info('Coarse alignment of the pointing on the stars: RA {:.4f} -> {:.4f}, Dec {:.4f} -> {:.4f}, '
                     'rotation {:.4f} -> {:.4f} deg'.format(working_platepar.RA_d, aligned.RA_d,
                                                            working_platepar.dec_d, aligned.dec_d,
                                                            working_platepar.pos_angle_ref, aligned.pos_angle_ref))
            working_platepar.RA_d, working_platepar.dec_d, working_platepar.pos_angle_ref = aligned.RA_d, \
                aligned.dec_d, aligned.pos_angle_ref

    if require_alignment and (aligned is None):
        log.info('No coarse alignment of the pointing on the stars, the search of the offsets is not run')
        return None, None, 'other'

    # Go through all radii and match the stars
    failure = 'other'
    min_match_radius = None
    matched_stars_good = None
    lsq_refined = False
    for match_radius in radius_list:

        # Skip radiuses that are too small if the radius filter is on
        if max_match_radius is not None:
            if match_radius < max_match_radius:
                log.info(
                    "Stopping radius decrements because {:.2f} < {:.2f}".format(
                        match_radius, max_match_radius
                    )
                )
                break

        # If the platepar is good and the radius is below a pixel, don't recalibrate anymore
        if (match_radius < 1.0) and (not aberration_refit) and CheckFit.checkFitGoodness(
            config, working_platepar, catalog_stars, star_dict_ff, match_radius, verbose=True
        ):
            log.info('The fit is good enough!')
            break

        # log.info('Trying to match stars with radius {:.1f} px...'.format(match_radius))

        # If there are no matched stars, give up
        n_matched, _, _, _ = CheckFit.matchStarsResiduals(
            config,
            working_platepar,
            catalog_stars,
            star_dict_ff,
            match_radius,
            ret_nmatch=True,
            verbose=False,
            lim_mag=lim_mag,
        )

        if n_matched == 0:
            log.info('No stars matched, stopping the fit!')
            result = None
            break

        ### Recalibrate the platepar just on these stars, use the default platepar for initial params ###

        # Init initial parameters: with SearchOffsets no offset from the pointing and the scale of the platepar
        #   (px, see Platepar.PointingOffsets), which move the stars by the same amount in the same direction on
        #   the image wherever the camera points
        search = search_class(config, working_platepar)

        # Compute the minimization tolerance
        fatol, _ = CheckFit.computeMinimizationTolerances(config, working_platepar, len(star_dict_ff))

        simplex = CheckFit.buildNelderMeadSimplex(search.p0, search.steps)

        res = scipy.optimize.minimize(
            CheckFit._calcImageResidualsAstro,
            search.p0,
            args=(config, working_platepar, catalog_stars, star_dict_ff, match_radius, search),
            method='Nelder-Mead',
            options={'fatol': fatol, 'xatol': search.xatol, 'initial_simplex': simplex},
        )

        ###

        # Compute matched stars
        temp_platepar = copy.deepcopy(working_platepar)
        search.apply(temp_platepar, res.x)

        n_matched, dist, cost, matched_stars = CheckFit.matchStarsResiduals(
            config,
            temp_platepar,
            catalog_stars,
            star_dict_ff,
            match_radius,
            ret_nmatch=True,
            verbose=False,
            lim_mag=lim_mag,
        )

        # If the fit was not successful, stop further fitting on this FF file
        if (
            (not res.success)
            or (n_matched < config.min_matched_stars)
            or (not ignore_distance_threshold and (dist > config.dist_check_threshold))
        ):

            if not res.success:
                log.info('Astrometry fit failed!')
            elif (dist > config.dist_check_threshold) and (not ignore_distance_threshold):
                log.info(
                    'Average star match does not satisfy the threshold: {:.2f} > {:.2f} px'.format(dist, config.dist_check_threshold)
                )
                failure = 'distance'

            else:
                log.info(
                    'Number of matched stars after the fit is smaller than necessary: {:d} < {:d}'.format(n_matched, config.min_matched_stars)
                )

            # Indicate that the recalibration failed
            result = None
            break

        else:
            # If the fit was successful, use the new parameters from now on
            working_platepar = temp_platepar

            # Keep track of the minimum match radius
            min_match_radius = match_radius
            aberration_refit = False

            # Keep the matched stars from this successful iteration - a later iteration that fails
            #   overwrites matched_stars with matches of a platepar that was never accepted, and
            #   those must not feed the coverage gate or the photometry fit below
            matched_stars_good = matched_stars

            log.info('{:d}/{:d} match with avg distance {:.2f} px within radius {:.2f} px!'.format(
                n_matched, len(star_dict_ff[jd]), dist, match_radius
            ))

    # Choose which radius will be chosen for the goodness of fit check
    if max_match_radius is None:
        goodness_check_radius = match_radius

    else:
        goodness_check_radius = max_match_radius

    # The search stops within its tolerance, so the pointing is refined by least squares on the stars matched
    #   within the smallest radius, scaled to the resolution (the quick fit's list of radii is not scaled). The
    #   matched stars of the refined pointing then replace those of the search (same radius) for the coverage
    #   check and the photometry. A recalibration limited to larger radii and saved without the goodness check
    #   (the fallback of recalibratePlateparsForFF) is not refined: its loose pairs would pull the fit, while the
    #   search's median cost resists them
    if config.recalibration_lsq_refine and (matched_stars_good is not None) and (max_match_radius is None) \
            and (not force_platepar_save):

        refine_args = (config, working_platepar, jd, star_dict_ff, catalog_stars, scaling_factor*min_radius,
                       min_match_radius, len(matched_stars_good[jd][0]))
        if search_class is CheckFit.SearchOffsets:
            refined, matched_refined = refinePointingLSQ(*refine_args, lim_mag=lim_mag, polish=True)
        else:
            refined, matched_refined = refinePointingLSQ(*refine_args, lim_mag=lim_mag)

        # The least squares fit can lower the distances while raising their median, which the goodness check below
        #   uses, so the refined pointing is used only if it is good enough on its own. Otherwise the result of the
        #   search is kept
        if (refined is not None) and CheckFit.checkFitGoodness(config, refined, catalog_stars, star_dict_ff,
                                                               goodness_check_radius):
            working_platepar = refined
            matched_stars_good = matched_refined
            lsq_refined = True

    # If the platepar is good, store it
    if (
        CheckFit.checkFitGoodness(config, working_platepar, catalog_stars, star_dict_ff, goodness_check_radius)
        or force_platepar_save
    ):

        # If no fit iteration succeeded, there is no matched star set consistent with the platepar,
        #   so neither the coverage gate nor the photometry fit can run - reject the platepar (the
        #   caller will fall back to the previous one)
        if matched_stars_good is None:
            log.info('Rejecting refined platepar, no successful fit iteration to take matched '
                     'stars from')
            return None, min_match_radius, failure

        # Get a list of matched image and catalog stars, taken from the last successful fit
        #   iteration so that they are consistent with the platepar being saved
        image_stars, matched_catalog_stars, _ = matched_stars_good[jd]

        # Coverage gate: reject a fit that only matched a small fraction of the detected stars.
        # The goodness check above only weighs the residuals of the stars that matched, so a
        # sparse spurious subset (e.g. 29 of 308 detections aligned at a wrong pointing) can pass
        # it. When such a fit is stamped auto_recalibrated and chained forward as the seed for the
        # next FF, the pointing walks away over a marginal/cloudy night. Requiring a real coverage
        # fraction rejects those fits (the frame keeps the previous good platepar) while accepting
        # genuine fits - including after a real camera move, which re-matches the whole field at
        # the new pointing.
        # The fraction is taken of the possible matches, not of all detected stars: only the stars down
        #   to the catalog limit can be matched, so a camera which detects fainter stars would otherwise
        #   have every fit rejected
        n_detected = len(star_dict_ff[jd])
        match_fraction, n_possible = coverageMatchFraction(len(image_stars), n_detected, catalog_stars, jd,
                                                           working_platepar, n_detected_all=n_detected_all)

        if match_fraction < min_match_fraction:
            log.info('Rejecting refined platepar, only {:d}/{:.1f} = {:.2f} of the possible star matches '
                     '({:d} detected stars used) matched within {:.2f} px (< {:.2f})'.format(
                         len(image_stars), n_possible, match_fraction, n_detected, min_match_radius,
                         min_match_fraction))
            return None, min_match_radius, 'coverage'

        ### PHOTOMETRY FIT ###

        star_intensities = image_stars[:, 2]
        ra_catalog, dec_catalog, catalog_mags = matched_catalog_stars.T

        # Compute apparent star magnitudes by including extinction
        corrected_catalog_mags = extinctionCorrectionTrueToApparent(
            catalog_mags, ra_catalog, dec_catalog, jd, working_platepar
        )

        # Compute radius of every star from image centre
        radius_arr = np.hypot(
            image_stars[:, 0] - working_platepar.Y_res / 2, image_stars[:, 1] - working_platepar.X_res / 2
        )

        # Fit the photometry on automated star intensities (use the fixed vignetting coeff, use robust fit)
        photom_params, fit_stddev, _, _, _, _ = photometryFitRobust(
            star_intensities,
            radius_arr,
            corrected_catalog_mags,
            fixed_vignetting=working_platepar.vignetting_coeff,
        )
        photom_offset = photom_params[0]

        # Store the fitted photometric offset and error
        working_platepar.mag_lev = photom_offset
        working_platepar.mag_lev_stddev = fit_stddev

        # Print photometry info
        log.info("Photometry")
        log.info("    Fit: {:+.1f}*LSP + {:.2f} +/- {:.2f}".format(-2.5, photom_offset, fit_stddev))

        ### ###

        log.info(
            "Platepar minimum error of {:.2f} with radius {:.1f} px PASSED!".format(
                config.dist_check_threshold, goodness_check_radius
            )
        )

        log.info('Saving improved platepar...')

        ### plot for checking fit quality ###
        # if date2JD(*FFfile.getMiddleTimeFF("FF_HR000N_20201214_203429_089_0416000.fits", config.fps)) == jd:
        #     plt.title('F_HR000K_20201213_225055_929_0631040.fits')
        #     plt.scatter(*matched_stars[jd][0][:,:2].T[::-1], label='matched')
        #     plt.scatter(*np.array(star_dict_ff[jd])[:,:2].T[::-1],c='r',s=1, label='detected')
        #     plt.legend()
        #     plt.show()

        # Mark the platepar to indicate that it was automatically recalibrated on an individual FF file
        working_platepar.auto_recalibrated = True
        working_platepar.star_list = []
        for star_vals, ra, dec, mag in zip(image_stars, ra_catalog, dec_catalog, catalog_mags):

            # Store in the same (x, y, intensity) order as Platepar.fitAstrometry - the CALSTARS rows
            #   are (y, x, intensity, ...)
            working_platepar.star_list.append([jd, star_vals[1], star_vals[0], star_vals[2], ra, dec, mag])

        # Record the pointing fit: the search, refined by least squares if it was
        working_platepar.recordFit(pointing=True,
                                   fit_by=(RECALIBRATE_OFFSETS_FIT_BY if search_class is CheckFit.SearchOffsets
                                           else 'recalibrateFF') + ('+LSQ' if lsq_refined else ''))

        # Store the platepar to the list of recalibrated platepars
        result = working_platepar

    # Otherwise, indicate that the refinement was not successful
    else:
        log.info('Rejecting refined platepar, min error {:.2f} px NOT ACHIEVED!'.format(
            config.dist_check_threshold
        ))
        result = None
        failure = 'distance'

    return result, min_match_radius, (None if result is not None else failure)


def recalibratePlateparsForFF(
    prev_platepar,
    ff_file_names,
    calstars,
    catalog_stars,
    config,
    lim_mag=None,
    ignore_distance_threshold=False,
    ignore_max_stars=False,
    ff_frames=256
):
    """
    Recalibrate platepars corresponding to ff files based on the stars.

    Arguments:
        prev_platepar: [platepar]
        ff_file_names: [list] list of ff file names
        calstars: [dict] A dictionary with only one entry, where the key is 'jd' and the value is the
            list of star coordinates.
        catalog_stars: [list] A list of entries [[ff_name, star_coordinates], ...].
        config: [config]

    Keyword arguments:
        lim_mag: [float]
        ignore_distance_threshold: [bool] Don't consider the recalib as failed if the median distance
            is larger than the threshold.
        ignore_max_stars: [bool] Ignore the maximum number of image stars for recalibration.
        ff_frames: [int] Number of frames in the FF file or frame chunk. Default is 256.

    Returns:
        recalibrated_platepars: [dict] A dictionary where one key is ff file name and the value is
            a calibrated corresponding platepar.
    """

    orig_platepar = copy.deepcopy(prev_platepar)

    # Go through all FF files with detections, recalibrate and apply astrometry
    recalibrated_platepars = {}
    for ff_name in ff_file_names:

        working_platepar = copy.deepcopy(prev_platepar)

        # Skip this meteor if its FF file was already recalibrated
        if ff_name in recalibrated_platepars:
            continue
        
        log.info('------------------------------------------------------------------------------')
        log.info('Processing: {}'.format(ff_name))

        # Find extracted stars on this image
        if not ff_name in calstars:
            log.info('Skipped because it was not in CALSTARS: {}'.format(ff_name))
            continue

        # Get stars detected on this FF file (create a dictionary with only one entry, the residuals function
        #   needs this format)
        calstars_time = FFfile.getMiddleTimeFF(ff_name, config.fps, ret_milliseconds=True, 
                                               ff_frames=ff_frames)
        jd = date2JD(*calstars_time)
        star_dict_ff = {jd: calstars[ff_name]}

        result = None
        tried_after_nn = None

        # Skip recalibration if less than a minimum number of stars were detected
        if (len(calstars[ff_name]) >= config.ff_min_stars) and (
            len(calstars[ff_name]) >= config.min_matched_stars
        ):

            # The tries of earlier versions below run with the searches of earlier versions only, as before, so an
            #   FF which they recalibrate gives the same platepar and leaves the same state for the next FFs. The
            #   rescue by the fits of the offsets of the pointing runs only after all of them failed (see below)
            start_platepar = copy.deepcopy(working_platepar)
            nn_rescue = None

            # Recalibrate the platepar using star matching
            result, min_match_radius, failure = _recalibrateEarlier(
                config,
                working_platepar,
                jd,
                star_dict_ff,
                catalog_stars,
                lim_mag=lim_mag,
                ignore_distance_threshold=ignore_distance_threshold,
                ignore_max_stars=ignore_max_stars,
            )

            # If the recalibration failed, try using NN alignment
            if result is None:

                log.info('Running NN alignment...')

                # Run NN alignment - pass full CALSTARS data so alignPlatepar can infer catalog LM
                calstars_data = np.array(star_dict_ff[jd])
                test_platepar, _ = alignPlatepar(
                    config, prev_platepar, calstars_time, calstars_data, show_plot=False
                )

                # A pointing which only the NN fit of the offsets found is kept for the rescue below, and the tries
                #   go on from the previous platepar, as when the NN alignment fails
                if Platepar.isOffsetsRescue(test_platepar):
                    nn_rescue, test_platepar = test_platepar, prev_platepar

                # Try to recalibrate after NN alignment
                result, _ = recalibrateFF(
                    config, test_platepar, jd, star_dict_ff, catalog_stars, lim_mag=lim_mag,
                    ignore_distance_threshold=True, rescue=False
                )
                tried_after_nn = test_platepar.jsonStr()

                # If the NN alignment failed, align the previous platepar using the smallest radius that
                # matched and force save the the platepar
                if (result is None) and (min_match_radius is not None):
                    log.info(
                        "Using the old platepar with the minimum match radius of: {:.2f}".format(
                            min_match_radius
                        )
                    )
                    result, _ = recalibrateFF(
                        config,
                        working_platepar,
                        jd,
                        star_dict_ff,
                        catalog_stars,
                        max_match_radius=min_match_radius,
                        force_platepar_save=True,
                        lim_mag=lim_mag,
                        ignore_distance_threshold=True,
                        rescue=False
                    )

                    if result is not None:
                        working_platepar = result

                # If the alignment succeeded, save the result
                else:
                    working_platepar = result

            else:
                working_platepar = result


            # If the working platepar keeps failing, try using the original platepar before any NN alignment. The
            #   recalibration gives the same result for the same platepar, so it is not run again if the original
            #   platepar is the one just tried after the NN alignment (as on a night when no FF is recalibrated)
            if (result is None) and (tried_after_nn is not None) and (orig_platepar.jsonStr() == tried_after_nn):
                log.info('Recalibration failed, the original platepar was the one just tried')

            elif result is None:
                log.info('Recalibration failed, trying to use the original platepar...')
                result, _ = recalibrateFF(
                    config,
                    orig_platepar,
                    jd,
                    star_dict_ff,
                    catalog_stars,
                    lim_mag=lim_mag,
                    ignore_distance_threshold=True,
                    rescue=False
                )

                # If the recalibration succeeded, use the result
                if result is not None:
                    working_platepar = result

            # If every try failed, the rescue: the search of the offsets from the platepar of the first try, then
            #   the recalibration from the pointing which only the NN fit of the offsets found. A rescue is used
            #   for the FF only if it matches at least as many stars within half a pixel as the previous platepar,
            #   which the FF gets otherwise, and it does not seed the next FF (see below)
            if result is None:
                result, _ = rescueRecalibration(config, start_platepar, jd, star_dict_ff, catalog_stars,
                                                failure=failure, reference_platepar=prev_platepar, lim_mag=lim_mag,
                                                ignore_distance_threshold=ignore_distance_threshold,
                                                ignore_max_stars=ignore_max_stars)
            if (result is None) and (nn_rescue is not None):
                result, _ = recalibrateFF(config, nn_rescue, jd, star_dict_ff, catalog_stars, lim_mag=lim_mag,
                                          ignore_distance_threshold=True, rescue=False)
                if result is not None:
                    result.recordFit(pointing=True, fit_by=RECALIBRATE_OFFSETS_FIT_BY)
                    if closeStarsFewer(config, result, prev_platepar, catalog_stars, star_dict_ff,
                                       lim_mag=lim_mag):
                        result = None
            if result is not None:
                working_platepar = result

        # Store the platepar if the fit succeeded
        if result is not None:

            # Recompute alt/az of the FOV centre, refracted for the station height as the kernels do
            working_platepar.az_centre, working_platepar.alt_centre = working_platepar.computeRefAltAz()

            # Recompute the rotation wrt horizon
            working_platepar.rotation_from_horiz = rotationWrtHorizon(working_platepar)

            # Mark the platepar to indicate that it was automatically recalibrated on an individual FF file
            working_platepar.auto_recalibrated = True

            recalibrated_platepars[ff_name] = working_platepar

            # The next FF starts from this platepar, unless it is the rescue of a recalibration which failed with
            #   the searches of earlier versions: then it starts from the previous platepar as before, so the FFs
            #   which the searches of earlier versions recalibrate give the same platepars as before
            if not Platepar.isOffsetsRescue(working_platepar):
                prev_platepar = working_platepar

        else:

            log.info('Recalibration of {:s} failed, using the previous platepar...'.format(ff_name))

            # Mark the platepar to indicate that autorecalib failed
            prev_platepar_tmp = copy.deepcopy(prev_platepar)
            prev_platepar_tmp.auto_recalibrated = False

            # If the aligning failed, set the previous platepar as the one that should be used for this FF file
            recalibrated_platepars[ff_name] = prev_platepar_tmp

    return recalibrated_platepars


def recalibrateSingleFF(platepar, ff_name, stars, catalog_stars, config, ff_frames=256, jd=None):
    """ Recalibrate the pointing of a platepar on the stars of one image (FF file or frame chunk), as the
        processing does (recalibratePlateparsForFF), starting from the given platepar alone.

    Arguments:
        platepar: [Platepar] Platepar to start from (it is not changed).
        ff_name: [str] Name of the image, which gives its time.
        stars: [list] Stars of the image as rows of a CALSTARS file (y, x, intensity, amplitude, FWHM,
            background, SNR, saturated).
        catalog_stars: [ndarray] Catalog stars (ra, dec, mag).
        config: [Config instance]

    Keyword arguments:
        ff_frames: [int] Number of frames in the FF file or frame chunk. 256 by default.
        jd: [float] Julian date of the middle of the image, e.g. from the frame rate in the header of its
            CALSTARS file. None by default, in which case it is the time of the name plus half of ff_frames at the
            frame rate of the config.

    Return:
        (platepar, ok): [tuple] The recalibrated platepar (a copy of the given one if the recalibration failed)
            and whether the recalibration succeeded.
    """

    # An image timed by its own frame rate is recalibrated at its time: the frame rate of a copy of the config
    #   is set so that the middle of the image falls on it
    if jd is not None:
        half = (jd - datetime2JD(FFfile.filenameToDatetime(ff_name)))*86400.0
        if half > 0:
            fps = ff_frames/2.0/half
            if abs(fps - config.fps) > 1e-4*config.fps:
                config = copy.copy(config)
                config.fps = fps

    # The recalibration of a list of images with only this image in it
    result = recalibratePlateparsForFF(platepar, [ff_name], {ff_name: [tuple(row) for row in stars]},
                                       catalog_stars, config, ff_frames=ff_frames)

    # A failed recalibration returns the platepar it started from, marked as not recalibrated
    recalibrated = result.get(ff_name)
    if (recalibrated is not None) and getattr(recalibrated, 'auto_recalibrated', False):
        return recalibrated, True

    return copy.deepcopy(platepar), False


def recalibrateSelectedFF(dir_path, ff_file_names, calstars_data, config, lim_mag, \
    pp_recalib_name, ignore_distance_threshold=False, ignore_max_stars=False, platepar=None):
    """Recalibrate FF files, ignoring whether there are detections.

    Arguments:
        dir_path: [str] Path where the FF files are.
        ff_file_names: [str] List of ff files to recalibrate platepars to
        calstars_data: [tuple] (list, int)
            - A list of entries [[ff_name, star_coordinates], ...].
            - The number of frames in the FF file or frame chunk.
        config: [Config instance]
        lim_mag: [float] Limiting magnitude for the catalog.
        pp_recalib_name: [str] Name for the file where the recalibrated platepars will be stored as JSON.

    Keyword arguments:
        ignore_distance_threshold: [bool] Don't consider the recalib as failed if the median distance
            is larger than the threshold.
        ignore_max_stars: [bool] Ignore the maximum number of image stars for recalibration.
        platepar: [Platepar instance] Optional platepar to use as a starting point. None by default.

    Return:
        recalibrated_platepars: [dict] A dictionary where the keys are FF file names and values are
            recalibrated platepar instances for every FF file.
    """
    config = copy.deepcopy(config)

    calstars_list, ff_frames = calstars_data

    calstars = {ff_file: star_data for ff_file, star_data in calstars_list}

    if not ff_file_names:
        log.warning("recalibrateSelectedFF: no FF files after filtering - skipping recalibration")
        return {}
    
    ts = FFfile.getMiddleTimeFF(ff_file_names[0], fps=config.fps, ret_milliseconds=True, dt_obj=True)

    J2000 = datetime.datetime(2000, 1, 1, 12, 0, 0)

    # Compute the number of years from J2000
    years_from_J2000 = (ts - J2000).total_seconds()/(365.25*24*3600)
    # log.info('Loading star catalog with years from J2000: {:.2f}'.format(years_from_J2000))

    # load star catalog with increased catalog limiting magnitude
    star_catalog_status = StarCatalog.readStarCatalog(
        config.star_catalog_path,
        config.star_catalog_file,
        years_from_J2000=years_from_J2000,
        lim_mag=lim_mag,
        mag_band_ratios=config.star_catalog_band_ratios,
    )

    if not star_catalog_status:
        log.info("Could not load the star catalog!")
        log.info(os.path.join(config.star_catalog_path, config.star_catalog_file))
        return {}

    catalog_stars, _, config.star_catalog_band_ratios = star_catalog_status
    # log.info(catalog_stars)

    # If the platepar was not given, try to find it
    if platepar is None:
        prev_platepar = Platepar.findBestPlatepar(config, dir_path)

    else:
        prev_platepar = copy.deepcopy(platepar)

    if prev_platepar is None:
        log.error("recalibrateSelectedFF: Could not find a platepar file! Recalibration aborted.")
        return {}

    # Update the platepar coordinates from the config file
    prev_platepar.lat = config.latitude
    prev_platepar.lon = config.longitude
    prev_platepar.elev = config.elevation

    recalibrated_platepars = recalibratePlateparsForFF(
        prev_platepar,
        ff_file_names,
        calstars,
        catalog_stars,
        config,
        lim_mag=lim_mag,
        ignore_distance_threshold=ignore_distance_threshold,
        ignore_max_stars=ignore_max_stars,
        ff_frames=ff_frames
    )

    # Store recalibrated platepars in json
    all_pps = {}
    for ff_name in recalibrated_platepars:
        json_str = recalibrated_platepars[ff_name].jsonStr()
        all_pps[ff_name] = json.loads(json_str)

    with open(os.path.join(dir_path, pp_recalib_name), 'w') as f:
        
        # Convert all platepars to a JSON file
        out_str = json.dumps(all_pps, default=lambda o: o.__dict__, indent=4, sort_keys=True)
        f.write(out_str)

    return recalibrated_platepars


def averageNeighbourPhotometry(recalibrated_platepars, ff_names, calstars_ffs,
                               neighbourhood_size=RECALIBRATE_NEIGHBOURHOOD_SIZE):
    """ Average the photometric offsets of the recalibrated platepars in the neighbourhoods of the given FF
        files.

        For every given FF, the offsets of the recalibrated FFs around it (in the CALSTARS order, the FF
        itself included) are averaged, and the average with the combined standard deviation is written to
        all of them. The FFs without a usable photometric fit (a non-finite offset or standard deviation, or
        a zero standard deviation of a degenerate fit) do not contribute to the average, but they receive
        it, so that they do not keep a bad offset.

        All averages are computed from the offsets as they were before any averaging, and only then written
        back. An average written back while iterating would count again as an independent measurement in
        the next overlapping neighbourhood, and the result would depend on the order of the FFs. Where the
        neighbourhoods overlap, every given FF ends up with the average of its own neighbourhood.

    Arguments:
        recalibrated_platepars: [dict] FF name -> recalibrated Platepar, the offsets are updated in place.
        ff_names: [list] FF files whose neighbourhoods are averaged (the FFs with detections).
        calstars_ffs: [list] FF names in the CALSTARS order, which defines the neighbourhoods.

    Keyword arguments:
        neighbourhood_size: [int] Number of FFs in a neighbourhood. RECALIBRATE_NEIGHBOURHOOD_SIZE by
            default.

    Return:
        None
    """

    # The position of every FF in the CALSTARS order
    calstars_index = {ff_name: i for i, ff_name in enumerate(calstars_ffs)}

    # Take the photometric fits as they are before any averaging, so that every average below is computed
    #   from the original fits only
    original_photometry = {ff_name: (pp.mag_lev, pp.mag_lev_stddev)
                           for ff_name, pp in recalibrated_platepars.items()}

    # Average around every successfully recalibrated FF once (an FF can have several detections), in the
    #   CALSTARS order, so that the result does not depend on the order of the given FFs
    centre_ffs = sorted(set(ff_name for ff_name in ff_names if ff_name in recalibrated_platepars),
                        key=lambda ff_name: calstars_index[ff_name])


    ### Compute the neighbourhood averages ###

    # List of (centre FF, neighbouring FFs, average offset, average standard deviation)
    neighbourhood_averages = []

    # Go through the FF files to average around
    for ff_name in centre_ffs:

        # Find the index of the given FF file in the list of calstars
        ff_indx = calstars_index[ff_name]

        # Collect the photometric offsets and standard deviations of the neighbours with a usable fit, and
        #   all the recalibrated neighbours, which will receive the average
        photom_offset_tmp_list = []
        photom_offset_std_tmp_list = []
        neighboring_ffs = []
        for k in range(-(neighbourhood_size//2), neighbourhood_size//2 + 1):

            k_indx = ff_indx + k

            # Stay within the FF files in CALSTARS (the first one included)
            if (k_indx >= 0) and (k_indx < len(calstars_ffs)):

                # Get the name of the FF file
                ff_name_tmp = calstars_ffs[k_indx]

                # Check that the neighboring FF was successfully recalibrated
                if ff_name_tmp not in recalibrated_platepars:
                    continue

                # Every recalibrated neighbour receives the average
                neighboring_ffs.append(ff_name_tmp)

                # Get the original photometric offset and stddev (not one already averaged)
                mag_lev_tmp, mag_lev_stddev_tmp = original_photometry[ff_name_tmp]

                # Only use neighbours with a usable photometric solution for the average. Averaging in a
                #   non-finite value would make the average non-finite and spread it to all FF files of
                #   the night through overlapping neighbourhoods. A zero standard deviation marks a
                #   degenerate fit (not calibrated, e.g. the initial guess of the fit), which is skipped too
                if not (np.isfinite(mag_lev_tmp) and np.isfinite(mag_lev_stddev_tmp)):
                    continue

                if mag_lev_stddev_tmp <= 0:
                    continue

                photom_offset_tmp_list.append(mag_lev_tmp)
                photom_offset_std_tmp_list.append(mag_lev_stddev_tmp)

        # If no neighbour had a usable photometric solution, keep the individual values as they are
        if len(photom_offset_tmp_list) == 0:
            log.warning('No usable photometric offsets among the neighbours of {:s}, skipping the '
                        'photometric offset averaging!'.format(ff_name))
            continue

        # Compute the new photometric offset and improved standard deviation (assume equal sample size)
        #   Source: https://stats.stackexchange.com/questions/55999/is-it-possible-to-find-the-combined-standard-deviation
        photom_offset_new = np.mean(photom_offset_tmp_list)
        photom_offset_std_new = np.sqrt(
            np.sum(
                [
                    st**2 + (mt - photom_offset_new)**2
                    for mt, st in zip(photom_offset_tmp_list, photom_offset_std_tmp_list)
                ]
            )
            /len(photom_offset_tmp_list)
        )

        # Keep the average, it is written back once all averages are computed
        neighbourhood_averages.append((ff_name, neighboring_ffs, photom_offset_new, photom_offset_std_new))


    ### Write the averages back ###

    # First give every recalibrated neighbour the average of its neighbourhood (a neighbour shared by two
    #   neighbourhoods gets the later one in the CALSTARS order)
    for _, neighboring_ffs, photom_offset_new, photom_offset_std_new in neighbourhood_averages:
        for ff_name_tmp in neighboring_ffs:
            recalibrated_platepars[ff_name_tmp].mag_lev = photom_offset_new
            recalibrated_platepars[ff_name_tmp].mag_lev_stddev = photom_offset_std_new

    # Then give every centre FF the average of its own neighbourhood, which a later overlapping
    #   neighbourhood may have overwritten
    for ff_name, _, photom_offset_new, photom_offset_std_new in neighbourhood_averages:
        recalibrated_platepars[ff_name].mag_lev = photom_offset_new
        recalibrated_platepars[ff_name].mag_lev_stddev = photom_offset_std_new


def recalibrateIndividualFFsAndApplyAstrometry(
    dir_path, ftpdetectinfo_path, calstars_data, config, platepar, 
    generate_plot=True, load_all=False
):
    """Recalibrate FF files with detections and apply the recalibrated platepar to those detections.
    
    Arguments:
        dir_path: [str] Path where the FTPdetectinfo file is.
        ftpdetectinfo_path: [str] Name of the FTPdetectinfo file.
        calstars_data: [tuple] (list, int)
            - A list of entries [[ff_name, star_coordinates], ...].
            - The number of frames in the FF file or frame chunk.
        config: [Config instance]
        platepar: [Platepar instance] Initial platepar.
        
    Keyword arguments:
        generate_plot: [bool] Generate the calibration variation plot. True by default.
        load_all: [bool] Load all FTPdetectinfo files in the directory and recalibrate them. False by default.

    Return:
        (recalibrated_platepars, ftpdetectinfo_file_list): 
            - recalibrated_platepars: [dict] A dictionary where the keys are FF file names and values are
                recalibrated platepar instances for every FF file.
            - ftpdetectinfo_file_list: [list] List of FTPdetectinfo files that were loaded.
    """

    # Use a copy of the config file
    config = copy.deepcopy(config)

    # Use a copy of the platepar
    platepar = copy.deepcopy(platepar)

    ### Load CALSTARS data ###

    # Load the list of stars from the CALSTARS file
    calstars_list, calstars_ff_frames = calstars_data

    # Convert the list of stars to a per FF name dictionary
    calstars = {ff_file: star_data for ff_file, star_data in calstars_list}

    # Make a list of sorted FF files in CALSTARS
    calstars_ffs = sorted(calstars.keys())

    if not calstars_ffs:
        log.warning("No FF entries in CALSTARS - skipping recalibration")
        return {}, []

    # Create a dictionary mapping FF file names in CALSTARS to datetime objects
    calstars_datetime_dict = OrderedDict()
    for ff_name in calstars:
        calstars_datetime_dict[ff_name] = FFfile.getMiddleTimeFF(ff_name, config.fps, dt_obj=True, 
                                                                 ff_frames=calstars_ff_frames)

    ### Load catalog stars ##

    # Increase catalog limiting magnitude by one to get more stars for matching. The margin alone never
    #   pulls in the full GMN catalog; it does when the night's detections show a deep station.
    detected_intens = [np.array(star_data)[:, 2] for _, star_data in calstars_list if len(star_data)]
    detected_lim_mag = StarCatalog.detectedStarsLimMag(
        np.concatenate(detected_intens) if detected_intens else [], platepar.mag_lev, platepar.mag_lev_stddev)
    catalog_mag_limit = StarCatalog.automaticCatalogLimMag(config, config.catalog_mag_limit + 1,
                                                           detected_lim_mag=detected_lim_mag)

    ts = calstars_datetime_dict[calstars_ffs[0]]
    J2000 = datetime.datetime(2000, 1, 1, 12, 0, 0)

    # Compute the number of years from J2000
    years_from_J2000 = (ts - J2000).total_seconds()/(365.25*24*3600)

    # Load catalog stars (overwrite the mag band ratios if specific catalog is used)
    star_catalog_status = StarCatalog.readStarCatalog(
        config.star_catalog_path,
        config.star_catalog_file,
        years_from_J2000=years_from_J2000,
        lim_mag=catalog_mag_limit,
        mag_band_ratios=config.star_catalog_band_ratios
    )

    if not star_catalog_status:
        log.info("Could not load the star catalog!")
        log.info(os.path.join(config.star_catalog_path, config.star_catalog_file))
        return {}, []

    catalog_stars, _, config.star_catalog_band_ratios = star_catalog_status

    ### ###
    
    # Update the platepar coordinates from the config file
    platepar.lat = config.latitude
    platepar.lon = config.longitude
    platepar.elev = config.elevation

    

    ### ###


    # Find FTPdetectinfo files to load
    if load_all:

        ftpdetectinfo_file_list = []

        # Load all FTPdetectinfo files in the directory
        for ftpdetectinfo_file in sorted(os.listdir(dir_path)):

            # Check that the file is a valid FTPdetectinfo file
            if validDefaultFTPdetectinfo(ftpdetectinfo_file):

                ftpdetectinfo_file_list.append(ftpdetectinfo_file)

    else:

        # If the given file does not exits, return nothing
        if not os.path.isfile(ftpdetectinfo_path):
            log.info('ERROR! The FTPdetectinfo file does not exist: {:s}'.format(ftpdetectinfo_path))
            log.info('    The recalibration on every file was not done!')

            return {}, []

        # If it exists, use it as the only file to load
        ftpdetectinfo_file_list = [os.path.basename(ftpdetectinfo_path)]


    recalibrated_platepars_all = {}

    # Error of the calibration at the meteors, for every recalibrated FF file with a meteor
    calib_errors = {}

    # Go through every FTPdetectinfo file and recalibrate the platepars
    for ftpdetectinfo_file in ftpdetectinfo_file_list:

        log.info('Recalibrating FTPdetectinfo file: {:s}'.format(ftpdetectinfo_file))

        # Load the FTPdetectinfo data
        # NOTE: The assumption is that all files have the same camera code and FPS, as they should
        _, _, meteor_list = FTPdetectinfo.readFTPdetectinfo(
            dir_path, ftpdetectinfo_file, ret_input_format=True
        )

        # If the list is empty, skip the file
        if not meteor_list:
            log.info('No meteor detections in the FTPdetectinfo file!')
            continue

    
        # Create a dictionary mapping FF file names in FTPdetectinfo to datetime objects
        ftp_ff_datetime_dict = OrderedDict()
        for meteor_entry in meteor_list:
            ff_name = meteor_entry[0]
            ftp_ff_datetime_dict[ff_name] = FFfile.getMiddleTimeFF(ff_name, config.fps, dt_obj=True)


        # Go through every FF file entry listed in the FTPdetectinfo and identify three FF entries in the 
        # CALSTARS file - one at the closest time to the FTPdetectinfo FF file, one before, and one after
        # The three files are add for better photometric offset estimation
        ff_processing_list = []

        for meteor_entry in meteor_list:

            ff_name = meteor_entry[0]

            # Define a function to compute time difference between FF files in FTPdetectinfo and CALSTARS
            time_diff_func = lambda x: abs(
                (ftp_ff_datetime_dict[ff_name] - calstars_datetime_dict[x]).total_seconds()
                )

            # Find the closest FF file in CALSTARS
            closest_ff_name = min(calstars_datetime_dict, key=lambda x: time_diff_func(x))

            # Find the index of the given FF file in the list of calstars
            ff_indx = list(calstars_datetime_dict.keys()).index(closest_ff_name)

            # Add the closest FF file to the processing list
            ff_processing_list.append(closest_ff_name)

            # Add the FF file before to the processing list
            if ff_indx > 0:
                ff_processing_list.append(list(calstars_datetime_dict.keys())[ff_indx - 1])

            # Add the FF file after to the processing list
            if ff_indx < len(calstars_datetime_dict) - 1:
                ff_processing_list.append(list(calstars_datetime_dict.keys())[ff_indx + 1])

        # Sort the processing list of FF files
        ff_processing_list = sorted(ff_processing_list)

        # ### ###

        prev_platepar = copy.deepcopy(platepar)

        # Go through all FF files with detections, recalibrate and apply astrometry
        recalibrated_platepars = recalibratePlateparsForFF(
            prev_platepar, ff_processing_list, calstars, catalog_stars, config, ff_frames=calstars_ff_frames
        )
        

        ### Average out photometric offsets within the given neighbourhood size ###

        # Average the offsets in the neighbourhoods of the FF files with detections
        averageNeighbourPhotometry(recalibrated_platepars, [meteor_entry[0] for meteor_entry in meteor_list],
                                   calstars_ffs)


        # Add the recalibrated platepars to the list of all recalibrated platepars
        recalibrated_platepars_all.update(recalibrated_platepars)

        
        ### Apply platepars to FTPdetectinfo ###
        meteor_output_list = []
        log.info('Applying recalibrated platepars to meteor detections...')
        for meteor_entry in meteor_list:

            ff_name, meteor_No, rho, phi, meteor_meas = meteor_entry

            # Find the entry in the CALSTARS file that is closest in time to the FTPdetectinfo FF file
            time_diff_func = lambda x: abs((ftp_ff_datetime_dict[ff_name] - calstars_datetime_dict[x]).total_seconds())
            closest_calstars_ff_name = min(calstars_datetime_dict, key=lambda x: time_diff_func(x))

            time_diff_s = time_diff_func(closest_calstars_ff_name)
            log.info('{:s} -> CALSTARS: {:s}, time diff: {:.1f} s'.format(
                ff_name, closest_calstars_ff_name, time_diff_s
            ))

            # Choose the platepar that will be applied to this FF file (one whose recalibration failed is the
            #   previous platepar used as it is)
            if closest_calstars_ff_name in recalibrated_platepars:
                working_platepar = recalibrated_platepars[closest_calstars_ff_name]
                used_as_is = not getattr(working_platepar, 'auto_recalibrated', False)
            
            else:
                log.info('Could not find a recalibrated platepar for: {:s}, using default platepar.'.format(ff_name))
                working_platepar = platepar
                used_as_is = True

            # A platepar used as it is, fitted with an older astrometric model, needs these detections redone
            if used_as_is:
                warnOlderAstrometryModel(working_platepar, ff_name)

            # Apply the recalibrated platepar to meteor centroids
            meteor_picks = applyPlateparToCentroids(
                ff_name, config.fps, meteor_meas, working_platepar, add_calstatus=True
            )

            meteor_output_list.append([ff_name, meteor_No, rho, phi, meteor_picks])

            # Compute the error of the calibration at the meteor, and keep the largest one of the FF file
            if (not used_as_is) and len(meteor_picks):
                calib_error = calibrationErrorMeta(working_platepar, meteor_picks[:, 1], meteor_picks[:, 2])
                prev_error = calib_errors.get(closest_calstars_ff_name, {})
                if calib_error.get(CALIB_ERROR_KEYS[0], 0) > prev_error.get(CALIB_ERROR_KEYS[0], 0):
                    calib_errors[closest_calstars_ff_name] = calib_error

        # Calibration string to be written to the FTPdetectinfo file
        calib_str = 'Recalibrated with RMS on: ' + str(RmsDateTime.utcnow()) + ' UTC'

        # Back up the old FTPdetectinfo file
        try:
            ftpdetectinfo_path = os.path.join(dir_path, ftpdetectinfo_file)
            shutil.copy(
                ftpdetectinfo_path,
                ftpdetectinfo_path.strip('.txt')
                + '_backup_{:s}.txt'.format(RmsDateTime.utcnow().strftime('%Y%m%d_%H%M%S.%f')),
            )
        except:
            log.info('ERROR! The FTPdetectinfo file could not be backed up: {:s}'.format(ftpdetectinfo_path))

        # Save the updated FTPdetectinfo
        FTPdetectinfo.writeFTPdetectinfo(
            meteor_output_list,
            dir_path,
            os.path.basename(ftpdetectinfo_file),
            dir_path,
            config.stationID,
            config.fps,
            calibration=calib_str,
            celestial_coords_given=True,
        )

        # If no platepars were recalibrated, use the single platepar recalibration procedure
        if len(recalibrated_platepars) == 0:

            log.info('No FF images were used for recalibration, using the single platepar calibration function...')

            # The initial platepar is used as it is, if it was fitted with an older astrometric model the
            #   detections have to be redone later
            warnOlderAstrometryModel(platepar, ftpdetectinfo_file)

            # Use the initial platepar for calibration
            applyAstrometryFTPdetectinfo(dir_path, ftpdetectinfo_file, None, platepar=platepar)

            return recalibrated_platepars, ftpdetectinfo_file_list

    ### ###

    ### Store all recalibrated platepars as a JSON file ###

    all_pps = {}
    for ff_name in recalibrated_platepars_all:

        json_str = recalibrated_platepars_all[ff_name].jsonStr()

        all_pps[ff_name] = json.loads(json_str)

        # Add the error of the calibration at the meteors, for the trajectory solver
        all_pps[ff_name].update(calib_errors.get(ff_name, {}))

    with open(os.path.join(dir_path, config.platepars_recalibrated_name), 'w') as f:

        # Convert all platepars to a JSON file
        out_str = json.dumps(all_pps, default=lambda o: o.__dict__, indent=4, sort_keys=True)

        f.write(out_str)

    ### ###


    ### GENERATE PLOTS ###

    dt_list = []
    ang_dists = []
    rot_angles = []
    hour_list = []
    photom_offset_list = []
    photom_offset_std_list = []

    # If the length of the recalibrated platepars is less than 2, skip the plot generation
    if len(recalibrated_platepars_all) < 2:

        log.info('Less than 2 FF files were recalibrated, skipping the plot generation...')

        return recalibrated_platepars_all, ftpdetectinfo_file_list
    

    first_dt = np.min([FFfile.filenameToDatetime(ff_name) for ff_name in recalibrated_platepars_all])

    for ff_name in recalibrated_platepars_all:

        pp_temp = recalibrated_platepars_all[ff_name]

        # If the fitting failed, skip the platepar
        if pp_temp is None:
            continue

        # Add the datetime of the FF file to the list
        ff_dt = FFfile.filenameToDatetime(ff_name)
        dt_list.append(ff_dt)

        # Compute the angular separation from the reference platepar by projecting
        # both FOV centres at the FF file's observation time. This correctly handles
        # platepars with different JD reference epochs.
        ff_time = FFfile.getMiddleTimeFF(ff_name, config.fps, ret_milliseconds=True)
        _, ref_ra, ref_dec, _ = xyToRaDecPP(
            [ff_time], [platepar.X_res / 2], [platepar.Y_res / 2], [1], platepar,
            extinction_correction=False)
        _, temp_ra, temp_dec, _ = xyToRaDecPP(
            [ff_time], [pp_temp.X_res / 2], [pp_temp.Y_res / 2], [1], pp_temp,
            extinction_correction=False)
        ang_dist = np.degrees(
            angularSeparation(
                np.radians(ref_ra[0]),
                np.radians(ref_dec[0]),
                np.radians(temp_ra[0]),
                np.radians(temp_dec[0]),
            )
        )
        ang_dists.append(ang_dist*60)

        # Compute rotation difference
        rot_diff = (platepar.rotationWrtHorizon() - pp_temp.rotationWrtHorizon() + 180)%360 - 180
        rot_angles.append(rot_diff*60)

        # Compute the hour of the FF used for recalibration
        hour_list.append((ff_dt - first_dt).total_seconds()/3600)

        # Add the photometric offset to the list
        photom_offset_list.append(pp_temp.mag_lev)
        photom_offset_std_list.append(pp_temp.mag_lev_stddev)


    # The plots are only informative, so a failure to generate them must never abort the processing of
    #   the night (the astrometry has already been applied and the recalibrated platepars written out)
    if generate_plot:

        try:

            # Generate the name the plots
            plot_name = os.path.basename(ftpdetectinfo_path).replace('FTPdetectinfo_', '').replace('.txt', '')

            ### Plot difference from reference platepar in angular distance from (0, 0) vs rotation ###

            plt.figure(figsize=(6, 5))

            plt.scatter(0, 0, marker='o', edgecolor='k', label='Reference platepar', s=100, c='none', \
                zorder=3)

            plt.scatter(ang_dists, rot_angles, c=hour_list, zorder=3)
            plt.colorbar(label="Hours from first FF file")

            plt.xlabel("Angular distance from reference (arcmin)")
            plt.ylabel("Rotation from reference (arcmin)")

            plt.title("FOV centre drift starting at {:s}".format(first_dt.strftime("%Y/%m/%d %H:%M:%S")))

            plt.grid()
            plt.legend()

            # Scale the aspect ratio so X and Y units are the same but the plot is not too narrow
            plt.axis('scaled')

            # Make the plot square by adjusting the limits to the maximum
            min_lim = min(plt.xlim()[0], plt.ylim()[0])
            max_lim = max(plt.xlim()[1], plt.ylim()[1])
            abs_lim = max_lim - min_lim
            plt.xlim(-0.1*abs_lim, 0.9*abs_lim)
            plt.ylim(min_lim, max_lim)


            plt.tight_layout()

            plt.savefig(os.path.join(dir_path, plot_name + '_calibration_variation.png'), dpi=150)

            # plt.show()

            plt.clf()
            plt.close()

            ### ###

            ### Plot the photometric offset variation ###

            # Skip the plot if there are not enough points (platepars which failed the fit are skipped
            #   above, so fewer points can remain than there are recalibrated platepars)
            if len(dt_list) < 2:

                log.info('Less than 2 photometric offsets available, skipping the photometry plot...')

            else:

                # Sanitize the error bars. Non-finite values break the error bar plotting in older
                #   versions of matplotlib (they raise a StopIteration), so replace them with zeros and
                #   omit the error bars completely if none of the values are usable
                photom_offset_std_arr = np.array(photom_offset_std_list, dtype=np.float64)
                if np.any(np.isfinite(photom_offset_std_arr)):
                    yerr = np.where(np.isfinite(photom_offset_std_arr), photom_offset_std_arr, 0.0)

                else:
                    yerr = None

                plt.figure()

                plt.errorbar(
                    dt_list,
                    photom_offset_list,
                    yerr=yerr,
                    fmt="o",
                    ecolor='lightgray',
                    elinewidth=2,
                    capsize=0,
                    ms=2,
                )

                # Format datetimes
                plt.gca().xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))

                # rotate and align the tick labels so they look better
                plt.gcf().autofmt_xdate()

                plt.xlabel("UTC time")
                plt.ylabel("Photometric offset")

                plt.title("Photometric offset variation")

                plt.grid()

                plt.tight_layout()

                plt.savefig(os.path.join(dir_path, plot_name + '_photometry_variation.png'), dpi=150)

                plt.clf()
                plt.close()

        except Exception as e:

            log.warning('Generating the recalibration plots failed with the message:\n' + repr(e))
            log.debug(repr(traceback.format_exception(*sys.exc_info())))

            # Close any half-built figure so that it doesn't leak into the plots generated later
            plt.close('all')

    ### ###


    return recalibrated_platepars_all, ftpdetectinfo_file_list


def applyRecalibrate(ftpdetectinfo_path, config, generate_plot=True, load_all=False, generate_ufoorbit=True):
    """Recalibrate FF files with detections and apply the recalibrated platepar to those detections.
    Arguments:
        ftpdetectinfo_path: [str] Path to an FTPdetectinfo file.
        config: [Config instance]

    Keyword arguments:
        generate_plot: [bool] Generate the calibration variation plot. True by default.
        load_all: [bool] Load all FTPdetectinfo files in the directory and recalibrate them.
        generate_ufoorbit: [bool] Generate the UFOOrbit file. True by default.

    Return:
        recalibrated_platepars: [dict] A dictionary where the keys are FF file names and values are
            recalibrated platepar instances for every FF file.

    """

    # Extract parent directory
    dir_path = os.path.dirname(ftpdetectinfo_path)

    # Get a list of files in the night folder
    file_list = sorted(os.listdir(dir_path))

    # Find and load the platepar file
    if config.platepar_name in file_list:

        # Load the platepar
        platepar = Platepar.Platepar()
        platepar.read(os.path.join(dir_path, config.platepar_name), use_flat=config.use_flat)

    else:
        log.info('Cannot find the platepar file in the night directory: {}'.format(config.platepar_name))
        sys.exit()

    # Find all CALSTARS files in the given folder
    calstars_file_list = []
    for calstars_file in file_list:
        if ('CALSTARS' in calstars_file) and ('.txt' in calstars_file):
            calstars_file_list.append(calstars_file)

    if not len(calstars_file_list):
        log.info('CALSTARS file could not be found in the given directory!')
        return {}

    # Load all calstars files in the directory
    calstars_list = []
    for calstars_file in calstars_file_list:

        # Load the calstars file
        calstars_list_file, chunk_frames = CALSTARS.readCALSTARS(dir_path, calstars_file)

        # Merge the previously loaded data with the new one
        for ff_name, star_data in calstars_list_file:

            # Check that the FF file hasn't been added already
            if ff_name not in [entry[0] for entry in calstars_list]:
                calstars_list.append([ff_name, star_data])

        log.info('CALSTARS file: ' + calstars_file + ' loaded!')

    # Add the number of frames in the FF stack to the CALSTARS data lislt
    calstars_data = (calstars_list, chunk_frames)

    # Recalibrate and apply astrometry on every FF file with detections individually
    recalibrated_platepars, ftpdetectinfo_file_list = recalibrateIndividualFFsAndApplyAstrometry(
        dir_path, ftpdetectinfo_path, calstars_data, config, platepar, 
        generate_plot=generate_plot, load_all=load_all

    )

    ### Generate the updated UFOorbit file ###
    if generate_ufoorbit:
        log.debug('Generating UFOOrbit file...')
        for ftpdetectinfo_file in ftpdetectinfo_file_list:
            Utils.RMS2UFO.FTPdetectinfo2UFOOrbitInput(
                dir_path, ftpdetectinfo_file, None, platepar_dict=recalibrated_platepars
        )

    ### ###

    return recalibrated_platepars


if __name__ == "__main__":

    # COMMAND LINE ARGUMENTS

    # Init the command line arguments parser
    arg_parser = argparse.ArgumentParser(
        description="Recalibrate the platepar for every FF with detections and apply it the detections, recompute the FTPdetectinfo and UFOOrbit file."
    )

    arg_parser.add_argument('ftpdetectinfo_path', metavar='FTPDETECTINFO_PATH', type=str, 
                            help='Path to the FF file or a directory containing multiple FTPdetectinfo files.'
    )

    arg_parser.add_argument('-c', '--config', nargs=1, metavar='CONFIG_PATH', type=str,
        help="Path to a config file which will be used instead of the default one.",
    )

    arg_parser.add_argument('-r', '--report', action="store_true", 
                            help="""Show the calibration report at the end."""
    )

    arg_parser.add_argument('-a', '--all', action="store_true", 
        help="""Load all FTPdetectinfo and CALSTARS files in the directory and recalibrate them."""
    )

    arg_parser.add_argument('--skipuforbit', action="store_true", 
        help="""Skip the generation of the UFOOrbit file."""
    )

    # Parse the command line arguments
    cml_args = arg_parser.parse_args()

    #########################

    # Find at least one FTPdetectinfo file in the given path (either direct file or a directory)
    ftpdetectinfo_path = cml_args.ftpdetectinfo_path

    try:
        ftpdetectinfo_path = findFTPdetectinfoFile(ftpdetectinfo_path)
    except FileNotFoundError:
        print('No FTPdetectinfo file found in the given path: {}'.format(cml_args.ftpdetectinfo_path))
        sys.exit()

    # Check if the given FTPdetectinfo file exists
    if not os.path.isfile(ftpdetectinfo_path):
        print('No FTPdetectinfo file in: {}'.format(ftpdetectinfo_path))
        sys.exit()

    # Extract parent directory
    dir_path = os.path.dirname(ftpdetectinfo_path)

    # Load the config file
    config = cr.loadConfigFromDirectory(cml_args.config, dir_path)

    # Initialize the logger
    log_manager = LoggingManager()
    log_manager.initLogging(config, 'recalibrate_', safedir=dir_path)

    # Get the logger handle
    log = getLogger("rmslogger", level="INFO")

    # Run the recalibration and recomputation
    applyRecalibrate(ftpdetectinfo_path, config, load_all=cml_args.all, generate_ufoorbit=(not cml_args.skipuforbit))

    # Show the calibration report
    if cml_args.report:

        Utils.CalibrationReport.generateCalibrationReport(config, dir_path, show_graphs=True)
