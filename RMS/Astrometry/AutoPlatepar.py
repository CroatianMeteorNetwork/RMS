"""
Automatic platepar creation from CALSTARS data.

This module provides functionality to automatically create a platepar (plate solution)
from a directory containing CALSTARS data, without requiring GUI interaction.

The main entry point is autoFitPlatepar() which:
1. Loads CALSTARS data from the directory
2. Selects the best frame based on star distribution quality
3. Runs astrometry.net plate solving on that frame
4. Performs iterative NN-based refinement
5. Applies star filtering (photometric outliers, blended stars, high FWHM)
6. Does final fit with user-configurable settings
7. Returns a fitted Platepar object

The output should match exactly what would be obtained by clicking "Auto Fit"
in SkyFit2 on the selected image.
"""

from __future__ import print_function, division, absolute_import

import os

import numpy as np

from RMS.Astrometry.Conversions import date2JD, JD2HourAngle, JD2LST, jd2YearsFromJ2000
from RMS.Astrometry.CyFunctions import refractionScale
from RMS.Astrometry.Conversions import trueRaDec2ApparentAltAz
from RMS.Astrometry.ApplyAstrometry import rotationWrtStandardToPosAngle
from RMS.Astrometry.ApplyAstrometry import xyToRaDecPP
from RMS.Astrometry.AstrometryNet import astrometryNetSolve
from RMS.Astrometry.StarClasses import CatalogStar, PairedStars
from RMS.Astrometry.StarFilters import (filterPhotometricOutliers, filterBlendedStars,
                                         DEFAULT_PHOTOMETRIC_SIGMA, DEFAULT_BLEND_FWHM_MULT)
from RMS.Formats.Platepar import getCatalogStarsImagePositions
from RMS.Formats import CALSTARS, StarCatalog
from RMS.Formats.Platepar import Platepar
from RMS.Formats.FFfile import getMiddleTimeFF, validFFName
from RMS.ExtractStars import extractStarsAndSave
from RMS.Routines.MaskImage import getMaskFile
from RMS.Math import angularSeparation, RMSD


# Default fitting parameters, used when the config file doesn't set the model of the platepar (see
#   platepar_distortion_type in the config file)
DEFAULT_DISTORTION_TYPE = "radial7-odd"
DEFAULT_EQUAL_ASPECT = True
DEFAULT_ASYMMETRY_CORR = True
DEFAULT_DECENTERING_CORR = False
DEFAULT_FORCE_DISTORTION_CENTRE = False
DEFAULT_REFRACTION = True

# Flags of the radial distortion types, in the order they are set
MODEL_FLAGS = ('equal_aspect', 'asymmetry_corr', 'decentering_corr', 'force_distortion_centre')

# Largest distance (px) between a star of the NN fit and a detected star for the FWHM, S/N and saturation of the
#   detection to be given to the pair (the star list of the fit only has the position and the intensity)
NN_PAIR_ASSOC_RADIUS_PX = 3.0


def plateparModel(config, distortion_type=None, equal_aspect=None, asymmetry_corr=None, decentering_corr=None,
                  force_distortion_centre=None):
    """ The model of a platepar fitted from scratch: the given settings, and for the ones which are not given the
        settings of the config file (platepar_distortion_type and the flags after it), or the defaults of this module
        if the config doesn't have them.

    Arguments:
        config: [Config] Configuration, None to use only the given settings and the defaults.

    Keyword arguments:
        distortion_type: [str] Distortion type. None by default, in which case it is taken from the config.
        equal_aspect: [bool] Equal aspect ratio of the radial distortion types. None by default, as above.
        asymmetry_corr: [bool] Asymmetry correction of the radial distortion types. None by default, as above.
        decentering_corr: [bool] Decentering correction of the radial distortion types. None by default, as above.
        force_distortion_centre: [bool] The distortion centre is fixed at the centre of the image. None by default,
            as above.

    Return:
        [dict] The settings by the name of their platepar attribute.
    """

    given = {'distortion_type': distortion_type, 'equal_aspect': equal_aspect, 'asymmetry_corr': asymmetry_corr,
             'decentering_corr': decentering_corr, 'force_distortion_centre': force_distortion_centre}
    defaults = {'distortion_type': DEFAULT_DISTORTION_TYPE, 'equal_aspect': DEFAULT_EQUAL_ASPECT,
                'asymmetry_corr': DEFAULT_ASYMMETRY_CORR, 'decentering_corr': DEFAULT_DECENTERING_CORR,
                'force_distortion_centre': DEFAULT_FORCE_DISTORTION_CENTRE}

    # A setting which is not given comes from the config file (the option is the name with a platepar_ prefix)
    model = {}
    for name, value in given.items():
        if value is None:
            value = getattr(config, 'platepar_' + name, defaults[name])
        model[name] = value

    return model


def applyPlateparModel(platepar, model, reset_params=False):
    """ Set the model of a platepar (see plateparModel): the flags first, each moving the coefficients to its layout,
        then the distortion type.

    Arguments:
        platepar: [Platepar] Platepar, changed in place.
        model: [dict] The settings by the name of their platepar attribute.

    Keyword arguments:
        reset_params: [bool] Reset the distortion coefficients to zero. False by default, in which case the
            coefficients which the new model also has are kept.
    """

    for flag in MODEL_FLAGS:
        platepar.remapCoeffsForFlagChange(flag, model[flag])

    platepar.setDistortionType(model['distortion_type'], reset_params=reset_params)


def scoreFrameDistribution(star_data, img_width, img_height, n_grid=4):
    """
    Score a frame's star distribution based on spatial coverage.

    Divides the image into a grid and scores based on how well stars are
    distributed across the grid cells. A good distribution has stars in
    most cells without excessive clustering.

    Arguments:
        star_data: [ndarray] Star data array with columns [y, x, IntensSum, Ampltd, FWHM, BgLvl, SNR, NSatPx]
        img_width: [int] Image width in pixels
        img_height: [int] Image height in pixels
        n_grid: [int] Number of grid divisions per axis (default 4 = 16 cells)

    Returns:
        score: [float] Distribution score (0-1, higher is better)
        details: [dict] Detailed breakdown of the score components
    """
    if len(star_data) == 0:
        return 0.0, {'n_stars': 0, 'cells_occupied': 0, 'total_cells': n_grid*n_grid}

    star_data = np.array(star_data)
    n_stars = len(star_data)

    # Extract coordinates (CALSTARS format: y in col 0, x in col 1)
    y_coords = star_data[:, 0]
    x_coords = star_data[:, 1]

    # Define grid
    cell_width = img_width / n_grid
    cell_height = img_height / n_grid
    total_cells = n_grid * n_grid

    # Count stars per cell
    cell_x = np.clip((x_coords / cell_width).astype(int), 0, n_grid - 1)
    cell_y = np.clip((y_coords / cell_height).astype(int), 0, n_grid - 1)
    cell_counts = np.zeros((n_grid, n_grid), dtype=int)
    np.add.at(cell_counts, (cell_y, cell_x), 1)

    # Metrics
    cells_occupied = np.sum(cell_counts > 0)
    coverage_fraction = cells_occupied / total_cells

    # Penalize very uneven distribution (high variance in cell counts)
    occupied_counts = cell_counts[cell_counts > 0]
    if len(occupied_counts) > 1:
        cv = np.std(occupied_counts) / np.mean(occupied_counts)
        uniformity_score = 1.0 / (1.0 + cv)
    else:
        uniformity_score = 0.5

    score = 0.7 * coverage_fraction + 0.3 * uniformity_score

    details = {
        'n_stars': n_stars,
        'cells_occupied': cells_occupied,
        'total_cells': total_cells,
        'coverage_fraction': coverage_fraction,
        'uniformity_score': uniformity_score,
        'cell_counts': cell_counts
    }

    return score, details


# The mean S/N of the unsaturated stars of a frame at which the S/N part of its score is full: by the version of the
#   S/N of the CALSTARS file (CALSTARS.readCALSTARSSNRInfo; the S/N against the sky of version 2 is 2-5 times the
#   S/N of the CCD equation of the older files)
SNR_SCORE_FULL = {1: 10.0, 2: 30.0}


def snrScoreFull(dir_path, calstars_file=None):
    """ The mean S/N of a frame at which the S/N part of its score is full, by the version of the S/N of the
        CALSTARS file.

    Arguments:
        dir_path: [str] Directory with the CALSTARS file.

    Keyword arguments:
        calstars_file: [str] Name of the CALSTARS file. None by default: the first one in the directory.

    Return:
        [float] The mean S/N (SNR_SCORE_FULL).
    """

    # The CALSTARS file of the directory
    if calstars_file is None:
        names = sorted(name for name in os.listdir(dir_path) if ('CALSTARS' in name) and name.endswith('.txt'))
        calstars_file = names[0] if names else None

    # Its version, the older one if it can't be read
    info = CALSTARS.readCALSTARSSNRInfo(dir_path, calstars_file) if calstars_file is not None else None
    version = info['version'] if info is not None else 1

    return SNR_SCORE_FULL.get(version, SNR_SCORE_FULL[1])


def scoreFrameQuality(star_data, min_stars=10, max_stars=200, penalty_stars=None, snr_full=SNR_SCORE_FULL[1]):
    """
    Score a frame's star quality based on SNR, saturation, and count.

    Arguments:
        star_data: [ndarray] Star data array with columns [y, x, IntensSum, Ampltd, FWHM, BgLvl, SNR, NSatPx]
        min_stars: [int] Minimum number of stars for a valid frame
        max_stars: [int] Star count at which count_score reaches 1.0

    Keyword arguments:
        penalty_stars: [int or None] Star count above which over-count penalty begins. Defaults to max_stars.
        snr_full: [float] The mean S/N at which the S/N part of the score is full, by the version of the S/N of
            the CALSTARS file (see snrScoreFull). 10 by default (the older S/N).

    Returns:
        score: [float] Quality score (0-1, higher is better)
        details: [dict] Detailed breakdown of the score components
    """
    if len(star_data) == 0:
        return 0.0, {'n_stars': 0, 'valid': False}

    star_data = np.array(star_data)
    n_stars = len(star_data)

    if n_stars < min_stars:
        return 0.0, {'n_stars': n_stars, 'valid': False, 'reason': 'too_few_stars'}

    snr = star_data[:, 6] if star_data.shape[1] > 6 else np.ones(n_stars)
    n_saturated_px = star_data[:, 7] if star_data.shape[1] > 7 else np.zeros(n_stars)

    # Fraction of the stars without saturated pixels (a higher fraction gives a better score)
    non_saturated_count = np.sum(n_saturated_px == 0)
    non_saturated_fraction = non_saturated_count/n_stars

    non_sat_mask = n_saturated_px == 0
    if np.sum(non_sat_mask) > 0:
        mean_snr = np.mean(snr[non_sat_mask])
    else:
        mean_snr = np.mean(snr)

    snr_score = min(mean_snr/snr_full, 1.0)

    if penalty_stars is None:
        penalty_stars = max_stars
    else:
        penalty_stars = max(penalty_stars, max_stars)

    if n_stars <= max_stars:
        if max_stars > min_stars:
            count_score = (n_stars - min_stars)/(max_stars - min_stars)
        else:
            count_score = 1.0
        count_score = max(0, min(1, count_score))
    elif n_stars <= penalty_stars:
        count_score = 1.0
    elif penalty_stars > 0:
        count_score = max(0, 1.0 - (n_stars - penalty_stars)/penalty_stars)
    else:
        count_score = 0.0

    score = 0.4*count_score + 0.4*non_saturated_fraction + 0.2*snr_score

    details = {
        'n_stars': n_stars,
        'valid': True,
        'non_saturated_count': non_saturated_count,
        'non_saturated_fraction': non_saturated_fraction,
        'mean_snr': mean_snr,
        'snr_score': snr_score,
        'count_score': count_score
    }

    return score, details


def selectBestFrame(calstars, img_width, img_height, min_stars=10, max_stars=200, verbose=False,
        snr_full=SNR_SCORE_FULL[1]):
    """
    Select the best frame from CALSTARS data based on star distribution and quality.

    Arguments:
        calstars: [dict] Dictionary mapping FF filenames to star data arrays
        img_width: [int] Image width in pixels
        img_height: [int] Image height in pixels
        min_stars: [int] Minimum number of stars for a valid frame
        max_stars: [int] Star count at which count_score reaches 1.0
        verbose: [bool] Print detailed scoring info
        snr_full: [float] The mean S/N at which the S/N part of the score is full (see snrScoreFull). 10 by
            default (the older S/N).

    Returns:
        best_ff: [str] Filename of the best frame (or None if no valid frames)
        best_score: [float] Score of the best frame
        all_scores: [dict] Dictionary mapping FF filenames to score details
    """
    all_scores = {}

    # Scale the over-count penalty threshold to the dataset so sensitive cameras
    # with naturally dense star fields are not penalized
    star_counts = [len(star_data) for star_data in calstars.values() if len(star_data) >= min_stars]
    if len(star_counts) > 0:
        penalty_stars = max(max_stars, int(2*np.median(star_counts)))
    else:
        penalty_stars = max_stars

    for ff_name, star_data in calstars.items():
        star_data = np.array(star_data)

        dist_score, dist_details = scoreFrameDistribution(star_data, img_width, img_height)
        qual_score, qual_details = scoreFrameQuality(
            star_data, min_stars, max_stars, penalty_stars=penalty_stars, snr_full=snr_full)

        if qual_details.get('valid', False):
            combined_score = 0.5 * dist_score + 0.5 * qual_score
        else:
            combined_score = 0.0

        all_scores[ff_name] = {
            'combined_score': combined_score,
            'distribution_score': dist_score,
            'quality_score': qual_score,
            'distribution_details': dist_details,
            'quality_details': qual_details
        }

        if verbose:
            print("  {:s}: {:.3f} (dist={:.3f}, qual={:.3f}, n_stars={:g})".format(
                ff_name, combined_score, dist_score, qual_score, len(star_data)))

    best_ff = None
    best_score = 0.0

    for ff_name, scores in all_scores.items():
        if scores['combined_score'] > best_score:
            best_score = scores['combined_score']
            best_ff = ff_name

    return best_ff, best_score, all_scores


def frameReferenceTime(ff_name, fps, ff_frames=256):
    """ Compute the reference time of an FF file, i.e. the middle of the frames it contains.

        The star positions in an FF file are averaged over all its frames, so the middle of the FF is
        used as its time everywhere else in the pipeline (e.g. recalibration and SkyFit2).

    Arguments:
        ff_name: [str] FF file name.
        fps: [float] Frames per second.

    Keyword arguments:
        ff_frames: [int] Number of frames in the FF file. 256 by default.

    Return:
        (ff_dt, jd): [tuple]
            - ff_dt: [datetime] Time of the middle of the FF file.
            - jd: [float] Julian date of the middle of the FF file.
    """

    if not ff_frames:
        ff_frames = 256

    ff_dt = getMiddleTimeFF(ff_name, fps, ff_frames=ff_frames, dt_obj=True)
    jd = date2JD(ff_dt.year, ff_dt.month, ff_dt.day, ff_dt.hour, ff_dt.minute, ff_dt.second,
                 ff_dt.microsecond/1000.0)

    return ff_dt, jd


def directoryReferenceJD(dir_path, fps):
    """ Return the Julian date of the first FF file listed in the directory's CALSTARS file or directory.

        Used to apply the star catalog proper motion for the night before the frame is chosen - the
        change of the proper motion over one night is negligible.

    Arguments:
        dir_path: [str] Path to the directory with the FF and CALSTARS files.
        fps: [float] Frames per second.

    Return:
        [float] Julian date, or None if no FF file name could be found.
    """

    file_list = sorted(os.listdir(dir_path))

    # Prefer the FF files listed in the CALSTARS file, as the FF files themselves may not be present
    ff_frames = 256
    ref_fps = fps
    ff_names = []
    for file_name in file_list:
        if ('CALSTARS' in file_name) and file_name.endswith('.txt'):
            calstars_data = CALSTARS.readCALSTARS(dir_path, file_name, return_fps=True)
            if calstars_data:
                calstars_list, ff_frames, calstars_fps = calstars_data
                if (calstars_fps is not None) and (calstars_fps > 0):
                    ref_fps = calstars_fps
                ff_names = sorted(entry[0] for entry in calstars_list)
            break

    # Fall back to the FF files in the directory
    if not ff_names:
        ff_names = [file_name for file_name in file_list if validFFName(file_name)]

    for candidate in ff_names:
        try:
            return frameReferenceTime(candidate, ref_fps, ff_frames=ff_frames)[1]
        except (IndexError, ValueError):
            continue

    return None


def printFitResiduals(paired_stars, platepar, jd, ff_dt):
    """
    Print fit residuals matching SkyFit2's output format.

    Arguments:
        paired_stars: [PairedStars] Paired stars object
        platepar: [Platepar] Fitted platepar
        jd: [float] Julian date
        ff_dt: [datetime] Datetime of the image

    Returns:
        rmsd_img: [float] RMSD in pixels
        rmsd_angular: [float] RMSD in arcmin/arcsec/deg
        angular_error_label: [str] Unit label for angular RMSD
    """
    # Print platepar
    print()
    print(repr(platepar))

    # Print time info
    print()
    print("Image time = {:s} UTC".format(ff_dt.strftime("%Y-%m-%d %H:%M:%S.%f")))
    print("Image JD = {:.8f}".format(jd))
    print("Image LST = {:.8f}".format(JD2LST(jd, platepar.lon)[0]))

    # Get catalog positions for matched stars
    sky_coords = np.array(paired_stars.skyCoords())
    catalog_x, catalog_y, catalog_mag = getCatalogStarsImagePositions(sky_coords, jd, platepar)

    # Print header
    print()
    print('Residuals')
    print('----------')
    print(' No,       Img X,       Img Y, RA cat (deg), Dec cat (deg),    Cat X,    Cat Y, RA img (deg), Dec img (deg), Err amin,  Err px, Direction,  FWHM,    Mag, -2.5*LSP')

    residuals = []
    all_coords = paired_stars.allCoords()

    for star_no, (cat_x, cat_y, cat_coords, paired_star_data) in enumerate(
            zip(catalog_x, catalog_y, sky_coords, all_coords)):

        img_x, img_y, fwhm, sum_intens, snr, saturated = paired_star_data[0]
        ra, dec, mag = cat_coords

        delta_x = cat_x - img_x
        delta_y = cat_y - img_y

        # Compute image residual and angle
        angle = np.arctan2(delta_y, delta_x)
        distance = np.sqrt(delta_x**2 + delta_y**2)

        # Compute RA/Dec from image position (using JD time format)
        _, ra_img, dec_img, _ = xyToRaDecPP(
            [jd], [img_x], [img_y], [1], platepar, extinction_correction=False, jd_time=True
        )
        ra_img = ra_img[0]
        dec_img = dec_img[0]

        # Compute angular distance
        angular_distance = np.degrees(angularSeparation(
            np.radians(ra), np.radians(dec),
            np.radians(ra_img), np.radians(dec_img)
        ))

        residuals.append([img_x, img_y, angle, distance, angular_distance])

        lsp = -2.5*np.log10(sum_intens) if sum_intens and sum_intens > 0 else 0
        fwhm_val = fwhm if fwhm is not None else 0.0
        mag_val = mag if mag is not None else 0.0

        # Print residual line
        print('{:3g}, {:11.6f}, {:11.6f}, {:>12.6f}, {:>+13.6f}, {:8.2f}, {:8.2f}, {:>12.6f}, {:>+13.6f}, {:8.2f}, {:7.2f}, {:+9.1f}, {:5.2f}, {:+6.2f}, {:8.2f}'.format(
            star_no + 1, img_x, img_y, ra, dec, cat_x, cat_y,
            ra_img, dec_img, 60*angular_distance, distance, np.degrees(angle),
            fwhm_val, mag_val, lsp
        ))

    # Compute RMSD errors
    rmsd_angular = 60*RMSD([entry[4] for entry in residuals])
    rmsd_img = RMSD([entry[3] for entry in residuals])

    # Determine appropriate angular unit
    if rmsd_angular > 60:
        rmsd_angular /= 60
        angular_error_label = 'deg'
    elif rmsd_angular > 0.5:
        angular_error_label = 'arcmin'
    else:
        rmsd_angular *= 60
        angular_error_label = 'arcsec'

    print()
    print('RMSD: {:.2f} px, {:.2f} {:s}'.format(rmsd_img, rmsd_angular, angular_error_label))

    return rmsd_img, rmsd_angular, angular_error_label


def autoFitPlatepar(dir_path, config, catalog_stars, platepar_template=None,
                    fov_w_hint=None, ff_name=None, distortion_type=None,
                    equal_aspect=None, asymmetry_corr=None,
                    force_distortion_centre=None,
                    refraction=DEFAULT_REFRACTION,
                    photometric_sigma=DEFAULT_PHOTOMETRIC_SIGMA,
                    fwhm_mult=DEFAULT_BLEND_FWHM_MULT,
                    wide_fov_search=False,
                    final_catalog_stars=None,
                    mask=None, use_flat=False, position_hint=None, stop_logodds=60.0,
                    verbose=True, decentering_corr=None):
    """
    Automatically create a platepar from CALSTARS data in a directory.

    This function replicates the behavior of SkyFit2's "Auto Fit" button:
    1. Loads CALSTARS data from the directory
    2. Selects the best frame based on star distribution (or uses specified frame)
    3. Runs astrometry.net plate solving
    4. Performs NN-based refinement with intermediate settings
    5. Applies star filtering (photometric outliers, blended stars, high FWHM)
    6. Does final fit with user-specified settings
    7. Returns a fitted Platepar

    Arguments:
        dir_path: [str] Path to directory containing CALSTARS file and FF files
        config: [Config] RMS configuration object
        catalog_stars: [ndarray] Star catalog array (RA, Dec, mag, ...)
        platepar_template: [Platepar] Optional template platepar with station location.
                          If None, uses config values.
        fov_w_hint: [float] Optional FOV width hint in degrees. If None, uses config.fov_w.
        ff_name: [str] Optional specific FF filename to use. If None, selects best frame
                 from CALSTARS automatically.

    Keyword arguments (final fit settings, see plateparModel):
        distortion_type: [str] Distortion model for final fit (default: platepar_distortion_type of the config)
        equal_aspect: [bool] Equal aspect ratio constraint (default: platepar_equal_aspect of the config)
        asymmetry_corr: [bool] Asymmetry correction (default: platepar_asymmetry_corr of the config)
        force_distortion_centre: [bool] Force distortion centre to image centre (default:
            platepar_force_distortion_centre of the config)
        decentering_corr: [bool] Decentering correction (default: platepar_decentering_corr of the config). Last
            in the signature, so the positions of the older arguments are unchanged.
        refraction: [bool] Apply refraction correction (default: True)

    Keyword arguments (filtering parameters):
        photometric_sigma: [float] Sigma threshold for photometric outlier removal (default: 2.5)
        fwhm_mult: [float] Multiplier of FWHM for blend detection radius (default: 2.0)

        wide_fov_search: [bool] If True, use a wide FOV search range (2° to 200°) instead of
                         the config-based range. Used as fallback when the tight search fails.
        mask: [MaskStructure] Mask of the camera, None to look for the mask file in dir_path (default).
        use_flat: [bool] The stars were measured on flat fielded images, so the vignetting is already
                  corrected and the vignetting coefficient is 0. False by default.
        position_hint: [tuple] (ra, dec, radius) in degrees: the plate solver only searches within the radius
                       of this pointing (much faster). None by default (the whole sky).
        stop_logodds: [float] The plate solver stops at the first solution with a log odds ratio above this.
                      60 by default.
        verbose: [bool] Print progress information

    Returns:
        platepar: [Platepar] Fitted platepar object, or None if fitting failed
        matched_stars: [list] List of matched star pairs
        best_ff: [str] Filename of the frame used for fitting
    """
    # The model of the final fit: the settings which are not given come from the config file
    model = plateparModel(config, distortion_type=distortion_type, equal_aspect=equal_aspect,
                          asymmetry_corr=asymmetry_corr, decentering_corr=decentering_corr,
                          force_distortion_centre=force_distortion_centre)

    if verbose:
        print("=" * 70)
        print("Auto Platepar Fitting")
        print("=" * 70)
        print("Directory: {:s}".format(dir_path))

    # Find and load CALSTARS file
    calstars_file = None
    ff_frames = 256
    calstars_fps = None
    for f in os.listdir(dir_path):
        if 'CALSTARS' in f and f.endswith('.txt'):
            calstars_file = f
            break

    if calstars_file is None:
        if verbose:
            print("No CALSTARS file found, generating automatically...")

        try:
            calstars_list = extractStarsAndSave(config, dir_path)
        except Exception as e:
            if verbose:
                print("ERROR: Failed to generate CALSTARS file: {:s}".format(str(e)))
            return None, None, None

        if calstars_list is None or len(calstars_list) == 0:
            if verbose:
                print("ERROR: Failed to generate CALSTARS file")
            return None, None, None

    else:
        calstars_list, ff_frames, calstars_fps = CALSTARS.readCALSTARS(
            dir_path, calstars_file, return_fps=True)
    calstars = {ff_file: star_data for ff_file, star_data in calstars_list}

    if verbose:
        if calstars_file is not None:
            print("Loaded CALSTARS: {:s} ({:g} frames)".format(calstars_file, len(calstars)))
        else:
            print("Generated CALSTARS with {:g} frames".format(len(calstars)))

    img_width = config.width
    img_height = config.height

    # Use specified frame or find the best one
    if ff_name is not None:
        # Use the specified frame
        if ff_name not in calstars:
            if verbose:
                print("ERROR: Specified frame '{:s}' not found in CALSTARS".format(ff_name))
            return None, None, None

        best_ff = ff_name
        best_score = None
        all_scores = {}

        if verbose:
            print()
            print("Using specified frame: {:s}".format(best_ff))
            print("  Stars: {:g}".format(len(calstars[best_ff])))
    else:
        # Find the best frame automatically
        if verbose:
            print()
            print("Scoring frames for star distribution...")

        best_ff, best_score, all_scores = selectBestFrame(
            calstars, img_width, img_height,
            min_stars=10, max_stars=200,
            verbose=verbose, snr_full=snrScoreFull(dir_path, calstars_file)
        )

        if best_ff is None:
            if verbose:
                print("ERROR: No valid frames found in CALSTARS")
            return None, None, None

        if verbose:
            print()
            print("Best frame: {:s} (score={:.3f})".format(best_ff, best_score))
            details = all_scores[best_ff]
            print("  Stars: {:g}, Coverage: {:.1f}%, Non-saturated: {:.1f}%".format(
                details['quality_details']['n_stars'],
                details['distribution_details']['coverage_fraction'] * 100,
                details['quality_details']['non_saturated_fraction'] * 100
            ))

    # Get star data for best frame
    star_data = np.array(calstars[best_ff])

    # Create or copy platepar
    if platepar_template is not None:
        platepar = Platepar()
        platepar.lat = platepar_template.lat
        platepar.lon = platepar_template.lon
        platepar.elev = platepar_template.elev
        platepar.X_res = platepar_template.X_res
        platepar.Y_res = platepar_template.Y_res
        platepar.station_code = platepar_template.station_code
    else:
        platepar = Platepar()
        platepar.lat = config.latitude
        platepar.lon = config.longitude
        platepar.elev = config.elevation
        platepar.X_res = config.width
        platepar.Y_res = config.height
        platepar.station_code = config.stationID

    # Initialize the vignetting coefficient: 0 for flat fielded images, otherwise the resolution-scaled default
    platepar.addVignettingCoeff(use_flat=use_flat)

    # Get time of the middle of the FF file (the FF file name only gives the time of its first frame).
    #   Prefer the FPS recorded in the CALSTARS header over config.fps when available
    ref_fps = calstars_fps if (calstars_fps is not None) and (calstars_fps > 0) else config.fps
    ff_dt, jd = frameReferenceTime(best_ff, ref_fps, ff_frames=ff_frames)

    platepar.JD = jd
    platepar.Ho = JD2HourAngle(jd)

    # FOV hint
    if fov_w_hint is None:
        fov_w_hint = config.fov_w

    # Construct FOV width estimate
    if wide_fov_search:
        # Wide search range covers all common lens types (2° telephoto to 200° fisheye)
        fov_w_range = [2, max(200, 1.5 * fov_w_hint)]
    else:
        # Tight search range based on config (0.75x to 1.5x)
        fov_w_range = [0.75 * fov_w_hint, 1.5 * fov_w_hint]

    # Load the mask from the directory if it is not given
    if mask is None:
        mask = getMaskFile(dir_path, config)

    # Extract star coordinates (CALSTARS format: y, x, ...)
    y_data = star_data[:, 0]
    x_data = star_data[:, 1]
    input_intensities = star_data[:, 2] if star_data.shape[1] > 2 else None
    input_fwhm = star_data[:, 4] if star_data.shape[1] > 4 else np.zeros(len(x_data))
    input_snr = star_data[:, 6] if star_data.shape[1] > 6 else np.ones(len(x_data))
    input_saturated = star_data[:, 7] if star_data.shape[1] > 7 else np.zeros(len(x_data))

    if verbose:
        print()
        search_mode = "wide" if wide_fov_search else "tight"
        print("Running astrometry.net plate solving ({:s} FOV search)...".format(search_mode))
        print("  Stars: {:g}".format(len(x_data)))
        print("  FOV range: {:.1f} - {:.1f} deg".format(fov_w_range[0], fov_w_range[1]))

    # Call astrometry.net
    solution = astrometryNetSolve(
        x_data=x_data, y_data=y_data,
        fov_w_range=fov_w_range,
        fov_w_hint=fov_w_hint,
        mask=mask,
        x_center=platepar.X_res / 2,
        y_center=platepar.Y_res / 2,
        lat=platepar.lat,
        lon=platepar.lon,
        jd=jd,
        input_intensities=input_intensities,
        position_hint=position_hint,
        stop_logodds=stop_logodds,
        verbose=verbose
    )

    if solution is None:
        # If tight FOV search failed, try wide search as fallback
        if not wide_fov_search:
            if verbose:
                print("Tight FOV search failed, trying wide FOV search...")
            return autoFitPlatepar(
                dir_path, config, catalog_stars, platepar_template=platepar_template,
                fov_w_hint=fov_w_hint, ff_name=best_ff,
                refraction=refraction,
                photometric_sigma=photometric_sigma,
                fwhm_mult=fwhm_mult,
                wide_fov_search=True,
                final_catalog_stars=final_catalog_stars,
                mask=mask, use_flat=use_flat, position_hint=position_hint, stop_logodds=stop_logodds,
                verbose=verbose,
                **model
            )

        if verbose:
            print("ERROR: Astrometry.net failed to find a solution")
        return None, [], best_ff

    # Extract solution
    ra, dec, rot_standard, scale, fov_w, fov_h, matched_star_data, solution_info = solution

    if verbose:
        print()
        print("Astrometry.net solution:")
        print("  RA = {:.2f} deg".format(ra))
        print("  Dec = {:.2f} deg".format(dec))
        print("  Scale = {:.3f} arcmin/px".format(60 / scale))
        print("  FOV = {:.2f} x {:.2f} deg".format(fov_w, fov_h))

    # Apply solution to platepar
    platepar.F_scale = scale

    # Compute azimuth and altitude from RA/Dec
    azim, alt = trueRaDec2ApparentAltAz(ra, dec, jd, platepar.lat, platepar.lon, \
        refraction=platepar.refraction, refraction_scale=refractionScale(platepar.elev))
    platepar.az_centre = azim
    platepar.alt_centre = alt

    platepar.updateRefRADec(skip_rot_update=True)
    platepar.pos_angle_ref = rotationWrtStandardToPosAngle(platepar, rot_standard)

    # Set INTERMEDIATE fitting parameters (matching SkyFit2)
    # These are used for NN refinement, NOT the final fit
    platepar.refraction = True
    platepar.equal_aspect = True
    platepar.asymmetry_corr = False
    platepar.decentering_corr = False
    platepar.force_distortion_centre = False
    platepar.setDistortionType("radial5-odd", reset_params=True)

    if verbose:
        print()
        print("Performing NN-based refinement...")

    # Prepare detected stars array
    img_stars_arr = np.column_stack([x_data, y_data,
                                     input_intensities if input_intensities is not None else np.ones(len(x_data))])

    try:
        # Fit using NN cost function (intermediate fit)
        result = platepar.fitAstrometry(
            jd, img_stars_arr, catalog_stars,
            first_platepar_fit=True,
            use_nn_cost=True,
            final_catalog_stars=final_catalog_stars,
            fit_by='AutoPlatepar'
        )

        if verbose:
            print("  NN fit complete")
            print("  RA = {:.2f} deg, Dec = {:.2f} deg, Scale = {:.3f} arcmin/px".format(
                platepar.RA_d, platepar.dec_d, 60 / platepar.F_scale))

    except Exception as e:
        if verbose:
            print("ERROR: NN fitting failed: {:s}".format(str(e)))
        return None, [], best_ff

    # Build paired_stars from NN fit results
    paired_stars = PairedStars()

    if hasattr(platepar, 'star_list') and platepar.star_list:
        for entry in platepar.star_list:
            # star_list format: [jd, x, y, intensity, ra, dec, mag]
            _, img_x, img_y, intensity, cat_ra, cat_dec, cat_mag = entry
            sky_obj = CatalogStar(cat_ra, cat_dec, cat_mag)

            # Find closest finite detected star to get FWHM, SNR, saturation
            fwhm, snr, saturated = 2.5, 1.0, False
            if len(x_data) > 0:
                distances = np.sqrt((x_data - img_x)**2 + (y_data - img_y)**2)
                finite_dist = np.where(np.isfinite(distances), distances, np.inf)
                closest_idx = int(np.argmin(finite_dist))
                if finite_dist[closest_idx] < NN_PAIR_ASSOC_RADIUS_PX:
                    fwhm = input_fwhm[closest_idx]
                    snr = input_snr[closest_idx]
                    saturated = input_saturated[closest_idx] > 0

            paired_stars.addPair(img_x, img_y, fwhm, intensity, sky_obj, snr=snr, saturated=saturated)

        if verbose:
            print("  Matched pairs: {:g}".format(len(paired_stars)))

    # Check if we have enough stars for final fit
    if len(paired_stars) < 10:
        if verbose:
            print("ERROR: Not enough matched stars for final fit ({:g} < 10)".format(len(paired_stars)))
        return None, [], best_ff

    # Apply star filtering (matching SkyFit2)
    if verbose:
        print()
        print("Filtering stars...")

    if len(paired_stars) >= 15:
        paired_stars, removed = filterPhotometricOutliers(
            paired_stars, platepar, jd, sigma_threshold=photometric_sigma, verbose=verbose)

    if len(paired_stars) >= 15:
        paired_stars, removed = filterBlendedStars(
            paired_stars, catalog_stars, platepar, jd, config.catalog_mag_limit,
            fwhm_mult=fwhm_mult, verbose=verbose)

    if verbose:
        print("  Stars after filtering: {:g}".format(len(paired_stars)))

    # Check again after filtering
    if len(paired_stars) < 10:
        if verbose:
            print("ERROR: Not enough stars after filtering ({:g} < 10)".format(len(paired_stars)))
        return None, [], best_ff

    # Apply USER's settings for final fit
    if verbose:
        print()
        print("Final fit with user settings...")
        print("  distortion_type: {:s}".format(model['distortion_type']))
        for flag in MODEL_FLAGS:
            print("  {:s}: {:s}".format(flag, str(model[flag])))
        print("  refraction: {:s}".format(str(refraction)))

    # The model of the final fit, the coefficients moved to its layout
    applyPlateparModel(platepar, model)
    platepar.refraction = refraction

    # Extract coordinates for final fit
    img_coords = np.array(paired_stars.imageCoords())
    sky_coords = np.array(paired_stars.skyCoords())

    # Do the final fit
    try:
        platepar.fitAstrometry(jd, img_coords, sky_coords, first_platepar_fit=True, fit_by='AutoPlatepar')
    except Exception as e:
        if verbose:
            print("ERROR: Final fit failed: {:s}".format(str(e)))
        return None, [], best_ff

    if verbose:
        # Print full residuals report (matching SkyFit2 output)
        try:
            printFitResiduals(paired_stars, platepar, jd, ff_dt)
        except Exception as e:
            print("WARNING: Could not print residuals: {:s}".format(str(e)))
            print()
            print("Final platepar:")
            print("  RA = {:.4f} deg".format(platepar.RA_d))
            print("  Dec = {:.4f} deg".format(platepar.dec_d))
            print("  Scale = {:.4f} arcmin/px".format(60 / platepar.F_scale))
            print("  Matched stars: {:g}".format(len(paired_stars)))

    return platepar, paired_stars, best_ff


def loadCatalogStars(config, lim_mag, jd=None):
    """
    Load star catalog for plate solving.

    Arguments:
        config: [Config] RMS configuration object
        lim_mag: [float] Limiting magnitude
        jd: [float] Julian date for proper motion correction (optional)

    Returns:
        catalog_stars: [ndarray] Star catalog array
    """
    star_catalog_path = config.star_catalog_path
    if not os.path.isdir(star_catalog_path):
        star_catalog_path = os.path.join(config.rms_root_dir, 'Catalogs')

    if jd is not None:
        years_from_J2000 = jd2YearsFromJ2000(jd)
    else:
        years_from_J2000 = 0.0

    catalog_results = StarCatalog.readStarCatalog(
        star_catalog_path, config.star_catalog_file,
        lim_mag=lim_mag, mag_band_ratios=config.star_catalog_band_ratios,
        years_from_J2000=years_from_J2000
    )

    if catalog_results is None:
        return None

    catalog_stars, _, _ = catalog_results
    return catalog_stars


if __name__ == "__main__":
    import argparse
    import RMS.ConfigReader as cr

    parser = argparse.ArgumentParser(description="Auto-fit platepar from CALSTARS data")
    parser.add_argument("dir_path", help="Path to directory with CALSTARS file")
    parser.add_argument("-c", "--config", nargs=1, metavar='CONFIG_PATH', type=str, help="Path to config file", default=None)

    # Fitting parameters: the model of the platepar is taken from the config file (platepar_distortion_type and the
    #   flags after it) unless these options set it
    parser.add_argument("--distortion", default=None,
                        help="Distortion type (default: platepar_distortion_type of the config file)")
    for flag, name, on_text, off_text in (
            ('equal_aspect', 'equal-aspect', 'Enable the equal aspect ratio constraint',
             'Disable the equal aspect ratio constraint'),
            ('asymmetry_corr', 'asymmetry-corr', 'Enable the asymmetry correction', 'Disable the asymmetry correction'),
            ('decentering_corr', 'decentering-corr', 'Enable the decentering correction',
             'Disable the decentering correction'),
            ('force_distortion_centre', 'force-distortion-centre', 'Force the distortion centre to the image centre',
             'Fit the distortion centre')):
        parser.add_argument("--" + name, dest=flag, action="store_const", const=True, default=None,
                            help="{:s} (default: platepar_{:s} of the config file)".format(on_text, flag))
        parser.add_argument("--no-" + name, dest=flag, action="store_const", const=False, help=off_text)
    parser.add_argument("--no-refraction", action="store_true",
                        help="Disable refraction correction (default: enabled)")

    # Filtering parameters
    parser.add_argument("--photom-sigma", type=float, default=DEFAULT_PHOTOMETRIC_SIGMA,
                        help="Photometric outlier sigma threshold (default: {:.1f})".format(DEFAULT_PHOTOMETRIC_SIGMA))
    parser.add_argument("--fwhm-mult", type=float, default=DEFAULT_BLEND_FWHM_MULT,
                        help="FWHM multiplier for blend detection radius (default: {:.1f})".format(DEFAULT_BLEND_FWHM_MULT))

    parser.add_argument("-o", "--output", help="Output platepar filename", default="platepar_auto.cal")

    args = parser.parse_args()

    # Load config
    config = cr.loadConfigFromDirectory(args.config if args.config is not None else '.', args.dir_path)

    # Load star catalog with proper motion applied to the date of the data
    catalog_stars = loadCatalogStars(config, config.catalog_mag_limit,
                                     jd=directoryReferenceJD(args.dir_path, config.fps))

    if catalog_stars is None:
        print("ERROR: Could not load star catalog")
        exit(1)

    print("Loaded star catalog: {:g} stars".format(len(catalog_stars)))

    # Run auto-fit
    platepar, matched_stars, best_ff = autoFitPlatepar(
        args.dir_path, config, catalog_stars,
        distortion_type=args.distortion,
        equal_aspect=args.equal_aspect,
        asymmetry_corr=args.asymmetry_corr,
        decentering_corr=args.decentering_corr,
        force_distortion_centre=args.force_distortion_centre,
        refraction=not args.no_refraction,
        photometric_sigma=args.photom_sigma,
        fwhm_mult=args.fwhm_mult,
        verbose=True
    )

    if platepar is not None:
        print()
        print("=" * 70)
        print("SUCCESS: Platepar created")
        print("=" * 70)

        output_path = os.path.join(args.dir_path, args.output)
        platepar.write(output_path)
        print("Saved to: {:s}".format(output_path))
    else:
        print()
        print("FAILED: Could not create platepar")
        exit(1)
