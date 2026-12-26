""" Joint fit of the lens distortion of a camera on the stars of many nights.

The platepar of a single night is fitted on the stars of that night alone, so the distortion is constrained only
where that night had stars and only as well as that night's stars measure it. The distortion of the lens doesn't
change between nights, but the pointing does: the camera drifts, is moved and is refocused over weeks and months.
Here one distortion is fitted on the stars of many chunks of many nights, while the pointing (and the scale) of
every chunk is fitted separately. The two are fitted in turn:

    1. Every chunk is recalibrated with the current distortion, as the processing does (only the pointing is
       refitted: ApplyRecalibrate.recalibrateSingleFF), and its stars are matched to the catalog.
    2. The distortion is fitted on the matched stars of all chunks together (Platepar.fitAstrometry). Each star is
       first moved into the image of a reference chunk (the one in the middle of the time span): by the change of
       the sidereal time between the two chunks, and by the difference between the pointing of its own chunk and
       of the reference chunk.

The recalibration of every chunk starts from the pointing of the platepar in the directory of its night (if there
is one, otherwise from the starting platepar), carried over to the current distortion (transferPointing). Every
N-th night can be held out of the fit, to check the fitted distortion on stars it wasn't fitted on.

The model of the fitted distortion is that of the starting platepar unless another one is asked for: another
distortion type, and for the radial types the decentering correction (Platepar.decentering_corr) switched on or
off. The model is applied to the platepar of the reference chunk before every fit of the distortion, as RMS sets a
model (AutoPlatepar.applyPlateparModel): the decentering flag first (Platepar.remapCoeffsForFlagChange, which adds
its coefficients as zeros or drops them, keeping the others), then the type. Another type is fitted from no
distortion, with the decentering correction if it is asked for (or if the starting platepar has it and the new type
is radial). The decentering correction applies only to the radial types.

The stars are those of the CALSTARS files, which RMS measures on dark-subtracted and flat-fielded images (if the
flat is used, see use_flat in the config). The photometry of the starting platepar (including its vignetting
coefficient) is kept as it is, it isn't fitted here.

Stars brighter than a catalog magnitude can be left out of the fit and of its residuals (bright_mag, by default
auto_calibration_bright_star_mag of the config): on some sensors the centroids of bright stars are shifted along the
rows, which would bend the fitted distortion. They are still used in the recalibration of the pointing of every
chunk, as in the processing, where they are a small share of the stars.
"""

from __future__ import print_function, division, absolute_import

import argparse
import copy
import logging
import multiprocessing
import numbers
import os
import signal
import sys

import numpy as np
import scipy.optimize
from scipy.spatial import cKDTree

from RMS.Astrometry.ApplyAstrometry import getFOVSelectionRadius, raDecToXYPP, xyToRaDecPP
from RMS.Astrometry.ApplyRecalibrate import recalibrateSingleFF
from RMS.Astrometry.AutoPlatepar import loadCatalogStars
from RMS.Astrometry.Conversions import date2JD, jd2Date, JD2LST
from RMS.Astrometry.CyFunctions import subsetCatalog
from RMS.Formats import CALSTARS
from RMS.Formats.FFfile import getMiddleTimeFF
from RMS.Formats.Platepar import Platepar, PointingOffsets, normalFitRecord
from RMS.Logger import getLogger
from RMS.Math import angularSeparation
from RMS.Misc import exitIfParentGone, setParentDeathSignal


log = getLogger("rmslogger")


# Columns of the stars of a chunk (rows of a CALSTARS file)
STAR_Y, STAR_X, STAR_INTENSITY, STAR_AMPLITUDE, STAR_FWHM, STAR_BACKGROUND, STAR_SNR, STAR_SATURATED = range(8)

# The parameters of a platepar which describe where the camera looks (the pointing, its reference time, its
#   rotation and the scale, which changes slightly with focus), as opposed to the distortion of the lens
POINTING_PARAMETERS = ('RA_d', 'dec_d', 'JD', 'Ho', 'UT_corr', 'pos_angle_ref', 'rotation_from_horiz', 'az_centre',
                       'alt_centre', 'F_scale')

# The parameters of the photometry, which are kept from the starting platepar
PHOTOMETRY_PARAMETERS = ('mag_lev', 'mag_lev_stddev', 'vignetting_coeff', 'vignetting_fixed', 'extinction_scale')

# The pointing is carried over to another distortion on a grid of this many points along each axis, this far (px)
#   from the edges of the image. If the two platepars still differ by more than TRANSFER_MAX_RMS (px rms) on the
#   grid, they don't describe the same camera (or one of them is broken) and the pointing isn't carried over
TRANSFER_GRID = 15
TRANSFER_MARGIN = 12
TRANSFER_MAX_RMS = 1.0

# With a mask only the grid points which aren't masked are used, if there are at least this many of them
TRANSFER_MIN_POINTS = 10

# Catalog stars are matched only within this distance (px) from the edges of the image, and only if no other
#   catalog star is within this many match radii (a blended pair has no clean position)
MATCH_EDGE_MARGIN = 5
ISOLATION_RADII = 3

# Default match radius (px) for an image of 1280x720 px, scaled up with the image diagonal for larger images
MATCH_RADIUS = 1.0

# A chunk is used in the fit of the distortion only with at least this many matched stars
MIN_CHUNK_STARS = 15

# Minimum S/N of the stars of the fit, on the scale of the CALSTARS files with the S/N against the sky (version 2,
#   CALSTARS.readCALSTARSSNRInfo). 15 keeps the stars whose positions are good to about 0.05-0.07 px
SNR_MIN = 15.0

# Minimum S/N of the stars of the older CALSTARS files, whose S/N (the CCD equation on the counts of the average)
#   is several times lower
SNR_MIN_V1 = 10.0

# The stars of the fit are spread over the image: at most an equal number of stars in every cell of a grid of
#   this many cells along each axis
FIT_GRID = 16

# Only the stars which, moved to the reference chunk, are within this factor of the distance from the centre to the
#   corners of the image are fitted (the reverse polynomial folds stars far outside the image back into it)
FIT_FOV_FACTOR = 1.1

# The corners of the image are its outer share along both axes, and the radial profile of the residuals has this
#   many rings of equal width out to the corners
CORNER_SHARE = 0.15
RADIAL_BINS = 6
ZONE_GRID = 3
CORNER_NAMES = ('TL', 'TR', 'BL', 'BR')

# A warning is given if the residuals of the final distortion are larger than those of the best iteration by more
#   than this share
WORSE_SHARE = 0.02

# A chunk whose median residual is more than this many times the median of the chunks (a drifting cloud, dew, a
#   chunk recalibrated to a wrong pointing) is left out of the next fit of the distortion, and so is a night whose
#   median residual is more than this many times the median of the nights (with at least 3 nights)
OUTLIER_CHUNK_FACTOR = 3.0
OUTLIER_NIGHT_FACTOR = 2.0

# The quality control of the fit (see qualityControl). It accepts the fit only if all of its checks are met:
#   - enough data: chunks recalibrated in the fit, held-out chunks, and stars of the fit in every zone of the grid
#       and in every corner which isn't mostly masked (and the hours of clear sky and their span if asked for);
#   - better on the held-out stars: their median and rms residual no larger than with the starting platepars (by
#       at most a share), the mean residual of no zone or corner larger by more than a fraction of a pixel, and the
#       largest mean residual of the zones and corners not larger;
#   - the astrometric judgement of the automatic calibration (AutoCalibration.judgeAstrometry) is good on the
#       held-out chunks (the fit keeps the photometry of its start, which is judged and refitted separately);
#   - converged: the mapping of the image changed by less than a fraction of a pixel (rms) in the last fit, and
#       few chunks were left out as outliers;
#   - a sane model: where the image isn't masked, the mapping changed from the starting platepar's by less than a
#       share of the image diagonal (22 px on a 720p image: a platepar made with a few stars near the centre can be
#       that far off in the corners), it doesn't fold over anywhere in the image, and its forward and reverse
#       directions agree, or at least not worse than those of the starting platepar (up to a few pixels).
QC_DEFAULTS = {
    'min_chunks': 20,
    'min_held_chunks': 5,
    'min_zone_stars': 10,
    'min_hours': None,
    'min_span_hours': None,
    'max_worse_share': 0.02,
    'max_zone_worse_px': 0.1,
    'max_worst_zone_worse_px': 0.02,
    'judge': True,
    'judge_chunks': 12,
    'judge_min_chunks': 8,
    'max_change_px': 0.05,
    'max_outlier_share': 0.1,
    'max_model_change_diag': 0.015,
    'max_roundtrip_px': 0.5,
    'max_start_roundtrip_px': 5.0,
}

# The mapping of a fit is compared with the one of the starting platepar, and its two directions with each other,
#   within this share of the distance from the centre to the corners. In the outermost corners, where there are few
#   stars, the two directions disagree by a pixel or more also for good platepars, and a first platepar from a few
#   images can be tens of pixels off. The residuals of the stars are checked in the corners too.
MODEL_CHECK_RADIUS = 0.9



def readPlatepar(path, use_flat):
    """ Read a platepar as the processing reads it, and check that it describes an image.

    Arguments:
        path: [str] Path of the platepar.
        use_flat: [bool] Whether the images are flat fielded (then a platepar without a vignetting coefficient gets
            none, see Platepar.addVignettingCoeff).

    Return:
        [Platepar] The platepar, None if the file doesn't exist, can't be read, or has no positive scale and image
            size.
    """

    if (path is None) or (not os.path.isfile(path)):
        return None

    # A file which can't be parsed as a platepar is none
    platepar = Platepar()
    try:
        if platepar.read(path, use_flat=use_flat) is False:
            return None

    except Exception as e:
        log.warning("The platepar {:s} can't be read: {:s}".format(path, repr(e)))
        return None

    # A platepar without a positive scale or image size maps nothing
    valid = [platepar.F_scale, platepar.X_res, platepar.Y_res]
    if not all(np.isfinite(value) and (value > 0) for value in valid):
        log.warning("The platepar {:s} has no positive scale and image size".format(path))
        return None

    return platepar


def _comparisonGrid(width, height, n_grid, margin, usable_px=None):
    """ The image points on which two platepars of a camera are compared: a grid over the image without its masked
        part. A platepar has no stars behind the mask, where it only extrapolates, so two good platepars can
        differ there by many pixels.

    Arguments:
        width: [int] Image width (px).
        height: [int] Image height (px).
        n_grid: [int] Number of grid points along each axis.
        margin: [float] Distance of the grid from the edges of the image (px).

    Keyword arguments:
        usable_px: [ndarray] Boolean image of the pixels which aren't masked (AutoCalibration._usableArea). None by
            default (no mask).

    Return:
        (x, y): [tuple] Image positions of the points (px).
    """

    x, y = np.meshgrid(np.linspace(margin, width - margin, n_grid), np.linspace(margin, height - margin, n_grid))
    x, y = x.ravel(), y.ravel()

    # The points which aren't masked, or the whole grid if almost everything is masked
    if usable_px is not None:
        is_open = usable_px[y.astype(int), x.astype(int)]
        if np.count_nonzero(is_open) >= TRANSFER_MIN_POINTS:
            x, y = x[is_open], y[is_open]

    return x, y


def transferPointing(platepar, pointing_platepar, n_grid=TRANSFER_GRID, margin=TRANSFER_MARGIN,
                     max_rms=TRANSFER_MAX_RMS, usable_px=None):
    """ Carry the pointing of a platepar over to the distortion of another platepar of the same camera.

        Copying the pointing parameters is not enough: every distortion model has its own centre and offset terms,
        so the same pointing angles with another distortion put the stars pixels away. After the copy, the
        reference RA, Dec, position angle and scale are fitted by least squares, so that the platepar puts the sky
        positions of a grid of image points at the same image positions as the pointing platepar does at its
        reference time. Both directions are those from the sky to the image (which the recalibration and the
        matching of the stars use), so a platepar carried over to itself doesn't change. The record of the
        pointing fit (Platepar.fit_record) is carried over with the pointing.

    Arguments:
        platepar: [Platepar] Platepar with the distortion to keep (it is not changed).
        pointing_platepar: [Platepar] Platepar whose pointing is carried over.

    Keyword arguments:
        n_grid: [int] Number of grid points along each axis. TRANSFER_GRID by default.
        margin: [float] Distance of the grid from the edges of the image (px). TRANSFER_MARGIN by default.
        max_rms: [float] Largest rms difference of the two platepars on the grid (px) after the fit; a larger one
            raises a ValueError. TRANSFER_MAX_RMS by default, None not to check it.
        usable_px: [ndarray] Boolean image of the pixels which aren't masked (AutoCalibration._usableArea). The
            masked points of the grid are left out. None by default (no mask).

    Return:
        (platepar, rms): [tuple] The platepar with the pointing carried over, and the rms distance (px) between
            the image positions of the grid's sky positions with the two platepars, which shows how different the
            two distortions are.
    """

    # Both platepars need a positive scale, which is fitted only within a factor of 2 of the pointing platepar's
    for pp in (platepar, pointing_platepar):
        if not (np.isfinite(pp.F_scale) and (pp.F_scale > 0)):
            raise ValueError("A platepar without a positive scale ({:.3f}) can't be used".format(pp.F_scale))

    # The distortion of the platepar with the pointing parameters of the pointing platepar
    transferred = copy.deepcopy(platepar)
    for name in POINTING_PARAMETERS:
        if hasattr(pointing_platepar, name):
            setattr(transferred, name, copy.deepcopy(getattr(pointing_platepar, name)))

    # Sky positions over the whole image: those of a grid of image points with the pointing platepar at its
    #   reference time, and their image positions with it
    jd = pointing_platepar.JD
    grid_x, grid_y = _comparisonGrid(platepar.X_res, platepar.Y_res, n_grid, margin, usable_px=usable_px)
    _, ra, dec, _ = xyToRaDecPP(len(grid_x)*[jd], grid_x, grid_y, len(grid_x)*[1], pointing_platepar,
                                extinction_correction=False, jd_time=True)
    ra, dec = np.array(ra), np.array(dec)
    x_pointing, y_pointing = raDecToXYPP(ra, dec, jd, pointing_platepar)

    # The pointing and the scale are fitted as offsets (px) from those of the pointing platepar (see
    #   PointingOffsets), which move the stars by the same amount in the same direction on the image wherever
    #   the camera points
    pointing = PointingOffsets(transferred)

    def _residuals(offsets):
        """ Distances (px) between the image positions of the sky positions with the two platepars.

        Arguments:
            offsets: [list] Offsets (dx, dy, droll, dscale) of the pointing and the scale of the platepar (px).

        Return:
            [ndarray] Differences along x, then along y (px).
        """

        pointing.apply(transferred, offsets)
        x, y = raDecToXYPP(ra, dec, jd, transferred)

        return np.concatenate([x - x_pointing, y - y_pointing])

    # Fit the pointing, with steps of about a pixel in all offsets and the scale kept within a factor of 2
    lower = [-np.inf, -np.inf, -np.inf, pointing.fromScale(0.5*transferred.F_scale)]
    upper = [np.inf, np.inf, np.inf, pointing.fromScale(2.0*transferred.F_scale)]
    fit = scipy.optimize.least_squares(_residuals, np.zeros(4), bounds=(lower, upper))
    residuals = _residuals(fit.x)
    rms = float(np.sqrt(np.mean(residuals**2)))

    # Two platepars which still differ a lot don't describe the same camera
    if (not np.isfinite(rms)) or ((max_rms is not None) and (rms > max_rms)):
        raise ValueError("The pointing can't be carried over: the platepars differ by {:.2f} px rms (more than "
                         "{:.2f} px) after the fit".format(rms, max_rms if max_rms is not None else np.inf))

    # The reference alt/az and the rotation from the horizon follow the fitted pointing
    transferred.updateRefAltAz()

    # The pointing is the one of the pointing platepar fitted to another distortion, so the record of its fit
    #   (and so its astrometric model) comes along
    transferred.fit_record = normalFitRecord(getattr(transferred, 'fit_record', None))
    transferred.fit_record['pointing'] = copy.deepcopy(
        normalFitRecord(getattr(pointing_platepar, 'fit_record', None))['pointing'])

    return transferred, rms


def _radiusShare(x, y, platepar):
    """ Distance of image positions from the centre of the image as a share of the distance to the corners.

    Arguments:
        x: [ndarray] Image X coordinates (px).
        y: [ndarray] Image Y coordinates (px).
        platepar: [Platepar] Platepar with the size of the image.

    Return:
        [ndarray] 0 in the centre, 1 in the corners.
    """

    return np.hypot(x - platepar.X_res/2.0, y - platepar.Y_res/2.0)/np.hypot(platepar.X_res/2.0, platepar.Y_res/2.0)


def mappingDifference(platepar, other, n_grid=TRANSFER_GRID, margin=TRANSFER_MARGIN, usable_px=None,
                      max_radius=None):
    """ How differently two platepars of the same camera map the image apart from the pointing: the pointing of the
        other platepar is carried over to the first one (transferPointing), and the image positions of the sky
        positions of a grid with the two are compared.

    Arguments:
        platepar: [Platepar] Platepar.
        other: [Platepar] Other platepar.

    Keyword arguments:
        n_grid: [int] Number of grid points along each axis. TRANSFER_GRID by default.
        margin: [float] Distance of the grid from the edges of the image (px). TRANSFER_MARGIN by default.
        usable_px: [ndarray] Boolean image of the pixels which aren't masked (AutoCalibration._usableArea). The
            masked points of the grid are left out. None by default (no mask).
        max_radius: [float] The points farther from the centre than this share of the distance to the corners are
            left out of the comparison, if any point is nearer (the pointing is carried over with all of them).
            None by default (all points).

    Return:
        (rms, max): [tuple] The rms and the largest distance (px) between the image positions.
    """

    transferred, _ = transferPointing(platepar, other, n_grid=n_grid, margin=margin, max_rms=None, usable_px=usable_px)

    # The sky positions of a grid with the other platepar, and their image positions with both
    jd = other.JD
    grid_x, grid_y = _comparisonGrid(other.X_res, other.Y_res, n_grid, margin, usable_px=usable_px)

    # Without the outermost corners if asked for
    if max_radius is not None:
        inner = _radiusShare(grid_x, grid_y, other) <= max_radius
        if np.any(inner):
            grid_x, grid_y = grid_x[inner], grid_y[inner]

    _, ra, dec, _ = xyToRaDecPP(len(grid_x)*[jd], grid_x, grid_y, len(grid_x)*[1], other,
                                extinction_correction=False, jd_time=True)
    ra, dec = np.array(ra), np.array(dec)
    x_other, y_other = raDecToXYPP(ra, dec, jd, other)
    x, y = raDecToXYPP(ra, dec, jd, transferred)
    dist = np.hypot(x - x_other, y - y_other)

    return float(np.sqrt(np.mean(dist**2))), float(np.max(dist))


def modelSanity(platepar, n_grid=25):
    """ Whether the mapping of a platepar is usable over the whole image, also where it had no stars: it must not
        fold over (the sky direction of a grid of image positions turns the same way everywhere) and its two
        directions must agree (image to sky and back gives the same image position) within MODEL_CHECK_RADIUS.

    Arguments:
        platepar: [Platepar] Platepar.

    Keyword arguments:
        n_grid: [int] Number of grid points along each axis, from edge to edge. 25 by default.

    Return:
        (folds, roundtrip): [tuple] The number of grid cells which fold over, and the largest distance (px) between
            an image position within MODEL_CHECK_RADIUS and the image position of its sky position.
    """

    # The sky directions of a grid of image positions, edge to edge
    jd = platepar.JD
    xs, ys = np.meshgrid(np.linspace(0, platepar.X_res, n_grid), np.linspace(0, platepar.Y_res, n_grid))
    _, ra, dec, _ = xyToRaDecPP(xs.size*[jd], xs.ravel(), ys.ravel(), xs.size*[1], platepar,
                                extinction_correction=False, jd_time=True)
    ra, dec = np.radians(np.array(ra)), np.radians(np.array(dec))
    v = np.column_stack([np.cos(dec)*np.cos(ra), np.cos(dec)*np.sin(ra), np.sin(dec)]).reshape(n_grid, n_grid, 3)

    # The orientation of every cell: the triple product of its sides along x and y and its direction, whose sign
    #   is the same everywhere for a mapping which doesn't fold over
    side_x = v[:-1, 1:] - v[:-1, :-1]
    side_y = v[1:, :-1] - v[:-1, :-1]
    orientation = np.sum(np.cross(side_x, side_y)*v[:-1, :-1], axis=2)
    sign = np.sign(np.median(orientation))
    folds = int(np.count_nonzero(np.sign(orientation) != sign))

    # Back from the sky to the image
    x_back, y_back = raDecToXYPP(np.degrees(ra), np.degrees(dec), jd, platepar)
    inner = _radiusShare(xs.ravel(), ys.ravel(), platepar) <= MODEL_CHECK_RADIUS
    roundtrip = float(np.nanmax(np.hypot(x_back - xs.ravel(), y_back - ys.ravel())[inner]))
    if not np.isfinite(roundtrip):
        roundtrip = np.inf

    return folds, roundtrip


def _spreadKeys(keys, n):
    """ At most n of the keys of chunks, spread evenly over them (they are in time order).

    Arguments:
        keys: [list] Keys of the chunks.
        n: [int] Largest number of keys.

    Return:
        [list] The kept keys, in the same order.
    """

    if len(keys) <= n:
        return keys

    return [keys[i] for i in np.unique(np.round(np.linspace(0, len(keys) - 1, n)).astype(int))]


def readChunks(dir_path, config):
    """ Read the stars of every chunk (FF file or frame chunk) from the CALSTARS files in a directory.

    Arguments:
        dir_path: [str] Directory with the CALSTARS files.
        config: [Config] Configuration.

    Return:
        [list] Chunks as (name, jd, stars, ff_frames, duration) sorted by time, jd the middle of the chunk (the
            time of the recalibration), stars an array of the CALSTARS rows and duration the seconds the chunk
            covers (at the frame rate of the header, otherwise of the config).
    """

    # The CALSTARS files of the directory
    names = sorted(name for name in os.listdir(dir_path) if name.startswith('CALSTARS') and name.endswith('.txt'))

    # The chunks of all files, every chunk once. A chunk whose name has no time is skipped
    chunks = {}
    for file_name in names:

        calstars = CALSTARS.readCALSTARS(dir_path, file_name, return_fps=True)
        if not calstars:
            continue
        star_list, ff_frames, fps = calstars

        # The frame rate of the header (the measured one, e.g. of .vid files), otherwise the config's
        fps = fps if fps else config.fps

        for ff_name, stars in star_list:
            if ff_name in chunks:
                continue
            try:
                jd = date2JD(*getMiddleTimeFF(ff_name, fps, ret_milliseconds=True, ff_frames=ff_frames))
            except Exception:
                continue
            chunks[ff_name] = (ff_name, jd, np.array(stars, dtype=np.float64).reshape(-1, 8), ff_frames,
                               ff_frames/fps)

    return sorted(chunks.values(), key=lambda chunk: chunk[1])


def calstarsSNRVersion(dir_path):
    """ The version of the S/N of the CALSTARS files of a directory (see CALSTARS.readCALSTARSSNRInfo), the lowest
        if they differ.

    Arguments:
        dir_path: [str] Directory with CALSTARS files.

    Return:
        [int] The version, 1 if there are no CALSTARS files.
    """

    versions = []
    for name in os.listdir(dir_path):
        if name.startswith('CALSTARS') and name.endswith('.txt'):
            info = CALSTARS.readCALSTARSSNRInfo(dir_path, name)
            if info is not None:
                versions.append(info['version'])

    return min(versions) if versions else 1


def readNights(dir_paths, config, min_stars=0, snr_min=0, snr_min_v1=None):
    """ Read the chunks and the platepar of every directory (a night) and sort the nights by time.

    Arguments:
        dir_paths: [list] Directories with CALSTARS files and optionally a platepar (config.platepar_name).
        config: [Config] Configuration.

    Keyword arguments:
        min_stars: [int] Only the chunks with at least this many stars are kept. 0 by default.
        snr_min: [float] If positive, only the chunks with at least MIN_CHUNK_STARS stars of at least this SNR are
            kept, for the CALSTARS files with the S/N against the sky (version 2). 0 by default.
        snr_min_v1: [float] The same for the older CALSTARS files (version 1, the S/N of the CCD equation). None
            by default: snr_min.

    Return:
        [list] Nights as dictionaries with the directory ('dir'), the chunks ('chunks', see readChunks), the
            platepar of the directory ('platepar', None if there is none or it can't be used) and the minimum SNR
            of its stars ('snr_min', by the version of its CALSTARS files), sorted by the time of the first chunk.
            Directories without chunks are left out.
    """

    nights = []
    for dir_path in dir_paths:

        # The chunks with enough stars (a night without them doesn't count, also not among the held-out nights)
        all_chunks = readChunks(dir_path, config)
        chunks = [chunk for chunk in all_chunks if len(chunk[2]) >= min_stars]
        if not chunks:
            log.warning("No chunks with at least {:d} stars in {:s}, the directory is not used".format(
                min_stars, dir_path))
            continue

        # The minimum SNR on the scale of the CALSTARS files of the night: the SNR of the files of older versions
        #   of RMS is on another scale (much lower)
        night_snr_min = snr_min
        if (snr_min_v1 is not None) and (calstarsSNRVersion(dir_path) < CALSTARS.SNR_VERSION):
            night_snr_min = snr_min_v1

        # The chunks with enough stars of the minimum SNR
        if (night_snr_min is not None) and (night_snr_min > 0):
            snr = np.concatenate([chunk[2][:, STAR_SNR] for chunk in chunks])
            chunks = [chunk for chunk in chunks if np.count_nonzero(chunk[2][:, STAR_SNR] >= night_snr_min)
                      >= MIN_CHUNK_STARS]
            if not chunks:
                log.warning("No chunks with {:d} stars of SNR >= {:.1f} in {:s} (99th percentile of the SNR of its "
                            "stars {:.1f}), the directory is not used".format(MIN_CHUNK_STARS, night_snr_min,
                                                                               dir_path, np.percentile(snr, 99)))
                continue

        # The platepar of the night, read as the processing reads it (a flat-fielded camera gets no default
        #   vignetting coefficient). One which can't be read is not used
        platepar = None
        platepar_path = os.path.join(dir_path, config.platepar_name)
        if os.path.isfile(platepar_path):
            platepar = readPlatepar(platepar_path, config.use_flat)
            if platepar is None:
                log.warning("The platepar {:s} can't be used, the night starts from the starting platepar".format(
                    platepar_path))

        nights.append({'dir': dir_path, 'chunks': chunks, 'platepar': platepar, 'snr_min': night_snr_min})

    return sorted(nights, key=lambda night: night['chunks'][0][1])


def heldOutNights(nights, holdout):
    """ The nights which are held out of the fit.

    Arguments:
        nights: [list] Nights sorted by time (see readNights).
        holdout: [tuple, list or None] (N, K): every N-th night from the K-th (counted from 0), or a list of the
            directories of the held-out nights, or None to hold out no night.

    Return:
        [set] Indices of the held-out nights.
    """

    if (holdout is None) or (len(holdout) == 0):
        return set()

    # Every N-th night from the K-th
    if (len(holdout) == 2) and all(isinstance(value, numbers.Integral) for value in holdout):
        n, k = int(holdout[0]), int(holdout[1])
        if (n < 1) or (k < 0):
            raise ValueError("The held-out nights must be every N-th from the K-th with N >= 1 and K >= 0")
        return set(range(k, len(nights), n))

    # The given directories, those which are not among the nights are reported
    def _norm(dir_path):
        """ The normalized absolute path of a directory.

        Arguments:
            dir_path: [str] Directory.

        Return:
            [str] Its normalized absolute path.
        """

        return os.path.normpath(os.path.abspath(dir_path))

    held_dirs = set(_norm(dir_path) for dir_path in holdout)
    night_dirs = set(_norm(night['dir']) for night in nights)
    for dir_path in sorted(held_dirs - night_dirs):
        log.warning("The held-out directory {:s} is not among the nights with usable chunks".format(dir_path))

    return set(i for i, night in enumerate(nights) if _norm(night['dir']) in held_dirs)


def matchStars(platepar, jd, stars, catalog_stars, match_radius, lim_mag, bright_mag=None):
    """ Match the stars of a chunk one to one to isolated catalog stars.

    Arguments:
        platepar: [Platepar] Platepar recalibrated on the chunk.
        jd: [float] Julian date of the chunk.
        stars: [ndarray] Stars of the chunk (CALSTARS rows).
        catalog_stars: [ndarray] Catalog stars (ra, dec, mag).
        match_radius: [float] A star is matched to a catalog star within this distance (px).
        lim_mag: [float] Limiting magnitude of the catalog stars.

    Keyword arguments:
        bright_mag: [float] The stars matched to catalog stars brighter than this magnitude are left out. None by
            default (all are kept).

    Return:
        [ndarray] The matched stars, one row per star: x, y, intensity, SNR, catalog RA, Dec, magnitude, and the
            catalog star's position on the image (x, y).
    """

    # Without stars nothing is matched
    empty = np.zeros((0, 9))
    stars = np.asarray(stars, dtype=np.float64).reshape(-1, 8)
    if len(stars) == 0:
        return empty

    # The catalog stars in the field of view (above the horizon)
    fov_radius = getFOVSelectionRadius(platepar)
    _, ra_c, dec_c, _ = xyToRaDecPP([jd2Date(jd)], [platepar.X_res/2], [platepar.Y_res/2], [1], platepar,
                                    extinction_correction=False)
    _, catalog_fov = subsetCatalog(np.asarray(catalog_stars[:, :3], dtype=np.float64), ra_c[0], dec_c[0], jd,
                                   platepar.lat, platepar.lon, fov_radius, lim_mag)
    if len(catalog_fov) == 0:
        return empty

    # Their positions on the image, those well inside it
    x_cat, y_cat = raDecToXYPP(catalog_fov[:, 0], catalog_fov[:, 1], jd, platepar)
    inside = (x_cat > MATCH_EDGE_MARGIN) & (x_cat < platepar.X_res - MATCH_EDGE_MARGIN) \
        & (y_cat > MATCH_EDGE_MARGIN) & (y_cat < platepar.Y_res - MATCH_EDGE_MARGIN)
    if np.count_nonzero(inside) < 2:
        return empty
    x_cat, y_cat, catalog_fov = x_cat[inside], y_cat[inside], catalog_fov[inside]

    # The isolated catalog stars: no other catalog star nearby
    tree = cKDTree(np.column_stack([x_cat, y_cat]))
    isolated = np.array([len(neighbours) == 1 for neighbours in
                         tree.query_ball_point(np.column_stack([x_cat, y_cat]), ISOLATION_RADII*match_radius)])

    # The nearest catalog star of every star within the match radius, if it is isolated
    dist, idx = tree.query(np.column_stack([stars[:, STAR_X], stars[:, STAR_Y]]), k=1,
                           distance_upper_bound=match_radius)
    matched = np.isfinite(dist)
    matched[matched] &= isolated[idx[matched]]

    # Only catalog stars matched by a single star
    counts = np.bincount(idx[matched], minlength=len(catalog_fov))
    matched[matched] &= counts[idx[matched]] == 1

    # The stars matched to bright catalog stars are left out only now: as catalog stars they still make their
    #   neighbours not isolated, as a faint star next to a bright one is measured blended with it
    if bright_mag is not None:
        matched[matched] &= catalog_fov[idx[matched], 2] >= bright_mag

    # The matched stars with their catalog stars
    j = idx[matched]
    s = stars[matched]

    return np.column_stack([s[:, STAR_X], s[:, STAR_Y], s[:, STAR_INTENSITY], s[:, STAR_SNR], catalog_fov[j, 0],
                            catalog_fov[j, 1], catalog_fov[j, 2], x_cat[j], y_cat[j]])


# Seconds between the checks of the processes of the recalibration while their results are awaited, and seconds they
#   are given to end by themselves
WORKER_POLL_SECONDS = 0.5
WORKER_END_SECONDS = 10

# The data the recalibration workers share, set once per worker (see _setWorkerData)
_worker_data = {}


def _setWorkerData(catalog_stars, match_catalog_stars, config, match_radius, lim_mag, bright_mag=None):
    """ Set the data which the recalibration of the chunks shares (see _recalibrateWorker).

    Arguments:
        catalog_stars: [ndarray] Catalog stars of the recalibration (ra, dec, mag).
        match_catalog_stars: [ndarray] Catalog stars of the matching (ra, dec, mag).
        config: [Config] Configuration.
        match_radius: [float] Match radius of the stars (px).
        lim_mag: [float] Limiting magnitude of the matched catalog stars.

    Keyword arguments:
        bright_mag: [float] The matched stars brighter than this catalog magnitude are left out (see matchStars).
            None by default (all are kept).

    Return:
        None
    """

    _worker_data.clear()
    _worker_data.update(catalog_stars=catalog_stars, match_catalog_stars=match_catalog_stars, config=config,
                        match_radius=match_radius, lim_mag=lim_mag, bright_mag=bright_mag)


def _recalibrationProcess(connection, tasks, worker_data, parent_pid):
    """ A process of the recalibration (see recalibrateChunks): recalibrates its share of the chunks and sends the
        results through its own pipe.

    Arguments:
        connection: [multiprocessing.Connection] Sending end of the pipe of this process.
        tasks: [list] The tasks of this process (see _recalibrateWorker).
        worker_data: [tuple] Arguments of _setWorkerData.
        parent_pid: [int] PID of the process which made the pipe.
    """

    # Ctrl+C is handled by the main process, which ends this one. If the main process is killed, this one ends too
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    setParentDeathSignal()

    # The capture and the other processes of a station go first
    try:
        os.nice(19)
    except (AttributeError, OSError):
        pass

    # The log of the many recalibrations is kept quiet (only in this process)
    _setWorkerData(*worker_data)
    logging.getLogger("rmslogger").setLevel(logging.WARNING)

    results = []
    for task in tasks:
        exitIfParentGone(parent_pid, 'Recalibration')
        results.append(_recalibrateWorker(task))

    connection.send(results)
    connection.close()


def _recalibrateWorker(task):
    """ Recalibrate a chunk and match its stars (see recalibrateChunks).

    Arguments:
        task: [tuple] (key, platepar, name, jd, stars, ff_frames).

    Return:
        (key, platepar, matched): [tuple] The recalibrated platepar and the matched stars (see matchStars), or
            (key, None, None) if the recalibration failed.
    """

    key, platepar, name, jd, stars, ff_frames = task
    data = _worker_data

    # The pointing recalibrated on the stars of the chunk as the processing does
    recalibrated, ok = recalibrateSingleFF(platepar, name, stars, data['catalog_stars'], data['config'],
                                           ff_frames=ff_frames, jd=jd)
    if not ok:
        return key, None, None

    # The matched stars are kept separately, the platepar doesn't need its list of the recalibration's stars
    recalibrated.star_list = []
    matched = matchStars(recalibrated, jd, stars, data['match_catalog_stars'], data['match_radius'],
                         data['lim_mag'], bright_mag=data.get('bright_mag'))

    return key, recalibrated, matched


def recalibrateChunks(tasks, worker_data, nproc=1, stop_check=None):
    """ Recalibrate chunks and match their stars, in parallel processes if asked for.

    Every process gets a share of the chunks and has its own pipe for the results. A multiprocessing.Pool isn't used
    here: when one of its workers is killed (e.g. by the system when a small computer runs out of memory), it waits
    for the results of that worker forever.

    Arguments:
        tasks: [list] Tasks (key, platepar to start from, chunk name, jd, stars, frames of the chunk).
        worker_data: [tuple] Arguments of _setWorkerData.

    Keyword arguments:
        nproc: [int] Number of processes. 1 by default, in which case the chunks are recalibrated in this process.
        stop_check: [function] Called without arguments between the chunks and while waiting for the results. It
            raises an error if the fit has to be given up. None by default.

    Return:
        [dict] For every key the recalibrated platepar and the matched stars (None, None if the recalibration
            failed).
    """

    n_workers = min(nproc, len(tasks))

    # Recalibrated here: the log of the recalibrations is kept quiet only while they run
    if n_workers <= 1:
        _setWorkerData(*worker_data)
        rms_log = logging.getLogger("rmslogger")
        previous_level = rms_log.level
        rms_log.setLevel(logging.WARNING)
        results = []
        try:
            for task in tasks:
                if stop_check is not None:
                    stop_check()
                results.append(_recalibrateWorker(task))
        finally:
            rms_log.setLevel(previous_level)
            _worker_data.clear()

    else:
        results = _recalibrateInParallel(tasks, worker_data, n_workers, stop_check=stop_check)

    return {key: (platepar, matched) for key, platepar, matched in results}


def _recalibrateInParallel(tasks, worker_data, n_workers, stop_check=None):
    """ Recalibrate chunks in several processes (see recalibrateChunks). All of them are ended on any error.

    Arguments:
        tasks: [list] Tasks of _recalibrateWorker.
        worker_data: [tuple] Arguments of _setWorkerData.
        n_workers: [int] Number of processes.

    Keyword arguments:
        stop_check: [function] Raises an error if the fit has to be given up (see recalibrateChunks). None by
            default.

    Return:
        [list] Results of _recalibrateWorker, in any order.
    """

    workers, results, finished = [], [], False
    try:

        # Every process gets every n-th chunk, so all of them have chunks of all nights and take about as long. The
        #   sending end of a pipe is closed here, so the pipe ends when its process does
        for i in range(n_workers):
            receiver, sender = multiprocessing.Pipe(duplex=False)
            process = multiprocessing.Process(target=_recalibrationProcess, name='Recalibration',
                                              args=(sender, tasks[i::n_workers], worker_data, os.getpid()))
            process.daemon = True
            process.start()
            sender.close()
            workers.append((process, receiver))

        for process, receiver in workers:
            results += _waitForResults(process, receiver, stop_check=stop_check)

        finished = True

    # The processes which sent their results end by themselves, after an error they are ended
    finally:
        for process, receiver in workers:
            receiver.close()
            if finished:
                process.join(WORKER_END_SECONDS)
            if process.is_alive():
                process.kill()
                process.join(WORKER_END_SECONDS)

    return results


def _waitForResults(process, receiver, stop_check=None):
    """ Wait for the results of a process of the recalibration for as long as it runs.

    Arguments:
        process: [multiprocessing.Process] The process.
        receiver: [multiprocessing.Connection] Receiving end of its pipe.

    Keyword arguments:
        stop_check: [function] Raises an error if the fit has to be given up (see recalibrateChunks). None by
            default.

    Return:
        [list] Its results. A RuntimeError is raised if it ended without them.
    """

    # A process which was killed never sends anything
    ended = False
    while (not ended) and (not receiver.poll(WORKER_POLL_SECONDS)):
        if stop_check is not None:
            stop_check()
        ended = (not process.is_alive()) and (not receiver.poll())

    # The end of the process also ends its pipe, before or in the middle of the results
    if not ended:
        try:
            return receiver.recv()
        except (EOFError, OSError):
            process.join(WORKER_END_SECONDS)

    raise RuntimeError("A process of the recalibration ended without its results (exit code {!s})".format(
        process.exitcode))


def _zoneSelections(x, y, width, height):
    """ The zones of the statistics of the residuals in which image positions are: a grid of ZONE_GRID x ZONE_GRID
        zones, and the four corners.

    Arguments:
        x: [ndarray] Image X positions (px).
        y: [ndarray] Image Y positions (px).
        width: [int] Image width (px).
        height: [int] Image height (px).

    Return:
        (grid, corners): [tuple] Boolean selections of the positions, those of the zones of the grid as a list of
            rows from the top, and those of the corners as a dictionary (name -> selection).
    """

    # The zones of the grid, rows from the top
    grid = []
    for j in range(ZONE_GRID):
        in_row = (y >= j*height/ZONE_GRID) & (y < (j + 1)*height/ZONE_GRID)
        grid.append([in_row & (x >= i*width/ZONE_GRID) & (x < (i + 1)*width/ZONE_GRID) for i in range(ZONE_GRID)])

    # The corners, in the outer share of the image along both axes
    left, right = x < CORNER_SHARE*width, x > (1 - CORNER_SHARE)*width
    top, bottom = y < CORNER_SHARE*height, y > (1 - CORNER_SHARE)*height
    corners = dict(zip(CORNER_NAMES, (top & left, top & right, bottom & left, bottom & right)))

    return grid, corners


def residualStats(matched, scale, width, height):
    """ Statistics of the residuals of matched stars, in arcseconds.

    Arguments:
        matched: [ndarray] Matched stars (see matchStars).
        scale: [ndarray] Plate scale at every star (arcsec/px).
        width: [int] Image width (px).
        height: [int] Image height (px).

    Return:
        [dict] The number of stars ('n'), the median distance ('median'), the rms distance ('rms'), the standard
            deviations along x and y ('std_x', 'std_y'), the mean radial residual (outwards positive) in rings of
            the distance from the centre ('radial': list of (inner, outer radius in px, mean, n)), the mean residual
            in a 3x3 grid of zones ('zones': rows from the top, list of (dx, dy, n)) and in the four corners
            ('corners': name -> (dx, dy, n)). None without stars.
    """

    if len(matched) == 0:
        return None

    x, y = matched[:, 0], matched[:, 1]
    dx, dy = (matched[:, 0] - matched[:, 7])*scale, (matched[:, 1] - matched[:, 8])*scale
    dist = np.hypot(dx, dy)

    def _mean(values, selection):
        """ Mean of the selected values.

        Arguments:
            values: [ndarray] Values.
            selection: [ndarray] Boolean selection of the values.

        Return:
            [float] The mean, nan if none is selected.
        """

        return float(np.mean(values[selection])) if np.any(selection) else np.nan

    # The mean radial residual in rings out to the corners
    cx, cy = width/2.0, height/2.0
    r = np.hypot(x - cx, y - cy)
    radial = ((x - cx)*dx + (y - cy)*dy)/np.maximum(r, 1e-6)
    edges = np.linspace(0, np.hypot(cx, cy), RADIAL_BINS + 1)
    rings = []
    for inner, outer in zip(edges[:-1], edges[1:]):
        in_ring = (r >= inner) & (r < outer)
        rings.append((float(inner), float(outer), _mean(radial, in_ring), int(np.count_nonzero(in_ring))))

    # The mean residual in the zones of a grid, rows from the top, and in the corners
    grid, in_corners = _zoneSelections(x, y, width, height)
    zones = [[(_mean(dx, in_zone), _mean(dy, in_zone), int(np.count_nonzero(in_zone))) for in_zone in row]
             for row in grid]
    corners = {}
    for name, in_corner in in_corners.items():
        corners[name] = (_mean(dx, in_corner), _mean(dy, in_corner), int(np.count_nonzero(in_corner)))

    return {'n': len(matched), 'median': float(np.median(dist)), 'rms': float(np.sqrt(np.mean(dist**2))),
            'std_x': float(np.std(dx)), 'std_y': float(np.std(dy)), 'radial': rings, 'zones': zones,
            'corners': corners}


def _snrMinOf(snr_min, key):
    """ The minimum SNR of the stars of a chunk.

    Arguments:
        snr_min: [float or dict] Minimum SNR, or the minimum SNR of each night by its index.
        key: [tuple] Key of the chunk (night index, chunk index).

    Return:
        [float] The minimum SNR of the chunk.
    """

    if isinstance(snr_min, dict):
        return snr_min.get(key[0], 0)

    return snr_min


def _goodStars(matched, snr_min):
    """ The matched stars of at least the minimum SNR.

    Arguments:
        matched: [ndarray] Matched stars (see matchStars), or None.
        snr_min: [float] Minimum SNR, not applied if not positive.

    Return:
        [ndarray] The matched stars of at least the minimum SNR (None if none were given).
    """

    if (matched is None) or (not snr_min) or (snr_min <= 0):
        return matched

    return matched[matched[:, 3] >= snr_min]


def _collect(results, keys, snr_min):
    """ The matched stars of the recalibrated chunks with the plate scale at every star (arcsec/px).

    Arguments:
        results: [dict] Results of recalibrateChunks.
        keys: [list] Keys of the chunks to collect.
        snr_min: [float or dict] Minimum SNR of the stars (see _snrMinOf).

    Return:
        (matched, scale, n_recalibrated): [tuple] The matched stars, the scale and the number of recalibrated
            chunks.
    """

    matched, scale, n_recalibrated = [np.zeros((0, 9))], [np.zeros(0)], 0
    for key in keys:
        platepar, stars = results.get(key, (None, None))
        if platepar is None:
            continue
        n_recalibrated += 1
        stars = _goodStars(stars, _snrMinOf(snr_min, key))
        matched.append(stars)
        scale.append(np.full(len(stars), 3600.0/platepar.F_scale))

    return np.concatenate(matched), np.concatenate(scale), n_recalibrated


def setDistortionModel(platepar, distortion_type, decentering):
    """ Set the distortion model of a platepar, as RMS sets a model (AutoPlatepar.applyPlateparModel): the
        decentering flag first, which moves the coefficients to its layout, then the distortion type.

        With the same type the coefficients are kept, and the coefficients of the decentering correction are added
        as zeros or dropped. Another type starts from no distortion.

    Arguments:
        platepar: [Platepar] Platepar, changed in place.
        distortion_type: [str] Distortion type (see Platepar.setDistortionType).
        decentering: [bool] Decentering correction of the radial distortion types.

    Return:
        None
    """

    # The decentering correction exists only for the radial types
    if decentering and (not distortion_type.startswith("radial")):
        raise ValueError("The decentering correction applies only to the radial distortion types, not to "
                         "{:s}".format(distortion_type))

    # Another type from no distortion, with the flag set before the type gives the length of the coefficients
    if platepar.distortion_type != distortion_type:
        platepar.remapCoeffsForFlagChange('decentering_corr', decentering)
        platepar.setDistortionType(distortion_type, reset_params=True)

    # The same type with the decentering switched on or off, the other coefficients kept
    elif bool(getattr(platepar, 'decentering_corr', False)) != bool(decentering):
        platepar.remapCoeffsForFlagChange('decentering_corr', decentering)


def fitDistortion(platepars, matched_stars, jds, distortion_type, max_stars, seed=0, decentering=False,
                  fit_by='JointDistortionFit'):
    """ Fit one distortion on the matched stars of many recalibrated chunks.

        Every star is moved into the image of the reference chunk (the one in the middle of the time span): its
        catalog position is moved by the change of the sidereal time between its chunk and the reference chunk (the
        camera is fixed to the ground), and its measured position by the difference between the positions of its
        catalog star with the platepar of its chunk and with the platepar of the reference chunk. The difference
        of the measured position from the model of its own chunk, which the distortion has to explain, is kept.

    Arguments:
        platepars: [dict] Recalibrated platepar of every chunk (key -> platepar).
        matched_stars: [dict] Matched stars of every chunk (key -> matched stars, see matchStars).
        jds: [dict] Julian date of every chunk.
        distortion_type: [str] Distortion type of the fit (see Platepar.setDistortionType).
        max_stars: [int] Maximum number of stars of the fit, spread over the image.

    Keyword arguments:
        seed: [int] Seed of the random choice of the stars. 0 by default.
        decentering: [bool] Fit the decentering correction (radial types only, see setDistortionModel). False by
            default.
        fit_by: [str] Short label of what made the fit, for the fit record of the platepar.
            'JointDistortionFit' by default.

    Return:
        (platepar, n_stars, reference_key): [tuple] The fitted platepar with the pointing of the reference chunk,
            the number of fitted stars and the key of the reference chunk.
    """

    # Only plates that treat the annual aberration the same way are combined: with and without it modelled
    #   the same star maps to positions that differ by a pattern no pointing absorbs (up to ~6 arcsec over a
    #   wide field). The recalibrated chunks all model it, so a chunk with the other setting (the minority) is
    #   left out
    aberration = {key: bool(getattr(platepars[key], 'aberration', False)) for key in platepars}
    aberration_used = 2*sum(aberration.values()) >= len(aberration)
    left_out = [key for key in platepars if aberration[key] != aberration_used]
    if left_out:
        log.warning("Joint distortion fit: {:d} chunks left out, their platepars {:s} the aberration while "
                    "the others {:s}".format(len(left_out), "model" if not aberration_used else "don't model",
                                         "do" if aberration_used else "don't"))

    # The reference chunk is the one in the middle of the time span
    keys = sorted((key for key in platepars if aberration[key] == aberration_used), key=lambda key: jds[key])
    reference_key = keys[len(keys)//2]
    pp_ref, jd_ref = platepars[reference_key], jds[reference_key]
    lst_ref = JD2LST(jd_ref, pp_ref.lon)[0]
    width, height = pp_ref.X_res, pp_ref.Y_res

    # Every star moved into the image of the reference chunk
    x_all, y_all, ra_all, dec_all, mag_all, intensity_all = [], [], [], [], [], []
    for key in keys:

        stars = matched_stars[key]
        ra, dec = stars[:, 4], stars[:, 5]

        # The same direction relative to the ground at the time of the reference chunk
        ra_ref = (ra + lst_ref - JD2LST(jds[key], pp_ref.lon)[0])%360

        # The measured position moved by the difference of the two models
        x_chunk, y_chunk = raDecToXYPP(ra, dec, jds[key], platepars[key])
        x_ref, y_ref = raDecToXYPP(ra_ref, dec, jd_ref, pp_ref)
        x_all.append(stars[:, 0] + x_ref - x_chunk)
        y_all.append(stars[:, 1] + y_ref - y_chunk)

        ra_all.append(ra_ref)
        dec_all.append(dec)
        mag_all.append(stars[:, 6])
        intensity_all.append(stars[:, 2])

    x, y, ra, dec, mag, intensity = [np.concatenate(values) for values in (x_all, y_all, ra_all, dec_all, mag_all,
                                                                           intensity_all)]

    # Only the stars inside the image and within the field of view at the reference time
    _, ra_c, dec_c, _ = xyToRaDecPP([jd2Date(jd_ref)], [width/2.0], [height/2.0], [1], pp_ref,
                                    extinction_correction=False)
    separation = np.degrees(angularSeparation(np.radians(ra), np.radians(dec), np.radians(ra_c[0]),
                                              np.radians(dec_c[0])))
    inside = (separation < FIT_FOV_FACTOR*np.hypot(width, height)/2.0/pp_ref.F_scale) & (x >= 0) & (x < width) \
        & (y >= 0) & (y < height)

    # At most max_stars stars, an equal number from every cell of a grid over the image
    idx = np.nonzero(inside)[0]
    cell = np.floor(x[idx]/(width/FIT_GRID)).astype(int)*FIT_GRID + np.floor(y[idx]/(height/FIT_GRID)).astype(int)
    cells = np.unique(cell)
    per_cell = max(1, max_stars//max(len(cells), 1))
    rng = np.random.RandomState(seed)
    chosen = np.concatenate([rng.choice(idx[cell == c], min(per_cell, np.count_nonzero(cell == c)), replace=False)
                             for c in cells]) if len(cells) else np.zeros(0, dtype=int)

    # The distortion fitted with the pointing of the reference chunk as the start, in the asked model. A different
    #   distortion type starts from no distortion
    platepar = copy.deepcopy(pp_ref)
    setDistortionModel(platepar, distortion_type, decentering)
    platepar.fitAstrometry(jd_ref, np.column_stack([x[chosen], y[chosen], intensity[chosen]]),
                           np.column_stack([ra[chosen], dec[chosen], mag[chosen]]), fit_by=fit_by)
    platepar.auto_recalibrated = False
    platepar.star_list = []

    return platepar, len(chosen), reference_key


def jointDistortionFit(dir_paths, platepar, config, distortion_type=None, holdout=None, n_iter=4, snr_min=SNR_MIN,
                       max_stars=20000, chunk_step=2, match_radius=None, lim_mag=None, nproc=None, decentering=None,
                       holdout_chunks=None, holdout_names=None, max_chunks=None, qc=True, qc_options=None,
                       holdout_baseline='night', mask=None, fit_by='JointDistortionFit', bright_mag=None,
                       snr_min_v1=SNR_MIN_V1, max_iter=None, stop_check=None):
    """ Fit one distortion on the stars of many nights, with the pointing of every chunk fitted separately (see
        the description of the module).

    Arguments:
        dir_paths: [list] Directories of the nights, with CALSTARS files and optionally a platepar
            (config.platepar_name), whose pointing is the start of the recalibration of the chunks of the night.
        platepar: [Platepar] Starting platepar, its distortion is the start of the fit and its pointing the start
            of the nights without a platepar.
        config: [Config] Configuration.

    Keyword arguments:
        distortion_type: [str] Distortion type of the fit (see Platepar.setDistortionType). None by default, in
            which case the type of the starting platepar is kept. A different type is fitted from no distortion.
        holdout: [tuple or list] Nights held out of the fit (see heldOutNights). None by default.
        n_iter: [int] Number of fits of the distortion, at least 1. 4 by default.
        snr_min: [float] Minimum SNR of the stars (not applied if not positive), for the CALSTARS files with the
            S/N against the sky (version 2). SNR_MIN by default.
        max_stars: [int] Maximum number of stars in a fit of the distortion. 20000 by default.
        chunk_step: [int] Every chunk_step-th chunk of the nights of the fit is used. 2 by default.
        match_radius: [float] Match radius of the stars (px). None by default, in which case MATCH_RADIUS is
            scaled to the image size.
        lim_mag: [float] Limiting magnitude of the catalog stars which are matched (a deeper catalog leaves out
            more stars with a neighbour). None by default, in which case config.catalog_mag_limit is used.
        nproc: [int] Number of parallel workers. None by default, in which case all cores are used.
        decentering: [bool] Fit the decentering correction of the radial distortion types (True) or not (False).
            None by default, in which case the setting of the starting platepar is kept if the fitted type is
            radial (otherwise it is off). True with a type which isn't radial raises a ValueError.
        holdout_chunks: [int] Also hold out every N-th chunk of every night of the fit (from the N//2-th), so the
            fit can be checked within the nights it is fitted on (e.g. a single night). None by default.
        holdout_names: [list] Also hold out the chunks of the nights of the fit with these names (FF file names),
            e.g. so that the caller knows which chunks the fit is checked on. None by default.
        max_chunks: [int] At most this many chunks in the fit and this many held out, spread evenly in time over
            them (after chunk_step), which bounds the time of the fit. None by default (no limit).
        qc: [bool] Run the quality control of the fit (see qualityControl), its verdict is in the report. True by
            default.
        qc_options: [dict] Limits of the quality control which replace those of QC_DEFAULTS. None by default.
        holdout_baseline: [str] What the fitted distortion is compared with on the held-out chunks (in the report
            and the quality control): 'night' for the platepar of every night as it is (the starting platepar for a
            night without one), 'start' for the starting distortion with the pointing of every night carried over
            (e.g. to decide whether the fit should replace the starting platepar). 'night' by default.
        mask: [ndarray] Mask image of the camera (0 is masked). The masked part of the image is left out of the
            comparisons of platepars, and the quality control selects the clear held-out chunks it judges and the
            zones which need stars with it. None by default (no mask).
        fit_by: [str] Short label of what made the fit, for the fit record of the fitted platepar.
            'JointDistortionFit' by default.
        bright_mag: [float] Stars brighter than this catalog magnitude are left out of the fit and of its
            residuals, but not of the recalibration of the pointing (see the description of the module). None by
            default, in which case config.auto_calibration_bright_star_mag is used (None there keeps all stars).
            It must be brighter than the limiting magnitude of the matched stars, otherwise a ValueError is
            raised.
        snr_min_v1: [float] Minimum SNR of the stars of the older CALSTARS files (version 1, the S/N of the CCD
            equation, several times lower). SNR_MIN_V1 by default.
        max_iter: [int] Largest number of fits. After n_iter fits, more are made while the last one changed the
            mapping by more than the quality control allows (max_change_px). None by default (only n_iter fits).
        stop_check: [function] Called without arguments again and again during the fit, which can take hours on a
            small computer. It raises an error if the fit has to be given up (e.g. as the next recording starts
            soon). None by default.

    Return:
        (platepar, report): [tuple] The fitted platepar (the distortion of the last fit with the pointing of the
            reference chunk, the photometry of the starting platepar), and the report of the fit as a dictionary:
            the residual statistics (see residualStats) of the chunks of the fit after every recalibration
            ('iterations'), of every night of the fit with the final distortion ('night_stats') and of the
            held-out nights with their own platepars and with the fitted distortion ('held_out_stats'), the
            matched stars behind them ('stars'), and the verdict of the quality control ('qc', see
            qualityControl). formatReport writes it as text.
    """

    if n_iter < 1:
        raise ValueError("At least one fit of the distortion is needed (n_iter = {:d})".format(n_iter))

    # The limits of the quality control, and the largest number of fits if they don't converge earlier
    options = dict(QC_DEFAULTS)
    options.update(qc_options or {})
    last_iteration = n_iter if max_iter is None else max(n_iter, max_iter)
    if holdout_baseline not in ('night', 'start'):
        raise ValueError("The held-out baseline must be 'night' or 'start', not {:s}".format(str(holdout_baseline)))

    # The distortion type is the one of the starting platepar unless another one is asked for, which is then fitted
    #   from no distortion
    if distortion_type is None:
        distortion_type = platepar.distortion_type
    if distortion_type != platepar.distortion_type:
        log.info("The distortion type changes from {:s} (starting platepar) to {:s}, which is fitted from no "
                 "distortion".format(platepar.distortion_type, distortion_type))

    # The decentering correction is that of the starting platepar unless it is switched on or off, and exists only
    #   for the radial types
    start_decentering = bool(getattr(platepar, 'decentering_corr', False))
    radial = distortion_type.startswith("radial")
    if decentering is None:
        decentering = start_decentering and radial
    decentering = bool(decentering)
    if decentering and (not radial):
        raise ValueError("The decentering correction applies only to the radial distortion types, not to "
                         "{:s}".format(distortion_type))
    if decentering != start_decentering:
        log.info("The decentering correction is switched {:s} for the fit (starting platepar: {:s})".format(
            'on' if decentering else 'off', 'on' if start_decentering else 'off'))

    # The catalog depth, the magnitude of the bright stars left out and the number of workers not given are those
    #   of the config and the machine
    if lim_mag is None:
        lim_mag = config.catalog_mag_limit

    if bright_mag is None:
        bright_mag = getattr(config, 'auto_calibration_bright_star_mag', None)

    # Leaving out all stars at least as bright as the faintest matched ones would leave none
    if (bright_mag is not None) and (bright_mag >= lim_mag):
        raise ValueError("The stars brighter than mag {:.1f} can't be left out of a fit on the stars to mag {:.1f}"
                         "".format(bright_mag, lim_mag))

    if nproc is None:
        nproc = multiprocessing.cpu_count()

    # The match radius scaled to the image size as in the recalibration
    if match_radius is None:
        match_radius = MATCH_RADIUS*max(1.0, np.hypot(platepar.X_res, platepar.Y_res)/np.hypot(1280, 720))

    # The nights in time order, with the chunks with enough stars to be recalibrated and to be used in the fit, and
    #   the held-out nights
    min_stars = max(config.ff_min_stars, config.min_matched_stars)
    nights = readNights(dir_paths, config, min_stars=min_stars, snr_min=snr_min, snr_min_v1=snr_min_v1)
    if not nights:
        raise ValueError("No chunks with at least {:d} stars (and {:d} of SNR >= {:.1f}, >= {:.1f} in older "
                         "CALSTARS files) in the given directories".format(min_stars, MIN_CHUNK_STARS, snr_min,
                                                                           snr_min if snr_min_v1 is None
                                                                           else snr_min_v1))
    held = heldOutNights(nights, holdout)

    # The minimum SNR of the stars of every night, on the scale of its CALSTARS files
    snr_min_nights = {n: night['snr_min'] for n, night in enumerate(nights)}

    # The part of the image which isn't masked, on which platepars are compared
    from RMS.Astrometry.AutoCalibration import _usableArea
    usable_px = _usableArea(mask, platepar, 0)

    # The platepars of the nights whose pointing can't be carried over to the starting distortion (another camera,
    #   or a broken platepar) are not used
    for night in nights:
        if night['platepar'] is not None:
            try:
                transferPointing(platepar, night['platepar'], usable_px=usable_px)
            except ValueError as e:
                log.warning("The platepar of {:s} is not used: {:s}".format(night['dir'], str(e)))
                night['platepar'] = None

    # Every chunk_step-th chunk of the nights of the fit, all chunks of the held-out nights, and every
    #   holdout_chunks-th chunk and the chunks named in holdout_names of the nights of the fit if asked for. The key
    #   of a chunk is (night index, chunk index)
    usable = [(n, c) for n, night in enumerate(nights) for c in range(len(night['chunks']))]
    held_chunk_keys = set()
    if holdout_chunks:
        if holdout_chunks < 2:
            raise ValueError("Every N-th chunk can be held out only with N >= 2 (holdout_chunks = {:d})".format(
                holdout_chunks))
        held_chunk_keys = set(key for key in usable if (key[0] not in held)
                              and (key[1]%holdout_chunks == holdout_chunks//2))
    if holdout_names:
        names = set(holdout_names)
        held_chunk_keys |= set(key for key in usable if (key[0] not in held)
                               and (nights[key[0]]['chunks'][key[1]][0] in names))
    train_keys = [key for key in usable if (key[0] not in held) and (key not in held_chunk_keys)][::max(1, chunk_step)]
    held_keys = [key for key in usable if (key[0] in held) or (key in held_chunk_keys)]
    if max_chunks:
        train_keys, held_keys = _spreadKeys(train_keys, max_chunks), _spreadKeys(held_keys, max_chunks)
    if not train_keys:
        raise ValueError("No chunks in the nights of the fit")

    # The held-out chunks of the nights of the fit are counted among the kept ones, as max_chunks may leave some out
    n_held_fit_chunks = sum(1 for key in held_keys if key in held_chunk_keys)
    log.info("Joint distortion fit: {:d} nights ({:d} held out), {:d} chunks in the fit, {:d} held out ({:d} of "
             "them from the nights of the fit)".format(len(nights), len(held), len(train_keys), len(held_keys),
                                                       n_held_fit_chunks))

    def _chunk(key):
        """ The chunk of a key.

        Arguments:
            key: [tuple] (night index, chunk index).

        Return:
            [tuple] The chunk (see readChunks).
        """

        return nights[key[0]]['chunks'][key[1]]

    # The time of every chunk
    jds = {key: _chunk(key)[1] for key in usable}

    # The catalog of the recalibration (as in the processing) and of the matching, with the proper motion at the
    #   middle of the time span
    jd_mid = float(np.median([jds[key] for key in usable]))
    catalog_stars = loadCatalogStars(config, config.catalog_mag_limit, jd=jd_mid)
    match_catalog_stars = catalog_stars if lim_mag == config.catalog_mag_limit \
        else loadCatalogStars(config, lim_mag, jd=jd_mid)

    def _startOf(night, distortion):
        """ The start of the recalibration of the chunks of a night: the distortion with the pointing of the
            platepar of the night, or of the starting platepar if the night has none.

        Arguments:
            night: [dict] Night (see readNights).
            distortion: [Platepar] Current distortion.

        Return:
            [Platepar] The start of the recalibration.
        """

        pointing_platepar = night['platepar'] if night['platepar'] is not None else platepar

        # The platepars of the nights describe the same camera as the starting platepar (checked above). The
        #   distortion fitted on their stars may differ from them by any amount: it does so the more, the worse the
        #   starting platepar is. The quality control limits the change of the model
        return transferPointing(distortion, pointing_platepar, max_rms=None, usable_px=usable_px)[0]

    def _tasks(keys, starts):
        """ The recalibration tasks of chunks, each starting from the platepar of its night.

        Arguments:
            keys: [list] Keys of the chunks.
            starts: [dict] Platepar to start from for every night index.

        Return:
            [list] Tasks of recalibrateChunks.
        """

        return [(key, starts[key[0]], _chunk(key)[0], _chunk(key)[1], _chunk(key)[2], _chunk(key)[3])
                for key in keys]

    # The data which the recalibration of all chunks shares
    worker_data = (catalog_stars, match_catalog_stars, config, match_radius, lim_mag, bright_mag)

    report = {'nights': [night['dir'] for night in nights], 'held_out': sorted(nights[n]['dir'] for n in held),
              'distortion_type': distortion_type, 'decentering': decentering, 'match_radius': match_radius,
              'lim_mag': lim_mag, 'bright_mag': bright_mag,
              'snr_min': snr_min, 'snr_min_v1': snr_min_v1,
              'snr_min_nights': [night['snr_min'] for night in nights], 'chunks': len(train_keys),
              'held_chunks': len(held_keys), 'iterations': []}
    width, height = platepar.X_res, platepar.Y_res

    # Recalibrate the chunks with the current distortion and fit the distortion on their stars, in turn. The
    #   last round only recalibrates, for the residuals of the final distortion
    distortion = copy.deepcopy(platepar)
    for iteration in range(last_iteration + 1):

        # Every chunk recalibrated from the pointing of its night carried over to the current distortion
        starts = {n: _startOf(nights[n], distortion) for n in set(key[0] for key in train_keys)}
        results = recalibrateChunks(_tasks(train_keys, starts), worker_data, nproc=nproc, stop_check=stop_check)

        # The residuals of the stars of the chunks of the fit
        matched, scale, n_recalibrated = _collect(results, train_keys, snr_min_nights)
        entry = {'iteration': iteration, 'recalibrated': n_recalibrated,
                 'stats': residualStats(matched, scale, width, height)}
        report['iterations'].append(entry)
        log.info("Iteration {:d}: {:s}".format(iteration, _statsLine(entry['stats'], n_recalibrated,
                                                                        len(train_keys))))

        # The nights whose chunks give no stars for the fit are reported once
        if iteration == 0:
            _warnNightsWithoutStars(nights, train_keys, results, snr_min_nights)

        # After n_iter fits, more are made only while the mapping still changes. From a platepar which is far
        #   off, only the stars near the centre match at first, and every fit matches more of those further out
        last_change = report['iterations'][-2]['change_px'][0] if iteration > 0 else np.inf
        if (iteration == last_iteration) or ((iteration >= n_iter)
                                             and (last_change <= options['max_change_px'])):
            break

        # The chunks and nights whose residuals are far larger than the others' are left out of this fit
        outliers = _outliers(results, train_keys, snr_min_nights)
        entry['outlier_chunks'] = len(outliers)

        # The chunks with enough matched stars for the fit of the distortion
        fit_platepars, fit_stars = {}, {}
        for key in train_keys:
            if key in outliers:
                continue
            pp_chunk, stars = results[key]
            if pp_chunk is None:
                continue
            stars = _goodStars(stars, snr_min_nights[key[0]])
            if len(stars) >= MIN_CHUNK_STARS:
                fit_platepars[key], fit_stars[key] = pp_chunk, stars
        if not fit_platepars:
            raise ValueError("No recalibrated chunk has {:d} matched stars of the minimum SNR for the fit "
                "({:s})".format(MIN_CHUNK_STARS, ', '.join('{:.1f}'.format(value)
                                                          for value in sorted(set(snr_min_nights.values())))))

        previous = distortion
        distortion, n_fit, reference_key = fitDistortion(fit_platepars, fit_stars, jds, distortion_type,
                                                         max_stars, decentering=decentering, fit_by=fit_by)
        entry['fit_chunks'], entry['fit_stars'] = len(fit_platepars), n_fit

        # How much the mapping of the image changed in this fit (px), which shows whether the fit converged
        try:
            entry['change_px'] = mappingDifference(distortion, previous, usable_px=usable_px)
        except ValueError:
            entry['change_px'] = (np.inf, np.inf)
        report['reference'] = (nights[reference_key[0]]['dir'], _chunk(reference_key)[0])

    # The final distortion is kept, but a warning is given if an earlier one fitted the stars clearly better
    _warnIfWorse(report['iterations'])

    # The chunks of the final distortion which are outliers
    report['iterations'][-1]['outlier_chunks'] = len(_outliers(results, train_keys, snr_min_nights))

    # The residuals of every night of the fit with the final distortion
    report['night_stats'] = []
    for n in sorted(set(key[0] for key in train_keys)):
        keys = [key for key in train_keys if key[0] == n]
        matched, scale, n_recalibrated = _collect(results, keys, snr_min_nights)
        report['night_stats'].append((nights[n]['dir'], len(keys), n_recalibrated,
                                      residualStats(matched, scale, width, height)))
    report['stars'] = {'fit': _collect(results, train_keys, snr_min_nights)[0]}

    # The held-out nights recalibrated from their own platepars (as they were) and from the fitted distortion
    #   with their pointing carried over
    if held_keys:

        held_nights = sorted(set(key[0] for key in held_keys))
        if holdout_baseline == 'start':
            own = dict((n, _startOf(nights[n], platepar)) for n in held_nights)
        else:
            own = dict((n, nights[n]['platepar'] if nights[n]['platepar'] is not None else platepar)
                       for n in held_nights)
        fitted = dict((n, _startOf(nights[n], distortion)) for n in held_nights)
        report['held_out_stats'] = {}
        for label, starts in (('start', own), ('fitted', fitted)):

            results = recalibrateChunks(_tasks(held_keys, starts), worker_data, nproc=nproc, stop_check=stop_check)
            matched, scale, n_recalibrated = _collect(results, held_keys, snr_min_nights)
            per_night = []
            for n in held_nights:
                keys = [key for key in held_keys if key[0] == n]
                m, s, r = _collect(results, keys, snr_min_nights)
                per_night.append((nights[n]['dir'], len(keys), r, residualStats(m, s, width, height)))
            report['held_out_stats'][label] = {'chunks': len(held_keys), 'recalibrated': n_recalibrated,
                                               'stats': residualStats(matched, scale, width, height),
                                               'nights': per_night}
            report['stars']['held_out_' + label] = matched
            log.info("Held out ({:s}): {:s}".format(label, _statsLine(
                report['held_out_stats'][label]['stats'], n_recalibrated, len(held_keys))))

    # The quality control of the fit. The judgement of the automatic calibration is made on the held-out
    #   chunks of every night, from the fitted distortion with the pointing of the night
    if qc:
        judge_groups = []
        if options['judge'] and held_keys:
            for n in sorted(set(key[0] for key in held_keys)):
                keys = [key for key in held_keys if key[0] == n]
                own_platepar = own[n]
                judge_groups.append((nights[n]['dir'], _startOf(nights[n], distortion), own_platepar,
                                     [_chunk(key) for key in keys]))
        chunk_hours = [sum(chunk[4] for chunk in night['chunks'])/3600.0 for night in nights]
        spans = [(night['chunks'][-1][1] - night['chunks'][0][1])*24.0 for night in nights]
        report['qc'] = qualityControl(distortion, platepar, report, config, options, judge_groups=judge_groups,
                                      clear_hours=float(np.sum(chunk_hours)), longest_span_hours=max(spans),
                                      mask=mask, stop_check=stop_check)
        log.info("Quality control: {:s}".format(_qcLine(report['qc'])))

    # The photometry of the starting platepar is kept, it isn't fitted here
    for name in PHOTOMETRY_PARAMETERS:
        if hasattr(platepar, name):
            setattr(distortion, name, copy.deepcopy(getattr(platepar, name)))

    return distortion, report


def _outliers(results, keys, snr_min):
    """ The chunks whose residuals are far larger than those of the others, and the chunks of the nights whose
        residuals are far larger than those of the other nights (see OUTLIER_CHUNK_FACTOR, OUTLIER_NIGHT_FACTOR).

    Arguments:
        results: [dict] Results of recalibrateChunks.
        keys: [list] Keys of the chunks (night index, chunk index).
        snr_min: [float or dict] Minimum SNR of the stars (see _snrMinOf).

    Return:
        [set] Keys of the outlier chunks.
    """

    # The median distance (px) of the matched stars of every recalibrated chunk with enough of them
    medians = {}
    for key in keys:
        platepar, stars = results.get(key, (None, None))
        if platepar is None:
            continue
        stars = _goodStars(stars, _snrMinOf(snr_min, key))
        if len(stars) >= MIN_CHUNK_STARS:
            medians[key] = float(np.median(np.hypot(stars[:, 0] - stars[:, 7], stars[:, 1] - stars[:, 8])))

    if len(medians) < 3:
        return set()

    # The chunks far above the median of the chunks
    typical = np.median(list(medians.values()))
    outliers = set(key for key, value in medians.items() if value > OUTLIER_CHUNK_FACTOR*typical)

    # The nights far above the median of the nights
    night_medians = {}
    for n in set(key[0] for key in medians):
        night_medians[n] = np.median([value for key, value in medians.items() if key[0] == n])
    if len(night_medians) >= 3:
        typical_night = np.median(list(night_medians.values()))
        for n, value in night_medians.items():
            if value > OUTLIER_NIGHT_FACTOR*typical_night:
                outliers |= set(key for key in medians if key[0] == n)

    return outliers


def _openZones(usable_px):
    """ Whether the zones and corners of the statistics of the residuals have enough area which isn't masked to
        have stars. The same share of the area is needed as in the judgement of the automatic calibration
        (AutoCalibration.MIN_ZONE_USABLE).

    Arguments:
        usable_px: [ndarray] Boolean image of the pixels which aren't masked (AutoCalibration._usableArea), None
            without a mask.

    Return:
        [list] A boolean for every zone of the grid (rows from the top) and then for every corner (in the order of
            CORNER_NAMES), all True without a mask.
    """

    from RMS.Astrometry import AutoCalibration

    # Without a mask the whole image is open
    if usable_px is None:
        return [True]*(ZONE_GRID**2 + len(CORNER_NAMES))

    # The share of the pixels of every zone which can be used
    height, width = usable_px.shape
    y, x = np.mgrid[0:height, 0:width]
    grid, corners = _zoneSelections(x, y, width, height)
    zones = [zone for row in grid for zone in row] + [corners[name] for name in CORNER_NAMES]

    return [bool(np.mean(usable_px[zone]) >= AutoCalibration.MIN_ZONE_USABLE) for zone in zones]


def qualityControl(fitted, start, report, config, options, judge_groups=(), clear_hours=None,
                   longest_span_hours=None, mask=None, stop_check=None):
    """ The quality control of a joint fit: whether the fitted distortion can be installed (see QC_DEFAULTS for
        the checks).

    Arguments:
        fitted: [Platepar] Fitted platepar.
        start: [Platepar] Starting platepar.
        report: [dict] Report of jointDistortionFit (iterations, held-out statistics).
        config: [Config] Configuration.
        options: [dict] Limits of the checks (see QC_DEFAULTS).

    Keyword arguments:
        judge_groups: [list] Held-out chunks to judge the fitted distortion on, as (name, fitted platepar to
            start from, starting platepar, chunks as in readChunks), e.g. one group per night. Only the clear
            chunks are judged (AutoCalibration.clearChunks), and only the astrometry
            (AutoCalibration.judgeAstrometry): the fit keeps the photometry of its start, so a sky with haze,
            which fails the photometry, doesn't stop it. A group fails if the fitted platepar fails while the
            starting platepar is good; one on which both fail isn't judged. Empty by default (not judged).
        clear_hours: [float] Hours of the chunks of the nights. None by default.
        longest_span_hours: [float] Hours from the first to the last chunk of the longest night. None by default.
        mask: [ndarray] Mask image of the camera (0 is masked): for the selection of the clear chunks, the zones and
            corners which are mostly masked need no stars, and the mapping may change by any amount where the image
            is masked. None by default.
        stop_check: [function] Raises an error if the fit has to be given up (see jointDistortionFit). None by
            default.

    Return:
        [dict] 'ok' (True if all checks are met), 'checks' (list of dictionaries with the 'name' of the check, whether
            it is 'ok' and the 'value' as text) and 'failed' (names of the failed checks).
    """

    checks = []

    def _check(name, ok, value):
        """ Record the result of a check.

        Arguments:
            name: [str] Name of the check.
            ok: [bool] Whether it is met.
            value: [str] The measured value and the limit, as text.
        """

        checks.append({'name': name, 'ok': bool(ok), 'value': value})

    from RMS.Astrometry import AutoCalibration

    last = report['iterations'][-1]
    stats = last['stats']
    scale = 3600.0/fitted.F_scale

    # The part of the image which isn't masked
    usable_px = AutoCalibration._usableArea(mask, fitted, 0)

    # Enough data: chunks of the fit and held out, stars in every zone and corner, clear sky
    _check('chunks of the fit', last['recalibrated'] >= options['min_chunks'],
           '{:d} recalibrated (min {:d})'.format(last['recalibrated'], options['min_chunks']))
    held = report.get('held_out_stats')
    n_held = held['fitted']['recalibrated'] if held else 0
    _check('held-out chunks', n_held >= options['min_held_chunks'],
           '{:d} recalibrated (min {:d})'.format(n_held, options['min_held_chunks']))
    if stats is None:
        _check('stars in every zone and corner', False, 'no stars')
    else:
        zone_counts = [zone[2] for row in stats['zones'] for zone in row]
        corner_counts = [stats['corners'][name][2] for name in CORNER_NAMES]

        # A zone behind a tree or a building has no stars, and nothing is measured there: the zones and corners
        #   which are mostly masked are left out, else a camera with one masked corner could never be refitted
        counts = zone_counts + corner_counts
        open_counts = [count for count, is_open in zip(counts, _openZones(usable_px)) if is_open]
        fewest = min(open_counts) if open_counts else 0
        value = 'fewest {:d} (min {:d})'.format(fewest, options['min_zone_stars'])
        if len(open_counts) < len(counts):
            value += ', {:d} mostly masked left out'.format(len(counts) - len(open_counts))
        _check('stars in every zone and corner', fewest >= options['min_zone_stars'], value)
    if options['min_hours'] is not None:
        _check('hours of clear sky', (clear_hours or 0) >= options['min_hours'],
               '{:.1f} h (min {:.1f} h)'.format(clear_hours or 0, options['min_hours']))
    if options['min_span_hours'] is not None:
        _check('span of the night', (longest_span_hours or 0) >= options['min_span_hours'],
               '{:.1f} h (min {:.1f} h)'.format(longest_span_hours or 0, options['min_span_hours']))

    # Better on the held-out stars than the starting platepars: overall and in every zone and corner
    if (not held) or (held['start']['stats'] is None) or (held['fitted']['stats'] is None):
        _check('held-out stars not worse', False, 'no held-out stars')
    else:
        before, after = held['start']['stats'], held['fitted']['stats']
        limit = 1 + options['max_worse_share']
        _check('held-out stars not worse', (after['median'] <= limit*before['median'])
               and (after['rms'] <= limit*before['rms']),
               'median {:.2f}" -> {:.2f}", rms {:.2f}" -> {:.2f}"'.format(before['median'], after['median'],
                                                                         before['rms'], after['rms']))
        tolerance = options['max_zone_worse_px']*scale
        worst, worst_name = -np.inf, ''
        worst_before, worst_after = 0.0, 0.0
        zones_before = [zone for row in before['zones'] for zone in row] \
            + [before['corners'][name] for name in CORNER_NAMES]
        zones_after = [zone for row in after['zones'] for zone in row] \
            + [after['corners'][name] for name in CORNER_NAMES]
        names = ['zone {:d},{:d}'.format(j, i) for j in range(ZONE_GRID) for i in range(ZONE_GRID)] \
            + list(CORNER_NAMES)
        for name, (bx, by, bn), (ax, ay, an) in zip(names, zones_before, zones_after):
            if (min(bn, an) < max(options['min_zone_stars'], 1)):
                continue
            change = np.hypot(ax, ay) - np.hypot(bx, by)
            if not np.isfinite(change):
                continue
            if change > worst:
                worst, worst_name = change, name
            worst_before = max(worst_before, np.hypot(bx, by))
            worst_after = max(worst_after, np.hypot(ax, ay))
        # Without a zone with enough held-out stars in both, the zones can't be compared, which fails both checks
        compared = np.isfinite(worst)
        _check('no held-out zone worse', compared and (worst <= tolerance),
               'largest change of a zone {:+.2f}" in {:s} (max {:+.2f}")'.format(worst, worst_name, tolerance)
               if compared else 'no held-out zone with enough stars')
        _check('worst held-out zone not worse',
               compared and (worst_after <= worst_before + options['max_worst_zone_worse_px']*scale),
               'largest mean residual of a zone {:.2f}" -> {:.2f}"'.format(worst_before, worst_after)
               if compared else 'no held-out zone with enough stars')

    # The judgement of the automatic calibration on the held-out chunks of every night
    if options['judge']:
        good_groups, failed, not_judged = [], [], []
        for name, platepar, start_platepar, group_chunks in judge_groups:
            label = os.path.basename(os.path.normpath(name))
            if stop_check is not None:
                stop_check()

            # The clear held-out chunks of the group, spread over it
            clear = AutoCalibration.clearChunks([chunk[:3] for chunk in group_chunks], int(fitted.X_res),
                                                int(fitted.Y_res), mask=mask)
            if len(clear) < options['judge_min_chunks']:
                not_judged.append('{:s}: {:d} clear chunks'.format(label, len(clear)))
                continue
            chunks = AutoCalibration.spreadChunks(clear, options['judge_chunks'])
            catalog_stars = AutoCalibration._loadCatalog(config, chunks[len(chunks)//2][1])

            # The astrometry of the fitted platepar, and if it fails, of the starting platepar on the same
            #   chunks, both with the mask
            ok, reasons = AutoCalibration.judgeAstrometry(AutoCalibration.scorePlatepar(
                platepar, chunks, catalog_stars, config, ff_frames=group_chunks[0][3], mask=mask))
            if ok:
                good_groups.append(label)
                continue
            start_ok, _ = AutoCalibration.judgeAstrometry(AutoCalibration.scorePlatepar(
                start_platepar, chunks, catalog_stars, config, ff_frames=group_chunks[0][3], mask=mask))
            if start_ok:
                failed.append('{:s}: {:s}'.format(label, '; '.join(reasons)))
            else:
                not_judged.append('{:s}: the starting platepar fails too ({:s})'.format(label, '; '.join(reasons)))

        value = '{:d} good'.format(len(good_groups))
        if failed:
            value += ', fail: ' + ' | '.join(failed)
        if not_judged:
            value += ', not judged: ' + ' | '.join(not_judged)
        _check('judged on the held-out chunks', bool(good_groups) and not failed, value)

    # Converged, with few outlier chunks
    changes = [entry['change_px'][0] for entry in report['iterations'] if 'change_px' in entry]
    change = changes[-1] if changes else np.inf
    _check('converged', change <= options['max_change_px'],
           'last fit changed the mapping by {:.3f} px rms (max {:.3f})'.format(change, options['max_change_px']))
    outlier_share = last.get('outlier_chunks', 0)/max(report['chunks'], 1)
    _check('few outlier chunks', outlier_share <= options['max_outlier_share'],
           '{:.0f}% (max {:.0f}%)'.format(100*outlier_share, 100*options['max_outlier_share']))

    # A sane model: not too far from the starting platepar (apart from the masked part and the outermost corners), no
    #   fold-over in the whole image, and directions which agree
    try:
        _, change_max = mappingDifference(fitted, start, usable_px=usable_px, max_radius=MODEL_CHECK_RADIUS)
    except ValueError:
        change_max = np.inf
    limit = options['max_model_change_diag']*np.hypot(fitted.X_res, fitted.Y_res)
    _check('change from the starting platepar', change_max <= limit,
           'largest {:.2f} px (max {:.2f} px)'.format(change_max, limit))
    folds, roundtrip = modelSanity(fitted)
    _check('no fold-over', folds == 0, '{:d} folded cells'.format(folds))

    # The two polynomials of a strongly distorted lens can disagree by more than the limit whatever the fit, then the
    #   fit is only compared with the starting platepar, up to a larger limit (the start may be broken)
    start_roundtrip = modelSanity(start)[1]
    if not np.isfinite(start_roundtrip):
        start_roundtrip = 0.0
    limit = max(options['max_roundtrip_px'], min(start_roundtrip, options['max_start_roundtrip_px']))
    _check('forward and reverse agree', np.isfinite(roundtrip) and (roundtrip <= limit),
           'largest difference {:.3f} px (max {:.3f})'.format(roundtrip, limit))

    failed_names = [check['name'] for check in checks if not check['ok']]

    return {'ok': not failed_names, 'checks': checks, 'failed': failed_names}


def _qcLine(qc):
    """ One line of the verdict of the quality control.

    Arguments:
        qc: [dict] Verdict (see qualityControl).

    Return:
        [str] The line.
    """

    if qc['ok']:
        return 'OK'

    return 'FAIL ({:s})'.format(', '.join(qc['failed']))


def _warnNightsWithoutStars(nights, keys, results, snr_min):
    """ Warn about the nights whose recalibrated chunks give no matched stars of the minimum SNR.

    Arguments:
        nights: [list] Nights (see readNights).
        keys: [list] Keys of the chunks (night index, chunk index).
        results: [dict] Results of recalibrateChunks.
        snr_min: [float or dict] Minimum SNR of the stars (see _snrMinOf).

    Return:
        None
    """

    for n in sorted(set(key[0] for key in keys)):
        night_keys = [key for key in keys if key[0] == n]
        matched, _, n_recalibrated = _collect(results, night_keys, snr_min)
        if len(matched) > 0:
            continue

        # Why the night has no stars: no chunk was recalibrated, or no matched star has the SNR
        if n_recalibrated == 0:
            reason = "none of its {:d} chunks was recalibrated".format(len(night_keys))
        else:
            reason = "no matched star of its {:d} recalibrated chunks has SNR >= {:.1f}".format(n_recalibrated,
                _snrMinOf(snr_min, (n, 0)))
        log.warning("No usable stars in {:s}: {:s}".format(nights[n]['dir'], reason))


def _warnIfWorse(iterations):
    """ Warn if the residuals of the final distortion are larger than those of an earlier one by more than
        WORSE_SHARE.

    Arguments:
        iterations: [list] Entries of the iterations of the report of jointDistortionFit.

    Return:
        [bool] True if the warning was given.
    """

    rms = [entry['stats']['rms'] if entry['stats'] is not None else np.inf for entry in iterations]
    best = int(np.argmin(rms))
    if rms[-1] > (1 + WORSE_SHARE)*rms[best]:
        log.warning("The residuals of the final distortion ({:.2f}\") are larger than those of iteration {:d} "
                    "({:.2f}\"), the fit may not converge".format(rms[-1], best, rms[best]))
        return True

    return False


def _statsLine(stats, n_recalibrated, n_chunks):
    """ One line of the residual statistics, for the log and the report.

    Arguments:
        stats: [dict] Residual statistics (see residualStats), None without stars.
        n_recalibrated: [int] Number of recalibrated chunks.
        n_chunks: [int] Number of chunks.

    Return:
        [str] The line.
    """

    if stats is None:
        return "recalibrated {:d}/{:d}, no usable stars".format(n_recalibrated, n_chunks)

    return ("recalibrated {:d}/{:d}, {:d} stars, median {:.2f}\", rms {:.2f}\" (x {:.2f}\", y {:.2f}\"), corners "
            "{:s}".format(n_recalibrated, n_chunks, stats['n'], stats['median'], stats['rms'], stats['std_x'],
                          stats['std_y'], _cornersLine(stats)))


def _cornersLine(stats):
    """ The size of the mean residual in every corner.

    Arguments:
        stats: [dict] Residual statistics (see residualStats).

    Return:
        [str] The size of the mean residual in every corner (arcsec).
    """

    return ' '.join('{:s} {:.2f}"'.format(name, np.hypot(*stats['corners'][name][:2])) for name in CORNER_NAMES)


def _statsBlock(stats, indent='    '):
    """ The radial profile, zones and corners of the residual statistics, as lines of text.

    Arguments:
        stats: [dict] Residual statistics (see residualStats), None without stars.

    Keyword arguments:
        indent: [str] Indentation of the lines. Four spaces by default.

    Return:
        [list] The lines.
    """

    if stats is None:
        return [indent + 'no usable stars']

    lines = [indent + 'radial (mean, outwards +): ' + '  '.join(
        '{:.0f}-{:.0f}px {:+.2f}"'.format(inner, outer, mean) for inner, outer, mean, _ in stats['radial'])]
    lines.append(indent + 'zones (mean dx, dy), rows from the top:')
    for row in stats['zones']:
        lines.append(indent + '  ' + '  '.join('({:+.2f}, {:+.2f}) n {:d}'.format(*zone) for zone in row))
    lines.append(indent + 'corners (mean dx, dy, size): ' + '  '.join(
        '{:s} ({:+.2f}, {:+.2f}) {:.2f}" n {:d}'.format(name, dx, dy, np.hypot(dx, dy), n)
        for name, (dx, dy, n) in ((name, stats['corners'][name]) for name in CORNER_NAMES)))

    return lines


def formatReport(report):
    """ The report of a joint distortion fit as text.

    Arguments:
        report: [dict] Report of jointDistortionFit.

    Return:
        [str] The report.
    """

    lines = ['Joint distortion fit, distortion type {:s}{:s}'.format(
        report['distortion_type'], ' with the decentering correction' if report.get('decentering') else '')]
    # The minimum SNR, and the one of the nights with older CALSTARS files if there are any
    snr_text = 'SNR >= {:.1f}'.format(report['snr_min'])
    older = [value for value in report.get('snr_min_nights', []) if value != report['snr_min']]
    if older:
        snr_text += ' ({:.1f} for {:d} nights with older CALSTARS files)'.format(older[0], len(older))
    lines.append('{:d} nights, {:d} held out, {:d} chunks in the fit; match radius {:.2f} px, catalog to mag '
                 '{:.1f}, {:s}'.format(len(report['nights']), len(report['held_out']), report['chunks'],
                                       report['match_radius'], report['lim_mag'], snr_text))
    if report.get('bright_mag') is not None:
        lines.append('Stars brighter than mag {:.1f} left out of the fit and the residuals'.format(
            report['bright_mag']))
    if 'reference' in report:
        lines.append('Reference chunk: {:s} {:s}'.format(*report['reference']))
    lines.append('All residuals in arcseconds, after the recalibration of the pointing of every chunk.')

    # The residuals of the chunks of the fit after every fit of the distortion
    lines.append('')
    lines.append('Residuals of the chunks of the fit (iteration 0: the starting distortion):')
    for entry in report['iterations']:
        fit = ''
        if 'fit_chunks' in entry:
            fit = ' -> fit on {:d} stars of {:d} chunks'.format(entry['fit_stars'], entry['fit_chunks'])
            if entry.get('outlier_chunks'):
                fit += ' ({:d} outlier chunks left out)'.format(entry['outlier_chunks'])
            if 'change_px' in entry:
                fit += ', mapping changed by {:.3f} px rms'.format(entry['change_px'][0])
        lines.append('  iteration {:d}: {:s}{:s}'.format(entry['iteration'], _statsLine(
            entry['stats'], entry['recalibrated'], report['chunks']), fit))
    lines.append('  final distortion:')
    lines += _statsBlock(report['iterations'][-1]['stats'])

    # Every night of the fit
    lines.append('')
    lines.append('Nights of the fit, final distortion:')
    for dir_path, n_chunks, n_recalibrated, stats in report.get('night_stats', []):
        lines.append('  {:s}: {:s}'.format(dir_path, _statsLine(stats, n_recalibrated, n_chunks)))

    # The held-out nights, with their own platepars and with the fitted distortion
    if report.get('held_out_stats'):
        for label, title in (('start', 'own platepars (or the starting platepar)'),
                             ('fitted', 'fitted distortion with their pointing')):
            held = report['held_out_stats'][label]
            lines.append('')
            lines.append('Held-out nights, {:s}:'.format(title))
            lines.append('  all: ' + _statsLine(held['stats'], held['recalibrated'], held['chunks']))
            lines += _statsBlock(held['stats'])
            for dir_path, n_chunks, n_recalibrated, stats in held['nights']:
                lines.append('  {:s}: {:s}'.format(dir_path, _statsLine(stats, n_recalibrated, n_chunks)))

    # The quality control
    if report.get('qc'):
        lines.append('')
        lines.append('Quality control: {:s}'.format(_qcLine(report['qc'])))
        for check in report['qc']['checks']:
            lines.append('  [{:s}] {:s}: {:s}'.format('ok' if check['ok'] else 'FAIL', check['name'],
                                                    check['value']))

    return '\n'.join(lines) + '\n'




def _parseHoldout(value):
    """ The held-out nights of the command line.

    Arguments:
        value: [str] N:K (every N-th night from the K-th), or none.

    Return:
        [tuple] (N, K), None for none.
    """

    if value.lower() == 'none':
        return None

    try:
        n, k = (int(v) for v in value.split(':'))
    except ValueError:
        raise argparse.ArgumentTypeError("The held-out nights must be N:K, e.g. 4:1, or none")

    if (n < 2) or (k < 0) or (k >= n):
        raise argparse.ArgumentTypeError("The held-out nights must be N:K with N >= 2 and 0 <= K < N")

    return (n, k)


def _positiveInt(value):
    """ A positive integer of the command line.

    Arguments:
        value: [str] The value.

    Return:
        [int] The integer.
    """

    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("{:s} is not an integer".format(value))

    if number < 1:
        raise argparse.ArgumentTypeError("{:s} must be at least 1".format(value))

    return number


def main(argv=None):
    """ The command line interface: fit the distortion and write the platepar and the report.

    Keyword arguments:
        argv: [list] Command line arguments. None by default, in which case those of the program are used.

    Return:
        [int] Exit code: 0 on success, 1 on an error (which is logged), 2 if the fit fails its quality control (the
            platepar and the report are written all the same).
    """

    import RMS.ConfigReader as cr

    # COMMAND LINE ARGUMENTS

    arg_parser = argparse.ArgumentParser(description="Fit one lens distortion on the stars of many nights of a "
                                         "camera, with the pointing of every chunk fitted separately.")

    arg_parser.add_argument('dir_paths', nargs='+', metavar='DIR_PATH', type=str,
                            help="Directories of the nights, with CALSTARS files and optionally a platepar, whose "
                            "pointing is the start of the chunks of the night.")

    arg_parser.add_argument('-c', '--config', nargs=1, metavar='CONFIG_PATH', type=str,
                            help="Path to a config file which will be used instead of the default one.")

    arg_parser.add_argument('-p', '--platepar', metavar='PLATEPAR', type=str, required=True,
                            help="Starting platepar: the start of the distortion, and the pointing of the nights "
                            "without a platepar.")

    arg_parser.add_argument('-o', '--out', metavar='PLATEPAR_OUT', type=str, required=True,
                            help="Path of the fitted platepar. The report is written next to it (_report.txt).")

    arg_parser.add_argument('-t', '--type', metavar='DISTORTION_TYPE', type=str,
                            help="Distortion type of the fit, e.g. poly3+radial5. The type of the starting "
                            "platepar by default; another type is fitted from no distortion.")

    holdout_group = arg_parser.add_mutually_exclusive_group()

    holdout_group.add_argument('--holdout', metavar='N:K', type=_parseHoldout, default=None,
                               help="Hold out every N-th night (in time order) from the K-th (from 0) to check the "
                               "fit, e.g. 4:1. None by default.")

    holdout_group.add_argument('--holdoutdirs', nargs='+', metavar='DIR_PATH', type=str,
                               help="Hold out the nights of these directories (some of the given ones) instead.")

    arg_parser.add_argument('--holdoutchunks', metavar='N', type=int,
                            help="Also hold out every N-th chunk of every night of the fit (N >= 2), e.g. to check a "
                            "fit of a single night. None by default.")

    arg_parser.add_argument('--maxchunks', metavar='N', type=_positiveInt,
                            help="At most N chunks in the fit and N held out, spread evenly in time. No limit by "
                            "default.")

    arg_parser.add_argument('--noqc', action='store_true',
                            help="Don't run the quality control of the fit.")

    arg_parser.add_argument('--iter', metavar='N_ITER', type=_positiveInt, default=4,
                            help="Number of fits of the distortion (at least 1). 4 by default.")

    arg_parser.add_argument('--snrmin', metavar='SNR', type=float, default=SNR_MIN,
                            help="Minimum SNR of the stars, for the CALSTARS files with the S/N against the sky. "
                            "{:g} by default.".format(SNR_MIN))

    arg_parser.add_argument('--snrminv1', metavar='SNR', type=float, default=SNR_MIN_V1,
                            help="Minimum SNR of the stars of the older CALSTARS files (the S/N of the CCD "
                            "equation). {:g} by default.".format(SNR_MIN_V1))

    arg_parser.add_argument('--maxstars', metavar='N_STARS', type=_positiveInt, default=20000,
                            help="Maximum number of stars in a fit of the distortion. 20000 by default.")

    arg_parser.add_argument('--step', metavar='STEP', type=_positiveInt, default=2,
                            help="Use every STEP-th chunk of the nights of the fit. 2 by default.")

    arg_parser.add_argument('--radius', metavar='RADIUS_PX', type=float,
                            help="Match radius of the stars (px). 1 px for 1280x720, scaled with the image "
                            "diagonal, by default.")

    arg_parser.add_argument('--limmag', metavar='LIM_MAG', type=float,
                            help="Limiting magnitude of the matched catalog stars. catalog_mag_limit of the config "
                            "by default.")

    arg_parser.add_argument('--brightmag', metavar='BRIGHT_MAG', type=float,
                            help="Leave the stars brighter than this catalog magnitude out of the fit (their "
                            "centroids are shifted on some sensors). auto_calibration_bright_star_mag of the config "
                            "by default.")

    arg_parser.add_argument('--pointing', metavar='PLATEPAR', type=str,
                            help="Write the fitted distortion with the pointing of this platepar (e.g. the latest "
                            "one of the camera) instead of the pointing of the reference chunk.")

    arg_parser.add_argument('--decentering', choices=('on', 'off'),
                            help="Fit the decentering correction of the radial distortion types (on) or not (off). "
                            "The setting of the starting platepar by default (off for a type which isn't radial). "
                            "It applies to the fitted type, also with -t: e.g. -t radial7-odd --decentering on "
                            "fits radial7-odd with the correction from no distortion. On with a type which isn't "
                            "radial is an error.")

    arg_parser.add_argument('--nproc', metavar='N_PROC', type=_positiveInt,
                            help="Number of parallel workers. All cores by default.")

    cml_args = arg_parser.parse_args(argv)

    #########################

    # Load the config file
    config = cr.loadConfigFromDirectory(cml_args.config, cml_args.dir_paths[0])

    # Print the progress
    getLogger("rmslogger", level="INFO")

    # The starting platepar and the platepar of the pointing, read as the processing reads them, are checked before
    #   the fit
    platepar = readPlatepar(cml_args.platepar, config.use_flat)
    if platepar is None:
        log.error("The starting platepar {:s} can't be read".format(cml_args.platepar))
        return 1

    pointing = None
    if cml_args.pointing:
        pointing = readPlatepar(cml_args.pointing, config.use_flat)
        if pointing is None:
            log.error("The platepar of the pointing {:s} can't be read".format(cml_args.pointing))
            return 1

    # The mask of the newest night, with which the quality control leaves out the masked parts of the image. The
    #   mask of the RMS directory isn't used, the nights may be those of another camera
    from RMS.Astrometry.NightCalibration import _mask
    newest_dir = max(cml_args.dir_paths, key=lambda dir_path: os.path.basename(os.path.normpath(dir_path)))
    mask = _mask(config, newest_dir, default_as_backup=False)

    # The fit, whose errors (e.g. no usable stars) end the program with a message
    try:
        fitted, fit_report = jointDistortionFit(cml_args.dir_paths, platepar, config,
                                                distortion_type=cml_args.type,
                                                holdout=(cml_args.holdoutdirs or cml_args.holdout),
                                                n_iter=cml_args.iter, snr_min=cml_args.snrmin,
                                                snr_min_v1=cml_args.snrminv1,
                                                max_stars=cml_args.maxstars, chunk_step=cml_args.step,
                                                match_radius=cml_args.radius, lim_mag=cml_args.limmag,
                                                bright_mag=cml_args.brightmag,
                                                nproc=cml_args.nproc,
                                                decentering=(None if cml_args.decentering is None
                                                             else cml_args.decentering == 'on'),
                                                holdout_chunks=cml_args.holdoutchunks,
                                                max_chunks=cml_args.maxchunks, qc=(not cml_args.noqc),
                                                mask=getattr(mask, 'img', None))

        # The fitted distortion with the pointing of the given platepar
        if pointing is not None:
            fitted, rms = transferPointing(fitted, pointing)
            log.info("Pointing of {:s} carried over, the two differ by {:.3f} px rms".format(cml_args.pointing,
                                                                                          rms))

    except ValueError as e:
        log.error("Joint distortion fit failed: {:s}".format(str(e)))
        return 1

    # Save the platepar and the report
    fitted.write(cml_args.out)
    report_path = os.path.splitext(cml_args.out)[0] + '_report.txt'
    with open(report_path, 'w') as f:
        f.write(formatReport(fit_report))

    print(formatReport(fit_report))
    print("Platepar written to {:s}, report to {:s}".format(cml_args.out, report_path))

    # A fit which fails its quality control ends with its own exit code
    if fit_report.get('qc') and (not fit_report['qc']['ok']):
        log.warning("The fit fails its quality control: {:s}".format(', '.join(fit_report['qc']['failed'])))
        return 2

    return 0


if __name__ == "__main__":

    sys.exit(main())
