"""
Star filtering functions for astrometry operations.

This module provides functions to filter paired stars based on various criteria:
- Photometric outliers (magnitude residuals)
- Blended stars (nearby bright neighbors)
- High FWHM stars (poor PSF quality)

These functions are used by both SkyFit2 and AutoPlatepar.
"""

from __future__ import print_function, division, absolute_import

import numpy as np
from scipy.spatial import cKDTree

from RMS.Astrometry.StarClasses import PairedStars
from RMS.Astrometry.ApplyAstrometry import extinctionCorrectionTrueToApparent, raDecToXYPP, xyToRaDecPP
from RMS.Math import angularSeparationDeg


# Default filtering parameters
DEFAULT_PHOTOMETRIC_SIGMA = 2.5
DEFAULT_BLEND_FWHM_MULT = 2.0  # Multiplier of FWHM for blending detection radius
DEFAULT_BLEND_MAG_MARGIN = 0.3  # Margin above limiting magnitude for blend check

# Multiplicative margin on the FOV radius used when catalog stars are preselected
DEFAULT_FOV_RADIUS_MARGIN = 1.5


def fovRadiusDeg(platepar, margin=DEFAULT_FOV_RADIUS_MARGIN):
    """ Estimate the angular radius of the field of view from the platepar.

    Half of the image diagonal is converted from pixels to degrees with the plate scale. The result is capped
    at 90 deg, as nothing further than that from the pointing can be in front of the camera.

    Arguments:
        platepar: [Platepar] Platepar with X_res, Y_res (px) and F_scale (px/deg).

    Keyword arguments:
        margin: [float] Multiplicative margin on the radius. 1.5 by default, i.e. a 50% margin.

    Return:
        fov_radius: [float] FOV radius (deg), at most 90 deg.
    """

    # Half of the image diagonal in pixels
    half_diagonal_px = np.sqrt(platepar.X_res**2 + platepar.Y_res**2)/2

    # Convert it to degrees with the plate scale (px/deg) and apply the margin
    fov_radius = margin*half_diagonal_px/abs(platepar.F_scale)

    return min(fov_radius, 90.0)


def catalogInFOVMask(catalog_ra, catalog_dec, platepar, jd, margin=DEFAULT_FOV_RADIUS_MARGIN):
    """ Select the catalog stars within the FOV radius around the direction of the image centre at the given
        time.

    This is used before catalog stars are projected to image coordinates, as stars far outside the field (behind
    the camera in particular) can otherwise project to valid-looking pixel positions.

    The cone is centred on the sky position of the image centre at jd, not on the reference pointing of the
    platepar (RA_d, dec_d), which belongs to platepar.JD. For a fixed camera the field moves by about 15 deg in
    RA per hour, so a cone around the reference pointing would miss the field of a narrow lens a few hours
    away from the reference time.

    Arguments:
        catalog_ra: [ndarray] Catalog right ascensions (deg, J2000).
        catalog_dec: [ndarray] Catalog declinations (deg, J2000).
        platepar: [Platepar] Platepar of the image.
        jd: [float] Julian date of the image.

    Keyword arguments:
        margin: [float] Multiplicative margin on the FOV radius. 1.5 by default.

    Return:
        in_fov: [ndarray of bool] True for the catalog stars within the FOV radius.
    """

    # J2000 direction of the image centre at the time of the image, the frame of the catalog
    _, ra_centre, dec_centre, _ = xyToRaDecPP([jd], [platepar.X_res/2.0], [platepar.Y_res/2.0], None,
        platepar, extinction_correction=False, jd_time=True)

    # Angular distance from the image centre to every catalog star
    ang_dist_deg = angularSeparationDeg(ra_centre[0], dec_centre[0], np.asarray(catalog_ra),
        np.asarray(catalog_dec))

    return ang_dist_deg < fovRadiusDeg(platepar, margin=margin)


def filterPhotometricOutliers(paired_stars, platepar, jd, sigma_threshold=DEFAULT_PHOTOMETRIC_SIGMA,
                               verbose=False):
    """
    Filter paired_stars by removing photometric outliers.

    Stars whose magnitude residuals (catalog - instrumental) deviate by more than
    sigma_threshold standard deviations from the median are removed.

    Arguments:
        paired_stars: [PairedStars] Paired stars object.
        platepar: [Platepar] Current platepar for extinction correction.
        jd: [float] Julian date.

    Keyword arguments:
        sigma_threshold: [float] Number of standard deviations for outlier detection.
            Default is 2.5.
        verbose: [bool] Print filtering info. Default is False.

    Returns:
        new_paired_stars: [PairedStars] Filtered paired stars.
        removed_count: [int] Number of stars removed.
    """
    if len(paired_stars) < 10:
        return paired_stars, 0

    residuals = []
    valid_indices = []
    ra_list = []
    dec_list = []

    for i, (x, y, fwhm, intens_acc, obj, snr, saturated) in enumerate(paired_stars.paired_stars):
        if saturated:
            continue

        if hasattr(obj, 'pick_type') and obj.pick_type == "geopoint":
            continue

        ra, dec, cat_mag = obj.coords()

        if intens_acc <= 0 or np.isnan(intens_acc) or np.isinf(intens_acc):
            continue

        inst_mag = -2.5 * np.log10(intens_acc)

        residuals.append((cat_mag, inst_mag))
        valid_indices.append(i)
        ra_list.append(ra)
        dec_list.append(dec)

    if len(residuals) < 5:
        return paired_stars, 0

    cat_mags = np.array([r[0] for r in residuals])
    inst_mags = np.array([r[1] for r in residuals])

    cat_mags_corrected = extinctionCorrectionTrueToApparent(cat_mags, ra_list, dec_list, jd, platepar)

    mag_residuals = cat_mags_corrected - inst_mags

    median = np.median(mag_residuals)
    std = np.std(mag_residuals)

    if std < 0.01:
        return paired_stars, 0

    outlier_mask = np.abs(mag_residuals - median) > sigma_threshold * std
    outlier_indices = set(valid_indices[i] for i, is_outlier in enumerate(outlier_mask) if is_outlier)

    if len(outlier_indices) > 0:
        new_paired_stars = PairedStars()
        for i, (x, y, fwhm, intens_acc, obj, snr, saturated) in enumerate(paired_stars.paired_stars):
            if i not in outlier_indices:
                new_paired_stars.addPair(x, y, fwhm, intens_acc, obj, snr, saturated)

        if verbose:
            print("  Removed {:d} photometric outliers (>{:.1f} sigma)".format(
                len(outlier_indices), sigma_threshold))

        return new_paired_stars, len(outlier_indices)

    return paired_stars, 0


def filterBlendedStars(paired_stars, catalog_stars, platepar, jd, lim_mag,
                       fwhm_mult=DEFAULT_BLEND_FWHM_MULT,
                       mag_margin=DEFAULT_BLEND_MAG_MARGIN, verbose=False):
    """
    Filter paired_stars by removing likely blended stars.

    A star is considered blended if there are other catalog stars (brighter than
    lim_mag + mag_margin) within fwhm_mult * FWHM pixels of the star.

    Arguments:
        paired_stars: [PairedStars] Paired stars object.
        catalog_stars: [ndarray] Full catalog stars array with columns [ra, dec, mag, ...].
        platepar: [Platepar] Platepar for coordinate conversion.
        jd: [float] Julian date.
        lim_mag: [float] Current limiting magnitude for star detection.

    Keyword arguments:
        fwhm_mult: [float] Multiplier of the star's FWHM for blend detection radius.
            Default is 2.0.
        mag_margin: [float] Margin above lim_mag - only consider catalog stars
            brighter than (lim_mag + mag_margin). Default is 0.3.
        verbose: [bool] Print filtering info. Default is False.

    Returns:
        new_paired_stars: [PairedStars] Filtered paired stars.
        removed_count: [int] Number of stars removed.
    """
    if len(paired_stars) < 5 or catalog_stars is None:
        return paired_stars, 0

    # Only consider catalog stars bright enough to be detectable
    max_mag = lim_mag + mag_margin
    bright_mask = catalog_stars[:, 2] < max_mag

    if np.sum(bright_mask) == 0:
        return paired_stars, 0

    # Get bright catalog star coordinates
    catalog_ra = catalog_stars[bright_mask, 0]
    catalog_dec = catalog_stars[bright_mask, 1]

    # Keep only the stars within the FOV radius plus a margin around the image centre at the image time. This
    #   prevents false positives from stars far outside the field (behind the camera in particular) that could
    #   project to valid-looking pixel coordinates
    in_fov = catalogInFOVMask(catalog_ra, catalog_dec, platepar, jd)
    catalog_ra = catalog_ra[in_fov]
    catalog_dec = catalog_dec[in_fov]

    if len(catalog_ra) == 0:
        return paired_stars, 0

    # Convert FOV-filtered catalog stars to pixel coordinates
    catalog_x, catalog_y = raDecToXYPP(catalog_ra, catalog_dec, jd, platepar)

    blended_indices = set()

    # Collect matched star data for batch projection
    check_indices = []
    matched_ra_list = []
    matched_dec_list = []
    blend_radii = []
    for i, (x, y, fwhm, intens_acc, obj, snr, saturated) in enumerate(paired_stars.paired_stars):
        if hasattr(obj, 'pick_type') and obj.pick_type == "geopoint":
            continue
        ra, dec, mag = obj.coords()
        check_indices.append(i)
        matched_ra_list.append(ra)
        matched_dec_list.append(dec)
        blend_radii.append(fwhm_mult * fwhm)

    if len(check_indices) > 0:
        # Batch project all matched stars to pixel coordinates in one call
        all_matched_x, all_matched_y = raDecToXYPP(
            np.array(matched_ra_list), np.array(matched_dec_list), jd, platepar)
        blend_radii = np.array(blend_radii)

        # Leave out positions which are not finite, they have no neighbours and cannot be searched
        catalog_xy = np.column_stack([catalog_x, catalog_y])
        catalog_xy = catalog_xy[np.all(np.isfinite(catalog_xy), axis=1)]
        matched_xy = np.column_stack([all_matched_x, all_matched_y])
        searchable = np.all(np.isfinite(matched_xy), axis=1) & np.isfinite(blend_radii) & (blend_radii > 0)

        # Find the catalog stars within the blend radius of every matched star. The tree only returns the
        #   close ones, while a table of all distances takes gigabytes with a deep catalog
        neighbours = [[] for _ in check_indices]
        if (len(catalog_xy) > 0) and np.any(searchable):
            found = cKDTree(catalog_xy).query_ball_point(matched_xy[searchable], blend_radii[searchable])
            for k, neighbour_indices in zip(np.where(searchable)[0], found):
                neighbours[k] = neighbour_indices

        # A star is blended if any of them is not the star itself (its own catalog entry is within 0.1 px)
        for k, idx in enumerate(check_indices):
            dist = np.sqrt(np.sum((catalog_xy[neighbours[k]] - matched_xy[k])**2, axis=1))
            if np.any((dist > 0.1) & (dist < blend_radii[k])):
                blended_indices.add(idx)

    if len(blended_indices) > 0:
        new_paired_stars = PairedStars()
        for i, (x, y, fwhm, intens_acc, obj, snr, saturated) in enumerate(paired_stars.paired_stars):
            if i not in blended_indices:
                new_paired_stars.addPair(x, y, fwhm, intens_acc, obj, snr, saturated)

        if verbose:
            print("  Removed {:d} blended stars (catalog neighbors within {:.1f}x FWHM, mag < {:.1f})".format(
                len(blended_indices), fwhm_mult, max_mag))

        return new_paired_stars, len(blended_indices)

    return paired_stars, 0
