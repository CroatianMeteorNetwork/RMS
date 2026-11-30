"""
Tests of Platepar.getPairedStarsSkyPositions, which gives the sky positions of the image stars during the plate
fits (once per evaluation of the cost of a fit).

All stars of an image share its time, so the Julian date is computed once and given to every star, and no
levels are given, as only the directions are used. Before, the time was converted once per star and the
magnitudes of all stars were computed and dropped. The sky positions, and so the fits, must be exactly as before:
the tests compare them with the earlier code (kept here as _skyPositionsPerStar) on several plate models and image
times, and a fit with each.
"""

import copy

import numpy as np
import pytest

import RMS.Astrometry.ApplyAstrometry
import RMS.Formats.Platepar
from RMS.Astrometry.Conversions import jd2Date
from RMS.Formats.Platepar import getPairedStarsSkyPositions
from Tests.test_RecalibrateLSQRefine import makeImage, makePlatepar


def _skyPositionsPerStar(img_x, img_y, jd, platepar):
    """ The sky positions of the image stars as computed before: the time tuple given once per star and a level
        of 1 per star, whose magnitudes are dropped.

    Arguments:
        img_x: [ndarray] Array of column values of the stars.
        img_y: [ndarray] Array of row values of the stars.
        jd: [float] Julian date for transformation.
        platepar: [Platepar instance] Platepar object.

    Return:
        (ra_array, dec_array): [tuple of ndarrays] Arrays of RA and Dec of stars on the image.
    """

    img_time = jd2Date(jd)
    _, ra_array, dec_array, _ = RMS.Astrometry.ApplyAstrometry.xyToRaDecPP(
        len(img_x)*[img_time], img_x, img_y, len(img_x)*[1], platepar, extinction_correction=False,
        precompute_pointing_corr=True
    )

    return ra_array, dec_array


def _platepar(variant):
    """ The platepar of the tests (a real 1280x720 calibration) changed to one of the plate models.

    Arguments:
        variant: [str] Name of the plate model (see PLATE_VARIANTS).

    Return:
        [Platepar] The platepar.
    """

    pp = makePlatepar()

    # Without the refraction and without the annual aberration
    if variant == "no_refraction":
        pp.refraction = False
        pp.aberration = False

    # The decentering correction of the radial distortion
    elif variant == "decentering":
        pp.decentering_corr = True
        pp.setDistortionType("radial7-odd", reset_params=False)
        pp.x_poly_fwd[-4:] = [1e-4, -2e-4, 3e-5, -1e-5]

    # A polynomial distortion with an unequal aspect
    elif variant == "poly3+radial":
        pp.setDistortionType("poly3+radial", reset_params=True)
        pp.x_poly_fwd[1] = 1e-3
        pp.y_poly_fwd[2] = -1e-3
        pp.equal_aspect = False

    # A plate that is not refracted, whose measurements are corrected afterwards (not used here, as the stars
    #   are not measurements, but it must not change the result)
    elif variant == "measurement_refraction":
        pp.refraction = False
        pp.measurement_apparent_to_true_refraction = True

    return pp


# Plate models of the tests
PLATE_VARIANTS = ["radial7-odd", "no_refraction", "decentering", "poly3+radial", "measurement_refraction"]

# Image times relative to the platepar (days): the reference time, a fraction of a millisecond later (the time
#   tuple keeps microseconds), and hours away from it
IMAGE_TIME_OFFSETS = [0.0, 1.2345e-9, 0.1234567891, -0.3]


@pytest.mark.parametrize("variant", PLATE_VARIANTS)
@pytest.mark.parametrize("dt_days", IMAGE_TIME_OFFSETS)
def test_sky_positions_identical_to_per_star_conversion(variant, dt_days):
    """ The sky positions are exactly those of the per-star conversion. Guard of unchanged behaviour (it also
        succeeds on the earlier code). """

    # Stars over the whole image, projected at the image time
    pp = _platepar(variant)
    _, rows = makeImage(pp, seed=1, n_stars=200)
    img_y, img_x = rows[:, 0], rows[:, 1]
    jd = pp.JD + dt_days

    # The positions from the earlier and the current code
    ra_ref, dec_ref = _skyPositionsPerStar(img_x, img_y, jd, pp)
    ra, dec = getPairedStarsSkyPositions(img_x, img_y, jd, pp)

    assert np.array_equal(ra, ra_ref)
    assert np.array_equal(dec, dec_ref)


def test_sky_positions_of_one_star_and_of_lists():
    """ A single star and stars given as lists give the same positions as the per-star conversion. Guard of
        unchanged behaviour. """

    pp = makePlatepar()
    jd = pp.JD + 0.05

    # One star given as a list, and stars at the corners and the centre given as lists
    for img_x, img_y in [([640.3], [360.7]), ([10.0, 1270.0, 640.0], [5.0, 715.0, 360.0])]:

        ra_ref, dec_ref = _skyPositionsPerStar(img_x, img_y, jd, pp)
        ra, dec = getPairedStarsSkyPositions(img_x, img_y, jd, pp)

        assert np.array_equal(ra, ra_ref)
        assert np.array_equal(dec, dec_ref)


def test_sky_positions_without_photometry(monkeypatch):
    """ The magnitudes, which the fits don't use, are not computed. """

    # A computation of the magnitudes fails the test
    def _noMagnitudes(*args, **kwargs):
        raise AssertionError("The magnitudes were computed")

    pp = makePlatepar()
    _, rows = makeImage(pp, seed=2, n_stars=50)

    monkeypatch.setattr(RMS.Astrometry.ApplyAstrometry, "calculateMagnitudes", _noMagnitudes)

    # The positions of all stars are still given
    ra, dec = getPairedStarsSkyPositions(rows[:, 1], rows[:, 0], pp.JD, pp)

    assert len(ra) == len(dec) == 50
    assert np.all(np.isfinite(ra)) and np.all(np.isfinite(dec))


def test_sky_positions_time_converted_once(monkeypatch):
    """ The time of the image is converted to a Julian date once, not once per star. """

    calls = []

    # Count the conversions of a time tuple to a Julian date, in the sky positions and in the projection
    def _countingDate2JD(date2JD):
        def _date2JD(*args, **kwargs):
            calls.append(args)
            return date2JD(*args, **kwargs)
        return _date2JD

    pp = makePlatepar()
    _, rows = makeImage(pp, seed=3, n_stars=50)

    monkeypatch.setattr(RMS.Formats.Platepar, "date2JD", _countingDate2JD(RMS.Formats.Platepar.date2JD))
    monkeypatch.setattr(RMS.Astrometry.ApplyAstrometry, "date2JD",
        _countingDate2JD(RMS.Astrometry.ApplyAstrometry.date2JD))

    # One conversion for the 50 stars
    getPairedStarsSkyPositions(rows[:, 1], rows[:, 0], pp.JD, pp)

    assert len(calls) == 1


@pytest.mark.parametrize("variant", ["radial7-odd", "decentering"])
def test_fit_identical_to_per_star_conversion(monkeypatch, variant):
    """ A fit of the pointing and the distortion on matched pairs, which projects the image stars to the sky in
        every evaluation, gives exactly the plate it gave with the per-star conversion. Guard of unchanged
        behaviour. """

    # Matched pairs of a synthetic image, a little after the reference time of the plate
    pp_true = _platepar(variant)
    catalog_stars, rows = makeImage(pp_true, seed=4, n_stars=80)
    img_stars = np.column_stack([rows[:, 1], rows[:, 0], rows[:, 2]])
    jd = pp_true.JD + 0.02

    # Start the fits from a plate off by a few pixels
    pp_start = copy.deepcopy(pp_true)
    pp_start.RA_d += 0.05
    pp_start.pos_angle_ref += 0.05
    pp_start.F_scale *= 1.002

    # The fit with the earlier per-star conversion, counting its calls to be sure the fit uses it
    calls = []

    def _countedSkyPositionsPerStar(*args):
        calls.append(1)
        return _skyPositionsPerStar(*args)

    pp_ref = copy.deepcopy(pp_start)
    with monkeypatch.context() as m:
        m.setattr(RMS.Formats.Platepar, "getPairedStarsSkyPositions", _countedSkyPositionsPerStar)
        pp_ref.fitAstrometry(jd, img_stars, catalog_stars)

    assert len(calls) > 0

    # The fit with the current one
    pp_new = copy.deepcopy(pp_start)
    pp_new.fitAstrometry(jd, img_stars, catalog_stars)

    # The same pointing, scale and distortion to the last bit
    for key in ["RA_d", "dec_d", "pos_angle_ref", "F_scale"]:
        assert getattr(pp_new, key) == getattr(pp_ref, key), key

    for key in ["x_poly_fwd", "y_poly_fwd", "x_poly_rev", "y_poly_rev"]:
        assert np.array_equal(getattr(pp_new, key), getattr(pp_ref, key)), key


def test_ransac_fit_identical_to_per_star_conversion(monkeypatch):
    """ The RANSAC fit (nearest catalog neighbours, use_nn_cost), which projects the image stars to the sky in
        every evaluation of its cost, gives exactly the plate and the pairs it gave with the per-star conversion.
        Guard of unchanged behaviour. """

    # A synthetic image with a radial5-odd plate, the fit starting from a pointing off by a few pixels, as after
    #   the plate solution in AutoPlatepar
    pp_true = makePlatepar()
    pp_true.asymmetry_corr = False
    pp_true.setDistortionType("radial5-odd", reset_params=True)
    catalog_stars, rows = makeImage(pp_true, seed=5, n_stars=60)
    img_stars = np.column_stack([rows[:, 1], rows[:, 0], rows[:, 2]])
    pp_start = copy.deepcopy(pp_true)
    pp_start.RA_d += 0.05
    pp_start.pos_angle_ref -= 0.05

    # The fit with the earlier per-star conversion
    pp_ref = copy.deepcopy(pp_start)
    with monkeypatch.context() as m:
        m.setattr(RMS.Formats.Platepar, "getPairedStarsSkyPositions", _skyPositionsPerStar)
        pairs_ref = pp_ref.fitAstrometry(pp_true.JD, img_stars, catalog_stars, first_platepar_fit=True,
            use_nn_cost=True)

    # The fit with the current one
    pp_new = copy.deepcopy(pp_start)
    pairs_new = pp_new.fitAstrometry(pp_true.JD, img_stars, catalog_stars, first_platepar_fit=True,
        use_nn_cost=True)

    # The fit found the stars, and both fits gave the same pairs and the same plate to the last bit
    assert pairs_new is not None
    assert all(np.array_equal(a, b) for a, b in zip(pairs_new, pairs_ref))

    for key in ["RA_d", "dec_d", "pos_angle_ref", "F_scale"]:
        assert getattr(pp_new, key) == getattr(pp_ref, key), key

    for key in ["x_poly_fwd", "y_poly_fwd", "x_poly_rev", "y_poly_rev"]:
        assert np.array_equal(getattr(pp_new, key), getattr(pp_ref, key)), key
