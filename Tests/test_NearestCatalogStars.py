"""
Tests of Platepar.nearestCatalogStars, which finds the nearest catalog star of every detected star in the RANSAC fit
(the scoring of every iteration on all stars, and the pairs of the final fit).

It used to be the row-wise argmin and min of the full matrix of angular separations between the detected and the
catalog stars; now a KD-tree finds the nearest star and only near ties get their full row. The indices and the
separations must be exactly those of the matrix (kept here as _nearestByMatrix), including the first of equal
separations, the detected stars without a position and a catalog star without one, and a RANSAC fit must give the
same plate and pairs as with the matrix.
"""

import copy

import numpy as np
import pytest

import RMS.Formats.Platepar
from RMS.Formats.Platepar import NEAREST_CATALOG_MARGIN, nearestCatalogStars
from RMS.Math import angularSeparation
from Tests.test_RecalibrateLSQRefine import makeImage, makePlatepar


def _nearestByMatrix(ra_det, dec_det, ra_cat, dec_cat):
    """ The nearest catalog stars as computed before: the argmin and the min of the full separation matrix.

    Arguments:
        ra_det: [ndarray] Right ascensions of the detected stars (deg).
        dec_det: [ndarray] Declinations of the detected stars (deg).
        ra_cat: [ndarray] Right ascensions of the catalog stars (deg).
        dec_cat: [ndarray] Declinations of the catalog stars (deg).

    Return:
        (nearest_indices, nearest_sep): [tuple of ndarrays] Index of the nearest catalog star and the separation
            (radians) for every detected star.
    """

    ra_det_rad = np.radians(ra_det)[:, np.newaxis]
    dec_det_rad = np.radians(dec_det)[:, np.newaxis]
    ra_cat_rad = np.radians(ra_cat)[np.newaxis, :]
    dec_cat_rad = np.radians(dec_cat)[np.newaxis, :]
    sep_matrix = angularSeparation(ra_det_rad, dec_det_rad, ra_cat_rad, dec_cat_rad)

    return np.argmin(sep_matrix, axis=1), np.min(sep_matrix, axis=1)


def _assertSameAsMatrix(ra_det, dec_det, ra_cat, dec_cat):
    """ Check that the nearest catalog stars are exactly those of the matrix (NaN separations compare equal). """

    idx_ref, sep_ref = _nearestByMatrix(ra_det, dec_det, ra_cat, dec_cat)
    idx, sep = nearestCatalogStars(ra_det, dec_det, ra_cat, dec_cat)

    np.testing.assert_array_equal(idx, idx_ref)
    np.testing.assert_array_equal(sep, sep_ref)
    assert idx.dtype == idx_ref.dtype


def _field(rng, ra_c, dec_c, radius, n):
    """ Random sky positions (deg) within a radius of a centre, in a box of the tangent plane. """

    dx, dy = rng.uniform(-radius, radius, (2, n))
    dec = np.clip(dec_c + dy, -90.0, 90.0)
    ra = (ra_c + dx/np.maximum(np.cos(np.radians(dec)), 0.05))%360

    return ra, dec


# Field centres (RA, Dec): an ordinary field, one across RA = 0, and one at the north celestial pole
FIELD_CENTRES = [(120.0, 20.0), (0.5, -30.0), (45.0, 89.0)]


@pytest.mark.parametrize("ra_c, dec_c", FIELD_CENTRES)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_nearest_identical_to_matrix(ra_c, dec_c, seed):
    """ Detected stars near catalog stars (with false detections far from any) in fields of 40 deg get exactly the
        nearest stars and separations of the matrix. Guard of unchanged behaviour. """

    rng = np.random.default_rng(seed)
    ra_cat, dec_cat = _field(rng, ra_c, dec_c, 20.0, 2000)

    # Detections within an arcminute of a catalog star, and false detections anywhere in the field
    pick = rng.choice(len(ra_cat), 250, replace=False)
    ra_det = ra_cat[pick] + rng.normal(0, 1/60, 250)
    dec_det = np.clip(dec_cat[pick] + rng.normal(0, 1/60, 250), -90.0, 90.0)
    ra_false, dec_false = _field(rng, ra_c, dec_c, 20.0, 50)

    _assertSameAsMatrix(np.concatenate([ra_det, ra_false])%360, np.concatenate([dec_det, dec_false]),
                        ra_cat, dec_cat)


def test_nearest_ties_decided_as_matrix():
    """ Duplicated catalog stars, a detection on a catalog star and detections halfway between two catalog stars
        (equal separations up to the rounding) get the star the matrix gives: the first of equal separations. Guard
        of unchanged behaviour. """

    rng = np.random.default_rng(3)
    ra_cat, dec_cat = _field(rng, 200.0, 10.0, 10.0, 300)

    # Catalog stars listed twice (the second copy later in the list) and one three times
    dup = rng.choice(300, 20, replace=False)
    ra_cat = np.concatenate([ra_cat, ra_cat[dup], ra_cat[dup[:1]]])
    dec_cat = np.concatenate([dec_cat, dec_cat[dup], dec_cat[dup[:1]]])

    # Detections on the duplicated stars, exactly on some catalog stars, and halfway between two catalog stars
    #   (at the midpoint on the sky, and nudged by a fraction of the margin to either side)
    ra_mid = (ra_cat[:20] + ra_cat[20:40])/2
    dec_mid = (dec_cat[:20] + dec_cat[20:40])/2
    nudge = NEAREST_CATALOG_MARGIN*np.degrees(1.0)*rng.uniform(-0.5, 0.5, 20)
    ra_det = np.concatenate([ra_cat[dup] + 1e-4, ra_cat[40:60], ra_mid, ra_mid + nudge])
    dec_det = np.concatenate([dec_cat[dup], dec_cat[40:60], dec_mid, dec_mid])

    _assertSameAsMatrix(ra_det, dec_det, ra_cat, dec_cat)


def test_nearest_without_positions_as_matrix():
    """ Detected stars without a finite position get index 0 and a NaN separation, a single catalog star is the
        nearest of all, and a catalog star without a position makes all separations NaN, as in the matrix. Guard of
        unchanged behaviour. """

    rng = np.random.default_rng(4)
    ra_cat, dec_cat = _field(rng, 80.0, -50.0, 5.0, 100)
    ra_det, dec_det = _field(rng, 80.0, -50.0, 5.0, 30)

    # Detected stars without a position, in RA, in Dec or in both
    ra_det[[2, 7]] = np.nan
    dec_det[[7, 11]] = np.nan
    ra_det[15] = np.inf
    _assertSameAsMatrix(ra_det, dec_det, ra_cat, dec_cat)

    # No detected star with a position, and no detected stars at all
    _assertSameAsMatrix(np.full(3, np.nan), np.full(3, np.nan), ra_cat, dec_cat)
    _assertSameAsMatrix(np.zeros(0), np.zeros(0), ra_cat, dec_cat)

    # A single catalog star
    _assertSameAsMatrix(ra_det, dec_det, ra_cat[:1], dec_cat[:1])

    # A catalog star without a position
    ra_cat_nan = ra_cat.copy()
    ra_cat_nan[5] = np.nan
    _assertSameAsMatrix(ra_det, dec_det, ra_cat_nan, dec_cat)


def test_nearest_uses_full_rows_only_for_ties(monkeypatch):
    """ The full rows of the separation matrix are computed only for the detected stars with a near tie, not for
        all stars (the point of the KD-tree). """

    rng = np.random.default_rng(5)
    ra_cat, dec_cat = _field(rng, 300.0, 40.0, 10.0, 500)

    # 100 detections near a catalog star, and one near a catalog star listed twice (a tie)
    ra_cat, dec_cat = np.append(ra_cat, ra_cat[100]), np.append(dec_cat, dec_cat[100])
    ra_det, dec_det = ra_cat[:101] + 1e-3, dec_cat[:101]

    # Record the shapes of the separations computed
    shapes = []

    def _recordingAngularSeparation(*args):
        sep = angularSeparation(*args)
        shapes.append(np.shape(sep))
        return sep

    monkeypatch.setattr(RMS.Formats.Platepar, "angularSeparation", _recordingAngularSeparation)
    nearestCatalogStars(ra_det, dec_det, ra_cat, dec_cat)

    # The 100 clear stars as one vector of their nearest stars, at most the one tie as a full row
    assert (100, ) in shapes
    assert all((len(shape) == 1) or (shape[0] <= 1) for shape in shapes)


def _ransacFit(pp_start, jd, img_stars, catalog_stars, **kwargs):
    """ The RANSAC fit (use_nn_cost) of a copy of the platepar; return the platepar and the pairs. """

    pp = copy.deepcopy(pp_start)
    pairs = pp.fitAstrometry(jd, img_stars, catalog_stars, first_platepar_fit=True, use_nn_cost=True, **kwargs)

    return pp, pairs


@pytest.mark.parametrize("final_catalog", [False, True])
def test_ransac_fit_identical_to_matrix(monkeypatch, final_catalog):
    """ The RANSAC fit, with false detections and catalog stars that were not detected (one listed twice), gives
        exactly the plate and the pairs it gave with the separation matrix, also with a deeper catalog for its last
        stage. Guard of unchanged behaviour. """

    # A synthetic image with a radial5-odd plate, the fit starting from a pointing off by a few pixels, as after
    #   the plate solution in AutoPlatepar
    pp_true = makePlatepar()
    pp_true.asymmetry_corr = False
    pp_true.setDistortionType("radial5-odd", reset_params=True)
    catalog_stars, rows = makeImage(pp_true, seed=6, n_stars=80)
    rng = np.random.default_rng(6)

    # False detections, and catalog stars around the field that were not detected (one listed twice)
    false_stars = np.column_stack([rng.uniform(0, pp_true.X_res, 15), rng.uniform(0, pp_true.Y_res, 15),
                                   rng.uniform(100, 1000, 15)])
    img_stars = np.vstack([np.column_stack([rows[:, 1], rows[:, 0], rows[:, 2]]), false_stars])
    ra_more, dec_more = _field(rng, pp_true.RA_d, pp_true.dec_d, 30.0, 200)
    more_stars = np.column_stack([ra_more, dec_more, rng.uniform(5.0, 6.5, 200)])
    catalog_stars = np.vstack([catalog_stars, more_stars, catalog_stars[3:4]])

    # The deeper catalog of the last stage: more faint stars
    kwargs = {}
    if final_catalog:
        ra_deep, dec_deep = _field(rng, pp_true.RA_d, pp_true.dec_d, 30.0, 400)
        deep_stars = np.column_stack([ra_deep, dec_deep, rng.uniform(6.5, 7.5, 400)])
        kwargs['final_catalog_stars'] = np.vstack([catalog_stars, deep_stars])

    pp_start = copy.deepcopy(pp_true)
    pp_start.RA_d += 0.05
    pp_start.pos_angle_ref -= 0.05

    # The fit with the separation matrix, counting its calls to be sure the fit uses it
    calls = []

    def _countedNearestByMatrix(*args):
        calls.append(1)
        return _nearestByMatrix(*args)

    with monkeypatch.context() as m:
        m.setattr(RMS.Formats.Platepar, "nearestCatalogStars", _countedNearestByMatrix)
        pp_ref, pairs_ref = _ransacFit(pp_start, pp_true.JD, img_stars, catalog_stars, **kwargs)

    assert len(calls) > 1

    # The fit with the KD-tree
    pp_new, pairs_new = _ransacFit(pp_start, pp_true.JD, img_stars, catalog_stars, **kwargs)

    # The fit found the stars, and both fits gave the same pairs and the same plate to the last bit
    assert pairs_new is not None
    assert all(np.array_equal(a, b) for a, b in zip(pairs_new, pairs_ref))

    for key in ["RA_d", "dec_d", "pos_angle_ref", "F_scale"]:
        assert getattr(pp_new, key) == getattr(pp_ref, key), key

    for key in ["x_poly_fwd", "y_poly_fwd", "x_poly_rev", "y_poly_rev"]:
        assert np.array_equal(getattr(pp_new, key), getattr(pp_ref, key)), key
