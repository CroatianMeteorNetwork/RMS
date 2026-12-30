""" Tests for the catalog preselection of the blend filter in RMS.Astrometry.StarFilters: the FOV radius in
    degrees and the cone around the image centre at the time of the image.
"""

from __future__ import print_function, division, absolute_import

import tracemalloc

import numpy as np
import pytest

import RMS.Astrometry.StarFilters as StarFilters
from RMS.Astrometry.ApplyAstrometry import xyToRaDecPP, raDecToXYPP
from RMS.Astrometry.Conversions import JD2HourAngle
from RMS.Astrometry.StarClasses import CatalogStar, PairedStars
from RMS.Formats.Platepar import Platepar


def _platepar(f_scale):
    """ A consistent platepar of a 1920x1080 camera: the reference pointing belongs to its own JD.

    Arguments:
        f_scale: [float] Plate scale (px/deg).

    Return:
        pp: [Platepar]
    """

    # Image size and plate scale, a reference pointing and the hour angle at its JD, at a mid-latitude site
    pp = Platepar()
    pp.X_res, pp.Y_res = 1920, 1080
    pp.F_scale = f_scale
    pp.JD = 2460000.5
    pp.RA_d, pp.dec_d = 100.0, 30.0
    pp.lat, pp.lon = 45.0, 15.0
    pp.Ho = JD2HourAngle(pp.JD)%360

    return pp


def _skyPositions(pp, jd, x, y):
    """ Sky positions (J2000) of the given pixels at the given time.

    Arguments:
        pp: [Platepar]
        jd: [float] Julian date.
        x: [ndarray] Image X coordinates (px).
        y: [ndarray] Image Y coordinates (px).

    Return:
        ra, dec: [tuple of ndarrays] (deg)
    """

    _, ra, dec, _ = xyToRaDecPP(len(x)*[jd], np.array(x, dtype=np.float64), np.array(y, dtype=np.float64),
        None, pp, extinction_correction=False, jd_time=True)

    return ra, dec


def _pairedStars(pp, jd, n=6):
    """ Isolated paired stars spread over the image, 300 px apart, with a FWHM of 3 px.

    Arguments:
        pp: [Platepar]
        jd: [float] Julian date of the image.

    Keyword arguments:
        n: [int] Number of stars. 6 by default.

    Return:
        paired_stars, x, y: [tuple] The PairedStars and the image coordinates of the stars (px).
    """

    # Positions spread over the image and their sky positions at the image time
    x = 300.0 + 250.0*np.arange(n)
    y = np.linspace(200.0, 880.0, n)
    ra, dec = _skyPositions(pp, jd, x, y)

    # Pairs with a FWHM of 3 px and a bright catalog magnitude
    paired_stars = PairedStars()
    for i in range(n):
        paired_stars.addPair(x[i], y[i], 3.0, 1000.0, CatalogStar(ra[i], dec[i], 3.0), snr=20.0)

    return paired_stars, x, y


def _catalog(ra, dec, mag=3.0):
    """ Catalog array (RA, Dec, mag) of the given stars.

    Arguments:
        ra: [ndarray] (deg)
        dec: [ndarray] (deg)

    Keyword arguments:
        mag: [float] Magnitude of every star. 3.0 by default.

    Return:
        catalog_stars: [ndarray] Shape (N, 3).
    """

    return np.column_stack([ra, dec, np.full(len(ra), mag)])


def testFovRadiusIsInDegrees():
    """ A 1920x1080 image at 27 px/deg has a half diagonal of about 40.8 deg, 61 deg with the 1.5 margin. """

    # A 1920x1080 image at 27 px/deg
    pp = _platepar(27.0)

    # Half of the image diagonal, converted from px to deg with the plate scale
    half_diagonal_deg = np.sqrt(1920**2 + 1080**2)/2/27.0

    # Without a margin the radius is the half diagonal, the default margin scales it by 1.5
    assert StarFilters.fovRadiusDeg(pp, margin=1.0) == pytest.approx(half_diagonal_deg)
    assert StarFilters.fovRadiusDeg(pp) == pytest.approx(1.5*half_diagonal_deg)
    assert StarFilters.fovRadiusDeg(pp) < 90.0


def testFovRadiusIsCappedForAllSky():
    """ An all-sky lens with a small plate scale is capped at 90 deg. """

    assert StarFilters.fovRadiusDeg(_platepar(4.0)) == 90.0


def testCatalogInFOVMaskRejectsStarsFarFromTheField():
    """ Stars near the image centre are kept, stars far from the field (behind the camera or beyond the FOV
        radius) are dropped.
    """

    # A 1920x1080 image at 27 px/deg
    pp = _platepar(27.0)

    # Two stars near the pointing, one on the other side of the sky and one 75 deg south of the pointing
    #   (the FOV radius with the margin is about 61 deg)
    catalog_ra = np.array([100.0, 110.0, 280.0, 100.0])
    catalog_dec = np.array([20.0, 25.0, -20.0, -45.0])

    in_fov = StarFilters.catalogInFOVMask(catalog_ra, catalog_dec, pp, pp.JD)

    assert in_fov.tolist() == [True, True, False, False]


@pytest.mark.parametrize("hours_after_reference", [0, 1, 2, 3, 6, 12])
def testCatalogInFOVMaskKeepsTheFieldAtTheImageTime(hours_after_reference):
    """ Every star in the image is kept, however far the image time is from the platepar's JD. A fixed
        camera sees the sky move by about 15 deg in RA per hour, so a cone around the reference pointing would
        lose the field of a narrow lens within a few hours.
    """

    # A narrow lens and an image time hours after the reference time of the platepar
    pp = _platepar(80.0)
    jd = pp.JD + hours_after_reference/24.0

    # Sky positions of a pixel grid over the whole image at the image time
    xs, ys = np.meshgrid(np.linspace(0, pp.X_res - 1, 40), np.linspace(0, pp.Y_res - 1, 24))
    ra, dec = _skyPositions(pp, jd, xs.ravel(), ys.ravel())

    assert np.all(StarFilters.catalogInFOVMask(ra, dec, pp, jd))


@pytest.mark.parametrize("hours_after_reference", [0, 3, 6, 12])
def testBlendedStarFoundHoursFromTheReferenceTime(hours_after_reference):
    """ A catalog neighbour 2 px from a paired star marks it as blended at any image time. The neighbour must
        not be dropped by the FOV preselection when the image is hours away from the platepar's JD.
    """

    # Isolated paired stars at an image time hours after the reference time of the platepar
    pp = _platepar(27.0)
    jd = pp.JD + hours_after_reference/24.0

    paired_stars, x, y = _pairedStars(pp, jd)

    # The catalog has the paired stars and one neighbour 2 px from the first star (within 2x FWHM)
    ra, dec = _skyPositions(pp, jd, np.append(x, x[0] + 2.0), np.append(y, y[0]))
    catalog_stars = _catalog(ra, dec)

    # Filter with a limiting magnitude which includes every catalog star
    filtered, removed = StarFilters.filterBlendedStars(paired_stars, catalog_stars, pp, jd, 6.0)

    # Only the first star is blended
    assert removed == 1
    assert [p[0] for p in filtered.paired_stars] == x[1:].tolist()


def testStarsBeyondTheFieldAreNotBlendNeighbours(monkeypatch):
    """ A catalog star far outside the field which the projection folds onto the image next to a paired star
        (as a fitted distortion can do for directions far from the field) is not a blend neighbour. Stars
        between the FOV radius and 90 deg from the centre were not dropped before, as the radius was always 90
        deg.
    """

    # A narrow lens: the FOV radius with the margin is about 21 deg
    pp = _platepar(80.0)
    jd = pp.JD

    # Isolated paired stars, the catalog has them too
    paired_stars, x, y = _pairedStars(pp, jd)
    ra, dec = _skyPositions(pp, jd, x, y)

    # A star 60 deg south of the image centre, far outside the field but in front of the camera
    ra_c, dec_c = _skyPositions(pp, jd, [pp.X_res/2.0], [pp.Y_res/2.0])
    far_ra, far_dec = ra_c[0], dec_c[0] - 60.0

    catalog_stars = _catalog(np.append(ra, far_ra), np.append(dec, far_dec))

    # Projection which folds the far star onto the image, 2 px from the first paired star
    def foldingProjection(ra_data, dec_data, jd_data, platepar, **kwargs):
        cat_x, cat_y = raDecToXYPP(ra_data, dec_data, jd_data, platepar, **kwargs)

        # Move the far star (if it is projected) next to the first paired star
        far = np.isclose(np.asarray(ra_data), far_ra) & np.isclose(np.asarray(dec_data), far_dec)
        cat_x = np.where(far, x[0] + 2.0, cat_x)
        cat_y = np.where(far, y[0], cat_y)

        return cat_x, cat_y

    # Filter with the folding projection
    monkeypatch.setattr(StarFilters, 'raDecToXYPP', foldingProjection)

    filtered, removed = StarFilters.filterBlendedStars(paired_stars, catalog_stars, pp, jd, 6.0)

    # No star is blended, the far star was dropped before the projection
    assert removed == 0
    assert len(filtered) == len(paired_stars)


def _filterOnPixels(monkeypatch, star_xy, fwhm, catalog_xy):
    """ Run the blend filter on given image positions: the sky coordinates are the pixels, so that the
        projection and the cone of the field do not matter.

    Arguments:
        monkeypatch: [pytest fixture]
        star_xy: [ndarray] Image coordinates of the paired stars, one (x, y) row per star (px).
        fwhm: [ndarray] FWHM of the paired stars (px).
        catalog_xy: [ndarray] Image coordinates of the catalog stars, one (x, y) row per star (px).

    Return:
        kept: [list] Indices of the paired stars which are not blended.
    """

    monkeypatch.setattr(StarFilters, 'raDecToXYPP', lambda ra, dec, jd, pp: (np.array(ra), np.array(dec)))
    monkeypatch.setattr(StarFilters, 'catalogInFOVMask', lambda ra, *args: np.ones(len(ra), dtype=bool))

    # The index of the star is kept in its intensity
    paired_stars = PairedStars()
    for i, (x, y) in enumerate(star_xy):
        paired_stars.addPair(x, y, fwhm[i], i, CatalogStar(x, y, 3.0), snr=10.0, saturated=False)

    catalog = np.column_stack([catalog_xy, np.full(len(catalog_xy), 3.0)])
    filtered, _ = StarFilters.filterBlendedStars(paired_stars, catalog, None, 2460000.5, 5.0)

    return [star[3] for star in filtered.paired_stars]


def testBlendsAreTheOnesOfAllDistances(monkeypatch):
    """ The blended stars have to be the ones found by comparing every star with every catalog star. """

    # A crowded field with the stars themselves in the catalog and a different FWHM for every star
    rng = np.random.RandomState(1)
    star_xy = rng.uniform(0, 1000, (300, 2))
    fwhm = rng.uniform(1.0, 6.0, 300)
    catalog_xy = np.vstack([star_xy, rng.uniform(0, 1000, (5000, 2))])

    dist = np.sqrt(np.sum((star_xy[:, np.newaxis] - catalog_xy[np.newaxis])**2, axis=2))
    blended = np.any((dist > 0.1) & (dist < 2.0*fwhm[:, np.newaxis]), axis=1)

    # The field has both kinds of stars
    assert 50 < np.sum(blended) < 250
    assert _filterOnPixels(monkeypatch, star_xy, fwhm, catalog_xy) == list(np.where(~blended)[0])


def testNeighbourBehindDuplicateEntriesIsFound(monkeypatch):
    """ Several catalog entries at the position of a star must not hide a neighbour further away. """

    star_xy = np.array([[100.0*(i + 1), 500.0] for i in range(6)])
    duplicates = star_xy[2] + np.array([[0.0, 0.0], [0.01, 0.0], [0.0, 0.01], [0.01, 0.01], [0.02, 0.0]])
    catalog_xy = np.vstack([star_xy, duplicates, star_xy[2] + [4.5, 0.0]])

    assert _filterOnPixels(monkeypatch, star_xy, np.full(6, 3.0), catalog_xy) == [0, 1, 3, 4, 5]


def testStarsWithoutAPositionOrFwhmAreKept(monkeypatch):
    """ A catalog star which cannot be projected and a paired star without a FWHM have no neighbours. """

    star_xy = np.array([[100.0*(i + 1), 500.0] for i in range(6)])
    fwhm = np.array([3.0, np.nan, 3.0, 0.0, 3.0, 3.0])
    catalog_xy = np.vstack([star_xy, star_xy + [2.0, 0.0], [[np.nan, np.nan], [np.inf, 500.0]]])

    assert _filterOnPixels(monkeypatch, star_xy, fwhm, catalog_xy) == [1, 3]


def testMemoryStaysSmallWithADeepCatalog(monkeypatch):
    """ The memory must not grow with the number of stars times the number of catalog stars. """

    # All distances would take 1.6 GB for one table
    rng = np.random.RandomState(2)
    star_xy = rng.uniform(0, 1900, (1000, 2))
    catalog_xy = np.vstack([star_xy, rng.uniform(-20000, 20000, (200000, 2))])

    tracemalloc.start()
    try:
        _filterOnPixels(monkeypatch, star_xy, np.full(1000, 3.0), catalog_xy)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()

    assert peak < 150e6
