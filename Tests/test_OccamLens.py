""" Tests of the Occam-Bayes lens (RMS/Astrometry/OccamLens.py), the lens model which takes only as much
distortion as the stars ask for.

- The two directions of the lens (sky to image and image to sky) are the exact inverse of each other, and the
  directions of the stars are those in which a platepar sees them.
- The fit finds the pointing and the lens of a synthetic camera from a few stars, also of an all-sky one, and
  whatever the platepar was before. A simple lens takes fewer parameters than a complicated one.
- What a handful of stars cannot tell, their error and the form of the radius, is taken as usual. With enough
  stars it is theirs.
- Stars paired with the wrong catalog star do not spoil the fit. If they are too few to tell which one is
  wrong, there is no lens.
- A camera with its optical centre far from the middle of the image needs more stars, and the lens says it.
- The platepar of the fit is an ordinary radial7-odd one: it is written and read, its two directions agree and
  it keeps the settings which the fit does not decide.
- The platepar follows the lens, also in an upright image. When it cannot, the lens says it.
- Stars which give no lens raise an error and leave the platepar as it was.
- With 8 of the real stars of the example station AU000A the other ones fall where they were measured.
"""

from __future__ import print_function, division, absolute_import

import copy
import os
import tarfile

import numpy as np
import pytest

from RMS.Astrometry import OccamLens
from RMS.Astrometry.ApplyAstrometry import raDecToXYPP, xyToRaDecPP
from RMS.Astrometry.Conversions import JD2HourAngle, JD2LST
from RMS.Formats.Platepar import Platepar


REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATIONS_ARCHIVE = os.path.join(REPO_DIR, "Tests", "ExampleStationData", "stations.tar.bz2")
PLATEPAR_MEMBER = "Stations/AU000A/platepar_cmn2010.cal"

JD = 2461070.9

# The distortion of the synthetic camera as radial7-odd: centre, aspect, asymmetry (amount and direction) and
#   the radial coefficients
DISTORTION = [0.02, -0.03, 0.004, 0.01, 0.3, -0.12, 0.02, -0.003]


def makeCamera(distortion=DISTORTION, f_scale=14.0, x_res=1280, y_res=720, zenith_dist=40.0):
    """ A synthetic camera.

    Keyword arguments:
        distortion: [list] Coefficients of the radial7-odd distortion.
        f_scale: [float] Scale of the image (px/deg).
        x_res: [int] Image width (px).
        y_res: [int] Image height (px).
        zenith_dist: [float] Distance of the pointing from the zenith (deg).

    Return:
        [Platepar] The platepar of the camera, which takes the sky to the image as the exact inverse of its
            forward distortion.
    """

    pp = Platepar()
    pp.lat, pp.lon, pp.elev = 45.0, 15.0, 300.0
    pp.X_res, pp.Y_res = x_res, y_res
    pp.JD = JD
    pp.Ho = JD2HourAngle(JD)
    pp.RA_d = JD2LST(JD, pp.lon)[0]
    pp.dec_d = pp.lat - zenith_dist
    pp.pos_angle_ref = 30.0
    pp.F_scale = f_scale

    pp.equal_aspect = False
    pp.asymmetry_corr = True
    pp.setDistortionType("radial7-odd", reset_params=True)
    pp.x_poly_fwd = np.array(distortion)
    pp.x_poly_rev = np.array(distortion)
    pp.exact_reverse = True
    pp.updateRefAltAz()

    return pp


def makeStars(pp, n_stars, seed=0, error=0.1, radius=None):
    """ Stars spread at random over the image of a camera.

    Arguments:
        pp: [Platepar] Platepar of the camera.
        n_stars: [int] Number of stars.

    Keyword arguments:
        seed: [int] Seed of the random numbers.
        error: [float] Error of the measured image coordinates (px).
        radius: [float] Largest distance from the centre of the image (px). Over the whole image if None.

    Return:
        (img_stars, catalog_stars): [tuple of ndarrays] (x, y, intensity) and (ra, dec, mag) of the stars.
    """

    rng = np.random.RandomState(seed)
    x, y = rng.uniform(0, pp.X_res, 20*n_stars), rng.uniform(0, pp.Y_res, 20*n_stars)
    if radius is not None:
        inside = np.hypot(x - pp.X_res/2, y - pp.Y_res/2) < radius
        x, y = x[inside], y[inside]
    x, y = x[:n_stars], y[:n_stars]
    ones = np.ones(n_stars)

    # Where the stars are, and where they are measured
    _, ra, dec, _ = xyToRaDecPP(n_stars*[JD], x, y, ones, pp, extinction_correction=False, jd_time=True)
    x_img, y_img = x + rng.normal(0, error, n_stars), y + rng.normal(0, error, n_stars)

    return np.column_stack([x_img, y_img, 1000*ones]), np.column_stack([ra, dec, 5*ones])


def lensErrors(pp, pp_true, radius=None):
    """ Distances between the directions which two platepars give to points all over the image.

    Arguments:
        pp: [Platepar] Fitted platepar.
        pp_true: [Platepar] True platepar.

    Keyword arguments:
        radius: [float] Largest distance of the points from the centre of the image (px). All the image if
            None.

    Return:
        [ndarray] Distances (px).
    """

    x, y = np.meshgrid(np.linspace(0, pp.X_res, 17), np.linspace(0, pp.Y_res, 11))
    x, y = x.ravel(), y.ravel()
    if radius is not None:
        inside = np.hypot(x - pp.X_res/2, y - pp.Y_res/2) < radius
        x, y = x[inside], y[inside]

    # The directions in the frame of the horizon, as unit vectors
    vectors = []
    for platepar in (pp, pp_true):
        _, azim, elev, _ = xyToRaDecPP(len(x)*[JD], x, y, np.ones(len(x)), platepar,
            extinction_correction=False, jd_time=True, horizontal=True)
        vectors.append(OccamLens.altAzToVectors(azim, elev))

    return np.degrees(np.linalg.norm(vectors[0] - vectors[1], axis=1))*pp_true.F_scale


@pytest.mark.parametrize("sky_side", [True, False])
def testLensDirectionsAreInverse(sky_side):
    """ Image to sky and back closes, for both forms of the radius, with all terms of the lens. """

    # A strongly distorted lens in a camera which points somewhere
    lens = OccamLens.OccamLens(1280, 720, sky_side)
    lens.theta_n = 1.0
    lens.rotation = OccamLens.rotateVectors(np.eye(3), np.array([0.3, -1.1, 0.7]))
    lens.params[OccamLens.LOG_FOCAL] = np.log(lens.half_diagonal)
    lens.params[OccamLens.CENTRE] = [0.02, -0.01]
    lens.params[OccamLens.RADIAL] = [-0.1, 0.02, -0.01, 0.005, -0.001]
    lens.params[OccamLens.NONRADIAL] = 0.002*np.sin(np.arange(16))
    lens.params[OccamLens.TILT] = [0.02, -0.03]

    img_xy, directions = lens.imageGrid()

    assert len(img_xy) == 48*27
    assert np.allclose(np.linalg.norm(directions, axis=1), 1.0)
    assert np.max(np.abs(lens.project(directions) - img_xy)) < 1e-9


@pytest.mark.parametrize("refraction", [True, False])
def testStarDirectionsAreThoseOfThePlatepar(refraction):
    """ The stars are in the directions which a platepar gives to their pixels, with the aberration, and with
        or without the refraction. """

    pp = makeCamera()
    pp.refraction = refraction
    pp.updateRefAltAz()
    img_stars, catalog_stars = makeStars(pp, 30, error=0.0)
    _, azim, elev, _ = xyToRaDecPP(30*[JD], img_stars[:, 0], img_stars[:, 1], np.ones(30), pp,
        extinction_correction=False, jd_time=True, horizontal=True)

    # They agree to 1/1000 px. The aberration moves a star by up to 0.08 px
    directions = OccamLens.starDirections(catalog_stars, JD, pp)
    distance = np.linalg.norm(directions - OccamLens.altAzToVectors(azim, elev), axis=1)
    assert np.max(np.degrees(distance))*pp.F_scale < 1e-3


@pytest.mark.parametrize("n_stars, median_error, largest_error",
                         [(5, 2.0, 20.0), (8, 0.6, 15.0), (15, 0.3, 2.0), (100, 0.1, 0.5)])
def testFitFindsCamera(n_stars, median_error, largest_error):
    """ The fit finds the pointing and the lens of a camera, the better the more stars. """

    pp_true = makeCamera()
    img_stars, catalog_stars = makeStars(pp_true, n_stars)

    pp = Platepar()
    for name in ("lat", "lon", "elev", "X_res", "Y_res", "JD", "Ho"):
        setattr(pp, name, getattr(pp_true, name))
    lens = OccamLens.fitAstrometryOccam(pp, JD, img_stars, catalog_stars)

    errors = lensErrors(pp, pp_true)
    assert np.median(errors) < median_error
    assert np.max(errors) < largest_error

    # The lens knows how good it is, within a factor of 3, and says it
    uncertainty = np.median(np.hypot(lens.uncertainty(lens.imageGrid()[1]), lens.platepar_error))
    assert np.median(errors)/3 < uncertainty < 3*np.median(errors)
    assert str(lens).startswith("Occam-Bayes lens fitted to {:d} stars. Its 1-sigma uncertainty is {:.2f} px "
        "(median over the image)".format(n_stars, uncertainty))


def testFitDoesNotDependOnPlateparBefore():
    """ The pointing, the scale and the distortion which the platepar had before do not change the fit. """

    pp_true = makeCamera()
    img_stars, catalog_stars = makeStars(pp_true, 12)

    # The right platepar, and one which points somewhere else, with another scale and distortion type
    pp_right, pp_wrong = copy.deepcopy(pp_true), copy.deepcopy(pp_true)
    pp_wrong.RA_d += 70.0
    pp_wrong.pos_angle_ref -= 100.0
    pp_wrong.F_scale = 3.0
    pp_wrong.setDistortionType("poly3+radial", reset_params=True)
    pp_wrong.updateRefAltAz()

    for pp in (pp_right, pp_wrong):
        OccamLens.fitAstrometryOccam(pp, JD, img_stars, catalog_stars)

    assert np.max(lensErrors(pp_wrong, pp_right)) < 1e-3


@pytest.mark.parametrize("x_res, k1", [(720, -0.05), (1280, 0.47)])
def testAllSkyCamera(x_res, k1):
    """ The lens of an all-sky camera is found, whose corners do not see the sky. The one with the larger
        coefficient squeezes the sky near the horizon, and its angle grows past the whole sphere in the
        corners. """

    pp_true = makeCamera([0.01, -0.01, 0.0, 0.0, 0.0, k1, 0.0, 0.0], f_scale=4.0, x_res=x_res, y_res=720,
        zenith_dist=5.0)
    img_stars, catalog_stars = makeStars(pp_true, 60, radius=300)

    pp = copy.deepcopy(pp_true)
    pp.exact_reverse = False
    lens = OccamLens.fitAstrometryOccam(pp, JD, img_stars, catalog_stars)

    # Both directions of the platepar follow it
    assert np.max(lensErrors(pp, pp_true, radius=300)) < 0.5
    assert OccamLens.plateparError(pp, JD, img_stars, catalog_stars) < 0.3

    # The corners are left out of the points of the image, and the others are seen where they are
    img_xy, directions = lens.imageGrid()
    assert np.max(np.hypot(*(img_xy - [x_res/2, 360]).T)) < 450
    assert np.max(np.abs(lens.project(directions) - img_xy)) < 1e-3


def testSimpleLensTakesFewerParameters():
    """ The stars determine fewer parameters of a lens with only a radial distortion than of another. """

    n_effective = []
    for distortion in ([0.0, 0.0, 0.0, 0.0, 0.0, -0.05, 0.0, 0.0], DISTORTION):
        pp = makeCamera(distortion)
        img_stars, catalog_stars = makeStars(pp, 100)
        n_effective.append(OccamLens.fitAstrometryOccam(pp, JD, img_stars, catalog_stars).n_effective)

    # The pointing, the scale, the centre and one radial term are 7 parameters
    assert n_effective[0] < 14
    assert n_effective[1] > n_effective[0] + 5


def testStarsOnOneSide():
    """ With all stars on one side of the image, the lens has the usual distortion on the other side instead
        of none. The error there depends on those of the stars, so it is the median of ten lists of them. """

    # A lens like those of the cameras of the network
    pp_true = makeCamera([0.02, -0.03, 0.0, 0.004, -0.03, 0.069, 0.007, 0.009], f_scale=15.65)

    errors = []
    for seed in range(10):

        # The stars are in the left 45% of the image
        img_stars, catalog_stars = makeStars(pp_true, 60, seed=seed, error=0.25)
        left = np.flatnonzero(img_stars[:, 0] < 0.45*pp_true.X_res)[:15]
        pp = copy.deepcopy(pp_true)
        OccamLens.fitAstrometryOccam(pp, JD, img_stars[left], catalog_stars[left])

        # The errors are taken in the right 40% (columns of the grid of lensErrors)
        errors.append(np.sqrt(np.mean(lensErrors(pp, pp_true).reshape(11, 17)[:, 10:]**2)))

    assert np.median(errors) < 0.9


def testAllSkyCameraWithFewStars():
    """ An all-sky camera has much more radial distortion than those with a narrower field, and the usual
        distortion of the lens has to allow for it when there are few stars. """

    pp_true = makeCamera([0.01, -0.01, 0.0, 0.0, 0.0, 0.3, 0.1, 0.0], f_scale=4.0, x_res=720, y_res=720,
        zenith_dist=5.0)

    # The error depends on where the stars are, so it is the median of ten lists of them
    errors = []
    for seed in range(10):

        img_stars, catalog_stars = makeStars(pp_true, 6, seed=seed, radius=300)
        pp = copy.deepcopy(pp_true)
        OccamLens.fitAstrometryOccam(pp, JD, img_stars, catalog_stars)
        errors.append(np.sqrt(np.mean(lensErrors(pp, pp_true, radius=300)**2)))

    assert np.median(errors) < 0.6


@pytest.mark.parametrize("n_stars, error, smallest, largest",
                         [(5, 0.1, 0.2, 0.4), (100, 0.1, 0.08, 0.15), (100, 2.0, 1.6, 2.4)])
def testErrorOfTheStars(n_stars, error, smallest, largest):
    """ The error of the stars is the one which their residuals show. The lens passes through a handful of
        stars, so they get the usual error and not that of their residuals, which is close to zero. """

    pp = makeCamera()
    img_stars, catalog_stars = makeStars(pp, n_stars, error=error)

    assert smallest < OccamLens.fitAstrometryOccam(pp, JD, img_stars, catalog_stars).sigma < largest


@pytest.mark.parametrize("n_stars, sky_side", [(5, True), (60, False)])
def testFormOfTheRadius(n_stars, sky_side):
    """ The form of the radius is the one which suits the lens when there are enough stars to tell, and the
        sky side one with a handful of them. """

    # The angle from the optical axis is a simple polynomial of the radius, so the image side form suits it
    lens = OccamLens.OccamLens(1280, 720, False)
    lens.theta_n = 1.0
    lens.params[OccamLens.LOG_FOCAL] = np.log(lens.half_diagonal)
    lens.params[OccamLens.RADIAL.start] = -0.2

    rng = np.random.RandomState(3)
    img_xy = rng.uniform(0, 1, (n_stars, 2))*[1280, 720]
    directions = lens.unproject(img_xy)
    img_xy += rng.normal(0, 0.1, (n_stars, 2))

    assert OccamLens.fitLens(directions, img_xy, 1280, 720).sky_side == sky_side


@pytest.mark.parametrize("n_stars, n_wrong", [(12, 1), (20, 3), (50, 10)])
def testWrongPairsDoNotSpoilTheFit(n_stars, n_wrong):
    """ Stars which were paired with the wrong catalog star get little weight. """

    # The first stars get the directions of the ones after them
    pp_true = makeCamera()
    img_stars, catalog_stars = makeStars(pp_true, n_stars)
    catalog_stars[:n_wrong] = catalog_stars[n_wrong:2*n_wrong]

    pp = copy.deepcopy(pp_true)
    OccamLens.fitAstrometryOccam(pp, JD, img_stars, catalog_stars)

    assert np.median(lensErrors(pp, pp_true)) < 0.4


# With the limit of the other lenses, MAX_STAR_ERROR, both give a lens which is some pixels off
@pytest.mark.parametrize("seed", [0, 45])
def testWrongPairOfAHandfulOfStarsGivesNoLens(seed):
    """ With six stars the fit cannot tell which one is paired with the wrong catalog star, but their errors
        show that something is wrong. """

    pp = makeCamera()
    img_stars, catalog_stars = makeStars(pp, 7, seed=seed)
    catalog_stars[0] = catalog_stars[6]

    with pytest.raises(OccamLens.OccamLensError):
        OccamLens.fitAstrometryOccam(pp, JD, img_stars[:6], catalog_stars[:6])


def testLensSaysWhenItNeedsMoreStars():
    """ Eight stars are enough for an ordinary camera, but not if its optical centre is far from the middle of
        the image. Then there is no lens, or it says that it needs more. """

    # The centre at half of the half diagonal
    pp_far = makeCamera([0.45, 0.6] + DISTORTION[2:])

    for seed in range(3):
        lens = OccamLens.fitAstrometryOccam(makeCamera(), JD, *makeStars(makeCamera(), 8, seed=seed))
        assert not lens.needsMoreStars()
        assert "pair more" not in str(lens)

        try:
            lens = OccamLens.fitAstrometryOccam(copy.deepcopy(pp_far), JD, *makeStars(pp_far, 8, seed=seed))
            assert lens.needsMoreStars()
            assert "too few stars for this camera, pair more" in str(lens)
        except OccamLens.OccamLensError as e:
            assert "pair about 20" in str(e)

        # Twenty are enough
        pp = copy.deepcopy(pp_far)
        assert not OccamLens.fitAstrometryOccam(pp, JD, *makeStars(pp_far, 20, seed=seed)).needsMoreStars()
        assert np.median(lensErrors(pp, pp_far)) < 0.3


@pytest.mark.parametrize("refraction, exact_reverse", [(True, False), (False, True)])
def testPlateparIsAnOrdinaryOne(tmp_path, refraction, exact_reverse):
    """ The platepar of the fit is a radial7-odd one like those of other fits, with the settings it had. """

    pp_true = makeCamera()
    pp_true.refraction = refraction
    pp_true.updateRefAltAz()
    img_stars, catalog_stars = makeStars(pp_true, 40)

    # The aberration is turned on, as in the other fits
    pp = copy.deepcopy(pp_true)
    pp.exact_reverse = exact_reverse
    pp.aberration = False
    OccamLens.fitAstrometryOccam(pp, JD, img_stars, catalog_stars, fit_by="test")

    assert pp.distortion_type == "radial7-odd"
    assert (pp.equal_aspect, pp.asymmetry_corr, pp.force_distortion_centre, pp.decentering_corr) \
        == (False, True, False, False)
    assert (pp.refraction, pp.exact_reverse, pp.aberration) == (refraction, exact_reverse, True)
    assert len(pp.x_poly_fwd) == len(pp.x_poly_rev) == pp.poly_length == 8
    assert np.allclose(pp.star_list, np.column_stack([np.full(40, JD), img_stars, catalog_stars]))
    assert pp.fit_record["distortion"]["by"] == pp.fit_record["pointing"]["by"] == "test"

    # The reference pointing is the same in all frames
    azim, alt, rotation = pp.az_centre, pp.alt_centre, pp.rotation_from_horiz
    pp.updateRefAltAz()
    assert np.allclose([pp.az_centre, pp.alt_centre, pp.rotation_from_horiz], [azim, alt, rotation])

    # Write it to a file and read it
    path = str(tmp_path/"platepar_cmn2010.cal")
    pp.write(path)
    pp_read = Platepar()
    pp_read.read(path)

    # The stars are where they were measured, through both directions of the platepar
    x, y = raDecToXYPP(catalog_stars[:, 0], catalog_stars[:, 1], JD, pp_read)
    assert np.median(np.hypot(x - img_stars[:, 0], y - img_stars[:, 1])) < 0.2
    _, ra, dec, _ = xyToRaDecPP(40*[JD], x, y, np.ones(40), pp_read, extinction_correction=False,
        jd_time=True)
    x_back, y_back = raDecToXYPP(np.array(ra), np.array(dec), JD, pp_read)
    assert np.max(np.hypot(x_back - x, y_back - y)) < 0.2


@pytest.mark.parametrize("seed", range(3))
def testPlateparOfAnUprightImage(seed):
    """ The platepar follows the lens of a camera held upright. The fit of all its parameters from scratch
        ended up to 16 px from the lens, with a huge asymmetry. """

    # A lens which is almost free of distortion, as that of an ordinary photograph
    pp_true = makeCamera([-0.03, 0.03, 0.0, 0.0, 0.0, -0.009, 0.003, 0.0], f_scale=37.0, x_res=720,
        y_res=1280)
    img_stars, catalog_stars = makeStars(pp_true, 80, seed=seed)

    pp = copy.deepcopy(pp_true)
    lens = OccamLens.fitAstrometryOccam(pp, JD, img_stars, catalog_stars)

    assert np.max(lens.platepar_error) < 0.5
    assert np.max(lensErrors(pp, pp_true)) < 2.0


def testLensSaysHowFarThePlateparIs():
    """ The uncertainty which the lens says is that of the platepar, which cannot follow every lens. """

    # A lens with strong non-radial terms, which a platepar does not have, and stars which determine it well
    lens_true = OccamLens.OccamLens(1280, 720, True)
    lens_true.theta_n = 1.0
    lens_true.rotation = OccamLens.rotateVectors(np.eye(3), np.array([0.7, 0.0, 0.0]))
    lens_true.params[OccamLens.LOG_FOCAL] = np.log(lens_true.half_diagonal)
    lens_true.params[OccamLens.NONRADIAL] = 0.01*np.sin(np.arange(16))
    img_xy = np.random.RandomState(0).uniform(0, 1, (200, 2))*[1280, 720]

    pp = makeCamera()
    lens = OccamLens.fitLens(lens_true.unproject(img_xy), img_xy, 1280, 720)
    OccamLens.lensToPlatepar(lens, pp, JD)

    # Where the platepar and the lens see the points of the image
    img_xy, directions = lens.imageGrid()
    _, azim, elev, _ = xyToRaDecPP(len(img_xy)*[JD], img_xy[:, 0], img_xy[:, 1], np.ones(len(img_xy)), pp,
        extinction_correction=False, jd_time=True, horizontal=True)
    distance = np.linalg.norm(OccamLens.altAzToVectors(azim, elev) - directions, axis=1)
    distance = np.degrees(distance)*pp.F_scale

    # The lens itself is much less uncertain than that
    assert np.max(lens.uncertainty(directions)) < 0.1*np.max(distance)
    assert np.allclose(lens.platepar_error, distance/np.sqrt(2), atol=1e-6)
    assert "{:.2f} px at the worst point".format(np.max(distance)/np.sqrt(2)) in str(lens)


@pytest.mark.parametrize("problem", ["one star", "no numbers", "wrong pairs", "other platepar"])
def testStarsWhichGiveNoLens(monkeypatch, problem):
    """ Stars which give no lens raise an error, and the platepar is left as it was. So does a platepar which
        does not follow the lens. """

    pp = makeCamera()
    img_stars, catalog_stars = makeStars(pp, 20)
    if problem == "one star":
        img_stars[:], catalog_stars[:] = img_stars[0], catalog_stars[0]
    elif problem == "no numbers":
        img_stars[2, 0] = np.nan
    elif problem == "wrong pairs":
        catalog_stars = np.roll(catalog_stars, 1, axis=0)
    else:
        monkeypatch.setattr(OccamLens, "lensToPlatepar", lambda lens, pp, jd: setattr(pp, "F_scale", 20.0))

    before = copy.deepcopy(pp)
    with pytest.raises(OccamLens.OccamLensError) as e:
        OccamLens.fitAstrometryOccam(pp, JD, img_stars, catalog_stars)

    # There are enough stars, so it does not ask for more
    assert "pair about" not in str(e.value)

    assert set(vars(pp)) == set(vars(before))
    assert all(np.array_equal(value, getattr(pp, name)) for name, value in vars(before).items())


def testFewRealStars(tmp_path):
    """ With 8 stars of a real camera, the others fall within a pixel of where they were measured. """

    if not os.path.isfile(STATIONS_ARCHIVE):
        pytest.skip("The example station archive is missing")

    with tarfile.open(STATIONS_ARCHIVE, "r:bz2") as tar:
        tar.extractall(str(tmp_path), members=[tar.getmember(PLATEPAR_MEMBER)])
    pp = Platepar()
    pp.read(os.path.join(str(tmp_path), PLATEPAR_MEMBER))

    # The stars of the star list: (JD, x, y, intensity, RA, Dec, mag). Every 10th one is fitted
    stars = np.array(pp.star_list)
    jd, fitted = stars[0, 0], np.arange(len(stars))%10 == 0
    assert np.sum(fitted) == 8
    OccamLens.fitAstrometryOccam(pp, jd, stars[fitted, 1:4], stars[fitted, 4:7])

    x, y = raDecToXYPP(stars[~fitted, 4], stars[~fitted, 5], jd, pp)
    assert np.sqrt(np.mean((x - stars[~fitted, 1])**2 + (y - stars[~fitted, 2])**2)) < 1.0
