""" Geodetic conversions used by the ground projection: solving for the range at which a line of sight
    reaches a given height, and the ground position of a pixel.
"""

import math

import pytest

np = pytest.importorskip("numpy")

from RMS.Formats.Platepar import Platepar
from RMS.Misc import getRmsRootDir
from RMS.Astrometry.ApplyAstrometry import xyHt2Geo, geoHt2XY, xyToRaDecPP
from RMS.Astrometry.Conversions import rangeToHeightWGS84, AEH2Range, AEGeoidH2LatLonAlt, AER2ECEF, \
    ecef2LatLonAlt, latLonAlt2ECEF, JD2HourAngle, trueRaDec2ApparentAltAz
from RMS.Astrometry.CyFunctions import refractionScale

import os

# The template carries no aberration flag, so a platepar read from it does not model the aberration; the
#   tests that use it as a plate fitted with the aberration modelled turn the flag on
TEMPLATE = os.path.join(getRmsRootDir(), 'share', 'platepar_templates', 'template_generic_720p_4mm.cal')

# A station on high ground, so that targets both above and below it are realistic
LAT, LON, ALT = 31.69, -110.9, 2610.0


def _heightAtRange(azim, elev, r):
    """ Helper: the WGS84 height reached at the given range along a line of sight. """

    return ecef2LatLonAlt(*AER2ECEF(azim, elev, r, LAT, LON, ALT))[2]


@pytest.mark.parametrize("elev, h", [
    (60.0, 100.0e3), (30.0, 100.0e3), (10.0, 100.0e3), (5.0, 100.0e3),
    (45.0, ALT + 3000.0), (20.0, ALT + 3000.0), (2.0, ALT + 3000.0),
    (-1.0, 2000.0), (-5.0, 1400.0), (-10.0, 500.0),
])
def test_range_lands_exactly_on_the_requested_height(elev, h):
    """ The solved range has to put the point at the requested height, for targets above and below the
        observer alike. The flat-Earth range (h - alt)/sin(elev) ignores the Earth curving away under the
        ray and is out by 100 km at 5 deg elevation, and the law of sines returns the far intersection for
        a target below the observer. """

    r = AEH2Range(180.0, elev, h, LAT, LON, ALT, accurate=True)

    assert np.isfinite(r)
    assert r > 0
    assert abs(_heightAtRange(180.0, elev, r) - h) < 1.0e-3


def test_flat_earth_range_would_be_wrong():
    """ The size of the error that the solve removes, so the test states what it is protecting against. """

    elev, h = 5.0, 100.0e3
    r_flat = (h - ALT)/math.sin(math.radians(elev))

    # The flat-Earth range overshoots by about 100 km in height at this elevation
    assert _heightAtRange(180.0, elev, r_flat) - h > 90.0e3


def test_downward_line_of_sight_takes_the_near_intersection():
    """ A line of sight pointing below the horizon crosses a lower height twice. The near crossing is the
        one in view; the far one is on the other side of the ray's lowest point, thousands of km away. """

    r = AEH2Range(180.0, -5.0, 1400.0, LAT, LON, ALT, accurate=True)

    assert r < 100.0e3


def test_unreachable_height_returns_nan():
    """ A line of sight pointing up never reaches a height below the observer. """

    assert not np.isfinite(AEH2Range(180.0, 20.0, 1000.0, LAT, LON, ALT, accurate=True))
    assert np.isnan(AEGeoidH2LatLonAlt(180.0, 20.0, 1000.0, LAT, LON, ALT)[0])


def test_default_range_path_is_unchanged():
    """ The analytical path is what EventMonitor and ShowerAssociation use, and it is left alone: accurate
        to of order 10 m for a target well above the observer. """

    for elev in (30.0, 45.0, 60.0):
        r = AEH2Range(180.0, elev, 100.0e3, LAT, LON, ALT)
        assert abs(_heightAtRange(180.0, elev, r) - 100.0e3) < 20.0


def test_geoid_conversion_lands_on_the_requested_height():
    """ AEGeoidH2LatLonAlt() has to return the point where the line of sight is at the given height. """

    for elev, h in ((45.0, ALT + 3000.0), (10.0, ALT + 3000.0), (5.0, 100.0e3), (-5.0, 1400.0)):

        lat_t, lon_t = AEGeoidH2LatLonAlt(180.0, elev, h, LAT, LON, ALT)
        r = AEH2Range(180.0, elev, h, LAT, LON, ALT, accurate=True)
        lat_r, lon_r, h_r = ecef2LatLonAlt(*AER2ECEF(180.0, elev, r, LAT, LON, ALT))

        assert abs(h_r - h) < 1.0e-3
        assert abs(lat_t - np.degrees(lat_r)) < 1.0e-9
        assert abs(lon_t - np.degrees(lon_r)) < 1.0e-9


@pytest.mark.parametrize("target_height", [ALT + 3000.0, 100.0e3])
def test_ground_projection_round_trips(target_height):
    """ xyHt2Geo() and geoHt2XY() have to be inverses of each other. They were not: xyHt2Geo() placed the
        target at the flat-Earth range while geoHt2XY() places it at exactly the given height, which on
        this platepar put the round trip about 3900 px away from where it started. The residual left is
        the forward/reverse polynomial mismatch of the plate itself. """

    pp = Platepar()
    pp.read(TEMPLATE)
    pp.aberration = True
    pp.lat, pp.lon, pp.elev = LAT, LON, ALT
    pp.JD = 2460000.5
    pp.refraction = True
    pp.az_centre, pp.alt_centre = 150.0, 25.0
    pp.updateRefRADec()

    x = np.array([100.0, 640.0, 1180.0])
    y = np.array([80.0, 360.0, 640.0])

    lat_t, lon_t = xyHt2Geo(pp, x, y, np.full(len(x), target_height))
    assert np.all(np.isfinite(lat_t))

    for i in range(len(x)):
        x_back, y_back = geoHt2XY(pp, lat_t[i], lon_t[i], target_height)
        assert np.hypot(x_back[0] - x[i], y_back[0] - y[i]) < 0.5, (x[i], y[i], x_back, y_back)


@pytest.mark.parametrize("alt_centre", [25.0, 45.0])
def test_ground_point_is_on_the_line_of_sight_of_the_pixel(alt_centre):
    """ xyHt2Geo() has to place the target on the line along which the light arrives at the pixel: the
        apparent direction of a star seen at that pixel, from the refraction-on plate. Clearing the
        refraction flag on its own, as the ground helpers did, left the reference pointing at the true
        direction of the camera axis and moved every point by about the refraction at the FOV centre: 2 to
        100 m on this plate, the most for the pixels close to the horizon. """

    pp = Platepar()
    pp.read(TEMPLATE)
    pp.lat, pp.lon, pp.elev = LAT, LON, ALT
    pp.JD = 2460000.5
    pp.Ho = JD2HourAngle(pp.JD)
    pp.resetDistortionParameters()
    pp.x_poly_fwd[0] = pp.x_poly_fwd[1] = pp.x_poly_rev[0] = pp.x_poly_rev[1] = 0.0
    pp.refraction = True
    pp.az_centre, pp.alt_centre = 150.0, alt_centre
    pp.updateRefRADec()

    # A grid of pixels over the frame
    xs, ys = np.meshgrid(np.linspace(40, pp.X_res - 40, 7), np.linspace(40, pp.Y_res - 40, 5))
    x, y = xs.ravel(), ys.ravel()
    h = np.full(len(x), ALT + 3000.0)

    # The line of sight of every pixel: the apparent direction of a star seen there, refracted for the
    #   station height as the plate does
    jd, ra, dec, _ = xyToRaDecPP(len(x)*[pp.JD], x, y, np.ones(len(x)), pp, extinction_correction=False,
        jd_time=True)
    azim, elev = trueRaDec2ApparentAltAz(np.array(ra), np.array(dec), np.array(jd), LAT, LON,
        refraction=True, refraction_scale=refractionScale(ALT))

    # Only the pixels looking well above the horizon, where the height is reached
    up = elev > 5.0
    assert np.count_nonzero(up) >= 10
    x, y, h, azim, elev = x[up], y[up], h[up], azim[up], elev[up]
    lat_los, lon_los = AEGeoidH2LatLonAlt(azim, elev, h, LAT, LON, pp.height_wgs84)

    # The ground projection of the same pixels
    lat_g, lon_g = xyHt2Geo(pp, x, y, h)
    assert np.all(np.isfinite(lat_g))

    # Distance between the two points (metres)
    p_los = np.array(latLonAlt2ECEF(np.radians(lat_los), np.radians(lon_los), h))
    p_geo = np.array(latLonAlt2ECEF(np.radians(lat_g), np.radians(lon_g), h))
    assert np.max(np.linalg.norm(p_los - p_geo, axis=0)) < 1.0e-3


@pytest.mark.parametrize("elev, h", [
    (-0.05, ALT - 1.0), (-0.3, ALT + 1.0), (-0.3, ALT - 50.0), (-0.1, ALT - 5.0), (0.1, ALT + 2.0),
])
def test_grazing_rays_land_on_the_requested_height(elev, h):
    """ Rays within a fraction of a degree of the horizon, aimed at heights within metres of the station.
        A start taken from a geocentric sphere misclassifies these, since the geocentric vertical is up to
        0.19 deg off the geodetic one the elevation is measured from, and returned ranges that were
        negative or did not reach the height. """

    r = AEH2Range(180.0, elev, h, LAT, LON, ALT, accurate=True)

    assert np.isfinite(r)
    assert r > 0
    assert abs(_heightAtRange(180.0, elev, r) - h) < 1.0e-3


@pytest.mark.parametrize("elev, h", [
    (0.0, ALT - 1.0), (0.05, ALT - 1.0), (-0.1, ALT - 10.0), (-0.3, ALT - 100.0),
])
def test_grazing_rays_that_never_reach_the_height_return_nan(elev, h):
    """ A horizontal ray only climbs away from the ellipsoid, and a ray below the horizon bottoms out at
        about R*sin(elev)**2/2 below the station, 9.7 m at -0.1 deg and 87 m at -0.3 deg, so none of
        these heights is ever reached. """

    assert np.isnan(AEH2Range(180.0, elev, h, LAT, LON, ALT, accurate=True))


def test_range_is_never_negative_or_off_the_height():
    """ Whatever comes back finite has to be in front of the camera and on the requested height, over a
        grid straddling the horizon and the station height. """

    elev, dh = np.meshgrid(np.arange(-0.5, 0.51, 0.1), np.arange(-200.0, 201.0, 50.0))
    elev, dh = elev.ravel(), dh.ravel()

    r = AEH2Range(np.full(len(elev), 180.0), elev, ALT + dh, LAT, LON, ALT, accurate=True)
    finite = np.isfinite(r)

    assert finite.any()
    assert np.all(r[finite] > 0)

    for i in np.flatnonzero(finite):
        assert abs(_heightAtRange(180.0, elev[i], r[i]) - (ALT + dh[i])) < 1.0e-3


def test_vectorized_range_and_geoid_conversion_match_the_scalar_calls():
    """ The array form is what xyHt2Geo() uses; it has to agree with one call per point. """

    azim = np.array([0.0, 90.0, 180.0, 270.0, 45.0, 200.0])
    elev = np.array([60.0, 20.0, 5.0, -5.0, 2.0, 30.0])
    h = np.array([100.0e3, ALT + 3000.0, 100.0e3, 1400.0, ALT + 3000.0, 30.0e3])

    r = AEH2Range(azim, elev, h, LAT, LON, ALT, accurate=True)
    lat_t, lon_t = AEGeoidH2LatLonAlt(azim, elev, h, LAT, LON, ALT)

    assert r.shape == (6,) and lat_t.shape == (6,)

    for i in range(6):
        r_scalar = AEH2Range(azim[i], elev[i], h[i], LAT, LON, ALT, accurate=True)
        assert r[i] == pytest.approx(r_scalar, abs=1.0e-6)
        lat_s, lon_s = AEGeoidH2LatLonAlt(azim[i], elev[i], h[i], LAT, LON, ALT)
        assert isinstance(lat_s, float)
        assert lat_t[i] == pytest.approx(lat_s, abs=1.0e-12)
        assert lon_t[i] == pytest.approx(lon_s, abs=1.0e-12)


def test_range_of_a_grid_keeps_its_shape():
    """ Lines of sight given as a grid (here 2x2 elevations against a height) come back as ranges of the same
        shape, each equal to the call for that line of sight alone. """

    azim = np.array([[0.0, 90.0], [180.0, 270.0]])
    elev = np.array([[60.0, 20.0], [35.0, 45.0]])

    r = rangeToHeightWGS84(azim, elev, 100.0e3, LAT, LON, ALT)
    assert r.shape == (2, 2)

    for i in range(2):
        for j in range(2):
            r_one = rangeToHeightWGS84(azim[i, j], elev[i, j], 100.0e3, LAT, LON, ALT)
            assert r[i, j] == pytest.approx(r_one[0], abs=1.0e-6)


def test_ecef_conversions_accept_arrays():
    """ ecef2LatLonAlt() and latLonAlt2ECEF() are used on whole pixel arrays by the ground projection. """

    lat = np.radians(np.array([LAT, 0.0, -60.0, 89.9999]))
    lon = np.radians(np.array([LON, 10.0, 170.0, 0.0]))
    h = np.array([ALT, 0.0, 12000.0, 100.0])

    x, y, z = latLonAlt2ECEF(lat, lon, h)
    lat_b, lon_b, h_b = ecef2LatLonAlt(x, y, z)

    assert np.allclose(lat_b, lat, atol=1.0e-12)
    assert np.allclose(lon_b, lon, atol=1.0e-12)
    assert np.allclose(h_b, h, atol=1.0e-5)

    # Scalars still come back as scalars
    x0, y0, z0 = latLonAlt2ECEF(float(lat[0]), float(lon[0]), float(h[0]))
    assert all(isinstance(v, float) for v in ecef2LatLonAlt(float(x0), float(y0), float(z0)))
