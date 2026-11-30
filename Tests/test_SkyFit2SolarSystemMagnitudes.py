""" Pure unit tests for SkyFit2 planet and Moon phase geometry and visual magnitudes. """

from __future__ import print_function, division, absolute_import

import os

import numpy as np
import pytest


@pytest.fixture(scope="module")
def skyfit2():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("pyqtgraph")
    return pytest.importorskip("Utils.SkyFit2")


def testPlanetPhaseGeometry(skyfit2):
    """ planetPhaseGeometry must return exact distances and phase angles for elementary configurations. """

    # Opposition: Sun at (-1, 0, 0), outer planet at (4, 0, 0) -> r=5, delta=4, alpha=0 deg
    r, delta, alpha = skyfit2.planetPhaseGeometry([4.0, 0.0, 0.0], [-1.0, 0.0, 0.0])
    assert r == pytest.approx(5.0)
    assert delta == pytest.approx(4.0)
    assert alpha == pytest.approx(0.0)

    # Quadrature / 90 deg phase: Sun at (1, 0, 0), body at (0, 1, 0) -> r=sqrt(2), delta=1, alpha=45 deg
    r2, delta2, alpha2 = skyfit2.planetPhaseGeometry([0.0, 1.0, 0.0], [1.0, 0.0, 0.0])
    assert r2 == pytest.approx(np.sqrt(2.0))
    assert delta2 == pytest.approx(1.0)
    assert alpha2 == pytest.approx(45.0)


@pytest.mark.parametrize("body_name, date_str, expected_mag, tol", [
    # Published ephemeris / Astronomical Almanac visual magnitudes
    ("mercury", "2021-01-24T00:00:00", -0.6, 0.25),   # greatest eastern elongation (old formula gave +2.31)
    ("venus",   "2023-06-04T00:00:00", -4.4, 0.25),   # greatest eastern elongation
    ("mars",    "2022-12-08T00:00:00", -1.9, 0.25),   # opposition
    ("jupiter", "2023-11-03T00:00:00", -2.9, 0.25),   # opposition
    ("saturn",  "2021-08-02T00:00:00",  0.2, 0.25),   # opposition with tilted rings (old formula gave +0.99)
    ("uranus",  "2023-11-13T00:00:00",  5.6, 0.25),   # opposition
    ("neptune", "2023-09-19T00:00:00",  7.8, 0.25),   # opposition
    ("moon",    "2023-09-29T10:00:00", -12.7, 0.35),  # full moon
    ("moon",    "2023-09-22T19:30:00", -10.1, 0.35),  # first quarter (old formula gave -11.95)
])
def testSolarSystemMagnitudesMatchPublishedValues(skyfit2, body_name, date_str, expected_mag, tol):
    """ computeSolarSystemMagnitude must agree with published visual magnitudes across planets and Moon. """

    astropy_time = pytest.importorskip("astropy.time")
    astropy_coords = pytest.importorskip("astropy.coordinates")

    t = astropy_time.Time(date_str, scale="utc")
    sun = astropy_coords.get_sun(t)
    body = astropy_coords.get_body(body_name, t)

    mag = skyfit2.computeSolarSystemMagnitude(body_name, body, sun, t)
    assert mag == pytest.approx(expected_mag, abs=tol)


# JPL Horizons visual magnitudes (APmag) seen from Elginfield (lat 43.19, lon -81.32, 324 m), at the smallest,
#   median and largest phase angles of 2015-2034 for each body, plus Saturn while the Earth and the Sun are on
#   opposite sides of its ring plane (April 2025)
HORIZONS_SITE = (43.19, -81.32, 324.0)
HORIZONS_MAGS = [
    ("moon", "2023-10-29T00:00:00", -12.758),     # phase 2.5 deg
    ("moon", "2023-01-15T00:00:00", -10.139),     # phase 89.1 deg
    ("moon", "2023-10-15T00:00:00", -4.085),      # phase 177.4 deg
    ("mercury", "2023-10-22T00:00:00", -1.477),   # phase 3.1 deg
    ("mercury", "2023-12-03T00:00:00", -0.395),   # phase 70.0 deg
    ("mercury", "2023-04-30T00:00:00", 6.020),    # phase 172.1 deg
    ("venus", "2024-06-02T00:00:00", -3.898),     # phase 1.0 deg
    ("venus", "2023-12-24T00:00:00", -4.071),     # phase 59.4 deg
    ("venus", "2026-10-25T00:00:00", -4.192),     # phase 171.0 deg
    ("mars", "2030-05-22T00:00:00", 1.282),       # phase 0.6 deg
    ("mars", "2029-12-13T00:00:00", 1.134),       # phase 26.3 deg
    ("mars", "2020-06-23T00:00:00", -0.455),      # phase 46.6 deg
    ("jupiter", "2024-12-08T00:00:00", -2.809),   # phase 0.1 deg
    ("jupiter", "2023-09-24T00:00:00", -2.760),   # phase 8.1 deg
    ("jupiter", "2023-08-06T00:00:00", -2.396),   # phase 11.8 deg
    ("saturn", "2020-01-15T00:00:00", 0.476),     # phase 0.1 deg
    ("saturn", "2021-06-18T00:00:00", 0.454),     # phase 4.2 deg
    ("saturn", "2031-09-14T00:00:00", -0.009),    # phase 6.4 deg
    ("saturn", "2025-04-18T00:00:00", 1.172),     # phase 3.2 deg, unlit side of the rings
    ("uranus", "2026-05-23T00:00:00", 5.832),     # phase 0.0 deg
    ("uranus", "2027-04-08T00:00:00", 5.783),     # phase 2.1 deg
    ("uranus", "2034-10-08T00:00:00", 5.586),     # phase 3.0 deg
    ("neptune", "2018-03-06T00:00:00", 7.834),    # phase 0.1 deg
    ("neptune", "2020-04-24T00:00:00", 7.812),    # phase 1.3 deg
    ("neptune", "2032-07-10T00:00:00", 7.763),    # phase 2.0 deg
]


@pytest.mark.parametrize("body_name, date_str, horizons_mag", HORIZONS_MAGS)
def testSolarSystemMagnitudesMatchHorizons(skyfit2, body_name, date_str, horizons_mag):
    """ computeSolarSystemMagnitude must agree with JPL Horizons over the whole range of phase angles: to 0.02
        mag, except Mars (0.15 mag, its secondary terms are left out). """

    astropy_time = pytest.importorskip("astropy.time")
    astropy_coords = pytest.importorskip("astropy.coordinates")
    astropy_units = pytest.importorskip("astropy.units")

    lat, lon, elev = HORIZONS_SITE
    loc = astropy_coords.EarthLocation(lat=lat*astropy_units.deg, lon=lon*astropy_units.deg,
                                       height=elev*astropy_units.m)

    t = astropy_time.Time(date_str, scale="utc")
    sun = astropy_coords.get_sun(t)
    body = astropy_coords.get_body(body_name, t, loc)

    tol = 0.15 if body_name == "mars" else 0.02

    mag = skyfit2.computeSolarSystemMagnitude(body_name, body, sun, t)
    assert mag == pytest.approx(horizons_mag, abs=tol)


def testSaturnRingsAddLightOnlyFromTheirSunlitFace(skyfit2):
    """ The rings brighten Saturn only when the observer and the Sun are on the same side of the ring plane. """

    r, delta, alpha = 9.5, 8.5, 2.0
    globe_only = skyfit2.planetMagnitude('saturn', r, delta, alpha, sub_lat_observer=0.0, sub_lat_sun=0.0)

    # Same side: the tilt is the geometric mean of the two latitudes
    same_side = skyfit2.planetMagnitude('saturn', r, delta, alpha, sub_lat_observer=16.0, sub_lat_sun=25.0)
    same_side_20 = skyfit2.planetMagnitude('saturn', r, delta, alpha, sub_lat_observer=20.0, sub_lat_sun=20.0)
    assert same_side < globe_only
    assert same_side == pytest.approx(same_side_20)

    # Opposite sides: the unlit face is seen, so only the globe counts
    opposite = skyfit2.planetMagnitude('saturn', r, delta, alpha, sub_lat_observer=-3.0, sub_lat_sun=2.0)
    assert opposite == pytest.approx(globe_only)


def testPlanetSubLatitudes(skyfit2):
    """ planetSubLatitudes must give the latitudes of the observer and the Sun above the planet's equator. """

    pole_ra, pole_dec = np.radians(skyfit2.PLANET_POLES['saturn'])
    pole = np.array([np.cos(pole_dec)*np.cos(pole_ra), np.cos(pole_dec)*np.sin(pole_ra), np.sin(pole_dec)])

    # Observer straight above the north pole of the planet, the Sun in its equatorial plane
    body_xyz = -9.0*pole
    equator = np.cross(pole, [0.0, 0.0, 1.0])
    equator /= np.linalg.norm(equator)
    sun_xyz = body_xyz + 9.5*equator

    lat_observer, lat_sun = skyfit2.planetSubLatitudes('saturn', body_xyz, sun_xyz)
    assert lat_observer == pytest.approx(90.0)
    assert lat_sun == pytest.approx(0.0, abs=1e-9)

    # No pole for the other bodies
    assert skyfit2.planetSubLatitudes('jupiter', body_xyz, sun_xyz) == (0.0, 0.0)
