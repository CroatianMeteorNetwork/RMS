""" Tests of the conversion of a geocentric into an apparent radiant, against calculations which don't use its
    formulas. """

from __future__ import print_function, division, absolute_import

import numpy as np
import pytest

from RMS.Astrometry.Conversions import date2JD, geo2Cartesian, geocentricToApparentRadiantAndVelocity, \
    trueRaDec2ApparentAltAz, zenithAttractionApparentZenithDistance
from RMS.Math import angularSeparation


# Gravitational parameter of the Earth used by the conversion (m^3/s^2)
GM = 6.67408*5.9722*1e13

# Distance of a meteor from the centre of the Earth (m)
METEOR_DIST = 6478000.0


def geocentricFromState(pos, vel):
    """ Radiant and velocity of a meteor far from the Earth, from its position and velocity in the atmosphere.
        It is the direction of the incoming asymptote of the hyperbola, taken from the eccentricity vector.

    Arguments:
        pos: [ndarray] Position from the centre of the Earth (m).
        vel: [ndarray] Velocity without the rotation of the Earth (m/s).

    Return:
        (radiant, vg): [tuple] Unit vector of the geocentric radiant and the geocentric velocity (m/s).
    """

    dist = np.linalg.norm(pos)
    vg = np.sqrt(np.dot(vel, vel) - 2*GM/dist)

    # The eccentricity vector points to the perigee, the second axis is in the direction of motion there
    ang_momentum = np.cross(pos, vel)
    ecc_vect = np.cross(vel, ang_momentum)/GM - pos/dist
    ecc = np.linalg.norm(ecc_vect)
    axis_p = ecc_vect/ecc
    axis_q = np.cross(ang_momentum/np.linalg.norm(ang_momentum), axis_p)

    # On the incoming asymptote, the cosine of the true anomaly is -1/ecc and the sine is negative
    return -axis_p/ecc - np.sqrt(1 - 1/ecc**2)*axis_q, vg


@pytest.mark.parametrize('vg', [10.0, 1e3, 8e3, 12e3, 20e3, 35e3, 71e3])
def testZenithAttractionAgreesWithTheHyperbola(vg):
    """ The attraction is the one of the two-body motion, also for very slow meteors and down to the horizon.

    Arguments:
        vg: [float] Geocentric velocity (m/s).
    """

    v_init = np.sqrt(vg**2 + 2*GM/METEOR_DIST)
    pos = np.array([0.0, 0.0, METEOR_DIST])

    for zenith_dist in np.radians([0.01, 1, 10, 30, 45, 60, 75, 85, 89.9, 90]):

        # A meteor in the atmosphere with this zenith distance of the radiant, traced back from the Earth
        vel = -v_init*np.array([np.sin(zenith_dist), 0.0, np.cos(zenith_dist)])
        radiant, vg_far = geocentricFromState(pos, vel)
        geocentric_dist = np.arctan2(np.hypot(radiant[0], radiant[1]), radiant[2])

        assert vg_far == pytest.approx(vg, rel=1e-6)
        assert zenithAttractionApparentZenithDistance(geocentric_dist, vg, v_init) \
            == pytest.approx(zenith_dist, abs=1e-8)


@pytest.mark.parametrize('vg', [0.0, 10.0, 12e3, 71e3])
def testZenithAttractionIsRegularBelowTheHorizon(vg):
    """ From the zenith to the nadir the radiant only moves up, without a jump and without a failure.

    Arguments:
        vg: [float] Geocentric velocity (m/s).
    """

    v_init = np.sqrt(vg**2 + 2*GM/METEOR_DIST)
    zenith_dist = np.linspace(0, np.pi, 1801)
    result = np.array([zenithAttractionApparentZenithDistance(z, vg, v_init) for z in zenith_dist])

    assert np.all(np.isfinite(result))
    assert result[0] == 0
    assert np.all(result <= zenith_dist)

    # The distance grows steadily, never faster than the one it is computed from
    assert np.all(np.diff(result) > 0)
    assert np.all(np.diff(result) < np.radians(0.1001))


@pytest.mark.parametrize('vg', [9e3, 12e3, 20e3, 35e3])
def testRadiantMovesByTheWholeZenithAttraction(vg):
    """ The radiant moves towards the zenith by the attraction of the two-body motion. An iteration which was
        ended after one step left an error of up to 3.4 degrees at 12 km/s.

    Arguments:
        vg: [float] Geocentric velocity (m/s).
    """

    rng = np.random.default_rng(3)
    jd = date2JD(2026, 10, 8, 0, 0, 0)
    n_tested = 0

    for _ in range(200):

        ra_g, dec_g, lat, lon = rng.uniform(0, 360), rng.uniform(-60, 85), rng.uniform(-45, 60), 16.0
        ra, dec, v_init = geocentricToApparentRadiantAndVelocity(ra_g, dec_g, vg, lat, lon, 100000, jd,
            include_rotation=False)

        # Apparent zenith distance, from the geocentric vertical
        pos = np.array(geo2Cartesian(lat, lon, 100000, jd))
        lat_geocentric = np.degrees(np.arctan2(pos[2], np.hypot(pos[0], pos[1])))
        zenith_dist = np.radians(90 - trueRaDec2ApparentAltAz(ra, dec, jd, lat_geocentric, lon,
            refraction=False)[1])
        if zenith_dist > np.radians(85):
            continue

        # Trace the apparent radiant back from the Earth
        vel = -v_init*np.array([np.sin(zenith_dist), 0.0, np.cos(zenith_dist)])
        radiant, _ = geocentricFromState(np.array([0.0, 0.0, np.linalg.norm(pos)]), vel)
        attraction = np.arctan2(radiant[0], radiant[2]) - zenith_dist

        moved = angularSeparation(np.radians(ra_g), np.radians(dec_g), np.radians(ra), np.radians(dec))
        assert np.degrees(moved) == pytest.approx(np.degrees(attraction), abs=0.001)
        n_tested += 1

    assert n_tested > 50
