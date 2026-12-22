""" Tests for the height of the station in the projections between the image and geo coordinates: a target with
    a height above the WGS84 ellipsoid needs the station height above the same ellipsoid, not above sea level.
"""

from __future__ import print_function, division, absolute_import

import os

import numpy as np
import pytest

from RMS.Astrometry.ApplyAstrometry import geoHt2RaDec, geoHt2XY, xyHt2Geo
from RMS.Astrometry.Conversions import AER2LatLonAlt, latLonAlt2ECEF, trueRaDec2ApparentAltAz
from RMS.Formats.Platepar import Platepar
from RMS.GeoidHeightEGM96 import mslToWGS84Height
from RMS.Misc import getRmsRootDir
from RMS.Routines import FOVArea


TEMPLATE = os.path.join(getRmsRootDir(), 'share', 'platepar_templates', 'template_generic_720p_4mm.cal')

# Stations where the geoid is 36 m below, about 100 m below and about 70 m above the ellipsoid (degrees,
#   degrees, meters above sea level)
SITES = [(43.19, -81.32, 300.0), (6.0, 80.0, 50.0), (-6.0, 145.0, 1500.0)]


def _platepar(lat, lon, elev):
    """ A platepar without distortion of a camera looking 20 deg above the horizon.

    Arguments:
        lat: [float] Latitude (deg).
        lon: [float] Longitude (deg).
        elev: [float] Height above sea level (m).

    Return:
        pp: [Platepar]
    """

    pp = Platepar()
    pp.read(TEMPLATE)
    pp.lat, pp.lon, pp.elev = lat, lon, elev
    pp.JD = 2460000.5
    pp.resetDistortionParameters()
    pp.x_poly_fwd[0] = pp.x_poly_fwd[1] = pp.x_poly_rev[0] = pp.x_poly_rev[1] = 0.0
    pp.refraction = True
    pp.az_centre, pp.alt_centre = 150.0, 20.0
    pp.updateRefRADec()

    return pp


@pytest.mark.parametrize("lat, lon, elev", SITES)
def testDirectionToAPointNearby(lat, lon, elev):
    """ The direction to a point 5 km away has to be the one it was placed at from the true position of the
        station. With the height above sea level it was up to a degree off. """

    pp = _platepar(lat, lon, elev)
    ht_wgs84 = mslToWGS84Height(np.radians(lat), np.radians(lon), elev)

    # Place a point along a known direction
    lat_t, lon_t, ht_t = AER2LatLonAlt(150.0, 10.0, 5000.0, lat, lon, ht_wgs84)
    ra, dec = geoHt2RaDec(pp, pp.JD, lat_t, lon_t, ht_t)
    azim, alt = trueRaDec2ApparentAltAz(ra, dec, pp.JD, lat, lon, refraction=False)

    assert abs(azim - 150.0) < 1/3600.0
    assert abs(alt - 10.0) < 1/3600.0


@pytest.mark.parametrize("lat, lon, elev", SITES)
def testPixelsAreProjectedFromTheStation(lat, lon, elev):
    """ The ground positions of one pixel at several heights have to be on a line which goes through the
        station, and have to be projected back to that pixel. """

    pp = _platepar(lat, lon, elev)
    ht_wgs84 = mslToWGS84Height(np.radians(lat), np.radians(lon), elev)
    heights = ht_wgs84 + np.array([500.0, 3000.0, 20000.0])
    x, y = np.full(3, 700.0), np.full(3, 300.0)

    lat_t, lon_t = xyHt2Geo(pp, x, y, heights)

    # Directions from the station to the points
    station = np.array(latLonAlt2ECEF(np.radians(lat), np.radians(lon), ht_wgs84))
    points = np.array(latLonAlt2ECEF(np.radians(lat_t), np.radians(lon_t), heights)).T - station
    directions = points/np.linalg.norm(points, axis=1)[:, np.newaxis]

    assert np.max(np.linalg.norm(directions - directions[-1], axis=1)) < np.radians(1/3600.0)

    # The residual of the way back is the one of the forward and reverse distortion
    for lat_i, lon_i, ht_i in zip(lat_t, lon_t, heights):
        x_back, y_back = geoHt2XY(pp, lat_i, lon_i, ht_i)
        assert np.hypot(x_back[0] - x[0], y_back[0] - y[0]) < 0.5


@pytest.mark.parametrize("lat, lon, elev", SITES)
def testAreaAtAHeightAboveSeaLevel(lat, lon, elev):
    """ The area at a height above sea level is seen from a station with a height above sea level, so the
        range is the one between the two heights above the ellipsoid. Taking only one of the heights to the
        ellipsoid would change it by the height of the geoid. Guards what must not change. """

    pp = _platepar(lat, lon, elev)
    geoid_ht = pp.height_wgs84 - elev

    r, _, _, _ = FOVArea.xyHt2Geo(pp, 640, 360, 100000.0)

    # The same area with every height above the ellipsoid
    pp.elev += geoid_ht
    r_wgs84, _, _, _ = FOVArea.xyHt2Geo(pp, 640, 360, 100000.0 + geoid_ht)

    assert abs(r - r_wgs84) < 5.0
