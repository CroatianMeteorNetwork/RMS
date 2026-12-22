""" Catalog (J2000) directions have to be precessed to the epoch of date before they are converted to alt/az.
    Converting them as if they were of date puts them 18-25 arcmin off between 2021 and 2030. """

from __future__ import print_function, division, absolute_import

import numpy as np
import pytest

import Utils.ShowerAssociation as ShowerAssociation
from RMS.Astrometry.ApplyAstrometry import applyPlateparToCentroids
from RMS.Astrometry.Conversions import JD2HourAngle, altAz2RADec, date2JD, geo2Cartesian, \
    geocentricToApparentRadiantAndVelocity, trueRaDec2ApparentAltAz
from RMS.Astrometry.CyFunctions import subsetCatalog
from RMS.Formats.Platepar import Platepar
from RMS.Math import angularSeparationDeg, angularSeparationVect


# Gravitational parameter of the Earth (m^3/s^2) and the rate of its rotation (rad/s)
GM = 6.67408*5.9722*1e13
EARTH_ROTATION = 7.292115e-5


def directionVector(ra, dec):
    """ Unit vector of a direction.

    Arguments:
        ra: [float] Right ascension (deg).
        dec: [float] Declination (deg).

    Return:
        [ndarray] Unit vector.
    """

    ra, dec = np.radians(ra), np.radians(dec)

    return np.array([np.cos(dec)*np.cos(ra), np.cos(dec)*np.sin(ra), np.sin(dec)])


def geocentricFromApparent(erfa, ra, dec, v_init, lat, lon, height, jd):
    """ The way back from the apparent to the geocentric radiant, without any code of RMS: precession and
        sidereal time from ERFA, rotation of the Earth as a cross product, and the hyperbola around the Earth.

    Arguments:
        erfa: [module] The erfa module.
        ra: [float] Apparent right ascension (deg, J2000).
        dec: [float] Apparent declination (deg, J2000).
        v_init: [float] Velocity relative to the ground (m/s).
        lat: [float] Latitude of the meteor (deg).
        lon: [float] Longitude of the meteor (deg).
        height: [float] Height of the meteor (m).
        jd: [float] Julian date.

    Return:
        (radiant, vg): [tuple] Unit vector of the geocentric radiant (J2000) and geocentric velocity (m/s).
    """

    # Rotation from J2000 to the epoch of date, and the sidereal time (TT - UTC is 69.184 s)
    jd_tt = jd + 69.184/86400
    to_date = erfa.pnm06a(2400000.5, jd_tt - 2400000.5)
    lst = erfa.gst06a(2400000.5, jd - 2400000.5, 2400000.5, jd_tt - 2400000.5) + np.radians(lon)

    # Position of the meteor on the WGS84 ellipsoid
    ecc_sq = 0.00669437999014
    normal_radius = 6378137.0/np.sqrt(1 - ecc_sq*np.sin(np.radians(lat))**2)
    rho = (normal_radius + height)*np.cos(np.radians(lat))
    pos = np.array([rho*np.cos(lst), rho*np.sin(lst),
                    (normal_radius*(1 - ecc_sq) + height)*np.sin(np.radians(lat))])
    dist = np.linalg.norm(pos)

    # Velocity relative to the ground, and to the centre of the Earth
    vel = -v_init*to_date.dot(directionVector(ra, dec)) + np.cross([0, 0, EARTH_ROTATION], pos)

    # Direction and velocity on the incoming asymptote of the hyperbola
    vg = np.sqrt(np.dot(vel, vel) - 2*GM/dist)
    ang_momentum = np.cross(pos, vel)
    ecc_vect = np.cross(vel, ang_momentum)/GM - pos/dist
    ecc = np.linalg.norm(ecc_vect)
    axis_q = np.cross(ang_momentum/np.linalg.norm(ang_momentum), ecc_vect/ecc)
    radiant = -ecc_vect/ecc**2 - np.sqrt(1 - 1/ecc**2)*axis_q

    return to_date.T.dot(radiant), vg


@pytest.mark.parametrize('vg', [9e3, 12e3, 20.7e3, 34e3, 59.1e3, 70.2e3])
def test_apparent_radiant_and_back(vg):
    """ An independent calculation gets back from the apparent to the geocentric radiant within 3 arcsec, for
        slow and fast showers.

    Arguments:
        vg: [float] Geocentric velocity (m/s).
    """

    erfa = pytest.importorskip('erfa')
    rng = np.random.default_rng(8)

    for _ in range(100):

        ra_g, dec_g = rng.uniform(0, 360), rng.uniform(-60, 85)
        lat, lon = rng.uniform(-60, 65), rng.uniform(-180, 180)
        jd = date2JD(2021, 1, 1, 0, 0, 0) + rng.uniform(0, 3650)

        # Take only the radiants above the horizon
        if trueRaDec2ApparentAltAz(ra_g, dec_g, jd, lat, lon, refraction=False)[1] < 1:
            continue

        ra, dec, v_init = geocentricToApparentRadiantAndVelocity(ra_g, dec_g, vg, lat, lon, 100000, jd)
        radiant, vg_back = geocentricFromApparent(erfa, ra, dec, v_init, lat, lon, 100000, jd)

        assert 3600*np.degrees(angularSeparationVect(radiant, directionVector(ra_g, dec_g))) < 3
        assert vg_back == pytest.approx(vg, abs=1.0)


def test_zenith_attraction_moves_the_radiant_vertically():
    """ The zenith attraction only pulls the radiant towards the zenith (the geocentric vertical, which the
        function uses): the apparent radiant keeps the azimuth of the geocentric one. Evaluated about the zenith
        of a J2000 radiant taken as a radiant of date, it also moved sideways, by up to 260 arcsec for slow
        meteors. """

    rng = np.random.default_rng(11)

    for _ in range(200):

        ra_g, dec_g = rng.uniform(0, 360), rng.uniform(-30, 80)
        vg = rng.uniform(11, 20)*1000
        lat, lon = rng.uniform(-45, 60), rng.uniform(-180, 180)
        jd = date2JD(2026, 8, 12, 0, 0, 0) + rng.uniform(0, 1)

        x, y, z = geo2Cartesian(lat, lon, 100000, jd)
        lat_geocentric = np.degrees(np.arctan2(z, np.hypot(x, y)))

        azim_g, elev_g = trueRaDec2ApparentAltAz(ra_g, dec_g, jd, lat_geocentric, lon, refraction=False)
        if not (5 < elev_g < 60):
            continue

        ra_a, dec_a, _ = geocentricToApparentRadiantAndVelocity(ra_g, dec_g, vg, lat, lon, 100000, jd,
            include_rotation=False)
        azim_a, elev_a = trueRaDec2ApparentAltAz(ra_a, dec_a, jd, lat_geocentric, lon, refraction=False)

        assert elev_a > elev_g
        assert abs((azim_a - azim_g + 180)%360 - 180)*np.cos(np.radians(elev_a))*3600 < 0.5


def test_association_uses_the_alt_az_of_the_ftpdetectinfo():
    """ The J2000 centroids are precessed once: the shower association gets the azimuth and altitude which
        the FTPdetectinfo file has next to them, and which belong to the direction the camera points to. """

    # A camera which points to the south-east, half way up
    platepar = Platepar()
    platepar.lat, platepar.lon, platepar.elev = 45.0, 16.0, 100.0
    platepar.X_res, platepar.Y_res = 1280, 720
    platepar.F_scale = 15.0
    platepar.refraction = False
    platepar.JD = date2JD(2026, 10, 8, 0, 0, 0)
    platepar.Ho = JD2HourAngle(platepar.JD)
    platepar.az_centre, platepar.alt_centre = 135.0, 45.0
    platepar.RA_d, platepar.dec_d = altAz2RADec(135.0, 45.0, platepar.JD, platepar.lat, platepar.lon)
    platepar.pos_angle_ref = 30.0

    # A meteor which begins in the middle of the image, half a night after the platepar was made
    n_points = 10
    frames = np.arange(n_points, dtype=float)
    x_data, y_data = 640.0 + 20*frames, 360.0 + 10*frames
    ff_name = 'FF_XX0001_20261008_040000_000_0000000.fits'

    # Columns: calibration status, frame, x, y, ra, dec, azim, elev, level, mag, background, S/N, saturated
    centroids = np.zeros((n_points, 13))
    centroids[:, 1], centroids[:, 2], centroids[:, 3], centroids[:, 8] = frames, x_data, y_data, 1000.0
    picks = applyPlateparToCentroids(ff_name, 25.0, centroids, platepar)
    ra_data, dec_data, azim_data, alt_data = np.array(picks)[:, 3:7].T

    meteor = ShowerAssociation.MeteorSingleStation('XX0001', platepar.lat, platepar.lon, platepar.elev, ff_name)
    jd_beg = date2JD(2026, 10, 8, 4, 0, 0)
    for frame, ra, dec in zip(frames, ra_data, dec_data):
        meteor.addPoint(jd_beg + frame/25.0/86400, ra, dec, 2.0)
    meteor.fitGC()

    # The same directions within 0.5 arcsec
    for azim, alt, i in ((meteor.beg_azim, meteor.beg_alt, 0), (meteor.end_azim, meteor.end_alt, -1)):
        assert 3600*angularSeparationDeg(azim, alt, azim_data[i], alt_data[i]) < 0.5

    # The pointing of the platepar, within one pixel (1/15 deg). Without the precession it is off by 0.3 deg
    assert angularSeparationDeg(meteor.beg_azim, meteor.beg_alt, 135.0, 45.0) < 1.0/platepar.F_scale


def test_catalog_horizon_cut_at_the_epoch_of_date():
    """ subsetCatalog keeps exactly the stars above -5 deg, with the elevation of the J2000 catalog
        positions taken at the epoch of date. """

    rng = np.random.default_rng(5)
    n = 20000
    catalog = np.column_stack([rng.uniform(0, 360, n), np.degrees(np.arcsin(rng.uniform(-1, 1, n))),
        rng.uniform(-1, 9, n)])
    catalog = catalog[np.argsort(-catalog[:, 1])]

    jd = date2JD(2026, 1, 15, 3, 0, 0)
    lat, lon = 45.0, 16.0

    indices, _ = subsetCatalog(catalog, 0.0, 90.0, jd, lat, lon, 180.0, 10.0)
    kept = np.isin(np.arange(n), indices)

    _, elev = trueRaDec2ApparentAltAz(catalog[:, 0].copy(), catalog[:, 1].copy(), jd, lat, lon, refraction=False)

    # Away from a 1 arcsec band around the cut, the subset is exactly the stars above -5 deg
    clear = np.abs(elev + 5) > 1/3600
    assert np.array_equal(kept[clear], (elev >= -5)[clear])


def test_catalog_subset_of_a_field_above_the_horizon_is_the_whole_field():
    """ The horizon cut takes no star from a field which is above it, so the platepar fits get the same
        stars. """

    rng = np.random.default_rng(6)
    n = 20000
    catalog = np.column_stack([rng.uniform(0, 360, n), np.degrees(np.arcsin(rng.uniform(-1, 1, n))),
        rng.uniform(-1, 9, n)])
    catalog = catalog[np.argsort(-catalog[:, 1])]

    jd = date2JD(2026, 1, 15, 3, 0, 0)

    # A field with a radius of 40 deg, whose lowest point is at an elevation of 5 deg
    ra_c, dec_c = altAz2RADec(200.0, 45.0, jd, 45.0, 16.0)
    cut, _ = subsetCatalog(catalog, ra_c, dec_c, jd, 45.0, 16.0, 40.0, 6.0)
    not_cut, _ = subsetCatalog(catalog, ra_c, dec_c, jd, 45.0, 16.0, 40.0, 6.0, remove_under_horizon=False)

    assert len(cut) > 100
    assert np.array_equal(cut, not_cut)
