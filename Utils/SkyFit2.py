from __future__ import print_function, division, absolute_import, unicode_literals

import os
import math
import argparse
import traceback
import copy
import cProfile
import json
import datetime
import collections
from types import SimpleNamespace
import glob
import sys
import time
import random
import html
import re
from concurrent.futures import ThreadPoolExecutor
import copy
import shutil
import configparser

import cv2
import numpy as np
import zlib

import matplotlib.pyplot as plt

# Astropy imports for solar system body ephemeris
try:
    from astropy.coordinates import get_body, get_sun, EarthLocation
    from astropy.time import Time
    import astropy.units as u
    ASTROPY_AVAILABLE = True

    # Suppress warning when computing angular separation between different GCRS frames
    # (topocentric body vs geocentric sun for magnitude calculations)
    import warnings
    from astropy.coordinates import NonRotationTransformationWarning
    warnings.filterwarnings('ignore', category=NonRotationTransformationWarning)
except ImportError:
    ASTROPY_AVAILABLE = False


def planetPhaseGeometry(body_xyz, sun_xyz):
    """ Compute the heliocentric distance, the observer distance and the phase angle of a solar system
        body.

    Arguments:
        body_xyz: [ndarray] Cartesian position of the body relative to the observer (AU).
        sun_xyz: [ndarray] Cartesian position of the Sun relative to the observer (AU), in the same frame.

    Return:
        (r, delta, alpha): [tuple]
            r: [float] Sun-body distance (AU).
            delta: [float] Observer-body distance (AU).
            alpha: [float] Phase angle, Sun-body-observer (deg).
    """

    body_xyz = np.asarray(body_xyz, dtype=np.float64)
    sun_xyz = np.asarray(sun_xyz, dtype=np.float64)

    # Vectors from the body to the observer and to the Sun
    to_observer = -body_xyz
    to_sun = sun_xyz - body_xyz

    delta = np.linalg.norm(to_observer)
    r = np.linalg.norm(to_sun)

    if (delta <= 0.0) or (r <= 0.0):
        return r, delta, 0.0

    cos_alpha = np.dot(to_observer, to_sun)/(delta*r)
    alpha = np.degrees(np.arccos(np.clip(cos_alpha, -1.0, 1.0)))

    return r, delta, alpha


def planetMagnitude(body_name, r, delta, alpha, sub_lat_observer=0.0, sub_lat_sun=0.0):
    """ Apparent V magnitude of a planet or the Moon from its distances and phase angle.

        The planets follow Mallama & Hilton (2018), "Computing apparent planetary magnitudes for The
        Astronomical Almanac", Astronomy and Computing 25, 10-24, which the JPL Horizons magnitudes also use
        (the tabulated secondary terms of Mars for its orbital longitude and rotation, up to ~0.13 mag, are
        left out). The Moon uses
        V = -12.73 + 0.026*alpha + 4e-9*alpha^4 at the mean distance (Allen's Astrophysical Quantities),
        which absorbs the opposition surge into the zero-phase constant.

    Arguments:
        body_name: [str] 'moon', 'mercury', 'venus', 'mars', 'jupiter', 'saturn', 'uranus' or 'neptune'.
        r: [float] Sun-body distance (AU).
        delta: [float] Observer-body distance (AU).
        alpha: [float] Phase angle (deg).

    Keyword arguments:
        sub_lat_observer: [float] Saturn and Uranus only, the planetocentric latitude of the observer seen
            from the planet (deg), i.e. the ring tilt for Saturn. 0 by default.
        sub_lat_sun: [float] Saturn and Uranus only, the planetocentric latitude of the Sun seen from the
            planet (deg). 0 by default.

    Return:
        mag: [float] Apparent V magnitude, None for an unknown body.
    """

    if (r <= 0.0) or (delta <= 0.0):
        return None

    body_name = body_name.lower()
    a = abs(alpha)

    if body_name == 'moon':

        # Scaled from the mean Earth-Moon distance (384400 km) and 1 AU from the Sun
        mean_distance_au = 384400.0/149597870.7
        return -12.73 + 0.026*a + 4e-9*a**4 + 5*np.log10(r*delta/mean_distance_au)

    distance_term = 5*np.log10(r*delta)

    if body_name == 'mercury':
        v = -0.613 + 6.3280e-02*a - 1.6336e-03*a**2 + 3.3644e-05*a**3 - 3.4265e-07*a**4 \
            + 1.6893e-09*a**5 - 3.0334e-12*a**6

    elif body_name == 'venus':
        if a <= 163.7:
            v = -4.384 - 1.044e-03*a + 3.687e-04*a**2 - 2.814e-06*a**3 + 8.938e-09*a**4
        else:
            v = 236.05828 - 2.81914*a + 8.39034e-03*a**2

    elif body_name == 'mars':
        if a <= 50.0:
            v = -1.601 + 2.267e-02*a - 1.302e-04*a**2
        else:
            v = -0.367 - 0.02573*a + 0.0003445*a**2

    elif body_name == 'jupiter':
        if a <= 12.0:
            v = -9.395 - 3.7e-04*a + 6.16e-04*a**2
        else:
            x = a/180.0
            v = -9.428 - 2.5*np.log10(1.0 - 1.507*x - 0.363*x**2 - 0.062*x**3 + 2.809*x**4 - 1.876*x**5)

    elif body_name == 'saturn':

        # Globe and rings, valid for the phase angles and ring tilts seen from the Earth. The rings add light
        #   only where the observer sees their sunlit face: the tilt is the geometric mean of the latitudes
        #   of the observer and the Sun, and 0 when they are on opposite sides of the ring plane
        if sub_lat_observer*sub_lat_sun > 0:
            tilt = np.sqrt(sub_lat_observer*sub_lat_sun)
        else:
            tilt = 0.0
        sin_tilt = np.sin(np.radians(tilt))
        v = -8.914 - 1.825*sin_tilt + 0.026*a - 0.378*sin_tilt*np.exp(-2.25*a)

    elif body_name == 'uranus':

        # Brighter when seen nearer a pole (mean of the latitudes of the observer and the Sun). The phase
        #   terms only apply beyond 3.1 deg, a phase angle never seen from the Earth
        v = -7.110 - 8.4e-4*(abs(sub_lat_observer) + abs(sub_lat_sun))/2.0
        if a > 3.1:
            v += 6.587e-3*a + 1.045e-4*a**2

    elif body_name == 'neptune':

        # The phase terms only apply beyond 1.9 deg, a phase angle never seen from the Earth
        v = -7.00
        if a > 1.9:
            v += 7.944e-3*a + 9.617e-5*a**2

    else:
        return None

    return v + distance_term


# Directions of the north poles of Saturn and Uranus (IAU, RA and Dec in ICRS, deg), for the latitudes of
#   the observer and the Sun seen from the planet
PLANET_POLES = {
    'saturn': (40.589, 83.537),
    'uranus': (257.311, -15.175),
}


def planetSubLatitudes(body_name, body_xyz, sun_xyz):
    """ Planetocentric latitudes of the observer and of the Sun seen from a planet.

    Arguments:
        body_name: [str] Name of the planet ('saturn' or 'uranus').
        body_xyz: [ndarray] Cartesian position of the planet relative to the observer (AU), in an equatorial
            frame aligned with ICRS.
        sun_xyz: [ndarray] Cartesian position of the Sun relative to the observer (AU), in the same frame.

    Return:
        (lat_observer, lat_sun): [tuple] Latitudes (deg), 0 for a planet without a pole here.
    """

    if body_name not in PLANET_POLES:
        return 0.0, 0.0

    pole_ra, pole_dec = np.radians(PLANET_POLES[body_name])
    pole = np.array([np.cos(pole_dec)*np.cos(pole_ra), np.cos(pole_dec)*np.sin(pole_ra), np.sin(pole_dec)])

    body_xyz = np.asarray(body_xyz, dtype=np.float64)
    sun_xyz = np.asarray(sun_xyz, dtype=np.float64)

    # Unit vectors from the planet to the observer and to the Sun
    lats = []
    for vect in (-body_xyz, sun_xyz - body_xyz):
        norm = np.linalg.norm(vect)
        if norm <= 0.0:
            lats.append(0.0)
            continue
        lats.append(np.degrees(np.arcsin(np.clip(np.dot(pole, vect/norm), -1.0, 1.0))))

    return lats[0], lats[1]


def computeSolarSystemMagnitude(body_name, body, sun, time):
    """ Compute the apparent magnitude of a solar system body.

        The heliocentric distance and the phase angle are computed from the positions of the body and the
        Sun, and the magnitude from planetMagnitude.

    Arguments:
        body_name: [str] Name of the body ('sun', 'moon', 'jupiter', etc.).
        body: [SkyCoord] Body position from get_body().
        sun: [SkyCoord] Sun position from get_sun().
        time: [Time] Observation time.

    Return:
        [float] Apparent visual magnitude.
    """

    body_name = body_name.lower()

    # Sun - essentially constant
    if body_name == 'sun':
        return -26.74

    # Cartesian positions in AU. The body is topocentric, the Sun geocentric - the difference of an Earth
    #   radius is negligible for the distances and the phase angle
    body_xyz = body.cartesian.xyz.to(u.AU).value
    sun_xyz = sun.cartesian.xyz.to(u.AU).value

    r, delta, alpha = planetPhaseGeometry(body_xyz, sun_xyz)

    # Latitudes of the observer and the Sun seen from the planet (Saturn's rings, Uranus' poles)
    lat_observer, lat_sun = planetSubLatitudes(body_name, body_xyz, sun_xyz)

    mag = planetMagnitude(body_name, r, delta, alpha, sub_lat_observer=lat_observer, sub_lat_sun=lat_sun)

    # Unknown body
    if mag is None:
        return 0.0

    return float(mag)


def setFigureWindowTitle(fig, title):
    """ Set the window title of a matplotlib figure, whatever the matplotlib version and backend.

    Arguments:
        fig: [Figure] Matplotlib figure.
        title: [str] Window title.
    """

    try:
        # matplotlib >= 3.4 (a no-op on a non-interactive backend such as Agg)
        fig.canvas.manager.set_window_title(title)

    except AttributeError:

        try:
            # Older matplotlib
            fig.canvas.set_window_title(title)

        except AttributeError:
            print("Warning: Could not set the window title of the {:s} plot.".format(title))


def solarSystemBodiesRaDec(obs_time, lat, lon, elev):
    """ Directions and magnitudes of the Sun, the Moon and the planets seen from the station, in the frame of
        the star catalog, so that the plate projects them (as the overlay and as fit references) the way it
        projects catalog stars.

        astropy gives the apparent (GCRS) direction of a body, with the annual aberration in it. A plate that
        models the aberration applies it to everything it projects through the star path, so the aberration
        is taken out of the bodies' directions here and the plate puts it back. Handing it the apparent
        directions would apply the aberration twice (up to 20.5 arcsec). A plate fitted before the aberration
        was modelled has absorbed it into its pointing, so it too maps catalog-frame directions where the
        camera sees them.

    Arguments:
        obs_time: [tuple] Observation time (year, month, day, hour, minute, second, ...), UTC.
        lat: [float] Station latitude (deg).
        lon: [float] Station longitude (deg).
        elev: [float] Station elevation (m).

    Return:
        bodies: [list] A (display_name, ra, dec, mag) entry for every body that could be computed: the
            direction in the catalog frame (deg, J2000) and the apparent visual magnitude.
    """

    # The time, for astropy and for the aberration
    dt = datetime.datetime(*obs_time[:6])
    t = Time(dt)
    jd = date2JD(*obs_time[:6])

    # Observer location
    loc = EarthLocation(lat=lat, lon=lon, height=elev)

    # Bodies to display (name, display_name)
    bodies = [
        ('sun', 'Sun'),
        ('moon', 'Moon'),
        ('mercury', 'Mercury'),
        ('venus', 'Venus'),
        ('mars', 'Mars'),
        ('jupiter', 'Jupiter'),
        ('saturn', 'Saturn'),
        ('uranus', 'Uranus'),
        ('neptune', 'Neptune'),
    ]

    # Get sun position for magnitude calculations
    sun = get_sun(t)

    # Compute the direction and the magnitude of every body
    body_radec = []
    for body_name, display_name in bodies:
        try:

            # Get body position (GCRS apparent coordinates)
            body = get_body(body_name, t, loc)

            # The apparent direction without the annual aberration: the direction in the catalog frame
            ra, dec = removeAberration(body.ra.rad, body.dec.rad, jd)

            # Compute apparent magnitude
            mag = computeSolarSystemMagnitude(body_name, body, sun, t)

            body_radec.append((display_name, np.degrees(ra), np.degrees(dec), mag))

        except Exception:
            # Skip bodies that fail (e.g., if ephemeris data is missing)
            continue

    return body_radec


def migrateStatePlanetPairs(paired_stars, cache_time, platepar):
    """ Convert the solar system bodies paired in a state saved before their directions were given in the
        catalog frame (see solarSystemBodiesRaDec) to that frame, once.

        Such a state holds astropy's apparent directions of the paired bodies, with the annual aberration in
        them, which a plate that models the aberration would apply a second time (up to 20.5 arcsec). The
        aberration is taken out at the time of the ephemerides the bodies were picked from: the time the
        bodies were last computed for, which the state keeps (_planet_cache_time). That is the time of the
        image the pairs belong to, as the pairs are cleared when the image changes; in the manual reduction
        mode it is the time of the current frame, at most the length of the video away. A state without it
        falls back to the reference time of the platepar, set to the time of the image when the platepar is
        made or automatically aligned in SkyFit2. The aberration turns with the motion of the Earth by about
        0.015 arcsec an hour and 0.35 arcsec a day, so a time an hour off changes the converted directions
        by 0.015 arcsec. The converted bodies are marked as being in the catalog frame, so a state saved
        again is not converted twice; bodies picked after the change are marked when they are picked.

    Arguments:
        paired_stars: [PairedStars] The pairs of the loaded state, changed in place.
        cache_time: [tuple] The time the bodies were last computed for (year, month, day, hour, minute,
            second), UTC, as saved in the state. None if the state does not have it.
        platepar: [Platepar] The platepar of the state, its reference time is the fallback. None if there
            is none.

    Return:
        n_converted: [int] Number of the bodies converted to the catalog frame.
    """

    # The paired bodies that are still in the apparent frame
    old_bodies = [entry[4] for entry in paired_stars.paired_stars
        if (getattr(entry[4], 'pick_type', None) == 'planet')
            and (not getattr(entry[4], 'catalog_frame', False))]

    if not old_bodies:
        return 0

    # The time of the ephemerides the bodies were picked from, else the reference time of the platepar
    if cache_time is not None:
        jd = date2JD(*cache_time)
    elif platepar is not None:
        jd = platepar.JD
    else:
        print("WARNING: The paired solar system bodies of the state could not be converted to the catalog "
            "frame, there is no time to do it for")
        return 0

    # Take the annual aberration out of the apparent directions, as solarSystemBodiesRaDec does
    for body in old_bodies:
        ra, dec = removeAberration(np.radians(body.ra), np.radians(body.dec), jd)
        body.ra, body.dec = np.degrees(ra), np.degrees(dec)
        body.catalog_frame = True

    # Report the conversion
    print("Converted {:d} paired solar system bodies of the state to the catalog frame (JD {:.6f})".format(
        len(old_bodies), jd))

    return len(old_bodies)


def photometryExcludeList(saturation_list, variable_star_list, min_stars=3):
    """ Choose the stars to leave out of a photometry fit.

        The saturated and the highly variable stars are left out, as long as at least min_stars remain. Otherwise
        only the saturated stars are left out, and if even that leaves too few, no star is.

    Arguments:
        saturation_list: [list] Per star, True if saturated.
        variable_star_list: [list] Per star, True if highly variable.

    Keyword arguments:
        min_stars: [int] Minimum number of stars the fit needs. 3 by default.

    Return:
        exclude_list: [list] Per star, True to leave it out of the fit.
    """

    total_stars = len(saturation_list)

    # Leave out both the saturated and the variable stars if enough stars remain
    exclude_both = [bool(sat or var) for sat, var in zip(saturation_list, variable_star_list)]
    if total_stars - sum(exclude_both) >= min_stars:
        return exclude_both

    # Use the variable stars, but still leave out the saturated ones
    exclude_saturated = [bool(sat) for sat in saturation_list]
    if total_stars - sum(exclude_saturated) >= min_stars:
        return exclude_saturated

    # Still not enough, use all stars so the fit works
    return [False]*total_stars


def _configSectionName(line):
    r""" Return the section name of a config file section header line, the way configparser reads it.

        configparser matches the line, stripped of comments and spaces, against \[(?P<header>.+)\] and does
        not strip the name itself, so '[ StarExtraction ]' is a section called ' StarExtraction '.

    Arguments:
        line: [str] Config file line.

    Return:
        [str] Section name, or None if the line is not a section header.
    """

    # Comment lines are never headers, and an inline comment after a header is not part of it
    stripped = line.strip()
    if stripped.startswith((';', '#')):
        return None
    stripped = re.sub(r'\s+;.*$', '', stripped)

    # The header pattern of configparser
    section_match = re.match(r'\[(.+)\]', stripped)
    if section_match is None:
        return None

    return section_match.group(1)


def updateConfigLines(lines, updates):
    """ Set the given keys in the lines of an RMS .config file, keeping everything else as it is.

        A key line is recognised whatever the spelling configparser accepts ('key: value', 'key:value',
        'key=value', 'key = value'), and the key name is compared case-insensitively like configparser
        does. The original key spelling, delimiter, spacing, line ending (LF or CRLF) and any ';' inline
        comment are kept. Keys that are not in the file are added at the end of their section, and
        missing sections are appended, with the line ending the file uses.

    Arguments:
        lines: [list] Lines of the config file, with their line endings.
        updates: [dict] {section: {key: value_str}} of the values to write.

    Return:
        new_lines: [list] Updated lines.
    """

    # A key line with its delimiter, an optional ';' inline comment and the line ending. Only spaces and
    #   tabs are matched around the delimiter, so an empty value never swallows the line ending
    key_re = re.compile(r'^([ \t]*)([^:=\s;#\[][^:=\r\n]*?)([ \t]*[:=][ \t]*)(.*?)([ \t]+;.*?)?(\r?\n)?$')

    # The line ending of the file, for the lines that are added
    eol_default = "\r\n" if any(line.endswith("\r\n") for line in lines) else "\n"

    # The keys written so far, and the keys to write by their lower-case name, as configparser compares them
    applied = {section: {k: False for k in keys} for section, keys in updates.items()}
    wanted = {section: {k.lower(): k for k in keys} for section, keys in updates.items()}
    current_section = None

    # Indentation of the last key line. A line indented deeper than it is a continuation of that key's
    #   value for configparser, not a key of its own. The continuation of a replaced value is dropped
    last_key_indent = None
    last_key_replaced = False

    # Replace the values of the keys that already exist
    new_lines = []
    for line in lines:

        # A section header starts a new section, and a value never continues past it
        section_name = _configSectionName(line)
        if section_name is not None:
            current_section = section_name
            last_key_indent = None
            new_lines.append(line)
            continue

        # Blank and comment lines neither start nor end a value
        if (not line.strip()) or line.strip().startswith((';', '#')):
            new_lines.append(line)
            continue

        # Keep or drop a continuation line together with the value it continues
        indent_level = len(line) - len(line.lstrip())
        if (last_key_indent is not None) and (indent_level > last_key_indent):
            if not last_key_replaced:
                new_lines.append(line)
            continue

        # Any key line sets the indentation that later continuation lines are compared to
        key_match = key_re.match(line)
        if key_match is not None:
            last_key_indent = indent_level
            last_key_replaced = False

        # Only the keys of the sections to update are changed
        if current_section not in updates:
            key_match = None

        # Replace the value of a wanted key, keeping the rest of the line
        if key_match is not None:

            indent, key, delim, _, comment, eol = key_match.groups()
            key_name = wanted[current_section].get(key.strip().lower())

            # Keep the indentation, key spelling, delimiter, inline comment and line ending
            if key_name is not None:
                new_lines.append(indent + key + delim + updates[current_section][key_name]
                                 + (comment or "") + (eol or eol_default))
                applied[current_section][key_name] = True
                last_key_replaced = True
                continue

        # Any other line is kept as it is
        new_lines.append(line)

    # Add any missing keys, at the end of their section or in a new section
    for section, keys in updates.items():

        missing_keys = [k for k, was_applied in applied[section].items() if not was_applied]
        if not missing_keys:
            continue

        # Find the last non-comment line of the section
        insert_idx = None
        in_section = False
        for i, line in enumerate(new_lines):

            section_name = _configSectionName(line)
            if section_name is not None:
                if in_section:
                    break
                in_section = (section_name == section)
                if in_section:
                    insert_idx = i + 1

            elif in_section and line.strip() and not line.strip().startswith((';', '#')):
                insert_idx = i + 1

        # Append a whole new section if it does not exist
        if insert_idx is None:
            if new_lines and not new_lines[-1].endswith("\n"):
                new_lines[-1] += eol_default
            new_lines.append("{:s}[{:s}]{:s}".format(eol_default, section, eol_default))
            for key in missing_keys:
                new_lines.append("{:s}: {:s}{:s}".format(key, updates[section][key], eol_default))

        # Insert the keys after the last line of the existing section
        else:
            if not new_lines[insert_idx - 1].endswith("\n"):
                new_lines[insert_idx - 1] += eol_default
            for key in reversed(missing_keys):
                new_lines.insert(insert_idx, "{:s}: {:s}{:s}".format(key, updates[section][key], eol_default))

    return new_lines


import matplotlib.gridspec as gridspec
import matplotlib.ticker as ticker
import scipy.ndimage
import scipy.optimize
from scipy.spatial import cKDTree
try:
    import pyqtgraph as pg
    from pyqtgraph.Qt import QtCore, QtGui, QtWidgets
except Exception as exc:
    message = [
        "SkyFit requires PyQtGraph/Qt for its GUI components, but the import failed.",
        "The most common causes are missing GUI dependencies or Windows being unable to allocate enough",
        "virtual memory (e.g. the paging file is too small).",
        f"Original import error: {exc}",
        "Fix the underlying issue and re-run SkyFit."
    ]

    # Provide an actionable tip if Windows reports an undersized paging file.
    if isinstance(exc, ImportError) and "paging file" in str(exc).lower():
        message.append(
            "Windows reported that the paging file is too small. Increase the paging file size or free RAM and try again."
        )

    print("\n".join(message))
    sys.exit(1)


# Distortion types set with CTRL + digit in the SkyFit mode, as (key, distortion type) pairs
CTRL_DIGIT_DISTORTION_TYPES = [
    (QtCore.Qt.Key.Key_1, "poly3+radial"),
    (QtCore.Qt.Key.Key_2, "poly3+radial3"),
    (QtCore.Qt.Key.Key_3, "radial3-odd"),
    (QtCore.Qt.Key.Key_4, "radial5-odd"),
    (QtCore.Qt.Key.Key_5, "radial7-odd"),
    (QtCore.Qt.Key.Key_6, "radial9-odd"),
]


# Names used unqualified further down. They are taken from the binding that pyqtgraph already
# selected, so this process never ends up with two Qt bindings loaded at once.
Qt = QtCore.Qt
QObject = QtCore.QObject
QThread = QtCore.QThread
pyqtSignal = QtCore.Signal
QFont = QtGui.QFont
QComboBox = QtWidgets.QComboBox
QDialog = QtWidgets.QDialog
QFileDialog = QtWidgets.QFileDialog
QGridLayout = QtWidgets.QGridLayout
QGroupBox = QtWidgets.QGroupBox
QHBoxLayout = QtWidgets.QHBoxLayout
QLabel = QtWidgets.QLabel
QLineEdit = QtWidgets.QLineEdit
QProgressBar = QtWidgets.QProgressBar
QPushButton = QtWidgets.QPushButton
QVBoxLayout = QtWidgets.QVBoxLayout

# Qt6 moved QAction from QtWidgets to QtGui, and PyQt5 only has it in QtWidgets.
QAction = getattr(QtGui, 'QAction', None) or QtWidgets.QAction


from RMS.Astrometry.ApplyAstrometry import xyToRaDecPP, raDecToXYPP, \
    rotationWrtHorizon, rotationWrtHorizonToPosAngle, computeFOVSize, photomLine, photometryFit, \
    rotationWrtStandard, rotationWrtStandardToPosAngle, correctVignetting, \
    extinctionCorrectionTrueToApparent, applyAstrometryFTPdetectinfo, getFOVSelectionRadius, \
    limitingMagnitude, limitingMagnitudeExcludeMask, screenNudgeToAzAltDelta, fovCentreZenithDirection, \
    targetRaDecToPlateRaDec, refractionMeta, calibrationErrorMeta
from RMS.Astrometry.AtmosphericExtinction import atmosphericExtinctionCorrection
from RMS.Astrometry.StarClasses import CatalogStar, GeoPoint, PlanetPoint, PairedStars
from RMS.Astrometry.StarFilters import filterPhotometricOutliers, filterBlendedStars, catalogInFOVMask
from RMS.Astrometry.Conversions import date2JD, JD2HourAngle, trueRaDec2ApparentAltAz, \
    trueOfDateRaDec2ApparentAltAz, apparentAltAz2TrueOfDateRaDec, \
    jd2Date, datetime2JD, JD2LST, geo2Cartesian, vector2RaDec, raDec2Vector, raDec2AltAz
from RMS.Astrometry.AstrometryNet import astrometryNetSolve
from RMS.Astrometry.ApplyRecalibrate import recalibrateFF
from RMS.Astrometry.AutoPlatepar import selectBestFrame, autoFitPlatepar, plateparModel, applyPlateparModel, \
    SNR_SCORE_FULL
from RMS.Astrometry.NNalign import alignPlatepar
from RMS.Astrometry.OccamLens import fitAstrometryOccam, OccamLensError
import RMS.ConfigReader as cr
from RMS.ExtractStars import extractStarsAndSave, extractStarsFF, fitPSF, measureNightSkyNoise
import RMS.Formats.CALSTARS as CALSTARS
from RMS.Formats.WMPLReport import readWMPLReportPoints
from RMS.Formats.Platepar import Platepar, getCatalogStarsImagePositions
from RMS.Formats.FFfile import convertFRNameToFF, constructFFName, ffStructFromImage, filenameToDatetime, \
    validFFName
from RMS.Formats.FRbin import validFRName
from RMS.Formats.FrameInterface import detectInputTypeFolder, detectInputTypeFile, messagebox
from RMS.Formats.FrameTimes import findCaptureTimeSources, parseCaptureVideoName, readCaptureTimes
from RMS.Formats.FTPdetectinfo import writeFTPdetectinfo, timesToFrames, writtenFPS
from RMS.Formats import StarCatalog
from RMS.Pickling import loadPickle, savePickle
from RMS.Math import angularSeparation, angularSeparationDeg, RMSD, vectNorm
from RMS.Misc import decimalDegreesToSexHours
from RMS.Routines.AddCelestialGrid import updateRaDecGrid, updateAzAltGrid
from RMS.Routines.SkyFitHelp import shortcutsTopicId
from RMS.Routines.CustomPyqtgraphClasses import ViewBox, TextItem, TextItemList, Crosshair, Plus, Cross, CursorItem, BrushCursorItem, ImageItem, RightOptionsTab, qmessagebox, PointingIndicator
from RMS.Routines.CustomPyqtgraphClasses import FRAGMENT_COLORS, FragmentWheel, cleanNote, fragmentStyle
from RMS.Routines.CustomPyqtgraphClasses import mouseEventPos
from RMS.Routines.GreatCircle import fitGreatCircle, greatCircle
from RMS.Routines.SphericalPolygonCheck import sphericalPolygonCheck
from RMS.Routines.Image import loadFlat, loadDark, applyFlat, applyDark, effectiveBitDepth, gammaCorrectionImage, \
    adjustLevels, saveImage, loadImage
from RMS.Routines.SkyNoise import backgroundLimitedSNR, extractorNoise, emptySkyNoise, annulusSkyStd, \
    snrTotal, magnitudeError, snrMagnitudeError, footprintSkyNoise, ffFootprintSkyNoise, \
    regionBackgroundSNR, robustStd, FLUX_FLOOR_FF, FLUX_FLOOR_FRAME
from RMS.Routines.MaskImage import getMaskFile, MaskStructure
from RMS.Routines.NightArchive import isNightArchive, openNightArchive, findOpenArchive, closeArchives, \
    NightArchiveError
from RMS.Routines import RollingShutterCorrection
from RMS.Misc import maxDistBetweenPoints, getRmsRootDir
from Utils.KalmanFilter import KalmanFilter

import pyximport
pyximport.install(setup_args={'include_dirs': [np.get_include()]})
from RMS.Astrometry.CyFunctions import subsetCatalog, j2000FromTrueOfDate, refractionScale, removeAberration
from RMS.Astrometry.MatchStars import matchStars
from RMS.Routines.SatellitePositions import SatellitePredictor, loadTLEs, loadRobustTLEs, findClosestTLEFile, SKYFIELD_AVAILABLE
from RMS.Astrometry.ApplyAstrometry import xyToRaDecPP
from RMS.Astrometry.Conversions import datetime2JD

# Load the ASTRA module
try:
    from Utils.Astra import ASTRA, PYSWARMS_AVAILABLE

    if not PYSWARMS_AVAILABLE:
        raise ImportError("pyswarms not installed in Utils.Astra")

    ASTRA_IMPORTED = True

except Exception as e:
    ASTRA_IMPORTED = False
    print("ASTRA is an automated tool for picking positions of meteors.")
    print("If you don't plan to use it, you can ignore this error message.")
    print(f'ASTRA import error: {e}')


# Smallest max_stars a config save is allowed to write. Tuning for interactive work can settle on
#   far fewer stars than the nightly processing needs.
MIN_CONFIG_MAX_STARS = 800

# A detected star within this distance (px) of a position which the user marked or removed is the same star. The
#   centroids of repeated detections of one star differ by much less, and two stars are not resolved at this distance
STAR_MARK_MATCH_RADIUS = 2.0

# Largest time difference (s) between the saved matched pairs and the current image accepted without a warning
#   (the sky turns by 15 arcsec in 1 s)
PAIRS_TIME_TOLERANCE = 1.0

# Largest separation (deg) of a saved matched pair from its star in the loaded catalog (as in the band ratio fit)
PAIRS_CATALOG_MATCH_RADIUS = 0.01

# Length of the sidereal day (s)
SIDEREAL_DAY_S = 86164.0905

# Colour of the great circle line when only the main fragment has been picked
GREAT_CIRCLE_COLOR = (138, 43, 226)

# Lines of the additional fragments as (great circle on the image, light curve). The next ones are taken every time the
#   colours of the fragments are used again
FRAGMENT_LINES = [(QtCore.Qt.PenStyle.DotLine, '-'), (QtCore.Qt.PenStyle.DashLine, '--'),
                  (QtCore.Qt.PenStyle.DashDotLine, '-.'), (QtCore.Qt.PenStyle.DashDotDotLine, ':')]

# Columns of a measured point in the ECSV files, as (name, unit, type). Fragment k has the same ones with the suffix k
ECSV_POINT_COLUMNS = [
    ('datetime', None, 'string'), ('ra', 'deg', 'float64'), ('dec', 'deg', 'float64'),
    ('azimuth', None, 'float64'), ('altitude', None, 'float64'),
    ('x_image', 'pix', 'float64'), ('y_image', 'pix', 'float64'),
    ('integrated_pixel_value', None, 'int64'), ('background_pixel_value', None, 'int64'),
    ('saturated_pixels', None, 'bool'), ('mag_data', None, 'float64'),
    ('err_minus_mag', None, 'float64'), ('err_plus_mag', None, 'float64'), ('snr', None, 'float64')]

# Columns with the frame of the row and the annotations of the main fragment, only written if they are used
ECSV_ANNOTATION_COLUMNS = [
    ('frame_number', None, 'int64'), ('flare', None, 'bool'), ('trajectory_use', None, 'bool')]

# Markers of the WMPL solutions as (pyqtgraph symbol, legend character). Every loaded solution takes its own
#   marker, so this also sets how many solutions can be loaded at the same time
WMPL_SOLUTION_SYMBOLS = [('o', '○'), ('s', '□'), ('t', '▽'), ('d', '◇'), ('star', '☆')]

# Colors of the stations in the WMPL solutions (R, G, B)
WMPL_STATION_COLORS = [(255, 0, 0), (0, 255, 0), (60, 100, 255), (255, 255, 0), (255, 0, 255), (0, 255, 255),
                       (255, 128, 0), (128, 0, 255)]


##############################################################################################################
# ASTRA GUI Code

# Only initialize if ASTRA has been loaded
if ASTRA_IMPORTED:
    class AstraConfigDialog(QDialog):
        """
        A dialog window for configuring and running ASTRA (Astrometric Streak Tracking and Refinement Algorithm).
        
        This dialog provides a GUI for:
        - Loading pick data from ECSV/TXT files
        - Configuring PSO (Particle Swarm Optimization) parameters
        - Setting ASTRA algorithm parameters
        - Configuring Kalman filter settings
        - Running ASTRA and Kalman filter processing
        - Monitoring progress and status
        
        Args:
            run_load_callback: Callback function for loading pick data
            run_astra_callback: Callback function for running ASTRA
            run_kalman_callback: Callback function for running Kalman filter
            skyfit_instance: Instance of the main SkyFit application
            parent: Parent widget
        """

        def __init__(self, run_load_callback=None, run_astra_callback=None, run_kalman_callback=None, 
                    skyfit_instance=None, parent=None, on_close_callback=None):

            super().__init__(parent)

            # Allow ASTRA to be minimized
            self.setWindowFlag(QtCore.Qt.WindowType.Window, True)
            self.setWindowFlag(QtCore.Qt.WindowType.WindowSystemMenuHint, True)
            self.setWindowFlag(QtCore.Qt.WindowType.WindowMinimizeButtonHint, True)
            self.setWindowFlag(QtCore.Qt.WindowType.WindowMaximizeButtonHint, True)
            self.setWindowFlag(QtCore.Qt.WindowType.WindowCloseButtonHint, True)
            self.setWindowFlags(
                QtCore.Qt.WindowType.Window
                | QtCore.Qt.WindowType.WindowSystemMenuHint
                | QtCore.Qt.WindowType.WindowMinimizeButtonHint
                | QtCore.Qt.WindowType.WindowMaximizeButtonHint
                | QtCore.Qt.WindowType.WindowCloseButtonHint
            )
            self.setWindowModality(QtCore.Qt.WindowModality.NonModal)

            # Make ASTRAGUI close gracefully
            self.on_close_callback = on_close_callback
            self.thread = None
            self.worker = None
            self.kalman_worker = None

            self.setWindowTitle("ASTRA Configuration")
            self.setMinimumWidth(900)
            self.config = {}
            self.run_astra_callback = run_astra_callback
            self.run_kalman_callback = run_kalman_callback
            self.load_picks_callback = run_load_callback
            self.skyfit_instance = skyfit_instance

            main_layout = QVBoxLayout()

            # === Kick-start method selection ===
            pick_method_group = QGroupBox("INFO AND PICK LOADING")
            pick_layout = QVBoxLayout()

            intro_label = QLabel(
                "<b>ASTRA: Astrometric Streak Tracking and Refinement Algorithm</b> <br> ASTRA is an algoritm for automating manual EMCCD picking/photometry, and can also be used to refine manual picks/photometry."
            )
            intro_label.setWordWrap(True)
            intro_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            pick_layout.addWidget(intro_label)

            info_label = QLabel(
                "<b>ASTRA requires (at least) 3 frame-adjacent leading-edge picks at a good-SNR section AND 2 leading edge picks at the frames marking the start/end of the event. These can be loaded through ECSV/txt files, or done manually.</b> <br> Hover over parameters and READY/NOT READY icons for info."
            )
            info_label.setWordWrap(True)
            info_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            pick_layout.addWidget(info_label)

            # Create two rows: first for file picker, second for revert button
            file_picker_layout = QHBoxLayout()
            self.file_picker_button = QPushButton("SELECT ECSV/TXT FILE")
            self.file_picker_button.clicked.connect(self.selectFile)
            file_picker_layout.addWidget(self.file_picker_button)
            pick_layout.addLayout(file_picker_layout)

            self.selected_file_label = QLabel("No file selected")
            pick_layout.addWidget(self.selected_file_label)

            pick_method_group.setLayout(pick_layout)
            main_layout.addWidget(pick_method_group)

            # === LATEX CONVERSIONS ===
            _GREEK = {
            "alpha":"α","beta":"β","gamma":"γ","delta":"δ","epsilon":"ε","zeta":"ζ","eta":"η",
            "theta":"θ","iota":"ι","kappa":"κ","lambda":"λ","mu":"μ","nu":"ν","xi":"ξ",
            "pi":"π","rho":"ρ","sigma":"σ","tau":"τ","upsilon":"υ","phi":"φ","chi":"χ",
            "psi":"ψ","omega":"ω",
            }
            
            def toHTMLMath(s: str) -> str:
                t = html.escape(s)

                # 1) underscores → HTML subscript tags
                def _subber(m):
                    base = m.group(1)
                    subs = m.group(2)
                    for part in subs.split('_'):
                        base += f'<sub>{part}</sub>'
                    return base
                t = re.sub(r'([A-Za-zΑ-Ωα-ω]+)_([A-Za-z0-9_]+)', _subber, t)

                # 2) greek conversion inside and outside subscripts
                for name, sym in _GREEK.items():
                    # Replace in normal text
                    t = re.sub(rf'\b{re.escape(name)}\b', sym, t)
                    # Replace inside <sub>...</sub>
                    t = re.sub(rf'(<sub>){re.escape(name)}(</sub>)', rf'\1{sym}\2', t)

                # 3) superscripts
                t = re.sub(r'\^([0-9]+)', r'<sup>\1</sup>', t)

                # 4) cosmetic replace for (0-1)
                t = t.replace('(0-1)', '[0, 1]')

                return t

            def addGridFields(field_dict, defaults, title, tooltips=None, on_change=False):
                group = QGroupBox(title)
                layout = QGridLayout()
                tts = tooltips or {}

                def _is_bool_like(val: str) -> bool:
                    return isinstance(val, str) and val.strip().lower() in ("true", "false")

                # helper to connect widget change -> on_change() if provided
                def _wire_change(widget, kind="auto"):
                    if not callable(on_change):
                        return
                    try:
                        if isinstance(widget, QLineEdit):
                            widget.textChanged.connect(lambda *_: on_change())
                        elif isinstance(widget, QComboBox):
                            # use currentTextChanged so we react to programmatic + user changes
                            widget.currentTextChanged.connect(lambda *_: on_change())
                        else:
                            # fallback: try generic signals if needed
                            if hasattr(widget, "editingFinished"):
                                widget.editingFinished.connect(lambda *_: on_change())
                    except Exception:
                        pass

                row = 0
                col = 0

                for key, default in defaults.items():
                    key_html = toHTMLMath(key)
                    label = QLabel(key_html.replace('</span></body></html>', ':</span></body></html>'))

                    # tooltip
                    tt_raw = tts.get(key, "")
                    tt_html = toHTMLMath(tt_raw) if tt_raw else ""
                    if tt_html:
                        label.setToolTip(tt_html)

                    # --- Special handling for pick_offset ---
                    if key == "pick_offset":
                        # Dropdown: center, leading-edge, custom
                        combo = QComboBox()
                        combo.addItems(["center", "leading-edge", "custom"])

                        def _is_floatlike(s):
                            try:
                                float(str(s))
                                return True
                            except Exception:
                                return False

                        custom_edit = QLineEdit()
                        custom_edit.setPlaceholderText("e.g. 0.25")

                        if str(default) in ("center", "leading-edge"):
                            combo.setCurrentText(str(default))
                            custom_edit.setEnabled(False)
                            custom_edit.setText("")
                        elif _is_floatlike(default):
                            combo.setCurrentText("custom")
                            custom_edit.setEnabled(True)
                            custom_edit.setText(str(default))
                        else:
                            combo.setCurrentText("leading-edge")
                            custom_edit.setEnabled(False)
                            custom_edit.setText("")

                        if tt_html:
                            combo.setToolTip(tt_html)
                            custom_edit.setToolTip(tt_html)

                        # Toggle custom field
                        def _on_pick_offset_changed(text):
                            custom_edit.setEnabled(text == "custom")
                            # also notify about change
                            if callable(on_change):
                                on_change()

                        combo.currentTextChanged.connect(_on_pick_offset_changed)

                        # Place widgets
                        layout.addWidget(label, row, col)
                        h = QHBoxLayout()
                        h.addWidget(combo, 1)
                        h.addWidget(custom_edit, 1)
                        container = QtWidgets.QWidget()
                        container.setLayout(h)      
                        layout.addWidget(container, row, col + 1)

                        # Store references (two entries for later resolution)
                        field_dict["pick_offset_mode"] = combo
                        field_dict["pick_offset_custom"] = custom_edit

                        # Wire change notifications
                        _wire_change(combo)
                        _wire_change(custom_edit)

                    else:
                        # --- default behavior for everything else ---
                        if _is_bool_like(default):
                            field = QComboBox()
                            field.addItems(["True", "False"])
                            field.setCurrentText("True" if str(default).strip().lower() == "true" else "False")
                        else:
                            field = QLineEdit(default)

                        if tt_html:
                            field.setToolTip(tt_html)

                        layout.addWidget(label, row, col)
                        layout.addWidget(field, row, col + 1)
                        field_dict[key] = field

                        # Wire change notifications
                        _wire_change(field)

                    # advance grid position (2 columns per row)
                    if col == 0:
                        col = 2
                    else:
                        col = 0
                        row += 1

                group.setLayout(layout)
                return group  # Return the group widget directly

            # === PSO Settings ===
            self.pso_fields = {}
            pso_defaults = {
                "w (0-1)": "0.9", "c_1 (0-1)": "0.4", "c_2 (0-1)": "0.3",
                "max itter": "100", "n_particles": "100", "V_c (0-1)": "0.3",
                "ftol": "1e-4", "ftol_itter": "25", "expl_c": "3", "P_sigma": "3"
            }

            # === ASTRA General Settings ===
            self.astra_fields = {}
            astra_defaults = {
                "star_thresh": "3", "min SNR": "5",
                "P_crop": "1.5", "sigma_init (px)": "2", "sigma_max": "1.2",
                "L_max": "1.5", "Verbose": "False", "photom_thresh" : "0.01", 
                "Save Animation": "False", "pick_offset" : "leading-edge"
            }

            # === Kalman Filter Settings ===
            self.kalman_fields = {}
            kalman_defaults = {
                "Monotonicity": "True", "sigma_xy (px)": "0.5", "sigma_vxy (%)": "100", "save results" : "False"
            }

            # === PARAMETER GUIDE ===
            PSO_TT = {
                "w (0-1)": "PSO particle inertia. Higher = more exploration.",
                "c_1 (0-1)": "Cognitive weight (pull to particle's best).",
                "c_2 (0-1)": "Social weight (pull to global best).",
                "max itter": "Maximum PSO iterations.",
                "n_particles": "Number of PSO particles.",
                "V_c (0-1)": "Max velocity as fraction of parameter range.",
                "ftol": "Stop when objective change % < ftol.",
                "ftol_itter": "Minimum consecutive iters below ftol to stop.",
                "expl_c": "Initial seeding spread coefficient. Higher = more exploration.",
                "P_sigma": "Second-pass bound looseness for local fitting. Higher = looser bounds"
            }

            ASTRA_TT = {
                "star_thresh": "Background mask threshold (σ above mean).",
                "min SNR": "Minimum SNR to keep a pick.",
                "P_crop": "Crop padding coefficient.",
                "sigma_init (px)": "Initial Gaussian σ guess (px).",
                "sigma_max": "Max σ multiplier (upper bound).",
                "L_max": "Max length multiplier (upper bound).",
                "photom_thresh": "Luminosity threshold for photometry pixels (fraction of peak).",
                "Verbose": "Verbose console logging (True/False).",
                "Save Animation" : "Save animation showing fit, crop, and residuals for each frame.",
                "pick_offset" : "Pick position relative to the Gaussian center along the streak axis. Options: 'center', 'leading-edge', or a custom float (multiples of length STD)."
            }   

            KALMAN_TT = {
                "Monotonicity": "Enforce monotonic motion along dominant axis (True/False).",
                "sigma_xy (px)": "STD of position estimate errors (px).",
                "sigma_vxy (%)": "STD of velocity estimate errors (in percent).",
                "save results" : "Save the uncertainties from the kalman filter into a .csv file"
            }

            main_layout.addWidget(
                addGridFields(self.pso_fields, pso_defaults, "PSO PARAMETER SETTINGS", PSO_TT, on_change=self.storeConfig)
            )
            main_layout.addWidget(
                addGridFields(self.astra_fields, astra_defaults, "ASTRA PARAMETER SETTINGS", ASTRA_TT, on_change=self.storeConfig)
            )
            main_layout.addWidget(
                addGridFields(self.kalman_fields, kalman_defaults, "KALMAN FILTER SETTINGS", KALMAN_TT, on_change=self.storeConfig)
            )

            # === Progress Bar ===
            self.progress_bar = QProgressBar()
            self.progress_bar.setRange(0, 100)
            self.progress_bar.setValue(0)
            # Progress label and ASTRA status indicator
            progress_status_layout = QHBoxLayout()
            progress_label = QLabel("Progress:")
            progress_status_layout.addWidget(progress_label)

            # ASTRA status label and dot
            self.astra_status_label = QLabel("ASTRA:")
            self.astra_status_dot = QLabel()

            # Kalman status label and dot
            self.kalman_status_label = QLabel("KALMAN:")
            self.kalman_status_dot = QLabel()

            # Place ASTRA and KALMAN status beside each other, right-aligned
            progress_status_layout.addStretch()
            progress_status_layout.addWidget(self.astra_status_label)
            progress_status_layout.addWidget(self.astra_status_dot)
            progress_status_layout.addSpacing(16)  # Optional: add space between ASTRA and KALMAN
            progress_status_layout.addWidget(self.kalman_status_label)
            progress_status_layout.addWidget(self.kalman_status_dot)

            main_layout.addLayout(progress_status_layout)
            main_layout.addWidget(self.progress_bar)

            # === Control Buttons ===
            btn_layout = QHBoxLayout()
            self.run_astra_btn = QPushButton("RUN ASTRA")
            self.run_kalman_btn = QPushButton("RUN KALMAN")
            self.run_astra_btn.clicked.connect(self.startASTRAThread)
            self.run_kalman_btn.clicked.connect(self.startKalmanThread)
            btn_layout.addWidget(self.run_astra_btn)
            btn_layout.addWidget(self.run_kalman_btn)
            main_layout.addLayout(btn_layout)

            # Move REVERT button below RUN ASTRA/KALMAN buttons as one row
            revert_layout = QHBoxLayout()
            self.set_prev_picks_button = QPushButton("REVERT ASTRA/KALMAN PICKS")
            self.set_prev_picks_button.clicked.connect(self.setPreviousPicks)
            revert_layout.addWidget(self.set_prev_picks_button)
            main_layout.addLayout(revert_layout)

            # Now that buttons exist, set initial status
            self.setASTRAStatus(False)  # Default to not ready (red)
            self.setKalmanStatus(False)  # Default to not ready (red)
            self.setRevertStatus(False)  # Default to not ready (disabled)

            self.setLayout(main_layout)

        def setConfig(self, config):
            """
            Updates the configuration and sets all UI elements to match the new config values.
            
            Args:
                config (dict): Configuration dictionary with pso, astra, and kalman settings
            """
            self.config = config
            
            # Update file path if provided
            if "file_path" in config and config["file_path"]:
                self.selected_file_label.setText(config["file_path"])
            
            # Update PSO fields
            if "pso" in config:
                for key, value in config["pso"].items():
                    if key in self.pso_fields:
                        if hasattr(self.pso_fields[key], "setCurrentText"):
                            self.pso_fields[key].setCurrentText(str(value))
                        else:
                            self.pso_fields[key].setText(str(value))
            
            # Update ASTRA fields, handling pick_offset specially
            if "astra" in config:
                for key, value in config["astra"].items():
                    # Skip special pick_offset handling for now
                    if key == "pick_offset":
                        continue
                    
                    if key in self.astra_fields:
                        if hasattr(self.astra_fields[key], "setCurrentText"):
                            self.astra_fields[key].setCurrentText(str(value))
                        else:
                            self.astra_fields[key].setText(str(value))
                
                # Special handling for pick_offset
                if "pick_offset" in config["astra"]:
                    pick_offset = config["astra"]["pick_offset"]
                    
                    # Check if we have the mode + custom fields
                    if "pick_offset_mode" in self.astra_fields and "pick_offset_custom" in self.astra_fields:
                        # If pick_offset is "center" or "leading-edge", set mode and clear custom
                        if pick_offset in ["center", "leading-edge"]:
                            self.astra_fields["pick_offset_mode"].setCurrentText(pick_offset)
                            self.astra_fields["pick_offset_custom"].setText("")
                            self.astra_fields["pick_offset_custom"].setEnabled(False)
                        # Otherwise it's a custom value
                        else:
                            self.astra_fields["pick_offset_mode"].setCurrentText("custom")
                            self.astra_fields["pick_offset_custom"].setText(str(pick_offset))
                            self.astra_fields["pick_offset_custom"].setEnabled(True)
                    # Fallback for backward compatibility
                    elif "pick_offset" in self.astra_fields:
                        if hasattr(self.astra_fields["pick_offset"], "setCurrentText"):
                            self.astra_fields["pick_offset"].setCurrentText(str(pick_offset))
                        else:
                            self.astra_fields["pick_offset"].setText(str(pick_offset))
            
            # Update Kalman fields
            if "kalman" in config:
                for key, value in config["kalman"].items():
                    if key in self.kalman_fields:
                        if hasattr(self.kalman_fields[key], "setCurrentText"):
                            self.kalman_fields[key].setCurrentText(str(value))
                        else:
                            self.kalman_fields[key].setText(str(value))
            
            # Refresh readiness indicators
            if hasattr(self.skyfit_instance, "checkASTRACanRun"):
                self.skyfit_instance.checkASTRACanRun()
            if hasattr(self.skyfit_instance, "checkKalmanCanRun"):
                self.skyfit_instance.checkKalmanCanRun()

        def selectFile(self):
            """Opens dialog to select ECSV/txt file"""
            file_path, _ = QFileDialog.getOpenFileName(
                self,
                "Select the ECSV or TXT file",
                "",
                "ECSV or TXT files (*.ecsv *.txt);;All files (*)"
            )
            if file_path:
                self.selected_file_label.setText(file_path)
                self.storeConfig()
                if self.load_picks_callback:
                    self.load_picks_callback(self.config)

        def _stopAstraWorker(self, hard_kill_timeout_ms=3000):
            """Try to stop Astra worker gracefully; escalate if needed."""
            if hasattr(self, "thread") and self.thread and self.thread.isRunning():
                try:
                    if hasattr(self, "worker") and self.worker:
                        # cooperative stop request
                        if hasattr(self.worker, "stop"):
                            self.worker.stop()
                    # ask the thread to finish its event loop
                    self.thread.requestInterruption()
                    self.thread.quit()
                    if not self.thread.wait(hard_kill_timeout_ms):
                        # last resort (unsafe): terminate
                        self.thread.terminate()
                        self.thread.wait(1000)
                except Exception:
                    pass  # don't block close on errors

        def _stopKalmanWorker(self, hard_kill_timeout_ms=3000):
            if hasattr(self, "kalman_worker") and self.kalman_worker and self.kalman_worker.isRunning():
                try:
                    # cooperative stop
                    if hasattr(self.kalman_worker, "stop"):
                        self.kalman_worker.stop()
                    self.kalman_worker.requestInterruption()
                    self.kalman_worker.quit()
                    self.kalman_worker.wait(hard_kill_timeout_ms)
                except Exception:
                    pass

        def _handleClose(self):
            # Stop background work
            self._stopKalmanWorker()
            self._stopAstraWorker()

            # Fire optional close callback
            if callable(self.on_close_callback):
                try:
                    self.on_close_callback()
                except Exception:
                    pass

        def closeEvent(self, event):
            self._is_closing = True
            # if you clear the handle on the parent, do it before finished signals run:
            if self.skyfit_instance is not None and getattr(self.skyfit_instance, "astra_dialog", None) is self:
                self.skyfit_instance.astra_dialog = None

            print("Closed ASTRA GUI - Aborting all threaded processes")
            # stop workers (your existing stop logic here)
            self._stopKalmanWorker()
            self._stopAstraWorker()
            super().closeEvent(event)

        def reject(self):
            # Triggered by ESC/window manager close as well
            self._handleClose()
            super().reject()

        def setRevertStatus(self, ready):
            """
            Sets the revert status button state.
            """
            self.set_prev_picks_button.setEnabled(ready)

        def setASTRAStatus(self, ready, hover_text=""):
            """
            Sets the ASTRA status dot color: green if ready, red if not.
            If ready == "WARN", sets color to yellow and text to READY.
            Optionally sets a tooltip (hover text) to inform the user.
            Disables the ASTRA button if not ready.
            """
            if ready == "WARN":
                status_text = "READY"
                color = "#FFC107"  # Yellow
                enable_btn = True
            elif ready == "PROCESSING":
                status_text = "RUNNING"
                color = "#2196F3"  # Blue
                enable_btn = False
            else:
                status_text = "READY" if ready else "NOT READY"
                color = "#4CAF50" if ready else "#F44336"  # Green or Red
                enable_btn = bool(ready)
            self.astra_status_dot.setText(status_text)
            self.astra_status_dot.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.astra_status_dot.setStyleSheet(
                f"background-color: {color}; color: white; border-radius: 6px; min-width: 80px; min-height: 20px;"
                "max-height: 40px; font-weight: bold;"
            )
            self.astra_status_dot.setToolTip(hover_text or "")
            self.run_astra_btn.setEnabled(enable_btn)

        def setKalmanStatus(self, ready, hover_text=""):
            """
            Sets the Kalman status dot color: green if ready, red if not.
            Optionally sets a tooltip (hover text) to inform the user.
            Disables the KALMAN button if not ready.
            """

            if ready == "WARN":
                status_text = "READY"
                color = "#FFC107"  # Yellow
                enable_btn = True
            elif ready == "PROCESSING":
                status_text = "RUNNING"
                color = "#2196F3"  # Blue
                enable_btn = False
            else:
                status_text = "READY" if ready else "NOT READY"
                color = "#4CAF50" if ready else "#F44336"  # Green or Red
                enable_btn = bool(ready)
            self.kalman_status_dot.setText(status_text)
            self.kalman_status_dot.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.kalman_status_dot.setStyleSheet(
                f"background-color: {color}; color: white; border-radius: 6px; min-width: 80px; min-height: 20px;" 
                "max-height: 40px; font-weight: bold;"
            )
            self.kalman_status_dot.setToolTip(hover_text or "")
            self.run_kalman_btn.setEnabled(enable_btn)

        def updateProgress(self, value):
            """Sets the progress bar to a given value
            args:
                - value (int): The value to set the progress bar to (0-100).
            """
            self.progress_bar.setValue(value)
        
        def storeConfig(self):
            """
            Stores the current configuration from the UI elements.
            """
            def _value_of(w):
                # QComboBox has currentText(); QLineEdit has text()
                return w.currentText() if hasattr(w, "currentText") else w.text()

            # PSO and Kalman straight-through
            pso = {k: _value_of(v) for k, v in self.pso_fields.items()}
            kalman = {k: _value_of(v) for k, v in self.kalman_fields.items()}

            # ASTRA: handle pick_offset specially
            astra = {}
            for k, v in self.astra_fields.items():
                if k not in ("pick_offset_mode", "pick_offset_custom"):
                    astra[k] = _value_of(v)

            # Resolve pick_offset final value
            if "pick_offset_mode" in self.astra_fields and "pick_offset_custom" in self.astra_fields:
                mode = self.astra_fields["pick_offset_mode"].currentText()
                if mode == "custom":
                    custom_val = self.astra_fields["pick_offset_custom"].text().strip()
                    # Store the FLOAT STRING itself, NOT the word 'custom'
                    astra["pick_offset"] = custom_val
                else:
                    astra["pick_offset"] = mode
            else:
                # Backward-compat fallback
                astra["pick_offset"] = _value_of(self.astra_fields.get("pick_offset", QLineEdit("leading-edge")))

            self.config = {
                "file_path": self.selected_file_label.text(),
                "pso":   pso,
                "astra": astra,
                "kalman": kalman,
            }

            # Store config in parent in case of close
            self.skyfit_instance.astra_config_params = self.config


        def getConfig(self):
            """Returns the ASTRA config object."""
            self.storeConfig()
            return self.config
        
        def startASTRAThread(self):
            """Creates and runs an ASTRA process on a seperate worker thread"""

            self.storeConfig()
            errors = self.checkConfig()
            if errors != {}:
                self.skyfit_instance.setMessageBox(title="ASTRA Configuration Error",
                                                message="\n".join(errors.values()),
                                                type='error')
                return

            config = self.getConfig()

            self.thread = QThread()
            self.worker = AstraWorker(config, self.skyfit_instance)
            print('ASTRA Object Created! Processing beginning (30-80 seconds)...')
            self.worker.moveToThread(self.thread)

            self.run_astra_btn.setEnabled(False)
            self.run_kalman_btn.setEnabled(False)
            self.file_picker_button.setEnabled(False)
            self.set_prev_picks_button.setEnabled(False)
            self.setASTRAStatus("PROCESSING", "ASTRA is running...")

            self.worker.progress.connect(self.updateProgress)

            self.thread.started.connect(self.worker.run)

            self.worker.results_ready.connect(
                self.skyfit_instance.integrateASTRAResults, 
                QtCore.Qt.ConnectionType.QueuedConnection
            )

            # Clean up and re-enable UI
            self.worker.finished.connect(self.thread.quit)
            self.worker.finished.connect(self.worker.deleteLater)
            self.thread.finished.connect(self.thread.deleteLater)
            

            # Restore interactivity
            self.worker.finished.connect(lambda: (not getattr(self, "_is_closing", False)) and self.file_picker_button.setEnabled(True))

            # Only call parent checks if THIS dialog is still the active one
            self.worker.finished.connect(lambda:
                (self.skyfit_instance is not None)
                and (getattr(self.skyfit_instance, "astra_dialog", None) is self)
                and self.skyfit_instance.checkASTRACanRun()
            )
            self.worker.finished.connect(lambda:
                (self.skyfit_instance is not None)
                and (getattr(self.skyfit_instance, "astra_dialog", None) is self)
                and self.skyfit_instance.checkKalmanCanRun()
            )
            self.worker.finished.connect(lambda:
                (self.skyfit_instance is not None)
                and (getattr(self.skyfit_instance, "astra_dialog", None) is self)
                and self.skyfit_instance.checkPickRevertCanRun()
            )

            self.thread.start()

        def setPreviousPicks(self):
            """Hits parent instance to revert picks to previous state"""
            self.skyfit_instance.reverseASTRAPicks()
        
        def checkFloat(self, value):
            """Checks if a value is castable to float"""
            try:
                float(value)
                return True
            except (ValueError, TypeError):
                return False

        def checkConfig(self):
            """Checks the config only has valid values"""
            config = self.getConfig()

            pso_ranges_and_types = {
                "w (0-1)": (0.0, 1.0, float),
                "c_1 (0-1)": (0.0, 1.0, float),
                "c_2 (0-1)": (0.0, 1.0, float),
                "max itter": (1, None, int),
                "n_particles": (1, None, int),
                "V_c (0-1)": (0.0, 1.0, float),
                "ftol": (0.0, 100.0, float),
                "ftol_itter": (1, None, int),
                "expl_c": (1.0, None, float),
                "P_sigma": (0.0, None, float)
            }

            astra_ranges_and_types = {
                "star_thresh": (0, None, float), "min SNR": (0, None, float),
                "P_crop": (0, None, float), "sigma_init (px)": (0.1, None, float), "sigma_max": (1, None, float),
                "L_max": (1, None, float), "Verbose": (True, False, bool), "photom_thresh": (0, 1, float),
                "Save Animation": (True, False, bool),
                # NOTE: only 'center' and 'leading-edge' are valid literals; 'custom' is resolved to a float string at store time
                "pick_offset": (["center", "leading-edge"], None, str)
            }
            kalman_ranges_and_types = {
                "Monotonicity": (True, False, bool), "sigma_xy (px)": (0, None, float), 
                "sigma_vxy (%)": (0, None, float), "save results": (True, False, bool)
            }

            errors = {}

            # Check PSO parameters
            for param, (min_val, max_val, param_type) in pso_ranges_and_types.items():
                value_str = config["pso"].get(param, "")
                try:
                    if param_type == bool:
                        value = value_str.strip().lower() == "true"
                        if value not in [True, False]:
                            errors[f"pso.{param}"] = f"{param} must be True or False, got {value_str}"
                    else:
                        value = param_type(value_str)
                        if min_val is not None and value < min_val:
                            errors[f"pso.{param}"] = f"{param} must be >= {min_val}, got {value}"
                        elif max_val is not None and value > max_val:
                            errors[f"pso.{param}"] = f"{param} must be <= {max_val}, got {value}"
                except (ValueError, TypeError):
                    errors[f"pso.{param}"] = f"{param} must be {param_type.__name__}, got {value_str}"

            # Check ASTRA parameters
            for param, (min_val, max_val, param_type) in astra_ranges_and_types.items():
                value_str = config["astra"].get(param, "")
                try:
                    if param == "pick_offset":
                        value = value_str.strip()
                        # Allow literals or a float
                        if value not in ["center", "leading-edge"] and self.checkFloat(value) is False:
                            errors[f"astra.{param}"] = (
                                f"{param} must be 'center', 'leading-edge', or a float; got {value_str}"
                            )
                    elif param_type == bool:
                        value = value_str.strip().lower() == "true"
                        if value not in [True, False]:
                            errors[f"astra.{param}"] = f"{param} must be True or False, got {value_str}"
                    else:
                        value = param_type(value_str)
                        if min_val is not None and value < min_val:
                            errors[f"astra.{param}"] = f"{param} must be >= {min_val}, got {value}"
                        elif max_val is not None and value > max_val:
                            errors[f"astra.{param}"] = f"{param} must be <= {max_val}, got {value}"
                except (ValueError, TypeError):
                    errors[f"astra.{param}"] = f"{param} must be {param_type.__name__}, got {value_str}"

            # Check Kalman parameters
            for param, (min_val, max_val, param_type) in kalman_ranges_and_types.items():
                value_str = config["kalman"].get(param, "")
                try:
                    if param_type == bool:
                        value = value_str.strip().lower() == "true"
                        if value not in [True, False]:
                            errors[f"kalman.{param}"] = f"{param} must be True or False, got {value_str}"
                    else:
                        value = param_type(value_str)
                        if min_val is not None and value < min_val:
                            errors[f"kalman.{param}"] = f"{param} must be >= {min_val}, got {value}"
                        elif max_val is not None and value > max_val:
                            errors[f"kalman.{param}"] = f"{param} must be <= {max_val}, got {value}"
                except (ValueError, TypeError):
                    errors[f"kalman.{param}"] = f"{param} must be {param_type.__name__}, got {value_str}"

            return errors


        def startKalmanThread(self):
            """Creates and runs a Kalman process on a separate worker thread"""

            self.storeConfig()
            errors = self.checkConfig()
            if errors != {}:
                self.skyfit_instance.setMessageBox(title="ASTRA Configuration Error",
                                                message="\n".join(errors.values()),
                                                type='error')
                return
            self.config = self.getConfig()

            self.run_kalman_btn.setEnabled(False)
            self.run_astra_btn.setEnabled(False)
            self.file_picker_button.setEnabled(False)
            self.set_prev_picks_button.setEnabled(False)
            self.setASTRAStatus("PROCESSING", "ASTRA is running...")

            self.kalman_worker = KalmanWorker(self.skyfit_instance, self.config)
            self.kalman_worker.progress.connect(self.updateProgress)
            self.kalman_worker.results_ready.connect(
                self.skyfit_instance.applyKalmanResults,
                QtCore.Qt.ConnectionType.QueuedConnection
            )

            # Restore interactivity
            self.kalman_worker.finished.connect(lambda: (not getattr(self, "_is_closing", False)) and self.file_picker_button.setEnabled(True))

            self.kalman_worker.finished.connect(lambda:
                (self.skyfit_instance is not None)
                and (getattr(self.skyfit_instance, "astra_dialog", None) is self)
                and self.skyfit_instance.checkASTRACanRun()
            )
            self.kalman_worker.finished.connect(lambda:
                (self.skyfit_instance is not None)
                and (getattr(self.skyfit_instance, "astra_dialog", None) is self)
                and self.skyfit_instance.checkKalmanCanRun()
            )
            self.kalman_worker.finished.connect(lambda:
                (self.skyfit_instance is not None)
                and (getattr(self.skyfit_instance, "astra_dialog", None) is self)
                and self.skyfit_instance.checkPickRevertCanRun()
            )

            self.kalman_worker.finished.connect(lambda: (not getattr(self, "_is_closing", False)) and self.updateProgress(100))

            self.kalman_worker.start()  

    class KalmanWorker(QThread):
        progress = pyqtSignal(int)
        finished = pyqtSignal()
        results_ready = pyqtSignal(object)

        def __init__(self, skyfit_instance, config):
            super().__init__()
            self.skyfit_instance = skyfit_instance
            self.config = config
            self._stop = False

        def stop(self):
            self._stop = True

        def _progress_guard(self, value):
            if self._stop or self.isInterruptionRequested():
                raise RuntimeError("Kalman aborted by user")
            self.progress.emit(value)

        def run(self):
            try:

                if self._stop or self.isInterruptionRequested():
                    self.finished.emit()
                    return
                
                result = self.skyfit_instance.runKalmanFromConfig(
                    self.config, progress_callback=self._progress_guard
                )

                if result is not None:
                    self.results_ready.emit(result)

            except Exception as e:
                print(f'Error running Kalman: {e}')

            finally:
                self.finished.emit()

    class AstraWorker(QObject):
        finished = pyqtSignal()
        progress = pyqtSignal(int)
        results_ready = pyqtSignal(object)

        def __init__(self, config, skyfit_instance):
            super().__init__()
            self.config = config
            self.skyfit_instance = skyfit_instance
            self._stop = False

        def stop(self):
            self._stop = True

        def _progress_guard(self, value):
            # Called by ASTRA during processing
            if self._stop:
                raise RuntimeError("ASTRA aborted by user")
            self.progress.emit(value)

        def run(self):
            # try:
            # Optional early exit
            if self._stop:
                print('early exit')
                self.finished.emit()
                return

            # Prepare data
            data_dict = self.skyfit_instance.prepareASTRAData(self.config)
            if data_dict is False or self._stop:
                print('no data dict')
                self.finished.emit()
                return

            # Run ASTRA; pass our guard so we can interrupt mid-flight
            astra = ASTRA(**data_dict, progress_callback=self._progress_guard)
            if self._stop:
                print('interupted')
                self.finished.emit()
                return

            astra.process()

            if not self._stop:
                self.results_ready.emit(astra)

    def launchASTRAGUI(run_astra_callback=None,
                        run_kalman_callback=None,
                        run_load_callback=None,
                        parent=None,
                        skyfit_instance=None,
                        on_close_callback=None):
        dialog = AstraConfigDialog(
            run_astra_callback=run_astra_callback,
            run_kalman_callback=run_kalman_callback,
            run_load_callback=run_load_callback,
            parent=parent,
            skyfit_instance=skyfit_instance,
            on_close_callback=on_close_callback
        )
        dialog.show()
        return dialog



class CalibrationFilesDialog(QtWidgets.QDialog):
    """Dialog showing calibration file state with per-file independent load/save controls.

    Each file type (Platepar, Config, Mask, Flat, Dark) has its own Load and Save buttons.
    Load picks a single source location. Save supports writing to multiple locations at once.
    """

    FILE_TYPES = ["Platepar", "Config", "Mask", "Flat", "Dark"]

    def __init__(self, plate_tool, parent=None):
        super().__init__(parent)
        self.plate_tool = plate_tool
        self.setWindowTitle("SkyFit2 - File Manager")
        self.setMinimumWidth(580)

        self._locations = []  # list of (label, resolved_path)
        self._buildLocationList()
        self._buildUI()

    # --- UI builder ---

    def _buildUI(self):
        """Build the dialog UI."""
        layout = QtWidgets.QVBoxLayout(self)
        layout.setSpacing(4)
        layout.setContentsMargins(8, 8, 8, 8)

        # --- Station section with Open Folder / Open File buttons ---
        station_group = QtWidgets.QGroupBox("Station")
        station_vlayout = QtWidgets.QVBoxLayout(station_group)
        station_vlayout.setContentsMargins(8, 4, 8, 4)
        station_vlayout.setSpacing(2)

        folder_label = QtWidgets.QLabel("Data folder")
        folder_label.setStyleSheet("font-weight: bold;")
        station_vlayout.addWidget(folder_label)

        if self.plate_tool.hasData():
            path_text = self._dataFolderText()
        else:
            path_text = "(no data loaded)"
        self._station_path_label = QtWidgets.QLabel(path_text)
        self._station_path_label.setStyleSheet("color: gray; font-size: 11px;")
        self._station_path_label.setWordWrap(True)
        station_vlayout.addWidget(self._station_path_label)

        self._station_warning_label = QtWidgets.QLabel("")
        self._station_warning_label.setStyleSheet("color: #e65100; font-size: 11px;")
        self._station_warning_label.setWordWrap(True)
        self._station_warning_label.hide()
        station_vlayout.addWidget(self._station_warning_label)

        btn_row = QtWidgets.QHBoxLayout()
        folder_btn = QtWidgets.QPushButton("Open Folder...")
        file_btn = QtWidgets.QPushButton("Open File...")
        folder_btn.setFixedWidth(120)
        file_btn.setFixedWidth(120)
        folder_btn.clicked.connect(self._onOpenFolder)
        file_btn.clicked.connect(self._onOpenFile)
        btn_row.addWidget(folder_btn)
        btn_row.addWidget(file_btn)
        btn_row.addStretch()
        station_vlayout.addLayout(btn_row)

        layout.addWidget(station_group)

        # --- File sections ---
        self.sections = {}
        for ftype in self.FILE_TYPES:
            group = self._createFileSection(ftype)
            layout.addWidget(group)

        # --- Bottom buttons ---
        btn_layout = QtWidgets.QHBoxLayout()
        btn_layout.addStretch()
        close_btn = QtWidgets.QPushButton("Close")
        close_btn.clicked.connect(self.accept)
        btn_layout.addWidget(close_btn)
        layout.addLayout(btn_layout)

        # Refresh initial state
        self._refreshAll()

    # --- Open folder / file methods ---

    def _onOpenFolder(self):
        """Prompt to select a folder, warn about unsaved changes, and reload."""

        # Pick folder
        dir_path = str(QtWidgets.QFileDialog.getExistingDirectory(
            self, "Select folder with FF/image files",
            self._openStartDir(), QtWidgets.QFileDialog.Option.ShowDirsOnly))
        if not dir_path:
            return

        self._openPath(dir_path)

    def _onOpenFile(self):
        """Prompt to select a video file or a night archive, warn about unsaved changes, and reload."""

        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Select video file or night archive",
            self._openStartDir(),
            "Video files and night archives (*.mp4 *.avi *.mkv *.mov *.tar.bz2);;"
            "All files (*)")
        if not path:
            return

        self._openPath(path)

    def _openPath(self, path):
        """Warn about unsaved changes and load the given path via changeStation."""
        pt = self.plate_tool

        # Warn about unsaved platepar (only if data is currently loaded)
        if pt.hasData() and pt.platepar_modified:
            reply = QtWidgets.QMessageBox.question(
                self, "Unsaved Changes",
                "The current platepar has unsaved changes.\nSave before changing station?",
                QtWidgets.QMessageBox.StandardButton.Save
                | QtWidgets.QMessageBox.StandardButton.Discard
                | QtWidgets.QMessageBox.StandardButton.Cancel,
                QtWidgets.QMessageBox.StandardButton.Save)
            if reply == QtWidgets.QMessageBox.StandardButton.Cancel:
                return
            if reply == QtWidgets.QMessageBox.StandardButton.Save:
                pt.savePlatepar()

        # Reload via changeStation
        success = pt.changeStation(path)

        # Close the archive which was left, or the new one if it could not be loaded
        errors = closeArchives(keep_dir=pt.dir_path)
        if errors:
            qmessagebox(title="Files not copied", message="\n".join(errors), message_type="error")

        if success:
            self._buildLocationList()
            self._station_path_label.setText(self._dataFolderText())
            self._refreshAll()

    def _openStartDir(self):
        """ Folder in which the open dialogs start: the data folder, or the folder of the opened archive.

        Return:
            [str] Folder path.
        """

        archive = findOpenArchive(self.plate_tool.dir_path)

        return self.plate_tool.dir_path if archive is None else os.path.dirname(archive.archive_path)

    def _dataFolderText(self):
        """ Text which tells what is loaded: the data folder, or the archive and where the saved files go.

        Return:
            [str] The text.
        """

        archive = findOpenArchive(self.plate_tool.dir_path)
        if archive is None:
            return self._shortenPath(self.plate_tool.dir_path)

        # The folder for the saved files is only made when the first one is saved
        if archive.results_dir is None:
            saved_text = "Files saved into the data folder will be copied into a new folder next to the archive"
        else:
            saved_text = "Files saved into the data folder are copied to {:s}".format(
                self._shortenPath(archive.results_dir))

        return "{:s}\n{:s}".format(self._shortenPath(archive.archive_path), saved_text)

    # --- Location helpers ---

    @staticmethod
    def _readStationId(directory):
        """Read stationID from .config in directory, or None on failure."""
        config_path = os.path.join(directory, ".config")
        if not os.path.isfile(config_path):
            return None
        try:
            cp = configparser.ConfigParser()
            cp.read(config_path)
            return cp.get("System", "stationID").strip()
        except Exception:
            return None

    def _detectStationFolder(self):
        """Detect the station folder by probing known paths for a .config with matching stationID.

        Probes in order:
            1. ~/source/Stations/<stationID>/
            2. ~/source/RMS/

        Returns:
            (label, path) tuple if a .config is found, or None.
            Label is "Station" if IDs match, or "Station (ID: <actual_id>)" if mismatched
            (only for ~/source/Stations/ — ~/source/RMS/ is silently skipped on mismatch).
        """
        pt = self.plate_tool
        if not pt.hasData():
            return None

        current_id = getattr(pt.config, 'stationID', None)
        if not current_id:
            return None

        home = os.path.expanduser("~")

        # 1. ~/source/Stations/<stationID>/ — show even on mismatch (directory name
        #    implies intent, warn user if .config inside disagrees)
        stations_dir = os.path.join(home, "source", "Stations", current_id)
        candidate_id = self._readStationId(stations_dir)
        if candidate_id is not None:
            if candidate_id == current_id:
                return ("Station", stations_dir)
            else:
                return ("Station (ID: {})".format(candidate_id), stations_dir)

        # 2. ~/source/RMS/ — only offer if the ID actually matches
        rms_dir = os.path.join(home, "source", "RMS")
        candidate_id = self._readStationId(rms_dir)
        if candidate_id == current_id:
            return ("Station", rms_dir)

        return None

    def _buildLocationList(self):
        """Build deduplicated list of known locations."""
        seen = set()
        entries = []

        def _add(label, path):
            if path is None:
                return
            resolved = os.path.realpath(path)
            if resolved not in seen:
                seen.add(resolved)
                entries.append((label, resolved))

        pt = self.plate_tool
        if pt.hasData():
            # 1. Data Folder (always first)
            _add("Data Folder", pt.dir_path)

            # 2. Station folder (detected from ~/source/Stations/<id>/ or ~/source/RMS/)
            station = self._detectStationFolder()
            if station is not None:
                _add(station[0], station[1])

            # 3. Config Source (if different from above)
            _add("Config Source", pt.config.config_file_path)

            # 4. RMS Root (if different from above, and not a foreign station)
            rms_root = pt.config.rms_root_dir
            rms_root_id = self._readStationId(rms_root) if rms_root else None
            if rms_root_id is None or rms_root_id == getattr(pt.config, 'stationID', None):
                _add("RMS Root", rms_root)

            # 5. Sticky custom locations from this session
            for custom_path in pt._file_manager_custom_locations:
                _add("Custom", custom_path)
        else:
            _add("RMS Root", getRmsRootDir())

        self._locations = entries

    @staticmethod
    def _shortenPath(path):
        """Shorten a path for display by replacing the home directory with ~."""
        home = os.path.expanduser("~")
        if path.startswith(home):
            return "~" + path[len(home):]
        return path

    def _locationMenuLabel(self, label, path):
        return "{} - {}".format(label, self._shortenPath(path))

    # --- Section UI builder ---

    def _createFileSection(self, ftype):
        """Create a group box for a single file type with independent Load/Save controls."""
        group = QtWidgets.QGroupBox()
        vlayout = QtWidgets.QVBoxLayout(group)
        vlayout.setContentsMargins(8, 4, 8, 4)
        vlayout.setSpacing(2)

        # Row 1: type name + status
        top = QtWidgets.QHBoxLayout()
        name_label = QtWidgets.QLabel(ftype)
        name_label.setStyleSheet("font-weight: bold;")
        status_label = QtWidgets.QLabel("")
        status_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignRight)
        top.addWidget(name_label)
        top.addStretch()
        top.addWidget(status_label)
        vlayout.addLayout(top)

        # Row 2: source path
        source_label = QtWidgets.QLabel("")
        source_label.setStyleSheet("color: gray; font-size: 11px;")
        source_label.setWordWrap(True)
        vlayout.addWidget(source_label)

        # Row 3: Load / Save buttons
        btn_row = QtWidgets.QHBoxLayout()
        load_btn = QtWidgets.QPushButton("Load \u25BE")
        save_btn = QtWidgets.QPushButton("Save \u25BE")
        load_btn.setFixedWidth(100)
        save_btn.setFixedWidth(100)

        load_btn.clicked.connect(lambda checked, ft=ftype: self._showLoadMenu(ft, load_btn))
        save_btn.clicked.connect(lambda checked, ft=ftype: self._showSaveDialog(ft))

        btn_row.addWidget(load_btn)
        btn_row.addWidget(save_btn)
        btn_row.addStretch()
        vlayout.addLayout(btn_row)

        self.sections[ftype] = {
            'group': group,
            'status_label': status_label,
            'source_label': source_label,
            'load_btn': load_btn,
            'save_btn': save_btn,
        }

        return group

    # --- Refresh state display ---

    def _setStatus(self, ftype, status):
        """Set the status label for a file type with color coding.

        Status values:
            'Loaded'     - green, file is loaded and in sync with disk
            'Unsaved'    - amber, in-memory changes need saving
            'Not loaded' - gray, nothing present
        """
        label = self.sections[ftype]['status_label']
        label.setText(status)
        if status == "Loaded":
            label.setStyleSheet("color: #2e7d32; font-weight: bold;")  # green
        elif status == "Unsaved":
            label.setStyleSheet("color: #e65100; font-weight: bold;")  # amber
        else:
            label.setStyleSheet("color: gray;")

    def _refreshAll(self):
        """Refresh all sections from the current state."""
        pt = self.plate_tool

        if hasattr(self, '_station_path_label'):
            if pt.hasData():
                self._station_path_label.setText(self._dataFolderText())
            else:
                self._station_path_label.setText("(no data loaded)")

        # Check for station ID mismatches (platepar vs config, and station folder)
        warnings = []
        if pt.hasData() and hasattr(pt, 'platepar') and pt.platepar is not None:
            pp_id = getattr(pt.platepar, 'station_code', None)
            cfg_id = getattr(pt.config, 'stationID', None)
            if pp_id and cfg_id and pp_id != cfg_id:
                warnings.append(
                    "Platepar station '{}' does not match config '{}'".format(pp_id, cfg_id))

        # Check if the detected station folder has a different stationID
        station = self._detectStationFolder()
        if station is not None:
            station_label = station[0]
            if station_label.startswith("Station (ID:"):
                warnings.append(
                    "Station folder has different ID: {}".format(station_label))

        if warnings:
            self._station_warning_label.setText("Warning: " + "; ".join(warnings))
            self._station_warning_label.show()
        else:
            self._station_warning_label.hide()

        # When no data is loaded, show empty state for all sections
        if not pt.hasData():
            for ftype in self.FILE_TYPES:
                self._setStatus(ftype, "Not loaded")
                self.sections[ftype]['source_label'].setText("(no data loaded)")
                self.sections[ftype]['load_btn'].setEnabled(False)
                self.sections[ftype]['save_btn'].setEnabled(False)
            return

        # Enable load/save buttons
        for ftype in self.FILE_TYPES:
            self.sections[ftype]['load_btn'].setEnabled(True)
            self.sections[ftype]['save_btn'].setEnabled(True)

        # Platepar
        pp_source = pt.platepar_file if pt.platepar_file else "(unsaved)"
        if pt.platepar_file and os.path.isfile(pt.platepar_file):
            pp_status = "Unsaved" if pt.platepar_modified else "Loaded"
        else:
            pp_status = "Unsaved"
        self.sections["Platepar"]["source_label"].setText(pp_source)
        self._setStatus("Platepar", pp_status)

        # Config
        cfg_source = pt.config.config_file_name if pt.config.config_file_name else "(unknown)"
        self.sections["Config"]["source_label"].setText(cfg_source)
        self._setStatus("Config", "Unsaved" if pt.isConfigModified() else "Loaded")

        # Mask
        if pt.mask_source_path:
            mask_unsaved = hasattr(pt, 'tab') and hasattr(pt.tab, 'mask') and pt.tab.mask.unsaved
            self.sections["Mask"]["source_label"].setText(pt.mask_source_path)
            self._setStatus("Mask", "Unsaved" if mask_unsaved else "Loaded")
        elif hasattr(pt, 'mask_polygons') and pt.mask_polygons:
            self.sections["Mask"]["source_label"].setText("(drawn, not saved)")
            self._setStatus("Mask", "Unsaved")
        else:
            self.sections["Mask"]["source_label"].setText("(not loaded)")
            self._setStatus("Mask", "Not loaded")

        # Flat
        if pt.flat_source_path and pt.flat_struct is not None:
            self.sections["Flat"]["source_label"].setText(pt.flat_source_path)
            self._setStatus("Flat", "Loaded")
        elif pt.flat_struct is not None:
            self.sections["Flat"]["source_label"].setText("(loaded)")
            self._setStatus("Flat", "Loaded")
        else:
            self.sections["Flat"]["source_label"].setText("(not loaded)")
            self._setStatus("Flat", "Not loaded")

        # Disable flat save if no source file to copy
        flat_can_save = (pt.flat_struct is not None and pt.flat_source_path
                         and os.path.isfile(pt.flat_source_path))
        self.sections["Flat"]["save_btn"].setEnabled(flat_can_save)
        if not flat_can_save:
            self.sections["Flat"]["save_btn"].setToolTip("No flat source file to copy")
        else:
            self.sections["Flat"]["save_btn"].setToolTip("")

        # Dark
        if pt.dark_source_path and pt.dark is not None:
            self.sections["Dark"]["source_label"].setText(pt.dark_source_path)
            self._setStatus("Dark", "Loaded")
        elif pt.dark is not None:
            self.sections["Dark"]["source_label"].setText("(loaded)")
            self._setStatus("Dark", "Loaded")
        else:
            self.sections["Dark"]["source_label"].setText("(not loaded)")
            self._setStatus("Dark", "Not loaded")

        # Disable dark save if no source file to copy
        dark_can_save = (pt.dark is not None and pt.dark_source_path
                         and os.path.isfile(pt.dark_source_path))
        self.sections["Dark"]["save_btn"].setEnabled(dark_can_save)
        if not dark_can_save:
            self.sections["Dark"]["save_btn"].setToolTip("No dark source file to copy")
        else:
            self.sections["Dark"]["save_btn"].setToolTip("")

    # --- Load: pick one location ---

    def _showLoadMenu(self, ftype, button):
        """Show a popup menu with known locations + Browse for loading a single file."""

        if not self.plate_tool.hasData():
            return

        menu = QtWidgets.QMenu(self)

        for label, path in self._locations:
            action = menu.addAction(self._locationMenuLabel(label, path))
            action.setData(path)

        menu.addSeparator()
        browse_action = menu.addAction("Browse...")
        browse_action.setData("__browse__")

        chosen = menu.exec_(button.mapToGlobal(button.rect().bottomLeft()))
        if chosen is None:
            return
        path = chosen.data()
        if path == "__browse__":
            path = self._browseForLoad(ftype)
            if not path:
                return
        self._loadFile(ftype, path)

    def _browseForLoad(self, ftype):
        """Open a file browser appropriate for the given file type."""
        start_dir = self.plate_tool.dir_path
        if ftype == "Platepar":
            path, _ = QtWidgets.QFileDialog.getOpenFileName(
                self, "Load Platepar", start_dir,
                "Platepar files (*.cal);;All files (*)")
            return path
        elif ftype == "Config":
            # Use folder picker — _loadFile will find .config in the selected directory
            path = str(QtWidgets.QFileDialog.getExistingDirectory(
                self, "Select folder containing config", start_dir,
                QtWidgets.QFileDialog.Option.ShowDirsOnly))
            return path
        elif ftype == "Mask":
            path, _ = QtWidgets.QFileDialog.getOpenFileName(
                self, "Load Mask", start_dir,
                "BMP files (*.bmp);;All files (*)")
            return path
        elif ftype == "Flat":
            path, _ = QtWidgets.QFileDialog.getOpenFileName(
                self, "Load Flat", start_dir,
                "Image files (*.png *.jpg *.bmp);;All files (*)")
            return path
        elif ftype == "Dark":
            path, _ = QtWidgets.QFileDialog.getOpenFileName(
                self, "Load Dark", start_dir,
                "Image files (*.png *.jpg *.bmp *.nef *.cr2);;All files (*)")
            return path
        return None

    def _loadFile(self, ftype, path):
        """Load a single file type from the given path (file or directory)."""
        pt = self.plate_tool
        result = None

        if ftype == "Platepar":

            # A folder holds the platepar under the name Save writes there
            if os.path.isdir(path):
                path = os.path.join(path, self._targetFileName("Platepar", path))
            if os.path.isfile(path):
                try:
                    # update=True only if UI is set up
                    update = hasattr(pt, 'tab')
                    pt.loadPlatepar(update=update, platepar_file=path)
                    pt.platepar_modified = False
                    result = "Platepar loaded from: " + path
                except Exception as e:
                    result = "Platepar load failed: " + repr(e)
            else:
                result = "Platepar not found: " + path

        elif ftype == "Config":
            if os.path.isdir(path):
                # Search for config files in the directory
                config_files = [f for f in os.listdir(path)
                    if f.endswith('.config') or f.endswith('.cfg')]
                if len(config_files) == 1:
                    path = os.path.join(path, config_files[0])
                elif len(config_files) > 1:
                    result = "Multiple config files found in: " + path
                else:
                    result = "No config file found in: " + path
            if result is None and os.path.isfile(path):
                try:
                    pt.config = cr.parse(path)
                    pt.initStarDetectionOverrides()

                    # The platepar in memory carries the location, resolution, gamma and station
                    # ID of the config that was active when it was loaded. Re-sync it so a fit
                    # and save after a config switch use the new config's values.
                    if pt.platepar is not None:
                        if pt.syncPlateparFromConfig(pt.platepar):
                            pt.platepar_modified = True
                        if hasattr(pt, 'tab'):
                            pt.updateStars()
                            pt.tab.param_manager.updatePlatepar()
                            pt.updateLeftLabels()

                    result = "Config loaded from: " + path
                except Exception as e:
                    result = "Config load failed: " + repr(e)
            elif result is None:
                result = "Config not found: " + path

        elif ftype == "Mask":

            # A folder holds the mask under the name Save writes there
            if os.path.isdir(path):
                path = os.path.join(path, self._targetFileName("Mask", path))
            if os.path.isfile(path):
                try:
                    if pt.loadMaskFromFile(path):
                        result = "Mask loaded from: " + path
                    else:
                        result = "Mask load failed: could not read " + path
                except Exception as e:
                    result = "Mask load failed: " + repr(e)
            else:
                result = "Mask not found: " + path

        elif ftype == "Flat":
            if os.path.isdir(path):
                # Search for known flat file names in the directory
                for fname in [pt.config.flat_file, "flat.png"]:
                    fpath = os.path.join(path, fname)
                    if os.path.isfile(fpath):
                        path = fpath
                        break
                else:
                    result = "Flat not found in: " + path

            if result is None:  # found a file
                try:
                    flat = loadFlat(*os.path.split(path), dtype=pt.img.data.dtype,
                                    byteswap=pt.img_handle.byteswap)

                    # The raw flat too, as the flat is made from it again when a dark is applied (flatbiassub)
                    flat.flat_img = np.swapaxes(flat.flat_img, 0, 1)
                    flat.flat_img_raw = np.swapaxes(flat.flat_img_raw, 0, 1)

                    if pt.img.data.shape != flat.flat_img.shape:
                        result = "Flat size mismatch: " + path
                    else:
                        pt.flat_struct = flat
                        pt.flat_source_path = path
                        pt.img.flat_struct = flat
                        pt.img_zoom.flat_struct = flat
                        pt.img.reloadImage()
                        pt.img_zoom.reloadImage()
                        result = "Flat loaded from: " + path
                except Exception as e:
                    result = "Flat load failed: " + repr(e)

        elif ftype == "Dark":
            if os.path.isdir(path):
                # Search for known dark file names in the directory
                for fname in [pt.config.dark_file, "dark.bmp", "dark.png"]:
                    fpath = os.path.join(path, fname)
                    if os.path.isfile(fpath):
                        path = fpath
                        break
                else:
                    result = "Dark not found in: " + path

            if result is None:  # found a file
                try:
                    dark = loadDark(*os.path.split(path), dtype=pt.img.data.dtype,
                                    byteswap=pt.img_handle.byteswap)
                    dark = dark.astype(pt.img.data.dtype).T
                    if pt.img.data.shape != dark.shape:
                        result = "Dark size mismatch: " + path
                    else:
                        pt.dark = dark
                        pt.dark_source_path = path
                        pt.img.dark = dark
                        pt.img_zoom.dark = dark
                        # Apply the dark to the flat if flatbiassub is set
                        if pt.flatbiassub and pt.flat_struct is not None:
                            pt.flat_struct.applyDark(dark)
                            pt.img.flat_struct = pt.flat_struct
                            pt.img_zoom.flat_struct = pt.flat_struct
                        pt.img.reloadImage()
                        pt.img_zoom.reloadImage()
                        result = "Dark loaded from: " + path
                except Exception as e:
                    result = "Dark load failed: " + repr(e)

        if result:
            print(result)
            is_error = "failed" in result.lower() or "not found" in result.lower()
            qmessagebox(title="Load " + ftype, message=result,
                         message_type="error" if is_error else "info")
            self._refreshAll()

    # --- Save: pick multiple locations ---

    def _showSaveDialog(self, ftype):
        """Show a small dialog with checkboxes for multi-location save."""
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle("Save {} to...".format(ftype))
        dlg.setMinimumWidth(400)
        layout = QtWidgets.QVBoxLayout(dlg)

        # Show what the save will write into the config, so nothing changes behind the user's back
        lm_checkbox = self._addConfigPreview(layout) if ftype == "Config" else None

        checkboxes = []
        for i, (label, path) in enumerate(self._locations):
            cb = QtWidgets.QCheckBox(self._locationMenuLabel(label, path))
            cb.setProperty("path", path)
            if i == 0:
                cb.setChecked(True)
            layout.addWidget(cb)
            checkboxes.append(cb)

        # OK / Cancel
        btn_box = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok | QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        btn_box.accepted.connect(dlg.accept)
        btn_box.rejected.connect(dlg.reject)
        ok_btn = btn_box.button(QtWidgets.QDialogButtonBox.StandardButton.Ok)

        def updateOkButton():
            ok_btn.setEnabled(any(cb.isChecked() for cb in checkboxes))

        for cb in checkboxes:
            cb.stateChanged.connect(updateOkButton)

        updateOkButton()

        # Browse button to add a custom location
        browse_btn = QtWidgets.QPushButton("Add location...")
        def on_browse():
            path = QtWidgets.QFileDialog.getExistingDirectory(
                dlg, "Select Directory", self.plate_tool.dir_path)
            if not path:
                return
            resolved = os.path.realpath(path)
            # If already in the list, just check it
            for cb in checkboxes:
                if cb.property("path") == resolved:
                    cb.setChecked(True)
                    return
            # Add new checkbox
            cb = QtWidgets.QCheckBox("Custom - {}".format(self._shortenPath(resolved)))
            cb.setProperty("path", resolved)
            cb.setChecked(True)
            cb.stateChanged.connect(updateOkButton)
            layout.insertWidget(len(checkboxes), cb)
            checkboxes.append(cb)
            # Persist for future use across dialog open/close within this session
            if resolved not in self.plate_tool._file_manager_custom_locations:
                self.plate_tool._file_manager_custom_locations.append(resolved)
            self._locations.append(("Custom", resolved))
            updateOkButton()

        browse_btn.clicked.connect(on_browse)
        layout.addWidget(browse_btn)

        layout.addWidget(btn_box)

        if dlg.exec() == QtWidgets.QDialog.DialogCode.Accepted:
            paths = [cb.property("path") for cb in checkboxes if cb.isChecked()]
            if paths and self._confirmInstall(ftype, paths):
                save_lm = (lm_checkbox is not None) and lm_checkbox.isChecked()
                self._saveFile(ftype, paths, save_lm=save_lm)

    def _maskFileName(self):
        """ Name of the mask file the capture and the processing read (config mask_file). """

        mask_file = getattr(getattr(self.plate_tool, 'config', None), 'mask_file', None)
        if not mask_file:
            return "mask.bmp"

        return os.path.basename(mask_file)

    def _targetFileName(self, ftype, target_dir):
        """ Name the platepar or the mask is saved under in a folder.

            In a station folder it is the name the capture there reads: the one in that folder's own .config,
            or the RMS default if its .config doesn't set one. Elsewhere it is the name in the loaded config.

        Arguments:
            ftype: [str] "Platepar" or "Mask".
            target_dir: [str] Target folder.

        Return:
            [str] File name.
        """

        if ftype == "Platepar":
            option, default_attr = ("Calibration", "platepar_name"), "platepar_name"
            loaded_name = self.plate_tool.config.platepar_name
        else:
            option, default_attr = ("Capture", "mask"), "mask_file"
            loaded_name = self._maskFileName()

        config_path = os.path.join(target_dir, ".config")
        if not (self._isStationFolder(target_dir) and os.path.isfile(config_path)):
            return loaded_name

        # A station's .config that doesn't name the file leaves the RMS default, not the loaded config's name
        name = os.path.basename(getattr(cr.Config(), default_attr))
        try:

            # Read the option the way the config reader does (cr.parse), comments after ';' removed
            cp = configparser.RawConfigParser(inline_comment_prefixes=(';',), strict=False)
            cp.read(config_path, encoding='utf-8')
            cr.removeInlineComments(cp, ';')

            if cp.has_option(*option):
                config_name = os.path.basename(cp.get(*option).strip())
                if config_name:
                    name = config_name
        except (configparser.Error, OSError, UnicodeDecodeError):
            pass

        return name

    def _isStationFolder(self, path):
        """ Check whether a folder is a station folder, i.e. one the capture reads its files from.

            A station folder holds the station's .config. A night folder also holds a copy of it, so the
            data folder and anything under the RMS data directory don't count.

        Arguments:
            path: [str] Folder path.

        Return:
            [bool] True for a station folder.
        """

        pt = self.plate_tool
        resolved = os.path.realpath(path)

        if not os.path.isfile(os.path.join(resolved, ".config")):
            return False

        # The data folder (a night folder) is not a station folder
        if pt.hasData() and (resolved == os.path.realpath(pt.dir_path)):
            return False

        # Nor is anything in the RMS data directory (captured and archived nights)
        data_dir = getattr(pt.config, 'data_dir', None)
        if data_dir:
            data_dir = os.path.realpath(os.path.expanduser(data_dir))
            if (resolved == data_dir) or resolved.startswith(data_dir + os.sep):
                return False

        return True

    def _confirmInstall(self, ftype, paths, always=False):
        """ Ask before a platepar or a mask is written into a station folder, as the capture uses it from then on.

        Arguments:
            ftype: [str] File type ("Platepar", "Mask", ...).
            paths: [list] Target folders.

        Keyword arguments:
            always: [bool] Ask also if none of the folders is a station folder (an install into a folder the
                user picked as the station folder). False by default.

        Return:
            [bool] True to go ahead with the save.
        """

        if ftype == "Platepar":
            what = "platepar"
        elif ftype == "Mask":
            what = "mask"
        else:
            return True

        station_paths = [path for path in paths if self._isStationFolder(path)]
        if always:
            station_paths = list(paths)
        if not station_paths:
            return True

        # The file name in each folder (a station folder's own .config can name it differently)
        names = [self._targetFileName(ftype, path) for path in paths]
        same_name = (len(set(names)) == 1)

        # List every folder to be written into (one per line, not wrapped) and say which ones the capture uses
        lines = []
        for path, name in zip(paths, names):
            entry = "<b>{:s}</b>".format(html.escape(self._shortenPath(path))) if path in station_paths \
                else html.escape(self._shortenPath(path))
            if not same_name:
                entry += " as <b>{:s}</b>".format(html.escape(name))
            if path in station_paths:
                entry += " (station folder)"
            lines.append("<li style=\"white-space:pre\">{:s}</li>".format(entry))

        if same_name:
            header = "The {:s} will be saved as <b>{:s}</b> into:".format(what, html.escape(names[0]))
        else:
            header = "The {:s} will be saved into:".format(what)

        message = (
            "<p>{header}</p><ul>{files}</ul>"
            "<p>The capture and the processing use the {what} in the station folder: from the next capture "
            "run on, all new data will be processed with this {what}. The {what} there now will be "
            "replaced.</p><p>Save the {what}?</p>").format(header=header, what=what, files="".join(lines))

        return self._askInstall("Install {:s} into the station folder".format(what), message)

    def _stationFolderForInstall(self):
        """ Find the station folder the capture reads the platepar and mask from.

            In order: ~/source/Stations/<stationID>/ (a multi-camera station), the folder of the loaded config,
            ~/source/RMS/ and the RMS root folder, the first that is a station folder of this station.

        Return:
            [str] Folder path, or None if none was found.
        """

        pt = self.plate_tool
        current_id = getattr(pt.config, 'stationID', None)
        home = os.path.expanduser("~")

        # In order: the multi-camera station folder, the folder of the loaded config (the one the processing
        #   reads, e.g. when the config was given with -c), then the single-camera RMS folder and the RMS root
        candidates = []
        if current_id:
            candidates.append(os.path.join(home, "source", "Stations", current_id))
        candidates.append(getattr(pt.config, 'config_file_path', None))
        candidates.append(os.path.join(home, "source", "RMS"))
        candidates.append(getattr(pt.config, 'rms_root_dir', None))

        for path in candidates:
            if not path:
                continue
            if self._isStationFolder(path) and (self._readStationId(os.path.realpath(path)) == current_id):
                return os.path.realpath(path)

        return None

    def installIntoStationFolder(self, ftype):
        """ Save the platepar or the mask into the station folder, after asking (see _confirmInstall).

            If no station folder of this station is found, the user picks the folder.

        Arguments:
            ftype: [str] "Platepar" or "Mask".

        Return:
            [str] The folder the file was saved into, or None if nothing was saved.
        """

        target = self._stationFolderForInstall()

        # No station folder found: let the user pick one, starting from the config folder
        if target is None:
            start_dir = getattr(self.plate_tool.config, 'config_file_path', None) or self.plate_tool.dir_path
            target = QtWidgets.QFileDialog.getExistingDirectory(
                self, "Select the station folder to install the {:s} into".format(ftype.lower()), start_dir)
            if not target:
                return None
            target = os.path.realpath(target)

        # A picked folder without the station's .config is not asked about by _confirmInstall, so always ask
        if not self._confirmInstall(ftype, [target], always=True):
            return None

        self._saveFile(ftype, [target])

        return target

    def _askInstall(self, title, message):
        """ Show the question of _confirmInstall, wide enough for the file paths, with Cancel as the default.

        Arguments:
            title: [str] Window title.
            message: [str] Question (rich text).

        Return:
            [bool] True if Save was pressed.
        """

        box = QtWidgets.QMessageBox(self)
        box.setIcon(QtWidgets.QMessageBox.Icon.Question)
        box.setWindowTitle(title)
        box.setTextFormat(QtCore.Qt.TextFormat.RichText)
        box.setText(message)
        box.setStandardButtons(QtWidgets.QMessageBox.StandardButton.Save
                               | QtWidgets.QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(QtWidgets.QMessageBox.StandardButton.Cancel)

        # A message box is narrow by default, which would cut the paths
        box.setStyleSheet("QLabel#qt_msgbox_label{min-width: 600px;}")

        return box.exec() == QtWidgets.QMessageBox.StandardButton.Save


    def _addConfigPreview(self, layout):
        """ Tabulate the values a config save will write, as current -> new.

        The tuned catalog limiting magnitude gets a checkbox of its own, as it is only written on
        request. Returns that checkbox, or None if the LM was not tuned in this session.
        """
        pt = self.plate_tool

        group = QtWidgets.QGroupBox("Values written to the config")
        grid = QtWidgets.QGridLayout(group)
        grid.setHorizontalSpacing(10)
        grid.setColumnStretch(4, 1)

        for col, title in [(0, "Parameter"), (1, "Current"), (3, "New")]:
            header = QtWidgets.QLabel(title)
            header.setFont(self._boldFont(header))
            if col == 1:
                header.setAlignment(QtCore.Qt.AlignmentFlag.AlignRight
                                    | QtCore.Qt.AlignmentFlag.AlignVCenter)
            grid.addWidget(header, 0, col)

        def addRow(row, name_widget, old_str, new_str, note=""):
            """ Fill one table row, bolding the new value when it differs from the current one. """

            grid.addWidget(name_widget, row, 0)

            old_label = QtWidgets.QLabel(old_str)
            old_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignRight
                                   | QtCore.Qt.AlignmentFlag.AlignVCenter)
            grid.addWidget(old_label, row, 1)

            # Unchanged values are written too, but showing "400 -> 400" is only noise
            if old_str != new_str:
                grid.addWidget(QtWidgets.QLabel("->"), row, 2)

                new_label = QtWidgets.QLabel(new_str)
                new_label.setFont(self._boldFont(new_label))
                grid.addWidget(new_label, row, 3)

            if note:
                note_label = QtWidgets.QLabel(note)
                note_label.setFont(self._italicFont(note_label))
                grid.addWidget(note_label, row, 4)

        # Star extraction parameters, always written
        row = 1
        for key, new_value in [
                ("intensity_threshold", pt.override_intensity_threshold),
                ("segment_radius", pt.override_segment_radius),
                ("max_stars", pt.configMaxStars()),
                ("neighborhood_size", pt.override_neighborhood_size),
                ("max_feature_ratio", pt.override_max_feature_ratio),
                ("roundness_threshold", pt.override_roundness_threshold)]:

            # Say so when the floor, rather than the tuning, set the value
            note = ""
            if key == "max_stars" and pt.override_max_stars < MIN_CONFIG_MAX_STARS:
                note = "raised to the minimum for processing"

            # Compare the strings that end up in the file, not the numbers
            addRow(row, QtWidgets.QLabel(key), str(getattr(pt.config, key, "?")), str(new_value),
                   note=note)
            row += 1

        # The catalog LM is only offered when the tuner found one. Everything else that moves the LM
        #   (the spinboxes, the R/F keys, plate fitting) is a working value that must not be saved,
        #   or the LM that recalibration uses would drift with every save.
        lm_checkbox = None
        if getattr(pt, 'catalog_lm_tuned', False) and hasattr(pt, 'tuned_cat_lim_mag'):

            lm_checkbox = QtWidgets.QCheckBox("catalog_mag_limit")
            lm_checkbox.setChecked(True)
            lm_checkbox.setToolTip("Recalibration matches stars down to this magnitude. "
                                   "Uncheck to keep the value already in the config.")

            addRow(row, lm_checkbox, str(getattr(pt.config, 'catalog_mag_limit', "?")),
                   "{:.1f}".format(pt.tuned_cat_lim_mag), note="tuned")

        layout.addWidget(group)

        return lm_checkbox


    @staticmethod
    def _boldFont(widget):
        """ Return the widget's font, in bold. """
        font = widget.font()
        font.setBold(True)
        return font


    @staticmethod
    def _italicFont(widget):
        """ Return the widget's font, in italics. """
        font = widget.font()
        font.setItalic(True)
        return font


    def _saveFile(self, ftype, target_dirs, save_lm=False):
        """Save a single file type to one or more target directories."""
        pt = self.plate_tool
        results = []

        # Generate the mask image once before saving to one or more target folders
        mask_img = None
        last_mask_dest = None
        if ftype == "Mask":
            try:
                mask_img = pt.generateMaskImage()
            except Exception as e:
                results.append("Mask generation failed: {}".format(repr(e)))
                target_dirs = []

        for target_dir in target_dirs:
            if ftype == "Platepar":
                try:
                    # Always saved under the name in the config, the one the capture and the processing
                    #   read (saving back into a loaded file of another name is what Save platepar does)
                    dest = os.path.join(target_dir, self._targetFileName("Platepar", target_dir))
                    pt.platepar.write(dest, fmt=pt.platepar_fmt, fov=computeFOVSize(pt.platepar))
                    pt.platepar_modified = False
                    results.append("Platepar saved to: " + dest)
                except Exception as e:
                    results.append("Platepar save to {} failed: {}".format(target_dir, repr(e)))

            elif ftype == "Config":
                try:
                    src = pt.config.config_file_name
                    dest = os.path.join(target_dir, os.path.basename(src))

                    # Only write the catalog LM if it was tuned and the user kept it checked
                    catalog_lm = pt.tuned_cat_lim_mag if save_lm else None

                    # Is the target the loaded config file itself
                    is_loaded_config = (os.path.realpath(src) == os.path.realpath(dest))

                    # A config that already exists at the target belongs to that station (its ID,
                    #   coordinates, camera and upload settings). Only patch the star detection keys in it,
                    #   after backing it up. A new target starts as a copy of the loaded config, which needs
                    #   no backup. A failed write raises and is reported below, not as saved
                    if os.path.exists(dest):
                        pt._writeStarDetectionConfig(dest, catalog_mag_limit=catalog_lm)
                    else:
                        shutil.copy2(src, dest)
                        pt._writeStarDetectionConfig(dest, catalog_mag_limit=catalog_lm, backup=False)

                    # Sync the in-memory config only when the loaded config file itself was written, so
                    #   the modified state still shows while the loaded file holds the old values
                    if is_loaded_config:
                        pt.config.intensity_threshold = pt.override_intensity_threshold
                        pt.config.neighborhood_size = pt.override_neighborhood_size
                        pt.config.max_stars = pt.configMaxStars()
                        pt.config.segment_radius = pt.override_segment_radius
                        pt.config.max_feature_ratio = pt.override_max_feature_ratio
                        pt.config.roundness_threshold = pt.override_roundness_threshold
                        if catalog_lm is not None:
                            # Match the one decimal the file holds
                            pt.config.catalog_mag_limit = round(catalog_lm, 1)
                            pt.config.catalog_mag_limit_configured = pt.config.catalog_mag_limit
                        pt._updateConfigSaveButtonState()

                    # Only reached when the write succeeded
                    results.append("Config saved to: " + dest)
                except Exception as e:
                    results.append("Config save to {} failed: {}".format(target_dir, repr(e)))

            elif ftype == "Mask":
                try:
                    dest = os.path.join(target_dir, self._targetFileName("Mask", target_dir))
                    if not cv2.imwrite(dest, mask_img):
                        raise IOError("the image could not be written")
                    last_mask_dest = dest
                    results.append("Mask saved to: " + dest)
                except Exception as e:
                    results.append("Mask save to {} failed: {}".format(target_dir, repr(e)))

            elif ftype == "Flat":
                if pt.flat_source_path and os.path.isfile(pt.flat_source_path):
                    try:
                        dest = os.path.join(target_dir, os.path.basename(pt.flat_source_path))
                        if os.path.realpath(pt.flat_source_path) != os.path.realpath(dest):
                            shutil.copy2(pt.flat_source_path, dest)
                            results.append("Flat copied to: " + dest)
                        else:
                            results.append("Flat: source and destination are the same, skipped.")
                    except Exception as e:
                        results.append("Flat save to {} failed: {}".format(target_dir, repr(e)))
                else:
                    results.append("Flat: no source file to copy.")

            elif ftype == "Dark":
                if pt.dark_source_path and os.path.isfile(pt.dark_source_path):
                    try:
                        dest = os.path.join(target_dir, os.path.basename(pt.dark_source_path))
                        if os.path.realpath(pt.dark_source_path) != os.path.realpath(dest):
                            shutil.copy2(pt.dark_source_path, dest)
                            results.append("Dark copied to: " + dest)
                        else:
                            results.append("Dark: source and destination are the same, skipped.")
                    except Exception as e:
                        results.append("Dark save to {} failed: {}".format(target_dir, repr(e)))
                else:
                    results.append("Dark: no source file to copy.")

        # Once at least one mask file succeeded, update the active detection mask and catalog stars once
        if last_mask_dest is not None:
            pt.mask_source_path = last_mask_dest
            pt.mask = MaskStructure(mask_img)
            if hasattr(pt, 'updateStars'):
                pt.updateStars(only_update_catalog=True)
            if hasattr(pt, 'tab') and hasattr(pt.tab, 'mask'):
                pt.tab.mask.setUnsaved(False)

        if results:
            msg = "\n".join(results)
            print(msg)
            has_error = any("failed" in r.lower() for r in results)
            if has_error:
                qmessagebox(title="Save " + ftype, message=msg, message_type="error")
            self._refreshAll()
            pt.updateFileManagerButton()


class QFOVinputDialog(QtWidgets.QDialog):

    lenses = "none"
    lenses_vbox = None

    def __init__(self, *args, **kwargs):
        super(QFOVinputDialog, self).__init__(*args, **kwargs)

        self.setWindowTitle("Pointing information")

        btn = QtWidgets.QDialogButtonBox.StandardButton.Ok | QtWidgets.QDialogButtonBox.StandardButton.Cancel

        buttonBox = QtWidgets.QDialogButtonBox(btn)
        buttonBox.accepted.connect(self.accept)
        buttonBox.rejected.connect(self.reject)

        self.azim_edit = QtWidgets.QLineEdit(self)
        self.alt_edit = QtWidgets.QLineEdit(self)
        self.rot_edit = QtWidgets.QLineEdit(self)


        azim_validator = QtGui.QDoubleValidator(-180, 360, 9)
        azim_validator.setNotation(QtGui.QDoubleValidator.Notation.StandardNotation)
        self.azim_edit.setValidator(azim_validator)

        alt_validator = QtGui.QDoubleValidator(0, 90, 9)
        alt_validator.setNotation(QtGui.QDoubleValidator.Notation.StandardNotation)
        self.alt_edit.setValidator(alt_validator)

        rot_validator = QtGui.QDoubleValidator(-180, 360, 9)
        rot_validator.setNotation(QtGui.QDoubleValidator.Notation.StandardNotation)
        self.rot_edit.setValidator(rot_validator)

        layout = QtWidgets.QVBoxLayout(self)

        layout.addWidget(QtWidgets.QLabel("Please enter FOV centre (degrees),\nAzimuth +E of due N\nRotation from vertical"))

        formlayout = QtWidgets.QFormLayout()
        formlayout.setLabelAlignment(QtCore.Qt.AlignmentFlag.AlignLeft)

        formlayout.addRow("Azimuth", self.azim_edit)
        formlayout.addRow("Altitude", self.alt_edit)
        formlayout.addRow("Rotation", self.rot_edit)
        layout.addLayout(formlayout)

        # Reference lenses options
        groupbox = QtWidgets.QGroupBox("Template lenses:")
        groupbox.setCheckable(False)
        layout.addWidget(groupbox)

        self.lenses_vbox = QtWidgets.QVBoxLayout()
        groupbox.setLayout(self.lenses_vbox)

        fov = QtWidgets.QRadioButton("No distortion (default)")
        fov.lenses = "none"
        fov.setChecked(True)
        fov.toggled.connect(self.lensesSelected)
        self.lenses_vbox.addWidget(fov)

        layout.addWidget(buttonBox)
        self.setLayout(layout)

    def loadLensTemplates(self, config, data_dir, width, height):
        """ Load the lens templates and add them to the dialog box. The provided resolution will be used to
            enable only the templates with the same resolution.

        Arguments:
            width: [int] Image width.
            height: [int] Image height.
        """

        print()
        print('Loading platepar templates from:')
        print(" ", config.platepar_template_dir)
        print(" ", data_dir)

        # Find all template_*.cal files in both the data and config directories
        platepar_template_files = []
        for root_dir in [config.platepar_template_dir, data_dir]:
            for template_file in glob.glob(os.path.join(root_dir, 'template_*.cal')):
                platepar_template_files.append(template_file)


        # Load the lens templates
        templates = []
        for template_path in platepar_template_files:

            with open(template_path) as f:
                data = json.load(f)

            if ('template_metadata' not in data) or \
                     ('description' not in data['template_metadata']):
                
                print('WARNING: Missing or invalid "template_metadata" section in file ' + template_file)

                continue

            templates.append({
                       'description' : data['template_metadata']['description'],
                       'X_res' : data['X_res'],
                       'Y_res' : data['Y_res'],
                       'file_name' : template_path
                      })
        templates.sort(key=lambda x: x['description'])

        # add lenses options to the dialog box
        for template in templates:
            fov = self.createTemplateLensOption(template['file_name'], template['description'])

            # enable option if resolution is compatible
            if template['X_res'] == width and template['Y_res'] == height:
                fov.setEnabled(True)

    def createTemplateLensOption(self, lenses_id, lenses_description):

        fov = QtWidgets.QRadioButton(lenses_description)
        fov.lenses = lenses_id
        fov.setEnabled(False)
        fov.toggled.connect(self.lensesSelected)
        self.lenses_vbox.addWidget(fov)
        return fov

    def lensesSelected(self):
        radioButton = self.sender()
        if radioButton.isChecked():
            self.lenses = radioButton.lenses


    def getInputs(self):

        try:
            azim = float(self.azim_edit.text())%360

        except ValueError:
            print("Azimuth could not be read as a number! Assuming 90 deg.")
            azim = 90


        try:
            alt = float(self.alt_edit.text())
        
        except ValueError:
            print("Altitude could not be read as a number! Assuming 45 deg.")
            alt = 45

        # Read the rotation
        rot_text = self.rot_edit.text()
        if rot_text:
            rot = float(rot_text)%360
        else:
            # If the rotation is not given, set it to 0
            rot = 0

        lenses = self.lenses

        return azim, alt, rot, lenses


class GeoPoints(object):
    def __init__(self, geo_points_input):

        self.geo_points_input = geo_points_input

        # Geo coordinates (degrees, meters above sea level, as the elevation of the station)
        self.names = []
        self.lat_data = []
        self.lon_data = []
        self.ele_data = []

        # True equatorial coordinates of the points as seen from the station (degrees, J2000)
        self.ra_data = []
        self.dec_data = []

        # The same points expressed as plate fit references. A ground point is close enough that its light
        #   is not measurably refracted, so the refraction that the plate applies has to be taken out of
        #   its coordinates first (see targetRaDecToPlateRaDec). Without this the fit would place the
        #   points where a star in the same direction would be seen, which is up to a full refraction away.
        self.ra_plate_data = []
        self.dec_plate_data = []

        # Load the points from a file
        self.load()


    def load(self):
        """ Load the geo catalog file. """
        
        if os.path.isfile(self.geo_points_input):
            with open(self.geo_points_input) as f:
                for line in f:

                    # Skip comments
                    if line.startswith("#"):
                        continue

                    line = line.replace('\n', '').replace('\r', '')
                    line = line.split(',')

                    name, lat, lon, ele = line

                    self.names.append(name)
                    self.lat_data.append(float(lat))
                    self.lon_data.append(float(lon))
                    self.ele_data.append(float(ele))




    def update(self, platepar, jd):
        """ Project points to the observer's point of view.

        Arguments:
            platepar: [Platepar object] Astrometry parameters. Only the station location and the refraction
                settings are used.
            jd: [float] Julian date.
        """

        # Reset RA/Dec array
        self.ra_data = []
        self.dec_data = []

        # Compute ECI coordinates of the observer's location. The heights of the points and of the station are
        #   both above sea level, so the height of the geoid cancels out
        ref_eci = geo2Cartesian(platepar.lat, platepar.lon, platepar.elev, jd)

        for name, lat, lon, elev in zip(self.names, self.lat_data, self.lon_data, self.ele_data):

            # Compute ECI coordinates of the current point
            eci = geo2Cartesian(lat, lon, elev, jd)

            # Compute the vector pointing from the reference position to the current position
            eci_point = np.array(eci) - np.array(ref_eci)

            # Compute ra/dec in radians
            ra, dec = vector2RaDec(eci_point)

            # # Compute alt/az
            # azim, alt = raDec2AltAz(np.radians(ra), np.radians(dec), jd, np.radians(platepar.lat), \
            #     np.radians(platepar.lon))

            # print("{:>25s}, {:8.3f}, {:7.3f}".format(name, np.degrees(azim), np.degrees(alt)))


            # Precess RA/Dec to J2000
            # The vector was built with the apparent sidereal time, so it is true of date; nutation and
            #   precession both have to come out on the way to J2000
            ra, dec = j2000FromTrueOfDate(jd, np.radians(ra), np.radians(dec))

            self.ra_data.append(np.degrees(ra))
            self.dec_data.append(np.degrees(dec))


        self.ra_data = np.array(self.ra_data)
        self.dec_data = np.array(self.dec_data)

        # Take out the refraction that the plate applies, as the light of a ground point is not refracted
        self.ra_plate_data, self.dec_plate_data = targetRaDecToPlateRaDec(self.ra_data, self.dec_data, jd, \
            platepar, refraction_fraction=0.0)


def decomposeMaskImage(mask_img):
    """ Split a binary mask image into editable polygons and a paint layer with the pixels the polygons don't
        reproduce (e.g. prior brush strokes, or boundary pixels lost to the approxPolyDP simplification), so
        drawing both gives the mask image back exactly.

    Arguments:
        mask_img: [ndarray] Binary mask image (0 = masked, 255 = unmasked).

    Return:
        (polygons, paint_layer): [tuple] List of polygons as lists of (x, y) points, and the paint layer
            (1 = masked, 2 = unmasked, 0 = as the polygons), None if the polygons reproduce the image.
    """

    polygons = []

    # Find contours of masked (black, value=0) regions and convert to polygons.
    # approxPolyDP reduces vertex count while keeping contour fidelity within epsilon.
    inverted = cv2.bitwise_not(mask_img)
    contours, _ = cv2.findContours(inverted, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for contour in contours:
        epsilon = 0.002*cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, epsilon, True)
        points = [(float(pt[0][0]), float(pt[0][1])) for pt in approx]
        if len(points) >= 3:
            polygons.append(points)

    # Detect raster residuals: pixels that differ between the original mask
    # and what the simplified polygons would reproduce.  These arise from
    # prior brush strokes or from boundary pixels rounded away by approxPolyDP.
    # They are stored in the paint layer so they are preserved on next save.
    polygon_mask = np.full_like(mask_img, 255)
    for polygon in polygons:
        pts = np.array(polygon, dtype=np.int32)
        cv2.fillPoly(polygon_mask, [pts], 0)

    img_height, img_width = mask_img.shape[:2]
    paint_layer = np.zeros((img_height, img_width), dtype=np.uint8)

    # Pixels masked in file but not covered by any polygon → paint (value=1)
    paint_layer[(mask_img == 0) & (polygon_mask == 255)] = 1

    # Pixels unmasked in file but inside a polygon → erase (value=2)
    paint_layer[(mask_img == 255) & (polygon_mask == 0)] = 2

    # No paint layer is needed if the polygons reproduce the image
    if not np.any(paint_layer != 0):
        paint_layer = None

    return polygons, paint_layer


class WMPLSolution(GeoPoints):
    """ Trajectory points of a WMPL solution, read from its report file. Every point is the position on the
        trajectory of one observation and is named after the station which made it, so the points can be
        projected on the image in the same way as the geo points.
    """

    def load(self):
        """ Load the trajectory points from the WMPL report. """

        for station_id, lat, lon, height in readWMPLReportPoints(self.geo_points_input):
            self.names.append(station_id)
            self.lat_data.append(lat)
            self.lon_data.append(lon)
            self.ele_data.append(height)


# CatalogStar, GeoPoint, and PairedStars are now imported from RMS.Astrometry.StarClasses


def centroidApertureIntensity(img, x, y, radius, gamma, bit_depth):
    """ The intensity PlateTool.centroid measures for a manual pick at a given position: the sum of the gamma
        corrected pixels within the aperture radius minus the median of the annulus out to twice that radius,
        both centred on the cut-out around the position.

        It repeats the steps of centroid, so that the same measurement can be made at empty places of the image
        for the noise of the picks (SkyNoise.emptySkyNoise).

    Arguments:
        img: [ndarray] Image (rows, columns), as centroid measures on (the average pixel of the FF file with the
            dark and the flat, or the current image).
        x: [float] X (column) coordinate of the pick.
        y: [float] Y (row) coordinate of the pick.
        radius: [float] Aperture radius (px), PlateTool.star_aperture_radius.
        gamma: [float] Gamma of the camera (config.gamma).
        bit_depth: [int] Bit depth (config.bit_depth), for the white point of the gamma correction.

    Return:
        [float] The background subtracted intensity, NaN if the cut-out has no annulus pixels.
    """

    # The annulus reaches out to twice the aperture radius
    nrows, ncols = img.shape
    outer_radius = 2*radius

    # The cut-out around the position, as in centroid (the upper ends are exclusive and capped one pixel inside
    #   the image)
    x_min = max(int(round(x - outer_radius)), 0)
    x_max = min(int(round(x + outer_radius)), ncols - 1)
    y_min = max(int(round(y - outer_radius)), 0)
    y_max = min(int(round(y + outer_radius)), nrows - 1)
    crop = gammaCorrectionImage(img[y_min:y_max, x_min:x_max], gamma, bp=0, wp=(2**bit_depth - 1),
        out_type=np.float32)

    # The aperture and the annulus, centred on the middle of the cut-out
    y_ind, x_ind = np.indices(crop.shape)
    dist = np.hypot(y_ind - crop.shape[0]/2, x_ind - crop.shape[1]/2)
    annulus = (dist <= outer_radius) & (dist > radius)
    if not np.any(annulus):
        return np.nan

    # The sum of the aperture pixels minus the median of the annulus
    bg_median = np.median(crop[annulus])

    return float(np.sum(crop[dist <= radius] - bg_median))



# The systematic magnitude error of a star in the photometric fit (catalog magnitudes, colour terms, the band of
#   the camera), added to the error of its measured magnitude in the fit weights
PHOTOMETRY_SYSTEMATIC_MAG = 0.1


def photometryWeights(intens_arr, snr_arr, flux_floor, systematic=None):
    """ The weights of stars in the photometric fit, from the errors of their magnitudes.

        The error of a magnitude is the one of the S/N of its flux (SkyNoise.snrTotal: the S/N against the sky
        and the flux floor), with the systematic error added (PHOTOMETRY_SYSTEMATIC_MAG). photometryFit
        minimizes the sum of the weighted absolute residuals, for which the weight of a star is the inverse of
        its error (the inverse variance of a least-squares fit). A star without a S/N gets the median weight.

    Arguments:
        intens_arr: [array like] Intensities of the stars.
        snr_arr: [array like] S/N of the stars against the sky (NaN where unknown).
        flux_floor: [float] The flux floor of the night.

    Keyword arguments:
        systematic: [float] The systematic magnitude error. PHOTOMETRY_SYSTEMATIC_MAG if None (default).

    Return:
        [ndarray] The weights.
    """

    if systematic is None:
        systematic = PHOTOMETRY_SYSTEMATIC_MAG

    # The magnitude error of every star from the S/N of its flux, and the systematic error
    intens_arr = np.array(intens_arr, dtype=np.float64)
    snr_arr = np.array(snr_arr, dtype=np.float64)
    with np.errstate(divide='ignore', invalid='ignore'):
        mag_err = magnitudeError(snrTotal(intens_arr, intens_arr/snr_arr, flux_floor=flux_floor))
    weights = 1.0/np.sqrt(mag_err**2 + systematic**2)

    # The stars without a S/N get the median weight (all of them the same weight)
    valid = np.isfinite(weights)
    weights[~valid] = np.median(weights[valid]) if np.any(valid) else 1.0

    return weights


class PlateTool(QtWidgets.QMainWindow):
    def __init__(self, input_path=None, config=None, beginning_time=None, fps=None, gamma=None,
        use_fr_files=False, geo_points_input=None, startUI=True, mask=None, nobg=False, peribg=False,
        flipud=False, flatbiassub=False, exposure_ratio=1.0, show_sattracks=False, tle_file=None,
        frame_times=None):
        """ SkyFit interactive window.

        Arguments:
            input_path: [str] Absolute path to the directory containing FF or image files, or a path to a
                video file. None to start empty. The directory can be an extracted archive (see openArchive).
            config: [Config struct] None to use default config.

        Keyword arguments:
            beginning_time: [datetime] Datetime of the video beginning. Optional, only can be given for
                video input formats.
            fps: [float] Frames per second, used only when images in a folder are used.
            frame_times: [str] Path to a file with the time of every frame of a video or an image folder (a JSON
                file, an FT file, a folder of FT files or an FT archive, see RMS.Formats.FrameTimes). None by
                default (the frametimes file next to a timelapse is still used).
            gamma: [float] Camera gamma. None by default, then it will be used from the platepar file or
                config.
            use_fr_files: [bool] Include FR files together with FF files. False by default.
            geo_points_input: [str] Path to a file with a list of geo coordinates which will be projected on
                the image as seen from the perspective of the observer.
            startUI: [bool] Start the GUI. True by default.
            mask: [str] Path to a mask file.
            nobg: [bool] Do not subtract the background for photometry. False by default.
            peribg: [bool] Perform background subtraction using the average of the pixels adjacent to the
                coloured mask instead of the avepixel. False by default.
            flipud: [bool] Flip the image upside down. False by default.
            flatbiassub: [bool] Subtract flat and bias frames. False by default.
            exposure_ratio: [float] Exposure ratio between stars and meteors. Used for magnitude scaling of
                meteors observed on long exposure images with shutters. The correct exp. ratio is already
                automatically applied for DFN images. 1.0 by default.
            show_sattracks: [bool] Show satellite tracks. False by default.
            tle_file: [str] Path to a TLE file for satellite tracks.
        """

        super(PlateTool, self).__init__()

        # Mode of operation - skyfit for fitting astrometric plates, manualreduction for manual picking
        #   of position on frames and photometry
        self.mode = 'skyfit'
        self.mode_list = ['skyfit', 'manualreduction']
        self.max_pixels_between_matched_stars = np.inf
        self.autopan_mode = False

        # Handle empty construction (no input path or config)
        if config is None:
            config = cr.Config()

        self.input_path = input_path
        if input_path is not None:
            if os.path.isfile(self.input_path):
                self.dir_path = os.path.dirname(self.input_path)
            else:
                self.dir_path = self.input_path
        else:
            # Default directory for empty start
            rms_data_dir = os.path.expanduser("~/RMS_data")
            self.dir_path = rms_data_dir if os.path.isdir(rms_data_dir) else os.path.expanduser("~")

        self.config = config

        # Copy the saved files out of the temporary folder if an archive was opened
        if findOpenArchive(self.dir_path) is not None:
            self.watchArchive()

        # Store original catalog file and band ratios for "Config Default" option.
        # When the user switches catalogs via the dropdown, onCatalogChanged()
        # restores these so the magnitude filter uses the same bands as on startup
        # (rather than falling back to V-band only).
        self._original_catalog_file = self.config.star_catalog_file
        self._original_band_ratios = self.config.star_catalog_band_ratios

        # Force the CV2 backend when SkyFit is being used
        self.config.media_backend = 'cv2'

        # Store forced time of first frame
        self.beginning_time = beginning_time

        # Store the path to the file with the times of the frames (kept in the state file)
        self.frame_times_path = os.path.abspath(frame_times) if frame_times is not None else None

        # Store the background subtraction flag
        self.no_background_subtraction = nobg

        # Store the peripheric background subtraction flag
        self.peripheral_background_subtraction = peribg

        # Store the flip upside down flag
        self.flipud = flipud

        # Store the flat and bias subtraction flag
        self.flatbiassub = flatbiassub

        # Store the exposure ratio
        self.exposure_ratio = exposure_ratio

        # Extract the directory path if a file was given
        if os.path.isfile(self.dir_path):
            self.dir_path, _ = os.path.split(self.dir_path)

        # If camera gamma was given, change the value in config
        if gamma is not None:
            config.gamma = gamma

        # The frame rate of the camera, before a given FPS replaces it (the rolling shutter delay of a pick on a
        #   frame of a timelapse is within one frame period of the camera, see pickTime)
        self.camera_fps = config.fps

        # If the FPS was given, change the FPS in the config file
        self.fps = fps
        if self.fps is not None:
            config.fps = fps

        self.use_fr_files = use_fr_files

        
        # Load the file with geo points, if given
        self.geo_points_input = geo_points_input
        
        self.geo_points_obj = None

        if self.geo_points_input is not None:
            
            if os.path.isfile(self.geo_points_input):
                self.geo_points_obj = GeoPoints(self.geo_points_input)
                print("Geo points loaded from:", self.geo_points_input)

            else:
                print("The file with geo points does not exist:", self.geo_points_input)


        # Measure points on the ground, not on the sky
        self.meas_ground_points = False

        # Do the astrometric pick and the photometry in a single click
        self.single_click_photometry = False

        # Star picking mode variables
        self.star_aperture_radius = 5
        self.x_centroid = self.y_centroid = self.star_fwhm = self.snr_centroid = None
        self.saturated_centroid = False
        self.closest_type = None
        self.closest_cat_star_indx = None
        self.closest_planet_indx = None

        # List of paired image and catalog stars
        self.pick_list = {}
        self.paired_stars = PairedStars()
        self.residuals = None

        # Picks of the additional fragments, as {fragment number: picks}, with the picks of every fragment like
        #   those of the main one (fragment 0) in self.pick_list
        self.fragment_picks = {}

        # Autopan coordinates
        self.old_autopan_x, self.old_autopan_y = None, None
        self.current_autopan_x, self.current_autopan_y = None, None

        # List of unsuitable stars
        self.unsuitable_stars = PairedStars()

        # Positions of the mouse cursor
        self.mouse_x = 0
        self.mouse_y = 0

        # Key increment
        self.key_increment = 1.0
        
        # Init a blank platepar
        self.platepar = Platepar()

        # Platepar format (json or txt)
        self.platepar_fmt = None

        # Store the mask
        self.mask = mask

        # Mask given at startup (--mask, or found in the RMS root or the working directory). The mask editor
        #   edits it when the data directory has no mask.bmp of its own, instead of replacing it with an empty
        #   mask. It is only used by the first initialization of the editor, a station change clears the mask
        self.startup_mask = mask

        # Last directory used for loading masks (for file dialog)
        self.last_mask_dir = None

        # Flat field
        self.flat_struct = None

        # Source path tracking for calibration files dialog
        self.platepar_modified = False
        self.mask_source_path = None
        self.flat_source_path = None
        self.dark_source_path = None

        # Sticky custom locations for the File Manager save dialog (survives dialog close/reopen)
        self._file_manager_custom_locations = []

        # Dark frame
        self.dark = None

        # Image coordinates of catalog stars
        self.catalog_x = self.catalog_y = None
        self.catalog_x_filtered = self.catalog_y_filtered = None
        self.mag_band_string = ''

        # Flag indicating that the first platepar fit has to be done
        self.first_platepar_fit = True

        # Flag indicating that only the pointing will be fit, not the distortion
        self.fit_only_pointing = False

        # Flag indicating that the Occam-Bayes lens will be fit instead of the distortion type of the platepar
        self.occam_lens = False

        # Flag indicating that the scale will not be fit
        self.fixed_scale = False

        # Flag indicating that the astrometry will be automatically re-fit when the station is moved (only 
        #   when geopoints are available)
        self.station_moved_auto_refit = False

        # Photometry parameters
        self.photom_fit_stddev = None
        self.photom_fit_resids = None

        # Figure references for toggling Astrometry/Photometry windows
        self.fig_astrometry = None
        self.fig_photometry = None

        # Compute the saturation threshold
        self.saturation_threshold = int(round(0.98*(2**self.config.bit_depth - 1)))

        # ASTRA class variables
        if ASTRA_IMPORTED:

            # List of large pick changes (import, ASTRA, kalman) to support reversion
            self.previous_picks = []

            # Initialize the ASTRA dialog reference
            self.astra_dialog = None
            self.astra_config_params = None

        # Satellite tracks config
        self.show_sattracks = show_sattracks
        self.auto_compute_sattracks = show_sattracks  # Enable auto-compute if satellite tracks requested
        self.tle_file = tle_file
        self.satellite_tracks = []

        self.sat_track_curves = []
        self.sat_track_labels = []
        self.sat_track_arrows = []
        self.sat_markers = []

        if self.show_sattracks:
             if SKYFIELD_AVAILABLE:
                print("Satellite tracks enabled.")
             else:
                print("WARNING: --sattracks requested but skyfield not installed.")
                self.show_sattracks = False


    
        ###################################################################################################

        # Display options
        self.show_spectral_type = False
        self.show_star_names = False
        self.apparent_mag_corr_enabled = False
        self.label_mag_limit = 5.0
        self.show_constellations = False
        self.selected_stars_visible = True

        # User multiplier for the automatically computed geo point marker size
        self.geo_marker_scale = 1.0

        # Star detection override parameters
        self.star_detection_override_enabled = False  # Use override parameters instead of CALSTARS
        self.star_detection_override_data = {}  # Store re-detected stars per FF file
        # The settings of the star fit each re-detection was made with (segment_radius, roundness_threshold,
        #   max_feature_ratio, gamma), per FF file
        self.star_detection_override_settings = {}
        # The version of the S/N of the re-detected stars of each FF file (CALSTARS.SNR_VERSION: the S/N against
        #   the sky as in the loaded CALSTARS file, 1: the CCD equation; states saved before it was kept have 1),
        #   and the noise factors of the night measured for other settings of the star fit than the CALSTARS
        self.star_detection_override_snr_version = {}
        self._redetection_noise_cache = {}
        # The corrections of the detected stars by the user, per FF file: the positions (x, y) of the marked stars
        #   and of the removed detections, and the measurements of the marked stars (CALSTARS columns) by the
        #   settings of the star fit they were made with
        self.star_detection_marked = {}
        self.star_detection_removed = {}
        self.star_detection_marked_data = {}
        self.star_marking_mode = False  # Clicks mark and remove stars (Star Detection tab)
        self.override_intensity_threshold = 18
        self.override_neighborhood_size = 10
        self.override_max_stars = 200
        self.override_gamma = 1.0
        self.override_segment_radius = 4
        self.override_max_feature_ratio = 0.8
        self.override_roundness_threshold = 0.5
        # The settings of the star fit the CALSTARS stars were extracted with (segment_radius,
        #   roundness_threshold, max_feature_ratio, gamma): those of the config when the CALSTARS were loaded,
        #   kept apart from the config, which the Star Detection tab and the File Manager change
        self.calstars_star_fit_settings = None

        # Which S/N the loaded CALSTARS file has (CALSTARS.readCALSTARSSNRInfo), None if none was read
        self.calstars_snr_info = None

        # Mask drawing state
        self.mask_draw_mode = False
        self.mask_current_polygon = []  # Points being drawn
        self.mask_polygons = []  # List of completed polygons
        self.mask_dragging_vertex = None  # (polygon_idx, vertex_idx) or ('current', vertex_idx)

        # Brush mask state
        self.mask_brush_mode = False
        self.mask_brush_radius = 20
        self.mask_brush_painting = False
        self.mask_brush_erasing = False
        self.mask_brush_last_pos = None
        self.mask_paint_layer = None
        self.mask_brush_stroke_history = []
        self.mask_brush_redo_history = []
        self.mask_brush_max_undo = 50

        # Flat image for mask editing background
        self.flat_image_data = None  # Loaded flat.bmp data
        self.mask_use_flat_background = False  # Whether to show flat as background

        # Flag for auto-opening the calibration dialog
        self._show_calibration_dialog_on_start = False

        if input_path is not None:
            # --- Data-loading path (input provided) ---

            # Detect data input type and init the image handle
            self.detectInputType(load=True, beginning_time=beginning_time,
                                 use_fr_files=self.use_fr_files)

            # Update the FPS if it's forced
            self.setFPS()

            # LOADING STARS

            # Load catalog stars
            self.catalog_stars = self.loadCatalogStars(self.config.catalog_mag_limit)
            self.cat_lim_mag = self.config.catalog_mag_limit

            # Check if the catalog exists
            if not self.catalog_stars.any():

                qmessagebox(title='Star catalog error', \
                    message='Star catalog from path ' \
                        + os.path.join(self.config.star_catalog_path, self.config.star_catalog_file) \
                        + 'could not be loaded!',
                    message_type="error")

                sys.exit()

            else:
                print('Star catalog loaded: ', self.config.star_catalog_file)


            self.calstars = {}
            self.loadCalstars()

            ###################################################################
            # PLATEPAR

            # Search for platepar files and prompt user if needed
            pp_path = self._findPlatepar()

            if pp_path is None:
                # User cancelled — abort loading
                sys.exit()

            if pp_path:
                self.loadPlatepar(platepar_file=pp_path)
            else:
                # User chose to create a blank platepar
                self.platepar = Platepar()
                self.makeNewPlatepar()
                self.platepar_file = os.path.join(self.dir_path, self.config.platepar_name)
                self.first_platepar_fit = True
                # Don't auto-open File Manager — user explicitly chose to create a blank platepar

            # Set the given gamma value to platepar
            if gamma is not None:
                self.platepar.gamma = gamma

            # Load distortion type index
            self.dist_type_index = self.platepar.distortion_type_list.index(self.platepar.distortion_type)

            ###################################################################

            print()

        else:
            # --- Empty construction (no input path) ---
            self.img_handle = None
            self.catalog_stars = np.empty((0, 4))
            self.cat_lim_mag = self.config.catalog_mag_limit
            self.calstars = {}

            # Create a blank platepar with proper defaults from config
            self.platepar = Platepar()
            self.makeNewPlatepar()
            self.platepar_file = os.path.join(self.dir_path, self.config.platepar_name)
            self.first_platepar_fit = True

            self.dist_type_index = self.platepar.distortion_type_list.index(
                self.platepar.distortion_type)
            self._show_file_manager_on_start = True

        ###################################################################################################

        # INIT WINDOW
        if startUI:
            self.setupUI()


        ###################################################################################################

        # Automatically load the flat and bias in UWO data mode
        if self.usingUWOData():
            flat_file, self.flat_struct = self.loadFlat()
            if flat_file:
                self.flat_source_path = flat_file
            dark_file, self.dark = self.loadDark()
            if dark_file:
                self.dark_source_path = dark_file


            # Set focus back on the SkyFit window
            self.activateWindow()

            # Apply the dark to the flat if the flatbiassub flag is set
            if self.flatbiassub and (self.flat_struct is not None):

                self.flat_struct.applyDark(self.dark)

                self.img.flat_struct = self.flat_struct
                self.img_zoom.flat_struct = self.flat_struct


            self.img.dark = self.dark
            self.img_zoom.dark = self.dark

            self.img_zoom.flat_struct = self.flat_struct
            self.img.flat_struct = self.flat_struct
            self.img_zoom.reloadImage()
            self.img.reloadImage()

        # If the satellite tracks should be shown, load the TLE data and show the tracks
        if show_sattracks:
            self.loadSatelliteTracks()
            # Update the checkbox to reflect auto-compute state
            self.tab.settings.updateAutoComputeSatTracks()


    def hasData(self):
        """ Return True if image data is loaded. """
        return self.img_handle is not None

    def closeEvent(self, event):
        """ Handle window close event to properly exit application. """

        # Tell the user if the files saved from an archive could not be copied
        errors = closeArchives()
        if errors:
            qmessagebox(title="Files not copied", message="\n".join(errors), message_type="error")

        event.accept()
        QtWidgets.QApplication.quit()


    def openArchive(self, archive_path):
        """ Extract a night archive, and copy everything saved from it next to the archive from now on.

        Arguments:
            archive_path: [str] Path to the archive.

        Return:
            [str] The folder with the extracted files, None if the archive could not be opened (the user is told).
        """

        self.watchArchive()

        # Extracting a large archive takes a while
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
        try:
            dir_path = openNightArchive(archive_path).dir_path
        except NightArchiveError as e:
            dir_path, message = None, str(e)
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()

        if dir_path is None:
            print(message)
            qmessagebox(title="Archive not opened", message=message, message_type="error")

        return dir_path


    def watchArchive(self):
        """ Start copying the files saved into the folder of an opened archive, every 2 seconds.

        Started before the data is loaded: Python only handles a signal to end the program (see
        NightArchive.openNightArchive) when some Python code runs, which this ensures also while a dialog is open.
        """

        if getattr(self, 'archive_timer', None) is None:
            self.archive_timer = QtCore.QTimer(self)
            self.archive_timer.timeout.connect(self.keepArchiveFiles)
            self.archive_timer.start(2000)


    def keepArchiveFiles(self):
        """ Copy the files which were just saved into the folder of an opened archive, and tell where they are. """

        archive = findOpenArchive(self.dir_path)
        if archive is None:
            return

        copied, errors = archive.keepSavedFiles()

        # The files which could not be copied are tried again, so only the status bar tells about them for now
        if errors:
            message = "Not copied next to the archive: {:s}".format("; ".join(errors))

        elif copied:
            message = "Saved to {:s}: {:s}".format(archive.results_dir, ", ".join(copied))
            print(message)

        else:
            return

        # There is no status bar yet while the data is being loaded
        if hasattr(self, 'status_bar'):
            self.status_bar.showMessage(message)


    def setFPS(self):
        """ Update the FPS if it's forced. """

        # Force FPS for videos if needed
        if (self.fps is not None) and (self.img_handle is not None):

            # The frames are timed from the times of the frames, the given FPS would not change their times
            if self.perFrameTimes():
                print("The frames are timed from {:s}, the given FPS is not used"\
                    .format(self.img_handle.frame_times_source))

            elif self.img_handle.input_type == "video":
                self.img_handle.fps = self.fps
                print("Forcing video FPS to:", self.fps)


    def setupUI(self, loaded_file=False):
        """ Setup pyqt UI with widgets. No variables worth saving should be defined here.

        Keyword arguments:
            loaded_file: [bool] Loaded a state from a file. False by default.
        """

        self.central = QtWidgets.QWidget()
        self.setCentralWidget(self.central)

        layout = QtWidgets.QGridLayout()
        self.central.setLayout(layout)

        ###################################################################################################
        # TOP MENU

        menu = self.menuBar()

        self.new_platepar_action = QAction("New platepar")
        self.new_platepar_action.setShortcut("Ctrl+N")  # key bindings here do not get passed to keypress
        self.new_platepar_action.triggered.connect(self.makeNewPlatepar)

        self.save_reduction_action = QAction('Save state and reduction')
        self.save_reduction_action.setShortcut('Ctrl+S')
        self.save_reduction_action.triggered.connect(lambda: [self.saveState(),
                                                              self.saveFTPdetectinfo(ECSV_saved=self.saveECSV())])

        self.save_current_frame_action = QAction('Save current frame')
        self.save_current_frame_action.setShortcut('Ctrl+W')
        self.save_current_frame_action.triggered.connect(self.saveCurrentFrame)

        self.calibration_files_action = QAction("File Manager...")
        self.calibration_files_action.triggered.connect(self.showCalibrationFilesDialog)

        self.install_platepar_action = QAction("Install platepar into station folder...")
        self.install_platepar_action.setShortcut('Ctrl+Shift+S')
        self.install_platepar_action.triggered.connect(self.installPlateparIntoStation)

        self.save_state_platepar_action = QAction("Save state and platepar")
        self.save_state_platepar_action.triggered.connect(lambda: [self.saveState(), self.savePlatepar()])
        self.save_state_platepar_action.setShortcut('Ctrl+S')

        self.load_state_action = QAction("Load state")
        self.load_state_action.triggered.connect(self.findLoadState)

        self.save_pairs_action = QAction("Save matched pairs")
        self.save_pairs_action.triggered.connect(self.savePairs)

        self.load_pairs_action = QAction("Load matched pairs")
        self.load_pairs_action.triggered.connect(self.loadPairs)

        self.toggle_info_action = QAction("Toggle Info")
        self.toggle_info_action.triggered.connect(self.toggleInfo)
        self.toggle_info_action.setShortcut('F1')

        self.toggle_zoom_window = QAction("Toggle zoom window")
        self.toggle_zoom_window.triggered.connect(self.toggleZoomWindow)
        self.toggle_zoom_window.setShortcut('shift+Z')

        # Open the in-app Help tab
        self.open_help_action = QAction("SkyFit2 Guide")
        self.open_help_action.triggered.connect(self.openHelp)
        self.open_help_action.setShortcut('Shift+F1')

        # Jump straight to the keyboard reference. F1 is where users look for the shortcut list,
        # but it toggles the info panel, so give the cheat sheet its own key and menu entry.
        self.keyboard_shortcuts_action = QAction("Keyboard Shortcuts")
        self.keyboard_shortcuts_action.triggered.connect(self.openKeyboardReference)

        # CTRL + ? as an alias: on layouts where / is a shifted key (German, French, ...) the
        # CTRL + / sequence can never be produced. The first sequence is the one Qt shows in the
        # menu, so the advertised shortcut stays CTRL + /.
        self.keyboard_shortcuts_action.setShortcuts([QtGui.QKeySequence('Ctrl+/'),
                                                     QtGui.QKeySequence('Ctrl+?')])

        self.file_menu = menu.addMenu('File')
        self.view_menu = menu.addMenu('View')

        # Persistent Help menu (not rebuilt on mode change)
        self.help_menu = menu.addMenu('Help')
        self.help_menu.addAction(self.open_help_action)
        self.help_menu.addAction(self.keyboard_shortcuts_action)

        # TESTING
        self.i = 0
        self.n = 100
        self.frames = np.zeros(self.n)
        self.profile = cProfile.Profile()
        self.keys_pressed = []  # keeps track of all the keys pressed

        # True while runInBackground is executing a long operation
        self._background_busy = False

        ###################################################################################################
        # STATUS BAR ON BOTTOM

        # bottom information
        self.status_bar = QtWidgets.QStatusBar()
        self.status_bar.setFont(QtGui.QFont('monospace'))
        self.setStatusBar(self.status_bar)

        self.file_manager_button = QtWidgets.QPushButton('File Manager')
        self.file_manager_button.pressed.connect(self.showCalibrationFilesDialog)
        self.file_manager_button.setToolTip("Open File Manager")
        self.status_bar.addPermanentWidget(self.file_manager_button)

        self.skyfit_button = QtWidgets.QPushButton('SkyFit')
        self.skyfit_button.pressed.connect(lambda: self.changeMode('skyfit'))
        self.manualreduction_button = QtWidgets.QPushButton('ManualReduction')
        self.manualreduction_button.pressed.connect(lambda: self.changeMode('manualreduction'))
        self.status_bar.addPermanentWidget(self.skyfit_button)
        self.status_bar.addPermanentWidget(self.manualreduction_button)

        # Image navigation slider (like a video timeline)
        self.image_navigation_label = QtWidgets.QLabel('Image: 1 / 1')
        self.image_navigation_label.setMinimumWidth(80)
        self.status_bar.addPermanentWidget(self.image_navigation_label)

        self.image_navigation_slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.image_navigation_slider.setMinimum(1)
        self.image_navigation_slider.setMaximum(1)
        self.image_navigation_slider.setValue(1)
        self.image_navigation_slider.setMinimumWidth(200)
        self.image_navigation_slider.setMaximumWidth(400)
        self.image_navigation_slider.setToolTip("Drag or click to navigate through images (frames in manual reduction)")
        self.image_navigation_slider.valueChanged.connect(self.jumpToImage)
        self.status_bar.addPermanentWidget(self.image_navigation_slider)

        self.nextstar_button = QtWidgets.QPushButton('SkyFit')
        self.nextstar_button.pressed.connect(self.jumpNextStar)

        ###################################################################################################
        # CENTRAL WIDGET (DISPLAY)

        # Main Image
        self.scrolls_back = 0
        self.clicked = 0
        # Track press position for click vs drag detection (scene coords for panning compatibility)
        self.press_scene_x = None
        self.press_scene_y = None
        self.press_button = None
        self.press_modifiers = None

        # Init the central image window
        self.view_widget = pg.GraphicsView()
        self.img_frame = ViewBox()
        self.img_frame.setAspectLocked()
        self.img_frame.setMenuEnabled(False)

        # Override the scroll function
        self.img_frame.wheelEvent = self.wheelEvent

        # Install event filter to catch mouse release (ViewBox doesn't receive it during panning)
        self.view_widget.viewport().installEventFilter(self)

        # Install event filter on application to catch global keyboard shortcuts
        QtWidgets.QApplication.instance().installEventFilter(self)

        self.view_widget.setCentralWidget(self.img_frame)
        self.img_frame.invertY()
        layout.addWidget(self.view_widget, 0, 1)

        # zoom window
        self.show_zoom_window = False
        self.show_zoom_window_size = 200
        self.v_zoom = pg.GraphicsView(self.view_widget)
        self.zoom_window = ViewBox()
        self.zoom_window.setAspectLocked()
        self.zoom_window.setMouseEnabled(False, False)
        self.zoom_window.setMenuEnabled(False)
        self.v_zoom.setFixedWidth(self.show_zoom_window_size)
        self.v_zoom.setFixedHeight(self.show_zoom_window_size)
        self.zoom()
        self.v_zoom.hide()
        self.v_zoom.setCentralItem(self.zoom_window)
        self.v_zoom.move(QtCore.QPoint(0, 0))
        self.v_zoom_left = True  # whether to draw zoom window on left or right
        self.zoom_window.invertY()

        # Create font and metrics for overlay labels
        label_font = QtGui.QFont('monospace', 8)
        label_fm = QtGui.QFontMetrics(label_font)

        # top left info panel (shown by default, toggled with F1)
        self.label1 = TextItem(color=(0, 0, 0), fill=(255, 255, 255, 100))
        self.label1.setFont(label_font)
        self.label1.setTextWidth(label_fm.averageCharWidth() * 35)  # ~35 chars wide
        self.label1.setZValue(1000)
        self.label1.setParentItem(self.img_frame)
        self.label1.show()

        self.catalog_stars_visible = True

        # catalog star markers (main window)
        self.cat_star_markers = pg.ScatterPlotItem()
        self.cat_star_markers.setPen('r')
        self.cat_star_markers.setBrush((0, 0, 0, 0))
        self.cat_star_markers.setSymbol(Crosshair())
        self.cat_star_markers.setZValue(4)
        self.img_frame.addItem(self.cat_star_markers)

        # catalog star markers (zoom window)
        self.cat_star_markers2 = pg.ScatterPlotItem()
        self.cat_star_markers2.setPen('r')
        self.cat_star_markers2.setBrush((0, 0, 0, 0))
        self.cat_star_markers2.setSize(20)
        self.cat_star_markers2.setSymbol(Crosshair())
        self.cat_star_markers2.setZValue(4)
        self.zoom_window.addItem(self.cat_star_markers2)

        # geo points markers (main window)
        self.geo_markers = pg.ScatterPlotItem()
        self.geo_markers.setPen('g')
        self.geo_markers.setBrush((0, 0, 0, 0))
        self.geo_markers.setSymbol(Plus())
        self.geo_markers.setZValue(4)
        self.img_frame.addItem(self.geo_markers)

        # geo points markers (zoom window)
        self.geo_markers2 = pg.ScatterPlotItem()
        self.geo_markers2.setPen('g')
        self.geo_markers2.setBrush((0, 0, 0, 0))
        self.geo_markers2.setSize(20)
        self.geo_markers2.setSymbol(Plus())
        self.geo_markers2.setZValue(4)
        self.zoom_window.addItem(self.geo_markers2)

        # WMPL trajectory solutions, only for visualization (they are not saved in the state)
        self.wmpl_solutions = []
        self.wmpl_station_colors = {}
        self.show_wmpl_solutions = True
        self.show_wmpl_legend = True

        # Legend of the WMPL solutions (top right corner)
        self.wmpl_legend = TextItem(color=(255, 255, 255), fill=(0, 0, 0, 150), anchor=(1, 0), \
            interaction=False)
        self.wmpl_legend.setFont(label_font)
        self.wmpl_legend.setParentItem(self.img_frame)
        self.wmpl_legend.hide()

        # Solar system body markers (main window) - yellow/orange color
        self.planet_markers = pg.ScatterPlotItem()
        self.planet_markers.setPen(pg.mkPen(color=(255, 200, 0), width=2))  # yellow-orange
        self.planet_markers.setBrush((0, 0, 0, 0))
        self.planet_markers.setSize(25)
        self.planet_markers.setSymbol('o')  # circle
        self.planet_markers.setZValue(6)
        self.img_frame.addItem(self.planet_markers)

        # Solar system body markers (zoom window)
        self.planet_markers2 = pg.ScatterPlotItem()
        self.planet_markers2.setPen(pg.mkPen(color=(255, 200, 0), width=2))
        self.planet_markers2.setBrush((0, 0, 0, 0))
        self.planet_markers2.setSize(35)
        self.planet_markers2.setSymbol('o')
        self.planet_markers2.setZValue(6)
        self.zoom_window.addItem(self.planet_markers2)

        # Solar system body labels
        self.planet_labels = TextItemList()
        self.img_frame.addItem(self.planet_labels)

        # Solar system body data for calibration: [(name, x, y, ra, dec, mag), ...]
        self.planet_data = []

        # Cache for planet ephemerides (expensive astropy calls)
        self._planet_cache_time = None  # Observation time when ephemerides were computed
        self._planet_cache_radec = []   # List of (name, ra, dec, mag), see solarSystemBodiesRaDec

        # astrometry.net matched star markers (main window) - cyan color
        # These show catalog star positions that matched to input stars
        self.astrometry_matched_markers = pg.ScatterPlotItem()
        self.astrometry_matched_markers.setPen('c', width=2)  # cyan
        self.astrometry_matched_markers.setBrush((0, 0, 0, 0))
        self.astrometry_matched_markers.setSize(15)
        self.astrometry_matched_markers.setSymbol('o')  # circle
        self.astrometry_matched_markers.setZValue(5)
        self.img_frame.addItem(self.astrometry_matched_markers)

        # astrometry.net matched star markers (zoom window)
        self.astrometry_matched_markers2 = pg.ScatterPlotItem()
        self.astrometry_matched_markers2.setPen('c', width=2)
        self.astrometry_matched_markers2.setBrush((0, 0, 0, 0))
        self.astrometry_matched_markers2.setSize(25)
        self.astrometry_matched_markers2.setSymbol('o')
        self.astrometry_matched_markers2.setZValue(5)
        self.zoom_window.addItem(self.astrometry_matched_markers2)

        # astrometry.net quad star markers (main window) - magenta color
        # These are the specific catalog stars used for the initial quad pattern matching
        self.astrometry_quad_markers = pg.ScatterPlotItem()
        self.astrometry_quad_markers.setPen('m', width=2)  # magenta
        self.astrometry_quad_markers.setBrush((0, 0, 0, 0))
        self.astrometry_quad_markers.setSize(20)
        self.astrometry_quad_markers.setSymbol('s')  # square
        self.astrometry_quad_markers.setZValue(5)
        self.img_frame.addItem(self.astrometry_quad_markers)

        # astrometry.net quad star markers (zoom window)
        self.astrometry_quad_markers2 = pg.ScatterPlotItem()
        self.astrometry_quad_markers2.setPen('m', width=2)
        self.astrometry_quad_markers2.setBrush((0, 0, 0, 0))
        self.astrometry_quad_markers2.setSize(30)
        self.astrometry_quad_markers2.setSymbol('s')
        self.astrometry_quad_markers2.setZValue(5)
        self.zoom_window.addItem(self.astrometry_quad_markers2)

        # Astrometry fit plot pick highlight marker (main window)
        self.astrometry_plot_highlight_marker = pg.ScatterPlotItem()
        self.astrometry_plot_highlight_marker.setPen('r', width=3)  # red
        self.astrometry_plot_highlight_marker.setBrush((0, 0, 0, 0))
        self.astrometry_plot_highlight_marker.setSize(25)
        self.astrometry_plot_highlight_marker.setSymbol('o')  # circle
        self.astrometry_plot_highlight_marker.setZValue(6)
        self.img_frame.addItem(self.astrometry_plot_highlight_marker)

        # Outer highlight marker for better visibility
        self.astrometry_plot_highlight_marker_outer = pg.ScatterPlotItem()
        self.astrometry_plot_highlight_marker_outer.setPen('y', width=2)  # yellow
        self.astrometry_plot_highlight_marker_outer.setBrush((0, 0, 0, 0))
        self.astrometry_plot_highlight_marker_outer.setSize(45)
        self.astrometry_plot_highlight_marker_outer.setSymbol('o')
        self.astrometry_plot_highlight_marker_outer.setZValue(5.9)
        self.img_frame.addItem(self.astrometry_plot_highlight_marker_outer)

        # Astrometry fit plot pick highlight marker (zoom window)
        self.astrometry_plot_highlight_marker2 = pg.ScatterPlotItem()
        self.astrometry_plot_highlight_marker2.setPen('r', width=4)
        self.astrometry_plot_highlight_marker2.setBrush((0, 0, 0, 0))
        self.astrometry_plot_highlight_marker2.setSize(40)
        self.astrometry_plot_highlight_marker2.setSymbol('o')
        self.astrometry_plot_highlight_marker2.setZValue(6)
        self.zoom_window.addItem(self.astrometry_plot_highlight_marker2)
        
        self.astrometry_plot_highlight_marker2_outer = pg.ScatterPlotItem()
        self.astrometry_plot_highlight_marker2_outer.setPen('y', width=3)
        self.astrometry_plot_highlight_marker2_outer.setBrush((0, 0, 0, 0))
        self.astrometry_plot_highlight_marker2_outer.setSize(65)
        self.astrometry_plot_highlight_marker2_outer.setSymbol('o')
        self.astrometry_plot_highlight_marker2_outer.setZValue(5.9)
        self.zoom_window.addItem(self.astrometry_plot_highlight_marker2_outer)

        # Store astrometry.net solution info (populated when astrometry.net is run)
        self.astrometry_solution_info = None
        self.astrometry_stars_visible = False

        # Initially hide astrometry.net markers
        self.astrometry_matched_markers.hide()
        self.astrometry_matched_markers2.hide()
        self.astrometry_quad_markers.hide()
        self.astrometry_quad_markers2.hide()

        self.catalog_stars_visible = True
        self.show_spectral_type = False
        self.show_star_names = False
        self.apparent_mag_corr_enabled = False
        self.label_mag_limit = 5.0
        self.show_constellations = False
        self.selected_stars_visible = True
        self.unsuitable_stars_visible = True

        # selected catalog star markers (main window)
        self.sel_cat_star_markers = pg.ScatterPlotItem()
        self.sel_cat_star_markers.setPen('b', width=3)
        self.sel_cat_star_markers.setSize(10)
        self.sel_cat_star_markers.setSymbol(Cross())
        self.sel_cat_star_markers.setZValue(4)
        self.img_frame.addItem(self.sel_cat_star_markers)

        # selected catalog star markers (zoom window)
        self.sel_cat_star_markers2 = pg.ScatterPlotItem()
        self.sel_cat_star_markers2.setPen('b', width=3)
        self.sel_cat_star_markers2.setSize(10)
        self.sel_cat_star_markers2.setSymbol(Cross())
        self.sel_cat_star_markers2.setZValue(4)
        self.zoom_window.addItem(self.sel_cat_star_markers2)

        # centroid star markers (main window)
        self.centroid_star_markers = pg.ScatterPlotItem()
        self.centroid_star_markers.setPen((255, 165, 0), width=2)
        self.centroid_star_markers.setSize(20)
        self.centroid_star_markers.setSymbol(Plus())
        self.centroid_star_markers.setZValue(4)
        self.img_frame.addItem(self.centroid_star_markers)

        # centroid star markers (zoom window)
        self.centroid_star_markers2 = pg.ScatterPlotItem()
        self.centroid_star_markers2.setPen((255, 165, 0), width=2)
        self.centroid_star_markers2.setSize(20)
        self.centroid_star_markers2.setSymbol(Plus())
        self.centroid_star_markers2.setZValue(4)
        self.zoom_window.addItem(self.centroid_star_markers2)

        self.draw_calstars = True

        # selected unsuitable star markers (main window)
        self.unsuitable_star_markers = pg.ScatterPlotItem()
        self.unsuitable_star_markers.setPen('r', width=3)
        self.unsuitable_star_markers.setSize(10)
        self.unsuitable_star_markers.setSymbol('s')
        self.unsuitable_star_markers.setZValue(4)
        self.img_frame.addItem(self.unsuitable_star_markers)

        # selected catalog star markers (zoom window)
        self.unsuitable_star_markers2 = pg.ScatterPlotItem()
        self.unsuitable_star_markers2.setPen('r', width=3)
        self.unsuitable_star_markers2.setSize(10)
        self.unsuitable_star_markers2.setSymbol('s')
        self.unsuitable_star_markers2.setZValue(4)
        self.zoom_window.addItem(self.unsuitable_star_markers2)

        self.unsuitable_stars_visble = True

        # Distortion center marker (red cross) - main window
        self.distortion_center_marker = pg.ScatterPlotItem()
        self.distortion_center_marker.setPen((255, 0, 0), width=2)
        self.distortion_center_marker.setSize(30)
        self.distortion_center_marker.setSymbol(Plus())
        self.distortion_center_marker.setZValue(5)
        self.img_frame.addItem(self.distortion_center_marker)

        # Pointing indicator (zenith arrow + elevation notch + WASD step-size bar) at the optical axis
        self.pointing_indicator = PointingIndicator()
        self.pointing_indicator.setZValue(6)
        self.img_frame.addItem(self.pointing_indicator, ignoreBounds=True)
        self.pointing_indicator.hide()

        # Refresh the indicator on zoom/pan so the step-size bar (drawn in screen pixels but representing
        # a real image distance) rescales with the view
        self.img_frame.sigRangeChanged.connect(lambda *args: self.pointing_indicator.refresh())

        # Distortion center marker (red cross) - zoom window
        self.distortion_center_marker2 = pg.ScatterPlotItem()
        self.distortion_center_marker2.setPen((255, 0, 0), width=2)
        self.distortion_center_marker2.setSize(30)
        self.distortion_center_marker2.setSymbol(Plus())
        self.distortion_center_marker2.setZValue(5)
        self.zoom_window.addItem(self.distortion_center_marker2)

        # calstar markers outer rings (dark green) - main window
        self.calstar_markers_outer = pg.ScatterPlotItem()
        self.calstar_markers_outer.setPen(pg.mkPen((0, 100, 0, 255), width=1.5))
        self.calstar_markers_outer.setBrush((0, 0, 0, 0))
        self.calstar_markers_outer.setSize(14)
        self.calstar_markers_outer.setSymbol('o')
        self.calstar_markers_outer.setZValue(2)
        self.img_frame.addItem(self.calstar_markers_outer)

        # calstar markers inner rings (bright green) - main window
        self.calstar_markers = pg.ScatterPlotItem() 
        self.calstar_markers.setPen(pg.mkPen((50, 255, 50, 255), width=1.1))
        self.calstar_markers.setBrush((0, 0, 0, 0))
        self.calstar_markers.setSize(10)
        self.calstar_markers.setSymbol('o')
        self.calstar_markers.setZValue(2)
        self.img_frame.addItem(self.calstar_markers)

        # calstar markers outer rings (dark green) - zoom window
        self.calstar_markers_outer2 = pg.ScatterPlotItem()
        self.calstar_markers_outer2.setPen(pg.mkPen((0, 100, 0, 255), width=1.5))
        self.calstar_markers_outer2.setBrush((0, 0, 0, 0))
        self.calstar_markers_outer2.setSize(28)
        self.calstar_markers_outer2.setSymbol('o')
        self.calstar_markers_outer2.setZValue(5)
        self.zoom_window.addItem(self.calstar_markers_outer2)

        # calstar markers inner rings (bright green) - zoom window
        self.calstar_markers2 = pg.ScatterPlotItem()
        self.calstar_markers2.setPen(pg.mkPen((50, 255, 50, 255), width=1.1))

        # Satellite tracks items
        self.sat_track_curves = []
        self.sat_track_labels = []

        self.calstar_markers2.setBrush((0, 0, 0, 0))
        self.calstar_markers2.setSize(20)
        self.calstar_markers2.setSymbol('o')
        self.calstar_markers2.setZValue(5)
        self.zoom_window.addItem(self.calstar_markers2)

        # pick markers (manual reduction)
        self.pick_marker = pg.ScatterPlotItem()
        self.pick_marker.setSymbol(Plus())
        self.pick_marker.setZValue(5)
        self.img_frame.addItem(self.pick_marker)

        # Pens of the pick markers, see pickPen, and the brush of those which are only outlines
        self.pick_pens = {}
        self.pick_no_brush = pg.mkBrush(None)

        # Plus symbol for the annotated picks, whose lines can be dotted
        self.dotted_pick_symbol = Plus(dotted=True)

        # Numbers of the additional fragments next to their picks, see fragmentLabel, and those on the shown frame, which
        #   are arranged again when the zoom changes
        self.fragment_labels = {}
        self.shown_fragment_labels = []
        self.img_frame.sigTransformChanged.connect(lambda *args: self.stackFragmentLabels())

        # pick marker (manual reduction - zoom window)
        self.pick_marker2 = pg.ScatterPlotItem()
        self.pick_marker2.setSymbol(Plus())
        self.pick_marker2.setZValue(5)
        self.zoom_window.addItem(self.pick_marker2)

        # Platform-aware modifier label (Qt ControlModifier = Cmd on macOS)
        self.ctrl_label = "CMD" if sys.platform == "darwin" else "CTRL"
        ctrl = self.ctrl_label

        # Star pick info
        self.star_pick_info_text_str = "STAR PICKING MODE keys:\n"
        self.star_pick_info_text_str += "LEFT CLICK - Centroid star\n"
        self.star_pick_info_text_str += f"{ctrl} + LEFT CLICK - Manual star position\n"
        self.star_pick_info_text_str += "ENTER or SPACE - Accept pair\n"
        self.star_pick_info_text_str += f"{ctrl} + SPACE - Mark pair bad\n"
        self.star_pick_info_text_str += "SHIFT + SPACE - Jump random\n"
        self.star_pick_info_text_str += "RIGHT CLICK - Remove pair\n"
        self.star_pick_info_text_str += f"{ctrl} + SCROLL - Aperture radius adjust\n"
        self.star_pick_info_text_str += f"{ctrl} + Z - Fit stars\n"
        self.star_pick_info_text_str += f"{ctrl} + SHIFT + Z - Fit with initial distortion params set to 0\n"
        self.star_pick_info_text_str += "L - Astrometry fit plot\n"
        self.star_pick_info_text_str += "P - Photometry fit plot"
        self.star_pick_info = TextItem(self.star_pick_info_text_str, anchor=(0.0, 0.75), color=(0, 0, 0), fill=(255, 255, 255, 100))
        self.star_pick_info.setFont(QtGui.QFont('monospace', 8))
        self.star_pick_info.setAlign(QtCore.Qt.AlignmentFlag.AlignLeft)
        self.star_pick_info.hide()
        self.star_pick_info.setZValue(10)
        self.star_pick_info.setParentItem(self.img_frame)
        self.star_pick_info.setPos(0, self.platepar.Y_res)

        # Default variables even when constructor isn't called
        self.star_pick_mode = False

        # Cursor
        self.cursor = CursorItem(self.star_aperture_radius, pxmode=True)
        self.img_frame.addItem(self.cursor, ignoreBounds=True)
        self.cursor.hide()
        self.cursor.setZValue(20)

        # Cursor (window)
        self.cursor2 = CursorItem(self.star_aperture_radius, pxmode=True, thickness=2)
        self.zoom_window.addItem(self.cursor2, ignoreBounds=True)
        self.cursor2.hide()
        self.cursor2.setZValue(20)

        # Distortion lines (window)
        self.draw_distortion = False
        self.distortion_lines = pg.PlotCurveItem(connect='pairs', pen=(255, 255, 0, 200))
        self.distortion_lines.hide()
        self.img_frame.addItem(self.distortion_lines)
        self.distortion_lines.setZValue(2)

        # Celestial grid
        self.grid_visible = 1
        self.celestial_grid = pg.PlotCurveItem(pen=pg.mkPen((255, 255, 255, 150), style=QtCore.Qt.PenStyle.DotLine))
        self.celestial_grid.setZValue(1)
        self.img_frame.addItem(self.celestial_grid)


        # Great circle fit
        self.great_circle_line = pg.PlotCurveItem(pen=pg.mkPen(GREAT_CIRCLE_COLOR, style=QtCore.Qt.PenStyle.DotLine))
        self.great_circle_line.setZValue(1)
        self.img_frame.addItem(self.great_circle_line)

        # Great circle fits of the additional fragments, see fragmentGreatCircleLine
        self.fragment_great_circle_lines = {}


        # Fit residuals (image, orange)
        self.residual_lines_img = pg.PlotCurveItem(connect='pairs', pen=pg.mkPen((255, 128, 0),
                                                                             style=QtCore.Qt.PenStyle.DashLine))
        self.img_frame.addItem(self.residual_lines_img)
        self.residual_lines_img.setZValue(2)
        
        # Fit residuals (astrometric, yellow)
        self.residual_lines_astro = pg.PlotCurveItem(connect='pairs', pen=pg.mkPen((255, 255, 0),
                                                                             style=QtCore.Qt.PenStyle.DashLine))
        self.img_frame.addItem(self.residual_lines_astro)
        self.residual_lines_astro.setZValue(2)


        # Text
        self.stdev_text_filter = 0
        self.residual_text = TextItemList()
        self.img_frame.addItem(self.residual_text)

        # Satellite track computing status text (large, centered overlay)
        self.sat_computing_text = TextItem('Computing satellite tracks...', 
                                           anchor=(0.5, 0.5), 
                                           color=(0, 0, 0), 
                                           fill=(255, 255, 255, 200))
        self.sat_computing_text.setFont(QtGui.QFont('Arial', 24, QtGui.QFont.Weight.Bold))
        self.sat_computing_text.hide()
        self.sat_computing_text.setZValue(100)  # Very high z-value to be on top
        self.img_frame.addItem(self.sat_computing_text)

        # Add spectral types text items
        self.spectral_type_text_list = TextItemList()
        self.img_frame.addItem(self.spectral_type_text_list)

        # Plotting item for constellation lines
        # Background (black border)
        self.constellation_lines_bg = pg.PlotCurveItem(
            pen=pg.mkPen((0, 0, 0, 128), width=5), connect='pairs')
        self.constellation_lines_bg.setZValue(4)
        self.constellation_lines_bg.hide()
        self.img_frame.addItem(self.constellation_lines_bg)

        # Foreground (white line)
        self.constellation_lines_fg = pg.PlotCurveItem(
            pen=pg.mkPen((255, 255, 255, 128), width=2), connect='pairs')
        self.constellation_lines_fg.setZValue(5)
        self.constellation_lines_fg.hide()
        self.img_frame.addItem(self.constellation_lines_fg)

        # Load constellation lines
        constellations_path = os.path.join(os.path.dirname(os.path.realpath(__file__)), 
            "../share/constellation_lines.csv")
        try:
            self.constellation_data = np.loadtxt(constellations_path, delimiter=",")
        except Exception as e:
            print("Could not load constellation lines from:", constellations_path)
            self.constellation_data = None

        ###################################################################################################
        # RIGHT WIDGET

        # If the file is being loaded, detect the input type
        if loaded_file:

            # The states saved by the earlier versions on a folder of images still have their image handle
            if getattr(self, "img_handle", None) is None:

                if hasattr(self, "beginning_time"):
                    beginning_time = self.beginning_time
                else:
                    beginning_time = None

                # Detect data input type and init the image handle
                self.detectInputType(load=True, beginning_time=beginning_time)

                # If picks were made, change the frame to the first pick
                picked_frames = [frame for picks in self.allPicks().values() for frame in picks]
                if len(picked_frames):
                    self.img_handle.setFrame(min(picked_frames))


        # adding img
        gamma = 1
        invert = False

        # Add saturation mask (R, G, B, alpha) - alpha can only be 0 or 1
        if self.img_handle is not None:
            saturation_mask_img = np.zeros_like(self.img_handle.loadChunk().maxpixel).T
        else:
            saturation_mask_img = np.zeros((self.config.width, self.config.height), dtype='uint8')
        self.saturation_mask_img = np.zeros(saturation_mask_img.shape + (4, ), dtype='uint8')
        self.saturation_mask = pg.ImageItem()
        self.saturation_mask.setImage(self.saturation_mask_img)
        self.saturation_mask.setZValue(1)
        self.img_frame.addItem(self.saturation_mask)

        # Add main image
        self.img_type_flag = 'avepixel'
        self.img = ImageItem(img_handle=self.img_handle, gamma=gamma, invert=invert,
                             saturation_mask=self.saturation_mask,
                             saturation_threshold=getattr(self, 'saturation_threshold', None))
        self.img_frame.addItem(self.img)
        self.img_frame.autoRange(padding=0)

        self.fr_box = QtWidgets.QGraphicsRectItem()
        self.fr_box.setPen(QtGui.QColor(255, 0, 0, 255))
        self.fr_box.setBrush(QtGui.QColor(0, 0, 0, 0))
        self.fr_box.hide()
        self.img_frame.addItem(self.fr_box)

        self.img_zoom = ImageItem(img_handle=self.img_handle, gamma=gamma, invert=invert)
        self.zoom_window.addItem(self.img_zoom)

        # Colours of the photometry pixels, indexed by the values of the colouring mask (see
        #   drawPhotometryColoring): 1 + i for colour i of the fragments, and 11 + i for the selected fragment, drawn
        #   brighter. The main fragment is green, the others are in the colour of their markers
        lut = np.zeros((256, 4), dtype=np.ubyte)
        for i, color in enumerate([(0, 255, 0)] + list(FRAGMENT_COLORS[1:])):
            lut[1 + i] = color + (40,)
            lut[11 + i] = color + (76,)

        self.region = pg.ImageItem(lut=lut)
        self.region.setCompositionMode(QtGui.QPainter.CompositionMode.CompositionMode_SourceOver)
        self.region.setZValue(10)
        self.img_frame.addItem(self.region)

        self.region_zoom = pg.ImageItem(lut=lut)
        self.region_zoom.setCompositionMode(QtGui.QPainter.CompositionMode.CompositionMode_SourceOver)
        self.region_zoom.setZValue(10)
        self.zoom_window.addItem(self.region_zoom)

        # Mask overlay (red tint over masked areas)
        mask_lut = np.array([[0, 0, 0, 0], [255, 0, 0, 80]], dtype=np.ubyte)
        self.mask_overlay = pg.ImageItem(lut=mask_lut)
        self.mask_overlay.setCompositionMode(QtGui.QPainter.CompositionMode.CompositionMode_SourceOver)
        self.mask_overlay.setZValue(8)
        self.img_frame.addItem(self.mask_overlay)
        self.mask_overlay.hide()

        # Current polygon being drawn (yellow dashed line)
        self.mask_current_line = pg.PlotCurveItem(
            pen=pg.mkPen((255, 255, 0), width=2, style=QtCore.Qt.PenStyle.DashLine))
        self.mask_current_line.setZValue(15)
        self.img_frame.addItem(self.mask_current_line)

        # Vertex markers for current polygon (yellow)
        self.mask_vertex_markers = pg.ScatterPlotItem(
            pen=pg.mkPen((255, 255, 255), width=1),
            brush=pg.mkBrush(255, 255, 0, 200), size=10)
        self.mask_vertex_markers.setZValue(16)
        self.img_frame.addItem(self.mask_vertex_markers)

        # Vertex markers for completed polygons (red/white)
        self.mask_completed_vertex_markers = pg.ScatterPlotItem(
            pen=pg.mkPen((255, 255, 255), width=1),
            brush=pg.mkBrush(255, 100, 100, 200), size=8)
        self.mask_completed_vertex_markers.setZValue(14)
        self.img_frame.addItem(self.mask_completed_vertex_markers)

        # Storage for completed polygon graphics
        self.mask_polygon_items = []

        # Brush cursor (cyan circle showing brush size)
        self.brush_cursor = BrushCursorItem()
        self.brush_cursor.setZValue(20)
        self.img_frame.addItem(self.brush_cursor)
        self.brush_cursor.hide()

        self.tab = RightOptionsTab(self)

        # Wheel for choosing the fragment to pick, shown on the image while its key is held
        self.fragment_wheel = FragmentWheel(self.tab.annotations, self.view_widget)

        self.tab.hist.setImageItem(self.img)
        self.tab.hist.setImages(self.img_zoom)
        if self.img.data is not None:
            self.tab.hist.setLevels(0, 2**(8*self.img.data.itemsize) - 1)
        else:
            self.tab.hist.setLevels(0, 255)

        # Turn on auto levels by default (Ctrl + A toggles back to manual)
        if not self.tab.hist.auto_levels:
            self.tab.hist.toggleAutoLevels()

        self.tab.settings.updateInvertColours()
        self.tab.settings.updateImageGamma()
        self.tab.star_detection.setCatalogLM(self.cat_lim_mag)
        if loaded_file:
            self.updatePairedStars()

        # Make connections to sidebar gui
        #self.tab.param_manager.sigElevChanged.connect(self.onExtinctionChanged)
        self.tab.param_manager.sigLocationChanged.connect(self.onAzAltChanged)
        self.tab.param_manager.sigAzAltChanged.connect(self.onAzAltChanged)
        self.tab.param_manager.sigRotChanged.connect(self.onRotChanged)
        self.tab.param_manager.sigScaleChanged.connect(self.onScaleChanged)
        self.tab.param_manager.sigFitParametersChanged.connect(self.onFitParametersChanged)
        self.tab.param_manager.sigExtinctionChanged.connect(self.onExtinctionChanged)
        self.tab.param_manager.sigVignettingChanged.connect(self.onVignettingChanged)

        self.tab.param_manager.sigRefractionToggled.connect(self.onRefractionChanged)
        self.tab.param_manager.sigEqAspectToggled.connect(self.onFitParametersChanged)
        self.tab.param_manager.sigAsymmetryCorrToggled.connect(self.onFitParametersChanged)
        self.tab.param_manager.sigForceDistortionToggled.connect(self.onFitParametersChanged)
        self.tab.param_manager.sigDecenteringCorrToggled.connect(self.onFitParametersChanged)
        self.tab.param_manager.sigExactReverseToggled.connect(self.onFitParametersChanged)
        self.tab.param_manager.sigOnVignettingFixedToggled.connect(self.onVignettingChanged)

        # Connect astrometry & photometry buttons to functions
        self.tab.param_manager.sigFitPressed.connect(self.fitPickedStars)
        self.tab.param_manager.sigAutoFitPressed.connect(self.autoFitAstrometryNet)
        self.tab.param_manager.sigQuickAlignPressed.connect(self.quickAlign)
        self.tab.param_manager.sigFindBestFramePressed.connect(self.findBestFrame)
        self.tab.param_manager.sigNextStarPressed.connect(self.jumpNextStar)
        self.tab.param_manager.sigPhotometryPressed.connect(lambda: self.photometry(show_plot=True))
        self.tab.param_manager.sigAstrometryPressed.connect(self.showAstrometryFitPlots)
        self.tab.param_manager.sigResetDistortionPressed.connect(self.resetDistortion)
        self.tab.param_manager.sigRestoreDefaultsPressed.connect(self.onFitParametersChanged)

        self.tab.geolocation.sigLocationChanged.connect(self.onAzAltChanged)
        self.tab.geolocation.sigReloadGeoPoints.connect(self.reloadGeoPoints)
        self.tab.geolocation.sigFitPressed.connect(self.fitPickedStars)

        # Star detection override signals
        self.tab.star_detection.sigRedetectStars.connect(self.redetectStars)
        self.tab.star_detection.sigRedetectAllImages.connect(self.redetectAllImages)
        self.tab.star_detection.sigUseOverrideToggled.connect(self.toggleStarDetectionOverride)
        self.tab.star_detection.sigMarkStarsToggled.connect(self.toggleStarMarking)
        self.tab.star_detection.sigClearMarks.connect(self.clearStarMarks)
        self.tab.star_detection.sigIntensityThresholdChanged.connect(self.updateIntensityThreshold)
        self.tab.star_detection.sigNeighborhoodSizeChanged.connect(self.updateNeighborhoodSize)
        self.tab.star_detection.sigMaxStarsChanged.connect(self.updateMaxStars)
        self.tab.star_detection.sigGammaChanged.connect(self.updateGamma)
        self.tab.star_detection.sigSegmentRadiusChanged.connect(self.updateSegmentRadius)
        self.tab.star_detection.sigMaxFeatureRatioChanged.connect(self.updateMaxFeatureRatio)
        self.tab.star_detection.sigRoundnessThresholdChanged.connect(self.updateRoundnessThreshold)
        self.tab.star_detection.sigTuneParameters.connect(self.tuneStarDetection)
        self.tab.star_detection.sigSaveToConfig.connect(lambda: self.showCalibrationFilesDialog(save_ftype="Config"))
        self.tab.star_detection.sigCatalogLMChanged.connect(self.updateCatalogLMFromStarDetection)

        # Mask widget signals
        self.tab.mask.sigDrawModeToggled.connect(self.toggleMaskDrawMode)
        self.tab.mask.sigClearPolygons.connect(self.clearMaskPolygons)
        self.tab.mask.sigSaveMask.connect(lambda: self.showCalibrationFilesDialog(save_ftype="Mask"))
        self.tab.mask.sigLoadMask.connect(self.loadMaskDialog)
        self.tab.mask.sigShowOverlayToggled.connect(self.toggleMaskOverlay)
        self.tab.mask.sigUseFlatToggled.connect(self.toggleMaskFlatBackground)
        self.tab.mask.sigUnsavedChanged.connect(self.updateFileManagerButton)
        self.tab.mask.sigInvertMask.connect(self.invertMaskPolygons)
        self.tab.mask.sigBrushModeToggled.connect(self.toggleMaskBrushMode)
        self.tab.mask.sigClearBrushStrokes.connect(self.clearBrushStrokes)
        self.tab.mask.sigBrushSizeChanged.connect(self.setBrushSize)
        self.tab.mask.sigUndoBrushStroke.connect(self.undoBrushStroke)

        # Check for flat.bmp and setup mask tab
        self.checkAndSetupFlatForMask()

        # Handle tab changes (for restoring image when leaving mask tab)
        self.tab.sigTabChanged.connect(self.onTabChanged)

        self.tab.settings.sigMaxAveToggled.connect(self.toggleImageType)
        self.tab.settings.sigCatStarsToggled.connect(self.toggleShowCatStars)
        self.tab.settings.sigSpectralTypeToggled.connect(self.toggleShowSpectralType)
        self.tab.settings.sigStarNamesToggled.connect(self.toggleShowStarNames)
        self.tab.settings.sigApparentMagCorrToggled.connect(self.toggleApparentMagCorr)
        self.tab.settings.sigLabelMagLimitChanged.connect(self.onLabelMagLimitChanged)
        self.tab.settings.sigGeoMarkerScaleChanged.connect(self.onGeoMarkerScaleChanged)
        self.tab.settings.sigConstellationToggled.connect(self.toggleShowConstellations)
        self.tab.settings.sigCalStarsToggled.connect(self.toggleShowCalStars)
        self.tab.settings.sigSelStarsToggled.connect(self.toggleShowSelectedStars)
        self.tab.settings.sigPicksToggled.connect(self.toggleShowPicks)
        self.tab.settings.sigGreatCircleToggled.connect(self.toggleShowGreatCircle)
        self.tab.settings.sigRegionToggled.connect(self.toggleShowRegion)
        self.tab.settings.sigDistortionToggled.connect(self.toggleDistortion)
        self.tab.settings.sigMeasGroundPointsToggled.connect(self.toggleMeasGroundPoints)
        self.tab.settings.sigGridToggled.connect(self.onGridChanged)
        self.tab.settings.sigInvertToggled.connect(self.toggleInvertColours)
        self.tab.settings.sigAutoPanToggled.connect(self.toggleAutoPan)
        self.tab.settings.sigSingleClickPhotometryToggled.connect(self.toggleSingleClickPhotometry)
        self.tab.settings.sigSatTracksToggled.connect(self.toggleShowSatTracks)
        self.tab.settings.sigAutoComputeSatTracksToggled.connect(self.toggleAutoComputeSatTracks)
        self.tab.settings.sigLoadTLEPressed.connect(self.loadTLEFileDialog)
        self.tab.settings.sigClearTLEPressed.connect(self.clearTLESelection)
        self.tab.settings.sigRedrawSatTracksPressed.connect(self.redrawSatelliteTracks)
        self.tab.settings.sigWMPLSolutionsToggled.connect(self.toggleShowWMPLSolutions)
        self.tab.settings.sigWMPLLegendToggled.connect(self.toggleShowWMPLLegend)
        self.tab.settings.sigWMPLSolutionToggled.connect(self.toggleWMPLSolution)
        self.tab.settings.sigLoadWMPLPressed.connect(self.loadWMPLSolutionDialog)
        self.tab.settings.sigRemoveWMPLPressed.connect(self.removeWMPLSolution)

        layout.addWidget(self.tab, 0, 2)

        ###################################################################################################
        # SETUP

        # mouse binding
        self.img_frame.scene().sigMouseMoved.connect(self.onMouseMoved)
        self.img_frame.sigMouseReleased.connect(self.onMouseReleased)
        self.img_frame.sigMousePressed.connect(self.onMousePressed)
        self.img_frame.sigResized.connect(self.onFrameResize)

        self.setMinimumSize(1200, 800)

        # Size window to 80% of screen dimensions to avoid resize-to-fullscreen issue
        # while still working on any screen size
        screen = QtWidgets.QApplication.primaryScreen().availableGeometry()
        self.resize(int(screen.width() * 0.8), int(screen.height() * 0.8))

        self.show()

        if self.hasData():
            self.updateLeftLabels()
            self.updateImageNavigationDisplay()
            self.initMaskFromFile()
            self.updateStars()
            self.updateDistortion()
            self.tab.param_manager.updatePlatepar()
            self.initStarDetectionOverrides()
            self.updateFindBestFrameButton()
            self.changeMode(self.mode)

            # Show calibration files dialog on start if platepar was not auto-loaded
            if self._show_calibration_dialog_on_start:
                self._show_calibration_dialog_on_start = False
                self.showCalibrationFilesDialog()
        else:
            # Show empty-state message
            self.label1.setText("No data loaded.\nUse File > File Manager to open a folder."
                                "\n\nSHIFT+F1 Help   {:s}+/ Shortcuts".format(self.ctrl_label))
            self.image_navigation_slider.hide()
            self.image_navigation_label.hide()

            # The manual reduction needs an image, changeMode enables the button once data is loaded
            self.manualreduction_button.setDisabled(True)

        self.updateFileManagerButton()

        # Auto-open File Manager when starting empty
        if getattr(self, '_show_file_manager_on_start', False):
            self._show_file_manager_on_start = False
            QtCore.QTimer.singleShot(0, self.showCalibrationFilesDialog)




    def changeMode(self, new_mode):
        """
        Changes the mode to either 'skyfit' or 'manualreduction', updating the gui accordingly. Will not 
        update image if the mode stays the same.

        Arguments:
            new_mode [str]: either 'skyfit' or 'manualreduction'

        """

        # The manual reduction works on the loaded images, so it cannot be entered without data (the mode would
        #   be switched with half of the GUI failing on the missing image)
        if (new_mode == 'manualreduction') and (not self.hasData()):
            self.status_bar.showMessage("Load data before switching to the manual reduction")
            return

        # Won't update image if not necessary
        if self.mode == new_mode:
            first_time = True
        else:
            first_time = False

        # Leave the mask brush and drawing modes when the mode changes, so the brush painting and the panning
        #   lock don't carry over into the other mode
        if not first_time:
            if getattr(self, 'mask_brush_mode', False):
                self._exitBrushMode()
            if getattr(self, 'mask_draw_mode', False):
                self.closeMaskPolygon()


        if new_mode == 'skyfit':

            self.mode = 'skyfit'
            self.skyfit_button.setDisabled(True)
            self.manualreduction_button.setDisabled(False)

            self.updateLeftLabels()
            self.tab.onSkyFit()
            self.pick_marker.hide()
            self.pick_marker2.hide()
            self.great_circle_line.hide()
            self.region.hide()
            if hasattr(self, "region_zoom"):
                self.region_zoom.hide()
            self.img_frame.setMouseEnabled(True, True)
            self.star_pick_mode = False
            self.cursor.hide()
            self.cursor2.hide()
            self.fr_box.hide()
            self.distortion_center_marker.show()
            self.distortion_center_marker2.show()

            if not first_time and self.img.img_handle.input_type != 'dfn':
                self.img_zoom.loadImage(self.mode, self.img_type_flag)
                self.img.loadImage(self.mode, self.img_type_flag)

            for action in self.file_menu.actions():
                self.file_menu.removeAction(action)

            for action in self.view_menu.actions():
                self.view_menu.removeAction(action)

            self.file_menu.addActions([self.new_platepar_action,
                                       self.save_state_platepar_action,
                                       self.install_platepar_action,
                                       self.load_state_action])
            self.file_menu.addSeparator()
            self.file_menu.addActions([self.save_pairs_action, self.load_pairs_action])
            self.file_menu.addSeparator()
            self.file_menu.addAction(self.calibration_files_action)

            self.view_menu.addActions([self.toggle_info_action,
                                       self.toggle_zoom_window])

            # Update TLE label
            tle_text = "latest downloaded"
            if self.tle_file:
                tle_text = os.path.basename(self.tle_file)
            self.tab.settings.updateTLELabel(tle_text)

            self.star_pick_info.setText(self.star_pick_info_text_str)

            # Refresh mode-aware Help content
            self.tab.help.updateHelp()

        else:
            self.mode = 'manualreduction'
            self.skyfit_button.setDisabled(False)
            self.manualreduction_button.setDisabled(True)

            # The pointing indicator and the optical axis cross under it are only relevant in skyfit mode, and
            #   the cross looks like a pick
            if hasattr(self, 'pointing_indicator'):
                self.pointing_indicator.hide()
                self.distortion_center_marker.hide()
                self.distortion_center_marker2.hide()

            self.img_type_flag = 'avepixel'
            self.tab.settings.updateMaxAvePixel()
            self.img_zoom.loadImage(self.mode, self.img_type_flag)
            self.img.loadImage(self.mode, self.img_type_flag)
            self.showFRBox()

            for action in self.file_menu.actions():
                self.file_menu.removeAction(action)

            for action in self.view_menu.actions():
                self.view_menu.removeAction(action)

            self.file_menu.addActions([self.save_reduction_action,
                                       self.save_current_frame_action,
                                       self.load_state_action])
            self.file_menu.addSeparator()
            self.file_menu.addAction(self.calibration_files_action)

            self.view_menu.addActions([self.toggle_info_action,
                                       self.toggle_zoom_window])
            #self.star_pick_info.setText(self.star_pick_info_text_str)

            self.updateLeftLabels()
            # self.show_zoom_window = False
            # self.zoom_window.hide()

            self.resetStarPick()
            self.img_frame.setMouseEnabled(True, True)
            self.star_pick_info.hide()
            self.star_pick_mode = False
            self.cursor.hide()
            self.cursor2.hide()
            self.tab.onManualReduction()

            # Refresh mode-aware Help content
            self.tab.help.updateHelp()

            self.pick_marker.show()
            self.pick_marker2.show()
            self.great_circle_line.show()
            self.region.show()
            if hasattr(self, "region_zoom"):
                self.region_zoom.show()

            # Update the great circle
            self.updateGreatCircle()

        # The mode change shows the overlays of the mode and reloads the image. If the Mask tab stays open, apply
        #   its entering logic again (hide the picks and the fit overlays, show the flat if it is the background)
        if (not first_time) and self.isMaskTabCurrent():
            self.onTabChanged(-1, self.tab.indexOf(self.tab.mask))

        # The navigation slider moves through the images in SkyFit, and through the frames in manual reduction
        self.updateImageNavigationDisplay()

        # Check the panning lock again, now that the tabs of the new mode decide which tab is open
        self.updatePanningEnabled()


    def resetSaturationMask(self):
        """ Make an empty saturation mask with the size of the loaded images. It has to be done before an image of
            another size is shown, as the mask is filled when the image is set. """

        maxpixel = self.img_handle.loadChunk().maxpixel
        self.saturation_mask_img = np.zeros(maxpixel.T.shape + (4,), dtype='uint8')
        self.saturation_mask.setImage(self.saturation_mask_img)


    def updateViewLimits(self):
        """ Limit the panning to the size of the shown image, along the axis which fills the window. """

        img_width, img_height = self.img.data.shape[:2]
        if img_height/img_width < self.img_frame.height()/self.img_frame.width():
            self.img_frame.setLimits(xMin=0, xMax=img_width, yMin=None, yMax=None)
        else:
            self.img_frame.setLimits(xMin=None, xMax=None, yMin=0, yMax=img_height)


    def changeStation(self, dir_path=None, config_override=None):
        """
        Load a new station folder and reload everything. If dir_path is None, a folder picker is shown.
        Returns True on success, False on cancellation or failure.

        Arguments:
            dir_path: [str] Path to data folder or file. If a file, uses its parent directory, except for a
                night archive (*.tar.bz2), which is extracted into a temporary folder.
            config_override: [str or list] Config path override, passed to loadConfigFromDirectory.
        """
        if dir_path is None:
            dir_path = str(QtWidgets.QFileDialog.getExistingDirectory(self, "Select new station folder",
                                                                      self.dir_path,
                                                                      QtWidgets.QFileDialog.Option.ShowDirsOnly))

        if not dir_path:
            return False

        # Extract an archive and go on with its folder
        if isNightArchive(dir_path):
            dir_path = self.openArchive(dir_path)
            if dir_path is None:
                return False

        # If a file path was given, use the parent directory
        if os.path.isfile(dir_path):
            dir_path = os.path.dirname(dir_path)

        # Load the config of the new station without touching the current one yet - use the override if
        #   provided, otherwise auto-detect it from the dir
        try:
            if config_override is not None:
                new_config = cr.loadConfigFromDirectory(config_override, dir_path)
            else:
                new_config = cr.loadConfigFromDirectory('.', dir_path)

        except Exception as e:
            import traceback
            traceback.print_exc()
            qmessagebox(title="Change Station Failed",
                         message="Could not load the config from:\n{}\n\nError: {}".format(dir_path, repr(e)),
                         message_type="error")
            return False

        # Ask for the platepar before anything is changed, so cancelling leaves the current station
        #   fully loaded
        platepar_path = self._findPlatepar(dir_path, platepar_name=new_config.platepar_name)

        if platepar_path is None:
            return False

        prev_input_path = self.input_path
        prev_dir_path = self.dir_path
        prev_config = self.config
        prev_img_handle = self.img_handle if self.hasData() else None
        prev_frame_times_path = getattr(self, 'frame_times_path', None)
        prev_beginning_time = getattr(self, 'beginning_time', None)
        prev_camera_fps = getattr(self, 'camera_fps', None)
        prev_station_state = self._stationStateSnapshot()
        handles_switched = False
        mask_cleared = False

        try:
            self.input_path = dir_path
            self.dir_path = dir_path

            # A file with the times of the frames and a given beginning time belong to the previous input (if there
            #   was one)
            if prev_img_handle is not None:
                self.frame_times_path = None
                self.beginning_time = None

            self.config = new_config

            # The frame rate of the camera of the new station
            self.camera_fps = self.config.fps

            # Force the CV2 backend
            self.config.media_backend = 'cv2'

            # Forget the calibration state that belonged to the previous station
            self._resetStationState()

            # Update original catalog file and band ratios for the new station
            self._original_catalog_file = self.config.star_catalog_file
            self._original_band_ratios = self.config.star_catalog_band_ratios

            self.detectInputType(use_fr_files=self.use_fr_files, beginning_time=self.beginning_time)

            if self.img_handle is None:
                raise RuntimeError("No loadable image data found in the selected folder.")

            # Recreate saturation mask with new image dimensions
            self.resetSaturationMask()

            # Update ImageItems with new handle before loading platepar (which triggers drawing)
            self.img.changeHandle(self.img_handle)
            self.img_zoom.changeHandle(self.img_handle)
            handles_switched = True
            if not self.tab.hist.auto_levels:
                self.tab.hist.setLevels(0, 2**(8*self.img.data.itemsize) - 1)

            # Sync both image items to the histogram levels (setImage assigns each item independent
            #   min/max levels, and an unchanged histogram won't re-emit them)
            self.img.setLevels(self.tab.hist.getLevels())
            self.img_zoom.setLevels(self.tab.hist.getLevels())

            # Now that the new image dimensions are available, load this station's mask (or clear a
            #   previous station's mask if this one has none), then render the overlay
            mask_cleared = True
            self.initMaskFromFile()
            self.updateMaskOverlayImage()

            self.catalog_stars = self.loadCatalogStars(self.config.catalog_mag_limit)
            self.cat_lim_mag = self.config.catalog_mag_limit
            self.loadCalstars()

            # Load the chosen platepar, or a blank one
            if platepar_path:
                self.loadPlatepar(update=True, platepar_file=platepar_path)
            else:
                self.loadPlatepar(update=True, platepar_file='')
            self.platepar_modified = False

            # Update catalog combo box selection
            self.tab.settings.populateCatalogList()

            # Update view limits based on actual image dimensions
            self.updateViewLimits()

            self.img_frame.autoRange(padding=0)

            self.paired_stars = PairedStars()
            self.updatePairedStars()
            self.pick_list = {}
            self.fragment_picks = {}
            self.tab.annotations.selectFragment(0)
            self.residuals = None
            self.updateFitResiduals()
            self.updatePicks()
            self.updateGreatCircle()
            self.drawPhotometryColoring()
            self.photometry()

            self.updateStars()
            self.updateDistortion()
            self.updateLeftLabels()
            self.updateImageNavigationDisplay()
            self.tab.debruijn.updateTable()
            self.initStarDetectionOverrides()
            self.updateFindBestFrameButton()

            # Populate menus with mode-specific actions (including F1 shortcut)
            self.changeMode(self.mode)

            # Offer the new station's flat.bmp as the mask editing background
            self.checkAndSetupFlatForMask()

            # Load UWO flat/dark if applicable
            if self.usingUWOData():
                flat_file, self.flat_struct = self.loadFlat()
                if flat_file:
                    self.flat_source_path = flat_file
                dark_file, self.dark = self.loadDark()
                if dark_file:
                    self.dark_source_path = dark_file

                self.activateWindow()

                if self.flatbiassub and (self.flat_struct is not None):
                    self.flat_struct.applyDark(self.dark)
                    self.img.flat_struct = self.flat_struct
                    self.img_zoom.flat_struct = self.flat_struct

                self.img.dark = self.dark
                self.img_zoom.dark = self.dark
                self.img_zoom.flat_struct = self.flat_struct
                self.img.flat_struct = self.flat_struct
                self.img_zoom.reloadImage()
                self.img.reloadImage()

            return True

        except Exception as e:
            import traceback
            traceback.print_exc()
            self.input_path = prev_input_path
            self.dir_path = prev_dir_path
            self.config = prev_config
            self.frame_times_path = prev_frame_times_path
            self.beginning_time = prev_beginning_time
            self.camera_fps = prev_camera_fps
            if prev_img_handle is not None:
                self.img_handle = prev_img_handle

            # Put back the calibration state of the current station, which was reset for the new one
            self._restoreStationState(prev_station_state)

            # Restore the saturation overlay before reloading the previous image handle, because
            #   changeHandle() reloads the image immediately and indexes saturation_mask with its shape
            if hasattr(self, 'saturation_mask_img') and (self.saturation_mask_img is not None):
                if getattr(self, 'saturation_mask', None) is not None:
                    self.saturation_mask.setImage(self.saturation_mask_img)

            if handles_switched and (prev_img_handle is not None):
                self.img.changeHandle(prev_img_handle)
                self.img_zoom.changeHandle(prev_img_handle)

            if mask_cleared:
                self.updateMaskOverlayImage()

            qmessagebox(title="Change Station Failed",
                         message="Could not load station from:\n{}\n\nError: {}".format(dir_path, repr(e)),
                         message_type="error")
            return False


    # Attributes reset by _resetStationState, and restored by changeStation if the new station fails
    STATION_STATE_ATTRIBUTES = (
        'catalog_lm_tuned', 'tuned_cat_lim_mag', 'star_detection_override_enabled',
        'star_detection_override_data', 'star_detection_override_settings', 'calstars_star_fit_settings',
        'calstars_snr_info', 'star_detection_override_snr_version', '_redetection_noise_cache',
        'star_detection_marked', 'star_detection_removed', 'star_detection_marked_data',
        'first_platepar_fit',
        'flat_struct', 'flat_source_path', 'dark', 'dark_source_path',
        'flat_image_data', 'mask_use_flat_background', 'mask_source_path',
        'astrometry_solution_info', 'unsuitable_stars'
    )

    # Additional per-station attributes mutated later in changeStation and restored on failure
    STATION_ROLLBACK_ATTRIBUTES = (
        '_original_catalog_file', '_original_band_ratios', 'saturation_mask_img',
        'mask', 'mask_polygons', 'mask_current_polygon', 'mask_paint_layer',
        'mask_brush_stroke_history', 'mask_brush_redo_history', 'startup_mask',
        'catalog_stars', 'cat_lim_mag', 'calstars',
        'platepar', 'platepar_file', 'platepar_fmt', 'platepar_modified',
        'paired_stars', 'pick_list', 'fragment_picks', 'residuals'
    )


    def _stationStateSnapshot(self):
        """ Snapshot the per-station state that changeStation resets or replaces.

        Return:
            snapshot: [dict] Attribute values (missing attributes are omitted), and the flat and dark of
                the image items.
        """

        all_attrs = self.STATION_STATE_ATTRIBUTES + self.STATION_ROLLBACK_ATTRIBUTES
        snapshot = {k: getattr(self, k) for k in all_attrs if hasattr(self, k)}

        snapshot['_image_items'] = [
            (item, item.flat_struct, item.dark)
            for item in (getattr(self, 'img', None), getattr(self, 'img_zoom', None))
            if item is not None
        ]

        if hasattr(self, 'tab') and hasattr(self.tab, 'mask'):
            snapshot['_mask_unsaved'] = getattr(self.tab.mask, 'unsaved', False)

        return snapshot


    def _restoreStationState(self, snapshot):
        """ Restore the per-station state from a _stationStateSnapshot snapshot.

        Arguments:
            snapshot: [dict] The snapshot.
        """

        for k in self.STATION_STATE_ATTRIBUTES + self.STATION_ROLLBACK_ATTRIBUTES:
            if k in snapshot:
                setattr(self, k, snapshot[k])
            elif hasattr(self, k):
                delattr(self, k)

        for item, flat_struct, dark in snapshot.get('_image_items', []):
            item.flat_struct = flat_struct
            item.dark = dark

        if hasattr(self, 'tab') and hasattr(self.tab, 'star_detection'):
            self.tab.star_detection.use_override_checkbox.setChecked(self.star_detection_override_enabled)
            self.tab.star_detection.updateStatus(self.star_detection_override_enabled)

        if hasattr(self, 'tab') and hasattr(self.tab, 'mask'):
            if '_mask_unsaved' in snapshot:
                self.tab.mask.setUnsaved(snapshot['_mask_unsaved'])
            if hasattr(self.tab.mask, 'setUndoEnabled'):
                self.tab.mask.setUndoEnabled(bool(getattr(self, 'mask_brush_stroke_history', [])))


    def _resetStationState(self):
        """ Reset the state that belongs to the loaded station before another station is loaded.

            Covers the tuned catalog LM, star detection overrides and their gamma, the first-fit flag,
            flat and dark with their sources, the mask editing flat and mask source path, cached
            astrometry.net solution info, and unsuitable stars. Picks, pairs, mask, catalog, and platepar
            are replaced by changeStation itself.
        """

        # Catalog LM found by the tuner of the previous station
        self.catalog_lm_tuned = False
        if hasattr(self, 'tuned_cat_lim_mag'):
            del self.tuned_cat_lim_mag

        # Star detection overrides (re-detected stars per FF file and the settings they were made with), and the
        #   settings of the CALSTARS stars (set again when the CALSTARS of the new station are loaded)
        self.star_detection_override_enabled = False
        self.star_detection_override_data = {}
        self.star_detection_override_settings = {}
        self.star_detection_override_snr_version = {}
        self._redetection_noise_cache = {}
        self.calstars_star_fit_settings = None
        self.calstars_snr_info = None

        # The stars marked and the detections removed by the user
        self.star_detection_marked = {}
        self.star_detection_removed = {}
        self.star_detection_marked_data = {}

        # The noise measured on the images of the previous station for the limiting magnitude and the photometry
        self._lm_noise_factor_cache = None
        if hasattr(self, 'tab') and hasattr(self.tab, 'star_detection'):
            self.tab.star_detection.use_override_checkbox.setChecked(False)
            self.tab.star_detection.mark_stars_checkbox.setChecked(False)
            self.tab.star_detection.updateStatus(False)

        # The first fit on the new station has to start from scratch
        self.first_platepar_fit = True

        # Flat and dark of the previous station
        self.flat_struct = None
        self.flat_source_path = None
        self.dark = None
        self.dark_source_path = None
        for img_item in (getattr(self, 'img', None), getattr(self, 'img_zoom', None)):
            if img_item is not None:
                img_item.flat_struct = None
                img_item.dark = None

        # Flat used as the mask editing background and previous mask source path
        self.flat_image_data = None
        self.mask_use_flat_background = False
        self.mask_source_path = None
        if hasattr(self, 'tab') and hasattr(self.tab, 'mask'):
            self.tab.mask.setUnsaved(False)

        self.astrometry_solution_info = None
        self.unsuitable_stars = PairedStars()

    def onRefractionChanged(self):

        # Update the reference apparent alt/az, as the refraction influences the pointing
        self.platepar.updateRefAltAz()

        self.updateMeasurementRefractionCorrection()

        self.platepar_modified = True
        self.updateStars()
        self.updateLeftLabels()
        self.tab.param_manager.updatePlatepar()


    def onGridChanged(self):

        if self.platepar is None:
            self.celestial_grid.hide()
            return

        # Hide the grid if the FOV is smaller than 5 degrees
        fov_w, fov_h = computeFOVSize(self.platepar)
        if (fov_w < 5) or (fov_h < 5):
            self.celestial_grid.hide()
            return

        if self.grid_visible == 0:
            self.celestial_grid.hide()
        elif self.grid_visible == 1:
            self.celestial_grid.show()
            updateRaDecGrid(self.celestial_grid, self.platepar)
        else:
            self.celestial_grid.show()
            updateAzAltGrid(self.celestial_grid, self.platepar)

    def onScaleChanged(self):
        self.platepar_modified = True
        self.syncRotationWrtHorizon()
        self.updateFitResiduals()
        self.updateStars()
        self.updateLeftLabels()

    def onFitParametersChanged(self):
        self.platepar_modified = True
        self.syncRotationWrtHorizon()
        self.updateDistortion()
        self.updateStars()
        self.updateLeftLabels()

    def onExtinctionChanged(self):
        self.platepar_modified = True
        self.photometry()
        self.updateLeftLabels()
        if self.apparent_mag_corr_enabled:
            self.updateStars()

    def onVignettingChanged(self):
        self.platepar_modified = True
        self.photometry()
        self.updateLeftLabels()
        if self.apparent_mag_corr_enabled:
            self.updateStars()

    def onAzAltChanged(self):
        self.platepar_modified = True
        self.platepar.updateRefRADec(preserve_rotation=True)
        self.updateStars()
        self.updateLeftLabels()

    def onRotChanged(self):
        self.platepar_modified = True
        self.platepar.pos_angle_ref = rotationWrtHorizonToPosAngle(self.platepar,
                                                                   self.platepar.rotation_from_horiz)
        self.updateStars()
        self.updateLeftLabels()

    def syncRotationWrtHorizon(self):
        """ Take the rotation w.r.t. the horizon stored in the platepar, and shown in the Rot horiz box, from the
            plate as it is now. An edit of the distortion or of the scale turns the image w.r.t. the horizon too,
            and the stored value is applied again whenever the pointing is moved with the rotation kept (the jump to
            the next star, WASD, the az/alt boxes, the station location), so a value left from before the edit
            would rotate the plate.
        """

        # Nothing to update without a platepar
        if getattr(self, 'platepar', None) is None:
            return

        # The rotation of the plate as it is now
        self.platepar.rotation_from_horiz = rotationWrtHorizon(self.platepar)

        # Show it in the Rot horiz box, as its arrows step from the value shown (setValue does not emit
        #   valueModified, so the plate is not turned again)
        if hasattr(self, 'tab') and hasattr(self.tab, 'param_manager'):
            self.tab.param_manager.rotation_from_horiz.setValue(self.platepar.rotation_from_horiz)

    def onFrameResize(self):
        """ What happens when the window is resized. """

        self.star_pick_info.setPos(0, self.img_frame.height() - 50)
        self.wmpl_legend.setPos(self.img_frame.width(), 0)

        if self.config.height/self.config.width < self.img_frame.height()/self.img_frame.width():
            self.img_frame.setLimits(xMin=0,
                                     xMax=self.config.width,
                                     yMin=None,
                                     yMax=None)
        else:
            self.img_frame.setLimits(xMin=None,
                                     xMax=None,
                                     yMin=0,
                                     yMax=self.config.height)

        # The geo point markers are sized relative to the displayed image, so they have to be rescaled
        self.updateGeoMarkerSize()

    def mouseOverStatus(self, x, y):
        """ Format the status message which will be printed in the status bar below the plot.

        Arguments:
            x: [float] Plot X coordinate.
            y: [float] Plot Y coordinate.

        Return:
            [str]: formatted output string to be written in the status bar
        """

        # Early return with just coordinates if no data loaded
        if not self.hasData():
            return "x={:7.2f}  y={:7.2f}".format(x, y)

        # Write image X, Y coordinates and image intensity
        if 0 <= x <= self.img.data.shape[0] - 1 and 0 <= y <= self.img.data.shape[1] - 1:
            status_str = "x={:7.2f}  y={:7.2f}  Intens={:5d}".format(x, y, self.img.data[int(x), int(y)])
        else:
            status_str = "x={:7.2f}  y={:7.2f}  Intens=--".format(x, y)

        # Add coordinate info if platepar is present
        if self.platepar is not None:

            # Get the current frame time
            time_data = [self.img.img_handle.currentTime()]

            # Use a modified platepar if ground points are being picked
            pp_tmp = copy.deepcopy(self.platepar)
            if self.meas_ground_points:
                pp_tmp.switchToGroundPicks()

            # Compute RA, dec
            jd, ra, dec, _ = xyToRaDecPP(time_data, [x], [y], [1], pp_tmp, extinction_correction=False)

            # Compute alt, az
            azim, alt = trueRaDec2ApparentAltAz(ra[0], dec[0], jd[0], pp_tmp.lat, pp_tmp.lon, \
                                                pp_tmp.refraction, \
                                                refraction_scale=refractionScale(pp_tmp.elev))


            # If ground points are measured, change the text for alt/az
            if self.meas_ground_points:
                status_str += ",  Azim={:6.2f} Alt={:6.2f} (GROUND)".format(azim, alt)
            else:
                status_str += ",  Azim={:6.2f} Alt={:6.2f} (date)".format(azim, alt)


            # Add RA/Dec info
            status_str += ", RA={:6.2f} Dec={:+6.2f} (J2000)".format(ra[0], dec[0])

            # Show mode for debugging purposes

            if self.star_pick_mode and not self.autopan_mode:
                pass
            elif self.star_pick_mode and self.autopan_mode:
                status_str += ", Auto pan"

            if self.max_pixels_between_matched_stars != np.inf:
                percentage_complete = min([100,100*(len(self.paired_stars)+len(self.unsuitable_stars))/
                                                                len(self.catalog_x_filtered)])

                if self.max_pixels_between_matched_stars != 0:
                    status_str += ", max gap {:.0f}px".format(self.max_pixels_between_matched_stars)

                status_str += " good:{} bad:{} progress {:.0f}%".format(
                    len(self.paired_stars), len(self.unsuitable_stars), percentage_complete)

        return status_str


    def zoom(self):
        """ Update the zoom window to zoom on the correct position """
        self.zoom_window.autoRange()
        # zoom_scale = 0.1
        # self.zoom_window.scaleBy(zoom_scale, QPoint(*self.mouse))
        self.zoom_window.setXRange(self.mouse_x - 20, self.mouse_x + 20)
        self.zoom_window.setYRange(self.mouse_y - 20, self.mouse_y + 20)

    def updateBottomLabel(self):
        """ Update bottom label with current mouse position """
        self.status_bar.showMessage(self.mouseOverStatus(self.mouse_x, self.mouse_y))

    def updateFileManagerButton(self):
        """Update the File Manager button style — amber when anything is unsaved."""
        unsaved = False
        if self.hasData():
            if self.platepar_modified:
                unsaved = True
            elif self.isConfigModified():
                unsaved = True
            elif hasattr(self, 'tab') and hasattr(self.tab, 'mask') and self.tab.mask.unsaved:
                unsaved = True

        if unsaved:
            self.file_manager_button.setStyleSheet(
                "QPushButton { background-color: #e65100; color: white; font-weight: bold;"
                " border: 1px solid #bf360c; padding: 3px 8px; border-radius: 3px; }"
            )
        else:
            self.file_manager_button.setStyleSheet("")

    def updateLeftLabels(self):
        """ Update the two labels on the left with their information """

        if not self.hasData():
            return

        # Refresh the optical-axis pointing indicator (zenith arrow, elevation, WASD step size). This
        # is the common path for the pan (WASD), rotation (Q/E), scale and step-size (+/-) keys.
        self.updatePointingIndicator()

        # Sky fit
        if self.mode == 'skyfit':
            ra_centre, dec_centre = self.computeCentreRADec()

            # Show text on image with platepar parameters
            text_str = "Station: {:s} \n".format(self.platepar.station_code)
            text_str += self.img_handle.name() + '\n\n'
            text_str += self.img_type_flag + '\n'
            text_str += u'Ref Az   = {:.3f}\N{DEGREE SIGN}\n'.format(self.platepar.az_centre)
            text_str += u'Ref Alt  = {:.3f}\N{DEGREE SIGN}\n'.format(self.platepar.alt_centre)
            text_str += u'Rot horiz = {:.3f}\N{DEGREE SIGN}\n'.format(rotationWrtHorizon(self.platepar))
            text_str += u'Rot eq    = {:.3f}\N{DEGREE SIGN}\n'.format(rotationWrtStandard(self.platepar))
            # text_str += 'Ref RA  = {:.3f}\n'.format(self.platepar.RA_d)
            # text_str += 'Ref Dec = {:.3f}\n'.format(self.platepar.dec_d)
            text_str += "Pix scale = {:.3f}'/px\n".format(60/self.platepar.F_scale)
            text_str += 'Lim mag   = {:.1f}\n'.format(self.cat_lim_mag)
            text_str += 'Increment = {:.2f}\n'.format(self.key_increment)
            text_str += 'Img Gamma = {:.2f}\n'.format(self.img.gamma)
            text_str += 'Camera Gamma = {:.2f}\n'.format(self.config.gamma)
            text_str += "Refraction corr = {:s}\n".format(str(self.platepar.refraction))
            text_str += "Distortion type = {:s}\n".format(
                self.platepar.distortion_type)

            # Add aspect info if the radial distortion is used
            if not self.platepar.distortion_type.startswith("poly"):
                text_str += "Equal aspect    = {:s}\n".format(str(self.platepar.equal_aspect))

            text_str += "Extinction Scale = {:.2f}\n".format(self.platepar.extinction_scale)
            text_str += '\n'
            sign, hh, mm, ss = decimalDegreesToSexHours(ra_centre)
            if sign < 0:
                sign_str = '-'
            else:
                sign_str = ' '
            text_str += 'RA centre  = {:s}{:02d}h {:02d}m {:05.2f}s\n'.format(sign_str, hh, mm, ss)
            text_str += u'Dec centre = {:.3f}\N{DEGREE SIGN}\n'.format(dec_centre)
            text_str += 'FOV = {:.2f}x{:.2f}\N{DEGREE SIGN}'.format(*computeFOVSize(self.platepar))

        # Manual reduction
        else:
            text_str = "Station: {:s} \n".format(self.platepar.station_code)
            text_str += self.img_handle.name() + '\n\n'
            text_str += self.img_type_flag + '\n'
            text_str += "Time  = {:s}\n".format(
                self.img_handle.currentFrameTime(dt_obj=True).strftime("%Y/%m/%d %H:%M:%S.%f")[:-3])
            text_str += 'Frame = {:d}\n'.format(self.img.getFrame())

            # Show the fragment being picked, and the annotations of its pick on this frame
            fragment_id = self.selectedFragment()
            pick = self.getCurrentPick(fragment_id) or {}
            notes = ['flare']*pick.get('flare', False) + ['not used']*(not pick.get('trajectory_use', True))
            text_str += 'Fragment = {:s}'.format(str(fragment_id) if fragment_id else 'Main')
            text_str += ' ({:s})\n'.format(', '.join(notes)) if notes else '\n'

            if self.img_handle.input_type == "ff":
                if self.use_fr_files:
                    text_str += 'Line = {:d}\n'.format(self.img_handle.current_line)
            text_str += 'Image gamma = {:.2f}\n'.format(self.img.gamma)
            text_str += 'Camera gamma = {:.2f}\n'.format(self.config.gamma)
            text_str += 'Refraction = {:s}'.format(str(self.platepar.refraction))

        # F1 is the key people press when they want the shortcut list, but it only toggles this
        # panel - the list itself lives in the Help tab, so say where it is
        text_str += "\n\nSHIFT+F1 Help   {:s}+/ Shortcuts".format(self.ctrl_label)

        # Only update the text; visibility of the top-left panel is controlled by F1 (toggleInfo)
        self.label1.setText(text_str)

        # Update window title with current image name
        mode_label = "SkyFit" if self.mode == 'skyfit' else "ManualReduction"
        self.setWindowTitle("{} - {}".format(mode_label, self.img_handle.name()))

        # Update satellite marker position
        self.updateSatelliteMarker()

        # Refresh File Manager button glow
        self.updateFileManagerButton()


    def updateStars(self, only_update_catalog=False):
        """ Updates only the stars, including catalog stars, calstars and paired stars.

        Keyword arguments:
            only_update_catalog: [bool] If True, only the catalog stars will be updated. (default: False)

        """

        if not self.hasData():
            return

        if not only_update_catalog:

            # Draw stars that were paired in picking mode
            self.updatePairedStars()
            self.onGridChanged()  # for ease of use

            # Draw stars detected on this image
            if self.draw_calstars:
                self.updateCalstars()

            # Update constellation lines
            if self.show_constellations:
                self.updateConstellations()
            elif self.constellation_lines_bg.isVisible():
                self.constellation_lines_bg.hide()
                self.constellation_lines_fg.hide()

            # Update solar system bodies (planets, Moon, Sun)
            self.updatePlanets()


        # If in skyfit mode, take the time of the chunk
        # If in manual reduction mode, take the time of the current frame
        if self.mode == 'skyfit':
            ff_jd = date2JD(*self.img_handle.currentTime())
        else:
            ff_jd = date2JD(*self.img_handle.currentFrameTime())

        # Update the geo points
        if self.geo_points_obj is not None:

            # Compute RA/Dec of geo points
            self.geo_points_obj.update(self.platepar, ff_jd)

            # RA, dec, and fake magnitude of geo points. The plate coordinates are used because every
            #   consumer below compares them through the plate's own projection, which must not refract
            #   the ground points.
            self.geo_points = np.c_[self.geo_points_obj.ra_plate_data, \
                self.geo_points_obj.dec_plate_data, np.ones_like(self.geo_points_obj.ra_plate_data)]

            # Compute image coordinates of geo points (the refraction the plate applies was already taken
            #   out of the plate coordinates, so the points land where the camera sees them)
            self.geo_x, self.geo_y, _ = getCatalogStarsImagePositions(self.geo_points, ff_jd, self.platepar)

            geo_xy = np.c_[self.geo_x, self.geo_y]

            # Get indices of points inside the fov
            filtered_indices, _ = self.filterCatalogStarsInsideFOV(self.geo_points, \
                remove_under_horizon=False, sort_declination=True)

            # Create a mask to filter out all points outside the image and the FOV
            filter_indices_mask = np.zeros(len(geo_xy), dtype=bool)
            filter_indices_mask[filtered_indices] = True
            filtered_indices_all = filter_indices_mask & (geo_xy[:, 0] > 0) \
                                                    & (geo_xy[:, 0] < self.platepar.X_res) \
                                                    & (geo_xy[:, 1] > 0) \
                                                    & (geo_xy[:, 1] < self.platepar.Y_res)

            self.geo_filtered_indices = filtered_indices_all


            # Hold a list of geo points (equatorial coordinates) which are visible inside the FOV (with a
            #   fake magnitude)
            geo_xy = geo_xy[self.geo_filtered_indices]
            self.geo_x_filtered, self.geo_y_filtered = geo_xy.T

            # Plot geo points
            if self.catalog_stars_visible:

                # The marker size is scaled with the frame size so that the markers look the same
                #   regardless of the screen resolution and the display scaling
                self.geo_markers.setData(x=self.geo_x_filtered + 0.5, y=self.geo_y_filtered + 0.5, \
                    size=self.geoMarkerSize())
                self.geo_markers2.setData(x=self.geo_x_filtered + 0.5, y=self.geo_y_filtered + 0.5, \
                    size=self.geoMarkerSizeZoom())

        # Update the WMPL solutions
        self.drawWMPLSolutions()


        ### Draw catalog stars on the image using the current platepar ###
        ######################################################################################################

        # Get positions of catalog stars on the image
        self.catalog_x, self.catalog_y, catalog_mag = getCatalogStarsImagePositions(self.catalog_stars, \
                                                                                    ff_jd, self.platepar)

        # Apply apparent magnitude correction if enabled
        if self.apparent_mag_corr_enabled:
            # Extinction: makes stars near horizon dimmer
            ra_catalog = self.catalog_stars[:, 0]
            dec_catalog = self.catalog_stars[:, 1]
            catalog_mag = extinctionCorrectionTrueToApparent(
                catalog_mag, ra_catalog, dec_catalog, ff_jd, self.platepar
            )

            # Vignetting: makes stars near image edges dimmer
            vignetting_coeff = self.platepar.vignetting_coeff
            if vignetting_coeff is not None and vignetting_coeff != 0.0:
                radius = np.hypot(
                    self.catalog_x - self.platepar.X_res / 2.0,
                    self.catalog_y - self.platepar.Y_res / 2.0
                )
                cos_vr = np.clip(np.cos(vignetting_coeff * radius), 1e-6, 1.0)
                catalog_mag = catalog_mag - 10.0 * np.log10(cos_vr)

        cat_stars_xy = np.c_[self.catalog_x, self.catalog_y, catalog_mag]

        ### Take only those stars inside the FOV  and image ###

        # Get indices of stars inside the fov
        filtered_indices, _ = self.filterCatalogStarsInsideFOV(self.catalog_stars)

        # Create a mask to filter out all stars outside the image and the FOV
        filter_indices_mask = np.zeros(len(cat_stars_xy), dtype=bool)
        filter_indices_mask[filtered_indices] = True
        filtered_indices_all = filter_indices_mask & (cat_stars_xy[:, 0] > 0) \
                                                & (cat_stars_xy[:, 0] < self.platepar.X_res) \
                                                & (cat_stars_xy[:, 1] > 0) \
                                                & (cat_stars_xy[:, 1] < self.platepar.Y_res)

        # Filter by corrected apparent magnitude if correction is enabled
        if self.apparent_mag_corr_enabled:
            filtered_indices_all = filtered_indices_all & (cat_stars_xy[:, 2] <= self.cat_lim_mag)

        # Filter out catalog image stars
        cat_stars_xy_unmasked = cat_stars_xy[filtered_indices_all]

        # Track original catalog indices for precomputed HTML lookup
        original_indices_unmasked = np.where(filtered_indices_all)[0]

        # Create a filtered catalog
        self.catalog_stars_filtered_unmasked = self.catalog_stars[filtered_indices_all]

        # Filter spectral type
        if hasattr(self, 'catalog_stars_spectral_type') and (self.catalog_stars_spectral_type is not None):
            spectral_type_unmasked = self.catalog_stars_spectral_type[filtered_indices_all]
        else:
            spectral_type_unmasked = None

        # Filter star names
        if hasattr(self, 'catalog_stars_preferred_names') and (self.catalog_stars_preferred_names is not None):
            star_names_unmasked = self.catalog_stars_preferred_names[filtered_indices_all]
        else:
            star_names_unmasked = None

        # Filter common names
        if hasattr(self, 'catalog_stars_common_names') and (self.catalog_stars_common_names is not None):
            common_names_unmasked = self.catalog_stars_common_names[filtered_indices_all]
        else:
            common_names_unmasked = None


        if (self.mask is None) or (not hasattr(self.mask, 'img')):
            cat_stars_xy, self.catalog_stars_filtered = [], []
            self.catalog_stars_spectral_type_filtered = []
            self.catalog_stars_preferred_names_filtered = []
            self.catalog_stars_common_names_filtered = []
            self._filtered_original_indices = []

            # Prepare iterators
            if spectral_type_unmasked is None:
                spectral_type_unmasked = [None]*len(cat_stars_xy_unmasked)

            if star_names_unmasked is None:
                star_names_unmasked = [None]*len(cat_stars_xy_unmasked)

            if common_names_unmasked is None:
                common_names_unmasked = [None]*len(cat_stars_xy_unmasked)

            iterator = zip(original_indices_unmasked, cat_stars_xy_unmasked, self.catalog_stars_filtered_unmasked, spectral_type_unmasked, star_names_unmasked, common_names_unmasked)

            for orig_idx, star_xy, star_radec, star_spec, star_name, common_name in iterator:
                cat_stars_xy.append(star_xy)
                self.catalog_stars_filtered.append(star_radec)
                self.catalog_stars_spectral_type_filtered.append(star_spec)
                self.catalog_stars_preferred_names_filtered.append(star_name)
                self.catalog_stars_common_names_filtered.append(common_name)
                self._filtered_original_indices.append(orig_idx)

        else:

            cat_stars_xy, self.catalog_stars_filtered = [], []
            self.catalog_stars_spectral_type_filtered = []
            self.catalog_stars_preferred_names_filtered = []
            self.catalog_stars_common_names_filtered = []
            self._filtered_original_indices = []

            # Prepare iterators
            if spectral_type_unmasked is None:
                spectral_type_unmasked = [None]*len(cat_stars_xy_unmasked)

            if star_names_unmasked is None:
                star_names_unmasked = [None]*len(cat_stars_xy_unmasked)

            if common_names_unmasked is None:
                common_names_unmasked = [None]*len(cat_stars_xy_unmasked)

            iterator = zip(original_indices_unmasked, cat_stars_xy_unmasked, self.catalog_stars_filtered_unmasked, spectral_type_unmasked, star_names_unmasked, common_names_unmasked)


            for orig_idx, star_xy, star_radec, star_spec, star_name, common_name in iterator:

                # Make sure that the dimensions of the mask match the image dimensions
                if self.mask.checkResolution(self.platepar.X_res, self.platepar.Y_res):

                    # Check if the star is inside the mask
                    if self.mask.img[int(star_xy[1]), int(star_xy[0])] != 0:
                        cat_stars_xy.append(star_xy)
                        self.catalog_stars_filtered.append(star_radec)
                        self.catalog_stars_spectral_type_filtered.append(star_spec)
                        self.catalog_stars_preferred_names_filtered.append(star_name)
                        self.catalog_stars_common_names_filtered.append(common_name)
                        self._filtered_original_indices.append(orig_idx)

                # If the mask dimensions don't match the image dimensions, ignore the mask
                else:
                    cat_stars_xy.append(star_xy)
                    self.catalog_stars_filtered.append(star_radec)
                    self.catalog_stars_spectral_type_filtered.append(star_spec)
                    self.catalog_stars_preferred_names_filtered.append(star_name)
                    self.catalog_stars_common_names_filtered.append(common_name)
                    self._filtered_original_indices.append(orig_idx)

        # Convert to an array in any case
        cat_stars_xy = np.array(cat_stars_xy)

        # Create a list of filtered catalog image coordinates
        if len(cat_stars_xy):
            self.catalog_x_filtered, self.catalog_y_filtered, catalog_mag_filtered = cat_stars_xy.T
        else:
            self.catalog_x_filtered, self.catalog_y_filtered, catalog_mag_filtered = [], [], []

        # Show stars on the image
        if self.catalog_stars_visible:

            # Only show if there are any stars to show
            if len(catalog_mag_filtered):

                cat_mag_faintest = np.max(catalog_mag_filtered)

                # Plot catalog stars
                self.catalog_marker_size = ((4.0 + (cat_mag_faintest - catalog_mag_filtered))/2.0)**(2*2.512*0.5)

                self.cat_star_markers.setData(x=self.catalog_x_filtered + 0.5, \
                    y=self.catalog_y_filtered + 0.5, size=self.catalog_marker_size)
                self.cat_star_markers2.setData(x=self.catalog_x_filtered + 0.5, \
                    y=self.catalog_y_filtered + 0.5, size=self.catalog_marker_size)
                
                # Plot spectral type text and/or star names
                self.spectral_type_text_list.clear()

                # Pre-set visibility so items added will inherit correct state
                should_show = self.catalog_stars_visible and (self.show_spectral_type or self.show_star_names)
                self.spectral_type_text_list.setVisible(should_show)

                # Check if we have any data to render
                has_spectral_data = hasattr(self, 'catalog_stars_spectral_type_filtered') and \
                                    (self.catalog_stars_spectral_type_filtered is not None) and \
                                    len(self.catalog_stars_spectral_type_filtered) > 0
                has_name_data = hasattr(self, 'catalog_stars_preferred_names_filtered') and \
                                (self.catalog_stars_preferred_names_filtered is not None) and \
                                len(self.catalog_stars_preferred_names_filtered) > 0

                # Check if we should render anything
                if (self.show_spectral_type or self.show_star_names) and \
                   (has_spectral_data or has_name_data):

                    # Determine the number of stars to iterate over
                    n_stars = len(self.catalog_x_filtered)

                    # Prepare iterators - use data if available, otherwise None placeholders
                    if has_spectral_data:
                        iter_spectral = self.catalog_stars_spectral_type_filtered
                    else:
                        iter_spectral = [None] * n_stars

                    if has_name_data:
                        iter_names = self.catalog_stars_preferred_names_filtered
                    else:
                        iter_names = [None] * n_stars

                    if hasattr(self, 'catalog_stars_common_names_filtered') and \
                       (self.catalog_stars_common_names_filtered is not None):
                        iter_common_names = self.catalog_stars_common_names_filtered
                    else:
                        iter_common_names = [None] * n_stars


                    # Sort by brightness (magnitude) so brightest stars get labels first
                    # catalog_stars_filtered has (ra, dec, mag) - lower mag = brighter
                    if len(self.catalog_stars_filtered) > 0:
                        mags = np.array([s[2] for s in self.catalog_stars_filtered])
                        brightness_order = np.argsort(mags)  # Brightest first
                    else:
                        brightness_order = np.arange(n_stars)

                    # Keep track of placed labels using spatial grid for O(1) overlap checking
                    # Grid cell size matches exclusion zone
                    grid_cell_x = 50
                    grid_cell_y = 15
                    placed_labels_grid = {}  # Dict: (grid_x, grid_y) -> list of (x, y)

                    def checkOverlap(x, y):
                        """Check if position overlaps with any placed label. O(1) average."""
                        gx = int(x // grid_cell_x)
                        gy = int(y // grid_cell_y)
                        # Check current cell and adjacent cells
                        for dx in (-1, 0, 1):
                            for dy in (-1, 0, 1):
                                cell = (gx + dx, gy + dy)
                                if cell in placed_labels_grid:
                                    for (px, py) in placed_labels_grid[cell]:
                                        if abs(y - py) < 15 and abs(x - px) < 50:
                                            return True
                        return False

                    def addToGrid(x, y):
                        """Add position to spatial grid."""
                        cell = (int(x // grid_cell_x), int(y // grid_cell_y))
                        if cell not in placed_labels_grid:
                            placed_labels_grid[cell] = []
                        placed_labels_grid[cell].append((x, y))

                    # Check if we have precomputed HTML available
                    has_precomputed_spectral = hasattr(self, '_star_label_html_spectral') and self._star_label_html_spectral
                    has_precomputed_name = hasattr(self, '_star_label_html_name') and self._star_label_html_name
                    has_original_indices = hasattr(self, '_filtered_original_indices') and self._filtered_original_indices

                    # Initialize TextItem cache if not present
                    if not hasattr(self, '_star_label_cache'):
                        self._star_label_cache = {}

                    # Cache key suffix: different display options produce different HTML
                    _cache_key_suffix = (self.show_spectral_type, self.show_star_names)

                    # Iterate in brightness order (brightest first), limited by magnitude
                    for sort_idx in brightness_order:
                        i = sort_idx

                        # Skip stars fainter than the magnitude limit
                        star_mag = mags[i] if i < len(mags) else 99.0
                        if star_mag > self.label_mag_limit:
                            continue
                        spec_type = iter_spectral[i] if iter_spectral else None
                        star_name = iter_names[i] if iter_names else None
                        common_name = iter_common_names[i] if iter_common_names else None

                        html_text = ""
                        has_text = False

                        # Get original catalog index for precomputed HTML lookup
                        orig_idx = self._filtered_original_indices[i] if has_original_indices and i < len(self._filtered_original_indices) else None

                        # Add spectral type - use precomputed HTML if available
                        if self.show_spectral_type:
                            if has_precomputed_spectral and orig_idx is not None and self._star_label_html_spectral[orig_idx]:
                                html_text += self._star_label_html_spectral[orig_idx]
                                has_text = True
                            elif (spec_type is not None) and (len(spec_type) > 0):
                                # Fallback to computing HTML (for catalogs loaded before this change)
                                hex_color = "#90ee90"  # Default light green
                                first_char = spec_type[0].upper()
                                if 'infrared' in spec_type.lower():
                                    hex_color = "#990000"
                                elif first_char == 'O':
                                    hex_color = "#9bb0ff"
                                elif first_char == 'B':
                                    hex_color = "#aabfff"
                                elif first_char == 'A':
                                    hex_color = "#cad7ff"
                                elif first_char == 'F':
                                    hex_color = "#f8f7ff"
                                elif first_char == 'G':
                                    hex_color = "#fff4ea"
                                elif first_char == 'K':
                                    hex_color = "#ffd2a1"
                                elif first_char == 'M':
                                    hex_color = "#ffcc6f"
                                display_type = "IR" if 'infrared' in spec_type.lower() else spec_type
                                html_text += f'<span style="color: {hex_color};">{display_type}</span>'
                                has_text = True

                        # Add star name - use precomputed HTML if available
                        if self.show_star_names:
                            if has_precomputed_name and orig_idx is not None and self._star_label_html_name[orig_idx]:
                                if has_text:
                                    html_text += "<br>"
                                html_text += self._star_label_html_name[orig_idx]
                                has_text = True
                            elif (star_name is not None) and (len(star_name) > 0):
                                if has_text:
                                    html_text += "<br>"
                                url_name = star_name.replace(' ', '+')
                                display_name = common_name if common_name else star_name
                                html_text += f'<a href="https://simbad.cds.unistra.fr/simbad/sim-id?Ident={url_name}" style="color: #dddddd; text-decoration: none;">{display_name}</a>'
                                has_text = True

                        if not has_text:
                            continue

                        # Check for overlap with existing labels using spatial grid
                        curr_x = self.catalog_x_filtered[i]
                        curr_y = self.catalog_y_filtered[i]

                        if checkOverlap(curr_x, curr_y):
                            continue

                        addToGrid(curr_x, curr_y)

                        # Check cache for existing TextItem (keyed by original index + display options)
                        _cache_key = (orig_idx, _cache_key_suffix) if orig_idx is not None else None
                        if _cache_key is not None and _cache_key in self._star_label_cache:
                            # Reuse cached TextItem - just update position
                            text_item = self._star_label_cache[_cache_key]
                            text_item.setPos(self.catalog_x_filtered[i] - 3,
                                             self.catalog_y_filtered[i] + 0.5)
                        else:
                            # Create new TextItem with HTML
                            # Anchor (1.0, 0.5) places text right edge at anchor point
                            # Small offset clears the marker without drifting too much on zoom
                            text_item = TextItem(html=html_text, anchor=(1.0, 0.5))
                            text_item.setAlign(QtCore.Qt.AlignmentFlag.AlignRight)
                            text_item.setPos(self.catalog_x_filtered[i] - 3,
                                             self.catalog_y_filtered[i] + 0.5)
                            # Cache for reuse
                            if _cache_key is not None:
                                self._star_label_cache[_cache_key] = text_item

                        self.spectral_type_text_list.addTextItem(text_item)

            else:
                print('No catalog stars visible!')

        else:
            # Catalog stars not visible - hide the text list
            self.spectral_type_text_list.setVisible(False)


    def updatePlanets(self):
        """ Update the display of solar system bodies (planets, Moon, Sun). """

        if not ASTROPY_AVAILABLE:
            return

        if not self.catalog_stars_visible:
            self.planet_markers.setData(pos=[])
            self.planet_markers2.setData(pos=[])
            self.planet_labels.clear()
            return

        if self.platepar is None:
            return

        # Get observation time
        if self.mode == 'skyfit':
            obs_time = self.img_handle.currentTime()
        else:
            obs_time = self.img_handle.currentFrameTime()

        ff_jd = date2JD(*obs_time)

        # Check if we need to recompute ephemerides (expensive astropy calls)
        # Only recompute when the observation time changes. The directions are in the catalog frame (the
        #   annual aberration taken out), so they are projected and fitted the way catalog stars are
        if self._planet_cache_time != obs_time[:6]:
            self._planet_cache_radec = solarSystemBodiesRaDec(obs_time, self.platepar.lat, self.platepar.lon,
                self.platepar.elev)
            self._planet_cache_time = obs_time[:6]

        # Now compute x/y positions from cached RA/Dec (this is fast and depends on platepar)
        planet_x = []
        planet_y = []
        planet_names = []
        planet_mags = []
        planet_ra = []
        planet_dec = []

        # Get current FOV center coordinates for filtering (apparent coordinates)
        fov_ra, fov_dec = self.computeCentreRADec()

        # Gate bodies on angular distance from the FOV centre, using the same selection radius as the
        # catalog star filtering (subsetCatalog). The projected-bounds check below is NOT a sufficient
        # FOV test on its own: a radial distortion polynomial extrapolated beyond its fit range can fold
        # far-off-sky points back into the image, so a body well outside the FOV would otherwise project
        # in-bounds and pop in and out as the pointing changes.
        fov_radius = getFOVSelectionRadius(self.platepar)

        for display_name, ra_deg, dec_deg, mag in self._planet_cache_radec:
            # Skip bodies outside the FOV selection radius
            ang_sep = np.degrees(angularSeparation(
                np.radians(ra_deg), np.radians(dec_deg),
                np.radians(fov_ra), np.radians(fov_dec)
            ))
            if ang_sep > fov_radius:
                continue

            # Skip bodies below the horizon, with the same -5 deg limit subsetCatalog uses for the stars.
            #   On an all-sky camera the image corners lie off the sky, so the selection radius comes out
            #   close to 180 deg and the gate above lets everything through - the Sun at night would then
            #   be folded into the image by the extrapolated distortion
            _, elev = raDec2AltAz(ra_deg, dec_deg, ff_jd, self.platepar.lat, self.platepar.lon)
            if elev < -5:
                continue

            # Convert RA/Dec to image coordinates
            body_radec = np.array([[ra_deg, dec_deg, mag]])
            x_arr, y_arr, _ = getCatalogStarsImagePositions(body_radec, ff_jd, self.platepar)

            if len(x_arr) > 0:
                x, y = x_arr[0], y_arr[0]

                # Check if within image bounds
                if 0 <= x < self.platepar.X_res and 0 <= y < self.platepar.Y_res:
                    planet_x.append(x)
                    planet_y.append(y)
                    planet_names.append(display_name)
                    planet_mags.append(mag)
                    planet_ra.append(ra_deg)
                    planet_dec.append(dec_deg)

        # Store planet data for potential calibration use
        self.planet_data = list(zip(planet_names, planet_x, planet_y, planet_ra, planet_dec, planet_mags))

        # Update markers
        if planet_x:
            self.planet_markers.setData(x=np.array(planet_x) + 0.5,
                                        y=np.array(planet_y) + 0.5)
            self.planet_markers2.setData(x=np.array(planet_x) + 0.5,
                                         y=np.array(planet_y) + 0.5)

            # Update labels with name and magnitude
            self.planet_labels.clear()
            for i, name in enumerate(planet_names):
                mag_str = "{:+.1f}".format(planet_mags[i])
                label = TextItem("{} ({})".format(name, mag_str), color=(255, 200, 0), anchor=(1.0, 0.5))
                label.setPos(planet_x[i] - 15, planet_y[i] + 0.5)
                self.planet_labels.addTextItem(label)
        else:
            self.planet_markers.setData(pos=[])
            self.planet_markers2.setData(pos=[])
            self.planet_labels.clear()


    def updatePairedStars(self):
        """ Draws the stars that were picked for calibration as well as draw the residuals and star magnitude.
        """
        if len(self.paired_stars) > 0:
            self.sel_cat_star_markers.setData(pos=self.paired_stars.imageCoords(draw=True))
            self.sel_cat_star_markers2.setData(pos=self.paired_stars.imageCoords(draw=True))

        else:
            self.sel_cat_star_markers.setData(pos=[])
            self.sel_cat_star_markers2.setData(pos=[])

        if len(self.unsuitable_stars) > 0:
            self.unsuitable_star_markers.setData(pos=self.unsuitable_stars.imageCoords(draw=True))
            self.unsuitable_star_markers2.setData(pos=self.unsuitable_stars.imageCoords(draw=True))
        else:
            self.unsuitable_star_markers.setData(pos=[])
            self.unsuitable_star_markers2.setData(pos=[])

        self.centroid_star_markers.setData(pos=[])
        self.centroid_star_markers2.setData(pos=[])

        # Draw photometry
        if len(self.paired_stars) >= 2:
            self.photometry()

        self.tab.param_manager.updatePairedStars(min_fit_stars=self.getMinFitStars())


    def getDetectedStars(self, return_marked=False):
        """ The stars detected on the current image, in the CALSTARS columns:
            Y(0) X(1) IntensSum(2) Ampltd(3) FWHM(4) BgLvl(5) SNR(6) NSatPx(7).

        The stars re-detected in the Star Detection tab take precedence over CALSTARS while the override is
        enabled. The corrections of the user (Mark Stars) are applied to either of them. Every consumer reads the
        detections through this method, so they all see the same list.

        Keyword arguments:
            return_marked: [bool] Also return which of the stars were marked by the user. False by default.

        Return:
            star_data: [ndarray] The detected stars, or None if neither source has an entry for the image and
                no star is marked on it.
            is_marked: [ndarray] True for the stars marked by the user (only with return_marked).
        """

        # FR files are looked up under the name of their FF file
        ff_name = convertFRNameToFF(self.img_handle.name())

        star_data = None
        if self.star_detection_override_enabled and (ff_name in self.star_detection_override_data):
            star_data = np.array(self.star_detection_override_data[ff_name])

        elif ff_name in self.calstars:
            star_data = np.array(self.calstars[ff_name])

        # An image without any detections has the columns too, so the positions can be read from every list
        if (star_data is not None) and (len(star_data) == 0):
            star_data = np.empty((0, 8))

        # Leave out the detections removed by the user and add the stars they marked
        star_data, is_marked = self.correctDetectedStars(ff_name, star_data, self.markedStars(ff_name))

        if return_marked:
            return star_data, is_marked

        return star_data


    def correctDetectedStars(self, ff_name, star_data, marked):
        """ Apply the corrections of the user to the detected stars of an image. A star is identified by its
            position, so the corrections hold when the stars are re-detected.

        Arguments:
            ff_name: [str] Name of the FF file.
            star_data: [ndarray] The detected stars in the CALSTARS columns, None if there are none.
            marked: [list] The measurements of the marked stars, see markedStars.

        Return:
            (star_data, is_marked): [tuple] The corrected stars (None if there are no detections and no marked
                stars) and True for those marked by the user.
        """

        n_detected = 0 if star_data is None else len(star_data)

        # Leave out the detections at the positions removed by the user
        removed = self.star_detection_removed.get(ff_name, [])
        if n_detected and len(removed):
            removed_x, removed_y = np.array(removed).T
            dist = np.hypot(star_data[:, 1, None] - removed_x, star_data[:, 0, None] - removed_y)
            star_data = star_data[np.all(dist > STAR_MARK_MATCH_RADIUS, axis=1)]
            n_detected = len(star_data)

        # A marked star which a later re-detection found as well is not added a second time
        if n_detected:
            marked = [row for row in marked
                if np.min(np.hypot(star_data[:, 1] - row[1], star_data[:, 0] - row[0])) > STAR_MARK_MATCH_RADIUS]

        # Add the marked stars, with as many columns as the detections have (older CALSTARS files have fewer)
        if len(marked):
            marked = np.array(marked, dtype=np.float64)
            star_data = np.vstack([star_data, marked[:, :star_data.shape[1]]]) if n_detected else marked

        is_marked = np.zeros(0 if star_data is None else len(star_data), dtype=bool)
        is_marked[n_detected:] = True

        return star_data, is_marked


    def markedStars(self, ff_name, settings=None):
        """ The measurements of the stars marked by the user on an image. The ones of the current image are
            measured with the settings of the star fit of its detections, and again when these, the dark or the
            flat change (e.g. another gamma after a re-detection), so they are on the scale of the detections.

        Arguments:
            ff_name: [str] Name of the FF file.

        Keyword arguments:
            settings: [tuple] Settings of the star fit which the detections of the image were measured with. None
                by default, the ones of the current image are used (activeStarFitSettings).

        Return:
            [list] One row per star in the CALSTARS columns, without the stars which could not be fitted.
        """

        positions = self.star_detection_marked.get(ff_name, [])
        if len(positions) == 0:
            return []

        settings = tuple(self.activeStarFitSettings() if settings is None else settings)
        key = (settings, self.calibrationKey())

        # Measure the stars of the current image if they were not yet measured like this. A placeholder shows no
        #   stars, it only carries the measurements of its FF file. In the manual reduction another image than the
        #   average pixel may be shown
        measured = self.star_detection_marked_data.setdefault(ff_name, {})
        if (ff_name == convertFRNameToFF(self.img_handle.name())) and ("_placeholder" not in ff_name) \
                and (self.mode == 'skyfit'):
            if key not in measured:
                measured[key] = [self.measureStar(x, y, settings) for x, y in positions]

        # Any other image is not loaded, so without such measurements the last ones have to do
        if key in measured:
            rows = measured[key]
        else:
            rows = list(measured.values())[-1] if len(measured) else []

        return [row for row in rows if row is not None]


    def measureStar(self, x, y, settings, search_radius=STAR_MARK_MATCH_RADIUS):
        """ Measure a star at the given position of the current image with the star fit of the star extractor, so
            its intensity, size and S/N are on the same scale as those of the detected stars. The limits on the
            shape are not applied, a star may have been missed because of them.

        Arguments:
            x: [float] X coordinate of the star (px).
            y: [float] Y coordinate of the star (px).
            settings: [tuple] (segment_radius, roundness_threshold, max_feature_ratio, gamma) of the star fit.

        Keyword arguments:
            search_radius: [float] Take the brightest star within this radius (px). By default only the star at
                the given position, a larger radius is for the click of the user.

        Return:
            [list] The star in the CALSTARS columns, None if no star could be fitted there.
        """

        segment_radius, _, _, gamma = settings

        # The image which the extractor uses: the average pixel with the dark and the flat
        img = self.limitingMagnitudeImage()
        bit_depth = effectiveBitDepth(img, self.config.bit_depth)
        img = img.astype(np.float32)

        # Start the fit at the brightest place within the radius, on the image smoothed as in the extractor (the
        #   smoothing with 2x2 pixels shifts it by half a pixel). The fit depends a bit on the pixel it starts at
        radius = max(int(round(search_radius)), 1)
        x_min, y_min = max(int(round(x)) - radius, 0), max(int(round(y)) - radius, 0)
        segment = img[y_min:int(round(y)) + radius + 1, x_min:int(round(x)) + radius + 1]
        if segment.size == 0:
            return None
        smoothed = scipy.ndimage.convolve(segment, weights=np.full((2, 2), 1.0/4))
        y_peak, x_peak = np.unravel_index(np.argmax(smoothed), smoothed.shape)

        # Fit the star
        (
            x_arr, y_arr, amplitude, intensity,
            sigma_y, sigma_x, background, snr, saturated_count
        ) = fitPSF(img, np.median(img), [x_min + x_peak + 0.5], [y_min + y_peak + 0.5], gamma=gamma,
            segment_radius=segment_radius, roundness_threshold=0, max_feature_ratio=np.inf, bit_depth=bit_depth)

        # Nothing was fitted, or the fit went to another star
        if (len(x_arr) == 0) or (np.hypot(x_arr[0] - x, y_arr[0] - y) > search_radius):
            return None

        # The size and the S/N as in the extractor, the S/N on the scale of the loaded CALSTARS file
        fwhm = 2.355*np.sqrt((sigma_x[0]**2 + sigma_y[0]**2)/2.0)
        snr_sky = backgroundLimitedSNR(img, x_arr, y_arr, intensity, [fwhm], gamma=gamma, bit_depth=bit_depth,
            noise_factor=1.0)
        snr, _ = self.redetectionSNR(snr, {'snr_sky': snr_sky}, settings)

        return [float(value) for value in (y_arr[0], x_arr[0], intensity[0], amplitude[0], fwhm, background[0],
            snr[0], saturated_count[0])]


    def updateCalstars(self):
        """ Draw extracted stars on the current image. """

        star_data, is_marked = self.getDetectedStars(return_marked=True)

        if star_data is not None and len(star_data) > 0:
            # Get star coordinates
            y = star_data[:, 0]
            x = star_data[:, 1]

            # Set both the inner and outer rings, the inner ring of the stars marked by the user is magenta
            for markers in (self.calstar_markers, self.calstar_markers2):
                pens = [pg.mkPen((255, 0, 255), width=1.1) if m else markers.opts['pen'] for m in is_marked]
                markers.setData(x=x + 0.5, y=y + 0.5, pen=pens)
            self.calstar_markers_outer.setData(x=x + 0.5, y=y + 0.5)
            self.calstar_markers_outer2.setData(x=x + 0.5, y=y + 0.5)

        else:
            # Clear all markers if no stars
            self.calstar_markers.setData(pos=[])
            self.calstar_markers2.setData(pos=[])
            self.calstar_markers_outer.setData(pos=[])
            self.calstar_markers_outer2.setData(pos=[])


    def toggleStarMarking(self, marking):
        """ Turn on or off marking the stars missed by the detection and removing false detections with
            clicks on the image.

        Arguments:
            marking: [bool] True to turn it on.
        """

        self.star_marking_mode = marking


    def nearestPosition(self, positions):
        """ The position nearest to the mouse cursor, within the aperture.

        Arguments:
            positions: [list] Positions (x, y) on the image.

        Return:
            (nearest, dist): [tuple] The index of the position and its distance to the cursor (px), None and
                infinity if there is none within the aperture.
        """

        if len(positions) == 0:
            return None, np.inf

        # The mouse coordinates are offset by half a pixel from the image coordinates
        x_arr, y_arr = np.array(positions, dtype=np.float64).T
        dist = np.hypot(x_arr - (self.mouse_x - 0.5), y_arr - (self.mouse_y - 0.5))
        nearest = int(np.argmin(dist))

        if dist[nearest] > self.star_aperture_radius:
            return None, np.inf

        return nearest, dist[nearest]


    def markStar(self):
        """ Bring back the removed detection under the cursor, or else add the star there to the detections of the
            current image, unless a detection is already within the aperture.
        """

        ff_name = convertFRNameToFF(self.img_handle.name())

        # Find the nearest star in the list and the nearest detection which was removed
        star_data = self.getDetectedStars()
        star, star_dist = self.nearestPosition(star_data[:, 1::-1] if star_data is not None else [])
        removed = self.star_detection_removed.get(ff_name, [])
        nearest, removed_dist = self.nearestPosition(removed)

        # Bring back the removed detection
        if (nearest is not None) and (removed_dist < star_dist):
            del removed[nearest]
            self.updateCalstars()
            return

        # A star which is already in the list needs no mark
        if star is not None:
            return

        # A placeholder image shows no stars
        if "_placeholder" in ff_name:
            return

        # Only a place where a star can be measured is marked, also when only the star itself is searched
        settings = tuple(self.activeStarFitSettings())
        star = self.measureStar(self.mouse_x - 0.5, self.mouse_y - 0.5, settings,
            search_radius=self.star_aperture_radius)
        if (star is None) or (self.measureStar(star[1], star[0], settings) is None):
            self.status_bar.showMessage("No star could be fitted here, nothing was marked")
            return

        # Keep its position, the marked stars of the image are measured again
        self.star_detection_marked.setdefault(ff_name, []).append((star[1], star[0]))
        self.star_detection_marked_data.setdefault(ff_name, {}).clear()
        self.updateCalstars()


    def unmarkStar(self):
        """ Remove the star nearest to the cursor within the aperture: a star marked by the user or a detection.
        """

        ff_name = convertFRNameToFF(self.img_handle.name())

        star_data, is_marked = self.getDetectedStars(return_marked=True)
        nearest, _ = self.nearestPosition(star_data[:, 1::-1] if star_data is not None else [])
        if nearest is None:
            return
        y, x = [float(value) for value in star_data[nearest, :2]]

        # A detection is remembered by its position, so it stays removed after the stars are re-detected
        if not is_marked[nearest]:
            self.star_detection_removed.setdefault(ff_name, []).append((x, y))

        # Take the star out of the marked ones. A detection can have a mark too, if it was only found later
        marked = self.star_detection_marked.get(ff_name, [])
        for i in reversed(range(len(marked))):
            if np.hypot(marked[i][0] - x, marked[i][1] - y) <= STAR_MARK_MATCH_RADIUS:
                del marked[i]
                for rows in self.star_detection_marked_data.get(ff_name, {}).values():
                    del rows[i]

        self.updateCalstars()


    def clearStarMarks(self):
        """ Undo the stars marked and the detections removed by the user on the current image. """

        ff_name = convertFRNameToFF(self.img_handle.name())
        for corrections in (self.star_detection_marked, self.star_detection_removed,
                self.star_detection_marked_data):
            corrections.pop(ff_name, None)

        self.updateCalstars()


    def initStarDetectionOverrides(self):
        """ Initialize star detection override parameters from config. """
        if hasattr(self.config, 'intensity_threshold'):
            self.override_intensity_threshold = self.config.intensity_threshold
        if hasattr(self.config, 'neighborhood_size'):
            self.override_neighborhood_size = self.config.neighborhood_size
        if hasattr(self.config, 'max_stars'):
            self.override_max_stars = self.config.max_stars
        if hasattr(self.config, 'gamma'):
            self.override_gamma = self.config.gamma
        if hasattr(self.config, 'segment_radius'):
            self.override_segment_radius = self.config.segment_radius
        if hasattr(self.config, 'max_feature_ratio'):
            self.override_max_feature_ratio = self.config.max_feature_ratio
        if hasattr(self.config, 'roundness_threshold'):
            self.override_roundness_threshold = self.config.roundness_threshold

        # Update UI sliders (without emitting their change signals)
        self.tab.star_detection.loadFromConfig(self.config)
        self._updateConfigSaveButtonState()


    def updateIntensityThreshold(self, value):
        """ Update intensity threshold override parameter. """
        self.override_intensity_threshold = value
        self._updateConfigSaveButtonState()

    def updateNeighborhoodSize(self, value):
        """ Update neighborhood size override parameter. """
        self.override_neighborhood_size = value
        self._updateConfigSaveButtonState()

    def updateMaxStars(self, value):
        """ Update max stars override parameter. """
        self.override_max_stars = value
        self._updateConfigSaveButtonState()

    def updateGamma(self, value):
        """ Update gamma override parameter. """
        self.override_gamma = value

        # If override is enabled, also sync config.gamma and platepar.gamma
        if self.star_detection_override_enabled:
            self.config.gamma = value
            if self.platepar is not None:
                self.platepar.gamma = value

        self.updateLeftLabels()

    def updateSegmentRadius(self, value):
        """ Update segment radius override parameter. """
        self.override_segment_radius = value
        self._updateConfigSaveButtonState()

    def updateMaxFeatureRatio(self, value):
        """ Update max feature ratio override parameter. """
        self.override_max_feature_ratio = value
        self._updateConfigSaveButtonState()

    def updateRoundnessThreshold(self, value):
        """ Update roundness threshold override parameter. """
        self.override_roundness_threshold = value
        self._updateConfigSaveButtonState()

    def isConfigModified(self):
        """Check if Star Detection overrides differ from the loaded config."""
        cfg = self.config
        return (
            self.override_intensity_threshold != getattr(cfg, 'intensity_threshold', self.override_intensity_threshold)
            or self.override_neighborhood_size != getattr(cfg, 'neighborhood_size', self.override_neighborhood_size)
            or self.configMaxStars() != getattr(cfg, 'max_stars', self.configMaxStars())
            or self.override_segment_radius != getattr(cfg, 'segment_radius', self.override_segment_radius)
            or abs(self.override_max_feature_ratio - getattr(cfg, 'max_feature_ratio', self.override_max_feature_ratio)) > 1e-6
            or abs(self.override_roundness_threshold - getattr(cfg, 'roundness_threshold', self.override_roundness_threshold)) > 1e-6
            or self.isTunedCatalogLMUnsaved()
        )

    def configMaxStars(self):
        """Return the max_stars value that a config save writes.

        Tuning for interactive work can settle on far fewer stars than the nightly processing
        needs, so the saved value is never allowed below MIN_CONFIG_MAX_STARS.
        """
        return max(self.override_max_stars, MIN_CONFIG_MAX_STARS)

    def isTunedCatalogLMUnsaved(self):
        """Check if the tuner found a catalog LM that is not the one in the config.

        Only the tuned LM counts. The working LM (the spinboxes, the R/F keys, plate fitting) is
        never saved, so it must not mark the config as modified either.
        """
        if not getattr(self, 'catalog_lm_tuned', False) or not hasattr(self, 'tuned_cat_lim_mag'):
            return False

        # Compare at the one decimal the config is written with
        cfg_lm = getattr(self.config, 'catalog_mag_limit', self.tuned_cat_lim_mag)

        return abs(round(self.tuned_cat_lim_mag, 1) - cfg_lm) > 0.05

    def _updateConfigSaveButtonState(self):
        """Enable/disable the Save Config button based on whether overrides differ from config."""
        if hasattr(self, 'tab') and hasattr(self.tab, 'star_detection'):
            self.tab.star_detection.save_config_button.setEnabled(self.isConfigModified())
        self.updateFileManagerButton()

    def updateCatalogLMFromStarDetection(self, value):
        """ Update catalog limiting magnitude from Star Detection panel spinbox. """
        self.cat_lim_mag = value
        self.catalog_stars = self.loadCatalogStars(self.cat_lim_mag)

        # Sync the Settings panel spinbox
        self.tab.settings.lim_mag.blockSignals(True)
        self.tab.settings.lim_mag.setValue(value)
        self.tab.settings.lim_mag.blockSignals(False)

        self.updateLeftLabels()
        self.updateStars()


    def toggleStarDetectionOverride(self):
        """ Toggle between using override detections and original CALSTARS. """
        self.star_detection_override_enabled = not self.star_detection_override_enabled

        # Update both platepar.gamma and config.gamma to match the detection source
        if self.star_detection_override_enabled:

            # Using override detections - use override gamma everywhere
            if self.platepar is not None:
                self.platepar.gamma = self.override_gamma
            self.config.gamma = self.override_gamma
            print(f"Switched to override detections (gamma={self.override_gamma:.3f})")
        else:
            # Using original CALSTARS - restore the gamma they were extracted with
            calstars_gamma = self.calstarsStarFitSettings()[3]
            if self.platepar is not None:
                self.platepar.gamma = calstars_gamma
            self.config.gamma = calstars_gamma
            print(f"Switched to original CALSTARS (gamma={calstars_gamma:.3f})")

        # Update the display
        self.updateCalstars()

        # Update status in UI
        ff_name = self.img_handle.name()
        if self.star_detection_override_enabled and ff_name in self.star_detection_override_data:
            star_count = len(self.star_detection_override_data[ff_name])
            self.tab.star_detection.updateStatus(True, star_count)
        else:
            self.tab.star_detection.updateStatus(False)


    def redetectStars(self):
        """ Re-detect stars on current image using override parameters. """

        # Skip placeholder images
        ff_name = self.img_handle.name()
        if ff_name is not None and "_placeholder" in ff_name:
            print("  Skipping placeholder image")
            return

        print(f"Re-detecting stars with: threshold={self.override_intensity_threshold}, "
              f"neighborhood={self.override_neighborhood_size}, segment_radius={self.override_segment_radius}, "
              f"max_stars={self.override_max_stars}, gamma={self.override_gamma:.3f}")

        # Ensure unsaved mask polygons are applied to the detection
        self.mask = MaskStructure(self.generateMaskImage())
        self.updateStars(only_update_catalog=True)

        # Call extractStarsFF with override parameters
        try:
            # Temporarily modify config to use override parameters
            original_intensity_threshold = getattr(self.config, 'intensity_threshold', 18)
            original_neighborhood_size = getattr(self.config, 'neighborhood_size', 10)
            original_max_stars = getattr(self.config, 'max_stars', 200)
            original_gamma = getattr(self.config, 'gamma', 1.0)
            original_segment_radius = getattr(self.config, 'segment_radius', 4)
            original_max_feature_ratio = getattr(self.config, 'max_feature_ratio', 0.8)
            original_roundness_threshold = getattr(self.config, 'roundness_threshold', 0.5)

            # Set override values
            self.config.intensity_threshold = self.override_intensity_threshold
            self.config.neighborhood_size = self.override_neighborhood_size
            self.config.max_stars = self.override_max_stars
            self.config.gamma = self.override_gamma
            self.config.segment_radius = self.override_segment_radius
            self.config.max_feature_ratio = self.override_max_feature_ratio
            self.config.roundness_threshold = self.override_roundness_threshold

            extra_info = {}
            dark, flat_struct = self.calibrationForFiles()
            try:
                star_list = extractStarsFF(
                    self.dir_path,
                    ff_name,
                    config=self.config,
                    flat_struct=flat_struct,
                    dark=dark,
                    mask=self.mask if hasattr(self, 'mask') else None,
                    extra_info=extra_info
                )
            finally:
                # Restore original config values
                self.config.intensity_threshold = original_intensity_threshold
                self.config.neighborhood_size = original_neighborhood_size
                self.config.max_stars = original_max_stars
                self.config.gamma = original_gamma
                self.config.segment_radius = original_segment_radius
                self.config.max_feature_ratio = original_max_feature_ratio
                self.config.roundness_threshold = original_roundness_threshold

            if star_list:
                # extractStarsFF returns: ff_name, x_arr, y_arr, amplitude, intensity, fwhm, background, snr, saturated_count
                ff_name_ret, x_arr, y_arr, amplitude, intensity, fwhm, background, snr, saturated_count = star_list

                # The S/N on the scale of the loaded CALSTARS file
                settings = (self.override_segment_radius, self.override_roundness_threshold,
                    self.override_max_feature_ratio, self.override_gamma)
                snr, snr_version = self.redetectionSNR(snr, extra_info, settings)

                # Construct star data in CALSTARS format: Y(0) X(1) IntensSum(2) Ampltd(3) FWHM(4) BgLvl(5) SNR(6) NSatPx(7)
                # Note: intensity=IntensSum (integrated), amplitude=Ampltd (peak)
                star_data = list(zip(y_arr, x_arr, intensity, amplitude, fwhm, background, snr, saturated_count))

                # Store the override detected stars, the settings of the star fit they were made with and the
                #   version of their S/N
                self.star_detection_override_data[ff_name] = star_data
                self.star_detection_override_settings[ff_name] = settings
                self.star_detection_override_snr_version[ff_name] = snr_version
                original_count = len(self.calstars.get(ff_name, []))
                print(f"  Detected {len(star_data)} stars (original: {original_count})")

                # Enable override mode and update display
                self.star_detection_override_enabled = True
                self.tab.star_detection.use_override_checkbox.setChecked(True)

                # Sync gamma: keep override gamma in config and platepar (the gamma of the CALSTARS is kept
                #   with their settings)
                self.config.gamma = self.override_gamma
                if self.platepar is not None:
                    self.platepar.gamma = self.override_gamma
                print(f"  Using override gamma={self.override_gamma:.3f} for photometry")

                self.updateCalstars()
                num_candidates = extra_info.get('num_candidates')
                self.tab.star_detection.updateStatus(True, len(star_data), candidate_count=num_candidates)

            else:
                print("  No stars detected")
                self.tab.star_detection.updateStatus(False)

        except Exception as e:
            print(f"  Error during star detection: {e}")
            traceback.print_exc()


    def redetectAllImages(self):
        """ Re-detect stars on all images using override parameters. """
        print("Re-detecting stars on all images...")

        # Ensure unsaved mask polygons are applied to the detection
        self.mask = MaskStructure(self.generateMaskImage())
        self.updateStars(only_update_catalog=True)

        # Get list of all FF files that exist on disk, excluding placeholders
        ff_files = [f for f in self.calstars.keys()
                     if os.path.isfile(os.path.join(self.dir_path, f)) and "_placeholder" not in f]
        if not ff_files:
            print("  No FF files found on disk")
            return

        total = len(ff_files)
        success_count = 0

        # Disable buttons during processing
        self.tab.star_detection.redetect_all_button.setText("Re-Detecting...")
        self.tab.star_detection.redetect_all_button.setEnabled(False)
        self.tab.star_detection.redetect_button.setEnabled(False)
        self.tab.star_detection.tune_button.setEnabled(False)
        self.status_bar.showMessage(f"Re-detecting stars on {total} images...")
        QtWidgets.QApplication.processEvents()

        # Save original config values
        original_intensity_threshold = getattr(self.config, 'intensity_threshold', 18)
        original_neighborhood_size = getattr(self.config, 'neighborhood_size', 10)
        original_max_stars = getattr(self.config, 'max_stars', 200)
        original_gamma = getattr(self.config, 'gamma', 1.0)
        original_segment_radius = getattr(self.config, 'segment_radius', 4)
        original_max_feature_ratio = getattr(self.config, 'max_feature_ratio', 0.8)
        original_roundness_threshold = getattr(self.config, 'roundness_threshold', 0.5)

        # Set override values
        self.config.intensity_threshold = self.override_intensity_threshold
        self.config.neighborhood_size = self.override_neighborhood_size
        self.config.max_stars = self.override_max_stars
        self.config.gamma = self.override_gamma
        self.config.segment_radius = self.override_segment_radius
        self.config.max_feature_ratio = self.override_max_feature_ratio
        self.config.roundness_threshold = self.override_roundness_threshold

        try:
            for i, ff_name in enumerate(ff_files):
                print(f"  Processing {i+1}/{total}: {ff_name}")

                # Update status bar and keep UI responsive
                self.status_bar.showMessage(
                    f"Re-detecting stars... {i+1}/{total} ({success_count} successful)")
                QtWidgets.QApplication.processEvents()

                try:
                    extra_info = {}
                    dark, flat_struct = self.calibrationForFiles()
                    star_list = extractStarsFF(
                        self.dir_path,
                        ff_name,
                        config=self.config,
                        flat_struct=flat_struct,
                        dark=dark,
                        mask=self.mask if hasattr(self, 'mask') else None,
                        extra_info=extra_info
                    )

                    if star_list:
                        ff_name_ret, x_arr, y_arr, amplitude, intensity, fwhm, background, snr, saturated_count = star_list

                        # The S/N on the scale of the loaded CALSTARS file
                        settings = (self.override_segment_radius, self.override_roundness_threshold,
                            self.override_max_feature_ratio, self.override_gamma)
                        snr, snr_version = self.redetectionSNR(snr, extra_info, settings)

                        # CALSTARS format: Y(0) X(1) IntensSum(2) Ampltd(3) FWHM(4) BgLvl(5) SNR(6) NSatPx(7)
                        star_data = list(zip(y_arr, x_arr, intensity, amplitude, fwhm, background, snr, saturated_count))
                        self.star_detection_override_data[ff_name] = star_data

                        # The settings of the star fit the stars were detected with, and the version of their S/N
                        self.star_detection_override_settings[ff_name] = settings
                        self.star_detection_override_snr_version[ff_name] = snr_version
                        
                        # Store candidate count in star data if needed, or handle separately. 
                        # For redetectAllImages, we usually just update the main status for the last one
                        num_candidates = extra_info.get('num_candidates')
                        self.tab.star_detection.updateStatus(True, len(star_data), candidate_count=num_candidates)
                        
                        success_count += 1

                except Exception as e:
                    print(f"    Error: {e}")

        finally:
            # Restore original config values
            self.config.intensity_threshold = original_intensity_threshold
            self.config.neighborhood_size = original_neighborhood_size
            self.config.max_stars = original_max_stars
            self.config.gamma = original_gamma
            self.config.segment_radius = original_segment_radius
            self.config.max_feature_ratio = original_max_feature_ratio
            self.config.roundness_threshold = original_roundness_threshold

            # Re-enable buttons
            self.tab.star_detection.redetect_all_button.setText("Re-Detect All")
            self.tab.star_detection.redetect_all_button.setEnabled(True)
            self.tab.star_detection.redetect_button.setEnabled(True)
            self.tab.star_detection.tune_button.setEnabled(True)

        print(f"  Completed: {success_count}/{total} images processed")
        self.status_bar.showMessage(
            f"Re-detection complete: {success_count}/{total} images processed")

        # Enable override mode and update display
        self.star_detection_override_enabled = True
        self.tab.star_detection.use_override_checkbox.setChecked(True)

        # Sync gamma: keep override gamma in config and platepar (the gamma of the CALSTARS is kept with their
        #   settings)
        self.config.gamma = self.override_gamma
        if self.platepar is not None:
            self.platepar.gamma = self.override_gamma
        print(f"  Using override gamma={self.override_gamma:.3f} for photometry")

        self.updateCalstars()

        ff_name = self.img_handle.name()
        if ff_name in self.star_detection_override_data:
            self.tab.star_detection.updateStatus(True, len(self.star_detection_override_data[ff_name]))
        else:
            self.tab.star_detection.updateStatus(True)


    def tuneStarDetection(self):
        """
        Auto-tune star detection parameters by sweeping intensity_threshold downward
        and finding where false detections start to explode, then optimizing segment_radius.

        Algorithm:
        1. Use current catalog stars projected to image
        2. Sweep intensity_threshold from 40 down to 3
        3. Count true positives (within 2px of catalog) vs false positives
        4. Find threshold where false positive ratio starts exploding
        5. Sweep segment_radius 3-20 to potentially recover more bright stars
        """
        # Validate platepar exists
        if self.platepar is None:
            qmessagebox(message="A valid platepar is required for tuning.",
                title="Tuning Error", message_type="warning")
            return

        # Get current FF file name
        ff_name = self.img_handle.name()
        if ff_name is None:
            qmessagebox(message="No image loaded.",
                title="Tuning Error", message_type="warning")
            return

        # Skip placeholder images
        if "_placeholder" in ff_name:
            qmessagebox(message="Cannot tune on a placeholder image.\n"
                "Navigate to a real image first.",
                title="Tuning Error", message_type="warning")
            return

        # Update button text and disable during tuning
        self.tab.star_detection.tune_button.setText("Tuning...")
        self.tab.star_detection.tune_button.setEnabled(False)
        QtWidgets.QApplication.processEvents()

        # Store the original config values before the try block. The probes below patch the detection parameters
        #   into the config (the star extraction reads them from it), and the finally block puts them back
        original_max_stars = self.config.max_stars
        original_intensity_threshold = self.config.intensity_threshold
        original_segment_radius = self.config.segment_radius
        original_max_feature_ratio = self.config.max_feature_ratio
        original_roundness_threshold = self.config.roundness_threshold

        try:
            # Compute JD for the current image
            jd = date2JD(*self.img_handle.currentTime())

            # Temporarily increase max_stars limit during tuning
            self.config.max_stars = max(2000, original_max_stars)

            # Load a DEEP catalog (LM 8.0) for true/false positive matching
            # This ensures we don't miscount faint real stars as false positives
            deep_catalog_lm = 8.0
            deep_catalog = self.readCatalogStars(deep_catalog_lm)

            if deep_catalog is None or len(deep_catalog) == 0:
                qmessagebox(message="No catalog stars available.",
                    title="Tuning Error", message_type="warning")
                return

            # Filter catalog to stars actually in FOV (prevents back-projection issues)
            # Pass lim_mag explicitly to avoid using self.cat_lim_mag which may differ
            _, deep_catalog_fov = self.filterCatalogStarsInsideFOV(deep_catalog, lim_mag=deep_catalog_lm)
            if len(deep_catalog_fov) == 0:
                qmessagebox(message="No catalog stars visible in FOV.",
                    title="Tuning Error", message_type="warning")
                return

            # Project FOV-filtered catalog to image coordinates
            catalog_x, catalog_y, _ = getCatalogStarsImagePositions(
                deep_catalog_fov, jd, self.platepar)

            # Filter to stars within image bounds
            in_image = ((catalog_x >= 0) & (catalog_x < self.platepar.X_res) &
                       (catalog_y >= 0) & (catalog_y < self.platepar.Y_res))

            # Apply mask filtering if mask exists
            if self.mask is not None and self.mask.img is not None:
                if (self.mask.img.shape[0] == self.platepar.Y_res and
                    self.mask.img.shape[1] == self.platepar.X_res):
                    x_int = np.clip(catalog_x.astype(int), 0, self.mask.img.shape[1] - 1)
                    y_int = np.clip(catalog_y.astype(int), 0, self.mask.img.shape[0] - 1)
                    not_masked = self.mask.img[y_int, x_int] != 0
                    in_image = in_image & not_masked

            # Get visible catalog star positions
            visible_cat_x = catalog_x[in_image]
            visible_cat_y = catalog_y[in_image]
            n_catalog_visible = len(visible_cat_x)

            print(f"\n=== Star Detection Tuning ===")
            print(f"  Using deep catalog (LM={deep_catalog_lm}) for matching: {n_catalog_visible} stars in FOV")

            if n_catalog_visible < 5:
                qmessagebox(message=f"Only {n_catalog_visible} catalog stars visible in FOV.\n"
                            "Need at least 5 for tuning. Try increasing catalog magnitude limit.",
                    title="Tuning Error", message_type="warning")
                return

            # Phase 1: Determine segment_radius from FWHM of bright stars
            #
            # The segment_radius must be large enough to contain the stellar PSF for
            # the Gaussian fit. The critical filter in fitPSF is:
            #   4 * sigma_x * sigma_y / segment_radius^2 < max_feature_ratio
            # For a round star (sigma_x ≈ sigma_y):
            #   segment_radius > 2 * sigma / sqrt(max_feature_ratio)
            # Since FWHM = 2.355 * sigma:
            #   segment_radius > 0.95 * FWHM  (for max_feature_ratio = 0.8)
            #
            # We detect bright stars with a generous segment_radius, measure their
            # FWHMs, then set segment_radius to accommodate the widest stars.
            print(f"\n  Phase 1: Determining segment_radius from bright star FWHMs")
            self.status_bar.showMessage("Tuning... measuring star FWHMs")
            QtWidgets.QApplication.processEvents()

            best_segment, best_true_pos_seg, best_fp_ratio_seg = self._findSegmentRadiusFromFWHM(
                ff_name, visible_cat_x, visible_cat_y)

            # Early bail-out check after Phase 1
            # With high intensity threshold (bright stars only), we expect good precision.
            # If false positive ratio > 80%, the calibration is likely wrong.
            if best_fp_ratio_seg > 0.50:
                precision_seg = (1.0 - best_fp_ratio_seg) * 100

                print(f"\n  *** TUNING ABORTED ***")
                print(f"  Only {best_true_pos_seg} true positive(s) with "
                      f"{best_fp_ratio_seg:.0%} false positive ratio.")
                print(f"  Precision: {precision_seg:.1f}% (expected >50% with bright stars)")
                print(f"  This suggests the platepar calibration is incorrect or the image has issues.")
                self.status_bar.showMessage("Tuning aborted: calibration appears invalid")
                qmessagebox(
                    message="Tuning aborted: could not find enough matching stars.\n\n"
                            f"Only {best_true_pos_seg} star(s) matched catalog positions "
                            f"({precision_seg:.1f}% precision).\n\n"
                            "With bright stars only (high threshold), precision should be >50%.\n\n"
                            "This usually means:\n"
                            "• The platepar calibration is incorrect\n"
                            "• The image pointing doesn't match the platepar\n"
                            "• The image has severe issues (clouds, daylight, etc.)\n\n"
                            "Please verify your calibration before trying again.",
                    title="Tuning Aborted", message_type="warning")
                return

            # Phase 2: Sweep intensity threshold from high to low with best segment
            # Continue until we see clear degradation, then analyze all results
            print(f"\n  Phase 2: Intensity threshold sweep (segment_radius={best_segment})")

            # Scale the 8-bit sweep range (40..3) to the camera's working threshold so it
            # brackets the usable range on high-bit-depth data. A fixed 8-bit sweep lands
            # below the noise on 16-bit, floods the candidate list past max_stars, and aborts
            # on the first step. 8-bit configs are unchanged (scale = 1, sweep = 40..3).
            if getattr(self.config, 'bit_depth', 8) > 8:
                thr_scale = max(1.0, self.config.intensity_threshold/20.0)
            else:
                thr_scale = 1.0
            intensity_values = sorted({max(3, int(round(v*thr_scale))) for v in range(40, 2, -1)},
                                      reverse=True)  # high -> low

            # Collect results - we'll analyze the full curve to find optimal point
            results = []  # (threshold, n_true_pos, n_false_pos, n_detected)
            max_true_pos_seen = 0
            true_pos_plateau_count = 0

            for i, intensity in enumerate(intensity_values):
                self.status_bar.showMessage(f"Tuning... threshold sweep {intensity}")
                QtWidgets.QApplication.processEvents()

                n_true_pos, n_false_pos, n_detected = self._countTrueFalsePositives(
                    ff_name, intensity, best_segment, visible_cat_x, visible_cat_y)

                results.append((intensity, n_true_pos, n_false_pos, n_detected))

                if n_detected > 0:
                    fp_ratio = n_false_pos / n_detected
                    print(f"    threshold={intensity:2d}: detected={n_detected:3d}, "
                          f"true_pos={n_true_pos:3d}, false_pos={n_false_pos:3d}, fp_ratio={fp_ratio:.2f}")

                    # Track if true_pos has plateaued (not increasing)
                    if n_true_pos > max_true_pos_seen:
                        max_true_pos_seen = n_true_pos
                        true_pos_plateau_count = 0
                    else:
                        true_pos_plateau_count += 1

                    # Smart exit conditions:
                    # 1. fp_ratio > 0.7 - too much noise, unlikely to improve
                    # 2. true_pos plateaued for 5+ steps AND fp_ratio > 0.4 - diminishing returns
                    # 3. precision < 0.3 - mostly detecting noise
                    precision = n_true_pos / n_detected
                    if fp_ratio > 0.7:
                        print(f"    -> Stopping: fp_ratio {fp_ratio:.2f} > 0.7 (too noisy)")
                        break
                    if true_pos_plateau_count >= 5 and fp_ratio > 0.4:
                        print(f"    -> Stopping: true_pos plateaued for {true_pos_plateau_count} steps, fp_ratio={fp_ratio:.2f}")
                        break
                    if precision < 0.3:
                        print(f"    -> Stopping: precision {precision:.2f} < 0.3 (mostly noise)")
                        break
                else:
                    # No detections (too many candidates) - stop here
                    print(f"    threshold={intensity:2d}: no detections (too many candidates)")
                    break

            # Find optimal threshold from collected results
            best_threshold = self._findOptimalThreshold(results)
            print(f"\n  Selected intensity_threshold: {best_threshold}")

            # Get final stats with current detection parameters, including true positive positions
            detection_info = {}
            n_true_pos, n_false_pos, n_detected, tp_x, tp_y = self._countTrueFalsePositives(
                ff_name, best_threshold, best_segment, visible_cat_x, visible_cat_y,
                return_positions=True, extra_info=detection_info)

            # Early bail-out check after Phase 2
            # If precision is very low, the calibration is likely wrong
            if n_detected > 0:
                precision = n_true_pos / n_detected
                # Bail out if precision < 50% or fewer than 8 true positives. Either means the
                # detections are noise-dominated / too sparse to fit reliably - which on a bad or
                # uncalibrated platepar otherwise drives Phase 3 to chase coincidental matches.
                if (precision < 0.50) or (n_true_pos < 8):
                    print(f"\n  *** TUNING ABORTED ***")
                    print(f"  Only {n_true_pos} true positive(s) out of {n_detected} detections ({precision:.1%} precision).")
                    print(f"  Need >=8 true positives at >=50% precision for a reliable tune.")
                    print(f"  This suggests the platepar calibration is incorrect or the image has issues.")
                    self.status_bar.showMessage("Tuning aborted: calibration appears invalid")
                    qmessagebox(
                        message="Tuning aborted: detection quality too low.\n\n"
                                f"Only {n_true_pos} star(s) out of {n_detected} detections "
                                f"matched catalog positions ({precision:.1%} precision).\n\n"
                                "A reliable tune needs at least 8 matched stars at >=50% precision.\n\n"
                                "This usually means:\n"
                                "• The platepar calibration is incorrect\n"
                                "• The image pointing doesn't match the platepar\n"
                                "• The image has severe issues (clouds, daylight, etc.)\n\n"
                                "Please verify your calibration before trying again.",
                        title="Tuning Aborted", message_type="warning")
                    return
            elif n_detected == 0:
                print(f"\n  *** TUNING ABORTED ***")
                print(f"  No stars detected with any threshold.")
                self.status_bar.showMessage("Tuning aborted: no stars detected")
                qmessagebox(
                    message="Tuning aborted: no stars could be detected.\n\n"
                            "This may indicate:\n"
                            "• Image is too noisy or has severe artifacts\n"
                            "• Detection parameters are incompatible with this image\n"
                            "• Image has no visible stars (clouds, daylight, etc.)",
                    title="Tuning Aborted", message_type="warning")
                return

            # Phase 3: Find catalog LM that matches the detected true positives
            print(f"\n  Phase 3: Finding catalog LM to match {n_true_pos} true positives")
            self.status_bar.showMessage(f"Tuning... finding optimal catalog LM")
            QtWidgets.QApplication.processEvents()

            best_lm = self._findOptimalCatalogLM(jd, tp_x, tp_y, n_true_pos)

            # Success gate: _findOptimalCatalogLM returns None when no reliable LM was found (the
            #   detections could only be matched via a spurious, over-deep catalog). Abort rather
            #   than apply a junk LM that explodes the catalog and masquerades as a good optimum.
            if best_lm is None:
                print(f"\n  *** TUNING ABORTED ***")
                print(f"  Could not find a reliable catalog LM - detections only matched via an "
                      f"over-deep (coincidental) catalog.")
                self.status_bar.showMessage("Tuning aborted: no reliable catalog LM")
                qmessagebox(
                    message="Tuning aborted: could not find a reliable catalog limiting magnitude.\n\n"
                            "The detected stars could only be matched by resorting to an over-deep\n"
                            "catalog (coincidental matches). This usually means the platepar pointing\n"
                            "is off.\n\n"
                            "Please verify your calibration before trying again.",
                    title="Tuning Aborted", message_type="warning")
                return

            print(f"\n  Selected catalog LM: {best_lm:.1f}")

            # Restore original config
            self.config.intensity_threshold = original_intensity_threshold
            self.config.segment_radius = original_segment_radius
            self.config.max_stars = original_max_stars

            # Update sliders to the optimal values. The threshold slider's default max (200)
            # is an arbitrary pre-existing ceiling (the 8-bit threshold range is nominally
            # 0-255, with realistic values in the tens), so on high-bit-depth data the tuned
            # threshold can exceed it and be silently clamped (leaving the re-detect at the
            # wrong threshold). Raise the max with headroom *above* the tuned value so the user
            # can still override upward. Scale the headroom to the tuned value itself, since a
            # reasonable ceiling differs greatly between 8-bit and 16-bit. Never lower the
            # existing max, so 8-bit keeps its default 200.
            thr_slider = self.tab.star_detection.intensity_threshold_slider
            thr_slider.setMaximum(max(thr_slider.maximum(), int(best_threshold*3)))
            thr_slider.setValue(int(best_threshold))
            self.tab.star_detection.segment_radius_slider.setValue(best_segment)

            # Update catalog LM and reload catalog
            self.cat_lim_mag = best_lm
            self.catalog_stars = self.loadCatalogStars(self.cat_lim_mag)

            # Update both LM spinboxes (Settings and Star Detection panels)
            self.tab.settings.updateLimMag()

            # Store tuned LM for restoration after fitting (balancing may change it)
            self.tuned_cat_lim_mag = best_lm
            self.catalog_lm_tuned = True

            # The tuned LM can now be saved, so offer it even if nothing else was tuned
            self._updateConfigSaveButtonState()

            # Count visible catalog stars at new LM (filter to FOV first to prevent back-projection)
            _, catalog_in_fov = self.filterCatalogStarsInsideFOV(self.catalog_stars)
            if catalog_in_fov is not None and len(catalog_in_fov) > 0:
                new_cat_x, new_cat_y, _ = getCatalogStarsImagePositions(
                    catalog_in_fov, jd, self.platepar)
                in_image = ((new_cat_x >= 0) & (new_cat_x < self.platepar.X_res) &
                           (new_cat_y >= 0) & (new_cat_y < self.platepar.Y_res))
                if self.mask is not None and self.mask.img is not None:
                    if (self.mask.img.shape[0] == self.platepar.Y_res and
                        self.mask.img.shape[1] == self.platepar.X_res):
                        x_int = np.clip(new_cat_x.astype(int), 0, self.mask.img.shape[1] - 1)
                        y_int = np.clip(new_cat_y.astype(int), 0, self.mask.img.shape[0] - 1)
                        not_masked = self.mask.img[y_int, x_int] != 0
                        in_image = in_image & not_masked
                n_catalog_final = np.sum(in_image)
            else:
                n_catalog_final = 0

            # Enable override mode
            self.tab.star_detection.use_override_checkbox.setChecked(True)

            # Compute seasonal headroom: sweep the year to find peak visible star count
            # relative to current, so max_stars accommodates the busiest sky.
            self.status_bar.showMessage("Tuning... computing seasonal variation")
            QtWidgets.QApplication.processEvents()
            peak_ratio, peak_count, current_count = self._computeSeasonalStarVariation(
                self.catalog_stars, jd)
            seasonal_factor = max(peak_ratio, 1.2)  # At least 20% headroom
            print(f"  Seasonal variation: {current_count} stars now, {peak_count} at peak "
                  f"(ratio={peak_ratio:.2f}, using {seasonal_factor:.2f}x)")

            # Set max_stars from the measured raw candidate count scaled by seasonal
            # variation + 15% frame-to-frame buffer, rounded up to nearest 100,
            # clamped to [400, 2000].
            num_candidates = detection_info.get('num_candidates', n_detected * 3)
            self.override_max_stars = int(np.clip(
                np.ceil(num_candidates * seasonal_factor * 1.15 / 100) * 100, 400, 2000))
            print(f"  Raw candidates: {num_candidates}, max_stars set to: {self.override_max_stars}")

            # Update the GUI slider to reflect the new max_stars value
            # First ensure the slider range can accommodate the value
            current_max = self.tab.star_detection.max_stars_slider.maximum()
            if self.override_max_stars > current_max:
                self.tab.star_detection.max_stars_slider.setMaximum(self.override_max_stars)
            self.tab.star_detection.max_stars_slider.setValue(self.override_max_stars)

            # Trigger re-detection with the new parameters
            self.redetectStars()

            # Update catalog star display (includes catalog stars and paired stars)
            self.updateStars()

            # Show result summary
            precision = n_true_pos / n_detected if n_detected > 0 else 0
            result_msg = (
                f"Optimal parameters found:\n\n"
                f"  Intensity Threshold: {best_threshold}\n"
                f"  Segment Radius: {best_segment}\n"
                f"  Catalog LM: {best_lm:.1f}\n\n"
                f"Results:\n"
                f"  Detected stars: {n_detected}\n"
                f"  True positives (within 2px of catalog): {n_true_pos}\n"
                f"  False positives: {n_false_pos}\n"
                f"  Precision: {precision:.1%}\n"
                f"  Catalog stars in FOV: {n_catalog_final}"
            )

            self.status_bar.showMessage(
                f"Tuning complete: {n_true_pos} matched, threshold={best_threshold}, "
                f"radius={best_segment}, LM={best_lm:.1f}")

            print(f"\n  Final: {n_true_pos} true positives, {n_false_pos} false positives, "
                  f"precision={precision:.1%}, catalog LM={best_lm:.1f} ({n_catalog_final} stars)")

            qmessagebox(message=result_msg, title="Tuning Complete", message_type="info")

        finally:

            # Restore button state and config. The tuned values are kept in the overrides, the config keeps the
            #   values it was loaded with, whether the tuning succeeded, was aborted or failed
            self.tab.star_detection.tune_button.setText("Tune")
            self.tab.star_detection.tune_button.setEnabled(True)
            self.config.max_stars = original_max_stars
            self.config.intensity_threshold = original_intensity_threshold
            self.config.segment_radius = original_segment_radius
            self.config.max_feature_ratio = original_max_feature_ratio
            self.config.roundness_threshold = original_roundness_threshold


    def _countTrueFalsePositives(self, ff_name, intensity_threshold, segment_radius,
                                  catalog_x, catalog_y, match_radius=3.0, return_positions=False,
                                  extra_info=None):
        """
        Count true and false positive detections.

        Arguments:
            ff_name: [str] Name of the FF file.
            intensity_threshold: [int] Intensity threshold for detection.
            segment_radius: [int] Segment radius for detection.
            catalog_x: [ndarray] X coordinates of visible catalog stars.
            catalog_y: [ndarray] Y coordinates of visible catalog stars.
            match_radius: [float] Maximum distance in pixels for a match.
            return_positions: [bool] If True, also return true positive coordinates.

        Returns:
            (n_true_pos, n_false_pos, n_detected): Tuple of counts.
            If return_positions=True: (n_true_pos, n_false_pos, n_detected, tp_x, tp_y)
        """
        try:
            # Set detection parameters - must match what redetectStars uses
            self.config.intensity_threshold = intensity_threshold
            self.config.segment_radius = segment_radius
            self.config.max_feature_ratio = self.override_max_feature_ratio
            self.config.roundness_threshold = self.override_roundness_threshold

            # Run star detection
            dark, flat_struct = self.calibrationForFiles()
            star_list = extractStarsFF(
                self.dir_path, ff_name, config=self.config,
                flat_struct=flat_struct, dark=dark, mask=self.mask,
                extra_info=extra_info
            )

            if not star_list or len(star_list[1]) == 0:
                if return_positions:
                    return 0, 0, 0, np.array([]), np.array([])
                return 0, 0, 0

            ff_name_ret, x_arr, y_arr, amplitude, intensity, fwhm_arr, background, snr, saturated = star_list
            x_arr = np.asarray(x_arr, dtype=float)
            y_arr = np.asarray(y_arr, dtype=float)
            fwhm_arr = np.asarray(fwhm_arr, dtype=float)
            n_detected = len(x_arr)

            if n_detected == 0 or len(catalog_x) == 0:
                if return_positions:
                    return 0, 0, 0, np.array([]), np.array([])
                return 0, 0, 0

            # Count matches using KD-tree for fast nearest-neighbor lookup
            # Dynamic match radius based on FWHM - wide stars have less precise centroids
            cat_tree = cKDTree(np.column_stack([catalog_x, catalog_y]))
            det_coords = np.column_stack([x_arr, y_arr])
            nn_dist, _ = cat_tree.query(det_coords, k=1)

            effective_radii = np.maximum(match_radius, 1.5 * fwhm_arr)
            matched = nn_dist <= effective_radii

            n_true_pos = int(np.sum(matched))
            n_false_pos = n_detected - n_true_pos

            if return_positions:
                return n_true_pos, n_false_pos, n_detected, x_arr[matched], y_arr[matched]
            return n_true_pos, n_false_pos, n_detected

        except Exception as e:
            print(f"    Detection error: {e}")
            if return_positions:
                return 0, 0, 0, np.array([]), np.array([])
            return 0, 0, 0


    def _extractStarsCurrentImage(self, ff_name, extra_info=None):
        """ Extract stars from the currently displayed image. Uses extractStarsFF for FF files,
            and extractStars (raw image) for everything else (video, images, etc.).

        Arguments:
            ff_name: [str] Name of the current file.

        Keyword arguments:
            extra_info: [dict] Optional dict to receive extra extraction info.

        Return:
            star_data: [list] List of star tuples in CALSTARS format:
                [(y, x, intensity, amplitude, fwhm, background, snr, saturated_count), ...]
                Empty list if no stars detected.
        """

        from RMS.ExtractStars import extractStars

        dark, flat_struct = self.calibrationForFiles()

        if self.img_handle.input_type == 'ff':
            # For FF files, use the dedicated FF extraction (reads from disk)
            star_list = extractStarsFF(
                self.dir_path,
                ff_name,
                config=self.config,
                flat_struct=flat_struct,
                dark=dark,
                mask=self.mask if hasattr(self, 'mask') else None,
                extra_info=extra_info
            )

            if not star_list or len(star_list) < 2:
                return []

            # extractStarsFF returns: (ff_name, x_arr, y_arr, amplitude, intensity, fwhm, bg, snr, sat)
            ff_name_ret, x_arr, y_arr, amplitude, intensity, fwhm, background, snr, saturated_count = star_list

            # Construct CALSTARS format: Y(0) X(1) IntensSum(2) Ampltd(3) FWHM(4) BgLvl(5) SNR(6) NSatPx(7)
            star_data = list(zip(y_arr, x_arr, intensity, amplitude, fwhm, background, snr, saturated_count))
            return star_data

        else:
            # For video/images/etc., extract stars directly from the currently displayed avepixel
            ff = self.img_handle.ff
            if ff is None:
                print("  No image data loaded")
                return []

            # Get the average pixel image (this is the currently displayed stack)
            img = ff.avepixel.copy().astype(np.float32)

            # Apply dark frame
            if dark is not None:
                from RMS.Routines.Image import applyDark
                img = applyDark(img, dark)

            # Apply flat field
            if flat_struct is not None:
                from RMS.Routines.Image import applyFlat
                img = applyFlat(img, flat_struct)

            # Get the median
            img_median = np.median(img)

            # Check if image is too bright (scale the cutoff to the image bit depth, matching
            # extractStarsFF/extractStarsImgHandle so high-bit-depth data is not wrongly skipped)
            bit_depth = getattr(self.config, 'bit_depth', 8)
            max_global_intensity = getattr(self.config, 'max_global_intensity', 150)*(2**(bit_depth - 8))
            if img_median > max_global_intensity:
                print(f"  Image too bright (median={img_median:.1f} > {max_global_intensity})")
                return []

            # Get mask
            mask = self.mask if hasattr(self, 'mask') else None

            # Run star extraction directly on the image
            status = extractStars(
                img, img_median=img_median,
                mask=mask, gamma=self.config.gamma,
                max_star_candidates=self.config.max_stars,
                border=getattr(self.config, 'border', 10),
                neighborhood_size=self.config.neighborhood_size,
                intensity_threshold=self.config.intensity_threshold,
                segment_radius=self.config.segment_radius,
                roundness_threshold=self.config.roundness_threshold,
                max_feature_ratio=self.config.max_feature_ratio,
                bit_depth=getattr(self.config, 'bit_depth', 8),
                extra_info=extra_info
            )

            if status is False:
                return []

            x_arr, y_arr, amplitude, intensity, fwhm, background, snr, saturated_count = status

            # Construct CALSTARS format
            star_data = list(zip(y_arr, x_arr, intensity, amplitude, fwhm, background, snr, saturated_count))
            return star_data


    def _findSegmentRadiusFromFWHM(self, ff_name, visible_cat_x, visible_cat_y):
        """
        Determine the optimal segment_radius by measuring the FWHM of bright stars.

        Detects bright stars with a generous segment_radius, measures their FWHMs,
        then sets segment_radius to accommodate the widest PSFs. The relationship is:
            segment_radius > 2 * sigma / sqrt(max_feature_ratio)
        where sigma = FWHM / 2.355.

        Uses a multiplier of 1.5x the 90th percentile FWHM to provide margin for
        the Gaussian fit while keeping the segment compact.

        Arguments:
            ff_name: [str] Name of the FF file.
            visible_cat_x: [ndarray] X coordinates of visible catalog stars.
            visible_cat_y: [ndarray] Y coordinates of visible catalog stars.

        Returns:
            (best_segment, n_true_pos, fp_ratio): Tuple of optimal segment radius,
                true positive count and false positive ratio from validation.
        """
        # Use a generous segment_radius (12) to detect bright stars; segment=12 is large
        # enough for almost any stellar PSF.
        probe_segment = 12

        # Probe for bright stars. A hardcoded 8-bit threshold (25) lands far below the noise
        # on high-bit-depth data, flooding the candidate list past max_stars so extractStars
        # returns nothing. Start at least at the camera's configured threshold and escalate
        # until a workable detection comes back. 8-bit configs (threshold ~18-25) are
        # unaffected -- they start at 25 exactly as before.
        base_threshold = max(25, self.config.intensity_threshold)
        probe_thresholds = [base_threshold, 2*base_threshold, 4*base_threshold, 8*base_threshold]

        try:
            # Save and set config
            orig_intensity = self.config.intensity_threshold
            orig_segment = self.config.segment_radius
            self.config.segment_radius = probe_segment
            self.config.max_feature_ratio = self.override_max_feature_ratio
            self.config.roundness_threshold = self.override_roundness_threshold

            # Escalate the threshold until extractStars returns stars. An empty result means
            # either too many candidates (extractStars bails) or none detected; raising the
            # threshold resolves the former, which is the high-bit-depth failure mode.
            star_data = []
            high_threshold = base_threshold
            for high_threshold in probe_thresholds:
                self.config.intensity_threshold = high_threshold
                star_data = self._extractStarsCurrentImage(ff_name)
                if star_data:
                    break

            self.config.intensity_threshold = orig_intensity
            self.config.segment_radius = orig_segment

            if not star_data or len(star_data) == 0:
                print(f"    No bright stars detected (probed thresholds "
                      f"{base_threshold}..{probe_thresholds[-1]}, segment={probe_segment})")
                print(f"    Using default segment_radius=4")
                return 4, 0, 1.0

            # CALSTARS format: Y(0) X(1) IntensSum(2) Ampltd(3) FWHM(4) BgLvl(5) SNR(6) NSatPx(7)
            star_data_arr = np.array(star_data)
            x_arr = star_data_arr[:, 1].astype(float)
            y_arr = star_data_arr[:, 0].astype(float)
            fwhm_arr = star_data_arr[:, 4].astype(float)
            n_detected = len(x_arr)

            # Identify true positives (match to catalog)
            match_radius = 3.0
            matched_fwhms = []
            n_true_pos = 0
            for det_x, det_y, det_fwhm in zip(x_arr, y_arr, fwhm_arr):
                effective_radius = max(match_radius, 1.5 * det_fwhm)
                distances = np.sqrt((visible_cat_x - det_x)**2 + (visible_cat_y - det_y)**2)
                if np.min(distances) <= effective_radius:
                    n_true_pos += 1
                    matched_fwhms.append(det_fwhm)

            n_false_pos = n_detected - n_true_pos
            fp_ratio = n_false_pos / n_detected if n_detected > 0 else 1.0

            print(f"    Probe detection (threshold={high_threshold}, segment={probe_segment}): "
                  f"{n_detected} detected, {n_true_pos} matched catalog")

            if len(matched_fwhms) < 3:
                # Too few matched stars for reliable FWHM statistics
                # Use all detected stars' FWHMs as fallback
                all_fwhms = np.array(fwhm_arr)
                if len(all_fwhms) > 0:
                    fwhm_90 = np.percentile(all_fwhms, 90)
                    print(f"    Few catalog matches ({len(matched_fwhms)}), "
                          f"using all {len(all_fwhms)} detections for FWHM")
                else:
                    print(f"    No FWHM data available, using default segment_radius=4")
                    return 4, n_true_pos, fp_ratio
            else:
                all_fwhms = np.array(matched_fwhms)
                fwhm_90 = np.percentile(all_fwhms, 90)

            fwhm_median = np.median(all_fwhms)
            fwhm_max = np.max(all_fwhms)

            # Compute segment_radius from FWHM
            # Need: segment_radius > 2 * sigma / sqrt(max_feature_ratio)
            # sigma = FWHM / 2.355
            # With 1.5x margin for robust fitting:
            max_feature_ratio = getattr(self.config, 'max_feature_ratio', 0.8)
            sigma_90 = fwhm_90 / 2.355
            min_segment = 2 * sigma_90 / np.sqrt(max_feature_ratio)
            best_segment = int(np.ceil(min_segment * 1.5))

            # Clamp to valid range [4, 20]
            best_segment = max(4, min(20, best_segment))

            print(f"    FWHM stats ({len(all_fwhms)} stars): "
                  f"median={fwhm_median:.1f}, 90th={fwhm_90:.1f}, max={fwhm_max:.1f} px")
            print(f"    min segment for 90th FWHM: {min_segment:.1f} px "
                  f"(with 1.5x margin: {min_segment * 1.5:.1f})")
            print(f"\n  Selected segment_radius: {best_segment} "
                  f"(from 1.5x FWHM-derived minimum)")

            return best_segment, n_true_pos, fp_ratio

        except Exception as e:
            print(f"    FWHM measurement error: {type(e).__name__}: {e}")
            traceback.print_exc()
            return 4, 0, 1.0


    def _findOptimalThreshold(self, results):
        """
        Find the optimal intensity threshold from sweep results using the Kneedle
        algorithm to detect the "knee" in the false positive curve.

        The Kneedle algorithm finds the point of maximum curvature in the false
        positive curve — where noise transitions from gradual to rapid increase.
        This is the same inflection point a human would visually identify, without
        requiring any tunable parameters.

        Algorithm:
        1. Plot false_pos vs index (decreasing threshold)
        2. Normalize both axes to [0, 1]
        3. Draw a line from the first point to the last point
        4. Find the point with maximum perpendicular distance from that line

        Arguments:
            results: List of (threshold, n_true_pos, n_false_pos, n_detected) tuples,
                    sorted from high threshold to low.

        Returns:
            optimal_threshold: [int] The selected threshold value.
        """
        if not results:
            return 20  # Default fallback

        # Filter to results with detections
        valid = [(t, tp, fp, det) for t, tp, fp, det in results if det > 0]
        if not valid:
            return 20

        # Extract false positive counts
        thresholds = [t for t, tp, fp, det in valid]
        false_pos = [fp for t, tp, fp, det in valid]
        true_pos = [tp for t, tp, fp, det in valid]

        # If all false positives are 0, just pick the lowest threshold (most stars)
        if max(false_pos) == 0:
            best = valid[-1]
            print(f"    -> No false positives detected, using lowest threshold")
            print(f"    -> Selected: threshold={best[0]}, true_pos={best[1]}, "
                  f"false_pos={best[2]}, precision=100%")
            return best[0]

        # If the curve is too short for meaningful knee detection, use the last valid point
        if len(valid) < 3:
            best = valid[-1]
            prec = best[1] / best[3] if best[3] > 0 else 0
            print(f"    -> Too few data points, using threshold={best[0]}")
            print(f"    -> Selected: threshold={best[0]}, true_pos={best[1]}, "
                  f"false_pos={best[2]}, precision={prec:.0%}")
            return best[0]

        # Kneedle algorithm on the false positive curve
        x = np.arange(len(valid), dtype=float)
        y = np.array(false_pos, dtype=float)

        # Normalize to [0, 1]
        x_range = x.max() - x.min()
        y_range = y.max() - y.min()

        if x_range == 0 or y_range == 0:
            # Degenerate case — constant false positives
            best = valid[-1]
            prec = best[1] / best[3] if best[3] > 0 else 0
            print(f"    -> Constant false positives, using threshold={best[0]}")
            print(f"    -> Selected: threshold={best[0]}, true_pos={best[1]}, "
                  f"false_pos={best[2]}, precision={prec:.0%}")
            return best[0]

        x_norm = (x - x.min()) / x_range
        y_norm = (y - y.min()) / y_range

        # Line from first point to last point
        x0, y0 = x_norm[0], y_norm[0]
        x1, y1 = x_norm[-1], y_norm[-1]

        # Perpendicular distance from each point to the line
        # Line equation: a*x + b*y + c = 0
        a = y1 - y0
        b = -(x1 - x0)
        c = x1 * y0 - x0 * y1
        denom = np.sqrt(a**2 + b**2)

        distances = np.abs(a * x_norm + b * y_norm + c) / denom

        # The knee is the point with maximum distance from the diagonal
        knee_idx = np.argmax(distances)

        best_threshold = thresholds[knee_idx]
        best_tp = true_pos[knee_idx]
        best_fp = false_pos[knee_idx]
        best_det = valid[knee_idx][3]

        prec = best_tp / best_det if best_det > 0 else 0
        print(f"    -> Kneedle: knee at index {knee_idx}/{len(valid)-1} "
              f"(distance={distances[knee_idx]:.3f})")
        print(f"    -> Selected: threshold={best_threshold}, true_pos={best_tp}, "
              f"false_pos={best_fp}, precision={prec:.0%}")

        return best_threshold


    def _computeSeasonalStarVariation(self, catalog_stars, current_jd):
        """Compute the ratio of peak-to-current visible star count across all seasons.

        Sweeps 24 evenly-spaced sidereal times (one full year) to find the maximum
        number of catalog stars visible in the FOV for this station's pointing.

        Arguments:
            catalog_stars: [ndarray] Deep catalog array (ra, dec, mag).
            current_jd: [float] Julian date of the current observation.

        Returns:
            (peak_ratio, peak_count, current_count): [tuple]
                peak_ratio: peak visible stars / current visible stars.
                peak_count: maximum visible star count across the year.
                current_count: visible star count at the current JD.
        """
        pp = self.platepar
        fov_radius = getFOVSelectionRadius(pp)

        def _count_visible(jd):
            """Count catalog stars visible in the image at a given JD."""
            # Get RA/Dec of FOV center at this JD
            img_time = jd2Date(jd)
            _, ra_c, dec_c, _ = xyToRaDecPP(
                [img_time], [pp.X_res / 2], [pp.Y_res / 2], [1], pp,
                extinction_correction=False)
            ra_c, dec_c = ra_c[0], dec_c[0]

            # Pre-filter catalog to FOV region
            _, subset = subsetCatalog(
                catalog_stars, ra_c, dec_c, jd, pp.lat, pp.lon,
                fov_radius, 99.0, remove_under_horizon=True)
            if len(subset) == 0:
                return 0

            # Project to image coordinates
            cat_x, cat_y, _ = getCatalogStarsImagePositions(
                np.array(subset), jd, pp)
            in_image = ((cat_x >= 0) & (cat_x < pp.X_res) &
                        (cat_y >= 0) & (cat_y < pp.Y_res))

            # Apply mask if available
            if self.mask is not None and self.mask.img is not None:
                if (self.mask.img.shape[0] == pp.Y_res and
                        self.mask.img.shape[1] == pp.X_res):
                    x_int = np.clip(cat_x.astype(int), 0, self.mask.img.shape[1] - 1)
                    y_int = np.clip(cat_y.astype(int), 0, self.mask.img.shape[0] - 1)
                    in_image = in_image & (self.mask.img[y_int, x_int] != 0)

            return int(np.sum(in_image))

        # Count at current JD
        current_count = _count_visible(current_jd)

        # Sweep 24 points across a full year (~15.2 days apart)
        peak_count = current_count
        for i in range(24):
            sweep_jd = current_jd + i * (365.25 / 24)
            count = _count_visible(sweep_jd)
            if count > peak_count:
                peak_count = count

        if current_count > 0:
            peak_ratio = peak_count / current_count
        else:
            peak_ratio = 2.0  # Fallback if current count is 0

        return peak_ratio, peak_count, current_count

    def _findOptimalCatalogLM(self, jd, detected_x, detected_y, target_matches, match_radius=2.0):
        """
        Find the catalog limiting magnitude where catalog stars match the detected
        true positive positions. Uses coarse then fine search to find peak matches.

        Arguments:
            jd: [float] Julian date for the current image.
            detected_x: [ndarray] X coordinates of detected true positive stars.
            detected_y: [ndarray] Y coordinates of detected true positive stars.
            target_matches: [int] Target number of matches (true positives found).
            match_radius: [float] Match radius in pixels.

        Returns:
            optimal_lm: [float] The catalog limiting magnitude.
        """
        def count_matches_at_lm(test_lm):
            """Count how many detected stars match catalog at given LM."""
            test_catalog = self.readCatalogStars(test_lm)
            if test_catalog is None or len(test_catalog) == 0:
                return 0, 0

            # Filter catalog to stars actually in front of camera (prevent back-projection)
            # Use angular distance in celestial coordinates, not self.filterCatalogStarsInsideFOV
            # which incorrectly uses self.cat_lim_mag instead of the test catalog's LM
            # The cone is centred on the image centre at the time of this image (J2000, the frame of the
            #   catalog), with the FOV radius plus a margin
            in_fov = catalogInFOVMask(test_catalog[:, 0], test_catalog[:, 1], self.platepar, jd)
            test_catalog = test_catalog[in_fov]

            if len(test_catalog) == 0:
                return 0, 0

            cat_x, cat_y, _ = getCatalogStarsImagePositions(test_catalog, jd, self.platepar)

            in_image = ((cat_x >= 0) & (cat_x < self.platepar.X_res) &
                       (cat_y >= 0) & (cat_y < self.platepar.Y_res))

            if self.mask is not None and self.mask.img is not None:
                if (self.mask.img.shape[0] == self.platepar.Y_res and
                    self.mask.img.shape[1] == self.platepar.X_res):
                    x_int = np.clip(cat_x.astype(int), 0, self.mask.img.shape[1] - 1)
                    y_int = np.clip(cat_y.astype(int), 0, self.mask.img.shape[0] - 1)
                    not_masked = self.mask.img[y_int, x_int] != 0
                    in_image = in_image & not_masked

            visible_cat_x = cat_x[in_image]
            visible_cat_y = cat_y[in_image]

            # Use KD-tree for fast nearest-neighbor matching
            if len(visible_cat_x) == 0:
                return 0, 0

            cat_tree = cKDTree(np.column_stack([visible_cat_x, visible_cat_y]))
            det_coords = np.column_stack([detected_x, detected_y])
            nn_dist, _ = cat_tree.query(det_coords, k=1)
            n_matched = int(np.sum(nn_dist <= match_radius))

            return n_matched, len(visible_cat_x)

        # Coarse pass: 0.5 mag steps with early exit on diminishing returns
        print("    Coarse pass (0.5 mag steps):")
        coarse_lm_values = np.arange(3.0, 10.1, 0.5)

        # The search alone never pulls in the full GMN catalog, unless the detected stars show a deep
        #   station. Checked before loading, as the guards below run after.
        max_auto_lm = StarCatalog.automaticCatalogLimMag(self.config, 10.0,
                                                         detected_lim_mag=self.detectedStarsLimMag())
        coarse_lm_values = coarse_lm_values[coarse_lm_values <= max_auto_lm + 1e-6]

        # Guardrails so a bad/uncalibrated platepar can't drive the LM to the max chasing
        #   coincidental matches: never explore a catalog deeper than COST_CEILING cat/match per
        #   added match (spurious), nor larger than CATALOG_CAP stars (cause-agnostic bound).
        COST_CEILING = 100      # catalog stars per added match above which a match is coincidental
        CATALOG_CAP = 8000      # max catalog stars to consider during the LM search

        prev_matched, prev_catalog = 0, 0
        best_lm = coarse_lm_values[0]
        best_matches = 0
        prev_costs = []  # track costs for knee detection

        for i, test_lm in enumerate(coarse_lm_values):
            n_matched, n_catalog = count_matches_at_lm(test_lm)

            # Hard catalog-count cap: stop before pulling in an absurd catalog
            if n_catalog > CATALOG_CAP:
                print(f"    -> Catalog cap reached at LM={test_lm:.1f} "
                      f"({n_catalog} > {CATALOG_CAP} stars); stopping")
                break

            # Calculate diminishing returns metrics
            match_gain = n_matched - prev_matched
            catalog_gain = n_catalog - prev_catalog
            coverage = n_matched / target_matches if target_matches > 0 else 0

            if i == 0:
                print(f"      LM={test_lm:.1f}: {n_matched}/{target_matches} matched ({n_catalog} cat stars)")
            elif match_gain > 0:
                cost = catalog_gain / match_gain
                print(f"      LM={test_lm:.1f}: {n_matched}/{target_matches} ({coverage:.0%}), "
                      f"+{match_gain} matches, cost={cost:.0f} cat/match")

                # Absolute cost ceiling: a match that costs this many catalog stars is coincidental,
                #   not real. Applied even with <2 prior costs, which is exactly the sparse-match
                #   case (bad platepar) that the relative knee below cannot catch.
                if cost > COST_CEILING:
                    print(f"    -> Spurious match at LM={test_lm:.1f} "
                          f"(cost={cost:.0f} > {COST_CEILING} cat/match); stopping")
                    break

                # Detect cost knee: cost jumps dramatically relative to prior steps
                if len(prev_costs) >= 2:
                    median_cost = np.median(prev_costs)
                    if cost > max(50, 10 * median_cost):
                        print(f"    -> Cost knee at LM={test_lm:.1f} "
                              f"(cost={cost:.0f} vs prior median={median_cost:.0f})")
                        break

                prev_costs.append(cost)

                # Early exit if coverage is very high (>98%)
                if coverage >= 0.98:
                    print(f"    -> {coverage:.0%} coverage at LM={test_lm:.1f}, stopping")
                    best_lm = test_lm
                    best_matches = n_matched
                    break

                # Only update best when there's actual gain
                best_lm = test_lm
                best_matches = n_matched
            else:
                print(f"      LM={test_lm:.1f}: {n_matched}/{target_matches} ({coverage:.0%}), no gain")
                if coverage >= 0.98:
                    print(f"    -> {coverage:.0%} coverage with no gain, stopping at LM={best_lm:.1f}")
                    break

            prev_matched, prev_catalog = n_matched, n_catalog

        # Fine pass: 0.1 mag steps around the found LM
        print(f"    Fine pass (0.1 mag steps around {best_lm:.1f}):")
        fine_lm_values = np.arange(best_lm - 0.3, best_lm + 0.4, 0.1)
        fine_lm_values = fine_lm_values[(fine_lm_values >= 3.0) & (fine_lm_values <= max_auto_lm + 1e-6)]

        fine_results = []
        for test_lm in fine_lm_values:
            n_matched, n_catalog = count_matches_at_lm(test_lm)
            fine_results.append((test_lm, n_matched, n_catalog))
            print(f"      LM={test_lm:.1f}: {n_matched}/{target_matches} matched ({n_catalog} cat stars)")

        # Pick the LM with best matches in the fine range
        final_lm = best_lm
        final_matches = best_matches
        for test_lm, n_matched, n_catalog in fine_results:
            if n_matched > final_matches:
                final_lm = test_lm
                final_matches = n_matched

        # Success gate: a good calibration often detects many stars fainter than the cost-effective
        #   catalog LM, so a low coverage *fraction* is normal (the faint detections legitimately
        #   have no bright catalog counterpart). Only fail if too few real (low-cost) matches were
        #   found in absolute terms to align on. The spurious / bad-platepar cases are already
        #   stopped by the cost ceiling and the Phase 1/2 precision gates upstream.
        min_matches = 5
        if final_matches < min_matches:
            print(f"    -> Only {final_matches} reliable matches found (< {min_matches}); "
                  f"no reliable catalog LM")
            return None

        print(f"    -> Selected LM={final_lm:.1f} with {final_matches} matches")
        return final_lm


    def _writeStarDetectionConfig(self, config_path, catalog_mag_limit=None, backup=True):
        """ Write the star detection override parameters to the given config file, backing it up first.

            Preserves comments and formatting by doing surgical line updates (see updateConfigLines).
            Missing keys and sections are appended. Errors are not caught: the caller must report them
            and must not treat the settings as saved.

        Arguments:
            config_path: [str] Path to the config file to update.

        Keyword arguments:
            catalog_mag_limit: [float] Catalog limiting magnitude to write. None (default) leaves
                the one in the config alone.
            backup: [bool] Copy an existing file to a timestamped backup before changing it. True by
                default.

        Return:
            backup_path: [str] Path of the backup, None if no backup was made.
        """

        from datetime import datetime

        # The file that is really written: replacing a symlinked config by name would swap the link itself
        #   for a regular file and leave the file it points to unchanged
        real_config_path = os.path.realpath(config_path)

        # Refuse a config that is not writable. The atomic replace below would otherwise succeed in a
        #   writable folder and silently replace a config the user made read-only
        if os.path.exists(real_config_path) and (not os.access(real_config_path, os.W_OK)):
            raise PermissionError("The config file is not writable: {:s}".format(real_config_path))

        # Backup existing config before overwriting. A failed backup aborts the write
        backup_path = None
        if backup and os.path.exists(config_path):
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            base, ext = os.path.splitext(config_path)
            backup_path = "{}.bak.{}{}".format(base, timestamp, ext)
            shutil.copy2(config_path, backup_path)
            print("Config backed up to:", backup_path)

        # Values to update: (section, key, value)
        updates = {
            "StarExtraction": {
                "intensity_threshold": str(self.override_intensity_threshold),
                "segment_radius": str(self.override_segment_radius),
                "max_stars": str(self.configMaxStars()),
                "neighborhood_size": str(self.override_neighborhood_size),
                "max_feature_ratio": str(self.override_max_feature_ratio),
                "roundness_threshold": str(self.override_roundness_threshold),
            },
        }

        # The LM is only written when the tuner found one and the user asked to keep it. Writing it
        #   on every save would shift the LM that recalibration matches stars at, save after save.
        if catalog_mag_limit is not None:
            updates["Calibration"] = {"catalog_mag_limit": "{:.1f}".format(catalog_mag_limit)}

        # Read the existing file. newline='' keeps the line endings (CRLF stays CRLF), and the encoding
        #   is the one RMS reads the config with
        if os.path.exists(config_path):
            with open(config_path, 'r', newline='', encoding='utf-8') as f:
                lines = f.readlines()
        else:
            lines = []

        # Set the new values in the lines
        new_lines = updateConfigLines(lines, updates)

        # Write back through a temporary file next to the real file, so a failed write never leaves a
        #   truncated config behind
        tmp_path = real_config_path + ".tmp"
        try:
            with open(tmp_path, 'w', newline='', encoding='utf-8') as f:
                f.writelines(new_lines)

            # Keep the permissions of the config
            if os.path.exists(real_config_path):
                shutil.copymode(real_config_path, tmp_path)

            # Replace the config only once the new content is complete
            os.replace(tmp_path, real_config_path)

        # Never leave the temporary file behind
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

        # Report the saved values
        print(f"Saved star detection settings to: {config_path}")
        print(f"  intensity_threshold: {self.override_intensity_threshold}")
        print(f"  segment_radius: {self.override_segment_radius}")
        print(f"  max_stars: {self.configMaxStars()}")
        if catalog_mag_limit is not None:
            print(f"  catalog_mag_limit: {catalog_mag_limit:.1f}")

        qmessagebox(message=f"Star detection settings saved to:\n{config_path}",
                   title="Settings Saved", message_type="info")

        return backup_path


    ###################################################################################################
    # MASK DRAWING METHODS
    ###################################################################################################

    def initMaskFromFile(self):
        """Auto-load mask.bmp if present, else clear any mask carried over from a previous station.

        Must be called after the new station's image handle is in place, since the mask is rendered
        against the current image dimensions. On the first call, a mask given at startup is edited
        instead of being cleared when the data directory has no mask.bmp.
        """

        # The startup mask is only a fallback for the first initialization, later calls are station changes
        startup_mask = getattr(self, 'startup_mask', None)
        self.startup_mask = None

        # Reset ALL mask state - critical when switching stations/directories. Clearing only the
        #   paint layer (not the polygons or the rendered overlay) left the previous station's mask
        #   visible whenever the new station had no mask file.
        if self.mask_brush_mode:
            self._exitBrushMode()
        self.mask_polygons = []
        self.mask_current_polygon = []
        self.mask_paint_layer = None
        self.mask_brush_stroke_history = []
        self.mask_brush_redo_history = []
        self.tab.mask.setUndoEnabled(False)

        mask_path = os.path.join(self.dir_path, "mask.bmp")
        mask_loaded = os.path.exists(mask_path) and self.loadMaskFromFile(mask_path)
        if not mask_loaded:
            # No valid mask.bmp in the data directory, but a mask of the image size was given at startup
            if self.maskFitsImage(startup_mask):
                self.loadMaskImage(np.array(startup_mask.img, dtype=np.uint8))
            else:
                # No mask for this station - clear any leftover overlay/outlines from the previous one
                self.updateMaskDisplay()

        # Sync the detection mask to the loaded-or-cleared state so it doesn't leak across stations
        if self.img.data is not None:
            self.mask = MaskStructure(self.generateMaskImage())

    def toggleMaskDrawMode(self):
        """Toggle mask polygon drawing mode."""
        self.mask_draw_mode = self.tab.mask.draw_button.isChecked()
        if self.mask_draw_mode:
            self.mask_current_polygon = []
            if self.mask_brush_mode:
                self._exitBrushMode()
            self.spectral_type_text_list.setInteractionEnabled(False)
        else:
            if len(self.mask_current_polygon) >= 3:
                self.mask_polygons.append(self.mask_current_polygon.copy())
                self.tab.mask.setUnsaved(True)
            self.mask_current_polygon = []
            self.tab.mask.setDrawMode(False)
            self.spectral_type_text_list.setInteractionEnabled(True)
        self.updateMaskDisplay()
        self._updateMaskStatus()

    def toggleMaskBrushMode(self):
        """Toggle mask brush painting mode."""
        self.mask_brush_mode = self.tab.mask.brush_button.isChecked()

        if self.mask_brush_mode:

            # Close any polygon currently being drawn before entering brush mode
            if self.mask_draw_mode:
                if len(self.mask_current_polygon) >= 3:
                    self.mask_polygons.append(self.mask_current_polygon.copy())
                    self.tab.mask.setUnsaved(True)
                self.mask_current_polygon = []
                self.mask_draw_mode = False
                self.tab.mask.setDrawMode(False)

            self.brush_cursor.setRadius(self.mask_brush_radius)
            self.brush_cursor.show()

            # Disable star-label hyperlinks so clicks go to brush painting
            self.spectral_type_text_list.setInteractionEnabled(False)

        else:
            self._exitBrushMode()
            self.spectral_type_text_list.setInteractionEnabled(True)

        self.updateMaskDisplay()
        self._updateMaskStatus()

    def _exitBrushMode(self):
        """Deactivate brush painting and reset all brush interaction state."""
        self.mask_brush_mode = False
        self.mask_brush_painting = False
        self.mask_brush_erasing = False
        self.mask_brush_last_pos = None
        self.brush_cursor.hide()
        self.tab.mask.setBrushMode(False)
        self.updatePanningEnabled()

    def isMaskTabCurrent(self):
        """ Check whether the Mask tab is the currently open tab.

        Return:
            [bool] True if the Mask tab exists and is open.
        """

        if not (hasattr(self, 'tab') and hasattr(self.tab, 'mask')):
            return False

        return self.tab.currentIndex() == self.tab.indexOf(self.tab.mask)

    def updatePanningEnabled(self):
        """ Enable or disable panning the image frame with a mouse drag.

        Panning has to be disabled whenever a mouse drag is used for painting instead of navigating,
        i.e. when editing the mask or when coloring photometry pixels in the manual reduction mode.

        Disabling panning is done by setting the panning_enabled flag on the custom ViewBox, which
        makes it accept the mouse press itself. The press is then never handed to pyqtgraph's drag
        machinery, so neither the left-drag pan nor the right-drag zoom is generated.
        """

        block_panning = False

        # Block panning while the mask tab is open, as drags are used for polygon and brush editing
        if self.isMaskTabCurrent():
            block_panning = True

        # Block panning while the mask brush is active
        if getattr(self, 'mask_brush_mode', False):
            block_panning = True

        # Block panning while coloring photometry pixels in the manual reduction mode (SHIFT held
        #   down puts the cursor into mode 2)
        cursor = getattr(self, 'cursor', None)
        if (self.mode == 'manualreduction') and (cursor is not None) and (cursor.mode == 2):
            block_panning = True

        self.img_frame.panning_enabled = not block_panning

    def addMaskPoint(self, x, y):
        """Add a point to the current polygon being drawn."""
        # Get image dimensions - shape[0] is X, shape[1] is Y in this codebase
        max_x = self.img.data.shape[0] - 1
        max_y = self.img.data.shape[1] - 1

        # Snap to edges if within threshold or outside bounds
        snap_threshold = 15
        if x < snap_threshold:
            x = 0
        elif x > max_x - snap_threshold:
            x = max_x
        if y < snap_threshold:
            y = 0
        elif y > max_y - snap_threshold:
            y = max_y

        # Clamp to valid bounds
        x = np.clip(x, 0, max_x)
        y = np.clip(y, 0, max_y)

        self.mask_current_polygon.append((x, y))
        self.updateMaskDisplay()
        self.tab.mask.updateStatus(len(self.mask_polygons), len(self.mask_current_polygon),
                                           has_brush_strokes=self._hasBrushStrokes())

    def closeMaskPolygon(self):
        """Close the current polygon and add it to the list."""
        if len(self.mask_current_polygon) >= 3:
            self.mask_polygons.append(self.mask_current_polygon.copy())
            self.tab.mask.setUnsaved(True)
        self.mask_current_polygon = []
        self.mask_draw_mode = False
        self.tab.mask.setDrawMode(False)
        self.updateMaskDisplay()
        self._updateMaskStatus()

    def clearMaskPolygons(self):
        """Clear all mask polygons and the paint layer (full visual reset)."""
        self.mask_polygons = []
        self.mask_current_polygon = []
        self.mask_draw_mode = False
        self.mask_dragging_vertex = None
        self.mask_paint_layer = None
        self.mask_brush_stroke_history = []
        self.mask_brush_redo_history = []
        self.tab.mask.setDrawMode(False)
        self.tab.mask.setUndoEnabled(False)
        self.tab.mask.setUnsaved(True)
        self.updateMaskDisplay()
        self._updateMaskStatus()

    def setBrushSize(self, size):
        """Set brush radius from slider."""
        self.mask_brush_radius = size
        self.brush_cursor.setRadius(size)

    def _paintLayerSnapshot(self):
        """ Take a compressed snapshot of the paint layer for the brush undo and redo history.

        Return:
            snapshot: [tuple] (shape, zlib-compressed bytes), or None when the paint layer doesn't exist yet,
                so that restoring it gives a clean slate.
        """

        # No paint layer yet
        if self.mask_paint_layer is None:
            return None

        # The compressed paint layer with its shape
        return (self.mask_paint_layer.shape, zlib.compress(self.mask_paint_layer.tobytes()))

    def _restorePaintLayerSnapshot(self, snapshot):
        """ Restore the paint layer from a snapshot taken by _paintLayerSnapshot.

        Arguments:
            snapshot: [tuple] (shape, zlib-compressed bytes), or None for no paint layer.
        """

        # No paint layer in the snapshot
        if snapshot is None:
            self.mask_paint_layer = None

        # Decompress the paint layer
        else:
            shape, data = snapshot
            # frombuffer returns a read-only view, so .copy() is required
            self.mask_paint_layer = np.frombuffer(
                zlib.decompress(data), dtype=np.uint8).reshape(shape).copy()

    def brushStrokeBegin(self):
        """Save a compressed undo snapshot before a new brush stroke begins.

        Snapshots are stored as (shape, zlib-compressed bytes) tuples.
        None is stored when the paint layer doesn't exist yet, so undoing
        the very first stroke restores a clean slate.

        A new stroke clears the redo history, as in any editor.
        """

        # The paint layer before the stroke
        snapshot = self._paintLayerSnapshot()

        self.mask_brush_stroke_history.append(snapshot)

        # Drop oldest entry when the history depth limit is reached
        if len(self.mask_brush_stroke_history) > self.mask_brush_max_undo:
            self.mask_brush_stroke_history.pop(0)

        # The undone strokes cannot be redone on top of the new one
        self.mask_brush_redo_history = []

        self.tab.mask.setUndoEnabled(True)

    def brushPaintAt(self, x, y):
        """Paint or erase a circle at (x, y), interpolating from the last position.

        Paint layer pixel encoding:
            0 = untouched (transparent to the polygon layer)
            1 = painted (masked, shown red in overlay)
            2 = erased  (unmasked, overrides any polygon beneath)

        Note: img.data is stored (width, height) in this codebase (shape[0]=X, shape[1]=Y),
        so the paint layer is allocated as (height, width) to match OpenCV convention.
        """
        if self.img.data is None:
            return

        # shape[0] is X (width), shape[1] is Y (height) — see codebase convention
        img_width = self.img.data.shape[0]
        img_height = self.img.data.shape[1]

        if self.mask_paint_layer is None:
            self.mask_paint_layer = np.zeros((img_height, img_width), dtype=np.uint8)

        value = 2 if self.mask_brush_erasing else 1
        radius = int(self.mask_brush_radius)
        center = (int(round(x)), int(round(y)))

        if self.mask_brush_last_pos is not None:
            # Draw a thick line from the previous position to fill gaps between mouse events
            cv2.line(self.mask_paint_layer, self.mask_brush_last_pos, center,
                     value, thickness=radius * 2)
        else:
            # First point of a new stroke: draw a single filled circle
            cv2.circle(self.mask_paint_layer, center, radius, value, -1)

        self.mask_brush_last_pos = center
        self.updateMaskOverlayImage()

    def undoBrushStroke(self):
        """Undo the last brush stroke by restoring the previous snapshot. The undone stroke can be redone
        (see redoBrushStroke)."""
        if not self.mask_brush_stroke_history:
            return

        snapshot = self.mask_brush_stroke_history.pop()

        # Keep the paint layer with the stroke, so the stroke can be redone
        self.mask_brush_redo_history.append(self._paintLayerSnapshot())

        # Restore the paint layer from before the stroke (None before the very first stroke: the paint layer
        #   was empty)
        self._restorePaintLayerSnapshot(snapshot)

        self.tab.mask.setUnsaved(True)
        self.tab.mask.setUndoEnabled(len(self.mask_brush_stroke_history) > 0)
        self.updateMaskOverlayImage()

    def redoBrushStroke(self):
        """Redo the last undone brush stroke by restoring the snapshot taken when it was undone."""

        # Nothing undone to redo
        if not self.mask_brush_redo_history:
            return

        snapshot = self.mask_brush_redo_history.pop()

        # The paint layer without the stroke goes back to the undo history, so the stroke can be undone again
        self.mask_brush_stroke_history.append(self._paintLayerSnapshot())

        # Restore the paint layer with the stroke
        self._restorePaintLayerSnapshot(snapshot)

        self.tab.mask.setUnsaved(True)
        self.tab.mask.setUndoEnabled(True)
        self.updateMaskOverlayImage()

    def clearBrushStrokes(self):
        """Clear all brush paint strokes."""
        self.mask_paint_layer = None
        self.mask_brush_stroke_history = []
        self.mask_brush_redo_history = []
        self.tab.mask.setUndoEnabled(False)
        self.tab.mask.setUnsaved(True)
        self.updateMaskDisplay()
        self._updateMaskStatus()

    def _hasBrushStrokes(self):
        """Check if there are any brush strokes on the paint layer."""
        return self.mask_paint_layer is not None and np.any(self.mask_paint_layer != 0)

    def _updateMaskStatus(self):
        """Update mask tab status label with polygon + brush info."""
        self.tab.mask.updateStatus(len(self.mask_polygons),
                                    has_brush_strokes=self._hasBrushStrokes())

    def invertMaskPolygons(self):
        """ Invert the current mask exactly: the mask image is inverted and converted to new polygons, with the
            pixels the polygons don't reproduce in the paint layer. The brush undo history is dropped, as the
            strokes are part of the new polygons and paint layer. """

        if self.img.data is None:
            return

        # Invert the mask image (0 = masked, 255 = unmasked), so the masked and the unmasked pixels swap
        #   exactly, including the holes of the masked regions and the brush strokes
        inverted_mask_img = 255 - self.generateMaskImage()

        # Convert it to editable polygons, with the pixels the polygons don't reproduce in the paint layer
        self.mask_polygons, self.mask_paint_layer = decomposeMaskImage(inverted_mask_img)
        self.mask_current_polygon = []

        print(f"Mask inverted: {len(self.mask_polygons)} new polygon(s) created.")

        self.mask_brush_stroke_history = []
        self.mask_brush_redo_history = []
        self.tab.mask.setUndoEnabled(False)
        self.tab.mask.setUnsaved(True)
        self.updateMaskDisplay()
        self._updateMaskStatus()

    def findNearestMaskVertex(self, x, y, threshold=15):
        """Find the nearest vertex to (x, y) within threshold.
        Returns ('current', idx) for current polygon or (poly_idx, vert_idx) for completed polygons.
        """
        min_dist = threshold
        result = None

        # Check current polygon vertices
        for i, (vx, vy) in enumerate(self.mask_current_polygon):
            dist = np.hypot(x - vx, y - vy)
            if dist < min_dist:
                min_dist = dist
                result = ('current', i)

        # Check completed polygon vertices
        for poly_idx, polygon in enumerate(self.mask_polygons):
            for vert_idx, (vx, vy) in enumerate(polygon):
                dist = np.hypot(x - vx, y - vy)
                if dist < min_dist:
                    min_dist = dist
                    result = (poly_idx, vert_idx)

        return result

    def findNearestMaskEdge(self, x, y, threshold=15):
        """Find the nearest edge to (x, y) within threshold.
        Returns (poly_idx, insert_idx) where insert_idx is the index to insert a new vertex,
        or ('current', insert_idx) for the current polygon being drawn.
        """
        min_dist = threshold
        result = None

        def pointToSegmentDist(px, py, x1, y1, x2, y2):
            """Calculate distance from point (px, py) to line segment (x1,y1)-(x2,y2)."""
            # Vector from segment start to point
            dx, dy = px - x1, py - y1
            # Segment vector
            sx, sy = x2 - x1, y2 - y1
            # Segment length squared
            seg_len_sq = sx*sx + sy*sy
            if seg_len_sq == 0:
                return np.hypot(dx, dy)  # Degenerate segment
            # Parameter t for projection onto segment (clamped to [0,1])
            t = max(0, min(1, (dx*sx + dy*sy) / seg_len_sq))
            # Closest point on segment
            closest_x = x1 + t * sx
            closest_y = y1 + t * sy
            return np.hypot(px - closest_x, py - closest_y)

        # Check current polygon edges (if has at least 2 points)
        if len(self.mask_current_polygon) >= 2:
            for i in range(len(self.mask_current_polygon) - 1):
                x1, y1 = self.mask_current_polygon[i]
                x2, y2 = self.mask_current_polygon[i + 1]
                dist = pointToSegmentDist(x, y, x1, y1, x2, y2)
                if dist < min_dist:
                    min_dist = dist
                    result = ('current', i + 1)  # Insert after vertex i

        # Check completed polygon edges
        for poly_idx, polygon in enumerate(self.mask_polygons):
            if len(polygon) >= 2:
                for i in range(len(polygon)):
                    x1, y1 = polygon[i]
                    x2, y2 = polygon[(i + 1) % len(polygon)]  # Wrap around for closed polygon
                    dist = pointToSegmentDist(x, y, x1, y1, x2, y2)
                    if dist < min_dist:
                        min_dist = dist
                        result = (poly_idx, i + 1)  # Insert after vertex i

        return result

    def insertMaskVertex(self, edge_ref, x, y):
        """Insert a new vertex at position (x, y) at the specified edge location."""
        if edge_ref[0] == 'current':
            insert_idx = edge_ref[1]
            self.mask_current_polygon.insert(insert_idx, (x, y))
            self.updateMaskDisplay()
            self.tab.mask.updateStatus(len(self.mask_polygons), len(self.mask_current_polygon),
                                           has_brush_strokes=self._hasBrushStrokes())
        else:
            poly_idx, insert_idx = edge_ref
            if poly_idx < len(self.mask_polygons):
                self.mask_polygons[poly_idx].insert(insert_idx, (x, y))
                self.tab.mask.setUnsaved(True)
                self.updateMaskDisplay()
                self._updateMaskStatus()

    def deleteMaskVertex(self, vertex_ref):
        """Delete a vertex from a polygon."""
        if vertex_ref[0] == 'current':
            idx = vertex_ref[1]
            if len(self.mask_current_polygon) > 0:
                del self.mask_current_polygon[idx]
                self.updateMaskDisplay()
                self.tab.mask.updateStatus(len(self.mask_polygons), len(self.mask_current_polygon),
                                           has_brush_strokes=self._hasBrushStrokes())
        else:
            poly_idx, vert_idx = vertex_ref
            if poly_idx < len(self.mask_polygons):
                polygon = self.mask_polygons[poly_idx]
                if len(polygon) > 3:
                    # Keep polygon if it still has at least 3 vertices
                    del polygon[vert_idx]
                    self.tab.mask.setUnsaved(True)
                    self.updateMaskDisplay()
                    self._updateMaskStatus()
                else:
                    # Delete entire polygon if less than 3 vertices would remain
                    del self.mask_polygons[poly_idx]
                    self.tab.mask.setUnsaved(True)
                    self.updateMaskDisplay()
                    self._updateMaskStatus()

    def moveMaskVertex(self, vertex_ref, new_x, new_y):
        """Move a vertex to new position with edge snapping."""
        # Apply edge snapping
        max_x = self.img.data.shape[0] - 1
        max_y = self.img.data.shape[1] - 1
        snap_threshold = 15

        if new_x < snap_threshold:
            new_x = 0
        elif new_x > max_x - snap_threshold:
            new_x = max_x
        if new_y < snap_threshold:
            new_y = 0
        elif new_y > max_y - snap_threshold:
            new_y = max_y

        new_x = np.clip(new_x, 0, max_x)
        new_y = np.clip(new_y, 0, max_y)

        if vertex_ref[0] == 'current':
            idx = vertex_ref[1]
            if idx < len(self.mask_current_polygon):
                self.mask_current_polygon[idx] = (new_x, new_y)
        else:
            poly_idx, vert_idx = vertex_ref
            if poly_idx < len(self.mask_polygons) and vert_idx < len(self.mask_polygons[poly_idx]):
                self.mask_polygons[poly_idx][vert_idx] = (new_x, new_y)
                self.tab.mask.setUnsaved(True)

        self.updateMaskDisplay()
        self._updateMaskStatus()

    def updateMaskDisplay(self):
        """Update all mask graphics items."""
        # Update current polygon line
        if len(self.mask_current_polygon) > 0:
            pts = np.array(self.mask_current_polygon)
            # Close the polygon visually
            if len(pts) >= 3:
                pts_closed = np.vstack([pts, pts[0]])
                self.mask_current_line.setData(x=pts_closed[:, 0] + 0.5, y=pts_closed[:, 1] + 0.5)
            else:
                self.mask_current_line.setData(x=pts[:, 0] + 0.5, y=pts[:, 1] + 0.5)
            self.mask_vertex_markers.setData(pos=pts + 0.5)
        else:
            self.mask_current_line.setData(x=[], y=[])
            self.mask_vertex_markers.setData(pos=[])

        # Remove old polygon items
        for item in self.mask_polygon_items:
            self.img_frame.removeItem(item)
        self.mask_polygon_items = []

        # Draw completed polygons and collect vertices (outlines only, overlay handles fill)
        all_completed_vertices = []
        for polygon in self.mask_polygons:
            pts = np.array(polygon)
            pts_closed = np.vstack([pts, pts[0]])
            line = pg.PlotCurveItem(
                x=pts_closed[:, 0] + 0.5,
                y=pts_closed[:, 1] + 0.5,
                pen=pg.mkPen((255, 0, 0, 200), width=2))
            line.setZValue(12)
            self.img_frame.addItem(line)
            self.mask_polygon_items.append(line)
            # Collect vertices for markers
            all_completed_vertices.extend(polygon)

        # Update completed polygon vertex markers
        if len(all_completed_vertices) > 0:
            verts = np.array(all_completed_vertices)
            self.mask_completed_vertex_markers.setData(pos=verts + 0.5)
        else:
            self.mask_completed_vertex_markers.setData(pos=[])

        # Update mask overlay
        self.updateMaskOverlayImage()

    def updateMaskOverlayImage(self):
        """Rebuild the semi-transparent red overlay that shows the current mask.

        The overlay array uses 1=masked (shown red) / 0=clear.
        The paint layer is composited on top of the polygon fill, so
        brush-erased holes (value=2) punch through solid polygon regions.
        The array is transposed before passing to pyqtgraph because
        img.data is stored (width, height) while numpy/OpenCV use (height, width).
        """
        if not self.tab.mask.show_overlay.isChecked():
            self.mask_overlay.hide()
            return

        has_polygons = len(self.mask_polygons) > 0
        has_paint = self._hasBrushStrokes()

        if not has_polygons and not has_paint:
            self.mask_overlay.hide()
            return

        if self.img.data is None:
            return

        # shape[0]=X (width), shape[1]=Y (height) — codebase convention
        img_width = self.img.data.shape[0]
        img_height = self.img.data.shape[1]

        mask_img = np.zeros((img_height, img_width), dtype=np.uint8)

        # Fill polygon interiors
        for polygon in self.mask_polygons:
            pts = np.array(polygon, dtype=np.int32)
            cv2.fillPoly(mask_img, [pts], 1)

        # Composite brush paint layer on top
        if self.mask_paint_layer is not None:
            paint_layer = self.mask_paint_layer

            # The paint layer may have been saved at a different resolution than the current image
            #   (e.g. a mask carried over from a sensor with a different frame height). Resample it
            #   (nearest-neighbour, to preserve the 0/1/2 labels) so loading doesn't crash.
            if paint_layer.shape != mask_img.shape:
                print("Mask paint layer {} != image {}; resampling to fit".format(
                    paint_layer.shape, mask_img.shape))
                paint_layer = cv2.resize(paint_layer, (img_width, img_height),
                                         interpolation=cv2.INTER_NEAREST)

            mask_img[paint_layer == 1] = 1   # painted → masked
            mask_img[paint_layer == 2] = 0   # erased  → clear

        # Transpose to (width, height) for pyqtgraph ImageItem
        self.mask_overlay.setImage(mask_img.T)
        self.mask_overlay.show()

    def toggleMaskOverlay(self, visible):
        """Toggle mask overlay visibility (includes outlines and vertices)."""
        if visible:
            self.updateMaskOverlayImage()
            # Show polygon outlines
            for item in self.mask_polygon_items:
                item.show()
            # Show completed vertex markers
            self.mask_completed_vertex_markers.show()
        else:
            self.mask_overlay.hide()
            # Hide polygon outlines
            for item in self.mask_polygon_items:
                item.hide()
            # Hide completed vertex markers
            self.mask_completed_vertex_markers.hide()

    def loadFlatImage(self):
        """Load flat.bmp from data directory if it exists."""
        flat_path = os.path.join(self.dir_path, "flat.bmp")

        if os.path.isfile(flat_path):
            try:
                flat_img = loadImage(flat_path, flatten=0)

                # Convert to single channel if needed
                if len(flat_img.shape) > 2:
                    flat_img = flat_img[:, :, 0]

                self.flat_image_data = flat_img
                print(f"Loaded flat image: {flat_path}")
                return True
            except Exception as e:
                print(f"Failed to load flat image: {e}")
                self.flat_image_data = None
                return False
        else:
            self.flat_image_data = None
            return False

    def checkAndSetupFlatForMask(self):
        """Check for flat.bmp and setup mask tab accordingly."""
        flat_exists = self.loadFlatImage()

        # Block signal to prevent showing flat during initialization
        self.tab.mask.use_flat.blockSignals(True)
        self.tab.mask.setFlatAvailable(flat_exists, use_by_default=flat_exists)
        self.tab.mask.use_flat.blockSignals(False)

        if flat_exists:
            self.mask_use_flat_background = True

    def toggleMaskFlatBackground(self, use_flat):
        """Toggle between flat.bmp and current image as mask editing background."""
        self.mask_use_flat_background = use_flat

        # Only change the image if we're currently on the mask tab
        mask_tab_index = self.tab.indexOf(self.tab.mask)
        if self.tab.currentIndex() != mask_tab_index:
            return

        if use_flat and self.flat_image_data is not None:
            # Switch to flat image
            self.img.setImage(self.flat_image_data.T)
            print("Mask background: using flat.bmp")
            # Hide all stars when showing flat
            self.cat_star_markers.hide()
            self.cat_star_markers2.hide()
            self.geo_markers.hide()
            self.calstar_markers.hide()
            self.calstar_markers2.hide()
            self.calstar_markers_outer.hide()
            self.calstar_markers_outer2.hide()
        else:
            # Switch back to current image
            self.img.loadImage(self.mode, self.img_type_flag)
            print("Mask background: using current image")
            # Show stars when showing current image (if enabled)
            if self.catalog_stars_visible:
                self.cat_star_markers.show()
                self.cat_star_markers2.show()
                self.geo_markers.show()
            if self.draw_calstars:
                self.calstar_markers.show()
                self.calstar_markers2.show()
                self.calstar_markers_outer.show()
                self.calstar_markers_outer2.show()

    def onTabChanged(self, old_index, new_index):
        """Handle tab changes - restore image when leaving mask tab."""

        # Refresh the Help tab content when it is opened, so it reflects the current mode and any
        # features that were toggled since it was last shown.
        if new_index == self.tab.indexOf(self.tab.help):
            self.tab.help.updateHelp()

        # Leave the star marking mode with the Star Detection tab
        if old_index == self.tab.indexOf(self.tab.star_detection):
            self.tab.star_detection.mark_stars_checkbox.setChecked(False)

        # Mask tab is at index 4 (Levels=0, Fit Parameters=1, Station=2, Star Detection=3, Mask=4)
        mask_tab_index = self.tab.indexOf(self.tab.mask)

        if old_index == mask_tab_index and self.mask_use_flat_background:
            # Leaving mask tab while flat was shown - restore current image
            self.img.loadImage(self.mode, self.img_type_flag)
            print("Restored current image (left mask tab)")

        elif new_index == mask_tab_index and self.mask_use_flat_background and self.flat_image_data is not None:
            # Entering mask tab with flat enabled - show flat
            self.img.setImage(self.flat_image_data.T)
            print("Showing flat.bmp for mask editing")

        # Handle mask tab visibility
        if new_index == mask_tab_index:
            self.img_frame.panning_enabled = False

            # Always hide picks, selected stars, residual lines, and astrometry.net markers on mask tab
            self.pick_marker.hide()
            self.pick_marker2.hide()
            self.sel_cat_star_markers.hide()
            self.sel_cat_star_markers2.hide()
            self.residual_lines_img.hide()
            self.residual_lines_astro.hide()
            self.astrometry_quad_markers.hide()
            self.astrometry_quad_markers2.hide()
            self.astrometry_matched_markers.hide()
            self.astrometry_matched_markers2.hide()
            # Clear error text (TextItemList children are parented to frame, not list)
            self.residual_text.clear()

            # Hide all stars when flat is displayed
            if self.mask_use_flat_background and self.flat_image_data is not None:
                self.cat_star_markers.hide()
                self.cat_star_markers2.hide()
                self.geo_markers.hide()
                self.calstar_markers.hide()
                self.calstar_markers2.hide()
                self.calstar_markers_outer.hide()
                self.calstar_markers_outer2.hide()

        elif old_index == mask_tab_index:
            # Leaving mask tab - disable brush/draw modes and restore settings
            if self.mask_brush_mode:
                self._exitBrushMode()
            if self.mask_draw_mode:
                if len(self.mask_current_polygon) >= 3:
                    self.mask_polygons.append(self.mask_current_polygon.copy())
                    self.tab.mask.setUnsaved(True)
                self.mask_current_polygon = []
                self.mask_draw_mode = False
                self.tab.mask.setDrawMode(False)
            self.spectral_type_text_list.setInteractionEnabled(True)
            self.img_frame.panning_enabled = True

            if self.catalog_stars_visible:
                self.cat_star_markers.show()
                self.cat_star_markers2.show()
                self.geo_markers.show()
            if self.selected_stars_visible:
                self.sel_cat_star_markers.show()
                self.sel_cat_star_markers2.show()
                self.residual_lines_img.show()
                self.residual_lines_astro.show()
            if self.draw_calstars:
                self.calstar_markers.show()
                self.calstar_markers2.show()
                self.calstar_markers_outer.show()
                self.calstar_markers_outer2.show()
            if self.astrometry_stars_visible:
                self.astrometry_quad_markers.show()
                self.astrometry_quad_markers2.show()
                self.astrometry_matched_markers.show()
                self.astrometry_matched_markers2.show()
            # Restore error text by re-running photometry
            self.photometry()
            # Picks only visible in manual reduction mode
            if self.mode == 'manualreduction':
                self.pick_marker.show()
                self.pick_marker2.show()
        else:
            self.img_frame.panning_enabled = True

    def generateMaskImage(self):
        """Generate the mask.bmp array from polygons and the brush paint layer.

        Output convention (matches RMS mask format):
            255 = unmasked (pixel is used)
              0 = masked   (pixel is ignored)

        The paint layer is composited on top of the polygon fill so that
        brush-erased pixels (value=2) can punch holes through solid polygons.
        """
        # shape[0]=X (width), shape[1]=Y (height) — codebase convention
        img_width = self.img.data.shape[0]
        img_height = self.img.data.shape[1]

        # Start fully unmasked
        mask = np.full((img_height, img_width), 255, dtype=np.uint8)

        # Burn in polygons (masked regions = 0)
        for polygon in self.mask_polygons:
            pts = np.array(polygon, dtype=np.int32)
            cv2.fillPoly(mask, [pts], 0)

        # Composite brush paint layer on top:
        #   paint pixels (1) → masked (0)
        #   erase pixels  (2) → unmasked (255), overrides polygon fill
        if self.mask_paint_layer is not None:
            paint_layer = self.mask_paint_layer

            # Resample if the paint layer was saved at a different resolution than the current image
            #   (nearest-neighbour preserves the 0/1/2 labels), so a stale mask doesn't crash here.
            if paint_layer.shape != mask.shape:
                paint_layer = cv2.resize(paint_layer, (img_width, img_height),
                                         interpolation=cv2.INTER_NEAREST)

            mask[paint_layer == 1] = 0
            mask[paint_layer == 2] = 255

        return mask

    def saveMask(self):
        """Save mask to file and update self.mask for star detection."""
        default_path = os.path.join(self.config.config_file_path, "mask.bmp")
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Save Mask", default_path, "BMP Files (*.bmp);;All Files (*)")

        if file_path:
            mask_img = self.generateMaskImage()
            cv2.imwrite(file_path, mask_img)
            print(f"Mask saved to: {file_path}")

            # Update self.mask so star detection uses the new mask
            self.mask = MaskStructure(mask_img)
            self.updateStars(only_update_catalog=True)
            print("Mask updated for star detection")

            # Mark as saved
            self.tab.mask.setUnsaved(False)
            self._updateMaskStatus()
            self.updateFileManagerButton()

    def loadMaskDialog(self):
        """Open dialog to load a mask file."""
        # Use last mask directory if set, otherwise fall back to image directory
        default_path = self.last_mask_dir if self.last_mask_dir else self.dir_path
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Load Mask", default_path, "BMP Files (*.bmp);;All Files (*)")

        if file_path:
            # Remember the directory for next time
            self.last_mask_dir = os.path.dirname(file_path)
            self.loadMaskFromFile(file_path)
            self.updateStars(only_update_catalog=True)

    def loadMaskFromFile(self, mask_path):
        """ Read a mask file and make it the edited mask (see loadMaskImage).

        Arguments:
            mask_path: [str] Path to the mask image (0 = masked, 255 = unmasked).

        Return:
            [bool] True if the mask was read and loaded, False if the file is missing or unreadable (the
                current mask is then kept).
        """
        if not os.path.exists(mask_path):
            print(f"Mask file not found: {mask_path}")
            return False

        mask_img = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask_img is None:
            print(f"Failed to load mask: {mask_path}")
            return False

        # Only a mask that was actually read becomes the source of the loaded mask
        self.mask_source_path = mask_path

        self.loadMaskImage(mask_img)

        return True


    def maskFitsImage(self, mask):
        """ Check that the given mask has an image and the size of the current image.

        Arguments:
            mask: [MaskStructure] Mask to check, may be None.

        Return:
            [bool] True if the mask can be used on the current image.
        """

        if (mask is None) or (getattr(mask, 'img', None) is None) or (self.img.data is None):
            return False

        # The image data is indexed as (x, y), the mask image as (y, x)
        img_width, img_height = self.img.data.shape[:2]

        return mask.img.shape[:2] == (img_height, img_width)


    def loadMaskImage(self, mask_img):
        """ Make the given mask image the edited mask, with the masked regions converted to editable polygons.

        Pixels that cannot be represented as clean polygon contours (e.g. prior brush strokes, or boundary
        pixels lost to approxPolyDP simplification) are captured in the paint layer, so the full mask survives
        a round trip through save and load without any pixel loss.

        A mask of another size than the image is resized to the image size first.

        Arguments:
            mask_img: [ndarray] Grayscale mask image (0 = masked, 255 = unmasked).
        """

        self.mask_polygons = []
        self.mask_current_polygon = []

        # Resize a mask of another size to the image size (nearest neighbour, as the paint layer is resampled
        #   when drawn) before anything is derived from it. Otherwise the polygons stay in the pixel coordinates
        #   of the file, and the overlay, the saved mask and the mask used by the star detection disagree
        if self.img.data is not None:

            # The image data is indexed as (x, y), the mask image as (y, x)
            img_width, img_height = self.img.data.shape[:2]
            mask_height, mask_width = mask_img.shape[:2]

            if (mask_width, mask_height) != (img_width, img_height):
                print("Mask size {:d}x{:d} != image size {:d}x{:d}, resizing the mask to the image".format(
                    mask_width, mask_height, img_width, img_height))
                mask_img = cv2.resize(mask_img, (img_width, img_height), interpolation=cv2.INTER_NEAREST)

        # RMS masks only the pixels equal to 0 (see RMS.Routines.MaskImage.maskImage), so every other value is
        #   unmasked (e.g. the gray pixels of a mask edited in an image editor)
        mask_img = np.where(mask_img > 0, 255, 0).astype(np.uint8)

        # Convert the masked regions to editable polygons, with the pixels the polygons don't reproduce in the
        #   paint layer
        self.mask_polygons, paint_layer = decomposeMaskImage(mask_img)

        # The undo history belongs to the previous mask, so it is always cleared on load
        self.mask_brush_stroke_history = []
        self.mask_brush_redo_history = []
        if paint_layer is not None:
            self.mask_paint_layer = paint_layer
            print(f"Loaded {len(self.mask_polygons)} polygon(s) + raster residuals from mask")
        else:
            self.mask_paint_layer = None
            print(f"Loaded {len(self.mask_polygons)} polygon(s) from mask")

        self.tab.mask.setUndoEnabled(False)
        self.updateMaskDisplay()

        # Rebuild the MaskStructure used by star detection from the same mask image
        self.mask = MaskStructure(mask_img)
        print("Mask updated for star detection")

        self.tab.mask.setUnsaved(False)
        self._updateMaskStatus()

    ###################################################################################################


    def pickPen(self, color, width=1, dotted=False):
        """ The pen of the markers of the picks. Every pen is only made once: the markers keep an image of every pen
            they were ever drawn with, and fail when they are full.

        Arguments:
            color: [tuple] (R, G, B).

        Keyword arguments:
            width: [int] Width of the line (px). 1 by default.
            dotted: [bool] Draw dotted lines. False by default.

        Return:
            [QPen] The pen.
        """

        key = (color, width, dotted)
        if key not in self.pick_pens:

            pen = pg.mkPen(color, width=width)

            # Dots 2 px apart (the pattern is in units of the width). Flat caps keep them from growing
            if dotted:
                pen.setDashPattern([2/pen.widthF(), 2/pen.widthF()])
                pen.setCapStyle(QtCore.Qt.PenCapStyle.FlatCap)

            self.pick_pens[key] = pen

        return self.pick_pens[key]


    def fragmentLabel(self, fragment_id):
        """ The label with the number of an additional fragment next to its pick, as the colours alone are hard to tell
            apart for many people. It is made when it is needed for the first time.

        Arguments:
            fragment_id: [int] Number of the fragment, 1 or more.

        Return:
            [TextItem] The label.
        """

        if fragment_id not in self.fragment_labels:

            # Numbers with more digits are wider, but start at the same distance from the pick. The height is set by
            #   stackFragmentLabels
            number = str(fragment_id)
            label = TextItem(number, color=fragmentStyle(fragment_id)[0], anchor=(-1.5/len(number), 0),
                             fill=(0, 0, 0, 150), interaction=False)
            label.setFont(QtGui.QFont('Sans', 12, QtGui.QFont.Weight.Bold))

            # The labels are shown and hidden with the markers
            label.setParentItem(self.pick_marker)
            self.fragment_labels[fragment_id] = label

        return self.fragment_labels[fragment_id]


    def stackFragmentLabels(self):
        """ Place the numbers of the fragments on the shown frame next to their picks, and stack those which would cover
            each other. The numbers have the same size on the screen at any zoom, but the distances of the picks don't.
        """

        placed = []
        for label in self.shown_fragment_labels:

            # The usual place on the screen is a bit above the pick
            pick = self.img_frame.mapFromView(label.pos())
            x_anchor = label.anchor.x()
            label.setAnchor((x_anchor, 1.3))
            rect = label.boundingRect().translated(pick)

            # Move the number above the ones which it would cover
            covered = [other for other in placed if rect.intersects(other)]
            while covered:
                rect.moveBottom(min(other.top() for other in covered) - 1)
                covered = [other for other in placed if rect.intersects(other)]

            label.setAnchor((x_anchor, (pick.y() - rect.top())/rect.height()))
            placed.append(rect)


    def updatePicks(self):
        """ Draw pick markers for manualreduction """

        if not self.hasData():
            return

        pick_color = self.pickPen((255, 0, 0)) # red
        gap_color = self.pickPen((255, 215, 0)) # gold

        current = []
        current_pen = pick_color

        data1 = []
        data2 = []

        # Picks drawn with their own pens: the annotated ones of the main fragment, and the additional fragments
        spots = []

        # Sort picks by frame
        sorted_picks = collections.OrderedDict(sorted(self.pick_list.items(), key=lambda t: t[0]))

        # Get the color for every picks to draw
        for frame, pick in sorted_picks.items():
            if pick['x_centroid'] is not None:

                # Flares are drawn with thicker lines, and picks not used in the main trajectory with dotted lines
                flare, used = pick.get('flare', False), pick.get('trajectory_use', True)
                if (pick['mode'] == 1) and (flare or (not used)):
                    spots.append({'pos': (pick['x_centroid'] + 0.5, pick['y_centroid'] + 0.5),
                                  'pen': self.pickPen((255, 0, 0), width=(3 if flare else 1), dotted=(not used)),
                                  'size': 30 if (self.img.getFrame() == frame) else 10,
                                  'symbol': self.dotted_pick_symbol})

                # Get the color of the current pick
                elif self.img.getFrame() == frame:
                    current = [(pick['x_centroid'] + 0.5, pick['y_centroid'] + 0.5)]

                    # Position picks
                    if pick['mode'] == 1:
                        current_pen = pick_color

                    # Gap picks
                    else:
                        current_pen = gap_color

                # Get colors for other picks
                elif pick['mode'] == 1:
                    data1.append([pick['x_centroid'] + 0.5, pick['y_centroid'] + 0.5])

                elif pick['mode'] == 0:
                    data2.append([pick['x_centroid'] + 0.5, pick['y_centroid'] + 0.5])


        ### Add markers to the screen ###
        self.pick_marker.clear()

        # Add the current frame pick
        self.pick_marker.addPoints(pos=current, size=30, pen=current_pen)

        # Plot pick colors
        self.pick_marker.addPoints(pos=data1, size=10, pen=pick_color)

        # Plot gap colors
        self.pick_marker.addPoints(pos=data2, size=10, pen=gap_color)


        # Draw zoom window picks
        self.pick_marker2.clear()
        self.pick_marker2.addPoints(pos=current, size=30, pen=current_pen)
        self.pick_marker2.addPoints(pos=data1, size=10, pen=pick_color)
        self.pick_marker2.addPoints(pos=data2, size=10, pen=gap_color)

        # Draw the picks of the additional fragments with smaller markers in their styles, with the number of the
        #   fragment next to those on this frame
        for label in self.fragment_labels.values():
            label.hide()

        self.shown_fragment_labels = []
        for fragment_id, picks in sorted(self.fragment_picks.items()):

            color, symbol, _ = fragmentStyle(fragment_id)
            for frame, pick in picks.items():

                if pick['x_centroid'] is None:
                    continue

                current = (self.img.getFrame() == frame)
                pos = (pick['x_centroid'] + 0.5, pick['y_centroid'] + 0.5)
                spots.append({'pos': pos, 'size': 20 if current else 8, 'symbol': symbol,
                              'pen': self.pickPen(color), 'brush': self.pick_no_brush})

                if current:
                    label = self.fragmentLabel(fragment_id)
                    label.setPos(*pos)
                    label.show()
                    self.shown_fragment_labels.append(label)

        self.stackFragmentLabels()

        self.pick_marker.addPoints(spots)
        self.pick_marker2.addPoints(spots)

        # Show the annotations of the pick on this frame in the tab, which does not exist yet while a state is loaded
        if hasattr(self, 'tab'):
            self.tab.annotations.updateAnnotations()

    def updateFitResiduals(self):
        """ Draw fit residual lines. """

        if self.residuals is not None:

            x1 = []
            y1 = []

            x2 = []
            y2 = []

            # Plot the residuals (enlarge 100x)
            res_scale = 100
            for entry in self.residuals:
                img_x, img_y, angle, distance, angular_distance = entry[:5]


                ### Limit the distance to the edge of the image ###
                # All angles are reference to a line pointing right, angles increase clockwise

                # Residual angle
                ang_test = angle%(2*np.pi)

                # Compute the angles of every corner relative to the point
                ul_ang = np.arctan2(                  0 - img_y,                   0 - img_x)%(2*np.pi)
                ur_ang = np.arctan2(                  0 - img_y, self.platepar.X_res - img_x)%(2*np.pi)
                ll_ang = np.arctan2(self.platepar.Y_res - img_y,                   0 - img_x)%(2*np.pi)
                lr_ang = np.arctan2(self.platepar.Y_res - img_y, self.platepar.X_res - img_x)%(2*np.pi)


                # Locate the point in the correct quadrant and compute the distance to the edge of the image
                dist_side = distance
                if   (ang_test > ul_ang) and (ang_test < ur_ang):
                    # Upper side
                    # Compute the distance to the side of the image
                    dist_side = abs(img_y/np.cos(ang_test - 3/2*np.pi))

                elif (ang_test > ur_ang) or (ang_test < lr_ang):
                    # Right side
                    dist_side = abs((self.platepar.X_res - img_x)/np.cos(ang_test))

                elif (ang_test > lr_ang) and (ang_test < ll_ang):
                    # Bottom side
                    dist_side = abs((self.platepar.Y_res - img_y)/np.cos(ang_test - np.pi/2))

                else:
                    # Left side
                    dist_side = abs(img_x/np.cos(ang_test - np.pi))


                # Limit the distance for plotting to the side of the image
                distance_plot = min([res_scale*distance, dist_side])

                ### ###

                # Calculate coordinates of the end of the residual line
                res_x = img_x + np.cos(angle)*distance_plot
                res_y = img_y + np.sin(angle)*distance_plot

                # Save image residuals
                x1.extend([img_x, res_x])
                y1.extend([img_y, res_y])

                # Convert the angular distance from degrees to equivalent image pixels
                ang_dist_img = angular_distance*self.platepar.F_scale
                ang_dist_img_plot = min([res_scale*ang_dist_img, dist_side])
                res_x = img_x + np.cos(angle)*ang_dist_img_plot
                res_y = img_y + np.sin(angle)*ang_dist_img_plot

                # Save sky residuals
                x2.extend([img_x, res_x])
                y2.extend([img_y, res_y])

            self.residual_lines_img.setData(x=np.array(x1) + 0.5, y=np.array(y1) + 0.5)
            self.residual_lines_astro.setData(x=np.array(x2) + 0.5, y=np.array(y2) + 0.5)
        else:
            self.residual_lines_img.clear()
            self.residual_lines_astro.clear()


    def moveDistortionCentre(self, dx, dy):
        """ Move the distortion centre by a step in the image, in the units of the distortion model used.

            The step is half a pixel times the key increment (+/- keys), in the direction (dx, dy), e.g. (1, 0) moves
            it right. The polynomial models keep their offsets in pixels in x_poly[0] and y_poly[0], the radial ones
            keep the centre in x_poly[0] and x_poly[1] in units of half the image width and height. A radial model
            with the distortion centre forced to the image centre has no centre to move.

        Arguments:
            dx: [float] Direction of the step in X (1 right, -1 left, 0 none).
            dy: [float] Direction of the step in Y (1 down, -1 up, 0 none).

        Return:
            [bool] True if the centre was moved.
        """

        pp = self.platepar

        # The step in pixels
        step = 0.5*self.key_increment

        # A forced centre is the image centre, it has no coefficients
        if pp.distortion_type.startswith("radial") and pp.force_distortion_centre:
            self.status_bar.showMessage("The distortion centre is forced to the image centre (B), it cannot be "
                "moved")
            print("The distortion centre is forced to the image centre, turn it off with B to move it")
            return False

        # Radial models: the centre in units of half the image size, both coordinates in the X polynomial
        if pp.distortion_type.startswith("radial"):

            for poly in (pp.x_poly_fwd, pp.x_poly_rev):
                poly[0] += dx*step/(pp.X_res/2.0)
                poly[1] += dy*step/(pp.Y_res/2.0)

        # Polynomial models: the offsets in pixels
        else:

            for poly in (pp.x_poly_fwd, pp.x_poly_rev):
                poly[0] += dx*step
            for poly in (pp.y_poly_fwd, pp.y_poly_rev):
                poly[0] += dy*step

        # Show the new values and the plate
        self.tab.param_manager.updatePlatepar()
        if dx != 0:
            if self.tab.param_manager.fit_parameters.currentIndex() != 2:
                self.tab.param_manager.fit_parameters.setCurrentIndex(0)
        elif self.tab.param_manager.fit_parameters.currentIndex() != 3:
            self.tab.param_manager.fit_parameters.setCurrentIndex(1)
        self.updateStars()
        self.updateDistortion()

        return True


    def polyDistortionKeysIgnored(self):
        """ Whether the keys 5-8, which edit the 1st order terms of the polynomial distortion, do nothing. The
            radial models keep other parameters at those places (the centre, the aspect), so the keys are only
            for the polynomial models.

        Return:
            [bool] True (with a message) if the distortion model is radial.
        """

        if self.platepar.distortion_type.startswith("radial"):
            self.status_bar.showMessage("Keys 5-8 edit the polynomial distortion terms, not used by the radial "
                "models")
            return True

        return False


    def updateDistortion(self):
        """ Draw distortion guides. """

        if not self.hasData():
            return

        # Only draw the distortion if we have a platepar
        if self.platepar:

            # Sample points on every image axis (start/end 5% from image corners)
            x_samples = 30
            y_samples = int(x_samples*(self.platepar.Y_res/self.platepar.X_res))
            corner_frac = 0.05
            x_samples = np.linspace(corner_frac*self.platepar.X_res, (1 - corner_frac)*self.platepar.X_res,
                                    x_samples)
            y_samples = np.linspace(corner_frac*self.platepar.Y_res, (1 - corner_frac)*self.platepar.Y_res,
                                    y_samples)

            # Create a platepar with no distortion
            platepar_nodist = copy.deepcopy(self.platepar)
            platepar_nodist.resetDistortionParameters(preserve_centre=True)

            # Make X, Y pairs
            xx, yy = np.meshgrid(x_samples, y_samples)
            x_arr, y_arr = np.stack([np.ravel(xx), np.ravel(yy)], axis=-1).T

            # Compute RA/Dec using the normal platepar for all pairs
            level_data = np.ones_like(x_arr)
            time_data = [self.img_handle.currentTime()]*len(x_arr)
            _, ra_data, dec_data, _ = xyToRaDecPP(time_data, x_arr, y_arr, level_data, self.platepar, 
                                                  precompute_pointing_corr=True)

            # Compute X, Y back without the distortion
            jd = date2JD(*self.img_handle.currentTime())
            x_nodist, y_nodist = raDecToXYPP(ra_data, dec_data, jd, platepar_nodist)

            x = [None]*2*len(x_arr)
            x[::2] = x_arr
            x[1::2] = x_nodist

            y = [None]*2*len(y_arr)
            y[::2] = y_arr
            y[1::2] = y_nodist

            self.distortion_lines.setData(x=np.array(x) + 0.5, y=np.array(y) + 0.5)

            # Update distortion center marker
            self.updateDistortionCenterMarker()


    def updateDistortionCenterMarker(self):
        """Update the distortion center (optical axis) marker position."""
        if self.platepar:
            # Get the distortion center from the platepar
            # getDistortionCentre returns the actual center position (includes 0.5 offset from CyFunctions)
            x_centre, y_centre = self.platepar.getDistortionCentre()

            self.distortion_center_marker.setData(x=[x_centre], y=[y_centre])
            self.distortion_center_marker2.setData(x=[x_centre], y=[y_centre])

            self.updatePointingIndicator()


    def updatePointingIndicator(self):
        """ Update the zenith arrow / elevation notch / WASD step-size indicator at the optical axis. """

        # Only relevant when fitting a plate (skyfit mode) with a valid platepar
        if (self.platepar is None) or (self.mode != 'skyfit'):
            if hasattr(self, 'pointing_indicator'):
                self.pointing_indicator.hide()
            return

        try:
            # Anchor the glyph at the optical axis (same point as the red plus)
            x_centre, y_centre = self.platepar.getDistortionCentre()

            # Screen direction toward the zenith + East along the horizon + apparent az/elev, evaluated at
            # the optical axis so the readout matches where the glyph is pinned
            angle_screen, east_screen, azimuth, elevation, valid = fovCentreZenithDirection(self.platepar, \
                centre=(x_centre, y_centre))

            # On-screen size of one WASD step: panStepDeg is the FOV-relative angular step (deg) and
            # F_scale is the reference plate scale (px/deg) at the centre
            step_px = abs(self.panStepDeg()*self.platepar.F_scale)

            # Az/Alt readout precision scales with the FOV: integer degrees for wide/all-sky fields, more
            # decimals for narrow fields where finer pointing matters
            fov_h, fov_v = computeFOVSize(self.platepar)
            fov_diag = np.hypot(fov_h, fov_v)
            if fov_diag >= 60:
                precision = 0
            elif fov_diag >= 20:
                precision = 1
            elif fov_diag >= 5:
                precision = 2
            else:
                precision = 3

            self.pointing_indicator.setPos(x_centre, y_centre)
            self.pointing_indicator.setData(angle_screen, east_screen, azimuth, elevation, step_px, \
                precision, valid)
            self.pointing_indicator.show()

            # The indicator works again, so a new error will be reported
            self._pointing_indicator_error = None

        except Exception as e:

            # Hide the indicator rather than break the redraw, but report the error. The indicator is updated on
            #   every redraw, so the same error is only reported once
            error = "{}: {}".format(type(e).__name__, e)
            if error != getattr(self, '_pointing_indicator_error', None):
                print("WARNING: The pointing indicator could not be updated: {}".format(error))
                self._pointing_indicator_error = error

            self.pointing_indicator.hide()


    def screenPlotDPI(self):
        """ Compute a matplotlib figure DPI scaled to the screen resolution so that the
            astrometry and photometry plot windows (and their fonts, markers and lines) stay
            legible on high-resolution displays. Scaling the DPI grows the whole figure
            uniformly, leaving the layout unchanged. The 1080p screen height is the baseline
            (scale = 1), and the scale is clamped so plots never shrink below the baseline nor
            become unwieldy on very large screens.

        Return:
            [float] Figure DPI to use when creating the plot.
        """

        base_dpi = plt.rcParams['figure.dpi']

        try:
            screen_height = QtWidgets.QApplication.primaryScreen().geometry().height()
            scale = screen_height/1080.0
        except Exception:
            scale = 1.0

        # Keep the plots at least baseline size and cap the growth on very large screens
        scale = max(1.0, min(scale, 2.5))

        return base_dpi*scale


    def geoMarkerSize(self):
        """ Compute the size of the geo point markers in the main window in screen pixels.

            The markers are drawn in screen pixels (pyqtgraph's pxMode is on by default), while the
            image is fit into the image frame. The number of screen pixels per image pixel thus
            depends on the screen resolution, the display scale factor and the window size, which
            made a fixed marker size look right on some machines and far too large on others.
            Scaling the size with the size of the displayed image keeps the markers at the same
            visual fraction of the image everywhere. The size can be additionally scaled by the user
            in the Settings tab.

        Return:
            [float] Marker size in screen pixels.
        """

        # Frame size in screen pixels (0 before the window is shown for the first time)
        frame_width = self.img_frame.width()
        frame_height = self.img_frame.height()

        if (frame_width <= 0) or (frame_height <= 0):
            base_size = 10.0

        else:
            # Aspect (height/width) of the displayed image. The image may have another size than the frame
            #   size in the config (e.g. images of another camera), so the config is only used before an
            #   image is loaded. The image data is indexed as (x, y)
            img_data = getattr(self.img, 'data', None)
            if (img_data is not None) and (img_data.shape[0] > 0):
                aspect = img_data.shape[1]/img_data.shape[0]
            else:
                aspect = self.config.height/self.config.width

            # Height of the displayed image in screen pixels. The view is aspect locked, so the image
            #   is constrained by whichever frame dimension runs out first - only using the frame
            #   height would rescale the markers when the window is resized in the other direction.
            image_height = min(frame_height, frame_width*aspect)

            # The reference look is 10 px on a 650 px tall image, clamped so the markers stay visible
            #   on tiny windows and don't become unwieldy on very large ones
            base_size = min(max(image_height/65.0, 5.0), 30.0)

        # Keep the markers visible even at the smallest user scale
        return max(base_size*self.geo_marker_scale, 3.0)


    def geoMarkerSizeZoom(self):
        """ Compute the size of the geo point markers in the zoom window in screen pixels.

            The zoom window has a fixed size and a fixed view range, so its scale in screen pixels
            per image pixel is always the same and needs no automatic scaling. Only the user
            multiplier from the Settings tab is applied.

        Return:
            [float] Marker size in screen pixels.
        """

        # Keep the markers visible even at the smallest user scale
        return max(20.0*self.geo_marker_scale, 3.0)


    def updateGeoMarkerSize(self):
        """ Apply the current geo point marker size without redrawing all the overlays. """

        self.geo_markers.setSize(self.geoMarkerSize())
        self.geo_markers2.setSize(self.geoMarkerSizeZoom())

        # The trajectory points of the WMPL solutions are geo points too
        for solution in self.wmpl_solutions:
            solution['markers'].setSize(self.geoMarkerSize())


    def calibrationForFiles(self):
        """ The loaded dark and flat in the orientation of the images in the files (rows, columns), for the star
            extraction. SkyFit2 keeps them in the orientation of the shown image (x, y), and a frame of another
            shape is not applied.

        Return:
            (dark, flat_struct): [tuple] The dark image and the flat structure, None if they are not loaded.
        """

        dark = getattr(self, 'dark', None)
        if dark is not None:
            dark = dark.T

        flat_struct = getattr(self, 'flat_struct', None)
        if flat_struct is not None:
            flat_struct = SimpleNamespace(flat_img=flat_struct.flat_img.T, flat_avg=flat_struct.flat_avg)

        return dark, flat_struct


    def calibrationKey(self):
        """ The checksums of the loaded dark and flat, to tell if a measurement was made with the same ones.

        Return:
            [tuple] The checksums, None for a frame which is not loaded.
        """

        dark, flat_struct = self.calibrationForFiles()
        flat_img = flat_struct.flat_img if flat_struct is not None else None

        return tuple([None if img is None else zlib.crc32(np.ascontiguousarray(img).tobytes())
            for img in (dark, flat_img)])


    def limitingMagnitudeImage(self):
        """ The image the star intensities are measured on, for the noise of the limiting magnitude.

            As in centroid: in the SkyFit mode the average pixel of the FF file with the dark and the flat,
            otherwise the current image.

        Return:
            [ndarray] The image (rows, columns).
        """

        # The average pixel of the FF file with the dark and the flat (transposed, as the image data)
        if (self.mode == 'skyfit') and hasattr(self.img_handle, 'ff') and (self.img_handle.ff is not None):
            img_data = self.img_handle.ff.avepixel.T
            if self.dark is not None:
                img_data = applyDark(img_data, self.dark)
            if self.flat_struct is not None:
                img_data = applyFlat(img_data, self.flat_struct)

        # The current image otherwise
        else:
            img_data = self.img.data

        # The image data are stored as (x, y), return them as (rows, columns)
        return img_data.T


    def activeStarFitSettings(self):
        """ The settings of the star fit the detected stars of the current image were measured with: those the
            image was re-detected with in the Star Detection tab while its override is used for the image (the
            current override values for a re-detection of a state saved before they were kept), else those the
            CALSTARS stars were extracted with (calstarsStarFitSettings).

        Return:
            (segment_radius, roundness_threshold, max_feature_ratio, gamma): [tuple]
        """

        # The re-detected stars of the image, with the settings they were made with
        ff_name = convertFRNameToFF(self.img_handle.name())
        if getattr(self, 'star_detection_override_enabled', False) \
                and (ff_name in getattr(self, 'star_detection_override_data', {})):
            return self.redetectedStarFitSettings(ff_name)

        # The CALSTARS stars
        return self.calstarsStarFitSettings()


    def redetectedStarFitSettings(self, ff_name):
        """ The settings of the star fit an image was re-detected with in the Star Detection tab, or the current
            override values for a re-detection of a state saved before they were kept.

        Arguments:
            ff_name: [str] Name of the FF file.

        Return:
            (segment_radius, roundness_threshold, max_feature_ratio, gamma): [tuple]
        """

        settings = getattr(self, 'star_detection_override_settings', {}).get(ff_name)
        if settings is not None:
            return tuple(settings)

        return (self.override_segment_radius, self.override_roundness_threshold, self.override_max_feature_ratio,
            self.override_gamma)


    def calstarsSNRVersion(self):
        """ The version of the S/N of the loaded CALSTARS file (CALSTARS.readCALSTARSSNRInfo), 1 if none was read.

        Return:
            [int] The version.
        """

        info = getattr(self, 'calstars_snr_info', None)

        return info['version'] if info is not None else 1


    def detectionsSNRVersion(self, ff_name):
        """ The version of the S/N of the detected stars of an image: of its re-detection if the re-detections
            are used and it has one, else of the loaded CALSTARS file.

        Arguments:
            ff_name: [str] Name of the FF file.

        Return:
            [int] The version.
        """

        # The re-detection of the image if it is used (re-detections of older states have the CCD equation)
        if getattr(self, 'star_detection_override_enabled', False) \
                and (ff_name in getattr(self, 'star_detection_override_data', {})):
            return getattr(self, 'star_detection_override_snr_version', {}).get(ff_name, 1)

        return self.calstarsSNRVersion()


    def detectionsSNRCap(self, ff_name):
        """ The cap of the S/N of the detected stars of an image, by their version (detectionsSNRVersion): the
            stars at it are left out of the limiting magnitude.

        Arguments:
            ff_name: [str] Name of the FF file.

        Return:
            [float] The cap.
        """

        if self.detectionsSNRVersion(ff_name) >= CALSTARS.SNR_VERSION:
            return CALSTARS.SNR_CAP_V2

        return CALSTARS.SNR_CAP_V1


    def redetectionNoiseFactor(self, settings):
        """ The noise factor of the night for stars re-detected with the given settings of the star fit, for their
            S/N against the sky on the scale of the loaded CALSTARS file: the factor of its header if the settings
            are those of the CALSTARS, else measured on the FF files of the night like it
            (ExtractStars.measureNightSkyNoise with these settings), once per settings, dark, flat and mask.

        Arguments:
            settings: [tuple] (segment_radius, roundness_threshold, max_feature_ratio, gamma) of the star fit.

        Return:
            [float] The factor (the one of the CALSTARS header if it could not be measured).
        """

        info = self.calstars_snr_info

        # The settings of the CALSTARS: their factor
        if tuple(settings) == tuple(self.calstarsStarFitSettings()):
            return info['noise_factor']

        # Measured once per settings, dark, flat and mask
        mask_img = getattr(getattr(self, 'mask', None), 'img', None)
        mask_key = None if mask_img is None else zlib.crc32(np.ascontiguousarray(mask_img).tobytes())
        key = (tuple(settings), self.calibrationKey(), mask_key)
        cache = getattr(self, '_redetection_noise_cache', None)
        if cache is None:
            cache = self._redetection_noise_cache = {}
        if key in cache:
            return cache[key]

        # The noise of the night with these settings, on the FF files of the CALSTARS file
        config = copy.copy(self.config)
        config.segment_radius, config.roundness_threshold, config.max_feature_ratio, config.gamma = settings
        if hasattr(self, 'status_bar'):
            self.status_bar.showMessage("Measuring the noise of the night for the S/N of the re-detected stars...")
            QtWidgets.QApplication.processEvents()
        dark, flat_struct = self.calibrationForFiles()
        try:
            noise = measureNightSkyNoise(self.dir_path, [[ff, stars] for ff, stars in self.calstars.items()],
                config, flat_struct=flat_struct, dark=dark, mask=getattr(self, 'mask', None))
        except Exception as e:
            print("  The noise of the night could not be measured: {:s}".format(repr(e)))
            noise = None

        # Without a measurement, the factor of the CALSTARS
        if noise is None:
            print("  The S/N of the re-detected stars uses the noise factor of the CALSTARS file")
            factor = info['noise_factor']
        else:
            factor = noise['noise_factor']
            print("  Noise factor of the night for the re-detection: {:.3f}".format(factor))
        cache[key] = factor

        return factor


    def redetectionSNR(self, snr, extra_info, settings):
        """ The S/N of re-detected stars on the scale of the loaded CALSTARS file, so that the detected stars of
            all images have one scale (the best frame, the limiting magnitude): for a CALSTARS file with the S/N
            against the sky, the S/N against the sky of the extraction (extra_info['snr_sky'] of extractStarsFF)
            over the noise factor of the night for the settings (redetectionNoiseFactor), capped as in the file;
            else the S/N of the CCD equation of the extraction.

        Arguments:
            snr: [array like] The S/N of the CCD equation of the extraction.
            extra_info: [dict] The extra information of extractStarsFF.
            settings: [tuple] (segment_radius, roundness_threshold, max_feature_ratio, gamma) of the star fit.

        Return:
            (snr, version): [tuple] The S/N (list) and its version (CALSTARS.SNR_VERSION or 1).
        """

        # An older CALSTARS file (or none): the S/N of the CCD equation, as in it
        info = getattr(self, 'calstars_snr_info', None)
        snr_sky = (extra_info or {}).get('snr_sky')
        if (info is None) or (info['version'] < CALSTARS.SNR_VERSION) or (snr_sky is None) \
                or (len(snr_sky) != len(snr)):
            return list(snr), 1

        # The S/N against the sky over the noise factor of the night (0 where the sky could not be measured, as
        #   in the CALSTARS files), capped as in the file
        factor = self.redetectionNoiseFactor(settings)
        snr_sky = np.array(snr_sky, dtype=np.float64)
        snr_v2 = np.where(np.isfinite(snr_sky), snr_sky/factor, 0.0)
        snr_v2 = np.clip(snr_v2, 0.0, info['snr_cap'])

        return list(snr_v2), CALSTARS.SNR_VERSION


    def photometryFluxFloor(self):
        """ The flux floor of the night for the magnitude errors of the photometry: the one measured for the night
            in the CALSTARS file (version 2), else the floor measured with the noise factor of the limiting
            magnitude on the image of the photometry (limitingMagnitudeNoiseFactor; the median if it was measured
            for several star sizes or settings), else SkyNoise.FLUX_FLOOR_FF (e.g. only manual picks).

        Return:
            [float] The relative flux floor.
        """

        # The floor of the CALSTARS file
        info = getattr(self, 'calstars_snr_info', None)
        if (info is not None) and (info.get('flux_floor') is not None):
            return info['flux_floor']

        # The floors measured on the image of the photometry (the noise factors kept are those of one image)
        cache = getattr(self, '_lm_noise_factor_cache', None)
        img = self.limitingMagnitudeImage() if cache is not None else None
        if (img is not None) and (cache[0] == self.limitingMagnitudeImageKey(img)):
            floors = [floor for _, floor in cache[1].values() if np.isfinite(floor)]
            if floors:
                return float(np.median(floors))

        return FLUX_FLOOR_FF


    def limitingMagnitudeImageKey(self, img):
        """ The key of the noise measured on an image for the limiting magnitude and the photometry (the noise
            factors and the floors): the image and the mask.

        Arguments:
            img: [ndarray] The image (rows, columns), see limitingMagnitudeImage.

        Return:
            [tuple] The shape and the checksum of the image, and the mask part (limitingMagnitudeMaskKey).
        """

        return (img.shape, zlib.crc32(np.ascontiguousarray(img).tobytes()), self.limitingMagnitudeMaskKey(img))


    def calstarsSNRScoreFull(self):
        """ The mean S/N of a frame at which the S/N part of its score for the best frame is full, by the version
            of the S/N of the loaded CALSTARS file (AutoPlatepar.SNR_SCORE_FULL).

        Return:
            [float] The mean S/N.
        """

        return SNR_SCORE_FULL.get(self.calstarsSNRVersion(), SNR_SCORE_FULL[1])


    def calstarsSNRCap(self):
        """ The cap of the S/N of the loaded CALSTARS file, by its version (CALSTARS.readCALSTARSSNRInfo): the
            stars at it are left out of the limiting magnitude.

        Return:
            [float] The cap (the one of the older files if no CALSTARS file was read).
        """

        info = getattr(self, 'calstars_snr_info', None)

        return info['snr_cap'] if info is not None else CALSTARS.SNR_CAP_V1


    def calstarsStarFitSettings(self):
        """ The settings of the star fit the CALSTARS stars were extracted with: those of the config when the
            CALSTARS were loaded (loadCalstars), unchanged by later changes of the config in memory (the Star
            Detection tab, the File Manager), which do not extract the stars again.

            A state saved before the settings were kept falls back to the current config, with the gamma it kept
            from before the override changed the config (if any).

        Return:
            (segment_radius, roundness_threshold, max_feature_ratio, gamma): [tuple]
        """

        # The settings kept when the CALSTARS were loaded
        settings = getattr(self, 'calstars_star_fit_settings', None)
        if settings is not None:
            return tuple(settings)

        # An older state: the current config
        gamma = getattr(self, '_original_config_gamma', None)
        if gamma is None:
            gamma = self.config.gamma

        return (self.config.segment_radius, self.config.roundness_threshold, self.config.max_feature_ratio,
                gamma)


    def limitingMagnitudeMaskKey(self, img):
        """ The part of the cache keys of the limiting magnitude noise which identifies the mask: the noise is
            measured away from the masked pixels, if the mask is of the size of the image.

        Arguments:
            img: [ndarray] The image (rows, columns), see limitingMagnitudeImage.

        Return:
            [tuple or None] The shape and the checksum of the mask, None without a mask the noise measurement
                would use.
        """

        # The mask image, which the noise measurement uses only if it is of the size of the image
        mask_img = getattr(getattr(self, 'mask', None), 'img', None)
        if (mask_img is None) or (np.shape(mask_img) != img.shape):
            return None

        # Its shape and a checksum of its pixels
        return (mask_img.shape, zlib.crc32(np.ascontiguousarray(mask_img).tobytes()))


    def tagDetectedStarPair(self, obj):
        """ Mark the sky object of a pair made from a detected star (automatic pairing): its intensity is the
            star extractor's, measured with the current settings of the star fit (activeStarFitSettings). The
            tags stay with the pair when the stars are re-detected or the re-detection is switched on or off.

        Arguments:
            obj: [CatalogStar] The sky object of the pair.

        Return:
            obj: [CatalogStar] The same object, tagged.
        """

        obj.measured_by = 'extractor'
        obj.star_fit_settings = tuple(self.activeStarFitSettings())

        return obj


    def pairsFromDetectedStars(self, x_arr, y_arr, intens_arr):
        """ Which pairs have the intensity of a detected star (the star extractor's), and which one measured by
            centroid (manual picks, also those placed on a detected star, measure the aperture of centroid).

            A pair is taken as a detected star if a detected star of the image is at its position (within 0.01 px)
            with the same intensity: the automatic pairing copies both from the detected stars. Pairs of saved
            states or pair files carry no tag; they are told apart the same way, and a pair with no such detected
            star counts as a manual pick.

        Arguments:
            x_arr: [ndarray] X coordinates of the pairs.
            y_arr: [ndarray] Y coordinates of the pairs.
            intens_arr: [ndarray] Intensities of the pairs.

        Return:
            [ndarray] True for the pairs with the intensity of a detected star.
        """

        from_detected = np.zeros(len(x_arr), dtype=bool)

        # The detected stars of the image (Y, X, IntensSum columns)
        star_data = self.getDetectedStars()
        if (star_data is None) or (len(star_data) == 0):
            return from_detected
        star_data = np.array(star_data, dtype=np.float64)

        # A detected star at the position with the same intensity
        for i, (x, y, intens) in enumerate(zip(x_arr, y_arr, intens_arr)):
            same = (np.hypot(star_data[:, 1] - x, star_data[:, 0] - y) < 0.01) \
                & np.isclose(star_data[:, 2], intens, rtol=1e-4, atol=1e-6)
            from_detected[i] = bool(np.any(same))

        return from_detected


    def limitingMagnitudeApertureNoise(self, img, radius, gamma=None):
        """ The noise of the intensity centroid measures for manual picks (centroidApertureIntensity), per unit of
            the scatter of the sky pixels in its annulus (from the aperture radius to twice that), measured with the
            same aperture at empty places of the image (SkyNoise.emptySkyNoise). It is kept per aperture radius
            and gamma for the image and the mask until one of them changes.

        Arguments:
            img: [ndarray] The image (rows, columns), see limitingMagnitudeImage.
            radius: [float] The aperture radius (px).

        Keyword arguments:
            gamma: [float] The gamma the picks were measured with. None by default: the gamma of the config.

        Return:
            [float] The noise per unit of the annulus scatter, NaN if it could not be measured.
        """

        # The gamma of the picks
        if gamma is None:
            gamma = self.config.gamma

        # The image and the mask identify the noises kept, one per aperture radius and gamma (the picks may have
        #   been measured with different ones)
        key = (img.shape, zlib.crc32(np.ascontiguousarray(img).tobytes()), self.limitingMagnitudeMaskKey(img),
               self.config.bit_depth)
        sub_key = (float(radius), float(gamma))
        cache = getattr(self, '_lm_aperture_noise_cache', None)
        if (cache is None) or (cache[0] != key):
            cache = (key, {})
            self._lm_aperture_noise_cache = cache
        if sub_key in cache[1]:
            return cache[1][sub_key]

        # The gamma corrected image for the scatter of the sky pixels around each place
        img_corr = gammaCorrectionImage(img.astype(np.float32), gamma, bp=0,
            wp=(2**self.config.bit_depth - 1), out_type=np.float32)

        # The measurement of centroid at empty places away from the detected stars and the mask, each over the
        #   scatter of the sky in its annulus
        x_avoid = y_avoid = None
        star_data = self.getDetectedStars()
        if (star_data is not None) and (len(star_data) > 0):
            y_avoid, x_avoid = star_data[:, 0], star_data[:, 1]
        noise, _ = emptySkyNoise(img,
            lambda im, x, y: centroidApertureIntensity(im, x, y, radius, gamma, self.config.bit_depth),
            2*radius + 2, x_avoid=x_avoid, y_avoid=y_avoid, mask=getattr(self, 'mask', None),
            normalize=lambda im, x, y: annulusSkyStd(img_corr, x, y, radius, 2*radius))

        # Keep it for the next photometry
        cache[1][sub_key] = noise

        return noise


    def limitingMagnitudeSNR(self, x_arr, y_arr, intens_arr, fwhm_arr, aperture_radii=None, sources=None,
            star_fit_settings=None, aperture_gammas=None):
        """ The S/N of the pairs against the noise their own measurement has on empty sky of the image, for the
            limiting magnitude: the pairs with the intensity of a detected star against the noise of the star
            extractor (SkyNoise.backgroundLimitedSNR), the manual picks against the noise of the aperture of
            centroid (limitingMagnitudeApertureNoise) times the scatter of the sky in the annulus of each pick.

        Arguments:
            x_arr: [ndarray] X coordinates of the pairs.
            y_arr: [ndarray] Y coordinates of the pairs.
            intens_arr: [ndarray] Intensities of the pairs.
            fwhm_arr: [ndarray] FWHM of the pairs (px).

        Keyword arguments:
            aperture_radii: [list] The aperture radius each manual pick was measured with (the aperture_radius of
                its sky object), None where it is not known (pairs of older states and pair files), which then
                takes the current star_aperture_radius. None by default (all current).
            sources: [list] The measurement of each pair as stored with it ('extractor' for the pairs of
                detected stars, 'aperture' for manual picks), None where it is not stored (pairs of older states
                and pair files), which is then inferred from the current detections (pairsFromDetectedStars).
                None by default (all inferred).
            star_fit_settings: [list] The settings of the star fit each extractor pair was measured with, as
                stored with it, None where not stored (the current settings are used). None by default.
            aperture_gammas: [list] The gamma each manual pick was measured with, None where not known (the
                gamma of the config is used). None by default.

        Return:
            [ndarray] S/N per pair, NaN where the noise could not be measured.
        """

        # The pair columns as arrays, no S/N where the noise cannot be measured, and the image of the measurements
        x_arr = np.array(x_arr, dtype=np.float64)
        y_arr = np.array(y_arr, dtype=np.float64)
        intens_arr = np.array(intens_arr, dtype=np.float64)
        fwhm_arr = np.array(fwhm_arr, dtype=np.float64)
        snr_arr = np.full(len(x_arr), np.nan)
        lm_img = self.limitingMagnitudeImage()

        # Tell the measurements apart: as stored with the pairs, else inferred from the current detections
        if sources is None:
            sources = [None]*len(x_arr)
        if star_fit_settings is None:
            star_fit_settings = [None]*len(x_arr)
        inferred = self.pairsFromDetectedStars(x_arr, y_arr, intens_arr)
        from_detected = np.array([(source == 'extractor') if source is not None else bool(inf)
                                  for source, inf in zip(sources, inferred)], dtype=bool)

        # The settings of the star fit of each extractor pair, the current ones where not stored
        active_settings = tuple(self.activeStarFitSettings())
        settings_list = [tuple(settings) if settings is not None else active_settings
                         for settings in star_fit_settings]

        # The pairs of detected stars, in groups of the same settings of the star fit: the noise factor of the
        #   extractor with those settings for their median size (no S/N without any star size)
        for settings in sorted(set(settings_list[i] for i in np.nonzero(from_detected)[0])):
            group = from_detected & np.array([entry == settings for entry in settings_list])
            fwhm_group = fwhm_arr[group]
            fwhm_valid = fwhm_group[np.isfinite(fwhm_group) & (fwhm_group > 0)]
            noise_factor = self.limitingMagnitudeNoiseFactor(lm_img, np.median(fwhm_valid),
                star_fit_settings=settings) if len(fwhm_valid) else np.nan
            segment_radius, _, _, gamma = settings
            snr_arr[group] = backgroundLimitedSNR(lm_img, x_arr[group], y_arr[group], intens_arr[group],
                fwhm_group, gamma=gamma, bit_depth=self.config.bit_depth, segment_radius=segment_radius,
                noise_factor=noise_factor)

        # The manual picks: the noise of the aperture of centroid, with the radius and the gamma each pick was
        #   measured with (the current ones where they are not known), at the sky of each pick
        if np.any(~from_detected):
            if aperture_radii is None:
                aperture_radii = [None]*len(x_arr)
            if aperture_gammas is None:
                aperture_gammas = [None]*len(x_arr)

            # The image gamma corrected with each gamma of the picks
            img_corr_by_gamma = {}

            for i in np.nonzero(~from_detected)[0]:

                # The radius and the gamma of the pick
                radius = aperture_radii[i]
                if (radius is None) or (not np.isfinite(radius)) or (radius <= 0):
                    radius = self.star_aperture_radius
                gamma = aperture_gammas[i]
                if (gamma is None) or (not np.isfinite(gamma)) or (gamma <= 0):
                    gamma = self.config.gamma
                gamma = float(gamma)
                if gamma not in img_corr_by_gamma:
                    img_corr_by_gamma[gamma] = gammaCorrectionImage(lm_img.astype(np.float32), gamma, bp=0,
                        wp=(2**self.config.bit_depth - 1), out_type=np.float32)

                # Its intensity over the aperture noise times the scatter of the sky in its annulus
                aperture_noise = self.limitingMagnitudeApertureNoise(lm_img, radius, gamma=gamma)
                sky_std = annulusSkyStd(img_corr_by_gamma[gamma], x_arr[i], y_arr[i], radius, 2*radius)
                snr_arr[i] = intens_arr[i]/(aperture_noise*sky_std)

        return snr_arr


    def limitingMagnitudeRawImage(self, img):
        """ The image before the dark and the flat from which the image of the limiting magnitude was made, with
            the dark and the flat in its orientation, for the test stars of the noise factor (they are put into it
            as the light of real stars, see SkyNoise.extractorNoise).

        Arguments:
            img: [ndarray] The image (rows, columns), see limitingMagnitudeImage.

        Return:
            (raw_img, dark, flat_struct): [tuple] The average pixel of the FF file (rows, columns) and its dark
                and flat in that orientation; (None, None, None) if the image is not made from one (the test
                stars are then put into the image).
        """

        # Only the average pixel of an FF file in the SkyFit mode, as in limitingMagnitudeImage
        if not ((self.mode == 'skyfit') and hasattr(self.img_handle, 'ff') and (self.img_handle.ff is not None)):
            return None, None, None
        raw_img = self.img_handle.ff.avepixel
        if raw_img.shape != img.shape:
            return None, None, None

        dark, flat_struct = self.calibrationForFiles()

        return raw_img, dark, flat_struct


    def limitingMagnitudeNoiseFactor(self, img, fwhm, star_fit_settings=None):
        """ The factor by which the star extractor's intensity on the image is noisier than white noise, for the
            S/N of the limiting magnitude (SkyNoise.extractorNoise).

            Measuring it fits a few hundred stars, so it is kept per star size and settings of the star fit for
            the image and the mask until either changes (the photometry runs again on every fit), together with
            the flux floor measured with it (for photometryFluxFloor).

        Arguments:
            img: [ndarray] The image (rows, columns), see limitingMagnitudeImage.
            fwhm: [float] Median FWHM of the stars (px).

        Keyword arguments:
            star_fit_settings: [tuple] (segment_radius, roundness_threshold, max_feature_ratio, gamma) the stars
                were measured with, so the test stars are measured like them. None by default: the settings of
                the current detections (activeStarFitSettings).

        Return:
            [float] The factor, NaN if it could not be measured.
        """

        # The settings of the star fit the stars were measured with
        if star_fit_settings is None:
            star_fit_settings = self.activeStarFitSettings()
        segment_radius, roundness_threshold, max_feature_ratio, gamma = star_fit_settings

        # The image and the mask (it limits the places of the test stars) identify the factors kept, one per star
        #   size and settings of the star fit
        key = self.limitingMagnitudeImageKey(img)
        sub_key = (round(float(fwhm), 2), segment_radius, roundness_threshold, max_feature_ratio, gamma)
        cache = getattr(self, '_lm_noise_factor_cache', None)
        if (cache is None) or (cache[0] != key):
            cache = (key, {})
            self._lm_noise_factor_cache = cache
        if sub_key in cache[1]:
            return cache[1][sub_key][0]

        # Measure it away from the detected stars of the image and from the mask
        x_avoid = y_avoid = None
        star_data = self.getDetectedStars()
        if (star_data is not None) and (len(star_data) > 0):
            y_avoid, x_avoid = star_data[:, 0], star_data[:, 1]
        raw_img, dark, flat_struct = self.limitingMagnitudeRawImage(img)
        noise = extractorNoise(img, fwhm/2.355, segment_radius, flat_noise=True, x_avoid=x_avoid,
            y_avoid=y_avoid, mask=getattr(self, 'mask', None), gamma=gamma,
            bit_depth=self.config.bit_depth, roundness_threshold=roundness_threshold,
            max_feature_ratio=max_feature_ratio, raw_img=raw_img, dark=dark, flat_struct=flat_struct)
        factor = noise['noise_factor']

        # Keep it for the next photometry, with the floor of the image measured with it (for the magnitude errors
        #   of the photometry, photometryFluxFloor)
        cache[1][sub_key] = (factor, noise.get('flux_floor', np.nan))

        return factor


    def photometry(self, show_plot=False, force_update=False):
        """
        Perform the photometry on selected stars. Updates residual text above and below picked stars

        Arguments:
            show_plot: if true, will show a plot of the photometry

        """

        if not self.hasData():
            return

        ### Make a photometry plot

        # Highly variable star types to exclude from photometric calibration
        # These can vary by many magnitudes, making them unreliable for photometry
        EXCLUDE_FROM_PHOTOMETRY = {
            'Mira', 'Mira_Candidate',  # Can vary by 6-8 magnitudes
            'RCrBV*', 'RCrBV*_Candidate',  # R CrB stars can fade by 8+ magnitudes
            'CataclyV*', 'CataclyV*_Candidate',  # Cataclysmic variables with outbursts
            'Nova', 'Nova_Candidate',  # Novae
            'IrregularV*',  # Irregular variables
        }

        # Extract star intensities and star magnitudes
        star_coords = []
        radius_list = []
        px_intens_list = []
        catalog_ra = []
        catalog_dec = []
        catalog_mags = []
        elevation_list = []
        snr_list = []
        saturation_list = []
        fwhm_list = []
        variable_star_list = []  # Track highly variable stars to exclude from photometry

        aperture_radius_list = []
        source_list = []
        fit_settings_list = []
        aperture_gamma_list = []

        for paired_star, pair_entry in zip(self.paired_stars.allCoords(), self.paired_stars.paired_stars):

            img_star, catalog_star = paired_star

            star_x, star_y, fwhm, px_intens, snr, saturated = img_star
            star_ra, star_dec, star_mag = catalog_star

            # Skip intensities which were not properly calculated
            lsp = np.log10(px_intens)
            if np.isnan(lsp) or np.isinf(lsp):
                continue

            star_coords.append([star_x, star_y])
            radius_list.append(np.hypot(star_x - self.platepar.X_res/2, star_y - self.platepar.Y_res/2))
            px_intens_list.append(px_intens)
            catalog_ra.append(star_ra)
            catalog_dec.append(star_dec)
            catalog_mags.append(star_mag)
            snr_list.append(snr)
            saturation_list.append(saturated)
            fwhm_list.append(fwhm)

            # The measurement of the pair, the settings of the star fit of a detected star and the aperture
            #   radius of a manual pick (kept with its sky object), None if not stored
            aperture_radius_list.append(getattr(pair_entry[4], 'aperture_radius', None))
            source_list.append(getattr(pair_entry[4], 'measured_by', None))
            aperture_gamma_list.append(getattr(pair_entry[4], 'aperture_gamma', None))
            fit_settings_list.append(getattr(pair_entry[4], 'star_fit_settings', None))

            # Check if this is a highly variable star that should be excluded from photometry
            is_variable = False
            if hasattr(self, 'catalog_stars_simbad_otypes') and self.catalog_stars_simbad_otypes is not None:
                # Find the closest catalog star by RA/Dec to get its object type
                ra_diff = np.abs(self.catalog_stars[:, 0] - star_ra)
                dec_diff = np.abs(self.catalog_stars[:, 1] - star_dec)
                dist = np.sqrt(ra_diff**2 + dec_diff**2)
                closest_idx = np.argmin(dist)
                if dist[closest_idx] < 0.01:  # Within ~36 arcsec
                    otype = self.catalog_stars_simbad_otypes[closest_idx].strip()
                    if otype in EXCLUDE_FROM_PHOTOMETRY:
                        is_variable = True
            variable_star_list.append(is_variable)

            # Compute the azimuth and elevation of the star
            _, alt = trueRaDec2ApparentAltAz(star_ra, star_dec, date2JD(*self.img_handle.currentTime()),
                                                self.platepar.lat, self.platepar.lon, 
                                                self.platepar.refraction,
                                                refraction_scale=refractionScale(self.platepar.elev))
            
            elevation_list.append(alt)


        # Skip the photometry if there are no stars
        if len(star_coords) == 0:
            
            self.photom_fit_stddev = None
            self.photom_fit_resids = []

            return


        self.residual_text.clear()

        # Compute apparent magnitude corrected for extinction
        catalog_mags = extinctionCorrectionTrueToApparent(catalog_mags, catalog_ra, catalog_dec,
                                                            date2JD(*self.img_handle.currentTime()),
                                                            self.platepar)


        # Determine if the vignetting should be kept fixed. Only if:
        # a) Explicitly kept fixed
        # b) The flat is used, then the vignetting coeff is zero
        fixed_vignetting = None
        if self.flat_struct is not None:
            fixed_vignetting = 0.0

        elif self.platepar.vignetting_fixed:
            fixed_vignetting = self.platepar.vignetting_coeff

        
        # The S/N of every pair against the sky (the noise of its own measurement on empty sky of the image) and the
        #   error of its measured magnitude (the S/N of the flux with the flux floor of the night)
        star_coords_arr = np.array(star_coords)
        lm_snr = self.limitingMagnitudeSNR(star_coords_arr[:, 0], star_coords_arr[:, 1], px_intens_list,
                                           fwhm_list, aperture_radii=aperture_radius_list, sources=source_list,
                                           star_fit_settings=fit_settings_list,
                                           aperture_gammas=aperture_gamma_list)
        self.photom_snr = lm_snr
        weights = photometryWeights(px_intens_list, lm_snr, self.photometryFluxFloor())

        # We need at least 3 stars for a robust photometry fit. Preferably, saturated and highly variable stars
        #   are excluded from the fit, as far as enough stars remain
        exclude_list = photometryExcludeList(saturation_list, variable_star_list)

        # Fit the photometric offset (disable vignetting fit if a flat is used)
        # The fit is weighted by the magnitude errors of the stars to reduce the influence of faint stars with
        #  large errors
        photom_params, self.photom_fit_stddev, self.photom_fit_resids = photometryFit(
            px_intens_list, radius_list, catalog_mags, fixed_vignetting=fixed_vignetting,
            weights=weights, exclude_list=exclude_list)

        photom_offset, vignetting_coeff = photom_params

        # Set photometry parameters
        self.platepar.mag_0 = -2.5
        self.platepar.mag_lev = photom_offset
        self.platepar.mag_lev_stddev = self.photom_fit_stddev
        self.platepar.vignetting_coeff = vignetting_coeff

        # Compute the limiting magnitude from the calibrated (vignetting + extinction corrected) apparent
        # magnitudes, as in the calibration report. The predicted magnitude per star equals the catalog
        # magnitude minus the fit residual. The S/N is measured against the noise each pair's measurement (the
        # extractor's or centroid's) has on empty sky of the image (the S/N of the CALSTARS files and of the
        # picks counts the background level as noise). The stars at the S/N cap of the CALSTARS files and the
        # saturated ones are excluded, as in the report
        predicted_mags = np.array(catalog_mags) - np.array(self.photom_fit_resids)
        self.limiting_mag_info = limitingMagnitude(
            predicted_mags, lm_snr, snr_targets=(5, 10),
            exclude_mask=limitingMagnitudeExcludeMask(snr_list, saturated=saturation_list,
                                                      snr_cap=self.detectionsSNRCap(
                                                          convertFRNameToFF(self.img_handle.name()))))

        # Update the values in the platepar tab in the GUI
        self.tab.param_manager.updatePlatepar()

        if self.selected_stars_visible and (len(star_coords) > 0):

            # Plot photometry deviations on the main plot as colour coded rings
            star_coords = np.array(star_coords)
            star_coords_x, star_coords_y = star_coords.T

            std = np.std(self.photom_fit_resids)
            for star_x, star_y, fit_diff, star_mag, snr in zip(star_coords_x, star_coords_y,
                                                            self.photom_fit_resids, catalog_mags,
                                                            lm_snr
                                                            ):

                photom_resid_txt = "{:.2f}".format(fit_diff)

                snr_txt = "S/N\n{:.1f}".format(snr)

                # Determine the size of the residual text, larger the residual, larger the text
                photom_resid_size = int(8 + np.abs(fit_diff)/(np.max(np.abs(self.photom_fit_resids))/5.0))

                # Determine the RGB color of the SNR text, on the scale of the S/N against the sky (2-5 times the
                # S/N of the older CALSTARS files). S/N >= 20 is green, 10-20 yellow, 5-10 orange, below 5
                # (around the limiting magnitude) or unknown red
                if snr >= 20:
                    # Green
                    snr_color = QtGui.QColor(0, 255, 0)
                elif (snr < 20) and (snr >= 10):
                    # Yellow
                    snr_color = QtGui.QColor(255, 255, 0)
                elif (snr < 10) and (snr >= 5):
                    # Orange
                    snr_color = QtGui.QColor(255, 165, 0)
                else:
                    # Red
                    snr_color = QtGui.QColor(255, 0, 0)

                if self.stdev_text_filter*std <= abs(fit_diff):

                    # Add the photometric residual text below the star
                    text_resid = TextItem(photom_resid_txt, anchor=(0.5, -0.5), interaction=False)
                    text_resid.setPos(star_x, star_y)
                    text_resid.setFont(QtGui.QFont('Arial', photom_resid_size))
                    text_resid.setColor(QtGui.QColor(255, 255, 255))
                    text_resid.setAlign(QtCore.Qt.AlignmentFlag.AlignCenter)
                    self.residual_text.addTextItem(text_resid)

                    # Add the star magnitude above the star
                    text_mag = TextItem("{:+6.2f}".format(star_mag), anchor=(0.5, 1.5), interaction=False)
                    text_mag.setPos(star_x, star_y)
                    text_mag.setFont(QtGui.QFont('Arial', 10))
                    text_mag.setColor(QtGui.QColor(0, 255, 0))
                    text_mag.setAlign(QtCore.Qt.AlignmentFlag.AlignCenter)
                    self.residual_text.addTextItem(text_mag)

                    # Add SNR to the right of the star
                    text_snr = TextItem(snr_txt, anchor=(-0.25, 0.5), interaction=False)
                    text_snr.setPos(star_x, star_y)
                    text_snr.setFont(QtGui.QFont('Arial', 8))
                    text_snr.setColor(snr_color)
                    text_snr.setAlign(QtCore.Qt.AlignmentFlag.AlignCenter)
                    self.residual_text.addTextItem(text_snr)



            self.residual_text.update()

        # Check if the photometry plot should be auto-updated
        if (not show_plot) and (not force_update) and (self.fig_photometry is not None):
            if plt.fignum_exists(self.fig_photometry.number):
                force_update = True

        # Show the photometry fit plot
        if show_plot or force_update:

            # Check if figure already exists and is open - if so, close it (toggle off)
            if self.fig_photometry is not None:
                try:
                    if plt.fignum_exists(self.fig_photometry.number):
                        plt.close(self.fig_photometry)
                        self.fig_photometry = None
                        self.astrometry_plot_highlight_marker.hide()
                        self.astrometry_plot_highlight_marker2.hide()
                        self.astrometry_plot_highlight_marker_outer.hide()
                        self.astrometry_plot_highlight_marker2_outer.hide()
                        if not force_update:
                            return
                except Exception:
                    pass
                self.fig_photometry = None
                self.astrometry_plot_highlight_marker.hide()
                self.astrometry_plot_highlight_marker2.hide()
                self.astrometry_plot_highlight_marker_outer.hide()
                self.astrometry_plot_highlight_marker2_outer.hide()

            ### PLOT PHOTOMETRY FIT ###
            # Note: An almost identical code exists in Utils.CalibrationReport

            # # Init plot for photometry
            # fig_p, (ax_p, ax_r, ax_e) = plt.subplots(nrows=3, facecolor=None, figsize=(6.4, 8),
            #                                    gridspec_kw={'height_ratios': [3, 1, 1]})

            # Init plot for photometry
            self.fig_photometry = plt.figure(figsize=(10, 5), dpi=self.screenPlotDPI())
            fig_p = self.fig_photometry

            # Create a grid with 2 columns and 3 rows
            gs = gridspec.GridSpec(3, 2, width_ratios=[1, 1], height_ratios=[1, 1, 1])

            # Large plot on the left, spans all 3 rows
            ax_p = fig_p.add_subplot(gs[:, 0])

            # Three smaller plots on the right, stacked vertically
            ax_r = fig_p.add_subplot(gs[0, 1])
            ax_e = fig_p.add_subplot(gs[1, 1])
            ax_m = fig_p.add_subplot(gs[2, 1])

            # Set photometry window title
            setFigureWindowTitle(fig_p, 'Photometry')

            # Plot catalog magnitude vs. raw logsum of pixel intensities
            lsp_arr = np.log10(np.array(px_intens_list))
            ax_p.scatter(-2.5*lsp_arr, catalog_mags, s=5, c='r', zorder=3, alpha=0.5,
                            label="Raw (extinction corrected)", picker=5)

            # Circle saturated stars in red empty circles
            saturation_label_set = False
            for lsp, cat_mag, sat in zip(lsp_arr, catalog_mags, saturation_list):

                if sat:

                    # Set the label only once
                    if not saturation_label_set:
                        saturation_label = "Saturated"
                        saturation_label_set = True
                    else:
                        saturation_label = None

                    ax_p.scatter(-2.5*lsp, cat_mag, s=30, zorder=3, edgecolor='r',
                                    facecolor='none', label=saturation_label)

            # Plot catalog magnitude vs. raw logsum of pixel intensities (only when no flat is used)
            if self.flat_struct is None:
                lsp_corr_arr = np.log10(correctVignetting(np.array(px_intens_list),
                                                            np.array(radius_list),
                                                            self.platepar.vignetting_coeff))

                ax_p.scatter(-2.5*lsp_corr_arr, catalog_mags, s=5, c='b', zorder=3, alpha=0.5,
                                label="Corrected for vignetting")

            x_min, x_max = ax_p.get_xlim()
            y_min, y_max = ax_p.get_ylim()

            x_min_w = x_min - 3
            x_max_w = x_max + 3
            y_min_w = y_min - 3
            y_max_w = y_max + 3

            # Plot fit info
            fit_info = "{:+.1f}*LSP + {:.2f} $\\pm$ {:.2f} mag".format(self.platepar.mag_0,
                                                                        self.platepar.mag_lev,
                                                                        self.photom_fit_stddev) \
                        + "\nVignetting coeff = {:.5f} rad/px".format(self.platepar.vignetting_coeff) \
                        + "\nGamma = {:.2f}".format(self.platepar.gamma)

            print()
            print('Photometric fit:')
            print(fit_info)
            if self.limiting_mag_info is not None:
                print('Limiting magnitude fit:')
                print(self.limiting_mag_info['eqn_str'])
            print()

            # Plot the line fit
            logsum_arr = np.linspace(x_min_w, x_max_w, 10)
            ax_p.plot(
                logsum_arr,
                photomLine((10**(logsum_arr/(-2.5)), np.zeros_like(logsum_arr)), photom_offset,
                            self.platepar.vignetting_coeff),
                label=fit_info, linestyle='--', color='k', alpha=0.5, zorder=3)

            ax_p.legend()

            ax_p.set_ylabel("Catalog magnitude ({:s})".format(self.mag_band_string))
            ax_p.set_xlabel("Uncalibrated magnitude")

            # Set wider axis limits
            ax_p.set_xlim(x_min_w, x_max_w)
            ax_p.set_ylim(y_min_w, y_max_w)

            ax_p.invert_yaxis()
            ax_p.invert_xaxis()

            # Force equal aspect ratio
            ax_p.set_aspect('equal', adjustable='box')

            ax_p.grid()

            ###

            ### PLOT MAG DIFFERENCE BY RADIUS

            img_diagonal = np.hypot(self.platepar.X_res/2, self.platepar.Y_res/2)

            # Plot radius from centre vs. fit residual (including vignetting)
            ax_r.scatter(radius_list, self.photom_fit_resids, s=10, c='b', alpha=0.5, zorder=3, picker=5)

            # Plot a zero line
            ax_r.plot(np.linspace(0, img_diagonal, 10), np.zeros(10), linestyle='dashed', alpha=0.5,
                        color='k')

            # Plot the vignetting curve (only when no flat is used)
            if self.flat_struct is None:

                # Plot radius from centre vs. fit residual (excluding vignetting
                fit_resids_novignetting = catalog_mags - photomLine((np.array(px_intens_list), \
                                                                        np.array(radius_list)), \
                                                                        photom_offset, 0.0)
                ax_r.scatter(radius_list, fit_resids_novignetting, s=5, c='r', alpha=0.5, zorder=3)

                px_sum_tmp = 1000
                radius_arr_tmp = np.linspace(0, img_diagonal, 50)

                # Plot the vignetting curve
                vignetting_loss = 2.5*np.log10(px_sum_tmp) \
                                    - 2.5*np.log10(correctVignetting(px_sum_tmp, radius_arr_tmp,
                                                                    self.platepar.vignetting_coeff))

                ax_r.plot(radius_arr_tmp, vignetting_loss, linestyle='dotted', alpha=0.5, color='k',
                            label='Vignetting model')
                
                ax_r.legend()

            ax_r.grid()

            ax_r.set_ylabel("Fit res. (mag)")
            ax_r.set_xlabel("Radius from centre (px)")

            ax_r.set_xlim(0, img_diagonal)

            ### PLOT MAG DIFFERENCE BY ELEVATION

            # Plot elevation vs. fit residual
            ax_e.scatter(elevation_list, self.photom_fit_resids, s=10, c='b', alpha=0.5, zorder=3, picker=5)

            # Compute the fit residuals without extinction
            fit_resids_noext = \
                self.photom_fit_resids + self.platepar.extinction_scale*atmosphericExtinctionCorrection(
                    np.array(elevation_list), self.platepar.elev)
            
            # Plot elevation vs. fit residual (excluding extinction)
            ax_e.scatter(elevation_list, fit_resids_noext, s=5, c='k', alpha=0.5, zorder=3,
                            label="No extinction, vig. included")


            # Compute the extinction model
            elev_arr = np.linspace(np.min(elevation_list), np.max(elevation_list), 100)
            extinction_model = self.platepar.extinction_scale*atmosphericExtinctionCorrection(
                elev_arr, self.platepar.elev)
            
            # Plot the extinction model
            ax_e.plot(elev_arr, extinction_model, linestyle='dotted', alpha=0.5, color='k', 
                        label='Extinction model')
            

            # Plot a zero line
            ax_e.plot(elev_arr, np.zeros_like(elev_arr), linestyle='dashed', alpha=0.5, color='k')
            
            
            ax_e.grid()
            ax_e.legend()

            ax_e.set_ylabel("Fit res. (mag)")
            ax_e.set_xlabel("Elevation (deg)")

            ### PLOT MAG DIFFERENCE BY CATALOG MAGNITUDE (gamma diagnostic)

            catalog_mags_arr = np.array(catalog_mags)

            # Plot catalog magnitude vs. fit residual, colored by the S/N against the sky
            snr_color = np.clip(np.nan_to_num(self.photom_snr), 0, 40)
            sc_m = ax_m.scatter(catalog_mags_arr, self.photom_fit_resids, s=10, c=snr_color,
                            cmap='viridis', vmin=0, vmax=40, alpha=0.7, zorder=3, picker=5)

            # Add a colorbar for the SNR, with notches at the limiting-magnitude S/N targets
            cbar_m = fig_p.colorbar(sc_m, ax=ax_m, ticks=[0, 5, 10, 20, 30, 40])
            cbar_m.set_label("S/N")
            for snr_notch in (5, 10):
                cbar_m.ax.axhline(snr_notch, color='r', linewidth=1.2)

            # Zero line
            mag_min, mag_max = np.min(catalog_mags_arr), np.max(catalog_mags_arr)
            ax_m.plot([mag_min, mag_max], [0, 0], linestyle='dashed', alpha=0.5, color='k')

            # Draw the limiting magnitude at the target S/N values
            if self.limiting_mag_info is not None:

                # Colors set so the yellower line (higher S/N, brighter LM) is on the left and the
                # greener line (lower S/N, fainter LM) is on the right
                lm_colors = {5: 'green', 10: 'darkorange'}
                for snr_target, lm_mag in self.limiting_mag_info['lm'].items():
                    ax_m.axvline(lm_mag, linestyle='dashed', alpha=0.8,
                                    color=lm_colors.get(snr_target, 'm'),
                                    label="LM = {:.2f} mag @ S/N = {:g}".format(lm_mag, snr_target))

                # Show the model equation so users can compute the LM for any S/N
                ax_m.text(0.02, 0.03, self.limiting_mag_info['eqn_str'].split('\n')[0],
                            transform=ax_m.transAxes, fontsize=7, va='bottom', ha='left',
                            bbox=dict(boxstyle='round', fc='white', alpha=0.6, ec='none'))

                ax_m.legend(fontsize=7, loc='upper right')

            ax_m.grid()
            ax_m.set_ylabel("Fit res. (mag)")
            ax_m.set_xlabel("Catalog mag")

            ###

            self.photometry_fit_x_list = [sc[0] for sc in star_coords]
            self.photometry_fit_y_list = [sc[1] for sc in star_coords]

            self.photometry_plot_highlight_artists = {
                'ax_p': ax_p.plot([], [], 'ro', mfc='none', markersize=10, zorder=10)[0],
                'ax_r': ax_r.plot([], [], 'ro', mfc='none', markersize=10, zorder=10)[0],
                'ax_e': ax_e.plot([], [], 'ro', mfc='none', markersize=10, zorder=10)[0],
                'ax_m': ax_m.plot([], [], 'ro', mfc='none', markersize=10, zorder=10)[0]
            }

            self.photometry_fit_data = {
                'ax_p': (-2.5*lsp_arr, catalog_mags),
                'ax_r': (radius_list, self.photom_fit_resids),
                'ax_e': (elevation_list, self.photom_fit_resids),
                'ax_m': (catalog_mags_arr.tolist(), self.photom_fit_resids),
            }

            fig_p.canvas.mpl_connect('pick_event', self.onPhotometryPlotPick)

            fig_p.tight_layout()
            fig_p.show()

    def onPhotometryPlotPick(self, event):
        """ Highlight a star in the main window when clicked in the photometry residuals plot. """
        if event.mouseevent.button != 1:  # Left click only
            return
            
        ind = event.ind
        if len(ind) == 0:
            return
            
        # Get the first picked index
        star_idx = ind[0]
        
        if not hasattr(self, 'photometry_fit_x_list') or star_idx >= len(self.photometry_fit_x_list):
            return
            
        img_x = self.photometry_fit_x_list[star_idx]
        img_y = self.photometry_fit_y_list[star_idx]
        
        # Update the highlight markers (coordinates in pyqtgraph are x + 0.5, y + 0.5)
        self.astrometry_plot_highlight_marker.setData(x=[img_x + 0.5], y=[img_y + 0.5])
        self.astrometry_plot_highlight_marker2.setData(x=[img_x + 0.5], y=[img_y + 0.5])
        self.astrometry_plot_highlight_marker_outer.setData(x=[img_x + 0.5], y=[img_y + 0.5])
        self.astrometry_plot_highlight_marker2_outer.setData(x=[img_x + 0.5], y=[img_y + 0.5])
        
        # Ensure the markers are visible
        self.astrometry_plot_highlight_marker.show()
        self.astrometry_plot_highlight_marker2.show()
        self.astrometry_plot_highlight_marker_outer.show()
        self.astrometry_plot_highlight_marker2_outer.show()

        # Update all matplotlib subplots to circle the star
        if hasattr(self, 'photometry_fit_data') and hasattr(self, 'photometry_plot_highlight_artists'):
            for key, (x_arr, y_arr) in self.photometry_fit_data.items():
                if star_idx < len(x_arr) and star_idx < len(y_arr):
                    self.photometry_plot_highlight_artists[key].set_data([x_arr[star_idx]], [y_arr[star_idx]])
            if self.fig_photometry is not None:
                self.fig_photometry.canvas.draw_idle()


    def fitBandRatio(self):
        """Fit the optimal G:BP:RP band ratio that minimizes photometric residuals.

        Performs a 2D grid search over G, BP, RP flux fractions (rG + rBP + rRP = 1),
        runs photometryFit for each combination, and reports the ratio with the
        lowest stddev. The result is printed as a config-ready string.
        """

        # Check that we have individual G/BP/RP magnitudes
        if self.catalog_stars_bp is None or self.catalog_stars_rp is None:
            print("Band ratio fitting requires the GMN Star Catalog with BP/RP columns.")
            return
        if self.catalog_stars_g is None:
            print("Band ratio fitting requires the GMN Star Catalog with G column.")
            return

        # Check that we have enough paired stars
        if len(self.paired_stars) < 3:
            print("Need at least 3 paired stars for band ratio fitting.")
            return

        # Highly variable star types to exclude (same as photometry())
        EXCLUDE_FROM_PHOTOMETRY = {
            'Mira', 'Mira_Candidate', 'RCrBV*', 'RCrBV*_Candidate',
            'CataclyV*', 'CataclyV*_Candidate', 'Nova', 'Nova_Candidate',
            'IrregularV*',
        }

        # Check if BVRI magnitudes are available in the catalog
        has_bvri_catalog = all(
            getattr(self, 'catalog_stars_' + b, None) is not None
            for b in ['B', 'V', 'R', 'Ic']
        )

        # Collect paired star data with individual G/BP/RP magnitudes
        radius_list = []
        px_intens_list = []
        catalog_ra = []
        catalog_dec = []
        g_mags = []
        bp_mags = []
        rp_mags = []
        saturation_list = []
        variable_star_list = []

        # BVRI parallel lists (only for stars that also have valid BVRI)
        b_mags = []
        v_mags = []
        r_mags = []
        i_mags = []
        bvri_indices = []  # indices into the main lists for stars with valid BVRI

        # The pairs' positions, sizes and stored measurements, for their S/N against the sky
        star_coords = []
        fwhm_list = []
        pair_objs = []

        for paired_star, pair_entry in zip(self.paired_stars.allCoords(), self.paired_stars.paired_stars):

            img_star, catalog_star = paired_star
            star_x, star_y, fwhm, px_intens, snr, saturated = img_star
            star_ra, star_dec, star_mag = catalog_star

            # Skip invalid intensities
            lsp = np.log10(px_intens)
            if np.isnan(lsp) or np.isinf(lsp):
                continue

            # Look up the closest catalog star to get individual G/BP/RP
            ra_diff = np.abs(self.catalog_stars[:, 0] - star_ra)
            dec_diff = np.abs(self.catalog_stars[:, 1] - star_dec)
            dist = np.sqrt(ra_diff**2 + dec_diff**2)
            closest_idx = np.argmin(dist)

            if dist[closest_idx] > 0.01:  # Within ~36 arcsec
                continue

            g_val = self.catalog_stars_g[closest_idx]
            bp_val = self.catalog_stars_bp[closest_idx]
            rp_val = self.catalog_stars_rp[closest_idx]

            # Skip stars with missing G, BP or RP (NaN or zero sentinel)
            if any(np.isnan(v) or v == 0 for v in [g_val, bp_val, rp_val]):
                continue

            # Skip stars with unreliable Gaia BP/RP photometry.
            # For very bright stars (G < ~3), Gaia detectors saturate and BP/RP
            # values can be wildly wrong (e.g. BP = -2.87 for a G = 0.57 star).
            # Filter on BP-RP color: physical range is about [-0.5, 5.0].
            bp_rp = bp_val - rp_val
            if bp_rp < -0.5 or bp_rp > 5.0:
                continue

            # Check variable star exclusion
            is_variable = False
            if hasattr(self, 'catalog_stars_simbad_otypes') and self.catalog_stars_simbad_otypes is not None:
                otype = self.catalog_stars_simbad_otypes[closest_idx].strip()
                if otype in EXCLUDE_FROM_PHOTOMETRY:
                    is_variable = True

            cur_idx = len(radius_list)

            star_coords.append([star_x, star_y])
            fwhm_list.append(fwhm)
            pair_objs.append(pair_entry[4])
            radius_list.append(np.hypot(star_x - self.platepar.X_res/2,
                                        star_y - self.platepar.Y_res/2))
            px_intens_list.append(px_intens)
            catalog_ra.append(star_ra)
            catalog_dec.append(star_dec)
            g_mags.append(g_val)
            bp_mags.append(bp_val)
            rp_mags.append(rp_val)
            saturation_list.append(saturated)
            variable_star_list.append(is_variable)

            # Collect BVRI if available
            if has_bvri_catalog:
                b_val = self.catalog_stars_B[closest_idx]
                v_val = self.catalog_stars_V[closest_idx]
                r_val = self.catalog_stars_R[closest_idx]
                i_val = self.catalog_stars_Ic[closest_idx]

                # Only include if all four bands are valid (not NaN or zero)
                if not any(np.isnan(v) or v == 0 for v in [b_val, v_val, r_val, i_val]):
                    b_mags.append(b_val)
                    v_mags.append(v_val)
                    r_mags.append(r_val)
                    i_mags.append(i_val)
                    bvri_indices.append(cur_idx)

        if len(px_intens_list) < 3:
            print("Not enough paired stars with valid G/BP/RP for fitting ({:d} found).".format(
                len(px_intens_list)))
            return

        g_mags = np.array(g_mags)
        bp_mags = np.array(bp_mags)
        rp_mags = np.array(rp_mags)

        # Precompute fluxes
        g_flux = np.power(10, -0.4 * g_mags)
        bp_flux = np.power(10, -0.4 * bp_mags)
        rp_flux = np.power(10, -0.4 * rp_mags)

        # Determine fixed vignetting (same logic as photometry())
        fixed_vignetting = None
        if self.flat_struct is not None:
            fixed_vignetting = 0.0
        elif self.platepar.vignetting_fixed:
            fixed_vignetting = self.platepar.vignetting_coeff

        # The weights of the photometry: from the S/N of every pair against the sky and the flux floor
        star_coords = np.array(star_coords)
        band_snr = self.limitingMagnitudeSNR(star_coords[:, 0], star_coords[:, 1], px_intens_list, fwhm_list,
            aperture_radii=[getattr(obj, 'aperture_radius', None) for obj in pair_objs],
            sources=[getattr(obj, 'measured_by', None) for obj in pair_objs],
            star_fit_settings=[getattr(obj, 'star_fit_settings', None) for obj in pair_objs],
            aperture_gammas=[getattr(obj, 'aperture_gamma', None) for obj in pair_objs])
        weights = photometryWeights(px_intens_list, band_snr, self.photometryFluxFloor())

        # Exclude the saturated and the variable stars as far as enough stars remain, the same as photometry()
        exclude_list = photometryExcludeList(saturation_list, variable_star_list)

        jd = date2JD(*self.img_handle.currentTime())

        # 2D grid search over (rG, rBP) with rRP = 1 - rG - rBP
        # Step size of 0.05 gives ~210 valid grid points
        step = 0.05
        grid_vals = np.arange(0, 1 + step/2, step)
        best_stddev = np.inf
        best_rg, best_rbp, best_rrp = 0, 0, 1

        # Store results for heatmap
        grid_results = {}

        for rg in grid_vals:
            for rbp in grid_vals:
                rrp = 1.0 - rg - rbp
                if rrp < -0.001:  # Allow tiny float error
                    continue
                rrp = max(rrp, 0.0)

                # Compute synthetic magnitude by combining fluxes
                total_flux = rg * g_flux + rbp * bp_flux + rrp * rp_flux
                total_flux = np.maximum(total_flux, 1e-30)
                test_mags = -2.5 * np.log10(total_flux)

                # Apply extinction correction
                test_mags_ext = extinctionCorrectionTrueToApparent(
                    test_mags.tolist(), list(catalog_ra), list(catalog_dec),
                    jd, self.platepar)

                try:
                    _, stddev, _ = photometryFit(
                        px_intens_list, radius_list, test_mags_ext,
                        fixed_vignetting=fixed_vignetting,
                        weights=weights, exclude_list=exclude_list)

                    grid_results[(rg, rbp)] = stddev

                    if stddev < best_stddev:
                        best_stddev = stddev
                        best_rg, best_rbp, best_rrp = rg, rbp, rrp
                except Exception:
                    pass

        # No ratio gave a usable fit, so there is no ratio to report
        if not np.isfinite(best_stddev):
            print("Band ratio fit failed: no band ratio gave a valid photometry fit.")
            return

        # Compute the full photometry fit with the best ratio
        best_total_flux = best_rg * g_flux + best_rbp * bp_flux + best_rrp * rp_flux
        best_mags = -2.5 * np.log10(np.maximum(best_total_flux, 1e-30))
        best_mags_ext = extinctionCorrectionTrueToApparent(
            best_mags.tolist(), list(catalog_ra), list(catalog_dec), jd, self.platepar)
        best_params, _, best_resids = photometryFit(
            px_intens_list, radius_list, best_mags_ext,
            fixed_vignetting=fixed_vignetting,
            weights=weights, exclude_list=exclude_list)

        # Also compute the full photometry fit with current band ratios for comparison
        current_mags = np.array([self.catalog_stars[
            np.argmin(np.sqrt((self.catalog_stars[:, 0] - ra)**2 +
                              (self.catalog_stars[:, 1] - dec)**2)), 2]
            for ra, dec in zip(catalog_ra, catalog_dec)])
        current_mags_ext = extinctionCorrectionTrueToApparent(
            current_mags.tolist(), list(catalog_ra), list(catalog_dec), jd, self.platepar)
        try:
            current_params, current_stddev, current_resids = photometryFit(
                px_intens_list, radius_list, current_mags_ext,
                fixed_vignetting=fixed_vignetting,
                weights=weights, exclude_list=exclude_list)
        except Exception:
            current_stddev = np.inf
            current_resids = np.zeros(len(px_intens_list))
            current_params = (0, 0)

        # Format the config string
        config_str = "0.00,0.00,0.00,0.00,{:.2f},{:.2f},{:.2f}".format(
            best_rg, best_rbp, best_rrp)

        # Print results
        print()
        print("=" * 60)
        print("G:BP:RP BAND RATIO FIT")
        print("=" * 60)
        print("  Stars used: {:d}".format(
            sum(1 for e in exclude_list if not e)))
        print("  Best ratio: {:.2f} G + {:.2f} BP + {:.2f} RP".format(
            best_rg, best_rbp, best_rrp))
        print("  Fit stddev: {:.3f} mag".format(best_stddev))
        print("  Current:    {:.3f} mag ({:s})".format(
            current_stddev, self.mag_band_string))
        print()
        print("  Config line:")
        print("  star_catalog_band_ratios: {:s}".format(config_str))
        print()

        # Diagnostic: show stars with largest magnitude difference
        mag_diff = np.abs(best_mags - current_mags)
        sort_idx = np.argsort(mag_diff)[::-1]
        n_excluded = sum(exclude_list)
        print("  Excluded: {:d} (saturated/variable)".format(n_excluded))
        print()
        print("  Top 10 stars by |current - best| magnitude difference:")
        print("  {:>6s}  {:>6s}  {:>6s}  {:>6s}  {:>6s}  {:>7s}  {:>5s}".format(
            "curr", "G", "BP", "RP", "best", "diff", "excl"))
        for i in sort_idx[:10]:
            excl_str = "  *" if exclude_list[i] else ""
            print("  {:6.2f}  {:6.2f}  {:6.2f}  {:6.2f}  {:6.2f}  {:+7.3f}{:s}".format(
                current_mags[i], g_mags[i], bp_mags[i], rp_mags[i], best_mags[i],
                best_mags[i] - current_mags[i], excl_str))

        print("=" * 60)
        print()

        # Vignetting vs extinction interaction: 2D sweep to show how the optimal
        # extinction scale changes as a function of fixed vignetting coefficient.
        # This reveals the degeneracy between the two corrections.
        current_ext_scale = self.platepar.extinction_scale
        if abs(current_ext_scale) > 0.001:
            # Extract scale-independent per-star extinction delta
            ext_delta_arr = np.array(best_mags_ext) - best_mags
            raw_ext_delta = ext_delta_arr / current_ext_scale

            # Determine vignetting range: 0 to the free-fit value
            vig_max = best_params[1]  # vignetting from the free fit
            if vig_max < 0.0001:
                vig_max = 0.001  # minimum range if free fit gives ~0
            vig_steps = np.linspace(0, vig_max * 1.2, 15)
            ext_scales = np.arange(0, 2.05, 0.05)

            print("VIGNETTING vs EXTINCTION INTERACTION")
            print("=" * 60)
            print("  Extinction range: {:.2f} - {:.2f} mag".format(
                np.min(raw_ext_delta), np.max(raw_ext_delta)))
            print()
            print("  {:>10s}  {:>10s}  {:>10s}".format(
                "vig", "best_ext", "stddev"))
            print("  " + "-" * 34)

            best_overall_stddev = np.inf
            best_overall_vig = 0
            best_overall_ext = 0

            for vig_val in vig_steps:
                best_ext_stddev = np.inf
                best_ext_scale = 0

                for test_scale in ext_scales:
                    test_mags_local = (best_mags + test_scale * raw_ext_delta).tolist()
                    try:
                        _, stddev, _ = photometryFit(
                            px_intens_list, radius_list, test_mags_local,
                            fixed_vignetting=vig_val,
                            weights=weights, exclude_list=exclude_list)
                        if stddev < best_ext_stddev:
                            best_ext_stddev = stddev
                            best_ext_scale = test_scale
                    except Exception:
                        pass

                marker = ""
                if best_ext_stddev < best_overall_stddev:
                    best_overall_stddev = best_ext_stddev
                    best_overall_vig = vig_val
                    best_overall_ext = best_ext_scale

                print("  {:10.6f}  {:10.2f}  {:10.4f}".format(
                    vig_val, best_ext_scale, best_ext_stddev))

            print("  " + "-" * 34)
            print("  Best: vig={:.6f}, ext={:.2f}, stddev={:.4f}".format(
                best_overall_vig, best_overall_ext, best_overall_stddev))
            print("  Free fit:  vig={:.6f}, ext={:.2f}, stddev={:.4f}".format(
                best_params[1], current_ext_scale, best_stddev))
            print("=" * 60)
            print()

        # --- BVRI band ratio fit (optimizer) ---
        has_bvri_data = len(b_mags) >= 3
        bvri_fit_result = None  # Will hold (params, stddev, mags_ext, fit_params) if successful

        if not has_bvri_catalog:
            print("BVRI data not available in this catalog.")
            print()
        elif not has_bvri_data:
            print("BVRI: fewer than 3 stars with valid B/V/R/Ic ({:d} found), skipping.".format(
                len(b_mags)))
            print()
        else:
            b_mags_arr = np.array(b_mags)
            v_mags_arr = np.array(v_mags)
            r_mags_arr = np.array(r_mags)
            i_mags_arr = np.array(i_mags)
            bvri_idx = np.array(bvri_indices)

            b_flux = np.power(10, -0.4 * b_mags_arr)
            v_flux = np.power(10, -0.4 * v_mags_arr)
            r_flux = np.power(10, -0.4 * r_mags_arr)
            i_flux = np.power(10, -0.4 * i_mags_arr)

            # Build BVRI-specific parallel arrays (subset of the main lists)
            px_intens_list_bvri = [px_intens_list[j] for j in bvri_idx]
            radius_list_bvri = [radius_list[j] for j in bvri_idx]
            catalog_ra_bvri = [catalog_ra[j] for j in bvri_idx]
            catalog_dec_bvri = [catalog_dec[j] for j in bvri_idx]
            weights_bvri = np.array([weights[j] for j in bvri_idx])
            exclude_list_bvri = photometryExcludeList([saturation_list[j] for j in bvri_idx],
                [variable_star_list[j] for j in bvri_idx])

            def bvri_objective(params):
                rB, rV, rR = params
                rI = 1.0 - rB - rV - rR
                if rB < 0 or rV < 0 or rR < 0 or rI < 0:
                    return 1e6
                total_flux = rB*b_flux + rV*v_flux + rR*r_flux + rI*i_flux
                total_flux = np.maximum(total_flux, 1e-30)
                test_mags = -2.5 * np.log10(total_flux)
                test_mags_ext = extinctionCorrectionTrueToApparent(
                    test_mags.tolist(), list(catalog_ra_bvri), list(catalog_dec_bvri),
                    jd, self.platepar)
                try:
                    _, stddev, _ = photometryFit(
                        px_intens_list_bvri, radius_list_bvri, test_mags_ext,
                        fixed_vignetting=fixed_vignetting,
                        weights=weights_bvri, exclude_list=exclude_list_bvri)
                    return stddev
                except Exception:
                    return 1e6

            # Multiple starting points to avoid local minima
            starts = [
                (0.00, 1.00, 0.00),  # pure V
                (0.25, 0.25, 0.25),  # equal BVR (I=0.25)
                (0.00, 0.00, 1.00),  # pure R
                (0.15, 0.30, 0.25),  # default Sony BVRI
            ]
            best_bvri_result = None
            for x0 in starts:
                res = scipy.optimize.minimize(bvri_objective, x0, method='Nelder-Mead',
                                              options={'xatol': 0.01, 'fatol': 0.001})
                if best_bvri_result is None or res.fun < best_bvri_result.fun:
                    best_bvri_result = res

            best_rb, best_rv, best_rr = best_bvri_result.x
            best_ri = 1.0 - best_rb - best_rv - best_rr
            # Clamp negatives from float noise
            best_rb, best_rv, best_rr, best_ri = [max(0, x) for x in [best_rb, best_rv, best_rr, best_ri]]

            # Compute the full photometry fit with the best BVRI ratio
            bvri_total_flux = best_rb*b_flux + best_rv*v_flux + best_rr*r_flux + best_ri*i_flux
            bvri_best_mags = -2.5 * np.log10(np.maximum(bvri_total_flux, 1e-30))
            bvri_best_mags_ext = extinctionCorrectionTrueToApparent(
                bvri_best_mags.tolist(), list(catalog_ra_bvri), list(catalog_dec_bvri),
                jd, self.platepar)
            try:
                bvri_fit_params, _, bvri_resids = photometryFit(
                    px_intens_list_bvri, radius_list_bvri, bvri_best_mags_ext,
                    fixed_vignetting=fixed_vignetting,
                    weights=weights_bvri, exclude_list=exclude_list_bvri)
                bvri_fit_result = (best_bvri_result.x, best_bvri_result.fun,
                                   bvri_best_mags_ext, bvri_fit_params)
            except Exception:
                bvri_fit_result = None

            # Compute stddev for the current/default BVRI ratios for comparison
            # Use config BVRI ratios if set, otherwise fall back to Sony CMOS default
            cur_bvri = self.config.star_catalog_band_ratios  # [B, V, R, Ic, G, BP, RP]
            cur_rb, cur_rv, cur_rr, cur_ri = cur_bvri[0], cur_bvri[1], cur_bvri[2], cur_bvri[3]
            cur_bvri_sum = cur_rb + cur_rv + cur_rr + cur_ri
            if cur_bvri_sum == 0:
                # Fall back to Sony CMOS default
                cur_rb, cur_rv, cur_rr, cur_ri = 0.15, 0.30, 0.25, 0.30
                cur_bvri_sum = 1.0
                cur_bvri_label = "Sony default"
            else:
                cur_bvri_label = "config"
            # Normalize to sum=1 for fair comparison
            cur_rb_n = cur_rb/cur_bvri_sum
            cur_rv_n = cur_rv/cur_bvri_sum
            cur_rr_n = cur_rr/cur_bvri_sum
            cur_ri_n = cur_ri/cur_bvri_sum
            cur_bvri_flux = cur_rb_n*b_flux + cur_rv_n*v_flux + cur_rr_n*r_flux + cur_ri_n*i_flux
            cur_bvri_mags = -2.5 * np.log10(np.maximum(cur_bvri_flux, 1e-30))
            cur_bvri_mags_ext = extinctionCorrectionTrueToApparent(
                cur_bvri_mags.tolist(), list(catalog_ra_bvri), list(catalog_dec_bvri),
                jd, self.platepar)
            try:
                _, cur_bvri_stddev, _ = photometryFit(
                    px_intens_list_bvri, radius_list_bvri, cur_bvri_mags_ext,
                    fixed_vignetting=fixed_vignetting,
                    weights=weights_bvri, exclude_list=exclude_list_bvri)
            except Exception:
                cur_bvri_stddev = np.inf
            cur_bvri_str = "{:.2f}B+{:.2f}V+{:.2f}R+{:.2f}Ic ({:s})".format(
                cur_rb_n, cur_rv_n, cur_rr_n, cur_ri_n, cur_bvri_label)

            # Print BVRI results
            bvri_config_str = "{:.2f},{:.2f},{:.2f},{:.2f},0.00,0.00,0.00".format(
                best_rb, best_rv, best_rr, best_ri)
            print()
            print("=" * 60)
            print("B:V:R:I BAND RATIO FIT")
            print("=" * 60)
            print("  Stars used: {:d}".format(
                sum(1 for e in exclude_list_bvri if not e)))
            print("  Best ratio: {:.2f} B + {:.2f} V + {:.2f} R + {:.2f} Ic".format(
                best_rb, best_rv, best_rr, best_ri))
            print("  Fit stddev: {:.3f} mag".format(best_bvri_result.fun))
            print("  Current:    {:.3f} mag ({:s})".format(
                cur_bvri_stddev, cur_bvri_str))
            print()
            print("  Config line:")
            print("  star_catalog_band_ratios: {:s}".format(bvri_config_str))
            print("=" * 60)
            print()

        ### Comparison plot ###
        exclude_arr = np.array(exclude_list, dtype=bool)
        px_arr = np.array(px_intens_list)
        radius_arr = np.array(radius_list)
        lsp_raw = np.log10(px_arr)

        # Compute vignetting-corrected LSP using the best-fit vignetting from each fit
        current_vig = current_params[1]
        best_vig = best_params[1]
        lsp_corr_current = np.log10(correctVignetting(px_arr, radius_arr, current_vig))
        lsp_corr_best = np.log10(correctVignetting(px_arr, radius_arr, best_vig))

        current_mags_ext_arr = np.array(current_mags_ext)
        best_mags_ext_arr = np.array(best_mags_ext)

        n_cols = 4 if bvri_fit_result is not None else 3
        fig = plt.figure(figsize=(4.5*n_cols, 5))
        gs_plot = gridspec.GridSpec(1, n_cols, width_ratios=[1]*n_cols)

        # --- Left panel: ternary heatmap as 2D G vs BP (RP = 1-G-BP) ---
        ax_heat = fig.add_subplot(gs_plot[0])
        n_grid = len(grid_vals)
        heatmap = np.full((n_grid, n_grid), np.nan)
        for (rg, rbp), stddev in grid_results.items():
            ig = int(round(rg / step))
            ibp = int(round(rbp / step))
            if 0 <= ig < n_grid and 0 <= ibp < n_grid:
                heatmap[ibp, ig] = stddev

        im = ax_heat.imshow(heatmap, origin='lower', aspect='auto',
                            extent=[0, 1, 0, 1], cmap='viridis_r')
        ax_heat.plot(best_rg, best_rbp, 'r*', markersize=15, zorder=5,
                     label="Best: {:.2f}G+{:.2f}BP+{:.2f}RP\n$\\sigma$={:.3f}".format(
                         best_rg, best_rbp, best_rrp, best_stddev))
        ax_heat.set_xlabel("G fraction")
        ax_heat.set_ylabel("BP fraction")
        ax_heat.set_title("G:BP:RP Stddev Map (RP = 1-G-BP)")
        ax_heat.legend(fontsize=7, loc='upper right')
        fig.colorbar(im, ax=ax_heat, label='stddev (mag)', shrink=0.8)

        # Compute shared axis limits for both photometry panels
        x_cur = -2.5 * lsp_corr_current
        x_best = -2.5 * lsp_corr_best
        x_min = min(np.min(x_cur), np.min(x_best)) - 1
        x_max = max(np.max(x_cur), np.max(x_best)) + 1
        y_min = min(np.min(current_mags_ext_arr), np.min(best_mags_ext_arr)) - 1
        y_max = max(np.max(current_mags_ext_arr), np.max(best_mags_ext_arr)) + 1

        # Fit line x range
        x_line = np.linspace(x_min, x_max, 10)

        # Helper to plot a photometry panel (matching the style of the main photometry plot)
        def plot_photom_panel(ax, cat_mags, lsp_raw, lsp_corr, fit_params, title, ylabel):
            incl = ~exclude_arr

            # Raw points (red)
            ax.scatter(-2.5*lsp_raw[incl], cat_mags[incl],
                       s=5, c='r', alpha=0.5, zorder=3, label="Raw")

            # Vignetting-corrected points (blue)
            ax.scatter(-2.5*lsp_corr[incl], cat_mags[incl],
                       s=5, c='b', alpha=0.5, zorder=3, label="Vig. corrected")

            # Excluded stars
            if np.any(exclude_arr):
                ax.scatter(-2.5*lsp_corr[exclude_arr], cat_mags[exclude_arr],
                           s=20, zorder=2, edgecolor='r', facecolor='none')

            # Fit line (at radius=0, i.e. no vignetting)
            photom_offset, vig_coeff = fit_params
            fit_info = "{:+.1f}*LSP + {:.2f}".format(-2.5, photom_offset) \
                     + "\nVig = {:.5f} rad/px".format(vig_coeff)
            ax.plot(x_line,
                    photomLine((10**(x_line/(-2.5)), np.zeros_like(x_line)), *fit_params),
                    'k--', alpha=0.5, label=fit_info)

            ax.legend(fontsize=7, loc='upper left')
            ax.set_xlabel("Uncalibrated magnitude")
            ax.set_ylabel(ylabel)
            ax.set_title(title)
            ax.set_xlim(x_min, x_max)
            ax.set_ylim(y_min, y_max)
            ax.invert_xaxis()
            ax.invert_yaxis()
            ax.grid(True, alpha=0.3)

        # --- Center panel: current band ratios ---
        ax_cur = fig.add_subplot(gs_plot[1])
        plot_photom_panel(ax_cur, current_mags_ext_arr, lsp_raw, lsp_corr_current,
                          current_params,
                          "Current: $\\sigma$ = {:.3f} mag".format(current_stddev),
                          "Catalog mag ({:s})".format(self.mag_band_string))

        # --- Right panel: best G:BP:RP ---
        ax_best = fig.add_subplot(gs_plot[2])
        plot_photom_panel(ax_best, best_mags_ext_arr, lsp_raw, lsp_corr_best,
                          best_params,
                          "Best: $\\sigma$ = {:.3f} mag".format(best_stddev),
                          "Catalog mag ({:.0f}G+{:.0f}BP+{:.0f}RP)".format(
                              best_rg*100, best_rbp*100, best_rrp*100))

        # --- BVRI panel (if available) ---
        if bvri_fit_result is not None:
            bvri_params_opt, bvri_stddev_opt, bvri_mags_ext, bvri_fit_params_phot = bvri_fit_result
            bvri_rb, bvri_rv, bvri_rr = bvri_params_opt
            bvri_ri = max(0, 1.0 - bvri_rb - bvri_rv - bvri_rr)

            # Build BVRI-subset arrays for plotting
            bvri_idx = np.array(bvri_indices)
            bvri_px_arr = np.array([px_intens_list[j] for j in bvri_idx])
            bvri_radius_arr = np.array([radius_list[j] for j in bvri_idx])
            bvri_exclude_arr = np.array(exclude_list_bvri, dtype=bool)
            bvri_mags_ext_arr = np.array(bvri_mags_ext)

            bvri_lsp_raw = np.log10(bvri_px_arr)
            bvri_vig = bvri_fit_params_phot[1]
            bvri_lsp_corr = np.log10(correctVignetting(bvri_px_arr, bvri_radius_arr, bvri_vig))

            ax_bvri = fig.add_subplot(gs_plot[3])
            incl_bvri = ~bvri_exclude_arr

            ax_bvri.scatter(-2.5*bvri_lsp_raw[incl_bvri], bvri_mags_ext_arr[incl_bvri],
                            s=5, c='r', alpha=0.5, zorder=3, label="Raw")
            ax_bvri.scatter(-2.5*bvri_lsp_corr[incl_bvri], bvri_mags_ext_arr[incl_bvri],
                            s=5, c='b', alpha=0.5, zorder=3, label="Vig. corrected")
            if np.any(bvri_exclude_arr):
                ax_bvri.scatter(-2.5*bvri_lsp_corr[bvri_exclude_arr], bvri_mags_ext_arr[bvri_exclude_arr],
                                s=20, zorder=2, edgecolor='r', facecolor='none')

            photom_offset_bvri, vig_coeff_bvri = bvri_fit_params_phot
            fit_info_bvri = "{:+.1f}*LSP + {:.2f}".format(-2.5, photom_offset_bvri) \
                          + "\nVig = {:.5f} rad/px".format(vig_coeff_bvri)
            ax_bvri.plot(x_line,
                         photomLine((10**(x_line/(-2.5)), np.zeros_like(x_line)), *bvri_fit_params_phot),
                         'k--', alpha=0.5, label=fit_info_bvri)

            ax_bvri.legend(fontsize=7, loc='upper left')
            ax_bvri.set_xlabel("Uncalibrated magnitude")
            ax_bvri.set_ylabel("Catalog mag ({:.0f}B+{:.0f}V+{:.0f}R+{:.0f}Ic)".format(
                bvri_rb*100, bvri_rv*100, bvri_rr*100, bvri_ri*100))
            ax_bvri.set_title("BVRI: $\\sigma$ = {:.3f} mag".format(bvri_stddev_opt))
            ax_bvri.set_xlim(x_min, x_max)
            ax_bvri.set_ylim(y_min, y_max)
            ax_bvri.invert_xaxis()
            ax_bvri.invert_yaxis()
            ax_bvri.grid(True, alpha=0.3)

            suptitle_str = "G/BP/RP: {:s}  |  BVRI: {:s}".format(config_str, bvri_config_str)
        else:
            suptitle_str = "star_catalog_band_ratios: {:s}".format(config_str)

        fig.suptitle(suptitle_str, fontsize=10, fontweight='bold')
        fig.tight_layout()
        fig.show()


    def filterPhotometricOutliers(self, sigma_threshold=2.5):
        """
        Filter paired_stars by removing photometric outliers.

        Performs preliminary photometry and removes stars whose magnitude
        residuals exceed sigma_threshold standard deviations.

        Arguments:
            sigma_threshold: [float] Number of standard deviations for outlier detection.

        Returns:
            int: Number of stars removed.
        """
        if len(self.paired_stars) < 10:
            return 0

        # Collect magnitude residuals for non-saturated stars
        residuals = []
        valid_indices = []
        ra_list = []
        dec_list = []

        for i, (x, y, fwhm, intens_acc, obj, snr, saturated) in enumerate(
                self.paired_stars.paired_stars):

            # Skip saturated stars
            if saturated:
                continue

            # Skip geo points (only process catalog stars)
            if hasattr(obj, 'pick_type') and obj.pick_type == "geopoint":
                continue

            ra, dec, cat_mag = obj.coords()

            # Skip invalid intensities
            if intens_acc <= 0 or np.isnan(intens_acc) or np.isinf(intens_acc):
                continue

            # Compute instrumental magnitude
            inst_mag = -2.5 * np.log10(intens_acc)

            # Store for extinction correction
            residuals.append((cat_mag, inst_mag))
            valid_indices.append(i)
            ra_list.append(ra)
            dec_list.append(dec)

        if len(residuals) < 5:
            return 0

        # Apply extinction correction to catalog magnitudes
        cat_mags = np.array([r[0] for r in residuals])
        inst_mags = np.array([r[1] for r in residuals])

        cat_mags_corrected = extinctionCorrectionTrueToApparent(
            cat_mags, ra_list, dec_list,
            date2JD(*self.img_handle.currentTime()),
            self.platepar)

        # Compute residuals (relative - offset cancels in sigma calc)
        mag_residuals = cat_mags_corrected - inst_mags

        # Sigma clipping
        median = np.median(mag_residuals)
        std = np.std(mag_residuals)

        if std < 0.01:  # Avoid division issues
            return 0

        # Find outliers
        outlier_mask = np.abs(mag_residuals - median) > sigma_threshold * std
        outlier_indices = set(valid_indices[i] for i, is_outlier
                              in enumerate(outlier_mask) if is_outlier)

        # Remove outliers from paired_stars
        if len(outlier_indices) > 0:
            new_paired_stars = PairedStars()
            for i, (x, y, fwhm, intens_acc, obj, snr, saturated) in enumerate(
                    self.paired_stars.paired_stars):
                if i not in outlier_indices:
                    new_paired_stars.addPair(x, y, fwhm, intens_acc, obj, snr, saturated)
            self.paired_stars = new_paired_stars

        removed_count = len(outlier_indices)
        if removed_count > 0:
            print(f"Removed {removed_count} photometric outliers (>{sigma_threshold} sigma)")

        return removed_count


    def filterPositionalOutliers(self, sigma_threshold=3.0, abs_floor_px=3.0):
        """
        Remove paired stars whose image position is far from the catalog projection.

        Run *after* a fit: re-projects each paired catalog star with the current platepar and drops
        pairs whose positional residual is a gross outlier - typically a wrong or duplicate match
        that survived NN/RANSAC and otherwise inflates the final RMSD. The threshold is robust
        (median + sigma*MAD) and floored at abs_floor_px so a tight fit is never over-clipped.

        Arguments:
            sigma_threshold: [float] Robust-sigma multiplier for outlier detection.
            abs_floor_px: [float] Minimum residual (px) to consider an outlier, protecting tight fits.

        Returns:
            int: Number of stars removed.
        """
        if len(self.paired_stars) < 15:
            return 0

        img_coords = np.array(self.paired_stars.imageCoords())
        catalog_stars = np.array(self.paired_stars.skyCoords())
        if len(catalog_stars) == 0:
            return 0

        jd = date2JD(*self.img_handle.currentTime())
        cat_x, cat_y, _ = getCatalogStarsImagePositions(catalog_stars, jd, self.platepar)

        errs = np.hypot(img_coords[:, 0] - cat_x, img_coords[:, 1] - cat_y)

        # Robust threshold (MAD-based), floored so a clean fit isn't trimmed
        med = np.median(errs)
        mad = np.median(np.abs(errs - med))
        robust_std = 1.4826*mad
        thresh = max(abs_floor_px, med + sigma_threshold*robust_std)

        outlier_indices = set(np.where(errs > thresh)[0].tolist())

        if len(outlier_indices) > 0:
            new_paired_stars = PairedStars()
            for i, (x, y, fwhm, intens_acc, obj, snr, saturated) in enumerate(
                    self.paired_stars.paired_stars):
                if i not in outlier_indices:
                    new_paired_stars.addPair(x, y, fwhm, intens_acc, obj, snr, saturated)
            self.paired_stars = new_paired_stars

        removed_count = len(outlier_indices)
        if removed_count > 0:
            print("Removed {} positional outliers (>{:.1f} px)".format(removed_count, thresh))

        return removed_count


    def filterBlendedStars(self, fwhm_mult=2.0, mag_margin=0.3):
        """
        Filter paired_stars by removing likely blended stars.

        A star is considered blended if there are other catalog stars (brighter
        than lim_mag + mag_margin) within fwhm_mult * FWHM pixels of the star.

        Arguments:
            fwhm_mult: [float] Multiplier of the star's FWHM for blend detection radius.
            mag_margin: [float] Margin above limiting magnitude for catalog stars to consider.

        Returns:
            int: Number of stars removed.
        """
        # Get FOV-filtered catalog stars for neighbor lookup
        # Using filtered catalog prevents false positives from stars behind the camera
        if hasattr(self, 'catalog_stars_filtered_unmasked') and self.catalog_stars_filtered_unmasked is not None:
            catalog_for_blend = self.catalog_stars_filtered_unmasked
        elif hasattr(self, 'catalog_stars') and self.catalog_stars is not None:
            catalog_for_blend = self.catalog_stars
        else:
            return 0

        # The time of the chunk, as for the other fit filters and the catalog projection in the fit
        jd = date2JD(*self.img_handle.currentTime())

        self.paired_stars, removed_count = filterBlendedStars(
            self.paired_stars,
            catalog_for_blend,
            self.platepar,
            jd,
            self.cat_lim_mag,
            fwhm_mult=fwhm_mult,
            mag_margin=mag_margin,
            verbose=True
        )

        return removed_count


    def balanceCatalogMagnitude(self):
        """
        Balance catalog magnitude limit to have ~2x more catalog stars than detected stars.

        This improves NN matching by ensuring a good ratio between detected and catalog stars.
        Updates self.cat_lim_mag and reloads catalog_stars if needed.

        Returns:
            bool: True if balancing was performed, False otherwise.
        """
        # Get detected stars count
        star_data = self.getDetectedStars()
        n_detected = 0 if star_data is None else len(star_data)

        if n_detected < 10:
            return False

        # Compute JD for projection
        jd = date2JD(*self.img_handle.currentTime())

        # Get current catalog stars in FOV
        _, catalog_stars_extended = self.filterCatalogStarsInsideFOV(self.catalog_stars)

        # Project to image and count stars strictly inside FOV
        catalog_x, catalog_y, _ = getCatalogStarsImagePositions(
            catalog_stars_extended, jd, self.platepar)
        in_fov = (catalog_x >= 0) & (catalog_x < self.platepar.X_res) & \
                 (catalog_y >= 0) & (catalog_y < self.platepar.Y_res)
        n_catalog = np.sum(in_fov)

        # Target: 1.5x to 2.5x detected stars
        target_min = int(n_detected * 1.5)
        target_max = int(n_detected * 2.5)

        if target_min <= n_catalog <= target_max:
            # Already in range
            print("Catalog balance OK: {} catalog stars for {} detected (target {}-{})".format(
                n_catalog, n_detected, target_min, target_max))
            return False

        print()
        print("Balancing catalog stars ({:d}) to match detected stars ({:d})...".format(
            n_catalog, n_detected))
        print("  Target range: {:d} - {:d} catalog stars".format(target_min, target_max))

        # Binary search for optimal magnitude limit
        # Use actual current limit, not config default (user may have adjusted with +/-)
        original_mag_limit = self.cat_lim_mag
        current_mag_limit = original_mag_limit
        mag_low = 3.0

        # Don't search into the full GMN catalog unless the detected stars show a deep station, or the
        #   user already went there by hand
        mag_high = max(StarCatalog.automaticCatalogLimMag(self.config, 12.0,
                                                          detected_lim_mag=self.detectedStarsLimMag()),
                       original_mag_limit)
        best_mag_limit = current_mag_limit
        best_n_catalog = n_catalog

        for iteration in range(10):  # Max 10 iterations
            if n_catalog < target_min:
                # Need more catalog stars - increase mag limit
                mag_low = current_mag_limit
                current_mag_limit = (current_mag_limit + mag_high) / 2.0
            elif n_catalog > target_max:
                # Too many catalog stars - decrease mag limit
                mag_high = current_mag_limit
                current_mag_limit = (mag_low + current_mag_limit) / 2.0
            else:
                # In range, done
                break

            # Reload catalog with new limit
            old_cat_lim_mag = self.cat_lim_mag
            self.cat_lim_mag = current_mag_limit
            temp_catalog = self.readCatalogStars(current_mag_limit)
            _, temp_catalog_fov = self.filterCatalogStarsInsideFOV(temp_catalog)
            self.cat_lim_mag = old_cat_lim_mag  # Restore temporarily

            # Project and filter to strict FOV
            temp_x, temp_y, _ = getCatalogStarsImagePositions(temp_catalog_fov, jd, self.platepar)
            in_fov = (temp_x >= 0) & (temp_x < self.platepar.X_res) & \
                     (temp_y >= 0) & (temp_y < self.platepar.Y_res)
            n_catalog = np.sum(in_fov)

            print("    Iter {:d}: mag_limit={:.2f}, catalog_in_fov={:d}".format(
                iteration + 1, current_mag_limit, n_catalog))

            if target_min <= n_catalog <= target_max:
                best_mag_limit = current_mag_limit
                best_n_catalog = n_catalog
                print("    -> In target range, done")
                break

            # Track best result so far
            if abs(n_catalog - (target_min + target_max)/2) < abs(best_n_catalog - (target_min + target_max)/2):
                best_mag_limit = current_mag_limit
                best_n_catalog = n_catalog

        # Apply best magnitude limit found
        if best_mag_limit != original_mag_limit:
            print("  Adjusted catalog mag limit: {:.1f} -> {:.1f}".format(
                original_mag_limit, best_mag_limit))

            # Permanently update cat_lim_mag and reload catalog
            self.cat_lim_mag = best_mag_limit
            self.config.catalog_mag_limit = best_mag_limit  # Update config so alignPlatepar sees it
            self.catalog_stars = self.loadCatalogStars(best_mag_limit)

            # Update GUI to show the balanced magnitude limit
            self.updateLeftLabels()
            self.tab.settings.updateLimMag()

            return True
        else:
            print("  Could not reach target range (best: {:d} stars at mag_limit={:.1f})".format(
                best_n_catalog, best_mag_limit))
            return False


    def changeDistortionType(self):
        """ Change the distortion type. """

        dist_type = self.platepar.distortion_type_list[self.dist_type_index]
        self.platepar.setDistortionType(dist_type)
        self.resetCoeffStash()
        self.updateDistortion()

        # Indicate that the platepar has been reset
        self.first_platepar_fit = True

        print("Distortion model changed to: {:s}".format(dist_type))


    def resetCoeffStash(self):
        """ Forget the coefficients stashed by the Fit Parameters tab. Called whenever the distortion is
            reset or refitted from scratch, so old coefficients are not put back into the new model by a
            later flag or distortion type change.
        """

        if hasattr(self, 'tab') and hasattr(self.tab, 'param_manager'):
            self.tab.param_manager.resetCoeffStash()


    def frozenByOccamLens(self):
        """ Check if the options which the Occam-Bayes lens does not use are frozen, and tell the user if they
            are. The Fit Parameters tab shows them in grey, this is for their keys.

        Return:
            [bool] True if they must not be changed.
        """

        if self.occam_lens:
            self.status_bar.showMessage("Not used by the Occam-Bayes lens, turn it off in the Fit Parameters "
                "tab to change this option")

        return self.occam_lens


    def resetDistortion(self):
        """ Reset distortion parameters to default values. """

        self.platepar.resetDistortionParameters()
        self.resetCoeffStash()
        self.onFitParametersChanged()
        self.updateFitResiduals()
        self.tab.param_manager.updatePlatepar()

        self.first_platepar_fit = True



    def nextImg(self, n=1):
        """
        Increments the image index by value n. n=1 will go to next image and n=-1
        will go to the previous. In manualreduction, nextImg will not change chunks
        but will change frames, and n can be any integer and the frame will increment
        by that much.

        Arguments:
            n [int]: The number of images to go forward or backward

        """
        
        if self.mode == 'skyfit':

            # Don't allow image change while in star picking mode
            if self.star_pick_mode:
                qmessagebox(title='Star picking mode', \
                            message='You cannot cycle through images while in star picking mode!',
                            message_type="warning")

                return None

            # don't change images if there's no image to change to
            if (self.img.img_handle.input_type == 'dfn') and (self.img.img_handle.total_images == 1):
                return None

            if n > 0:
                for _ in range(n):
                    self.img.nextChunk()

            elif n < 0:
                for _ in range(abs(n)):
                    self.img.prevChunk()

            self.img_zoom.loadImage(self.mode, self.img_type_flag)
            self.img.loadImage(self.mode, self.img_type_flag)

            # On the Mask tab with the flat as the background, keep showing the flat
            if self.isMaskTabCurrent() and self.mask_use_flat_background and (self.flat_image_data is not None):
                self.img.setImage(self.flat_image_data.T)

            # remove markers
            self.calstar_markers.setData(pos=[])
            self.calstar_markers2.setData(pos=[])
            self.cat_star_markers.setData(pos=[])
            self.cat_star_markers2.setData(pos=[])
            self.pick_marker.setData(pos=[])

            # Reset paired stars
            self.pick_list = {}
            self.fragment_picks = {}
            self.tab.annotations.selectFragment(0)

            # Remove the numbers of the fragments from the image, and their picks from the tab
            self.updatePicks()

            self.paired_stars = PairedStars()
            self.unsuitable_stars = PairedStars()
            self.residuals = None

            # Clear residual overlay from previous image
            self.updateFitResiduals()
            self.residual_text.clear()

            # Hint if this image has saved matched pairs available to load
            self.pairsHint()

            # Clear satellite tracks when image changes (they're time-specific)
            self.clearSatelliteTracks()
            
            # Automatically recompute if both auto-compute and satellite display are enabled
            if self.show_sattracks and self.auto_compute_sattracks and SKYFIELD_AVAILABLE:
                # Show computing status text (centered on image)
                self.sat_computing_text.setPos(self.platepar.X_res / 2, self.platepar.Y_res / 2)
                self.sat_computing_text.show()
                
                # Force GUI update to show the text before blocking computation
                QtWidgets.QApplication.processEvents()
                
                # Load satellite tracks (this takes time)
                self.loadSatelliteTracks()
                
                # Hide computing status text
                self.sat_computing_text.hide()

            self.drawPhotometryColoring()

            self.updateStars()

        # Manual reduction mode
        else:


            # For DFN or single images, only allow changing frames to +1 from the highest, and -1 from the 
            #   lowest frame number
            if (self.img.img_handle.input_type == 'dfn') or \
                ((self.img.img_handle.input_type == 'images') and self.img.img_handle.single_image_mode):

                change_allowed = True

                # Frames with a pick of any fragment
                picked_frames = [frame for picks in self.allPicks().values() for frame in picks]

                # If the pick list is empty, don't allow changing the frame
                if not len(picked_frames):
                    change_allowed = False

                else:

                    # Get a range of frames
                    max_frame = max(picked_frames)
                    min_frame = min(picked_frames)
                    next_frame = self.img.getFrame() + n

                    # Only allow changing frames to adjacent ones to the max/min
                    if (next_frame < (min_frame - 1)) or (next_frame > (max_frame + 1)):
                        change_allowed = False


                if not change_allowed:

                    qmessagebox(title='Frame counter error',
                                message="The frame number on DFN images cannot be advanced if a pick was not made!",
                                message_type="info")

                    return None


            self.computeIntensitySum()

                
            # Change shown frame either by one or more
            if n == 1:
                self.img.nextFrame()
            else:
                self.img.setFrame(self.img.getFrame() + n)

            self.img_zoom.loadImage(self.mode, self.img_type_flag)
            self.img.loadImage(self.mode, self.img_type_flag)

            self.updatePicks()
            self.updateStars(only_update_catalog=True)
            self.drawPhotometryColoring()
            self.showFRBox()



        self.updateLeftLabels()
        self.updateImageNavigationDisplay()


    def showFRBox(self):
        """ On manual reduction, call this and a red rectangle will be drawn around the FR cutout """

        if validFRName(self.img.img_handle.name()):

            fr = self.img_handle.loadChunk()

            # Show the red box around the FR cutout if the current frame is within the frame range of the
            #   current line in the FR file
            if fr.t[self.img_handle.current_line][0] <= self.img.getFrame() \
                <= fr.t[self.img_handle.current_line][-1]:

                fr_no = self.img.getFrame() - fr.t[self.img_handle.current_line][0]
                
                x = int(fr.xc[self.img_handle.current_line][fr_no] - \
                        fr.size[self.img_handle.current_line][fr_no]/2)

                y = int(fr.yc[self.img_handle.current_line][fr_no] - \
                        fr.size[self.img_handle.current_line][fr_no]/2)

                h = fr.size[self.img_handle.current_line][fr_no]

                self.fr_box.setRect(x, y, h, h)
                self.fr_box.show()

            else:
                self.fr_box.hide()


    def jumpToImage(self, image_num):
        """ Jump directly to a specific image number (1-indexed), or to a frame in manual reduction.

        Arguments:
            image_num: [int] Target image number (1-indexed, 1 to total_images), or the frame number (from 0) in
                manual reduction.
        """

        # In manual reduction the slider moves through the frames
        if self.mode == 'manualreduction':
            if self.hasData() and (image_num != self.img.getFrame()):
                self.nextImg(n=(image_num - self.img.getFrame()))
            return

        # Only works in skyfit mode with multiple images
        if self.mode != 'skyfit':
            return

        # Check if we have a valid image handle with ff_list
        if not hasattr(self.img_handle, 'ff_list'):
            return

        # Convert 1-indexed UI to 0-indexed internal
        target_index = image_num - 1
        current_index = self.img_handle.current_ff_index

        # Calculate delta and navigate
        delta = target_index - current_index
        if delta != 0:
            # Block signals to prevent recursive calls
            self.image_navigation_slider.blockSignals(True)
            self.nextImg(n=delta)
            self.image_navigation_slider.blockSignals(False)


    def updateImageNavigationDisplay(self):
        """ Update the image navigation slider and label to show current position: the image in SkyFit mode, the
            frame in manual reduction. """

        if not self.hasData():
            return

        # In manual reduction a drag only shows the frame where the slider is released, as reading every frame on
        #   the way is slow on long videos
        self.image_navigation_slider.setTracking(self.mode != 'manualreduction')

        if self.mode == 'manualreduction':

            # On DFN and single images the frame can only change next to the picks, so there is nothing to slide
            show_slider = (self.img_handle.input_type != 'dfn') and (self.img_handle.total_frames > 1) \
                and not getattr(self.img_handle, 'single_image_mode', False)
            self.image_navigation_slider.setVisible(show_slider)
            self.image_navigation_label.setVisible(show_slider)

            last_frame = self.img_handle.total_frames - 1
            self.image_navigation_slider.blockSignals(True)
            self.image_navigation_slider.setRange(0, last_frame)
            self.image_navigation_slider.setValue(self.img.getFrame())
            self.image_navigation_slider.blockSignals(False)
            self.image_navigation_label.setText('Frame: {:d} / {:d}'.format(self.img.getFrame(), last_frame))

            return

        # Only update if we have a multi-image handle with ff_list
        if not hasattr(self.img_handle, 'ff_list'):
            self.image_navigation_slider.hide()
            self.image_navigation_label.hide()
            return

        # Show slider for multi-image inputs
        self.image_navigation_slider.show()
        self.image_navigation_label.show()

        # Update bounds and current value
        total_images = len(self.img_handle.ff_list)
        current_index = self.img_handle.current_ff_index

        self.image_navigation_slider.blockSignals(True)
        self.image_navigation_slider.setRange(1, total_images)
        self.image_navigation_slider.setValue(current_index + 1)  # 1-indexed display
        self.image_navigation_slider.blockSignals(False)

        # Update label text
        self.image_navigation_label.setText(f'Image: {current_index + 1} / {total_images}')


    def saveState(self):
        """
        Saves the state of the object to a file so that when loading, it will appear the same as before.

        Can be loaded by calling:
        python -m RMS.Astrometry.SkyFit2 PATH/skyFit2_latest.state --config .
        """

        # This is pretty thrown together. It's to get around an error where pyqt widgets can't be saved to a
        # pickle. If there's a better way to do this, go ahead.

        # Currently, any important variables should be initialized in the constructor (and cannot be classes
        # that inherit). Anything that can be generated for that information should be done in setupUI.

        to_remove = []

        dic = copy.copy(self.__dict__)
        # print('input path', dic['input_path'])
        for k, v in dic.items():

            if (v.__class__.__bases__[0] is not object) and (not isinstance(v, bool)) and \
                (not isinstance(v, float)):

                # Remove class that inherits from something
                to_remove.append(k)
                # print(k,v)

        for remove in to_remove:
            del dic[remove]

        # Explicitly remove pyqtgraph items that might not have been caught
        pyqtgraph_keys = [
            'sat_track_curves', 'sat_track_labels', 'sat_track_arrows', 'sat_markers',
            # TextItem objects
            'label1', 'star_pick_info',
            # TextItemList objects
            'planet_labels', 'residual_text', 'spectral_type_text_list',
            # Matplotlib objects
            'fig_astrometry', 'plot_highlight_artists',
            # WMPL solutions (only for visualization, not saved)
            'wmpl_solutions', 'wmpl_station_colors', 'show_wmpl_solutions', 'show_wmpl_legend', 'wmpl_legend'
        ]
        for key in pyqtgraph_keys:
            if key in dic:
                del dic[key]

        # Remove other PlotCurveItem objects which cannot be pickled
        # Generic scrubber for pyqtgraph/qt items
        # Cover every Qt binding pyqtgraph might have selected, not just PyQt5
        unpicklable_modules = ('pyqtgraph', 'PyQt5', 'PyQt6', 'PySide2', 'PySide6',
                               'RMS.Routines.CustomPyqtgraphClasses', 'matplotlib')
        keys_to_remove = []
        for k, v in dic.items():

            # Check for direct objects
            if hasattr(v, '__class__') and hasattr(v.__class__, '__module__'):
                 if v.__class__.__module__.startswith(unpicklable_modules):
                      keys_to_remove.append(k)
                      continue

            # Check for lists of objects
            if isinstance(v, list) and v:
                 # Check first item in list (heuristic)
                 first = v[0]
                 if hasattr(first, '__class__') and hasattr(first.__class__, '__module__'):
                      if first.__class__.__module__.startswith(unpicklable_modules):
                          keys_to_remove.append(k)
                          continue
                          
            # Check for dicts of objects
            if isinstance(v, dict) and v:
                 # Check first value in dict (heuristic)
                 first = next(iter(v.values()))
                 if hasattr(first, '__class__') and hasattr(first.__class__, '__module__'):
                      if first.__class__.__module__.startswith(unpicklable_modules):
                          keys_to_remove.append(k)
                          continue

        for k in keys_to_remove:
            if k in dic:
                del dic[k]


        # Keep the beginning time given by the user. The filter above removes it (a datetime inherits from a date), and
        #   an input without a time in its name could not be opened again without it
        dic['beginning_time'] = getattr(self, 'beginning_time', None)

        # Save the FF file name if the input type is FF
        if self.img_handle.input_type == 'ff':
            dic['ff_file'] = self.img_handle.name()

            # The images which only exist in memory (the best frame placeholder) are not on disk, so they are
            #   saved with the state
            memory_ffs = getattr(self.img_handle, 'memory_ffs', None)
            if memory_ffs:
                dic['memory_ffs'] = dict(memory_ffs)

        savePickle(dic, self.dir_path, 'skyFitMR_latest.state')
        print("Saved state to file")


    def _pairsFilePath(self):
        """ Path to the folder-level matched-pairs file (one file per data folder). """
        return os.path.join(self.dir_path, 'skyfit_matched_pairs.json')


    def _currentImageKey(self):
        """ Stable identifier for the current image/chunk. Matched pairs are per-image (the
            detected x,y belong to the displayed image), so saved pairs are keyed by this. """
        try:
            return str(self.img_handle.name())
        except Exception:
            return "unknown"


    def savePairs(self):
        """ Save the current image's matched star pairs into the folder-level pairs file,
            keyed by image. Pairs saved for other images in the folder are preserved.

            Version 2 of the file: the solar system bodies are saved in the catalog frame (see
            solarSystemBodiesRaDec) with their name and a catalog_frame marker. Version 1 saved the apparent
            directions without the marker, which loadPairs converts. The keys of the pairs are unchanged, so
            older readers still load the file.
        """

        if len(self.paired_stars) == 0:
            qmessagebox(message="No matched pairs on the current image to save.",
                        title="Save pairs", message_type="warning")
            return

        # Serialize current pairs (skip geo points - they reference external arrays and
        # cannot be reconstructed standalone)
        pairs = []
        n_skipped = 0
        for x, y, fwhm, intens_acc, obj, snr, saturated in self.paired_stars.paired_stars:
            if getattr(obj, 'pick_type', 'star') == 'geopoint':
                n_skipped += 1
                continue
            ra, dec, mag = obj.coords()
            pair = {'x': float(x), 'y': float(y), 'fwhm': float(fwhm),
                    'intens_acc': float(intens_acc), 'snr': float(snr),
                    'saturated': bool(saturated),
                    'ra': float(ra), 'dec': float(dec), 'mag': float(mag),
                    'type': getattr(obj, 'pick_type', 'star')}

            # The measurement of the pair (and its settings or aperture radius), for the noise of its intensity
            if getattr(obj, 'measured_by', None) is not None:
                pair['measured_by'] = str(obj.measured_by)
            if getattr(obj, 'star_fit_settings', None) is not None:
                pair['star_fit_settings'] = [float(value) for value in obj.star_fit_settings]
            if getattr(obj, 'aperture_radius', None) is not None:
                pair['aperture_radius'] = float(obj.aperture_radius)
            if getattr(obj, 'aperture_gamma', None) is not None:
                pair['aperture_gamma'] = float(obj.aperture_gamma)

            # A solar system body keeps its name and the frame of its direction: the marker is only set
            #   when the direction is in the catalog frame, so loadPairs converts any that is not
            if pair['type'] == 'planet':
                pair['name'] = obj.name
                pair['catalog_frame'] = bool(getattr(obj, 'catalog_frame', False))

            pairs.append(pair)

        path = self._pairsFilePath()

        # Merge into the existing folder-level file so other images' pairs are kept
        data = {'format': 'skyfit_matched_pairs', 'version': 2, 'images': {}}
        if os.path.isfile(path):
            try:
                with open(path) as f:
                    existing = json.load(f)
                if isinstance(existing, dict) and existing.get('format') == 'skyfit_matched_pairs':
                    data = existing
                    data.setdefault('images', {})
            except Exception:
                pass  # corrupt/unreadable - start fresh

        # The file now has pairs of version 2. The pairs of other images saved in version 1 keep their
        #   apparent bodies without the marker, which loadPairs converts when they are loaded
        data['version'] = 2

        key = self._currentImageKey()
        try:
            jd = date2JD(*self.img_handle.currentTime())
        except Exception:
            jd = None
        data['images'][key] = {'jd': jd, 'pairs': pairs}

        with open(path, 'w') as f:
            json.dump(data, f, indent=1)

        msg = "Saved {} matched pairs for '{}'".format(len(pairs), key)
        if n_skipped:
            msg += " ({} geo points skipped)".format(n_skipped)
        print(msg)
        self.status_bar.showMessage(msg)


    def loadPairs(self):
        """ Load matched pairs for the CURRENT image from the folder-level pairs file.
            Pairs are per-image, so only the current image's saved entry is restored.

            A solar system body saved without the catalog_frame marker (a version 1 file, or a pair written
            into a newer file by an older SkyFit2) holds the apparent direction, which a plate that models the
            aberration would aberrate a second time (up to 20.5 arcsec). The aberration is taken out of it at
            the time of its image (see savePairs).

            The stars are looked up in the loaded catalog again (see _lookupCatalogStar), and a warning is shown
            when the pairs were saved at another time of the image than the current one.
        """

        path = self._pairsFilePath()
        if not os.path.isfile(path):
            qmessagebox(message="No saved pairs file in this folder.",
                        title="Load pairs", message_type="warning")
            return

        try:
            with open(path) as f:
                data = json.load(f)
        except Exception as e:
            qmessagebox(message="Could not read pairs file:\n{}".format(e),
                        title="Load pairs", message_type="warning")
            return

        images = data.get('images', {}) if isinstance(data, dict) else {}
        key = self._currentImageKey()
        if key not in images:
            avail = ", ".join(sorted(images.keys())[:8])
            qmessagebox(message="No saved pairs for the current image ('{}').\n\n"
                                "Images with saved pairs: {}".format(key, avail or "none"),
                        title="Load pairs", message_type="warning")
            return

        # The time of the current image
        try:
            current_jd = date2JD(*self.img_handle.currentTime())
        except Exception:
            current_jd = None

        # The time of the image the pairs were saved for, else the time of the current image (the same image)
        jd = images[key].get('jd')
        if jd is None:
            jd = current_jd

        # Warn if the pairs were saved at another time of the image (e.g. other frame times or another fps). The
        #   catalog stars are placed at the time of the current image, so the saved picks are then off by the
        #   rotation of the sky in the time difference
        elif current_jd is not None:

            time_diff = abs(current_jd - jd)*86400

            if time_diff > PAIRS_TIME_TOLERANCE:

                # Sky rotation in the time difference (arcmin, the largest on the celestial equator)
                sky_rotation = 60*360*time_diff/SIDEREAL_DAY_S

                warning = ("The matched pairs were saved for an image time {:.1f} s away from the time of the "
                    "current image.\n\nThe catalog stars are placed at the current image time, so the saved picks "
                    "can be off by up to {:.1f} arcmin of sky rotation. The pairs are loaded anyway: check that "
                    "they line up with the stars before fitting.".format(time_diff, sky_rotation))

                print("WARNING: " + warning.replace("\n\n", " "))
                qmessagebox(message=warning, title="Load pairs", message_type="warning")

        new_pairs = PairedStars()
        n_converted = 0
        n_not_found = 0
        for p in images[key].get('pairs', []):

            # A solar system body is restored in the catalog frame, its apparent direction converted at the
            #   time of the image if it was saved without the marker
            if p.get('type') == 'planet':

                ra, dec = p['ra'], p['dec']
                catalog_frame = bool(p.get('catalog_frame', False))
                if (not catalog_frame) and (jd is not None):
                    ra, dec = removeAberration(np.radians(ra), np.radians(dec), jd)
                    ra, dec = np.degrees(ra), np.degrees(dec)
                    catalog_frame = True
                    n_converted += 1

                elif not catalog_frame:
                    print("WARNING: No time to convert the saved pair of {} to the catalog frame, it keeps "
                        "its apparent direction".format(p.get('name', 'a solar system body')))

                # The marker tells whether the direction is in the catalog frame now
                star = PlanetPoint(p.get('name', 'Planet'), ra, dec, p['mag'])
                star.catalog_frame = catalog_frame

            # Catalog stars are looked up in the loaded catalog again, so they get its current magnitude (e.g.
            #   after a band ratio change). A star not in the loaded catalog (e.g. a fainter limiting magnitude)
            #   keeps the saved values
            else:
                star = self._lookupCatalogStar(p['ra'], p['dec'])
                if star is None:
                    star = CatalogStar(p['ra'], p['dec'], p['mag'])
                    n_not_found += 1

            # The measurement of the pair, its star fit settings and the aperture radius and gamma of a manual
            #   pick, if saved (None: the measurement is inferred from the current detections, the current
            #   settings, radius and gamma are used)
            star.measured_by = p.get('measured_by')
            settings = p.get('star_fit_settings')
            star.star_fit_settings = None if settings is None else \
                (int(settings[0]), float(settings[1]), float(settings[2]), float(settings[3]))
            star.aperture_radius = p.get('aperture_radius')
            star.aperture_gamma = p.get('aperture_gamma')

            new_pairs.addPair(p['x'], p['y'], p['fwhm'], p['intens_acc'], star,
                              snr=p.get('snr', 0), saturated=p.get('saturated', False))

        self.paired_stars = new_pairs
        self.updatePairedStars()

        msg = "Loaded {} matched pairs for '{}'".format(len(new_pairs), key)
        if n_converted:
            msg += " ({} solar system bodies converted to the catalog frame)".format(n_converted)
        if n_not_found:
            msg += " ({} stars not in the loaded catalog, kept as saved)".format(n_not_found)
        print(msg)
        self.status_bar.showMessage(msg)


    def _lookupCatalogStar(self, ra, dec, max_sep=PAIRS_CATALOG_MATCH_RADIUS):
        """ Find the star of the loaded catalog nearest to the given coordinates.

        Arguments:
            ra: [float] Right ascension (deg).
            dec: [float] Declination (deg).

        Keyword arguments:
            max_sep: [float] Largest accepted separation (deg).

        Return:
            star: [CatalogStar] The catalog star with its values from the loaded catalog, None if no star of the
                loaded catalog is within max_sep.
        """

        # No catalog loaded
        catalog = getattr(self, 'catalog_stars', None)
        if (catalog is None) or (len(catalog) == 0):
            return None

        # Nearest star of the loaded catalog
        sep = angularSeparationDeg(ra, dec, catalog[:, 0], catalog[:, 1])
        idx = int(np.argmin(sep))

        # Not close enough to be the same star
        if sep[idx] > max_sep:
            return None

        # The star with its RA, Dec and magnitude in the loaded catalog
        return CatalogStar(float(catalog[idx, 0]), float(catalog[idx, 1]), float(catalog[idx, 2]))


    def pairsHint(self):
        """ If the folder pairs file has saved pairs for the current image, show a status-bar
            hint. Called on image navigation; silent if there is nothing saved. """
        try:
            path = self._pairsFilePath()
            if not os.path.isfile(path):
                return
            with open(path) as f:
                data = json.load(f)
            images = data.get('images', {}) if isinstance(data, dict) else {}
            entry = images.get(self._currentImageKey())
            if entry and len(entry.get('pairs', [])) > 0:
                self.status_bar.showMessage(
                    "{} saved matched pairs available for this image "
                    "(File → Load matched pairs)".format(len(entry['pairs'])))
        except Exception:
            pass


    def _restoreStateImage(self, variables):
        """ Make the image a state was saved on the current image of the image handle made for the state.

            The images which only exist in memory (the best frame placeholder) are saved with the state and are
            added to the image handle first, as they are not on disk.

        Arguments:
            variables: [dict] The loaded state.

        Return:
            [bool] True if the current image was changed.
        """

        # The images saved with the state belong to the image handle, not to the plate tool
        self.__dict__.pop('memory_ffs', None)

        # Only the FF input remembers its image
        handle = getattr(self, 'img_handle', None)
        if (handle is None) or (getattr(handle, 'input_type', None) != 'ff'):
            return False

        # Add the images which only exist in memory back to the image handle
        if hasattr(handle, 'addMemoryFF'):
            for ff_name, ff in (variables.get('memory_ffs') or {}).items():
                handle.addMemoryFF(ff_name, ff)

        # Go to the image of the state, if it is available and not already the current one
        ff_file = variables.get('ff_file')
        if (ff_file is None) or (ff_file not in handle.ff_list) or (ff_file == handle.name()):
            return False

        handle.setCurrentFF(ff_file)

        return True


    def findLoadState(self):
        """ Opens file dialog to find .state file to load then calls loadState """

        file_ = QtWidgets.QFileDialog.getOpenFileName(self, "Load .state file", self.dir_path,
                                                      "State file (*.state);;All files (*)")[0]

        if file_:
            self.loadState(os.path.dirname(file_), os.path.basename(file_))


    def loadState(self, dir_path, state_name, beginning_time=None, mask=None, frame_times=None):
        """ Loads state with path to file dir_path and file name state_name. Works mid-program and at the start of
        the program (if done properly).

        Loaded state will not be identical to the previous, since saveState doesn't save all information.
        Variables initialized the constructor will be loaded (including self.platepar, self.pick_list and 
        others).

        Arguments:
            dir_path: [str] Path to directory (ex. C:/path).
            state_name: [str] File name (ex. file.state).

        Keyword arguments:
            beginning_time: [datetime] Datetime of the video beginning, used instead of the one in the state.
                Optional, only can be given for video input formats.
            mask: [MaskStructure] The mask, if the state has none. None by default.
            frame_times: [str] Path to a file with the times of the frames, used instead of the one in the state.
                None by default.

        """

        # Leave the mask editing modes of this session before their flags are replaced by the loaded ones
        if hasattr(self, 'central'):
            if getattr(self, 'mask_brush_mode', False):
                self._exitBrushMode()
            if getattr(self, 'mask_draw_mode', False):
                self.mask_draw_mode = False
                self.tab.mask.setDrawMode(False)
            self.spectral_type_text_list.setInteractionEnabled(True)

        # The input of this session and its beginning time, before they are replaced by the loaded ones
        session_input_path = getattr(self, 'input_path', None)
        session_beginning_time = getattr(self, 'beginning_time', None)

        variables = loadPickle(dir_path, state_name)
        for k, v in variables.items():
            setattr(self, k, v)

        # States saved by older versions do not have the limit of the config file separately
        if not hasattr(self.config, 'catalog_mag_limit_configured'):
            self.config.catalog_mag_limit_configured = self.config.catalog_mag_limit

        # The config saved in the state has no value for the options added since it was saved, use their defaults
        for k, v in vars(cr.Config()).items():
            if not hasattr(self.config, k):
                setattr(self.config, k, v)

        # Defaults of the attributes set in __init__ which state files saved by older versions (e.g. master) do not
        #   have, but which are read later (setupUI, the File Manager, the star detection). A state loaded at
        #   startup has no other source for them, as __init__ is not run. The star detection overrides start at
        #   the config values, as on a normal start
        config = self.config
        state_defaults = {
            'platepar_modified': False,
            '_show_calibration_dialog_on_start': False,
            '_show_file_manager_on_start': False,
            '_file_manager_custom_locations': [],
            '_original_catalog_file': getattr(config, 'star_catalog_file', None),
            '_original_band_ratios': getattr(config, 'star_catalog_band_ratios', None),
            '_original_config_gamma': None,
            'camera_fps': getattr(config, 'fps', None),
            'closest_planet_indx': None,
            'last_mask_dir': None,
            'mask_source_path': None,
            'flat_source_path': None,
            'dark_source_path': None,
            'flat_image_data': None,
            'mask_use_flat_background': False,
            'startup_mask': mask,
            'star_detection_override_enabled': False,
            'star_detection_override_data': {},
            'star_detection_marked': {},
            'star_detection_removed': {},
            'star_detection_marked_data': {},
            'override_intensity_threshold': getattr(config, 'intensity_threshold', 18),
            'override_neighborhood_size': getattr(config, 'neighborhood_size', 10),
            'override_max_stars': getattr(config, 'max_stars', 200),
            'override_gamma': getattr(config, 'gamma', 1.0),
            'override_segment_radius': getattr(config, 'segment_radius', 4),
            'override_max_feature_ratio': getattr(config, 'max_feature_ratio', 0.8),
            'override_roundness_threshold': getattr(config, 'roundness_threshold', 0.5),
        }
        for k, v in state_defaults.items():
            if not hasattr(self, k):
                setattr(self, k, v)

        # The stars marked and removed in this session do not belong to a state which was saved without them
        for name in ('star_detection_marked', 'star_detection_removed', 'star_detection_marked_data'):
            if name not in variables:
                setattr(self, name, {})

        # The names, types and magnitudes of the catalog stars are arrays along the catalog. The ones of this session
        #   do not match the catalog of a state which was saved without them (older versions), so drop them
        for name in ('spectral_type', 'preferred_names', 'common_names', 'bayer_names', 'simbad_otypes', 'g', 'bp',
                     'rp', 'B', 'V', 'R', 'Ic'):
            if 'catalog_stars_' + name not in variables:
                setattr(self, 'catalog_stars_' + name, None)

        # The same for the labels made from them, which start empty below
        for k in ('_star_label_cache', '_star_label_html_spectral', '_star_label_html_name',
                  '_filtered_original_indices'):
            if hasattr(self, k) and (k not in variables):
                delattr(self, k)

        # Init matplotlib figure references (stripped from saved state, not picklable)
        if not hasattr(self, 'fig_astrometry'):
            self.fig_astrometry = None
        if not hasattr(self, 'fig_photometry'):
            self.fig_photometry = None

        # Init catalog_stars_spectral_type if it doesn't exist (loading old state files)
        if not hasattr(self, 'catalog_stars_spectral_type'):
            self.catalog_stars_spectral_type = None
        
        # Init catalog_stars_preferred_names if it doesn't exist
        if not hasattr(self, 'catalog_stars_preferred_names'):
            self.catalog_stars_preferred_names = None

        # Init show_constellations if it doesn't exist
        if not hasattr(self, 'show_constellations'):
            self.show_constellations = False

        # Init catalog_stars_common_names if it doesn't exist
        if not hasattr(self, 'catalog_stars_common_names'):
            self.catalog_stars_common_names = None

        # Init star label cache and precomputed HTML arrays if they don't exist
        if not hasattr(self, '_star_label_cache'):
            self._star_label_cache = {}
        if not hasattr(self, '_star_label_html_spectral'):
            self._star_label_html_spectral = []
        if not hasattr(self, '_star_label_html_name'):
            self._star_label_html_name = []
        if not hasattr(self, '_filtered_original_indices'):
            self._filtered_original_indices = []

        # Updating old state files with new platepar variables
        if self.platepar is not None:
            if not hasattr(self.platepar, "equal_aspect"):
                self.platepar.equal_aspect = True

            if not hasattr(self.platepar, "force_distortion_centre"):
                self.platepar.force_distortion_centre = False

            if not hasattr(self.platepar, "asymmetry_corr"):
                self.platepar.asymmetry_corr = False

            if not hasattr(self.platepar, "decentering_corr"):
                self.platepar.decentering_corr = False

            if not hasattr(self.platepar, "extinction_scale"):
                self.platepar.extinction_scale = 1.0

            if not hasattr(self.platepar, "vignetting_fixed"):
                self.platepar.vignetting_fixed = False

            if not hasattr(self.platepar, "measurement_apparent_to_true_refraction"):
                self.platepar.measurement_apparent_to_true_refraction = False

            if not hasattr(self.platepar, "aberration"):
                self.platepar.aberration = False


            # Update platepar distortion indices
            self.platepar.setDistortionType(self.platepar.distortion_type, reset_params=False)
            self.dist_type_index = self.platepar.distortion_type_list.index(self.platepar.distortion_type)

            # Update the array length if an old platepar version was loaded which was shorter
            self.platepar.padDictParams()

            # A state saved by an older version may hold the rotation w.r.t. the horizon from before an edit of the
            #   plate, so it is taken from the plate
            self.syncRotationWrtHorizon()



        # Update the platepar path
        if hasattr(self, "platepar_file"):
            if self.platepar_file is not None:

                # Extract the platepar name
                platepar_dir, platepar_name = os.path.split(self.platepar_file)

                # If the platepar dir is the same as the old dir path, replace it with the new dir path
                if os.path.realpath(self.dir_path) == os.path.realpath(platepar_dir):

                    # Update the path to the platepar
                    self.platepar_file = os.path.join(dir_path, platepar_name)


        # Set the dir path in case it changed
        self.dir_path = dir_path

        # Update the path to the RMS root directory
        self.config.rms_root_dir = getRmsRootDir()
        
        # Swap the fixed variable name
        if hasattr(self, "star_aperature_radius"):
            self.star_aperture_radius = self.star_aperature_radius


        # Update img_handle parameters (a session started with no input has none to update)
        if getattr(self, "img_handle", None) is not None:

            # Update the dir path
            self.img_handle.dir_path = dir_path

            # Add the missing flipud parameter
            if not hasattr(self.img_handle, "flipud"):
                self.img_handle.flipud = False

            # If the input type is FF and the path to the actual FF file got saved, update it
            if self.img_handle.input_type == 'ff':
                if "ff_file" in variables:
                    
                    # If the file is available in the input path, update the FF file path
                    ff_file = variables["ff_file"]

                    if os.path.isfile(os.path.join(dir_path, ff_file)):
                        self.img_handle.setCurrentFF(ff_file)

            # Make sure an option is not missing
            if self.img_handle.input_type == 'images':

                # Add the fripon mode flag if it's missing
                if not hasattr(self.img_handle, "fripon_mode"):
                    self.img_handle.fripon_mode = False
                    self.img_handle.fripon_header = None

            # Make sure an option is not missing
            if self.img_handle.input_type == 'images':
                if not hasattr(self.img_handle, "cabernet_status"):
                    self.img_handle.cabernet_status = False

            # Make sure an option is not missing from the UWO png mode
            if self.img_handle.input_type == 'images':
                if self.img_handle.uwo_png_mode:

                    if not hasattr(self.img_handle, "uwo_magick_type"):

                        # Disable uwo mode just to read the first frame without issues
                        self.img_handle.uwo_png_mode = False
                        
                        # Load the first image
                        img = self.img_handle.loadFrame(fr_no=0)

                        # Re-enable uwo mode
                        self.img_handle.uwo_png_mode = True

                        # Get the magick type
                        self.img_handle.uwo_magick_type = self.img_handle.getUWOMagickType(img)


        # Update possibly missing input_path variable
        if not hasattr(self, "input_path"):
            self.input_path = dir_path

        # Update the input path if it exists
        else:
            if self.input_path:

                # Normalize separator so it's system independent
                self.input_path = self.input_path.replace('\\', os.sep).replace('/', os.sep)

                # Check if the last part of the input path is a file or a directory (check for the dot)
                tmp_name = os.path.basename(self.input_path)
                if "." in tmp_name:
                    self.input_path = os.path.join(dir_path, tmp_name)
                else:
                    self.input_path = dir_path

                print(self.input_path)

        # Update the possibly missing params
        if not hasattr(self, "dark"):
            self.dark = None

        # Update the possibly missing params
        if not hasattr(self, "fit_only_pointing"):
            self.fit_only_pointing = False

        # A state which was saved before there was the Occam-Bayes lens did not use it, whatever this session
        #   does
        self.occam_lens = variables.get("occam_lens", False)

        # Update the possibly missing params
        if not hasattr(self, "fixed_scale"):
            self.fixed_scale = False

        # Update the possibly missing params
        if not hasattr(self, "station_moved_auto_refit"):
            self.station_moved_auto_refit = False

        # Update the possibly missing params
        if not hasattr(self, "geo_points_obj"):
            self.geo_points_obj = None

        # Geo points saved before the plate coordinates were introduced only carry the true direction. Seed
        #   the plate coordinates with it; the next update() recomputes them properly.
        if self.geo_points_obj is not None:
            if not hasattr(self.geo_points_obj, "ra_plate_data"):
                self.geo_points_obj.ra_plate_data = self.geo_points_obj.ra_data
                self.geo_points_obj.dec_plate_data = self.geo_points_obj.dec_data

        # The solar system bodies are computed again: a state saved before their directions were given in the
        #   catalog frame holds the apparent ones (its paired bodies are converted below)
        self._planet_cache_time = None
        self._planet_cache_radec = []

        # Update the possibly missing params
        if not hasattr(self, "geo_marker_scale"):
            self.geo_marker_scale = 1.0


        # The beginning time: the given one, or the one in the state
        if beginning_time is not None:
            self.beginning_time = beginning_time

        # A state saved before the beginning time was kept in it: the time of this session only holds for the
        #   state if both have the same input
        elif 'beginning_time' not in variables:
            same_input = bool(session_input_path) and bool(self.input_path) \
                and (os.path.realpath(session_input_path) == os.path.realpath(self.input_path))
            self.beginning_time = session_beginning_time if same_input else None


        # Add the mask
        if not hasattr(self, "mask"):
            self.mask = mask


        # The file with the times of the frames: the given one, or the one in the state (states saved before it
        #   was introduced have none)
        if frame_times is not None:
            self.frame_times_path = os.path.abspath(frame_times)

        elif not hasattr(self, "frame_times_path"):
            self.frame_times_path = None


        if not hasattr(self, "pick_list"):
            self.pick_list = {}

        # The fragments of this session do not belong to a state which was saved without them (older versions)
        if 'fragment_picks' not in variables:
            self.fragment_picks = {}

        # The older versions only kept the picks of the main fragment for reverting them
        self.previous_picks = [entry if isinstance(entry, tuple) else (entry, {})
                               for entry in variables.get('previous_picks', [])]

        # If SNR and saturation flags are missing in the pick list, add them
        for _, pick in self.pick_list.items():
            if 'background_intensity' not in pick:
                pick['background_intensity'] = 0.0
            if 'snr' not in pick:
                pick['snr'] = 1.0
            if 'saturated' not in pick:
                pick['saturated'] = False

        # Update possibly missing flag for measuring ground points
        if not hasattr(self, "meas_ground_points"):
            self.meas_ground_points = False

        if not hasattr(self, "autopan_mode"):
            self.autopan_mode = False

        if not hasattr(self, "unsuitable_stars"):
            self.unsuitable_stars = PairedStars()

        if not hasattr(self, "max_pixels_between_matched_stars"):
            self.max_pixels_between_matched_stars = np.inf

        # Update possibly missing flag for measuring ground points
        if not hasattr(self, "single_click_photometry"):
            self.single_click_photometry = False

        # Update possibly missing flag for not subtracting the background
        if not hasattr(self, "no_background_subtraction"):
            self.no_background_subtraction = False

        # Update possibly missing flag for peripheral background estiamtion
        if not hasattr(self, "peripheral_background_subtraction"):
            self.peripheral_background_subtraction = False

        # Update the possibly missing flag for flipping the image upside down
        if not hasattr(self, "flipud"):
            self.flipud = False

        # Update the possibly missing flag for subtracting the bias from the flat
        if not hasattr(self, "flatbiassub"):
            self.flatbiassub = False

        # Update the possibly missing exposure ratio variable
        if not hasattr(self, "exposure_ratio"):
            self.exposure_ratio = 1.0


        # Add the possibily missing variables for ASTRA
        if not hasattr(self, "astra_dialog"):
            self.astra_dialog = None

        if not hasattr(self, "astra_config_params"):
            self.astra_config_params = None

        if not hasattr(self, "saturation_threshold"):
            self.saturation_threshold = int(round(0.98*(2**self.config.bit_depth - 1)))

        if not hasattr(self, "snr_centroid"):
            self.snr_centroid = 1.0

        if not hasattr(self, "saturated_centroid"):
            self.saturated_centroid = False

        # Add the missing satellite overlay variables
        if not hasattr(self, "show_sattracks"):
            self.show_sattracks = False
        
        if not hasattr(self, "auto_compute_sattracks"):
            self.auto_compute_sattracks = False
        if not hasattr(self, "tle_file"):
            self.tle_file = None
        if not hasattr(self, "satellite_tracks"):
            self.satellite_tracks = []
        if not hasattr(self, "sat_track_curves"):
            self.sat_track_curves = []
        if not hasattr(self, "sat_track_labels"):
            self.sat_track_labels = []
        if not hasattr(self, "sat_track_arrows"):
            self.sat_track_arrows = []
        if not hasattr(self, "sat_markers"):
            self.sat_markers = []

        # States saved before the settings of the re-detections were kept: the current override values are used
        if not hasattr(self, "star_detection_override_settings"):
            self.star_detection_override_settings = {}

        # States saved before the version of the S/N of the re-detections was kept: they have the CCD equation
        if not hasattr(self, "star_detection_override_snr_version"):
            self.star_detection_override_snr_version = {}
        if not hasattr(self, "_redetection_noise_cache"):
            self._redetection_noise_cache = {}

        # If the paired stars are a list (old version), reset it to a new version where it's an object
        if isinstance(self.paired_stars, list):

            paired_stars_new = PairedStars()

            for entry in self.paired_stars:
                
                img_coords, sky_coords = entry
                x, y, fwhm, intens_acc, snr = img_coords
                sky_obj = CatalogStar(*sky_coords)

                paired_stars_new.addPair(x, y, fwhm, intens_acc, sky_obj, snr=snr)

            self.paired_stars = paired_stars_new

        # Add missing paired_stars parameters
        else:
            for paired_star in self.paired_stars.paired_stars:

                # Add SNR if it's missing
                if len(paired_star) == 4:
                    paired_star.append(1.0)

                # Add the saturation flag is it's missing
                if len(paired_star) == 5:
                    paired_star.append(False)

                # If the FWHM is missing, add it to the 3rd index
                if len(paired_star) == 6:
                    paired_star.insert(2, 0.0)

        # The paired solar system bodies of a state saved before their directions were given in the catalog
        #   frame hold the apparent ones: convert them at the time the bodies were computed for in that state
        #   (read from the loaded variables, the cache itself was cleared above)
        migrateStatePlanetPairs(self.paired_stars, variables.get('_planet_cache_time'), self.platepar)


        if self.platepar is not None:

            # Compute if the measurement should be post-corrected for refraction, because it was not
            #   taken into account during the astrometry calibration procedure
            self.updateMeasurementRefractionCorrection()


        # Add the missing mask drawing/brush state variables (old states predate them)
        if not hasattr(self, "mask_polygons"):
            self.mask_polygons = []
        if not hasattr(self, "mask_brush_radius"):
            self.mask_brush_radius = 20
        if not hasattr(self, "mask_paint_layer"):
            self.mask_paint_layer = None
        if not hasattr(self, "mask_brush_stroke_history"):
            self.mask_brush_stroke_history = []
        if not hasattr(self, "mask_brush_redo_history"):
            self.mask_brush_redo_history = []
        if not hasattr(self, "mask_brush_max_undo"):
            self.mask_brush_max_undo = 50

        # The mask editing modes and the mouse and key flags describe what was going on when the state was
        #   saved (a brush stroke, a vertex drag, a polygon being drawn, keys held down). The buttons and the
        #   cursor they belong to are not saved, so always start idle
        self.mask_draw_mode = False
        self.mask_current_polygon = []
        self.mask_dragging_vertex = None
        self.mask_brush_mode = False
        self.mask_brush_painting = False
        self.mask_brush_erasing = False
        self.mask_brush_last_pos = None
        self.keys_pressed = []

        # Leave the star marking mode, its checkbox is unticked below
        self.star_marking_mode = False

        # If setupUI hasn't already been called, call it
        if not hasattr(self, 'central'):

            self.setupUI(loaded_file=True)

            # Go to the image the state was saved on, and show it
            if self._restoreStateImage(variables):
                self.img.changeHandle(self.img_handle)
                self.img_zoom.changeHandle(self.img_handle)
                self.updateCalstars()
                self.updateStars()
                self.updateLeftLabels()
                self.updateImageNavigationDisplay()

        else:
            
            # Get and set the new img_handle
            self.detectInputType(load=True, beginning_time=self.beginning_time)

            # Go to the image the state was saved on
            self._restoreStateImage(variables)

            # Recreate the saturation mask with the image size of the state
            self.resetSaturationMask()

            self.img.changeHandle(self.img_handle)
            self.img_zoom.changeHandle(self.img_handle)

            if not self.tab.hist.auto_levels:
                self.tab.hist.setLevels(0, 2**(8*self.img.data.itemsize) - 1)

            # Sync both image items to the histogram levels (setImage assigns each item independent
            #   min/max levels, and an unchanged histogram won't re-emit them)
            self.img.setLevels(self.tab.hist.getLevels())
            self.img_zoom.setLevels(self.tab.hist.getLevels())

            # Update the view limits to the image size of the state
            self.updateViewLimits()

            self.img_frame.autoRange(padding=0)

            self.updateCalstars()
            self.updateStars()
            self.updateDistortion()
            self.updateFitResiduals()

            self.tab.param_manager.updatePlatepar()
            self.tab.debruijn.updateTable()
            self.tab.settings.updateGeoMarkerScale()
            self.changeMode(self.mode)

            # The mask editing modes were left above, sync the brush cursor, the panning lock and the mask
            #   overlay with them
            self.brush_cursor.hide()
            self.updatePanningEnabled()
            self.updateMaskDisplay()

            # Start with the main fragment, not with the one which was selected in the previous event
            self.tab.annotations.selectFragment(0)

            # The star marking mode was left as well
            self.tab.star_detection.mark_stars_checkbox.setChecked(False)

            self.updatePicks()
            self.updateLeftLabels()
            self.updateImageNavigationDisplay()


        # Update the FPS if forced
        if hasattr(self, 'fps'):
            self.setFPS()


    def _isTextInputFocused(self):
        """ True if an editable text input (e.g. the Help search box, a coordinate field) currently
            has keyboard focus, so global shortcuts should not steal the keystrokes. Read-only views
            such as the Help browser are not treated as text inputs. """

        w = QtWidgets.QApplication.focusWidget()

        if isinstance(w, QtWidgets.QAbstractSpinBox):
            return True

        if isinstance(w, (QtWidgets.QLineEdit, QtWidgets.QTextEdit, QtWidgets.QPlainTextEdit)):
            try:
                return not w.isReadOnly()
            except Exception:
                return True

        return False


    def eventFilter(self, obj, event):
        """Event filter to catch mouse release and global keyboard shortcuts."""

        # Handle mouse release on view_widget viewport (ViewBox doesn't receive it during panning)
        if event.type() == QtCore.QEvent.Type.MouseButtonRelease:
            # Only handle if obj is the view_widget viewport
            if obj == self.view_widget.viewport():
                # Convert widget coords to scene coords
                scene_pos = self.view_widget.mapToScene(mouseEventPos(event))
                self.handleMouseRelease(event.button(), scene_pos.x(), scene_pos.y())
            return False  # Don't consume the event

        # Handle global keyboard shortcuts
        if event.type() == QtCore.QEvent.Type.KeyPress:
            modifiers = event.modifiers()
            key = event.key()

            # While typing in a text input (e.g. the Help search box), let the widget keep the
            # keystrokes. Escape still falls through so it can return focus to the image.
            if key != QtCore.Qt.Key.Key_Escape and self._isTextInputFocused():
                return False

            # Check if this is a shortcut we want to handle globally
            should_intercept = False

            # Intercept Ctrl+key combinations (but not when in a text input that needs Ctrl+C/V/X/A)
            if modifiers & QtCore.Qt.KeyboardModifier.ControlModifier:
                # Don't intercept standard text editing shortcuts in text widgets
                if isinstance(obj, (QtWidgets.QLineEdit, QtWidgets.QTextEdit, QtWidgets.QPlainTextEdit)):
                    if key in (QtCore.Qt.Key.Key_C, QtCore.Qt.Key.Key_V, QtCore.Qt.Key.Key_X, QtCore.Qt.Key.Key_A):
                        return False  # Let text widget handle copy/paste/cut/select-all
                should_intercept = True

            # Intercept arrow keys (for image navigation and scale adjustment)
            elif key in (QtCore.Qt.Key.Key_Left, QtCore.Qt.Key.Key_Right, QtCore.Qt.Key.Key_Up, QtCore.Qt.Key.Key_Down):
                # Don't intercept if focus is on a widget which the arrows operate (they change the value or the
                #   selection): spin boxes, sliders, combo boxes and lists (e.g. the popup of a combo box), or on a
                #   child of one
                arrow_widgets = (QtWidgets.QAbstractSpinBox, QtWidgets.QAbstractSlider, QtWidgets.QComboBox,
                    QtWidgets.QAbstractItemView)
                parent = obj.parent() if isinstance(obj, QtCore.QObject) else None
                if not (isinstance(obj, arrow_widgets) or isinstance(parent, arrow_widgets)):
                    should_intercept = True

            # Intercept Escape key to return focus to image
            elif key == QtCore.Qt.Key.Key_Escape:

                # Setting the focus on the image doesn't take the keyboard from a text input
                if self._isTextInputFocused():
                    QtWidgets.QApplication.focusWidget().clearFocus()

                self.img_frame.setFocus()
                if self.star_pick_mode:
                    # Let the event propagate to keyPressEvent for star pick handling
                    return False
                return True  # Consume the event

            # Intercept single-letter shortcuts that should work globally
            # (but not when typing in text inputs or spinboxes)
            elif key in (QtCore.Qt.Key.Key_M, QtCore.Qt.Key.Key_R, QtCore.Qt.Key.Key_F, QtCore.Qt.Key.Key_H,
                         QtCore.Qt.Key.Key_I, QtCore.Qt.Key.Key_P, QtCore.Qt.Key.Key_C, QtCore.Qt.Key.Key_D,
                         QtCore.Qt.Key.Key_B, QtCore.Qt.Key.Key_V):
                # Don't intercept if focus is on a text/spin widget
                # Check the widget and its parent (spinbox line edits have spinbox as parent)
                widget = obj
                parent = obj.parent() if obj else None
                is_input = isinstance(widget, (QtWidgets.QLineEdit, QtWidgets.QTextEdit,
                                              QtWidgets.QPlainTextEdit, QtWidgets.QSpinBox,
                                              QtWidgets.QDoubleSpinBox, QtWidgets.QAbstractSpinBox))
                is_input = is_input or isinstance(parent, (QtWidgets.QSpinBox,
                                                           QtWidgets.QDoubleSpinBox,
                                                           QtWidgets.QAbstractSpinBox))
                if not is_input:
                    should_intercept = True

            if should_intercept:
                # Forward to keyPressEvent
                self.keyPressEvent(event)
                return True  # Consume the event

        return False  # Don't consume other events

    def handleMouseRelease(self, button, scene_x, scene_y):
        """Handle mouse release for star picking (called from eventFilter)."""
        self.mask_dragging_vertex = None

        if self.mask_brush_painting:
            self.mask_brush_painting = False
            self.mask_brush_erasing = False
            self.mask_brush_last_pos = None
            self._updateMaskStatus()
            self.press_scene_x = None
            self.press_scene_y = None
            self.press_button = None
            self.press_modifiers = None
            self.clicked = 0
            return

        # On a click (not a drag) in the star marking mode, mark a star or remove a detection
        if (self.press_scene_x is not None) and self.star_marking_mode and (self.mode == 'skyfit'):
            if np.hypot(scene_x - self.press_scene_x, scene_y - self.press_scene_y) < 5.0:
                scene_pos = QtCore.QPointF(self.press_scene_x, self.press_scene_y)
                view_pos = self.img_frame.mapSceneToView(scene_pos)
                self.mouse_x = view_pos.x()
                self.mouse_y = view_pos.y()

                if self.press_button == QtCore.Qt.MouseButton.LeftButton:
                    self.markStar()
                elif self.press_button == QtCore.Qt.MouseButton.RightButton:
                    self.unmarkStar()

        # Check if this was a click (not a drag) for star picking
        elif self.press_scene_x is not None and self.star_pick_mode:
            # Check if mouse moved more than threshold in screen pixels
            drag_distance = np.hypot(scene_x - self.press_scene_x, scene_y - self.press_scene_y)
            click_threshold = 5.0  # screen pixels

            if drag_distance < click_threshold:
                # Update mouse_x/y to the actual click position before picking
                # (press_scene_x/y come from pyqtgraph's scenePos which is reliable)
                scene_pos = QtCore.QPointF(self.press_scene_x, self.press_scene_y)
                view_pos = self.img_frame.mapSceneToView(scene_pos)
                self.mouse_x = view_pos.x()
                self.mouse_y = view_pos.y()
                self.handleStarPick(self.press_button, self.press_modifiers)

        # Clear press tracking and clicked state
        self.press_scene_x = None
        self.press_scene_y = None
        self.press_button = None
        self.press_modifiers = None
        self.clicked = 0

    def onMouseReleased(self, event):
        self.mask_dragging_vertex = None

        if self.mask_brush_painting:
            self.mask_brush_painting = False
            self.mask_brush_erasing = False
            self.mask_brush_last_pos = None
            self.press_scene_x = None
            self.press_scene_y = None
            self.press_button = None
            self.press_modifiers = None
            self.clicked = 0
            self._updateMaskStatus()
            return

    def handleStarPick(self, button, modifiers):
        """Handle star picking on click (not drag). Called from onMouseReleased."""

        # Add star pair in SkyFit
        if self.mode == 'skyfit':

            # Add star
            if button == QtCore.Qt.MouseButton.LeftButton:

                if self.cursor.mode == 0:

                    # If CTRL is pressed, place the pick manually - NOTE: the intensity might be off then!!!
                    if modifiers & QtCore.Qt.KeyboardModifier.ControlModifier:
                        self.x_centroid = self.mouse_x - 0.5
                        self.y_centroid = self.mouse_y - 0.5

                        # Compute the star intensity
                        (
                            _, _, self.star_fwhm, self.star_intensity, self.star_snr, self.star_saturated
                        ) = self.centroid(
                            prev_x_cent=self.x_centroid, prev_y_cent=self.y_centroid
                            )
                    else:

                        # Check if a star centroid is available from CALSTARS, and use it first because
                        #   the PSF fit should result in a better centroid estimate

                        # Check if the closest CALSTARS star is within the radius

                        calstars_centroid = False
                        if self.img_handle is not None:

                            star_data = self.getDetectedStars()

                            if star_data is not None:

                                if len(star_data):

                                    # Get star coordinates
                                    stars_x = star_data[:, 1]
                                    stars_y = star_data[:, 0]

                                    # Compute the distance from the mouse press
                                    mouse_x = self.mouse_x - 0.5
                                    mouse_y = self.mouse_y - 0.5
                                    dist_arr = np.hypot(stars_x - mouse_x, stars_y - mouse_y)

                                    # Find the closest distance
                                    closest_dist_indx = np.argmin(dist_arr)

                                    # If the CALSTARS entry is within the aperture radius, take that star
                                    if dist_arr[closest_dist_indx] <= self.star_aperture_radius:

                                        self.x_centroid = stars_x[closest_dist_indx]
                                        self.y_centroid = stars_y[closest_dist_indx]

                                        # Compute the star intensity
                                        _, _, self.star_fwhm, \
                                            self.star_intensity, self.star_snr, self.star_saturated = \
                                            self.centroid( \
                                            prev_x_cent=self.x_centroid, prev_y_cent=self.y_centroid)

                                        calstars_centroid = True


                        # If a CALSTARS star was not found, run a normal centroid
                        if not calstars_centroid:

                            # Perform centroiding with 2 iterations
                            x_cent_tmp, y_cent_tmp, _, _, _, _ = self.centroid()

                            # Check that the centroiding was successful
                            if (x_cent_tmp is not None) and self.isCentroidInAperture(x_cent_tmp, y_cent_tmp,
                                                                                      self.mouse_x - 0.5,
                                                                                      self.mouse_y - 0.5):

                                # Centroid the star around the pressed coordinates
                                (
                                    self.x_centroid, self.y_centroid, self.star_fwhm,
                                    self.star_intensity, self.star_snr, self.star_saturated
                                ) = self.centroid(prev_x_cent=x_cent_tmp, prev_y_cent=y_cent_tmp)

                                if not self.isCentroidInAperture(self.x_centroid, self.y_centroid, x_cent_tmp,
                                                                 y_cent_tmp):
                                    return None

                            else:
                                return None

                    # Add the centroid to the plot
                    self.centroid_star_markers.addPoints(x=[self.x_centroid + 0.5], \
                        y=[self.y_centroid + 0.5])
                    self.centroid_star_markers2.addPoints(x=[self.x_centroid + 0.5], \
                        y=[self.y_centroid + 0.5])


                    # Find coordinates of the star or geo points closest to the clicked point
                    x_data, y_data = self.findClickedStarOrGeoPoint(self.x_centroid, self.y_centroid)


                    # Add a star marker to the main and zoom windows
                    self.sel_cat_star_markers.addPoints(x=np.array(x_data) + 0.5, \
                        y=np.array(y_data) + 0.5)
                    self.sel_cat_star_markers2.addPoints(x=np.array(x_data) + 0.5, \
                        y=np.array(y_data) + 0.5)

                    # Switch to the mode where the catalog star is selected
                    self.cursor.setMode(1)


                elif self.cursor.mode == 1:

                    # REMOVE marker for previously selected
                    self.sel_cat_star_markers.setData(pos=self.paired_stars.imageCoords(draw=True))
                    self.sel_cat_star_markers2.setData(pos=self.paired_stars.imageCoords(draw=True))


                    # Find coordinates of the star or geo points closest to the clicked point
                    x_data, y_data = self.findClickedStarOrGeoPoint(self.mouse_x, self.mouse_y)

                    # Add the new point
                    self.sel_cat_star_markers.addPoints(x=np.array(x_data) + 0.5, \
                        y=np.array(y_data) + 0.5)
                    self.sel_cat_star_markers2.addPoints(x=np.array(x_data) + 0.5, \
                        y=np.array(y_data) + 0.5)


            # Remove star pair on right click
            elif button == QtCore.Qt.MouseButton.RightButton:
                if self.cursor.mode == 0:

                    # Remove the closest picked star from the list
                    self.paired_stars.removeClosestPair(self.mouse_x, self.mouse_y)

                    self.astrometry_plot_highlight_marker.hide()
                    self.astrometry_plot_highlight_marker2.hide()
                    self.astrometry_plot_highlight_marker_outer.hide()
                    self.astrometry_plot_highlight_marker2_outer.hide()

                    self.updatePairedStars()
                    self.updateFitResiduals()
                    self.photometry()

        # Add centroid in manual reduction
        else:
            if button == QtCore.Qt.MouseButton.LeftButton:

                if self.cursor.mode == 0:
                    mode = 1

                    # The position is either taken as clicked, or measured with a centroid
                    measured = False

                    if modifiers & QtCore.Qt.KeyboardModifier.ControlModifier or \
                            ((modifiers & QtCore.Qt.KeyboardModifier.AltModifier
                              or QtCore.Qt.Key.Key_0 in self.keys_pressed) and
                             self.img.img_handle.input_type == 'dfn'):

                        self.x_centroid, self.y_centroid = self.mouse_x - 0.5, self.mouse_y - 0.5

                    else:
                        (
                            self.x_centroid, self.y_centroid, self.star_fwhm,
                            source_intens, self.snr_centroid, self.saturated_centroid
                        ) = self.centroid()
                        measured = True

                        # Skip detections with non-positive intensity (matches ExtractStars behavior)
                        if source_intens <= 0:
                            print("Skipping detection: non-positive intensity ({:.1f})".format(source_intens))
                            return

                        # Skip sources which don't have a clear centroid
                        if not self.isCentroidInAperture(self.x_centroid, self.y_centroid, self.mouse_x - 0.5,
                                                         self.mouse_y - 0.5):
                            return

                    if (modifiers & QtCore.Qt.KeyboardModifier.AltModifier
                            or QtCore.Qt.Key.Key_0 in self.keys_pressed) and \
                            self.img.img_handle.input_type == 'dfn':
                        mode = 0

                    # Pick the selected fragment. The gaps of the DFN shutter belong to the main fragment
                    fragment_id = self.selectedFragment() if (mode == 1) else 0

                    self.addCentroid(self.img.getFrame(), self.x_centroid, self.y_centroid, mode=mode,
                                     snr=self.snr_centroid, saturated=self.saturated_centroid,
                                     fragment_id=fragment_id, measured=measured)

                    self.updatePicks()
                    self.updateLeftLabels()

                    # Add photometry coloring if single-click photometry is turned on (the pixels go to the selected
                    #   fragment, so not with a gap marked while an additional fragment is selected)
                    if self.single_click_photometry and (fragment_id == self.selectedFragment()):

                        self.changePhotometry(self.img.getFrame(), self.photometryColoring(),
                                          add_photometry=True)
                        self.drawPhotometryColoring()


                elif self.cursor.mode == 2:
                    self.changePhotometry(self.img.getFrame(), self.photometryColoring(),
                                          add_photometry=True)
                    self.drawPhotometryColoring()

            elif button == QtCore.Qt.MouseButton.RightButton:
                if self.cursor.mode == 0:
                    self.removeCentroid(self.img.getFrame(), fragment_id=self.selectedFragment())
                    self.updatePicks()
                    self.updateLeftLabels()
                elif self.cursor.mode == 2:
                    self.changePhotometry(self.img.getFrame(), self.photometryColoring(),
                                          add_photometry=False)
                    self.drawPhotometryColoring()


    def onMouseMoved(self, event):

        pos = event

        if self.img_frame.sceneBoundingRect().contains(pos):

            self.img_frame.setFocus()
            mp = self.img_frame.mapSceneToView(pos)

            self.cursor.setCenter(mp)
            self.cursor2.setCenter(mp)
            self.mouse_x, self.mouse_y = mp.x(), mp.y()

            # Handle mask vertex dragging
            if self.mask_dragging_vertex is not None:
                self.moveMaskVertex(self.mask_dragging_vertex, mp.x() - 0.5, mp.y() - 0.5)

            if self.mask_brush_mode:
                self.brush_cursor.setCenter(mp)

            if self.mask_brush_painting:
                self.brushPaintAt(mp.x() - 0.5, mp.y() - 0.5)

            self.zoom()

            # Move zoom window to correct location
            range_ = self.img_frame.getState()['viewRange'][0]
            if mp.x() > (range_[1] - range_[0])/2 + range_[0]:
                self.v_zoom_left = True
                if self.label1.isVisible():
                    self.v_zoom.move(QtCore.QPoint(int(self.label1.boundingRect().width()), 0))
                else:
                    self.v_zoom.move(QtCore.QPoint(0, 0))
            else:
                self.v_zoom_left = False
                self.v_zoom.move(QtCore.QPoint(int(self.img_frame.size().width() - self.show_zoom_window_size), 0))

            self.updateBottomLabel()

            if self.clicked and self.cursor.mode == 2:
                self.changePhotometry(self.img.getFrame(), self.photometryColoring(),
                                      add_photometry=self.clicked == 1)
                self.drawPhotometryColoring()

        # self.printFrameRate()


    def findClickedStarOrGeoPoint(self, x, y):
        """ Find the coordinate of the star, geo point, or planet closest to the clicked point.  """

        # Select the closest catalog star to the centroid as the first guess
        self.closest_type, closest_indx = self.findClosestCatalogStarIndex(x, y)

        if self.closest_type == 'catalog':

            # Fetch the coordinates of the catalog star
            self.closest_cat_star_indx = closest_indx
            x_data = [self.catalog_x_filtered[self.closest_cat_star_indx]]
            y_data = [self.catalog_y_filtered[self.closest_cat_star_indx]]

        elif self.closest_type == 'planet':

            # Fetch the coordinates of the planet
            self.closest_planet_indx = closest_indx
            name, px, py, ra, dec, mag = self.planet_data[self.closest_planet_indx]
            x_data = [px]
            y_data = [py]

        else:

            # Find the index among all geo points visible in the FOV of the one closest to the clicked
            #   position
            self.closest_geo_point_indx = closest_indx

            # Fetch the coordinates of the geo point
            x_data = [self.geo_x[self.closest_geo_point_indx]]
            y_data = [self.geo_y[self.closest_geo_point_indx]]

        return x_data, y_data


    def onMousePressed(self, event):

        # A click right after the key which selects the next fragment picks that one, without showing the wheel
        if self.mode == 'manualreduction':
            self.fragment_wheel.timer.stop()

        # Decide whether this drag should pan the view or paint. This is called from
        #   ViewBox.mousePressEvent before it checks the flag, so it applies to this press already.
        self.updatePanningEnabled()

        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            self.clicked = 1
        elif event.button() == QtCore.Qt.MouseButton.MiddleButton:
            self.clicked = 2
        elif event.button() == QtCore.Qt.MouseButton.RightButton:
            self.clicked = 3

        modifiers = QtWidgets.QApplication.keyboardModifiers()

        # Store press position for click vs drag detection (used for star picking)
        # Use scene coordinates (screen position) not view coordinates, because panning changes view coords
        pos = event.scenePos()
        self.press_scene_x = pos.x()
        self.press_scene_y = pos.y()
        self.press_button = event.button()
        self.press_modifiers = modifiers

        # The mask is only edited on the Mask tab; elsewhere a click near a mask vertex is meant for
        #   another action (e.g. a right click to unpair a star near the horizon)
        if not self.isMaskTabCurrent():
            return

        # Handle brush painting
        if self.mask_brush_mode:
            pos = event.scenePos()
            mp = self.img_frame.mapSceneToView(pos)
            click_x, click_y = mp.x() - 0.5, mp.y() - 0.5

            if event.button() in (QtCore.Qt.MouseButton.LeftButton, QtCore.Qt.MouseButton.RightButton):
                self.mask_brush_erasing = (event.button() == QtCore.Qt.MouseButton.RightButton)
                self.mask_brush_painting = True
                self.mask_brush_last_pos = None
                self.brushStrokeBegin()
                self.brushPaintAt(click_x, click_y)
                self.tab.mask.setUnsaved(True)
                return

        # Handle mask polygon drawing/editing
        if self.mask_draw_mode or len(self.mask_polygons) > 0 or len(self.mask_current_polygon) > 0:
            pos = event.scenePos()
            mp = self.img_frame.mapSceneToView(pos)
            click_x, click_y = mp.x() - 0.5, mp.y() - 0.5

            vertex_hit = self.findNearestMaskVertex(click_x, click_y, threshold=15)

            if event.button() == QtCore.Qt.MouseButton.LeftButton:
                if vertex_hit is not None:
                    self.mask_dragging_vertex = vertex_hit
                    return
                elif modifiers & QtCore.Qt.KeyboardModifier.ControlModifier:
                    edge_hit = self.findNearestMaskEdge(click_x, click_y, threshold=15)
                    if edge_hit is not None:
                        self.insertMaskVertex(edge_hit, click_x, click_y)
                        return
                elif self.mask_draw_mode:
                    self.addMaskPoint(click_x, click_y)
                    return
            elif event.button() == QtCore.Qt.MouseButton.RightButton:
                if vertex_hit is not None:
                    self.deleteMaskVertex(vertex_hit)
                    return

        # Star picking is handled in onMouseReleased to distinguish clicks from drags (panning)

    def _plateparFingerprint(self):
        """ Values of the platepar which the keyboard shortcuts edit, to tell whether a shortcut changed it.

            The pointing is taken as the reference azimuth and altitude, which the edits change. RA/Dec are left
            out, as keys which are not edits (e.g. the jump to the next star) derive them again from az/alt at the
            image time. The reference time is left out too, as it follows the image.

        Return:
            [tuple] (scalars, polys), or None if there is no platepar.
        """

        # Nothing to note without a platepar
        pp = getattr(self, 'platepar', None)
        if pp is None:
            return None

        # Pointing, scale, rotation, extinction and the flags of the distortion model
        scalars = tuple(getattr(pp, name, None) for name in (
            'az_centre', 'alt_centre', 'pos_angle_ref', 'rotation_from_horiz', 'F_scale', 'extinction_scale',
            'refraction', 'distortion_type', 'equal_aspect', 'asymmetry_corr', 'force_distortion_centre',
            'decentering_corr', 'vignetting_coeff', 'vignetting_fixed'))

        # Distortion coefficients (copies, the shortcuts edit the arrays in place)
        polys = tuple(np.array(getattr(pp, name), dtype=np.float64) for name in (
            'x_poly_fwd', 'x_poly_rev', 'y_poly_fwd', 'y_poly_rev'))

        return scalars, polys


    @staticmethod
    def _plateparFingerprintsDiffer(before, after, tol=1e-9):
        """ Compare two values of _plateparFingerprint, ignoring float rounding and the 0/360 deg wrap of angles
            (e.g. by (x + 360) % 360).

        Arguments:
            before: [tuple] Fingerprint before.
            after: [tuple] Fingerprint after.

        Keyword arguments:
            tol: [float] Tolerance of the float values (deg for the angles). 1e-9 by default.

        Return:
            [bool] True if the platepar was changed.
        """

        # Without a platepar on one side, only a platepar which appeared or disappeared is a change
        if (before is None) or (after is None):
            return before is not after

        scalars_before, polys_before = before
        scalars_after, polys_after = after

        # Floats are equal within the tolerance, also across the 0/360 wrap; the rest must be identical
        for a, b in zip(scalars_before, scalars_after):

            if isinstance(a, float) and isinstance(b, float):

                diff = abs(a - b)
                if min(diff, abs(diff - 360.0)) > tol:
                    return True

            elif a != b:
                return True

        # The distortion coefficients must not change at all (the shortcuts change them by 0.01 or more)
        for a, b in zip(polys_before, polys_after):
            if (a.shape != b.shape) or (not np.allclose(a, b, rtol=0.0, atol=1e-15)):
                return True

        return False


    def keyPressEvent(self, event):
        """ Handle the keyboard shortcuts, and mark the platepar as modified if a shortcut changed it.

        Arguments:
            event: [QKeyEvent] Key press event.
        """

        # Note the platepar before the shortcut, so every shortcut which edits it (WASD, Q/E, the scale, the
        #   digit keys, the distortion type, the fits) marks it as unsaved. The spin boxes of the Fit Parameters
        #   tab only mark the values edited in them, not the ones the shortcuts put in
        platepar = getattr(self, 'platepar', None)
        before = self._plateparFingerprint()
        rotation_before = getattr(platepar, 'rotation_from_horiz', None)

        # Run the shortcut
        self._handleKeyPress(event)

        # Another platepar object means that a platepar was loaded, which is not an edit
        if (platepar is not None) and (self.platepar is platepar):
            if self._plateparFingerprintsDiffer(before, self._plateparFingerprint()):
                self.platepar_modified = True
                self.updateFileManagerButton()

                # A shortcut which edited the plate without setting its rotation w.r.t. the horizon (the scale,
                #   the digit keys, the distortion type and flags) left the stored rotation from before the edit.
                #   The shortcuts which set it (WASD, Q/E, V) keep theirs
                if self.platepar.rotation_from_horiz == rotation_before:
                    self.syncRotationWrtHorizon()


    def _handleKeyPress(self, event):
        """ Run the keyboard shortcut of a key press (see keyPressEvent).

        Arguments:
            event: [QKeyEvent] Key press event.
        """

        # Don't run shortcuts while typing in a text input (e.g. the Help search box). Escape is
        # still allowed through (it returns focus to the image).
        if event.key() != QtCore.Qt.Key.Key_Escape and self._isTextInputFocused():
            return

        # Read modifiers (e.g. CTRL, SHIFT)
        modifiers = QtWidgets.QApplication.keyboardModifiers()
        qmodifiers = QtWidgets.QApplication.queryKeyboardModifiers()

        # Strip the GroupSwitchModifier (constantly pressed on some systems for some reason, not used in SkyFit).
        # Invert the enum member itself instead of an int() of it - on Qt6 bindings the modifier flags are
        # enum.Flag members, which do not convert to int.
        group_switch = QtCore.Qt.KeyboardModifier.GroupSwitchModifier
        modifiers &= ~group_switch
        qmodifiers &= ~group_switch

        # Track the held keys without duplicates: key auto-repeat delivers many presses for one release, and the
        #   release removes one entry, so a held key would otherwise stay tracked after it is released
        if event.key() not in self.keys_pressed:
            self.keys_pressed.append(event.key())

        # Handle mask drawing - Space or Enter to close polygon
        if self.mask_draw_mode and len(self.mask_current_polygon) >= 3:
            if event.key() in (QtCore.Qt.Key.Key_Space, QtCore.Qt.Key.Key_Return, QtCore.Qt.Key.Key_Enter):
                if modifiers == QtCore.Qt.KeyboardModifier.NoModifier:
                    self.closeMaskPolygon()
                    return

        # Handle brush undo - Ctrl+Z when on mask tab. On the Mask tab Ctrl+Z always means undo, so it is consumed
        #   even with nothing to undo, instead of going on to the plate fit of the SkyFit mode
        if event.key() == QtCore.Qt.Key.Key_Z and (modifiers == QtCore.Qt.KeyboardModifier.ControlModifier):
            if self.isMaskTabCurrent():
                if self.mask_brush_stroke_history:
                    self.undoBrushStroke()
                return

        # Handle brush redo - Ctrl+Shift+Z when on mask tab. Like the undo, it is always consumed on the Mask tab,
        #   so it never goes on to the distortion reset and plate fit of the SkyFit mode
        if event.key() == QtCore.Qt.Key.Key_Z and (modifiers == (QtCore.Qt.KeyboardModifier.ControlModifier
                                                                 | QtCore.Qt.KeyboardModifier.ShiftModifier)):
            if self.isMaskTabCurrent():
                if self.mask_brush_redo_history:
                    self.redoBrushStroke()
                return

        # When no data is loaded, block all key actions
        if not self.hasData():
            return

        # Toggle auto levels
        if event.key() == QtCore.Qt.Key.Key_A and (modifiers == QtCore.Qt.KeyboardModifier.ControlModifier):

            self.tab.hist.toggleAutoLevels()
            # This updates image automatically

        # Load the dark
        elif event.key() == QtCore.Qt.Key.Key_D and (modifiers == QtCore.Qt.KeyboardModifier.ControlModifier):
            
            dark_file, self.dark = self.loadDark(force_dialog=True)
            if dark_file:
                self.dark_source_path = dark_file

            # Set focus back on the SkyFit window
            self.activateWindow()

            # Apply the dark to the flat if the flatbiassub flag is set
            if self.flatbiassub and (self.flat_struct is not None):

                self.flat_struct.applyDark(self.dark)

                self.img.flat_struct = self.flat_struct
                self.img_zoom.flat_struct = self.flat_struct

            self.img.dark = self.dark
            self.img_zoom.dark = self.dark

            self.img_zoom.reloadImage()
            self.img.reloadImage()

        # Jump to the next star
        elif event.key() == QtCore.Qt.Key.Key_Space and (modifiers == QtCore.Qt.KeyboardModifier.ShiftModifier):

            self.jumpNextStar(miss_this_one=True)
            self.updateBottomLabel()


        # Fit spectral band ratios (hidden feature)
        elif event.key() == QtCore.Qt.Key.Key_B \
                and modifiers == (QtCore.Qt.KeyboardModifier.ControlModifier
                                  | QtCore.Qt.KeyboardModifier.ShiftModifier):
            self.fitBandRatio()

        # Toggle satellite tracks
        elif event.key() == QtCore.Qt.Key.Key_T and (modifiers == QtCore.Qt.KeyboardModifier.ControlModifier):
             self.toggleSatelliteTracks()



        # Load the flat
        elif event.key() == QtCore.Qt.Key.Key_F and (modifiers == QtCore.Qt.KeyboardModifier.ControlModifier):

            flat_file, self.flat_struct = self.loadFlat(force_dialog=True)
            if flat_file:
                self.flat_source_path = flat_file

            # Set focus back on the SkyFit window
            self.activateWindow()

            # self.img.dark = self.dark
            self.img_zoom.flat_struct = self.flat_struct
            self.img.flat_struct = self.flat_struct
            self.img_zoom.reloadImage()
            self.img.reloadImage()

        # Toggle the star picking mode
        elif event.key() == QtCore.Qt.Key.Key_R and (modifiers == QtCore.Qt.KeyboardModifier.ControlModifier):

            self.star_pick_mode = not self.star_pick_mode
            self.updateBottomLabel()

            if self.star_pick_mode:
                #self.img_frame.setMouseEnabled(False, False)
                self.cursor.show()
                self.cursor2.show()

                # Respect the F1 overlay toggle: only show the picking hints if overlays are on
                if self.label1.isVisible():
                    self.star_pick_info.show()

                # Enable the Next button for star panning
                self.tab.param_manager.next_star_button.setEnabled(True)

            else:
                self.img_frame.setMouseEnabled(True, True)
                self.cursor2.hide()
                self.cursor.hide()

                self.star_pick_info.hide()

                # Disable the Next button for star panning
                self.tab.param_manager.next_star_button.setEnabled(False)


        # Toggle grid
        elif (event.key() == QtCore.Qt.Key.Key_G) and (modifiers == QtCore.Qt.KeyboardModifier.ControlModifier):
            self.grid_visible = (self.grid_visible + 1)%3
            self.onGridChanged()
            self.tab.settings.updateShowGrid()


        # Previous image/frame
        elif event.key() == QtCore.Qt.Key.Key_Left:

            n = -1

            # Skip 10 images back if CTRL is pressed
            if modifiers == QtCore.Qt.KeyboardModifier.ControlModifier:
                n = -10

            self.nextImg(n=n)


        # Next image/frame
        elif event.key() == QtCore.Qt.Key.Key_Right:

            n = 1

            # Skip 10 images forward if CTRL is pressed
            if modifiers == QtCore.Qt.KeyboardModifier.ControlModifier:
                n = 10

            self.nextImg(n=n)


        # Switch between maxpixel and avepixel
        elif event.key() == QtCore.Qt.Key.Key_M:
            self.toggleImageType()
            self.tab.settings.updateMaxAvePixel()


        # Change catalog limiting magnitude
        elif event.key() == QtCore.Qt.Key.Key_R:
            self.cat_lim_mag += 0.1
            self.catalog_stars = self.loadCatalogStars(self.cat_lim_mag)

            self.updateLeftLabels()
            self.updateStars()
            self.tab.settings.updateLimMag()

        elif event.key() == QtCore.Qt.Key.Key_F:
            self.cat_lim_mag -= 0.1
            self.catalog_stars = self.loadCatalogStars(self.cat_lim_mag)

            self.updateLeftLabels()
            self.updateStars()
            self.tab.settings.updateLimMag()


        # Increase image gamma
        elif event.key() == QtCore.Qt.Key.Key_U and not modifiers == QtCore.Qt.KeyboardModifier.ControlModifier:

            # Increase image gamma by a factor of 1.1x
            self.img.updateGamma(1/0.9)
            if self.img_zoom:
                self.img_zoom.updateGamma(1/0.9)
            self.updateLeftLabels()
            self.tab.settings.updateImageGamma()

        elif event.key() == QtCore.Qt.Key.Key_J and not modifiers == QtCore.Qt.KeyboardModifier.ControlModifier:

            # Decrease image gamma by a factor of 0.9x
            self.img.updateGamma(0.9)
            if self.img_zoom:
                self.img_zoom.updateGamma(0.9)

            self.updateLeftLabels()
            self.tab.settings.updateImageGamma()

        # Toggle refraction
        elif event.key() == QtCore.Qt.Key.Key_T:
            if self.platepar is not None:
                self.platepar.refraction = not self.platepar.refraction

                self.onRefractionChanged()
                self.tab.param_manager.updatePlatepar()

        # Toggle showing the catalog stars
        elif event.key() == QtCore.Qt.Key.Key_H and not (modifiers == QtCore.Qt.KeyboardModifier.ShiftModifier):
            self.toggleShowCatStars()
            self.tab.settings.updateShowCatStars()

        # Toggle showing astrometry.net matched stars (Shift+H)
        elif event.key() == QtCore.Qt.Key.Key_H and (modifiers == QtCore.Qt.KeyboardModifier.ShiftModifier):
            self.toggleShowAstrometryNetStars()
            if self.astrometry_solution_info is not None:
                matched_count = len(self.astrometry_solution_info.get('matched_pairs', []))
                quad_count = len(self.astrometry_solution_info.get('quad_stars', []))
                status = "shown" if self.astrometry_stars_visible else "hidden"
                print("Astrometry.net stars {:s}: {:d} matched (cyan), {:d} quad (magenta)".format(
                    status, matched_count, quad_count))
            else:
                print("No astrometry.net solution available. Run 'CTRL+X' or 'CTRL+SHIFT+X' first.")

        # Toggle inverting colors
        elif (event.key() == QtCore.Qt.Key.Key_I) and not (modifiers == QtCore.Qt.KeyboardModifier.ControlModifier):
            self.toggleInvertColours()
            self.tab.settings.updateInvertColours()


        # Handle keys in the SkyFit mode
        elif self.mode == 'skyfit':

            # CTRL + digit. All of them are handled here, as they must not reach the plain digit keys below,
            #   which edit the distortion coefficients
            if (modifiers == QtCore.Qt.KeyboardModifier.ControlModifier) \
                and any(event.key() == getattr(QtCore.Qt.Key, "Key_{:d}".format(i)) for i in range(10)):

                # Change the distortion type with CTRL + 1..6 (poly3+radial, poly3+radial3, radial3/5/7/9-odd, as
                #   in the keyboard reference of the Help), looked up by name in the list of the platepar. The
                #   other digits are not bound
                dist_types = [name for key, name in CTRL_DIGIT_DISTORTION_TYPES if event.key() == key]
                if dist_types and (not self.frozenByOccamLens()):
                    self.dist_type_index = self.platepar.distortion_type_list.index(dist_types[0])
                    self.changeDistortionType()
                    self.tab.param_manager.updatePlatepar()
                    self.updateLeftLabels()
                    self.updateDistortion()
                    self.updateStars()

            # Make new platepar, its model of the distortion shown in the fit parameters
            elif (event.key() == QtCore.Qt.Key.Key_N) and (modifiers == QtCore.Qt.KeyboardModifier.ControlModifier):
                self.makeNewPlatepar()
                self.tab.param_manager.updatePlatepar()
                self.updateLeftLabels()
                self.updateDistortion()
                self.updateStars()

            # Show distortion
            elif (event.key() == QtCore.Qt.Key.Key_I) and (modifiers == QtCore.Qt.KeyboardModifier.ControlModifier):
                self.toggleDistortion()
                self.tab.settings.updateShowDistortion()


            # Do a fit on the selected stars while in the star picking mode
            elif (event.key() == QtCore.Qt.Key.Key_Z) and ((modifiers == QtCore.Qt.KeyboardModifier.ControlModifier) \
                or (modifiers == (QtCore.Qt.KeyboardModifier.ControlModifier
                                  | QtCore.Qt.KeyboardModifier.ShiftModifier))):

                # If shift was pressed, reset distortion parameters to zero. The Occam-Bayes lens does not
                #   start from them, and it leaves the platepar as it was if the stars do not give a lens
                if (not self.occam_lens) and (modifiers == (QtCore.Qt.KeyboardModifier.ControlModifier
                                                            | QtCore.Qt.KeyboardModifier.ShiftModifier)):
                    print("Resetting the distortion coeffs and refitting...")
                    self.platepar.resetDistortionParameters()
                    self.resetCoeffStash()
                    self.first_platepar_fit = True

                self.fitPickedStars()

                print('Plate fitted!')

            # Pan the view left on screen (roll-aware)
            elif event.key() == QtCore.Qt.Key.Key_A:
                self.nudgeReferenceScreen(-1, 0)

            # Pan the view right on screen (roll-aware)
            elif event.key() == QtCore.Qt.Key.Key_D:
                self.nudgeReferenceScreen(+1, 0)

            # Pan the view up on screen (roll-aware)
            elif event.key() == QtCore.Qt.Key.Key_W:
                self.nudgeReferenceScreen(0, +1)

            # Pan the view down on screen (roll-aware)
            elif event.key() == QtCore.Qt.Key.Key_S:
                self.nudgeReferenceScreen(0, -1)

            # Pan to unmatched star most distant from all other matched stars

            elif event.key() == QtCore.Qt.Key.Key_U and modifiers == QtCore.Qt.KeyboardModifier.ControlModifier:

                self.jumpNextStar(miss_this_one=False)

            elif event.key() == QtCore.Qt.Key.Key_O and modifiers == QtCore.Qt.KeyboardModifier.ControlModifier:

                self.toggleAutoPan()
                self.tab.settings.updateAutoPan()
                self.updateBottomLabel()



            # Move rotation parameter (plain Q only, not Shift+Q)
            elif event.key() == QtCore.Qt.Key.Key_Q and not (modifiers == QtCore.Qt.KeyboardModifier.ShiftModifier):
                self.platepar.pos_angle_ref -= self.key_increment
                self.platepar.rotation_from_horiz = rotationWrtHorizon(self.platepar)

                self.updateLeftLabels()
                self.updateStars()
                self.tab.param_manager.updatePlatepar()

            elif event.key() == QtCore.Qt.Key.Key_E:
                self.platepar.pos_angle_ref += self.key_increment
                self.platepar.rotation_from_horiz = rotationWrtHorizon(self.platepar)

                self.updateLeftLabels()
                self.updateStars()
                self.tab.param_manager.updatePlatepar()


            # Change image scale
            elif event.key() == QtCore.Qt.Key.Key_Up:
                self.platepar.F_scale *= 1.0 + self.key_increment/100.0

                self.updateLeftLabels()
                self.updateStars()
                self.tab.param_manager.updatePlatepar()

            elif event.key() == QtCore.Qt.Key.Key_Down:
                self.platepar.F_scale *= 1.0 - self.key_increment/100.0

                self.updateLeftLabels()
                self.updateStars()
                self.tab.param_manager.updatePlatepar()


            elif event.key() == QtCore.Qt.Key.Key_1:

                # Move the distortion centre right (half a pixel times the key increment), in the units of the distortion model
                self.moveDistortionCentre(1.0, 0.0)

            elif event.key() == QtCore.Qt.Key.Key_2:

                # Move the distortion centre left (half a pixel times the key increment), in the units of the distortion model
                self.moveDistortionCentre(-1.0, 0.0)

            elif event.key() == QtCore.Qt.Key.Key_3:

                # Move the distortion centre down (half a pixel times the key increment), in the units of the distortion model
                self.moveDistortionCentre(0.0, 1.0)

            elif event.key() == QtCore.Qt.Key.Key_4:

                # Move the distortion centre up (half a pixel times the key increment), in the units of the distortion model
                self.moveDistortionCentre(0.0, -1.0)

            elif (event.key() == QtCore.Qt.Key.Key_5) and (not self.polyDistortionKeysIgnored()):

                # Decrement X 1st order distortion
                self.platepar.x_poly_rev[1] -= 0.01
                self.platepar.x_poly_fwd[1] -= 0.01

                self.tab.param_manager.updatePlatepar()
                if self.tab.param_manager.fit_parameters.currentIndex() != 2:
                    self.tab.param_manager.fit_parameters.setCurrentIndex(0)
                self.updateStars()
                self.updateDistortion()

            elif (event.key() == QtCore.Qt.Key.Key_6) and (not self.polyDistortionKeysIgnored()):

                # Increment X 1st order distortion
                self.platepar.x_poly_rev[1] += 0.01
                self.platepar.x_poly_fwd[1] += 0.01

                self.tab.param_manager.updatePlatepar()
                if self.tab.param_manager.fit_parameters.currentIndex() != 2:
                    self.tab.param_manager.fit_parameters.setCurrentIndex(0)
                self.updateStars()
                self.updateDistortion()

            elif (event.key() == QtCore.Qt.Key.Key_7) and (not self.polyDistortionKeysIgnored()):

                # Decrement Y 1st order distortion
                self.platepar.y_poly_rev[2] -= 0.01
                self.platepar.y_poly_fwd[2] -= 0.01

                self.tab.param_manager.updatePlatepar()
                if self.tab.param_manager.fit_parameters.currentIndex() != 3:
                    self.tab.param_manager.fit_parameters.setCurrentIndex(1)
                self.updateStars()
                self.updateDistortion()

            elif (event.key() == QtCore.Qt.Key.Key_8) and (not self.polyDistortionKeysIgnored()):

                # Increment Y 1st order distortion
                self.platepar.y_poly_rev[2] += 0.01
                self.platepar.y_poly_fwd[2] += 0.01

                self.tab.param_manager.updatePlatepar()
                if self.tab.param_manager.fit_parameters.currentIndex() != 3:
                    self.tab.param_manager.fit_parameters.setCurrentIndex(1)
                self.updateStars()
                self.updateDistortion()


            # Change extinction scale
            elif event.key() == QtCore.Qt.Key.Key_9:
                
                self.platepar.extinction_scale += 0.1

                self.tab.param_manager.updatePlatepar()
                self.onExtinctionChanged()

            elif event.key() == QtCore.Qt.Key.Key_0:

                self.platepar.extinction_scale -= 0.1

                if self.platepar.extinction_scale < 0:
                    self.platepar.extinction_scale = 0.0

                self.tab.param_manager.updatePlatepar()
                self.onExtinctionChanged()


            # Key increment
            elif event.key() == QtCore.Qt.Key.Key_Plus:

                if self.key_increment <= 0.091:
                    self.key_increment += 0.01
                elif self.key_increment <= 0.91:
                    self.key_increment += 0.1
                else:
                    self.key_increment += 1.0

                # Don't allow the increment to be larger than 20
                if self.key_increment > 20:
                    self.key_increment = 20

                self.updateLeftLabels()

            elif event.key() == QtCore.Qt.Key.Key_Minus:

                if self.key_increment <= 0.11:
                    self.key_increment -= 0.01
                elif self.key_increment <= 1.11:
                    self.key_increment -= 0.1
                else:
                    self.key_increment -= 1.0

                # Don't allow the increment to be smaller than 0
                if self.key_increment <= 0:
                    self.key_increment = 0.01

                self.updateLeftLabels()


            # Enter FOV centre
            elif event.key() == QtCore.Qt.Key.Key_V:

                # Load the new FOV centre
                data = self.getFOVcentre()

                if data is not None:

                    (
                        self.platepar.RA_d, 
                        self.platepar.dec_d, 
                        self.platepar.rotation_from_horiz, 
                        self.lenses
                    ) = data

                    # Compute the reference apparent Alt/Az (RA_d/dec_d are epoch of date, see
                    #   Platepar.computeRefAltAz). Not updateRefAltAz(): the loaded rotation wrt horizon
                    #   must survive until the position angle is derived from it below.
                    self.platepar.az_centre, self.platepar.alt_centre = self.platepar.computeRefAltAz()

                    # Compute the position angle
                    self.platepar.pos_angle_ref = rotationWrtHorizonToPosAngle(self.platepar, \
                        self.platepar.rotation_from_horiz)

                    # Check that the calibration parameters are within the nominal range
                    self.checkParamRange()

                    self.tab.param_manager.updatePlatepar()
                    self.updateLeftLabels()
                    self.updateStars()

            

            # Force distortion centre to image centre
            elif event.key() == QtCore.Qt.Key.Key_B:
                if (self.platepar is not None) and (not self.frozenByOccamLens()):
                    # Use remapCoeffsForFlagChange to preserve distortion coefficients
                    new_value = not self.platepar.force_distortion_centre
                    self.platepar.remapCoeffsForFlagChange('force_distortion_centre', new_value)

                    self.tab.param_manager.updatePlatepar()
                    self.updateLeftLabels()
                    self.updateStars()
                    self.updateDistortion()
                    self.tab.param_manager.onIndexChanged()


            # Toggle equal aspect ratio for radial distortions
            elif event.key() == QtCore.Qt.Key.Key_G:

                if (self.platepar is not None) and (not self.frozenByOccamLens()):
                    # Use remapCoeffsForFlagChange to preserve distortion coefficients
                    new_value = not self.platepar.equal_aspect
                    self.platepar.remapCoeffsForFlagChange('equal_aspect', new_value)

                    self.tab.param_manager.updatePlatepar()
                    self.updateLeftLabels()
                    self.updateStars()
                    self.updateDistortion()
                    self.tab.param_manager.onIndexChanged()


            # Toggle asymmetry correction for radial distortions
            elif event.key() == QtCore.Qt.Key.Key_Y:

                if (self.platepar is not None) and (not self.frozenByOccamLens()):
                    # Use remapCoeffsForFlagChange to preserve distortion coefficients
                    new_value = not self.platepar.asymmetry_corr
                    self.platepar.remapCoeffsForFlagChange('asymmetry_corr', new_value)

                    self.tab.param_manager.updatePlatepar()
                    self.updateLeftLabels()
                    self.updateStars()
                    self.updateDistortion()
                    self.tab.param_manager.onIndexChanged()


            # Get initial parameters from astrometry.net (same as Auto Fit button)
            elif (event.key() == QtCore.Qt.Key.Key_X) and ((modifiers == QtCore.Qt.KeyboardModifier.ControlModifier) \
                or (modifiers == (QtCore.Qt.KeyboardModifier.ControlModifier
                                  | QtCore.Qt.KeyboardModifier.ShiftModifier))):

                # Use the same auto-fit path as the button (includes catalog balancing, quick alignment)
                self.autoFitAstrometryNet()

            # Test quick align with config mag limit (Shift+Q) - simulates CheckFit/ApplyRecalibrate
            elif (event.key() == QtCore.Qt.Key.Key_Q) and (modifiers == QtCore.Qt.KeyboardModifier.ShiftModifier):
                self.testQuickAlignWithConfigMagLimit()


            # Toggle showing detected stars
            elif event.key() == QtCore.Qt.Key.Key_C:
                self.toggleShowCalStars()
                self.tab.settings.updateShowCalStars()
                # updates image automatically


            # Save the point to the matched stars list by pressing Enter or Space or to the
            # unsuitable stars

            elif (event.key() == QtCore.Qt.Key.Key_Return) or (event.key() == QtCore.Qt.Key.Key_Enter) \
                or (event.key() == QtCore.Qt.Key.Key_Space):

                if self.star_pick_mode:
                    
                    # Check if the star has been skipped
                    unsuitable = False
                    if modifiers == QtCore.Qt.KeyboardModifier.ControlModifier:
                        
                        # If a star has been skipped, mark it as unsuitable
                        if (self.old_autopan_x is not None) and (self.old_autopan_y is not None):
                            
                            # Check that a new star has been selected
                            if (self.old_autopan_x != self.current_autopan_x) or \
                                (self.old_autopan_y != self.current_autopan_y):
                                
                                unsuitable = True
                        
                        elif (self.current_autopan_x is None) and (self.current_autopan_y is None):
                            unsuitable = False

                        else:
                            unsuitable = True
                    
                    if unsuitable:

                        print("Unsuitable star at coordinates: ({}, {})".format(self.current_autopan_x, self.current_autopan_y))

                        self.unsuitable_stars.addPair(self.current_autopan_x, self.current_autopan_y,
                                                        0, 0, None)
                        self.updateBottomLabel()
                        self.unsuitable_star_markers.addPoints(x=[self.current_autopan_x],
                                                                y=[self.current_autopan_y])
                        self.unsuitable_star_markers2.addPoints(x=[self.current_autopan_x],
                                                                y=[self.current_autopan_y])

                    # If the catalog star, planet, or geo point has been selected, save the pair to the list
                    if self.cursor.mode == 1:

                        # Star catalog points
                        if self.closest_type == 'catalog':
                            selected_coords = self.catalog_stars_filtered[self.closest_cat_star_indx]
                            self.closest_cat_star_indx = None

                            # Init a catalog star pair object
                            pair_obj = CatalogStar(*selected_coords)

                        # Planet points
                        elif self.closest_type == 'planet':
                            name, px, py, ra, dec, mag = self.planet_data[self.closest_planet_indx]
                            self.closest_planet_indx = None

                            # Init a planet point pair object
                            pair_obj = PlanetPoint(name, ra, dec, mag)

                        # Geo coordinates of the selected points
                        else:
                            selected_coords = self.geo_points[self.closest_geo_point_indx]

                            # Set a fixed value for star intensity and SNR
                            self.star_fwhm = 1.0
                            self.star_intensity = 10.0
                            self.star_snr = 1.0
                            self.star_saturated = False

                            # Init a geo point pair object
                            pair_obj = GeoPoint(self.geo_points_obj, self.closest_geo_point_indx)

                            self.closest_geo_point_indx = None


                        # Add the image/catalog pair to the list, the pair's sky object keeping that it is a manual
                        #   pick and the aperture radius and gamma centroid measured it with (they move with the
                        #   pair when pairs are removed, and are saved with the state and the pairs file)
                        if not unsuitable:
                            pair_obj.measured_by = 'aperture'
                            pair_obj.aperture_radius = getattr(self, 'centroid_aperture_radius',
                                                               self.star_aperture_radius)
                            pair_obj.aperture_gamma = getattr(self, 'centroid_gamma', self.config.gamma)
                            self.paired_stars.addPair(self.x_centroid, self.y_centroid, self.star_fwhm,
                                    self.star_intensity, pair_obj,
                                    snr=self.star_snr, saturated=self.star_saturated)

                        # Switch back to centroiding mode
                        self.cursor.setMode(0)
                        self.updatePairedStars()

                        if self.autopan_mode:

                            self.updateBottomLabel()

                            self.jumpNextStar(miss_this_one=False)


                    else:

                        # Jump to next star if CTRL + SPACE is pressed
                        if modifiers == QtCore.Qt.KeyboardModifier.ControlModifier:
                            print("Jumping to the next star")
                            self.jumpNextStar(miss_this_one=False)


            elif event.key() == QtCore.Qt.Key.Key_Escape:
                if self.star_pick_mode:
                    
                    # If the ESC is pressed when the star has been centroided, reset the centroid
                    self.resetStarPick()
                    self.updatePairedStars()

            # Show the photometry plot
            elif event.key() == QtCore.Qt.Key.Key_P and not modifiers == QtCore.Qt.KeyboardModifier.ControlModifier:
                self.photometry(show_plot=True)

            # Show astrometry residuals plot
            elif event.key() == QtCore.Qt.Key.Key_L:
                if self.star_pick_mode:
                    self.showAstrometryFitPlots()


        # Handle key presses in the manual reduction mode
        elif self.mode == 'manualreduction':

            # CTRL and ALT with a key are other shortcuts than the key alone. SHIFT is not checked for the numbers,
            #   as some keyboards only give them with it
            command_key = bool(modifiers & (QtCore.Qt.KeyboardModifier.ControlModifier
                                            | QtCore.Qt.KeyboardModifier.AltModifier))

            # Set photometry mode
            if (qmodifiers & QtCore.Qt.KeyboardModifier.ShiftModifier):
                self.cursor.setMode(2)

                # Don't pan the image while the photometry is being colored
                self.updatePanningEnabled()

            if event.key() == QtCore.Qt.Key.Key_P:
                self.showLightcurve()

            elif event.key() == QtCore.Qt.Key.Key_D or event.key() == QtCore.Qt.Key.Key_Space:
                self.nextImg(n=1)

            elif event.key() == QtCore.Qt.Key.Key_A:
                self.nextImg(n=-1)

            elif event.key() == QtCore.Qt.Key.Key_Up:
                self.nextImg(n=25)

            elif event.key() == QtCore.Qt.Key.Key_Down:
                self.nextImg(n=-25)

            elif event.key() == QtCore.Qt.Key.Key_Comma:
                if hasattr(self.img.img_handle, 'current_line'):
                    print('Current line: {}'.format(self.img.img_handle.current_line))
                    self.img.prevLine()

            elif event.key() == QtCore.Qt.Key.Key_Period:
                if hasattr(self.img.img_handle, 'current_line'):
                    print('Current line: {}'.format(self.img.img_handle.current_line))
                    self.img.nextLine()

            # Go to the next fragment to pick, or choose one on the wheel which is shown while the key is held
            elif (event.key() == QtCore.Qt.Key.Key_N) and (not command_key):
                if not event.isAutoRepeat():
                    self.fragment_wheel.press()

            # Toggle the flare and the main trajectory use of the main fragment pick on this frame
            elif (event.key() == QtCore.Qt.Key.Key_B) and (not command_key):
                self.tab.annotations.flare.click()

            elif (event.key() == QtCore.Qt.Key.Key_X) and (not command_key):
                self.tab.annotations.trajectory_use.click()

            # Launch ASTRA GUI
            elif (event.key() == QtCore.Qt.Key.Key_K) and (modifiers == QtCore.Qt.KeyboardModifier.ControlModifier):
                
                if ASTRA_IMPORTED:
                    
                    # If the ASTRA dialog does not exist, create it
                    if not hasattr(self, "astra_dialog") or self.astra_dialog is None:
                        
                        self.openAstraGUI()
                        self.astra_dialog.finished.connect(self.clearAstraDialogReference)
                        
                        if self.astra_config_params is not None:
                            self.astra_dialog.setConfig(self.astra_config_params)
                    
                    # If the dialog already exists, close it
                    else:
                        self.astra_config_params = self.astra_dialog.getConfig()
                        self.astra_dialog.close()
                        self.clearAstraDialogReference()

                else:
                    qmessagebox(title="ASTRA is not available",
                    message='ASTRA was not correctly imported, check pyswarms is installed.' '' \
                    'Aborted open ASTRA GUI process.',
                    message_type='error')

    def clearAstraDialogReference(self):
        """Clears the reference to the ASTRA GUI"""

        self.astra_dialog = None

    def clearAllPicks(self):
        """Clears the picks of all fragments, and updates the GUI."""

        # Clear all picks
        self.pick_list = {}
        self.fragment_picks = {}

        # Update GUI to remove drawn picks
        self.updatePicks()

    def keepPicksForRevert(self):
        """ Keep a copy of the picks of all fragments before they are replaced, for reverseASTRAPicks. """

        if any(pick['x_centroid'] is not None for picks in self.allPicks().values() for pick in picks.values()):

            # Deep copy to avoid storing references to mutable objects
            self.previous_picks.append(copy.deepcopy((self.pick_list, self.fragment_picks)))

    def openAstraGUI(self):
        """Opens the ASTRA dialog box on another thread to ensure SkyFit2 responsiveness."""

        # Launch the ASTRA Dialog on a seperate thread, with callbacks for buttons
        self.astra_dialog = launchASTRAGUI(
            run_astra_callback=None,
            run_kalman_callback=self.runKalmanFromConfig,
            run_load_callback=self.loadPicksFromFile,
            skyfit_instance=self
        )

        if self.astra_config_params is not None:
            self.astra_dialog.setConfig(self.astra_config_params)

        self.checkASTRACanRun()
        self.checkPickRevertCanRun()
        self.checkKalmanCanRun()
    
    def loadPicksFromFile(self, config):
        """Loads picks and associated values from either ECSV or DetApp txt file.
        args: 
            config (dict) : Config returned from the ASTRA GUI
        """

        # Unpack file path
        file_path = config["file_path"]

        # Check if the file path exists
        if not os.path.exists(file_path):
            print(f'ERROR: No Valid ECSV or .txt file selected')
            return
        
        # DetApp picks in a ev*.txt files
        if os.path.basename(file_path).startswith('ev') and os.path.basename(file_path).endswith('.txt'):
            
            # Load all picks and indices from loadEvTxt. These files only have the main fragment
            pick_list, fragment_picks = self.loadEvTxt(file_path), {}

        # Open ECSV file (even if it doesn't have an .ecsv extension)
        else:

            # Load the picks and indices from loadECSV
            try:
                pick_list, fragment_picks = self.loadECSV(file_path)

            except Exception as e:
                
                print(f'ERROR: Failed to load ECSV file {file_path}: {e}')
                qmessagebox(
                    title='ECSV Load Error',
                    message=f'Failed to load ECSV file {file_path}: {e}',
                    message_type="error"
                )
                return


        # Check if the returned values from load are None
        if pick_list is None:
            return # Warning was raised in loadEvTxt/loadECSV

        # Check if the pick list is empty
        if (not pick_list) and (not fragment_picks):
            qmessagebox(
                title='Pick Load Error',
                message=f'No picks loaded from {file_path}',
                message_type="error"
            )
            return

        # Keep the picks, so they can be reverted
        self.keepPicksForRevert()

        # Update the main pick list & GUI
        self.clearAllPicks()
        self.pick_list = pick_list
        self.fragment_picks = fragment_picks
        self.tab.annotations.selectFragment(0)
        self.updateGreatCircle()

        # Print out added centroids
        for k in pick_list.keys():
            print(f'Added centroid at ({pick_list[k]["x_centroid"]},'
                  f' {pick_list[k]["y_centroid"]}) on frame {k}')

        # Finally update the GUI picks
        self.updatePicks()

        # Update Kalman/ASTRA Ready status if instance exists
        if hasattr(self, 'astra_dialog') and self.astra_dialog is not None:
            self.checkASTRACanRun()
            self.checkKalmanCanRun()
            self.checkPickRevertCanRun()

        # Send console and GUI updates
        print(f'Loaded {len(pick_list.keys())} picks from {file_path}!')
        for fragment_id, picks in fragment_picks.items():
            print('Loaded {:d} picks of fragment {:d}'.format(len(picks), fragment_id))

    def checkKalmanCanRun(self):
        """Checks if kalman filter can be run, updates astra GUI"""
        
        # Unpack picks with non-None values
        keys = np.array(
            sorted(
            k for k in self.pick_list.keys()
            if (
                self.pick_list[k].get('x_centroid') is not None
                or self.pick_list[k].get('y_centroid') is not None
            )
            and self.pick_list[k].get('trajectory_use', True)
            ),
            dtype=int
        )

        # Enough points for a good run
        if keys.size >= 5:  
            tt = 'Ready to run.'
            self.astra_dialog.setKalmanStatus(True, tt)

        # Minimum amount of points to run
        elif keys.size >= 3:
            tt = 'Ready to run. WARNING: Kalman should be generally run with at least 5 points.'
            self.astra_dialog.setKalmanStatus("WARN", tt)

        # Not enough points to run
        else:
            tt = 'Not ready. Kalman requires at least 3 points (generally >= 5 points).'
            self.astra_dialog.setKalmanStatus(False, tt)

    def reverseASTRAPicks(self):
        """Reverts the ASTRA picks to the previous state of picks."""
        
        # Only revert if picks are non-empty
        if not self.previous_picks == []:

            # Pop the newest picks off the stack and restore them
            self.clearAllPicks()
            self.pick_list, self.fragment_picks = self.previous_picks.pop()

            # Update picks in GUI
            self.updateGreatCircle()
            self.updatePicks()

            # Print out reverted picks confirmation
            print(f'Reverted picks to previous state with {len(self.pick_list)} picks.')
        
        # Update if picks can be reverted again
        self.checkASTRACanRun()
        self.checkKalmanCanRun()
        self.checkPickRevertCanRun()
            
    def checkPickRevertCanRun(self):
        """Checks if reverseASTRAPicks() can be run, connected to ASTRA GUI"""

        if self.previous_picks == []:
            # If previous picks are empty, set revert status to False
            self.astra_dialog.setRevertStatus(False)
        else:
            # If previous picks are not empty, set revert status to True
            self.astra_dialog.setRevertStatus(True)

    def checkASTRACanRun(self):
        """Checks if ASTRA can be run, updates astra GUI"""

        # Instantiate boolean vars
        middle_points_bool = False
        ending_points_bool = False
        middle_includes_ends_bool = False
        middle_includes_both_ends_bool = False

        # Only include keys where x_centroid or y_centroid is not None
        keys = np.array(
            sorted(
            k for k in self.pick_list.keys()
            if (
                self.pick_list[k].get('x_centroid') is not None
                or self.pick_list[k].get('y_centroid') is not None
            )
            ),
            dtype=int
        )

        if keys.size >= 3:

            # True where [k[i], k[i+1], k[i+2]] are consecutive integers
            triples = (keys[:-2] + 1 == keys[1:-1]) & (keys[:-2] + 2 == keys[2:])

            # indices i that start a consecutive triple
            i_triples = np.where(triples)[0]

            # exclude triples that touch the first or last key in the whole list
            # i == 0 uses the very first key; i+2 == len(keys)-1 uses the very last
            inner = i_triples[(i_triples > 0) & (i_triples + 2 < len(keys) - 1)]

            middle_points_bool = inner.size > 0

            middle_includes_ends_bool = i_triples.size > 0

            if keys.size == 3 and middle_includes_ends_bool:
                middle_includes_both_ends_bool = True

        else:
            middle_points_bool = False
            middle_includes_ends_bool = False

        # True if there are ending points which are not part of any sequence of picks (distinct)
        ending_points_bool = True if (len(keys) >= 2 and keys[0] + 1 != keys[-1]) else False

        # If there are only three points
        if middle_includes_both_ends_bool:
            tt = "Ready to run. WARNING: Three middle picks includes both endpoints, " \
            "ASTRA will only process the three points"
            self.astra_dialog.setASTRAStatus('WARN', tt)

        # If there are not enough consecutive points
        elif middle_points_bool:
            # Picks include three in middle, and two endpoints
            tt = "Ready to run, there are at least three consecutive points and two endpoints"
            self.astra_dialog.setASTRAStatus(True, tt)
        
        # If the three middle points includes one, but not both endpoints
        elif middle_includes_ends_bool:
            # Picks include three in the middle, which are part of the endpoints
            tt = "Ready to run. WARNING: Three consecutive middle points includes end-points - " \
            "ASTRA will stop at either beginning/end of middle points."
            self.astra_dialog.setASTRAStatus('WARN', tt)
        
        else:
            # If there are only distinct ending points selected, and no consequitive middle points
            if ending_points_bool:
                tt = "Not ready. End points selected, please pick three consecutive frames at high-SNR."
                self.astra_dialog.setASTRAStatus(False, tt)
            # If there are no picks, or no messages triggered (not ready)
            else:
                tt = "Not ready. Select three consecutive frames at high SNR, " \
                "and the start/end frames of the streak"
                self.astra_dialog.setASTRAStatus(False, tt)

    def prepareASTRAData(self, astra_config):
        """Prepares data from SkyFit2 class vars for ASTRA"""

        print("Running ASTRA with:", astra_config)

        # Sort pick list according to keys
        self.pick_list = dict(sorted(self.pick_list.items()))

        # Load the keys for picks which are not empty (not just photometry picks)
        pick_frame_indices = np.array(
            [key for key in self.pick_list.keys()
             if self.pick_list[key]['x_centroid'] is not None 
             and self.pick_list[key]['y_centroid'] is not None],
            dtype=int
        )

        # Prepare pick_dict (keys -> frame indexes, values include x,y centroid)

        pick_dict = {i : {
            "x_centroid" : self.pick_list[i]['x_centroid'],
            "y_centroid" : self.pick_list[i]['y_centroid']
                } for i in pick_frame_indices}


        # Prepare the flat to be passed to ASTRA
        flat = None
        if self.flat_struct is not None:
            flat = copy.deepcopy(self.flat_struct)
            flat.flat_img = flat.flat_img.T

        # Prepare the dark to be passed to ASTRA
        dark = None
        if self.dark is not None:
            dark = copy.deepcopy(self.dark)
            dark = dark.T

        # Package data for ASTRA - import later using dict comprehension
        data_dict = {
            "img_obj" : self.img_handle,
            "pick_dict" : pick_dict,
            "astra_config" : astra_config,
            "data_path" : self.dir_path,
            "config" : self.config,
            "dark" : dark,
            "flat" : flat
        }

        return data_dict


    def integrateASTRAResults(self, astra):
        """Integrates ASTRA results into the SkyFit2 instance."""

        # Keep the picks, so they can be reverted
        self.keepPicksForRevert()

        # Replace the main fragment by the picks of ASTRA. The flares and the picks left out of the trajectory stay
        #   marked, and the additional fragments are not touched
        annotations = {frame: {key: pick[key] for key in ('flare', 'trajectory_use', 'note') if key in pick}
                       for frame, pick in self.pick_list.items()}
        self.pick_list = astra.getResults(skyfit_format=True)
        for frame, pick in self.pick_list.items():
            pick.update(annotations.get(frame, {}))

        # A pixel only counts for one fragment, so the pixels of the additional fragments stay with them
        self.removeFragmentPixels()

        # Print added message
        for pick_frame, pick in self.pick_list.items():
            print(f'Added centroid at ({pick["x_centroid"]}, {pick["y_centroid"]}) '
                  f'on frame {pick_frame}')

        # Update picks on GUI and update greatCircle
        self.updateGreatCircle()
        self.updatePicks()

        # Update Kalman/ASTRA Ready status if instance exists
        if hasattr(self, 'astra_dialog') and self.astra_dialog is not None:
            self.checkASTRACanRun()
            self.checkKalmanCanRun()
            self.checkPickRevertCanRun()

        # Print message telling ASTRA has been run
        print(f'Loaded {astra.getTotalPicks()} Picks from ASTRA! '
              f'Minimum SNR of {astra.getMinSnr()}')

    def removeFragmentPixels(self):
        """ Take the pixels which the additional fragments have from the main picks, and measure these picks again. """

        current_frame = self.img.getFrame()
        changed = False

        for frame, pick in self.pick_list.items():

            # Find the pixels which are also coloured for an additional fragment
            taken = {px for picks in self.fragment_picks.values() for px in self.pickPixels(picks.get(frame))}
            pixels = self.pickPixels(pick)
            if not taken.intersection(pixels):
                continue

            pick['photometry_pixels'] = [px for px in pixels if px not in taken]

            # The photometry is measured on the frame which is shown
            self.img.setFrame(frame)
            self.img.loadImage(self.mode, self.img_type_flag)
            self.computeIntensitySum()
            changed = True

        # Go back to the frame which was shown
        if changed:
            self.img.setFrame(current_frame)
            self.img.loadImage(self.mode, self.img_type_flag)
            self.drawPhotometryColoring()


    def setMessageBox(self, title, message, type):
        """Target function for ASTRA_GUI to set message boxes."""
        qmessagebox(title=title, message=message, message_type=type)

    def runKalmanFromConfig(self, astra_config, progress_callback=None):
        """Runs the Kalman filter with the given ASTRA configuration."""

        print("Running Kalman with:", astra_config)

        if progress_callback is not None:
            progress_callback(0)

        # Take only keys of non-empty picks (not just photometry), maintaining order. The picks which are not used in
        #   the trajectory have a poor position, so they stay as they are and don't pull on the others
        ordered_keys = [key for key, _ in sorted(self.pick_list.items())]
        pick_frame_indices = [
            key for key in ordered_keys
            if self.pick_list[key]['x_centroid'] is not None
            and self.pick_list[key]['y_centroid'] is not None
            and self.pick_list[key].get('trajectory_use', True)
        ]

        # Prepare measurements and times for Kalman filter
        measurements = [
            (self.pick_list[key]['x_centroid'], self.pick_list[key]['y_centroid'])
            for key in pick_frame_indices
        ]
        times = [self.img_handle.currentFrameTime(key, dt_obj=True) for key in pick_frame_indices]

        # Extract kalman settings from astra_config
        sigma_xy = astra_config['kalman']['sigma_xy (px)']
        perc_sigma_vxy = astra_config['kalman']['sigma_vxy (%)']
        monotonicity = astra_config['kalman']['Monotonicity']
        save_stats_results = astra_config['kalman']['save results']

        # Run Kalman on the ASTRA instance, extract new picks
        kalman = KalmanFilter(
            sigma_xy=sigma_xy,
            perc_sigma_vxy=perc_sigma_vxy,
            measurements=measurements,
            times=times,
            monotonicity=monotonicity,
            save_stats_results=save_stats_results,
            save_path=self.dir_path
        )

        xypicks = kalman.getPicks()

        if progress_callback is not None:
            progress_callback(100)

        return {
            'frame_indices': pick_frame_indices,
            'xypicks': xypicks.tolist(),
            'save_results': save_stats_results,
        }

    def applyKalmanResults(self, kalman_result):
        """Integrates Kalman smoothing results into the SkyFit2 instance."""

        if not kalman_result:
            return

        frame_indices = kalman_result.get('frame_indices', [])
        xypicks = kalman_result.get('xypicks', [])
        save_results = kalman_result.get('save_results', 'false')

        # Keep the picks, so they can be reverted
        self.keepPicksForRevert()

        # Print message to show Kalman has been applied
        print(f'Kalman filter applied to {len(xypicks)} picks!')

        # Adjust all picks positions
        for frame_number, pick in zip(frame_indices, xypicks):
            frame_number = int(frame_number)
            if frame_number in self.pick_list:
                self.pick_list[frame_number]["x_centroid"] = pick[0]
                self.pick_list[frame_number]["y_centroid"] = pick[1]

                # Print adjustment message
                print(f'Adjusted centroid at ({pick[0]}, {pick[1]}) on frame {frame_number}')

        # Update picks on GUI and greatCircle
        self.updateGreatCircle()
        self.updatePicks()

        # Update kalman/astra readiness if instance exists
        if hasattr(self, 'astra_dialog') and self.astra_dialog is not None:
            self.checkASTRACanRun()
            self.checkKalmanCanRun()
            self.checkPickRevertCanRun()

        # Print message showing kalman finished
        if str(save_results).lower() == 'true':
            print(f'Saved to CSV & Loaded {len(frame_indices)} Picks from Kalman Smoothing.')
        else:
            print(f'Loaded {len(frame_indices)} Picks from Kalman Smoothing!')

    def loadEvTxt(self, txt_file_path):
        """
        Loads the Ev*.txt file and adds the relevant info to pick_list
        Args:
            txt_file_path (str): Path to the Ev*.txt file to load
        Returns:
            picks (dict): (N : [8]) dict following same format as self.pick_list 
        """

        picks = [] # (N, x, y) array of picks
        pick_frame_indices = [] # (N,) array of frame indices

        # Temp bool to extract header line
        first_bool = False

        # The line above the first row of data holds the column names (the commented header of the ev files).
        #   A file without a line above its data has no column names, which the column check reports
        temp_line = ''

        # Wrap in try except for uncaught errors
        try:
            # Opens and parses pick file
            with open(txt_file_path, 'r') as file:
                for i, line in enumerate(file):
                    if line.strip() and not line.startswith('#'):

                        # Clean the line
                        line = [part.strip() for part in line.split() if part]

                        # Unpack the header at the first row of data, from the line above it
                        if first_bool == False:
                            first_bool = True

                            # Unpack header info
                            column_names = [part.strip() for part in temp_line.split()[1:] if part]

                            # Extract indices
                            frame_number_idx = column_names.index('fr') if 'fr' in column_names else None
                            x_centroid_idx = column_names.index('cx') if 'cx' in column_names else None
                            y_centroid_idx = column_names.index('cy') if 'cy' in column_names else None

                            # Raise error if not found in txt file
                            if frame_number_idx is None or x_centroid_idx is None or y_centroid_idx is None:
                                qmessagebox(title="TXT File Format Error", 
                                            message="TXT file must contain 'fr', 'cx', and 'cy' columns.",
                                            message_type="error")
                                return None

                        # Unpack the pick (the first row of data is a pick too)
                        frame_number = int(line[frame_number_idx])
                        cx, cy = float(line[x_centroid_idx]), float(line[y_centroid_idx])

                        picks.append({
                            'x_centroid': cx,
                            'y_centroid': cy,
                            'mode' : 1,
                            'intensity_sum' : 1,
                            'photometry_pixels' : None,
                            'background_intensity' : 0,
                            'snr' : 1,
                            'saturated' : False,
                        })
                        pick_frame_indices.append(frame_number)

                    # Store a temp line to hit previous for col names
                    temp_line = line

            # Pack picks in self.pick_list format
            pick_list = {frame: pick for frame, pick in zip(pick_frame_indices, picks)}

            return pick_list

        # Raise error message
        except Exception as e:
            qmessagebox(title="File Read Error", 
                        message=f"Unknown Error reading TXT file, check correct file loaded.: {str(e)}",
                        message_type="error")
            return None

    def loadECSV(self, ECSV_file_path):
        """
        Load the picks of all fragments from an ECSV file.

        Arguments:
            ECSV_file_path: [str] Path to the ECSV file to load.

        Return:
            pick_list, fragment_picks: [dict, dict] Picks in the format of self.pick_list and self.fragment_picks,
                (None, None) if the file could not be loaded.
        """

        def readPick(row, suffix=''):
            """ Read the pick of one fragment from a row of the file.

            Arguments:
                row: [dict] Values of the row as strings, by the name of the column.

            Keyword arguments:
                suffix: [str] Suffix of the columns of the fragment. None by default (the main fragment).

            Return:
                [dict] The pick, or None if the fragment was not picked on this frame.
            """

            def number(name, default):
                """ The value in a column of the fragment, or the default if the file has none (or a NaN). """

                value = float(row.get(name + suffix) or default)

                return value if np.isfinite(value) else default


            # The position is empty if the fragment was not picked
            if (not row.get('x_image' + suffix)) or (not row.get('y_image' + suffix)):
                return None

            # Use the defaults for the values which are not in the file. The intensity is 1 without photometry, and
            #   the coloured pixels are never in the file
            pick = {
                'x_centroid': float(row['x_image' + suffix]),
                'y_centroid': float(row['y_image' + suffix]),
                'mode': 1,
                'intensity_sum': max(int(number('integrated_pixel_value', 1)), 1),
                'photometry_pixels': None,
                'background_intensity': number('background_pixel_value', 0),
                'snr': number('snr', 1),
                'saturated': row.get('saturated_pixels' + suffix, '').lower() == 'true',
            }

            # Some programs write NaN for the missing positions
            if not np.all(np.isfinite([pick['x_centroid'], pick['y_centroid']])):
                return None

            # Only the fragments with notes have this column
            if row.get('note' + suffix):
                pick['note'] = cleanNote(row['note' + suffix])

            return pick


        # wrap in try except to catch unknown errors
        try:

            # Opens and parses the ECSV file, without the header and empty lines
            with open(ECSV_file_path, 'r') as file:
                lines = [[part.strip() for part in line.split(',')] for line in file
                         if line.strip() and (not line.startswith('#'))]

            # The first line are the column names. The values can be empty, if a fragment was not picked on a frame
            column_names = lines[0]
            rows = [dict(zip(column_names, line)) for line in lines[1:]]

            # Ensure essential values are in the ECSV
            if not all(name in column_names for name in ('x_image', 'y_image', 'datetime')):
                qmessagebox(title="ECSV File Format Error", 
                            message="ECSV file must contain 'x_image', 'y_image', "
                            "and 'datetime' columns.",
                            message_type="error")
                return None, None

            # Find the frame of every row
            row_times = [datetime.datetime.strptime(row['datetime'], '%Y-%m-%dT%H:%M:%S.%f') for row in rows]
            if 'frame_number' in column_names:
                row_frames = self.checkFrameNumbers([int(row['frame_number']) for row in rows], row_times)
            else:
                row_frames = self.findFramesOfTimes(row_times)

                # The files of rolling shutter cameras have the times of the image rows of the picks
                if len(row_frames) != len(rows):
                    row_frames = self.findFramesOfTimes(row_times, picks=[readPick(row) for row in rows])

            # The frames have to be found for all rows
            if len(row_frames) != len(rows):
                qmessagebox(title="Pick/Frame Index Mismatch",
                            message="Mismatch between number of picks and frame indices. " \
                            "Please check the ECSV file for frame-time mismatch errors.",
                            message_type="error")
                return None, None

            # Load the main fragment, with its annotations if the file has them
            pick_list = {}
            for frame, row in zip(row_frames, rows):
                pick = readPick(row)
                if pick is not None:
                    pick['flare'] = row.get('flare', '').lower() == 'true'
                    pick['trajectory_use'] = row.get('trajectory_use', '').lower() != 'false'
                    pick_list[frame] = pick

            # Load the additional fragments, which have their number after the names of the columns
            fragment_picks = {}
            for name in column_names:

                column = re.match(r'x_image([1-9]\d*)$', name)
                if column is None:
                    continue

                picks = {frame: readPick(row, column.group(1)) for frame, row in zip(row_frames, rows)}
                picks = {frame: pick for frame, pick in picks.items() if pick is not None}
                if picks:
                    fragment_picks[int(column.group(1))] = picks

            return pick_list, fragment_picks
        
        # Raise error box
        except Exception as e:
            qmessagebox(title='File Read Error',
                        message=f"Unknown Error reading ECSV file, check correct file loaded.: {str(e)}",
                        message_type="error")
            return None, None


    def findFramesOfTimes(self, times, picks=None):
        """ Find the frames which were taken at the given times, accounting for floating-point errors.

        Arguments:
            times: [list] Times (datetime), sorted.

        Keyword arguments:
            picks: [list] Picks at the given times. If they are given, a time is compared to the time which its pick
                would get on the frame, with the rolling shutter delay of the image row (see ecsvTime). None by
                default, the times are compared to those of the frames.

        Return:
            [list] Frames. The list is shorter than the given one if there is no frame at one of the times.
        """

        # The delay is computed from the row of the pick, which is rounded in the file
        max_diff = datetime.timedelta(microseconds=(1 if picks is None else 100))

        frames = []
        for i in range(self.img_handle.total_frames):

            # All times are found
            if len(frames) >= len(times):
                break

            if picks is None:
                frame_time = self.img_handle.currentFrameTime(frame_no=i, dt_obj=True)
            else:
                frame_time = self.ecsvTime(i, picks[len(frames)])

            if abs(frame_time - times[len(frames)]) <= max_diff:
                frames.append(i)

        return frames


    def checkFrameNumbers(self, frames, times):
        """ Keep the frame numbers of an ECSV file which belong to the loaded images. The times in the file differ
            from the times of the frames by the rolling shutter delay of the row, so they are not exact, but a
            larger difference means that the file is from another recording.

        Arguments:
            frames: [list] Frame numbers.
            times: [list] Times (datetime) in the rows of the frames.

        Return:
            [list] The frames which exist and have the given time within 1.5 frames.
        """

        # The rolling shutter delay is up to one frame of the camera, also if the images are farther apart
        fps_list = [fps for fps in (self.img_handle.fps, getattr(self, 'camera_fps', None)) if fps]
        max_diff = 1.5/min(fps_list)

        return [frame for frame, time in zip(frames, times) if (0 <= frame < self.img_handle.total_frames)
            and abs((self.img_handle.currentFrameTime(frame_no=frame, dt_obj=True) - time).total_seconds()) < max_diff]


    def keyReleaseEvent(self, event):
        
        try:
            self.keys_pressed.remove(event.key())
        except ValueError:
            pass  # this will happen for key presses that are not passed to keypressevent (taken by menu hotkey)
        
        modifiers = QtWidgets.QApplication.keyboardModifiers()
        qmodifiers = QtWidgets.QApplication.queryKeyboardModifiers()

        if self.mode == 'skyfit':
            pass
        else:

            # Take the fragment which is marked on the wheel
            if (event.key() == QtCore.Qt.Key.Key_N) and (not event.isAutoRepeat()):
                self.fragment_wheel.release()

            if qmodifiers != QtCore.Qt.KeyboardModifier.ShiftModifier:
                self.cursor.setMode(0)

                # Re-enable panning after the photometry coloring is done
                self.updatePanningEnabled()


    def wheelEvent(self, event, axis=None):
        """ Change star selector aperture on scroll. """
        
        # Read the wheel direction
        try:
            delta = event.delta()
        except AttributeError:
            delta = event.angleDelta().y()   

        modifier = QtWidgets.QApplication.keyboardModifiers()

        # Handle scroll events
        if self.img_frame.sceneBoundingRect().contains(event.pos()):

            # Brush mode + Shift: scroll changes brush size; bare scroll falls through to zoom
            if self.mask_brush_mode and (modifier & QtCore.Qt.KeyboardModifier.ShiftModifier):
                step = max(1, self.mask_brush_radius // 10)
                if delta > 0:
                    self.mask_brush_radius = min(200, self.mask_brush_radius + step)
                elif delta < 0:
                    self.mask_brush_radius = max(1, self.mask_brush_radius - step)
                self.brush_cursor.setRadius(self.mask_brush_radius)
                self.tab.mask.brush_size_slider.blockSignals(True)
                self.tab.mask.brush_size_slider.setValue(self.mask_brush_radius)
                self.tab.mask.brush_size_value.setText(str(self.mask_brush_radius))
                self.tab.mask.brush_size_slider.blockSignals(False)
                return

            # If control is pressed in star picking mode, change the size of the aperture
            elif (modifier & QtCore.Qt.KeyboardModifier.ControlModifier) and self.star_pick_mode:

                # Increase aperture size
                if delta < 0:
                    self.scrolls_back = 0
                    self.star_aperture_radius += 0.5
                    self.cursor.setRadius(self.star_aperture_radius)
                    self.cursor2.setRadius(self.star_aperture_radius)

                # Decrease aperture size
                elif delta > 0 and self.star_aperture_radius > 1:
                    self.scrolls_back = 0
                    self.star_aperture_radius -= 0.5
                    self.cursor.setRadius(self.star_aperture_radius)
                    self.cursor2.setRadius(self.star_aperture_radius)

            else:

                # Unzoom the image
                if delta < 0:

                    # Check if already at full zoom-out (at limits)
                    x_range, y_range = self.img_frame.viewRange()
                    x_limits = self.img_frame.state['limits']['xLimits']
                    y_limits = self.img_frame.state['limits']['yLimits']
                    at_limits = (x_limits == [round(x, 8) for x in x_range] or
                                 y_limits == [round(y, 8) for y in y_range])

                    if at_limits:
                        # Already at full zoom - recenter the image
                        self.img_frame.autoRange(padding=0)
                    else:
                        # Normal zoom out
                        self.img_frame.wheelEventModified(event, axis)

                # Zoom in the image
                elif delta > 0:
                    self.scrolls_back = 0
                    self.img_frame.wheelEventModified(event, axis)



    def panStepDeg(self):
        """ FOV-relative WASD pan step in angular degrees.

            The pan step is decoupled from the absolute-degree meaning of key_increment (which is shared
            with the rotation/scale/distortion keys) and is instead a fraction of the FOV diagonal, so a
            press feels equally responsive on a narrow lens and on an all-sky camera. key_increment still
            acts as a relative sensitivity knob via the +/- keys.
        """

        REF_INCREMENT = 1.0     # key_increment value at which the pan step equals BASE_FRACTION of the FOV
        BASE_FRACTION = 0.04    # fraction of the FOV diagonal moved per press at the default increment
        MIN_STEP = 0.002        # deg, lower clamp so the step never collapses to zero
        MAX_STEP = 60.0         # deg, upper clamp so a single press can't fling the pointing across the sky

        fov_h, fov_v = computeFOVSize(self.platepar)
        fov_diag = np.hypot(fov_h, fov_v)

        step = (self.key_increment/REF_INCREMENT)*BASE_FRACTION*fov_diag

        return float(min(max(step, MIN_STEP), MAX_STEP))


    def nudgeReferenceScreen(self, screen_dx, screen_dy):
        """ Pan the FOV reference pointing in an on-screen direction (roll-aware).

        Arguments:
            screen_dx: [float] Screen direction X (+1 = right, -1 = left, 0 = none).
            screen_dy: [float] Screen direction Y (+1 = up, -1 = down, 0 = none).
        """

        # Convert the requested screen direction into a change of the apparent reference az/alt. The step
        # magnitude is FOV-relative (panStepDeg) and the direction is roll-independent. The image view is
        # Y-inverted for display (img_frame.invertY()), so image +Y is screen down.
        step = self.panStepDeg()
        d_az, d_alt = screenNudgeToAzAltDelta(self.platepar, screen_dx, screen_dy, step, screen_y_sign=-1)

        # Skip degenerate / no-op nudges so the UI isn't churned
        if (d_az == 0.0) and (d_alt == 0.0):
            return

        # Decide how the camera roll is carried. Away from the zenith/nadir we keep the rotation w.r.t.
        # horizon fixed (preserve_rotation) so the horizon stays level while panning azimuth. Close to a
        # pole that solver is degenerate and traps the pointing, so there we hold the celestial roll
        # (skip_rot_update) instead, which lets the pointing cross the pole cleanly with the horizon
        # rotation flipping by ~180 deg. The threshold is at least 5 deg from the pole, and at least one
        # step (so the crossing press itself is handled in the pole regime).
        near_pole = (90.0 - abs(self.platepar.alt_centre)) < max(step, 5.0)

        self.platepar.az_centre += d_az
        self.platepar.alt_centre += d_alt

        self.checkParamRange()

        if near_pole:
            self.platepar.updateRefRADec(skip_rot_update=True)
        else:
            self.platepar.updateRefRADec(preserve_rotation=True)
        self.checkParamRange()

        # Keep the stored rotation-w.r.t.-horizon in sync with the new pointing for the labels/indicator
        self.platepar.rotation_from_horiz = rotationWrtHorizon(self.platepar)

        self.tab.param_manager.updatePlatepar()
        self.updateLeftLabels()
        self.updateStars()


    def checkParamRange(self):
        """ Checks that the astrometry parameters are within the allowed range. """

        # Right ascension should be within 0-360
        self.platepar.RA_d = (self.platepar.RA_d + 360)%360

        # Keep the declination in the allowed range
        if self.platepar.dec_d >= 90:
            self.platepar.dec_d = 89.999

        if self.platepar.dec_d <= -90:
            self.platepar.dec_d = -89.999


        # Right ascension should be within 0-360
        self.platepar.az_centre = (self.platepar.az_centre + 360)%360

        # Keep the declination in the allowed range
        if self.platepar.alt_centre >= 90:
            self.platepar.alt_centre = 89.999

        if self.platepar.alt_centre <= -90:
            self.platepar.alt_centre = -89.999


    def resetStarPick(self):
        """ Call when finished starpicking """
        if self.cursor.mode:
            self.x_centroid = None
            self.y_centroid = None
            self.star_fwhm = None
            self.snr_centroid = None
            self.saturated_centroid = False
            self.star_intensity = None
            self.star_snr = None
            self.star_saturated = False
            self.cursor.setMode(0)
            self.updatePairedStars()

    def toggleZoomWindow(self):
        """ Toggle whether to show the zoom window """
        self.show_zoom_window = not self.show_zoom_window
        if self.show_zoom_window:
            self.v_zoom.show()
        else:
            self.v_zoom.hide()

    def toggleInfo(self):
        """ Show/hide the on-image overlays: the top-left info panel and, while picking, the
        star-picking key hints.

        (The full keyboard reference and workflow guide live in the right-hand "Help" tab.)
        """

        show = not self.label1.isVisible()

        if show:
            self.label1.show()
            # Only show the picking hints when actually in star-pick mode
            if self.star_pick_mode:
                self.star_pick_info.show()
        else:
            self.label1.hide()
            self.star_pick_info.hide()

        # Shift the zoom window so it doesn't overlap the info panel
        if self.v_zoom_left:
            if self.label1.isVisible():
                self.v_zoom.move(QtCore.QPoint(int(self.label1.boundingRect().width()), 0))
            else:
                self.v_zoom.move(QtCore.QPoint(0, 0))


    def _raiseHelpTab(self):
        """ Select and maximise the Help tab. Returns True if the tab exists. """

        help_index = self.tab.indexOf(self.tab.help)
        if help_index == -1:
            return False

        # Go through the normal tab change, so e.g. leaving the Mask tab leaves the brush mode
        self.tab.showTab(help_index)
        return True


    def openHelp(self):
        """ Open the Help tab at its home page (menu / Shift+F1). """

        if self._raiseHelpTab():
            self.tab.help.showHome()


    def openHelpTopic(self, topic_id):
        """ Select and maximise the Help tab, then open a specific help topic page. """

        if self._raiseHelpTab():
            self.tab.help.showTopic(topic_id)


    def openKeyboardReference(self):
        """ Open the keyboard reference for the current mode (Help menu / Ctrl+/). """

        self.openHelpTopic(shortcutsTopicId(self))


    def toggleImageType(self):
        """ Toggle between the maxpixel and avepixel. """
        if self.img.img_handle.input_type == 'dfn':
            return

        if self.img_type_flag == 'maxpixel':
            self.img_type_flag = 'avepixel'
        else:
            self.img_type_flag = 'maxpixel'

        self.img_zoom.loadImage(self.mode, self.img_type_flag)
        self.img.loadImage(self.mode, self.img_type_flag)

        self.img.setLevels(self.tab.hist.getLevels())
        self.img_zoom.setLevels(self.tab.hist.getLevels())
        self.updateLeftLabels()

    def computeFOVPolygon(self, jd):
        """ Compute the FOV polygon on the sky by sampling the image edges with the current platepar.

        The polygon is not cached because it changes with the platepar as well as with the time, and it
        only takes a few milliseconds to compute.

        Arguments:
            jd: [float] Julian date.

        Return:
            fov_poly: [list] List of (RA, Dec) tuples of the polygon vertices, in degrees.
        """

        w = self.platepar.X_res
        h = self.platepar.Y_res

        # Define edges: (x1, y1) -> (x2, y2)
        edges = [
            ((0, 0), (w, 0)),   # Top
            ((w, 0), (w, h)),   # Right
            ((w, h), (0, h)),   # Bottom
            ((0, h), (0, 0))    # Left
        ]

        samples_per_side = 10

        fov_poly = []
        for (x_start, y_start), (x_end, y_end) in edges:
            xs = np.linspace(x_start, x_end, samples_per_side, endpoint=False)
            ys = np.linspace(y_start, y_end, samples_per_side, endpoint=False)

            # Prepare inputs
            n = len(xs)
            jd_arr = [jd]*n
            level_arr = [1]*n

            _, r_arr, d_arr, _ = xyToRaDecPP(jd_arr, xs, ys, level_arr, self.platepar, jd_time=True, extinction_correction=False)

            for r, d in zip(r_arr, d_arr):
                fov_poly.append((r, d))

        return fov_poly

    def updateConstellations(self):
        """ Projects and draws constellation lines. """

        if self.constellation_data is None:
            return

        # Get current JD time
        jd = date2JD(*self.img_handle.currentTime())

        # Unpack constellation data
        from_ra, from_dec = self.constellation_data[:, 0], self.constellation_data[:, 1]
        to_ra, to_dec = self.constellation_data[:, 2], self.constellation_data[:, 3]
        
        # 0. Generate FOV polygon
        w = self.platepar.X_res
        h = self.platepar.Y_res

        try:
            fov_poly = self.computeFOVPolygon(jd)
        except Exception as e:
            print(f"Error computing FOV polygon for constellations: {e}")
            return

        # 1. Filter using sphericalPolygonCheck
        # Check start and end points
        # If either is inside, keep the line
        test_points_from = np.c_[from_ra, from_dec]
        test_points_to = np.c_[to_ra, to_dec]
        
        mask_from = np.array(sphericalPolygonCheck(fov_poly, test_points_from))
        mask_to = np.array(sphericalPolygonCheck(fov_poly, test_points_to))
        
        # Keep line if EITHER endpoint is inside
        mask = mask_from | mask_to

        if np.any(mask):
            from_x, from_y = raDecToXYPP(from_ra[mask], from_dec[mask], jd, self.platepar)
            to_x, to_y = raDecToXYPP(to_ra[mask], to_dec[mask], jd, self.platepar)

            # 2. Filter based on image bounds (keep as redundant safety or remove?)
            # Spherical check is accurate, but projection might still yield points slightly outside
            # which is fine. The previous bounds check was mostly for the angular filter artifacts.
            # We can relax it or remove it, but let's keep a loose one just in case.
            
            margin = 200 # Larger margin to allow lines entering from outside
            in_bounds_from = (from_x > -margin) & (from_x < w + margin) & (from_y > -margin) & (from_y < h + margin)
            in_bounds_to = (to_x > -margin) & (to_x < w + margin) & (to_y > -margin) & (to_y < h + margin)
            mask_bounds = in_bounds_from | in_bounds_to
            
            from_x = from_x[mask_bounds]
            from_y = from_y[mask_bounds]
            to_x = to_x[mask_bounds]
            to_y = to_y[mask_bounds]

            if len(from_x) > 0:
                # Interleave start and end points
                pts_x = np.empty((from_x.size + to_x.size,), dtype=from_x.dtype)
                pts_x[0::2] = from_x
                pts_x[1::2] = to_x

                pts_y = np.empty((from_y.size + to_y.size,), dtype=from_y.dtype)
                pts_y[0::2] = from_y
                pts_y[1::2] = to_y
                
                self.constellation_lines_bg.setData(pts_x, pts_y)
                self.constellation_lines_bg.show()

                self.constellation_lines_fg.setData(pts_x, pts_y)
                self.constellation_lines_fg.show()
            else:
                self.constellation_lines_bg.hide()
                self.constellation_lines_fg.hide()
            
        else:
            self.constellation_lines_bg.hide()
            self.constellation_lines_fg.hide()


    def toggleShowCatStars(self):
        """ Toggle showing/hiding catalog stars, planets, and related overlays. """
        self.catalog_stars_visible = not self.catalog_stars_visible

        # Hide markers if disabling
        if not self.catalog_stars_visible:
            self.cat_star_markers.hide()
            self.cat_star_markers2.hide()
            self.geo_markers.hide()
            self.geo_markers2.hide()
            # Hide planets
            self.planet_markers.hide()
            self.planet_markers2.hide()
            self.planet_labels.hide()

        else:
            self.cat_star_markers.show()
            self.cat_star_markers2.show()
            self.geo_markers.show()
            self.geo_markers2.show()
            # Show planets
            self.planet_markers.show()
            self.planet_markers2.show()
            self.planet_labels.show()

        # Note: spectral_type_text_list visibility is handled in updateStars()

        # Redraw
        self.updateStars()

        # Update the checkbox
        self.tab.settings.updateShowCatStars()

    def toggleShowSpectralType(self):
        """ Toggle showing/hiding spectral types. """
        self.show_spectral_type = not self.show_spectral_type

        # Redraw (handles visibility)
        self.updateStars()

        # Update the checkbox
        self.tab.settings.updateShowSpectralType()

    def toggleShowStarNames(self):
        """ Toggle showing/hiding star names. """
        self.show_star_names = not self.show_star_names

        # Redraw (handles visibility)
        self.updateStars()

        # Update the checkbox
        self.tab.settings.updateShowStarNames()

    def toggleApparentMagCorr(self):
        """ Toggle apparent magnitude correction for catalog star display. """
        self.apparent_mag_corr_enabled = not self.apparent_mag_corr_enabled
        self.updateStars()
        self.tab.settings.updateApparentMagCorr()

    def onLabelMagLimitChanged(self, value):
        """ Handle change in label magnitude limit setting. """
        self.label_mag_limit = value
        # Clear cache since we might show different stars now
        self._star_label_cache = {}
        # Redraw if labels are visible
        if self.show_star_names or self.show_spectral_type:
            self.updateStars()

    def onGeoMarkerScaleChanged(self, value):
        """ Handle change in the geo point marker size multiplier. """

        self.geo_marker_scale = value

        # Only the marker size changes, so there is no need for a full redraw
        self.updateGeoMarkerSize()

    def toggleShowConstellations(self):
        """ Toggle showing/hiding constellation lines. """
        self.show_constellations = not self.show_constellations

        # Force update
        if self.show_constellations:
            self.updateConstellations()
        else:
            self.constellation_lines_bg.hide()
            self.constellation_lines_fg.hide()

        # Update the checkbox
        self.tab.settings.updateShowConstellations()

    def toggleShowSelectedStars(self):
        """ Toggle whether to show the selected stars """
        self.selected_stars_visible = not self.selected_stars_visible
        if self.selected_stars_visible:
            self.sel_cat_star_markers.show()
            self.sel_cat_star_markers2.show()
            self.residual_lines_astro.show()
            self.residual_lines_img.show()
        else:
            self.sel_cat_star_markers.hide()
            self.sel_cat_star_markers2.hide()
            self.residual_lines_astro.hide()
            self.residual_lines_img.hide()

        self.photometry()

    def toggleShowCalStars(self):
        """ Toggle whether to show the calstars (green circles) """
        self.draw_calstars = not self.draw_calstars
        if self.draw_calstars:
            self.calstar_markers.show()
            self.calstar_markers2.show()
            self.calstar_markers_outer.show()
            self.calstar_markers_outer2.show()
        else:
            self.calstar_markers.hide()
            self.calstar_markers2.hide()
            self.calstar_markers_outer.hide()
            self.calstar_markers_outer2.hide()

    def toggleShowAstrometryNetStars(self):
        """ Toggle whether to show astrometry.net matched stars """
        self.astrometry_stars_visible = not self.astrometry_stars_visible
        if self.astrometry_stars_visible:
            self.astrometry_matched_markers.show()
            self.astrometry_matched_markers2.show()
            self.astrometry_quad_markers.show()
            self.astrometry_quad_markers2.show()
            # Update the markers with current solution info
            self.updateAstrometryNetStarMarkers()
        else:
            self.astrometry_matched_markers.hide()
            self.astrometry_matched_markers2.hide()
            self.astrometry_quad_markers.hide()
            self.astrometry_quad_markers2.hide()

    def updateAstrometryNetStarMarkers(self):
        """ Update the astrometry.net star markers from stored solution info """
        if self.astrometry_solution_info is None:
            self.astrometry_matched_markers.setData(pos=[])
            self.astrometry_matched_markers2.setData(pos=[])
            self.astrometry_quad_markers.setData(pos=[])
            self.astrometry_quad_markers2.setData(pos=[])
            return

        matched_pairs = self.astrometry_solution_info.get('matched_pairs', [])
        quad_stars = self.astrometry_solution_info.get('quad_stars', [])

        # Update matched star markers (catalog positions of matched stars)
        if matched_pairs:
            x_matched = [p['catalog_x'] for p in matched_pairs]
            y_matched = [p['catalog_y'] for p in matched_pairs]
            self.astrometry_matched_markers.setData(x=x_matched, y=y_matched)
            self.astrometry_matched_markers2.setData(x=x_matched, y=y_matched)
        else:
            self.astrometry_matched_markers.setData(pos=[])
            self.astrometry_matched_markers2.setData(pos=[])

        # Update quad star markers
        if quad_stars:
            x_quad = [s['x_pix'] for s in quad_stars]
            y_quad = [s['y_pix'] for s in quad_stars]
            self.astrometry_quad_markers.setData(x=x_quad, y=y_quad)
            self.astrometry_quad_markers2.setData(x=x_quad, y=y_quad)
        else:
            self.astrometry_quad_markers.setData(pos=[])
            self.astrometry_quad_markers2.setData(pos=[])

    def toggleSatelliteTracks(self):
        """ Toggle whether to show satellite tracks """

        if not SKYFIELD_AVAILABLE:
            print("Skyfield not available - cannot show satellite tracks.")
            return

        self.show_sattracks = not self.show_sattracks
        print(f"Satellite tracks: {self.show_sattracks}")

        if self.show_sattracks:
            self.loadSatelliteTracks()
        else:
            # Will clear if self.show_sattracks is False
            self.drawSatelliteTracks()

    def toggleShowPicks(self):
        """ Toggle whether to show the picks for manualreduction """

        if self.pick_marker.isVisible():
            self.pick_marker.hide()
            self.pick_marker2.hide()
        else:
            self.pick_marker.show()
            self.pick_marker2.show()

    def toggleShowGreatCircle(self):
        """ Toggle the visibility of the great circle line. """
        
        if self.great_circle_line.isVisible():
            self.great_circle_line.hide()
        else:
            self.great_circle_line.show()


    def toggleShowRegion(self):
        """ Toggle whether to show the photometry region for manualreduction """
        if self.region.isVisible():
            self.region.hide()
            if hasattr(self, "region_zoom"):
                self.region_zoom.hide()
        else:
            self.region.show()
            if hasattr(self, "region_zoom"):
                self.region_zoom.show()

    def toggleDistortion(self):
        """ Toggle whether to show the distortion lines"""
        self.draw_distortion = not self.draw_distortion

        if self.draw_distortion:
            self.distortion_lines.show()
            self.updateDistortion()
        else:
            self.distortion_lines.hide()


    def toggleMeasGroundPoints(self):
        """ Toggle measuring points on the ground, vs on the sky. """
        self.meas_ground_points = not self.meas_ground_points

        self.updateMeasurementRefractionCorrection()


    def toggleInvertColours(self):
        self.img.invert()
        self.img_zoom.invert()

    def toggleAutoPan(self):

        self.img.autopan()
        self.autopan_mode = not self.autopan_mode


    def toggleSingleClickPhotometry(self):
        self.single_click_photometry = not self.single_click_photometry


    def updateMeasurementRefractionCorrection(self):

        # If the refraction is disabled and the group points are not measured, then correct the measured
        #   points on the sky for refraction (as it is not taken into account)
        # WARNING: This should not be used if the distortion model itself compensates for the refraction 
        #   (e.g. the polynomial model)
        self.platepar.measurement_apparent_to_true_refraction = (not self.platepar.refraction) \
            and (not self.meas_ground_points)


    def computeCentreRADec(self):
        """ Compute RA and Dec of the FOV centre in degrees. """

        # The the time of the image
        img_time = self.img_handle.currentTime()

        # Convert the FOV centre to RA/Dec
        _, ra_centre, dec_centre, _ = xyToRaDecPP([img_time], [self.platepar.X_res/2],
                                                  [self.platepar.Y_res/2], [1], self.platepar,
                                                  extinction_correction=False)

        ra_centre = ra_centre[0]
        dec_centre = dec_centre[0]

        return ra_centre, dec_centre


    def filterCatalogStarsByMask(self, catalog_x, catalog_y, catalog_stars=None):
        """Filter out catalog stars that fall behind the mask.

        Arguments:
            catalog_x: [ndarray] X coordinates of catalog stars on the image.
            catalog_y: [ndarray] Y coordinates of catalog stars on the image.
            catalog_stars: [ndarray] Optional catalog star data (ra, dec, mag) to filter.
                If None, only returns the mask.

        Returns:
            If catalog_stars is provided:
                filtered_catalog_stars: [ndarray] Catalog stars not behind the mask.
                not_masked: [ndarray] Boolean mask of stars not behind the mask.
            If catalog_stars is None:
                not_masked: [ndarray] Boolean mask of stars not behind the mask.
        """
        # If no mask, return all stars
        if self.mask is None or not hasattr(self.mask, 'img'):
            not_masked = np.ones(len(catalog_x), dtype=bool)
            if catalog_stars is not None:
                return catalog_stars, not_masked
            return not_masked

        # Check mask dimensions match image dimensions
        if self.mask.img.shape[0] != self.platepar.Y_res or \
           self.mask.img.shape[1] != self.platepar.X_res:
            not_masked = np.ones(len(catalog_x), dtype=bool)
            if catalog_stars is not None:
                return catalog_stars, not_masked
            return not_masked

        # Vectorized mask check - clip coordinates to valid range
        x_int = np.clip(catalog_x.astype(int), 0, self.mask.img.shape[1] - 1)
        y_int = np.clip(catalog_y.astype(int), 0, self.mask.img.shape[0] - 1)
        not_masked = self.mask.img[y_int, x_int] != 0

        if catalog_stars is not None:
            return catalog_stars[not_masked], not_masked
        return not_masked


    def filterCatalogStarsInsideFOV(self, catalog_stars, remove_under_horizon=True, sort_declination=False,
                                      lim_mag=None):
        """ Take only catalogs stars which are inside the FOV.

        Arguments:
            catalog_stars: [ndarray] 2D array where entries are (ra, dec, mag). Note that the array needs
            to be sorted by descending declination!

        Keyword arguments:
            remove_under_horizon: [bool] Remove stars below the horizon (-5 deg below).
            sort_declination: [bool] Sort the stars by descending declination. Only needs to be done for geo
                points.
            lim_mag: [float] Limiting magnitude for filtering. If None, uses self.cat_lim_mag.
        """

        if sort_declination:
            
            # Sort by descending declination (needed for fast filtering)
            dec_sorted_ind = np.argsort(catalog_stars[:, 1])[::-1]
            catalog_stars = catalog_stars[dec_sorted_ind]


        # Get RA/Dec of the FOV centre
        ra_centre, dec_centre = self.computeCentreRADec()

        # Calculate the FOV radius in degrees
        fov_radius = getFOVSelectionRadius(self.platepar)

        # Compute the current Julian date
        jd = date2JD(*self.img_handle.currentTime())

        # Take only those stars which are inside the FOV
        # Use passed lim_mag if provided, otherwise fall back to self.cat_lim_mag
        effective_lim_mag = lim_mag if lim_mag is not None else self.cat_lim_mag
        filtered_indices, filtered_catalog_stars = subsetCatalog(catalog_stars, ra_centre, dec_centre, \
            jd, self.platepar.lat, self.platepar.lon, fov_radius, effective_lim_mag, \
            remove_under_horizon=remove_under_horizon)

        filtered_catalog_stars = np.array(filtered_catalog_stars)


        # Return original indexing if it was sorted by declination
        if sort_declination and len(filtered_indices):

            # Restore original indexing
            filtered_indices = dec_sorted_ind[filtered_indices]


        return filtered_indices, filtered_catalog_stars


    def _restorePlateparInPlace(self, platepar_obj, saved_platepar):
        """ Put the values of a saved platepar copy back into the given platepar object and make it the
            current platepar. Keeping the same object keeps external references (such as the Fit Parameters
            stash and the distortion dialog) valid.

        Arguments:
            platepar_obj: [Platepar] The platepar object to restore into.
            saved_platepar: [Platepar] Deep copy with the values to restore.
        """

        platepar_obj.__dict__.clear()
        platepar_obj.__dict__.update(saved_platepar.__dict__)
        self.platepar = platepar_obj


    @staticmethod
    def _plateparHasDistortion(platepar):
        """ Check whether a platepar has any non-zero distortion terms beyond its centre/offset slots.

        Arguments:
            platepar: [Platepar] The platepar to inspect.

        Return:
            [bool] True if any fitted distortion term is non-zero.
        """

        if platepar.distortion_type.startswith("radial"):
            coeffs = platepar.extractRadialCoeffs(platepar.x_poly_fwd)
            if coeffs is None:
                return False
            return any(coeffs.get(k, 0.0) != 0.0 for k in (
                'xy', 'a1', 'a2', 'k1', 'k2', 'k3', 'k4', 'p1', 'p2', 'p3', 'p4'
            ))

        return any(
            np.any(np.asarray(getattr(platepar, name))[1:] != 0.0)
            for name in ('x_poly_fwd', 'y_poly_fwd')
        )


    def tryQuickAlignment(self, pointing_only=False):
        """ Try to align platepar using existing pointing as starting point.

        Uses alignPlatepar() to refine pointing, then checks if the fit is good enough
        by counting matched stars. If successful, performs NN-based astrometry fit.
        If any step fails, the platepar, fit flags and catalog LM are restored to their
        state before the call and False is returned so the caller can fall back to
        astrometry.net.

        Arguments:
            pointing_only: [bool] If True, skip NN RANSAC distortion fitting and only refine
                pointing. Uses simple proximity matching instead. Preserves existing distortion.

        Returns:
            success: [bool] True if quick alignment succeeded and we can skip astrometry.net
        """

        # Snapshot everything a failed attempt could change (the fit forces its own distortion model
        #   and flags on the platepar before it knows whether it will succeed)
        platepar_obj = self.platepar
        saved_platepar = copy.deepcopy(self.platepar)
        saved_fit_only_pointing = self.fit_only_pointing
        saved_cat_lim_mag = self.cat_lim_mag

        success = False
        try:
            success = self._runQuickAlignment(pointing_only=pointing_only)
        finally:
            # Put the user's platepar and settings back after a failure or error, into the same object
            #   so references held by the Fit Parameters stash and distortion dialog stay valid
            if not success:
                self._restorePlateparInPlace(platepar_obj, saved_platepar)
                self.fit_only_pointing = saved_fit_only_pointing

                if self.cat_lim_mag != saved_cat_lim_mag:
                    self.cat_lim_mag = saved_cat_lim_mag
                    self.catalog_stars = self.loadCatalogStars(self.cat_lim_mag)

        return success


    def _runQuickAlignment(self, pointing_only=False):
        """ Run the quick alignment steps for tryQuickAlignment, which restores the state on failure.

        Keyword arguments:
            pointing_only: [bool] See tryQuickAlignment.

        Return:
            success: [bool] True if the quick alignment succeeded.
        """
        print()
        print("Trying quick alignment with existing platepar...")
        self.status_bar.showMessage("Trying quick alignment...")
        QtWidgets.QApplication.processEvents()

        detected_stars = self.getDetectedStars()
        if detected_stars is None:
            print("  No detected stars available - falling back to astrometry.net")
            return False

        if len(detected_stars) < 10:
            print("  Less than 10 detected stars - falling back to astrometry.net")
            return False

        # Get detected star coordinates (note: calstars format is [y, x, ...])
        # CALSTARS format: Y(0) X(1) IntensSum(2) Ampltd(3) FWHM(4) BgLvl(5) SNR(6) NSatPx(7)
        det_y = detected_stars[:, 0]
        det_x = detected_stars[:, 1]
        # Use index 2 (IntensSum/integrated intensity) not index 3 (Ampltd/peak amplitude)
        det_intens = detected_stars[:, 2] if detected_stars.shape[1] > 2 else np.ones(len(det_x))
        det_fwhm = detected_stars[:, 4] if detected_stars.shape[1] > 4 else np.zeros(len(det_x))
        det_snr = detected_stars[:, 6] if detected_stars.shape[1] > 6 else np.ones(len(det_x))
        det_saturated = detected_stars[:, 7] if detected_stars.shape[1] > 7 else np.zeros(len(det_x))

        # Get time for the current frame
        calstars_time = list(self.img_handle.currentTime())

        # Compute JD
        jd = date2JD(*calstars_time)

        # Try alignPlatepar to refine pointing
        # Pass full CALSTARS data so alignPlatepar can infer catalog LM from intensities

        # Callback to update display when catalog LM changes during balancing
        def lm_callback(lim_mag, n_catalog, n_detected, ratio):
            # Update catalog LM and reload catalog
            self.cat_lim_mag = lim_mag
            self.catalog_stars = self.loadCatalogStars(lim_mag)

            # Update status bar
            self.status_bar.showMessage("Balancing LM={:.1f}: {} catalog, {} detected, ratio={:.2f}".format(
                lim_mag, n_catalog, n_detected, ratio))

            # Redraw catalog stars
            self.updateStars(only_update_catalog=True)
            QtWidgets.QApplication.processEvents()

        try:
            pp_aligned, inferred_lm = alignPlatepar(self.config, self.platepar, calstars_time,
                                                     detected_stars, lm_callback=lm_callback)
        except Exception as e:
            print("  alignPlatepar failed: {} - falling back to astrometry.net".format(str(e)))
            return False

        # Check if alignPlatepar returned the original platepar (same object = fit failed)
        if pp_aligned is self.platepar:
            print("  alignPlatepar did not converge - falling back to astrometry.net")
            return False

        # alignPlatepar succeeded - proceed to full NN fit
        print("  alignPlatepar succeeded: RA={:.2f} Dec={:.2f}".format(
            pp_aligned.RA_d, pp_aligned.dec_d))
        self.platepar = pp_aligned

        # Use the inferred LM from calibrated photometry for subsequent fitting
        if inferred_lm != self.cat_lim_mag:
            print("  Using inferred catalog LM={:.1f} (was {:.1f})".format(inferred_lm, self.cat_lim_mag))
            self.cat_lim_mag = inferred_lm
            self.catalog_stars = self.loadCatalogStars(inferred_lm)

        # Update JD and hour angle
        self.platepar.JD = jd
        self.platepar.Ho = JD2HourAngle(jd)

        # Save user's settings for final fit
        user_distortion_type = self.platepar.distortion_type
        user_equal_aspect = self.platepar.equal_aspect
        user_asymmetry_corr = self.platepar.asymmetry_corr
        user_decentering_corr = self.platepar.decentering_corr
        user_force_distortion_centre = self.platepar.force_distortion_centre
        user_refraction = self.platepar.refraction
        user_fit_only_pointing = self.fit_only_pointing

        # Filter catalog stars to those in FOV (prevents back-projection issues)
        _, catalog_stars_fov = self.filterCatalogStarsInsideFOV(self.catalog_stars)

        # Project FOV-filtered catalog to image coordinates
        catalog_x, catalog_y, _ = getCatalogStarsImagePositions(
            catalog_stars_fov, jd, self.platepar)

        # Filter by image bounds
        in_image = (catalog_x >= 0) & (catalog_x < self.platepar.X_res) & \
                   (catalog_y >= 0) & (catalog_y < self.platepar.Y_res)
        catalog_stars_filtered = catalog_stars_fov[in_image]
        catalog_x_filtered = catalog_x[in_image]
        catalog_y_filtered = catalog_y[in_image]

        # Then filter by mask
        catalog_stars_filtered, _ = self.filterCatalogStarsByMask(
            catalog_x_filtered, catalog_y_filtered, catalog_stars_filtered)

        # Cap the catalog fed to NN matching to the brightest stars. Guards against a mis-inferred
        #   over-deep catalog LM (e.g. a wide FOV at LM 10 -> 100k+ stars) bogging down the fit. The
        #   detected stars are the brightest in the image, so the brightest catalog stars are the
        #   matchable ones; cause-agnostic (works regardless of why the LM came out deep).
        nn_catalog_cap = 8000
        if len(catalog_stars_filtered) > nn_catalog_cap:
            print("  Capping catalog from {:d} to brightest {:d} stars for NN fit".format(
                len(catalog_stars_filtered), nn_catalog_cap))
            brightest_idx = np.argsort(catalog_stars_filtered[:, 2])[:nn_catalog_cap]
            catalog_stars_filtered = catalog_stars_filtered[brightest_idx]

        if pointing_only:
            # --- Pointing-only mode: use recalibrateFF (same as night processing) ---
            print()
            print("Recalibrating pointing (same path as night processing)...")
            self.status_bar.showMessage("Recalibrating pointing...")
            QtWidgets.QApplication.processEvents()

            # Build star_dict_ff in the format recalibrateFF expects: {jd: calstars_array}
            star_dict_ff = {jd: detected_stars}

            # Run recalibrateFF — fits pointing + scale via Nelder-Mead, preserves distortion.
            # Disable the star coverage gate - it guards the unattended nightly pipeline against
            # chaining bad fits forward, but here the fit is user-triggered and visually inspected
            result, min_match_radius = recalibrateFF(
                self.config, self.platepar, jd, star_dict_ff, self.catalog_stars,
                ignore_distance_threshold=True, min_match_fraction=0.0
            )

            if result is None:
                print("  recalibrateFF failed")
                return False

            self.platepar = result
            print("  recalibrateFF succeeded (min match radius: {:.1f} px)".format(
                min_match_radius))

            # Populate paired_stars for GUI display by projecting catalog and matching
            cat_x_proj, cat_y_proj, _ = getCatalogStarsImagePositions(
                catalog_stars_filtered, jd, self.platepar)

            self.paired_stars = PairedStars()
            matched_cat = set()
            for i in range(len(det_x)):
                distances = np.sqrt((cat_x_proj - det_x[i])**2 + (cat_y_proj - det_y[i])**2)
                closest_idx = np.argmin(distances)
                if distances[closest_idx] < min_match_radius and closest_idx not in matched_cat:
                    matched_cat.add(closest_idx)
                    cat_star = catalog_stars_filtered[closest_idx]
                    # The intensity is the detected star's (the extractor's), with the current star fit settings
                    sky_obj = self.tagDetectedStarPair(CatalogStar(cat_star[0], cat_star[1], cat_star[2]))
                    self.paired_stars.addPair(
                        det_x[i], det_y[i], det_fwhm[i], det_intens[i], sky_obj,
                        snr=det_snr[i], saturated=det_saturated[i] > 0
                    )

            print("  Matched {} star pairs for display".format(len(self.paired_stars)))

            # Reset photometry fit residuals
            self.photom_fit_resids = None

            self.status_bar.showMessage(
                "Auto pointing complete: {} stars".format(len(self.paired_stars)))

            return True

        else:
            # --- Full mode: NN RANSAC fit with distortion ---

            # Use standard fitting settings for NN fit, but KEEP existing distortion params
            # The aligned platepar from alignPlatepar() has good pointing AND distortion coefficients
            # Setting reset_params=True would zero out distortion and cause RANSAC to diverge
            # IMPORTANT: Use remapCoeffsForFlagChange() when changing flags that affect coefficient structure
            self.platepar.refraction = True
            self.platepar.remapCoeffsForFlagChange('equal_aspect', True)
            self.platepar.remapCoeffsForFlagChange('asymmetry_corr', False)
            self.platepar.remapCoeffsForFlagChange('decentering_corr', False)
            self.platepar.remapCoeffsForFlagChange('force_distortion_centre', False)
            self.platepar.setDistortionType("radial5-odd", reset_params=False)

            # Prepare detected stars array for NN fit
            img_stars_arr = np.column_stack([det_x, det_y, det_intens])

            # Perform full NN-based fit
            print()
            print("NN-based fitting...")
            print("  Starting from: RA={:.2f} Dec={:.2f} Scale={:.3f} arcmin/px".format(
                self.platepar.RA_d, self.platepar.dec_d, 60/self.platepar.F_scale))
            print("  Catalog stars (mask filtered): {:d}".format(len(catalog_stars_filtered)))
            self.status_bar.showMessage("Fitting astrometry...")
            QtWidgets.QApplication.processEvents()

            try:
                # Load tuned catalog if available for final fitting stages
                tuned_catalog = None
                if getattr(self, 'catalog_lm_tuned', False) and hasattr(self, 'tuned_cat_lim_mag'):
                    tuned_catalog = self.readCatalogStars(self.tuned_cat_lim_mag)

                # Callback to update display at each RANSAC iteration (visual debugging)
                def iteration_callback(iteration, pp_iter, outlier_mask, rmsd_arcmin):
                    # pp_iter is a complete deepcopy with correct distortion_type, poly coeffs,
                    # and pointing. Swap the entire platepar pointer instead of copying attributes
                    # piecemeal (which missed distortion_type, y_poly, poly_length — causing the
                    # display to use wrong-length coefficients with the wrong distortion model).
                    saved_pp = self.platepar
                    self.platepar = pp_iter

                    # Update status bar with LM and iteration info
                    n_outliers = np.sum(outlier_mask) if outlier_mask is not None else 0
                    self.status_bar.showMessage("LM={:.1f} | RANSAC iter {}: RMSD={:.1f}', {} outliers".format(
                        self.cat_lim_mag, iteration, rmsd_arcmin, n_outliers))

                    # Redraw catalog stars and distortion center with updated platepar
                    self.updateStars(only_update_catalog=True)
                    self.updateDistortionCenterMarker()
                    QtWidgets.QApplication.processEvents()

                    # Restore original platepar so optimizer isn't corrupted
                    self.platepar = saved_pp

                ransac_result = self.platepar.fitAstrometry(
                    jd, img_stars_arr, catalog_stars_filtered,
                    first_platepar_fit=True,
                    use_nn_cost=True,
                    final_catalog_stars=tuned_catalog,
                    iteration_callback=iteration_callback,
                    fit_by='SkyFit2 auto'
                )
                print("  NN fit complete: RA={:.2f} Dec={:.2f} Scale={:.3f} arcmin/px".format(
                    self.platepar.RA_d, self.platepar.dec_d, 60/self.platepar.F_scale))
            except Exception as e:
                print("  NN fit failed: {} - falling back to astrometry.net".format(str(e)))
                return False

            # fitAstrometry returns None when it rejects the NN fit (too few stars, no RANSAC fit, RMSD
            #   too large); that is a failure, not a successful alignment with zero stars
            if ransac_result is None:
                print("  NN fit rejected - falling back to astrometry.net")
                return False

            # Populate paired_stars directly from RANSAC matched pairs
            self.paired_stars = PairedStars()

            if ransac_result is not None:
                img_stars_matched, catalog_matched = ransac_result
                for i in range(len(img_stars_matched)):
                    img_x, img_y, img_intens = img_stars_matched[i]
                    cat_star = catalog_matched[i]
                    # The intensity is the detected star's (the extractor's), with the current star fit settings
                    sky_obj = self.tagDetectedStarPair(CatalogStar(cat_star[0], cat_star[1], cat_star[2]))

                    # Look up FWHM, SNR, and saturation from detected stars
                    fwhm, snr, saturated = 2.5, 1.0, False
                    if len(det_x) > 0:
                        distances = np.sqrt((det_x - img_x)**2 + (det_y - img_y)**2)
                        closest_idx = np.argmin(distances)
                        if distances[closest_idx] < 3.0:  # Within 3 pixels
                            fwhm = det_fwhm[closest_idx]
                            snr = det_snr[closest_idx]
                            saturated = det_saturated[closest_idx] > 0

                    self.paired_stars.addPair(
                        img_x, img_y,
                        fwhm,
                        img_intens,
                        sky_obj,
                        snr=snr,
                        saturated=saturated
                    )

            print("  Matched {} star pairs".format(len(self.paired_stars)))

        # Restore user's distortion settings for final refinement fit
        # Use remapCoeffsForFlagChange to properly handle coefficient structure changes
        self.platepar.remapCoeffsForFlagChange('equal_aspect', user_equal_aspect)
        self.platepar.remapCoeffsForFlagChange('asymmetry_corr', user_asymmetry_corr)
        self.platepar.remapCoeffsForFlagChange('decentering_corr', user_decentering_corr)
        self.platepar.remapCoeffsForFlagChange('force_distortion_centre', user_force_distortion_centre)
        self.platepar.refraction = user_refraction
        self.fit_only_pointing = user_fit_only_pointing
        # Now set distortion type which will adjust poly_length and pad coefficients
        # Use reset_params=False to preserve the fitted coefficients, just add zeros for new terms
        self.platepar.setDistortionType(user_distortion_type, reset_params=False)

        # Filter photometric outliers before final fit
        if len(self.paired_stars) >= 15:
            removed = self.filterPhotometricOutliers(sigma_threshold=2.5)
            if removed > 0:
                print("Pairs after photometric filtering: {}".format(len(self.paired_stars)))

        # Filter blended stars before final fit
        if len(self.paired_stars) >= 15:
            removed = self.filterBlendedStars(fwhm_mult=2.0, mag_margin=0.3)
            if removed > 0:
                print("Pairs after blend filtering: {}".format(len(self.paired_stars)))

        # Do a final fit with user's distortion settings. The Occam-Bayes lens needs fewer stars
        if len(self.paired_stars) >= (self.getMinFitStars() if self.occam_lens else 10):
            if pointing_only:
                print("Final pointing-only fit...")
                self.fit_only_pointing = True
            else:
                print("Final refinement with user settings (distortion={})...".format(user_distortion_type))
            self.fitPickedStars()

            # Sigma-clip gross positional mispairs that survived NN/RANSAC (a detection matched to a
            #   wrong/duplicate catalog star inflates the RMSD), then refit once on the clean set.
            removed = self.filterPositionalOutliers(sigma_threshold=3.0, abs_floor_px=3.0)
            if removed > 0:
                print("Pairs after positional filtering: {}".format(len(self.paired_stars)))
                self.fitPickedStars()

        # Restore fit_only_pointing after pointing-only fit
        self.fit_only_pointing = user_fit_only_pointing

        # Reset photometry fit residuals
        self.photom_fit_resids = None

        # The Occam-Bayes lens has already said how uncertain it is, or why the stars do not give one
        if (not self.occam_lens) or (len(self.paired_stars) < self.getMinFitStars()):
            self.status_bar.showMessage("Quick alignment complete: {} stars".format(len(self.paired_stars)))

        return True


    def testQuickAlignWithConfigMagLimit(self):
        """ Test quick align using config.catalog_mag_limit (simulates CheckFit/ApplyRecalibrate).

        This is a diagnostic tool to test how NNalign performs with the same catalog
        that CheckFit and ApplyRecalibrate would use.
        """

        print(flush=True)
        print("=" * 70, flush=True)
        print("TEST: Quick align with config.catalog_mag_limit = {:.1f}".format(
            self.config.catalog_mag_limit), flush=True)
        print("      (Current SkyFit2 cat_lim_mag = {:.1f})".format(self.cat_lim_mag), flush=True)
        print("=" * 70, flush=True)

        # Store original platepar values to verify it's not modified
        orig_ra = self.platepar.RA_d
        orig_dec = self.platepar.dec_d
        orig_rot = self.platepar.pos_angle_ref
        print("  BEFORE: RA={:.4f} Dec={:.4f} Rot={:.4f}".format(orig_ra, orig_dec, orig_rot), flush=True)

        # Get detected stars from current image (same as tryQuickAlignment)
        detected_stars = self.getDetectedStars()

        if detected_stars is None or len(detected_stars) < 5:
            print("  Not enough detected stars ({})".format(
                0 if detected_stars is None else len(detected_stars)), flush=True)
            return

        # Get the time of the current image, the same as tryQuickAlignment (the time of the image, not the time of
        #   the first frame of the chunk)
        calstars_time = list(self.img_handle.currentTime())

        print("  Detected stars: {}".format(len(detected_stars)), flush=True)
        print("  Image time: {}-{:02d}-{:02d} {:02d}:{:02d}:{:02d}".format(*calstars_time[:6]), flush=True)
        sys.stdout.flush()

        # Call alignPlatepar (same as CheckFit/ApplyRecalibrate would)
        # Pass full CALSTARS data so alignPlatepar can infer catalog LM from intensities
        print("  Calling alignPlatepar()...", flush=True)
        sys.stdout.flush()

        # Callback to update display when catalog LM changes during balancing
        def lm_callback(lim_mag, n_catalog, n_detected, ratio):
            # Update catalog LM and reload catalog
            self.cat_lim_mag = lim_mag
            self.catalog_stars = self.loadCatalogStars(lim_mag)

            # Update status bar
            self.status_bar.showMessage("Balancing LM={:.1f}: {} catalog, {} detected, ratio={:.2f}".format(
                lim_mag, n_catalog, n_detected, ratio))

            # Redraw catalog stars
            self.updateStars(only_update_catalog=True)
            QtWidgets.QApplication.processEvents()

        try:
            pp_aligned, inferred_lm = alignPlatepar(self.config, self.platepar, calstars_time,
                                                     detected_stars, lm_callback=lm_callback)
        except Exception as e:
            print("  alignPlatepar FAILED: {}".format(str(e)), flush=True)
            traceback.print_exc()
            return

        # Check if original platepar was modified (it shouldn't be!)
        if self.platepar.RA_d != orig_ra or self.platepar.dec_d != orig_dec:
            print("  WARNING: Original platepar was MODIFIED! This is a bug!", flush=True)
            print("    RA: {:.4f} -> {:.4f}".format(orig_ra, self.platepar.RA_d), flush=True)
            print("    Dec: {:.4f} -> {:.4f}".format(orig_dec, self.platepar.dec_d), flush=True)

        # Check if platepar changed
        if pp_aligned is self.platepar:
            print("  alignPlatepar returned ORIGINAL platepar (fit failed or drift exceeded)", flush=True)
            return

        # Report results
        print("  alignPlatepar result:", flush=True)
        print("    RA:  {:.4f} -> {:.4f} deg (delta: {:.4f})".format(
            orig_ra, pp_aligned.RA_d, pp_aligned.RA_d - orig_ra), flush=True)
        print("    Dec: {:.4f} -> {:.4f} deg (delta: {:.4f})".format(
            orig_dec, pp_aligned.dec_d, pp_aligned.dec_d - orig_dec), flush=True)
        print("    Rot: {:.4f} -> {:.4f} deg (delta: {:.4f})".format(
            orig_rot, pp_aligned.pos_angle_ref,
            pp_aligned.pos_angle_ref - orig_rot), flush=True)

        # Apply the aligned platepar to see the result visually
        self.platepar.RA_d = pp_aligned.RA_d
        self.platepar.dec_d = pp_aligned.dec_d
        self.platepar.pos_angle_ref = pp_aligned.pos_angle_ref
        self.platepar.F_scale = pp_aligned.F_scale
        self.platepar.JD = pp_aligned.JD
        self.platepar.Ho = pp_aligned.Ho
        self.platepar.rotation_from_horiz = rotationWrtHorizon(self.platepar)
        self.platepar.updateRefAltAz()

        # Record the pointing fit of the alignment
        self.platepar.recordFit(pointing=True, fit_by='SkyFit2 align')

        # Update display
        self.updateStars()
        self.updateLeftLabels()
        self.updateDistortion()
        self.tab.param_manager.updatePlatepar()

        print("  APPLIED aligned platepar to display", flush=True)
        print("=" * 70, flush=True)
        print(flush=True)
        sys.stdout.flush()


    def findBestFrame(self):
        """ Find the frame with the best star distribution for calibration.

        Uses the CALSTARS data to score each frame based on spatial distribution
        of detected stars. Navigates to the best frame.
        """
        # Check if we have CALSTARS data
        has_calstars = hasattr(self, 'calstars') and self.calstars and len(self.calstars) > 0
        has_overrides = (hasattr(self, 'star_detection_override_data')
                         and self.star_detection_override_data)

        if not has_calstars and not has_overrides:
            QtWidgets.QMessageBox.warning(
                self, "No CALSTARS Data",
                "No CALSTARS data available. Run star detection first."
            )
            return

        # Check if we have a multi-image handle with ff_list
        if not hasattr(self.img_handle, 'ff_list'):
            QtWidgets.QMessageBox.warning(
                self, "Single Image",
                "This feature requires multiple images (FF files)."
            )
            return

        self.status_bar.showMessage("Finding best frame...")
        QtWidgets.QApplication.processEvents()

        # Get image dimensions from config
        img_width = self.config.width
        img_height = self.config.height

        # Merge star data: start with original CALSTARS, override per-image where re-detected data exists with
        #   the S/N on the scale of the CALSTARS (re-detections of states saved before the S/N against the sky
        #   have the S/N of the CCD equation, and their images keep the CALSTARS stars here)
        merged_calstars = dict(self.calstars) if has_calstars else {}
        redetected = set()
        if has_overrides:
            calstars_version = self.calstarsSNRVersion()
            for ff_name, star_data in self.star_detection_override_data.items():
                if self.star_detection_override_snr_version.get(ff_name, 1) == calstars_version:
                    merged_calstars[ff_name] = star_data
                    redetected.add(ff_name)

        # Apply the corrections of the user, so a frame is chosen by the stars which the fit will use. The marked stars
        #   are taken as measured with the settings of the detections of the image
        for ff_name in set(self.star_detection_marked) | set(self.star_detection_removed):
            star_data = np.array(merged_calstars[ff_name]) if ff_name in merged_calstars else None
            if ff_name in redetected:
                settings = self.redetectedStarFitSettings(ff_name)
            else:
                settings = self.calstarsStarFitSettings()
            star_data, _ = self.correctDetectedStars(ff_name, star_data, self.markedStars(ff_name, settings))
            if star_data is not None:
                merged_calstars[ff_name] = star_data

        # Build set of available image filenames (basenames only), excluding placeholders
        available_images = set()
        for ff_path in self.img_handle.ff_list:
            basename = os.path.basename(ff_path)
            # Skip placeholder images
            if "_placeholder" not in basename:
                available_images.add(basename)

        # Find the best frame from all merged data
        best_ff, best_score, all_scores = selectBestFrame(
            merged_calstars, img_width, img_height, verbose=False, snr_full=self.calstarsSNRScoreFull()
        )

        if best_ff is None:
            QtWidgets.QMessageBox.warning(
                self, "No Best Frame Found",
                "Could not determine the best frame from CALSTARS data."
            )
            self.status_bar.showMessage("Best frame search failed")
            return

        # Check if best frame is available in the image list
        best_ff_available = best_ff in available_images

        # Find best frame among only available images
        calstars_available = {k: v for k, v in merged_calstars.items() if k in available_images}

        if len(calstars_available) == 0:
            QtWidgets.QMessageBox.warning(
                self, "No Matching Frames",
                "None of the CALSTARS frames match the available images."
            )
            self.status_bar.showMessage("No matching frames")
            return

        best_available_ff, best_available_score, _ = selectBestFrame(
            calstars_available, img_width, img_height, verbose=False, snr_full=self.calstarsSNRScoreFull()
        )

        # Determine which frame to use
        selected_ff = None
        selected_score = None

        if best_available_ff is not None:
            msg_box = QtWidgets.QMessageBox(self)
            msg_box.setWindowTitle("Best Frame for Calibration")

            # Get star counts for display
            n_stars_best = len(merged_calstars.get(best_ff, []))
            n_stars_available = len(merged_calstars.get(best_available_ff, []))

            msg_box.setText(
                "Select how to use the best frame for calibration:\n\n"
                "  \u2022 Auto Fit: calibrate using the star data\n"
                "    (a placeholder will be shown if no image is available)\n"
                "  \u2022 Go to Best Image: navigate to the best available image"
            )
            msg_box.setInformativeText(
                f"Best frame:       {best_ff}  ({n_stars_best} stars)\n"
                f"Best with image:  {best_available_ff}  ({n_stars_available} stars)"
            )

            # Without the image of the best frame, the fit runs on a generated placeholder image
            auto_fit_label = "Auto Fit" if best_ff_available else "Auto Fit on placeholder image"
            auto_fit_btn = msg_box.addButton(auto_fit_label, QtWidgets.QMessageBox.ButtonRole.ActionRole)
            navigate_btn = msg_box.addButton("Go to Best Image", QtWidgets.QMessageBox.ButtonRole.ActionRole)
            msg_box.addButton(QtWidgets.QMessageBox.StandardButton.Cancel)

            msg_box.setDefaultButton(auto_fit_btn)
            msg_box.exec()

            clicked = msg_box.clickedButton()

            if clicked == auto_fit_btn:
                if best_ff in available_images:
                    # Image on disk - navigate to it and use the standard auto-fit
                    # (which tries quick alignment with the existing platepar first)
                    target_index = None
                    for i, ff_path in enumerate(self.img_handle.ff_list):
                        if os.path.basename(ff_path) == best_ff:
                            target_index = i
                            break

                    if target_index is not None:
                        current_index = self.img_handle.current_ff_index
                        delta = target_index - current_index
                        if delta != 0:
                            self.nextImg(n=delta)

                    self.autoFitAstrometryNet()

                else:
                    # Image not on disk - create placeholder, navigate to it, then fit
                    height, width = self.config.height, self.config.width
                    placeholder = np.full((height, width), 24, dtype=np.uint8)

                    stripe_width = 40
                    stripe_spacing = 80
                    for i in range(-(height + width), height + width, stripe_spacing):
                        for offset in range(stripe_width):
                            y_coords = np.arange(height)
                            x_coords = i + y_coords + offset
                            valid = (x_coords >= 0) & (x_coords < width)
                            placeholder[y_coords[valid], x_coords[valid]] = 40

                    # The placeholder is named after the best FF file, so the image handle takes the frame
                    #   time from its name. It only exists in memory: a file in the data folder would be left
                    #   behind and taken for an image by other tools
                    base_name = os.path.splitext(best_ff)[0]
                    placeholder_name = f"{base_name}_placeholder.png"

                    # Carry the detected stars, the re-detected ones and the corrections of the user over to the
                    #   placeholder image, so getDetectedStars treats it as it does the best frame
                    star_sources = [self.calstars, self.star_detection_marked, self.star_detection_removed,
                        self.star_detection_marked_data]
                    if has_overrides:
                        star_sources += [self.star_detection_override_data, self.star_detection_override_settings,
                            self.star_detection_override_snr_version]

                    for stars in star_sources:
                        if best_ff in stars:
                            stars[placeholder_name] = stars[best_ff]

                    # Add the placeholder to the image list and navigate to it
                    target_index = self.img_handle.addMemoryFF(placeholder_name,
                                                               ffStructFromImage(placeholder))
                    print(f"Created placeholder image: {placeholder_name}")

                    delta = target_index - self.img_handle.current_ff_index
                    if delta != 0:
                        self.nextImg(n=delta)

                    # Use the same auto-fit path as the fit parameters panel
                    self.autoFitAstrometryNet()

                return

            elif clicked == navigate_btn:
                if best_ff_available:
                    selected_ff = best_ff
                    selected_score = best_score
                else:
                    selected_ff = best_available_ff
                    selected_score = best_available_score
            else:
                self.status_bar.showMessage("Best frame search cancelled")
                return
        else:
            QtWidgets.QMessageBox.warning(
                self, "No Valid Frame",
                "Could not find a valid frame to navigate to."
            )
            self.status_bar.showMessage("No valid frame found")
            return

        # Find the index of selected frame in ff_list
        target_index = None
        for i, ff_name in enumerate(self.img_handle.ff_list):
            if os.path.basename(ff_name) == selected_ff or ff_name == selected_ff:
                target_index = i
                break

        if target_index is None:
            # Should not happen at this point, but handle gracefully
            self.status_bar.showMessage("Error finding frame index")
            return

        # Navigate to the selected frame
        current_index = self.img_handle.current_ff_index
        delta = target_index - current_index

        if delta != 0:
            self.nextImg(n=delta)

        # Get score details for status message
        score_info = all_scores.get(selected_ff, {})
        n_stars = score_info.get('quality_details', {}).get('n_stars', 0)

        self.status_bar.showMessage(
            f"Best frame: {selected_ff} (score={selected_score:.3f}, {n_stars} stars)"
        )

        print(f"\nBest frame: {selected_ff}")
        print(f"  Score: {selected_score:.3f}")
        print(f"  Stars: {n_stars}")


    def _solveAstrometryNet(self, upload_image=False, wide_fov_search=False):
        """ Solve astrometry.net to get pointing at image center.

        Extracted from getInitialParamsAstrometryNet so it can be called independently.

        Arguments:
            upload_image: [bool] If True, upload the whole image to astrometry.net.
            wide_fov_search: [bool] If True, use a wide FOV search range (2 deg to 200 deg)
                instead of the config-based range. Used as fallback when tight search fails.

        Returns:
            solution: [tuple] (ra, dec, rot_standard, scale, fov_w, fov_h, star_data, solution_info)
                or None if solving failed.
        """

        # Show status and process events so GUI updates
        if wide_fov_search:
            self.status_bar.showMessage("Solving with astrometry.net (wide FOV search)...")
        else:
            self.status_bar.showMessage("Solving with astrometry.net...")
        QtWidgets.QApplication.processEvents()

        fail = False
        solution = None

        # Construct FOV width estimate
        if wide_fov_search:
            # Wide search range covers all common lens types (2 deg telephoto to 200 deg fisheye)
            fov_w_range = [2, max(200, 1.5*self.config.fov_w)]
        else:
            # Tight search range based on config (0.75x to 1.5x)
            fov_w_range = [0.75*self.config.fov_w, 1.5*self.config.fov_w]

        # Find and load a mask file if there is one
        mask = getMaskFile(self.dir_path, self.config)

        # Compute JD for astrometry.net matching
        jd = date2JD(*self.img_handle.currentTime())

        star_data = self.getDetectedStars()

        if (star_data is not None) and (not upload_image):

            # Make sure that there are at least 10 stars
            if len(star_data) < 10:
                print('Less than 10 stars on the image!')
                fail = True

            else:

                # Get star coordinates
                y_data = star_data[:, 0]
                x_data = star_data[:, 1]

                # Get star intensities for brightness-based matching (column 2 is IntensSum)
                input_intensities = None
                if star_data.shape[1] > 2:
                    input_intensities = star_data[:, 2]

                # Get astrometry.net solution, pass the FOV width estimate
                solution = self.runInBackground(astrometryNetSolve,
                                              x_data=x_data, y_data=y_data, fov_w_range=fov_w_range,
                                              fov_w_hint=self.config.fov_w, mask=mask,
                                              x_center=self.platepar.X_res/2, y_center=self.platepar.Y_res/2,
                                              lat=self.platepar.lat, lon=self.platepar.lon, jd=jd,
                                              input_intensities=input_intensities,
                                              verbose=True)

        else:
            fail = True

        # Try finding the solution by uploading the whole image
        if fail or upload_image:

            print("Using the whole image in astrometry.net...")
            self.status_bar.showMessage("Uploading image to astrometry.net...")
            QtWidgets.QApplication.processEvents()

            # If the image is 16bit or larger, rescale and convert it to 8 bit
            if self.img.data.itemsize*8 > 8:

                # Rescale the image to 8bit
                minv, maxv = self.tab.hist.getLevels()
                img_data = adjustLevels(self.img.data, minv, self.img.gamma, maxv)
                img_data -= np.min(img_data)
                img_data = 255*(img_data/np.max(img_data))
                img_data = img_data.astype(np.uint8)

            else:
                img_data = self.img.data

            solution = self.runInBackground(astrometryNetSolve,
                                          img=img_data.T, fov_w_range=fov_w_range,
                                          fov_w_hint=self.config.fov_w, mask=mask,
                                          lat=self.platepar.lat, lon=self.platepar.lon, jd=jd)

        if solution is None:
            # If tight FOV search failed, try wide search as fallback
            if not wide_fov_search:
                print("Tight FOV search failed, trying wide FOV search...")
                return self._solveAstrometryNet(upload_image=upload_image, wide_fov_search=True)

            print("Astrometry.net failed to find a solution")
            return None

        return solution


    def _applyPointingToOriginalPlatepar(self, original_platepar, solution):
        """ Put the platepar from before an auto fit back (distortion model, flags, scale) and apply the
            astrometry.net pointing to it.

            The solved scale is only used when the original platepar has no fitted distortion terms, as a
            fitted distortion model is calibrated together with its own scale.

        Arguments:
            original_platepar: [Platepar] Copy of the platepar from before the auto fit.
            solution: [tuple] The astrometry.net solution, as returned by _solveAstrometryNet.
        """

        self._restorePlateparInPlace(self.platepar, copy.deepcopy(original_platepar))

        if not self._plateparHasDistortion(self.platepar):
            self.platepar.F_scale = solution[3]

        self._applyAstrometryNetPointing(solution)


    def _applyAstrometryNetPointing(self, solution):
        """ Apply astrometry.net pointing to existing platepar, preserving distortion.

        Astrometry.net returns RA/Dec/rotation at the image center, but the platepar's
        RA_d/dec_d is the tangent point at the distortion center. When the distortion center
        is offset from image center, a Newton iteration corrects for the difference.

        Arguments:
            solution: [tuple] (ra, dec, rot_standard, scale, fov_w, fov_h, star_data,
                solution_info) from _solveAstrometryNet.
        """

        ra_astnet, dec_astnet, rot_standard, scale, fov_w, fov_h, star_data, solution_info = solution

        jd = date2JD(*self.img_handle.currentTime())
        calstars_time = list(self.img_handle.currentTime())

        # Set time reference and initial pointing (as if distortion center = image center)
        # Keep existing F_scale — it's calibrated with the distortion model
        self.platepar.JD = jd
        self.platepar.Ho = JD2HourAngle(jd)

        azim, alt = trueRaDec2ApparentAltAz(ra_astnet, dec_astnet, jd,
                                            self.platepar.lat, self.platepar.lon,
                                            refraction=self.platepar.refraction,
                                            refraction_scale=refractionScale(self.platepar.elev))
        self.platepar.az_centre = azim
        self.platepar.alt_centre = alt
        self.platepar.updateRefRADec(skip_rot_update=True)
        self.platepar.pos_angle_ref = rotationWrtStandardToPosAngle(self.platepar, rot_standard)

        # Newton iteration: correct for distortion center offset
        # The gnomonic projection tangent point (RA_d/dec_d) should be at the distortion center,
        # not the image center. Each iteration measures where the image center actually maps to
        # and corrects the tangent point. Converges to <2 arcsec in 3 iterations.
        for i in range(3):
            _, ra_actual, dec_actual, _ = xyToRaDecPP(
                [calstars_time], [self.platepar.X_res/2.0], [self.platepar.Y_res/2.0], [1],
                self.platepar, extinction_correction=False
            )

            ra_err = ra_actual[0] - ra_astnet
            dec_err = dec_actual[0] - dec_astnet
            self.platepar.RA_d -= ra_err
            self.platepar.dec_d -= dec_err

            # RA_d/dec_d are epoch of date (platepar.JD == jd here), see Platepar.computeRefAltAz
            azim_corr, alt_corr = self.platepar.computeRefAltAz()
            self.platepar.az_centre = azim_corr
            self.platepar.alt_centre = alt_corr

        # Sync az_centre, alt_centre, and rotation_from_horiz with the final tangent point and pos_angle_ref
        self.platepar.updateRefAltAz()

        # Log the result
        dist_cx, dist_cy = self.platepar.getDistortionCentre()
        dx = dist_cx - self.platepar.X_res/2.0
        dy = dist_cy - self.platepar.Y_res/2.0
        print()
        print("Astrometry.net pointing applied (distortion preserved):")
        print("  RA    = {:.2f} deg, Dec   = {:.2f} deg".format(
            self.platepar.RA_d, self.platepar.dec_d))
        print("  Azim  = {:.2f} deg, Alt   = {:.2f} deg".format(
            self.platepar.az_centre, self.platepar.alt_centre))
        print("  Scale = {:.3f} arcmin/px".format(60/self.platepar.F_scale))
        print("  Distortion center offset: ({:.1f}, {:.1f}) px from image center".format(dx, dy))


    def quickAlign(self):
        """ Re-fit pointing using existing distortion. Uses astrometry.net if NNalign fails.

        Flow: tryQuickAlignment -> if fails, astrometry.net solve -> apply pointing
        (preserving distortion) -> tryQuickAlignment again. Does NOT fall back to full
        recalibration — distortion is always preserved.
        """

        # Show busy state
        self.tab.param_manager.setQuickAlignButtonBusy(True)
        QtWidgets.QApplication.processEvents()

        # Capture current catalog LM before fitting, and the config LM which balancing sets for alignPlatepar
        user_cat_lim_mag = self.cat_lim_mag
        config_cat_lim_mag = self.config.catalog_mag_limit

        try:
            # Balance catalog magnitude before fitting
            self.balanceCatalogMagnitude()

            # Try quick alignment with existing platepar (pointing only, no distortion fitting)
            success = self.tryQuickAlignment(pointing_only=True)

            if not success:
                # NNalign failed — use astrometry.net to get correct pointing
                solution = self._solveAstrometryNet(upload_image=False)

                if solution is not None:
                    # Apply pointing to existing platepar (preserve distortion)
                    self._applyAstrometryNetPointing(solution)

                    # Try quick alignment again with corrected pointing
                    success = self.tryQuickAlignment(pointing_only=True)

            # Report result
            if success:
                self.status_bar.showMessage("Auto pointing succeeded")
            else:
                self.status_bar.showMessage("Auto pointing failed — try Auto Fit for full recalibration")
        finally:
            # Restore the user's catalog LM
            if self.cat_lim_mag != user_cat_lim_mag:
                print(f"  Restoring user catalog LM: {user_cat_lim_mag:.1f}")
                self.cat_lim_mag = user_cat_lim_mag
                self.catalog_stars = self.loadCatalogStars(self.cat_lim_mag)

            # The balanced LM was only for this fit; keep the config's original LM
            self.config.catalog_mag_limit = config_cat_lim_mag

            # Update the GUI
            self.updateDistortion()
            self.updateLeftLabels()
            self.updateStars()
            self.tab.param_manager.updatePlatepar()

            # Restore button state
            self.tab.param_manager.setQuickAlignButtonBusy(False)


    def autoFitAstrometryNet(self):
        """ Auto fit using astrometry.net. Called from Auto Fit button. """

        # If there are existing matched star pairs, warn the user they will be replaced
        if len(self.paired_stars) > 0:
            reply = QtWidgets.QMessageBox.question(
                self,
                "Replace Matched Stars?",
                "You have {} matched star pair(s) that will be replaced by auto-fit.\n\n"
                "Do you want to continue?".format(len(self.paired_stars)),
                QtWidgets.QMessageBox.StandardButton.Yes | QtWidgets.QMessageBox.StandardButton.No,
                QtWidgets.QMessageBox.StandardButton.No
            )
            if reply != QtWidgets.QMessageBox.StandardButton.Yes:
                return

        # Show busy state on button
        self.tab.param_manager.setAutoFitButtonBusy(True)
        QtWidgets.QApplication.processEvents()

        # Capture current catalog LM before fitting (user may have set this via tune or manually), and the
        #   config LM which balancing sets for alignPlatepar
        user_cat_lim_mag = self.cat_lim_mag
        config_cat_lim_mag = self.config.catalog_mag_limit

        try:
            # Balance catalog magnitude before any fitting (affects both quick and full paths)
            self.balanceCatalogMagnitude()

            # First, try quick alignment with existing platepar (much faster than astrometry.net)
            quick_fit_success = self.tryQuickAlignment()

            if not quick_fit_success:
                # Quick alignment failed — try astrometry.net to get correct pointing
                solution = self._solveAstrometryNet(upload_image=False)

                if solution is not None:
                    # Apply pointing to existing platepar (preserve distortion)
                    self._applyAstrometryNetPointing(solution)

                    # Try quick alignment again with corrected pointing
                    quick_fit_success = self.tryQuickAlignment()

                if not quick_fit_success:
                    # Last resort: full recalibration with distortion reset
                    self.getInitialParamsAstrometryNet(upload_image=False)
        finally:
            # Restore the user's catalog LM (balancing may have changed it)
            if self.cat_lim_mag != user_cat_lim_mag:
                print(f"  Restoring user catalog LM: {user_cat_lim_mag:.1f}")
                self.cat_lim_mag = user_cat_lim_mag
                self.catalog_stars = self.loadCatalogStars(self.cat_lim_mag)

            # The balanced LM was only for this fit; keep the config's original LM
            self.config.catalog_mag_limit = config_cat_lim_mag

            # Update the GUI
            self.updateDistortion()
            self.updateLeftLabels()
            self.updateStars()
            self.tab.param_manager.updatePlatepar()

            # Restore button state
            self.tab.param_manager.setAutoFitButtonBusy(False)


    def getInitialParamsAstrometryNet(self, upload_image=True, wide_fov_search=False):
        """ Get the estimate of the initial astrometric parameters using astrometry.net.

        Arguments:
            upload_image: [bool] If True, upload the whole image to astrometry.net.
            wide_fov_search: [bool] If True, use a wide FOV search range (2° to 200°) instead of
                the config-based range. Used as fallback when the tight search fails.
        """

        # Snapshot the platepar before recalibration so it can be restored if refinement is declined or fails
        platepar_obj = self.platepar
        original_platepar = copy.deepcopy(self.platepar)

        # Solve with astrometry.net
        solution = self._solveAstrometryNet(upload_image=upload_image, wide_fov_search=wide_fov_search)

        if solution is None:
            self.status_bar.showMessage("Astrometry.net failed to find a solution")
            qmessagebox(title='Astrometry.net error',
                        message='Astrometry.net failed to find a solution!',
                        message_type="error")
            return None

        # Update status: solution found
        self.status_bar.showMessage("Astrometry.net solution found, processing...")
        QtWidgets.QApplication.processEvents()

        # Compute JD (needed for post-solve steps)
        jd = date2JD(*self.img_handle.currentTime())

        # Save user's settings for the final fit
        user_distortion_type = self.platepar.distortion_type
        user_equal_aspect = self.platepar.equal_aspect
        user_asymmetry_corr = self.platepar.asymmetry_corr
        user_decentering_corr = self.platepar.decentering_corr
        user_force_distortion_centre = self.platepar.force_distortion_centre
        user_refraction = self.platepar.refraction
        user_fit_only_pointing = self.fit_only_pointing

        # Set intermediate fitting parameters (simple, robust settings)
        # Use simple settings for stability with few stars during initial passes
        self.platepar.refraction = True
        self.platepar.equal_aspect = True
        self.platepar.asymmetry_corr = False
        self.platepar.decentering_corr = False
        self.platepar.force_distortion_centre = False

        # Start with radial5-odd for initial fitting, reset distortion params
        self.platepar.setDistortionType("radial5-odd", reset_params=True)


        # Extract the parameters
        ra, dec, rot_standard, scale, fov_w, fov_h, star_data, solution_info = solution

        # Store solution info for potential visualization
        self.astrometry_solution_info = solution_info

        # Set the platepar reference JD and compute the reference hour angle
        # (jd was computed earlier for the astrometry.net call)
        self.platepar.JD = jd
        self.platepar.Ho = JD2HourAngle(jd)

        # Compute reference azimuth and altitude
        azim, alt = trueRaDec2ApparentAltAz(ra, dec, jd, self.platepar.lat, self.platepar.lon, \
            refraction=self.platepar.refraction, refraction_scale=refractionScale(self.platepar.elev))

        # Set parameters to platepar
        self.platepar.F_scale = scale
        self.platepar.az_centre = azim
        self.platepar.alt_centre = alt

        self.platepar.updateRefRADec(skip_rot_update=True)

        self.platepar.pos_angle_ref = rotationWrtStandardToPosAngle(self.platepar, rot_standard)

        # Rebalance catalog magnitude now that we have the correct FOV
        # (initial balancing may have been wrong if config FOV was off)
        self.balanceCatalogMagnitude()

        # Print estimated parameters
        print()
        print('Astrometry.net solution:')
        print('------------------------')
        print(' RA    = {:.2f} deg'.format(self.platepar.RA_d))
        print(' Dec   = {:.2f} deg'.format(self.platepar.dec_d))
        print(' Azim  = {:.2f} deg'.format(self.platepar.az_centre))
        print(' Alt   = {:.2f} deg'.format(self.platepar.alt_centre))
        print(' Rot horiz   = {:.2f} deg'.format(self.platepar.rotation_from_horiz))
        print(' Rot eq      = {:.2f} deg'.format(rot_standard))
        print(' Pos angle   = {:.2f} deg'.format(self.platepar.pos_angle_ref))
        print(' Scale = {:.3f} arcmin/px'.format(60/self.platepar.F_scale))
        print(' FOV = {:.2f} x {:.2f} deg'.format(fov_w, fov_h))

        # Print solution info if available
        if solution_info is not None:
            quad_stars = solution_info.get('quad_stars', [])
            logodds = solution_info.get('logodds')
            input_count = solution_info.get('input_star_count', 0)

            if logodds is not None:
                print(' Log odds = {:.2f}'.format(logodds))
            print(' Input stars = {:d}'.format(input_count))
            print(' Quad stars = {:d}'.format(len(quad_stars)))

        # Update the GUI to show the astrometry.net solution before NN refinement
        self.updateLeftLabels()
        self.updateStars()
        self.drawPhotometryColoring()
        QtWidgets.QApplication.processEvents()

        # Ask user if they want to continue with NN refinement
        # Build message with optional FOV mismatch warning
        msg = 'Astrometry.net found a solution.\n\n'
        msg += 'RA = {:.2f} deg, Dec = {:.2f} deg\n'.format(self.platepar.RA_d, self.platepar.dec_d)
        msg += 'Scale = {:.3f} arcmin/px\n'.format(60/self.platepar.F_scale)
        msg += 'FOV = {:.1f} x {:.1f} deg\n'.format(fov_w, fov_h)

        # Check if solved FOV differs significantly from config FOV (>50% difference)
        fov_ratio = fov_w / self.config.fov_w if self.config.fov_w > 0 else 1.0
        fov_mismatch = fov_ratio < 0.5 or fov_ratio > 2.0

        if fov_mismatch:
            msg += '\nWARNING: Solved FOV ({:.1f} deg) differs significantly from config FOV ({:.1f} deg). '.format(
                fov_w, self.config.fov_w)
            msg += 'Consider updating fov_w and fov_h in your .config file.\n'

        msg += '\nContinue with NN-based refinement?'

        # Use warning icon if FOV mismatch, otherwise question icon
        if fov_mismatch:
            msgbox = QtWidgets.QMessageBox(self)
            msgbox.setWindowTitle('Astrometry.net Solution - FOV Mismatch')
            msgbox.setText(msg)
            msgbox.setIcon(QtWidgets.QMessageBox.Icon.Warning)
            msgbox.setStandardButtons(QtWidgets.QMessageBox.StandardButton.Yes
                                      | QtWidgets.QMessageBox.StandardButton.No)
            msgbox.setDefaultButton(QtWidgets.QMessageBox.StandardButton.Yes)
            reply = msgbox.exec()
        else:
            reply = QtWidgets.QMessageBox.question(self, 'Astrometry.net Solution', msg,
                QtWidgets.QMessageBox.StandardButton.Yes | QtWidgets.QMessageBox.StandardButton.No,
                QtWidgets.QMessageBox.StandardButton.Yes)

        if reply == QtWidgets.QMessageBox.StandardButton.No:

            # Keep the user's distortion model and flags, applying only the astrometry.net pointing
            self._applyPointingToOriginalPlatepar(original_platepar, solution)
            self.fit_only_pointing = user_fit_only_pointing
            self.updateStars()
            self.updateLeftLabels()

            self.status_bar.showMessage("Astrometry.net solution applied (no refinement)")
            return self.platepar

        # Match detected stars to RMS catalog and fit distortion iteratively
        # Use RMS's own catalog (better than astrometry.net's index stars)
        # Iterative approach: start with bright stars + wide radius, fit, then tighten
        print()
        print("Iterative star matching with RMS catalog...")
        self.status_bar.showMessage("Matching stars with catalog...")
        QtWidgets.QApplication.processEvents()

        # Use the same catalog filtering as the GUI display (proven to work correctly)
        # self.catalog_stars is the full catalog, filterCatalogStarsInsideFOV does RA/Dec filtering
        _, catalog_stars_extended = self.filterCatalogStarsInsideFOV(self.catalog_stars)
        print("  Catalog stars within FOV (filterCatalogStarsInsideFOV): {:d}".format(len(catalog_stars_extended)))

        # Strict XY filter: project to image and keep only those inside image bounds
        catalog_x_ext, catalog_y_ext, catalog_mag_ext = getCatalogStarsImagePositions(
            catalog_stars_extended, jd, self.platepar)
        in_fov_xy = (catalog_x_ext >= 0) & (catalog_x_ext < self.platepar.X_res) & \
                    (catalog_y_ext >= 0) & (catalog_y_ext < self.platepar.Y_res)

        catalog_stars = catalog_stars_extended[in_fov_xy]
        catalog_x_fov = catalog_x_ext[in_fov_xy]
        catalog_y_fov = catalog_y_ext[in_fov_xy]

        print("  Catalog stars in strict FOV: {:d}".format(len(catalog_stars)))

        # Filter out catalog stars behind the mask
        catalog_stars, not_masked = self.filterCatalogStarsByMask(
            catalog_x_fov, catalog_y_fov, catalog_stars)
        print("  Catalog stars after mask filter: {:d}".format(len(catalog_stars)))

        # Get detected stars
        # CALSTARS format: Y(0) X(1) IntensSum(2) Ampltd(3) FWHM(4) BgLvl(5) SNR(6) NSatPx(7)
        detected_stars = self.getDetectedStars()

        if detected_stars is not None and len(detected_stars) > 0:
            det_y = detected_stars[:, 0]
            det_x = detected_stars[:, 1]
            # Use index 2 (IntensSum/integrated intensity) not index 3 (Ampltd/peak amplitude)
            det_intens = detected_stars[:, 2] if detected_stars.shape[1] > 2 else np.ones(len(det_x))
            det_fwhm = detected_stars[:, 4] if detected_stars.shape[1] > 4 else np.zeros(len(det_x))
            det_snr = detected_stars[:, 6] if detected_stars.shape[1] > 6 else np.ones(len(det_x))
            det_saturated = detected_stars[:, 7] if detected_stars.shape[1] > 7 else np.zeros(len(det_x))
        else:
            print("No detected stars available for matching")
            det_x, det_y, det_intens = np.array([]), np.array([]), np.array([])
            det_fwhm, det_snr, det_saturated = np.array([]), np.array([]), np.array([])

        print("  Detected stars: {:d}".format(len(det_x)))

        # First pass: Use NN cost function to refine pointing + distortion
        # This doesn't require explicit star matching - more robust for initial fit
        if len(det_x) >= 10 and len(catalog_stars) >= 10:
            print()
            print("NN-based fitting (no explicit matching)...")

            # Prepare detected stars array [x, y, intensity]
            img_stars_arr = np.column_stack([det_x, det_y, det_intens])

            # Use NN cost function to fit pointing + distortion
            # Pass extended catalog (before strict XY filter) - NN iterations re-filter
            # dynamically as distortion improves, allowing edge stars to "appear"
            self.platepar.setDistortionType("radial5-odd", reset_params=True)

            # Load tuned catalog if available for final fitting stages
            tuned_catalog = None
            if getattr(self, 'catalog_lm_tuned', False) and hasattr(self, 'tuned_cat_lim_mag'):
                tuned_catalog = self.readCatalogStars(self.tuned_cat_lim_mag)

            # Callback to update display at each RANSAC iteration (visual debugging)
            def iteration_callback(iteration, pp_iter, outlier_mask, rmsd_arcmin):
                # pp_iter is a complete deepcopy with correct distortion_type, poly coeffs,
                # and pointing. Swap the entire platepar pointer instead of copying attributes
                # piecemeal (which missed distortion_type, y_poly, poly_length).
                saved_pp = self.platepar
                self.platepar = pp_iter

                # Update status bar with LM and iteration info
                n_outliers = np.sum(outlier_mask) if outlier_mask is not None else 0
                self.status_bar.showMessage("LM={:.1f} | RANSAC iter {}: RMSD={:.1f}', {} outliers".format(
                    self.cat_lim_mag, iteration, rmsd_arcmin, n_outliers))

                # Redraw catalog stars and distortion center with updated platepar
                self.updateStars(only_update_catalog=True)
                self.updateDistortionCenterMarker()
                QtWidgets.QApplication.processEvents()

                # Restore original platepar so optimizer isn't corrupted
                self.platepar = saved_pp

            nn_result = None
            try:
                nn_result = self.platepar.fitAstrometry(
                    jd, img_stars_arr, catalog_stars_extended,  # Extended catalog for edge stars
                    first_platepar_fit=True,
                    use_nn_cost=True,
                    final_catalog_stars=tuned_catalog,
                    iteration_callback=iteration_callback,
                    fit_by='SkyFit2 auto'
                )
            except Exception as e:
                print("  NN fit failed: {}".format(str(e)))

            # A rejected or failed NN fit leaves nothing to fit: the platepar star_list still holds the
            #   pairs of an earlier fit (possibly of another image), so it must not be used. Restore the
            #   platepar from before recalibration in place
            if nn_result is None:
                print("  NN fit rejected - restoring the platepar from before the auto fit")
                self._restorePlateparInPlace(platepar_obj, original_platepar)
                self.fit_only_pointing = user_fit_only_pointing
                self.updateStars()
                self.status_bar.showMessage("Auto-fit failed: the NN refinement was rejected")
                qmessagebox(title='Auto-fit failed',
                            message='The NN refinement of the astrometry.net solution was rejected.\n\n'
                                    'The platepar was restored to its state before the auto fit.',
                            message_type="warning")
                return None

            print("  NN fit complete: RA={:.2f} Dec={:.2f} Scale={:.3f} arcmin/px".format(
                self.platepar.RA_d, self.platepar.dec_d, 60/self.platepar.F_scale))

            # Populate paired_stars from the NN matches returned by the fit
            img_stars_matched, catalog_matched = nn_result
            self.paired_stars = PairedStars()
            if len(img_stars_matched) > 0:
                for (x, y, intensity), cat_star in zip(img_stars_matched, catalog_matched):
                    ra, dec, mag = cat_star[:3]
                    # The intensity is the detected star's (the extractor's), with the current star fit settings
                    sky_obj = self.tagDetectedStarPair(CatalogStar(ra, dec, mag))

                    # Look up SNR, FWHM, and saturation from calstars by finding nearest detected star
                    fwhm, snr, saturated = 0.0, 1.0, False
                    if len(det_x) > 0:
                        # Find the closest detected star to this matched star
                        distances = np.sqrt((det_x - x)**2 + (det_y - y)**2)
                        closest_idx = np.argmin(distances)
                        if distances[closest_idx] < 3.0:  # Within 3 pixels
                            fwhm = det_fwhm[closest_idx]
                            snr = det_snr[closest_idx]
                            saturated = det_saturated[closest_idx] > 0

                    self.paired_stars.addPair(x, y, fwhm, intensity, sky_obj, snr=snr, saturated=saturated)
                print("  Loaded {} matched pairs".format(len(self.paired_stars)))

        # Finalize the fit with user's settings. The Occam-Bayes lens needs fewer stars
        if len(self.paired_stars) >= (self.getMinFitStars() if self.occam_lens else 10):
            # Restore user's settings for the final fit
            # Use remapCoeffsForFlagChange to properly handle coefficient structure changes
            print()
            print("Restoring user settings: {:s}".format(user_distortion_type))
            self.platepar.remapCoeffsForFlagChange('equal_aspect', user_equal_aspect)
            self.platepar.remapCoeffsForFlagChange('asymmetry_corr', user_asymmetry_corr)
            self.platepar.remapCoeffsForFlagChange('decentering_corr', user_decentering_corr)
            self.platepar.remapCoeffsForFlagChange('force_distortion_centre', user_force_distortion_centre)
            self.platepar.setDistortionType(user_distortion_type, reset_params=False)
            self.platepar.refraction = user_refraction
            self.fit_only_pointing = user_fit_only_pointing

            # Filter photometric outliers before final fit
            if len(self.paired_stars) >= 15:
                removed = self.filterPhotometricOutliers(sigma_threshold=2.5)
                if removed > 0:
                    print("Pairs after photometric filtering: {}".format(len(self.paired_stars)))

            # Filter blended stars before final fit
            if len(self.paired_stars) >= 15:
                removed = self.filterBlendedStars(fwhm_mult=2.0, mag_margin=0.3)
                if removed > 0:
                    print("Pairs after blend filtering: {}".format(len(self.paired_stars)))

            # Do the final fit with user's settings
            print()
            print("Final fit with user settings...")
            self.status_bar.showMessage("Fitting astrometry with {:d} stars...".format(len(self.paired_stars)))
            QtWidgets.QApplication.processEvents()
            self.first_platepar_fit = True
            self.fitPickedStars()

            # Sigma-clip gross positional mispairs that survived NN/RANSAC, then refit once
            removed = self.filterPositionalOutliers(sigma_threshold=3.0, abs_floor_px=3.0)
            if removed > 0:
                print("Pairs after positional filtering: {}".format(len(self.paired_stars)))
                self.fitPickedStars()

            # Note: catalog LM restoration is handled by the caller (autoFitAstrometryNet)

            # Update the display. The Occam-Bayes lens has already said how uncertain it is, or why the stars
            #   do not give one
            self.updateStars()
            if not self.occam_lens:
                self.status_bar.showMessage("Auto-fit complete: {:d} stars matched".format(
                    len(self.paired_stars)))
        else:
            # Too few pairs to fit: keep the user's distortion model and flags, with the astrometry.net
            #   pointing applied
            self._applyPointingToOriginalPlatepar(original_platepar, solution)
            self.fit_only_pointing = user_fit_only_pointing

            print("  Not enough matched stars for fitting (need >= 10)")
            self.updateStars()
            self.status_bar.showMessage("Auto-fit: not enough star matches")

        # Show astrometry.net quad stars if available
        if self.astrometry_solution_info is not None:
            quad_count = len(self.astrometry_solution_info.get('quad_stars', []))
            if quad_count > 0:
                self.astrometry_stars_visible = True
                self.astrometry_quad_markers.show()
                self.astrometry_quad_markers2.show()
                self.updateAstrometryNetStarMarkers()
                print()
                print("Showing astrometry.net quad stars: {:d} (magenta)".format(quad_count))
                print("  Magenta = catalog stars used for initial geometric match")
                print("Press Shift+H to toggle visibility")


    def getFOVcentre(self):
        """ Asks the user to input the centre of the FOV in altitude and azimuth. """

        # Get FOV centre
        d = QFOVinputDialog(self)
        d.loadLensTemplates(self.config, self.dir_path, self.config.width, self.config.height)

        # Get inputs regardless of OK or Cancel - both use same defaults if empty
        d.exec()
        data = d.getInputs()

        self.azim_centre, self.alt_centre, rot_horizontal, lenses_template_file = data

        # read platepar data from a reference file
        if lenses_template_file != "none":
            self.loadPlatepar(update=False, platepar_file=lenses_template_file)

        # Wrap azimuth to 0-360 range
        self.azim_centre %= 360

        # Limit the altitude to 89 deg
        if self.alt_centre >= 90:
            self.alt_centre = 89.0

        # Wrap the rotation in the 0-360 range
        rot_horizontal %= 360

        # Get the middle time of the first FF
        img_time = self.img_handle.currentTime()

        # Set the reference platepar time to the time of the FF
        self.platepar.JD = date2JD(*img_time)

        # Set the reference hour angle
        self.platepar.Ho = JD2HourAngle(self.platepar.JD)

        # Convert the FOV centre (apparent alt/az) to true RA/Dec in the epoch of date, which is the frame of
        #   the platepar reference pointing (see Platepar.computeRefAltAz)
        ra, dec = apparentAltAz2TrueOfDateRaDec(self.azim_centre, self.alt_centre, date2JD(*img_time),
            self.platepar.lat, self.platepar.lon, refraction=self.platepar.refraction,
            refraction_scale=refractionScale(self.platepar.elev))

        return ra, dec, rot_horizontal, lenses_template_file


    def detectInputType(self,  beginning_time=None, use_fr_files=False, load=False):
        """
        Tries to find image files to load by looking at the self.dir_path folder. If the files
        in the folder must be loaded individually rather than a group, opens a file explorer
        for you to select one to load.

        Keyword arguments:
            beginning_time: [datetime] Datetime of the video beginning. Optional, only can be given for
                video input formats.
            use_fr_files: [bool] Include FR files together with FF files. False by default.
            load: [bool] If state was most recently loaded. Allows you to skip the file dialog if
                        you know which file is to opened.


        """

        img_handle = None

        # The file with the times of the frames, if given, or the capture times from the FT files of the input
        frame_times = getattr(self, 'frame_times_path', None)
        if frame_times is None:
            frame_times = self.findCaptureTimes()

        # Load a state file
        if os.path.isfile(self.input_path):
            img_handle = detectInputTypeFile(self.input_path, self.config, beginning_time=beginning_time, 
                                             flipud=self.flipud, frame_times=frame_times)
        
        # Load given data from a folder
        elif os.path.isdir(self.input_path):

            # Detect input file type and load appropriate input plugin
            img_handle = detectInputTypeFolder(self.dir_path, self.config, beginning_time=beginning_time, \
                use_fr_files=self.use_fr_files, flipud=self.flipud, frame_times=frame_times)

            # If the data was not being able to load from the folder, choose a file to load
            if img_handle is None:
                self.input_path = QtWidgets.QFileDialog.getOpenFileName(self, "Select image/video file to open",
                    self.dir_path, "All readable files (*.fits *.bin *.mp4 *.avi *.mkv *.vid *.png *.jpg *.bmp *.nef *.tif);;" + \
                                   "All files (*);;" + \
                                   "FF and FR Files (*.fits;*.bin);;" + \
                                   "Video Files (*.mp4 *.avi *.mkv);;" + \
                                   "VID Files (*.vid);;" + \
                                   "FITS Files (*.fits);;" + \
                                   "BIN Files (*.bin);;" + \
                                   "Image Files (*.png *.jpg *.bmp *.nef *.tif)")[0]


        # If no previous ways of opening data was successful, open a file
        if img_handle is None:
            img_handle = detectInputTypeFile(self.input_path, self.config, beginning_time=beginning_time, 
                                             flipud=self.flipud, frame_times=frame_times)

        self.img_handle = img_handle

        # Tell the user when a timelapse has no frame times (its frames are timed at the nominal spacing)
        if getattr(img_handle, 'timelapse_without_times', False):
            messagebox(title="Timelapse without frame times", message=img_handle.timelapseWithoutTimesMessage())

    def findCaptureTimes(self):
        """ The capture times of the frames of a video of the capture or of FF files, from the FT files in the
            folder of the input (also in their daily archives, *_FT.tar.bz2) and in the FT folders of the station
            (see RMS.Formats.FrameTimes.findCaptureTimeSources).

        Return:
            [ndarray] The capture times (Unix seconds) of the span of the input, None without FT files.
        """

        input_path = self.input_path
        if (input_path is None) or (not os.path.exists(input_path)):
            return None

        # The span of the frames of the input: a video of the capture (shorter than an hour), an FF or FR file, or
        #   a folder of FF files
        names = [os.path.basename(input_path)] if os.path.isfile(input_path) else sorted(os.listdir(input_path))
        video_time = parseCaptureVideoName(names[0]) if os.path.isfile(input_path) else None
        if video_time is not None:
            t_start, t_end = video_time, video_time + datetime.timedelta(hours=1)

        else:
            ff_times = [filenameToDatetime(name) for name in names if validFFName(name) or validFRName(name)]
            if not ff_times:
                return None

            t_start, t_end = min(ff_times), max(ff_times) + datetime.timedelta(seconds=256/self.config.fps)

        # The FT files and archives of the span
        sources = findCaptureTimeSources(input_path, t_start, t_end,
            data_dirs=(self.config.video_dir, self.config.captured_dir, self.config.archived_dir),
            times_dir=self.config.times_dir)
        if not sources:
            return None

        # Read the capture times of the span (an archive is read once, see FrameTimes.readArchiveCaptureTimes)
        try:
            margin = datetime.timedelta(seconds=60)
            capture_times = readCaptureTimes(sources, t_start=t_start - margin, t_end=t_end + margin)

        except (IOError, OSError, ValueError) as e:
            print("The FT files of the input cannot be used: {:s}".format(str(e)))
            return None

        print("Capture times of {:d} frames read from {:s}".format(len(capture_times),
            ", ".join(os.path.basename(path) for path in sources[:3]) + (", ..." if len(sources) > 3 else "")))

        return capture_times


    def loadCalstars(self):
        """ Loads data from calstars file and updates self.calstars """

        # The CALSTARS (read, or extracted now if missing) hold stars extracted with the settings of this config
        self.calstars_star_fit_settings = (self.config.segment_radius, self.config.roundness_threshold,
            self.config.max_feature_ratio, self.config.gamma)

        # Which S/N they have is known once a file is read or written
        self.calstars_snr_info = None

        # Find the CALSTARS file in the given folder
        calstars_file = None
        for cal_file in os.listdir(self.dir_path):
            if ('CALSTARS' in cal_file) and ('.txt' in cal_file):
                calstars_file = cal_file
                break

        if calstars_file is None:

            # Check if the calstars file is required
            if hasattr(self, 'img_handle') and self.img_handle.require_calstars:
                qmessagebox(title='CALSTARS error',
                            message='CALSTARS file could not be found in the given directory!',
                            message_type="info")

                self.calstars = {}

                return None


            # Try generating CALSTARS automatically
            else:

                print("The CALSTARS file is missing, trying to generate it automatically...")
                try:
                    calstars_list = extractStarsAndSave(self.config, self.dir_path)
                except Exception as e:
                    print("ERROR: Star extraction failed: {:s}".format(str(e)))
                    calstars_list = []

                # Which S/N the written file has (its stars are those of calstars_list)
                for cal_file in sorted(os.listdir(self.dir_path)):
                    if ('CALSTARS' in cal_file) and ('.txt' in cal_file):
                        self.calstars_snr_info = CALSTARS.readCALSTARSSNRInfo(self.dir_path, cal_file)
                        break


        else:

            # Load the calstars file, and which S/N it has
            calstars_list, _ = CALSTARS.readCALSTARS(self.dir_path, calstars_file)
            self.calstars_snr_info = CALSTARS.readCALSTARSSNRInfo(self.dir_path, calstars_file)

            print('CALSTARS file: ' + calstars_file + ' loaded!')


        # Convert the list to a dictionary
        self.calstars = {ff_file: star_data for ff_file, star_data in calstars_list}

        # Update Find Best Frame button state (disable if only one frame)
        self.updateFindBestFrameButton()


    def updateFindBestFrameButton(self):
        """ Enable/disable the Find Best Frame button based on the number of frames in CALSTARS. """
        if hasattr(self, 'tab') and hasattr(self.tab, 'param_manager'):
            # Disable button if there's only one frame or no frames
            enable = len(self.calstars) > 1
            self.tab.param_manager.find_best_frame_button.setEnabled(enable)
            if not enable:
                self.tab.param_manager.find_best_frame_button.setToolTip(
                    "Only one frame available - no need to find best frame")
            else:
                self.tab.param_manager.find_best_frame_button.setToolTip(
                    "Find the frame with best star distribution for calibration")


    def reloadGeoPoints(self):
        """ Reload the file with geo points. """

        if self.geo_points_obj is not None:
            if os.path.isfile(self.geo_points_input):
                self.geo_points_obj = GeoPoints(self.geo_points_input)

                # Remove all geo points from the picked list
                self.paired_stars.removeGeoPoints()

                self.updateStars()


    def runInBackground(self, func, *args, **kwargs):
        """ Run a blocking function in a background thread while keeping the UI responsive.

        Use this for CPU-bound operations (astrometry solving, catalog loading, etc.)
        that would otherwise trigger the OS 'application not responding' warning.

        Note: The function must NOT access Qt widgets or shared mutable state.

        Arguments:
            func: [callable] Function to run.
            *args, **kwargs: Arguments passed to the function.

        Returns:
            The return value of func(*args, **kwargs), or None if another background operation is still
            running (the request is refused rather than nested).

        Raises:
            Any exception raised by func.
        """

        # The processEvents loop below lets the user trigger another long operation while the first is
        #   running, which would nest a second loop inside this one. Refuse the second request instead
        if getattr(self, '_background_busy', False):
            msg = "Another operation is still running, please wait for it to finish"
            print(msg)
            self.status_bar.showMessage(msg)
            return None

        self._background_busy = True

        try:
            with ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(func, *args, **kwargs)

                while not future.done():
                    QtWidgets.QApplication.processEvents()
                    time.sleep(0.05)

                return future.result()

        finally:
            self._background_busy = False


    def detectedStarsLimMag(self):
        """ Catalog limiting magnitude that the night's detected stars call for, or None if it cannot
        be told (no detections or uncalibrated photometry). See StarCatalog.detectedStarsLimMag.
        """

        intensities = [np.array(star_data)[:, 2] for star_data in getattr(self, 'calstars', {}).values()
                       if len(star_data)]
        if not intensities:
            return None

        return StarCatalog.detectedStarsLimMag(np.concatenate(intensities), self.platepar.mag_lev,
                                               self.platepar.mag_lev_stddev)


    def _readCatalog(self, lim_mag, additional_fields=None):
        """ Read the star catalog down to the given limiting magnitude, without changing the loaded catalog.

        Arguments:
            lim_mag: [float] Limiting magnitude of catalog stars.

        Keyword arguments:
            additional_fields: [list] Additional catalog fields to read. None by default.

        Return:
            (catalog_stars, mag_band_string, band_ratios, extras): [tuple] As returned by
                StarCatalog.readStarCatalog, with extras an empty dict if no additional fields were read.
        """

        # If the star catalog path doesn't exist, use the catalog available in the repository
        if not os.path.isdir(self.config.star_catalog_path):
            self.config.star_catalog_path = os.path.join(self.config.rms_root_dir, 'Catalogs')
            print("Updated catalog path to: ", self.config.star_catalog_path)

        # Compute the number of years from J2000
        years_from_J2000 = (
            self.img_handle.beginning_datetime - datetime.datetime(2000, 1, 1, 12, 0, 0)
                ).days/365.25

        # Load catalog stars
        catalog_results = StarCatalog.readStarCatalog(
            self.config.star_catalog_path, self.config.star_catalog_file,
            years_from_J2000=years_from_J2000,
            lim_mag=lim_mag,
            mag_band_ratios=self.config.star_catalog_band_ratios,
            additional_fields=additional_fields)

        # The additional fields are only returned if they were asked for
        if len(catalog_results) == 4:
            return catalog_results

        catalog_stars, mag_band_string, band_ratios = catalog_results

        return catalog_stars, mag_band_string, band_ratios, {}


    def readCatalogStars(self, lim_mag):
        """ Read the catalog stars down to the given limiting magnitude for a temporary use (e.g. a probe at
            another limiting magnitude), leaving the loaded catalog, its star names and band magnitudes as they are.

        Arguments:
            lim_mag: [float] Limiting magnitude of catalog stars.

        Return:
            catalog_stars: [ndarray] Catalog stars (ra, dec, mag, ...).
        """

        return self._readCatalog(lim_mag)[0]


    def loadCatalogStars(self, lim_mag):
        """ Loads stars from the BSC star catalog, and makes them the loaded catalog (with the star names and the
            band magnitudes). Use readCatalogStars for a temporary catalog.

        Arguments:
            lim_mag: [float] Limiting magnitude of catalog stars.

        Return:
            catalog_stars: [ndarray] The loaded catalog stars.
        """

        # Load catalog stars, with the names, types and band magnitudes of the stars
        catalog_results = self._readCatalog(lim_mag,
            additional_fields=['spectraltype_esphs', 'preferred_name', 'common_name', 'bayer_name', 'Simbad_OType',
                              'phot_g_mean_mag', 'phot_bp_mean_mag', 'phot_rp_mean_mag',
                              'B', 'V', 'R', 'Ic'])

        self.catalog_stars, self.mag_band_string, self.config.star_catalog_band_ratios, extras = catalog_results

        # Extract spectral type
        if 'spectraltype_esphs' in extras:
            # Decode bytes to strings if necessary
            self.catalog_stars_spectral_type = np.array([x.decode('utf-8') for x in extras['spectraltype_esphs']])
        else:
            self.catalog_stars_spectral_type = None

        # Extract preferred name
        if 'preferred_name' in extras:
            # Decode bytes to strings if necessary
            self.catalog_stars_preferred_names = np.array([x.decode('utf-8') for x in extras['preferred_name']])

            # Extract bayer_name if available
            if 'bayer_name' in extras:
                self.catalog_stars_bayer_names = np.array([x.decode('utf-8') for x in extras['bayer_name']])
            else:
                self.catalog_stars_bayer_names = None

            # Extract common_name if available
            if 'common_name' in extras:
                raw_common_names = np.array([x.decode('utf-8') for x in extras['common_name']])
            else:
                raw_common_names = None

            # Build display names with priority: common_name > bayer_name > preferred_name
            display_names = []
            for i in range(len(self.catalog_stars_preferred_names)):
                pref = self.catalog_stars_preferred_names[i].strip()
                common = raw_common_names[i].strip() if raw_common_names is not None else ''
                bayer = self.catalog_stars_bayer_names[i].strip() if self.catalog_stars_bayer_names is not None else ''

                if common:
                    display_names.append(common)
                elif bayer:
                    display_names.append(bayer)
                else:
                    display_names.append(pref)
            self.catalog_stars_common_names = np.array(display_names)
        else:
            self.catalog_stars_preferred_names = None
            self.catalog_stars_common_names = None
            self.catalog_stars_bayer_names = None

        # Extract Simbad object type (for photometry filtering)
        if 'Simbad_OType' in extras:
            self.catalog_stars_simbad_otypes = np.array([x.decode('utf-8') for x in extras['Simbad_OType']])
        else:
            self.catalog_stars_simbad_otypes = None

        # Extract individual G/BP/RP magnitudes (for band ratio fitting)
        if 'phot_g_mean_mag' in extras:
            self.catalog_stars_g = extras['phot_g_mean_mag'].astype(np.float64)
        else:
            self.catalog_stars_g = None
        if 'phot_bp_mean_mag' in extras:
            self.catalog_stars_bp = extras['phot_bp_mean_mag'].astype(np.float64)
        else:
            self.catalog_stars_bp = None
        if 'phot_rp_mean_mag' in extras:
            self.catalog_stars_rp = extras['phot_rp_mean_mag'].astype(np.float64)
        else:
            self.catalog_stars_rp = None

        # Extract individual BVRI magnitudes (for band ratio fitting)
        for band_name in ['B', 'V', 'R', 'Ic']:
            attr = 'catalog_stars_' + band_name
            if band_name in extras:
                setattr(self, attr, extras[band_name].astype(np.float64))
            else:
                setattr(self, attr, None)

        # Precompute HTML strings for star labels (spectral type + name)
        # This avoids building HTML strings on every updateStars() call
        self._precomputeStarLabelHTML()

        # Clear any cached TextItem objects when catalog changes
        self._star_label_cache = {}

        return self.catalog_stars


    def _precomputeStarLabelHTML(self):
        """Precompute HTML strings for star labels.

        This precomputes:
        - self._star_label_html_spectral: HTML for spectral type (with color)
        - self._star_label_html_name: HTML for star name (with SIMBAD link)

        These arrays are indexed by the catalog star index.
        """
        n_stars = len(self.catalog_stars) if self.catalog_stars is not None else 0

        # Initialize arrays
        self._star_label_html_spectral = [None] * n_stars
        self._star_label_html_name = [None] * n_stars

        if n_stars == 0:
            return

        # Precompute spectral type HTML
        if hasattr(self, 'catalog_stars_spectral_type') and self.catalog_stars_spectral_type is not None:
            for i, spec_type in enumerate(self.catalog_stars_spectral_type):
                if spec_type is None or len(spec_type) == 0:
                    continue

                # Determine color based on spectral type
                hex_color = "#90ee90"  # Default light green

                first_char = spec_type[0].upper()
                if 'infrared' in spec_type.lower():
                    hex_color = "#990000"  # Red
                elif first_char == 'O':
                    hex_color = "#9bb0ff"  # Blue
                elif first_char == 'B':
                    hex_color = "#aabfff"  # Blue-white
                elif first_char == 'A':
                    hex_color = "#cad7ff"  # White-Blue
                elif first_char == 'F':
                    hex_color = "#f8f7ff"  # White
                elif first_char == 'G':
                    hex_color = "#fff4ea"  # Yellow-white
                elif first_char == 'K':
                    hex_color = "#ffd2a1"  # Orange
                elif first_char == 'M':
                    hex_color = "#ffcc6f"  # Red-orange

                # Replace "infrared" with "IR"
                display_type = "IR" if 'infrared' in spec_type.lower() else spec_type

                self._star_label_html_spectral[i] = f'<span style="color: {hex_color};">{display_type}</span>'

        # Precompute star name HTML
        if hasattr(self, 'catalog_stars_preferred_names') and self.catalog_stars_preferred_names is not None:
            common_names = getattr(self, 'catalog_stars_common_names', None)

            for i, star_name in enumerate(self.catalog_stars_preferred_names):
                if star_name is None or len(star_name.strip()) == 0:
                    continue

                # Use HD/catalog name for SIMBAD URL
                url_name = star_name.replace(' ', '+')
                # Use common name for display (e.g., "Sirius" instead of "HD 48915")
                display_name = common_names[i] if common_names is not None and common_names[i] else star_name
                # Greyish color for name, formatted as link
                self._star_label_html_name[i] = f'<a href="https://simbad.cds.unistra.fr/simbad/sim-id?Ident={url_name}" style="color: #dddddd; text-decoration: none;">{display_name}</a>'


    def _findPlatepar(self, dir_path=None, platepar_name=None):
        """Search for a platepar file in the given directory.

        If the default platepar name exists and is the only .cal file, return its path directly.
        If the default name is missing or multiple .cal files exist, prompt the user to pick one
        or create a new blank platepar.

        Keyword arguments:
            dir_path: [str] Directory to search. Defaults to self.dir_path.
            platepar_name: [str] Default platepar file name. Defaults to self.config.platepar_name.

        Return:
            [str or None] Path to the selected platepar file, empty string if the user chose to
                          create a new blank platepar, or None if no UI is available yet
                          (pre-startup fallback).
        """

        if dir_path is None:
            dir_path = self.dir_path

        if platepar_name is None:
            platepar_name = self.config.platepar_name

        default_path = os.path.join(dir_path, platepar_name)
        cal_files = sorted(glob.glob(os.path.join(dir_path, '*.cal')))

        # Default name exists and is the only .cal file — use it directly
        if os.path.isfile(default_path) and len(cal_files) == 1:
            return default_path

        # No unique default platepar — let the user pick one or create blank
        if cal_files:
            items = [os.path.basename(f) for f in cal_files] \
                    + ["Browse for another platepar...", "Create new blank platepar"]

            item, ok = QtWidgets.QInputDialog.getItem(
                self, "Select platepar",
                "Found {:d} platepar file(s) in the folder.\n"
                "Select which one to load:".format(len(cal_files)),
                items, 0, False)

            if not ok:
                return None

            if item == "Create new blank platepar":
                return ''

            if item == "Browse for another platepar...":
                platepar_file = QtWidgets.QFileDialog.getOpenFileName(
                    self, "Select a platepar file",
                    dir_path, "Platepar files (*.cal);;All files (*)")[0]
                return platepar_file if platepar_file else None

            return os.path.join(dir_path, item)

        # No .cal files at all — offer to browse or create blank
        msg = QtWidgets.QMessageBox(self)
        msg.setWindowTitle("No platepar found")
        msg.setText("No platepar files were found in the folder.")
        browse_btn = msg.addButton("Browse...", QtWidgets.QMessageBox.ButtonRole.ActionRole)
        create_btn = msg.addButton("Create new", QtWidgets.QMessageBox.ButtonRole.ActionRole)
        msg.addButton(QtWidgets.QMessageBox.StandardButton.Cancel)
        msg.exec()

        if msg.clickedButton() == browse_btn:
            platepar_file = QtWidgets.QFileDialog.getOpenFileName(
                self, "Select a platepar file",
                dir_path, "Platepar files (*.cal);;All files (*)")[0]
            return platepar_file if platepar_file else None

        if msg.clickedButton() == create_btn:
            return ''

        return None


    def syncPlateparFromConfig(self, platepar):
        """ Copy the station-specific values (location, resolution, gamma, station ID) from the
            current config into the given platepar and recompute the derived reference values.

        Arguments:
            platepar: [Platepar] Platepar to update in place.

        Return:
            [bool] True if any of the copied values changed.
        """

        # The values copied from the config, as they were before
        copied = ['lat', 'lon', 'elev', 'X_res', 'Y_res', 'gamma', 'station_code']
        values_before = [getattr(platepar, name) for name in copied]

        # Update the location from the config file
        platepar.lat = self.config.latitude
        platepar.lon = self.config.longitude
        platepar.elev = self.config.elevation

        platepar.X_res = self.config.width
        platepar.Y_res = self.config.height

        # Set the camera gamma from the config file
        platepar.gamma = self.config.gamma

        # Set station ID
        platepar.station_code = self.config.stationID

        # Compute the rotation w.r.t. horizon
        platepar.rotation_from_horiz = rotationWrtHorizon(platepar)

        # Update reference alt/az
        platepar.updateRefAltAz()

        return [getattr(platepar, name) for name in copied] != values_before


    def loadPlatepar(self, update=False, platepar_file=None):
        """
        Open a file dialog and ask user to open the platepar file, changing self.platepar and self.platepar_file

        Arguments:
            update: [bool] Whether to update the gui after loading new platepar (leave as False if gui objects
                            may not exist)
            platepar_file: [string] path to a platepar file to be loaded. If not specified a dialog box in GUI
                            will be opened so user can specify one

        """

        platepar = Platepar()

        if self.config.platepar_name in os.listdir(self.dir_path):
            initial_file = os.path.join(self.dir_path, self.config.platepar_name)
        else:
            initial_file = self.dir_path

        # Open the file dialog no 'platepar_file' parameter was specified
        if platepar_file is None:
            platepar_file = QtWidgets.QFileDialog.getOpenFileName(self, "Select the platepar file",
                                                                  initial_file,
                                                                  "Platepar files (*.cal);;All files (*)")[0]

        if platepar_file == '':
            self.platepar = platepar
            self.makeNewPlatepar()
            self.platepar_file = os.path.join(self.dir_path, self.config.platepar_name)
            self.first_platepar_fit = True

        else:
            # Parse the platepar file
            try:
                self.platepar_fmt = platepar.read(platepar_file, use_flat=self.config.use_flat)

            except Exception as e:
                print('Loading platepar failed with error:' + repr(e))
                print(*traceback.format_exception(*sys.exc_info()))

                qmessagebox(title='Platepar file error',
                            message='The file you selected could not be loaded as a platepar file!',
                            message_type="error")

                self.loadPlatepar(update)
                return

            print('Platepar loaded:', platepar_file)
            print("FOV: {:.2f} x {:.2f} deg".format(*computeFOVSize(platepar)))

            # Set geo location and gamma from config, if they were updated
            self.syncPlateparFromConfig(platepar)

            self.first_platepar_fit = False

            self.platepar_file, self.platepar = platepar_file, platepar


        if update:
            self.updateStars()
            self.drawPhotometryColoring()

            self.tab.param_manager.updatePlatepar()
            self.updateLeftLabels()

    def savePlatepar(self):
        """  Save platepar to a file """

        # If the platepar is new, save it to the working directory
        if (not self.platepar_file) or (not os.path.isfile(self.platepar_file)):
            self.platepar_file = os.path.join(self.dir_path, self.config.platepar_name)

        # Save the platepar file
        self.platepar.write(self.platepar_file, fmt=self.platepar_fmt, fov=computeFOVSize(self.platepar))
        self.platepar_modified = False
        self.updateFileManagerButton()
        print('Platepar written to:', self.platepar_file)

    def installPlateparIntoStation(self):
        """ Install the platepar into the station folder, under the config's platepar name, after asking.

            The capture and the processing read the platepar from there, so it is used for all new data. The
            station folder is ~/source/Stations/<stationID>/ on a multi-camera station, else the folder of the
            loaded config or ~/source/RMS/ (see CalibrationFilesDialog._stationFolderForInstall).
        """

        dlg = CalibrationFilesDialog(self, parent=self)
        dlg.installIntoStationFolder("Platepar")

    def showCalibrationFilesDialog(self, save_ftype=None):
        """Open the File Manager dialog, optionally auto-triggering Save for a file type."""
        dlg = CalibrationFilesDialog(self, parent=self)
        if save_ftype and isinstance(save_ftype, str):
            # Show the dialog and immediately trigger the save flow for the given type
            dlg.show()
            dlg._showSaveDialog(save_ftype)
            dlg.close()
        else:
            dlg.exec()

    def saveCurrentFrame(self):
        """ Saves the current frame to disk. """

        # Generate a name for the FF file which will be written to FTPdetectinfo
        dir_path = self.img_handle.dir_path

        # If the FF file is loaded, just copy its name
        if self.img_handle.input_type == 'ff':
            ff_name_ftp = self.img_handle.current_ff_file

        else:

            # Construct a fake FF file name
            ff_name_ftp = "FF_{:s}_".format(self.station_name) \
                          + self.img_handle.beginning_datetime.strftime("%Y%m%d_%H%M%S_") \
                          + "{:03d}".format(int(round(self.img_handle.beginning_datetime.microsecond/1000))) \
                          + "_0000000.fits"

        # Remove the file extension of the image file
        ff_name_ftp = ff_name_ftp.replace('.bin', '').replace('.fits', '')

        # Construct the file name
        frame_file_name = ff_name_ftp + "_frame_{:03d}".format(self.img.getFrame()) + '.png'
        frame_file_path = os.path.join(dir_path, frame_file_name)

        # Save the frame to disk
        saveImage(frame_file_path, self.img.getFrame())

        print('Frame {:.1f} saved to: {:s}'.format(self.img.getFrame(), frame_file_path))

    def makeNewPlatepar(self):
        """ Make a new platepar from the loaded one, but set the parameters from the config file. """

        # Update the location from the config file
        self.platepar.lat = self.config.latitude
        self.platepar.lon = self.config.longitude
        self.platepar.elev = self.config.elevation

        # Update image resolution from config
        self.platepar.X_res = self.config.width
        self.platepar.Y_res = self.config.height

        # Set the default vignetting coefficient scaled for this resolution
        self.platepar.addVignettingCoeff(use_flat=self.config.use_flat)

        # Set the camera gamma from the config file
        self.platepar.gamma = self.config.gamma

        # Estimate the scale
        scale_x = self.config.fov_w/self.config.width
        scale_y = self.config.fov_h/self.config.height
        self.platepar.F_scale = 1.0/((scale_x + scale_y)/2)

        # The model of the distortion from the config file, with the coefficients reset
        applyPlateparModel(self.platepar, plateparModel(self.config), reset_params=True)
        self.resetCoeffStash()
        self.dist_type_index = self.platepar.distortion_type_list.index(self.platepar.distortion_type)


        # Set station ID
        self.platepar.station_code = self.config.stationID

        # Get the FOV centre if the image handle is available so the time can be extracted
        if hasattr(self, 'img_handle') and self.img_handle is not None:

            # Get reference RA, Dec of the image centre
            (
                self.platepar.RA_d, 
                self.platepar.dec_d, 
                self.platepar.rotation_from_horiz, 
                self.lenses
            ) = self.getFOVcentre()

            # Recalculate reference alt/az, with the refraction setting of the platepar as getFOVcentre
            self.platepar.az_centre, self.platepar.alt_centre = self.platepar.computeRefAltAz()


        # Check that the calibration parameters are within the nominal range
        self.checkParamRange()

        # Compute the position angle
        self.platepar.pos_angle_ref = rotationWrtHorizonToPosAngle(self.platepar,
                                                                   self.platepar.rotation_from_horiz)

        self.platepar.auto_check_fit_refined = False
        self.platepar.auto_recalibrated = False

        # Indicate that this is the first fit of the platepar
        self.first_platepar_fit = True

        # Reset paired stars
        self.paired_stars = PairedStars()
        self.residuals = None

        # Indicate that a new platepar is being made
        self.new_platepar = True
        self.platepar_modified = True

        if hasattr(self, 'tab'):
            self.tab.param_manager.updatePlatepar()
            self.updateLeftLabels()
            self.updateStars()
            self.updateDistortion()


    def usingUWOData(self):
        """ Return True if using any UWO instrument data. """

        if self.img_handle is None:
            return False

        if self.img_handle.input_type == 'images':
            if self.img_handle.uwo_png_mode:
                return True

        elif self.img_handle.input_type == 'vid':
                return True

        return False


    def loadFlat(self, force_dialog=False):
        """ Open a file dialog and ask user to load a flat field. """

        file_names_to_check = [
            self.config.flat_file
            ]
        
        # If we're running in the UWO mode or using a .vid file, add the UWO flat file name
        if self.usingUWOData():
            file_names_to_check.append('flat.png')

        # Check if any of the flat files exist in the folder
        initial_file = None
        for file_name in file_names_to_check:
            if file_name in os.listdir(self.dir_path):
                initial_file = os.path.join(self.dir_path, file_name)
                break


        # If using UWO files, automatically load the flat file and skip the dialog
        if not force_dialog and self.usingUWOData() and initial_file is not None:
            flat_file = initial_file

        else:

            if initial_file is None:
                initial_file = self.dir_path

            # Open the file dialog to select the flat field file
            flat_file = QtWidgets.QFileDialog.getOpenFileName(self, "Select the flat field file", initial_file,
                                                    "Image files (*.png *.jpg *.bmp);;All files (*)")[0]

        if not flat_file:
            return False, None

        print("Loading the flat file:", flat_file)

        try:
            # Load the flat, byteswap the flat if vid file is used or UWO png
            flat = loadFlat(*os.path.split(flat_file), dtype=self.img.data.dtype,
                      byteswap=self.img_handle.byteswap)

            # The raw flat too, as the flat is made from it again when a dark is applied (flatbiassub)
            flat.flat_img = np.swapaxes(flat.flat_img, 0, 1)
            flat.flat_img_raw = np.swapaxes(flat.flat_img_raw, 0, 1)

            print("Flat loaded successfully!")
            
        except Exception as e:
            
            print("Loading the flat failed with error: " + repr(e))
            print()
            print(*traceback.format_exception(*sys.exc_info()))

            qmessagebox(title='Flat field file error',
                message='Flat could not be loaded!',
                message_type="error")

            return False, None

        # Check if the size of the file matches
        if self.img.data.shape != flat.flat_img.shape:
            qmessagebox(title='Flat field file error',
                        message='The size of the flat field does not match the size of the image!',
                        message_type="error")

            flat = None

        # Check if the flat field was successfully loaded
        if flat is None:
            qmessagebox(title='Flat field file error',
                        message='The file you selected could not be loaded as a flat field!',
                        message_type="error")

        return flat_file, flat


    def loadDark(self, force_dialog=False):
        """ Open a file dialog and ask user to load a dark frame. """

        file_names_to_check = [
            self.config.dark_file
            ]

        # If we're running in the UWO mode or using a .vid file, add the UWO dark file name
        if self.usingUWOData():
            file_names_to_check.append('bias.png')
            file_names_to_check.append('dark.png')

        # Locate the dark frame file in the folder
        initial_file = None
        for file_name in file_names_to_check:
            if file_name in os.listdir(self.dir_path):
                initial_file = os.path.join(self.dir_path, file_name)
                break

        # If using UWO files, automatically load the dark file and skip the dialog
        if not force_dialog and self.usingUWOData() and (initial_file is not None):
            dark_file = initial_file

        else:

            if initial_file is None:
                initial_file = self.dir_path

            # Open the file dialog to select the dark frame file
            dark_file = QtWidgets.QFileDialog.getOpenFileName(self, "Select the dark frame file",
                initial_file, "Image files (*.png *.jpg *.bmp *.nef *.cr2);;All files (*)")[0]

        if not dark_file:
            return False, None

        print("Loading the dark frame file:", dark_file)

        try:

            # Load the dark
            dark = loadDark(*os.path.split(dark_file), dtype=self.img.data.dtype, \
                                  byteswap=self.img_handle.byteswap)
            
            print("Dark loaded successfully!")

        except Exception as e:

            print("Loading the dark failed with error: " + repr(e))
            print()
            print(*traceback.format_exception(*sys.exc_info()))

            qmessagebox(title='Dark frame error',
                        message='Dark frame could not be loaded!',
                        message_type="error")

            return False, None

        dark = dark.astype(self.img.data.dtype).T

        # Check if the size of the file matches
        if self.img.data.shape != dark.shape:
            print()
            print('Size of the dark frame:', dark.shape)
            print('Size of the image:', self.img.data.shape)
            qmessagebox(title='Dark field file error',
                        message='The size of the dark frame does not match the size of the image!',
                        message_type="error")

            dark = None

        # Check if the dark frame was successfully loaded
        if dark is None:
            qmessagebox(title='Dark field file error',
                        message='The file you selected could not be loaded as a dark field!',
                        message_type="error")

        return dark_file, dark


    def addCentroid(self, frame, x_centroid, y_centroid, mode=1, 
                    background_intensity=0, snr=1, saturated=False, fragment_id=0, measured=True):
        """
        Adds or modifies the pick of a fragment at given frame with given information

        Arguments:
            frame: [int] Frame to add/modify pick to.
            x_centroid: [float] x coordinate of pick.
            y_centroid: [float] y coordinate of pick.

        Keyword arguments:
            mode: [0 or 1] The mode of the pick, 0 is yellow, 1 is red.
            background_intensity: [float] Background intensity of the pick.
            snr: [float] Signal to noise ratio of the pick.
            saturated: [bool] Whether the pick is saturated.
            fragment_id: [int] Number of the fragment. 0 by default (the main fragment).
            measured: [bool] The S/N and the saturation were measured at this position. If not, a pick which exists
                keeps its own. True by default.

        """
        print('Added centroid{:s} at ({:.2f}, {:.2f}) on frame {:d}'.format(
            ' of fragment {:d}'.format(fragment_id) if fragment_id else '', x_centroid, y_centroid, frame))

        pick = self.getCurrentPick(fragment_id)
        if pick:
            pick['x_centroid'] = x_centroid
            pick['y_centroid'] = y_centroid
            pick['mode'] = mode

            # Without photometry, the S/N and the saturation are those of the click. With it, they were measured on
            #   the coloured pixels, also if the pick was loaded from a file, which does not have the pixels. A
            #   position set by hand has no measurement of its own
            loaded_photometry = (pick.get('photometry_pixels') is None) and ((pick.get('intensity_sum') or 1) > 1)
            if measured and (not self.pickPixels(pick)) and (not loaded_photometry):
                pick['snr'] = snr
                pick['saturated'] = saturated

        else:
            pick = {'x_centroid': x_centroid,
                    'y_centroid': y_centroid,
                    'mode': mode,
                    'intensity_sum': 1,
                    'photometry_pixels': None,
                    'background_intensity': background_intensity,
                    'snr': snr,
                    'saturated': saturated}
            self.fragmentPicks(fragment_id)[frame] = pick

        # The sequence of the DFN shutter is read from the main fragment
        if fragment_id == 0:
            self.tab.debruijn.modifyRow(frame, mode)

        self.updateGreatCircle()

        # Update Kalman/ASTRA Ready status if instance exists
        if hasattr(self, 'astra_dialog') and self.astra_dialog is not None:
            self.checkASTRACanRun()
            self.checkKalmanCanRun()

    def removeCentroid(self, frame, fragment_id=0):
        """
        Removes the pick from given frame if it is there

        Arguments:
            frame: [int] frame to remove pick from

        Keyword arguments:
            fragment_id: [int] Number of the fragment. 0 by default (the main fragment).

        """
        pick = self.getCurrentPick(fragment_id)
        if pick and pick['x_centroid']:
            print('Removed centroid{:s} at ({:.2f}, {:.2f}) on frame {:d}'.format(
                ' of fragment {:d}'.format(fragment_id) if fragment_id else '', pick['x_centroid'],
                pick['y_centroid'], self.img.getFrame()))

            pick['x_centroid'] = None
            pick['y_centroid'] = None
            pick['mode'] = None

            # The annotations belong to the removed pick
            for key in ('flare', 'trajectory_use', 'note'):
                pick.pop(key, None)

            if fragment_id == 0:
                self.tab.debruijn.removeRow(frame)

            self.updateGreatCircle()

        # Update Kalman/ASTRA Ready status if instance exists
        if hasattr(self, 'astra_dialog') and self.astra_dialog is not None:
            self.checkASTRACanRun()
            self.checkKalmanCanRun()


    def centroid(self, prev_x_cent=None, prev_y_cent=None):
        """ Find the centroid of the star clicked on the image. """

        self.updateBottomLabel()
        # If the centroid from the previous iteration is given, use that as the centre
        if (prev_x_cent is not None) and (prev_y_cent is not None):
            mouse_x = prev_x_cent
            mouse_y = prev_y_cent

        else:
            mouse_x = self.mouse_x - 0.5
            mouse_y = self.mouse_y - 0.5

        # Check if the mouse was pressed outside the FOV
        if mouse_x is None:
            return None, None, None, None, None, None

        ### Extract part of image around the mouse cursor ###
        ######################################################################################################

        # Outer circle radius
        outer_radius = self.star_aperture_radius*2

        # Keep the aperture radius and the gamma of this measurement, for the noise of a pick made with it (the
        #   radius can be changed with the mouse wheel and the gamma in the Star Detection tab before the pairing)
        self.centroid_aperture_radius = self.star_aperture_radius
        self.centroid_gamma = self.config.gamma

        x_min = int(round(mouse_x - outer_radius))
        if x_min < 0: x_min = 0

        x_max = int(round(mouse_x + outer_radius))
        if x_max > self.platepar.X_res - 1:
            x_max = self.platepar.X_res - 1

        y_min = int(round(mouse_y - outer_radius))
        if y_min < 0: y_min = 0

        y_max = int(round(mouse_y + outer_radius))
        if y_max > self.platepar.Y_res - 1:
            y_max = self.platepar.Y_res - 1

        # Crop the image for centroiding
        # In SkyFit mode: use avepixel for FF files to match calstars extraction
        # In ManualReduction mode: use current displayed frame (individual frame data)
        if self.mode == 'skyfit' and hasattr(self.img_handle, 'ff') and self.img_handle.ff is not None:
            # For FF files in SkyFit mode, use avepixel (same as calstars extraction)
            avepixel_data = self.img_handle.ff.avepixel.T
            # Apply dark and flat if available (same processing as displayed image)
            if self.dark is not None:
                avepixel_data = applyDark(avepixel_data, self.dark)
            if self.flat_struct is not None:
                avepixel_data = applyFlat(avepixel_data, self.flat_struct)
            full_img_T = avepixel_data
            img_crop_orig = avepixel_data[x_min:x_max, y_min:y_max]
        else:
            # For ManualReduction mode or non-FF inputs, use the current displayed image
            full_img_T = self.img.data
            img_crop_orig = self.img.data[x_min:x_max, y_min:y_max]

        # Perform gamma correction
        img_crop = gammaCorrectionImage(img_crop_orig, self.config.gamma,
                                        bp=0, wp=(2**self.config.bit_depth - 1), out_type=np.float32)


        ######################################################################################################

        ### Estimate the background ###
        ######################################################################################################

        # Create an image mask with the same size as the cropped image
        annulus_mask = np.zeros_like(img_crop)
        aperture_mask = np.zeros_like(img_crop)

        # Create a circular mask
        for i in range(img_crop.shape[0]):
            for j in range(img_crop.shape[1]):

                # Calculate distance of pixel from centre of the cropped image
                i_rel = i - img_crop.shape[0]/2
                j_rel = j - img_crop.shape[1]/2
                pix_dist = math.sqrt(i_rel**2 + j_rel**2)

                # Take only those pixels between the inner and the outer circle
                if (pix_dist <= outer_radius) and (pix_dist > self.star_aperture_radius):
                    annulus_mask[i, j] = 1

                # Take only those pixels within the star aperture radius
                if pix_dist <= self.star_aperture_radius:
                    aperture_mask[i, j] = 1


        # Compute the median of the pixels in the aperture mask as the background
        bg_median = np.median(img_crop[annulus_mask == 1])

        # Compute the standard deviation of the pixels in the aperture mask
        bg_std = np.std(img_crop[annulus_mask == 1])


        ######################################################################################################


        ### Check for saturation ###
        ######################################################################################################
        # If 10 or more pixels are saturated (within 2% of the maximum value), mark the pick as saturated

        # Count the number of pixels above the saturation threshold (original non-gramma corrected image)
        # Apply the mask to only include the pixels within the star aperture radius
        saturated_count = np.sum(img_crop_orig[aperture_mask == 1] > self.saturation_threshold)

        # print("Saturation threshold: {:.2f}, count: {:d}".format(self.saturation_threshold, saturated_count))

        # If 2 or more pixels are saturated, mark the pick as saturated
        min_saturated_px_count = 2
        if saturated_count >= min_saturated_px_count:
            saturated = True
        else:
            saturated = False

        ######################################################################################################


        ### Calculate the centroid using a center of mass method ###
        ######################################################################################################
        x_acc = 0
        y_acc = 0
        source_intens = 0
        source_px_count = 0

        for i in range(img_crop.shape[0]):
            for j in range(img_crop.shape[1]):

                # Calculate distance of pixel from centre of the cropped image
                i_rel = i - img_crop.shape[0]/2
                j_rel = j - img_crop.shape[1]/2
                pix_dist = math.sqrt(i_rel**2 + j_rel**2)

                # Take only those pixels between the inner and the outer circle
                if pix_dist <= self.star_aperture_radius:
                    x_acc += i*(img_crop[i, j] - bg_median)
                    y_acc += j*(img_crop[i, j] - bg_median)
                    source_intens += img_crop[i, j] - bg_median
                    source_px_count += 1

        if source_intens > 0:
            x_centroid = x_acc/source_intens + x_min
            y_centroid = y_acc/source_intens + y_min
        else:
            x_centroid = mouse_x
            y_centroid = mouse_y

        ######################################################################################################

        ### Calculate the FWHM ###

        # Convert centroid to cropped image coordinates
        x_centroid_crop = x_centroid - x_min
        y_centroid_crop = y_centroid - y_min

        # Initialize moment accumulators
        moment_x = 0.0
        moment_y = 0.0
        total_flux = 0.0

        for i in range(img_crop.shape[0]):
            for j in range(img_crop.shape[1]):
                i_rel = i - img_crop.shape[0]/2
                j_rel = j - img_crop.shape[1]/2
                pix_dist = math.sqrt(i_rel**2 + j_rel**2)

                if pix_dist <= self.star_aperture_radius:
                    net_flux = img_crop[i, j] - bg_median
                    if net_flux > 0:
                        dx = i - x_centroid_crop
                        dy = j - y_centroid_crop
                        moment_x += net_flux*dx**2
                        moment_y += net_flux*dy**2
                        total_flux += net_flux

        # Compute sigma and FWHM
        fwhm_x = fwhm_y = fwhm = 0
        if total_flux > 0:

            # Compute the standard deviations in x and y directions
            sigma_x = math.sqrt(moment_x/total_flux)
            sigma_y = math.sqrt(moment_y/total_flux)

            # Compute the circular sigma
            sigma = math.sqrt((moment_x + moment_y)/(2*total_flux))

            # Compute a circular FWHM
            fwhm = 2.355*sigma

        ######################################################################################################


        # ######################################################################################################

        # # Left - image, right - horizontal profile of the star
        # plt.figure(figsize=(12, 6))

        # # Plot the image
        # plt.subplot(1, 2, 1)

        # # Plot a background-subtracted cropped image (colormap red for above zero and blue for below zero)
        # img_ax = plt.imshow(img_crop - bg_median, cmap='bwr')

        # # Plot a circle with the radius of the star aperture
        # circle = plt.Circle((img_crop.shape[1]/2, img_crop.shape[0]/2), self.star_aperture_radius, color='black', fill=False, label='Aperture')
        # plt.gca().add_artist(circle)

        # # Plot the centroid location
        # plt.scatter(y_centroid - y_min, x_centroid - x_min, color='black', s=100, marker='x', label='Centroid')

        # # Plot the sigma as the radius around the centroid
        # circle = plt.Circle((y_centroid - y_min, x_centroid - x_min), sigma, color='orange', fill=False, label='1 Sigma')
        # plt.gca().add_artist(circle)

        # # Plot the FWHM as the radius around the centroid
        # circle = plt.Circle((y_centroid - y_min, x_centroid - x_min), fwhm/2, color='green', fill=False, label='FWHM')
        # plt.gca().add_artist(circle)

        # plt.legend()

        # # Add a colorbar on the brightness of the image
        # plt.colorbar(img_ax, label='Brightness')

        # plt.gca().invert_yaxis()
        # plt.gca().invert_xaxis()


        # # Plot the horizontal profile of the star
        # plt.subplot(1, 2, 2)

        # # Compute the horizontal profile of the star
        # # Cut the image horizontally at the centroid (y_centroid)
        # horizontal_profile = img_crop[int(round(x_centroid - x_min)), :]
        # plt.plot(horizontal_profile - bg_median, label='Horizontal profile')

        # # Plot the background level
        # plt.axhline(y=0, color='black', linestyle='--', label='Background level')

        # # Plot the centroid location
        # plt.axvline(x=y_centroid - y_min, color='black', linestyle=':', label='Centroid')

        # # Plot the FWHM as the radius around the centroid
        # plt.axvline(x=y_centroid - y_min - fwhm/2, color='green', linestyle=':', label='FWHM')
        # plt.axvline(x=y_centroid - y_min + fwhm/2, color='green', linestyle=':')

        # # Plot the sigma as the radius around the centroid
        # plt.axvline(x=y_centroid - y_min - sigma, color='orange', linestyle=':', label='1 Sigma')
        # plt.axvline(x=y_centroid - y_min + sigma, color='orange', linestyle=':')

        # plt.legend()


        # plt.show()

        # ######################################################################################################


        # Compute background-limited SNR from the empirically measured empty-sky aperture noise (cached per
        #   image, radius and gamma), falling back to white-noise annulus scaling when it cannot be measured
        bg_std_ann = annulusSkyStd(img_crop.T, img_crop.shape[0]/2.0, img_crop.shape[1]/2.0,
            self.star_aperture_radius, outer_radius)
        noise_per_std = self.limitingMagnitudeApertureNoise(full_img_T.T, self.star_aperture_radius,
            gamma=self.config.gamma)
        if np.isfinite(noise_per_std) and np.isfinite(bg_std_ann) and (bg_std_ann > 0):
            noise_bg = noise_per_std*bg_std_ann
        else:
            noise_bg = None
        bg_px_count = int(np.count_nonzero(annulus_mask == 1))
        snr = regionBackgroundSNR(source_intens, source_px_count,
            bg_std_ann if np.isfinite(bg_std_ann) else bg_std,
            bg_px_count=bg_px_count, noise_bg=noise_bg)

        # Debug print
        if prev_x_cent is not None:
            print('Centroid at ({:7.2f}, {:7.2f}), FWHM {:5.2f}, intensity {:9d}, SNR {:6.2f}, saturated: {}'.format(
                x_centroid, y_centroid, fwhm, int(source_intens), snr, saturated))

        return x_centroid, y_centroid, fwhm, source_intens, snr, saturated


    def isCentroidInAperture(self, x_centroid, y_centroid, x_aperture, y_aperture):
        """ Check if a centroid is in the aperture (the inner circle of the cursor) in which it was measured. It says so
            on the terminal if it isn't.

            Pixels darker than the background have negative weights in the centre of mass. If the source is faint, they
            can nearly cancel the pixels of the source, which puts the centre of mass far away from the aperture.

        Arguments:
            x_centroid: [float] X coordinate of the centroid.
            y_centroid: [float] Y coordinate of the centroid.
            x_aperture: [float] X coordinate of the position given to the centroiding.
            y_aperture: [float] Y coordinate of the position given to the centroiding.

        Return:
            [bool] True if the centroid can be used.
        """

        # The aperture is centred on whole pixels, which is up to 0.7 px away from the given position
        if np.hypot(x_centroid - x_aperture, y_centroid - y_aperture) <= self.star_aperture_radius + 1:
            return True

        print("Skipping detection: the centroid ({:.1f}, {:.1f}) is outside the aperture, the source is too faint or "
              "larger than the aperture. {:s} + click sets the position by hand.".format(x_centroid, y_centroid,
                                                                                         self.ctrl_label))

        return False


    def updateGreatCircle(self):
        """ Fits a great circle to the picks of every fragment. """

        # Once there are other fragments, tell the main fragment line from theirs with the colour of its markers
        additional_picks = {fragment_id: self.goodPicks(fragment_id) for fragment_id in self.fragment_picks}
        main_color = FRAGMENT_COLORS[0] if any(additional_picks.values()) else GREAT_CIRCLE_COLOR
        self.great_circle_line.setPen(pg.mkPen(main_color, style=QtCore.Qt.PenStyle.DotLine))

        # The picks of the main fragment marked as not used in its trajectory are left out of the fit
        self.drawGreatCircle(self.great_circle_line, {frame: pick for frame, pick in self.goodPicks(0).items()
                                                      if pick.get('trajectory_use', True)})

        # The lines of the fragments which have no picks any more are removed
        for fragment_id in set(self.fragment_great_circle_lines).union(additional_picks):
            self.drawGreatCircle(self.fragmentGreatCircleLine(fragment_id), additional_picks.get(fragment_id, {}))


    def fragmentGreatCircleLine(self, fragment_id):
        """ The great circle line of an additional fragment, in the colour of its markers. It is made when it is needed
            for the first time.

        Arguments:
            fragment_id: [int] Number of the fragment, 1 or more.

        Return:
            [pg.PlotCurveItem] The line.
        """

        if fragment_id not in self.fragment_great_circle_lines:

            color, _, repeat = fragmentStyle(fragment_id)
            line = pg.PlotCurveItem(pen=pg.mkPen(color, style=FRAGMENT_LINES[repeat%len(FRAGMENT_LINES)][0]))

            # The lines are shown and hidden with the one of the main fragment
            line.setParentItem(self.great_circle_line)
            self.fragment_great_circle_lines[fragment_id] = line

        return self.fragment_great_circle_lines[fragment_id]


    def drawGreatCircle(self, line, good_picks):
        """ Fits a great circle to the given picks and draws it, or leaves the line empty if there are too few.

        Arguments:
            line: [pg.PlotCurveItem] Line to draw the great circle on.
            good_picks: [dict] Picks to fit, as {frame: pick}.

        """

        # Remove the old great circle
        line.clear()

        # If there are at least 2 picks, fit a great circle to the picks
        # If ground points are measured, don't fit the great circle
        if (len(good_picks) > 1) and (not self.meas_ground_points):

            # Sort picks by frame
            good_picks = collections.OrderedDict(sorted(good_picks.items(), key=lambda t: t[0]))

            # Extract X, Y data
            frames = np.array(list(good_picks.keys()))
            x_data = [pick['x_centroid'] for frame, pick in good_picks.items()]
            y_data = [pick['y_centroid'] for frame, pick in good_picks.items()]


            # Compute RA/Dec of the pick if the platepar is available
            if self.platepar is not None:

                # Compute time data
                time_data = [self.img_handle.currentFrameTime(frame_no=frame) for frame in frames]

                # Compute measured RA/Dec from image coordinates
                _, ra_data, dec_data, _ = xyToRaDecPP(time_data, x_data, \
                    y_data, np.ones_like(x_data), self.platepar, measurement=True, \
                    extinction_correction=False, precompute_pointing_corr=True)

                cartesian_points = []

                # Convert equatorial coordinates to a unit direction vector in the ECI frame
                for ra, dec in zip(ra_data, dec_data):

                    vect = vectNorm(raDec2Vector(ra, dec))

                    if np.any(np.isnan(vect)):
                        continue

                    cartesian_points.append(vect)

                cartesian_points = np.array(cartesian_points)

                # Fit a great circle through observations
                x_arr, y_arr, z_arr = cartesian_points.T
                coeffs, theta0, phi0 = fitGreatCircle(x_arr, y_arr, z_arr)

                # # Find the great circle phase angle at the middle of the observation
                # ra_mid = np.mean(ra_data)
                # dec_mid = np.mean(dec_data)
                # ra_list_temp = [ra_data[0], ra_mid, ra_data[-1]]
                # dec_list_temp = [dec_data[0], dec_mid, dec_data[-1]]
                # gc_phases = []

                # for ra, dec in zip(ra_list_temp, dec_list_temp):
                #     x, y, z = raDec2Vector(ra, dec)
                #     theta, phi = cartesianToPolar(x, y, z)
                #     gc_phase = (greatCirclePhase(theta, phi, theta0, phi0)[0])%(2*np.pi)

                #     gc_phases.append(gc_phase)

                # gc_phase_first, gc_phase_mid, gc_phase_last = gc_phases

                # # Get the correct angle order (in the clockwise order: first, mid, last)
                # if isAngleBetween(gc_phase_first, gc_phase_last, gc_phase_mid):
                #     gc_phase_first, gc_phase_last = gc_phase_last, gc_phase_first

                # # Generate a list of phase angles which are +/- 45 degrees from the middle phase and at least
                # # 15 deg from the start and end phases
                # gc_phase_min = gc_phase_mid - np.radians(45)
                # gc_phase_max = gc_phase_mid + np.radians(45)
                # if isAngleBetween(gc_phase_first, gc_phase_min, gc_phase_mid):
                #     gc_phase_min = gc_phase_first - np.radians(15)
                # if isAngleBetween(gc_phase_mid, gc_phase_max, gc_phase_last):
                #     gc_phase_max = gc_phase_last + np.radians(15)

                # # Generate a list of phase angles
                # phase_angles = np.linspace(gc_phase_min, gc_phase_max, 1000)

                # Generate a list of phase angles (full circle)
                phase_angles = np.linspace(0, 2*np.pi, 1000)

                
                # Sample the great circle
                x_array, y_array, z_array = greatCircle(phase_angles, theta0, phi0)

                if isinstance(x_array, float):
                    x_array = [x_array]
                    y_array = [y_array]
                    z_array = [z_array]

                # Keep only the arc not farther from the FOV centre than the image corners, as the distortion
                #   folds the rest of the circle back into the image. The picks are always within the arc, also
                #   if the distortion is not valid in the corners (a lens which does not fill the image)
                jd_now = datetime2JD(self.img_handle.currentFrameTime(dt_obj=True))
                x_res, y_res = self.platepar.X_res, self.platepar.Y_res
                _, ra_fov, dec_fov, _ = xyToRaDecPP(5*[jd_now], [x_res/2, 0, x_res, 0, x_res], \
                    [y_res/2, 0, 0, y_res, y_res], np.ones(5), self.platepar, extinction_correction=False, \
                    jd_time=True)
                centre, *corners = [raDec2Vector(ra, dec) for ra, dec in zip(ra_fov, dec_fov)]
                keep = np.flatnonzero(np.dot(np.c_[x_array, y_array, z_array], centre) \
                    >= np.min(np.dot(np.vstack([corners, cartesian_points]), centre)))
                x_array, y_array, z_array = x_array[keep], y_array[keep], z_array[keep]

                # Compute RA/Dec of every points
                ra_array = []
                dec_array = []
                for x, y, z in zip(x_array, y_array, z_array):
                    ra, dec = vector2RaDec(np.array([x, y, z]))

                    ra_array.append(ra)
                    dec_array.append(dec)


                ra_array, dec_array = np.array(ra_array), np.array(dec_array)

                # Compute image coordinates. The circle was fitted to measured directions of the picks
                #   (measurement=True above), which are not aberrated, so it is projected the same way
                x_array, y_array = raDecToXYPP(ra_array, dec_array, jd_now, self.platepar, measurement=True)

                # Remove points outside the image
                filter_arr = (x_array >= 0) & (x_array <= self.platepar.X_res) & (y_array >= 0) \
                    & (y_array <= self.platepar.Y_res)
                x_array = x_array[filter_arr]
                y_array = y_array[filter_arr]

                # Break the line wherever samples were removed
                connect = np.append(np.diff(keep[filter_arr]) == 1, False)

                
                line.setData(x=x_array + 0.5, y=y_array + 0.5, connect=connect)


                ### ###



        return None



    def findClosestCatalogStarIndex(self, pos_x, pos_y):
        """ Finds the index of the closest catalog star, geo point, or planet on the image. """

        min_index = 0
        min_dist = np.inf
        min_type = 'catalog'

        # Find the index of the closest catalog star to the given image coordinates
        for i, (x, y) in enumerate(zip(self.catalog_x_filtered, self.catalog_y_filtered)):

            dist = (pos_x - x)**2 + (pos_y - y)**2

            if dist < min_dist:
                min_dist = dist
                min_index = i


        # If geo points are given, choose from them
        if self.geo_points_obj is not None:
            for i, (x, y) in enumerate(zip(self.geo_x, self.geo_y)):

                # Only take the star if it's visible in the FOV
                if not self.geo_filtered_indices[i]:
                    continue

                dist = (pos_x - x)**2 + (pos_y - y)**2

                if dist < min_dist:
                    min_dist = dist
                    min_index = i
                    min_type = 'geo'


        # If planets are visible, check them too
        if hasattr(self, 'planet_data') and self.planet_data:
            for i, (name, x, y, ra, dec, mag) in enumerate(self.planet_data):

                dist = (pos_x - x)**2 + (pos_y - y)**2

                if dist < min_dist:
                    min_dist = dist
                    min_index = i
                    min_type = 'planet'


        return min_type, min_index

    def getMinFitStars(self):
        """ Returns the minimum number of stars needed for the fit. """

        #   - if fitting only the pointing and no scale and no distortion, then require 2 stars
        #   - if the scale is also to be fitted but no distortion, then require 3 stars
        #   - if the distortion is also to be fitted, then require 5 stars
        if self.fit_only_pointing and self.fixed_scale:
            min_stars = 2
        elif self.fit_only_pointing and not self.fixed_scale:
            min_stars = 3
        else:
            min_stars = 5

        return min_stars


    def crossValidatedRMSD(self, n_folds=5, min_stars=50):
        """ K-fold cross-validated, per-star image RMSD (px).

        Splits the matched pairs into n_folds groups; for each group, fits the platepar on the
        other folds and measures the per-star RMSD on the held-out group, then averages. This
        is an honest "how well does the fit generalise to stars it was not fit on" number -- the
        gap between it and the in-sample RMSD is a direct overfitting check (a flexible model
        that fits centroid noise will show a large gap).

        The live platepar is NOT modified. Interactive-tool feature only; the batch RMS pipeline
        does not pay this cost. Returns (held_out_rmsd_px, n_folds_used) or None if there are too
        few stars to split meaningfully.
        """

        import io as _io
        import contextlib as _ctx

        img_stars = np.array(self.paired_stars.imageCoords())
        catalog_stars = np.array(self.paired_stars.skyCoords())
        n = len(img_stars)

        # Need enough stars that a fold still has plenty to fit and the held-out RMSD is stable
        min_fit = self.getMinFitStars()
        if (n < min_stars) or (n < (min_fit + 1)*2):
            return None

        n_folds = int(min(n_folds, n // max(min_fit + 1, 1)))
        if n_folds < 2:
            return None

        jd = date2JD(*self.img_handle.currentTime())

        rng = np.random.RandomState(0)  # deterministic across calls
        folds = np.array_split(rng.permutation(n), n_folds)

        held_sq = []
        for k in range(n_folds):
            test = folds[k]
            train = np.concatenate([folds[j] for j in range(n_folds) if j != k])
            if len(train) < min_fit:
                return None

            pp = copy.deepcopy(self.platepar)
            try:
                # Suppress the per-fit console spam from the fold fits
                with _ctx.redirect_stdout(_io.StringIO()):
                    if (not self.fit_only_pointing) and self.occam_lens:
                        fitAstrometryOccam(pp, jd, img_stars[train], catalog_stars[train])
                    else:
                        pp.fitAstrometry(jd, img_stars[train], catalog_stars[train],
                                         first_platepar_fit=False,
                                         fit_only_pointing=self.fit_only_pointing,
                                         fixed_scale=self.fixed_scale)
            except Exception:
                return None

            cat_x, cat_y, _ = getCatalogStarsImagePositions(catalog_stars[test], jd, pp)
            dx = cat_x - img_stars[test][:, 0]
            dy = cat_y - img_stars[test][:, 1]
            held_sq.extend((dx**2 + dy**2).tolist())

        if not held_sq:
            return None

        return float(np.sqrt(np.mean(held_sq))), n_folds


    def reportOverfit(self, in_sample_rmsd):
        """ Run the held-out (cross-validated) RMSD overfitting check and print the breakdown to
            the console. Runs automatically as part of every fit (see fitPickedStars).

        Arguments:
            in_sample_rmsd: [float] The in-sample reverse-mapping RMSD (px) of the current fit, used
                as the reference the held-out RMSD is compared against.

        Returns:
            bool: True if the fit looks like it is overfitting (held-out RMSD much worse than
                in-sample), False otherwise -- including when there are too few stars to evaluate,
                in which case nothing is flagged.
        """

        result = self.crossValidatedRMSD()
        if result is None:
            print("  Overfitting check: not enough matched pairs for a stable held-out RMSD "
                  "(have {}).".format(len(self.paired_stars)))
            return False

        cv_rmsd, n_folds = result
        gap = cv_rmsd - in_sample_rmsd
        overfit = gap > 0.5*in_sample_rmsd + 0.05

        print("  Held-out RMSD ({:d}-fold CV): {:.3f} px   in-sample: {:.3f} px   gap: {:+.3f} px"
              .format(n_folds, cv_rmsd, in_sample_rmsd, gap))
        if overfit:
            print("  -> large gap: the fit may be OVERFITTING (model too flexible for this many stars).")
        else:
            print("  -> gap is small: the fit generalises well (not overfitting).")

        return overfit


    def fitPairs(self, jd):
        """ Fit the platepar to the paired stars, ground references and solar system bodies.

            The fit models the annual aberration (Platepar.fitAstrometry turns it on where it fits), and the
            plate coordinates of the ground references depend on it: the aberration that the plate applies is
            taken out of them (see targetRaDecToPlateRaDec). So they are prepared for the model of the fit
            before they are taken as fit inputs, whatever the model of the platepar before the fit. For a
            platepar fitted before the aberration was modelled they would otherwise keep the aberration, and
            the fit would apply it on top (up to 20.5 arcsec). After the fit they follow the platepar again.

        Arguments:
            jd: [float] Julian date of the image that is fitted.

        Return:
            (img_stars, catalog_stars): [tuple of ndarrays] The image coordinates (x, y, intensity) and the
                sky coordinates (ra, dec, mag) of the pairs, the latter for the platepar after the fit.
        """

        # The ground references prepared for the model of the fit, with the aberration modelled. Only the
        #   station and the refraction and aberration settings of the platepar are used for them, and the
        #   platepar keeps its own model until the fit changes it
        if self.geo_points_obj is not None:
            pp_fit_model = copy.copy(self.platepar)
            pp_fit_model.aberration = True
            self.geo_points_obj.update(pp_fit_model, jd)

        # Extract paired catalog stars and image coordinates separately
        img_stars = np.array(self.paired_stars.imageCoords())
        catalog_stars = np.array(self.paired_stars.skyCoords())

        # Fit the platepar to the pairs. Then the ground references follow the model of the platepar, which a
        #   fit that fails leaves as it was
        try:
            if (not self.fit_only_pointing) and self.occam_lens:

                # Tell the user how well the stars determine the lens, which the residuals do not show
                lens_msg = str(fitAstrometryOccam(self.platepar, jd, img_stars, catalog_stars,
                    fit_by='SkyFit2'))
                print(lens_msg)
                self.status_bar.showMessage(lens_msg)

            else:
                self.platepar.fitAstrometry(jd, img_stars, catalog_stars,
                    first_platepar_fit=self.first_platepar_fit, fit_only_pointing=self.fit_only_pointing,
                    fixed_scale=self.fixed_scale, fit_by='SkyFit2')

        finally:
            if self.geo_points_obj is not None:
                self.geo_points_obj.update(self.platepar, jd)

        return img_stars, np.array(self.paired_stars.skyCoords())


    def fitPickedStars(self):
        """ Fit stars that are manually picked. The function first only estimates the astrometry parameters
            without the distortion, then just the distortion parameters, then all together.

        """

        # Check if there are enough stars for the fit
        min_stars = self.getMinFitStars()
        if len(self.paired_stars) < min_stars:

            qmessagebox(title='Number of stars',
                        message="At least {:d} paired stars are needed to do the fit!".format(min_stars),
                        message_type="warning")

            return self.platepar

        # Show busy state on button
        self.tab.param_manager.setFitButtonBusy(True)
        QtWidgets.QApplication.processEvents()

        print()
        print("----------------------------------------")
        print("Fitting platepar...")

        # Get the Julian date of the image that's being fit
        jd = date2JD(*self.img_handle.currentTime())

        # A fit from scratch replaces the whole distortion model, so stashed coefficients are stale
        if self.first_platepar_fit:
            self.resetCoeffStash()

        # Fit the platepar to paired stars, with the paired catalog stars and image coordinates separately
        try:
            img_stars, catalog_stars = self.fitPairs(jd)

        # Pairs which make no sense give no lens, and the platepar is left as it was
        except OccamLensError as e:
            self.tab.param_manager.setFitButtonBusy(False)
            self.status_bar.showMessage(str(e))
            qmessagebox(title='Occam-Bayes lens', message="{}.".format(e), message_type="warning")

            return self.platepar

        # The Occam-Bayes lens is always fitted from scratch
        if self.occam_lens:
            self.resetCoeffStash()

        self.first_platepar_fit = False
        self.platepar_modified = True

        # Tell the user when there were too few stars for the distortion and only the pointing was fitted. The
        #   Occam-Bayes lens always fits the distortion
        min_distortion_stars = self.platepar.poly_length + 1
        if (not self.fit_only_pointing) and (not self.occam_lens) and (len(img_stars) < min_distortion_stars):
            too_few_msg = "Only the pointing was fitted: the {:s} distortion needs at least {:d} stars, {:d} " \
                "are paired".format(self.platepar.distortion_type, min_distortion_stars, len(img_stars))
            print(too_few_msg)
            self.status_bar.showMessage(too_few_msg)

        # Show platepar parameters
        print()
        print(self.platepar)

        ### Calculate the fit residuals for every fitted star ###

        # Get image coordinates of catalog stars
        catalog_x, catalog_y, catalog_mag = getCatalogStarsImagePositions(catalog_stars, jd, self.platepar)

        print()
        print("Image time =", self.img_handle.currentTime(dt_obj=True), "UTC")
        print("Image JD = {:.8f}".format(jd))
        print("Image LST = {:.8f}".format(JD2LST(jd, self.platepar.lon)[0]))

        residuals = []

        print()
        print('Residuals')
        print('----------')
        print(
            ' No,       Img X,       Img Y, RA cat (deg), Dec cat (deg),    Cat X,   Cat Y, RA img (deg), Dec img (deg), Err amin,  Err px, Direction,  FWHM,    Mag, -2.5*LSP, Mag err,    SNR, Saturated')

        # Use zeros for photometry residuals if not available or has wrong length
        # (e.g., after auto-fit before photometry fit, or after RANSAC removed stars)
        if self.photom_fit_resids is not None and len(self.photom_fit_resids) == len(catalog_x):
            photom_resids = self.photom_fit_resids
        else:
            photom_resids = [0.0]*len(catalog_x)

        # Get all coordinates from paired stars
        all_coords = self.paired_stars.allCoords()

        # Calculate the distance and the angle between each pair of image positions and catalog predictions
        for star_no, (cat_x, cat_y, cat_coords, paired_stars, mag_err) in enumerate(
            zip(catalog_x, catalog_y, catalog_stars, all_coords, photom_resids)):

            img_x, img_y, fwhm, sum_intens, snr, saturated = paired_stars[0]
            ra, dec, mag = cat_coords

            # Compute magnitude error from background-limited SNR, the flux floor, and zero-point scatter
            if (snr is not None) and np.isfinite(snr) and (snr > 0):
                mag_err = snrMagnitudeError(snr, flux_floor=self.photometryFluxFloor(),
                    systematic=self.platepar.mag_lev_stddev)
            else:
                mag_err = 0.0

            delta_x = cat_x - img_x
            delta_y = cat_y - img_y

            # Compute image residual and angle of the error
            angle = np.arctan2(delta_y, delta_x)
            distance = np.sqrt(delta_x**2 + delta_y**2)

            # Compute the residuals in ra/dec in angular coordinates
            img_time = self.img_handle.currentTime()
            _, ra_img, dec_img, _ = xyToRaDecPP([img_time], [img_x], [img_y], [1], self.platepar, \
                                                extinction_correction=False)

            ra_img = ra_img[0]
            dec_img = dec_img[0]

            # Compute the angular distance in degrees
            angular_distance = np.degrees(angularSeparation(np.radians(ra), np.radians(dec), \
                np.radians(ra_img), np.radians(dec_img)))

            residuals.append([img_x, img_y, angle, distance, angular_distance, fwhm, snr, sum_intens])

            lsp = -2.5*np.log10(sum_intens)

            # Print out the residuals
            print(
                '{:3d}, {:11.6f}, {:11.6f}, {:>12.6f}, {:>+13.6f}, {:8.2f}, {:7.2f}, {:>12.6f}, {:>+13.6f}, {:8.2f}, {:7.2f}, {:+9.1f}, {:5.2f}, {:+6.2f}, {:8.2f}, {:+7.2f}, {:6.1f}, {:9s}'.format(
                    star_no + 1, img_x, img_y, ra, dec, cat_x, cat_y, \
                    ra_img, dec_img, 60*angular_distance, distance, np.degrees(angle),
                    fwhm, mag, lsp, mag_err, snr, str(saturated)
                    )
                )


        # Compute RMSD errors.
        #   rmsd_img    = reverse residual (catalog sky -> image, via x_poly_rev, or with exact_reverse the
        #                 exact inverse of x_poly_fwd), in px
        #   rmsd_angular= forward residual (image -> sky, via x_poly_fwd), in arcmin
        rmsd_angular = 60*RMSD([entry[4] for entry in residuals])
        rmsd_img = RMSD([entry[3] for entry in residuals])

        # Forward/reverse consistency check. The two residuals live in different spaces (reverse
        # is px, forward is angular), so to compare them we convert the forward to a px-equivalent
        # with the reference plate scale (F_scale). That conversion is approximate -- the true
        # scale varies across the FOV by the distortion amount -- but it is plenty for detecting a
        # gross mismatch (a diverged forward mapping is off by huge factors). Used only for the
        # flag below; the reported numbers stay in their natural units.
        rmsd_fwd_px_approx = RMSD([entry[4] for entry in residuals])*self.platepar.F_scale
        fwdrev_mismatch = rmsd_fwd_px_approx > 2.0*rmsd_img + 0.3

        # If the average angular error is larger than 60 arc minutes, report it in degrees
        if rmsd_angular > 60:
            rmsd_angular /= 60
            angular_error_label = 'deg'

        elif rmsd_angular > 0.5:
            angular_error_label = 'arcmin'

        else:
            rmsd_angular *= 60
            angular_error_label = 'arcsec'

        # The GUI shows the plain RMSD; the console carries the full breakdown and the two health
        # checks (forward/reverse consistency and held-out overfitting) that, if tripped, turn the
        # GUI label red.
        print('RMSD: {:.2f} px, {:.2f} {:s}'.format(rmsd_img, rmsd_angular, angular_error_label))

        # Forward/reverse mapping consistency (console detail)
        if fwdrev_mismatch:
            print('  WARNING: forward/reverse mapping mismatch (forward ~{:.2f} px-equivalent vs reverse '
                  '{:.2f} px) -- the distortion mapping is inconsistent; the catalog overlay will be off.'.format(
                      rmsd_fwd_px_approx, rmsd_img))
        else:
            print('  forward/reverse mapping consistent (forward ~{:.2f} px-equivalent vs reverse '
                  '{:.2f} px).'.format(rmsd_fwd_px_approx, rmsd_img))

        # Overfitting check via held-out cross-validation (console detail). Runs on every fit.
        overfit = self.reportOverfit(rmsd_img)

        # Update RMSD display in the Fit Parameters tab (red on either health-check failure)
        self.tab.param_manager.updateRMSD(rmsd_img, rmsd_angular, angular_error_label,
                                          fwdrev_mismatch=fwdrev_mismatch, overfit=overfit)

        # Update fit residuals in the station tab when geopoints are used
        if self.geo_points_obj is not None:
            self.tab.geolocation.residuals_label.setText("Residuals:\n{:.2f} px, {:.2f} {:s}".format(rmsd_img,\
                rmsd_angular, angular_error_label))

        # Print the field of view size
        #print("FOV: {:.2f} x {:.2f} deg".format(*computeFOVSize(self.platepar))) 

        ####################

        # Save the residuals
        self.residuals = residuals

        self.updateDistortion()
        self.updateLeftLabels()
        self.updateStars()
        self.updateFitResiduals()
        self.tab.param_manager.updatePlatepar()

        # Restore button state
        self.tab.param_manager.setFitButtonBusy(False)

        self.astrometry_plot_highlight_marker.hide()
        self.astrometry_plot_highlight_marker2.hide()
        self.astrometry_plot_highlight_marker_outer.hide()
        self.astrometry_plot_highlight_marker2_outer.hide()

        # Auto-update astrometry fit plots if already open
        if self.fig_astrometry is not None and plt.fignum_exists(self.fig_astrometry.number):
            self.showAstrometryFitPlots(force_update=True)


    def jumpNextStar(self, miss_this_one=False):

        new_x, new_y, self.max_pixels_between_matched_stars  = self.furthestStar(miss_this_one=miss_this_one)
        self.updateBottomLabel()
        self.old_autopan_x, self.old_autopan_y = self.current_autopan_x, self.current_autopan_y
        self.current_autopan_x, self.current_autopan_y = new_x, new_y
        self.img_frame.setRange(xRange=(new_x + 15, new_x - 15), yRange=(new_y + 15, new_y - 15))
        self.checkParamRange()
        self.platepar.updateRefRADec(preserve_rotation=True)
        self.checkParamRange()
        self.tab.param_manager.updatePlatepar()
        self.updateLeftLabels()
        self.updateStars()

    def showAstrometryFitPlots(self, force_update=False):
        """ Show window with astrometry fit details. Toggle on/off if already open. """

        # Check if figure already exists and is open - if so, close it (toggle off)
        if self.fig_astrometry is not None:
            try:
                if plt.fignum_exists(self.fig_astrometry.number):
                    plt.close(self.fig_astrometry)
                    self.fig_astrometry = None
                    self.astrometry_plot_highlight_marker.hide()
                    self.astrometry_plot_highlight_marker2.hide()
                    self.astrometry_plot_highlight_marker_outer.hide()
                    self.astrometry_plot_highlight_marker2_outer.hide()
                    if not force_update:
                        return
            except Exception:
                pass
            self.fig_astrometry = None
            self.astrometry_plot_highlight_marker.hide()
            self.astrometry_plot_highlight_marker2.hide()
            self.astrometry_plot_highlight_marker_outer.hide()
            self.astrometry_plot_highlight_marker2_outer.hide()

        # Extract paired catalog stars and image coordinates separately (with SNR and saturation)
        all_coords = list(self.paired_stars.allCoords())
        img_stars = np.array([img_c[:3] for img_c, _ in all_coords])  # x, y, fwhm
        catalog_stars = np.array([sky_c for _, sky_c in all_coords])
        snr_data = [img_c[4] for img_c, _ in all_coords]  # SNR is index 4
        saturated_data = [img_c[5] for img_c, _ in all_coords]  # Saturated is index 5

        # Get the Julian date of the image that's being fit
        jd = date2JD(*self.img_handle.currentTime())

        ### Calculate the fit residuals for every fitted star ###

        # Get image coordinates of catalog stars
        catalog_x, catalog_y, catalog_mag = getCatalogStarsImagePositions(catalog_stars, jd, self.platepar)

        # Azimuth and elevation residuals
        x_list = []
        y_list = []
        radius_list = []
        skyradius_list = []
        azim_list = []
        elev_list = []
        azim_residuals = []
        elev_residuals = []
        x_residuals = []
        y_residuals = []
        radius_residuals = []
        skyradius_residuals = []
        snr_list = []
        mag_list = []
        saturated_list = []
        fwhm_list = []
        total_error_px = []  # Total error in pixels for SNR/mag/FWHM plots

        # Get image time and Julian date
        img_time = self.img_handle.currentTime()
        jd = date2JD(*img_time)

        # Get RA/Dec of the FOV centre
        ra_centre, dec_centre = self.computeCentreRADec()

        # Scale of the refraction at the station height
        refr_scale = refractionScale(self.platepar.elev)

        # Calculate the distance and the angle between each pair of image positions and catalog predictions
        for star_no, (cat_x, cat_y, cat_coords, img_c, snr, saturated) in enumerate(zip(
                catalog_x, catalog_y, catalog_stars, img_stars, snr_data, saturated_data)):
            # Compute image coordinates
            img_x, img_y, img_fwhm = img_c
            img_radius = np.hypot(img_x - self.platepar.X_res/2, img_y - self.platepar.Y_res/2)

            # Compute sky coordinates
            cat_ra, cat_dec, _ = cat_coords
            cat_ang_separation = np.degrees(angularSeparation(np.radians(cat_ra), np.radians(cat_dec), \
                np.radians(ra_centre), np.radians(dec_centre)))

            # Compute RA/Dec from image
            _, img_ra, img_dec, _ = xyToRaDecPP([img_time], [img_x], [img_y], [1], self.platepar,
                                                extinction_correction=False)
            img_ra = img_ra[0]
            img_dec = img_dec[0]

            x_list.append(img_x)
            y_list.append(img_y)
            radius_list.append(img_radius)
            skyradius_list.append(cat_ang_separation)

            # Compute image residuals
            x_residuals.append(cat_x - img_x)
            y_residuals.append(cat_y - img_y)
            radius_residuals.append(np.hypot(cat_x - self.platepar.X_res/2, cat_y - self.platepar.Y_res/2) \
                                    - img_radius)

            # Compute sky residuals
            img_ang_separation = np.degrees(angularSeparation(np.radians(img_ra), np.radians(img_dec), \
                np.radians(ra_centre), np.radians(dec_centre)))
            skyradius_residuals.append(cat_ang_separation - img_ang_separation)

            # Compute azim/elev from the catalog
            azim_cat, elev_cat = trueRaDec2ApparentAltAz(cat_ra, cat_dec, jd, self.platepar.lat, \
                self.platepar.lon, refraction=self.platepar.refraction, refraction_scale=refr_scale)

            azim_list.append(azim_cat)
            elev_list.append(elev_cat)

            # Compute azim/elev from image coordinates
            azim_img, elev_img = trueRaDec2ApparentAltAz(img_ra, img_dec, jd, self.platepar.lat, \
                self.platepar.lon, refraction=self.platepar.refraction, refraction_scale=refr_scale)

            # Compute azim/elev residuals
            azim_residuals.append(((azim_cat - azim_img + 180)%360 - 180)*np.cos(np.radians(elev_cat)))
            elev_residuals.append(elev_cat - elev_img)

            # Collect SNR, magnitude, saturation, FWHM data
            snr_list.append(snr)
            mag_list.append(cat_coords[2])  # Catalog magnitude
            saturated_list.append(saturated)
            fwhm_list.append(img_fwhm)

            # Compute total error in pixels (distance between catalog and image positions)
            total_error_px.append(np.hypot(cat_x - img_x, cat_y - img_y))

        # Init astrometry fit window (3 rows: angular, pixel, SNR/mag/FWHM)
        self.fig_astrometry, (
            (ax_azim, ax_elev, ax_skyradius),
            (ax_x, ax_y, ax_radius),
            (ax_snr, ax_mag, ax_fwhm)
        ) = plt.subplots(ncols=3, nrows=3, facecolor=None, figsize=(12, 9), dpi=self.screenPlotDPI())
        fig_a = self.fig_astrometry

        # Set figure title
        setFigureWindowTitle(fig_a, "Astrometry fit")

        # Plot azimuth vs azimuth error
        ax_azim.scatter(azim_list, 60*np.array(azim_residuals), s=2, c='k', zorder=3, picker=5)

        ax_azim.grid()
        ax_azim.set_xlabel("Azimuth (deg, +E of due N)")
        ax_azim.set_ylabel("Azimuth error (arcmin)")

        # Plot elevation vs elevation error
        ax_elev.scatter(elev_list, 60*np.array(elev_residuals), s=2, c='k', zorder=3, picker=5)

        ax_elev.grid()
        ax_elev.set_xlabel("Elevation (deg)")
        ax_elev.set_ylabel("Elevation error (arcmin)")

        # If the FOV is larger than 45 deg, set maximum limits on azimuth and elevation
        if np.hypot(*computeFOVSize(self.platepar)) > 45:
            ax_azim.set_xlim([0, 360])
            ax_elev.set_xlim([0, 90])

        # Plot sky radius vs radius error
        ax_skyradius.scatter(skyradius_list, 60*np.array(skyradius_residuals), s=2, c='k', zorder=3, picker=5)

        ax_skyradius.grid()
        ax_skyradius.set_xlabel("Radius from centre (deg)")
        ax_skyradius.set_ylabel("Radius error (arcmin)")
        ax_skyradius.set_xlim([0, np.hypot(*computeFOVSize(self.platepar))/2])

        # Equalize Y limits, make them multiples of 5 arcmin, and set a minimum range of 5, 2, or 1 arcmin
        azim_max_ylim = np.max(np.abs(ax_azim.get_ylim()))
        elev_max_ylim = np.max(np.abs(ax_elev.get_ylim()))
        skyradius_max_ylim = np.max(np.abs(ax_skyradius.get_ylim()))
        max_ylim = np.max([azim_max_ylim, elev_max_ylim, skyradius_max_ylim])

        if max_ylim < 0.5:
            max_ylim = 0.5

        elif max_ylim < 2.0:
            max_ylim = 2.0

        elif max_ylim < 5.0:
            max_ylim = 5.0

        else:

            # Make it a multiple of 5 arcmin if errors are large
            max_ylim = np.ceil(max_ylim/5)*5

        
        ax_azim.set_ylim([-max_ylim, max_ylim])
        ax_elev.set_ylim([-max_ylim, max_ylim])
        ax_skyradius.set_ylim([-max_ylim, max_ylim])

        # Plot X vs X error
        ax_x.scatter(x_list, x_residuals, s=2, c='k', zorder=3, picker=5)

        ax_x.grid()
        ax_x.set_xlabel("X (px)")
        ax_x.set_ylabel("X error (px)")
        ax_x.set_xlim([0, self.platepar.X_res])

        # Plot Y vs Y error
        ax_y.scatter(y_list, y_residuals, s=2, c='k', zorder=3, picker=5)

        ax_y.grid()
        ax_y.set_xlabel("Y (px)")
        ax_y.set_ylabel("Y error (px)")
        ax_y.set_xlim([0, self.platepar.Y_res])

        # Plot radius vs radius error
        ax_radius.scatter(radius_list, radius_residuals, s=2, c='k', zorder=3, picker=5)

        ax_radius.grid()
        ax_radius.set_xlabel("Radius (px)")
        ax_radius.set_ylabel("Radius error (px)")
        ax_radius.set_xlim([0, np.hypot(self.platepar.X_res/2, self.platepar.Y_res/2)])

        # Plot error vs SNR
        ax_snr.scatter(snr_list, total_error_px, s=2, c='k', zorder=3, picker=5)

        ax_snr.grid(alpha=0.3)
        ax_snr.set_xlabel("S/N")
        ax_snr.set_ylabel("Error (px)")
        ax_snr.set_xscale('log')
        if len(snr_list) > 0 and min(snr_list) > 0:
            snr_min, snr_max = min(snr_list), max(snr_list)
            snr_range = snr_max - snr_min
            # Find nice tick spacing closest to 6 ticks using 1-2-5 sequence
            nice_spacings = [0.1 * (10 ** p) * m for p in range(-1, 5) for m in [1, 2, 5]]
            target_ticks = 6
            best_spacing = nice_spacings[0]
            best_diff = float('inf')
            for spacing in nice_spacings:
                num_ticks = snr_range / spacing
                if abs(num_ticks - target_ticks) < best_diff:
                    best_diff = abs(num_ticks - target_ticks)
                    best_spacing = spacing
            # Generate tick positions
            tick_start = np.floor(snr_min / best_spacing) * best_spacing
            tick_end = np.ceil(snr_max / best_spacing) * best_spacing
            ticks = np.arange(tick_start, tick_end + best_spacing/2, best_spacing)
            # Filter out zero/negative ticks for log scale
            ticks = ticks[ticks > 0]
            ax_snr.set_xticks(ticks)
            ax_snr.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f'{x:g}'))
            ax_snr.xaxis.set_minor_locator(ticker.NullLocator())
            ax_snr.set_xlim([snr_min * 0.8, snr_max * 1.2])

        # Plot error vs magnitude (saturated stars in red)
        mag_arr = np.array(mag_list)
        sat_arr = np.array(saturated_list)
        err_arr = np.array(total_error_px)

        # Plot all stars for picking, using colors based on saturation
        color_arr = np.where(sat_arr, 'r', 'k')
        ax_mag.scatter(mag_arr, err_arr, s=2, c=color_arr, zorder=3, picker=5)

        # Plot proxy artists for legend
        if np.sum(~sat_arr) > 0:
            ax_mag.scatter([], [], s=2, c='k', label='Normal')
        if np.sum(sat_arr) > 0:
            ax_mag.scatter([], [], s=2, c='r', label='Saturated')
            ax_mag.legend(loc='upper right', fontsize=8, markerscale=3)

        ax_mag.grid()
        ax_mag.set_xlabel("Magnitude")
        ax_mag.set_ylabel("Error (px)")
        ax_mag.invert_xaxis()  # Bright stars (low mag) on right, faint (high mag) on left

        # Plot error vs FWHM
        fwhm_arr = np.array(fwhm_list)
        valid_fwhm = fwhm_arr > 0  # Filter out invalid FWHM values
        fwhm_arr[~valid_fwhm] = np.nan
        
        ax_fwhm.scatter(fwhm_arr, err_arr, s=2, c='k', zorder=3, picker=5)

        ax_fwhm.grid()
        ax_fwhm.set_xlabel("FWHM (px)")
        ax_fwhm.set_ylabel("Error (px)")
        if np.sum(valid_fwhm) > 0:
            ax_fwhm.set_xlim([0, np.nanmax(fwhm_arr) * 1.1])

        # Equalize Y limits, make them integers, and set a minimum range of 1 px
        x_max_ylim = np.max(np.abs(ax_x.get_ylim()))
        y_max_ylim = np.max(np.abs(ax_y.get_ylim()))
        radius_max_ylim = np.max(np.abs(ax_radius.get_ylim()))
        snr_max_ylim = np.max(total_error_px) if len(total_error_px) > 0 else 1.0
        max_ylim_px = np.ceil(np.max([x_max_ylim, y_max_ylim, radius_max_ylim, snr_max_ylim]))
        if max_ylim_px < 1:
            max_ylim_px = 1.0
        ax_x.set_ylim([-max_ylim_px, max_ylim_px])
        ax_y.set_ylim([-max_ylim_px, max_ylim_px])
        ax_radius.set_ylim([-max_ylim_px, max_ylim_px])
        ax_snr.set_ylim([0, max_ylim_px])
        ax_mag.set_ylim([0, max_ylim_px])
        ax_fwhm.set_ylim([0, max_ylim_px])

        self.astrometry_fit_x_list = x_list
        self.astrometry_fit_y_list = y_list
        
        self.plot_highlight_artists = {
            'azim': ax_azim.plot([], [], 'ro', mfc='none', markersize=10, zorder=10)[0],
            'elev': ax_elev.plot([], [], 'ro', mfc='none', markersize=10, zorder=10)[0],
            'skyradius': ax_skyradius.plot([], [], 'ro', mfc='none', markersize=10, zorder=10)[0],
            'x': ax_x.plot([], [], 'ro', mfc='none', markersize=10, zorder=10)[0],
            'y': ax_y.plot([], [], 'ro', mfc='none', markersize=10, zorder=10)[0],
            'radius': ax_radius.plot([], [], 'ro', mfc='none', markersize=10, zorder=10)[0],
            'snr': ax_snr.plot([], [], 'ro', mfc='none', markersize=10, zorder=10)[0],
            'mag': ax_mag.plot([], [], 'ro', mfc='none', markersize=10, zorder=10)[0],
            'fwhm': ax_fwhm.plot([], [], 'ro', mfc='none', markersize=10, zorder=10)[0]
        }
        
        self.astrometry_fit_data = {
            'azim': (azim_list, 60*np.array(azim_residuals)),
            'elev': (elev_list, 60*np.array(elev_residuals)),
            'skyradius': (skyradius_list, 60*np.array(skyradius_residuals)),
            'x': (x_list, x_residuals),
            'y': (y_list, y_residuals),
            'radius': (radius_list, radius_residuals),
            'snr': (snr_list, total_error_px),
            'mag': (mag_arr, err_arr),
            'fwhm': (fwhm_arr, err_arr)
        }

        fig_a.canvas.mpl_connect('pick_event', self.onAstrometryPlotPick)

        fig_a.tight_layout()
        fig_a.show()

    def onAstrometryPlotPick(self, event):
        """ Highlight a star in the main window when clicked in the astrometry residuals plot. """
        if event.mouseevent.button != 1:  # Left click only
            return
            
        ind = event.ind
        if len(ind) == 0:
            return
            
        # Get the first picked index
        star_idx = ind[0]
        
        if not hasattr(self, 'astrometry_fit_x_list') or star_idx >= len(self.astrometry_fit_x_list):
            return
            
        img_x = self.astrometry_fit_x_list[star_idx]
        img_y = self.astrometry_fit_y_list[star_idx]
        
        # Update the highlight markers (coordinates in pyqtgraph are x + 0.5, y + 0.5)
        self.astrometry_plot_highlight_marker.setData(x=[img_x + 0.5], y=[img_y + 0.5])
        self.astrometry_plot_highlight_marker2.setData(x=[img_x + 0.5], y=[img_y + 0.5])
        self.astrometry_plot_highlight_marker_outer.setData(x=[img_x + 0.5], y=[img_y + 0.5])
        self.astrometry_plot_highlight_marker2_outer.setData(x=[img_x + 0.5], y=[img_y + 0.5])
        
        # Ensure the markers are visible
        self.astrometry_plot_highlight_marker.show()
        self.astrometry_plot_highlight_marker2.show()
        self.astrometry_plot_highlight_marker_outer.show()
        self.astrometry_plot_highlight_marker2_outer.show()

        # Update all matplotlib subplots to circle the star
        if hasattr(self, 'astrometry_fit_data') and hasattr(self, 'plot_highlight_artists'):
            for key, (x_arr, y_arr) in self.astrometry_fit_data.items():
                if star_idx < len(x_arr) and star_idx < len(y_arr):
                    self.plot_highlight_artists[key].set_data([x_arr[star_idx]], [y_arr[star_idx]])
            if self.fig_astrometry is not None:
                self.fig_astrometry.canvas.draw_idle()


    def computeIntensitySum(self, star_mask_coeff=3):
        """ Measure the photometry of the picks of all fragments on the current frame.

        Keyword arguments:
            star_mask_coeff: [float] See measurePick.
        """

        # The main pick first, then the additional fragments
        frame_picks = [picks[self.img.getFrame()] for picks in self.allPicks().values()
                       if self.img.getFrame() in picks]

        for pick in frame_picks:

            # The coloured pixels of the other fragments are not a part of the background
            other_pixels = [px for other in frame_picks if other is not pick for px in self.pickPixels(other)]
            self.measurePick(pick, star_mask_coeff=star_mask_coeff, other_pixels=other_pixels)


    def measurePick(self, pick, star_mask_coeff=3, other_pixels=None):
        """ Compute the background subtracted sum of intensity of the colored pixels of a pick on the current frame,
            and its S/N. The background is estimated as the median of near pixels that are not colored.

        Arguments:
            pick: [dict] The pick, which gets the measured values.

        Keyword arguments:
            star_mask_coeff: [float] Mask out parts of the image with stars by masking out a region 
                where star_mask_coeff x stddev > average.
            other_pixels: [list] Pixels (x, y) of the other fragments, which are left out of the background.
        """

        if pick:
            photom_pixels_raw = pick.get('photometry_pixels')

            # If no pixels were ever coloured, the pick keeps its intensity: the one from the file it was loaded from,
            #   or 1 if the photometry was not measured
            if photom_pixels_raw is None:
                if pick.get('intensity_sum') is None:
                    pick['intensity_sum'] = 1
                return None

            if isinstance(photom_pixels_raw, np.ndarray):
                has_pixels = photom_pixels_raw.size > 0
            else:
                try:
                    has_pixels = len(photom_pixels_raw) > 0
                except TypeError:
                    has_pixels = bool(photom_pixels_raw)

            if not has_pixels:
                pick['intensity_sum'] = 1
                return None

            photom_pixels = np.asarray(photom_pixels_raw, dtype=np.int64)
            if photom_pixels.size == 0:
                pick['intensity_sum'] = 1
                return None

            if photom_pixels.ndim != 2 or photom_pixels.shape[1] != 2:
                try:
                    photom_pixels = np.reshape(photom_pixels, (-1, 2))
                except ValueError:
                    pick['intensity_sum'] = 1
                    return None

            if photom_pixels.shape[0] == 0:
                pick['intensity_sum'] = 1
                return None

            # The picks are measured on their frame, also while the avepixel (SkyFit mode) or the maxpixel is shown
            #   instead of it. A DFN image has no frames, so it is measured as it is shown
            img_data = self.img.data
            if self.img.img_showing != 'frame':
                frame_img = self.img.frameImage()
                if frame_img is not None:
                    img_data = frame_img

            x_arr_global, y_arr_global = photom_pixels.T

            # Compute the centre of the colored pixels
            x_centre = np.mean(x_arr_global)
            y_centre = np.mean(y_arr_global)

            # Take a window twice the size of the colored pixels
            x_color_size = np.max(x_arr_global) - np.min(x_arr_global)
            y_color_size = np.max(y_arr_global) - np.min(y_arr_global)

            x_min = int(np.floor(x_centre - x_color_size))
            x_max = int(np.ceil(x_centre + x_color_size)) + 1
            y_min = int(np.floor(y_centre - y_color_size))
            y_max = int(np.ceil(y_centre + y_color_size)) + 1

            # Limit the size to be within the bounds
            if x_min < 0: x_min = 0
            if x_max > img_data.shape[0]: x_max = img_data.shape[0]
            if y_min < 0: y_min = 0
            if y_max > img_data.shape[1]: y_max = img_data.shape[1]

            if x_max <= x_min:
                x_max = min(img_data.shape[0], x_min + 1)
            if y_max <= y_min:
                y_max = min(img_data.shape[1], y_min + 1)

            x_arr = (x_arr_global - x_min).astype(np.int64, copy=False)
            y_arr = (y_arr_global - y_min).astype(np.int64, copy=False)

            valid_mask = (
                (x_arr >= 0) & (x_arr < (x_max - x_min)) &
                (y_arr >= 0) & (y_arr < (y_max - y_min))
            )

            if not np.all(valid_mask):
                x_arr = x_arr[valid_mask]
                y_arr = y_arr[valid_mask]
                x_arr_global = x_arr_global[valid_mask]
                y_arr_global = y_arr_global[valid_mask]
                if x_arr.size == 0:
                    pick['intensity_sum'] = 1
                    return None

            pick['photometry_pixels'] = list(map(tuple, np.stack([x_arr_global, y_arr_global], axis=-1)))

            # Take only the colored part
            mask_img = np.ones(img_data.shape, dtype=bool)
            mask_img[x_arr_global, y_arr_global] = False
            masked_img = np.ma.masked_array(img_data, mask_img)
            crop_img = masked_img[x_min:x_max, y_min:y_max]

            # Perform gamma correction on the colored part
            crop_img = gammaCorrectionImage(
                crop_img, self.config.gamma, 
                bp=0, wp=(2**self.config.bit_depth - 1), 
                out_type=np.float32
                )

            # Mask out the colored in pixels
            mask_img_bg = np.zeros(img_data.shape, dtype=bool)
            mask_img_bg[x_arr_global, y_arr_global] = True

            # Leave out the light of the other fragments too, unless they cover all of the surroundings
            if other_pixels:
                x_other, y_other = np.array(other_pixels, dtype=np.int64).T
                inside = (x_other < img_data.shape[0]) & (y_other < img_data.shape[1])
                mask_others = mask_img_bg.copy()
                mask_others[x_other[inside], y_other[inside]] = True
                if not np.all(mask_others[x_min:x_max, y_min:y_max]):
                    mask_img_bg = mask_others

            # Take the image where the colored part is masked out and crop the surroundings
            masked_img_bg = np.ma.masked_array(img_data, mask_img_bg)
            crop_bg = masked_img_bg[x_min:x_max, y_min:y_max]

            # Perform gamma correction on the background
            crop_bg = gammaCorrectionImage(
                crop_bg, self.config.gamma, 
                bp=0, wp=(2**self.config.bit_depth - 1),
                out_type=np.float32
                )

            # Compute the median background
            background_lvl = np.ma.median(crop_bg)

            # Store the background intensity in the pick
            pick['background_intensity'] = background_lvl


            # If the DFN image is used and a dark has been applied (i.e. the previous image is subtracted),
            #   assume that the background is zero
            if (self.img_handle.input_type == "dfn") and (self.dark is not None):
                background_lvl = 0

            # If the nobg flag is set, assume that the background is zero.
            # This is useful when the background is already subtracted or saturated objects are being
            #  measured
            if self.no_background_subtraction:
                background_lvl = 0


            # If the background level is set to zero, simply sum up the intensity of the colored pixels
            if background_lvl == 0:
                intensity_sum = np.ma.sum(crop_img)

            # Use the peripheral background subtraction method if forced or on static images
            elif self.peripheral_background_subtraction \
                or (self.img_handle.input_type == "dfn") \
                or (hasattr(self.img_handle, "single_image_mode") and  self.img_handle.single_image_mode):

                # Compute the background subtracted intensity sum by using pixels peripheral to the colored 
                # pixels
                # (do as a float to avoid artificially pumping up the magnitude)
                crop_img_nobg = crop_img.astype(float) - background_lvl
                intensity_sum = np.ma.sum(crop_img_nobg)
                intensity_sum = np.abs(intensity_sum)

            # Subtract the background using the avepixel
            else:

                # Get the avepixel image and apply a dark and flat to it if needed
                avepixel = self.img_handle.ff.avepixel.T

                if self.dark is not None:
                    avepixel = applyDark(avepixel, self.dark)
                if self.flat_struct is not None:
                    avepixel = applyFlat(avepixel, self.flat_struct)

                
                ### Create star mask to remove bright stars from affecting the centroid and photometry ###
                
                # Don't allow the star mask if the FR file is being used as the bright fireball track can
                # affect the avepixel significantly
                # Also don't allow on static images and they have the bright fireball track
                if ((self.img_handle.input_type == "ff") and self.img_handle.use_fr_files) \
                    or (self.img_handle.input_type == "dfn") or (self.img_handle.input_type == "images"):

                    star_mask = np.zeros_like(avepixel.copy(), dtype=bool)
                    crop_star_mask = np.zeros((x_max - x_min, y_max - y_min), dtype=bool)
                
                else:

                    # Create the star mask and mask out bright stars from the avepixel
                    star_mask = np.zeros_like(avepixel.copy(), dtype=int)
                    star_mask[avepixel > (np.median(avepixel) + star_mask_coeff*np.std(avepixel))] = 1
                    crop_star_mask = star_mask[x_min:x_max, y_min:y_max]

                ### ###
                
                # Add the star mask & mask_img to the avepixel mask
                avepixel_masked = np.ma.masked_array(avepixel, mask_img | star_mask)
                avepixel_crop = avepixel_masked[x_min:x_max, y_min:y_max]

                # Perform gamma correction on the avepixel crop
                avepixel_crop = gammaCorrectionImage(
                    avepixel_crop, self.config.gamma, 
                    bp=0, wp=(2**self.config.bit_depth - 1),
                    out_type=np.float32
                    )

                background_lvl = np.ma.median(avepixel_crop)

                # Correct the crop_img with star_mask
                crop_mask_img = mask_img[x_min:x_max, y_min:y_max]
                crop_img = np.ma.masked_array(crop_img, crop_mask_img | crop_star_mask)

                # Replace photometry pixels that are masked by a star with the median value of the photom. area
                photom_star_masked_indices = np.where((crop_mask_img == 0) & (crop_star_mask == 1))

                # Apply correction only if the streak intersects a star
                if len(photom_star_masked_indices[0]) > 0:

                    # Calulate masked median
                    masked_stars_streak_median = np.ma.median(crop_img)

                    # Unmask those areas
                    crop_img.mask[photom_star_masked_indices] = False

                    # Replace with median
                    crop_img[photom_star_masked_indices] = masked_stars_streak_median

                # Correct the crop_bg with star_mask
                crop_mask_img_bg = mask_img_bg[x_min:x_max, y_min:y_max]
                crop_bg = np.ma.masked_array(crop_bg, crop_mask_img_bg | crop_star_mask)

                # Subtract the avepixel crop from the data crop
                crop_img_nobg = crop_img.astype(float) - avepixel_crop
                intensity_sum = np.ma.sum(crop_img_nobg)
                intensity_sum = np.abs(intensity_sum)

            # Check if the result is masked
            if np.ma.is_masked(intensity_sum):

                # If the result is masked (i.e. error reading pixels), set the intensity sum to 1
                intensity_sum = 1

            # If the intensity sum is a numpy object, set it to int
            elif isinstance(intensity_sum, np.ndarray):
                intensity_sum = intensity_sum.astype(int)

            else:
                intensity_sum = int(intensity_sum)

            # Set the intensity sum to the pick
            pick['intensity_sum'] = intensity_sum

            ### Measure the SNR of the pick ###

            # Compute the standard deviation of the background
            background_stddev = np.ma.std(crop_bg)

            # Count the number of pixels in the photometric area
            source_px_count = int(np.ma.sum(~crop_img.mask))

            # Compute background-limited SNR using the empirically measured empty-sky noise of the exact
            #   photometric footprint (capturing any spatial noise correlation), never counting the sky
            #   level as Poisson noise
            wp = float(2**self.config.bit_depth - 1)
            footprint = ~np.ma.getmaskarray(crop_img)
            cam_mask = getattr(self, 'mask', None)
            if (cam_mask is not None) and (cam_mask.img.T.shape == img_data.shape):
                cam_valid = cam_mask.img.T != 0
            else:
                cam_valid = None

            bg_vals_compressed = crop_bg.compressed() if np.ma.isMaskedArray(crop_bg) else np.ravel(crop_bg)
            bg_std_robust = robustStd(bg_vals_compressed)

            # Measure local sky scatter in a wider neighbourhood (+/- 20 px outside the photometry pixels)
            #   so local noise scaling is stable even on spatially correlated noise
            pad_loc = 20
            lx0, lx1 = max(0, x_min - pad_loc), min(img_data.shape[0], x_max + pad_loc)
            ly0, ly1 = max(0, y_min - pad_loc), min(img_data.shape[1], y_max + pad_loc)
            local_sky_mask = ~mask_img_bg[lx0:lx1, ly0:ly1]
            if cam_valid is not None:
                local_sky_mask = local_sky_mask & cam_valid[lx0:lx1, ly0:ly1]

            is_peripheral = (background_lvl != 0) and (
                self.peripheral_background_subtraction
                or (self.img_handle.input_type == "dfn")
                or (hasattr(self.img_handle, "single_image_mode") and self.img_handle.single_image_mode)
            )
            bg_footprint = ~np.ma.getmaskarray(crop_bg) if is_peripheral else None
            bg_px_count = int(np.count_nonzero(bg_footprint)) if is_peripheral else None

            # On FF files, a reconstructed frame equals avepixel at ~99.6% of pixels regardless of the
            #   background-subtraction mode, so estimate single-frame footprint noise from stdpixel and the
            #   spatial correlation of avepixel
            is_ff_with_std = (
                (self.img_handle.input_type == "ff")
                and hasattr(self.img_handle, 'ff')
                and (self.img_handle.ff is not None)
                and (getattr(self.img_handle.ff, 'stdpixel', None) is not None)
            )

            noise_bg = np.nan
            if is_ff_with_std:
                if (background_lvl != 0) and (not is_peripheral):
                    ff_valid_mask = (star_mask == 0)
                    if cam_valid is not None:
                        ff_valid_mask = ff_valid_mask & cam_valid
                else:
                    ff_valid_mask = cam_valid

                noise_bg = ffFootprintSkyNoise(
                    self.img_handle.ff.avepixel.T, self.img_handle.ff.stdpixel.T, footprint,
                    gamma=self.config.gamma, bit_depth=self.config.bit_depth,
                    mask=ff_valid_mask, local_slice=(slice(x_min, x_max), slice(y_min, y_max)),
                    dark=self.dark, flat_struct=self.flat_struct)

                # Account for peripheral background-median variance when peripheral subtraction is active
                if is_peripheral and np.isfinite(noise_bg) and (source_px_count > 0) and (bg_px_count > 0):
                    noise_bg = noise_bg*math.sqrt(1.0 + (math.pi/2.0)*float(source_px_count)/float(bg_px_count))

            elif background_lvl == 0:
                gamma_img = gammaCorrectionImage(img_data, self.config.gamma, bp=0, wp=wp,
                    out_type=np.float32)
                loc_vals = gamma_img[lx0:lx1, ly0:ly1][local_sky_mask]
                loc_std = robustStd(loc_vals)
                local_bg_std = loc_std if (loc_vals.size >= 10) and np.isfinite(loc_std) and (loc_std > 0) else None
                noise_bg, _ = footprintSkyNoise(gamma_img, footprint, mask=cam_valid,
                    local_bg_std=local_bg_std)

            elif is_peripheral:
                gamma_img = gammaCorrectionImage(img_data, self.config.gamma, bp=0, wp=wp,
                    out_type=np.float32)
                loc_vals = gamma_img[lx0:lx1, ly0:ly1][local_sky_mask]
                loc_std = robustStd(loc_vals)
                local_bg_std = loc_std if (loc_vals.size >= 10) and np.isfinite(loc_std) and (loc_std > 0) else None
                noise_bg, _ = footprintSkyNoise(gamma_img, footprint, bg_footprint=bg_footprint,
                    mask=cam_valid, local_bg_std=local_bg_std)

            else:
                valid_mask = (star_mask == 0)
                if cam_valid is not None:
                    valid_mask = valid_mask & cam_valid

                diff_img = (
                    gammaCorrectionImage(img_data, self.config.gamma, bp=0, wp=wp,
                        out_type=np.float32)
                    - gammaCorrectionImage(avepixel, self.config.gamma, bp=0, wp=wp,
                        out_type=np.float32)
                )
                diff_local_mask = local_sky_mask & (star_mask[lx0:lx1, ly0:ly1] == 0)
                diff_bg_vals = diff_img[lx0:lx1, ly0:ly1][diff_local_mask]
                diff_local_std = robustStd(diff_bg_vals)
                local_diff_bg = diff_local_std if (diff_bg_vals.size >= 10) \
                    and np.isfinite(diff_local_std) and (diff_local_std > 0) else None
                noise_bg, _ = footprintSkyNoise(diff_img, footprint, mask=valid_mask,
                    local_bg_std=local_diff_bg)
                if (not np.isfinite(noise_bg)) and hasattr(self.img_handle, 'ff') \
                    and (self.img_handle.ff is not None) \
                    and (getattr(self.img_handle.ff, 'stdpixel', None) is not None):
                    noise_bg = ffFootprintSkyNoise(
                        self.img_handle.ff.avepixel.T, self.img_handle.ff.stdpixel.T, footprint,
                        gamma=self.config.gamma, bit_depth=self.config.bit_depth,
                        mask=valid_mask, local_slice=(slice(x_min, x_max), slice(y_min, y_max)),
                        dark=self.dark, flat_struct=self.flat_struct)

            bg_std_fallback = bg_std_robust if (np.isfinite(bg_std_robust) and (bg_std_robust > 0)) else background_stddev
            snr = regionBackgroundSNR(intensity_sum, source_px_count, bg_std_fallback,
                bg_px_count=bg_px_count, noise_bg=noise_bg)

            # Set the SNR to the pick
            pick['snr'] = snr

            # Debug print
            print("SNR update: intensity sum = {:8d}, source px count = {:5d}, background lvl = {:8.2f}, background stddev = {:6.2f}, SNR = {:.2f}".format(
                intensity_sum, source_px_count, background_lvl, background_stddev, snr))


            # # Plot the image on which the intensity sum was computed: crop_img, avepixel_crop, and crop_img_nobg
            # plt.figure("Intensity sum computation")
            # plt.clf()
            # plt.subplot(1, 3, 1)
            # plt.imshow(crop_img, cmap='gray', origin='lower')
            # plt.colorbar()
            # plt.title("Crop used for intensity sum computation\nIntensity sum = {:d}, Background = {:.2f}, SNR = {:.2f}".format(
            #     intensity_sum, background_lvl, snr))
            # plt.subplot(1, 3, 2)
            # plt.imshow(avepixel_crop, cmap='gray', origin='lower')
            # plt.colorbar()
            # plt.title("Average pixel crop")
            # plt.subplot(1, 3, 3)
            # plt.imshow(crop_img_nobg, cmap='gray', origin='lower')
            # plt.colorbar()
            # plt.title("Background subtracted crop")
            # plt.show()

            ### Determine if there is any saturation in the measured photometric area

            # If at least 2 pixels are saturated in the photometric area, mark the pick as saturated
            if np.sum(crop_img > self.saturation_threshold) >= 2:
                pick['saturated'] = True
            else:
                pick['saturated'] = False

            ###


            # If the DFN image is used, correct intensity sum for exposure difference
            # Of the total 27 second, the stars are exposed 4.31 seconds, and every fireball dot is exposed
            #    a total of 0.01 seconds. Thus the correction factor is 431
            if (self.img_handle.input_type == "dfn"):
                pick['intensity_sum'] *= 431


            # Make sure the intensity sum is never 0
            if pick['intensity_sum'] <= 0:
                pick['intensity_sum'] = 1


    def computeExposureRatioCorrection(self):
        """ Compute the exposure ratio magnitude correction. """

        if self.exposure_ratio <= 0:
            return 0.0

        return -2.5*np.log10(self.exposure_ratio)


    def showLightcurve(self):
        """ Show the meteor lightcurve. """

        # The DFN light curve can only be computed if the background image is subtracted
        if (self.img_handle.input_type == "dfn") and (self.dark is None):
            
            qmessagebox(title='DFN light curve',
                        message='The DFN light curve can only be computed if the background is subtracted! Load the previous or next image as a dark.',
                        message_type="info")

            return None

        # Compute the intensity sum done on the previous frame
        self.computeIntensitySum()

        # Get the light curves of all fragments, as [frame, x, y, intensity, S/N, saturated]
        curves = {}
        for fragment_id in self.allPicks():
            curves[fragment_id] = [[frame, pick['x_centroid'], pick['y_centroid'],
                                    pick['intensity_sum'], pick['snr'], pick['saturated']]
                                   for frame, pick in self.goodPicks(fragment_id).items()]

        n_centroids = len(curves[0])

        # Only take the points with intensities. The additional fragments are shown where their pixels were
        #   coloured (the intensity is 1 without them)
        curves = {fragment_id: [line for line in curve if line[3] > (1 if fragment_id else 0)]
                  for fragment_id, curve in curves.items()}
        curves = {fragment_id: curve for fragment_id, curve in curves.items() if len(curve)}
        only_main = not any(fragment_id > 0 for fragment_id in curves)

        # If there are less than 3 points, don't show the lightcurve
        if (n_centroids < 3) and only_main:
            
            qmessagebox(title='Lightcurve info',
                        message='Less than 3 centroids!',
                        message_type="info")

            return 1

        # If there are less than 3 points, don't show the lightcurve
        if (len(curves.get(0, [])) < 3) and only_main:

            qmessagebox(title='Lightcurve info',
                        message='Less than 3 points have intensities!',
                        message_type="info")

            return 1

        # Init plot
        fig_p = plt.figure(facecolor=None)
        ax_p = fig_p.add_subplot(1, 1, 1)

        for fragment_id, curve in curves.items():

            # Extract frames and intensities
            frames, x_centroids, y_centroids, intensities, snr, saturated = np.array(curve, dtype=float).T

            # Convert the saturated array to bool where >0.5 is saturated
            saturated = saturated > 0.5

            # If the platepar is available, compute the magnitudes, otherwise show the instrumental magnitude
            if self.platepar is not None:

                time_data = [self.img.img_handle.currentFrameTime(fr) for fr in frames]
                _, _, _, mag_data = xyToRaDecPP(time_data, x_centroids, y_centroids, intensities, self.platepar)

            else:
                mag_data = -2.5*np.log10(intensities)

            # Compute the total magnitude error from background-limited SNR, per-frame flux floor, and
            #   zero-point scatter
            mag_err_total = snrMagnitudeError(snr, flux_floor=FLUX_FLOOR_FRAME,
                systematic=(self.platepar.mag_lev_stddev if self.platepar is not None else 0))

            # Apply exposure ratio correction
            mag_data += self.computeExposureRatioCorrection()

            # Plot the magnitudes, the main fragment in black and the others in their colours (darker, as the
            #   background is white) with their numbers on the line and thin error bars
            style = {'color': 'k', 'capsize': 5}
            if fragment_id > 0:
                color, _, repeat = fragmentStyle(fragment_id)
                style = {'color': 0.7*np.array(color)/255, 'elinewidth': 0.5,
                         'linestyle': FRAGMENT_LINES[repeat%len(FRAGMENT_LINES)][1],
                         'marker': '${:d}$'.format(fragment_id), 'markersize': 7 + 3*len(str(fragment_id)),
                         'markevery': max(len(frames)//5, 1)}

            ax_p.errorbar(frames, mag_data, yerr=mag_err_total,
                          label=('Fragment {:d}'.format(fragment_id) if fragment_id else 'Main fragment'), **style)

            # Mark saturated points in red, on top of the flares
            if np.any(saturated):
                ax_p.scatter(frames[saturated], mag_data[saturated], color='r', zorder=5, alpha=0.5)

            # Mark the flares of the main fragment
            flares = [bool(self.allPicks()[fragment_id][int(fr)].get('flare', False)) for fr in frames]
            if np.any(flares):
                ax_p.scatter(frames[flares], mag_data[flares], marker='*', s=150, color='orange', edgecolor='k',
                             zorder=4, label='Flare')

        # Long legends have more columns
        n_labels = len(ax_p.get_legend_handles_labels()[0])
        if n_labels > 1:
            ax_p.legend(ncol=(1 + n_labels//13))

        if self.platepar is not None:

            if 'BSC' in self.config.star_catalog_file:
                mag_str = "V"

            elif 'gaia' in self.config.star_catalog_file.lower():
                mag_str = 'GAIA G band'

            else:

                # If there are only 4 band ratios, assume BVRI
                if len(self.config.star_catalog_band_ratios) == 4:
                    mag_str = "{:.2f}B + {:.2f}V + {:.2f}R + {:.2f}I".format(*self.config.star_catalog_band_ratios)

                # If there are 7, assume BVRI + G + Bp + Rp. Only take non-zero coefficients
                elif len(self.config.star_catalog_band_ratios) == 7:
                    band_names = ['B', 'V', 'R', 'I', 'G', 'Bp', 'Rp']
                    mag_str = " + ".join(["{:.2f}{}".format(ratio, band) for ratio, band in 
                                          zip(self.config.star_catalog_band_ratios, band_names) if ratio > 0])

            ax_p.set_ylabel("Apparent magnitude ({:s})".format(mag_str))

        else:

            ax_p.set_ylabel("Instrumental magnitude")

        ax_p.set_xlabel("Frame")

        ax_p.invert_yaxis()
        # ax_p.invert_xaxis()

        ax_p.grid()

        fig_p.show()


    def changePhotometry(self, frame, photometry_pixels, add_photometry):
        """ Add/remove photometry pixels of the pick of the selected fragment. """

        fragment_id = self.selectedFragment()
        pick = self.getCurrentPick(fragment_id)

        # The light of a pixel is only counted once: the pixels of the other fragments stay with them
        if add_photometry:
            taken = {px for other_id, picks in self.allPicks().items() if other_id != fragment_id
                     for px in self.pickPixels(picks.get(frame))}
            photometry_pixels = [px for px in photometry_pixels if px not in taken]

        if pick:
            if pick['photometry_pixels'] is None:
                pick['photometry_pixels'] = []

            if add_photometry:
                # Add the photometry pixels to the pick
                pick['photometry_pixels'] = list(set(pick['photometry_pixels'] + photometry_pixels))

            else:
                # Remove the photometry pixels to the pick
                pick['photometry_pixels'] = [px for px in pick['photometry_pixels'] if px not in photometry_pixels]

        # Add a new pick
        elif add_photometry:
            pick = {'x_centroid': None,
                    'y_centroid': None,
                    'mode': None,
                    'intensity_sum': None,
                    'background_intensity': None,
                    'snr': 1.0,
                    'saturated': False,
                    'photometry_pixels': photometry_pixels}

            self.fragmentPicks(fragment_id)[frame] = pick


    def selectedFragment(self):
        """ Number of the fragment selected in the Annotations tab, 0 for the main one. """

        return self.tab.annotations.selectedFragment() if hasattr(self, 'tab') else 0


    @staticmethod
    def pickPixels(pick):
        """ The coloured pixels of a pick.

        Arguments:
            pick: [dict] The pick, None if there is none.

        Return:
            [list] Pixels as (x, y), empty if there are none.
        """

        # The pixels are a list in the picks made by hand and can be an array in the picks of ASTRA
        pixels = pick.get('photometry_pixels') if pick else None
        return [] if (pixels is None) else [tuple(px) for px in np.reshape(pixels, (-1, 2)).tolist()]


    def allPicks(self):
        """ The picks of all fragments, as {fragment number: {frame: pick}}, the main fragment (0) first. """

        return dict([(0, self.pick_list)] + sorted(self.fragment_picks.items()))


    def fragmentPicks(self, fragment_id):
        """ The picks of a fragment, to add or change them.

        Arguments:
            fragment_id: [int] Number of the fragment, 0 for the main one.

        Return:
            [dict] Picks, as {frame: pick}.
        """

        return self.pick_list if (fragment_id == 0) else self.fragment_picks.setdefault(fragment_id, {})


    def changeFragmentNumber(self, old, new):
        """ Give the picks of an additional fragment another number. If it is taken, the fragments change places.

        Arguments:
            old: [int] Number of the fragment, 1 or more.
            new: [int] New number, 1 or more.
        """

        picks = {new: self.fragment_picks.pop(old, {}), old: self.fragment_picks.pop(new, {})}
        self.fragment_picks.update({fragment_id: fragment for fragment_id, fragment in picks.items() if fragment})

        # Redraw everything which has the colours of the fragments
        self.updatePicks()
        self.updateGreatCircle()
        self.drawPhotometryColoring()


    def goodPicks(self, fragment_id):
        """ The picks of a fragment with a position, without the gaps of the DFN shutter, sorted by frame.

        Arguments:
            fragment_id: [int] Number of the fragment, 0 for the main one.

        Return:
            [dict] Picks, as {frame: pick}.
        """

        return {frame: pick for frame, pick in sorted(self.allPicks().get(fragment_id, {}).items())
                if (pick['x_centroid'] is not None) and (pick['mode'] != 0)}


    def getCurrentPick(self, fragment_id=0):
        """ The pick of a fragment on the current frame.

        Keyword arguments:
            fragment_id: [int] Number of the fragment. 0 by default (the main fragment).

        Return:
            [dict] The pick, or None if there is none.
        """

        return self.allPicks().get(fragment_id, {}).get(self.img.getFrame())


    def resetPickFrames(self, new_initial_frame, reverse=False):
        """
        Updates self.pick_list so that the frames so that the first frame is new_initial_frame
        and all other frames are mapped accordingly.

        Used to map all guessed frame values to where they should be on the de bruijn sequence.
        The order may need to be reversed if the pattern was found on the reversed sequence.

        Arguments:
            new_initial_frame: [int] New frame to map the frame to
            reverse: [bool] Whether the order of the frames needs to be reversed

        Returns:
            The function used to map the frames to the current

        """
        first_frame = 1024
        for frame, pick in self.pick_list.items():
            if frame < first_frame and pick['x_centroid'] is not None:
                first_frame = frame
        temp = {}

        if reverse is False:
            f = lambda frame: frame - first_frame + new_initial_frame
        else:
            f = lambda frame: 2**(9 + 1) - (frame - first_frame + new_initial_frame)

        for frame, pick in self.pick_list.items():
            temp[f(frame)] = self.pick_list[frame]

        self.pick_list = temp

        # The additional fragments were picked on the same images, so they move with the main one
        self.fragment_picks = {fragment_id: {f(frame): pick for frame, pick in picks.items()}
                               for fragment_id, picks in self.fragment_picks.items()}
        self.updatePicks()

        return f

    def photometryColoring(self):
        """
        Color pixels for photometry.

        Returns: [list of tuples with 2 elements] List of the x and y coordinates of all
                    pixels to be coloured
        """

        pixel_list = []

        mouse_x = int(self.mouse_x)
        mouse_y = int(self.mouse_y)

        ### Add all pixels within the aperture to the list for photometry ###

        x_list = range(mouse_x - int(self.star_aperture_radius), mouse_x \
                       + int(self.star_aperture_radius) + 1)
        y_list = range(mouse_y - int(self.star_aperture_radius), mouse_y \
                       + int(self.star_aperture_radius) + 1)

        for x in x_list:
            for y in y_list:

                # Skip pixels outside the image
                if (x < 0) or (x >= self.img.data.shape[0]) or (y < 0) or (y >= self.img.data.shape[1]):
                    continue

                # Check if the given pixels are within the aperture radius
                if ((x - mouse_x)**2 + (y - mouse_y)**2) <= self.star_aperture_radius**2:
                    pixel_list.append((x, y))

        ##########
        return pixel_list

    def drawPhotometryColoring(self):
        """ Updates image to have the colouring in the current frame. The pixels of every pick on the frame
            are in the colour of its fragment, those of the selected fragment brighter.
        """

        if not self.hasData():
            return

        def set_region_image(image):
            # The values of the image index the colours of the region (see setupUI)
            self.region.setImage(image, levels=(0, 255))
            if hasattr(self, "region_zoom"):
                self.region_zoom.setImage(image, levels=(0, 255))

        def validPixels(pick):
            """ The photometry pixels of the pick inside the image, or None. """

            if not pick:
                return None

            photom_pixels = pick.get('photometry_pixels')
            if photom_pixels is None:
                return None

            photom_pixels = np.asarray(photom_pixels)
            if photom_pixels.size == 0:
                return None

            if photom_pixels.ndim != 2 or photom_pixels.shape[1] != 2:
                try:
                    photom_pixels = np.reshape(photom_pixels, (-1, 2))
                except ValueError:
                    return None

            if photom_pixels.shape[0] == 0:
                return None

            photom_pixels = photom_pixels.astype(int, copy=False)

            # Clip any out-of-bounds pixels to the image extent to avoid indexing errors when drawing
            height, width = self.img.data.shape[:2]
            valid_mask = (
                (photom_pixels[:, 0] >= 0) & (photom_pixels[:, 0] < height) &
                (photom_pixels[:, 1] >= 0) & (photom_pixels[:, 1] < width)
            )

            if not np.any(valid_mask):
                return None

            return photom_pixels[valid_mask]

        # The picks of all fragments on the current frame, the selected fragment drawn last
        selected = self.selectedFragment()
        picks = [(fragment_id, self.getCurrentPick(fragment_id))
                 for fragment_id in sorted(self.allPicks(), key=lambda k: k == selected)]

        # Create a coloring mask with the colour index of every pixel
        mask_img = None
        for fragment_id, pick in picks:

            photom_pixels = validPixels(pick)
            if photom_pixels is None:
                continue

            if mask_img is None:
                mask_img = np.zeros(self.img.data.shape, dtype=np.uint8)

            x_mask, y_mask = photom_pixels.T
            color_index = FRAGMENT_COLORS.index(fragmentStyle(fragment_id)[0])
            mask_img[x_mask, y_mask] = (11 if fragment_id == selected else 1) + color_index

        set_region_image(np.array([[0]], dtype=np.uint8) if mask_img is None else mask_img)


    def saveFTPdetectinfo(self, ECSV_saved=True):
        """ Saves the picks to a FTPdetectinfo file in the same folder where the first given file is. Every fragment
            is a separate meteor: the main one is meteor 1, and the additional fragment k is meteor k + 1.
        """

        # Compute the intensity sum done on the previous frame
        self.computeIntensitySum()

        # Generate a name for the FF file which will be written to FTPdetectinfo
        dir_path = self.img_handle.dir_path

        # If the FF file is loaded, just copy its name
        if self.img_handle.input_type == 'ff':
            ff_name_ftp = self.img_handle.current_ff_file

        else:
            # Construct a fake FF file name
            ff_name_ftp = constructFFName(self.platepar.station_code, 
                                          self.img_handle.beginning_datetime)

        print(self.img_handle.beginning_datetime.strftime("%Y%m%d_%H%M%S_"))

        # The frame rate in the file: with the times of the frames, the frame numbers are computed from the times
        #   of the picks with the frame rate as written (see FTPdetectinfo.timesToFrames)
        ftp_fps = self.img_handle.fps
        if self.perFrameTimes():
            ftp_fps = writtenFPS(ftp_fps)

        # Make a meteor of the picks of every fragment. The numbers are kept if a fragment has no picks, as the same
        #   number is the same fragment at all stations
        meteor_list = []
        for fragment_id in self.allPicks():

            # Leave out the picks which are not used in the trajectory, the file has no place to mark them
            centroids = []
            for frame, pick in self.goodPicks(fragment_id).items():
                if not pick.get('trajectory_use', True):
                    continue

                # With the times of the frames, the frame number which gives the time of the pick when read back with
                #   the FF name and the frame rate of the file (not rounded, the frames are not evenly spaced)
                if self.perFrameTimes():
                    frame_no = timesToFrames([self.pickTime(frame, pick)], ff_name_ftp, ftp_fps)[0]

                else:

                    # Normalize the frame number to the actual time
                    frame_dt = self.img_handle.currentFrameTime(frame_no=frame, dt_obj=True)
                    frame_no = (frame_dt - self.img_handle.beginning_datetime).total_seconds()*self.img_handle.fps

                    # Get the rolling shutter corrected (or not, depending on the config) frame number
                    if self.config.deinterlace_order == -1:
                        frame_no = self.getRollingShutterCorrectedFrameNo(frame_no, pick)

                    # If the global shutter is used, the frame number can only be an integer
                    if self.config.deinterlace_order == -2:
                        frame_no = round(frame_no, 0)

                # If the intensity sum is masked, assume it's 1
                if np.ma.is_masked(pick['intensity_sum']):
                    pick['intensity_sum'] = 1

                centroids.append([
                    frame_no, 
                    pick['x_centroid'], pick['y_centroid'], 
                    pick['intensity_sum'], pick['background_intensity'], pick['snr'], pick['saturated']
                    ])

            # Sort by frame number
            if len(centroids):
                meteor_list.append([ff_name_ftp, fragment_id + 1, 0, 0, sorted(centroids, key=lambda x: x[0])])

        # If there are no centroids, don't save anything
        if len(meteor_list) == 0:
            
            # If FTP not saved, ECSV was saved
            if ECSV_saved:
                qmessagebox(title='FTPdetectinfo saving error',
                            message='No centroids to save! FTPdetectinfo saving aborted',
                            message_type="info")
                
            # Neither saved
            if not ECSV_saved:
                qmessagebox(title='FTPdetectinfo/ECSV saving error',
                            message='No centroids to save! ECSV & FTPdetectinfo saving aborted',
                            message_type="info")

            return 1
        
        # FTP saved but ECSV not saved
        elif not ECSV_saved:
            qmessagebox(title='ECSV saving error',
                        message='No centroids to save! ECSV saving aborted.',
                        message_type="info")

        # Remove the file extension of the image file
        ff_name_ftp = ff_name_ftp.replace('.bin', '').replace('.fits', '')

        # Create a name for the FTPdetectinfo
        ftpdetectinfo_name = "FTPdetectinfo_" + "_".join(ff_name_ftp.split('_')[1:]) + '_manual.txt'

        # Read the station code for the file name
        station_id = ff_name_ftp.split('_')[1]

        # Write the FTPdetect info
        writeFTPdetectinfo(meteor_list, dir_path, ftpdetectinfo_name, '', station_id, ftp_fps)

        print('FTPdetecinfo written to:', os.path.join(dir_path, ftpdetectinfo_name))

        # If the platepar is given, apply it to the reductions
        if self.platepar is not None:

            # Use a modified platepar if ground points are being picked
            pp_tmp = copy.deepcopy(self.platepar)
            if self.meas_ground_points:
                pp_tmp.switchToGroundPicks()

            applyAstrometryFTPdetectinfo(self.dir_path, ftpdetectinfo_name, '', \
                                         UT_corr=pp_tmp.UT_corr, platepar=pp_tmp, 
                                         exp_mag_corr=self.computeExposureRatioCorrection())

            print('Platepar applied to manual picks!')


    def loadSatelliteTracks(self):
        """ Calculates satellite tracks for the current time and location. """
        
        if not self.show_sattracks or not SKYFIELD_AVAILABLE:
            return

        if self.platepar is None:
            return

        print("Loading satellite tracks...")
        
        # Get location from Platepar
        lat = self.platepar.lat
        lon = self.platepar.lon
        elev = self.platepar.height_wgs84
        
        # Determine time range
        t_start = None
        t_end = None
        
        try:
            # With the times of the frames, from the first to the last frame
            if hasattr(self, 'img_handle') and (self.img_handle is not None) and self.perFrameTimes():
                t_start = self.img_handle.currentFrameTime(frame_no=0, dt_obj=True)\
                    .replace(tzinfo=datetime.timezone.utc)
                t_end = self.img_handle.currentFrameTime(frame_no=self.img_handle.total_frames - 1, dt_obj=True)\
                    .replace(tzinfo=datetime.timezone.utc)

            # Use manually provided start time if available
            elif hasattr(self, 'beginning_time') and self.beginning_time is not None:
                t_start = self.beginning_time
                if t_start.tzinfo is None:
                    t_start = t_start.replace(tzinfo=datetime.timezone.utc)
                  
                # Determine end time from total frames and FPS, or fallback
                if hasattr(self, 'img_handle') and hasattr(self.img_handle, 'total_frames') and hasattr(self.img_handle, 'fps') and self.img_handle.fps > 0:
                    duration = self.img_handle.total_frames/self.img_handle.fps
                    t_end = t_start + datetime.timedelta(seconds=duration)
                else:
                    t_end = t_start + datetime.timedelta(seconds=60)

            # Use current frame time as start
            elif hasattr(self, 'img_handle'):
                  
                # Get the time of the first frame
                t_start = self.img_handle.currentFrameTime(frame_no=0, dt_obj=True)
                  
                # Ensure timezone is UTC
                if t_start.tzinfo is None:
                    t_start = t_start.replace(tzinfo=datetime.timezone.utc)

                # Determine end time from total frames and FPS
                if hasattr(self.img_handle, 'total_frames') and hasattr(self.img_handle, 'fps') and self.img_handle.fps > 0:
                    duration = self.img_handle.total_frames/self.img_handle.fps
                    t_end = t_start + datetime.timedelta(seconds=duration)
                else:
                    # Fallback
                    t_end = t_start + datetime.timedelta(seconds=60)

            elif hasattr(self, 'current_time'):
                t_start = self.current_time
                if t_start.tzinfo is None:
                    t_start = t_start.replace(tzinfo=datetime.timezone.utc)
                t_end = t_start + datetime.timedelta(seconds=60)

        except Exception as e:
            print(f"Error determining time for satellites: {e}")

        if t_start is None:
            print("Could not determine start time for satellite tracks.")
            return

        if self.tle_file and os.path.exists(self.tle_file):
             
            tle_path_to_load = self.tle_file
             
            # If directory, find the best file
            if os.path.isdir(self.tle_file):
                tle_path_to_load = findClosestTLEFile(self.tle_file, t_start)
             
            if tle_path_to_load:
                print(f"Loading TLEs from file: {tle_path_to_load}")
                try:
                    sats = loadRobustTLEs(tle_path_to_load)
                except Exception as e:
                    print(f"Error loading TLE file: {e}")
                    return
            else:
                # If None returned or path was bad, fallback to standard download/cache
                cache_dir = os.path.join(getRmsRootDir(), ".skyfield_cache")
                sats = loadTLEs(cache_dir, max_age_hours=24, time_of_interest=t_start)
        else:
            cache_dir = os.path.join(getRmsRootDir(), ".skyfield_cache")
            sats = loadTLEs(cache_dir, max_age_hours=24, time_of_interest=t_start)
        
        if not sats:
            return
             
        predictor = SatellitePredictor(lat, lon, elev, t_start, t_end)
        
        jd = datetime2JD(t_start)
        
        # Generate FOV polygon by sampling edges
        try:
            fov_poly = self.computeFOVPolygon(jd)
        except Exception as e:
            print(f"Error computing FOV polygon: {e}")
            return

        try:
            self.satellite_tracks = predictor.getSatelliteTracks(self.platepar, fov_poly, sats)
            print(f"Computed {len(self.satellite_tracks)} satellite tracks.")
            
            # Print details to console (matching CLI output)
            print("-"*60)
            print(f"Time Start (SkyFit2): {t_start}")
            print(f"Location: Lat={self.platepar.lat:.4f}, Lon={self.platepar.lon:.4f}, Elev={self.platepar.elev:.1f}m")
            print("-"*60)
            
            for track in self.satellite_tracks:
                name = track['name']
                x = track['x']
                y = track['y']
                ra = track['ra']
                dec = track['dec']
                
                if len(x) > 0:
                    x1, x2 = x[0], x[-1]
                    y1, y2 = y[0], y[-1]
                    r1, r2 = ra[0], ra[-1]
                    d1, d2 = dec[0], dec[-1]
                    
                    print(f"{name}")
                    print(f"      {'begin':>10}, {'end':>10}")
                    print(f"ra    = {r1:10.4f}, {r2:10.4f}")
                    print(f"dec   = {d1:10.4f}, {d2:10.4f}")
                    print(f"x     = {x1:10.2f}, {x2:10.2f}")
                    print(f"y     = {y1:10.2f}, {y2:10.2f}")
                    print("-"*60)

            self.drawSatelliteTracks()
            
        except Exception as e:
            print(f"Error computing satellite tracks: {e}")
            traceback.print_exc()

    def toggleShowSatTracks(self):
        """ Toggle whether to show satellite tracks. """

        self.show_sattracks = not self.show_sattracks
        self.tab.settings.updateShowSatTracks()
        
        if self.show_sattracks and not self.satellite_tracks:
            if SKYFIELD_AVAILABLE:
                self.loadSatelliteTracks()
            else:
                print("Cannot load satellite tracks: Skyfield not available.")
                self.show_sattracks = False
                self.tab.settings.updateShowSatTracks()
                return

        self.drawSatelliteTracks()


    def toggleAutoComputeSatTracks(self):
        """ Toggle whether to automatically recompute satellite tracks when image changes. """
        
        # Do not allow toggling if satellite tracks are not shown
        if not self.show_sattracks:
            return

        self.auto_compute_sattracks = not self.auto_compute_sattracks
        self.tab.settings.updateAutoComputeSatTracks()
        print(f"Automatically compute satellite tracks: {self.auto_compute_sattracks}")
        
        # If enabling auto-compute and tracks aren't already loaded, load them now for current frame
        if self.auto_compute_sattracks and not self.satellite_tracks and SKYFIELD_AVAILABLE:
            if self.show_sattracks:  # Only load if satellite display is enabled
                # Show computing status text (centered on image)
                self.sat_computing_text.setPos(self.platepar.X_res / 2, self.platepar.Y_res / 2)
                self.sat_computing_text.show()
                
                # Force GUI update to show the text before blocking computation
                QtWidgets.QApplication.processEvents()
                
                # Load satellite tracks (this takes time)
                self.loadSatelliteTracks()
                
                # Hide computing status text
                self.sat_computing_text.hide()


    def clearSatelliteTracks(self):
        """ Clear satellite tracks from display and memory. """
        
        self.satellite_tracks = []
        self.drawSatelliteTracks()  # Redraw (will clear since list is empty)

    def loadTLEFileDialog(self):
        """ Opens a file dialog to choose a TLE file and loads it. """
        
        # Use directory of current TLE file if available, else CWD
        init_dir = os.getcwd()
        if self.tle_file:
            init_dir = os.path.dirname(self.tle_file)

        file_path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Select TLE File",
            init_dir,
            "Text Files (*.txt);;TLE Files (*.tle);;All Files (*)"
        )

        if file_path:
            self.tle_file = file_path
            
            # Update label
            self.tab.settings.updateTLELabel(os.path.basename(self.tle_file))
            
            # Force enable tracks if they were off
            if not self.show_sattracks:
                self.show_sattracks = True
                self.tab.settings.updateShowSatTracks()
            
            # Reload tracks
            if SKYFIELD_AVAILABLE:
                self.loadSatelliteTracks()
                self.drawSatelliteTracks()
            else:
                print("Cannot load satellite tracks: Skyfield not available.")


    def clearTLESelection(self):
        """ Clears the custom TLE file and reloads from default/downloaded. """
        self.tle_file = None
        self.tab.settings.updateTLELabel("latest downloaded")
        
        # Ensure tracks are enabled
        if not self.show_sattracks:
            self.show_sattracks = True
            self.tab.settings.updateShowSatTracks()
             
        if SKYFIELD_AVAILABLE:
            self.loadSatelliteTracks()
            self.drawSatelliteTracks()
        else:
            print("Cannot load satellite tracks: Skyfield not available.")

    def redrawSatelliteTracks(self):
        """ Manually re-computes satellite tracks (prediction + projection). """
        if SKYFIELD_AVAILABLE:
            print("Redrawing satellite tracks...")
            self.loadSatelliteTracks()
            self.drawSatelliteTracks()
        else:
            print("Cannot load satellite tracks: Skyfield not available.")

    def drawSatelliteTracks(self):
        """ Draws satellite tracks on the image. """
        
        # Clear existing
        for curve in self.sat_track_curves:
            self.img_frame.removeItem(curve)
        for label in self.sat_track_labels:
            self.img_frame.removeItem(label)
        for arrow in self.sat_track_arrows:
            self.img_frame.removeItem(arrow)
        for marker in self.sat_markers:
            self.img_frame.removeItem(marker)
        self.sat_track_curves = []
        self.sat_track_labels = []
        self.sat_track_arrows = []
        self.sat_markers = []

        if not self.show_sattracks:
            return

        w = self.platepar.X_res
        h = self.platepar.Y_res

        # Margin to prevent label placement too close to edge
        margin = 100 # pixels

        # Define a list of high-contrast colors suitable for both dark and light backgrounds
        # (R, G, B)
        colors = [
            (255, 0, 0),      # Red
            (0, 255, 0),      # Green
            (60, 100, 255),   # Lighter Blue
            (255, 255, 0),    # Yellow
            (255, 0, 255),    # Magenta
            (0, 255, 255),    # Cyan
            (255, 128, 0),    # Orange
            (128, 0, 255),    # Purple
        ]

        for i, track in enumerate(self.satellite_tracks):
            # Cycle through colors
            color = colors[i % len(colors)]
            
            # Draw curve
            # Thicker line (width=8), alpha=0.125 (32)
            # Use color with alpha
            pen_color = color + (32,)
            pen = pg.mkPen(pen_color, width=8)
            
            curve = pg.PlotCurveItem(track['x'], track['y'], pen=pen, clickable=False)
            self.img_frame.addItem(curve)
            self.sat_track_curves.append(curve)

            # Create marker for real-time satellite position
            marker_pen = pg.mkPen(color + (90,), width=5)
            marker = pg.ScatterPlotItem(size=30, pen=marker_pen, brush=None, symbol='o')

            # Initialize with empty points to hide it
            marker.setData([], [])
            self.img_frame.addItem(marker)
            self.sat_markers.append(marker)
            
            # Draw arrows at the beginning, middle, and end
            if len(track['x']) >= 2:
                
                # Indices for arrows
                arrow_indices = [0, len(track['x'])//2, -1]
                
                # Filter indices to ensure they are distinct?
                # For very short tracks start/mid/end might overlap, but that's okay.
                for idx in arrow_indices:
                    
                    # Normalize index
                    if idx < 0:
                        idx = len(track['x']) + idx

                    # Calculate position
                    x_pos = track['x'][idx]
                    y_pos = track['y'][idx]
                    
                    # Calculate direction
                    # If at end, look back to previous point
                    if idx == len(track['x']) - 1:
                        dx = track['x'][idx] - track['x'][idx-1]
                        dy = track['y'][idx] - track['y'][idx-1]
                    else:
                        dx = track['x'][idx+1] - track['x'][idx]
                        dy = track['y'][idx+1] - track['y'][idx]
                        
                    # Calculate angle
                    angle_deg = np.degrees(np.arctan2(dy, dx)) + 180
                    
                    arrow = pg.ArrowItem(pos=(x_pos, y_pos), angle=angle_deg, headLen=40, tipAngle=40, tailLen=0, 
                                         brush=pg.mkBrush(pen_color), pen=pg.mkPen(pen_color))
                    
                    self.img_frame.addItem(arrow)
                    self.sat_track_arrows.append(arrow)

            
            # Smart label placement
            if len(track['x']) > 0:
                x = track['x']
                y = track['y']
                
                # Default to middle point if no better point found
                best_idx = len(x)//2
                
                # Try to find a point well inside the image 
                # (margin from edges)
                for test_pt in range(len(x)):
                    xi, yi = x[test_pt], y[test_pt]
                    if margin < xi < (w - margin) and margin < yi < (h - margin):
                        best_idx = test_pt
                        break
                
                label_x = x[best_idx]
                label_y = y[best_idx]
                
                # Build clickable HTML label linking to n2yo.com (same pattern as star name hyperlinks)
                norad_id = track.get('norad_id', None)
                r, g, b = color
                hex_color = f"#{r:02x}{g:02x}{b:02x}"
                if norad_id:
                    html_text = (
                        f'<a href="https://www.n2yo.com/satellite/?s={norad_id}" '
                        f'style="color: {hex_color}; text-decoration: none;">'
                        f'{track["name"]}</a>'
                    )
                else:
                    html_text = f'<span style="color: {hex_color};">{track["name"]}</span>'
                text = TextItem(html=html_text, anchor=(0, 1))
                
                # Increase text size by 50% and make it bold
                font = QFont()
                font.setBold(True)
                
                # Set the font size
                base_size = 8
                font.setPointSizeF(base_size)
                
                text.setFont(font)
                
                text.setPos(label_x, label_y)
                # Store original position for restoring later
                text.orig_pos = (label_x, label_y)
                
                self.img_frame.addItem(text)
                self.sat_track_labels.append(text)
                
        # Update marker positions if in manual reduction mode
        self.updateSatelliteMarker()


    def updateSatelliteMarker(self):
        """ Updates the satellite marker position based on the current frame time. """
        
        # Only show markers in manual reduction mode
        if self.mode != 'manualreduction':
            for marker in self.sat_markers:
                marker.setData([], [])
            return

        # Get current frame JD
        current_jd = date2JD(*self.img_handle.currentFrameTime())
        
        print("-" * 30)
        print(f"Frame = {self.img.img_handle.current_frame}")

        for i, track in enumerate(self.satellite_tracks):
            if i >= len(self.sat_markers):
                break
                
            marker = self.sat_markers[i]
            
            # Interpolate position
            
            # Try to read the time from the track
            times = track.get('time')
            if times is None or len(times) < 2:
                marker.setData([], [])
                continue
                
            # Interpolate the position of the satellite based on the time and position
            # Make sure that the satellite is visible on the track segment we calculated
            t_min = np.min(times)
            t_max = np.max(times)
            if t_min <= current_jd <= t_max:
                
                x = np.interp(current_jd, times, track['x'])
                y = np.interp(current_jd, times, track['y'])
                
                marker.setData([x], [y])
                print(f"{track['name']:<25}: X = {x:8.2f}, Y = {y:8.2f}")
            else:
                marker.setData([], [])

            # Update label position so it follows the marker
            if i < len(self.sat_track_labels):
                label = self.sat_track_labels[i]
                
                # Check if marker is visible and inside the image
                marker_visible = False
                if t_min <= current_jd <= t_max:
                    
                    # Check if inside the image (with some margin?)
                    # x, y are already computed above
                    w = self.platepar.X_res
                    h = self.platepar.Y_res
                    
                    if 0 <= x <= w and 0 <= y <= h:
                        marker_visible = True
                        
                if marker_visible:
                    # Move label to marker
                    label.setPos(x, y)
                else:
                    # Restore original position
                    if hasattr(label, 'orig_pos'):
                        label.setPos(*label.orig_pos)


    def loadWMPLSolutionDialog(self):
        """ Opens a file dialog to choose a WMPL report file and loads its trajectory solution. """

        # Every solution takes its own marker
        used_symbols = [solution['symbol'] for solution in self.wmpl_solutions]
        free_symbols = [symbol for symbol in WMPL_SOLUTION_SYMBOLS if symbol not in used_symbols]

        if not free_symbols:
            qmessagebox(title="Load WMPL Solution", message="Up to {:d} WMPL solutions can be loaded at the "
                "same time, remove one first.".format(len(WMPL_SOLUTION_SYMBOLS)), message_type="warning")
            return

        file_path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Select WMPL Report File",
            self.dir_path,
            "WMPL Report Files (*_report.txt);;All Files (*)"
        )

        if not file_path:
            return

        try:
            points = WMPLSolution(file_path)

        except (OSError, ValueError, IndexError) as e:
            qmessagebox(title="Load WMPL Solution", message="The trajectory points could not be read from "
                "the WMPL report:\n{:s}".format(str(e)), message_type="error")
            return

        # Every station keeps the same color in all solutions
        for station_id in points.names:
            if station_id not in self.wmpl_station_colors:
                self.wmpl_station_colors[station_id] = \
                    WMPL_STATION_COLORS[len(self.wmpl_station_colors)%len(WMPL_STATION_COLORS)]

        pens = np.array([pg.mkPen(self.wmpl_station_colors[station_id], width=2) \
            for station_id in points.names], dtype=object)

        # The solutions are only for visualization, so they are drawn just above the image (below all other
        #   overlays) and ignore the mouse
        markers = pg.ScatterPlotItem(symbol=free_symbols[0][0], brush=(0, 0, 0, 0))
        markers.setZValue(0.5)
        markers.setAcceptedMouseButtons(QtCore.Qt.MouseButton.NoButton)
        self.img_frame.addItem(markers)

        self.wmpl_solutions.append({'name': os.path.splitext(os.path.basename(file_path))[0],
            'path': file_path, 'symbol': free_symbols[0], 'points': points, 'pens': pens, 'markers': markers,
            'visible': True})

        # Show the solutions if they were turned off
        self.show_wmpl_solutions = True

        self.tab.settings.updateShowWMPLSolutions()
        self.tab.settings.updateWMPLSolutionList()
        self.drawWMPLSolutions()


    def removeWMPLSolution(self, index):
        """ Removes a loaded WMPL solution.

        Arguments:
            index: [int] Index of the solution in the list of loaded solutions.
        """

        if not (0 <= index < len(self.wmpl_solutions)):
            return

        self.img_frame.removeItem(self.wmpl_solutions.pop(index)['markers'])

        # Start assigning the station colors from the beginning once all solutions are removed
        if not self.wmpl_solutions:
            self.wmpl_station_colors = {}

        self.tab.settings.updateWMPLSolutionList()
        self.drawWMPLSolutions()


    def toggleShowWMPLSolutions(self):
        """ Toggle whether to show the loaded WMPL solutions. """

        self.show_wmpl_solutions = not self.show_wmpl_solutions
        self.tab.settings.updateShowWMPLSolutions()
        self.drawWMPLSolutions()


    def toggleShowWMPLLegend(self):
        """ Toggle whether to show the legend of the WMPL solutions. """

        self.show_wmpl_legend = not self.show_wmpl_legend
        self.tab.settings.updateShowWMPLSolutions()
        self.drawWMPLSolutions()


    def toggleWMPLSolution(self, index):
        """ Toggle whether to show one of the loaded WMPL solutions.

        Arguments:
            index: [int] Index of the solution in the list of loaded solutions.
        """

        self.wmpl_solutions[index]['visible'] = not self.wmpl_solutions[index]['visible']
        self.drawWMPLSolutions()


    def drawWMPLSolutions(self):
        """ Projects the trajectory points of the loaded WMPL solutions on the image and updates their legend.
        """

        if not self.hasData():
            return

        # If in skyfit mode, take the time of the chunk
        # If in manual reduction mode, take the time of the current frame
        if self.mode == 'skyfit':
            jd = date2JD(*self.img_handle.currentTime())
        else:
            jd = date2JD(*self.img_handle.currentFrameTime())

        legend_lines = []

        for solution in self.wmpl_solutions:

            markers = solution['markers']
            points = solution['points']

            if not (self.show_wmpl_solutions and solution['visible']):
                markers.hide()
                continue

            # Compute RA/Dec of the trajectory points as seen from this station (with a fake magnitude)
            points.update(self.platepar, jd)
            points_radec = np.c_[points.ra_data, points.dec_data, np.ones_like(points.ra_data)]

            # Compute image coordinates. Unlike the geo points, the trajectory points are true positions of
            #   the meteor, so the refraction is applied in the same way as for the stars. The annual aberration is
            #   not, as the directions of a meteor are measured in the frame of the Earth
            x, y = raDecToXYPP(points.ra_data, points.dec_data, jd, self.platepar, measurement=True)

            # Only draw the points inside the FOV and the image
            filtered_indices, _ = self.filterCatalogStarsInsideFOV(points_radec, remove_under_horizon=False, \
                sort_declination=True)
            inside = np.zeros(len(x), dtype=bool)
            inside[filtered_indices] = True
            inside &= (x > 0) & (x < self.platepar.X_res) & (y > 0) & (y < self.platepar.Y_res)

            markers.setData(x=x[inside] + 0.5, y=y[inside] + 0.5, pen=solution['pens'][inside], \
                size=self.geoMarkerSize())
            markers.show()

            # Legend entry with the marker and the name of the solution, followed by its stations in their
            #   colors
            stations = ' '.join('<span style="color: rgb({:d}, {:d}, {:d});">{:s}</span>'.format( \
                *self.wmpl_station_colors[station_id], station_id) \
                for station_id in dict.fromkeys(points.names))
            legend_lines.append('{:s} {:s}<br>&nbsp;&nbsp;{:s}'.format(solution['symbol'][1], \
                solution['name'], stations))

        self.wmpl_legend.setHtml('<br>'.join(legend_lines))
        self.wmpl_legend.setVisible(self.show_wmpl_legend and bool(legend_lines))


    def saveECSV(self):
        """ Save the picks into the GDEF ECSV standard. """

        # Compute the intensity sum done on the current frame (the ECSV is saved before the FTPdetectinfo,
        #   so it would otherwise be written without the photometry colored on the frame being shown)
        self.computeIntensitySum()

        # If no picks, save nothing and send no-picks to FTPDetectionInfo save
        if not any(pick['x_centroid'] is not None for picks in self.allPicks().values() for pick in picks.values()):
            return False

        isodate_format_file = "%Y-%m-%dT%H_%M_%S"
        isodate_format_entry = "%Y-%m-%dT%H:%M:%S.%f"

        # Reference time
        dt_ref = self.img_handle.beginning_datetime

        # ESCV files name
        ecsv_file_name = dt_ref.strftime(isodate_format_file) + '_RMS_' + self.config.stationID + ".ecsv"


        # Compute alt/az pointing
        azim, elev = trueOfDateRaDec2ApparentAltAz(self.platepar.RA_d, self.platepar.dec_d, self.platepar.JD, \
            self.platepar.lat, self.platepar.lon, refraction=False)

        # Compute FOV size
        fov_horiz, fov_vert = computeFOVSize(self.platepar)

        if self.img_handle.input_type == 'ff':
            ff_name = self.img_handle.current_ff_file
        else:
            ff_name = "FF_{:s}_".format(self.platepar.station_code) \
                          + self.img_handle.beginning_datetime.strftime("%Y%m%d_%H%M%S_") \
                          + "{:03d}".format(int(self.img_handle.beginning_datetime.microsecond//1000)) \
                          + "_0000000.fits"

        # Get the number of stars in the list
        if self.platepar.star_list is not None:
            n_stars = len(self.platepar.star_list)
        else:
            n_stars = 0

        # Picks of all fragments, as {fragment number: {frame: pick}}
        good_picks = {fragment_id: self.goodPicks(fragment_id) for fragment_id in self.allPicks()}

        # Following the GFE standard (Appendix 4), fragment k is in the columns with the suffix k (e.g. ra1, dec1),
        #   and the fragments are numbered from 0 to no_frags - 1. A number which was not picked gets empty columns
        #   and the others are not renumbered, as the same number is the same fragment at all stations of an event
        fragment_ids = range(1, max(k for k in good_picks if (k == 0) or good_picks[k]) + 1)

        # The annotation columns are only written if there are fragments or annotated picks
        annotated = (len(fragment_ids) > 0) or any(pick.get('flare', False) or (not pick.get('trajectory_use', True))
                                                   for pick in good_picks[0].values())

        # The notes of the fragments which have any, as {fragment number: {frame: note}}
        notes = {fragment_id: {frame: cleanNote(pick.get('note', '')) for frame, pick in picks.items()}
                 for fragment_id, picks in sorted(good_picks.items())}
        notes = {fragment_id: fragment_notes for fragment_id, fragment_notes in notes.items()
                 if any(fragment_notes.values())}

        # Write the meta header
        meta_dict = {
            'obs_latitude': self.platepar.lat,                        # Decimal signed latitude (-90 S to +90 N)
            'obs_longitude': self.platepar.lon,                       # Decimal signed longitude (-180 W to +180 E)
            'obs_elevation': self.platepar.elev,                      # Altitude in metres above MSL. Note not WGS84
            'origin': 'SkyFit2',                                      # The software which produced the data file
            'camera_id': self.config.stationID,                       # The code name of the camera, likely to be network-specific
            'cx' : self.platepar.X_res,                               # Horizontal camera resolution in pixels
            'cy' : self.platepar.Y_res,                               # Vertical camera resolution in pixels
            'photometric_band' : self.mag_band_string,                # The photometric band of the star catalogue
            'image_file' : ff_name,                                   # The name of the original image or video
            'isodate_start_obs': str(dt_ref.strftime(isodate_format_entry)), # The date and time of the start of the video or exposure
            'astrometry_number_stars' : n_stars,                      # The number of stars identified and used in the astrometric calibration
            'mag_label': 'mag_data',                                  # The label of the Magnitude column in the Point Observation data
            'no_frags': len(fragment_ids) + 1,                        # The number of meteoroid fragments described in this data
            'obs_az': azim,                                           # The azimuth of the centre of the field of view in decimal degrees. North = 0, increasing to the East
            'obs_ev': elev,                                           # The elevation of the centre of the field of view in decimal degrees. Horizon =0, Zenith = 90
            'obs_rot': rotationWrtHorizon(self.platepar),             # Rotation of the field of view from horizontal, decimal degrees. Clockwise is positive
            'fov_horiz': fov_horiz,                                   # Horizontal extent of the field of view, decimal degrees
            'fov_vert': fov_vert,                                     # Vertical extent of the field of view, decimal degrees
            'snr_definition': 'background_limited',                   # Definition of the reported SNR column
           }

        # The refraction of the stars and of the picks, the latter with the platepar they are converted with below
        pp_meta = copy.deepcopy(self.platepar)
        if self.meas_ground_points:
            pp_meta.switchToGroundPicks()
        meta_dict.update(refractionMeta(self.platepar, measurement_platepar=pp_meta))

        # The error of the calibration at the meteor (arcsec, one standard deviation): an offset common to all picks,
        #   and its change towards the ends of the track. Not written if it is not known
        picks_xy = [(pick['x_centroid'], pick['y_centroid']) for _, pick in sorted(self.pick_list.items()) \
            if (pick['x_centroid'] is not None) and (pick['mode'] != 0)]
        if picks_xy:
            meta_dict.update(calibrationErrorMeta(self.platepar, *zip(*picks_xy)))


        # Write the header
        out_str = """# %ECSV 0.9
# ---
# datatype:
"""

        # Declare the columns: the main fragment, its annotations, the same columns for every additional fragment, and
        #   the notes
        columns = ECSV_POINT_COLUMNS + (ECSV_ANNOTATION_COLUMNS if annotated else [])
        for fragment_id in fragment_ids:
            columns = columns + [(name + str(fragment_id), unit, datatype)
                                 for name, unit, datatype in ECSV_POINT_COLUMNS]
        columns = columns + [('note' + (str(fragment_id) if fragment_id else ''), None, 'string')
                             for fragment_id in notes]

        for name, unit, datatype in columns:
            out_str += "# - {" + "name: {:s}, {:s}datatype: {:s}".format(name, "unit: {:s}, ".format(unit)
                                                                          if unit else "", datatype) + "}\n"

        out_str += "# delimiter: ','\n# meta: !!omap\n"

        # Add the meta information
        for key in meta_dict:

            value = meta_dict[key]

            if isinstance(value, str):
                value_str = "'{:s}'".format(value)
            else:
                value_str = str(value)

            out_str += "# - {" + "{:s}: {:s}".format(key, value_str) + "}\n"


        out_str += "# schema: astropy-2.0\n"
        out_str += ",".join(name for name, _, _ in columns) + "\n"

        # Add the data, one row per frame on which any fragment was picked
        for frame in sorted(set(frame for picks in good_picks.values() for frame in picks)):

            pick = good_picks[0].get(frame)
            entry = self.ecsvPoint(frame, pick)

            if annotated:
                entry.append("{:6d}".format(frame))
                entry += ["", ""] if (pick is None) else ["{:5s}".format(str(pick.get('flare', False))),
                                                          "{:5s}".format(str(pick.get('trajectory_use', True)))]

            for fragment_id in fragment_ids:
                entry += self.ecsvPoint(frame, good_picks.get(fragment_id, {}).get(frame), additional=True)

            entry += [fragment_notes.get(frame, '') for fragment_notes in notes.values()]

            out_str += ",".join(entry) + "\n"



        ecsv_file_path = os.path.join(self.dir_path, ecsv_file_name)

        # Write file to disk
        with open(ecsv_file_path, 'w') as f:
            f.write(out_str)


        print("ESCV file saved to:", ecsv_file_path)

        return True


    def ecsvPoint(self, frame, pick, additional=False):
        """ The values of a fragment on one frame for the ECSV file, in the order of ECSV_POINT_COLUMNS.

        Arguments:
            frame: [int] Frame of the row.
            pick: [dict] Pick of the fragment on this frame, None if it was not picked.

        Keyword arguments:
            additional: [bool] The pick is of an additional fragment, which gets no magnitude if its photometry was
                not measured. The main fragment always had one then (intensity 1), which the readers of the files
                know. False by default.

        Return:
            [list] Strings. Only the time, which the GFE standard wants on every row, if there is no pick.
        """

        isodate_format_entry = "%Y-%m-%dT%H:%M:%S.%f"
        time_str = self.ecsvTime(frame, pick).strftime(isodate_format_entry)

        if pick is None:
            return [time_str] + [""]*(len(ECSV_POINT_COLUMNS) - 1)

        # Read the SNR and make sure it is finite and positive
        snr = pick['snr']
        if (snr is None) or (not np.isfinite(snr)) or (snr <= 0):

            # If SNR is missing or non-positive, report 0 and only the systematic magnitude error
            snr = 0.0
            mag_err_total = float(self.platepar.mag_lev_stddev)

        else:

            # Compute total magnitude error from background-limited SNR, per-frame flux floor, and
            #   photometric zero-point scatter
            mag_err_total = snrMagnitudeError(snr, flux_floor=FLUX_FLOOR_FRAME,
                systematic=self.platepar.mag_lev_stddev)

        # Use a modified platepar if ground points are being picked
        pp_tmp = copy.deepcopy(self.platepar)
        if self.meas_ground_points:
            pp_tmp.switchToGroundPicks()

        time_data = [self.img_handle.currentFrameTime(frame_no=frame)]

        # Compute measured RA/Dec from image coordinates
        jd_data, ra_data, dec_data, mag_data = xyToRaDecPP(time_data, [pick['x_centroid']],
            [pick['y_centroid']], [pick['intensity_sum']], pp_tmp, measurement=True)

        jd = jd_data[0]
        ra = ra_data[0]
        dec = dec_data[0]
        mag = mag_data[0]

        # Apply exposure ratio correction
        mag += self.computeExposureRatioCorrection()

        # Compute alt/az (topocentric, i.e. without refraction)
        azim, alt = trueRaDec2ApparentAltAz(ra, dec, jd, pp_tmp.lat, pp_tmp.lon, refraction=False)

        entry = [
            time_str,
            "{:10.6f}".format(ra), "{:+10.6f}".format(dec),
            "{:10.6f}".format(azim), "{:+10.6f}".format(alt),
            "{:9.3f}".format(pick['x_centroid']), "{:9.3f}".format(pick['y_centroid']),
            "{:10d}".format(int(pick['intensity_sum'])),
            "{:10d}".format(int(pick['background_intensity'])),
            "{:5s}".format(str(pick['saturated'])),
            "{:+7.2f}".format(mag), "{:+6.2f}".format(-mag_err_total), "{:+6.2f}".format(mag_err_total),
            "{:10.2f}".format(snr)
            ]

        # Without photometry, leave the intensity, the background, the magnitude and its errors empty
        if additional and (pick['intensity_sum'] <= 1):
            entry = ["" if name in ('integrated_pixel_value', 'background_pixel_value', 'mag_data', 'err_minus_mag',
                                    'err_plus_mag') else value
                     for (name, _, _), value in zip(ECSV_POINT_COLUMNS, entry)]

        return entry


    def ecsvTime(self, frame, pick):
        """ The time of a frame in the ECSV file.

        Arguments:
            frame: [int] Frame.
            pick: [dict] Pick on this frame, which gives the image row for the rolling shutter correction. None for
                the time of the frame itself.

        Return:
            [datetime] The time.
        """

        # Reference time
        dt_ref = self.img_handle.beginning_datetime

        # Normalize the frame number to the actual time
        frame_dt = self.img_handle.currentFrameTime(frame_no=frame, dt_obj=True)
        frame_no = (frame_dt - dt_ref).total_seconds()*self.img_handle.fps

        # Get the rolling shutter corrected (or not, depending on the config) frame number
        if (pick is not None) and (self.config.deinterlace_order == -1):
            frame_no = self.getRollingShutterCorrectedFrameNo(frame_no, pick)

        # If the global shutter is used, the frame number can only be an integer
        if self.config.deinterlace_order == -2:
            frame_no = round(frame_no, 0)

        # Compute the time relative to the reference JD
        t_rel = frame_no/self.img_handle.fps

        # Determine whether to save the raw times that came with in the data
        save_raw_times = False
        if (self.img_handle.input_type == "vid") or (self.img_handle.input_type == "dfn"):
            save_raw_times = True

        if self.img_handle.input_type == "images":
            if self.img_handle.fripon_mode or self.img_handle.uwo_png_mode:
                save_raw_times = True

        # With the times of the frames, the time of the frame of the pick (and its row). This comes before the
        #   raw times, so a UWO PNG or FRIPON sequence given a frame time file gets the rolling shutter delay of
        #   the row like in FTPdetectinfo
        if self.perFrameTimes() and (pick is not None):
            return self.pickTime(frame, pick)

        # For UWO .vid files DFN data, don't normalize the time to the FPS, as the time is GPS-synced
        elif self.perFrameTimes() or save_raw_times:
            return frame_dt

        # Compute the datetime of the point
        return dt_ref + datetime.timedelta(seconds=t_rel)


    def perFrameTimes(self):
        """ Whether the frames are timed from a file with the time of every frame (e.g. the frametimes file of a
            timelapse, see RMS.Formats.FrameTimes), and not from a beginning and a frame rate.
        """

        return getattr(self.img_handle, 'frame_time_table', None) is not None

    def pickTime(self, frame, pick):
        """ The time of a pick on an input with the time of every frame: the time of its frame, plus the rolling
            shutter delay of its row within one frame period of the camera (camera_fps). The frames are not evenly
            spaced (e.g. a timelapse, single frames of the camera seconds apart), so the delay is not a fraction of
            the spacing of the frames, and the time is not rounded to a frame.

        Arguments:
            frame: [int] Frame of the pick.
            pick: [dict] The pick (its row is y_centroid).

        Return:
            [datetime] The time of the pick.
        """

        frame_dt = self.img_handle.currentFrameTime(frame_no=frame, dt_obj=True)

        # The delay of the row of the pick in frames of the camera, as a time (the frame rate of the camera, not a
        #   given FPS, see __init__)
        if self.config.deinterlace_order == -1:
            camera_fps = getattr(self, 'camera_fps', None) or self.config.fps
            delay = self.getRollingShutterCorrectedFrameNo(0.0, pick, fps=camera_fps)/camera_fps
            frame_dt += datetime.timedelta(seconds=float(delay))

        return frame_dt

    def getRollingShutterCorrectedFrameNo(self, frame, pick, fps=None):
        """ Given a pick object, return rolling shutter corrected (or not, depending on the config) frame
            number.

        Keyword arguments:
            fps: [float] The frame rate of the frames (the readout time in frames depends on it). None by default
                (the frame rate of the input).
        """

        # Correct the rolling shutter effect
        if self.config.deinterlace_order == -1:

            # Get image height
            if self.img_handle is None:
                img_h = self.config.height

            else:
                img_h = self.img.data.shape[1]

            # Compute the corrected frame time, with the readout time of the rows of the sensor and the crop of
            #   the capture for the inputs from the RMS capture (see RMS.Routines.RollingShutterCorrection)
            if fps is None:
                fps = getattr(self.img_handle, 'fps', None) if self.img_handle is not None else None
            cropped = (self.img_handle is None) or RollingShutterCorrection.croppedInput(self.img_handle.input_type)
            frame_no = RollingShutterCorrection.correctFrameTime(frame, pick['y_centroid'], img_h, self.config,
                                                                 fps=fps, cropped=cropped)

        # If global shutter, do no correction
        else:
            frame_no = frame

        return frame_no

    def printFrameRate(self):
        try:
            print('FPS: {}'.format(np.average(self.frames)))
            self.frames[self.i] = 1/(time.time() - self.time)
            self.i = (self.i + 1)%self.n
        except ZeroDivisionError:
            pass
        self.time = time.time()

    def furthestStar(self, miss_this_one=False, min_separation=15):
        """
        Find the star which is furthest away from all other stars that have already been matched.

        Keyword arguments:
            miss_this_one: Return coordinates of a different star at random, but don't mark anything.
            min_separation: Minimum separation in pixels between stars.

        Returns: 
            (x,y) integers of the image location of the furthest star away from all other matched stars.

        """

        # Strategy

        # Working in image coordinates

        # Get two lists marked_x, marked_y of each marked star - getMarkedStars()
        # Get three lists candidate_x, candidate_y of each unmarked star, and the distance to nearest
        # marked star which is more than minimum separation away

        # Get star with the greatest distance to the nearest marked star



        # Return the image coordinates of the star which is furthest away from any marked star
        # Create marked_x, marked_y in image coordinates which is composed of matched stars and unsuitable stars

        # Get all the matched stars in image coordinates



        def getMarkedStars(include_unsuitable=True):

            """

            Returns: a list of stars which are either marked as paired, or bad in image coordinates

            """

            marked_x, marked_y = [], []
            coords_list = self.paired_stars.imageCoords()
            for coords in coords_list:
                marked_x.append(coords[0])
                marked_y.append(coords[1])

            if include_unsuitable:
                coords_list = self.unsuitable_stars.imageCoords()
                for coords in coords_list:
                    marked_x.append(coords[0])
                    marked_y.append(coords[1])

            return marked_x, marked_y
        ##############################################################################################################

        def isDouble(x,y, reference_x_list, reference_y_list, min_separation=5):

            """
            Are x,y coordinates which are very close to, but distinct from all coordinates in reference list

            Args:
                x: image coordinates of star
                y: image coordinates of star
                reference_x_list: list of x image coordinates
                reference_y_list: list of y image coordinates

            Returns:
                [bool] True if star is within min_separation of another star
            """

            for reference_x, reference_y in zip(reference_x_list, reference_y_list):
                # Check if this the reference is the same star
                if reference_x == x and reference_y == y:
                    continue
                if ((reference_x - x) ** 2 + (reference_y - y) ** 2) ** 0.5 < min_separation:
                    return True

            return False
        ##############################################################################################################

        def getVisibleUnmarkedStarsAndDistanceToMarked(marked_x_list, marked_y_list, min_separation=15):

            """
            From the catalogue of filtered stars return a lists of coordinates stars which are not marked,
            and another list which is the distance to the nearest marked star

            Args:
                marked_x_list: list of marked star x coordinates
                marked_y_list: list of marked star y coordinates
                min_separation: minimum separation to be regarded as a different stra

            Returns:
                unmarked_x_list: list of unmarked star x coordinates
                unmarked_y_list: list of unmarked star x coordinates
                dist_nearest_marked_list: distance of the nearest marked star for returned star coordinates


            """

            # Is there a way to get this in image coordinates directly
            visible_ra_list = [star[0] for star in self.catalog_stars_filtered]
            visible_dec_list = [star[1] for star in self.catalog_stars_filtered]

            # Convert all visible star to image coordinates

            visible_x, visible_y = raDecToXYPP(np.array(visible_ra_list), np.array(visible_dec_list),
                                               datetime2JD(self.img_handle.currentFrameTime(dt_obj=True)),
                                               self.platepar)

            # Handle jump when no stars are marked - just pick and return a single random star
            if len(marked_x_list) == 0 or len(marked_y_list) == 0:
                random_star = random.randint(0, len(visible_x) - 1)
                return [visible_x[random_star]], [visible_y[random_star]], [np.inf], [np.inf]

            # Iterate through all visible stars creating a list of stars which are more than
            # min separation from a marked star, and then add coordinates of the visible star
            # and minimum distance to the nearest marked star, which is more than min_separation away
            # If a visible star is too close to an already marked star then ignore this star
            # and do not append to the candidate star list

            candidate_x_list, candidate_y_list, dist_nearest_marked_list = [], [], []


            # Reject stars which are too close to the edge
            edge_margin = 5 # px

            for x, y in zip(visible_x, visible_y):
                ignore_this_star = False

                if isDouble(x,y, visible_x, visible_y):
                    continue

                nearest_pixel_separation = np.inf

                for marked_x, marked_y in zip(marked_x_list, marked_y_list):
                    
                    # calculate cartesian separation
                    pixel_separation = ((marked_x - x) ** 2 + (marked_y - y) ** 2) ** 0.5
                    
                    # If this star is less than minimum separation away
                    if pixel_separation < min_separation or ignore_this_star:
                        # do not use this visible star in any further iteration
                        ignore_this_star = True
                        break
                    
                    # If this star is too close to the edge, do not use it
                    if (x < edge_margin) or (x > self.platepar.X_res - edge_margin) or \
                        (y < edge_margin) or (y > self.platepar.Y_res - edge_margin):

                        ignore_this_star = True
                        break


                    else:
                        if pixel_separation < nearest_pixel_separation:

                            # Update the x, y coordinates and the nearest star by pixel separation
                            nearest_x, nearest_y, nearest_pixel_separation = x, y, pixel_separation


                # Append once for each visible star that is not marked to be ignored
                if not ignore_this_star:
                    candidate_x_list.append(nearest_x)
                    candidate_y_list.append(nearest_y)
                    dist_nearest_marked_list.append(nearest_pixel_separation)

            return candidate_x_list, candidate_y_list, dist_nearest_marked_list, nearest_pixel_separation
        
        ######################################################################################################

        marked_x_list, marked_y_list = getMarkedStars(include_unsuitable=False)
        max_distance_between_paired = maxDistBetweenPoints(marked_x_list, marked_y_list)

        marked_x_list, marked_y_list = getMarkedStars(include_unsuitable=True)
        unmarked_x_list, unmarked_y_list, dist_nearest_marked_list, distance_between_unmarked = \
            getVisibleUnmarkedStarsAndDistanceToMarked(marked_x_list, marked_y_list, 
                                                       min_separation=min_separation)

        if len(dist_nearest_marked_list) == 0:
            print("No stars left to pick")
            return marked_x_list[-1], marked_y_list[-1], max_distance_between_paired

        if miss_this_one:
            # Pick a distance at random
            next_star_index = dist_nearest_marked_list.index(random.choice(dist_nearest_marked_list))
        else:
            # Find the index of this star
            next_star_index = dist_nearest_marked_list.index(max(dist_nearest_marked_list))


        # Return coordinates of next star and maximum pixel distance between marked stars

        return unmarked_x_list[next_star_index], unmarked_y_list[next_star_index], max_distance_between_paired



if __name__ == '__main__':
    ### COMMAND LINE ARGUMENTS

    # Init the command line arguments parser
    arg_parser = argparse.ArgumentParser(description="Tool for fitting astrometry plates and photometric calibration.")

    arg_parser.add_argument('input_path', metavar='INPUT_PATH', type=str, nargs='?', default=None,
                            help='Path to the folder with FF or image files, path to a video file, to a night archive'
                                 ' (*_detected.tar.bz2, or *_imgdata.tar.bz2 with *_metadata.tar.bz2 next to it),'
                                 ' or to a state file. Files saved from an archive are put in a folder next to it.'
                                 ' If images or videos are given, their names must be in the format: YYYYMMDD_hhmmss.uuuuuu'
                                 ' If not provided, a dialog will prompt for selection.')

    arg_parser.add_argument('-c', '--config', nargs=1, metavar='CONFIG_PATH', type=str,
                            help="Path to a config file which will be used instead of the default one."
                                 " To load the .config file in the given data directory, write '.' (dot).")

    arg_parser.add_argument('-r', '--fr', action="store_true", \
        help="""Use FR files. """)

    arg_parser.add_argument('-t', '--timebeg', nargs=1, metavar='TIME', type=str,
                            help="The beginning time of the video file in the YYYYMMDD_hhmmss.uuuuuu format.")

    arg_parser.add_argument('-f', '--fps', metavar='FPS', type=float,
                            help="Frames per second when images are used. If not given, it will be read from the config file.")

    arg_parser.add_argument('--frametimes', metavar='FRAME_TIMES_PATH', type=str,
                            help="File with the time of every frame of a video or an image folder, for frames which "
                            "are not evenly spaced. A JSON file with {frame index: time} or a list of times, the "
                            "times as YYYYMMDD_HHMMSS_mmm, ISO 8601 (YYYY-MM-DDTHH:MM:SS.ffffff, UTC) or Unix "
                            "seconds (e.g. the *_frametimes.json of a timelapse, which is used without this "
                            "option when it is next to the video); or the FT files of the capture for a video of "
                            "the capture or FF files: an FT_*.bin file, a folder of them or an *_FT.tar.bz2 "
                            "archive (without this option, they are looked for in the folder of the input and in "
                            "the TimeFiles folder of the station).")

    arg_parser.add_argument('-g', '--gamma', metavar='CAMERA_GAMMA', type=float,
                            help="Camera gamma value. Science grade cameras have 1.0, consumer grade cameras have 0.45. "
                                 "Adjusting this is essential for good photometry, and doing star photometry through SkyFit"
                                 " can reveal the real camera gamma.")

    arg_parser.add_argument('-p', '--geopoints', metavar='GEO_POINTS_PATH', type=str,
                            help="Path to a file with a list of geo coordinates which will be projected on "
                                 "the image as seen from the perspective of the observer. One point per line: "
                                 "name, latitude (deg), longitude (deg), height above sea level (m).")
    
    arg_parser.add_argument('-n', '--nobg', action="store_true", \
                            help="Do not subtract the background when doing photometry. This is useful when "
                            "calibrating saturated objects, as the background can vary between images and the " 
                            "idea is that the intensity is used as a measure of the radius of the saturated "
                            "object.")
    
    arg_parser.add_argument('--peribg', action="store_true", \
                            help="Compute the background using the periphery around coloured pixels instead "
                            "of the avepixel image. This is useful when the avepixel is contaminated by the "
                            "measured object.")
    
    arg_parser.add_argument('--flipud', action="store_true", \
                            help="Flip the image upside down. Only applied to images and videos.")

    arg_parser.add_argument('--sattracks', action="store_true", \
                            help="Show satellite tracks overlaid on the image and automatically compute tracks when advancing frames (requires internet to download TLEs).")

    arg_parser.add_argument('--tle_file', type=str, default=None,
                            help="Path to a specific TLE file to use for satellite tracks (skips download). "
                            "Alternatively, a directory containing TLE files can be specified. The code will"
                            " automatically select the TLE file closest to the beginning time of the video.")




    arg_parser.add_argument('-m', '--mask', metavar='MASK_PATH', type=str,
                            help="Path to a mask file which will be applied to the star catalog")
    
    arg_parser.add_argument('--flatbiassub', action="store_true", \
        help="Subtract the bias from the flat. False by default.")

    arg_parser.add_argument('--expratio', metavar='EXPOSURE_RATIO', type=float, default=1.0,
                            help="Exposure ratio between stars and meteor segments. Used for static images " 
                            "where the stars are continuously exposed but the meteors/fireballs are chopped "
                            "up by a shutter. For example, a 30 s exposure with meteor segments at 20 FPS "
                            "results in a exposure ratio of 600.")



    # Parse the command line arguments
    cml_args = arg_parser.parse_args()

    #########################


    # Parse the beginning time into a datetime object
    if cml_args.timebeg is not None:

        time_formats_to_try = ["%Y%m%d_%H%M%S.%f", "%Y%m%d_%H%M%S", "%Y%m%d-%H%M%S.%f", "%Y%m%d-%H%M%S"]

        beginning_time = None
        for time_format in time_formats_to_try:
            try:
                beginning_time = datetime.datetime.strptime(cml_args.timebeg[0], time_format)
                break
            except ValueError:
                pass

        if beginning_time is None:
            raise ValueError("The beginning time format is not recognized! Please use one of the following formats: "
                                + ", ".join(time_formats_to_try))

    else:
        beginning_time = None

    app = QtWidgets.QApplication(sys.argv)

    # If the state file was given, load the state
    if cml_args.input_path is not None and cml_args.input_path.endswith('.state'):

        dir_path, state_name = os.path.split(cml_args.input_path)
        config = cr.loadConfigFromDirectory(cml_args.config if cml_args.config is not None else '.', cml_args.input_path)

        # Create plate_tool without calling its constructor then calling loadstate
        plate_tool = PlateTool.__new__(PlateTool)
        super(PlateTool, plate_tool).__init__()

        if cml_args.mask is not None:
            print("Given a path to a mask at {}".format(cml_args.mask))
            mask = getMaskFile(os.path.expanduser(cml_args.mask), config)

        elif os.path.exists(os.path.join(config.rms_root_dir, config.mask_file)):
            print("No mask specified loading mask from {}".format(os.path.join(config.rms_root_dir, config.mask_file)))
            mask = getMaskFile(config.rms_root_dir, config)

        elif os.path.exists("mask.bmp"):
            mask = getMaskFile(".", config)

        elif True:
            mask = None

        # If the dimensions of the mask do not match the config file, ignore the mask
        if (mask is not None) and (not mask.checkResolution(config.width, config.height)):
            print("Mask resolution ({:d}, {:d}) does not match the image resolution ({:d}, {:d}). Ignoring the mask.".format(
                mask.width, mask.height, config.width, config.height))
            mask = None

        plate_tool.loadState(dir_path, state_name, beginning_time=beginning_time, mask=mask,
                             frame_times=cml_args.frametimes)

        # Initialize satellite track related attributes for loaded state
        plate_tool.show_sattracks = cml_args.sattracks
        plate_tool.auto_compute_sattracks = cml_args.sattracks  # Auto-compute if --sattracks flag used
        plate_tool.tle_file = cml_args.tle_file
        plate_tool.satellite_tracks = []
        plate_tool.sat_track_curves = []
        plate_tool.sat_track_labels = []
        if plate_tool.show_sattracks:
            plate_tool.loadSatelliteTracks()

    elif cml_args.input_path is not None:

        # CLI provided an input path — load directly
        input_path = cml_args.input_path.replace('"', '')

        # Extract an archive and go on with its folder
        if isNightArchive(input_path):
            try:
                input_path = openNightArchive(input_path).dir_path
            except NightArchiveError as e:
                sys.exit(str(e))

        if os.path.isfile(input_path):
            dir_path = os.path.dirname(input_path)
        else:
            dir_path = input_path

        # Load the config file
        # If no -c flag given, use '.' to auto-detect the .config in the data directory
        # (same as changeStation does via the File Manager)
        config = cr.loadConfigFromDirectory(cml_args.config if cml_args.config is not None else '.', dir_path)

        if cml_args.mask is not None:
            print("Given a path to a mask at {}".format(cml_args.mask))
            mask = getMaskFile(os.path.expanduser(cml_args.mask), config)

        elif os.path.exists(os.path.join(config.rms_root_dir, config.mask_file)):

            print("No mask specified loading mask from {}".format(os.path.join(config.rms_root_dir, config.mask_file)))
            mask = getMaskFile(config.rms_root_dir, config)

        elif os.path.exists("mask.bmp"):
            mask = getMaskFile(".", config)

        else:
            mask = None

        # If the dimensions of the mask do not match the config file, ignore the mask
        if (mask is not None) and (not mask.checkResolution(config.width, config.height)):
            print("Mask resolution ({:d}, {:d}) does not match the image resolution ({:d}, {:d}). Ignoring the mask.".format(
                mask.width, mask.height, config.width, config.height))
            mask = None

        # Init SkyFit with data
        plate_tool = PlateTool(input_path, config, beginning_time=beginning_time, fps=cml_args.fps, \
            gamma=cml_args.gamma, use_fr_files=cml_args.fr, geo_points_input=cml_args.geopoints, \
            mask=mask, nobg=cml_args.nobg, peribg=cml_args.peribg, flipud=cml_args.flipud, \
            flatbiassub=cml_args.flatbiassub, exposure_ratio=cml_args.expratio, show_sattracks=cml_args.sattracks, \
            tle_file=cml_args.tle_file, frame_times=cml_args.frametimes)

    else:

        # No input path — launch empty PlateTool, File Manager opens automatically
        plate_tool = PlateTool(beginning_time=beginning_time, fps=cml_args.fps,
            gamma=cml_args.gamma, use_fr_files=cml_args.fr, geo_points_input=cml_args.geopoints,
            nobg=cml_args.nobg, peribg=cml_args.peribg, flipud=cml_args.flipud,
            flatbiassub=cml_args.flatbiassub, exposure_ratio=cml_args.expratio,
            show_sattracks=cml_args.sattracks, tle_file=cml_args.tle_file, frame_times=cml_args.frametimes)



    # Run the GUI app
    sys.exit(app.exec())
