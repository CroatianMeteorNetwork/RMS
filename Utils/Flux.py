""" Compute single-station meteor shower flux. """

# WARNING: This code will only run in Python 3+
# Python 2 issues:
#   - unexpected behaviour of the pointInsideConvexPolygonSphere (all points are always False)
#   - pyYAML doesn't work on Python 2

from __future__ import print_function, division, absolute_import

import argparse
import collections
import configparser
import datetime
import functools
import itertools
import json
import os
import sys
import zlib

if sys.version_info[0] >= 3:
    import astropy.table
    import astropy.units
    import astropy.coordinates

import ephem
import matplotlib.dates as mdates
from matplotlib import scale as mscale
import matplotlib.pyplot as plt
import numpy as np
import scipy.stats
from RMS.Logger import LoggingManager, getLogger


# Get the logger from the main module
log = getLogger("rmslogger")


from RMS.Astrometry.ApplyAstrometry import (
    getFOVSelectionRadius,
    raDecToXYPP,
    xyToRaDecPP,
)
from RMS.Astrometry.ApplyRecalibrate import applyRecalibrate, loadRecalibratedPlatepar, recalibrateSelectedFF
from RMS.Astrometry.AtmosphericExtinction import atmosphericExtinctionCorrection
from RMS.Astrometry.Conversions import AEH2Range, J2000_JD, areaGeoPolygon, date2JD, datetime2JD, jd2Date, \
    raDec2AltAz, trueRaDec2ApparentAltAz
from RMS.ExtractStars import extractStarsAndSave
from RMS.Formats import FFfile, Platepar, StarCatalog
from RMS.Formats.CALSTARS import readCALSTARS
import RMS.Formats.CALSTARS as CALSTARS
from RMS.Formats.FTPdetectinfo import findFTPdetectinfoFile, readFTPdetectinfo
from RMS.Formats.Showers import FluxShowers, loadRadiantShowers
from RMS.Math import angularSeparation, angularSeparationDeg, pointInsideConvexPolygonSphere
from RMS.Routines.FOVArea import fovArea, xyHt2Geo
from RMS.Routines.MaskImage import MaskStructure, getMaskFile
from RMS.Routines.SolarLongitude import jd2SolLonSteyaert, solLon2jdSteyaert, unwrapSol
from RMS.Misc import SegmentedScale, mkdirP

# Now that the Scale class has been defined, it must be registered so
# that ``matplotlib`` can find it.
mscale.register_scale(SegmentedScale)

from Utils.ShowerAssociation import heightModel, showerAssociation



# CONSTANTS

FIXED_BINS_NAME = "flux_fixed_bins"

FLUX_TIME_INTERVALS_JSON = "flux_time_intervals.json"

#


# Version of the per-block geometry. It names the folders and is written in the tables of the flux products
#   computed with it. Change it whenever the time-area product changes, so old and new tables are never combined.
BLOCK_GEOMETRY = 'block-v8'

# Versions of RMS (time of the last commit, as in the FTPdetectinfo files) since which a neural network rejects the
#   false detections, and since which the intensity filter is off for all stations with this network. Between them, it
#   was only off if the configuration file already contained the option of the network.
ML_FILTER_VERSION = '20221113_140013'
INTENSITY_FILTER_OFF_VERSION = '20261229_125847'

# Elevations of the Moon (deg) between which its light in the sky grows from nothing to its full strength, and elevation
#   of the Sun (deg) at which the twilight is as bright as the dark sky. Both are measured with the background level of
#   the images from 2400 nights of the GMN.
MOON_RISE_ELEVATION = (-2, 6)
TWILIGHT_SUN_ELEVATION = -14

# How much fainter visual observers see the meteors than the cameras (mag), for meteors with the reference speed (km/s).
#   It's only needed to convert the flux of the per-block geometry to the ZHR. The ZHR is defined by what visual
#   observers see, so this number is calibrated with published visual ZHRs of 10 showers between 2020 and 2025, seen
#   without strong moonlight. Its uncertainty is 0.1 mag, i.e. 7% in the ZHR. The ZHRs of the single showers agree with
#   the visual ones within 20%. The fluxes don't depend on it. The data and the fit are described in
#   Guides/FluxGeometry.md.
VISUAL_MAG_OFFSET = 2.05
VISUAL_REFERENCE_SPEED = 50.0

# Population indices for which the ZHR can be computed from a flux
VISUAL_INDEX_RANGE = (1.2, 6.0)

# Field of view of a visual observer, used to convert a flux to the ZHR: radius and elevation of its center (deg),
#   height of the meteors (km) and extinction (mag per air mass). They reproduce the area given by Koschack & Rendtel
#   (1990, WGN 18, 44) within 2% for population indices between 1.8 and 3.5.
VISUAL_FOV_RADIUS = 52.5
VISUAL_FOV_ELEVATION = 50.0
VISUAL_METEOR_HEIGHT = 100.0
VISUAL_EXTINCTION = 0.2

# Probability that a visual observer notices a meteor (Koschack & Rendtel 1990, WGN 18, 119), as fitted in the R package
#   vismeteor by J. Richter. It's 1 - exp(-z), where z is this polynomial of the magnitude difference between the star
#   limit and the meteor plus 0.5, starting with the linear term.
VISUAL_PERCEPTION = (0.0037, 0.0019, 0.00271, 0.0009)

# The magnitudes of shower meteors don't follow a single power law. The population index is given for +1.5, where most
#   cameras have their limit, and ln(r) increases by this much per magnitude toward brighter meteors. The value (0.12 +-
#   0.03) comes from the numbers of meteors recorded by cameras with different limits at the same time. Fainter meteors
#   are assumed to follow a power law with the same index as at +1.5. See Guides/FluxGeometry.md.
INDEX_REFERENCE_MAG = 1.5
INDEX_CURVATURE = 0.12

# Visual rate for a flux of 1 meteor / 1000 km^2 h at +6.5, tabulated at the first use: ln(r) and ln(rate) for every
#   pair of the visual magnitude offset and the curvature of the magnitude distribution
_visual_rate_tables = {}


class FluxConfig(object):
    def __init__(self):
        """Container for flux calculations."""

        # How many points to use to evaluate the FOV on each side of the image. Normalized to the longest
        #   side.
        self.side_points = 20

        # Minimum height (km).
        self.ht_min = 60

        # Maximum height (km).
        self.ht_max = 130

        # Height sampling delta (km).
        self.dht = 2

        # Limit of meteor's elevation above horizon (deg). 25 degrees by default.
        self.elev_limit = 20

        # Minimum radiant elevation in the time bin (deg). 25 degrees by default
        self.rad_elev_limit = 15

        # Radiant elevation correction exponent
        # See: Molau & Barentsen (2013) - Meteoroid stream flux densities and the zenith exponent
        # The per-block geometry uses entry_angle_loss instead.
        self.gamma = 1.5

        # Opt in only when using a separate set of flux products.
        self.block_geometry = False

        # Limiting magnitude of the meteor detector, used by the per-block geometry. Its numbers come from 483,000
        #   views of 69,000 meteors of all speeds, where the brightness of the meteor is known from at least two other
        #   sites. The meteors were matched directly between the stations, because the trajectory software leaves out
        #   the short ones. The numbers are not adjusted to any published rates.

        # Difference between the limiting magnitude and the photometric zero point, for a slow meteor at 100 km which
        #   leaves no trail during a frame, and for stars with the reference width (FWHM). The focal length of the lens
        #   makes no difference if the zero point is the same.
        self.meteor_limit_offset = -6.81
        self.meteor_reference_fwhm = 2.2

        # The limiting magnitude follows the measured photometric zero point, but only this share of the difference to
        #   the zero point of a typical camera counts. The more sensitive cameras have a little more noise, and the zero
        #   points of single nights have random errors. If all of it was used, the population index, which follows from
        #   the comparison of cameras with different limiting magnitudes, would be too low.
        self.zero_point_reference = 10.35
        self.zero_point_share = 0.94

        # A meteor which crosses the atmosphere faster is visible on fewer frames. The loss (mag) per factor of 10 in
        #   the vertical speed begins at this speed (km/s). It's the same as for a detector whose signal to noise ratio
        #   grows with the square root of the number of frames (1.25).
        self.duration_loss_start = 25.0
        self.duration_loss = 1.24

        # Loss (mag) per factor of 10 in the width of the stars. The light of wider stars and meteors is spread over
        #   more pixels.
        self.fwhm_loss = 1.62

        # Share of the vignetting in the calibration files which counts for the detection of meteors. The coefficient
        #   of most calibrations is a fixed value which is too large. The number follows from meteors which were in the
        #   field of view of several cameras, each time at a different place in the image.
        self.vignetting_share = 0.86

        # Loss (mag) per air mass towards the horizon, relative to the zenith. It's larger than the extinction alone,
        #   because the sky close to the horizon is also brighter.
        self.horizon_loss = 0.41

        # Trails longer than this number of star widths (FWHM) per frame are harder to detect. The loss (mag) per factor
        #   of 10 in the length is smaller than the drop in the surface brightness (2.5), because a longer trail is
        #   easier to find.
        self.trail_loss_start = 2.0
        self.trail_loss = 1.52

        # Until November 2022, RMS rejected detections by their peak brightness (min_patch_intensity_multiplier). It has
        #   been replaced by a neural network, but many stations used both until December 2026. This intensity filter
        #   needs a certain brightness on the image, so the number of frames is less important, and only trails longer
        #   than four star widths per frame make the meteor too faint. The threshold is proportional to the multiplier,
        #   and the offset was measured with the usual one. The multiplier is read from the configuration of the
        #   station.
        self.min_patch_intensity_multiplier = 0.0
        self.intensity_filter_reference = 2.5
        self.intensity_filter_offset = -7.60
        self.intensity_filter_trail_start = 4.0
        self.intensity_filter_duration_loss = 0.48

        # Share of the meteors which are recorded, as a function of their magnitude: the highest share, the steepness of
        #   the curve (per mag) without and with the intensity filter, and the scatter (mag) between meteors of the same
        #   magnitude, because some of them are easier to detect. The limiting magnitude is in the middle of the curve.
        self.detection_best = 0.956
        self.detection_steepness = 4.71
        self.intensity_filter_steepness = 5.19
        self.detection_scatter = 0.26

        # A meteoroid which enters the atmosphere at a low angle produces a longer and fainter meteor. This is the loss
        #   (mag) per factor of 10 in the sine of the radiant elevation. The zenith exponent of the number of meteors
        #   brighter than a certain magnitude is thus 1 + entry_angle_loss*log10(r), where r is the index at this
        #   magnitude. The longer duration is in the limiting magnitude of the detector (duration_loss). The value was
        #   measured with the numbers of 1.7 million meteors of nine showers while their radiants were rising and
        #   setting (2.00 +- 0.04). Light curves of more sensitive cameras give 2.1.
        self.entry_angle_loss = 2.00

        # Loss of meteors in moonlight and in twilight, given as the logarithm of the number under a dark sky over
        #   the number under the bright sky. It was measured with cameras which observed at the same time under skies
        #   of different brightness. The changes of the photometric zero point are not included.
        # The loss in the moonlight grows up to this value, and half of it is reached when the moonlight is as many
        #   times brighter than the dark sky as the scale says.
        self.moonlight_loss = 0.35
        self.moonlight_scale = 5.0
        # The loss in the twilight is proportional to its brightness relative to the dark sky
        self.twilight_loss = 0.05
        # Observations in a brighter twilight aren't used, because its loss isn't known well. The Sun is then 12 deg
        #   below the horizon.
        self.twilight_max = 4.0

        # Minimum distance of the end of the meteor to the radiant (deg)
        self.rad_dist_min = 15

        # Minimum meteor angular velocity in the middle of the FOV (deg/s)
        self.ang_vel_min = 4.0

        # Maximum angular velocity (deg/s), only used by the per-block geometry. The detector leaves out faster objects
        #   on purpose. Its limit was 35 deg/s for a long time, and it already misses more of the meteors just below.
        self.ang_vel_max = 30.0

        # Subdivide the time bin into the given number of subbins
        self.sub_time_bins = 2

        # Minimum number of meteors in the time bin
        self.meteors_min = 3

        # Default star FWHM, it it's not available (pz)
        # FWHM of the stars (px) for old data without FWHM in the CALSTARS files (3 px in the definition of the
        #   FWHM of older CALSTARS files, which was larger by sqrt(2))
        self.default_fwhm = 2.1

        # Filter out nights which have too many detections - it is assumed that the false positives are
        #   present if there are too many sporadic meteors
        self.max_sporadics_per_hr = 20


    def meteorLimitSettings(self):
        """ Settings of the limiting magnitude of the meteor detector, to be stored with the results. Results computed
            with different settings are kept apart.

        Return:
            [dict] Names and values of the settings.
        """

        names = ('meteor_limit_offset', 'meteor_reference_fwhm', 'zero_point_reference', 'zero_point_share',
            'duration_loss_start', 'duration_loss', 'fwhm_loss', 'vignetting_share', 'horizon_loss',
            'trail_loss_start', 'trail_loss', 'min_patch_intensity_multiplier', 'intensity_filter_reference',
            'intensity_filter_offset', 'intensity_filter_trail_start', 'intensity_filter_duration_loss',
            'detection_best', 'detection_steepness', 'intensity_filter_steepness', 'detection_scatter',
            'entry_angle_loss', 'moonlight_loss', 'moonlight_scale', 'twilight_loss', 'twilight_max', 'ang_vel_max')
        return {name: float(getattr(self, name)) for name in names}


    def zenithExponent(self, population_index):
        """ Exponent of the sine of the radiant elevation, which describes how the number of meteors falls with it.

        Arguments:
            population_index: [float] Population index.

        Return:
            [float] The same value for all showers with the earlier geometry. With the per-block geometry it follows
                from the entry angle.
        """

        if self.block_geometry:
            return 1 + self.entry_angle_loss*np.log10(population_index)

        return self.gamma


class FluxMeasurements(object):
    def __init__(self):
        """ Container for flux measurements. """

        # Init the data arrays
        self.resetDataArrays()


        ### ECSV parameters ###

        self.format_version = 1.0
        self.format_date = "2022-02-24"
        self.format_version_str = "{:.3f} ({:s})".format(self.format_version, self.format_date)

        ### ###

    def initMetadata(self, shower_code, mass_index, population_index, gamma, shower_velocity, shower_height, \
        star_fwhm, mean_sensitivity, mean_range, raw_col_area, ci):

        self.shower_code = shower_code
        self.mass_index = mass_index
        self.population_index = population_index
        self.gamma = gamma
        self.shower_velocity = shower_velocity
        self.shower_height = shower_height
        self.star_fwhm = star_fwhm
        self.mean_sensitivity = mean_sensitivity
        self.mean_range = mean_range
        self.raw_col_area = raw_col_area
        self.ci = ci

    def resetDataArrays(self):

        # Initialize empty table
        self.table = astropy.table.Table()

        # Init data arrays
        self.sol_lon_data = []
        self.times_data = []
        self.meteors_data = []
        self.rad_elev_data = []
        self.rad_dist_data = []
        self.ang_vel_data = []
        self.v_init_data = []
        self.total_corrections_data = []
        self.eff_col_area_data = []
        self.eff_col_area_6_5_lm_data = []
        self.time_bin_data = []
        self.stellar_lm_data = []
        self.meteor_lm_data = []
        self.reference_mag_data = []
        self.flux_meteor_lm_data = []
        self.flux_6_5_lm_data = []
        self.flux_6_5_lm_ci_lower_data = []
        self.flux_6_5_lm_ci_upper_data = []


    def addEntry(self, sol_lon, times, meteors, rad_elev, rad_dist, ang_vel, v_init, total_corrections, \
        eff_col_area, eff_col_area_6_5_lm, time_bin, stellar_lm, meteor_lm, flux_meteor_lm, flux_6_5_lm, \
        flux_6_5_lm_ci_lower, flux_6_5_lm_ci_upper, reference_mag=np.nan):
        """ Append one observation, keeping the field-centre limit and reference magnitude separate.

        Arguments:
            sol_lon: [float] Solar longitude in degrees.
            times: [datetime] UTC time of the observation.
            meteors: [int] Number of detections.
            rad_elev: [float] Radiant elevation in degrees.
            rad_dist: [float] Radiant distance from the field centre in degrees.
            ang_vel: [float] Angular speed in degrees per second.
            v_init: [float] Initial speed in km/s.
            total_corrections: [float] Median block correction.
            eff_col_area: [float] Effective collecting area in square kilometres.
            eff_col_area_6_5_lm: [float] Area at magnitude +6.5 in square kilometres.
            time_bin: [float] Duration in hours.
            stellar_lm: [float] Stellar limiting magnitude.
            meteor_lm: [float] Meteor limiting magnitude at the field centre.
            flux_meteor_lm: [float] Rate per 1000 square kilometre hours at the meteor limit.
            flux_6_5_lm: [float] Rate per 1000 square kilometre hours at +6.5.
            flux_6_5_lm_ci_lower: [float] Lower confidence limit on the rate at +6.5.
            flux_6_5_lm_ci_upper: [float] Upper confidence limit on the rate at +6.5.

        Keyword arguments:
            reference_mag: [float] Reference magnitude for per-block geometry, weighted with the time-area product.
        """


        self.sol_lon_data.append(sol_lon)
        self.times_data.append(times)
        self.meteors_data.append(meteors)
        self.rad_elev_data.append(rad_elev)
        self.rad_dist_data.append(rad_dist)
        self.ang_vel_data.append(ang_vel)
        self.v_init_data.append(v_init)
        self.total_corrections_data.append(total_corrections)
        self.eff_col_area_data.append(eff_col_area)
        self.eff_col_area_6_5_lm_data.append(eff_col_area_6_5_lm)
        self.time_bin_data.append(time_bin)
        self.stellar_lm_data.append(stellar_lm)
        self.meteor_lm_data.append(meteor_lm)
        self.reference_mag_data.append(reference_mag)
        self.flux_meteor_lm_data.append(flux_meteor_lm)
        self.flux_6_5_lm_data.append(flux_6_5_lm)
        self.flux_6_5_lm_ci_lower_data.append(flux_6_5_lm_ci_lower)
        self.flux_6_5_lm_ci_upper_data.append(flux_6_5_lm_ci_upper)


    def saveECSV(self, ecsv_file_path):
        """ Save the ECSV file with flux data. """

        ### Initialize metadata ###

        self.table.meta['description'] = "Global Meteor Network flux measurements"
        self.table.meta['format_version'] = self.format_version_str
        self.table.meta['shower'] = str(self.shower_code)
        self.table.meta['mass_index'] = self.mass_index
        self.table.meta['population_index'] = self.population_index
        self.table.meta['gamma'] = self.gamma
        self.table.meta['shower_velocity'] = astropy.units.Quantity(self.shower_velocity, \
            unit=astropy.units.km/astropy.units.s)
        self.table.meta['shower_height'] = astropy.units.Quantity(self.shower_height, unit=astropy.units.km)
        self.table.meta['star_fwhm'] = astropy.units.Quantity(self.star_fwhm, unit=astropy.units.pix)
        self.table.meta['mean_sensitivity'] = self.mean_sensitivity
        self.table.meta['mean_range'] = astropy.units.Quantity(self.mean_range, unit=astropy.units.km)
        self.table.meta['raw_col_area'] = astropy.units.Quantity(self.raw_col_area, unit=1000*astropy.units.km**2)
        self.table.meta['confidence_interval'] = self.ci

        ### ###

        ### Initialize columns ###

        formats = {}

        # Solar longitude (deg)
        sol_lon_col = astropy.coordinates.Angle(self.sol_lon_data, unit=astropy.units.deg)
        sol_lon_col.info.description = "Solar longitude of bin edges"
        self.table['sol'] = sol_lon_col
        formats['sol'] = "%.8f"

        # Time (UTC)
        time_col = astropy.time.Time(self.times_data, format='datetime')
        time_col.info.description = "UTC time of bin edges"
        self.table['time'] = time_col

        # Meteors
        num_meteors_col = astropy.units.Quantity(self.meteors_data)
        num_meteors_col.info.description = "Number of meteors in the bin"
        self.table['meteors'] = num_meteors_col
        formats['meteors'] = "%d"

        # Radiant elevation
        rad_elev_col = astropy.coordinates.Angle(self.rad_elev_data, unit=astropy.units.deg)
        rad_elev_col.info.description = "Radiant elevation"
        self.table['rad_elev'] = rad_elev_col
        formats['rad_elev'] = "%.3f"

        # Radiant distance
        rad_dist_col = astropy.coordinates.Angle(self.rad_dist_data, unit=astropy.units.deg)
        rad_dist_col.info.description = "Radiant distance from the FOV center"
        self.table['rad_dist'] = rad_dist_col
        formats['rad_dist'] = "%.3f"

        # Angular velocity
        ang_vel_col = astropy.units.Quantity(self.ang_vel_data, unit=astropy.units.deg/astropy.units.s)
        ang_vel_col.info.description = "Angular velocity at the FOV center"
        self.table['ang_vel'] = ang_vel_col
        formats['ang_vel'] = "%.3f"

        # Shower initial velocity
        v_init_col = astropy.units.Quantity(self.v_init_data, unit=astropy.units.km/astropy.units.s)
        v_init_col.info.description = "Apparent meteor velocity in the middle of the time bin"
        self.table['v_init'] = v_init_col
        formats['v_init'] = "%.3f"

        # Total corrections
        total_corrections_col = astropy.units.Quantity(self.total_corrections_data)
        total_corrections_col.info.description = "Total correction applied to the raw collecting area"
        self.table['total_corrections'] = total_corrections_col
        formats['total_corrections'] = "%.4f"

        # Corrected effective collection area to the observed limiting magnitude
        eff_col_area_col = astropy.units.Quantity(self.eff_col_area_data, unit=astropy.units.km**2)
        eff_col_area_col.info.description = "Effective collecting area corrected to observed meteor magnitude"
        self.table['eff_col_area'] = eff_col_area_col
        formats['eff_col_area'] = "%.2f"

        # Corrected effective collection area to +6.5M (km^2)
        eff_col_area_6_5_lm_col = astropy.units.Quantity(self.eff_col_area_6_5_lm_data, \
            unit=astropy.units.km**2)
        eff_col_area_6_5_lm_col.info.description = "Effective collecting area corrected to +6.5M meteor magnitude"
        self.table['eff_col_area_6_5_lm'] = eff_col_area_6_5_lm_col
        formats['eff_col_area_6_5_lm'] = "%.2f"

        # Time bin (hours)
        time_bin_col = astropy.units.Quantity(self.time_bin_data, unit=astropy.units.h)
        time_bin_col.info.description = "Bin duration"
        self.table['time_bin'] = time_bin_col
        formats['time_bin'] = "%.6f"

        # Stellar LM
        stellar_lm_col = astropy.units.Quantity(self.stellar_lm_data, unit=astropy.units.mag)
        stellar_lm_col.info.description = "Stellar limiting magnitude"
        self.table['stellar_lm'] = stellar_lm_col
        formats['stellar_lm'] = "%.3f"

        # Meteor LM (mag)
        meteor_lm_col = astropy.units.Quantity(self.meteor_lm_data, unit=astropy.units.mag)
        meteor_lm_col.info.description = "Meteor limiting magnitude at the FOV center"
        self.table['meteor_lm'] = meteor_lm_col
        formats['meteor_lm'] = "%.3f"

        # The reference magnitude includes the index dependence of the entire collecting area.
        #   Retain the field centre limit separately for diagnostics and the area conversion.
        if self.table.meta.get('geometry') == BLOCK_GEOMETRY:
            self.table.meta['format_version'] = "1.002 ({:s})".format(BLOCK_GEOMETRY)
            self.table['reference_mag'] = astropy.units.Quantity(self.reference_mag_data,
                unit=astropy.units.mag)
            self.table['reference_mag'].info.description = "Magnitude of least local index dependence"
            for name in ('meteor_lm', 'reference_mag', 'time_bin', 'eff_col_area', 'eff_col_area_6_5_lm'):
                formats[name] = "%.16g"

        # Flux at meteor magnitude
        flux_meteor_lm_col = astropy.units.Quantity(self.flux_meteor_lm_data, \
            unit=1.0/((1000*astropy.units.km**2)*astropy.units.h))
        flux_meteor_lm_col.info.description = "Flux at the meteor LM"
        self.table['flux_meteor_lm'] = flux_meteor_lm_col
        formats['flux_meteor_lm'] = "%.3f"

        # Flux at +6.5M
        flux_6_5_lm_col = astropy.units.Quantity(self.flux_6_5_lm_data, \
            unit=1.0/((1000*astropy.units.km**2)*astropy.units.h))
        flux_6_5_lm_col.info.description = "Flux at +6.5M"
        self.table['flux_6_5_lm'] = flux_6_5_lm_col
        formats['flux_6_5_lm'] = "%.3f"

        # Flux at +6.5M, lower confidence interval limit
        flux_6_5_lm_ci_lower_col = astropy.units.Quantity(self.flux_6_5_lm_ci_lower_data, \
            unit=1.0/((1000*astropy.units.km**2)*astropy.units.h))
        flux_6_5_lm_ci_lower_col.info.description = "Flux at +6.5M, lower confidence interval limit"
        self.table['flux_6_5_lm_ci_lower'] = flux_6_5_lm_ci_lower_col
        formats['flux_6_5_lm_ci_lower'] = "%.3f"

        # Flux at +6.5M, upper confidence interval limit
        flux_6_5_lm_ci_upper_col = astropy.units.Quantity(self.flux_6_5_lm_ci_upper_data, \
            unit=1.0/((1000*astropy.units.km**2)*astropy.units.h))
        flux_6_5_lm_ci_upper_col.info.description = "Flux at +6.5M, upper confidence interval limit"
        self.table['flux_6_5_lm_ci_upper'] = flux_6_5_lm_ci_upper_col
        formats['flux_6_5_lm_ci_upper'] = "%.3f"

        ### ###


        # Save the ECSV file to disk
        self.table.write(ecsv_file_path, format='ascii.ecsv', delimiter=',', overwrite=True, formats=formats,
            serialize_method={astropy.time.Time: 'jd1_jd2'})


    def loadECSV(self, ecsv_file_path):

        # Load the ECSV data
        self.table =  astropy.table.Table.read(ecsv_file_path, delimiter=',', format='ascii.ecsv', \
            guess=False)

        # Remove unnecessary rows
        self.stripNans()


    def stripNans(self):
        """ Trim missing limiting magnitudes at the ends, keeping gaps inside the observation. """

        # Slice once. Building an Astropy table one row at a time copies the accumulated columns.
        valid = np.flatnonzero(~np.isnan(self.table['meteor_lm']))
        if not len(valid):
            self.table = self.table[:0]
            return

        first, stop = valid[0], valid[-1] + 1
        if first == 0 and stop == len(self.table):
            return

        # The first removed trailing row supplies the right edge of the last retained bin.
        trimmed = self.table[first:stop]
        if stop < len(self.table):
            last_dt = self.table['time'][stop]
            if not isinstance(last_dt, datetime.datetime) and last_dt is not None:
                last_dt = last_dt.datetime
            trimmed.meta['time_range'] = [self.table.meta['time_range'][0], last_dt]
            trimmed.meta['sol_range'] = [self.table.meta['sol_range'][0], self.table['sol'][stop]]

        self.table = trimmed



def saveEmptyECSVTable(ecsv_file_path, shower_code, mass_index, flux_config, confidence_interval, \
    fixed_bins=False):
    """ Save an empty ECSV table, so nothing needs to be computed. """

    # Save empty flux files
    flux_table = FluxMeasurements()
    if flux_config.block_geometry:
        flux_table.table.meta['geometry'] = BLOCK_GEOMETRY
        flux_table.table.meta['meteor_limit'] = flux_config.meteorLimitSettings()
    flux_table.initMetadata(shower_code, mass_index, calculatePopulationIndex(mass_index), \
        flux_config.zenithExponent(calculatePopulationIndex(mass_index)), 0, 0, 0, 0, 0, 0, confidence_interval)

    flux_table.table.meta['fixed_bins'] = fixed_bins
    flux_table.table.meta['sol_range'] = [0, 0]
    flux_table.table.meta['time_range'] = [None, None]
    flux_table.saveECSV(ecsv_file_path)



def calculatePopulationIndex(mass_index):
    """ Compute the population index given the mass index, for masses which are proportional to the peak brightness. The
        relation of a shower to the real masses is given by loadMassRelation in Utils/FluxMass.py.
    """

    return 10**((mass_index - 1)/2.5)


def calculateMassIndex(population_index):
    """ Compute the mass index given the population index, for masses which are proportional to the peak brightness. """

    return 2.5*np.log10(population_index) + 1



def calculateZHR(flux_lm_6_5, population_index):
    """ Compute the ZHR given the flux at +6.5 mag and the population index. 

    Arguments:
        flux_lm_6_5: [float or ndarray] Flux at +6.5M in meteors / 1000 km^2 h.
        population_index: [float or ndarray] Population index, either one for all fluxes or one per flux.

    Return:
        zhr: [float or ndarray]
    """

    flux_lm_6_5 = np.asarray(flux_lm_6_5, dtype=float)
    population_index = np.asarray(population_index, dtype=float)

    # The visual conversion is undefined at and below the fractional power's singularity.
    #   Keep the optical measurements available even when no ZHR can be reported.
    population_index = np.where(population_index > 1.3, population_index, np.nan)

    # Compute ZHR (Koschack & Rendtel, 1990 paper 2 method)
    zhr = flux_lm_6_5*37.2/((13.1*population_index - 16.5)*(population_index - 1.3)**0.748)

    return zhr


def cumulativeFluxRatio(mag, population_index, curvature=INDEX_CURVATURE):
    """ Compute the flux of all meteors brighter than a magnitude relative to the flux at +6.5.

    The population index is the ratio of the fluxes at two limiting magnitudes one magnitude apart. It's constant for
    meteors fainter than INDEX_REFERENCE_MAG and increases toward brighter ones, i.e. there are fewer bright meteors
    than a power law predicts.

    Arguments:
        mag: [float or ndarray] Limiting magnitude in the magnitudes of the cameras.
        population_index: [float or ndarray] Population index at INDEX_REFERENCE_MAG and at all fainter magnitudes.

    Keyword arguments:
        curvature: [float] Increase of the logarithm of the index per magnitude toward bright meteors. Zero gives a
            power law.

    Return:
        [float or ndarray]
    """

    mag = np.asarray(mag, dtype=float)
    brighter = np.maximum(INDEX_REFERENCE_MAG - mag, 0)

    return np.exp(np.log(population_index)*(mag - 6.5) - curvature*brighter**2/2)


def visualObserverArea(mag):
    """ Compute the area in which a visual observer notices meteors of the given brightness. The limiting magnitude of
        the sky is +6.5 and the radiant is in the zenith.

    The observer notices most bright but only few faint meteors, and the meteors low above the horizon are farther away
    and dimmed by the atmosphere.

    Arguments:
        mag: [ndarray] Visual magnitudes of the meteors at a distance of 100 km.

    Return:
        [ndarray] Area in 1000 km^2.
    """

    # Divide the field of view into small cells
    distance_step = np.radians(0.25)
    azimuth_step = np.radians(1.0)
    distance = np.arange(distance_step/2, np.radians(VISUAL_FOV_RADIUS), distance_step)
    distance, azimuth = np.meshgrid(distance, np.arange(0, 2*np.pi, azimuth_step))

    # Only use the part of the field above the horizon
    center = np.radians(VISUAL_FOV_ELEVATION)
    sin_elevation = np.sin(center)*np.cos(distance) + np.cos(center)*np.sin(distance)*np.cos(azimuth)
    visible = sin_elevation > 0.02
    distance, sin_elevation = distance[visible], sin_elevation[visible]

    # Compute the distance to the meteor layer and the area of each cell on it
    earth_radius = 6371.0
    layer_radius = earth_radius + VISUAL_METEOR_HEIGHT
    meteor_range = np.sqrt((earth_radius*sin_elevation)**2 + layer_radius**2 - earth_radius**2) \
        - earth_radius*sin_elevation
    cos_incidence = (earth_radius*sin_elevation + meteor_range)/layer_radius
    area = np.sin(distance)*distance_step*azimuth_step*meteor_range**2/cos_incidence/1000

    # Collect the area in bins of the brightness which the meteors lose due to their distance and the extinction
    loss = 5*np.log10(meteor_range/100) + VISUAL_EXTINCTION*(1/sin_elevation - 1)
    loss_step = 0.02
    loss_area = np.bincount((loss/loss_step).astype(int), area)
    loss = loss_step*(np.arange(len(loss_area)) + 0.5)

    # Add up the area where the meteors are noticed
    margin = np.maximum(6.5 - np.subtract.outer(np.asarray(mag, dtype=float), -loss) + 0.5, 0)
    perception = 1 - np.exp(-sum(c*margin**(i + 1) for i, c in enumerate(VISUAL_PERCEPTION)))

    return perception.dot(loss_area)


def visualMagOffset(v_init):
    """ Compute how much fainter visual observers see the meteors of a shower than the cameras.

    The visual ZHRs show that the difference is larger for fast showers. It's described well if the brightness seen by
    the eye, relative to the cameras, is inversely proportional to the speed. Observers are known to estimate moving
    lights too faint (Davis 1963, MNRAS 126, 445). The near infrared light of fast meteors only explains a small part.

    Arguments:
        v_init: [float] Apparent speed of the shower in metres per second.

    Return:
        [float] Difference between the visual and the camera magnitudes.
    """

    return VISUAL_MAG_OFFSET + 2.5*np.log10(v_init/1000/VISUAL_REFERENCE_SPEED)


def describeVisualZHR(visual_offset):
    """ Describe on graphs how the ZHR was computed, because its scale is not measured by the cameras.

    Arguments:
        visual_offset: [float] How much fainter the visual observers see the meteors than the cameras (mag).

    Return:
        [str]
    """

    return "meteors {:.1f} mag fainter for the eye\nthan for the cameras, calibrated with visual ZHRs".format(
        visual_offset)


def calculateVisualZHR(flux_lm_6_5, population_index, visual_offset, curvature=INDEX_CURVATURE):
    """ Compute the ZHR from a flux measured in the magnitudes of the cameras.

    The ZHR is defined by what a visual observer sees, so the difference between visual and camera magnitudes is taken
    into account. The meteors are counted magnitude by magnitude instead of using the fit in calculateZHR, which is
    only valid for a power law with a population index above about 1.8.

    Arguments:
        flux_lm_6_5: [float or ndarray] Flux at +6.5M in meteors / 1000 km^2 h.
        population_index: [float or ndarray] Population index, either one for all fluxes or one per flux.
        visual_offset: [float] How much fainter the visual observers see the meteors than the cameras (mag), given by
            visualMagOffset.

    Keyword arguments:
        curvature: [float] Increase of the logarithm of the index per magnitude toward bright meteors.

    Return:
        zhr: [float or ndarray] NaN if the index is outside of VISUAL_INDEX_RANGE.
    """

    # Tabulate the rate as a function of the index
    if (visual_offset, curvature) not in _visual_rate_tables:

        log_index = np.linspace(*np.log(VISUAL_INDEX_RANGE), 100)
        edges = np.arange(-40, 8.01, 0.05)
        area = visualObserverArea((edges[:-1] + edges[1:])/2 + visual_offset)
        rate = [np.diff(cumulativeFluxRatio(edges, np.exp(x), curvature)).dot(area) for x in log_index]
        _visual_rate_tables[(visual_offset, curvature)] = (log_index, np.log(rate))

    log_index = np.log(np.asarray(population_index, dtype=float))
    rate = np.exp(np.interp(log_index, *_visual_rate_tables[(visual_offset, curvature)], left=np.nan, right=np.nan))

    return np.asarray(flux_lm_6_5, dtype=float)*rate


def massVerniani(mag, vel):
    """ Compute a limiting mass using the Verniani (1964) luminous efficiency and the Jacchia et al. (1967)
        fit to Super-Schmidt meteors. The relation is found in Peterson (1999):
        https://www.google.com/books/edition/Dynamics_of_Meteor_Outbursts_and_Satelli/RFNnwAxNcWQC?hl=en&gbpv=1&pg=PP1&printsec=frontcover

    Arguments:
        mag: [float] Limiting magnitude.
        vel: [float] Shower velocity in km/s.

    Return:
        mass: [float] Mass in kilograms.
    """


    return 1e-3*10**((-8.75*np.log10(vel) - mag + 11.59)/2.25)



def generateColAreaJSONFileName(station_code, side_points, ht_min, ht_max, dht, elev_limit):
    """Generate a file name for the collection area JSON file."""

    file_name = "flux_col_areas_{:s}_sp-{:d}_htmin-{:.1f}_htmax-{:.1f}_dht-{:.1f}_elemin-{:.1f}.json".format(
        station_code, side_points, ht_min, ht_max, dht, elev_limit
    )

    return file_name


def saveRawCollectionAreas(dir_path, file_name, col_areas_ht):
    """Save the raw collection area calculations so they don't have to be regenerated every time."""

    file_path = os.path.join(dir_path, file_name)

    with open(file_path, 'w') as f:

        # Convert tuple keys (x_mid, y_mid) to str keys
        col_areas_ht_strkeys = {}
        for key in col_areas_ht:
            col_areas_ht_strkeys[key] = {}

            for tuple_key in col_areas_ht[key]:

                str_key = "{:.2f}, {:.2f}".format(*tuple_key)

                col_areas_ht_strkeys[key][str_key] = col_areas_ht[key][tuple_key]

        # Add an explanation what each entry means
        col_areas_ht_strkeys[-1] = {
            "height (m)": {
                "x (px), y (px) of pixel block": [
                    "area (m^2)",
                    "azimuth +E of due N (deg)",
                    "elevation (deg)",
                    "sensitivity",
                    "range (m)",
                ]
            }
        }

        # Convert collection areas to JSON
        out_str = json.dumps(col_areas_ht_strkeys, indent=4, sort_keys=True)

        # Save to disk
        f.write(out_str)


def loadRawCollectionAreas(dir_path, file_name):
    """Read raw collection areas from disk. """

    file_path = os.path.join(dir_path, file_name)

    # Load the JSON file
    with open(file_path) as f:
        data = " ".join(f.readlines())

        col_areas_ht_strkeys = json.loads(data)

        # Convert tuple keys (x_mid, y_mid) to str keys
        col_areas_ht = collections.OrderedDict()
        for key in col_areas_ht_strkeys:

            # Skip heights below 0 (the info key)
            if float(key) < 0:
                continue

            col_areas_ht[float(key)] = collections.OrderedDict()

            for str_key in col_areas_ht_strkeys[key]:

                # Convert the string "x_mid, y_mid" to tuple of floats (x_mid, y_mid)
                tuple_key = tuple(map(float, str_key.split(", ")))

                col_areas_ht[float(key)][tuple_key] = col_areas_ht_strkeys[key][str_key]

    return col_areas_ht




def saveTimeIntervals(config, dir_path, time_intervals):
    """ Save observing time intervals as determined by the cloud detector. 
    
    Arguments:
        config: [Config]
        dir_path: [str] Data directory
        time_intervals: [list] A list of observing time intervals in the (dt_beg, dt_end) format.

    Return:
        None

    """


    def _jsonFormatter(o):

        # Convert datetimes to string
        if isinstance(o, datetime.datetime):
            return o.strftime("%Y-%m-%dT%H:%M:%S.%f")


    time_interval_dict = {}
    time_interval_dict["time_intervals"] = time_intervals
    time_interval_dict["stationID"] = config.stationID

    # Convert time intervals to a JSON string
    time_interval_json = json.dumps(time_interval_dict, default=_jsonFormatter, indent=4, sort_keys=True)

    with open(os.path.join(dir_path, FLUX_TIME_INTERVALS_JSON), 'w') as f:
        f.write(time_interval_json)



def loadTimeIntervals(config, dir_path):
    """ Load observing time intervals as determined by the cloud detector. 
    
    Arguments:
        config: [Config]
        dir_path: [str] Data directory

    Return:
        time_intervals: [list] A list of observing time intervals in the (dt_beg, dt_end) format.

    """

    json_file_path = os.path.join(dir_path, FLUX_TIME_INTERVALS_JSON)

    if os.path.isfile(json_file_path):

        with open(json_file_path) as f:

            time_interval_json = " ".join(f.readlines())

            # Load time intervals back in
            try:
                dt_json = json.loads(time_interval_json)

            except json.decoder.JSONDecodeError:
                # If loading the JSON file fails, return None
                return None

            # Check that the station ID is correct
            if str(dt_json['stationID']) == str(config.stationID):

                dt_list = []
                for entry in dt_json["time_intervals"]:
                    dt_range = []
                    for dt in entry:
                        dt_range.append(datetime.datetime.strptime(dt, "%Y-%m-%dT%H:%M:%S.%f"))
                    dt_list.append(dt_range)


                return dt_list


    # If the file is not found or the station ID does not match, return nothing
    return None



def loadShower(config, shower_code, mass_index, force_flux_list=False):
    """ Load parameters of a shower from a given shower code. """

    shower_list_all = loadRadiantShowers(config)
    shower_list_flux = FluxShowers(config).showers
    
    # If the mass index was given, load the default list of showers
    if mass_index and (not force_flux_list):
        shower_list_primary = shower_list_all
        shower_list_secondary = shower_list_flux
        
    # Otherwise, load the flux list and try reading the mass index
    else:
        shower_list_primary = shower_list_flux
        shower_list_secondary = shower_list_all
        

    # Find the shower in the primary list
    shower_filtered = [sh for sh in shower_list_primary if sh.name == shower_code]

    # If none are found, find it in the secondary list
    if len(shower_filtered) == 0:
        shower_filtered = [sh for sh in shower_list_secondary if sh.name == shower_code]


    shower = shower_filtered[0]


    return shower



def calculateFixedBins(all_time_intervals, dir_list, shower, atomic_bin_duration=5, metadata_dir=None,
    cache_path=None):
    """
    Function to calculate the bins that any amount of stations over any number of years for one shower
    can be put into.

    Arguments:
        all_time_intervals: [list] A list of observing time intervals in the (dt_beg, dt_end) format.
        dir_list: [list] List of directories to check for existing flux fixed bin files.
        shower: [Shower object]

    Keyword arguments:
        atomic_bin_duration: [float] Bin duration in minutes (this is only an approximation since the bins are
            fixed to solar longitude)
        cache_path: [str] Optional local SQLite file for decoded fixed-bin tables.
        metadata_dir: [str] A separate directory for flux metadata. If not given, the data directory will be
            used.

    Return:
        [tuple] sol_bins, bin_datetime_dict
            - sol_bins: [ndarray] array of solar longitudes corresponding to each of the bins
            - bin_datetime_dict: [list] Each element contains a list of two elements: datetime_range, bin_datetime
                - datetime_range: [tuple] beg_time, end_time
                    - beg_time: [datetime] starting time of the bins
                    - end_time: [datetime] ending time of the last bin
                - bin_datetime: [list] list of datetime for each bin start and end time. The first element
                    is beg_time and the last element is end_time
    """

    # calculate bins for summary calculations
    if not all_time_intervals:
        return np.array([]), []

    # Compute the bin duration in solar longitudes
    sol_delta = 2*np.pi/60/24/365.24219*atomic_bin_duration

    # Convert begin and end of all time intervals into solar longitudes
    sol_beg = np.array([jd2SolLonSteyaert(datetime2JD(beg)) for beg, _ in all_time_intervals])
    sol_end = np.array([jd2SolLonSteyaert(datetime2JD(end)) for _, end in all_time_intervals])

    # Express the shower on one continuous arc, even if it straddles zero longitude.
    #   The observing season is assumed to span less than half a year.
    if np.ptp(np.concatenate((sol_beg, sol_end))) > np.pi:
        sol_beg = np.where(sol_beg < np.pi, sol_beg + 2*np.pi, sol_beg)
        sol_end = np.where(sol_end < np.pi, sol_end + 2*np.pi, sol_end)

    start_idx = np.argmin(sol_beg)
    min_sol = sol_beg[start_idx]
    max_sol = np.max(sol_end)

    # Include the bin containing the first observation, even for intervals shorter than one bin.
    #   Keep the same fixed origin for every night without allocating a full year of edges.
    first_bin = int(np.floor(min_sol/sol_delta))
    last_bin = int(np.floor(max_sol/sol_delta))
    sol_bins = np.arange(first_bin, last_bin + 2)*sol_delta

    # Make sure that fixed bins fit with already existing bins saved
    existing_sol = []
    dirs_with_found_files = []
    for dir_name in dir_list:
        loaded_sol = []

        # Open the alternate path, if given
        if metadata_dir is not None:
            
            # Make open the metadata directory and create it if it doesn't exist
            dir_name = createMetadataDir(dir_name, metadata_dir)


        for file_name in sorted(os.listdir(dir_name)):

            # Take precomputed time bins for the right shower and mass index
            if checkFluxFixedBinsName(file_name, shower.name, shower.mass_index):

                # Load the solar longitude edges
                sol_bins_loaded = loadForcedBinFluxData(dir_name, file_name, cache_path)[0]

                if len(sol_bins_loaded):

                    loaded_sol.append(sol_bins_loaded)
                    dirs_with_found_files.append(dir_name)


        if loaded_sol:
            existing_sol.append(loaded_sol)

        # does not check to make sure that none of the intervals during a single night overlap. User must
        # make sure of this

    ## calculating sol_bins
    if existing_sol:
        # select a starting_sol to transform sol_bins to so that it matched what already exists
        
        if len(existing_sol) == 1:
            starting_sol = existing_sol[0][0]

        else:
            # if there's more than one array of sol values, make sure they all agree with each other and
            # take the first
            failed = False
            comparison_sol = existing_sol[0][0]
            for loaded_sol_list, dir_name in zip(existing_sol[1:], dirs_with_found_files[1:]):

                # Take the first of the list and assume the others agree with it
                sol = loaded_sol_list[0]
                min_len = min(len(comparison_sol), len(sol), 5)
                
                a, b = (
                    (comparison_sol[:min_len], sol[:min_len])
                    if comparison_sol[0] > sol[0]
                    else (sol[:min_len], comparison_sol[:min_len])
                )

                epsilon = 1e-7
                goal = sol_delta/2
                
                val = (np.median(a - b if a[0] - b[0] < np.pi else b + 2*np.pi - a) + goal)%sol_delta

                if np.abs(goal - val) > epsilon:
                    log.warning(
                        "!!! {:s} CSV in {:s} and {:s} don't match solar longitude values".format( \
                            FIXED_BINS_NAME, dirs_with_found_files[0], dir_name)
                    )
                    log.warning('\tSolar longitude difference: %s', np.abs(goal - val))
                    failed = True

            if failed:
                raise Exception(
                    "Flux bin solar longitudes didn't match for the {:s} shower. To fix this, at least one of"
                    " the {:s} CSV files must be deleted.".format(shower.name, FIXED_BINS_NAME)
                )
            # filter only sol values that are inside the solar longitude
            starting_sol = comparison_sol

        # Match a legacy grid phase, ignoring ECSV rounding at eight decimal places in degrees.
        #   A tiny negative roundoff must not add an extra bin on every reload.
        offset = (starting_sol[0] - sol_bins[0] + sol_delta/2)%sol_delta - sol_delta/2
        if abs(offset) > 1e-10:
            sol_bins += offset
            if sol_bins[0] > min_sol:
                sol_bins = np.insert(sol_bins, 0, sol_bins[0] - sol_delta)
            if sol_bins[-1] < max_sol:
                sol_bins = np.append(sol_bins, sol_bins[-1] + sol_delta)

    ## calculating datetime corresponding to sol_bins for each year
    bin_datetime_yearly = []
    bin_datetime = []
    for sol in sol_bins:
        curr_time = all_time_intervals[start_idx][0] + datetime.timedelta(
            minutes=(sol - sol_bins[0])/(2*np.pi)*365.24219*24*60
        )
        bin_datetime.append(jd2Date(solLon2jdSteyaert(curr_time.year, curr_time.month, sol), dt_obj=True))
    bin_datetime_yearly.append([(bin_datetime[0], bin_datetime[-1]), bin_datetime])

    for start_time, _ in all_time_intervals:
        if all(
            [
                year_start > start_time or start_time > year_end
                for (year_start, year_end), _ in bin_datetime_yearly
            ]
        ):
            # Match the nearest season. A 365-day separation can be slightly under a tropical year.
            elapsed = start_time - all_time_intervals[start_idx][0]
            delta_years = int(round(elapsed.total_seconds()/(365.24219*24*60*60)))
            bin_datetime = [
                jd2Date(solLon2jdSteyaert(dt.year + delta_years, dt.month, sol), dt_obj=True)
                for sol, dt in zip(sol_bins, bin_datetime_yearly[0][1])
            ]
            bin_datetime_yearly.append([(bin_datetime[0], bin_datetime[-1]), bin_datetime])

    return sol_bins, bin_datetime_yearly



def generateFluxPlotName(station_code, shower_code, mass_index, sol_beg, sol_end, label=""):
    """ Generate a file name for the flux plot."""

    label_str = ""
    if len(label):
        label_str = label + "_"

    return "flux_{:s}{:s}_{:s}_s={:.2f}_sol={:.6f}-{:.6f}.png".format(label_str, station_code, shower_code, \
        mass_index, np.degrees(sol_beg), np.degrees(sol_end))


def generateFluxECSVName(station_code, shower_code, mass_index, sol_beg, sol_end):
    """ Generate a file name for the flux ECSV file. """

    return "flux_{:s}_{:s}_s={:.2f}_sol={:.6f}-{:.6f}.ecsv".format(station_code, shower_code, \
        mass_index, np.degrees(sol_beg), np.degrees(sol_end))



def generateFluxFixedBinsName(station_code, shower_code, mass_index, sol_beg, sol_end):
    """ Generate a file name for the fixed bins flux file. """

    return FIXED_BINS_NAME + "_{:s}_{:s}_s={:.2f}_sol={:.6f}-{:.6f}.ecsv".format(station_code, shower_code, \
        mass_index, np.degrees(sol_beg), np.degrees(sol_end))


def checkFluxFixedBinsName(file_name, shower_code, mass_index):

    shower_string = "_{:s}_s={:.2f}".format(shower_code, mass_index)

    if file_name.startswith(FIXED_BINS_NAME) and (shower_string in file_name) and file_name.endswith(".ecsv"):
        return True
    else:
        return False


def loadFluxData(dir_path, file_name):
    """Load previously computed flux data.

    Return:
        [tuple] sol, meteor_list, area_list, time_list, meteor_lm_list
            - sol: [ndarray] Array of solar longitude bin edges (length is one more than other arrays)
            - meteor_list: [ndarray] Number of meteors in bin
            - area_list: [ndarray] Effective collecting area corresponding to bin
            - time_list: [ndarray] Duration of bin (in hours)
            - meteor_lm_list: [ndarray] Meteor limiting magnitude corresponding to bin
    """

    # Load previously computed collection areas and flux metadata
    flux_table = FluxMeasurements()
    flux_table.loadECSV(os.path.join(dir_path, file_name))

    ### Extract the data ###

    sol_data = flux_table.table['sol'].data.tolist()
    flux_lm_6_5_data = flux_table.table['flux_6_5_lm'].data.tolist()
    flux_lm_6_5_ci_lower_data = flux_table.table['flux_6_5_lm_ci_lower'].data.tolist()
    flux_lm_6_5_ci_upper_data = flux_table.table['flux_6_5_lm_ci_upper'].data.tolist()
    meteor_num_data = flux_table.table['meteors'].data.tolist()
    
    population_index = flux_table.table.meta['population_index']

    ### ###

    return sol_data, flux_lm_6_5_data, flux_lm_6_5_ci_lower_data, flux_lm_6_5_ci_upper_data, \
        meteor_num_data, population_index


def loadForcedBinFluxData(dir_path, file_name, cache_path=None):
    """ Load fixed bins from ECSV, optionally caching decoded values in a local SQLite database.

    Arguments:
        dir_path: [str] Station metadata directory.
        file_name: [str] Fixed-bin ECSV filename.

    Keyword arguments:
        cache_path: [str] Optional SQLite cache filename.

    Return:
        [tuple] The fixed-bin columns from _readForcedBinFluxData.
    """

    if cache_path is None:
        return _readForcedBinFluxData(dir_path, file_name)

    from Utils.FluxCache import loadCachedBins
    return loadCachedBins(cache_path, dir_path, file_name, _readForcedBinFluxData)


def _readForcedBinFluxData(dir_path, file_name):
    """ Load the fixed-bin columns and restore the closing edges from ECSV metadata.

    Arguments:
        dir_path: [str] Station metadata directory.
        file_name: [str] Fixed-bin ECSV filename.

    Return:
        [tuple] Solar and UTC edges, counts, area in square metres, duration in hours, meteor limit,
            radiant elevation and distance, angular and initial speeds and optional reference magnitude.
    """

    # Load previously computed collection areas and flux metadata
    flux_table = FluxMeasurements()
    flux_table.loadECSV(os.path.join(dir_path, file_name))

    ### Extract the data ###

    # Add the ending bin to the solar longitudes, so they represent bin edges
    sol_bins = flux_table.table['sol'].data
    if len(sol_bins):
        sol_bins = np.radians(np.append(sol_bins, [flux_table.table.meta['sol_range'][1]]))

    # Load the time bins
    dt_bins = flux_table.table['time'].value
    if len(dt_bins):
        dt_bins = np.append(dt_bins, [flux_table.table.meta['time_range'][1]])

    meteor_list = flux_table.table['meteors'].data.astype(int).tolist()
    area_list = (1e6*flux_table.table['eff_col_area'].data).tolist()
    time_list = flux_table.table['time_bin'].data
    meteor_lm_list = flux_table.table['meteor_lm'].data.tolist()
    rad_elev_list = flux_table.table['rad_elev'].data.tolist()
    rad_dist_list = flux_table.table['rad_dist'].data.tolist()
    ang_vel_list = flux_table.table['ang_vel'].data.tolist()

    # Check if the v_init column exists, if not, create a list of a fixed initial velocity
    if 'v_init' in flux_table.table.colnames:
        v_init_list = (1000*flux_table.table['v_init'].data).tolist()
    else:
        v_init_list = [1000*flux_table.table.meta['shower_velocity'].value]*len(meteor_list)


    ### ###


    # file_path = os.path.join(dir_path, filename)

    # data = np.genfromtxt(file_path, delimiter=',', encoding=None, skip_header=1)

    # sol = np.radians(data[:, 0])
    # meteor_list = data[:-1, 1]
    # area_list = 1e6*data[:-1, 2]
    # time_list = data[:-1, 3]
    # meteor_lm_list = data[:-1, 4]

    data = (sol_bins, dt_bins, meteor_list, area_list, time_list, meteor_lm_list, rad_elev_list,
        rad_dist_list, ang_vel_list, v_init_list)
    if flux_table.table.meta.get('geometry') == BLOCK_GEOMETRY:
        return data + (flux_table.table['reference_mag'].data.tolist(),)
    return data



def computeClearSkyTimeIntervals(cloud_ratio_dict, ratio_threshold=0.5, time_gap_threshold=15, clearing_threshold=60):
    """ Calculate sets of time intervals using the detected to predicted star ratios.

    Arguments:
        cloud_ratio_dict: [dict] ff_file: ratio
        ratio_threshold: [float] Minimum ratio required for the FF file to be considered having clear skies.
        time_gap_threshold: [float] Maximum time gap (in minutes) between ff files from cloud_ratio_dict
            before it's used to stop an interval. This is because if there is a gap that's too large, it
            can be because there are clouds in between. And to not risk this affecting flux values
            this is cut out.
        clearing_threshold: [float] Minimum time (in minutes) required for the ratio to be above the
            threshold before it will be considered. It's the same for all intervals of the night, also for
            the last one, which is ended by dawn and not by clouds.

    Return:
        intervals: [list of tuple of datetime] Structured like [(start_datetime, end_datetime), ...]

    """

    intervals = []
    start_interval = None
    prev_date = None


    for filename, ratio in cloud_ratio_dict.items():

        date = FFfile.filenameToDatetime(filename)

        if prev_date is None:
            prev_date = date

        if start_interval is None and ratio >= ratio_threshold:
            start_interval = date

        # Make an interval if there is a long gap between the FF files (suggests clouds in between) or if the
        #   ratio is too low. However the interval must be longer than the clearing threshold to be kept.
        if (date - prev_date).total_seconds()/60 > time_gap_threshold or ratio < ratio_threshold:
            if start_interval is not None and (prev_date - start_interval).total_seconds()/60 > clearing_threshold:
                intervals.append((start_interval, prev_date))

            # If ratio is less than threshold, you want to discard so it shouldn't be the start of an interval
            if ratio < ratio_threshold:
                start_interval = None
            else:
                start_interval = date

        prev_date = date

    # If you run out of images, that counts as a cutoff
    if start_interval is not None and (prev_date - start_interval).total_seconds()/60 > clearing_threshold:
        intervals.append((start_interval, prev_date))

    return intervals


def detectMoon(file_list, platepar, config):
    """ If moon is within 25 degrees of the FOV and the phase of the moon is above 25% then the moon
    is visible in view, and a picture with the moon in it will not be used

    Arguments:
        file_list: [list] List of FF files to detect the moon in
        platepar: [platepar object]
        config: [config object]

    Returns:
        new_file_list: [list] FF file list which don't have a moon in it
    """

    # Minimum distance between the Moon and the camera FOV
    min_moon_ang_dist = 15

    # Setting up observer
    o = ephem.Observer()
    o.lat = str(config.latitude)
    o.long = str(config.longitude)
    o.elevation = config.elevation
    o.horizon = '0:0'

    # Get the radius of the FOV
    radius = getFOVSelectionRadius(platepar)


    new_file_list = []

    # Going through all FF files to check if the Moon is in the FOV
    for filename in file_list:

        # Getting right ascension and declination of middle of the FOV
        _, ra_mid, dec_mid, _ = xyToRaDecPP(
            [FFfile.getMiddleTimeFF(filename, config.fps)],
            [platepar.X_res/2],
            [platepar.Y_res/2],
            [1],
            platepar,
        )
        ra_mid, dec_mid = np.radians(ra_mid[0]), np.radians(dec_mid[0])

        o.date = FFfile.filenameToDatetime(filename)
        m = ephem.Moon()
        m.compute(o)

        # Calculating fraction of moon which is visible
        nnm = ephem.next_new_moon(o.date)
        pnm = ephem.previous_new_moon(o.date)
        phase = (o.date - pnm)/(nnm - pnm)  # from 0 to 1 for 360 deg
        lunar_area = 1 - np.abs(2*phase - 1)  # using sawtooth function for fraction of moon visible

        # Calculating angular distance from middle of FOV to correct for checking after the xy mapping
        angular_distance = np.degrees(angularSeparation(ra_mid, dec_mid, float(m.ra), float(m.dec)))


        # Determine if the Moon is above or below the horizon from the current altitude of its upper limb
        #   (with refraction, the same definition ephem uses for the rising and setting times). Don't
        #   compare the next rising and setting times: in ephem < 4.2 the rising/setting search can loop
        #   forever for the Moon at high latitudes (e.g. Arrival Heights, Antarctica, on 2026-09-13),
        #   which hung the night processing
        moon_below_horizon = (float(m.alt) + float(m.radius)) < float(o.horizon)


        # Always take observations if the Moon is at less than 25% illumination, regardless of where it is
        if lunar_area < 0.25:

            new_file_list.append(filename)
            continue

        # Always take observations if the Moon is not above the horizon
        elif moon_below_horizon:

            new_file_list.append(filename)
            continue

        # If it's brighter and up, only take observations when the Moon is outside the FOV
        elif angular_distance > (radius + min_moon_ang_dist):

            new_file_list.append(filename)
            continue

        # If it's within the radius, check that it's not within the actual FOV
        else:

            # Compute X, Y coordinates of the Moon in the image
            x, y = raDecToXYPP(
                np.array([np.degrees(m.ra)]),
                np.array([np.degrees(m.dec)]),
                datetime2JD(o.date.datetime()),
                platepar,
            )

            x = x[0]
            y = y[0]

            # Compute the exclusion border in pixels
            border = min_moon_ang_dist*platepar.F_scale

            if not (
                ((x > -border) and (x < platepar.X_res + border))
                and ((y > -border) and (y < platepar.Y_res + border))
            ):

                new_file_list.append(filename)
                continue

        log.debug("Skipping {:s}, Moon in the FOV!".format(filename))

    return new_file_list


def detectClouds(config, dir_path, N=5, mask=None, show_plots=True, save_plots=False, ratio_threshold=None, 
    only_recalibrate_pp=False):
    """Detect clouds based on the number of stars detected in images compared to how many are
    predicted.

    Arguments:
        dir_path: [str] folder to search for FF files, CALSTARS files
        platepar: [Platepar object]

    keyword arguments:
        N: [float] Recalibrate on stars every N minutes to determine if it's cloudy or not.
        mask: [2d array]
        show_plots: [Bool] Whether to show plots (defaults to true)
        save_plots: [bool] Save the plots to disk. False by default
        ratio_threshold: [float] If the ratio of matched/predicted number of stars below this threshold,
            it is assumed that the sky is cloudy. 0.5 by default (when None is passed)
        only_recalibrate_pp: [bool] If True, only the platepar recalibration step will be completed, without
            continuing further. False by default.

    Return:
        time_intervals [list of tuple]: list of datetime pairs in tuples, representing the starting
            and ending times of a time interval
    """


    # Take the default value of the ratio threshold
    if ratio_threshold is None:
        ratio_threshold = 0.5


    if not show_plots:

        # Try loading already computed time intervals and skip computing them anew
        time_intervals = loadTimeIntervals(config, dir_path)

        if time_intervals is not None:
            log.debug("Loaded already computed time intervals!")
            return time_intervals


    # Collect detected stars
    file_list = sorted(os.listdir(dir_path))

    # Get detected stars
    calstars_file = None
    for calstars_file in file_list:
        if ('CALSTARS' in calstars_file) and calstars_file.endswith('.txt'):
            break
    calstars_data = readCALSTARS(dir_path, calstars_file)
    calstars_list, ff_frames = calstars_data
    log.info('CALSTARS file: {:s} loaded!'.format(calstars_file))


    # Get FF file every N minutes
    starting_time = None
    recorded_files = []
    bin_used = -1
    for ff_file_name, _ in calstars_list:
                
        try:
            date = FFfile.filenameToDatetime(ff_file_name)
        except IndexError:
            continue
        
        if starting_time is None:
            starting_time = date

        # store the first file of each bin
        new_bin = int(((date - starting_time).total_seconds()/60)//N)
        if new_bin > bin_used:
            recorded_files.append(ff_file_name)
            bin_used = new_bin


    # Get the platepar (first from the night directory, then the default one)
    platepar = Platepar.findBestPlatepar(config, dir_path)

    if platepar is None:
        log.warning("Platepar not found!")
        return None

    # Locate and load the mask file
    mask = getMaskFile(dir_path, config, file_list=file_list, default_as_backup=True)

    if mask is not None:
        mask.checkMask(platepar.X_res, platepar.Y_res)


    # Detect which images don't have a moon visible, and filter the file list based on this
    recorded_files = detectMoon(recorded_files, platepar, config)

    # Try loading previously recalibrated platepars on N minute intervals
    recalibrated_platepars = loadRecalibratedPlatepar(dir_path, config, file_list, type='flux')

    # If the file is not available, apply the recalibration procedure
    if not recalibrated_platepars:

        log.info("Recalibrated platepar file not available!")
        log.info("Recalibrating...")

        # Recalibrate the platepar and store the recalibrated files to disk
        recalibrated_platepars = recalibrateSelectedFF(
            dir_path,
            recorded_files,
            calstars_data,
            config,
            stellarLMModel(platepar.mag_lev),
            config.platepars_flux_recalibrated_name,
            ignore_distance_threshold=True,
            ignore_max_stars=True,
            platepar=platepar
        )

    # Skip the rest if this flag is on. This is used on Python 2 systems, as the rest of the code doesn't play
    #   nice with anything except Python 3
    if only_recalibrate_pp:
        return None


    recorded_files = list(recalibrated_platepars.keys())


    # Extract the number of matches stars between the catalog and the image
    matched_count = {ff: len(recalibrated_platepars[ff].star_list) \
        if recalibrated_platepars[ff].star_list is not None else 0 for ff in recorded_files}

    # Compute the correction between the visible limiting magnitude and the LM produced by the star detector
    #   - normalize the LM to intensity_threshold of 18
    #   - correct for the sensitivity at intensity threshold of 18 (empirical), which translates to -1.2 mag
    star_det_mag_corr = -2.5*np.log10(config.intensity_threshold/18) - 1.2

    # Compute the limiting magnitude of the star detector
    ff_limiting_magnitude = {
        ff_file: (
            stellarLMModel(recalibrated_platepars[ff_file].mag_lev) + star_det_mag_corr
            if recalibrated_platepars[ff_file].auto_recalibrated
            else None
        )
        for ff_file in recorded_files
    }


    # if show_plots:

    #     # Compute the limiting magnitude of matched stars as the 90th percentile of the faintest matched stars
    #     matched_star_LM = {
    #         ff: np.percentile(np.array(recalibrated_platepars[ff].star_list)[:, 6], 90)
    #         for ff in recorded_files
    #         if len(recalibrated_platepars[ff].star_list)
    #     }

    #     # Compute the limiting magnitude from the photometric offset using the empirical function
    #     empirical_LM = {
    #         ff_file: (
    #             stellarLMModel(recalibrated_platepars[ff_file].mag_lev)
    #             if recalibrated_platepars[ff_file].auto_recalibrated
    #             else None
    #         )
    #         for ff_file in recorded_files
    #     }

    #     plot_format = mdates.DateFormatter('%H:%M')

    #     plt.gca().xaxis.set_major_formatter(plot_format)

    #     # Plot the stellar LM
    #     plt.gca().scatter(
    #         [FFfile.filenameToDatetime(ff) for ff in empirical_LM],
    #         empirical_LM.values(),
    #         label='Stellar LM',
    #         s=5,
    #         c='k',
    #     )

    #     # Plot the theoretical LM of the star detector
    #     plt.gca().scatter(
    #         [FFfile.filenameToDatetime(ff) for ff in ff_limiting_magnitude],
    #         ff_limiting_magnitude.values(),
    #         marker='+',
    #         label='Star detection LM',
    #         c='orange',
    #     )

    #     # Plot the 90th percentile magnitude of matched stars
    #     plt.gca().scatter(
    #         [FFfile.filenameToDatetime(ff) for ff in matched_star_LM],
    #         matched_star_LM.values(),
    #         marker='x',
    #         label="90th percentile detected stars",
    #         c='green',
    #     )

    #     plt.gca().set_ylabel('Magnitude')
    #     plt.gca().set_xlabel('Time (UTC)')

    #     plt.gca().legend()

    #     plt.show()


    # Compute the predicted number of stars on every recalibrated FF file
    predicted_stars = predictStarNumberInFOV(
        recalibrated_platepars, ff_limiting_magnitude, config, mask=mask, show_plot=show_plots
    )

    # Compute the ratio between matched and predicted stars
    ratio = {
        ff_file: (matched_count[ff_file]/predicted_stars[ff_file] if ff_file in predicted_stars else 0)
        for ff_file in recorded_files
    }

    # Find the time intervals of clear weather
    time_intervals = computeClearSkyTimeIntervals(ratio, ratio_threshold=ratio_threshold)

    # Save the computed time intervals so they don't have to be recomputed later on
    saveTimeIntervals(config, dir_path, time_intervals)


    if (show_plots or save_plots) and predicted_stars:

        # Compute the observing time in hours
        total_observing_time = 0
        for beg, end in time_intervals:
            total_observing_time += (end - beg).total_seconds()/3600

        fig, ax = plt.subplots(2, sharex=True)
        plot_format = mdates.DateFormatter('%H:%M')

        ax[0].set_title("Flux total observing time = {:.2f} h".format(total_observing_time))

        ax[0].xaxis.set_major_formatter(plot_format)

        # Plot the computed ratio
        ax[0].scatter([FFfile.filenameToDatetime(x) for x in ratio.keys()], list(ratio.values()), \
            marker='o', s=5, c='k', zorder=6, label='Measurements')
        ax[0].set_ylabel("Matched/Predicted stars")

        # Plot the radio threshold
        times = [FFfile.filenameToDatetime(x) for x in ratio.keys()]
        time_arr = [min(times), max(times)]
        ax[0].plot(time_arr, [ratio_threshold, ratio_threshold], linestyle='dashed', color='r', zorder=5, \
            alpha=0.5, label='Threshold')

        # Shade the regions with clear skies
        if len(time_intervals):

            for beg, end in time_intervals:
                ax[0].axvspan(beg, end, alpha=0.5, color='lightblue', zorder=4)

        ax[0].legend()
        ax[0].set_ylim(ymin=0)



        ax[1].xaxis.set_major_formatter(plot_format)

        # Plot the number of matched stars
        ax[1].scatter(
            [FFfile.filenameToDatetime(ff) for ff in matched_count],
            [matched_count[ff] for ff in matched_count],
            label='Matched stars', marker='+', color='r', zorder=5,
        )

        # Plot the number of predicted stars
        ax[1].scatter(
            [FFfile.filenameToDatetime(ff) for ff in predicted_stars],
            [predicted_stars[ff] for ff in predicted_stars],
            label='Predicted stars', marker='x', color='k', zorder=5,
        )
        

        # Shade the regions with clear skies
        if len(time_intervals):

            for beg, end in time_intervals:
                ax[1].axvspan(beg, end, alpha=0.5, color='lightblue', zorder=4)


        ax[1].set_xlabel("Time (UTC)")
        ax[1].set_ylabel("Count")
        ax[1].legend()

        plt.tight_layout()
        plt.subplots_adjust(hspace=0.05)


        if save_plots:

            night_timestamp = "_".join(calstars_file.replace(".txt", "").split("_")[2:5])
            plot_name = "{:s}_{:s}_observing_periods.png".format(str(config.stationID), night_timestamp)

            plt.savefig(os.path.join(dir_path, plot_name), dpi=150)

        if show_plots:
            plt.show()

        else:
            plt.clf()
            plt.close()


    # calculating the ratio of observed starts to the number of predicted stars
    return time_intervals



def visiblePixels(mask_img):
    """ Find the part of the image in which the detector looks for meteors.

    Arguments:
        mask_img: [2D ndarray] Image of the mask.

    Return:
        [2D ndarray] True for the pixels which aren't masked.
    """

    # Masked areas are black (0) and unmasked areas white (255), but some masks were painted with a dark or a light
    #   grey, e.g. 15 or 254
    visible = mask_img > 127

    # A few stations have a picture of the sky instead of a mask. The detector only leaves out the pixels which are
    #   exactly black, so it uses the whole picture.
    if np.mean((mask_img > 30) & (mask_img < 225)) > 0.5:
        visible = mask_img > 0

    return visible


def predictStarNumberInFOV(recalibrated_platepars, ff_limiting_magnitude, config, mask=None, show_plot=True):
    """ Predicts the number of stars that should be in the FOV, considering limiting magnitude,
        FOV and mask, and returns a dictionary mapping FF files to the number of predicted stars

    Arguments:
        recalibrated_platepars: [dict] FF_file: platepar
        ff_limiting_magnitude: [dict] FF_file: limiting_magnitude
        config: [Config object]

    Keyword Arguments:
        mask: [Mask object] Mask to filter stars to
        show_plot: [Bool] Whether to show plots (defaults to true)

    Return:
        pred_star_count: [dict] FF_file: number_of_stars_in_FOV
    """

    pred_star_count = {}

    ff_files = list(recalibrated_platepars.keys())

    if len(ff_files):

        # Using a blank mask if nothing is given
        if mask is None:
            mask = MaskStructure(None)
            mask.resetEmpty(recalibrated_platepars[ff_files[0]].X_res, \
                recalibrated_platepars[ff_files[0]].Y_res)

        visible = visiblePixels(mask.img)


        # Go through all FF files and compute the number of predicted stars
        star_mag = {}
        for i, ff_file in enumerate(ff_files):

            platepar = recalibrated_platepars[ff_file]
            lim_mag = ff_limiting_magnitude[ff_file]

            if lim_mag is None:
                continue

            date = FFfile.getMiddleTimeFF(ff_file, config.fps, ret_milliseconds=True)
            jd = date2JD(*date)

            # Make a polygon on a the sky using the outline of the image, 5 points on each side
            x = platepar.X_res
            y = platepar.Y_res
            x_vert = [0, x/4, x/2, 3/4*x, x,   x,   x,     x, x, 3/4*x, x/2, x/4, 0,     0,   0,   0, 0]
            y_vert = [0,   0,   0,     0, 0, y/4, y/2, 3/4*y, y,     y,   y,   y, y, 3/4*y, y/2, y/4, 0]

            _, ra_vertices, dec_vertices, _ = xyToRaDecPP(
                [date]*len(x_vert),
                list(reversed(x_vert)),
                list(reversed(y_vert)),
                [1]*len(x_vert),
                platepar,
                extinction_correction=False,
                precompute_pointing_corr=True
            )

            # Collect and filter catalog stars
            catalog_stars, _, _ = StarCatalog.readStarCatalog(
                config.star_catalog_path,
                config.star_catalog_file,
                lim_mag=lim_mag,
                mag_band_ratios=config.star_catalog_band_ratios,
            )

            # Filter out stars that are outside of the polygon on the sphere made by the FOV
            ra_catalog, dec_catalog, mag = catalog_stars.T
            inside = pointInsideConvexPolygonSphere(
                np.array([ra_catalog, dec_catalog]).T, np.array([ra_vertices, dec_vertices]).T
            )

            # Compute catalog stars in X, Y coordinates and filter out in X, Y
            x, y = raDecToXYPP(ra_catalog[inside], dec_catalog[inside], jd, platepar)
            mag = mag[inside]

            # Skip if there are no stars inside
            if len(x) == 0:
                log.info("No predicted stars in {:s}!".format(ff_file))
                continue

            # Compute star image levels from catalog magnitudes without any vignetting or extinction
            star_levels = 10**((mag - platepar.mag_lev)/(-2.5))

            # Compute star magnitudes using vignetting and extinction, which make the catalog stars
            # brighter than they are in the catalog
            _, _, _, mag_forward = xyToRaDecPP(len(x)*[date], x, y, star_levels, platepar, 
                                                 extinction_correction=True, precompute_pointing_corr=True)
            mag_forward = np.array(mag_forward)

            # Compute the difference between the corrected and the catalog magnitudes
            # This is the total darkening due to extinction and vignetting
            mag_diff = mag - mag_forward

            # Apply the magnitude difference to the catalog stars to model the darkening due to extinction
            # and vignetting
            mag_corrected = mag + mag_diff

            # Filter coordinates to be in FOV and make sure that the stars that are too dim are filtered
            bounds = (mag_corrected <= lim_mag) & (y >= 0) & (y < platepar.Y_res) & (x >= 0) & (x < platepar.X_res)
            x_filtered = x[bounds]
            y_filtered = y[bounds]
            mag_filtered = mag[bounds]


            # Filter stars with mask
            mask_filter = np.take(
                visible,
                np.ravel_multi_index(
                    np.floor(np.array([y_filtered, x_filtered])).astype(int), (platepar.Y_res, platepar.X_res)
                ),
            ).astype(bool)

            # Store the predicted number of stars in the FOV
            pred_star_count[ff_file] = np.sum(mask_filter)
            star_mag[ff_file] = mag_filtered


    return pred_star_count


def collectingArea(platepar, mask=None, side_points=20, ht_min=60, ht_max=130, dht=2, elev_limit=10):
    """Compute the collecting area for the range of given heights.

    Arguments:
        platepar: [Platepar object]

    Keyword arguments:
        mask: [Mask object] Mask object, None by default.
        side_points: [int] How many points to use to evaluate the FOV on each side of the image. Normalized
            to the longest side.
        ht_min: [float] Minimum height (km).
        ht_max: [float] Maximum height (km).
        dht: [float] Height delta (km).
        elev_limit: [float] Limit of elevation above horizon (deg). 10 degrees by default.

    Return:
        col_areas_ht: [dict] A dictionary where the keys are heights of area evaluation, and values are
            segment dictionaries. Segment dictionaries have keys which are tuples of (x, y) coordinates of
            segment midpoints, and values are segment collection areas corrected for sensor effects.

    """

    # If the mask is not given, make a dummy mask with all white pixels
    if mask is None:
        mask = MaskStructure(None)
        mask.resetEmpty(platepar.X_res, platepar.Y_res)

    visible = visiblePixels(mask.img)

    # Compute the number of samples for every image axis
    longer_side_points = side_points
    shorter_side_points = int(np.ceil(side_points*platepar.Y_res/platepar.X_res))

    # Compute pixel delta for every side
    longer_dpx = int(platepar.X_res//longer_side_points)
    shorter_dpx = int(platepar.Y_res//shorter_side_points)

    # Dictionary of collection areas per height
    col_areas_ht = collections.OrderedDict()

    # Estimate the collection area for a given range of heights
    for ht in np.arange(ht_min, ht_max + dht, dht):

        # Convert the height to meters
        ht = 1000*ht

        total_area = 0

        # Dictionary of computed sensor-corrected collection areas where X and Y are keys
        col_areas_xy = collections.OrderedDict()

        # Sample the image
        for i, x0 in enumerate(np.linspace(0, platepar.X_res, longer_side_points, dtype=int, endpoint=False)):
            for j, y0 in enumerate(np.linspace(0, platepar.Y_res, shorter_side_points, dtype=int, endpoint=False)):

                # Compute lower right corners of the segment
                xe = x0 + longer_dpx
                ye = y0 + shorter_dpx

                # Compute geo coordinates of the image corners (if the corner is below the elevation limit,
                #   the *_elev value will be -1)
                _, ul_lat, ul_lon, ul_ht = xyHt2Geo(
                    platepar, x0, y0, ht, indicate_limit=True, elev_limit=elev_limit
                )
                _, ll_lat, ll_lon, ll_ht = xyHt2Geo(
                    platepar, x0, ye, ht, indicate_limit=True, elev_limit=elev_limit
                )
                _, lr_lat, lr_lon, lr_ht = xyHt2Geo(
                    platepar, xe, ye, ht, indicate_limit=True, elev_limit=elev_limit
                )
                _, ur_lat, ur_lon, ur_ht = xyHt2Geo(
                    platepar, xe, y0, ht, indicate_limit=True, elev_limit=elev_limit
                )

                # Skip the block if all corners are hitting the lower apparent elevation limit
                if np.all([ul_ht < 0, ll_ht < 0, lr_ht < 0, ur_ht < 0]):
                    continue

                # Make a polygon (clockwise direction)
                lats = [ul_lat, ll_lat, lr_lat, ur_lat]
                lons = [ul_lon, ll_lon, lr_lon, ur_lon]

                # Compute the area of the polygon
                area = areaGeoPolygon(lats, lons, ht)

                ### Apply sensitivity corrections to the area ###

                # Get the relevant mask segment
                mask_segment = visible[y0:ye, x0:xe]

                # If the mask segment is empty, skip this segment
                if mask_segment.size == 0:
                    continue

                # Compute ratio of masked portion of the segment
                unmasked_ratio = np.count_nonzero(mask_segment)/mask_segment.size

                # Compute the pointing direction and the vignetting and extinction loss for the mean location

                x_mean = (x0 + xe)/2
                y_mean = (y0 + ye)/2

                # Use a test pixel sum
                test_px_sum = 400

                # Compute the pointing direction and magnitude corrected for vignetting and extinction
                _, ra, dec, mag = xyToRaDecPP(
                    [jd2Date(J2000_JD.days)], [x_mean], [y_mean], [test_px_sum], platepar
                )
                azim, elev = raDec2AltAz(ra[0], dec[0], J2000_JD.days, platepar.lat, platepar.lon)

                # Compute the pixel sum back assuming no corrections
                rev_level = 10**((mag[0] - platepar.mag_lev)/(-2.5))

                # Compute the sensitivity loss due to vignetting and extinction
                sensitivity_ratio = test_px_sum/rev_level

                # Compute the range correction (w.r.t 100 km) to the mean point
                r, _, _, _ = xyHt2Geo(
                    platepar, x_mean, y_mean, ht, indicate_limit=True, elev_limit=elev_limit
                )

                # Correct the area for the masked portion
                raw_area = area
                area *= unmasked_ratio

                ### ###

                # Store the raw masked segment collection area, sensitivity, and the range
                col_areas_xy[(x_mean, y_mean)] = [area, azim, elev, sensitivity_ratio, r]

                total_area += area

                ##

        # Store segments to the height dictionary (save a copy so it doesn't get overwritten)
        col_areas_ht[float(ht)] = dict(col_areas_xy)

        # Compare to total area computed from the whole area
        side_points_list = fovArea(
            platepar, mask=mask, area_ht=ht, side_points=side_points, elev_limit=elev_limit
        )
        lats = []
        lons = []
        for side in side_points_list:
            for entry in side:
                lats.append(entry[0])
                lons.append(entry[1])

    return col_areas_ht



def sensorCharacterization(config, flux_config, dir_path, meteor_data, default_fwhm=None):
    """Characterize the standard deviation of the background and the FWHM of stars on every image."""

    exists_FF_files = any(FFfile.validFFName(filename) for filename in os.listdir(dir_path))

    # Find the CALSTARS file in the given folder that has FWHM information
    found_good_calstars = False
    for cal_file in os.listdir(dir_path):

        if cal_file.startswith("CALSTARS") and cal_file.endswith(".txt") and (not found_good_calstars):

            # Load the calstars file
            calstars_data = CALSTARS.readCALSTARS(dir_path, cal_file)
            calstars_list, _ = calstars_data

            # Check that at least one image has good FWHM measurements
            for ff_name, star_data in calstars_list:

                if (len(star_data) > 0) and (star_data[0][4] > -1):  # if stars were detected

                    star_data = np.array(star_data)

                    # Check if the calstars file have FWHM information
                    fwhm = star_data[:, 4]

                    # Check that FWHM values have been computed well
                    if np.all(fwhm > 0):
                        found_good_calstars = True
                        log.info('CALSTARS file: ' + cal_file + ' loaded!')
                        break

                    else:
                        log.info("Bad FWHM values in {:s}!".format(cal_file))
                
                # If there are no FWHM entries, but the FF files exist, use the default FWHM
                elif not exists_FF_files and (len(star_data) > 0) and (star_data[0][4] == -1):

                    if default_fwhm is not None:
                        found_good_calstars = True
                        log.info('CALSTARS file: ' + cal_file + ' loaded!')
                        break

                    else:

                        # Use the default FWHM from the config file
                        fwhm = flux_config.default_fwhm

                        found_good_calstars = True

                        # raise Exception(
                        #     'CALSTARS file does not have fwhm and FF files do not exist in'
                        #     'directory. You must give a fwhm value with "--fwhm 3"'
                        # )

                else:
                    log.info("No stars with good FWHM values detected for file {:s}!".format(ff_name))

    # If the FWHM information is not present, run the star extraction
    if not found_good_calstars and exists_FF_files:
        log.info("No FWHM information found in existing CALSTARS files!")
        log.info("Rerunning star detection...")

        # Run star extraction again, and now FWHM will be computed
        try:
            calstars_list = extractStarsAndSave(config, dir_path)
        except Exception as e:
            log.error("Star extraction failed: {:s}".format(str(e)))
            calstars_list = []

        # Check for a minimum of detected stars
        for ff_name, star_data in calstars_list:
            if len(star_data) >= config.ff_min_stars:
                found_good_calstars = True
                break

    # If no good calstars exist, stop computing the flux
    if not found_good_calstars:

        log.info("No stars were detected in the data!")

        return False

    # Dictionary which holds information about FWHM and standard deviation of the image background
    sensor_data = {}
    meteor_ff = [data[0] for data in meteor_data]

    # Compute median FWHM per FF file
    for ff_name, star_data in calstars_list:

        # Check that the FF file exists in the data directory
        if ff_name not in meteor_ff:
            continue

        # If data is old and fwhm was not computed, use the default value
        if (star_data[0][4] == -1) and (default_fwhm is not None) and (not exists_FF_files):  
            fwhm_median = default_fwhm
        else:
            star_data = np.array(star_data)

            # Compute the median star FWHM
            fwhm_median = np.median(star_data[:, 4])

        # Store the values to the dictionary
        sensor_data[ff_name] = [fwhm_median]
        log.info("{:s}, {:5.2f}".format(ff_name, fwhm_median))

    return sensor_data



def collectingAreasAgree(stored, computed, tolerance=0.02):
    """ Check if stored collecting areas of the image blocks agree with newly computed ones.

    Arguments:
        stored: [dict] Stored blocks at one height, see collectingArea.
        computed: [dict] Blocks at the same height, computed with the mask and the platepar of the night.

    Keyword arguments:
        tolerance: [float] Largest relative difference of the areas and of the sensitivities. 2% by default.

    Return:
        [bool] True if the stored areas can be used.
    """

    # Put the blocks into the same order. Those which are missing in one of the two have no area there
    blocks = sorted(set(stored) | set(computed))
    old, new = [np.array([areas.get(block, np.zeros(5)) for block in blocks], dtype=float).reshape(-1, 5) \
        for areas in (stored, computed)]

    # Compare the areas block by block, as a part of the image can be missing. Areas which aren't a number don't agree
    difference = np.sum(np.abs(old[:, 0] - new[:, 0]))
    if not difference <= tolerance*np.sum(new[:, 0]):
        return False

    # If there is no area at all (everything is masked), there is nothing else to compare
    used = (old[:, 0] > 0) & (new[:, 0] > 0)
    if not np.any(used):
        return True

    # Compare the sensitivity and the direction of the blocks, on average over the area
    old, new = old[used], new[used]
    sensitivity = np.average(np.abs(old[:, 3]/new[:, 3] - 1), weights=new[:, 0])
    direction = np.average(angularSeparationDeg(old[:, 1], old[:, 2], new[:, 1], new[:, 2]), weights=new[:, 0])

    return bool((sensitivity < tolerance) and (direction < 0.5))


def getCollectingArea(dir_path, config, flux_config, platepar, mask, overwrite=False):
    """ Generate collection areas and save to file, or load from file if available. 
    
    Arguments:
        dir_path: [str] Path to the directory where the collection areas are stored.
        config: [Config object]
        flux_config: [FluxConfig object]
        platepar: [Platepar object]
        mask: [Mask object]

    Keyword arguments:
        overwrite: [bool] Whether to overwrite the existing collection areas file. False by default.

    Return:
        col_areas_ht: [dict] Collection areas per height.
        col_area_100km_raw: [float] Raw collection area at 100 km.
    """

    col_areas_file_name = generateColAreaJSONFileName(config.stationID, flux_config.side_points, \
        flux_config.ht_min, flux_config.ht_max, flux_config.dht, flux_config.elev_limit,
    )

    cached = not overwrite and os.path.isfile(os.path.join(dir_path, col_areas_file_name))
    rebuild = not cached
    if cached:
        col_areas_ht = loadRawCollectionAreas(dir_path, col_areas_file_name)
        log.info("Loaded collection areas from: {}".format(col_areas_file_name))

        # The stored areas can be wrong. Before June 2022 they covered only a part of the image if there was no
        #   mask, and the mask or the platepar may have changed since. Compare them at one height with the
        #   current files, and if they don't agree, compute them again but leave the stored file as it is
        check = collectingArea(platepar, mask=mask, side_points=flux_config.side_points, ht_min=100, \
            ht_max=100, dht=flux_config.dht, elev_limit=flux_config.elev_limit)
        if not collectingAreasAgree(col_areas_ht[100000.0], check[100000.0]):
            log.warning("The stored collecting areas don't agree with the mask and the platepar, computing " \
                "them again: {}".format(dir_path))
            rebuild = True

    if rebuild:
        # Compute the collecting areas segments per height
        col_areas_ht = collectingArea(platepar, mask=mask, side_points=flux_config.side_points, \
            ht_min=flux_config.ht_min, ht_max=flux_config.ht_max, dht=flux_config.dht, \
            elev_limit=flux_config.elev_limit)

        if not cached:
            saveRawCollectionAreas(dir_path, col_areas_file_name, col_areas_ht)
            log.info("Saved raw collection areas to: {}".format(col_areas_file_name))

    ### ###

    # Compute the raw collection area at the height of 100 km
    col_area_100km_raw = 0
    col_areas_100km_blocks = col_areas_ht[100000.0]
    for block in col_areas_100km_blocks:
        col_area_100km_raw += col_areas_100km_blocks[block][0]

    log.info("Raw collection area at height of 100 km: {:.2f} km^2".format(col_area_100km_raw/1e6))

    return col_areas_ht, col_area_100km_raw


def getSensorCharacterization(dir_path, config, flux_config, meteor_data, default_fwhm=None):
    """ File which stores the sensor characterization profile. """

    sensor_characterization_file = "flux_sensor_characterization.json"
    sensor_characterization_path = os.path.join(dir_path, sensor_characterization_file)

    # Load sensor characterization file if present, so the procedure can be skipped
    if os.path.isfile(sensor_characterization_path):

        # Load the JSON file
        with open(sensor_characterization_path) as f:

            data = " ".join(f.readlines())
            sensor_data = json.loads(data)

            # Remove the metadata before looking up FF times or measuring widths. Some stations
            #   record the round-star FWHM with a version number instead of its definition.
            sensor_data.pop('-1', None)
            version_info = sensor_data.pop('-2', {})
            fwhm_definition = sensor_data.pop('fwhm_definition', None)
            try:
                version = int(version_info['version'][0])
            except (KeyError, IndexError, TypeError, ValueError):
                version = 1

            # Match readCALSTARS for the older widths, which are larger by sqrt(2).
            legacy_fwhm = fwhm_definition is None and version < 2

            # Some archives store strings or missing widths. Convert only measured widths, since
            #   the fallback is already expressed in the current definition.
            # Discard unknown metadata and empty rows before looking up the nearest FF.
            for key in list(sensor_data):
                if not isinstance(sensor_data[key], list) or not sensor_data[key]:
                    del sensor_data[key]
                    continue
                try:
                    fwhm = float(sensor_data[key][0])
                except (ValueError, TypeError):
                    fwhm = -1

                if not np.isfinite(fwhm) or fwhm <= 0:
                    fwhm = default_fwhm if default_fwhm is not None and default_fwhm > 0 else -1
                elif legacy_fwhm:
                    fwhm /= np.sqrt(2)

                sensor_data[key][0] = fwhm


    else:

        # Run sensor characterization
        sensor_data = sensorCharacterization(config, flux_config, dir_path, meteor_data, \
            default_fwhm=default_fwhm)

        if sensor_data is False:
            return None

        # Save to file for posterior use
        with open(sensor_characterization_path, 'w') as f:

            # Add an explanation what each entry means
            sensor_data_save = dict(sensor_data)
            sensor_data_save['-1'] = {"FF file name": ['median star FWHM']}

            # The definition of the FWHM, so files of an older definition can be told apart
            sensor_data_save['fwhm_definition'] = "2.355*sqrt((sigma_x^2 + sigma_y^2)/2)"

            # Convert collection areas to JSON
            out_str = json.dumps(sensor_data_save, indent=4, sort_keys=True)

            # Save to disk
            f.write(out_str)

    return sensor_data


def stellarLMModel(p0):
    """Empirical model of the stellar limiting magnitude given the photometric zero point.
        Derived using various RMS cameras.

    Arguments:
        p0: [float] Photometric zeropoint.

    Return:
        lm_s: [float] Stellar limiting magnitude.
    """

    lm_s = 0.832*p0 - 2.585  # on Nov 4 2021, with 17 measured points

    return lm_s


def findIntensityFilterMultiplier(config, ftpdetectinfo_path):
    """ Find the multiplier of the intensity filter which was used when the meteors of a night were detected.

    RMS has changed twice how it reads this option, so the configuration of an older night can't be read in the present
    way. The version of RMS which detected the meteors is taken from the FTPdetectinfo file.

    Arguments:
        config: [Config] Configuration of the night.
        ftpdetectinfo_path: [str] Path to the FTPdetectinfo file.

    Return:
        [float] Multiplier. Zero if the filter was off.
    """

    # The header contains the time of the last commit and the time of the processing, e.g. "Processed with RMS 1.0
    #   20230729_181428 066b66b... on 2023-07-30 04:12:05.123456 UTC"
    version = ''
    if os.path.isfile(ftpdetectinfo_path):
        with open(ftpdetectinfo_path) as f:
            for line in itertools.islice(f, 11):
                words = line.split()[4:]
                if (not line.startswith('Processed with RMS')) or (not words):
                    continue

                version = words[0]

                # Some stations don't know their commit. Their version can't be newer than the time of the processing
                if (version == 'on') and (len(words) > 2):
                    version = "{:s}_{:s}".format(words[1].replace('-', ''), words[2][:8].replace(':', ''))

    # The present version reads the option correctly. This is also the best guess if the version isn't known.
    if (not version[:8].isdigit()) or (version >= INTENSITY_FILTER_OFF_VERSION):
        return config.min_patch_intensity_multiplier

    # Read what the configuration file of the night contains
    parser = configparser.RawConfigParser(inline_comment_prefixes=(';',), strict=False)
    parser.read(config.config_file_name)
    section = 'MeteorDetection'

    # The neural network only replaced the filter if the file had the option for it
    network = version >= ML_FILTER_VERSION
    if network and parser.getfloat(section, 'ml_filter', fallback=0.) > 0:
        return 0.

    return parser.getfloat(section, 'min_patch_intensity_multiplier', fallback=0. if network else 1.)


def meteorLMOffsets(vertical_speed, trail, flux_config):
    """ Differences between the limiting magnitude and the photometric zero point for a meteor at 100 km.

    Arguments:
        vertical_speed: [float or ndarray] Speed at which the meteor crosses the atmosphere in metres per second, i.e.
            the speed multiplied with the sine of the radiant elevation.
        trail: [float or ndarray] Length of the trail during one frame in star widths (FWHM).
        flux_config: [FluxConfig]

    Return:
        (detector, intensity_filter): [tuple of floats or ndarrays] Offsets (mag) of the detector and of the intensity
            filter of older configuration files. The second one is infinite if the station doesn't use the filter.
    """

    # The faster a meteor crosses the atmosphere, the fewer frames show it
    duration = np.log10(np.maximum(1., vertical_speed/(1000*flux_config.duration_loss_start)))

    # The detector is less sensitive to short meteors and to trails longer than two star widths
    detector = flux_config.meteor_limit_offset - flux_config.duration_loss*duration \
        - flux_config.trail_loss*np.log10(np.maximum(1., trail/flux_config.trail_loss_start))

    # The threshold of the filter is proportional to the multiplier
    multiplier = flux_config.min_patch_intensity_multiplier
    if multiplier <= 0:
        return detector, np.full_like(detector, np.inf)

    intensity_filter = flux_config.intensity_filter_offset - flux_config.intensity_filter_duration_loss*duration \
        - 2.5*np.log10(multiplier/flux_config.intensity_filter_reference) \
        - flux_config.trail_loss*np.log10(np.maximum(1., trail/flux_config.intensity_filter_trail_start))

    return detector, intensity_filter


def meteorLMModel(p0, vertical_speed, fwhm, flux_config):
    """ Limiting magnitude of the meteor detector for a meteor at 100 km which leaves no trail during a frame.

    The stellar limiting magnitude is judged on averages of 256 frames, which have much less noise than the few
    frames with the meteor. It's thus about 2.5 mag too faint for meteors. The faintest detected meteors have nearly
    the same brightness on the image, so the limit follows the photometric zero point.

    Arguments:
        p0: [float or ndarray] Photometric zeropoint.
        vertical_speed: [float or ndarray] Speed at which the meteor crosses the atmosphere in metres per second.
        fwhm: [float or ndarray] Width of the stars (FWHM) in pixels.
        flux_config: [FluxConfig]

    Return:
        lm: [float or ndarray] Limiting magnitude in the band of the camera, at which half of the detectable meteors are
            recorded.
    """

    # A meteor has to be found by the detector and must not be rejected by the filter, so the brighter limit counts. The
    #   light is spread over more pixels if the image is less sharp.
    offset = np.minimum(*meteorLMOffsets(vertical_speed, 0., flux_config))

    # Not the whole difference between the zero points counts, see the constants of the configuration
    zero_point = flux_config.zero_point_reference \
        + flux_config.zero_point_share*(p0 - flux_config.zero_point_reference)

    return zero_point + offset - flux_config.fwhm_loss*np.log10(fwhm/flux_config.meteor_reference_fwhm)


def meteorLMLoss(distance, trail, vertical_speed, flux_config):
    """ Loss of the limiting magnitude of the meteor detector due to the distance and the motion of the meteor.

    Arguments:
        distance: [float or ndarray] Distance of the meteor in metres.
        trail: [float or ndarray] Length of the trail during one frame in star widths (FWHM).
        vertical_speed: [float or ndarray] Speed at which the meteor crosses the atmosphere in metres per second.
        flux_config: [FluxConfig]

    Return:
        [tuple] Losses in magnitudes due to the distance (zero at 100 km) and due to the trail.
    """

    # The brightness falls with the square of the distance
    distance_loss = 5*np.log10(distance/1e5)

    # A short trail costs nothing
    trail_loss = np.minimum(*meteorLMOffsets(vertical_speed, 0., flux_config)) \
        - np.minimum(*meteorLMOffsets(vertical_speed, trail, flux_config))

    return distance_loss, trail_loss


def blockSensitivity(elevation, sensitivity, platepar, flux_config):
    """ Sensitivity to meteors in the parts of the image, relative to the image centre at the zenith.

    The stored sensitivities contain the vignetting and the extinction of the calibration. For meteors, only a share of
    this vignetting is real, and the loss towards the horizon is larger than the extinction.

    Arguments:
        elevation: [ndarray] Elevations of the blocks above the horizon in degrees.
        sensitivity: [ndarray] Stored sensitivities of the blocks.
        platepar: [Platepar instance] Calibration with which the sensitivities were computed.
        flux_config: [FluxConfig]

    Return:
        [ndarray] Sensitivities of the blocks for the detection of meteors.
    """

    # Air mass above the one at the zenith. It does not depend on the height of the station.
    zenith_extinction = atmosphericExtinctionCorrection(90., platepar.elev)
    extinction = atmosphericExtinctionCorrection(np.asarray(elevation, dtype=float), platepar.elev)
    air_mass = extinction/zenith_extinction - 1

    # Separate the vignetting from the extinction, which was computed with the scale of the calibration
    loss = -2.5*np.log10(sensitivity)
    vignetting = np.maximum(loss - platepar.extinction_scale*(extinction - zenith_extinction), 0)

    return 10**(-0.4*(flux_config.vignetting_share*vignetting + flux_config.horizon_loss*air_mass))


def detectionCurveFactor(population_index, vertical_speed, flux_config):
    """ Compare the number of recorded meteors with the number of all meteors brighter than the limiting magnitude.

    A part of the bright meteors is missed, and some meteors fainter than the limiting magnitude are recorded. The share
    of recorded meteors with the magnitude M is B/(1 + exp(S*(M + z - limit))), where z has a normal distribution. If
    the magnitudes follow a power law, the total number can be computed directly.

    Arguments:
        population_index: [float] Population index.
        vertical_speed: [float] Speed at which the meteor crosses the atmosphere in metres per second.
        flux_config: [FluxConfig]

    Return:
        (factor, offset): [tuple of floats]
            factor: Recorded meteors relative to all meteors brighter than the limiting magnitude.
            offset: Derivative of ln(factor) with respect to ln(r), which is the difference (mag) between the reference
                magnitude and the limiting magnitude.
    """

    # The curve is a bit steeper if the limit is set by the intensity filter
    detector, intensity_filter = meteorLMOffsets(vertical_speed, 0., flux_config)
    steepness = flux_config.detection_steepness
    if intensity_filter < detector:
        steepness = flux_config.intensity_filter_steepness

    # Without the scatter, the integral of the curve over a power law is x/sin(x). The scatter increases it further.
    log_index = np.log(population_index)
    x = np.pi*log_index/steepness
    scatter = flux_config.detection_scatter
    factor = flux_config.detection_best/np.sinc(x/np.pi)*np.exp((scatter*log_index)**2/2)

    # The difference 1/x - cot(x) is about x/3 for small values
    difference = 1/x - 1/np.tan(x) if abs(x) > 1e-3 else x/3
    offset = np.pi/steepness*difference + scatter**2*log_index

    return factor, offset


def entryAngleLoss(radiant_elev, flux_config):
    """ Loss of brightness of a meteor whose radiant isn't at the zenith. It spreads its light over a longer path.

    Arguments:
        radiant_elev: [float or ndarray] Elevation of the radiant in degrees.
        flux_config: [FluxConfig]

    Return:
        [float or ndarray] Loss in magnitudes. NaN if the elevation isn't known or if the radiant is below the horizon.
    """

    sin_elev = np.sin(np.radians(radiant_elev))

    return -flux_config.entry_angle_loss*np.log10(np.where(sin_elev > 0, sin_elev, np.nan))


def moonBrightness(moon_elev, phase_angle, distance, elev):
    """ Compute how much the Moon brightens the sky.
        Source: Krisciunas & Schaefer (1991, PASP 103, 1033), with an extinction of 0.3 mag per air mass. The images of
        the GMN confirm how the brightness depends on the phase and on the distance from the Moon.

    Arguments:
        moon_elev: [float] Elevation of the Moon in degrees.
        phase_angle: [float] Phase angle of the Moon in degrees, 0 for the full Moon.
        distance: [float] Angle between the Moon and the observed part of the sky in degrees.
        elev: [float] Elevation of the observed part of the sky in degrees.

    Return:
        [float] Brightness of the scattered moonlight, relative to the dark sky.
    """

    # The light of a rising Moon grows evenly in the images. The published model isn't made for such a low Moon
    rise_beg, rise_end = MOON_RISE_ELEVATION
    risen = np.clip((moon_elev - rise_beg)/(rise_end - rise_beg), 0, 1)

    # Paths of the moonlight and of the line of sight through the atmosphere
    moon_air_mass, air_mass = [1/np.sqrt(1 - 0.96*np.cos(np.radians(max(value, 0)))**2) for value in (moon_elev, elev)]

    # Light of the Moon which gets into the atmosphere
    moon_mag = 3.84 + 0.026*phase_angle + 4e-9*phase_angle**4 + 0.3*moon_air_mass

    # Scattering by the air and by dust, which is strongest close to the Moon
    distance = max(distance, 15)
    scattering = 10**5.36*(1.06 + np.cos(np.radians(distance))**2) + 10**(6.15 - distance/40)

    # Brightness of the moonlight and of the dark sky in nanolamberts
    moonlight = scattering*10**(-0.4*moon_mag)*(1 - 10**(-0.4*0.3*air_mass))
    dark_sky = 79*air_mass*10**(-0.4*0.3*(air_mass - 1))

    return risen*moonlight/dark_sky


def skyBrightness(jd, lat, lon, azim, elev):
    """ Compute how much the Moon and the twilight brighten the sky in the field of view.

    Arguments:
        jd: [float] Julian date.
        lat: [float] Latitude +N in degrees.
        lon: [float] Longitude +E in degrees.
        azim: [float] Azimuth (+E of due N) of the middle of the field of view in degrees.
        elev: [float] Elevation of the middle of the field of view in degrees.

    Return:
        (moonlight, twilight): [tuple of floats] Brightness of the additional light, relative to the dark sky.
    """

    # Compute the positions of the Moon and the Sun without refraction (ephem counts the days from JD 2415020)
    observer = ephem.Observer()
    observer.lat, observer.lon = np.radians(lat), np.radians(lon)
    observer.pressure = 0
    observer.date = jd - 2415020
    moon, sun = ephem.Moon(observer), ephem.Sun(observer)
    moon_elev, sun_elev = np.degrees(moon.alt), np.degrees(sun.alt)

    # Light of the Moon in the middle of the field of view
    distance = angularSeparationDeg(np.degrees(moon.az), moon_elev, azim, elev)
    phase_angle = 180 - abs(np.degrees(moon.elong))
    moonlight = moonBrightness(moon_elev, phase_angle, distance, elev)

    # In the images the twilight gets twice as bright with every degree of the elevation of the Sun
    twilight = 2**(sun_elev - TWILIGHT_SUN_ELEVATION)

    return moonlight, twilight


def brightSkyEfficiency(moonlight, twilight, flux_config):
    """ Compute which share of the meteors is still detected under a bright sky.

    Arguments:
        moonlight: [float] Brightness of the moonlight relative to the dark sky, see skyBrightness.
        twilight: [float] Brightness of the twilight relative to the dark sky.
        flux_config: [FluxConfig]

    Return:
        [float] Number of detected meteors relative to the number under a dark sky. Zero if the twilight is too bright
            to use the observations.
    """

    if twilight > flux_config.twilight_max:
        return 0.0

    moonlight_loss = flux_config.moonlight_loss*moonlight/(moonlight + flux_config.moonlight_scale)
    twilight_loss = flux_config.twilight_loss*twilight

    # When the Moon shines during the twilight, the larger loss counts most
    return np.exp(-np.hypot(moonlight_loss, twilight_loss))


def _referenceHeight(height):
    """ Map the batch model sentinel to None and validate an explicit layer height in km.

    Arguments:
        height: [float] Height in km, or -1 or None for the velocity model.

    Return:
        [float] Height in km or None.
    """

    if height is None or height == -1:
        return None
    if not np.isfinite(height) or height <= 0:
        raise ValueError("Reference height must be positive or -1 for the velocity model")
    return height


def poissonCountBounds(count, confidence):
    """ Return equal-tailed Poisson bounds for a count, including the zero-count case.

    Arguments:
        count: [int] Observed number of meteors.
        confidence: [float] Central probability between zero and one.

    Return:
        [tuple] Lower and upper limits on the expected count.
    """

    # Invert the two Poisson tails using the corresponding chi-square quantiles.
    tail = (1 - confidence)/2
    lower = scipy.stats.chi2.ppf(tail, 2*count)/2 if count else 0.0
    upper = scipy.stats.chi2.ppf(1 - tail, 2*(count + 1))/2
    return lower, upper


class _BinCalibration(object):
    """ Match the measured widths and photometry to each bin without reparsing FF times per bin. """

    def __init__(self, sensor, meteor, flux):
        """ Use flux calibrations for empty bins, falling back to archived meteor photometry.

        Arguments:
            sensor: [dict] Star widths in pixels indexed by FF filename.
            meteor: [dict] Meteor platepars indexed by FF filename.
            flux: [dict] Optional clear-interval platepars indexed by FF filename.
        """

        self.widths = {key: row[0] for key, row in sensor.items() if np.isfinite(row[0]) and row[0] > 0}
        self.photometry = self._zeroPoints(meteor)
        self.nearby = self._zeroPoints(flux)
        if not self.nearby:
            log.warning("Missing flux photometry, using the nearest calibrated meteor FF")
            self.nearby = self.photometry
        self.width_times = None
        self.mag_times = None

    @staticmethod
    def _zeroPoints(platepars):
        """ Select finite photometric zero points from an optional calibration dictionary.

        Arguments:
            platepars: [dict] Platepars indexed by FF filename, or None.

        Return:
            [dict] Finite photometric zero points indexed by FF filename.
        """

        return {key: pp.mag_lev for key, pp in (platepars or {}).items() if np.isfinite(pp.mag_lev)}

    @staticmethod
    def _times(samples):
        """ Preserve file order to break ties in the same way as the original nearest-FF lookup.

        Arguments:
            samples: [dict] Measurements indexed by FF filename.

        Return:
            [tuple] Julian dates and measurements in matching order.
        """

        epochs = [datetime2JD(FFfile.filenameToDatetime(name)) for name in samples]
        return np.asarray(epochs), np.asarray(list(samples.values()))

    def measure(self, names, jd):
        """ Average matching FFs, using the nearest observation for each unmatched quantity.

        Arguments:
            names: [list] FF filenames in the current bin.
            jd: [float] Julian date at the middle of the bin.

        Return:
            [tuple] Mean stellar FWHM in pixels and photometric zero point in magnitudes.
        """

        widths = [self.widths[name] for name in names if name in self.widths]
        magnitudes = [self.photometry[name] for name in names if name in self.photometry]
        # Cache the timestamps only if a bin needs a nearest measurement.
        if not widths:
            if self.width_times is None:
                self.width_times = self._times(self.widths)
            times, values = self.width_times
            widths = [values[np.argmin(np.abs(times - jd))]]
        if not magnitudes:
            if self.mag_times is None:
                self.mag_times = self._times(self.nearby)
            times, values = self.mag_times
            magnitudes = [values[np.argmin(np.abs(times - jd))]]
        return np.mean(widths), np.mean(magnitudes)


def _areaBlocks(col_areas_ht):
    """ Flatten the fixed camera geometry once, retaining the height index for each block.

    Arguments:
        col_areas_ht: [dict] Camera blocks grouped by meteor height in metres.

    Return:
        [tuple] Heights, layer indices, areas in square metres, azimuths and elevations in radians,
            relative sensitivities and ranges in metres.
    """

    # A masked image can have different numbers of usable blocks at different heights.
    heights = np.asarray(list(col_areas_ht), dtype=float)
    counts = [len(blocks) for blocks in col_areas_ht.values()]
    layer = np.repeat(np.arange(len(heights)), counts)
    rows = [row for blocks in col_areas_ht.values() for row in blocks.values()]
    area, azim, elev, sensitivity, distance = np.asarray(rows, dtype=float).reshape(-1, 5).T
    return heights, layer, area, np.radians(azim), np.radians(elev), sensitivity, distance


def _effectiveArea(blocks, weights, radiant_azim, radiant_elev, v_init, ang_vel_mid, mass_index, flux_config,
    centre_range=None, trail_scale=None):
    """ Compute the effective area and the legacy correction diagnostics for one time bin.

    Arguments:
        blocks: [tuple] Arrays from _areaBlocks, with angles in radians and ranges in metres.
        weights: [ndarray] Normalized height weights, in the same order as the layers.
        radiant_azim: [float] Apparent radiant azimuth in degrees.
        radiant_elev: [float] Apparent radiant elevation in degrees.
        v_init: [float] Apparent speed in metres per second.
        ang_vel_mid: [float] Angular speed at the field centre in radians per second.
        mass_index: [float] Differential mass index.
        flux_config: [FluxConfig] Thresholds and zenith exponent.

    Keyword arguments:
        centre_range: [float] Centre range in metres for per-block geometry, None for legacy geometry.
        trail_scale: [float] Trail widths per degree/second, from plate scale, FPS and stellar FWHM.

    Return:
        [tuple] Area in square metres, mean sensitivity, range, elevation and angular speed
            corrections, and median total correction. In block mode the final, additional value
            is the reference magnitude relative to the limiting magnitude of the meteor detector for a
            meteor at 100 km without a trail.
    """

    # Only layers inside the height distribution enter the diagnostic averages.
    _, layer, area, azim, elev, sensitivity, distance = blocks
    active = weights[layer] != 0
    distance = distance[active]
    sensitivity = sensitivity[active]
    rad_dist = angularSeparation(np.radians(radiant_azim), np.radians(radiant_elev),
        azim[active], elev[active])
    ang_vel = v_init*np.sin(rad_dist)/distance

    # Excluded blocks have zero area but still contribute to the historical diagnostics.
    excluded = (np.degrees(rad_dist) < flux_config.rad_dist_min) | (
        np.degrees(ang_vel) < flux_config.ang_vel_min)
    if centre_range is not None:
        excluded |= np.degrees(ang_vel) > flux_config.ang_vel_max
    weighted_area = weights[layer[active]]*np.where(excluded, 0.0, area[active])

    sin_elev = np.sin(np.radians(radiant_elev))
    if centre_range is None:
        # Preserve the existing convention for published products.
        elevation_corr = sin_elev**flux_config.gamma
        range_corr = (1e5/distance)**2
        speed_corr = ang_vel/ang_vel_mid
        total = (sensitivity*range_corr*elevation_corr*speed_corr)**(mass_index - 1)
    else:
        # The centre limiting magnitude already includes the losses due to the distance and the trail.
        #   Replace them by the local ones.
        vertical_speed = v_init*sin_elev
        centre_loss = meteorLMLoss(centre_range, trail_scale*np.degrees(ang_vel_mid), vertical_speed, flux_config)
        local_loss = meteorLMLoss(distance, trail_scale*np.degrees(ang_vel), vertical_speed, flux_config)
        range_corr, speed_corr = [10**(0.4*(centre - local)) for centre, local in zip(centre_loss, local_loss)]

        # The sensitivity, range and trailing change the limiting magnitude, so their effect on the number of
        #   meteors depends on the mass index. When the radiant is low, fewer meteoroids cross a horizontal area, and
        #   their meteors are fainter.
        elevation_corr = sin_elev*10**(-0.4*(mass_index - 1)*entryAngleLoss(radiant_elev, flux_config))
        total = elevation_corr*(sensitivity*range_corr*speed_corr)**(mass_index - 1)

    contributions = weighted_area*total
    result = (np.sum(contributions), np.mean(sensitivity), np.mean(range_corr),
        elevation_corr, np.mean(speed_corr), np.median(total))
    if centre_range is None:
        return result

    # r = 10**((s - 1)/2.5). Differentiating log time-area product with respect to log r gives
    #   the magnitude offset weighted by the time-area product. Exclude zero throughput before taking logs.
    #   The radiant elevation is left out, so that it has no influence on the measurement of the population index.
    offset = np.nan
    if result[0] > 0:
        valid = contributions > 0
        relative = sensitivity[valid]*range_corr[valid]*speed_corr[valid]
        offset = 2.5*np.dot(contributions[valid], np.log10(relative))/result[0] - sum(centre_loss)
    return result + (offset,)


def computeFluxCorrectionsOnBins(
    bin_meteor_information,
    bin_intervals,
    mass_index,
    population_index,
    shower,
    ht_std_percent,
    flux_config,
    config,
    col_areas_ht,
    v_init,
    azim_mid,
    elev_mid,
    r_mid,
    recalibrated_platepars,
    recalibrated_flux_platepars,
    platepar,
    frame_min_loss,
    sensor_data,
    ref_height=None,
    confidence_interval=0.95,
    binduration=None,
    verbose=True,
    fixed_bins=False,
):
    """

    Keyword arguments:
        ref_height: [float] Manually defined reference height in km. If not given, the height model will be 
            used.
        verbose: [bool] Whether to print info as function is running
        fixed_bins: [bool] Compute fixed bins.

    """

    # Track values used for flux
    sol_data = []
    flux_lm_6_5_data = []
    flux_lm_6_5_ci_lower_data = []
    flux_lm_6_5_ci_upper_data = []
    meteor_num_data = []
    effective_collection_area_data = []
    tap_data = []
    bin_hour_data = []
    radiant_elev_data = []
    radiant_dist_mid_data = []
    ang_vel_mid_data = []
    v_init_data = []
    lm_s_data = []
    lm_m_data = []
    sensitivity_corr_data = []
    range_corr_data = []
    radiant_elev_corr_data = []
    ang_vel_corr_data = []
    total_corr_data = []
    mag_median_data = []
    mag_90_perc_data = []
    col_area_meteor_ht_raw = 0


    ### Init flux data container ###

    # Compute the mean meteor height
    if ref_height is None:
        meteor_ht_beg = heightModel(v_init, ht_type='beg')
        meteor_ht_end = heightModel(v_init, ht_type='end')
        meteor_ht = (meteor_ht_beg + meteor_ht_end)/2

    else:
        meteor_ht = 1000*ref_height

    # Compute the mean FWHM
    all_ff_files = []
    for _, bin_ffs in bin_meteor_information:
        all_ff_files += bin_ffs

    calibration = _BinCalibration(sensor_data, recalibrated_platepars, recalibrated_flux_platepars)
    widths = [calibration.widths[name] for name in all_ff_files if name in calibration.widths]
    fwhm_mean = np.mean(widths or list(calibration.widths.values()))

    # Init the flux measurement table (sensitivity and the raw collection area are set to None, they have to
    #   the computed below)
    flux_table = FluxMeasurements()
    if flux_config.block_geometry:
        flux_table.table.meta['geometry'] = BLOCK_GEOMETRY
        flux_table.table.meta['meteor_limit'] = flux_config.meteorLimitSettings()
    flux_table.initMetadata(shower.name, mass_index, population_index, flux_config.zenithExponent(population_index), \
        v_init/1000, meteor_ht/1000, fwhm_mean, None, r_mid/1000, None, confidence_interval)


    ### Prepare the fixed camera geometry ###

    # Camera geometry stays fixed as the radiant moves through the night.
    blocks = _areaBlocks(col_areas_ht)
    heights, layer, areas = blocks[:3]

    # The sensitivity to meteors changes over the image in a different way than the calibration says
    if flux_config.block_geometry:
        sensitivity = blockSensitivity(np.degrees(blocks[4]), blocks[5], platepar, flux_config)
        blocks = blocks[:5] + (sensitivity,) + blocks[6:]

    area_per_height = np.bincount(layer, weights=areas, minlength=len(heights))

    # Compute corrections and flux in all given bins
    for ((bin_meteor_list, bin_ffs), (bin_dt_beg, bin_dt_end)) in zip(bin_meteor_information, bin_intervals):


        bin_jd_beg = datetime2JD(bin_dt_beg)
        bin_jd_end = datetime2JD(bin_dt_end)

        jd_mean = (bin_jd_beg + bin_jd_end)/2

        # Compute the mean solar longitude
        sol_mean = np.degrees(jd2SolLonSteyaert(jd_mean))


        # If the fixed bins are used, saved the beginning of the bin as the relevant sol and time
        if fixed_bins:
            sol_entry = np.degrees(jd2SolLonSteyaert(datetime2JD(bin_dt_beg)))
            dt_entry = bin_dt_beg

        # Otherwise, use the middle time
        else:

            # Compute datetime of the mean
            dt_mean = jd2Date(jd_mean, dt_obj=True)

            sol_entry = sol_mean
            dt_entry = dt_mean


        ### Compute the radiant elevation at the middle of the time bin ###
        ra, dec, v_init = shower.computeApparentRadiant(platepar.lat, platepar.lon, jd_mean, \
            meteor_fixed_ht=meteor_ht)
        radiant_azim, radiant_elev = trueRaDec2ApparentAltAz(ra, dec, jd_mean, platepar.lat, platepar.lon, \
            refraction=False)

        # Compute the mean meteor height
        if ref_height is None:
            meteor_ht_beg = heightModel(v_init, ht_type='beg')
            meteor_ht_end = heightModel(v_init, ht_type='end')
            meteor_ht = (meteor_ht_beg + meteor_ht_end)/2

        else:
            meteor_ht = 1000*ref_height

        # Compute the standard deviation of the height
        meteor_ht_std = meteor_ht*ht_std_percent/100.0

        # Init the Gaussian height distribution
        meteor_ht_gauss = scipy.stats.norm(meteor_ht, meteor_ht_std)



        # Compute the total duration of the bin
        bin_hours = (bin_dt_end - bin_dt_beg).total_seconds()/3600


        # Compute the radiant distance from the middle of the FOV
        rad_dist_mid = angularSeparation(
            np.radians(radiant_azim), np.radians(radiant_elev), np.radians(azim_mid), np.radians(elev_mid)
        )

        # Compute the angular velocity in the middle of the FOV (rad/s)
        ang_vel_mid = v_init*np.sin(rad_dist_mid)/r_mid


        if verbose:
            log.info("-- Bin information ---")
            log.info("Bin beg: {}".format(bin_dt_beg))
            log.info("Bin end: {}".format(bin_dt_end))
            log.info("Sol mid: {:.5f}".format(sol_mean))
            log.info("Radiant elevation: {:.2f} deg".format(radiant_elev))
            log.info("Apparent speed: {:.2f} km/s".format(v_init/1000))


        if (not bin_ffs) and (not fixed_bins):
            if verbose:
                log.info("!!! Bin doesn't have any meteors!")
            continue


        # A part of the meteors is lost when the Moon or the twilight light up the sky
        sky_efficiency = 1.0
        if flux_config.block_geometry:
            moonlight, twilight = skyBrightness(jd_mean, platepar.lat, platepar.lon, azim_mid, elev_mid)
            sky_efficiency = brightSkyEfficiency(moonlight, twilight, flux_config)


        # If the elevation of the radiant is below the limit or if the twilight is too bright, skip this bin
        if (radiant_elev < flux_config.rad_elev_limit) or (sky_efficiency == 0):

            if verbose:

                if sky_efficiency == 0:
                    log.info("!!! The twilight is too bright, skipping time bin!")

                else:
                    log.info(
                        "!!! Mean radiant elevation below {:.2f} deg threshold, skipping time bin!".format(
                            flux_config.rad_elev_limit
                        )
                    )


            # Add zeros to the flux table
            if fixed_bins:
                meteor_num_data.append(0)
                lm_m_data.append(None)
                effective_collection_area_data.append(0)
                tap_data.append(0)
                bin_hour_data.append(0)
                radiant_elev_data.append(None)
                radiant_dist_mid_data.append(None)
                ang_vel_mid_data.append(None)
                v_init_data.append(None)

                flux_table.addEntry(sol_entry, dt_entry, 0, radiant_elev, np.degrees(rad_dist_mid), \
                    np.degrees(ang_vel_mid), v_init/1000, 0, 0, 0, 0, np.nan, np.nan, np.nan, np.nan, np.nan, \
                    np.nan)

            continue



        # If the angular velocity in the middle of the FOV is too small, skip the bin
        if np.degrees(ang_vel_mid) < flux_config.ang_vel_min:

            if verbose:
                log.info(
                    "!!! Ang. vel in the middle of the FOV below the {:.2f} deg/s threshold, skipping time bin!".format(
                        flux_config.ang_vel_min
                    )
                )


            # Add zeros to the flux table
            if fixed_bins:
                meteor_num_data.append(0)
                lm_m_data.append(None)
                effective_collection_area_data.append(0)
                tap_data.append(0)
                bin_hour_data.append(0)
                radiant_elev_data.append(None)
                radiant_dist_mid_data.append(None)
                ang_vel_mid_data.append(None)
                v_init_data.append(None)
                

                flux_table.addEntry(sol_entry, dt_entry, 0, radiant_elev, np.degrees(rad_dist_mid), \
                    np.degrees(ang_vel_mid), v_init/1000, 0, 0, 0, 0, np.nan, np.nan, np.nan, np.nan, \
                    np.nan, np.nan)

            continue



        # The minimum duration of the time bin should be larger than 50% of the given dt
        if (binduration is not None) and (bin_hours < 0.5*binduration):

            if verbose:
                log.info("!!! Time bin duration of {:.2f} h is shorter than 0.5x of the inputted time bin!".format(bin_hours))

            if fixed_bins:
                meteor_num_data.append(0)
                lm_m_data.append(None)
                effective_collection_area_data.append(0)
                tap_data.append(0)
                bin_hour_data.append(0)
                radiant_elev_data.append(None)
                radiant_dist_mid_data.append(None)
                ang_vel_mid_data.append(None)
                v_init_data.append(None)
                

                flux_table.addEntry(sol_entry, dt_entry, 0, radiant_elev, np.degrees(rad_dist_mid), \
                    np.degrees(ang_vel_mid), v_init/1000, 0, 0, 0, 0, np.nan, np.nan, np.nan, np.nan, \
                    np.nan, np.nan)

            continue



        # Continue running if there are enough meteors
        if fixed_bins or (len(bin_meteor_list) >= flux_config.meteors_min):
            
            if verbose:
                log.info("Meteors: {}".format(len(bin_meteor_list)))

            ### Weight collection area by meteor height distribution ###

            # Normalize the discrete Gaussian over the layers within three standard deviations.
            weights = meteor_ht_gauss.pdf(heights)
            weights[(heights < meteor_ht - 3*meteor_ht_std) | (heights > meteor_ht + 3*meteor_ht_std)] = 0
            weight_sum = np.sum(weights)
            if not np.isfinite(weight_sum) or weight_sum <= 0:
                message = "No collecting areas within three sigma of {:.2f} km"
                raise ValueError(message.format(meteor_ht/1000))
            weights /= weight_sum
            col_area_meteor_ht_raw = np.sum(weights*area_per_height)

            if verbose:
                log.info("Raw collection area at meteor heights: {:.2f} km^2".format(col_area_meteor_ht_raw/1e6))


            # Skip time bin if the radiant is very close to the centre of the image
            if np.degrees(rad_dist_mid) < flux_config.rad_dist_min:
                if verbose:
                    log.info(
                        "!!! Radiant too close to the centre of the image! {:.2f} < {:.2f}".format(
                            np.degrees(rad_dist_mid), flux_config.rad_dist_min
                        )
                    )

                if fixed_bins:
                    meteor_num_data.append(0)
                    lm_m_data.append(None)
                    effective_collection_area_data.append(0)
                    tap_data.append(0)
                    bin_hour_data.append(0)
                    radiant_elev_data.append(None)
                    radiant_dist_mid_data.append(None)
                    ang_vel_mid_data.append(None)
                    v_init_data.append(None)
                    

                    flux_table.addEntry(sol_entry, dt_entry, 0, radiant_elev, np.degrees(rad_dist_mid), \
                    np.degrees(ang_vel_mid), v_init/1000, 0, 0, 0, 0, np.nan, np.nan, np.nan, np.nan, \
                    np.nan, np.nan)


                continue


            ### Compute the limiting magnitude ###

            fwhm_bin_mean, mag_lev_bin = calibration.measure(bin_ffs, jd_mean)

            # Use empirical LM calculation
            lm_s = stellarLMModel(mag_lev_bin)

            # Add a loss due to minimum number of frames used
            lm_s += frame_min_loss

            # The per-block geometry uses the measured limit of the meteor detector instead of the one for stars. It
            #   depends on how fast the meteors cross the atmosphere, and thus on the elevation of the radiant.
            vertical_speed = v_init*np.sin(np.radians(radiant_elev))
            lm_detector = lm_s
            if flux_config.block_geometry:
                lm_detector = meteorLMModel(mag_lev_bin, vertical_speed, fwhm_bin_mean, flux_config)



            ## Compute apparent meteor magnitude ##

            # Compute the magnitude loss due to range
            d_m_range = -5*np.log10(r_mid/1e5)


            # Compute the angular velocity loss
            d_m_ang_vel_loss = (
                -2.5*np.log10(
                    np.degrees(
                        platepar.F_scale*v_init*np.sin(rad_dist_mid)
                            /(config.fps*r_mid*fwhm_bin_mean)
                    )
                )
            )

            # If the angular velocity is very low, the meteor will dwell inside one pixel and the perceived
            #   magnitude would increase with the blind application of the formula.
            #   Source: (Gural & Jenniskens, 2000, Leonid paper)

            # Limit the magnitude only to brightness loss and don't allow increase
            if d_m_ang_vel_loss > 0:
                d_m_ang_vel_loss = 0

            # The per-block geometry uses the losses which the meteor detector really has
            geometry = {}
            if flux_config.block_geometry:
                geometry = dict(centre_range=r_mid, trail_scale=platepar.F_scale/(config.fps*fwhm_bin_mean))
                losses = meteorLMLoss(r_mid, geometry['trail_scale']*np.degrees(ang_vel_mid), vertical_speed,
                    flux_config)
                d_m_range, d_m_ang_vel_loss = [-loss for loss in losses]


            # Add all magnitude losses and compute the apparent magnitude
            lm_m = lm_detector + d_m_range + d_m_ang_vel_loss


            # Sum the contributions of all active heights and field positions.
            area_result = _effectiveArea(blocks, weights, radiant_azim, radiant_elev, v_init,
                ang_vel_mid, mass_index, flux_config, **geometry)
            (collection_area, sensitivity_corr_avg, range_corr_avg, radiant_elev_corr_avg,
                ang_vel_corr_avg, total_corr_avg) = area_result[:6]
            reference_mag = np.nan

            if flux_config.block_geometry:

                # The transition between recorded and missed meteors at the limiting magnitude is gradual. The meteors
                #   which are lost under a bright sky count as if the area was smaller
                curve_factor, curve_offset = detectionCurveFactor(population_index, vertical_speed, flux_config)
                efficiency = sky_efficiency*curve_factor

                collection_area *= efficiency
                total_corr_avg *= efficiency
                reference_mag = lm_detector + area_result[6] + curve_offset

            if verbose:
                log.info("Effective collection area: {:.2f} km^2".format(collection_area/1e6))

            # Compute the nominal flux at the bin LM (meteors/1000km^2/h)
            collection_area_lm_6_5 = collection_area/population_index**(6.5 - lm_m)

            # Count limits remain defined for logging even when the mask removes all time-area product.
            num_ci_lower, num_ci_upper = poissonCountBounds(len(bin_meteor_list), confidence_interval)

            # A fully masked field has no measurable flux, including when the count is zero.
            if collection_area_lm_6_5 > 0 and bin_hours > 0:
                flux = 1e9*len(bin_meteor_list)/collection_area/bin_hours
                flux_lm_6_5 = 1e9*len(bin_meteor_list)/collection_area_lm_6_5/bin_hours
                flux_lm_6_5_ci_lower = 1e9*num_ci_lower/collection_area_lm_6_5/bin_hours
                flux_lm_6_5_ci_upper = 1e9*num_ci_upper/collection_area_lm_6_5/bin_hours
            else:
                flux = flux_lm_6_5 = flux_lm_6_5_ci_lower = flux_lm_6_5_ci_upper = np.nan

            mag_bin_median = (
                np.median([np.min(meteor.mag_array) for meteor in bin_meteor_list])
                if bin_meteor_list
                else None
            )
            mag_median_data.append(mag_bin_median)
            mag_90_perc = (
                np.percentile([np.min(meteor.mag_array) for meteor in bin_meteor_list], 90)
                if bin_meteor_list
                else None
            )
            mag_90_perc_data.append(mag_90_perc)

            if verbose:
                log.info("-- Sensor information ---")
                log.info("Star FWHM:  {:5.2f} px".format(fwhm_bin_mean))
                log.info("Photom ZP:  {:+6.2f} mag".format(mag_lev_bin))
                log.info("Stellar LM: {:+.2f} mag".format(lm_s))
                log.info("-- Flux ---")
                log.info(
                    "Meteors:  {:d}, {:.0f}% CI [{:.2f}, {:.2f}]".format(
                        len(bin_meteor_list), 100*confidence_interval, num_ci_lower, num_ci_upper
                    )
                )
                log.info("Col area: {:d} km^2".format(int(collection_area/1e6)))
                log.info("Ang vel:  {:.2f} deg/s".format(np.degrees(ang_vel_mid)))
                log.info("LM app:   {:+.2f} mag".format(lm_m))
                log.info("Flux:     {:.2f} meteors/1000km^2/h".format(flux))
                log.info(
                    "to +6.50: {:.2f}, {:.0f}% CI [{:.2f}, {:.2f}] meteors/1000km^2/h".format(
                        flux_lm_6_5, 100*confidence_interval, flux_lm_6_5_ci_lower, flux_lm_6_5_ci_upper
                    )
                )

            sol_data.append(sol_mean)
            flux_lm_6_5_data.append(flux_lm_6_5)
            flux_lm_6_5_ci_lower_data.append(flux_lm_6_5_ci_lower)
            flux_lm_6_5_ci_upper_data.append(flux_lm_6_5_ci_upper)
            meteor_num_data.append(len(bin_meteor_list))
            effective_collection_area_data.append(collection_area)
            radiant_elev_data.append(radiant_elev)
            radiant_dist_mid_data.append(np.degrees(rad_dist_mid))
            ang_vel_mid_data.append(np.degrees(ang_vel_mid))
            v_init_data.append(v_init)
            lm_s_data.append(lm_s)
            lm_m_data.append(lm_m)

            sensitivity_corr_data.append(sensitivity_corr_avg)
            range_corr_data.append(range_corr_avg)
            radiant_elev_corr_data.append(radiant_elev_corr_avg)
            ang_vel_corr_data.append(ang_vel_corr_avg)
            total_corr_data.append(total_corr_avg)

            # Compute the collection area scaled to meteor LM of +6.5M
            collection_area_6_5_lm = collection_area/population_index**(6.5 - lm_m)

            # Compute time-area product in 1000 km^2 h
            tap = bin_hours*collection_area_6_5_lm/1e9
            tap_data.append(tap)

            bin_hour_data.append(bin_hours)

            # Add entry to the flux data container
            flux_table.addEntry(sol_entry, dt_entry, len(bin_meteor_list), radiant_elev, \
                np.degrees(rad_dist_mid), np.degrees(ang_vel_mid), v_init/1000, total_corr_avg, \
                collection_area/1e6, collection_area_6_5_lm/1e6, bin_hours, lm_s, lm_m, flux, flux_lm_6_5, 
                flux_lm_6_5_ci_lower, flux_lm_6_5_ci_upper, reference_mag)


        elif verbose:
            log.info(
                '!!! Insufficient meteors in bin: {:d} observed vs min {:d}'.format(len(bin_meteor_list), flux_config.meteors_min)
            )


    # Add sensitivity and raw collection area to the flux table
    flux_table.mean_sensitivity = np.mean(sensitivity_corr_data)
    flux_table.raw_col_area = col_area_meteor_ht_raw/1e6

    return (
        flux_table,
        sol_data,
        flux_lm_6_5_data,
        flux_lm_6_5_ci_lower_data,
        flux_lm_6_5_ci_upper_data,
        meteor_num_data,
        effective_collection_area_data,
        tap_data,
        bin_hour_data,
        radiant_elev_data,
        radiant_dist_mid_data,
        ang_vel_mid_data,
        v_init_data,
        lm_s_data,
        lm_m_data,
        sensitivity_corr_data,
        range_corr_data,
        radiant_elev_corr_data,
        ang_vel_corr_data,
        total_corr_data,
        col_area_meteor_ht_raw,
        mag_median_data,
        mag_90_perc_data,
    )

def createMetadataDir(dir_path, metadata_dir):
    """ Prepare the metadata directory.
    
    Arguments:
        dir_path: [str] Path to the working directory.
        metadata_dir: [str] A separate directory for flux metadata. If not given, the data directory will be
            used.
    """

    # If the metadata directory is given, make a new directory for this station
    data_dir_name = os.path.basename(dir_path)

    # Station directory
    station_dir = data_dir_name.split('_')[0]
    station_dir = os.path.join(metadata_dir, station_dir)
    mkdirP(station_dir)

    # Final metadata directory
    metadata_dir = os.path.join(station_dir, data_dir_name)
    mkdirP(metadata_dir)

    return metadata_dir


def _durationBinIndices(meteor_date, start, step, sub_bins):
    """ Indices of overlapping duration bins containing a meteor in the observing interval.

    Use the grid step so that a meteor on an edge enters the window starting there.

    Arguments:
        meteor_date: [datetime] Meteor time in UTC.
        start: [datetime] Start of the observing interval in UTC.
        step: [timedelta] Time between successive window starts.
        sub_bins: [int] Number of steps spanned by a complete window.

    Return:
        [range] Zero-based indices of all windows containing the meteor.
    """

    latest = (meteor_date - start)//step
    return range(max(0, latest - sub_bins + 1), latest + 1)


def _blockDirectory(mass_index, ref_height, ht_std_percent, default_fwhm, forced_bins, flux_config):
    """ Separate block products even when the legacy filename rounds different indices together.

    Arguments:
        mass_index: [float] Differential mass index.
        ref_height: [float] Reference height in km, or None for the velocity model.
        ht_std_percent: [float] Height dispersion as a percentage of the reference height.
        default_fwhm: [float] Fallback star width in pixels.
        forced_bins: [tuple] UTC and solar longitude edges, or None.
        flux_config: [FluxConfig] Settings of the limiting magnitude of the meteor detector.

    Return:
        [str] Subdirectory for this geometry, bin grid and detector.
    """

    # The batch grid is anchored at zero solar longitude. Record its phase and spacing for callers with other grids. The
    #   mean spacing of all bins has a much smaller rounding error than a single one, so the name is the same for all
    #   parts of the grid.
    spacing = phase = 0.
    if forced_bins and len(forced_bins[1]) >= 2:
        edges = forced_bins[1]
        spacing = float(edges[-1] - edges[0])/(len(edges) - 1)
        if spacing <= 0:
            raise ValueError("Expected increasing solar longitude edges")
        phase = round(float(edges[0]/spacing)%1, 3)%1
        spacing = "{:.6e}".format(spacing)

    # A change of the settings of the detector limit has to give new tables. The settings are written in the tables.
    settings = json.dumps(flux_config.meteorLimitSettings(), sort_keys=True)
    limit = zlib.crc32(settings.encode('utf-8')) & 0xffffffff

    return "{:s}_s={}_h={}_sd={}_w={}_step={}_phase={}_limit={:08x}".format(
        BLOCK_GEOMETRY, float(mass_index), ref_height, ht_std_percent, default_fwhm, spacing, phase, limit)


def findContinuedMeteors(jd_beg, jd_end, azim_beg, elev_beg, azim_end, elev_end, max_gap=0.5, max_offset=2.0):
    """ Find the detections which are the second part of a meteor that the same camera already detected.

    A meteor which crosses the boundary between two FF files is detected in both of them, and a meteor with a
    gap in its light curve can be split as well. It should only be counted once.

    Arguments:
        jd_beg: [ndarray] Julian dates of the beginnings.
        jd_end: [ndarray] Julian dates of the ends.
        azim_beg: [ndarray] Azimuths of the beginnings in degrees.
        elev_beg: [ndarray] Elevations of the beginnings in degrees.
        azim_end: [ndarray] Azimuths of the ends in degrees.
        elev_end: [ndarray] Elevations of the ends in degrees.

    Keyword arguments:
        max_gap: [float] Largest time between the end of the first and the beginning of the second part in
            seconds.
        max_offset: [float] Largest distance of the second part from the path of the first one in degrees.

    Return:
        [ndarray of bool] True for a detection which continues an earlier one.
    """

    jd_beg, jd_end = np.asarray(jd_beg, dtype=float), np.asarray(jd_end, dtype=float)
    continued = np.zeros(len(jd_beg), dtype=bool)

    # Compute the unit vectors of the beginnings and the ends
    vectors = []
    for azim, elev in ((azim_beg, elev_beg), (azim_end, elev_end)):
        azim, elev = np.radians(np.asarray(azim, dtype=float)), np.radians(np.asarray(elev, dtype=float))
        vectors.append(np.column_stack((np.cos(elev)*np.sin(azim), np.cos(elev)*np.cos(azim), np.sin(elev))))
    beg, end = vectors

    # Compare every detection with the ones which ended just before it began
    for i in np.argsort(jd_beg):
        gap = 86400*(jd_beg[i] - jd_end)

        for j in np.nonzero((np.abs(gap) < max_gap) & (jd_beg < jd_beg[i]))[0]:

            normal = np.cross(beg[j], end[j])
            length = np.linalg.norm(normal)
            if length == 0:
                continue

            # The second part has to be on the great circle of the first one and move in the same direction
            distance = max(abs(beg[i].dot(normal)), abs(end[i].dot(normal)))/length
            if (distance > np.sin(np.radians(max_offset))) or ((end[i] - beg[i]).dot(end[j] - beg[j]) <= 0):
                continue

            # It also has to begin where the meteor was at that time
            moved = np.degrees(np.arccos(np.clip([beg[j].dot(end[j]), end[j].dot(beg[i])], -1, 1)))
            expected = moved[0]*max(gap[j], 0)/max(86400*(jd_end[j] - jd_beg[j]), 0.04)
            if abs(moved[1] - expected) < max_offset + 0.3*expected:
                continued[i] = True
                break

    return continued


def _insideAreaLimits(meteor, radiant_azim, radiant_elev, v_init, meteor_ht, platepar, flux_config):
    """ Check that the middle of a meteor is inside the limits of the collecting area.

    The area leaves out the parts of the field of view which are close to the horizon or the radiant, or where
    the meteors move too slowly or too fast. The meteors have to be selected in the same way, otherwise they are
    counted over a different part of the sky than the one the flux is computed for.

    Arguments:
        meteor: [MeteorSingleStation object] Meteor with the apparent begin and end coordinates.
        radiant_azim: [float] Apparent radiant azimuth in degrees.
        radiant_elev: [float] Apparent radiant elevation in degrees.
        v_init: [float] Apparent speed in metres per second.
        meteor_ht: [float] Reference meteor height in metres.
        platepar: [Platepar object] Used for the location of the station.
        flux_config: [FluxConfig] Limits of the collecting area.

    Return:
        [bool] True if the meteor should be counted.
    """

    # Average the unit vectors of the begin and the end point to get the direction of the middle
    azim = np.radians([meteor.beg_azim, meteor.end_azim])
    elev = np.radians([meteor.beg_alt, meteor.end_alt])
    east = np.sum(np.cos(elev)*np.sin(azim))
    north = np.sum(np.cos(elev)*np.cos(azim))
    azim_mid = np.arctan2(east, north)
    elev_mid = np.arctan2(np.sum(np.sin(elev)), np.hypot(east, north))

    if np.degrees(elev_mid) <= flux_config.elev_limit:
        return False

    # Compute the angular speed in the same way as for the blocks, from the shower and not from the noisy
    #   measured positions
    rad_dist = angularSeparation(np.radians(radiant_azim), np.radians(radiant_elev), azim_mid, elev_mid)
    distance = AEH2Range(np.degrees(azim_mid), np.degrees(elev_mid), meteor_ht, platepar.lat, platepar.lon, \
        platepar.elev)
    ang_vel = v_init*np.sin(rad_dist)/distance

    return bool((np.degrees(rad_dist) >= flux_config.rad_dist_min)
        and (flux_config.ang_vel_min <= np.degrees(ang_vel) <= flux_config.ang_vel_max))


def computeFlux(config, dir_path, ftpdetectinfo_path, shower_code, dt_beg, dt_end, mass_index, \
    binduration=None, binmeteors=None, timebin_intdt=0.25, ref_height=None, ht_std_percent=5.0, mask=None, \
    show_plots=True, show_mags=False, save_plots=False, confidence_interval=0.95, default_fwhm=None, \
    forced_bins=None, compute_single=True, metadata_dir=None, verbose=False, cache_path=None,
    block_geometry=False):
    """Compute flux using measurements in the given FTPdetectinfo file.

    Arguments:
        config: [Config instance]
        dir_path: [str] Path to the working directory.
        ftpdetectinfo_path: [str] Path to a FTPdetectinfo file.
        shower_code: [str or Shower object] IAU shower code (e.g. ETA, PER, SDA), or an instance of the Shower
            class.
        dt_beg: [Datetime] Datetime object of the observation beginning.
        dt_end: [Datetime] Datetime object of the observation end.
        mass_index: [float] Cumulative mass index of the shower.

    Keyword arguments:
        binduration: [float] Time in hours for each bin
        binmeteors: [int] Number of meteors to have in each bin (cannot have both this and binduration).
            If set to -1, determine the number of bins by using the Rice rule.
        timebin_intdt: [float] Time step for computing the integrated collection area in hours. 15 minutes by
            default. If smaller than that, only one collection are will be computed.
        ref_height: [float] Manually defined reference height in km. If not given, the height model will be 
            used.
        ht_std_percent: [float] Meteor height standard deviation in percent.
        mask: [Mask object] Mask object, None by default.
        show_plots: [bool] Show flux plots. True by default.
        show_mags: [bool] Show the magnitude distribution plot on the screen. False by default.
        save_plots: [bool] Save the plots to disk. False by default.
        confidence_interval: [float] Confidence interval for error estimation using Poisson statistics.
            0.95 by default (95% CI).
        default_fwhm: [float] If calstars file doesn't contain fwhm data, a value can be inputted for
            what they can be defaulted to (actual fwhm values are always prioritized)
        forced_bins: [tuple] sol_bins, binduration
            - bin_time: [list] Datetime objects corresponding to each bin.
            - sol_bins: [list] List of sol corresponding the bins. These values must NOT wrap around
            If this is given, meteor detections will be put in bins given by the sol_bins, where each bin
            is 5ish minutes long. sol_bins also shouldn't wrap around once it hits 360.
            The extra parameter, bin_information, will be returned when this parameter is given. These bins
            are independent of the binduration and binmeteors parameters
        compute_single: [bool] Only considered if forced bins are given. If False, single station flux will
            not be computed. True by default.
        cache_path: [str] Optional local SQLite file for decoded fixed-bin tables.
        metadata_dir: [str] A separate directory for flux metadata. If not given, the data directory will be
            used.
        verbose: [bool] Print additional debug information. False by default.
        block_geometry: [bool] Use local range and trailing losses. Append a reference magnitude
            vector to the fixed bin information and keep the output tables in their own folder.

    Return:
        [tuple] sol_data, flux_lm_6_5_data, flux_lm_6_5_ci_lower_data, flux_lm_6_5_ci_upper_data, bin_information
            - sol_data: [list] Array of solar longitudes (in degrees) of time bins.
            - flux_lm6_5_data: [list] Array of meteoroid flux at the limiting magnitude of +6.5 in
                meteors/1000km^2/h.
            - flux_lm_6_5_ci_lower_data: [list] Flux, lower bound confidence interval.
            - flux_lm_6_5_ci_upper_data: [list] Flux, upper bound confidence interval.
            - meteor_num_data: [list] Number of meteors in every bin.
            - bin_information: [tuple] (only if forced_bins is given) meteors, collecting_area, collection_time
                - meteors: [list] Number of meteors in bin (given by forced_bins)
                - collecting_area: [list] Effective collecting area for a bin
                - collection_time: [list] Time which meteors can be present (only changes when the
                    bin encapsulates the beginning or end time) in hours

    """

    # If the metadata directory is not given, use the data directory
    if metadata_dir is None:
        metadata_dir = dir_path

    else:

        # Make open the metadata directory and create it if it doesn't exist
        metadata_dir = createMetadataDir(dir_path, metadata_dir)

    # Init the flux configuration
    flux_config = FluxConfig()
    flux_config.block_geometry = block_geometry
    flux_config.min_patch_intensity_multiplier = findIntensityFilterMultiplier(config, ftpdetectinfo_path)

    # If the default FWHM is not given, use the value from the config file
    if default_fwhm is None:
        default_fwhm = flux_config.default_fwhm


    # Extract the shower code if the Shower object was given
    shower = shower_code
    if not isinstance(shower_code, str):
        shower_code = shower_code.name

    # Otherwise, get the shower object. The meteors are assigned with the flux list, so the collecting area needs the
    #   same radiant and speed, also when a mass index is given.
    else:   

        shower = loadShower(config, shower_code, mass_index, force_flux_list=True)


    # If the mass index is not given, read if from the default list
    if mass_index is None:
        if hasattr(shower, "mass_index"):
            mass_index = shower.mass_index
        else:
            log.warning("The mass index not given, or the shower is not in the flux list at {:s}!".format(\
                os.path.join(config.shower_path, config.shower_file_name)))
            log.warning("Please specify a mass index manually.")
            return None


    ref_height = _referenceHeight(ref_height)
    if ref_height is not None:
        log.info("Using a manually specified reference height: {:.2f} km".format(ref_height))


    # Keep existing ECSV and SQLite products isolated from the opt-in response.
    if block_geometry:
        metadata_dir = os.path.join(metadata_dir, _blockDirectory(mass_index, ref_height,
            ht_std_percent, default_fwhm, forced_bins, flux_config))
        mkdirP(metadata_dir)

    ### Generate 5 minute bins ###
    loaded_forced_bins = False
    if forced_bins:

        bin_datetime_all, sol_bins_all = forced_bins
        sol_bins_all = np.array(sol_bins_all)
        starting_sol = unwrapSol(jd2SolLonSteyaert(datetime2JD(dt_beg)), sol_bins_all[0], sol_bins_all[-1])
        ending_sol = unwrapSol(jd2SolLonSteyaert(datetime2JD(dt_end)), sol_bins_all[0], sol_bins_all[-1])

        # Make a name for the forced bins file
        forced_bins_ecsv_file_name = generateFluxFixedBinsName(config.stationID, shower_code, mass_index, \
            starting_sol, ending_sol)

        log.info("Forced bins file: {}".format(forced_bins_ecsv_file_name))

        # The calculation grid may extend past 2*pi. Keep the historical cache names above.
        if starting_sol < sol_bins_all[0] - np.pi:
            starting_sol += 2*np.pi
        if ending_sol < sol_bins_all[0] - np.pi:
            ending_sol += 2*np.pi

        # Load previous computed bins, if available
        if os.path.exists(os.path.join(metadata_dir, forced_bins_ecsv_file_name)):

            # Load previously computed collection areas and flux metadata
            saved = loadForcedBinFluxData(metadata_dir, forced_bins_ecsv_file_name, cache_path)
            if len(saved) != 10 + int(block_geometry):
                raise ValueError("Incompatible flux geometry in " + forced_bins_ecsv_file_name)
            forced_reference = saved[10:]
            (
                sol_bins, dt_bins,
                forced_bins_meteor_num, forced_bins_area, forced_bins_time,
                forced_bins_lm_m, 
                forced_radiant_elev, forced_radiant_dist,
                forced_ang_vel, forced_v_init
                ) = saved[:10]

            log.info("    ... loaded!")

            # Skips area calculation
            loaded_forced_bins = True  

        # Compute bins
        else:

            # Filtering sol bins so that bin edges contain just starting_sol and ending_sol
            bin_filter_min = np.searchsorted(sol_bins_all, starting_sol, side='right') - 1 
            bin_filter_max = np.searchsorted(sol_bins_all, ending_sol, side='left') + 1
            sol_bins = sol_bins_all[bin_filter_min:bin_filter_max]

            # Also filter the datetime bins
            dt_bins = bin_datetime_all[bin_filter_min:bin_filter_max]


            forced_bin_meteor_information = [[[], []] for _ in sol_bins[:-1]]

            # Compute datetime intervals of forced bins
            forced_bin_intervals = [
                [dt_bins[i], dt_bins[i + 1]] for i in range(len(dt_bins) - 1)
            ]

            # Change the begin and end times of the fixed intervals to correspond to the observing period 
            #   range
            if len(forced_bin_intervals):
                forced_bin_intervals[0][0] = dt_beg
                forced_bin_intervals[-1][-1] = dt_end

            # Use the same clipped UTC durations here and in the saved table.
            forced_bins_time = np.array([(end - start).total_seconds()/3600
                                         for start, end in forced_bin_intervals])



    # Make the name for the flux file
    sol_beg = jd2SolLonSteyaert(datetime2JD(dt_beg))
    sol_end = jd2SolLonSteyaert(datetime2JD(dt_end))
    flux_ecsv_file_name = generateFluxECSVName(config.stationID, shower_code, mass_index, sol_beg, sol_end)

    log.info("Flux ECSV file: {}".format(flux_ecsv_file_name))

    # If the flux file was already computed and the plots won't be shown, load the flux file from disk
    loaded_flux_computations = False
    sol_data = []
    flux_lm_6_5_data = []
    flux_lm_6_5_ci_lower_data = []
    flux_lm_6_5_ci_upper_data = []
    meteor_num_data = []
    population_index = calculatePopulationIndex(mass_index)
    if os.path.isfile(os.path.join(metadata_dir, flux_ecsv_file_name)) and not (show_plots or save_plots):
        
        sol_data, flux_lm_6_5_data, flux_lm_6_5_ci_lower_data, flux_lm_6_5_ci_upper_data, meteor_num_data, \
            population_index = loadFluxData(metadata_dir, flux_ecsv_file_name)

        log.info("   ... loaded!")

        loaded_flux_computations = True


    # An empty fixed table may describe an earlier rejection. Do not overwrite a valid single
    #   station measurement or create a persistent empty result for a grid error.
    if forced_bins and len(sol_bins) < 2:
        if not loaded_forced_bins:
            log.warning("Fixed grid does not cover the observing interval")
        return None

    # Compute the flux
    if (compute_single and not loaded_flux_computations) or (forced_bins and not loaded_forced_bins):

        # Get a list of files in the night folder
        file_list = sorted(os.listdir(dir_path))

        # Load meteor data from the FTPdetectinfo file
        meteor_data = readFTPdetectinfo(*os.path.split(ftpdetectinfo_path))

        if not len(meteor_data):
            log.warning("No meteors in the FTPdetectinfo file!")
            return None

        platepar = Platepar.findBestPlatepar(config, dir_path)

        if platepar is None:
            log.warning("No platepar file available!")
            return None

        recalibrated_platepars = loadRecalibratedPlatepar(dir_path, config, file_list, type='meteor')
        recalibrated_flux_platepars = loadRecalibratedPlatepar(dir_path, config, file_list, type='flux')

        if not recalibrated_platepars:
            log.info("Recalibrated platepar file not available!")
            log.info("Recalibrating...")
            recalibrated_platepars = applyRecalibrate(ftpdetectinfo_path, config)

        if not _BinCalibration._zeroPoints(recalibrated_platepars):
            log.warning("No calibrated meteor photometry available in {}".format(dir_path))
            return None

        # Compute nightly mean of the photometric zero point
        mag_lev_nightly_mean = np.mean(
            [recalibrated_platepars[ff_name].mag_lev for ff_name in recalibrated_platepars]
        )

        # Locate and load the mask file
        mask = getMaskFile(dir_path, config, file_list=file_list, default_as_backup=True)

        # If the resolution of the loaded mask doesn't match the resolution in the platepar, reset the mask
        if mask is not None:
            mask.checkMask(platepar.X_res, platepar.Y_res)

        # Compute the population index using the classical equation
        # Found to be more consistent when comparing fluxes
        population_index = calculatePopulationIndex(mass_index)

        ### SENSOR CHARACTERIZATION ###
        # Computes FWHM of stars and noise profile of the sensor
        sensor_data = getSensorCharacterization(dir_path, config, flux_config, meteor_data, \
            default_fwhm=default_fwhm)

        if not sensor_data or not any(np.isfinite(row[0]) and row[0] > 0 for row in sensor_data.values()):
            log.warning("No valid stellar widths available in {}".format(dir_path))
            return None

        # # Compute the nightly mean FWHM
        # fwhm_nightly_mean = np.mean([sensor_data[key][0] for key in sensor_data])

        ### ###


        ### Associate showers and check if there are too many sporadics, i.e. false positives ###

        # Associate all showers
        log.info("Checking the number of sporadics...")
        associations_check, _ = showerAssociation(config, [ftpdetectinfo_path], \
            show_plot=False, save_plot=False, plot_activity=False, flux_showers=True, target_shower=shower)

        # Keep track of the actual shower members
        associations = {}

        # Go though all associations and separate target shower members from sporadics
        sporadic_count = 0
        for key in associations_check:
            meteor_check, shower_check = associations_check[key]

            # Check that the meteor is in the time bin
            meteor_date = jd2Date(meteor_check.jdt_ref, dt_obj=True)
            if dt_beg < meteor_date < dt_end:

                # Count the sporadics (they don't have the shower object)
                if shower_check is None:    
                    sporadic_count += 1

                # Keep track of the target shower members
                elif shower_check.name == shower_code:
                    associations[key] = associations_check[key]


        # Compute the number of sporadics per hour
        sporadics_per_hr = sporadic_count/((dt_end - dt_beg).total_seconds()/3600)


        # Skip the data if there are too many sporadics
        if sporadics_per_hr >= flux_config.max_sporadics_per_hr:

            log.warning("   ... too many sporadics per hour: {:.1f} >= {:d} Skipping this data directory!".format( \
                sporadics_per_hr, flux_config.max_sporadics_per_hr))

            # Save empty tables so this is not attempted again
            saveEmptyECSVTable(os.path.join(metadata_dir, flux_ecsv_file_name), shower_code, mass_index, \
                flux_config, confidence_interval, fixed_bins=False)

            if forced_bins:
                saveEmptyECSVTable(os.path.join(metadata_dir, forced_bins_ecsv_file_name), shower_code, \
                    mass_index, flux_config, confidence_interval, fixed_bins=True)

            return None

        ### ###


        # Remove all meteors which begin below the limit height. The per-block geometry selects the meteors by
        #   their middle instead, together with the other limits of the area.
        filtered_associations = {}
        for key in associations:
            meteor, _ = associations[key]

            if block_geometry or (meteor.beg_alt > flux_config.elev_limit):
                filtered_associations[key] = associations[key]

        associations = filtered_associations


        # Count a meteor only once if it was detected in two parts, e.g. at the end of one FF file and at the
        #   beginning of the next one
        if associations:
            keys = list(associations)
            meteors = [associations[key][0] for key in keys]
            continued = findContinuedMeteors([m.jd_array[0] for m in meteors], [m.jd_array[-1] for m in meteors],
                [m.beg_azim for m in meteors], [m.beg_alt for m in meteors], [m.end_azim for m in meteors],
                [m.end_alt for m in meteors])
            associations = {key: associations[key] for key, second in zip(keys, continued) if not second}

            if np.any(continued):
                log.info("Meteors detected in two parts and only counted once: {:d}".format(np.sum(continued)))


        ### Go through all time bins within the observation period ###

        bin_meteor_information = []  # [[[meteor, ...], [meteor.ff_name, ...]], ...]
        bin_intervals = []  # [(start_time, end_time), ...]
        num_meteors = 0


        # Automatically determine the number of meteors in the bin, if it's not given
        if binmeteors is None:

            if len(associations) > 0:

                binmeteors = len(associations)/np.ceil(np.sqrt(len(associations)))

            else:
                binmeteors = 5

            # Use a minimum of 5 meteors per bin
            if binmeteors < 5:
                binmeteors = 5


        # If using fixed bins in time, generate them
        if binduration is not None:

            curr_bin_start = dt_beg
            dt = datetime.timedelta(hours=(binduration/flux_config.sub_time_bins))
            if dt <= datetime.timedelta(0):
                raise ValueError("Bin duration must give a positive time step")

            while curr_bin_start < dt_end:

                bin_intervals.append(
                    (curr_bin_start, min(curr_bin_start + flux_config.sub_time_bins*dt, dt_end))
                )

                bin_meteor_information.append([[], []])

                curr_bin_start += dt


        # Compute the mean meteor height
        if ref_height is None:

            meteor_ht_beg = heightModel(1000*shower.vg, ht_type='beg')
            meteor_ht_end = heightModel(1000*shower.vg, ht_type='end')
            meteor_ht = (meteor_ht_beg + meteor_ht_end)/2

        else:
            meteor_ht = 1000*ref_height

        # The earlier geometry computes the collecting area at the height of the velocity model, also if a height is
        #   given
        area_height = ref_height if block_geometry else None


        ### Sort meteors into bins ###

        for meteor, _ in associations.values():
            meteor_date = jd2Date(meteor.jdt_ref, dt_obj=True)

            # Skip meteors which are outside of the bin
            if (meteor_date < dt_beg) or (meteor_date > dt_end):
                continue

            # Get the apparent radiant at the time of the meteor
            ra, dec, v_init = shower.computeApparentRadiant(platepar.lat, platepar.lon, meteor.jdt_ref, \
                meteor_fixed_ht=meteor_ht)
            radiant_azim, radiant_elev = trueRaDec2ApparentAltAz(ra, dec, meteor.jdt_ref, platepar.lat, \
                platepar.lon, refraction=False)

            # Count the meteors over the same part of the sky as the collecting area
            if block_geometry:
                counted = _insideAreaLimits(meteor, radiant_azim, radiant_elev, v_init, meteor_ht, platepar, \
                    flux_config)

            # The earlier geometry only filters out the meteors which end too close to the radiant
            else:
                counted = np.degrees(angularSeparation(np.radians(radiant_azim), np.radians(radiant_elev), \
                    np.radians(meteor.end_azim), np.radians(meteor.end_alt))) >= flux_config.rad_dist_min

            if not counted:
                continue

            num_meteors += 1

            if forced_bins and not loaded_forced_bins:

                sol = unwrapSol(jd2SolLonSteyaert(meteor.jdt_ref), sol_bins[0], sol_bins[-1])
                if sol < sol_bins[0] - np.pi:
                    sol += 2*np.pi
                indx = min(np.searchsorted(sol_bins, sol, side='right') - 1, len(sol_bins) - 2)
                forced_bin_meteor_information[indx][0].append(meteor)
                forced_bin_meteor_information[indx][1].append(meteor.ff_name)

            
            # Sort meteors into bins by bin duration
            if binduration is not None:

                for i in _durationBinIndices(meteor_date, dt_beg, dt, flux_config.sub_time_bins):
                    bin_meteor_information[i][0].append(meteor)
                    bin_meteor_information[i][1].append(meteor.ff_name)

            # Sort meteors into bins by meteor count
            else: 
                if ((num_meteors - 1)*flux_config.sub_time_bins)%binmeteors < flux_config.sub_time_bins:
                    for i in range(min(flux_config.sub_time_bins - 1, len(bin_meteor_information))):
                        bin_meteor_information[-i - 1][0].append(meteor)
                        bin_meteor_information[-i - 1][1].append(meteor.ff_name)

                    bin_meteor_information.append([[meteor], [meteor.ff_name]])

                    if len(bin_intervals) < flux_config.sub_time_bins:
                        bin_intervals.append([dt_beg])
                    else:
                        bin_intervals[-flux_config.sub_time_bins].append(meteor_date)
                        bin_intervals.append([meteor_date])

                else:
                    for i in range(min(flux_config.sub_time_bins, len(bin_meteor_information))):
                        bin_meteor_information[-i - 1][0].append(meteor)
                        bin_meteor_information[-i - 1][1].append(meteor.ff_name)


        # Closing off all bin intervals
        if binmeteors is not None:
            for _bin in bin_intervals[-flux_config.sub_time_bins :]:
                if len(_bin) == 1:
                    _bin.append(dt_end)

        ### ###


        

        # Print the list of used meteors
        peak_mags = []
        for meteor, _ in associations.values():

            # Compute peak magnitude
            peak_mag = np.min(meteor.mag_array)
            peak_mags.append(peak_mag)
            log.info("{:.6f}, {:3s}, {:+.2f}".format(meteor.jdt_ref, shower_code, peak_mag))



        ### COMPUTE COLLECTION AREAS ###

        col_areas_ht, col_area_100km_raw = getCollectingArea(dir_path, config, flux_config, platepar, mask)

        # Compute the pointing of the middle of the FOV
        _, ra_mid, dec_mid, _ = xyToRaDecPP(
            [jd2Date(J2000_JD.days)],
            [platepar.X_res/2],
            [platepar.Y_res/2],
            [1],
            platepar,
            extinction_correction=False,
        )
        azim_mid, elev_mid = raDec2AltAz(ra_mid[0], dec_mid[0], J2000_JD.days, platepar.lat, platepar.lon)

        # Compute the range to the middle point at the meteor layer
        r_mid, _, _, _ = xyHt2Geo(
            platepar,
            platepar.X_res/2,
            platepar.Y_res/2,
            meteor_ht,
            indicate_limit=True,
            elev_limit=flux_config.elev_limit,
        )

        log.info("Range to the meteor layer in the middle of the image: {:.2f} km".format(r_mid/1000))



        # Compute the average angular velocity to which the flux variation through the night will be normalized
        #   The ang vel is of the middle of the FOV in the middle of observations

        # Middle Julian date of the night
        jd_night_mid = (datetime2JD(dt_beg) + datetime2JD(dt_end))/2

        # Compute the apparent radiant
        ra, dec, v_init = shower.computeApparentRadiant(platepar.lat, platepar.lon, jd_night_mid, \
            meteor_fixed_ht=meteor_ht)

        # Compute the radiant elevation (the radiant is J2000)
        radiant_azim, radiant_elev = trueRaDec2ApparentAltAz(ra, dec, jd_night_mid, platepar.lat, platepar.lon, \
            refraction=False)

        # Compute the average limiting magnitude to which all flux will be normalized

        # Compute the theoretical stellar limiting magnitude using an empirical model (nightly average)
        lm_s_nightly_mean = stellarLMModel(mag_lev_nightly_mean)

        # A meteor needs to be visible on at least 4 frames, thus it needs to have at least 4x the mass to produce
        #   that amount of light. 1 magnitude difference scales as -0.4 of log of mass, thus:
        # frame_min_loss = np.log10(config.line_minimum_frame_range_det)/(-0.4)

        # However this makes the flux too high and is not consistent with other measurements (that doesn't make
        #   those other measurements correct, something to be investigated...)
        frame_min_loss = 0.0 
        lm_s_nightly_mean += frame_min_loss


        # # Compute the nightly mean apparent meteor magnitude
        # lm_m_nightly_mean = (lm_s_nightly_mean - 5*np.log10(r_mid/1e5) - 2.5*np.log10(np.degrees(
        #             platepar.F_scale*v_init*np.sin(rad_dist_night_mid)
        #            /(config.fps*r_mid*fwhm_nightly_mean)
        #         ))
        #     )

        log.info("Average stellar LM during the night: {:+.2f}".format(lm_s_nightly_mean))


        ##### Apply time-dependent corrections #####



        # If there are no shower association, don't compute single-station flux
        if not associations:
            log.info("No meteors associated with the shower!")

            # Save empty flux files
            saveEmptyECSVTable(os.path.join(metadata_dir, flux_ecsv_file_name), shower_code, mass_index, 
                flux_config, confidence_interval, fixed_bins=False)


        elif (not forced_bins and not loaded_flux_computations) or (forced_bins and compute_single):

            # Apply corrections and compute the flux
            (   
                flux_table,
                sol_data,
                flux_lm_6_5_data,
                flux_lm_6_5_ci_lower_data,
                flux_lm_6_5_ci_upper_data,
                meteor_num_data,
                effective_collection_area_data,
                tap_data,
                bin_hour_data,
                radiant_elev_data,
                radiant_dist_mid_data,
                ang_vel_mid_data,
                v_init_data,
                lm_s_data,
                lm_m_data,
                sensitivity_corr_data,
                range_corr_data,
                radiant_elev_corr_data,
                ang_vel_corr_data,
                total_corr_data,
                col_area_meteor_ht_raw,
                mag_median_data,
                mag_90_perc_data,
            ) = computeFluxCorrectionsOnBins(
                bin_meteor_information,
                bin_intervals,
                mass_index,
                population_index,
                shower,
                ht_std_percent,
                flux_config,
                config,
                col_areas_ht,
                v_init,
                azim_mid,
                elev_mid,
                r_mid,
                recalibrated_platepars,
                recalibrated_flux_platepars,
                platepar,
                frame_min_loss,
                sensor_data,
                ref_height=area_height,
                confidence_interval=confidence_interval,
                binduration=binduration,
                verbose=verbose
            )


            # Save ECSV with flux measurements
            flux_table.table.meta['fixed_bins'] = False
            flux_table.table.meta['sol_range'] = [np.degrees(sol_beg), np.degrees(sol_end)]
            flux_table.table.meta['time_range'] = [dt_beg, dt_end]


            # Save the flux table to disk
            flux_table.saveECSV(os.path.join(metadata_dir, flux_ecsv_file_name))


    # # Compute ZHR (Rentdel & Koschak, 1990 paper 2 method)
    # zhr_data = (np.array(flux_lm_6_5_data)/1000)*37200/((13.1*population_index - 16.5)*(population_index - 1.3)**0.748)

    if forced_bins:

        if not loaded_forced_bins:

            log.info("Calculating fixed bins...")

            (
                forced_flux_table,
                forced_sol_data,
                _,
                _,
                _,
                forced_bins_meteor_num,
                forced_bins_area,
                _,
                _,
                forced_radiant_elev,
                forced_radiant_dist,
                forced_ang_vel,
                forced_v_init,
                _,
                forced_bins_lm_m,
                _,
                _,
                _,
                _,
                _,
                _,
                _,
                _,
            ) = computeFluxCorrectionsOnBins(
                forced_bin_meteor_information,
                forced_bin_intervals,
                mass_index,
                population_index,
                shower,
                ht_std_percent,
                flux_config,
                config,
                col_areas_ht,
                v_init,
                azim_mid,
                elev_mid,
                r_mid,
                recalibrated_platepars,
                recalibrated_flux_platepars,
                platepar,
                frame_min_loss,
                sensor_data,
                ref_height=area_height,
                confidence_interval=confidence_interval,
                fixed_bins=True,
                verbose=verbose
            )
            
            log.info('Finished computing collecting areas for fixed bins')


            # Add the range of solar longitudes to the ECSV table
            sol_beg = np.degrees(sol_bins[0])
            sol_end = np.degrees(sol_bins[-1])
            forced_flux_table.table.meta['sol_range'] = [sol_beg, sol_end]
            forced_flux_table.table.meta['time_range'] = [dt_beg, dt_end]
            forced_flux_table.table.meta['fixed_bins'] = True

            # Override the original range of the solar longitudes (exclude the final bin)
            forced_flux_table.sol_lon_data = np.degrees(np.array(sol_bins[:-1]))

            # Save the fixed bin as an ECSV table
            forced_flux_table.saveECSV(os.path.join(metadata_dir, forced_bins_ecsv_file_name))
            forced_reference = (forced_flux_table.reference_mag_data,) if block_geometry else ()

            # Strip NaN values from the flux table to make it smaller
            forced_flux_table.stripNans()



        # Scale the collecting area to +6.5M
        forced_bins_area = np.array(
            [
                area/population_index**(6.5 - lm) if lm is not None and not np.isnan(lm) else 0
                for area, lm in zip(forced_bins_area, forced_bins_lm_m)
            ]
        )

    #######################################


    if (show_plots or save_plots) and len(sol_data):


        # Print the results
        log.info("Solar longitude, Flux at LM +6.5:")
        for sol, flux_lm_6_5 in zip(sol_data, flux_lm_6_5_data):
            log.info("{:9.5f}, {:8.4f}".format(sol, flux_lm_6_5))



        if show_mags and (show_plots or save_plots):

            # Normalize the observed peak meteor magnitudes to remove the LM observational bias
            lm_m_mean = np.mean(lm_m_data)


            corrected_peak_mags = []
            for meteor, _ in associations.values():

                # Compute peak magnitude
                peak_mag = np.min(meteor.mag_array)


                # Get the closest meteor LM measurement
                meteor_sol = jd2SolLonSteyaert(meteor.jdt_ref)
                closest_lm_m = lm_m_data[np.argmin(np.abs(sol_data - meteor_sol))]

                # Compute the corrected peak magnitude
                corr_peak_mag = peak_mag + (lm_m_mean - closest_lm_m)

                corrected_peak_mags.append(corr_peak_mag)

            

            # Plot a histogram of peak magnitudes
            nums, mag_bins, _ = plt.hist(corrected_peak_mags, cumulative=True, log=True, \
                bins=len(corrected_peak_mags), density=True, color='0.5')

            # Constrain the intercept so that it matches the median magnitude
            median_mag = np.median(corrected_peak_mags)

            # Find the bin closest to the median magnitude
            median_bin = np.argmin(np.abs(mag_bins - median_mag))
            median_mag_bin = mag_bins[median_bin]
            median_value = nums[median_bin]

            # Plot population index
            #r_intercept = -0.7
            r_intercept = np.log10(median_value) - np.log10(population_index)*median_mag_bin
            x_arr = np.linspace(np.min(corrected_peak_mags), np.percentile(corrected_peak_mags, 90))
            plt.plot(x_arr, 10**(np.log10(population_index)*x_arr + r_intercept), \
                label="r = {:.2f}".format(population_index), color='k')

            # Only show the portion between the edge percentiles
            plt.xlim(np.percentile(corrected_peak_mags, 10) - 1, np.percentile(corrected_peak_mags, 90) + 1)

            plt.title("{:s}, {:s}".format(config.stationID, shower_code))

            plt.legend()

            plt.xlabel("Magnitude")
            plt.ylabel("Density")


            if save_plots:

                sol_beg = jd2SolLonSteyaert(datetime2JD(dt_beg))
                sol_end = jd2SolLonSteyaert(datetime2JD(dt_end))

                plt.savefig(os.path.join(metadata_dir, generateFluxPlotName(config.stationID, shower_code, \
                    mass_index, sol_beg, sol_end, label="mag")), dpi=150)

            if show_plots:
                plt.show()
            else:
                plt.clf()
                plt.close()




        # # Plot how the derived values change throughout the night
        # fig, axes = plt.subplots(nrows=4, ncols=2, figsize=(10, 8))
        # ((ax_met, ax_lm), (ax_rad, ax_corrs), (ax_ang_vel, ax_col_area), (ax_mag, ax_flux)) = axes

        # # Set up shared axes (all except the magnitude plot)
        # sharex_list = [ax_met, ax_lm, ax_rad, ax_corrs, ax_ang_vel, ax_col_area, ax_flux]
        # sharex_list[0].get_shared_x_axes().join(*sharex_list)

        # Plot how the derived values change throughout the night
        fig, axes = plt.subplots(nrows=3, ncols=2, figsize=(10, 8), sharex=True)
        ((ax_rad, ax_col_area), (ax_ang_vel, ax_met), (ax_corrs, ax_flux)) = axes


        fig.suptitle("{:s}, s = {:.2f}, r = {:.2f}, $\\gamma = {:.2f}$".format(shower_code, mass_index, \
            population_index, flux_config.zenithExponent(population_index)))



        # Plot the radiant elevation and distance
        ax_rad.plot(sol_data, radiant_elev_data, label="Radiant elevation", color="#E69F00", linestyle='solid')
        ax_rad.plot(sol_data, radiant_dist_mid_data, label="Radiant distance", color="#56B4E9", linestyle='dashed')
        ax_rad.legend()
        ax_rad_ymin, ax_rad_ymax = ax_rad.get_ylim()
        if ax_rad_ymax < 90: ax_rad_ymax = 90
        ax_rad.set_ylim(0, ax_rad_ymax)
        ax_rad.set_ylabel("Angle (deg)")



        # Plot angular velocity
        ax_ang_vel.plot(sol_data, ang_vel_mid_data, color="#E69F00", linestyle='dashed', label='Ang. vel.')
        ax_ang_vel.set_ylabel("Ang. vel. (deg/s)")

        # Plot the limiting magnitudes
        ax_lm = ax_ang_vel.twinx()
        ax_lm.plot(sol_data, lm_m_data, label="Meteor LM", color="#009E73", linestyle='-.')
        ax_lm.plot(sol_data, lm_s_data, label="Stellar LM", color="#56B4E9")
        #ax_lm.plot(sol_data, mag_median_data, label='Median Meteor')
        #ax_lm.plot(sol_data, mag_90_perc_data, label='90 Percentile Meteor')
        ax_lm.invert_yaxis()
        ax_lm_ymin, ax_lm_ymax = ax_lm.get_ylim()
        ax_lm.set_ylim(ax_lm_ymin + 1, ax_lm_ymax - 1)
        ax_lm.set_ylabel("Lim. mag.")
        
        # Add legends
        lines, labels = ax_ang_vel.get_legend_handles_labels()
        lines2, labels2 = ax_lm.get_legend_handles_labels()
        ax_lm.legend(lines + lines2, labels + labels2)



        # # Plot a histogram of peak magnitudes
        # nums, mag_bins, _ = ax_mag.hist(peak_mags, cumulative=True, log=True, bins=len(peak_mags), \
        #     density=True)

        # # Constrain the intercept so that it matches the median magnitude
        # median_mag = np.median(peak_mags)

        # # Find the bin closest to the median magnitude
        # median_bin = np.argmin(np.abs(mag_bins - median_mag))
        # median_mag_bin = mag_bins[median_bin]
        # median_value = nums[median_bin]

        # # Plot population index
        # #r_intercept = -0.7
        # r_intercept = np.log10(median_value) - np.log10(population_index)*median_mag_bin
        # x_arr = np.linspace(np.min(peak_mags), np.percentile(peak_mags, 90))
        # ax_mag.plot(x_arr, 10**(np.log10(population_index)*x_arr + r_intercept))

        # # Only show the portion between the edge percentiles
        # ax_mag.set_xlim(np.percentile(peak_mags, 10) - 1, np.percentile(peak_mags, 90) + 1)

        # ax_mag.set_xlabel("Magnitude")
        # ax_mag.set_ylabel("Density")




        ax_corrs.plot(sol_data, ang_vel_corr_data, label="Ang vel", color="#E69F00", linestyle="-")
        ax_corrs.plot(sol_data, radiant_elev_corr_data, label="Rad elev", color="#0072B2", linestyle=":")
        ax_corrs.plot(sol_data, sensitivity_corr_data, label="Sensitivity", color="#56B4E9", linestyle="--")
        ax_corrs.plot(sol_data, range_corr_data, label="Range", color="#009E73", linestyle="-.")
        ax_corrs.plot(sol_data, total_corr_data, label="Total (median)", color="#D55E00", linestyle="-")
        ax_corrs.set_ylabel("Corrections")
        ax_corrs_ymin, ax_corrs_ymax = ax_corrs.get_ylim()
        ax_corrs.set_ylim(0, ax_corrs_ymax)
        ax_corrs.legend()
        ax_corrs.set_xlabel("Solar longitude (deg)")
        ax_corrs.tick_params(axis='x', labelrotation=30)


        # Plot the collection area
        ax_col_area.plot(sol_data, len(sol_data)*[col_area_100km_raw/1e9], color="#E69F00", linestyle="-", \
            label="Raw at 100 km")
        ax_col_area.plot( sol_data, len(sol_data)*[col_area_meteor_ht_raw/1e9], color="#56B4E9", \
            linestyle="--", label="Raw at meteor height")
        ax_col_area.plot(sol_data, np.array(effective_collection_area_data)/1e9, label="Effective", \
            color="#D55E00", linestyle="-")

        ax_col_area.set_ylabel("Col. area (1000 km$^2$)")
        ax_col_area.legend()



        # Plot the number of meteors
        ax_met.scatter(sol_data, meteor_num_data, label="Meteors", s=10, color='k', marker='o')
        ax_met.set_ylabel("Meteors")
        ax_met_ymin, ax_met_ymax = ax_met.get_ylim()
        ax_met.set_ylim(0, ax_met_ymax*1.2)

        # Plot the time-area product
        ax_tap = ax_met.twinx()
        ax_tap.step(sol_data, tap_data, where='mid', color='0.5', label="Time-area product")
        #ax_tap.bar(sol_data, tap_data, width=np.array(bin_hour_data)/24/365.24219*360, align='center')
        ax_tap.set_ylabel("TAP (1000 km$^2$ h)")
        ax_tap_ymin, ax_tap_ymax = ax_tap.get_ylim()
        ax_tap.set_ylim(0, ax_tap_ymax*1.25)

        # Add legends
        lines, labels = ax_met.get_legend_handles_labels()
        lines2, labels2 = ax_tap.get_legend_handles_labels()
        ax_tap.legend(lines + lines2, labels + labels2, loc='lower left')



        # Plot the flux
        ax_flux.scatter(sol_data, flux_lm_6_5_data, color='k', zorder=4)
        ax_flux.errorbar(
            sol_data,
            flux_lm_6_5_data,
            color='grey',
            capsize=5,
            zorder=3,
            linestyle='none',
            yerr=[
                np.array(flux_lm_6_5_data) - np.array(flux_lm_6_5_ci_lower_data),
                np.array(flux_lm_6_5_ci_upper_data) - np.array(flux_lm_6_5_data),
            ],
        )

        ax_flux_ymin, ax_flux_ymax = ax_flux.get_ylim()
        ax_flux.set_ylim(0, ax_flux_ymax)
        ax_flux.set_ylabel("Flux (met / 1000 $\\cdot$ km$^2$ $\\cdot$ h)")
        ax_flux.set_xlabel("Solar longitude (deg)")
        ax_flux.tick_params(axis='x', labelrotation=30)

        ### Plot the ZHR on another axis ###

        if population_index > 1.3:
            # Create the right axis
            zhr_ax = ax_flux.twinx()

            # The per-block geometry measures the flux on the magnitude scale of the cameras
            fluxToZHR = calculateZHR
            if block_geometry:
                visual_offset = visualMagOffset(v_init)
                fluxToZHR = functools.partial(calculateVisualZHR, visual_offset=visual_offset)
                ax_flux.text(0.02, 0.97, "ZHR: {:s}".format(describeVisualZHR(visual_offset)), fontsize=6,
                    verticalalignment='top', transform=ax_flux.transAxes)

            # Set the same range on the Y axis
            zhr_ax.set_ylim(*fluxToZHR(np.array(ax_flux.get_ylim()), population_index))

            # Get the flux ticks and set them to the zhr axis
            flux_ticks = ax_flux.get_yticks()
            zhr_ax.set_yscale('segmented', points=fluxToZHR(flux_ticks, population_index))

            zhr_ax.set_ylabel("ZHR")

        ### ###

        # ### Add a ZHR axis ###
        # ax_flux_zhr = ax_flux.twinx()

        # # Plot ZHR to be invisible, just to align the axes
        # ax_flux_zhr.scatter(sol_data, zhr_data, alpha=1)
        # #ax_flux_zhr.set_ylim(ht_min/1000, ht_max/1000)
        # ax_flux_zhr.set_ylabel("ZHR")

        # ### ###

        plt.tight_layout()
        plt.subplots_adjust(hspace=0.05)

        if save_plots:

            sol_beg = jd2SolLonSteyaert(datetime2JD(dt_beg))
            sol_end = jd2SolLonSteyaert(datetime2JD(dt_end))

            plt.savefig(os.path.join(metadata_dir, generateFluxPlotName(config.stationID, shower_code, \
                mass_index, sol_beg, sol_end)), dpi=150)

        if show_plots:
            plt.show()
        else:
            plt.clf()
            plt.close()


    if forced_bins:
        return (
            sol_data,
            flux_lm_6_5_data,
            flux_lm_6_5_ci_lower_data,
            flux_lm_6_5_ci_upper_data,
            meteor_num_data,
            population_index,
            (sol_bins, dt_bins, forced_bins_meteor_num, forced_bins_area, forced_bins_time, \
                forced_bins_lm_m, forced_radiant_elev, forced_radiant_dist, forced_ang_vel, forced_v_init)
                + forced_reference,
        )
    return (
        sol_data,
        flux_lm_6_5_data,
        flux_lm_6_5_ci_lower_data,
        flux_lm_6_5_ci_upper_data,
        meteor_num_data,
        population_index,
    )




def prepareFluxFiles(config, dir_path, ftpdetectinfo_path, mask=None, platepar=None):
    """ Prepare files necessary for quickly computing the flux. 
    
    Arguments:
        config: [Config]
        dir_path: [str] Path to the data directory.
        ftpdetectinfo_path: [str] Path to the FTPdetectinfo file.

    Keyword arguments:
        mask: [Mask] Mask object. If None, the mask will be loaded from the file.
        platepar: [Platepar] Platepar object. If None, the platepar will be loaded from the file.

    Return:
        None

    """


    # Init the flux configuration
    flux_config = FluxConfig()


    file_list = sorted(os.listdir(dir_path))


    # Load meteor data from the FTPdetectinfo file
    meteor_data = readFTPdetectinfo(*os.path.split(ftpdetectinfo_path))


    # Load the platepar file
    if platepar is None:
        platepar = Platepar.findBestPlatepar(config, dir_path)

        if platepar is None:
            log.warning("No platepar file found in the directory or in the config dir!")
            return None

    # Locate and load the mask file
    if mask is None:
        mask = getMaskFile(dir_path, config, file_list=file_list, default_as_backup=True)

    if mask is not None:
        
        # Check that the mask has the correct resolution
        mask.checkMask(platepar.X_res, platepar.Y_res)


    # Computes FWHM of stars
    getSensorCharacterization(dir_path, config, flux_config, meteor_data, \
        default_fwhm=flux_config.default_fwhm)

    # Compute collecting areas
    getCollectingArea(dir_path, config, flux_config, platepar, mask)

    # Run cloud detection and store the appropriate files (don't finish if Python 2 is used, 
    #   just recalibrate the platepar)
    log.info("Detecting clouds...")
    time_intervals = detectClouds(config, dir_path, mask=mask, save_plots=True, show_plots=False, 
        only_recalibrate_pp=(sys.version_info[0] < 3))


    # Skip the flux part if running Python 2
    if sys.version_info[0] < 3:
        log.warning("The flux code can only run on Python 3+ !")
        return None


    ### Go through every shower that was active and prepare compute the flux ###

    # Load the list of showers used for flux computation
    flux_showers = FluxShowers(config)

    # Check for active showers in the observation periods
    for interval in time_intervals:
            
        dt_beg, dt_end = interval

        # Get a list of active showers in the time interval
        active_showers = flux_showers.activeShowers(dt_beg, dt_end)

        # Compute the flux for all active showers
        for shower in active_showers:

            # Calculate fixed 5 minute bins
            sol_bins_all, bin_datetime_list = calculateFixedBins(time_intervals, [dir_path], shower)

            # Extract datetimes of forced bins relevant for this time interval
            dt_bins = bin_datetime_list[np.argmax([year_start < dt_beg < year_end \
                for (year_start, year_end), _ in bin_datetime_list])][1]
            forced_bins = (dt_bins, sol_bins_all)


            computeFlux(config, dir_path, ftpdetectinfo_path, shower, dt_beg, dt_end, shower.mass_index, \
                ref_height=shower.ref_height, binmeteors=None, forced_bins=forced_bins, save_plots=True, \
                show_plots=False)


    ###


def fluxParser():
    """Returns arg parser for Flux.py __main__"""

    flux_parser = argparse.ArgumentParser(description="Compute single-station meteor shower flux.")

    flux_parser.add_argument(
        "ftpdetectinfo_path",
        metavar="FTPDETECTINFO_PATH",
        type=str,
        help="Path to an FTPdetectinfo file or path to folder. The directory also has to contain"
        "a platepar and mask file.",
    )


    flux_parser.add_argument(
        "shower_code", metavar="SHOWER_CODE", type=str, \
        help="IAU shower code (e.g. ETA, PER, SDA). Use 'auto' to compute the flux using the table in RMS."
    )

    flux_parser.add_argument("-s", "--massindex", metavar="MASS_INDEX", type=float, \
        help="Mass index of the shower. Only used when a specific shower is specified.")

    flux_parser.add_argument(
        "--ht",
        metavar="REFHT",
        type=float,
        help="Manually define the reference shower height (in km). If not given, the speed-dependent model will be used."
    )


    flux_parser.add_argument(
        "--timeinterval",
        nargs=2,
        metavar='INTERVAL',
        help="Time of the observation start and ending. YYYYMMDD_HHMMSS format for each",
    )

    # Decide on the binning if the flux is computed manually
    binning_group = flux_parser.add_mutually_exclusive_group(required=False)
    binning_group.add_argument(
        "--binduration", type=float, metavar='DURATION', help="Time bin width in hours."
    )
    binning_group.add_argument("--binmeteors", type=int, metavar='COUNT', help="Number of meteors per bin. Automatically determined by default.")


    flux_parser.add_argument(
        "-c",
        "--config",
        nargs=1,
        metavar="CONFIG_PATH",
        type=str,
        default='.',
        help="Path to a config file which will be used instead of the default one."
        " To load the .config file in the given data directory, write '.' (dot).",
    )
    flux_parser.add_argument(
        "--fwhm",
        metavar="DEFAULT_FWHM",
        type=float,
        help="For old datasets fwhm was not measured for CALSTARS files, in these cases, "
        "fwhm must be given (will be used only when necessary)",
    )
    flux_parser.add_argument(
        "--ratiothres",
        metavar="RATIO",
        type=float,
        default=0.5,
        help="Define a specific ratio threshold that will decide whether there are clouds. "
        "0.5 has been tested to be good and it is the default",
    )

    flux_parser.add_argument('-m', '--showmag', action="store_true", \
        help="""Show the magnitude plot.""")

    flux_parser.add_argument('--verbose', action="store_true", \
        help="""Print debug information. """)

    return flux_parser


if __name__ == "__main__":

    import RMS.ConfigReader as cr

    # COMMAND LINE ARGUMENTS
    # Init the command line arguments parser

    flux_parser = fluxParser()
    cml_args = flux_parser.parse_args()

    #########################

    ftpdetectinfo_path = cml_args.ftpdetectinfo_path
    ftpdetectinfo_path = findFTPdetectinfoFile(ftpdetectinfo_path)

    # Extract parent directory
    dir_path = os.path.dirname(ftpdetectinfo_path)

    # Load the config file
    config = cr.loadConfigFromDirectory(cml_args.config, dir_path)

    log_manager = LoggingManager()
    log_manager.initLogging(config, 'flux_')

    if not os.path.isfile(ftpdetectinfo_path):
        log.warning("The FTPdetectinfo file does not exist:", ftpdetectinfo_path)
        log.warning("Exiting...")
        sys.exit()


    # Automatically prepare the files and compute the flux
    if cml_args.shower_code.lower() == 'auto':

        log.info("Automatically computing the flux...")

        prepareFluxFiles(config, dir_path, ftpdetectinfo_path)

        sys.exit()


    # Only run in Python 3+
    if sys.version_info[0] < 3:
        log.info("The flux code can only run in Python 3+ !")
        sys.exit()


    datetime_pattern = "%Y/%m/%d %H:%M:%S"
    
    # Use manually defined time intervals
    if cml_args.timeinterval is not None:
        dt_beg = datetime.datetime.strptime(cml_args.timeinterval[0], "%Y%m%d_%H%M%S")
        dt_end = datetime.datetime.strptime(cml_args.timeinterval[1], "%Y%m%d_%H%M%S")
        time_intervals = [(dt_beg, dt_end)]

    # Automatically deterine time intervals
    else:

        time_intervals = detectClouds(config, dir_path, show_plots=True, save_plots=False, \
            ratio_threshold=cml_args.ratiothres)

        for i, interval in enumerate(time_intervals):
            log.info(
                'interval {:d}/{:d}: '.format(i + 1, len(time_intervals)),
                '({:s},{:s})'.format(interval[0].strftime(datetime_pattern), interval[1].strftime(datetime_pattern))
            )


    # Compute the flux
    for dt_beg, dt_end in time_intervals:

        log.info('Using interval: ({:s},{:s})'.format(dt_beg.strftime(datetime_pattern), \
            dt_end.strftime(datetime_pattern)))

        computeFlux(
            config,
            dir_path,
            ftpdetectinfo_path,
            cml_args.shower_code,
            dt_beg,
            dt_end,
            cml_args.massindex,
            binduration=cml_args.binduration,
            binmeteors=cml_args.binmeteors,
            ref_height=cml_args.ht,
            save_plots=True,
            show_mags=cml_args.showmag,
            default_fwhm=cml_args.fwhm,
            verbose=cml_args.verbose
        )
