""" Batch run the flux code using a flux batch file. """

from __future__ import print_function, division, absolute_import

import datetime
import functools
import os
import sys
import shlex
import sys
import collections
import copy
import configparser
import multiprocessing    

import ephem
import numpy as np
import scipy
import scipy.interpolate
import scipy.signal
import scipy.stats
import matplotlib.pyplot as plt
from cycler import cycler


from RMS.Astrometry.Conversions import datetime2JD, jd2Date
import RMS.ConfigReader as cr
from RMS.Formats.FTPdetectinfo import findFTPdetectinfoFile
from RMS.Formats.Showers import FluxShowers, loadRadiantShowers
from Utils.Flux import BLOCK_GEOMETRY, INDEX_CURVATURE, INDEX_REFERENCE_MAG, VISUAL_INDEX_RANGE, FluxConfig, \
    calculatePopulationIndex, calculateMassIndex, computeFlux, cumulativeFluxRatio, detectClouds, \
    entryAngleLoss, fluxParser, calculateFixedBins, calculateZHR, calculateVisualZHR, describeVisualZHR, \
    massVerniani, loadShower, poissonCountBounds, visualMagOffset
from Utils.FluxCameras import CAMERA_ERROR, CAMERA_SPREAD, COUNTRY_ERROR, COUNTRY_SPREAD, CameraTable, \
    calculateSeason
from Utils.FluxFitActivityCurve import MEASURED_COLOR
from Utils.FluxIndex import CameraCounts, PopulationIndex
from RMS.Routines.SolarLongitude import jd2SolLonSteyaert, solLon2jdSteyaert
from RMS.Misc import formatScientific, mkdirP, setMultiprocessingStartMethod
from RMS.QueuedPool import QueuedPool


# Errors of the flux which last for hours and are common to the cameras observing at the time, e.g. because of thin
#   clouds: standard deviation relative to the flux, and how long they last as a standard deviation in degrees of solar
#   longitude. They were measured from the scatter of the points around the smooth curves of 24 seasons. FluxCameras has
#   the errors of the single cameras and of the countries.
COMMON_ERROR = 0.07
COMMON_ERROR_DURATION = 0.07

# Countries in the Americas and in Asia and the Pacific, as the first two letters of the station codes. All others are
#   in Europe and Africa. These three parts of the world observe at different times of the day. The stations in
#   Antarctica (AQ) are south of New Zealand.
AMERICAS = 'AR BO BR CA CL CO CR EC GL MX PE PR PY US UY VE'.split()
ASIA_PACIFIC = 'AQ AU CK CN HK ID IN JP KR KZ MN MY NZ PH SG TH TJ TW UZ VN'.split()

# Column of the station tables with the elevation of the radiant: solar longitudes, times, meteors, areas, durations,
#   limiting magnitudes, radiant elevations, radiant distances, angular speeds, speeds, reference magnitudes
RADIANT_ELEVATION_COLUMN = 6

# Error of the zenith exponent, which is 1 + 1.4*log10(r) (see FluxConfig.entry_angle_loss). The exponents measured for
#   nine single showers differ from this by 0.05 on average, which is not more than their errors.
ZENITH_EXPONENT_ERROR = 0.1

# Weight of the covariance between the points and the smooth curve in the choice of its width. The expected error of the
#   curve follows from 2 (Mallows 1973), but this sometimes takes noise for changes of the activity. A value 1.4 times
#   larger prevents this (Kim & Gu 2004). In simulated seasons the curve had fewer false maxima and the same error.
SMOOTHING_PENALTY = 2.8

# The smooth curve averages the noise itself, so it goes through shorter bins than those in the graphs. With 50 meteors
#   per bin, the maximum of an outburst which lasted for an hour was in a single bin and its error was twice as large.
CURVE_BINS = {'min_meteors': 20, 'min_tap': 1, 'min_bin_duration': 0.25, 'max_bin_duration': 12}

# The activity is only drawn as a curve if the points clearly aren't constant, otherwise as their mean. This is the
#   smallest value of 2*ln(B), where B says how much more probable the points are with a curve than with a constant.
MIN_EVIDENCE = 6.0

# Map FileNotFoundError to IOError in Python 2 as it does not exist
if sys.version_info[0] < 3:
    FileNotFoundError = IOError


class StationPlotParams:
    '''Class to give plots specific appearances based on the station'''

    def __init__(self):
        self.color_dict = {}
        self.marker_dict = {}
        self.markers = ['o', 'x', '+']

        self.color_cycle = [plt.get_cmap("tab10")(i) for i in range(10)]

    def __call__(self, station):
        if station not in self.color_dict:
            # Generate a new color
            color = self.color_cycle[len(self.color_dict)%(len(self.color_cycle))]
            label = station
            marker = self.markers[(len(self.marker_dict) // 10)%(len(self.markers))]

            # Assign plot color
            self.color_dict[station] = color
            self.marker_dict[station] = marker

        else:
            color = self.color_dict[station]
            marker = self.marker_dict[station]
            # label = str(config.stationID)
            label = None

        #return {'color': color, 'marker': marker, 'label': label}

        # Don't include the station name in the legend
        return {'color': color, 'marker': marker}


class FluxBatchBinningParams(object):
    def __init__(self, min_meteors=None, min_tap=None, min_bin_duration=None, max_bin_duration=None, 
                 diurnal_correction=None, diurnal_bandwidth=None):
        """ Container for fluxBatch binning parameters. """

        if min_meteors is None:
            self.min_meteors = 50
        else:
            self.min_meteors = min_meteors

        if min_tap is None:            
            self.min_tap = 2
        else:
            self.min_tap = min_tap

        if min_bin_duration is None:        
            self.min_bin_duration = 0.5
        else:
            self.min_bin_duration = min_bin_duration

        if max_bin_duration is None:        
            self.max_bin_duration = 12
        else:
            self.max_bin_duration = max_bin_duration

        if diurnal_correction is None:
            self.diurnal_correction = False
        else:
            self.diurnal_correction = diurnal_correction

        if diurnal_bandwidth is None:
            self.diurnal_bandwidth = 0.1

        else:
            self.diurnal_bandwidth = diurnal_bandwidth



class FluxBatchResults(object):
    def __init__(self, 
        # Shower object
        shower,
        # Input parameters used to compute the flux
        ref_ht, atomic_bin_duration, ci, min_meteors, min_tap, min_bin_duration, max_bin_duration, 
        compute_single,
        # Diurnal correction parameters
        diurnal_correction, diurnal_bandwidth,
        # Solar longitude bins
        sol_bins, bin_datetime_yearly, comb_sol, comb_sol_tap_weighted, comb_sol_bins, 
        # Per fixed bin numers and TAP
        num_meteors, time_area_product,
        # Flux data products
        comb_flux_nodiurnal,
        comb_flux, comb_flux_lower, comb_flux_upper, 
        comb_flux_lm_m, comb_flux_lm_m_lower, comb_flux_lm_m_upper, 
        comb_zhr, comb_zhr_lower, comb_zhr_upper,
        # TAP-averaged parameters per bin
        comb_ta_prod, comb_num_meteors, comb_rad_elev, comb_rad_dist, comb_lm_m, comb_ang_vel,
        # Mag/mass limit information
        lm_m_mean, lm_m_to_6_5_factor, mass_lim, mass_lim_lm_m_mean,
        # Supplementary information
        v_init, summary_population_index, population_index_mean, single_fixed_bin_information,
        single_station_flux
        ):
        """ Container for results computed by the flux batch script. """

        # Shower object
        self.shower = shower

        # Input parameters used to compute the flux
        self.ref_ht = ref_ht
        self.atomic_bin_duration = atomic_bin_duration
        self.ci = ci
        self.min_meteors = min_meteors
        self.min_tap = min_tap
        self.min_bin_duration = min_bin_duration
        self.max_bin_duration = max_bin_duration
        self.compute_single = compute_single

        # Diurnal correction parameters
        self.diurnal_correction = diurnal_correction
        self.diurnal_bandwidth = diurnal_bandwidth

        # Solar longitude bins
        self.sol_bins = sol_bins
        self.bin_datetime_yearly = bin_datetime_yearly
        self.comb_sol = comb_sol
        self.comb_sol_tap_weighted = comb_sol_tap_weighted
        self.comb_sol_bins = comb_sol_bins

        # Per fixed bin numers and TAP
        self.num_meteors = num_meteors
        self.time_area_product = time_area_product
        
        # Flux data products
        self.comb_flux_nodiurnal = comb_flux_nodiurnal
        self.comb_flux = comb_flux
        self.comb_flux_lower = comb_flux_lower
        self.comb_flux_upper = comb_flux_upper
        self.comb_flux_lm_m = comb_flux_lm_m
        self.comb_flux_lm_m_lower = comb_flux_lm_m_lower 
        self.comb_flux_lm_m_upper = comb_flux_lm_m_upper
        self.comb_zhr = comb_zhr
        self.comb_zhr_lower = comb_zhr_lower
        self.comb_zhr_upper = comb_zhr_upper

        # TAP-averaged parameters per bin
        self.comb_ta_prod = comb_ta_prod
        self.comb_num_meteors = comb_num_meteors
        self.comb_rad_elev = comb_rad_elev
        self.comb_rad_dist = comb_rad_dist
        self.comb_lm_m = comb_lm_m
        self.comb_ang_vel = comb_ang_vel

        # Mag/mass limit information
        self.lm_m_mean = lm_m_mean
        self.lm_m_to_6_5_factor = lm_m_to_6_5_factor
        self.mass_lim = mass_lim
        self.mass_lim_lm_m_mean = mass_lim_lm_m_mean

        # Supplementary information
        self.v_init = v_init
        self.summary_population_index = summary_population_index
        self.population_index_mean = population_index_mean
        self.single_fixed_bin_information = single_fixed_bin_information
        self.single_station_flux = single_station_flux


    def smoothCurve(self, rate):
        """ Smooth curve through the fluxes or the ZHR, see smoothActivity. It's fitted to the shorter bins in
            curve_points and not to the combined bins, which are too long for a short outburst.

        Arguments:
            rate: [ndarray] Flux or ZHR in the combined bins.

        Return:
            [tuple] Solar longitudes, smooth rate, its standard error and the width of the smoothing. None if there
                are too few points.
        """

        # The rate is the flux at +6.5 times a factor which only changes slowly with the population index
        measured = self.comb_flux > 0
        if not np.any(measured):
            return None
        points = self.curve_points
        factor = np.interp(points['sol'], self.comb_sol_tap_weighted[measured],
            rate[measured]/self.comb_flux[measured])

        return smoothActivity(points['sol'], points['flux']*factor, points['ta_prod'], points['num_meteors'],
            count_scatter=self.count_scatter, elevation=points['rad_elev'], camera_errors=points['camera_errors'])


    def unpack(self):
        """ Return all parameters. """

        (
        # Shower object
        self.shower,
        # Solar longitude bins
        self.sol_bins, self.bin_datetime_yearly, self.comb_sol, self.comb_sol_bins, 
        # Flux data products
        self.comb_flux_nodiurnal,
        self.comb_flux, self.comb_flux_lower, self.comb_flux_upper, 
        self.comb_flux_lm_m, self.comb_flux_lm_m_lower, self.comb_flux_lm_m_upper, 
        self.comb_zhr, self.comb_zhr_lower, self.comb_zhr_upper,
        # TAP-averaged parameters per bin
        self.comb_ta_prod, self.comb_num_meteors, self.comb_rad_elev, self.comb_rad_dist, self.comb_lm_m, 
        self.comb_ang_vel,
        # Mag/mass limit information
        self.lm_m_mean, self.lm_m_to_6_5_factor, self.mass_lim, self.mass_lim_lm_m_mean,
        # Supplementary information
        self.v_init, self.summary_population_index, self.population_index_mean, 
        self.single_fixed_bin_information, self.single_station_flux,
        )




def _fixedBinSlice(sol_bins, small_sol_bins):
    """ Find the contiguous portion of the batch grid covered by one observing interval.

    Arguments:
        sol_bins: [ndarray] Batch edges in radians.
        small_sol_bins: [ndarray] Station edges in radians.

    Return:
        [slice] Indices of the covered bins in the batch.
    """

    # Both grids are in radians. Check every edge so a mismatched archive cannot silently
    #   contribute to the first bin or to a grid with a different spacing.
    edges = np.asarray(small_sol_bins)
    edges = edges + 2*np.pi*round((sol_bins[0] - edges[0])/(2*np.pi))
    i = np.searchsorted(sol_bins, edges[0] - 1e-7)
    if i + len(edges) > len(sol_bins) or not np.allclose(
            sol_bins[i:i + len(edges)], edges, rtol=0, atol=1e-7):
        raise ValueError("Station and batch solar longitude grids do not align")

    return slice(i, i + len(edges) - 1)


def addFixedBins(sol_bins, small_sol_bins, small_dt_bins, meteor_num_arr, collecting_area_arr, obs_time_arr, \
    lm_m_arr, rad_elev_arr, rad_dist_arr, ang_vel_arr, v_init_arr):
    """ Sort data into fixed bins by solar longitude. 

    For a larger array of solar longitudes sol_bins, fits parameters to an empty array of its size (minus 1)
    so that small_sol_bins agrees with sol_bins

    Assumes that for some index i, sol_bins[i:i+len(small_sol_bins)] = small_sol_bins. If this is not true,
    then the values are invalid and different small arrays should be used

    Arguments:
        sol_bins: [ndarray] Array of solar longitude bin edges. Does not wrap around
        small_sol_bins: [ndarray] Array of solar longitude bin edges which is smaller in length than
            sol_bins but can be transformed to sol_bins if shifted by a certain index. Does not wrap
            around.
        small_dt_bins: [ndarray] Datetime objects corresponding to the small_sol_bins edges. NOT USED.
        *params: [ndarray] Physical quantities such as number of meteors, collecting area.

    Return:
        [tuple] Same variables corresponding to params
            - val: [ndarray] Array of where any index that used to correspond to a sol in small_sol_bins,
                now corresponds to an index in sol_bins, padding all other values with zeros
    """

    i = _fixedBinSlice(sol_bins, small_sol_bins).start

    collecting_area_binned = np.zeros(len(sol_bins) - 1)
    collecting_area_binned[i:i + len(collecting_area_arr)] = collecting_area_arr

    # Sort observation time into bins
    obs_time_binned = np.zeros(len(sol_bins) - 1)
    obs_time_binned[i:i + len(obs_time_arr)] = obs_time_arr

    # Sort meteor limiting magnitude into bins
    lm_m_binned = np.zeros(len(sol_bins) - 1) + np.nan
    lm_m_binned[i:i + len(obs_time_arr)] = lm_m_arr

    # Sort radiant elevation into bins
    rad_elev_binned = np.zeros(len(sol_bins) - 1) + np.nan
    rad_elev_binned[i:i + len(obs_time_arr)] = rad_elev_arr

    # Sort radiant distance into bins
    rad_dist_binned = np.zeros(len(sol_bins) - 1) + np.nan
    rad_dist_binned[i:i + len(obs_time_arr)] = rad_dist_arr

    # Sort angular velocity into bins
    ang_vel_binned = np.zeros(len(sol_bins) - 1) + np.nan
    ang_vel_binned[i:i + len(obs_time_arr)] = ang_vel_arr

    # Sort initial velocity into bins
    v_init_binned = np.zeros(len(sol_bins) - 1) + np.nan
    v_init_binned[i:i + len(obs_time_arr)] = v_init_arr


    # Sort meteor numbers into bins
    meteor_num_binned = np.zeros(len(sol_bins) - 1)
    meteor_num_binned[i:i + len(meteor_num_arr)] = meteor_num_arr

    # Set the number of meteors to zero where either the time or the collecting area is also zero
    meteor_num_binned[(collecting_area_binned == 0) | (obs_time_binned == 0)] = 0

    #data_arrays = []
    # for p in params:
    #     forced_bin_param = np.zeros(len(sol_bins) - 1)
    #     forced_bin_param[i:i + len(p)] = p
    #     data_arrays.append(forced_bin_param)

    return [meteor_num_binned, collecting_area_binned, obs_time_binned, lm_m_binned, rad_elev_binned, \
        rad_dist_binned, ang_vel_binned, v_init_binned]


def _aggregateFixedBins(stations, size, grid=None, block_geometry=False):
    """ Accumulate counts and valid exposure per diagnostic on a dense or compact station grid.

    Arguments:
        stations: [iterable] Station counts, areas, durations and diagnostic columns.
        size: [int] Number of bins in the batch.

    Keyword arguments:
        grid: [ndarray] Batch edges in radians when station rows start with solar and UTC edges.
        block_geometry: [bool] Include the reference magnitude column.

    Return:
        [tuple] Counts, exposure in square metre hours, diagnostic means and their valid exposures.
    """

    counts = np.zeros(size)
    exposure = np.zeros(size)
    sums = np.zeros((6 if block_geometry else 5, size))
    weights = np.zeros_like(sums)
    for station in stations:
        # Workers can return just the short observed interval already needed for camera tallies.
        if grid is None:
            interval = slice(None)
            meteors, area, duration, *measurements = station
        else:
            edges, _, meteors, area, duration, *measurements = station
            interval = _fixedBinSlice(grid, edges)

        tap = np.asarray(area)*np.asarray(duration)
        if len(measurements) != len(sums) or tap.shape != counts[interval].shape:
            raise ValueError("Incompatible station measurements on fixed grid")
        counts[interval] += np.where(tap > 0, meteors, 0)
        exposure[interval] += tap

        # A missing speed or magnitude does not invalidate the other quantities.
        for values, total, weight in zip(measurements, sums[:, interval], weights[:, interval]):
            values = np.asarray(values, dtype=float)
            valid = np.isfinite(values) & (tap > 0)
            total[valid] += values[valid]*tap[valid]
            weight[valid] += tap[valid]

    means = np.divide(sums, weights, out=np.full_like(sums, np.nan), where=weights > 0)
    return counts, exposure, means, weights


def collectCameraCounts(stations, sol_bins):
    """ Collect the meteors and exposures of all cameras, to compare cameras which observed at the same time.

    Only cameras in the same part of the world are compared. Every part has another set of cameras and only sees some
    hours of the activity. Together they would make the index look as if it changed within a day.

    Arguments:
        stations: [list] Pairs of a station code and its table with the reference magnitude as the last column.
        sol_bins: [ndarray] Edges of all fixed bins in radians.

    Return:
        [CameraCounts]
    """

    camera_index = {}
    columns = [[] for _ in CameraCounts._fields]
    sol_bins = np.asarray(sol_bins)
    middle_sol = np.degrees(sol_bins[1:] + sol_bins[:-1])/2
    for station, (edges, times, meteors, area, duration, *diagnostics) in stations:

        exposure = np.asarray(area, dtype=float)*np.asarray(duration, dtype=float)
        reference_mag = np.asarray(diagnostics[-1], dtype=float)
        valid = (exposure > 0) & np.isfinite(reference_mag)
        if not valid.any():
            continue

        bins = _fixedBinSlice(sol_bins, edges).start + np.flatnonzero(valid)

        # All years are on the same solar longitude grid, so give every year and region its own time bins. Counting
        #   the revolutions of the Sun instead of the calendar years keeps showers around New Year together.
        country = station[:2]
        region = 1 if country in AMERICAS else 2 if country in ASIA_PACIFIC else 0
        season = 3*calculateSeason(datetime2JD(times[0]), middle_sol[bins[0]])[0] + region

        camera = camera_index.setdefault(station, len(camera_index))
        values = (middle_sol[bins], season*len(sol_bins) + bins, np.full(len(bins), camera),
            np.asarray(meteors, dtype=float)[valid], exposure[valid], reference_mag[valid], np.full(len(bins), season))
        for column, value in zip(columns, values):
            column.append(value)

    if not camera_index:
        return CameraCounts(*[np.empty(0) for _ in columns])

    counts = CameraCounts(*[np.concatenate(column) for column in columns])

    # Bins in which no camera recorded a meteor contain no information about the index
    _, group = np.unique(counts.time_bin, return_inverse=True)
    used = np.bincount(group, counts.meteors)[group] > 0

    return CameraCounts(*[column[used] for column in counts])


def calculateZenithLimit(row):
    """ Compute the limiting magnitudes of a station for the magnitudes which the meteors would have at the zenith. The
        lower the radiant, the fainter are the meteors, so only those which are brighter at the zenith are recorded.

    Arguments:
        row: [tuple] Table of the station with the reference magnitude as the last column.

    Return:
        [ndarray] Limiting magnitudes. NaN if the station didn't observe or if the radiant was below the horizon.
    """

    elevation = np.asarray(row[RADIANT_ELEVATION_COLUMN], dtype=float)

    return np.asarray(row[-1], dtype=float) - entryAngleLoss(elevation, FluxConfig())


def applyIndexCurvature(stations):
    """ Take into account in the station exposures that there are fewer bright meteors than a power law predicts.

    The stations compute the exposures at +6.5 magnitude for a power law. A camera which only records bright meteors
    has a smaller exposure than that.

    Arguments:
        stations: [list] Pairs of a station code and its table with the reference magnitude as the last column.

    Return:
        [list] Pairs of the station code and the table with changed areas.
    """

    result = []
    for station, row in stations:

        # Only the difference to the power law remains for an index of 1. It doesn't depend on the index.
        limit = calculateZenithLimit(row)
        factor = cumulativeFluxRatio(np.where(np.isfinite(limit), limit, 6.5), 1.0)

        edges, times, meteors, area, *others = row
        result.append((station, (edges, times, meteors, np.asarray(area, dtype=float)*factor, *others)))

    return result


def applyPopulationIndex(stations, sol_bins, population_index):
    """ Refer the station exposures at +6.5 magnitude to the measured population index.

    Arguments:
        stations: [list] Pairs of a station code and its table with the reference magnitude as the last column.
        sol_bins: [ndarray] Edges of all fixed bins in radians.
        population_index: [PopulationIndex] Index along the activity.

    Return:
        [list] Pairs of the station code and the table with changed areas.
    """

    sol_bins = np.asarray(sol_bins)
    log_index = population_index.logIndex(np.degrees(sol_bins[1:] + sol_bins[:-1])/2)[0]

    result = []
    for station, row in stations:

        # The reference magnitude is defined so that the exposure changes as (r/r0)**(M - 6.5)
        offset = calculateZenithLimit(row) - 6.5
        factor = np.exp(log_index[_fixedBinSlice(sol_bins, row[0])]*np.where(np.isfinite(offset), offset, 0))

        edges, times, meteors, area, *others = row
        result.append((station, (edges, times, meteors, np.asarray(area, dtype=float)*factor, *others)))

    return result


def applyCameraFactors(stations, camera_table, shower_code):
    """ Take into account in the station exposures that some cameras always record fewer or more meteors than others.

    Arguments:
        stations: [list] Pairs of a station code and its table.
        camera_table: [CameraTable] Recorded and expected numbers of meteors in all seasons.
        shower_code: [str] Code of the shower.

    Return:
        (stations, factors, uncertainties):
            stations: [list] Pairs of the station code and the table with changed areas.
            factors: [list] Factor of every table.
            uncertainties: [dict] How uncertain the factor of every station is, from 0 to 1 (unknown).
    """

    result, factors, uncertainties = [], [], {}
    for station, (edges, times, meteors, area, *others) in stations:

        season, time = calculateSeason(datetime2JD(times[0]), np.degrees(edges[0]))
        factor, uncertainty = camera_table.evaluate(station, shower_code, season, time)

        result.append((station, (edges, times, meteors, np.asarray(area, dtype=float)*factor, *others)))
        factors.append(factor)

        # With several years in one batch, use the least certain factor of the station
        uncertainties[station] = max(uncertainty, uncertainties.get(station, 0))

    return result, factors, uncertainties


def countExpectedMeteors(stations, factors, sol_bins, curve):
    """ Compare the meteors of every camera in a season with the number expected from the activity curve of all cameras.

    Arguments:
        stations: [list] Pairs of a station code and its table, with the factors of the cameras in the areas.
        factors: [list] Factor of every table.
        sol_bins: [ndarray] Edges of all fixed bins in radians.
        curve: [tuple] Smooth flux of all cameras from FluxBatchResults.smoothCurve.

    Return:
        (season, counts):
            season: [int] Season, see calculateSeason.
            counts: [dict] Mean time in years, recorded and expected number of meteors of every station. The expected
                number doesn't contain the factor.
        None if there is no curve or if the stations observed in several years, because the activity isn't the same
        every year.
    """

    if (curve is None) or not len(stations):
        return None

    curve_sol, smooth_flux = curve[:2]
    middle_sol = np.degrees(np.asarray(sol_bins)[1:] + np.asarray(sol_bins)[:-1])/2

    seasons, sums = set(), {}
    for (station, (edges, times, meteors, area, duration, *_)), factor in zip(stations, factors):

        season, time = calculateSeason(datetime2JD(times[0]), np.degrees(edges[0]))
        seasons.add(season)

        # Expected number of meteors in every bin. Bins without a curve are left out.
        flux = np.interp(middle_sol[_fixedBinSlice(sol_bins, edges)], curve_sol, smooth_flux, left=np.nan,
            right=np.nan)
        expected = flux*np.asarray(area, dtype=float)*np.asarray(duration, dtype=float)/(1e9*factor)
        used = expected > 0

        # A camera can have several observing intervals
        total = sums.setdefault(station, np.zeros(3))
        total += np.sum(expected[used]), np.sum(np.asarray(meteors, dtype=float)[used]), time*np.sum(expected[used])

    if len(seasons) > 1:
        return None

    counts = {station: (time/expected, recorded, expected) for station, (expected, recorded, time) in sums.items()
        if expected >= 1}

    return seasons.pop(), counts


def combineCameras(stations, sol_bins, combined_bins, uncertainties=None):
    """ Count the cameras of each combined bin and compute the errors which the bins share because of their cameras.
        Every camera records somewhat too many or too few meteors, and so do all cameras of a country together.

    Arguments:
        stations: [list] Pairs of a station code and its table.
        sol_bins: [ndarray] Edges of all fixed bins in radians.
        combined_bins: [ndarray] Pairs of the first and the last (exclusive) fixed bin.

    Keyword arguments:
        uncertainties: [dict] How uncertain the factors of the stations are, see applyCameraFactors. If None, there are
            no factors.

    Return:
        (cameras, camera_errors):
            cameras: [ndarray] Number of cameras per combined bin.
            camera_errors: [ndarray] Covariance matrix of the errors of the bins, relative to the flux.
    """

    # A camera can have several observing intervals, so combine them first
    exposures = {}
    for station, (edges, _, _, area, duration, *_) in stations:
        exposure = exposures.setdefault(station, np.zeros(len(sol_bins) - 1))
        exposure[_fixedBinSlice(sol_bins, edges)] += np.nan_to_num(np.asarray(area, dtype=float)*duration)

    # Exposure of every camera in the combined bins
    cumulative = np.zeros((len(sol_bins), len(exposures)))
    if exposures:
        cumulative[1:] = np.cumsum(np.transpose(list(exposures.values())), axis=0)
    exposure = cumulative[combined_bins[:, 1]] - cumulative[combined_bins[:, 0]]

    # Shares of the cameras in the exposure of the bins, and of the countries (first two letters of the station codes)
    shares = exposure/np.maximum(exposure.sum(axis=1, keepdims=True), 1e-30)
    countries = np.array([station[:2] for station in exposures])
    same_country = countries[:, np.newaxis] == np.unique(countries)

    # The errors are larger the less is known about the camera
    unknown = np.array([1.0 if uncertainties is None else uncertainties[station] for station in exposures])
    camera_shares = shares*np.sqrt(CAMERA_ERROR**2 + CAMERA_SPREAD**2*unknown)
    country_shares = (shares*np.sqrt(COUNTRY_ERROR**2 + COUNTRY_SPREAD**2*unknown))@same_country

    # The fewer cameras or countries there are, the less their errors average out
    camera_errors = camera_shares@camera_shares.T + country_shares@country_shares.T

    return np.count_nonzero(exposure > 0, axis=1), camera_errors


def findCombinedBins(sol_bins, meteors, time_area_prod, min_meteors=50, min_tap=2, min_bin_duration=0.5,
    max_bin_duration=12):
    """ Join consecutive fixed bins until they hold enough meteors and exposure and are long enough.

    Fixed bins which don't reach the limits within the maximum duration are left out, so the combined bins don't have
    to follow each other.

    Arguments:
        sol_bins: [ndarray] Edges of the fixed bins in radians.
        meteors: [ndarray] Number of meteors per fixed bin.
        time_area_prod: [ndarray] Time-area product per fixed bin in m^2 h.

    Keyword arguments:
        min_meteors: [int] Minimum number of meteors in a combined bin.
        min_tap: [float] Minimum time-area product in 1000 km^2 h.
        min_bin_duration: [float] Minimum duration in hours.
        max_bin_duration: [float] Maximum duration in hours.

    Return:
        [ndarray] Pairs of the first and the last (exclusive) fixed bin of every combined bin.
    """

    # In some cases meteors can be an integer, which means that there is no data
    if isinstance(meteors, int):
        return np.empty((0, 2), dtype=int)

    combined_bins = []
    start_idx = 0
    for end_idx in range(1, len(meteors) + 1):

        sl = slice(start_idx, end_idx)

        # Compute the total duration of the bin (convert from solar longitude). The fixed bins often add up exactly to the
        #   given limits, so add a few milliseconds. Otherwise rounding errors decide if a bin is long enough
        bin_hours = (sol_bins[end_idx] - sol_bins[start_idx])/(2*np.pi)*24*365.24219 + 1e-6

        # If the number of meteors, time-area product, and duration are larger than the limits, add this
        #   as a new bin
        if (np.sum(meteors[sl]) >= min_meteors) and (np.nansum(time_area_prod[sl])/1e9 >= min_tap) \
            and (bin_hours >= min_bin_duration):

            combined_bins.append((start_idx, end_idx))
            start_idx = end_idx

        # If the total duration is over the maximum duration, skip the bin
        elif bin_hours >= max_bin_duration:
            start_idx = end_idx

    return np.array(combined_bins, dtype=int).reshape(-1, 2)


def combineFixedBinsAndComputeFlux(
    sol_bins, meteors, time_area_prod, lm_m_data, rad_elev_data, rad_dist_data, ang_vel_data, v_init_data,
    ci=0.95,
    min_meteors=50, min_tap=2, min_bin_duration=0.5, max_bin_duration=12, diagnostic_weights=None,
    reference_mag=None, limit_tap=None):
    """
    Computes flux values and their corresponding solar longitude based on bins containing
    number of meteors, and time-area product. Bins will be combined so that each bin has the
    minimum number of meteors, minimum TAP, and that other conditions are met.

    Arguments:
        sol_bins: [ndarray] Solar longitude of bins start and end (the length must be 1 more than meteors)
        meteors: [ndarray] Number of meteors in a bin
        time_area_prod: [ndarray] Time multiplied by LM corrected collecting area added for each station
            which contains each bin
        lm_m_data: [ndarray]
        rad_elev_data: [ndarray]
        rad_dist_data: [ndarray]
        ang_vel_data: [ndarray]
        v_init_data: [ndarray]

    Keyword arguments:
        reference_mag: [ndarray] Optional reference magnitude for each fixed bin.
        diagnostic_weights: [ndarray] Valid exposure per diagnostic and bin. Defaults to the full exposure.
        ci: [float] Confidence interval for calculating the flux error bars (from 0 to 1)
        min_meteors: [int] Minimum number of meteors to have in a bin
        min_tap: [float] Minimum time area product in 1000 km^2*h.
        min_bin_duration: [float] Minimum bin duration in hours.
        max_bin_duration: [float] Maximum bin duration in hours.
        limit_tap: [ndarray] Time area product per fixed bin which is compared with min_tap. The one used for the flux
            if not given.

    Return:
        [tuple] sol, flux, flux_lower, flux_upper, meteors, ta_prod
            - sol: [ndarray] Solar longitude
            - flux: [ndarray] Flux corresponding to solar longitude
            - flux_lower: [ndarray] Lower bound of flux corresponding to sol
            - flux_upper: [ndarray] Upper bound of flux corresponding to sol
            - meteor_count: [ndarray] Number of meteors in bin
            - time_area_product: [ndarray] Time area product of bin

    """
    diagnostics = (lm_m_data, rad_elev_data, rad_dist_data, ang_vel_data, v_init_data)
    if reference_mag is not None:
        diagnostics += (reference_mag,)
    if diagnostic_weights is None:
        diagnostic_weights = [time_area_prod]*len(diagnostics)

    middle_bin_sol = (sol_bins[1:] + sol_bins[:-1])/2

    flux_list = []
    flux_upper_list = []
    flux_lower_list = []
    sol_list = []
    sol_tap_weighted_list = []
    sol_bin_list = []
    meteor_count_list = []
    time_area_product_list = []
    lm_m_list = []
    rad_elev_list = []
    rad_dist_list = []
    ang_vel_list = []
    v_init_list = []
    reference_list = []

    combined_bins = findCombinedBins(sol_bins, meteors, time_area_prod if limit_tap is None else limit_tap,
        min_meteors=min_meteors, min_tap=min_tap, min_bin_duration=min_bin_duration,
        max_bin_duration=max_bin_duration)

    for start_idx, end_idx in combined_bins:

        sl = slice(start_idx, end_idx)

        # Sum up the values in the bin
        ta_prod = np.sum(time_area_prod[sl])
        num_meteors = np.sum(meteors[sl])

        meteor_count_list.append(num_meteors)
        time_area_product_list.append(ta_prod)

        if ta_prod == 0:
            flux_list.append(np.nan)
            flux_upper_list.append(np.nan)
            flux_lower_list.append(np.nan)
            lm_m_list.append(np.nan)
            rad_elev_list.append(np.nan)
            rad_dist_list.append(np.nan)
            ang_vel_list.append(np.nan)
            v_init_list.append(np.nan)
            reference_list.append(np.nan)

        else:

            # Compute Poisson errors
            n_meteors_lower, n_meteors_upper = poissonCountBounds(num_meteors, ci)

            # Compute the flux
            flux_list.append(1e9*num_meteors/ta_prod)
            flux_upper_list.append(1e9*n_meteors_upper/ta_prod)
            flux_lower_list.append(1e9*n_meteors_lower/ta_prod)

            # Only the stations and time bins with a measurement contribute to its mean.
            outputs = (lm_m_list, rad_elev_list, rad_dist_list, ang_vel_list, v_init_list)
            if reference_mag is not None:
                outputs += (reference_list,)
            for values, weights, output in zip(diagnostics, diagnostic_weights, outputs):
                data = np.asarray(values[sl])
                weight = np.asarray(weights[sl])
                valid = np.isfinite(data) & (weight > 0)
                mean = np.average(data[valid], weights=weight[valid]) if valid.any() else np.nan
                output.append(mean)

        sol_list.append(np.mean(middle_bin_sol[sl]))
        sol_tap_weighted_list.append(np.average(middle_bin_sol[sl], weights=time_area_prod[sl])
            if ta_prod > 0 else np.nan)
        sol_bin_list.append(sol_bins[start_idx])

    # Close the last bin
    sol_bin_list.append(sol_bins[combined_bins[-1][1] if len(combined_bins) else 0])

    return (
        np.array(sol_list),
        np.array(sol_tap_weighted_list),
        np.array(sol_bin_list),
        np.array(flux_list),
        np.array(flux_lower_list),
        np.array(flux_upper_list),
        np.array(meteor_count_list),
        np.array(time_area_product_list),
        np.array(lm_m_list),
        np.array(rad_elev_list),
        np.array(rad_dist_list),
        np.array(ang_vel_list),
        np.array(v_init_list)
    ) + ((np.array(reference_list),) if reference_mag is not None else ())



def cameraTally(comb_sol, comb_sol_bins, single_fixed_bin_information, comb_sol_bin_ends=None):
    """ Tally contributions from individual cameras in every time bin. 
        
    Arguments:
        comb_sol: [list] List of combined mean solar longitudes (degrees).
        comb_sol_bins: [list] List of combined solar longitude bin edges (degrees).
        single_fixed_bin_information: [list] A list of [station, [sol (rad)], [meteor_num], [area (m^2)], 
            [time_bin (hour)]] entries for every station.

    Keyword arguments:
        comb_sol_bin_ends: [list] End of every combined bin (degrees). If not given, every bin ends where the next one
            starts, including times which were left out because there was not enough data.
    """

    def _sortByParam(bin_tally, sol_bin, param, reverse=True):
        """ Compute top stations by the given parameter. """

        # Extract the stations in the given bin
        bin_cams_sorted = bin_tally[sol_bin]

        # Skip stations with a zero TAP
        bin_cams_sorted = {key:bin_cams_sorted[key] for key in bin_cams_sorted if bin_cams_sorted[key]['tap'] > 0}

        # Sort the stations in the given bin by the given parameter
        bin_cams_sorted = collections.OrderedDict(sorted(bin_cams_sorted.items(),
            key=lambda item: item[1][param], reverse=reverse))
        
        return bin_cams_sorted



    bin_tally = collections.OrderedDict()
    bin_tally_top_meteors      = collections.OrderedDict()
    bin_tally_top_tap          = collections.OrderedDict()
    bin_tally_faintest_lm      = collections.OrderedDict()
    bin_tally_brightest_lm     = collections.OrderedDict()
    bin_tally_highest_rad_elev = collections.OrderedDict()
    bin_tally_lowest_rad_elev  = collections.OrderedDict()
    bin_tally_highest_rad_dist = collections.OrderedDict()
    bin_tally_lowest_rad_dist  = collections.OrderedDict()
    bin_tally_highest_ang_vel  = collections.OrderedDict()
    bin_tally_lowest_ang_vel   = collections.OrderedDict()

    if comb_sol_bin_ends is None:
        comb_sol_bin_ends = comb_sol_bins[1:]

    # Go through all solar longitude bins
    for i in range(len(comb_sol_bins) - 1):

        sol_start = np.radians(comb_sol_bins[i])
        sol_end   = np.radians(comb_sol_bin_ends[i])
        sol_mean  = comb_sol[i]

        # Add an entry for the bin
        if sol_mean not in bin_tally:
            bin_tally[sol_mean] = collections.OrderedDict()


        # Compute station contributions
        for station, (
                sol_arr, 
                _, 
                met_num, 
                area, 
                time_bin, 
                lm_m, 
                rad_elev, 
                rad_dist, 
                ang_vel, 
                *_
                ) in single_fixed_bin_information:


            sol_arr  = np.array(sol_arr)
            met_num  = np.array(met_num)
            area     = np.array(area)
            time_bin = np.array(time_bin)
            lm_m     = np.array([np.nan if lm_tmp is None else lm_tmp for lm_tmp in lm_m])
            rad_elev = np.array(rad_elev)
            rad_dist = np.array(rad_dist)
            ang_vel  = np.array(ang_vel)

            # Match the half-open intervals and radian tolerance of the batch grid. An atomic
            #   bin starting on the right edge contributes only to the next tally.
            starts = sol_arr[:-1]
            starts = starts + 2*np.pi*np.rint((sol_start - starts)/(2*np.pi))
            mask_arr = (starts >= sol_start - 1e-7) & (starts < sol_end - 1e-7)
            mask_arr &= np.isfinite(lm_m) & (area > 0) & (time_bin > 0)

            if np.any(mask_arr):

                if station not in bin_tally[sol_mean]:
                    
                    # Add an entry for the station, if it doesn't exist
                    bin_tally[sol_mean][station] = {
                        'meteors':  0, 
                        'tap':      0, 
                        'lm_m':     0, 
                        'rad_elev': 0, 
                        'rad_dist': 0, 
                        'ang_vel':  0, 
                        'tap_sum':  0
                    }

                # Add meteors and TAP numbers to the tally
                bin_tally[sol_mean][station]['meteors']  += np.sum(met_num[mask_arr])
                bin_tally[sol_mean][station]['tap']      += np.sum(area[mask_arr]*time_bin[mask_arr])

                # Add radiant information to compute TAP-weighted values
                tap_weight = area[mask_arr]*time_bin[mask_arr]
                bin_tally[sol_mean][station]['lm_m']     += np.sum(tap_weight*lm_m[mask_arr])
                bin_tally[sol_mean][station]['rad_elev'] += np.sum(tap_weight*rad_elev[mask_arr])
                bin_tally[sol_mean][station]['rad_dist'] += np.sum(tap_weight*rad_dist[mask_arr])
                bin_tally[sol_mean][station]['ang_vel']  += np.sum(tap_weight*ang_vel[mask_arr])
                bin_tally[sol_mean][station]['tap_sum']  += np.sum(tap_weight)


        # Compute the TAP-weighted radiant information values
        for station in bin_tally[sol_mean]:
            bin_tally[sol_mean][station]['lm_m']     /= bin_tally[sol_mean][station]['tap_sum']
            bin_tally[sol_mean][station]['rad_elev'] /= bin_tally[sol_mean][station]['tap_sum']
            bin_tally[sol_mean][station]['rad_dist'] /= bin_tally[sol_mean][station]['tap_sum']
            bin_tally[sol_mean][station]['ang_vel']  /= bin_tally[sol_mean][station]['tap_sum']

        # Sort by the number of meteors
        bin_tally_top_meteors[sol_mean]      = _sortByParam(bin_tally, sol_mean, 'meteors', reverse=True)
        bin_tally_top_tap[sol_mean]          = _sortByParam(bin_tally, sol_mean, 'tap', reverse=True)
        bin_tally_faintest_lm[sol_mean]      = _sortByParam(bin_tally, sol_mean, 'lm_m', reverse=True)
        bin_tally_brightest_lm[sol_mean]     = _sortByParam(bin_tally, sol_mean, 'lm_m', reverse=False)
        bin_tally_highest_rad_elev[sol_mean] = _sortByParam(bin_tally, sol_mean, 'rad_elev', reverse=True)
        bin_tally_lowest_rad_elev[sol_mean]  = _sortByParam(bin_tally, sol_mean, 'rad_elev', reverse=False)
        bin_tally_highest_rad_dist[sol_mean] = _sortByParam(bin_tally, sol_mean, 'rad_dist', reverse=True)
        bin_tally_lowest_rad_dist[sol_mean]  = _sortByParam(bin_tally, sol_mean, 'rad_dist', reverse=False)
        bin_tally_highest_ang_vel[sol_mean]  = _sortByParam(bin_tally, sol_mean, 'ang_vel', reverse=True)
        bin_tally_lowest_ang_vel[sol_mean]   = _sortByParam(bin_tally, sol_mean, 'ang_vel', reverse=False)


    return (
        bin_tally_top_meteors, 
        bin_tally_top_tap, 
        bin_tally_faintest_lm, 
        bin_tally_brightest_lm, 
        bin_tally_highest_rad_elev, 
        bin_tally_lowest_rad_elev, 
        bin_tally_highest_rad_dist, 
        bin_tally_lowest_rad_dist, 
        bin_tally_highest_ang_vel, 
        bin_tally_lowest_ang_vel
        )



def reportCameraTally(fbr, top_n_stations=5):
    """ Generate string report of top N stations per number of meteors and TAP from the camera tally results. """


    def _formatResults(bin_cams_top, station_id):
        """ Format a line given a sorted dictionary of station information. """

        station_data = bin_cams_top[station_id]

        n_meteors = station_data['meteors']
        tap       = station_data['tap']/1e6
        lm_m      = station_data['lm_m']
        rad_elev  = station_data['rad_elev']
        rad_dist  = station_data['rad_dist']
        ang_vel   = station_data['ang_vel']

        return "    {:s}, {:5d} meteors, TAP = {:10.2f} km^2 h, lm_m = {:+6.2f} M, rad elev = {:5.1f} deg, rad dist = {:6.1f} deg, ang vel = {:5.1f} deg/s\n".format(station_id, n_meteors, tap, lm_m, rad_elev, rad_dist, ang_vel)



    # Tally up contributions from individual cameras in each bin
    (
        bin_tally_top_meteors, 
        bin_tally_top_tap, 
        bin_tally_faintest_lm, 
        bin_tally_brightest_lm, 
        bin_tally_highest_rad_elev, 
        bin_tally_lowest_rad_elev, 
        bin_tally_highest_rad_dist, 
        bin_tally_lowest_rad_dist, 
        bin_tally_highest_ang_vel, 
        bin_tally_lowest_ang_vel
    ) = cameraTally(
        fbr.comb_sol, 
        fbr.comb_sol_bins,
        fbr.single_fixed_bin_information,
        comb_sol_bin_ends=fbr.comb_sol_bin_ends
        )

    out_str = ""

    out_str += "# Shower parameters:\n"
    out_str += "# Shower         = {:s}\n".format(fbr.shower.name)
    out_str += "# r              = {:.2f}\n".format(fbr.population_index_mean)
    out_str += "# s              = {:.2f}\n".format(calculateMassIndex(fbr.population_index_mean))
    out_str += "# m_lim @ +6.5M  = {:.2e} kg\n".format(fbr.mass_lim)
    out_str += "# Met LM mean    = {:.2e}\n".format(fbr.lm_m_mean)
    out_str += "# m_lim @ {:+.2f}M = {:.2e} kg\n".format(fbr.lm_m_mean, fbr.mass_lim_lm_m_mean)
    out_str += "# CI int.        = {:.1f} %\n".format(100*fbr.ci)
    out_str += "# Binning parameters:\n"
    out_str += "# Min. meteors     = {:d}\n".format(fbr.min_meteors)
    out_str += "# Min TAP          = {:.2f} x 1000 km^2 h\n".format(fbr.min_tap)
    out_str += "# Min bin duration = {:.2f} h\n".format(fbr.min_bin_duration)
    out_str += "# Max bin duration = {:.2f} h\n".format(fbr.max_bin_duration)

    out_str += "Camera tally per bin:\n"
    out_str += "---------------------\n"

    # Print cameras with most meteors per bin
    for sol_bin_mean in bin_tally_top_meteors:

        # Get cameras with most meteors
        bin_cams_topmeteors = bin_tally_top_meteors[sol_bin_mean]

        # Get cameras with the highest TAP
        bin_cams_toptap = bin_tally_top_tap[sol_bin_mean]

        # Extract radiant information
        bin_cams_faintest_lm      = bin_tally_faintest_lm[sol_bin_mean]
        bin_cams_brightest_lm     = bin_tally_brightest_lm[sol_bin_mean]
        bin_cams_highest_rad_elev = bin_tally_highest_rad_elev[sol_bin_mean]
        bin_cams_lowest_rad_elev  = bin_tally_lowest_rad_elev[sol_bin_mean]
        bin_cams_highest_rad_dist = bin_tally_highest_rad_dist[sol_bin_mean]
        bin_cams_lowest_rad_dist  = bin_tally_lowest_rad_dist[sol_bin_mean]
        bin_cams_highest_ang_vel  = bin_tally_highest_ang_vel[sol_bin_mean]
        bin_cams_lowest_ang_vel   = bin_tally_lowest_ang_vel[sol_bin_mean]


        ### Write the string

        out_str += "\n"
        out_str += "Sol = {:.4f} deg\n".format(sol_bin_mean)

        # Write stations with the most number of meteors
        out_str += "Top {:d} by meteor number:\n".format(top_n_stations)
        for i, station_id in enumerate(bin_cams_topmeteors):
            
            # Add a line for the top number of meteors
            out_str += _formatResults(bin_cams_topmeteors, station_id)

            if i == top_n_stations - 1:
                break

        # Write stations with the highest TAP
        out_str += "Top {:d} by TAP:\n".format(top_n_stations)
        for i, station_id in enumerate(bin_cams_toptap):

            # Add a line for the top TAP
            out_str += _formatResults(bin_cams_toptap, station_id)

            if i == top_n_stations - 1:
                break

        out_str += "Top {:d} by faintest meteor LM:\n".format(top_n_stations)
        for i, station_id in enumerate(bin_cams_faintest_lm):

            # Add a line for the top TAP
            out_str += _formatResults(bin_cams_faintest_lm, station_id)

            if i == top_n_stations - 1:
                break

        out_str += "Top {:d} by brightest meteor LM:\n".format(top_n_stations)
        for i, station_id in enumerate(bin_cams_brightest_lm):

            # Add a line for the top TAP
            out_str += _formatResults(bin_cams_brightest_lm, station_id)

            if i == top_n_stations - 1:
                break

        out_str += "Top {:d} by highest radiant elevation:\n".format(top_n_stations)
        for i, station_id in enumerate(bin_cams_highest_rad_elev):

            # Add a line for the top TAP
            out_str += _formatResults(bin_cams_highest_rad_elev, station_id)

            if i == top_n_stations - 1:
                break

        out_str += "Top {:d} by lowest radiant elevation:\n".format(top_n_stations)
        for i, station_id in enumerate(bin_cams_lowest_rad_elev):

            # Add a line for the top TAP
            out_str += _formatResults(bin_cams_lowest_rad_elev, station_id)

            if i == top_n_stations - 1:
                break

        out_str += "Top {:d} by highest radiant distance:\n".format(top_n_stations)
        for i, station_id in enumerate(bin_cams_highest_rad_dist):

            # Add a line for the top TAP
            out_str += _formatResults(bin_cams_highest_rad_dist, station_id)

            if i == top_n_stations - 1:
                break

        out_str += "Top {:d} by lowest radiant distance:\n".format(top_n_stations)
        for i, station_id in enumerate(bin_cams_lowest_rad_dist):

            # Add a line for the top TAP
            out_str += _formatResults(bin_cams_lowest_rad_dist, station_id)

            if i == top_n_stations - 1:
                break

        out_str += "Top {:d} by highest angular velocity:\n".format(top_n_stations)
        for i, station_id in enumerate(bin_cams_highest_ang_vel):

            # Add a line for the top TAP
            out_str += _formatResults(bin_cams_highest_ang_vel, station_id)

            if i == top_n_stations - 1:
                break

        out_str += "Top {:d} by lowest angular velocity:\n".format(top_n_stations)
        for i, station_id in enumerate(bin_cams_lowest_ang_vel):

            # Add a line for the top TAP
            out_str += _formatResults(bin_cams_lowest_ang_vel, station_id)

            if i == top_n_stations - 1:
                break


        ###

    return out_str



def computeTimeIntervalsPerStation(night_dir_path, time_intervals, binduration, binmeteors, fwhm, \
    ratio_threshold):
    """ Go though the given data folder and compute the time intervals when the flux should be computed.

    Arguments:
        night_dir_path: [str] Path to the night directory
        time_intervals: [tuple] (dt_beg, dt_end) pairs, if None automatically computed intervals will be taken
        binduration: [float] For single-station fluxes only
        binmeteors: [int] For single-station fluxes only
        fwhm: [float] Manual star FWHM, if not computed in CALSTARS files. None to take a default value
        ratio_threshold: [float] Star match ratio for determining cloudiness. None to take a default value
    """

    # Find the FTPdetectinfo file
    try:
        ftpdetectinfo_path = findFTPdetectinfoFile(night_dir_path)
    except FileNotFoundError:
        print("An FTPdetectinfo file could not be found! Skipping...")
        return None

    if not os.path.isfile(ftpdetectinfo_path):
        print("The FTPdetectinfo file does not exist:", ftpdetectinfo_path, "Skipping...")
        return None

    # Extract parent directory
    ftp_dir_path = os.path.dirname(ftpdetectinfo_path)

    # Load the config file
    try:
        config_station = cr.loadConfigFromDirectory('.', ftp_dir_path)

    except RuntimeError:
        print("The config file could not be loaded! Skipping...")
        return None

    except FileNotFoundError:
        print("The config file could not be loaded! Skipping...")
        return None

    except ValueError:
        print("The config file could not be loaded! Skipping...")
        return None

    except configparser.MissingSectionHeaderError:
        print("The config file could not be loaded! Skipping...")
        return None

    except configparser.DuplicateOptionError:
        print("The config file could not be loaded! Skipping...")
        return None

    except configparser.ParsingError:
        print("The config file could not be loaded! Skipping...")
        return None


    if time_intervals is None:
        
        # Find time intervals to compute flux with
        print('Detecting whether clouds are present...')

        time_intervals = detectClouds(
            config_station, ftp_dir_path, show_plots=False, ratio_threshold=ratio_threshold
        )

        print('Cloud detection complete!')
        print()

    else:
        dt_beg_temp = datetime.datetime.strptime(time_intervals[0], "%Y%m%d_%H%M%S")
        dt_end_temp = datetime.datetime.strptime(time_intervals[1], "%Y%m%d_%H%M%S")
        time_intervals = [[dt_beg_temp, dt_end_temp]]


    return config_station, ftp_dir_path, ftpdetectinfo_path, time_intervals, binduration, binmeteors, fwhm



def computeTimeIntervalsPerStationPoolFunc(args):
    """ Modify to one argument so the function works with the multiprocessing Pool. """

    return computeTimeIntervalsPerStation(*args)



def computeTimeIntervalsParallel(dir_params, cpu_cores=1):
    """ Find time intervals for given folders, using multiple CPUs.
    Arguments:
        dir_params: [list] A list of lists, per input directory:
            (night_dir_path, time_intervals, binduration, binmeteors, fwhm)
            - night_dir_path - path to the night directory
            - time_intervals - (dt_beg, dt_end) pairs, if None automatically computed intervals will be taken
            - binduration - for single-station fluxes only
            - binmeteors - for single-station fluxes only
            - fwhm - manual star FWHM, if not computed in CALSTARS files. None to take a default value
            - ratio_threshold - star match ratio for determining cloudiness. None to take a default value

    Keyword arguments:
        cpu_cores: [int] Number of CPU cores to use. If -1, all available cores will be used. 1 by default.
    """

    # Compute the time intervals using the given number of CPU cores
    file_data = []
    with multiprocessing.Pool(cpu_cores) as pool:

        results = pool.map(computeTimeIntervalsPerStationPoolFunc, dir_params)

        # Ignore entries for which there were no good time intervals
        for entry in results:
            if entry is not None:
                file_data.append(entry)

    return file_data



def _interpolateColumn(sol, table, column):
    """ Find the values of a column of a station table at the given solar longitudes.

    Arguments:
        sol: [list] Solar longitudes in degrees.
        table: [tuple] Fixed bins of the station.
        column: [int] Index of the column.

    Return:
        [ndarray] Values, or NaN if there are none.
    """

    edges = np.degrees(np.asarray(table[0], dtype=float))
    middle = (edges[1:] + edges[:-1])/2
    values = np.asarray(table[column], dtype=float)
    valid = np.isfinite(values)
    if not valid.any():
        return np.full(len(sol), np.nan)

    # The bins can continue after 360 degrees
    sol = np.asarray(sol, dtype=float)
    sol = sol + 360*np.rint((np.mean(middle) - sol)/360)

    return np.interp(sol, middle[valid], values[valid])


def computeFluxPerStation(file_entry, metadata_dir, shower_code, mass_index, ref_ht, bin_datetime_yearly, \
    sol_bins, ci, compute_single, cache_path=None, block_geometry=False, compact=False):
    """ Compute the flux for individual stations.

    Arguments:
        file_entry: [tuple] Station configuration, paths, intervals and bin settings.
        metadata_dir: [str] Directory for station products.
        shower_code: [str] Shower identifier.
        mass_index: [float] Differential mass index.
        ref_ht: [float] Reference height in km, or -1 for the velocity model.
        bin_datetime_yearly: [list] UTC grid edges for each observing season.
        sol_bins: [ndarray] Common solar longitude edges in radians.
        ci: [float] Confidence level for count limits.
        compute_single: [bool] Also compute single-station rates.

    Keyword arguments:
        cache_path: [str] Optional SQLite cache filename.
        block_geometry: [bool] Use local range and trailing corrections.
        compact: [bool] Omit the padded copy of each station interval.

    Return:
        [tuple] Padded bins, station intervals, single-station rates and population indices.
    """

    all_fixed_bin_information = []
    single_fixed_bin_information = []
    single_station_flux = []
    summary_population_index = []

    ## Compute the flux

    # Unpack the data
    config_station, ftp_dir_path, ftpdetectinfo_path, time_intervals, binduration, \
        binmeteors, fwhm = file_entry

    # Compute the flux in every observing interval
    for interval in time_intervals:

        dt_beg, dt_end = interval

        # Extract datetimes of forced bins relevant for this time interval
        dt_bins = bin_datetime_yearly[np.argmax([year_start < dt_beg < year_end \
            for (year_start, year_end), _ in bin_datetime_yearly])][1]

        forced_bins = (dt_bins, sol_bins)

        ret = computeFlux(
            config_station,
            ftp_dir_path,
            ftpdetectinfo_path,
            shower_code,
            dt_beg,
            dt_end,
            mass_index,
            binduration=binduration,
            binmeteors=binmeteors,
            ref_height=ref_ht,
            show_plots=False,
            default_fwhm=fwhm,
            confidence_interval=ci,
            forced_bins=forced_bins,
            compute_single=compute_single,
            metadata_dir=metadata_dir,
            cache_path=cache_path,
            block_geometry=block_geometry,
        )

        if ret is None:
            continue
        (
            sol_data,
            flux_lm_6_5_data,
            flux_lm_6_5_ci_lower_data,
            flux_lm_6_5_ci_upper_data,
            meteor_num_data,
            population_index,
            bin_information,
        ) = ret

        # Skip observations with no computed fixed bins
        if len(bin_information[0]) == 0:
            continue

        # Sort measurements into fixed bins
        if not compact:
            all_fixed_bin_information.append(addFixedBins(sol_bins, *bin_information[:10]))

        single_fixed_bin_information.append([config_station.stationID, bin_information])
        summary_population_index.append(population_index)


        # Add computed single-station flux to the output list
        interval_flux = [
            [config_station.stationID, sol, flux, lower, upper, population_index]
            for (sol, flux, lower, upper) in zip(
                sol_data, flux_lm_6_5_data, flux_lm_6_5_ci_lower_data, flux_lm_6_5_ci_upper_data
            )
        ]

        # The limiting magnitudes are needed to change the population index later
        if block_geometry:
            zenith_limits = (*bin_information[:-1], calculateZenithLimit(bin_information))
            for entry, limit in zip(interval_flux, _interpolateColumn(sol_data, zenith_limits, -1)):
                entry.append(limit)

        single_station_flux += interval_flux

    return all_fixed_bin_information, single_fixed_bin_information, single_station_flux, \
        summary_population_index



def computeBatchFluxParallel(file_data, shower_code, mass_index, ref_ht, bin_datetime_yearly, sol_bins, ci, \
    compute_single, metadata_dir, cpu_cores=1, cache_path=None, block_geometry=False, compact=False):
    """ Compute flux in batch by distributing the computations on multiple CPU cores.

    Arguments:
        file_data: [list] Inputs for each station.
        shower_code: [str] Shower identifier.
        mass_index: [float] Differential mass index.
        ref_ht: [float] Reference height in km, or -1 for the velocity model.
        bin_datetime_yearly: [list] UTC grid edges for each observing season.
        sol_bins: [ndarray] Common solar longitude edges in radians.
        ci: [float] Confidence level for count limits.
        compute_single: [bool] Also compute single-station rates.
        metadata_dir: [str] Directory for station products.

    Keyword arguments:
        cpu_cores: [int] Number of workers, or a negative value for all available cores.
        cache_path: [str] Optional SQLite cache filename.
        block_geometry: [bool] Use local range and trailing corrections.
        compact: [bool] Omit the padded copy of each station interval.

    Return:
        [tuple] Padded bins, station intervals, single-station rates and population indices.
    """

    if cpu_cores < 0:
        cpu_cores = multiprocessing.cpu_count()


    # If only one core is given, don't use multiprocessing
    if cpu_cores == 1:

        total_all_fixed_bin_information = []
        total_single_fixed_bin_information = []
        total_single_station_flux = []
        total_summary_population_index = []

        for file_entry in file_data:

            # Compute the flux per each station
            (
                all_fixed_bin_information, 
                single_fixed_bin_information, 
                single_station_flux,
                summary_population_index
            ) = computeFluxPerStation(
                file_entry, 
                metadata_dir, 
                shower_code, 
                mass_index, 
                ref_ht, 
                bin_datetime_yearly, 
                sol_bins, 
                ci, 
                compute_single, cache_path, block_geometry, compact
                )

            total_all_fixed_bin_information += all_fixed_bin_information
            total_single_fixed_bin_information += single_fixed_bin_information
            total_single_station_flux += single_station_flux
            total_summary_population_index += summary_population_index


    # Use multiple cores
    else:

        # Run the QueuedPool for detection (limit the input queue size for better memory management)
        workpool = QueuedPool(computeFluxPerStation, cores=cpu_cores, backup_dir=None, \
            func_extra_args=(shower_code, mass_index, ref_ht, bin_datetime_yearly, sol_bins, ci,
                compute_single, cache_path, block_geometry, compact),
            input_queue_maxsize=2*cpu_cores, worker_wait_inbetween_jobs=0.01,
            )

        print('Starting pool...')

        pool_closed = False
        try:
            # Start the detection
            workpool.startPool()

            print('Adding jobs...')

            # Add jobs for the pool
            for file_entry in file_data:
                workpool.addJob([file_entry, metadata_dir], wait_time=0)


            print('Waiting for the batch flux computation to finish...')

            # Wait for the detector to finish and close it
            workpool.closePool()
            pool_closed = True

            total_all_fixed_bin_information = []
            total_single_fixed_bin_information = []
            total_single_station_flux = []
            total_summary_population_index = []

            # Get extraction results
            for result in workpool.getResults():

                if result is None:
                    continue

                all_fixed_bin_information, single_fixed_bin_information, single_station_flux, \
                    summary_population_index = result

                total_all_fixed_bin_information += all_fixed_bin_information
                total_single_fixed_bin_information += single_fixed_bin_information
                total_single_station_flux += single_station_flux
                total_summary_population_index += summary_population_index
        finally:
            if (not pool_closed) and (workpool.pool is not None):
                workpool._shutdownPool()
            workpool.shutdownManager()


    return total_all_fixed_bin_information, total_single_fixed_bin_information, total_single_station_flux, \
        total_summary_population_index


def _smoothingWeights(sol_out, sol, exposure, width):
    """ Weights of the points in the smooth activity curve. A straight line is fitted to the points around every
        output, where closer points count more. A mean would be biased at the ends of the observations.

    Arguments:
        sol_out: [ndarray] Solar longitudes at which the curve is evaluated, in degrees.
        sol: [ndarray] Solar longitudes of the points in degrees.
        exposure: [ndarray] Weights of the points, their time-area products.
        width: [float or ndarray] Standard deviation of the smoothing in degrees, either one for all outputs or one
            per output.

    Return:
        [ndarray] One row per output, one column per point. The sum of every row is 1, or 0 if there are no points
            within reach.
    """

    distance = np.subtract.outer(sol_out, sol)/np.reshape(width, (-1, 1))
    weight = np.exp(-0.5*distance**2)*exposure

    # Moments of the fit. The last term makes the line flat if there aren't enough points to measure its slope
    total = weight.sum(axis=1, keepdims=True)
    first = (weight*distance).sum(axis=1, keepdims=True)
    second = (weight*distance**2).sum(axis=1, keepdims=True) + 0.2*total
    norm = total*second - first**2

    return weight*(second - first*distance)/np.where(norm > 0, norm, np.inf)


def calculateZenithError(elevation):
    """ Error of the flux because of the error of the zenith exponent. It's larger when the radiant is low.

    Arguments:
        elevation: [ndarray] Elevations of the radiant in degrees.

    Return:
        [ndarray] Standard deviations relative to the flux. Zero if the elevation isn't known.
    """

    error = -ZENITH_EXPONENT_ERROR*np.log(np.sin(np.radians(np.clip(elevation, 10, 90))))

    return np.where(np.isfinite(error), error, 0)


def smoothActivity(sol, rate, exposure, meteors, count_scatter=1.0, elevation=None, camera_errors=None,
        widths=np.geomspace(0.02, 3.0, 23), neighborhood=0.5, min_points=15, max_gap=(0.15, 0.5)):
    """ Smooth curve through the rates. The width of the smoothing is taken from the data. It's the same for the whole
        season, except where the data clearly need another one, e.g. a narrower one for an outburst.

    Arguments:
        sol: [ndarray] Solar longitudes of the points in degrees.
        rate: [ndarray] Flux or ZHR of the points.
        exposure: [ndarray] Time-area products, the weights of the points.
        meteors: [ndarray] Numbers of meteors, for the statistical errors of the points.

    Keyword arguments:
        count_scatter: [float] Variance of the numbers of meteors relative to independent counts.
        elevation: [ndarray] Elevations of the radiant in degrees. The rates are less certain when it's low. If None,
            the radiant is taken to be in the zenith.
        camera_errors: [ndarray] Covariance matrix of the errors which the points share because of their cameras, see
            combineCameras. If None, these errors are left out.
        widths: [ndarray] Widths of the smoothing to be tried, standard deviations in degrees. Those above a quarter of
            the observed period are left out.
        neighborhood: [float] Smallest distance in degrees up to which the points decide on the width. For a wide
            smoothing it's three times the width.
        min_points: [int] At least so many points decide on the width. Otherwise the noise of a few points would make
            false steps where there are few observations.
        max_gap: [tuple] No curve is given further than 1.5 times the width of the smoothing from the nearest point.
            These are the smallest and the largest value of this limit in degrees.

    Return:
        [tuple] Arrays with the solar longitudes, the smooth rate, its standard error and the width of the smoothing.
            If the data don't show that the activity has changed, the rate is their mean and the width is infinite. None
            if there are fewer than 8 points.
    """

    elevation = np.full(len(sol), 90.0) if elevation is None else elevation
    camera_errors = np.zeros((len(sol), len(sol))) if camera_errors is None else camera_errors
    points = np.array([sol, rate, exposure, meteors, elevation], dtype=float)
    used = np.isfinite(points[0]) & np.isfinite(points[1]) & (points[2] > 0)
    sol, rate, exposure, meteors, elevation = points[:, used]

    if len(sol) < 8:
        return None

    # Statistical errors of the points, from the rate of a single meteor. For points without meteors this rate is taken
    #   from the others, because it's proportional to 1/exposure
    counted = meteors > 0
    single_rate = np.median((rate*exposure/np.maximum(meteors, 1))[counted])/exposure if counted.any() else rate
    single_rate = np.where(counted, rate/np.maximum(meteors, 1), single_rate)
    variance = count_scatter*np.maximum(meteors, 1)*single_rate**2

    # A few very long bins shouldn't dominate, so limit their weight
    exposure = np.minimum(exposure, 5*np.median(exposure))

    # Points share a part of their errors if they are close in time or if the same cameras observed. An error of the
    #   zenith exponent lasts for the whole season
    zenith_error = calculateZenithError(elevation)
    shared_error = COMMON_ERROR**2*np.exp(-0.5*(np.subtract.outer(sol, sol)/COMMON_ERROR_DURATION)**2)
    shared_error += np.outer(zenith_error, zenith_error) + camera_errors[np.ix_(used, used)]

    # An error which is the same for all points only scales the curve, and no width can reduce it. So choose the width
    #   with the errors relative to the mean of the season. Otherwise wide curves with a low maximum would be preferred
    mean_error = shared_error@exposure/exposure.sum()
    relative_error = shared_error - mean_error - mean_error[:, np.newaxis] + mean_error@exposure/exposure.sum()

    # Estimate the error of the curve at every point for every width (Mallows 1973). The points differ less from a curve
    #   which follows them closely, so the first term is too small by twice the covariance of the points and the curve.
    #   Add a bit more, so that a narrow smoothing isn't chosen because of the noise
    widths = widths[widths <= max(np.ptp(sol)/4, widths[0])]
    scores, curves = [], []
    for width in widths:
        weights = _smoothingWeights(sol, sol, exposure, width)
        fitted = weights@rate
        curves.append(fitted)
        covariance = np.diag(weights)*variance + fitted**2*(weights*relative_error).sum(axis=1)
        scores.append(exposure*((rate - fitted)**2 + SMOOTHING_PENALTY*covariance))

    # Find the best width around every point. The widths are compared step by step, using only the points which the
    #   wider one can reach. So an outburst doesn't narrow the smoothing far away
    distance = np.subtract.outer(sol, sol)
    reach = np.maximum(np.sort(np.abs(distance), axis=0)[min(min_points, len(sol) - 1)], neighborhood)
    total = np.zeros((len(widths), len(sol)))
    for i in range(1, len(widths)):
        nearby = np.maximum(1 - (distance/np.hypot(reach, 3*widths[i]))**2, 0)
        total[i] = total[i - 1] + (scores[i] - scores[i - 1])@nearby

    # Use it only if it's better than the best width for the whole season by more than the penalty for one additional
    #   parameter of the curve. Otherwise the noise of a few points would make steps in the quiet parts
    season = np.argmin(np.sum(scores, axis=1))
    nearby = np.maximum(1 - (distance/np.hypot(reach, 3*widths[season]))**2, 0)
    point_variance = exposure*(variance + curves[season]**2*np.diag(relative_error))
    penalty = SMOOTHING_PENALTY*(point_variance@nearby)/nearby.sum(axis=0)
    best = np.where(total[season] - total.min(axis=0) > penalty, np.argmin(total, axis=0), season)
    log_width = np.log(widths)[best]

    # Let the width change smoothly along the curve
    grid = np.arange(sol.min(), sol.max() + 0.01, 0.01)
    nearby = np.exp(-0.5*(np.subtract.outer(grid, sol)/(neighborhood/4))**2)
    width = np.exp(nearby@log_width/np.maximum(nearby.sum(axis=1), 1e-300))

    # Evaluate the curve
    weights = _smoothingWeights(grid, sol, exposure, width)
    smooth = np.maximum(weights@rate, 0)

    # Scatter of the points. Every point pulls the curve toward itself, which makes the differences smaller
    own_weight = np.diag(_smoothingWeights(sol, sol, exposure, np.interp(sol, grid, width)))
    scatter = np.abs(rate - np.interp(sol, grid, smooth))/(1 - np.minimum(own_weight, 0.9))

    # A point which is off by much more than its known error isn't wrong. The activity changed too fast for the curve
    known_variance = variance + rate**2*np.maximum(np.diag(relative_error), 0)
    scatter = np.minimum(scatter, 3*np.sqrt(known_variance))

    # The error of the curve follows from this scatter and from the shared errors. The scatter of a point which stands
    #   alone isn't known, but it can't be smaller than its statistical error
    error = np.sqrt((weights**2)@np.maximum(scatter**2, variance)
        + smooth**2*((weights@shared_error)*weights).sum(axis=1))

    # A few hours of observations often can't tell if the activity has changed. A curve would then only show the errors
    #   within these hours, so give the mean instead
    mean, mean_error, evidence = testConstantRate(rate, exposure, count_scatter*single_rate, shared_error,
        np.interp(sol, grid, smooth), own_weight.sum())
    if evidence < MIN_EVIDENCE:
        smooth, error, width = [np.full(len(grid), value) for value in (mean, mean_error, np.inf)]

    # Connect the ends of the curve across the gaps between the points, where the fitted lines would be extrapolated
    nearest = np.abs(np.subtract.outer(grid, sol)).min(axis=1)
    edges = np.r_[-np.inf, np.sort(sol), np.inf]
    following = np.searchsorted(edges, grid)
    in_gap = (edges[following] - edges[following - 1] > 2*width) & (nearest > 0.01)
    smooth[in_gap], error[in_gap] = [np.interp(grid[in_gap], grid[~in_gap], values[~in_gap])
        for values in (smooth, error)]

    # Don't draw the curve through long gaps
    no_data = nearest > np.clip(1.5*width, *max_gap)
    smooth[no_data], error[no_data] = np.nan, np.nan

    return grid, smooth, error, width


def testConstantRate(rate, exposure, noise, shared_error, fitted, parameters):
    """ Test if the rate has changed during the observations. With simulated constant rates the evidence is larger than
        MIN_EVIDENCE in less than 1% of the cases.

    Arguments:
        rate: [ndarray] Flux or ZHR of the points.
        exposure: [ndarray] Weights of the points, their time-area products.
        noise: [ndarray] Statistical variance of every point divided by the rate.
        shared_error: [ndarray] Covariance matrix of the errors which the points share, relative to the rate.
        fitted: [ndarray] Smooth curve at the points.
        parameters: [float] Effective number of parameters of this curve.

    Return:
        (mean, error, evidence):
            mean: [float] Mean rate, weighted with the exposure.
            error: [float] Standard error of the mean.
            evidence: [float] Evidence for a change, 2*ln(B) as in FluxIndex. It's positive if the curve describes the
                points better than a constant rate, although it has more parameters.
    """

    weights = exposure/exposure.sum()
    mean = weights@rate

    # There's nothing to compare without meteors
    if mean <= 0:
        return 0.0, 0.0, 0.0

    # Errors of the points if the rate was constant
    covariance = np.diag(noise*mean) + shared_error*mean**2
    error = np.sqrt(weights@covariance@weights)

    # Compare how well the best constant and the curve describe the points. The curve has to be better by more than its
    #   additional parameters can achieve by chance (Bayesian information criterion)
    inverse = np.linalg.inv(covariance)
    constant = (inverse@rate).sum()/inverse.sum()
    chi2_constant, chi2_curve = [(rate - model)@inverse@(rate - model) for model in (constant, fitted)]
    evidence = chi2_constant - chi2_curve - (parameters - 1)*np.log(len(rate))

    return mean, error, evidence


def findSmoothPeak(smooth, error):
    """ Find the highest point of a smooth activity curve and check that it's the maximum of the activity.

    Arguments:
        smooth: [ndarray] Smooth rate along the solar longitude, nan where there's no curve.
        error: [ndarray] Standard error of the smooth rate.

    Return:
        (peak, covered):
            peak: [int] Index of the highest point. A maximum which is higher but much more uncertain isn't used.
            covered: [bool] True if the curve falls by more than its error on both sides of this point before it ends.
                Otherwise the maximum of the activity can be outside of the observed period or in a gap.
    """

    # A constant rate has no maximum, so take the middle of the observations
    observed = np.flatnonzero(np.isfinite(smooth))
    if np.ptp(smooth[observed]) == 0:
        return int(observed[len(observed)//2]), False

    # The curve can be highest by chance where there are few observations. So take the point with the highest lower
    #   limit and go up to the maximum from there.
    heights = np.nan_to_num(np.pad(smooth, 1, constant_values=np.nan), nan=-np.inf)
    peak = int(np.nanargmax(smooth - error))
    for step in (-1, 1):
        while heights[peak + 1 + step] > heights[peak + 1]:
            peak += step

    # Take the part of the curve without gaps around the highest point
    gaps = np.flatnonzero(~np.isfinite(smooth))
    beg = gaps[gaps < peak].max(initial=-1) + 1
    end = gaps[gaps > peak].min(initial=len(smooth))

    # The curve has to fall on both sides
    significant = smooth[peak] - error[peak]
    covered = (smooth[beg:peak + 1].min() < significant) and (smooth[peak:end].min() < significant)

    return peak, bool(covered)


def findMaximumPeriod(smooth, peak, fraction=0.9):
    """ Find the period around the maximum in which the activity stays close to it.

    Arguments:
        smooth: [ndarray] Smooth rate along the solar longitude, nan where there's no curve.
        peak: [int] Index of the maximum.

    Keyword arguments:
        fraction: [float] Smallest rate in this period relative to the maximum.

    Return:
        (beg, end): [tuple of ints] Indices of the first and the last point of the period.
    """

    outside = np.flatnonzero(~(smooth >= fraction*smooth[peak]))

    return int(outside[outside < peak].max(initial=-1) + 1), int(outside[outside > peak].min(initial=len(smooth)) - 1)


def measureCountScatter(meteors, exposure):
    """ Measure how much more the numbers of meteors scatter than independent counts. One meteor is often recorded
        by several cameras with overlapping fields, and each of them counts it.

    Arguments:
        meteors: [ndarray] Numbers of meteors of all cameras in successive short intervals.
        exposure: [ndarray] Time-area products of these intervals.

    Return:
        [float] Variance of the numbers of meteors relative to independent counts, at least 1.
    """

    meteors, exposure = np.asarray(meteors, dtype=float), np.nan_to_num(np.asarray(exposure, dtype=float))

    # The activity doesn't change between two successive intervals, so they share their meteors like their exposures
    total = meteors[:-1] + meteors[1:]
    share = exposure[:-1]/np.maximum(exposure[:-1] + exposure[1:], 1e-30)
    similar = (share > 0.2) & (share < 0.8)

    # Compare the differences with those of independent counts
    expected = np.sum((total*share*(1 - share))[similar])
    if expected < 10:
        return 1.0

    return max(1.0, np.sum((meteors[:-1] - share*total)[similar]**2)/expected)



def fluxBatch(
        config, shower_code, mass_index, dir_params, 
        ref_ht=-1, atomic_bin_duration=5, ci=0.95, 
        min_meteors=50, min_tap=2, min_bin_duration=0.5, max_bin_duration=12, 
        compute_single=False, metadata_dir=None, cpu_cores=1,
        diurnal_correction=False, diurnal_bandwidth=0.05, cache_path=None, block_geometry=False,
        measure_index=True, index_reference=None, camera_table=None):
    """ Compute flux by combining flux measurements from multiple stations.
    
    Arguments:
        shower_code: [str] Three letter IAU shower code (or whatever is defined in the flux table).
        mass_index: [float] Differential mass index of the shower.
        dir_params: [list] A list of lists, per input directory:
            (night_dir_path, time_intervals, binduration, binmeteors, fwhm)
            - night_dir_path - path to the night directory
            - time_intervals - (dt_beg, dt_end) pairs, if None automatically computed intervals will be taken
            - binduration - for single-station fluxes only
            - binmeteors - for single-station fluxes only
            - fwhm - manual star FWHM, if not computed in CALSTARS files. None to take a default value
            - ratio_threshold - star match ratio for determining cloudiness. None to take a default value

    Keyword arguments:
        ref_ht: [float] Reference height for the collection area (in km). If -1, a velocity dependent height
            model will be used.
        atomic_bin_duration: [float] Duration of the elemental bins (in minutes). 5 minutes by default.
        ci: [float] Confidence interval for calculating the flux error bars (from 0 to 1)
        min_meteors: [int] Minimum number of meteors to have in a bin
        min_tap: [float] Minimum time area product in 1000 km^2*h.
        min_bin_duration: [float] Minimum bin duration in hours.
        max_bin_duration: [float] Maximum bin duration in hours.
        compute_single: [bool] Compute single-station flux. False by default.
        cache_path: [str] Optional local SQLite file for decoded fixed-bin tables.
        metadata_dir: [str] A separate directory for flux metadata. If not given, the data directory will be
            used.
        cpu_cores: [int] Number of CPU cores to use. If -1, all available cores will be used. 1 by default.
        block_geometry: [bool] Compute the exposures from the limiting magnitude of the meteor detector in every part of
            the field, and measure the population index. False by default.
        measure_index: [bool] Measure the population index from the data and use it for the fluxes and the ZHR.
            It requires the per-block geometry. If False, the index of the given mass index is used. True by
            default.
        index_reference: [PopulationIndex] Index of this shower measured from all years. The level measured in a
            single year is less reliable, so this one is used instead if given.
        camera_table: [CameraTable] Recorded and expected numbers of meteors of all cameras, used for the factors of the
            cameras. It requires the per-block geometry. No factors are used if it's None.
        diurnal_correction: [bool] Overlay a filtered curve on the plot. Measurements stay unfiltered.
        diurnal_bandwidth: [float] Half-width of the plot notch in cycles per degree.
            0.05 by default.

    Returns:
        fbr: [FluxBatchResults] Computed flux and diagnostics, or None without observing intervals.
    """

    # Make the metadata directory, if given
    if metadata_dir is not None:
        if not os.path.exists(metadata_dir):
            mkdirP(metadata_dir)


    if cpu_cores < 0:
        cpu_cores = multiprocessing.cpu_count()

    # Go through all directories containing the flux data and prepare the time intervals
    print("Computing time intervals...")
    file_data = computeTimeIntervalsParallel(dir_params, cpu_cores=cpu_cores)

    # Load the shower object from the given shower code
    shower = loadShower(config, shower_code, mass_index, force_flux_list=True)

    # # Init the apparent speed
    # _, _, v_init = shower.computeApparentRadiant(0, 0, 2451545.0)

    # Override the mass index if given
    if mass_index is not None:
        shower.mass_index = mass_index



    print()
    print("Calculating fixed bins...")

    # Block tables always use the deterministic grid, independent of older station products.
    sol_bins, bin_datetime_yearly = calculateFixedBins(
        [time_interval for data in file_data for time_interval in data[3]],
        [] if block_geometry else [data[1] for data in file_data],
        shower,
        atomic_bin_duration=atomic_bin_duration,
        metadata_dir=metadata_dir, cache_path=cache_path
        )


    # Without a clear interval there is no grid on which to accumulate station measurements.
    if not len(sol_bins):
        return None

    # Compute the batch flux using multiple CPU cores
    print("Computing flux...")
    (
        all_fixed_bin_information, 
        single_fixed_bin_information, 
        single_station_flux, 
        summary_population_index,
    ) = computeBatchFluxParallel(
        file_data, 
        shower_code, 
        mass_index, 
        ref_ht,
        bin_datetime_yearly, 
        sol_bins, 
        ci, 
        compute_single, 
        metadata_dir, 
        cpu_cores=cpu_cores, cache_path=cache_path, block_geometry=block_geometry, compact=True
        )

    # The station exposures were computed using this population index. There are no stations if all of them were
    #   rejected.
    table_index = calculatePopulationIndex(getattr(shower, 'mass_index', np.nan))
    if len(summary_population_index):
        table_index = np.mean(summary_population_index)
    population_index = PopulationIndex(table_index)

    limit_tap = None
    camera_factors, camera_uncertainties = [], None
    if block_geometry:

        # The bins shouldn't depend on the measured index, so keep the exposures for the index in the shower table
        limit_tap = _aggregateFixedBins((row for _, row in single_fixed_bin_information), max(0, len(sol_bins) - 1),
            grid=sol_bins, block_geometry=True)[1]
        single_fixed_bin_information = applyIndexCurvature(single_fixed_bin_information)

        # Measure the index by comparing cameras which observed at the same time and refer the exposures to it
        if measure_index:
            population_index = PopulationIndex(table_index,
                collectCameraCounts(single_fixed_bin_information, sol_bins), reference=index_reference)
            single_fixed_bin_information = applyPopulationIndex(single_fixed_bin_information, sol_bins,
                population_index)
        else:
            population_index = PopulationIndex(table_index, table_error=0.0, systematic=0.0)
        print(population_index)

        # Some cameras always record fewer or more meteors than others. The index was measured without this, because the
        #   factors depend on the indices of the other showers.
        if camera_table is not None:
            single_fixed_bin_information, camera_factors, camera_uncertainties = applyCameraFactors(
                single_fixed_bin_information, camera_table, shower_code)

        # The fluxes of single stations were computed for a power law with the index in the shower table
        indices = population_index.evaluate([entry[1] for entry in single_station_flux])[0]
        for entry, index in zip(single_station_flux, indices):
            _, _, flux, flux_lower, flux_upper, _, limit = entry
            ratio = cumulativeFluxRatio(limit, table_index, curvature=0)/cumulativeFluxRatio(limit, index)
            entry[2:6] = flux*ratio, flux_lower*ratio, flux_upper*ratio, index

    # Combine station measurements on the common grid before applying the adaptive bin rules.
    num_meteors, time_area_product, means, diagnostic_weights = _aggregateFixedBins(
        (row for _, row in single_fixed_bin_information), max(0, len(sol_bins) - 1),
        grid=sol_bins, block_geometry=block_geometry)
    lm_m_data, rad_elev_data, rad_dist_data, ang_vel_data, v_init_data = means[:5]

    (
        comb_sol,
        comb_sol_tap_weighted,
        comb_sol_bins,
        comb_flux,
        comb_flux_lower,
        comb_flux_upper,
        comb_num_meteors,
        comb_ta_prod,
        comb_lm_m,
        comb_rad_elev,
        comb_rad_dist,
        comb_ang_vel,
        comb_v_init,
        *reference,
    ) = combineFixedBinsAndComputeFlux(
        sol_bins,
        num_meteors,
        time_area_product,
        lm_m_data,
        rad_elev_data,
        rad_dist_data,
        ang_vel_data,
        v_init_data,
        diagnostic_weights=diagnostic_weights,
        reference_mag=means[5] if block_geometry else None,
        ci=ci,
        min_tap=min_tap,
        min_meteors=min_meteors,
        min_bin_duration=min_bin_duration,
        max_bin_duration=max_bin_duration,
        limit_tap=limit_tap,
    )
    comb_sol = np.degrees(comb_sol)
    comb_sol_tap_weighted = np.degrees(comb_sol_tap_weighted)
    comb_sol_bins = np.degrees(comb_sol_bins)

    # Fixed bins without enough data are left out, so a combined bin doesn't always end where the next one starts
    combined_bins = findCombinedBins(sol_bins, num_meteors, time_area_product if limit_tap is None else limit_tap,
        min_meteors=min_meteors, min_tap=min_tap, min_bin_duration=min_bin_duration,
        max_bin_duration=max_bin_duration)
    cameras, camera_errors = combineCameras(single_fixed_bin_information, sol_bins, combined_bins,
        uncertainties=camera_uncertainties)

    # Join the fixed bins again to shorter ones for the smooth curve
    curve_data = combineFixedBinsAndComputeFlux(sol_bins, num_meteors, time_area_product, *means[:5],
        diagnostic_weights=diagnostic_weights, limit_tap=limit_tap, **CURVE_BINS)
    curve_bins = findCombinedBins(sol_bins, num_meteors, time_area_product if limit_tap is None else limit_tap,
        **CURVE_BINS)
    curve_points = {'sol': np.degrees(curve_data[1]), 'flux': curve_data[3], 'num_meteors': curve_data[6],
        'ta_prod': curve_data[7], 'rad_elev': curve_data[9],
        'camera_errors': combineCameras(single_fixed_bin_information, sol_bins, curve_bins,
            uncertainties=camera_uncertainties)[1]}

    # Evaluate the population index in every bin, with the same confidence interval as for the numbers of meteors
    comb_index, comb_index_lower, comb_index_upper = population_index.evaluate(comb_sol_tap_weighted,
        sigma=scipy.stats.norm.ppf(0.5 + ci/2))

    # An index at which the ZHR isn't defined isn't realistic
    comb_index_lower = np.maximum(comb_index_lower, np.minimum(comb_index, VISUAL_INDEX_RANGE[0]))
    comb_index_upper = np.minimum(comb_index_upper, np.maximum(comb_index, VISUAL_INDEX_RANGE[1]))


    # Widen the limits, because the same meteor is often counted by several cameras
    count_scatter = 1.0
    if block_geometry:
        count_scatter = measureCountScatter(num_meteors, time_area_product)
        count_bounds = np.array([poissonCountBounds(count/count_scatter, ci) for count in comb_num_meteors])
        exposure = np.where(comb_ta_prod > 0, comb_ta_prod, np.nan)
        comb_flux_lower, comb_flux_upper = 1e9*count_scatter*count_bounds.reshape(-1, 2).T/exposure

        # Add the errors of the single cameras and those which are common to all cameras observing at the time
        common_error = comb_flux*np.sqrt(COMMON_ERROR**2 + calculateZenithError(comb_rad_elev)**2
            + np.diag(camera_errors))
        common_error *= scipy.stats.norm.ppf(0.5 + ci/2)
        comb_flux_lower = np.maximum(comb_flux - np.hypot(comb_flux - comb_flux_lower, common_error), 0)
        comb_flux_upper = comb_flux + np.hypot(comb_flux_upper - comb_flux, common_error)
        print("Variance of the numbers of meteors relative to independent counts = {:.1f}".format(count_scatter))


    # Retain the original CSV column. The optional filter belongs only to the plot.
    comb_flux_nodiurnal = comb_flux.copy()

    # Compute the weighted mean initial velocity
    summary_v_init = np.sum(
        comb_v_init[~np.isnan(comb_v_init)]*comb_ta_prod[~np.isnan(comb_v_init)]) \
            /np.sum(comb_ta_prod[~np.isnan(comb_v_init)]
            )


    # Compute the mass limit at 6.5 mag
    mass_lim = massVerniani(6.5, summary_v_init/1000)

    # Compute the weighted mean meteor magnitude. The per-block geometry gives the mean over the whole field, which is
    #   the magnitude down to which the flux is measured. Otherwise only the center of the field is available.
    comb_lm_field = reference[0] if block_geometry else comb_lm_m
    lm_m_mean = np.sum(
        comb_lm_field[~np.isnan(comb_lm_field)]*comb_ta_prod[~np.isnan(comb_lm_field)]) \
            /np.sum(comb_ta_prod[~np.isnan(comb_lm_field)]
        )

    # Compute the mass limit at the mean meteor LM
    mass_lim_lm_m_mean = massVerniani(lm_m_mean, summary_v_init/1000)

    print("Mean TAP-weighted meteor limiting magnitude = {:.2f}M".format(lm_m_mean))
    print("                         limiting mass      = {:.2e} g".format(1000*mass_lim_lm_m_mean))

    # Compute the mean population index
    population_index_mean = table_index
    if population_index.measured and np.any(comb_ta_prod > 0):
        observed = comb_ta_prod > 0
        population_index_mean = np.average(comb_index[observed], weights=comb_ta_prod[observed])

    # Compute the flux conversion factor
    lm_m_to_6_5_factor = population_index_mean**(6.5 - lm_m_mean)
    lm_m_factor = comb_index**(6.5 - lm_m_mean) if population_index.measured else lm_m_to_6_5_factor

    # There are fewer bright meteors than a power law predicts
    if block_geometry:
        lm_m_to_6_5_factor = lm_m_to_6_5_factor/cumulativeFluxRatio(lm_m_mean, 1.0)
        lm_m_factor = lm_m_factor/cumulativeFluxRatio(lm_m_mean, 1.0)

    # Compute the flux to the mean meteor limiting magnitude
    comb_flux_lm_m = comb_flux/lm_m_factor
    comb_flux_lm_m_lower = comb_flux_lower/lm_m_factor
    comb_flux_lm_m_upper = comb_flux_upper/lm_m_factor


    # Compute the ZHR. The per-block geometry gives the flux in the magnitudes of the cameras, not in visual ones.
    flux_to_zhr = calculateZHR
    if block_geometry:
        visual_offset = visualMagOffset(summary_v_init)
        flux_to_zhr = functools.partial(calculateVisualZHR, visual_offset=visual_offset)

    zhr_index = comb_index if population_index.measured else population_index_mean
    comb_zhr = flux_to_zhr(comb_flux, zhr_index)
    comb_zhr_lower = flux_to_zhr(comb_flux_lower, zhr_index)
    comb_zhr_upper = flux_to_zhr(comb_flux_upper, zhr_index)


    # Store the results into a structure
    flux_batch_results = FluxBatchResults(
        # Shower object
        shower,
        # Input parameters used to compute the flux
        ref_ht, atomic_bin_duration, ci, min_meteors, min_tap, min_bin_duration, max_bin_duration, 
        compute_single,
        # Diurnal correction parameters
        diurnal_correction, diurnal_bandwidth,
        # Solar longitude bins
        sol_bins, bin_datetime_yearly, comb_sol, comb_sol_tap_weighted, comb_sol_bins, 
        # Per fixed bin numers and TAP
        num_meteors, time_area_product,
        # Flux data products
        comb_flux_nodiurnal, # before diurnal correction, if applied
        comb_flux, comb_flux_lower, comb_flux_upper, 
        comb_flux_lm_m, comb_flux_lm_m_lower, comb_flux_lm_m_upper, 
        comb_zhr, comb_zhr_lower, comb_zhr_upper,
        # TAP-averaged parameters per bin
        comb_ta_prod, comb_num_meteors, comb_rad_elev, comb_rad_dist, comb_lm_m, comb_ang_vel,
        # Mag/mass limit information
        lm_m_mean, lm_m_to_6_5_factor, mass_lim, mass_lim_lm_m_mean,
        # Supplementary information
        summary_v_init, summary_population_index, population_index_mean, single_fixed_bin_information,
        single_station_flux)

    # Variance of the numbers of meteors relative to independent counts, included in the limits of the rates
    flux_batch_results.count_scatter = count_scatter

    # Population index along the activity and the true end of every bin
    flux_batch_results.population_index = population_index
    flux_batch_results.comb_index = comb_index
    flux_batch_results.comb_index_lower = comb_index_lower
    flux_batch_results.comb_index_upper = comb_index_upper
    flux_batch_results.combined_bins = combined_bins
    flux_batch_results.comb_sol_bin_ends = np.degrees(np.asarray(sol_bins)[combined_bins[:, 1]])
    flux_batch_results.comb_num_cameras = cameras
    flux_batch_results.camera_errors = camera_errors
    flux_batch_results.curve_points = curve_points

    # Smallest exposure of every bin. The limit was compared with the exposures for the index in the shower table, so
    #   refer it to the exposures which are reported.
    flux_batch_results.comb_min_tap = np.full(len(combined_bins), min_tap, dtype=float)
    if limit_tap is not None:
        used, compared = [np.array([np.nansum(tap[beg:end]) for beg, end in combined_bins])
            for tap in (time_area_product, limit_tap)]
        flux_batch_results.comb_min_tap *= np.divide(used, compared, out=np.ones(len(used)), where=compared > 0)

    # Numbers of meteors of the cameras in this season, for the factors in other seasons
    flux_batch_results.camera_factors = camera_factors
    flux_batch_results.camera_uncertainties = camera_uncertainties
    flux_batch_results.camera_counts = None
    if camera_factors:
        flux_batch_results.camera_counts = countExpectedMeteors(single_fixed_bin_information, camera_factors, sol_bins,
            flux_batch_results.smoothCurve(comb_flux))

    if block_geometry:

        # Difference between the visual and the camera magnitudes, used for the ZHR
        flux_batch_results.visual_offset = visual_offset

        # Mean limiting magnitude of the cameras over the field
        flux_batch_results.comb_reference_mag = reference[0]

        # Compute how the fluxes and the ZHR would change within the limits of the population index. The number of
        #   meteors stays the same, while the exposure at +6.5 changes. The index has the least influence on the flux
        #   at the limiting magnitude for the zenith.
        limits = [(comb_flux, comb_flux_lm_m, comb_zhr)]
        zenith_limit = reference[0] - entryAngleLoss(comb_rad_elev, FluxConfig())
        for index_limit in (comb_index_lower, comb_index_upper):
            flux_limit = comb_flux*(index_limit/comb_index)**(6.5 - zenith_limit)
            limits.append((flux_limit, flux_limit*cumulativeFluxRatio(lm_m_mean, index_limit),
                flux_to_zhr(flux_limit, index_limit)))

        # The ZHR can have a minimum between the limits, so the range also has to include the used index
        lower, upper = np.fmin.reduce(limits), np.fmax.reduce(limits)
        flux_batch_results.comb_flux_index_lower, flux_batch_results.comb_flux_index_upper = lower[0], upper[0]
        flux_batch_results.comb_flux_lm_m_index_lower = lower[1]
        flux_batch_results.comb_flux_lm_m_index_upper = upper[1]
        flux_batch_results.comb_zhr_index_lower, flux_batch_results.comb_zhr_index_upper = lower[2], upper[2]

    return flux_batch_results



# Month names used on the date axis (fixed so the labels don't depend on the system locale)
DATE_AXIS_MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def solToDatetime(sol_deg, dt_ref, sol_ref_deg):
    """ Find the datetime of the given solar longitude which is closest to the reference epoch.

    Arguments:
        sol_deg: [float] Solar longitude (deg), J2000.
        dt_ref: [datetime] Reference epoch.
        sol_ref_deg: [float] Solar longitude at the reference epoch (deg).

    Return:
        [datetime] Datetime (UTC) of the given solar longitude.
    """

    # Wrap the difference to +/-180 deg so showers crossing 0/360 resolve to the nearest epoch
    dsol = (sol_deg - sol_ref_deg + 180)%360 - 180

    # Guess the time using the mean solar motion, then refine it with the exact inversion (the guess only
    #   needs to be within a month)
    dt_guess = jd2Date(datetime2JD(dt_ref) + dsol/360*365.24219, dt_obj=True)
    jd = solLon2jdSteyaert(dt_guess.year, dt_guess.month, np.radians(sol_deg%360))

    return jd2Date(jd, dt_obj=True)


def datetimeToSolPlot(dt, sol_ref_deg):
    """ Compute the solar longitude of the given datetime, unwrapped to be within 180 deg of the reference
        solar longitude, so it falls in the plotted range.

    Arguments:
        dt: [datetime] Datetime (UTC).
        sol_ref_deg: [float] Reference solar longitude (deg).

    Return:
        [float] Solar longitude (deg).
    """

    # Compute the position of the Sun at the given time
    sol_deg = np.degrees(jd2SolLonSteyaert(datetime2JD(dt)))

    # Add or remove full revolutions so the value lands on the same part of the axis as the plotted data
    return sol_ref_deg + (sol_deg - sol_ref_deg + 180)%360 - 180


def computeDateAxisTicks(dt_beg, dt_end, max_labels=12, label_beg=None):
    """ Choose the UTC tick positions and labels for a date axis covering the given time range. The label
        step is chosen dynamically, from minutes for short outbursts to months for long showers.

    Arguments:
        dt_beg: [datetime] Beginning of the range (UTC).
        dt_end: [datetime] End of the range (UTC).

    Keyword arguments:
        max_labels: [int] Maximum number of labelled ticks. 12 by default.
        label_beg: [datetime] Ticks before this time are left unlabelled (e.g. to keep the labels clear of
            other text near the edge of the plot). None by default, in which case all ticks are labelled.

    Return:
        (major_dts, major_labels, minor_dts, axis_label):
            - major_dts: [list] Datetimes of the labelled ticks.
            - major_labels: [list] Tick labels.
            - minor_dts: [list] Datetimes of the unlabelled ticks.
            - axis_label: [str] Short label with the time scale and the year (or the date if no 00 UTC
                tick shows it).
    """

    # Make sure the time runs forward and compute the duration that needs to be covered with labels
    if dt_end < dt_beg:
        dt_beg, dt_end = dt_end, dt_beg

    span_minutes = (dt_end - dt_beg).total_seconds()/60

    # Label steps in minutes. Steps shorter than a day divide the day evenly so 00 UTC is always labelled.
    #   Longer steps are given as fixed days of the month so the labels don't shift from month to month.
    step_list = [
        (10, None), (15, None), (30, None), (60, None), (120, None), (180, None), (360, None), (720, None),
        (1*1440, list(range(1, 32))),
        (2*1440, list(range(1, 30, 2))),
        (5*1440, [1, 6, 11, 16, 21, 26]),
        (10*1440, [1, 11, 21]),
        (15*1440, [1, 15]),
        (30*1440, [1]),
    ]

    # Take the smallest step which doesn't produce too many labels (or the largest one available)
    step_minutes, month_days = step_list[-1]
    for step_minutes_temp, month_days_temp in step_list:
        if span_minutes/step_minutes_temp <= max_labels:
            step_minutes, month_days = step_minutes_temp, month_days_temp
            break

    # All ticks are counted from 00 UTC of the first day so they fall on round times
    day_beg = datetime.datetime(dt_beg.year, dt_beg.month, dt_beg.day)

    def _dateStr(dt):
        """ Format the calendar date as e.g. "Oct 23". """
        return "{:s} {:d}".format(DATE_AXIS_MONTHS[dt.month - 1], dt.day)

    def _timeRange(step):
        """ Generate datetimes between dt_beg and dt_end at the given step (timedelta) starting at 00 UTC. """

        # Step through round times from the start of the first day, keeping only those inside the range
        dt_list = []
        dt = day_beg
        while dt <= dt_end:
            if dt >= dt_beg:
                dt_list.append(dt)
            dt += step

        return dt_list


    # Labelled ticks mark the chosen step, unlabelled ticks fill in the finer divisions
    major_dts = []
    major_labels = []
    minor_dts = []

    # Time of day labels, with the date shown at 00 UTC
    if month_days is None:

        major_dts = _timeRange(datetime.timedelta(minutes=step_minutes))
        major_labels = [_dateStr(dt) if (dt.hour == 0) and (dt.minute == 0) else dt.strftime("%H:%M")
            for dt in major_dts]

        # Mark every hour if the labels are sparser than that
        if step_minutes > 60:
            minor_dts = [dt for dt in _timeRange(datetime.timedelta(hours=1)) if dt not in major_dts]

    # Date labels, with every 00 UTC marked
    else:

        day_list = _timeRange(datetime.timedelta(days=1))
        major_dts = [dt for dt in day_list if dt.day in month_days]
        major_labels = [_dateStr(dt) for dt in major_dts]

        # Skip the daily ticks for very long ranges where they would merge together
        if span_minutes <= 120*1440:
            minor_dts = [dt for dt in day_list if dt not in major_dts]


    # Ticks in the area which must stay clear of labels are kept, but without labels
    if label_beg is not None:
        minor_dts = sorted(minor_dts + [dt for dt in major_dts if dt < label_beg])
        major_labels = [label for dt, label in zip(major_dts, major_labels) if dt >= label_beg]
        major_dts = [dt for dt in major_dts if dt >= label_beg]


    # Show the year, or the date if no 00 UTC label shows it (this is done after removing the labels so the
    #   date is not lost if the only 00 UTC label was removed). A range crossing the New Year shows both.
    if dt_beg.year == dt_end.year:
        year_str = "{:d}".format(dt_beg.year)
    else:
        year_str = "{:d}/{:02d}".format(dt_beg.year, dt_end.year%100)

    if (month_days is None) and not any((dt.hour == 0) and (dt.minute == 0) for dt in major_dts):

        # Take the date of the first label, the range can begin just before 00 UTC on the previous day
        dt_date = major_dts[0] if major_dts else dt_beg
        axis_label = "UTC {:d} {:s}".format(dt_date.year, _dateStr(dt_date))

    else:
        axis_label = "UTC {:s}".format(year_str)

    return major_dts, major_labels, minor_dts, axis_label


def uniqueBinYears(bin_datetime_yearly):
    """ Return a sorted list of unique years covered by the fixed bins (several entries can belong to the
        same year).

    Arguments:
        bin_datetime_yearly: [list] Fixed bin datetimes, see calculateFixedBins.

    Return:
        [list] Years of the middle of each entry.
    """

    # Assign each entry to the year of its middle, so a shower crossing the New Year counts as one year
    year_list = []
    for (dt_bin_beg, dt_bin_end), _ in bin_datetime_yearly:

        dt_mid = jd2Date((datetime2JD(dt_bin_beg) + datetime2JD(dt_bin_end))/2, dt_obj=True)
        year_list.append(dt_mid.year)

    return sorted(set(year_list))


def addDateAxis(ax, dt_ref, sol_ref_deg, max_labels=12):
    """ Add a UTC date axis on top of a plot with solar longitude on the X axis. Only valid for a single
        year, as the time of a given solar longitude drifts between years.

    Arguments:
        ax: [Axes] Axis with the solar longitude (deg) on X.
        dt_ref: [datetime] Reference epoch which determines the year.
        sol_ref_deg: [float] Solar longitude at the reference epoch (deg).

    Keyword arguments:
        max_labels: [int] Maximum number of labelled ticks. 12 by default.

    Return:
        date_ax: [Axes] The date axis.
    """

    # Make a second X axis on top which shares the plot area but has its own ticks
    date_ax = ax.twiny()

    # Keep the dates smaller than the main axis labels so they don't compete with the title
    date_ax.tick_params(axis='x', which='major', labelsize='small')

    # Instead of a full axis label, put the time scale and the year in the top left corner, in line with
    #   the tick labels
    tick_offset = plt.rcParams['xtick.major.size'] + plt.rcParams['xtick.major.pad']
    corner_label = date_ax.annotate("", xy=(0, 1), xycoords='axes fraction', xytext=(-4, tick_offset),
        textcoords='offset points', ha='right', va='bottom', fontsize='small')

    def _updateTicks(ax_changed):
        """ Recompute the date ticks for the currently shown solar longitude range. """

        # Line up the date axis with the solar longitude axis
        x_min, x_max = ax_changed.get_xlim()
        date_ax.set_xlim(x_min, x_max)

        # Find the time range covered by the plot
        dt_beg = solToDatetime(x_min, dt_ref, sol_ref_deg)
        dt_end = solToDatetime(x_max, dt_ref, sol_ref_deg)

        # A label right at the left edge would run into the corner label, so keep only its tick
        label_beg = solToDatetime(x_min + 0.03*(x_max - x_min), dt_ref, sol_ref_deg)

        major_dts, major_labels, minor_dts, axis_label = computeDateAxisTicks(dt_beg, dt_end,
            max_labels=max_labels, label_beg=label_beg)

        # Place the ticks at the solar longitudes corresponding to the chosen times
        date_ax.set_xticks([datetimeToSolPlot(dt, sol_ref_deg) for dt in major_dts])
        date_ax.set_xticklabels(major_labels)
        date_ax.set_xticks([datetimeToSolPlot(dt, sol_ref_deg) for dt in minor_dts], minor=True)
        corner_label.set_text(axis_label)

    # Draw the dates for the initial plot range
    _updateTicks(ax)

    # Keep the dates in sync when the plot is zoomed in the interactive window
    ax.callbacks.connect('xlim_changed', _updateTicks)

    return date_ax


def _addHeadroom(ax, fraction=0.22):
    """ Extend the vertical axis at the top, so that the legend doesn't cover the data. """

    bottom, top = ax.get_ylim()
    if ax.get_yscale() == 'log':
        ax.set_ylim(bottom, top*(top/bottom)**fraction)
    else:
        ax.set_ylim(bottom, top + fraction*(top - bottom))


def _addPanelLegend(ax, side_ax):
    """ Combine the legends of both axes of a panel and put them in one row above the data. """

    lines, labels = ax.get_legend_handles_labels()
    side_lines, side_labels = side_ax.get_legend_handles_labels()

    for axis in (ax, side_ax):
        _addHeadroom(axis)

    side_ax.legend(lines + side_lines, labels + side_labels, loc='upper left', ncol=6, fontsize='small',
        columnspacing=1.2, handletextpad=0.5)


def _addTitle(ax, fbr, show_values=True):
    """ Write the name of the shower, the speed and the used mass and population index above the panel.

    Arguments:
        ax: [Axis] Plot axis.
        fbr: [FluxBatchResults]

    Keyword arguments:
        show_values: [bool] Write the speed and the indices. Only the name if False. True by default.
    """

    if not show_values:
        ax.set_title(fbr.shower.name_full)
        return None

    # Give the range of the measured index along the activity
    index = [fbr.population_index_mean]
    if fbr.population_index.measured:
        index = [np.nanmin(fbr.comb_index), np.nanmax(fbr.comb_index)]
    formatRange = lambda values: " - ".join(np.unique(["{:.2f}".format(value) for value in values]))

    ax.set_title("{:s}, v = {:.1f} km/s, s = {:s}, r = {:s}{:s}".format(fbr.shower.name_full, fbr.v_init/1000,
        formatRange([calculateMassIndex(r) for r in index]), formatRange(index),
        " (measured)" if fbr.population_index.measured else ""))


def _plotFluxPanel(ax, fbr, publication_quality=False):
    """ Plot the flux to +6.5 magnitude and to the limiting magnitude of the cameras.

    Arguments:
        ax: [Axis] Plot axis.
        fbr: [FluxBatchResults]

    Keyword arguments:
        publication_quality: [bool] Leave out the grid and the title.
    """

    sol = fbr.comb_sol_tap_weighted%360

    # Plotting weighted flux
    ax.errorbar(
        sol,
        fbr.comb_flux,
        yerr=[fbr.comb_flux - fbr.comb_flux_lower, fbr.comb_flux_upper - fbr.comb_flux],
        label="Weighted average flux at:\n" \
            + "LM = +6.5$^{\\mathrm{M}}$, " \
            + r"(${:s}$ g)".format(formatScientific(1000*fbr.mass_lim, 0)),
        c='k',
        marker='o',
        linestyle='none',
        zorder=4,
        capsize=3,
    )

    # Display the harmonic filter separately. Its values are not Poisson measurements.
    if fbr.diurnal_correction:
        filtered = stftNotchFilter(fbr.comb_sol_tap_weighted, fbr.comb_flux, bandwidth=fbr.diurnal_bandwidth)
        ax.plot(sol, filtered, color='tab:blue', label="Filtered +6.5 (display only)")

    # Plot the flux to the meteor LM
    ax.errorbar(
        sol,
        fbr.comb_flux_lm_m,
        yerr=[fbr.comb_flux_lm_m - fbr.comb_flux_lm_m_lower, fbr.comb_flux_lm_m_upper - fbr.comb_flux_lm_m],
        label="Flux (1/{:.2f}x) at:\n".format(fbr.lm_m_to_6_5_factor) \
            + "LM = {:+.2f}".format(fbr.lm_m_mean) + "$^{\\mathrm{M}}$, " \
            + r"(${:s}$ g)".format(formatScientific(1000*fbr.mass_lim_lm_m_mean, 0)),
        c='0.5',
        marker='o',
        linestyle='none',
        zorder=4,
        capsize=3,
    )

    ax.legend()

    # Set the minimum flux to 0
    ax.set_ylim(bottom=0)

    ax.set_ylabel("Flux (meteoroids / 1000 $\\cdot$ km$^2$ $\\cdot$ h)")

    if not publication_quality:

        # Add the grid
        ax.grid(color='0.9')
        _addTitle(ax, fbr)


def _addZHRAxis(ax, population_index):
    """ Add a ZHR axis on the right side of the flux plot. It's only valid for a constant population index.

    Arguments:
        ax: [Axis] Flux plot axis.
        population_index: [float]
    """

    if population_index <= 1.3:
        return None

    # The ZHR is proportional to the flux, so both axes can show the same points at round numbers
    zhr_ax = ax.twinx()
    zhr_ax.set_ylim(calculateZHR(ax.get_ylim(), population_index))
    zhr_ax.set_ylabel("ZHR at +6.5$^{\\mathrm{M}}$")


def _observedPeriodLimits(sol_beg, sol_end, margin=0.03):
    """ Limits of the longitude axis which show the whole observed period.

    Arguments:
        sol_beg: [float] Beginning of the period in degrees.
        sol_end: [float] End of the period in degrees, larger than the beginning also across 360 degrees.

    Keyword arguments:
        margin: [float] Space on both sides, relative to the duration of the period.

    Return:
        [tuple] The two limits. None for both if the period contains 360 degrees, because such a period is drawn at
            both ends of the axis.
    """

    if sol_beg//360 != sol_end//360:
        return None, None

    margin *= sol_end - sol_beg

    return sol_beg%360 - margin, sol_end%360 + margin


def computeModelRates(fbr, activity_model, sol):
    """ Compute the flux and the ZHR which are expected from the usual activity of a shower.

    The model gives the ZHR. The population index of the time is used to compute the flux from it.

    Arguments:
        fbr: [FluxBatchResults]
        activity_model: [ShowerActivityModel]
        sol: [ndarray] Solar longitudes (deg).

    Return:
        (flux_lm_m, zhr): [tuple of ndarrays] Flux at the mean limiting magnitude of the cameras, and the ZHR.
    """

    zhr = activity_model.evaluateZHR(sol)

    index = fbr.population_index_mean
    if fbr.population_index.measured:
        index = fbr.population_index.evaluate(sol)[0]

    # Compute the flux at +6.5 which gives this ZHR, and the part of it which the cameras see
    flux = zhr/calculateVisualZHR(1.0, index, fbr.visual_offset)

    return flux*cumulativeFluxRatio(fbr.lm_m_mean, index), zhr


def groupNeighbours(fbr, max_groups=150, min_meteors=50):
    """ Divide the bins into groups of neighbours, so that the error bars don't fill the graph of a whole season.

    Arguments:
        fbr: [FluxBatchResults]

    Keyword arguments:
        max_groups: [int] Number of groups which cover the activity period of the shower. 150 by default.
        min_meteors: [int] Groups with fewer meteors are continued. 50 by default.

    Return:
        groups: [list of lists] Indices of the bins in every group.
    """

    step = ((fbr.shower.lasun_end - fbr.shower.lasun_beg)%360)/max_groups
    beg, end = fbr.comb_sol_bins[:-1], fbr.comb_sol_bin_ends

    groups = [[0]]
    for i in range(1, len(beg)):

        # Begin a new group if the last one is complete, or if there was no data for a while
        group = groups[-1]
        is_complete = (end[i] - beg[group[0]] > step) and (np.sum(fbr.comb_num_meteors[group]) >= min_meteors)
        if is_complete or (beg[i] - end[group[-1]] > step):
            groups.append([i])
        else:
            group.append(i)

    return groups


def averageNeighbours(fbr, groups, rate, rate_limits):
    """ Average a flux or the ZHR in groups of bins.

    Arguments:
        fbr: [FluxBatchResults]
        groups: [list of lists] Indices of the bins in every group.
        rate: [ndarray] Flux or ZHR in every bin.
        rate_limits: [tuple] Lower and upper limits of the confidence interval.

    Return:
        (sol, rate, lower, upper): [tuple of ndarrays] Mean solar longitudes (deg), rates and their limits.
    """

    # Separate the errors due to the numbers of meteors from those of the cameras
    scatter = measureCountScatter(fbr.num_meteors, fbr.time_area_product)

    def countErrors(meteors):
        """ Errors of a number of meteors relative to it, below and above. """
        meteors = max(meteors, 1)
        limits = scatter*np.array(poissonCountBounds(meteors/scatter, fbr.ci))/meteors
        return np.abs(limits - 1)

    count_errors = np.array([countErrors(meteors) for meteors in fbr.comb_num_meteors]).T*rate
    camera_errors = np.sqrt(np.maximum(np.square([rate - rate_limits[0], rate_limits[1] - rate])
        - np.square(count_errors), 0))

    # Average everything with the time-area product. More meteors make the first error smaller, but neighbouring bins
    #   were observed by the same cameras.
    averages = []
    for group in groups:
        weights = fbr.comb_ta_prod[group]
        sol_mean, rate_mean, below, above = [np.average(values[group], weights=weights) for values in
            (fbr.comb_sol_tap_weighted, rate, camera_errors[0], camera_errors[1])]
        errors = np.hypot(countErrors(np.sum(fbr.comb_num_meteors[group]))*rate_mean, (below, above))
        averages.append((sol_mean, rate_mean, max(rate_mean - errors[0], 0), rate_mean + errors[1]))

    return np.array(averages).T


def _plotActivityPanel(ax, fbr, groups, rate, rate_limits, model, title, ylabel):
    """ Plot a flux or the ZHR for a wide audience: the measurements and the usual activity of the shower.

    Arguments:
        ax: [Axis] Plot axis.
        fbr: [FluxBatchResults]
        groups: [list of lists] Indices of the bins which are shown as one point.
        rate: [ndarray] Flux or ZHR.
        rate_limits: [tuple] Lower and upper limits of the confidence interval.
        model: [tuple] Solar longitudes (deg) and rates of the activity model. None if there is no model, then a
            smooth curve through the measurements is shown.
        title: [str] Text above the legend.
        ylabel: [str] Text for the axis.
    """

    sol_mean, rate_mean, lower, upper = averageNeighbours(fbr, groups, rate, rate_limits)
    ax.errorbar(sol_mean%360, rate_mean, yerr=[rate_mean - lower, upper - rate_mean], c=MEASURED_COLOR, marker='o',
        markersize=4, elinewidth=1, linestyle='none', zorder=4, label="Measured")

    # Use the smooth curve only if nothing is known about the usual activity
    label = "Usual activity (model)"
    if model is None:
        label = "Smooth curve"
        curve = fbr.smoothCurve(rate)
        if curve is not None:
            model = (np.where(np.diff(curve[0]%360, append=curve[0][-1]%360) < 0, np.nan, curve[0]%360), curve[1])

    highest = np.nanmax(rate_mean)
    if model is not None:
        ax.plot(*model, color='k', linewidth=1.8, zorder=5, label=label)
        highest = max(highest, np.nanmax(model[1]))

    # Long error bars of a few meteors would hide the activity
    ax.set_ylim(0, 1.2*highest)
    ax.set_ylabel(ylabel)
    ax.legend(title=title, alignment='left')
    ax.grid(color='0.9')


def _plotRatePanel(ax, fbr, rate, rate_limits, index_limits, label, ylabel, model=None, show_values=True):
    """ Plot a flux or the ZHR with the statistical errors and with the uncertainty due to the population index.

    Arguments:
        ax: [Axis] Plot axis.
        fbr: [FluxBatchResults]
        rate: [ndarray] Flux or ZHR.
        rate_limits: [tuple] Lower and upper limits for the number of meteors.
        index_limits: [tuple] Lower and upper limits for the uncertainty of the population index.
        label: [str] Text for the legend.
        ylabel: [str] Text for the axis.

    Keyword arguments:
        model: [tuple] Solar longitudes (deg) and rates of the activity model. None by default.
        show_values: [bool] Write the maximum of the smooth curve in the legend. True by default.
    """

    sol = fbr.comb_sol_tap_weighted

    # The uncertainty of the index is common to all points, so it's shown separately from the error bars
    ax.vlines(sol%360, *index_limits, color='tab:blue', alpha=0.25, linewidth=5, zorder=2,
        label="Uncertainty of the population index")
    curve = fbr.smoothCurve(rate)

    # Keep the single points in the background if there's a curve
    ax.errorbar(sol%360, rate, yerr=[rate - rate_limits[0], rate_limits[1] - rate], c='0.45' if curve else 'k',
        marker='o', markersize=3 if curve else 6, elinewidth=0.8 if curve else 1.5, linestyle='none', zorder=4,
        capsize=0 if curve else 3, label=label)

    # Smooth curve with its statistical error
    if curve:
        grid, smooth, error, width = curve
        peak, covered = findSmoothPeak(smooth, error)

        # Interrupt the curve where the solar longitude starts from zero again
        curve_sol = np.where(np.diff(grid%360, append=grid[-1]%360) < 0, np.nan, grid%360)
        ax.fill_between(curve_sol, smooth - error, smooth + error, color='tab:red', alpha=0.3, linewidth=0, zorder=5)
        if not show_values:
            curve_label = "Smooth curve"
        elif np.isinf(width[peak]):
            curve_label = "Mean {:.3g} $\\pm$ {:.2g}, no significant change".format(smooth[peak], error[peak])
        else:
            curve_label = "Smooth curve, {:s} {:.3g} at {:.2f}$^\\circ$ ({:.1f} h mean){:s}".format(
                "peak" if covered else "highest", smooth[peak], grid[peak]%360, 2.355*24.35*width[peak],
                "" if covered else ", maximum may be outside the data")
        ax.plot(curve_sol, smooth, color='tab:red', linewidth=1.8, zorder=6, label=curve_label)

    if model is not None:
        ax.plot(*model, color='k', linestyle='--', linewidth=1.2, zorder=7, label="Usual activity (model)")

    ax.legend()
    ax.set_ylim(bottom=0)
    ax.set_ylabel(ylabel)
    ax.grid(color='0.9')


def _plotMeasuredFluxPanel(ax, fbr, **kwargs):
    """ Plot the flux at the mean limiting magnitude of the cameras, which hardly depends on the population index.

    Arguments:
        ax: [Axis] Plot axis.
        fbr: [FluxBatchResults]

    Keyword arguments:
        kwargs: Options of _plotRatePanel.
    """

    _plotRatePanel(ax, fbr, fbr.comb_flux_lm_m,
        (fbr.comb_flux_lm_m_lower, fbr.comb_flux_lm_m_upper),
        (fbr.comb_flux_lm_m_index_lower, fbr.comb_flux_lm_m_index_upper),
        "Flux at the mean LM of the cameras, {:+.2f}".format(fbr.lm_m_mean) + "$^{\\mathrm{M}}$ " \
            + r"(${:s}$ g)".format(formatScientific(1000*fbr.mass_lim_lm_m_mean, 0)),
        "Flux (meteoroids / 1000 $\\cdot$ km$^2$ $\\cdot$ h)", **kwargs)


def _plotExtrapolatedFluxPanel(ax, fbr, **kwargs):
    """ Plot the flux at +6.5 magnitude, which strongly depends on the population index.

    Arguments:
        ax: [Axis] Plot axis.
        fbr: [FluxBatchResults]

    Keyword arguments:
        kwargs: Options of _plotRatePanel.
    """

    _plotRatePanel(ax, fbr, fbr.comb_flux, (fbr.comb_flux_lower, fbr.comb_flux_upper),
        (fbr.comb_flux_index_lower, fbr.comb_flux_index_upper),
        "Flux extrapolated to +6.5$^{\\mathrm{M}}$ " \
            + r"(${:s}$ g)".format(formatScientific(1000*fbr.mass_lim, 0)), "Flux at +6.5$^{\\mathrm{M}}$", **kwargs)


def _plotZHRPanel(ax, fbr, **kwargs):
    """ Plot the ZHR computed using the population index at the time of every point.

    Arguments:
        ax: [Axis] Plot axis.
        fbr: [FluxBatchResults]

    Keyword arguments:
        kwargs: Options of _plotRatePanel.
    """

    # The scale of the ZHR is not measured by the cameras, so state where it comes from
    _plotRatePanel(ax, fbr, fbr.comb_zhr, (fbr.comb_zhr_lower, fbr.comb_zhr_upper),
        (fbr.comb_zhr_index_lower, fbr.comb_zhr_index_upper),
        "ZHR from the flux, {:s}".format(describeVisualZHR(fbr.visual_offset)), "ZHR", **kwargs)


def _plotIndexPanel(ax, fbr, simple=False, model=None):
    """ Plot the measured population index and the curve used for the fluxes and the ZHR.

    Arguments:
        ax: [Axis] Plot axis.
        fbr: [FluxBatchResults]

    Keyword arguments:
        simple: [bool] Leave out the details which are only needed to check the measurement. False by default.
        model: [tuple] Solar longitudes (deg) and fluxes of the activity model, of which the maximum is marked. By
            default, the maximum of the smooth curve is marked.
    """

    index = fbr.population_index
    sigma = scipy.stats.norm.ppf(0.5 + fbr.ci/2)

    # The level of a single year and part of the world isn't reliable, so remove its deviation from the common level
    label = "Measured"
    if len(index.values) and not simple:
        scales = np.exp(-index.deviations)
        label += ", regions scaled by {:.2f} to {:.2f} to the same level".format(np.min(scales), np.max(scales))

    index_sol, log_index, errors = index.sol, index.values - index.deviations, index.errors
    if simple:

        # Average the measurements in 40 steps, because there are many of them if all years are used
        steps = np.floor((index_sol - np.min(index_sol, initial=0))/((fbr.shower.lasun_end
            - fbr.shower.lasun_beg)%360/40))
        weights = 1/errors**2
        index_sol, log_index, errors = np.reshape([(np.average(index_sol[steps == i], weights=weights[steps == i]),
            np.average(log_index[steps == i], weights=weights[steps == i]), np.sum(weights[steps == i])**-0.5)
            for i in np.unique(steps)], (-1, 3)).T

    # Plot the measurements, with bars showing the solar longitudes from which the cameras were taken
    values, lower, upper = [index.table_index*np.exp(log_index + k*sigma*errors) for k in (0, -1, 1)]
    ax.errorbar(index_sol%360, values, yerr=[values - lower, upper - values],
        xerr=None if simple else np.maximum([index.sol - index.beg, index.end - index.sol], 0),
        c=MEASURED_COLOR if simple else '0.5', marker='o', markersize=4, linestyle='none', linewidth=1, zorder=2,
        label=label)

    # Plot the curve between the first and the last bin
    sol = np.linspace(fbr.comb_sol_bins[0], fbr.comb_sol_bin_ends[-1], 500)
    curve, curve_lower, curve_upper = index.evaluate(sol, sigma=sigma)
    curve_color, curve_label = 'tab:blue', "Used, from all years" if index.reference is not None else "Used"
    if simple:
        curve_color, curve_label = 'k', "Model with {:.0f}% limits".format(100*fbr.ci)
    ax.fill_between(sol%360, curve_lower, curve_upper, color=curve_color, alpha=0.15 if simple else 0.25, linewidth=0,
        zorder=1)
    ax.plot(sol%360, curve, color=curve_color, linewidth=1.8 if simple else 1.5, zorder=3, label=curve_label)
    if not simple:
        ax.axhline(index.table_index, color='k', linestyle='--', linewidth=1, label="Shower table")

    # Mark the maximum of the activity to compare it with a change of the index, if it was observed
    activity = fbr.smoothCurve(fbr.comb_flux_lm_m) if model is None else model
    if activity is not None:
        activity_sol, smooth = activity[:2]
        peak, covered = (np.nanargmax(smooth), True) if model is not None else findSmoothPeak(smooth, activity[2])
        if covered:
            ax.axvline(activity_sol[peak]%360, color='tab:purple', linewidth=1.5, zorder=1,
                label="Activity maximum" if simple else "Activity maximum, flux above 90% shaded")

            # Leave out the shading if it would go across 0 deg
            beg, end = activity_sol[list(findMaximumPeriod(smooth, peak))]%360
            if beg < end:
                ax.axvspan(beg, end, color='tab:purple', alpha=0.15, linewidth=0, zorder=0)

    # Show the full range of the curve and of the measurements, but not of those from a few meteors or of the error bars
    shown = np.concatenate((values[errors < 0.3], curve_lower, curve_upper,
        [] if simple else [index.table_index]))
    lowest, highest = np.min(shown), np.max(shown)
    margin = 0.1*(highest - lowest)
    ax.set_ylim(max(lowest - margin, 1.0), highest + margin)
    ax.set_ylabel("Population index")
    ax.grid(color='0.9')

    # Show the corresponding mass indices on the right side
    mass_ax = ax.twinx()
    _addPanelLegend(ax, mass_ax)
    if simple:
        mass_ax.get_legend().get_frame().set_alpha(1)
    mass_ax.set_ylim(ax.get_ylim())
    mass_index = np.arange(1.0, 4.0, 0.1)
    positions = np.array([calculatePopulationIndex(s) for s in mass_index])
    visible = (positions >= ax.get_ylim()[0]) & (positions <= ax.get_ylim()[1])
    step = 1 + np.count_nonzero(visible)//7
    mass_ax.set_yticks(positions[visible][::step])
    mass_ax.set_yticklabels(["{:.1f}".format(s) for s in mass_index[visible][::step]])
    mass_ax.set_ylabel("Mass index")


def _plotCoveragePanel(ax, fbr):
    """ Plot the time-area product and the numbers of meteors and cameras.

    Arguments:
        ax: [Axis] Plot axis.
        fbr: [FluxBatchResults]
    """

    # Every bar covers only the time from which the data were taken
    beg = fbr.comb_sol_bins[:-1]
    width = fbr.comb_sol_bin_ends - beg
    ax.bar(beg%360, fbr.comb_ta_prod/1e9, width, align='edge', label='Time-area product (TAP)', color='0.65',
        edgecolor='0.45')

    # Show how the TAP is distributed within the bins, scaled to the height of the bar
    fixed_beg = np.degrees(fbr.sol_bins)
    for (start_idx, end_idx), tap in zip(fbr.combined_bins, fbr.comb_ta_prod/1e9):
        fixed_tap = fbr.time_area_product[start_idx:end_idx]
        if fixed_tap.max() > 0:
            ax.bar(fixed_beg[start_idx:end_idx]%360, fixed_tap/fixed_tap.max()*tap,
                np.diff(fixed_beg[start_idx:end_idx + 1]), align='edge', color='0.35', edgecolor='none', alpha=0.5,
                label=("Distribution within the bin" if start_idx == fbr.combined_bins[0][0] else None))

    # Plot the minimum time-area product as a horizontal line, or for every bin if it isn't the same everywhere
    sol_range = [np.min(fbr.comb_sol%360), np.max(fbr.comb_sol%360)]
    if np.all(fbr.comb_min_tap == fbr.min_tap):
        ax.hlines(fbr.min_tap, *sol_range, colors='k', linestyles='solid', label="Min. TAP")
    else:
        ax.hlines(fbr.comb_min_tap, beg%360, beg%360 + width, colors='k', linestyles='solid', label="Min. TAP")
    ax.set_ylabel("TAP (1000 $\\cdot$ km$^2$ $\\cdot$ h)")

    # Plot the number of meteors and cameras on the right axis
    side_ax = ax.twinx()
    side_ax.scatter(fbr.comb_sol_tap_weighted%360, fbr.comb_num_meteors, c='k', label='Meteors', s=8)
    side_ax.scatter(fbr.comb_sol_tap_weighted%360, fbr.comb_num_cameras, c='tab:orange', label='Cameras', s=8,
        marker='s')

    # Plot the minimum meteors line
    side_ax.hlines(fbr.min_meteors, *sol_range, colors='k', linestyles='--', label="Min. meteors")
    side_ax.set_yscale('log')
    side_ax.set_ylabel('Number')

    _addPanelLegend(ax, side_ax)


def _plotGeometryPanel(ax, fbr):
    """ Plot the position of the radiant and the illumination of the Moon.

    Arguments:
        ax: [Axis] Plot axis.
        fbr: [FluxBatchResults]
    """

    # Plot the radiant elevation and distance
    ax.scatter(fbr.comb_sol_tap_weighted%360, fbr.comb_rad_elev, label="Rad. elev. (TAP-weighted)", color='0.75',
        s=15, marker='s')
    ax.scatter(fbr.comb_sol_tap_weighted%360, fbr.comb_rad_dist, label="Rad. dist.", color='0.25', s=20, marker='x')
    ax.set_ylabel("Angle (deg)")

    ### Plot the illuminated part of the Moon per year ###

    moon_ax = ax.twinx()

    # Set line plot cycler
    line_cycler   = (
        cycler(color=["#E69F00", "#56B4E9", "#009E73", "#0072B2", "#D55E00", "#CC79A7", "#F0E442"]) +
        cycler(linestyle=["-", "--", "-.", ":", "-", "--", "-."])
        )

    moon_ax.set_prop_cycle(line_cycler)


    # Set up observer
    o = ephem.Observer()
    o.lat = str(0)
    o.long = str(0)
    o.elevation = 0
    o.horizon = '0:0'

    year_list = []
    for dt_range, dt_arr in fbr.bin_datetime_yearly:

        dt_bin_beg, dt_bin_end = dt_range
        dt_mid = jd2Date((datetime2JD(dt_bin_beg) + datetime2JD(dt_bin_end))/2, dt_obj=True)

        # Make sure the years are not repeated
        if dt_mid.year in year_list:
            continue

        year_list.append(dt_mid.year)

        moon_phases = []

        for dt in dt_arr:

            o.date = dt
            m = ephem.Moon()
            m.compute(o)

            moon_phases.append(m.phase)

        # Plot the illumination
        moon_ax.plot(np.degrees(fbr.sol_bins), moon_phases, label="{:d} Moon".format(dt_mid.year))

    moon_ax.set_ylabel("Moon illum. (%)")
    moon_ax.set_ylim([0, 100])

    _addPanelLegend(ax, moon_ax)

    ### ###


def _plotLimitPanel(ax, fbr):
    """ Plot the meteor limiting magnitude and the angular velocity.

    Arguments:
        ax: [Axis] Plot axis.
        fbr: [FluxBatchResults]
    """

    ### Plot the TAP-weighted limiting magnitude ###

    # The per-block geometry gives the mean over the field, for which the mean magnitude was computed too
    lm_ax = ax.twinx()
    comb_lm = getattr(fbr, 'comb_reference_mag', fbr.comb_lm_m)
    lm_ax.scatter(fbr.comb_sol_tap_weighted%360, comb_lm, label="Meteor LM", color='0.5', s=20)

    lm_ax.invert_yaxis()
    lm_ax.set_ylabel("Meteor LM")

    # Add one magnitude of buffer to every end, round to 0.5
    lm_min, lm_max = lm_ax.get_ylim()
    lm_ax.set_ylim(np.ceil(2*(lm_min))/2, np.floor(2*(lm_max))/2)


    # Plot the mean TAP-weighted meteor LM
    lm_ax.hlines(
        fbr.lm_m_mean,
        np.min(fbr.comb_sol%360),
        np.max(fbr.comb_sol%360),
        colors='k',
        alpha=0.5,
        linestyles='dashed',
        label="Mean meteor LM = {:+.2f}".format(fbr.lm_m_mean) + "$^{\\mathrm{M}}$",
    )

    ### ###


    # Plot the angular velocity
    ax.scatter(fbr.comb_sol_tap_weighted%360, fbr.comb_ang_vel, label="Angular velocity", color='0.0', s=30,
        marker='+')
    ax.set_ylabel("Ang. vel. (deg/s)")

    _addPanelLegend(ax, lm_ax)


def plotBatchFlux(fbr, dir_path, output_filename, only_flux=False, compute_single=False, show_plot=True,
    xlim_shower_limits=False, sol_marker=None, publication_quality=False, date_axis=True, activity_model=None,
    show_values=True):
    """ Make a plot showing the batch flux results. 

    The overview consists of the flux, the coverage, the position of the radiant and the limiting magnitude. The
    results of the per-block geometry have separate panels for the flux at the limiting magnitude of the cameras,
    the ZHR, the population index and the flux at +6.5, because they are not proportional if the index changes.
    
    Arguments:
        fbr: [FluxBatchResults object]
        dir_path: [str] Path to where the plot will be saved.
        output_filename: [str] Plot file name. .png will be added to it.

    Keyword arguments:
        only_flux: [bool] Only plot the flux graph, skip other metadata. False by default.
        compute_single: [bool] Also plot per-station single-station fluxes. False by default.
        show_plot: [bool] Show the plot on the screen. True by default.
        xlim_shower_limits: [bool] If True, set the plot x axis limits to the shower activity extent. False
            by default.
        sol_marker: [float] Plot a red vertical line on the flux plot at the given solar longitude (deg).
            None by default, in which case the marker will not be plotted.
        publication_quality: [bool] If True, make the plot publication quality with no grid, larger font,
            and only keeping the flux and TAP subplots, not the individual parameters. False by default.
        date_axis: [bool] Add a UTC date axis on top of the flux plot. It is only added if all data is from
            a single year. True by default.
        activity_model: [ShowerActivityModel] Usual activity of the shower, which is shown together with the
            measurements of the per-block geometry. None by default.
        show_values: [bool] Write the maxima, the speed and the indices in the graphs of the per-block geometry. True
            by default.
    """


    ### Init the plot ###

    plot_info = StationPlotParams()

    # Choose the panels and their relative heights
    block_geometry = hasattr(fbr, 'comb_reference_mag')
    panels = [('flux', 3)]
    if block_geometry:
        panels = [('flux', 2.4), ('zhr', 2.4)]

        if fbr.population_index.measured:
            panels.append(('index', 1.5))

        # The fluxes of single stations are only available for +6.5
        if compute_single or not only_flux:
            panels.append(('flux_6_5', 1.8))

    if not only_flux:

        panels.append(('coverage', 1.2))

        if not publication_quality:
            panels += [('geometry', 1), ('limit', 1)]

    # Every unit of height takes 1.6 inches
    heights = [height for _, height in panels]
    figsize = (15, max(5, 1.6*sum(heights)))

    # The simple graph is smaller, so its text can be read on a page
    simple = block_geometry and only_flux and not compute_single
    if simple:
        figsize = (12, 1.35*sum(heights))

    fig, axes = plt.subplots(nrows=len(panels), figsize=figsize, sharex=True, squeeze=False,
        gridspec_kw={'height_ratios': heights})
    axes = axes[:, 0]
    ax = {name: axis for (name, _), axis in zip(panels, axes)}


    # If the plot is for publication, set the plot parameters
    if publication_quality:

        plt.rcParams.update({'font.size': 16})
        plt.rcParams.update({'axes.labelsize': 16})
        plt.rcParams.update({'xtick.labelsize': 16})
        plt.rcParams.update({'ytick.labelsize': 16})
        plt.rcParams.update({'legend.fontsize': 16})
        plt.rcParams.update({'figure.autolayout': True})
        plt.rcParams.update({'axes.grid': False})

    ### ###


    # Plot single-station data
    if compute_single:

        ax_single = ax.get('flux_6_5', ax['flux'])

        for (station_id, sol_data, flux_lm_6_5_data, flux_lm_6_5_ci_lower_data, flux_lm_6_5_ci_upper_data, 
            *_) in fbr.single_station_flux:

            # plot data for night and interval
            plot_params = plot_info(station_id)

            # Plot the single-station flux line
            ax_single.plot(sol_data, flux_lm_6_5_data, linestyle='dashed', **plot_params)

            # Plot single-station error bars
            ax_single.errorbar(
                sol_data,
                flux_lm_6_5_data,
                color=plot_params['color'],
                alpha=0.5,
                capsize=5,
                zorder=3,
                linestyle='none',
                yerr=[
                    np.atleast_1d(flux_lm_6_5_data) - np.array(flux_lm_6_5_ci_lower_data),
                    np.array(flux_lm_6_5_ci_upper_data) - np.atleast_1d(flux_lm_6_5_data),
                ],
            )


    # If data was able to be combined, plot the weighted flux
    if len(fbr.comb_sol):

        # Compute the usual activity for the shown time
        flux_model, zhr_model = None, None
        if block_geometry and (activity_model is not None):
            sol_beg, sol_end = fbr.comb_sol_bins[0], fbr.comb_sol_bin_ends[-1]
            if xlim_shower_limits:
                sol_beg, sol_end = fbr.shower.lasun_beg, fbr.shower.lasun_end
            model_sol = sol_beg + np.linspace(0, (sol_end - sol_beg)%360, 1000)
            flux_model, zhr_model = [(np.where(model_sol%360 < sol_beg%360, np.nan, model_sol%360), rate)
                for rate in computeModelRates(fbr, activity_model, model_sol)]

        if simple:
            groups = groupNeighbours(fbr)
            _plotActivityPanel(ax['flux'], fbr, groups, fbr.comb_flux_lm_m,
                (fbr.comb_flux_lm_m_lower, fbr.comb_flux_lm_m_upper), flux_model, "Flux, as measured by GMN",
                "Flux to {:+.1f}".format(fbr.lm_m_mean) + "$^{\\mathrm{M}}$\n(meteoroids / 1000 km$^2$ h)")
            _plotActivityPanel(ax['zhr'], fbr, groups, fbr.comb_zhr, (fbr.comb_zhr_lower, fbr.comb_zhr_upper),
                zhr_model, "ZHR, calibrated with visual observations", "ZHR")
            if 'index' in ax:
                _plotIndexPanel(ax['index'], fbr, simple=True, model=flux_model)

        elif block_geometry:
            _plotMeasuredFluxPanel(ax['flux'], fbr, model=flux_model, show_values=show_values)
            _plotZHRPanel(ax['zhr'], fbr, model=zhr_model, show_values=show_values)
            if 'index' in ax:
                _plotIndexPanel(ax['index'], fbr)
            if 'flux_6_5' in ax:
                _plotExtrapolatedFluxPanel(ax['flux_6_5'], fbr, show_values=show_values)
            if not publication_quality:
                _addTitle(ax['flux'], fbr, show_values=show_values)

        # Both fluxes and the ZHR are proportional if they are computed with a constant index
        else:
            _plotFluxPanel(ax['flux'], fbr, publication_quality=publication_quality)
            _addZHRAxis(ax['flux'], fbr.population_index_mean)

        # Plot the marker
        if (sol_marker is not None) and not publication_quality:
            for name in (ax if simple else ['flux']):
                ax[name].axvline(x=sol_marker, color='r', linewidth=1)

        # Plot the remaining panels of the overview
        for name, plotPanel in [('coverage', _plotCoveragePanel), ('geometry', _plotGeometryPanel),
            ('limit', _plotLimitPanel)]:

            if name in ax:
                plotPanel(ax[name], fbr)


        axes[-1].set_xlabel("Solar longitude (deg)")


    # Set X axis limits
    if xlim_shower_limits:
        ax['flux'].set_xlim(fbr.shower.lasun_beg, fbr.shower.lasun_end)

    # Otherwise only show the time with observations. The curve of the Moon is longer than that. Single stations can
    #   have points outside of the combined bins, so then the limits are left as they are.
    elif block_geometry and len(fbr.comb_sol) and not compute_single:
        ax['flux'].set_xlim(*_observedPeriodLimits(fbr.comb_sol_bins[0], fbr.comb_sol_bin_ends[-1]))


    # Add the UTC date on top of the flux plot. Skip it for multi-year data because the time of a given
    #   solar longitude drifts between years.
    if date_axis and len(fbr.comb_sol) and (len(uniqueBinYears(fbr.bin_datetime_yearly)) == 1):

        # Take the reference epoch in the middle of the fixed bins
        dt_list = fbr.bin_datetime_yearly[0][1]
        ref_idx = len(dt_list)//2

        addDateAxis(ax['flux'], dt_list[ref_idx], np.degrees(fbr.sol_bins[ref_idx])%360,
            max_labels=(8 if publication_quality else 12))


    plt.tight_layout()

    fig_path = os.path.join(dir_path, output_filename + ".png")
    print("Figure saved to:", fig_path)
    plt.savefig(fig_path, dpi=300)

    # Also save a PDF file for publication-quality plots
    if publication_quality:

        fig_path = os.path.join(dir_path, output_filename + ".pdf")
        print("Figure saved to:", fig_path)
        plt.savefig(fig_path, format='pdf', dpi=300)


    if show_plot:
        plt.show()

    else:
        plt.clf()
        plt.close()



def saveBatchFluxCSV(fbr, dir_path, output_filename):
    """ Save the binned flux batch results to a CSV file. """

    # Write the computed weighted flux to disk
    if len(fbr.comb_sol):

        # The per-block geometry adds columns after the usual ones: format, name and values
        block_geometry = hasattr(fbr, 'comb_reference_mag')
        extra_columns = []
        if block_geometry:
            extra_columns = [
                ("{:.8f}", "Sol bin end (deg)", fbr.comb_sol_bin_ends),
                ("{:d}", "Cameras", fbr.comb_num_cameras),
                ("{:.2f}", "Mean LM of the field", fbr.comb_reference_mag),
                ("{:.3f}", "Population index", fbr.comb_index),
                ("{:.3f}", "Population index CI low", fbr.comb_index_lower),
                ("{:.3f}", "Population index CI high", fbr.comb_index_upper),
                ("{:.3f}", "Flux@+6.5M low for index CI", fbr.comb_flux_index_lower),
                ("{:.3f}", "Flux@+6.5M high for index CI", fbr.comb_flux_index_upper),
                ("{:.3f}", "Flux@{:+.2f}M low for index CI".format(fbr.lm_m_mean), fbr.comb_flux_lm_m_index_lower),
                ("{:.3f}", "Flux@{:+.2f}M high for index CI".format(fbr.lm_m_mean), fbr.comb_flux_lm_m_index_upper),
                ("{:.3f}", "ZHR low for index CI", fbr.comb_zhr_index_lower),
                ("{:.3f}", "ZHR high for index CI", fbr.comb_zhr_index_upper),
            ]

        data_out_path = os.path.join(dir_path, output_filename + ".csv")
        with open(data_out_path, 'w') as fout:
            fout.write("# Shower parameters:\n")
            fout.write("# Shower         = {:s}\n".format(fbr.shower.name))
            fout.write("# r              = {:.2f}\n".format(fbr.population_index_mean))
            fout.write("# s              = {:.2f}\n".format(calculateMassIndex(fbr.population_index_mean)))
            if block_geometry:
                r_source = "fixed" if fbr.population_index.fixed else "shower table"
                if fbr.population_index.reference is not None:
                    r_source = "measured from all years"
                elif fbr.population_index.measured:
                    r_source = "measured"
                fout.write("# r source       = {:s}\n".format(r_source))
                if not fbr.population_index.fixed:
                    fout.write("# r shower table = {:.2f}\n".format(fbr.population_index.table_index))
                fout.write("# Count variance = {:.2f} times that of independent counts (repeated detections)\n".format(
                    fbr.count_scatter))
                if fbr.camera_factors:
                    fout.write("# Camera factors = {:.2f} to {:.2f} for 90 % of the cameras\n".format(
                        *np.percentile(fbr.camera_factors, [5, 95])))
                fout.write("# Visual mag offset = {:.2f}\n".format(fbr.visual_offset))
                fout.write("# r curvature    = {:.2f} per mag, brighter than {:+.1f}M\n".format(INDEX_CURVATURE,
                    INDEX_REFERENCE_MAG))

                # Peaks of the smooth curves, because the highest single point is always too high
                for name, rate in [("flux@{:+.2f}M".format(fbr.lm_m_mean), fbr.comb_flux_lm_m), ("ZHR", fbr.comb_zhr)]:
                    curve = fbr.smoothCurve(rate)
                    if curve is not None:
                        curve_sol, smooth, error, width = curve
                        peak, covered = findSmoothPeak(smooth, error)
                        if np.isinf(width[peak]):
                            fout.write("# Mean {:s} = {:.3f} +/- {:.3f} from {:.2f} to {:.2f} deg, "
                                "no significant change\n".format(name, smooth[peak], error[peak], curve_sol[0]%360,
                                curve_sol[-1]%360))
                        else:
                            fout.write("# Smooth peak {:s} = {:.3f} +/- {:.3f} at {:.2f} deg, "
                                "smoothed over {:.1f} h{:s}\n".format(name, smooth[peak], error[peak],
                                curve_sol[peak]%360, 2.355*24.35*width[peak],
                                "" if covered else ", maximum may be outside the data"))

            fout.write("# m_lim @ +6.5M  = {:.2e} kg\n".format(fbr.mass_lim))
            fout.write("# Met LM mean    = {:.2e}\n".format(fbr.lm_m_mean))
            fout.write("# m_lim @ {:+.2f}M = {:.2e} kg\n".format(fbr.lm_m_mean, fbr.mass_lim_lm_m_mean))
            fout.write("# CI int.        = {:.1f} %\n".format(100*fbr.ci))
            fout.write("# Binning parameters:\n")
            fout.write("# Min. meteors     = {:d}\n".format(fbr.min_meteors))
            fout.write("# Min TAP          = {:.2f} x 1000 km^2 h\n".format(fbr.min_tap))
            fout.write("# Min bin duration = {:.2f} h\n".format(fbr.min_bin_duration))
            fout.write("# Max bin duration = {:.2f} h\n".format(fbr.max_bin_duration))
            fout.write("# Diurnal correction = False\n")
            if block_geometry:
                fout.write("# Geometry = {:s}\n".format(BLOCK_GEOMETRY))
            fout.write("# Diurnal bandwidth   = {:.2f} cycles/deg\n".format(fbr.diurnal_bandwidth))
            fout.write(
                "# Sol bin start (deg), Mean Sol (deg), TAP-weighted Sol (deg), "
                "Flux@+6.5M no diurnal corr, Flux@+6.5M (met / 1000 km^2 h), Flux CI low, Flux CI high, "
                "Flux@+{:.2f}M (met / 1000 km^2 h), Flux CI low, Flux CI high, ZHR, ZHR CI low, "
                "ZHR CI high, Meteor Count, Time-area product (corrected to +6.5M) (1000 km^2 h), "
                "Meteor LM, Radiant elev (deg), Radiat dist (deg), Ang vel (deg/s)".format(fbr.lm_m_mean)
                + "".join(", " + name for _, name, _ in extra_columns) + "\n"
            )
            for i, (
                _sol_bin_start,
                _mean_sol,
                _tap_weighted_sol,
                _flux_nodiurnal,
                _flux,
                _flux_lower,
                _flux_upper,
                _flux_lm,
                _flux_lm_lower,
                _flux_lm_upper,
                _zhr,
                _zhr_lower,
                _zhr_upper,
                _nmeteors,
                _tap,
                _lm_m,
                _rad_elev,
                _rad_dist,
                _ang_vel) \
            in enumerate(zip(
                    fbr.comb_sol_bins,
                    fbr.comb_sol,
                    fbr.comb_sol_tap_weighted,
                    fbr.comb_flux_nodiurnal,
                    fbr.comb_flux,
                    fbr.comb_flux_lower,
                    fbr.comb_flux_upper,
                    fbr.comb_flux_lm_m,
                    fbr.comb_flux_lm_m_lower,
                    fbr.comb_flux_lm_m_upper,
                    fbr.comb_zhr,
                    fbr.comb_zhr_lower,
                    fbr.comb_zhr_upper,
                    fbr.comb_num_meteors,
                    fbr.comb_ta_prod,
                    fbr.comb_lm_m,
                    fbr.comb_rad_elev,
                    fbr.comb_rad_dist,
                    fbr.comb_ang_vel
                    )):

                fout.write(
                    ("{:.8f},{:.8f},{:.8f},{:.3f},{:.3f},{:.3f},{:.3f},{:.3f},{:.3f},{:.3f},{:.3f},{:.3f},{:.3f},"
                    "{:d},{:.3f},{:.2f},{:.2f},{:.2f},{:.2f}").format(
                    _sol_bin_start,
                    _mean_sol,
                    _tap_weighted_sol,
                    _flux_nodiurnal,
                    _flux,
                    _flux_lower,
                    _flux_upper,
                    _flux_lm,
                    _flux_lm_lower,
                    _flux_lm_upper,
                    _zhr,
                    _zhr_lower,
                    _zhr_upper,
                    int(_nmeteors),
                    _tap/1e9,
                    _lm_m,
                    _rad_elev,
                    _rad_dist,
                    _ang_vel,
                    ) + "".join("," + fmt.format(values[i]) for fmt, _, values in extra_columns) + "\n")

            # The final edge has a longitude, and all other fields are empty.
            fout.write("{:.8f}".format(fbr.comb_sol_bins[-1]) + ","*(18 + len(extra_columns)) + "\n")

        return data_out_path


def stftNotchFilter(
    sol_lon, flux, harmonics=[1, 2, 3], bandwidth=0.1, base_freq=365.25/360
    ):
    """ Apply STFT-based harmonic notch filtering to the display curve.

    Arguments:
        sol_lon: [ndarray] 1D array of solar longitude in degrees.
        flux: [ndarray] Flux array (same length as time).

    Keyword arguments:
        harmonics: [list] List of harmonic multipliers (e.g. [1, 2, 3]).
        bandwidth: [float] Notch width around each harmonic frequency.
        base_freq: [float] Base frequency to multiply harmonics (default: 365.25/360).

    Return:
        flux_filtered: [ndarray] Filtered flux array (same length as time).

    """

    # Wrap longitudes on a copy so the filter cannot change the published coordinates.
    sol_lon = np.array(sol_lon, dtype=float, copy=True)
    if (len(sol_lon) < 2 or not np.all(np.isfinite(sol_lon)) or not np.all(np.isfinite(flux))
            or len(np.unique(sol_lon)) < 2):
        return flux.copy()

    # Create uniform samples in solar longitude (keep in mind that sol is periodic and wraps around)
    min_sol = np.min(sol_lon)
    max_sol = np.max(sol_lon)
    if (max_sol - min_sol) > 180:

        # If the range is larger than 180 degrees, we need to wrap around
        sol_lon[sol_lon < 180] += 360
        min_sol = np.min(sol_lon)
        max_sol = np.max(sol_lon)

    # Create a uniform grid of solar longitude values (sample with double the number of original points for 
    # better interpolation)
    sol_lon_uniform = np.linspace(min_sol, max_sol, 2*len(sol_lon))

    # Interpolate the flux data to the uniform solar longitude grid
    flux_uniform = scipy.interpolate.interp1d(sol_lon, flux, kind='linear')(sol_lon_uniform)

    # Remove NaN values from the interpolated flux data
    mask = ~np.isnan(flux_uniform)
    sol_lon_uniform = sol_lon_uniform[mask]
    flux_uniform = flux_uniform[mask]

    # After interpolation, if there are no valid points, skip filtering
    if len(sol_lon_uniform) == 0:
        return flux.copy()

    # Define the sampling frequency based on the time array
    fs = 1/np.median(np.diff(sol_lon_uniform))


    # Scale the minimum npreseg based on the number of samples in the uniform grid
    # This ensures that the STFT window size is appropriate for the data length
    # and the desired frequency resolution.
    # Round to the nearest power of 2 for better performance in STFT (celing to the next power of 2)

    # Choose nperseg / noverlap based on the size of sol_lon_uniform
    if len(sol_lon_uniform) < 32:
        
        # Too few points -> use the entire length as the window
        nperseg = len(sol_lon_uniform)
        noverlap = int(0.75*nperseg)

    else:
        # Enough points to choose a power-of-2 window (>= 32)
        raw_exp = np.log2(len(sol_lon_uniform)/10.0) + 1.0  # numpy.float64
        raw_exp = np.ceil(raw_exp)                          # still numpy.float64
        exp_i = int(raw_exp)                                # Python int
        min_perseg = max(2**exp_i, 32)                      # Python int >= 32
        nperseg = min(min_perseg, len(sol_lon_uniform))
        noverlap = int(0.75*nperseg)

    # Calculate the STFT of the flux data
    f_stft, t_stft, Zxx = scipy.signal.stft(
        flux_uniform,
        fs=fs, nperseg=nperseg, noverlap=noverlap, boundary='zeros'
        )

    # Calculate the frequencies for the harmonics
    notch_mask = np.zeros_like(f_stft, dtype=bool)
    for h in harmonics:
        f_h = h*base_freq
        notch_mask |= (f_stft >= f_h - bandwidth) & (f_stft <= f_h + bandwidth)

    # Calculate the magnitude of the STFT
    Zxx_mag = np.abs(Zxx)

    # For each frequency bin in your notch_mask, compute the local background
    Zxx_filtered = Zxx.copy()
    attenuation_factor = np.ones_like(Zxx_mag)

    for i, freq in enumerate(f_stft):
        if not notch_mask[i]:
            continue

        # Define a small "window" of bins around i (exclude i itself)
        start_lo = max(i - 10, 0)
        end_lo = max(i - 2, 0)
        start_hi = min(i + 3, len(f_stft))
        end_hi = min(i + 10, len(f_stft))
        window = np.r_[start_lo:end_lo, start_hi:end_hi]

        # If window is empty, skip attenuation for this bin
        if window.size == 0:
            continue

        # Compute the local background magnitude
        local_background = np.percentile(Zxx_mag[window, :], 25, axis=0)
        
        # Compute gain: bring magnitude toward the background level
        ratio = local_background / (Zxx_mag[i, :] + 1e-10)
        ratio = np.clip(ratio, 0.01, 1.0)  # Prevent amplification
        attenuation_factor[i, :] = ratio


    # Apply the notch filter in the frequency domain by using the attenuation factor
    Zxx_filtered *= attenuation_factor

    # Reconstruct the filtered signal using the inverse STFT
    _, flux_filtered_uniform = scipy.signal.istft(
                                            Zxx_filtered, 
                                            fs=fs, nperseg=nperseg, noverlap=noverlap, input_onesided=True
                                            )
    
    # Ensure output length matches the uniform grid
    flux_filtered_uniform = flux_filtered_uniform[:len(sol_lon_uniform)]
    
    # Resample the filtered flux data to the original solar longitude grid
    flux_filtered = scipy.interpolate.interp1d(sol_lon_uniform, flux_filtered_uniform, kind='linear')(sol_lon)

    # # Plot the original and interpolated data
    # plt.scatter(sol_lon, flux, label='Original Data', alpha=0.5)
    # plt.plot(sol_lon_uniform, flux_uniform, label='Interpolated Data', linewidth=2)

    # # Plot the filtered data
    # plt.scatter(sol_lon, flux_filtered, label='Filtered Data', alpha=0.5)
    # plt.plot(sol_lon_uniform, flux_filtered_uniform, label='Filtered Data', linewidth=2)
    # plt.xlabel("Solar Longitude (deg)")
    # plt.ylabel("Flux @+6.5M")
    # plt.show()

    # # Frequency spectrum plot of original vs filtered signal
    # fs_plot = 1 / np.median(np.diff(sol_lon))  # Effective sampling rate for the original grid
    # n = 2**int(np.ceil(np.log2(len(flux))))    # Zero-padded length for higher frequency resolution

    # fft_orig = np.abs(np.fft.fft(flux, n=n))
    # fft_filt = np.abs(np.fft.fft(flux_filtered, n=n))
    # freqs = np.fft.fftfreq(n, d=1/fs_plot)

    # # Plot only the positive frequencies
    # mask = freqs > 0
    # plt.figure(figsize=(10, 5))
    # plt.plot(freqs[mask], fft_orig[mask], label='Original Flux', alpha=0.7)
    # plt.plot(freqs[mask], fft_filt[mask], label='Filtered Flux', alpha=0.7)
    # plt.xlabel('Frequency (1/deg)')
    # plt.ylabel('Magnitude')
    # plt.title('Frequency Spectrum: Original vs Filtered')
    # plt.legend()
    # plt.grid(True)
    # plt.tight_layout()
    # plt.show()

    return flux_filtered






if __name__ == "__main__":

    # Pin the multiprocessing start method for consistent behavior across Python versions
    # (3.6-3.14). Must be done before any Process/Pool is created.
    setMultiprocessingStartMethod()

    import argparse

    # Init the command line arguments parser
    arg_parser = argparse.ArgumentParser(
        description="Compute multi-station and multi-year meteor shower flux from a batch file."
    )

    arg_parser.add_argument("batch_path", metavar="BATCH_PATH", type=str, help="Path to the flux batch file.")

    arg_parser.add_argument(
        "--output_filename",
        metavar="FILENAME",
        type=str,
        default='fluxbatch_output',
        help="Filename to export images and data (exclude file extensions), defaults to fluxbatch_output",
    )

    # NOTE: The CSV option is disabled for now, more work needs to be done to fully support it
    # arg_parser.add_argument(
    #     "-csv",
    #     action='store_true',
    #     help="If given, will read from the csv files defined with output_filename (defaults to fluxbatch_output)",
    # )

    arg_parser.add_argument(
        "--single",
        action='store_true',
        help="Show single-station fluxes.",
    )

    arg_parser.add_argument(
        "--onlyflux",
        action='store_true',
        help="Only plot the flux, without the additional plots.",
    )

    arg_parser.add_argument(
        "--minmeteors",
        type=int,
        default=30,
        help="Minimum meteors per bin. If this is not satisfied the bin will be made larger. Default = 30 meteors.",
    )

    arg_parser.add_argument(
        "--mintap",
        type=float,
        default=3,
        help="Minimum time-area product per bin. If this is not satisfied the bin will be made larger. Default = 3 x 1000 km^2 h.",
    )

    arg_parser.add_argument(
        "--minduration",
        type=float,
        default=0.5,
        help="Minimum time per bin in hours. If this is not satisfied the bin will be made larger. Default = 0.5 h.",
    )

    arg_parser.add_argument(
        "--maxduration",
        type=float,
        default=12,
        help="Maximum time per bin in hours. If this is not satisfied, the bin will be discarded. Default = 12 h.",
    )

    arg_parser.add_argument('--block-geometry', action='store_true',
        help='Compute the exposures from the limiting magnitude of the meteor detector in every part of the field, ' \
            'and measure the population index. See Guides/FluxGeometry.md.')

    arg_parser.add_argument('--camera-table', metavar='CSV', type=str,
        help="CSV file with the numbers of meteors which the cameras recorded in other seasons, compared to the "
            "numbers expected from all cameras. The exposure of every camera is multiplied by the ratio. If the batch "
            "only contains one season, its numbers are added to the file, which is created if it doesn't exist. This "
            "requires --block-geometry.")

    arg_parser.add_argument('--flux-cache', metavar='DB', type=str,
        help="Optional local SQLite file for reusing decoded fixed-bin ECSV tables across runs.")

    arg_parser.add_argument('-m', '--metadir', metavar='FLUX_METADATA_DIRECTORY', type=str,
        help="Path to a directory with flux metadata (ECSV files). If not given, the data directory will be used.")

    arg_parser.add_argument(
        "--cpucores",
        type=int,
        default=1,
        help="Number of CPU codes to use for computation. -1 to use all cores. 1 by default.",
    )

    # Parse the command line arguments
    fluxbatch_cml_args = arg_parser.parse_args()

    # The factors of the cameras are only defined for the exposures of the per-block geometry
    if (fluxbatch_cml_args.camera_table is not None) and not fluxbatch_cml_args.block_geometry:
        arg_parser.error("--camera-table requires --block-geometry")

    #########################


    # Only run in Python 3+
    if sys.version_info[0] < 3:
        print("The flux code can only run in Python 3+ !")
        sys.exit()


    ### Binning parameters ###

    # Confidence interval
    ci = 0.95

    # Base bin duration (minutes)
    atomic_bin_duration = 5

    # Minimum number of meteors in the bin
    min_meteors = fluxbatch_cml_args.minmeteors

    # Minimum time-area product (1000 km^2 h)
    min_tap = fluxbatch_cml_args.mintap

    # Minimum bin duration (hours)
    min_bin_duration = fluxbatch_cml_args.minduration

    # Maximum bin duration (hours)
    max_bin_duration = fluxbatch_cml_args.maxduration

    # Init the binning parameters into a container
    fb_bin_params = FluxBatchBinningParams(
        min_meteors=min_meteors, 
        min_tap=min_tap, 
        min_bin_duration=min_bin_duration, 
        max_bin_duration=max_bin_duration,
        )

    ### ###


    # Check if the batch file exists
    if not os.path.isfile(fluxbatch_cml_args.batch_path):
        print("The given batch file does not exist!", fluxbatch_cml_args.batch_path)
        sys.exit()

    dir_path = os.path.dirname(fluxbatch_cml_args.batch_path)

    shower_code = None

    # Load the default config file
    config = cr.Config()
    config = cr.parse(config.config_file_name)


    # NOTE: CSV option not supported
    # # If an input CSV file was not given, compute the data
    # if not fluxbatch_cml_args.csv:



    # Loading commands from batch file and collecting information to run batchFlux
    dir_params = []
    with open(fluxbatch_cml_args.batch_path) as f:

        # Parse the batch entries
        for line in f:
            line = line.replace("\n", "").replace("\r", "")

            if not len(line):
                continue

            if line.startswith("#"):
                continue

            flux_cml_args = fluxParser().parse_args(shlex.split(line, posix=0))
            (
                ftpdetectinfo_path,
                shower_code,
                mass_index,
                binduration,
                binmeteors,
                time_intervals,
                fwhm,
                ratio_threshold,
                ref_ht
            ) = (
                flux_cml_args.ftpdetectinfo_path,
                flux_cml_args.shower_code,
                flux_cml_args.massindex,
                flux_cml_args.binduration,
                flux_cml_args.binmeteors,
                flux_cml_args.timeinterval,
                flux_cml_args.fwhm,
                flux_cml_args.ratiothres,
                flux_cml_args.ht,
            )

            dir_params.append([ftpdetectinfo_path, time_intervals, binduration, binmeteors, fwhm, 
                ratio_threshold])




    # Load the numbers of meteors which the cameras recorded in other seasons
    camera_table = None
    if fluxbatch_cml_args.camera_table is not None:
        camera_table = CameraTable(fluxbatch_cml_args.camera_table)

    # Compute the batch flux
    fbr = fluxBatch(config, shower_code, mass_index, dir_params, ref_ht=ref_ht, ci=ci,
            atomic_bin_duration=atomic_bin_duration, min_meteors=fb_bin_params.min_meteors, 
            min_tap=fb_bin_params.min_tap, min_bin_duration=fb_bin_params.min_bin_duration, 
            max_bin_duration=fb_bin_params.max_bin_duration, compute_single=fluxbatch_cml_args.single,
            metadata_dir=fluxbatch_cml_args.metadir, cpu_cores=fluxbatch_cml_args.cpucores,
            cache_path=fluxbatch_cml_args.flux_cache, block_geometry=fluxbatch_cml_args.block_geometry,
            measure_index=(mass_index is None), camera_table=camera_table)


    # Do not replace earlier products when the requested interval has no measurements.
    if fbr is None or not len(fbr.comb_flux):
        sys.exit("No flux bins met the observing and binning criteria.")

    # Keep the numbers of this season for the factors of the cameras in other seasons
    if fbr.camera_counts is not None:
        camera_table.update(shower_code, *fbr.camera_counts)
        camera_table.save()

    ### Print camera tally
    print()

    # Save the per-camera tally results
    tally_string = reportCameraTally(fbr, top_n_stations=5)
    # print(tally_string)
    with open(os.path.join(dir_path, fluxbatch_cml_args.output_filename + "_camera_tally.txt"), 'w') as f:
        f.write(tally_string)

    ###

    # Show and save the batch flux plot
    plotBatchFlux(
        fbr, 
        dir_path,
        fluxbatch_cml_args.output_filename, 
        only_flux=fluxbatch_cml_args.onlyflux, 
        compute_single=fluxbatch_cml_args.single
        )

    # Save the results to a CSV file
    data_out_path = saveBatchFluxCSV(fbr, dir_path, fluxbatch_cml_args.output_filename)
    print("Data saved to:", data_out_path)


    # NOTE: CSV option not supported
    # # If a CSV files was given, load the fluxes from the disk
    # else:

    #     # get list of directories so that fixedfluxbin csv files can be found
    #     with open(fluxbatch_cml_args.batch_path) as f:
    #         # Parse the batch entries
    #         for line in f:
    #             line = line.replace("\n", "").replace("\r", "")

    #             if not len(line):
    #                 continue

    #             if line.startswith("#"):
    #                 continue

    #             flux_cml_args = fluxParser().parse_args(shlex.split(line, posix=0))
    #             shower_code = flux_cml_args.shower_code
    #             summary_population_index.append(calculatePopulationIndex(flux_cml_args.s))

    #     # Load data from single-station .csv file and plot it
    #     if fluxbatch_cml_args.single:
    #         dirname = os.path.dirname(fluxbatch_cml_args.batch_path)
    #         data1 = np.genfromtxt(
    #             os.path.join(dirname, fluxbatch_cml_args.output_filename + "_single.csv"),
    #             delimiter=',',
    #             dtype=None,
    #             encoding=None,
    #             skip_header=1,
    #         )

    #         station_list = []
    #         for stationID, sol, flux, lower, upper, _ in data1:
    #             plot_params = plot_info(stationID)

    #             ax[0].errorbar(
    #                 sol,
    #                 flux,
    #                 alpha=0.5,
    #                 capsize=5,
    #                 zorder=3,
    #                 linestyle='none',
    #                 yerr=[[flux - lower], [upper - flux]],
    #                 **plot_params
    #             )

    #     if os.path.exists(os.path.join(dirname, fluxbatch_cml_args.output_filename + "_combined.csv")):
    #         data2 = np.genfromtxt(
    #             os.path.join(dirname, fluxbatch_cml_args.output_filename + "_combined.csv"),
    #             delimiter=',',
    #             encoding=None,
    #             skip_header=1,
    #         )

    #         comb_sol_bins = data2[:, 0]
    #         comb_sol = data2[:-1, 1]
    #         comb_flux = data2[:-1, 2]
    #         comb_flux_lower = data2[:-1, 3]
    #         comb_flux_upper = data2[:-1, 4]
    #         comb_ta_prod = data2[:-1, 5]
    #         comb_num_meteors = data2[:-1, 6]
    #     else:
    #         comb_sol = []
    #         comb_sol_bins = []
    #         comb_flux = []
    #         comb_flux_lower = []
    #         comb_flux_upper = []
    #         comb_num_meteors = []
    #         comb_ta_prod = []


    # Save the single-station fluxes
    if fluxbatch_cml_args.single:

        data_out_path = os.path.join(dir_path, fluxbatch_cml_args.output_filename + "_single.csv")
        with open(data_out_path, 'w') as fout:
            fout.write(
                "# Station, Sol (deg), Flux@+6.5M (met/1000km^2/h), Flux lower bound, Flux upper bound, Population Index\n"
            )
            for entry in fbr.single_station_flux:
                print(entry)
                stationID, sol, flux, lower, upper, population_index = entry[:6]

                fout.write(
                    "{:s},{:.8f},{:.3f},{:.3f},{:.3f},{}\n".format(
                        stationID, sol, flux, lower, upper, population_index
                    )
                )
        print("Data saved to:", data_out_path)
