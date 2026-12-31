""" Fixed solar longitude bins of the flux (Utils.Flux.calculateFixedBins). """

import datetime
import os

import numpy as np

from RMS.Astrometry.Conversions import datetime2JD
from RMS.Routines.SolarLongitude import jd2SolLonSteyaert
from Utils.Flux import calculateFixedBins


class _Shower(object):
    name = "GEM"
    mass_index = 1.7


def _sol(dt):
    return jd2SolLonSteyaert(datetime2JD(dt))


def _binsOfInterval(sol_bins, dt_beg, dt_end):
    # The bins computeFlux keeps for one observing interval
    bin_filter_min = np.searchsorted(sol_bins, _sol(dt_beg), side='right') - 1
    bin_filter_max = np.searchsorted(sol_bins, _sol(dt_end), side='left') + 1
    return bin_filter_min, sol_bins[bin_filter_min:bin_filter_max]


def test_fixed_bins_cover_the_beginning_of_the_first_interval(tmp_path):
    # A night with one clear interval and no fixed bins file yet: the first bin edge must not be
    # after the beginning of the interval, or computeFlux finds no bin for it and saves empty tables
    dt_beg = datetime.datetime(2026, 12, 12, 1, 50, 28, 943000)
    dt_end = datetime.datetime(2026, 12, 12, 12, 50, 27, 203000)

    sol_bins, bin_datetime_list = calculateFixedBins([(dt_beg, dt_end)], [str(tmp_path)], _Shower())

    assert sol_bins[0] <= _sol(dt_beg) < sol_bins[1]
    assert sol_bins[-2] <= _sol(dt_end) <= sol_bins[-1]

    bin_filter_min, interval_bins = _binsOfInterval(sol_bins, dt_beg, dt_end)
    assert bin_filter_min == 0

    # The bins span the interval, with no more than the two partial bins at its ends on top
    sol_delta = 2*np.pi/60/24/365.24219*5
    span = (_sol(dt_end) - _sol(dt_beg))/sol_delta
    assert span <= len(interval_bins) - 1 <= span + 2

    # One datetime per edge, and the first one is not after the beginning of the interval
    (year_start, year_end), bin_datetimes = bin_datetime_list[0]
    assert len(bin_datetimes) == len(sol_bins)
    assert year_start <= dt_beg


def test_fixed_bins_stay_on_the_same_grid(tmp_path):
    # The edges are fixed in solar longitude, whatever the interval: every station and every night
    # must land on the same ones
    sol_delta = 2*np.pi/60/24/365.24219*5

    for dt_beg in (datetime.datetime(2026, 12, 12, 1, 50, 28), datetime.datetime(2026, 12, 12, 3, 7, 1)):

        dt_end = dt_beg + datetime.timedelta(hours=4)
        sol_bins, _ = calculateFixedBins([(dt_beg, dt_end)], [str(tmp_path)], _Shower())

        assert np.allclose(np.diff(sol_bins), sol_delta)
        assert np.allclose(np.round(sol_bins/sol_delta), sol_bins/sol_delta, atol=1e-6)


def test_fixed_bins_second_interval_of_the_night(tmp_path):
    # Two clear intervals: both find their bins in the night's edges
    intervals = [
        (datetime.datetime(2026, 12, 12, 1, 50, 28), datetime.datetime(2026, 12, 12, 4, 0, 0)),
        (datetime.datetime(2026, 12, 12, 6, 30, 0), datetime.datetime(2026, 12, 12, 12, 50, 27)),
    ]

    sol_bins, _ = calculateFixedBins(intervals, [str(tmp_path)], _Shower())

    for dt_beg, dt_end in intervals:
        bin_filter_min, interval_bins = _binsOfInterval(sol_bins, dt_beg, dt_end)
        assert bin_filter_min >= 0
        assert len(interval_bins) >= 2
        assert interval_bins[0] <= _sol(dt_beg)
        assert interval_bins[-1] >= _sol(dt_end)
