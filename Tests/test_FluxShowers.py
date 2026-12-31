""" Tests for the selection of the active showers from the flux shower table. """

import datetime

import numpy as np
import pytest

import RMS.ConfigReader as cr
from RMS.Formats.Showers import FluxShowers, Shower


def makeShower(name, sol_beg, sol_max, sol_end, year):
    """ Table entry of a shower with the given activity period. """

    return Shower([1, name, name, sol_beg, sol_max, sol_end, 100.0, 0.0, 20.0, 0.0, 40.0, 0.0, year, sol_max, 50,
        0.2, 0.2, 2.5, 95.0, 1.0, "{}"])


@pytest.fixture
def activeCodes():
    """ Function which returns the codes of the active showers in the 12 hours after the given time. """

    flux_showers = FluxShowers.__new__(FluxShowers)
    flux_showers.showers = [
        makeShower("GEM", 243.0, 262.2, 270.0, "annual"),
        makeShower("oJBO2022", 88.0, 92.4, 99.0, "2022"),
        makeShower("oVOL2025", 274.8, 279.4, 281.9, "2025"),
        makeShower("XYZ", 350.0, 2.0, 12.0, "annual"),
        makeShower("oXYZ2024", 350.0, 2.0, 12.0, "2024")]

    def run(*date, **kwargs):
        dt_beg = datetime.datetime(*date)
        active_showers = flux_showers.activeShowers(dt_beg, dt_beg + datetime.timedelta(hours=12), **kwargs)
        return [shower.name for shower in active_showers]

    return run


@pytest.mark.parametrize("use_zhr_threshold", [False, True])
def test_outburst_only_in_its_year(activeCodes, use_zhr_threshold):
    """ A one-year entry is only used in its year, however the activity period is determined. """

    assert activeCodes(2022, 6, 24, 0, use_zhr_threshold=use_zhr_threshold) == ["oJBO2022"]

    for year in (2021, 2023, 2026):
        assert activeCodes(year, 6, 24, 0, use_zhr_threshold=use_zhr_threshold) == []

    # The annual showers return every year
    for year in (2021, 2022, 2026):
        assert activeCodes(year, 12, 13, 18, use_zhr_threshold=use_zhr_threshold) == ["GEM"]


def test_season_across_new_year(activeCodes):
    """ The nights after New Year belong to the season of the maximum in December. """

    for date in [(2025, 12, 27, 6), (2025, 12, 31, 18), (2026, 1, 1, 6), (2026, 1, 1, 18)]:
        assert activeCodes(*date) == ["oVOL2025"]

    # The season before had its last nights in January of the same calendar year
    for date in [(2025, 1, 1, 6), (2024, 12, 30, 6), (2026, 12, 30, 6), (2027, 1, 1, 6)]:
        assert activeCodes(*date) == []


def test_activity_across_zero_longitude(activeCodes):
    """ A shower which is active around the March equinox is found before and after the solar longitude of 0 deg. """

    for date in [(2026, 3, 12, 0), (2026, 3, 19, 0), (2026, 3, 20, 12), (2026, 3, 25, 0), (2026, 4, 1, 0)]:
        assert activeCodes(*date) == ["XYZ"]

    assert activeCodes(2026, 3, 8, 0) == []
    assert activeCodes(2026, 4, 4, 0) == []

    assert activeCodes(2024, 3, 15, 0) == ["XYZ", "oXYZ2024"]


def test_season_year_of_the_table():
    """ The maxima of all one-year entries in the table are in the year which is given there. """

    for shower in FluxShowers(cr.Config()).showers:

        if shower.isAnnual():
            continue

        # Check the year from the beginning, the maximum and the end of the activity
        dt_new_year = datetime.datetime(int(shower.flux_year), 1, 1)
        for sol in (shower.lasun_beg, shower.lasun_max, shower.lasun_end):
            days = ((shower.lasun_max - 281)%360 + (sol - shower.lasun_max + 180)%360 - 180)*365.25/360
            assert shower.seasonYear(dt_new_year + datetime.timedelta(days=days)) == int(shower.flux_year), shower.name
