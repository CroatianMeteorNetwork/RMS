""" Regression checks for flux measurements on new and archived nights. """

import datetime
import json
from types import SimpleNamespace

import numpy as np
import pytest

from Utils import Flux


@pytest.mark.parametrize("legacy", [True, False])
def test_sensor_cache_numbers_and_missing_values(tmp_path, legacy):
    """ Parse measurements before converting old widths and keep the fallback in current pixels. """

    data = {"a": ["2.8"], "b": [None], "c": ["nan"], "d": [-1], "e": ["unknown"]}
    if not legacy:
        data["fwhm_definition"] = "2.355*sqrt((sigma_x^2 + sigma_y^2)/2)"

    # Exercise the on-disk reader with a mixture of valid and missing widths.
    path = tmp_path/"flux_sensor_characterization.json"
    path.write_text(json.dumps(data))
    values = Flux.getSensorCharacterization(str(tmp_path), None, None, None, default_fwhm=2.1)
    assert values["a"][0] == pytest.approx(2.8/np.sqrt(2) if legacy else 2.8)
    for key in "bcde":
        assert values[key][0] == 2.1


@pytest.mark.parametrize("version", [1, 2, 3])
def test_sensor_cache_version_marker(tmp_path, version):
    """ The version entry is metadata. Version 2 already uses the round-star FWHM. """

    ff = "FF_XX0001_20261216_023500_123_0000256.fits"
    data = {"-1": {"FF file name": ["median star FWHM"]}, "-2": {"version": [version]}, ff: [2.3]}
    (tmp_path/"flux_sensor_characterization.json").write_text(json.dumps(data))
    values = Flux.getSensorCharacterization(str(tmp_path), None, None, None)
    assert list(values) == [ff]
    assert values[ff][0] == pytest.approx(2.3 if version >= 2 else 2.3/np.sqrt(2))


@pytest.mark.parametrize("duration", [10, 15893.5])
def test_fresh_grid_contains_first_interval(tmp_path, duration):
    """ Cover a single short interval and the timing of the US002W observing interval. """

    start = datetime.datetime(2024, 8, 12, 2, 4, 45, 605000)
    end = start + datetime.timedelta(seconds=duration)
    shower = SimpleNamespace(name="PER", mass_index=1.75)
    edges, years = Flux.calculateFixedBins([(start, end)], [str(tmp_path)], shower)
    first = Flux.jd2SolLonSteyaert(Flux.datetime2JD(start))
    last = Flux.jd2SolLonSteyaert(Flux.datetime2JD(end))
    assert edges[0] <= first < edges[1]
    assert edges[-2] < last <= edges[-1]
    assert len(years) == 1
    assert years[0][1][0] <= start < end <= years[0][1][-1]


def test_cached_grid_same_as_fresh(tmp_path, monkeypatch):
    """ A saved subset must not shift or extend the grid on the next run. """

    start = datetime.datetime(2024, 8, 12, 2, 4, 45, 605000)
    intervals = [(start, start + datetime.timedelta(hours=3))]
    shower = SimpleNamespace(name="PER", mass_index=1.75)
    first, _ = Flux.calculateFixedBins(intervals, [str(tmp_path)], shower)
    name = Flux.generateFluxFixedBinsName("XX0001", "PER", 1.75, first[0], first[-1])
    (tmp_path/name).touch()
    monkeypatch.setattr(Flux, "loadForcedBinFluxData", lambda *args: (first[3:6],))
    cached, _ = Flux.calculateFixedBins(intervals, [str(tmp_path)], shower)
    np.testing.assert_allclose(first, cached, rtol=0, atol=1e-12)


@pytest.mark.parametrize("last, count", [(145, 2), (135, 1)])
def test_clear_interval_duration(last, count):
    """ The clear period which is ended by dawn needs the same duration as the one ended by clouds. """

    # The first period lasts 70 min until a cloud, and the second one 65 or 55 min until the last image
    start = datetime.datetime(2026, 7, 24, 7, 40)
    ratios = {}
    for minute in range(0, last + 1, 5):
        time = start + datetime.timedelta(minutes=minute)
        ratios["FF_XX0001_{:s}_000_0000000.fits".format(time.strftime("%Y%m%d_%H%M%S"))] = 0.1 if minute == 75 else 0.9

    intervals = Flux.computeClearSkyTimeIntervals(ratios)
    expected = [(0, 70), (80, 145)][:count]
    assert intervals == [tuple(start + datetime.timedelta(minutes=m) for m in pair) for pair in expected]


def test_last_atomic_bin_counts():
    """ A single bin meeting every threshold is a complete measurement. """

    from Utils.FluxBatch import combineFixedBinsAndComputeFlux

    values = np.ones(1)
    result = combineFixedBinsAndComputeFlux(np.radians([100., 100.05]), 50*values, 2e9*values,
        values, values, values, values, values)
    np.testing.assert_array_equal(result[6], [50])
    np.testing.assert_allclose(result[3], [25])


@pytest.mark.parametrize("minutes", [5, 10, 30, 60])
def test_bin_duration_reached_exactly(minutes):
    """ Fixed bins of 5 min which add up exactly to the shortest duration are long enough. Rounding errors in the solar
        longitudes don't change that. """

    from Utils.FluxBatch import findCombinedBins

    # One day of fixed bins with plenty of meteors
    step = 2*np.pi/365.24219/24/12
    edges = np.radians(261.3) + step*np.arange(289)
    bins = findCombinedBins(edges, np.full(288, 100), np.full(288, 1e10), min_bin_duration=minutes/60)

    expected = np.arange(0, 289, minutes//5)
    np.testing.assert_array_equal(bins, np.column_stack((expected[:-1], expected[1:])))


def test_radian_alignment():
    """ Match a bin across zero and report a grid mismatch instead of choosing index zero. """

    from Utils.FluxBatch import addFixedBins

    edges = np.radians([359.9, 360, 360.1, 360.2])
    values = np.ones(1)
    bins = addFixedBins(edges, np.radians([0.1, 0.2]), [], *([values]*8))
    np.testing.assert_array_equal(bins[0], [0, 0, 1])
    with pytest.raises(ValueError):
        addFixedBins(edges, np.radians([1.1, 1.2]), [], *([values]*8))


def test_trim_fixed_table():
    """ Keep interior missing measurements and the UTC and solar longitude right edges. """

    table = Flux.FluxMeasurements()
    start = datetime.datetime(2024, 8, 12)
    times = [start + datetime.timedelta(minutes=5*i) for i in range(6)]
    table.table["time"] = Flux.astropy.time.Time(times[:-1], format="datetime")
    table.table["sol"] = np.arange(5.)
    table.table["meteor_lm"] = [np.nan, 5., np.nan, 6., np.nan]
    table.table.meta["sol_range"] = [0., 5.]
    table.table.meta["time_range"] = [start, times[-1]]
    table.stripNans()
    np.testing.assert_array_equal(table.table["sol"], [1., 2., 3.])
    assert table.table.meta["time_range"][1] == times[4]
    assert table.table.meta["sol_range"][1] == 4.
    table.table["meteor_lm"][:] = np.nan
    table.stripNans()
    assert len(table.table) == 0


def test_seasons_across_years(tmp_path):
    """ Adjacent seasons separated by less than a tropical year still use separate UTC grids. """

    starts = [datetime.datetime(year, 8, 12) for year in (2024, 2025)]
    intervals = [(start, start + datetime.timedelta(hours=4)) for start in starts]
    shower = SimpleNamespace(name="PER", mass_index=1.75)
    _, years = Flux.calculateFixedBins(intervals, [str(tmp_path)], shower)
    assert {times[0].year for _, times in years} == {2024, 2025}


def test_sensor_metadata_is_not_a_frame(tmp_path):
    """ Empty meteor bins select the nearest FF, so every key must be a frame name. """

    name = "FF_US002W_20240812_020445_605_0000000.fits"
    data = {name: [2.4], "empty": [], "info": {"units": "px"},
            "fwhm_definition": "2.355*sqrt((sigma_x^2 + sigma_y^2)/2)"}
    (tmp_path/"flux_sensor_characterization.json").write_text(json.dumps(data))
    sensor = Flux.getSensorCharacterization(str(tmp_path), None, None, None, default_fwhm=2.1)
    assert list(sensor) == [name]
    assert min(sensor, key=Flux.FFfile.filenameToDatetime) == name


def test_vector_area_preserves_scalar_corrections():
    """ Compare masked, slow and inactive blocks with the published scalar calculation. """

    layers = {90000: {0: [100., 0., 45., 1., 90000.], 1: [130., 90., 35., 0.8, 180000.]},
              100000: {0: [120., 70., 50., 0.9, 150000.], 1: [50., 90., 20., 1., 2e6]},
              120000: {0: [500., 10., 20., 1., 120000.]}}
    cfg = Flux.FluxConfig()
    weights = np.array([0.4, 0.6, 0.])
    expected = 0.
    corrections = []
    # Sum the scalar contributions independently of the vector implementation.
    for weight, blocks in zip(weights, layers.values()):
        if not weight:
            continue
        for area, azim, elev, sensitivity, distance in blocks.values():
            angle = Flux.angularSeparation(0., np.pi/4, np.radians(azim), np.radians(elev))
            speed = 59000*np.sin(angle)/distance
            factors = [sensitivity, (1e5/distance)**2, np.sin(np.pi/4)**cfg.gamma, speed/0.3]
            total = np.prod(factors)**0.75
            corrections.append(factors + [total])
            if np.degrees(angle) >= cfg.rad_dist_min and np.degrees(speed) >= cfg.ang_vel_min:
                expected += area*weight*total

    result = Flux._effectiveArea(Flux._areaBlocks(layers), weights, 0., 45., 59000., 0.3, 1.75, cfg)
    assert result[0] == pytest.approx(expected, rel=1e-12)
    np.testing.assert_allclose(result[1:5], np.mean(corrections, axis=0)[:4])
    assert result[5] == pytest.approx(np.median(np.asarray(corrections)[:, 4]))


def test_zero_count_and_unobserved_bins():
    """ An observed zero has a finite upper bound. No exposure gives no rate. """

    from Utils.FluxBatch import combineFixedBinsAndComputeFlux

    edges = np.radians([100., 100.05, 100.1])
    values = np.ones(2)
    result = combineFixedBinsAndComputeFlux(edges, np.zeros(2), np.array([1e9, 0]),
        values, values, values, values, values, min_meteors=0, min_tap=0)
    assert result[4][0] == 0
    assert result[5][0] == pytest.approx(-np.log(0.025))
    assert np.isnan(result[3][1])
    assert np.isnan(result[1][1])


def test_missing_diagnostic_keeps_exposure():
    """ A missing speed must not be treated as a zero speed when combining measurements. """

    from Utils.FluxBatch import combineFixedBinsAndComputeFlux

    values = np.ones(2)
    result = combineFixedBinsAndComputeFlux(np.radians([100., 100.05, 100.1]), 25*values,
        1e9*values, 4*values, values, values, [np.nan, np.nan], np.array([60000., np.nan]))
    assert result[3][0] == 25
    assert result[7][0] == 2e9
    assert np.isnan(result[11][0])
    assert result[12][0] == 60000.


def test_meteor_height_sentinel():
    """ Batch jobs request the speed-dependent model with -1 km. """

    assert Flux._referenceHeight(-1) is None
    assert Flux._referenceHeight(None) is None
    assert Flux._referenceHeight(102.4) == 102.4
    with pytest.raises(ValueError):
        Flux._referenceHeight(0)


def test_partial_station_coverage():
    """ Preserve the diagnostic denominator through both levels of aggregation. """

    from Utils.FluxBatch import _aggregateFixedBins, combineFixedBinsAndComputeFlux

    ones = np.ones(2)
    stations = [(10*ones, 1e9*ones, ones, ones, ones, ones, ones, [10., 20.]),
                (10*ones, 3e9*ones, ones, ones, ones, ones, ones, [np.nan, 30.])]
    count, tap, means, weights = _aggregateFixedBins(stations, 2)
    result = combineFixedBinsAndComputeFlux(np.radians([10., 10.05, 10.1]), count, tap, *means,
        min_meteors=40, diagnostic_weights=weights)
    assert result[12][0] == (10 + 20 + 3*30)/5
    assert result[3][0] == 5


@pytest.mark.parametrize("sub_bins", [1, 2, 3])
def test_duration_bin_membership(sub_bins):
    """ Compare all overlapping windows to explicit UTC bounds, including a clipped last window. """

    start = datetime.datetime(2024, 8, 12, 23, 30)
    step = datetime.timedelta(minutes=30, microseconds=7)
    end = start + 5*step + datetime.timedelta(minutes=10)
    windows = [(start + i*step, min(end, start + (i + sub_bins)*step)) for i in range(6)]
    tick = datetime.timedelta(microseconds=1)
    # Sample both sides of each boundary at the resolution of a datetime.
    for edge, _ in windows:
        for time in (edge - tick, edge, edge + tick, end - tick):
            expected = [i for i, (a, b) in enumerate(windows) if a <= time < b]
            assert list(Flux._durationBinIndices(time, start, step, sub_bins)) == expected


@pytest.mark.parametrize("start", [264., 359.9])
def test_camera_tally_shared_edge(start):
    """ The fixed bin at a shared edge belongs only to the later window. """

    from Utils.FluxBatch import cameraTally

    edges = start + np.arange(3)*0.1
    sol = np.radians(edges%360)
    sol[1] -= 1e-12
    values = np.ones(2)
    info = (sol, [], [2, 3], [10, 20], values, *([values]*5))
    means = (edges[1:] + edges[:-1])/2
    cameras = cameraTally(means, edges, [('XX0001', info)])[0]
    assert [cameras[m]['XX0001']['meteors'] for m in means] == [2, 3]
    assert [cameras[m]['XX0001']['tap'] for m in means] == [10, 20]


def test_batch_csv_longitudes_and_final_edge(tmp_path):
    """ A large difference between the mean and weighted longitude makes a column swap visible. """

    import csv
    from Utils.FluxBatch import saveBatchFluxCSV

    data = SimpleNamespace(shower=SimpleNamespace(name='oBla2026'), population_index_mean=2.5,
        mass_lim=5.97e-6, lm_m_mean=5.27, mass_lim_lm_m_mean=2.11e-5, ci=0.95, min_meteors=10,
        min_tap=15., min_bin_duration=2., max_bin_duration=24., diurnal_correction=False,
        diurnal_bandwidth=0.1, comb_sol_bins=[264.00632961, 264.44439510], comb_sol=[264.22536235],
        comb_sol_tap_weighted=[264.30741292], comb_num_meteors=[10], comb_ta_prod=[356.764e9])
    # Supply the remaining columns in the historical order.
    for field in ('flux_nodiurnal', 'flux', 'flux_lower', 'flux_upper', 'flux_lm_m', 'flux_lm_m_lower',
                  'flux_lm_m_upper', 'zhr', 'zhr_lower', 'zhr_upper', 'lm_m', 'rad_elev', 'rad_dist',
                  'ang_vel'):
        setattr(data, 'comb_' + field, [1.])
    path = saveBatchFluxCSV(data, str(tmp_path), 'flux')
    with open(path) as stream:
        header, row, edge = list(csv.reader(stream, skipinitialspace=True))[-3:]
    assert float(row[header.index('Mean Sol (deg)')]) == data.comb_sol[0]
    assert float(row[header.index('TAP-weighted Sol (deg)')]) == data.comb_sol_tap_weighted[0]
    assert len(header) == len(row) == len(edge)
    assert 'km^2 h' in header[14]
    assert float(row[14]) == pytest.approx(356.764)
    assert float(edge[0]) == data.comb_sol_bins[-1]
    assert not any(edge[1:])


@pytest.mark.parametrize("legacy", [True, False])
def test_activity_csv_reads_first_measurement(tmp_path, legacy):
    """ The CSV header is a comment and the last row is the closing edge. """

    from Utils.FluxFitActivityCurve import loadFluxCSV

    path = tmp_path/"flux.csv"
    unit = "km^2/h" if legacy else "km^2 h"
    sol = "264.30741292,264.22536235" if legacy else "264.22536235,264.30741292"
    path.write_text(
        "# r = 2.50\n"
        "# Sol bin start (deg), Mean Sol (deg), TAP-weighted Sol (deg), "
        "Time-area product (corrected to +6.5M) (1000 " + unit + ")\n"
        "264.00632961," + sol + ",356.764\n"
        "264.44439510" + (",,\n" if legacy else ",,,\n"))
    table = loadFluxCSV(path)
    assert len(table) == 2
    assert table.meta["r"] == 2.5
    np.testing.assert_allclose(table["Sol bin start (deg)"], [264.00632961, 264.44439510])
    assert table["Mean Sol (deg)"][0] == 264.22536235
    assert table["TAP-weighted Sol (deg)"][0] == 264.30741292
