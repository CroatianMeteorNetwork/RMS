""" Checks for optical collecting areas, reference magnitudes and raw batch rates. """

import datetime
import json
from types import SimpleNamespace

import numpy as np
import pytest
from matplotlib.legend import Legend

from RMS.ConfigReader import Config
from RMS.Formats.Platepar import Platepar
from Utils import Flux, FluxBatch
from Utils.FluxFitActivityCurve import loadFluxCSV
from Utils.FluxMass import MassRelation


def test_block_response():
    """ The same camera centre must cancel from the absolute response, even across the shortest harmful trail. """

    # Perpendicular trails at 100 and 200 km. Only the first is long enough to reduce the sensitivity.
    blocks = (np.array([100]), np.array([0, 0]), np.array([10., 30.]), np.full(2, np.pi/2),
        np.zeros(2), np.array([1., 0.8]), np.array([1e5, 2e5]))
    cfg = Flux.FluxConfig()
    scale = 4./np.degrees(0.4)
    # Vary the index and field centre while holding the two physical blocks fixed.
    for s in (1.5, 1.75, 2.):
        r = Flux.calculatePopulationIndex(s)
        assert r == pytest.approx(10**((s - 1)/2.5))
        # The loss begins at a certain length of the trail, the brightness falls with the square of the distance, and
        #   the radiant at 30 degrees reduces the number of meteors.
        response = np.array([(cfg.trail_loss_start/4.)**(0.4*cfg.trail_loss), 0.8/2**2])
        expected = 0.5**(1 + cfg.entry_angle_loss*np.log10(r))*np.array([10., 30.])*response**(s - 1)
        for distance, speed in [(1e5, 0.4), (3e5, 0.1)]:
            trail = scale*np.degrees(speed)/cfg.trail_loss_start
            centre = (1e5/distance)**2/max(1., trail)**(0.4*cfg.trail_loss)
            result = Flux._effectiveArea(blocks, np.ones(1), 0., 30., 4e4, speed, s, cfg,
                centre_range=distance, trail_scale=scale)
            assert result[0]*centre**(s - 1) == pytest.approx(expected.sum())
            mag = 2.5*np.log10(response)
            assert result[-1] == pytest.approx(np.average(mag, weights=expected))


def test_zenith_exponent():
    """ The tables and graphs of the per-block geometry contain the exponent which follows from the entry angle. """

    cfg = Flux.FluxConfig()
    assert cfg.zenithExponent(2.) == cfg.gamma

    cfg.block_geometry = True
    assert cfg.zenithExponent(1.) == 1
    assert cfg.zenithExponent(10.) == pytest.approx(1 + cfg.entry_angle_loss)


def test_radiant_elevation():
    """ The zenith exponent of the per-block rate grows with the population index, unlike in the earlier geometry. """

    # A single block at the zenith, far away from the radiant and with a trail shorter than the star width
    blocks = (np.array([100]), np.array([0]), np.ones(1), np.zeros(1), np.full(1, np.pi/2), np.ones(1),
        np.array([1e5]))
    cfg = Flux.FluxConfig()
    for s in (1.5, 2.):
        block = [Flux._effectiveArea(blocks, np.ones(1), 0., elev, 6e4, 0.3, s, cfg, centre_range=1e5,
            trail_scale=1e-3)[0] for elev in (30., 60.)]
        exponent = 1 + cfg.entry_angle_loss*np.log10(Flux.calculatePopulationIndex(s))
        assert block[0]/block[1] == pytest.approx((0.5/np.sin(np.pi/3))**exponent)

        # The published convention raises the same factor to the power of s - 1, and divides by the speed ratio
        legacy = [Flux._effectiveArea(blocks, np.ones(1), 0., elev, 6e4, 0.3, s, cfg)[0] for elev in (30., 60.)]
        speed = np.cos(np.radians(30))/np.cos(np.radians(60))
        assert legacy[0]/legacy[1] == pytest.approx(((0.5/np.sin(np.pi/3))**cfg.gamma*speed)**(s - 1))


def test_radiant_elevation_measured_index():
    """ The zenith exponent follows the measured population index at the limit of the camera, not the one of the shower
        table. """

    # A single block at the zenith, observed with the radiant at two elevations
    blocks = (np.array([100]), np.array([0]), np.ones(1), np.zeros(1), np.full(1, np.pi/2), np.ones(1),
        np.array([1e5]))
    cfg = Flux.FluxConfig()
    table_index, measured_index = Flux.calculatePopulationIndex(2.0), 1.6
    results = [Flux._effectiveArea(blocks, np.ones(1), 0., elev, 6e4, 0.3, 2.0, cfg, centre_range=1e5,
        trail_scale=1e-3) for elev in (30., 60.)]
    area, offset = np.array(results)[:, [0, -1]].T

    # The elevation has no influence on the reference magnitude and so on the measurement of the index
    assert offset[0] == pytest.approx(offset[1])

    # Refer the time-area products to +6.5 magnitude, as it's done for the stations. The limit is where the index is
    #   constant.
    limit = 3.0
    area = area*table_index**(limit - 6.5)
    edges, ones = np.radians([10., 10.1, 10.2]), np.ones(2)
    station = ('XX0001', (edges, None, ones, area, ones, ones, np.array([30., 60.]), ones, ones, ones, limit + offset))

    # Then to the measured index
    population_index = SimpleNamespace(logIndex=lambda sol: (np.full(len(sol), np.log(measured_index/table_index)),))
    [(_, changed)] = FluxBatch.applyPopulationIndex([station], edges, population_index)
    exponent = 1 + cfg.entry_angle_loss*np.log10(measured_index)
    assert changed[3][0]/changed[3][1] == pytest.approx((0.5/np.sin(np.pi/3))**exponent)

    # The low radiant has the same effect as a brighter limit also where the index isn't constant
    loss = Flux.entryAngleLoss(np.array([30., 60.]), cfg)
    limits = np.array([0.5, 0.5]) + offset
    station = ('XX0001', (*station[1][:3], area*table_index**(limits - limit - offset), *station[1][4:-1], limits))
    [(_, changed)] = FluxBatch.applyPopulationIndex(FluxBatch.applyIndexCurvature([station]), edges, population_index)
    expected = np.array([0.5, np.sin(np.pi/3)])*Flux.cumulativeFluxRatio(limits - loss, measured_index)
    assert changed[3][0]/changed[3][1] == pytest.approx(expected[0]/expected[1])


@pytest.mark.parametrize("beg, end, counted", [
    ((90., 40.), (90., 35.), True),
    # The meteor begins above the elevation limit of the area, but its middle is below it
    ((90., 21.), (90., 17.), False),
    ((90., 23.), (90., 18.), True),
    # The end is more than 15 degrees away from the radiant, but the middle isn't
    ((0., 55.), (0., 40.), False),
    ((0., 45.), (0., 30.), True),
    # The mean azimuth across the north is north, and not south
    ((350., 45.), (10., 30.), True)])
def test_inside_area_limits(beg, end, counted):
    """ Meteors are selected by their middle, with the same limits as the blocks of the area. """

    # The radiant is at the azimuth of 0 deg and the elevation of 60 deg
    meteor = SimpleNamespace(beg_azim=beg[0], beg_alt=beg[1], end_azim=end[0], end_alt=end[1])
    platepar = SimpleNamespace(lat=43., lon=-81., elev=300.)
    args = (platepar, Flux.FluxConfig())
    assert Flux._insideAreaLimits(meteor, 0., 60., 6e4, 1e5, *args) is counted

    # The slowest meteors move by less than 4 deg/s everywhere, so none of them are counted
    assert not Flux._insideAreaLimits(meteor, 0., 60., 5e3, 1e5, *args)

    # Meteors which are faster than 30 deg/s aren't counted either
    assert not Flux._insideAreaLimits(meteor, 0., 60., 3e5, 1e5, *args)


@pytest.mark.parametrize("elev, speed", [
    # The block is at the radiant
    (30., 4e4),
    # It's 60 degrees away from it, and the meteors move too slowly or too fast
    (90., 6e3), (90., 7e4)])
def test_no_block_area(elev, speed):
    """ All angular cuts failing gives no time-area product and an undefined reference magnitude. """

    blocks = (np.array([100]), np.array([0]), np.ones(1), np.zeros(1), np.radians([30.]),
        np.ones(1), np.array([1e5]))
    result = Flux._effectiveArea(blocks, np.ones(1), 0., elev, speed, 0.4, 1.75, Flux.FluxConfig(),
        centre_range=1e5, trail_scale=1.)
    assert result[0] == 0
    assert np.isnan(result[-1])


def test_compact_batch():
    """ Compact station slices must give the same diagnostics as padded arrays, including missing data. """

    grid = np.arange(7)*0.1
    rows = [(grid[i:i + 3], [], [2, 3], [0, 2], [1., 1.], [1., 2.], [4., np.nan],
             [10., 12.], [3., 9.], [40000., 40000.]) for i in [0, 1, 1, 4]]
    padded = [FluxBatch.addFixedBins(grid, *row) for row in rows]
    actual = FluxBatch._aggregateFixedBins(rows, 6, grid=grid)
    for got, expected in zip(actual, FluxBatch._aggregateFixedBins(padded, 6)):
        np.testing.assert_allclose(got, expected)


@pytest.mark.parametrize('sol_beg, sol_end, expected', [
    # The middles of the bins are at 359.3, 359.5, 359.7, 359.9, 0.1 and 0.3 deg
    (359.4, 0.2, [0, 1, 1, 1, 1, 0]),
    (350., 359.8, [1, 1, 1, 0, 0, 0]),
    (0.05, 10., [0, 0, 0, 0, 1, 1]),
    # All areas are used if there is no period
    (np.nan, np.nan, [1, 1, 1, 1, 1, 1])])
def test_activity_period(sol_beg, sol_end, expected):
    """ There is no time-area product outside the activity period, also if it includes the solar longitude of 0. """

    edges = np.radians(359.2 + 0.2*np.arange(7))
    row = (edges, [], np.arange(6), 2.*np.ones(6), np.ones(6), 45.*np.ones(6))
    shower = SimpleNamespace(lasun_beg=sol_beg, lasun_end=sol_end)

    (station, limited), = FluxBatch.limitToActivityPeriod([('XX0001', row)], shower)
    assert station == 'XX0001'
    np.testing.assert_array_equal(limited[3], 2.*np.array(expected))

    # Nothing else changes, and the original table is kept
    for k in (0, 2, 4, 5):
        np.testing.assert_array_equal(limited[k], row[k])
    np.testing.assert_array_equal(row[3], 2.)


@pytest.mark.parametrize('block_geometry, numbers, points', [(True, [120, 120], [152.]),
    (False, [120, 120, 60], [152., 152.25])])
def test_batch_end_of_activity(monkeypatch, tmp_path, block_geometry, numbers, points):
    """ The time after the end of the activity period doesn't lower the flux of the last bin in the new calculation. The
        usual one still counts it.
    """

    # Steps of 0.01 deg from 151.9 to 152.3 deg. No meteors are assigned after the end of the period at 152.2 deg.
    grid = np.radians(151.9 + 0.01*np.arange(41))
    values = np.ones(40)
    meteors = np.where(np.arange(40) < 30, 10, 0)
    row = (grid, [datetime.datetime(2021, 8, 25)], meteors, 1e9*values, values, 4*values, 45*values, 90*values,
        20*values, 6e4*values) + ((3*values,) if block_geometry else ())
    shower = SimpleNamespace(name='KCG', lasun_beg=130., lasun_end=152.2)
    station_points = [['XX0001', sol, 1., 0.5, 2., 2., 3.][:7 if block_geometry else 6] for sol in (152., 152.25)]

    monkeypatch.setattr(FluxBatch, 'computeTimeIntervalsParallel', lambda *a, **k: [])
    monkeypatch.setattr(FluxBatch, 'loadShower', lambda *a, **k: shower)
    monkeypatch.setattr(FluxBatch, 'calculateFixedBins', lambda *a, **k: (grid, []))
    monkeypatch.setattr(FluxBatch, 'computeBatchFluxParallel',
        lambda *a, **k: ([], [('XX0001', row)], station_points, [2.]))

    # Every bin needs the time-area product of 12 steps, so a third one can only be completed after the end
    fbr = FluxBatch.fluxBatch(Config(), 'KCG', Flux.calculateMassIndex(2.), [], min_meteors=50, min_tap=12,
        min_bin_duration=0., block_geometry=block_geometry, measure_index=False, metadata_dir=str(tmp_path))
    np.testing.assert_array_equal(fbr.comb_num_meteors, numbers)
    np.testing.assert_allclose(fbr.comb_flux/fbr.comb_flux[0], np.array(numbers)/120, rtol=1e-6)
    assert [entry[1] for entry in fbr.single_station_flux] == points


def test_batch_reference(monkeypatch, tmp_path):
    """ Pool reference magnitudes by time-area product and save one table. """

    grid = np.arange(5)*0.01
    rows = []
    for weight, mag in [(1., 1.), (3., 3.)]:
        values = np.ones(4)
        rows.append(('XX0001', (grid, [datetime.datetime(2021, 8, 12)], np.arange(4), weight*1e9*values, values,
            4*values, 45*values, 90*values, 20*values, 6e4*values, mag*values)))

    # Isolate the combination step with two cameras of unequal time-area product.
    monkeypatch.setattr(FluxBatch, 'computeTimeIntervalsParallel', lambda *a, **k: [])
    monkeypatch.setattr(FluxBatch, 'loadShower', lambda *a, **k: SimpleNamespace(name='PER'))
    monkeypatch.setattr(FluxBatch, 'calculateFixedBins', lambda *a, **k: (grid, []))
    monkeypatch.setattr(FluxBatch, 'computeBatchFluxParallel', lambda *a, **k: ([], rows, [], [2., 2.]))
    result = FluxBatch.fluxBatch(Config(), 'PER', Flux.calculateMassIndex(2.), [], min_meteors=0, min_tap=1,
        min_bin_duration=0., block_geometry=True, measure_index=False, metadata_dir=str(tmp_path))

    # The camera with the brighter limit misses more meteors than for a power law. The low radiant makes the limits
    #   brighter.
    loss = Flux.entryAngleLoss(45., Flux.FluxConfig())
    bright = np.exp(-0.5*Flux.INDEX_CURVATURE*(0.5 + loss)**2)
    np.testing.assert_allclose(result.comb_flux, np.arange(4)*2/(bright + 3))
    np.testing.assert_allclose(result.comb_ta_prod, (bright + 3)*1e9)
    np.testing.assert_allclose(result.comb_reference_mag, (bright + 9)/(bright + 3))
    np.testing.assert_allclose(result.comb_flux_lm_m, result.comb_flux*2.**(result.lm_m_mean - 6.5))
    np.testing.assert_array_equal(result.comb_num_cameras, 1)
    assert result.comb_flux_upper[0] > 0

    # An index given by the user has no uncertainty
    np.testing.assert_array_equal(result.comb_index_upper, result.comb_index)
    np.testing.assert_allclose(result.comb_flux_index_upper, result.comb_flux)
    assert result.population_index.fixed

    # One camera can't measure the index. The value of the shower table has an uncertainty, which changes the flux at
    #   +6.5 by r**(6.5 - 3 + loss). The limits stay in the range where the ZHR is defined.
    monkeypatch.setattr(FluxBatch, 'computeBatchFluxParallel', lambda *a, **k: ([], rows[1:], [], [2.]))
    table = FluxBatch.fluxBatch(Config(), 'PER', Flux.calculateMassIndex(2.), [], min_meteors=0, min_tap=1,
        min_bin_duration=0., block_geometry=True, metadata_dir=str(tmp_path))
    measured = table.comb_flux > 0
    assert not (table.population_index.measured or table.population_index.fixed)
    np.testing.assert_allclose(table.comb_index_lower, Flux.VISUAL_INDEX_RANGE[0])
    np.testing.assert_allclose(table.comb_index_upper, 2*np.exp(0.3*1.96), rtol=1e-4)
    np.testing.assert_allclose((table.comb_flux_index_upper/table.comb_flux)[measured],
        (table.comb_index_upper/2.)[measured]**(3.5 + loss))
    assert np.all(table.comb_zhr_index_lower[measured] < table.comb_zhr[measured])
    assert np.all(table.comb_zhr_index_upper[measured] > table.comb_zhr[measured])

    # All quantities of the per-block model are in the same table, with one row per bin and the closing edge
    result.shower = SimpleNamespace(name='PER', name_full='Perseids')
    FluxBatch.saveBatchFluxCSV(result, str(tmp_path), 'test')
    lines = open(str(tmp_path/'test.csv')).read().splitlines()
    names = [name.strip(' #') for name in [l for l in lines if 'Sol bin start' in l][0].split(',')]
    rows = [l.split(',') for l in lines if not l.startswith('#')]
    assert {len(row) for row in rows} == {len(names)}
    assert [float(row[names.index('Mean LM of the field')]) for row in rows[:-1]] == [round(result.lm_m_mean, 2)]*4
    assert [float(row[names.index('Population index')]) for row in rows[:-1]] == [2.]*4
    assert not any(rows[-1][1:])
    assert not (tmp_path/'test_reference.csv').exists()

    # The highest value of the smooth curve is marked if the maximum may be outside of the observed period
    sol = np.linspace(139, 141, 201)
    curve = np.exp(-(sol - 140)**2)
    for beg, covered in [(0, True), (100, False)]:
        result.smoothCurve = lambda rate: (sol[beg:], curve[beg:], 0.1*curve[beg:], curve[beg:])
        FluxBatch.saveBatchFluxCSV(result, str(tmp_path), 'peak')
        peaks = [l for l in open(str(tmp_path/'peak.csv')) if l.startswith('# Smooth peak')]
        assert len(peaks) == 2
        assert all(' = 1.000 +/- 0.100 at 140.00 deg' in l for l in peaks)
        assert all(('maximum may be outside the data' in l) != covered for l in peaks)

    # Without a change the table gives the mean
    result.smoothCurve = lambda rate: (sol, 0*sol + 0.7, 0*sol + 0.1, 0*sol + np.inf)
    FluxBatch.saveBatchFluxCSV(result, str(tmp_path), 'mean')
    means = [l.strip() for l in open(str(tmp_path/'mean.csv')) if l.startswith(('# Smooth peak', '# Mean'))]
    assert len(means) == 2
    assert all(l.startswith('# Mean') for l in means)
    assert all(l.endswith(' = 0.700 +/- 0.100 from 139.00 to 141.00 deg, no significant change') for l in means)

    # A fixed index didn't come from the shower table
    assert any(l.startswith('# r source       = fixed') for l in lines)
    assert not any('shower table' in l for l in lines)

    # The activity fit reads the index and the ZHR of every bin from the same table
    table = loadFluxCSV(str(tmp_path/'test.csv'))
    assert table.meta['Geometry'] == Flux.BLOCK_GEOMETRY
    zhr = Flux.calculateVisualZHR(result.comb_flux, 2., result.visual_offset)
    np.testing.assert_allclose(np.array(table['ZHR'][:4], float), zhr, atol=1e-3)
    np.testing.assert_allclose(np.array(table['Population index'][:4], float), 2.)


def unknownCameraErrors():
    """ Errors of a camera without a factor, and those which it shares with the other cameras of its country. """

    return np.hypot(FluxBatch.CAMERA_ERROR, FluxBatch.CAMERA_SPREAD), np.hypot(FluxBatch.COUNTRY_ERROR,
        FluxBatch.COUNTRY_SPREAD)


@pytest.mark.parametrize("elevation, cameras", [(90., 1), (30., 1), (90., 4)])
def test_batch_errors(monkeypatch, tmp_path, elevation, cameras):
    """ The error bars contain the errors which don't become smaller with more meteors. """

    # So many meteors that the counting errors don't matter
    grid = np.arange(11)*0.01
    values = np.ones(10)
    rows = [('XX{:04d}'.format(i), (grid, [datetime.datetime(2021, 8, 12)], 1e5*values, 1e9*values, values, 4*values,
        elevation*values, 90*values, 20*values, 6e4*values, 3*values)) for i in range(cameras)]
    monkeypatch.setattr(FluxBatch, 'computeTimeIntervalsParallel', lambda *a, **k: [])
    monkeypatch.setattr(FluxBatch, 'loadShower', lambda *a, **k: SimpleNamespace(name='PER'))
    monkeypatch.setattr(FluxBatch, 'calculateFixedBins', lambda *a, **k: (grid, []))
    monkeypatch.setattr(FluxBatch, 'computeBatchFluxParallel', lambda *a, **k: ([], rows, [], [2.]*cameras))
    fbr = FluxBatch.fluxBatch(Config(), 'PER', Flux.calculateMassIndex(2.), [], min_meteors=0, min_tap=0,
        min_bin_duration=0., block_geometry=True, measure_index=False, metadata_dir=str(tmp_path))

    # Common errors of all cameras and of a country, errors of the single ones, and that of the zenith exponent if the
    #   radiant is low
    camera_error, country_error = unknownCameraErrors()
    error = 1.96*np.sqrt(FluxBatch.COMMON_ERROR**2 + camera_error**2/cameras + country_error**2
        + FluxBatch.calculateZenithError(elevation)**2)
    np.testing.assert_allclose(fbr.comb_flux_upper/fbr.comb_flux, 1 + error, rtol=0.01)
    np.testing.assert_allclose(fbr.comb_flux_lower/fbr.comb_flux, 1 - error, rtol=0.01)


def test_batch_with_changing_index(monkeypatch, tmp_path):
    """ Measure the index of simulated cameras, use it for every bin and leave the gaps out of the bins. """

    # Simulate the counts of 30 cameras with an index of 1.7, while the time-area products are computed for a power law
    #   with 2.0. There are fewer bright meteors than for a power law, and no observations in the middle.
    rng = np.random.default_rng(5)
    grid = np.radians(np.arange(140., 141.001, 0.0035))
    n_bins = len(grid) - 1
    observed = np.abs(np.arange(n_bins)/n_bins - 0.5) > 0.1
    times = [datetime.datetime(2021, 8, 12) + datetime.timedelta(minutes=5.1*i) for i in range(n_bins + 1)]
    #   The meteors are also fainter because the radiant isn't at the zenith.
    flux_6_5, rows = 40., []
    loss = Flux.entryAngleLoss(45., Flux.FluxConfig())
    for i in range(30):
        mag = np.full(n_bins, rng.uniform(-0.5, 2.5))
        area, hours = np.where(observed, 4e9, 0.), np.full(n_bins, 0.0856)
        expected = flux_6_5*Flux.cumulativeFluxRatio(mag - loss, 1.7)*2.**(6.5 - mag + loss)*area*hours/1e9
        rows.append(('XX{:04d}'.format(i), (grid, times, rng.poisson(expected), area, hours, mag,
            np.full(n_bins, 45.), np.full(n_bins, 60.), np.full(n_bins, 20.), np.full(n_bins, 6e4), mag)))

    monkeypatch.setattr(FluxBatch, 'computeTimeIntervalsParallel', lambda *a, **k: [])
    monkeypatch.setattr(FluxBatch, 'loadShower', lambda *a, **k: SimpleNamespace(name='PER', name_full='Perseids',
        lasun_beg=140., lasun_max=140.5, lasun_end=141.))
    monkeypatch.setattr(FluxBatch, 'calculateFixedBins', lambda *a, **k: (grid, []))


    # The flux of a single station at 100 magnitude units of its own, computed for the power law
    single = [['XX0000', 140.2, flux_6_5*Flux.cumulativeFluxRatio(0.5, 1.7)*2.**6, 0., 1e5, 2., 0.5]]
    monkeypatch.setattr(FluxBatch, 'computeBatchFluxParallel', lambda *a, **k: ([], rows, single, [2.]*30))
    fbr = FluxBatch.fluxBatch(Config(), 'PER', Flux.calculateMassIndex(2.), [], min_meteors=200, min_tap=1,
        min_bin_duration=0.5, max_bin_duration=4, block_geometry=True, metadata_dir=str(tmp_path))

    # The index of the table would give a flux three times too high
    assert fbr.population_index.measured
    np.testing.assert_allclose(fbr.comb_index, 1.7, rtol=0.08)
    np.testing.assert_allclose(np.average(fbr.comb_flux, weights=fbr.comb_ta_prod), flux_6_5, rtol=0.3)
    zhr = Flux.calculateVisualZHR(fbr.comb_flux, fbr.comb_index, Flux.visualMagOffset(fbr.v_init))
    np.testing.assert_allclose(fbr.comb_zhr, zhr)

    # Single stations have to agree with the common flux. They depend on the index in the same way.
    assert fbr.single_station_flux[0][2] == pytest.approx(flux_6_5, rel=0.4)
    assert fbr.single_station_flux[0][5] == pytest.approx(fbr.comb_index[0], rel=0.01)

    # The flux at the limiting magnitude of the cameras hardly depends on the index
    np.testing.assert_allclose(np.average(fbr.comb_flux_lm_m, weights=fbr.comb_ta_prod),
        flux_6_5*Flux.cumulativeFluxRatio(fbr.lm_m_mean, 1.7), rtol=0.1)

    # No bin extends over the gap, and the time-area products and meteors in the bins add up
    assert np.all(fbr.comb_sol_bin_ends <= fbr.comb_sol_bins[1:] + 1e-9)
    gap = np.argmax(np.diff(fbr.comb_sol))
    assert fbr.comb_sol_bin_ends[gap] < 140.43 and fbr.comb_sol_bins[gap + 1] > 140.57
    assert np.max(fbr.comb_sol_bin_ends - fbr.comb_sol_bins[:-1])*24/0.9856 < 4.2
    np.testing.assert_array_equal(fbr.comb_num_cameras, 30)

    # Both graphs have to work with the measured index and with single stations
    limits, savefig = [], FluxBatch.plt.savefig

    def saveWithLimits(*args, **kwargs):
        """ Keep the limits of the time axis, because the figure is closed afterwards. """

        limits.append(FluxBatch.plt.gcf().axes[0].get_xlim())
        savefig(*args, **kwargs)

    monkeypatch.setattr(FluxBatch.plt, 'savefig', saveWithLimits)
    for only_flux in (False, True):
        FluxBatch.plotBatchFlux(fbr, str(tmp_path), 'graph_{:d}'.format(only_flux), only_flux=only_flux,
            compute_single=only_flux, show_plot=False)
        assert (tmp_path/'graph_{:d}.png'.format(only_flux)).exists()

    # The graphs show all observations, also a single station before the first bin of the combined flux
    fbr.single_station_flux[0][1] = 139.
    FluxBatch.plotBatchFlux(fbr, str(tmp_path), 'graph_single', compute_single=True, show_plot=False)
    assert len(limits) == 3
    assert max(sol_beg for sol_beg, _ in limits) < 140 and min(sol_end for _, sol_end in limits) > 140.99
    assert limits[2][0] < 139


def test_batch_without_stations(monkeypatch, tmp_path):
    """ A year in which all nights were rejected gives no bins, also if the index is known from other years. """

    grid = np.radians(np.arange(140., 141., 0.01))
    monkeypatch.setattr(FluxBatch, 'computeTimeIntervalsParallel', lambda *a, **k: [])
    monkeypatch.setattr(FluxBatch, 'loadShower', lambda *a, **k: SimpleNamespace(name='PER',
        mass_index=Flux.calculateMassIndex(2.)))
    monkeypatch.setattr(FluxBatch, 'calculateFixedBins', lambda *a, **k: (grid, []))
    monkeypatch.setattr(FluxBatch, 'computeBatchFluxParallel', lambda *a, **k: ([], [], [], []))
    fbr = FluxBatch.fluxBatch(Config(), 'PER', None, [], block_geometry=True, metadata_dir=str(tmp_path),
        index_reference=FluxBatch.PopulationIndex(2.))
    assert not len(fbr.comb_flux)
    assert fbr.population_index.table_index == pytest.approx(2.)

    # Showers which are only in the general list have no mass index
    monkeypatch.setattr(FluxBatch, 'loadShower', lambda *a, **k: SimpleNamespace(name='NOO'))
    assert not len(FluxBatch.fluxBatch(Config(), 'NOO', None, [], metadata_dir=str(tmp_path)).comb_flux)


def test_smallest_exposure(monkeypatch, tmp_path):
    """ The measured index changes the time-area product at +6.5, but not the length of the bins. """

    grid = np.radians(np.arange(140., 140.5, 0.01))
    values = np.ones(len(grid) - 1)
    rows = [('XX{:04d}'.format(i), (grid, [datetime.datetime(2021, 8, 12)]*len(grid), 30.*values, 1e9*values, values,
        mag*values, 45*values, 60*values, 20*values, 6e4*values, mag*values)) for i, mag in enumerate((0., 1., 3.))]
    monkeypatch.setattr(FluxBatch, 'computeTimeIntervalsParallel', lambda *a, **k: [])
    monkeypatch.setattr(FluxBatch, 'loadShower', lambda *a, **k: SimpleNamespace(name='PER'))
    monkeypatch.setattr(FluxBatch, 'calculateFixedBins', lambda *a, **k: (grid, []))
    monkeypatch.setattr(FluxBatch, 'computeBatchFluxParallel', lambda *a, **k: ([], rows, [], [2.]*3))
    results = [FluxBatch.fluxBatch(Config(), 'PER', Flux.calculateMassIndex(2.), [], min_meteors=1, min_tap=6,
        min_bin_duration=0., block_geometry=True, measure_index=measure, metadata_dir=str(tmp_path))
        for measure in (False, True)]

    # Three cameras with 1000 km^2 h each reach the limit after two bins. All record the same number of meteors, so the
    #   measured index is lower than the given one and the time-area product is larger.
    for fbr in results:
        np.testing.assert_array_equal(np.diff(fbr.combined_bins, axis=1), 2)
    assert np.min(results[1].comb_ta_prod/results[0].comb_ta_prod) > 1.1

    # The limit in the graph is on the scale of the time-area products. Here every bin has just reached it.
    for fbr in results:
        np.testing.assert_allclose(fbr.comb_ta_prod/1e9, fbr.comb_min_tap)
    assert np.all(results[1].comb_min_tap > results[0].comb_min_tap)


@pytest.mark.parametrize("old_matplotlib", [False, True])
def test_only_points_in_the_graphs(old_matplotlib, monkeypatch):
    """ The graphs show the measured points with their error bars, and no curve which was fitted to them. """

    # The title of a legend can only be aligned since Matplotlib 3.6
    if old_matplotlib:

        def initOldLegend(legend, *args, **kwargs):
            """ Refuse the argument which older versions don't have. """

            if 'alignment' in kwargs:
                raise TypeError("__init__() got an unexpected keyword argument 'alignment'")
            init(legend, *args, **kwargs)

        init = Legend.__init__
        monkeypatch.setattr(Legend, '__init__', initOldLegend)
        monkeypatch.delattr(Legend, 'set_alignment', raising=False)

    sol = np.arange(358., 362., 0.05)
    rate, ones = 2 + np.exp(-(sol - 360)**2), np.ones(len(sol))
    fbr = SimpleNamespace(comb_sol_tap_weighted=sol, comb_ta_prod=1e10*ones, comb_num_meteors=100*ones,
        num_meteors=100*ones, time_area_product=1e10*ones, ci=0.95,
        smoothCurve=lambda values: pytest.fail("A curve was fitted for the graph"))

    # Overview graph. The points on both sides of the equinox aren't joined
    fig, ax = FluxBatch.plt.subplots()
    FluxBatch._plotRatePanel(ax, fbr, rate, (rate - 0.1, rate + 0.1), (rate - 0.2, rate + 0.2), 'Rate', 'Rate')
    assert [line.get_linestyle() for line in ax.lines] == ['None']
    np.testing.assert_allclose(ax.lines[0].get_xdata(), sol%360)
    np.testing.assert_allclose(ax.lines[0].get_ydata(), rate)
    FluxBatch.plt.close(fig)

    # Simple graph of a shower without a model of the usual activity
    fig, ax = FluxBatch.plt.subplots()
    ax.set_xlim(0, 360)
    FluxBatch._plotActivityPanel(ax, fbr, [[i] for i in range(len(sol))], rate, (rate - 0.1, rate + 0.1), None, 'Rate',
        'Rate')
    assert [line.get_linestyle() for line in ax.lines] == ['None']
    FluxBatch.plt.close(fig)


@pytest.mark.parametrize("peak, covered", [(140., True), (143., False)])
def test_activity_maximum_in_the_index_graph(peak, covered):
    """ The panel of the population index shows the maximum of the activity, if it was observed. """

    fig, ax = FluxBatch.plt.subplots()
    sol = np.arange(138., 142., 0.05)
    rate, ones = 2 + np.exp(-(sol - peak)**2), np.ones(len(sol))
    fbr = SimpleNamespace(ci=0.95, population_index=FluxBatch.PopulationIndex(2.), comb_sol_bins=sol,
        comb_sol_bin_ends=sol[1:], comb_flux_lm_m=rate, mass_relation=MassRelation(1e-6, 2.2, True),
        smoothCurve=lambda values: FluxBatch.smoothActivity(sol, values, 1e3*ones, 1e6*ones))
    FluxBatch._plotIndexPanel(ax, fbr)
    lines = [line for line in ax.lines if 'Activity maximum' in str(line.get_label())]
    assert len(lines) == covered
    if covered:
        assert lines[0].get_xdata()[0] == pytest.approx(peak, abs=0.05)

    # The scale on the right side gives the mass indices of this shower
    mass_ax, = [other for other in fig.axes if other.get_ylabel() == "Mass index"]
    labels = [float(label.get_text()) for label in mass_ax.get_yticklabels()]
    assert len(labels) > 2
    np.testing.assert_allclose(labels, 1 + 2.2*np.log10(mass_ax.get_yticks()), atol=1e-6)
    FluxBatch.plt.close(fig)


def test_correction_in_the_zhr_graph():
    """ The graph of the ZHR says how much fainter the meteors are for the eye. """

    fig, ax = FluxBatch.plt.subplots()
    rate = np.full(3, 50.)
    fbr = SimpleNamespace(comb_sol_tap_weighted=np.arange(3.), visual_offset=1.54, comb_zhr=rate,
        comb_zhr_lower=rate, comb_zhr_upper=rate, comb_zhr_index_lower=rate, comb_zhr_index_upper=rate,
        smoothCurve=lambda values: None)
    FluxBatch._plotZHRPanel(ax, fbr)
    assert any('1.5 mag fainter for the eye' in text.get_text() for text in ax.get_legend().get_texts())
    FluxBatch.plt.close(fig)


def test_missing_flux_calibration():
    """ Nights with cloud intervals but no flux platepars can use the meteor photometry. """

    good = 'FF_XX0001_20211213_010000_000_0000000.fits'
    other = 'FF_XX0001_20211213_020000_000_0000256.fits'
    epoch = Flux.datetime2JD(Flux.FFfile.filenameToDatetime(good))
    stamps = {other: SimpleNamespace(mag_lev=12.), good: SimpleNamespace(mag_lev=10.)}
    sensor = {other: [5.], good: [3.]}
    calibration = Flux._BinCalibration(sensor, stamps, None)
    assert calibration.measure([], epoch) == (3., 10.)
    assert calibration.measure([good, other], epoch) == (4., 11.)
    assert calibration.measure([], epoch + 0.04) == (5., 12.)

    # Prefer the clear-time photometry when available, including in a bin with missing FF matches.
    calibration = Flux._BinCalibration(sensor, {other: stamps[other]}, {good: stamps[good]})
    assert calibration.measure([good], epoch) == (3., 10.)
    assert calibration.measure([], epoch + 0.04) == (5., 10.)


def test_meteor_limit():
    """ The limit of the detector follows the zero point, by slightly less than one to one. The star width and the
        vertical speed make a small difference.
    """

    # Reference values, a better zero point, a meteor on half as many frames and stars which are twice as wide. The
    #   speed makes no difference if there are enough frames.
    flux_config = Flux.FluxConfig()
    limits = [Flux.meteorLMModel(p0, speed, fwhm, flux_config)
        for p0, speed, fwhm in [(10., 25e3, 2.2), (11., 25e3, 2.2), (10., 5e4, 2.2), (10., 25e3, 4.4), (10., 1e4, 2.2)]]
    np.testing.assert_allclose(limits, [3.211, 4.151, 2.8377, 2.7233, 3.211], atol=1e-3)

    # It has to be brighter than the limit for stars, which is judged on averages of many frames
    assert limits[0] < Flux.stellarLMModel(10.) - 2


def test_intensity_filter():
    """ The filter of older configuration files rejects faint meteors, the more of them the higher the multiplier. """

    # Limits for trails of 1, 4 and 8 star widths. The filter is off, too weak to have an effect, partly effective,
    #   and at the usual and at a higher value.
    limits = []
    for multiplier in (0., 1., 1.5, 2.5, 3.):
        flux_config = Flux.FluxConfig()
        flux_config.min_patch_intensity_multiplier = multiplier
        limits.append(Flux.meteorLMModel(10., 2e4, 2.2, flux_config)
            - Flux.meteorLMLoss(1e5, np.array([1., 4., 8.]), 2e4, flux_config)[1])

    np.testing.assert_allclose(limits, [[3.211, 2.7534, 2.2959], [3.211, 2.7534, 2.2959], [2.9756, 2.7534, 2.2959],
        [2.421, 2.421, 1.9634], [2.2230, 2.2230, 1.7655]], atol=1e-3)

    # The number of frames is less important if the brightness on the image decides
    slow, fast = [Flux.meteorLMModel(10., speed, 2.2, flux_config) for speed in (25e3, 5e4)]
    assert slow - fast == pytest.approx(0.1445, abs=1e-3)


@pytest.mark.parametrize('version, options, expected', [
    # Before the neural network. The earliest default was too low to have an effect.
    ('20210105_120000', 'min_patch_intensity_multiplier: 2.5', 2.5),
    ('20210105_120000', '', 1.),
    # With the network, the filter was only off if the file already had the option
    ('20240105_120000', 'min_patch_intensity_multiplier: 2.5', 2.5),
    ('20240105_120000', 'min_patch_intensity_multiplier: 2.5 ; note\nml_filter: 0.85 ; note', 0.),
    ('20240105_120000', 'min_patch_intensity_multiplier: 2.5\nml_filter: -1', 2.5),
    ('20240105_120000', '', 0.),
    # The present version reads the file correctly, and so does a file without a version
    ('20270105_120000', 'min_patch_intensity_multiplier: 2.5', 9.),
    ('', 'min_patch_intensity_multiplier: 2.5', 9.),
])
def test_filter_of_older_nights(tmp_path, version, options, expected):
    """ The filter setting of a night depends on the version of RMS which detected the meteors. """

    config_path = tmp_path/'.config'
    config_path.write_text('[MeteorDetection]\nk1: 3.5\n{:s}\n'.format(options))
    ftp_path = tmp_path/'FTPdetectinfo_XX0001.txt'
    ftp_path.write_text('Meteor Count = 000000\n-----\nProcessed with RMS 1.0 {:s} on 2027-01-05 06:00:00 UTC\n'.format(
        version + ' 837fbed8403ccb934891d9642f88809e246ce9a0' if version else ' '))

    # The value of the present version is different, to see where the result comes from
    config = SimpleNamespace(config_file_name=str(config_path), min_patch_intensity_multiplier=9.)
    assert Flux.findIntensityFilterMultiplier(config, str(ftp_path)) == expected

    # Without the file, the setting of the present version is the only information
    assert Flux.findIntensityFilterMultiplier(config, str(tmp_path/'missing.txt')) == 9.


@pytest.mark.parametrize('processed, options, expected', [
    ('2020-11-12 16:26:45.201165 UTC', 'min_patch_intensity_multiplier: 2.5', 2.5),
    ('2023-07-28 11:46:25.258146 UTC', 'min_patch_intensity_multiplier: 2.5', 2.5),
    ('2023-07-28 11:46:25.258146 UTC', 'min_patch_intensity_multiplier: 2.5\nml_filter: 0.85', 0.),
    ('2027-01-05 06:00:00.123456 UTC', 'min_patch_intensity_multiplier: 2.5', 9.),
])
def test_filter_without_version(tmp_path, processed, options, expected):
    """ Some stations don't know their version of RMS, but it can't be newer than the time of the processing. """

    config_path = tmp_path/'.config'
    config_path.write_text('[MeteorDetection]\n{:s}\n'.format(options))
    ftp_path = tmp_path/'FTPdetectinfo_XX0001.txt'
    ftp_path.write_text('Meteor Count = 000000\n-----\nProcessed with RMS 1.0   on {:s}\n'.format(processed))

    config = SimpleNamespace(config_file_name=str(config_path), min_patch_intensity_multiplier=9.)
    assert Flux.findIntensityFilterMultiplier(config, str(ftp_path)) == expected


def test_meteor_limit_losses():
    """ Distant meteors and long trails are harder to detect, a trail of two star widths costs nothing. """

    distance, trail = Flux.meteorLMLoss(np.array([1e5, 2e5, 1e6]), np.array([0., 2., 20.]), 4e4, Flux.FluxConfig())
    np.testing.assert_allclose(distance, [0., 1.505, 5.], atol=1e-3)
    np.testing.assert_allclose(trail, [0., 0., Flux.FluxConfig().trail_loss], atol=1e-3)


@pytest.mark.parametrize('scale, height', [(0.6, 200.), (1., 1500.), (0., 0.)])
def test_block_sensitivity(scale, height):
    """ The vignetting and the extinction are separated again and replaced by the losses of the meteors. """

    flux_config = Flux.FluxConfig()
    platepar = SimpleNamespace(extinction_scale=scale, elev=height)

    # Sensitivities as they are stored with the blocks, for a known vignetting
    elevation = np.array([90., 90., 30., 20.])
    vignetting = np.array([0., 1., 0., 0.5])
    extinction = scale*(Flux.atmosphericExtinctionCorrection(elevation, height)
        - Flux.atmosphericExtinctionCorrection(90., height))
    stored = 10**(-0.4*(vignetting + extinction))

    # The air mass is almost 1/sin(elevation)
    loss = -2.5*np.log10(Flux.blockSensitivity(elevation, stored, platepar, flux_config))
    air_mass = np.array([0., 0., 1., 1.92])
    expected = flux_config.vignetting_share*vignetting + flux_config.horizon_loss*air_mass
    np.testing.assert_allclose(loss, expected, atol=2e-3)

    # A block slightly brighter than the centre has no negative vignetting
    assert Flux.blockSensitivity(np.array([90.]), np.array([1.01]), platepar, flux_config)[0] == pytest.approx(1.)


@pytest.mark.parametrize('multiplier', [0., 2.5])
def test_detection_curve(multiplier):
    """ The factor of the gradual limit is the integral of the detection curve over a power law. """

    flux_config = Flux.FluxConfig()
    flux_config.min_patch_intensity_multiplier = multiplier
    steepness = flux_config.intensity_filter_steepness if multiplier else flux_config.detection_steepness

    # Recorded share of the meteors at every magnitude relative to the limit, averaged over the scatter
    mag = np.arange(-30, 12, 0.01)
    scatter = np.linspace(-4, 4, 81)
    weights = np.exp(-scatter**2/2)
    curve = np.zeros_like(mag)
    for shift, weight in zip(flux_config.detection_scatter*scatter, weights/weights.sum()):
        curve += weight*flux_config.detection_best/(1 + np.exp(np.clip(steepness*(mag + shift), -700, 700)))

    def integrate(index):
        return np.sum(np.log(index)*index**mag*curve)*0.01

    for index in (1.6, 2., 2.5, 3.3):
        factor, offset = Flux.detectionCurveFactor(index, 4e4, flux_config)
        assert factor == pytest.approx(integrate(index), rel=2e-3)

        # The offset of the reference magnitude is the derivative of the logarithm
        numeric = np.log(integrate(index*1.001)/integrate(index/1.001))/(2*np.log(1.001))
        assert offset == pytest.approx(numeric, abs=2e-3)

    # With an index of one all magnitudes count the same, so only the highest share remains
    assert Flux.detectionCurveFactor(1., 4e4, flux_config) == pytest.approx((flux_config.detection_best, 0.))


def test_moon_brightness():
    """ The brightness of the moonlit sky depends on the phase, the elevation and the distance of the Moon. """

    # The formulas by hand: 1530 nanolamberts of moonlight and a dark sky of 98 nanolamberts
    full = Flux.moonBrightness(40., 0., 90., 45.)
    np.testing.assert_allclose(full, 15.5, rtol=0.01)

    # The half Moon is about ten times fainter, and the sky is brighter close to the Moon
    np.testing.assert_allclose(full/Flux.moonBrightness(40., 90., 90., 45.), 11.0, rtol=0.05)
    assert Flux.moonBrightness(40., 0., 30., 45.) > 1.4*full

    # The light grows evenly while the Moon is rising
    rising = [Flux.moonBrightness(elev, 0., 90., 45.) for elev in np.arange(-3, 8)]
    assert rising[0] == rising[1] == 0
    assert np.all(np.diff(rising[1:]) > 0)
    assert np.diff(rising).max() < 0.3*rising[-1]


def test_sky_brightness():
    """ The Moon and the Sun are taken at the right place, and the twilight doubles with every degree. """

    # A full Moon in the south lights up the southern sky more than the northern sky
    full_moon = Flux.datetime2JD(datetime.datetime(2021, 12, 19))
    (north, twilight), (south, _) = [Flux.skyBrightness(full_moon, 45., 15., azim, 45.) for azim in (0., 180.)]
    np.testing.assert_allclose(north, 20.6, rtol=0.02)
    assert south > 1.5*north
    assert twilight < 1e-3

    # The twilight at the new Moon, when the Sun is 18, 14 and 12 degrees below the horizon
    observer = Flux.ephem.Observer()
    observer.lat, observer.lon = np.radians(45.), np.radians(15.)
    observer.pressure = 0
    for depression, expected in ((18, 1/16), (14, 1), (12, 4)):
        observer.date = '2021/8/8 12:00'
        observer.horizon = -np.radians(depression)
        dusk = observer.next_setting(Flux.ephem.Sun(), use_center=True)
        moonlight, twilight = Flux.skyBrightness(float(dusk) + 2415020, 45., 15., 0., 45.)
        np.testing.assert_allclose(twilight, expected, rtol=0.02)
        assert moonlight == 0


def test_bright_sky_efficiency():
    """ The loss of meteors grows with the brightness of the sky. A bright twilight isn't used. """

    flux_config = Flux.FluxConfig()
    moon, twilight = flux_config.moonlight_scale, flux_config.twilight_max

    def loss(*sky):
        """ Logarithm of the lost share. """
        return -np.log(Flux.brightSkyEfficiency(*sky, flux_config))

    # Half of the loss in the moonlight is reached at the scale. The loss in the twilight is proportional to its light
    np.testing.assert_allclose(loss(0., 0.), 0)
    np.testing.assert_allclose(loss(moon, 0.), flux_config.moonlight_loss/2)
    np.testing.assert_allclose(loss(1e6, 0.), flux_config.moonlight_loss, rtol=1e-4)
    np.testing.assert_allclose([loss(0., 1.), loss(0., twilight)], flux_config.twilight_loss*np.array([1, twilight]))

    # Both together are worse than each of them, but not as bad as their sum
    single = [loss(moon, 0.), loss(0., twilight)]
    assert max(single) < loss(moon, twilight) < sum(single)

    # Nothing is left when the Sun is less than 12 degrees below the horizon
    assert Flux.brightSkyEfficiency(0., 2**(-12.01 - Flux.TWILIGHT_SUN_ELEVATION), flux_config) > 0.8
    assert Flux.brightSkyEfficiency(0., 2**(-11.99 - Flux.TWILIGHT_SUN_ELEVATION), flux_config) == 0


def test_bright_sky_exposure(monkeypatch):
    """ A bin under a bright sky has a smaller time-area product than the same bin under a dark sky, at the same limit.
    """

    # Keep the radiant away from the centre of the field
    monkeypatch.setattr(Flux, 'raDec2AltAz', lambda *args: (0., 45.))
    shower = SimpleNamespace(name='PER', computeApparentRadiant=lambda *args, **kwargs: (0., 80., 59000.))
    platepar = SimpleNamespace(lat=45., lon=15., elev=200., F_scale=15.6, extinction_scale=0.6)
    layers = {100000: {0: [1e9, 90., 45., 1., 141000.]}}
    start = datetime.datetime(2021, 12, 19)
    intervals = [(start, start + datetime.timedelta(minutes=5))]
    calibration = {'frame': SimpleNamespace(mag_lev=10.)}
    flux_config = Flux.FluxConfig()
    flux_config.block_geometry = True

    # Compute the same bin with one meteor under a dark sky, with moonlight and in a bright twilight
    limits, exposures, areas, references, meteors = [], [], [], [], []
    for sky in ((0., 0.), (10., 0.), (0., 5.)):
        monkeypatch.setattr(Flux, 'skyBrightness', lambda *args: sky)
        meteor = SimpleNamespace(mag_array=[1.])
        result = Flux.computeFluxCorrectionsOnBins([([meteor], ['frame'])], intervals, 1.75, 2., shower, 5., flux_config,
            SimpleNamespace(fps=25.), layers, 59000., 90., 45., 141000., calibration, calibration, platepar, 0.,
            {'frame': [2.]}, ref_height=100., verbose=False, fixed_bins=True)
        meteors.append(result[5][0])
        areas.append(result[6][0])
        exposures.append(result[7][0])
        limits.append(result[14][0])
        references.append(result[0].reference_mag_data[0])

    # The area and the time-area product shrink by the lost share, the limit stays
    efficiency = Flux.brightSkyEfficiency(10., 0., flux_config)
    assert exposures[0] > 0
    np.testing.assert_allclose(exposures[1]/exposures[0], efficiency, rtol=1e-6)
    np.testing.assert_allclose(areas[1]/areas[0], efficiency, rtol=1e-6)
    np.testing.assert_allclose(limits[1], limits[0])
    np.testing.assert_allclose(references[1], references[0])

    # The bin in the bright twilight isn't used at all, and its meteor isn't counted
    assert meteors == [1, 1, 0]
    assert areas[2] == exposures[2] == 0


def test_limit_follows_elevation(monkeypatch):
    """ A meteor from a low radiant is visible for longer, so the detector finds fainter meteors. """

    monkeypatch.setattr(Flux, 'skyBrightness', lambda *args: (0., 0.))
    shower = SimpleNamespace(name='PER', computeApparentRadiant=lambda *args, **kwargs: (0., 0., 59000.))
    platepar = SimpleNamespace(lat=45., lon=15., elev=200., F_scale=15.6, extinction_scale=0.6)
    layers = {100000: {0: [1e9, 90., 45., 1., 141000.]}}
    start = datetime.datetime(2021, 12, 19)
    intervals = [(start, start + datetime.timedelta(minutes=5))]
    calibration = {'frame': SimpleNamespace(mag_lev=10.)}
    flux_config = Flux.FluxConfig()
    flux_config.block_geometry = True

    # The radiant is 80 and 25 degrees above the horizon, so the vertical speeds are 58 and 25 km/s
    changes = []
    for elev in (80., 25.):
        monkeypatch.setattr(Flux, 'trueRaDec2ApparentAltAz', lambda *args, **kwargs: (0., elev))
        table = Flux.computeFluxCorrectionsOnBins([([], ['frame'])], intervals, 1.75, 2., shower, 5., flux_config,
            SimpleNamespace(fps=25.), layers, 59000., 90., 45., 141000., calibration, calibration, platepar, 0.,
            {'frame': [2.]}, ref_height=100., verbose=False, fixed_bins=True)[0]

        # Compare the limit in the middle of the field with that for a slow meteor
        trail = 15.6*table.ang_vel_data[0]/(25*2.)
        slow = Flux.meteorLMModel(10., 1e4, 2., flux_config) - sum(Flux.meteorLMLoss(141000., trail, 1e4, flux_config))
        changes.append(table.meteor_lm_data[0] - slow)

    np.testing.assert_allclose(changes, [-0.4542, 0.], atol=1e-3)


def test_smooth_activity():
    """ The smooth curve keeps a narrow peak, averages the quiet parts and leaves out long gaps. """

    generator = np.random.default_rng(3)
    sol = np.r_[np.arange(256., 259., 0.03), np.arange(260.6, 264., 0.03)]
    truth = 0.2 + 2*np.exp(-0.5*((sol - 262.1)/0.15)**2)
    exposure = np.full(len(sol), 500.)

    # Every meteor is counted by four cameras
    rate = 4*generator.poisson(truth*exposure/4)/exposure
    grid, smooth, error, width = FluxBatch.smoothActivity(sol, rate, exposure, rate*exposure, count_scatter=4)

    peak = np.nanargmax(smooth)
    assert abs(grid[peak] - 262.1) < 0.1
    np.testing.assert_allclose(smooth[peak], 2.2, rtol=0.1)
    assert width[peak] < 0.2 < width[0]
    assert np.isnan(smooth[(grid > 259.6) & (grid < 260.)]).all()

    # The error can't be smaller than the errors which are common to all points of the peak
    assert 0.5*FluxBatch.COMMON_ERROR < error[peak]/smooth[peak] < 2*FluxBatch.COMMON_ERROR

    # There's no curve through a few points
    assert FluxBatch.smoothActivity(sol[:5], rate[:5], exposure[:5], rate[:5]*exposure[:5]) is None


def test_smooth_activity_single_bin():
    """ An outburst is kept even if it's covered by a single bin, because its number of meteors is known. """

    generator = np.random.default_rng(5)
    sol = np.arange(135., 145., 0.1)
    truth = np.exp(-0.5*((sol - 140)/1.5)**2)
    outburst = 65
    truth[outburst] = 2.5
    exposure = np.full(len(sol), 400.)
    meteors = generator.poisson(truth*exposure)
    rate = meteors/exposure
    grid, smooth, error, width = FluxBatch.smoothActivity(sol, rate, exposure, meteors)

    peak = np.nanargmax(smooth)
    assert abs(grid[peak] - sol[outburst]) < 0.02
    np.testing.assert_allclose(smooth[peak], rate[outburst], rtol=0.07)

    # The error of the curve isn't smaller than those of this one bin
    assert error[peak] > np.sqrt(meteors[outburst])/exposure[outburst]


def test_smooth_activity_near_outburst(monkeypatch):
    """ An outburst needs a narrow smoothing, but it doesn't change the curve far away from it. """

    # Compare the curves also if the activity doesn't change significantly
    monkeypatch.setattr(FluxBatch, 'MIN_EVIDENCE', -np.inf)
    generator = np.random.default_rng(8)
    sol = np.arange(130., 150., 0.05)
    normal = generator.normal(1, 0.05, len(sol))
    outburst = normal + 5*np.exp(-0.5*((sol - 140)/0.05)**2)
    exposure, meteors = np.ones(len(sol)), np.full(len(sol), 400)
    grid, smooth, _, width = FluxBatch.smoothActivity(sol, outburst, exposure, meteors)
    _, expected, _, _ = FluxBatch.smoothActivity(sol, normal, exposure, meteors)

    far = np.abs(grid - 140) > 2
    np.testing.assert_allclose(smooth[far], expected[far], rtol=0.03)
    assert width[np.argmax(smooth)] < 0.06 < 0.3 < width[far].min()
    assert smooth.max() > 5


def test_smooth_activity_one_width():
    """ The whole season is smoothed with one width, unless the data clearly need another one somewhere. """

    # A broad maximum, with and without a dip which lasts for 12 hours
    sol = np.arange(200., 212., 0.08)
    broad = 0.3 + np.exp(-0.5*((sol - 206)/2)**2)
    with_dip = broad*(1 - 0.6*np.exp(-0.5*((sol - 209)/0.2)**2))

    # Count the seasons in which the width changes
    changing = []
    for truth in (broad, with_dip):
        widths = []
        for seed in range(20):
            meteors = np.random.default_rng(seed).poisson(100, len(sol))
            widths.append(FluxBatch.smoothActivity(sol, meteors*truth/100, 100/truth, meteors)[3])
        changing.append(sum(np.ptp(width) > 0.01 for width in widths))
    assert changing[0] <= 4
    assert changing[1] >= 18


def test_short_observations():
    """ A few hours of observations only give a curve if the data show that the activity has changed. """

    # One night in which the radiant rises. The zenith exponent is off by its usual error
    sol = np.arange(207.1, 207.7, 0.023)
    elevation = np.linspace(30, 60, len(sol))
    exposure = 8*np.ones(len(sol))
    constant, changing = [], []
    for seed in range(20):
        generator = np.random.default_rng(seed)
        for truth, results in ((np.ones(len(sol)), constant), (np.linspace(1, 2.5, len(sol)), changing)):
            meteors = generator.poisson(10*exposure*truth*np.sin(np.radians(elevation))**0.2)
            results.append(FluxBatch.smoothActivity(sol, meteors/exposure, exposure, meteors, elevation=elevation))

    # The mean and its error, which contains the error of the zenith exponent
    means = [result for result in constant if np.isinf(result[3]).all()]
    assert len(means) >= 18
    for grid, smooth, error, width in means:
        assert np.ptp(smooth) == np.ptp(error) == 0
        assert np.abs(smooth[0] - 10) < 3*error[0]
        assert 0.04 < error[0]/smooth[0] < 0.15

    # A real change is kept
    assert sum(np.isfinite(result[3]).all() for result in changing) >= 18


def test_constant_rate():
    """ The curve has to describe the points better than a constant by more than its parameters do by chance. """

    # Two points with a variance of 2 around their mean of 2
    no_errors, ones = np.zeros((2, 2)), np.ones(2)
    rate = np.array([1., 3.])
    mean, error, evidence = FluxBatch.testConstantRate(rate, ones, ones, no_errors, rate, 2)
    np.testing.assert_allclose((mean, error, evidence), (2, 1, 1 - np.log(2)))

    # The second point has three times the time-area product
    mean, error, _ = FluxBatch.testConstantRate(rate, np.array([1., 3.]), ones, no_errors, rate, 2)
    np.testing.assert_allclose((mean, error), (2.5, np.sqrt(2.5*(0.25**2 + 0.75**2))))

    # An error of 10% which both points share doesn't average out, but it doesn't make them different either
    mean, error, shared_evidence = FluxBatch.testConstantRate(rate, ones, ones, no_errors + 0.01, rate, 2)
    np.testing.assert_allclose((error, shared_evidence), (np.sqrt(1 + 0.01*4), evidence))

    # No meteors at all
    assert FluxBatch.testConstantRate(0*ones, ones, ones, no_errors, 0*ones, 2) == (0, 0, 0)


def test_smooth_activity_noise():
    """ The noise of a broad activity doesn't make additional maxima. """

    sol = np.arange(200., 210., 0.08)
    truth = np.exp(-0.5*((sol - 205)/3)**2)
    maxima = 0
    for seed in range(20):
        meteors = np.random.default_rng(seed).poisson(60*truth)
        smooth = FluxBatch.smoothActivity(sol, meteors/60, 60*np.ones(len(sol)), meteors)[1]
        maxima += np.sum(np.diff(np.sign(np.diff(smooth))) < 0)
    assert 20 <= maxima <= 22


def test_smooth_activity_high_points():
    """ One point which is too high by seven times its error isn't taken for a peak, but three of them in a row are. """

    sol = np.arange(200., 210., 0.08)
    for points, peak in ((1, False), (3, True)):
        meteors = 100*np.exp(-0.5*((sol - 205)/3)**2)
        meteors[40:40 + points] += 7*np.sqrt(meteors[40:40 + points])
        width = FluxBatch.smoothActivity(sol, meteors/100, 100*np.ones(len(sol)), meteors)[3]
        assert (width.min() < 0.3*width.max()) == peak


def test_smooth_activity_few_meteors(monkeypatch):
    """ The error of the curve contains the statistical errors, also where a point stands alone or has no meteors. """

    # Compare the curves also if the activity doesn't change significantly
    monkeypatch.setattr(FluxBatch, 'MIN_EVIDENCE', -np.inf)
    sol = 100 + 3.*np.arange(10)
    meteors = np.r_[1, np.zeros(9)]
    grid, smooth, error, _ = FluxBatch.smoothActivity(sol, meteors/10, np.full(10, 10.), meteors)
    points = np.searchsorted(grid, sol - 0.005)
    assert (error[points] > 0.05).all()


def test_smooth_activity_shared_errors(monkeypatch):
    """ Errors which last for hours are not taken for changes of the activity. """

    generator = np.random.default_rng(8)
    sol = np.arange(200., 206., 0.04)
    duration = (np.subtract.outer(sol, sol)/FluxBatch.COMMON_ERROR_DURATION)**2
    shared = generator.multivariate_normal(np.zeros(len(sol)), 0.08**2*np.exp(-0.5*duration))
    rate = 1 + shared + generator.normal(scale=0.03, size=len(sol))

    # Without the correction the curve follows these errors. Compare the curves although the activity doesn't change
    monkeypatch.setattr(FluxBatch, 'MIN_EVIDENCE', -np.inf)
    exposure, meteors = np.ones(len(sol)), np.full(len(sol), 0.03**-2)
    monkeypatch.setattr(FluxBatch, "COMMON_ERROR", 0.08)
    corrected = FluxBatch.smoothActivity(sol, rate, exposure, meteors)[1]
    monkeypatch.setattr(FluxBatch, "COMMON_ERROR", 0)
    uncorrected = FluxBatch.smoothActivity(sol, rate, exposure, meteors)[1]
    assert np.std(corrected) < 0.5*np.std(uncorrected)


def test_index_compares_cameras_within_a_region():
    """ Cameras in different parts of the world and in different years are not compared to measure the index. """

    sol_bins = np.radians(np.arange(200., 200.4, 0.1))
    table = lambda year: (sol_bins, [datetime.datetime(year, 10, 13)], np.full(3, 5), np.full(3, 1e9), np.ones(3),
        np.full(3, 1.5))
    stations = [('HR0001', table(2025)), ('SI0001', table(2025)), ('US0001', table(2025)), ('KR0001', table(2025)),
        ('HR0001', table(2024))]
    counts = FluxBatch.collectCameraCounts(stations, sol_bins)

    # Croatia and Slovenia are in the same part of the world
    croatia, slovenia, usa, korea, last_year = counts.time_bin.reshape(5, 3)
    np.testing.assert_array_equal(croatia, slovenia)
    assert len(np.unique([croatia, usa, korea, last_year])) == 12
    assert len(np.unique(counts.season)) == 4

    # Croatia is the same camera in both years
    np.testing.assert_array_equal(np.unique(counts.camera), np.arange(4))


def test_combine_cameras():
    """ Two bins share the errors of the cameras which observed in both of them, and those of their countries. """

    # The first camera has two observing intervals. The third one never had a clear sky
    sol_bins = np.radians(np.arange(200., 200.7, 0.1))
    table = lambda beg, end, area: (sol_bins[beg:end + 1], None, None, np.full(end - beg, area), np.ones(end - beg))
    stations = [('XX0001', table(0, 2, 3.)), ('XX0002', table(0, 6, 1.)), ('XX0001', table(4, 5, 1.)),
        ('XX0003', table(0, 6, 0.))]
    combined_bins = np.array([[0, 2], [2, 4], [4, 6]])
    cameras, errors = FluxBatch.combineCameras(stations, sol_bins, combined_bins)

    # Shares of the first camera: 6 of 8, 0 of 2 and 1 of 3
    np.testing.assert_array_equal(cameras, [2, 1, 2])
    share = np.array([6/8, 0, 1/3])
    camera_error, country_error = unknownCameraErrors()
    single = camera_error**2*(np.outer(share, share) + np.outer(1 - share, 1 - share))
    np.testing.assert_allclose(errors, single + country_error**2)

    # The errors are smaller if the factors of the cameras are known
    known = FluxBatch.combineCameras(stations, sol_bins, combined_bins, dict(XX0001=0, XX0002=0, XX0003=0))[1]
    np.testing.assert_allclose(known, single*(FluxBatch.CAMERA_ERROR/camera_error)**2 + FluxBatch.COUNTRY_ERROR**2)

    # The errors of a country are only shared by its own cameras
    stations[1] = ('YY0002', stations[1][1])
    errors = FluxBatch.combineCameras(stations, sol_bins, combined_bins)[1]
    np.testing.assert_allclose(errors, single*(1 + (country_error/camera_error)**2))

    # No bins or no stations
    assert FluxBatch.combineCameras(stations, sol_bins, np.empty((0, 2), dtype=int))[1].shape == (0, 0)
    cameras, errors = FluxBatch.combineCameras([], sol_bins, np.array([[0, 2]]))
    assert cameras == 0 and errors == [[0]]


def test_smooth_activity_single_cameras(monkeypatch):
    """ Hours when only one camera observed don't make a false maximum. """

    # A camera which records 40% too many meteors observes together with 19 others, except for 7 hours in the middle
    monkeypatch.setattr(FluxBatch, 'MIN_EVIDENCE', -np.inf)
    sol = np.arange(200., 206., 0.05)
    alone = np.abs(sol - 203) < 0.15
    shares = np.full((len(sol), 20), 1/20)
    shares[alone] = np.eye(20)[0]
    rate = 1 + 0.4*shares[:, 0] + np.random.default_rng(4).normal(scale=0.05, size=len(sol))

    data = sol, rate, np.ones(len(sol)), np.full(len(sol), 0.05**-2)
    ignored = FluxBatch.smoothActivity(*data)
    camera_errors = 0.27**2*shares@shares.T
    known = FluxBatch.smoothActivity(*data, camera_errors=camera_errors)
    middle = np.abs(known[0] - 203) < 0.1
    assert ignored[1][middle].max() > 1.25
    assert known[1][middle].max() < 1.15

    # The errors of 20 cameras don't become smaller with more nights
    smallest = 0.27/np.sqrt(20)
    assert ignored[2].min() < 0.7*smallest
    assert known[2].min() > 0.99*smallest

    # Points without a flux are left out together with their cameras
    rate[[5, 60]] = np.nan
    kept = np.isfinite(rate)
    curve = FluxBatch.smoothActivity(sol, rate, *data[2:], camera_errors=camera_errors)
    expected = FluxBatch.smoothActivity(*[column[kept] for column in (sol, rate) + data[2:]],
        camera_errors=camera_errors[np.ix_(kept, kept)])
    np.testing.assert_allclose(curve, expected)


def test_smooth_activity_common_error():
    """ An error common to all points changes the error of the curve, but not its shape. """

    sol = np.arange(200., 206., 0.05)
    activity = 0.1 + np.exp(-0.5*((sol - 203)/0.4)**2)
    exposure = np.full(len(sol), 100.)
    meteors = np.random.default_rng(6).poisson(exposure*activity)

    data = sol, meteors/exposure, exposure, meteors
    alone = FluxBatch.smoothActivity(*data)
    common = FluxBatch.smoothActivity(*data, camera_errors=np.full((len(sol), len(sol)), 0.3**2))
    np.testing.assert_allclose(common[1], alone[1])
    np.testing.assert_allclose(common[2]**2, alone[2]**2 + (0.3*alone[1])**2)


def test_zenith_error():
    """ The flux is less certain when the radiant is low. """

    error = FluxBatch.calculateZenithError(np.array([90., 60., 30., 15., 5., np.nan]))
    np.testing.assert_allclose(error[[0, 5]], 0, atol=1e-12)
    assert (np.diff(error[:5]) > 0).all()

    # At 30 degrees the exponent counts with ln(2)
    np.testing.assert_allclose(error[2], np.log(2)*FluxBatch.ZENITH_EXPONENT_ERROR)


def test_smooth_activity_few_points():
    """ Where there are few points, their noise doesn't make steps in the curve. """

    # A broad maximum with one point of 50 meteors every 10 hours
    sol = np.arange(38., 56., 0.4)
    activity = 0.3 + np.exp(-0.5*((sol - 46.5)/3)**2)

    # Count the seasons in which the curve has more than one maximum
    false_maxima = 0
    for seed in range(30):
        meteors = np.random.default_rng(seed).poisson(50, len(sol)).astype(float)
        smooth = FluxBatch.smoothActivity(sol, meteors*activity/50, 50/activity, meteors)[1]
        rising = np.sign(np.diff(smooth))
        rising = rising[rising != 0]
        false_maxima += np.sum(np.diff(rising) < 0) > 1

    assert false_maxima <= 3


def test_smooth_activity_low_radiant():
    """ A flux which is too high whenever the radiant is low doesn't make additional maxima. """

    # The radiant rises every night, and the zenith exponent is off by 1.5 times its usual error
    generator = np.random.default_rng(4)
    time = np.arange(0, 0.4, 0.03)
    sol = (np.arange(200, 208)[:, np.newaxis] + time).ravel()
    elevation = np.tile(np.linspace(15, 75, len(time)), 8)
    truth = np.exp(-0.5*((sol - 204)/2)**2)
    offset = 1.5*FluxBatch.ZENITH_EXPONENT_ERROR
    rate = truth*np.sin(np.radians(elevation))**-offset*generator.normal(1, 0.025, len(sol))

    def countMaxima(smooth):
        smooth = smooth[np.isfinite(smooth)]
        return np.sum(np.diff(np.sign(np.diff(smooth))) < 0)

    exposure = np.sin(np.radians(elevation))
    known, unknown = [FluxBatch.smoothActivity(sol, rate, exposure, np.full(len(sol), 2000), elevation=values,
        max_gap=(1., 1.))
        for values in (elevation, None)]
    assert countMaxima(known[1]) == 1 < countMaxima(unknown[1])


def test_smooth_activity_zenith_error_of_the_season(monkeypatch):
    """ The error of the zenith exponent doesn't become smaller with more nights, because it's always the same. """

    # Compare the curves also if the activity doesn't change significantly
    monkeypatch.setattr(FluxBatch, 'MIN_EVIDENCE', -np.inf)
    sol = (np.arange(200, 208)[:, np.newaxis] + np.arange(0, 0.4, 0.03)).ravel()
    ones = np.ones(len(sol))
    _, smooth, error, width = FluxBatch.smoothActivity(sol, ones, ones, 1e4*ones, elevation=30*ones)

    # Several nights are averaged, but the error is still the one of a single point
    assert width.min() > 1
    assert np.nanmin(error/smooth) > FluxBatch.calculateZenithError(30.)


def test_smooth_activity_sparse_points(monkeypatch):
    """ A wide smoothing is compared over a longer period, as there are only a few points nearby. """

    # Compare the curves also if the activity doesn't change significantly
    monkeypatch.setattr(FluxBatch, 'MIN_EVIDENCE', -np.inf)
    # The rate is constant, so everything the curve shows is noise
    sol = np.arange(200., 230.)
    scatter = []
    for seed in range(10):
        meteors = np.random.default_rng(seed).poisson(100, len(sol))
        smooth = FluxBatch.smoothActivity(sol, meteors/100, 100*np.ones(len(sol)), meteors, max_gap=(2., 2.))[1]
        scatter.append(np.nanstd(smooth))
    assert np.mean(scatter) < 0.037


def test_smooth_curve_of_results(monkeypatch):
    """ The curve through the results of a batch knows the elevation of the radiant, the scatter of the counts and the
        cameras. """

    # Compare the curves also if the activity doesn't change significantly
    monkeypatch.setattr(FluxBatch, 'MIN_EVIDENCE', -np.inf)
    generator = np.random.default_rng(6)
    sol = np.arange(200., 206., 0.05)
    meteors = generator.poisson(40, len(sol))
    points = {'sol': sol, 'flux': meteors/40., 'ta_prod': 40*np.ones(len(sol)), 'num_meteors': meteors,
        'rad_elev': np.linspace(20, 70, len(sol)), 'camera_errors': 0.07*np.eye(len(sol))}

    # The bins of the graph are longer, and one of them has no meteors. The ZHR is a multiple of the flux.
    flux = np.array([1., 0., 2., 1.5])
    fbr = SimpleNamespace(comb_sol_tap_weighted=np.array([200., 202., 204., 206.]), comb_flux=flux, count_scatter=4.,
        curve_points=points)
    curve = FluxBatch.FluxBatchResults.smoothCurve(fbr, 2.5*flux)
    data = sol, 2.5*points['flux'], points['ta_prod'], meteors
    options = {'count_scatter': 4., 'elevation': points['rad_elev'], 'camera_errors': points['camera_errors']}
    np.testing.assert_allclose(curve, FluxBatch.smoothActivity(*data, **options), rtol=1e-12)

    # Without any of the three, the error of the curve would be different
    for name in options:
        others = {key: value for key, value in options.items() if key != name}
        assert np.nanmax(np.abs(FluxBatch.smoothActivity(*data, **others)[2] - curve[2])) > 0.01

    # There's no curve without a measured flux
    fbr.comb_flux = np.zeros(4)
    assert FluxBatch.FluxBatchResults.smoothCurve(fbr, flux) is None


def test_error_of_single_high_point():
    """ An outburst which was recorded in a single point is uncertain, but not by its whole height. """

    sol = np.arange(334., 335.4, 0.05)
    rate, meteors = np.full(len(sol), 1.), np.full(len(sol), 20.)
    rate[14], meteors[14] = 28., 130.
    grid, smooth, error, width = FluxBatch.smoothActivity(sol, rate, meteors/rate, meteors)
    peak, covered = FluxBatch.findSmoothPeak(smooth, error)
    assert covered
    assert grid[peak] == pytest.approx(sol[14], abs=0.01) and smooth[peak] > 15

    # The known error of the point is 13% with the error of thin clouds, and three times this value is allowed
    assert 0.1*smooth[peak] < error[peak] < 0.5*smooth[peak]


def test_curve_through_short_outburst(monkeypatch, tmp_path):
    """ An outburst which lasts for an hour is only in one or two of the bins in the graph. The curve follows it. """

    grid = np.radians(np.arange(167., 168., 0.0034))
    sol, values = np.degrees(grid[:-1]) + 0.0017, np.ones(len(grid) - 1)
    truth = 1 + 15*np.exp(-0.5*((sol - 167.5)/0.03)**2)

    # Six cameras which record one meteor in 5 minutes together, but 16 at the maximum
    generator = np.random.default_rng(3)
    rows = [('XX{:04d}'.format(i), (grid, [datetime.datetime(2026, 9, 10)]*len(grid), generator.poisson(truth/6),
        2e9*values, values/12, values, 60*values, 100*values, 20*values, 6e4*values, values)) for i in range(6)]
    monkeypatch.setattr(FluxBatch, 'computeTimeIntervalsParallel', lambda *a, **k: [])
    monkeypatch.setattr(FluxBatch, 'loadShower', lambda *a, **k: SimpleNamespace(name='SPE'))
    monkeypatch.setattr(FluxBatch, 'calculateFixedBins', lambda *a, **k: (grid, []))
    monkeypatch.setattr(FluxBatch, 'computeBatchFluxParallel', lambda *a, **k: ([], rows, [], [2.]*6))
    fbr = FluxBatch.fluxBatch(Config(), 'SPE', Flux.calculateMassIndex(2.), [], block_geometry=True,
        measure_index=False, metadata_dir=str(tmp_path))

    # The bins of the graph hold at least 50 meteors
    assert np.min(fbr.comb_num_meteors) >= 50 and np.sum(fbr.comb_flux > 0.5*np.max(fbr.comb_flux)) < 4
    assert len(fbr.curve_points['sol']) > 2*len(fbr.comb_flux)
    assert np.shape(fbr.curve_points['camera_errors']) == 2*(len(fbr.curve_points['sol']),)

    # The curve has the correct maximum
    curve_sol, smooth, error, _ = fbr.smoothCurve(fbr.comb_flux)
    peak, covered = FluxBatch.findSmoothPeak(smooth, error)
    assert covered
    assert curve_sol[peak] == pytest.approx(167.5, abs=0.02)
    expected = np.sum(truth)/np.sum(fbr.time_area_product)*1e9*16/np.mean(truth)
    assert smooth[peak] == pytest.approx(expected, rel=0.3) and error[peak] < 0.25*smooth[peak]


def test_observed_period():
    """ The graph shows the whole observed period, also if it contains 360 degrees. """

    np.testing.assert_allclose(FluxBatch._observedPeriodLimits(100., 110.), (99.7, 110.3))
    np.testing.assert_allclose(FluxBatch._observedPeriodLimits(370., 380.), (9.7, 20.3))
    assert FluxBatch._observedPeriodLimits(355., 365.) == (None, None)


def test_smooth_peak():
    """ The highest point only counts as the maximum if the curve falls by more than its error on both sides. """

    sol = np.linspace(0, 4, 401)
    curve = np.exp(-0.5*(sol - 2)**2)
    error = np.full(len(sol), 0.1)

    # The whole activity was observed
    assert FluxBatch.findSmoothPeak(curve, error) == (200, True)

    # The observations begin at the maximum, or shortly before it
    assert FluxBatch.findSmoothPeak(curve[200:], error[200:]) == (0, False)
    assert FluxBatch.findSmoothPeak(curve[170:], error[170:]) == (30, False)
    assert FluxBatch.findSmoothPeak(curve[140:], error[140:]) == (60, True)

    # A gap follows right after the highest point. The first point after the gap is lower, but this doesn't tell
    #   what happened in between
    gap = np.where((sol > 2) & (sol < 3), np.nan, curve)
    assert FluxBatch.findSmoothPeak(gap, error) == (200, False)

    # The error is larger than the changes of the activity
    assert FluxBatch.findSmoothPeak(curve, np.full(len(sol), 0.9)) == (200, False)

    # A few points at the end give a higher value, but it's much more uncertain
    higher = curve + 1.5*np.exp(-0.5*((sol - 3.8)/0.1)**2)
    assert FluxBatch.findSmoothPeak(higher, error + 1.2*(sol > 3.4)) == (200, True)
    assert FluxBatch.findSmoothPeak(higher, error)[0] == pytest.approx(380, abs=2)

    # A mean has no maximum, so the middle of the observations is given
    mean = np.where(sol < 1, np.nan, 0.5)
    assert FluxBatch.findSmoothPeak(mean, error) == (250, False)

    # The activity is above 90% of the maximum for 0.46 deg on both sides, or until the curve ends
    assert FluxBatch.findMaximumPeriod(curve, 200) == (155, 245)
    assert FluxBatch.findMaximumPeriod(curve[170:], 30) == (0, 75)
    assert FluxBatch.findMaximumPeriod(np.where(sol > 2.2, np.nan, curve), 200) == (155, 220)


def test_smooth_activity_gaps():
    """ The curve doesn't follow the trends of the last points into a gap without data. """

    # The rates fall during both nights, but they are the same in the following night
    night = np.arange(0, 0.35, 0.02)
    sol = np.r_[205 + night, 206 + night]
    rate = np.r_[1.5 - 2*night, 1.5 - 2*night]
    grid, smooth, _, width = FluxBatch.smoothActivity(sol, rate, np.ones(len(sol)), np.full(len(sol), 1e4),
        max_gap=(1., 1.))

    # The width of the smoothing is so small that the fitted lines go on beyond the ends of the nights
    assert width.max() < 0.3
    beg, end = np.interp([sol[len(night) - 1], sol[len(night)]], grid, smooth)
    gap = (grid > sol[len(night) - 1]) & (grid < sol[len(night)])
    assert end - beg > 0.4
    assert smooth[gap].min() > beg - 0.02 and smooth[gap].max() < end + 0.02


def test_smoothing_weights():
    """ The weights add up to one, and a slope hardly changes the values at the ends of the observations. """

    sol = np.linspace(0, 1, 41)
    weights = FluxBatch._smoothingWeights(sol, sol, np.ones(len(sol)), 0.2)
    np.testing.assert_allclose(weights.sum(axis=1), 1)

    # The mean of the points around the first one is off by the width times 0.8
    assert abs((weights@sol)[0]) < 0.5*0.8*0.2

    # An output without any points within reach gets no weight
    assert not FluxBatch._smoothingWeights([50.], sol, np.ones(len(sol)), 0.2).any()


def test_count_scatter():
    """ Repeated detections of the same meteors are found from the differences between successive intervals. """

    generator = np.random.default_rng(5)
    exposure = generator.uniform(0.5, 1.5, 600)*np.repeat([1., 0., 1.], 200)

    # The activity rises by a factor of ten, but this doesn't matter within a few minutes
    expected = exposure*np.linspace(5, 50, 600)
    for repeated in (1, 4):
        meteors = repeated*generator.poisson(expected/repeated)
        np.testing.assert_allclose(FluxBatch.measureCountScatter(meteors, exposure), repeated, rtol=0.2)

    # Too few meteors for a measurement
    assert FluxBatch.measureCountScatter([1, 0, 5], [1., 1., 1.]) == 1


def test_zhr_visual_offset():
    """ Visual observers see fewer meteors brighter than +6.5 by the population index per magnitude. """

    index = np.array([2., 2.5])
    rates = [Flux.calculateVisualZHR(1., index, offset, curvature=0.) for offset in (0., 1.)]
    np.testing.assert_allclose(rates[1]/rates[0], 1/index, rtol=1e-3)

    # The eye sees meteors which are twice as fast half as bright. The speed is in m/s.
    assert Flux.visualMagOffset(1000*Flux.VISUAL_REFERENCE_SPEED) == pytest.approx(Flux.VISUAL_MAG_OFFSET)
    assert Flux.visualMagOffset(70000.) - Flux.visualMagOffset(35000.) == pytest.approx(2.5*np.log10(2))


def test_magnitude_distribution():
    """ The index is constant for faint meteors and increases toward bright ones. """

    ratio = Flux.cumulativeFluxRatio(np.array([6.5, 4.5, 1.5]), 2., curvature=0.2)
    np.testing.assert_allclose(ratio, [1., 1/4., 1/32.])

    # The local index at magnitude 0 is measured across a small step
    local = np.diff(np.log(Flux.cumulativeFluxRatio(np.array([-0.01, 0.01]), 2., curvature=0.2)))[0]/0.02
    assert local == pytest.approx(np.log(2) + 0.2*1.5)

    # A visual observer mostly sees meteors brighter than the limit of the cameras, so the rate is lower
    power_law, curved = [Flux.calculateVisualZHR(1., 2., 1., curvature=curvature) for curvature in (0., 0.2)]
    assert 0.6 < curved/power_law < 0.85


def test_visual_zhr_agrees_with_fit():
    """ The direct conversion agrees with the published fit in its range and stays finite below it. """

    index = np.array([1.8, 2., 2.5, 3., 3.5])
    direct = Flux.calculateVisualZHR(1., index, 0., curvature=0.)
    np.testing.assert_allclose(direct, Flux.calculateZHR(1., index), rtol=0.06)

    # The fit has a singularity at 1.3, so it overestimates the rate already at 1.5
    ratio = Flux.calculateZHR(1., 1.5)/Flux.calculateVisualZHR(1., 1.5, 0., curvature=0.)
    assert 1.4 < ratio < 1.8
    assert np.isfinite(Flux.calculateVisualZHR(1., 1.3, 0.))
    assert np.isnan(Flux.calculateVisualZHR(1., 1.1, 0.))


def test_zhr_domain():
    """ An undefined conversion should not prevent reporting a valid optical flux. """

    assert np.isnan(Flux.calculateZHR(1., 1.3))
    assert np.isnan(Flux.calculateZHR([1., 0.], 1.25)).all()
    assert Flux.calculateZHR(1., 2.5) == pytest.approx(1.997382, rel=1e-5)


def test_reference_round_trip(tmp_path):
    """ The reference and time-area product must survive both ECSV and SQLite at full precision. """

    import datetime

    start = datetime.datetime(2021, 8, 13)
    table = Flux.FluxMeasurements()
    table.initMetadata('PER', 1.75, 2., 1.5, 60., 102.4, 2., 0.9, 140., 1., 0.95)
    table.table.meta.update(geometry=Flux.BLOCK_GEOMETRY, sol_range=[140., 140.1],
        time_range=[start, start + datetime.timedelta(minutes=5)], fixed_bins=True)
    table.addEntry(140., start, 0, 60., 80., 30., 60., 0.8, 0.12345678, 0.05, 0.08123456789,
        5., 3.12345678, 0., 0., 0., 10., 2.012345678)
    table.saveECSV(str(tmp_path/'test.ecsv'))

    # Compare direct ECSV, first database fill and warm cache reads.
    for path in [None, str(tmp_path/'bins.sqlite'), str(tmp_path/'bins.sqlite')]:
        row = Flux.loadForcedBinFluxData(str(tmp_path), 'test.ecsv', path)
        np.testing.assert_allclose([row[i][0] for i in [3, 4, 5, 10]],
            [123456.78, 0.08123456789, 3.12345678, 2.012345678], rtol=1e-13)


def test_geometry_cache_key():
    """ Nearby indices with identical printed file names must use distinct time-area product tables. """

    grid = ([], np.arange(5)*0.01)
    cfg = Flux.FluxConfig()
    key = Flux._blockDirectory(1.75, 102.4, 5., 2., grid, cfg)
    assert key == Flux._blockDirectory(1.75, 102.4, 5., 2., grid, Flux.FluxConfig())
    assert key != Flux._blockDirectory(1.752, 102.4, 5., 2., grid, cfg)
    assert key != Flux._blockDirectory(1.75, None, 5., 2., grid, cfg)
    assert key != Flux._blockDirectory(1.75, 102.4, 5., 2., ([], np.arange(5)*0.02), cfg)

    # All parts of the same grid have the same name, wherever they begin
    step = 2*np.pi/60/24/365.24219*5
    names = {Flux._blockDirectory(1.75, 102.4, 5., 2., ([], np.arange(first, first + number)*step), cfg)
        for first in range(67000, 68000) for number in (2, 300)}
    assert len(names) == 1

    # Settings of the detector limit from the code and from the configuration of the station
    for name in ('meteor_limit_offset', 'min_patch_intensity_multiplier'):
        other = Flux.FluxConfig()
        setattr(other, name, getattr(other, name) + 0.5)
        assert key != Flux._blockDirectory(1.75, 102.4, 5., 2., grid, other)


@pytest.mark.parametrize("cached, unmasked, expected", [(0., 248, 27.), (16., 248, 27.), (0., 0, 0.), (27., 248, 27.)])
def test_stored_areas(tmp_path, monkeypatch, cached, unmasked, expected):
    """ Stored collecting areas are only used if they agree with the mask. The stored file is never changed. """

    cfg = Flux.FluxConfig()
    config = SimpleNamespace(stationID='XX0001')
    mask = SimpleNamespace(img=np.array([[0, unmasked]], dtype=np.uint8))
    name = Flux.generateColAreaJSONFileName(config.stationID, cfg.side_points, cfg.ht_min, cfg.ht_max,
        cfg.dht, cfg.elev_limit)
    path = tmp_path/name
    path.write_text(json.dumps({'100000': {'0, 0': [cached, 10., 40., 0.8, 150000.]}}))
    archive = path.read_bytes()
    heights = []

    def fakeCollectingArea(platepar, mask=None, ht_min=60, ht_max=130, **kwargs):
        heights.append((ht_min, ht_max))
        return {100000.: {(0, 0): [27.*np.any(mask.img > 0), 10., 40., 0.8, 150000.]}}

    monkeypatch.setattr(Flux, 'collectingArea', fakeCollectingArea)
    areas, total = Flux.getCollectingArea(str(tmp_path), config, cfg, None, mask)
    assert total == expected
    assert areas[100000.][0, 0][0] == expected
    assert path.read_bytes() == archive

    # One height is enough for the comparison. All heights are only computed if the areas don't agree
    assert heights == [(100, 100)] + [(cfg.ht_min, cfg.ht_max)]*(cached != expected)


def test_stored_areas_of_half_the_image(tmp_path):
    """ Before June 2022 only the first 720 columns were counted if there was no mask. """

    cfg = Flux.FluxConfig()
    cfg.ht_min, cfg.ht_max, cfg.dht = 90, 110, 10
    config = SimpleNamespace(stationID='XX0001')
    platepar = Platepar()
    platepar.lat, platepar.lon, platepar.elev = 45., 15., 100.
    platepar.X_res, platepar.Y_res, platepar.F_scale = 1280, 720, 15.
    platepar.RA_d, platepar.dec_d = 100., 60.
    platepar.updateRefAltAz()
    name = Flux.generateColAreaJSONFileName(config.stationID, cfg.side_points, cfg.ht_min, cfg.ht_max,
        cfg.dht, cfg.elev_limit)

    # Store the areas with the old mistake
    mask = Flux.MaskStructure(None)
    mask.resetEmpty(platepar.Y_res, platepar.X_res)
    half = Flux.collectingArea(platepar, mask=mask, side_points=cfg.side_points, ht_min=cfg.ht_min,
        ht_max=cfg.ht_max, dht=cfg.dht, elev_limit=cfg.elev_limit)
    Flux.saveRawCollectionAreas(str(tmp_path), name, half)

    # The areas of the whole image are used instead, and areas which are right are read from the file
    areas, total = Flux.getCollectingArea(str(tmp_path), config, cfg, platepar, None)
    stored = sum(block[0] for block in half[100000.].values())
    assert stored < 0.9*total
    assert set(half[100000.]) < set(areas[100000.])
    Flux.saveRawCollectionAreas(str(tmp_path), name, areas)
    assert Flux.collectingAreasAgree(Flux.loadRawCollectionAreas(str(tmp_path), name)[100000.], areas[100000.])


def test_grey_masks(monkeypatch):
    """ Some masks were painted with a dark grey instead of black, or with a light grey instead of white. """

    platepar = Platepar()
    platepar.lat, platepar.lon, platepar.elev = 45., 15., 100.
    platepar.X_res, platepar.Y_res, platepar.F_scale = 1280, 720, 15.
    platepar.RA_d, platepar.dec_d = 100., 60.
    platepar.updateRefAltAz()

    # Stars all over the sky
    ra, dec = np.meshgrid(np.arange(0, 360, 3.), np.arange(-88, 89, 2.))
    stars = np.array([ra.ravel(), dec.ravel(), np.full(ra.size, 3.)]).T
    monkeypatch.setattr(Flux.StarCatalog, 'readStarCatalog', lambda *args, **kwargs: (stars, None, None))
    config = SimpleNamespace(fps=25., star_catalog_path='', star_catalog_file='', star_catalog_band_ratios=None)
    ff_file = 'FF_XX0001_20211213_010000_000_0000000.fits'

    areas, counts = {}, {}
    for left, right in ((255, 255), (254, 248), (255, 0), (255, 15), (254, 1)):
        img = np.full((720, 1280), left, dtype=np.uint8)
        img[:, 640:] = right
        mask = Flux.MaskStructure(img)
        blocks = Flux.collectingArea(platepar, mask=mask, ht_min=100, ht_max=100, elev_limit=20)[100000.]
        areas[left, right] = sum(block[0] for block in blocks.values())
        counts[left, right] = Flux.predictStarNumberInFOV({ff_file: platepar}, {ff_file: 5.}, config, mask=mask,
            show_plot=False)[ff_file]

    for results in (areas, counts):
        assert results[254, 248] == results[255, 255]
        assert results[255, 15] == results[254, 1] == results[255, 0]
        assert 0.3 < results[255, 0]/results[255, 255] < 0.7


def test_picture_as_mask():
    """ The detector uses the whole image if a picture of the sky was saved as the mask. Only black is masked. """

    # Sky glow which gets brighter towards the horizon, below it there is a black border
    picture = np.repeat(np.linspace(40, 200, 720).astype(np.uint8)[:, None], 1280, axis=1)
    assert Flux.visiblePixels(picture).all()
    picture[700:] = 0
    np.testing.assert_array_equal(Flux.visiblePixels(picture), picture > 0)

    # The soft edges of a painted mask aren't a picture
    mask_img = np.full((720, 1280), 255, dtype=np.uint8)
    mask_img[300:] = 0
    mask_img[280:320] = np.linspace(255, 0, 40).astype(np.uint8)[:, None]
    np.testing.assert_array_equal(Flux.visiblePixels(mask_img), mask_img > 127)

    # Nothing is visible if everything is masked
    assert not Flux.visiblePixels(np.zeros((720, 1280), dtype=np.uint8)).any()


def test_agreement_of_areas():
    """ The sensitivity and the direction of the blocks are compared as well. """

    blocks = {(x, 100.): [50., 90. + x/20, 45., 0.8, 150000.] for x in range(0, 200, 20)}

    def changeColumn(column, change):
        return {key: [value + change*(i == column) for i, value in enumerate(row)] for key, row in blocks.items()}

    assert Flux.collectingAreasAgree(changeColumn(1, 0.1), blocks)
    assert not Flux.collectingAreasAgree(changeColumn(1, 2.), blocks)
    assert not Flux.collectingAreasAgree(changeColumn(2, 2.), blocks)
    assert not Flux.collectingAreasAgree(changeColumn(3, 0.1), blocks)
    assert not Flux.collectingAreasAgree({}, blocks)
    assert not Flux.collectingAreasAgree(blocks, {})

    # An area isn't a number
    assert not Flux.collectingAreasAgree(changeColumn(0, np.nan), blocks)

    # The same total area, but in another part of the image
    moved = {(x + 200, y): row for (x, y), row in blocks.items()}
    assert not Flux.collectingAreasAgree(moved, blocks)
    assert Flux.collectingAreasAgree({}, {})


def test_verbose_masked_bin(monkeypatch):
    """ A fully masked bin still has count limits for logging and no measurable flux. """

    import datetime

    # Keep the radiant well away from the centre so only the mask removes the time-area product.
    monkeypatch.setattr(Flux, 'raDec2AltAz', lambda *args: (0., 45.))
    shower = SimpleNamespace(name='PER', computeApparentRadiant=lambda *args, **kwargs: (0., 0., 59000.))
    platepar = SimpleNamespace(lat=45., lon=15., F_scale=20.)
    layers = {100000: {0: [0., 90., 45., 1., 100000.]}}
    start = datetime.datetime(2021, 8, 13)
    intervals = [(start, start + datetime.timedelta(minutes=5))]
    stars = {'frame': [2.]}
    calibration = {'frame': SimpleNamespace(mag_lev=10.)}

    # Exercise the first bin so stale bounds from a preceding measurement cannot hide the error.
    result = Flux.computeFluxCorrectionsOnBins([([], ['frame'])], intervals, 1.75, 2., shower, 5.,
        Flux.FluxConfig(), SimpleNamespace(fps=25.), layers, 59000., 90., 45., 100000., calibration,
        calibration, platepar, 0., stars, ref_height=100., verbose=True, fixed_bins=True)
    assert result[7] == [0.]
    assert np.isnan(result[2:5]).all()


def test_continued_meteors():
    """ A meteor which was detected in two FF files is one meteor, while other meteors at the same time stay. """

    # A meteor which moves by 10 degrees per second along the horizon, split after 0.4 s with one lost frame
    second = 1/86400.
    jd = 2460000 + second*np.array([0, 0.44, 0.44, 0.44, 3.0])
    beg_azim = np.array([100., 104.4, 104.4, 150., 130.])
    end_azim = np.array([104., 107.4, 101.4, 153., 133.])
    beg_elev = np.zeros(5)

    # The other detections move backwards, are somewhere else, or begin too late
    args = [jd, jd + second*np.array([0.4, 0.3, 0.3, 0.3, 0.3]), beg_azim, beg_elev, end_azim, beg_elev]
    assert Flux.findContinuedMeteors(*args).tolist() == [False, True, False, False, False]

    # The order of the detections doesn't matter, and a parallel meteor three degrees away isn't a second part
    order = np.array([4, 1, 3, 0, 2])
    assert Flux.findContinuedMeteors(*[arg[order] for arg in args]).tolist() == [False, True, False, False, False]
    args[3], args[5] = [np.array([0, 3., 0, 0, 0])]*2
    assert not Flux.findContinuedMeteors(*args).any()

    # Nothing to compare
    assert len(Flux.findContinuedMeteors([], [], [], [], [], [])) == 0
