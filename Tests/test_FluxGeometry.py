""" Checks for optical collecting areas, reference magnitudes and raw batch rates. """

import json
from types import SimpleNamespace

import numpy as np
import pytest

from Utils import Flux, FluxBatch


def test_block_response():
    """ The same camera centre must cancel from the absolute response, even across the trail cap. """

    # Perpendicular trails at 100 and 200 km. Only the first moves more than one PSF per frame.
    blocks = (np.array([100]), np.array([0, 0]), np.array([10., 30.]), np.full(2, np.pi/2),
        np.zeros(2), np.array([1., 0.8]), np.array([1e5, 2e5]))
    cfg = Flux.FluxConfig()
    scale = 1.6/np.degrees(0.4)
    # Vary the index and field centre while holding the two physical blocks fixed.
    for s in (1.5, 1.75, 2.):
        r = Flux.calculatePopulationIndex(s)
        assert r == pytest.approx(10**((s - 1)/2.5))
        # The trailing loss has a reduced share, and the zenith exponent acts on the counts themselves.
        response = np.array([1./1.6**cfg.trail_loss_share, 0.8/4])
        expected = 0.5**cfg.gamma*np.array([10., 30.])*response**(s - 1)
        for distance, speed in [(1e5, 0.4), (3e5, 0.1)]:
            centre = (1e5/distance)**2/max(1., scale*np.degrees(speed))**cfg.trail_loss_share
            result = Flux._effectiveArea(blocks, np.ones(1), 0., 30., 4e4, speed, s, cfg,
                centre_range=distance, trail_scale=scale)
            assert result[0]*centre**(s - 1) == pytest.approx(expected.sum())
            mag = 2.5*np.log10(response)
            assert result[-1] == pytest.approx(np.average(mag, weights=expected))


def test_radiant_elevation():
    """ The per-block rate follows sin(elevation)**gamma for any mass index, unlike the earlier geometry. """

    # A single block at the zenith, far away from the radiant and with a trail shorter than the star width
    blocks = (np.array([100]), np.array([0]), np.ones(1), np.zeros(1), np.full(1, np.pi/2), np.ones(1),
        np.array([1e5]))
    cfg = Flux.FluxConfig()
    for s in (1.5, 2.):
        block = [Flux._effectiveArea(blocks, np.ones(1), 0., elev, 6e4, 0.3, s, cfg, centre_range=1e5,
            trail_scale=1e-3)[0] for elev in (30., 60.)]
        assert block[0]/block[1] == pytest.approx((0.5/np.sin(np.pi/3))**cfg.gamma)

        # The published convention raises the same factor to the power of s - 1, and divides by the speed ratio
        legacy = [Flux._effectiveArea(blocks, np.ones(1), 0., elev, 6e4, 0.3, s, cfg)[0] for elev in (30., 60.)]
        speed = np.cos(np.radians(30))/np.cos(np.radians(60))
        assert legacy[0]/legacy[1] == pytest.approx(((0.5/np.sin(np.pi/3))**cfg.gamma*speed)**(s - 1))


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


def test_no_block_area():
    """ All angular cuts failing gives no exposure and an undefined reference magnitude. """

    blocks = (np.array([100]), np.array([0]), np.ones(1), np.zeros(1), np.radians([30.]),
        np.ones(1), np.array([1e5]))
    result = Flux._effectiveArea(blocks, np.ones(1), 0., 30., 4e4, 0.4, 1.75, Flux.FluxConfig(),
        centre_range=1e5, trail_scale=1.)
    assert result[0] == 0
    assert np.isnan(result[-1])


def test_diurnal_preserves_input_longitudes():
    """ Wrapping at the equinox for a plot must leave the observations unchanged. """

    sol = np.linspace(355, 365, 100)%360
    original = sol.copy()
    FluxBatch.stftNotchFilter(sol, np.ones(len(sol)))
    np.testing.assert_array_equal(sol, original)


def test_compact_batch():
    """ Compact station slices must give the same diagnostics as padded arrays, including missing data. """

    grid = np.arange(7)*0.1
    rows = [(grid[i:i + 3], [], [2, 3], [0, 2], [1., 1.], [1., 2.], [4., np.nan],
             [10., 12.], [3., 9.], [40000., 40000.]) for i in [0, 1, 1, 4]]
    padded = [FluxBatch.addFixedBins(grid, *row) for row in rows]
    actual = FluxBatch._aggregateFixedBins(rows, 6, grid=grid)
    for got, expected in zip(actual, FluxBatch._aggregateFixedBins(padded, 6)):
        np.testing.assert_allclose(got, expected)


def test_batch_reference_and_filter(monkeypatch, tmp_path):
    """ Pool reference magnitudes by exposure and keep all measured quantities when filtering. """

    grid = np.arange(5)*0.01
    rows = []
    for weight, mag in [(1., 1.), (3., 3.)]:
        values = np.ones(4)
        rows.append(('XX0001', (grid, [], np.arange(4), weight*1e9*values, values,
            4*values, 45*values, 90*values, 20*values, 6e4*values, mag*values)))

    # Isolate the combination step with two cameras of unequal exposure.
    monkeypatch.setattr(FluxBatch, 'computeTimeIntervalsParallel', lambda *a, **k: [])
    monkeypatch.setattr(FluxBatch, 'loadShower', lambda *a, **k: SimpleNamespace(name='PER'))
    monkeypatch.setattr(FluxBatch, 'calculateFixedBins', lambda *a, **k: (grid, []))
    monkeypatch.setattr(FluxBatch, 'computeBatchFluxParallel', lambda *a, **k: ([], rows, [], [2., 2.]))
    monkeypatch.setattr(FluxBatch, 'stftNotchFilter', lambda x, y, **k: y + 42)
    outputs = [FluxBatch.fluxBatch(None, 'PER', Flux.calculateMassIndex(2.), [], min_meteors=0,
        min_tap=1, min_bin_duration=0., diurnal_correction=enabled, block_geometry=True,
        metadata_dir=str(tmp_path)) for enabled in (False, True)]
    # The plot option must leave rates and confidence intervals unchanged.
    raw, filtered = outputs
    for key in ('comb_flux', 'comb_ta_prod', 'comb_flux_lower', 'comb_flux_upper', 'comb_zhr'):
        np.testing.assert_array_equal(getattr(filtered, key), getattr(raw, key))
    np.testing.assert_allclose(filtered.comb_flux, np.arange(4)/2.)
    np.testing.assert_allclose(filtered.comb_ta_prod, 4e9)
    np.testing.assert_allclose(filtered.comb_reference_mag, 2.5)
    np.testing.assert_allclose(filtered.comb_reference_flux, raw.comb_flux/16.)
    assert filtered.comb_flux_upper[0] > 0

    # Check the extra file produced by the per-block model.
    FluxBatch.saveBatchFluxCSV(filtered, str(tmp_path), 'test')
    table = np.loadtxt(str(tmp_path/'test_reference.csv'), delimiter=',', comments='#')
    np.testing.assert_allclose(table[:, 1], 2.5)
    np.testing.assert_allclose(table[:, 2], raw.comb_flux/16.)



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


def test_zhr_domain():
    """ An undefined conversion should not prevent reporting a valid optical flux. """

    assert np.isnan(Flux.calculateZHR(1., 1.3))
    assert np.isnan(Flux.calculateZHR([1., 0.], 1.25)).all()
    assert Flux.calculateZHR(1., 2.5) == pytest.approx(1.997382, rel=1e-5)


def test_reference_round_trip(tmp_path):
    """ The reference and exposure must survive both ECSV and SQLite at full precision. """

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
    """ Nearby indices with identical printed file names must use distinct exposure tables. """

    grid = ([], np.arange(5)*0.01)
    key = Flux._blockDirectory(1.75, 102.4, 5., 2., grid)
    assert key != Flux._blockDirectory(1.752, 102.4, 5., 2., grid)
    assert key != Flux._blockDirectory(1.75, None, 5., 2., grid)
    assert key != Flux._blockDirectory(1.75, 102.4, 5., 2., ([], np.arange(5)*0.02))


@pytest.mark.parametrize("cached, unmasked, expected", [(0., 248, 27.), (0., 0, 0.), (8., 248, 8.)])
def test_zero_area_archive(tmp_path, monkeypatch, cached, unmasked, expected):
    """ Older mask handling sometimes left every block at zero despite non-black pixels. """

    cfg = Flux.FluxConfig()
    config = SimpleNamespace(stationID='XX0001')
    mask = SimpleNamespace(img=np.array([[0, unmasked]], dtype=np.uint8))
    name = Flux.generateColAreaJSONFileName(config.stationID, cfg.side_points, cfg.ht_min, cfg.ht_max,
        cfg.dht, cfg.elev_limit)
    path = tmp_path/name
    path.write_text(json.dumps({'100000': {'0, 0': [cached, 10., 40., 0.8, 150000.]}}))
    archive = path.read_bytes()
    monkeypatch.setattr(Flux, 'collectingArea',
        lambda *args, **kwargs: {100000.: {(0, 0): [27., 10., 40., 0.8, 150000.]}})
    areas, total = Flux.getCollectingArea(str(tmp_path), config, cfg, None, mask)
    assert total == expected
    assert areas[100000.][0, 0][0] == expected
    assert path.read_bytes() == archive


def test_verbose_masked_bin(monkeypatch):
    """ A fully masked bin still has count limits for logging and no measurable flux. """

    import datetime

    # Keep the radiant well away from the centre so only the mask removes the exposure.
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
