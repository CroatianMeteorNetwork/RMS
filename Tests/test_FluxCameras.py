""" Tests of the factors which compare the numbers of meteors recorded by the cameras. """

import ast
import datetime
import multiprocessing
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from RMS.Astrometry.Conversions import datetime2JD
from RMS.ConfigReader import Config
from RMS.Routines.SolarLongitude import jd2SolLonSteyaert
from Utils import Flux, FluxBatch, FluxCameras
from Utils.FluxCameras import CAMERA_MEMORY, CAMERA_SPREAD, CameraTable, calculateSeason


@pytest.mark.parametrize("date, season", [((2025, 12, 14), 2025), ((2025, 12, 31), 2025), ((2026, 1, 4), 2025),
    ((2026, 3, 18), 2025), ((2026, 3, 23), 2026), ((2026, 8, 12), 2026), ((2026, 12, 22), 2026)])
def test_season(date, season):
    """ A shower which is active around New Year belongs to a single season. """

    jd = datetime2JD(datetime.datetime(*date))
    calculated, time = calculateSeason(jd, np.degrees(jd2SolLonSteyaert(jd)))
    assert calculated == season
    assert time == pytest.approx(date[0] + (date[1] - 1)/12 + date[2]/365, abs=0.02)


def test_factor():
    """ The factor follows from the other seasons, and seasons far away in time count less. """

    table = CameraTable()
    prior = 1/CAMERA_SPREAD**2
    assert table.evaluate('XX0001', 'GEM', 2025, 2025.95) == (1, 1)

    # The second camera records as many meteors more as the first one records too few
    table.update('PER', 2025, dict(XX0001=(2025.95, 50, 100), XX0002=(2025.95, 150, 100)))
    factor, uncertainty = table.evaluate('XX0001', 'GEM', 2025, 2025.95)
    assert factor == pytest.approx((prior + 50)/(prior + 100))
    assert uncertainty == pytest.approx(prior/(prior + 100))
    assert table.evaluate('XX0002', 'GEM', 2025, 2025.95)[0] == pytest.approx((prior + 150)/(prior + 100))

    # The numbers of a season aren't used for the season itself
    assert table.evaluate('XX0001', 'PER', 2025, 2025.95) == (1, 1)

    # The further away in time, the less is known
    weight = np.exp(-2/CAMERA_MEMORY)
    assert table.evaluate('XX0001', 'PER', 2027, 2027.95)[0] == pytest.approx(
        (prior + 50*weight)/(prior + 100*weight))

    # A new result replaces the old one
    table.update('PER', 2025, dict(XX0002=(2025.95, 100, 100)))
    assert table.evaluate('XX0001', 'GEM', 2025, 2025.95) == (1, 1)


def test_mean_factor():
    """ The factors only say how the cameras compare with each other. """

    table = CameraTable()
    table.update('PER', 2025, dict(XX0001=(2025.6, 5e6, 1e7), XX0002=(2025.6, 15e6, 1e7)))
    expected = [table.evaluate(station, 'GEM', 2025, 2025.95)[0] for station in ('XX0001', 'XX0002')]
    np.testing.assert_allclose(expected, [0.5, 1.5], rtol=1e-3)

    # All cameras recorded twice as many meteors
    table.update('PER', 2025, dict(XX0001=(2025.6, 1e7, 1e7), XX0002=(2025.6, 3e7, 1e7)))
    factors = [table.evaluate(station, 'GEM', 2025, 2025.95)[0] for station in ('XX0001', 'XX0002')]
    np.testing.assert_allclose(factors, expected, rtol=1e-3)


def test_table_file(tmp_path):
    """ The table is the same after writing and reading it, and an existing file is replaced. """

    path = str(tmp_path/'flux_cameras.csv')
    table = CameraTable(path)
    assert not table.counts
    table.update('PER', 2025, dict(XX0001=(2025.612, 50, 100.5), XX0002=(2025.612, 0, 3.5)))
    table.save()
    table.update('QUA', 2025, dict(XX0001=(2026.009, 7, 6.5)))
    table.save()

    loaded = CameraTable(path)
    assert loaded.counts == table.counts
    assert loaded.mean_factor == table.mean_factor
    assert [file.name for file in tmp_path.iterdir()] == ['flux_cameras.csv']


def addSeasons(path, shower_code):
    """ Add ten seasons of a shower to the file, one after the other. """

    table = CameraTable(path)
    for season in range(2016, 2026):
        table.updateFile(shower_code, season, dict(XX0001=(season + 0.5, 10, 12.5)))


def test_simultaneous_runs(tmp_path):
    """ Several runs can use the same file. None of them removes the seasons which another one has added. """

    path = str(tmp_path/'flux_cameras.csv')
    first, second = CameraTable(path), CameraTable(path)
    first.updateFile('PER', 2025, dict(XX0001=(2025.6, 50, 60.)))
    second.updateFile('GEM', 2025, dict(XX0001=(2025.95, 70, 80.)))
    assert set(CameraTable(path).counts['XX0001']) == {('PER', 2025), ('GEM', 2025)}

    # Write from four processes at the same time
    codes = ['QUA', 'LYR', 'ETA', 'SDA']
    processes = [multiprocessing.Process(target=addSeasons, args=(path, code)) for code in codes]
    for process in processes:
        process.start()
    for process in processes:
        process.join()
    assert [process.exitcode for process in processes] == [0]*4
    assert len(CameraTable(path).counts['XX0001']) == 42


def test_run_which_hangs_with_the_lock(tmp_path, monkeypatch, capsys):
    """ A run which hangs while it holds the lock doesn't block the other ones forever. """

    fcntl = pytest.importorskip('fcntl')
    monkeypatch.setattr(FluxCameras, 'LOCK_TIMEOUT', 0.3, raising=False)
    path = str(tmp_path/'flux_cameras.csv')
    table = CameraTable(path)
    table.updateFile('PER', 2025, dict(XX0001=(2025.6, 50, 60.)))

    # The update is given up, and the table stays as it was
    with open(path + '.lock', 'w') as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        update = threading.Thread(target=table.updateFile, args=('GEM', 2025, dict(XX0001=(2025.95, 70, 80.))),
            daemon=True)
        update.start()
        update.join(10)
        assert not update.is_alive()
    assert "GEM 2025 aren't added" in capsys.readouterr().out
    assert set(CameraTable(path).counts['XX0001']) == {('PER', 2025)}

    # It works again when the lock is free
    table.updateFile('GEM', 2025, dict(XX0001=(2025.95, 70, 80.)))
    assert set(CameraTable(path).counts['XX0001']) == {('PER', 2025), ('GEM', 2025)}


def simulateSeason(year, seed, alone=False):
    """ Simulate a day with a constant flux of 20 meteors per 1000 km^2 and hour. The last of the 12 cameras records
        only 40% of the meteors, and in some hours it's the only one with a clear sky.
    """

    rng = np.random.default_rng(seed)
    grid = np.radians(np.arange(140., 141.001, 0.0035))
    n_bins = len(grid) - 1
    times = [datetime.datetime(year, 8, 12) + datetime.timedelta(minutes=5.1*i) for i in range(n_bins + 1)]
    rows = []
    for i in range(12):
        clear = np.ones(n_bins) if (i == 11) or not alone else np.abs(np.arange(n_bins)/n_bins - 0.5) > 0.1
        area, hours = 2e9*clear, np.full(n_bins, 0.0856)
        expected = 20*(0.4 if i == 11 else 1.0)*area*hours/1e9
        diagnostics = [np.full(n_bins, value) for value in (4., 60., 60., 20., 6e4, 6.5)]
        rows.append(('XX{:04d}'.format(i), (grid, times, rng.poisson(expected), area, hours, *diagnostics)))

    return grid, rows


def test_batch(monkeypatch, tmp_path):
    """ A camera which always records too few meteors makes a false minimum in the hours when it observes alone, unless
        its factor is known from another season.
    """

    def run(year, seed, camera_table, alone=False):
        """ Compute the flux of a simulated season. """

        grid, rows = simulateSeason(year, seed, alone)
        monkeypatch.setattr(FluxBatch, 'calculateFixedBins', lambda *a, **k: (grid, []))
        monkeypatch.setattr(FluxBatch, 'computeBatchFluxParallel', lambda *a, **k: ([], rows, [], [2.]*len(rows)))

        return FluxBatch.fluxBatch(Config(), 'PER', Flux.calculateMassIndex(2.), [], block_geometry=True,
            measure_index=False, metadata_dir=str(tmp_path), camera_table=camera_table)

    monkeypatch.setattr(FluxBatch, 'computeTimeIntervalsParallel', lambda *a, **k: [])
    monkeypatch.setattr(FluxBatch, 'loadShower', lambda *a, **k: SimpleNamespace(name='PER'))

    # Without a table there are no factors and no numbers for other seasons
    fbr = run(2025, 1, None, alone=True)
    middle = np.abs(fbr.comb_sol - 140.5) < 0.08
    assert fbr.comb_flux[middle].mean() == pytest.approx(0.4*20, rel=0.15)
    assert fbr.camera_counts is None

    # The first season gives the factors. The expected numbers follow from the mean of all cameras.
    table = CameraTable()
    season, counts = run(2024, 2, table).camera_counts
    assert season == 2024 and len(counts) == 12
    time, recorded, expected = counts['XX0011']
    assert time == pytest.approx(2024.61, abs=0.01)
    assert recorded/expected == pytest.approx(0.4*12/11.4, rel=0.1)
    table.update('PER', season, counts)

    # The minimum disappears in the next season
    corrected = run(2025, 1, table, alone=True)
    others = np.abs(corrected.comb_sol - 140.5) > 0.12
    assert corrected.comb_flux[middle].mean() == pytest.approx(corrected.comb_flux[others].mean(), rel=0.15)

    # The mean flux of the other hours hardly changes, and the errors get smaller
    assert corrected.comb_flux[others].mean() == pytest.approx(fbr.comb_flux[others].mean(), rel=0.03)
    assert np.diag(corrected.camera_errors)[middle].max() < 0.5*np.diag(fbr.camera_errors)[middle].max()

    # The numbers of the season itself have no influence
    table.update('PER', *corrected.camera_counts)
    np.testing.assert_allclose(run(2025, 1, table, alone=True).comb_flux, corrected.comb_flux, rtol=0.02)


@pytest.mark.parametrize('mass_index', [None, 1.7])
def test_batch_program(monkeypatch, tmp_path, mass_index):
    """ The program adds a season to the table of the cameras, but not if the mass index is given in the batch file. """

    class Finished(Exception):
        pass

    def stop(*args, **kwargs):
        raise Finished

    def fluxBatch(*args, **kwargs):
        """ Return the numbers of one camera instead of computing the flux. """

        assert kwargs['measure_index'] == (mass_index is None)

        return SimpleNamespace(comb_flux=[1.], camera_counts=(2025, dict(XX0001=(2025.6, 50, 60.))))

    # Write a batch file with one night
    batch_path, table_path = tmp_path/'batch.sh', tmp_path/'flux_cameras.csv'
    option = '' if mass_index is None else ' -s {:.2f}'.format(mass_index)
    batch_path.write_text('FTPdetectinfo_XX0001.txt PER{:s}\n'.format(option))
    monkeypatch.setattr(sys, 'argv', ['FluxBatch', str(batch_path), '--block-geometry', '--camera-table',
        str(table_path)])

    # Run the main part of the program until the results are written
    with open(FluxBatch.__file__) as f:
        tree = ast.parse(f.read())
    program = [node for node in tree.body if isinstance(node, ast.If) and ('__main__' in ast.dump(node.test))][0]
    names = dict(vars(FluxBatch), fluxBatch=fluxBatch, reportCameraTally=stop)
    tree.body = program.body
    with pytest.raises(Finished):
        exec(compile(tree, FluxBatch.__file__, 'exec'), names)

    assert table_path.exists() == (mass_index is None)
    if mass_index is None:
        assert set(CameraTable(str(table_path)).counts['XX0001']) == {('PER', 2025)}


def test_several_years(monkeypatch, tmp_path):
    """ The activity is different every year, so a batch of several years can't be used to compare the cameras. """

    (grid, first), (_, second) = simulateSeason(2024, 1), simulateSeason(2025, 2)
    curve = np.degrees(grid), np.full(len(grid), 20.)
    factors = np.ones(len(first))
    assert FluxBatch.countExpectedMeteors(first, factors, grid, curve)[0] == 2024
    assert FluxBatch.countExpectedMeteors(first + second, np.ones(24), grid, curve) is None
    assert FluxBatch.countExpectedMeteors(first, factors, grid, None) is None
    assert FluxBatch.countExpectedMeteors([], [], grid, curve) is None

    # Times without a curve are left out, and cameras without a clear sky as well
    curve[1][len(grid)//2:] = np.nan
    first[0][1][3][:] = 0
    counts = FluxBatch.countExpectedMeteors(first, factors, grid, curve)[1]
    assert len(counts) == 11 and 'XX0000' not in counts
    assert counts['XX0001'][2] == pytest.approx(20*2*0.0856*(len(grid)//2 - 1), rel=0.01)
