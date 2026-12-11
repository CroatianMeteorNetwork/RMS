"""
Tests of ECSV flux-floor magnitude errors and matched-filter stadium-aperture background noise.

ECSV magnitude errors now derive from S/N_tot (sky noise, per-frame relative flux floor FLUX_FLOOR_FRAME,
optional source shot noise, and zero-point scatter in quadrature) with snr_definition='background_limited'
in ECSV metadata, and matched-filter per-frame photometry noise uses the actual stadium-aperture area
(pi*r^2 + 2*r*L, with SPILL_RADIUS on charge-spill frames).
"""

import datetime
import math

import numpy as np
import pytest
from astropy.table import Table

from RMS.Formats.ECSV import writeECSV, snrMagnitudeError, FLUX_FLOOR_FRAME
from RMS.Formats.Platepar import Platepar
from RMS.MatchedFilterDetection import framePhotometry, SPILL_RADIUS
from RMS.Routines.MatchedFilterKernels import streakAperture


def _makePlatepar(mag_lev_stddev=0.08):
    """ Minimal valid Platepar for ECSV tests. """

    pp = Platepar()
    pp.lat = 43.19
    pp.lon = -81.32
    pp.elev = 329.0
    pp.X_res = 512
    pp.Y_res = 512
    pp.RA_d = 120.0
    pp.dec_d = 45.0
    pp.JD = 2461000.5
    pp.pos_angle_ref = 0.0
    pp.F_scale = 56.0
    pp.mag_lev_stddev = mag_lev_stddev
    pp.aberration = True
    return pp


def _makePick(snr, intensity=10000.0, n_frames=1, dt_offset=0):
    """ Calibrated meteor pick dict for writeECSV. """

    return {
        'datetime': datetime.datetime(2026, 12, 10, 4, 0, dt_offset, 123456),
        'ra': 120.1,
        'dec': 45.2,
        'azim': 180.0,
        'alt': 60.0,
        'x': 256.0,
        'y': 256.0,
        'intensity': intensity,
        'background': 50,
        'saturated': False,
        'mag': 3.5,
        'snr': snr,
        'n_frames': n_frames,
    }


def test_write_ecsv_uses_flux_floor_and_records_snr_definition(tmp_path):
    """ writeECSV writes snr_definition='background_limited' and magnitude errors from S/N_tot with
        FLUX_FLOOR_FRAME rather than collapsing to zero at high S/N. """

    pp = _makePlatepar(mag_lev_stddev=0.08)
    picks = [
        _makePick(snr=5.0, intensity=1000.0, dt_offset=0),
        _makePick(snr=100.0, intensity=50000.0, dt_offset=1),
        _makePick(snr=0.0, intensity=50.0, dt_offset=2),
    ]
    path = writeECSV(str(tmp_path), "snr_floor.ecsv", "TEST01", pp, picks, n_stars=40,
                     snr_definition='background_limited')

    table = Table.read(path, delimiter=',', format='ascii.ecsv', guess=False)
    assert table.meta['snr_definition'] == 'background_limited'
    assert len(table) == 3

    # Omitting snr_definition leaves it out of metadata (does not mislabel legacy detector exports)
    path_default = writeECSV(str(tmp_path), "snr_default.ecsv", "TEST01", pp, picks[:1], n_stars=40)
    table_default = Table.read(path_default, delimiter=',', format='ascii.ecsv', guess=False)
    assert 'snr_definition' not in table_default.meta

    # Explicit legacy label is preserved verbatim
    path_legacy = writeECSV(str(tmp_path), "snr_legacy.ecsv", "TEST01", pp, picks[:1], n_stars=40,
                            snr_definition='ccd_equation')
    table_legacy = Table.read(path_legacy, delimiter=',', format='ascii.ecsv', guess=False)
    assert table_legacy.meta['snr_definition'] == 'ccd_equation'

    for idx, snr_val in ((0, 5.0), (1, 100.0)):
        expected = snrMagnitudeError(snr_val, flux_floor=FLUX_FLOOR_FRAME, systematic=pp.mag_lev_stddev)
        assert float(table['err_plus_mag'][idx]) == pytest.approx(expected, abs=0.015)
        assert float(table['err_minus_mag'][idx]) == pytest.approx(-expected, abs=0.015)

    # At S/N = 100, the 0.11 per-frame flux floor dominates (old 2.5*log10(1+1/100) gave ~0.08 mag total)
    assert float(table['err_plus_mag'][1]) > 0.13

    # Unusable S/N falls back cleanly to systematic zero-point scatter only
    assert float(table['err_plus_mag'][2]) == pytest.approx(pp.mag_lev_stddev, abs=0.01)


def test_write_ecsv_multi_frame_and_shot_gain(tmp_path):
    """ Multi-frame picks average down the per-frame flux floor as 1/sqrt(n_frames), and optional shot_gain
        increases the random magnitude error at moderate S/N. """

    pp = _makePlatepar(mag_lev_stddev=0.05)

    # Single frame vs 16-frame average at high S/N
    picks = [
        _makePick(snr=80.0, intensity=40000.0, n_frames=1, dt_offset=0),
        _makePick(snr=80.0, intensity=40000.0, n_frames=16, dt_offset=1),
    ]
    path = writeECSV(str(tmp_path), "multiframe.ecsv", "TEST01", pp, picks)
    table = Table.read(path, delimiter=',', format='ascii.ecsv', guess=False)
    assert float(table['err_plus_mag'][1]) < float(table['err_plus_mag'][0])

    # Source shot noise raises error when shot_gain > 0
    pick_mod = [_makePick(snr=10.0, intensity=5000.0, n_frames=1)]
    p_no_shot = writeECSV(str(tmp_path), "no_shot.ecsv", "TEST01", pp, pick_mod, shot_gain=0.0)
    p_shot = writeECSV(str(tmp_path), "with_shot.ecsv", "TEST01", pp, pick_mod, shot_gain=30.0)
    t_no_shot = Table.read(p_no_shot, delimiter=',', format='ascii.ecsv', guess=False)
    t_shot = Table.read(p_shot, delimiter=',', format='ascii.ecsv', guess=False)
    assert float(t_shot['err_plus_mag'][0]) > float(t_no_shot['err_plus_mag'][0])


def test_matched_filter_stadium_aperture_noise_and_spill_radius():
    """ Stadium-aperture background noise matches the empirical scatter of streakAperture for fast streaks,
        and framePhotometry(..., return_radius=True) reports SPILL_RADIUS on charge-spill frames. """

    rng = np.random.RandomState(7)
    n_frames, H, W = 400, 96, 96
    sigma = 10.0
    frames = rng.normal(0.0, 1.0, size=(n_frames, H, W)).astype(np.float32)
    sat = np.zeros((n_frames, H, W), dtype=np.uint8)
    noise = np.full((H, W), sigma, dtype=np.float32)

    radius = 4.5
    vx, vy = 12.0, 5.0  # speed = 13 px/frame -> stadium area ~ 2.8x larger than pi*r^2
    xs = np.full(n_frames, 48.0, dtype=np.float64)
    ys = np.full(n_frames, 48.0, dtype=np.float64)
    fidx = np.arange(n_frames, dtype=np.int64)

    sums, _ = streakAperture(frames, sat, fidx, noise, xs, ys, vx, vy, radius)
    empirical_noise = float(np.std(sums))
    stadium_noise = sigma*math.sqrt(math.pi*radius**2 + 2.0*radius*math.hypot(vx, vy))
    circle_noise = sigma*math.sqrt(math.pi)*radius

    # Stadium formula agrees with empirical scatter; circle formula underestimates significantly
    assert abs(empirical_noise/stadium_noise - 1.0) < 0.12
    assert stadium_noise > 1.5*circle_noise

    # Charge-spill frame returns eff_radius == SPILL_RADIUS; normal frame returns radius
    z_spill = np.zeros((2, H, W), dtype=np.float32)
    sat_spill = np.zeros((2, H, W), dtype=np.uint8)
    yy, xx = np.mgrid[0:H, 0:W]
    d = np.hypot(xx - 48.0, yy - 48.0)
    # Frame 0: compact normal source (no spill)
    z_spill[0, d <= 3.0] = 20.0
    # Frame 1: very bright source with broad spilled charge outside core radius
    z_spill[1, d <= 3.0] = 2000.0
    z_spill[1, (d > radius) & (d <= SPILL_RADIUS - 1.0)] = 400.0

    _, n_sat, eff_r = framePhotometry(z_spill, sat_spill, np.array([0, 1], dtype=np.int64),
        noise, np.array([48.0, 48.0]), np.array([48.0, 48.0]), 0.0, 0.0, radius, return_radius=True)
    assert eff_r[0] == pytest.approx(radius)
    assert eff_r[1] == pytest.approx(SPILL_RADIUS)
    assert n_sat[1] >= 1


def test_recalibrate_results_selects_snr_definition(tmp_path, monkeypatch):
    """ recalibrateResults tags top-level matched-filter results (live pieces and mf_replace_detection,
        marked by matched_filter_done.json) as 'background_limited' and legacy detector results as
        'ccd_equation'. """

    from types import SimpleNamespace
    import RMS.MonitorProcessFrameInterface as mpfi

    calls = []
    monkeypatch.setattr(mpfi, "recalibrateAtomic", lambda ftp_path, config, **kw: calls.append(kw))
    config = SimpleNamespace(platepar_name="platepar_cmn2010.cal", monitor_save_ecsv=True)

    # Legacy detector results directory (no matched_filter_done.json)
    legacy_dir = tmp_path/"legacy"
    legacy_dir.mkdir()
    (legacy_dir/"FTPdetectinfo_TEST01_20261210_010000_000000.txt").write_text("")
    mpfi.recalibrateResults(str(legacy_dir), config)
    assert calls[-1]['snr_definition'] == 'ccd_equation'

    # Matched-filter top-level results directory (live piece or mf_replace_detection)
    mf_dir = tmp_path/"live_piece"
    mf_dir.mkdir()
    (mf_dir/"FTPdetectinfo_TEST01_20261210_010000_000000.txt").write_text("")
    (mf_dir/mpfi.MF_DONE_NAME).write_text("{}")
    mpfi.recalibrateResults(str(mf_dir), config)
    assert calls[-1]['snr_definition'] == 'background_limited'
