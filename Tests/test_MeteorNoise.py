""" Flux noise term (RMS.MeteorNoise): the meteor threshold and the star gate in linear light, the
term, the per-bin sampler, and the sensitivity map's star gate reference. """

from __future__ import absolute_import, division, print_function

import copy
import json
import os

import numpy as np
import pytest

import RMS.ConfigReader as cr
from RMS.ExtractStars import starGate
from RMS.Formats import FFfits, FFStruct
from RMS.MeteorNoise import BinNoiseTerm, ffThresholds, gateReference, termMag, MAX_TERM, NOMINAL_GATE_FACTOR
from RMS.SensitivityMap import SensitivityMap


H, W = 240, 320


def _config(gamma=1.0, k1=1.5, j1=9.0):
    config = cr.Config()
    config.gamma = gamma
    config.k1_det = k1
    config.j1_det = j1
    config.bit_depth = 8
    config.stationID = "TEST01"
    return config


def _ff(sky=20.0, sigma=2.0, fpn=0.5, seed=1):
    rng = np.random.default_rng(seed)
    ave = sky + rng.normal(0, fpn, (H, W))
    ff = FFStruct.FFStruct()
    ff.nrows, ff.ncols = H, W
    ff.nbits = 8
    ff.nframes = 256
    ff.first = 0
    ff.camno = "TEST01"
    ff.fps = 25.0
    ff.starttime = "2026-01-01T00:00:00"
    ff.avepixel = np.clip(np.round(ave), 0, 255).astype(np.uint8)
    ff.avepixel16 = np.clip(np.round(ave*256), 0, 65535).astype(np.uint16)
    ff.maxpixel = np.clip(ave + 4*sigma, 0, 255).astype(np.uint8)
    ff.stdpixel = np.full((H, W), int(round(sigma)), dtype=np.uint8)
    ff.stdpixel16 = np.full((H, W), int(round(sigma*256)), dtype=np.uint16)
    ff.maxframe = np.zeros((H, W), dtype=np.uint8)
    return ff


def _map(g_ref=None, ref_factor=NOMINAL_GATE_FACTOR):
    d = dict(nbx=4, nby=3, LM=[5.0]*12, X_res=W, Y_res=H, stationID="TEST01")
    if g_ref is not None:
        d["star_gate_lin_ref"] = list(np.ravel(g_ref))
        if ref_factor is not None:
            d["star_gate_ref_factor"] = ref_factor
    return SensitivityMap(d)


def test_term_zero_at_c0_and_signs():
    g = 0.5
    assert termMag(g*10**(2.5/2.5), g, c0=2.5) == pytest.approx(0.0)
    # A higher meteor threshold than c0 implies: shallower meteors, negative correction
    assert termMag(g*10**(3.0/2.5), g, c0=2.5) == pytest.approx(-0.5)
    assert termMag(g*10**(2.0/2.5), g, c0=2.5) == pytest.approx(0.5)


def test_term_clipped_and_invalid():
    assert termMag(1e6, 1e-6, c0=2.5) == pytest.approx(-MAX_TERM)
    assert np.isnan(termMag(0.0, 1.0))
    assert np.isnan(termMag(1.0, -1.0))
    dm = termMag(np.array([1.0, 0.0]), np.array([0.1, 0.1]))
    assert np.isfinite(dm[0]) and np.isnan(dm[1])


def test_linear_camera_thresholds_are_the_code_values():
    """ With a linear response, the meteor threshold is k1*sigma + j1 and the star gate is the gate
        star extraction applies, both in codes. """

    config = _config(gamma=1.0)
    ff = _ff(sky=20.0, sigma=2.0)
    x, y = np.array([100.0, 200.0]), np.array([100.0, 150.0])
    thr = ffThresholds(ff, config, x, y)

    assert thr["t_lin"] == pytest.approx([1.5*2.0 + 9.0]*2, rel=1e-3)

    img = ff.avepixel16.astype(np.float32)/256
    gate = starGate(img, border=config.border, neighborhood_size=config.neighborhood_size,
                    bit_depth=8, factor=config.star_gate_factor, quant_step=1/256)[0]
    assert thr["gate_adu"] == pytest.approx(gate)
    assert thr["g_lin"] == pytest.approx([gate]*2, rel=1e-3)


def test_dark_sky_gamma_camera_loses_meteor_depth():
    """ On a gamma 0.5 camera the same code thresholds are a smaller linear signal on a darker sky,
        but the meteor threshold (a large signal) shrinks less than the star gate (a small one). """

    config = _config(gamma=0.5, k1=3.5, j1=12)
    x, y = np.array([160.0]), np.array([120.0])
    bright = ffThresholds(_ff(sky=26.0, sigma=1.8, fpn=0.25), config, x, y)
    dark = ffThresholds(_ff(sky=18.0, sigma=1.8, fpn=0.25), config, x, y)

    ratio_bright = bright["t_lin"][0]/bright["g_lin"][0]
    ratio_dark = dark["t_lin"][0]/dark["g_lin"][0]
    assert ratio_dark > ratio_bright


def test_lowered_meteor_threshold_deepens_meteors():
    """ k1_det/j1_det enter the term: lowering them makes the meteor LM deeper. """

    ff = _ff()
    x, y = np.array([160.0]), np.array([120.0])
    hi = ffThresholds(ff, _config(k1=3.5, j1=12), x, y)
    lo = ffThresholds(ff, _config(k1=1.5, j1=9), x, y)
    g = hi["g_lin"][0]
    assert termMag(lo["t_lin"][0], g) > termMag(hi["t_lin"][0], g)


def test_gate_taken_at_the_nominal_factor():
    """ The station's star_gate_factor changes the gate star extraction applies, not the term's
        gate: stellar depth hardly follows the factor, so neither may the term. """

    ff = _ff()
    x, y = np.array([160.0]), np.array([120.0])
    lo, hi = _config(), _config()
    lo.star_gate_factor, hi.star_gate_factor = 2.0, 2.5
    a, b = ffThresholds(ff, lo, x, y), ffThresholds(ff, hi, x, y)
    assert b["gate_adu"] == pytest.approx(a["gate_adu"]*2.5/2.0)
    assert b["g_lin"] == pytest.approx(a["g_lin"])
    assert b["t_lin"] == pytest.approx(a["t_lin"])


def test_gate_reference_of_legacy_maps_rescaled():
    """ Maps without star_gate_ref_factor stored the gate at the station's factor. """

    g = np.full(12, 2.0)
    config = _config()
    config.star_gate_factor = 2.0
    assert gateReference(_map(g), config) == pytest.approx(g)
    assert gateReference(_map(g, ref_factor=None), config) == pytest.approx(g*NOMINAL_GATE_FACTOR/2.0)
    assert gateReference(_map(), config) is None


def test_map_reference_round_trip_and_block_centres():
    g = np.arange(12, dtype=float).reshape(3, 4) + 1
    m = _map(g)
    assert m.star_gate_lin_ref.shape == (3, 4)
    assert np.allclose(m.star_gate_lin_ref, g)
    x, y = m.blockCentres()
    assert len(x) == 12
    assert x[0] == pytest.approx(W/8) and y[0] == pytest.approx(H/6)
    assert x[3] == pytest.approx(7*W/8) and y[11] == pytest.approx(5*H/6)
    assert _map().star_gate_lin_ref is None


def test_bin_term_single_camera(tmp_path):
    """ The term comes from the camera's own FFs and map: no other camera is needed. """

    config = _config(gamma=1.0)
    names = []
    for i in range(3):
        name = "FF_TEST01_20260101_0{:d}0000_000_0000000.fits".format(i)
        FFfits.write(_ff(seed=i), str(tmp_path), name)
        names.append(name)

    # Reference gate chosen so this camera sits exactly at c0
    x, y = _map().blockCentres()
    thr = ffThresholds(_ff(seed=0), config, x, y)
    g_ref = thr["t_lin"]/10**(2.5/2.5)

    nt = BinNoiseTerm.forNight(config, str(tmp_path), _map(g_ref))
    assert nt is not None
    assert nt.binTerm(names) == pytest.approx(0.0, abs=0.02)
    assert nt.binTerm([]) == 0.0

    # Disabled, or no reference in the map: no term
    off = copy.copy(config)
    off.flux_noise_term = False
    assert BinNoiseTerm.forNight(off, str(tmp_path), _map(g_ref)) is None
    assert BinNoiseTerm.forNight(config, str(tmp_path), _map()) is None
    assert BinNoiseTerm.forNight(config, str(tmp_path), None) is None


def test_config_options_parse(tmp_path):
    p = tmp_path / ".config"
    p.write_text("[System]\nstationID: TEST01\n\n[Calibration]\nflux_noise_term: false\nflux_noise_c0: 2.8\n")
    config = cr.parse(str(p))
    assert config.flux_noise_term is False
    assert config.flux_noise_c0 == pytest.approx(2.8)
    assert cr.Config().flux_noise_term is True


def test_8bit_stdpixel_not_snapped_to_whole_codes():
    """ Without stdpixel16, a noise of 1.5 is a mix of 1s and 2s; the threshold follows the mean. """

    ff = _ff(sigma=2.0)
    ff.stdpixel16 = None
    rng = np.random.default_rng(3)
    ff.stdpixel = rng.choice(np.array([1, 2], dtype=np.uint8), size=(H, W))
    thr = ffThresholds(ff, _config(gamma=1.0, k1=2.0, j1=0.0), np.array([160.0]), np.array([120.0]))

    # Mean of the lowest 95% of a 50/50 mix of 1 and 2: (0.5*1 + 0.45*2)/0.95
    assert thr["t_lin"][0] == pytest.approx(2.0*(0.5 + 0.9)/0.95, rel=0.03)


def test_ff_dirs_fall_back_to_captured_files(tmp_path):
    """ ArchivedFiles keeps only the FFs with detections: FFs are also looked up in CapturedFiles. """

    from RMS.MeteorNoise import ffDirs

    config = _config()
    config.data_dir = str(tmp_path)
    night = "TEST01_20260101_000000_000000"
    arch = tmp_path / "ArchivedFiles" / night
    capt = tmp_path / config.captured_dir / night
    arch.mkdir(parents=True)
    assert ffDirs(str(arch), config) == [str(arch)]

    capt.mkdir(parents=True)
    assert ffDirs(str(arch), config) == [str(arch), str(capt)]
    assert ffDirs(str(capt), config) == [str(capt)]

    # The bin term reads an FF that only CapturedFiles has
    name = "FF_TEST01_20260101_000000_000_0000000.fits"
    FFfits.write(_ff(), str(capt), name)
    x, y = _map().blockCentres()
    g_ref = ffThresholds(_ff(), config, x, y)["t_lin"]/10
    nt = BinNoiseTerm.forNight(config, str(arch), _map(g_ref))
    assert nt.binTerm([name]) == pytest.approx(0.0, abs=0.02)
