

def test_fit_moon_gain_recovers_truth():
    # Synthetic night: detections generated at a known gain must be recovered
    import numpy as np
    from Utils.Flux import fitMoonGain, MOON_GAIN_MIN_FRAMES

    rng = np.random.RandomState(3)
    dome_s = 0.4
    g_true = 0.6

    samples = []
    for _ in range(MOON_GAIN_MIN_FRAMES + 30):
        n = 120
        logit = rng.uniform(-2.0, 3.0, n).astype(np.float32)
        q = rng.uniform(0.5, 6.0, n).astype(np.float32)
        pen = 1.25*np.log10(1.0 + g_true*q.astype(np.float64))
        p_true = 1.0/(1.0 + np.exp(-(logit.astype(np.float64) - pen/dome_s)))
        det = int(round(p_true.sum()))     # expectation, noise-free
        samples.append((logit, q, det))

    g_fit = fitMoonGain(samples, 1.0, dome_s)
    assert g_fit is not None
    assert abs(g_fit - g_true) < 0.1

    # A night whose moonlit envelope already matches dark fits gain 0
    samples0 = []
    for logit, q, _ in samples:
        p0 = 1.0/(1.0 + np.exp(-logit.astype(np.float64)))
        samples0.append((logit, q, int(round(p0.sum()))))
    assert fitMoonGain(samples0, 1.0, dome_s) == 0.0

    # Too few frames: no fit
    assert fitMoonGain(samples[:10], 1.0, dome_s) is None


def test_moon_gain_applied_warmup(tmp_path):
    # No history -> gain 0; enough fitted nights -> bounded median
    import json, os
    import numpy as np
    from Utils.Flux import moonGainApplied, recordMoonGain, MOON_GAIN_MAX

    class Cfg(object):
        data_dir = str(tmp_path)
        stationID = "US005X"

    assert moonGainApplied(Cfg()) == 0.0

    for i, gv in enumerate((0.5, 0.7, 5.0)):
        recordMoonGain(Cfg(), "US005X_2026080{:d}_010203_000000".format(i + 1),
            gv, "night")
    applied = moonGainApplied(Cfg())
    assert 0.0 < applied <= MOON_GAIN_MAX
    assert applied == 0.7    # median, and the 5.0 outlier neither wins nor breaks the bound


def _lm_offset_platepars(n_frames, mag_lev, depth, n_stars=41, auto_recalibrated=True):
    # Recalibrated platepar stand-ins whose matched stars reach `depth` at the 90th percentile
    import types
    import numpy as np

    mags = np.linspace(depth - 3.6, depth + 0.4, n_stars)
    assert abs(np.percentile(mags, 90) - depth) < 1e-9
    star_list = [[0, 0, 0, 100.0, 0, 0, float(m)] for m in mags]

    return {"FF_{:03d}".format(i): types.SimpleNamespace(star_list=star_list, mag_lev=mag_lev,
        auto_recalibrated=auto_recalibrated) for i in range(n_frames)}


def test_zero_point_lm_offset_linear_camera_unchanged():
    # A gamma 1.0 camera without a response table: the model is left exactly as it is
    import types
    from Utils.Flux import zeroPointLMOffset, zeroPointInModelUnits

    config = types.SimpleNamespace(gamma=1.0, response=None)
    assert zeroPointInModelUnits(config)
    assert zeroPointLMOffset(config, _lm_offset_platepars(30, 6.6, 5.0)) == 0.0


def test_zero_point_lm_offset_anchors_to_measured_depth():
    # A gamma 0.5 camera: zero point 6.6, detector depth +5.0 -> the model, which alone gives
    # +2.9, must read the stellar LM that goes with the measured depth (+6.2)
    import types
    import pytest
    from Utils.Flux import (zeroPointLMOffset, zeroPointInModelUnits, stellarLMModel,
        STAR_DET_MAG_CORR, LM_DEPTH_MIN_FRAMES)

    config = types.SimpleNamespace(gamma=0.5, response=None)
    assert not zeroPointInModelUnits(config)

    pps = _lm_offset_platepars(30, 6.6, 5.0)
    offset = zeroPointLMOffset(config, pps)
    assert stellarLMModel(6.6) + offset == pytest.approx(5.0 - STAR_DET_MAG_CORR)

    # A camera table is not the model's units either, whatever the nominal gamma
    assert not zeroPointInModelUnits(types.SimpleNamespace(gamma=1.0, response=object()))

    # Frames that did not recalibrate measure nothing; too few frames leave the model alone,
    # and the next dictionary is used when the first cannot measure
    assert zeroPointLMOffset(config, _lm_offset_platepars(30, 6.6, 5.0, auto_recalibrated=False)) == 0.0
    assert zeroPointLMOffset(config, _lm_offset_platepars(LM_DEPTH_MIN_FRAMES - 1, 6.6, 5.0)) == 0.0
    assert zeroPointLMOffset(config, {}, pps) == pytest.approx(offset)
    assert zeroPointLMOffset(config, None, pps) == pytest.approx(offset)
