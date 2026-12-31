""" Tests for the sensitivity map's self-maintenance (Utils.FitCameraSensitivityMap): selecting
training nights from the camera's current intensity epoch, and the nightly ensure step that refits
a missing or stale map, rate-limits attempts, and never installs a fit that does not describe the
camera as it is now.
"""

from __future__ import absolute_import, division, print_function

import json
import os
import time

import numpy as np
import pytest

import Utils.FitCameraSensitivityMap as fcs
from RMS.SensitivityMap import SensitivityMap, MIN_TRIALS_PER_BLOCK

X_RES, Y_RES = 1920, 1080


class Cfg(object):
    def __init__(self, data_dir, station="US005X"):
        self.data_dir = data_dir
        self.stationID = station
        self.gamma = 0.5
        self.bit_depth = 8
        self.fps = 25.0
        self.star_gate_factor = 3.5
        self.segment_radius = 6
        self.max_feature_ratio = 0.8
        self.roundness_threshold = 0.5
        self.camera_settings_path = os.path.join(data_dir, "camera_settings.json")
        self.config_file_path = data_dir
        self.captured_dir = "CapturedFiles"


class FakePlatepar(object):
    def __init__(self, k=0.00059, az=90.0, alt=30.0):
        self.X_res, self.Y_res = X_RES, Y_RES
        self.vignetting_coeff = k
        self.az_centre, self.alt_centre = az, alt


def _writeNight(archive, name, zp, depth, matched, k=0.00059, n_frames=12):
    """ A night directory with flux-recalibrated platepars of the given photometry. """

    d = os.path.join(archive, name)
    os.makedirs(d)
    rng = np.random.RandomState(abs(hash(name)) % 1000)
    ppr = {}
    for i in range(n_frames):
        mags = rng.uniform(depth - 3.0, depth, matched)
        # Pin the 90th percentile at the requested depth so the statistic is exact
        mags[-1] = depth
        star_list = [[2461000.5, 100.0, 100.0, 50.0, 10.0, 20.0, float(m)] for m in sorted(mags)]
        ppr["FF_US005X_2026100{:d}_01{:04d}_000_0000000.fits".format(1, i)] = dict(
            mag_lev=zp, vignetting_coeff=k, auto_recalibrated=True, star_list=star_list)
    with open(os.path.join(d, "platepars_flux_recalibrated.json"), "w") as f:
        json.dump(ppr, f)
    return d


def _mapDict(best=4.5, zp=6.5, depth=4.9, fingerprint=None, fit_date="2026-10-04", k=0.00059):
    lm = [best - 0.3, best, best - 0.2, best - 0.5, best - 0.8, best - 0.4, best - 0.3, best - 0.9,
          best - 1.2, best - 1.0, best - 1.1, best - 1.4]
    return dict(stationID="US005X", nbx=4, nby=3, X_res=X_RES, Y_res=Y_RES, LM=lm, s=0.42,
                n_trials=MIN_TRIALS_PER_BLOCK*12 + 1, fit_date=fit_date, nights=["n1"],
                mag_lev_ref=zp, vignetting_coeff_ref=k, depth_ref=depth, fingerprint=fingerprint,
                pointing=[90.0, 30.0])


def testSelectMapNightsKeepsCurrentEpochAndClearest(tmp_path):

    cfg = Cfg(str(tmp_path))
    archive = os.path.join(str(tmp_path), "ArchivedFiles")
    os.makedirs(archive)

    # Old firmware epoch: zero point 3 mag higher, clear nights
    _writeNight(archive, "US005X_20260919_010000_000000", zp=9.8, depth=4.8, matched=120)
    _writeNight(archive, "US005X_20260920_010000_000000", zp=9.8, depth=4.8, matched=130)
    # New epoch: one hazy night, one shallow (pre gate fix) night, two clear nights
    _writeNight(archive, "US005X_20260926_010000_000000", zp=6.5, depth=3.9, matched=30)
    _writeNight(archive, "US005X_20260930_010000_000000", zp=6.5, depth=4.1, matched=60)
    _writeNight(archive, "US005X_20261002_010000_000000", zp=6.6, depth=4.9, matched=90)
    _writeNight(archive, "US005X_20261003_010000_000000", zp=6.5, depth=4.95, matched=85)
    # Too few frames to be a candidate
    _writeNight(archive, "US005X_20261004_010000_000000", zp=6.5, depth=4.9, matched=100, n_frames=3)

    nights = fcs.selectMapNights(cfg)
    names = [os.path.basename(n)[7:15] for n in nights]

    # Only the new epoch, only nights within the depth tolerance of the deepest, clearest first
    assert names == ["20261002", "20261003"]

    # An explicit reference night selects the old epoch instead
    old = fcs.nightPhotometry(os.path.join(archive, "US005X_20260919_010000_000000"))
    nights_old = fcs.selectMapNights(cfg, reference=old)
    assert sorted(os.path.basename(n)[7:15] for n in nights_old) == ["20260919", "20260920"]

    # No archive: nothing
    assert fcs.selectMapNights(Cfg(os.path.join(str(tmp_path), "nowhere"))) == []


def testCloudyNightNeitherRetiresTheMapNorPicksCloudyNights(tmp_path, monkeypatch):
    """ CAWEC1, December 2026: a cloudy night 1.4 mag dimmer retired a good map as "units changed",
        and the refit took the nights with a similar zero point, which were cloudy too. """

    cfg, archive, pp = _setup(tmp_path)
    monkeypatch.setattr(fcs, "fitSensitivityMap", lambda *a, **k: pytest.fail("refitted"))
    _writeNight(archive, "US005X_20261202_010000_000000", zp=10.1, depth=4.7, matched=54)
    _writeNight(archive, "US005X_20261207_010000_000000", zp=11.0, depth=5.6, matched=179)
    _writeNight(archive, "US005X_20261211_010000_000000", zp=11.1, depth=5.7, matched=195)
    cloudy = _writeNight(archive, "US005X_20261221_010000_000000", zp=9.4, depth=4.1, matched=28)

    from RMS.SensitivityMap import configFingerprint
    good = dict(_mapDict(zp=11.0, depth=5.65, fingerprint=configFingerprint(cfg, pp),
                         fit_date=time.strftime("%Y-%m-%d", time.gmtime())),
                star_gate_ref_factor=3.0, star_gate_lin_ref=GATE)
    with open(SensitivityMap.stationMapPath(cfg), "w") as f:
        json.dump(good, f)
    assert fcs.ensureSensitivityMap(cfg, platepar=pp, night_dir=cloudy) is True
    assert _installed(cfg) == good
    assert SensitivityMap.load(cfg, platepar=pp, night_dir=cloudy) is not None

    # A fit made on that night takes the clear ones, even if a false match makes the cloudy one deepest
    ref = fcs.nightPhotometry(cloudy)
    assert [os.path.basename(n)[7:15] for n in fcs.selectMapNights(cfg, reference=ref)] == ["20261211", "20261207"]
    _writeNight(archive, "US005X_20261222_010000_000000", zp=10.5, depth=6.3, matched=39)
    assert [os.path.basename(n)[7:15] for n in fcs.selectMapNights(cfg)] == ["20261211", "20261207"]

    # A due refit from hazier nights does not replace the map
    with open(SensitivityMap.stationMapPath(cfg), "w") as f:
        json.dump(dict(good, fit_date="2026-01-01"), f)
    hazy = dict(good, mag_lev_ref=10.2, depth_ref=5.0)
    monkeypatch.setattr(fcs, "fitSensitivityMap", lambda *a, **k: hazy)
    _resetMarker(tmp_path)
    assert fcs.ensureSensitivityMap(cfg, platepar=pp) is True
    assert _installed(cfg)["mag_lev_ref"] == 11.0


def testEnsureFitsMissingMapAndRateLimits(tmp_path, monkeypatch):

    cfg = Cfg(str(tmp_path))
    archive = os.path.join(str(tmp_path), "ArchivedFiles")
    os.makedirs(archive)
    _writeNight(archive, "US005X_20261002_010000_000000", zp=6.6, depth=4.9, matched=90)
    pp = FakePlatepar()

    calls = []

    def fakeFit(config, night_dirs, nbx=4, nby=3, lim_mag=8.0):
        calls.append(list(night_dirs))
        from RMS.SensitivityMap import configFingerprint
        return _mapDict(fingerprint=configFingerprint(config, pp))

    monkeypatch.setattr(fcs, "fitSensitivityMap", fakeFit)

    # No map: fitted and installed
    assert fcs.ensureSensitivityMap(cfg, platepar=pp) is True
    assert len(calls) == 1
    assert os.path.isfile(SensitivityMap.stationMapPath(cfg))
    assert SensitivityMap.load(cfg, platepar=pp) is not None

    # Fresh map: nothing to do, no second fit
    assert fcs.ensureSensitivityMap(cfg, platepar=pp) is True
    assert len(calls) == 1

    # A hard change (gamma) retires the map; the daily marker blocks a second attempt today
    cfg.gamma = 1.0
    assert SensitivityMap.load(cfg, platepar=pp) is None
    assert fcs.ensureSensitivityMap(cfg, platepar=pp) is False
    assert len(calls) == 1

    # Next day: the refit runs and the map is usable again
    marker = os.path.join(str(tmp_path), "US005X_" + fcs.AUTO_ATTEMPT_MARKER)
    with open(marker, "w") as f:
        json.dump(dict(date="2000-01-01"), f)
    assert fcs.ensureSensitivityMap(cfg, platepar=pp) is True
    assert len(calls) == 2
    assert SensitivityMap.load(cfg, platepar=pp) is not None


def testEnsureKeepsUsableMapWhenRefitFails(tmp_path, monkeypatch):

    cfg = Cfg(str(tmp_path))
    archive = os.path.join(str(tmp_path), "ArchivedFiles")
    os.makedirs(archive)
    _writeNight(archive, "US005X_20261002_010000_000000", zp=6.6, depth=4.9, matched=90)
    pp = FakePlatepar()

    from RMS.SensitivityMap import configFingerprint
    installed = _mapDict(fingerprint=configFingerprint(cfg, pp), fit_date="2026-01-01")   # old: soft-stale
    with open(SensitivityMap.stationMapPath(cfg), "w") as f:
        json.dump(installed, f)

    # A failed fit leaves the (soft-stale but usable) map in place
    monkeypatch.setattr(fcs, "fitSensitivityMap", lambda *a, **k: None)
    assert fcs.ensureSensitivityMap(cfg, platepar=pp) is True
    with open(SensitivityMap.stationMapPath(cfg)) as f:
        assert json.load(f)["fit_date"] == "2026-01-01"

    # A fit that does not describe the current camera (pointing moved since the archive) is not
    # installed either
    with open(os.path.join(str(tmp_path), "US005X_" + fcs.AUTO_ATTEMPT_MARKER), "w") as f:
        json.dump(dict(date="2000-01-01"), f)
    moved = _mapDict(fingerprint=configFingerprint(cfg, FakePlatepar(az=120.0)))
    monkeypatch.setattr(fcs, "fitSensitivityMap", lambda *a, **k: moved)
    assert fcs.ensureSensitivityMap(cfg, platepar=pp) is True
    with open(SensitivityMap.stationMapPath(cfg)) as f:
        assert json.load(f)["fit_date"] == "2026-01-01"

    # Without any usable map and a failing fit, the answer is honest
    os.remove(SensitivityMap.stationMapPath(cfg))
    with open(os.path.join(str(tmp_path), "US005X_" + fcs.AUTO_ATTEMPT_MARKER), "w") as f:
        json.dump(dict(date="2000-01-01"), f)
    monkeypatch.setattr(fcs, "fitSensitivityMap", lambda *a, **k: None)
    assert fcs.ensureSensitivityMap(cfg, platepar=pp) is False


# --- Star gate of the flux noise term: survives the deletion of the FFs ---

GATE = [1.0]*12


def _resetMarker(tmp_path):
    with open(os.path.join(str(tmp_path), "US005X_" + fcs.AUTO_ATTEMPT_MARKER), "w") as f:
        json.dump(dict(date="2000-01-01"), f)


def _installed(cfg):
    with open(SensitivityMap.stationMapPath(cfg)) as f:
        return json.load(f)


def _install(cfg, pp, **extra):
    from RMS.SensitivityMap import configFingerprint
    fit_date = extra.pop("fit_date", time.strftime("%Y-%m-%d", time.gmtime()))
    m = dict(_mapDict(fingerprint=configFingerprint(cfg, pp), fit_date=fit_date), star_gate_ref_factor=3.0, **extra)
    with open(SensitivityMap.stationMapPath(cfg), "w") as f:
        json.dump(m, f)
    return m


def _saveGate(night_dir, value, n=12, gamma=0.5):
    gates = {"FF_US005X_20261001_01{:04d}_000_0000000.fits".format(i): [value]*12 for i in range(n)}
    with open(os.path.join(night_dir, fcs.NIGHT_GATE_FILE), "w") as f:
        json.dump(dict(nbx=4, nby=3, gamma=gamma, bit_depth=8, gate_factor=fcs.NOMINAL_GATE_FACTOR, gates=gates), f)


def _setup(tmp_path):
    archive = os.path.join(str(tmp_path), "ArchivedFiles")
    os.makedirs(archive)
    return Cfg(str(tmp_path)), archive, FakePlatepar()


def _fitFromSavedGates(cfg, pp, calls):
    """ Stands in for the fit: a gate only if the selected nights have saved ones. """
    from RMS.SensitivityMap import configFingerprint

    def fit(config, night_dirs, **k):
        calls.append([os.path.basename(n)[7:15] for n in night_dirs])
        g = [v for n in night_dirs for v in (fcs.loadNightGate(n, config) or {}).values()]
        return dict(_mapDict(fingerprint=configFingerprint(cfg, pp), best=4.6, fit_date=time.strftime("%Y-%m-%d", time.gmtime())),
                    star_gate_ref_factor=3.0,
                    star_gate_lin_ref=list(np.median(g, axis=0)) if len(g) >= fcs.MIN_GATE_FRAMES else None)
    return fit


def testMapWithoutGateIsRefittedOnceNightsHaveOne(tmp_path, monkeypatch):

    cfg, archive, pp = _setup(tmp_path)
    calls = []
    monkeypatch.setattr(fcs, "fitSensitivityMap", _fitFromSavedGates(cfg, pp, calls))
    _install(cfg, pp, star_gate_lin_ref=None)

    # The clear nights have neither a saved gate nor FFs: no pointless refit, map still usable
    _writeNight(archive, "US005X_20261002_010000_000000", zp=6.5, depth=4.9, matched=120)
    assert fcs.ensureSensitivityMap(cfg, platepar=pp) is True
    assert calls == [] and _installed(cfg)["star_gate_lin_ref"] is None

    # A night with a gate arrives: fitted on that night alone although the other one is clearer
    night = _writeNight(archive, "US005X_20261003_010000_000000", zp=6.5, depth=4.8, matched=110)
    _saveGate(night, 2.5)
    assert fcs.ensureSensitivityMap(cfg, platepar=pp) is True
    assert calls == [["20261003"]] and _installed(cfg)["star_gate_lin_ref"] == [2.5]*12

    # Settled
    _resetMarker(tmp_path)
    assert fcs.ensureSensitivityMap(cfg, platepar=pp) is True
    assert len(calls) == 1


@pytest.mark.parametrize("kwargs, zp, depth, matched", [
    (dict(n=9), 6.5, 4.9, 90),          # too few frames
    (dict(gamma=1.0), 6.5, 4.9, 90),    # another camera response
    (dict(), 6.5, 4.9, 10),             # hazy
    (dict(), 6.5, 4.0, 90),             # shallow
    (dict(), 9.8, 4.9, 90),             # another intensity epoch
])
def testUnsuitableNightsGiveNoGate(tmp_path, monkeypatch, kwargs, zp, depth, matched):

    cfg, archive, pp = _setup(tmp_path)
    monkeypatch.setattr(fcs, "fitSensitivityMap", lambda *a, **k: pytest.fail("refitted"))
    _install(cfg, pp, star_gate_lin_ref=None)
    tonight = _writeNight(archive, "US005X_20261004_010000_000000", zp=6.5, depth=4.9, matched=100)
    night = _writeNight(archive, "US005X_20261003_010000_000000", zp=zp, depth=depth, matched=matched)
    _saveGate(night, 2.5, **kwargs)
    assert fcs.ensureSensitivityMap(cfg, platepar=pp, night_dir=tonight) is True


def testRefitDoesNotLoseTheGate(tmp_path, monkeypatch):

    cfg, archive, pp = _setup(tmp_path)
    calls = []
    monkeypatch.setattr(fcs, "fitSensitivityMap", _fitFromSavedGates(cfg, pp, calls))
    night = _writeNight(archive, "US005X_20261002_010000_000000", zp=6.5, depth=4.9, matched=90)
    _install(cfg, pp, star_gate_lin_ref=GATE, fit_date="2026-01-01")

    # Old map with a gate, fresh fit without: the old one stays
    assert fcs.ensureSensitivityMap(cfg, platepar=pp) is True
    assert len(calls) == 1 and _installed(cfg)["fit_date"] == "2026-01-01"

    # The night has a gate: the fresh fit is installed with it
    _saveGate(night, 2.5)
    _resetMarker(tmp_path)
    assert fcs.ensureSensitivityMap(cfg, platepar=pp) is True
    assert _installed(cfg)["fit_date"] != "2026-01-01" and _installed(cfg)["star_gate_lin_ref"] == [2.5]*12

    # A map that no longer describes the camera is replaced even without a gate
    os.remove(os.path.join(night, fcs.NIGHT_GATE_FILE))
    cfg.gamma = 1.0
    _resetMarker(tmp_path)
    assert fcs.ensureSensitivityMap(cfg, platepar=pp) is True
    assert _installed(cfg)["star_gate_lin_ref"] is None


def testNoiseTermOffNeedsNoGate(tmp_path, monkeypatch):

    cfg, archive, pp = _setup(tmp_path)
    cfg.flux_noise_term = False
    _install(cfg, pp, star_gate_lin_ref=None)
    monkeypatch.setattr(fcs, "selectMapNights", lambda *a, **k: pytest.fail("looked for nights"))
    assert fcs.ensureSensitivityMap(cfg, platepar=pp) is True
