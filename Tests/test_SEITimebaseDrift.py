""" Camera clock alert: SEITimebase flags a camera clock that runs away from the host (sustained
SEI-minus-legacy offset of tenths of a second) without changing the timing source, and clears the
alert only after the offset has held small. cameraClockSummary reads the same from FF headers. """

from astropy.io import fits
import numpy as np

import RMS.SEITimebase as stb
from RMS.SEITimebase import SEITimebase, cameraClockSummary


class _Clock(object):
    def __init__(self):
        self.t = 1000.0

    def time(self):
        return self.t


def _make(monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(stb.time, "time", clock.time)
    tb = SEITimebase(25)
    pts = [0]

    def run(seconds, offset_s):
        """ Feed `seconds` of 25 fps frames whose SEI-minus-legacy offset is offset_s, then do the
            once-per-block (256 frames) checks, and one at the end. Returns (ready, alert). """
        for i in range(1, int(seconds*25) + 1):
            pts[0] += 40000000
            clock.t += 0.04
            tb.feed(pts[0], clock.t, 0.01)
            tb.note_offset(offset_s)
            if i % 256 == 0:
                tb.clockDrift()
        return tb.ready(), tb.clockDrift()[0]

    return tb, run


def _settled(monkeypatch):
    """ A timebase whose legacy reference has converged (past the settle window), healthy. """
    tb, run = _make(monkeypatch)
    run(stb._DRIFT_LEGACY_SETTLE_S + 10, 0.005)
    return tb, run


def test_healthy_offsets_raise_no_alert(monkeypatch):
    tb, run = _settled(monkeypatch)
    assert run(10, 0.025) == (True, False)
    assert run(10, -0.030) == (True, False)


def test_runaway_alerts_but_keeps_sei(monkeypatch):
    tb, run = _settled(monkeypatch)
    # Not on the first bad block: it must persist
    assert run(10, 0.400) == (True, False)
    # Alert raised once it held, timing source untouched
    assert run(stb._DRIFT_RAISE_HOLD_S + 10, 0.400) == (True, True)
    assert tb.health()["clock_alert"]


def test_short_excursion_does_not_alert(monkeypatch):
    tb, run = _settled(monkeypatch)
    for _ in range(5):
        assert not run(stb._DRIFT_RAISE_HOLD_S - 20, 0.500)[1]
        assert not run(10, 0.005)[1]


def test_no_alert_while_legacy_settles_after_a_reset(monkeypatch):
    tb, run = _settled(monkeypatch)
    # Stream stall / reconnect: legacy re-converges and is off by tenths of a second for minutes
    tb.legacyReset()
    assert tb.health()["n_off"] == 0
    assert run(stb._DRIFT_LEGACY_SETTLE_S - 20, 0.600) == (True, False)
    # Converged: back to normal, nothing raised
    assert not run(120, 0.005)[1]


def test_no_alert_at_startup_while_legacy_settles(monkeypatch):
    tb, run = _make(monkeypatch)
    assert run(stb._DRIFT_LEGACY_SETTLE_S - 20, 0.300) == (True, False)


def test_reset_does_not_clear_a_raised_alert(monkeypatch):
    tb, run = _settled(monkeypatch)
    assert run(stb._DRIFT_RAISE_HOLD_S + 20, 0.500)[1]
    tb.legacyReset()
    assert run(stb._DRIFT_LEGACY_SETTLE_S - 20, 0.005)[1]


def test_alert_clears_only_after_a_sustained_hold(monkeypatch):
    tb, run = _settled(monkeypatch)
    assert run(stb._DRIFT_RAISE_HOLD_S + 20, -0.500)[1]

    # Crossing zero briefly, as an oscillating clock does, does not clear it
    assert run(60, 0.010)[1]
    assert run(10, 0.300)[1]
    assert run(200, 0.010)[1]

    # Held within the clear bound for the full hold time
    assert not run(stb._DRIFT_CLEAR_HOLD_S + 20, 0.010)[1]


def test_between_bounds_does_not_clear(monkeypatch):
    tb, run = _settled(monkeypatch)
    assert run(stb._DRIFT_RAISE_HOLD_S + 20, 0.200)[1]
    # 60 ms: would not raise the alert, but is not clean enough to clear it either
    assert run(stb._DRIFT_CLEAR_HOLD_S + 30, 0.060)[1]


def test_gross_offset_still_stands_down(monkeypatch):
    tb, run = _make(monkeypatch)
    assert run(10, 3600.0)[0] is False


def _writeFF(path, timeoffs):
    hdu = fits.PrimaryHDU()
    if timeoffs is not None:
        hdu.header["TIMEOFFS"] = (timeoffs, "SEI minus legacy time, block median [ms]")
    fits.HDUList([hdu, fits.ImageHDU(np.zeros((4, 4), dtype=np.uint8), name="MAXPIXEL")]).writeto(path)


def test_camera_clock_summary(tmp_path):
    offs = [5.0, -12.0, 250.0, -800.0, 20.0, None]
    for i, o in enumerate(offs):
        _writeFF(str(tmp_path/"FF_XX0001_20261215_0300{:02d}_000_{:07d}.fits".format(i, 256*i)), o)

    max_ms, bad_pct = cameraClockSummary(str(tmp_path), step=1)
    assert max_ms == 800.0
    assert abs(bad_pct - 40.0) < 1e-9

    assert cameraClockSummary(str(tmp_path/"missing"), step=1) == (None, None)
