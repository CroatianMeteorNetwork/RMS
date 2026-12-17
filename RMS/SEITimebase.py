""" SEI-derived integration-start timebase: the primary frame-time source when the camera
emits a valid RMSP provenance SEI.

Each frame's timestamp is used RAW -- capture_utc - exp - k -- which is the camera's own
ground-truth start of integration for row 0. Nothing is fitted into the returned value, so
real per-frame structure is preserved: an exposure step moves exactly the frame it applies to,
a dropped frame leaves a real gap, and a VMAX/reinit step is followed instantly.

A short sliding linear fit of capture_utc against PTS is kept for two side jobs only:
  (a) fill a frame whose SEI record is missing or corrupt (flagged as interpolated), and
  (b) monitor the residual of each raw stamp, so a step, a clock slew or a bad parse is
      detected and counted.
The fit never rewrites a good stamp. See [[reference_rmsp_provenance]] and
[[project_rms_timestamp_discipline]].
"""

from __future__ import print_function, division, absolute_import

import time
import threading
from collections import deque

# integration start = capture_utc - K_READOUT - exp (row-0 readout offset k, measured once by
# PPS-LED calibration)
from RMS.RMSPSei import K_READOUT_S


_RESID_ANOMALY_S = 300e-6     # a raw stamp this far off the local trend = step / slew / bad parse.
                             # HEALTH METRIC ONLY -- counted in health(), never forces a stand-down
                             # (a few hundred us of jitter on a 40 ms frame is not a reason to fall
                             # back to a worse clock; see ready()).
_STALE_S = 2.0                # no fresh SEI for this long -> timebase not usable
_MIN_SPAN_S = 1.0             # need at least this much time base before the fit is trusted
_DISCONT_GAP_S = 2.0          # PTS gap larger than this -> reset the fit (reconnect / sensor reinit)
_MAX_OFFSET_S = 10.0         # |median(SEI - legacy)| beyond this -> the camera clock is GROSSLY
                             # wrong (unsynced chrony: hours/decades off) -- the one thing legacy,
                             # however fragile at the sub-second level, can still catch. Within this
                             # coarse bound the SEI is the ground truth and is ALWAYS trusted;
                             # legacy is not accurate enough to arbitrate anything finer.
_MIN_OFFSET_SAMPLES = 10     # need this many SEI-vs-legacy samples before trusting the gate
# Camera clock ALERT (monitoring only, never changes the timing source): a sustained
# |median(SEI - legacy)| beyond _DRIFT_ALERT_S means the camera's chrony is running away, which
# legacy (good to ~30 ms) can see. Healthy cameras never exceeded 30 ms over ~28k blocks (US005,
# Dec 2026); a camera chrony runaway swung +-0.8 s for three nights unnoticed (US005E, 2026-12-13).
# The alert is raised only once the offset has stayed beyond _DRIFT_ALERT_S for _DRIFT_RAISE_HOLD_S,
# and clears once it has held within _DRIFT_CLEAR_S for _DRIFT_CLEAR_HOLD_S (a runaway oscillation
# crosses zero every few minutes). Legacy is only a valid reference once its PTS regression has
# converged: after it resets (start, stream stall, reconnect) the offsets are dropped and the alert
# is frozen for _DRIFT_LEGACY_SETTLE_S, or a transient reconnect reads as a runaway camera clock.
_DRIFT_ALERT_S = 0.100
_DRIFT_CLEAR_S = 0.040
_DRIFT_RAISE_HOLD_S = 60.0
_DRIFT_CLEAR_HOLD_S = 300.0
_DRIFT_LEGACY_SETTLE_S = 600.0    # = the legacy smoother's startup window (25*60*10 frames)
_DRIFT_NIGHT_BAD_PCT = 1.0        # night summary: warn only beyond this share of bad blocks


class SEITimebase(object):
    """ Thread-safe: fed from the GStreamer streaming thread (feed), queried from the capture
        thread (estimate / ready / health). Present-frame stamps do NOT go through here -- the
        caller stores feed()'s return in a plain pts-keyed dict and pops it lock-free, exactly
        like the arrival-time probe. Only the rare miss path (estimate) and the per-block
        readiness check take the lock. """

    def __init__(self, fps, window_s=20.0):
        self._lock = threading.Lock()
        self._fps = float(fps) if fps else 25.0
        maxlen = max(4, int(window_s*self._fps))
        self._pts = deque(maxlen=maxlen)          # PTS [s], referenced per-fit for numerical stability
        self._utc = deque(maxlen=maxlen)          # capture_utc [s]
        self._last_pts_s = None
        self._last_exp_s = None
        self._last_feed_wall = None
        self._n_fed = 0
        self._anom = deque(maxlen=200)            # recent residual-anomaly flags (1/0)
        self._last_resid_s = 0.0
        self._off = deque(maxlen=200)             # recent SEI-minus-legacy offsets [s] (from the caller)
        self._drift_alert = False                 # camera clock runaway alert raised
        self._drift_bad_since = None              # wall time the offset went beyond the alert bound
        self._drift_clear_since = None            # wall time the offset came back within bounds
        self._legacy_reset_wall = None            # wall time legacy last (re)started converging

    def __getstate__(self):
        # A lock cannot be pickled, and BufferedCapture is pickled into its process under the
        # 'forkserver' (Linux default from Python 3.14) and 'spawn' start methods
        state = self.__dict__.copy()
        del state['_lock']
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._lock = threading.Lock()

    # -- fit helpers (call with the lock held) --
    def _fit(self):
        n = len(self._pts)
        if n < 2:
            return None
        x0 = self._pts[0]
        sx = sy = sxx = sxy = 0.0
        for xp, yp in zip(self._pts, self._utc):
            x = xp - x0
            sx += x; sy += yp; sxx += x*x; sxy += x*yp
        d = n*sxx - sx*sx
        if d == 0.0:
            return None
        b = (n*sxy - sx*sy)/d
        a = (sy - b*sx)/n
        return (x0, a, b)

    def _eval(self, pts_s):
        f = self._fit()
        if f is None:
            return None
        x0, a, b = f
        return a + b*(pts_s - x0)

    def _int_start(self, cap_utc, exp_s):
        e = exp_s if exp_s is not None else (self._last_exp_s if self._last_exp_s is not None else 0.0)
        return cap_utc - K_READOUT_S - e

    # -- streaming thread --
    def feed(self, pts_ns, cap_utc, exp_s, frame_seq=None):
        """ Add one frame's SEI, update the fit and the residual monitor, and return this
            frame's RAW integration-start timestamp (capture_utc - exp - k). """
        pts_s = pts_ns/1e9
        with self._lock:
            # Discontinuity (reconnect, PTS wrap, sensor reinit): drop the stale fit.
            if self._last_pts_s is not None and \
               (pts_s < self._last_pts_s or (pts_s - self._last_pts_s) > _DISCONT_GAP_S):
                self._pts.clear(); self._utc.clear(); self._anom.clear()
            # Residual of the RAW stamp vs the local trend, BEFORE adding this point.
            pred = self._eval(pts_s)
            if pred is not None:
                self._last_resid_s = cap_utc - pred
                self._anom.append(1 if abs(self._last_resid_s) > _RESID_ANOMALY_S else 0)
            self._pts.append(pts_s); self._utc.append(cap_utc)
            self._last_pts_s = pts_s
            if exp_s is not None:
                self._last_exp_s = exp_s
            self._last_feed_wall = time.time()
            self._n_fed += 1
            return self._int_start(cap_utc, exp_s)

    # -- capture thread --
    def note_offset(self, sei_minus_legacy_s):
        """ Record SEI-minus-legacy for this frame. Legacy wallclock is anchored to the host
            clock, so a large sustained offset means the camera's own clock is wrong (unsynced
            chrony) even when the SEI is internally perfect -- the gate for that lives here. """
        with self._lock:
            if self._legacy_reset_wall is None:
                self._legacy_reset_wall = time.time()
            self._off.append(sei_minus_legacy_s)

    def legacyReset(self):
        """ The legacy PTS regression was reset (stream stall, reconnect): its timestamps are off
            until it converges again, so drop the offsets measured against it and freeze the clock
            alert until it has settled. The coarse ready() gate refills within a few frames. """
        with self._lock:
            self._off.clear()
            self._legacy_reset_wall = time.time()
            self._drift_bad_since = None
            self._drift_clear_since = None

    def _median_off(self):
        if not self._off:
            return None
        o = sorted(self._off); m = len(o)//2
        return o[m] if len(o) % 2 else 0.5*(o[m - 1] + o[m])

    def estimate(self, pts_ns):
        """ Fit-based integration-start for a frame whose SEI record is missing/corrupt, or
            None if the fit is not usable. Flagged as interpolated by the caller. """
        pts_s = pts_ns/1e9
        with self._lock:
            utc = self._eval(pts_s)
            if utc is None:
                return None
            return self._int_start(utc, None)

    def ready(self):
        """ True when the SEI timebase is trustworthy as the primary source: fresh, spanning
            enough time, and within a COARSE absolute bound of the host-anchored legacy clock.

            On a SEI-equipped stream the SEI is the ground truth; legacy (connect-gap origin,
            fragile at the sub-second level) is NOT accurate enough to arbitrate against it, so it
            serves only as a gross sanity check -- stand down solely when the camera clock is
            wildly wrong (|median(SEI - legacy)| > _MAX_OFFSET_S, e.g. unsynced chrony hours off).
            Within that bound SEI is always trusted. The residual-anomaly rate is a health metric
            only (see health()) and never forces a stand-down. """
        with self._lock:
            if self._last_feed_wall is None or (time.time() - self._last_feed_wall) > _STALE_S:
                return False
            if len(self._pts) < 2 or (self._pts[-1] - self._pts[0]) < _MIN_SPAN_S:
                return False
            # Coarse absolute-time gate: SEI must be in the right ballpark of the host clock. This
            # stops a grossly unsynced camera (SEI hours off but internally consistent) from being
            # trusted; it is deliberately loose so ordinary sub-second legacy origin error never
            # demotes the ground-truth SEI.
            if len(self._off) < _MIN_OFFSET_SAMPLES:
                return False
            med = self._median_off()
            if med is None or abs(med) > _MAX_OFFSET_S:
                return False
            return True

    def clockDrift(self):
        """ Update and return the camera clock alert state: (alert, median SEI-minus-legacy [s]
            or None). Monitoring only -- ready() and the timing source are not affected. Call once
            per block. While legacy is settling after a reset the state is frozen. """
        with self._lock:
            if len(self._off) < _MIN_OFFSET_SAMPLES:
                return self._drift_alert, None
            med = self._median_off()
            now = time.time()
            if (self._legacy_reset_wall is None) or ((now - self._legacy_reset_wall) < _DRIFT_LEGACY_SETTLE_S):
                return self._drift_alert, med
            if abs(med) > _DRIFT_ALERT_S:
                self._drift_clear_since = None
                if self._drift_bad_since is None:
                    self._drift_bad_since = now
                if (now - self._drift_bad_since) >= _DRIFT_RAISE_HOLD_S:
                    self._drift_alert = True
            else:
                self._drift_bad_since = None
                if self._drift_alert:
                    if abs(med) > _DRIFT_CLEAR_S:
                        self._drift_clear_since = None
                    else:
                        if self._drift_clear_since is None:
                            self._drift_clear_since = now
                        if (now - self._drift_clear_since) >= _DRIFT_CLEAR_HOLD_S:
                            self._drift_alert = False
                            self._drift_clear_since = None
            return self._drift_alert, med

    def health(self):
        with self._lock:
            span = (self._pts[-1] - self._pts[0]) if len(self._pts) >= 2 else 0.0
            rate = (sum(self._anom)/len(self._anom)) if self._anom else 0.0
            stale = None if self._last_feed_wall is None else (time.time() - self._last_feed_wall)
            med = self._median_off()
            return {'n_fed': self._n_fed, 'span_s': round(span, 2),
                    'anom_rate': round(rate, 3), 'last_resid_us': round(self._last_resid_s*1e6, 1),
                    'off_med_ms': None if med is None else round(med*1e3, 1),
                    'n_off': len(self._off), 'clock_alert': self._drift_alert,
                    'stale_s': None if stale is None else round(stale, 2)}


def cameraClockSummary(night_dir, step=5):
    """ Night summary of the camera clock against the host, from the per-block TIMEOFFS (SEI minus
        legacy, block median, ms) in the FF headers.

    Arguments:
        night_dir: [str] Night directory with the FF files.
        step: [int] Read every step-th FF header (one disk seek per file; every block of a full
            night takes ~100 s on a busy HDD, every 5th ~20 s and still resolves the runaway share).

    Return:
        (max_ms, bad_pct): [tuple] Largest |TIMEOFFS| in ms and the percentage of blocks beyond
            _DRIFT_ALERT_S, or (None, None) when no FF file carries TIMEOFFS.
    """
    import glob
    import os

    offs = []
    for path in sorted(glob.glob(os.path.join(night_dir, "FF_*.fits")))[::max(1, int(step))]:
        try:
            # The primary header is plain 80-char ASCII cards at the start of the file
            with open(path, "rb") as f:
                head = f.read(2880*2)
        except OSError:
            continue
        i = head.find(b"TIMEOFFS=")
        if i < 0 or (i % 80):
            continue
        try:
            offs.append(abs(float(head[i + 10:i + 80].split(b"/")[0])))
        except ValueError:
            continue

    if not offs:
        return None, None

    bad = sum(1 for o in offs if o > 1000.0*_DRIFT_ALERT_S)
    return max(offs), 100.0*bad/len(offs)
