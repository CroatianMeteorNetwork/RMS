""" Tests of continuous capture during polar day and polar night.

    During polar day or night the Sun never crosses the day/night switching horizon, so the capture mode never
    switches and the capture session never ended: nothing was processed, no timelapses were made and nothing
    was uploaded until the polar day/night was over (months). The capture mode switcher now splits the session
    once a day during polar conditions. These tests simulate a station through whole years at several
    locations, including AQ000A at Arrival Heights, Antarctica.
"""

from __future__ import print_function, division, absolute_import

import os
import time
import errno
import types
import ctypes
import multiprocessing
from datetime import datetime, timedelta

import ephem
import pytest

import logging

import RMS.ConfigReader as cr
import RMS.StartCapture as sc
import RMS.Reprocess as rp
from RMS.Misc import RmsDateTime
import Utils.GenerateTimelapse as gt
from RMS.CaptureModeSwitcher import captureModeAt, polarSessionBoundary, switcherStep, lastNightToDaySwitch, \
    POLAR_RECHECK_SECONDS, SWITCH_HORIZON_DEG


# StartCapture creates its logger only when run as a script
if not hasattr(sc, 'log'):
    sc.log = logging.getLogger("rmslogger")

REPO_CONFIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), '.config')

# Station locations: name -> (latitude, longitude, elevation)
SITES = {
    'AQ000A_ArrivalHeights': (-77.8476, 166.6710, 184),
    'AQ0001_TerraNovaBay': (-74.62035, 164.22646, 30),
    'CA_Elginfield': (43.1928, -81.3157, 323),
    'FI_Helsinki': (60.1699, 24.9384, 20),
    'NO_Tromso': (69.6496, 18.9560, 10),
    'NO_Svalbard': (78.2232, 15.6267, 30),
    'AQ_SouthPole': (-89.99, 0.0, 2835),
    'Equator': (0.0, 0.0, 0),
}

YEAR_START = datetime(2026, 1, 1)
YEAR_END = datetime(2027, 1, 1)


class Clock(object):
    """ Fake clock for simulations. """

    def __init__(self, t):
        self.t = t

    def now(self):
        return self.t

    def sleep(self, seconds):
        self.t += timedelta(seconds=seconds)


def siteConfig(name, switch_camera_modes=True):
    lat, lon, elev = SITES[name]
    return types.SimpleNamespace(latitude=lat, longitude=lon, elevation=elev,
        switch_camera_modes=switch_camera_modes, capture_wait_seconds=30, continuous_capture=True)


def sunIsUp(config, t):
    """ Independent check: is the upper limb of the Sun above the switching horizon at the given time (the
        definition ephem uses for rising and setting). """

    o = ephem.Observer()
    o.lat, o.long, o.elevation = str(config.latitude), str(config.longitude), config.elevation
    o.date = ephem.Date(t)
    s = ephem.Sun()
    s.compute(o)
    return float(s.alt) + float(s.radius) > float(ephem.degrees(SWITCH_HORIZON_DEG))


def simulateSwitcher(config, start, end):
    """ Run the capture mode switcher with a fake clock from start to end.

    Return:
        steps: [list] (time, daytime) after every step.
        changes: [list] (time, daytime) of every mode change.
        triggers: [list] Times when the camera mode switch was triggered.
        cuts: [list] Session split times.
    """

    clock = Clock(start)
    daytime_mode = multiprocessing.Value(ctypes.c_bool, False, lock=False)
    trigger = multiprocessing.Value(ctypes.c_bool, False, lock=False)
    session_cut = multiprocessing.Value(ctypes.c_int, 0, lock=False)
    session_cut_time = multiprocessing.Value(ctypes.c_double, 0.0, lock=False)

    state = {}
    steps, changes, triggers, cuts = [], [], [], []
    prev_mode, prev_cut = None, 0

    while clock.t < end:

        wait = switcherStep(config, state, daytime_mode, trigger, session_cut=session_cut,
            session_cut_time=session_cut_time, now_func=clock.now, sleep_func=clock.sleep)

        if trigger.value:
            triggers.append(clock.t)
            trigger.value = False

        if daytime_mode.value != prev_mode:
            changes.append((clock.t, daytime_mode.value))
            prev_mode = daytime_mode.value

        if session_cut.value != prev_cut:
            assert session_cut.value == prev_cut + 1
            cuts.append(datetime(1970, 1, 1) + timedelta(seconds=session_cut_time.value))
            prev_cut = session_cut.value

        steps.append((clock.t, daytime_mode.value))

        assert 0 <= wait <= 86400 + 60
        clock.sleep(wait)

    return steps, changes, triggers, cuts


@pytest.fixture(scope='module')
def yearly_runs():
    """ One simulated year of the switcher for every site (computed once). """

    return {name: simulateSwitcher(siteConfig(name), YEAR_START, YEAR_END) for name in SITES}


### CAPTURE MODE SWITCHER ###

@pytest.mark.parametrize('name', sorted(SITES))
def test_mode_follows_the_sun(yearly_runs, name):
    """ The capture mode matches the Sun all year, except right after a change which may be detected late:
        by the camera switch stagger normally, and by up to the hourly re-check when a polar period ends. """

    config = siteConfig(name)
    steps, changes, _, _ = yearly_runs[name]

    max_lag = timedelta(seconds=POLAR_RECHECK_SECONDS + config.capture_wait_seconds + 60)

    # Sample the mode in effect every 20 minutes through the year
    t, i, mismatches = YEAR_START, 0, 0
    while t < YEAR_END - timedelta(days=1):

        while (i + 1 < len(steps)) and (steps[i + 1][0] <= t):
            i += 1

        mode = steps[i][1]
        if mode != sunIsUp(config, t):

            # The Sun must have crossed the horizon shortly before
            assert sunIsUp(config, t - max_lag) != sunIsUp(config, t), \
                "{}: wrong mode at {} (daytime={})".format(name, t, mode)
            mismatches += 1

        t += timedelta(minutes=20)

    # Mismatches only happen around changes
    assert mismatches <= 2*len(changes) + 2


@pytest.mark.parametrize('name', sorted(SITES))
def test_camera_switched_only_on_mode_changes(yearly_runs, name):
    """ The camera is switched (and rebooted) only when the mode changes, not on every hourly re-check during
        polar day or night. """

    _, changes, triggers, _ = yearly_runs[name]
    assert len(triggers) == len(changes)


@pytest.mark.parametrize('name', sorted(SITES))
def test_session_ends_at_least_daily(yearly_runs, name):
    """ In continuous mode the capture session ends (data is processed and uploaded) at the end of every
        night, or at the daily split during polar day/night. There is never a gap longer than ~24 h. """

    _, changes, _, cuts = yearly_runs[name]

    # Sessions end on night->day switches and on splits
    ends = sorted([t for t, daytime in changes if daytime] + cuts)
    ends = [YEAR_START] + ends + [YEAR_END]

    gaps = [(b - a) for a, b in zip(ends[:-1], ends[1:])]
    assert max(gaps) <= timedelta(hours=25, minutes=2), "{}: longest gap {}".format(name, max(gaps))


@pytest.mark.parametrize('name', sorted(SITES))
def test_splits_only_at_culmination_without_horizon_crossing(yearly_runs, name):
    """ Splits happen only at solar midnight with the Sun above the switching horizon (polar day and the
        days around it), or at solar noon with the Sun below it (polar night and the days around it). """

    config = siteConfig(name)
    _, _, _, cuts = yearly_runs[name]

    for cut in cuts:

        daytime = sunIsUp(config, cut)

        # At the pole the culmination is not defined, the split falls back to UTC midnight
        if abs(config.latitude) > 89:
            continue

        o = ephem.Observer()
        o.lat, o.long, o.elevation = str(config.latitude), str(config.longitude), config.elevation
        o.date = ephem.Date(cut - timedelta(hours=1))
        culmination = (o.next_antitransit(ephem.Sun()) if daytime else o.next_transit(ephem.Sun())).datetime()

        assert abs((culmination - cut).total_seconds()) < 5, \
            "{}: split at {} is not at the {} culmination {}".format(name, cut,
                "lower" if daytime else "upper", culmination)


def test_no_splits_at_mid_and_low_latitudes(yearly_runs):
    for name in ('CA_Elginfield', 'Equator'):
        assert yearly_runs[name][3] == []


def test_high_latitude_summer(yearly_runs):
    """ Above ~57.6 deg the Sun stays above the -9 deg switching horizon around the summer solstice, so the
        session is split daily there too (not only at polar stations). Only polar day, no polar night. """

    for name in ('FI_Helsinki', 'NO_Tromso'):

        config = siteConfig(name)
        _, _, _, cuts = yearly_runs[name]

        assert len(cuts) > 40, "{}: only {} splits".format(name, len(cuts))

        for c in cuts:
            assert sunIsUp(config, c), "{}: split at {} with the Sun below the horizon".format(name, c)
            assert 4 <= c.month <= 8, "{}: split outside of the summer at {}".format(name, c)

        # One split per day
        for a, b in zip(cuts[:-1], cuts[1:]):
            assert timedelta(hours=23, minutes=50) <= b - a <= timedelta(hours=24, minutes=10)


def test_aq000a_polar_periods(yearly_runs):
    """ AQ000A: polar day (Sun above -9 deg) from Sep 30 to mid March, polar night around the June
        solstice. One split a day during each. """

    _, _, _, cuts = yearly_runs['AQ000A_ArrivalHeights']
    config = siteConfig('AQ000A_ArrivalHeights')

    day_cuts = [c for c in cuts if sunIsUp(config, c)]
    night_cuts = [c for c in cuts if not sunIsUp(config, c)]

    assert day_cuts and night_cuts

    # Polar day of 2026 starts at the end of September, the first split is on Sep 30 or Oct 1
    oct_cuts = [c for c in day_cuts if c.month >= 9]
    assert datetime(2026, 9, 29) <= oct_cuts[0] <= datetime(2026, 10, 2)

    # Solar midnight at Arrival Heights is around 12:50 UTC
    for c in day_cuts:
        assert 12 <= c.hour <= 13

    # One split per day
    for a, b in zip(day_cuts[:-1], day_cuts[1:]):
        if b - a < timedelta(days=2):
            assert timedelta(hours=23, minutes=50) <= b - a <= timedelta(hours=24, minutes=10)

    # Polar night around the June solstice, splits at solar noon (~00:50 UTC)
    assert all(datetime(2026, 5, 1) < c < datetime(2026, 8, 15) for c in night_cuts)
    assert any(c.month == 6 for c in night_cuts)
    for c in night_cuts:
        assert c.hour in (0, 1)


def test_capture_mode_at_last_night_before_polar_day():
    """ The last short night before the polar day is a night, even though the following night does not
        exist (the old switcher treated this as polar day because it looked at both the next sunrise and
        sunset). """

    config = siteConfig('AQ000A_ArrivalHeights')

    # Find the middle of the last night before the polar day
    t = datetime(2026, 9, 29, 0, 0)
    nights = []
    while t < datetime(2026, 9, 30, 12):
        if not sunIsUp(config, t):
            nights.append(t)
        t += timedelta(minutes=5)

    assert nights
    mid = nights[len(nights)//2]

    daytime, next_change, polar = captureModeAt(config, mid)
    assert (daytime, polar) == (False, None)
    assert next_change > mid


def test_polar_session_boundary_within_a_day():

    for name in SITES:
        config = siteConfig(name)
        for polar in ('day', 'night'):
            t = datetime(2026, 3, 1)
            while t < datetime(2026, 3, 4):
                b = polarSessionBoundary(config, t, polar)
                assert t < b <= t + timedelta(hours=25)
                t += timedelta(hours=7)


### WAIT ###

def test_wait_returns_on_session_cut(monkeypatch):

    monkeypatch.setattr(sc.time, 'sleep', lambda s: None)
    monkeypatch.setattr(sc, 'STOP_CAPTURE', False)

    daytime_mode = multiprocessing.Value(ctypes.c_bool, True, lock=False)
    session_cut = multiprocessing.Value(ctypes.c_int, 3, lock=False)

    # Already handled - would wait forever, so stop it via a mode switch after a few calls
    calls = {'n': 0}

    def sleeper(s):
        calls['n'] += 1
        if calls['n'] == 3:
            session_cut.value += 1

    monkeypatch.setattr(sc.time, 'sleep', sleeper)
    assert sc.wait(None, None, None, None, daytime_mode, session_cut=session_cut, session_cut_handled=3) \
        == "session_cut"


def test_wait_mode_switch_takes_precedence(monkeypatch):

    monkeypatch.setattr(sc, 'STOP_CAPTURE', False)

    daytime_mode = multiprocessing.Value(ctypes.c_bool, True, lock=False)
    session_cut = multiprocessing.Value(ctypes.c_int, 0, lock=False)

    def sleeper(s):
        daytime_mode.value = False
        session_cut.value = 1

    monkeypatch.setattr(sc.time, 'sleep', sleeper)
    assert sc.wait(None, None, None, None, daytime_mode, session_cut=session_cut, session_cut_handled=0) \
        == "mode_switch"


def test_wait_without_session_cut_unchanged(monkeypatch):
    """ Standard mode passes no session_cut, wait() must behave as before. """

    monkeypatch.setattr(sc, 'STOP_CAPTURE', False)
    monkeypatch.setattr(sc.time, 'sleep', lambda s: None)
    assert sc.wait(0, None, None, None, None) == "normal"


### RUN CAPTURE CONTROL FLOW ###

class FakeProcess(object):
    def __init__(self, *args, **kwargs):
        self.exit = multiprocessing.Event()
        self.pid = 0
        self.late_frames = multiprocessing.Value('i', -1, lock=False)
        self.running = True

    def startCapture(self):
        pass

    def stopCapture(self):
        self.running = False
        return 0

    def is_alive(self):
        return self.running

    def start(self):
        pass


class FakeQueue(object):
    def qsize(self):
        return 0


class FakeDetector(object):
    def __init__(self, *args, **kwargs):
        self.input_queue = FakeQueue()

    def startPool(self):
        pass

    def closePool(self):
        pass

    def getResults(self):
        return []

    def shutdownManager(self):
        pass

    def deleteBackupFiles(self):
        pass

    def updateCoreNumber(self, cores):
        pass

    def limitStartDelay(self, max_wait):
        pass


class FakeUploadManager(object):
    def __init__(self):
        self.files = []

    def addFiles(self, files):
        self.files.extend(files)

    def delayNextUpload(self, delay=0):
        pass

    def is_alive(self):
        return False


class CaptureHarness(object):
    """ Runs runCapture() in continuous mode with all capture, compression and processing mocked. The
        script is a list of actions, one per call to wait(), each changing the shared state the way the
        capture mode switcher would. """

    def __init__(self, monkeypatch, tmp_path, start_daytime, initial_cuts=0):

        self.config = cr.parse(REPO_CONFIG)
        self.config.data_dir = str(tmp_path)
        self.config.continuous_capture = True
        self.config.mask_download_permissive = False
        self.config.save_frames = True
        self.config.frame_requests = False
        self.config.save_frame_times = False
        self.config.raw_video_save = False
        self.config.timelapse_generate_from_frames = True
        self.config.live_maxpixel_enable = False
        self.config.reboot_after_processing = False
        self.config.upload_enabled = True
        self.config.upload_delay = 0
        self.config.postprocess_delay = 0
        self.config.config_file_name = os.path.join(str(tmp_path), 'nonexistent.config')

        self.daytime_mode = multiprocessing.Value(ctypes.c_bool, start_daytime, lock=False)
        self.trigger = multiprocessing.Value(ctypes.c_bool, False, lock=False)
        self.session_cut = multiprocessing.Value(ctypes.c_int, initial_cuts, lock=False)
        self.session_cut_time = multiprocessing.Value(ctypes.c_double, 0.0, lock=False)

        self.processed_nights = []
        self.compressor_stops = 0
        self.capture = None

        # Ctrl+C while the detection of the night finishes
        self.interrupt_detection = False

        # Longest waits the detectors were given at the ends of the nights
        self.detector_waits = []

        # Called with the harness when a night is processed, to change the state in the meantime
        self.on_process = None
        self.timelapse_cutoffs = []
        self.deletes = 0
        self.compressors = 0

        # Order of the disk cleanups ('delete') and timelapse runs ('timelapse'), and the results the scripted
        #   cleanups return (True when the list is empty)
        self.events = []
        self.delete_results = []

        # The last steps after a night was processed: the external script ('script'), and the files which were
        #   queued for the upload when the automatic calibration was refitted
        self.last_steps = []

        # Paths each disk cleanup was told to keep, and whether the night processing fails
        self.delete_keeps = []
        self.processing_fails = False
        self.upload_manager = FakeUploadManager()
        self.script = []
        self.clock = Clock(datetime(2026, 10, 10, 0, 0))

        harness = self

        class HarnessCapture(FakeProcess):
            def __init__(self, *args, **kwargs):
                FakeProcess.__init__(self)
                harness.capture = self

        class HarnessDetector(FakeDetector):
            def __init__(self, *args, **kwargs):
                FakeDetector.__init__(self)
                harness.events.append('detect')

            def closePool(self):
                if harness.interrupt_detection:
                    raise KeyboardInterrupt

            def limitStartDelay(self, max_wait):
                harness.detector_waits.append(max_wait)

        class FakeCompressor(FakeProcess):
            def __init__(self, night_data_dir, *args, **kwargs):
                FakeProcess.__init__(self)
                harness.compressors += 1
                harness.events.append('compress')
                self.detector = kwargs.get('detector')

            def stop(self):
                harness.compressor_stops += 1
                harness.events.append('stop')
                return self.detector

        def fakeProcessNight(night_data_dir, config, detection_results=None, nodetect=False,
                recording_follows=False, stopped=None):
            assert recording_follows and callable(stopped)
            harness.processed_nights.append(night_data_dir)
            harness.events.append('process')
            if harness.on_process is not None:
                harness.on_process(harness)
            if harness.processing_fails:
                raise RuntimeError("Processing failed")
            name = os.path.basename(night_data_dir)
            return night_data_dir, name + '_detected.tar.bz2', None, None, None

        def fakeProcessFramesFiles(config, cutoff_utc=None, keep_from_utc=None):
            harness.timelapse_cutoffs.append(cutoff_utc)
            harness.events.append('timelapse')
            return ['timelapse_{:d}.tar'.format(len(harness.timelapse_cutoffs))]

        def fakeDelete(*args, **kwargs):
            harness.deletes += 1
            harness.events.append('delete')
            harness.delete_keeps.append(kwargs.get('keep_paths'))
            return harness.delete_results.pop(0) if harness.delete_results else True

        def fakeWait(duration, compressor, bc, video_file, daytime_mode=None, session_cut=None,
                session_cut_handled=None, mode_at_start=None):

            # Same as the real wait(): a mode which already differs from the session start ends the wait at once
            mode_at_entry = daytime_mode.value if mode_at_start is None else mode_at_start
            if daytime_mode.value != mode_at_entry:
                return "mode_switch"

            action = harness.script.pop(0)

            if action == 'stop':
                sc.STOP_CAPTURE = True
                return "normal"

            elif action == 'day':
                daytime_mode.value = True

            elif action == 'night':
                daytime_mode.value = False

            elif action.startswith('cut'):
                # 'cut' or 'cutN' - N splits before the main loop gets to handle them
                n = int(action[3:] or 1)
                for _ in range(n):
                    harness.clock.sleep(86400)
                    harness.session_cut_time.value = (harness.clock.t - datetime(1970, 1, 1)).total_seconds()
                    harness.session_cut.value += 1

            # Same checks as the real wait()
            if daytime_mode.value != mode_at_entry:
                return "mode_switch"
            if (session_cut is not None) and (session_cut.value != session_cut_handled):
                return "session_cut"

            raise AssertionError("Scripted action {} did not end the wait".format(action))

        for name, value in [
                ('BufferedCapture', HarnessCapture), ('Compressor', FakeCompressor), ('QueuedPool', HarnessDetector),
                ('processNight', fakeProcessNight), ('processFramesFiles', fakeProcessFramesFiles),
                ('deleteOldObservations', fakeDelete), ('wait', fakeWait),
                ('runExternalScript', lambda *a, **k: harness.last_steps.append('script')),
                ('refitCalibration', lambda config: harness.last_steps.append(list(harness.upload_manager.files))),
                ('startObservationSummaryReport', lambda *a, **k: ''),
                ('getObservationSummaryDict', lambda *a, **k: {}),
                ('addObsParam', lambda *a, **k: None),
                ('getPlatepar', lambda *a, **k: (None, None, None)),
                ('compareConfigs', lambda *a, **k: ''),
                ('frameBufferShape', lambda config: (1, 1, 1)),
                ('setSIGINT', lambda: None), ('resetSIGINT', lambda: None),
                ]:
            monkeypatch.setattr(sc, name, value)

        monkeypatch.setattr(sc, 'STOP_CAPTURE', False)

        # Unique directory names for every new night
        counter = {'n': 0}

        class FakeDateTime(object):
            @staticmethod
            def utcnow():
                counter['n'] += 1
                return datetime(2026, 10, 10) + timedelta(hours=counter['n'])

        monkeypatch.setattr(sc, 'RmsDateTime', FakeDateTime)

    def run(self, script, detect_end=False):

        self.script = list(script)
        with pytest.raises(SystemExit):
            sc.runCapture(self.config, upload_manager=self.upload_manager, daytime_mode=self.daytime_mode,
                camera_mode_switch_trigger=self.trigger, session_cut=self.session_cut,
                session_cut_time=self.session_cut_time, detect_end=detect_end)

        assert self.script == [], "Not all scripted actions were used: {}".format(self.script)

        # The program waits for its processes when it exits, so it would hang if the capture was still running
        assert not self.capture.is_alive()


def cutTime(harness, n):
    """ Time of the n-th scripted split (1-based). """
    return datetime(2026, 10, 10) + timedelta(days=n)


def test_runcapture_polar_day(monkeypatch, tmp_path):
    """ Polar day: every split makes and uploads the daytime timelapse up to the split and frees the disk.
        No night is processed. """

    h = CaptureHarness(monkeypatch, tmp_path, start_daytime=True)
    h.run(['cut', 'cut', 'cut', 'stop'])

    assert h.processed_nights == []
    assert h.timelapse_cutoffs == [cutTime(h, 1), cutTime(h, 2), cutTime(h, 3)]
    assert h.upload_manager.files == ['timelapse_1.tar', 'timelapse_2.tar', 'timelapse_3.tar']
    assert h.deletes == 3
    assert h.compressors == 0

    # The disk is cleaned up before the timelapses are made, so the new archives are not deleted before
    #   they are uploaded
    assert h.events == ['delete', 'timelapse']*3


def test_runcapture_polar_night(monkeypatch, tmp_path):
    """ Polar night: every split processes and uploads the night so far and starts a new night directory. """

    h = CaptureHarness(monkeypatch, tmp_path, start_daytime=False)
    h.run(['cut', 'cut', 'stop'])

    # Three night directories: two split off, and the last one processed on stop
    assert len(h.processed_nights) == 3
    assert len(set(h.processed_nights)) == 3
    assert h.compressors == 3

    # The timelapses of the split nights use the frames up to the split
    assert h.timelapse_cutoffs == [cutTime(h, 1), cutTime(h, 2), None]

    nights = [os.path.basename(d) + '_detected.tar.bz2' for d in h.processed_nights]
    assert h.upload_manager.files == [nights[0], 'timelapse_1.tar', nights[1], 'timelapse_2.tar',
        nights[2], 'timelapse_3.tar']

    # At every split the disk is freed for the next night while the split night is still compressed, then
    #   the compressors are swapped, the split night is processed and the disk is freed again before its
    #   timelapses are made
    assert h.events == ['detect', 'compress'] \
        + ['delete', 'detect', 'stop', 'compress', 'process', 'delete', 'timelapse']*2 \
        + ['stop', 'process', 'timelapse']


@pytest.mark.parametrize('detect_end, expected', [(True, [600, 0]), (False, [0])])
def test_runcapture_detector_start_delay(monkeypatch, tmp_path, detect_end, expected):
    """ With the detection held until the end of the night, it starts after postprocess_delay when the night ends on
        its own, and right away when the capture is stopped. A detection which runs during the night is only
        hurried when the capture is stopped. """

    h = CaptureHarness(monkeypatch, tmp_path, start_daytime=False)
    h.config.postprocess_delay = 600

    # The first night ends with a split, the second one is stopped
    h.run(['cut', 'stop'], detect_end=detect_end)

    assert len(h.processed_nights) == 2
    assert h.detector_waits == expected


def test_runcapture_polar_night_keeps_split_night(monkeypatch, tmp_path):
    """ The night split off is still being uploaded and used by the external script when the cleanups at
        the split and at the start of the new night run, so they must not delete it or its archives. Later
        cleanups can. """

    h = CaptureHarness(monkeypatch, tmp_path, start_daytime=False)
    h.run(['cut', 'cut', 'stop'])

    # Night directory, archive directory (the same in the fake processing), the uploaded archive and the
    #   directory of the next night, which is already being captured
    kept = [[d, d, os.path.basename(d) + '_detected.tar.bz2', n] for d, n
        in zip(h.processed_nights, h.processed_nights[1:])]

    # Cleanups at the start of the second night (before the first is processed, only its directory exists,
    #   and the new night directory), at the first split, the start of the third night and the second split
    split = [[d, n] for d, n in zip(h.processed_nights, h.processed_nights[1:])]
    assert h.delete_keeps == [split[0], kept[0], split[1], kept[1]]


def test_runcapture_polar_night_keeps_unprocessed_night(monkeypatch, tmp_path):
    """ A night whose processing failed is kept too, its data is needed to reprocess it on the next
        startup. """

    h = CaptureHarness(monkeypatch, tmp_path, start_daytime=False)
    h.processing_fails = True
    h.run(['cut', 'stop'])

    assert h.delete_keeps == [h.processed_nights[:2], [h.processed_nights[0], None, h.processed_nights[1]]]


def test_runcapture_polar_night_capture_goes_on(monkeypatch, tmp_path):
    """ The next night is compressed while the split night is processed, so no capture is lost, and the
        night is processed once it ends. """

    h = CaptureHarness(monkeypatch, tmp_path, start_daytime=False)
    h.run(['cut', 'stop'])

    assert h.events.index('compress', 2) < h.events.index('process')

    # The cleanup and the detector for the next night run before the split night's compressor is stopped,
    #   and the next compressor is started right after it
    stop = h.events.index('stop')
    assert h.events[stop - 2:stop + 2] == ['delete', 'detect', 'stop', 'compress']
    assert h.compressors == 2
    assert h.compressor_stops == 2
    assert len(set(h.processed_nights)) == 2


def test_runcapture_polar_night_ends_with_sunrise_during_processing(monkeypatch, tmp_path):
    """ The Sun rose while the split night was processed: the night started at the split ends at once, is
        processed, and the daytime capture starts. """

    h = CaptureHarness(monkeypatch, tmp_path, start_daytime=False)

    def sunrise(harness):
        if len(harness.processed_nights) == 1:
            harness.daytime_mode.value = True

    h.on_process = sunrise
    h.run(['cut', 'stop'])

    assert len(set(h.processed_nights)) == 2
    assert h.compressor_stops == 2

    # The second night ended without waiting, the daytime capture took the 'stop' action
    assert h.timelapse_cutoffs == [cutTime(h, 1), None]


def test_runcapture_stop_during_split_processing(monkeypatch, tmp_path):
    """ Capture stopped while the split night was processed: the compression of the night started at the
        split is stopped too, so the program can exit (it is reprocessed on the next startup). """

    h = CaptureHarness(monkeypatch, tmp_path, start_daytime=False)

    def stop(harness):
        sc.STOP_CAPTURE = True

    h.on_process = stop
    h.run(['cut'])

    assert h.compressors == 2
    assert h.compressor_stops == 2
    assert len(h.processed_nights) == 1


def test_runcapture_stop_during_detection(monkeypatch, tmp_path):
    """ Ctrl+C by day, while the detection of the night finishes and the daytime capture is running: the program
        exits without processing the night, and the capture is stopped. """

    h = CaptureHarness(monkeypatch, tmp_path, start_daytime=False)
    h.interrupt_detection = True
    h.run(['day'])

    assert h.processed_nights == []


def test_runcapture_reboot_after_split(monkeypatch, tmp_path):
    """ With a reboot after the processing, the next night is not started at the split: the capture stops for
        the reboot after the split night is processed. """

    h = CaptureHarness(monkeypatch, tmp_path, start_daytime=False)
    h.config.reboot_after_processing = True
    h.script = ['cut']
    sc.runCapture(h.config, upload_manager=h.upload_manager, daytime_mode=h.daytime_mode,
        camera_mode_switch_trigger=h.trigger, session_cut=h.session_cut, session_cut_time=h.session_cut_time)

    assert h.script == []
    assert h.compressors == 1
    assert h.compressor_stops == 1
    assert len(h.processed_nights) == 1


def test_runcapture_keeps_new_night_outside_polar_night(monkeypatch, tmp_path):
    """ Outside the polar night only the directory of the night being started is kept by the cleanup. """

    h = CaptureHarness(monkeypatch, tmp_path, start_daytime=False)
    h.run(['day', 'cut', 'night', 'day', 'stop'])

    # Only the polar day split cleans up without anything to keep, the start of the second night keeps just
    #   its own new directory
    assert h.delete_keeps == [None, [h.processed_nights[1]]]


def test_runcapture_refit_of_the_calibration_comes_last(monkeypatch, tmp_path):
    """ The refit of the automatic calibration can take hours on a small computer, so it comes after everything else
        of the night, when the night is already queued for the upload. There is none while the next night is recorded
        (a polar night split), when the capture is stopping, or after a night which couldn't be processed. """

    # A night which ends in the morning, then the capture is stopped during the day
    h = CaptureHarness(monkeypatch, tmp_path, start_daytime=False)
    h.run(['day', 'stop'])
    night = os.path.basename(h.processed_nights[0]) + '_detected.tar.bz2'
    assert h.last_steps == ['script', [night, 'timelapse_1.tar']]

    # Two nights without a day between them, the second one is stopped
    h = CaptureHarness(monkeypatch, tmp_path, start_daytime=False)
    h.run(['cut', 'stop'])
    assert h.last_steps == ['script', 'script']

    # A night which couldn't be processed
    h = CaptureHarness(monkeypatch, tmp_path, start_daytime=False)
    h.processing_fails = True
    h.run(['day', 'stop'])
    assert h.last_steps == []


def test_runcapture_split_low_disk(monkeypatch, tmp_path):
    """ If there is not enough disk space at a split, the cleanup is repeated after the timelapses are made
        (they delete the source frames). Capture stops only if there is still not enough space. """

    # Polar day: enough space after the timelapses
    h = CaptureHarness(monkeypatch, tmp_path, start_daytime=True)
    h.delete_results = [False, True]
    h.run(['cut', 'stop'])
    assert h.events == ['delete', 'timelapse', 'delete']

    # Polar day: still not enough space, capture stops at the split
    h = CaptureHarness(monkeypatch, tmp_path, start_daytime=True)
    h.delete_results = [False, False]
    h.run(['cut'])
    assert h.events == ['delete', 'timelapse', 'delete']

    # Polar night: not enough space for the next night at the split, so it is not started before the split
    #   night is processed. Still not enough space after the timelapses, capture stops without a new night
    h = CaptureHarness(monkeypatch, tmp_path, start_daytime=False)
    h.delete_results = [False, False, False]
    h.run(['cut'])
    assert h.events == ['detect', 'compress', 'delete', 'stop', 'process', 'delete', 'timelapse', 'delete']
    assert h.compressors == 1
    assert len(os.listdir(os.path.join(str(tmp_path), h.config.captured_dir))) == 1

    # Polar night: enough space once the timelapses are made, the next night starts after the processing
    h = CaptureHarness(monkeypatch, tmp_path, start_daytime=False)
    h.delete_results = [False, False, True]
    h.run(['cut', 'stop'])
    assert h.events == ['detect', 'compress', 'delete', 'stop', 'process', 'delete', 'timelapse', 'delete',
        'delete', 'detect', 'compress', 'stop', 'process', 'timelapse']


def test_runcapture_normal_and_transitions(monkeypatch, tmp_path):
    """ Normal nights are unchanged, and the transitions in and out of polar day work. """

    h = CaptureHarness(monkeypatch, tmp_path, start_daytime=False)
    h.run([
        'day',      # sunrise - night 1 processed, timelapse up to the end of the night
        'cut',      # polar day split
        'cut',      # polar day split
        'night',    # polar day over, first night
        'day',      # sunrise - night 2 processed
        'stop',
        ])

    assert len(h.processed_nights) == 2
    assert h.timelapse_cutoffs == [None, cutTime(h, 1), cutTime(h, 2), None]
    assert h.compressors == 2


def refuseCaptureStarts(monkeypatch, refused_calls):
    """ Let the starts of the capture process fail with "Cannot allocate memory".

    Arguments:
        monkeypatch: [MonkeyPatch] The fixture of the test.
        refused_calls: [set] Numbers of the start calls which fail, the first one is 1.

    Return:
        [list] Times of the start calls on a stand-in clock (s), filled during the capture. The clock is moved only
            by the waits.
    """

    calls = []
    clock = {'t': 0.0}

    def startCapture(self):
        calls.append(clock['t'])
        if len(calls) in refused_calls:
            raise OSError(errno.ENOMEM, "Cannot allocate memory")

    def sleep(seconds):
        clock['t'] += seconds

    monkeypatch.setattr(FakeProcess, 'startCapture', startCapture)
    monkeypatch.setattr(sc, 'time', types.SimpleNamespace(sleep=sleep, time=lambda: clock['t'],
        monotonic=lambda: clock['t'], strftime=time.strftime, gmtime=time.gmtime))

    return calls


def test_runcapture_refused_capture_start(monkeypatch, tmp_path):
    """ The system refuses to start the capture process twice: the night is captured and processed anyway. """

    harness = CaptureHarness(monkeypatch, tmp_path, start_daytime=False)
    calls = refuseCaptureStarts(monkeypatch, {1, 2})

    harness.run(['stop'])

    assert calls == [0, 5, 15]
    assert len(harness.processed_nights) == 1


@pytest.mark.parametrize('start_daytime', [False, True])
def test_runcapture_refused_watchdog_restart(monkeypatch, tmp_path, start_daytime):
    """ The capture process died and the system refuses to start a new one at first: the capture goes on. """

    harness = CaptureHarness(monkeypatch, tmp_path, start_daytime=start_daytime)
    calls = refuseCaptureStarts(monkeypatch, {2})

    # The first wait ends with a dead capture process, the next one with Ctrl+C
    wait = sc.wait
    results = ['capture_died']
    monkeypatch.setattr(sc, 'wait', lambda *args, **kwargs: results.pop() if results else wait(*args, **kwargs))

    harness.run(['stop'])

    # The first start, the refused one 5 s after the death, and the next try
    assert calls == [0, 5, 10]


def test_runcapture_late_start_ends_on_time(monkeypatch, tmp_path):
    """ A capture which started late must still end at the planned time. """

    harness = CaptureHarness(monkeypatch, tmp_path, start_daytime=False)
    refuseCaptureStarts(monkeypatch, {1, 2})

    durations = []
    wait = sc.wait

    def recordDuration(duration, *args, **kwargs):
        durations.append(duration)
        return wait(duration, *args, **kwargs)

    monkeypatch.setattr(sc, 'wait', recordDuration)

    harness.script = ['stop']
    with pytest.raises(SystemExit):
        sc.runCapture(harness.config, duration=3600, upload_manager=harness.upload_manager,
            daytime_mode=harness.daytime_mode, camera_mode_switch_trigger=harness.trigger,
            session_cut=harness.session_cut, session_cut_time=harness.session_cut_time)

    # 15 s were lost
    assert durations == [3585]


def test_runcapture_missed_and_stale_splits(monkeypatch, tmp_path):
    """ A split from before the capture started is not handled, and several splits arriving at once are
        handled once (the timelapse covers all frames up to the latest split). """

    h = CaptureHarness(monkeypatch, tmp_path, start_daytime=True, initial_cuts=5)
    h.run(['cut3', 'cut', 'stop'])

    assert h.timelapse_cutoffs == [cutTime(h, 3), cutTime(h, 4)]


def test_runcapture_start_in_day_then_polar_night(monkeypatch, tmp_path):
    """ Started during the day (no night directory yet), the night starts and becomes a polar night. """

    h = CaptureHarness(monkeypatch, tmp_path, start_daytime=True)
    h.run(['night', 'cut', 'stop'])

    # Night processed on the split and on stop, the daytime part ended without processing (no split)
    assert len(h.processed_nights) == 2
    assert h.timelapse_cutoffs == [cutTime(h, 1), None]


### REPROCESSING OF UNFINISHED NIGHTS ###

class UnfinishedNights(object):
    """ Puts nights which were interrupted into the data directory of a capture harness, and records which nights are
        processed. Every night directory gets an FF file as soon as it is captured, so the one in use could be taken
        for an unfinished one. """

    def __init__(self, monkeypatch, harness, names):
        """ Set up the unfinished nights.

        Arguments:
            monkeypatch: [MonkeyPatch] pytest fixture.
            harness: [CaptureHarness] Harness which runs the capture.
            names: [list of str] Start times of the nights, as in the directory names.
        """

        self.config = harness.config
        self.captured_path = os.path.join(harness.config.data_dir, harness.config.captured_dir)
        self.names = [harness.config.stationID + '_' + name for name in names]

        for name in self.names:
            os.makedirs(os.path.join(self.captured_path, name))
        self.addFFs()

        # Time left until the night or the day (s), None if there is no change ahead (polar day or night)
        self.time_left = 8*3600

        # Called with the name of a night when it is processed
        self.on_process = None

        # Names of the processed nights, 'new' for the ones captured by the harness, 'end' when the capture is stopped
        self.order = []

        # Names of the nights which were processed without changing the platepar of the station
        self.platepar_kept = []

        harness_process, harness_wait = sc.processNight, sc.wait

        def processNight(night_data_dir, config, **kwargs):
            name = os.path.basename(night_data_dir)
            self.order.append(name if name in self.names else 'new')
            if kwargs.pop('keep_station_platepar', False):
                self.platepar_kept.append(name)
            if self.on_process is not None:
                self.on_process(name)
            result = harness_process(night_data_dir, config, **kwargs)
            rp.updateProcessingStatus(config, night_data_dir, archiving='completed')
            return result

        def wait(*args, **kwargs):
            self.addFFs()
            return harness_wait(*args, **kwargs)

        def stopCapture(process):
            self.order.append('end')
            return harness_stop(process)

        def modeAt(config, when_utc):
            next_change = None if self.time_left is None else when_utc + timedelta(seconds=self.time_left)
            return harness.daytime_mode.value, next_change, None

        monkeypatch.setattr(sc, 'processNight', processNight)
        monkeypatch.setattr(sc, 'wait', wait)
        monkeypatch.setattr(sc, 'captureModeAt', modeAt)
        harness_stop = sc.BufferedCapture.stopCapture
        monkeypatch.setattr(sc.BufferedCapture, 'stopCapture', stopCapture)

    def addFFs(self):
        """ Put an FF file into every night directory. """

        for name in os.listdir(self.captured_path):
            open(os.path.join(self.captured_path, name, 'FF_{:s}_1.fits'.format(self.config.stationID)), 'a').close()

    def unfinished(self):
        """ Find the nights which still have to be reprocessed.

        Return:
            [list of str] Names of the nights which were set up and not finished, and not tried either.
        """

        return [name for name in self.names
            if rp.nightProcessingState(self.config, os.path.join(self.captured_path, name)).state == 'incomplete'
            and sc.getReprocessAttempts(self.config, os.path.join(self.captured_path, name)) == 0]


NIGHTS = ['20261001_000000_000000', '20261002_000000_000000']


def test_reprocess_restart_at_night(monkeypatch, tmp_path):
    """ Continuous mode started at night: the capture starts at once. The unfinished nights are reprocessed by day,
        after the night which just ended, while the daytime capture runs. """

    h = CaptureHarness(monkeypatch, tmp_path, start_daytime=False)
    nights = UnfinishedNights(monkeypatch, h, NIGHTS)

    sc.reprocessBeforeCapture(h.config, h.upload_manager, True)
    assert nights.order == []

    h.run(['day', 'stop'])

    assert nights.order == ['new'] + nights.names + ['end']
    assert nights.unfinished() == []

    # They don't replace the calibration of the night which just ended
    assert nights.platepar_kept == nights.names

    # Their archives are uploaded
    for name in nights.names:
        assert name + '_detected.tar.bz2' in h.upload_manager.files


def test_reprocess_start_by_day(monkeypatch, tmp_path):
    """ Continuous mode started by day: the unfinished nights are reprocessed at once, but no other one is begun after
        nightfall, or shortly before it. The rest is found after the next night. """

    h = CaptureHarness(monkeypatch, tmp_path, start_daytime=True)
    nights = UnfinishedNights(monkeypatch, h, NIGHTS)

    # The night is close
    nights.time_left = 1800
    sc.reprocessBeforeCapture(h.config, h.upload_manager, True)
    assert nights.order == []

    # The night falls during the first one
    nights.time_left = 8*3600
    nights.on_process = lambda name: setattr(h.daytime_mode, 'value', False)
    sc.reprocessBeforeCapture(h.config, h.upload_manager, True)
    assert nights.order == nights.names[:1]
    assert nights.unfinished() == nights.names[1:]

    # No newer night was processed yet, so its calibration is the one of the station
    assert nights.platepar_kept == []

    nights.on_process = None
    h.run(['day', 'stop'])
    assert nights.order == [nights.names[0], 'new', nights.names[1], 'end']


def test_reprocess_nightfall(monkeypatch, tmp_path):
    """ The night falls while an unfinished night is reprocessed: the new night is captured first, and the next
        unfinished one waits for the next day. """

    h = CaptureHarness(monkeypatch, tmp_path, start_daytime=False)
    nights = UnfinishedNights(monkeypatch, h, NIGHTS)

    def nightfall(name):
        if name == nights.names[0]:
            h.daytime_mode.value = False

    nights.on_process = nightfall
    h.run(['day', 'day', 'stop'])

    assert nights.order == ['new', nights.names[0], 'new', nights.names[1], 'end']
    assert h.compressors == 2


def test_reprocess_polar_night(monkeypatch, tmp_path):
    """ Polar night: no day for weeks, so one unfinished night is reprocessed after every split, while the next night
        is compressed. The night in use is never reprocessed. """

    h = CaptureHarness(monkeypatch, tmp_path, start_daytime=False)
    nights = UnfinishedNights(monkeypatch, h, NIGHTS)
    nights.time_left = None

    # The next night is compressed whenever one is processed
    nights.on_process = lambda name: nights.addFFs() or running.append(h.compressors - h.compressor_stops)
    running = []

    h.run(['cut', 'cut', 'cut', 'stop'])

    assert nights.order == ['new', nights.names[0], 'new', nights.names[1], 'new', 'end', 'new']
    assert running[:-1] == [1]*5


def test_reprocess_polar_night_sunrise(monkeypatch, tmp_path):
    """ Sunrise while the split night is processed: the night which was started at the split is ended first. """

    h = CaptureHarness(monkeypatch, tmp_path, start_daytime=False)
    nights = UnfinishedNights(monkeypatch, h, NIGHTS)
    nights.on_process = lambda name: setattr(h.daytime_mode, 'value', True)

    h.run(['cut', 'stop'])

    assert nights.order == ['new', 'new'] + nights.names + ['end']


def test_reprocess_polar_day(monkeypatch, tmp_path):
    """ Polar day: no night for weeks. A night whose reprocessing fails is tried again after the daily splits, up to
        the largest number of attempts, and does not hold up the other one. """

    h = CaptureHarness(monkeypatch, tmp_path, start_daytime=True)
    nights = UnfinishedNights(monkeypatch, h, NIGHTS)
    nights.time_left = None

    def fail(name):
        if name == nights.names[0]:
            raise RuntimeError("Processing failed")

    nights.on_process = fail
    h.run(['cut']*5 + ['stop'])

    assert h.config.auto_reprocess_max_attempts == 3
    assert nights.order == nights.names + [nights.names[0]]*2 + ['end']


def test_reprocess_reboot(monkeypatch, tmp_path):
    """ With a reboot after the processing, the unfinished nights do not delay it. They are reprocessed at the start
        after it. """

    h = CaptureHarness(monkeypatch, tmp_path, start_daytime=False)
    nights = UnfinishedNights(monkeypatch, h, NIGHTS)
    h.config.reboot_after_processing = True

    h.script = ['day']
    sc.runCapture(h.config, upload_manager=h.upload_manager, daytime_mode=h.daytime_mode,
        camera_mode_switch_trigger=h.trigger, session_cut=h.session_cut, session_cut_time=h.session_cut_time)
    sc.stopPendingCapture()

    assert nights.order == ['new', 'end']
    assert nights.unfinished() == nights.names

    # If it is night again after the reboot, the capture starts first
    h.daytime_mode.value = False
    sc.reprocessBeforeCapture(h.config, h.upload_manager, True)
    assert nights.order == ['new', 'end']

    h.daytime_mode.value = True
    sc.reprocessBeforeCapture(h.config, h.upload_manager, True)
    assert nights.order == ['new', 'end'] + nights.names

    # Nothing is left to do at the next start
    sc.reprocessBeforeCapture(h.config, h.upload_manager, True)
    assert nights.order == ['new', 'end'] + nights.names


@pytest.mark.parametrize('stopped_at', [0, 1])
def test_reprocess_stop(monkeypatch, tmp_path, stopped_at):
    """ Capture stopped (Ctrl+C) while the night, or the first unfinished one, is processed: no other one is begun, the
        daytime capture ends, and the nights are found at the next start. """

    h = CaptureHarness(monkeypatch, tmp_path, start_daytime=False)
    nights = UnfinishedNights(monkeypatch, h, NIGHTS)

    def stop(name):
        if len(nights.order) == stopped_at + 1:
            sc.STOP_CAPTURE = True

    nights.on_process = stop
    h.run(['day'])

    assert nights.order == ['new'] + nights.names[:stopped_at] + ['end']
    assert nights.unfinished() == nights.names[stopped_at:]


def test_reprocess_failure_keeps_capture(monkeypatch, tmp_path):
    """ An error in the search for unfinished nights must not end the capture, and the option turns it off. """

    h = CaptureHarness(monkeypatch, tmp_path, start_daytime=False)
    nights = UnfinishedNights(monkeypatch, h, NIGHTS)

    def broken(*args):
        raise OSError("Disk error")

    monkeypatch.setattr(sc, 'nightProcessingState', broken)
    h.run(['day', 'night', 'day', 'stop'])
    assert nights.order == ['new', 'new', 'end']

    # Turned off in the config
    monkeypatch.undo()
    h = CaptureHarness(monkeypatch, tmp_path/'off', start_daytime=False)
    nights = UnfinishedNights(monkeypatch, h, NIGHTS)
    h.config.auto_reprocess = False
    h.run(['day', 'stop'])
    assert nights.order == ['new', 'end']


@pytest.mark.parametrize('start_time, expected', [(True, 0), (datetime(2026, 10, 10, 23, 0), 2)])
def test_reprocess_standard_mode(monkeypatch, tmp_path, start_time, expected):
    """ Guard: the standard mode reprocesses before the capture as before, if the capture should not be running. """

    h = CaptureHarness(monkeypatch, tmp_path, start_daytime=False)
    nights = UnfinishedNights(monkeypatch, h, NIGHTS)
    h.config.continuous_capture = False
    monkeypatch.setattr(sc, 'captureDuration', lambda *args, **kwargs: (start_time, 36000))

    sc.reprocessBeforeCapture(h.config, h.upload_manager, start_time)

    assert nights.order == nights.names[:expected]


### TIMELAPSES FROM FRAMES ###

def makeFrame(frames_dir, station, t, daytime):
    """ Create an empty frame file named and placed like RawFrameSave does. """

    d = os.path.join(frames_dir, t.strftime("%Y/%Y%m%d-%j/%Y%m%d-%j_%H"))
    if not os.path.isdir(d):
        os.makedirs(d)

    name = "{}_{}_{:03d}_{}.jpg".format(station, t.strftime("%Y%m%d_%H%M%S"), 0, 'd' if daytime else 'n')
    path = os.path.join(d, name)
    open(path, 'w').close()
    return path


@pytest.fixture
def frames_env(monkeypatch, tmp_path):
    """ Config with a frames directory and a mocked video encoder which records the frame blocks, writes
        dummy video files and deletes the used frames (frame_cleanup = delete). """

    config = cr.parse(REPO_CONFIG)
    config.data_dir = str(tmp_path)
    config.frame_cleanup = 'delete'
    config.stationID = 'AQ000A'
    config.latitude, config.longitude, config.elevation = SITES['AQ000A_ArrivalHeights']
    config.continuous_capture = True

    frames_dir = os.path.join(config.data_dir, config.frame_dir)
    os.makedirs(frames_dir)

    blocks = []

    def fakeEncode(image_files, frames_root, video_path, fps=30, base_crf=25, cleanup_mode='none',
            compression='bz2', use_color=True):

        blocks.append([gt._timestampFromName(f) for f in image_files])
        modes = set(gt._modeFromName(f) for f in image_files)
        assert len(modes) == 1, "Mixed day/night frames in one timelapse"

        json_path = video_path.replace('.mp4', '.json')
        for p in (video_path, json_path):
            with open(p, 'w') as f:
                f.write('x')

        if cleanup_mode == 'delete':
            for f in image_files:
                os.remove(f)

        return video_path, json_path

    monkeypatch.setattr(gt, 'generateTimelapseFromFrames', fakeEncode)

    return config, frames_dir, blocks


def test_polar_day_daily_timelapses(frames_env):
    """ Frames every 10 minutes for three polar days, a split every day: one timelapse per day with the frames
        up to the split, later frames are left for the next one. """

    config, frames_dir, blocks = frames_env

    start = datetime(2026, 10, 10, 12, 50)
    t = start
    while t < start + timedelta(days=3):
        makeFrame(frames_dir, 'AQ000A', t, True)
        t += timedelta(minutes=10)

    cut1 = start + timedelta(days=1)
    archives = rp.processFramesFiles(config, cutoff_utc=cut1)

    assert len(blocks) == 1
    assert blocks[0][0] == start and blocks[0][-1] < cut1
    assert len(archives) == 1 and archives[0].endswith('_frames_timelapse.tar')
    assert os.path.isfile(archives[0])

    archives = rp.processFramesFiles(config, cutoff_utc=cut1 + timedelta(days=1))
    assert len(blocks) == 2
    assert blocks[1][0] >= cut1 and blocks[1][-1] < cut1 + timedelta(days=1)
    assert len(archives) == 1


def test_polar_day_backlog(frames_env):
    """ A station which has not uploaded for 8 days (e.g. AQ000A after the update): the first split makes
        one timelapse per UTC day, none longer than 24 hours. """

    config, frames_dir, blocks = frames_env

    start = datetime(2026, 10, 5, 3, 41)
    t = start
    made = 0
    while t < datetime(2026, 10, 13, 13, 10):
        makeFrame(frames_dir, 'AQ000A', t, True)
        made += 1
        t += timedelta(minutes=10)

    cutoff = datetime(2026, 10, 13, 12, 52)
    rp.processFramesFiles(config, cutoff_utc=cutoff)

    assert len(blocks) >= 8
    for b in blocks:
        assert b[-1] - b[0] < timedelta(days=1)
        assert b[-1] < cutoff

    # All frames before the cutoff were used, the ones after (13:01) were left for the next split
    used = sum(len(b) for b in blocks)
    left = sum(1 for _, _, f in os.walk(frames_dir) for x in f if x.endswith('.jpg'))
    assert left == 1 and used + left == made


### WHOLE YEAR AT ARRIVAL HEIGHTS ###

def test_aq000a_full_year_frames(frames_env, monkeypatch):
    """ Simulate AQ000A in continuous mode through a whole year: frames are saved every 30 minutes with the
        day/night suffix of the current mode, and timelapses are made the way runCapture does it - at the
        end of every night, and at every daily split during polar day/night. Every frame must end up in
        exactly one timelapse, timelapses never mix day and night frames and are never longer than 24 h,
        and no frame waits more than ~25 hours to be uploaded. """

    config, frames_dir, blocks = frames_env

    clock = Clock(YEAR_START)
    monkeypatch.setattr(rp, 'lastNightToDaySwitch', lambda cfg: lastNightToDaySwitch(cfg, clock.t))

    daytime_mode = multiprocessing.Value(ctypes.c_bool, False, lock=False)
    trigger = multiprocessing.Value(ctypes.c_bool, False, lock=False)
    session_cut = multiprocessing.Value(ctypes.c_int, 0, lock=False)
    session_cut_time = multiprocessing.Value(ctypes.c_double, 0.0, lock=False)

    state = {}
    next_switcher = YEAR_START
    next_frame = YEAR_START
    frames_made = 0
    prev_mode = None
    handled_cut = 0
    processing_delay = timedelta(minutes=10)
    pending = []        # (time to process, cutoff)

    while clock.t < YEAR_END:

        # Next thing to happen
        t_next = min([next_switcher, next_frame] + [p[0] for p in pending])
        clock.t = t_next

        if clock.t >= next_switcher:
            wait = switcherStep(config, state, daytime_mode, trigger, session_cut=session_cut,
                session_cut_time=session_cut_time, now_func=clock.now, sleep_func=lambda s: None)
            next_switcher = clock.t + timedelta(seconds=wait)

            # Night -> day: the night is processed, timelapse up to the end of the night
            if (prev_mode is False) and daytime_mode.value:
                pending.append((clock.t + processing_delay, None))

            # Daily split during polar day/night
            if session_cut.value != handled_cut:
                handled_cut = session_cut.value
                cut = datetime(1970, 1, 1) + timedelta(seconds=session_cut_time.value)
                pending.append((clock.t + processing_delay, cut))

            prev_mode = daytime_mode.value

        if clock.t >= next_frame:
            makeFrame(frames_dir, 'AQ000A', clock.t, daytime_mode.value)
            frames_made += 1
            next_frame = clock.t + timedelta(minutes=30)

        for p in [p for p in pending if p[0] <= clock.t]:
            pending.remove(p)
            n_before = len(blocks)
            rp.processFramesFiles(config, cutoff_utc=p[1])

            # Upload latency: the oldest frame in the new timelapses was captured at most ~25 h ago
            for b in blocks[n_before:]:
                assert clock.t - b[0] <= timedelta(hours=25, minutes=30), \
                    "Frames from {} uploaded only at {}".format(b[0], clock.t)

    # Every frame in exactly one timelapse, except the ones captured after the last processing
    timestamps = [t for b in blocks for t in b]
    assert len(timestamps) == len(set(timestamps))
    left = sum(1 for _, _, f in os.walk(frames_dir) for x in f if x.endswith('.jpg'))
    assert len(timestamps) + left == frames_made
    assert left <= 50

    # No timelapse longer than 24 hours
    for b in blocks:
        assert b[-1] - b[0] < timedelta(days=1)

    # Daytime timelapses were made all through the polar day (Oct - Dec)
    months = set(b[0].month for b in blocks)
    assert {1, 2, 6, 10, 11, 12} <= months


def test_switcher_thread_runs_now_at_aq000a():
    """ Smoke test: the real switcher thread with the real clock at Arrival Heights. Check the mode it sets
        against the Sun now, and that it stops cleanly. """

    import threading
    from RMS.CaptureModeSwitcher import captureModeSwitcher

    config = siteConfig('AQ000A_ArrivalHeights', switch_camera_modes=False)
    daytime_mode = multiprocessing.Value(ctypes.c_bool, False, lock=False)
    trigger = multiprocessing.Value(ctypes.c_bool, False, lock=False)
    session_cut = multiprocessing.Value(ctypes.c_int, 0, lock=False)
    session_cut_time = multiprocessing.Value(ctypes.c_double, 0.0, lock=False)
    stop_event = threading.Event()

    thread = threading.Thread(target=captureModeSwitcher, args=(config, daytime_mode, trigger, stop_event),
        kwargs={'session_cut': session_cut, 'session_cut_time': session_cut_time})
    thread.daemon = True
    thread.start()

    import time
    time.sleep(2)
    assert thread.is_alive()
    assert daytime_mode.value == sunIsUp(config, RmsDateTime.utcnow())
    assert session_cut.value == 0

    stop_event.set()
    thread.join(timeout=5)
    assert not thread.is_alive()


def test_delete_old_observations_keeps_paths(monkeypatch, tmp_path):
    """ The disk cleanup deletes everything it can except the kept night directories and archives, and
        stops instead of waiting for more space when only kept objects are left. """

    import RMS.DeleteOldObservations as dob

    config = cr.parse(REPO_CONFIG)
    config.data_dir = str(tmp_path)
    config.quota_management_enabled = False

    captured = os.path.join(str(tmp_path), config.captured_dir)
    archived = os.path.join(str(tmp_path), config.archived_dir)

    # Two nights, each with a captured and an archived directory and an archive file
    nights = ['{:s}_2026101{:d}_000000_000000'.format(config.stationID, i) for i in (1, 2)]
    for night in nights:
        os.makedirs(os.path.join(captured, night))
        os.makedirs(os.path.join(archived, night))
        open(os.path.join(archived, night + '_detected.tar.bz2'), 'w').close()

    # Never enough space, so everything that can be deleted is
    monkeypatch.setattr(dob, 'availableSpace', lambda path: 0)
    monkeypatch.setattr(dob.time, 'sleep', lambda t: None)

    keep_paths = [os.path.join(captured, nights[1]), os.path.join(archived, nights[1]),
        os.path.join(archived, nights[1] + '_detected.tar.bz2'), None]

    space_ok = dob.deleteOldObservations(config.data_dir, config.captured_dir, config.archived_dir, config,
        duration=3600, keep_paths=keep_paths)

    assert not space_ok
    assert sorted(os.listdir(captured)) == [nights[1]]
    assert sorted(os.listdir(archived)) == sorted([nights[1], nights[1] + '_detected.tar.bz2'])


def test_retention_keeps_paths(monkeypatch, tmp_path):
    """ The count-based retention runs before the space check and must not delete the kept night either,
        e.g. an older split night which failed to process, kept to be reprocessed on the next startup. """

    import RMS.DeleteOldObservations as dob

    config = cr.parse(REPO_CONFIG)
    config.data_dir = str(tmp_path)
    config.quota_management_enabled = False
    config.arch_dirs_to_keep = 1
    config.capt_dirs_to_keep = 1
    config.bz2_files_to_keep = 1

    captured = os.path.join(str(tmp_path), config.captured_dir)
    archived = os.path.join(str(tmp_path), config.archived_dir)

    # Three nights, the middle one is kept
    nights = ['{:s}_2026101{:d}_000000_000000'.format(config.stationID, i) for i in (0, 1, 2)]
    for night in nights:
        os.makedirs(os.path.join(captured, night))
        os.makedirs(os.path.join(archived, night))
        open(os.path.join(archived, night + '_detected.tar.bz2'), 'w').close()

    # Plenty of space, so only the retention deletes anything
    monkeypatch.setattr(dob, 'availableSpace', lambda path: 1e15)

    keep_paths = [os.path.join(captured, nights[1]), os.path.join(archived, nights[1]),
        os.path.join(archived, nights[1] + '_detected.tar.bz2')]

    assert dob.deleteOldObservations(config.data_dir, config.captured_dir, config.archived_dir, config,
        duration=3600, keep_paths=keep_paths)

    # The newest night is within the counts to keep, the kept one is on top of them, the oldest is deleted
    assert sorted(os.listdir(captured)) == nights[1:]
    assert sorted(os.listdir(archived)) == sorted(nights[1:] + [n + '_detected.tar.bz2' for n in nights[1:]])
