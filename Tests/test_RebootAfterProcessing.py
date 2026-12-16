""" Tests of the reboot after the night processing in continuous capture mode.

    The reboot waits, for up to 4 hours, while an upload is in progress or the reboot lock file exists. The
    daytime capture used to be stopped before that wait, so the station captured nothing in daylight for as
    long as the reboot was delayed. The capture now keeps running until right before the reboot command, and is
    stopped earlier only when the night starts during the wait (there is no compressor for its frames), or when
    no reboot happens, before the capture is started again. Ctrl+C during the wait ends it within a second,
    without a reboot (the loop used to go on for up to 4 hours, with the daytime capture running). The tests run
    the reboot loop on stand-ins for the clock, the capture, the upload manager, the reboot lock file, Ctrl+C and
    the reboot command.
"""

from __future__ import print_function, division, absolute_import

import os
import json
import ctypes
import logging
import threading
import multiprocessing
from datetime import datetime, timedelta

import pytest

import RMS.StartCapture as sc
from RMS.Formats.ObservationSummary import OBSERVATION_SUMMARY_NAME_JSON, OBSERVATION_SUMMARY_WORKING_NAME_JSON
from RMS.Misc import getRMSStyleFileName
from Tests.test_PolarCapture import CaptureHarness


# StartCapture creates its logger only when run as a script
if not hasattr(sc, 'log'):
    sc.log = logging.getLogger("rmslogger")


class StationStandIn(object):
    """ Clock, capture, upload manager, reboot lock file, Ctrl+C and reboot command of a station waiting to
        reboot. The clock counts minutes from the start of the wait and only moves when the loop sleeps. The
        upload and the lock file end, the night starts and Ctrl+C is pressed, at given minutes.

    Arguments:
        config: [Config] Configuration object, its data directory holds the reboot lock file.

    Keyword arguments:
        upload_until: [float] Minute until which an upload is in progress. 0 by default.
        lock_until: [float] Minute until which the reboot lock file exists. 0 by default.
        dusk_at: [float] Minute at which the capture mode switcher turns to night mode, None for never. None
            by default.
        reboot_status: [int] Wait status the reboot command returns. 0 (accepted) by default.
        ctrl_c_at: [float] Minute at which Ctrl+C is pressed (STOP_CAPTURE is set), None for never. None by
            default.
    """

    def __init__(self, config, upload_until=0, lock_until=0, dusk_at=None, reboot_status=0, ctrl_c_at=None):

        self.config = config
        self.upload_until = upload_until
        self.lock_until = lock_until
        self.dusk_at = dusk_at
        self.reboot_status = reboot_status
        self.ctrl_c_at = ctrl_c_at

        # The clock is kept in seconds, so that the minutes of many short sleeps add up exactly
        self.seconds = 0.0
        self.minute = 0.0

        # What happened and when: (minute, event)
        self.events = []

        # Upload manager with an upload in progress
        self.upload_manager = type('UploadManagerStandIn', (object,), {})()
        self.upload_manager.upload_in_progress = threading.Event()

        # Day/night flag of the capture mode switcher
        self.daytime_mode = multiprocessing.Value(ctypes.c_bool, True, lock=False)

        self.lock_file_path = os.path.join(config.data_dir, config.reboot_lock_file)

        self.update()


    def update(self):
        """ Set the upload, the lock file, the day/night flag and Ctrl+C for the current minute. """

        if self.minute < self.upload_until:
            self.upload_manager.upload_in_progress.set()
        else:
            self.upload_manager.upload_in_progress.clear()

        if self.minute < self.lock_until:
            open(self.lock_file_path, 'w').close()
        elif os.path.exists(self.lock_file_path):
            os.remove(self.lock_file_path)

        if (self.dusk_at is not None) and (self.minute >= self.dusk_at):
            self.daytime_mode.value = False

        # Ctrl+C runs the SIGINT handler of StartCapture
        if (self.ctrl_c_at is not None) and (self.minute >= self.ctrl_c_at) and (not sc.STOP_CAPTURE):
            sc.breakHandler(None, None)


    def sleep(self, seconds):
        """ Stand-in for time.sleep: move the clock. """

        self.seconds += seconds
        self.minute = self.seconds/60.0
        self.update()


    def system(self, command):
        """ Stand-in for os.system: record the reboot command. """

        self.events.append((self.minute, 'reboot command'))

        return self.reboot_status


    def stopCapture(self):
        """ Stand-in for BufferedCapture.stopCapture: record the stop. """

        self.events.append((self.minute, 'capture stopped'))

        return 7



@pytest.fixture
def station(monkeypatch, tmp_path):
    """ Make a station stand-in with a daytime capture left running for the reboot, and patch it into
        StartCapture. Call the returned function with the StationStandIn keyword arguments.
    """

    def make(**kwargs):

        config = type('ConfigStandIn', (object,), {})()
        config.data_dir = str(tmp_path)
        config.reboot_lock_file = '.reboot_lock'
        config.continuous_capture = True

        st = StationStandIn(config, **kwargs)

        # Clock and reboot command
        monkeypatch.setattr(sc, 'time', type('TimeStandIn', (object,), {'sleep': staticmethod(st.sleep)}))
        monkeypatch.setattr(sc.os, 'system', st.system)

        # The observation summary of the night is not under test here
        monkeypatch.setattr(sc, 'getObservationSummaryDict', lambda *a, **k: {})
        monkeypatch.setattr(sc, 'addObsParam', lambda *a, **k: None)

        # Ctrl+C not pressed yet
        monkeypatch.setattr(sc, 'STOP_CAPTURE', False)

        # Daytime capture left running by runCapture
        night_dir = tmp_path/'night'
        night_dir.mkdir()
        monkeypatch.setattr(sc, 'REBOOT_PENDING_CAPTURE', (st, str(night_dir)))

        return st

    return make


def runRebootLoop(st, start_time=True):
    """ Run tryRebootAfterProcessing on the station stand-in. """

    sc.tryRebootAfterProcessing(st.config, st.upload_manager, start_time, daytime_mode=st.daytime_mode)


def testCaptureRunsUntilTheRebootCommand(station):
    """ An upload and then the reboot lock file delay the reboot by two hours: the capture keeps running all
        that time and is stopped right before the reboot command, once. """

    st = station(upload_until=90, lock_until=120)
    runRebootLoop(st)

    # The first try is 30 s after the processing, then one try a minute
    assert st.events == [(120.5, 'capture stopped'), (120.5, 'reboot command')]
    assert sc.REBOOT_PENDING_CAPTURE is None


def testCaptureStoppedAtDuskDuringTheWait(station):
    """ The night starts while the reboot waits for an upload: the daytime capture is stopped then (there is
        no compressor for night frames), and the reboot later goes ahead without stopping it again. """

    st = station(upload_until=200, dusk_at=60)
    runRebootLoop(st)

    assert st.events == [(60.5, 'capture stopped'), (200.5, 'reboot command')]


def testCaptureStoppedWhenTheRetriesRunOut(station):
    """ The upload never ends in the 4 hours of retries: there is no reboot, and the capture is stopped before
        returning, so the main loop does not start a second capture next to it. """

    st = station(upload_until=10000)
    runRebootLoop(st)

    assert st.events == [(240.5, 'capture stopped')]
    assert sc.REBOOT_PENDING_CAPTURE is None


def testCaptureStoppedOnceWhenTheRebootCommandFails(station):
    """ The reboot command fails: the capture was stopped right before it, and is not stopped again before the
        capture resumes. """

    st = station(upload_until=5, reboot_status=1 << 8)
    runRebootLoop(st)

    assert st.events == [(5.5, 'capture stopped'), (5.5, 'reboot command')]


def testCtrlCEndsTheWait(station):
    """ Ctrl+C while the reboot waits for an upload: the wait ends within a second, the capture is stopped and
        the computer is not rebooted. """

    st = station(upload_until=10000, ctrl_c_at=90.2)
    runRebootLoop(st)

    assert len(st.events) == 1
    minute, event = st.events[0]
    assert event == 'capture stopped'
    assert 90.2 <= minute <= 90.2 + 1/60.0
    assert sc.REBOOT_PENDING_CAPTURE is None


def testCtrlCBeforeTheFirstTryDoesNotReboot(station):
    """ Ctrl+C in the 30 s before the first try, with nothing delaying the reboot: no reboot. """

    st = station(ctrl_c_at=0.25)
    runRebootLoop(st)

    assert st.events == [(0.25, 'capture stopped')]


def testCtrlCWhileStoppingTheCaptureDoesNotReboot(station):
    """ Ctrl+C while the capture is being stopped right before the reboot (stopping it can take a minute): no
        reboot. """

    st = station()

    # Ctrl+C arrives during the stop of the capture
    stop = st.stopCapture
    def stopCaptureWithCtrlC():
        sc.breakHandler(None, None)
        return stop()
    st.stopCapture = stopCaptureWithCtrlC

    runRebootLoop(st)

    assert [event for _, event in st.events] == ['capture stopped']


def testCtrlCInStandardMode(station, monkeypatch):
    """ Ctrl+C while the reboot waits in standard mode (no capture left running): the wait ends within a second,
        without a reboot, long before the capture start. """

    st = station(upload_until=10000, ctrl_c_at=30.0)
    st.config.continuous_capture = False
    monkeypatch.setattr(sc, 'REBOOT_PENDING_CAPTURE', None)

    # The capture starts 3 hours into the wait
    start = datetime(2026, 11, 30, 21, 0)
    clock = type('RmsDateTimeStandIn', (object,), {
        'utcnow': staticmethod(lambda: start + timedelta(minutes=st.minute - 180))})
    monkeypatch.setattr(sc, 'RmsDateTime', clock)

    runRebootLoop(st, start_time=start)

    assert st.events == []
    assert 30.0 <= st.minute <= 30.0 + 1/60.0


def testStandardModeStopsTryingAtTheCaptureStart(station, monkeypatch):
    """ Guard: in standard mode (no capture left running) the reboot tries still end when the capture should
        start. """

    st = station(upload_until=10000)
    st.config.continuous_capture = False
    monkeypatch.setattr(sc, 'REBOOT_PENDING_CAPTURE', None)

    # The capture starts 10 minutes into the wait
    start = datetime(2026, 11, 30, 21, 0)
    clock = type('RmsDateTimeStandIn', (object,), {
        'utcnow': staticmethod(lambda: start + timedelta(minutes=st.minute - 10))})
    monkeypatch.setattr(sc, 'RmsDateTime', clock)

    runRebootLoop(st, start_time=start)

    assert st.events == []
    assert st.minute == 10.5


def testDroppedFramesRecordedOnlyBeforeTheNightIsFinalized(monkeypatch, tmp_path):
    """ Stopping the capture records its dropped (and late) frames in the working observation summary of the
        night, but not once the night was finalized: the final summary is archived already, and the write would
        only leave an orphaned working summary behind. """

    class Capture(object):
        late_frames = multiprocessing.Value('i', 4, lock=False)

        def stopCapture(self):
            return 7

    # Night still being processed: the dropped and late frames go into the working summary
    night_dir = str(tmp_path/'night_open')
    os.makedirs(night_dir)
    monkeypatch.setattr(sc, 'REBOOT_PENDING_CAPTURE', (Capture(), night_dir))
    sc.stopPendingCapture()

    with open(getRMSStyleFileName(night_dir, OBSERVATION_SUMMARY_WORKING_NAME_JSON)) as f:
        summary = json.load(f)
        assert summary['dropped_frames'] == '7'
        assert summary['late_frames'] == '4'

    # Finalized night: nothing is written
    night_dir = str(tmp_path/'night_final')
    os.makedirs(night_dir)
    with open(getRMSStyleFileName(night_dir, OBSERVATION_SUMMARY_NAME_JSON), 'w') as f:
        json.dump({'night_data_dir': night_dir}, f)

    monkeypatch.setattr(sc, 'REBOOT_PENDING_CAPTURE', (Capture(), night_dir))
    sc.stopPendingCapture()

    assert not os.path.exists(getRMSStyleFileName(night_dir, OBSERVATION_SUMMARY_WORKING_NAME_JSON))
    assert sc.REBOOT_PENDING_CAPTURE is None


### runCapture ###

class CountingCapture(object):
    """ Stand-in for BufferedCapture counting the stops. """

    instances = []

    def __init__(self, *args, **kwargs):
        self.stops = 0
        self.late_frames = multiprocessing.Value('i', -1, lock=False)
        CountingCapture.instances.append(self)

    def startCapture(self):
        """ Nothing to start. """

    def stopCapture(self):
        self.stops += 1
        return 0

    def is_alive(self):
        return True


@pytest.fixture
def harness(monkeypatch, tmp_path):
    """ Make the runCapture harness of the polar capture tests with a reboot after the processing and a
        capture which counts its stops. Call the returned function with start_daytime. """

    def make(start_daytime):

        h = CaptureHarness(monkeypatch, tmp_path, start_daytime=start_daytime)
        h.config.reboot_after_processing = True

        CountingCapture.instances = []
        monkeypatch.setattr(sc, 'BufferedCapture', CountingCapture)
        monkeypatch.setattr(sc, 'REBOOT_PENDING_CAPTURE', None, raising=False)

        # Record the exit handlers instead of registering them
        h.atexit = []
        monkeypatch.setattr(sc, 'atexit', type('AtexitStandIn', (object,), {'register': staticmethod(h.atexit.append)}),
            raising=False)
        monkeypatch.setattr(sc, '_pending_capture_atexit', False, raising=False)

        return h

    return make


def runCaptureOnce(h, script):
    """ Run runCapture until it returns for the reboot. """

    h.script = list(script)
    sc.runCapture(h.config, upload_manager=h.upload_manager, daytime_mode=h.daytime_mode,
        camera_mode_switch_trigger=h.trigger, session_cut=h.session_cut, session_cut_time=h.session_cut_time)

    assert h.script == []


def testRunCaptureLeavesTheDaytimeCaptureRunning(harness):
    """ After the night is processed at sunrise, runCapture returns for the reboot with the daytime capture
        still running, handed over to the reboot loop, and makes sure it is stopped if the program exits. """

    h = harness(start_daytime=False)
    runCaptureOnce(h, ['day'])

    bc = CountingCapture.instances[0]
    assert len(h.processed_nights) == 1
    assert bc.stops == 0
    assert sc.REBOOT_PENDING_CAPTURE[0] is bc
    assert h.atexit == [sc.stopPendingCapture]


def testRunCaptureStopsTheCaptureAtNight(harness):
    """ Guard: a polar night split ends the night without a sunrise; the capture is in night mode with no
        compressor behind it, so it is stopped before runCapture returns for the reboot. """

    h = harness(start_daytime=False)
    runCaptureOnce(h, ['cut'])

    assert CountingCapture.instances[0].stops == 1
    assert sc.REBOOT_PENDING_CAPTURE is None
