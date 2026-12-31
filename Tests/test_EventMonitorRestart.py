""" Tests that the event monitor process is started again when it dies or hangs (SupervisedEventMonitor): a killed
    monitor and a monitor whose heartbeat stopped are replaced by a new process, the restarts of a monitor which
    keeps dying are capped, a normal stop is never taken for a death, and the monitor keeps its heartbeat current
    while it waits between checks. The monitor processes are stand-ins with a heartbeat, which beat or hang on
    request.
"""

from __future__ import print_function, division, absolute_import

import os
import sys
import signal
import subprocess
import time
import multiprocessing
from types import SimpleNamespace

import pytest


RMS_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
sys.path.insert(0, RMS_ROOT)

from RMS.Misc import AtomicFlag, setParentDeathSignal


# Short restart timings, so the tests stay fast
TEST_CHECK_INTERVAL_S = 0.1
TEST_BACKOFF_S = 0.2

# Heartbeat age (s) after which a stand-in is taken for hung. The heartbeat counts whole seconds
TEST_STALE_AFTER_S = 6.0

# Longest wait for a process to start, die, hang or be restarted in the tests (s)
TEST_WAIT_S = 30.0


def startMethods():
    """ Start methods of the processes to test: 'fork' and 'forkserver' (the default from Python 3.14). """

    methods = multiprocessing.get_all_start_methods()

    return [m for m in ('fork', 'forkserver') if m in methods]


@pytest.fixture(params=startMethods())
def start_method(request):
    """ Run the test with the given multiprocessing start method, and restore the previous one after it. """

    previous = multiprocessing.get_start_method(allow_none=True)
    multiprocessing.set_start_method(request.param, force=True)

    yield request.param

    multiprocessing.set_start_method(previous, force=True)


@pytest.fixture
def em():
    """ The EventMonitor module (it needs paramiko through the upload code). """

    pytest.importorskip("paramiko")
    import RMS.EventMonitor as em

    return em



class _MonitorStandIn(multiprocessing.Process):
    """ Stand-in for the EventMonitor process: it beats its heartbeat until it is asked to exit, or stops beating
        and ignores the exit request once it is asked to hang.
    """

    def __init__(self, config):
        """
        Arguments:
            config: [Config] Configuration (unused).
        """

        super(_MonitorStandIn, self).__init__()

        self.exit = AtomicFlag()
        self.hang = AtomicFlag()
        self.pause = AtomicFlag()
        self.spawn = AtomicFlag()
        self.heartbeat = multiprocessing.Value('l', int(time.monotonic()), lock=False)
        self.db_conn = None

        # PID of a child process the stand-in starts when it hangs (0 for none)
        self.child_pid = multiprocessing.Value('l', 0, lock=False)
        self.start_child = False


    def run(self):
        """ Beat until the exit, or hang without beating. """

        # Die with the parent like the event monitor (under 'fork' the death signal fires when the thread which
        #   started the process ends)
        setParentDeathSignal()

        while not self.exit.is_set():

            # A hung monitor neither beats nor ends on the exit request, optionally waiting on a child process
            #   (like a video conversion)
            if self.hang.is_set():
                if self.start_child:
                    child = subprocess.Popen(["sleep", "600"])
                    self.child_pid.value = child.pid
                while True:
                    time.sleep(0.05)

            # A paused monitor does not beat until the pause ends (a slow operation)
            if self.pause.is_set():
                time.sleep(0.05)
                continue

            # Start a child process (like a video conversion) and go on beating
            if self.spawn.is_set() and (self.child_pid.value == 0):
                child = subprocess.Popen(["sleep", "600"])
                self.child_pid.value = child.pid

            self.heartbeat.value = int(time.monotonic())
            time.sleep(0.05)


    def stop(self):
        """ Stop the process like EventMonitor.stop(): ask it to exit, then terminate it. """

        self.exit.set()
        self.join(5)
        if self.is_alive():
            self.terminate()
            self.join(5)



class _UnstartedMonitorStandIn(_MonitorStandIn):
    """ Stand-in for an EventMonitor which failed its function test, so start() does not start the process. """

    def start(self):
        """ Do not start the process. """

        return None



class _UnkillableMonitorStandIn(_MonitorStandIn):
    """ Stand-in for a monitor in uninterruptible I/O: terminate() and kill() do nothing while unkillable is
        set (in the parent process, where they are called).
    """

    def __init__(self, config):

        super(_UnkillableMonitorStandIn, self).__init__(config)

        self.unkillable = True


    def terminate(self):
        if not self.unkillable:
            super(_UnkillableMonitorStandIn, self).terminate()


    def kill(self):
        if not self.unkillable:
            super(_UnkillableMonitorStandIn, self).kill()



class _ChildMonitorStandIn(_MonitorStandIn):
    """ Stand-in for a monitor which hangs while it waits on a child process. """

    def __init__(self, config):

        super(_ChildMonitorStandIn, self).__init__(config)

        self.start_child = True



class _SlowStartMonitorStandIn(_MonitorStandIn):
    """ Stand-in for a monitor whose restart takes a while (e.g. opening the database), which counts its stops
        (in the parent process, where they are called). The first monitor starts at once.
    """

    started = 0

    def start(self):
        _SlowStartMonitorStandIn.started += 1
        self.stops = 0
        if _SlowStartMonitorStandIn.started > 1:
            time.sleep(1.0)
        super(_SlowStartMonitorStandIn, self).start()


    def stop(self):
        self.stops += 1
        super(_SlowStartMonitorStandIn, self).stop()



def processGone(pid):
    """ True if the process does not exist or is a zombie. """

    try:
        with open("/proc/{:d}/stat".format(pid)) as f:
            return f.read().rsplit(')', 1)[1].split()[0] == 'Z'
    except (OSError, IOError):
        return True


def waitFor(condition, timeout=TEST_WAIT_S):
    """ Wait until the condition is true (bounded).

    Return:
        [bool] True if the condition became true within the timeout.
    """

    t_end = time.monotonic() + timeout
    while time.monotonic() < t_end:
        if condition():
            return True
        time.sleep(0.05)

    return condition()


def makeSupervisor(em, monitor_class=_MonitorStandIn, **kwargs):
    """ Make a supervised event monitor with stand-in monitor processes and short timings. """

    kwargs.setdefault("check_interval", TEST_CHECK_INTERVAL_S)
    kwargs.setdefault("backoff", TEST_BACKOFF_S)
    kwargs.setdefault("stale_after", TEST_STALE_AFTER_S)

    return em.SupervisedEventMonitor(SimpleNamespace(event_monitor_check_interval=30),
        monitor_class=monitor_class, **kwargs)


def killMonitor(sup):
    """ SIGKILL the running monitor process, like the OOM killer, and wait until it is dead.

    Return:
        [int] PID of the killed process.
    """

    monitor = sup.monitor
    pid = monitor.pid
    os.kill(pid, signal.SIGKILL)
    assert waitFor(lambda: not monitor.is_alive())

    return pid


def waitForRestart(sup, old_pid):
    """ Wait until a new monitor process runs in place of the old one. """

    return waitFor(lambda: (sup.monitor.pid not in (None, old_pid)) and sup.monitor.is_alive())


def stopSupervisor(sup):
    """ Stop the supervised monitor at the end of a test, and kill a process which did not stop. """

    try:
        sup.stop()

    finally:
        if (sup.monitor.pid is not None) and sup.monitor.is_alive():
            sup.monitor.kill()



def testRestartAfterKill(em, start_method):
    """ A killed monitor is restarted, and the restarted process stops normally (under 'fork' it is not killed by
        the end of the watchdog thread which started it).
    """

    sup = makeSupervisor(em)
    sup.start()

    try:
        assert waitFor(lambda: sup.monitor.is_alive())

        old_monitor = sup.monitor
        old_pid = killMonitor(sup)
        assert waitForRestart(sup, old_pid)
        assert sup.monitor is not old_monitor
        assert len(sup.restart_times) == 1
        assert not sup.gave_up

        # The new process keeps its heartbeat current
        assert waitFor(lambda: sup.heartbeatAge() < 1.5)

        # The restarted process stops normally
        new_monitor = sup.monitor
        sup.stop()
        assert not new_monitor.is_alive()
        assert new_monitor.exitcode == 0
        assert not sup.is_alive()
        assert not sup._watchdog.is_alive()

    finally:
        stopSupervisor(sup)


def testRestartAfterHang(em, start_method):
    """ A monitor which is alive but whose heartbeat stopped (hung in network or file I/O) is ended and a new
        monitor is started in its place.
    """

    sup = makeSupervisor(em)
    sup.start()

    try:
        assert waitFor(lambda: sup.monitor.is_alive())

        # A heartbeat younger than the limit is left alone
        time.sleep(TEST_STALE_AFTER_S + 0.5)
        n_restarts = len(sup.restart_times)
        assert n_restarts == 0

        # The monitor hangs: it stops beating and ignores the exit request
        hung_monitor = sup.monitor
        hung_pid = hung_monitor.pid
        hung_monitor.hang.set()

        assert waitForRestart(sup, hung_pid)
        assert len(sup.restart_times) == n_restarts + 1

        # The hung process was ended
        assert waitFor(lambda: not hung_monitor.is_alive())

    finally:
        stopSupervisor(sup)


def testChildProcessesOfHungMonitorAreEnded(em):
    """ The processes a hung monitor started (e.g. a video conversion) are ended with it, so they do not run on
        next to the new monitor.
    """

    if not os.path.isdir("/proc"):
        pytest.skip("needs /proc")

    sup = makeSupervisor(em, monitor_class=_ChildMonitorStandIn)
    sup.start()

    try:
        assert waitFor(lambda: sup.monitor.is_alive())

        hung_monitor = sup.monitor
        hung_monitor.hang.set()
        assert waitFor(lambda: hung_monitor.child_pid.value != 0)
        child_pid = hung_monitor.child_pid.value

        assert waitForRestart(sup, hung_monitor.pid)
        assert waitFor(lambda: processGone(child_pid))

    finally:
        stopSupervisor(sup)
        if hung_monitor.child_pid.value and not processGone(hung_monitor.child_pid.value):
            os.kill(hung_monitor.child_pid.value, signal.SIGKILL)


def testChildProcessesOfDeadMonitorAreEnded(em):
    """ The processes a monitor started are ended also when the monitor itself was killed (they are no longer its
        children then), before the new monitor starts.
    """

    if not os.path.isdir("/proc"):
        pytest.skip("needs /proc")

    sup = makeSupervisor(em)
    sup.start()
    child_pid = 0

    try:
        assert waitFor(lambda: sup.monitor.is_alive())

        # The monitor starts a child and the watchdog notes it
        monitor = sup.monitor
        monitor.spawn.set()
        assert waitFor(lambda: monitor.child_pid.value != 0)
        child_pid = monitor.child_pid.value
        assert waitFor(lambda: child_pid in sup._descendants)

        # The monitor is killed, its child lives on until the watchdog ends it
        old_pid = killMonitor(sup)
        assert waitForRestart(sup, old_pid)
        assert waitFor(lambda: processGone(child_pid))

    finally:
        stopSupervisor(sup)
        if child_pid and not processGone(child_pid):
            os.kill(child_pid, signal.SIGKILL)


def testRecoveredMonitorIsNotRestarted(em):
    """ A monitor which shows life again during the wait before its restart (e.g. a slow file operation which
        finished) is left alone.
    """

    sup = makeSupervisor(em, backoff=3.0)
    sup.start()

    try:
        assert waitFor(lambda: sup.monitor.is_alive())
        monitor = sup.monitor

        # No beats until the monitor is taken for hung, then the beats resume during the wait before the restart
        monitor.pause.set()
        assert waitFor(lambda: sup.heartbeatAge() > TEST_STALE_AFTER_S + 0.3)
        monitor.pause.clear()

        time.sleep(3.0 + 10*TEST_CHECK_INTERVAL_S)
        assert sup.monitor is monitor
        assert monitor.is_alive()
        assert len(sup.restart_times) == 0

    finally:
        stopSupervisor(sup)


def testNoNewMonitorWhileOldLives(em):
    """ A hung monitor which can not be ended (uninterruptible I/O) is not replaced while it lives, so two
        monitors never work on the same database; once it can be ended, the new monitor is started.
    """

    sup = makeSupervisor(em, monitor_class=_UnkillableMonitorStandIn)
    sup.start()
    hung_monitor = sup.monitor

    try:
        assert waitFor(lambda: sup.monitor.is_alive())

        hung_monitor.hang.set()
        assert waitFor(lambda: sup._unended_pid == hung_monitor.pid)

        # No new monitor while the old one lives, and no restart counted
        time.sleep(10*TEST_CHECK_INTERVAL_S + TEST_BACKOFF_S)
        assert sup.monitor is hung_monitor
        assert hung_monitor.is_alive()
        assert len(sup.restart_times) == 0

        # Once the old process can be ended, it is ended and replaced
        hung_monitor.unkillable = False
        assert waitForRestart(sup, hung_monitor.pid)
        assert not hung_monitor.is_alive()
        assert len(sup.restart_times) == 1

    finally:
        hung_monitor.unkillable = False
        stopSupervisor(sup)
        if hung_monitor.is_alive():
            hung_monitor.kill()


def testRestartsAreCapped(em):
    """ A monitor which keeps dying is restarted at most max_restarts times within the window, then left dead,
        and stop() still works.
    """

    sup = makeSupervisor(em, max_restarts=2, restart_window=3600)
    sup.start()

    try:
        assert waitFor(lambda: sup.monitor.is_alive())

        # Two deaths are restarted
        for _ in range(2):
            old_pid = killMonitor(sup)
            assert waitForRestart(sup, old_pid)

        assert len(sup.restart_times) == 2

        # The third one is not
        dead_monitor = sup.monitor
        dead_pid = killMonitor(sup)
        assert waitFor(lambda: sup.gave_up)
        time.sleep(10*TEST_CHECK_INTERVAL_S + TEST_BACKOFF_S)
        assert sup.monitor is dead_monitor
        assert sup.monitor.pid == dead_pid
        assert not sup.monitor.is_alive()
        assert len(sup.restart_times) == 2

        # The supervisor still counts as running until it is stopped, so the callers stop it
        assert sup.is_alive()
        sup.stop()
        assert not sup.is_alive()

    finally:
        stopSupervisor(sup)


def testChildProcessesEndedWhenRestartsGivenUp(em):
    """ The processes of a monitor which died are ended also when its restarts were given up. """

    if not os.path.isdir("/proc"):
        pytest.skip("needs /proc")

    sup = makeSupervisor(em, max_restarts=0)
    sup.start()
    child_pid = 0

    try:
        assert waitFor(lambda: sup.monitor.is_alive())

        monitor = sup.monitor
        monitor.spawn.set()
        assert waitFor(lambda: monitor.child_pid.value != 0)
        child_pid = monitor.child_pid.value
        assert waitFor(lambda: child_pid in sup._descendants)

        killMonitor(sup)
        assert waitFor(lambda: sup.gave_up)
        assert waitFor(lambda: processGone(child_pid))

    finally:
        stopSupervisor(sup)
        if child_pid and not processGone(child_pid):
            os.kill(child_pid, signal.SIGKILL)


def testChildProcessesKeptWhenMonitorDiesDuringCheck(em, monkeypatch):
    """ A monitor which dies while the watchdog reads its processes leaves none behind: those noted at the previous
        check are kept (they are no longer its children) and ended with the dead monitor.
    """

    if not os.path.isdir("/proc"):
        pytest.skip("needs /proc")

    # The checks are made by the test, not by the watchdog thread
    sup = makeSupervisor(em, max_restarts=0, check_interval=600.0)
    sup.start()
    child_pid = 0

    try:
        assert waitFor(lambda: sup.monitor.is_alive())

        # The monitor starts a child, which is noted at a check
        monitor = sup.monitor
        monitor.spawn.set()
        assert waitFor(lambda: monitor.child_pid.value != 0)
        child_pid = monitor.child_pid.value
        sup._checkMonitor()
        assert child_pid in sup._descendants

        # The monitor dies after the next check found it alive, just before its processes are read
        descendantProcesses = em.descendantProcesses

        def dieThenRead(pid):
            killMonitor(sup)
            return descendantProcesses(pid)

        monkeypatch.setattr(em, "descendantProcesses", dieThenRead)
        sup._checkMonitor()
        monkeypatch.setattr(em, "descendantProcesses", descendantProcesses)
        assert child_pid in sup._descendants

        # The check after it finds the monitor dead and ends the child
        sup._checkMonitor()
        assert sup.gave_up
        assert waitFor(lambda: processGone(child_pid))

    finally:
        stopSupervisor(sup)
        if child_pid and not processGone(child_pid):
            os.kill(child_pid, signal.SIGKILL)


def testDirectoriesMadeAbsoluteAtStart(em, tmp_path, monkeypatch):
    """ The data directory of the monitor is resolved when the supervisor is made, so a restart while the working
        directory is changed opens the same database.
    """

    monkeypatch.chdir(tmp_path)
    config = SimpleNamespace(event_monitor_check_interval=30, data_dir="RMS_data", config_file_path=".")

    sup = em.SupervisedEventMonitor(config, monitor_class=_UnstartedMonitorStandIn)

    assert sup.config.data_dir == os.path.join(str(tmp_path), "RMS_data")
    assert sup.config.config_file_path == str(tmp_path)

    # The station's config is left as it is
    assert config.data_dir == "RMS_data"


def testChildProcessesEndedWhenStopCancelsRestart(em):
    """ The processes of a monitor which died are ended by a stop which comes during the wait before the
        restart.
    """

    if not os.path.isdir("/proc"):
        pytest.skip("needs /proc")

    sup = makeSupervisor(em, backoff=5.0)
    sup.start()
    child_pid = 0

    try:
        assert waitFor(lambda: sup.monitor.is_alive())

        monitor = sup.monitor
        monitor.spawn.set()
        assert waitFor(lambda: monitor.child_pid.value != 0)
        child_pid = monitor.child_pid.value
        assert waitFor(lambda: child_pid in sup._descendants)

        # The monitor dies, and the station stops during the wait before the restart
        killMonitor(sup)
        time.sleep(5*TEST_CHECK_INTERVAL_S)
        sup.stop()

        assert len(sup.restart_times) == 0
        assert waitFor(lambda: processGone(child_pid))

    finally:
        stopSupervisor(sup)
        if child_pid and not processGone(child_pid):
            os.kill(child_pid, signal.SIGKILL)


def testOldRestartsLeaveTheWindow(em):
    """ Restarts older than the window do not count, so rare deaths are always restarted. """

    sup = makeSupervisor(em, max_restarts=1, restart_window=1.0)
    sup.start()

    try:
        assert waitFor(lambda: sup.monitor.is_alive())

        # Two deaths further apart than the window are both restarted with a cap of one restart
        for _ in range(2):
            old_pid = killMonitor(sup)
            assert waitForRestart(sup, old_pid)
            time.sleep(1.5)

        assert not sup.gave_up

    finally:
        stopSupervisor(sup)


def testStopIsNotADeath(em):
    """ A normal stop does not restart the monitor, also not one which comes while a dead monitor waits for its
        restart.
    """

    # A normal stop
    sup = makeSupervisor(em)
    sup.start()

    try:
        assert waitFor(lambda: sup.monitor.is_alive())
        monitor = sup.monitor
        sup.stop()

        time.sleep(10*TEST_CHECK_INTERVAL_S + TEST_BACKOFF_S)
        assert sup.monitor is monitor
        assert not monitor.is_alive()
        assert monitor.exitcode == 0
        assert len(sup.restart_times) == 0

    finally:
        stopSupervisor(sup)

    # A stop during the wait before a restart
    sup = makeSupervisor(em, backoff=5.0)
    sup.start()

    try:
        assert waitFor(lambda: sup.monitor.is_alive())
        dead_monitor = sup.monitor
        killMonitor(sup)

        # Stop while the watchdog waits to restart the dead monitor
        time.sleep(5*TEST_CHECK_INTERVAL_S)
        sup.stop()

        time.sleep(10*TEST_CHECK_INTERVAL_S)
        assert sup.monitor is dead_monitor
        assert len(sup.restart_times) == 0
        assert not sup._watchdog.is_alive()

    finally:
        stopSupervisor(sup)


@pytest.mark.parametrize('lock_timeout', [60.0, 0.2])
def testStopDuringRestartStopsNewMonitorOnce(em, monkeypatch, start_method, lock_timeout):
    """ A stop which comes while a restart starts the new monitor stops that monitor exactly once: by stop()
        if it waited for the restart, by the restart if stop() did not wait for it.
    """

    monkeypatch.setattr(em, 'EVENT_MONITOR_RESTART_LOCK_TIMEOUT', lock_timeout)
    _SlowStartMonitorStandIn.started = 0

    sup = makeSupervisor(em, monitor_class=_SlowStartMonitorStandIn, backoff=0.0)
    sup.start()

    try:
        assert waitFor(lambda: sup.monitor.is_alive())
        old_monitor = sup.monitor

        # Kill the monitor and stop while the new one is being started
        killMonitor(sup)
        assert waitFor(lambda: _SlowStartMonitorStandIn.started == 2)
        sup.stop()

        assert waitFor(lambda: sup.monitor is not old_monitor)
        new_monitor = sup.monitor
        assert waitFor(lambda: not new_monitor.is_alive())
        time.sleep(10*TEST_CHECK_INTERVAL_S)
        assert new_monitor.stops == 1
        assert new_monitor.exitcode == 0

    finally:
        stopSupervisor(sup)


def testMonitorWhichDidNotStartIsNotWatched(em):
    """ A monitor which failed its function test and was not started is neither watched nor restarted, and
        stopping it does nothing.
    """

    sup = makeSupervisor(em, monitor_class=_UnstartedMonitorStandIn)
    sup.start()

    assert not sup.is_alive()
    assert sup._watchdog is None

    sup.stop()
    assert len(sup.restart_times) == 0



# ---------------------------------------------------------------------------
# Heartbeat of the monitor process

class _RecordingExit(AtomicFlag):
    """ Exit flag whose waits record their length and return at once. """

    def __init__(self):

        super(_RecordingExit, self).__init__()

        self.waits = []


    def wait(self, timeout=None, poll_interval=1.0):
        """ Record the wait and return the state of the flag. """

        self.waits.append(timeout)

        return self.is_set()



class _RecordingHeartbeat(object):
    """ Heartbeat which counts its updates. """

    def __init__(self):

        self.beats = 0
        self._value = 0


    @property
    def value(self):
        return self._value


    @value.setter
    def value(self, value):
        self.beats += 1
        self._value = value



def testWaitKeepsHeartbeatCurrent(em):
    """ A wait between checks (30 min) beats the heartbeat at least every EVENT_MONITOR_HEARTBEAT_INTERVAL s,
        and lasts as long as asked.
    """

    exit_flag = _RecordingExit()
    heartbeat = _RecordingHeartbeat()

    assert not em.waitWithHeartbeat(exit_flag, heartbeat, 30*60)

    assert all(step <= em.EVENT_MONITOR_HEARTBEAT_INTERVAL for step in exit_flag.waits)
    assert sum(exit_flag.waits) == pytest.approx(30*60)
    assert heartbeat.beats >= len(exit_flag.waits)
    assert heartbeat.value > 0


def testWaitEndsOnExit(em):
    """ The exit flag ends a wait with a heartbeat at once. """

    exit_flag = _RecordingExit()
    exit_flag.set()

    assert em.waitWithHeartbeat(exit_flag, None, 30*60)
    assert len(exit_flag.waits) == 1


def testStaleLimitCoversCheckInterval(em):
    """ The default heartbeat limit is above twice the check interval of the config plus the download timeout,
        so a monitor which only waits or downloads is never taken for hung.
    """

    sup = em.SupervisedEventMonitor(SimpleNamespace(event_monitor_check_interval=30),
        monitor_class=_UnstartedMonitorStandIn)

    assert sup.stale_after > (2*30*60 + 2*em.EVENT_MONITOR_URL_TIMEOUT)
