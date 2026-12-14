""" Tests that the upload manager process is started again when it dies (SupervisedUploadManager): the files
    queued before and during the death are kept and queued once, the restarts are capped, and a normal stop is
    never taken for a death.
"""

from __future__ import print_function, division, absolute_import

import contextlib
import os
import signal
import time
import multiprocessing
from types import SimpleNamespace

import pytest

import RMS.UploadManager as um


# Short restart timings, so the tests stay fast
TEST_CHECK_INTERVAL_S = 0.1
TEST_BACKOFF_S = 0.2

# Longest wait for a process to start, die or be restarted in the tests (s)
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


@pytest.fixture(autouse=True)
def no_logging_queue(monkeypatch):
    """ Start the upload managers without the logging queue of an earlier test. The queue left by a test which
        set up the RMS logging can't go to a 'forkserver' child (created in the 'fork' context), and a child
        which attaches to it needs the full config (the test config is minimal), so the upload manager died
        at once and the tests failed depending on which tests ran before them.
    """

    monkeypatch.setattr(um, "getLoggingQueue", lambda: None)


def makeConfig(tmp_path):
    """ Minimal configuration for the upload manager. """

    return SimpleNamespace(
        data_dir=str(tmp_path),
        upload_queue_file="FILES_TO_UPLOAD.inf",
        hostname="example.invalid",
        stationID="US0001",
        remote_dir="files",
        rsa_private_key=None,
        host_port=22,
    )


def makeFile(tmp_path, name):
    """ Write a small file to upload and return its path. """

    path = os.path.join(str(tmp_path), "outbox", name)
    if not os.path.isdir(os.path.dirname(path)):
        os.makedirs(os.path.dirname(path))

    with open(path, "wb") as f:
        f.write(b"data")

    return path


def readLines(path):
    """ Return the non-empty lines of a text file, or an empty list if it does not exist. """

    if not os.path.exists(path):
        return []

    with open(path) as f:
        return [line.strip() for line in f if line.strip()]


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


def makeSupervisor(tmp_path, **kwargs):
    """ Make a supervised upload manager which uploads nothing: the regular upload is delayed by an hour and the
        urgent uploads cool off for an hour (moved to the regular queue), also after a restart.
    """

    kwargs.setdefault("check_interval", TEST_CHECK_INTERVAL_S)
    kwargs.setdefault("backoff", TEST_BACKOFF_S)
    sup = um.SupervisedUploadManager(makeConfig(tmp_path), **kwargs)

    # No uploads in the tests
    sup.delayNextUpload(delay=3600)
    sup.manager.urgent_cooldown_until.value = time.time() + 3600

    return sup


def killManager(sup):
    """ SIGKILL the running upload manager process, like the OOM killer, and wait until it is dead.

    Return:
        [int] PID of the killed process.
    """

    manager = sup.manager
    pid = manager.pid
    os.kill(pid, signal.SIGKILL)
    assert waitFor(lambda: not manager.is_alive())

    return pid


def waitForRestart(sup, old_pid):
    """ Wait until a new upload manager process runs in place of the killed one. """

    return waitFor(lambda: (sup.manager.pid not in (None, old_pid)) and sup.manager.is_alive())


def stopSupervisor(sup):
    """ Stop the supervised upload manager at the end of a test, and kill a process which did not stop. """

    try:
        sup.stop(timeout=5)
    finally:
        if sup.manager.is_alive():
            sup.manager.kill()


def allQueued(manager):
    """ Return every file queued in an upload manager (regular, urgent and urgent in flight), with repeats. """

    return manager.getFileList() + manager.getUrgentFileList() + list(manager.urgent_in_flight)


def urgentMoved(manager, file_name):
    """ True once an urgent file was moved to the regular queue (the urgent uploads cool off) and left the urgent
        queue.
    """

    urgent = manager.getUrgentFileList() + list(manager.urgent_in_flight)

    return (file_name in manager.getFileList()) and (file_name not in urgent)


def testRestartAfterKill(tmp_path, start_method):
    """ A killed upload manager is restarted with every queued file (regular and urgent) queued once, the upload
        delay is kept, files queued after the restart reach the new process, and the restarted process stops
        normally (under 'fork' it is not killed by the end of the watchdog thread which started it).
    """

    sup = makeSupervisor(tmp_path)

    # The first process does not touch its queues, so the urgent file is still in the urgent queue when it dies
    sup.manager.upload_in_progress.set()

    sup.start()
    try:
        assert waitFor(lambda: sup.manager.is_alive())

        # Queue regular and urgent files
        file_a = makeFile(tmp_path, "a.tar.bz2")
        file_b = makeFile(tmp_path, "b.tar.bz2")
        file_c = makeFile(tmp_path, "c_frames.tar")
        sup.addFiles([file_a, file_b])
        sup.addUrgentFiles([file_c])

        # Kill the upload process and wait for the new one
        old_manager = sup.manager
        old_pid = killManager(sup)
        assert waitForRestart(sup, old_pid)
        assert sup.manager is not old_manager
        assert len(sup.restart_times) == 1
        assert not sup.gave_up

        # The new process moves the urgent file to the regular queue (the urgent uploads cool off)
        assert waitFor(lambda: urgentMoved(sup.manager, file_c))

        # Every file is queued once, in memory and in the queue file
        assert sorted(allQueued(sup.manager)) == sorted([file_a, file_b, file_c])
        assert set(readLines(sup.manager.upload_queue_file_path)) == {file_a, file_b, file_c}

        # The upload delay was kept
        assert sup.manager.next_runtime.value > time.time() + 3000

        # A file queued after the restart reaches the new process
        file_d = makeFile(tmp_path, "d.tar.bz2")
        sup.addFiles([file_d])
        assert sorted(sup.manager.getFileList()) == sorted([file_a, file_b, file_c, file_d])

        # The restarted process stops normally
        new_manager = sup.manager
        sup.stop(timeout=10)
        assert not new_manager.is_alive()
        assert new_manager.exitcode == 0
        assert not sup.is_alive()
        assert not sup._watchdog.is_alive()

    finally:
        stopSupervisor(sup)


def testFilesQueuedWhileDeadAreKept(tmp_path, start_method):
    """ Files queued between the death and the restart are kept, and so are the files queued before the death if
        the process died while it rewrote the queue file (left cut short).
    """

    sup = makeSupervisor(tmp_path, backoff=1.0)
    sup.manager.upload_in_progress.set()

    sup.start()
    try:
        assert waitFor(lambda: sup.manager.is_alive())

        # Files queued before the death
        file_a = makeFile(tmp_path, "a.tar.bz2")
        file_b = makeFile(tmp_path, "b.tar.bz2")
        sup.addFiles([file_a, file_b])

        old_pid = killManager(sup)

        # Files queued while the dead process waits for its restart
        file_e = makeFile(tmp_path, "e.tar.bz2")
        file_f = makeFile(tmp_path, "f_frames.tar")
        sup.addFiles([file_e])
        sup.addUrgentFiles([file_f])
        assert sup.manager.pid == old_pid

        # The queue files were cut short by the death (e.g. killed while it rewrote them)
        open(sup.manager.upload_queue_file_path, "w").close()
        open(sup.manager.urgent_queue_file_path, "w").close()

        # After the restart every file is queued once
        assert waitForRestart(sup, old_pid)
        assert waitFor(lambda: urgentMoved(sup.manager, file_f))
        assert sorted(allQueued(sup.manager)) == sorted([file_a, file_b, file_e, file_f])
        assert set(readLines(sup.manager.upload_queue_file_path)) == {file_a, file_b, file_e, file_f}

    finally:
        stopSupervisor(sup)


def testUrgentFilesOnlyOnDiskAreKept(tmp_path):
    """ Urgent files which are only in the urgent queue file (drained from the queue in memory by the process just
        before it died) are kept next to the urgent files still in memory.
    """

    sup = makeSupervisor(tmp_path, backoff=1.0)
    sup.manager.upload_in_progress.set()

    sup.start()
    try:
        assert waitFor(lambda: sup.manager.is_alive())

        old_manager = sup.manager
        old_pid = killManager(sup)

        # One urgent file is only in the urgent queue file, another one only in the queue in memory
        file_x = makeFile(tmp_path, "x_frames.tar")
        file_y = makeFile(tmp_path, "y_frames.tar")
        with open(old_manager.urgent_queue_file_path, "w") as f:
            f.write(file_x + "\n")
        old_manager.urgent_queue.put(file_y)

        # After the restart both are queued once
        assert waitForRestart(sup, old_pid)
        assert waitFor(lambda: urgentMoved(sup.manager, file_x) and urgentMoved(sup.manager, file_y))
        assert sorted(allQueued(sup.manager)) == sorted([file_x, file_y])

    finally:
        stopSupervisor(sup)


def testRestartsAreCapped(tmp_path):
    """ An upload manager which keeps dying is restarted at most max_restarts times within the window, then left
        dead; files queued after that stay in the queue file and stop() still works.
    """

    sup = makeSupervisor(tmp_path, max_restarts=2, restart_window=3600)
    sup.start()
    try:
        assert waitFor(lambda: sup.manager.is_alive())

        # Two deaths are restarted
        for _ in range(2):
            old_pid = killManager(sup)
            assert waitForRestart(sup, old_pid)

        assert len(sup.restart_times) == 2

        # The third one is not
        dead_manager = sup.manager
        dead_pid = killManager(sup)
        assert waitFor(lambda: sup.gave_up)
        time.sleep(10*TEST_CHECK_INTERVAL_S + TEST_BACKOFF_S)
        assert sup.manager is dead_manager
        assert sup.manager.pid == dead_pid
        assert not sup.manager.is_alive()
        assert len(sup.restart_times) == 2

        # The dead upload does not delay a reboot
        assert not sup.upload_in_progress.is_set()

        # Files queued after giving up are kept in the queue file for the next start of RMS
        file_g = makeFile(tmp_path, "g.tar.bz2")
        sup.addFiles([file_g])
        assert file_g in readLines(sup.manager.upload_queue_file_path)

        # The supervisor still counts as running until it is stopped, so the callers stop it
        assert sup.is_alive()
        sup.stop(timeout=5)
        assert not sup.is_alive()

    finally:
        stopSupervisor(sup)


def testOldRestartsLeaveTheWindow(tmp_path):
    """ Restarts older than the window do not count, so rare deaths are always restarted. """

    sup = makeSupervisor(tmp_path, max_restarts=1, restart_window=1.0)
    sup.start()
    try:
        assert waitFor(lambda: sup.manager.is_alive())

        # Two deaths further apart than the window are both restarted with a cap of one restart
        for _ in range(2):
            old_pid = killManager(sup)
            assert waitForRestart(sup, old_pid)
            time.sleep(1.5)

        assert not sup.gave_up

    finally:
        stopSupervisor(sup)


def testStopIsNotADeath(tmp_path):
    """ A normal stop does not restart the upload manager, also not one which comes while a dead upload manager
        waits for its restart.
    """

    # A normal stop
    sup = makeSupervisor(tmp_path)
    sup.start()
    try:
        assert waitFor(lambda: sup.manager.is_alive())
        manager = sup.manager

        sup.stop(timeout=10)
        time.sleep(10*TEST_CHECK_INTERVAL_S + TEST_BACKOFF_S)

        assert sup.manager is manager
        assert not manager.is_alive()
        assert manager.exitcode == 0
        assert sup.restart_times == []
        assert not sup.is_alive()
        assert not sup._watchdog.is_alive()

    finally:
        stopSupervisor(sup)

    # A stop while the dead upload manager waits for its restart
    sup = makeSupervisor(tmp_path, backoff=5.0)
    sup.start()
    try:
        assert waitFor(lambda: sup.manager.is_alive())
        manager = sup.manager

        killManager(sup)
        time.sleep(5*TEST_CHECK_INTERVAL_S)

        t_beg = time.monotonic()
        sup.stop(timeout=10)
        assert (time.monotonic() - t_beg) < 5.0
        time.sleep(10*TEST_CHECK_INTERVAL_S)

        assert sup.manager is manager
        assert sup.restart_times == []

    finally:
        stopSupervisor(sup)


def testWatchParentIsKeptAfterRestart(tmp_path, start_method):
    """ An upload manager which stops when its parent is gone (watch_parent, used by the monitor) is restarted
        as one which does the same, watching the same parent.
    """

    sup = makeSupervisor(tmp_path, watch_parent=True)
    sup.start()
    try:
        assert waitFor(lambda: sup.manager.is_alive())
        assert sup.manager.watch_parent
        assert sup.manager.parent_pid == os.getpid()

        # The restarted upload manager watches this process too, although the watchdog thread created it
        old_pid = killManager(sup)
        assert waitForRestart(sup, old_pid)
        assert sup.manager.watch_parent
        assert sup.manager.parent_pid == os.getpid()

        # It stops normally
        new_manager = sup.manager
        sup.stop(timeout=10)
        assert not new_manager.is_alive()
        assert new_manager.exitcode == 0

    finally:
        stopSupervisor(sup)


### Upload manager of the night-report monitor ###


class FastSupervisor(um.SupervisedUploadManager):
    """ Supervised upload manager with the short restart timings of the tests, made by the night reporter. """

    def __init__(self, config, **kwargs):
        """ See SupervisedUploadManager. """

        kwargs.setdefault("check_interval", TEST_CHECK_INTERVAL_S)
        kwargs.setdefault("backoff", TEST_BACKOFF_S)
        super(FastSupervisor, self).__init__(config, **kwargs)


def makeReporter(tmp_path, monkeypatch):
    """ Make a night reporter of the monitor which uploads its night archives, with an upload manager which
        uploads nothing (the regular upload is delayed by an hour).

    Return:
        [NightReporter] The night reporter, with its upload manager started.
    """

    import RMS.ConfigReader as cr
    import RMS.MonitorNightReport as mnr

    repo_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    # The config of the camera, with the upload of the night archives enabled and an unreachable server
    config = cr.parse(os.path.join(repo_dir, ".config"))
    config.monitor_upload = True
    config.upload_enabled = True
    config.hostname = "example.invalid"
    config.data_dir = str(tmp_path)
    monkeypatch.setattr(mnr.cr, "parse", lambda path: config)

    # Short restart timings
    monkeypatch.setattr(um, "SupervisedUploadManager", FastSupervisor)

    output_dir = os.path.join(str(tmp_path), "out")
    os.makedirs(output_dir)
    reporter = mnr.NightReporter(output_dir, os.path.join(str(tmp_path), "test.config"), camera_id="XX0001")

    # No uploads in the tests
    reporter.upload_manager.delayNextUpload(delay=3600)

    return reporter


def stopReporterUploads(sup):
    """ Kill the upload manager of a night reporter left running by a failed test, so pytest does not wait for
        it at exit. Also works with an unsupervised upload manager (the code before the restarts).
    """

    if sup is None:
        return

    # Kill the upload process, whose stop could be the code under test
    manager = getattr(sup, "manager", sup)
    if manager.is_alive():
        with contextlib.suppress(OSError):
            os.kill(manager.pid, signal.SIGKILL)

    # Reap it and shut down its queue server
    with contextlib.suppress(Exception):
        sup.stop(timeout=1)


def testMonitorRestartsItsUploadManager(tmp_path, monkeypatch, start_method):
    """ The upload manager of the monitor is started again when its process is killed, still stopping when the
        monitor is gone, and the stop of the monitor stops it within its bound without a restart.
    """

    reporter = makeReporter(tmp_path, monkeypatch)
    sup = reporter.upload_manager
    try:
        assert isinstance(sup, um.SupervisedUploadManager)
        assert waitFor(lambda: sup.manager.is_alive())
        assert sup.manager.watch_parent

        # A killed upload manager is restarted, again watching the monitor
        old_pid = killManager(sup)
        assert waitForRestart(sup, old_pid)
        assert sup.manager.watch_parent
        assert sup.manager.parent_pid == os.getpid()

        # The stop of the monitor stops it normally and in time
        manager = sup.manager
        t_beg = time.monotonic()
        reporter.stop(timeout=10)
        assert (time.monotonic() - t_beg) < 10.0
        assert reporter.upload_manager is None
        assert not manager.is_alive()
        assert manager.exitcode == 0

        # It is not restarted after the stop
        time.sleep(10*TEST_CHECK_INTERVAL_S + TEST_BACKOFF_S)
        assert sup.manager is manager
        assert len(sup.restart_times) == 1
        assert not sup._watchdog.is_alive()

    finally:
        stopReporterUploads(sup)


def testMonitorStopKillsAStuckUploadManager(tmp_path, monkeypatch):
    """ The stop of the monitor kills an upload manager which does not react (here: stopped by SIGSTOP), within
        a bounded time, and does not restart it.
    """

    reporter = makeReporter(tmp_path, monkeypatch)
    sup = reporter.upload_manager
    try:
        assert waitFor(lambda: sup.manager.is_alive())
        manager = sup.manager

        # The upload manager does not run anymore, but its process stays: it is not taken for dead
        os.kill(manager.pid, signal.SIGSTOP)
        time.sleep(5*TEST_CHECK_INTERVAL_S)
        assert sup.manager is manager

        # The stop waits for the timeout, then terminates the process, which can't react, and kills it (5 s
        #   after the terminate)
        timeout = 1.0
        t_beg = time.monotonic()
        reporter.stop(timeout=timeout)
        assert (time.monotonic() - t_beg) < timeout + 5.0 + 5.0
        assert not manager.is_alive()
        assert manager.exitcode == -signal.SIGKILL

        # It is not restarted after the stop
        time.sleep(10*TEST_CHECK_INTERVAL_S + TEST_BACKOFF_S)
        assert sup.manager is manager
        assert sup.restart_times == []

    finally:
        stopReporterUploads(sup)
