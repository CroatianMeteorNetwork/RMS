""" Tests that the upload queue locks of RMS.UploadManager are bounded: a process which dies holding one of them
    must not wedge the processes and threads which queue files for upload (frame requests, the end of the night).
"""

from __future__ import print_function, division, absolute_import

import os
import signal
import time
import multiprocessing
from types import SimpleNamespace

import pytest

import RMS.UploadManager as um


# A child holding a lock is forked, so the lock is inherited as it is by the upload manager under 'fork'
fork_only = pytest.mark.skipif('fork' not in multiprocessing.get_all_start_methods(),
    reason='needs the fork start method')

# Lock timeout used in the tests (s), short so the tests stay fast
TEST_LOCK_TIMEOUT_S = 1.0


def makeConfig(tmp_path):
    """ Minimal configuration for UploadManager tests. """

    return SimpleNamespace(
        data_dir=str(tmp_path),
        upload_queue_file="FILES_TO_UPLOAD.inf",
        hostname="example.invalid",
        stationID="US0001",
        remote_dir="files",
        rsa_private_key=None,
        host_port=22,
    )


def makeFile(path, content=b"frame-request-tar"):
    """ Write a small file on disk and return its string path. """

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(content)

    return path


def readLines(path):
    """ Return the non-empty lines of a text file. """

    with open(path) as f:
        return [line.strip() for line in f if line.strip()]


def _holdLock(lock, held):
    """ Child process which takes a lock, reports it and waits to be killed (bounded, if the test fails). """

    lock.__enter__()
    held.value = 1

    time.sleep(60)


def killWhileHolding(lock):
    """ Fork a child which takes the given lock and SIGKILL it while it holds the lock, orphaning the lock.

    Arguments:
        lock: [BoundedLock] Lock to orphan.
    """

    ctx = multiprocessing.get_context('fork')
    held = ctx.Value('b', 0, lock=False)

    # Start the holder and wait until it has the lock
    child = ctx.Process(target=_holdLock, args=(lock, held))
    child.start()

    t_beg = time.monotonic()
    while (not held.value) and (time.monotonic() - t_beg < 10):
        time.sleep(0.01)

    assert held.value, "the child never took the lock"

    # Kill the holder with the lock taken, as the OOM killer or the escalation of stop() would
    os.kill(child.pid, signal.SIGKILL)
    child.join(10)
    assert not child.is_alive()


@pytest.fixture
def manager(tmp_path, monkeypatch):
    """ An UploadManager with short queue lock timeouts, its SyncManager shut down after each test. """

    monkeypatch.setattr(um, "QUEUE_LOCK_TIMEOUT_S", TEST_LOCK_TIMEOUT_S)

    m = um.UploadManager(makeConfig(tmp_path))
    try:
        yield m
    finally:
        m._shutdownManager()


@fork_only
def test_add_urgent_files_does_not_wedge_on_orphaned_lock(tmp_path, manager):
    """ A process killed while holding the urgent queue lock no longer blocks addUrgentFiles() forever: the
        call returns in a bounded time, and the file is queued and saved in the .urgent file.
    """

    tar1 = makeFile(str(tmp_path / "FrameRequests" / "outbox" / "w1.tar"))
    tar2 = makeFile(str(tmp_path / "FrameRequests" / "outbox" / "w2.tar"))

    killWhileHolding(manager.urgent_queue_lock)

    # The first call waits out the timeout once
    t_beg = time.monotonic()
    manager.addUrgentFiles([tar1])
    assert time.monotonic() - t_beg < TEST_LOCK_TIMEOUT_S + 5

    assert manager.getUrgentFileList() == [tar1]
    assert manager.urgent_pending.is_set()
    assert readLines(manager.urgent_queue_file_path) == [tar1]

    # Later calls know that the lock is broken and wait only briefly
    t_beg = time.monotonic()
    manager.addUrgentFiles([tar2])
    assert time.monotonic() - t_beg < TEST_LOCK_TIMEOUT_S

    assert manager.getUrgentFileList() == [tar1, tar2]
    assert readLines(manager.urgent_queue_file_path) == [tar1, tar2]

    # No temporary queue file is left behind
    assert [name for name in os.listdir(str(tmp_path)) if name.endswith('.tmp')] == []


@fork_only
def test_urgent_upload_proceeds_after_orphaned_lock(tmp_path, manager, monkeypatch):
    """ After the urgent queue lock is orphaned, uploadUrgentData() still uploads the queued files and clears
        the queue, the .urgent file and the pending flag.
    """

    tar1 = makeFile(str(tmp_path / "FrameRequests" / "outbox" / "w1.tar"))

    calls = []

    def fakeUploadSFTP(hostname, username, dir_local, dir_remote, file_list, error_info=None, **kwargs):
        calls.append(list(file_list))
        return True

    monkeypatch.setattr(um, "uploadSFTP", fakeUploadSFTP)

    killWhileHolding(manager.urgent_queue_lock)

    manager.addUrgentFiles([tar1])
    manager.uploadUrgentData(jitter_s=0)

    assert calls == [["w1.tar"]]
    assert manager.getUrgentFileList() == []
    assert not manager.urgent_pending.is_set()
    assert not os.path.exists(manager.urgent_queue_file_path)


@fork_only
def test_add_files_does_not_wedge_on_orphaned_file_queue_lock(tmp_path, manager):
    """ A process killed while holding the file queue lock (e.g. during the last queue read of an upload run)
        no longer blocks addFiles() forever: the file is queued and saved in the upload queue file.
    """

    night = makeFile(str(tmp_path / "ArchivedFiles" / "night.tar.bz2"))

    killWhileHolding(manager.file_queue_lock)

    t_beg = time.monotonic()
    manager.addFiles([night])
    assert time.monotonic() - t_beg < TEST_LOCK_TIMEOUT_S + 5

    assert manager.getFileList() == [night]
    assert readLines(manager.upload_queue_file_path) == [night]


@fork_only
def test_add_urgent_files_does_not_wedge_on_both_orphaned_locks(tmp_path, manager):
    """ addUrgentFiles() also reads the regular queue, so it must return in a bounded time when the holder
        died with both queue locks taken.
    """

    tar1 = makeFile(str(tmp_path / "FrameRequests" / "outbox" / "w1.tar"))

    killWhileHolding(manager.file_queue_lock)
    killWhileHolding(manager.urgent_queue_lock)

    t_beg = time.monotonic()
    manager.addUrgentFiles([tar1])
    assert time.monotonic() - t_beg < 2*TEST_LOCK_TIMEOUT_S + 5

    assert manager.getUrgentFileList() == [tar1]
    assert readLines(manager.urgent_queue_file_path) == [tar1]


def test_new_files_saved_when_queue_snapshot_misses_them(tmp_path, manager, monkeypatch):
    """ Files queued by addFiles() are saved in the upload queue file even if the queue snapshot taken for the
        save misses them, as one taken without the lock can while another thread has the queue drained.
    """

    night = makeFile(str(tmp_path / "ArchivedFiles" / "night.tar.bz2"))

    # Every snapshot sees the queue drained by another thread
    monkeypatch.setattr(manager, "getFileList", lambda: [])

    manager.addFiles([night])

    assert readLines(manager.upload_queue_file_path) == [night]
