""" Tests of the logging and process hygiene: diagnostics of the shared locks, of the parent death check,
    of the observation summary and of the capture duration go to the log instead of being printed, a
    BoundedLock acquisition belongs to its thread, the pool's worker list has a fallback, the logging
    init lock of a forked child is never inherited locked, and a failing LoggerWriter does not recurse.
"""

from __future__ import print_function, division, absolute_import

import datetime
import io
import logging
import os
import socket
import sys
import threading
import types

import pytest

import RMS.Formats.ObservationSummary as osum
import RMS.Logger as Logger
import RMS.Misc as Misc
import RMS.QueuedPool as QP
from RMS.CaptureDuration import captureDuration


posix_only = pytest.mark.skipif(os.name != 'posix', reason='POSIX fork semantics')


class _RecordCollector(logging.Handler):
    """ Logging handler which keeps the records it gets. """

    def __init__(self):
        logging.Handler.__init__(self, level=logging.DEBUG)
        self.records = []

    def emit(self, record):
        self.records.append(record)

    def messages(self, level=logging.DEBUG):
        return [r.getMessage() for r in self.records if r.levelno >= level]


@pytest.fixture
def rms_log():
    """ Collect the records of the RMS logger, whatever its propagation and handlers are. """

    logger = logging.getLogger("rmslogger")
    collector = _RecordCollector()
    old_level = logger.level
    logger.addHandler(collector)
    logger.setLevel(logging.DEBUG)

    yield collector

    logger.removeHandler(collector)
    logger.setLevel(old_level)


# ---------------------------------------------------------------------------
# BoundedLock and SafeValue

def test_bounded_lock_orphan_warning_is_logged(rms_log, capfd):
    """ The warning about an orphaned BoundedLock goes to the log, not to stderr. """

    bl = Misc.BoundedLock('test orphan', timeout=0.2)

    # Simulate a process which died while holding the lock
    assert bl._lock.acquire(timeout=1)

    # Enter without the lock
    with bl:
        entered = True

    assert entered

    assert any('BoundedLock(test orphan)' in m for m in rms_log.messages(logging.WARNING))
    assert 'BoundedLock' not in capfd.readouterr().err


def test_bounded_lock_thread_keeps_its_acquisition():
    """ A thread which times out on a lock held by another thread of the same process must not take over
        the holder's acquisition: the holder still releases the lock when it leaves. """

    bl = Misc.BoundedLock('test threads', timeout=0.2)
    holding = threading.Event()
    leave = threading.Event()

    def _holder():
        with bl:
            holding.set()
            leave.wait(5)

    # One thread holds the lock
    thread = threading.Thread(target=_holder)
    thread.start()
    assert holding.wait(5)

    # This thread times out and goes on without the lock
    with bl:
        entered = True

    assert entered

    # The holder leaves, which must release the lock
    leave.set()
    thread.join(5)
    assert not thread.is_alive()

    assert bl._lock.acquire(block=False), "the lock was left held after its holder left"
    bl._lock.release()


def test_safe_value_orphan_warning_is_logged(rms_log, capsys, monkeypatch):
    """ The warning about an orphaned SafeValue lock goes to the log, not to stdout. """

    monkeypatch.setattr(QP, 'SAFE_VALUE_LOCK_TIMEOUT', 0.2)
    sv = QP.SafeValue(0)

    # Simulate a process which died while holding the lock
    assert sv.lock.acquire(timeout=1)

    sv.increment()

    assert any('SafeValue: lock not acquired' in m for m in rms_log.messages(logging.WARNING))
    assert 'SafeValue' not in capsys.readouterr().out


# ---------------------------------------------------------------------------
# setParentDeathSignal

class _Exited(BaseException):
    """ Raised by the os._exit stand-in (a BaseException, so no except Exception in the code catches it). """


def test_parent_death_signal_logs_and_flushes_before_exit(rms_log, monkeypatch):
    """ When the parent is already gone, setParentDeathSignal logs a warning and flushes the child's
        logging before it exits the process. """

    import ctypes
    import ctypes.util

    events = []

    class _FakeLibc(object):
        def prctl(self, *args):
            return 0

    # Arm the death signal without touching the test process, with a parent which is gone
    monkeypatch.setattr(ctypes, 'CDLL', lambda *a, **kw: _FakeLibc())
    monkeypatch.setattr(ctypes.util, 'find_library', lambda name: 'libc.so.6')
    monkeypatch.setattr(Misc.os, 'getppid', lambda: 1)

    # Record the order of the log record, the flush and the exit
    rms_log.emit = lambda record: events.append(('log', record.levelno, record.getMessage()))
    monkeypatch.setattr(Misc, 'flushChildLogging', lambda timeout=None: events.append(('flush',)))

    def _exit(code):
        events.append(('exit', code))
        raise _Exited()

    monkeypatch.setattr(Misc.os, '_exit', _exit)

    with pytest.raises(_Exited):
        Misc.setParentDeathSignal()

    kinds = [e[0] for e in events]
    assert kinds == ['log', 'flush', 'exit'], events
    assert events[0][1] == logging.WARNING
    assert 'parent process is already gone' in events[0][2]


# ---------------------------------------------------------------------------
# QueuedPool worker list

def _bareQueuedPool(pool):
    """ A QueuedPool with only what the pool shutdown needs, without starting its Manager. """

    qp = QP.QueuedPool.__new__(QP.QueuedPool)
    qp.pool = pool
    qp.log = None
    qp.kill_workers = Misc.AtomicFlag()
    qp.active_workers = QP.SafeValue(0)

    return qp


class _PoolWithoutWorkerList(object):
    """ Pool stand-in without the private worker list, recording the calls it gets. """

    def __init__(self):
        self.calls = []

    def close(self):
        self.calls.append('close')

    def terminate(self):
        self.calls.append('terminate')

    def join(self):
        self.calls.append('join')


class _Worker(object):
    """ Worker process stand-in. """

    def __init__(self, alive):
        self.alive = alive

    def is_alive(self):
        return self.alive


def test_pool_workers_fallback():
    """ The worker list is read from the pool when it has one, and is empty without a pool or without the
        private list. """

    assert _bareQueuedPool(None)._poolWorkers() == []
    assert _bareQueuedPool(_PoolWithoutWorkerList())._poolWorkers() == []

    pool = _PoolWithoutWorkerList()
    pool._pool = [_Worker(True), _Worker(False)]
    workers = _bareQueuedPool(pool)._poolWorkers()
    assert workers == pool._pool
    assert workers is not pool._pool


def test_shutdown_pool_without_worker_list(capsys):
    """ Without the private worker list, the pool is shut down by the standard terminate() and join(). """

    pool = _PoolWithoutWorkerList()
    qp = _bareQueuedPool(pool)

    qp._shutdownPool(graceful_timeout=1)

    assert pool.calls == ['close', 'terminate', 'join']
    assert qp.active_workers.value() == 0


# ---------------------------------------------------------------------------
# Logger

@posix_only
def test_init_lock_unlocked_in_forked_child():
    """ A child forked while the logging manager's init lock is held gets an unlocked lock. """

    manager = Logger.LoggingManager()

    # The lock is held at fork time (as by the health thread during a check)
    assert manager.init_lock.acquire(timeout=1)
    try:
        pid = os.fork()
        if pid == 0:

            # Child: the lock must be free, report it by the exit code
            acquired = manager.init_lock.acquire(timeout=2)
            os._exit(0 if acquired else 1)

        _, status = os.waitpid(pid, 0)

    finally:
        manager.init_lock.release()

    assert os.WIFEXITED(status)
    assert os.WEXITSTATUS(status) == 0, "the forked child inherited the init lock locked"


def test_logger_writer_failure_does_not_recurse(monkeypatch):
    """ A LoggerWriter which cannot log writes its message to the original stderr, also when stdout is the
        writer itself, instead of recursing through print(). """

    class _FailingLogger(object):
        def log(self, level, message):
            raise RuntimeError("logging is broken")

    writer = Logger.LoggerWriter(_FailingLogger(), logging.WARNING, stdout_captured=False)
    stderr = io.StringIO()
    monkeypatch.setattr(sys, 'stdout', writer)
    monkeypatch.setattr(sys, '__stderr__', stderr)

    writer.write("message which cannot be logged")

    assert "message which cannot be logged" in stderr.getvalue()


# ---------------------------------------------------------------------------
# Observation summary and capture duration

def test_ntp_failure_is_logged(rms_log, capsys, monkeypatch):
    """ A failed NTP request is logged as a warning instead of printed. """

    class _TimingOutSocket(object):
        def settimeout(self, t):
            return None

        def sendto(self, data, addr):
            return None

        def recvfrom(self, n):
            raise socket.timeout()

        def close(self):
            return None

    fake_socket_module = types.SimpleNamespace(socket=lambda *a: _TimingOutSocket(), AF_INET=socket.AF_INET,
                                               SOCK_DGRAM=socket.SOCK_DGRAM, timeout=socket.timeout)
    monkeypatch.setattr(osum, 'socket', fake_socket_module)

    assert osum.timestampFromNTP('ntp.example')[:2] == (None, None)

    assert any('NTP request timed out' in m for m in rms_log.messages(logging.WARNING))
    assert 'NTP request' not in capsys.readouterr().out


def test_continuous_duration_logs_one_line_for_the_search(rms_log):
    """ Looking for the start of the night in continuous capture logs one debug line for the whole search,
        not one per minute it advanced. """

    config = types.SimpleNamespace(latitude=45.0, longitude=-81.0, elevation=300)

    # Mid-day, so the search advances by hours
    osum.getObservationDurationContinuous(config, datetime.datetime(2025, 6, 21, 16, 0, 0))

    messages = rms_log.messages()
    assert sum('is not at night time' in m for m in messages) == 0
    assert sum(m.startswith('Advanced time by') for m in messages) == 1


def test_polar_day_search_is_logged(rms_log, capsys):
    """ The search for the next sunset during the polar day is logged instead of printed. """

    captureDuration(80.0, 15.0, 0, current_time=datetime.datetime(2026, 6, 21, 12, 0))

    assert any('searching for the next sunset' in m for m in rms_log.messages(logging.INFO))
    assert 'sunset' not in capsys.readouterr().out
