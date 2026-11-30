""" Guards against Python 3.14 forkserver/spawn regressions.

From Python 3.14 the default multiprocessing start method on Linux changes from 'fork' to
'forkserver'. Under 'fork' a child inherits the parent's memory by copy, so objects that
cross a process boundary are never pickled and these code paths are never exercised. Under
'forkserver'/'spawn' the object (a Process's self, or a Pool initializer) is pickled and
sent to a fresh interpreter.

These tests exercise the pickling paths under the 'spawn' context, which is the
picklability-equivalent of 'forkserver', so the regressions are caught on today's Python
instead of only surfacing on 3.14. Note that multiprocessing primitives (Value/Event/Queue)
can only be pickled through the spawn machinery itself, so faithful tests must spawn a real
process rather than calling pickle.dumps() directly.
"""

import multiprocessing
import sys

import pytest

from RMS.Misc import setMultiprocessingStartMethod
from RMS.QueuedPool import QueuedPool


def _dummy_worker(x):
    """ Module-level worker so it is importable by reference in spawned processes. """
    return x*2


def _write_shared_buffer(base, shape):
    """ Rebuild a numpy view over the shared mp.Array base and write into it (runs in a child). """
    import numpy as np
    arr = np.ctypeslib.as_array(base.get_obj()).reshape(shape)
    arr[:] = 7


def _logcheck_worker(x):
    """ Worker that reports the root logger handlers present in its process. Used to confirm
        the worker re-attached logging (a QueueHandler) under spawn.
    """
    import logging
    return [type(h).__name__ for h in logging.getLogger().handlers]


def _exercise_pool_in_child(pool, result_queue):
    """ Runs in a spawned child: the pool arrived via QueuedPool.__getstate__. Verify the
        non-picklable handles were dropped and the picklable proxies/primitives still work.
    """
    result_queue.put({
        'manager_is_none': pool.manager is None,
        'pool_is_none': pool.pool is None,
        'cores': pool.cores.value(),        # SafeValue -> mp.Value + mp.Lock across spawn
    })
    pool.input_queue.put(['hello'])         # Manager Queue proxy reconnects on the child side
    pool.kill_workers.set()                 # plain mp.Event shared across processes


def test_setMultiprocessingStartMethod_returns_valid_method():
    method = setMultiprocessingStartMethod()
    assert method in multiprocessing.get_all_start_methods()

    # The default keeps the start method which the RMS package set on import: fork on Linux on every
    # Python version (the shared frame buffers need it, see RMS/__init__.py), otherwise spawn on
    # Windows/macOS.
    if sys.platform.startswith('linux'):
        assert method == 'fork'
    else:
        assert method == 'spawn'

    # An explicit preference is honored where available. The previous method is restored after, so
    # the tests which run later in the same process are not affected
    if 'forkserver' in multiprocessing.get_all_start_methods():
        try:
            assert setMultiprocessingStartMethod(preferred='forkserver') == 'forkserver'
        finally:
            multiprocessing.set_start_method(method, force=True)


def test_queuedpool_getstate_is_clean():
    """ __getstate__ must drop the non-picklable SyncManager and Pool handles. """
    pool = QueuedPool(_dummy_worker, cores=1, backup_dir=None)
    try:
        state = pool.__getstate__()
        assert state['manager'] is None
        assert state['pool'] is None
        # The logger is reduced to its name (a str) or None - never a Logger object
        assert state['log'] is None or isinstance(state['log'], str)
        # The logging queue must be preserved so workers can re-attach logging in _workerFunc
        assert 'logging_queue' in state
    finally:
        pool.shutdownManager()


def test_queuedpool_roundtrips_through_spawn():
    """ A QueuedPool built under the spawn context must survive being sent to a child. """

    # Force the spawn context so the Manager/Value/Queue inside QueuedPool and the child
    # process all share one start method (the forkserver-equivalent for picklability).
    multiprocessing.set_start_method('spawn', force=True)

    pool = QueuedPool(_dummy_worker, cores=1, backup_dir=None)
    try:
        result_queue = multiprocessing.Queue()
        proc = multiprocessing.Process(target=_exercise_pool_in_child, args=(pool, result_queue))
        proc.start()

        info = result_queue.get(timeout=60)
        proc.join(timeout=60)

        assert proc.exitcode == 0
        assert info['manager_is_none'] is True   # __getstate__ dropped the SyncManager
        assert info['pool_is_none'] is True       # __getstate__ dropped the Pool handle
        assert info['cores'] == 1                 # SafeValue survived the spawn boundary

        # The child put an item on the Manager-backed input queue; the parent should see it
        assert pool.input_queue.get(timeout=30) == ['hello']
        assert pool.kill_workers.is_set()         # Event state is shared across processes
    finally:
        pool.shutdownManager()


def test_queuedpool_worker_reattaches_logging():
    """ A QueuedPool worker must re-attach a QueueHandler under spawn (handlers are not
        inherited), and the real Pool(initializer=self._workerFunc) path must pickle the
        whole pool successfully.
    """
    import time

    multiprocessing.set_start_method('spawn', force=True)

    pool = QueuedPool(_logcheck_worker, cores=1, backup_dir=None, print_state=False)
    # Simulate an initialized logging queue (getLoggingQueue() is None without initLogging), of the type
    #   initLogging makes, which is pickled with its abandoned flag
    from RMS.Logger import _LoggingQueue
    pool.logging_queue = _LoggingQueue(0, ctx=multiprocessing.get_context())
    try:
        pool.addJob([1])
        pool.startPool()

        deadline = time.time() + 30
        while not pool.allDone() and time.time() < deadline:
            time.sleep(0.1)

        pool.closePool()
        results = pool.getResults()

        assert results, "worker produced no result"
        # Logging was re-attached in the worker (the drop-on-full QueueHandler subclass)
        assert '_DroppingQueueHandler' in results[0]
    finally:
        pool.shutdownManager()


def test_shared_frame_buffer_is_shared_under_spawn():
    """ The frame buffer must be passed to children as an mp.Array base, with the numpy view
        rebuilt in the child, so capture and compression share memory under forkserver/spawn.
        Passing a numpy view instead pickles by value, giving each child a private copy -
        producing blank FF files and zero star detection.
    """
    import ctypes
    import numpy as np

    multiprocessing.set_start_method('spawn', force=True)

    shape = (4, 3)  # tiny stand-in for (256, height, width)
    base = multiprocessing.Array(ctypes.c_uint8, shape[0]*shape[1])
    parent_view = np.ctypeslib.as_array(base.get_obj()).reshape(shape)
    assert parent_view.max() == 0

    proc = multiprocessing.Process(target=_write_shared_buffer, args=(base, shape))
    proc.start()
    proc.join(30)

    assert proc.exitcode == 0
    # The child's write is visible in the parent only if the memory is genuinely shared
    assert parent_view.max() == 7


def test_getLoggingQueue_reads_root_queuehandler():
    """ getLoggingQueue() must find the queue from the root logger's QueueHandler even when
        the global LoggingManager was never used. StartCapture/Reprocess create their own
        LoggingManager() instance, so the global manager's queue stays None; without this
        fallback every child process would receive None and silently stop logging under
        forkserver/spawn.
    """
    import logging
    import logging.handlers
    from RMS.Logger import getLoggingQueue

    root = logging.getLogger()
    saved = root.handlers[:]
    try:
        q = multiprocessing.Queue()
        root.handlers = [logging.handlers.QueueHandler(q)]
        assert getLoggingQueue() is q
    finally:
        root.handlers = saved


def test_uploadmanager_getstate_drops_manager():
    """ UploadManager.__getstate__ must drop the SyncManager but keep the queue proxies. """
    pytest.importorskip("paramiko")  # UploadManager import chain
    from RMS.UploadManager import UploadManager

    inst = object.__new__(UploadManager)
    inst.__dict__ = {'_mgr': object(), 'file_queue': 'QUEUE_PROXY', 'config': 'CONFIG'}

    state = inst.__getstate__()
    assert state['_mgr'] is None
    assert state['file_queue'] == 'QUEUE_PROXY'   # picklable proxy retained
    assert state['config'] == 'CONFIG'


def test_eventmonitor_getstate_drops_connections():
    """ EventMonitor.__getstate__ must drop the sqlite connections. """
    pytest.importorskip("paramiko")  # EventMonitor import chain
    from RMS.EventMonitor import EventMonitor

    inst = object.__new__(EventMonitor)
    inst.__dict__ = {'conn': object(), 'db_conn': object(), 'event_monitor_db_path': '/tmp/x.db'}

    state = inst.__getstate__()
    assert state['conn'] is None
    assert state['db_conn'] is None
    assert state['event_monitor_db_path'] == '/tmp/x.db'   # path retained for reopening in run()
