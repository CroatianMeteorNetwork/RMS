
from __future__ import print_function, division, absolute_import

import platform
import os
import sys
import traceback
import shutil
import errno
import subprocess
import random
import re
import string
import inspect
import datetime
import tarfile
import threading
import signal
import socket
import tempfile
import time
import multiprocessing

# tkinter import that works on both Python 2 and 3
if sys.version_info[0] < 3:
    import Tkinter as tkinter
    import tkFileDialog as filedialog
    import pkgutil
else:
    import tkinter
    from tkinter import filedialog
    import importlib.util


import numpy as np
import itertools

from matplotlib import scale as mscale
from matplotlib import transforms as mtransforms
from matplotlib.ticker import FixedLocator

from RMS.Logger import getLogger, flushChildLogging

# Map FileNotFoundError to IOError in Python 2 as it does not exist
if sys.version_info[0] < 3:
    FileNotFoundError = IOError

# Get the logger from the main module
log = getLogger("rmslogger")

# Number of raw frames buffered before BufferedCapture hands a block to RawFrameSaver
RAW_FRAME_BLOCK = 10

# Hourly subdirectory layout used for saved frames, video segments, and frame-time files
FRAME_DIR_FORMAT = "%Y/%Y%m%d-%j/%Y%m%d-%j_%H"


def frameBufferShape(config):
    """ Return the shape of the shared frame buffer used for FF compression: (256, H, W).

    The width/height are padded by one pixel in the rare case the buffer size is an exact
    multiple of 512 KiB, to avoid a CPU-cache aliasing performance issue.

    This is the single source of truth for the buffer shape, used both by the parent (which
    allocates the multiprocessing.Array) and by the child processes (which rebuild a numpy
    view over that shared memory in their own run()). Under the 'forkserver'/'spawn' start
    methods a numpy view cannot be passed between processes (it pickles by value and becomes
    a private copy), so each process must build its own view from the shared mp.Array base.

    Arguments:
        config: [Config] Configuration object (uses width and height).

    Return:
        [tuple] (256, height [+1], width [+1])
    """
    array_pad = 0
    if (256*config.width*config.height) % (512*1024) == 0:
        array_pad = 1

    return (256, config.height + array_pad, config.width + array_pad)


def setMultiprocessingStartMethod(preferred=None):
    """ Pin the multiprocessing start method for consistent behavior across Python versions.

    RMS uses multiprocessing throughout the capture pipeline. Historically it relied on the
    platform default, which on Linux was 'fork' up to Python 3.13 and becomes 'forkserver'
    in Python 3.14. By default this function pins each platform's existing default rather
    than forcing a change: 'fork' children share the parent's memory copy-on-write, while a
    'forkserver'/'spawn' worker re-imports the whole RMS stack, costing tens of MB of
    private RSS and seconds of import time per worker on small stations (RPi). Linux
    stations on Python <= 3.13 therefore stay on 'fork'; 'forkserver' is only selected on
    Python 3.14+, where it is the upstream default anyway. Pinning explicitly keeps
    behavior deterministic and silences the Python 3.12/3.13 DeprecationWarning about
    relying on the implicit 'fork' default.

    Call this once, early, from an entry point's __main__ block, before any Process or Pool
    is created. It is safe to call more than once.

    Keyword arguments:
        preferred: [str] Start method to use, overriding the platform-default selection.
            None by default (keep the platform default for this Python version).

    Return:
        [str] The start method now in effect.
    """
    import multiprocessing as mp

    available = mp.get_all_start_methods()

    if preferred is None:
        # Keep the long-soaked platform defaults: fork on Linux through 3.13, forkserver on
        # Linux from 3.14 (the new upstream default), spawn on Windows/macOS (fork has never
        # been safe on macOS since 3.8 due to the Objective-C runtime).
        if sys.platform.startswith("linux") and "fork" in available \
                and sys.version_info < (3, 14):
            preferred = "fork"
        elif sys.platform.startswith("linux") and "forkserver" in available:
            preferred = "forkserver"
        else:
            preferred = "spawn"

    if preferred in available:
        method = preferred
    elif "spawn" in available:
        method = "spawn"
    else:
        method = available[0]

    try:
        mp.set_start_method(method, force=True)
    except RuntimeError:
        # Context already fixed by an earlier call; keep the existing one
        pass

    return mp.get_start_method()


def stableDoubleRead(shared_val, attempts=3):
    """ Read a lock-free c_double written by another process, tolerating torn reads.

    On 32-bit platforms a double store/load is two word accesses, so a read racing the
    writer can pair a new high word with an old low word - for an epoch-magnitude
    timestamp that yields a value wrong by up to ~1024 s that still passes a `> 0` gate.
    Two consecutive equal reads cannot both be torn by the same in-flight store.

    Arguments:
        shared_val: [multiprocessing.Value] A c_double created with lock=False.

    Return:
        [float] The stable value (falls back to the last read if never stable).
    """

    v2 = shared_val.value
    for _ in range(attempts):
        v1 = shared_val.value
        v2 = shared_val.value
        if v1 == v2:
            return v1
    return v2


class BoundedLock(object):
    """ A multiprocessing.Lock wrapper whose acquisition is BOUNDED.

    For locks shared with processes that can be OOM-killed or terminated: a kill while the
    lock is held orphans it forever, and a plain `with lock:` then wedges every process that
    touches it. Acquisition times out (5 s first time, 0.5 s once broken), warns once, and
    proceeds without the lock - stale/racy data beats a permanent wedge for the counters and
    timestamps this protects. Usable as a context manager, releasing only if acquired.

    Whether the lock was acquired is kept per thread, so two threads of a process sharing one
    instance never release each other's acquisition. Not reentrant.
    """

    def __init__(self, name='lock', timeout=5.0):
        self._lock = multiprocessing.Lock()
        self._name = name
        self._timeout = timeout
        self._broken = False        # per-process memo of an orphaned lock

        # Idents of the threads which hold the lock. A plain dict, not a threading.local, so the
        #   instance can still be pickled into a child process under the spawn and forkserver start methods
        self._holders = {}

    def __enter__(self):
        timeout = 0.5 if self._broken else self._timeout
        acquired = self._lock.acquire(timeout=timeout)

        # Warn once that the lock is likely orphaned, and go on without it
        if not acquired and not self._broken:
            self._broken = True
            log.warning('BoundedLock({:s}): not acquired after {:.1f} s - a process likely died '
                        'holding it. Proceeding without the lock.'.format(self._name, timeout))

        # Remember which thread holds the lock, so only that thread releases it
        if acquired:
            self._broken = False
            self._holders[threading.get_ident()] = True

        return self

    def __exit__(self, exc_type, exc_val, exc_tb):

        # Release only an acquisition made by this thread
        if self._holders.pop(threading.get_ident(), False):
            self._lock.release()

        return False


class AtomicFlag(object):
    """ Lock-free substitute for multiprocessing.Event, for flags that are set and polled
        across processes.

        multiprocessing.Event guards its state with a shared semaphore - if any process
        sharing the event dies while holding it (e.g. killed by the OOM killer, or by one of
        our own terminate()/SIGKILL escalations), every later set()/is_set() blocks forever.
        This wedged Compressor.stop() in production. A plain shared byte cannot deadlock.

        wait() is provided for drop-in compatibility, implemented as a poll-sleep loop.
    """

    def __init__(self):
        self._flag = multiprocessing.Value('b', 0, lock=False)

    def set(self):
        self._flag.value = 1

    def clear(self):
        self._flag.value = 0

    def is_set(self):
        return bool(self._flag.value)

    def wait(self, timeout=None, poll_interval=1.0):
        """ Block until the flag is set or the timeout (in seconds) expires.

        NOTE: unlike multiprocessing.Event.wait, wake-up after set() is polled, so it can
        lag by up to poll_interval - fine for the shutdown flags this replaces, but a
        surprise for latency-sensitive uses.

        Return:
            [bool] True if the flag is set, False if the timeout expired.
        """

        # monotonic: an NTP clock step (routine at Pi boot) must not stretch or
        # truncate the timeout
        t_beg = time.monotonic()

        while not self.is_set():

            if (timeout is not None) and ((time.monotonic() - t_beg) >= timeout):
                break

            if timeout is not None:
                time_left = timeout - (time.monotonic() - t_beg)
                time.sleep(max(0.0, min(poll_interval, time_left)))
            else:
                time.sleep(poll_interval)

        return self.is_set()


def setParentDeathSignal(sig=9):
    """Ask the kernel to deliver *sig* to this process when its parent dies.

    NOTE: per prctl(2), PR_SET_PDEATHSIG fires when the parent *thread* that created this
    process terminates - not when the whole parent process exits. Only call this from
    children spawned by the parent's main thread (RawFrameSaver is spawned from
    BufferedCapture.run(); BufferedCapture, Compressor, UploadManager and EventMonitor from
    the main thread of StartCapture); a child spawned from a short-lived helper thread would
    be killed as soon as that thread exits.

    NOTE: under the multiprocessing 'forkserver' start method (Python 3.14's new default
    on Linux) the OS parent is the fork-server, not the logical parent, so this fires on
    the wrong death. Callers that must survive forkserver should ALSO use an explicit
    parent-PID liveness check (see RawFrameSaver and startParentWatch). This remains a
    fast, exact fast-path under 'fork' (3.6-3.13 default) and 'spawn'.

    Prevents a worker forked by another worker from being orphaned and living forever when
    its parent is force-killed. Without this, a BufferedCapture that the watchdog SIGKILLs
    leaves its RawFrameSaver child reparented to init, still looping on a shared exit Event
    that will never be set - so it never exits and keeps its inherited ~450 MB frame buffer.
    Repeated across watchdog restarts, that orphans hundreds of processes and OOMs the box.

    Linux-only (prctl PR_SET_PDEATHSIG); no-op elsewhere. Call as early as possible in a
    child's run(). Also handles the race where the parent already died before the call -
    best-effort only: it checks getppid() == 1, which misses orphans reparented to a
    subreaper (systemd user sessions, containers) instead of init. Callers needing a hard
    guarantee there should use a parent-PID liveness check as well.

    Arguments:
        sig: [int] Signal to receive on parent death. Default 9 (SIGKILL; numeric because
            signal.SIGKILL does not exist on Windows).

    Return:
        [bool] True if the death signal was armed, False if it is not available here.
    """
    try:
        import ctypes
        import ctypes.util

        # Resolve the C library by name: musl systems (e.g. Alpine) have no "libc.so.6"
        libc_name = ctypes.util.find_library("c") or "libc.so.6"
        libc = ctypes.CDLL(libc_name, use_errno=True)

        if libc.prctl(1, int(sig), 0, 0, 0) != 0:  # 1 == PR_SET_PDEATHSIG
            log.debug("setParentDeathSignal: prctl failed (errno %d), orphan protection "
                      "unavailable", ctypes.get_errno())
            return False

        # If the parent already exited before we armed the signal we were reparented to
        # init (ppid == 1): exit now rather than linger as an orphan. The death signal never
        # comes for a parent which is already gone. Push the log record out first, so the
        # exit is visible in the log
        if os.getppid() == 1:
            log.warning("setParentDeathSignal: the parent process is already gone, exiting")
            flushChildLogging(timeout=1.0)
            os._exit(0)

        return True

    except Exception as e:
        # Non-Linux or no usable prctl: protection is simply unavailable. Log at debug
        # so a station silently losing this guard is at least visible.
        log.debug("setParentDeathSignal: unavailable (%s)", e)

        return False


def _processExists(pid):
    """ Tell whether a process with the given PID exists.

    POSIX only: on Windows signal 0 is CTRL_C_EVENT, so os.kill(pid, 0) is not a probe there.

    Arguments:
        pid: [int] Process ID.

    Return:
        [bool] False only if no process has this PID.
    """

    # Only ESRCH means that the process is gone, EPERM comes from a live process of another user
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        return True

    return True


def exitIfParentGone(parent_pid, name):
    """ Exit this child process at once if its logical parent process is gone.

    The death signal (setParentDeathSignal) only comes for a parent which dies after it was armed, and its
    getppid() == 1 check misses a parent which died before that when the orphan goes to a subreaper, or
    when the OS parent is the fork server. This check of the PID recorded in the child's __init__ (which
    runs in the parent) covers that window. Call it at the top of run(), right after
    setParentDeathSignal() and initChildProcess(). POSIX only, a no-op elsewhere.

    Arguments:
        parent_pid: [int] PID of the logical parent, or None to skip the check.
        name: [str] Name of the child process for the log message.
    """

    # The probe needs POSIX and a recorded parent
    if (os.name != 'posix') or (parent_pid is None):
        return

    # Nobody is left to stop this child, so exit now, after pushing the log record out
    if not _processExists(parent_pid):
        log.warning("{:s}: parent process {:d} is gone, exiting".format(name, parent_pid))
        flushChildLogging(timeout=1.0)
        os._exit(0)


def startParentWatch(parent_pid, name, exit_flag, death_signal=False, grace=15.0, interval=1.0):
    """ Stop this child process when its logical parent is gone and the death signal does not see it.

    The death signal (setParentDeathSignal) comes when the OS parent dies. Under the 'fork' start method
    that is the logical parent, but under 'forkserver' (the default on Linux from Python 3.14) it is the
    fork server, which keeps running while any of its children runs. When StartCapture is killed, its
    capture, compression and upload processes would then keep running next to the ones of the restarted
    instance. In that case, and where the death signal is not available, a daemon thread probes the parent
    every interval seconds (this also works while the child's main thread is blocked in I/O or a long
    wait). Once the parent is gone, the thread sets the child's exit flag, so the child stops through its
    normal exit path, and exits the child after the grace period if it is still running then.

    Under 'fork' with the death signal armed, no thread is started: the signal is enough, and a thread
    would make the processes this child forks (the raw frame saver, the extractor) start from a
    multi-threaded process.

    POSIX only (os.kill(pid, 0) is not a probe on Windows), a no-op elsewhere.

    Arguments:
        parent_pid: [int] PID of the logical parent recorded in the child's __init__, or None to not watch.
        name: [str] Name of the child process for the log messages.
        exit_flag: [AtomicFlag] The child's exit flag, set when the parent is gone.

    Keyword arguments:
        death_signal: [bool] True if setParentDeathSignal() armed the death signal in this process. False by
            default.
        grace: [float] Seconds the child has to leave through its normal exit path before it is exited. 15 by
            default.
        interval: [float] Seconds between two probes of the parent. 1 by default.

    Return:
        [Thread] The watching thread, None if none was started.
    """

    # The probe needs POSIX and a recorded parent
    if (os.name != 'posix') or (parent_pid is None):
        return None

    # The death signal already covers a logical parent which is also the OS parent
    if death_signal and (os.getppid() == parent_pid):
        return None

    def _watch():
        """ Probe the parent until it is gone, then stop this process. """

        # Wait for the parent to disappear
        while _processExists(parent_pid):
            time.sleep(interval)

        # Ask the child to stop through its normal exit path
        log.warning("{:s}: parent process {:d} is gone, stopping".format(name, parent_pid))
        exit_flag.set()

        # Exit if the normal exit path did not finish in time (e.g. blocked in device I/O)
        time.sleep(grace)
        log.warning("{:s}: still running {:.0f} s after its parent was gone, exiting".format(name, grace))
        flushChildLogging(timeout=1.0)
        os._exit(0)

    # Watch from a daemon thread, which the process exit leaves behind
    watcher = threading.Thread(target=_watch, name='rms-parent-watch')
    watcher.daemon = True
    watcher.start()

    return watcher


def interruptibleWait(seconds):
    """ Wait for the specified number of seconds, but allow interruption by Ctrl+C.

    This replaces time.sleep() for long waits that should be interruptible.
    Uses threading.Event to allow immediate response to SIGINT.

    Arguments:
        seconds: [float] Number of seconds to wait.

    Returns:
        bool: True if wait completed normally, False if interrupted by Ctrl+C.
    """

    # Create a local event for this wait
    wait_event = threading.Event()

    # Save the current SIGINT handler
    original_handler = signal.signal(signal.SIGINT, signal.default_int_handler)

    # Define a handler that sets the event
    def interrupt_handler(signum, frame):
        wait_event.set()

    # Install our handler
    signal.signal(signal.SIGINT, interrupt_handler)

    try:
        # Wait for the timeout or interruption
        interrupted = wait_event.wait(timeout=seconds)

        # Restore the original handler
        signal.signal(signal.SIGINT, original_handler)

        # If interrupted, raise KeyboardInterrupt to maintain compatibility
        if interrupted:
            raise KeyboardInterrupt()

        return True

    except Exception:
        # Make sure we restore the handler even if something goes wrong
        signal.signal(signal.SIGINT, original_handler)
        raise


def runWithTimeout(func, args=(), kwargs=None, timeout=60, on_late_completion=None):
    """
    Run a function with a hard timeout using threading.

    Arguments:
        func: The function to run.
        args: Positional arguments to pass to the function.
        kwargs: Keyword arguments to pass to the function.
        timeout: Maximum time in seconds to wait for the function to complete.
        on_late_completion: Optional callable invoked in the daemon thread if the
            function completes after the caller has already timed out. Use this to
            clean up resources (e.g., closing a connection) that the function opened
            after the caller gave up.

    Return:
        A tuple of (success, result, exception):
        - success: True if function completed within timeout, False if timed out
        - result: The return value of the function (None if timed out or exception)
        - exception: The exception raised by the function (None if no exception)

    Note:
        This function uses a daemon thread that continues running even after the timeout
        expires. The timeout only allows the calling thread to proceed; it does not stop
        the underlying operation. Pass on_late_completion to clean up any resources
        the function may open after the caller has already timed out.
    """
    if kwargs is None:
        kwargs = {}

    # Results are shared with the worker thread through mutable containers. The lock makes "the
    # function completed" and "the caller gave up" mutually exclusive decisions: without it the
    # worker could finish between the caller's check and the caller setting timed_out, so neither
    # side ran on_late_completion while the caller reported a timeout (leaking e.g. an SSH client)
    result = [None]
    exception = [None]
    timed_out = [False]
    completed = threading.Event()
    state_lock = threading.Lock()

    def target():
        try:
            result[0] = func(*args, **kwargs)
        except Exception as e:
            exception[0] = e
        finally:

            # Mark the completion and read the caller's decision in one step
            with state_lock:
                completed.set()
                late = timed_out[0]

            # The caller has already given up - run the late cleanup here
            if late and (on_late_completion is not None):
                log.debug("runWithTimeout: function completed after caller timed out; running late cleanup")
                try:
                    on_late_completion()
                except Exception as e:
                    log.debug("runWithTimeout: on_late_completion failed: %s", e)

    thread = threading.Thread(target=target)
    thread.daemon = True
    thread.start()

    # Wait for completion or timeout
    completed.wait(timeout)

    # Decide under the lock, so a function finishing right now either counts as completed or sees
    # the timeout flag and runs its late cleanup
    with state_lock:

        # Function completed (possibly with exception)
        if completed.is_set():
            return (True, result[0], exception[0])

        # Timed out - flag the thread so on_late_completion fires if it finishes later
        timed_out[0] = True

    return (False, None, None)


### Safe git invocation ###

# Hosts from which RMS is allowed to fetch, i.e. hosts which are known to serve the RMS
# repositories anonymously. Remotes on any other host are skipped, as they may well be private
# forks which would ask for credentials.
GIT_ALLOWED_HOSTS = ("github.com", )

# Default timeout for git operations which touch the network [s]
GIT_NETWORK_TIMEOUT = 120

# Default timeout for purely local git operations [s]
GIT_LOCAL_TIMEOUT = 30

# Timeout of the TCP reachability pre-check performed before any network git operation [s]
GIT_REACHABILITY_TIMEOUT = 5

# Environment variables which disable every interactive prompt git or ssh might produce. Without
# these, a git operation against an unhealthy server (e.g. GitHub answering an anonymous HTTPS
# request with a 401) asks for a user name on the terminal and blocks the whole processing chain
# indefinitely.
GIT_NO_PROMPT_ENV = {

    # git >= 2.3 - fail with an error instead of asking for a user name and a password
    "GIT_TERMINAL_PROMPT": "0",

    # OpenSSH >= 8.4 - never fall back to SSH_ASKPASS
    "SSH_ASKPASS_REQUIRE": "never",

    # Do not ask for a passphrase or for a host key confirmation on ssh remotes
    "GIT_SSH_COMMAND": "ssh -oBatchMode=yes -oConnectTimeout=10",

    # Git Credential Manager, in case it is ever installed
    "GCM_INTERACTIVE": "Never",
    }

# Never pop up a helper to ask for a password, /bin/echo returns an empty string immediately. Only
# set this where /bin/echo exists, as pointing git at a missing helper only produces a warning and
# GIT_TERMINAL_PROMPT already covers that case anyway.
if os.path.exists("/bin/echo"):
    GIT_NO_PROMPT_ENV["GIT_ASKPASS"] = "/bin/echo"
    GIT_NO_PROMPT_ENV["SSH_ASKPASS"] = "/bin/echo"


class GitCommandTimeout(Exception):
    """ Raised when a git command had to be killed because it exceeded its timeout. """
    pass


def gitSafeEnv(env=None):
    """ Return a copy of the environment with all interactive git and ssh prompts disabled.

    Keyword arguments:
        env: [dict] Environment to start from. None by default, in which case os.environ is used.

    Return:
        [dict] Copy of the environment with the no-prompt variables set.
    """

    # Start from the current environment, unless another one was given
    if env is None:
        env = os.environ

    # Work on a copy, so that the environment of this process is not touched
    safe_env = dict(env)

    # Override the prompt related variables
    safe_env.update(GIT_NO_PROMPT_ENV)

    return safe_env


def disableGitPrompts():
    """ Disable interactive git and ssh prompts for this process and all its children.

        This is a process-wide safety net which also covers git invocations that do not go through
        runGitCommand, e.g. GitPython. Variables which are already set are left alone, so that a
        deliberate override from the outside still works.
    """

    # setdefault leaves any variable which is already set alone
    for name, value in GIT_NO_PROMPT_ENV.items():
        os.environ.setdefault(name, value)


def sanitiseGitUrl(url):
    """ Remove any embedded credentials from a git URL, so that it is safe to write to the log.

    Arguments:
        url: [str] URL, or any other command line argument.

    Return:
        [str] The URL with the userinfo part removed.
    """

    try:

        # Drop the userinfo part which sits between the scheme and the host
        return re.sub(r'([A-Za-z][A-Za-z0-9+.\-]*://)[^/@]+@', r'\1', url)

    except Exception:

        # Never risk writing a URL which might still hold a password
        return "[URL_REDACTED]"


def gitUrlHost(url):
    """ Extract the host name from a git remote URL.

        Handles URLs with a scheme (https://host/path, ssh://user@host:port/path) and the scp-like
        syntax (user@host:path).

    Arguments:
        url: [str] Git remote URL.

    Return:
        [str] Host name, or None for local paths and file:// URLs.
    """

    if url is None:
        return None

    url = url.strip()

    # A local repository has no host to connect to
    if not url or url.startswith("file://"):
        return None

    # Match a URL with an explicit scheme
    scheme_match = re.match(r'^[A-Za-z][A-Za-z0-9+.\-]*://([^/]+)', url)

    if scheme_match is not None:
        netloc = scheme_match.group(1)

    elif ("@" in url) and (":" in url.split("@", 1)[1]):

        # scp-like syntax, e.g. git@github.com:user/repo.git
        netloc = url.split("@", 1)[1].split(":", 1)[0]

    else:
        # A plain local path
        return None

    # Strip the userinfo part
    if "@" in netloc:
        netloc = netloc.rsplit("@", 1)[1]

    # Strip the port
    if netloc.startswith("["):

        # IPv6 literal
        netloc = netloc.split("]", 1)[0].lstrip("[")

    elif ":" in netloc:
        netloc = netloc.split(":", 1)[0]

    return netloc if netloc else None


def anonymousHttpsGitUrl(url):
    """ Convert a git remote URL into the equivalent anonymous https URL.

        Public repositories are served over plain https without any credentials, while an ssh
        remote needs a key or an agent and can block on a passphrase prompt. Rewriting the URL
        keeps the remote usable for read-only operations on checkouts which were cloned over ssh.

    Arguments:
        url: [str] Git remote URL.

    Return:
        [str] The equivalent anonymous https URL, or None if the URL cannot be used anonymously
            (a local path, or a URL which carries credentials).
    """

    if url is None:
        return None

    url = url.strip()

    # A URL without a host is a local path, which cannot be rewritten
    host = gitUrlHost(url)

    if host is None:
        return None

    if url.lower().startswith(("http://", "https://")):

        # Reject an http(s) URL which carries credentials, as it points to a private repository.
        # Note that a user name in an ssh URL is only the login name, not a credential, so this
        # check is deliberately limited to http(s).
        if re.match(r'^[A-Za-z][A-Za-z0-9+.\-]*://[^/@]+@', url) is not None:
            return None

        # A plain http(s) URL can be used as it is
        return url

    # ssh://[user@]host[:port]/path
    ssh_match = re.match(r'^ssh://(?:[^@/]+@)?[^/]+/(.+)$', url, re.IGNORECASE)

    # Keep the path and swap the transport for https
    if ssh_match is not None:
        return "https://{:s}/{:s}".format(host, ssh_match.group(1).lstrip("/"))

    # scp-like syntax, e.g. git@github.com:user/repo.git
    scp_match = re.match(r'^(?:[^@/]+@)?[^:/]+:(.+)$', url)

    if scp_match is not None:
        return "https://{:s}/{:s}".format(host, scp_match.group(1).lstrip("/"))

    # An unrecognized form, better to skip it than to guess
    return None


def gitUrlHostAndPort(url):
    """ Extract the host name and the port to connect to from a git remote URL.

    Arguments:
        url: [str] Git remote URL.

    Return:
        (host, port): [str, int] Host name and port, or (None, None) for a local path.
    """

    # A local path has neither a host nor a port
    host = gitUrlHost(url)

    if host is None:
        return None, None

    # An explicit port in the URL takes precedence
    port_match = re.search(r'^[A-Za-z][A-Za-z0-9+.\-]*://(?:[^/@]+@)?(?:\[[^\]]+\]|[^/:]+):(\d+)', url)

    if port_match is not None:
        return host, int(port_match.group(1))

    # Otherwise fall back to the default port of the scheme
    if url.lower().startswith("http://"):
        return host, 80

    if url.lower().startswith("https://"):
        return host, 443

    # Both ssh:// and the scp-like syntax go over ssh
    if url.lower().startswith("ssh://") or ("@" in url):
        return host, 22

    # Assume https for anything else
    return host, 443


def gitProxyConfigured():
    """ Check if git connects to remotes through a proxy, set either in the environment or in the global
        git configuration (http.proxy, https.proxy or a per-URL http.<url>.proxy).

        A direct connection check of the remote host says nothing in that case, as the host may only be
        reachable through the proxy.

    Return:
        [bool] True if a proxy is configured.
    """

    # The proxy variables which git (libcurl) uses for the http(s) transports
    for name in ("https_proxy", "HTTPS_PROXY", "http_proxy", "HTTP_PROXY", "all_proxy", "ALL_PROXY"):
        if os.environ.get(name, "").strip():
            return True

    # A proxy set in the git configuration. Git exits with 1 when no key matches
    try:
        returncode, stdout, _ = runGitCommand(["config", "--get-regexp", r"^https?\..*proxy$"],
                                              timeout=GIT_LOCAL_TIMEOUT)

    except Exception as e:
        log.debug("Could not read the git proxy configuration: " + repr(e))
        return False

    return (returncode == 0) and (len(stdout.strip()) > 0)


def hostReachable(host, port=443, timeout=GIT_REACHABILITY_TIMEOUT):
    """ Check that a TCP connection to the given host and port can be established.

        This is a cheap pre-check which fails fast on a DNS failure, a dead link or a blackholed
        route, so that a slow network operation is not even attempted.

        The whole attempt, including the name lookup, runs under a hard deadline. The socket timeout
        alone is not enough, as create_connection() resolves the host with a blocking getaddrinfo()
        before that timeout applies, so a stalled DNS resolver during an outage would hold the
        caller here for as long as the resolver library waits (minutes with long resolver timeouts
        or several name servers), or for good if the lookup itself hangs.

    Arguments:
        host: [str] Host name or IP address.

    Keyword arguments:
        port: [int] TCP port. 443 by default.
        timeout: [float] Deadline for the name lookup and the connection together, in seconds.

    Return:
        [bool] True if the connection succeeded.
    """

    # Without a host there is nothing to connect to
    if host is None:
        return False

    # The socket is kept in a list so that the late cleanup below can reach it
    sock_holder = [None]


    def _closeSocket():
        """ Release the socket, if one was opened. """

        if sock_holder[0] is not None:
            try:
                sock_holder[0].close()

            # Nothing more can be done with a socket which cannot be closed
            except Exception as e:
                log.debug("Could not close the socket to {:s}: {:s}".format(str(host), repr(e)))


    def _connect():
        """ Open a connection and keep the socket, only reachability matters here. """

        sock_holder[0] = socket.create_connection((host, port), timeout=timeout)


    # Run the lookup and the connection in a daemon thread with a hard deadline. A connection which
    # comes through after the deadline is closed by the late cleanup.
    completed, _, exception = runWithTimeout(_connect, timeout=timeout, on_late_completion=_closeSocket)

    # The DNS lookup or the connection did not finish in time
    if not completed:
        log.debug("Host {:s}:{:d} is not reachable: no answer within {:.1f} s".format(str(host), int(port),
            float(timeout)))
        return False

    # Always release the socket, even when the connection failed halfway through
    _closeSocket()

    # A refused connection, a DNS failure and a socket timeout are all treated the same way
    if exception is not None:
        log.debug("Host {:s}:{:d} is not reachable: {:s}".format(str(host), int(port), repr(exception)))
        return False

    return True


def killProcessGroup(proc):
    """ Kill a process and, on POSIX systems, its whole process group.

        Killing only the process itself is not enough for git, which delegates the transfer to a
        helper process (e.g. git-remote-https) that would keep the connection open.

    Arguments:
        proc: [Popen object] The process to kill.
    """

    try:

        # Kill the whole group, so that the transport helper goes down with git itself
        if (os.name == 'posix') and hasattr(os, 'killpg'):
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)

        # Windows has no process groups, so only the process itself can be killed
        else:
            proc.kill()

    except Exception:

        # The group might have already gone away, so fall back to the process itself
        try:
            proc.kill()
        except Exception:
            pass


def runGitCommand(args, cwd=None, timeout=GIT_NETWORK_TIMEOUT, network=False):
    """ Run a git command with all interactive prompts disabled and with a hard timeout.

    Arguments:
        args: [list of str] Git arguments, without the leading "git".

    Keyword arguments:
        cwd: [str] Directory in which to run the command. None by default.
        timeout: [float] Hard timeout in seconds, after which the process group is killed.
        network: [bool] True if the command touches the network, in which case git is also told to
            abort a transfer which has stalled. False by default.

    Return:
        (returncode, stdout, stderr): [int, str, str] Exit code and the decoded output.

    Raises:
        GitCommandTimeout: If the command did not finish within the timeout.
    """

    # Clear the credential helper list, so that a configured helper (store, cache, manager) cannot
    # block or supply stale credentials either
    cmd = ["git", "-c", "credential.helper="]

    if network:

        # Abort a transfer which delivers less than 1 kB/s for 30 s
        cmd += ["-c", "http.lowSpeedLimit=1000", "-c", "http.lowSpeedTime=30"]

    # Append the arguments of the actual git subcommand
    cmd += list(args)

    # Log the command with any credentials stripped out of the URLs
    log.debug("Running git command: {:s}".format(" ".join([sanitiseGitUrl(arg) for arg in cmd])))

    # Redirect the output into temporary files instead of pipes. Pipes would have to be drained
    # concurrently, otherwise a command which produces more output than the pipe buffer deadlocks.
    stdout_file = tempfile.TemporaryFile()
    stderr_file = tempfile.TemporaryFile()

    # Read stdin from /dev/null, so that a credential prompt which somehow slips past the
    # environment variables gets an immediate EOF instead of blocking forever
    devnull_file = open(os.devnull, 'r')

    # Put the child into its own process group, so that the whole group can be killed on a timeout
    popen_kwargs = {}

    # Python 3 calls setsid in the child on its own
    if sys.version_info[0] >= 3:
        popen_kwargs['start_new_session'] = True

    # On Python 2 it has to be done by hand
    elif os.name == 'posix':
        popen_kwargs['preexec_fn'] = os.setsid

    try:

        # Run git with the prompts disabled and with nothing to read on stdin
        proc = subprocess.Popen(cmd, cwd=cwd, env=gitSafeEnv(), stdin=devnull_file,
                                stdout=stdout_file, stderr=stderr_file, **popen_kwargs)

        # Poll until the command finishes or the timeout expires
        deadline = time.time() + timeout
        timed_out = False

        while proc.poll() is None:

            # The command has run for too long, take it and its transport helper down
            if time.time() > deadline:
                killProcessGroup(proc)
                proc.wait()
                timed_out = True
                break

            # Poll gently, so that waiting does not burn a core
            time.sleep(0.1)

        # Read back whatever the command managed to write
        stdout_file.seek(0)
        stderr_file.seek(0)
        stdout = stdout_file.read().decode('utf-8', 'replace')
        stderr = stderr_file.read().decode('utf-8', 'replace')

        # Report the timeout together with anything git said before it was killed
        if timed_out:
            raise GitCommandTimeout("git {:s} timed out after {:.0f} s and was killed. stderr: {:s}"
                                    .format(sanitiseGitUrl(" ".join(args)), timeout, stderr.strip()[:500]))

        return proc.returncode, stdout, stderr

    finally:

        # Release the temporary output files and the /dev/null handle
        for file_handle in (stdout_file, stderr_file, devnull_file):
            try:
                file_handle.close()
            except Exception:
                pass


# Timeout of the local git commands which read the commit of the code (s)
GIT_LOCAL_TIMEOUT = 10.0

# The tracked files whose changes make the code differ from its commit (the configuration, the mask and the
#   camera settings are tracked as well and are edited on every station)
GIT_CODE_PATHSPECS = ['*.py', '*.pyx', '*.pxd', '*.pyxbld', '*.c', '*.cpp', '*.h']

# The commit of the RMS code of this process, read once (see rmsCommit)
_RMS_COMMIT = None


def gitCommit(dir_path, timeout=GIT_LOCAL_TIMEOUT):
    """ The commit checked out in a git working tree, never failing.

    Arguments:
        dir_path: [str] Root directory of the working tree.

    Keyword arguments:
        timeout: [float] Timeout of each git command (s). GIT_LOCAL_TIMEOUT by default.

    Return:
        [str] The short hash of the commit, with '+' appended if a tracked code file (GIT_CODE_PATHSPECS)
            differs from it or if that could not be checked. 'unknown' if the directory is not the root of a
            git working tree (e.g. an installed copy inside another repository) or git could not be run.
    """

    try:

        # The root of the working tree and the commit, both in one call
        code, out, _ = runGitCommand(['-C', dir_path, 'rev-parse', '--show-toplevel', '--short', 'HEAD'],
                                     timeout=timeout)
        lines = [line.strip() for line in out.strip().splitlines()]
        if (code != 0) or (len(lines) != 2) or (not lines[1]):
            return 'unknown'

        # The directory has to be the root itself, not a directory inside some other repository
        top_level, commit = lines
        if os.path.normcase(os.path.realpath(top_level)) != os.path.normcase(os.path.realpath(dir_path)):
            return 'unknown'

        # Changes of the tracked code, staged or not (exit code 1), or a check which did not work
        code, _, _ = runGitCommand(['-C', dir_path, 'diff', '--quiet', 'HEAD', '--'] + GIT_CODE_PATHSPECS,
                                   timeout=timeout)
        if code != 0:
            commit += '+'

        return commit

    except Exception:

        # No git, a timeout or anything else: the commit is not known
        return 'unknown'


def rmsCommit():
    """ The commit of the RMS code of this process (see gitCommit), read once and kept.

    Return:
        [str] Short hash of the commit, with '+' if the code has changes, or 'unknown'.
    """

    global _RMS_COMMIT

    # Read only the first time, the code of a running process does not change
    if _RMS_COMMIT is None:
        try:
            _RMS_COMMIT = gitCommit(getRmsRootDir())
        except Exception:
            _RMS_COMMIT = 'unknown'

    return _RMS_COMMIT


### ###


def mkdirP(path):
    """ Makes a directory and handles all errors.
    """

    # Try to make a directory
    try:
        os.makedirs(path)
        return True

    # If it already exist, do nothing
    except OSError as exc:
        if exc.errno == errno.EEXIST:
            return True
        else:
            log.error("Error creating directory: " + str(exc))
            return False

    # Raise all other errors
    except Exception as e:
        log.error("Error creating directory: " + str(e))
        return False

    return False


def walkDirsToDepth(dir_path, depth=-1):
    """ Mimic os.walk, but define the maximum depth. 
    
    Arguments:
        dir_path: [str] Path to the directory.

    Keyword arguments:
        depth: [int] Maximum depth. Use -1 for no limit, in which case the function behaves the same as
            os.walk.

    Return:
        file_list: [list] List where the elements are:
            - dir_path - path to the directory
            - dir_list - list of directories in the path
            - file_list - list of files in the path
    """
    
    final_list = []
    dir_list = []
    file_list = []

    # Find all files and directories in the given path and sort them accordingly
    for entry in sorted(os.listdir(dir_path)):

        entry_path = os.path.join(dir_path, entry)

        if os.path.isdir(entry_path):
            dir_list.append(entry)

        else:
            file_list.append(entry)


    # Mimic the output of os.walk
    final_list.append([dir_path, dir_list, file_list])


    # Decrement depth for the next recursion
    depth -= 1

    # Stop the recursion if the final depth has been reached
    if depth != 0:

        # Do this recursively for all directories up to a certain depth
        for dir_name in dir_list:

            final_list_rec = walkDirsToDepth(os.path.join(dir_path, dir_name), depth=depth)

            # Add the list to the total list
            final_list += final_list_rec


    return final_list


def archiveDir(source_dir, file_list, dest_dir, compress_file, delete_dest_dir=False, extra_files=None, create_archive=True):
    """ Move the given file list from the source directory to the destination directory, compress the 
        destination directory and save it as a .bz2 file. BZ2 compression is used as ZIP files have a limit
        of 2GB in size.

    Arguments:
        source_dir: [str] Path to the directory from which the files will be taken and archived.
        file_list: [list] A list of files from the source_dir which will be archived.
        dest_dir: [str] Path to the archive directory which will be compressed.
        compress_file: [str] Name of the compressed file which will be created.

    Keyword arguments:
        delete_dest_dir: [bool] Delete the destination directory after compression. False by default.
        extra_files: [list] A list of extra files (with fill paths) which will be be saved to the night 
            archive.
        create_archive: [bool] Optional, default True, create a bz2 archive

    Return:
        archive_name: [str] If an archive was created, full name of the archive, else None.
    """

    # Make the archive directory
    mkdirP(dest_dir)

    # Copy the files from the source to the archive directory
    for file_name in file_list:

        if hasattr(shutil, "SameFileError"):
            try:
                if os.path.isfile(os.path.join(source_dir, file_name)):
                    shutil.copy2(os.path.join(source_dir, file_name), os.path.join(dest_dir, file_name))
            except shutil.SameFileError:
                pass
            except FileNotFoundError:
                log.warning('file {} not found '.format(os.path.join(source_dir, file_name)))
        else:
            try:
                shutil.copy2(os.path.join(source_dir, file_name), os.path.join(dest_dir, file_name))
            except Exception as e:
                log.warning(e)


    # Copy the additional files to the archive directory
    if extra_files is not None:
        for file_path in extra_files:

            if hasattr(shutil, "SameFileError"):
                try:
                    if os.path.isfile(file_path):
                        shutil.copy2(file_path, os.path.join(dest_dir, os.path.basename(file_path)))
                except shutil.SameFileError:
                    pass
                except FileNotFoundError:
                    log.warning('file {} not found'.format(file_path))
            else:
                try:
                    shutil.copy2(file_path, os.path.join(dest_dir, os.path.basename(file_path)))
                except Exception as e:
                    log.warning(e)

    # If create_archive is set compress the archive directory into a bz2 file
    archive_name = None
    if create_archive:
        archive_name = shutil.make_archive(os.path.join(dest_dir, compress_file), 'bztar', dest_dir, logger=log)

    # Delete the archive directory after compression
    if delete_dest_dir:
        shutil.rmtree(dest_dir)

    return archive_name




def openFileDialog(dir_path, initialfile, title, mpl, filetypes=()):
    """ Open the file dialog and close it properly, depending on the backend used. 
    
    Arguments:
        dir_path: [str] Initial path of the directory.
        initialfile: [str] Initial file to load.
        title: [str] Title of the file dialog window.
        mpl: [matplotlib instance] Instace of matplotlib import which is used to determine the used backend.
        filetypes: [list of tuples] A tuple with file type pairs to filter (label, pattern)

    Return:
        file_name: [str] Path to the chosen file.
    """

    root = tkinter.Tk()
    root.withdraw()
    root.update()

    # Open the file dialog
    file_name = filedialog.askopenfilename(initialdir=dir_path,
        initialfile=initialfile, title=title, filetypes=filetypes)
    root.update()

    if (mpl.get_backend() != 'TkAgg') and (mpl.get_backend() != 'WXAgg'):
        root.quit()
    else:
        root.destroy()


    return file_name


class SegmentedScale(mscale.ScaleBase):
    """ Segmented scale used to defining flux and ZHR on the same graph. """
    name = 'segmented'

    def __init__(self, axis, **kwargs):

        # Handle different matplotlib versions
        try:
            mscale.ScaleBase.__init__(self, axis)
        except TypeError:
            mscale.ScaleBase.__init__(axis)

        self.points = kwargs.get('points', [0, 1])
        self.lb = self.points[0]
        self.ub = self.points[-1]

    def get_transform(self):
        return self.SegTrans(self.lb, self.ub, self.points)

    def set_default_locators_and_formatters(self, axis):
        axis.set_major_locator(FixedLocator(self.points))

    def limit_range_for_scale(self, vmin, vmax, minpos):
        return max(vmin, self.lb), min(vmax, self.ub)

    class SegTrans(mtransforms.Transform):
        input_dims = 1
        output_dims = 1
        is_separable = True

        def __init__(self, lb, ub, points):
            mtransforms.Transform.__init__(self)
            self.lb = lb
            self.ub = ub
            self.points = points

        def transform_non_affine(self, a):
            masked = a # ma.masked_where((a < self.lb) | (a > self.ub), a)
            return np.interp(masked, self.points, np.arange(len(self.points)))

        def inverted(self):
            return SegmentedScale.InvertedSegTrans(self.lb, self.ub, self.points)

    class InvertedSegTrans(SegTrans):

        def transform_non_affine(self, a):
            return np.interp(a, np.arange(len(self.points)), self.points)
        
        def inverted(self):
            return SegmentedScale.SegTrans(self.lb, self.ub, self.points)


def openFolderDialog(initialdir, title, mpl):
    """ Open the file dialog and close it properly, depending on the backend used.

    Arguments:
        initialdir: [str] Initial path of the directory.
        title: [str] Title of the file dialog window.
        mpl: [matplotlib instance] Instace of matplotlib import which is used to determine the used backend.

    Return:
        file_name: [str] Path to the chosen file.
    """

    root = tkinter.Tk()
    root.withdraw()
    root.update()

    # Open the file dialog
    file_name = filedialog.askdirectory(initialdir=initialdir, title=title, mustexist=True)

    root.update()

    if (mpl.get_backend() != 'TkAgg') and (mpl.get_backend() != 'WXAgg'):
        root.quit()
    else:
        root.destroy()


    return file_name



def ping(host, count=1):
    """ Ping the host and return True if reachable. 
        Remember that a host may not respond to a ping (ICMP) request even if the host name is valid.

    Source: https://stackoverflow.com/a/32684938/6002120

    Arguments:
        host: [str] Host name or IP address.

    Return:
        [bool] True if host (str) responds to a ping request.
    """

    # Ping command count option as function of OS
    param = '-n' if platform.system().lower()=='windows' else '-c'

    # Building the command. Ex: "ping -c 1 google.com"
    command = ['ping', param, str(count), host]

    # Pinging
    return subprocess.call(command) == 0





def randomCharacters(length):
    """ Returns a random string of alphanumeric characters. """

    letters = string.ascii_lowercase + string.digits

    return ''.join(random.choice(letters) for i in range(length))




def checkListEquality(t1, t2):
    """ Given two lists or tuples, compare every element and make sure they are the same. This function takes care
        of comparing two objects attribute-wise.
    
    Arguments:
        t1: [tuple] First list or tuple.
        t2: [tuple] Second list or tuple.

    Return:
        [bool] True if equal, False otherwise.
    """

    # Check if they are tuples or lists
    if not (type(t1) is list) and not (type(t1) is tuple):
        return False

    if not (type(t2) is list) and not (type(t2) is tuple):
        return False


    # Check if they have the same length
    if len(t1) != len(t2):
        return False


    # Check them element-wise
    for e1, e2 in zip(t1, t2):

        # If they are tuples or lists, recursively check equality
        if (type(e1) is list) or (type(e1) is tuple):
            if not checkListEquality(e1, e2):
                return False


        # If the elements are instances of objects, compare their attributes
        elif hasattr(e1, '__dict__') and hasattr(e2, '__dict__'):

            # Check if they are functions or classes, compare them directly
            if (inspect.isroutine(e1) and inspect.isroutine(e2)) or \
                (inspect.isclass(e1) and inspect.isclass(e2)):

                if e1 == e2: 
                    return True
                else: 
                    return False


            # Check the dictionaries
            else:

                # If they are instances of objects, compare their attributes
                for key1 in e1.__dict__:

                    # If the other dictionary doesn't have the same keys, it's obviously not the same dict
                    if key1 not in e2.__dict__:
                        return False

                    val1 = e1.__dict__[key1]
                    val2 = e2.__dict__[key1]

                    # Check if the value is a numpy array, and check if they are the same
                    if isinstance(val1, np.ndarray):
                        if not np.array_equal(val1, val2):
                            return False

                    else:
                        # Check if the values are the same
                        if val1 != val2:
                            return False

        else:

            # If the elements are something else, compare them directly
            if e1 != e2:
                return False


    # If all checks have passes, return True
    return True



def isListKeyInDict(lst, dct):
    """ Given the list or a tuple, check if it is a key in the dictionary. Difference instances of same 
        classes are handled as well.

    Arguments:
        lst: [list or tuple] Input list.
        dct: [dict] Dictionary to be checked.

    Return:
        (status, key): [bool, obj] True if list/tuple in dictionary, False otherwise. The key for value
            retrieval will be returned as well.
    """

    # Go though the sict
    for key in dct:

        # If the list was found, return True
        if checkListEquality(lst, key):
            return True, key


    # If list was not found in the dictionary, return False
    return False, None



def listToTupleRecursive(lst):
    """ Given the list, convert it to tuples, and convert all sublists to tuples. """

    out = []

    for elem in lst:

        if (type(elem) is list) or (type(elem) is tuple):
            elem = listToTupleRecursive(elem)

        out.append(elem)

    return tuple(out)



def decimalDegreesToSexHours(val):
    """ Convert a value in decimal degrees DDD.ddd into the sexadecimal format in hours, HH, MM, SS.ss.
    
    Arguments:
        val: [float] Value in decimal degrees

    Return:
        (hh, mm, ss):
            - hh [int] Hours
            - mm [int] Minutes
            - ss [float] Seconds
    """

    val = val/15.0

    sign = np.sign(val)
    val = abs(val)
    hh = int(val)
    mm = int((val - hh)*60)
    ss = ((val - hh)*60 - mm)*60

    return sign, hh, mm, ss



def formatScientific(val, dec_places):
    """ Format a given number in the scientific notation such that it looks like e.g. 2.1 x 10^3. The
        string is returned in the LaTex format that can be given to matplotlib.

    Source: https://stackoverflow.com/questions/31453422/displaying-numbers-with-x-instead-of-e-scientific-notation-in-matplotlib/31453961

    Arguments:
        val: [float] Input value.
        dec_places: [int] Number of decimal places.

    Return:
        [str] Formatted Latex string.

    """
    
    s = '{val:0.{dec_places:d}e}'.format(val=val, dec_places=dec_places)

    # Handle NaN values
    if 'nan' in s:
        return 'NaN'

    m, e = s.split('e')

    return r'{m:s}\times 10^{{{e:d}}}'.format(m=m, e=int(e))



def roundToSignificantDigits(x, n=2):
    """ Round the number to N significant digits. """

    def _decimalPlace(x, n):
        return -int(np.floor(np.log10(x))) + (n - 1)

    def _round(x, n, dec_place=None):

        # Don't try to round zeros
        if x == 0:
            return x

        # Compute the decimal place if not given
        if dec_place is None:
            dec_place = _decimalPlace(x, n)


        return np.round(x, dec_place)


    ### Compute the decimal place to round to ###

    # Run on only one number
    if np.isscalar(x):
        out = _round(x, n)

    else:
        out = []

        # If a list is given, determine the smallest decimal place for all numbers
        for num in x:
            dec_places = [_decimalPlace(num, n) for num in x if num != 0]

        # Handle the cases when all numbers are 0
        if len(dec_places):
            # Compute the smallest decimal place
            common_dec_place = np.max(dec_places)
        else:
            common_dec_place = 0

        # Compute the rounded numbers
        for num in x:
            out.append(_round(num, n, dec_place=common_dec_place))

        out = np.array(out)

    ### ###

    return out


def isRaspberryPi():
    """ Check if the code is running on a Raspberry Pi. 
    
    Return:
        [bool] True if the code is running on a Raspberry Pi, False otherwise.
    """

    try:
        # Open a file with the RPi model name
        with open('/sys/firmware/devicetree/base/model', 'r') as m:

            if 'raspberry pi' in m.read().lower(): 
                return True               

    except FileNotFoundError:
        pass

    return False

def sanitise(unsanitised, lower = False, space_substitution = "", log_changes = False):
    """ Strictly sanitise an input string

        Return:
            [string] Sanitised string
        """

    permitted = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz1234567890_-"
    sanitised = ""
    for c in unsanitised:
        if c == " ":
            sanitised += space_substitution
        else:
            if c in permitted:
                sanitised += c
    sanitised = sanitised.lower() if lower else sanitised
    if unsanitised != sanitised and log_changes:
        log.info("String {} was sanitised to {}".format(unsanitised, sanitised))

    return sanitised



class RmsDateTime:
    """ Class to hold utcnow() wrapper function definition.
        Select the best approach to retrieve current UTC time according to Python version.
    """
    if sys.version_info[0] < 3:
        @staticmethod
        def utcnow():
            # Python 2: Use the existing utcnow, which is not timezone-aware.
            return datetime.datetime.utcnow()
    else:
        @staticmethod
        def utcnow():
            # Python 3: Get timezone-aware UTC time and then make it naive.
            return datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None)


class UTCFromTimestamp:
    """Cross-version helper to convert Unix timestamps to naive UTC datetime objects.

    - Python 2.7-3.11: uses datetime.utcfromtimestamp()
    - Python 3.12+: uses datetime.fromtimestamp(..., tz=timezone.utc).replace(tzinfo=None)
    """

    @staticmethod
    def utcfromtimestamp(timestamp):
        if sys.version_info >= (3, 12):
            # Use aware datetime then strip tzinfo to make it naive
            return datetime.datetime.fromtimestamp(
                timestamp, tz=UTCFromTimestamp._get_utc_timezone()
            ).replace(tzinfo=None)
        else:
            return datetime.datetime.utcfromtimestamp(timestamp)

    @staticmethod
    def _get_utc_timezone():
        """Safely provide UTC tzinfo across Python versions."""
        try:
            # Python 3.2+
            from datetime import timezone
            return timezone.utc
        except ImportError:
            # Python 2: no timezone support
            raise NotImplementedError(
                "timezone-aware fromtimestamp() is not supported in Python < 3.2. "
                "Use Python >= 3.12 or fallback to utcfromtimestamp()."
            )

def niceFormat(string, delim=":", extra_space=5):

    """
    Takes a string of lines such as

    key : value
    key2 : value1
    alongerkey : value2

    and formats the string so that the delimiters are all in the same column

    key        : value
    key2       : value1
    alongerkey : value2

    Args:
        string: takes a string, possibly including \n, each line of format key delimiter value
        delim: delimited between key and value default :
        extra_space: number of extra spaces between the key and the delimiter

    Returns:
        a string
    """

    max_to_delim = 0
    for line in string.splitlines():
        max_to_delim = line.find(delim) if line.find(delim) > max_to_delim else max_to_delim

    formatted_string = ""
    for line in string.splitlines():
        field_name = line.split(delim)[0].strip()
        value = line[len(field_name) + 1:]
        padding = " " * (extra_space + max_to_delim - len(field_name))
        formatted_string += "{:s}{:s}{:s} {:s}\n".format(field_name, padding, delim, value)

    return formatted_string



def getRMSStyleFileName(night_data_dir, name_suffix):

    """ Given path to a night_data_dir and a name suffix generate an RMS style file name

        e.g

        night_data_dir  :    /home/david/RMS_data/ArchivedFiles/AU0006_20240811_101142_903530
        name_suffix     :    observation_summary.txt

        yields          :   /home/david/RMS_data/ArchivedFiles/AU0006_20240811_101142_903530/
                                                    AU0006_20240811_101142_903530_observation_summary.txt


        arguments:
            night_data_dir: path to the night data directory
            suffix: suffix of the file to be created

        returns:
            full path and filename of the file to be created

    """

    return os.path.join(night_data_dir, os.path.split(night_data_dir.strip(os.sep))[1] + "_" + name_suffix)


def maxDistBetweenPoints(points_x, points_y):
    """
    Routine to calculate the maximum cartesian distance between any two points in a
    list of points

    Args:
        points_x: list of points
        points_y: list of points

    Returns:
        maximum cartesian distance between points
    """

    max_separation = 0
    for ref_x, ref_y in zip(points_x, points_y):
        min_separation = np.inf
        for x, y in zip(points_x, points_y):
            pixel_separation = ((ref_x - x) ** 2 + (ref_y - y) ** 2) ** 0.5
            if pixel_separation < min_separation and pixel_separation != 0:
                min_separation = pixel_separation
        if min_separation > max_separation:
            max_separation = min_separation

    return max_separation


def getRmsRootDir():
    """
        Return the path to the RMS root directory without importing the whole
        codebase
    """
    if sys.version_info[0] == 3:
        # Python 3.x: Use importlib to find the RMS module
        rms_spec = importlib.util.find_spec('RMS')
        if rms_spec is None or rms_spec.origin is None:
            raise ImportError("RMS module not found.")

        # Get the absolute path to the RMS root directory
        return os.path.abspath(os.path.dirname(os.path.dirname(rms_spec.origin)))
    else:
        # Python 2.7: Use pkgutil (deprecated) to locate the RMS module
        loader = pkgutil.get_loader('RMS')
        if loader is None:
            raise ImportError("RMS module not found.")

        # Get the filename associated with the loader
        rms_file = loader.get_filename()

        # Get the absolute path to the RMS root directory
        return os.path.abspath(os.path.dirname(os.path.dirname(rms_file)))


def obfuscatePassword(url):
    """
    Obfuscate the password in a given URL string if it's not empty or the default.

    This function attempts to find the password in RTSP URLs, in URL parameters or in the properties of a
    GStreamer pipeline. If a non-empty and non-default password is found, it is replaced with '****'.

    Arguments:
        url: [str] The URL string that may contain a password.

    Returns:
        str: The URL with the password obfuscated, if present and not empty or default.
             If the password is empty or 'password', the original URL is returned.
             If an error occurs during obfuscation, returns "[URL_REDACTED_DUE_TO_ERROR]".
    """
    try:

        # The password can be in front of the address (rtsp://user:password@address), a parameter of the address
        #   (user=admin&password=...), or a property of the video source (user-pw=..., also in quotes)
        patterns = [
            r'([a-z]+://[^\s/:@]*:)([^\s/]*)(?=@)',
            r'(password=)([^\s&"]*)',
            r'(\buser-pw\s*=\s*)("[^"]*"|\'[^\']*\'|\S+)'
        ]

        def hidePassword(match):

            password = match.group(2).strip('"\'')

            # Leave an empty and the default password as they are
            if password in ('', 'password'):
                return match.group(0)

            return match.group(1) + match.group(2).replace(password, '****')

        for pattern in patterns:
            url = re.sub(pattern, hidePassword, url, flags=re.IGNORECASE)

        return url

    except Exception as e:
        log.error("Error in obfuscate_password: %s", str(e))
        return "[URL_REDACTED_DUE_TO_ERROR]"


def _portableCommonpath(paths):
    """Return the longest common sub-path shared by all given paths.

    Arguments:
        paths: [list[str]] Sequence (list, tuple, etc.) of file-system
            paths to compare.

    Return:
        common_path: [str] The directory prefix common to every element in
            *paths*, or an empty string if none exists.
    """
    try:
        return os.path.commonpath(paths)          # Py 3.5+
    
    except AttributeError:
        if not paths:
            return ''
        
        split_paths = [os.path.normpath(p).split(os.sep) for p in paths]
        prefix_parts = os.path.commonprefix(split_paths)

        if not prefix_parts:
            return os.path.dirname(paths[0])      # diff drives (Windows)
        
        prefix = os.sep.join(prefix_parts)

        if not os.path.isdir(prefix):
            prefix = os.path.dirname(prefix)

        return prefix or os.path.dirname(paths[0])


def tarWithProgress(source_dir, tar_path, compression='bz2', remove_source=False, file_list=None):
    """Create a tar archive with progress feedback, verify it, and (optionally) delete the sources.

    Arguments:
        source_dir: [str | None] Directory whose entire contents will be
            archived. Ignored when *file_list* is supplied.
        tar_path: [str] Full path (including extension) where the archive
            will be written.

    Keyword arguments:
        compression: [str] Compression algorithm: 'bz2' or 'gz'.
            'bz2' by default.
        remove_source: [bool] If *True* and *file_list* is *None*, delete
            *source_dir* after the archive verifies correctly. False by
            default.
        file_list: [list[str] | None] Explicit list of file paths to
            archive. When given, the directory walk is skipped and each
            file is stored relative to their deepest common parent
            directory. None by default.

    Return:
        success: [bool] True if the archive was created **and** verified
            successfully, False otherwise.
    """
    try:
        # 1. Build list of files ------------------------------------------------
        if file_list is not None:
            files_to_archive = list(file_list)
            if not files_to_archive:
                log.error("No files given in file_list - nothing to archive")
                return False
            base_dir = _portableCommonpath(files_to_archive)
        else:
            files_to_archive = [os.path.join(r, f)
                                for r, _, fs in os.walk(source_dir)
                                for f in fs]
            base_dir = source_dir

        total_files = len(files_to_archive)
        if not total_files:
            log.info("Nothing to archive")
            return False

        log.info("Found {:d} files to archive".format(total_files))
                
        # 2. Create tarball -----------------------------------------------------
        mode = 'w:bz2' if compression == 'bz2' else 'w:gz'
        with tarfile.open(tar_path, mode) as tar:
            processed = 0
            last_pct = 0
            for fpath in files_to_archive:
                rel = os.path.relpath(fpath, base_dir)
                
                # Check if the file is outside the base directory
                if rel.startswith(os.pardir):
                    raise ValueError("{} is outside {}".format(fpath, base_dir))
                
                arcname = os.path.join(os.path.basename(base_dir), rel)
                tar.add(fpath, arcname=arcname)

                processed += 1
                pct = int(processed * 100.0/total_files)
                if pct >= last_pct + 5:
                    last_pct = (pct//5)*5
                    print("Archiving progress: {}% ({}/{})".format(
                          last_pct, processed, total_files))
        
        # 3. Verify -------------------------------------------------------------
        log.info("Verifying archive integrity...")
        read_mode = 'r:bz2' if compression == 'bz2' else 'r:gz'

        if not (os.path.exists(tar_path) and os.path.getsize(tar_path) > 0):
            log.error("Archive verification failed: file is empty or missing")
            return False

        with tarfile.open(tar_path, read_mode) as tst:
            archive_files = len(tst.getnames())
            if archive_files < total_files:
                log.error("Archive verification failed: wanted >={} files, found {}".format(
                          total_files, archive_files))
                return False
            log.info("Archive verified successfully: contains {} files".format(
                     archive_files))
            print("Archive verified successfully: contains {} files".format(
                  archive_files))

        # 4. Optional cleanup ---------------------------------------------------
        if remove_source and file_list is None and source_dir:
            log.info("Removing source directory {} ...".format(source_dir))
            shutil.rmtree(source_dir)
            log.info("Source directory removed")

        return True

    except Exception as e:
        log.error("Error creating archive: {}".format(e))
        log.error("".join(traceback.format_exception(*sys.exc_info())))
        return False

def domainWrapping(query_min, query_max, range_min, range_max):
    """ For a query in an arbitrarily ranged domain, return a query, or a pair of queries.

    For example, for degrees of longitude 0-360.
    340, 380, 0, 360 returns [[340, 360], [0, 20]]

    For degrees of latitude -90, + 90.
    70, 120, -90, 90 returns [[70, 90], [-90, -60]]

    Arguments:
        query_min: [float] Lower bound of query range.
        query_max: [float] Upper bound of query range.
        range_min: [float] Lower bound of domain range.
        range_max: [float] Upper bound of domain range.

    Return:
        [list]: a query, or a pair of queries.
    """

    if query_max < query_min:
        return [[query_min, query_max]]

    # Compensate for range_mins
    span = range_max - range_min
    query_min, query_max = (query_min - range_min) % span, (query_max - range_min) % span

    # No work to do
    if query_min < query_max:
        # Decompensate and return
        return [[range_min + query_min, range_min + query_max]]

    # Case where query_high was on the maximum range limit, avoid returning two overlapping queries
    if query_min > query_max and query_max == range_min:
        # Decompensate and return
        return [[range_min + query_min, range_max]]

    # Case where query_high was on the minimum range limit, avoid returning two overlapping queries
    if query_min > query_max and query_max == 0:
        # Decompensate and return
        return [[range_min + query_min, range_max]]

    # Case where one end was outside of range, return two queries
    elif query_min > query_max:
        q1 = [range_min + query_min, range_max]
        q2 = [range_min, range_min + query_max]
        return [q1, q2]

    # Finally return query range for the case where the full range was specified
    else:
        return [[range_min, range_max]]

def nDimensionDomainSplit(query_list):
    """For an arbitrary number of dimensions, return a cartesian product of domain wrap queries.

    For example a query between:
        160 and 200 degrees of longitude (-180 +180),
        80 and 110 degrees of latitude (-90 + 90) and
        2300 and 0100 the next day would be passed as

        [[160, 200, -180, +180], [80, 110, -90, +90], [23, 25, 0, 24]]

    and would return

        [[[160, 180], [80, 90], [23, 24]],
         [[160, 180], [80, 90], [0, 1]],
         [[160, 180], [-90, -70], [23, 24]],
         [[160, 180], [-90, -70], [0, 1]],
         [[-180, -160], [80, 90], [23, 24]],
         [[-180, -160], [80, 90], [0, 1]],
         [[-180, -160], [-90, -70], [23, 24]],
         [[-180, -160], [-90, -70], [0, 1]]]

    Only the minimum number of wrapped_queries are returned. In this case the degrees of longitude
    does not wrap around, so only 6 wrapped_queries are required for complete coverage.

        [[340, 350, 0, 360], [80, 110, -90, +90], [23, 25, 0, 24]]


        [[340, 350], [80, 90], [23, 24]]
        [[340, 350], [80, 90], [0, 1]]
        [[340, 350], [-90, -70], [23, 24]]
        [[340, 350], [-90, -70], [0, 1]]
        [[340, 360], [0, 20]]
        [[70, 90], [-90, -60]]

    Arguments:
        query_list: List of wrapped_queries in the form [[query_min, query_max], [range_min, range_max], ... ]

    Return:
        list: Cartesian product of split wrapped_queries as a list.
    """
    # Compute the split wrapped_queries for each dimension
    wrapped_queries = []
    for query in query_list:
        query_min, query_max = query[0], query[1]
        domain_low, domain_high = query[2], query[3]
        wrapped_queries.append(domainWrapping(query_min, query_max, domain_low, domain_high))

    # Produce the cartesian product across all result dimensions
    wrapped_query_list = list(itertools.product(*wrapped_queries))

    # Convert to a list
    wrapped_queries = []
    for result in wrapped_query_list:
        wrapped_queries.append(list(result))
    return wrapped_queries

def sphericalDomainWrapping(ra_min, ra_max, dec_min, dec_max,
                            ra_range_min=0, ra_range_max=360, dec_range_min=-90, dec_range_max=+90):
    """ For a query in a spherical domain, compute the queries required to cover a search space.

    Arguments:
        ra_min: [float] right ascension in degrees.
        ra_max: [float] right ascension in degrees.

    Keyword arguments:
        ra_range_min: [float] optional, default 0 right ascension in degrees domain minimum.
        ra_range_max: [float] optional, default 360 right ascension in degrees domain maximum.
        dec_range_min: [float] optional, default -90 declination in degrees domain minimum.
        dec_range_max: [float] optional, default 90 declination in degrees domain maximum.

    Return:
        [list] of queries required to cover a spherical search space.
    """

    query = []
    query.append([ra_min, ra_max, ra_range_min, ra_range_max])
    query.append([dec_min, dec_max, dec_range_min, dec_range_max])
    return nDimensionDomainSplit(query)