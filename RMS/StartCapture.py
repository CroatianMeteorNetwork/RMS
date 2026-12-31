# RPi Meteor Station
# Copyright (C) 2017 Dario Zubovic, Denis Vida
# 
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
# 
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
# 
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.

from __future__ import print_function, absolute_import

import os
import sys
import atexit
import argparse
import time
import datetime
import random
import signal
import shutil
import ctypes
import threading
import multiprocessing
import traceback


def _closeStationLockInChild(lock_file):
    """ Close the inherited lock fd in a freshly forked child (see _takeStationLock). """
    try:
        lock_file.close()
    except (IOError, OSError):
        pass


def _takeStationLock(station_id):
    """ Take the per-station single-instance flock, or exit with a clear refusal.

    The lock file lives in tempfile.gettempdir(). NOTE: under a systemd unit with
    PrivateTmp=true that is a private namespace - a service instance and a manually
    launched debug instance cannot see each other's locks and will both run. Disable
    PrivateTmp for the unit if manual runs must be excluded too.

    Return:
        [file] The open lock file handle (keep a reference for the process lifetime).
            Exits the process if the lock cannot be acquired.
    """

    import errno
    import fcntl
    import tempfile
    from multiprocessing import util as mp_util

    lock_path = os.path.join(tempfile.gettempdir(),
        'rms_startcapture_{:s}.lock'.format(station_id))

    try:
        # 'a+' never truncates, so on refusal the holder's recorded PID survives for diagnostics
        try:
            lock_file = open(lock_path, 'a+')

        # A stale lock file left by another user (e.g. a run under another account) cannot be
        #   opened for writing in the sticky /tmp, or with O_CREAT at all under
        #   fs.protected_regular. flock() works on a read-only descriptor, so take the lock
        #   through one instead of reporting a running instance forever. The holder PID in the
        #   file cannot be updated then
        except (IOError, OSError) as e:
            if e.errno not in (errno.EACCES, errno.EPERM):
                raise

            try:
                lock_file = open(lock_path, 'r')
            except (IOError, OSError) as read_err:
                if read_err.errno == errno.ENOENT:
                    raise e
                raise

        fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)

    except (IOError, OSError) as e:
        holder = ''
        try:
            with open(lock_path) as f:
                holder = f.read().strip()
        except (IOError, OSError):
            pass
        print('Another StartCapture instance appears to be running for station {:s} '
              '(lock file: {:s}{:s}; error: {!r:s}). Exiting.'.format(
                  station_id, lock_path,
                  ', holder PID {:s}'.format(holder) if holder else '', e),
              file=sys.__stderr__)
        sys.exit(1)

    # We own the lock now - record our PID (truncating only as the owner)
    try:
        lock_file.truncate(0)
        lock_file.seek(0)
        lock_file.write(str(os.getpid()))
        lock_file.flush()
    except (IOError, OSError):
        pass

    # The flock is attached to this open file description, which every child forked
    # from here on inherits. Without this, an orphaned child left behind after the
    # main process dies keeps holding the lock and every supervisor restart is
    # refused forever - the incident failure mode, inverted. Closing the inherited
    # fd right after fork leaves the parent as the sole holder, and the kernel
    # releases the flock however the parent dies.
    mp_util.register_after_fork(lock_file, _closeStationLockInChild)

    return lock_file


def _earlyStationLock():
    """ Acquire the per-station single-instance lock BEFORE the heavy imports below.

    A refused duplicate must exit here, in milliseconds, at a few MB of memory. If this
    only ran after the imports, every duplicate would first load numpy/matplotlib and
    compile Cython modules - observed in production as ~40 hung duplicates at ~700 MB
    each. Best effort: if the station ID cannot be determined from the command line, the
    full guard after config loading (acquireStationLock) still applies.
    """

    if (os.name != 'posix') or (__name__ != '__main__'):
        return None

    # Let --help through: argparse only prints and exits, no capture is started, so a
    # running station must not turn -h into an exit-1 refusal (review finding)
    if ('-h' in sys.argv[1:]) or ('--help' in sys.argv[1:]):
        return None

    import re

    # Peek at the config path from the command line without importing ConfigReader
    config_path = None
    argv = sys.argv[1:]
    for i, arg in enumerate(argv):
        if arg in ('-c', '--config') and (i + 1) < len(argv):
            config_path = argv[i + 1]
            break
        if arg.startswith('--config='):
            config_path = arg.split('=', 1)[1]
            break

    # Default deployment launches without -c and reads ./.config from the RMS
    # directory - peek there so the early lock engages for standard stations too
    if config_path is None and os.path.isfile('.config'):
        config_path = '.config'

    if (config_path is None) or (not os.path.isfile(config_path)):
        return None

    # Peek at the station ID
    try:
        with open(config_path) as f:
            match = re.search(r'^\s*stationID\s*[:=]\s*(\S+)', f.read(), re.MULTILINE | re.IGNORECASE)
    except (IOError, OSError):
        return None

    if not match:
        return None

    station_id = match.group(1).strip()

    return _takeStationLock(station_id)


# Taken at import time on purpose, and only when run as a script (see _earlyStationLock): a second
#   instance for the same station is refused before the heavy imports below cost hundreds of MB and
#   seconds of start-up. -h/--help is let through. Keep a reference for the process lifetime - the
#   kernel releases the flock on process death
_early_station_lock = _earlyStationLock()


import git
from RMS.Formats.ObservationSummary import addObsParam, getObservationSummaryDict, \
    OBSERVATION_SUMMARY_NAME_JSON, OBSERVATION_SUMMARY_WORKING_NAME_JSON

import numpy as np

# This needs to be first to set the proper matplotlib backend it needs
from Utils.LiveViewer import LiveViewer, CaptureWindows

import RMS.ConfigReader as cr
from RMS.Logger import LoggingManager, getLogger, checkLoggingHealth
from RMS.BufferedCapture import BufferedCapture
from RMS.CaptureDuration import captureDuration
from RMS.CaptureModeSwitcher import captureModeSwitcher, captureModeAt
from RMS.Compression import Compressor
from RMS.DeleteOldObservations import deleteOldObservations
from RMS.DetectStarsAndMeteors import detectStarsAndMeteors
from RMS.Formats.FFfile import validFFName
from RMS.Misc import mkdirP, RmsDateTime, UTCFromTimestamp, setMultiprocessingStartMethod, frameBufferShape, \
    disableGitPrompts, getRMSStyleFileName
from RMS.QueuedPool import QueuedPool
from RMS.Reprocess import getPlatepar, processNight, processFramesFiles, nightProcessingState, \
    readProcessingStatus, updateProcessingStatus, NIGHT_PROCESSED, NIGHT_LEGACY_PROCESSED
from RMS.RunExternalScript import runExternalScript
from RMS.FrameRequests import startFrameRequests, stopFrameRequests, finishFrameRequests, \
    captureStoppedFrameRequests, flushEndedWindows, keepFramesFrom, frameRequestsActive, \
    frameRequestsUploadEnabled
from RMS.UploadManager import SupervisedUploadManager
from RMS.EventMonitor import SupervisedEventMonitor
from RMS.DownloadMask import downloadNewMask
from RMS.Formats.ObservationSummary import startObservationSummaryReport
from Utils.AuditConfig import compareConfigs

# Flag indicating that capturing should be stopped
STOP_CAPTURE = False

# Continuous mode with a reboot after the processing: (BufferedCapture, night_data_dir) of the daytime capture
#   which runCapture leaves running while the main loop waits to reboot, None if there is none (see
#   stopPendingCapture)
REBOOT_PENDING_CAPTURE = None

# Continuous mode: the windows on the screen, open day and night
CAPTURE_WINDOWS = CaptureWindows()

# True once stopPendingCapture is registered to run at the program exit
_pending_capture_atexit = False

def breakHandler(signum, frame):
    """ Handles what happens when Ctrl+C is pressed. """
        
    global STOP_CAPTURE

    # Set the flag to stop capturing video
    STOP_CAPTURE = True

    log.info("SIGINT received. Setting STOP_CAPTURE to True")

# Save the original event for the Ctrl+C
ORIGINAL_BREAK_HANDLE = signal.getsignal(signal.SIGINT)


def setSIGINT():
    """ Set the breakHandler function for the SIGINT signal, will be called when Ctrl+C is pressed. """

    signal.signal(signal.SIGINT, breakHandler)



def resetSIGINT():
    """ Restore the original Ctrl+C action. """

    signal.signal(signal.SIGINT, ORIGINAL_BREAK_HANDLE)





# Heartbeat timeout in seconds - if no heartbeat for this long, assume capture is hung
# Set conservatively high since legitimate waits (RTSP reconnection, probing) can take time
# The heartbeat is updated during all active wait loops, so only true hangs will trigger this
HEARTBEAT_TIMEOUT = 180  # 3 minutes


# Starting the processes of the capture: first and longest wait before the next try, and the time after which it is
#   given up (s)
PROCESS_START_WAIT = 5
PROCESS_START_MAX_WAIT = 60
PROCESS_START_TIMEOUT = 1800  # 30 minutes


def acquireStationLock(config):
    """ Ensure only one StartCapture instance runs per station.

    An external supervisor that respawns stations it believes are down can otherwise pile up
    duplicate instances - observed in production, where ~40 duplicates of two wedged stations
    (~700 MB each) drove a machine into OOM. The lock is a flock() on a per-station file, so it
    is released automatically by the kernel no matter how the process dies.

    Arguments:
        config: [Config] Station config object.

    Return:
        [file or None] The open lock file handle (keep a reference for the process lifetime),
            or None on non-POSIX platforms. Exits the process if another instance holds the lock.
    """

    if os.name != 'posix':
        return None

    # The pre-import guard may have already taken the lock for this process - taking a
    # second flock on the same file from a new fd would wrongly refuse ourselves
    if _early_station_lock is not None:
        return _early_station_lock

    return _takeStationLock(str(config.stationID))


def takeSessionCut(session_cut, session_cut_time):
    """ Mark the latest capture session split (polar day or night) as handled and get its time.

    Arguments:
        session_cut: [multiprocessing.Value] Shared int, incremented by the capture mode switcher on a split.
        session_cut_time: [multiprocessing.Value] Shared double, Unix time of the last split.

    Return:
        (session_cut_handled, cut_utc): [tuple]
            - session_cut_handled: [int] Counter value to compare against to detect the next split.
            - cut_utc: [datetime] Naive UTC time of the split. The current time if the split time is not
                available.
    """

    session_cut_handled = session_cut.value

    cut_utc = None
    if (session_cut_time is not None) and (session_cut_time.value > 0):
        cut_utc = UTCFromTimestamp.utcfromtimestamp(session_cut_time.value)

    if cut_utc is None:
        cut_utc = RmsDateTime.utcnow()

    return session_cut_handled, cut_utc



def processAndUploadTimelapses(config, upload_manager, cutoff_utc=None):
    """ Make timelapses from the saved frames, archive them and put them up for upload. The frames of the ended
        requested windows are packed first, as making the timelapses can delete the frames.

    Arguments:
        config: [Config] Configuration object.
        upload_manager: [UploadManager] Upload manager, None to skip the upload.

    Keyword arguments:
        cutoff_utc: [datetime] Naive UTC time, only frames before it are used. None by default, in which
            case the frames until the end of the night just captured are used.

    Return:
        archive_paths: [list[str] | None] Archives put up for upload, None if nothing was made.
    """

    # Pack the frames of the ended requested windows before the frame cleanup can delete them. At the end of the
    #   night all their frames are on the disk; at a session split the capture goes on, so only the windows whose
    #   frames are all on the disk are packed (does nothing if the frame requests are off, never raises)
    flushEndedWindows(config, upload_manager, force=(cutoff_utc is None))

    if not config.timelapse_generate_from_frames:
        return None

    try:
        log.info("Processing frame files...")

        # The frames of the requested windows not packed yet are kept for the next cleanup
        keep_from_utc = keepFramesFrom(config)

        archive_paths = processFramesFiles(config, cutoff_utc=cutoff_utc, keep_from_utc=keep_from_utc)  # may be None
        log.info("Processing frame files done.")

    except Exception:
        log.exception("An error occurred when processing frame files!")
        archive_paths = None

    # -- enqueue & upload -----------------------------------------
    if archive_paths and upload_manager and getattr(config, 'upload_enabled', True):
        try:
            log.info("Adding file to upload list: %s", archive_paths)
            upload_manager.addFiles(archive_paths)
            log.info("File added.")

        except Exception:
            log.exception("Frames upload failed")

    return archive_paths



def splitSessionTimelapses(config, upload_manager, cutoff_utc, duration=None, keep_paths=None):
    """ Free up disk space, then make the timelapses of the frames up to a capture session split (polar day or
        night) and put them up for upload.

    The space is freed before the timelapses are made. When space is short, the cleanup deletes the frame
    archives with the oldest dates first, and the timelapses of a backlog of frames (e.g. after an outage)
    would be the oldest ones - they would be deleted before they were uploaded.

    Arguments:
        config: [Config] Configuration object.
        upload_manager: [UploadManager] Upload manager, None to skip the upload.
        cutoff_utc: [datetime] Naive UTC time of the split, only frames before it are used.

    Keyword arguments:
        duration: [float] Duration of the next capture in seconds, passed to deleteOldObservations. None by
            default.
        keep_paths: [list] Night directories and archives which must not be deleted, passed to
            deleteOldObservations. None by default.

    Return:
        space_ok: [bool] True if there is enough disk space to continue capturing.
    """

    log.info('Freeing up disk space...')
    space_ok = deleteOldObservations(config.data_dir, config.captured_dir, config.archived_dir, config,
        duration=duration, keep_paths=keep_paths)

    processAndUploadTimelapses(config, upload_manager, cutoff_utc=cutoff_utc)

    # Making the timelapses deletes the source frames, so try again if there was not enough space before
    if not space_ok:
        log.info('Freeing up disk space again after making the timelapses...')
        space_ok = deleteOldObservations(config.data_dir, config.captured_dir, config.archived_dir, config,
            duration=duration, keep_paths=keep_paths)

    return space_ok



def wait(duration, compressor, buffered_capture, video_file, daytime_mode=None, session_cut=None,
    session_cut_handled=None, mode_at_start=None):
    """ The function will wait for the specified time, or it will stop when Enter is pressed. If no time was
        given (in seconds), it will wait until Enter is pressed. Additionally, it will also stop when the camera mode
        (day/night) changes, in case of continuous capture mode.

    Arguments:
        duration: [float] Time in seconds to wait
        compressor: [Compressor] compressor process object
        buffered_capture: [BufferedCapture] buffered capture process object
        video_file: [str] Path to the video file, if it was given as the video source.
        daytime_mode: [multiprocessing.Value] shared boolean variable to keep track of camera day/night mode switching. None by default.
        session_cut: [multiprocessing.Value] shared int, incremented by the capture mode switcher when the
            capture session should be split during polar day or night. None by default.
        session_cut_handled: [int] Value of session_cut when the last split was handled.
        mode_at_start: [bool] Camera mode the capture session was started in, a switch is reported if the mode
            differs from it, also if it already differed when wait() was called. None (by default) to take the
            mode at the call.

    Return:
        [str] Reason for exit: "normal", "capture_died", "capture_hung", "compressor_died", "mode_switch",
            "session_cut"
    """

    global STOP_CAPTURE


    log.info('Press Ctrl+C to stop capturing...')
    log.info('WATCHDOG: Monitoring capture process (daytime_mode={})'.format(
        daytime_mode.value if daytime_mode is not None else None))

    # Get the time of capture start
    time_start = RmsDateTime.utcnow()

    # Remember the initial camera mode value
    if (daytime_mode is not None) and (mode_at_start is not None):
        daytime_mode_prev = mode_at_start
    elif daytime_mode is not None:
        daytime_mode_prev = daytime_mode.value
    else:
        daytime_mode_prev = False

    # Track last watchdog log time to avoid spamming
    last_watchdog_log = 0

    while True:

        # Sleep for a short interval
        time.sleep(1)

        # Periodic watchdog status log (every 60 seconds)
        now = time.time()
        if now - last_watchdog_log >= 60:
            bc_alive = buffered_capture.is_alive() if buffered_capture else None
            comp_alive = compressor.is_alive() if compressor else None
            log.debug('WATCHDOG: Status check - capture_alive={}, compressor_alive={}, daytime_mode_prev={}'.format(
                bc_alive, comp_alive, daytime_mode_prev))
            last_watchdog_log = now

            # Verify the logging pipeline is alive and draining, and restart it if it wedged.
            # A wedged pipeline makes the station silently log-dark while it keeps running,
            # which also fools external monitors into respawning duplicate instances
            try:
                checkLoggingHealth()
            except Exception as e:
                # Bypass the stream redirect: with log_stdout, plain print() goes into the
                # very pipeline whose failure is being reported (review finding)
                print('WATCHDOG: logging health check failed: {}'.format(e),
                      file=sys.__stderr__)


        # Break in case camera modes switched
        if (daytime_mode is not None) and (daytime_mode_prev != daytime_mode.value):
            return "mode_switch"

        # Break in case the capture session should be split (polar day or night, no mode switches)
        if (session_cut is not None) and (session_cut.value != session_cut_handled):
            return "session_cut"


        # If the compressor has died, restart capture
        # This will not be checked during daytime
        if (not daytime_mode_prev) and (compressor is not None) and (not compressor.is_alive()):
            log.info('The compressor has died, restarting the capture!')
            return "compressor_died"


        # WATCHDOG: If the capture process has died unexpectedly, signal for restart
        # This can happen if the process is killed by OOM or crashes in native code
        # Note: This check runs in BOTH daytime and nighttime modes
        if (buffered_capture is not None) and (not buffered_capture.is_alive()):
            # Only restart if the exit wasn't intentional
            try:
                exit_was_set = buffered_capture.exit.is_set()
            except Exception as e:
                log.warning('WATCHDOG: Could not check exit flag ({}), assuming crash'.format(e))
                exit_was_set = False

            if not exit_was_set:

                # Report how it died. A negative exit code is minus the signal that killed it: -11
                # SIGSEGV and -6 SIGABRT are crashes in native code, -9 SIGKILL is an outside kill
                # (most likely the OOM killer). A positive code means run() returned without the exit
                # flag set.
                try:
                    code = buffered_capture.exitcode
                except Exception:
                    code = None

                if code is not None and code < 0:
                    cause = 'killed by signal {:d}{:s}'.format(
                        -code, {11: ' (SIGSEGV)', 6: ' (SIGABRT)', 9: ' (SIGKILL)',
                                15: ' (SIGTERM)'}.get(-code, ''))
                else:
                    cause = 'exit code {}'.format(code)

                log.warning('WATCHDOG: BufferedCapture process died unexpectedly (%s)! '
                            'Signaling for restart...', cause)
                return "capture_died"
            else:
                log.debug('WATCHDOG: BufferedCapture process exited intentionally (exit flag was set)')


        # WATCHDOG: Check heartbeat to detect hung processes
        # This catches cases where the process is alive but stuck (deadlock, infinite loop, etc.)
        # Note: This check runs in BOTH daytime and nighttime modes
        if (buffered_capture is not None) and buffered_capture.is_alive():
            if hasattr(buffered_capture, 'heartbeat') and buffered_capture.heartbeat.value > 0:
                heartbeat_age = time.time() - buffered_capture.heartbeat.value
                if heartbeat_age > HEARTBEAT_TIMEOUT:

                    # Re-read before declaring the process hung: on 32-bit ARM a
                    # c_double store is two word accesses, and a read torn across
                    # the writer's update can look up to ~1024 s stale (the low
                    # mantissa words of an epoch-magnitude double). A single
                    # confirming re-read after a short sleep eliminates acting on
                    # a torn value - a genuinely hung process stays stale on both
                    # reads (review finding).
                    time.sleep(0.1)
                    heartbeat_age = time.time() - buffered_capture.heartbeat.value
                    if heartbeat_age > HEARTBEAT_TIMEOUT:
                        log.warning('WATCHDOG: BufferedCapture heartbeat stale ({:.1f}s old, timeout={:d}s)! Process appears hung...'.format(
                            heartbeat_age, HEARTBEAT_TIMEOUT))
                        return "capture_hung"


        # If some wait time was given, check if it passed
        if duration is not None:

            time_elapsed = (RmsDateTime.utcnow() - time_start).total_seconds()

            # If the total time is elapsed, break the wait
            if time_elapsed >= duration:
                return "normal"


        if STOP_CAPTURE:
            return "normal"


        # If a video is given, quit when the video is done
        if video_file is not None:
            if buffered_capture.exit.is_set():
                return "normal"



def findResumeDir(config, current_time=None):
    """ Find the capture directory which a resumed capture (-r option) has to continue: the latest one of this
        station, if it was started in the current night. The directory of an earlier night is never continued,
        as the new data would be archived and uploaded under the date of that night (issue #568).

    Arguments:
        config: [Config] Configuration object.

    Keyword arguments:
        current_time: [datetime] Time of the resumed capture (UTC). None by default, the current time is used.

    Return:
        [str] Full path to the capture directory, None if there is no directory to continue.
    """

    if current_time is None:
        current_time = RmsDateTime.utcnow()

    capturedfiles_path = os.path.join(os.path.abspath(config.data_dir), config.captured_dir)

    if not os.path.isdir(capturedfiles_path):
        return None

    # Take the latest directory by the start time in its name. The modification time is not used, as it changes
    #   when an older night is reprocessed or cleaned up
    latest_start, latest_dir = None, None
    for dir_name in os.listdir(capturedfiles_path):

        try:
            dir_start = datetime.datetime.strptime(dir_name, str(config.stationID) + "_%Y%m%d_%H%M%S_%f")
        except ValueError:
            continue

        dir_path = os.path.join(capturedfiles_path, dir_name)
        if os.path.isdir(dir_path) and ((latest_start is None) or (dir_start > latest_start)):
            latest_start, latest_dir = dir_start, dir_path

    if latest_dir is None:
        return None

    # Find when the night of the directory ends. A capture starts right at the sunset, so look a minute later. A
    #   capture of a given duration can also start during the day, it is then continued until the sunset
    night_time = latest_start + datetime.timedelta(minutes=1)
    next_start, duration = captureDuration(config.latitude, config.longitude, config.elevation,
        current_time=night_time, continuous_capture=config.continuous_capture)

    if isinstance(next_start, bool):
        session_end = night_time + datetime.timedelta(seconds=duration)
    else:
        session_end = next_start

    if current_time >= session_end:
        log.info("The latest capture directory {:s} is not from the current night".format(latest_dir))
        return None

    return latest_dir



def makeNightDataDir(config):
    """ Make a new capture directory for a night, named after the current time, and copy the used config file
        into it.

    Arguments:
        config: [Config] Configuration object.

    Return:
        night_data_dir: [str] Full path to the new capture directory.
    """

    # Create a new directory for captured files based on the current time
    night_data_dir_name = str(config.stationID) + '_' + RmsDateTime.utcnow().strftime('%Y%m%d_%H%M%S_%f')

    # Full path to the new data directory
    night_data_dir = os.path.join(os.path.abspath(config.data_dir), config.captured_dir, night_data_dir_name)

    # Make a directory for the next capture
    mkdirP(night_data_dir)

    log.info('New data directory: {}'.format(night_data_dir))

    # Copy the used config file to the capture directory
    if os.path.isfile(config.config_file_name):
        try:
            shutil.copy2(config.config_file_name, os.path.join(night_data_dir, ".config"))
        except:
            log.error("Cannot copy the config file to the capture directory!")

    return night_data_dir



def startWithRetry(start_func, name):
    """ Start a process of the capture, and try again if the system refuses to start it, e.g. when a computer
        with little memory is short of it for a moment ("Cannot allocate memory"). Nobody restarts an unattended
        station, so without this one refused start would cost the whole night.

        The waits between the tries get longer. After PROCESS_START_TIMEOUT, or once the capture is stopped
        with Ctrl+C, the error is raised.

    Arguments:
        start_func: [function] Function without arguments which starts the process. It is called again after a
            failure.
        name: [str] Name of the process for the log.

    Return:
        [object] What start_func returned.
    """

    first_try = time.monotonic()
    wait_time = PROCESS_START_WAIT
    failures = 0

    while True:

        # A refused start raises an OSError, or an EOFError if the helper process which starts the others
        #   (forkserver) or holds the queues (multiprocessing manager) died while it was starting
        try:
            result = start_func()

        except (OSError, EOFError) as e:

            failures += 1
            elapsed = time.monotonic() - first_try

            if STOP_CAPTURE or (elapsed >= PROCESS_START_TIMEOUT):
                log.error('Starting the {:s} failed, giving up after {:.0f} s: {:s}'.format(
                    name, elapsed, repr(e)))
                raise

            log.warning('Starting the {:s} failed, trying again in {:.0f} s: {:s}'.format(
                name, wait_time, repr(e)))

            sleepUnlessStopped(wait_time)
            wait_time = min(2*wait_time, PROCESS_START_MAX_WAIT)

        else:

            # Leave the lost time in the log
            if failures > 0:
                log.warning('The {:s} was started after {:d} failed tries, {:.0f} s late'.format(
                    name, failures, time.monotonic() - first_try))

            return result



def startNightDetector(config, night_data_dir, duration, nodetect=False, detect_end=False,
    resume_capture=False):
    """ Start the detection of a night capture into the given directory.

    Arguments:
        config: [Config] Configuration object.
        night_data_dir: [str] Full path to the capture directory of the night.
        duration: [float] Duration of the capture in seconds, None if not known.

    Keyword arguments:
        nodetect: [bool] If True, detection will not be performed. False by default.
        detect_end: [bool] If True, detection will be performed at the end of the night. False by default.
        resume_capture: [bool] If True, the FF files already in the directory are queued for detection. False
            by default.

    Return:
        detector: [QueuedPool] The running detector, None if detection is off.
    """

    # Check if the detection should be performed or not
    if nodetect:
        detector = None

    else:

        delay_detection = None

        if detect_end:

            # Delay detection until the end of the night
            if duration is not None:
                delay_detection = duration

            # Continuous capture has no duration, it switches to daytime mode at the end of the night
            #   instead, so wait until then. Not during polar day or night, when there is no such switch
            elif config.continuous_capture:

                now_utc = RmsDateTime.utcnow()
                daytime, next_change, _ = captureModeAt(config, now_utc)

                if (not daytime) and (next_change is not None):
                    delay_detection = max(0.0, (next_change - now_utc).total_seconds())
                    log.info('postprocess_at_end: holding detection for {:.2f} h, until daytime '
                        'mode'.format(delay_detection/3600))

                else:
                    log.info('postprocess_at_end: no switch to daytime mode ahead, detecting during '
                        'capture')

        if delay_detection is None:

            # Delay the detection for 2 minutes after capture start (helps stability)
            delay_detection = 120


        # Add an additional postprocessing delay
        delay_detection += config.postprocess_delay


        # Set a flag file to indicate that previous files are being loaded (if any)
        capture_resume_file_path = os.path.join(config.data_dir, config.capture_resume_flag_file)
        with open(capture_resume_file_path, 'w') as f:
            pass

        # Initialize the detector. Giving the config gives the workers the same RMS-only log filter
        #   as the other children, so third-party DEBUG records stay out of the bounded queue. Creating the
        #   detector starts the process which holds its queues, and startPool() starts the worker. The workers
        #   get the config for the detection once, and not with the job of every file
        detector = startWithRetry(lambda: QueuedPool(detectStarsAndMeteors, cores=1, log=log,
            delay_start=delay_detection, backup_dir=night_data_dir, input_queue_maxsize=None,
            func_kwargs={'config': config}, config=config, backup_tag=config.settings_digest), 'detector')
        startWithRetry(detector.startPool, 'detection worker')


        # If the capture is being resumed into the directory, load all previously saved FF files
        if resume_capture:

            # Load all processed FF files
            for i, ff_name in enumerate(sorted(os.listdir(night_data_dir))):

                # Every 50 files loaded, update the flag file
                if i%50 == 0:
                    with open(capture_resume_file_path, 'a') as f:
                        f.write("{:d}\n".format(i))


                # Check if the file is a valid FF files
                ff_path = os.path.join(night_data_dir, ff_name)
                if os.path.isfile(ff_path) and (str(config.stationID) in ff_name) and validFFName(ff_name):

                    # Add the FF file to the detector
                    detector.addJob([night_data_dir, ff_name], wait_time=0.005)
                    log.info("Added existing FF files for detection: {:s}".format(ff_name))


        # Remove the flag file
        if os.path.isfile(capture_resume_file_path):
            try:
                os.remove(capture_resume_file_path)
            except:
                log.error("There was an error during removing the capture resume flag file: " \
                    + capture_resume_file_path)

        # A camera without a platepar calibrates itself on the stars of the detection during the night
        if not detect_end:
            startNightCalibration(config, night_data_dir)

    return detector


# The automatic calibrations of the nights running next to the capture, by night directory
NIGHT_CALIBRATIONS = {}


def startNightCalibration(config, night_data_dir):
    """ Start the automatic calibration of the night (RMS.Astrometry.NightCalibration) if it is enabled and the
        camera has no platepar, or the calibration of this night is unfinished (the capture was restarted). It reads
        the stars of the detection as the detection runs.

    Arguments:
        config: [Config] Configuration.
        night_data_dir: [str] Full path to the capture directory of the night.

    Return:
        None
    """

    if not config.auto_calibration:
        return

    from RMS.Astrometry.NightCalibration import NightCalibrationProcess, installPath, readState

    # Only a camera without a platepar, or one whose calibration of this night was started and isn't done (the
    #   capture was restarted after the first platepar was installed)
    state = readState(night_data_dir)
    unfinished = (state.get('installed') is not None) and (not state.get('done'))
    has_platepar = os.path.isfile(installPath(config)) \
        or os.path.isfile(os.path.join(night_data_dir, config.platepar_name))
    if has_platepar and (not unfinished):
        return

    # The calibration never stops the capture
    try:
        NIGHT_CALIBRATIONS[night_data_dir] = NightCalibrationProcess(config, night_data_dir)
    except Exception as e:
        log.warning("The automatic calibration of the night could not be started: {:s}".format(repr(e)))


def stopNightCalibration(night_data_dir):
    """ Stop the automatic calibration of a night at the end of its capture, if it runs.

    Arguments:
        night_data_dir: [str] Full path to the capture directory of the night.

    Return:
        None
    """

    calibration = NIGHT_CALIBRATIONS.pop(night_data_dir, None)
    if calibration is None:
        return

    try:
        calibration.stop()
    except Exception as e:
        log.warning("The automatic calibration of the night could not be stopped: {:s}".format(repr(e)))



def refitCalibration(config):
    """ The periodic refit of the automatic calibration on the recent nights (see
        RMS.Astrometry.NightCalibration.periodicRefit), if it is enabled. Ctrl+C ends it.

    Arguments:
        config: [Config] Configuration.

    Return:
        None
    """

    if not config.auto_calibration:
        return

    # The calibration never stops the capture
    try:
        from RMS.Astrometry.NightCalibration import periodicRefit
        periodicRefit(config, stopped=lambda: STOP_CAPTURE)
    except Exception:
        log.warning("The periodic refit of the automatic calibration failed", exc_info=True)



def startNightCompressor(config, night_data_dir, frame_buffers, detector, duration, video_file=None):
    """ Start the compression of a night capture into the given directory.

    Arguments:
        config: [Config] Configuration object.
        night_data_dir: [str] Full path to the capture directory of the night.
        frame_buffers: [tuple] Shared frame buffers and their start times as given to BufferedCapture,
            (array1, start_time1, array2, start_time2).
        detector: [QueuedPool] Detector the compressed files are queued to, None if detection is off.
        duration: [float] Duration of the capture in seconds, None if not known.

    Keyword arguments:
        video_file: [str] Path to the video file, if it was given as the video source. None by default.

    Return:
        compressor: [Compressor] The running compressor.
    """

    sharedArray, startTime, sharedArray2, start_time2 = frame_buffers

    # Initialize compression
    compressor = Compressor(night_data_dir, sharedArray, startTime, sharedArray2, start_time2, config,
        detector=detector)

    # Start the compressor first, the observation summary report can take a while (it queries the camera)
    startWithRetry(compressor.start, 'compressor')

    # Open the observation summary report
    if video_file is None:
        log.info(startObservationSummaryReport(config, night_data_dir, duration, force_delete=False))

    return compressor



def startNightCompression(config, night_data_dir, frame_buffers, duration, nodetect=False, detect_end=False,
    resume_capture=False, video_file=None):
    """ Start the detection and the compression of a night capture into the given directory.

    Arguments:
        config: [Config] Configuration object.
        night_data_dir: [str] Full path to the capture directory of the night.
        frame_buffers: [tuple] Shared frame buffers and their start times as given to BufferedCapture,
            (array1, start_time1, array2, start_time2).
        duration: [float] Duration of the capture in seconds, None if not known.

    Keyword arguments:
        nodetect: [bool] If True, detection will not be performed. False by default.
        detect_end: [bool] If True, detection will be performed at the end of the night. False by default.
        resume_capture: [bool] If True, the FF files already in the directory are queued for detection. False
            by default.
        video_file: [str] Path to the video file, if it was given as the video source. None by default.

    Return:
        (detector, compressor): [QueuedPool, Compressor] The detector (None if detection is off) and the
            running compressor.
    """

    # The detector is started first, the compressor queues the compressed files to it
    detector = startNightDetector(config, night_data_dir, duration, nodetect=nodetect, detect_end=detect_end,
        resume_capture=resume_capture)

    compressor = startNightCompressor(config, night_data_dir, frame_buffers, detector, duration,
        video_file=video_file)

    return detector, compressor



def stopStartedNight(next_night):
    """ Stop the compression of a night which was started at a polar night split, when the capture ends
        before that night was taken over by the capture loop. The night was not processed, so it is
        reprocessed on the next startup.

    Arguments:
        next_night: [tuple] (night_data_dir, detector, compressor) of the started night, or None.
    """

    if next_night is None:
        return

    night_data_dir, _, compressor = next_night

    log.info('Stopping the compression of the night started at the split: {}'.format(night_data_dir))
    compressor.stop()



def stopRemainingCapture(bc, frame_worker):
    """ Stop the capture before the program exits, if it is still running. In the continuous mode it goes on while
        the data of a session is processed, and the program would wait for the end of its process forever.

    Arguments:
        bc: [BufferedCapture] The capture, which may be stopped already.
        frame_worker: [FrameRequestWorker] Worker which packs the requested frames, or None.
    """

    if not bc.is_alive():
        return

    log.info('Ending capture...')
    dropped_frames = bc.stopCapture()
    log.info('Total number of dropped frames: ' + str(dropped_frames))

    # The last frames were written before the capture ended
    captureStoppedFrameRequests(frame_worker)



def addCaptureFrameCounts(obs_dict, bc, dropped_frames):
    """ Record the frame counts of the stopped capture in the observation summary: the dropped frames, and the
        late frames if the capture measured them (OpenCV backend only, whose frame times are the read times).

    Arguments:
        obs_dict: [dict] Observation summary dictionary.
        bc: [BufferedCapture] The stopped capture.
        dropped_frames: [int] Number of dropped frames, as returned by bc.stopCapture().
    """

    addObsParam(obs_dict, "dropped_frames", dropped_frames)

    # The late frames are measured only with the OpenCV backend (-1 otherwise)
    late_frames = bc.late_frames.value
    if late_frames >= 0:
        log.info('Total number of late frames: ' + str(late_frames))
        addObsParam(obs_dict, "late_frames", late_frames)


def stopPendingCapture():
    """ Stop the capture which runCapture left running for the reboot after the processing (continuous
        mode), if there is one, and record its dropped frame count in the observation summary. Calling it
        again does nothing.
    """

    global REBOOT_PENDING_CAPTURE

    # Nothing left running
    if REBOOT_PENDING_CAPTURE is None:
        return

    bc, night_data_dir = REBOOT_PENDING_CAPTURE
    REBOOT_PENDING_CAPTURE = None

    log.info('Ending capture before reboot...')

    try:
        dropped_frames = bc.stopCapture()
        log.info('Total number of dropped frames: ' + str(dropped_frames))

        # Record the dropped frame count in the observation summary, same as the normal stop path. Not once
        #   the night was finalized (final summary written, working one removed): the summary is archived
        #   already, and the write would only leave an orphaned working summary behind
        finalized = os.path.isfile(getRMSStyleFileName(night_data_dir, OBSERVATION_SUMMARY_NAME_JSON)) \
            and (not os.path.isfile(getRMSStyleFileName(night_data_dir, OBSERVATION_SUMMARY_WORKING_NAME_JSON)))

        if not finalized:
            obs_dict = getObservationSummaryDict(night_data_dir)
            addCaptureFrameCounts(obs_dict, bc, dropped_frames)

    except Exception:
        log.exception('Stopping the capture before the reboot failed')



def runCapture(config, duration=None, video_file=None, nodetect=False, detect_end=False, \
    upload_manager=None, eventmonitor=None, resume_capture=False, daytime_mode=None, camera_mode_switch_trigger=None,
    session_cut=None, session_cut_time=None):
    """ Run capture and compression for the given time.given
    
    Arguments:
        config: [config object] Configuration read from the .config file.

    Keyword arguments:
        duration: [float] Time in seconds to capture. None by default.
        video_file: [str] Path to the video file, if it was given as the video source. None by default.
        nodetect: [bool] If True, detection will not be performed. False by default.
        detect_end: [bool] If True, detection will be performed at the end of the night, when capture
            finishes. False by default.
        upload_manager: [UploadManager object] A handle to the UploadManager, which handles uploading files to
            the central server. None by default.
        eventmonitor: [EventMonitor object]. Event monitor object. None by default.
        resume_capture: [bool] Resume capture in the last data directory in CapturedFiles, if it is from the
            current night. False by default.
        daytime_mode: [multiprocessing.Value] shared boolean variable to keep track of camera day/night mode switching. None by default.
        session_cut: [multiprocessing.Value] shared int, incremented by the capture mode switcher when the
            capture session should be split once a day during polar day or night (continuous capture only).
            None by default.
        session_cut_time: [multiprocessing.Value] shared double, Unix time of the last session split.

    Return:
        night_archive_dir: [str] Path to the archive folder of the processed night.
    """

    global STOP_CAPTURE, REBOOT_PENDING_CAPTURE, _pending_capture_atexit


    # Check if resuming capture to the last capture directory
    night_data_dir_name = None
    if resume_capture:

        log.info("Resuming capture in the last capture directory...")

        # Find the directory of the current night, which was interrupted
        night_data_dir = findResumeDir(config)

        if night_data_dir is None:
            log.info("No capture directory of the current night could be found! Creating a new one...")

        else:
            night_data_dir_name = os.path.basename(night_data_dir)
            log.info("Previous capture directory found: {:s}".format(night_data_dir))


    # Make a name for the capture data directory
    if night_data_dir_name is None:

        # Create a directory for captured files based on the current time
        if video_file is None:
            night_data_dir_name = str(config.stationID) + '_' \
                + RmsDateTime.utcnow().strftime('%Y%m%d_%H%M%S_%f')

        # If a video file is given, take the folder name from the video file
        else:
            night_data_dir_name = os.path.basename(video_file[:-4])

        # Full path to the data directory
        night_data_dir = os.path.join(os.path.abspath(config.data_dir), config.captured_dir, \
            night_data_dir_name)

    # Full path to the time files directories
    if config.save_frame_times:
        ft_file_dir = os.path.join(os.path.abspath(config.data_dir), config.times_dir)

    # Full path to the saved frames directory
    if config.save_frames:
        saved_frames_dir = os.path.join(os.path.abspath(config.data_dir), config.frame_dir)
    else:
        saved_frames_dir = None

    # Full path to the video files
    if config.raw_video_save:
        saved_video_dir = os.path.join(os.path.abspath(config.data_dir), config.video_dir)
    else:
        saved_video_dir = None


    # Add a note about Patreon supporters
    print("################################################################")
    print("Thanks to our Patreon supporters in the 'Dinosaur Killer' class:")
    print("- Myron Valenta")
    print("And thanks to our Patreon supporters in the 'Bolide' class:")
    print("- David Attreed")
    print("https://www.patreon.com/globalmeteornetwork")
    print("\n\n\n" \
        + "       .:'       .:'        .:'       .:'  \n"\
        + "   _.::'     _.::'      _.::'     _.::'    \n"\
        + "  (_.'      (_.'       (_.'      (_.'      \n"\
        + "                         __                \n"\
        + "                        / _)               \n"\
        + "_\\/_          _/\\/\\/\\_/ /             _\\/_ \n"\
        + "/o\\         _|         /              //o\\ \n"\
        + " |         _|  (  | (  |                |  \n"\
        + "_|____    /__.-'|_|--|_|          ______|__\n")
    print("################################################################")

    # Add a note about deceased members
    print()
    print("In memory of Global Meteor Network members:")
    print("- Dr. Daniel A. Klinglesmith III (d. 2019)")
    print("- Martin Richmond-Hardy (d. 2023)")
    print("- Rajko Susanj (d. 2023)")
    print("- Zoran Dragic (d. 2025)")
    print("- Romke Schievink (d. 2025)")
    print("- Seppe Canonaco (d. 2025)")
    print("- Simon Lewis (d. 2026)")
    print("- William Harvey (d. 2026)")
    print()
    print("Memento mori")
    print("Each of us, a fleeting flame")
    print("Yet our paths remain.")
    print()
    print("################################################################")

    # Make a directory for the night - if currently in night capture mode
    in_night_capture = (daytime_mode is None) or (not daytime_mode.value)
    if (not config.continuous_capture) or in_night_capture:
        mkdirP(night_data_dir)
        log.info('Data directory: {}'.format(night_data_dir))

    # Make a directory for the time files if configured
    if config.save_frame_times:
        mkdirP(ft_file_dir)
        log.info('Saved FT files directory: {}'.format(ft_file_dir))

    # Make a directory for the saved frames
    if saved_frames_dir is not None:
        mkdirP(saved_frames_dir)
        log.info('Saved frames directory: {}'.format(saved_frames_dir))

    # Make a directory for the saved videos
    if saved_video_dir is not None:
        mkdirP(saved_video_dir)
        log.info('Saved videos directory: {}'.format(saved_video_dir))

    # Copy the used config file to the capture directory
    if os.path.isfile(config.config_file_name) and os.path.isdir(night_data_dir):
        try:
            # Get the name of the originating config file
            config_file_name = os.path.basename(config.config_file_name)

            # Copy the config file to the capture directory
            shutil.copy2(config.config_file_name, os.path.join(night_data_dir, config_file_name))

        except:
            log.error("Cannot copy the config file to the capture directory!")

    # Audit config file
    try:
        log.info(compareConfigs(config.config_file_name,
                                os.path.join(config.rms_root_dir, ".configTemplate"),
                                os.path.join(config.rms_root_dir, "RMS/ConfigReader.py")))
    except Exception as e:
        log.debug('Could not generate config audit report:' + repr(e))

    # Check for and get an updated mask
    if config.mask_download_permissive:
        downloadNewMask(config)

    # Get the platepar file
    platepar, platepar_path, platepar_fmt = getPlatepar(config, night_data_dir)

    # If the platepar is not none, set the FOV from it
    if platepar is not None:
        config.fov_w = platepar.fov_h
        config.fov_h = platepar.fov_v
        

    # Continuous mode: open the windows, new ones if the capture starts again. Before the frame buffers are made, as
    #   a window opened later would keep their memory. The live window needs live.jpg, and the capture gets a copy of
    #   the config when it starts
    if config.continuous_capture:

        if config.live_maxpixel_enable:
            config.live_jpg = True

        CAPTURE_WINDOWS.close()
        CAPTURE_WINDOWS.open(config)


    log.info('Initializing frame buffers...')
    ### For some reason, the RPi 3 does not like memory chunks which size is the multiplier of its L2
    ### cache size (512 kB). When such a memory chunk is provided, the compression becomes 10x slower
    ### then usual. We are applying a dirty fix here where we just add an extra image row and column
    ### if such a memory chunk will be created. The compression is performed, and the image is cropped
    ### back to its original dimensions.
    # Compute the shared frame buffer shape (padded to avoid an L2-cache aliasing slowdown).
    # frameBufferShape() is the single source of truth shared with the child processes.
    frame_buffer_shape = frameBufferShape(config)
    frame_buffer_len = frame_buffer_shape[0]*frame_buffer_shape[1]*frame_buffer_shape[2]


    # Init arrays for parallel compression on 2 cores.
    # NOTE: pass the multiprocessing.Array base objects (not numpy views) to the children. A
    # numpy view over shared memory pickles by value under the 'forkserver'/'spawn' start
    # methods, which would give each child a private, disconnected copy. The children rebuild
    # their own numpy view over this shared memory in their run() via frameBufferShape().
    # The start-time Values are lock-free (read via stableDoubleRead) so a process OOM-killed
    # mid-write can never orphan a lock the other process then blocks on.
    sharedArrayBase = multiprocessing.Array(ctypes.c_uint8, frame_buffer_len)
    sharedArray = sharedArrayBase
    startTime = multiprocessing.Value('d', 0.0, lock=False)

    sharedArrayBase2 = multiprocessing.Array(ctypes.c_uint8, frame_buffer_len)
    sharedArray2 = sharedArrayBase2
    start_time2 = multiprocessing.Value('d', 0.0, lock=False)

    log.info('Initializing frame buffers done!')


    # Initialize buffered capture
    bc = BufferedCapture(sharedArray, startTime, sharedArray2, start_time2, config, video_file=video_file,
                         night_data_dir=night_data_dir, saved_frames_dir=saved_frames_dir, 
                         daytime_mode=daytime_mode, camera_mode_switch_trigger=camera_mode_switch_trigger)

    capture_start_try = time.monotonic()
    startWithRetry(bc.startCapture, 'capture')

    # If the capture started late, it still ends at the planned time
    if duration is not None:
        duration = max(0.0, duration - (time.monotonic() - capture_start_try))

    # To track and make new directories every iteration
    ran_once = False

    # To handle control flow in case of disk space issues
    disk_full = False

    # Keep track of which state we started at
    daytime_mode_prev = False

    # Initialize the detector
    detector = None

    # Path to the archive directory of the processed night (stays None if the night was never processed)
    night_archive_dir = None

    # Directories and archives of a night split off during the polar night. The new night starts right away,
    #   while they are still being uploaded and used by the external script, so the disk cleanups up to the
    #   start of the new night must not delete them
    keep_paths = None

    # Directory, detector and compressor of the next night, when it was started at a polar night split before
    #   the split night was processed, so the capture went on in the meantime
    next_night = None

    # Value of the session split counter when the last split was handled (polar day/night, continuous mode)
    session_cut_handled = session_cut.value if session_cut is not None else None

    # Worker of the frame requests, runs while the night is captured and until the windows of the night
    #   are handled (None if off)
    frame_worker = None

    # Loop to handle both continuous and standard capture modes
    while True:

        # Continuous mode: open a window again which was closed by an error
        if config.continuous_capture:
            CAPTURE_WINDOWS.open(config)

        # Time of the session split handled in this iteration (polar day/night), None if there was no split
        session_cut_utc = None

        # Continuous mode: the night started at a polar night split goes on, it was not interrupted while the
        #   split night was processed
        night_started = next_night is not None

        if night_started:

            night_data_dir, detector, compressor = next_night
            next_night = None

            # The split night is protected only until the new night starts, later cleanups can delete it
            keep_paths = None

        # Continuous mode only: Setup new directories for a new night capture
        elif config.continuous_capture and (not daytime_mode.value) and ran_once:

            night_data_dir = makeNightDataDir(config)


            # Free up disk space for new capture
            log.info('Freeing up disk space...')

            # The new night directory is kept too, it would be the first to go if no older capture is left
            if not deleteOldObservations(config.data_dir, config.captured_dir, config.archived_dir, config,
                    duration=duration, keep_paths=(keep_paths or []) + [night_data_dir]):

                log.error('No more disk space can be freed up! Stopping capture...')
                disk_full = True

            # The split night is protected only until the new night starts, later cleanups can delete it
            keep_paths = None


        # Continuous mode only: Daytime capture (not if a night was started at a polar night split, that night is
        #   captured first)
        if config.continuous_capture and daytime_mode.value and (not night_started):

            log.info('Capturing in daytime mode...')

            # Capture until Ctrl+C is pressed / camera switches modes
            daytime_mode_prev = daytime_mode.value

            # Wait loop with watchdog restart capability
            watchdog_restart_count = 0
            while True:
                wait_result = wait(duration, None, bc, video_file, daytime_mode, session_cut=session_cut,
                    session_cut_handled=session_cut_handled)

                # The Sun has not set for a day (polar day): split the session, so the daytime frames are
                # made into a timelapse and uploaded (there is no night to end the session)
                if wait_result == "session_cut":
                    session_cut_handled, session_cut_utc = takeSessionCut(session_cut, session_cut_time)
                    log.info('No sunset for a day (polar day), splitting the daytime capture session at '
                        '{}'.format(session_cut_utc))
                    break

                # WATCHDOG: If capture died or hung, restart it and continue waiting
                if wait_result in ("capture_died", "capture_hung"):
                    watchdog_restart_count += 1
                    log.warning('WATCHDOG: Restarting BufferedCapture process (daytime mode), restart #{:d}, reason: {}...'.format(
                        watchdog_restart_count, wait_result))

                    # For hung processes, force kill first
                    if wait_result == "capture_hung":
                        log.warning('WATCHDOG: Force terminating hung process...')
                        try:
                            bc.terminate()
                            bc.join(timeout=5)
                            if bc.is_alive():
                                log.warning('WATCHDOG: Process did not terminate, sending SIGKILL...')
                                os.kill(bc.pid, signal.SIGKILL)
                                bc.join(timeout=2)
                        except Exception as e:
                            log.error('WATCHDOG: Error during force termination: {}'.format(e))
                    else:
                        # Clean up the dead process
                        try:
                            bc.join(timeout=1)
                        except Exception as e:
                            log.warning('WATCHDOG: Error while cleaning up dead BufferedCapture process: %s', e)

                    # Wait a moment before restart to avoid rapid restart loops
                    time.sleep(5)

                    # Create and start new BufferedCapture with same parameters
                    bc = BufferedCapture(sharedArray, startTime, sharedArray2, start_time2, config,
                                         video_file=video_file, night_data_dir=night_data_dir,
                                         saved_frames_dir=saved_frames_dir, daytime_mode=daytime_mode,
                                         camera_mode_switch_trigger=camera_mode_switch_trigger)
                    startWithRetry(bc.startCapture, 'capture')

                    log.info('WATCHDOG: BufferedCapture restarted successfully')
                    continue
                else:
                    break


        # Continuous OR standard mode: Nighttime capture
        elif (not disk_full):
        
            log.info('Capturing in nighttime mode...')

            # Initialize the live image viewer, with the default name of the window (in the continuous mode it is open
            #   already)
            if config.live_maxpixel_enable and (not config.continuous_capture):

                # Enable showing the live JPG
                config.live_jpg = True

                live_jpg_path = os.path.join(config.data_dir, 'live.jpg')

                live_view = LiveViewer(live_jpg_path, image=True, slideshow=False)
                live_view.start()

            else:
                live_view = None


            # Start the detection and the compression of the night, unless the night was already started at a
            #   polar night split
            if not night_started:
                detector, compressor = startNightCompression(config, night_data_dir,
                    (sharedArray, startTime, sharedArray2, start_time2), duration, nodetect=nodetect,
                    detect_end=detect_end, resume_capture=resume_capture, video_file=video_file)

            # Ask for the requested windows and send their frames while the night is captured (live capture only,
            #   nothing is started if the feature is off). A worker still running from before a polar night split
            #   goes on, a worker finishing the last night is replaced
            if (video_file is None) and (not frameRequestsActive(frame_worker)):
                frame_worker = startFrameRequests(config, upload_manager)

            # Capture until Ctrl+C is pressed / camera switches modes. A night started at a polar night split is
            #   a night even if the day began while the split night was processed, it then ends at once
            if night_started:
                daytime_mode_prev = False

            elif (daytime_mode is not None):
                daytime_mode_prev = daytime_mode.value

            # Record start time and original duration for remaining-time calculation
            # after watchdog restarts (wait() resets its timer on each call)
            capture_loop_start = RmsDateTime.utcnow()
            original_duration = duration

            # Wait loop with watchdog restart capability
            watchdog_restart_count = 0
            while True:
                wait_result = wait(duration, compressor, bc, video_file, daytime_mode, session_cut=session_cut,
                    session_cut_handled=session_cut_handled, mode_at_start=(False if night_started else None))

                # The Sun has not risen for a day (polar night): split the session, so the night is
                # processed and uploaded and a new night directory is started (there is no sunrise to end it)
                if wait_result == "session_cut":
                    session_cut_handled, session_cut_utc = takeSessionCut(session_cut, session_cut_time)
                    log.info('No sunrise for a day (polar night), splitting the nighttime capture session at '
                        '{}'.format(session_cut_utc))
                    break

                # WATCHDOG: If capture died or hung, restart it and continue waiting
                # The compressor keeps running since it uses shared memory arrays owned by parent
                if wait_result in ("capture_died", "capture_hung"):
                    watchdog_restart_count += 1
                    log.warning('WATCHDOG: Restarting BufferedCapture process (nighttime mode), restart #{:d}, reason: {}...'.format(
                        watchdog_restart_count, wait_result))

                    # For hung processes, force kill first
                    if wait_result == "capture_hung":
                        log.warning('WATCHDOG: Force terminating hung process...')
                        try:
                            bc.terminate()
                            bc.join(timeout=5)
                            if bc.is_alive():
                                log.warning('WATCHDOG: Process did not terminate, sending SIGKILL...')
                                os.kill(bc.pid, signal.SIGKILL)
                                bc.join(timeout=2)
                        except Exception as e:
                            log.error('WATCHDOG: Error during force termination: {}'.format(e))
                    else:
                        # Clean up the dead process
                        try:
                            bc.join(timeout=1)
                        except Exception as e:
                            log.warning('WATCHDOG: Error while cleaning up dead BufferedCapture process: %s', e)

                    # Wait a moment before restart to avoid rapid restart loops
                    time.sleep(5)

                    # Create and start new BufferedCapture with same parameters
                    bc = BufferedCapture(sharedArray, startTime, sharedArray2, start_time2, config,
                                         video_file=video_file, night_data_dir=night_data_dir,
                                         saved_frames_dir=saved_frames_dir, daytime_mode=daytime_mode,
                                         camera_mode_switch_trigger=camera_mode_switch_trigger)
                    startWithRetry(bc.startCapture, 'capture')

                    log.info('WATCHDOG: BufferedCapture restarted successfully, capture continuing')

                    # Recalculate remaining duration from the original budget, accounting
                    # for time already elapsed.  Works for both user-specified --duration
                    # and astronomical night durations (wait() resets its timer each call).
                    if original_duration is not None:
                        elapsed = (RmsDateTime.utcnow() - capture_loop_start).total_seconds()
                        duration = original_duration - elapsed
                        if duration <= 0:
                            log.info('WATCHDOG: Capture duration expired during restart '
                                     '(elapsed: {:.2f} h), stopping'.format(elapsed / 3600))
                            break
                        log.info('WATCHDOG: Remaining capture duration: {:.2f} h '
                                 '(elapsed: {:.2f} h)'.format(duration / 3600, elapsed / 3600))

                    continue
                else:
                    break

            # The night capture is over: no more schedule requests. The worker stays on to pack the windows of the
            #   night as soon as their frames are on the disk, and then stops by itself. What is left is packed
            #   before the frame cleanup (processAndUploadTimelapses). At a polar night split the capture goes on
            #   into the next night, and so does the worker, unless the capture stops
            if (session_cut_utc is None) or STOP_CAPTURE or config.reboot_after_processing:
                finishFrameRequests(frame_worker)

            # Polar night split: the next night is started right away, so the capture goes on while the split
            #   night is processed, which can take a long time. Its directory is made and the disk space freed
            #   while this night's compression still runs, so the next compressor starts right after this one
            #   stops. Not if the station reboots after the processing, the capture is stopped for it anyway
            next_night_data_dir = None
            if (session_cut_utc is not None) and (not STOP_CAPTURE) and (not config.reboot_after_processing):

                next_night_data_dir = makeNightDataDir(config)

                # Free up disk space for the next night, keeping the split night which is yet to be processed and
                #   the new night directory
                log.info('Freeing up disk space...')
                if not deleteOldObservations(config.data_dir, config.captured_dir, config.archived_dir, config,
                        duration=duration, keep_paths=[night_data_dir, next_night_data_dir]):

                    # Not enough space yet: the next night is started after the split night was processed, as
                    #   before (making the timelapses of the split night frees up more space)
                    shutil.rmtree(next_night_data_dir, ignore_errors=True)
                    next_night_data_dir = None

                # Start the next night's detection while the split night is still compressed, only the start of
                #   the compressor is left for the handoff
                else:
                    next_detector = startNightDetector(config, next_night_data_dir, duration, nodetect=nodetect,
                        detect_end=detect_end)

            # Stop the compressor
            log.debug('Stopping compression...')
            detector = compressor.stop()
            log.debug('Compression stopped')

            # Start the next night's compression right after the split night's stopped
            if (next_night_data_dir is not None) and (not STOP_CAPTURE):

                next_compressor = startNightCompressor(config, next_night_data_dir,
                    (sharedArray, startTime, sharedArray2, start_time2), next_detector, duration,
                    video_file=video_file)

                next_night = (next_night_data_dir, next_detector, next_compressor)

            # Capture was stopped in the meantime, the next night is not started
            elif next_night_data_dir is not None:

                # Close its idle detector
                if next_detector is not None:
                    next_detector.closePool()
                    next_detector.shutdownManager()

                shutil.rmtree(next_night_data_dir, ignore_errors=True)

            if live_view is not None:

                # Stop the live viewer
                log.debug('Stopping live viewer...')

                live_view.stop()
                live_view.join()
                del live_view
                live_view = None

                log.debug('Live view stopped')


        # Manage capture termination:
        # stops BufferedCapture when capture is terminated manually (Continuous Mode)
        # stops BufferedCapture when night is done (Standard mode)
        if STOP_CAPTURE or (not config.continuous_capture):

            log.info('Ending capture...')

            # Stop the capture
            log.debug('Stopping capture...')
            dropped_frames = bc.stopCapture()
            log.debug('Capture stopped')

            # The capture process has written its last frames before it ended, so the requested windows begun by now
            #   are packed at once with the frames there are
            captureStoppedFrameRequests(frame_worker)

            log.info('Total number of dropped frames: ' + str(dropped_frames))
            log.info(f"Starting an observation summary in {night_data_dir}")
            obs_dict = getObservationSummaryDict(night_data_dir)
            addCaptureFrameCounts(obs_dict, bc, dropped_frames)


            # Free shared memory after the compressor is done
            try:
                log.debug('Freeing frame buffers in StartCapture...')
                del sharedArrayBase
                del sharedArray
                del sharedArrayBase2
                del sharedArray2

            except Exception as e:
                log.debug('Freeing frame buffers failed with error:' + repr(e))
                log.debug(repr(traceback.format_exception(*sys.exc_info())))

            log.debug('Compression buffers freed')

            # Continuous mode: there are no new images any more
            CAPTURE_WINDOWS.close()


        # Continuous OR standard mode: uploading and post-processing after night capture
        if (not config.continuous_capture) or (not daytime_mode_prev) and (not disk_full):

            # If detection should be performed
            if not nodetect:

                try:
                    if detector is None:
                        log.info('No detection queued')
                    else:
                        log.info('Finishing up the detection, ' + str(detector.input_queue.qsize()) \
                        + ' files to process...')
                except Exception:
                    log.exception('Finishing up the detection... error when getting input queue size!')


                # Reset the Ctrl+C to KeyboardInterrupt
                resetSIGINT()


                try:

                    # The capture is over, so the detection does not wait for the planned end of the night any more.
                    #   Without this, a capture stopped early would leave the detector waiting for hours
                    if STOP_CAPTURE:
                        detector.limitStartDelay(0)

                    elif detect_end:
                        detector.limitStartDelay(config.postprocess_delay)


                    # If there are some more files to process, process them on more cores
                    if detector.input_queue.qsize() > 0:

                        # If a fixed number of cores is not set, use all but 2 cores
                        if config.num_cores <= 0:
                            available_cores = multiprocessing.cpu_count() - 2

                        else:
                            available_cores = config.num_cores


                        if available_cores > 1:

                            log.info('Running the detection on {:d} cores...'.format(available_cores))

                            # Start the detector
                            detector.updateCoreNumber(cores=available_cores)


                    log.info('Waiting for the detection to finish...')

                    # Wait for the detector to finish and close it
                    try:
                        detector.closePool()
                    except Exception:
                        log.exception('Detector closePool() raised; continuing with shutdown')

                    log.info('Detection finished!')


                except KeyboardInterrupt:

                    log.info('Ctrl + C pressed, exiting...')

                    # Stop the capture and the frame requests
                    stopRemainingCapture(bc, frame_worker)
                    stopFrameRequests(frame_worker)

                    if upload_manager is not None:

                        # Stop the upload manager
                        if upload_manager.is_alive():
                            log.debug('Closing upload manager...')
                            upload_manager.stop()
                            del upload_manager

                    if eventmonitor is not None:

                        # Stop the eventmonitor manager
                        if eventmonitor.is_alive():
                            log.debug('Closing eventmonitor...')
                            eventmonitor.stop()
                            del eventmonitor


                    # Terminate the detector
                    if detector is not None:
                        del detector

                    # The night started at a polar night split is not captured any further
                    stopStartedNight(next_night)

                    sys.exit()


                # Set the Ctrl+C back to 'soft' program kill
                setSIGINT()

                ### SAVE DETECTIONS TO FILE


                log.info('Collecting results...')

                # Get the detection results from the queue. If they are lost (e.g. the process which holds them was
                #   ended because there was no memory left), processNight takes them from the backup files
                try:
                    detection_results = detector.getResults()
                except Exception:
                    log.exception('Collecting the detection results failed, using the backup files')
                    detection_results = []

                # Shut down the Manager server process now that results are collected
                detector.shutdownManager()

            else:

                detection_results = []

            # Save detection to disk and archive detection
            #   Never let a failure here propagate, as it would terminate the capture loop and no
            #   further nights would be captured until RMS is restarted. The detection backup files are
            #   kept on failure, so the night is automatically reprocessed on the next startup
            night_archive_dir = None
            night_processed = False

            # The automatic calibration of the night stops before the night is processed
            stopNightCalibration(night_data_dir)

            try:
                night_archive_dir, archive_name, imgdata_archive_name, metadata_archive_name, _ =  \
                    processNight(night_data_dir, config, detection_results=detection_results, \
                        nodetect=nodetect, recording_follows=True, stopped=lambda: STOP_CAPTURE)

                night_processed = True

            except Exception as e:
                log.error("An error occurred when processing the night directory {:s}!".format(
                    night_data_dir))
                log.error(repr(e))
                log.error(repr(traceback.format_exception(*sys.exc_info())))


            if night_processed:

                files_to_add_list_unfiltered = [archive_name, metadata_archive_name, imgdata_archive_name]
                files_to_add_list = [f for f in files_to_add_list_unfiltered if f is not None]

                # Put the archive up for upload
                if (upload_manager is not None) and getattr(config, 'upload_enabled', True):
                    log.info(f"Adding files to upload list: {files_to_add_list}")
                    upload_manager.addFiles(files_to_add_list)
                    if files_to_add_list:
                        if len(files_to_add_list) == 1:
                            log.info("File added.")
                        else:
                            log.info("Files added.")

                    # optional delay (minutes in .config, converted to seconds)
                    upload_manager.delayNextUpload(delay=60*config.upload_delay)

                # Delete detector backup files
                if detector is not None:
                    detector.deleteBackupFiles()

            # Polar night split: keep the night through the cleanups until the new night starts, with its
            #   archives if it was processed (if not, its data is needed to reprocess it on the next startup)
            if session_cut_utc is not None:
                keep_paths = [night_data_dir, night_archive_dir]
                if night_processed:
                    keep_paths += files_to_add_list

                # The next night is already being captured into its directory
                if next_night is not None:
                    keep_paths.append(next_night[0])


            # frames -> timelapse(s) -> archive(s) -> upload
            if session_cut_utc is None:
                processAndUploadTimelapses(config, upload_manager)

            # Polar night: the frames up to the session split are used. The disk space is freed first, as the
            #   next night directory is started right away and the cleanup there could otherwise delete the
            #   new timelapses before they are uploaded. The night that was just processed is kept, as its
            #   archives are still waiting to be uploaded and the external script still has to run on it
            elif not splitSessionTimelapses(config, upload_manager, session_cut_utc, duration=duration,
                    keep_paths=keep_paths):
                log.error('No more disk space can be freed up! Stopping capture...')
                disk_full = True


            # Run the external script (skip it if the night was not archived, as it takes the archive
            #   directory as an argument)
            if night_archive_dir is not None:
                runExternalScript(night_data_dir, night_archive_dir, config)

            else:
                log.warning("Skipping the external script, the night was not successfully processed!")


            # Automatic calibration: every few days the lens distortion is refitted on the recent nights. It comes
            #   last, as it can take hours on a small computer and the night is already queued for the upload by now
            if night_processed and (session_cut_utc is None) and (not STOP_CAPTURE) and (not disk_full):
                refitCalibration(config)


        # Continuous mode, polar day: the daytime session was split - make and upload the timelapse of the
        #   daytime frames up to the split, and free up disk space as no night starts to do it
        elif config.continuous_capture and daytime_mode_prev and (session_cut_utc is not None) \
            and (not disk_full):

            if not splitSessionTimelapses(config, upload_manager, session_cut_utc, duration=duration):
                log.error('No more disk space can be freed up! Stopping capture...')
                disk_full = True


        # Continuous mode: reprocess the nights which were left unfinished, e.g. interrupted by a power cut, while the
        #   capture goes on. If the computer reboots after the night, that is done after the reboot, at the start
        if config.continuous_capture and (not disk_full) and (daytime_mode_prev
                or (not config.reboot_after_processing)):

            # The night which was just processed is not tried again right away if it failed
            skip_dirs = [] if daytime_mode_prev else [night_data_dir]

            # The next night is already being captured into its directory
            if next_night is not None:
                skip_dirs.append(next_night[0])

            reprocessDuringCapture(config, upload_manager, skip_dirs, next_night_started=(next_night is not None))


        # If capture is terminated manually, or the disk is full, exit program
        if STOP_CAPTURE or (disk_full):

            # Stop the capture and the frame requests
            stopRemainingCapture(bc, frame_worker)
            stopFrameRequests(frame_worker)
            frame_worker = None

            # The night started at a polar night split is not captured any further
            stopStartedNight(next_night)
            next_night = None

            # Stop the upload manager
            if upload_manager is not None:
                if upload_manager.is_alive():
                    upload_manager.stop()
                    log.info('Closing upload manager...')

            if eventmonitor is not None:
                # Stop the eventmonitor
                if eventmonitor.is_alive():
                    log.debug('Closing eventmonitor...')
                    eventmonitor.stop()
                    del eventmonitor

            sys.exit()

        # Standard mode: need to run it all just once
        # Continuous mode: if the program just got done with nighttime processing and needs to reboot
        elif (not config.continuous_capture) or (not daytime_mode_prev and config.reboot_after_processing):

            # Continuous mode: hand the capture over to the main loop, which stops it right before the reboot
            #   command (tryRebootAfterProcessing). Uploads or the reboot lock file can delay the reboot by
            #   hours, and stopping the capture here lost the daytime capture for all that time. If the reboot
            #   does not happen, the capture is stopped before runCapture is called again - the old capture must
            #   not be left running, or two captures will run in parallel and save every frame twice, with the
            #   old one stamping a stale day/night suffix (it holds the previous daytime_mode)
            if config.continuous_capture:

                # A night started at a polar night split must not keep running either
                stopStartedNight(next_night)
                next_night = None

                REBOOT_PENDING_CAPTURE = (bc, night_data_dir)

                # Never leave the capture running if the program exits while it waits for the reboot
                if not _pending_capture_atexit:
                    atexit.register(stopPendingCapture)
                    _pending_capture_atexit = True

                # Only a daytime capture is kept running, at night there is no compressor for its frames
                if daytime_mode.value:
                    log.info('Leaving the daytime capture running until the reboot...')

                else:
                    stopPendingCapture()

            break

        ran_once = True


    return night_archive_dir



def getReprocessAttempts(config, captured_dir_path):
    """ Read how many times auto-reprocessing has already been attempted on a captured directory.

    Arguments:
        config: [config object] Configuration read from the .config file.
        captured_dir_path: [str] Full path to the directory in CapturedFiles.

    Return:
        [int] Number of previous attempts, 0 if unknown.
    """

    attempts = readProcessingStatus(config, captured_dir_path).get('failed_reprocess_attempts', 0)

    try:
        return max(0, int(attempts))

    # A record written by hand or by a future version could hold anything
    except (TypeError, ValueError):
        return 0



def setReprocessAttempts(config, captured_dir_path, attempts):
    """ Record the number of auto-reprocess attempts made on a captured directory.

    Arguments:
        config: [config object] Configuration read from the .config file.
        captured_dir_path: [str] Full path to the directory in CapturedFiles.
        attempts: [int] Number of attempts to record.
    """

    updateProcessingStatus(config, captured_dir_path, failed_reprocess_attempts=attempts)



# Processing status key marking a night reprocessed because reprocess_if_archive_missing found no archive
REPROCESSED_FOR_MISSING_ARCHIVE = 'reprocessed_for_missing_archive'



# Continuous mode: how much of the day (s) has to be left to start reprocessing another unfinished night. The night
#   capture cannot begin before it is done
REPROCESS_DAY_LEFT = 2*3600



def dayLeftToReprocess(config):
    """ Check if another unfinished night can be reprocessed in the continuous mode: the capture is not stopped, it
        is day, and the night is not close.

    Arguments:
        config: [Config] Configuration object.

    Return:
        [bool] True if there is time to reprocess a night.
    """

    if STOP_CAPTURE:
        return False

    current_time = RmsDateTime.utcnow()
    daytime, next_change, _ = captureModeAt(config, current_time)

    # During the polar day there is no night ahead
    return daytime and ((next_change is None)
        or ((next_change - current_time).total_seconds() > REPROCESS_DAY_LEFT))



def reprocessBeforeCapture(config, upload_manager, start_time, resume=False):
    """ Reprocess the unfinished nights when RMS starts, while there is no night to capture.

    Arguments:
        config: [Config] Configuration object.
        upload_manager: [UploadManager] Handle to the upload manager, or None.
        start_time: [datetime or bool] Start time of the next capture (see captureDuration), a bool if the capture
            should be running already.

    Keyword arguments:
        resume: [bool] The capture will be resumed in the directory of the current night. False by default.
    """

    # Standard mode: only while waiting for the night
    if (not config.auto_reprocess) or (isinstance(start_time, bool) and (not config.continuous_capture)):
        return

    # The night into which the capture will be resumed is left alone
    skip_dirs = [findResumeDir(config)] if resume else None

    # Continuous mode: at night the capture has to start at once, the unfinished nights are then reprocessed by day
    #   (see reprocessDuringCapture)
    processIncompleteCaptures(config, upload_manager, skip_dirs=skip_dirs,
        may_continue=((lambda: dayLeftToReprocess(config)) if config.continuous_capture else None))



def reprocessDuringCapture(config, upload_manager, skip_dirs, next_night_started=False):
    """ Continuous mode: reprocess the unfinished nights after a capture session was processed. The capture goes on
        in the meantime. What cannot be done now is found again after the next session.

    Arguments:
        config: [Config] Configuration object.
        upload_manager: [UploadManager] Handle to the upload manager, or None.
        skip_dirs: [list of str] Capture directories to leave alone: the night which was just processed, and the one
            which is being captured.

    Keyword arguments:
        next_night_started: [bool] The next night is already being captured (polar night split). False by default.
    """

    if (not config.auto_reprocess) or STOP_CAPTURE:
        return

    # Polar night: there is no day for weeks, but the next night is already being compressed. One directory per
    #   session, so the next split is not held up for long. Not after sunrise, that night then has to be ended first
    if next_night_started:
        max_dirs = 1
        may_continue = lambda: (not STOP_CAPTURE) and (not captureModeAt(config, RmsDateTime.utcnow())[0])

    else:
        max_dirs = None
        may_continue = lambda: dayLeftToReprocess(config)

    # A failure here must not end the capture
    try:
        processIncompleteCaptures(config, upload_manager, skip_dirs=skip_dirs, may_continue=may_continue,
            max_dirs=max_dirs)

    except Exception:
        log.exception('Reprocessing the unfinished nights failed')



def newerNightProcessed(config, captured_dir_name):
    """ Check if a night which began after the given one was processed already. The station then has the calibration of
        that night.

    Arguments:
        config: [Config] Configuration object.
        captured_dir_name: [str] Name of the directory of the night in CapturedFiles.

    Return:
        [bool] True if there is a newer processed night.
    """

    captured_data_path = os.path.join(config.data_dir, config.captured_dir)

    # The names of the night directories of a station are in the order of time
    newer = [name for name in os.listdir(captured_data_path)
        if name.startswith(config.stationID) and (name > captured_dir_name)]

    return any(nightProcessingState(config, os.path.join(captured_data_path, name)).state
        in (NIGHT_PROCESSED, NIGHT_LEGACY_PROCESSED) for name in newer)



def processIncompleteCaptures(config, upload_manager, skip_dirs=None, may_continue=None, max_dirs=None):
    """ Reprocess broken capture folders.
    Arguments:
        config: [config object] Configuration read from the .config file.
        upload_manager: [UploadManager object] A handle to the UploadManager, which handles uploading files to
            the central server.

    Keyword arguments:
        skip_dirs: [list of str] Paths to capture directories which are not to be reprocessed, e.g. because the
            capture will be resumed into them. None by default.
        may_continue: [function] Called before every directory which needs reprocessing. If it returns False, this
            and the remaining directories are left for the next time. None by default, there is no such check.
        max_dirs: [int] Largest number of directories to reprocess. None by default, there is no limit.
    """

    skip_paths = [os.path.abspath(path) for path in (skip_dirs or []) if path is not None]
    dirs_reprocessed = 0

    # Don't hold up the capture with the search either
    if (may_continue is not None) and (not may_continue()):
        log.info("The capture has priority now, any unfinished nights are reprocessed later by day")
        return

    log.debug('Checking for folders containing partially-processed data')

    # Create a list of capture directories
    captured_dir_list = []
    captured_data_path = os.path.join(config.data_dir, config.captured_dir)
    for captured_dir_name in sorted(os.listdir(captured_data_path)):

        captured_dir_path = os.path.join(captured_data_path, captured_dir_name)

        # E.g. a night which is about to be resumed, or is being captured, is not over yet
        if os.path.abspath(captured_dir_path) in skip_paths:
            log.info("Leaving out {:s}, it is in use or was just processed".format(captured_dir_name))
            continue

        # Check that the dir starts with the correct station code, that it really is a directory, and that
        #   there are some FF files inside
        if captured_dir_name.startswith(config.stationID):

            if os.path.isdir(captured_dir_path):

                if any([file_name.startswith("FF_{:s}".format(config.stationID)) \
                    for file_name in os.listdir(captured_dir_path)]):

                        captured_dir_list.append(captured_dir_name)


    # Check if there are any unprocessed or incompletely processed captured dirs
    for captured_subdir in captured_dir_list:

        captured_dir_path = os.path.join(config.data_dir, config.captured_dir, captured_subdir)
        archive_missing_reprocess = False
        log.debug("Checking folder: {:s}".format(captured_subdir))

        # Work out how far processing got on this night. The observation summary is the marker,
        #   not the detection backups - a night which finished but failed to delete its backups
        #   used to be reprocessed all over again (issue #418)
        night_state = nightProcessingState(config, captured_dir_path)

        if night_state.state in (NIGHT_PROCESSED, NIGHT_LEGACY_PROCESSED):

            # Detection backups left behind by a run which did finish. They are only a resume aid
            #   for detection, so remove them instead of reprocessing a completed night
            if night_state.pickle_files:
                log.info("Removing {:d} stale detection backup(s) from the processed folder {:s}"\
                    .format(len(night_state.pickle_files), captured_subdir))

                for pickle_file in night_state.pickle_files:
                    try:
                        os.remove(pickle_file)

                    except Exception as e:
                        log.error("Could not remove the stale detection backup {:s}: {:s}"\
                            .format(pickle_file, repr(e)))

            # A missing ArchivedFiles directory only counts as unprocessed if the station asked for
            #   that, as retention and quota management delete archives on their own schedule
            if night_state.has_archive_dir or (not config.reprocess_if_archive_missing):
                log.debug("    ... fully processed!")
                continue

            # Reprocess such a night only once. Retention and quota management delete the new
            #   archive again on a space-constrained station, and without this the night would be
            #   reprocessed, re-archived and re-uploaded on every start, forever
            if readProcessingStatus(config, captured_dir_path).get(REPROCESSED_FOR_MISSING_ARCHIVE):
                log.debug("    ... processed, and already reprocessed once for its missing archive")
                continue

            archive_missing_reprocess = True
            log.warning("Folder {:s} looks processed but has no directory in {:s} - reprocessing "
                "because reprocess_if_archive_missing is enabled"\
                .format(captured_subdir, config.archived_dir))


        # Stop retrying a folder which keeps failing, so it cannot eat the pre-capture window on
        #   every single start
        attempts = getReprocessAttempts(config, captured_dir_path)
        if config.auto_reprocess_max_attempts and (attempts >= config.auto_reprocess_max_attempts):
            log.warning("Folder {:s} already failed to reprocess {:d} time(s) - skipping. Fix the "
                "underlying problem and delete {:s} in that folder to retry."\
                .format(captured_subdir, attempts, config.processing_status_file))
            continue


        # Check again before every directory. No attempt is counted for it, so it is found again the next time
        if (may_continue is not None) and (not may_continue()):
            log.info("Not reprocessing {:s} now, the capture has priority".format(captured_subdir))
            break


        log.info("Found partially-processed data in {:s}".format(captured_dir_path))

        # Count the attempt up front, so a hard crash during reprocessing is counted too
        setReprocessAttempts(config, captured_dir_path, attempts + 1)

        try:

            # Reprocess the night
            night_archive_dir, archive_name, imgdata_archive_name, metadata_archive_name, detector = \
                                                        processNight(captured_dir_path, config,
                                                            recording_follows=True, stopped=lambda: STOP_CAPTURE,
                                                            keep_station_platepar=newerNightProcessed(config,
                                                                captured_subdir))

            # Record at once that the missing archive was recreated, so a failure in the steps
            #   below cannot trigger another full reprocess
            if archive_missing_reprocess:
                updateProcessingStatus(config, captured_dir_path, **{REPROCESSED_FOR_MISSING_ARCHIVE: True})

            # Upload the archive, if upload is enabled
            if (upload_manager is not None) and getattr(config, 'upload_enabled', True):
                files_to_add_list_unfiltered = [archive_name, metadata_archive_name, imgdata_archive_name]
                files_to_add_list = [f for f in files_to_add_list_unfiltered if f is not None]
                upload_manager.addFiles(files_to_add_list)
                if files_to_add_list:
                    for f in files_to_add_list:
                        log.info(f"Added {f} to upload list")

            # Delete detection backup files
            if detector is not None:
                detector.deleteBackupFiles()


            # Run the external script if running after autoreprocess is enabled
            if config.external_script_run and config.auto_reprocess_external_script_run:
                runExternalScript(captured_dir_path, night_archive_dir, config)

            log.info("Folder {:s} reprocessed with success!".format(captured_dir_path))

            # The night is done, so the failure count is no longer meaningful. processNight has
            #   already marked the night complete, so this only tidies the record
            setReprocessAttempts(config, captured_dir_path, 0)


        except Exception as e:
            log.error("An error occurred when trying to reprocess partially processed data in {:s} "
                "(attempt {:d})!".format(captured_dir_path, attempts + 1))
            log.error(repr(e))
            log.error(repr(traceback.format_exception(*sys.exc_info())))

        # If capture should have started do not process any more incomplete directories
        # Ignore this for continuous capture
        if (not config.continuous_capture):
            
            start_time, duration = captureDuration(config.latitude, config.longitude, config.elevation)
            if isinstance(start_time, bool):
                log.info("Capture should have started, do not start reprocessing another directory")
                break

        # Leave the other directories for the next time
        dirs_reprocessed += 1
        if (max_dirs is not None) and (dirs_reprocessed >= max_dirs):
            break




def sleepUnlessStopped(seconds):
    """ Sleep for the given time, but return within a second once Ctrl+C has set STOP_CAPTURE. The SIGINT
        handler (breakHandler) only sets the flag, and time.sleep goes on after it, so a plain sleep would not
        notice it.

    Arguments:
        seconds: [float] Time to sleep (s).
    """

    # Sleep in steps of up to a second, until the time is up or the capture is stopped
    remaining = seconds
    while (remaining > 0) and (not STOP_CAPTURE):

        step = min(1.0, remaining)
        time.sleep(step)
        remaining -= step



def tryRebootAfterProcessing(config, upload_manager, start_time, daytime_mode=None):
    """ Reboot the computer after the night was processed, waiting (up to 4 hours) while an upload is in
        progress or the reboot lock file exists.

        In continuous mode the daytime capture which runCapture left running (REBOOT_PENDING_CAPTURE) is
        stopped right before the reboot command, or as soon as the capture mode switcher turns to night mode
        during the wait. If no reboot happens (the reboot command fails, the retries run out or, in standard
        mode, the capture should start), it is stopped before returning, so the main loop never starts a
        second capture next to it.

        Ctrl+C (STOP_CAPTURE) during the wait ends it within a second, without rebooting; the main loop then
        exits.

    Arguments:
        config: [Config] Configuration object.
        upload_manager: [UploadManager] Upload manager whose upload in progress delays the reboot, or None.
        start_time: [datetime or bool] Start time of the next capture (see captureDuration).

    Keyword arguments:
        daytime_mode: [multiprocessing.Value] Shared day/night flag of the capture mode switcher, or None.
            None by default.
    """

    log.info("Trying to reboot after processing in 30 seconds...")
    sleepUnlessStopped(30)

    # Try rebooting for 4 hours, stop if capture should run
    for reboot_try in range(4*60):

        # Ctrl+C: no reboot, and the capture left running for it is stopped below
        if STOP_CAPTURE:
            log.info("Ctrl+C pressed while waiting to reboot, not rebooting")
            break

        # Continuous mode: the daytime capture goes on while the reboot waits, but once the capture mode
        #   switcher turns to night mode there is no compressor for its frames, so it is stopped then
        if (daytime_mode is not None) and (not daytime_mode.value) and (REBOOT_PENDING_CAPTURE is not None):
            log.info("Night mode started while waiting to reboot, stopping the daytime capture")
            stopPendingCapture()

        reboot_go = True

        # Check if the upload manager is uploading
        if upload_manager is not None:

            # Prevent rebooting if the upload manager is uploading
            if upload_manager.upload_in_progress.is_set():
                log.info("Reboot delayed for 1 minute due to upload...")
                reboot_go = False

        # Check if the reboot lock file exists
        reboot_lock_file_path = os.path.join(config.data_dir, config.reboot_lock_file)
        if os.path.exists(reboot_lock_file_path):
            log.info("Reboot delayed for 1 minute because the lock file exists: {:s}".format(reboot_lock_file_path))
            reboot_go = False


        # Reboot the computer
        if reboot_go:

            log.info('Rebooting now!')

            # Continuous mode: the capture only stops now, right before the reboot
            stopPendingCapture()

            # Stopping the capture can take a minute, Ctrl+C during it must still prevent the reboot
            if STOP_CAPTURE:
                log.info("Ctrl+C pressed while stopping the capture, not rebooting")
                break

            # Reboot the computer (script needs sudo privileges, works only on Linux)
            try:
                exit_status = os.system('sudo shutdown -r now')

                if exit_status == 0:

                    # The reboot command was accepted - wait in place for the system to go
                    # down. Don't re-run the command, as a repeat invocation during the
                    # shutdown can return non-zero and falsely report a failure
                    log.info('Reboot command accepted, waiting for the system to go down...')
                    time.sleep(300)
                    log.error('System still running 5 minutes after the reboot command '
                        'succeeded, giving up on rebooting')

                else:

                    # os.system returns a wait status, not the exit code directly
                    if hasattr(os, 'waitstatus_to_exitcode'):
                        exit_code = os.waitstatus_to_exitcode(exit_status)
                    else:
                        exit_code = exit_status >> 8

                    log.error('Reboot command failed with exit code {}, '
                        'giving up on rebooting'.format(exit_code))

                break

            except Exception as e:
                log.debug('Rebooting failed with message:\n' + repr(e))
                log.debug(repr(traceback.format_exception(*sys.exc_info())))

        else:

            # Wait one more minute and try again to reboot (less if Ctrl+C is pressed)
            sleepUnlessStopped(60)


        ### Stop reboot tries if it's time to capture ###
        if (not config.continuous_capture):
            
            if isinstance(start_time, bool):
                if start_time:
                    break

            time_now = RmsDateTime.utcnow()
            waiting_time = start_time - time_now
            if waiting_time.total_seconds() <= 0:
                break

        ### ###


    # No reboot: stop the capture left running for it before the capture resumes
    stopPendingCapture()



if __name__ == "__main__":

    # Pin the multiprocessing start method for consistent behavior across Python versions
    # (3.6-3.14). Must be done before any Process/Pool is created (including the logging
    # listener below). Keeps the platform default where it is safe: fork on Linux
    # through 3.13; forkserver/spawn only where fork is unavailable or unsafe.
    setMultiprocessingStartMethod()

    # Make sure that no git invocation from this process, or from any of its children, can ever
    # stop and ask for credentials on the terminal and block the whole processing chain
    disableGitPrompts()

    ### COMMAND LINE ARGUMENTS

    # Init the command line arguments parser
    arg_parser = argparse.ArgumentParser(description=""" Starting capture and compression.
        """)

    # Add a mutually exclusive for the parser (the arguments in the group can't be given at the same)
    arg_group = arg_parser.add_mutually_exclusive_group()

    arg_parser.add_argument('-c', '--config', nargs=1, metavar='CONFIG_PATH', type=str, \
        help="Path to a config file which will be used instead of the default one.")

    arg_group.add_argument('-d', '--duration', metavar='DURATION_HOURS', help="""Start capturing right away, 
        with the given duration in hours. """)

    arg_group.add_argument('-i', '--input', metavar='FILE_PATH', help="""Use video from the given file, 
        not from a video device. The name of the file needs to be in the following format: STATIONID_YYYYMMDD_HHMMSS_US.mp4, where the time is the UTC time of the first frame. Example: CZ0002_20210317_193338_404889.mp4.""")

    arg_parser.add_argument('-n', '--nodetect', action="store_true", help="""Do not perform star extraction 
        nor meteor detection. """)

    arg_parser.add_argument('-e', '--detectend', action="store_true", help="""Detect stars and meteors at the
        end of the night, after capture finishes. """)

    arg_parser.add_argument('-r', '--resume', action="store_true", \
        help="""Resume capture into the last night directory in CapturedFiles, if it is from the current night. """)
    
    arg_parser.add_argument('--num_cores', metavar='NUM_CORES', type=int, default=None, \
        help="Number of cores to use for detection. Default is what is specific in the config file. " 
        "If not given in the config file, all available cores will be used."
        )


    # Parse the command line arguments
    cml_args = arg_parser.parse_args()

    ######
    video_file = cml_args.input

    # Load the config file
    config = cr.loadConfigFromDirectory(cml_args.config, os.path.abspath('.'))


    # Refuse to start if another instance is already running for this station. Do this before
    # any heavy initialization so a refused duplicate exits quickly and cheaply
    station_lock = acquireStationLock(config)


    # Initialize the logger
    log_manager = LoggingManager()
    log_manager.initLogging(config)

    # Get the logger handle
    log = getLogger("rmslogger")


    log.info("Program start")
    log.info("Station code: {:s}".format(str(config.stationID)))

    # Get the program version
    try:
        # Get latest version's commit hash and time of commit
        repo = git.Repo(search_parent_directories=True)
        commit_unix_time = repo.head.object.committed_date
        sha = repo.head.object.hexsha
        commit_time = UTCFromTimestamp.utcfromtimestamp(commit_unix_time).strftime('%Y%m%d_%H%M%S')

    except:
        commit_time = ""
        sha = ""

    log.info("Program version: {:s}, {:s}".format(commit_time, sha))


    # Set the number of cores to use if given
    if cml_args.num_cores is not None:
        config.num_cores = cml_args.num_cores

        if config.num_cores <= 0:
            config.num_cores = -1

            log.info("Using all available cores for detection.")


    # Change the Ctrl+C action to the special handle
    setSIGINT()


    # Make the data directories
    root_dir = os.path.abspath(config.data_dir)
    mkdirP(root_dir)
    mkdirP(os.path.join(root_dir, config.captured_dir))
    mkdirP(os.path.join(root_dir, config.archived_dir))

    # Check for and get an updated mask
    if config.mask_download_permissive:
        downloadNewMask(config)

    # If the duration of capture was given, capture right away for a specified time
    if cml_args.duration:

        try:
            # Get the duration in seconds
            duration = float(cml_args.duration)*60*60

        except:
            log.error('Given duration is not a proper number of hours!')
            sys.exit()



        log.info('Freeing up disk space...')

        # Free up disk space by deleting old files, if necessary
        if not deleteOldObservations(config.data_dir, config.captured_dir, config.archived_dir, config,
            duration=duration):

            log.error('No more disk space can be freed up! Stopping capture...')
            sys.exit()


        upload_manager = None
        if config.upload_enabled or frameRequestsUploadEnabled(config):

            # Init the upload manager (for regular uploads, or for frame-request uploads alone)
            if config.upload_enabled:
                log.info('Starting the upload manager...')
            else:
                log.info('Starting the upload manager for frame requests...')
            # The upload manager is restarted if its process dies
            upload_manager = SupervisedUploadManager(config)
            upload_manager.start()


        log.info("Running for " + str(duration/60/60) + ' hours...')

        # Disable continuous capture for fixed duration capture
        config.continuous_capture = False

        # Run the capture for the given number of hours
        runCapture(config, duration=duration, nodetect=cml_args.nodetect, upload_manager=upload_manager, \
            detect_end=cml_args.detectend, resume_capture=cml_args.resume)
        cml_args.resume = False

        if upload_manager is not None:
            # Stop the upload manager
            if upload_manager.is_alive():
                log.info('Closing upload manager...')
                upload_manager.stop()


        sys.exit()



    # If a file with video input was give, use it as a video source. These files fill not the uploaded to the
    # server, because the video was recorded beforehand!
    if cml_args.input:

        log.info('Video source: ' + cml_args.input)

        # Disable continuous capture for video file capture
        config.continuous_capture = False

        # The video may come from another camera, so its stars never change the calibration of this one
        config.auto_calibration = False
        
        # Capture the video frames from the video file
        runCapture(config, duration=None, video_file=video_file, nodetect=cml_args.nodetect,
            resume_capture=cml_args.resume)
        cml_args.resume = False

        sys.exit()

    upload_manager = None
    if config.upload_enabled or frameRequestsUploadEnabled(config):

        # Init the upload manager (for regular uploads, or for frame-request uploads alone)
        if config.upload_enabled:
            log.info('Starting the upload manager...')
        else:
            log.info('Starting the upload manager for frame requests...')
        # The upload manager is restarted if its process dies
        upload_manager = SupervisedUploadManager(config)
        upload_manager.start()

    eventmonitor = None

    if config.event_monitor_enabled:
        # Init the event monitor
        log.info('Starting the event monitor...')
        # The event monitor is restarted if its process dies or hangs
        eventmonitor = SupervisedEventMonitor(config)
        eventmonitor.start()

    # Automatic running and stopping the capture at sunrise and sunset
    ran_once = False
    slideshow_view = None
    switcher_stop_event = None
    capture_switcher = None

    # Day/night flag of the capture mode switcher (continuous mode), set up before every capture
    daytime_mode = None
    while True:

        if config.continuous_capture:

            # Start immediately in case of continuous capture mode
            start_time = True
            duration = None
            log.info('Starting continuous capture now...')
        
        else:

            # The continuous capture may have been turned off, its windows are not used then
            CAPTURE_WINDOWS.close()

            # Calculate when and how should the capture run
            start_time, duration = captureDuration(config.latitude, config.longitude, config.elevation)
            if isinstance(start_time, bool):
                log.info(f'captureDuration returned {start_time}')
            else:
                log.info(f'Next start time: {start_time} UTC')

        # Reboot the computer after processing is done for the previous night
        if ran_once and config.reboot_after_processing:

            tryRebootAfterProcessing(config, upload_manager, start_time, daytime_mode=daytime_mode)

            # Ctrl+C during the wait: exit without starting the capture again
            if STOP_CAPTURE:
                break

            # If reboot didn't happen in continuous capture mode, reset so capture resumes normally (the old
            #   capture was stopped by tryRebootAfterProcessing)
            if config.continuous_capture:
                log.warning("Reboot did not happen, resuming capture")
                ran_once = False


        # Don't start the capture if there's less than 15 minutes left
        if (not config.continuous_capture) and duration < 15*60:

            log.debug('Less than 15 minutes left to record, waiting for a new recording session tonight...')

            try:
                # Wait for 30 mins before checking again (interruptible)
                from RMS.Misc import interruptibleWait
                interruptibleWait(30*60)

            except KeyboardInterrupt:

                log.info('Ctrl + C pressed, exiting...')

                if upload_manager is not None:

                    # Stop the upload manager
                    if upload_manager.is_alive():
                        log.debug('Closing upload manager...')
                        upload_manager.stop()
                        del upload_manager

                if eventmonitor is not None:

                    # Stop the eventmonitor
                    if eventmonitor.is_alive():
                        log.debug('Closing eventmonitor...')
                        eventmonitor.stop()
                        del eventmonitor



                sys.exit()

            # Change the Ctrl+C action to the special handle
            setSIGINT()

            continue


        # Check if there's a folder containing unprocessed data.
        # This may happen if the system crashed during processing.
        reprocessBeforeCapture(config, upload_manager, start_time, resume=cml_args.resume)


        # Wait to start capturing and initialize last night's slideshow
        if not isinstance(start_time, bool):

            # Initialize the slideshow of last night's detections
            if config.slideshow_enable:

                # Make a list of all archived directories previously generated
                archive_dir_list = []
                for archive_dir_name in sorted(os.listdir(os.path.join(config.data_dir,
                    config.archived_dir))):

                    if archive_dir_name.startswith(config.stationID):
                        if os.path.isdir(os.path.join(config.data_dir, config.archived_dir, \
                            archive_dir_name)):

                            archive_dir_list.append(archive_dir_name)



                # If there are any archived dirs, choose the last one
                if archive_dir_list:

                    latest_night_archive_dir = os.path.join(config.data_dir, config.archived_dir, \
                        archive_dir_list[-1])

                    # Make sure that there are any FF files in the chosen archived dir
                    ffs_latest_night_archive = [ff_name for ff_name \
                        in os.listdir(latest_night_archive_dir) if validFFName(ff_name)]

                    if len(ffs_latest_night_archive):

                        log.info("Starting a slideshow of {:d} detections from the previous night.".format(len(ffs_latest_night_archive)))

                        # Start the slide show
                        slideshow_view = LiveViewer(latest_night_archive_dir, slideshow=True, \
                            banner_text="Last night's detections")
                        slideshow_view.start()

                    else:
                        log.info("No detections from the previous night to show as a slideshow!")



            # Update start time and duration
            start_time, duration = captureDuration(config.latitude, config.longitude, config.elevation)

            # Check if waiting is needed to start capture
            if not isinstance(start_time, bool):

                # Calculate how many seconds to wait until capture starts, and with for that time
                time_now = RmsDateTime.utcnow()
                waiting_time = start_time - time_now

                log.info('Waiting {:s} to start recording for {:.3f} hrs'.format(str(waiting_time), \
                    duration/60/60))

                try:

                    # Wait until sunset (interruptible)
                    waiting_time_seconds = int(waiting_time.total_seconds())
                    if waiting_time_seconds > 0:
                        from RMS.Misc import interruptibleWait
                        interruptibleWait(waiting_time_seconds)

                except KeyboardInterrupt:

                    log.info('Ctrl + C pressed, exiting...')

                    if upload_manager is not None:

                        # Stop the upload manager
                        if upload_manager.is_alive():
                            log.debug('Closing upload manager...')
                            upload_manager.stop()
                            del upload_manager

                    if eventmonitor is not None:

                        # Stop the eventmonitor
                        if eventmonitor.is_alive():
                             log.debug('Closing eventmonitor...')
                             eventmonitor.stop()
                             del eventmonitor

                    # Stop the slideshow if it was on
                    if slideshow_view is not None:

                        log.info("Stopping slideshow...")
                        slideshow_view.stop()
                        slideshow_view.join()
                        del slideshow_view
                        slideshow_view = None

                    sys.exit()

                # Change the Ctrl+C action to the special handle
                setSIGINT()


        # Break the loop if capturing was stopped
        if STOP_CAPTURE:
            break


        # Stop the slideshow if it was on
        if slideshow_view is not None:
            log.info("Stopping slideshow...")
            slideshow_view.stop()
            slideshow_view.join()
            del slideshow_view
            slideshow_view = None


        # Determine how long to wait before the capture starts (include randomization if set)
        capture_wait_time = config.capture_wait_seconds
        if config.capture_wait_randomize and (config.capture_wait_seconds > 0):
            capture_wait_time = random.randint(0, config.capture_wait_seconds)

        # Wait before the capture starts if a time has been given
        if (not cml_args.resume) and ((capture_wait_time > 0) or config.capture_wait_randomize):

            rand_str = ""
            if config.capture_wait_randomize:
                rand_str = " (randomized between 0 and {:d})".format(config.capture_wait_seconds)

            log.info("Waiting {:d} seconds{:s} before capture start...".format(int(capture_wait_time), rand_str))
            time.sleep(capture_wait_time)



        log.info('Freeing up disk space...')

        # Free up disk space by deleting old files, if necessary
        if not deleteOldObservations(config.data_dir, config.captured_dir, config.archived_dir, config,
            duration=duration):

            log.error('No more disk space can be freed up! Stopping capture...')
            break


        if config.continuous_capture:

            # Stop the previous capture mode switcher thread if it's still running
            if switcher_stop_event is not None:
                log.info('Stopping previous capture mode switcher thread...')
                switcher_stop_event.set()
                capture_switcher.join(timeout=10)
                if capture_switcher.is_alive():
                    log.warning('Previous capture mode switcher thread did not stop in time')

            # Setup shared value to communicate day/night switch between processes.
            # lock=False on the shared flags: a locked Value can deadlock all sharers if any
            # process is killed while holding the lock
            daytime_mode = multiprocessing.Value(ctypes.c_bool, False, lock=False)
            camera_mode_switch_trigger = multiprocessing.Value(ctypes.c_bool, True, lock=False)

            # Shared values to split the capture session once a day during polar day or night, when the
            # camera mode never switches
            session_cut = multiprocessing.Value(ctypes.c_int, 0, lock=False)
            session_cut_time = multiprocessing.Value(ctypes.c_double, 0.0, lock=False)

            # Setup the capture mode switcher on another thread
            switcher_stop_event = threading.Event()
            capture_switcher = threading.Thread(target=captureModeSwitcher, args=(config, daytime_mode, camera_mode_switch_trigger, switcher_stop_event),
                kwargs={'session_cut': session_cut, 'session_cut_time': session_cut_time})

            # To make sure the capture switcher thread exits automatically at the end
            capture_switcher.daemon = True

            capture_switcher.start()

            # Wait for the switcher to complete calculation and switch to correct camera mode
            time.sleep(3)

            # Capture the health of the thread. If dead, then restart capture with
            # continuous_capture disabled
            if capture_switcher.is_alive():
                log.info('Started capture mode switcher on a separate thread')

            else:
                log.error('Capture mode switcher thread failed. Restarting capture with continuous capture off')
                config.continuous_capture = False
                continue

        else:
            daytime_mode = None
            camera_mode_switch_trigger = None
            session_cut = None
            session_cut_time = None
            log.info('Starting capture for {:.2f} hours'.format(duration/60/60))


        # Run capture and compression
        night_archive_dir = runCapture(config, duration=duration, nodetect=cml_args.nodetect, \
            upload_manager=upload_manager, eventmonitor=eventmonitor, detect_end=(cml_args.detectend or config.postprocess_at_end), \
            resume_capture=cml_args.resume, daytime_mode=daytime_mode, camera_mode_switch_trigger=camera_mode_switch_trigger,
            session_cut=session_cut, session_cut_time=session_cut_time)
        cml_args.resume = False

        # Indicate that the capture was done once
        ran_once = True



    if upload_manager is not None:

        # Stop the upload manager
        if upload_manager.is_alive():
            log.debug('Closing upload manager...')
            upload_manager.stop()
            del upload_manager

    if eventmonitor is not None:

    # Stop the event monitor
        if eventmonitor.is_alive():
             log.debug('Closing eventmonitor...')
             eventmonitor.stop()

             del eventmonitor

