""" Frame requests: send the single frames saved during the time windows requested for the camera soon after each
    window ends.

The GMN publishes for every camera a small schedule of anonymous time windows:

    <SCHEDULE_URL>/<COUNTRY>/<STATION>.json

(schema 3: windows with start_utc and end_utc, plus poll_s and rounding_s). While the camera captures at night, a
worker thread polls that schedule, keeps the windows in a small state file, and after each window has ended packs
the single frames RMS saved inside it (data_dir/frame_dir, see RMS.RawFrameSave) into one uncompressed tar file with
a manifest. Depending on frame_requests_mode the file is only logged (dry_run), left in the outbox (outbox), or put
up for the normal upload (upload, UploadManager.addFiles).

The windows and their files are forgotten two days after the window, but a file still waiting in the upload queue
(the station cannot reach the server) is kept until it has been uploaded, for at most two weeks.

The camera learns only when to send frames, nothing else. A failure of this feature must never affect the capture:
the worker runs in its own daemon thread, contains every exception, and never retries in a tight loop.
"""

from __future__ import print_function, division, absolute_import

import os
import io
import json
import gzip
import time
import random
import tarfile
import atexit
import threading
import email.utils

from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

from RMS.Astrometry.Conversions import datetime2UnixTime, timeStringToDatetime
from RMS.Logger import getLogger
from RMS.Misc import FRAME_DIR_FORMAT, RAW_FRAME_BLOCK, UTCFromTimestamp, mkdirP
from RMS.UploadManager import queuedFiles
from Utils.GenerateTimelapse import IMAGE_PATTERN, buildFrameName, timestampFromFrameName

# Get the logger from the main module
log = getLogger("rmslogger")


# Version of the client, sent in the User-Agent and written into the manifest
CLIENT_VERSION = "1.0"

# Schedule server
SCHEDULE_URL = "https://nimbus.physics.uwo.ca/gmn-reentries/api/public/cameras"

# What is done with the frames of an ended window: only logged, packed into the outbox, or packed and uploaded
MODES = ("dry_run", "outbox", "upload")
DEFAULT_MODE = "upload"

# Directory in data_dir with the state file and the outbox
REQUESTS_DIR = "FrameRequests"
STATE_FILE = "state.json"
OUTBOX_DIR = "outbox"

# Polling: the interval the server asks for (poll_s), kept within MIN_POLL_S and MAX_POLL_S, plus a random offset of
#   up to POLL_JITTER_S so that the cameras do not all ask at the same moment; the first poll after a random delay of
#   up to START_JITTER_S
DEFAULT_POLL_S = 1800
MIN_POLL_S = 600
MAX_POLL_S = 7200
POLL_JITTER_S = 300
START_JITTER_S = 120

# On an error (network, 5xx, 429) the wait doubles from ERROR_WAIT_S up to MAX_ERROR_WAIT_S. A Retry-After longer than
#   the wait is honoured, up to MAX_RETRY_AFTER_S
ERROR_WAIT_S = 300
MAX_ERROR_WAIT_S = 7200
MAX_RETRY_AFTER_S = 86400

# Timeout of the schedule request, and the largest schedule read (a schedule is a few hundred bytes)
HTTP_TIMEOUT_S = 30
MAX_SCHEDULE_BYTES = 1024*1024

# The windows are checked this often while the worker runs
CHECK_INTERVAL_S = 10

# A window is collected once a frame later than its end is on the disk (RMS writes its frames in blocks), or at the
#   latest SETTLE_MAX_S after its end; windows are forgotten FORGET_S after their end
SETTLE_MAX_S = 900
FORGET_S = 2*86400

# A window whose file is still waiting in the upload queue (the station cannot reach the server) is kept, and its
#   file with it, until the file is uploaded, but at most KEEP_QUEUED_S after the window end. Two weeks outlast the
#   usual outages of a station (a weekend or a holiday until the operator restarts a router or a modem) with a
#   margin, while the outbox of a station which never reaches the server again stays bounded: at most two weeks of
#   the daily frame limit (14000 frames, about 2 to 4 GB at 150 to 300 kB per frame)
KEEP_QUEUED_S = 14*86400

# The queue files are read again after this pause before a file missing from them is deleted, as the regular queue
#   file is rewritten in place after every upload and a read at that moment can miss its files
QUEUE_REREAD_S = 1.0

# A window whose frames could not be packed this many times is given up
MAX_PACK_ERRORS = 3

# Safety limit: at most MAX_FRAMES_PER_DAY frames are sent in any LIMIT_PERIOD_S; a window which would go over it is
#   skipped, so that a wrong schedule can never make a camera send much
MAX_FRAMES_PER_DAY = 1000
LIMIT_PERIOD_S = 86400

# Windows whose frames count towards the limit (sent, about to be sent, or would have been in the dry run)
LIMIT_STATUSES = ("packed", "handed_over", "upload_failed", "dry_run")

# Time the worker is given to stop, and the longest wait for the state lock
STOP_TIMEOUT_S = 5
LOCK_TIMEOUT_S = 120

# Suffix of the tar file of a window (built with Utils.GenerateTimelapse.buildFrameName)
ARCHIVE_SUFFIX = "frame_request.tar"

# The state file is read and written by the worker thread and by the flush at the end of the night
_STATE_LOCK = threading.Lock()

# The running worker, so that a second one is never started next to it
_ACTIVE_WORKER = None

# Whether the worker is stopped at the program exit
_ATEXIT_REGISTERED = False



def archiveName(station, first_frame_time, last_frame_time):
    """ Name of the tar file of a window, built with Utils.GenerateTimelapse.buildFrameName from the station code
        and the times of the first and the last frame in the file, to the second.

    Arguments:
        station: [str] Station code.
        first_frame_time: [float] Unix time of the first frame in the file.
        last_frame_time: [float] Unix time of the last frame in the file.

    Return:
        [str] '<STATION>_YYYYMMDD-HHMMSS_to_YYYYMMDD-HHMMSS_frame_request.tar'.
    """

    return buildFrameName(str(station).upper(), UTCFromTimestamp.utcfromtimestamp(first_frame_time),
        UTCFromTimestamp.utcfromtimestamp(last_frame_time), ARCHIVE_SUFFIX)


def scheduleURL(base_url, station):
    """ Address of the schedule of a camera, under the country given by the first two letters of its code.

    Arguments:
        base_url: [str] Address of the schedules.
        station: [str] Station code.

    Return:
        [str] '<base_url>/<COUNTRY>/<STATION>.json'.
    """

    station = str(station).upper()

    return "{:s}/{:s}/{:s}.json".format(base_url.rstrip("/"), station[:2], station)


def parseRetryAfter(value, now=None):
    """ Seconds to wait given by a Retry-After header, either as seconds or as an HTTP date.

    Arguments:
        value: [str] Value of the header, or None.

    Keyword arguments:
        now: [float] Unix time to measure an HTTP date from. None by default, the current time.

    Return:
        [float] Seconds (0 or more), or None if the value is missing or not understood.
    """

    if not value:
        return None

    value = str(value).strip()

    # The number of seconds
    try:
        return max(0.0, float(value))
    except ValueError:
        pass

    # An HTTP date, measured from now
    try:
        date = email.utils.parsedate_tz(value)
    except (TypeError, ValueError):
        date = None

    if date is None:
        return None

    if now is None:
        now = time.time()

    return max(0.0, email.utils.mktime_tz(date) - now)


def clampPollInterval(poll_s):
    """ Interval of the schedule requests asked for by the server, kept within MIN_POLL_S and MAX_POLL_S.

    Arguments:
        poll_s: [float] Interval given by the server, or None.

    Return:
        [float] Interval in seconds.
    """

    try:
        poll_s = float(poll_s)
    except (TypeError, ValueError):
        poll_s = DEFAULT_POLL_S

    # A missing or nonsensical value gives the default interval
    if not (poll_s > 0):
        poll_s = DEFAULT_POLL_S

    return min(MAX_POLL_S, max(MIN_POLL_S, poll_s))


def nextPollTime(now, status, poll_s, error_wait, retry_after=None, rng=random):
    """ Time of the next schedule request after a request, and the error wait to use after the next error.

    A schedule read (200), an unchanged schedule (304) or no schedule for the camera (404) give the normal interval.
    Any other answer or a network error waits error_wait, or longer if the server asks for it with Retry-After, and
    doubles the wait of the next error up to MAX_ERROR_WAIT_S.

    Arguments:
        now: [float] Unix time of the request.
        status: [int] HTTP status, 0 for a network error.
        poll_s: [float] Interval given by the server, or None.
        error_wait: [float] Wait after this error, if it was one (s).

    Keyword arguments:
        retry_after: [float] Seconds given by Retry-After, or None.
        rng: [random.Random] Source of the random offsets. The random module by default.

    Return:
        (next_poll, error_wait): [tuple] Unix time of the next request, and the wait after the next error (s).
    """

    # Normal interval, and the error wait starts again from the shortest one
    if status in (200, 304, 404):
        return now + clampPollInterval(poll_s) + rng.uniform(0, POLL_JITTER_S), ERROR_WAIT_S

    # Error: the current wait (or the server's), and a doubled wait for the next error
    wait = error_wait
    if retry_after is not None:
        wait = max(wait, min(retry_after, MAX_RETRY_AFTER_S))

    return now + wait + rng.uniform(0, POLL_JITTER_S), min(MAX_ERROR_WAIT_S, error_wait*2)


def fetchSchedule(url, etag, station, timeout=HTTP_TIMEOUT_S):
    """ Ask for the schedule of the camera, with the ETag of the one we have.

    Arguments:
        url: [str] Address of the schedule.
        etag: [str] ETag of the schedule we have, or None.
        station: [str] Station code (in the User-Agent).

    Keyword arguments:
        timeout: [float] Timeout of the request (s). HTTP_TIMEOUT_S by default.

    Return:
        (status, schedule, etag, retry_after): [tuple] HTTP status (0 on a network error or an unreadable answer),
            the schedule (dict) on a 200, the ETag of the schedule now, and the Retry-After of the answer (s) or
            None.
    """

    headers = {"Accept-Encoding": "gzip",
        "User-Agent": "GMN-frame-requests/{:s} ({:s})".format(CLIENT_VERSION, str(station).upper())}

    # An unchanged schedule is answered with a 304 and no body
    if etag:
        headers["If-None-Match"] = etag

    try:

        with urlopen(Request(url, headers=headers), timeout=timeout) as response:

            # Read the answer, compressed or not
            body = response.read(MAX_SCHEDULE_BYTES + 1)
            if len(body) > MAX_SCHEDULE_BYTES:
                raise ValueError("schedule larger than {:d} bytes".format(MAX_SCHEDULE_BYTES))

            if (response.headers.get("Content-Encoding") or "").lower() == "gzip":
                body = gzip.decompress(body)

            schedule = json.loads(body.decode("utf-8"))
            if not isinstance(schedule, dict):
                raise ValueError("the schedule is not a JSON object")

            return response.status, schedule, response.headers.get("ETag"), None

    # HTTP answers other than 2xx (also the 304 of an unchanged schedule)
    except HTTPError as e:

        retry_after = parseRetryAfter(e.headers.get("Retry-After") if e.headers else None)

        try:
            e.close()
        except Exception:
            pass

        return e.code, None, etag, retry_after

    # Network errors and unreadable answers
    except (URLError, OSError, ValueError, EOFError) as e:
        log.warning("Frame requests: schedule not read: {:s}".format(repr(e)))
        return 0, None, etag, None


class State(object):
    """ The state on the disk (state.json): the ETag, the time and the poll interval of the last schedule, and the
        windows. Written atomically (temporary file and rename), so a power cut never leaves half a file.
    """

    def __init__(self, path):
        """
        Arguments:
            path: [str] Path to the state file. A missing or broken file gives an empty state.
        """

        self.path = path
        self.data = {"etag": None, "generated": None, "poll_s": None, "windows": {}}

        try:
            with open(path) as f:
                data = json.load(f)

            if isinstance(data, dict):
                self.data.update(data)

        except (OSError, IOError, ValueError):
            pass

        # A broken windows entry is replaced by an empty one
        if not isinstance(self.data.get("windows"), dict):
            self.data["windows"] = {}


    def save(self):
        """ Write the state to the disk atomically. """

        dir_path = os.path.dirname(self.path)
        if dir_path:
            mkdirP(dir_path)

        tmp_path = self.path + ".tmp"
        with open(tmp_path, "w") as f:
            json.dump(self.data, f, indent=1, sort_keys=True)
            f.flush()
            os.fsync(f.fileno())

        os.replace(tmp_path, self.path)


def updateWindows(state, schedule, now):
    """ Take the windows of a new schedule: new ones are added; a window which has not started yet and is no longer
        in the schedule is dropped (the prediction moved); a window which has begun is kept whatever the schedule
        says now.

    Arguments:
        state: [State] State with the windows.
        schedule: [dict] The schedule (schema 3: windows with start_utc and end_utc).
        now: [float] Unix time.

    Return:
        (added, dropped): [tuple] Numbers of windows added and dropped.
    """

    windows = state.data["windows"]

    # Windows of the schedule, keyed by their start and end
    fresh = {}
    schedule_windows = schedule.get("windows") or []
    if not isinstance(schedule_windows, list):
        schedule_windows = []

    for w in schedule_windows:

        try:
            start_utc, end_utc = w["start_utc"], w["end_utc"]
            if (not isinstance(start_utc, str)) or (not isinstance(end_utc, str)):
                continue
            t0 = datetime2UnixTime(timeStringToDatetime(start_utc))
            t1 = datetime2UnixTime(timeStringToDatetime(end_utc))
        except (KeyError, TypeError, ValueError):
            continue

        if t1 > t0:
            fresh["{:d}_{:d}".format(int(t0), int(t1))] = {"start": t0, "end": t1, "status": "waiting"}

    # Add the new windows
    added = [k for k in fresh if k not in windows]
    for k in added:
        windows[k] = fresh[k]

    # Drop the withdrawn windows which have not started yet
    dropped = [k for k, w in windows.items()
        if (w.get("status") == "waiting") and (w["start"] > now) and (k not in fresh)]
    for k in dropped:
        del windows[k]

    state.data["generated"] = schedule.get("generated")

    return len(added), len(dropped)


def frameTime(name, station=None):
    """ Unix time of an RMS single frame from its file name.

    Arguments:
        name: [str] File name.

    Keyword arguments:
        station: [str] Only frames of this station are taken. None by default, frames of any station.

    Return:
        [float] Unix time, or None if the file is not a single frame (of the station).
    """

    m = IMAGE_PATTERN.match(name)
    if m is None:
        return None

    if (station is not None) and (m.group("station").upper() != str(station).upper()):
        return None

    try:
        return datetime2UnixTime(timestampFromFrameName(name))
    except ValueError:
        return None


def hourDirs(frames_dir, t0, t1):
    """ The hour directories of the RMS single frames covering a time range.

    Arguments:
        frames_dir: [str] Directory with the frames (data_dir/frame_dir).
        t0: [float] Unix time of the beginning.
        t1: [float] Unix time of the end.

    Return:
        [list] Paths <frames_dir>/YYYY/YYYYMMDD-DOY/YYYYMMDD-DOY_HH, in time order.
    """

    dirs = []
    t = int(t0//3600)*3600
    while t <= t1:
        dirs.append(os.path.join(frames_dir, time.strftime(FRAME_DIR_FORMAT, time.gmtime(t))))
        t += 3600

    return dirs


def framesIn(frames_dir, t0, t1, station=None):
    """ The frames saved by RMS from t0 to t1 (inclusive), and whether a later frame is already on the disk.

    Arguments:
        frames_dir: [str] Directory with the frames (data_dir/frame_dir).
        t0: [float] Unix time of the beginning of the window.
        t1: [float] Unix time of the end of the window.

    Keyword arguments:
        station: [str] Only frames of this station are taken. None by default.

    Return:
        (frames, later): [tuple] Sorted list of (unix time, path), and True if a frame after t1 exists.
    """

    frames = []
    later = False

    # The hour after the window is listed too, to find a later frame
    for dir_path in hourDirs(frames_dir, t0, t1 + 3600):

        try:
            names = os.listdir(dir_path)
        except OSError:
            continue

        for name in names:

            t = frameTime(name, station=station)
            if t is None:
                continue

            if t0 <= t <= t1:
                frames.append((t, os.path.join(dir_path, name)))

            elif t > t1:
                later = True

    return sorted(frames), later


def packWindow(station, window, frames, outbox, schedule_generated):
    """ Write one tar file with the frames of a window into the outbox, with a manifest (manifest.json first). The
        frames are stored as they are (JPEG/PNG do not compress). The file is written as .part and renamed when
        complete, and the .part is removed if writing fails.

    Arguments:
        station: [str] Station code.
        window: [dict] The window (start, end as unix times).
        frames: [list] Sorted list of (unix time, path) of the frames, not empty.
        outbox: [str] Directory of the tar files.
        schedule_generated: [str] Time the schedule was made (from the schedule).

    Return:
        [str] Path to the tar file.
    """

    mkdirP(outbox)

    # The name is given by the first and the last frame, the window is in the manifest
    path = os.path.join(outbox, archiveName(station, frames[0][0], frames[-1][0]))

    manifest = {
        "station": str(station).upper(),
        "window_start_utc": time.strftime("%Y%m%d_%H%M%S", time.gmtime(window["start"])),
        "window_end_utc": time.strftime("%Y%m%d_%H%M%S", time.gmtime(window["end"])),
        "n_frames": len(frames),
        "frames": [os.path.basename(p) for _, p in frames],
        "schedule_generated": schedule_generated,
        "client": "RMS FrameRequests {:s}".format(CLIENT_VERSION),
        }

    tmp_path = path + ".part"
    try:

        with tarfile.open(tmp_path, "w") as tar:

            # The manifest first
            data = json.dumps(manifest, indent=1).encode("utf-8")
            info = tarfile.TarInfo("manifest.json")
            info.size = len(data)
            info.mtime = int(time.time())
            tar.addfile(info, io.BytesIO(data))

            # Then the frames, without their directories
            for _, frame_path in frames:
                tar.add(frame_path, arcname=os.path.basename(frame_path))

        os.replace(tmp_path, path)

    # Never leave a partial file behind
    except BaseException:
        try:
            os.remove(tmp_path)
        except OSError:
            pass
        raise

    return path


def windowString(window):
    """ The window as text for the log.

    Arguments:
        window: [dict] The window (start, end as unix times).

    Return:
        [str] 'YYYYMMDD_HHMMSS-YYYYMMDD_HHMMSS' (UTC).
    """

    return "{:s}-{:s}".format(time.strftime("%Y%m%d_%H%M%S", time.gmtime(window["start"])),
        time.strftime("%Y%m%d_%H%M%S", time.gmtime(window["end"])))


def waitingForUpload(paths, queued, reread_s=QUEUE_REREAD_S):
    """ Which of the files are still waiting in the upload queue. A file is taken as uploaded only if it is missing
        from two reads of the queue reread_s apart, so that a read while the queue file is rewritten never makes a
        file which still waits look uploaded.

    Arguments:
        paths: [list] Paths of the files.
        queued: [function] Returns the set of the queued files (absolute paths), raises OSError or ValueError if
            the queue cannot be read. None if there is no upload queue.

    Keyword arguments:
        reread_s: [float] Pause before the second read (s). QUEUE_REREAD_S by default.

    Return:
        [set] The paths still waiting, all of them if the queue cannot be read.
    """

    if (not paths) or (queued is None):
        return set()

    waiting = set()
    for attempt in range(2):

        # Read the queue; if it cannot be read, every file is kept
        try:
            listed = queued()

        except (OSError, ValueError) as e:
            log.warning("Frame requests: the upload queue could not be read, its files are kept: {:s}".format(
                repr(e)))
            return set(paths)

        waiting |= set(p for p in paths if os.path.abspath(p) in listed)

        # Read again after a pause only if a file seems to have been uploaded
        if len(waiting) == len(paths):
            break

        if attempt == 0:
            time.sleep(reread_s)

    return waiting


def settleTime(config):
    """ Longest wait after the end of a window for its frames: SETTLE_MAX_S, or longer if the frames are saved so
        rarely that a block of them (RAW_FRAME_BLOCK) takes longer to fill, with two frames to spare.

    Arguments:
        config: [Config] Configuration.

    Return:
        [float] Time in seconds.
    """

    try:
        interval = float(getattr(config, "frame_save_aligned_interval", 5.0))
    except (TypeError, ValueError):
        interval = 5.0

    return max(SETTLE_MAX_S, (RAW_FRAME_BLOCK + 2)*interval)


def processWindows(state, station, frames_dir, outbox, mode, now, upload=None, flush=False, capture_stopped=None,
        settle_s=SETTLE_MAX_S, queued=None, reread_s=QUEUE_REREAD_S):
    """ Collect the frames of the windows which have ended, pack them and hand them over to the upload, and forget
        old windows (not while their file still waits in the upload queue, up to KEEP_QUEUED_S).

    A window is collected once a frame later than its end is on the disk, or settle_s after its end. With flush,
    every ended window is collected at once: the capture has stopped, so all its frames are on the disk. With
    capture_stopped, every window begun before the capture stopped is collected at once, with the frames there are
    (no more frames will come).

    Arguments:
        state: [State] State with the windows.
        station: [str] Station code.
        frames_dir: [str] Directory with the frames (data_dir/frame_dir).
        outbox: [str] Directory of the tar files.
        mode: [str] 'dry_run' (only log), 'outbox' (pack) or 'upload' (pack and upload).
        now: [float] Unix time.

    Keyword arguments:
        upload: [function] Called with the path of each tar file in the upload mode, returns True if it took the
            file. None by default.
        flush: [bool] Collect the ended windows without waiting for the frames. False by default.
        capture_stopped: [float] Unix time when the capture stopped and its last frames were on the disk, None
            while it runs. None by default.
        settle_s: [float] Longest wait for the frames after the end of a window (see settleTime). SETTLE_MAX_S by
            default.
        queued: [function] Returns the set of the files waiting in the upload queue (see waitingForUpload). None
            by default, no file waits.
        reread_s: [float] Pause before the queue is read again (see waitingForUpload). QUEUE_REREAD_S by default.

    Return:
        [int] Number of windows handled.
    """

    handled = 0
    windows = state.data["windows"]

    # Frames counted towards the limit: those of the other windows handled in the last LIMIT_PERIOD_S (by when they
    #   were handled, not when the windows were, so that catching up after a restart cannot go over)
    def sentBefore(w):
        return sum(v.get("n_frames", 0) for v in windows.values() if (v is not w)
            and (v.get("status") in LIMIT_STATUSES) and (v.get("handled_at", v["end"]) > now - LIMIT_PERIOD_S))

    for key in sorted(windows, key=lambda k: windows[k].get("start", 0)):

        w = windows[key]
        window_str = windowString(w)

        try:

            # A packed file which could not be handed over to the upload is tried again, within the limit (its
            #   frames count from when it is handed over)
            if (w.get("status") == "upload_failed") and (mode == "upload") and (upload is not None):

                path = os.path.join(outbox, w.get("file", ""))
                if (sentBefore(w) + w.get("n_frames", 0) <= MAX_FRAMES_PER_DAY) and os.path.isfile(path) \
                        and upload(path):
                    w["status"] = "handed_over"
                    w["handled_at"] = now
                    log.info("Requested window {:s}: {:s} put up for upload".format(window_str, path))
                    handled += 1

                continue

            # Only windows still waiting for their frames
            if w.get("status") != "waiting":
                continue

            # All frames of a window begun before the capture stopped are on the disk
            complete = (capture_stopped is not None) and (w["start"] <= capture_stopped)

            # Only ended windows, or begun ones whose frames are complete
            if (now < w["end"]) and (not complete):
                continue

            # Wait until the frames are on the disk, unless flushing or they are complete
            frames, later = framesIn(frames_dir, w["start"], w["end"], station=station)
            if (not flush) and (not complete) and (not later) and (now < w["end"] + settle_s):
                continue

            sent = sentBefore(w)

            # A window without frames (capture off, disk problem) is marked and not uploaded
            if not frames:
                w["status"] = "no_frames"
                log.info("Requested window {:s}: no frames saved".format(window_str))

            # A window which would go over the limit is skipped
            elif sent + len(frames) > MAX_FRAMES_PER_DAY:
                w["status"] = "over_limit"
                w["n_frames_skipped"] = len(frames)
                log.warning("Requested window {:s}: {:d} frames skipped, {:d} already sent in the last {:.0f} h "
                    "(limit {:d})".format(window_str, len(frames), sent, LIMIT_PERIOD_S/3600, MAX_FRAMES_PER_DAY))

            # Dry run: only log the frames
            elif mode == "dry_run":
                w["status"] = "dry_run"
                w["n_frames"] = len(frames)
                w["handled_at"] = now
                log.info("Requested window {:s}: {:d} frames (dry run, nothing packed), {:s} to {:s}".format(
                    window_str, len(frames), frames[0][1], frames[-1][1]))

            # Frames already packed for another window (windows overlapping in the schedule, or a window moved after
            #   its first version had begun): the same first and last frame mean the same frames, as all frames
            #   saved between them are taken, so the file is not packed and sent again
            elif any((v is not w) and (v.get("file") == archiveName(station, frames[0][0], frames[-1][0]))
                    for v in windows.values()):
                w["status"] = "duplicate"
                w["file_of"] = archiveName(station, frames[0][0], frames[-1][0])
                log.info("Requested window {:s}: its {:d} frames are already in {:s}, not sent again".format(
                    window_str, len(frames), w["file_of"]))

            # Pack the frames, and put the file up for upload in the upload mode
            else:

                path = packWindow(station, w, frames, outbox, state.data.get("generated"))
                w["file"] = os.path.basename(path)
                w["n_frames"] = len(frames)
                w["handled_at"] = now

                if mode == "upload" and (upload is not None):
                    if upload(path):
                        w["status"] = "handed_over"
                        log.info("Requested window {:s}: {:d} frames -> {:s}, put up for upload".format(
                            window_str, len(frames), path))

                    else:
                        w["status"] = "upload_failed"
                        log.warning("Requested window {:s}: {:d} frames -> {:s}, could not be put up for upload "
                            "(left in the outbox)".format(window_str, len(frames), path))

                else:
                    w["status"] = "packed"
                    log.info("Requested window {:s}: {:d} frames -> {:s} (outbox)".format(window_str,
                        len(frames), path))

            handled += 1

        # A window which cannot be packed is tried again a few times, then given up
        except Exception as e:

            w["errors"] = w.get("errors", 0) + 1
            log.warning("Requested window {:s}: frames not packed ({:d} of {:d}): {:s}".format(window_str,
                w["errors"], MAX_PACK_ERRORS, repr(e)))

            if w["errors"] >= MAX_PACK_ERRORS:
                w["status"] = "failed"
                handled += 1


    ### Forget old windows ###

    # Windows due to be forgotten FORGET_S after their end, but not before their frames have stopped counting towards
    #   the daily limit
    due = [k for k, w in windows.items() if (now > w["end"] + FORGET_S)
        and (now > w.get("handled_at", 0) + LIMIT_PERIOD_S)]

    # Their files still in the outbox, and which of them still wait in the upload queue (the station could not
    #   upload them yet)
    archives = {}
    for key in due:
        file_name = windows[key].get("file")
        if file_name and os.path.isfile(os.path.join(outbox, file_name)):
            archives[key] = os.path.join(outbox, file_name)

    waiting = waitingForUpload(sorted(archives.values()), queued, reread_s=reread_s)

    for key in due:

        w = windows[key]
        path = archives.get(key)

        # A file still waiting for the upload is kept with its window, up to KEEP_QUEUED_S after the window end
        if path in waiting:

            if now <= w["end"] + KEEP_QUEUED_S:
                if "kept_for_upload" not in w:
                    w["kept_for_upload"] = now
                    log.info("Requested window {:s}: {:s} still waits for the upload, kept until it is uploaded "
                        "(at most {:.0f} days after the window)".format(windowString(w), path, KEEP_QUEUED_S/86400))
                continue

            log.warning("Requested window {:s}: {:s} was never uploaded, deleted {:.0f} days after the window "
                "ended".format(windowString(w), path, KEEP_QUEUED_S/86400))

        # Forget the window with its file in the outbox
        file_name = w.get("file")
        if file_name:
            try:
                os.remove(os.path.join(outbox, file_name))
            except OSError:
                pass

        del windows[key]

    return handled


def requestsDir(config):
    """ Directory of the state file and the outbox (data_dir/FrameRequests).

    Arguments:
        config: [Config] Configuration.

    Return:
        [str] Path.
    """

    return os.path.join(os.path.abspath(os.path.expanduser(config.data_dir)), REQUESTS_DIR)


def frameRequestsUploadEnabled(config):
    """ Whether frame requests are configured to upload (independent of upload_enabled for regular archives).
        Never uploads for the unconfigured default station XX0001.

    Arguments:
        config: [Config] Configuration.

    Return:
        [bool] True if UploadManager should be started for frame requests.
    """

    mode = str(getattr(config, "frame_requests_mode", DEFAULT_MODE)).strip().lower()
    if mode not in MODES:
        mode = DEFAULT_MODE

    return (bool(getattr(config, "frame_requests", False))
        and bool(getattr(config, "save_frames", False))
        and (mode == "upload")
        and (str(getattr(config, "stationID", "")).upper() != "XX0001"))


def effectiveMode(config, upload_manager):
    """ What is done with the frames: the configured mode, only logging if the upload is not possible.

    Arguments:
        config: [Config] Configuration.
        upload_manager: [UploadManager] The running upload manager, or None.

    Return:
        [str] 'dry_run', 'outbox' or 'upload'.
    """

    mode = str(getattr(config, "frame_requests_mode", DEFAULT_MODE)).strip().lower()
    if mode not in MODES:
        mode = DEFAULT_MODE

    # Without an upload manager (or for the default XX0001 station code), windows are only logged
    if (mode == "upload") and ((upload_manager is None) or (str(getattr(config, "stationID", "")).upper() == "XX0001")):
        mode = "dry_run"

    return mode


def uploadFunction(upload_manager):
    """ Function handing a tar file over to the upload manager.

    Arguments:
        upload_manager: [UploadManager] The running upload manager, or None.

    Return:
        [function] Called with the path of a file, returns True if the upload manager took it.
    """

    def upload(path):

        if upload_manager is None:
            return False

        try:
            if hasattr(upload_manager, "addUrgentFiles"):
                upload_manager.addUrgentFiles([path])
            else:
                upload_manager.addFiles([path])
            return True

        except Exception as e:
            log.warning("Frame requests: {:s} not put up for upload: {:s}".format(path, repr(e)))
            return False

    return upload


def handleWindows(config, upload_manager=None, now=None, flush=False, capture_stopped=None,
        lock_timeout=LOCK_TIMEOUT_S):
    """ Load the state, handle the ended windows and save the state if it changed.

    Arguments:
        config: [Config] Configuration.

    Keyword arguments:
        upload_manager: [UploadManager] The running upload manager, or None. None by default.
        now: [float] Unix time. None by default, the current time.
        flush: [bool] Collect the ended windows without waiting for the frames. False by default.
        capture_stopped: [float] Unix time when the capture stopped and its last frames were on the disk, None
            while it runs. None by default.
        lock_timeout: [float] Longest wait for the state lock (s). LOCK_TIMEOUT_S by default.

    Return:
        [int] Number of windows handled.
    """

    if now is None:
        now = time.time()

    base_dir = requestsDir(config)
    if not os.path.isfile(os.path.join(base_dir, STATE_FILE)):
        return 0

    if not _STATE_LOCK.acquire(timeout=lock_timeout):
        log.warning("Frame requests: the state is busy, windows not handled")
        return 0

    try:

        state = State(os.path.join(base_dir, STATE_FILE))
        before = json.dumps(state.data, sort_keys=True)

        frames_dir = os.path.join(os.path.abspath(os.path.expanduser(config.data_dir)), config.frame_dir)

        # The files still waiting for the upload are read from the queue files of the upload manager, which keep
        #   them whether the upload manager runs or not
        handled = processWindows(state, config.stationID, frames_dir, os.path.join(base_dir, OUTBOX_DIR),
            effectiveMode(config, upload_manager), now, upload=uploadFunction(upload_manager), flush=flush,
            capture_stopped=capture_stopped, settle_s=settleTime(config), queued=lambda: queuedFiles(config),
            reread_s=QUEUE_REREAD_S)

        # Save only a changed state
        if json.dumps(state.data, sort_keys=True) != before:
            state.save()

    finally:
        _STATE_LOCK.release()

    return handled


def windowsWaiting(config, begun_before):
    """ Number of windows begun before a time which still wait for their frames.

    Arguments:
        config: [Config] Configuration.
        begun_before: [float] Unix time.

    Return:
        [int] Number of windows.
    """

    path = os.path.join(requestsDir(config), STATE_FILE)

    with _STATE_LOCK:
        state = State(path)

    return len([w for w in state.data["windows"].values()
        if (w.get("status") == "waiting") and (w.get("start", 0) <= begun_before)])


def flushEndedWindows(config, upload_manager=None, now=None, force=True):
    """ Pack the frames of the ended windows before the frames are made into a timelapse and deleted. Never raises.

    At the end of the night the capture has stopped (or switched to the day) and all frames of the night are on the
    disk, so every ended window is packed at once (force). At a session split the capture goes on and the last
    frames may not be on the disk yet, so only the windows whose frames are all there are packed; keepFramesFrom
    protects the frames of the others.

    Arguments:
        config: [Config] Configuration.

    Keyword arguments:
        upload_manager: [UploadManager] The running upload manager, or None. None by default.
        now: [float] Unix time. None by default, the current time.
        force: [bool] Pack every ended window without waiting for later frames. True by default.

    Return:
        [int] Number of windows handled.
    """

    if not getattr(config, "frame_requests", False):
        return 0

    try:
        handled = handleWindows(config, upload_manager=upload_manager, now=now, flush=force)
        if handled:
            log.info("Frame requests: {:d} ended windows handled before the frame cleanup".format(handled))

        return handled

    except Exception:
        log.exception("Frame requests: the ended windows could not be handled")
        return 0


def stateReadable(path):
    """ Whether the state file can be read: it is missing (no windows), or holds a dictionary.

    Arguments:
        path: [str] Path to the state file.

    Return:
        [bool] False if the file exists but cannot be read or is broken.
    """

    if not os.path.exists(path):
        return True

    try:
        with open(path) as f:
            data = json.load(f)

    except (OSError, IOError, ValueError):
        return False

    return isinstance(data, dict) and isinstance(data.get("windows", {}), dict)


def keepFramesFrom(config, now=None, unreadable=None):
    """ Time from which the frames must be kept by the frame cleanup: the start of the earliest window which has
        begun and is not handled yet (its frames are not packed). Never raises.

    A window still not handled KEEP_QUEUED_S after its end (the worker could not run or pack it, e.g. a broken
    state) no longer keeps its frames, with the same bound as a file waiting for the upload, so that a stuck
    window cannot keep the frames of all later nights on the disk for good.

    Arguments:
        config: [Config] Configuration.

    Keyword arguments:
        now: [float] Unix time. None by default, the current time.
        unreadable: [datetime] Returned when the state file exists but cannot be read (or on any error), as the
            windows waiting are not known: e.g. datetime.min to keep all frames. None by default.

    Return:
        [datetime] Naive UTC time, or None if no frames have to be kept.
    """

    if not getattr(config, "frame_requests", False):
        return None

    if now is None:
        now = time.time()

    try:

        # The state file is replaced atomically, so it can be read while the worker writes it. A file which
        #   cannot be read gives no windows, so the caller decides what is kept then
        path = os.path.join(requestsDir(config), STATE_FILE)
        if not stateReadable(path):
            log.warning("Frame requests: the state file {:s} cannot be read, the windows waiting are not "
                "known".format(path))
            return unreadable

        state = State(path)

        # The windows which have begun and still wait for their frames
        begun = [w for w in state.data["windows"].values()
            if (w.get("status") == "waiting") and (w.get("start", now + 1) <= now)]

        # Windows stuck for longer than KEEP_QUEUED_S after their end keep no frames any more. A window whose
        #   end cannot be read, or is not after its start, keeps its frames, so a broken entry never drops the
        #   frames of the others or its own
        starts = []
        for w in begun:

            try:
                end = float(w["end"])
                stuck = (end > float(w["start"])) and (now > end + KEEP_QUEUED_S)
            except (KeyError, TypeError, ValueError):
                stuck = False

            if stuck:
                window_str = windowString({"start": float(w["start"]), "end": end})
                log.warning("Frame requests: window {:s} was never handled, its frames are not kept any more "
                    "({:.0f} days after the window)".format(window_str, KEEP_QUEUED_S/86400))
                continue

            starts.append(w["start"])

        if not starts:
            return None

        keep_from = UTCFromTimestamp.utcfromtimestamp(min(starts))
        log.info("Frame requests: the frames from {:s} are kept for a window not handled yet".format(
            str(keep_from)))

        return keep_from

    except Exception:
        log.exception("Frame requests: the windows not handled yet could not be read")
        return unreadable


def frameRequestsActive(worker):
    """ Whether a worker is running and still asking for the schedule (not finishing the last night).

    Arguments:
        worker: [FrameRequests] The worker, or None.

    Return:
        [bool] True if the worker is active.
    """

    try:
        return (worker is not None) and worker.is_alive() and (worker.capture_end is None)

    except Exception:
        return False


class FrameRequests(threading.Thread):
    """ Worker thread polling the schedule of the camera and handling its windows while the camera captures.

    When the night capture ends the worker finishes: it asks for no more schedules, handles the windows of the night
    as their frames come to the disk, and stops by itself when none of them is left.
    """

    def __init__(self, config, upload_manager=None, rng=None):
        """
        Arguments:
            config: [Config] Configuration.

        Keyword arguments:
            upload_manager: [UploadManager] The running upload manager, or None. None by default.
            rng: [random.Random] Source of the random delays. None by default, a new one.
        """

        super(FrameRequests, self).__init__(name="rms-frame-requests")

        # Never keep the program from exiting
        self.daemon = True

        self.config = config
        self.upload_manager = upload_manager
        self.rng = rng if rng is not None else random.Random()

        self.station = str(config.stationID).upper()
        self.url = scheduleURL(SCHEDULE_URL, self.station)
        self.base_dir = requestsDir(config)
        self.state_path = os.path.join(self.base_dir, STATE_FILE)

        self.stop_event = threading.Event()

        # Set to cut a wait short (finish, capture stopped, stop)
        self.wake_event = threading.Event()

        # Unix time when the night capture ended (finishing: no more schedule requests), and when the capture stopped
        #   and its last frames were on the disk; None until then
        self.capture_end = None
        self.capture_stopped = None

        # The first request after a random delay, so that the cameras do not all ask at the same moment
        self.next_poll = time.time() + self.rng.uniform(0, START_JITTER_S)
        self.error_wait = ERROR_WAIT_S


    def pollSchedule(self, now):
        """ Ask for the schedule, take its windows and set the time of the next request. Never raises.

        Arguments:
            now: [float] Unix time.

        Return:
            [int] HTTP status, 0 on a network error or a failure.
        """

        status, retry_after = 0, None
        poll_s = None

        try:

            # The ETag of the schedule we have
            with _STATE_LOCK:
                state = State(self.state_path)
                etag = state.data.get("etag")

            # One request at a time, outside the lock
            status, schedule, etag, retry_after = fetchSchedule(self.url, etag, self.station)

            # Take the new schedule
            with _STATE_LOCK:

                state = State(self.state_path)

                if status == 200:
                    state.data["etag"] = etag
                    added, dropped = updateWindows(state, schedule, now)
                    state.data["poll_s"] = clampPollInterval(schedule.get("poll_s"))
                    log.info("Frame requests: schedule {:s}: {:d} windows, {:d} new, {:d} withdrawn".format(
                        str(schedule.get("generated")), len(schedule.get("windows") or []), added, dropped))

                elif status == 404:
                    log.info("Frame requests: no schedule for {:s}".format(self.station))

                state.save()
                poll_s = state.data.get("poll_s")

        except Exception:
            log.exception("Frame requests: the schedule could not be handled")
            status = 0

        # Next request: the normal interval, or the error wait
        self.next_poll, self.error_wait = nextPollTime(now, status, poll_s, self.error_wait,
            retry_after=retry_after, rng=self.rng)

        if status not in (200, 304, 404):
            log.warning("Frame requests: schedule request failed (HTTP {:d}), next try in {:.0f} min".format(
                status, (self.next_poll - now)/60))

        return status


    def finish(self, capture_end=None):
        """ The night capture has ended: ask for no more schedules, handle the windows of the night (begun before
            the end) as their frames come to the disk, then stop.

        Keyword arguments:
            capture_end: [float] Unix time the night capture ended. None by default, now.
        """

        if self.capture_end is None:
            self.capture_end = time.time() if capture_end is None else capture_end
            log.info("Frame requests: the night capture ended, handling the windows of the night")

        self.wake_event.set()


    def captureStopped(self, capture_stopped=None):
        """ The capture has stopped and its last frames are on the disk: the windows begun by then are collected at
            once, with the frames there are.

        Keyword arguments:
            capture_stopped: [float] Unix time the capture stopped. None by default, now.
        """

        if self.capture_stopped is None:
            self.capture_stopped = time.time() if capture_stopped is None else capture_stopped

        self.wake_event.set()


    def step(self, now):
        """ One round of the worker: ask for the schedule if it is time (not when finishing), then handle the ended
            windows; when finishing, stop once no window of the night is left. Never raises.

        Arguments:
            now: [float] Unix time.
        """

        finishing = self.capture_end is not None

        # Schedule requests only while the night is captured
        if (not finishing) and (now >= self.next_poll):
            self.pollSchedule(now)

        if self.stop_event.is_set():
            return

        try:
            handleWindows(self.config, upload_manager=self.upload_manager, now=now,
                capture_stopped=self.capture_stopped)

            # Finishing: stop when the windows of the night are all handled (later ones are for the next night)
            if finishing and (windowsWaiting(self.config, self.capture_end) == 0):
                log.info("Frame requests: all windows of the night handled, the worker stops")
                self.stop_event.set()

        except Exception:
            log.exception("Frame requests: the windows could not be handled")


    def run(self):
        """ Handle the windows every CHECK_INTERVAL_S and ask for the schedule when it is due, until stopped. """

        log.info("Frame requests: started for {:s}, mode {:s}".format(self.station,
            effectiveMode(self.config, self.upload_manager)))

        while not self.stop_event.is_set():

            try:
                self.step(time.time())

            except Exception:
                log.exception("Frame requests: worker error")

            if self.stop_event.is_set():
                break

            # Wait until the next check or request, whichever comes first, or until woken
            wait = CHECK_INTERVAL_S
            if self.capture_end is None:
                wait = min(wait, max(1.0, self.next_poll - time.time()))

            self.wake_event.wait(wait)
            self.wake_event.clear()


    def stop(self, timeout=STOP_TIMEOUT_S):
        """ Stop the worker and wait for it.

        Keyword arguments:
            timeout: [float] Longest wait for the worker to stop (s). STOP_TIMEOUT_S by default.

        Return:
            [bool] True if the worker has stopped.
        """

        self.stop_event.set()
        self.wake_event.set()

        if self.is_alive():
            self.join(timeout)

        # A worker in the middle of a request stops by itself when the request ends (at most HTTP_TIMEOUT_S)
        if self.is_alive():
            log.warning("Frame requests: the worker is still busy, it will stop by itself")
            return False

        return True


def startFrameRequests(config, upload_manager=None):
    """ Start the frame requests worker if the feature is on.

    Arguments:
        config: [Config] Configuration.

    Keyword arguments:
        upload_manager: [UploadManager] The running upload manager, or None. None by default.

    Return:
        [FrameRequests] The started worker, or None if the feature is off or could not be started.
    """

    global _ACTIVE_WORKER, _ATEXIT_REGISTERED

    if not getattr(config, "frame_requests", False):
        return None

    try:

        # The frames come from the saved single frames
        if not getattr(config, "save_frames", False):
            log.info("Frame requests are off: they need save_frames: true")
            return None

        # Never two workers at once: a worker still finishing the last night is replaced
        stopFrameRequests(_ACTIVE_WORKER)

        # The state directory
        base_dir = requestsDir(config)
        outbox = os.path.join(base_dir, OUTBOX_DIR)
        mkdirP(outbox)

        # No partial files left by an interrupted run (not while a replaced worker still packs)
        if _STATE_LOCK.acquire(timeout=STOP_TIMEOUT_S):
            try:
                for name in os.listdir(outbox):
                    if name.endswith(".part"):
                        try:
                            os.remove(os.path.join(outbox, name))
                        except OSError:
                            pass
            finally:
                _STATE_LOCK.release()

        # Stop the worker when the program exits
        if not _ATEXIT_REGISTERED:
            atexit.register(stopActiveFrameRequests)
            _ATEXIT_REGISTERED = True

        worker = FrameRequests(config, upload_manager=upload_manager)
        worker.start()
        _ACTIVE_WORKER = worker

        return worker

    except Exception:
        log.exception("Frame requests: the worker could not be started")
        return None


def stopFrameRequests(worker, timeout=STOP_TIMEOUT_S):
    """ Stop a frame requests worker. Safe to call with None and more than once. Never raises.

    Arguments:
        worker: [FrameRequests] The worker, or None.

    Keyword arguments:
        timeout: [float] Longest wait for the worker to stop (s). STOP_TIMEOUT_S by default.
    """

    global _ACTIVE_WORKER

    if worker is None:
        return

    try:
        worker.stop(timeout=timeout)

    except Exception:
        log.exception("Frame requests: the worker could not be stopped")

    if _ACTIVE_WORKER is worker:
        _ACTIVE_WORKER = None


def finishFrameRequests(worker, capture_end=None):
    """ Tell a worker that the night capture has ended: it asks for no more schedules, handles the windows of the
        night, then stops by itself. Safe to call with None. Never raises.

    Arguments:
        worker: [FrameRequests] The worker, or None.

    Keyword arguments:
        capture_end: [float] Unix time the night capture ended. None by default, now.
    """

    if worker is None:
        return

    try:
        worker.finish(capture_end=capture_end)

    except Exception:
        log.exception("Frame requests: the worker could not be told the capture ended")


def captureStoppedFrameRequests(worker, capture_stopped=None):
    """ Tell a worker that the capture has stopped and its last frames are on the disk, so the windows begun by
        then are collected at once. Safe to call with None. Never raises.

    Arguments:
        worker: [FrameRequests] The worker, or None.

    Keyword arguments:
        capture_stopped: [float] Unix time the capture stopped. None by default, now.
    """

    if worker is None:
        return

    try:
        worker.captureStopped(capture_stopped=capture_stopped)

    except Exception:
        log.exception("Frame requests: the worker could not be told the capture stopped")


def stopActiveFrameRequests():
    """ Stop the running worker, if any (at the program exit). Never raises. """

    stopFrameRequests(_ACTIVE_WORKER)
