""" Live station status screen.

A full-screen terminal view of a running station, refreshed every few seconds: what RMS is doing now, the sky
conditions from the stars of the last images, the capture, detection and upload progress, and the state of the
system. It works over SSH and on a Raspberry Pi, and needs no display:

    python -m RMS status --live

The screen only reads: the station log (only the new bytes on each refresh), the files of the current night
(new files are read once and cached by name), the upload queue, the processing status, and once a minute the
slower probes (camera ping, time sync, observation database). It never writes a file and never takes a lock, so
it can't disturb the capture.
"""

from __future__ import print_function, division, absolute_import

import collections
import contextlib
import datetime
import io
import json
import math
import os
import pickle
import re
import select
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

from RMS.CaptureDuration import captureDuration
from RMS.Formats.FFfile import filenameToDatetime, validFFName
from RMS.Formats.ObservationSummary import OBSERVATION_SUMMARY_NAME_JSON, OBSERVATION_SUMMARY_WORKING_NAME_JSON, \
    pingOnce
from RMS.Misc import RmsDateTime
from Utils.StationStatus import readObservationRecords


# Refresh interval of the screen (s)
REFRESH_INTERVAL = 5

# Interval of the slow probes: camera ping, time sync, observation database, next capture (s)
SLOW_PROBE_INTERVAL = 60

# Files younger than this may still be being written, they are read on a later refresh (s)
MIN_FILE_AGE = 2.0

# Number of the most recent FF files whose stars give the current sky conditions
RECENT_FF_COUNT = 10

# Without a detection result newer than this, the sky conditions are unknown (s)
SKY_STALE_AGE = 15*60

# Maximum number of detection backup files read in one refresh, so a long night doesn't stall the first refresh
MAX_BACKUPS_PER_REFRESH = 200

# Number of FF files whose star rows are kept for the sky verdict
KEPT_STAR_ROWS = 30

# Only the end of a log longer than this is read when the screen starts (bytes)
LOG_INITIAL_MAX_BYTES = 32*1024**2

# Number of log lines kept for the log panel
LOG_KEPT_LINES = 200

# A gap between frame times longer than this many frame periods means dropped frames
DROPPED_FRAME_GAP = 1.5

# With the Sun higher than this (deg) the sky is too bright to tell clouds from the number of stars (the end of
#   nautical twilight; on real nights the stars fade from about -13 deg and are gone at -9 deg)
TWILIGHT_SUN_ALT = -12.0

# The window of the recent dropped frames (s)
RECENT_DROPS_WINDOW = 10*60

# Name of the folder with one subfolder per camera on a multi-camera station
STATIONS_DIR = os.path.join("~", "source", "Stations")

# Name pattern of a night directory in CapturedFiles
NIGHT_DIR_PATTERN = r"^{:s}_\d{{8}}_\d{{6}}_\d{{6}}$"

# A line of the station log: time (UTC), level, module, line number, message
LOG_LINE_RE = re.compile(r"^(\d{4}/\d{2}/\d{2} \d{2}:\d{2}:\d{2})-([A-Z]+)-([^ ]*?)-line:(\d+) - (.*)$")

# What the station is doing, from the last of these log messages (the text in the message, the phase shown)
LOG_PHASES = [
    ("Program start", "starting"),
    ("Next start time:", "waiting for the capture"),
    ("to start recording for", "waiting for the capture"),
    ("before capture start", "waiting for the capture"),
    ("Freeing up disk space", "freeing disk space"),
    ("Starting capture for", "capturing"),
    ("Starting continuous capture now", "capturing"),
    ("Capturing in nighttime mode", "capturing (night)"),
    ("Capturing in daytime mode", "capturing (day, no FF files)"),
    ("Reboot did not happen", "capturing"),
    ("Ending capture", "ending the capture"),
    ("Finishing up the detection", "finishing the detection"),
    ("Running the detection on", "finishing the detection"),
    ("Waiting for the detection to finish", "finishing the detection"),
    ("Detection finished!", "collecting the results"),
    ("Collecting results", "collecting the results"),
    ("Filtering out detections using machine learning", "processing: machine learning filter"),
    ("Astrometric calibration", "processing: calibration"),
    ("Recalibrating astrometry", "processing: recalibration"),
    ("Making a flat", "processing: flat"),
    ("Generating a timelapse", "processing: timelapse"),
    ("Calling finalize observation summary", "processing: observation summary"),
    ("Archiving detections to", "processing: archiving"),
    ("Adding files to upload list", "queueing the upload"),
    ("Processing frame files", "processing the saved frames"),
    ("from saved frames", "processing the saved frames"),
    ("from external script", "running the external script"),
    ("Trying to reboot after processing", "reboot pending"),
    ("Reboot delayed", "reboot pending"),
    ("Rebooting now!", "rebooting"),
    ("Found partially-processed data", "reprocessing an earlier night"),
    ("No more disk space can be freed up!", "STOPPED: disk full"),
]

# The phases of a running capture
CAPTURE_PHASES = ("capturing", "capturing (night)", "capturing (day, no FF files)")

# Log messages of camera problems, and of a camera which came back
CAMERA_PROBLEM_KEYS = ("Camera connection failed", "GST ERROR", "Frame grabbing failed",
                       "Waiting for the video device to be reconnected", "heartbeat stale",
                       "BufferedCapture process died")
CAMERA_RECONNECT_KEY = "reconnected successfully"
WATCHDOG_RESTART_KEY = "WATCHDOG: Restarting BufferedCapture"

# Log messages of the logging pipeline losing records
LOGGER_PROBLEM_KEYS = ("log records were dropped", "Logging pipeline restarted by watchdog")

# Every text the log messages are looked at for: one search for all of them first skips the many other messages
LOG_KEYS_RE = re.compile("|".join(re.escape(key) for key in
    [key for key, _ in LOG_PHASES] + list(CAMERA_PROBLEM_KEYS) + list(LOGGER_PROBLEM_KEYS)
    + [CAMERA_RECONNECT_KEY, WATCHDOG_RESTART_KEY, "Data directory:", "New data directory:", "Buffer fill:",
       "transition detected", "Running detection on file:", "Compression time:", "Saving time:", "Detected stars:",
       " detected meteors:", "Upload successful", "Uploading failed",
       "Exception during SFTP upload", "Failed to open SFTP connection", "SSH connection failed", "Upload delayed",
       "GB for next night", "Traceback (most recent call last)"]))

# Characters of the star count sparkline, from the lowest to the highest
SPARK_CHARS_UNICODE = u"▁▂▃▄▅▆▇█"
SPARK_CHARS_ASCII = "_.-:=+*#"

# ANSI colours
ANSI_COLOURS = {'red': "\033[31m", 'green': "\033[32m", 'yellow': "\033[33m", 'cyan': "\033[36m",
                'bold': "\033[1m", 'dim': "\033[2m", 'title': "\033[1;7m"}
ANSI_RESET = "\033[0m"
ANSI_ESCAPE_RE = re.compile(r"\033\[[0-9;?]*[A-Za-z]")



### Small helpers ###

def _parseLogTime(text):
    """ The time of a log line.

    Arguments:
        text: [str] Time as written in the log (YYYY/MM/DD HH:MM:SS, UTC).

    Return:
        [datetime] The time (naive UTC), None if it can't be parsed.
    """

    # Times in the log have no fractions of a second
    try:
        return datetime.datetime.strptime(text, "%Y/%m/%d %H:%M:%S")
    except ValueError:
        return None


def _parseIsoTime(text):
    """ A time written by the observation summary or the processing status (ISO format, maybe with a time zone).

    Arguments:
        text: [str] The time.

    Return:
        [datetime] The time (naive UTC), None if it can't be parsed.
    """

    if not text:
        return None

    # The time zone is UTC in these files, it is dropped to compare with the naive UTC times
    text = str(text).strip().replace("T", " ")
    text = re.sub(r"(\+00:?00|Z)$", "", text)

    # With or without the fractions of a second
    for fmt in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.datetime.strptime(text, fmt)
        except ValueError:
            continue

    return None


def formatAge(seconds):
    """ A duration as short text, e.g. 45 s, 12 min, 3h05m, 2d04h.

    Arguments:
        seconds: [float] The duration (s).

    Return:
        [str] The duration as text, '?' if it is unknown.
    """

    if seconds is None:
        return "?"

    seconds = max(0, int(seconds))

    # Seconds up to 100, then minutes, hours and minutes, days and hours
    if seconds < 100:
        return "{:d} s".format(seconds)

    if seconds < 3600:
        return "{:d} min".format(seconds//60)

    if seconds < 86400:
        return "{:d}h{:02d}m".format(seconds//3600, (seconds%3600)//60)

    return "{:d}d{:02d}h".format(seconds//86400, (seconds%86400)//3600)


def _median(values):
    """ The median of a list of numbers, None if it is empty. """

    return float(np.median(values)) if len(values) else None


def _percentile(values, q):
    """ A percentile (0-100) of a list of numbers, None if it is empty. """

    return float(np.percentile(values, q)) if len(values) else None


def sparkline(values, width, unicode_ok=True):
    """ A text sparkline of the values, the oldest on the left, scaled from 0 to the largest value. More values
        than the width are put into width bins of consecutive values, each shown by its median.

    Arguments:
        values: [list] The values.
        width: [int] Maximum number of characters.

    Keyword arguments:
        unicode_ok: [bool] Use the Unicode block characters, else plain ASCII. True by default.

    Return:
        [str] The sparkline.
    """

    chars = SPARK_CHARS_UNICODE if unicode_ok else SPARK_CHARS_ASCII
    values = list(values)
    if (not values) or (width <= 0):
        return ""

    # Bin the values to fit the width
    if len(values) > width:
        edges = [int(round(i*len(values)/width)) for i in range(width + 1)]
        values = [_median(values[edges[i]:edges[i + 1]]) for i in range(width)]

    # Scale from zero, so a cloudy stretch shows low against a clear one
    top = max(values)
    if top <= 0:
        return chars[0]*len(values)

    return "".join(chars[min(len(chars) - 1, int(round(v/top*(len(chars) - 1))))] for v in values)


def readTextFile(path):
    """ The contents of a small text file, None if it can't be read. """

    # A missing or unreadable file is not an error for the screen
    try:
        with open(path, "r") as f:
            return f.read()
    except (IOError, OSError, UnicodeDecodeError):
        return None


def readJsonFile(path):
    """ The contents of a JSON file, None if it is missing or can't be read (e.g. while it is being replaced). """

    text = readTextFile(path)
    if text is None:
        return None

    # A file being replaced can be read half-written
    try:
        return json.loads(text)
    except ValueError:
        return None



### The station log ###

def stationLogs(log_dir, station_id):
    """ The log files of the capture, log_<station ID>_*.log, from the oldest to the newest by modification time.
        Other tools write their own logs into the same folder (reprocess_log_..., detection_log_...), which are not
        the station log.

    Arguments:
        log_dir: [str] The log folder.
        station_id: [str] The station ID.

    Return:
        [list] Paths of the log files, the current one last; empty if there is none.
    """

    prefix = "log_{:s}_".format(station_id)

    # No log folder yet
    try:
        entries = list(os.scandir(log_dir))
    except OSError:
        return []

    logs = []
    # The station logs with their modification times
    for entry in entries:
        if (not entry.name.startswith(prefix)) or (not entry.name.endswith(".log")):
            continue

        try:
            logs.append((entry.stat().st_mtime, entry.name, entry.path))
        except OSError:
            continue

    # By modification time, by name when two have the same time
    return [path for _, _, path in sorted(logs)]


class LogTail(object):
    def __init__(self, log_dir, station_id, initial_max_bytes=LOG_INITIAL_MAX_BYTES):
        """ Follows the station log: reads only the bytes added since the last read, follows the switch to a new
            log file, and keeps what the screen shows (the phase, camera and upload events, the last lines).

        Arguments:
            log_dir: [str] The log folder.
            station_id: [str] The station ID.

        Keyword arguments:
            initial_max_bytes: [int] Only the end of a longer log is read at the start. LOG_INITIAL_MAX_BYTES by
                default.
        """

        self.log_dir = log_dir
        self.station_id = station_id
        self.initial_max_bytes = initial_max_bytes

        # The file being followed, the read position and the start of an unfinished line
        self.path = None
        self.offset = 0
        self.partial = b""

        # A traceback being collected (its level and lines)
        self.pending_traceback = None

        # The last time and level of a line with a prefix, given to the lines of a traceback
        self.last_time = None
        self.last_level = "INFO"

        # Time of the first line read (the counts are since then if the program start was not seen)
        self.first_time = None

        self.resetSession()


    def resetSession(self):
        """ Clear what is counted since the program started (called at a 'Program start' line). """

        self.program_start = None
        self.phase = None
        self.phase_time = None
        self.capture_active = False
        self.capture_phase = None
        self.next_night_opened = False
        self.data_dir_name = None
        self.capture_start = None
        self.capture_hours = None
        self.continuous = False
        self.next_start = None
        self.tracebacks = 0
        self.warnings = 0
        self.errors = 0
        self.camera_problems = 0
        self.last_camera_problem = None
        self.camera_waiting = False
        self.reconnects = 0
        self.watchdog_restarts = 0
        self.logger_problems = 0
        self.buffer_fill = None
        self.compression = None
        self.saving = None
        self.ff_detected = 0
        self.meteors = 0
        self.star_counts = collections.deque(maxlen=KEPT_STAR_ROWS*4)
        self.detecting = collections.deque(maxlen=100)
        self.upload_ok = None
        self.upload_fail = None
        self.upload_delayed = None
        self.need_gb = None
        self.lines = collections.deque(maxlen=LOG_KEPT_LINES)


    def update(self):
        """ Read what was added to the log since the last call. """

        logs = stationLogs(self.log_dir, self.station_id)
        if not logs:
            return

        path = logs[-1]

        # When the screen starts, the previous log is read first: after a rollover of the log the start of the run
        #   and of the night are there
        if self.path is None:
            if len(logs) > 1:
                self._open(logs[-2], from_end=True)
                self._readNew()

            self._open(path, from_end=True)

        # A new log file (a rollover or a new start): finish the old one first, then start the new one
        elif path != self.path:
            self._readNew()
            self._open(path)

        self._readNew()


    def _open(self, path, from_end=False):
        """ Start following a log file.

        Arguments:
            path: [str] The log file.

        Keyword arguments:
            from_end: [bool] Read only the end of a file longer than initial_max_bytes. False by default.
        """

        self.path = path
        self.offset = 0
        self.partial = b""

        # Skip the beginning of a long file
        if from_end:
            try:
                size = os.path.getsize(path)
            except OSError:
                size = 0

            if size > self.initial_max_bytes:
                self.offset = size - self.initial_max_bytes

                # The first line read is incomplete, it is dropped
                self.partial = None


    def _readNew(self):
        """ Read the new bytes of the current file and handle its complete lines. """

        # Read the bytes added since the last read
        try:
            size = os.path.getsize(self.path)

            # A file which got shorter was replaced, it is read from the start
            if size < self.offset:
                self.offset = 0
                self.partial = b""

            if size == self.offset:
                return

            with open(self.path, "rb") as f:
                f.seek(self.offset)
                data = f.read(size - self.offset)

        except (IOError, OSError):
            return

        self.offset += len(data)

        # After a start in the middle of the file, the incomplete first line is dropped
        if self.partial is None:
            cut = data.find(b"\n")
            if cut < 0:
                return

            data = data[cut + 1:]
            self.partial = b""

        # The incomplete last line is kept for the next read
        data = self.partial + data
        lines = data.split(b"\n")
        self.partial = lines.pop()

        for raw in lines:
            self.handleLine(raw.decode("utf-8", "replace").rstrip("\r"))


    def handleLine(self, line):
        """ Take in one line of the log.

        Arguments:
            line: [str] The line, without the line end.
        """

        match = LOG_LINE_RE.match(line)

        # A line without the prefix belongs to the message before it, e.g. the lines of a traceback
        if match is None:
            if "Traceback (most recent call last)" in line:
                self.tracebacks += 1
                self.pending_traceback = [self.last_time, self.last_level, []]

            elif (self.pending_traceback is not None) and line.strip():
                self.pending_traceback[2].append(line.strip())

            return

        self._flushTraceback()

        time_text, level, module, _, msg = match.groups()
        line_time = _parseLogTime(time_text)
        self.last_time, self.last_level = line_time, level

        if self.first_time is None:
            self.first_time = line_time

        # Count the warnings and errors
        if level == "WARNING":
            self.warnings += 1
        elif level in ("ERROR", "CRITICAL"):
            self.errors += 1

        # Only the messages with one of the looked for texts are looked at closely
        if LOG_KEYS_RE.search(msg):

            # A new program run starts the counts again
            if msg.startswith("Program start"):
                self.resetSession()
                self.program_start = line_time

            # A traceback logged in the message itself (log.exception) is counted too
            if "Traceback (most recent call last)" in msg:
                self.tracebacks += 1

            self._phase(line_time, msg)
            self._events(line_time, level, msg)

        # The lines shown in the log panel (the debug lines are too many to be useful there)
        if level != "DEBUG":
            self.lines.append((line_time, level, module, msg))


    def _flushTraceback(self):
        """ Add a collected traceback to the log panel as one line with its last line (the error). """

        if self.pending_traceback is None:
            return

        line_time, level, tb_lines = self.pending_traceback
        self.pending_traceback = None

        last = tb_lines[-1] if tb_lines else "?"
        self.lines.append((line_time, "ERROR" if level not in ("ERROR", "CRITICAL") else level, "traceback",
                           "Traceback: {:s}".format(last)))


    def _captureActive(self, msg):
        """ Whether a capture records now, apart from the phase: a continuous capture which doesn't reboot starts
            the next night's recording ("New data directory") before it ends and processes the previous night,
            and logs the next capture phase only once that processing is done. """

        # A capture phase starts a recording
        for key, phase in LOG_PHASES:
            if (key in msg) and (phase in CAPTURE_PHASES):
                self.capture_active = True
                self.capture_phase = phase
                self.next_night_opened = False
                return

        # The next night's directory opened during a recording: it records on after the previous night ends
        if msg.startswith("New data directory:") and self.capture_active:
            self.next_night_opened = True

        # The end of a recording, unless the next night already records
        elif msg.startswith("Ending capture before reboot"):
            self.capture_active = False

        elif msg.startswith("Ending capture"):
            self.capture_active = self.next_night_opened
            self.next_night_opened = False

        # A continuous capture switches between night and day while it may still process the previous night
        elif "Night->Day transition detected" in msg:
            self.capture_phase = "capturing (day, no FF files)"

        elif "Day->Night transition detected" in msg:
            self.capture_phase = "capturing (night)"

        # Waiting, a reboot or a full disk: nothing records
        elif any(key in msg for key in ("Next start time:", "to start recording for", "before capture start",
                                        "Rebooting now!", "No more disk space can be freed up!")):
            self.capture_active = False
            self.next_night_opened = False

    def _phase(self, line_time, msg):
        """ Update the phase and the capture window from a log message. """

        # The phase is the one of the last of the phase messages
        for key, phase in LOG_PHASES:
            if key in msg:
                self.phase = phase
                self.phase_time = line_time
                break

        self._captureActive(msg)

        # The night directory of the capture (only its name: the screen may run on a copy of the data). A
        #   continuous capture moves on to the next night's directory without a restart
        if msg.startswith("Data directory:") or msg.startswith("New data directory:"):
            data_dir_name = os.path.basename(msg.split(":", 1)[1].strip().rstrip("/\\"))

            # The detection counts of the log belong to one night: a new night starts them again
            if data_dir_name != self.data_dir_name:
                self.ff_detected = 0
                self.meteors = 0

            self.data_dir_name = data_dir_name

        # The capture window
        match = re.match(r"Starting capture for ([0-9.]+) hours", msg)
        if match:
            self.capture_start = line_time
            self.capture_hours = float(match.group(1))
            self.continuous = False
            self.next_start = None

        # A continuous capture has no end
        if msg.startswith("Starting continuous capture now"):
            self.capture_start = line_time
            self.capture_hours = None
            self.continuous = True
            self.next_start = None

        # The next start when waiting
        match = re.match(r"Next start time: (\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})", msg)
        if match:
            self.next_start = _parseIsoTime(match.group(1))

        match = re.match(r"Waiting (?:(\d+) days?, )?(\d+):(\d{2}):(\d{2})(?:\.\d+)? to start recording", msg)
        # The next start from the waiting time
        if match and (line_time is not None):
            days = int(match.group(1)) if match.group(1) else 0
            self.next_start = line_time + datetime.timedelta(days=days, hours=int(match.group(2)),
                                                             minutes=int(match.group(3)),
                                                             seconds=int(match.group(4)))


    def _events(self, line_time, level, msg):
        """ Count the camera, detection, upload and logging events of a log message. """

        # Camera problems and recoveries
        if any(key in msg for key in CAMERA_PROBLEM_KEYS):
            self.camera_problems += 1
            self.last_camera_problem = (line_time, msg)
            if "Waiting for the video device" in msg:
                self.camera_waiting = True

        if CAMERA_RECONNECT_KEY in msg:
            self.reconnects += 1
            self.camera_waiting = False

        if WATCHDOG_RESTART_KEY in msg:
            self.watchdog_restarts += 1

        # The capture buffer and its dropped frames (GStreamer)
        match = re.match(r"Buffer fill: ([0-9.]+)%\. Dropped frames: (\d+) \(last 10 min\), (\d+) this session", msg)
        if match:
            self.buffer_fill = (line_time, float(match.group(1)), int(match.group(2)), int(match.group(3)))

        # The time needed to compress and save an FF file
        match = re.match(r"Compression time: ([0-9.]+) s", msg)
        if match:
            self.compression = float(match.group(1))

        match = re.match(r"Saving time: ([0-9.]+) s", msg)
        if match:
            self.saving = float(match.group(1))

        # The detection: stars and meteors of each FF file. The star counts are kept with the time of their FF file
        #   (the detection may run long after the capture). The log doesn't say which file a count belongs to:
        #   it gets the time of the oldest file whose detection started and has no count yet. With one detection
        #   at a time that is its own file; with several in parallel the counts of neighbouring files may swap,
        #   but every time kept is the time of an image whose detection finished by then, so the newest time
        #   kept is never later than the newest image detected (old images are never taken for the sky of now),
        #   and the medians of the sky verdict don't depend on the order. A count whose file isn't known is not
        #   kept
        if msg.startswith("Running detection on file:"):
            ff_name = os.path.basename(msg.split(":", 1)[1].strip())
            self.detecting.append(filenameToDatetime(ff_name) if validFFName(ff_name) else None)

        match = re.match(r"Detected stars: (\d+)", msg)
        if match:
            self.ff_detected += 1
            ff_time = self.detecting.popleft() if self.detecting else None
            if ff_time is not None:
                self.star_counts.append((ff_time, int(match.group(1))))

        match = re.match(r"\S+ detected meteors: (\d+)", msg)
        if match:
            self.meteors += int(match.group(1))

        # Upload
        if msg.startswith("Upload successful"):
            self.upload_ok = line_time

        if msg.startswith("Uploading failed") or msg.startswith("Exception during SFTP upload") \
                or msg.startswith("Failed to open SFTP connection") or msg.startswith("SSH connection failed"):
            self.upload_fail = (line_time, msg)

        match = re.match(r"Upload delayed for [0-9.]+ min until (.+) UTC", msg)
        if match:
            self.upload_delayed = (line_time, match.group(1).strip())

        # Logging pipeline
        if any(key in msg for key in LOGGER_PROBLEM_KEYS):
            self.logger_problems += 1

        # Disk space needed for a night, as the capture estimated it
        match = re.match(r"Need ([0-9.]+) GB for next night", msg)
        if match:
            self.need_gb = float(match.group(1))



### The files of the night ###

def readBackupFile(path):
    """ Read a detection backup file (see QueuedPool.saveBackupFile): the results of one FF file.

    Arguments:
        path: [str] Path of the backup file.

    Return:
        [dict or None] The FF name, the number of stars, the star rows (CALSTARS rows), the median FWHM and
            background, and the number of meteors; None if the file can't be read yet (e.g. being written).
    """

    from RMS.DetectStarsAndMeteors import starRows

    # Load the file quietly (RMS.Pickling.loadPickle prints a message for a file which is still being written)
    try:
        with open(path, "rb") as f:
            if sys.version_info[0] < 3:
                backup = pickle.load(f)
            else:
                backup = pickle.load(f, encoding="latin1")

        outputs = backup.outputs
        ff_name, star_data = outputs[0], outputs[1]
        meteors = outputs[2] if len(outputs) > 2 else []
        rows = starRows(star_data)

    except Exception:
        return None

    # The median FWHM (old results have no FWHM, -1) and background of the stars
    fwhm = [row[4] for row in rows if row[4] > 0]
    background = [row[5] for row in rows]

    return {'ff_name': ff_name, 'stars': len(rows), 'rows': rows, 'fwhm': _median(fwhm),
            'background': _median(background), 'meteors': len(meteors) if meteors is not None else 0}


class NightFiles(object):
    def __init__(self, night_dir):
        """ The files of a night directory: FF files, fireball clips and the detection backups. Each new file is
            looked at once; the names are cached.

        Arguments:
            night_dir: [str] The night directory.
        """

        self.night_dir = night_dir
        self.ff_times = {}
        self.fr_names = set()
        self.backups_seen = set()
        self.backups_bad = {}
        self.results = {}
        self.backups_present = 0


    def update(self, now_ts=None, max_backups=MAX_BACKUPS_PER_REFRESH):
        """ Look for new files and read the new detection backups.

        Keyword arguments:
            now_ts: [float] The current Unix time (to skip files still being written). None for now.
            max_backups: [int] Maximum number of backups read in this call, None for all.
                MAX_BACKUPS_PER_REFRESH by default.
        """

        if now_ts is None:
            now_ts = time.time()

        # The night directory can be removed (e.g. by the disk clean-up)
        try:
            entries = list(os.scandir(self.night_dir))
        except OSError:
            return

        # New FF files, fireball clips and backups
        pending = []
        backups_present = 0
        for entry in entries:
            name = entry.name

            if name.startswith("rms_queue_bkup_") and name.endswith(".pickle"):
                backups_present += 1
                if name not in self.backups_seen:
                    pending.append(entry)
                continue

            if (name in self.ff_times) or (name in self.fr_names):
                continue

            if name.startswith("FF") and validFFName(name):

                # A file still being written is counted on the next refresh
                try:
                    if now_ts - entry.stat().st_mtime < MIN_FILE_AGE:
                        continue
                except OSError:
                    continue

                try:
                    self.ff_times[name] = filenameToDatetime(name)
                except Exception:
                    self.ff_times[name] = None

            elif name.startswith("FR") and name.endswith(".bin"):
                self.fr_names.add(name)

        self.backups_present = backups_present

        # The newest backups first (the counter in the name grows), so the sky is current from the first refresh
        def _counter(entry):
            """ The counter in the name of a backup file (rms_queue_bkup_<counter>_<random>.pickle). """

            parts = entry.name.split("_")
            # A name without a counter goes last
            try:
                return int(parts[3])
            except (IndexError, ValueError):
                return -1

        pending.sort(key=_counter, reverse=True)

        # Read the new backups which are complete
        for entry in pending[:max_backups]:

            # A file still being written is read on the next refresh
            try:
                if now_ts - entry.stat().st_mtime < MIN_FILE_AGE:
                    continue
            except OSError:
                continue

            result = readBackupFile(entry.path)

            # A file which can't be read is given up after a few tries
            if result is None:
                self.backups_bad[entry.name] = self.backups_bad.get(entry.name, 0) + 1
                if self.backups_bad[entry.name] >= 3:
                    self.backups_seen.add(entry.name)
                continue

            # The time of the FF file, from its name
            try:
                result['time'] = filenameToDatetime(result['ff_name'])
            except Exception:
                result['time'] = None

            self.backups_seen.add(entry.name)
            self.results[result['ff_name']] = result

        # Keep the star rows only of the newest FF files
        names = sorted(self.results)
        for name in names[:-KEPT_STAR_ROWS]:
            self.results[name]['rows'] = None


    def lastFFTime(self):
        """ The time of the newest FF file (naive UTC), None if there is none. """

        times = [t for t in self.ff_times.values() if t is not None]
        return max(times) if times else None



### Dropped frames from the frame time files ###

class FrameTimes(object):
    def __init__(self, times_dir, station_id, fps):
        """ Dropped frames from the frame time (FT) files the capture writes for every block of frames. Each file
            is read once.

        Arguments:
            times_dir: [str] The TimeFiles folder.
            station_id: [str] The station ID.
            fps: [float] Frames per second of the camera.
        """

        self.times_dir = times_dir
        self.station_id = station_id
        self.fps = fps
        self.blocks = {}
        self.scanned_hours = set()


    def update(self, start, now, now_ts=None):
        """ Read the new FT files of the hours between the start and now.

        Arguments:
            start: [datetime] Start of the window (naive UTC).
            now: [datetime] Now (naive UTC).

        Keyword arguments:
            now_ts: [float] The current Unix time (to skip files still being written). None for now.
        """

        if now_ts is None:
            now_ts = time.time()

        if (start is None) or (now is None) or (start > now):
            return

        # At most a day back
        start = max(start, now - datetime.timedelta(days=1))

        # The hour folders of the window. The past hours are listed once, the last two on every refresh
        hour = start.replace(minute=0, second=0, microsecond=0)
        recent = now - datetime.timedelta(hours=2)
        while hour <= now:
            subdir = hour.strftime("%Y/%Y%m%d-%j/%Y%m%d-%j_%H")
            if (subdir not in self.scanned_hours) or (hour >= recent):
                self._readHour(os.path.join(self.times_dir, subdir), now_ts)

                if hour < recent:
                    self.scanned_hours.add(subdir)

            hour += datetime.timedelta(hours=1)


    def _readHour(self, hour_dir, now_ts):
        """ Read the new FT files of an hour folder. """

        from RMS.Formats.FTfile import readBuffer

        # An hour folder which doesn't exist yet has no files
        try:
            entries = list(os.scandir(hour_dir))
        except OSError:
            return

        prefix = "FT_{:s}_".format(self.station_id)
        # The new FT files of this station which are complete
        for entry in entries:
            if (entry.name in self.blocks) or (not entry.name.startswith(prefix)) \
                    or (not entry.name.endswith(".bin")):
                continue

            try:
                if now_ts - entry.stat().st_mtime < MIN_FILE_AGE:
                    continue

                with open(entry.path, "rb") as f:
                    _, times = readBuffer(f.read())

            except (IOError, OSError, ValueError, IndexError):
                continue

            if len(times) == 0:
                continue

            # The dropped frames inside the block
            self.blocks[entry.name] = (float(times[0]), float(times[-1]), self._dropped(times))


    def _dropped(self, times):
        """ The number of frames missing between consecutive frame times. """

        # A gap of n frame periods is n - 1 missing frames
        period = 1.0/self.fps
        gaps = np.diff(np.asarray(times, dtype=np.float64))
        gaps = gaps[gaps > DROPPED_FRAME_GAP*period]

        return int(np.sum(np.round(gaps/period) - 1))


    def summary(self, start_ts, now_ts):
        """ The dropped frames since the start and in the last minutes.

        Arguments:
            start_ts: [float] Start of the window (Unix time).
            now_ts: [float] Now (Unix time).

        Return:
            [dict] blocks: number of blocks read, dropped: frames dropped since the start, recent: frames dropped in
                the last RECENT_DROPS_WINDOW, last_block: Unix time of the last frame.
        """

        blocks = sorted(b for b in self.blocks.values() if b[1] >= start_ts)
        dropped, recent = 0, 0
        period = 1.0/self.fps

        # Count the dropped frames of each block
        for i, (first, last, inside) in enumerate(blocks):

            # The frames missing inside the block, and between the previous block and this one
            missing = inside
            if i > 0:
                gap = first - blocks[i - 1][1]
                if gap > DROPPED_FRAME_GAP*period:
                    missing += int(round(gap/period)) - 1

            dropped += missing
            if last >= now_ts - RECENT_DROPS_WINDOW:
                recent += missing

        return {'blocks': len(blocks), 'dropped': dropped, 'recent': recent,
                'last_block': blocks[-1][1] if blocks else None}



### Process, system and time sync probes ###

def isCaptureCommand(cmdline):
    """ Whether a command line (the raw /proc/<pid>/cmdline, arguments separated by zero bytes) starts the capture:
        StartCapture.py, python -m RMS.StartCapture, or the launcher, python -m RMS start.

    Arguments:
        cmdline: [bytes] The command line.

    Return:
        [bool] True if the process is a capture.
    """

    args = [arg for arg in cmdline.split(b"\0") if arg]

    for i, arg in enumerate(args):

        # The capture module run directly
        if (arg == b"RMS.StartCapture") or (os.path.basename(arg) == b"StartCapture.py"):
            return True

        # The launcher runs the capture in the same process
        if (arg == b"-m") and (args[i + 1:i + 3] == [b"RMS", b"start"]):
            return True

    return False


def _parentPid(proc_dir, pid):
    """ The parent PID of a process from /proc/<pid>/stat, None if it can't be read. """

    try:
        with open(os.path.join(proc_dir, str(pid), "stat"), "rb") as f:
            stat = f.read()
    except (IOError, OSError):
        return None

    # The name of the program is in parentheses and may contain spaces: the state and the parent PID follow it
    try:
        return int(stat.rsplit(b")", 1)[1].split()[1])
    except (IndexError, ValueError):
        return None


def findCapturePid(station_id, proc_dir="/proc", lock_dir=None, single_camera=True):
    """ The PID of the running capture of the station. The lock file of StartCapture holds the PID (it is only
        read here, never locked); if it can't be seen (e.g. a private /tmp of a service), the process list is
        searched.

    Arguments:
        station_id: [str] The station ID.

    Keyword arguments:
        proc_dir: [str] The /proc folder. /proc by default.
        lock_dir: [str] Folder of the lock file. The temporary folder by default.
        single_camera: [bool] The computer runs one camera. Only then a single capture in the process list which
            doesn't name the station counts as this station's; on a multi-camera station it may be another
            camera's. True by default.

    Return:
        (pid, source): [tuple] The PID (None if the capture doesn't run, or 0 if it can't be told on this system)
            and how it was found ('lock file' or 'process list').
    """

    if lock_dir is None:
        lock_dir = tempfile.gettempdir()

    def _cmdline(pid):
        """ The raw command line of a process, None if it doesn't exist. """

        # The process is gone if it has no command line
        try:
            with open(os.path.join(proc_dir, str(pid), "cmdline"), "rb") as f:
                return f.read()
        except (IOError, OSError):
            return None

    # Without /proc (not Linux) the state of the process can't be told
    if not os.path.isdir(proc_dir):
        return 0, "unknown"

    # The PID in the lock file, if that process is a capture
    lock_text = readTextFile(os.path.join(lock_dir, "rms_startcapture_{:s}.lock".format(station_id)))
    if lock_text and lock_text.strip().isdigit():
        cmdline = _cmdline(int(lock_text.strip()))
        if (cmdline is not None) and isCaptureCommand(cmdline):
            return int(lock_text.strip()), "lock file"

    # Search the process list. A capture which names this station in its command line (e.g. the path of its
    #   config) counts; one which doesn't only on a computer with a single camera
    found = []
    try:
        names = os.listdir(proc_dir)
    except OSError:
        names = []

    # The captures among the processes
    for name in names:
        if not name.isdigit():
            continue

        cmdline = _cmdline(name)
        if (cmdline is not None) and isCaptureCommand(cmdline):
            found.append((int(name), cmdline))

    # A capture forks its workers (logging, capture, detection), which have the same command line: only the top
    #   process of each capture counts
    found_pids = set(pid for pid, _ in found)
    found = [(pid, cmdline) for pid, cmdline in found if _parentPid(proc_dir, pid) not in found_pids]

    named = [pid for pid, cmdline in found if station_id.encode() in cmdline]
    if named:
        return min(named), "process list"

    # A lone capture is this station's only if the computer has no other camera
    if single_camera and (len(found) == 1):
        return found[0][0], "process list"

    return None, None


def systemLoad(proc_dir="/proc", thermal_path="/sys/class/thermal/thermal_zone0/temp"):
    """ The load average, the available memory and the CPU temperature, from /proc and /sys.

    Keyword arguments:
        proc_dir: [str] The /proc folder. /proc by default.
        thermal_path: [str] The CPU temperature file. The first thermal zone by default.

    Return:
        [dict] load (1 min), cores, mem_avail_mb, mem_total_mb, temp_c; None for what is unknown.
    """

    status = {'load': None, 'cores': os.cpu_count(), 'mem_avail_mb': None, 'mem_total_mb': None, 'temp_c': None}

    # Load average of the last minute
    text = readTextFile(os.path.join(proc_dir, "loadavg"))
    if text:
        try:
            status['load'] = float(text.split()[0])
        except (ValueError, IndexError):
            status['load'] = None

    # Available and total memory
    text = readTextFile(os.path.join(proc_dir, "meminfo"))
    if text:
        for line in text.splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0] == "MemAvailable:":
                status['mem_avail_mb'] = int(parts[1])/1024
            elif len(parts) >= 2 and parts[0] == "MemTotal:":
                status['mem_total_mb'] = int(parts[1])/1024

    # CPU temperature in millidegrees
    text = readTextFile(thermal_path)
    if text:
        try:
            status['temp_c'] = int(text.strip())/1000
        except ValueError:
            status['temp_c'] = None

    return status


def _runQuiet(cmd, timeout=3):
    """ Run a local command, its output as text, None if it fails or takes too long. """

    # A missing command, a failure or a timeout give no output
    try:
        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return None

    if result.returncode != 0:
        return None

    return result.stdout.decode("utf-8", "replace")


def readTimeSync(run=_runQuiet):
    """ Whether the clock is synchronized, from the local time service only (no time server is asked). Chrony is
        asked with -n, so it doesn't look up the names of its servers.

    Keyword arguments:
        run: [function] Runs a command and gives its output (for the tests). _runQuiet by default.

    Return:
        [dict] synced (True, False or None if unknown), source, offset_ms (None if unknown).
    """

    status = {'synced': None, 'source': None, 'offset_ms': None}

    # Chrony gives the offset of the clock
    text = run(["chronyc", "-n", "tracking"])
    if text:
        status['source'] = "chrony"
        for line in text.splitlines():
            if line.startswith("System time"):
                match = re.search(r"([0-9.]+) seconds (fast|slow)", line)
                if match:
                    offset = float(match.group(1))*1000
                    status['offset_ms'] = offset if match.group(2) == "fast" else -offset

            if line.startswith("Leap status"):
                status['synced'] = "Not synchronised" not in line

        return status

    # Otherwise systemd tells whether the clock is synchronized
    text = run(["timedatectl", "show", "-p", "NTPSynchronized", "--value"])
    if text:
        status['source'] = "systemd"
        status['synced'] = text.strip() == "yes"

    return status



def sunAltitude(config, when):
    """ The altitude of the Sun at the station.

    Arguments:
        config: [Config] The station configuration (its location).
        when: [datetime] The time (naive UTC).

    Return:
        [float] The altitude (deg), None if it can't be computed.
    """

    import ephem

    if when is None:
        return None

    # The Sun at the station at the time
    try:
        observer = ephem.Observer()
        observer.lat = str(config.latitude)
        observer.long = str(config.longitude)
        observer.elevation = config.elevation
        observer.date = when

        return math.degrees(ephem.Sun(observer).alt)

    except Exception:
        return None



### The station ###

class StationMonitor(object):
    def __init__(self, config, proc_dir="/proc", lock_dir=None, ping=pingOnce, run=_runQuiet,
                 thermal_path="/sys/class/thermal/thermal_zone0/temp", stations_dir=None):
        """ Gathers what the screen shows for one camera. Each refresh only reads what is new.

        Arguments:
            config: [Config] The station configuration.

        Keyword arguments:
            proc_dir: [str] The /proc folder. /proc by default.
            lock_dir: [str] Folder of the capture lock file. The temporary folder by default.
            ping: [function] Pings a host, gives True if it answers. ObservationSummary.pingOnce by default.
            run: [function] Runs a local command and gives its output. _runQuiet by default.
            thermal_path: [str] The CPU temperature file.
            stations_dir: [str] The folder of the cameras of a multi-camera station. STATIONS_DIR by default.
        """

        self.config = config
        self.proc_dir = proc_dir
        self.lock_dir = lock_dir
        self.ping = ping
        self.run = run
        self.thermal_path = thermal_path

        # A multi-camera station has more than one camera folder
        if stations_dir is None:
            stations_dir = STATIONS_DIR
        self.single_camera = len(stationConfigs(stations_dir)) <= 1

        self.data_dir = os.path.expanduser(config.data_dir)
        self.captured_dir = os.path.join(self.data_dir, config.captured_dir)

        self.log = LogTail(os.path.join(self.data_dir, config.log_dir), config.stationID)
        self.frame_times = FrameTimes(os.path.join(self.data_dir, config.times_dir), config.stationID, config.fps)

        # Number of detection backups read in one refresh (None for all of them)
        self.max_backups = MAX_BACKUPS_PER_REFRESH

        self.night = None
        self.night_json = {}
        self.mask = None
        self.slow = {}
        self.slow_time = None


    def _findNightDir(self):
        """ The night directory: the one the capture announced in the log, else the newest one by name. """

        # The night of the current run of the capture
        if self.log.data_dir_name:
            path = os.path.join(self.captured_dir, self.log.data_dir_name)
            if os.path.isdir(path):
                return path

        pattern = re.compile(NIGHT_DIR_PATTERN.format(re.escape(self.config.stationID)))
        # No CapturedFiles folder yet
        try:
            names = sorted(name for name in os.listdir(self.captured_dir) if pattern.match(name))
        except OSError:
            return None

        return os.path.join(self.captured_dir, names[-1]) if names else None


    def _readNightJson(self, night_dir, suffix):
        """ A JSON file of the night named <night name>_<suffix>, cached until it changes. """

        path = os.path.join(night_dir, "{:s}_{:s}".format(os.path.basename(night_dir), suffix))
        return self._cachedJson(path)


    def _cachedJson(self, path):
        """ A JSON file, read again only when its modification time or size change. """

        # A file which doesn't exist (any more) has no cached contents
        try:
            st = os.stat(path)
        except OSError:
            self.night_json.pop(path, None)
            return None

        key = (st.st_mtime, st.st_size)
        cached = self.night_json.get(path)
        if (cached is not None) and (cached[0] == key):
            return cached[1]

        data = readJsonFile(path)
        if data is not None:
            self.night_json[path] = (key, data)

        return data


    def _skyMask(self, night_dir):
        """ The mask of the camera (0 is masked), loaded once per night; None without one. """

        if (self.mask is not None) and (self.mask[0] == night_dir):
            return self.mask[1]

        from RMS.Routines.MaskImage import loadMask

        mask_img = None
        # The mask of the night, else the mask next to the config
        for folder in (night_dir, os.path.dirname(self.config.config_file_name)):
            try:
                mask = loadMask(os.path.join(folder, self.config.mask_file))
            except Exception:
                mask = None

            if mask is not None:
                mask_img = mask.img
                break

        self.mask = (night_dir, mask_img)

        return mask_img


    def slowProbes(self, now, force=False):
        """ The slow probes, run at most once every SLOW_PROBE_INTERVAL: camera ping, time sync, the last night of
            the observation database and the next capture time.

        Arguments:
            now: [datetime] Now (naive UTC).

        Keyword arguments:
            force: [bool] Run them even if they ran recently. False by default.
        """

        mono = time.monotonic()
        if (not force) and (self.slow_time is not None) and (mono - self.slow_time < SLOW_PROBE_INTERVAL):
            return

        self.slow_time = mono
        slow = {}

        # Camera reachability, only for an IP camera
        match = re.search(r"(?:\d{1,3}\.){3}\d{1,3}", str(self.config.deviceID))
        slow['camera_ip'] = match.group() if match else None
        slow['camera_ping'] = self.ping(slow['camera_ip']) if slow['camera_ip'] else None

        slow['time_sync'] = readTimeSync(run=self.run)

        # The last finalized night, read without locking the database
        try:
            slow['last_night'] = readObservationRecords(self.config, lock=False)[0]
        except Exception:
            slow['last_night'] = None

        # The next capture as StartCapture would schedule it
        try:
            start_time, duration = captureDuration(self.config.latitude, self.config.longitude,
                                                   self.config.elevation, current_time=now)
            slow['next_capture'] = (start_time, duration)
        except Exception:
            slow['next_capture'] = None

        self.slow = slow


    def refresh(self, now=None, now_ts=None, force_slow=False):
        """ Read what is new and gather the values of the screen.

        Keyword arguments:
            now: [datetime] Now (naive UTC). None for now.
            now_ts: [float] Now as Unix time. None for now.
            force_slow: [bool] Run the slow probes now. False by default.

        Return:
            [dict] The values of the screen (see renderDetail).
        """

        if now is None:
            now = RmsDateTime.utcnow()
        if now_ts is None:
            now_ts = (now - datetime.datetime(1970, 1, 1)).total_seconds()

        config = self.config
        snap = {'station_id': config.stationID, 'now': now, 'fps': config.fps}

        # The log first: it tells the phase and the night directory
        self.log.update()
        snap['log'] = self.log

        # The slow probes, once a minute
        self.slowProbes(now, force=force_slow)

        # Is the capture running
        snap['pid'], snap['pid_source'] = findCapturePid(config.stationID, proc_dir=self.proc_dir,
                                                         lock_dir=self.lock_dir,
                                                         single_camera=self.single_camera)

        ### The night ###

        night_dir = self._findNightDir()
        if (self.night is None) or (self.night.night_dir != night_dir):
            self.night = NightFiles(night_dir) if night_dir else None
            self.mask = None

        snap['night_dir'] = night_dir
        if self.night is not None:
            self.night.update(now_ts=now_ts, max_backups=self.max_backups)
        snap['night'] = self.night

        # The planned capture window from the observation summary written at the capture start, else the log
        working = self._readNightJson(night_dir, OBSERVATION_SUMMARY_WORKING_NAME_JSON) if night_dir else None
        final = self._readNightJson(night_dir, OBSERVATION_SUMMARY_NAME_JSON) if night_dir else None
        start, duration = None, None
        # The start time and duration written at the capture start
        if working:
            start = _parseIsoTime(working.get('start_time'))
            try:
                duration = float(working.get('duration_from_start_of_observation'))
            except (TypeError, ValueError):
                duration = None

        # Without the summary, the capture window of the log, if it is of this night
        if (start is None) and (self.log.capture_start is not None) and (night_dir is not None) \
                and (self.log.data_dir_name == os.path.basename(night_dir)):
            start = self.log.capture_start
            duration = self.log.capture_hours*3600 if self.log.capture_hours else None

        # Without either, the time in the name of the night directory
        if (start is None) and night_dir:
            try:
                start = datetime.datetime.strptime("_".join(os.path.basename(night_dir).split("_")[1:3]),
                                                   "%Y%m%d_%H%M%S")
            except ValueError:
                start = None

        snap['capture_start'] = start
        snap['capture_end'] = start + datetime.timedelta(seconds=duration) if (start and duration) else None
        snap['night_finalized'] = final is not None

        # How far the processing of the night got
        status = self._cachedJson(os.path.join(night_dir, config.processing_status_file)) if night_dir else None
        snap['processing'] = status or {}

        ### Capture ###

        # FF files expected from the start to now (or the end of the capture). The daytime capture of a
        #   continuous capture writes no FF files
        snap['ff_expected'] = None
        capturing = self.log.capture_active
        snap['daytime'] = capturing and (self.log.capture_phase == "capturing (day, no FF files)")
        # Expected only while capturing or for a capture with a known end
        if (start is not None) and (now > start) and (not snap['daytime']) \
                and (capturing or (snap['capture_end'] is not None)):
            end = min(now, snap['capture_end']) if snap['capture_end'] else now
            snap['ff_expected'] = int((end - start).total_seconds()*config.fps/256)

        # Dropped frames from the frame time files since the start of the night
        if start is not None:
            self.frame_times.update(start, now, now_ts=now_ts)
            start_ts = (start - datetime.datetime(1970, 1, 1)).total_seconds()
            snap['drops'] = self.frame_times.summary(start_ts, now_ts)
        else:
            snap['drops'] = None

        # The last saved raw frame, the sign of a live capture in the daytime
        snap['last_frame'] = self.lastRawFrame(now) if snap['daytime'] else None

        ### Sky ###

        snap['sky'] = self.skyConditions(now)
        snap['config_postprocess_at_end'] = bool(config.postprocess_at_end)
        snap['config_upload_enabled'] = bool(getattr(config, 'upload_enabled', True))
        snap['config_file'] = getattr(config, 'config_file_name', None)

        ### Upload ###

        snap['upload_queue'] = self.uploadQueue()

        ### System ###

        try:
            usage = shutil.disk_usage(self.data_dir)
            snap['disk_free_gb'] = usage.free/(1024**3)
            snap['disk_total_gb'] = usage.total/(1024**3)
        except OSError:
            snap['disk_free_gb'], snap['disk_total_gb'] = None, None

        snap['need_gb'] = self.spaceNeededGB(duration)
        snap['system'] = systemLoad(proc_dir=self.proc_dir, thermal_path=self.thermal_path)
        snap['slow'] = self.slow

        return snap


    def lastRawFrame(self, now):
        """ The time of the newest raw frame saved by the capture (FramesFiles, one folder per hour, the time in
            the names), from the folders of this hour and the previous one.

        Arguments:
            now: [datetime] Now (naive UTC).

        Return:
            [datetime] Modification time of the newest frame (naive UTC), None if there is none.
        """

        frames_dir = os.path.join(self.data_dir, self.config.frame_dir)

        # The current hour first, then the previous one (just after the full hour)
        for hour in (now, now - datetime.timedelta(hours=1)):
            subdir = os.path.join(frames_dir, hour.strftime("%Y/%Y%m%d-%j/%Y%m%d-%j_%H"))
            try:
                names = os.listdir(subdir)
            except OSError:
                names = []

            # The newest by name, then its modification time
            if names:
                try:
                    newest = os.path.getmtime(os.path.join(subdir, max(names)))
                except OSError:
                    continue

                return datetime.datetime(1970, 1, 1) + datetime.timedelta(seconds=newest)

        return None


    def uploadQueue(self):
        """ The number of files waiting for upload, None if the queue file is missing. """

        path = os.path.join(self.data_dir, self.config.upload_queue_file)

        # The upload rewrites the queue in place after each upload, so an empty read is read again once
        for _ in range(2):
            text = readTextFile(path)
            if text is None:
                return None

            count = len([line for line in text.splitlines() if line.strip()])
            if count:
                return count

            time.sleep(0.05)

        return 0


    def spaceNeededGB(self, duration):
        """ The disk space needed for a night (GB), as the capture estimates it before it starts. """

        from RMS.DeleteOldObservations import nextNightSpaceNeeded

        # The duration of the current night, else of the next one
        if not duration:
            next_capture = self.slow.get('next_capture')
            duration = next_capture[1] if next_capture else None

        if not duration:
            return None

        # A config without the values of the estimate gives no need
        try:
            return nextNightSpaceNeeded(self.config, duration)/(1024**3)
        except Exception:
            return None


    def skyConditions(self, now):
        """ The sky conditions from the stars of the most recent FF files.

        The thresholds are the ones of the detection and of the automatic calibration:
            - clear: the stars of most recent FF files are at least MIN_CLEAR_STARS and CLEAR_STARS_SHARE of the
                night's best (the CLEAR_REFERENCE_PERCENTILE of the star counts of the night), and they cover
                CLEAR_COVERAGE of the image (AutoCalibration.clearChunks);
            - cloudy: fewer stars than ff_min_stars, the detection skips the meteor search on such images;
            - hazy or partly cloudy: in between.

        Arguments:
            now: [datetime] Now (naive UTC).

        Return:
            [dict] verdict, reason (why there is no verdict), cause (why it is not clear), the recent star counts,
                their median FWHM, background and image coverage, the night's best, the thresholds and the star counts
                of the night for the sparkline.
        """

        from RMS.Astrometry import AutoCalibration

        config = self.config
        sky = {'verdict': "no data", 'reason': None, 'recent': [], 'fwhm': None, 'background': None,
               'best': None, 'clear_min': None, 'cloudy_below': config.ff_min_stars, 'history': [],
               'source': None, 'first_time': None, 'last_time': None, 'coverage': None, 'cause': None,
               'sun_alt': None}

        # The results of the detection, in time
        results = []
        if self.night is not None:
            results = [(self.night.results[name]['time'], self.night.results[name])
                       for name in sorted(self.night.results) if self.night.results[name]['time'] is not None]

        # Without backups, the star counts in the log (no FWHM or background there)
        if results:
            sky['source'] = "detection"
            counts = [res['stars'] for _, res in results]
            last_time = results[-1][0]
        elif self.log.star_counts:
            sky['source'] = "log"
            counts = [n for _, n in self.log.star_counts]
            last_time = self.log.star_counts[-1][0]
        else:
            counts, last_time = [], None

        sky['history'] = counts
        sky['last_time'] = last_time
        sky['first_time'] = results[0][0] if results else (self.log.star_counts[0][0] if counts else None)

        # No star counts: no verdict, with the reason
        if not counts:
            sky['reason'] = "no FF file has been through the star detection yet"
            if config.postprocess_at_end:
                sky['reason'] = "the detection runs at the end of the night (postprocess_at_end)"
            return sky

        # The night's best and the clear threshold
        best = _percentile(counts, AutoCalibration.CLEAR_REFERENCE_PERCENTILE)
        sky['best'] = best
        sky['clear_min'] = max(AutoCalibration.MIN_CLEAR_STARS, AutoCalibration.CLEAR_STARS_SHARE*best)

        recent_counts = counts[-RECENT_FF_COUNT:]
        sky['recent'] = recent_counts

        # The median FWHM and background of the stars of the recent FF files
        if results:
            recent = [res for _, res in results[-RECENT_FF_COUNT:]]
            fwhm = [res['fwhm'] for res in recent if res['fwhm'] is not None]
            background = [res['background'] for res in recent if res['background'] is not None]
            sky['fwhm'] = _median(fwhm)
            sky['background'] = _median(background)

        # Old results tell nothing about the sky now
        if (last_time is None) or ((now - last_time).total_seconds() > SKY_STALE_AGE):
            sky['reason'] = "no FF file detected in the last {:d} min".format(SKY_STALE_AGE//60)
            return sky

        median_stars = _median(recent_counts)

        # Few stars: cloudy, the detection skips these images
        if median_stars < config.ff_min_stars:
            sky['verdict'] = "cloudy"
            sky['cause'] = "the meteor search is skipped on these FF files"

        else:
            self._clearOrHazy(sky, results, recent_counts, median_stars, best)

        # In twilight the bright sky hides the stars, so few stars tell nothing about clouds
        sky['sun_alt'] = sunAltitude(config, last_time)
        if (sky['verdict'] != "clear") and (sky['sun_alt'] is not None) and (sky['sun_alt'] > TWILIGHT_SUN_ALT):
            sky['verdict'] = "no data"
            sky['cause'] = None
            sky['reason'] = "twilight (Sun at {:.0f} deg), the sky is too bright to judge".format(sky['sun_alt'])

        return sky


    def _clearOrHazy(self, sky, results, recent_counts, median_stars, best):
        """ Tell a clear sky from a hazy or partly cloudy one, for FF files with more stars than ff_min_stars.

        Arguments:
            sky: [dict] The sky conditions (see skyConditions), updated in place.
            results: [list] The detection results of the night as (FF time, result), in time.
            recent_counts: [list] The star counts of the recent FF files.
            median_stars: [float] Their median.
            best: [float] The star count of the night's best FF files.
        """

        from RMS.Astrometry import AutoCalibration

        config = self.config

        # Enough stars which cover the image: clear (as the automatic calibration picks clear images). Without the
        #   star positions (counts from the log) only the number of stars is judged
        chunks = [(res['ff_name'], 0, res['rows']) for _, res in results[-RECENT_FF_COUNT:]
                  if res['rows'] is not None]
        if chunks:
            mask = self._skyMask(self.night.night_dir)
            clear = AutoCalibration.clearChunks(chunks, config.width, config.height, mask=mask,
                                                reference_stars=best)
            clear_count, n_chunks = len(clear), len(chunks)

            # The share of the image covered by the stars
            sky['coverage'] = _median([AutoCalibration.chunkCoverage(stars, config.width, config.height, mask=mask)
                                       for _, _, stars in chunks])
        else:
            clear_count = len([n for n in recent_counts if n >= sky['clear_min']])
            n_chunks = len(recent_counts)

        # Clear if most of the recent FF files are clear
        if clear_count and (clear_count >= n_chunks/2.0):
            sky['verdict'] = "clear"

        # Why it is not clear: fewer stars than the threshold, or stars only in a part of the image
        else:
            sky['verdict'] = "hazy or partly cloudy"
            if median_stars < sky['clear_min']:
                sky['cause'] = "fewer stars than the clear threshold"
            elif (sky['coverage'] is not None) and (sky['coverage'] < AutoCalibration.CLEAR_COVERAGE):
                sky['cause'] = "stars only in a part of the image"



def detectionCounts(night, log):
    """ The FF files done by the detection and the meteors found in them. Every FF file done has a backup; the
        meteors are counted in the backups read so far. The capture removes the backups once the night is
        processed: if they are gone (all of them, or more than the screen still has read), the counts of the log
        are used, which cover the whole night even when the screen read only a part of the backups before.

    Arguments:
        night: [NightFiles] The files of the night.
        log: [LogTail] The station log.

    Return:
        (done, meteors, from_log, reading): [tuple] FF files done, meteors before the ML filter, True if the counts
            come from the log, True while backups are still being read (the meteors are then a lower limit).
    """

    n_done = max(len(night.results), night.backups_present)
    meteors = sum(res['meteors'] for res in night.results.values())
    reading = len(night.results) < night.backups_present

    # The backups were removed and the log saw more FF files done than the backups read. The log's counts are
    #   used only if they are of this night (a continuous capture logs several nights without a restart)
    log_night = (log.data_dir_name is not None) \
        and (log.data_dir_name == os.path.basename(os.path.normpath(night.night_dir)))
    if log_night and (night.backups_present < len(night.results) or night.backups_present == 0) \
            and (log.ff_detected > len(night.results)):
        return log.ff_detected, log.meteors, True, False

    return n_done, meteors, False, reading



### Rendering ###

# The marks at the start of a line, from the best to the worst: fine, for information, have a look, needs
#   attention
MARK_OK = "ok"
MARK_INFO = "info"
MARK_CHECK = "check"
MARK_PROBLEM = "problem"
MARK_ORDER = (MARK_OK, MARK_INFO, MARK_CHECK, MARK_PROBLEM)

# The colour of each mark
MARK_STYLES = {MARK_OK: 'green', MARK_INFO: 'dim', MARK_CHECK: 'yellow', MARK_PROBLEM: 'red'}

# The symbols of the screen with Unicode, and in plain ASCII for a terminal which can't show Unicode
SYMBOLS_UNICODE = {MARK_OK: u"●", MARK_INFO: u"·", MARK_CHECK: u"▲", MARK_PROBLEM: u"✖", 'sep': u" · ",
                   'arrow': u"→", 'ge': u"≥", 'deg': u"°", 'degc': u" °C", 'minus': u"−", 'rule': u"─",
                   'ellipsis': u"…", 'dash': u"–", 'times': u"×"}
SYMBOLS_ASCII = {MARK_OK: "*", MARK_INFO: "-", MARK_CHECK: "!", MARK_PROBLEM: "x", 'sep': " | ", 'arrow': "->",
                 'ge': ">=", 'deg': " deg", 'degc': " C", 'minus': "-", 'rule': "-", 'ellipsis': "...", 'dash': "-",
                 'times': "x"}

# Width of the label column of a line (after the mark)
LABEL_WIDTH = 11

# The night capture has stopped if no new image came for this long (s); at least 3 images at a low frame rate
NEWEST_IMAGE_LATE = 3*60

# A capture with fewer images than this share of the expected ones has lost images (judged from this many
#   expected images on, so the first minutes of a capture don't count)
CAPTURE_SHARE_LOW = 0.9
CAPTURE_SHARE_MIN_EXPECTED = 10

# A capture buffer filled this much (%) in the last minutes (s) doesn't keep up
BUFFER_FILL_HIGH = 50
BUFFER_FILL_RECENT = 5*60

# Camera errors in this window (s) are recent
CAMERA_ERROR_RECENT = 10*60

# More images than this time of capture waiting for the detection during the capture: the detection doesn't keep
#   up (s; a Raspberry Pi 4 usually has about 5 minutes of images waiting)
DETECTION_BACKLOG_TIME = 10*60

# More files than this in the upload queue: the upload doesn't keep up
UPLOAD_QUEUE_LONG = 10

# Less free memory than this share of the total
MEMORY_LOW_SHARE = 0.1

# CPU temperature from which the computer may slow down (deg C)
CPU_TEMP_HIGH = 75

# The phases of the log in plain words: the word of the top line, what it does, and the phase as a phrase
PHASE_WORDS = {
    None: ("RUNNING", "nothing in the log yet", "nothing in the log yet"),
    "starting": ("STARTING", "", "starting"),
    "waiting for the capture": ("WAITING", "for the capture", "waiting for the capture"),
    "freeing disk space": ("STARTING", "freeing disk space", "freeing disk space"),
    "capturing": ("CAPTURING", "", "capturing"),
    "capturing (night)": ("CAPTURING", "night", "capturing at night"),
    "capturing (day, no FF files)": ("CAPTURING", "daytime, no images saved", "capturing in the daytime"),
    "ending the capture": ("FINISHING", "ending the capture", "ending the capture"),
    "finishing the detection": ("FINISHING", "detection of the last images", "finishing the detection"),
    "collecting the results": ("PROCESSING", "collecting the results", "collecting the results"),
    "processing: machine learning filter": ("PROCESSING", "machine-learning filter",
                                            "processing: machine-learning filter"),
    "processing: calibration": ("PROCESSING", "astrometric calibration", "processing: calibration"),
    "processing: recalibration": ("PROCESSING", "recalibration", "processing: recalibration"),
    "processing: flat": ("PROCESSING", "making a flat", "processing: flat"),
    "processing: timelapse": ("PROCESSING", "timelapse", "processing: timelapse"),
    "processing: observation summary": ("PROCESSING", "night summary", "processing: night summary"),
    "processing: archiving": ("PROCESSING", "archiving", "processing: archiving"),
    "queueing the upload": ("PROCESSING", "queueing the upload", "queueing the upload"),
    "processing the saved frames": ("PROCESSING", "saved frames", "processing the saved frames"),
    "running the external script": ("PROCESSING", "external script", "running the external script"),
    "reboot pending": ("REBOOT PENDING", "", "reboot pending"),
    "rebooting": ("REBOOTING", "", "rebooting"),
    "reprocessing an earlier night": ("PROCESSING", "an earlier night", "reprocessing an earlier night"),
    "STOPPED: disk full": ("STOPPED", "the disk is full", "stopped, the disk is full"),
}

# Why the sky is not clear, in the words of the screen
SKY_CAUSE_WORDS = {"the meteor search is skipped on these FF files": "too few stars: no meteor search on these images",
                   "fewer stars than the clear threshold": "fewer stars than usual tonight (haze or thin cloud)",
                   "stars only in a part of the image": "stars only in part of the image"}

# The short name of a sky verdict on the overview
SKY_SHORT = {"clear": "clear", "hazy or partly cloudy": "hazy", "cloudy": "cloudy", "no data": "no data"}


def _ruleLate(v):
    """ No new image for too long while capturing at night. """

    return v['night_capture'] and (v['quiet_for'] is not None) and (v['quiet_for'] > v['late_limit'])


# The rules of the marks: (line, mark, the rule in words, the test on the screen values). A line gets the worst
#   mark of its rules which hold, or MARK_OK when none does. The help screen lists these texts
MARK_RULES = [

    # What RMS does
    ("state", MARK_PROBLEM, "RMS is not running",
     lambda v: v['running'] is False),
    ("state", MARK_PROBLEM, "stopped because the disk is full",
     lambda v: v['phase'] == "STOPPED: disk full"),
    ("state", MARK_INFO, "running, not capturing now (waiting, processing), or its state can't be told",
     lambda v: (v['running'] is not False) and (not v['capturing'])),

    # The sky verdict
    ("sky", MARK_CHECK, "hazy or partly cloudy",
     lambda v: v['sky'] == "hazy or partly cloudy"),
    ("sky", MARK_PROBLEM, "cloudy",
     lambda v: v['sky'] == "cloudy"),
    ("sky", MARK_INFO, "no data",
     lambda v: v['sky'] == "no data"),

    # The capture: images, dropped frames, a capture which doesn't keep up
    ("capture", MARK_PROBLEM, "no new image for {:d} min while capturing at night".format(NEWEST_IMAGE_LATE//60),
     _ruleLate),
    ("capture", MARK_CHECK, "fewer than {:.0f} % of the expected images".format(100*CAPTURE_SHARE_LOW),
     lambda v: (v['expected'] is not None) and (v['expected'] >= CAPTURE_SHARE_MIN_EXPECTED)
     and (v['images'] < CAPTURE_SHARE_LOW*v['expected'])),
    ("capture", MARK_CHECK, "frames dropped in the last {:d} min".format(RECENT_DROPS_WINDOW//60),
     lambda v: bool(v['drops_recent'])),
    ("capture", MARK_CHECK, "the capture buffer is {:d} % full or more".format(BUFFER_FILL_HIGH),
     lambda v: v['buffer_fill'] is not None),
    ("capture", MARK_CHECK, "saving an image takes longer than capturing it",
     lambda v: (v['save_time'] is not None) and (v['save_time'] > v['block_time'])),
    ("capture", MARK_INFO, "not capturing now (the numbers are of the last capture)",
     lambda v: not v['capturing']),

    # The camera
    ("camera", MARK_PROBLEM, "the IP camera doesn't answer a ping",
     lambda v: v['camera_ping'] is False),
    ("camera", MARK_PROBLEM, "waiting for the camera to reconnect",
     lambda v: v['camera_waiting']),
    ("camera", MARK_CHECK, "camera errors in the last {:d} min".format(CAMERA_ERROR_RECENT//60),
     lambda v: (v['camera_error_age'] is not None) and (v['camera_error_age'] < CAMERA_ERROR_RECENT)),

    # The detection and the upload
    ("detection", MARK_CHECK, "more than {:d} min of images waiting while capturing".format(
        DETECTION_BACKLOG_TIME//60),
     lambda v: v['capturing'] and (not v['postprocess_at_end']) and (v['detect_waiting'] is not None)
     and (v['detect_waiting'] > v['backlog_limit'])),
    ("detection", MARK_INFO, "the detection runs at the end of the night",
     lambda v: v['postprocess_at_end']),

    ("upload", MARK_CHECK, "the last upload failed (no success after it)",
     lambda v: v['upload_failed']),
    ("upload", MARK_CHECK, "more than {:d} files waiting for upload".format(UPLOAD_QUEUE_LONG),
     lambda v: (v['upload_queue'] is not None) and (v['upload_queue'] > UPLOAD_QUEUE_LONG)),
    ("upload", MARK_INFO, "the upload is turned off",
     lambda v: not v['upload_enabled']),

    # The system
    ("disk", MARK_PROBLEM, "less free space than a night needs, or no data folder",
     lambda v: (v['disk_free'] is None)
     or ((v['need'] is not None) and (v['disk_free'] < v['need']))),
    ("disk", MARK_CHECK, "less free space than two nights need",
     lambda v: (v['disk_free'] is not None) and (v['need'] is not None) and (v['disk_free'] < 2*v['need'])),

    ("computer", MARK_CHECK, "load above the number of CPU cores",
     lambda v: (v['load'] is not None) and bool(v['cores']) and (v['load'] > v['cores'])),
    ("computer", MARK_CHECK, "less than {:.0f} % of the memory free".format(100*MEMORY_LOW_SHARE),
     lambda v: (v['mem_avail'] is not None) and bool(v['mem_total'])
     and (v['mem_avail'] < MEMORY_LOW_SHARE*v['mem_total'])),
    ("computer", MARK_CHECK, "CPU at {:d} degrees C or more".format(CPU_TEMP_HIGH),
     lambda v: (v['temp'] is not None) and (v['temp'] >= CPU_TEMP_HIGH)),

    ("clock", MARK_CHECK, "the clock is not synchronised",
     lambda v: v['clock_synced'] is False),

    # The last finished night
    ("last_night", MARK_CHECK, "crashes in the last night",
     lambda v: bool(v['last_crashes'])),
    ("last_night", MARK_CHECK, "fewer than {:.0f} % of the expected images in the last night".format(
        100*CAPTURE_SHARE_LOW),
     lambda v: (v['last_share'] is not None) and (v['last_share'] < CAPTURE_SHARE_LOW)),

    # The log since RMS started
    ("log", MARK_PROBLEM, "a crash (Python traceback) since RMS started",
     lambda v: v['tracebacks'] > 0),
    ("log", MARK_CHECK, "errors since RMS started",
     lambda v: v['errors'] > 0),
    ("log", MARK_CHECK, "log records lost",
     lambda v: v['logger_problems'] > 0),
]


def _toInt(value):
    """ A number of the observation database (stored as text) as an int, None if it isn't one. """

    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def screenValues(snap):
    """ The values the marks are decided from (see MARK_RULES), from the values of the screen.

    Arguments:
        snap: [dict] The values of the screen (StationMonitor.refresh).

    Return:
        [dict] The values of the rules.
    """

    log = snap['log']
    now = snap['now']
    night = snap['night']
    pid = snap['pid']
    v = {}

    # Running (True), not running (False) or unknown on this system (None), and what it does
    v['running'] = True if pid else (None if pid == 0 else False)
    v['phase'] = log.phase
    # A capture may record while the previous night is processed (a continuous capture without reboots), so the
    #   recording is tracked apart from the phase
    v['capturing'] = bool(pid) and log.capture_active
    v['night_capture'] = v['capturing'] and (log.capture_phase == "capturing (night)")
    v['sky'] = snap['sky']['verdict']

    # The images and the time without a new one while capturing at night (from the start of the night capture
    #   when it has no image yet)
    v['images'] = len(night.ff_times) if night is not None else 0
    v['expected'] = snap['ff_expected']
    newest = night.lastFFTime() if night is not None else None
    v['newest_age'] = (now - newest).total_seconds() if newest is not None else None
    reference = newest
    if v['night_capture'] and (log.phase_time is not None) and ((reference is None) or (reference < log.phase_time)):
        reference = log.phase_time
    v['quiet_for'] = (now - reference).total_seconds() if (v['night_capture'] and reference) else None
    v['late_limit'] = max(NEWEST_IMAGE_LATE, 3*256/snap['fps'])

    # Dropped frames, a filling capture buffer, the time to save an image against the time to capture it
    drops = snap['drops']
    v['drops'] = drops['dropped'] if (drops and drops['blocks']) else None
    v['drops_recent'] = drops['recent'] if (drops and drops['blocks']) else None
    v['buffer_fill'] = None
    if (log.buffer_fill is not None) and (log.buffer_fill[0] is not None) \
            and ((now - log.buffer_fill[0]).total_seconds() < BUFFER_FILL_RECENT) \
            and (log.buffer_fill[1] >= BUFFER_FILL_HIGH):
        v['buffer_fill'] = log.buffer_fill[1]
    v['save_time'] = (log.compression + log.saving) if ((log.compression is not None)
                                                        and (log.saving is not None)) else None
    v['block_time'] = 256/snap['fps']

    # The camera
    slow = snap['slow']
    v['camera_ip'] = slow.get('camera_ip')
    v['camera_ping'] = slow.get('camera_ping') if v['camera_ip'] else None
    v['camera_waiting'] = log.camera_waiting
    problem_time = log.last_camera_problem[0] if log.last_camera_problem else None
    v['camera_error_age'] = (now - problem_time).total_seconds() if problem_time is not None else None

    # The detection
    v['postprocess_at_end'] = snap['config_postprocess_at_end']
    v['backlog_limit'] = DETECTION_BACKLOG_TIME*snap['fps']/256
    v['detect_waiting'] = None
    if night is not None:
        v['detect_waiting'] = max(0, v['images'] - detectionCounts(night, log)[0])

    # The upload
    v['upload_enabled'] = snap.get('config_upload_enabled', True)
    v['upload_queue'] = snap['upload_queue']
    v['upload_failed'] = (log.upload_fail is not None) and ((log.upload_ok is None)
                                                            or (log.upload_fail[0] > log.upload_ok))

    # The system
    system = snap['system']
    v['disk_free'] = snap['disk_free_gb']
    v['need'] = snap['need_gb']
    v['load'] = system['load']
    v['cores'] = system['cores']
    v['mem_avail'] = system['mem_avail_mb']
    v['mem_total'] = system['mem_total_mb']
    v['temp'] = system['temp_c']
    v['clock_synced'] = (slow.get('time_sync') or {}).get('synced')

    # The last finished night
    record = slow.get('last_night') or {}
    v['last_crashes'] = _toInt(record.get('traceback_count'))
    total, expected = _toInt(record.get('total_fits')), _toInt(record.get('total_expected_fits'))
    v['last_share'] = total/expected if (total is not None) and expected else None

    # The log
    v['tracebacks'] = log.tracebacks
    v['errors'] = log.errors
    v['warnings'] = log.warnings
    v['logger_problems'] = log.logger_problems

    return v


def lineMark(line, values):
    """ The mark of a line: the worst mark of its rules which hold (MARK_RULES), MARK_OK if none does.

    Arguments:
        line: [str] The line (the first item of the rules).
        values: [dict] The screen values (screenValues).

    Return:
        [str] The mark (one of MARK_ORDER).
    """

    mark = MARK_OK
    for rule_line, rule_mark, _, test in MARK_RULES:
        if (rule_line == line) and test(values) and (MARK_ORDER.index(rule_mark) > MARK_ORDER.index(mark)):
            mark = rule_mark

    return mark


class Painter(object):
    def __init__(self, colour=True, unicode_ok=True):
        """ Colours text for the terminal, or leaves it plain, and gives the symbols of the screen in Unicode or
            in plain ASCII.

        Keyword arguments:
            colour: [bool] Use ANSI colours. True by default.
            unicode_ok: [bool] The terminal can show Unicode (marks, rules, sparkline). True by default.
        """

        self.colour = colour
        self.unicode_ok = unicode_ok
        self.symbols = SYMBOLS_UNICODE if unicode_ok else SYMBOLS_ASCII


    def __call__(self, text, style):
        """ The text in the given style (a key of ANSI_COLOURS), or plain without colours. """

        if (not self.colour) or (not style):
            return text

        return ANSI_COLOURS[style] + text + ANSI_RESET


    def sym(self, name):
        """ A symbol of the screen (a key of SYMBOLS_UNICODE). """

        return self.symbols[name]


    def mark(self, mark):
        """ A mark in its colour, a space for None. """

        if mark is None:
            return " "

        return self(self.symbols[mark], MARK_STYLES[mark])


def visibleLength(text):
    """ The length of the text on the screen, without the ANSI codes. """

    return len(ANSI_ESCAPE_RE.sub("", text))


def fitLine(text, width, ellipsis=""):
    """ Cut a line to the width of the screen, keeping the ANSI codes and closing an open colour.

    Arguments:
        text: [str] The line.
        width: [int] Width of the screen.

    Keyword arguments:
        ellipsis: [str] Put at the end of a cut line. None by default.

    Return:
        [str] The line, at most width characters on the screen.
    """

    if visibleLength(text) <= width:
        return text

    # Room for the ellipsis
    keep = width - len(ellipsis)
    if keep < 1:
        keep, ellipsis = width, ""

    out = []
    shown = 0
    pos = 0
    # Copy the characters up to the width, and every colour code on the way
    while (pos < len(text)) and (shown < keep):
        match = ANSI_ESCAPE_RE.match(text, pos)
        if match:
            out.append(match.group())
            pos = match.end()
            continue

        out.append(text[pos])
        shown += 1
        pos += 1

    return "".join(out) + ellipsis + (ANSI_RESET if "\033[" in text else "")


def _hhmm(dt, now=None):
    """ A time as HH:MM (UTC), with the date if it is more than 20 hours before now; '?' if unknown.

    Arguments:
        dt: [datetime] The time (naive UTC).

    Keyword arguments:
        now: [datetime] Now (naive UTC). None to never show the date.

    Return:
        [str] The time as text.
    """

    if dt is None:
        return "?"

    if (now is not None) and ((now - dt).total_seconds() > 20*3600):
        return dt.strftime("%m-%d %H:%M")

    return dt.strftime("%H:%M")


def _gb(value):
    """ A size in GB as short text: no decimals from 100 GB up. """

    return "{:.0f}".format(value) if value >= 100 else "{:.1f}".format(value)


def _plural(count, word, plural=None):
    """ A count with its word, e.g. '1 error', '2 errors'. """

    return "{:d} {:s}".format(count, word if count == 1 else (plural or word + "s"))


# Priorities of the parts of a line: a detail, a usual value, the reason of a mark
PART_DETAIL = 0
PART_VALUE = 1
PART_REASON = 2


def _joinFit(parts, room, sep):
    """ Join the parts of a line with the separator. Parts which don't fit are left out, the lowest priority and
        the last one first; the first part is always kept (it is cut with the line if it is too long).

    Arguments:
        parts: [list] The parts: a text (priority PART_VALUE), or (text, priority), or (text, priority, glue) to
            join it with the glue instead of the separator (e.g. a space before a value in parentheses). The texts
            may have colours.
        room: [int] Characters available.
        sep: [str] The separator.

    Return:
        [str] The joined parts.
    """

    # Every part as [text, priority, glue]
    items = []
    for part in parts:
        if isinstance(part, tuple):
            items.append([part[0], part[1], part[2] if len(part) > 2 else sep])
        else:
            items.append([part, PART_VALUE, sep])

    def _join(items):
        """ The parts joined. """

        return "".join((item[2] if i else "") + item[0] for i, item in enumerate(items))

    # Leave out parts until the line fits
    text = _join(items)
    while (len(items) > 1) and (visibleLength(text) > room):
        drop = min(range(1, len(items)), key=lambda i: (items[i][1], -i))
        del items[drop]
        text = _join(items)

    return text


def _row(paint, mark, label, text):
    """ A line of a section: the mark, the label padded to LABEL_WIDTH, the text.

    Arguments:
        paint: [Painter] Colours the text.
        mark: [str] The mark, None for none.
        label: [str] The label (may be empty).
        text: [str] The text.

    Return:
        [str] The line.
    """

    label = label + " "*max(1, LABEL_WIDTH - len(label)) if label else " "*LABEL_WIDTH

    return " " + paint.mark(mark) + " " + label + text


def _sectionRule(paint, title, width, info=""):
    """ The title line of a section: ── TITLE ── info ─────

    Arguments:
        paint: [Painter] Colours the text.
        title: [str] The title.
        width: [int] Width of the screen.

    Keyword arguments:
        info: [str] Text after the title (may have colours). Empty by default.

    Return:
        [str] The line.
    """

    rule = paint.sym('rule')
    text = paint(rule*2, 'dim') + " " + paint(title, 'bold') + " " + paint(rule*2, 'dim')
    if info:
        text += " " + info + " "

    # Fill the rest of the line
    fill = width - visibleLength(text)
    if fill > 0:
        text += paint(rule*fill, 'dim')

    return text


def _titleBar(paint, left, right_options, width):
    """ The title bar at the top of the screen: the left text and the richest of the right texts which fits, in
        reverse video.

    Arguments:
        paint: [Painter] Colours the text.
        left: [str] The text on the left.
        right_options: [list] Texts for the right, the richest first.
        width: [int] Width of the screen.

    Return:
        [str] The line.
    """

    left = " " + left
    right = ""
    # The richest right text which fits next to the left one
    for option in right_options:
        if len(left) + 2 + len(option) + 1 <= width:
            right = option + " "
            break

    text = left + " "*max(1, width - len(left) - len(right)) + right

    return paint(text, 'title')


def stateLine(snap, values, paint, width):
    """ The line under the title: what RMS does, for how long, and the capture window or the next capture.

    Arguments:
        snap: [dict] The values of the screen (StationMonitor.refresh).
        values: [dict] The values of the marks (screenValues).
        paint: [Painter] Colours the text.
        width: [int] Width of the screen.

    Return:
        [str] The line.
    """

    log = snap['log']
    now = snap['now']
    sep = paint.sym('sep')
    word, detail, phrase = PHASE_WORDS.get(log.phase, (log.phase.upper() if log.phase else "RUNNING", "",
                                                       log.phase or ""))
    parts = []

    # Not running: the last phase of the log
    if values['running'] is False:
        word = "NOT RUNNING"
        if log.phase:
            parts.append("last in the log at {:s}: {:s}".format(_hhmm(log.phase_time, now), phrase))
        else:
            parts.append("nothing in the station log yet")

    # Running, or unknown on a system without a process list
    else:
        if values['running'] is None:
            word = "UNKNOWN"
            parts.append("can't tell if RMS runs here; last in the log: {:s}".format(phrase or "nothing"))
        elif detail:
            parts.append(detail)

        # The time in the phase
        if log.phase_time is not None:
            age = formatAge((now - log.phase_time).total_seconds())
            parts.append(("{:s} so far" if values['capturing'] else "for {:s}").format(age))

        # The capture window while capturing, else the next capture
        if values['capturing'] and log.continuous:
            parts.append("continuous capture")
        elif values['capturing'] and snap['capture_end']:
            parts.append("{:s} left ({:s} {:s} {:s} UTC)".format(
                formatAge((snap['capture_end'] - now).total_seconds()), _hhmm(snap['capture_start']),
                paint.sym('arrow'), _hhmm(snap['capture_end'])))
        elif not values['capturing']:
            if snap['processing'].get('archiving') == "completed":
                parts.append("night processed")

            next_start = log.next_start
            next_capture = snap['slow'].get('next_capture')
            if (next_start is None) and next_capture and hasattr(next_capture[0], 'strftime'):
                next_start = next_capture[0]
            if (next_start is not None) and (next_start > now):
                parts.append("next capture {:s} UTC (in {:s})".format(next_start.strftime("%H:%M"),
                                                                      formatAge((next_start - now).total_seconds())))

        # The PID last, if there is room
        if snap['pid']:
            parts.append(("PID {:d}".format(snap['pid']), PART_DETAIL))

    # The mark and the word in bold, then the parts which fit
    head = " " + paint.mark(lineMark("state", values)) + " " + paint(word, 'bold') + "  "

    return head + _joinFit(parts, width - visibleLength(head), sep)


def _skyReason(snap, paint):
    """ Why the sky has no verdict, in plain words. """

    sky = snap['sky']

    # Nothing detected yet, or only at the end of the night
    if not sky['history']:
        if snap['config_postprocess_at_end']:
            return "the detection runs at the end of the night"
        return "no image has been through the star detection yet"

    # Twilight (the Sun is only computed for current results)
    if (sky['sun_alt'] is not None) and (sky['sun_alt'] > TWILIGHT_SUN_ALT):
        sun = "{:.0f}".format(sky['sun_alt']).replace("-", paint.sym('minus'))
        return "twilight, Sun at {:s}{:s}: too bright to judge the clouds".format(sun, paint.sym('deg'))

    return "no image detected in the last {:d} min".format(SKY_STALE_AGE//60)


def skyLines(snap, values, paint, width):
    """ The sky: the verdict and the numbers of the last images, why it is not clear, the stars of the night, the
        thresholds.

    Arguments:
        snap: [dict] The values of the screen.
        values: [dict] The values of the marks.
        paint: [Painter] Colours the text.
        width: [int] Width of the screen.

    Return:
        [list] (priority, line) of each line.
    """

    sky = snap['sky']
    verdict = sky['verdict']
    sep = paint.sym('sep')
    room = width - 3 - LABEL_WIDTH
    lines = []

    word = paint(verdict.upper(), 'bold') + " "*max(2, LABEL_WIDTH - len(verdict))
    head = " " + paint.mark(lineMark("sky", values)) + " " + word

    # No verdict: why
    if verdict == "no data":
        lines.append((9, head + _skyReason(snap, paint)))

    # The verdict with the numbers of the last images, and why it is not clear
    else:
        parts = []
        if sky['recent']:
            parts.append("{:.0f} stars per image{:s}".format(_median(sky['recent']),
                                                            " (from the log)" if sky['source'] == "log" else ""))
        if sky['coverage'] is not None:
            parts.append("{:.0f} % of the image covered".format(100*sky['coverage']))
        if sky['fwhm'] is not None:
            parts.append("FWHM {:.1f} px".format(sky['fwhm']))
        if sky['background'] is not None:
            parts.append("background {:.0f}".format(sky['background']))
        lines.append((9, head + _joinFit(parts, width - visibleLength(head), sep)))

        if sky['cause']:
            lines.append((6, _row(paint, None, "Why", SKY_CAUSE_WORDS.get(sky['cause'], sky['cause']))))

    # The stars of every image of the night as bars, as wide as the screen allows
    if sky['history']:
        span = "  {:s} {:s} {:s}".format(_hhmm(sky['first_time']), paint.sym('arrow'), _hhmm(sky['last_time']))
        bars = sparkline(sky['history'], max(1, room - len(span)), unicode_ok=paint.unicode_ok)
        lines.append((4, _row(paint, None, "Tonight", bars + span)))

    from RMS.Astrometry import AutoCalibration

    # The thresholds of the verdict
    ge = paint.sym('ge')
    if sky['clear_min'] is not None:
        clear = "clear {:s} {:.0f} stars and {:s} {:.0f} % covered".format(ge, sky['clear_min'], ge,
                                                                          100*AutoCalibration.CLEAR_COVERAGE)
    else:
        clear = "clear {:s} {:.0f} % of tonight's best".format(ge, 100*AutoCalibration.CLEAR_STARS_SHARE)
    lines.append((2, _row(paint, None, "Thresholds", _joinFit(
        [clear, "cloudy < {:d} stars".format(sky['cloudy_below'])], room, sep))))

    return lines


def captureText(snap, values, paint, width):
    """ The text of the capture line: images against the expected ones, the newest image, the capture buffer, the
        time to save an image, the dropped frames. """

    now = snap['now']
    sep = paint.sym('sep')
    parts = []

    if snap['night'] is None:
        return "no night folder yet"

    # In the daytime capture no images are saved, the newest raw frame shows that it runs
    if snap['daytime']:
        parts.append("daytime")
        if snap['last_frame'] is not None:
            parts.append("newest frame {:s} ago".format(formatAge((now - snap['last_frame']).total_seconds())))

    else:
        if values['expected']:
            parts.append("{:d} / {:d} images".format(values['images'], values['expected']))
            parts.append(("({:.0f} %)".format(100.0*values['images']/values['expected']), PART_DETAIL, " "))
        else:
            parts.append(_plural(values['images'], "image"))

        if values['newest_age'] is not None:
            parts.append(("newest {:s} ago".format(formatAge(values['newest_age'])),
                          PART_REASON if _ruleLate(values) else PART_VALUE))

    # A capture which doesn't keep up
    if values['buffer_fill'] is not None:
        parts.append(("buffer {:.0f} % full".format(values['buffer_fill']), PART_REASON))
    if (values['save_time'] is not None) and (values['save_time'] > values['block_time']):
        parts.append(("saving takes {:.1f} s per image".format(values['save_time']), PART_REASON))

    # Dropped frames, with the recent ones
    if values['drops'] is not None:
        if values['drops_recent']:
            parts.append(("{:s} dropped, {:d} in {:d} min".format(_plural(values['drops'], "frame"),
                                                                    values['drops_recent'],
                                                                    RECENT_DROPS_WINDOW//60), PART_REASON))
        else:
            parts.append(("{:s} dropped".format(_plural(values['drops'], "frame")), PART_DETAIL))

    return _joinFit(parts, width, sep)


def cameraText(snap, values, paint, width):
    """ The text of the camera line: ping, reconnection, errors since the start and the last one. """

    log = snap['log']
    sep = paint.sym('sep')
    parts = []

    # Ping of an IP camera (once a minute)
    if values['camera_ip'] and (values['camera_ping'] is not None):
        if values['camera_ping']:
            parts.append("ping OK")
        else:
            parts.append(("no answer to ping ({:s})".format(values['camera_ip']), PART_REASON))

    # The capture waits for the camera to come back
    if values['camera_waiting']:
        parts.append(("waiting for the camera to reconnect", PART_REASON))

    # Errors, reconnections and restarts since the start, and the last error
    counts = []
    if log.camera_problems:
        counts.append(_plural(log.camera_problems, "error"))
    if log.reconnects:
        counts.append(_plural(log.reconnects, "reconnect"))
    if log.watchdog_restarts:
        counts.append(_plural(log.watchdog_restarts, "capture restart"))

    recent = (values['camera_error_age'] is not None) and (values['camera_error_age'] < CAMERA_ERROR_RECENT)
    if counts:
        parts.append((", ".join(counts) + " since start", PART_REASON if recent else PART_VALUE))
    else:
        parts.append("no errors since start")

    # The last error after the rest, cut with the line
    text = _joinFit(parts, width, sep)
    if log.last_camera_problem is not None:
        problem_time, msg = log.last_camera_problem
        text += " ({:s} {:s})".format(_hhmm(problem_time, snap['now']), msg)

    return text


def detectionText(snap, values, paint, width):
    """ The text of the detection line: images done and waiting, meteors so far, fireball clips. """

    night = snap['night']
    sep = paint.sym('sep')

    # No night yet
    if night is None:
        return "no night folder yet"

    n_done, meteors, from_log, reading = detectionCounts(night, snap['log'])
    parts = []

    # Nothing done yet by a detection at the end of the night
    if snap['config_postprocess_at_end'] and (not n_done):
        parts.append("runs at the end of the night")

    # Images done and waiting, the meteors so far (at least that many while the backups are being read)
    else:
        parts.append("{:d} / {:d} images done{:s}".format(n_done, values['images'],
                                                          " (log)" if from_log else ""))
        if values['detect_waiting']:
            backlog = values['detect_waiting'] > values['backlog_limit']
            parts.append(("{:d} waiting".format(values['detect_waiting']), PART_REASON if backlog else PART_VALUE))

        parts.append("{:s}{:s}".format((paint.sym('ge') + " ") if reading else "", _plural(meteors, "meteor")))

    # The fireball clips of the night
    parts.append(_plural(len(night.fr_names), "fireball clip"))

    return _joinFit(parts, width, sep)


def uploadText(snap, values, paint, width):
    """ The text of the upload line: files queued, a failure, the last upload, a delay. """

    log = snap['log']
    now = snap['now']
    sep = paint.sym('sep')

    # No upload at all
    if not values['upload_enabled']:
        return "turned off"

    # Files waiting
    queue = values['upload_queue']
    if queue is None:
        parts = ["no upload queue yet"]
    elif queue == 0:
        parts = ["nothing queued"]
    else:
        parts = ["{:s} queued".format(_plural(queue, "file"))]

    # A failure after the last success first
    if values['upload_failed']:
        parts.append(("failed {:s}: {:s}".format(_hhmm(log.upload_fail[0], now), log.upload_fail[1]), PART_REASON))

    # The last upload which went through, and a delay of the next one
    parts.append("last upload OK {:s}".format(_hhmm(log.upload_ok, now)) if log.upload_ok
                 else "no upload since start")

    if log.upload_delayed is not None:
        parts.append("delayed until {:s}".format(log.upload_delayed[1]))

    return _joinFit(parts, width, sep)


def _nightDate(name):
    """ The date of a night from the name of its folder (e.g. 29 Nov), the name if it has no date. """

    match = re.search(r"_(\d{8})_\d{6}", name)
    if match is None:
        return name

    # A name with an impossible date stays as it is
    try:
        return datetime.datetime.strptime(match.group(1), "%Y%m%d").strftime("%d %b").lstrip("0")
    except ValueError:
        return name


def systemLines(snap, values, paint, width):
    """ The system: disk, computer, clock, the last finished night.

    Return:
        [list] (priority, line) of each line.
    """

    slow = snap['slow']
    sep = paint.sym('sep')
    room = width - 3 - LABEL_WIDTH
    lines = []

    # Disk space against the need of a night
    if values['disk_free'] is not None:
        text = "{:s} GB free".format(_gb(values['disk_free']))
        if values['need'] is not None:
            text += " (a night needs {:s} GB)".format(_gb(values['need']))
    else:
        text = "no data folder"
    lines.append((8, _row(paint, lineMark("disk", values), "Disk", text)))

    # Load (against the number of cores), memory, temperature
    parts = []
    if values['load'] is not None:
        parts.append("load {:.1f}{:s}".format(values['load'], " of {:d} cores".format(values['cores'])
                                               if values['cores'] else ""))
    if values['mem_avail'] is not None:
        parts.append("{:s} GB memory free".format(_gb(values['mem_avail']/1024)))
    if values['temp'] is not None:
        parts.append("CPU {:.0f}{:s}".format(values['temp'], paint.sym('degc')))
    if parts:
        lines.append((7, _row(paint, lineMark("computer", values), "Computer", _joinFit(parts, room, sep))))

    # Time sync, hidden when it can't be told
    time_sync = slow.get('time_sync') or {}
    if time_sync.get('synced') is not None:
        if time_sync['synced']:
            text = "synchronised ({:s}".format(time_sync['source'])
            if time_sync.get('offset_ms') is not None:
                text += ", {:+.1f} ms".format(time_sync['offset_ms'])
            text += ")"
        else:
            text = "NOT synchronised ({:s})".format(time_sync['source'])
        lines.append((4, _row(paint, lineMark("clock", values), "Clock", text)))

    # The last finished night of the observation database
    record = slow.get('last_night')
    if record:
        parts = []
        total, expected = _toInt(record.get('total_fits')), _toInt(record.get('total_expected_fits'))
        if total is not None:
            parts.append("{:d} / {:d} images".format(total, expected) if expected else _plural(total, "image"))
        meteors = _toInt(record.get('detections_after_ml'))
        if meteors is not None:
            parts.append(_plural(meteors, "meteor"))
        crashes = values['last_crashes']
        if crashes is not None:
            parts.append(_plural(crashes, "crash", "crashes") if crashes else "no crashes")

        date = _nightDate(os.path.basename(str(record.get('night_data_dir') or "")))
        lines.append((4, _row(paint, lineMark("last_night", values), "Last night",
                              date + ": " + _joinFit(parts, room - len(date) - 2, sep))))

    return lines


def logEntries(log):
    """ The lines of the log panel in time order, a traceback joined to the message logged with it.

    Arguments:
        log: [LogTail] The station log.

    Return:
        [list] (time, level, message, crash) of each line, the oldest first; crash is True for a traceback.
    """

    entries = []
    # Join each traceback to the line logged just before it at the same time (e.g. 'Uncaught exception')
    for line_time, level, module, msg in log.lines:
        if module == "traceback":
            error = msg[len("Traceback: "):] if msg.startswith("Traceback: ") else msg
            if entries and (entries[-1][0] == line_time) and (not entries[-1][3]):
                prev = entries[-1]
                entries[-1] = (prev[0], "ERROR", "{:s}: {:s}".format(prev[2], error), True)
            else:
                entries.append((line_time, level, "crash: {:s}".format(error), True))
            continue

        entries.append((line_time, level, msg, False))

    # In time order (lines of other processes can be written a little late); a line without a time keeps the
    #   time of the line before it
    keyed = []
    last = datetime.datetime.min
    for i, entry in enumerate(entries):
        if entry[0] is not None:
            last = entry[0]
        keyed.append((last, i, entry))

    return [entry for _, _, entry in sorted(keyed, key=lambda item: (item[0], item[1]))]


def _entryMark(level, crash):
    """ The mark of a log line by its level. """

    if crash or (level in ("ERROR", "CRITICAL")):
        return MARK_PROBLEM

    if level == "WARNING":
        return MARK_CHECK

    return MARK_INFO


def _entryText(paint, line_time, level, msg, crash, now, camera=None):
    """ A line of a log panel: time, (camera), mark, message; info lines dimmed. """

    text = " {:s} ".format(_hhmm(line_time, now) if line_time else "     ")
    if camera:
        text += camera + " "
    mark = _entryMark(level, crash)

    return text + paint.mark(mark) + " " + (paint(msg, 'dim') if mark == MARK_INFO else msg)


def logRule(snap, values, paint, width):
    """ The title line of the log: the crashes, errors and warnings since the start. """

    log = snap['log']
    sep = paint.sym('sep')

    if log.path is None:
        return _sectionRule(paint, "LOG", width, "no station log found")

    # The counts since the program started, or since the first line read
    since = log.program_start or log.first_time
    counts = [_plural(log.tracebacks, "crash", "crashes"), _plural(log.errors, "error"),
              _plural(log.warnings, "warning")]
    if log.logger_problems:
        counts.append("log records lost {:d}{:s}".format(log.logger_problems, paint.sym('times')))
    info = "{:s} since {:s}{:s}: {:s}".format(paint.mark(lineMark("log", values)),
                                             "start " if log.program_start else "",
                                             _hhmm(since, snap['now']) if since else "?", sep.join(counts))

    return _sectionRule(paint, "LOG", width, info)


def _titleRight(paint, now, keys):
    """ The texts for the right of the title bar, the richest first: date and time, keys. """

    clock = now.strftime("%H:%M:%S") + " UTC"
    keys = "   " + keys if keys else ""

    return [now.strftime("%Y-%m-%d ") + clock + keys, clock + keys, clock, ""]


def renderDetail(snap, width=80, height=24, paint=None, camera=None):
    """ The screen of one camera.

    Arguments:
        snap: [dict] The values of the screen (StationMonitor.refresh).

    Keyword arguments:
        width: [int] Width of the screen. 80 by default.
        height: [int] Height of the screen. 24 by default.
        paint: [Painter] Colours the text. None for plain text with Unicode.
        camera: [tuple] (number, count) of the camera on a multi-camera station, None for a single camera.

    Return:
        [list] The lines of the screen, each at most width characters on the screen.
    """

    if paint is None:
        paint = Painter(colour=False)

    values = screenValues(snap)
    room = width - 3 - LABEL_WIDTH

    # The title bar, with the keys
    left = "RMS  {:s}".format(snap['station_id'])
    keys = "? help  q quit"
    if camera is not None:
        left += "  camera {:d}/{:d}".format(camera[0], camera[1])
        keys = "0 overview  " + keys

    # The lines as (priority, section, line): with too little room the lowest priorities go first, and a section
    #   without lines loses its title
    items = [(10, None, _titleBar(paint, left, _titleRight(paint, snap['now'], keys), width)),
             (10, None, stateLine(snap, values, paint, width))]

    info = "last {:d} images".format(len(snap['sky']['recent'])) if snap['sky']['recent'] else ""
    items.append((5, "sky", _sectionRule(paint, "SKY", width, info)))
    items += [(prio, "sky", line) for prio, line in skyLines(snap, values, paint, width)]

    items.append((5, "pipeline", _sectionRule(paint, "PIPELINE", width)))
    items += [(8, "pipeline", _row(paint, lineMark("capture", values), "Capture",
                                   captureText(snap, values, paint, room))),
              (8, "pipeline", _row(paint, lineMark("camera", values), "Camera",
                                   cameraText(snap, values, paint, room))),
              (8, "pipeline", _row(paint, lineMark("detection", values), "Detection",
                                   detectionText(snap, values, paint, room))),
              (7, "pipeline", _row(paint, lineMark("upload", values), "Upload",
                                   uploadText(snap, values, paint, room)))]

    items.append((5, "system", _sectionRule(paint, "SYSTEM", width)))
    items += [(prio, "system", line) for prio, line in systemLines(snap, values, paint, width)]

    # Room kept for the log on a screen of a usual height
    log_reserve = 3 if height >= 16 else 0
    while items and (len(items) > height - log_reserve):

        # The last line of the lowest priority goes; the title of a section stays while the section has lines,
        #   the top two lines while there is anything else
        lines_only = [i for i, (_, section, line) in enumerate(items)
                      if (section is not None) and (not _isRule(line, paint))]
        drop = min(lines_only or range(len(items)), key=lambda i: (items[i][0], -i))
        del items[drop]

        # The title of a section without lines goes too
        sections = set(section for _, section, line in items if not _isRule(line, paint))
        items = [item for item in items if (item[1] is None) or (item[1] in sections)]

    lines = [line for _, _, line in items]

    # The log takes the lines which are left, the newest at the bottom
    left_rows = height - len(lines)
    if left_rows >= 1:
        lines.append(logRule(snap, values, paint, width))
        entries = logEntries(snap['log'])
        if left_rows > 1:
            for line_time, level, msg, crash in entries[-(left_rows - 1):]:
                lines.append(_entryText(paint, line_time, level, msg, crash, snap['now']))

    return [fitLine(line, width, paint.sym('ellipsis')) for line in lines[:height]]


def _isRule(line, paint):
    """ True if the line is the title line of a section. """

    return ANSI_ESCAPE_RE.sub("", line).startswith(paint.sym('rule')*2 + " ")


# Columns of the overview: title, width, right-aligned
OVERVIEW_COLUMNS = [("#", 2, True), ("Camera", 6, False), ("State", 13, False), ("Sky", 11, False),
                    ("Images", 9, True), ("Newest", 6, True), ("Detect", 8, True), ("Upload", 10, True),
                    ("Disk", 5, True)]


def _overviewFormat(values):
    """ A row of the overview, each value padded to its column by its width on the screen. """

    cells = []
    for (_, width, right), value in zip(OVERVIEW_COLUMNS, values):
        pad = " "*max(0, width - visibleLength(value))
        cells.append(pad + value if right else value + pad)

    return " " + " ".join(cells)


def overviewRow(index, snap, paint):
    """ One row of a camera on the overview of a multi-camera station.

    Arguments:
        index: [int] Number of the camera (the key which shows its details).
        snap: [dict] The values of the screen of the camera.
        paint: [Painter] Colours the text.

    Return:
        [str] The row.
    """

    values = screenValues(snap)
    night = snap['night']
    sky = snap['sky']

    def _cell(text, line):
        """ A value in the colour of the mark of its line when it needs a look. """

        mark = lineMark(line, values)
        return paint(text, MARK_STYLES[mark]) if mark in (MARK_CHECK, MARK_PROBLEM) else text

    # State and sky with their marks
    word = PHASE_WORDS.get(snap['log'].phase, (snap['log'].phase or "?", "", ""))[0]
    if values['running'] is False:
        word = "not running"
    elif values['running'] is None:
        word = "unknown"
    state = paint.mark(lineMark("state", values)) + " " + word.lower()[:11]

    verdict = SKY_SHORT.get(sky['verdict'], sky['verdict'])
    if sky['recent'] and (sky['verdict'] != "no data"):
        verdict += " {:.0f}".format(_median(sky['recent']))
    sky_text = paint.mark(lineMark("sky", values)) + " " + verdict

    # Images, the newest one, the detection backlog
    if snap['daytime']:
        images = "day"
    elif values['expected']:
        images = "{:d}/{:d}".format(values['images'], values['expected'])
    else:
        images = "{:d}".format(values['images'])
    newest = formatAge(values['newest_age']) if values['newest_age'] is not None else "-"

    if night is None:
        detect = "-"
    elif snap['config_postprocess_at_end'] and values['capturing']:
        detect = "at end"
    elif values['detect_waiting']:
        detect = "{:d} wait".format(values['detect_waiting'])
    else:
        detect = "done"

    # Upload and disk
    queue = values['upload_queue']
    if not values['upload_enabled']:
        upload = "off"
    elif values['upload_failed']:
        upload = "failed"
    elif queue is None:
        upload = "-"
    else:
        upload = "{:d} queued".format(queue)
    disk = "{:s}G".format(_gb(values['disk_free'])) if values['disk_free'] is not None else "?"

    return _overviewFormat(["{:d}".format(index), snap['station_id'], state, sky_text,
                            _cell(images, "capture"), _cell(newest, "capture"), _cell(detect, "detection"),
                            _cell(upload, "upload"), _cell(disk, "disk")])


def overviewLog(snaps):
    """ The warnings, errors and crashes of all cameras in time order; a message logged by several cameras in the
        same minute is given once with all of them, and the exact repeats of a camera once.

    Arguments:
        snaps: [list] The values of the screen of each camera.

    Return:
        [list] (time, level, message, crash, cameras) of each line, the oldest first.
    """

    groups = collections.OrderedDict()
    # The problems of each camera, grouped by the minute, the level and the message
    for snap in snaps:
        for line_time, level, msg, crash in logEntries(snap['log']):
            if (not crash) and (level not in ("WARNING", "ERROR", "CRITICAL")):
                continue

            minute = line_time.replace(second=0) if line_time else None
            key = (minute, level, msg, crash)
            cameras = groups.setdefault(key, [])
            if snap['station_id'] not in cameras:
                cameras.append(snap['station_id'])

    entries = [(minute, level, msg, crash, cameras) for (minute, level, msg, crash), cameras in groups.items()]

    return sorted(entries, key=lambda e: e[0] or datetime.datetime.min)


def renderOverview(snaps, width=80, height=24, paint=None):
    """ The screen of a multi-camera station: one row per camera, then the warnings and errors of all cameras.

    Arguments:
        snaps: [list] The values of the screen of each camera (StationMonitor.refresh).

    Keyword arguments:
        width: [int] Width of the screen. 80 by default.
        height: [int] Height of the screen. 24 by default.
        paint: [Painter] Colours the text. None for plain text with Unicode.

    Return:
        [list] The lines of the screen.
    """

    if paint is None:
        paint = Painter(colour=False)

    now = snaps[0]['now'] if snaps else RmsDateTime.utcnow()
    keys = "1{:s}{:d} details  ? help  q quit".format(paint.sym('dash'), len(snaps))
    lines = [_titleBar(paint, "RMS  {:d} cameras".format(len(snaps)), _titleRight(paint, now, keys), width),
             paint(_overviewFormat([title for title, _, _ in OVERVIEW_COLUMNS]), 'bold')]

    for i, snap in enumerate(snaps):
        lines.append(overviewRow(i + 1, snap, paint))

    # The most recent warnings and errors of all cameras, the newest at the bottom
    room = height - len(lines) - 1
    if room >= 0:
        lines.append(_sectionRule(paint, "LOG", width, "recent warnings and errors"))
        entries = overviewLog(snaps)
        if room > 0:
            for line_time, level, msg, crash, cameras in entries[-room:]:
                names = ",".join(cameras) if len(cameras) <= 2 else "{:d} cameras".format(len(cameras))
                lines.append(_entryText(paint, line_time, level, msg, crash, now, camera=names))

    return [fitLine(line, width, paint.sym('ellipsis')) for line in lines[:height]]



### The help screen ###

def _ruleTexts(line):
    """ The rules of the marks of a line as help text, e.g. '{problem} RMS is not running.' """

    return " ".join("{{{:s}}} {:s}.".format(mark, text) for rule_line, mark, text, _ in MARK_RULES
                    if rule_line == line)


def _helpBlocks(snap, overview):
    """ The blocks of the help screen: (title, rows), each row (mark, label, text). The texts can have the
        symbols of the screen as {name} (marks, ge, deg, minus, arrow).

    Arguments:
        snap: [dict] The values of the screen of the camera (the first one on the overview).
        overview: [bool] The help of the overview of a multi-camera station.

    Return:
        [list] The blocks.
    """

    from RMS.Astrometry import AutoCalibration

    sky = snap['sky']
    min_stars = "ff_min_stars, {:d} here".format(sky['cloudy_below']) if not overview else "ff_min_stars"
    blocks = []

    blocks.append(("HOW TO READ THIS SCREEN", [
        (None, "Marks", "Each line starts with a mark: {ok} fine, {check} have a look, {problem} needs "
                        "attention, {info} for information. A line gets the worst mark of its rules below, {ok} "
                        "when none of them holds."),
        (None, "Times", "in UTC. Ages count back from now: 37 s, 12 min, 1h05m."),
        (None, "Keys", "? or h this help, q quit. With several cameras: 1-9 a camera, 0 the overview."),
        (None, "Safe", "the screen only reads files, never writes or locks any, so it can't disturb the "
                       "capture. It refreshes every {:d} s.".format(REFRESH_INTERVAL)),
    ]))

    if overview:
        blocks.append(("OVERVIEW", [
            (None, "Rows", "one camera each. State and Sky as on the top two lines of the camera's own screen; "
                           "Images saved/expected; Newest image's age; Detect: images waiting for the detection; "
                           "Upload: files queued; Disk: free space. A value in colour has a mark on the camera's "
                           "screen."),
            (None, "Log", "warnings, errors and crashes of all cameras; a message logged by several cameras in "
                          "the same minute is shown once with their names."),
        ]))

    blocks.append(("TOP LINE", [
        (None, "State", "what RMS does now: the last step it wrote into the station log, for how long, and the "
                        "capture window or the next capture. Running: the PID in the capture's lock file is a "
                        "capture process. " + _ruleTexts("state")),
    ]))

    blocks.append(("SKY", [
        (None, "", "From the stars the detection found in the last {:d} images (the detection backups "
                   "rms_queue_bkup_*.pickle of the night, else the 'Detected stars' lines of the log).".format(
                       RECENT_FF_COUNT)),
        (MARK_OK, "CLEAR", "most of them have {{ge}} {:.0f} % of the stars of tonight's best images (and "
                           "{{ge}} {:d}), spread over {{ge}} {:.0f} % of the image outside the mask: the rule the "
                           "automatic calibration uses to pick clear images (clearChunks).".format(
                               100*AutoCalibration.CLEAR_STARS_SHARE, AutoCalibration.MIN_CLEAR_STARS,
                               100*AutoCalibration.CLEAR_COVERAGE)),
        (MARK_CHECK, "HAZY", "hazy or partly cloudy: more stars than cloudy, but fewer than usual tonight or "
                             "only in part of the image."),
        (MARK_PROBLEM, "CLOUDY", "fewer stars per image than {:s}: the detection doesn't search those images for "
                                 "meteors.".format(min_stars)),
        (MARK_INFO, "NO DATA", "twilight (Sun above {{minus}}{:.0f}{{deg}}: too bright to tell clouds), no image "
                               "detected for {:d} min, or the detection runs at the end of the night "
                               "(postprocess_at_end).".format(abs(TWILIGHT_SUN_ALT), SKY_STALE_AGE//60)),
        (None, "Tonight", "the stars of every image since the capture start, the oldest on the left; a dip is a "
                          "cloud. FWHM: the median width of the stars (larger: out of focus or haze)."),
    ]))

    blocks.append(("PIPELINE", [
        (None, "Capture", "images saved tonight (one per 256 frames) against the number expected since the "
                          "start, the age of the newest, frames dropped (frame time files in TimeFiles). "
                          + _ruleTexts("capture")),
        (None, "Camera", "ping of an IP camera once a minute; camera errors, reconnections and capture restarts "
                         "from the log. " + _ruleTexts("camera")),
        (None, "Detection", "images the detection finished and waiting, meteor candidates before the "
                            "machine-learning filter, fireball clips (FR files). " + _ruleTexts("detection")),
        (None, "Upload", "files in the upload queue (FILES_TO_UPLOAD.inf), the last upload and failure from the "
                         "log. " + _ruleTexts("upload")),
    ]))

    blocks.append(("SYSTEM", [
        (None, "Disk", "free space of the data folder against the space the capture needs for a night. "
                       + _ruleTexts("disk")),
        (None, "Computer", "load of the last minute, memory free, CPU temperature. " + _ruleTexts("computer")),
        (None, "Clock", "from chrony or systemd on this computer (no time server is asked), once a minute; not "
                        "shown if neither answers. " + _ruleTexts("clock")),
        (None, "Last night", "the last finished night in the observation database: images saved/expected, "
                             "meteors after the machine-learning filter, crashes. " + _ruleTexts("last_night")),
    ]))

    blocks.append(("LOG", [
        (None, "Counts", "crashes (Python tracebacks), errors and warnings in the station log since RMS "
                         "started. " + _ruleTexts("log") + " Below: the last lines of the log, the newest at "
                         "the bottom, each with the mark of its level."),
    ]))

    # Where the values of this camera come from
    if not overview:
        log = snap['log']
        rows = [(None, "Night", _shortPath(snap['night_dir']) or "no night folder yet"),
                (None, "Log", _shortPath(log.path) or "no station log found")]
        if snap['pid']:
            rows.append((None, "Process", "PID {:d} (from the {:s})".format(snap['pid'], snap['pid_source'])))
        if snap.get('config_file'):
            rows.insert(0, (None, "Config", _shortPath(snap['config_file'])))
        blocks.append(("THIS CAMERA", rows))

    return blocks


def _shortPath(path):
    """ A path with the home folder as ~, None if there is none. """

    if not path:
        return None

    home = os.path.expanduser("~")
    if home and (home != "~") and path.startswith(home + os.sep):
        return "~" + path[len(home):]

    return path


def _withSymbols(word, symbols):
    """ A word of the help with its symbols ({name}) put in; a word with other braces stays as it is. """

    try:
        return word.format(**symbols)
    except (KeyError, IndexError, ValueError):
        return word


def _wrapWords(paint, text, width):
    """ Wrap a help text to the width, with the symbols ({name}) put in.

    Arguments:
        paint: [Painter] Colours the text.
        text: [str] The text.
        width: [int] Characters per line.

    Return:
        [list] The lines.
    """

    symbols = dict(paint.symbols)
    for mark in MARK_ORDER:
        symbols[mark] = paint.mark(mark)

    lines = []
    current = []
    length = 0
    # Fill each line with as many words as fit
    for word in text.split():
        word = _withSymbols(word, symbols)

        n = visibleLength(word)
        if (n > width) and ("\033[" not in word):
            word = paint.sym('ellipsis') + word[-(width - len(paint.sym('ellipsis'))):]
            n = visibleLength(word)

        if current and (length + 1 + n > width):
            lines.append(" ".join(current))
            current, length = [], 0

        length += n + (1 if current else 0)
        current.append(word)

    if current:
        lines.append(" ".join(current))

    return lines


def renderHelp(snaps, selected, width=80, height=24, paint=None, page=0):
    """ The help screen: what each line means, the rules of the marks, the thresholds with their config names,
        where the values come from, and the keys. Long help is cut into pages of the screen height.

    Arguments:
        snaps: [list] The values of the screen of each camera.
        selected: [int] The camera shown (its index), None for the overview.

    Keyword arguments:
        width: [int] Width of the screen. 80 by default.
        height: [int] Height of the screen. 24 by default.
        paint: [Painter] Colours the text. None for plain text with Unicode.
        page: [int] The page shown. 0 by default.

    Return:
        (lines, pages): [tuple] The lines of the screen and the number of pages.
    """

    if paint is None:
        paint = Painter(colour=False)

    snap = snaps[selected if selected is not None else 0]
    text_width = max(10, width - 3 - LABEL_WIDTH)

    # Pages which fit the screen below the title and above the footer, filled line by line; a block which goes
    #   over to the next page starts it with its title again, and a block's title is never left at the bottom
    capacity = max(2, height - 2)
    pages = [[]]
    for title, rows in _helpBlocks(snap, selected is None):

        # The block's lines: its rows with the wrapped text under the label
        lines = []
        for mark, label, text in rows:
            wrapped = _wrapWords(paint, text, text_width)
            lines.append(_row(paint, mark, label, wrapped[0] if wrapped else ""))
            lines += [_row(paint, None, "", line) for line in wrapped[1:]]

        if len(pages[-1]) + 2 > capacity:
            pages.append([])
        pages[-1].append(_sectionRule(paint, title, width))

        for line in lines:
            if len(pages[-1]) >= capacity:
                pages.append([_sectionRule(paint, title, width, "continued")])
            pages[-1].append(line)

    page = max(0, min(page, len(pages) - 1))

    # The title, the page and the footer with the keys
    left = "RMS  {:s}  help".format(snap['station_id'] if selected is not None else "{:d} cameras".format(
        len(snaps)))
    if len(pages) > 1:
        left += " {:d}/{:d}".format(page + 1, len(pages))
        footer = " space: next page   any other key: back" if page + 1 < len(pages) else " any key: back"
    else:
        footer = " any key: back"

    lines = [_titleBar(paint, left, _titleRight(paint, snap['now'], ""), width)] + pages[page]
    lines += [""]*max(0, height - 1 - len(lines))
    lines.append(paint(footer, 'bold'))

    return [fitLine(line, width, paint.sym('ellipsis')) for line in lines[:height]], len(pages)



### The terminal ###

class KeyReader(object):
    def __init__(self):
        """ Reads single key presses without waiting for Enter (POSIX terminals). Without a terminal, or on a
            system without termios, no keys are read and Ctrl+C stops the screen.
        """

        self.fd = None
        self.old_settings = None

        # Set the terminal to give each key at once
        try:
            import termios
            import tty

            if sys.stdin.isatty():
                self.fd = sys.stdin.fileno()
                self.old_settings = termios.tcgetattr(self.fd)
                tty.setcbreak(self.fd)

        except Exception:
            self.fd = None


    def read(self, timeout):
        """ Wait for a key press at most timeout seconds.

        Arguments:
            timeout: [float] Time to wait (s).

        Return:
            [str] The key, None if none was pressed.
        """

        if self.fd is None:
            time.sleep(timeout)
            return None

        # Wait for a key at most the timeout
        try:
            ready, _, _ = select.select([self.fd], [], [], timeout)
            if ready:
                return os.read(self.fd, 32).decode("utf-8", "replace")
        except (OSError, ValueError, select.error):
            time.sleep(timeout)

        return None


    def close(self):
        """ Give the terminal its settings back. """

        if (self.fd is not None) and (self.old_settings is not None):
            import termios
            termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old_settings)


def _unicodeOutput():
    """ True if the standard output can show Unicode block characters. """

    encoding = (getattr(sys.stdout, "encoding", None) or "").lower()
    return "utf" in encoding


def quietRefresh(monitors, force_slow=False):
    """ Refresh the monitors without letting the messages of the functions they call (e.g. the search for the next
        sunset in polar day, a mask which can't be loaded) print into the screen.

    Arguments:
        monitors: [list] The monitors (StationMonitor).

    Keyword arguments:
        force_slow: [bool] Run the slow probes now. False by default.

    Return:
        [list] The values of the screen of each monitor.
    """

    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return [monitor.refresh(force_slow=force_slow) for monitor in monitors]


def runLive(configs, interval=REFRESH_INTERVAL, colour=True, unicode_ok=None):
    """ Show the live screen until q (or Ctrl+C) is pressed.

    Arguments:
        configs: [list] The configurations of the cameras; one shows its details, several an overview.

    Keyword arguments:
        interval: [float] Refresh interval (s). REFRESH_INTERVAL by default.
        colour: [bool] Use colours. True by default.
        unicode_ok: [bool] Use the Unicode symbols. None to use them if the output can show them.
    """

    monitors = [StationMonitor(config) for config in configs]
    paint = Painter(colour=colour, unicode_ok=_unicodeOutput() if unicode_ok is None else unicode_ok)

    # One camera shows its details, several start with the overview
    selected = 0 if len(monitors) == 1 else None

    # The help page shown (None for no help), and the number of pages of the help as last drawn
    help_page = None
    help_pages = 1

    out = sys.stdout
    keys = KeyReader()

    # The alternate screen, without the cursor; the terminal is restored at the end. The first refresh reads the
    #   log and the files of the night, which can take a few seconds
    out.write("\033[?1049h\033[?25l\033[H\033[2JReading the station log and the files of the night...")
    out.flush()

    # Refresh, redraw and read the keys until q or Ctrl+C
    try:
        snaps = None
        last_refresh = None
        last_size = None

        while True:

            # Refresh the values every interval, redraw also when the terminal size changes or after a key
            size = shutil.get_terminal_size((80, 24))
            mono = time.monotonic()
            if (last_refresh is None) or (mono - last_refresh >= interval):
                snaps = quietRefresh(monitors)
                last_refresh = mono
                redraw = True
            else:
                redraw = size != last_size

            if redraw:
                width, height = size.columns, size.lines
                if help_page is not None:
                    lines, help_pages = renderHelp(snaps, selected, width, height, paint, page=help_page)
                elif selected is None:
                    lines = renderOverview(snaps, width, height, paint)
                else:
                    camera = (selected + 1, len(monitors)) if len(monitors) > 1 else None
                    lines = renderDetail(snaps[selected], width, height, paint, camera=camera)

                # Overwrite the screen from the top, clearing each line and the rest of the screen
                out.write("\033[H" + "".join(line + "\033[K\r\n" for line in lines[:-1]))
                if lines:
                    out.write(lines[-1] + "\033[K")
                out.write("\033[J")
                out.flush()
                last_size = size

            key = keys.read(0.5)
            if not key:
                continue

            key = key[-1]
            last_size = None

            # On the help, space shows the next page and any other key goes back
            if help_page is not None:
                help_page = help_page + 1 if (key == " ") and (help_page + 1 < help_pages) else None
                continue

            # q quits, ? or h shows the help
            if key in ("q", "Q"):
                break

            if key in ("?", "h", "H"):
                help_page = 0
                continue

            # On a multi-camera station a number shows a camera, 0 the overview
            if len(monitors) > 1:
                if key == "0":
                    selected = None
                elif key.isdigit() and (1 <= int(key) <= len(monitors)):
                    selected = int(key) - 1

    # Ctrl+C quits like q
    except KeyboardInterrupt:
        return

    finally:
        keys.close()
        out.write(ANSI_RESET + "\033[?25h\033[?1049l")
        out.flush()


def stationConfigs(stations_dir=STATIONS_DIR):
    """ The config files of the cameras of a multi-camera station (<stations_dir>/<station ID>/.config).

    Keyword arguments:
        stations_dir: [str] The folder with one subfolder per camera. ~/source/Stations by default.

    Return:
        [list] Paths of the config files, sorted by station ID; empty on a single-camera station.
    """

    stations_dir = os.path.expanduser(stations_dir)
    # No multi-camera station
    try:
        names = sorted(os.listdir(stations_dir))
    except OSError:
        return []

    return [os.path.join(stations_dir, name, ".config") for name in names
            if os.path.isfile(os.path.join(stations_dir, name, ".config"))]


def renderOnce(configs, width=None, height=None, colour=False, unicode_ok=None):
    """ The screen rendered once as text (e.g. to check it without a terminal).

    Arguments:
        configs: [list] The configurations of the cameras.

    Keyword arguments:
        width: [int] Width of the screen. The terminal width by default.
        height: [int] Height of the screen. The terminal height by default.
        colour: [bool] Use colours. False by default.
        unicode_ok: [bool] Use the Unicode symbols. None to use them if the output can show them.

    Return:
        [str] The screen.
    """

    size = shutil.get_terminal_size((80, 24))
    width = width or size.columns
    height = height or size.lines
    paint = Painter(colour=colour, unicode_ok=_unicodeOutput() if unicode_ok is None else unicode_ok)

    # All the detection backups are read at once
    monitors = [StationMonitor(config) for config in configs]
    for monitor in monitors:
        monitor.max_backups = None
    snaps = quietRefresh(monitors, force_slow=True)
    # One camera shows its details, several the overview
    if len(snaps) == 1:
        lines = renderDetail(snaps[0], width, height, paint)
    else:
        lines = renderOverview(snaps, width, height, paint)

    return "\n".join(lines)
