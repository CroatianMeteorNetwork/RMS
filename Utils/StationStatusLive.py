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
    + [CAMERA_RECONNECT_KEY, WATCHDOG_RESTART_KEY, "Data directory:", "New data directory:", "Buffer fill:", "Compression time:",
       "Saving time:", "Detected stars:", " detected meteors:", "Upload successful", "Uploading failed",
       "Exception during SFTP upload", "Failed to open SFTP connection", "SSH connection failed", "Upload delayed",
       "GB for next night", "Traceback (most recent call last)"]))

# Log levels shown in the log panel, and the short names shown there
LOG_LEVEL_SHORT = {'DEBUG': 'D', 'INFO': 'I', 'WARNING': 'W', 'ERROR': 'E', 'CRITICAL': 'C'}

# Characters of the star count sparkline, from the lowest to the highest
SPARK_CHARS_UNICODE = u"▁▂▃▄▅▆▇█"
SPARK_CHARS_ASCII = "_.-:=+*#"

# ANSI colours
ANSI_COLOURS = {'red': "\033[31m", 'green': "\033[32m", 'yellow': "\033[33m", 'cyan': "\033[36m",
                'bold': "\033[1m", 'dim': "\033[2m"}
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
    """ A duration as short text, e.g. 45s, 12m, 3h05m, 2d04h.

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
        return "{:d}s".format(seconds)

    if seconds < 3600:
        return "{:d}m".format(seconds//60)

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


    def _phase(self, line_time, msg):
        """ Update the phase and the capture window from a log message. """

        # The phase is the one of the last of the phase messages
        for key, phase in LOG_PHASES:
            if key in msg:
                self.phase = phase
                self.phase_time = line_time
                break

        # The night directory of the capture (only its name: the screen may run on a copy of the data). A
        #   continuous capture moves on to the next night's directory without a restart
        if msg.startswith("Data directory:") or msg.startswith("New data directory:"):
            self.data_dir_name = os.path.basename(msg.split(":", 1)[1].strip().rstrip("/\\"))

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

        # The detection: stars and meteors of each FF file
        match = re.match(r"Detected stars: (\d+)", msg)
        if match:
            self.ff_detected += 1
            self.star_counts.append((line_time, int(match.group(1))))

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
        snap['daytime'] = self.log.phase == "capturing (day, no FF files)"
        capturing = self.log.phase in CAPTURE_PHASES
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



### Rendering ###

class Painter(object):
    def __init__(self, colour=True, unicode_ok=True):
        """ Colours text for the terminal, or leaves it plain.

        Keyword arguments:
            colour: [bool] Use ANSI colours. True by default.
            unicode_ok: [bool] The terminal can show Unicode (for the sparkline). True by default.
        """

        self.colour = colour
        self.unicode_ok = unicode_ok


    def __call__(self, text, style):
        """ The text in the given style (a key of ANSI_COLOURS), or plain without colours. """

        if (not self.colour) or (not style):
            return text

        return ANSI_COLOURS[style] + text + ANSI_RESET


def visibleLength(text):
    """ The length of the text on the screen, without the ANSI codes. """

    return len(ANSI_ESCAPE_RE.sub("", text))


def fitLine(text, width):
    """ Cut a line to the width of the screen, keeping the ANSI codes and closing an open colour.

    Arguments:
        text: [str] The line.
        width: [int] Width of the screen.

    Return:
        [str] The line, at most width characters on the screen.
    """

    if visibleLength(text) <= width:
        return text

    out = []
    shown = 0
    pos = 0
    # Copy the characters up to the width, and every colour code on the way
    while (pos < len(text)) and (shown < width):
        match = ANSI_ESCAPE_RE.match(text, pos)
        if match:
            out.append(match.group())
            pos = match.end()
            continue

        out.append(text[pos])
        shown += 1
        pos += 1

    return "".join(out) + (ANSI_RESET if "\033[" in text else "")


VERDICT_STYLES = {"clear": "green", "hazy or partly cloudy": "yellow", "cloudy": "red", "no data": "cyan"}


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


def headerLines(snap, paint):
    """ The header: the station, whether RMS runs, what it does, and the capture window.

    Arguments:
        snap: [dict] The values of the screen (StationMonitor.refresh).
        paint: [Painter] Colours the text.

    Return:
        [list] The lines.
    """

    log = snap['log']
    now = snap['now']
    lines = []

    lines.append("{:s}  {:s}  {:s} UTC  (q quits)".format(paint("RMS live status", 'bold'),
                                                         paint(snap['station_id'], 'bold'),
                                                         now.strftime("%Y-%m-%d %H:%M:%S")))

    # Running, and the phase from the log
    pid = snap['pid']
    phase = log.phase or "unknown (nothing in the log yet)"
    phase_age = formatAge((now - log.phase_time).total_seconds()) if log.phase_time else "?"

    # Running with its phase, unknown without /proc, or not running with the last phase of the log
    if pid:
        running = paint("RMS running", 'green') + " (PID {:d})".format(pid)
        line = "{:s} | {:s} for {:s}".format(running, phase, phase_age)
    elif pid == 0:
        line = "RMS state unknown on this system | {:s} for {:s}".format(phase, phase_age)
    else:
        line = "{:s} | last in the log: {:s} at {:s}".format(paint("RMS NOT RUNNING", 'red'), phase,
                                                            _hhmm(log.phase_time, now))
    lines.append(line)

    # The night and its capture window, or the next capture
    night = os.path.basename(snap['night_dir']) if snap['night_dir'] else "none"
    processing = snap['processing']
    if processing.get('archiving') == "completed":
        state = "processed"
    elif processing.get('archiving') == "started":
        state = "processing"
    elif snap['night_finalized']:
        state = "finalized"
    else:
        state = None

    capturing = pid and (log.phase in CAPTURE_PHASES)
    # The capture window while capturing, else the next capture
    if capturing and log.continuous:
        window = "continuous capture"
    elif capturing and snap['capture_end']:
        left = (snap['capture_end'] - now).total_seconds()
        window = "capture {:s}-{:s} UTC, {:s} left".format(_hhmm(snap['capture_start']), _hhmm(snap['capture_end']),
                                                         formatAge(left))
    else:
        window = None
        next_start = log.next_start
        next_capture = snap['slow'].get('next_capture')
        if (next_start is None) and next_capture and hasattr(next_capture[0], 'strftime'):
            next_start = next_capture[0]
        if next_start is not None and next_start > now:
            window = "next capture {:s} UTC (in {:s})".format(next_start.strftime("%m-%d %H:%M"),
                                                              formatAge((next_start - now).total_seconds()))

    parts = ["Night {:s}".format(night)]
    if state:
        parts.append(state)
    if window:
        parts.append(window)
    lines.append(" | ".join(parts))

    return lines


# Width of the panel labels, the lines below a label are indented by as much
LABEL_WIDTH = 8


def _label(paint, name):
    """ The label of a panel, padded to LABEL_WIDTH. """

    return paint(name, 'bold') + " "*(LABEL_WIDTH - len(name))


def _gb(value):
    """ A size in GB as short text: no decimals from 100 GB up. """

    return "{:.0f}".format(value) if value >= 100 else "{:.1f}".format(value)


def skyLines(snap, paint, width):
    """ The sky conditions: the verdict, the stars of the recent FF files and their FWHM and background, a
        sparkline of the night, and the thresholds of the verdict.

    Arguments:
        snap: [dict] The values of the screen.
        paint: [Painter] Colours the text.
        width: [int] Width of the screen.

    Return:
        [list] The lines.
    """

    sky = snap['sky']
    verdict = sky['verdict']
    indent = " "*LABEL_WIDTH
    lines = []

    # The verdict and why, or why there is none
    first = _label(paint, "SKY") + paint(verdict.upper(), VERDICT_STYLES.get(verdict))
    cause = sky['reason'] or sky['cause']
    if cause:
        first += "  " + cause
    lines.append(first)

    # The values of the recent FF files
    values = []
    if sky['recent']:
        values.append("{:.0f} stars".format(_median(sky['recent'])))
    if sky['coverage'] is not None:
        values.append("{:.0f}% of image".format(100*sky['coverage']))
    if sky['fwhm'] is not None:
        values.append("FWHM {:.1f} px".format(sky['fwhm']))
    if sky['background'] is not None:
        values.append("background {:.0f}".format(sky['background']))
    if values:
        lines.append(indent + "last {:d} FF median: ".format(len(sky['recent'])) + ", ".join(values)
                     + (" (from the log)" if sky['source'] == "log" else ""))

    # The star counts of the last FF files, and a sparkline of the night as wide as the screen allows
    if sky['recent']:
        lines.append(indent + "stars, last {:d} FF: {:s}".format(len(sky['recent']),
                                                                 " ".join(str(n) for n in sky['recent'])))

        label = "{:s}-{:s}: ".format(_hhmm(sky['first_time']), _hhmm(sky['last_time']))
        spark_width = max(0, width - LABEL_WIDTH - len(label) - 1)
        lines.append(indent + label + sparkline(sky['history'], spark_width, unicode_ok=paint.unicode_ok))

    # The thresholds
    if sky['clear_min'] is not None:
        lines.append(indent + "clear: >= {:.0f} stars (60% of tonight's best {:.0f}, min 30), 75% of image".format(
            sky['clear_min'], sky['best']))
    else:
        lines.append(indent + "clear: >= 60% of the stars of tonight's best FF (min 30), 75% of image")
    lines.append(indent + "cloudy: < {:d} stars (ff_min_stars, no meteor search); between: hazy".format(
        sky['cloudy_below']))

    return lines


def captureLines(snap, paint):
    """ The capture: FF files against the expected number, the last FF file, dropped frames and the camera.

    Arguments:
        snap: [dict] The values of the screen.
        paint: [Painter] Colours the text.

    Return:
        [list] The lines.
    """

    log = snap['log']
    now = snap['now']
    night = snap['night']
    indent = " "*LABEL_WIDTH
    lines = []

    # FF files, or in the daytime capture (no FF files) the last saved raw frame
    n_ff = len(night.ff_times) if night is not None else 0
    last_ff = night.lastFFTime() if night is not None else None
    parts = []
    if snap['daytime']:
        parts.append("day: no FF files")
        if snap['last_frame'] is not None:
            parts.append("last frame {:s} ago".format(formatAge((now - snap['last_frame']).total_seconds())))

    else:
        if snap['ff_expected']:
            share = 100.0*n_ff/snap['ff_expected']
            text = "FF {:d}/~{:d} ({:.0f}%)".format(n_ff, snap['ff_expected'], share)
            parts.append(paint(text, 'yellow') if share < 90 else text)
        else:
            parts.append("FF {:d}".format(n_ff))

        if last_ff is not None:
            age = (now - last_ff).total_seconds()

            # An FF file is written every 256 frames; a much older last one during the night capture is a problem
            late = snap['pid'] and (log.phase == "capturing (night)") and (age > 3*256/snap['fps'] + 30)
            text = "last {:s} ago".format(formatAge(age))
            parts.append(paint(text, 'red') if late else text)

    # Dropped frames from the frame time files
    drops = snap['drops']
    if drops and drops['blocks']:
        text = "dropped frames {:d} ({:d} in 10 min)".format(drops['dropped'], drops['recent'])
        parts.append(paint(text, 'yellow') if drops['recent'] else text)

    lines.append(_label(paint, "CAPTURE") + " | ".join(parts))

    # The camera answering, a capture buffer filling up or a compression which doesn't keep up with the frames
    slow = snap['slow']
    parts = []
    if slow.get('camera_ip'):
        if slow.get('camera_ping'):
            parts.append("camera: ping OK ({:s})".format(slow['camera_ip']))
        else:
            parts.append(paint("camera: NO PING ({:s})".format(slow['camera_ip']), 'red'))

    if log.camera_waiting:
        parts.append(paint("waiting for the camera to reconnect", 'red'))

    if (log.buffer_fill is not None) and (log.buffer_fill[0] is not None) \
            and ((now - log.buffer_fill[0]).total_seconds() < 5*60) and (log.buffer_fill[1] >= 50):
        parts.append(paint("buffer {:.0f}% full".format(log.buffer_fill[1]), 'yellow'))

    if (log.compression is not None) and (log.saving is not None) \
            and (log.compression + log.saving > 256/snap['fps']):
        parts.append(paint("compression slow ({:.1f} s/FF)".format(log.compression + log.saving), 'yellow'))

    if parts:
        lines.append(indent + " | ".join(parts))

    # The camera errors, reconnections and restarts since the start, and the last problem
    text = "camera errors {:d}, reconnects {:d}, restarts {:d}".format(log.camera_problems, log.reconnects,
                                                                      log.watchdog_restarts)
    if log.last_camera_problem is not None:
        problem_time, msg = log.last_camera_problem
        text += " | last {:s} {:s}".format(_hhmm(problem_time, now), msg)
    lines.append(indent + (paint(text, 'yellow') if (log.camera_problems or log.watchdog_restarts) else text))

    return lines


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

    # The backups were removed and the log saw more FF files done than the backups read
    if (night.backups_present < len(night.results) or night.backups_present == 0) \
            and (log.ff_detected > len(night.results)):
        return log.ff_detected, log.meteors, True, False

    return n_done, meteors, False, reading


def detectionLine(snap, paint):
    """ The detection: FF files processed against captured, meteors so far, fireball clips.

    Arguments:
        snap: [dict] The values of the screen.
        paint: [Painter] Colours the text.

    Return:
        [str] The line.
    """

    night = snap['night']
    log = snap['log']
    label = _label(paint, "DETECT")

    if night is None:
        return label + "no night directory"

    n_ff = len(night.ff_times)
    n_done, meteors, from_log, reading = detectionCounts(night, log)
    source = " (log)" if from_log else ""

    parts = ["{:d} of {:d} FF{:s}".format(n_done, n_ff, source)]
    # FF files waiting for the detection
    if n_ff > n_done:
        waiting = n_ff - n_done
        text = "{:d} waiting".format(waiting)

        # The detection keeps up if only a few files wait
        parts.append(paint(text, 'yellow') if waiting > 30 else text)

    if snap['config_postprocess_at_end']:
        parts.append("detection at the end")

    parts.append("{:s}{:d} meteor{:s} (before ML)".format(">= " if reading else "", meteors,
                                                         "" if meteors == 1 else "s"))
    parts.append("{:d} fireball clips".format(len(night.fr_names)))

    return label + " | ".join(parts)


def uploadLine(snap, paint):
    """ The upload: queue length, last success and failure, a delay.

    Arguments:
        snap: [dict] The values of the screen.
        paint: [Painter] Colours the text.

    Return:
        [str] The line.
    """

    log = snap['log']
    now = snap['now']

    queue = snap['upload_queue']
    # Files waiting for upload
    if queue is None:
        parts = ["no queue file"]
    else:
        parts = ["{:d} file{:s} queued".format(queue, "" if queue == 1 else "s")]

    parts.append("last OK {:s}".format(_hhmm(log.upload_ok, now) if log.upload_ok else "none since start"))

    # The last failure, in red if nothing went through after it
    if log.upload_fail is not None:
        fail_time, msg = log.upload_fail
        if (log.upload_ok is None) or (fail_time > log.upload_ok):
            parts.append(paint("failed {:s}: {:s}".format(_hhmm(fail_time, now), msg), 'red'))
        else:
            parts.append("last failure {:s}".format(_hhmm(fail_time, now)))

    if log.upload_delayed is not None:
        parts.append("delayed until {:s}".format(log.upload_delayed[1]))

    return _label(paint, "UPLOAD") + " | ".join(parts)


def systemLines(snap, paint):
    """ The system: disk, load, memory, temperature, time sync; and the last finalized night.

    Arguments:
        snap: [dict] The values of the screen.
        paint: [Painter] Colours the text.

    Return:
        [list] The lines.
    """

    system = snap['system']
    slow = snap['slow']
    indent = " "*LABEL_WIDTH
    parts = []

    # Disk space against the need of a night
    if snap['disk_free_gb'] is not None:
        text = "disk {:s} GB free".format(_gb(snap['disk_free_gb']))
        if snap['need_gb'] is not None:
            text += " (night: {:s} GB)".format(_gb(snap['need_gb']))
            if snap['disk_free_gb'] < snap['need_gb']:
                text = paint(text, 'red')
        parts.append(text)
    else:
        parts.append(paint("no data directory", 'red'))

    # Load (against the number of cores), memory, temperature
    if system['load'] is not None:
        text = "load {:.1f}".format(system['load'])
        if system['cores'] and (system['load'] > system['cores']):
            text = paint(text, 'yellow')
        parts.append(text)

    if system['mem_avail_mb'] is not None:
        parts.append("mem {:s} GB free".format(_gb(system['mem_avail_mb']/1024)))

    if system['temp_c'] is not None:
        text = "{:.0f} C".format(system['temp_c'])
        parts.append(paint(text, 'yellow') if system['temp_c'] >= 75 else text)

    lines = [_label(paint, "SYSTEM") + " | ".join(parts)]

    # Time sync
    time_sync = slow.get('time_sync') or {}
    if time_sync.get('synced') is True:
        text = "clock synced ({:s}".format(time_sync['source'])
        if time_sync.get('offset_ms') is not None:
            text += ", {:+.1f} ms".format(time_sync['offset_ms'])
        text += ")"
    elif time_sync.get('synced') is False:
        text = paint("clock NOT synced ({:s})".format(time_sync['source']), 'red')
    else:
        text = "clock sync unknown"

    lines.append(indent + text)

    # The last finalized night of the observation database
    record = slow.get('last_night')
    if record:
        def _get(key):
            """ A value of the record as text, ? if it is missing. """

            value = record.get(key)
            return "?" if value in (None, "") else str(value)

        lines.append(_label(paint, "LAST") + "{:s}: {:s}/{:s} FF, {:s} meteors, {:s} tracebacks".format(
            os.path.basename(_get('night_data_dir')), _get('total_fits'), _get('total_expected_fits'),
            _get('detections_after_ml'), _get('traceback_count')))

    return lines


def logLines(snap, paint, count):
    """ The last log lines (info and above), warnings and errors highlighted, below a line with the counts since
        the program started.

    Arguments:
        snap: [dict] The values of the screen.
        paint: [Painter] Colours the text.
        count: [int] Number of lines available, with the title line.

    Return:
        [list] The lines.
    """

    log = snap['log']
    if count <= 0:
        return []

    title = _label(paint, "LOG")
    if log.path is None:
        return [title + "no station log found"]

    # The counts since the program started, or since the first line read
    since = log.program_start or log.first_time
    text = "tracebacks {:d}, errors {:d}, warnings {:d} since {:s}{:s}".format(
        log.tracebacks, log.errors, log.warnings, "start " if log.program_start else "",
        since.strftime("%m-%d %H:%M") if since else "?")
    if log.tracebacks or log.errors:
        text = paint(text, 'red')
    title += text

    if log.logger_problems:
        title += " | " + paint("lost log records {:d}x".format(log.logger_problems), 'yellow')

    lines = [title]

    # The newest lines at the bottom
    styles = {'WARNING': 'yellow', 'ERROR': 'red', 'CRITICAL': 'red'}
    shown = list(log.lines)[-(count - 1):] if count > 1 else []
    for line_time, level, _, msg in shown:
        text = "{:s} {:s} {:s}".format(line_time.strftime("%H:%M:%S") if line_time else " "*8,
                                       LOG_LEVEL_SHORT.get(level, level[:1]), msg)
        lines.append(paint(text, styles.get(level)))

    return lines


def renderDetail(snap, width=80, height=24, paint=None):
    """ The screen of one camera.

    Arguments:
        snap: [dict] The values of the screen (StationMonitor.refresh).

    Keyword arguments:
        width: [int] Width of the screen. 80 by default.
        height: [int] Height of the screen. 24 by default.
        paint: [Painter] Colours the text. None for plain text.

    Return:
        [list] The lines of the screen, each at most width characters on the screen.
    """

    if paint is None:
        paint = Painter(colour=False)

    # The panels, the most important first; the log takes the lines which are left
    panels = [headerLines(snap, paint), skyLines(snap, paint, width), captureLines(snap, paint),
              [detectionLine(snap, paint)], [uploadLine(snap, paint)], systemLines(snap, paint)]

    lines = []
    # Panels which don't fit are cut
    for panel in panels:
        if len(lines) + len(panel) > height:
            panel = panel[:max(0, height - len(lines))]
        lines.extend(panel)

    lines.extend(logLines(snap, paint, height - len(lines)))

    return [fitLine(line, width) for line in lines[:height]]


# Columns of the overview: title, width, right-aligned
OVERVIEW_COLUMNS = [("#", 1, False), ("Station", 7, False), ("RMS", 7, False), ("Phase", 17, False),
                    ("FF", 9, True), ("last", 5, True), ("Sky", 6, False), ("stars", 5, True), ("wait", 4, True),
                    ("upl", 4, True), ("disk", 4, True)]


def _overviewFormat(values):
    """ A row of the overview, each value padded to its column by its width on the screen. """

    cells = []
    for (_, width, right), value in zip(OVERVIEW_COLUMNS, values):
        pad = " "*max(0, width - visibleLength(value))
        cells.append(pad + value if right else value + pad)

    return " ".join(cells)


def overviewRow(index, snap, paint):
    """ One compact row of a camera on the overview of a multi-camera station.

    Arguments:
        index: [int] Number of the camera (the key which shows its details).
        snap: [dict] The values of the screen of the camera.
        paint: [Painter] Colours the text.

    Return:
        [str] The row.
    """

    log = snap['log']
    night = snap['night']
    sky = snap['sky']

    # Running, phase, FF files and the age of the last one
    if snap['pid']:
        running = paint("running", 'green')
    elif snap['pid'] is None:
        running = paint("STOPPED", 'red')
    else:
        running = "?"

    phase = (log.phase or "?")[:17]
    n_ff = len(night.ff_times) if night is not None else 0
    ff = "{:d}/{:d}".format(n_ff, snap['ff_expected']) if snap['ff_expected'] else "{:d}".format(n_ff)
    last_ff = night.lastFFTime() if night is not None else None
    age = formatAge((snap['now'] - last_ff).total_seconds()) if last_ff else "-"

    # Sky, detection backlog, upload queue, disk
    verdict = paint(sky['verdict'].split(" ")[0], VERDICT_STYLES.get(sky['verdict']))
    stars = "{:.0f}".format(_median(sky['recent'])) if sky['recent'] else "-"
    waiting = "-"
    # FF files waiting for the detection, counted like on the screen of the camera
    if night is not None:
        n_done = detectionCounts(night, log)[0]
        if n_done:
            waiting = "{:d}".format(max(0, n_ff - n_done))
    queue = snap['upload_queue']
    disk = "{:s}G".format(_gb(snap['disk_free_gb'])) if snap['disk_free_gb'] is not None else "?"

    return _overviewFormat(["{:d}".format(index), snap['station_id'][:7], running, phase, ff, age, verdict, stars,
                            waiting, str(queue) if queue is not None else "?", disk])


def renderOverview(snaps, width=80, height=24, paint=None):
    """ The screen of a multi-camera station: one row per camera, then the warnings and errors of all cameras.

    Arguments:
        snaps: [list] The values of the screen of each camera (StationMonitor.refresh).

    Keyword arguments:
        width: [int] Width of the screen. 80 by default.
        height: [int] Height of the screen. 24 by default.
        paint: [Painter] Colours the text. None for plain text.

    Return:
        [list] The lines of the screen.
    """

    if paint is None:
        paint = Painter(colour=False)

    now = snaps[0]['now'] if snaps else RmsDateTime.utcnow()
    lines = ["{:s}  {:d} cameras  {:s} UTC".format(paint("RMS live status", 'bold'), len(snaps),
                                                  now.strftime("%Y-%m-%d %H:%M:%S")),
             "A camera's number shows its details, 0 this overview, q quits",
             "",
             paint(_overviewFormat([title for title, _, _ in OVERVIEW_COLUMNS]), 'bold')]

    for i, snap in enumerate(snaps):
        lines.append(overviewRow(i + 1, snap, paint))

    # The most recent warnings and errors of all cameras
    problems = []
    for snap in snaps:
        for line_time, level, _, msg in snap['log'].lines:
            if level in ("WARNING", "ERROR", "CRITICAL"):
                problems.append((line_time or datetime.datetime.min, snap['station_id'], level, msg))

    room = height - len(lines) - 2
    # The newest problems at the bottom
    if room > 0:
        lines.append("")
        lines.append(paint("Recent warnings and errors", 'bold'))
        for line_time, station_id, level, msg in sorted(problems)[-room:]:
            lines.append(paint("{:s} {:s} {:s} {:s}".format(line_time.strftime("%H:%M:%S"), station_id,
                                                            LOG_LEVEL_SHORT.get(level, "?"), msg),
                               'yellow' if level == "WARNING" else 'red'))

    return [fitLine(line, width) for line in lines[:height]]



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


def runLive(configs, interval=REFRESH_INTERVAL, colour=True):
    """ Show the live screen until q (or Ctrl+C) is pressed.

    Arguments:
        configs: [list] The configurations of the cameras; one shows its details, several an overview.

    Keyword arguments:
        interval: [float] Refresh interval (s). REFRESH_INTERVAL by default.
        colour: [bool] Use colours. True by default.
    """

    monitors = [StationMonitor(config) for config in configs]
    paint = Painter(colour=colour, unicode_ok=_unicodeOutput())

    # One camera shows its details, several start with the overview
    selected = 0 if len(monitors) == 1 else None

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

            # Refresh the values every interval, redraw also when the terminal size changes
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
                if selected is None:
                    lines = renderOverview(snaps, width, height, paint)
                else:
                    lines = renderDetail(snaps[selected], width, height, paint)

                # Overwrite the screen from the top, clearing each line and the rest of the screen
                out.write("\033[H" + "".join(line + "\033[K\r\n" for line in lines[:-1]))
                if lines:
                    out.write(lines[-1] + "\033[K")
                out.write("\033[J")
                out.flush()
                last_size = size

            # Keys: q quits; on a multi-camera station a number shows a camera, 0 the overview
            key = keys.read(0.5)
            if not key:
                continue

            key = key[-1]
            if key in ("q", "Q"):
                break

            if len(monitors) > 1:
                if key == "0":
                    selected = None
                    last_size = None
                elif key.isdigit() and (1 <= int(key) <= len(monitors)):
                    selected = int(key) - 1
                    last_size = None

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


def renderOnce(configs, width=None, height=None, colour=False):
    """ The screen rendered once as text (e.g. to check it without a terminal).

    Arguments:
        configs: [list] The configurations of the cameras.

    Keyword arguments:
        width: [int] Width of the screen. The terminal width by default.
        height: [int] Height of the screen. The terminal height by default.
        colour: [bool] Use colours. False by default.

    Return:
        [str] The screen.
    """

    size = shutil.get_terminal_size((80, 24))
    width = width or size.columns
    height = height or size.lines
    paint = Painter(colour=colour, unicode_ok=_unicodeOutput())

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
