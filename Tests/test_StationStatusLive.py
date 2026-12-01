""" Tests of the live station status screen (python -m RMS status --live), on a fake station: a data directory
with a night directory (FF files, fireball clips, detection backups, observation summary, processing status), a
station log, frame time files, an upload queue and an observation database.
"""

from __future__ import print_function, division, absolute_import

import builtins
import datetime
import fcntl
import json
import os
import pickle
import random
import re
import sqlite3
import subprocess
import sys

import pytest

from RMS.ConfigReader import Config
from RMS.Formats import FTfile, ObservationSummary
from RMS.Formats.FTStruct import FTStruct
from RMS.QueuedPool import BackupContainer
from Utils import StationStatus
from Utils import StationStatusLive as live


RMS_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

STATION = "XX0001"

# The fake night: the capture started at 21:00 UTC for 10 hours, the screen looks at it at 22:00
NIGHT_START = datetime.datetime(2026, 11, 30, 21, 0, 0)
NOW = datetime.datetime(2026, 11, 30, 22, 0, 0)
NIGHT_NAME = "{:s}_20261130_210000_123456".format(STATION)

FPS = 25.0
FF_PERIOD = 256/FPS



### Building a fake station ###

def _ts(dt):
    """ Unix time of a naive UTC datetime. """

    return (dt - datetime.datetime(1970, 1, 1)).total_seconds()


def _ffName(dt, counter):
    """ Name of an FF file starting at the given time. """

    return "FF_{:s}_{:s}_{:03d}_{:07d}.fits".format(STATION, dt.strftime("%Y%m%d_%H%M%S"),
                                                     dt.microsecond//1000, counter)


def _touch(path, dt, data=b""):
    """ Write a file and set its modification time to the given time. """

    with open(path, "wb") as f:
        f.write(data)
    os.utime(path, (_ts(dt), _ts(dt)))


def _logLine(dt, level, module, msg):
    """ A line of the station log as the RMS logger writes it. """

    return "{:s}-{:s}-{:s}-line:{:d} - {:s}\n".format(dt.strftime("%Y/%m/%d %H:%M:%S"), level, module, 100, msg)


def _stars(n, spread=True, rng=None, fwhm=2.5, background=40.0):
    """ A star list as the star extraction gives it (FF name, x, y, amplitude, intensity, FWHM, background, SNR,
        saturated pixels), the stars over the whole image or in one corner. """

    rng = rng or random.Random(1)
    w, h = (1280, 720) if spread else (300, 200)
    x = [rng.uniform(0, w) for _ in range(n)]
    y = [rng.uniform(0, h) for _ in range(n)]

    return ["ff", x, y, [100.0]*n, [1000.0]*n, [fwhm]*n, [background]*n, [10.0]*n, [0]*n]


def _config(data_dir, **kwargs):
    """ A station config with the data directory in the given folder. """

    config = Config()
    config.data_dir = str(data_dir)
    config.stationID = STATION
    config.deviceID = "rtsp://192.0.2.1:554/stream"
    config.fps = FPS
    config.width, config.height = 1280, 720
    config.latitude, config.longitude, config.elevation = 45.0, 15.0, 100.0
    config.config_file_name = os.path.join(str(data_dir), ".config")
    for key, value in kwargs.items():
        setattr(config, key, value)

    return config


def makeStation(tmp_path, scenario="clear", n_ff=None, n_backups=None, running=True, log_extra=()):
    """ Build a fake station in tmp_path.

    Arguments:
        tmp_path: [Path] The folder.

    Keyword arguments:
        scenario: [str] Stars of the last FF files: 'clear' (as many as the night's best, all over the image),
            'cloudy' (a few), 'hazy' (half of the best) or 'corner' (many, but in one corner of the image).
        n_ff: [int] Number of FF files. By default as many as one hour of capture gives, minus 5 lost ones.
        n_backups: [int] Number of detection backups (the first FF files). By default all FF files but the last 3.
        running: [bool] Write a lock file and a /proc entry of a running capture.
        log_extra: [list] More (time, level, module, message) lines at the end of the log.

    Return:
        (config, paths): [tuple] The config and a dict of the paths (data, night, proc, lock).
    """

    data_dir = tmp_path/"RMS_data"
    night_dir = data_dir/"CapturedFiles"/NIGHT_NAME
    log_dir = data_dir/"logs"
    os.makedirs(str(night_dir))
    os.makedirs(str(log_dir))

    config = _config(data_dir)
    rng = random.Random(42)

    # FF files every 256 frames since the start, five of them lost
    if n_ff is None:
        n_ff = int(3600/FF_PERIOD) - 5
    ff_names = []

    # Each FF file with its field sums, written when its 256 frames are complete
    for i in range(n_ff):
        dt = NIGHT_START + datetime.timedelta(seconds=30 + i*FF_PERIOD)
        name = _ffName(dt, i*256)
        _touch(str(night_dir/name), dt + datetime.timedelta(seconds=FF_PERIOD))
        _touch(str(night_dir/name.replace("FF_", "FS_").replace(".fits", "_fieldsum.bin")), dt)
        ff_names.append((dt, name))

    # Two fireball clips
    for dt, name in ff_names[10:12]:
        _touch(str(night_dir/name.replace("FF_", "FR_").replace(".fits", ".bin")), dt)

    # Detection backups: the night was clear, the last files follow the scenario
    if n_backups is None:
        n_backups = n_ff - 3
    for k, (dt, name) in enumerate(ff_names[:n_backups]):
        recent = k >= n_backups - 12
        n_stars, spread = 100 + rng.randint(-5, 5), True
        if recent and (scenario == "cloudy"):
            n_stars = 3
        elif recent and (scenario == "hazy"):
            n_stars = 45
        elif recent and (scenario == "corner"):
            spread = False

        star_list = _stars(n_stars, spread=spread, rng=rng, fwhm=2.0 + (k%5)*0.1, background=40.0 + k%3)
        star_list[0] = name
        meteors = [object()] if k in (5, 200) else []
        backup = BackupContainer([str(night_dir), name, None], [name, star_list, [str(m) for m in meteors], {}])
        path = night_dir/"rms_queue_bkup_{:d}_abcdefghi.pickle".format(k + 1)
        with open(str(path), "wb") as f:
            pickle.dump(backup, f)
        os.utime(str(path), (_ts(dt) + 15, _ts(dt) + 15))

    # The observation summary written at the capture start, and the processing status (not started)
    working = {"start_time": NIGHT_START.strftime("%Y-%m-%d %H:%M:%S") + "+00:00",
               "duration_from_start_of_observation": "36000.0", "stationID": STATION}
    with open(str(night_dir/"{:s}_observation_summary_working.json".format(NIGHT_NAME)), "w") as f:
        json.dump(working, f)

    # The station log of the run, and a log of another tool which must not be followed
    lines = [
        (NIGHT_START - datetime.timedelta(hours=3), "INFO", "StartCapture", "Program start"),
        (NIGHT_START - datetime.timedelta(hours=3), "INFO", "StartCapture", "Next start time: 2026-11-30 21:00:00.1 UTC"),
        (NIGHT_START - datetime.timedelta(hours=3), "INFO", "StartCapture",
         "Waiting 2:59:59.900000 to start recording for 10.000 hrs"),
        (NIGHT_START, "INFO", "StartCapture", "Freeing up disk space..."),
        (NIGHT_START, "INFO", "DeleteOldObservations", "Need 21.53 GB for next night"),
        (NIGHT_START, "INFO", "StartCapture", "Starting capture for 10.00 hours"),
        (NIGHT_START, "INFO", "StartCapture", "Data directory: /home/rms/RMS_data/CapturedFiles/" + NIGHT_NAME),
        (NIGHT_START, "INFO", "StartCapture", "Capturing in nighttime mode..."),
        (NIGHT_START + datetime.timedelta(minutes=5), "INFO", "UploadManager", "Starting upload of /x/a.tar.bz2"),
        (NIGHT_START + datetime.timedelta(minutes=6), "INFO", "UploadManager", "Upload successful!"),
        (NIGHT_START + datetime.timedelta(minutes=20), "ERROR", "BufferedCapture",
         "GST ERROR from src: gst-stream-error-quark: Internal data stream error. (1)"),
        (NIGHT_START + datetime.timedelta(minutes=21), "INFO", "BufferedCapture",
         "Video device reconnected successfully!"),
        (NOW - datetime.timedelta(seconds=40), "INFO", "BufferedCapture",
         "Buffer fill: 1.2%. Dropped frames: 0 (last 10 min), 13 this session"),
        (NOW - datetime.timedelta(seconds=20), "INFO", "Compression", "Compression time: 1.900 s"),
        (NOW - datetime.timedelta(seconds=20), "INFO", "Compression", "Saving time: 0.300 s"),
        (NOW - datetime.timedelta(seconds=10), "DEBUG", "RawFrameSave", "Frame saved: x.jpg"),
        (NOW - datetime.timedelta(seconds=5), "WARNING", "ExtractStars", "Too many candidate stars to process! 2/1"),
    ] + list(log_extra)

    log_path = log_dir/"log_{:s}_{:s}_001.log".format(STATION, (NIGHT_START - datetime.timedelta(hours=3))
                                                     .strftime("%Y%m%d_%H%M%S"))
    # Write the lines, then a traceback
    with open(str(log_path), "w") as f:
        for dt, level, module, msg in lines:
            f.write(_logLine(dt, level, module, msg))

        # A traceback of a crash in the middle of the night
        f.write(_logLine(NIGHT_START + datetime.timedelta(minutes=30), "ERROR", "Logger", "Uncaught exception"))
        f.write("Traceback (most recent call last):\n  File \"x.py\", line 1, in <module>\nValueError: boom\n")
        f.write(_logLine(NIGHT_START + datetime.timedelta(minutes=31), "INFO", "StartCapture", "Still going"))

    other = log_dir/"reprocess_log_{:s}_20261130_230000_001.log".format(STATION)
    with open(str(other), "w") as f:
        f.write(_logLine(NOW, "INFO", "Reprocess", "Making a flat..."))
    os.utime(str(other), (_ts(NOW) + 3600, _ts(NOW) + 3600))

    # Frame time files: one per block of 256 frames, with 3 frames lost in one block and 4 between two blocks
    times_dir = data_dir/"TimeFiles"
    t0 = _ts(NIGHT_START) + 30
    for b in range(6):
        block_start = t0 + 3000 + b*FF_PERIOD
        times = [block_start + i/FPS for i in range(256)]
        if b == 2:
            times = times[:100] + [t + 3/FPS for t in times[100:]]
        if b >= 4:
            times = [t + 4/FPS for t in times]
        dt = datetime.datetime(1970, 1, 1) + datetime.timedelta(seconds=times[0])
        sub = times_dir/dt.strftime("%Y/%Y%m%d-%j/%Y%m%d-%j_%H")
        os.makedirs(str(sub), exist_ok=True)
        ft = FTStruct()
        ft.timestamps = [(i, t) for i, t in enumerate(times)]
        name = "FT_{:s}_{:s}.bin".format(STATION, dt.strftime("%Y%m%d_%H%M%S"))
        FTfile.write(ft, str(sub), name)
        os.utime(str(sub/name), (times[-1] + 1, times[-1] + 1))

    # The upload queue
    with open(str(data_dir/config.upload_queue_file), "w") as f:
        f.write("/home/rms/RMS_data/ArchivedFiles/a.tar.bz2\n/home/rms/RMS_data/ArchivedFiles/b.tar.bz2\n")

    # The observation database with the last finalized night
    conn = sqlite3.connect(str(data_dir/ObservationSummary.OBSERVATION_DB_FILE_NAME))
    table, night_col = ObservationSummary.OBSERVATIONS_TABLE_NAME, ObservationSummary.NIGHT_DATA_DIR_COL
    conn.execute("CREATE TABLE {:s} ({:s} TEXT, total_fits TEXT, total_expected_fits TEXT, "
                 "detections_after_ml TEXT, traceback_count TEXT)".format(table, night_col))
    conn.execute("INSERT INTO {:s} VALUES ('{:s}_20261129_210300_000000', '3480', '3500', '12', '0')".format(
        table, STATION))
    conn.execute("INSERT INTO {:s} VALUES ('{:s}', NULL, NULL, NULL, NULL)".format(table, NIGHT_NAME))
    conn.commit()
    conn.close()

    # A running capture: the lock file with its PID and the process in a fake /proc
    proc_dir = tmp_path/"proc"
    lock_dir = tmp_path/"tmp"
    os.makedirs(str(proc_dir/"4242"))
    os.makedirs(str(lock_dir))
    with open(str(proc_dir/"loadavg"), "w") as f:
        f.write("0.52 0.40 0.31 1/123 4242\n")
    with open(str(proc_dir/"meminfo"), "w") as f:
        f.write("MemTotal:        3884404 kB\nMemFree:          100000 kB\nMemAvailable:    2097152 kB\n")
    with open(str(tmp_path/"thermal"), "w") as f:
        f.write("51234\n")

    # The capture process and its lock file
    if running:
        with open(str(proc_dir/"4242"/"cmdline"), "wb") as f:
            f.write(b"python\0-m\0RMS.StartCapture\0")
        with open(str(lock_dir/"rms_startcapture_{:s}.lock".format(STATION)), "w") as f:
            f.write("4242")

    paths = {'data': str(data_dir), 'night': str(night_dir), 'proc': str(proc_dir), 'lock': str(lock_dir),
             'log': str(log_path), 'thermal': str(tmp_path/"thermal")}

    return config, paths


def _chrony(cmd):
    """ A stand-in for the local time service commands: chrony synchronized, 0.3 ms fast. """

    if cmd[0] == "chronyc":
        return "Reference ID    : C0000201 (192.0.2.1)\nSystem time     : 0.000300000 seconds fast of NTP time\n" \
               "Leap status     : Normal\n"
    return None


def _monitor(config, paths, ping=True):
    """ A monitor of the fake station, which pings nothing and runs no command. """

    return live.StationMonitor(config, proc_dir=paths['proc'], lock_dir=paths['lock'], ping=lambda host: ping,
                               run=_chrony, thermal_path=paths['thermal'],
                               stations_dir=os.path.join(paths['proc'], "no_stations"))


def _render(config, paths, width=80, height=24, now=NOW, **kwargs):
    """ Refresh the monitor of the fake station once and render its screen as text. """

    monitor = _monitor(config, paths, **kwargs)
    snap = monitor.refresh(now=now, now_ts=_ts(now), force_slow=True)

    return monitor, snap, live.renderDetail(snap, width, height)



### The log ###

def test_log_follows_the_next_night_of_a_continuous_capture(tmp_path):
    """ A continuous capture moves on to the next night's directory without a restart ("New data directory"): the
        log gives the new directory. """

    new_name = "{:s}_20261201_210000_000000".format(STATION)
    extra = [(NOW - datetime.timedelta(minutes=1), "INFO", "StartCapture",
              "New data directory: /home/rms/RMS_data/CapturedFiles/{:s}".format(new_name))]
    config, paths = makeStation(tmp_path, log_extra=extra)
    tail = live.LogTail(os.path.join(paths['data'], "logs"), STATION)
    tail.update()

    assert tail.data_dir_name == new_name


def test_log_phase_events_and_counts(tmp_path):
    """ The log gives the phase, the capture window, the camera and upload events and the counts since the program
        start; the log of another tool in the same folder is not followed. """

    config, paths = makeStation(tmp_path)
    tail = live.LogTail(os.path.join(paths['data'], "logs"), STATION)
    tail.update()

    assert tail.path == paths['log']
    assert tail.phase == "capturing (night)"
    assert tail.capture_start == NIGHT_START
    assert tail.capture_hours == 10.0
    assert tail.data_dir_name == NIGHT_NAME
    assert tail.program_start == NIGHT_START - datetime.timedelta(hours=3)

    # One traceback, two errors, one warning; the traceback shows in the log panel with its last line
    assert tail.tracebacks == 1
    assert tail.errors == 2
    assert tail.warnings == 1
    assert any(msg == "Traceback: ValueError: boom" for _, _, _, msg in tail.lines)

    # Camera, upload, buffer, compression, disk need
    assert tail.camera_problems == 1
    assert tail.reconnects == 1
    assert not tail.camera_waiting
    assert tail.upload_ok == NIGHT_START + datetime.timedelta(minutes=6)
    assert tail.buffer_fill[3] == 13
    assert tail.compression == 1.9 and tail.saving == 0.3
    assert tail.need_gb == 21.53

    # The debug lines are not kept for the panel
    assert all(level != "DEBUG" for _, level, _, _ in tail.lines)


def test_log_reads_only_new_bytes_and_complete_lines(tmp_path):
    """ Each update reads only what was appended; an unfinished last line waits for its end. """

    config, paths = makeStation(tmp_path)
    tail = live.LogTail(os.path.join(paths['data'], "logs"), STATION)
    tail.update()
    offset = tail.offset
    assert offset == os.path.getsize(paths['log'])

    # Half a line: not handled yet
    line = _logLine(NOW, "INFO", "StartCapture", "Ending capture...")
    with open(paths['log'], "a") as f:
        f.write(line[:20])
    tail.update()
    assert tail.phase == "capturing (night)"

    # The rest of the line, and the detection at the end of the night
    with open(paths['log'], "a") as f:
        f.write(line[20:])
        f.write(_logLine(NOW, "INFO", "StartCapture", "Finishing up the detection, 12 files to process..."))
    tail.update()
    assert tail.phase == "finishing the detection"
    assert tail.phase_time == NOW

    # A new program start begins the counts again
    with open(paths['log'], "a") as f:
        f.write(_logLine(NOW, "INFO", "StartCapture", "Program start"))
    tail.update()
    assert tail.tracebacks == 0 and tail.errors == 0
    assert tail.phase == "starting"


def test_log_follows_a_new_log_file(tmp_path):
    """ At a log rollover the rest of the old file is read, then the new one. """

    config, paths = makeStation(tmp_path)
    tail = live.LogTail(os.path.join(paths['data'], "logs"), STATION)
    tail.update()

    # The end of the old file and a newer file
    with open(paths['log'], "a") as f:
        f.write(_logLine(NOW, "INFO", "StartCapture", "Ending capture..."))
    new_log = os.path.join(paths['data'], "logs", "log_{:s}_20261201_180000_002.log".format(STATION))
    with open(new_log, "w") as f:
        f.write(_logLine(NOW, "INFO", "StartCapture", "Detection finished!"))
    newer = os.path.getmtime(paths['log']) + 60
    os.utime(new_log, (newer, newer))

    tail.update()
    assert tail.path == new_log
    assert [msg for _, _, _, msg in tail.lines][-2:] == ["Ending capture...", "Detection finished!"]
    assert tail.phase == "collecting the results"


def test_log_start_after_a_rollover_reads_the_previous_log(tmp_path):
    """ When the log rolled over during the night, the screen starts with the previous log, where the capture
        started. """

    log_dir = tmp_path/"logs"
    os.makedirs(str(log_dir))
    old = log_dir/"log_{:s}_20261129_180000_001.log".format(STATION)
    new = log_dir/"log_{:s}_20261130_180000_002.log".format(STATION)
    with open(str(old), "w") as f:
        f.write(_logLine(NIGHT_START, "INFO", "StartCapture", "Starting capture for 10.00 hours"))
        f.write(_logLine(NIGHT_START, "INFO", "StartCapture", "Capturing in nighttime mode..."))
    with open(str(new), "w") as f:
        f.write(_logLine(NOW, "INFO", "DetectStarsAndMeteors",
                         "Running detection on file: " + _ffName(NOW - datetime.timedelta(seconds=20), 0)))
        f.write(_logLine(NOW, "INFO", "DetectStarsAndMeteors", "Detected stars: 50"))
    os.utime(str(old), (_ts(NOW) - 60, _ts(NOW) - 60))
    os.utime(str(new), (_ts(NOW), _ts(NOW)))

    tail = live.LogTail(str(log_dir), STATION)
    tail.update()
    assert tail.path == str(new)
    assert tail.phase == "capturing (night)"
    assert tail.capture_start == NIGHT_START
    assert tail.star_counts[-1] == (NOW - datetime.timedelta(seconds=20), 50)


def test_log_long_file_reads_only_its_end(tmp_path):
    """ When the screen starts on a long log only its end is read, starting at a complete line. """

    log_dir = tmp_path/"logs"
    os.makedirs(str(log_dir))
    path = log_dir/"log_{:s}_20261130_180000_001.log".format(STATION)
    with open(str(path), "w") as f:
        for i in range(2000):
            f.write(_logLine(NOW, "INFO", "StartCapture", "line {:d}".format(i)))

    tail = live.LogTail(str(log_dir), STATION, initial_max_bytes=1000)
    tail.update()
    msgs = [msg for _, _, _, msg in tail.lines]
    assert msgs[-1] == "line 1999"
    assert 0 < len(msgs) < 30
    assert all(msg.startswith("line ") for msg in msgs)


def test_log_waiting_phase_gives_the_next_start(tmp_path):
    """ While the station waits for the night, the next start comes from the log. """

    log_dir = tmp_path/"logs"
    os.makedirs(str(log_dir))
    with open(str(log_dir/"log_{:s}_20261130_120000_001.log".format(STATION)), "w") as f:
        f.write(_logLine(NOW, "INFO", "StartCapture", "Program start"))
        f.write(_logLine(NOW, "INFO", "StartCapture", "Waiting 1 day, 2:03:04.5 to start recording for 9.5 hrs"))

    tail = live.LogTail(str(log_dir), STATION)
    tail.update()
    assert tail.phase == "waiting for the capture"
    assert tail.next_start == NOW + datetime.timedelta(days=1, hours=2, minutes=3, seconds=4)



### The files of the night ###

def test_night_files_counts_and_young_files(tmp_path):
    """ FF files, fireball clips and backups are counted; a file younger than a few seconds waits for the next
        refresh, and a half-written backup is read once it is complete. """

    config, paths = makeStation(tmp_path, n_ff=20, n_backups=10)
    night = live.NightFiles(paths['night'])
    night.update(now_ts=_ts(NOW))
    assert len(night.ff_times) == 20
    assert len(night.fr_names) == 2
    assert len(night.results) == 10
    assert sum(res['meteors'] for res in night.results.values()) == 1

    # A new FF file which is still being written, and a half-written backup
    name = _ffName(NOW, 99999)
    _touch(os.path.join(paths['night'], name), NOW)
    half = os.path.join(paths['night'], "rms_queue_bkup_99_abcdefghi.pickle")
    backup = BackupContainer([paths['night'], name, None], [name, _stars(50), [], {}])
    data = pickle.dumps(backup)
    _touch(half, NOW - datetime.timedelta(seconds=10), data[:len(data)//2])

    night.update(now_ts=_ts(NOW) + 1)
    assert len(night.ff_times) == 20
    assert name not in night.results

    # Later both are complete
    _touch(half, NOW - datetime.timedelta(seconds=10), data)
    night.update(now_ts=_ts(NOW) + 10)
    assert len(night.ff_times) == 21
    assert night.results[name]['stars'] == 50


def test_backup_values(tmp_path):
    """ A backup gives the star count, the median FWHM and background, and the meteor count. """

    path = str(tmp_path/"rms_queue_bkup_1_abcdefghi.pickle")
    star_list = _stars(5, fwhm=3.0, background=55.0)
    with open(path, "wb") as f:
        pickle.dump(BackupContainer(["d", "FF_x.fits", None], ["FF_x.fits", star_list, ["m1", "m2"], {}]), f)

    result = live.readBackupFile(path)
    assert result['ff_name'] == "FF_x.fits"
    assert result['stars'] == 5
    assert result['fwhm'] == 3.0
    assert result['background'] == 55.0
    assert result['meteors'] == 2

    # An image without stars
    with open(path, "wb") as f:
        pickle.dump(BackupContainer(["d", "FF_y.fits", None], ["FF_y.fits", [[], [], [], [], [], [], [], [], []],
                                                                []]), f)
    result = live.readBackupFile(path)
    assert result['stars'] == 0 and result['fwhm'] is None



### Dropped frames ###

def test_frame_times_count_dropped_frames(tmp_path):
    """ The frame time files give the frames lost inside a block and between two blocks. """

    config, paths = makeStation(tmp_path)
    ft = live.FrameTimes(os.path.join(paths['data'], "TimeFiles"), STATION, FPS)
    ft.update(NIGHT_START, NOW, now_ts=_ts(NOW))
    summary = ft.summary(_ts(NIGHT_START), _ts(NOW))

    assert summary['blocks'] == 6
    assert summary['dropped'] == 3 + 4

    # Only the recent blocks count in the last 10 minutes
    recent = ft.summary(_ts(NIGHT_START), _ts(NIGHT_START) + 30 + 3000 + 5*FF_PERIOD + 5)
    assert recent['recent'] == 7



### Sky conditions ###

@pytest.mark.parametrize("scenario, verdict", [("clear", "clear"), ("cloudy", "cloudy"), ("hazy", "hazy or partly cloudy"),
                                               ("corner", "hazy or partly cloudy")])
def test_sky_verdict(tmp_path, scenario, verdict):
    """ The verdict from the stars of the last FF files: clear with as many stars as the night's best spread over the
        image, cloudy below ff_min_stars, hazy or partly cloudy with fewer stars or stars in one part of the image. """

    config, paths = makeStation(tmp_path, scenario=scenario)
    monitor, snap, lines = _render(config, paths)
    sky = snap['sky']

    assert sky['verdict'] == verdict
    assert sky['source'] == "detection"
    assert len(sky['recent']) == live.RECENT_FF_COUNT
    assert sky['clear_min'] == pytest.approx(max(30, 0.6*sky['best']))
    if scenario != "cloudy":
        assert 2.0 <= sky['fwhm'] <= 2.4
        assert 40 <= sky['background'] <= 42

    text = "\n".join(lines)
    assert verdict.upper() in text
    assert "cloudy < 10 stars" in text

    # Why it is not clear
    causes = {"clear": None, "cloudy": "the meteor search is skipped on these FF files",
              "hazy": "fewer stars than the clear threshold", "corner": "stars only in a part of the image"}
    assert sky['cause'] == causes[scenario]


def test_sky_twilight_is_no_data(tmp_path):
    """ In twilight the few stars of a bright sky give no verdict, with the reason; a clear twilight sky stays clear. """

    config, paths = makeStation(tmp_path, scenario="cloudy")

    # The fake station at 45 N, 15 E is in the night at 22:00 UTC; 90 deg further west it is in twilight
    assert live.sunAltitude(config, NOW) < -30
    config.longitude = 15.0 - 90
    assert -12 < live.sunAltitude(config, NOW) < -5

    # The few stars of the last FF files in twilight
    monitor, snap, lines = _render(config, paths)
    assert snap['sky']['verdict'] == "no data"
    assert snap['sky']['reason'].startswith("twilight (Sun at ")

    config, paths = makeStation(tmp_path/"b", scenario="clear")
    config.longitude = 15.0 - 15*6
    monitor, snap, lines = _render(config, paths)
    assert snap['sky']['verdict'] == "clear"


def test_sky_no_data(tmp_path):
    """ Without detection results, or with results older than a quarter of an hour, the sky is unknown. """

    config, paths = makeStation(tmp_path, n_backups=0)
    monitor, snap, lines = _render(config, paths)
    assert snap['sky']['verdict'] == "no data"

    # The log has star counts, but they are old
    later = NOW + datetime.timedelta(hours=2)
    config, paths = makeStation(tmp_path/"b")
    monitor, snap, lines = _render(config, paths, now=later)
    assert snap['sky']['verdict'] == "no data"
    assert "· NO DATA    no image detected in the last 15 min" in "\n".join(lines)

    # Detection at the end of the night
    config, paths = makeStation(tmp_path/"c", n_backups=0)
    config.postprocess_at_end = True
    monitor, snap, lines = _render(config, paths)
    assert "postprocess_at_end" in snap['sky']['reason']


def test_sky_from_the_log_without_backups(tmp_path):
    """ Without backups the star counts of the log still give a verdict (without FWHM and background). """

    extra = []
    for i in range(12):
        dt = NOW - datetime.timedelta(seconds=10*(12 - i))
        extra.append((dt, "INFO", "DetectStarsAndMeteors",
                      "Running detection on file: " + _ffName(dt - datetime.timedelta(seconds=15), i*256)))
        extra.append((dt, "INFO", "DetectStarsAndMeteors", "Detected stars: {:d}".format(4)))
    config, paths = makeStation(tmp_path, n_backups=0, log_extra=extra)
    monitor, snap, lines = _render(config, paths)
    assert snap['sky']['source'] == "log"
    assert snap['sky']['verdict'] == "cloudy"
    assert snap['sky']['fwhm'] is None


def test_sky_from_the_log_uses_the_image_times(tmp_path):
    """ The star counts of the log are kept with the times of their images: images of the night detected late
        (e.g. at the end of the night) are not taken as the sky of now, and a count whose image isn't known is
        not kept. """

    extra = []
    for i in range(12):
        dt = NOW - datetime.timedelta(seconds=10*(12 - i))
        extra.append((dt, "INFO", "DetectStarsAndMeteors",
                      "Running detection on file: " + _ffName(NIGHT_START + datetime.timedelta(seconds=10*i), i*256)))
        extra.append((dt, "INFO", "DetectStarsAndMeteors", "Detected stars: 200"))
    extra.append((NOW, "INFO", "DetectStarsAndMeteors", "Detected stars: 300"))
    config, paths = makeStation(tmp_path, n_backups=0, log_extra=extra)
    monitor, snap, lines = _render(config, paths)

    assert snap['log'].star_counts[-1] == (NIGHT_START + datetime.timedelta(seconds=110), 200)
    assert len(snap['log'].star_counts) == 12
    assert snap['sky']['verdict'] == "no data"
    assert snap['sky']['source'] == "log"


def test_log_star_counts_of_parallel_detections_are_never_later(tmp_path):
    """ Several detections in parallel may finish out of order: a count then gets the time of the oldest file
        without a count, never a time later than its own image's. """

    t_a = NIGHT_START + datetime.timedelta(minutes=30)
    t_b = t_a + datetime.timedelta(seconds=10)
    extra = [(NOW - datetime.timedelta(seconds=30), "INFO", "DetectStarsAndMeteors",
              "Running detection on file: " + _ffName(t_a, 0)),
             (NOW - datetime.timedelta(seconds=29), "INFO", "DetectStarsAndMeteors",
              "Running detection on file: " + _ffName(t_b, 256)),
             # B finishes first
             (NOW - datetime.timedelta(seconds=20), "INFO", "DetectStarsAndMeteors", "Detected stars: 7"),
             (NOW - datetime.timedelta(seconds=10), "INFO", "DetectStarsAndMeteors", "Detected stars: 9")]
    config, paths = makeStation(tmp_path, n_backups=0, log_extra=extra)
    tail = live.LogTail(os.path.join(paths['data'], "logs"), STATION)
    tail.update()

    # B's count (7) got A's time, which is earlier than B's image; A's count got B's time, A's image is earlier
    #   still, so the latest time kept is never later than the latest image detected
    assert list(tail.star_counts)[-2:] == [(t_a, 7), (t_b, 9)]
    assert max(t for t, _ in tail.star_counts) <= t_b


def test_continuous_capture_switches_to_day_while_processing(tmp_path):
    """ A continuous capture switches the camera to the day while it still processes the night: the capture is
        then a daytime capture (no FF files expected). """

    extra = [(NOW - datetime.timedelta(minutes=3), "INFO", "StartCapture", "Ending capture..."),
             (NOW - datetime.timedelta(minutes=2), "INFO", "BufferedCapture",
              "Night->Day transition detected, resetting counters and media backend"),
             (NOW - datetime.timedelta(minutes=1), "INFO", "StartCapture", "Collecting results...")]
    extra = [(NOW - datetime.timedelta(minutes=4), "INFO", "StartCapture",
              "New data directory: /home/rms/RMS_data/CapturedFiles/{:s}_20261201_060000_000000".format(STATION))] \
        + extra
    config, paths = makeStation(tmp_path, log_extra=extra)
    tail = live.LogTail(os.path.join(paths['data'], "logs"), STATION)
    tail.update()
    assert tail.capture_active
    assert tail.capture_phase == "capturing (day, no FF files)"

    # And back to the night
    config, paths = makeStation(tmp_path/"night", log_extra=extra + [
        (NOW, "INFO", "BufferedCapture", "Day->Night transition detected, resetting counters and media backend")])
    tail = live.LogTail(os.path.join(paths['data'], "logs"), STATION)
    tail.update()
    assert tail.capture_phase == "capturing (night)"


def test_sparkline():
    """ The sparkline scales from zero to the largest value; a longer series is binned into the width (the median of
        each bin), so the whole night fits. """

    assert live.sparkline([0, 50, 100], 10, unicode_ok=False) == "_=#"
    assert live.sparkline([0]*50 + [100]*50, 4, unicode_ok=False) == "__##"
    assert len(live.sparkline(list(range(1000)), 70)) == 70
    assert live.sparkline([], 5) == ""
    assert live.sparkline([0, 0], 5, unicode_ok=False) == "__"


def test_times_with_a_date_when_old():
    """ A time more than 20 hours ago shows its date. """

    assert live._hhmm(NOW - datetime.timedelta(hours=2), NOW) == "20:00"
    assert live._hhmm(NOW - datetime.timedelta(hours=30), NOW) == "11-29 16:00"
    assert live._hhmm(None, NOW) == "?"



### Process, system, time sync, upload ###

def test_capture_pid_from_lock_file_and_process_list(tmp_path):
    """ The capture runs if the PID of its lock file is a capture; a stale lock file falls back to the process
        list, where only a capture of this station counts on a multi-camera station. """

    config, paths = makeStation(tmp_path)
    assert live.findCapturePid(STATION, proc_dir=paths['proc'], lock_dir=paths['lock']) == (4242, "lock file")

    # The PID of the lock file is gone: two captures of other cameras and one of this one in the process list
    os.rename(os.path.join(paths['proc'], "4242"), os.path.join(paths['proc'], "4243"))
    for pid, station in ((5000, "XX0002"), (5001, STATION)):
        os.makedirs(os.path.join(paths['proc'], str(pid)))
        with open(os.path.join(paths['proc'], str(pid), "cmdline"), "wb") as f:
            f.write("python\0-m\0RMS.StartCapture\0-c\0/home/rms/source/Stations/{:s}/.config\0"
                    .format(station).encode())
    assert live.findCapturePid(STATION, proc_dir=paths['proc'], lock_dir=paths['lock']) == (5001, "process list")
    assert live.findCapturePid("XX0003", proc_dir=paths['proc'], lock_dir=paths['lock']) == (None, None)


def test_capture_started_through_the_launcher_and_lone_captures(tmp_path):
    """ A capture started with the launcher (python -m RMS start) is recognised, from the lock file and from the
        process list; a lone capture which doesn't name the station counts only on a computer with one camera. """

    config, paths = makeStation(tmp_path)

    # The lock file's PID is a capture started through the launcher
    with open(os.path.join(paths['proc'], "4242", "cmdline"), "wb") as f:
        f.write(b"python3\0-m\0RMS\0start\0")
    assert live.findCapturePid(STATION, proc_dir=paths['proc'], lock_dir=paths['lock']) == (4242, "lock file")

    # Other processes are not captures
    assert not live.isCaptureCommand(b"python3\0-m\0RMS\0status\0--live\0")
    assert not live.isCaptureCommand(b"less\0StartCapture.log\0")
    assert live.isCaptureCommand(b"python\0/home/rms/source/RMS/RMS/StartCapture.py\0")

    # Without the lock file only one capture runs and it doesn't name a station
    os.remove(os.path.join(paths['lock'], "rms_startcapture_{:s}.lock".format(STATION)))
    assert live.findCapturePid(STATION, proc_dir=paths['proc'], lock_dir=paths['lock']) == (4242, "process list")

    # On a multi-camera station it may be another camera's: not running
    assert live.findCapturePid(STATION, proc_dir=paths['proc'], lock_dir=paths['lock'],
                               single_camera=False) == (None, None)

    # A stopped camera of a multi-camera station, while another camera's capture names its own station
    with open(os.path.join(paths['proc'], "4242", "cmdline"), "wb") as f:
        f.write(b"python3\0-m\0RMS\0start\0-c\0/home/rms/source/Stations/XX0002/.config\0")
    assert live.findCapturePid(STATION, proc_dir=paths['proc'], lock_dir=paths['lock'],
                               single_camera=False) == (None, None)

    # A monitor on a station folder with several cameras
    stations = tmp_path/"Stations"
    for station in (STATION, "XX0002"):
        (stations/station).mkdir(parents=True)
        (stations/station/".config").write_text(u"")
    monitor = live.StationMonitor(config, proc_dir=paths['proc'], lock_dir=paths['lock'],
                                  stations_dir=str(stations))
    assert not monitor.single_camera


def test_capture_workers_count_as_one_capture(tmp_path):
    """ A capture forks its workers with the same command line: the process tree is one capture, so a lone capture
        found in the process list (without the lock file) is still recognised. """

    config, paths = makeStation(tmp_path)
    os.remove(os.path.join(paths['lock'], "rms_startcapture_{:s}.lock".format(STATION)))

    # The capture started through the launcher, its two workers and a worker of a worker
    for pid, ppid in ((4242, 1), (4300, 4242), (4301, 4242), (4400, 4300)):
        proc = os.path.join(paths['proc'], str(pid))
        if not os.path.isdir(proc):
            os.makedirs(proc)
        with open(os.path.join(proc, "cmdline"), "wb") as f:
            f.write(b"python3\0-m\0RMS\0start\0")
        with open(os.path.join(proc, "stat"), "wb") as f:
            f.write("{:d} (python3 x) S {:d} 1 1 0 -1".format(pid, ppid).encode())

    assert live.findCapturePid(STATION, proc_dir=paths['proc'], lock_dir=paths['lock']) == (4242, "process list")

    # Two separate captures without station names are not taken for this camera's
    with open(os.path.join(paths['proc'], "4300", "stat"), "wb") as f:
        f.write(b"4300 (python3) S 1 1 1 0 -1")
    assert live.findCapturePid(STATION, proc_dir=paths['proc'], lock_dir=paths['lock']) == (None, None)


def test_capture_records_while_the_previous_night_is_processed(tmp_path):
    """ A continuous capture without reboots opens the next night's directory and records on while it ends and
        processes the previous night: the capture stays active through that processing; a plain end of the
        capture, a reboot or waiting stop it. """

    split = [(NOW - datetime.timedelta(minutes=5), "INFO", "StartCapture",
              "New data directory: /home/rms/RMS_data/CapturedFiles/{:s}_20261201_210000_000000".format(STATION)),
             (NOW - datetime.timedelta(minutes=4), "INFO", "StartCapture", "Ending capture..."),
             (NOW - datetime.timedelta(minutes=3), "INFO", "StartCapture", "Collecting results...")]
    config, paths = makeStation(tmp_path, log_extra=split)
    tail = live.LogTail(os.path.join(paths['data'], "logs"), STATION)
    tail.update()
    assert tail.phase == "collecting the results"
    assert tail.capture_active
    assert tail.capture_phase == "capturing (night)"

    # The screen still watches the recording
    monitor = _monitor(config, paths)
    snap = monitor.refresh(now=NOW, now_ts=_ts(NOW), force_slow=True)
    values = live.screenValues(snap)
    assert values['capturing'] and values['night_capture']

    # Without the next night's directory the end of the capture stops it
    config, paths = makeStation(tmp_path/"plain", log_extra=split[1:])
    tail = live.LogTail(os.path.join(paths['data'], "logs"), STATION)
    tail.update()
    assert not tail.capture_active

    # A reboot stops it too
    config, paths = makeStation(tmp_path/"reboot", log_extra=split + [
        (NOW - datetime.timedelta(minutes=1), "INFO", "StartCapture", "Rebooting now!")])
    tail = live.LogTail(os.path.join(paths['data'], "logs"), STATION)
    tail.update()
    assert not tail.capture_active


def test_not_running_screen(tmp_path):
    """ Without a running capture the screen says so, with the last phase of the log. """

    config, paths = makeStation(tmp_path, running=False)
    monitor, snap, lines = _render(config, paths)
    assert snap['pid'] is None
    assert lines[1] == " ✖ NOT RUNNING  last in the log at 21:00: capturing at night"


def test_processing_state_in_the_header(tmp_path):
    """ The processing state of the night comes from its processing status record, and after the capture the
        header shows the next capture. """

    extra = [(NOW, "INFO", "StartCapture", "Ending capture..."),
             (NOW, "INFO", "Reprocess", "Archiving detections to /home/rms/RMS_data/ArchivedFiles/" + NIGHT_NAME)]
    config, paths = makeStation(tmp_path, log_extra=extra)
    status_path = os.path.join(paths['night'], config.processing_status_file)

    with open(status_path, "w") as f:
        json.dump({'archiving': "started"}, f)
    monitor = _monitor(config, paths)
    snap = monitor.refresh(now=NOW, now_ts=_ts(NOW), force_slow=True)
    lines = live.renderDetail(snap, 80, 24)
    assert lines[1].startswith(" · PROCESSING  archiving · for 0 s")
    assert "night processed" not in lines[1]

    # Archived: the record changed, it is read again
    with open(status_path, "w") as f:
        json.dump({'archiving': "completed", 'completed_utc': "2026-11-30T22:05:00"}, f)
    os.utime(status_path, (_ts(NOW) + 60, _ts(NOW) + 60))
    snap = monitor.refresh(now=NOW, now_ts=_ts(NOW))
    assert "archiving · for 0 s · night processed" in live.renderDetail(snap, 80, 24)[1]


def test_slow_probes_once_a_minute(tmp_path):
    """ The camera ping, the time sync and the database run once a minute, not on every refresh. """

    config, paths = makeStation(tmp_path)
    pings = []
    monitor = live.StationMonitor(config, proc_dir=paths['proc'], lock_dir=paths['lock'],
                                  ping=lambda host: pings.append(host) or True, run=_chrony,
                                  thermal_path=paths['thermal'])
    for i in range(5):
        monitor.refresh(now=NOW, now_ts=_ts(NOW) + i)
    assert pings == ["192.0.2.1"]

    # A minute later they run again
    monitor.slow_time -= live.SLOW_PROBE_INTERVAL
    monitor.refresh(now=NOW, now_ts=_ts(NOW) + 60)
    assert pings == ["192.0.2.1"]*2


def test_system_values_and_time_sync(tmp_path):
    """ Load, memory and temperature from /proc and /sys; time sync from chrony, else systemd. """

    config, paths = makeStation(tmp_path)
    system = live.systemLoad(proc_dir=paths['proc'], thermal_path=paths['thermal'])
    assert system['load'] == 0.52
    assert system['mem_avail_mb'] == 2048
    assert system['temp_c'] == pytest.approx(51.234)

    sync = live.readTimeSync(run=_chrony)
    assert sync == {'synced': True, 'source': "chrony", 'offset_ms': pytest.approx(0.3)}

    sync = live.readTimeSync(run=lambda cmd: "no\n" if cmd[0] == "timedatectl" else None)
    assert sync == {'synced': False, 'source': "systemd", 'offset_ms': None}

    assert live.readTimeSync(run=lambda cmd: None)['synced'] is None


def test_upload_queue(tmp_path):
    """ The upload queue counts its lines; a missing queue file is told apart from an empty one. """

    config, paths = makeStation(tmp_path)
    monitor = _monitor(config, paths)
    assert monitor.uploadQueue() == 2

    with open(os.path.join(paths['data'], config.upload_queue_file), "w") as f:
        f.write("\n")
    assert monitor.uploadQueue() == 0

    os.remove(os.path.join(paths['data'], config.upload_queue_file))
    assert monitor.uploadQueue() is None


def test_space_needed_is_the_capture_estimate():
    """ The disk space needed for a night is the estimate of the capture (guard of the shared function). """

    from RMS.DeleteOldObservations import nextNightSpaceNeeded

    config = Config()
    config.fps, config.width, config.height = 25.0, 1280, 720
    config.extra_space_gb, config.raw_video_save, config.save_frames, config.continuous_capture = 6, False, True, False

    expected = 36000*25.0/256*1280*720*4 + 6*1024**3 + 3*1024**3
    assert nextNightSpaceNeeded(config, 36000) == pytest.approx(expected)

    config.raw_video_save = True
    assert nextNightSpaceNeeded(config, 36000) == pytest.approx(expected + 36000*0.25*1024**2)



### Observation database ###

def test_observation_database_read_without_lock(tmp_path):
    """ The live screen reads the database as an immutable file: it takes no lock, so it reads even while a writer
        holds an exclusive lock, and it never creates the database. """

    config = _config(tmp_path)
    assert StationStatus.readObservationRecords(config, lock=False) == (None, None)
    assert not os.path.exists(os.path.join(str(tmp_path), ObservationSummary.OBSERVATION_DB_FILE_NAME))

    config, paths = makeStation(tmp_path/"s")
    writer = sqlite3.connect(os.path.join(paths['data'], ObservationSummary.OBSERVATION_DB_FILE_NAME))
    writer.execute("BEGIN EXCLUSIVE")

    last_night, unfinished = StationStatus.readObservationRecords(config, lock=False)
    assert last_night['total_fits'] == '3480'
    assert unfinished == NIGHT_NAME

    # The usual read waits for the lock and gives up
    assert StationStatus.readObservationRecords(config) == (None, None)

    writer.rollback()
    writer.close()



### Screens ###

def _checkFits(lines, width, height):
    """ The screen fits the terminal. """

    assert len(lines) <= height
    for line in lines:
        assert live.visibleLength(line) <= width, line


def _plain(lines):
    """ The lines of a screen as one text without the colour codes. """

    return "\n".join(live.ANSI_ESCAPE_RE.sub("", line) for line in lines)


def test_capturing_screen(tmp_path):
    """ The screen of a capturing station: the title, the state, the sections with a mark on each line, in plain
        words, and fits 80x24. """

    config, paths = makeStation(tmp_path)
    monitor, snap, lines = _render(config, paths)

    # The first refresh reads the newest backups only, the meteors of the older ones come on the next refresh
    assert "343 / 346 images done · 3 waiting · ≥ 1 meteor" in "\n".join(lines)
    snap = monitor.refresh(now=NOW, now_ts=_ts(NOW))
    lines = live.renderDetail(snap, 80, 24)
    _checkFits(lines, 80, 24)
    assert len(lines) == 24
    text = "\n".join(lines)

    # Title and state
    assert lines[0].startswith(" RMS  {:s}".format(STATION))
    assert lines[0].rstrip().endswith("2026-11-30 22:00:00 UTC   ? help  q quit")
    assert lines[1] == " ● CAPTURING  night · 1h00m so far · 9h00m left (21:00 → 07:00 UTC) · PID 4242"

    # Sky
    assert lines[2].startswith("── SKY ── last 10 images ──")
    assert lines[3].startswith(" ● CLEAR      99 stars per image · 100 % of the image covered · FWHM 2.2 px")
    assert lines[4].startswith("   Tonight    ") and lines[4].endswith("21:00 → 21:58")
    assert lines[5] == "   Thresholds clear ≥ 63 stars and ≥ 75 % covered · cloudy < 10 stars"

    # Pipeline: the frames dropped in the last 10 minutes give the capture its mark, and their text is kept
    assert lines[6].startswith("── PIPELINE ──")
    assert lines[7] == " ▲ Capture    346 / 351 images · newest 37 s ago · 7 frames dropped, 7 in 10 min"
    assert lines[8].startswith(" ● Camera     ping OK · 1 error, 1 reconnect since start (21:20 GST ERROR")
    assert lines[9] == " ● Detection  343 / 346 images done · 3 waiting · 2 meteors · 2 fireball clips"
    assert lines[10] == " ● Upload     2 files queued · last upload OK 21:06"

    # System
    assert lines[11].startswith("── SYSTEM ──")
    assert lines[12] == " ● Disk       {:s} GB free (a night needs 21.1 GB)".format(live._gb(snap['disk_free_gb']))
    assert lines[13].startswith(" ● Computer   load 0.5 of ") and "2.0 GB memory free · CPU 51 °C" in lines[13]
    assert lines[14] == " ● Clock      synchronised (chrony, +0.3 ms)"
    assert lines[15] == " ● Last night 29 Nov: 3480 / 3500 images · 12 meteors · no crashes"

    # Log: the counts in the title, the crash as one line with its message, the lines in time order
    assert lines[16].startswith("── LOG ── ✖ since start 18:00: 1 crash · 2 errors · 1 warning ──")
    assert " 21:30 ✖ Uncaught exception: ValueError: boom" in lines
    assert lines[-1] == " 21:59 ▲ Too many candidate stars to process! 2/1"

    # No internal names on the screen
    for word in ("FF", "FR", "ML", "ff_min_stars", "postprocess"):
        assert not re.search(r"\b{:s}\b".format(word), "\n".join(lines[:16])), word

    # A full capture buffer shows with its mark
    monitor.log.handleLine(_logLine(NOW, "INFO", "BufferedCapture",
                                    "Buffer fill: 96.0%. Dropped frames: 5 (last 10 min), 18 this session"))
    assert "buffer 96 % full" in "\n".join(live.renderDetail(snap, 80, 24))
    assert text


def test_daytime_capture_screen(tmp_path):
    """ In the daytime capture of a continuous capture no images are expected; the newest saved raw frame shows
        that the capture runs. """

    extra = [(NOW - datetime.timedelta(minutes=1), "INFO", "StartCapture", "Capturing in daytime mode...")]
    config, paths = makeStation(tmp_path, log_extra=extra)
    frames = os.path.join(paths['data'], config.frame_dir, NOW.strftime("%Y/%Y%m%d-%j/%Y%m%d-%j_%H"))
    os.makedirs(frames)
    _touch(os.path.join(frames, "{:s}_20261130_215955_000_d.jpg".format(STATION)), NOW - datetime.timedelta(seconds=5))

    monitor, snap, lines = _render(config, paths)
    assert snap['ff_expected'] is None
    assert lines[1].startswith(" ● CAPTURING  daytime, no images saved · 60 s so far")
    assert " ▲ Capture    daytime · newest frame 5 s ago · 7 frames dropped, 7 in 10 min" in lines


def test_waiting_screen(tmp_path):
    """ While RMS waits for the night, the state is neutral and gives the next capture. """

    extra = [(NOW - datetime.timedelta(minutes=10), "INFO", "StartCapture", "Program start"),
             (NOW - datetime.timedelta(minutes=10), "INFO", "StartCapture",
              "Waiting 2:10:00 to start recording for 10.0 hrs")]
    config, paths = makeStation(tmp_path, log_extra=extra)
    monitor, snap, lines = _render(config, paths)

    assert lines[1] == " · WAITING  for the capture · for 10 min · next capture 00:00 UTC (in 2h00m)"
    values = live.screenValues(snap)
    assert live.lineMark("state", values) == live.MARK_INFO

    # The capture numbers are of the last capture (the frames dropped in the last minutes still give a check)
    assert live.lineMark("capture", dict(values, drops_recent=0)) == live.MARK_INFO


def test_sky_lines_in_plain_words(tmp_path):
    """ The sky section says why it is not clear, or why there is no verdict, in plain words. """

    for scenario, verdict, why in (("cloudy", " ✖ CLOUDY     3 stars per image",
                                    "too few stars: no meteor search on these images"),
                                   ("hazy", " ▲ HAZY OR PARTLY CLOUDY  45 stars per image",
                                    "fewer stars than usual tonight (haze or thin cloud)"),
                                   ("corner", " ▲ HAZY OR PARTLY CLOUDY  ", "stars only in part of the image")):
        config, paths = makeStation(tmp_path/scenario, scenario=scenario)
        monitor, snap, lines = _render(config, paths)
        assert lines[3].startswith(verdict)
        assert lines[4] == "   Why        " + why

    # Twilight: the Sun's altitude in the reason
    config, paths = makeStation(tmp_path/"twilight", scenario="cloudy")
    config.longitude = 15.0 - 90
    monitor, snap, lines = _render(config, paths)
    assert re.match(r"^ · NO DATA    twilight, Sun at −\d+°: too bright to judge the clouds$", lines[3])

    # The detection at the end of the night
    config, paths = makeStation(tmp_path/"end", n_backups=0)
    config.postprocess_at_end = True
    monitor, snap, lines = _render(config, paths)
    assert lines[3] == " · NO DATA    the detection runs at the end of the night"


def _baseValues():
    """ Screen values of a healthy capturing camera, for which no rule holds. """

    return {'running': True, 'phase': "capturing (night)", 'capturing': True, 'night_capture': True, 'sky': "clear",
            'images': 100, 'expected': 100, 'newest_age': 10.0, 'quiet_for': 10.0, 'late_limit': 180.0,
            'drops': 0, 'drops_recent': 0, 'buffer_fill': None, 'save_time': 2.0, 'block_time': 10.24,
            'camera_ip': "192.0.2.1", 'camera_ping': True, 'camera_waiting': False, 'camera_error_age': None,
            'postprocess_at_end': False, 'backlog_limit': 58.6, 'detect_waiting': 0, 'upload_enabled': True, 'upload_queue': 0,
            'upload_failed': False, 'disk_free': 500.0, 'need': 20.0, 'load': 0.5, 'cores': 4,
            'mem_avail': 2000.0, 'mem_total': 4000.0, 'temp': 50.0, 'clock_synced': True, 'last_crashes': 0,
            'last_share': 1.0, 'tracebacks': 0, 'errors': 0, 'warnings': 0, 'logger_problems': 0}


# For each rule (its line and the start of its text): the values which make it hold, and the closest ones
#   which don't
RULE_CASES = {
    ("state", "RMS is not running"): ({'running': False}, {'running': None, 'capturing': False}),
    ("state", "stopped because the disk"): ({'phase': "STOPPED: disk full", 'capturing': False},
                                            {'phase': "freeing disk space", 'capturing': False}),
    ("state", "running, not capturing"): ({'capturing': False}, {'running': False, 'capturing': False}),
    ("sky", "hazy or partly cloudy"): ({'sky': "hazy or partly cloudy"}, {'sky': "clear"}),
    ("sky", "cloudy"): ({'sky': "cloudy"}, {'sky': "clear"}),
    ("sky", "no data"): ({'sky': "no data"}, {'sky': "clear"}),
    ("capture", "no new image"): ({'quiet_for': 181.0}, {'quiet_for': 179.0}),
    ("capture", "fewer than 90 % of the expected images"): ({'images': 89}, {'images': 90}),
    ("capture", "frames dropped"): ({'drops': 5, 'drops_recent': 1}, {'drops': 5, 'drops_recent': 0}),
    ("capture", "the capture buffer"): ({'buffer_fill': 60.0}, {'buffer_fill': None}),
    ("capture", "saving an image"): ({'save_time': 10.5}, {'save_time': 10.0}),
    ("capture", "not capturing now"): ({'capturing': False, 'night_capture': False}, {}),
    ("camera", "the IP camera"): ({'camera_ping': False}, {'camera_ping': None}),
    ("camera", "waiting for the camera"): ({'camera_waiting': True}, {}),
    ("camera", "camera errors"): ({'camera_error_age': 599.0}, {'camera_error_age': 601.0}),
    ("detection", "more than 10 min of images"): ({'detect_waiting': 59}, {'detect_waiting': 58}),
    ("detection", "the detection runs at the end"): ({'postprocess_at_end': True}, {}),
    ("upload", "the last upload failed"): ({'upload_failed': True}, {}),
    ("upload", "more than 10 files"): ({'upload_queue': 11}, {'upload_queue': 10}),
    ("upload", "the upload is turned off"): ({'upload_enabled': False}, {}),
    ("disk", "less free space than a night"): ({'disk_free': 19.0}, {'disk_free': 21.0}),
    ("disk", "less free space than two nights"): ({'disk_free': 39.0}, {'disk_free': 41.0}),
    ("computer", "load above"): ({'load': 4.1}, {'load': 4.0}),
    ("computer", "less than 10 % of the memory"): ({'mem_avail': 399.0}, {'mem_avail': 401.0}),
    ("computer", "CPU at"): ({'temp': 75.0}, {'temp': 74.9}),
    ("clock", "the clock is not"): ({'clock_synced': False}, {'clock_synced': None}),
    ("last_night", "crashes in the last night"): ({'last_crashes': 1}, {'last_crashes': None}),
    ("last_night", "fewer than 90 %"): ({'last_share': 0.89}, {'last_share': 0.9}),
    ("log", "a crash"): ({'tracebacks': 1}, {'warnings': 5}),
    ("log", "errors since"): ({'errors': 1}, {'warnings': 5}),
    ("log", "log records lost"): ({'logger_problems': 1}, {}),
}


def test_mark_rules_each_way():
    """ Every rule of the marks holds with its values and not with the closest values which should not trigger it;
        a healthy camera gets no mark but fine. """

    base = _baseValues()
    lines = sorted(set(line for line, _, _, _ in live.MARK_RULES))
    assert all(live.lineMark(line, base) == live.MARK_OK for line in lines)

    for line, mark, text, test in live.MARK_RULES:
        cases = [case for key, case in RULE_CASES.items() if (key[0] == line) and text.startswith(key[1])]
        assert len(cases) == 1, text
        holds, not_holds = cases[0]

        values = dict(base, **holds)
        assert test(values), text
        assert live.MARK_ORDER.index(live.lineMark(line, values)) >= live.MARK_ORDER.index(mark), text

        values = dict(base, **not_holds)
        assert not test(values), text

    # A problem wins over a check on the same line
    assert live.lineMark("disk", dict(base, disk_free=10.0)) == live.MARK_PROBLEM
    assert live.lineMark("disk", dict(base, disk_free=30.0)) == live.MARK_CHECK


def test_screen_values_of_the_fake_station(tmp_path):
    """ The values of the rules come from the screen values; the fake capture's marks. """

    config, paths = makeStation(tmp_path)
    monitor, snap, lines = _render(config, paths)
    values = live.screenValues(snap)

    assert set(values) == set(_baseValues())
    assert values['night_capture'] and (values['images'] == 346) and (values['expected'] == 351)
    assert values['newest_age'] == pytest.approx(37, abs=1)
    assert values['camera_error_age'] == 40*60
    assert live.lineMark("capture", values) == live.MARK_CHECK
    assert live.lineMark("log", values) == live.MARK_PROBLEM

    # The capture stops writing images: a problem after 3 minutes
    later = NOW + datetime.timedelta(minutes=3)
    snap = monitor.refresh(now=later, now_ts=_ts(later))
    assert live.lineMark("capture", live.screenValues(snap)) == live.MARK_PROBLEM


def test_log_lines_in_time_order_with_the_crash_joined(tmp_path):
    """ The log panel shows its lines in time order (the fake log has a crash written after later lines), a
        traceback joined to the message logged with it, and a traceback alone as a crash. """

    config, paths = makeStation(tmp_path)
    tail = live.LogTail(os.path.join(paths['data'], "logs"), STATION)
    tail.update()

    entries = live.logEntries(tail)
    times = [entry[0] for entry in entries]
    assert times == sorted(times)
    crashes = [entry for entry in entries if entry[3]]
    assert crashes == [(NIGHT_START + datetime.timedelta(minutes=30), "ERROR",
                        "Uncaught exception: ValueError: boom", True)]

    # A traceback without a message at its time
    tail.handleLine(_logLine(NOW, "INFO", "StartCapture", "Next"))
    tail.handleLine("Traceback (most recent call last):")
    tail.handleLine("KeyError: 'x'")
    tail.handleLine(_logLine(NOW + datetime.timedelta(seconds=1), "INFO", "StartCapture", "After"))
    entries = live.logEntries(tail)
    assert entries[-2] == (NOW, "ERROR", "Next: KeyError: 'x'", True)

    tail.handleLine("Traceback (most recent call last):")
    tail.handleLine("OSError: y")
    tail.handleLine(_logLine(NOW + datetime.timedelta(seconds=2), "INFO", "StartCapture", "Last"))
    assert live.logEntries(tail)[-2][2:] == ("After: OSError: y", True)


def test_screen_sizes_colours_and_ascii(tmp_path):
    """ The camera screen, the overview and every help page fit a small, the standard and a wide terminal, with
        and without colours and Unicode; the colours are closed at the end of every cut line; without Unicode only
        ASCII is shown, with the ASCII marks. """

    config, paths = makeStation(tmp_path, scenario="cloudy")
    monitor = _monitor(config, paths, ping=False)
    snap = monitor.refresh(now=NOW, now_ts=_ts(NOW), force_slow=True)

    # Every size, with and without colours and Unicode
    for width, height in ((60, 12), (80, 24), (132, 50)):
        for colour in (False, True):
            for unicode_ok in (False, True):
                paint = live.Painter(colour=colour, unicode_ok=unicode_ok)
                screens = [live.renderDetail(snap, width, height, paint),
                           live.renderOverview([snap, snap], width, height, paint)]
                pages = live.renderHelp([snap], 0, width, height, paint)[1]
                screens += [live.renderHelp([snap], 0, width, height, paint, page=p)[0] for p in range(pages)]
                screens += [live.renderHelp([snap, snap], None, width, height, paint)[0]]

                for lines in screens:
                    _checkFits(lines, width, height)
                    if colour:
                        assert all(live.ANSI_ESCAPE_RE.findall(line)[-1] == live.ANSI_RESET for line in lines
                                   if "\033[" in line)
                    else:
                        assert not any("\033[" in line for line in lines)
                    if not unicode_ok:
                        assert all(ord(c) < 128 for line in lines for c in line), "\n".join(lines)

    # The small screen keeps the title, the state and the sky first; the wide one shows more log lines
    small = live.renderDetail(snap, 60, 12)
    assert small[0].startswith(" RMS  XX0001")
    assert small[3].startswith(" ✖ CLOUDY")
    assert len(small) == 12
    wide = live.renderDetail(snap, 132, 50)
    assert "no answer to ping (192.0.2.1)" in "\n".join(wide)
    assert len([line for line in wide if re.match(r"^ \d\d:\d\d ", line)]) == len(live.logEntries(snap['log']))

    # The ASCII marks and rules
    ascii_lines = live.renderDetail(snap, 80, 24, live.Painter(colour=False, unicode_ok=False))
    assert ascii_lines[2].startswith("-- SKY -- last 10 images ---")
    assert ascii_lines[3].startswith(" x CLOUDY     3 stars per image | ")
    assert any(line.startswith(" x Camera     no answer to ping (192.0.2.1) | ") for line in ascii_lines)
    assert any(line.startswith(" * Detection  ") for line in ascii_lines)
    assert any(re.match(r"^ \d\d:\d\d ! Too many candidate stars", line) for line in ascii_lines)


def test_lines_without_values_are_hidden(tmp_path):
    """ No IP camera: no ping; no time service: no clock line; no last night: no line; the rows go to the log. """

    config, paths = makeStation(tmp_path)
    config.deviceID = 0
    monitor = live.StationMonitor(config, proc_dir=paths['proc'], lock_dir=paths['lock'], ping=lambda host: True,
                                  run=lambda cmd: None, thermal_path=paths['thermal'],
                                  stations_dir=os.path.join(paths['proc'], "no_stations"))
    snap = monitor.refresh(now=NOW, now_ts=_ts(NOW), force_slow=True)
    snap['slow']['last_night'] = None
    lines = live.renderDetail(snap, 80, 24)
    text = "\n".join(lines)

    assert "ping" not in text
    assert "Clock" not in text and "Last night" not in text
    assert " ● Camera     1 error, 1 reconnect since start (21:20 GST ERROR" in text
    assert len(lines) == 24
    assert len([line for line in lines if re.match(r"^ \d\d:\d\d ", line)]) == 9


def test_help_screen(tmp_path):
    """ The help screen fits 80x24 on each page and explains every line: the rules of every mark, the thresholds
        with their config names, where the values come from, and the keys. """

    config, paths = makeStation(tmp_path)
    monitor, snap, lines = _render(config, paths)

    first, pages = live.renderHelp([snap], 0, 80, 24)
    assert pages > 1
    assert first[0].startswith(" RMS  XX0001  help 1/{:d}".format(pages))
    assert first[-1] == " space: next page   any other key: back"

    texts = []
    for page in range(pages):
        lines = live.renderHelp([snap], 0, 80, 24, page=page)[0]
        _checkFits(lines, 80, 24)
        assert len(lines) == 24
        texts.append(" ".join(line.strip() for line in lines[1:-1] if not line.startswith("──")))
    assert live.renderHelp([snap], 0, 80, 24, page=pages - 1)[0][-1] == " any key: back"

    # The words of the help, the lines joined (a phrase may be wrapped)
    words = re.sub(r"\s+", " ", " ".join(texts))
    for _, _, text, _ in live.MARK_RULES:
        assert text in words, text
    for needed in ("ff_min_stars, 10 here", "clearChunks", "postprocess_at_end", "rms_queue_bkup_*.pickle",
                   "TimeFiles", "FILES_TO_UPLOAD.inf", "observation database", "? or h this help, q quit",
                   "1-9 a camera, 0 the overview", "● fine, ▲ have a look, ✖ needs attention, · for information",
                   "PID 4242 (from the lock file)", "log_XX0001_20261130_180000_001.log"):
        assert needed in words, needed

    # One page on a tall and wide terminal; the overview's help explains its columns
    assert live.renderHelp([snap], 0, 132, 80)[1] == 1
    overview = " ".join(live.renderHelp([snap, snap], None, 132, 80)[0])
    assert "Images saved/expected" in overview and "RMS  2 cameras  help" in overview


def test_overview_of_several_cameras(tmp_path):
    """ A multi-camera station shows one row per camera with the marks of its state and sky, and the warnings and
        errors of all cameras: a message logged by several cameras in the same minute once with all of them, and a
        camera's exact repeats once. """

    snaps = []
    for i, scenario in enumerate(("clear", "cloudy")):
        extra = [(NOW - datetime.timedelta(seconds=3), "WARNING", "ExtractStars",
                  "Too many candidate stars to process! 2/1")] if i == 0 else []
        config, paths = makeStation(tmp_path/str(i), scenario=scenario, running=(i == 0), log_extra=extra)
        snaps.append(_monitor(config, paths).refresh(now=NOW, now_ts=_ts(NOW), force_slow=True))
    snaps[1]['station_id'] = "XX0002"

    lines = live.renderOverview(snaps, 80, 24)
    _checkFits(lines, 80, 24)
    assert lines[0].startswith(" RMS  2 cameras")
    assert lines[0].rstrip().endswith("1–2 details  ? help  q quit")
    assert lines[1].split() == ["#", "Camera", "State", "Sky", "Images", "Newest", "Detect", "Upload", "Disk"]
    assert lines[2].startswith("  1 XX0001 ● capturing   ● clear 99 ")
    assert lines[3].startswith("  2 XX0002 ✖ not running ✖ cloudy 3 ")
    assert _overviewCell(lines[2], "Images") == "346/351"
    assert _overviewCell(lines[2], "Detect") == "3 wait"
    assert _overviewCell(lines[2], "Upload") == "2 queued"
    assert lines[4].startswith("── LOG ── recent warnings and errors ──")

    # Each message once, with both cameras
    log = lines[5:]
    assert log == [" 21:20 XX0001,XX0002 ✖ GST ERROR from src: gst-stream-error-quark: Internal dat…",
                   " 21:30 XX0001,XX0002 ✖ Uncaught exception: ValueError: boom",
                   " 21:59 XX0001,XX0002 ▲ Too many candidate stars to process! 2/1"]


def _detectionLog(n_detected):
    """ The log lines of the detection of the first FF files: stars of each, a meteor in two of them. """

    lines = []
    for i in range(n_detected):
        dt = NIGHT_START + datetime.timedelta(seconds=30 + i*FF_PERIOD + 15)
        lines.append((dt, "INFO", "DetectStarsAndMeteors",
                      "Running detection on file: " + _ffName(dt - datetime.timedelta(seconds=15), i*256)))
        lines.append((dt, "INFO", "DetectStarsAndMeteors", "Detected stars: 100"))
        if i in (5, 12):
            lines.append((dt, "INFO", "DetectStarsAndMeteors", "{:s} detected meteors: 1".format(_ffName(dt, i*256))))

    return lines


def _overviewCell(row, title):
    """ The value of a column of an overview row, by the widths of the overview columns. """

    start = 1
    for name, width, _ in live.OVERVIEW_COLUMNS:
        if name == title:
            return row[start:start + width].strip()
        start += width + 1

    raise KeyError(title)


def test_log_detection_counts_belong_to_one_night(tmp_path):
    """ A continuous capture logs several nights without a restart: the detection counts of the log start again
        with each night, and the counts of another night are never used for the night on the screen. """

    next_name = "{:s}_20261201_210000_000000".format(STATION)
    extra = _detectionLog(17) + [
        (NOW - datetime.timedelta(minutes=2), "INFO", "StartCapture",
         "New data directory: /home/rms/RMS_data/CapturedFiles/{:s}".format(next_name)),
        (NOW - datetime.timedelta(minutes=1), "INFO", "DetectStarsAndMeteors", "Detected stars: 50")]
    config, paths = makeStation(tmp_path, n_ff=20, n_backups=17, log_extra=extra)

    # Only the detection of the new night is counted
    tail = live.LogTail(os.path.join(paths['data'], "logs"), STATION)
    tail.update()
    assert tail.data_dir_name == next_name
    assert (tail.ff_detected, tail.meteors) == (1, 0)

    # The night on the screen is still the old one (the new directory doesn't exist here): with its backups
    #   removed, the counts of the new night in the log are not taken for it
    monitor = _monitor(config, paths)
    monitor.max_backups = 5
    monitor.refresh(now=NOW, now_ts=_ts(NOW), force_slow=True)
    for name in os.listdir(paths['night']):
        if name.startswith("rms_queue_bkup_"):
            os.remove(os.path.join(paths['night'], name))
    snap = monitor.refresh(now=NOW, now_ts=_ts(NOW))

    assert os.path.basename(snap['night'].night_dir) == NIGHT_NAME
    done, meteors, from_log, _ = live.detectionCounts(snap['night'], snap['log'])
    assert not from_log
    assert done == 5


def test_detection_counts_from_the_log_when_the_backups_are_removed(tmp_path):
    """ The screen read only a part of the backups when the capture removed them at the end of the processing: the
        FF files done and the meteors come from the log, not from the part read. """

    config, paths = makeStation(tmp_path, n_ff=20, n_backups=17, log_extra=_detectionLog(17))
    monitor = _monitor(config, paths)
    monitor.max_backups = 5
    snap = monitor.refresh(now=NOW, now_ts=_ts(NOW), force_slow=True)
    assert len(snap['night'].results) == 5
    assert live.detectionCounts(snap['night'], snap['log'])[0] == 17

    # The backups are removed
    for name in os.listdir(paths['night']):
        if name.startswith("rms_queue_bkup_"):
            os.remove(os.path.join(paths['night'], name))
    snap = monitor.refresh(now=NOW, now_ts=_ts(NOW))

    assert live.detectionCounts(snap['night'], snap['log']) == (17, 2, True, False)
    values = live.screenValues(snap)
    assert live.detectionText(snap, values, live.Painter(colour=False), 80).startswith(
        "17 / 20 images done (log) · 3 waiting · 2 meteors")


def test_overview_waiting_counts_every_backup(tmp_path):
    """ The overview counts the FF files waiting for the detection like the screen of the camera: by the backups
        present, also those not read yet. """

    config, paths = makeStation(tmp_path, n_ff=20, n_backups=17)
    monitor = _monitor(config, paths)
    monitor.max_backups = 5
    snap = monitor.refresh(now=NOW, now_ts=_ts(NOW), force_slow=True)
    assert len(snap['night'].results) == 5

    row = live.overviewRow(1, snap, live.Painter(colour=False))
    assert _overviewCell(row, "Detect") == "3 wait"


def test_station_configs(tmp_path):
    """ The cameras of a multi-camera station are the folders of ~/source/Stations with a .config. """

    for name in ("XX0002", "XX0001", "notes"):
        os.makedirs(str(tmp_path/name))
    for name in ("XX0002", "XX0001"):
        (tmp_path/name/".config").write_text("")

    assert live.stationConfigs(str(tmp_path)) == [str(tmp_path/"XX0001"/".config"),
                                                  str(tmp_path/"XX0002"/".config")]
    assert live.stationConfigs(str(tmp_path/"none")) == []


def test_fit_line_keeps_colours():
    """ A cut line keeps its colour codes and closes the colour. """

    paint = live.Painter(colour=True)
    line = paint("abcdef", 'red') + " ghijkl"
    cut = live.fitLine(line, 4)
    assert live.visibleLength(cut) == 4
    assert cut.startswith("\033[31mabcd") and cut.endswith(live.ANSI_RESET)
    assert live.fitLine("abc", 10) == "abc"

    # With an ellipsis at the cut
    assert live.fitLine("abcdefgh", 5, ellipsis="…") == "abcd…"



### Read only ###

def _treeState(root):
    """ Every file and folder under root with its size and modification time. """

    state = {}
    for dir_path, dir_names, file_names in os.walk(root):
        for name in dir_names + file_names:
            path = os.path.join(dir_path, name)
            st = os.stat(path)
            state[path] = (st.st_size, st.st_mtime_ns)

    return state


def test_screen_writes_and_locks_nothing(tmp_path, monkeypatch):
    """ Refreshing and drawing the screen opens no file for writing, takes no file lock, opens the database only
        read-only without locking, creates, renames or removes nothing, and leaves every file as it was. """

    config, paths = makeStation(tmp_path, scenario="corner")
    before = _treeState(str(tmp_path))

    calls = []

    # Opening a file for writing
    real_open = builtins.open

    def _open(file, mode="r", *args, **kwargs):
        if any(c in mode for c in "wax+"):
            calls.append(("open", file, mode))
        return real_open(file, mode, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", _open)

    # Changing the file system
    for name in ("remove", "unlink", "rename", "replace", "mkdir", "makedirs", "rmdir", "utime", "chmod"):
        real = getattr(os, name)

        def _record(*args, _name=name, _real=real, **kwargs):
            calls.append((_name, args))
            return _real(*args, **kwargs)

        monkeypatch.setattr(os, name, _record)

    # File locks
    monkeypatch.setattr(fcntl, "flock", lambda *args: calls.append(("flock", args)))
    monkeypatch.setattr(fcntl, "lockf", lambda *args: calls.append(("lockf", args)))

    # The database: only read-only and immutable (no lock) connections
    real_connect = sqlite3.connect
    uris = []

    def _connect(database, *args, **kwargs):
        uris.append(database)
        return real_connect(database, *args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", _connect)

    # Two refreshes and the screens
    monitor = _monitor(config, paths)
    for i in range(2):
        snap = monitor.refresh(now=NOW, now_ts=_ts(NOW) + i, force_slow=True)
        live.renderDetail(snap, 80, 24, live.Painter(colour=True))
        live.renderOverview([snap], 80, 24)

    assert calls == []
    assert uris and all(("mode=ro" in uri) and ("immutable=1" in uri) for uri in uris)
    assert _treeState(str(tmp_path)) == before



### Command line ###

def test_live_once_from_the_command_line(tmp_path):
    """ python -m RMS status --live --once prints one screen of the station of the given config. """

    config, paths = makeStation(tmp_path, running=False)

    # A config file of the fake station, from the template of the repository, without an IP camera
    with open(os.path.join(RMS_ROOT, ".config")) as f:
        text = f.read()
    text = text.replace("data_dir: ~/RMS_data", "data_dir: {:s}".format(paths['data']))
    text = text.replace("stationID: XX0001", "stationID: {:s}".format(STATION))
    text = re.sub(r"(?m)^device: .*$", "device: 0", text)
    config_path = str(tmp_path/".config")
    with open(config_path, "w") as f:
        f.write(text)
    with open(config_path) as f:
        written = f.read()
    assert "data_dir: {:s}".format(paths['data']) in written
    assert "device: 0\n" in written

    env = dict(os.environ)
    env.pop("SSH_AUTH_SOCK", None)
    env["PYTHONIOENCODING"] = "utf-8"
    result = subprocess.run([sys.executable, "-m", "RMS", "status", "-l", "--once", "-c", config_path,
                             "--no-colour"], cwd=RMS_ROOT, capture_output=True, text=True, timeout=300, env=env,
                            input="")
    assert result.returncode == 0, result.stderr
    assert "\n RMS  {:s} ".format(STATION) in result.stdout
    assert "── SKY" in result.stdout and "Capture" in result.stdout and "── LOG" in result.stdout
    assert "\033[" not in result.stdout
