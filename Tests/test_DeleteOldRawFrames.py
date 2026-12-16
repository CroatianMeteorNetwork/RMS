""" Tests of the deletion of old raw frames (RMS.DeleteOldObservations, issue #643).

    frame_days_to_keep used to count and delete only the processed frame files (timelapse, frames archive, frame
    times), so the raw frame directories which never went through the timelapse (it failed or is off, or
    frame_cleanup is none) stayed on the disk for good. The raw frame days older than frame_days_to_keep (at least
    the last two days kept) are now deleted too, but never the frames still needed for a frame request. All data are
    synthetic, in temporary directories.
"""

from __future__ import print_function, division, absolute_import

import os
import json
import logging
import datetime
import calendar

import pytest

import RMS.ConfigReader as cr
import RMS.FrameRequests as fr
import RMS.DeleteOldObservations as dob


STATION = "XX0001"

# Size of each fake frame in bytes
FRAME_BYTES = 1000

# The UTC clock of the cleanup, frozen so that the days cannot change during a test
NOW = datetime.datetime(2026, 12, 16, 8, 0, 0)


@pytest.fixture(autouse=True)
def frozenClock(monkeypatch):
    """ The cleanup reads the time from the frozen clock. """

    monkeypatch.setattr(dob, "RmsDateTime", type("FrozenClock", (object,), {"utcnow": staticmethod(lambda: NOW)}))


def makeConfig(tmp_path, frame_days_to_keep=4, frame_requests=False):
    """ Configuration with the data in a temporary directory. """

    config = cr.Config()
    config.data_dir = os.path.join(str(tmp_path), "RMS_data")
    config.stationID = STATION
    config.frame_days_to_keep = frame_days_to_keep
    config.frame_requests = frame_requests

    return config


def frameDir(config):
    """ Path to the frame directory. """

    return os.path.join(config.data_dir, config.frame_dir)


def symlinkOrSkip(target, link):
    """ Make a symbolic link, or skip the test where links cannot be made (e.g. Windows without the privilege). """

    try:
        os.symlink(target, link)
    except (OSError, NotImplementedError, AttributeError) as e:
        pytest.skip("Symbolic links cannot be made here: {}".format(e))


def writeRawDay(frame_dir, date, hours=(2, 3), n_frames=3, frame_bytes=FRAME_BYTES):
    """ Fake raw frames of one UTC day, in hour directories and with names as RMS.RawFrameSave makes them. The
        frames are sparse files, so large ones take no space on the disk.

    Arguments:
        frame_dir: [str] Path to the frame directory.
        date: [datetime] UTC midnight of the day.

    Keyword arguments:
        hours: [tuple] Hours of the day (offsets from date) with frames. (2, 3) by default.
        n_frames: [int] Number of frames in each hour. 3 by default.
        frame_bytes: [int] Size of each frame in bytes. FRAME_BYTES by default.
    """

    for hour in hours:
        t = date + datetime.timedelta(hours=hour)
        hour_dir = os.path.join(frame_dir, t.strftime("%Y/%Y%m%d-%j/%Y%m%d-%j_%H"))
        os.makedirs(hour_dir, exist_ok=True)

        for i in range(n_frames):
            name = "{:s}_{:s}{:02d}_000.jpg".format(STATION, t.strftime("%Y%m%d_%H00"), i)
            with open(os.path.join(hour_dir, name), "wb") as f:
                f.truncate(frame_bytes)


def writeProducts(frame_dir, date):
    """ The processed frame files of one day (timelapse, frame times, frames archive). """

    year_dir = os.path.join(frame_dir, date.strftime("%Y"))
    os.makedirs(year_dir, exist_ok=True)

    for suffix in ("_frames_timelapse.mp4", "_frametimes.json", "_frames.tar"):
        with open(os.path.join(year_dir, "{:s}_{:s}{:s}".format(STATION, date.strftime("%Y%m%d-%j"), suffix)),
                "wb") as f:
            f.write(b"\0")


def rawDays(frame_dir):
    """ The dates of the raw frame day directories left (YYYY/YYYYMMDD-DDD). """

    days = []
    for root, dirs, _ in os.walk(frame_dir):
        if os.path.dirname(root) == frame_dir:
            days += [datetime.datetime.strptime(name[:8], "%Y%m%d") for name in dirs
                if (len(name) == 12) and (name[8] == "-")]

    return sorted(days)


def today():
    """ Start of the UTC day of the frozen clock. """

    return datetime.datetime(NOW.year, NOW.month, NOW.day)


def test_never_processed_raw_frames_are_deleted(tmp_path, caplog):
    """ Six days of raw frames never made into a timelapse: only the last two days are left with
        frame_days_to_keep = 2, the processed files of the days kept, and the space freed is logged. """

    config = makeConfig(tmp_path, frame_days_to_keep=2)
    frame_dir = frameDir(config)
    t0 = today()

    # Six days of raw frames of 1 MiB up to today, and the processed files of the last three days
    days = [t0 - datetime.timedelta(days=k) for k in range(5, -1, -1)]
    for date in days:
        writeRawDay(frame_dir, date, frame_bytes=1024**2)
    for date in days[-3:]:
        writeProducts(frame_dir, date)

    with caplog.at_level(logging.INFO, logger="rmslogger"):
        dob.deleteOldDirs(config.data_dir, config)

    # The days which ended more than two days ago are deleted: today, yesterday and the day before are kept
    assert rawDays(frame_dir) == days[-3:]

    # The processed files are counted and deleted as before (two days kept)
    timelapses = [name for _, _, files in os.walk(frame_dir) for name in files if name.endswith(".mp4")]
    assert len(timelapses) == 2

    # The number of days and the space freed are logged (3 days of 2 hours of 3 frames of 1 MiB, 0.018 GB)
    messages = [r.getMessage() for r in caplog.records if "Purged raw frames" in r.getMessage()]
    assert messages == ["Purged raw frames of 3 days from FrameFiles (0.02 GB)"]


def test_at_least_two_days_kept(tmp_path):
    """ With frame_days_to_keep = 1 the raw frames of the last two days are still kept for the timelapse. """

    config = makeConfig(tmp_path, frame_days_to_keep=1)
    frame_dir = frameDir(config)
    t0 = today()

    days = [t0 - datetime.timedelta(days=k) for k in range(4, -1, -1)]
    for date in days:
        writeRawDay(frame_dir, date)

    dob.deleteOldDirs(config.data_dir, config)

    assert rawDays(frame_dir) == days[-3:]


def test_disabled_keeps_everything(tmp_path):
    """ frame_days_to_keep = 0 keeps all frame files, as before. """

    config = makeConfig(tmp_path, frame_days_to_keep=0)
    frame_dir = frameDir(config)
    t0 = today()

    days = [t0 - datetime.timedelta(days=k) for k in range(10, -1, -1)]
    for date in days:
        writeRawDay(frame_dir, date)
        writeProducts(frame_dir, date)

    dob.deleteOldDirs(config.data_dir, config)

    assert rawDays(frame_dir) == days


def test_whole_days_only(tmp_path):
    """ A day is deleted only when all of it is older than the days to keep. """

    frame_dir = os.path.join(str(tmp_path), "FramesFiles")
    for day in (10, 11, 12, 13):
        writeRawDay(frame_dir, datetime.datetime(2026, 12, day))

    # Two days before 14 Dec 12:00 is 12 Dec 12:00: 10 and 11 Dec have ended before it, 12 Dec has not
    n_deleted, gb_deleted = dob.deleteOldRawFrameDays(frame_dir, 2, now=datetime.datetime(2026, 12, 14, 12, 0, 0))

    assert n_deleted == 2
    assert rawDays(frame_dir) == [datetime.datetime(2026, 12, 12), datetime.datetime(2026, 12, 13)]

    # The size of 2 days of 2 hours of 3 frames
    assert abs(gb_deleted*1024**3 - 2*2*3*FRAME_BYTES) < 1e-3

    # Exactly at the end of a day it is deleted
    n_deleted, _ = dob.deleteOldRawFrameDays(frame_dir, 2, now=datetime.datetime(2026, 12, 15, 0, 0, 0))
    assert n_deleted == 1
    assert rawDays(frame_dir) == [datetime.datetime(2026, 12, 13)]


def test_other_entries_left_alone(tmp_path):
    """ Only the directories named as raw frame days are deleted, not the processed files or other directories. """

    frame_dir = os.path.join(str(tmp_path), "FramesFiles")
    old = datetime.datetime(2026, 11, 1)
    writeRawDay(frame_dir, old)
    writeProducts(frame_dir, old)

    others = [os.path.join(frame_dir, "2026", "notes"), os.path.join(frame_dir, "2026", "20261101"),
        os.path.join(frame_dir, "outbox")]
    for path in others:
        os.makedirs(path)

    n_deleted, _ = dob.deleteOldRawFrameDays(frame_dir, 2, now=datetime.datetime(2026, 12, 14))

    assert n_deleted == 1
    assert rawDays(frame_dir) == []
    assert all(os.path.isdir(path) for path in others)
    assert len([n for n in os.listdir(os.path.join(frame_dir, "2026")) if os.path.isfile(
        os.path.join(frame_dir, "2026", n))]) == 3


def test_keep_from_respected(tmp_path):
    """ The frames from keep_from on are never deleted: the day holding it and the later days are kept. """

    frame_dir = os.path.join(str(tmp_path), "FramesFiles")
    for day in range(1, 11):
        writeRawDay(frame_dir, datetime.datetime(2026, 12, day))

    dob.deleteOldRawFrameDays(frame_dir, 2, keep_from=datetime.datetime(2026, 12, 4, 3, 30),
        now=datetime.datetime(2026, 12, 11, 8, 0))

    assert rawDays(frame_dir) == [datetime.datetime(2026, 12, day) for day in range(4, 11)]


def writeWindow(config, t0, t1):
    """ A requested window (unix times) still waiting for its frames in the state of the frame requests. """

    state = fr.State(os.path.join(fr.requestsDir(config), fr.STATE_FILE))
    state.data["windows"]["{:d}_{:d}".format(int(t0), int(t1))] = {"start": t0, "end": t1, "status": "waiting"}
    state.save()


def unix(date):
    """ Unix time of a naive UTC datetime. """

    return calendar.timegm(date.timetuple())


def test_frame_request_window_keeps_frames(tmp_path):
    """ The raw frames of a requested window not packed yet (and all later ones) are kept by deleteOldDirs; a window
        stuck for longer than KEEP_QUEUED_S after its end no longer keeps them. """

    config = makeConfig(tmp_path, frame_days_to_keep=2, frame_requests=True)
    frame_dir = frameDir(config)
    t0 = today()

    days = [t0 - datetime.timedelta(days=k) for k in range(20, -1, -1)]
    for date in days:
        writeRawDay(frame_dir, date)

    # A window five days ago which still waits for its frames
    window_day = t0 - datetime.timedelta(days=5)
    writeWindow(config, unix(window_day) + 3*3600, unix(window_day) + 3*3600 + 120)

    dob.deleteOldDirs(config.data_dir, config)
    assert rawDays(frame_dir) == [date for date in days if date >= window_day]

    # The same window stuck for longer than KEEP_QUEUED_S: the frames are deleted down to the two days kept
    os.remove(os.path.join(fr.requestsDir(config), fr.STATE_FILE))
    stuck_day = t0 - datetime.timedelta(days=16)
    writeWindow(config, unix(stuck_day) + 3*3600, unix(stuck_day) + 3*3600 + 120)
    with open(os.path.join(fr.requestsDir(config), fr.STATE_FILE)) as f:
        assert len(json.load(f)["windows"]) == 1

    dob.deleteOldDirs(config.data_dir, config)
    assert rawDays(frame_dir) == days[-3:]


def test_only_rms_day_paths(tmp_path):
    """ Only the day directories exactly as RMS names them, in the directory of their year, are deleted; linked year
        directories are never entered. """

    frame_dir = os.path.join(str(tmp_path), "FramesFiles")
    old = datetime.datetime(2026, 11, 1)
    writeRawDay(frame_dir, old)

    # A wrong day of the year, a day in the wrong year directory, and a linked year with an old day in it
    others = [os.path.join(frame_dir, "2026", "20260101-999"), os.path.join(frame_dir, "2025", "20261102-306")]
    for path in others:
        os.makedirs(path)

    elsewhere = os.path.join(str(tmp_path), "elsewhere")
    os.makedirs(os.path.join(elsewhere, "20241101-306"))
    symlinkOrSkip(elsewhere, os.path.join(frame_dir, "2024"))

    n_deleted, _ = dob.deleteOldRawFrameDays(frame_dir, 2, now=datetime.datetime(2026, 12, 14))

    assert n_deleted == 1
    assert all(os.path.isdir(path) for path in others)
    assert os.path.isdir(os.path.join(elsewhere, "20241101-306"))


def test_failed_file_does_not_stop_the_day(tmp_path, monkeypatch):
    """ A frame which cannot be deleted (e.g. open on Windows) is skipped, the other frames of its day are deleted
        and counted; other files (not frames) and broken links stay, with their directory. """

    frame_dir = os.path.join(str(tmp_path), "FramesFiles")
    old = datetime.datetime(2026, 11, 1)
    writeRawDay(frame_dir, old)
    day_dir = os.path.join(frame_dir, "2026", "20261101-305")
    with open(os.path.join(day_dir, "XX0001_notes.txt"), "wb") as f:
        f.write(b"\0")

    remove = os.remove
    locked = os.path.join(day_dir, "20261101-305_02", "XX0001_20261101_020001_000.jpg")

    def lockedRemove(path):
        """ os.remove, but one frame is locked (PermissionError). """
        if os.path.abspath(path) == locked:
            raise PermissionError(path)
        remove(path)

    monkeypatch.setattr(dob.os, "remove", lockedRemove)
    n_deleted, gb_deleted = dob.deleteOldRawFrameDays(frame_dir, 2, now=datetime.datetime(2026, 12, 14))
    monkeypatch.setattr(dob.os, "remove", remove)

    assert n_deleted == 1
    assert abs(gb_deleted*1024**3 - 5*FRAME_BYTES) < 1e-3
    assert sorted(name for _, _, files in os.walk(frame_dir) for name in files) == [os.path.basename(locked),
        "XX0001_notes.txt"]

    # A broken link is never deleted (nor followed), the frames next to it are
    writeRawDay(frame_dir, old)
    symlinkOrSkip(os.path.join(str(tmp_path), "missing.jpg"), os.path.join(day_dir, "XX0001_20261101_050000_000.jpg"))
    n_deleted, _ = dob.deleteOldRawFrameDays(frame_dir, 2, now=datetime.datetime(2026, 12, 14))
    assert n_deleted == 1
    assert os.path.islink(os.path.join(day_dir, "XX0001_20261101_050000_000.jpg"))


def test_very_long_retention(tmp_path):
    """ A number of days to keep reaching back before the earliest date there is keeps everything and never raises
        (it used to only mean that all the frame files are kept). """

    frame_dir = os.path.join(str(tmp_path), "FramesFiles")
    writeRawDay(frame_dir, datetime.datetime(2026, 11, 1))

    assert dob.deleteOldRawFrameDays(frame_dir, 999999, now=NOW) == (0, 0.0)
    assert rawDays(frame_dir) == [datetime.datetime(2026, 11, 1)]


def test_unreadable_request_state_keeps_frames(tmp_path):
    """ With the frame requests on and a state file which cannot be read, the windows waiting are not known, so no
        raw frames are deleted; without the state file nothing waits. """

    config = makeConfig(tmp_path, frame_days_to_keep=2, frame_requests=True)
    frame_dir = frameDir(config)
    t0 = today()

    days = [t0 - datetime.timedelta(days=k) for k in range(6, -1, -1)]
    for date in days:
        writeRawDay(frame_dir, date)

    os.makedirs(fr.requestsDir(config))
    state_path = os.path.join(fr.requestsDir(config), fr.STATE_FILE)
    with open(state_path, "w") as f:
        f.write('{"windows": {"1_2": {"start": 1')

    dob.deleteOldDirs(config.data_dir, config)
    assert rawDays(frame_dir) == days

    os.remove(state_path)
    dob.deleteOldDirs(config.data_dir, config)
    assert rawDays(frame_dir) == days[-3:]


def test_junction_year_not_entered(tmp_path, monkeypatch):
    """ A year directory which is a Windows junction (simulated) is never entered. """

    frame_dir = os.path.join(str(tmp_path), "FramesFiles")
    writeRawDay(frame_dir, datetime.datetime(2025, 11, 1))
    writeRawDay(frame_dir, datetime.datetime(2026, 11, 1))

    junction = os.path.join(frame_dir, "2025")
    monkeypatch.setattr(os.path, "isjunction", lambda path: os.path.abspath(path) == junction, raising=False)

    n_deleted, _ = dob.deleteOldRawFrameDays(frame_dir, 2, now=datetime.datetime(2026, 12, 14))

    assert n_deleted == 1
    assert rawDays(frame_dir) == [datetime.datetime(2025, 11, 1)]


def test_nested_link_target_kept(tmp_path):
    """ A link inside an old day directory is neither entered nor deleted, what it leads to is left alone. """

    frame_dir = os.path.join(str(tmp_path), "FramesFiles")
    writeRawDay(frame_dir, datetime.datetime(2026, 11, 1))

    archive = os.path.join(str(tmp_path), "archive")
    os.makedirs(archive)
    with open(os.path.join(archive, "keep.jpg"), "wb") as f:
        f.write(b"\0")
    symlinkOrSkip(archive, os.path.join(frame_dir, "2026", "20261101-305", "20261101-305_04"))

    n_deleted, _ = dob.deleteOldRawFrameDays(frame_dir, 2, now=datetime.datetime(2026, 12, 14))

    assert n_deleted == 1
    assert os.path.isfile(os.path.join(archive, "keep.jpg"))
    assert [name for _, _, files in os.walk(frame_dir) for name in files] == []


def test_listing_failure_does_not_raise(tmp_path, monkeypatch):
    """ A directory which disappears or cannot be listed during the scan has no days, and any failure of the raw
        frame purge does not stop the rest of the cleanup. """

    frame_dir = os.path.join(str(tmp_path), "FramesFiles")
    writeRawDay(frame_dir, datetime.datetime(2026, 11, 1))

    listdir = os.listdir

    def failingListdir(path):
        """ os.listdir, but the 2026 year directory has disappeared (FileNotFoundError). """
        if os.path.basename(os.path.normpath(str(path))) == "2026":
            raise FileNotFoundError(path)
        return listdir(path)

    monkeypatch.setattr(dob.os, "listdir", failingListdir)
    assert dob.getRawFrameDays(frame_dir) == []
    monkeypatch.setattr(dob.os, "listdir", listdir)

    # A failing purge is logged, the old archives are still purged after it
    config = makeConfig(tmp_path, frame_days_to_keep=2)
    config.bz2_files_to_keep = 1
    archived_dir = os.path.join(config.data_dir, config.archived_dir)
    os.makedirs(archived_dir)
    for name in ("XX0001_20261101_010203_123456_detected.tar.bz2", "XX0001_20261102_010203_123456_detected.tar.bz2"):
        with open(os.path.join(archived_dir, name), "wb") as f:
            f.write(b"\0")

    def failingPurge(*args, **kwargs):
        """ The whole raw frame purge fails (OSError), the rest of the cleanup has to go on. """
        raise OSError("disappeared")

    monkeypatch.setattr(dob, "deleteOldRawFrameDays", failingPurge)
    dob.deleteOldDirs(config.data_dir, config)

    assert os.listdir(archived_dir) == ["XX0001_20261102_010203_123456_detected.tar.bz2"]


def test_shared_storage_not_purged(tmp_path):
    """ When the frames share their directory with the videos or the FT files (same day directory names), the whole
        days are not deleted, so no videos or FT files are lost. """

    config = makeConfig(tmp_path, frame_days_to_keep=2)
    config.video_dir = config.frame_dir
    config.video_days_to_keep = 0
    frame_dir = frameDir(config)
    writeRawDay(frame_dir, datetime.datetime(2026, 11, 1))

    dob.deleteOldDirs(config.data_dir, config)

    assert rawDays(frame_dir) == [datetime.datetime(2026, 11, 1)]


def test_other_station_frames_kept(tmp_path):
    """ In a frame directory shared by two stations, only the frames of this station are deleted; a day with the
        frames of the other station stays. """

    config = makeConfig(tmp_path, frame_days_to_keep=2)
    frame_dir = frameDir(config)
    old = datetime.datetime(2026, 11, 1)
    writeRawDay(frame_dir, old)
    writeRawDay(frame_dir, old - datetime.timedelta(days=1))

    other = os.path.join(frame_dir, old.strftime("%Y/%Y%m%d-%j/%Y%m%d-%j_02"), "XX0002_20261101_020000_000_n.jpg")
    with open(other, "wb") as f:
        f.write(b"\0")

    dob.deleteOldDirs(config.data_dir, config)

    assert rawDays(frame_dir) == [old]
    assert os.path.isfile(other)
    assert [name for _, _, files in os.walk(frame_dir) for name in files] == [os.path.basename(other)]
