""" Unit tests for the time window of the uploads (upload_window and upload_window_timezone): the times in the time
    zones with the daylight saving time, the files which wait in the queue, the urgent files which do not wait, and the
    clean-up. The uploads are stand-ins, there is no network.
"""

from __future__ import print_function, division, absolute_import

import calendar
import os
import pickle
import time
from types import SimpleNamespace

import pytest

pytest.importorskip("paramiko")

import RMS.ConfigReader as cr
import RMS.DeleteOldObservations as dob
import RMS.UploadManager as um
import RMS.UploadWindow as uw


RMS_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))


def unix(text):
    """ Unix time of a date and time in UTC.

    Arguments:
        text: [str] Date and time, e.g. "2026-12-22 03:00".

    Return:
        [int] Unix time (s).
    """

    return calendar.timegm(time.strptime(text, "%Y-%m-%d %H:%M"))


@pytest.fixture
def clock(monkeypatch):
    """ The clock of the upload window, a list with the Unix time. """

    now = [unix("2026-12-22 12:00")]
    monkeypatch.setattr(uw, 'time', SimpleNamespace(time=lambda: now[0]))

    return now


def makeManager(tmp_path, window="22:00-06:00", timezone="utc", upload_enabled=True):
    """ Make an upload manager which is not started.

    Arguments:
        tmp_path: [Path] Data directory.

    Keyword arguments:
        window: [str] Value of upload_window.
        timezone: [str] Value of upload_window_timezone.
        upload_enabled: [bool] Value of upload_enabled.

    Return:
        [UploadManager] The upload manager.
    """

    return um.UploadManager(SimpleNamespace(data_dir=str(tmp_path), upload_queue_file="FILES_TO_UPLOAD.inf",
        hostname="example.invalid", stationID="XX0001", remote_dir="files", rsa_private_key=None, host_port=22,
        upload_enabled=upload_enabled, upload_window=window, upload_window_timezone=timezone))


@pytest.fixture
def manager(tmp_path, clock):
    """ An upload manager with the window 22:00-06:00 UTC, at noon. """

    m = makeManager(tmp_path)
    yield m
    m._shutdownManager()


@pytest.fixture
def uploads(monkeypatch):
    """ Replace the uploads. The names of the uploaded files are recorded, and the function in on_upload is called for
        every file and returns the status of its upload.
    """

    record = SimpleNamespace(names=[], on_upload=lambda name: True)

    def uploadSFTP(hostname, username, dir_local, dir_remote, file_list, **kwargs):
        """ Record the files and return the status. """
        record.names += file_list
        return all([record.on_upload(name) for name in file_list])

    monkeypatch.setattr(um, 'uploadSFTP', uploadSFTP)

    return record


def makeFiles(tmp_path, *names):
    """ Make files in the ArchivedFiles directory.

    Arguments:
        tmp_path: [Path] Data directory.
        names: [str] Names of the files.

    Return:
        [list] Paths of the files.
    """

    (tmp_path/"ArchivedFiles").mkdir(exist_ok=True)
    paths = [str(tmp_path/"ArchivedFiles"/name) for name in names]
    for path in paths:
        with open(path, 'w') as f:
            f.write("archive")

    return paths


def queuedOnDisk(tmp_path):
    """ Read the names in the queue file.

    Arguments:
        tmp_path: [Path] Data directory.

    Return:
        [list] Names of the files in the queue on the disk.
    """

    with open(str(tmp_path/"FILES_TO_UPLOAD.inf")) as f:
        return [os.path.basename(line) for line in f.read().splitlines()]


# ---------------------------------------------------------------------------
# The window

@pytest.mark.parametrize('window, time_text, is_open', [
    ("22:00-06:00", "21:59", False), ("22:00-06:00", "22:00", True), ("22:00-06:00", "00:00", True),
    ("22:00-06:00", "05:59", True), ("22:00-06:00", "06:00", False), ("22:00 - 6:00", "12:00", False),
    ("09:30-17:00", "09:29", False), ("09:30-17:00", "09:30", True), ("09:30-17:00", "17:00", False),
    ("20:00-24:00", "23:59", True), ("20:00-24:00", "00:00", False), ("00:00-24:00", "12:00", True),
    ("", "12:00", True)])
def testWindowTimes(window, time_text, is_open):
    """ The start belongs to the window and the end does not, also over midnight. """

    assert uw.UploadWindow(window, "utc").isOpen(unix("2026-12-22 " + time_text)) == is_open


@pytest.mark.parametrize('window, timezone', [("22-06", "utc"), ("25:00-06:00", "utc"), ("22:00-24:01", "utc"),
    ("22:60-06:00", "utc"), ("06:00-06:00", "utc"), ("at night", "utc"), ("22:00-06:00", "Mars/Base"),
    ("22:00-06:00", "UTC+3"), ("22:00-06:00", "Toronto5")])
def testWrongValueMeansAnyTime(caplog, window, timezone):
    """ A wrong window or time zone never stops the uploads, and the warning has both values. """

    wrong = uw.UploadWindow(window, timezone)

    assert not wrong.isSet()
    assert all(wrong.isOpen(unix("2026-12-22 {:02d}:30".format(hour))) for hour in range(24))
    assert any((window in message) and (timezone in message) and ("at any time" in message)
        for message in caplog.messages)


@pytest.mark.parametrize('timezone', ["America/Toronto", "local"])
def testWindowFollowsTheDaylightSavingTime(monkeypatch, timezone):
    """ The window 22:00-06:00 in Toronto is 03:00-11:00 UTC in winter and 02:00-10:00 UTC in summer. The same holds for
        the time zone of the computer.
    """

    # The computer is in Toronto, or in another zone when the name is given
    monkeypatch.setenv('TZ', "America/Toronto" if timezone == "local" else "Asia/Tokyo")
    time.tzset()

    try:
        window = uw.UploadWindow("22:00-06:00", timezone)

        assert window.nextTime(True, now=unix("2026-01-10 18:00")) == unix("2026-01-11 03:00")
        assert window.nextClosing(now=unix("2026-01-10 18:00")) == unix("2026-01-11 11:00")
        assert window.nextTime(True, now=unix("2026-07-10 18:00")) == unix("2026-07-11 02:00")
        assert window.nextClosing(now=unix("2026-07-10 18:00")) == unix("2026-07-11 10:00")

        # The clocks change within the window: it is an hour shorter in March and an hour longer in November
        assert window.nextTime(True, now=unix("2026-03-07 18:00")) == unix("2026-03-08 03:00")
        assert window.nextClosing(now=unix("2026-03-07 18:00")) == unix("2026-03-08 10:00")
        assert window.nextTime(True, now=unix("2026-10-31 18:00")) == unix("2026-11-01 02:00")
        assert window.nextClosing(now=unix("2026-10-31 18:00")) == unix("2026-11-01 11:00")

        # A window in the hour which does not exist on this day opens on the next day
        skipped = uw.UploadWindow("02:10-02:50", timezone)
        assert skipped.nextTime(True, now=unix("2026-03-08 05:00")) == unix("2026-03-09 06:10")

    finally:
        monkeypatch.undo()
        time.tzset()


def testDescriptionHasBothTimeZones():
    """ The text for the log has the window in its zone and in UTC, the present time in the zone, and the opening. """

    text = uw.UploadWindow("22:00-06:00", "America/Toronto").describe(now=unix("2026-07-10 18:15"))

    for part in ("22:00-06:00", "America/Toronto", "EDT", "02:00-10:00 UTC", "2026-07-10 14:15", "closed now",
            "2026-07-11 02:00 UTC"):
        assert part in text


def testWindowCanBeSentToAnotherProcess():
    """ The window goes to the upload process with the upload manager, by pickling where the processes do not fork. """

    window = pickle.loads(pickle.dumps(uw.UploadWindow("22:00-06:00", "America/Toronto")))

    assert window.isOpen(unix("2026-12-22 03:00"))
    assert not window.isOpen(unix("2026-12-22 02:59"))


@pytest.mark.parametrize('lines, expected', [
    ("", ("", "local")),
    ("upload_window:\nupload_window_timezone:\n", ("", "local")),
    ("upload_window: 22:00-06:00 ; at night\nupload_window_timezone: America/Toronto\n",
        ("22:00-06:00", "America/Toronto"))])
def testOptionsAreRead(tmp_path, lines, expected):
    """ The options are read from the config file, and without them files are uploaded at any time. """

    with open(os.path.join(RMS_ROOT, '.config')) as f:
        text = f.read()
    for line in ("\nupload_window:\n", "\nupload_window_timezone: local\n"):
        assert text.count(line) == 1
        text = text.replace(line, "\n")

    config_path = str(tmp_path/'.config')
    with open(config_path, 'w') as f:
        f.write(text.replace("\n[Upload]\n", "\n[Upload]\n" + lines))

    config = cr.parse(config_path)
    assert (config.upload_window, config.upload_window_timezone) == expected


# ---------------------------------------------------------------------------
# The upload manager

def testFilesWaitForTheWindow(tmp_path, clock, manager, uploads):
    """ Outside of the window nothing is uploaded and the files stay in the queue on the disk, in the window they are
        uploaded.
    """

    manager.addFiles(makeFiles(tmp_path, "a.tar.bz2", "b.tar.bz2"))

    manager.uploadData()
    assert uploads.names == []
    assert queuedOnDisk(tmp_path) == ["a.tar.bz2", "b.tar.bz2"]

    clock[0] = unix("2026-12-22 22:00")
    manager.uploadData()
    assert uploads.names == ["a.tar.bz2", "b.tar.bz2"]
    assert queuedOnDisk(tmp_path) == []


def testFileIsFinishedWhenTheWindowCloses(tmp_path, clock, manager, uploads):
    """ The file which is being uploaded at the end of the window is finished, the next one waits, also over a restart
        of the station.
    """

    def closeWindow(name):
        """ The window closes during the upload. """
        clock[0] = unix("2026-12-23 06:10")
        return True

    clock[0] = unix("2026-12-23 05:50")
    uploads.on_upload = closeWindow
    manager.addFiles(makeFiles(tmp_path, "a.tar.bz2", "b.tar.bz2"))
    manager.uploadData()

    assert uploads.names == ["a.tar.bz2"]
    assert queuedOnDisk(tmp_path) == ["b.tar.bz2"]

    # After a restart it is uploaded in the next window
    restarted = makeManager(tmp_path)
    try:
        restarted.uploadData()
        assert uploads.names == ["a.tar.bz2"]

        clock[0] = unix("2026-12-23 23:00")
        uploads.on_upload = lambda name: True
        restarted.uploadData()
        assert uploads.names == ["a.tar.bz2", "b.tar.bz2"]
    finally:
        restarted._shutdownManager()


def testRetriesEndWithTheWindow(tmp_path, clock, manager, uploads, monkeypatch):
    """ A failed upload is not tried again after the end of the window, and the file stays in the queue. """

    def fail(name):
        """ The upload fails, and the wait before the next try lasts beyond the end of the window. """
        clock[0] = unix("2026-12-23 06:10")
        return False

    monkeypatch.setattr(um.time, 'sleep', lambda t: None)
    clock[0] = unix("2026-12-23 05:50")
    uploads.on_upload = fail
    manager.addFiles(makeFiles(tmp_path, "a.tar.bz2"))
    manager.uploadData()

    assert uploads.names == ["a.tar.bz2"]
    assert manager.getFileList() == [str(tmp_path/"ArchivedFiles"/"a.tar.bz2")]
    assert queuedOnDisk(tmp_path) == ["a.tar.bz2"]
    assert not manager.upload_in_progress.is_set()


def testUrgentFilesDoNotWait(tmp_path, clock, manager, uploads):
    """ Urgent files are uploaded outside of the window. One which failed goes to the regular queue and is tried again
        there without waiting for the window, while the regular files wait.
    """

    night, urgent = makeFiles(tmp_path, "night.tar.bz2", "urgent.tar")
    manager.addFiles([night])

    uploads.on_upload = lambda name: False
    manager.addUrgentFiles([urgent])
    manager.uploadUrgentData(jitter_s=0)
    assert uploads.names == ["urgent.tar"]
    assert queuedOnDisk(tmp_path) == ["night.tar.bz2", "urgent.tar"]

    uploads.on_upload = lambda name: True
    manager.uploadData()
    assert uploads.names == ["urgent.tar", "urgent.tar"]
    assert queuedOnDisk(tmp_path) == ["night.tar.bz2"]

    # Nothing else is left to do until the window opens
    manager.uploadData()
    assert uploads.names == ["urgent.tar", "urgent.tar"]
    assert not manager.urgent_fallback_files


def testUrgentFilesDoNotWaitAfterARestart(tmp_path, clock, manager, uploads):
    """ An urgent file which failed to upload does not wait for the window after a restart of the station either, while
        the regular files do.
    """

    night, urgent = makeFiles(tmp_path, "night.tar.bz2", "urgent.tar")
    manager.addFiles([night])

    uploads.on_upload = lambda name: False
    manager.addUrgentFiles([urgent])
    manager.uploadUrgentData(jitter_s=0)
    assert os.path.exists(manager.no_window_file_path)

    restarted = makeManager(tmp_path)
    try:
        restarted.loadQueue()
        assert restarted.urgent_fallback_files == set([urgent])

        uploads.on_upload = lambda name: True
        restarted.uploadData()
        assert uploads.names == ["urgent.tar", "urgent.tar"]
        assert queuedOnDisk(tmp_path) == ["night.tar.bz2"]

        # Nothing is remembered when the urgent file is uploaded
        restarted.uploadData()
        assert not restarted.urgent_fallback_files
        assert not os.path.exists(restarted.no_window_file_path)
    finally:
        restarted._shutdownManager()


def testNoWindowWithoutRegularUploads(tmp_path, clock, uploads):
    """ With upload_enabled: false all files in the queue are urgent ones, so there is no window. """

    m = makeManager(tmp_path, upload_enabled=False)
    try:
        m.addFiles(makeFiles(tmp_path, "urgent.tar"))
        m.uploadData()
        assert uploads.names == ["urgent.tar"]
    finally:
        m._shutdownManager()


@pytest.mark.parametrize('now, delay_h, is_kept', [
    ("2026-12-22 23:00", 2, True), ("2026-12-22 12:00", 11, True), ("2026-12-22 12:00", 17.9, True),
    ("2026-12-22 12:00", 18, False), ("2026-12-23 05:30", 1, False)])
def testDelayBeyondTheWindowIsIgnored(tmp_path, clock, manager, monkeypatch, now, delay_h, is_kept):
    """ An upload delay which ends after the window would put off the uploads from window to window, so it is ignored.
        A shorter one is used.
    """

    clock[0] = unix(now)
    monkeypatch.setattr(um, 'time', SimpleNamespace(time=lambda: clock[0], sleep=time.sleep))

    manager.delayNextUpload(delay=3600*delay_h)

    assert manager.next_runtime.value == clock[0] + (3600*delay_h if is_kept else 0)


def testWarnsWhenTheWindowIsTooShort(tmp_path, clock, manager, caplog):
    """ Files which are still in the queue after a whole window give a warning, new ones do not. """

    manager.addFiles(makeFiles(tmp_path, "a.tar.bz2"))

    def warningsAfter(time_text):
        """ Move the clock, check the window, and return the number of the new warnings. """
        clock[0] = unix(time_text)
        caplog.clear()
        manager._checkWindow()
        return sum("too short" in message for message in caplog.messages)

    assert warningsAfter("2026-12-22 12:00") == 0
    assert warningsAfter("2026-12-22 22:00") == 0
    assert warningsAfter("2026-12-23 06:00") == 0
    assert warningsAfter("2026-12-23 22:00") == 0
    assert warningsAfter("2026-12-24 06:00") == 1


@pytest.mark.parametrize('is_open', [False, True])
def testUploadProcess(tmp_path, monkeypatch, is_open):
    """ The running upload process leaves the files alone outside of the window. It does not count as uploading then,
        which would hold up a reboot after the processing for hours.
    """

    # A window of two hours, around the present time or 12 hours later
    start = time.gmtime(time.time() + 3600*(-1 if is_open else 11)).tm_hour
    window = "{:02d}:00-{:02d}:00".format(start, (start + 3) % 24)

    # The upload process records the upload in a file
    done_path = tmp_path/"uploaded"

    def uploadSFTP(*args, **kwargs):
        """ Record the upload. """
        done_path.write_text("done")
        return True

    monkeypatch.setattr(um, 'uploadSFTP', uploadSFTP)

    m = makeManager(tmp_path, window=window)
    m.addFiles(makeFiles(tmp_path, "a.tar.bz2"))
    m.start()
    try:
        seen_in_progress = False
        deadline = time.time() + (30 if is_open else 5)
        while (time.time() < deadline) and not (is_open and queuedOnDisk(tmp_path) == []):
            seen_in_progress = seen_in_progress or m.upload_in_progress.is_set()
            time.sleep(0.05)
    finally:
        m.stop(timeout=30)

    assert done_path.exists() == is_open
    assert queuedOnDisk(tmp_path) == ([] if is_open else ["a.tar.bz2"])
    assert is_open or (not seen_in_progress)


# ---------------------------------------------------------------------------
# The clean-up

@pytest.mark.parametrize('window, space, left', [
    ("22:00-06:00", 1e15, ["night_1", "night_2", "night_3"]), ("", 1e15, ["night_3"]), ("22:00-06:00", 0, [])])
def testCleanUpKeepsTheWaitingArchives(tmp_path, monkeypatch, window, space, left):
    """ Archives which wait for the window are not deleted by the number of files to keep, but an archive which waits
        for more than a week is, and so are all of them when there is no space for the next night. Without a window the
        clean-up is as before.
    """

    config = cr.parse(os.path.join(RMS_ROOT, '.config'))
    config.data_dir = str(tmp_path)
    config.stationID = "XX0001"
    config.quota_management_enabled = False
    config.bz2_files_to_keep = 1
    config.upload_enabled = True
    config.upload_window = window

    # The oldest night has waited for 8 days
    names = ["XX0001_2026121{:d}_000000_night_{:d}.tar.bz2".format(i, i) for i in range(4)]
    paths = makeFiles(tmp_path, *names)
    os.utime(paths[0], (time.time() - 8*86400, )*2)
    with open(str(tmp_path/config.upload_queue_file), 'w') as f:
        f.write("\n".join(paths[:3]) + "\n")

    monkeypatch.setattr(dob, 'availableSpace', lambda path: space)
    monkeypatch.setattr(dob.time, 'sleep', lambda t: None)
    dob.deleteOldObservations(config.data_dir, config.captured_dir, config.archived_dir, config, duration=3600)

    assert sorted(os.listdir(str(tmp_path/"ArchivedFiles"))) == [name for name in names if name[23:30] in left]
