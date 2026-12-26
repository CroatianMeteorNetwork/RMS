""" Tests for StartCapture startup robustness: archive-missing marker, EACCES lock fallback, and QueuedPool config. """

from __future__ import print_function, division, absolute_import

import ast
import builtins
import datetime
import errno
import json
import logging
import os
from types import SimpleNamespace

import pytest

from RMS.Formats.ObservationSummary import OBSERVATION_SUMMARY_NAME_JSON
from RMS.Misc import getRMSStyleFileName


def _makeStartCaptureConfig(tmp_path, max_attempts=3, reprocess_missing=True):
    """ Build a minimal Config stand-in rooted in tmp_path. """

    data_dir = str(tmp_path)
    captured_dir = "CapturedFiles"
    archived_dir = "ArchivedFiles"
    os.makedirs(os.path.join(data_dir, captured_dir), exist_ok=True)
    os.makedirs(os.path.join(data_dir, archived_dir), exist_ok=True)

    return SimpleNamespace(
        stationID="XX0001",
        data_dir=data_dir,
        captured_dir=captured_dir,
        archived_dir=archived_dir,
        processing_status_file=".processing_status.json",
        auto_reprocess_max_attempts=max_attempts,
        reprocess_if_archive_missing=reprocess_missing,
        external_script_run=False,
        auto_reprocess_external_script_run=False,
        continuous_capture=True,
        latitude=43.0,
        longitude=-81.0,
        elevation=250.0,
    )


def _createProcessedNightWithoutArchive(config, subdir_name="XX0001_20261127_000000_000000"):
    """ Create a captured night folder that looks processed (final obs summary present) with no ArchivedFiles dir. """

    night_dir = os.path.join(config.data_dir, config.captured_dir, subdir_name)
    os.makedirs(night_dir, exist_ok=True)

    # One FF file so processIncompleteCaptures considers the folder
    ff_path = os.path.join(night_dir, "FF_XX0001_20261127_000000_000_0000000.fits")
    with open(ff_path, "wb") as f:
        f.write(b"0")

    # Final observation summary marks the night as NIGHT_PROCESSED
    final_summary = getRMSStyleFileName(night_dir, OBSERVATION_SUMMARY_NAME_JSON)
    with open(final_summary, "w") as f:
        json.dump({"stationID": "XX0001"}, f)

    return night_dir


def testArchiveMissingNightReprocessedOnce(tmp_path, monkeypatch):
    """ A processed night whose archive stays absent must be reprocessed only once, not on every start. """

    import RMS.StartCapture as sc

    config = _makeStartCaptureConfig(tmp_path, max_attempts=3, reprocess_missing=True)
    _createProcessedNightWithoutArchive(config)

    calls = []

    def _fakeProcessNight(captured_dir_path, cfg, recording_follows=False, stopped=None):
        calls.append(captured_dir_path)
        return (None, None, None, None, None)

    monkeypatch.setattr(sc, "log", logging.getLogger("test_startcapture"), raising=False)
    monkeypatch.setattr(sc, "processNight", _fakeProcessNight)

    # Simulate three starts where the archive is never present (e.g. quota purged it)
    for _ in range(3):
        sc.processIncompleteCaptures(config, upload_manager=None)

    assert len(calls) == 1


def testArchiveMissingNightRetriesFailuresUpToMaxAttempts(tmp_path, monkeypatch):
    """ Failing archive-missing reprocess attempts must still retry up to auto_reprocess_max_attempts. """

    import RMS.StartCapture as sc

    config = _makeStartCaptureConfig(tmp_path, max_attempts=2, reprocess_missing=True)
    _createProcessedNightWithoutArchive(config)

    calls = []

    def _failingProcessNight(captured_dir_path, cfg, recording_follows=False, stopped=None):
        calls.append(captured_dir_path)
        raise RuntimeError("transient error")

    monkeypatch.setattr(sc, "log", logging.getLogger("test_startcapture"), raising=False)
    monkeypatch.setattr(sc, "processNight", _failingProcessNight)

    for _ in range(4):
        sc.processIncompleteCaptures(config, upload_manager=None)

    assert len(calls) == 2


@pytest.mark.skipif(os.name != "posix", reason="POSIX fcntl flock test")
def testStationLockFallsBackToReadOnlyOnEacces(tmp_path, monkeypatch):
    """ _takeStationLock must acquire a stale lock via read-only fd on EACCES and still reject when held. """

    import fcntl
    import tempfile
    import RMS.StartCapture as sc

    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))

    station_id = "XX9999"
    lock_path = os.path.join(str(tmp_path), "rms_startcapture_{:s}.lock".format(station_id))
    with open(lock_path, "w") as f:
        f.write("12345")

    real_open = builtins.open

    def _eaccesOnAppend(path, mode="r", *args, **kwargs):
        if (os.path.abspath(str(path)) == os.path.abspath(lock_path)) and (mode == "a+"):
            raise PermissionError(errno.EACCES, "Permission denied", path)
        return real_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", _eaccesOnAppend)

    # First acquisition succeeds through the read-only fallback
    lock_fh = sc._takeStationLock(station_id)
    try:
        assert lock_fh.mode == "r"

        # A second attempt while the exclusive flock is held must still refuse and exit
        with pytest.raises(SystemExit) as exc_info:
            sc._takeStationLock(station_id)
        assert exc_info.value.code == 1
    finally:
        fcntl.flock(lock_fh, fcntl.LOCK_UN)
        lock_fh.close()


@pytest.mark.parametrize("rel_path", [
    "RMS/StartCapture.py",
    "RMS/DetectStarsAndMeteors.py",
    "RMS/ExtractStars.py",
])
def testQueuedPoolCallsProvideConfig(rel_path):
    """ Every QueuedPool call in capture/detection/star-extraction modules must provide config=. """

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    src_path = os.path.join(repo_root, rel_path)
    with open(src_path, "r", encoding="utf-8") as f:
        tree = ast.parse(f.read(), filename=rel_path)

    pool_calls = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            name = func.id if isinstance(func, ast.Name) else (
                func.attr if isinstance(func, ast.Attribute) else None
            )
            if name == "QueuedPool":
                kw_names = [kw.arg for kw in node.keywords if kw.arg is not None]
                pool_calls.append((node.lineno, kw_names))

    assert len(pool_calls) > 0, "Expected at least one QueuedPool call in {}".format(rel_path)
    for lineno, kw_names in pool_calls:
        assert "config" in kw_names, "{}:{} QueuedPool() call is missing config=".format(rel_path, lineno)


def _makeNightDir(config, dir_name, mod_time=None):
    """ Create an unprocessed captured directory with one FF file, optionally with a given modification time. """

    night_dir = os.path.join(config.data_dir, config.captured_dir, dir_name)
    os.makedirs(night_dir)

    ff_name = "FF_{:s}_0000000.fits".format(dir_name[:-3])
    with open(os.path.join(night_dir, ff_name), "wb") as f:
        f.write(b"0")

    if mod_time is not None:
        os.utime(night_dir, (mod_time, mod_time))

    return night_dir


@pytest.mark.parametrize("continuous_capture", [True, False])
def testResumeDirIsOfTheCurrentNight(tmp_path, monkeypatch, continuous_capture):
    """ The capture is resumed into the directory of the current night, never into one of an earlier night, even
        if the earlier one was modified last (issue #568). """

    import RMS.StartCapture as sc

    monkeypatch.setattr(sc, "log", logging.getLogger("test_startcapture"), raising=False)

    config = _makeStartCaptureConfig(tmp_path)
    config.continuous_capture = continuous_capture

    # The night at the test site (81 deg W) on 23 April 2025 lasts from about 1 to 10 h UTC
    in_night = datetime.datetime(2025, 4, 23, 4, 0, 0)

    # Nothing to resume without any directory of this station
    os.makedirs(os.path.join(config.data_dir, config.captured_dir, "XX0002_20250423_013000_000000"))
    assert sc.findResumeDir(config, current_time=in_night) is None

    # An unprocessed night of a week ago is not continued
    _makeNightDir(config, "XX0001_20250417_013000_000000", mod_time=2000000000)
    assert sc.findResumeDir(config, current_time=in_night) is None

    # The current night is continued, although the old directory was modified later
    night_dir = _makeNightDir(config, "XX0001_20250423_013000_000000", mod_time=1000000000)
    assert sc.findResumeDir(config, current_time=in_night) == night_dir

    # The night is over after the sunrise, and the next night gets its own directory
    assert sc.findResumeDir(config, current_time=datetime.datetime(2025, 4, 23, 15, 0, 0)) is None
    assert sc.findResumeDir(config, current_time=datetime.datetime(2025, 4, 24, 1, 20, 0)) is None


def testResumedNightIsNotReprocessed(tmp_path, monkeypatch):
    """ The night into which the capture is resumed is not over, so only the other unprocessed nights are
        reprocessed before the capture (issue #524). """

    import RMS.StartCapture as sc

    config = _makeStartCaptureConfig(tmp_path)
    old_dir = _makeNightDir(config, "XX0001_20250417_013000_000000")
    resume_dir = _makeNightDir(config, "XX0001_20250423_013000_000000")

    calls = []

    def _fakeProcessNight(captured_dir_path, cfg, recording_follows=False, stopped=None):
        calls.append(captured_dir_path)
        return (None, None, None, None, None)

    monkeypatch.setattr(sc, "log", logging.getLogger("test_startcapture"), raising=False)
    monkeypatch.setattr(sc, "processNight", _fakeProcessNight)

    sc.processIncompleteCaptures(config, upload_manager=None, skip_dir=resume_dir)

    assert calls == [old_dir]


@pytest.mark.parametrize("option, value, message", [
    ("stationID", "XX0002", "station code in the platepar (XX0001)"),
    ("fov_w", 5.0, "within a factor of 2"),
    ("width", 1920, "(1920x720) and the platepar (1280x720)"),
])
def testUnusablePlateparIsReportedAsWarning(tmp_path, monkeypatch, caplog, option, value, message):
    """ A platepar which does not match the config is not used, and the operator is warned about it with both
        values, already at the start of the capture (issue #631). """

    import RMS.Reprocess as rp
    from RMS.Formats.Platepar import Platepar

    monkeypatch.setattr(rp, "downloadNewPlatepar", lambda config: None)

    # Put a platepar which matches the config into the config directory
    platepar = Platepar()
    platepar.station_code = "XX0001"
    platepar.X_res, platepar.Y_res = 1280, 720
    platepar.fov_h, platepar.fov_v = 88.0, 48.0
    platepar.write(str(tmp_path/"platepar_cmn2010.cal"), fmt="json")

    config = SimpleNamespace(stationID="XX0001", platepar_name="platepar_cmn2010.cal", use_flat=False,
        config_file_path=str(tmp_path), latitude=43.0, longitude=-81.0, elevation=250.0, fov_w=88.0, fov_h=1.0,
        width=1280, height=720)

    with caplog.at_level(logging.WARNING):
        assert rp.getPlatepar(config, str(tmp_path))[0] is not None
        assert not caplog.records

        # Only one value of the config is wrong
        setattr(config, option, value)
        assert rp.getPlatepar(config, str(tmp_path))[0] is None

    assert message in caplog.text
