""" Tests of the traceback count of the nightly observation summary
    (RMS.Formats.ObservationSummary.countKeyStringsInLogs). """

from __future__ import print_function, division, absolute_import

import datetime
import os
import types

import RMS.Formats.ObservationSummary as osum


TRACEBACK = "Traceback (most recent call last)"


def _makeConfig(tmp_path):
    """ Return a stand-in config with a log directory in tmp_path. """

    config = types.SimpleNamespace(data_dir=str(tmp_path), log_dir="logs", stationID="XX0001")
    os.makedirs(os.path.join(config.data_dir, config.log_dir))

    return config


def _writeLog(config, file_name, n_tracebacks, mtime=None):
    """ Write a log file with the given number of tracebacks, optionally with the given modification time. """

    path = os.path.join(config.data_dir, config.log_dir, file_name)

    with open(path, 'w') as f:
        f.write("2025/12/25 01:02:03-INFO-StartCapture-line:1 - Starting\n")
        for _ in range(n_tracebacks):
            f.write(TRACEBACK + ":\n  File \"x.py\", line 1, in <module>\nValueError: test\n")

    if mtime is not None:
        os.utime(path, (mtime, mtime))


def test_only_station_logs_are_counted(tmp_path):
    """ Tracebacks in the logs of other tools in the log directory (reprocess_, detection_, checkfit_, ...) are
        not counted, only those in the station's own logs. """

    config = _makeConfig(tmp_path)
    session_start = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(hours=1)

    # The station's logs of the session
    _writeLog(config, "log_XX0001_20251225_010203_001.log", 2)
    _writeLog(config, "log_XX0001_20251225_120000_002.log", 1)

    # Logs of other tools, written during the session
    _writeLog(config, "reprocess_log_XX0001_20251225_030000_001.log", 5)
    _writeLog(config, "detection_log_XX0001_20251225_040000_001.log", 7)
    _writeLog(config, "checkfit_log_XX0001_20251225_050000_001.log", 11)
    _writeLog(config, "camControl_log_XX0001_20251225_060000_001.log", 13)

    assert osum.countKeyStringsInLogs(session_start, config, key_string=TRACEBACK) == 3


def test_station_logs_before_the_session_are_not_counted(tmp_path):
    """ Guard: a station log last modified before the session start is not counted (unchanged behaviour). """

    config = _makeConfig(tmp_path)
    session_start = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(hours=1)

    # A station log from the night before and one of the session
    old_mtime = (session_start - datetime.timedelta(hours=12)).timestamp()
    _writeLog(config, "log_XX0001_20251224_010203_001.log", 4, mtime=old_mtime)
    _writeLog(config, "log_XX0001_20251225_010203_001.log", 1)

    assert osum.countKeyStringsInLogs(session_start, config, key_string=TRACEBACK) == 1


def test_logs_of_other_stations_are_not_counted(tmp_path):
    """ Guard: logs of another station sharing the directory are not counted (unchanged behaviour). """

    config = _makeConfig(tmp_path)
    session_start = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(hours=1)

    _writeLog(config, "log_XX0001_20251225_010203_001.log", 1)
    _writeLog(config, "log_XX0002_20251225_010203_001.log", 3)

    assert osum.countKeyStringsInLogs(session_start, config, key_string=TRACEBACK) == 1
