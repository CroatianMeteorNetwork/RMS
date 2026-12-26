""" Tests of the RMS launcher (python -m RMS) and the station status report (python -m RMS status). """

from __future__ import print_function, division, absolute_import

import importlib.util
import json
import os
import sqlite3
import subprocess
import sys
from types import SimpleNamespace

import pytest

import RMS.__main__ as launcher
from RMS.Formats import ObservationSummary
from Utils import StationStatus


RMS_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


### Launcher ###

def test_every_command_has_a_runnable_module():
    """ Every command of the launcher names a module which exists and can be run with python -m. """

    commands = [cmd for _, entries in launcher.COMMANDS for cmd, _, _ in entries]

    # No command is listed twice
    assert len(commands) == len(set(commands))

    for _, entries in launcher.COMMANDS:
        for command, module, description in entries:

            # The module exists, and runs something when run as __main__
            spec = importlib.util.find_spec(module)
            assert spec is not None, module
            with open(spec.origin) as f:
                assert "__main__" in f.read(), module

            # The description fits on one line of the list
            assert description and (len(description) <= 60), command


def test_find_module():
    """ A command gives its module, an unknown command gives None. """

    assert launcher.findModule("skyfit") == "Utils.SkyFit2"
    assert launcher.findModule("status") == "Utils.StationStatus"
    assert launcher.findModule("no-such-command") is None


def test_launcher_lists_and_rejects():
    """ Without arguments the launcher lists the commands; an unknown command exits with code 2. """

    listed = subprocess.run([sys.executable, "-m", "RMS"], cwd=RMS_ROOT, capture_output=True, text=True,
                            timeout=120)
    assert listed.returncode == 0
    assert "skyfit" in listed.stdout and "status" in listed.stdout

    unknown = subprocess.run([sys.executable, "-m", "RMS", "no-such-command"], cwd=RMS_ROOT, capture_output=True,
                             text=True, timeout=120)
    assert unknown.returncode == 2
    assert "Unknown command" in unknown.stdout


def test_launcher_runs_a_command_with_its_arguments():
    """ A command runs its module with the arguments after the command (here the help of a tool). """

    result = subprocess.run([sys.executable, "-m", "RMS", "capture-duration", "-h"], cwd=RMS_ROOT,
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0
    assert "usage" in result.stdout.lower()


### Station status ###

def _config(tmp_path, device="rtsp://192.0.2.1:554/stream"):
    """ A minimal config for the status report, with the data directory in tmp_path. """

    return SimpleNamespace(data_dir=str(tmp_path), stationID="XX0001", deviceID=device, latitude=45.0,
                           longitude=15.0, elevation=100.0, continuous_capture=False)


def test_no_database_gives_no_night_and_creates_nothing(tmp_path):
    """ Without an observation summary database there is no last night, and none is created. """

    config = _config(tmp_path)
    assert StationStatus.getLastNightReport(config) is None
    assert not os.path.exists(os.path.join(str(tmp_path), ObservationSummary.OBSERVATION_DB_FILE_NAME))


def test_latest_observation_record(tmp_path):
    """ The record of the latest night is read from the database. """

    db_path = os.path.join(str(tmp_path), "obs.db")
    conn = sqlite3.connect(db_path)
    table, night_col = ObservationSummary.OBSERVATIONS_TABLE_NAME, ObservationSummary.NIGHT_DATA_DIR_COL
    conn.execute("CREATE TABLE {:s} ({:s} TEXT, total_fits TEXT)".format(table, night_col))
    conn.execute("INSERT INTO {:s} VALUES ('XX0001_20261128_224500_000000', '900')".format(table))
    conn.execute("INSERT INTO {:s} VALUES ('XX0001_20261129_224300_000000', '950')".format(table))
    conn.commit()

    record = ObservationSummary.getLatestObservationRecord(conn)
    assert record[night_col] == 'XX0001_20261129_224300_000000'
    assert record['total_fits'] == '950'

    # An empty table gives no record
    conn.execute("DELETE FROM {:s}".format(table))
    assert ObservationSummary.getLatestObservationRecord(conn) is None
    conn.close()


def test_report_text_with_and_without_a_night(tmp_path):
    """ The text report names the station and shows n/a for what is unknown, also without a duration. """

    config = _config(tmp_path)
    status = {'disk_free_gb': 100.0, 'disk_total_gb': 500.0, 'camera_ip': '192.0.2.1', 'camera_reachable': False,
              'next_capture_start': '2026-12-01 22:20:00', 'next_capture_duration_hrs': None}

    text = StationStatus.formatReport(config, None, status)
    assert "XX0001" in text
    assert "No observation data yet" in text
    assert "NOT REACHABLE" in text
    assert "duration n/a" in text

    record = {'night_data_dir': '/data/XX0001_20261129_224300_000000', 'total_fits': 950, 'total_expected_fits': 1000}
    text = StationStatus.formatReport(config, record, status)
    assert "XX0001_20261129_224300_000000" in text
    assert "950 of 1000" in text
    assert "Lost capture time:      n/a" in text


def test_current_status_without_ip_camera(tmp_path, monkeypatch):
    """ A camera without an IP address is not pinged, and the disk of the data directory is reported. """

    import datetime

    monkeypatch.setattr(StationStatus, 'pingOnce', lambda ip: pytest.fail("pinged"))
    start = datetime.datetime(2026, 12, 1, 22, 20, 0)
    monkeypatch.setattr(StationStatus, 'captureDuration', lambda lat, lon, elev: (start, 36000.0))

    status = StationStatus.getCurrentStatus(_config(tmp_path, device="0"))
    assert status['camera_ip'] is None and status['camera_reachable'] is None
    assert status['disk_free_gb'] > 0
    assert status['next_capture_duration_hrs'] == pytest.approx(10.0)


def test_status_json_is_parseable(tmp_path):
    """ python -m RMS status --json prints only the JSON document on stdout. """

    # A config whose data directory is the temporary directory (no database: no last night)
    with open(os.path.join(RMS_ROOT, ".config")) as f:
        config_text = f.read()
    config_text = config_text.replace("data_dir: ~/RMS_data", "data_dir: {:s}".format(str(tmp_path)))
    config_path = os.path.join(str(tmp_path), ".config")
    with open(config_path, "w") as f:
        f.write(config_text)

    result = subprocess.run([sys.executable, "-m", "RMS", "status", "--json", "-c", config_path], cwd=RMS_ROOT,
                            capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report['last_night'] is None
    assert set(report['current']) >= {'disk_free_gb', 'camera_reachable', 'next_capture_start'}


def test_capture_window_open_and_time_format(tmp_path, monkeypatch):
    """ The next capture is shown to the second, and as now (with what is left of the night) when the capture window
        is open, as captureDuration schedules it for StartCapture. """

    import datetime

    monkeypatch.setattr(StationStatus, 'pingOnce', lambda ip: True)

    start = datetime.datetime(2026, 12, 1, 22, 20, 31, 815146)
    monkeypatch.setattr(StationStatus, 'captureDuration', lambda lat, lon, elev: (start, 3600.0))
    assert StationStatus.getCurrentStatus(_config(tmp_path))['next_capture_start'] == "2026-12-01 22:20:31"

    monkeypatch.setattr(StationStatus, 'captureDuration', lambda lat, lon, elev: (True, 1800.0))
    status = StationStatus.getCurrentStatus(_config(tmp_path))
    assert status['next_capture_start'].startswith("now")
    assert status['next_capture_duration_hrs'] == pytest.approx(0.5)


def test_next_capture_is_never_in_the_past(tmp_path, monkeypatch):
    """ With the real scheduling, the next capture is now or in the future, at any time of the day. """

    import datetime

    monkeypatch.setattr(StationStatus, 'pingOnce', lambda ip: True)
    status = StationStatus.getCurrentStatus(_config(tmp_path))
    start = status['next_capture_start']
    assert start is not None
    if not start.startswith("now"):
        start_dt = datetime.datetime.strptime(start, "%Y-%m-%d %H:%M:%S")
        assert start_dt >= datetime.datetime.utcnow() - datetime.timedelta(seconds=5)


def test_locked_database_gives_no_night(tmp_path):
    """ A database locked by a writer gives no night (after the timeout), not an error, and is not changed. """

    db_path = os.path.join(str(tmp_path), ObservationSummary.OBSERVATION_DB_FILE_NAME)
    table, night_col = ObservationSummary.OBSERVATIONS_TABLE_NAME, ObservationSummary.NIGHT_DATA_DIR_COL
    writer = sqlite3.connect(db_path)
    writer.execute("CREATE TABLE {:s} ({:s} TEXT, total_fits TEXT)".format(table, night_col))
    writer.execute("INSERT INTO {:s} VALUES ('XX0001_20261129_224300_000000', '950')".format(table))
    writer.commit()

    # Readable while nobody writes
    record = StationStatus.getLastNightReport(_config(tmp_path))
    assert record[night_col] == 'XX0001_20261129_224300_000000'

    # Locked by an exclusive transaction of the writer
    writer.execute("BEGIN EXCLUSIVE")
    assert StationStatus.getLastNightReport(_config(tmp_path)) is None
    writer.rollback()
    writer.close()


def test_unfinished_night_does_not_replace_last_night(tmp_path):
    """ A night whose summary is not finalized yet (being recorded or processed, or stopped early) is not the last
        night: the last finalized night is reported, and the unfinished one is named separately. """

    db_path = os.path.join(str(tmp_path), ObservationSummary.OBSERVATION_DB_FILE_NAME)
    table, night_col = ObservationSummary.OBSERVATIONS_TABLE_NAME, ObservationSummary.NIGHT_DATA_DIR_COL
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE {:s} ({:s} TEXT, total_fits TEXT)".format(table, night_col))
    conn.execute("INSERT INTO {:s} VALUES ('XX0001_20261129_224300_000000', '950')".format(table))
    conn.execute("INSERT INTO {:s} VALUES ('XX0001_20261130_224300_000000', NULL)".format(table))
    conn.commit()
    conn.close()

    last_night, unfinished = StationStatus.readObservationRecords(_config(tmp_path))
    assert last_night[night_col] == 'XX0001_20261129_224300_000000'
    assert last_night['total_fits'] == '950'
    assert unfinished == 'XX0001_20261130_224300_000000'

    text = StationStatus.formatReport(_config(tmp_path), last_night, {
        'disk_free_gb': None, 'disk_total_gb': None, 'camera_ip': None, 'camera_reachable': None,
        'next_capture_start': None, 'next_capture_duration_hrs': None}, unfinished=unfinished)
    assert "Unfinished night:       XX0001_20261130_224300_000000" in text


def test_json_stays_parseable_with_scheduling_messages(tmp_path, monkeypatch, capsys):
    """ Messages printed while collecting the report (e.g. the search for the next sunset in polar day) go to
        stderr with --json, so stdout is only the JSON document. """

    import runpy

    def _noisyCaptureDuration(lat, lon, elev):
        print("Searching for the next sunset...")
        return True, 3600.0

    monkeypatch.setattr("RMS.CaptureDuration.captureDuration", _noisyCaptureDuration)
    monkeypatch.setattr("RMS.CLITools.loadConfig", lambda *args, **kwargs: _config(tmp_path))
    monkeypatch.setattr("RMS.Formats.ObservationSummary.pingOnce", lambda ip: False)
    monkeypatch.setattr(sys, "argv", ["StationStatus", "--json"])

    runpy.run_module("Utils.StationStatus", run_name="__main__")

    out = capsys.readouterr()
    report = json.loads(out.out)
    assert report['current']['next_capture_start'].startswith("now")
    assert "Searching for the next sunset" in out.err
