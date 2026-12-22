""" Headless station health report.

Prints a summary of how the last observing night went (using the observation summary database) plus
the current state of the station (disk space, camera reachability, next capture time). Designed to be
run over SSH on stations without a display:

    python -m Utils.StationStatus

or through the umbrella launcher:

    python -m RMS status

With --live (-l) it shows a full-screen view of the station which refreshes every few seconds (see
Utils/StationStatusLive.py).
"""

from __future__ import print_function, division, absolute_import

import argparse
import contextlib
import json
import os
import re
import shutil
import sqlite3
import sys

from RMS.CaptureDuration import captureDuration
from RMS.AutoCaptureMode import capturesByDay
from RMS.CLITools import addConfigArgument, loadConfig
from RMS.Formats.ObservationSummary import OBSERVATION_DB_FILE_NAME, getLatestObservationRecord, pingOnce


def readObservationRecords(config, lock=True):
    """ Read the last finalized night and the latest unfinished night from the observation summary database.

    Arguments:
        config: [Config] The station configuration (its data directory holds the database).

    Keyword arguments:
        lock: [bool] Read with the usual shared lock of SQLite. False reads the database as an immutable file,
            without any lock, so a writer is never kept waiting (used by the live screen, which reads it every
            minute); a read which meets a half-written database then fails and gives no night. True by default.

    Return:
        (last_night, unfinished): [tuple]
            - last_night: [dict or None] The record of the last night whose summary was finalized.
            - unfinished: [str or None] The latest night directory whose summary is not finalized yet (being
                recorded or processed, or stopped before the end), None if there is none. This doesn't tell
                whether the capture runs now.
        Both are None if there is no data yet or the database can't be read (e.g. locked by the capture).
    """

    db_path = os.path.join(os.path.expanduser(config.data_dir), OBSERVATION_DB_FILE_NAME)

    # Don't create the database as a side effect of a read-only status check
    if not os.path.isfile(db_path):
        return None, None

    # Open the database read-only, without creating its tables. A database being written by the capture may stay
    #   locked longer than the timeout: the report then has no night instead of failing
    try:
        uri = "file:{:s}?mode=ro{:s}".format(db_path, "" if lock else "&immutable=1")
        conn = sqlite3.connect(uri, uri=True, timeout=2)
    except sqlite3.Error:
        return None, None

    # The last finalized night, and the latest night if its summary is not finalized
    try:
        last_night = getLatestObservationRecord(conn, completed_only=True)
        latest = getLatestObservationRecord(conn)
    except sqlite3.Error:
        last_night, latest = None, None
    finally:
        conn.close()

    unfinished = None
    if (latest is not None) and ((last_night is None)
                                 or (latest.get('night_data_dir') != last_night.get('night_data_dir'))):
        unfinished = latest.get('night_data_dir')

    return last_night, unfinished


def getLastNightReport(config):
    """ Load the record of the last night whose summary was finalized (see readObservationRecords).

    Arguments:
        config: [Config] The station configuration.

    Return:
        [dict or None] The record, or None if there is none or the database can't be read.
    """

    return readObservationRecords(config)[0]


def getCurrentStatus(config):
    """ Gather the current state of the station: disk space, camera reachability, next capture time.

    Arguments:
        config: [Config] The station configuration.

    Return:
        [dict] The current status values, None for those which could not be determined.
    """

    status = {}

    # Free disk space in the data directory
    data_dir = os.path.expanduser(config.data_dir)
    try:
        usage = shutil.disk_usage(data_dir)
        status['disk_free_gb'] = usage.free/(1024**3)
        status['disk_total_gb'] = usage.total/(1024**3)
    except OSError:
        status['disk_free_gb'] = None
        status['disk_total_gb'] = None

    # Camera reachability - only for IP cameras where an IP can be extracted from the device string
    camera_ip_match = re.search(r'(?:\d{1,3}\.){3}\d{1,3}', str(config.deviceID))
    if camera_ip_match is not None:
        status['camera_ip'] = camera_ip_match.group()
        status['camera_reachable'] = pingOnce(status['camera_ip'])
    else:
        status['camera_ip'] = None
        status['camera_reachable'] = None

    # The next capture, scheduled as StartCapture does (captureDuration with the station location), in naive UTC.
    #   In continuous capture the camera records all the time
    status['continuous_capture'] = capturesByDay(config)
    try:
        start_time, duration = captureDuration(config.latitude, config.longitude, config.elevation)

        # A start of True means that the capture window is open now; the duration is then what is left of it
        if start_time is True:
            status['next_capture_start'] = "now (in the capture window)"
        elif hasattr(start_time, 'strftime'):
            status['next_capture_start'] = start_time.strftime("%Y-%m-%d %H:%M:%S")
        else:
            status['next_capture_start'] = str(start_time)

        status['next_capture_duration_hrs'] = duration/3600 if duration is not None else None

    except Exception:
        status['next_capture_start'] = None
        status['next_capture_duration_hrs'] = None

    return status


def formatReport(config, record, status, unfinished=None):
    """ Format the status report as text.

    Arguments:
        config: [Config] The station configuration.
        record: [dict or None] The record of the last night (see getLastNightReport).
        status: [dict] The current state (see getCurrentStatus).

    Keyword arguments:
        unfinished: [str or None] The latest night whose summary is not finalized (see readObservationRecords).
            None by default.

    Return:
        [str] The report.
    """

    def _get(key):
        """ A value of the record of the last night as text, n/a if it is missing. """

        if record is None:
            return 'n/a'
        value = record.get(key)
        return 'n/a' if value in (None, '') else str(value)

    # Header
    lines = []
    lines.append("="*60)
    lines.append("RMS station status - {:s}".format(config.stationID))
    lines.append("="*60)

    # The last night, from the observation summary

    if record is None:
        lines.append("")
        lines.append("No observation data yet - the station hasn't completed a night.")
        lines.append("")

    else:
        lines.append("")
        lines.append("Last night: {:s}".format(os.path.basename(_get('night_data_dir'))))
        lines.append("  FF files captured:      {:s} of {:s} expected".format(
            _get('total_fits'), _get('total_expected_fits')))
        lines.append("  Lost capture time:      {:s}".format(_get('fits_file_shortfall_as_time')))
        lines.append("  First / last FF:        {:s} / {:s}".format(
            _get('time_first_fits_file'), _get('time_last_fits_file')))
        lines.append("  First / last detection: {:s} / {:s}".format(
            _get('time_first_detection'), _get('time_last_detection')))
        lines.append("  Days since detection:   {:s}".format(_get('days_since_last_detection')))
        lines.append("  Tracebacks in log:      {:s}".format(_get('traceback_count')))
        lines.append("  Time sync:              {:s} (source: {:s}, offset {:s} ms)".format(
            _get('clock_synchronized'), _get('clock_measurement_source'), _get('clock_ahead_ms')))
        lines.append("  Repo lag behind remote: {:s} days".format(_get('repository_lag_remote_days')))
        lines.append("  Camera pointing:        az {:s}, alt {:s}, FOV {:s}x{:s} deg".format(
            _get('camera_pointing_az'), _get('camera_pointing_alt'),
            _get('camera_fov_h'), _get('camera_fov_v')))
        lines.append("")

    # The current state of the station
    lines.append("Current state:")

    if unfinished:
        lines.append("  Unfinished night:       {:s} (summary not finalized yet)".format(os.path.basename(unfinished)))

    if status['disk_free_gb'] is not None:
        lines.append("  Disk free:              {:.1f} GB of {:.1f} GB ({:s})".format(
            status['disk_free_gb'], status['disk_total_gb'], config.data_dir))
    else:
        lines.append("  Disk free:              n/a (data directory not found)")

    if status['camera_ip'] is not None:
        lines.append("  Camera:                 {:s} ({:s})".format(
            "reachable" if status['camera_reachable'] else "NOT REACHABLE", status['camera_ip']))
    else:
        lines.append("  Camera:                 n/a (no IP camera configured)")

    if status.get('continuous_capture'):
        lines.append("  Capture:                continuous")

    if status['next_capture_start'] is not None:
        duration = status['next_capture_duration_hrs']
        lines.append("  Next capture:           {:s} (UTC), {:s}".format(status['next_capture_start'],
            "{:.1f} h".format(duration) if duration is not None else "duration n/a"))
    else:
        lines.append("  Next capture:           n/a")

    lines.append("="*60)

    return "\n".join(lines)


if __name__ == "__main__":

    arg_parser = argparse.ArgumentParser(description="""Print a headless station health report - how \
the last night went (capture completeness, detections, errors) and the current station state (disk, \
camera, next capture). Works over SSH, no display needed.""")

    addConfigArgument(arg_parser)

    arg_parser.add_argument('-j', '--json', action="store_true",
        help="Output the report as JSON for use in scripts.")

    arg_parser.add_argument('-l', '--live', action="store_true",
        help="""Show a live full-screen view of the station (what it does now, the sky conditions, capture, \
detection, upload, system, log), refreshed every few seconds; q quits. Without -c on a multi-camera station \
(~/source/Stations/*) it shows one row per camera; ? or h explains the screen. It only reads files and never \
takes a lock.""")

    arg_parser.add_argument('-i', '--interval', metavar='SECONDS', type=float, default=None,
        help="Refresh interval of the live view in seconds. 5 by default.")

    arg_parser.add_argument('--once', action="store_true",
        help="With --live, print the screen once as plain text and exit (e.g. into a file).")

    arg_parser.add_argument('--no-colour', '--no-color', dest='no_colour', action="store_true",
        help="Live view without colours.")

    arg_parser.add_argument('--ascii', action="store_true",
        help="Live view with plain ASCII marks and rules, for a terminal which can't show Unicode.")

    cml_args = arg_parser.parse_args()


    ### The live view ###

    if cml_args.live:

        from Utils import StationStatusLive

        # The cameras: the given config, else every camera of a multi-camera station, else the default config
        config_paths = [cml_args.config] if cml_args.config else StationStatusLive.stationConfigs()
        if config_paths:
            configs = [loadConfig(path) for path in config_paths]
        else:
            configs = [loadConfig(None)]

        # ASCII when asked for, else Unicode if the output can show it
        unicode_ok = False if cml_args.ascii else None

        # Without a terminal (e.g. into a file) the screen is printed once, without colours
        if cml_args.once or (not sys.stdout.isatty()):
            print(StationStatusLive.renderOnce(configs, colour=False, unicode_ok=unicode_ok))

        else:
            colour = (not cml_args.no_colour) and (os.environ.get('TERM') != "dumb") \
                and ('NO_COLOR' not in os.environ)
            StationStatusLive.runLive(configs, interval=cml_args.interval or StationStatusLive.REFRESH_INTERVAL,
                                      colour=colour, unicode_ok=unicode_ok)

        sys.exit(0)

    ### Load the config and collect the report ###

    def _collect():
        """ Load the config and collect the report. """

        config = loadConfig(cml_args.config)
        record, unfinished = readObservationRecords(config)
        status = getCurrentStatus(config)

        return config, record, unfinished, status

    # With --json, keep stdout parseable: the config loading and the scheduling (e.g. the search for the next sunset
    #   in polar day) print messages, which go to stderr instead
    if cml_args.json:
        with contextlib.redirect_stdout(sys.stderr):
            config, record, unfinished, status = _collect()
    else:
        config, record, unfinished, status = _collect()


    ### Print the report ###

    if cml_args.json:
        print(json.dumps({'station_id': config.stationID, 'last_night': record, 'unfinished_night': unfinished,
                          'current': status}, indent=4, sort_keys=True, default=str))

    else:
        print(formatReport(config, record, status, unfinished=unfinished))
