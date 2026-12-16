""" Access to a station's RMS data using its configuration. """

import argparse
import bisect
import contextlib
import configparser
import datetime
import functools
from html.parser import HTMLParser
import json
import math
import numbers
import os
import re
import shutil
import sys
import tarfile
import tempfile
import urllib.request

import cv2
import numpy as np
import RMS.ConfigReader as cr
from RMS.Astrometry.ApplyAstrometry import raDecToXYPP, xyToAltAzPP, xyToRaDecPP
from RMS.Astrometry.Conversions import AER2ECEF, datetime2JD, latLonAlt2ECEF
from RMS.Formats import FRbin
from RMS.Formats.FFfile import filenameToDatetime, validFFName
from RMS.Formats.FRbin import validFRName
from RMS.Formats.FrameTimes import alignCaptureTimes, findCaptureTimeSources, parseCaptureVideoName, \
    parseTimelapseName, readCaptureTimes, readJSONFrameTimes, readVideoTimestamps
from RMS.Formats.Platepar import Platepar
from RMS.Logger import getLogger
from RMS.Math import angularSeparationDeg, vectorIntersectsPyramid
from Utils.GenerateTimelapse import IMAGE_PATTERN, timestampFromFrameName


log = getLogger("rmslogger")

_SESSION_NAME = re.compile(r"^(?P<station>.+?)_(?P<time>\d{8}_\d{6}_\d{3,6})(?:_detected)?$")
_DAY_NAME = re.compile(r"^\d{8}-\d{3}$")
_HOUR_NAME = re.compile(r"^\d{8}-\d{3}_\d{2}$")
_TRAJECTORY_SUMMARIES_URL = "https://globalmeteornetwork.org/data/traj_summary_data/daily/"
_FF_FRAME_COUNT = 256


def _retrievalFailures(empty_result):
    """ Log expected retrieval errors and return a fresh, correctly shaped result. """
    def decorate(function):
        @functools.wraps(function)
        def guarded(*args, **kwargs):
            try:
                return function(*args, **kwargs)
            except (OSError, ValueError, TypeError, LookupError, OverflowError,
                    configparser.Error, tarfile.TarError, cv2.error) as error:
                log.warning("%s failed: %s", function.__name__, error, exc_info=True)
                return empty_result()
        return guarded
    return decorate


class RMS_data:
    """ Provide access to the data belonging to a configured station. """

    def __init__(self, sys_con):
        """ Initialise access to the station's data.

        Arguments:
            sys_con: [Config or str or PathLike] Configuration object, configuration file path,
                or directory containing a .config file.
        """

        if isinstance(sys_con, (str, os.PathLike)):
            path = os.path.abspath(os.path.expanduser(os.fsdecode(sys_con)))
            if os.path.isdir(path):
                path = os.path.join(path, ".config")
            with open(path, "rb"):
                pass
            sys_con = cr.parse(path)
        elif not isinstance(sys_con, cr.Config):
            raise TypeError("sys_con must be an RMS Config object or a path to a configuration file")

        self.sys_con = sys_con

    @staticmethod
    def latLonAlt2ECEFDeg(lat, lon, h):
        """ Convert latitude/longitude in degrees and WGS84 height in metres to ECEF. """
        return latLonAlt2ECEF(np.radians(lat), np.radians(lon), h)

    @staticmethod
    def ppToECEF(pp):
        """ Return the station's ECEF position from a platepar. """
        return np.array(RMS_data.latLonAlt2ECEFDeg(pp.lat, pp.lon, pp.elev))

    @staticmethod
    def ppToPyramid(pp):
        """ Return the ECEF apex and corner points of a platepar's field of view. """
        apex = RMS_data.ppToECEF(pp)
        corners_x = [0, pp.X_res, pp.X_res, 0]
        corners_y = [0, 0, pp.Y_res, pp.Y_res]
        elevations, azimuths = xyToAltAzPP(corners_x, corners_y, pp)
        corners = np.array(AER2ECEF(azimuths, elevations, 1, pp.lat, pp.lon, pp.elev)).T
        return apex, corners

    @_retrievalFailures(lambda: ([], None, None))
    def findFilesByTime(self, time, tolerance):
        """ Find observation files whose estimated coverage overlaps a UTC time window.

        Searches FF/FR files in captured and archived sessions, raw videos and saved
        frames in their hourly directories, and frame timelapse archives. Per-session configs supply FPS and video
        duration; if missing, the system config is used with a warning. FF/FR coverage
        is estimated as 256/fps seconds and video coverage as raw_video_duration;
        saved frames are treated as instants. These are estimates, not measured durations.
        Timelapse archive names give their first and last frame times to whole seconds.

        For each directory tree, scan directories starting within the window, the last
        before it, and the first after it. Files extending across more than one earlier
        directory may therefore be missed.

        The config comes from the newest session starting no later than the end of
        the window, or the nearest later session if none is available. The system
        config is used when no session config exists. The platepar is the newest
        reference time at or before the window centre from the system platepar and
        the nearest earlier session with an eligible platepar. It is not necessarily
        the newest across all earlier sessions. If no prior platepar exists, the
        available platepar with the earliest reference time is used instead.

        Arguments:
            time: [datetime or str] Centre of the window. Strings use YYYYMMDD_HHMMSS.
                Naive datetimes and strings are UTC.
            tolerance: [int or float] Non-negative, finite number of seconds on either side of time.

        Return:
            [tuple] (files, config_path, platepar_path). Files are sorted absolute paths,
                one per basename. Captured files are preferred over archived files.
                Metadata paths are absolute, or None if unavailable. On retrieval
                failure returns ([], None, None) and logs a warning.
        """

        time = _utcNaive(time)
        if isinstance(tolerance, bool) or not isinstance(tolerance, numbers.Real):
            raise TypeError("tolerance must be a number of seconds")
        if not math.isfinite(tolerance) or tolerance < 0:
            raise ValueError("tolerance must be non-negative and finite")
        try:
            delta = datetime.timedelta(seconds=tolerance)
            start, end = time - delta, time + delta
        except OverflowError as error:
            raise ValueError("tolerance exceeds the supported datetime range") from error

        root = os.path.abspath(os.path.expanduser(self.sys_con.data_dir))
        captured = os.path.join(root, os.path.expanduser(self.sys_con.captured_dir))
        archived = os.path.join(root, os.path.expanduser(self.sys_con.archived_dir))
        frame_root = os.path.join(root, os.path.expanduser(self.sys_con.frame_dir))
        video_root = os.path.join(root, os.path.expanduser(self.sys_con.video_dir))

        captured_sessions = _sessions(captured, self.sys_con.stationID)
        archived_sessions = _sessions(archived, self.sys_con.stationID)
        session_dirs = {}
        for timestamp, path in captured_sessions + archived_sessions:
            session_dirs.setdefault(timestamp, []).append(path)
        session_times = sorted(session_dirs)
        obs_configs = {}

        def observationConfig(timestamp, preferred_directory=None):
            """ Find the config from the latest session at or before a file time. """
            index = bisect.bisect_right(session_times, timestamp) - 1
            session_time = session_times[index] if index >= 0 else None
            key = (session_time, preferred_directory)
            if key not in obs_configs:
                obs_configs[key] = _observationConfig(self.sys_con, session_dirs, session_time,
                                                       preferred_directory)
            return obs_configs[key]

        matches = {}
        for sessions in (captured_sessions, archived_sessions):
            for session_time, directory in _neighbouringDirectories(sessions, start, end):
                obs_con = observationConfig(session_time, preferred_directory=directory)
                fps = float(obs_con.fps)
                if not math.isfinite(fps) or fps <= 0:
                    raise ValueError("Invalid observation FPS for {}".format(directory))
                duration = datetime.timedelta(seconds=_FF_FRAME_COUNT/fps)
                for entry in _files(directory):
                    name = entry.name
                    if not (validFFName(name) or validFRName(name)):
                        continue
                    if not name.startswith(("FF_" + self.sys_con.stationID + "_",
                                            "FR_" + self.sys_con.stationID + "_")):
                        continue
                    try:
                        timestamp = filenameToDatetime(name)
                    except (ValueError, IndexError):
                        log.warning("Invalid observation filename: %s", entry.path)
                        continue
                    if timestamp <= end and timestamp + duration >= start:
                        matches.setdefault(name, os.path.abspath(entry.path))

        frame_directories = _neighbouringDirectories(_hourDirectories(frame_root), start, end)

        def addFrameArchive(entry):
            """ Add an archive if its named time range overlaps the window. """
            if not entry.name.endswith("_frames_timelapse.tar"):
                return
            archive = parseTimelapseName(entry.name)
            if archive is None:
                log.warning("Invalid frame timelapse archive name: %s", entry.path)
                return
            station, archive_start, archive_end = archive
            if archive_end < archive_start:
                log.warning("Invalid frame timelapse archive time range: %s", entry.path)
                return
            # The last frame's milliseconds are omitted from the archive name.
            archive_end += datetime.timedelta(microseconds=999999)
            if station == self.sys_con.stationID and archive_start <= end and archive_end >= start:
                matches.setdefault(entry.name, os.path.abspath(entry.path))

        if os.path.isdir(frame_root):
            for entry in _files(frame_root):
                addFrameArchive(entry)

        for timestamp, directory in frame_directories:
            for entry in _files(directory):
                addFrameArchive(entry)
                match = IMAGE_PATTERN.match(entry.name)
                if match is None or match.group("station") != self.sys_con.stationID:
                    continue
                try:
                    frame_time = timestampFromFrameName(entry.name)
                except ValueError:
                    log.warning("Invalid frame filename: %s", entry.path)
                    continue
                if start <= frame_time <= end:
                    matches.setdefault(entry.name, os.path.abspath(entry.path))

        for timestamp, directory in _neighbouringDirectories(_hourDirectories(video_root), start, end):
            for entry in _files(directory):
                if (not entry.name.startswith(self.sys_con.stationID + "_")
                        or not entry.name.endswith("_video.mkv")):
                    continue
                video_time = parseCaptureVideoName(entry.name)
                if video_time is None or video_time > end:
                    continue
                obs_con = observationConfig(video_time)
                duration = float(obs_con.raw_video_duration)
                if not math.isfinite(duration) or duration < 0:
                    raise ValueError("Invalid observation video duration for {}".format(entry.path))
                if video_time + datetime.timedelta(seconds=duration) >= start:
                    matches.setdefault(entry.name, os.path.abspath(entry.path))

        config_path = _selectObservationConfig(self.sys_con, session_dirs, end)
        platepar_path = _selectObservationPlatepar(self.sys_con, session_dirs, time)
        return sorted(matches.values()), config_path, platepar_path

    @_retrievalFailures(list)
    def filterByTrajectory(self, files, start, end, platepar_path):
        """ Retain files whose observation-time FoV intersects a trajectory.

        The platepar selected by findFilesByTime is used for the entire query window.
        A missing or invalid platepar produces an empty result and a warning.

        Arguments:
            files: [iterable] File list returned by findFilesByTime.
            start: [sequence] Trajectory start (latitude degrees, longitude degrees,
                WGS84 height metres).
            end: [sequence] Trajectory end in the same units.
            platepar_path: [str or PathLike] Platepar path returned by findFilesByTime.

        Return:
            [list] Input paths if the FoV intersects the trajectory, otherwise an empty list.
        """
        points = []
        for point in (start, end):
            coordinates = np.asarray(point, dtype=float)
            if coordinates.shape != (3,) or not np.all(np.isfinite(coordinates)):
                raise ValueError("trajectory endpoints must contain three finite coordinates")
            if not -90 <= coordinates[0] <= 90:
                raise ValueError("trajectory latitude must be between -90 and 90 degrees")
            points.append(self.latLonAlt2ECEFDeg(*coordinates))

        if platepar_path is None:
            raise FileNotFoundError("No observation platepar available for trajectory filtering")
        pp_path = os.path.abspath(os.path.expanduser(os.fsdecode(platepar_path)))
        obs_pp = Platepar()
        if not obs_pp.read(pp_path):
            raise FileNotFoundError("Cannot read observation platepar: {}".format(pp_path))
        apex, corners = self.ppToPyramid(obs_pp)
        directions = corners - apex
        normals = np.cross(directions, np.roll(directions, -1, axis=0))
        forward = np.mean(directions, axis=0)
        if (not np.all(np.isfinite(apex)) or not np.all(np.isfinite(corners))
                or np.linalg.norm(forward) == 0
                or np.any(np.linalg.norm(normals, axis=1) == 0)
                or np.any(np.abs(normals.dot(forward)) < 1e-12)):
            raise ValueError("Invalid FoV geometry in platepar: {}".format(pp_path))
        return list(files) if vectorIntersectsPyramid(points[0], points[1], apex, corners) else []

    @_retrievalFailures(list)
    def filterByRaDec(self, files, ra, dec, platepar_path):
        """ Retain files containing a J2000 sky position.

        Tests every video frame and every FF/FR frame. Capture video timestamps
        come from the video; timelapse archive timestamps come from its JSON.
        FF files are assumed to contain 256 frames. FF and FR use capture
        timestamps where available, otherwise estimated times using the observation
        FPS. FR frames are tested against their
        actual crop bounds. Projected points must also fall within the angular
        radius from the image centre to its furthest corner, at the frame time.
        Unreadable files are skipped with a warning.

        Arguments:
            files: [iterable] Observation file paths.
            ra: [float] J2000 right ascension in degrees, in [0, 360).
            dec: [float] J2000 declination in degrees, in [-90, 90].
            platepar_path: [str or PathLike] Observation platepar path.

        Return:
            [list] Matching input paths, in input order.
        """
        ra, dec = float(ra), float(dec)
        if not math.isfinite(ra) or not 0 <= ra < 360 or not math.isfinite(dec) or not -90 <= dec <= 90:
            raise ValueError("RA must be in [0, 360) and Dec in [-90, 90], both finite")
        if platepar_path is None:
            raise FileNotFoundError("No observation platepar available for RA/Dec filtering")
        obs_pp = Platepar()
        if not obs_pp.read(os.path.expanduser(os.fsdecode(platepar_path))):
            raise FileNotFoundError("Cannot read observation platepar: {}".format(platepar_path))
        if obs_pp.X_res <= 0 or obs_pp.Y_res <= 0:
            raise ValueError("Invalid platepar image dimensions")

        root = os.path.abspath(os.path.expanduser(self.sys_con.data_dir))
        sessions = (_sessions(os.path.join(root, os.path.expanduser(self.sys_con.captured_dir)),
                              self.sys_con.stationID)
                    + _sessions(os.path.join(root, os.path.expanduser(self.sys_con.archived_dir)),
                                self.sys_con.stationID))
        session_dirs = {}
        for timestamp, directory in sessions:
            session_dirs.setdefault(timestamp, []).append(directory)
        session_times = sorted(session_dirs)
        configs = {}

        def fpsFor(path, timestamp):
            """ Get the observation FPS for a capture file. """
            directory = os.path.dirname(os.path.abspath(path))
            matching = next((t for t, d in sessions if os.path.abspath(d) == directory), None)
            index = bisect.bisect_right(session_times, timestamp) - 1
            session_time = matching if matching is not None else (session_times[index] if index >= 0 else None)
            key = (session_time, directory)
            if key not in configs:
                configs[key] = _observationConfig(self.sys_con, session_dirs, session_time, directory)
            fps = float(configs[key].fps)
            if not math.isfinite(fps) or fps <= 0:
                raise ValueError("Invalid observation FPS for {}".format(path))
            return fps

        def inFov(times, bounds=None):
            """ Project batches of frame times and test their image or crop bounds. """
            for offset in range(0, len(times), 4096):
                batch = times[offset:offset + 4096]
                jd = np.array([datetime2JD(t) for t in batch], dtype=np.float64)
                x, y = raDecToXYPP(np.full(len(batch), ra), np.full(len(batch), dec), jd, obs_pp)
                if bounds is None:
                    inside = (x >= 0) & (x < obs_pp.X_res) & (y >= 0) & (y < obs_pp.Y_res)
                else:
                    b = np.asarray(bounds[offset:offset + len(batch)])
                    inside = ((x >= b[:, 0]) & (x < b[:, 1]) & (y >= b[:, 2]) & (y < b[:, 3])
                              & (x >= 0) & (x < obs_pp.X_res) & (y >= 0) & (y < obs_pp.Y_res))
                if np.any(inside):
                    candidate_jd = jd[inside]
                    count = len(candidate_jd)
                    x_points = np.tile([obs_pp.X_res/2, 0, obs_pp.X_res, obs_pp.X_res, 0], count)
                    y_points = np.tile([obs_pp.Y_res/2, 0, 0, obs_pp.Y_res, obs_pp.Y_res], count)
                    _, sky_ra, sky_dec, _ = xyToRaDecPP(
                        np.repeat(candidate_jd, 5), x_points, y_points, None, obs_pp,
                        extinction_correction=False, jd_time=True)
                    sky_ra, sky_dec = sky_ra.reshape(-1, 5), sky_dec.reshape(-1, 5)
                    radius = np.max(angularSeparationDeg(
                        sky_ra[:, :1], sky_dec[:, :1], sky_ra[:, 1:], sky_dec[:, 1:]), axis=1)
                    distance = angularSeparationDeg(sky_ra[:, 0], sky_dec[:, 0], ra, dec)
                    if not np.all(np.isfinite(radius) & np.isfinite(distance)):
                        raise ValueError("Invalid FoV sky coordinates")
                    if np.any(distance <= radius + 1e-6):
                        return True
            return False

        def captureFrameTimes(path, start, fps, count):
            end = start + datetime.timedelta(seconds=count/fps)
            sources = findCaptureTimeSources(
                path, start, end,
                data_dirs=(self.sys_con.video_dir, self.sys_con.captured_dir, self.sys_con.archived_dir),
                times_dir=self.sys_con.times_dir)
            actual = {}
            if sources:
                try:
                    actual = alignCaptureTimes(readCaptureTimes(sources), start, count)
                except (OSError, ValueError, TypeError, LookupError, OverflowError, tarfile.TarError) as error:
                    log.warning("Cannot use capture times for %s: %s", path, error)
            if len(actual) < count:
                log.warning("Using estimated frame times for %s where capture times are unavailable", path)
            times = []
            anchor_index, anchor_time = 0, start
            for i in range(count):
                if i in actual:
                    anchor_index, anchor_time = i, actual[i]
                times.append(anchor_time + datetime.timedelta(seconds=(i - anchor_index)/fps))
            return times

        result = []
        for original in files:
            path = os.fsdecode(original)
            name = os.path.basename(path)
            try:
                if not os.path.isfile(path):
                    raise OSError("Observation file does not exist or is not a regular file")
                match = IMAGE_PATTERN.fullmatch(name)
                if match is not None:
                    if match.group("station") != self.sys_con.stationID:
                        raise ValueError("Image belongs to a different station")
                    times, bounds = [timestampFromFrameName(name)], None
                elif validFFName(name) or validFRName(name):
                    if not name.startswith(("FF_" + self.sys_con.stationID + "_",
                                            "FR_" + self.sys_con.stationID + "_")):
                        raise ValueError("File belongs to a different station")
                    start = filenameToDatetime(name)
                    fps = fpsFor(path, start)
                    if validFFName(name):
                        times = captureFrameTimes(path, start, fps, _FF_FRAME_COUNT)
                        bounds = None
                    else:
                        fr = FRbin.read(os.path.dirname(path), name)
                        indices, bounds = [], []
                        for line in range(fr.lines):
                            for i in range(fr.frameNum[line]):
                                indices.append(fr.t[line][i])
                                x, y, size = fr.xc[line][i], fr.yc[line][i], fr.size[line][i]
                                bounds.append((int(x - size//2), int(x + size//2),
                                               int(y - size//2), int(y + size//2)))
                        all_times = captureFrameTimes(path, start, fps, max(indices) + 1) if indices else []
                        times = [all_times[i] for i in indices]
                elif name.endswith("_frames_timelapse.tar"):
                    parsed = parseTimelapseName(name)
                    if parsed is None or parsed[0] != self.sys_con.stationID:
                        raise ValueError("Invalid station timelapse archive")
                    prefix = name[:-len("frames_timelapse.tar")]
                    expected = prefix + "frametimes.json"
                    expected_video = prefix + "frames_timelapse.mp4"
                    with tarfile.open(path, "r:*") as archive:
                        members = {}
                        for member in archive:
                            member_name = os.path.basename(member.name)
                            if member_name in (expected, expected_video):
                                if member_name in members or not member.isfile():
                                    raise ValueError("Invalid or duplicate timelapse member")
                                members[member_name] = member
                        if set(members) != {expected, expected_video}:
                            raise ValueError("Timelapse archive must contain its video and frame times")
                        with tempfile.TemporaryDirectory(prefix="rms-frame-times-") as directory:
                            json_path = os.path.join(directory, expected)
                            with archive.extractfile(members[expected]) as source, open(json_path, "wb") as target:
                                shutil.copyfileobj(source, target)
                            frame_times, invalid = readJSONFrameTimes(json_path)
                    if invalid or not frame_times:
                        raise ValueError("Invalid or empty timelapse frame times")
                    times, bounds = list(frame_times.values()), None
                else:
                    start = parseCaptureVideoName(name)
                    if start is None or not name.startswith(self.sys_con.stationID + "_"):
                        raise ValueError("Unrecognised observation filename")
                    offsets = readVideoTimestamps(path)
                    times = [start + datetime.timedelta(seconds=float(offset)) for offset in offsets]
                    bounds = None
                if inFov(times, bounds):
                    result.append(original)
            except (OSError, ValueError, TypeError, LookupError, OverflowError,
                    configparser.Error, tarfile.TarError, cv2.error) as error:
                log.warning("Cannot filter %s by RA/Dec: %s", path, error)
        return result

    def extractTimelapseFrames(self, files, start, end, output_dir):
        """ Replace timelapse archives in a file list with reconstructed frames in a UTC window.

        Archives contain a video and a frame-index-to-timestamp JSON file. Extracted JPGs
        have the station, timestamp and day/night suffix from the original filenames.
        Their pixels come from the compressed timelapse and include its timestamp overlay;
        they are not the original images. Existing destination files are reused.
        For each archive, include the nearest frame before the window and the
        nearest frame after it, when available.

        Arguments:
            files: [list] File list returned by findFilesByTime.
            start: [datetime or str] Inclusive window start; strings use YYYYMMDD_HHMMSS.
            end: [datetime or str] Inclusive window end; strings use YYYYMMDD_HHMMSS.
            output_dir: [str or PathLike] Directory for reconstructed JPG files.

        Return:
            [list] Input paths with each timelapse archive replaced by matching frame paths.
                Returns an empty list and logs a warning on failure.
        """
        return extractTimelapseFrames(files, start, end, output_dir)


    @_retrievalFailures(list)
    def prepareFilesForOutput(self, files, start, end, output_dir, config_path=None, platepar_path=None):
        """ Copy selected files and reconstruct timelapse frames in an output directory.

        Ordinary files are copied before extracting frames so originals take precedence.
        Existing destination files are reused without overwriting. Reconstructed frames
        come from the compressed timelapse and include its timestamp overlay.
        Selected config and platepar files replace existing files of the same name.

        Arguments:
            files: [iterable] File list returned by findFilesByTime.
            start: [datetime or str] Inclusive UTC window start.
            end: [datetime or str] Inclusive UTC window end.
            output_dir: [str or PathLike] Destination directory, created if necessary.

        Keyword arguments:
            config_path: [str or PathLike or None] Selected observation config.
            platepar_path: [str or PathLike or None] Selected observation platepar.

        Return:
            [list] Sorted, unique paths to the files in the destination directory.
                On failure, returns an empty list and logs a warning; files already
                copied remain in the destination.
        """
        start = _utcNaive(start)
        end = _utcNaive(end)
        if end < start:
            raise ValueError("end must not be before start")
        output_dir = os.path.abspath(os.path.expanduser(os.fsdecode(output_dir)))
        ordinary, archives = [], []
        for path in files:
            path = os.fsdecode(path)
            if path.endswith("_frames_timelapse.tar"):
                archives.append(path)
            else:
                ordinary.append(path)

        os.makedirs(output_dir, exist_ok=True)
        metadata_names = set()
        metadata = []
        for label, path in (("configuration", config_path), ("platepar", platepar_path)):
            if path is None:
                log.warning("No selected %s to copy to %s", label, output_dir)
                continue
            name = os.path.basename(os.fsdecode(path))
            if name in metadata_names:
                raise ValueError("Selected metadata files have the same basename: {}".format(name))
            metadata_names.add(name)
            metadata.append(path)
        if any(os.path.basename(path) in metadata_names for path in ordinary):
            raise ValueError("Observation file conflicts with selected metadata in {}".format(output_dir))
        for path in metadata:
            _copyMetadataFile(path, output_dir)
        copied = _copySelectedFiles(ordinary, output_dir)
        extracted = _extractTimelapseFiles(archives, start, end, output_dir)
        return sorted(set(copied + extracted))


    @_retrievalFailures(lambda: ([], None, None, None, None))
    def findFilesByUTI(self, uti):
        """ Find observation files for a unique trajectory identifier.

        The daily summaries are grouped by solar longitude, not calendar day, so
        summaries dated on the UTC day and its neighbours are searched. The reported
        beginning time is the centre of the window and the duration in seconds is
        the tolerance on each side.

        Arguments:
            uti: [str] Unique trajectory identifier.

        Return:
            [tuple] (files, config_path, platepar_path, time, tolerance), where time
                is a naive UTC datetime and tolerance is in seconds. On retrieval
                failure returns ([], None, None, None, None) and logs a warning.
        """
        if not isinstance(uti, str) or re.fullmatch(r"\d{14}_[A-Za-z0-9]+", uti) is None:
            raise ValueError("Invalid unique trajectory identifier: {}".format(uti))
        try:
            uti_time = datetime.datetime.strptime(uti[:14], "%Y%m%d%H%M%S")
        except ValueError as error:
            raise ValueError("Invalid unique trajectory identifier time: {}".format(uti)) from error

        class SummaryLinks(HTMLParser):
            """ Collect daily summary file names from the directory listing. """
            def __init__(self):
                super().__init__()
                self.names = set()

            def handle_starttag(self, tag, attrs):
                if tag == "a":
                    href = dict(attrs).get("href", "")
                    if re.fullmatch(r"traj_summary_\d{8}_solrange_[0-9.]+-[0-9.]+\.txt", href):
                        self.names.add(href)

        with urllib.request.urlopen(_TRAJECTORY_SUMMARIES_URL, timeout=30) as response:
            listing = response.read().decode("utf-8")
        links = SummaryLinks()
        links.feed(listing)
        dates = [(uti_time + datetime.timedelta(days=offset)).strftime("%Y%m%d") for offset in (0, -1, 1)]
        names = [name for date in dates for name in sorted(links.names)
                 if name[len("traj_summary_"):len("traj_summary_") + 8] == date]
        if not names:
            raise FileNotFoundError("No daily trajectory summaries found near {}".format(uti_time.date()))

        fields = ("LatBeg", "LonBeg", "HtBeg", "LatEnd", "LonEnd", "HtEnd", "Duration")
        trajectory = None
        for name in names:
            with urllib.request.urlopen(_TRAJECTORY_SUMMARIES_URL + name, timeout=30) as response:
                columns = None
                for raw_line in response:
                    line = raw_line.decode("utf-8-sig").strip()
                    if line.startswith("#"):
                        header = [value.strip() for value in line.lstrip("#").split(";")]
                        if header[0] == "Unique trajectory":
                            try:
                                columns = {field: header.index(field) for field in fields}
                                columns["time"] = header.index("Beginning") + 1
                            except ValueError as error:
                                raise ValueError("Missing trajectory summary column in {}".format(name)) from error
                        continue
                    if not line:
                        continue
                    row = [value.strip() for value in line.split(";")]
                    if row[0] != uti:
                        continue
                    if columns is None or max(columns.values()) >= len(row):
                        raise ValueError("Invalid trajectory summary row for {}".format(uti))
                    try:
                        time = datetime.datetime.fromisoformat(row[columns["time"]])
                        time = _utcNaive(time)
                        values = {field: float(row[columns[field]]) for field in fields}
                    except ValueError as error:
                        raise ValueError("Invalid trajectory data for {}".format(uti)) from error
                    if not all(math.isfinite(value) for value in values.values()) or values["Duration"] < 0:
                        raise ValueError("Invalid trajectory coordinates or duration for {}".format(uti))
                    trajectory = (time, values)
                    break
            if trajectory is not None:
                break
        if trajectory is None:
            raise LookupError("Trajectory {} not found in daily summaries".format(uti))

        time, values = trajectory
        start = (values["LatBeg"], values["LonBeg"], values["HtBeg"]*1000)
        end = (values["LatEnd"], values["LonEnd"], values["HtEnd"]*1000)
        tolerance = values["Duration"]
        delta = datetime.timedelta(seconds=tolerance)
        time - delta, time + delta
        files, obs_con_path, obs_pp_path = self.findFilesByTime(time, tolerance)
        files = self.filterByTrajectory(files, start, end, obs_pp_path)
        return files, obs_con_path, obs_pp_path, time, tolerance


@_retrievalFailures(list)
def extractTimelapseFrames(files, start, end, output_dir):
    """ Replace timelapse archives in a file list with reconstructed frames.

    Include frames within the window and the closest frame on either side from
    each archive, if available.

    Arguments:
        files: [iterable] File paths, including any timelapse archives.
        start: [datetime or str] Inclusive UTC window start.
        end: [datetime or str] Inclusive UTC window end.
        output_dir: [str or PathLike] Directory for reconstructed JPG files.

    Return:
        [list] Input paths with each timelapse archive replaced by matching frame paths.
            On failure returns an empty list and logs a warning.
    """
    return _extractTimelapseFiles(files, start, end, output_dir)


def _extractTimelapseFiles(files, start, end, output_dir):
    """ Replace archives with extracted frames, propagating errors to the caller. """
    start = _utcNaive(start)
    end = _utcNaive(end)
    if end < start:
        raise ValueError("end must not be before start")
    output_dir = os.path.abspath(os.path.expanduser(os.fsdecode(output_dir)))
    result = []
    for path in files:
        path = os.fsdecode(path)
        if not path.endswith("_frames_timelapse.tar"):
            result.append(path)
            continue
        os.makedirs(output_dir, exist_ok=True)
        result.extend(_extractTimelapseFrames(path, start, end, output_dir))
    return list(dict.fromkeys(result))


def _extractTimelapseFrames(archive_path, start, end, output_dir):
    """ Reconstruct selected frames from one timelapse archive. """
    archive_name = os.path.basename(archive_path)
    parsed = parseTimelapseName(archive_name)
    if parsed is None:
        raise ValueError("Invalid timelapse archive name: {}".format(archive_path))
    station = parsed[0]
    prefix = archive_name[:-len("frames_timelapse.tar")]
    expected_names = (prefix + "frames_timelapse.mp4", prefix + "frametimes.json")

    with tempfile.TemporaryDirectory(prefix=".rms-timelapse-", dir=output_dir) as temporary:
        with tarfile.open(archive_path, "r:*") as archive:
            members = {}
            for member in archive:
                name = os.path.basename(member.name)
                if name in expected_names:
                    if name in members or not member.isfile():
                        raise ValueError("Invalid or duplicate {} in {}".format(name, archive_path))
                    members[name] = member
            if set(members) != set(expected_names):
                raise ValueError("Timelapse archive must contain its video and frame times: {}".format(archive_path))

            # Copy only expected regular files, never archive-provided paths.
            json_path = os.path.join(temporary, expected_names[1])
            with archive.extractfile(members[expected_names[1]]) as source, open(json_path, "wb") as target:
                shutil.copyfileobj(source, target)
            frame_times, invalid = readJSONFrameTimes(json_path)
            if invalid:
                raise ValueError("Invalid frame times in {}: {}".format(archive_path, invalid[0]))
            with open(json_path, encoding="utf-8") as source:
                stamps = json.load(source)
            if not isinstance(stamps, dict):
                raise ValueError("Expected frame timestamp dictionary in {}".format(archive_path))

            in_window = {index for index, timestamp in frame_times.items() if start <= timestamp <= end}
            before = [(timestamp, index) for index, timestamp in frame_times.items() if timestamp < start]
            after = [(timestamp, index) for index, timestamp in frame_times.items() if timestamp > end]
            if before:
                in_window.add(max(before)[1])
            if after:
                in_window.add(min(after)[1])

            selected = []
            output_names = set()
            for key, stamp in stamps.items():
                index = int(key)
                if str(index) != key:
                    raise ValueError("Invalid frame index in {}: {}".format(archive_path, key))
                if index not in in_window:
                    continue
                name = "{}_{}.jpg".format(station, stamp)
                match = IMAGE_PATTERN.fullmatch(name)
                if match is None or match.group("station") != station or name in output_names:
                    raise ValueError("Invalid or duplicate frame filename in {}: {}".format(archive_path, name))
                output_names.add(name)
                selected.append((index, os.path.join(output_dir, name)))
            selected.sort()
            for _, path in selected:
                if os.path.lexists(path) and not os.path.isfile(path):
                    raise OSError("Frame destination is not a file: {}".format(path))
            pending = [(index, path) for index, path in selected if not os.path.exists(path)]
            if pending:
                with archive.extractfile(members[expected_names[0]]) as source, \
                        open(os.path.join(temporary, expected_names[0]), "wb") as target:
                    shutil.copyfileobj(source, target)
        if pending:
            video = cv2.VideoCapture(os.path.join(temporary, expected_names[0]))
            try:
                if not video.isOpened():
                    raise IOError("Cannot open timelapse video in {}".format(archive_path))
                frame_index = 0
                for index, path in pending:
                    while frame_index < index:
                        if not video.grab():
                            raise IOError("Cannot read frame {} in {}".format(index, archive_path))
                        frame_index += 1
                    ok, image = video.read()
                    if not ok:
                        raise IOError("Cannot read frame {} in {}".format(index, archive_path))
                    frame_index += 1
                    ok, encoded = cv2.imencode(".jpg", image)
                    if not ok:
                        raise IOError("Cannot encode frame {} in {}".format(index, archive_path))
                    try:
                        with open(path, "xb") as target:
                            try:
                                target.write(encoded.tobytes())
                            except OSError:
                                os.unlink(path)
                                raise
                    except FileExistsError:
                        if not os.path.isfile(path):
                            raise
            finally:
                video.release()
        return [path for _, path in selected]


def _utcNaive(value):
    """ Convert a datetime or YYYYMMDD_HHMMSS string to naive UTC. """
    if isinstance(value, str):
        if re.fullmatch(r"[0-9]{8}_[0-9]{6}", value) is None:
            raise ValueError("time strings must use YYYYMMDD_HHMMSS")
        try:
            return datetime.datetime.strptime(value, "%Y%m%d_%H%M%S")
        except ValueError as error:
            raise ValueError("invalid YYYYMMDD_HHMMSS time: {}".format(value)) from error
    if not isinstance(value, datetime.datetime):
        raise TypeError("time window endpoints must be datetime objects or YYYYMMDD_HHMMSS strings")
    if value.utcoffset() is not None:
        return value.astimezone(datetime.timezone.utc).replace(tzinfo=None)
    return value.replace(tzinfo=None)


def _directories(path):
    """ List child directories, treating an absent optional root as empty. """
    try:
        with os.scandir(path) as entries:
            return [(entry.name, entry.path) for entry in entries if entry.is_dir()]
    except FileNotFoundError:
        return []


def _files(path):
    """ List files in a selected directory. """
    with os.scandir(path) as entries:
        return [entry for entry in entries if entry.is_file()]


def _sessions(root, station):
    """ Find named station sessions and their start times. """
    sessions = []
    for name, path in _directories(root):
        match = _SESSION_NAME.match(name)
        if match is None or match.group("station") != station:
            continue
        try:
            timestamp = datetime.datetime.strptime(match.group("time"), "%Y%m%d_%H%M%S_%f")
        except ValueError:
            log.warning("Invalid session directory name: %s", path)
            continue
        sessions.append((timestamp, path))
    return sorted(sessions)


def _observationConfigPath(sys_con, session_dirs, session_time, preferred_directory=None):
    """ Find a session config, preferring the specified directory. """
    paths = list(session_dirs.get(session_time, []))
    if preferred_directory in paths:
        paths.remove(preferred_directory)
        paths.insert(0, preferred_directory)
    config_name = os.path.basename(sys_con.config_file_name)
    for path in paths:
        for name in dict.fromkeys((config_name, ".config")):
            config_path = os.path.join(path, name)
            if os.path.isfile(config_path):
                return os.path.abspath(config_path)
    return None


def _observationConfig(sys_con, session_dirs, session_time, preferred_directory=None):
    """ Load a session config, preferring the specified directory. """
    config_path = _observationConfigPath(sys_con, session_dirs, session_time, preferred_directory)
    if config_path is not None:
        return cr.parse(config_path)
    log.warning("No observation config found for session %s; using system config", session_time)
    return sys_con


def _selectObservationConfig(sys_con, session_dirs, end):
    """ Select the latest applicable session config, or the nearest later config. """
    times = sorted(session_dirs)
    split = bisect.bisect_right(times, end)
    for session_time in reversed(times[:split]):
        path = _observationConfigPath(sys_con, session_dirs, session_time)
        if path is not None:
            return path
    for session_time in times[split:]:
        path = _observationConfigPath(sys_con, session_dirs, session_time)
        if path is not None:
            log.warning("No prior observation config for %s; using nearest later config %s", end, path)
            return path
    path = os.path.abspath(os.path.expanduser(sys_con.config_file_name))
    if os.path.isfile(path):
        log.warning("No session config found for %s; using system config %s", end, path)
        return path
    log.warning("No configuration file found for observation window")
    return None


def _selectObservationPlatepar(sys_con, session_dirs, event_time):
    """ Select a prior platepar, or the earliest available if none predates the event. """
    selected_path, selected_jd = None, None
    earliest_path, earliest_jd = None, None
    event_jd = datetime2JD(event_time)
    seen = set()

    def consider(path, use_flat):
        """ Track the newest prior and earliest available candidates. """
        nonlocal selected_path, selected_jd, earliest_path, earliest_jd
        path = os.path.abspath(os.path.expanduser(path))
        if path in seen or not os.path.isfile(path):
            return False
        seen.add(path)
        obs_pp = Platepar()
        if not obs_pp.read(path, use_flat=use_flat):
            raise OSError("Cannot read observation platepar: {}".format(path))
        reference_jd = obs_pp.JD
        if not math.isfinite(reference_jd):
            raise ValueError("Invalid reference time in platepar: {}".format(path))
        if earliest_jd is None or reference_jd < earliest_jd:
            earliest_path, earliest_jd = path, reference_jd
        if reference_jd > event_jd:
            return False
        if selected_jd is None or reference_jd > selected_jd:
            selected_path, selected_jd = path, reference_jd
        return True

    consider(os.path.join(sys_con.config_file_path, sys_con.platepar_name), sys_con.use_flat)
    for session_time in reversed(sorted(t for t in session_dirs if t <= event_time)):
        found = False
        for directory in session_dirs[session_time]:
            obs_con = _observationConfig(sys_con, session_dirs, session_time, directory)
            path = os.path.join(directory, obs_con.platepar_name)
            found = consider(path, obs_con.use_flat) or found
        if found:
            break
    if selected_path is None:
        for session_time in sorted(session_dirs):
            for directory in session_dirs[session_time]:
                obs_con = _observationConfig(sys_con, session_dirs, session_time, directory)
                consider(os.path.join(directory, obs_con.platepar_name), obs_con.use_flat)
        if selected_path is None and earliest_path is not None:
            log.warning("No prior observation platepar found for %s; using earliest available %s",
                        event_time, earliest_path)
            return earliest_path
        if selected_path is None:
            log.warning("No observation platepar found for %s", event_time)
    return selected_path


def _hourDirectories(root):
    """ Find timestamped hour directories without examining their files. """
    hours = []
    for year, year_path in _directories(root):
        if len(year) != 4 or not year.isdigit():
            continue
        for day, day_path in _directories(year_path):
            if not _DAY_NAME.match(day):
                continue
            for hour, path in _directories(day_path):
                if not _HOUR_NAME.match(hour) or not hour.startswith(day + "_"):
                    continue
                try:
                    timestamp = datetime.datetime.strptime(hour, "%Y%m%d-%j_%H")
                except ValueError:
                    log.warning("Invalid hour directory name: %s", path)
                    continue
                if timestamp.strftime("%Y") != year or timestamp.strftime("%Y%m%d-%j_%H") != hour:
                    log.warning("Inconsistent hour directory name: %s", path)
                    continue
                hours.append((timestamp, path))
    return sorted(hours)


def _neighbouringDirectories(directories, start, end):
    """ Select directories in the window and their immediate neighbours. """
    times = [item[0] for item in directories]
    first = bisect.bisect_left(times, start)
    if first:
        first = bisect.bisect_left(times, times[first - 1])
    last = bisect.bisect_right(times, end)
    if last < len(times):
        last = bisect.bisect_right(times, times[last])
    return directories[first:last]


def _copySelectedFiles(files, output_dir):
    """ Copy files without overwriting existing destination files. """
    copied = []
    for path in files:
        destination = os.path.join(output_dir, os.path.basename(path))
        try:
            with open(path, "rb") as source, open(destination, "xb") as target:
                try:
                    shutil.copyfileobj(source, target)
                except OSError:
                    os.unlink(destination)
                    raise
        except FileExistsError:
            if not os.path.isfile(destination):
                raise
            log.warning("Keeping existing output file: %s", destination)
        copied.append(destination)
    return copied


def _copyMetadataFile(path, output_dir):
    """ Atomically replace one metadata file, unless it is already the source. """
    source = os.path.abspath(os.path.expanduser(os.fsdecode(path)))
    destination = os.path.join(output_dir, os.path.basename(source))
    if os.path.exists(destination) and os.path.samefile(source, destination):
        return
    temporary = None
    try:
        with open(source, "rb") as source_file:
            with tempfile.NamedTemporaryFile(prefix=".rms-metadata-", dir=output_dir, delete=False) as target:
                temporary = target.name
                shutil.copyfileobj(source_file, target)
        os.replace(temporary, destination)
    finally:
        if temporary is not None and os.path.exists(temporary):
            os.unlink(temporary)



def main(argv=None):
    """ Find and print observation files from a command-line time window.

    Keyword arguments:
        argv: [list or None] Command-line arguments, or None to use sys.argv.

    Return:
        [int] Exit status.
    """
    arg_parser = argparse.ArgumentParser(description="Find station observation files in a UTC time window.")
    arg_parser.add_argument("-c", "--config", metavar="CONFIG_PATH", default=".config",
                            help="Path to the station configuration file (default: .config).")
    times = arg_parser.add_mutually_exclusive_group(required=True)
    times.add_argument("--time", metavar="YYYYMMDD_HHMMSS", help="Centre of the window in UTC.")
    times.add_argument("--start-time", metavar="YYYYMMDD_HHMMSS", help="Inclusive start time in UTC.")
    times.add_argument("--uti", metavar="IDENTIFIER",
                       help="Find files for a trajectory, using its duration as the time tolerance.")
    arg_parser.add_argument("--tolerance", type=float, metavar="SECONDS",
                            help="Seconds on either side of --time.")
    arg_parser.add_argument("--end-time", metavar="YYYYMMDD_HHMMSS",
                            help="Inclusive end time in UTC, used with --start-time.")
    arg_parser.add_argument("--ra", type=float, metavar="DEGREES",
                            help="J2000 right ascension in degrees [0, 360); requires --dec.")
    arg_parser.add_argument("--dec", type=float, metavar="DEGREES",
                            help="J2000 declination in degrees [-90, 90]; requires --ra.")
    arg_parser.add_argument("--output", metavar="DIRECTORY",
                            help="Copy selected files and extract timelapse frames to this directory.")
    args = arg_parser.parse_args(argv)

    if (args.ra is None) != (args.dec is None):
        arg_parser.error("--ra and --dec must be specified together")
    if args.ra is not None and (not math.isfinite(args.ra) or not 0 <= args.ra < 360
                                or not math.isfinite(args.dec) or not -90 <= args.dec <= 90):
        arg_parser.error("--ra must be in [0, 360) and --dec in [-90, 90], both finite")

    try:
        if args.time is not None:
            if args.tolerance is None or args.end_time is not None:
                arg_parser.error("--time requires --tolerance and cannot be combined with --end-time")
            time = _utcNaive(args.time)
            tolerance = args.tolerance
            if not math.isfinite(tolerance) or tolerance < 0:
                raise ValueError("tolerance must be non-negative and finite")
            delta = datetime.timedelta(seconds=tolerance)
            time - delta, time + delta
        elif args.uti is not None:
            if args.end_time is not None or args.tolerance is not None:
                arg_parser.error("--uti cannot be combined with --end-time or --tolerance")
        else:
            if args.end_time is None or args.tolerance is not None:
                arg_parser.error("--start-time requires --end-time and cannot be combined with --tolerance")
            start = _utcNaive(args.start_time)
            end = _utcNaive(args.end_time)
            if end < start:
                raise ValueError("end time must not be before start time")
            delta = end - start
            time = start + delta/2
            tolerance = delta.total_seconds()/2
    except (ValueError, OverflowError) as error:
        arg_parser.error(str(error))

    with contextlib.redirect_stdout(sys.stderr):
        rms_data = RMS_data(args.config)
        if args.uti is not None:
            paths, obs_con_path, obs_platepar_path, time, tolerance = rms_data.findFilesByUTI(args.uti)
        else:
            paths, obs_con_path, obs_platepar_path = rms_data.findFilesByTime(time, tolerance)
        if args.ra is not None:
            paths = rms_data.filterByRaDec(paths, args.ra, args.dec, obs_platepar_path)
        if args.output is not None and time is not None:
            delta = datetime.timedelta(seconds=tolerance)
            paths = rms_data.prepareFilesForOutput(paths, time - delta, time + delta, args.output,
                                                   config_path=obs_con_path, platepar_path=obs_platepar_path)

    print(f"Using configuration from : {obs_con_path}")
    print(f"Using platepar from : {obs_platepar_path}")
    for path in paths:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
