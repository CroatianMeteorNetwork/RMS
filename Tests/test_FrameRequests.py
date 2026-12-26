""" Tests of the frame requests (RMS.FrameRequests).

    A camera polls its own schedule of requested windows while it captures at night, and after each window has ended
    packs the single frames it saved inside the window into one tar file, which goes into the outbox or up for the
    normal upload. The schedule comes from a fake server on 127.0.0.1, the frames from a fake FramesFiles tree with
    the RMS names (RMS.RawFrameSave). No other network host is ever contacted.
"""

from __future__ import print_function, division, absolute_import

import os
import gzip
import shutil
import json
import time
import socket
import tarfile
import calendar
import logging
import threading
import email.utils
import types

from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

import RMS.ConfigReader as cr
import RMS.FrameRequests as fr
import RMS.StartCapture as sc
import RMS.UploadManager as um
from RMS.Misc import UTCFromTimestamp

import Tests.test_PolarCapture as polar
from Tests.test_PolarCapture import CaptureHarness

# Frames directory with a mocked video encoder (fixture of the polar capture tests)
frames_env = polar.frames_env


# StartCapture creates its logger only when run as a script
if not hasattr(sc, 'log'):
    sc.log = logging.getLogger("rmslogger")

REPO_CONFIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), '.config')

STATION = "US0001"


def unix(text):
    """ Unix time of 'YYYY-MM-DD HH:MM:SS.fff' (UTC). """

    base, _, frac = text.partition('.')
    t = calendar.timegm(time.strptime(base, "%Y-%m-%d %H:%M:%S"))

    return t + (int(frac)/10**len(frac) if frac else 0)


def iso(t):
    """ ISO UTC time of a unix time, as in the schedules. """

    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t))


class FixedRandom(object):
    """ Random offsets of a fixed fraction of their range. """

    def __init__(self, fraction=0.0):
        self.fraction = fraction

    def uniform(self, a, b):
        return a + (b - a)*self.fraction



### Fake schedule server ###

class FakeScheduleServer(object):
    """ HTTP server on 127.0.0.1 answering the schedule requests with scripted answers, recording the requests. """

    def __init__(self):

        self.requests = []

        # Answers by path: (status, body bytes or dict, headers dict), the last one is repeated
        self.answers = {}
        self.etag = '"v1"'

        server = self

        class Handler(BaseHTTPRequestHandler):

            def do_GET(self):

                server.requests.append((self.path, dict(self.headers)))
                answers = server.answers.get(self.path)
                if not answers:
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return

                status, body, headers = answers.pop(0) if len(answers) > 1 else answers[0]

                # An unchanged schedule gives a 304 with no body
                if (status == 200) and (self.headers.get("If-None-Match") == server.etag):
                    self.send_response(304)
                    self.send_header("ETag", server.etag)
                    self.end_headers()
                    return

                if isinstance(body, dict):
                    body = json.dumps(body).encode("utf-8")
                body = body or b""

                # Compress if asked and the test wants it
                if headers.get("gzip") and ("gzip" in (self.headers.get("Accept-Encoding") or "")):
                    body = gzip.compress(body)
                    headers = dict(headers, **{"Content-Encoding": "gzip"})

                self.send_response(status)
                for key, value in headers.items():
                    if key != "gzip":
                        self.send_header(key, value)
                if status == 200:
                    self.send_header("ETag", server.etag)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        self.httpd = HTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        self.base = "http://127.0.0.1:{:d}/api/public/cameras".format(self.httpd.server_port)


    def path(self, station=STATION):
        return "/api/public/cameras/{:s}/{:s}.json".format(station[:2], station)


    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(5)


@pytest.fixture
def server(monkeypatch):
    """ Fake schedule server, with the proxies of the environment switched off. """

    for name in ("http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
        monkeypatch.delenv(name, raising=False)

    srv = FakeScheduleServer()
    yield srv
    srv.close()


def closedPortURL():
    """ Base address on 127.0.0.1 where nothing listens. """

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()

    return "http://127.0.0.1:{:d}/api/public/cameras".format(port)


def schedule(windows, poll_s=1800, generated="2026-12-08T03:23:00Z"):
    """ A schedule (schema 3) with the given (start, end) unix times. """

    return {"schema_version": 3, "generated": generated, "camera": STATION, "country": STATION[:2],
        "rounding_s": 10, "poll_s": poll_s, "count": len(windows),
        "windows": [{"start_utc": iso(t0), "end_utc": iso(t1)} for t0, t1 in windows]}


def makeConfig(tmp_path, **kwargs):
    """ Minimal configuration of the frame requests. """

    config = types.SimpleNamespace(stationID=STATION, data_dir=str(tmp_path), frame_dir="FramesFiles",
        save_frames=True, upload_enabled=True, frame_requests=True,
        frame_requests_mode="upload")
    for key, value in kwargs.items():
        setattr(config, key, value)

    return config


def writeFrames(frames_dir, t0, t1, step=5.0, millis=0, station=STATION):
    """ Fake RMS single frames every step seconds from t0 to t1, named and placed as RawFrameSave does. """

    paths = []
    t = t0
    while t <= t1 + 1e-6:
        tt = t + millis/1000.0
        dir_path = os.path.join(frames_dir, time.strftime("%Y/%Y%m%d-%j/%Y%m%d-%j_%H", time.gmtime(tt)))
        if not os.path.isdir(dir_path):
            os.makedirs(dir_path)
        name = "{:s}_{:s}_{:03d}_n.jpg".format(station, time.strftime("%Y%m%d_%H%M%S", time.gmtime(tt)),
            int(round((tt - int(tt))*1000)))
        path = os.path.join(dir_path, name)
        with open(path, "wb") as f:
            f.write(b"jpg " + name.encode("ascii"))
        paths.append(path)
        t += step

    return paths



### Names, times and intervals ###

def test_names_and_times():
    """ The schedule address under the country, the RMS time stamps and the name of the tar files. """

    assert fr.scheduleURL("https://x.org/api/public/cameras/", "us0001") \
        == "https://x.org/api/public/cameras/US/US0001.json"

    # The tar files are named by their first and last frame, to the second
    t0, t1 = unix("2026-12-08 04:10:02.340"), unix("2026-12-08 04:11:58.999")
    assert fr.archiveName("us0001", t0, t1) == "US0001_20261208-041002_to_20261208-041158_frame_request.tar"

    # The same rule as the names of the frame timelapses
    from Utils.GenerateTimelapse import buildFrameName
    assert fr.archiveName(STATION, t0, t1) == buildFrameName(STATION, UTCFromTimestamp.utcfromtimestamp(t0),
        UTCFromTimestamp.utcfromtimestamp(t1), "frame_request.tar")

    # Frame times from the RMS frame names (shared IMAGE_PATTERN is case-insensitive)
    assert fr.frameTime("US0001_20261208_041002_340_n.jpg") == pytest.approx(t0)
    assert fr.frameTime("US0001_20261208_041002_340_d.png") == pytest.approx(t0)
    assert fr.frameTime("US0001_20261208_041002_340_N.JPG") == pytest.approx(t0)
    assert fr.frameTime("US0001_20261208_041002_340_n.jpg", station="CA0001") is None
    assert fr.frameTime("filelist.txt") is None


def test_retry_after_forms():
    """ Retry-After as seconds and as an HTTP date. """

    now = unix("2026-12-08 04:00:00")
    assert fr.parseRetryAfter("120") == 120
    assert fr.parseRetryAfter(email.utils.formatdate(now + 600, usegmt=True), now=now) == pytest.approx(600)
    assert fr.parseRetryAfter(email.utils.formatdate(now - 600, usegmt=True), now=now) == 0
    assert fr.parseRetryAfter("soon") is None
    assert fr.parseRetryAfter(None) is None


def test_poll_interval_clamping():
    """ The interval of the server is kept within 10 min and 2 h, plus a random 0-5 min. """

    assert fr.clampPollInterval(60) == 600
    assert fr.clampPollInterval(1800) == 1800
    assert fr.clampPollInterval(86400) == 7200
    assert fr.clampPollInterval(None) == 1800
    assert fr.clampPollInterval("x") == 1800
    assert fr.clampPollInterval(-5) == 1800

    now = 1000.0
    for status in (200, 304, 404):
        assert fr.nextPollTime(now, status, 60, 1200, rng=FixedRandom(0)) == (now + 600, fr.ERROR_WAIT_S)
        assert fr.nextPollTime(now, status, 86400, 300, rng=FixedRandom(1))[0] == now + 7200 + 300


def test_error_backoff_doubles_to_cap():
    """ Errors wait 5 min, doubling up to 2 h; Retry-After longer than the wait is honoured. """

    now = 0.0
    wait = fr.ERROR_WAIT_S
    waits = []
    for _ in range(8):
        next_poll, wait_next = fr.nextPollTime(now, 503, 1800, wait, rng=FixedRandom(0))
        waits.append(next_poll - now)
        wait = wait_next

    assert waits == [300, 600, 1200, 2400, 4800, 7200, 7200, 7200]

    # Retry-After longer than the wait, and one shorter (the wait is kept)
    assert fr.nextPollTime(now, 429, None, 300, retry_after=3600, rng=FixedRandom(0))[0] == 3600
    assert fr.nextPollTime(now, 429, None, 600, retry_after=10, rng=FixedRandom(0))[0] == 600

    # A success starts again from the shortest error wait
    assert fr.nextPollTime(now, 200, 1800, 7200, rng=FixedRandom(0))[1] == fr.ERROR_WAIT_S



### The schedule requests ###

def test_fetch_plain_gzip_304_404(server):
    """ A 200 plain and compressed, the 304 of an unchanged schedule with If-None-Match, a 404, and the headers. """

    t0 = unix("2026-12-08 04:10:00")
    url = fr.scheduleURL(server.base, STATION)
    sched = schedule([(t0, t0 + 120)])

    # Plain
    server.answers[server.path()] = [(200, sched, {})]
    status, got, etag, retry = fr.fetchSchedule(url, None, STATION)
    assert (status, got, etag, retry) == (200, sched, '"v1"', None)

    path, headers = server.requests[-1]
    assert path == server.path()
    assert headers["User-Agent"] == "GMN-frame-requests/{:s} (US0001)".format(fr.CLIENT_VERSION)
    assert "gzip" in headers["Accept-Encoding"]
    assert "If-None-Match" not in headers

    # Compressed
    server.answers[server.path()] = [(200, sched, {"gzip": True})]
    assert fr.fetchSchedule(url, None, STATION)[:2] == (200, sched)

    # Unchanged: 304 with the ETag sent, the ETag kept
    status, got, etag, _ = fr.fetchSchedule(url, '"v1"', STATION)
    assert (status, got, etag) == (304, None, '"v1"')
    assert server.requests[-1][1]["If-None-Match"] == '"v1"'

    # Unknown camera
    assert fr.fetchSchedule(fr.scheduleURL(server.base, "XX0009"), None, "XX0009")[0] == 404

    # A body which is not a schedule counts as an error
    server.answers[server.path()] = [(200, b"[1, 2]", {})]
    assert fr.fetchSchedule(url, None, STATION)[0] == 0
    server.answers[server.path()] = [(200, b"not json", {})]
    assert fr.fetchSchedule(url, None, STATION)[0] == 0


def test_fetch_errors_and_retry_after(server):
    """ 5xx, 429 and 503 with Retry-After in both forms, and a network error. """

    url = fr.scheduleURL(server.base, STATION)

    server.answers[server.path()] = [(500, b"", {})]
    assert fr.fetchSchedule(url, '"v0"', STATION) == (500, None, '"v0"', None)

    server.answers[server.path()] = [(429, b"", {"Retry-After": "900"})]
    assert fr.fetchSchedule(url, None, STATION)[3] == 900

    date = email.utils.formatdate(time.time() + 1800, usegmt=True)
    server.answers[server.path()] = [(503, b"", {"Retry-After": date})]
    status, _, _, retry = fr.fetchSchedule(url, None, STATION)
    assert status == 503 and 1790 < retry <= 1800

    # Nothing listening
    assert fr.fetchSchedule(fr.scheduleURL(closedPortURL(), STATION), None, STATION, timeout=5)[0] == 0


def test_worker_polling_and_backoff(server, tmp_path, monkeypatch):
    """ The worker takes the windows, keeps the server's interval, backs off on errors (doubling, capped),
        honours Retry-After, and treats a 404 as nothing to do. """

    monkeypatch.setattr(fr, "SCHEDULE_URL", server.base)
    config = makeConfig(tmp_path)
    worker = fr.FrameRequests(config, rng=FixedRandom(0))
    path = server.path()
    now = unix("2026-12-08 03:30:00")
    t0 = unix("2026-12-08 04:10:00")

    # Schedule read: windows taken, interval from the server (clamped)
    server.answers[path] = [(200, schedule([(t0, t0 + 120), (t0 + 3600, t0 + 3660)], poll_s=60), {})]
    assert worker.pollSchedule(now) == 200
    assert worker.next_poll == now + 600
    state = fr.State(worker.state_path)
    assert len(state.data["windows"]) == 2 and state.data["etag"] == '"v1"'

    # Unchanged: 304, the windows stay, the same interval
    assert worker.pollSchedule(now) == 304
    assert server.requests[-1][1]["If-None-Match"] == '"v1"'
    assert worker.next_poll == now + 600

    # Server errors: 5 min doubling to 2 h
    server.answers[path] = [(502, b"", {})]
    waits = []
    for _ in range(7):
        worker.pollSchedule(now)
        waits.append(worker.next_poll - now)
    assert waits == [300, 600, 1200, 2400, 4800, 7200, 7200]

    # Too many requests: Retry-After longer than the wait is honoured
    worker.error_wait = fr.ERROR_WAIT_S
    server.answers[path] = [(429, b"", {"Retry-After": "5400"})]
    worker.pollSchedule(now)
    assert worker.next_poll == now + 5400

    # Not found: the normal interval, the error wait reset, the windows kept
    server.answers.pop(path)
    assert worker.pollSchedule(now) == 404
    assert worker.next_poll == now + 600 and worker.error_wait == fr.ERROR_WAIT_S
    assert len(fr.State(worker.state_path).data["windows"]) == 2

    # Nothing listening: backoff
    worker.url = fr.scheduleURL(closedPortURL(), STATION)
    assert worker.pollSchedule(now) == 0
    assert worker.next_poll == now + fr.ERROR_WAIT_S



### Windows ###

def test_window_rules_and_state_restart(tmp_path):
    """ New windows added, a withdrawn window not started yet dropped, a begun one kept, windows forgotten 2 days
        after their end, and the state survives a restart. """

    path = str(tmp_path/"state.json")
    state = fr.State(path)
    t0 = unix("2026-12-08 04:10:00")

    assert fr.updateWindows(state, schedule([(t0, t0 + 120), (t0 + 600, t0 + 660), (t0 + 1200, t0 + 1260)]),
        t0 - 60) == (3, 0)

    # The first window has begun, the third not: both withdrawn, only the third is dropped
    assert fr.updateWindows(state, schedule([(t0 + 600, t0 + 660)]), t0 + 30) == (0, 1)
    assert sorted(w["start"] for w in state.data["windows"].values()) == [t0, t0 + 600]

    # A repeated window is not added twice; broken windows are skipped
    sched = schedule([(t0 + 600, t0 + 660)])
    sched["windows"] += [{"start_utc": "bad"}, {"start_utc": iso(t0 + 900), "end_utc": iso(t0 + 900)}]
    assert fr.updateWindows(state, sched, t0 + 30) == (0, 0)

    # Saved atomically and read back
    state.save()
    assert not os.path.exists(path + ".tmp")
    state2 = fr.State(path)
    assert state2.data == json.loads(json.dumps(state.data))

    # Forgotten 2 days after their end, with their file in the outbox
    outbox = str(tmp_path/"outbox")
    os.makedirs(outbox)
    key = "{:d}_{:d}".format(int(t0), int(t0 + 120))
    state2.data["windows"][key].update({"status": "packed", "file": "old_frame_request.tar"})
    open(os.path.join(outbox, "old_frame_request.tar"), "wb").close()
    fr.processWindows(state2, STATION, str(tmp_path/"none"), outbox, "outbox", t0 + 120 + fr.FORGET_S + 1)
    assert key not in state2.data["windows"]
    assert not os.path.exists(os.path.join(outbox, "old_frame_request.tar"))

    # A broken state file gives an empty state
    with open(path, "w") as f:
        f.write("{broken")
    assert fr.State(path).data["windows"] == {}



### Frames and packing ###

def test_frames_across_hour_and_packing(tmp_path):
    """ The frames of a window crossing an hour boundary, edges inclusive, packed with the manifest first; the window
        waits for a later frame or 15 min. """

    frames_dir = str(tmp_path/"FramesFiles")
    outbox = str(tmp_path/"outbox")

    # Frames every 5 s from 04:58:00 to 05:03:00, and some of another station
    writeFrames(frames_dir, unix("2026-12-08 04:58:00"), unix("2026-12-08 05:03:00"))
    writeFrames(frames_dir, unix("2026-12-08 04:59:30"), unix("2026-12-08 05:00:30"), station="CA0001")

    # Window 04:59:30 - 05:01:00: 19 frames with both edges
    t0, t1 = unix("2026-12-08 04:59:30"), unix("2026-12-08 05:01:00")
    frames, later = fr.framesIn(frames_dir, t0, t1, station=STATION)
    assert len(frames) == 19 and later
    names = [os.path.basename(p) for _, p in frames]
    assert names[0] == "US0001_20261208_045930_000_n.jpg" and names[-1] == "US0001_20261208_050100_000_n.jpg"
    assert any("_04_" not in p and "-342_05" in p for _, p in frames)

    # The window waits while no later frame is on the disk
    state = fr.State(str(tmp_path/"state.json"))
    fr.updateWindows(state, schedule([(t0, t1), (unix("2026-12-08 05:02:00"), unix("2026-12-08 05:04:00"))]),
        t0 - 60)
    taken = []
    upload = lambda p: taken.append(p) or True
    assert fr.processWindows(state, STATION, frames_dir, outbox, "upload", t1 - 1, upload=upload) == 0

    # Packed once a later frame is on the disk; the second window has no later frame yet
    assert fr.processWindows(state, STATION, frames_dir, outbox, "upload", t1 + 60, upload=upload) == 1
    assert [os.path.basename(p) for p in taken] == ["US0001_20261208-045930_to_20261208-050100_frame_request.tar"]
    assert sorted(os.listdir(outbox)) == ["US0001_20261208-045930_to_20261208-050100_frame_request.tar"]

    with tarfile.open(taken[0]) as tar:
        members = tar.getnames()
        manifest = json.load(tar.extractfile("manifest.json"))
        first = tar.extractfile(names[0]).read()

    assert members[0] == "manifest.json" and members[1:] == names
    assert manifest["n_frames"] == 19 and manifest["frames"] == names
    assert manifest["station"] == STATION
    assert (manifest["window_start_utc"], manifest["window_end_utc"]) == ("20261208_045930", "20261208_050100")
    assert manifest["schedule_generated"] == "2026-12-08T03:23:00Z"
    assert first == b"jpg " + names[0].encode("ascii")

    # The second window (05:02-05:04) ends after the last frame: it waits for 15 min, then takes what is there
    t2 = unix("2026-12-08 05:04:00")
    assert fr.processWindows(state, STATION, frames_dir, outbox, "upload", t2 + 60, upload=upload) == 0
    assert fr.processWindows(state, STATION, frames_dir, outbox, "upload", t2 + fr.SETTLE_MAX_S, upload=upload) \
        == 1
    assert os.path.basename(taken[-1]) == "US0001_20261208-050200_to_20261208-050300_frame_request.tar"

    statuses = sorted(w["status"] for w in state.data["windows"].values())
    assert statuses == ["handed_over", "handed_over"]
    assert not [n for n in os.listdir(outbox) if n.endswith(".part")]


def test_name_from_frames_not_window(tmp_path):
    """ The name of the tar file has the times of the first and last frame in it, not the window edges. """

    frames_dir = str(tmp_path/"FramesFiles")
    writeFrames(frames_dir, unix("2026-12-08 04:10:00"), unix("2026-12-08 04:12:30"), millis=340)
    frames, _ = fr.framesIn(frames_dir, unix("2026-12-08 04:10:00"), unix("2026-12-08 04:12:00"))
    path = fr.packWindow(STATION, {"start": unix("2026-12-08 04:10:00"), "end": unix("2026-12-08 04:12:00")},
        frames, str(tmp_path/"outbox"), None)

    assert len(frames) == 24
    assert os.path.basename(path) == "US0001_20261208-041000_to_20261208-041155_frame_request.tar"


def test_pack_failure_leaves_no_part(tmp_path):
    """ A frame which vanishes while packing leaves no .part file, the window is tried again and given up after a
        few failures. """

    frames_dir = str(tmp_path/"FramesFiles")
    outbox = str(tmp_path/"outbox")
    paths = writeFrames(frames_dir, unix("2026-12-08 04:10:00"), unix("2026-12-08 04:13:00"))
    t0, t1 = unix("2026-12-08 04:10:00"), unix("2026-12-08 04:12:00")
    frames, _ = fr.framesIn(frames_dir, t0, t1)
    os.remove(paths[3])

    with pytest.raises(OSError):
        fr.packWindow(STATION, {"start": t0, "end": t1}, frames, outbox, None)
    assert os.listdir(outbox) == []

    # In processWindows: the failure is contained, retried, then given up
    state = fr.State(str(tmp_path/"state.json"))
    fr.updateWindows(state, schedule([(t0, t1)]), t0 - 60)
    real_framesIn = fr.framesIn
    try:
        fr.framesIn = lambda *a, **k: (frames, True)
        for i in range(fr.MAX_PACK_ERRORS):
            fr.processWindows(state, STATION, frames_dir, outbox, "outbox", t1 + 60)
    finally:
        fr.framesIn = real_framesIn

    w = list(state.data["windows"].values())[0]
    assert w["status"] == "failed" and w["errors"] == fr.MAX_PACK_ERRORS
    assert os.listdir(outbox) == []


def test_modes_and_no_frames(tmp_path):
    """ dry_run only logs, outbox packs without upload, a window without frames is marked and not uploaded, and a
        failed hand-over is tried again. """

    frames_dir = str(tmp_path/"FramesFiles")
    writeFrames(frames_dir, unix("2026-12-08 04:10:00"), unix("2026-12-08 04:13:00"))
    t0, t1 = unix("2026-12-08 04:10:00"), unix("2026-12-08 04:12:00")
    empty = (unix("2026-12-08 02:00:00"), unix("2026-12-08 02:01:00"))
    now = t1 + 60

    def run(mode, upload=None):
        outbox = str(tmp_path/mode/"outbox")
        state = fr.State(str(tmp_path/mode/"state.json"))
        fr.updateWindows(state, schedule([empty, (t0, t1)]), empty[0] - 60)
        fr.processWindows(state, STATION, frames_dir, outbox, mode, now, upload=upload)
        statuses = [state.data["windows"][k]["status"] for k in sorted(state.data["windows"])]
        files = sorted(os.listdir(outbox)) if os.path.isdir(outbox) else []
        return state, outbox, statuses, files

    taken = []

    # Dry run: nothing packed, nothing uploaded
    _, _, statuses, files = run("dry_run", upload=taken.append)
    assert statuses == ["no_frames", "dry_run"] and files == [] and taken == []

    # Outbox: packed, not uploaded
    _, _, statuses, files = run("outbox", upload=taken.append)
    assert statuses == ["no_frames", "packed"]
    assert files == ["US0001_20261208-041000_to_20261208-041200_frame_request.tar"]
    assert taken == []

    # Upload refused: left in the outbox, tried again
    state, outbox, statuses, files = run("upload", upload=lambda p: False)
    assert statuses == ["no_frames", "upload_failed"] and len(files) == 1
    fr.processWindows(state, STATION, frames_dir, outbox, "upload", now + 60,
        upload=lambda p: taken.append(p) or True)
    assert [os.path.basename(p) for p in taken] == files
    assert sorted(w["status"] for w in state.data["windows"].values()) == ["handed_over", "no_frames"]


def test_settle_time_follows_frame_interval(tmp_path):
    """ With frames saved rarely, a window waits for its block of frames longer than SETTLE_MAX_S instead of being
        given up as without frames. """

    assert fr.settleTime(makeConfig(tmp_path)) == fr.SETTLE_MAX_S
    assert fr.settleTime(makeConfig(tmp_path, frame_save_aligned_interval=5.0)) == fr.SETTLE_MAX_S
    assert fr.settleTime(makeConfig(tmp_path, frame_save_aligned_interval=120.0)) == 12*120.0
    assert fr.settleTime(makeConfig(tmp_path, frame_save_aligned_interval="bad")) == fr.SETTLE_MAX_S

    # A 2-min window whose frames (every 120 s) are still in the capture's buffer 20 min after it ended
    frames_dir = str(tmp_path/"FramesFiles")
    t0 = unix("2026-12-08 04:10:00")
    state = fr.State(str(tmp_path/"state.json"))
    fr.updateWindows(state, schedule([(t0, t0 + 120)]), t0 - 60)
    config = makeConfig(tmp_path, frame_save_aligned_interval=120.0)

    fr.processWindows(state, STATION, frames_dir, str(tmp_path/"outbox"), "upload", t0 + 120 + 1200,
        upload=lambda p: True, settle_s=fr.settleTime(config))
    assert list(state.data["windows"].values())[0]["status"] == "waiting"

    # The frames arrive, with a later one: the window is packed
    writeFrames(frames_dir, t0, t0 + 240, step=120.0)
    fr.processWindows(state, STATION, frames_dir, str(tmp_path/"outbox"), "upload", t0 + 120 + 1260,
        upload=lambda p: True, settle_s=fr.settleTime(config))
    w = list(state.data["windows"].values())[0]
    assert w["status"] == "handed_over" and w["n_frames"] == 2


def test_same_frames_not_sent_twice(tmp_path):
    """ Two windows with the same first and last saved frame (overlapping windows, or a frame gap around the edges)
        give one file: the second window is marked as a duplicate, and the first file is neither overwritten nor
        sent again. """

    frames_dir = str(tmp_path/"FramesFiles")
    outbox = str(tmp_path/"outbox")

    # Frames every 5 s from 04:10:00 to 04:12:00, so 04:09:58-04:12:02 and 04:09:59-04:12:04 hold the same frames
    t0 = unix("2026-12-08 04:10:00")
    writeFrames(frames_dir, t0, t0 + 120)
    writeFrames(frames_dir, t0 + 300, t0 + 310)
    spans = [(t0 - 2, t0 + 122), (t0 - 1, t0 + 124)]

    state = fr.State(str(tmp_path/"state.json"))
    fr.updateWindows(state, schedule(spans), t0 - 60)

    taken = []
    fr.processWindows(state, STATION, frames_dir, outbox, "upload", t0 + 400,
        upload=lambda p: taken.append(p) or True)

    windows = sorted(state.data["windows"].values(), key=lambda w: w["start"])
    assert [w["status"] for w in windows] == ["handed_over", "duplicate"]
    assert windows[1]["file_of"] == windows[0]["file"] and len(taken) == 1
    assert os.listdir(outbox) == [windows[0]["file"]]

    # The manifest is that of the first window
    with tarfile.open(os.path.join(outbox, windows[0]["file"])) as tar:
        manifest = json.load(tar.extractfile("manifest.json"))
    assert manifest["window_start_utc"] == time.strftime("%Y%m%d_%H%M%S", time.gmtime(spans[0][0])) \
        and manifest["n_frames"] == 25


def test_daily_limit(tmp_path, caplog):
    """ At most MAX_FRAMES_PER_DAY frames are sent in any LIMIT_PERIOD_S, counted by when the windows were handled:
        a window which would go over the limit is skipped whole and logged, catching up on old windows cannot go
        over it, and the frames count again once the period has passed. """

    frames_dir = str(tmp_path/"FramesFiles")
    outbox = str(tmp_path/"outbox")

    # Frames every 5 s: 400 in each of the first two windows, 300 in the third, 100 in the fourth, a day later
    t0 = unix("2026-12-08 01:00:00")
    spans = [(t0, t0 + 1995), (t0 + 3600, t0 + 3600 + 1995), (t0 + 7200, t0 + 7200 + 1495),
        (t0 + 95000, t0 + 95000 + 495)]
    for a, b in spans:
        writeFrames(frames_dir, a, b + 10)

    state = fr.State(str(tmp_path/"state.json"))
    fr.updateWindows(state, schedule(spans), t0 - 60)

    taken = []
    with caplog.at_level(logging.WARNING, logger="rmslogger"):
        fr.processWindows(state, STATION, frames_dir, outbox, "upload", spans[2][1] + 60,
            upload=lambda p: taken.append(p) or True)

    windows = sorted(state.data["windows"].values(), key=lambda w: w["start"])
    assert [w.get("n_frames") for w in windows[:2]] == [400, 400]
    assert [w["status"] for w in windows[:3]] == ["handed_over", "handed_over", "over_limit"]
    assert windows[2]["n_frames_skipped"] == 300 and len(taken) == 2
    assert len([r for r in caplog.records if "limit 1000" in r.getMessage()]) == 1

    # More than a day after the first two were sent, they no longer count
    fr.processWindows(state, STATION, frames_dir, outbox, "upload", spans[3][1] + 60,
        upload=lambda p: taken.append(p) or True)
    assert windows[3]["status"] == "handed_over" and len(taken) == 3

    # Catching up: windows ending more than a day apart, handled together, still share one day's limit
    state = fr.State(str(tmp_path/"late"/"state.json"))
    late = [spans[0], spans[1], (t0 + 98600, t0 + 98600 + 1995)]
    writeFrames(frames_dir, late[2][0], late[2][1] + 10)
    fr.updateWindows(state, schedule(late), t0 - 60)
    fr.processWindows(state, STATION, frames_dir, str(tmp_path/"late"/"outbox"), "upload", late[2][1] + 60,
        upload=lambda p: True)
    assert [w["status"] for w in sorted(state.data["windows"].values(), key=lambda w: w["start"])] == \
        ["handed_over", "handed_over", "over_limit"]

    # A window handled long after it ended is kept until its frames stop counting, and then forgotten
    state = fr.State(str(tmp_path/"old"/"state.json"))
    old_outbox = str(tmp_path/"old"/"outbox")
    fr.updateWindows(state, schedule([spans[0], spans[1]]), t0 - 60)
    handled = spans[1][1] + fr.FORGET_S - 600
    fr.processWindows(state, STATION, frames_dir, old_outbox, "upload", handled, upload=lambda p: True)
    fr.updateWindows(state, schedule([late[2]]), handled + 60)
    fr.processWindows(state, STATION, frames_dir, old_outbox, "upload", handled + 3600, upload=lambda p: True)
    statuses = {int(w["start"]): w["status"] for w in state.data["windows"].values()}
    assert statuses == {int(spans[0][0]): "handed_over", int(spans[1][0]): "handed_over",
        int(late[2][0]): "over_limit"}
    fr.processWindows(state, STATION, frames_dir, old_outbox, "upload", handled + fr.LIMIT_PERIOD_S + 60)
    assert [int(w["start"]) for w in state.data["windows"].values()] == [int(late[2][0])]

    # A file handed over only on a retry a day after it was packed counts from the retry, and waits while the
    #   limit is full
    state = fr.State(str(tmp_path/"retry"/"state.json"))
    retry_outbox = str(tmp_path/"retry"/"outbox")
    fr.updateWindows(state, schedule([spans[0], spans[1]]), t0 - 60)
    fr.processWindows(state, STATION, frames_dir, retry_outbox, "upload", spans[1][1] + 60, upload=lambda p: False)
    assert sorted(w["status"] for w in state.data["windows"].values()) == ["upload_failed", "upload_failed"]
    retried = late[2][1] + 60
    assert retried - (spans[1][1] + 60) > fr.LIMIT_PERIOD_S
    fr.updateWindows(state, schedule([late[2]]), late[2][0] - 60)
    fr.processWindows(state, STATION, frames_dir, retry_outbox, "upload", retried, upload=lambda p: True)
    windows = sorted(state.data["windows"].values(), key=lambda w: w["start"])
    assert [w["status"] for w in windows] == ["handed_over", "handed_over", "over_limit"]
    assert windows[0]["handled_at"] == retried and windows[1]["handled_at"] == retried

    # While the limit is full a failed hand-over waits
    windows[0]["n_frames"] = 900
    windows[1]["status"] = "upload_failed"
    fr.processWindows(state, STATION, frames_dir, retry_outbox, "upload", retried + 60, upload=lambda p: True)
    assert windows[1]["status"] == "upload_failed"

    # The dry run counts the same way
    state = fr.State(str(tmp_path/"dry"/"state.json"))
    fr.updateWindows(state, schedule(spans[:3]), t0 - 60)
    fr.processWindows(state, STATION, frames_dir, outbox, "dry_run", spans[2][1] + 60)
    assert sorted(w["status"] for w in state.data["windows"].values()) == ["dry_run", "dry_run", "over_limit"]


def test_effective_mode(tmp_path):
    """ Upload works even with upload_enabled=False (for frame requests alone), but falls back to dry_run
        without an upload manager or for the unconfigured default station XX0001. """

    manager = object()
    assert fr.effectiveMode(makeConfig(tmp_path), manager) == "upload"
    assert fr.effectiveMode(makeConfig(tmp_path), None) == "dry_run"
    assert fr.effectiveMode(makeConfig(tmp_path, upload_enabled=False), manager) == "upload"
    assert fr.effectiveMode(makeConfig(tmp_path, stationID="XX0001"), manager) == "dry_run"
    assert fr.effectiveMode(makeConfig(tmp_path, frame_requests_mode="outbox"), None) == "outbox"
    assert fr.effectiveMode(makeConfig(tmp_path, frame_requests_mode="dry_run"), manager) == "dry_run"
    assert fr.effectiveMode(makeConfig(tmp_path, frame_requests_mode="bogus"), manager) == "upload"

    # frameRequestsUploadEnabled decides whether StartCapture starts UploadManager when upload_enabled=False
    assert fr.frameRequestsUploadEnabled(makeConfig(tmp_path, upload_enabled=False)) is True
    assert fr.frameRequestsUploadEnabled(makeConfig(tmp_path, upload_enabled=False, stationID="XX0001")) is False
    assert fr.frameRequestsUploadEnabled(makeConfig(tmp_path, upload_enabled=False, frame_requests=False)) is False
    assert fr.frameRequestsUploadEnabled(makeConfig(tmp_path, upload_enabled=False, save_frames=False)) is False
    assert fr.frameRequestsUploadEnabled(makeConfig(tmp_path, upload_enabled=False,
        frame_requests_mode="outbox")) is False
    assert fr.frameRequestsUploadEnabled(makeConfig(tmp_path, upload_enabled=False,
        frame_requests_mode="dry_run")) is False


def test_upload_through_upload_manager(tmp_path):
    """ In the upload mode the tar file goes to UploadManager.addFiles, an exception there is contained. """

    class Manager(object):
        def __init__(self, fail=False):
            self.files, self.fail = [], fail

        def addFiles(self, files):
            if self.fail:
                raise RuntimeError("manager gone")
            self.files.extend(files)

    frames_dir = os.path.join(str(tmp_path), "FramesFiles")
    writeFrames(frames_dir, unix("2026-12-08 04:10:00"), unix("2026-12-08 04:13:00"))
    t0, t1 = unix("2026-12-08 04:10:00"), unix("2026-12-08 04:12:00")
    config = makeConfig(tmp_path)

    state = fr.State(os.path.join(fr.requestsDir(config), fr.STATE_FILE))
    fr.updateWindows(state, schedule([(t0, t1)]), t0 - 60)
    state.save()

    manager = Manager(fail=True)
    assert fr.handleWindows(config, upload_manager=manager, now=t1 + 60) == 1
    assert list(fr.State(state.path).data["windows"].values())[0]["status"] == "upload_failed"

    manager.fail = False
    fr.handleWindows(config, upload_manager=manager, now=t1 + 120)
    assert [os.path.basename(p) for p in manager.files] \
        == ["US0001_20261208-041000_to_20261208-041200_frame_request.tar"]
    assert os.path.isfile(manager.files[0])

    # When UploadManager provides addUrgentFiles, FrameRequests uses it instead of addFiles
    class UrgentManager(object):
        def __init__(self):
            self.urgent, self.normal = [], []

        def addUrgentFiles(self, files):
            self.urgent.extend(files)

        def addFiles(self, files):
            self.normal.extend(files)

    umgr = UrgentManager()
    assert fr.uploadFunction(umgr)(manager.files[0]) is True
    assert umgr.urgent == [manager.files[0]]
    assert umgr.normal == []




### Files waiting for the upload ###

def handedOverWindow(tmp_path, t0=None):
    """ A state with one window whose frames were packed and handed over to the upload, in its own directory.

    Keyword arguments:
        t0: [float] Start of the window (unix time). None by default, 2026-12-08 04:10:00.

    Return:
        (state, frames_dir, outbox, path, window): [tuple] The state, the frames and outbox directories, the path
            of the packed file and the window.
    """

    frames_dir = str(tmp_path/"FramesFiles")
    outbox = str(tmp_path/"outbox")
    if t0 is None:
        t0 = unix("2026-12-08 04:10:00")
    writeFrames(frames_dir, t0, t0 + 180)

    # Pack the window and hand it over
    state = fr.State(str(tmp_path/"state.json"))
    fr.updateWindows(state, schedule([(t0, t0 + 120)]), t0 - 60)
    taken = []
    fr.processWindows(state, STATION, frames_dir, outbox, "upload", t0 + 180,
        upload=lambda p: taken.append(p) or True)

    window = list(state.data["windows"].values())[0]
    assert window["status"] == "handed_over" and len(taken) == 1

    return state, frames_dir, outbox, taken[0], window


def test_queued_file_kept_until_uploaded(tmp_path, caplog):
    """ A file still waiting in the upload queue when its window is due to be forgotten (the station could not
        upload for days) is kept with its window, logged once, and deleted with the window as soon as it has been
        uploaded. """

    state, frames_dir, outbox, path, w = handedOverWindow(tmp_path)

    # The file stays in the queue
    queue = set([path])
    due = w["end"] + fr.FORGET_S + 60

    # Still queued two days after the window: the window and its file are kept
    with caplog.at_level(logging.INFO, logger="rmslogger"):
        for now in (due, due + 3600, due + 5*86400):
            fr.processWindows(state, STATION, frames_dir, outbox, "upload", now, queued=lambda: queue,
                reread_s=0)

    assert list(state.data["windows"].values()) == [w] and os.path.isfile(path)
    assert w["kept_for_upload"] == due and w["status"] == "handed_over"
    assert len([r for r in caplog.records if "still waits for the upload" in r.getMessage()]) == 1

    # Uploaded: forgotten with its file at the next check
    queue.clear()
    fr.processWindows(state, STATION, frames_dir, outbox, "upload", due + 5*86400 + 10, queued=lambda: queue,
        reread_s=0)
    assert state.data["windows"] == {} and os.listdir(outbox) == []


def test_uploaded_file_deleted_at_normal_time(tmp_path):
    """ A file which has been uploaded (not in the queue) is deleted with its window FORGET_S after the window end,
        as before, after the queue was read twice; before that time nothing is deleted. """

    state, frames_dir, outbox, path, w = handedOverWindow(tmp_path)

    # A queue which holds only another file, counting its reads
    reads = []

    def queued():
        reads.append(1)
        return set([os.path.join(outbox, "other_frame_request.tar")])

    # Not yet due: kept, and the queue is not read
    fr.processWindows(state, STATION, frames_dir, outbox, "upload", w["end"] + fr.FORGET_S - 60, queued=queued,
        reread_s=0)
    assert os.path.isfile(path) and len(state.data["windows"]) == 1 and reads == []

    # Due: deleted, the queue read twice before
    fr.processWindows(state, STATION, frames_dir, outbox, "upload", w["end"] + fr.FORGET_S + 60, queued=queued,
        reread_s=0)
    assert state.data["windows"] == {} and os.listdir(outbox) == [] and len(reads) == 2


def test_queued_file_kept_on_bad_queue_read(tmp_path):
    """ A read of the queue file while it is rewritten (the file missing from the first read only) and a queue
        which cannot be read never delete a file still waiting. """

    state, frames_dir, outbox, path, w = handedOverWindow(tmp_path)
    due = w["end"] + fr.FORGET_S + 60

    # The first read misses the file, the second finds it
    reads = [set(), set([path])]
    fr.processWindows(state, STATION, frames_dir, outbox, "upload", due, queued=lambda: reads.pop(0), reread_s=0)
    assert os.path.isfile(path) and len(state.data["windows"]) == 1 and reads == []

    # An unreadable queue keeps the file
    def broken():
        raise OSError("unreadable")

    fr.processWindows(state, STATION, frames_dir, outbox, "upload", due + 60, queued=broken, reread_s=0)
    assert os.path.isfile(path) and len(state.data["windows"]) == 1

    # A file which is no longer in the outbox does not keep its window
    os.remove(path)
    fr.processWindows(state, STATION, frames_dir, outbox, "upload", due + 120, queued=lambda: set([path]),
        reread_s=0)
    assert state.data["windows"] == {}


def test_queued_file_hard_cap(tmp_path, caplog):
    """ A file which waits in the upload queue for KEEP_QUEUED_S after its window is deleted with its window and a
        warning which names the window and says it was never uploaded. """

    state, frames_dir, outbox, path, w = handedOverWindow(tmp_path)
    queue = set([path])

    # Kept up to KEEP_QUEUED_S after the window
    fr.processWindows(state, STATION, frames_dir, outbox, "upload", w["end"] + fr.KEEP_QUEUED_S - 60,
        queued=lambda: queue, reread_s=0)
    assert os.path.isfile(path) and len(state.data["windows"]) == 1

    # Deleted after that, with one warning
    with caplog.at_level(logging.WARNING, logger="rmslogger"):
        fr.processWindows(state, STATION, frames_dir, outbox, "upload", w["end"] + fr.KEEP_QUEUED_S + 60,
            queued=lambda: queue, reread_s=0)

    assert state.data["windows"] == {} and os.listdir(outbox) == []
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert ("20261208_041000-20261208_041200" in warnings[0]) and ("never uploaded" in warnings[0]) \
        and (os.path.basename(path) in warnings[0])


def test_queued_file_daily_limit_unchanged(tmp_path):
    """ A window kept because its file still waits for the upload no longer counts towards the daily limit once
        LIMIT_PERIOD_S has gone by since it was handed over, as a forgotten window, and a window handed over
        recently still counts. """

    # A kept window of 900 frames whose file stays in the queue
    state, frames_dir, outbox, path, w = handedOverWindow(tmp_path)
    w["n_frames"] = 900
    queue = set([path])

    # A new window of 200 frames three days later: the kept window (900 frames) is outside the limit period
    t1 = w["end"] + 3*86400
    writeFrames(frames_dir, t1, t1 + 1005)
    fr.updateWindows(state, schedule([(t1, t1 + 995)]), t1 - 60)
    fr.processWindows(state, STATION, frames_dir, outbox, "upload", t1 + 1060, upload=lambda p: True,
        queued=lambda: queue, reread_s=0)

    windows = sorted(state.data["windows"].values(), key=lambda v: v["start"])
    assert [v["status"] for v in windows] == ["handed_over", "handed_over"]
    assert windows[0] is w and "kept_for_upload" in w and windows[1]["n_frames"] == 200

    # A window of 900 more frames handed over within a day of the new one goes over the limit, as before
    t2 = t1 + 3600
    writeFrames(frames_dir, t2, t2 + 4505)
    fr.updateWindows(state, schedule([(t2, t2 + 4495)]), t2 - 60)
    fr.processWindows(state, STATION, frames_dir, outbox, "upload", t2 + 4560, upload=lambda p: True,
        queued=lambda: queue, reread_s=0)
    assert sorted(v["status"] for v in state.data["windows"].values()) \
        == ["handed_over", "handed_over", "over_limit"]


def test_queued_file_through_upload_manager(tmp_path, monkeypatch):
    """ Through the supervised upload manager of the capture: a file in its urgent queue, then moved to its
        regular queue by a failed upload, is kept; once uploaded it is deleted with its window. """

    monkeypatch.setattr(fr, "QUEUE_REREAD_S", 0)

    # A window and its frames, with the upload settings of the station
    frames_dir = os.path.join(str(tmp_path), "FramesFiles")
    t0, t1 = unix("2026-12-08 04:10:00"), unix("2026-12-08 04:12:00")
    writeFrames(frames_dir, t0, t1 + 60)
    config = makeConfig(tmp_path, upload_queue_file="FILES_TO_UPLOAD.inf", hostname="example.invalid",
        remote_dir="files", rsa_private_key=None, host_port=22)

    state = fr.State(os.path.join(fr.requestsDir(config), fr.STATE_FILE))
    fr.updateWindows(state, schedule([(t0, t1)]), t0 - 60)
    state.save()

    # The capture's upload manager, not started: the uploads are run by hand below
    sup = um.SupervisedUploadManager(config)
    try:

        # Packed and put into the urgent queue
        fr.handleWindows(config, upload_manager=sup, now=t1 + 60)
        w = list(fr.State(state.path).data["windows"].values())[0]
        path = os.path.join(fr.requestsDir(config), fr.OUTBOX_DIR, w["file"])
        assert w["status"] == "handed_over" and sup.getUrgentFileList() == [path]

        # Waiting in the urgent queue two days later: kept
        due = t1 + fr.FORGET_S + 60
        fr.handleWindows(config, upload_manager=sup, now=due)
        assert os.path.isfile(path) and len(fr.State(state.path).data["windows"]) == 1

        # The urgent upload fails, the file goes to the regular queue: still kept
        monkeypatch.setattr(um, "uploadSFTP", lambda *args, **kwargs: False)
        sup.manager.uploadUrgentData(jitter_s=0)
        assert sup.getUrgentFileList() == [] and sup.getFileList() == [path]
        fr.handleWindows(config, upload_manager=sup, now=due + 3600)
        assert os.path.isfile(path) and len(fr.State(state.path).data["windows"]) == 1

        # The regular upload succeeds: deleted with its window
        monkeypatch.setattr(um, "uploadSFTP", lambda *args, **kwargs: True)
        sup.manager.uploadData()
        assert sup.getFileList() == []
        fr.handleWindows(config, upload_manager=sup, now=due + 7200)
        assert fr.State(state.path).data["windows"] == {} and not os.path.exists(path)

    finally:
        sup.manager._shutdownManager()


### The frame cleanup guard ###

def test_flush_before_frame_cleanup(tmp_path, monkeypatch):
    """ At the end of the night the ended windows are packed before the timelapse deletes the frames, without
        waiting for a later frame. """

    # A window which ended with the capture 2 min ago (no later frame), and one still to come
    frames_dir = os.path.join(str(tmp_path), "FramesFiles")
    t0 = float(int(time.time())//10*10 - 240)
    t1 = t0 + 120
    paths = writeFrames(frames_dir, t0, t1)
    config = makeConfig(tmp_path, timelapse_generate_from_frames=True, frame_requests_mode="outbox")
    outbox = os.path.join(fr.requestsDir(config), fr.OUTBOX_DIR)

    state = fr.State(os.path.join(fr.requestsDir(config), fr.STATE_FILE))
    fr.updateWindows(state, schedule([(t0, t1), (t1 + 3600, t1 + 3720)]), t0 - 60)
    state.save()

    # The worker would still wait for a later frame
    assert fr.handleWindows(config, now=t1 + 120) == 0

    # The timelapse deletes the frames: the tar must already be there
    seen = {}

    def fakeProcessFramesFiles(config, cutoff_utc=None, keep_from_utc=None):
        seen["outbox"] = sorted(os.listdir(outbox))
        for p in paths:
            os.remove(p)
        return ["timelapse.tar"]

    monkeypatch.setattr(sc, "processFramesFiles", fakeProcessFramesFiles)

    class Manager(object):
        def __init__(self):
            self.files = []

        def addFiles(self, files):
            self.files.extend(files)

    manager = Manager()
    assert sc.processAndUploadTimelapses(config, manager) == ["timelapse.tar"]
    assert manager.files == ["timelapse.tar"]

    # When upload_enabled=False, processAndUploadTimelapses still flushes and uploads frame-request tars
    #   via addUrgentFiles, but does NOT enqueue the timelapse archive via addFiles
    config_no_up = makeConfig(tmp_path / "no_up", upload_enabled=False, timelapse_generate_from_frames=True,
        frame_requests_mode="upload")
    frames_dir2 = os.path.join(str(tmp_path / "no_up"), "FramesFiles")
    writeFrames(frames_dir2, t0, t1)
    state2 = fr.State(os.path.join(fr.requestsDir(config_no_up), fr.STATE_FILE))
    fr.updateWindows(state2, schedule([(t0, t1)]), t0 - 60)
    state2.save()

    monkeypatch.setattr(sc, "processFramesFiles", lambda cfg, cutoff_utc=None, keep_from_utc=None: ["timelapse2.tar"])

    class SplitManager(object):
        def __init__(self):
            self.urgent, self.normal = [], []

        def addUrgentFiles(self, files):
            self.urgent.extend(files)

        def addFiles(self, files):
            self.normal.extend(files)

    sm = SplitManager()
    assert sc.processAndUploadTimelapses(config_no_up, sm) == ["timelapse2.tar"]
    assert [os.path.basename(p) for p in sm.urgent] == [fr.archiveName(STATION, t0, t1)]
    assert sm.normal == []

    assert seen["outbox"] == [fr.archiveName(STATION, t0, t1)]
    assert manager.files == ["timelapse.tar"]
    windows = sorted(fr.State(state.path).data["windows"].values(), key=lambda w: w["start"])
    assert [w["status"] for w in windows] == ["packed", "waiting"]

    # With the feature off nothing is flushed
    config.frame_requests = False
    assert fr.flushEndedWindows(config) == 0


def test_disk_cleanup_leaves_outbox(tmp_path):
    """ The disk cleanup of the frame directory (DeleteOldObservations) never takes the tar files, in the outbox
        or even inside the frame directory. """

    from RMS.DeleteOldObservations import getRawItems, deleteRawItems

    frames_dir = os.path.join(str(tmp_path), "FramesFiles")
    writeFrames(frames_dir, unix("2026-12-08 04:10:00"), unix("2026-12-08 04:13:00"))
    frames, _ = fr.framesIn(frames_dir, unix("2026-12-08 04:10:00"), unix("2026-12-08 04:12:00"))
    outbox = os.path.join(fr.requestsDir(makeConfig(tmp_path)), fr.OUTBOX_DIR)
    path = fr.packWindow(STATION, {"start": frames[0][0], "end": frames[-1][0]}, frames, outbox, None)

    assert getRawItems(frames_dir) == []
    deleteRawItems(frames_dir, delete_all=True)
    assert os.path.isfile(path)

    # The name matches no suffix of the processed frame files, even inside the frame directory
    day_dir = os.path.dirname(os.path.dirname(frames[0][1]))
    shutil.copy(path, day_dir)
    assert getRawItems(frames_dir) == []


def test_flush_never_raises(tmp_path, monkeypatch):
    """ A failure of the flush never stops the timelapse. """

    def boom(*args, **kwargs):
        raise RuntimeError("broken")

    monkeypatch.setattr(fr, "handleWindows", boom)
    assert fr.flushEndedWindows(makeConfig(tmp_path)) == 0



### The worker in the capture ###

def requestThreads():
    return [t for t in threading.enumerate() if t.name == "rms-frame-requests" and t.is_alive()]


def test_off_starts_nothing(tmp_path, monkeypatch, caplog):
    """ On by default; opted out, or without saved frames: no worker, no request. """

    def noNetwork(*args, **kwargs):
        raise AssertionError("network used")

    monkeypatch.setattr(fr, "urlopen", noNetwork)

    config = cr.parse(REPO_CONFIG)
    assert config.frame_requests is True
    assert config.frame_requests_mode == "upload"
    assert not hasattr(config, "frame_requests_url")
    assert cr.Config().frame_requests is True

    # Opted out
    config.frame_requests = False

    assert fr.startFrameRequests(config, None) is None
    assert fr.flushEndedWindows(config) == 0
    assert requestThreads() == []

    # On without saved frames: off with one log line
    with caplog.at_level(logging.INFO, logger="rmslogger"):
        assert fr.startFrameRequests(makeConfig(tmp_path, save_frames=False), None) is None
    assert len([r for r in caplog.records if "save_frames" in r.getMessage()]) == 1
    assert requestThreads() == []
    assert not os.path.exists(os.path.join(str(tmp_path), fr.REQUESTS_DIR))


def test_config_options(tmp_path):
    """ The options are read from the [Upload] section; an unknown mode keeps the default. """

    with open(REPO_CONFIG) as f:
        text = f.read()

    assert "frame_requests: true" in text
    text = text.replace("frame_requests_mode: upload", "frame_requests_mode: Dry_Run ")
    path = str(tmp_path/".config")
    with open(path, "w") as f:
        f.write(text)

    config = cr.parse(path)
    assert config.frame_requests is True and config.frame_requests_mode == "dry_run"

    with open(path, "w") as f:
        f.write(text.replace("frame_requests_mode: Dry_Run ", "frame_requests_mode: sometimes"))
    assert cr.parse(path).frame_requests_mode == "upload"

    # Opting out
    with open(path, "w") as f:
        f.write(text.replace("frame_requests: true", "frame_requests: false"))
    assert cr.parse(path).frame_requests is False


def test_worker_unreachable_server_start_stop(tmp_path, monkeypatch):
    """ With the server unreachable the worker keeps going with backoff, contains exceptions, and starts and stops
        fast. """

    monkeypatch.setattr(fr, "START_JITTER_S", 0)
    monkeypatch.setattr(fr, "SCHEDULE_URL", closedPortURL())
    config = makeConfig(tmp_path)

    # Every handling of the windows fails
    calls = []

    def boom(*args, **kwargs):
        calls.append(1)
        raise RuntimeError("broken disk")

    monkeypatch.setattr(fr, "handleWindows", boom)

    t_start = time.time()
    worker = fr.startFrameRequests(config, None)
    assert worker is not None and worker.is_alive()
    assert time.time() - t_start < 1

    # The first request fails and is put off by the error wait, the worker keeps running
    deadline = time.time() + 10
    while (not calls) and (time.time() < deadline):
        time.sleep(0.05)
    assert calls and worker.is_alive()
    assert worker.next_poll > time.time() + fr.ERROR_WAIT_S - 10
    assert worker.error_wait == 2*fr.ERROR_WAIT_S

    # A second start replaces the first worker
    worker2 = fr.startFrameRequests(config, None)
    assert not worker.is_alive() and worker2.is_alive()

    t_stop = time.time()
    fr.stopFrameRequests(worker2)
    fr.stopFrameRequests(worker2)
    assert time.time() - t_stop < 2
    assert requestThreads() == []


def test_worker_handles_windows_live(server, tmp_path, monkeypatch):
    """ The running worker reads the schedule from the fake server and hands the frames of an ended window over to
        the upload manager. """

    monkeypatch.setattr(fr, "START_JITTER_S", 0)
    frames_dir = os.path.join(str(tmp_path), "FramesFiles")
    now = time.time()
    t0, t1 = float(int(now) - 200), float(int(now) - 100)
    writeFrames(frames_dir, t0 - 20, t1 + 20)
    server.answers[server.path()] = [(200, schedule([(t0, t1)]), {})]

    class Manager(object):
        def __init__(self):
            self.files = []

        def addFiles(self, files):
            self.files.extend(files)

    manager = Manager()
    monkeypatch.setattr(fr, "SCHEDULE_URL", server.base)
    worker = fr.startFrameRequests(makeConfig(tmp_path), manager)
    try:
        deadline = time.time() + 10
        while (not manager.files) and (time.time() < deadline):
            time.sleep(0.05)
    finally:
        fr.stopFrameRequests(worker)

    assert len(manager.files) == 1
    assert os.path.basename(manager.files[0]) == fr.archiveName(STATION, t0, t1)
    with tarfile.open(manager.files[0]) as tar:
        assert json.load(tar.extractfile("manifest.json"))["n_frames"] == 21
    assert len(server.requests) == 1
    assert requestThreads() == []


def recordFrameRequests(h, monkeypatch):
    """ Replace the frame requests calls of runCapture by ones recording their order in the harness events. """

    class FakeWorker(object):
        capture_end = None

        def is_alive(self):
            return True

    def fakeStart(config, upload_manager):
        h.events.append('frame_requests_start')
        return FakeWorker()

    def fakeFinish(worker, capture_end=None):
        if worker is not None:
            worker.capture_end = 1.0
            h.events.append('frame_requests_finish')

    def fakeCaptureStopped(worker, capture_stopped=None):
        if worker is not None:
            h.events.append('frame_requests_capture_stopped')

    def fakeStop(worker, timeout=fr.STOP_TIMEOUT_S):
        if worker is not None:
            h.events.append('frame_requests_stop')

    def fakeFlush(config, upload_manager=None, now=None, force=True):
        h.events.append('frame_requests_flush' if force else 'frame_requests_split_flush')
        return 0

    monkeypatch.setattr(sc, 'startFrameRequests', fakeStart)
    monkeypatch.setattr(sc, 'finishFrameRequests', fakeFinish)
    monkeypatch.setattr(sc, 'captureStoppedFrameRequests', fakeCaptureStopped)
    monkeypatch.setattr(sc, 'stopFrameRequests', fakeStop)
    monkeypatch.setattr(sc, 'flushEndedWindows', fakeFlush)


def frameRequestsEvents(h):
    """ The frame requests events, the compressor start and stop, and the timelapses, in order. """

    return [e for e in h.events if e.startswith('frame_requests_') or e in ('compress', 'stop', 'timelapse')]


def test_runcapture_continuous_night_end(monkeypatch, tmp_path):
    """ Continuous capture: the worker runs while the night is captured, finishes (no stop) when the night ends,
        the ended windows are packed before the timelapse, and the worker is stopped when the program stops. """

    h = CaptureHarness(monkeypatch, tmp_path, start_daytime=False)
    h.config.frame_requests = True
    recordFrameRequests(h, monkeypatch)

    # A night, then the day stopped
    h.run(['day', 'stop'])

    assert frameRequestsEvents(h) == ['compress', 'frame_requests_start', 'frame_requests_finish', 'stop',
        'frame_requests_flush', 'timelapse', 'frame_requests_capture_stopped', 'frame_requests_stop']


def test_runcapture_standard_night_end(monkeypatch, tmp_path):
    """ Standard capture: the worker finishes when the night ends and is told when the capture has stopped (its last
        frames on the disk), before the night is processed. """

    h = CaptureHarness(monkeypatch, tmp_path, start_daytime=False)
    h.config.continuous_capture = False
    h.config.frame_requests = True
    recordFrameRequests(h, monkeypatch)

    h.run(['stop'])

    assert frameRequestsEvents(h) == ['compress', 'frame_requests_start', 'frame_requests_finish', 'stop',
        'frame_requests_capture_stopped', 'frame_requests_flush', 'timelapse', 'frame_requests_stop']
    assert h.events.index('frame_requests_capture_stopped') < h.events.index('process')


def test_runcapture_polar_split(monkeypatch, tmp_path):
    """ Polar night splits: the capture goes on, so does the worker (started once, not finished at the splits); the
        split flushes only the windows whose frames are on the disk. """

    h = CaptureHarness(monkeypatch, tmp_path, start_daytime=False)
    h.config.frame_requests = True
    recordFrameRequests(h, monkeypatch)

    h.run(['cut', 'cut', 'stop'])

    events = [e for e in frameRequestsEvents(h) if e not in ('compress', 'stop')]
    assert events == ['frame_requests_start',
        'frame_requests_split_flush', 'timelapse',
        'frame_requests_split_flush', 'timelapse',
        'frame_requests_finish', 'frame_requests_capture_stopped', 'frame_requests_flush', 'timelapse',
        'frame_requests_stop']


def test_runcapture_polar_split_reboot(monkeypatch, tmp_path):
    """ Polar night split with a reboot after the processing: the capture stops, the worker finishes. """

    h = CaptureHarness(monkeypatch, tmp_path, start_daytime=False)
    h.config.frame_requests = True
    h.config.reboot_after_processing = True
    recordFrameRequests(h, monkeypatch)
    monkeypatch.setattr(sc, 'stopPendingCapture', lambda: None)
    monkeypatch.setattr(sc, 'REBOOT_PENDING_CAPTURE', None)
    monkeypatch.setattr(sc, '_pending_capture_atexit', True)

    # runCapture returns for the reboot
    h.script = ['cut']
    sc.runCapture(h.config, upload_manager=h.upload_manager, daytime_mode=h.daytime_mode,
        camera_mode_switch_trigger=h.trigger, session_cut=h.session_cut, session_cut_time=h.session_cut_time)

    events = [e for e in frameRequestsEvents(h) if e not in ('compress', 'stop')]
    assert events == ['frame_requests_start', 'frame_requests_finish', 'frame_requests_split_flush', 'timelapse']


def test_runcapture_polar_day_no_worker(monkeypatch, tmp_path):
    """ Polar day: no night frames, no worker. """

    h = CaptureHarness(monkeypatch, tmp_path, start_daytime=True)
    h.config.frame_requests = True
    recordFrameRequests(h, monkeypatch)

    h.run(['cut', 'cut', 'stop'])

    assert 'frame_requests_start' not in h.events
    assert h.events.count('frame_requests_split_flush') == 2


def test_runcapture_worker_survives_splits(monkeypatch, tmp_path):
    """ The real worker thread runs on through several polar night splits (the same worker, never finished there),
        finishes at the end of the polar night and is stopped when the program stops. """

    monkeypatch.setattr(fr, "START_JITTER_S", 0)
    requests = []
    monkeypatch.setattr(fr, "fetchSchedule", lambda *a, **k: requests.append(1) or (304, None, None, None))

    h = CaptureHarness(monkeypatch, tmp_path, start_daytime=False)
    h.config.frame_requests = True
    h.config.save_frames = True

    started = []
    real_start = sc.startFrameRequests

    def countingStart(config, upload_manager):
        worker = real_start(config, upload_manager)
        started.append(worker)
        return worker

    monkeypatch.setattr(sc, 'startFrameRequests', countingStart)

    # At every split processing the worker is the same, alive and still asking for the schedule
    seen = []

    def onProcess(harness):
        worker = started[-1]
        seen.append((worker, worker.is_alive(), worker.capture_end is None))

    h.on_process = onProcess
    h.run(['cut', 'cut', 'cut', 'stop'])

    assert len(started) == 1
    worker = started[0]
    assert [s[1:] for s in seen[:3]] == [(True, True)]*3
    assert all(s[0] is worker for s in seen)

    # The end of the polar night: finished, then stopped with the program
    assert seen[3][2] is False
    assert not worker.is_alive()
    assert requestThreads() == []


### Polar night splits and the frame cleanup ###

def test_split_keeps_frames_of_open_window(tmp_path, monkeypatch, frames_env):
    """ At a polar night split the timelapse keeps the frames of a window spanning the split, packs an ended window
        whose frames are on the disk and cleans its frames normally; the spanning window then gets all its frames
        from both sides of the split, and the next split cleans them. """

    config, frames_dir, blocks = frames_env
    config.frame_requests = True
    config.frame_requests_mode = "outbox"
    config.frame_cleanup = "delete"
    config.timelapse_generate_from_frames = True
    config.stationID = STATION
    outbox = os.path.join(fr.requestsDir(config), fr.OUTBOX_DIR)

    # The split now, frames every 10 s for the hour before it
    S = float(int(time.time())//10*10)
    writeFrames(frames_dir, S - 3600, S, step=10)

    # A window which ended half an hour ago, and one which began a minute before the split
    state = fr.State(os.path.join(fr.requestsDir(config), fr.STATE_FILE))
    fr.updateWindows(state, schedule([(S - 1800, S - 1680), (S - 60, S + 120)]), S - 3600)
    state.save()

    def framesLeft():
        return sorted(fr.frameTime(n) for _, _, files in os.walk(frames_dir) for n in files if n.endswith(".jpg"))

    # The split: the ended window is packed, the frames before the open window are made into a timelapse
    sc.processAndUploadTimelapses(config, None, cutoff_utc=UTCFromTimestamp.utcfromtimestamp(S))
    assert os.listdir(outbox) == [fr.archiveName(STATION, S - 1800, S - 1680)]
    assert framesLeft() == [S - 60 + 10*i for i in range(7)]
    assert blocks and blocks[-1][-1] < UTCFromTimestamp.utcfromtimestamp(S - 60)

    # The capture goes on into the next session: the window is packed with all its frames once it has ended
    writeFrames(frames_dir, S + 10, S + 300, step=10)
    fr.handleWindows(config, now=S + 200)
    path = os.path.join(outbox, fr.archiveName(STATION, S - 60, S + 120))
    with tarfile.open(path) as tar:
        manifest = json.load(tar.extractfile("manifest.json"))
    assert manifest["n_frames"] == 19

    # The next split: nothing is kept any more, the frames are cleaned normally
    assert fr.keepFramesFrom(config) is None
    sc.processAndUploadTimelapses(config, None, cutoff_utc=UTCFromTimestamp.utcfromtimestamp(S + 300))
    assert framesLeft() == [S + 300]


def test_keep_frames_guard(tmp_path):
    """ Only windows which have begun and are not handled keep their frames; nothing when the feature is off. """

    config = makeConfig(tmp_path)
    now = 1e9
    state = fr.State(os.path.join(fr.requestsDir(config), fr.STATE_FILE))
    fr.updateWindows(state, schedule([(now - 600, now - 500), (now - 100, now + 100), (now + 600, now + 700)]),
        now - 3600)
    state.save()

    assert fr.keepFramesFrom(config, now=now) == UTCFromTimestamp.utcfromtimestamp(now - 600)

    # The first one handled: the frames from the open one are kept
    state.data["windows"]["{:d}_{:d}".format(int(now - 600), int(now - 500))]["status"] = "packed"
    state.save()
    assert fr.keepFramesFrom(config, now=now) == UTCFromTimestamp.utcfromtimestamp(now - 100)

    config.frame_requests = False
    assert fr.keepFramesFrom(config, now=now) is None


def test_keep_frames_guard_stuck_window(tmp_path):
    """ A window never handled (stuck in its state) keeps its frames up to KEEP_QUEUED_S after its end, not for good,
        while a later window still keeps its own. """

    config = makeConfig(tmp_path)
    now = 1e9
    stuck = (now - fr.KEEP_QUEUED_S - 700, now - fr.KEEP_QUEUED_S - 600)
    recent = (now - 86400, now - 86300)

    # Only the stuck window: kept until KEEP_QUEUED_S after its end, then not any more
    state = fr.State(os.path.join(fr.requestsDir(config), fr.STATE_FILE))
    fr.updateWindows(state, schedule([stuck]), stuck[0] - 3600)
    state.save()
    assert fr.keepFramesFrom(config, now=stuck[1] + fr.KEEP_QUEUED_S) == UTCFromTimestamp.utcfromtimestamp(stuck[0])
    assert fr.keepFramesFrom(config, now=now) is None

    # With a recent window also waiting, the frames are kept from the recent one
    state = fr.State(os.path.join(fr.requestsDir(config), fr.STATE_FILE))
    fr.updateWindows(state, schedule([stuck, recent]), stuck[0] - 3600)
    state.save()
    assert fr.keepFramesFrom(config, now=now) == UTCFromTimestamp.utcfromtimestamp(recent[0])

    # A window whose end cannot be read keeps its frames, and does not drop those of the others
    state = fr.State(os.path.join(fr.requestsDir(config), fr.STATE_FILE))
    state.data["windows"]["broken"] = {"start": now - 2*86400, "end": None, "status": "waiting"}
    state.save()
    assert fr.keepFramesFrom(config, now=now) == UTCFromTimestamp.utcfromtimestamp(now - 2*86400)

    # A window whose end is not after its start (a broken entry, e.g. an end of 0) keeps its frames too
    state = fr.State(os.path.join(fr.requestsDir(config), fr.STATE_FILE))
    state.data["windows"]["broken"] = {"start": now - 5*86400, "end": 0, "status": "waiting"}
    state.save()
    assert fr.keepFramesFrom(config, now=now) == UTCFromTimestamp.utcfromtimestamp(now - 5*86400)


### The worker after the night capture ###

def finishingSetup(tmp_path, monkeypatch, windows):
    """ A worker with the given windows of (start, end) in its state, and no schedule requests allowed. """

    requests = []
    monkeypatch.setattr(fr, "fetchSchedule", lambda *a, **k: requests.append(a) or (0, None, None, None))

    config = makeConfig(tmp_path, frame_requests_mode="outbox")
    state = fr.State(os.path.join(fr.requestsDir(config), fr.STATE_FILE))
    fr.updateWindows(state, schedule(windows), min(w[0] for w in windows) - 60)
    state.save()

    worker = fr.FrameRequests(config, rng=FixedRandom(0))
    frames_dir = os.path.join(str(tmp_path), "FramesFiles")
    outbox = os.path.join(fr.requestsDir(config), fr.OUTBOX_DIR)

    return config, worker, frames_dir, outbox, state.path, requests


def statuses(state_path):
    windows = fr.State(state_path).data["windows"]
    return [windows[k]["status"] for k in sorted(windows, key=lambda k: windows[k]["start"])]


def test_finishing_packs_window_after_capture_end(tmp_path, monkeypatch):
    """ A window which ended 5 min before the capture ended is packed by the finishing worker as soon as its frames
        are on the disk, not at the night processing; no more schedule requests; the worker stops after the last
        window of the night and leaves the next night's window. """

    T = unix("2026-12-08 11:00:00")
    config, worker, frames_dir, outbox, state_path, requests = finishingSetup(tmp_path, monkeypatch,
        [(T - 420, T - 300), (T + 43200, T + 43320)])

    # The frames were written up to the end of the window when the capture ended, the rest is still in memory
    writeFrames(frames_dir, T - 600, T - 300)
    worker.next_poll = T - 10
    worker.finish(capture_end=T)

    # No later frame yet: the window waits, no schedule request
    worker.step(T + 1)
    assert statuses(state_path) == ["waiting", "waiting"]
    assert requests == [] and not worker.stop_event.is_set()

    # The capture stops and writes its last frames: the window is packed at once, the worker stops
    writeFrames(frames_dir, T - 295, T)
    worker.captureStopped(capture_stopped=T + 30)
    worker.step(T + 31)
    assert statuses(state_path) == ["packed", "waiting"]
    assert os.listdir(outbox) == [fr.archiveName(STATION, T - 420, T - 300)]
    assert worker.stop_event.is_set() and requests == []


def test_finishing_continuous_later_frame(tmp_path, monkeypatch):
    """ Continuous capture: the capture goes on into the day, the window is packed when a later frame is on the
        disk, or 15 min after its end. """

    T = unix("2026-12-08 11:00:00")
    config, worker, frames_dir, outbox, state_path, _ = finishingSetup(tmp_path, monkeypatch,
        [(T - 420, T - 300), (T - 200, T - 100)])
    writeFrames(frames_dir, T - 600, T - 300)
    worker.finish(capture_end=T)

    # A daytime frame after the first window: it is packed, the second waits
    writeFrames(frames_dir, T - 290, T - 290)
    worker.step(T + 60)
    assert statuses(state_path) == ["packed", "waiting"]
    assert not worker.stop_event.is_set()

    # The second window (no frames, nothing later) is given up 15 min after its end
    worker.step(T - 100 + fr.SETTLE_MAX_S)
    assert statuses(state_path) == ["packed", "no_frames"]
    assert worker.stop_event.is_set()


def test_finishing_begun_window_at_capture_stop(tmp_path, monkeypatch):
    """ A window which began before the capture stopped and ends after it is packed with the frames there are as
        soon as the capture has stopped. """

    T = unix("2026-12-08 11:00:00")
    config, worker, frames_dir, outbox, state_path, _ = finishingSetup(tmp_path, monkeypatch, [(T - 60, T + 300)])
    writeFrames(frames_dir, T - 120, T)
    worker.finish(capture_end=T)

    # Not ended and the capture not stopped yet: it waits
    worker.step(T + 5)
    assert statuses(state_path) == ["waiting"]

    # The capture stopped: packed with its 13 frames, the window kept in the manifest
    worker.captureStopped(capture_stopped=T + 10)
    worker.step(T + 11)
    assert statuses(state_path) == ["packed"]
    path = os.path.join(outbox, fr.archiveName(STATION, T - 60, T))
    with tarfile.open(path) as tar:
        manifest = json.load(tar.extractfile("manifest.json"))
    assert manifest["n_frames"] == 13
    assert manifest["window_end_utc"] == time.strftime("%Y%m%d_%H%M%S", time.gmtime(T + 300))
    assert worker.stop_event.is_set()


def test_finishing_worker_thread_exits(tmp_path, monkeypatch):
    """ The running worker, told the night capture ended, handles the window of the night and exits by itself. """

    monkeypatch.setattr(fr, "START_JITTER_S", 3600)
    now = float(int(time.time()))
    config, _, frames_dir, outbox, state_path, requests = finishingSetup(tmp_path, monkeypatch,
        [(now - 300, now - 200), (now + 43200, now + 43320)])
    writeFrames(frames_dir, now - 320, now - 180)

    # The first check packs the window (a later frame is on the disk) while the night is still captured
    worker = fr.startFrameRequests(config, None)
    deadline = time.time() + 10
    while (statuses(state_path)[0] == "waiting") and (time.time() < deadline):
        time.sleep(0.05)
    assert worker.is_alive()
    n_requests = len(requests)

    # Told the capture ended: nothing of the night left, it exits by itself without asking for the schedule
    fr.finishFrameRequests(worker)
    worker.join(10)
    assert not worker.is_alive()
    assert statuses(state_path) == ["packed", "waiting"]
    assert len(requests) == n_requests
    assert requestThreads() == []


def test_new_night_replaces_finishing_worker(tmp_path, monkeypatch):
    """ A worker still finishing the last night is replaced by the next night's worker, and the program exit stops
        the running one. """

    monkeypatch.setattr(fr, "START_JITTER_S", 3600)
    now = float(int(time.time()))
    config, _, frames_dir, outbox, state_path, requests = finishingSetup(tmp_path, monkeypatch,
        [(now - 60, now + 600)])

    # Finishing, waiting for a window which has not ended and the capture not stopped
    worker = fr.startFrameRequests(config, None)
    fr.finishFrameRequests(worker)
    time.sleep(0.3)
    assert worker.is_alive()

    # The next night
    t_start = time.time()
    worker2 = fr.startFrameRequests(config, None)
    assert time.time() - t_start < 2
    assert not worker.is_alive() and worker2.is_alive()
    assert requestThreads() == [worker2]

    # The program exit
    fr.stopActiveFrameRequests()
    assert not worker2.is_alive()
    assert requestThreads() == []


def test_runcapture_off_no_worker(monkeypatch, tmp_path):
    """ With the feature off the capture runs as before: no worker thread and no network. """

    def noNetwork(*args, **kwargs):
        raise AssertionError("network used")

    monkeypatch.setattr(fr, "urlopen", noNetwork)

    h = CaptureHarness(monkeypatch, tmp_path, start_daytime=False)
    assert h.config.frame_requests is False
    h.run(['day', 'stop'])

    assert h.timelapse_cutoffs
    assert requestThreads() == []
    assert not os.path.exists(os.path.join(str(tmp_path), fr.REQUESTS_DIR))
