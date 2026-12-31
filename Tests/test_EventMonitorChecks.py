""" Tests of the checks of the event monitor: a watchlist server which never answers does not hang the check, the
    upload attempts within one check are capped and an event whose upload failed is tried again at the next check
    (not marked processed), a test run never uploads, the -k/-n settings reach the uploads, and the database name
    in the [Upload] section of the config file sets the database name. No real network: the server is a silent
    socket on the loopback interface and the uploads are stand-ins.
"""

from __future__ import print_function, division, absolute_import

import os
import sys
import socket
import threading
import configparser
from types import SimpleNamespace

import pytest


RMS_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
sys.path.insert(0, RMS_ROOT)

from RMS.Misc import AtomicFlag


# Longest wait for a check which should end on the download timeout (s)
TEST_WAIT_S = 20.0

# Upload attempts per check expected in the tests
UPLOAD_ATTEMPTS_PER_CHECK = 3


@pytest.fixture
def em():
    """ The EventMonitor module (it needs paramiko through the upload code). """

    pytest.importorskip("paramiko")
    import RMS.EventMonitor as em

    return em



# ---------------------------------------------------------------------------
# Download of the watchlist

def testWatchlistDownloadEndsOnSilentServer(em, monkeypatch):
    """ A watchlist server which accepts the connection and never answers ends the download on the timeout,
        and the check goes on without events, instead of hanging the monitor forever.
    """

    # A short timeout keeps the test fast (absent before the fix, when the download has no timeout), and no
    #   download of an earlier test is running
    monkeypatch.setattr(em, 'EVENT_MONITOR_URL_TIMEOUT', 1, raising=False)
    monkeypatch.setattr(em, '_watchlist_download', None, raising=False)

    # A server which accepts the connection and stays silent
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    port = server.getsockname()[1]
    held = []
    acceptor = threading.Thread(target=lambda: held.append(server.accept()))
    acceptor.daemon = True
    acceptor.start()

    stand_in = SimpleNamespace(syscon=SimpleNamespace(
        event_monitor_webpage="http://127.0.0.1:{:d}/event_watchlist.txt".format(port)))

    result = []
    check = threading.Thread(target=lambda: result.append(em.EventMonitor.getEventsfromWebPage(stand_in)))
    check.daemon = True

    try:
        check.start()
        check.join(TEST_WAIT_S)

        assert not check.is_alive(), 'the download did not end on a silent server'
        assert result == [[]]

    finally:
        for conn, _ in held:
            conn.close()
        server.close()



@pytest.mark.parametrize('slow_part', ['body', 'headers', 'trailer'])
def testWatchlistDownloadEndsOnSlowServer(em, monkeypatch, slow_part):
    """ A watchlist server which keeps sending a byte before every read timeout (of the body, of the response
        headers or of the trailer of a chunked response) ends the download at the deadline of the whole download,
        instead of holding the check for as long as it keeps sending, and the download thread ends with it.
    """

    monkeypatch.setattr(em, 'EVENT_MONITOR_URL_TIMEOUT', 1, raising=False)
    monkeypatch.setattr(em, 'EVENT_MONITOR_DOWNLOAD_DEADLINE', 2, raising=False)
    monkeypatch.setattr(em, '_watchlist_download', None, raising=False)

    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    port = server.getsockname()[1]
    stop = threading.Event()

    def drip():
        """ Answer with a long body, long headers or a long chunked trailer, one byte every half second. """

        conn, _ = server.accept()
        try:
            conn.recv(4096)
            if slow_part == 'body':
                conn.sendall(b"HTTP/1.0 200 OK\r\nContent-Length: 100000\r\n\r\n")
                byte = b"#"
            elif slow_part == 'headers':
                conn.sendall(b"HTTP/1.0 200 OK\r\nX-Slow: ")
                byte = b"a"
            else:
                conn.sendall(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n5\r\n#test\r\n0\r\nX-Slow: ")
                byte = b"a"
            while not stop.wait(0.5):
                conn.sendall(byte)
        except OSError:
            return
        finally:
            conn.close()

    dripper = threading.Thread(target=drip)
    dripper.daemon = True
    dripper.start()

    stand_in = SimpleNamespace(syscon=SimpleNamespace(
        event_monitor_webpage="http://127.0.0.1:{:d}/event_watchlist.txt".format(port)))

    result = []
    check = threading.Thread(target=lambda: result.append(em.EventMonitor.getEventsfromWebPage(stand_in)))
    check.daemon = True

    try:
        check.start()
        check.join(TEST_WAIT_S)

        assert not check.is_alive(), 'the download did not end on a slow server'
        assert result == [[]]

        # The connection of the download is closed at the deadline, so its thread ends and the next check can
        #   connect again
        download = getattr(em, '_watchlist_download', None)
        assert download is not None
        download.join(10)
        assert not download.is_alive()

    finally:
        stop.set()
        server.close()



def testWatchlistDownloadEndsOnSlowProxy(em, monkeypatch):
    """ An HTTPS watchlist fetched through a proxy which sends its CONNECT answer slowly ends at the deadline, and
        the download thread ends with it (the socket is known before the tunnel is set up).
    """

    monkeypatch.setattr(em, 'EVENT_MONITOR_URL_TIMEOUT', 1, raising=False)
    monkeypatch.setattr(em, 'EVENT_MONITOR_DOWNLOAD_DEADLINE', 2, raising=False)
    monkeypatch.setattr(em, '_watchlist_download', None, raising=False)

    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    port = server.getsockname()[1]
    stop = threading.Event()

    # The proxy for the download (the watchlist host is never contacted, it only names the tunnel)
    for name in ('no_proxy', 'NO_PROXY', 'all_proxy', 'ALL_PROXY'):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv('https_proxy', "http://127.0.0.1:{:d}".format(port))
    monkeypatch.setenv('HTTPS_PROXY', "http://127.0.0.1:{:d}".format(port))

    def drip():
        """ Answer the CONNECT request with an endless header, one byte every half second. """

        conn, _ = server.accept()
        try:
            conn.recv(4096)
            conn.sendall(b"HTTP/1.1 200 Connection established\r\nX-Slow: ")
            while not stop.wait(0.5):
                conn.sendall(b"a")
        except OSError:
            return
        finally:
            conn.close()

    dripper = threading.Thread(target=drip)
    dripper.daemon = True
    dripper.start()

    try:
        with pytest.raises(IOError):
            em.downloadWatchlist("https://watchlist.invalid/event_watchlist.txt")

        download = em._watchlist_download
        download.join(10)
        assert not download.is_alive()

    finally:
        stop.set()
        server.close()



# ---------------------------------------------------------------------------
# Uploads: attempts capped per check, failed uploads tried again at the next check

class _Uploader(object):
    """ Stand-in for uploadSFTP which fails a given number of times and then succeeds. """

    def __init__(self, failures):
        """
        Arguments:
            failures: [int] Number of failed uploads before the first successful one.
        """

        self.failures = failures
        self.calls = 0


    def __call__(self, *args, **kwargs):
        """ Count the upload and return its status. """

        self.calls += 1

        return self.calls > self.failures



class _RecordingExit(AtomicFlag):
    """ Exit flag of the monitor whose waits record their length and return at once. """

    def __init__(self):

        super(_RecordingExit, self).__init__()

        self.waits = []


    def wait(self, timeout=None, poll_interval=1.0):
        """ Record the wait and return the state of the flag. """

        self.waits.append(timeout)

        return self.is_set()



def makeUploadMonitor(em, tmp_path, event, more_events=()):
    """ An EventMonitor with the database replaced by a set of processed events and the files of the event found
        in the captured data, for running real checks (checkEvents, processLatLonEvent, doUpload) on one event.

    Arguments:
        em: [module] RMS.EventMonitor.
        tmp_path: [Path] Data directory.
        event: [EventContainer] An unprocessed event.

    Keyword arguments:
        more_events: [list] Further unprocessed events, after event in the database.

    Return:
        [EventMonitor] The monitor, not started.
    """

    class _Monitor(em.EventMonitor):

        def __init__(self):

            # No process and no database: only the state the checks use
            self.syscon = SimpleNamespace(data_dir=str(tmp_path), hostname="example.invalid", stationID="XX0001",
                event_monitor_remote_dir="files/event_monitor", event_monitor_check_interval=30,
                event_monitor_check_interval_fast=5)
            self.config = SimpleNamespace(rsa_private_key=None, host_port=22)
            self.check_interval = 30
            self.exit = _RecordingExit()
            self.keep_files = False
            self.no_upload = False
            self.upload_attempts_left = UPLOAD_ATTEMPTS_PER_CHECK
            self.uploads_deferred = set()
            self.upload_tried_at = {}
            self.check_number = 0
            self.uploads_matched = {}
            self.previews_done = set()
            self.event_tries = {}
            self.tries_counted = set()
            self.events_given_up = set()
            self.processed = set()
            self.uploaded = set()

        def getUnprocessedEventsfromDB(self, reprocess=False):
            return [ev for ev in [event] + list(more_events) if ev.uuid not in self.processed]

        def eventProcessed(self, uuid):
            return uuid in self.processed

        def eventUploaded(self, uuid):
            return uuid in self.uploaded

        def markEventAsProcessed(self, ev):
            self.processed.add(ev.uuid)

        def markEventAsUploaded(self, ev, file_list):
            self.uploaded.add(ev.uuid)

        def handleFutureEvents(self, ev, future_events):
            return future_events, False

        def getCapturedFileList(self, ev):
            return [str(tmp_path/"FF_XX0001_20261201_030000_000_000000.fits")]

        def searchByTime(self, ev):
            return []

        def serverReachable(self):
            return True

        def eventTries(self, ev):
            return self.event_tries.get(ev.uuid, 0)

        def countEventTry(self, ev):
            if ev.uuid not in self.tries_counted:
                self.tries_counted.add(ev.uuid)
                self.event_tries[ev.uuid] = self.eventTries(ev) + 1

    return _Monitor()


def makeRequestedEvent(em, dt, uuid):
    """ An event which names the station in stations_required, so its files are uploaded without a trajectory
        check.
    """

    event = em.EventContainer(dt, 45.0, -80.0, 100.0)
    event.uuid = uuid
    event.stations_required = "XX0001"
    event.require_FR = 0
    event.latLonAzElToLatLonLatLon = lambda *args, **kwargs: None

    return event


@pytest.fixture
def requested_event(em):
    """ An event whose files are uploaded without a trajectory check. """

    return makeRequestedEvent(em, "20261201_030000", "test-uuid")


@pytest.fixture
def no_products(em, monkeypatch):
    """ Skip the image products made from the files of an upload (there are no real FF files). """

    monkeypatch.setattr(em, 'stackFFs', lambda *args, **kwargs: None)
    monkeypatch.setattr(em, 'batchFFtoImage', lambda *args, **kwargs: None)


class _FastTime(object):
    """ Stand-in for the time module of the module under test: sleep() returns at once and is recorded. """

    def __init__(self):

        self.sleeps = []


    def sleep(self, seconds):
        """ Record the sleep. """

        self.sleeps.append(seconds)


    def __getattr__(self, name):
        """ Everything else from the time module. """

        import time

        return getattr(time, name)


def testUploadAttemptsCappedPerCheck(em, tmp_path, monkeypatch, requested_event, no_products):
    """ A failing upload is tried at most 3 times within one check (not 29
        times with up to 43 h of waits), the event stays unprocessed, and the next check uploads it and marks it
        processed and uploaded.
    """

    fast_time = _FastTime()
    monkeypatch.setattr(em, 'time', fast_time)

    # The server fails through two checks
    uploader = _Uploader(failures=2*UPLOAD_ATTEMPTS_PER_CHECK)
    monkeypatch.setattr(em, 'uploadSFTP', uploader)

    monitor = makeUploadMonitor(em, tmp_path, requested_event)
    ev_con = SimpleNamespace(stationID="XX0001", network_name=None, camera_group_name=None)

    # First check: every attempt fails, the event stays unprocessed for the next check
    em.EventMonitor.checkEvents(monitor, ev_con)

    max_attempts = UPLOAD_ATTEMPTS_PER_CHECK
    assert uploader.calls == max_attempts
    assert requested_event.uuid not in monitor.processed, 'a failed upload was marked processed (lost)'
    assert requested_event.uuid not in monitor.uploaded

    # Waits only on the exit flag (a stop ends them), and short of the hours of before
    assert not fast_time.sleeps
    assert 0 < sum(monitor.exit.waits) < 3600

    # Next checks: each tries again with a fresh budget until the upload succeeds
    em.EventMonitor.checkEvents(monitor, ev_con)
    assert uploader.calls == 2*max_attempts
    assert requested_event.uuid not in monitor.processed

    em.EventMonitor.checkEvents(monitor, ev_con)
    assert uploader.calls == uploader.failures + 1
    assert requested_event.uuid in monitor.uploaded
    assert requested_event.uuid in monitor.processed


def testUploadBudgetSharedByEventsOfCheck(em, tmp_path, monkeypatch, requested_event, no_products):
    """ Once a check has used up its upload attempts, a further upload in it is left to the next check without
        assembling the files, and its event stays unprocessed.
    """

    monkeypatch.setattr(em, 'time', _FastTime())
    uploader = _Uploader(failures=100)
    monkeypatch.setattr(em, 'uploadSFTP', uploader)

    monitor = makeUploadMonitor(em, tmp_path, requested_event)
    ev_con = SimpleNamespace(stationID="XX0001", network_name=None, camera_group_name=None)
    monitor.upload_attempts_left = 0

    assert not em.EventMonitor.doUpload(monitor, requested_event, ev_con, [])
    assert uploader.calls == 0
    assert requested_event.uuid in monitor.uploads_deferred
    assert not os.path.exists(os.path.join(str(tmp_path), "EventMonitor"))



class _ArchiveUploader(object):
    """ Stand-in for uploadSFTP which fails for the archives of one event and records the archives it gets. """

    def __init__(self, failing_name):
        """
        Arguments:
            failing_name: [str] Part of the archive name of the event whose uploads fail.
        """

        self.failing_name = failing_name
        self.archives = []


    def __call__(self, hostname, username, dir_local, dir_remote, file_list, **kwargs):
        """ Record the archives and fail for the failing event. """

        names = [os.path.basename(f) for f in file_list]
        self.archives.append(names)

        return not any(self.failing_name in name for name in names)


def testFailingUploadsDoNotStarveOthers(em, tmp_path, monkeypatch, no_products):
    """ Events whose uploads keep failing do not use up the attempts of every check: the events which waited
        longest for an attempt go first, so a later event is uploaded even behind two failing ones.
    """

    monkeypatch.setattr(em, 'time', _FastTime())

    bad_1 = makeRequestedEvent(em, "20261201_030000", "bad-1")
    bad_2 = makeRequestedEvent(em, "20261201_031000", "bad-2")
    good = makeRequestedEvent(em, "20261201_040000", "good")

    # Uploads of the two first events fail
    class _Uploader2(_ArchiveUploader):
        def __call__(self, hostname, username, dir_local, dir_remote, file_list, **kwargs):
            names = [os.path.basename(f) for f in file_list]
            self.archives.append(names)
            return not any(("20261201_030000" in n) or ("20261201_031000" in n) for n in names)

    uploader = _Uploader2("")
    monkeypatch.setattr(em, 'uploadSFTP', uploader)

    monitor = makeUploadMonitor(em, tmp_path, bad_1, more_events=[bad_2, good])
    ev_con = SimpleNamespace(stationID="XX0001", network_name=None, camera_group_name=None)

    # The failing events take one check each, then the third event has its turn
    for _ in range(3):
        em.EventMonitor.checkEvents(monitor, ev_con)

    assert good.uuid in monitor.uploaded
    assert good.uuid in monitor.processed
    assert bad_1.uuid not in monitor.processed
    assert bad_2.uuid not in monitor.processed


def testOnlyArchiveOfEventIsUploaded(em, tmp_path, monkeypatch, requested_event, no_products):
    """ An archive left in the upload directory (e.g. by a run with -n -k) is not uploaded with the archive of
        another event.
    """

    monkeypatch.setattr(em, 'time', _FastTime())
    uploader = _ArchiveUploader("never")
    monkeypatch.setattr(em, 'uploadSFTP', uploader)

    # An archive left behind by an earlier run
    event_dir = tmp_path/"EventMonitor"
    event_dir.mkdir()
    (event_dir/"XX0001_20261130_010000_event.tar.bz2").write_bytes(b"old")

    monitor = makeUploadMonitor(em, tmp_path, requested_event)
    ev_con = SimpleNamespace(stationID="XX0001", network_name=None, camera_group_name=None)

    assert em.EventMonitor.doUpload(monitor, requested_event, ev_con, [])
    assert uploader.archives == [["XX0001_20261201_030000_event.tar.bz2"]]



def testDeferredMatchIsUploadedWithoutResampling(em, tmp_path, monkeypatch, no_products):
    """ A trajectory which matched the camera, but whose upload was left to the next check, is uploaded at the
        next check even if the trajectories sampled then would not match, instead of being marked processed
        without an upload.
    """

    monkeypatch.setattr(em, 'time', _FastTime())

    # An event matched by the distance check (not named in stations_required)
    event = makeRequestedEvent(em, "20261201_030000", "match-uuid")
    event.stations_required = ""
    event.close_radius = 10
    event.far_radius = 20

    # The first check finds the trajectory close to the camera, later checks far from it
    distances = {'km': 1.0}
    monkeypatch.setattr(em, 'calculateClosestPoint', lambda *args: (distances['km']*1000, ) * 3)
    monkeypatch.setattr(em.EventMonitor, 'trajectoryThroughFOV', lambda self, ev: (0, 0, 0, 0, 0, 0, 0),
                        raising=False)

    uploader = _Uploader(failures=UPLOAD_ATTEMPTS_PER_CHECK)
    monkeypatch.setattr(em, 'uploadSFTP', uploader)

    monitor = makeUploadMonitor(em, tmp_path, event)
    monitor.trajectoryThroughFOV = lambda ev: (0, 0, 0, 0, 0, 0, 0)
    ev_con = SimpleNamespace(stationID="XX0001", network_name=None, camera_group_name=None, latitude=45.0,
                             longitude=-80.0, elevation=100.0)

    # First check: matched, every upload attempt fails
    em.EventMonitor.checkEvents(monitor, ev_con)
    assert event.uuid not in monitor.processed

    # Second check: the trajectory no longer matches, but the earlier match is uploaded
    distances['km'] = 1000.0
    em.EventMonitor.checkEvents(monitor, ev_con)
    assert event.uuid in monitor.uploaded
    assert event.uuid in monitor.processed



def testFailedEventDoesNotHoldUpOthers(em, tmp_path, monkeypatch, no_products):
    """ An error in the check of one event is logged and that event stays unprocessed, while the other events of
        the check go on.
    """

    monkeypatch.setattr(em, 'time', _FastTime())
    uploader = _Uploader(failures=0)
    monkeypatch.setattr(em, 'uploadSFTP', uploader)

    broken = makeRequestedEvent(em, "20261201_030000", "broken")
    good = makeRequestedEvent(em, "20261201_040000", "good")

    monitor = makeUploadMonitor(em, tmp_path, broken, more_events=[good])
    ev_con = SimpleNamespace(stationID="XX0001", network_name=None, camera_group_name=None)

    # The files of the first event can not be read
    def capturedFiles(ev):
        if ev.uuid == broken.uuid:
            raise RuntimeError("broken night")
        return [str(tmp_path/"FF_XX0001_20261201_040000_000_000000.fits")]

    monitor.getCapturedFileList = capturedFiles

    em.EventMonitor.checkEvents(monitor, ev_con)

    assert good.uuid in monitor.uploaded
    assert broken.uuid not in monitor.processed


def testRaDecEventDeferredBeforeProducts(em, monkeypatch):
    """ An Ra/Dec event which finds no upload attempts left in the check is left to the next check before its
        products (thumbnails, plots) are made.
    """

    def noProducts(*args, **kwargs):
        raise AssertionError("products made")

    monkeypatch.setattr(em, 'saveThumbnailsRaDec', noProducts)

    stand_in = SimpleNamespace(handleFutureEvents=lambda ev, fe: (fe, False), upload_attempts_left=0,
                               uploads_deferred=set(), no_upload=False)
    event = SimpleNamespace(uuid="radec-uuid", jd_start=2461000.5, jd_end=2461000.6, ra=10.0, dec=20.0, dt=0,
                            suffix="event")
    sys_con = SimpleNamespace(stationID="XX0001")

    em.EventMonitor.processRaDecEvent(stand_in, event, 0, sys_con, None)

    assert event.uuid in stand_in.uploads_deferred



def testUploadProgressKeepsHeartbeatCurrent(em, tmp_path, monkeypatch, requested_event, no_products):
    """ A long upload which makes progress keeps the heartbeat of the monitor current, so a slow link is not
        taken for a hung monitor.
    """

    import multiprocessing

    monkeypatch.setattr(em, 'time', _FastTime())

    monitor = makeUploadMonitor(em, tmp_path, requested_event)
    monitor.heartbeat = multiprocessing.Value('l', 0, lock=False)
    ev_con = SimpleNamespace(stationID="XX0001", network_name=None, camera_group_name=None)

    # The upload reports its progress, the heartbeat is reset before so only the progress can set it
    def upload(*args, **kwargs):
        monitor.heartbeat.value = 0
        kwargs['progress_callback'](1024)
        return True

    monkeypatch.setattr(em, 'uploadSFTP', upload)

    assert em.EventMonitor.doUpload(monitor, requested_event, ev_con, [])
    assert monitor.heartbeat.value > 0



# ---------------------------------------------------------------------------
# Test runs and the -k/-n settings

def testTestModeNeverUploads(em):
    """ A test run (test_mode=True) of an event which names the station in stations_required reaches doUpload
        with test_mode=True, not as keep_files with test_mode left False (which uploaded for real).
    """

    calls = []

    def doUpload(event, evcon, file_list, keep_files=None, no_upload=None, test_mode=False, write_log=False):
        calls.append({'keep_files': keep_files, 'no_upload': no_upload, 'test_mode': test_mode})
        return True

    stand_in = SimpleNamespace(
        handleFutureEvents=lambda ev, fe: (fe, False),
        getCapturedFileList=lambda ev: ["/nonexistent/FF_XX0001_20261201_030000_000_000000.fits"],
        searchByTime=lambda ev: [],
        frFileInList=lambda fl: False,
        markEventAsProcessed=lambda ev: None,
        markEventAsUploaded=lambda ev, fl: None,
        doUpload=doUpload,
        uploads_deferred=set())
    event = SimpleNamespace(dt="20261201_030000", uuid="test-uuid", require_FR=0, stations_required="XX0001",
                            latLonAzElToLatLonLatLon=lambda: None)
    ev_con = SimpleNamespace(stationID="XX0001")

    em.EventMonitor.processLatLonEvent(stand_in, event, 0, ev_con, None, test_mode=True)

    assert len(calls) == 1
    assert calls[0]['test_mode'] is True


def testNoUploadSettingSkipsUpload(em, tmp_path, monkeypatch, requested_event, no_products):
    """ The no_upload setting of the monitor (-n on the command line) assembles the files but never uploads
        them and leaves the event unprocessed, and keep_files (-k) keeps the working files.
    """

    monkeypatch.setattr(em, 'time', _FastTime())
    uploader = _Uploader(failures=0)
    monkeypatch.setattr(em, 'uploadSFTP', uploader)

    monitor = makeUploadMonitor(em, tmp_path, requested_event)
    monitor.no_upload = True
    monitor.keep_files = True
    ev_con = SimpleNamespace(stationID="XX0001", network_name=None, camera_group_name=None)

    assert not em.EventMonitor.doUpload(monitor, requested_event, ev_con, [])
    assert uploader.calls == 0

    # The event stays unprocessed for the station's own monitor
    assert requested_event.uuid in monitor.uploads_deferred

    # The archive and the working directory are kept, apart from the directory of the station's uploads
    event_dir = os.path.join(str(tmp_path), "EventMonitorNoUpload")
    assert os.path.isdir(event_dir)
    assert any(name.endswith(".tar.bz2") for name in os.listdir(event_dir))

    # A later check of the same run does not assemble the files again
    made = []
    monkeypatch.setattr(em, 'stackFFs', lambda *args, **kwargs: made.append(True))
    assert not em.EventMonitor.doUpload(monitor, requested_event, ev_con, [])
    assert not made



@pytest.mark.parametrize("no_upload", [False, True])
def testFailedAssemblyIsTriedOnce(em, tmp_path, monkeypatch, requested_event, no_products, no_upload):
    """ Files which can not be assembled (e.g. on a full disk) are tried once, with and without uploads (-n):
        the partial files are removed and no later check tries the event again.
    """

    monkeypatch.setattr(em, 'time', _FastTime())
    uploader = _Uploader(failures=0)
    monkeypatch.setattr(em, 'uploadSFTP', uploader)

    monitor = makeUploadMonitor(em, tmp_path, requested_event)
    monitor.no_upload = no_upload
    ev_con = SimpleNamespace(stationID="XX0001", network_name=None, camera_group_name=None)
    (tmp_path/"FF_XX0001_20261201_030000_000_000000.fits").write_bytes(b"0"*100)

    # The files are copied, then the disk is full
    made = []
    def failingStack(directory, *args, **kwargs):
        made.append(os.listdir(directory))
        raise OSError("disk full")

    monkeypatch.setattr(em, 'stackFFs', failingStack)

    for _ in range(5):
        em.EventMonitor.checkEvents(monitor, ev_con)

    assert len(made) == 1
    assert len(made[0]) == 1, 'the test did not copy the file'
    assert uploader.calls == 0
    assert requested_event.uuid in monitor.events_given_up

    # Nothing is left on the disk
    assert not os.path.exists(str(tmp_path/"EventMonitor"))
    assert not os.path.exists(str(tmp_path/"EventMonitorNoUpload"))



def testFailedAssemblySkipsOtherTrajectories(em, tmp_path, monkeypatch, requested_event, no_products):
    """ An event with many versions of its trajectory is not assembled again for every one of them after the
        assembly failed.
    """

    monkeypatch.setattr(em, 'time', _FastTime())
    monkeypatch.setattr(em, 'uploadSFTP', _Uploader(failures=0))

    made = []
    def failingStack(*args, **kwargs):
        made.append(True)
        raise OSError("disk full")

    monkeypatch.setattr(em, 'stackFFs', failingStack)

    # Every version is within the close radius, and the event is still unprocessed in the database (as after a
    #   failed write), so only the monitor's own record can end the loop
    monkeypatch.setattr(em, 'calculateClosestPoint', lambda *args: (0.0, 0.0, 0.0))
    monitor = makeUploadMonitor(em, tmp_path, requested_event)
    monitor.markEventAsProcessed = lambda ev: None
    monitor.trajectoryThroughFOV = lambda ev: (1, 0, 0, 0, 0, 0, 0)
    requested_event.stations_required = ""
    requested_event.close_radius = requested_event.far_radius = 100
    requested_event.hasCartSD = lambda: False
    requested_event.hasPolarSD = lambda: False
    requested_event.elev_is_max = False
    requested_event.appendPopulation = lambda population, n: [requested_event]*20
    ev_con = SimpleNamespace(stationID="XX0001", network_name=None, camera_group_name=None, latitude=45.0,
        longitude=-80.0, elevation=100.0)

    em.EventMonitor.checkEvents(monitor, ev_con)

    assert len(made) == 1



def testFailingUploadIsGivenUp(em, tmp_path, monkeypatch, requested_event, no_products):
    """ An upload which always fails is tried in a limited number of checks, then the event is given up. """

    monkeypatch.setattr(em, 'time', _FastTime())
    uploader = _Uploader(failures=10**6)
    monkeypatch.setattr(em, 'uploadSFTP', uploader)

    monitor = makeUploadMonitor(em, tmp_path, requested_event)
    ev_con = SimpleNamespace(stationID="XX0001", network_name=None, camera_group_name=None)

    for _ in range(em.EVENT_MONITOR_MAX_TRIES - 1):
        em.EventMonitor.checkEvents(monitor, ev_con)
    assert requested_event.uuid not in monitor.processed

    for _ in range(10):
        em.EventMonitor.checkEvents(monitor, ev_con)
    assert requested_event.uuid in monitor.processed
    assert requested_event.uuid not in monitor.uploaded
    assert uploader.calls == em.EVENT_MONITOR_MAX_TRIES*UPLOAD_ATTEMPTS_PER_CHECK



def testNothingAssembledWithoutServer(em, tmp_path, monkeypatch, requested_event, no_products):
    """ The files are not assembled while the upload server can not be reached. The event is uploaded once the
        server is back, and given up if it stays away.
    """

    monkeypatch.setattr(em, 'time', _FastTime())
    uploader = _Uploader(failures=0)
    monkeypatch.setattr(em, 'uploadSFTP', uploader)
    made = []
    monkeypatch.setattr(em, 'stackFFs', lambda *args, **kwargs: made.append(True))
    ev_con = SimpleNamespace(stationID="XX0001", network_name=None, camera_group_name=None)

    # Every failed connection takes an upload attempt of the check
    monitor = makeUploadMonitor(em, tmp_path, requested_event)
    connections = []
    monitor.serverReachable = lambda: connections.append(True)
    em.EventMonitor.checkEvents(monitor, ev_con)
    assert len(connections) == UPLOAD_ATTEMPTS_PER_CHECK
    assert requested_event.uuid not in monitor.processed
    assert not made
    assert not os.path.exists(str(tmp_path/"EventMonitor"))

    # The server is back
    monitor.serverReachable = lambda: True
    em.EventMonitor.checkEvents(monitor, ev_con)
    assert len(made) == 1
    assert requested_event.uuid in monitor.uploaded

    # A server which stays away
    monitor = makeUploadMonitor(em, tmp_path, requested_event)
    monitor.serverReachable = lambda: False
    for _ in range(em.EVENT_MONITOR_MAX_TRIES + 5):
        em.EventMonitor.checkEvents(monitor, ev_con)
    assert requested_event.uuid in monitor.events_given_up
    assert len(made) == 1
    assert uploader.calls == 1



def testServerReachable(em):
    """ A listening server is reachable, a closed port is not. """

    import socket

    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    port = server.getsockname()[1]
    stand_in = SimpleNamespace(syscon=SimpleNamespace(hostname="127.0.0.1"), config=SimpleNamespace(host_port=port))

    assert em.EventMonitor.serverReachable(stand_in)
    server.close()
    assert not em.EventMonitor.serverReachable(stand_in)



def testFailingCheckIsGivenUp(em, tmp_path, monkeypatch, requested_event, no_products):
    """ An event whose check always fails before its upload is tried in a limited number of checks. """

    monkeypatch.setattr(em, 'time', _FastTime())
    monitor = makeUploadMonitor(em, tmp_path, requested_event)
    ev_con = SimpleNamespace(stationID="XX0001", network_name=None, camera_group_name=None)

    calls = []
    def capturedFiles(ev):
        calls.append(True)
        raise RuntimeError("broken night")

    monitor.getCapturedFileList = capturedFiles

    for _ in range(2*em.EVENT_MONITOR_MAX_TRIES):
        em.EventMonitor.checkEvents(monitor, ev_con)

    assert len(calls) == em.EVENT_MONITOR_MAX_TRIES
    assert requested_event.uuid in monitor.processed



def makeDatabaseMonitor(em, tmp_path):
    """ An event monitor with a real database in a temporary directory, which is never started. """

    config = SimpleNamespace(data_dir=str(tmp_path), event_monitor_db_name="event_monitor.db",
        event_monitor_check_interval=30, event_monitor_webpage="http://example.invalid", hostname="example.invalid",
        event_monitor_remote_dir="files", stationID="XX0001")

    return em.EventMonitor(config)


def testTriesSurviveRestart(em, tmp_path):
    """ The number of tries is kept in the database, so a restarted monitor goes on with the count, and an event
        given up on is not tried by it.
    """

    monitor = makeDatabaseMonitor(em, tmp_path)
    assert monitor.addEvent(em.EventContainer("20261201_030000", 45.0, -80.0, 100.0))
    event, = monitor.getUnprocessedEventsfromDB()

    # A check counts an event once
    assert monitor.eventTries(event) == 0
    monitor.countEventTry(event)
    monitor.countEventTry(event)
    assert monitor.eventTries(event) == 1

    # The count goes on after a restart
    restarted = makeDatabaseMonitor(em, tmp_path)
    assert restarted.eventTries(event) == 1
    restarted.countEventTry(event)
    assert restarted.eventTries(event) == 2

    restarted.giveUpOnEvent(event, "test")
    assert makeDatabaseMonitor(em, tmp_path).getUnprocessedEventsfromDB() == []



def testTriesCountedWithoutDatabase(em, tmp_path):
    """ The tries are counted and an event can be given up on also when the database can not be written, and the
        database with the waiting events is not deleted.
    """

    monitor = makeDatabaseMonitor(em, tmp_path)
    assert monitor.addEvent(em.EventContainer("20261201_030000", 45.0, -80.0, 100.0))
    event, = monitor.getUnprocessedEventsfromDB()

    class _FullDisk(object):
        def cursor(self):
            raise em.sqlite3.OperationalError("database or disk is full")

    monitor.db_conn = _FullDisk()
    for expected in (1, 2):
        monitor.tries_counted = set()
        monitor.countEventTry(event)
        assert monitor.eventTries(event) == expected

    monitor.giveUpOnEvent(event, "test")
    assert event.uuid in monitor.events_given_up

    # The event is still in the database
    assert len(makeDatabaseMonitor(em, tmp_path).getUnprocessedEventsfromDB()) == 1



def testRecreatedDatabaseTakesEvents(em, tmp_path, monkeypatch):
    """ A database created again after an error has all the columns, so events can be added to it. """

    monkeypatch.setattr(em, 'time', _FastTime())
    monitor = makeDatabaseMonitor(em, tmp_path)
    monitor.recoverFromDatabaseError()

    assert monitor.addEvent(em.EventContainer("20261201_030000", 45.0, -80.0, 100.0))
    assert len(monitor.getUnprocessedEventsfromDB()) == 1



def testNoUploadRunLeavesEventsUnprocessed(em):
    """ A run without uploads (-n) never marks an event processed in the station's database, also when no
        trajectory matched, so the station's own monitor still checks it.
    """

    writes = []

    class _Database(object):
        def cursor(self):
            writes.append(True)
            raise RuntimeError("no database")

    stand_in = SimpleNamespace(no_upload=True, db_conn=_Database(), recoverFromDatabaseError=lambda: None)
    event = SimpleNamespace(dt="20261201_030000", uuid="test-uuid")

    em.EventMonitor.markEventAsProcessed(stand_in, event)

    assert not writes, 'the database was written'



# ---------------------------------------------------------------------------
# Config file

def testUploadSectionDatabaseName(em):
    """ event_monitor_db_name in the [Upload] section sets the database name and leaves the watchlist address
        alone.
    """

    import RMS.ConfigReader as cr

    parser = configparser.RawConfigParser()
    parser.read_string("[Upload]\nevent_monitor_db_name: my_events.db\n")

    config = cr.Config()
    default_page = config.event_monitor_webpage
    cr.parseUpload(config, parser)

    assert config.event_monitor_db_name == "my_events.db"
    assert config.event_monitor_webpage == default_page

    # An empty value keeps the default name
    parser = configparser.RawConfigParser()
    parser.read_string("[Upload]\nevent_monitor_db_name:\n")
    config = cr.Config()
    cr.parseUpload(config, parser)

    assert config.event_monitor_db_name == "event_monitor.db"
