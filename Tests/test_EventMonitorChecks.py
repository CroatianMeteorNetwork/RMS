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

    # A short timeout keeps the test fast (absent before the fix, when the download has no timeout)
    monkeypatch.setattr(em, 'EVENT_MONITOR_URL_TIMEOUT', 1, raising=False)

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



def makeUploadMonitor(em, tmp_path, event):
    """ An EventMonitor with the database replaced by a set of processed events and the files of the event found
        in the captured data, for running real checks (checkEvents, processLatLonEvent, doUpload) on one event.

    Arguments:
        em: [module] RMS.EventMonitor.
        tmp_path: [Path] Data directory.
        event: [EventContainer] The only unprocessed event.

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
            self.processed = set()
            self.uploaded = set()

        def getUnprocessedEventsfromDB(self, reprocess=False):
            return [event] if (event.uuid not in self.processed) else []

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

    return _Monitor()


@pytest.fixture
def requested_event(em):
    """ An event which names the station in stations_required, so its files are uploaded without a trajectory
        check.
    """

    event = em.EventContainer("20261201_030000", 45.0, -80.0, 100.0)
    event.uuid = "test-uuid"
    event.stations_required = "XX0001"
    event.require_FR = 0
    event.latLonAzElToLatLonLatLon = lambda *args, **kwargs: None

    return event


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
        them, and keep_files (-k) keeps the working files.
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

    # The archive and the working directory are kept
    event_dir = os.path.join(str(tmp_path), "EventMonitor")
    assert os.path.isdir(event_dir)
    assert any(name.endswith(".tar.bz2") for name in os.listdir(event_dir))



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
