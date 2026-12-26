""" Unit tests for the option event_monitor_keep_days: the archives of the uploaded events stay on the station for some
    days, and never take the disk space of the nights. The uploads are stand-ins, there is no network.
"""

from __future__ import print_function, division, absolute_import

import os
import sys
import time

import pytest


RMS_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
sys.path.insert(0, RMS_ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

pytest.importorskip("paramiko")

import RMS.ConfigReader as cr
import RMS.DeleteOldObservations as dob
import RMS.EventMonitor as em
from test_EventMonitorChecks import _FastTime, _Uploader, makeRequestedEvent, makeUploadMonitor


ARCHIVE = "XX0001_20261201_030000_event.tar.bz2"

GB = 1024**3


def makeConfig(tmp_path, keep_days):
    """ The configuration of the template, with the data directory of the test.

    Arguments:
        tmp_path: [Path] Data directory.
        keep_days: [int] Value of event_monitor_keep_days.

    Return:
        [Config] The configuration.
    """

    config = cr.parse(os.path.join(RMS_ROOT, '.config'))
    config.data_dir = str(tmp_path)
    config.quota_management_enabled = False
    config.event_monitor_keep_days = keep_days

    return config


def uploadEvent(tmp_path, monkeypatch, keep_days, failures=0, free_space=1000*GB):
    """ Upload the files of one event with doUpload().

    Arguments:
        tmp_path: [Path] Data directory.
        monkeypatch: [fixture] The pytest monkeypatch.
        keep_days: [int] Value of event_monitor_keep_days, or None to use the default of the template.

    Keyword arguments:
        failures: [int] Number of the uploads which fail first.
        free_space: [float] Free disk space (bytes).

    Return:
        (status, kept): [tuple] Status of the upload and the names of the kept archives.
    """

    monkeypatch.setattr(em, 'stackFFs', lambda *args, **kwargs: None)
    monkeypatch.setattr(em, 'batchFFtoImage', lambda *args, **kwargs: None)
    monkeypatch.setattr(em, 'time', _FastTime())
    monkeypatch.setattr(em, 'uploadSFTP', _Uploader(failures))
    monkeypatch.setattr(em, 'availableSpace', lambda path: free_space, raising=False)

    event = makeRequestedEvent(em, "20261201_030000", "test-uuid")
    monitor = makeUploadMonitor(em, tmp_path, event)
    config = makeConfig(tmp_path, keep_days)
    if keep_days is None:
        config = cr.parse(os.path.join(RMS_ROOT, '.config'))
        config.data_dir = str(tmp_path)
    config.stationID = "XX0001"
    monitor.syscon = config

    status = em.EventMonitor.doUpload(monitor, event, config, [])

    # The work directory is removed in every case
    assert not (tmp_path/"EventMonitor").exists()

    kept_dir = tmp_path/"EventMonitorArchive"

    return status, sorted(os.listdir(str(kept_dir))) if kept_dir.is_dir() else []


def testArchiveIsKeptAfterTheUpload(tmp_path, monkeypatch):
    """ With the option the uploaded archive stays on the station. """

    assert uploadEvent(tmp_path, monkeypatch, 14) == (True, [ARCHIVE])


def testNothingIsKeptByDefault(tmp_path, monkeypatch):
    """ Without the option the archive is deleted after the upload, as before. """

    assert uploadEvent(tmp_path, monkeypatch, None) == (True, [])


def testNotUploadedArchiveIsNotKept(tmp_path, monkeypatch):
    """ The archive of a failed upload is not kept, it is made again at the next check. """

    assert uploadEvent(tmp_path, monkeypatch, 14, failures=1000) == (False, [])


def testArchiveIsNotKeptOnAFullDisk(tmp_path, monkeypatch):
    """ When the free space could be needed for the next night, the archive is not kept. """

    assert uploadEvent(tmp_path, monkeypatch, 14, free_space=5*GB) == (True, [])


def testFailureToKeepDoesNotFailTheUpload(tmp_path, monkeypatch):
    """ An archive which can not be kept does not make the upload count as failed. """

    # A file in the place of the directory
    (tmp_path/"EventMonitorArchive").write_bytes(b"")

    assert uploadEvent(tmp_path, monkeypatch, 14) == (True, [])


def makeStation(tmp_path, ages):
    """ Make kept event archives with the given ages, and a night with its archive.

    Arguments:
        tmp_path: [Path] Data directory.
        ages: [list] Ages of the event archives in days.
    """

    for name in ("CapturedFiles", "ArchivedFiles"):
        (tmp_path/name/"XX0001_20261215_000000_000000").mkdir(parents=True)
    (tmp_path/"ArchivedFiles"/"XX0001_20261215_000000_000000_detected.tar.bz2").write_bytes(b"night")

    (tmp_path/"EventMonitorArchive").mkdir()
    for age in ages:
        path = tmp_path/"EventMonitorArchive"/"XX0001_age{:02d}_event.tar.bz2".format(age)
        path.write_bytes(b"event")
        os.utime(str(path), (time.time() - 86400*age, )*2)


def keptAges(tmp_path):
    """ Ages of the kept event archives which are left.

    Arguments:
        tmp_path: [Path] Data directory.

    Return:
        [list] The ages in days.
    """

    return sorted(int(name.split('_')[1][3:]) for name in os.listdir(str(tmp_path/"EventMonitorArchive")))


@pytest.mark.parametrize('keep_days, left', [(14, [1, 13]), (0, [1, 13, 15, 40])])
def testCleanUpLimitsTheDays(tmp_path, monkeypatch, keep_days, left):
    """ The clean-up before the night deletes the event archives older than the limit, and nothing else. When the
        option was switched off, the archives kept earlier stay while there is enough space.
    """

    makeStation(tmp_path, [1, 13, 15, 40])
    monkeypatch.setattr(dob, 'availableSpace', lambda path: 1000*GB)
    config = makeConfig(tmp_path, keep_days)

    assert dob.deleteOldObservations(config.data_dir, config.captured_dir, config.archived_dir, config, duration=3600)

    assert keptAges(tmp_path) == left
    assert len(os.listdir(str(tmp_path/"CapturedFiles"))) == 1
    assert len(os.listdir(str(tmp_path/"ArchivedFiles"))) == 2


def testEventArchivesAreDeletedBeforeTheNights(tmp_path, monkeypatch):
    """ When the space for the next night is short, the oldest event archives are deleted first, only as many as
        needed, and the nights stay.
    """

    makeStation(tmp_path, [1, 2, 3])
    monkeypatch.setattr(dob.time, 'sleep', lambda t: None)

    # Every event archive takes 10 GB, and the next night fits when two of them are gone
    config = makeConfig(tmp_path, 14)
    needed = dob.nextNightSpaceNeeded(config, 3600)
    monkeypatch.setattr(dob, 'availableSpace', lambda path: needed + 15*GB - 10*GB*len(keptAges(tmp_path)))

    assert dob.deleteOldObservations(config.data_dir, config.captured_dir, config.archived_dir, config, duration=3600)

    assert keptAges(tmp_path) == [1]
    assert len(os.listdir(str(tmp_path/"CapturedFiles"))) == 1
    assert len(os.listdir(str(tmp_path/"ArchivedFiles"))) == 2


@pytest.mark.parametrize('text, expected, warns', [('14', 14, False), ('', 0, False), ('yes', 0, True),
    ('-3', 0, True)])
def testOptionIsRead(tmp_path, caplog, text, expected, warns):
    """ The option is read from the config, and a value which is not a number of days is off with a warning. """

    with open(os.path.join(RMS_ROOT, '.config')) as f:
        template = f.read()
    assert template.count("\nevent_monitor_keep_days: 0\n") == 1

    config_path = str(tmp_path/'.config')
    with open(config_path, 'w') as f:
        f.write(template.replace("\nevent_monitor_keep_days: 0\n", "\nevent_monitor_keep_days: {:s}\n".format(text)))

    assert cr.parse(config_path).event_monitor_keep_days == expected
    assert any("event_monitor_keep_days" in message for message in caplog.messages) == warns
