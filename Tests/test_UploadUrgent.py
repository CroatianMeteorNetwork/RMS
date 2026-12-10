""" Tests of urgent uploads and SSH failure cool-off in RMS.UploadManager. """

from __future__ import print_function, division, absolute_import

import os
import time
from types import SimpleNamespace

import paramiko
import pytest

import RMS.UploadManager as um


def makeConfig(tmp_path):
    """ Minimal configuration for UploadManager tests. """

    return SimpleNamespace(
        data_dir=str(tmp_path),
        upload_queue_file="FILES_TO_UPLOAD.inf",
        hostname="example.invalid",
        stationID="US0001",
        remote_dir="files",
        rsa_private_key=None,
        host_port=22,
    )


def makeFile(path, content=b"frame-request-tar"):
    """ Write a small file on disk and return its string path. """

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(content)
    return path


@pytest.fixture
def manager(tmp_path):
    """ Create an UploadManager and cleanly shut down its SyncManager after each test. """

    m = um.UploadManager(makeConfig(tmp_path))
    try:
        yield m
    finally:
        m._shutdownManager()


def test_urgent_bypasses_upload_delay_in_single_session(tmp_path, manager, monkeypatch):
    """ Urgent files upload together in one SFTP session without waking or touching the delayed normal queue. """

    normal = makeFile(str(tmp_path / "ArchivedFiles" / "night.tar.bz2"))
    tar1 = makeFile(str(tmp_path / "FrameRequests" / "outbox" / "w1.tar"))
    tar2 = makeFile(str(tmp_path / "FrameRequests" / "outbox" / "w2.tar"))

    manager.addFiles([normal])
    manager.delayNextUpload(delay=3600)

    with manager.last_runtime_lock:
        manager.last_runtime.value = time.time()
        saved_last = manager.last_runtime.value
    with manager.next_runtime_lock:
        saved_next = manager.next_runtime.value

    calls = []

    def fakeUploadSFTP(hostname, username, dir_local, dir_remote, file_list, error_info=None, **kwargs):
        calls.append((dir_local, list(file_list)))
        return True

    monkeypatch.setattr(um, "uploadSFTP", fakeUploadSFTP)

    manager.addUrgentFiles([tar1, tar2, tar1, normal])

    # Duplicate tar1 and already-queued normal file are not re-added; timers are untouched
    assert manager.getUrgentFileList() == [tar1, tar2]
    assert manager.urgent_pending.is_set()
    assert os.path.isfile(manager.urgent_queue_file_path)
    with manager.last_runtime_lock:
        assert manager.last_runtime.value == saved_last
    with manager.next_runtime_lock:
        assert manager.next_runtime.value == saved_next

    manager.uploadUrgentData(jitter_s=0)

    # Both urgent files went in one SFTP session; normal file stayed in the delayed normal queue
    assert calls == [(os.path.dirname(tar1), ["w1.tar", "w2.tar"])]
    assert not manager.urgent_pending.is_set()
    assert manager.getUrgentFileList() == []
    assert not os.path.exists(manager.urgent_queue_file_path)
    assert manager.getFileList() == [normal]


def test_urgent_failure_exponential_cooldown_and_reset(tmp_path, manager, monkeypatch):
    """ Transient urgent failures fall back to normal queue, cool off exponentially, and reset on success. """

    t_now = [1000000.0]
    monkeypatch.setattr(um.time, "time", lambda: t_now[0])
    monkeypatch.setattr(um.random, "uniform", lambda a, b: 0.0)

    tar1 = makeFile(str(tmp_path / "outbox" / "w1.tar"))
    tar2 = makeFile(str(tmp_path / "outbox" / "w2.tar"))
    tar3 = makeFile(str(tmp_path / "outbox" / "w3.tar"))

    with manager.last_runtime_lock:
        manager.last_runtime.value = t_now[0] - 10.0

    calls = []
    should_succeed = [False]

    def fakeUploadSFTP(hostname, username, dir_local, dir_remote, file_list, error_info=None, **kwargs):
        calls.append(list(file_list))
        return should_succeed[0]

    monkeypatch.setattr(um, "uploadSFTP", fakeUploadSFTP)

    # First failure: 1 SFTP try, moves tar1 to normal queue without resetting last_runtime, starts 5-min cool-off
    manager.addUrgentFiles([tar1])
    manager.uploadUrgentData(jitter_s=0)

    assert calls == [["w1.tar"]]
    assert tar1 in manager.getFileList()
    with manager.last_runtime_lock:
        assert manager.last_runtime.value == t_now[0] - 10.0
    assert manager._urgentCooldownRemaining() == pytest.approx(um.URGENT_COOLDOWN_S)

    # During cool-off: tar2 goes straight to normal queue with ZERO new SSH connections
    t_now[0] += 60.0
    manager.addUrgentFiles([tar2])
    manager.uploadUrgentData(jitter_s=0)

    assert len(calls) == 1
    assert tar2 in manager.getFileList()

    # After cool-off expires: another failure doubles cool-off to 10 min
    t_now[0] += um.URGENT_COOLDOWN_S
    manager.addUrgentFiles([tar3])
    manager.uploadUrgentData(jitter_s=0)

    assert len(calls) == 2
    assert manager._urgentCooldownRemaining() == pytest.approx(2*um.URGENT_COOLDOWN_S)

    # A successful regular uploadData() clears the urgent cool-off completely
    should_succeed[0] = True
    manager.uploadData(retries=1)
    assert manager._urgentCooldownRemaining() == 0.0
    with manager.urgent_cooldown_lock:
        assert manager.urgent_backoff_s.value == 0.0


def test_auth_failure_long_cooldown_and_no_rapid_retries(tmp_path, manager, monkeypatch):
    """ SSH authentication rejection enters a 1-hour cool-off immediately on both urgent and regular paths. """

    t_now = [2000000.0]
    monkeypatch.setattr(um.time, "time", lambda: t_now[0])
    monkeypatch.setattr(um.random, "uniform", lambda a, b: 0.0)

    tar1 = makeFile(str(tmp_path / "outbox" / "auth1.tar"))
    normal = makeFile(str(tmp_path / "ArchivedFiles" / "night.tar.bz2"))

    calls = []

    def fakeAuthFail(hostname, username, dir_local, dir_remote, file_list, error_info=None, **kwargs):
        calls.append(list(file_list))
        if error_info is not None:
            error_info["auth_failed"] = True
        return False

    monkeypatch.setattr(um, "uploadSFTP", fakeAuthFail)

    # Urgent auth failure: 1 try, 60-min cool-off on both urgent_cooldown_until and next_runtime
    manager.addUrgentFiles([tar1])
    manager.uploadUrgentData(jitter_s=0)

    assert calls == [["auth1.tar"]]
    assert manager._urgentCooldownRemaining() == pytest.approx(um.URGENT_AUTH_COOLDOWN_S)
    with manager.next_runtime_lock:
        assert manager.next_runtime.value == pytest.approx(t_now[0] + um.URGENT_AUTH_COOLDOWN_S)

    # Regular uploadData() auth failure: stops after 1 attempt (not retries=5) and doubles to 2 h cap
    calls.clear()
    t_now[0] += um.URGENT_AUTH_COOLDOWN_S + 10.0
    manager.addFiles([normal])
    manager.uploadData(retries=5)

    assert len(calls) == 1
    assert manager._urgentCooldownRemaining() == pytest.approx(um.URGENT_AUTH_MAX_COOLDOWN_S)
    with manager.next_runtime_lock:
        assert manager.next_runtime.value == pytest.approx(t_now[0] + um.URGENT_AUTH_MAX_COOLDOWN_S)


def test_get_ssh_client_sets_auth_failed(monkeypatch):
    """ getSSHClient records auth_failed=True when SSH key and agent authentication are rejected. """

    class FakeSSHClient(object):
        def set_missing_host_key_policy(self, policy):
            pass

        def connect(self, *args, **kwargs):
            raise paramiko.AuthenticationException("Authentication failed.")

        def close(self):
            pass

    monkeypatch.setattr(um.paramiko, "SSHClient", FakeSSHClient)

    error_info = {}
    client = um.getSSHClient("example.invalid", username="us0001", key_filename="/tmp/fake_key",
        error_info=error_info)

    assert client is None
    assert error_info.get("auth_failed") is True


def test_urgent_queue_persists_across_restart(tmp_path):
    """ Leftover urgent files saved in .urgent are reloaded when a new UploadManager starts. """

    tar1 = makeFile(str(tmp_path / "outbox" / "recover.tar"))

    m1 = um.UploadManager(makeConfig(tmp_path))
    try:
        m1.addUrgentFiles([tar1])
        assert os.path.isfile(m1.urgent_queue_file_path)
    finally:
        m1._shutdownManager()

    m2 = um.UploadManager(makeConfig(tmp_path))
    try:
        m2.loadUrgentQueue()
        assert m2.getUrgentFileList() == [tar1]
        assert m2.urgent_pending.is_set()
    finally:
        m2._shutdownManager()


def test_urgent_exit_during_jitter_falls_back_to_normal_queue(tmp_path, manager, monkeypatch):
    """ Stopping UploadManager during the urgent startup jitter preserves the file in the normal queue. """

    tar1 = makeFile(str(tmp_path / "outbox" / "stop_jitter.tar"))

    calls = []
    monkeypatch.setattr(um, "uploadSFTP", lambda *a, **k: calls.append(a) or True)
    monkeypatch.setattr(um.random, "uniform", lambda a, b: 10.0)

    def stopOnFirstSleep(_):
        manager.exit.set()

    monkeypatch.setattr(um.time, "sleep", stopOnFirstSleep)

    manager.addUrgentFiles([tar1])
    manager.uploadUrgentData(jitter_s=20.0)

    assert calls == []
    assert tar1 in manager.getFileList()
    assert not os.path.exists(manager.urgent_queue_file_path)


def test_concurrent_add_urgent_preserves_in_flight_on_disk(tmp_path, manager, monkeypatch):
    """ Queueing a new urgent file while another batch is uploading keeps in-flight files in .urgent. """

    tar1 = makeFile(str(tmp_path / "outbox" / "w1.tar"))
    tar2 = makeFile(str(tmp_path / "outbox" / "w2.tar"))
    persisted_mid_upload = []

    def fakeUploadSFTP(hostname, username, dir_local, dir_remote, file_list, error_info=None, **kwargs):
        if file_list == ["w1.tar"]:
            # Simulate parent queueing tar2 while tar1 is mid-SFTP
            manager.addUrgentFiles([tar2])
            with open(manager.urgent_queue_file_path) as f:
                persisted_mid_upload.extend(line.strip() for line in f if line.strip())
        return True

    monkeypatch.setattr(um, "uploadSFTP", fakeUploadSFTP)

    manager.addUrgentFiles([tar1])
    manager.uploadUrgentData(jitter_s=0)

    # Both the in-flight tar1 and newly queued tar2 must have been persisted together
    assert persisted_mid_upload == [tar1, tar2]
    # After tar1 succeeded, tar2 remains queued and pending on disk
    assert manager.urgent_pending.is_set()
    assert manager.getUrgentFileList() == [tar2]
    with open(manager.urgent_queue_file_path) as f:
        assert [line.strip() for line in f if line.strip()] == [tar2]

    # Second pass uploads tar2 and clears everything
    manager.uploadUrgentData(jitter_s=0)
    assert not manager.urgent_pending.is_set()
    assert not os.path.exists(manager.urgent_queue_file_path)


def test_upload_disabled_isolates_fallback_queue_from_regular_archives(tmp_path, monkeypatch):
    """ When upload_enabled is False, UploadManager never loads or uploads stale FILES_TO_UPLOAD.inf entries. """

    stale_meta = makeFile(str(tmp_path / "ArchivedFiles" / "CA0001_metadata.tar.bz2"))
    stale_img = makeFile(str(tmp_path / "ArchivedFiles" / "CA0001_imgdata.tar.bz2"))
    tar1 = makeFile(str(tmp_path / "FrameRequests" / "outbox" / "w1.tar"))

    regular_queue_file = str(tmp_path / "FILES_TO_UPLOAD.inf")
    with open(regular_queue_file, "w") as f:
        f.write(stale_meta + "\n" + stale_img + "\n")

    cfg = makeConfig(tmp_path)
    cfg.upload_enabled = False
    m = um.UploadManager(cfg)
    try:
        m.loadQueue()
        assert m.getFileList() == []

        monkeypatch.setattr(um, "uploadSFTP", lambda *a, **k: False)
        monkeypatch.setattr(um.random, "uniform", lambda a, b: 0.0)

        m.addUrgentFiles([tar1])
        m.uploadUrgentData(jitter_s=0)

        # Failed urgent tar falls back to its own queue file, leaving FILES_TO_UPLOAD.inf untouched
        assert m.getFileList() == [tar1]
        assert m.upload_queue_file_path != regular_queue_file
        fallback_file = m.upload_queue_file_path
        assert os.path.isfile(fallback_file)
        with open(regular_queue_file) as f:
            assert [line.strip() for line in f if line.strip()] == [stale_meta, stale_img]
    finally:
        m._shutdownManager()

    # If the operator later enables regular uploads and restarts, pending .urgent_fallback entries
    #   are migrated into the active queue and .urgent_fallback is removed
    cfg_on = makeConfig(tmp_path)
    cfg_on.upload_enabled = True
    m2 = um.UploadManager(cfg_on)
    try:
        m2.loadQueue()
        assert m2.getFileList() == [stale_meta, stale_img, tar1]
        assert not os.path.exists(fallback_file)
        with open(regular_queue_file) as f:
            assert [line.strip() for line in f if line.strip()] == [stale_meta, stale_img, tar1]
    finally:
        m2._shutdownManager()
