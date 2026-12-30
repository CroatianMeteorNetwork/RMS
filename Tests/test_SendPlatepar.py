""" Tests of Utils.SendPlatepar, which sends a platepar to a station over SSH.

The station is a local SSH server on 127.0.0.1 with keys made for the test. Its files are served by the OpenSSH
sftp-server from a temporary folder, so the real client code runs against the real file server. The home
directory of the user is a temporary folder too, and no SSH agent is used. The link between the two can be
dropped, stopped or made to damage the data at a given request.
"""

from __future__ import print_function, division, absolute_import

import getpass
import json
import os
import shutil
import socket
import stat
import subprocess
import sys
import threading
import time

import pytest


paramiko = pytest.importorskip("paramiko")

import Utils.SendPlatepar as sp
from RMS.Formats.Platepar import Platepar


# Login of the test station
USERNAME = "rms"
PASSWORD = "throwaway-test-password"

# Name of the platepar in the config of the test station, not the default one
PLATEPAR_NAME = "platepar_test.cal"

# The request which puts the platepar in place
RENAME_REQUEST = b"posix-rename@openssh.com"


def findSFTPServer():
    """ Find the OpenSSH sftp-server binary, None if it is not installed. """

    for path in ("/usr/lib/openssh/sftp-server", "/usr/libexec/openssh/sftp-server", "/usr/libexec/sftp-server",
                 "/usr/lib/ssh/sftp-server", "/usr/libexec/ssh/sftp-server"):
        if os.path.isfile(path):
            return path

    return shutil.which("sftp-server")


SFTP_SERVER = findSFTPServer()


class LoginServer(paramiko.ServerInterface):
    """ The login of the test station: one public key and one password. """

    def __init__(self, station):
        """
        Arguments:
            station: [LocalStation] The station.
        """
        self.station = station

    def get_allowed_auths(self, username):
        """ Kinds of login which are offered. """
        return "publickey,password"

    def check_auth_publickey(self, username, key):
        """ Accept the key of the test user. """
        self.station.logins.append("publickey")
        if self.station.accept_key and (username == USERNAME) and (key == self.station.user_key):
            return paramiko.AUTH_SUCCESSFUL
        return paramiko.AUTH_FAILED

    def check_auth_password(self, username, password):
        """ Accept the password of the test user. """
        self.station.logins.append("password")
        if (username == USERNAME) and (password == PASSWORD):
            return paramiko.AUTH_SUCCESSFUL
        return paramiko.AUTH_FAILED

    def check_channel_request(self, kind, chanid):
        """ Allow sessions. """
        return paramiko.OPEN_SUCCEEDED

    def check_channel_subsystem_request(self, channel, name):
        """ Connect the channel to a new process of the file server. """
        self.station.serveFiles(channel)
        return True


class LocalStation(object):
    """ An SSH server on 127.0.0.1 which serves a temporary folder as the home directory of a station. """

    def __init__(self, root_dir, user_key):
        """
        Arguments:
            root_dir: [str] Home directory of the station.
            user_key: [paramiko.PKey] Key which is allowed to log in.
        """

        self.root_dir = root_dir
        self.user_key = user_key
        self.accept_key = True
        self.host_key = paramiko.ECDSAKey.generate()

        # Kinds of login which were tried, and the requests of the file transfer which were refused
        self.logins = []
        self.denied_requests = []

        # Called with all data sent to the file server. It returns the data to hand on, or None to drop the link
        self.on_data = lambda data: data

        self.transports = []
        self.processes = []

        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(5)
        self.port = self.sock.getsockname()[1]

        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self):
        """ Answer the connections until the server is closed. """

        while True:
            try:
                client, _ = self.sock.accept()
            except OSError:
                return

            transport = paramiko.Transport(client)
            transport.add_server_key(self.host_key)
            self.transports.append(transport)

            # A client which refuses the host key goes away here
            try:
                transport.start_server(event=threading.Event(), server=LoginServer(self))
            except Exception:
                pass

    def serveFiles(self, channel):
        """ Run a file server and move the data between it and the channel.

        Arguments:
            channel: [paramiko.Channel] Channel to the client.
        """

        near, far = socket.socketpair()
        cmd = [SFTP_SERVER, "-d", self.root_dir]
        if self.denied_requests:
            cmd += ["-P", ",".join(self.denied_requests)]
        self.processes.append(subprocess.Popen(cmd, stdin=far, stdout=far))
        far.close()

        def _toServer():
            """ Move the requests, until the link is dropped or closed. """
            while True:
                data = channel.recv(65536)
                data = self.on_data(data) if data else None
                if data is None:
                    channel.get_transport().close()
                    near.shutdown(socket.SHUT_WR)
                    return
                near.sendall(data)

        def _toClient():
            """ Move the replies. """
            try:
                while True:
                    data = near.recv(65536)
                    if not data:
                        return
                    channel.sendall(data)
            except (OSError, EOFError):
                pass

        for target in (_toServer, _toClient):
            threading.Thread(target=target, daemon=True).start()

    def path(self, *names):
        """ Path of a file on the station. """
        return os.path.join(self.root_dir, *names)

    def close(self):
        """ Stop the server and its processes. """

        self.sock.close()
        for transport in self.transports:
            transport.close()
        for process in self.processes:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def makePlatepar(path, **attributes):
    """ Write a platepar of the test station.

    Arguments:
        path: [str] Path of the file.
        **attributes: Values of the platepar which differ from the default ones here.

    Return:
        [bytes] Content of the file.
    """

    platepar = Platepar()
    platepar.station_code = "XX0001"
    platepar.lat, platepar.lon, platepar.elev = 45.0, 15.0, 100.0
    platepar.RA_d, platepar.dec_d, platepar.pos_angle_ref = 120.0, 50.0, 10.0
    platepar.F_scale = 14.5
    platepar.vignetting_coeff = 0.001
    platepar.star_list = [[2460000.5, 10.0, 20.0, 1000.0, 120.0, 50.0, 3.0]]*25

    for name, value in attributes.items():
        setattr(platepar, name, value)

    # Write a known field of view instead of computing it
    fov = (platepar.fov_h, platepar.fov_v)
    platepar.write(str(path), fov=fov)

    return readFile(path)


def makeConfig(folder, station_code="XX0001", extra=""):
    """ Write the .config of a station.

    Arguments:
        folder: [str] Folder of the file, created if needed.

    Keyword arguments:
        station_code: [str] Station code. XX0001 by default.
        extra: [str] More lines of the calibration section. None by default.
    """

    if not os.path.isdir(folder):
        os.makedirs(folder)

    with open(os.path.join(folder, ".config"), "w") as f:
        f.write("[System]\nstationID: {:s}\nlatitude: 45.001 ; deg\nlongitude: 15.001\nelevation: 120\n"
                "[Capture]\nwidth: 1280\nheight: 720\nfov_w: 88\nfov_h: 45\n"
                "[Calibration]\nplatepar_name: {:s}\n{:s}".format(station_code, PLATEPAR_NAME, extra))


def readFile(path):
    """ Read the bytes of a file. """
    with open(str(path), "rb") as f:
        return f.read()


def snapshot(folder):
    """ Names and contents of all files in a folder and the folders in it. """

    return {os.path.join(root, name): readFile(os.path.join(root, name))
            for root, _, names in os.walk(folder) for name in names}


@pytest.fixture(scope="module")
def user_key():
    """ The throwaway key of the test user. """
    return paramiko.RSAKey.generate(2048)


@pytest.fixture
def env(tmp_path, monkeypatch, user_key):
    """ A station with a platepar, known to a user whose key is accepted. The new platepar is in new.cal. """

    if SFTP_SERVER is None:
        pytest.skip("OpenSSH sftp-server not installed")

    # The user has only a temporary home directory and no SSH agent
    home = tmp_path/"home"
    (home/".ssh").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.delenv("SSH_AUTH_SOCK", raising=False)
    user_key.write_private_key_file(str(home/".ssh"/"id_rsa"))

    # Never ask in a test unless it sets an answer
    def _noQuestion(*args, **kwargs):
        """ Fail on a question which the test does not expect. """
        raise AssertionError("Unexpected question")

    monkeypatch.setattr("builtins.input", _noQuestion)
    monkeypatch.setattr(getpass, "getpass", _noQuestion)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False, raising=False)

    station = LocalStation(str(tmp_path/"station"), user_key)
    makeConfig(station.path("source", "RMS"))

    station.home = home
    station.local = str(tmp_path/"new.cal")
    station.new = makePlatepar(station.local, RA_d=121.0)
    station.remote = station.path("source", "RMS", PLATEPAR_NAME)
    station.old = makePlatepar(station.remote)
    station.target = "{:s}@127.0.0.1:{:d}".format(USERNAME, station.port)
    knowHost(station, station.host_key)

    yield station

    station.close()


def knowHost(station, key):
    """ Write the known_hosts file of the user with the given key for the station. """

    with open(str(station.home/".ssh"/"known_hosts"), "w") as f:
        f.write("[127.0.0.1]:{:d} {:s} {:s}\n".format(station.port, key.get_name(), key.get_base64()))


def run(station, *options, **kwargs):
    """ Run the tool on the test station.

    Arguments:
        station: [LocalStation] The station.
        *options: [str] More options.

    Keyword arguments:
        path: [str] Path of the .config given with the station. None by default.

    Return:
        [int] Exit code.
    """

    path = kwargs.get("path")
    target = station.target + (":" + path if path else "")

    return sp.main([station.local, target, "-t", "5"] + list(options))


def assertUnchanged(station, before):
    """ Check that nothing on the station changed since the snapshot. """
    assert snapshot(station.root_dir) == before


def dropAt(marker, forward=False):
    """ Make a filter of the data to the file server which drops the link at a request.

    Arguments:
        marker: [bytes] Bytes in the request.

    Keyword arguments:
        forward: [bool] Drop the link only after the request, so it is done. False by default.

    Return:
        [function] The filter, for LocalStation.on_data.
    """

    state = {"drop": False}

    def _onData(data):
        """ Hand on the data until the link is dropped. """

        if state["drop"]:
            return None

        if marker in data:
            if not forward:
                return None
            state["drop"] = True

        return data

    return _onData



### Success ###

def testSend(env, capsys):
    """ The platepar is replaced, the old one is kept with its content and permissions, no other file is left. """

    os.chmod(env.remote, 0o640)

    assert run(env, "--yes") == 0

    folder = env.path("source", "RMS")
    backups = [name for name in os.listdir(folder) if name.startswith("replaced_")]
    assert len(backups) == 1 and backups[0].endswith("_" + PLATEPAR_NAME)
    assert sorted(os.listdir(folder)) == sorted([".config", PLATEPAR_NAME] + backups)

    assert readFile(env.remote) == env.new
    assert readFile(os.path.join(folder, backups[0])) == env.old
    assert stat.S_IMODE(os.stat(env.remote).st_mode) == 0o640
    assert stat.S_IMODE(os.stat(os.path.join(folder, backups[0])).st_mode) == 0o640

    # The user is told where the old one is and when the new one is used
    out = capsys.readouterr().out
    assert backups[0] in out
    assert "When the station uses it" in out
    assert "platepar_latest.cal" in out
    assert "automatic calibration is on" not in out


def testComparisonAndQuestion(env, monkeypatch, capsys):
    """ The comparison is shown before the question, and the platepar is sent after a yes. """

    shown = []

    def _answer(question):
        """ Keep what was shown before the question, and agree. """
        shown.append(capsys.readouterr().out)
        assert readFile(env.remote) == env.old
        return "y"

    monkeypatch.setattr("builtins.input", _answer)

    assert run(env) == 0
    assert readFile(env.remote) == env.new

    for text in ("Azimuth of the centre", "Scale (arcmin/px)", "Reference time", "Number of stars"):
        assert text in shown[0]
    assert "4.1379" in shown[0]

    # 1 deg in right ascension at the declination of 50 deg, on a slightly different reference
    assert "0.643 deg apart" in shown[0]


@pytest.mark.parametrize("answer", ["n", "", "maybe", None])
def testUserSaysNo(env, monkeypatch, answer):
    """ Without a clear yes, or without anybody to answer, nothing is written. """

    def _answer(question):
        """ Give the answer, None is the end of the input. """
        if answer is None:
            raise EOFError()
        return answer

    before = snapshot(env.root_dir)
    monkeypatch.setattr("builtins.input", _answer)

    assert run(env) == 1
    assertUnchanged(env, before)


def testDryRun(env, capsys):
    """ A dry run compares and writes nothing, also with --yes. """

    before = snapshot(env.root_dir)

    assert run(env, "--dry-run", "--yes") == 0
    assert "deg apart" in capsys.readouterr().out
    assertUnchanged(env, before)


def testFirstPlatepar(env, capsys):
    """ A station without a platepar gets one, readable as its .config is, and there is no copy. """

    os.remove(env.remote)
    os.chmod(env.path("source", "RMS", ".config"), 0o644)

    assert run(env, "--yes") == 0
    assert readFile(env.remote) == env.new
    assert stat.S_IMODE(os.stat(env.remote).st_mode) == 0o644
    assert sorted(os.listdir(env.path("source", "RMS"))) == [".config", PLATEPAR_NAME]
    assert "has no platepar" in capsys.readouterr().out


def testSamePlatepar(env, capsys):
    """ A platepar the station already has is not sent again. """

    shutil.copyfile(env.local, env.remote)
    before = snapshot(env.root_dir)

    assert run(env, "--yes") == 0
    assert "already has" in capsys.readouterr().out
    assertUnchanged(env, before)


def testDamagedPlateparOnStation(env, capsys):
    """ A platepar on the station which can't be read is replaced and kept as it is. """

    with open(env.remote, "wb") as f:
        f.write(b"{broken")

    assert run(env, "--yes") == 0
    assert "not a valid platepar" in capsys.readouterr().out
    assert readFile(env.remote) == env.new
    assert b"{broken" in snapshot(env.root_dir).values()


def testLinkedPlatepar(env):
    """ If the platepar is a link, the file it points to is replaced and the link stays. """

    target = env.path("plates.cal")
    shutil.move(env.remote, target)
    os.symlink(target, env.remote)

    assert run(env, "--yes") == 0
    assert os.path.islink(env.remote)
    assert readFile(target) == env.new


def testAutomaticCalibrationNote(env, capsys):
    """ The user is told that a station with the automatic calibration can replace the platepar. """

    makeConfig(env.path("source", "RMS"), extra="auto_calibration: true\n")

    assert run(env, "--yes") == 0
    assert "automatic calibration is on" in capsys.readouterr().out



### The config of the station ###

def testStationWithSeveralCameras(env):
    """ Without a path, the folder of the camera is used rather than the .config in the RMS folder. """

    folder = env.path("source", "Stations", "XX0001")
    makeConfig(folder)

    assert run(env, "--yes") == 0
    assert readFile(os.path.join(folder, PLATEPAR_NAME)) == env.new
    assert readFile(env.remote) == env.old


@pytest.mark.parametrize("path", ["cam", "cam/", "~/cam/.config", "{root}/cam/.config"])
def testConfigPath(env, path):
    """ The path can be the .config or its folder, relative to the home directory, with ~ or absolute. """

    makeConfig(env.path("cam"))

    assert run(env, "--yes", path=path.format(root=env.root_dir)) == 0
    assert readFile(env.path("cam", PLATEPAR_NAME)) == env.new
    assert readFile(env.remote) == env.old


def testNoConfig(env, capsys):
    """ A path without a .config is refused. """

    assert run(env, "--yes", path="missing/.config") == 1
    assert "no .config on the station" in capsys.readouterr().err
    assert readFile(env.remote) == env.old



### Refused platepars ###

@pytest.mark.parametrize("check, attributes", [
    ("station", {"station_code": "XX0002"}),
    ("resolution", {"X_res": 1920, "Y_res": 1080}),
    ("fov", {"fov_h": 20.0, "fov_v": 10.0}),
    ("location", {"lat": 45.1}),
    ("location", {"elev": 900.0}),
])
def testMismatch(env, capsys, check, attributes):
    """ A platepar which does not match the station is refused, also with --yes, unless this check is allowed to
        fail. Allowing another check does not help. """

    env.new = makePlatepar(env.local, **attributes)
    before = snapshot(env.root_dir)
    other = "location" if check != "location" else "station"

    assert run(env, "--yes", "--allow", other) == 1
    assert "--allow {:s})".format(check) in capsys.readouterr().err
    assertUnchanged(env, before)

    # The station does not use a platepar which fails its own checks
    assert run(env, "--yes", "--allow", check) == 0
    assert ("will not use this platepar" in capsys.readouterr().out) == (check != "location")
    assert readFile(env.remote) == env.new


@pytest.mark.parametrize("content", [b"", b"{}", b"[1, 2]", b"not a platepar", b"\xff\xfe\x00", None])
def testInvalidPlatepar(env, capsys, content):
    """ A file which is not a complete platepar is refused before the station is contacted. """

    # A platepar with one value which is not a number
    if content is None:
        values = json.loads(env.new.decode("utf-8"))
        values["RA_d"] = float("nan")
        content = json.dumps(values).encode("utf-8")

    with open(env.local, "wb") as f:
        f.write(content)

    assert run(env, "--yes") == 1
    assert "not a valid platepar" in capsys.readouterr().err
    assert env.transports == []



### Host keys and login ###

def testUnknownHost(env, capsys):
    """ An unknown host is refused before the login, and it is not added to the known hosts. """

    known_hosts = env.home/".ssh"/"known_hosts"
    known_hosts.write_text(u"")
    before = snapshot(env.root_dir)

    assert run(env, "--yes") == 1

    err = capsys.readouterr().err
    assert sp.keyFingerprint(env.host_key) in err
    assert "ssh -p {:d} rms@127.0.0.1".format(env.port) in err
    assert env.logins == []
    assert known_hosts.read_text() == u""
    assertUnchanged(env, before)


def testChangedHostKey(env, capsys):
    """ A host whose key is not the known one is refused before the login. """

    knowHost(env, paramiko.ECDSAKey.generate())
    before = snapshot(env.root_dir)

    assert run(env, "--yes") == 1
    assert "IS NOT THE ONE IN THE KNOWN HOSTS" in capsys.readouterr().err
    assert env.logins == []
    assertUnchanged(env, before)


def testPassword(env, monkeypatch, capsys):
    """ Without an accepted key the password is asked for, and it is never shown. """

    env.accept_key = False
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True, raising=False)
    monkeypatch.setattr(getpass, "getpass", lambda prompt: PASSWORD)

    assert run(env, "--yes") == 0
    assert env.logins[-1] == "password"
    assert readFile(env.remote) == env.new

    captured = capsys.readouterr()
    assert PASSWORD not in captured.out + captured.err


def testWrongPassword(env, monkeypatch, capsys):
    """ A wrong password ends the tool, it is not repeated or shown. """

    env.accept_key = False
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True, raising=False)
    monkeypatch.setattr(getpass, "getpass", lambda prompt: "wrong-secret")

    assert run(env, "--yes") == 1
    assert env.logins.count("password") == 1

    captured = capsys.readouterr()
    assert "did not accept the login" in captured.err
    assert "wrong-secret" not in captured.out + captured.err


@pytest.mark.parametrize("with_key", [True, False])
def testNoTerminalForPassword(env, capsys, with_key):
    """ A script without an accepted key, or without any key, fails instead of waiting for a password. """

    env.accept_key = False
    if not with_key:
        os.remove(str(env.home/".ssh"/"id_rsa"))

    assert run(env, "--yes") == 1
    assert "did not accept the login" in capsys.readouterr().err


def testKeyWithPassphrase(env, monkeypatch, user_key):
    """ The passphrase of a protected key is asked for. """

    key_file = str(env.home/"protected")
    user_key.write_private_key_file(key_file, password="phrase")
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True, raising=False)
    monkeypatch.setattr(getpass, "getpass", lambda prompt: "phrase")

    assert run(env, "--yes", "-i", key_file) == 0
    assert readFile(env.remote) == env.new


def testProtectedKeyWithoutTerminal(env, user_key, capsys):
    """ A script with a protected key fails instead of waiting for the passphrase, a missing key is named. """

    key_file = str(env.home/"protected")
    user_key.write_private_key_file(key_file, password="phrase")

    assert run(env, "--yes", "-i", key_file) == 1
    assert "did not accept the login" in capsys.readouterr().err

    assert run(env, "--yes", "-i", key_file + "_missing") == 1
    assert "no SSH key" in capsys.readouterr().err


def testNotAnSSHServer(env, capsys):
    """ A port which does not speak SSH is a failed connection, not a failed login. """

    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    try:
        assert sp.main([env.local, "rms@127.0.0.1:{:d}".format(listener.getsockname()[1]), "-t", "1"]) == 1
    finally:
        listener.close()

    err = capsys.readouterr().err
    assert "The connection to" in err
    assert "login" not in err


def testParseTarget():
    """ The user, host, port and path are taken from the address of the station. """

    assert sp.parseTarget("rms@Host") == ("rms", "host", 22, None)
    assert sp.parseTarget("rms@host:source/RMS", port=2222) == ("rms", "host", 2222, "source/RMS")
    assert sp.parseTarget("rms@host:2222") == ("rms", "host", 2222, None)
    assert sp.parseTarget("rms@host:2222:/a/.config") == ("rms", "host", 2222, "/a/.config")
    assert sp.parseTarget("rms@[fe80::1]:a") == ("rms", "fe80::1", 22, "a")

    for target, port in (("host", None), ("rms@", None), ("rms@host:22", 23), ("rms@host:99999", None)):
        with pytest.raises(sp.SendError):
            sp.parseTarget(target, port=port)

    # A password on the command line is refused and not repeated
    with pytest.raises(sp.SendError) as e:
        sp.parseTarget("rms:secret@host")
    assert "secret" not in str(e.value)



### Failures while writing ###

def testUploadFailsHalfWay(env, capsys):
    """ A link which drops during the upload leaves the old platepar in place. """

    # A platepar which needs several writes, the link drops at one of the last
    env.new = makePlatepar(env.local, star_list=[[2460000.5, 10.0, 20.0, 1000.0, 120.0, 50.0, 3.0]]*2000)
    assert len(env.new) > 200000
    env.on_data = dropAt(b'"station_code"')

    assert run(env, "--yes") == 1
    assert readFile(env.remote) == env.old

    # The rest of the upload is named, as it could not be removed
    left = [name for name in os.listdir(env.path("source", "RMS")) if ".upload_" in name]
    assert len(left) == 1
    assert 0 < os.path.getsize(env.path("source", "RMS", left[0])) < len(env.new)
    err = capsys.readouterr().err
    assert "still has the old one" in err
    assert left[0] in err


def testRenameRefused(env, capsys):
    """ If the station refuses the rename, the old platepar stays and the written files are removed. """

    env.denied_requests = ["posix-rename"]
    before = snapshot(env.root_dir)

    assert run(env, "--yes") == 1
    assert "still has the old one" in capsys.readouterr().err
    assertUnchanged(env, before)


@pytest.mark.parametrize("done", [False, True])
def testLinkLostAtRename(env, capsys, done):
    """ If the link drops at the rename, the user is told that it is not known whether it was done, and the copy
        of the old platepar stays. """

    env.on_data = dropAt(RENAME_REQUEST, forward=done)

    # The link drops with the next data after the rename, so the reply to the rename may still arrive
    assert run(env, "--yes") == 1
    err = capsys.readouterr().err
    assert "--dry-run" in err
    assert "still has the old one" not in err

    assert readFile(env.remote) == (env.new if done else env.old)
    assert env.old in [content for name, content in snapshot(env.root_dir).items() if "replaced_" in name]


def testDamagedUpload(env, capsys):
    """ An upload which is different when it is read back is not put in place, and it is removed. """

    before = snapshot(env.root_dir)
    env.on_data = lambda data: data.replace(b'"station_code"', b'"station_c0de"')

    assert run(env, "--yes") == 1
    assert "not the same as what was sent" in capsys.readouterr().err
    assertUnchanged(env, before)


def testPlateparChangedMeanwhile(env, monkeypatch, capsys):
    """ A platepar which the station writes while the user is asked is not replaced. """

    def _answer(question):
        """ The station writes its platepar before the answer. """
        makePlatepar(env.remote, RA_d=119.0)
        return "y"

    monkeypatch.setattr("builtins.input", _answer)

    assert run(env) == 1
    assert "in the meantime" in capsys.readouterr().err
    assert readFile(env.remote) not in (env.old, env.new)
    assert sorted(os.listdir(env.path("source", "RMS"))) == [".config", PLATEPAR_NAME]


def testStationStopsAnswering(env):
    """ A station which stops answering is given up after the timeout. """

    stopped = []

    def _onData(data):
        """ Swallow everything from the upload on. """
        if stopped or (b".upload_" in data):
            stopped.append(True)
            return b""
        return data

    env.on_data = _onData

    start = time.time()
    assert sp.main([env.local, env.target, "--yes", "-t", "1"]) == 1
    assert time.time() - start < 20
    assert readFile(env.remote) == env.old


def testFolderNotWritable(env, capsys):
    """ A folder in which the user may not write is reported, nothing changes. """

    if os.geteuid() == 0:
        pytest.skip("The administrator can write everywhere")

    folder = env.path("source", "RMS")
    os.chmod(folder, 0o555)
    try:
        assert run(env, "--yes") == 1
    finally:
        os.chmod(folder, 0o755)

    assert "still has the old one" in capsys.readouterr().err
    assert readFile(env.remote) == env.old



### Fetching ###

def testFetch(env, tmp_path, capsys):
    """ The platepar of the station is saved, but never over an existing file. """

    before = snapshot(env.root_dir)
    path = str(tmp_path/"fetched.cal")

    assert sp.main([path, env.target, "--fetch"]) == 0
    assert readFile(path) == env.old

    # new.cal exists
    assert run(env, "--fetch") == 1
    assert "already exists" in capsys.readouterr().err
    assert readFile(env.local) == env.new
    assertUnchanged(env, before)
