""" Tests of the camera control when something goes wrong: the capture has to learn that a camera did not switch its
    mode, so that it can try again. Before, a failed switch to the night was reported as a success and never tried
    again, and a device which is not an IP camera could end the capture process.
"""

from __future__ import print_function, division, absolute_import

import json
import os
import socket
import types

import dvrip
import pytest

import Utils.CameraControl as cc
import RMS.BufferedCapture as bufferedcapture
from RMS.BufferedCapture import BufferedCapture, RtspProbeResult
from RMS.CaptureModeSwitcher import switchCameraMode
from Tests.CameraStandIn import CameraStandIn, cameraSettings, DAY, NIGHT


SETTINGS_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "camera_settings.json")


@pytest.fixture
def standIn(monkeypatch):
    """ Function which starts a stand-in camera, and lets the camera control connect to it. """

    cameras = []

    def _start(**kwargs):
        camera = CameraStandIn(**kwargs)
        cameras.append(camera)
        monkeypatch.setitem(dvrip.DVRIPCam.PORTS, "tcp", camera.port)
        return camera

    # No waiting for the reboot
    monkeypatch.setattr(cc, "sleep", lambda seconds: None)

    yield _start

    for camera in cameras:
        camera.stop()


def freePort():
    """ A port of the local computer on which nothing listens. """

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def makeConfig(tmp_path, device="rtsp://127.0.0.1:554/user=admin&password=&channel=1&stream=0.sdp",
    settings_path=SETTINGS_PATH):
    """ A config with what the camera control uses. """

    return types.SimpleNamespace(deviceID=device, camera_settings_path=settings_path, stationID="XX0001",
        data_dir=str(tmp_path), rms_root_dir=str(tmp_path), initialize_camera=False, continuous_capture=True,
        switch_camera_modes=True)


def flag(value):
    """ Stand-in for a shared multiprocessing value. """

    return types.SimpleNamespace(value=value)


def writeSettings(tmp_path, **sections):
    """ Write a camera settings file with the given sections and return its path. """

    path = str(tmp_path/"camera_settings.json")
    with open(path, 'w') as f:
        json.dump(sections, f)

    return path


### A failed switch is tried again ###

def test_wrong_password_is_tried_again(standIn, tmp_path):
    """ The camera refuses the login: nothing was switched, and the trigger stays on. """

    camera = standIn(settings=cameraSettings(DAY), password="secret")
    trigger = flag(True)

    switchCameraMode(makeConfig(tmp_path), flag(False), trigger)

    assert trigger.value
    assert camera.isIn(DAY)


def test_unreachable_camera_is_tried_again(monkeypatch, tmp_path):
    """ Nothing listens on the control port: the trigger stays on. """

    monkeypatch.setitem(dvrip.DVRIPCam.PORTS, "tcp", freePort())
    trigger = flag(True)

    switchCameraMode(makeConfig(tmp_path), flag(False), trigger)

    assert trigger.value


def test_failed_command_is_tried_again(standIn, tmp_path):
    """ The connection is lost in the middle of the switch: the trigger stays on. """

    camera = standIn(settings=cameraSettings(DAY), lose_connection_at=3)
    trigger = flag(True)

    switchCameraMode(makeConfig(tmp_path), flag(False), trigger)

    assert trigger.value
    assert not camera.isIn(NIGHT)


### A device which is not an IP camera with an address ###

@pytest.mark.parametrize("device", [0, "0", "/dev/video0", "rtsp://camera.local:554/user=admin&password=",
    "videotestsrc ! appsink"])
def test_other_device_does_not_end_the_capture(tmp_path, device):
    """ A device number, a host name and a pipeline have no address: the capture goes on. """

    switchCameraMode(makeConfig(tmp_path, device=device), flag(False), flag(True))


@pytest.mark.parametrize("device", [0, "rtsp://camera.local:554/user=admin&password="])
def test_command_line_ends_without_an_address(tmp_path, device):
    """ On the command line the program ends with a message, for a host name too (it was an IndexError). """

    with pytest.raises(SystemExit):
        cc.cameraControlV2(makeConfig(tmp_path, device=device), "GetIP")


### A command which the camera does not know ###

def test_unknown_command_does_not_stop_the_list(standIn, tmp_path):
    """ A command for settings which the camera does not have fails: the ones after it are still sent. """

    camera = standIn(settings=cameraSettings(DAY))
    path = writeSettings(tmp_path, night=[["SetOSD", "off"], ["SetParam", "Camera", "ElecLevel", "60"]])

    cc.cameraControl("127.0.0.1", "admin", "", "SwitchMode", ["night"], camera_settings_path=path)

    assert camera.value("ElecLevel") == 60


def test_failed_commands_are_named(standIn, tmp_path):
    """ With raise_errors the failed commands are raised after the last command, and refused settings count. """

    camera = standIn(settings=cameraSettings(DAY), refuse=("DayNightColor",))

    with pytest.raises(cc.CameraCommandError) as error:
        cc.cameraControlV2(makeConfig(tmp_path), "SwitchMode", "night", raise_errors=True)

    assert "DayNightColor" in str(error.value)
    assert camera.value("ElecLevel") == NIGHT["ElecLevel"]
    assert camera.reboots == 1


### The command line ###

def test_command_line_logs_failures_only(standIn, tmp_path):
    """ Without raise_errors a wrong password and a failed command raise nothing, as before. """

    standIn(password="secret")
    cc.cameraControlV2(makeConfig(tmp_path), "SetParam", ["Camera", "ElecLevel", "70"])

    standIn()
    cc.cameraControlV2(makeConfig(tmp_path), "SetOSD", ["off"])


def test_command_line_sets_a_value(standIn, tmp_path):
    """ A command of the command line works as before. """

    camera = standIn()
    cc.cameraControlV2(makeConfig(tmp_path), "SetParam", ["Camera", "ElecLevel", "70"])

    assert camera.value("ElecLevel") == 70


### The bounded connection ###

def test_silent_camera_does_not_block(standIn, monkeypatch, tmp_path):
    """ A camera which accepts the connection but never answers is given up after the time limit. """

    standIn(silent=True)
    monkeypatch.setattr(cc, "ANSWER_TIMEOUT", 0.2)
    camera = cc.BoundedCamera("127.0.0.1", time_limit=0.5)

    with pytest.raises(cc.CameraConnectionError):
        camera.connect(timeout=0.2)
        camera.login()


### The one-time setup ###

class VideoOpened(Exception):
    """ The camera setup is over, and the video of the camera would be opened. """


class SetupConfig(types.SimpleNamespace):
    @property
    def media_backend(self):
        """ The first thing which is read from the config after the camera setup. """

        raise VideoOpened()


def connectCamera(monkeypatch, config, times):
    """ Connect to the camera like the capture process, up to the point where the video is opened.

    Arguments:
        monkeypatch: [object] The pytest fixture.
        config: [object] See makeConfig.
        times: [int] Number of times the camera is connected.

    Return:
        [int] Number of times the camera was probed.
    """

    bc = BufferedCapture.__new__(BufferedCapture)
    bc.config = SetupConfig(**vars(config))
    bc.video_file = None
    bc.device = None
    bc.camera_init_attempts = 0
    bc.camera_switch_state = {}
    bc.heartbeat = flag(0)
    bc.daytime_mode = flag(False)
    bc.camera_mode_switch_trigger = flag(True)

    probes = []
    monkeypatch.setattr(bc, "probeRtspService", lambda: (probes.append(True) or True, RtspProbeResult.SUCCESS))
    monkeypatch.setattr(bufferedcapture.time, "sleep", lambda seconds: None)

    for _ in range(times):
        with pytest.raises(VideoOpened):
            bc.initVideoDevice()

    return len(probes)


def test_setup_is_not_done_if_the_camera_refused_the_login(standIn, monkeypatch, tmp_path):
    """ The setup which never reached the camera is not marked as done, and is tried a limited number of times. """

    camera = standIn(password="secret")
    commands = [["SetParam", "Camera", "ElecLevel", "60"]]
    config = makeConfig(tmp_path, settings_path=writeSettings(tmp_path, init=commands))
    config.initialize_camera, config.continuous_capture = True, False

    connectCamera(monkeypatch, config, 6)

    assert not os.path.exists(str(tmp_path/"XX0001.camera_init.done"))
    assert camera.logins == bufferedcapture.CAMERA_INIT_ATTEMPTS


def test_setup_with_an_unknown_setting_is_done_once(standIn, monkeypatch, tmp_path):
    """ The camera does not know one of the settings: the others are set, and the setup is not repeated. """

    camera = standIn(settings=cameraSettings(ElecLevel=100))
    config = makeConfig(tmp_path, settings_path=writeSettings(tmp_path,
        init=[["SetOSD", "off"], ["SetParam", "Camera", "ElecLevel", "60"]]))
    config.initialize_camera, config.continuous_capture = True, False

    connectCamera(monkeypatch, config, 2)

    assert os.path.exists(str(tmp_path/"XX0001.camera_init.done"))
    assert camera.value("ElecLevel") == 60
    assert camera.logins == 1
