""" Tests of the value "auto" of the options continuous_capture and switch_camera_modes: the capture by day is only
    turned on for a camera which supports it, and the decision does not change back and forth.
"""

from __future__ import print_function, division, absolute_import

import logging
import os

import dvrip
import pytest

import RMS.AutoCaptureMode as auto
import RMS.ConfigReader as cr
import RMS.CaptureModeSwitcher as switcher
from RMS.AutoCaptureMode import capturesByDay, missingSpace, resolveAutoModes
from Tests.CameraStandIn import cameraSettings, DAY, NIGHT
from Tests.test_CameraControlErrors import standIn, freePort, makeConfig
from Tests.test_CameraModeSwitch import Capture


GB = 1024**3
DAY_S = 86400
NOW = 1.8e9


@pytest.fixture
def station(monkeypatch, tmp_path):
    """ Function which returns the config of a station with the two options on auto and with 1 TB of free space. """

    monkeypatch.setattr(auto, "availableSpace", lambda path: 1000*GB)

    def _station(**kwargs):
        config = makeConfig(tmp_path)
        for name, value in dict({"continuous_capture": False, "switch_camera_modes": False,
            "continuous_capture_auto": True, "switch_camera_modes_auto": True, "save_frames": True,
            "raw_video_save": False, "media_backend": "gst", "fps": 25.0, "width": 1280, "height": 720,
            "extra_space_gb": 6, "frame_cleanup": "delete", "frame_days_to_keep": 4, "video_days_to_keep": 2,
            "captured_dir": "CapturedFiles", "frame_dir": "FramesFiles", "video_dir": "VideoFiles"}, **kwargs).items():
            setattr(config, name, value)
        return config

    return _station


def decide(config, now=NOW):
    """ Decide at the start of a capture, with the options as they are read from the config file.

    Arguments:
        config: [object] The config.

    Keyword arguments:
        now: [float] Unix time.

    Return:
        (continuous_capture, switch_camera_modes): [tuple of bool]
    """

    if config.continuous_capture_auto:
        config.continuous_capture = False
    if config.switch_camera_modes_auto:
        config.switch_camera_modes = False

    resolveAutoModes(config, now=now)

    return config.continuous_capture, config.switch_camera_modes


def unreachable(monkeypatch):
    """ Nothing listens on the control port any more. """

    monkeypatch.setitem(dvrip.DVRIPCam.PORTS, "tcp", freePort())


### The first decision ###

@pytest.mark.parametrize("camera_options, on, reason", [
    ({}, True, "can be switched"),
    ({"settings": cameraSettings(ElecLevel=100)}, False, "set differently by its operator"),
    ({"settings": cameraSettings(DAY)}, False, "is in the day mode"),
    ({"password": "secret"}, False, "refused the login"),
])
def test_first_decision(standIn, station, caplog, camera_options, on, reason):
    """ Only a camera which is found to be supported turns the capture by day on. One line in the log says why. """

    standIn(**camera_options)
    with caplog.at_level(logging.INFO, logger="rmslogger"):
        assert decide(station()) == (on, on)

    lines = [record.getMessage() for record in caplog.records if "is auto" in record.getMessage()]
    assert len(lines) == 1
    assert reason in lines[0]


def test_first_decision_not_reachable(station, monkeypatch):
    """ Nothing is known about the camera: only the night is captured, and it is tried again at the next start. """

    unreachable(monkeypatch)
    assert decide(station()) == (False, False)


def test_usb_device(station):
    """ A USB device cannot be switched. """

    assert decide(station(deviceID=0)) == (False, False)


@pytest.mark.parametrize("options", [
    {"save_frames": False}, {"switch_camera_modes_auto": False}])
def test_options_against_the_day(standIn, station, options):
    """ Nothing is saved by day, or the operator does not want the camera to be switched. """

    camera = standIn()

    assert not decide(station(**options))[0]
    assert camera.connections == 0


@pytest.mark.parametrize("supported", [True, False])
def test_only_the_switching_on_auto(standIn, station, supported):
    """ continuous_capture is true: it stays on, and only the switching depends on the camera. """

    standIn(settings=cameraSettings() if supported else cameraSettings(ElecLevel=100))

    assert decide(station(continuous_capture=True, continuous_capture_auto=False)) == (True, supported)


@pytest.mark.parametrize("continuous", [True, False])
def test_true_and_false_are_not_touched(standIn, station, continuous):
    """ Without auto the camera is not even contacted. """

    camera = standIn(settings=cameraSettings(ElecLevel=100))
    config = station(continuous_capture=continuous, switch_camera_modes=continuous, continuous_capture_auto=False,
        switch_camera_modes_auto=False)

    assert decide(config) == (continuous, continuous)
    assert camera.connections == 0


def test_failure_of_the_decision(standIn, station, monkeypatch):
    """ An unexpected error leaves the capture at night. """

    standIn()
    monkeypatch.setattr(auto, "missingSpace", lambda *args: 1/0)

    assert decide(station()) == (False, False)


### The decision is stable ###

def test_unreachable_camera_does_not_change_the_mode(standIn, station, monkeypatch):
    """ A supported camera is not reachable: nothing changes for three days, and then only the night is captured. When
        the camera is back it is used again.
    """

    camera = standIn()
    config = station()
    assert decide(config) == (True, True)

    unreachable(monkeypatch)
    for days in (0.1, 1, 2, 3):
        assert decide(config, now=NOW + days*DAY_S) == (True, True)
    assert decide(config, now=NOW + 3.2*DAY_S) == (False, False)

    # Still not there: it does not turn on again
    assert decide(config, now=NOW + 5*DAY_S) == (False, False)

    monkeypatch.setitem(dvrip.DVRIPCam.PORTS, "tcp", camera.port)
    assert decide(config, now=NOW + 6*DAY_S) == (True, True)


def test_contact_in_between_starts_the_time_again(standIn, station, monkeypatch):
    """ The camera is only missing now and then. """

    camera = standIn()
    config = station()
    decide(config)

    for days in range(1, 12):
        if days % 2:
            unreachable(monkeypatch)
        else:
            monkeypatch.setitem(dvrip.DVRIPCam.PORTS, "tcp", camera.port)
        assert decide(config, now=NOW + days*DAY_S) == (True, True)


def test_two_short_failures_far_apart(standIn, station, monkeypatch):
    """ The camera is not reachable at two starts which are ten days apart. The decision is only made at a start, but the
        camera was switched in between, so it was not missing for all of the time.
    """

    camera = standIn()
    config = station()
    decide(config)

    unreachable(monkeypatch)
    assert decide(config, now=NOW) == (True, True)

    # The capture goes on for days and switches the camera
    monkeypatch.setitem(dvrip.DVRIPCam.PORTS, "tcp", camera.port)
    monkeypatch.setattr(switcher.time, "time", lambda: NOW + 9.5*DAY_S)
    Capture(config, True).run(200)
    Capture(config, False).run(200)

    unreachable(monkeypatch)
    assert decide(config, now=NOW + 10*DAY_S) == (True, True)
    assert decide(config, now=NOW + 12*DAY_S) == (True, True)
    assert decide(config, now=NOW + 13.5*DAY_S) == (False, False)


def test_restart_by_day(standIn, station):
    """ RMS is restarted while the camera is in the day mode: its night settings are not seen, but it was supported. """

    camera = standIn()
    config = station()
    decide(config)
    Capture(config, True).run(200)
    assert camera.isIn(DAY)

    assert decide(config) == (True, True)

    # The connection was lost during a switch
    camera.settings["Camera"]["Param"][0]["DayNightColor"] = NIGHT["DayNightColor"]
    assert decide(config) == (True, True)


def test_change_from_true_to_auto_by_day(standIn, station):
    """ RMS has switched the camera to its day mode with the options on true. With auto it goes on. """

    standIn()
    config = station()
    Capture(config, True).run(200)

    assert decide(config) == (True, True)


def test_operator_tunes_the_night_settings(standIn, station):
    """ The operator changes the night settings of a supported camera: RMS stops and leaves the camera alone. """

    camera = standIn()
    config = station()
    decide(config)
    Capture(config, True).run(200)
    Capture(config, False).run(200)

    camera.settings["Camera"]["Param"][0]["ElecLevel"] = 77
    writes = len(camera.writes)

    assert decide(config) == (False, False)
    assert not switcher.cameraLeftInDayMode(config)
    assert len(camera.writes) == writes


def test_camera_changed_in_its_day_mode(standIn, station):
    """ A setting is changed while the camera is in the day mode: RMS still has to put the night mode back. """

    camera = standIn()
    config = station()
    decide(config)
    Capture(config, True).run(200)
    camera.settings["Camera"]["Param"][0]["ElecLevel"] = 77

    assert decide(config) == (True, True)


def test_another_camera(standIn, station):
    """ The camera was replaced by another one with the same address, which is tuned or in a day mode. """

    standIn()
    config = station()
    assert decide(config) == (True, True)

    standIn(serial="B2", settings=cameraSettings(DAY))
    assert decide(config) == (False, False)


### Disk space ###

def test_disk_space(standIn, station, monkeypatch):
    """ The capture by day needs more space to turn on than to stay on, and old nights count as free space. """

    standIn()
    config = station()
    needed = missingSpace(config, True) + 1000

    monkeypatch.setattr(auto, "availableSpace", lambda path: (needed + 2)*GB)
    assert decide(config) == (False, False)

    monkeypatch.setattr(auto, "availableSpace", lambda path: (needed + 6)*GB)
    assert decide(config) == (True, True)

    monkeypatch.setattr(auto, "availableSpace", lambda path: (needed + 2)*GB)
    assert decide(config) == (True, True)

    monkeypatch.setattr(auto, "availableSpace", lambda path: (needed - 2)*GB)
    assert decide(config) == (False, False)

    # 8 GB of old nights can be deleted
    monkeypatch.setattr(auto, "directorySize", lambda path: 8*GB if path.endswith("CapturedFiles") else 0)
    assert decide(config) == (True, True)


def test_needed_space(station):
    """ About 35 GB for a 720p camera, more if the frames are kept, and much more with the raw video. """

    needed = missingSpace(station(), False) + 1000
    assert 25 < needed < 45

    assert missingSpace(station(frame_cleanup="none", frame_days_to_keep=10), False) + 1000 > needed + 20
    assert missingSpace(station(raw_video_save=True), False) + 1000 > needed + 30


def test_directory_size(tmp_path):
    """ The files of all the directories below are added up, a missing directory is empty. """

    (tmp_path/"night").mkdir()
    (tmp_path/"night"/"a").write_bytes(b"x"*1000)
    (tmp_path/"b").write_bytes(b"x"*500)

    assert auto.directorySize(str(tmp_path)) == 1500
    assert auto.directorySize(str(tmp_path/"none")) == 0


### The config file ###

@pytest.mark.parametrize("text, value, is_auto", [("true", True, False), ("false", False, False),
    ("auto", False, True), (" Auto ", False, True)])
def test_config_values(tmp_path, text, value, is_auto):
    """ The two options accept auto beside true and false. In the config they are False for auto. """

    repo_config = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".config")
    with open(repo_config) as f:
        lines = f.read()
    for option in ("continuous_capture", "switch_camera_modes"):
        assert "\n{}: false\n".format(option) in lines
        lines = lines.replace("\n{}: false\n".format(option), "\n{}: {}\n".format(option, text))
    path = str(tmp_path/".config")
    with open(path, 'w') as f:
        f.write(lines)

    config = cr.parse(path)

    assert (config.continuous_capture, config.continuous_capture_auto) == (value, is_auto)
    assert (config.switch_camera_modes, config.switch_camera_modes_auto) == (value, is_auto)


def test_defaults_are_unchanged():
    """ The two options are off by default. """

    config = cr.Config()

    assert (config.continuous_capture, config.continuous_capture_auto) == (False, False)
    assert (config.switch_camera_modes, config.switch_camera_modes_auto) == (False, False)


def test_status_of_the_station(standIn, station):
    """ Another program with the config file of the station sees the last decision. """

    standIn()
    config = station()
    assert not capturesByDay(config)

    decide(config)
    config.continuous_capture = False
    assert capturesByDay(config)
    assert not capturesByDay(station(continuous_capture_auto=False))
