""" Tests of the check if RMS can switch a camera between its day and night settings. The check must never write to the
    camera, and must not call a camera supported whose night settings would change.
"""

from __future__ import print_function, division, absolute_import

import copy
import logging
import subprocess
import sys
import time

import dvrip
import pytest

import Utils.CameraControl as cc
from RMS.CameraModeSupport import checkStationCamera, sameValue, SUPPORTED, NOT_SUPPORTED, UNKNOWN
from Tests.CameraStandIn import cameraSettings, DAY, NIGHT
from Tests.test_CameraControlErrors import standIn, freePort, makeConfig, writeSettings


def assertUntouched(camera, settings):
    """ Nothing was written to the stand-in camera.

    Arguments:
        camera: [CameraStandIn] The camera.
        settings: [dict] The settings it had before the check.
    """

    assert (camera.writes, camera.reboots, camera.time_set) == ([], 0, 0)
    assert camera.settings == settings


### A camera which answers ###

@pytest.mark.parametrize("settings, status, code", [
    (cameraSettings(), SUPPORTED, 'ok'),

    # The same values, written by another firmware
    (cameraSettings(LeastTime="0x9c40", ClearFog=0, DayNightColor="0x2"), SUPPORTED, 'ok'),

    # Tuned by the operator: a longer exposure, or another reference brightness
    (cameraSettings(LeastTime="0x00013880"), NOT_SUPPORTED, 'tuned'),
    (cameraSettings(ElecLevel=100), NOT_SUPPORTED, 'tuned'),

    # Tuned, and in the day mode of the operator
    (cameraSettings(DAY, ElecLevel=33), NOT_SUPPORTED, 'tuned'),

    # The night settings cannot be seen
    (cameraSettings(DAY), UNKNOWN, 'day_mode'),
    (cameraSettings(DAY, DayNightColor=NIGHT["DayNightColor"]), UNKNOWN, 'between_modes'),
])
def test_present_settings(standIn, tmp_path, settings, status, code):
    """ The result depends on the present settings, and the camera is only read. """

    camera = standIn(settings=settings)
    check = checkStationCamera(makeConfig(tmp_path))

    assert (check.status, check.code) == (status, code), check.reason
    assert check.serial == "A1"
    assertUntouched(camera, settings)


def test_tuned_camera_is_described(standIn, tmp_path):
    """ The reason names the setting and both values, so that the operator can decide. """

    standIn(settings=cameraSettings(ElecLevel=100))

    assert "Camera.Param.[0].ElecLevel is 100 instead of 60" in checkStationCamera(makeConfig(tmp_path)).reason


@pytest.mark.parametrize("block", ["Param", "ParamEx", "ClearFog"])
def test_camera_without_a_setting(standIn, tmp_path, block):
    """ The camera does not have one of the settings which would be written. """

    settings = cameraSettings()
    if block == "Param":
        del settings["Camera"]["Param"][0]["ElecLevel"]
    else:
        del settings["Camera"][block]
    camera = standIn(settings=copy.deepcopy(settings))

    check = checkStationCamera(makeConfig(tmp_path))

    assert (check.status, check.code) == (NOT_SUPPORTED, 'missing_setting')
    assertUntouched(camera, settings)


def test_day_change_which_the_night_does_not_put_back(standIn, tmp_path):
    """ The day section changes the gain and the night section leaves it: the nights would change. The level of the
        defogging does not matter as the night switches the defogging off.
    """

    settings = cameraSettings()
    settings["Camera"]["ClearFog"][0]["level"] = 50
    standIn(settings=settings)
    assert checkStationCamera(makeConfig(tmp_path)).status == SUPPORTED

    path = writeSettings(tmp_path, day=[["SetParam", "Camera", "GainParam", "Gain", "10"]],
        night=[["SetParam", "Camera", "ElecLevel", "60"]])
    check = checkStationCamera(makeConfig(tmp_path, settings_path=path))

    assert (check.status, check.code) == (NOT_SUPPORTED, 'not_restored')


### The camera settings file ###

@pytest.mark.parametrize("sections", [
    {"night": [["SetParam", "Camera", "ElecLevel", "60"]]},
    {"day": [["reboot"]], "night": [["reboot"]]},
    {"day": [["SetParam", "Camera", "ElecLevel", "50"]], "night": []},

    # A command whose effect cannot be read, a wrong value and a missing value
    {"day": [["SetParam", "Camera", "ElecLevel", "50"]], "night": [["LoadSettings"]]},
    {"day": [["SetParam", "Camera", "ElecLevel", "50"]],
        "night": [["SetParam", "Camera", "ExposureParam", "LeastTime", "90000"]]},
    {"day": [["SetParam", "Camera", "ElecLevel", "50"]], "night": [["SetParam", "Camera", "ElecLevel"]]},
])
def test_unusable_settings_file(standIn, tmp_path, sections):
    """ Without two sections which can be checked, the camera is not supported. """

    camera = standIn()
    check = checkStationCamera(makeConfig(tmp_path, settings_path=writeSettings(tmp_path, **sections)))

    assert (check.status, check.code) == (NOT_SUPPORTED, 'settings_file')
    assertUntouched(camera, cameraSettings())


def test_settings_written_twice(standIn, tmp_path):
    """ The last of two writes to the same setting counts. """

    standIn()
    path = writeSettings(tmp_path, day=[["SetParam", "Camera", "ElecLevel", "50"]],
        night=[["SetParam", "Camera", "ElecLevel", "10"], ["SetParam", "Camera", "ElecLevel", "60"]])

    assert checkStationCamera(makeConfig(tmp_path, settings_path=path)).status == SUPPORTED


### A camera which cannot be used ###

def test_wrong_password(standIn, tmp_path):
    """ The login does not work. """

    standIn(password="secret")
    check = checkStationCamera(makeConfig(tmp_path))

    assert (check.status, check.code) == (NOT_SUPPORTED, 'login')


def test_not_reachable(monkeypatch, tmp_path):
    """ Nothing listens on the control port: nothing is known about the camera. """

    monkeypatch.setitem(dvrip.DVRIPCam.PORTS, "tcp", freePort())
    check = checkStationCamera(makeConfig(tmp_path))

    assert (check.status, check.code) == (UNKNOWN, 'no_connection')


def test_silent_camera_is_given_up(standIn, monkeypatch, tmp_path):
    """ The camera accepts the connection and never answers: the check ends at its time limit. """

    standIn(silent=True)
    monkeypatch.setattr(cc.BoundedCamera.connect, "__defaults__", (0.3,))

    t1 = time.time()
    check = checkStationCamera(makeConfig(tmp_path))

    assert (check.status, check.code) == (UNKNOWN, 'no_connection')
    assert time.time() - t1 < 2


@pytest.mark.parametrize("device", [0, "/dev/video0", "rtsp://camera.local:554/user=admin&password=",
    "videotestsrc ! appsink"])
def test_other_device(tmp_path, device):
    """ A USB or analog device, a host name and a pipeline have no address to control. """

    check = checkStationCamera(makeConfig(tmp_path, device=device))

    assert (check.status, check.code) == (NOT_SUPPORTED, 'no_ip_camera')


### Helpers and the command ###

def test_check_does_not_log_that_settings_were_set(standIn, tmp_path, caplog):
    """ The commands log "Set ... to ..." when they write. The check only reads, so this must not be in the log. """

    standIn()
    with caplog.at_level(logging.DEBUG, logger="rmslogger"):
        checkStationCamera(makeConfig(tmp_path))
        assert "Set Camera" not in caplog.text

        cc.cameraControlV2(makeConfig(tmp_path), "SetParam", ["Camera", "ElecLevel", "60"])
        assert "Set Camera" in caplog.text


@pytest.mark.parametrize("value1, value2, same", [
    ("0x00009C40", "0x9c40", True), (False, 0, True), (1, True, True), ("type1", "type1", True),
    ("0x00000001", "0x00000002", False), (60, 61, False), ("0x0000000A", 10, True), ("PAL", "NTSC", False)])
def test_same_value(value1, value2, same):
    """ Values are compared by what they mean. """

    assert sameValue(value1, value2) == same


@pytest.mark.parametrize("settings, exit_code, text", [
    (cameraSettings(), 0, "is supported"), (cameraSettings(ElecLevel=100), 1, "is not supported"),
    (cameraSettings(DAY), 2, "is unknown")])
def test_command(standIn, settings, exit_code, text):
    """ python -m Utils.CameraControl CheckModes, in its own process. """

    camera = standIn(settings=settings)
    code = "import runpy, sys, dvrip; dvrip.DVRIPCam.PORTS['tcp'] = {:d}; " \
        "sys.argv = ['CameraControl', 'CheckModes', '--ip', '127.0.0.1']; " \
        "runpy.run_module('Utils.CameraControl', run_name='__main__')".format(camera.port)
    result = subprocess.run([sys.executable, "-c", code], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        timeout=60, universal_newlines=True)

    assert result.returncode == exit_code, result.stdout
    assert text in result.stdout
    assertUntouched(camera, settings)
