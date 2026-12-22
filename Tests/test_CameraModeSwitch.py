""" Tests of the verified switch of the camera between its day and night settings: the settings are read back, a failed
    switch is tried again at a limited rate, the night is never given up, and the camera is not rebooted endlessly.
"""

from __future__ import print_function, division, absolute_import

import logging
import time
import types

import dvrip
import pytest

import Utils.CameraControl as cc
import RMS.BufferedCapture as bufferedcapture
import RMS.CaptureModeSwitcher as switcher
from RMS.BufferedCapture import BufferedCapture
from RMS.CaptureModeSwitcher import switchCameraMode, switcherStep
from RMS.StartCapture import HEARTBEAT_TIMEOUT
from Tests.CameraStandIn import cameraSettings, DAY, NIGHT
from Tests.test_CameraControlErrors import standIn, connectCamera, flag, freePort, makeConfig, writeSettings


class Capture(object):
    def __init__(self, config, daytime):
        """ Calls the switch before every block of frames, like the capture process, on a clock of its own.

        Arguments:
            config: [object] See makeConfig.
            daytime: [bool] The mode which is wanted.
        """

        self.config = config
        self.daytime_mode = flag(daytime)
        self.trigger = flag(True)
        self.state = {}

        # Time (s) of the capture, and the times at which something was sent to the camera
        self.clock = 0
        self.sent_at = []

        # Longest time (s) for which one call has really blocked
        self.longest = 0


    def run(self, duration):
        """ Capture for the given time.

        Arguments:
            duration: [float] Time in seconds.
        """

        end = self.clock + duration
        while self.clock < end:

            if self.trigger.value:
                t1 = time.time()
                if switchCameraMode(self.config, self.daytime_mode, self.trigger, state=self.state,
                    now_func=lambda: self.clock):
                    self.sent_at.append(self.clock)
                self.longest = max(self.longest, time.time() - t1)

            self.clock += 10


### A switch which works ###

@pytest.mark.parametrize("daytime, before, after", [(False, DAY, NIGHT), (True, NIGHT, DAY)])
def test_switch(standIn, tmp_path, daytime, before, after):
    """ The settings are written, the camera is rebooted once, and the switch counts after they were read back. """

    camera = standIn(settings=cameraSettings(before))
    capture = Capture(makeConfig(tmp_path), daytime)

    # Right after the reboot the switch is not confirmed yet
    capture.run(10)
    assert camera.isIn(after)
    assert camera.reboots == 1
    assert capture.trigger.value

    capture.run(120)
    assert not capture.trigger.value
    assert (camera.reboots, capture.sent_at) == (1, [0])


def test_camera_which_has_the_settings_is_left_alone(standIn, tmp_path):
    """ RMS is restarted at night: the camera has its night settings, so it is not written to and not rebooted. """

    camera = standIn()
    capture = Capture(makeConfig(tmp_path), False)
    capture.run(10)

    assert not capture.trigger.value
    assert (camera.writes, camera.reboots, camera.time_set) == ([], 0, 1)


def test_switch_without_a_reboot(standIn, tmp_path):
    """ A section without a reboot is confirmed at once. """

    camera = standIn(settings=cameraSettings(ElecLevel=50))
    path = writeSettings(tmp_path, night=[["SetParam", "Camera", "ElecLevel", "60"]])
    capture = Capture(makeConfig(tmp_path, settings_path=path), False)
    capture.run(10)

    assert not capture.trigger.value
    assert (camera.value("ElecLevel"), camera.reboots) == (60, 0)


### A switch which fails ###

def test_connection_lost_in_the_middle(standIn, tmp_path):
    """ The connection is lost after two settings: the next try writes all of them and reboots the camera. """

    camera = standIn(settings=cameraSettings(DAY), lose_connection_at=3)
    capture = Capture(makeConfig(tmp_path), False)

    capture.run(10)
    assert (camera.isIn(NIGHT), camera.reboots, capture.trigger.value) == (False, 0, True)

    capture.run(300)
    assert (camera.isIn(NIGHT), camera.reboots, capture.trigger.value) == (True, 1, False)


def test_connection_lost_before_the_reboot(standIn, tmp_path):
    """ All settings were written when the connection was lost: the reboot is still done at the next try. """

    camera = standIn(settings=cameraSettings(ElecLevel=50, BroadTrends=1), lose_connection_at=3)
    path = writeSettings(tmp_path, night=[["SetParam", "Camera", "ElecLevel", "60"],
        ["SetParam", "Camera", "BroadTrends", "AutoGain", "0"], ["SetParam", "Camera", "AeSensitivity", "1"],
        ["reboot"]])
    capture = Capture(makeConfig(tmp_path, settings_path=path), False)
    capture.run(300)

    assert (camera.reboots, capture.trigger.value) == (1, False)


def test_camera_which_returns_after_some_minutes(standIn, tmp_path):
    """ The camera takes minutes to come back from the reboot: it is confirmed then, without another reboot. """

    camera = standIn(settings=cameraSettings(DAY), reboot_time=1000)
    capture = Capture(makeConfig(tmp_path), False)

    capture.run(400)
    assert capture.trigger.value

    camera.gone_until = 0
    time.sleep(0.2)
    capture.run(700)

    assert (camera.isIn(NIGHT), camera.reboots, capture.trigger.value) == (True, 1, False)


def test_night_which_is_never_confirmed(standIn, tmp_path, caplog):
    """ The camera answers OK but keeps the day settings: this is an error in the log, it is tried through the whole
        night but only seldom, and the camera is not rebooted as nothing has changed.
    """

    camera = standIn(settings=cameraSettings(DAY), ignore_writes=True)
    capture = Capture(makeConfig(tmp_path), False)

    with caplog.at_level(logging.INFO, logger="rmslogger"):
        capture.run(14*3600)

    errors = [record for record in caplog.records if (record.levelno == logging.ERROR)
        and ("NOT CONFIRMED TO BE IN ITS NIGHT MODE" in record.getMessage())]

    assert capture.trigger.value
    assert camera.reboots == 0
    assert 10 <= len(errors) <= 20
    assert "ElecLevel is 50 instead of 60" in errors[0].getMessage()


def test_wrong_password_all_night(standIn, tmp_path):
    """ The login is tried seldom, as a camera may lock the account after many wrong logins. """

    camera = standIn(password="secret")
    capture = Capture(makeConfig(tmp_path), False)
    capture.run(14*3600)

    assert capture.trigger.value
    assert camera.logins <= 20


def test_not_reachable(monkeypatch, tmp_path):
    """ The control port is closed: the trigger stays on, and the tries become less frequent. """

    monkeypatch.setitem(dvrip.DVRIPCam.PORTS, "tcp", freePort())
    capture = Capture(makeConfig(tmp_path), False)
    capture.run(3600)

    assert capture.trigger.value
    assert 5 <= capture.state["tries"] <= 9


def test_day_is_given_up(standIn, tmp_path):
    """ A day mode which is not confirmed is given up after some tries. """

    camera = standIn(ignore_writes=True)
    capture = Capture(makeConfig(tmp_path), True)
    capture.run(14*3600)

    assert not capture.trigger.value
    assert camera.logins == switcher.MAX_DAY_TRIES


def test_camera_which_changes_a_value(standIn, tmp_path):
    """ The camera stores another shortest exposure than it is sent: one reboot, and the day mode is given up. """

    camera = standIn(keep_values={"LeastTime": "0x00000064"})
    capture = Capture(makeConfig(tmp_path), True)
    capture.run(14*3600)

    assert (camera.reboots, capture.trigger.value) == (1, False)


def test_camera_which_loses_its_settings_in_a_reboot(standIn, tmp_path):
    """ The settings are gone after every reboot: the camera is rebooted twice, and then only written to. """

    camera = standIn(settings=cameraSettings(DAY), lose_settings=True)
    capture = Capture(makeConfig(tmp_path), False)
    capture.run(14*3600)

    assert (camera.isIn(NIGHT), camera.reboots, capture.trigger.value) == (True, 2, False)


def test_camera_without_one_setting(standIn, tmp_path, caplog):
    """ The camera has no defogging: the other settings are confirmed, and the log names the missing one. """

    settings = cameraSettings(DAY)
    del settings["Camera"]["ClearFog"]
    camera = standIn(settings=settings)
    capture = Capture(makeConfig(tmp_path), False)

    with caplog.at_level(logging.WARNING, logger="rmslogger"):
        capture.run(300)

    assert (camera.value("ElecLevel"), camera.reboots, capture.trigger.value) == (60, 1, False)
    assert "ClearFog" in caplog.text


def test_device_without_control(tmp_path):
    """ A USB device: said once, and not tried again. """

    capture = Capture(makeConfig(tmp_path, device=0), False)
    capture.run(10)

    assert not capture.trigger.value


### The change of the mode ###

def test_mode_changes_during_the_switch(standIn, monkeypatch, tmp_path):
    """ The night begins while the camera is switched to the day: the trigger stays on for the night. """

    camera = standIn()
    capture = Capture(makeConfig(tmp_path), True)
    apply_mode = switcher.applyMode

    def _slowApply(*args):
        """ The mode changes before the switch is over. """

        result = apply_mode(*args)
        if result[0] == switcher.CONFIRMED:
            capture.daytime_mode.value = False
        return result

    monkeypatch.setattr(switcher, "applyMode", _slowApply)
    capture.run(70)
    assert capture.trigger.value

    capture.run(300)
    assert camera.isIn(NIGHT)
    assert not capture.trigger.value


def test_trigger_is_set_after_the_mode():
    """ If the trigger came first, the capture process could switch the camera to the old mode and clear it. """

    calls = []

    class Recorder(object):
        def __init__(self, name):
            """ Shared value which notes when it is set. """

            self.__dict__.update(name=name, value=False)

        def __setattr__(self, key, value):
            """ Note the change. """

            calls.append(self.name)
            self.__dict__[key] = value

    config = types.SimpleNamespace(latitude=45.0, longitude=15.0, elevation=100, switch_camera_modes=True,
        capture_wait_seconds=0)
    switcherStep(config, {}, Recorder("mode"), Recorder("trigger"))

    assert calls == ["mode", "trigger"]


### The time for which the capture waits ###

def test_silent_camera_blocks_for_one_answer(standIn, monkeypatch, tmp_path):
    """ A camera which never answers blocks the capture for the time of one answer. """

    standIn(silent=True)
    monkeypatch.setattr(cc.BoundedCamera.connect, "__defaults__", (0.5,))
    capture = Capture(makeConfig(tmp_path), False)
    capture.run(10)

    assert capture.longest < 2


def test_slow_camera_ends_at_the_time_limit(standIn, monkeypatch, tmp_path):
    """ A camera which answers slowly is given up when the time for the whole switch is over. """

    camera = standIn(settings=cameraSettings(DAY))
    write = camera.write
    camera.write = lambda *args: (time.sleep(0.3), write(*args))[1]
    monkeypatch.setattr(switcher, "SWITCH_TIME_LIMIT", 1.0)
    capture = Capture(makeConfig(tmp_path), False)
    capture.run(10)

    assert capture.trigger.value
    assert 0.9 < capture.longest < 1.6


def test_time_limits_are_below_the_watchdog():
    """ The capture process beats its heart before each of the two steps, which must end long before the watchdog. """

    assert switcher.SWITCH_TIME_LIMIT + cc.REBOOT_TIME < HEARTBEAT_TIMEOUT/2
    assert cc.COMMANDS_TIME_LIMIT + cc.REBOOT_TIME < HEARTBEAT_TIMEOUT


def test_connection_of_the_camera(standIn, monkeypatch, tmp_path):
    """ When the camera is connected it is probed again only if something was sent to it. """

    camera = standIn()
    assert connectCamera(monkeypatch, makeConfig(tmp_path), 2) == 2
    assert camera.logins == 1

    standIn(settings=cameraSettings(DAY))
    assert connectCamera(monkeypatch, makeConfig(tmp_path), 1) == 2


### A camera which was left in its day mode ###

def leaveInDayMode(tmp_path, config):
    """ Switch the camera to its day mode, as a continuous capture which then ends by day. """

    Capture(config, True).run(200)
    assert switcher.cameraLeftInDayMode(config)


@pytest.fixture
def nightCapture(monkeypatch):
    """ Function which returns a capture object that does not switch the camera, set up as by run(). """

    def _capture(config, daytime=False):
        """ The Sun is up if daytime is True. """

        monkeypatch.setattr(bufferedcapture, "captureModeAt", lambda config, when: (daytime, None, None))
        config.continuous_capture = False
        bc = BufferedCapture.__new__(BufferedCapture)
        bc.config = config
        bc.heartbeat = flag(0)
        bc.camera_switch_state = {}
        bc.daytime_mode, bc.camera_mode_switch_trigger = flag(False), flag(False)
        if switcher.cameraLeftInDayMode(config):
            bc.night_restore = (flag(False), flag(True))
        return bc

    return _capture


def test_night_mode_is_restored(standIn, nightCapture, tmp_path):
    """ The switching was turned off by day: the capture at night puts the camera back to its night mode, once. """

    camera = standIn(keep_values={"LeastTime": "0x00000064"})
    config = makeConfig(tmp_path)
    leaveInDayMode(tmp_path, config)
    camera.keep_values = {}

    assert nightCapture(config).switchCameraIfNeeded()
    assert camera.isIn(NIGHT)

    # The settings are read back at the next connection, and then the camera is left alone
    assert not nightCapture(config).switchCameraIfNeeded()
    assert not switcher.cameraLeftInDayMode(config)

    logins = camera.logins
    assert not nightCapture(config).switchCameraIfNeeded()
    assert camera.logins == logins


def test_night_mode_is_not_restored_by_day(standIn, nightCapture, tmp_path):
    """ A capture which is started by hand by day uses the day mode of the camera. """

    camera = standIn()
    config = makeConfig(tmp_path)
    leaveInDayMode(tmp_path, config)

    assert not nightCapture(config, daytime=True).switchCameraIfNeeded()
    assert camera.isIn(DAY)
    assert switcher.cameraLeftInDayMode(config)


def test_changed_camera_is_not_restored(standIn, nightCapture, tmp_path):
    """ The operator has changed the camera after RMS had left it in the day mode: it is left alone. """

    camera = standIn()
    config = makeConfig(tmp_path)
    leaveInDayMode(tmp_path, config)
    camera.settings["Camera"]["Param"][0]["ElecLevel"] = 77
    writes = len(camera.writes)

    assert not nightCapture(config).switchCameraIfNeeded()
    assert len(camera.writes) == writes
    assert not switcher.cameraLeftInDayMode(config)


def test_camera_never_switched_is_left_alone(standIn, nightCapture, tmp_path):
    """ A station which never switches its camera does not even connect to its control port. """

    camera = standIn(settings=cameraSettings(DAY))

    assert not nightCapture(makeConfig(tmp_path)).switchCameraIfNeeded()
    assert camera.connections == 0


def test_damaged_record(tmp_path):
    """ A damaged file is the same as none. """

    config = makeConfig(tmp_path)
    (tmp_path/"camera_mode_XX0001.json").write_text(u"{\"mode\": \"da")

    assert not switcher.cameraLeftInDayMode(config)
