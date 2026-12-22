""" Check if the camera of a station can be switched between its day and night settings by RMS.

    The "day" and "night" sections of the camera_settings.json are written to the camera by the capture mode switcher.
    That is only safe for a camera which can be controlled, which has all the settings in the two sections, and whose
    settings at night are the ones RMS would write. A camera which its operator has tuned differently would get other
    night settings, which would change its data.

    The check only reads from the camera. It can be run by hand:
        python -m Utils.CameraControl CheckModes
"""

from __future__ import print_function, division, absolute_import

import copy
import json
import logging
import os
import re
import threading

import Utils.CameraControl as cc
from RMS.Logger import getLogger


# Get the logger from the main module
log = getLogger("rmslogger")


# Results of the check. The result is unknown if the camera did not answer, or if its night settings cannot be seen
#   because it is in the day mode
SUPPORTED = 'supported'
NOT_SUPPORTED = 'not supported'
UNKNOWN = 'unknown'

# Commands of the camera settings file whose result can be read back from the camera
READABLE_COMMANDS = ('SetParam', 'SetColor', 'SetOSD', 'SetAutoReboot', 'CloudConnection')

# Settings which have no effect if another one is off: a different value left behind by the day settings does not matter
#   if the night settings switch the other one off
INACTIVE_IF_OFF = {'Camera.ClearFog.[0].level': 'Camera.ClearFog.[0].enable'}


# Results of one try to switch the camera. After a reboot the settings are read again before the switch counts
CONFIRMED = 'confirmed'
NOT_CONFIRMED = 'not confirmed'
REBOOTING = 'rebooting'

# Reboots of the camera for one change of the mode, at most. The second one is for a camera which lost the settings, or
#   whose connection was lost in the middle of the first try
MAX_REBOOTS = 2


class SettingsFileError(Exception):
    """ The camera settings file has no usable day and night sections. """


class UnknownSettingError(Exception):
    """ The camera does not have the settings which were read. """


class CameraModeCheck(object):
    def __init__(self, status, code, reason, mode=None, serial=None):
        """ Result of the check of a camera.

        Arguments:
            status: [str] SUPPORTED, NOT_SUPPORTED or UNKNOWN.
            code: [str] Short name of the reason: 'ok', 'no_ip_camera', 'settings_file', 'no_connection', 'login',
                'missing_setting', 'tuned', 'not_restored', 'day_mode', 'between_modes' or 'error'.
            reason: [str] The reason as one sentence for the log.

        Keyword arguments:
            mode: [str] Present settings of the camera: 'night', 'day' or None if they are neither of the two.
            serial: [str] Serial number of the camera, None if it was not read.
        """

        self.status = status
        self.code = code
        self.reason = reason
        self.mode = mode
        self.serial = serial


    def __str__(self):
        return "{}: {}".format(self.status, self.reason)


class SettingsPlan(object):
    def __init__(self):
        """ What a section of the camera settings file does to a camera. """

        # Values which the section writes and those which the camera has, by the full name of the setting
        self.wanted = {}
        self.present = {}

        # Settings in the section which the camera does not have
        self.missing = []

        # Commands which write nothing (e.g. a value out of range), and commands whose result cannot be read back
        self.invalid = []
        self.unreadable = []

        # Number of writes to the camera, and if the section reboots it
        self.writes = 0
        self.reboot = False


    def differences(self):
        """ Settings of the camera which are not as the section writes them.

        Return:
            [list] Names of the settings.
        """

        return [name for name in sorted(self.wanted) if not sameValue(self.wanted[name], self.present[name])]


    def describe(self, names):
        """ Text with the present and the wanted values of the given settings.

        Arguments:
            names: [list] Names of the settings.

        Return:
            [str]
        """

        return ", ".join("{} is {} instead of {}".format(name, self.present[name], self.wanted[name])
            for name in names)


class ReadOnlyCamera(object):
    def __init__(self, cam, plan, blocks):
        """ Stands in for the camera while a section is worked out: the commands read the settings of the camera, and
            what they would write goes into the plan and not to the camera.

        Arguments:
            cam: [BoundedCamera] The logged in camera.
            plan: [SettingsPlan] Filled with the settings which are written.
            blocks: [dict] Blocks of settings which were already read from the camera, by their name. New ones are
                added.
        """

        self.cam = cam
        self.plan = plan
        self.blocks = blocks

        # The blocks with the settings written so far, as the next command would find them
        self.changed_blocks = {}


    def readBlock(self, name):
        """ Read a block of settings from the camera, once.

        Arguments:
            name: [str] Name of the block, e.g. "Camera".

        Return:
            [object] The settings.
        """

        if name not in self.blocks:
            block = self.cam.get_info(name)

            # The library returns the answer itself if the camera does not have the settings
            if (block is None) or (isinstance(block, dict) and ("Ret" in block)):
                raise UnknownSettingError(name)

            self.blocks[name] = block

        if name not in self.changed_blocks:
            self.changed_blocks[name] = copy.deepcopy(self.blocks[name])

        return self.changed_blocks[name]


    def get_info(self, name):
        """ Get settings like the camera would return them after the previous commands of the section. """

        return copy.deepcopy(self.readBlock(name))


    def set_info(self, name, values):
        """ Note the settings which would be written.

        Arguments:
            name: [str] Name of the settings, e.g. "Camera.Param.[0]".
            values: [object] The values.
        """

        self.plan.writes += 1

        # The settings are written into a part of a block. The camera settings are read as one block, the others in the
        #   blocks which the commands use
        parts = name.split(".")
        known = [block for block in self.blocks if (name == block) or name.startswith(block + ".")]
        if known:
            block_name = max(known, key=len)
        else:
            block_name = ".".join(parts[:1 if (parts[0] == "Camera") else 2])

        self.readBlock(block_name)
        path = parts[len(block_name.split(".")):]

        for keys, value in listValues(values):

            full_name = ".".join([block_name] + path + keys)
            present = findValue(self.blocks[block_name], path + keys)
            target = findValue(self.changed_blocks[block_name], path + keys)

            if present is None:
                self.plan.missing.append(full_name)
                continue

            target[0][target[1]] = value
            self.plan.wanted[full_name] = value
            self.plan.present[full_name] = present[0][present[1]]


class QuietCommands(logging.Filter):
    def __init__(self):
        """ Keeps the messages of the camera commands out of the log while a section is only worked out: they say that a
            value was set. The messages of the other threads are not touched.
        """

        super(QuietCommands, self).__init__()

        self.thread = threading.current_thread().ident


    def __enter__(self):
        cc.log.addFilter(self)
        return self


    def __exit__(self, *args):
        cc.log.removeFilter(self)


    def filter(self, record):
        """ Drop the messages of this thread which come from the camera control. """

        return not ((record.thread == self.thread) and (record.module == "CameraControl"))


def listValues(values, keys=()):
    """ List the single values in nested settings.

    Arguments:
        values: [object] A value, or a dict or list of them.

    Keyword arguments:
        keys: [tuple] Names on the way to these settings.

    Return:
        [list] (names on the way to the value, value) for every value. The index of a list has the name "[0]".
    """

    if isinstance(values, dict):
        entries = [(str(key), value) for key, value in values.items()]
    elif isinstance(values, list):
        entries = [("[{:d}]".format(i), value) for i, value in enumerate(values)]
    else:
        return [(list(keys), values)]

    found = []
    for key, value in entries:
        found += listValues(value, keys=tuple(keys) + (key,))

    return found


def findValue(block, path):
    """ Find one value in a block of settings.

    Arguments:
        block: [object] The settings.
        path: [list] Names on the way to the value, "[0]" is the index in a list.

    Return:
        [tuple] (dict or list which holds the value, its key), None if there is no such value.
    """

    holder, key = None, None
    for part in path:

        if holder is not None:
            block = holder[key]

        if isinstance(block, list) and re.match(r"^\[\d+\]$", part):
            holder, key = block, int(part[1:-1])
            if key >= len(block):
                return None

        elif isinstance(block, dict):

            # The firmware versions differ in the case of some names
            names = [name for name in block if str(name).lower() == part.lower()]
            if not names:
                return None
            holder, key = block, (part if part in names else names[0])

        else:
            return None

    # A group of settings is not a value
    if (holder is None) or isinstance(holder[key], (dict, list)):
        return None

    return holder, key


def sameValue(value1, value2):
    """ Compare two values of a setting. The camera gives numbers as numbers or as hex text, with a varying number of
        zeros, and switches as true/false or as 1/0.

    Arguments:
        value1: [object] First value.
        value2: [object] Second value.

    Return:
        [bool] True if they mean the same.
    """

    def _number(value):
        if isinstance(value, str) and re.match(r"^0[xX][0-9a-fA-F]+$", value):
            return int(value, 16)
        return value

    return _number(value1) == _number(value2)


def planCommands(cam, commands, blocks=None):
    """ Work out what a section of the camera settings file would change on the camera. Nothing is written.

    Arguments:
        cam: [BoundedCamera] The logged in camera.
        commands: [list] The commands of the section.

    Keyword arguments:
        blocks: [dict] Settings already read from the camera, to read them only once for two sections. The settings
            read here are added.

    Return:
        [SettingsPlan]
    """

    plan = SettingsPlan()
    reader = ReadOnlyCamera(cam, plan, blocks if blocks is not None else {})

    with QuietCommands():
        for command in commands:

            name = command[0]
            writes_before = plan.writes

            if name == 'reboot':
                plan.reboot = True

            # The clock of the camera is not a setting
            elif name == 'CameraTime':
                pass

            elif name not in READABLE_COMMANDS:
                plan.unreadable.append(commandText(command))

            else:
                try:
                    cc.dvripCall(reader, name, command[1:])

                    # The commands only log it if their options are wrong
                    if name.startswith('Set') and (plan.writes == writes_before):
                        plan.invalid.append(commandText(command))

                # The camera does not have the settings, or not in the expected form
                except (UnknownSettingError, KeyError, TypeError):
                    plan.missing.append(commandText(command))

                # An option of the command is missing or is not a number
                except (IndexError, ValueError):
                    plan.invalid.append(commandText(command))

    return plan


def commandText(command):
    """ A command of the camera settings file as text.

    Arguments:
        command: [list] Name of the command and its options.

    Return:
        [str]
    """

    return " ".join(str(entry) for entry in command)


def loadModeSections(settings_path, names=('day', 'night')):
    """ Read sections of the camera settings file. Raises SettingsFileError if there is a problem.

    Arguments:
        settings_path: [str] Path to the camera_settings.json.

    Keyword arguments:
        names: [tuple] Names of the sections, the day and the night section by default.

    Return:
        [dict] The list of commands of every section.
    """

    try:
        with open(settings_path, 'r') as f:
            modes = json.load(f)

    # A broken JSON file is a ValueError
    except (IOError, OSError, ValueError) as e:
        raise SettingsFileError("the camera settings file {} cannot be read ({})".format(settings_path, e))

    sections = {}
    for name in names:

        commands = modes.get(name) if isinstance(modes, dict) else None

        # Every command is a list with its name first
        if (not isinstance(commands, list)) or (not commands) \
            or any((not isinstance(command, list)) or (not command) for command in commands):

            raise SettingsFileError("the camera settings file {} has no usable '{}' section".format(
                settings_path, name))

        sections[name] = commands

    return sections


def compareModes(day, night):
    """ Decide from the present settings of a camera if RMS can switch it.

    Arguments:
        day: [SettingsPlan] What the day section would change.
        night: [SettingsPlan] What the night section would change.

    Return:
        [CameraModeCheck]
    """

    # Commands which cannot be checked could do anything, e.g. load another set of settings
    for name, plan in (('day', day), ('night', night)):

        unusable = plan.invalid + plan.unreadable
        if unusable:
            return CameraModeCheck(NOT_SUPPORTED, 'settings_file', "the '{}' section of the camera settings file has "
                "commands which cannot be checked: {}".format(name, ", ".join(unusable)))

    missing = sorted(set(day.missing + night.missing))
    if missing:
        return CameraModeCheck(NOT_SUPPORTED, 'missing_setting',
            "the camera does not have these settings: {}".format(", ".join(missing)))

    if (not day.wanted) or (not night.wanted):
        return CameraModeCheck(NOT_SUPPORTED, 'settings_file',
            "the 'day' or the 'night' section of the camera settings file writes no settings")

    night_differences = night.differences()

    ### The camera has its night settings ###

    if not night_differences:

        # Settings which the day section changes and the night section does not put back. They would be different in
        #   the first night after a switch
        left_behind = []
        for name in day.differences():

            switch = INACTIVE_IF_OFF.get(name)
            inactive = (switch in night.wanted) and sameValue(night.wanted[switch], False)

            if (name not in night.wanted) and (not inactive):
                left_behind.append(name)

        if left_behind:
            return CameraModeCheck(NOT_SUPPORTED, 'not_restored', "the day settings change something which the night "
                "settings do not put back: {}".format(day.describe(left_behind)), mode='night')

        return CameraModeCheck(SUPPORTED, 'ok', "the camera can be switched between its day and night settings",
            mode='night')

    ### ###


    ### The camera has other settings than those of the night ###

    # A value which is neither that of the night nor that of the day was set by the operator
    tuned = [name for name in night_differences
        if (name not in day.wanted) or (not sameValue(day.wanted[name], night.present[name]))]
    if tuned:
        return CameraModeCheck(NOT_SUPPORTED, 'tuned', "the camera has other settings than RMS would write for the "
            "night, it was set differently by its operator: {}".format(night.describe(night_differences)))

    if not day.differences():
        return CameraModeCheck(UNKNOWN, 'day_mode', "the camera is in the day mode, so its night settings are not "
            "known. Check it again when it has its night settings", mode='day')

    return CameraModeCheck(UNKNOWN, 'between_modes', "the camera has some of the day and some of the night settings: "
        "{}".format(night.describe(night_differences)))

    ### ###


def readSerial(cam):
    """ Read the serial number of the camera. It tells if the camera was replaced by another one with the same address.

    Arguments:
        cam: [BoundedCamera] The logged in camera.

    Return:
        [str] The serial number, None if the camera does not give it.
    """

    system_info = cam.get_system_info()
    if isinstance(system_info, dict) and system_info.get('SerialNo'):
        return str(system_info['SerialNo'])

    return None


def checkCamera(camera_ip, camera_user, camera_pwd, settings_path):
    """ Check if RMS can switch a camera between its day and night settings. It only reads from the camera, and takes
        at most about cc.SESSION_TIME_LIMIT seconds.

    Arguments:
        camera_ip: [str] IP address of the camera.
        camera_user: [str] User name.
        camera_pwd: [str] Password.
        settings_path: [str] Path to the camera_settings.json.

    Return:
        [CameraModeCheck]
    """

    try:
        sections = loadModeSections(settings_path)
    except SettingsFileError as e:
        return CameraModeCheck(NOT_SUPPORTED, 'settings_file', str(e))

    serial = None
    cam = cc.BoundedCamera(camera_ip, user=camera_user, password=camera_pwd)
    try:
        cam.login()
        serial = readSerial(cam)

        # Both sections are worked out on the same present settings
        blocks = {}
        day = planCommands(cam, sections['day'], blocks=blocks)
        night = planCommands(cam, sections['night'], blocks=blocks)

        check = compareModes(day, night)

    except cc.CameraLoginError as e:
        check = CameraModeCheck(NOT_SUPPORTED, 'login', str(e))

    except cc.CameraConnectionError as e:
        check = CameraModeCheck(UNKNOWN, 'no_connection', str(e))

    except Exception as e:
        log.debug("The check of the camera modes failed", exc_info=True)
        check = CameraModeCheck(UNKNOWN, 'error', "the check failed with {}".format(repr(e)))

    finally:
        cam.close()

    check.serial = serial

    return check


def checkStationCamera(config, camera_user=None, camera_pwd=None):
    """ Check if RMS can switch the camera of the station between its day and night settings, see checkCamera.

    Arguments:
        config: [Config] RMS config object.

    Keyword arguments:
        camera_user: [str] User name to use instead of the one in the config. None by default.
        camera_pwd: [str] Password to use instead of the one in the config. None by default.

    Return:
        [CameraModeCheck]
    """

    try:
        camera_ip, camera_user, camera_pwd = cc.cameraAccess(config, camera_user=camera_user, camera_pwd=camera_pwd)

    except cc.CameraDeviceError as e:
        return CameraModeCheck(NOT_SUPPORTED, 'no_ip_camera', str(e))

    return checkCamera(camera_ip, camera_user, camera_pwd, config.camera_settings_path)


def stationRecordPath(config, name):
    """ Path of a small file in the data directory of the station, in which something is remembered about its camera.

    Arguments:
        config: [Config] RMS config object.
        name: [str] What the file holds.

    Return:
        [str]
    """

    return os.path.join(os.path.expanduser(config.data_dir), "{}_{}.json".format(name, config.stationID))


def readRecord(path):
    """ Read a file written by writeRecord.

    Arguments:
        path: [str] Path to the file.

    Return:
        [dict] The content, empty if there is no such file or if it is damaged.
    """

    try:
        with open(path, 'r') as f:
            record = json.load(f)

    except (IOError, OSError, ValueError):
        return {}

    return record if isinstance(record, dict) else {}


def writeRecord(path, record):
    """ Write a small file so that it is complete at any time, even if the power is lost. An error is only logged.

    Arguments:
        path: [str] Path to the file.
        record: [dict] The content.
    """

    try:
        with open(path + ".tmp", 'w') as f:
            json.dump(record, f, indent=4, sort_keys=True)
            f.flush()
            os.fsync(f.fileno())

        os.replace(path + ".tmp", path)

    except (IOError, OSError) as e:
        log.warning("Could not write {}: {}".format(path, e))


def isInDayMode(cam, sections, day_values):
    """ Check if the camera still has settings of the day which RMS has written, and nothing was changed since then.

    Arguments:
        cam: [BoundedCamera] The logged in camera.
        sections: [dict] The day and night sections of the camera settings file.
        day_values: [dict] Values which were read back after the camera was switched to the day, by the names of the
            settings. A camera may store them differently than they were sent.

    Return:
        [bool] False if a setting was changed by somebody else.
    """

    blocks = {}
    day = planCommands(cam, sections['day'], blocks=blocks)
    night = planCommands(cam, sections['night'], blocks=blocks)

    for name in night.differences():

        present = night.present[name]
        if (not sameValue(present, day_values.get(name))) and (not sameValue(present, day.wanted.get(name))):
            return False

    return True


def applyMode(cam, commands, state):
    """ Write a section of the camera settings file to the camera, and read the settings back.

    Nothing is written, and the camera is not rebooted, if it already has the settings.

    Arguments:
        cam: [BoundedCamera] The logged in camera.
        commands: [list] The commands of the section.
        state: [dict] What was done for this change of the mode, kept between the tries: 'reboots', 'reboot_due' and
            'sent'. Start with an empty dict. The settings read back are in 'values'.

    Return:
        (result, reason, written): [tuple]
            - result: [str] CONFIRMED, NOT_CONFIRMED or REBOOTING.
            - reason: [str] Text for the log, None if there is nothing to say.
            - written: [bool] Something was written to the camera.
    """

    plan = planCommands(cam, commands)

    # What cannot be compared is only sent once
    not_comparable = plan.missing + plan.invalid + plan.unreadable
    written = bool(plan.differences() or (not_comparable and (not state.get('sent'))))

    if written:

        # If the connection is lost on the way, the reboot at the end of the section is still due
        reboot_due = state.get('reboot_due', False)
        state['sent'] = True
        state['reboot_due'] = True

        cc.runCommands(cam, [command for command in commands if command[0] != 'reboot'])

        # The camera did not change anything: a reboot would not help
        present_before = plan.present
        plan = planCommands(cam, commands)
        if (plan.present == present_before) and (not not_comparable):
            state['reboot_due'] = reboot_due

    # The camera has the settings, only set its clock
    else:
        cc.runCommands(cam, [command for command in commands if command[0] == 'CameraTime'])

    state['values'] = plan.present

    if plan.reboot and state.get('reboot_due') and (state.get('reboots', 0) < MAX_REBOOTS):

        state['reboots'] = state.get('reboots', 0) + 1
        state['reboot_due'] = False
        cam.reboot()

        return REBOOTING, None, written

    differences = plan.differences()
    if differences:
        return NOT_CONFIRMED, "the camera did not take the settings: {}".format(plan.describe(differences)), written

    if not plan.wanted:
        return NOT_CONFIRMED, "none of the settings can be read from the camera ({})".format(
            ", ".join(not_comparable)), written

    # The camera has everything that it can have
    if not_comparable:
        return CONFIRMED, "not checked, as the camera does not have it or it cannot be read: {}".format(
            ", ".join(not_comparable)), written

    return CONFIRMED, None, written
