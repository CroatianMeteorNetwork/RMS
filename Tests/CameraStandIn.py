""" A stand-in for an IP camera with the DVRIP control protocol, for the tests of the camera control. It listens on
    the local computer only, and it keeps its settings like a real camera. Not a test itself.
"""

from __future__ import print_function, division, absolute_import

import copy
import json
import socket
import struct
import threading
import time

import dvrip


# Header of a DVRIP message: marker, version, session, sequence number, code of the message, length of the content
HEADER = "BB2xII2xHI"

# Codes of the messages
LOGIN, SYSTEM_INFO, SET_INFO, GET_INFO, MACHINE = 1000, 1020, 1040, 1042, 1450

# Answers of the camera
OK, UNKNOWN_SETTING, WRONG_PASSWORD = 100, 607, 203


# Settings of the camera which the "night" and the "day" section of the camera_settings.json of RMS write
NIGHT = {"DayNightColor": "0x00000002", "LeastTime": "0x00009C40", "MostTime": "0x00009C40", "ElecLevel": 60,
    "BroadTrends": 0, "ClearFog": False}
DAY = {"DayNightColor": "0x00000001", "LeastTime": "0x0000000A", "MostTime": "0x00009C40", "ElecLevel": 50,
    "BroadTrends": 1, "ClearFog": True}


def cameraSettings(values=None, **changes):
    """ Settings of an IMX291 camera, in the form in which the camera returns them.

    Keyword arguments:
        values: [dict] Values as in NIGHT and DAY. NIGHT by default.
        **changes: Values which differ from them.

    Return:
        [dict] The settings.
    """

    values = dict(NIGHT if values is None else values, **changes)

    return {
        "Camera": {
            "ClearFog": [{"enable": values["ClearFog"], "level": 30}],
            "Param": [{"AeSensitivity": 1, "DayNightColor": values["DayNightColor"], "ElecLevel": values["ElecLevel"],
                "ExposureParam": {"LeastTime": values["LeastTime"], "Level": 0, "MostTime": values["MostTime"]},
                "GainParam": {"AutoGain": 1, "Gain": 60}, "IRCUTMode": 0}],
            "ParamEx": [{"BroadTrends": {"AutoGain": values["BroadTrends"], "Gain": 50}, "Style": "type1"}],
        },
        "NetWork": {
            "NetCommon": {"HostIP": "0x0100007F", "HostName": "standin", "TransferPlan": "Fluency"},
            "NetNTP": {"Enable": False, "Server": {"Name": "0.pool.ntp.org"}, "UpdatePeriod": 60},
        },
        "General": {"Location": {"VideoFormat": "PAL"}},
    }


class CameraStandIn(object):
    def __init__(self, settings=None, password="", serial="A1", refuse=(), lose_connection_at=None, silent=False,
        keep_values=None, reboot_time=0.0, lose_settings=False, ignore_writes=False):
        """ Start the camera on a free port of the local computer.

        Keyword arguments:
            settings: [dict] Settings of the camera, see cameraSettings. The night settings by default.
            password: [str] Password of the user admin.
            serial: [str] Serial number.
            refuse: [tuple] Names of settings which the camera refuses to change, e.g. "ElecLevel".
            lose_connection_at: [int] Number of the write (from 1) at which the connection is lost, once.
            silent: [bool] The camera accepts connections but never answers.
            keep_values: [dict] Values which the camera stores in place of those it is sent, by the name of the
                setting, e.g. {"LeastTime": "0x00000064"}.
            reboot_time: [float] Time (s) for which the camera is gone after a reboot.
            lose_settings: [bool] After a reboot the camera is back at the settings it was started with.
            ignore_writes: [bool] The camera answers OK to every write but does not change anything.
        """

        self.settings = copy.deepcopy(cameraSettings() if settings is None else settings)
        self.first_settings = copy.deepcopy(self.settings)
        self.password_hash = dvrip.DVRIPCam("127.0.0.1", password=password).hash_pass
        self.serial = serial
        self.refuse = refuse
        self.lose_connection_at = lose_connection_at
        self.silent = silent
        self.keep_values = keep_values or {}
        self.reboot_time = reboot_time
        self.lose_settings = lose_settings
        self.ignore_writes = ignore_writes

        # What was done with the camera
        self.writes = []
        self.reboots = 0
        self.time_set = 0
        self.connections = 0
        self.logins = 0

        # The camera is not reachable before this time
        self.gone_until = 0

        self.stopped = False
        self.port = None
        self.server = None
        self.connect()

        self.thread = threading.Thread(target=self.serve)
        self.thread.daemon = True
        self.thread.start()


    def connect(self):
        """ Open the control port, the same one as before after a reboot. """

        self.server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server.bind(("127.0.0.1", self.port or 0))
        self.server.listen(5)
        self.server.settimeout(0.02)
        self.port = self.server.getsockname()[1]


    def stop(self):
        """ Switch the camera off. """

        self.stopped = True
        self.thread.join(5)
        self.server.close()


    def serve(self):
        """ Answer the connections one after the other. """

        while not self.stopped:

            # The camera is off: a connection is refused
            if time.time() < self.gone_until:
                self.server.close()
                while (time.time() < self.gone_until) and (not self.stopped):
                    time.sleep(0.01)
                self.connect()

            try:
                connection, _ = self.server.accept()
            except socket.timeout:
                continue

            self.connections += 1
            connection.settimeout(0.02)
            try:
                while (not self.stopped) and self.answer(connection):
                    pass
            except (OSError, struct.error):
                pass
            finally:
                connection.close()


    def receive(self, connection, length):
        """ Receive the given number of bytes, None if the connection was closed. """

        data = b""
        while (len(data) < length) and (not self.stopped):
            try:
                part = connection.recv(length - len(data))
            except socket.timeout:
                continue
            if not part:
                return None
            data += part

        return data if len(data) == length else None


    def answer(self, connection):
        """ Answer one message.

        Arguments:
            connection: [socket] The connection.

        Return:
            [bool] False if the connection is over.
        """

        header = self.receive(connection, 20)
        if header is None:
            return False

        _, _, _, _, code, length = struct.unpack(HEADER, header)
        message = json.loads(self.receive(connection, length)[:-2].decode("utf-8"))

        if self.silent:
            return True

        name = message.get("Name")
        reply = {"Ret": OK, "Name": name, "SessionID": "0x00000001"}

        if code == LOGIN:
            self.logins += 1
            reply["AliveInterval"] = 20
            if (message["UserName"] != "admin") or (message["PassWord"] != self.password_hash):
                reply["Ret"] = WRONG_PASSWORD

        elif code == SYSTEM_INFO:
            reply[name] = {"SerialNo": self.serial, "HardWare": "standin"}

        elif code == GET_INFO:
            node = self.find(name)
            if node is None:
                reply["Ret"] = UNKNOWN_SETTING
            else:
                reply[name] = node

        elif code == SET_INFO:
            if self.lose_connection_at == len(self.writes) + 1:
                self.lose_connection_at = None
                return False
            reply["Ret"] = self.write(name, message[name])

        elif (code == MACHINE) and (name == "OPMachine"):
            self.reboots += 1
            self.gone_until = time.time() + self.reboot_time
            if self.lose_settings:
                self.settings = copy.deepcopy(self.first_settings)

        elif code == MACHINE:
            self.time_set += 1

        content = json.dumps(reply).encode("utf-8") + b"\x0a\x00"
        connection.sendall(struct.pack(HEADER, 255, 0, 1, 0, code + 1, len(content)) + content)

        return time.time() >= self.gone_until


    def find(self, name):
        """ Get the settings with the given name, e.g. "Camera.Param.[0]", None if the camera does not have them. """

        node = self.settings
        for part in name.split("."):
            try:
                node = node[int(part[1:-1]) if part.startswith("[") else part]
            except (KeyError, IndexError, TypeError):
                return None

        return node


    def write(self, name, values):
        """ Change settings.

        Arguments:
            name: [str] Name of the settings, e.g. "Camera.Param.[0]".
            values: [dict] The new values by their names.

        Return:
            [int] Code of the answer.
        """

        self.writes.append((name, values))
        node = self.find(name)

        if (node is None) or any((key not in node) or (key in self.refuse) for key in values):
            return UNKNOWN_SETTING

        if not self.ignore_writes:
            for key, value in values.items():
                node[key] = self.keep_values.get(key, value)

        return OK


    def value(self, name):
        """ Get one value as in NIGHT and DAY, e.g. "ElecLevel". """

        camera = self.settings["Camera"]
        param = camera["Param"][0]
        if name in ("LeastTime", "MostTime"):
            return param["ExposureParam"][name]
        if name == "BroadTrends":
            return camera["ParamEx"][0]["BroadTrends"]["AutoGain"]
        if name == "ClearFog":
            return camera["ClearFog"][0]["enable"]

        return param[name]


    def isIn(self, mode):
        """ Whether all the settings are those of the given mode.

        Arguments:
            mode: [dict] NIGHT or DAY.

        Return:
            [bool]
        """

        return all(self.value(name) == value for name, value in mode.items())
