""" Tests of the command line tools which set up the camera (Utils.SetCameraAddress and the firmware upgrade of
    Utils.CameraControl), with a stand-in for the camera.
"""

from __future__ import print_function, division, absolute_import

import json
import runpy
import socket
import struct
import sys
import threading

import pytest

import Utils.CameraControl as cc


class RefusingCamera(object):
    """ Socket of a camera which refuses every login, and keeps the messages which it was sent. """

    messages = []

    def __init__(self, *args, **kwargs):
        reply = json.dumps({'Ret': 203}).encode('utf-8') + b'\x0a\x00'
        self.reply = struct.pack('BB2xII2xHI', 255, 0, 0, 0, 1001, len(reply)) + reply

    def connect(self, address):
        """ Accept the connection.

        Arguments:
            address: [tuple] Address and port of the camera.
        """

    def settimeout(self, timeout):
        """ Accept the timeout.

        Arguments:
            timeout: [float] Timeout (s).
        """

    def sendall(self, data):
        """ Keep the content of a message, without its 20 bytes of header and 2 bytes at the end.

        Arguments:
            data: [bytes] The message.
        """

        self.messages.append(json.loads(data[20:-2].decode('utf-8')))

    def recv(self, size):
        """ Send the next bytes of the reply.

        Arguments:
            size: [int] Number of bytes.

        Return:
            [bytes] Part of the reply.
        """

        part, self.reply = self.reply[:size], self.reply[size:]

        return part


# The camera takes the password as a hash. The one of the empty password is given, the other is computed in the test
@pytest.mark.parametrize('options, user, password_hash', [
    ([], 'admin', 'tlJwpbo6'),
    (['-u', 'operator', '-p', 'secret'], 'operator', None),
    ])
def testSetCameraAddressLogin(monkeypatch, capsys, options, user, password_hash):
    """ The tool must log in with the given user and password, and with the factory login without them. The password
        must not be printed.
    """

    monkeypatch.setattr(RefusingCamera, 'messages', [])
    monkeypatch.setattr(socket, 'socket', RefusingCamera)
    monkeypatch.setattr(sys, 'argv', ['SetCameraAddress', '192.168.1.100', '192.168.42.10'] + options)
    monkeypatch.delitem(sys.modules, 'Utils.SetCameraAddress', raising=False)

    tool = runpy.run_module('Utils.SetCameraAddress', run_name='__main__')

    if password_hash is None:
        password_hash = tool['DVRIPCam']('192.168.1.100').sofia_hash('secret')

    assert len(RefusingCamera.messages) == 1
    assert RefusingCamera.messages[0]['UserName'] == user
    assert RefusingCamera.messages[0]['PassWord'] == password_hash

    output = capsys.readouterr()
    assert 'login failed' in output.out
    assert 'secret' not in output.out + output.err


class UpgradedCamera(object):
    """ Logged in camera which answers a firmware upgrade with the given result. """

    def __init__(self, result):
        """ Start the keep-alive timer, as the login does.

        Arguments:
            result: [dict or None] Answer to the upgrade.
        """

        self.result = result
        self.alive_during_upgrade = None

        self.alive = threading.Timer(60, lambda: None)
        self.alive.daemon = True
        self.alive.start()

    def get_upgrade_info(self):
        """ Get the version of the camera.

        Return:
            [dict] Hardware and software version.
        """

        return {'Hardware': 'HW', 'SoftWareVersion': 'V1'}

    def upgrade(self, filename, packetsize=0x8000, vprint=None):
        """ Take the firmware, and note if the keep-alive timer still runs.

        Arguments:
            filename: [str] Path to the firmware.

        Keyword arguments:
            packetsize: [int] Size of a packet (bytes).
            vprint: [function] Receives the progress messages.

        Return:
            [dict or None] Answer to the upgrade.
        """

        # A cancelled timer ends at once
        self.alive.join(timeout=5)
        self.alive_during_upgrade = self.alive.is_alive()

        return self.result


@pytest.mark.parametrize('result, expected', [({'Ret': 515}, True), ({'Ret': 514}, False), (None, False)])
def testFirmwareUpgradeResult(tmp_path, result, expected):
    """ Only an upgrade which the camera confirmed is a success (a broken transfer gives None), and no keep-alive
        message can get into the firmware data.
    """

    firmware = tmp_path/'firmware.bin'
    firmware.write_bytes(b'\xff'*16)

    cam = UpgradedCamera(result)

    try:
        assert cc.upgradeFirmware(cam, str(firmware), skip_confirm=True) is expected
        assert cam.alive_during_upgrade is False

    finally:
        cam.alive.cancel()
