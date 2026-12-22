# noqa:E501,W291
""" Controls CMS-compatible IP camera 
    This module can read and control the IMX291 Cameras and possibly other IMX cameras
    that comply with the dvrip protocol and can be controlled from CMS.

    Note: if you're using Python 2 then only the GetHostname and reboot parameters are 
    supported. This is a limitation of the camera control library

    usage 1: 
    python -m Utils.CameraControl command {opts}
    call with -h to get a list of supported commands

    Usage 2:
    >>> import Utils.CameraControl as cc
    >>> cc.CameraControl(ip_address,command, [opts]) 
    >>> cc.CameraControlV2(config, command, [opts])

    Parameters:
    ip_address: dotted ipaddress of the camera eg 1.2.3.4
    config: RMS config object 
    command: the command you want to execute. 
    opts: field and value to use when calling SetParam

    example
    python -m Utils.CameraControl GetCameraParams
    python -m Utils.CameraControl GetEncodeParams
    will return JSON showing you the contents of the Camera Params block and Video Encoding blocks 

    You can set these values using SetParam eg

    set the AE Reference to 100
    python -m Utils.CameraControl SetParam Camera ElecLevel 100

    Set the Gain to 70
    python -m Utils.CameraControl SetParam Camera GainParam Gain 70

    Set the minimum exposure time to 40ms
    python -m Utils.CameraControl SetParam Camera ExposureParam LeastTime 40000

    Note that some fields have subfields as shown in the last example

    Network parameters:
    ==================
    You can retrieve the current network settings using GetNetConfig

    You can also set the IP Address, netmask and gateway using SetParam
        eg SetParam Network HostIP 1.2.3.4
    You can turn DHCP on and off using SetParam Network EnableDHCP 1 or 0

    Note that turning on DHCP will cause the camera to lose connection
    and you will need to scan your network or check your router to find out
    what its address has changed to. 

    Day and night modes:
    ==================
    python -m Utils.CameraControl CheckModes
    checks if RMS can switch the camera between the "day" and "night" settings in camera_settings.json. It only
    reads from the camera. Run it while the camera has its night settings.

    API details : https://oppf.xmcsrv.com/#/api?md=readProtocol

"""

import sys
import os

import ipaddress as ip
import binascii
import socket
import argparse
import json
import pprint
import re
import struct
import time

import RMS.ConfigReader as cr
from RMS.Logger import LoggingManager, getLogger
from time import sleep
import datetime

# if not present, force update of the submodule

if sys.version_info.major > 2:
    import dvrip as dvr
else:
    # Python2 compatible version 
    import Utils.CameraControl27 as dvr

# Get the logger from the main module
log = getLogger("rmslogger")


# Time limits (s) of the control connection for the unattended use: to connect, to wait for one answer, and for
#   everything done with one connection. The capture process waits for it, so it has to be short
CONNECT_TIMEOUT = 3.0
ANSWER_TIMEOUT = 5.0
SESSION_TIME_LIMIT = 20.0

# The same for a list of commands of any length, e.g. the one-time setup of the camera with its video encoder
COMMANDS_TIME_LIMIT = 90.0

# Additional time (s) if the camera is rebooted, for the wait in rebootCamera
REBOOT_TIME = 30.0

# Answers of the camera to a written setting which mean that it was taken: OK, upgrade OK, and the two which ask
#   for a restart of the application or of the camera
SETTING_TAKEN_CODES = (100, 515, 602, 603)


class CameraControlError(Exception):
    """ A command for the camera could not be carried out. """


class CameraDeviceError(CameraControlError):
    """ The device of the station is not an IP camera with an address, so it cannot be controlled. """


class CameraConnectionError(CameraControlError):
    """ The camera did not answer on the control port, or the connection was lost. """


class CameraLoginError(CameraControlError):
    """ The camera refused the user name and the password. """


class CameraCommandError(CameraControlError):
    """ The camera refused a command, or some of the commands of a list. """


class BoundedCamera(dvr.DVRIPCam):
    def __init__(self, camera_ip, time_limit=SESSION_TIME_LIMIT, **kwargs):
        """ Camera connection for the unattended use in RMS. In contrast to the class of the library, no step waits
            longer than the given time, and every failure is raised as a CameraControlError.

        Arguments:
            camera_ip: [str] IP address of the camera.

        Keyword arguments:
            time_limit: [float] Longest time (s) for everything done with this connection.
            **kwargs: The arguments of DVRIPCam (user, password, port).
        """

        super(BoundedCamera, self).__init__(camera_ip, **kwargs)

        self.deadline = time.monotonic() + time_limit

        # Code of the last answer of the camera
        self.last_code = None


    def stepTimeout(self, longest):
        """ Time which the next step may take, so that the connection stays within its time limit.

        Arguments:
            longest: [float] Longest time for this step (s).

        Return:
            [float] Time for the step (s).
        """

        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise CameraConnectionError("the camera took too long to answer")

        return min(longest, remaining)


    def connect(self, timeout=ANSWER_TIMEOUT):
        """ Connect to the control port. The library sets its timeout only after the connection was made, so a
            camera which is switched off would block for minutes.

        Keyword arguments:
            timeout: [float] Longest wait for one answer (s).
        """

        self.socket_send = self.tcp_socket_send
        self.socket_recv = self.tcp_socket_recv
        self.timeout = timeout

        try:
            self.socket = socket.create_connection((self.ip, self.port), timeout=self.stepTimeout(CONNECT_TIMEOUT))
        except (OSError, socket.error) as e:
            self.socket = None
            raise CameraConnectionError("no connection to the control port {} of the camera ({})".format(self.port, e))


    def close(self):
        """ Close the connection. """

        if self.socket is not None:
            try:
                self.socket.close()
            except (OSError, socket.error):
                pass

        self.socket = None


    def keep_alive(self):
        """ The library keeps the connection alive with a timer thread. The connections here only last for seconds,
            and they must not leave a thread behind. """


    def receive_with_timeout(self, length):
        """ Receive an answer of the given length.

        Arguments:
            length: [int] Number of bytes.

        Return:
            [bytearray] The answer.
        """

        answer = bytearray()
        while len(answer) < length:

            self.socket.settimeout(self.stepTimeout(self.timeout))
            data = self.socket_recv(length - len(answer))

            # None is a time-out, and an empty answer a connection closed by the camera
            if not data:
                raise CameraConnectionError("the connection to the camera was lost")

            answer.extend(data)

        return answer


    def send(self, msg, data={}, wait_response=True):
        """ Send a message and return the answer, see DVRIPCam.send. A missing answer is raised as an error.

        Arguments:
            msg: [int] Code of the message.

        Keyword arguments:
            data: [dict] Content of the message.
            wait_response: [bool] Wait for the answer. True by default.

        Return:
            [dict] The answer of the camera.
        """

        if self.socket is None:
            raise CameraConnectionError("there is no connection to the camera")

        self.socket.settimeout(self.stepTimeout(self.timeout))

        try:
            answer = super(BoundedCamera, self).send(msg, data, wait_response)

        # An answer which is not what the protocol defines
        except (ValueError, struct.error) as e:
            raise CameraConnectionError("the answer of the camera was not understood ({})".format(e))

        if wait_response:
            if (not isinstance(answer, dict)) or ("Ret" not in answer):
                raise CameraConnectionError("the camera did not answer")

            self.last_code = answer["Ret"]

        return answer


    def login(self):
        """ Connect and log in. Raises CameraConnectionError or CameraLoginError if it does not work.

        Return:
            [bool] True.
        """

        try:
            logged_in = super(BoundedCamera, self).login()

        except (KeyError, TypeError, ValueError) as e:
            raise CameraConnectionError("the answer of the camera to the login was not understood ({})".format(e))

        if not logged_in:
            raise CameraLoginError("the camera refused the login, check the user name and the password in the "
                "device URL (answer {})".format(self.last_code))

        return True


    def reboot(self):
        """ Reboot the camera. The time until it is back does not count for the time limit of the connection. """

        self.deadline += REBOOT_TIME

        # The camera may go down before it answers
        try:
            super(BoundedCamera, self).reboot()
        except CameraConnectionError:
            self.close()


    def set_info(self, command, data):
        """ Write settings, see DVRIPCam.set_info. Settings which the camera refuses are raised as an error.

        Arguments:
            command: [str] Name of the settings, e.g. "Camera.Param.[0]".
            data: [object] The values.

        Return:
            [dict] The answer of the camera.
        """

        answer = super(BoundedCamera, self).set_info(command, data)

        code = answer.get("Ret")
        if code not in SETTING_TAKEN_CODES:
            raise CameraCommandError("the camera refused {} (answer {})".format(command, code))

        return answer


def rebootCamera(cam):
    """Reboot the Camera

    Args:
        cam : The camera
    """
    log.info('Camera rebooting, please wait....')
    cam.reboot()
    retry = 0
    while retry < 5:
        sleep(5) # wait while camera starts
        try:
            if cam.login():
                break

        # The camera is not back yet
        except CameraControlError:
            pass
        retry += 1
    if retry < 5: 
        log.info('Camera reboot successful')
    else:
        log.info('Camera nonresponsive, please wait 30s and reconnect')


def strIPtoHex(ip_str):
    a = binascii.hexlify(socket.inet_aton(ip_str)).decode().upper()
    addr = '0x' + ''.join([a[x:x+2] for x in range(0, len(a), 2)][::-1])
    return addr


def iptoString(s):
    """Convert an IP address in hex network order to a human readable string 

    Args:
        s (string): the encoded IP address eg '0x0A01A8C0' 

    Returns:
        string: human readable IP in host order eg '192.169.1.10'
    """
    a = s[2:]
    addr = '0x' + ''.join([a[x:x+2] for x in range(0, len(a), 2)][::-1])
    ipaddr = ip.IPv4Address(int(addr, 16))
    return ipaddr


def saveToFile(nc, dh, nt, cs, vs, gu, cp, rb, lc):
    """Save the camera config to pretty-printed JSON files
    Args:
    nc : NetWork NetCommon config
    dh : NetWork DHCP config
    nt : NetWork NTP config
    cs : camera config
    vs : video encoding config
    gu : gui display params
    cp : color settings dialog
    rb : autoreboot params
    lc : location params
    """
    if not os.path.exists('./camerasettings/'):
        os.makedirs('./camerasettings/')

    configs = {
        'netcommon.json': nc,
        'netdhcp.json': dh,
        'netntp.json': nt,
        'cam.json': cs,
        'vid.json': vs,
        'gui.json': gu,
        'color.json': cp,
        'autoreboot.json': rb,
        'location.json': lc
    }

    for filename, config in configs.items():
        with open(os.path.join('./camerasettings/', filename), 'w') as f:
            json.dump(config, f, indent=4, sort_keys=True)

    log.info('Settings saved to ./camerasettings/')


def loadFromFile():
    """Load the camera config from JSON files saved earlier"""
    if not os.path.exists('./camerasettings/'):
        log.info('Settings files not found in ./camerasettings/')
        return None

    log.info('Loading settings....')

    config_files = {
        'netcommon.json': 'nc',
        'netdhcp.json': 'dh',
        'netntp.json': 'nt',
        'cam.json': 'cs',
        'vid.json': 'vs',
        'gui.json': 'gu',
        'color.json': 'cp',
        'autoreboot.json': 'rb',
        'location.json': 'lc'
    }

    configs = {}

    for filename, config_name in config_files.items():
        file_path = os.path.join('./camerasettings/', filename)
        if not os.path.exists(file_path):
            log.info("Warning: {} not found. Skipping.".format(filename))
            configs[config_name] = None
            continue

        with open(file_path, 'r') as f:
            configs[config_name] = json.load(f)

    log.info('Loaded')
    return (configs['nc'], configs['dh'], configs['nt'], configs['cs'], configs['vs'],
            configs['gu'], configs['cp'], configs['rb'], configs['lc'])


def getNetworkParams(cam, showit=True):
    """ retrieve or display the camera network settings

    Args:
        cam : camera object
        showit (bool, optional): whether to log out the settings.

    Returns:
        json block containing the config
    """
    nc = cam.get_info("NetWork.NetCommon")
    dh = cam.get_info("NetWork.NetDHCP")
    nt = cam.get_info("NetWork.NetNTP")

    if showit is True:
        log.info('IP Address  : ' + str(iptoString(nc['HostIP'])))
        log.info('---------')
        log.info(pprint.pformat(nc))
        log.info('---------')
        log.info(pprint.pformat(dh))
        log.info('---------')
        log.info(pprint.pformat(nt))
    return nc, dh, nt


def getIP(cam):
    nc = cam.get_info("NetWork.NetCommon")
    log.info(str(iptoString(nc['HostIP'])))
    return


def getEncodeParams(cam, showit=True):
    """ Read the Encode section of the camera config

    Args:
        cam - the camera 
        showit (bool, optional): whether to log out the settings.

    Returns:
        json block containing the config
    """
    vidinfo = cam.get_info("Simplify.Encode")
    if showit is True:
        log.info(pprint.pformat(vidinfo))
    return vidinfo


def getCameraParams(cam, showit=True):
    """ display or retrieve the Camera section of the camera config

    Args:
        cam - the camera 
        showit (bool, optional): whether to log out the settings.

    Returns:
        json block containing the config
    """
    caminfo = cam.get_info("Camera")
    fog = caminfo["ClearFog"][0]
    p1 = caminfo['Param'][0]
    p2 = caminfo['ParamEx'][0]
    if showit is True:
        log.info(pprint.pformat(fog))
        log.info(pprint.pformat(p1))
        log.info(pprint.pformat(p2))
    return caminfo


def getGuiParams(cam, showit=True):
    """ display or retrieve the Gui Params 

    Args:
        cam - the camera 
        showit (bool, optional): whether to log out the settings.

    Returns:
        json block containing the config
    """
    caminfo = cam.get_info("AVEnc.VideoWidget")
    if showit is True:
        log.info(pprint.pformat(caminfo))
    return caminfo


def getGeneralParams(cam, showit=True):
    """ display or retrieve the Autoreboot and Location Params

    Args:
        cam - the camera
        showit (bool, optional): whether to log out the settings.

    Returns:
        json block containing the config
    """
    rb = cam.get_info("General.AutoMaintain")
    lc = cam.get_info("General.Location")

    if showit is True:
        log.info(pprint.pformat(rb))
        log.info('---------')
        log.info(pprint.pformat(lc))

    return rb, lc


def getColorParams(cam, showit=True):
    """ display or retrieve the Color Settings section of the camera config

    Args:
        cam - the camera 
        showit (bool, optional): whether to log out the settings.

    Returns:
        json block containing the config
    """
    caminfo = cam.get_info("AVEnc.VideoColor.[0]")
    if showit is True:
        log.info(pprint.pformat(caminfo))
    return caminfo


def setEncodeParam(cam, opts):
    """ Set a parameter in the Encode section of the camera config
        Note: a different approach is used than for camera params
        as it's not possible to set individual parameters without crashing the camera
    Args:
        cam - the camera 
        opts - array of fields, subfields and the value to set
    """
    intflds = ['FPS','BitRate','GOP','Quality']

    params = cam.get_info("Simplify.Encode")
    fld = opts[1]
    if fld == 'Video':
        subfld = opts[2]
        val = opts[3]
        if subfld == 'Compression' and val not in ('H.264', 'H.265'):
            log.info('Compression must be H.264 or H.265')
            return 
        if subfld == 'Resolution' and val not in ('720P', '1080P', '3M'):
            log.info('Resolution must be 720P, 1080P or 3M')
            return 
        if subfld == 'BitRateControl' and val not in ('CBR', 'VBR'):
            log.info('BitRateControl must be VBR or CBR')
            return
        if subfld in intflds:
            val = int(val)
        params[0]['MainFormat']['Video'][subfld] = val

    elif fld == 'SecondStream':
        val = int(opts[2])
        if val not in (0, 1):
            log.info('SecondStream must be 1 or 0')
            return 
        subfld = ''
        params[0]['ExtraFormat']['VideoEnable'] = val
        params[0]['ExtraFormat']['AudioEnable'] = val
    else:
        val = int(opts[2])
        subfld = ''
        params[0]['MainFormat'][fld] = val

    cam.set_info("Simplify.Encode", params)
    log.info('Set {} {} to {}'.format(fld, subfld, val))


def setNetworkParam(cam, opts):
    """ Set a parameter in the Network section of the camera config

    Args:
        cam - the camera 
        opts - array of fields, subfields and the value to set
    """
    # top level field name
    fld = opts[1]
    if fld == 'HostIP':
        val = opts[2]
        hexval = strIPtoHex(val)
        cam.set_info("NetWork.NetCommon.HostIP", hexval)

    elif fld == 'GateWay':
        val = opts[2]
        hexval = strIPtoHex(val)
        cam.set_info("NetWork.NetCommon.GateWay", hexval)

    elif fld == 'Submask':
        val = opts[2]
        hexval = strIPtoHex(val)
        cam.set_info("NetWork.NetCommon.Submask", hexval)

    elif fld == 'EnableDHCP':
        val = int(opts[2])
        if val == 1:
            cam.set_info("NetWork.NetDHCP.[0].Enable", 1)
            log.info('DHCP enabled')
        else:
            cam.set_info("NetWork.NetDHCP.[0].Enable", 0)
            log.info('DHCP disabled')

    elif fld == 'setTimezone':
        val = opts[2]
        cam.set_info("NetWork.NetNTP.TimeZone", val)

    elif fld == 'EnableNTP':
        val = opts[2]
        if val == "0":
            cam.set_info("NetWork.NetNTP.Enable", False)
            log.info('NTP disabled')
        else:
            cam.set_info("NetWork.NetNTP.Server.Name", val)
            cam.set_info("NetWork.NetNTP.Enable", True)
            cam.set_info("NetWork.NetNTP.UpdatePeriod", 60)
            log.info('NTP enabled')
    elif fld == 'TransferPlan':
        val = opts[2]
        cam.set_info("NetWork.NetCommon.TransferPlan", val)

    else:
        log.info('usage: SetParam Network option,value: ')
        log.info('HostIP, GateWay or Submask followed by a dotted IP address')
        log.info('EnableDHCP followed by 1 or 0')
        log.info('EnableNTP followed by a dotted IP address to enable or 0 to disable')


def setVideoFormatParam(cam, opts):
    """ Set a parameter in the VideoFormat section of the camera config

    Args:
        cam - the camera 
        opts - array of fields, subfields and the value to set
    """

    fld = opts[1]
    if fld == 'VideoFormat':
        val = opts[2]
        if val not in ('PAL', 'NTSC'):
            log.info('VideoFormat must be PAL or NTSC')
            return
        cam.set_info("General.Location.VideoFormat", val)
        log.info("Video Format set to {}".format(val))

    else:
        log.info('usage: SetParam General VideoFormat PAL')


def setCameraParam(cam, opts):
    """ Set a parameter in the Camera section of the camera config
        Individual parameters can be set and the change will take effect immediately 
    Args:
        cam - the camera 
        opts - array of fields, subfields and the value to set
    """
    # these fields are stored as integers. Others are Hex strings
    intfields = [
        'AeSensitivity','Day_nfLevel','DncThr','ElecLevel','IRCUTMode',
        'IrcutSwap','Night_nfLevel','Level','AutoGain','Gain'
    ]
    styleFlds = ('typedefault','type1','type2')

    fld = opts[1]
    if fld == 'ClearFog':
        subfld = opts[2].lower()
        val = int(opts[3])
        if subfld == 'enable':
            val = True if val == 1 else False

        elif subfld == 'level':
            val = int(val)

        else:
            log.info('Invalid ClearFog subfield. Use "enable" or "level".')
            return

        log.info('Set Camera.ClearFog.[0].{} to {}'.format(subfld, val))
        cam.set_info("Camera.ClearFog.[0]", {subfld: val})

    # these fields are stored in the ParamEx.[0] block
    elif fld == 'Style':
        val = opts[2]
        if val not in styleFlds:
            log.info('style must be one of {}'.format(styleFlds))
            return
        log.info('Set Camera.ParamEx.[0].{} to {}'.format(fld, val))
        cam.set_info("Camera.ParamEx.[0]", {fld: val})

    elif fld == 'BroadTrends':
        subfld = opts[2]
        val = int(opts[3])
        if subfld in ('AutoGain', 'Gain'):
            fldToSet = 'Camera.ParamEx.[0].' + fld
            log.info('Set {}.{} to {}'.format(fldToSet, subfld, val))
            cam.set_info(fldToSet, {subfld: val})
        else:
            log.info("BroadTrends option must be 'AutoGain' or 'Gain'")

    # Exposuretime and gainparam have subfields
    elif fld in ('ExposureParam', 'GainParam'):

        subfld = opts[2]
        val = int(opts[3])
        if subfld not in intfields:
            # the two non-int fields in ExposureParam are the exposure times. 
            # These are stored in microseconds converted to hex strings.
            if val < 10 or val > 80000:
                log.info('Exposure must be between 10 and 80000 microsecs')
                return
            val = "0x%8.8X" % (int(val))
        fldToSet = 'Camera.Param.[0].' + fld
        log.info('Set {}.{} to {}'.format(fldToSet, subfld, val))
        cam.set_info(fldToSet, {subfld: val})

    else:
        # other fields do not have subfields
        val = int(opts[2])
        if fld not in intfields:
            val = "0x%8.8X" % val
        log.info('Set Camera.Param.[0].{} to {}'.format(fld, val))
        cam.set_info("Camera.Param.[0]", {fld: val})


def setOSD(cam, opts):
    """ Set a parameter in the Gui Params section of the camera config
    Args:
        cam - the camera 
        opts - array of fields, subfields and the value to set
    """

    info = cam.get_info("AVEnc.VideoWidget")
    if len(opts) == 0:
        log.info('usage: setOSD on|off')
        return

    if opts[0] == 'on':
        info[0]["TimeTitleAttribute"]["EncodeBlend"] = True
        info[0]["ChannelTitleAttribute"]["EncodeBlend"] = True
        log.info('Set osd enabled')
    else:
        info[0]["TimeTitleAttribute"]["EncodeBlend"] = False 
        info[0]["ChannelTitleAttribute"]["EncodeBlend"] = False 
        log.info('Set osd disabled')

    cam.set_info("AVEnc.VideoWidget", info)


def setColor(cam, opts):
    """ Set a parameter in the Color Settings 
    Args:
        cam - the camera 
        opts - array of fields, subfields and the value to set
    """

    info = cam.get_info("AVEnc.VideoColor.[0]")
    b,c,s,h,g,a = 100,50,0,50,0,0

    if len(opts) > 0:
        spls = opts[0].split(',')
        try:
            b = int(spls[0])
            c = int(spls[1])
            s = int(spls[2])
            h = int(spls[3])
            g = int(spls[4])
            a = int(spls[5])
        except Exception:
            pass
    else:
        log.info('usage: setColor brightness,contrast,saturation,hue,gain,acutance')
        log.info('  b,c,s,h,g all numbers from 1 to 100')
        log.info('  acutance sets both horiz and vert sharpness')
        log.info('  the lower 8 bits set horiz and the upper 8 bits set vert')
        return

    n = 0
    info[n]["VideoColorParam"]["Brightness"] = b
    info[n]["VideoColorParam"]["Contrast"] = c
    info[n]["VideoColorParam"]["Saturation"] = s
    info[n]["VideoColorParam"]["Hue"] = h
    info[n]["VideoColorParam"]["Gain"] = g
    info[n]["VideoColorParam"]["Acutance"] = a
    # print(json.dumps(info[n], ensure_ascii=False, indent=4, sort_keys=True))
    log.info('Set color configuration %s %s %s %s %s %s', b, c, s, h, g, a)
    cam.set_info("AVEnc.VideoColor.[0]", info)


def setAutoReboot(cam, opts):
    """ Set a parameter in the Color Settings 
    Args:
        cam - the camera 
        opts - array of fields, subfields and the value to set
    """

    info = cam.get_info("General.AutoMaintain") 
    # print(json.dumps(info, ensure_ascii=False, indent=4, sort_keys=True))
    if len(opts) < 1:
        log.info('usage: setAutoReboot dayofweek,hour')
        log.info('  where dayofweek is Never EveryDay Monday Tuesday etc')
        log.info('  and hour is a number between 0 and 23')
        return
    spls = opts[0].split(',')
    day = spls[0]
    hour = 0
    if len(spls) > 1:
        hour = int(spls[1])
    valid_days = [
        'Everyday','Monday','Tuesday','Wednesday','Thursday','Friday',
        'Saturday','Sunday','Never'
    ]
    if day not in valid_days or hour < 0 or hour > 23:
        log.info('usage: SetAutoReboot dayofweek,hour')
        log.info('  where dayofweek is Never, Everyday, Monday, Tuesday, Wednesday etc')
        log.info('  and hour is a number between 0 and 23')
        return

    info["AutoRebootDay"] = day
    info["AutoRebootHour"] = hour
    log.info('Set autoreboot: %s at %s', day, hour*100)
    cam.set_info("General.AutoMaintain", info)


def manageCloudConnection(cam, opts):
    if len(opts) < 1 or opts[0] not in ['on', 'off', 'get']:
        log.info('usage: CloudConnection on|off|get')
        return

    info = cam.get_info("NetWork.Nat")
    if opts[0] == 'get':
        log.info('Enabled %s', info['NatEnable'])
        return
    if opts[0] == 'on':
        info["NatEnable"] = True
    else:
        info["NatEnable"] = False
    cam.set_info("NetWork.Nat", info)
    info = cam.get_info("NetWork.Nat")
    log.info('Enabled %s', info['NatEnable'])


def upgradeFirmware(cam, firmware_path, skip_confirm=False):
    """Upgrade the camera firmware via the DVRIP protocol.

    Args:
        cam: The camera object (must be logged in)
        firmware_path: Path to the firmware .bin file
        skip_confirm: If True, skip the confirmation prompt

    Returns:
        True if the camera confirmed the upgrade, False if it failed or was not confirmed
    """
    # Validate firmware file exists
    if not os.path.isfile(firmware_path):
        log.error("Firmware file not found: %s", firmware_path)
        return False

    # Get file size for display
    file_size = os.stat(firmware_path).st_size
    file_size_mb = file_size / (1024 * 1024)

    # Get current camera info for confirmation
    try:
        upgrade_info = cam.get_upgrade_info()
        hw_info = upgrade_info.get('Hardware', 'Unknown')
        sw_version = upgrade_info.get('SoftWareVersion', 'Unknown')
        # Some cameras don't return SoftWareVersion via get_upgrade_info,
        # fall back to get_system_info which reliably provides it
        if sw_version == 'Unknown':
            sys_info = cam.get_system_info()
            hw_info = sys_info.get('HardWare', hw_info)
            sw_version = sys_info.get('SoftWareVersion', 'Unknown')
    except Exception:
        hw_info = 'Unknown'
        sw_version = 'Unknown'

    log.info("=" * 60)
    log.info("FIRMWARE UPGRADE")
    log.info("=" * 60)
    log.info("Camera Hardware : %s", hw_info)
    log.info("Current Version : %s", sw_version)
    log.info("Firmware File   : %s", os.path.basename(firmware_path))
    log.info("File Size       : %.2f MB", file_size_mb)
    log.info("=" * 60)

    # Confirmation prompt
    if not skip_confirm:
        log.warning("WARNING: Firmware upgrade is a potentially dangerous operation!")
        log.warning("         Do NOT disconnect power during the upgrade process.")
        log.warning("         Ensure the firmware file is correct for your camera model.")
        print()  # Extra newline for visibility
        try:
            response = input("Type 'YES' to proceed with firmware upgrade: ")
            if response.strip() != 'YES':
                log.info("Upgrade cancelled by user.")
                return False
        except (KeyboardInterrupt, EOFError):
            log.info("\nUpgrade cancelled.")
            return False

    # Progress callback for the upgrade
    last_percent = [-1]  # Use list to allow modification in nested function

    def progress_callback(*args, **kwargs):
        """Custom print function to capture and log progress."""
        msg = ' '.join(str(a) for a in args)
        # Extract percentage from messages like "Uploading: 45.2%" or "Upgrading:  67%"
        if '%' in msg:
            # Log progress at 10% intervals to avoid spam
            try:
                percent_str = msg.split('%')[0].split()[-1]
                percent = int(float(percent_str))
                if percent >= last_percent[0] + 10 or percent == 100:
                    last_percent[0] = percent
                    log.info(msg.strip())
            except (ValueError, IndexError):
                pass
        elif 'failed' in msg.lower():
            log.error(msg.strip())
        elif 'successful' in msg.lower() or 'Done' in msg:
            log.info(msg.strip())
        # Print to console for real-time feedback (with carriage return support)
        end = kwargs.get('end', '\n')
        print(msg, end=end, flush=True)

    log.info("Starting firmware upgrade...")
    log.info("Uploading firmware to camera...")

    # Stop the keep-alive messages of the login: their timer thread writes to and reads from the same connection
    #   every 20 s, in the middle of the firmware data, and can take the reply which confirms the upgrade
    if getattr(cam, 'alive', None) is not None:
        cam.alive.cancel()

    try:
        result = cam.upgrade(firmware_path, packetsize=0x8000, vprint=progress_callback)

        # The connection ended without an answer: the camera restarted before it confirmed the upgrade, or the
        #   transfer broke off
        if result is None:
            log.warning("The camera did not confirm the upgrade, it can still be writing the firmware.")
            log.warning("Do NOT disconnect the power. Wait several minutes until the camera is back online, then")
            log.warning("compare its version with the one above: python -m Utils.CameraControl GetDeviceInformation")
            return False
        elif isinstance(result, dict):
            ret_code = result.get('Ret', -1)
            if ret_code == 515:
                log.info("Firmware upgrade successful!")
                log.info("Camera will reboot automatically.")
                return True
            elif ret_code in [512, 513, 514]:
                error_msgs = {
                    512: "Upgrade not started",
                    513: "Data errors during transfer",
                    514: "Upgrade failed"
                }
                log.error("Firmware upgrade failed: %s (code %d)",
                         error_msgs.get(ret_code, "Unknown error"), ret_code)
                return False
            else:
                log.warning("Upgrade returned unexpected code: %d", ret_code)
                return False
        else:
            log.warning("Unexpected upgrade result: %s", result)
            return False

    except Exception as e:
        log.error("Firmware upgrade failed with exception: %s", e)
        return False


def setParameter(cam, opts):
    """ Set a parameter in various sections of the camera config

    Args:
        cam - the camera
        opts - array of fields, subfields and the value to set
    """
    if len(opts) < 3:
        log.info('Not enough parameters, need at least block, field, value')
    if opts[0] == 'Camera':
        setCameraParam(cam, opts)
    elif opts[0] == 'Encode':
        setEncodeParam(cam, opts)
    elif opts[0] == 'Network':
        setNetworkParam(cam, opts)
    elif opts[0] == 'General':
        setVideoFormatParam(cam, opts)

    else:
        log.info('Setting not currently supported for %s', opts)


def switchMode(cam, mode_name, path='./camera_settings.json'):
    """
    Switch the camera to a named mode by executing the commands in the JSON file.
    Filters out any "SwitchMode" entries to avoid recursion.

    A command which fails does not stop the list, as the camera would stay between two modes. The failed commands
    are raised together as a CameraCommandError after the last one.

    Args:
        cam: An authenticated camera object.
        mode_name (str): The name of the mode to switch to ("day", "night", etc.).
        path (str): Path to the JSON file containing mode definitions.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError("Camera settings file '{}' not found.".format(path))

    with open(path, 'r') as f:
        modes = json.load(f)

    if mode_name not in modes:
        raise ValueError("Mode '{}' not found in '{}'. Available modes: {}"
                         .format(mode_name, path, list(modes.keys())))

    failed = runCommands(cam, modes[mode_name])
    if failed:
        raise CameraCommandError("{} of {} commands of the mode '{}' failed: {}".format(len(failed),
            len(modes[mode_name]), mode_name, ", ".join(failed)))


def runCommands(cam, commands):
    """ Execute a list of commands of the camera settings file. A command which fails is logged, and the next ones
        are still executed.

    Arguments:
        cam: [DVRIPCam] The logged in camera.
        commands: [list] Commands, each a list with the name of the command and its options.

    Return:
        [list] The commands which failed, as text.
    """

    failed = []
    for param in commands:

        try:
            # Avoid calling "SwitchMode" from within switchMode
            if param[0] == "SwitchMode":
                log.warning("Ignoring SwitchMode command inside JSON to prevent recursion.")
                continue

            # Pass everything else directly to dvripCall
            dvripCall(cam, param[0], param[1:])

        # Without a connection the other commands cannot work either
        except CameraConnectionError:
            raise

        except Exception as e:
            log.error("The camera command {} failed: {}".format(param, repr(e)))
            failed.append(" ".join(str(entry) for entry in param) if isinstance(param, list) else str(param))

    return failed


def dvripCall(cam, cmd, opts, camera_settings_path='./camera_settings.json'):
    """ retrieve or display the camera network settings

    Args:
        cam  - the camera
        cmd  - the command to execute
        opts - optional list of parameters to be passed to SetParam
    """
    if cmd == 'GetHostname':
        nt, _, _ = getNetworkParams(cam, False)
        log.info(nt['HostName'])
        return

    elif cmd == 'GetNetConfig':
        getNetworkParams(cam, True)
        return

    elif cmd == 'reboot':
        rebootCamera(cam)
        return

    elif cmd == 'GetIP':
        getIP(cam)
        return

    elif cmd == 'GetAutoReboot':
        getGeneralParams(cam, True)
        return

    elif cmd == 'CloudConnection':
        manageCloudConnection(cam, opts)
        return

    elif cmd == 'GetCameraParams':
        getCameraParams(cam, True)
        return

    elif cmd == 'GetEncodeParams':
        getEncodeParams(cam, True)
        return

    elif cmd == 'GetSettings':
        getNetworkParams(cam, True)
        getCameraParams(cam, True)
        getEncodeParams(cam, True)
        getGuiParams(cam, True)
        getColorParams(cam, True)
        getGeneralParams(cam, True)
        return

    elif cmd == 'SaveSettings':
        nc, dh, nt = getNetworkParams(cam, False)
        cs = getCameraParams(cam, False)
        vs = getEncodeParams(cam, False)
        gu = getGuiParams(cam, False)
        cp = getColorParams(cam, False)
        rb, lc = getGeneralParams(cam, False)
        saveToFile(nc, dh, nt, cs, vs, gu, cp, rb, lc)
        return

    elif cmd == 'LoadSettings':
        loaded = loadFromFile()
        if not loaded:
            return
        nc, dh, nt, cs, vs, gu, cp, rb, lc = loaded
        cam.set_info("NetWork.NetCommon", nc)
        cam.set_info("NetWork.NetDHCP", dh)
        cam.set_info("NetWork.NetNTP", nt)
        cam.set_info("Camera", cs)
        cam.set_info("Simplify.Encode", vs)
        cam.set_info("AVEnc.VideoWidget", gu)
        cam.set_info("AVEnc.VideoColor.[0]", cp)
        cam.set_info("General.AutoMaintain", rb)
        cam.set_info("General.Location", lc)
        rebootCamera(cam)
        return

    elif cmd == 'SetParam':
        setParameter(cam, opts)
        return

    elif cmd == 'CameraTime':
        if opts[0] == 'get':
            log.info(str(cam.get_time()))
        elif opts[0] == 'set':
            if cam.get_info("NetWork.NetNTP.Enable") is True:
                log.info('cant set the camera time - NTP enabled')
            else:
                try:
                    reqtime = datetime.datetime.strptime(opts[1], '%Y%m%d_%H%M%S')
                except:
                    reqtime = datetime.datetime.now()
                cam.set_time(reqtime)
                log.info('time set to %s', reqtime)
        else:
            log.info('usage CameraTime get|set')
        return

    elif cmd == 'SetColor':
        setColor(cam, opts)
        return

    elif cmd == 'SetOSD':
        setOSD(cam, opts)
        return

    elif cmd == 'SetAutoReboot':
        setAutoReboot(cam, opts)
        return

    elif cmd == 'SwitchMode':
        if not opts:
            log.error("No mode specified for SwitchMode.")
            return

        # If opts is just a string, use it directly; if it's a list, pull the first element
        if isinstance(opts, str):
            mode_name = opts
        else:
            mode_name = opts[0]

        switchMode(cam, mode_name, camera_settings_path)
        return

    elif cmd == 'GetDeviceInformation':
        sys_info = cam.get_system_info()
        log.info('Device Model    : %s', sys_info.get('DeviceModel', 'Unknown'))
        log.info('Hardware        : %s', sys_info.get('HardWare', 'Unknown'))
        log.info('Firmware        : %s', sys_info.get('SoftWareVersion', 'Unknown'))
        log.info('Build Time      : %s', sys_info.get('BuildTime', 'Unknown'))
        log.info('Serial No       : %s', sys_info.get('SerialNo', 'Unknown'))
        return

    elif cmd == 'UpgradeFirmware':
        if not opts:
            log.error("No firmware file specified.")
            log.info("Usage: UpgradeFirmware /path/to/firmware.bin [--yes]")
            return

        firmware_path = opts[0]
        skip_confirm = '--yes' in opts or '-y' in opts
        upgradeFirmware(cam, firmware_path, skip_confirm)
        return

    # -- If we get here, command is not recognized:
    else:
        log.error("Unrecognized command '%s' in dvripCall. Options were: %s", cmd, opts)
        log.info('System Info')
        ugi = cam.get_upgrade_info()
        log.info(ugi['Hardware'])
        return


def cameraControl(camera_ip, camera_user, camera_pwd, cmd, opts='', camera_settings_path='./camera_settings.json',
    raise_errors=False):
    """CameraControl - main entry point to the module

    Args:
        camera_ip (string): IPAddress of camera in dotted form eg 192.168.1.10
        camera_user: username to login
        camera_pwd: password of user
        cmd (string): Command to be executed
        opts (array of strings): Optional array of field, subfield and value for the SetParam command
        camera_settings_path (string): Path to the file with the camera modes, for the SwitchMode command
        raise_errors (bool): Raise a CameraControlError if the camera cannot be reached or if the command fails, and
            limit the time of every step. False by default: a failure is only logged, as on the command line.
    """

    # Unattended use: the caller has to know if the command worked, and must not wait for long
    if raise_errors:
        cam = BoundedCamera(camera_ip, time_limit=COMMANDS_TIME_LIMIT, user=camera_user, password=camera_pwd)
        try:
            cam.login()
            dvripCall(cam, cmd, opts, camera_settings_path)
        finally:
            cam.close()

        return

    # Process the IP camera control command
    cam = dvr.DVRIPCam(camera_ip, user=camera_user, password=camera_pwd)
    if cam.login():
        try:
            dvripCall(cam, cmd, opts, camera_settings_path)
        except Exception as e:
            log.error("Error executing command: %s", e)
            log.error("This command may not be supported.")
    else:
        log.info("Failure. Could not connect.")
    cam.close()


def cameraAccess(config, camera_user=None, camera_pwd=None):
    """ Get the address and the credentials of the camera from the device in the config.

    Arguments:
        config: [Config] RMS config object.

    Keyword arguments:
        camera_user: [str] User name to use instead of the one in the config. None by default.
        camera_pwd: [str] Password to use instead of the one in the config. None by default.

    Return:
        (camera_ip, camera_user, camera_pwd): [tuple of str]
    """

    device = str(config.deviceID)

    # Video devices of the computer are given by their number or by their path
    if device.isdigit() or device.startswith('/dev/'):
        raise CameraDeviceError("the device is not an IP camera")

    # Extract the IP address from the device URL
    addresses = re.findall(r"[0-9]+(?:\.[0-9]+){3}", device)
    if not addresses:
        raise CameraDeviceError("the device in the config has no IP address (a host name cannot be used)")

    # Extract credentials from the device URL, falling back to DVRIPCam's defaults
    # (admin / empty password) when the URL does not contain them
    def extractField(pattern, text, default):
        matches = re.findall(pattern, text)
        return matches[0] if matches else default

    if camera_user is None:
        camera_user = extractField(r'user=([^&]*)', device, 'admin')
    if camera_pwd is None:
        camera_pwd = extractField(r'password=([^&]*)', device, '')

    return addresses[0], camera_user, camera_pwd


def cameraControlV2(config, cmd, opts='', camera_user=None, camera_pwd=None, raise_errors=False):
    """High-level entry point that uses config to figure out IP and path.

    The camera credentials are taken from the device URL in the config by default
    (e.g. rtsp://192.168.42.10:554/user=admin&password=&channel=1&stream=0.sdp).
    The camera_user/camera_pwd arguments, if given, override the config values.

    With raise_errors, every failure is raised as a CameraControlError (see cameraControl). Without it (the default,
    for the command line) failures are only logged, and the program ends if the device is not an IP camera.
    """

    try:
        camera_ip, camera_user, camera_pwd = cameraAccess(config, camera_user=camera_user, camera_pwd=camera_pwd)

    except CameraDeviceError as e:
        if raise_errors:
            raise

        log.info('Error: this utility only works with IP cameras, %s', e)
        sys.exit(1)

    # camera_settings_path is sanity checked in ConfigReader so no checks needed here
    cameraControl(camera_ip, camera_user, camera_pwd, cmd, opts, camera_settings_path=config.camera_settings_path,
        raise_errors=raise_errors)


if __name__ == '__main__':
    """Main function
    Args:
        command - the command you want to execute
        opts - optional list of fields and a value to pass to SetParam
    """

    # list of supported commands
    cmd_list = [
        'reboot', 'GetHostname', 'GetSettings','GetDeviceInformation','GetNetConfig',
        'GetCameraParams','GetEncodeParams','SetParam','SaveSettings','LoadSettings',
        'SetColor','SetOSD','SetAutoReboot','GetIP','GetAutoReboot','CloudConnection',
        'CameraTime','SwitchMode','UpgradeFirmware','CheckModes'
    ]
    opthelp = (
        'optional parameters for SetParam for example Camera ElecLevel 70 \n'
        'will set the AE Ref to 70.\n To see possibilities, execute GetSettings first. '
        'Call a function with no parameters to see the possibilities'
    )

    usage = "Available commands " + str(cmd_list) + '\n' + opthelp
    parser = argparse.ArgumentParser(
        description='Controls CMS-Compatible IP camera',
        usage=usage
    )
    parser.add_argument(
        'command',
        metavar='command',
        type=str,
        nargs=1,
        help=' | '.join(cmd_list)
    )
    parser.add_argument(
        'options',
        metavar='opts',
        type=str,
        nargs='*',
        help=opthelp
    )

    parser.add_argument(
        '-c', '--config',
        nargs=1,
        metavar='CONFIG_PATH',
        type=str,
        help="Path to a config file which will be used instead of the default one."
    )

    parser.add_argument(
        '-u', '--user',
        type=str,
        default=None,
        help="Camera username (overrides the user in the config device URL)."
    )

    parser.add_argument(
        '-p', '--password',
        type=str,
        default=None,
        help="Camera password (overrides the password in the config device URL)."
    )

    # NOTE: no '-i' short form on purpose. Firmware-side ISP control forwards
    # daemon args verbatim (isp_ctl `manual`/`auto` use -a/-d/-i/-e, where
    # -i = ISP-digital gain). A '-i' short form here would let argparse swallow
    # the daemon's `-i <val>` as the camera IP, silently dropping it.
    parser.add_argument(
        '--ip',
        type=str,
        default=None,
        help="Control a camera directly by its IP address, with no RMS config "
             "(e.g. --ip 192.168.42.10). Mutually exclusive with --config; "
             "--user/--password override the default admin / empty credentials."
    )

    cml_args = parser.parse_args()
    cmd = cml_args.command[0]
    if cml_args.options is not None:
        opts = cml_args.options
    else:
        opts = ''

    if cmd not in cmd_list:
        log.info('Error: command "%s" not supported', cmd)
        exit(1)

    if (cmd == 'CheckModes') and ((cml_args.ip is None) or (cml_args.config is None)):

        # The check uses this module, so it can only be imported here
        from RMS.CameraModeSupport import checkCamera, checkStationCamera, SUPPORTED, NOT_SUPPORTED

        if cml_args.ip is not None:
            check = checkCamera(cml_args.ip, cml_args.user if cml_args.user is not None else 'admin',
                cml_args.password if cml_args.password is not None else '', './camera_settings.json')
        else:
            config = cr.loadConfigFromDirectory(cml_args.config, 'notused')
            check = checkStationCamera(config, camera_user=cml_args.user, camera_pwd=cml_args.password)

        log.info('Switching the camera between day and night is %s', check)

        # Exit code for scripts: 0 is supported, 1 is not supported and 2 is not known
        exit({SUPPORTED: 0, NOT_SUPPORTED: 1}.get(check.status, 2))

    if cml_args.ip is not None:
        # Standalone mode: drive the camera directly by IP, with no RMS config.
        # --user/--password override the defaults (admin / empty).
        if cml_args.config is not None:
            log.info('Error: --ip and --config are mutually exclusive.')
            exit(1)
        camera_user = cml_args.user if cml_args.user is not None else 'admin'
        camera_pwd = cml_args.password if cml_args.password is not None else ''
        cameraControl(cml_args.ip, camera_user, camera_pwd, cmd, opts)

    else:
        # Load the config file and drive the camera its device URL points at.
        config = cr.loadConfigFromDirectory(cml_args.config, 'notused')
        cameraControlV2(config, cmd, opts, camera_user=cml_args.user, camera_pwd=cml_args.password)


"""Known Field mappings
These are available in Guides/imx2910config-maps.md

To set these values pass split at the dot if there is one, then call SetParam
eg
  SetParam ExposureParam Level 0
  SetParam DayNightColor 0
Decimals will be converted to hex strings if necessary.
"""
