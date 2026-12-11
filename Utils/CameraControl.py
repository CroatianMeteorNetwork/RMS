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

    API details : https://oppf.xmcsrv.com/#/api?md=readProtocol

"""

import sys
import os

import ipaddress as ip
import binascii
import socket
import time
import argparse
import json
import pprint
import re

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
        if cam.login():
            break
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
    # Param.[0] fields stored as integers (not hex strings)
    intfields = [
        'AeSensitivity','Day_nfLevel','DncThr','ElecLevel','IRCUTMode',
        'IrcutSwap','InfraredSwap','Night_nfLevel','Level','AutoGain','Gain'
    ]
    styleFlds = ('typedefault','type1','type2')

    # ParamEx.[0] integer fields
    paramex_intfields = [
        'AeMeansure','AutomaticAdjustment','CorridorMode','Dis',
        'Ldc','LowLuxMode','PreventOverExpo','SoftPhotosensitivecontrol',
        'LightRestrainLevel'
    ]
    # ParamEx.[0] hex string fields
    paramex_hexfields = ['ExposureTime']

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

    elif fld == 'DayNightSwitch':
        subfld = opts[2]
        val = int(opts[3])
        fldToSet = 'Camera.ParamEx.[0].' + fld
        log.info('Set {}.{} to {}'.format(fldToSet, subfld, val))
        cam.set_info(fldToSet, {subfld: val})

    # Other ParamEx.[0] fields (int and hex)
    elif fld in paramex_intfields:
        val = int(opts[2])
        log.info('Set Camera.ParamEx.[0].{} to {}'.format(fld, val))
        cam.set_info("Camera.ParamEx.[0]", {fld: val})

    elif fld in paramex_hexfields:
        val = int(opts[2])
        val = "0x%8.8X" % val
        log.info('Set Camera.ParamEx.[0].{} to {}'.format(fld, val))
        cam.set_info("Camera.ParamEx.[0]", {fld: val})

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
        # other Param.[0] fields do not have subfields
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


class CameraControlError(RuntimeError):
    """A camera control command did not take effect.

    Raised on the OpenIPC (:9600) path so that a caller which retries on failure -- the
    day/night switcher, the init sequence -- actually sees the failure. Before, every
    failure was only logged and the caller reported success: on 2026-12-11 four cameras
    answered the sunrise switch with ERROR, RMS logged "Successfully switched camera mode
    to day", and they stayed on the night exposure all day.
    """


class CameraUnreachableError(CameraControlError):
    """The camera's control server did not answer at all (nothing was applied)."""


def ispReplyFailed(resp):
    """True if a :9600 reply reports a failure.

    The control server's contract is that every failure reply contains the word ERROR
    (in capitals; 'HistError' in a healthy `query` reply does not count). No reply at
    all is a failure too.
    """
    return resp is None or re.search(r'\bERROR\b', resp) is not None


def ispControl(camera_ip, cmd_line, port=9600, timeout=5, quiet=False):
    """Send a command to the isp_ctl TCP daemon running on the camera.

    The isp_ctl daemon listens for one text command per TCP connection,
    sends the response, then closes. This provides true ISP manual
    exposure/gain control that DVRIP cannot achieve.

    Args:
        camera_ip (str): Camera IP address
        cmd_line (str): Command to send (e.g. "query", "manual -a 2048", "auto")
        port (int): TCP port (default 9600)
        timeout (int): Socket timeout in seconds
        quiet (bool): Do not log a failed connection (for callers that poll)

    Returns:
        str: Response text from isp_ctl, or None on error
    """
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(timeout)
        s.connect((camera_ip, port))
        # 'time ntp host' -> the RMS host, resolved to the local IP the kernel actually uses to
        # reach THIS camera (getsockname on the connected socket). Subnet-agnostic: we never need
        # to know the host address in advance, and it works whatever the camera's image version.
        _p = cmd_line.split()
        if len(_p) >= 3 and _p[0] == 'time' and _p[1] == 'ntp' and _p[2] == 'host':
            _p[2] = s.getsockname()[0]
            cmd_line = ' '.join(_p)
        s.sendall((cmd_line + "\n").encode())
        s.shutdown(socket.SHUT_WR)
        chunks = []
        while True:
            data = s.recv(4096)
            if not data:
                break
            chunks.append(data)
        s.close()
        return b"".join(chunks).decode(errors="replace")
    except Exception as e:
        if not quiet:
            log.error("isp_ctl connection to %s:%d failed: %s", camera_ip, port, e)
        return None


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


def waitForCameraOnline(camera_ip, timeout=240, settle=8):
    """Wait for a camera to answer on the DVRIP port again after a reboot.

    Used to settle whether a firmware upgrade actually took: the upgrade
    protocol does not reliably confirm itself, so the real test is that the
    camera boots and its application starts serving again.

    Port 34567 is a good liveness check specifically because it is served by the
    application, not the bootloader -- when the application is dead the camera
    answers on 12901 instead and 34567 stays shut.

    Arguments:
        camera_ip: [str] Address of the camera.

    Keyword arguments:
        timeout: [int] Seconds to wait for it to return. 240 by default.
        settle: [int] Seconds to wait before polling, so we do not catch the
            camera still up on the old firmware. 8 by default.

    Return:
        [bool] True if the camera answered again within the timeout.
    """
    sleep(settle)

    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            s = socket.create_connection((camera_ip, 34567), timeout=3)
            s.close()
            return True

        except OSError:
            sleep(3)

    return False


def _is_coupler_bin(path):
    """A Coupler (XM -> science) bin: a DVRIP zip that burns a kernel + rootfs."""
    import zipfile
    try:
        names = zipfile.ZipFile(path).namelist()
    except Exception:
        return False
    return "uImage.img" in names and "rootfs.img" in names


def upgradeFirmware(cam, firmware_path, skip_confirm=False):
    """Upgrade the camera firmware via the DVRIP protocol.

    Args:
        cam: The camera object (must be logged in)
        firmware_path: Path to the firmware .bin file
        skip_confirm: If True, skip the confirmation prompt

    Returns:
        True on success, False on failure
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
    if not skip_confirm and not sys.stdin.isatty():
        # without a terminal the prompt below can never be answered (it used to sit
        # there until killed); refuse at once instead
        log.error("No terminal to confirm on: re-run with --yes to upgrade non-interactively.")
        return False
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

    # Stop dvrip's keep-alive timer for the duration of the transfer.
    #
    # login() starts a threading.Timer that re-sends a KeepAlive every 20 s on
    # the SAME socket the firmware upload uses. A transfer takes far longer than
    # that, so the timer fires mid-upload, writes a KeepAlive into the middle of
    # the binary stream and then tries to JSON-decode whatever comes back --
    # firmware packets start with 0xFF, which surfaces as
    #   UnicodeDecodeError: 'utf-8' codec can't decode byte 0xff
    # from a background thread.
    #
    # The noise is the lesser problem. The thread also consumes replies the
    # upload loop is waiting for, which can swallow the camera's own completion
    # response -- including the Ret 515 confirmation. Whether it lands at a bad
    # moment depends on file size and camera timing, which is why upgrade
    # results looked erratic between runs.
    #
    # There is nothing to keep alive during an upgrade: the camera reboots at
    # the end and the session goes with it.
    if getattr(cam, 'alive', None) is not None:
        try:
            cam.alive.cancel()
            log.info("Paused the keep-alive timer for the transfer.")
        except Exception as e:
            log.warning("Could not stop the keep-alive timer: %s", e)

    try:
        # Increase socket timeout — camera needs time to prepare flash for writing
        old_timeout = cam.socket.gettimeout()
        cam.socket.settimeout(30)
        result = cam.upgrade(firmware_path, packetsize=0x8000, vprint=progress_callback)

        # cam.upgrade() ends in one of two ways and they do NOT mean the same
        # thing:
        #
        #   dict with Ret 515 - the camera explicitly confirmed the upgrade
        #   None              - the connection ended with no confirmation
        #
        # None happens both when the camera reboots before it gets round to
        # sending 515 (which is fine) and when it drops the transfer partway
        # (which is not). Treating None as success is why upgrade results looked
        # inconsistent: a flash that was never confirmed reported exactly the
        # same as one that was. So None is treated as "unconfirmed" and settled
        # by waiting for the camera to come back.
        #
        # Note the Ret values printed during the transfer are just progress,
        # not a completion status. (They also used to repeat or show a value
        # the camera never sent, because dvrip's completion loop logged a stale
        # variable -- fixed upstream in OpenIPC/python-dvr, which requirements.txt
        # now pins to.)
        confirmed = False

        if isinstance(result, dict):
            ret_code = result.get('Ret', -1)
            if ret_code == 515:
                log.info("Camera confirmed the upgrade (Ret 515).")
                confirmed = True
            elif ret_code in [512, 513, 514]:
                error_msgs = {
                    512: "Upgrade not started",
                    513: "Data errors during transfer",
                    514: "Upgrade failed"
                }
                log.error("Firmware upgrade FAILED: %s (code %d)",
                          error_msgs.get(ret_code, "Unknown error"), ret_code)
                log.error("The camera kept its existing firmware.")
                return False
            else:
                log.error("Upgrade returned unexpected code %d - treating as failed.",
                          ret_code)
                return False

        elif result is not None:
            log.error("Unexpected upgrade result: %s", result)
            return False

        else:
            log.warning("Transfer ended without a confirmation from the camera.")
            log.warning("That is normal if it rebooted early, but it has to be verified.")

        # Either way, the camera is the authority on whether this worked.
        log.info("Waiting for the camera to come back online...")
        back = waitForCameraOnline(cam.ip)

        if back:
            if confirmed:
                log.info("Firmware upgrade successful - camera confirmed it and is back online.")
            else:
                log.info("Camera is back online after the upgrade.")
                log.info("The upgrade was not confirmed over the wire. Verify with "
                         "GetDeviceInformation - its Build Time is stamped from the "
                         "image, so it should now match the build you flashed.")
            log.info("Remember: push 'SwitchMode init' now. Config stored on the "
                     "camera is not replaced by the new image's defaults.")
            return True

        log.error("Camera did not come back online within the timeout.")
        log.error("Do not power-cycle it yet - it may still be writing flash.")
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

    # Loop over each command array in the specified mode
    failed = []
    for param in modes[mode_name]:
        cmd = param[0]
        opts = param[1:]

        # Avoid calling "SwitchMode" from within switchMode
        if cmd == "SwitchMode":
            log.warning("Ignoring SwitchMode command inside JSON to prevent recursion.")
            continue

        # Pass everything else directly to dvripCall.
        # Guard each entry: without this, a single unsupported command aborts the
        # whole loop and every later setting is silently skipped. That happened
        # with a 5-element DayNightSwitch entry against a build of this file that
        # had no handler for it, which dropped the last 7 settings of "init"
        # (IRCUTMode, IrcutSwap, Night_nfLevel, RejectFlicker, WhiteBalance,
        # PictureFlip, PictureMirror) behind one generic error line.
        try:
            dvripCall(cam, cmd, opts)
        except Exception as e:
            failed.append((param, e))
            log.error('Skipping %s %s: %s', cmd, opts, e)

    if failed:
        log.error('%d of %d "%s" commands failed:', len(failed), len(modes[mode_name]), mode_name)
        for param, e in failed:
            log.error('    %s -> %s', param, e)
    else:
        log.info('All %d "%s" commands applied', len(modes[mode_name]), mode_name)


# Config groups RestoreDefault resets by default: everything the App exposes
# EXCEPT NetWork (resetting it changes the IP and drops the camera) and Ability
# (read-only device capabilities). 'RestoreDefault all' adds NetWork.
DEFAULT_RESTORE_GROUPS = [
    'General', 'Encode', 'Camera', 'Detect', 'Alarm', 'Storage', 'Comm',
    'System', 'AVEnc', 'fVideo', 'Uart', 'Record', 'ChannelTitle',
    'VideoWidget', 'Simplify', 'Guide', 'Snap', 'Consumer', 'OtherFunction',
]


def restoreDefault(cam, groups):
    """Reset camera configuration groups to factory defaults over DVRIP.

    Sends the XM SysManager command OPDefaultConfig (message code 1450 -- the
    same code family as OPMachine/reboot, disambiguated by the JSON Name). The
    payload is a list of top-level config groups and the reset is scoped to
    exactly those groups; other config (and the firmware) is left alone. The
    camera App restarts (~30-60 s) to apply the defaults.

    NOTE: a firmware flash does NOT reset config -- persistent settings live in
    jffs2 and survive flashing. This DVRIP reset is the way to restore factory
    config independent of which firmware image is installed.

    NOTE: including 'NetWork' resets the IP to the factory default, which drops
    the camera off its current address.

    Args:
        cam: a logged-in DVRIPCam
        groups (list[str]): config groups to reset
    """
    if not groups:
        log.info("RestoreDefault: no config groups specified, nothing to do")
        return
    if 'NetWork' in groups:
        log.warning("RestoreDefault includes 'NetWork': the IP will reset to the "
                    "factory default and the camera will drop off %s", cam.ip)
    resp = cam.set_command("OPDefaultConfig", groups, 1450)
    log.info("RestoreDefault sent for %d group(s): %s", len(groups), ", ".join(groups))
    log.info("The camera App will now restart to apply defaults (~30-60 s).")
    if resp:
        log.info("Response: %s", resp)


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
        # RMS updates STOCK firmware only. Moving a camera to the science (OpenIPC)
        # firmware and back is camflash's job (a separate tool: it keeps the camera's MAC
        # and IP, gates untested paths and logs every operation), so a science image or a
        # Coupler bin is refused here rather than half-handled.
        if firmware_path.lower().endswith((".tgz", ".tar.gz")) or _is_coupler_bin(firmware_path):
            log.error("%s is a science-firmware image. RMS does not convert cameras; use camflash with\n"
                      "the science image (.tgz) -- it builds this camera's own Coupler bin:\n"
                      "  camflash to-science %s <science.tgz> --commit", firmware_path, cam.ip)
            return
        upgradeFirmware(cam, firmware_path, skip_confirm)
        return

    elif cmd in ISP_COMMANDS:
        # ISP-daemon (:9600) commands. Normally reached via the login-free fast
        # path in cameraControl(); handled here too so a logged-in DVRIP session
        # can still dispatch them. Delegates to the shared ispCall().
        #   IspQuery                 -> query
        #   IspManual -a 2048 -e 500 -> manual ...
        #   IspAuto  --max-again N   -> auto ...
        #   Isp wb unity | Isp gamma 0.5 | Isp status  (verbatim; empty->status)
        ispCall(cam.ip, cmd, opts)
        return

    elif cmd == 'RestoreDefault':
        # Reset config groups to factory defaults via OPDefaultConfig (App restarts).
        #   RestoreDefault            -> DEFAULT_RESTORE_GROUPS (keeps NetWork/IP)
        #   RestoreDefault all        -> default groups + NetWork (resets the IP!)
        #   RestoreDefault G1 G2 ...  -> exactly those groups
        if opts and str(opts[0]).lower() == 'all':
            groups = DEFAULT_RESTORE_GROUPS + ['NetWork']
        elif opts:
            groups = list(opts)
        else:
            groups = DEFAULT_RESTORE_GROUPS
        restoreDefault(cam, groups)
        return

    elif cmd == 'IspQuery':
        resp = ispControl(cam.ip, "query")
        if resp:
            log.info(resp.rstrip())
        return

    elif cmd == 'IspManual':
        # opts: ["-a", "2048", "-e", "500", ...]
        resp = ispControl(cam.ip, "manual " + " ".join(opts))
        if resp:
            log.info(resp.rstrip())
        return

    elif cmd == 'IspAuto':
        # opts: ["--max-again", "4096", ...] or empty for full auto
        resp = ispControl(cam.ip, "auto " + " ".join(opts))
        if resp:
            log.info(resp.rstrip())
        return

    elif cmd == 'Isp':
        # Generic pass-through to the isp_ctl/hisp_ctl daemon on :9600.
        # Forward all opts verbatim, e.g. Isp wb unity | Isp wb 512 256 256 |
        # Isp gain 4096 | Isp ae | Isp status | Isp drc off. Empty -> status.
        resp = ispControl(cam.ip, " ".join(opts) if opts else "status")
        if resp:
            log.info(resp.rstrip())
        return

    # -- If we get here, command is not recognized:
    else:
        log.error("Unrecognized command '%s' in dvripCall. Options were: %s", cmd, opts)
        log.info('System Info')
        ugi = cam.get_upgrade_info()
        log.info(ugi['Hardware'])
        return


# Commands served by the isp_ctl/hisp_ctl daemon on :9600. These need only the
# camera IP -- they never use the DVRIP session -- so they must NOT be gated
# behind a DVRIP login. OpenIPC cameras have no DVRIP service at all, and even
# on XM firmware this skips a needless DVRIP connect for a pure-ISP command.
ISP_COMMANDS = {'Isp', 'IspQuery', 'IspManual', 'IspAuto'}


def ispCall(camera_ip, cmd, opts):
    """Dispatch an ISP-daemon (:9600) command without any DVRIP session.

    Single source of truth for the Isp* command family, shared by the DVRIP
    dispatcher (dvripCall) and the login-free fast path in cameraControl().

    Return:
        [bool] True if the camera took the command, False if there was no reply or the
            reply reports an ERROR.
    """
    if not opts:
        opts = []
    if cmd == 'IspQuery':
        line = "query"
    elif cmd == 'IspManual':
        line = "manual " + " ".join(opts)
    elif cmd == 'IspAuto':
        line = "auto " + " ".join(opts)
    else:  # 'Isp' -- generic verbatim pass-through; empty -> query (both daemons)
        line = " ".join(opts) if opts else "query"
    resp = ispControl(camera_ip, line)
    if ispReplyFailed(resp):
        log.error("Camera %s refused '%s': %s", camera_ip, line,
                  resp.strip() if resp else "no reply")
        return False
    if resp:
        log.info(resp.rstrip())
    return True


# ---------------------------------------------------------------------------
# OpenIPC control path
#
# Our science cameras run OpenIPC with our own venc (majestic disabled), so they
# have NEITHER DVRIP (that is XM firmware) NOR a live ONVIF service. The only
# programmable control channel is our isp_ctl daemon on :9600. This layer maps
# the DVRIP-style setup verbs RMS already uses onto that daemon so the existing
# camera_settings.json provisioning + day/night switch work unchanged on OpenIPC.
# ---------------------------------------------------------------------------

def ispReachable(camera_ip, timeout=2, quiet=False):
    """True if the isp_ctl/hisp_ctl daemon answers on :9600 (OpenIPC science cam)."""
    r = ispControl(camera_ip, "query", timeout=timeout, quiet=quiet)
    return bool(r) and ("Exposure" in r or "AGain" in r or "AE Route" in r)


def _openipc_setparam(o):
    """Map a DVRIP 'SetParam <group> <field...> <value>' onto an isp_ctl line,
    or ('ACK', reason) for params with no OpenIPC equivalent (baked at flash /
    handled structurally). o = [group, field..., value]."""
    if len(o) < 2:
        return ('ACK', 'SetParam: too few args')
    grp = o[0]
    val = str(o[-1])
    field = ' '.join(str(x) for x in o[1:-1])
    key = (grp + ' ' + field).strip()
    kl = key.lower()
    on = val in ('1', 'on', 'true', 'True', 'yes')
    mapping = {
        'encode video resolution':      'encode set resolution %s' % val,
        'encode video fps':             'encode set fps %s' % val,
        'encode video bitrate':         'encode set bitrate %s' % val,
        'encode video bitratecontrol':  'encode set rc %s' % val,
        'encode video compression':     'encode set compression %s' % val,
        'camera pictureflip':           'flip %s' % ('on' if on else 'off'),
        'camera picturemirror':         'mirror %s' % ('on' if on else 'off'),
    }
    if kl in mapping:
        return mapping[kl]
    if kl == 'camera daynightcolor':
        # OpenIPC camera_settings.json: DayNightColor 1 = day/colour, 2 = night
        return 'ircut %s' % ('day' if val in ('0', '1') else 'night')
    if kl == 'camera whitebalance':
        return 'wb %s' % ('auto' if val == '2' else 'unity')
    return ('ACK', 'SetParam %s=%s (n/a on OpenIPC / baked at flash)' % (key, val))


def _openipc_line_for(cmd, opts):
    """Translate a DVRIP-style (cmd, opts) into an isp_ctl :9600 command line.
    Returns a line string, or ('ACK', reason) for a safe no-op, or None if the
    verb is handled elsewhere (Isp*/SwitchMode) or unknown."""
    o = [str(x) for x in (opts if opts else [])]
    if cmd == 'CameraTime':
        if o and o[0] == 'get':
            return 'time get'
        # RTC-less board: set the live clock from the host; NTP persists it.
        return 'time set %d' % int(time.time())
    if cmd == 'SetAutoReboot':
        spec = o[0] if o else ''
        parts = spec.split(',')
        day = (parts[0].lower() if parts and parts[0] else '')
        hour = parts[1] if len(parts) > 1 else '0'
        if day in ('never', 'off', ''):
            return 'autoreboot off'
        return 'autoreboot everyday %s' % hour
    if cmd == 'SetOSD':
        return 'osd %s' % (o[0] if o else 'off')
    if cmd == 'CloudConnection':
        return 'cloud %s' % (o[0] if o else 'off')
    if cmd == 'reboot':
        return 'reboot'
    if cmd == 'SetColor':
        # b,c,s,h,g,a -> map saturation (0..100) onto isp satu (0..255).
        try:
            s = int(o[0].split(',')[2])
            return 'satu %d' % max(0, min(255, int(round(s * 255 / 100.0))))
        except Exception:
            return ('ACK', 'SetColor: unparseable, ignored')
    if cmd == 'SetParam':
        return _openipc_setparam(o)
    return None


def openipcCall(camera_ip, cmd, opts, camera_settings_path='./camera_settings.json'):
    """Execute one camera-control command on an OpenIPC science camera (:9600).

    Raises CameraControlError if the camera did not take the command: no reply
    (CameraUnreachableError) or a reply that reports an ERROR.
    """
    if cmd in ISP_COMMANDS:
        if not ispCall(camera_ip, cmd, opts):
            if not ispReachable(camera_ip, quiet=True):
                raise CameraUnreachableError("no reply from %s:9600" % camera_ip)
            raise CameraControlError("camera refused %s %s" % (cmd, " ".join(opts or [])))
        return
    if cmd == 'SwitchMode':
        mode = opts if isinstance(opts, str) else (opts[0] if opts else None)
        if not mode:
            log.error("No mode specified for SwitchMode.")
            return
        openipcSwitchMode(camera_ip, mode, camera_settings_path)
        return

    mapped = _openipc_line_for(cmd, opts)
    if mapped is None:
        log.warning("OpenIPC: command '%s' not supported on this camera; ignored", cmd)
        return
    if isinstance(mapped, tuple) and mapped[0] == 'ACK':
        log.info("OpenIPC: %s (ack)", mapped[1])
        return
    resp = ispControl(camera_ip, mapped)
    if resp is None:
        raise CameraUnreachableError("no reply from %s:9600 to '%s'" % (camera_ip, mapped))
    if ispReplyFailed(resp):
        raise CameraControlError("camera refused '%s': %s" % (mapped, resp.strip()))
    if resp:
        log.info(resp.rstrip())


def _waitForControlServer(camera_ip, timeout=60, poll=3):
    """Wait until the :9600 control server answers again. True if it did."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        if ispReachable(camera_ip, quiet=True):
            return True
        sleep(poll)
    return False


def openipcSwitchMode(camera_ip, mode_name, path='./camera_settings.json'):
    """Login-free day/night/init mode switch for OpenIPC cameras.

    Mirrors switchMode() but dispatches each command through openipcCall (:9600)
    instead of DVRIP. Each command is guarded so one unsupported line does not
    abort the whole mode.

    A command that restarts the encoder (a changed resolution, flip or mirror) also
    restarts the camera's control server, which is then away for some seconds; a command
    that gets no reply is therefore sent once more after the server answers again.

    Raises CameraControlError if any command failed, AFTER the whole mode has been sent,
    so the caller does not report a mode the camera is not in.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError("Camera settings file '{}' not found.".format(path))
    with open(path, 'r') as f:
        modes = json.load(f)
    if mode_name not in modes:
        avail = [k for k in modes if not str(k).startswith('_')]
        raise ValueError("Mode '{}' not found in '{}'. Available modes: {}"
                         .format(mode_name, path, avail))
    failed = []
    for param in modes[mode_name]:
        cmd = param[0]
        opts = param[1:]
        if cmd == "SwitchMode":
            log.warning("Ignoring SwitchMode command inside JSON to prevent recursion.")
            continue
        try:
            try:
                openipcCall(camera_ip, cmd, opts, path)
            except CameraUnreachableError:
                log.info("No reply to %s %s; waiting for the control server on %s ...",
                         cmd, opts, camera_ip)
                if not _waitForControlServer(camera_ip):
                    raise
                openipcCall(camera_ip, cmd, opts, path)
        except Exception as e:
            failed.append((param, e))
            log.error('Failed %s %s: %s', cmd, opts, e)
    if failed:
        log.error('%d of %d "%s" commands failed:', len(failed), len(modes[mode_name]), mode_name)
        for param, e in failed:
            log.error('  %s: %s', param, e)
        raise CameraControlError('%d of %d "%s" commands failed on %s (first: %s -> %s)'
                                 % (len(failed), len(modes[mode_name]), mode_name, camera_ip,
                                    failed[0][0], failed[0][1]))
    log.info('All %d "%s" commands applied', len(modes[mode_name]), mode_name)


def cameraControl(camera_ip, camera_user, camera_pwd, cmd, opts='', camera_settings_path='./camera_settings.json'):
    """CameraControl - main entry point to the module

    Args:
        camera_ip (string): IPAddress of camera in dotted form eg 192.168.1.10
        camera_user: username to login
        camera_pwd: password of user
        cmd (string): Command to be executed
        opts (array of strings): Optional array of field, subfield and value for the SetParam command

    Raises CameraControlError for a SwitchMode that did not reach the camera at all, or
    that an OpenIPC camera did not fully apply. Other commands only log, as before.
    """
    # ISP-daemon commands go straight to :9600 with no DVRIP login. This is what
    # makes runtime ISP control work on OpenIPC cameras (no DVRIP service), and
    # avoids a needless DVRIP connect for a pure-ISP command on XM cameras.
    if cmd in ISP_COMMANDS:
        ispCall(camera_ip, cmd, opts)
        return

    # Firmware transport. Flashing science (OpenIPC) cameras, and converting cameras
    # between stock and science, is NOT in RMS: it lives in camflash, a separate tool,
    # because brick-capable code in a shared, branch-switched RMS checkout is how a
    # pre-fix flasher ran against a production camera on 2026-09-19. RMS keeps the
    # DVRIP updater for stock firmware and the OpenIPC control path.
    def _firmware_transport(ip):
        import socket
        for port, name in ((34567, "xm"), (22, "openipc")):
            sk = socket.socket(); sk.settimeout(3)
            try:
                sk.connect((ip, port)); sk.close(); return name
            except Exception:
                sk.close()
        return None
    if cmd == 'DetectFirmware':
        log.info('Firmware transport on %s: %s', camera_ip, _firmware_transport(camera_ip))
        return
    if cmd == 'UpgradeFirmware' and _firmware_transport(camera_ip) == 'openipc':
        log.error("%s runs the science (OpenIPC) firmware. RMS does not flash those; use camflash:\n"
                  "  camflash to-science %s <image.tgz> --commit   (newer science image)\n"
                  "  camflash to-stock   %s <stock.bin> --commit   (back to stock)", camera_ip, camera_ip, camera_ip)
        return
    # XM cameras: fall through to the DVRIP upgrade path below

    # Process the IP camera control command. cam.login() returns False on some
    # failures but RAISES (dvrip.SomethingIsWrongWithCamera) when the DVRIP port
    # is refused -- which is exactly the OpenIPC case -- so treat both the same.
    cam = dvr.DVRIPCam(camera_ip, user=camera_user, password=camera_pwd)
    logged_in = False
    try:
        logged_in = cam.login()
    except Exception:
        logged_in = False
    if logged_in:
        try:
            dvripCall(cam, cmd, opts, camera_settings_path)
        except Exception as e:
            log.error("Error executing command: %s", e)
            log.error("This command may not be supported.")
        cam.close()
        return
    try:
        cam.close()
    except Exception:
        pass

    # DVRIP unavailable -> OpenIPC science camera (our venc, majestic off)?
    # Route the command to the :9600 control surface instead.
    if ispReachable(camera_ip):
        log.info("DVRIP unavailable on %s; using OpenIPC (:9600) control", camera_ip)
        try:
            openipcCall(camera_ip, cmd, opts, camera_settings_path)
        except Exception as e:
            log.error("OpenIPC command error: %s", e)
            # A mode switch that did not go through must not look like one that did:
            # the callers (day/night switcher, init) retry only when this raises.
            if cmd == 'SwitchMode':
                raise
    else:
        log.info("Failure. Could not connect (no DVRIP, no isp_ctl on :9600).")
        if cmd == 'SwitchMode':
            raise CameraUnreachableError(
                "could not connect to %s (no DVRIP, no isp_ctl on :9600)" % camera_ip)


def cameraControlV2(config, cmd, opts='', camera_user=None, camera_pwd=None):
    """High-level entry point that uses config to figure out IP and path.

    The camera credentials are taken from the device URL in the config by default
    (e.g. rtsp://192.168.42.10:554/user=admin&password=&channel=1&stream=0.sdp).
    The camera_user/camera_pwd arguments, if given, override the config values.
    """

    if str(config.deviceID).isdigit():
        log.info('Error: this utility only works with IP cameras')
        exit(1)
    # extract IP from config file
    camera_ip = re.findall(r"[0-9]+(?:\.[0-9]+){3}", config.deviceID)[0]

    # Extract credentials from the device URL, falling back to DVRIPCam's defaults
    # (admin / empty password) when the URL does not contain them
    def extractField(pattern, text, default):
        matches = re.findall(pattern, text)
        return matches[0] if matches else default

    if camera_user is None:
        camera_user = extractField(r'user=([^&]*)', config.deviceID, 'admin')
    if camera_pwd is None:
        camera_pwd = extractField(r'password=([^&]*)', config.deviceID, '')

    # camera_settings_path is sanity checked in ConfigReader so no checks needed here
    cameraControl(camera_ip, camera_user, camera_pwd, cmd, opts, camera_settings_path=config.camera_settings_path)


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
        'CameraTime','SwitchMode','UpgradeFirmware',
        'DetectFirmware',
        'IspQuery','IspManual','IspAuto','Isp',
        'RestoreDefault'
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

    # NOTE: no '-i' short form on purpose. The Isp pass-through forwards unknown
    # args (parse_known_args -> extra) verbatim to the isp_ctl daemon, and the
    # daemon's `manual`/`auto` use -a/-d/-i/-e (-i = ISP-digital gain). A '-i'
    # short form here would let argparse swallow the daemon's `-i <val>` as the
    # camera IP, silently dropping it (e.g. `Isp manual -a 1024 -i 1024 -e 30`).
    parser.add_argument(
        '--ip',
        metavar='IP',
        type=str,
        default=None,
        help="Control a camera directly by its IP address, with no RMS config "
             "(e.g. --ip 192.168.42.10). Mutually exclusive with --config; "
             "--user/--password override the default admin / empty credentials."
    )

    cml_args, extra = parser.parse_known_args()
    cmd = cml_args.command[0]
    if cml_args.options is not None:
        opts = cml_args.options + extra
    else:
        opts = extra if extra else ''

    if cmd not in cmd_list:
        log.info('Error: command "%s" not supported', cmd)
        exit(1)

    if cml_args.ip is not None:
        # Standalone mode: drive the camera directly by IP, with no RMS config.
        # --user/--password override the defaults (admin / empty).
        if cml_args.config is not None:
            log.info('Error: --ip and --config are mutually exclusive.')
            exit(1)
        camera_user = cml_args.user if cml_args.user is not None else 'admin'
        camera_pwd = cml_args.password if cml_args.password is not None else ''
        try:
            cameraControl(cml_args.ip, camera_user, camera_pwd, cmd, opts)
        except CameraControlError as e:
            log.error("FAILED: %s", e)
            exit(1)

    else:
        # Load the config file and drive the camera its device URL points at.
        config = cr.loadConfigFromDirectory(cml_args.config, 'notused')
        try:
            cameraControlV2(config, cmd, opts, camera_user=cml_args.user, camera_pwd=cml_args.password)
        except CameraControlError as e:
            log.error("FAILED: %s", e)
            exit(1)


"""Known Field mappings
These are available in Guides/imx2910config-maps.md

To set these values pass split at the dot if there is one, then call SetParam
eg
  SetParam ExposureParam Level 0
  SetParam DayNightColor 0
Decimals will be converted to hex strings if necessary.
"""
