""" The value "auto" of the options continuous_capture and switch_camera_modes.

    With "auto" a station captures around the clock and switches its camera between the day and night settings if the
    camera supports it and if there is enough disk space for the frames of the day. Otherwise it captures only at night.

    The decision must not change back and forth, and the camera must never be left in its day mode at night. So the result
    of the check of the camera is remembered, and a camera which is just not reachable does not change it.
"""

from __future__ import print_function, division, absolute_import

import copy
import os
import time

import Utils.CameraControl as cc
from RMS.CameraModeSupport import checkStationCamera, readRecord, stationRecordPath, writeRecord, SUPPORTED
from RMS.CaptureModeSwitcher import daySavesNothing
from RMS.DeleteOldObservations import availableSpace, nextNightSpaceNeeded
from RMS.Logger import getLogger


# Get the logger from the main module
log = getLogger("rmslogger")


# Results of the check which say nothing against a camera which has worked before: it is not reachable at the moment or
#   refuses the login. After this time (s) without a contact the camera is no longer taken to be supported
CONTACT_CODES = ('no_connection', 'login', 'error')
MAX_TIME_WITHOUT_CONTACT = 3*86400

# Results of a camera which has settings of the day. They are expected if RMS switches it
DAY_CODES = ('day_mode', 'between_modes')

# Length of a long night (s), for the disk space
LONG_NIGHT = 14*3600

# Size of the frames of one day (GB) for a 1280x720 camera, as in nextNightSpaceNeeded, and the days which are on the
#   disk if the frames are deleted after the timelapse was made
FRAMES_DAY_GB = 3.0
FRAMES_DAYS = 2

# Additional free space (GB) which is needed to turn the capture by day on, but not to keep it on, so that the mode of
#   a station whose disk is nearly full does not change every day
SPACE_MARGIN_GB = 5.0


def cameraSupport(config, now=None):
    """ Decide if the camera of the station can be switched between day and night, from the present check of the camera
        and from what is remembered of the earlier ones.

    Arguments:
        config: [Config] RMS config object.

    Keyword arguments:
        now: [float] Unix time. The current time by default.

    Return:
        (supported, reason): [tuple]
            - supported: [bool]
            - reason: [str] Text for the log.
    """

    if now is None:
        now = time.time()

    check = checkStationCamera(config)

    try:
        camera_ip = cc.cameraAccess(config)[0]
    except cc.CameraDeviceError:
        camera_ip = None

    record_path = stationRecordPath(config, 'camera_support')
    record = readRecord(record_path)

    # What is remembered only counts for the same camera
    same_camera = (record.get('camera') == camera_ip) \
        and ((check.serial is None) or (record.get('serial') in (None, check.serial)))

    # If RMS has switched the camera to its day settings, it has to put the night settings back
    switch_record = readRecord(stationRecordPath(config, 'camera_mode'))
    day_mode_by_rms = (switch_record.get('mode') == 'day') and (switch_record.get('camera') == camera_ip) \
        and (same_camera or (not record))

    # Time of the last contact during a capture
    last_switch = (switch_record.get('time') or 0) if (switch_record.get('camera') == camera_ip) else 0

    known = (same_camera and bool(record.get('supported'))) or day_mode_by_rms
    no_contact_since = None
    supported = False
    reason = check.reason

    if check.status == SUPPORTED:
        supported = True

    elif known and (check.code in CONTACT_CODES):

        # This check only runs at the start of a capture, but the camera is also switched twice a day while it runs
        no_contact_since = max(record.get('no_contact_since') or now, last_switch)
        supported = (now - no_contact_since) < MAX_TIME_WITHOUT_CONTACT
        reason = "the camera was supported earlier, but {}".format(check.reason)

    elif known and (check.code in DAY_CODES):
        supported = True
        reason = "the camera was found to be supported earlier"

    # Settings changed by somebody while the camera had its day settings: the night settings still have to be put back
    elif day_mode_by_rms and (check.code == 'tuned'):
        supported = True
        reason = "RMS has switched the camera to its day mode and will put the night mode back, but {}".format(
            check.reason)

    writeRecord(record_path, {'camera': camera_ip, 'serial': check.serial or (record.get('serial') if same_camera
        else None), 'supported': supported, 'no_contact_since': no_contact_since if supported else None,
        'continuous': bool(record.get('continuous')) if same_camera else False})

    return supported, reason


def directorySize(path):
    """ Size of the files in a directory. Files which are deleted in the meantime are left out.

    Arguments:
        path: [str] Path to the directory.

    Return:
        [int] Size in bytes.
    """

    size = 0
    for root, _, file_names in os.walk(path):
        for file_name in file_names:
            try:
                size += os.lstat(os.path.join(root, file_name)).st_size
            except OSError:
                pass

    return size


def missingSpace(config, running):
    """ Disk space which is missing to capture around the clock.

    Arguments:
        config: [Config] RMS config object.
        running: [bool] The station already captures around the clock.

    Return:
        [float] Missing space in GB, 0 or less if there is enough.
    """

    gb = 1024**3

    # The space for a long night, with the frames and the raw video of a whole day
    day_config = copy.copy(config)
    day_config.continuous_capture = True
    needed = nextNightSpaceNeeded(day_config, LONG_NIGHT)

    # The frames and videos of the other days which are kept
    frame_days = FRAMES_DAYS if (config.frame_cleanup == 'delete') else max(FRAMES_DAYS, config.frame_days_to_keep)
    needed += (frame_days - 1)*FRAMES_DAY_GB*gb*config.width*config.height/(1280*720)

    if config.raw_video_save:
        no_video_config = copy.copy(day_config)
        no_video_config.raw_video_save = False
        video_day = nextNightSpaceNeeded(day_config, 0) - nextNightSpaceNeeded(no_video_config, 0)
        needed += (max(1, config.video_days_to_keep) - 1)*video_day

    if not running:
        needed += SPACE_MARGIN_GB*gb

    # The oldest nights are deleted if the space is needed, so they count as free. A disk which is in use for long is
    #   always nearly full with them
    data_dir = os.path.expanduser(config.data_dir)
    available = availableSpace(data_dir)
    for directory in (config.captured_dir, config.frame_dir, config.video_dir):

        # Going through all the files takes time on a small computer
        if available >= needed:
            break

        available += directorySize(os.path.join(data_dir, directory))

    return (needed - available)/gb


def resolveAutoModes(config, now=None):
    """ Turn the capture by day and the switching of the camera on or off if their options are set to "auto". Nothing is
        done for options which are set to true or false.

    Arguments:
        config: [Config] RMS config object. The attributes continuous_capture and switch_camera_modes are set.

    Keyword arguments:
        now: [float] Unix time. The current time by default.
    """

    # The switching has no effect if the station only captures at night
    if not (config.continuous_capture_auto or (config.switch_camera_modes_auto and config.continuous_capture)):
        return

    record_path = stationRecordPath(config, 'camera_support')
    day_config = copy.copy(config)
    day_config.continuous_capture = True

    try:
        ### Decide ###

        if config.continuous_capture_auto and daySavesNothing(day_config):
            enabled, reason = False, "nothing would be saved by day, as save_frames is off"

        elif not (config.switch_camera_modes or config.switch_camera_modes_auto):
            enabled, reason = False, "switch_camera_modes is off, so the images of the day would be overexposed"

        else:
            enabled, reason = cameraSupport(config, now=now)

            if enabled and config.continuous_capture_auto:
                missing = missingSpace(config, bool(readRecord(record_path).get('continuous')))
                if missing > 0:
                    enabled, reason = False, "{:.0f} GB of disk space are missing for the images of the day".format(
                        missing)

        ### ###

    # An optional feature must not stop the capture at night
    except Exception as e:
        log.warning("The decision about the capture by day failed", exc_info=True)
        enabled, reason = False, repr(e)


    if config.switch_camera_modes_auto:
        config.switch_camera_modes = enabled

    if config.continuous_capture_auto:

        config.continuous_capture = enabled

        # Remember the decision for the disk space and for the status of the station
        writeRecord(record_path, dict(readRecord(record_path), continuous=enabled))

        if enabled:
            log.info("continuous_capture is auto: capturing by day and at night, {}".format(reason))
        else:
            log.info("continuous_capture is auto: capturing only at night, because {}".format(reason))

    else:
        log.info("switch_camera_modes is auto: the camera is {}, {}".format(
            "switched between day and night" if enabled else "not switched", reason))


def capturesByDay(config):
    """ Tell if the station captures by day, also for a program which only has the config file of the station.

    Arguments:
        config: [Config] RMS config object.

    Return:
        [bool] For the value "auto" the last decision of the capture.
    """

    if getattr(config, 'continuous_capture_auto', False):
        record = readRecord(stationRecordPath(config, 'camera_support'))
        return bool(config.continuous_capture or record.get('continuous'))

    return bool(getattr(config, 'continuous_capture', False))
