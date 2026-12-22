""" In continuous capture the FF files are written while the camera is in the night mode. They have to cover at least
    the period of the standard capture, which only runs at night, or a station would lose the start and the end of every
    night by switching to continuous capture.
"""

from __future__ import print_function, division, absolute_import

import types
from datetime import datetime, timedelta

import pytest

from RMS.CaptureDuration import captureDuration
from RMS.CaptureModeSwitcher import captureModeAt, daySavesNothing, lastNightToDaySwitch
from RMS.Formats.ObservationSummary import getObservationDurationContinuous, getObservationDurationNightTime


# Time (s) from the change of the mode until the camera is confirmed: the end of the block of frames (10 s), the probe
#   and the commands (20 s), the reboot of the camera (120 s), and the probe and the connection after it (30 s)
SWITCH_TIME = 180


def site(latitude, continuous=True):
    """ A station at the given latitude. """

    return types.SimpleNamespace(latitude=latitude, longitude=15.0, elevation=100, continuous_capture=continuous,
        capture_wait_seconds=0)


def standardNights(latitude):
    """ The periods of the standard capture through a year.

    Arguments:
        latitude: [float] Latitude of the station (deg).

    Return:
        [list] (start, end) of the capture, every fifth day. Polar days and nights are left out.
    """

    nights = []
    for day in range(0, 365, 5):

        noon = datetime(2026, 1, 1, 11) + timedelta(days=day)
        start, duration = captureDuration(latitude, 15.0, 100, current_time=noon)

        if isinstance(start, datetime) and (start - noon < timedelta(days=1)):
            nights.append((start, start + timedelta(seconds=duration)))

    return nights


@pytest.mark.parametrize("latitude", [0, 25, 45, 55, 60, 61.5, 66, 78, -35, -78])
def test_night_mode_covers_the_standard_capture(latitude):
    """ The night mode begins early enough for the switch of the camera before every standard capture, lasts through
        all of it, and the day mode only begins after its end. Above 57.6 deg there was no night in the summer at all.
    """

    config = site(latitude)
    nights = standardNights(latitude)
    assert len(nights) >= 20

    for start, end in nights:

        daytime, day_start, polar = captureModeAt(config, start - timedelta(seconds=SWITCH_TIME))

        # There is no change to the day mode if the Sun stays below the height of the switch for the whole day
        assert (not daytime) and (polar in (None, 'night')), start
        assert (day_start is None) or (day_start > end)


def test_sun_between_the_two_heights():
    """ At 61.5 deg in June the Sun goes below the height of the switch but not below that of the standard capture: a
        short night, without an error, and the day mode follows.
    """

    config = site(61.5)
    start, _ = captureDuration(61.5, 15.0, 100, current_time=datetime(2026, 6, 21, 11))
    assert start > datetime(2026, 6, 23)

    daytime, night_start, polar = captureModeAt(config, datetime(2026, 6, 21, 11))
    assert daytime and (polar is None)

    daytime, day_start, polar = captureModeAt(config, night_start + timedelta(seconds=30))
    assert (not daytime) and (polar is None)
    assert timedelta(0) < day_start - night_start < timedelta(hours=3)


@pytest.mark.parametrize("latitude", [0, 45, 60])
def test_users_of_the_switch_follow_it(latitude):
    """ The cut of the timelapse and the observation summary use the same night as the switcher. """

    config = site(latitude)
    start, end = standardNights(latitude)[20]
    middle = start + (end - start)/2

    _, day_start, _ = captureModeAt(config, middle)

    # The night timelapse ends at the change to the day mode
    sunrise, cutoff = lastNightToDaySwitch(config, whenUtc=day_start + timedelta(minutes=30))
    assert abs((sunrise - day_start).total_seconds()) < 2
    assert cutoff > sunrise

    # The summary expects the FF files of the whole night mode, more than those of the standard capture
    night_start, duration, night_end = getObservationDurationContinuous(config, middle)
    assert abs((night_end - day_start).total_seconds()) < 2
    assert captureModeAt(config, night_start - timedelta(seconds=5))[0]
    assert not captureModeAt(config, night_start + timedelta(seconds=5))[0]
    assert duration > getObservationDurationNightTime(config, start - timedelta(minutes=30))[1]


@pytest.mark.parametrize("continuous, frames, video, backend, nothing", [
    (True, False, False, 'gst', True), (True, False, True, 'cv2', True), (True, True, False, 'gst', False),
    (True, False, True, 'gst', False), (False, False, False, 'gst', False)])
def test_day_without_anything_to_save(continuous, frames, video, backend, nothing):
    """ The capture by day needs the single frames, or the raw video of the GStreamer capture. """

    config = types.SimpleNamespace(continuous_capture=continuous, save_frames=frames, raw_video_save=video,
        media_backend=backend)

    assert daySavesNothing(config) == nothing
