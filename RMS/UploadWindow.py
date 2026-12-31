""" Daily time window of the uploads (the options upload_window and upload_window_timezone). """

from __future__ import print_function, division, absolute_import

import datetime
import logging
import re
import time

# dateutil comes with matplotlib. It has its own copy of the time zone data for systems without one, and it works on
#   all supported Python versions (zoneinfo needs Python 3.9)
from dateutil import tz


# Get the logger from the main module
log = logging.getLogger("rmslogger")


# Minutes in a day
DAY_MINUTES = 24*60

# How far ahead the next change of the window is searched (days). A window of an hour which does not exist on the day
#   when the daylight saving time starts opens only on the day after
SEARCH_DAYS = 3


def parseWindow(text):
    """ Parse the text of the upload window.

    Arguments:
        text: [str] Start and end in hours and minutes, e.g. "22:00-06:00". The end can be 24:00.

    Return:
        (start, end): [tuple] Minutes from midnight.

    Raises:
        ValueError: The text is not a window.
    """

    match = re.match(r'^(\d{1,2}):(\d{2})\s*-\s*(\d{1,2}):(\d{2})$', text.strip())
    if match is None:
        raise ValueError("it is not in the form 22:00-06:00")

    start_hour, start_minute, end_hour, end_minute = [int(value) for value in match.groups()]
    start = 60*start_hour + start_minute
    end = 60*end_hour + end_minute

    if (start_minute > 59) or (end_minute > 59) or (start >= DAY_MINUTES) or (end > DAY_MINUTES):
        raise ValueError("there is no such time of the day")

    if start == end:
        raise ValueError("the start and the end are the same")

    return start, end


def findTimezone(name):
    """ Find a time zone.

    Arguments:
        name: [str] "local" for the time zone of the computer, "utc", or a name such as America/Toronto.

    Return:
        [tzinfo] The time zone, None for the time zone of the computer.

    Raises:
        ValueError: There is no such time zone.
    """

    if name.lower() == "local":
        return None

    if name.lower() == "utc":
        return tz.tzutc()

    try:
        zone = tz.gettz(name)
    except Exception:
        zone = None

    # Texts such as UTC+3 or Toronto5 are read as rules, with a sign which is easily misunderstood
    if (zone is None) or isinstance(zone, tz.tzstr):
        raise ValueError("there is no time zone with the name '{:s}'".format(name))

    return zone


def formatMinutes(minutes):
    """ Format the minutes from midnight as a time of the day.

    Arguments:
        minutes: [int] Minutes from midnight.

    Return:
        [str] Hours and minutes, e.g. "06:00".
    """

    return "{:02d}:{:02d}".format(*divmod(minutes, 60))


class UploadWindow(object):
    """ Tells if files can be uploaded now. The times are those which a clock on the wall in the chosen time zone
        shows, so the window follows the daylight saving time. A value which can not be used gives a warning, and the
        files are uploaded at any time.
    """

    def __init__(self, window_text='', timezone_name='local'):
        """
        Keyword arguments:
            window_text: [str] Start and end of the window, e.g. "22:00-06:00". Empty by default, any time.
            timezone_name: [str] Time zone of the window: "local" (default) for the one of the computer, "utc", or a
                name such as America/Toronto.
        """

        self.window_text = (window_text or '').strip()
        self.timezone_name = (timezone_name or '').strip() or 'local'

        # Start and end in minutes from midnight, None for any time
        self.start = None
        self.end = None
        self.zone = None

        if not self.window_text:
            return

        try:
            start, end = parseWindow(self.window_text)
            self.zone = findTimezone(self.timezone_name)

        except ValueError as e:
            log.warning("The upload window is not used, files are uploaded at any time! Check upload_window '{:s}' and "
                "upload_window_timezone '{:s}' in the config file: {}".format(self.window_text, self.timezone_name, e))
            return

        # A window from midnight to midnight is any time
        if end - start != DAY_MINUTES:
            self.start = start
            self.end = end


    def isSet(self):
        """ Check if the uploads are limited to a window.

        Return:
            [bool] False if files are uploaded at any time.
        """

        return self.start is not None


    def wallTime(self, now):
        """ The date and time in the time zone of the window.

        Arguments:
            now: [float] Unix time (s).

        Return:
            [datetime] The date and time with the time zone.
        """

        return datetime.datetime.fromtimestamp(now, datetime.timezone.utc).astimezone(self.zone)


    def isOpen(self, now=None):
        """ Check if files can be uploaded.

        Keyword arguments:
            now: [float] Unix time (s), None (default) for the present time.

        Return:
            [bool] True inside of the window, or when there is no window.
        """

        if not self.isSet():
            return True

        wall = self.wallTime(time.time() if now is None else now)
        minute = 60*wall.hour + wall.minute

        # A window with the end before the start goes over midnight
        if self.start < self.end:
            return self.start <= minute < self.end

        return (minute >= self.start) or (minute < self.end)


    def nextTime(self, is_open, now=None):
        """ Find when the window is open or closed next.

        Arguments:
            is_open: [bool] True to find when it is open, False to find when it is closed.

        Keyword arguments:
            now: [float] Unix time (s), None (default) for the present time.

        Return:
            [float] Unix time (s), which is now if the window is in this state already. None if there is no such time
                in the next days.
        """

        now = time.time() if now is None else now
        if self.isOpen(now) == is_open:
            return now

        # The window changes at full minutes. Trying each of them needs no rules for the change of the clocks
        minute_start = 60*(now//60)
        for i in range(1, SEARCH_DAYS*DAY_MINUTES + 1):
            if self.isOpen(minute_start + 60*i) == is_open:
                return minute_start + 60*i

        return None


    def nextClosing(self, now=None):
        """ Find the end of the present window, or of the next one if the window is closed now.

        Keyword arguments:
            now: [float] Unix time (s), None (default) for the present time.

        Return:
            [float] Unix time (s), None if there is no window or no such time in the next days.
        """

        opening = self.nextTime(True, now=now) if self.isSet() else None

        return None if opening is None else self.nextTime(False, now=opening)


    def describe(self, now=None):
        """ Describe the window for the log: in its time zone and in UTC, with the present time in this zone, as many
            stations run on UTC and the time zone of the computer may not be the expected one.

        Keyword arguments:
            now: [float] Unix time (s), None (default) for the present time.

        Return:
            [str] The description.
        """

        if not self.isSet():
            return "Upload window: not set, files are uploaded at any time"

        now = time.time() if now is None else now
        wall = self.wallTime(now)

        # The same window in UTC, with the present offset of the time zone
        offset = int(wall.utcoffset().total_seconds()//60)
        start_utc, end_utc = [formatMinutes((minutes - offset) % DAY_MINUTES) for minutes in (self.start, self.end)]

        opening = self.nextTime(True, now=now)
        if self.isOpen(now):
            state = "open now"
        elif opening is None:
            state = "closed now"
        else:
            state = "closed now and opens at {:s} UTC".format(
                datetime.datetime.fromtimestamp(opening, datetime.timezone.utc).strftime("%Y-%m-%d %H:%M"))

        return "Upload window: {:s}-{:s} in the time zone '{:s}' ({:s}), which is {:s}-{:s} UTC at present. The time " \
            "of the computer in this zone is {:s}, the window is {:s}".format(formatMinutes(self.start),
            formatMinutes(self.end), self.timezone_name, wall.tzname() or "no name", start_utc, end_utc,
            wall.strftime("%Y-%m-%d %H:%M"), state)
