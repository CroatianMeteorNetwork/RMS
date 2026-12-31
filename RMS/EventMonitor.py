# RPi Meteor Station
# Copyright (C) 2026
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.

from __future__ import print_function, division, absolute_import


import os
import sys
import shutil
import tempfile
import datetime
import time
import dateutil
import glob
import sqlite3
import multiprocessing
import threading
import socket
import signal
import copy
import uuid
import random
import string

from RMS.Astrometry.ApplyAstrometry import xyToRaDecPP, correctVignetting, extinctionCorrectionApparentToTrue
from matplotlib import pyplot as plt
from RMS.Routines.MaskImage import loadMask
from Utils.FOVSkyMap import plotFOVSkyMap

if sys.version_info[0] < 3:

    import urllib2

    # Fix Python 2 SSL certs
    try:
        import os, ssl
        if (not os.environ.get('PYTHONHTTPSVERIFY', '') and
            getattr(ssl, '_create_unverified_context', None)): 
            ssl._create_default_https_context = ssl._create_unverified_context
    except:
        # Print the error
        print("Error: {}".format(sys.exc_info()[0]))

else:
    import urllib.request


import numpy as np

import RMS.ConfigReader as cr
import json

from RMS.Formats.CALSTARS import readCALSTARS
from RMS.Astrometry.Conversions import datetime2JD, geo2Cartesian, altAz2RADec, vectNorm, raDec2Vector, \
    trueRaDec2ApparentAltAz
from RMS.Astrometry.Conversions import latLonAlt2ECEF, AER2LatLonAlt, AEH2Range, ECEF2AltAz, ecef2LatLonAlt, jd2Date
from RMS.Astrometry.ApplyAstrometry import raDecToXYPP
from RMS.Logger import getLogger, getLoggingQueue, initChildProcess
from RMS.Math import angularSeparationVect, angularSeparationDeg
from RMS.DeleteOldObservations import EVENT_ARCHIVE_DIR, availableSpace, nextNightSpaceNeeded
from RMS.Formats.FFfile import convertFRNameToFF
from RMS.Formats.Platepar import Platepar
from RMS.UploadManager import uploadSFTP
from Utils.StackFFs import stackFFs
from Utils.FRbinViewer import view
from Utils.BatchFFtoImage import batchFFtoImage
from RMS.CaptureDuration import captureDuration
from RMS.Misc import sanitise, RmsDateTime, getRmsRootDir, mkdirP, AtomicFlag, setParentDeathSignal, \
    exitIfParentGone, startParentWatch
from RMS.Formats.FFfile import read
from matplotlib.dates import DateFormatter

# Import Cython functions
import pyximport
pyximport.install(setup_args={'include_dirs':[np.get_include()]})

log = getLogger("rmslogger")
EM_RAISE = False

# Seconds EventMonitor.stop() waits for the process to finish its current check before terminating it
EVENT_MONITOR_STOP_TIMEOUT = 120

# Seconds a download of the event watchlist may take. A server which accepts the connection and never answers
#   would otherwise hold up the monitor forever
EVENT_MONITOR_URL_TIMEOUT = 60

# Seconds the whole download of the event watchlist may take, so a server which keeps sending a few bytes before
#   every timeout can not hold up the monitor either
EVENT_MONITOR_DOWNLOAD_DEADLINE = 120

# Upload attempts made within one check. Uploads which still fail are tried again at the next check, so a failing
#   server never keeps the monitor asleep for hours
EVENT_MONITOR_UPLOAD_ATTEMPTS_PER_CHECK = 3

# Number of checks which may try one event (its upload failed, or the check itself did) before the monitor gives up
#   on it, so an event which can not be uploaded is not assembled again and again. With the delays between the
#   upload attempts and the default check interval of 30 min this is about 33 hours, so an event outlasts a night
#   without internet. Files which can not be assembled, e.g. on a full disk, are tried only once
EVENT_MONITOR_MAX_TRIES = 48

# Seconds to wait for the upload server to accept a connection, before the files of an event are assembled
EVENT_MONITOR_CONNECT_TIMEOUT = 30

# Heartbeat of the monitor process: updated at every step of a check and every EVENT_MONITOR_HEARTBEAT_INTERVAL s
#   of a wait. SupervisedEventMonitor restarts a monitor whose heartbeat is older than twice the check interval
#   plus EVENT_MONITOR_STALE_MARGIN s, which covers the download timeout and the longest single step of a check
#   (assembling and uploading the files of one event, up to 1000 MB)
EVENT_MONITOR_HEARTBEAT_INTERVAL = 60
EVENT_MONITOR_STALE_MARGIN = 3600

# Restarts of a monitor which died or hung (SupervisedEventMonitor): at most EVENT_MONITOR_RESTART_MAX restarts
#   within a rolling window of EVENT_MONITOR_RESTART_WINDOW s, each after a wait which starts at
#   EVENT_MONITOR_RESTART_BACKOFF s and doubles with every restart in the window. The process is checked every
#   EVENT_MONITOR_WATCHDOG_INTERVAL s
EVENT_MONITOR_RESTART_MAX = 3
EVENT_MONITOR_RESTART_WINDOW = 3600.0
EVENT_MONITOR_RESTART_BACKOFF = 30.0
EVENT_MONITOR_WATCHDOG_INTERVAL = 60.0

# Longest wait (s) of stop() for a restart in progress (ending the old process, opening the database and starting
#   the new one). A stop which waited longer goes on, and the restart stops the new monitor when it is done
EVENT_MONITOR_RESTART_LOCK_TIMEOUT = 60.0

"""

# Reference event

# Required

# Either

EventTime                : 20230821_110845	#Time as YYYYMMDD_HHMMSS
TimeTolerance (s)        : 20			    #Width of time to take
EventLat (deg +N)        : -33			    #Event start latitude
EventLon (deg +E)        : 116.0		    #Event start longitude
EventHt (km)             : 100			    #Event height in km
CloseRadius(km)          : 10			    #Radius of stations to trajectory which must upload information for time
FarRadius (km)           : 1000			    #Radius of stations to trajectory which must upload if trajectory passed through field of view

#Either
EventLat2Std (deg)       : 1.0			    #Event end latitude standard deviation
EventLon2 (deg +E)       : 116.0		    #Event end longitude
EventHt2 (km)            : 90			    #Event height standard deviation

#Or
EventAzim                : 45			    #Azimuth from North +E from point of view of object
EventElev		         : 20			    #Elevation as perceived by observer on ground, hence always +ve

#Or

# Atria 
Ra			            : 252.17
Dec		                : -69.07
JDStart			        : 2454424.25
JDEnd			        : 2453771.29
END

#Optional
EventCartStd		     : 10000		    #Event start cartesian standard deviation (m)
EventCart2Std		     : 10000		    #Event end cartesian standard deviation (m)
RequireFR                : 0                #If not zero only upload if a file FR*.bin exists 

#Optional - not preferred as sensitive to different latitudes
EventLatStd (deg)	     : 1.0			    #Event start latitude polar standard deviation
EventLonStd (deg)	     : 1.0		        #Event start longitude polar standard deviation
EventLat2 (deg +N)       : -31			    #Event end latitude
EventLon2Std (deg)	     : 1.0			    #Event end longitude standard deviation
Suffix                   : event            #Free text suffix to the uploaded archive

END						                    #Event delimiter - everything after this is associated with a new event

"""

""" Automatically uploads data files based on search specification information given on a website. """

# Thread of the last download of the watchlist (see downloadWatchlist())
_watchlist_download = None


def downloadWatchlist(url, timeout=None, deadline=None):
    """ Download the event watchlist, within a bounded time.

    Arguments:
        url: [str] Address of the watchlist.

    Keyword arguments:
        timeout: [float] Longest wait for the connection and for every read (s). EVENT_MONITOR_URL_TIMEOUT if None.
        deadline: [float] Longest time of the whole download (s). EVENT_MONITOR_DOWNLOAD_DEADLINE if None.

    Return:
        [list of str] Lines of the watchlist.
    """

    if timeout is None:
        timeout = EVENT_MONITOR_URL_TIMEOUT
    if deadline is None:
        deadline = EVENT_MONITOR_DOWNLOAD_DEADLINE

    # Download in a thread, as urlopen() reads the response headers before it returns and a server which sends
    #   them slowly is not caught by the read timeout. At the deadline its connection is closed, which ends it
    global _watchlist_download

    # Start no new download while one which was left behind still runs, so slow servers can not pile up threads
    #   and connections
    if (_watchlist_download is not None) and _watchlist_download.is_alive():
        raise IOError("An earlier download of the watchlist is still running, skipping this one")

    result = {}
    sockets = []

    def download():
        try:
            result['lines'] = _downloadWatchlistBody(url, timeout, time.monotonic() + deadline, sockets)
        except Exception as e:
            result['error'] = e

    worker = threading.Thread(target=download, name='rms-watchlist-download')
    worker.daemon = True
    _watchlist_download = worker
    worker.start()
    worker.join(deadline)

    # Shut down the socket of a download which is still running, so its blocked read ends, its thread exits and
    #   the next check can connect again. Only shut down (the reading thread closes it), as a close could wait for
    #   the reader. The plain socket method is used also for an SSL socket, to leave its SSL state to the reader
    if worker.is_alive():
        for sock in list(sockets):
            try:
                socket.socket.shutdown(sock, socket.SHUT_RDWR)
            except Exception:
                log.debug("The socket of the watchlist download could not be shut down", exc_info=True)

        worker.join(5)

        raise IOError("The download of {} took longer than {:.0f} s".format(url, deadline))

    if 'error' in result:
        raise result['error']

    return result['lines']


def _downloadWatchlistBody(url, timeout, t_end, sockets):
    """ Open the watchlist and read it, giving up at the given time (see downloadWatchlist()).

    Arguments:
        url: [str] Address of the watchlist.
        timeout: [float] Longest wait for the connection and for every read (s).
        t_end: [float] Monotonic time (s) at which the download is given up.
        sockets: [list] The sockets of the download are added to it when they connect, so another thread can shut
            them down (Python 3).

    Return:
        [list of str] Lines of the watchlist.
    """

    if sys.version_info[0] < 3:
        response = urllib2.urlopen(url, timeout=timeout)

    else:

        # HTTP(S) handlers which record the socket of every connection they open. The socket itself is kept, as
        #   the response goes on reading from it after the connection has let it go
        class _Recorder(object):
            def do_open(self, http_class, req, **kwargs):
                def factory(host, **conn_kwargs):
                    conn = http_class(host, **conn_kwargs)

                    # Record the plain socket as soon as it is made, before a proxy tunnel or the SSL handshake
                    #   reads from it
                    create = getattr(conn, '_create_connection', None)
                    if create is not None:
                        def recordingCreate(*args, **create_kwargs):
                            sock = create(*args, **create_kwargs)
                            sockets.append(sock)
                            return sock

                        conn._create_connection = recordingCreate

                    # Record the socket the connection ends up with (the SSL socket for HTTPS)
                    connect = conn.connect

                    def recordingConnect():
                        connect()
                        sockets.append(conn.sock)

                    conn.connect = recordingConnect
                    return conn
                return super(_Recorder, self).do_open(factory, req, **kwargs)

        class _HTTPHandler(_Recorder, urllib.request.HTTPHandler):
            """ HTTP handler which records the sockets of its connections. """

        handlers = [_HTTPHandler()]

        # HTTPS only where Python has SSL support
        if hasattr(urllib.request, 'HTTPSHandler'):

            class _HTTPSHandler(_Recorder, urllib.request.HTTPSHandler):
                """ HTTPS handler which records the sockets of its connections. """

            handlers.append(_HTTPSHandler())

        opener = urllib.request.build_opener(*handlers)
        response = opener.open(url, timeout=timeout)

    # Read in chunks and give up at the deadline. read1() returns what one read of the socket brings, so a slow
    #   server can not hold a single read for long
    chunks = []
    try:
        while True:

            if time.monotonic() > t_end:
                raise IOError("The download of {} was given up at its deadline".format(url))

            if hasattr(response, 'read1'):
                chunk = response.read1(65536)
            else:
                chunk = response.read(65536)

            if not chunk:
                break

            chunks.append(chunk)

    finally:
        response.close()

    data = b"".join(chunks)
    if sys.version_info[0] >= 3:
        data = data.decode("utf-8")

    return data.splitlines()



def beatHeartbeat(heartbeat):
    """ Record the current time in the heartbeat of a monitor.

    Arguments:
        heartbeat: [multiprocessing.Value] Monotonic time (s) of the last sign of life, None for no heartbeat.
    """

    if heartbeat is not None:
        heartbeat.value = int(time.monotonic())


def waitWithHeartbeat(exit_flag, heartbeat, duration):
    """ Wait on the exit flag of a monitor, keeping its heartbeat current during the wait.

    Arguments:
        exit_flag: [AtomicFlag] Flag which ends the wait when it is set.
        heartbeat: [multiprocessing.Value] Heartbeat of the monitor, None for no heartbeat.
        duration: [float] Length of the wait (s).

    Return:
        [bool] True if the exit flag is set.
    """

    # Wait in steps no longer than the heartbeat interval, beating before each step
    remaining = duration
    while remaining > 0:

        beatHeartbeat(heartbeat)

        step = min(remaining, EVENT_MONITOR_HEARTBEAT_INTERVAL)
        if exit_flag.wait(step):
            return True

        remaining -= step

    beatHeartbeat(heartbeat)

    return exit_flag.is_set()


def _readProcStat(pid):
    """ Return the parent PID and the start time of a process from /proc (Linux).

    Arguments:
        pid: [int or str] PID of the process.

    Return:
        [tuple] (parent PID, start time in clock ticks since boot), or None if the process can not be read.
    """

    try:
        with open(os.path.join('/proc', str(pid), 'stat')) as f:
            stat = f.read()

        # The command name is in parentheses and can contain spaces. The fields after it start with the state
        #   (field 3); the parent PID is field 4 and the start time field 22
        fields = stat.rsplit(')', 1)[1].split()
        return int(fields[1]), int(fields[19])

    except (OSError, IOError, IndexError, ValueError):
        return None


def descendantProcesses(pid):
    """ Return all processes descended from a process (Linux, from /proc; none elsewhere).

    Arguments:
        pid: [int] PID of the process.

    Return:
        [dict] Start time (clock ticks since boot) of every descendant, keyed by its PID. The start time tells a
            process from a later one which reuses its PID.
    """

    try:
        names = os.listdir('/proc')
    except OSError:
        return {}

    # Map every process to its parent
    children = {}
    start_times = {}
    for name in names:
        if not name.isdigit():
            continue

        stat = _readProcStat(name)
        if stat is None:
            continue

        ppid, start_time = stat
        children.setdefault(ppid, []).append(int(name))
        start_times[int(name)] = start_time

    # Walk down from the process
    descendants = {}
    stack = [pid]
    while stack:
        for child in children.get(stack.pop(), []):
            descendants[child] = start_times[child]
            stack.append(child)

    return descendants


def killProcesses(processes):
    """ SIGKILL processes which still run, skipping any whose PID now belongs to a later process.

    Arguments:
        processes: [dict] Start time of every process to kill, keyed by its PID (see descendantProcesses()).
    """

    for pid, start_time in processes.items():

        # Only the same process (same start time) is killed
        stat = _readProcStat(pid)
        if (stat is None) or (stat[1] != start_time):
            continue

        try:
            os.kill(pid, getattr(signal, 'SIGKILL', 9))
        except OSError:
            log.debug("Process {} could not be killed".format(pid))



class EventContainer(object):

    """ Contains the specification of the search for an event.

    """
    def __init__(self, dt, lat, lon, ht):

        # Required parameters
        self.dt, self.time_tolerance = dt, 0
        self.lat, self.lat_std, self.lon, self.lon_std, self.ht, self.ht_std, self.cart_std = lat, 0, lon, 0, ht, 0, 0
        self.lat2, self.lat2_std, self.lon2, self.lon2_std, self.ht2, self.ht2_std, self.cart2_std = 0, 0, 0, 0, 0, 0, 0
        self.close_radius, self.far_radius = 0, 0
        self.require_FR = 0

        # Or trajectory information from the first point
        self.azim, self.azim_std, self.elev, self.elev_std, self.elev_is_max = 0, 0, 0, 0, False
        self.stations_required = ""
        self.respond_to = ""

        # For radec
        self.jd_start, self.jd_end = 0, 0
        self.ra, self.dec = 0, 0

        # These are internal control properties
        self.uuid = ""
        self.event_spec_type = 0
        self.files_uploaded = []
        self.time_completed = None
        self.observed_status = None
        self.processed_status = False

        self.start_distance, self.start_angle, self.end_distance, self.end_angle = 0, 0, 0, 0
        self.fovra, self.fovdec = 0, 0
        self.suffix = "event"

    def setValue(self, variable_name, value):
        """ Receive a name and value pair, and put them into this event.

        Arguments:
            variable_name: Name of the variable.
            value        : Value to be assigned.

        Return:
            Nothing
        """
        # Extract the variable name, truncate before any '(' used for units
        variable_name = variable_name.strip().split('(')[0].strip()

        if value == "":
            return

        # Mandatory parameters
        self.dt = value if "EventTime" == variable_name else self.dt
        self.time_tolerance = value if "TimeTolerance" == variable_name else self.time_tolerance
        self.lat = float(value) if "EventLat" == variable_name else self.lat
        self.lat_std = float(value) if "EventLatStd" == variable_name else self.lat_std
        self.lon = float(value) if "EventLon" == variable_name else self.lon
        self.lon_std = float(value) if "EventLonStd" == variable_name else self.lon_std
        self.ht = float(value) if "EventHt" == variable_name else self.ht
        self.ht_std = float(value) if "EventHtStd" == variable_name else self.ht_std
        self.cart_std = float(value) if "EventCartStd" == variable_name else self.cart_std
        if "RequireFR" == variable_name:
            if str(value) == "0" :
                self.require_FR = 0
            else:
                self.require_FR = 1

        # Radii
        self.close_radius = float(value) if "CloseRadius" == variable_name else self.close_radius
        self.far_radius = float(value) if "FarRadius" == variable_name else self.far_radius

        # Optional parameters, if trajectory is set by a start and an end
        self.lat2 = float(value) if "EventLat2" == variable_name else self.lat2
        self.lat2_std = float(value) if "EventLat2Std" == variable_name else self.lat2_std
        self.lon2 = float(value) if "EventLon2" == variable_name else self.lon2
        self.lon2_std = float(value) if "EventLon2Std" == variable_name else self.lon2_std
        self.ht2 = float(value) if "EventHt2" == variable_name else self.ht2
        self.ht2_std = float(value) if "EventHt2Std" == variable_name else self.ht2_std
        self.cart2_std = float(value) if "EventCart2Std" == variable_name else self.cart2_std

        # Radec and tle events
        if value is not None:
            self.jd_start = float(value) if "JDStart" == variable_name else self.jd_start
            self.jd_end = float(value) if "JDEnd" == variable_name else self.jd_end
            self.ra = float(value) if "Ra" == variable_name else self.ra
            self.dec = float(value) if "Dec" == variable_name else self.dec


        # Optional parameters for defining trajectory by a start point, and a direction
        if "EventAzim" == variable_name:
            self.azim = 0 if value is None else float(value)

        if "EventAzimStd" == variable_name:
            self.azim_std = 0 if value is None else float(value)

        if "EventElev" == variable_name:
            self.elev = 0 if value is None else float(value)

        if "EventElevStd" == variable_name:
            self.elev_std = 0 if value is None else float(value)

        # This code is used for reading event_watchlist.txt and database queries
        # Text stores as True, database stores as 0 and 1
        if "EventElevIsMax" == variable_name:
            self.elev_is_max = True if value == "True" or value == 1 else False

        # Control information
        self.stations_required = str(value) if "StationsRequired" == variable_name else self.stations_required
        self.uuid = str(value) if "uuid" == variable_name else self.uuid
        self.respond_to = str(value) if "RespondTo" == variable_name else self.respond_to

    def eventToString(self):

        """ Turn an event into a string.

        Arguments:

        Return:
            String representation of an event.
        """

        output = "# Required \n"
        output += ("EventTime                : {}\n".format(self.dt))
        output += ("TimeTolerance (s)        : {}\n".format(self.time_tolerance))
        output += ("EventLat (deg +N)        : {:3.2f}\n".format(self.lat))
        output += ("EventLatStd (deg)        : {:3.2f}\n".format(self.lat_std))
        output += ("EventLon (deg +E)        : {:3.2f}\n".format(self.lon))
        output += ("EventLonStd (deg)        : {:3.2f}\n".format(self.lon_std))
        output += ("EventHt (km)             : {:3.2f}\n".format(self.ht))
        output += ("EventHtStd (km)          : {:3.2f}\n".format(self.ht_std))
        output += ("EventCartStd (km)          : {:3.2f}\n".format(self.cart_std))
        output += ("CloseRadius(km)          : {:3.2f}\n".format(self.close_radius))
        output += ("FarRadius (km)           : {:3.2f}\n".format(self.far_radius))
        output += "\n"
        output += "# Optional second point      \n"
        output += ("EventLat2 (deg +N)       : {:3.2f}\n".format(self.lat2))
        output += ("EventLat2Std (deg)       : {:3.2f}\n".format(self.lat2_std))
        output += ("EventLon2 (deg +E)       : {:3.2f}\n".format(self.lon2))
        output += ("EventLon2Std (deg)       : {:3.2f}\n".format(self.lon2_std))
        output += ("EventHt2 (km)            : {:3.2f}\n".format(self.ht2))
        output += ("EventHtStd2 (km)         : {:3.2f}\n".format(self.ht2_std))
        output += ("EventCartStd2 (km)         : {:3.2f}\n".format(self.cart2_std))
        output += "\n"
        output += "# Or a trajectory instead    \n"
        output += ("EventAzim (deg +E of N)  : {:3.2f}\n".format(self.azim))
        output += ("EventAzimStd (deg)       : {:3.2f}\n".format(self.azim_std))
        output += ("EventElev (deg)          : {:3.2f}\n".format(self.elev))
        output += ("EventElevStd (deg):      : {:3.2f}\n".format(self.elev_std))
        output += ("EventElevIsMax           : {:3.2f}\n".format(self.elev_is_max))
        output += "\n"
        output += "# Control information        \n"
        output += ("StationsRequired         : {}\n".format(self.stations_required))
        output += ("uuid                     : {}\n".format(self.uuid))
        output += ("RespondTo                : {}\n".format(self.respond_to))
        output += "# Trajectory information     \n"
        output += ("Start Distance (km)      : {:3.2f}\n".format(self.start_distance/1000))
        output += ("Start Angle              : {:3.2f}\n".format(self.start_angle))
        output += ("End Distance (km)        : {:3.2f}\n".format(self.end_distance/1000))
        output += ("End Angle                : {:3.2f}\n".format(self.end_angle))
        output += "# RaDEC events     \n"
        output += ("JD_Start                 : {:3.2f}\n".format(self.jd_start))
        output += ("JD_End                   : {:3.2f}\n".format(self.jd_end))
        output += ("RA                       : {:3.2f}\n".format(self.ra))
        output += ("Dec                      : {:3.2f}\n".format(self.dec))

        output += "# Station information        \n"
        output += ("Field of view RA         : {:3.2f}\n".format(self.fovra))
        output += ("Field of view Dec        : {:3.2f}\n".format(self.fovdec))
        output += ("Suffix                   : {}\n".format(self.suffix))
        output += "\n"
        output += "END"
        output += "\n"
        return output

    def isReasonable(self):

        """ Check if self is reasonable.

        Arguments:

        Return:
            reasonable: [bool] The event is reasonable
        """

        reasonable = True
        if self.jd_start == 0 and self.jd_end == 0:
            reasonable = False if self.lat == "" else reasonable
            reasonable = False if self.lat is None else reasonable
            reasonable = False if self.lon == "" else reasonable
            reasonable = False if self.lon is None else reasonable
            reasonable = False if 0 < float(self.time_tolerance) > 300 else reasonable
            reasonable = False if self.close_radius > self.far_radius else reasonable
        else:
            reasonable = False if self.jd_end < self.jd_start else reasonable

        return reasonable

    def hasCartSD(self):

        """True if event contains any non-zero cartesian deviation parameters

        Return:
            [bool]

        """

        return self.cart_std != 0 or self.cart2_std != 0

    def hasPolarSD(self):

        """
        Event contains any non-zero polar deviation parameters

        Return:
            [bool]

        """

        sd_used = False
        sd_used = True if self.lat_std != 0 else sd_used
        sd_used = True if self.lon_std != 0 else sd_used
        sd_used = True if self.ht_std != 0 else sd_used
        sd_used = True if self.lat2_std != 0 else sd_used
        sd_used = True if self.lon2_std != 0 else sd_used
        sd_used = True if self.ht2_std != 0 else sd_used
        sd_used = True if self.azim_std != 0 else sd_used
        sd_used = True if self.elev_std != 0 else sd_used

        return sd_used

    def appendPopulation(self, population, population_size):

        """Append to a population identical copies of self event.

        Arguments:
            population: [list] population of events.
            population_size [int] size of population of events

        Return:
            population [list] population of events.

        """

        for pop_num in range(0, population_size):
            population.append(copy.copy(self))
        return population

    def eventToECEFVector(self):

        """
        Return ECEF vector (meters) representation of search trajectory.

        Return:
            [vector] ECEF vector.
        """

        v1 = latLonAlt2ECEFDeg(self.lat, self.lon, self.ht*1000)
        v2 = latLonAlt2ECEFDeg(self.lat2, self.lon2, self.ht2*1000)

        return [v1, v2]

    def applyCartesianSDToPoint(self, pt, std):

        """Apply random number from normal distribution to each component of a 3 dimension vector
        If this fails, just return the point.

        Arguments:
            pt: [vector] vector.
            std: [float] sigma to apply.

        Return:
            pt: [vector] vector.

        """

        try:
            return pt + np.random.normal(scale=std, size=3)
        except:
            return pt

    def applyCartesianSD(self, population, seed=None):

        """Apply standard deviation to the Cartesian coordinate of a population of trajectories
        Take the absolute value, in case a negative value was passed.

        Arguments:
            population: [list] population of events.

        Keyword arguments:
            seed: [int] seed for random number generation, if default None, the seed is randomised

        Return:
            population: [list] population of events.
        """

        if seed is not None:
            np.random.seed(seed)
        ecef_vector = self.eventToECEFVector()
        if self.hasCartSD():
            for tr in population:
                start_vect = self.applyCartesianSDToPoint(ecef_vector[0], abs(self.cart_std))
                end_vect = self.applyCartesianSDToPoint(ecef_vector[1], abs(self.cart2_std))
                tr.lat, tr.lon, tr.ht = ecefV2LatLonAlt(start_vect)
                tr.lat2, tr.lon2, tr.ht2 = ecefV2LatLonAlt(end_vect)

        return population

    def applyPolarSD(self, population, seed = None):


        """
        Apply standard deviation to the Polar coordinates of a population of trajectories
        This function can handle negative standard deviations.

        arguments:
            population: [list] of events.
            seed: optional, set the seed for the standard deviation generation.

        Return:
            population: [list] of events.

        """

        if seed is not None:
            np.random.seed(seed)

        for tr in population:
            tr.lat = tr.lat + np.random.normal(scale=1)*self.lat_std
            tr.lon = tr.lon + np.random.normal(scale=1)*self.lon_std
            tr.ht = tr.ht + np.random.normal(scale=1)*self.ht_std
            tr.lat2 = tr.lat2 + np.random.normal(scale=1)*self.lat2_std
            tr.lon2 = tr.lon2 + np.random.normal(scale=1)*self.lon2_std
            tr.ht2 = tr.ht2 + np.random.normal(scale=1)*self.ht2_std
            tr.azim = tr.azim + np.random.normal(scale=1)*self.azim_std
            tr.elev = tr.elev + np.random.normal(scale=1)*self.elev_std

        return population

    def hasAzEl(self):

        """Are polar end points non-zero for trajectory?

        Arguments:

        Return: [bool]
            True if end point latitudes or longitudes or heights are not zero.

        """

        azim_elev_definition = True
        azim_elev_definition = False if self.lon2 != 0 else azim_elev_definition
        azim_elev_definition = False if self.lat2 != 0 else azim_elev_definition
        azim_elev_definition = False if self.ht2 != 0 else azim_elev_definition

        return azim_elev_definition

    def limitAzEl(self, min_elev_hard, min_elev, prob_elev, max_elev):

        """Acts on self to correct any strange elevations.

        Arguments
            min_elev_hard: [float] minimum elevation considered reasonable.
            min_elev: [float] minimum elevation considered correct.
            prob_elev: [float] set any unreasonable elevations.
            max_elev: [float] maximum elevation considered reasonable.

        Return:
            Nothing.
        """

        # Detect, fix and log elevations outside range
        if min_elev < self.elev < max_elev:
            pass
        else:
            # If elevation is not within min_elev_hard and max_elev degrees set to prob_elev
            self.elev = self.elev if min_elev_hard < self.elev < max_elev else prob_elev

            # If elevation is min_elev_hard - min_elev degrees set to min_elev
            self.elev = min_elev if min_elev_hard < self.elev < min_elev else self.elev

    def limitHeights(self, obsvd_ht, min_lum_flt_ht, max_lum_flt_ht, gap):

        """Adjust default illuminated flight heights to match event specification. Leave a gap
        between the observation and the limit to allow accurate angles to be calculated.

        Arguments:
            obsvd_ht: [float] height of observation.
            min_lum_flt_ht: [float] minimum expected illuminated flight.
            max_lum_flt_ht: [float] maximum expected illuminated flight.
            gap : [float] minimum gap between the observed_bt and either of the limits.

        Return:
            min_lum_flt_ht: [float] minimum expected illuminated flight.
            max_lum_flt_ht: [float] maximum expected illuminated flight.
        """

        max_lum_flt_ht = obsvd_ht + gap if obsvd_ht >= (max_lum_flt_ht - gap) else max_lum_flt_ht
        min_lum_flt_ht = obsvd_ht - gap if obsvd_ht <= (min_lum_flt_ht + gap) else min_lum_flt_ht

        return min_lum_flt_ht, max_lum_flt_ht

    def getRanges(self, obs_lat, obs_lon, obs_ht, min_lum_flt_ht, max_lum_flt_ht):

        """For an event containing a trajectory specified with two lat,lon, heights, calculate the range from
        the observed point to the maximum luminous flight height, and to the minimum luminous flight height.

        Arguments:
            obs_lat : [float] latitude (degrees) of observed point.
            obs_lon : [float] longitude (degrees) of observed point.
            obs_ht : [float] height (meters) of observed point.
            min_lum_flt_ht: [float] height (meters) of minimum luminous flight.
            max_lum_flt_ht: [float] height (meters) of maximum luminous flight.

        Return:
            bwd_range : [float] range (meters) from observed point to maximum luminous height.
            fwd_range : [float] range (meters) from observed point to minimum luminous height.
        """

        # Find range to maximum heights in reverse trajectory direction
        bwd_range = AEH2Range(self.azim, self.elev, max_lum_flt_ht, obs_lat, obs_lon, obs_ht)

        # Find range to minimum height in forward trajectory direction.
        # This is done by reflecting the trajectory in a horizontal plane midway between obs_ht and min_lum_flt_ht
        # This simplifies the calculation, but introduces a small imprecision, caused by curvature of earth
        fwd_range = AEH2Range(self.azim, self.elev, obs_ht, obs_lat, obs_lon, min_lum_flt_ht)

        # Iterate to find accurate solution - limit iterations to 100, generally requires fewer than 10 iterations
        for n in range(100):
            self.lat2, self.lon2, ht2_m = AER2LatLonAlt(self.azim, 0 - self.elev, fwd_range, obs_lat, obs_lon, obs_ht)
            # Use trigonometry to estimate the error - vertical error is the opposite side to the elevation
            # so vertical error/sin(elev) gives the hypotenuse, which is the trajectory error
            traj_error = (ht2_m - min_lum_flt_ht)/np.sin(np.radians(self.elev))
            fwd_range = fwd_range + traj_error
            if traj_error < 1e-8:
                break

        return bwd_range, fwd_range

    def addElevationRange(self, population, ob_ev, min_elevation):

        """Take a single observed point on a trajectory, and a minimum elevation.
        Create a population of trajectories from the min_elevation through to observed elevation
        in steps of 1 degree.

        The trajectories pivot around the observed lat, lon and height, and this function checks that
        this point is close to all the produced trajectories.

        Arguments:
            population: [list] list of trajectories to append to.
            ob_ev: An observed event, specified as a lat (degrees), lon (degrees), ht (km) and elevation (degrees).
            min_elevation: [degrees] observed elevation, which will always be the minimum.

        Return:
            population: [list] list of trajectories.
        """


        ob_ev.azim, ob_ev.elev = ob_ev.latLonlatLonToLatLonAzEl()
        for elev in range(min_elevation, int(ob_ev.elev), 1):
            s = copy.copy(ob_ev)
            s.elev = elev
            s.latLonAzElToLatLonLatLon(force=True)
            population.append(s)
            ch_az, ch_el = s.latLonlatLonToLatLonAzEl()
            start, end, closest = calculateClosestPoint(s.lat, s.lon, s.ht*1000, s.lat2, s.lon2, s.ht2*1000,
                                                        ob_ev.lat, ob_ev.lon, ob_ev.ht*1000)
            start, end, closest = start/1000, end/1000, closest/1000

            if start > 1000 or end > 1000 or closest > 0.2:
                log.error("Original             Az, El {:.3f},{:.3f} degrees".format(ob_ev.azim, ob_ev.elev))
                log.error("Final                Az, El {:.3f},{:.3f} degrees".format(ch_az, ch_el))
                log.error("Final    Start Lat,Lon,Alt  {:.3f},{:.3f},{:.3f}".format(s.lat, s.lon, s.ht))
                log.error("Original Start Lat,Lon,Alt  {:.3f},{:.3f},{:.3f}".format(ob_ev.lat, ob_ev.lon, ob_ev.ht))
                log.error("Original End   Lat,Lon,Alt  {:.3f},{:.3f},{:.3f}".format(ob_ev.lat2, ob_ev.lon2, ob_ev.ht2))
                log.error("Final    End   Lat,Lon,Alt  {:.3f},{:.3f},{:.3f}".format(s.lat2, s.lon2, s.ht2))
                log.error("Distance from original start to trajectory")
                log.error("Start, End, Closest, Elev {:.2f},{:.2f},{:.2f},{:.2f}".format(start, end, closest, ch_el))
            pass

        return population

    def adjustTrajectoryLimits(self, bwd_range, fwd_range, obs_lat, obs_lon, obs_ht):

        """Move the start and end of a trajectory.

        Extend the trajectory of this event backwards by bwd_range and forwards by fwd_range maintaining the same
        azimuth and elevation. One application for this function could be to extend a trajectory to the expected
        limits of illuminated flight.

        Arguments:
            bwd_range: [float] range (meters) to extend a trajectory backwards - in line with the trajectory.
            fwd_range: [float] range (meters) to extend a trajectory forwards - in line with the trajectory.
            obs_lat: [float] observed latitude (degrees) of reference point.
            obs_lon: [float] observed longitude (degrees) of reference point.
            obs_ht: [float] observed height (metres) of reference point.

        Return:
            Nothing

        """

        # Move event start point back to intersection with max_lum_flt_ht
        self.lat, self.lon, ht_m = AER2LatLonAlt(revAz(self.azim), self.elev, bwd_range, obs_lat, obs_lon, obs_ht)
        # Calculate end point of trajectory and convert to km
        self.lat2, self.lon2, ht2_m = AER2LatLonAlt(self.azim, 0 - self.elev, fwd_range, obs_lat, obs_lon, obs_ht)

        # Convert to km and store in event
        self.ht, self.ht2 = ht_m/1000, ht2_m/1000

    def latLonAzElToLatLonLatLon(self, force=False):

        """Take an event, establish how it has been defined, and convert to representation as
        a pair of Lat,Lon,Ht parameters. If force is True (default False), then any existing end point
        lat(deg), lon(deg), ht(km) will be overwritten by the value calculated from the azimuth.

        Results are checked, and significant errors are sent to error log.

        Arguments:
            force: [bool] force conversion

        return:
            nothing

        """

        if not self.hasAzEl() and not force:
            return

        # Copy observed lat, lon and height local variables for ease of comprehension and convert to meters
        obs_lat, obs_lon, obs_ht = self.lat, self.lon, self.ht*1000

        # For this routine elevation must always be within 10 - 90 degrees
        min_elev_hard, min_elev, prob_elev, max_elev = 0, 10, 45, 90
        self.limitAzEl(min_elev_hard, min_elev, prob_elev, max_elev)

        # Handle estimated start heights outside normal range of luminous flight
        # Need to add gap so that angles can be calculated for consistency checks
        # Set minimum and maximum luminous flight heights
        min_lum_flt_ht, max_lum_flt_ht, gap = 20000, 100000, 1000
        min_lum_flt_ht, max_lum_flt_ht = self.limitHeights(obs_ht, min_lum_flt_ht, max_lum_flt_ht, gap)
        bwd_range, fwd_range = self.getRanges(obs_lat, obs_lon, obs_ht, min_lum_flt_ht, max_lum_flt_ht)

        # Move the end points
        self.adjustTrajectoryLimits(bwd_range, fwd_range, obs_lat, obs_lon, obs_ht)

        # Post calculation checks - not required for operation
        # Convert to ECEF
        x1, y1, z1 = latLonAlt2ECEFDeg(self.lat, self.lon, self.ht*1000)
        x2, y2, z2 = latLonAlt2ECEFDeg(self.lat2, self.lon2, self.ht2*1000)
        x_obs, y_obs, z_obs = latLonAlt2ECEFDeg(obs_lat, obs_lon, obs_ht)

        # Calculate vectors of three points on trajectory
        max_pt, min_pt, obs_pt = np.array([x1, y1, z1]), np.array([x2, y2, z2]), np.array([x_obs, y_obs, z_obs])

        # Calculate Alt Az between three points
        min_obs_az, min_obs_el = ECEF2AltAz(obs_pt, min_pt)
        min_max_az, min_max_el = ECEF2AltAz(max_pt, min_pt)
        obs_max_az, obs_max_el = ECEF2AltAz(max_pt, obs_pt)

        # Log any errors

        # Check that az from the minimum to the observation height as the same as the minimum to the maximum height
        # And the minimum to the observation height is the same as the observation to the maximum height
        if angDif(min_obs_az, min_max_az) > 1 or angDif(min_obs_az, obs_max_az) > 1:

            log.error("Error in Azimuth calculations")
            log.error("Observation at lat,lon,ht {:3.5f},{:3.5f},{:.0f}".format(obs_lat, obs_lon, obs_ht))
            log.error("Propagate fwds, bwds {:.0f},{:.0f} metres".format(fwd_range, bwd_range))
            log.error("At az, az_rev, el {:.4f} ,{:.4f} , {:.4f}".format(self.azim, revAz(self.azim) , self.elev))
            log.error("Start lat,lon,ht {:3.5f},{:3.5f},{:.0f}".format(self.lat, self.lon, self.ht*1000))
            log.error("End   lat,lon,ht {:3.5f},{:3.5f},{:.0f}".format(self.lat2, self.lon2, self.ht2*1000))
            log.error("Minimum height to Observed height az,el {},{}".format(min_obs_az, min_obs_el))
            log.error("Minimum height to Maximum height az,el {},{}".format(min_max_az, min_max_el))
            log.error("Observed height to Maximum height az,el {},{}".format(obs_max_az, obs_max_el))

        # Check that el from the minimum to the observation height as the same as the minimum to the maximum height
        # And the minimum to the observation height is the same as the observation to the maximum height
        if angDif(min_obs_el, min_max_el) > 1 or angDif(min_obs_el, obs_max_el) > 1:
            log.error("Error in Elevation calculations")
            log.error("Traj from observation at lat,lon,ht {:3.5f},{:3.5f},{:.0f}".format(obs_lat, obs_lon, obs_ht))
            log.error("Propagate fwds, bwds {:.0f},{:.0f} metres".format(fwd_range, bwd_range))
            log.error("At az, az_rev, el {:.4f} ,{:.4f} , {:.4f}".format(self.azim, revAz(self.azim), self.elev))
            log.error("Start lat,lon,ht {:3.5f},{:3.5f},{:.0f}".format(self.lat, self.lon, self.ht*1000))
            log.error("End   lat,lon,ht {:3.5f},{:3.5f},{:.0f}".format(self.lat2, self.lon2, self.ht2*1000))
            log.error("Minimum height to Observed height az,el {},{}".format(min_obs_az, min_obs_el))
            log.error("Minimum height to Maximum height az,el {},{}".format(min_max_az, min_max_el))
            log.error("Observed height to Maximum height az,el {},{}".format(obs_max_az, obs_max_el))

    def latLonlatLonToLatLonAzEl(self):

        """Populate azimuth and elevation for an event defined with two Lat,Lons and Hts.
        Elevation is always positive.

        Arguments:

        Return:
            azimuth(degrees), elevation(degrees)
        """

        x1, y1, z1 = latLonAlt2ECEFDeg(self.lat, self.lon, self.ht*1000)
        x2, y2, z2 = latLonAlt2ECEFDeg(self.lat2, self.lon2, self.ht2*1000)
        start_pt, end_pt = np.array([x1, y1, z1]), np.array([x2, y2, z2])
        end_start_az, end_start_el = ECEF2AltAz(end_pt, start_pt)
        return revAz(end_start_az), end_start_el

def keepEventArchive(archive_path, syscon):
    """ Move the archive of an uploaded event into the directory of the kept event archives, from which the clean-up
        of the old data deletes it later. It is not kept if the disk space could be needed for the next night. A
        failure is only logged, the event is uploaded already.

    Arguments:
        archive_path: [str] Path of the uploaded archive.
        syscon: [Config] Configuration of the station.
    """

    try:
        # The clean-up only runs before a night starts, so the space of a whole night (12 h) has to stay free
        if availableSpace(syscon.data_dir) <= nextNightSpaceNeeded(syscon, 12*3600):
            log.warning("The event archive {:s} is not kept, the disk space could be needed for the next night".format(
                os.path.basename(archive_path)))
            return

        # Both directories are in the data directory, so the archive is only renamed and takes no more space
        keep_dir = os.path.join(syscon.data_dir, EVENT_ARCHIVE_DIR)
        mkdirP(keep_dir)
        kept_path = os.path.join(keep_dir, os.path.basename(archive_path))
        os.replace(archive_path, kept_path)
        log.info("The event archive is kept for {:d} days: {:s}".format(syscon.event_monitor_keep_days, kept_path))

    except Exception:
        log.warning("The event archive {:s} could not be kept".format(archive_path), exc_info=True)


class EventMonitor(multiprocessing.Process):

    def __init__(self, config):
        """ Automatically uploads data files of an event (e.g. fireball) as given on the website.
        Arguments:
            config: [config] RMS config instance.
        """

        super(EventMonitor, self).__init__()
        # Hold two configs - one for the locations of folders - syscon, and one for the lats and lons etc. - config
        self.config = config        # the config that will be used for all data processing - lats, lons etc.
        self.syscon = config        # the config that describes where the folders are

        # The path to the EventMonitor database
        self.event_monitor_db_path = os.path.join(os.path.abspath(self.syscon.data_dir),
                                                  self.syscon.event_monitor_db_name)

        self.createDB()

        # Load the EventMonitor database. Any problems, delete and recreate.
        self.db_conn = self.getConnectionToEventMonitorDB()
        self.upgradeDB(self.db_conn)
        self.check_interval = self.syscon.event_monitor_check_interval
        self.exit = AtomicFlag()

        # Monotonic time (s) of the last sign of life of the monitor process, read by SupervisedEventMonitor to
        #   restart a monitor which hung. An integer without a lock: a plain shared value can not deadlock
        self.heartbeat = multiprocessing.Value('l', int(time.monotonic()), lock=False)

        # Keep the working files of the uploads and skip the uploads (set by the -k and -n options of a run from
        #   the command line)
        self.keep_files = False
        self.no_upload = False

        # Upload attempts left in the current check, and the events whose upload failed in it. These events stay
        #   unprocessed, so the next check tries them again
        self.upload_attempts_left = EVENT_MONITOR_UPLOAD_ATTEMPTS_PER_CHECK
        self.uploads_deferred = set()

        # Number of successful uploads in the current check
        self.uploads_done = 0

        # Events whose files a run without uploads (-n) has already assembled, so its later checks do not make
        #   them again
        self.previews_done = set()

        # Number of the check in which the upload of each event (keyed by the UUID) was last tried, and the
        #   number of the current check. A check takes the events which waited longest for an upload attempt
        #   first, so uploads which keep failing do not use up the attempts of the other events
        self.upload_tried_at = {}
        self.check_number = 0

        # Events whose trajectory matched the camera but whose upload was left to a later check, keyed by the UUID,
        #   with the matching version of the trajectory. A later check uploads them without sampling the
        #   trajectories again, so the match does not depend on another random draw
        self.uploads_matched = {}

        # Number of checks which tried each event (keyed by the UUID), also kept in the database so that a restart
        #   does not start the count again, and the events counted in the current check
        self.event_tries = {}
        self.tries_counted = set()

        # Events the monitor gave up on. Kept in memory too, in case the database can not be written
        self.events_given_up = set()

        # Grab the logging queue on the parent side so the child can re-attach logging
        # under the 'forkserver'/'spawn' start methods (handlers are not inherited there)
        self.logging_queue = getLoggingQueue()

        # PID of the logical parent, recorded here because __init__ runs in the parent. The monitor stops when
        #   the parent is gone (see run())
        self.parent_pid = os.getpid()

        log.info("EventMonitor is starting")
        log.info("Monitoring {} ".format(self.syscon.event_monitor_webpage))
        log.info("At {:05.1f} minute intervals".format(self.syscon.event_monitor_check_interval))
        log.info("Reporting data to {}/{}".format(self.syscon.hostname, self.syscon.event_monitor_remote_dir))

    def __getstate__(self):
        """ Return a picklable representation of the monitor.

        Required under the 'forkserver'/'spawn' start methods (the default on Linux from
        Python 3.14), where .start() pickles self and sends it to the child. A
        sqlite3.Connection is not picklable (and must not be shared across processes
        anyway), so the connections are dropped here; run() opens fresh connections on the
        child side. Under 'fork' no pickling occurs, so this is never called and the child
        inherits the connections as before.
        """
        state = self.__dict__.copy()
        state['conn'] = None
        state['db_conn'] = None
        return state

    def createDB(self):

        """Attempt multiple times to create a database to hold event search specifications.

        Arguments:

        Return:
            None
        """

        for createdb_attempts in range(30):
            self.conn = self.createEventMonitorDB()
            if self.conn is not None:
                break
            log.info("Database creation failed, waiting to retry")
            # try block because os.path.exists seems to lag behind the file system state
            try:
                if os.path.exists(self.event_monitor_db_path):
                    os.unlink(self.event_monitor_db_path)
            except:
                pass
            time.sleep(30)
            log.info("Retrying database creation")

    def createEventMonitorDB(self, test_mode=False):

        """ Creates the EventMonitor database. Tries only once.

        arguments:

        Return:
            conn: [connection] connection to database if success else None

        """

        # Create the EventMonitor database
        if test_mode:
            self.event_monitor_db_path = os.path.expanduser(os.path.join(
                str(self.syscon.data_dir), str(self.syscon.event_monitor_db_name)))
            if os.path.exists(self.event_monitor_db_path):
                os.unlink(self.event_monitor_db_path)

        if not os.path.exists(os.path.dirname(self.event_monitor_db_path)):
            # Handle the very rare case where this could run before any observation sessions
            # and RMS_data does not exist
            os.makedirs(os.path.dirname(self.event_monitor_db_path))

        try:
            conn = sqlite3.connect(self.event_monitor_db_path)

        except:
            log.error("Failed to create event_monitor database")
            return None

        # Return true if the table event_monitor exists in the database
        try:
            tables = conn.cursor().execute(
                """SELECT name FROM sqlite_master WHERE type = 'table' and name = 'event_monitor';""").fetchall()

            if tables:
                self.upgradeDB(conn)
                return conn
        except:
            if EM_RAISE:
                raise
            return None

        conn.execute("""CREATE TABLE event_monitor (
                            id INTEGER PRIMARY KEY AUTOINCREMENT,   
                            EventTime TEXT NOT NULL,
                            TimeTolerance REAL NOT NULL,
                            EventLat REAL NOT NULL,
                            EventLatStd REAL NOT NULL,
                            EventLon REAL NOT NULL,
                            EventLonStd REAL NOT NULL,
                            EventHt REAL NOT NULL,
                            EventHtStd REAL NOT NULL,
                            EventCartStd REAL NOT NULL,
                            CloseRadius REAL NOT NULL,
                            FarRadius REAL NOT NULL,
                            EventLat2 REAL NOT NULL,
                            EventLat2Std REAL NOT NULL,
                            EventLon2 REAL NOT NULL,
                            EventLon2Std REAL NOT NULL,
                            EventHt2 REAL NOT NULL,
                            EventHt2Std REAL NOT NULL,
                            EventCart2Std REAL NOT NULL,
                            EventAzim REAL NOT NULL,
                            EventAzimStd REAL NOT NULL,
                            EventElev REAL NOT NULL,
                            EventElevStd REAL NOT NULL,
                            EventElevIsMax BOOL,
                            RequireFR TEXT,
                            StationsRequired TEXT,
                            filesuploaded TEXT,
                            timeadded TEXT,
                            timecompleted TEXT,
                            observedstatus BOOL,
                            processedstatus BOOL,
                            uploadedstatus BOOL,
                            receivedbyserver BOOL,
                            uuid TEXT,              
                            RespondTo TEXT,
                            Suffix TEXT
                            )""")


        # Commit the changes
        conn.commit()

        # Add the columns of later releases, so events can be added to a database which was created again after
        #   an error
        self.upgradeDB(conn)

        # Set the connection
        self.db_conn = conn
        return conn

    def recoverFromDatabaseError(self):

        """Called if a database error is detected, and tries to recreate the database and connection.

        Arguments:

        Return:
            None
        """

        log.error("Attempting to recover from database error")
        if self.delEventMonitorDB():
            log.warning("Deleted EventMonitor database at {}".format(self.event_monitor_db_path))
        else:
            log.warning("No EventMonitor database found at {}".format(self.event_monitor_db_path))
        time.sleep(20)
        self.createDB()
        log.info("Database recovered")

    def delEventMonitorDB(self):

        """Delete the EventMonitor database.

        Arguments:

        Return:
            Status: [bool] True if a db was found at that location, otherwise false
        """

        # This check is to prevent accidental deletion of the working directory

        if os.path.isfile(self.event_monitor_db_path):
            os.remove(self.event_monitor_db_path)
            return True
        else:
            return False

    def upgradeDB(self,conn):

        """Checks that any columns required by subsequent releases of EventMonitor are present. If they are not,
        then they are added.

        Arguments:
            conn: Connection to the EventMonitor database.

        Return:
            Nothing
        """

        if not self.checkDBcol(conn,"Suffix"):
            log.info("Missing db column Suffix")
            self.addDBcol("Suffix","TEXT")

        if not self.checkDBcol(conn,"JDStart"):
            log.info("Missing db column JDStart")
            self.addDBcol("JDStart","REAL")

        if not self.checkDBcol(conn,"JDEnd"):
            log.info("Missing db column JDEnd")
            self.addDBcol("JDEnd","REAL")

        if not self.checkDBcol(conn,"Ra"):
            log.info("Missing db column Ra")
            self.addDBcol("Ra","REAL")

        if not self.checkDBcol(conn,"Dec"):
            log.info("Missing db column Dec")
            self.addDBcol("Dec","REAL")

        if not self.checkDBcol(conn,"RequireFR"):
            log.info("Missing db column RequireFR")
            self.addDBcol("RequireFR","bool")

        if not self.checkDBcol(conn,"UploadTries"):
            log.info("Missing db column UploadTries")
            self.addDBcol("UploadTries","INTEGER")


    def addDBcol(self, column, coltype):

        """ Add a new column to the database. This is used when upgrading the database to later features.

        Arguments:
            column: [string] Name of column to add
            coltype: [string] type of column to add

        Return:
            Status: [bool] True if successful otherwise false

        """

        sql_command = ""
        sql_command += "ALTER TABLE event_monitor  \n"
        sql_command += "ADD {} {}; ".format(column, coltype)

        try:

            conn = sqlite3.connect(self.event_monitor_db_path)
            conn.execute(sql_command)
            conn.close()
            return True
        except:
            if EM_RAISE:
                raise
            return False

    def checkDBcol(self, conn,column):

        """ Check column exists

        Arguments:
            conn: [connection] database connection
            column: [string] Name of column to check for

        Return:
            Status: [bool] True if column exists
        """

        sql_command = ""
        sql_command += "SELECT COUNT(*) AS COL"
        sql_command += " FROM pragma_table_info('event_monitor')"
        sql_command += " WHERE name='{}'  \n".format(column)

        try:
            return (conn.cursor().execute(sql_command).fetchone())[0] != 0
        except:
            return False

    def deleteDBoldrecords(self):

        """Remove old record from the database, notional time of 14 days selected.
        The deletion is made on the criteria of when the record was added to the database, not the event date
        If the event is still listed on the website, then it will be added, and uploaded.

        Arguments:

        Return:
            None
        """

        sql_statement = ""
        sql_statement += "DELETE from event_monitor \n"
        sql_statement += "WHERE                     \n"
        sql_statement += "timeadded < date('now', '-14 day')"

        try:
            cursor = self.db_conn.cursor()
            cursor.execute(sql_statement)
            self.db_conn.commit()

        except:
            log.info("Database purge failed")
            self.delEventMonitorDB()
            self.createEventMonitorDB()
        return None

    def getConnectionToEventMonitorDB(self):
        """ Loads the EventMonitor database

        Arguments:

        Return:
             connection: [connection] A connection to the database
        """

        # Create the EventMonitor database if it does not exist
        if not os.path.isfile(self.event_monitor_db_path):
            self.createEventMonitorDB()


        # Load the EventMonitor database - only gets done here
        try:
            self.conn = sqlite3.connect(self.event_monitor_db_path)
            self.upgradeDB(self.conn)
        except:
            os.unlink(self.event_monitor_db_path)
            self.createEventMonitorDB()

        return self.conn

    def eventExists(self, event):

        """
        Returns True if an event is already in the database. Checks most of the parameters.

        Arguments:
            event: [object] Event instance

        Return:
            exists: [bool]

        """

        sql_statement = ""
        sql_statement += "SELECT COUNT(*) FROM event_monitor \n"
        sql_statement += "WHERE \n"
        sql_statement += "EventTime = '{}'              AND \n".format(event.dt)
        sql_statement += "EventLat = '{}'               AND \n".format(event.lat)
        sql_statement += "EventLon = '{}'               AND \n".format(event.lon)
        sql_statement += "EventHt = '{}'                AND \n".format(event.ht)
        sql_statement += "EventLatStd = '{}'            AND \n".format(event.lat_std)
        sql_statement += "EventLonStd = '{}'            AND \n".format(event.lon_std)
        sql_statement += "EventHtStd = '{}'             AND \n".format(event.ht_std)
        sql_statement += "EventLat2 = '{}'              AND \n".format(event.lat2)
        sql_statement += "EventLon2 = '{}'              AND \n".format(event.lon2)
        sql_statement += "EventHt2 = '{}'               AND \n".format(event.ht2)
        sql_statement += "EventLat2Std = '{}'           AND \n".format(event.lat2_std)
        sql_statement += "EventLon2Std = '{}'           AND \n".format(event.lon2_std)
        sql_statement += "EventHt2Std = '{}'            AND \n".format(event.ht2_std)
        sql_statement += "FarRadius = '{}'              AND \n".format(event.far_radius)
        sql_statement += "CloseRadius = '{}'            AND \n".format(event.close_radius)
        sql_statement += "TimeTolerance = '{}'          AND \n".format(event.time_tolerance)
        sql_statement += "StationsRequired = '{}'       AND \n".format(event.stations_required)
        sql_statement += "JDStart = '{}'                AND \n".format(event.jd_start)
        sql_statement += "JDEnd = '{}'                  AND \n".format(event.jd_end)
        sql_statement += "Ra = '{}'                     AND \n".format(event.ra)
        sql_statement += "Dec = '{}'                    AND \n".format(event.dec)

        sql_statement += "RespondTo = '{}'                  \n".format(event.respond_to)

        # does a similar event exist
        # query gets the number of rows matching, not the actual rows

        try:
            return (self.db_conn.cursor().execute(sql_statement).fetchone())[0] != 0
        except:
            log.info("Check for event exists failed")
            if EM_RAISE:
                raise
            return False

    def delOldRecords(self):

        """Remove old record from the database, notional time of 14 days selected.
        The deletion is made on the criteria of when the record was added to the database, not the event date
        If the event is still listed on the website, then it will be added, and uploaded.

        Arguments:

        Return:
            None

        """

        sql_statement = ""
        sql_statement += "DELETE from event_monitor \n"
        sql_statement += "WHERE                     \n"
        sql_statement += "timeadded < date('now', '-14 day')"

        try:
            cursor = self.db_conn.cursor()
            cursor.execute(sql_statement)
            self.db_conn.commit()

        except:
            log.info("Database purge failed")
            self.delEventMonitorDB()
            self.createEventMonitorDB()
        return None

    def addEvent(self, event):

        """Checks to see if an event exists, if not then add to the database

        Arguments:
            event: [event] Event to be added to the database

        Return:
            added: [bool] True if added, else false
        """

        self.delOldRecords()

        # required for Jessie
        qry_elev_is_max = 1 if event.elev_is_max else 0

        if not self.eventExists(event):
            sql_statement = ""
            sql_statement += "INSERT INTO event_monitor \n"
            sql_statement += "("
            sql_statement += "EventTime, TimeTolerance,                   \n"
            sql_statement += "EventLat ,EventLatStd ,EventLon , EventLonStd , EventHt ,EventHtStd, EventCartStd,     \n"
            sql_statement += "CloseRadius, FarRadius,                     \n"
            sql_statement += "EventLat2, EventLat2Std, EventLon2, EventLon2Std,EventHt2, EventHt2Std, EventCart2Std,    \n"
            sql_statement += "EventAzim, EventAzimStd, EventElev, EventElevStd, EventElevIsMax,    \n"
            sql_statement += "processedstatus, uploadedstatus, uuid, RespondTo, StationsRequired, RequireFR, \n"
            sql_statement += "Ra, Dec, JDStart, JDEnd, \n"
            sql_statement += "timeadded)                                           \n"

            sql_statement += "VALUES "
            sql_statement += "(                            \n"
            sql_statement += "'{}',{},                     \n".format(event.dt, event.time_tolerance)
            sql_statement += "{},  {}, {}, {}, {}, {}, {}, \n".format(event.lat, event.lat_std, event.lon, event.lon_std,
                                                                      event.ht, event.ht_std, event.cart_std)
            sql_statement += "{},  {},                     \n".format(event.close_radius, event.far_radius)
            sql_statement += "{},  {}, {}, {}, {}, {}, {}, \n".format(event.lat2, event.lat2_std, event.lon2,
                                                                      event.lon2_std, event.ht2, event.ht2_std, event.cart2_std)
            sql_statement += "{},  {}, {}, {}, {} ,        \n".format(event.azim, event.azim_std, event.elev,
                                                                      event.elev_std,
                                                                      qry_elev_is_max)
            sql_statement += "{},  {}, '{}', '{}', '{}' , '{}', \n".format(0, 0,uuid.uuid4(), event.respond_to, event.stations_required, event.require_FR)
            sql_statement += "{}, {}, '{}', '{}', \n".format(event.ra, event.dec, event.jd_start, event.jd_end)
            sql_statement += "CURRENT_TIMESTAMP ) \n"

            try:
                cursor = self.db_conn.cursor()
                cursor.execute(sql_statement)
                self.db_conn.commit()

            except:
                print(sql_statement)
                if EM_RAISE:
                    raise
                log.info("Add event failed")
                self.recoverFromDatabaseError()
                return False
            if event.dt != 0:
                log.info("Added event at {} to the database".format(event.dt))
            elif event.jd_start != 0 and event.jd_end != 0:
                log.info("Added event between JD:{} and JD:{} to the database".format(event.jd_start, event.jd_end))
            return True
        else:
            return False

    def markEventAsProcessed(self, event):

        """ Marks an event as having been processed

        Arguments:
            event: [event] Event to be marked as processed

        Return:
            None
        """

        # A run without uploads (-n) leaves the database as it is, for the station's own monitor
        if getattr(self, 'no_upload', False):
            log.info("Run without uploads - event at {} not marked as processed".format(event.dt))
            return

        sql_statement = ""
        sql_statement += "UPDATE event_monitor                 \n"
        sql_statement += "SET                                  \n"
        sql_statement += "processedstatus = 1,                 \n"
        sql_statement += "timecompleted   = CURRENT_TIMESTAMP  \n".format(RmsDateTime.utcnow())
        sql_statement += "                                     \n"
        sql_statement += "WHERE                                \n"
        sql_statement += "uuid = '{}'                          \n".format(event.uuid)
        try:
            self.db_conn.cursor().execute(sql_statement)
            self.db_conn.commit()
            log.info("Event at {} marked as processed".format(event.dt))
        except Exception as e:
            log.warning("Could not mark the event at {} as processed: {}".format(event.dt, e))

            # A database which can not be written (e.g. a full disk or a lock) is not damaged. It is kept, as
            #   recreating it would lose all waiting events
            if isinstance(e, sqlite3.OperationalError) and ("no such" not in str(e)):
                return

            self.recoverFromDatabaseError()

    def eventTries(self, event):

        """ Number of checks which have tried an event, including those before a restart of the monitor.

        Arguments:
            event: [event] Event to be queried

        Return:
            tries: [int] Number of checks.
        """

        tries = self.event_tries.get(event.uuid, 0)

        # A run without uploads (-n) keeps its own count
        if getattr(self, 'no_upload', False):
            return tries

        # The count in memory is the higher one if the database could not be written
        try:
            row = self.db_conn.cursor().execute("SELECT UploadTries FROM event_monitor WHERE uuid = ?",
                                                (event.uuid,)).fetchone()
            if (row is not None) and (row[0] is not None):
                tries = max(tries, row[0])

        except sqlite3.Error as e:
            log.warning("Could not read the number of tries of the event at {}: {}".format(event.dt, e))

        return tries

    def countEventTry(self, event):

        """ Count a try of an event, once per check.

        Arguments:
            event: [event] Event which is tried

        Return:
            None
        """

        if event.uuid in self.tries_counted:
            return

        self.tries_counted.add(event.uuid)
        self.event_tries[event.uuid] = self.eventTries(event) + 1

        if getattr(self, 'no_upload', False):
            return

        # A failed write is not taken for a damaged database, which would be deleted: the disk may just be full
        try:
            self.db_conn.cursor().execute("UPDATE event_monitor SET UploadTries = ? WHERE uuid = ?",
                                          (self.event_tries[event.uuid], event.uuid))
            self.db_conn.commit()

        except sqlite3.Error as e:
            log.warning("Could not save the number of tries of the event at {}: {}".format(event.dt, e))

    def giveUpOnEvent(self, event, reason):

        """ Stop trying an event which can not be uploaded. It is marked as processed, so no later check and no
            restarted monitor tries it again.

        Arguments:
            event: [event] Event to give up on
            reason: [string] Why, for the log

        Return:
            None
        """

        log.error("Giving up on the event at {}: {}".format(event.dt, reason))

        self.events_given_up.add(event.uuid)
        self.uploads_deferred.discard(event.uuid)
        self.markEventAsProcessed(event)

    def deferOrGiveUp(self, event):

        """ Leave an event whose upload failed to the next check, or give up on it if it failed in too many checks.

        Arguments:
            event: [event] Event whose upload failed

        Return:
            None
        """

        # An upload which ended because the monitor was stopped is not given up
        if (self.eventTries(event) >= EVENT_MONITOR_MAX_TRIES) and (not self.exit.is_set()):
            self.giveUpOnEvent(event, "its upload failed in {:d} checks".format(EVENT_MONITOR_MAX_TRIES))

        # The event stays unprocessed until the next check
        else:
            log.info("The upload of the event at {} is left to the next check".format(event.dt))
            self.uploads_deferred.add(event.uuid)

    def waitBeforeRetry(self, retry):

        """ Wait after a failed upload attempt, longer after every failure and with some random element. A stop
            ends the wait.

        Arguments:
            retry: [int] Number of failed attempts so far

        Return:
            None
        """

        retry_delay = (retry*180*(1 + random.random()))
        log.error("Upload failed on attempt {}. Retry after {:.1f} seconds.".format(retry, retry_delay))
        waitWithHeartbeat(self.exit, getattr(self, 'heartbeat', None), retry_delay)

    def serverReachable(self):

        """ Check if the upload server accepts connections.

        Return:
            [bool] True if a connection could be made.
        """

        try:
            socket.create_connection((self.syscon.hostname, self.config.host_port),
                                     timeout=EVENT_MONITOR_CONNECT_TIMEOUT).close()
            return True

        except (OSError, ValueError) as e:
            log.warning("The upload server {} can not be reached: {}".format(self.syscon.hostname, e))
            return False

    def waitForServer(self, event):

        """ Wait until the upload server can be reached. Every failed connection takes one of the upload attempts
            of this check.

        Arguments:
            event: [event] Event to be uploaded

        Return:
            [bool] True if the server can be reached, False if no attempts are left or the monitor was stopped.
        """

        retry = 0
        while (self.upload_attempts_left > 0) and (not self.exit.is_set()):

            beatHeartbeat(getattr(self, 'heartbeat', None))
            if self.serverReachable():
                return True

            retry += 1
            self.upload_attempts_left -= 1
            self.upload_tried_at[event.uuid] = self.check_number

            if self.upload_attempts_left > 0:
                self.waitBeforeRetry(retry)

        return False

    def eventProcessed(self, uuid):

        """ Return processed status from uuid

        Arguments:
            uuid: [event] Locally generated uuid of the event to be queried

        Return:
            [bool] True if processed, False if unprocessed or does not exist

        """

        sql_statement = ""
        sql_statement += "SELECT COUNT(processedstatus)                        \n"
        sql_statement += "  from event_monitor                                 \n"
        sql_statement += "    WHERE                                            \n"
        sql_statement += "    processedstatus = 1                              \n"
        sql_statement += "    AND                                              \n"
        sql_statement += "    uuid   = '{}'                                    \n".format(uuid)

        try:
            return (self.db_conn.cursor().execute(sql_statement).fetchone())[0] != 0

        except:
            log.info("Database error - attempting to recreate database")
            self.recoverFromDatabaseError()

    def eventUploaded(self, uuid):

        """ Return uploaded status from uuid

        Arguments:
            uuid: [event] Locally generated uuid of the event to be queried

        Return:
            [bool] True if uploaded, False if not uploaded or does not exist
        """

        sql_statement = ""
        sql_statement += "SELECT COUNT(processedstatus)                        \n"
        sql_statement += "  from event_monitor                                 \n"
        sql_statement += "    WHERE                                            \n"
        sql_statement += "    uploadedstatus = 1                               \n"
        sql_statement += "    AND                                              \n"
        sql_statement += "    uuid   = '{}'                                    \n".format(uuid)

        try:
            return (self.db_conn.cursor().execute(sql_statement).fetchone())[0] != 0

        except:
            log.info("Database error in eventUploaded")
            self.recoverFromDatabaseError()

    def markEventAsUploaded(self, event, file_list):

        """ Mark an event as uploaded in the database

        Arguments:
            event: [event] Event to be marked as uploaded
            file_list: [list of strings] Files uploaded

        Return:
        """

        files_uploaded = ""
        for file in file_list:
            files_uploaded += os.path.basename(file) + " "

        sql_statement = ""
        sql_statement += "UPDATE event_monitor  \n"
        sql_statement += "SET                   \n"
        sql_statement += "filesuploaded  = '{}',\n".format(files_uploaded)
        sql_statement += "uploadedstatus = 1    \n"
        sql_statement += "                      \n"
        sql_statement += "WHERE                 \n"
        sql_statement += "uuid = '{}'           \n".format(event.uuid)

        try:
            cursor = self.db_conn.cursor()
            cursor.execute(sql_statement)
            self.db_conn.commit()
            log.info("Event at {} marked as uploaded".format(event.dt))
        except:
            log.info("Database error")

    def markEventAsReceivedByServer(self, uuid):

        """ Updates table when server publishes UUID of an event which has been sent
            This allows public acknowledgement of a stations transmission to be obfuscated

        Arguments:
             uuid: [string] uuid of event received by server

        Return:
             Nothing
        """

        sql_statement = ""
        sql_statement += "UPDATE event_monitor     \n"
        sql_statement += "SET                      \n"
        sql_statement += "receivedbyserver =   '{}'\n".format("1")
        sql_statement += "                         \n"
        sql_statement += "WHERE                    \n"
        sql_statement += "uuid = '{}'              \n".format(uuid)

        cursor = self.db_conn.cursor()
        cursor.execute(sql_statement)
        self.db_conn.commit()

    def getEventsfromWebPage(self, testmode=False):

        """ Reads a webpage, and generates a list of events

        Arguments:

        Return:
            events : [list of events]
        """

        event = EventContainer(0, 0, 0, 0)  # Initialise it empty
        events = []

        if not testmode:
            try:
                # Bound the download, a stalled or slow connection must not hang the monitor
                web_page = downloadWatchlist(self.syscon.event_monitor_webpage)

            except:
                # Return an empty list
                log.info("EventMonitor found no page at {}".format(self.syscon.event_monitor_webpage))
                return events
        else:
            f = open(os.path.expanduser("~/RMS_data/event_watchlist.txt"), "r")
            web_page = f.read().splitlines()
            f.close()

        for line in web_page:

            line = line.split('#')[0]  # remove anything to the right of comments

            # Protect database against primitive injection techniques

            if ";" in line:
                log.warning("Detected attempt to use ; in database query")
                continue
            if "--" in line:
                log.warning("Detected attempt to use -- in database query")
                continue
            if "=" in line:
                log.warning("Detected attempt to use = in database query")
                continue

            if ":" in line:  # then it is a value pair

                # All this in a try block, in case a type conversion fails
                try:
                    variable_name = line.split(":")[0].strip()  # get variable name
                    value = line.split(":")[1].strip()  # get value
                    event.setValue(variable_name, value)  # and put into this event container
                except:
                    log.error("Unable to read line from webpage...")
                    log.error("{}".format(line))

            else:
                if "END" in line:
                    events.append(copy.copy(event))  # copy, because these are references, not objects
                    event = EventContainer(0, 0, 0, 0)  # Initialise it empty
        #log.info("Read {} events from {}".format(len(events), self.syscon.event_monitor_webpage))

        return events

    def getUnprocessedEventsfromDB(self, reprocess=False):

        """ Get the unprocessed events from the database

        Arguments:

        Return:
            events : [list of events]
        """


        sql_statement = ""
        sql_statement += "SELECT "
        sql_statement += ""
        sql_query_cols = ""
        sql_query_cols += "EventTime,TimeTolerance,EventLat,EventLatStd,EventLon, EventLonStd, EventHt, EventHtStd, "
        sql_query_cols += "FarRadius,CloseRadius, uuid,"
        sql_query_cols += "EventLat2, EventLat2Std, EventLon2, EventLon2Std,EventHt2, EventHt2Std, "
        sql_query_cols += "EventAzim, EventAzimStd, EventElev, EventElevStd, EventElevIsMax, RespondTo, StationsRequired,"
        sql_query_cols += "EventCartStd, EventCart2Std, RequireFR,"
        sql_query_cols += "JDStart, JDEnd, Ra, Dec"
        sql_statement += sql_query_cols
        sql_statement += " \n"
        sql_statement += "FROM event_monitor "
        if not reprocess:
            sql_statement += "WHERE processedstatus = 0"

        try:
            cursor = self.db_conn.cursor().execute(sql_statement)
        except:
            if EM_RAISE:
                raise
            log.info("Database access error. Delete and recreate.")
            self.delEventMonitorDB()
            self.createEventMonitorDB()
            return[]
        events = []

        # iterate through the rows, one row to an event

        for row in cursor:
            event = EventContainer(0, 0, 0, 0)
            col_count = 0
            cols_list = sql_query_cols.split(',')
            # iterate through the columns, one column to a value
            for col in row:
                event.setValue(cols_list[col_count].strip(), col)
                col_count += 1
                # this is the end of an event
            events.append(copy.copy(event))

        # iterated through all events
        return events

    def getFile(self, file_name, directory):

        """ Get the path to the file in the directory if it exists.
            If not, then return the path to RMS root directory


        Arguments:
            file_name: [string] name of file
            directory: [string] path to preferred directory

        Return:
            file: [string] Path to platepar
        """

        file_list = []
        if os.path.isfile(os.path.join(directory, file_name)):
            file_list.append(str(os.path.join(directory, file_name)))
            return file_list
        else:

            if os.path.isfile(os.path.join(os.path.expanduser(self.config.config_file_name), file_name)):
                file_list.append(str(os.path.join(os.path.expanduser(self.config.config_file_name), file_name)))
                log.info("Was looking for {}, returning {} as fallback .config file".format(file_name, self.config.config_file_name))
                return file_list
        return []

    def getPlateparFilePath(self, event):

        """ Get the path to the best platepar from the directory matching the event time


        Arguments:
            event: [event]

        Return:
            file: [string] Path to platepar.
        """

        platepar_file = ""

        if len(self.getCapturedDirectoryList(event)) > 0:
            platepar_file_list = self.getFile(self.syscon.platepar_name, self.getCapturedDirectoryList(event)[0])
            if len(platepar_file_list) > 0:
                platepar_file = platepar_file_list[0]
            else:
                platepar_file = os.path.join(self.syscon.config_file_path, self.syscon.platepar_name)
                pass

        return platepar_file

    def getCapturedDirectoryList(self, event):

        """ Get the paths of directories which may contain files associated with an event

         Arguments:
             event: [event]

         Return:
             directorylist: [list of paths] List of directories
        """

        directory_list = []
        event_time = convertGMNTimeToPOSIX(event.dt)

        # iterate across the folders in CapturedFiles and convert the directory time to posix time
        if os.path.exists(os.path.join(os.path.expanduser(self.config.data_dir), self.config.captured_dir)):
            for night_directory in os.listdir(
                    os.path.join(os.path.expanduser(str(self.config.data_dir)),
                                 str(self.config.captured_dir))):
                # Skip over any directory which does not start with the stationID and warn
                if night_directory[0:len(self.config.stationID)] != self.config.stationID:
                    continue
                # Do not add any files, only add directories
                if not os.path.isdir(os.path.join(os.path.expanduser(self.config.data_dir), self.config.captured_dir,night_directory)):
                    continue
                directory_POSIX_time = convertGMNTimeToPOSIX(night_directory[7:22])
                # if the POSIX time representation is before the event, and within 16 hours add to the list of directories
                # most unlikely that a single event could be split across two directories, unless there was large time uncertainty
                if directory_POSIX_time < event_time and (event_time - directory_POSIX_time).total_seconds() < 16*3600:
                    directory_list.append(
                        os.path.join(os.path.expanduser(self.config.data_dir), self.config.captured_dir,
                                     night_directory))
        return directory_list



    def findEventCapturedFiles(self, event, directory_list, file_extension_list):

        """Take an event, directory list and an extension list and return paths to files

           For .fits files always return at least the closest previous event
           The previous file compared to the event time is held in a variable.
           If the file being compared is the first file after the event time, put the previous file into the list,
           if it is not already there.

       Arguments:
            event: [event] Event of interest
            directory_list: [list of paths] List of directories which may contain the files sought
            file_extension_list: [list of extensions] List of file extensions such as .fits, .bin

       Return:
            file_list: [list of paths] List of paths to files
        """
        
        try:
            event_time = dateutil.parser.parse(event.dt)

        except:
            event_time = convertGMNTimeToPOSIX(event.dt)

        seeking_first_fits_after_event = True # to prevent warning of possibly uninitialised variable
        file_list = []

        # Iterate through the directory list, appending files with the correct extension

        last_fits_file = None
        for directory in directory_list:
            for file_extension in file_extension_list:
                # get the directory into name order
                dirlist = os.listdir(directory)
                dirlist.sort()
                if file_extension == ".fits":
                    fits_list = glob.glob(os.path.join(directory,"*.fits"))
                    fits_list.sort()

                    if len(fits_list) == 0:
                        # If fits_list is empty then return an empty list
                        log.info("No fits files in {}".format(directory))
                        return file_list
                    else:
                        # Initialise last_fits_file with the first from the list
                        last_fits_file = fits_list[0]

                        seeking_first_fits_after_event = True
                for file in dirlist:
                    if file.endswith(file_extension):
                        file_POSIX_time = convertGMNTimeToPOSIX(file[10:25])
                        if abs((file_POSIX_time - event_time).total_seconds()) < event.time_tolerance:
                            file_list.append(os.path.join(directory, file))

                        if file_extension == ".fits":
                        # if this is the first fits file after the event time, add the previous fits file
                        # unless already in the list
                            if file_POSIX_time > event_time and seeking_first_fits_after_event:
                                if last_fits_file not in file_list:
                                    file_list.append(os.path.join(directory, last_fits_file))
                                    seeking_first_fits_after_event = False
                            last_fits_file = file
        return file_list

    def getCapturedFileList(self, event):

        """Take an event, return paths to files from captured_dir

       Arguments:
           event: [event] Event of interest

       Return:
           file_list: [list of paths] List of paths to files
        """

        file_list = []

        file_list += self.findEventCapturedFiles(event, self.getCapturedDirectoryList(event), [".fits", ".bin"])

        # Have to use system .config file_name here because we have not yet identified the files for the event
        if len(self.getCapturedDirectoryList(event)) > 0:
            file_list += self.getFile(os.path.basename(self.syscon.config_file_name), self.getCapturedDirectoryList(event)[0])
            file_list += [self.getPlateparFilePath(event)]
            #log.info("File list {}".format(file_list))
        return file_list

    def searchByTime(self, event, search_from_list=None, suffix_list=None, duration_list=None, log_returned_files=False):
        """Take an event, return paths to files from subdirs in search_from_list

        Arguments:
            event: [event] Event of interest.

        Keyword arguments:
           search_from_list: [list] List of paths under config.data_dir to search, default None
                                If None, then self.config.video_dir and self.config.frame_dir
                                are searched.

            suffix_list: [list] List of suffixes to search in the same order as search_from_list. If not passed
                                then ['mkv', 'jpg'] are used.
            duration_list: [list] List of durations, same order as search_from_list. If not passed, then
                                [self.config.raw_video_duration, self.config.frame_save_aligned_interval]
            log_returned_files: [bool] Optional, default false, if true log every returned file

        Return:
            file_list: [list of paths] List of paths to files.

        """

        # Create a set which will hold all the candidate files
        time_matched_path_and_file_set = set()

        # Initialise the keyword variables
        if search_from_list is None:
            search_from_list = [self.config.video_dir, self.config.frame_dir]

        if suffix_list is None:
            suffix_list = ['mkv', 'jpg']

        if duration_list is None:
            duration_list = [self.config.raw_video_duration, self.config.frame_save_aligned_interval]

        # Populate the candidate file set with all the files from the list of starting search points
        for search_from, suffix, duration in zip(search_from_list, suffix_list, duration_list):
            candidate_file_set = set()
            search_from = os.path.join(self.config.data_dir, search_from)
            if not os.path.exists(search_from):
                continue
            for root, dir_list, file_list in os.walk(search_from):
                candidate_file_set.update(file_list)


            # Get all the files where the file name timestamp is inside the time tolerance
            time_matched_file_set = set()

            for f in candidate_file_set:

                # Continue for any file which does not fit the expected patterns
                if not f.startswith(self.config.stationID):
                    continue
                if not f.endswith(suffix):
                    continue
                if not len(f.split("_")) == 5:
                    continue

                # Convert file start and end times to python time objects, and check time_tolerance
                file_start_time = convertGMNTimeToPOSIX(f"{f.split('_')[1]}_{f.split('_')[2]}")
                file_end_time = file_start_time + datetime.timedelta(seconds=duration)
                times_list = [file_start_time, file_end_time]
                event_time = convertGMNTimeToPOSIX(event.dt)

                # Sort the times list, so that the first element is before the second
                times_list.sort()

                # Now check the times
                for time_point in times_list:
                    time_delta = abs(time_point - event_time).total_seconds()
                    # Is the event_time point within tolerance of the start and end, or between the start and end
                    if time_delta < int(event.time_tolerance) or times_list[0] <= event_time <= times_list[1]:
                        if log_returned_files:
                            log.info(f"Adding {f} with a time_delta of {time_delta}")
                        time_matched_file_set.add(f)

            # Iterate through the directory, converting filenames to full paths
            for root, dir_list, file_list in os.walk(search_from):
                for f in file_list:
                    if f in time_matched_file_set:
                        time_matched_path_and_file_set.add(os.path.join(root, f))

        # Return as sorted list, to keep logging tidy
        time_matched_path_and_file_list = list(time_matched_path_and_file_set)
        time_matched_path_and_file_list.sort()

        if log_returned_files:
            log.info(f"For event at {event.dt} with time tolerance {event.time_tolerance}")
            log.info("Returning: ")
            for f in time_matched_path_and_file_list:
                log.info(f"         {f}")

        return time_matched_path_and_file_list


    def trajectoryVisible(self, rp, event):

        """Given a platepar and an event, calculate the centiles of the trajectory which would be in the FoV.
        Working is in ECI, relative to the station coordinates.

        Arguments:
            rp: [platepar] reference platepar
            event: [event] event of interest

        Return:
            points_in_fov: [integer] the number of points out of 100 in the field of view.
            start_distance: [float] the distance in metres from the station to the trajectory start.
            start_angle: [float] the angle between the vector from the station to start of the trajectory
                        and the vector of the centre of the FOV.
            end_distance: [float] the distance in metres from the station to the trajectory end.
            end_angle: [float] the angle between the vector from the station to end of the trajectory
                        and the vector of the centre of the FOV.
            fov_ra: [float]  field of view Ra (degrees).
            fov_dec: [float] fov_dec of view Dec (degrees).

        """
        # Calculate diagonal FoV of camera
        diagonal_fov = np.sqrt(rp.fov_v**2 + rp.fov_h**2)

        # Calculation origin will be the ECI of the station taken from the platepar
        jul_date = datetime2JD(convertGMNTimeToPOSIX(event.dt))
        origin = np.array(geo2Cartesian(rp.lat, rp.lon, rp.elev, jul_date))

        # Convert trajectory start and end point coordinates to cartesian ECI at JD of event
        traj_sta_pt = np.array(geo2Cartesian(event.lat, event.lon, event.ht*1000, jul_date))
        traj_end_pt = np.array(geo2Cartesian(event.lat2, event.lon2, event.ht2*1000, jul_date))

        # Make relative (_rel) to station coordinates
        stapt_rel, endpt_rel = traj_sta_pt - origin, traj_end_pt - origin

        # trajectory vector, and vector for traverse
        traj_vec = traj_end_pt - traj_sta_pt
        traj_inc = traj_vec/100

        # the az_centre, alt_centre of the camera
        az_centre, alt_centre = platepar2AltAz(rp)

        # calculate Field of View RA and Dec at event time, and
        fov_ra, fov_dec = altAz2RADec(az_centre, alt_centre, jul_date, rp.lat, rp.lon)

        fov_vec = np.array(raDec2Vector(fov_ra, fov_dec))

        # iterate along the trajectory counting points in the field of view
        points_in_fov = 0
        for i in range(0, 100):
            point = (stapt_rel + i*traj_inc)
            point_fov = angularSeparationVectDeg(vectNorm(point), vectNorm(fov_vec))
            if point_fov < diagonal_fov/2:
                points_in_fov += 1

        # calculate some additional information for confidence
        start_distance = (np.sqrt(np.sum(stapt_rel**2)))
        start_angle = angularSeparationVectDeg(vectNorm(stapt_rel), vectNorm(fov_vec))
        end_distance = (np.sqrt(np.sum(endpt_rel**2)))
        end_angle = angularSeparationVectDeg(vectNorm(endpt_rel), vectNorm(fov_vec))

        return points_in_fov, start_distance, start_angle, end_distance, end_angle, fov_ra, fov_dec

    def trajectoryThroughFOV(self, event):

        """For the trajectory contained in the event, calculate if it passed through the FoV defined by the
        of the time of the event.

        Arguments:
            event: [event] Calculate if the trajectory of this event passed through the field of view.

        Return:
            pts_in_FOV: [integer] Number of points of the trajectory split into 100 parts
                                   apparently in the FOV of the camera.
            sta_dist: [float] Distance from station to the start of the trajectory.
            sta_ang: [float] Angle from the centre of the FoV to the start of the trajectory.
            end_dist: [float] Distance from station to the end of the trajectory.
            end_ang: [float] Angle from the centre of the FoV to the end of the trajectory.
        """

        # Read in the platepar for the event
        rp = Platepar()
        if self.getPlateparFilePath(event) == "":
            rp.read(os.path.abspath('.'))
        else:
            rp.read(self.getPlateparFilePath(event))

        pts_in_FOV, sta_dist, sta_ang, end_dist, end_ang, fov_RA, fov_DEC = self.trajectoryVisible(rp, event)
        return pts_in_FOV, sta_dist, sta_ang, end_dist, end_ang, fov_RA, fov_DEC

    def assembleEventFiles(self, event, file_list, event_monitor_directory, upload_filename, this_event_directory,
                           keep_files=False, test_mode=False, write_log=False):

        """ Copy the files of an event to one directory, make MP4s, stacks and jpgs, and pack them into an archive.

        Arguments:
            event: [event] the event to be uploaded.
            file_list: [list of paths] the files to be uploaded.
            event_monitor_directory: [path] the working directory, where the archive is made.
            upload_filename: [string] name of the archive without the extension.
            this_event_directory: [path] the directory in which the files are assembled.

        Keyword arguments:
            keep_files: [bool] keep the directory with the files.
            test_mode: [bool] if True no archive is made.
            write_log: [bool] log more information.

        Return:
            [bool] False if the files are too large to be uploaded, True otherwise.

        """

        # create a new event directory
        if not os.path.exists(this_event_directory):
            os.makedirs(this_event_directory)

        # put all the files from the filelist into the event directory
        pack_size = 0
        for file in file_list:
            if file is None:
                log.info("File name None passed")
            else:
                if os.path.exists(file):
                    pack_size += os.path.getsize(file)
                else:
                    log.info("File {} was not found, not adding to size.".format(file))
        if write_log:
            log.info("File pack ({:.0f}MB) assembly started".format(pack_size/1024/1024))

        # Don't upload things which are too large
        if pack_size > 1000*1024*1024:
            log.warning("File pack too large")
            return False

        for file in file_list:
            if file is None:
                if write_log:
                    log.info("None file passed - ignoring")
            else:
                if os.path.exists(file):
                    if write_log:
                        log.info("Adding {} to payload at {}".format(os.path.basename(file), os.path.basename(this_event_directory)))
                    shutil.copy(file, this_event_directory)
                else:
                    if write_log:
                        log.info("Not adding {} to payload as file not found".format(file))
        if write_log:
            log.info("File pack assembled")

        # Show progress before the image products, which take a while on large file packs
        beatHeartbeat(getattr(self, 'heartbeat', None))

        stackFFs(this_event_directory, "jpg", captured_stack=True, print_progress=False)

        # convert bins to MP4
        for file in file_list:
            #Guard against FS files getting into binViewer
            if file is None:
                continue
            if file.endswith(".bin") and sys.version_info[0] >= 3 and os.path.basename(file)[0:2] != "FS":

                # Show progress at every video
                beatHeartbeat(getattr(self, 'heartbeat', None))

                fr_file = os.path.basename(file)
                ff_file = convertFRNameToFF(fr_file)

                try:
                    if write_log:
                        log.info("this_event_directory {}".format(this_event_directory))
                        log.info("ff_file {}, fr_file {}".format(ff_file, fr_file))
                    view(this_event_directory, ff_file, fr_file, self.syscon, hide=True, add_timestamp=True, extract_format="mp4")
                except:

                    log.error("Converting {} to mp4 failed".format(file))
                    log.error("this_event_directory {}".format(this_event_directory))
                    log.error("convertFRNameToFF {}".format(ff_file))
                    log.error("fr_file {}".format(fr_file))

        # Show progress before the images of the FF files
        beatHeartbeat(getattr(self, 'heartbeat', None))

        batchFFtoImage(os.path.join(this_event_directory), "jpg", add_timestamp=True,
                        ff_component='maxpixel')

        with open(os.path.join(this_event_directory, "event_report.txt"), "w") as info:
            info.write(event.eventToString())

        # remove any leftover .bz2 files
        if not keep_files:
            if os.path.isfile(os.path.join(event_monitor_directory, "{}.tar.bz2".format(upload_filename))):
                os.remove(os.path.join(event_monitor_directory, "{}.tar.bz2".format(upload_filename)))

        if not test_mode:
            if os.path.isdir(event_monitor_directory) and upload_filename != "":
                if write_log:
                    log.info("Making archive of {}".format(os.path.join(event_monitor_directory, upload_filename)))
                base_name = os.path.join(event_monitor_directory,upload_filename)
                root_dir = os.path.join(event_monitor_directory,upload_filename)
                archive_name = shutil.make_archive(base_name, 'bztar', root_dir, logger=log)
            else:
                log.info("Not making an archive of {}, not sensible.".format(os.path.join(event_monitor_directory)))

        # Remove the directory where the files were assembled
        if not keep_files:
            if os.path.exists(this_event_directory) and this_event_directory != "":
                shutil.rmtree(this_event_directory)

        return True

    def doUpload(self, event, evcon, file_list, keep_files=None, no_upload=None, test_mode=False, write_log=False):

        """Move all the files to a single directory. Make MP4s, stacks and jpgs
           Archive into a bz2 file and upload, using paramiko. Delete all working folders.

        Arguments:
            event: [event] the event to be uploaded.
            evcon: [path] path to the config file for the event.
            file_list: [list of paths] the files to be uploaded.
            keep_files: [bool] keep the files after upload. None (default) uses the setting of the monitor.
            no_upload: [bool] if True do everything apart from uploading. None (default) uses the setting of the
                monitor.
            test_mode: [bool] if True prevents upload.

        Return:
            uploadstatus: [bool] status of upload.

        """

        # Use the settings of the monitor unless the caller sets them
        if keep_files is None:
            keep_files = getattr(self, 'keep_files', False)
        if no_upload is None:
            no_upload = getattr(self, 'no_upload', False)

        if self.eventUploaded(event.uuid):
            log.warning("Call to doUpload for already uploaded event {}".format(event.dt))

        if self.eventProcessed(event.uuid):
            log.warning("Call to doUpload for already processed event {}".format(event.dt))

        # A run without uploads (-n) leaves the event unprocessed, so the station's own monitor still uploads it,
        #   and assembles its files only once
        previews_done = None
        if no_upload and (not test_mode):
            self.uploads_deferred.add(event.uuid)

            previews_done = getattr(self, 'previews_done', None)
            if (previews_done is not None) and (event.uuid in previews_done):
                log.info("Run without uploads - the files of the event at {} were already assembled".format(
                    event.dt))
                return False

        # Leave the upload to the next check if this check has used up its upload attempts, before the files
        #   are assembled
        if (not no_upload) and (not test_mode) and (self.upload_attempts_left <= 0):
            log.info("No upload attempts left in this check, the upload of the event at {} is left to the next "
                     "check".format(event.dt))
            self.uploads_deferred.add(event.uuid)
            return False

        # A run without uploads works in its own directory, so the files it keeps are not removed by the uploads
        #   of the station's monitor
        if no_upload:
            event_monitor_directory = os.path.expanduser(os.path.join(self.syscon.data_dir, "EventMonitorNoUpload"))
        else:
            event_monitor_directory = os.path.expanduser(os.path.join(self.syscon.data_dir, "EventMonitor"))
        upload_filename = "{}_{}_{}".format(evcon.stationID, event.dt, sanitise(event.suffix))
        # Try and bake the camera network name and group name into the path structure of the archive
        if evcon.network_name is not None and evcon.camera_group_name is not None:
            #create path for this_event_directory
            #get rid of spaces from network name and group name
            this_event_directory = os.path.join(event_monitor_directory,
                                                    upload_filename,
                                                        sanitise(evcon.network_name),
                                                            sanitise(evcon.camera_group_name),
                                                                sanitise(evcon.stationID))

            log.info("Network {} and group {} so creating {}"
                                .format(sanitise(evcon.network_name),sanitise(evcon.camera_group_name), this_event_directory))
        else:
            this_event_directory = os.path.join(event_monitor_directory, upload_filename, sanitise(evcon.stationID))
            if write_log:
                log.info("Network and group not defined so creating {}".format(this_event_directory))

        # get rid of the eventdirectory, should never be needed
        if not keep_files:
            if os.path.exists(this_event_directory) and event_monitor_directory != "" and upload_filename != "":
                shutil.rmtree(this_event_directory)


        # Give up on an event which has used up its tries. A try is counted before the work starts, so an event
        #   which kills the monitor every time (e.g. out of memory) is given up as well
        if not test_mode:
            if self.eventTries(event) >= EVENT_MONITOR_MAX_TRIES:
                self.giveUpOnEvent(event, "it was tried in {:d} checks".format(EVENT_MONITOR_MAX_TRIES))
                return False

            self.countEventTry(event)

        # Assemble the files only when they can be uploaded, so nothing is written to the disk while the internet
        #   is down
        if (not no_upload) and (not test_mode) and (not self.waitForServer(event)):
            self.deferOrGiveUp(event)
            return False

        # Assemble the files only once: a failure such as a full disk would repeat at every check, and every try
        #   writes all the files again
        try:
            assembled = self.assembleEventFiles(event, file_list, event_monitor_directory, upload_filename,
                this_event_directory, keep_files=keep_files, test_mode=test_mode, write_log=write_log)
            failure = None if assembled else "its files are too large"

        except Exception:
            if test_mode:
                raise
            log.exception("Assembling the files of the event at {} failed".format(event.dt))
            failure = "its files could not be assembled"

        if failure is not None:

            # Free the disk space first, the database can not be written on a full disk
            if not keep_files:
                shutil.rmtree(event_monitor_directory, ignore_errors=True)

            if not test_mode:
                self.giveUpOnEvent(event, failure)

            return False

        # The files of a run without uploads are now assembled, and are not assembled again in this run
        if previews_done is not None:
            previews_done.add(event.uuid)

        # Set the upload status to false - every path through the code will set this.
        upload_status = False

        if not no_upload and not test_mode:
            # Make the upload attempts left in this check, without a delay before the first one and with a
            #   longer delay (with some random element) after every failure. A stop ends the delay and the
            #   attempts
            if write_log:
                log.info("Upload of {} - first attempt".format(event_monitor_directory))
            retry = 0
            while (self.upload_attempts_left > 0) and (not self.exit.is_set()):
                retry += 1
                self.upload_attempts_left -= 1
                self.upload_tried_at[event.uuid] = self.check_number
                beatHeartbeat(getattr(self, 'heartbeat', None))
                # Upload only the archive of this event (archives of runs which kept their files stay behind)
                archives = glob.glob(os.path.join(event_monitor_directory, "{}.tar.bz2".format(upload_filename)))

                # Make the upload
                upload_status = uploadSFTP(self.syscon.hostname, self.syscon.stationID.lower(),
                                 event_monitor_directory,self.syscon.event_monitor_remote_dir,archives,
                                 rsa_private_key=self.config.rsa_private_key, allow_dir_creation=True, 
                                 port=self.config.host_port,
                                 progress_callback=lambda *args: beatHeartbeat(getattr(self, 'heartbeat', None)))


                if upload_status:
                    log.info("Upload of {} - attempt no {} was successful".format(event_monitor_directory, retry))
                    self.uploads_done = getattr(self, 'uploads_done', 0) + 1
                    # set to the fast check rate after an upload,
                    # unless already set to run faster than that, possibly for future event reporting
                    self.check_interval = self.syscon.event_monitor_check_interval_fast if self.check_interval > self.syscon.event_monitor_check_interval_fast else self.check_interval
                    log.info("Now checking at {:.1f} minute intervals".format(self.check_interval))
                    # Exit loop if upload was successful
                    break

                elif self.upload_attempts_left > 0:
                    self.waitBeforeRetry(retry)
                    log.info("Retrying upload of {}. This is retry {}".format(event_monitor_directory, retry))

                else:
                    log.error("Upload failed on attempt {}. No upload attempts left in this check".format(retry))

            # A failed upload is tried again at the next check, unless it failed in too many of them
            if not upload_status:
                self.deferOrGiveUp(event)
        else:
            upload_status = False

        # Keep a copy of the uploaded archive on the station if the config asks for it
        if upload_status and (not keep_files) and (getattr(self.syscon, 'event_monitor_keep_days', 0) > 0):
            keepEventArchive(os.path.join(event_monitor_directory, "{}.tar.bz2".format(upload_filename)),
                self.syscon)

        # Remove the directory - even if the upload was not successful
        if not keep_files:
            shutil.rmtree(event_monitor_directory)
        return upload_status

    def frFileInList(self, file_list):
        """Return true if an FR file is in the list

        Arguments:
            file_list [list] File list

        Return:
            [bool] True if present
        """

        found = False
        for file_to_check in file_list:
            if os.path.basename(file_to_check)[0:2] == "FR" and file_to_check.endswith('bin'):
                found = True

        return found

    def handleFutureEvents(self, observed_event, future_events):
        """Adjust the eventmonitor timer loop to capture future events as quickly as possible

        Arguments:
            observed_event: [event] The observed event.
            future_events: [int] The count of future events.

        Return:
            future_events: [int] The count of future events.
            in_future: [bool] True if future events exist.
        """

        if convertGMNTimeToPOSIX(observed_event.dt) + \
                datetime.timedelta(seconds=int(observed_event.time_tolerance)) > RmsDateTime.utcnow():
            time_until_event_end_seconds = (convertGMNTimeToPOSIX(observed_event.dt) -
                                            RmsDateTime.utcnow() +
                                            datetime.timedelta(
                                                seconds=int(observed_event.time_tolerance))).total_seconds()
            future_events += 1
            in_future = True
            log.info("The end of event at {} is in the future by {:.1f} minutes"
                     .format(observed_event.dt, time_until_event_end_seconds/60))
            if time_until_event_end_seconds < float(self.check_interval)*60:
                log.info(
                    "Check interval is set to {:.1f} minutes, however end of future event is only {:.1f} minutes away"
                    .format(float(self.check_interval), time_until_event_end_seconds/60))
                # set the check_interval to the time until the end of the event
                self.check_interval = float(time_until_event_end_seconds)/60
                # random time offset to reduce congestion
                self.check_interval += random.randint(20, 60)/60
                log.info("Check interval set to {:.1f} minutes, so that future event is reported quickly"
                         .format(float(self.check_interval)))
            else:
                log.info(
                    "Check interval is set to {:.1f} minutes, end of future event {:.1f} minutes away, no action required"
                    .format(float(self.check_interval), time_until_event_end_seconds/60))

        else:
            in_future = False

        return future_events, in_future


    def processLatLonEvent(self, observed_event, future_events, ev_con, check_time_start, test_mode=False, write_log=False):

        """ Process a latitude and longitude style event

        Arguments:
            observed_event: [event] The observed event.
            future_events: [int] The count of future events.
            ev_con: [RMS config instance] The config instance appropriate to the event.
            check_time_start: [time object] The clock time of the start of the check.

        Keyword Arguments:
            test_mode: [bool] Optional, default false, inhibits uploads.
            write_log: [bool] Optional, default false, logs more information.

        Return:
            future_events: [int] The count of future events.
            in_future: [bool] true if future events exist.
        """

        # check to see if the end of this event is in the future, if it is then do not process
        # if the end of the event is before the next scheduled execution of event monitor loop,
        # then set the loop to execute after the event ends
        future_events, in_future = self.handleFutureEvents(observed_event, future_events)
        if in_future:
            return future_events, in_future

        log.info("Checks on trajectories for event at {}".format(observed_event.dt))

        # Iterate through the work
        # Events can be specified in different ways, make sure converted to LatLon
        observed_event.latLonAzElToLatLonLatLon()
        # Get the files
        file_list = self.getCapturedFileList(observed_event) + self.searchByTime(observed_event)

        # If there are no files based on time, then mark as processed and continue
        if (len(file_list) == 0 or file_list == [None]) and not test_mode:
            log.info("No files for event - marking {} as processed".format(observed_event.dt))
            self.markEventAsProcessed(observed_event)
            # This moves to next observed_event
            return future_events, in_future

        # move to the next event if we required an FR file but do not have one

        if observed_event.require_FR == 1:
            log.info("Event at {} requires FR file".format(observed_event.dt))
            if not self.frFileInList(file_list):
                log.info("Event at {} skipped - FR required and none found".format(observed_event.dt))
                self.markEventAsProcessed(observed_event)
                return future_events, in_future
            else:
                if write_log:
                    log.info("Event at {} required FR file and file was found".format(observed_event.dt))
        else:
            if write_log:
                log.info("FR file not required for event at {}".format(observed_event.dt))

        # If there is a .config file then parse it as evcon - not the station config
        for file in file_list:
            if file.endswith(".config"):
                ev_con = cr.parse(file)

        # Look for the station code in the stations_required string
        if observed_event.stations_required.find(ev_con.stationID) != -1:
            if self.doUpload(observed_event, ev_con, file_list, test_mode=test_mode):
                log.info("In Stations_Required - marking {} as processed".format(observed_event.dt))
                self.markEventAsProcessed(observed_event)
                if len(file_list) > 0:
                    self.markEventAsUploaded(observed_event, file_list)
            else:
                log.error(
                    "Upload failed for event at {}. Event retained in database for retry.".format(observed_event.dt))
            return future_events, in_future

        # A trajectory which matched at an earlier check is uploaded again without sampling the trajectories
        uploads_matched = getattr(self, 'uploads_matched', {})
        if observed_event.uuid in uploads_matched:
            if self.doUpload(uploads_matched[observed_event.uuid], ev_con, file_list, test_mode=test_mode):
                log.info("Matched at an earlier check - marking {} as processed".format(observed_event.dt))
                self.markEventAsProcessed(observed_event)
                if len(file_list) > 0:
                    self.markEventAsUploaded(observed_event, file_list)
                del uploads_matched[observed_event.uuid]
            else:
                log.error(
                    "Upload failed for event at {}. Event retained in database for retry.".format(observed_event.dt))
            return future_events, in_future

        # Initialise the population of trajectories
        event_population = []
        # If we have any standard deviation definitions then create a population of 1000, else create a population of 1
        if observed_event.hasCartSD() or observed_event.hasPolarSD():
            if write_log:
                log.info("Working with standard deviations")
            event_population = observed_event.appendPopulation(event_population, 1000)
        else:
            if write_log:
                log.info("Working without standard deviations")
            event_population = observed_event.appendPopulation(event_population, 1)

        # Apply SD to the population
        if observed_event.hasCartSD():
            log.info("Applying cartesian standard deviations")
            event_population = observed_event.applyCartesianSD(event_population)
        if observed_event.hasPolarSD():
            log.info("Applying polar standard deviations")
            event_population = observed_event.applyPolarSD(event_population)

        # Add trajectories with elevations from observed value to 15 deg
        if observed_event.elev_is_max:
            if write_log:
                log.info("Rotating trajectory around observed point")
            event_population = observed_event.addElevationRange(event_population, observed_event, 15)

        # Start testing trajectories from the population
        for event in event_population:
            # check if this has already been handled
            if self.eventProcessed(observed_event.uuid):
                break  # do no more work on any version of this trajectory - break exits loop
            # From the infinitely extended trajectory, work out the closest point to the camera
            # ev_con.elevation is the height above sea level of the station in metres, no conversion required
            start_dist, end_dist, atmos_dist = calculateClosestPoint(event.lat, event.lon, event.ht*1000,
                                                                     event.lat2, event.lon2, event.ht2*1000,
                                                                     ev_con.latitude, ev_con.longitude,
                                                                     ev_con.elevation)
            min_dist = min([start_dist, end_dist, atmos_dist])

            # If this version of the trajectory outside the farradius, continue
            if min_dist > event.far_radius*1000 and not test_mode:
                # Do no more work on this version of the trajectory
                continue

            # If trajectory inside the closeradius, then do the upload and mark as processed
            if min_dist < event.close_radius*1000 and not test_mode:
                # this is just for info
                log.info("Event at {} was {:.0f}km away, inside {:.0f}km so is uploaded with no further checks.".format(
                    event.dt, min_dist/1000, event.close_radius))
                check_time_end = RmsDateTime.utcnow()
                check_time_seconds = (check_time_end - check_time_start).total_seconds()
                log.info("Check of trajectories time elapsed {:.2f} seconds".format(check_time_seconds))
                count, event.start_distance, event.start_angle, event.end_distance, event.end_angle, event.fovra, event.fovdec = self.trajectoryThroughFOV(
                    event)
                # If doUpload returned True mark the event as processed and uploaded
                if self.doUpload(event, ev_con, file_list, test_mode=test_mode):
                    log.info("Inside close radius - marking {} as processed".format(observed_event.dt))
                    self.markEventAsProcessed(observed_event)
                    if len(file_list) > 0:
                        self.markEventAsUploaded(observed_event, file_list)
                    break  # Do no more work on any version of this trajectory - break exits loop
                else:
                    log.error("Upload failed for event at {}. Event retained in database for retry.".format(event.dt))

                    # No other version of the trajectory can be uploaded either
                    if observed_event.uuid in self.events_given_up:
                        break

                    # The next check uploads this version of the trajectory again, no other version is needed
                    if observed_event.uuid in self.uploads_deferred:
                        self.uploads_matched[observed_event.uuid] = event
                        break

            # If trajectory inside the farradius, then check if the trajectory went through the FoV
            # The returned count is the number of 100th parts of the trajectory observed through the FoV
            if min_dist < event.far_radius*1000 or test_mode:
                # log.info("Event at {} was {:4.1f}km away, inside {:4.1f}km, consider FOV.".format(event.dt, min_dist/1000, event.far_radius))
                count, event.start_distance, event.start_angle, event.end_distance, event.end_angle, event.fovra, event.fovdec = self.trajectoryThroughFOV(
                    event)
                if count != 0:
                    log.info(
                        "Event at {} had {} points out of 100 in the trajectory in the FOV. Uploading.".format(event.dt,
                                                                                                               count))
                    check_time_end = RmsDateTime.utcnow()
                    check_time_seconds = (check_time_end - check_time_start).total_seconds()
                    log.info("Check of trajectories took {:2f} seconds".format(check_time_seconds))
                    if self.doUpload(observed_event, ev_con, file_list, test_mode=test_mode):
                        self.markEventAsUploaded(observed_event, file_list)
                        if not test_mode:
                            log.info(
                                "Trajectory passed through FoV - marking {} as processed".format(observed_event.dt))
                            self.markEventAsProcessed(observed_event)
                        break  # Do no more work on any version of this trajectory
                    else:
                        log.error(
                            "Upload failed for event at {}. Event retained in database for retry.".format(event.dt))

                        # No other version of the trajectory can be uploaded either
                        if observed_event.uuid in self.events_given_up:
                            break

                        # The next check uploads the event again, no other version of the trajectory is needed
                        if observed_event.uuid in self.uploads_deferred:
                            self.uploads_matched[observed_event.uuid] = observed_event
                            break

                    if test_mode:
                        rp = Platepar()
                        rp.read(self.getPlateparFilePath(event))
                        with open(os.path.expanduser(os.path.join(self.syscon.data_dir, "testlog")), 'at') as logfile:
                            logfile.write(
                                "{} LOC {} Az:{:3.1f} El:{:3.1f} sta_lat:{:3.4f} sta_lon:{:3.4f} sta_dist:{:3.0f} end_dist:{:3.0f} fov_h:{:3.1f} fov_v:{:3.1f} sa:{:3.1f} ea::{:3.1f} \n".format(
                                    convertGMNTimeToPOSIX(event.dt), ev_con.stationID, rp.az_centre, rp.alt_centre,
                                    rp.lat, rp.lon, event.start_distance/1000, event.end_distance/1000, rp.fov_h,
                                    rp.fov_v, event.start_angle, event.end_angle))
                else:

                    if not test_mode:
                        pass

                # Continue with other trajectories from this population
                continue

        return future_events, in_future

    def processRaDecEvent(self, e, future_events, sys_con, check_time_start, test_mode=False):
        """

        Arguments:
            e:[object] Event specification.
            future_events: Number of future events found so far.
            sys_con: [config] RMS event instance for the system.
            check_time_start: [datetime] Start time of the check.

        Keyword Arguments:
            test_mode: [bool] Optional, default false.

        Return:
            future_events: [int] number of future events found
            in_future: [bool] true if future events are found
        """

        e.dt = jd2RMSStyle(e.jd_end)
        future_events, in_future = self.handleFutureEvents(e, future_events)
        e.dt = jd2RMSStyle(e.jd_start)
        if in_future:
            return future_events, in_future

        # Leave the event to the next check if this check has used up its upload attempts, before its products are
        #   made
        if (not test_mode) and (not getattr(self, 'no_upload', False)) and (self.upload_attempts_left <= 0):
            log.info("No upload attempts left in this check, the event between JD {} and {} is left to the next "
                     "check".format(e.jd_start, e.jd_end))
            self.uploads_deferred.add(e.uuid)
            return future_events, in_future

        log.info("Starting work on a RaDec specified event")
        log.info("JD_start  :   {} or {}".format(e.jd_start, jd2Date(e.jd_start, dt_obj=True)))
        log.info("JD_end    :   {} or {}".format(e.jd_end, jd2Date(e.jd_end, dt_obj=True)))
        log.info("Ra        :   {}".format(e.ra))
        log.info("Dec       :   {}".format(e.dec))

        e.suffix = "JD_start_{}_JD_end_{}_Ra_{:.0f}_Dec_{:.0f}".format(round(e.jd_start*100), round(e.jd_end*100), round(e.ra*100), round(e.dec*100))
        generic_file_name = "{}_{}.png".format(sys_con.stationID, e.suffix)
        thumbnail_file_name = "thumbnail_{}".format(generic_file_name)
        calstar_assisted_thumbnail_file_name = "calstar_assisted_thumbnail_{}".format(generic_file_name)
        magnitudes_time_chart_file_name = "magnitudes_time_{}".format(generic_file_name)
        magnitudes_elevation_chart_file_name = "magnitudes_elevation_{}".format(generic_file_name)
        magnitudes_azimuth_chart_file_name = "magnitudes_azimuth_{}".format(generic_file_name)
        magnitudes_azimuth_elevation_chart_file_name = "magnitudes_azimuth_elevation_{}".format(generic_file_name)
        magnitudes_histogram_chart_file_name = "magnitudes_histogram_{}".format(generic_file_name)

        with tempfile.TemporaryDirectory() as radec_event_dir:
            thumbnail_file_path = os.path.join(radec_event_dir, thumbnail_file_name)
            magnitudes_chart_file_path = os.path.join(radec_event_dir, magnitudes_time_chart_file_name)
            magnitudes_elevation_chart_file_path = os.path.join(radec_event_dir, magnitudes_elevation_chart_file_name)
            magnitudes_azimuth_chart_file_path = os.path.join(radec_event_dir, magnitudes_azimuth_chart_file_name)
            magnitudes_azimuth_elevation_chart_file_path = os.path.join(radec_event_dir, magnitudes_azimuth_elevation_chart_file_name)
            magnitudes_histogram_chart_file_path = os.path.join(radec_event_dir, magnitudes_histogram_chart_file_name)

            file_list = []
            file_path = os.path.join(radec_event_dir, thumbnail_file_name)
            e.suffix = "" if e.suffix == "event" else e.suffix


            thumbnail_file_path = saveThumbnailsRaDec(e.ra, e.dec, e.jd_start, e.jd_end, config=sys_con, file_path=thumbnail_file_path)
            if thumbnail_file_path is None:
                return future_events, in_future

            else:
                file_list.append(thumbnail_file_path)

            json_name = os.path.join(radec_event_dir, "{}.{}".format(e.suffix,"json"))
            mags_radec_dict = dictMagsRaDec(sys_con, e.ra, e.dec, e.jd_start, e.jd_end, write_log=False)

            if thumbnail_file_path is not None:


                # Produce a skymap
                pp_dict, config_dict, mask_dict = {}, {}, {}
                pp = Platepar()
                pp.read(os.path.join(os.path.expanduser(sys_con.config_file_path), sys_con.platepar_name))
                mask = loadMask(os.path.join(os.path.expanduser(sys_con.config_file_path), sys_con.mask_file))
                config_dict[sys_con.stationID], pp_dict[sys_con.stationID], mask_dict[sys_con.stationID] = sys_con, pp, mask
                fov_file_name = "FOV_{}_Ra_{:.0f}_Dec_{:.0f}.png".format(sys_con.stationID, e.ra *100, e.dec*100)
                fov_file_path = os.path.join(radec_event_dir, fov_file_name)
                plotFOVSkyMap(pp_dict, config_dict, None,
                                                 output_file_name=fov_file_path,
                                                 masks=mask_dict, north_up=True, show_radec=True,
                                                 radec_list=[[e.ra, e.dec]],
                                                 radec_name_list=["({},{})".format(e.ra, e.dec)])
                if os.path.exists(fov_file_path):
                    file_list.append(fov_file_path)

                with open(json_name, 'w') as f:
                    json.dump(mags_radec_dict, f)
                file_list.append(json_name)
                magnitudes_chart_file_path = dictToMagnitudeTimePlot(sys_con, mags_radec_dict, e, file_path=magnitudes_chart_file_path)

                if magnitudes_chart_file_path is not None:
                    file_list.append(magnitudes_chart_file_path)

                magnitudes_elevation_chart_file_path = dictToMagnitudeElevationPlot(sys_con, pp, mags_radec_dict, e, file_path=magnitudes_elevation_chart_file_path)

                if magnitudes_elevation_chart_file_path is not None:
                    file_list.append(magnitudes_elevation_chart_file_path)


                magnitudes_azimuth_chart_file_path = dictToMagnitudeAzimuthPlot(sys_con, pp, mags_radec_dict, e,
                                                                                    file_path=magnitudes_azimuth_chart_file_path)

                if magnitudes_azimuth_chart_file_path is not None:
                    file_list.append(magnitudes_azimuth_chart_file_path)



                magnitudes_azimuth_elevation_chart_file_path = dictToMagnitudeAzimuthElevationPlot(sys_con, pp, mags_radec_dict, e,
                                                                                    file_path=magnitudes_azimuth_elevation_chart_file_path)

                if magnitudes_azimuth_elevation_chart_file_path is not None:
                    file_list.append(magnitudes_azimuth_elevation_chart_file_path)

                magnitudes_histogram_chart_file_path = dictToMagnitudeHistogram(sys_con, mags_radec_dict, e,
                                                                                    file_path=magnitudes_histogram_chart_file_path)

                if magnitudes_histogram_chart_file_path is not None:
                    file_list.append(magnitudes_histogram_chart_file_path)

                calstar_assisted_thumbnails_path = os.path.join(radec_event_dir, calstar_assisted_thumbnail_file_name)
                file_list.append(dictToThumbnails(sys_con, mags_radec_dict, e, calstar_assisted_thumbnails_path))



            filtered_file_list = []
            for file in file_list:
                if file is not None:
                    if os.path.exists(file):
                        filtered_file_list.append(file)
            file_list = filtered_file_list

            if file_list is None or not len(file_list):
                log.info("Nothing to upload")
            else:
                log.info("{} files to upload".format(len(file_list)))
                if self.doUpload(e, sys_con, file_list):
                    self.markEventAsUploaded(e, file_list)
                    self.markEventAsProcessed(e)

                if os.path.exists(file_path) and os.path.isfile(file_path):
                    os.remove(file_path)

        return future_events, in_future




    def checkEvents(self, ev_con, test_mode = False):

        """
        Arguments:
            ev_con: configuration object at the time of this event

        Return:
            Nothing
        """

        # Get the work to be done

        unprocessed = self.getUnprocessedEventsfromDB(reprocess=False)

        # Every check gets a fresh budget of upload attempts
        self.upload_attempts_left = EVENT_MONITOR_UPLOAD_ATTEMPTS_PER_CHECK
        self.uploads_deferred = set()
        self.uploads_done = 0

        self.tries_counted = set()

        # Leave out the events given up on which are still unprocessed in the database (a run without uploads never
        #   changes it, and a write may have failed)
        unprocessed = [ev for ev in unprocessed if ev.uuid not in self.events_given_up]

        # Forget the tries, upload attempts and matches of events which are no longer waiting (processed or purged)
        unprocessed_uuids = set(ev.uuid for ev in unprocessed)
        self.event_tries = {uuid: n for uuid, n in self.event_tries.items() if uuid in unprocessed_uuids}
        self.upload_tried_at = {uuid: n for uuid, n in getattr(self, 'upload_tried_at', {}).items()
                                if uuid in unprocessed_uuids}
        self.uploads_matched = {uuid: ev for uuid, ev in getattr(self, 'uploads_matched', {}).items()
                                if uuid in unprocessed_uuids}

        # Events never tried go first, then those whose last upload attempt is oldest (stable sort), so every
        #   waiting event gets its turn
        self.check_number = getattr(self, 'check_number', 0) + 1
        unprocessed = sorted(unprocessed, key=lambda ev: self.upload_tried_at.get(ev.uuid, -1))

        future_events = 0
        for observed_event in unprocessed:

            # Show progress at every event
            beatHeartbeat(getattr(self, 'heartbeat', None))

            check_time_start = RmsDateTime.utcnow()

            # A failure in one event is logged and the event stays unprocessed for the next check, so it does not
            #   hold up the other events. An event which fails in too many checks is given up
            try:
                if observed_event.lat != 0 and observed_event.lon !=0:
                    log.info("Working on a lat, lon style event")
                    future_events, in_future = self.processLatLonEvent(observed_event, future_events, ev_con, check_time_start, test_mode)
                    if in_future:
                        continue
                elif observed_event.jd_start != 0 and observed_event.jd_end !=0:
                    if observed_event.ra != 0 and observed_event.dec !=0:
                        future_events, in_future = self.processRaDecEvent(observed_event, future_events, ev_con, check_time_start, test_mode)
                        if in_future:
                            continue

            except Exception:
                log.exception("The check of the event at {} failed".format(observed_event.dt))

                if not test_mode:
                    self.countEventTry(observed_event)
                    if self.eventTries(observed_event) >= EVENT_MONITOR_MAX_TRIES:
                        self.giveUpOnEvent(observed_event,
                            "its check failed, it was tried in {:d} checks".format(EVENT_MONITOR_MAX_TRIES))

                continue

            # End of the processing loop for this event
            if self.eventProcessed(observed_event.uuid):
                log.info("Reached end of checks - {} is processed".format(observed_event.dt))
                check_time_end = RmsDateTime.utcnow()
                check_time_seconds = (check_time_end - check_time_start).total_seconds()
                log.info("Check of trajectories time elapsed {:.2f} seconds".format(check_time_seconds))

            elif observed_event.uuid in self.events_given_up:
                log.info("Reached end of checks - {} is not tried again".format(observed_event.dt))

            # An event whose upload failed stays unprocessed, so the next check tries it again
            elif observed_event.uuid in self.uploads_deferred:
                log.info("Reached end of checks - the upload of {} is tried again at the next check".format(
                    observed_event.dt))

            else:
                check_time_end = RmsDateTime.utcnow()
                check_time_seconds = (check_time_end - check_time_start).total_seconds()
                log.info("Reached end of checks - {} is processed, nothing to upload".format(observed_event.dt))
                log.info("Check of trajectories time elapsed {:.2f} seconds".format(check_time_seconds))
                self.markEventAsProcessed(observed_event)

        if len(unprocessed) - future_events > 1:
            log.info("{} events were processed, EventMonitor work completed"
                     .format(len(unprocessed) - future_events))
        if len(unprocessed) - future_events == 1:
            log.info("{} event was processed, EventMonitor work completed"
                     .format(len(unprocessed) - future_events))

        next_run = (RmsDateTime.utcnow() + datetime.timedelta(minutes=self.check_interval)).replace(microsecond = 0)
        if future_events == 1:
            log.info("{} future event is scheduled, running again at {}"
                     .format(future_events, next_run))
        if future_events > 1:
            log.info("{} future events are scheduled, running again at {}"
                     .format(future_events, next_run))

        return None

    def start(self):
        """ Starts the EventMonitor """

        if testIndividuals(logging = False):
            log.info("EventMonitor function test success")
            super(EventMonitor, self).start()
            log.info("EventMonitor was started")
            log.info("Using {} as fallback directory".format(os.path.join(os.path.abspath("."))))
            log.info("Using {} as config filename".format(self.syscon.config_file_name))
            log.info("Using {} as platepar filename".format(self.syscon.platepar_name))
        else:
            log.error("EventMonitor function test fail - not starting EventMonitor")

    def stop(self):
        """ Stops the EventMonitor. """

        # The parent may not hold a live connection (the child owns its own under
        # 'forkserver'/'spawn'); guard the close accordingly.
        if getattr(self, 'db_conn', None) is not None:
            self.db_conn.close()
        time.sleep(2)
        self.exit.set()

        # Wait for the current check to finish, with a bound: a check stuck in network or file I/O must not
        #   wedge the shutdown of StartCapture (which keeps the station lock while it hangs, so no restart can
        #   run)
        self.join(EVENT_MONITOR_STOP_TIMEOUT)

        # Terminate a process which did not stop in time, and leave it behind if even that does not end it
        if self.is_alive():
            log.warning("EventMonitor did not stop within {:d} s, terminating it".format(
                EVENT_MONITOR_STOP_TIMEOUT))
            self.terminate()
            self.join(5)
            if self.is_alive():
                log.warning("EventMonitor still alive after terminate, leaving it without joining")
                return

        log.info("EventMonitor has stopped")

    def checkDBExists(self):

        """
        Check that the database file exists
        """

        if not os.path.exists(self.event_monitor_db_path):
            self.conn = self.createEventMonitorDB()

        return True

    def getEventsAndCheck(self, start_time=None, end_time=None, testmode=False):
        """
        Gets event(s) from the webpage, or a local file.
        Calls self.addevent to add them to the database
        Calls self.checkevents to see if the database holds any unprocessed events

        Args:
            start_time: time to start checking from.
            end_time: time to start checking to.
            testmode: [bool] if set true looks for a local file, rather than a web address.

        Return:
            Nothing
        """



        events = self.getEventsfromWebPage(testmode)
        # Don't try to iterate over None - this check should never be needed
        if events is None:
            log.warning("Attempt to iterate over None")
            return
        for event in events:
            if event.isReasonable():
                self.addEvent(event)

        # Go through all events and check if they need to be uploaded - this iterates through the database
        self.checkEvents(self.config, test_mode=testmode)

    def run(self):

        """
        Call to start the EventMonitor loop. If the loop has been accelerated following a match
        then this loop slows it down by multiplying the check interval by 1.1.

        The time between checks is the sum of the delay interval, and the time to perform the check and upload.
        No further randomisation is applied, as this is a congestion, not contention problem.

        """

        # Die with the parent: an orphaned monitor would keep checking for events and uploading after
        #   StartCapture was killed, next to the monitor of the restarted instance
        death_signal = setParentDeathSignal()

        # Re-establish logging and signal handling in the child (no-op under 'fork')
        initChildProcess(self.logging_queue, self.config)

        # Exit if the parent died before the death signal was armed, and keep watching the parent where the
        #   death signal does not see it (forkserver)
        exitIfParentGone(self.parent_pid, 'EventMonitor')
        startParentWatch(self.parent_pid, 'EventMonitor', self.exit, death_signal=death_signal)

        # Open a sqlite connection owned by this (child) process. Under 'forkserver'/'spawn'
        # the connection from __init__ is not inherited (it was dropped during pickling);
        # under 'fork' this replaces the inherited connection with a process-local one,
        # avoiding a connection shared across the fork.
        self.db_conn = self.getConnectionToEventMonitorDB()

        # Delay to allow capture to check existing folders - keep the logs tidy. The wait is on the exit flag,
        #   so a stop requested during the delay ends it at once


        waitWithHeartbeat(self.exit, getattr(self, 'heartbeat', None), 60)
        last_check_start_time = RmsDateTime.utcnow()
        while not self.exit.is_set():

            # Show that the loop is alive at every check
            beatHeartbeat(getattr(self, 'heartbeat', None))

            # A failed check is logged and the next one runs as scheduled, so one error never ends the monitor
            try:
                check_start_time = RmsDateTime.utcnow()
                next_check_start_time = (RmsDateTime.utcnow() + datetime.timedelta(minutes=self.check_interval))
                next_check_start_time_str = next_check_start_time.replace(microsecond=0).strftime('%H:%M:%S')
                self.checkDBExists()
                self.getEventsAndCheck(last_check_start_time,next_check_start_time)
                last_check_start_time = check_start_time

                start_time, duration = captureDuration(self.syscon.latitude,
                                                       self.syscon.longitude,
                                                       self.syscon.elevation,
                                                       continuous_capture=self.syscon.continuous_capture)

                if not isinstance(start_time, bool):

                    time_left_before_start = (start_time - RmsDateTime.utcnow())
                    time_left_before_start = time_left_before_start - datetime.timedelta(microseconds=time_left_before_start.microseconds)
                    time_left_before_start_minutes = time_left_before_start.total_seconds()/60
                    next_check_start_time = (RmsDateTime.utcnow() + datetime.timedelta(minutes=self.check_interval))
                    next_check_start_time_str = next_check_start_time.replace(microsecond=0).strftime('%H:%M:%S')
                    log.info('Next EventMonitor run     : {} UTC; {:05.1f} minutes from now'.format(next_check_start_time_str,
                                                                                             self.check_interval))
                    if time_left_before_start_minutes < 120:
                        log.info('Next night capture start  : {} UTC; {:05.1f} minutes from now'.format(str(start_time.strftime('%H:%M:%S')),
                                                                                                 time_left_before_start_minutes))
                    else:
                        log.info('Next night capture start  : {} UTC'.format(str(start_time.strftime('%H:%M:%S'))))
                else:
                    next_check_start_time = (RmsDateTime.utcnow() + datetime.timedelta(minutes=self.check_interval))
                    next_check_start_time_str = next_check_start_time.replace(microsecond=0).strftime('%H:%M:%S')
                    log.info('Next EventMonitor run         : {} UTC {:05.1f} minutes from now'.format(next_check_start_time_str,
                                                                                               self.check_interval))
                    end_time = RmsDateTime.utcnow() + datetime.timedelta(seconds=duration)
                    time_left_before_end_minutes = duration / 60
                    if time_left_before_end_minutes < 120:
                        log.info('Night capture end         : {} UTC; {:05.1f} minutes from now'.format(str(end_time.strftime('%H:%M:%S')),
                                                                                                 time_left_before_end_minutes))

            except Exception:
                log.exception("EventMonitor check failed, trying again in {:.1f} minutes".format(
                    self.check_interval))

            # Wait for the next check, keeping the heartbeat current
            waitWithHeartbeat(self.exit, getattr(self, 'heartbeat', None), 60*self.check_interval)
            # Increase the check interval
            if self.check_interval < self.syscon.event_monitor_check_interval:
                self.check_interval = self.check_interval*1.1



class SupervisedEventMonitor(object):
    """ An event monitor whose process is started again if it dies (killed by the OOM killer, a crash) or hangs
        (its heartbeat stops), so the event checks do not stop until RMS is restarted. A monitor which keeps
        dying (more than max_restarts times within restart_window) is not restarted again and an error is
        logged. A hung monitor is restarted at most once per stale_after, so its restarts stay rare.

    It is used like EventMonitor: start(), stop() and is_alive(). All other attributes are those of the event
    monitor which currently runs. A stop() is never taken for a death.
    """

    def __init__(self, config, max_restarts=EVENT_MONITOR_RESTART_MAX, restart_window=EVENT_MONITOR_RESTART_WINDOW,
            backoff=EVENT_MONITOR_RESTART_BACKOFF, check_interval=EVENT_MONITOR_WATCHDOG_INTERVAL,
            stale_after=None, monitor_class=None):
        """
        Arguments:
            config: [Config] Configuration.

        Keyword arguments:
            max_restarts: [int] Most restarts within restart_window. EVENT_MONITOR_RESTART_MAX by default.
            restart_window: [float] Length of the rolling window of the restart count (s).
                EVENT_MONITOR_RESTART_WINDOW by default.
            backoff: [float] Wait before the first restart in the window (s), doubled with every further
                restart in the window. EVENT_MONITOR_RESTART_BACKOFF by default.
            check_interval: [float] Time between the checks of the monitor process (s).
                EVENT_MONITOR_WATCHDOG_INTERVAL by default.
            stale_after: [float] Age of the heartbeat (s) after which the monitor is taken for hung. None
                (default) for twice the check interval of the config plus EVENT_MONITOR_STALE_MARGIN.
            monitor_class: [class] Class of the monitor process, EventMonitor if None (default).
        """

        # Restarts run in the watchdog thread, maybe while other code has changed the working directory (e.g.
        #   making an archive on old Python versions), so the directories of the monitor are made absolute here,
        #   once
        config = copy.copy(config)
        for name in ('data_dir', 'config_file_path'):
            path = getattr(config, name, None)
            if isinstance(path, str):
                setattr(config, name, os.path.abspath(os.path.expanduser(path)))

        self.config = config
        self.max_restarts = max_restarts
        self.restart_window = restart_window
        self.backoff = backoff
        self.check_interval = check_interval
        self.monitor_class = EventMonitor if (monitor_class is None) else monitor_class

        if stale_after is None:
            stale_after = 2*60*config.event_monitor_check_interval + EVENT_MONITOR_STALE_MARGIN
        self.stale_after = stale_after

        # The event monitor which does the checks, replaced by a new one when its process dies or hangs
        self.monitor = self.monitor_class(config)

        # Times of the restarts (monotonic, s), to count the restarts within the rolling window
        self.restart_times = []

        # Set when the restarts were given up after too many deaths
        self.gave_up = False

        # Serialises the swap of the monitor with stop(), so the monitor which is stopped is the one running
        self._lock = threading.Lock()

        # Hands the stop of a monitor started during stop() to exactly one thread: set by a stop() which did not
        #   wait for the restart (the restart then stops its new monitor), both under the hand-over lock
        self._handover_lock = threading.Lock()
        self._stop_left_restart = False

        # Set when stop() begins (no restarts from then on) and when the monitor has stopped (the watchdog
        #   thread ends)
        self._stopping = threading.Event()
        self._stopped = threading.Event()

        self._started = False
        self._watchdog = None

        # PID of a monitor process which could not be ended (uninterruptible I/O). No new monitor is started while
        #   it lives, so two monitors never work on the same database
        self._unended_pid = None

        # Processes started by the monitor (e.g. a video conversion), noted at every check while it lives, so
        #   they can be ended also after it died (they are no longer its children then)
        self._descendants = {}


    def __getattr__(self, name):
        """ Return the attributes which are not set here from the running event monitor. """

        # The monitor itself is looked up here only before __init__ has set it
        if name == 'monitor':
            raise AttributeError(name)

        return getattr(self.monitor, name)


    def start(self):
        """ Start the event monitor and the watchdog thread which restarts it if it dies or hangs. """

        self.monitor.start()

        # A monitor which failed its function test was not started, so there is nothing to watch
        if self.monitor.pid is None:
            return

        self._started = True

        self._watchdog = threading.Thread(target=self._watch, name='rms-eventmonitor-watchdog')
        self._watchdog.daemon = True
        self._watchdog.start()


    def is_alive(self):
        """ True from start() until stop(), also while a dead or hung monitor waits for its restart or after
            the restarts were given up, so the callers always call stop(), which ends the monitor process.
        """

        return self._started and (not self._stopping.is_set())


    def stop(self):
        """ Stop the event monitor. It is not restarted after this. """

        # Stop the restarts first, so the monitor stopped below is not taken for dead and restarted
        self._stopping.set()

        # Wait for a restart in progress (bounded), so the monitor which it starts is the one which is stopped
        acquired = self._lock.acquire(timeout=EVENT_MONITOR_RESTART_LOCK_TIMEOUT)
        if not acquired:
            log.warning("The event monitor restart did not finish within {:.0f} s, stopping without waiting "
                "for it".format(EVENT_MONITOR_RESTART_LOCK_TIMEOUT))

        # Take the running monitor. A restart still in progress stops the monitor it starts itself
        with self._handover_lock:
            if not acquired:
                self._stop_left_restart = True
            monitor = self.monitor

        if acquired:
            self._lock.release()

        try:
            if monitor.pid is not None:
                monitor.stop()

            # End the processes the monitor started which outlived it (e.g. a conversion left by a monitor which
            #   died and whose restart this stop cancelled)
            killProcesses(self._descendants)
            self._descendants = {}

        finally:

            # End the watchdog thread only after the monitor has stopped (see _watch())
            self._stopped.set()
            if self._watchdog is not None:
                self._watchdog.join(10)


    def heartbeatAge(self):
        """ Return the time since the last heartbeat of the running monitor (s). """

        return time.monotonic() - self.monitor.heartbeat.value


    def _watch(self):
        """ Watchdog thread: check the monitor process and restart it if it died or hung. """

        # The thread runs until the monitor has stopped, not only until stop() begins: under 'fork' the death
        #   signal of a monitor started by this thread fires when this thread ends (see setParentDeathSignal),
        #   which would kill it in the middle of its stop
        while not self._stopped.wait(self.check_interval):

            # No restarts once the stop has begun
            if self._stopping.is_set():
                continue

            # A failed check or restart is logged and tried again at the next check (the restarts stay capped)
            try:
                self._checkMonitor()
            except Exception:
                log.warning("The check of the event monitor failed", exc_info=True)


    def _checkMonitor(self):
        """ Restart the monitor if its process died or its heartbeat is stale, unless it was restarted too
            often.
        """

        monitor = self.monitor
        if self.gave_up:
            return

        # A process which could not be ended is killed again (quietly) until it is gone, then restarted
        if (self._unended_pid is not None) and (monitor.pid == self._unended_pid):
            if monitor.is_alive():
                monitor.kill()
                return

            self._unended_pid = None

        # A live monitor with a recent heartbeat is working. Note the processes it started
        alive = monitor.is_alive()
        heartbeat_age = self.heartbeatAge()
        if alive and (heartbeat_age < self.stale_after):
            descendants = descendantProcesses(monitor.pid)

            # A monitor which died while its processes were read no longer has them as children, so some or all of
            #   them can be missing. Those noted at the last check are kept, so they are ended at the next one
            if not monitor.is_alive():
                self._descendants.update(descendants)
                return

            self._descendants = descendants
            return

        if alive:
            log.error("The event monitor has shown no sign of life for {:.0f} min (limit {:.0f} min), it is "
                "taken for hung".format(heartbeat_age/60, self.stale_after/60))
        else:
            log.error("The event monitor process died (exit code {}).".format(monitor.exitcode))

        # Count the restarts within the rolling window
        now = time.monotonic()
        self.restart_times = [t for t in self.restart_times if (now - t) < self.restart_window]

        # Give up after too many restarts, leaving the monitor as it is. The processes a dead monitor started are
        #   still ended
        if len(self.restart_times) >= self.max_restarts:
            self.gave_up = True
            if not alive:
                killProcesses(self._descendants)
                self._descendants = {}
            log.error("The event monitor was restarted {:d} times within {:.0f} min, it is not restarted again. "
                "No events are checked until RMS is restarted.".format(len(self.restart_times),
                    self.restart_window/60))
            return

        # Wait before the restart, longer after every restart in the window (a stop ends the wait)
        delay = self.backoff*2**len(self.restart_times)
        log.info("Restarting the event monitor in {:.0f} s (restart {:d} of at most {:d} within {:.0f} "
            "min)...".format(delay, len(self.restart_times) + 1, self.max_restarts, self.restart_window/60))
        if self._stopping.wait(delay):
            return

        # A monitor which recovered during the wait (e.g. a slow file operation which finished) is left alone
        if monitor.is_alive() and (self.heartbeatAge() < self.stale_after):
            log.info("The event monitor recovered, it is not restarted")
            return

        # Restart under the lock, so a stop meanwhile waits and then stops the new monitor
        with self._lock:
            if self._stopping.is_set():
                return

            # The new monitor starts only once the old process is gone
            if not self._endMonitor(monitor):
                self._unended_pid = monitor.pid
                log.warning("The event monitor process (PID {}) could not be ended, the new monitor is started "
                    "once it is gone".format(monitor.pid))
                return

            # The restart counts even if it fails, so a restart which keeps failing is capped too
            self.restart_times.append(time.monotonic())
            new = self._startMonitor()

            # Hand the new monitor over. If a stop() did not wait for this restart, it stopped the old monitor and
            #   this thread stops the new one
            with self._handover_lock:
                self.monitor = new
                stop_new = self._stop_left_restart

        # A monitor which failed its function test was not started, so there is nothing to watch any more
        if self.monitor.pid is None:
            self.gave_up = True
            log.error("The restarted event monitor did not start, it is not restarted again. No events are "
                "checked until RMS is restarted.")
            return

        log.info("The event monitor was restarted (PID {}).".format(self.monitor.pid))

        if stop_new:
            new.stop()


    def _endMonitor(self, old):
        """ End a dead or hung monitor process and the processes it started.

        Arguments:
            old: [EventMonitor] The monitor whose process died or hung.

        Return:
            [bool] True if the process is gone, False if it could not be ended.
        """

        # The processes started by the monitor (e.g. a video conversion) would outlive it, so they are killed
        #   first: those noted at the last check, and those it has now (still its children while it lives)
        descendants = dict(self._descendants)
        if old.is_alive():
            descendants.update(descendantProcesses(old.pid))
        killProcesses(descendants)
        self._descendants = {}

        # End the old process: ask it to exit, then terminate it, then kill it. Its database work is lost, the
        #   events it did not finish stay unprocessed in the database and the new monitor checks them again
        old.exit.set()
        if old.is_alive():
            old.terminate()
            old.join(10)
        if old.is_alive():
            old.kill()
            old.join(5)
        if old.is_alive():
            return False

        # Close the database connection of the old monitor in this process (opened by another thread, so the
        #   close can fail; the process does not use it)
        try:
            if getattr(old, 'db_conn', None) is not None:
                old.db_conn.close()
        except Exception:
            log.debug("The database connection of the old event monitor could not be closed", exc_info=True)

        return True


    def _startMonitor(self):
        """ Start a new monitor.

        Return:
            [EventMonitor] The new monitor, started (not started if it failed its function test).
        """

        new = self.monitor_class(self.config)

        # The new monitor's database connection in this process was opened by this thread, which stop() does not
        #   run in. The monitor process opens its own connection, so this one is closed here
        for name in ('db_conn', 'conn'):
            conn = getattr(new, name, None)
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    log.debug("A database connection of the new event monitor could not be closed", exc_info=True)
                setattr(new, name, None)

        new.start()

        return new


def dictToThumbnails(config, observations_dict, event, file_path=None):
    """
    Given a dictionary of observation information, return path to an image of thumbnails.

    Arguments:
        config: [config] RMS config instance.
        observations_dict: [dict] A dictionary of observation data.
        event: [object] Eventmonitor event specification.

    Keyword arguments:
        file_path: [str] File path where the image should be stored, optional default None.

    Return:
        file_path: [str] File path where the image was stored.
    """

    thumbnail_list = []
    if not len(observations_dict):
        return None
    r, d = event.ra, event.dec
    calstar_observation_count = 0
    for j in observations_dict:
        observations = observations_dict.get(j)
        if 'pixels' in observations:
            thumbnail_list.append([observations['fits'], observations['pixels']])
            r = observations['coords']['equatorial']['ra']
            d = observations['coords']['equatorial']['dec']
            calstar_observation_count += 1
    if not len(thumbnail_list):
        log.info("No calstar calibrated thumbnails generated for radec:({:1f},{:1f})".format(r,d))
        return None


    contact_sheet, headings_list, position_list = assembleContactSheet(thumbnail_list)
    plt, fn = renderContactSheet(config, event.jd_start, event.jd_end, contact_sheet, headings_list, position_list, r=r, d=d)
    if plt is None:
        log.info("No transits found - cannot plot")
        return
    else:
        file_path = fn if file_path is None else file_path
        plt.savefig(file_path)
        log.info("CALSTAR calibrated thumbnails saved at {}".format(file_path))
    return file_path


def dictToMagnitudeAzimuthElevationPlot(config, pp, observations_dict, event, file_path=None):
    """
    Given a config file, an observations dict, and an event specification return the path to a plot.

    Arguments:
        config: [object] RMS config instance.
        observations_dict: [dict] Dictionary of observations.
        event: [object] Event specification instance.

    Keyword Arguments:
        file_path: [str] Path to the location where the plot should be saved.

    Return:
        file_path: [str] Path to the location where the file was actually saved.
    """


    magnitude_list, azimuth_list, elevation_list = [], [], []
    if not len(observations_dict):
        return None

    # Initialise variables
    r, d, plt = 0,0, None

    for j in observations_dict:
        observations = observations_dict.get(j)
        magnitude_list.append(observations['photometry']['mag'])
        azimuth_list.append(observations['coords']['horizontal']['az'])
        elevation_list.append(observations['coords']['horizontal']['el'])
        r = observations['coords']['equatorial']['ra']
        d = observations['coords']['equatorial']['dec']
    plt, fn = renderMagnitudeAzElPlot(config, pp, magnitude_list, azimuth_list, elevation_list, event.jd_start, event.jd_end, round(r, 2), round(d, 2))

    if plt is None:
        return
    else:
        file_path = fn if file_path is None else file_path
        plt.savefig(file_path)
    return file_path


def renderMagnitudeAzElPlot(config, pp, magnitude_list, az_list, el_list , e_jd, l_jd, r, d, plot_format=".png"):
    """
    Given a config file, magnitude list, elevation list render a plot showing magnitude variation against time.

    Arguments:
        config: [config] RMS Config instance.
        magnitude_list: [list] List of magnitudes.
        el_list: [list] List of elevations relative to local horizon.
        e_jd: [float] Earliest time in julian date, only used for title.
        l_jd: [float] Latest time in julian date, only used for title.
        r: [float] Right ascension, only used for title.
        d: [float] Declination, only user for title.

    Keyword arguments:
        plot_format: [str] Optional, default png.

    Return:
        plt: [object] Matplot plot instance.
        plot_filename: [str] Filename where the plot was saved.
    """

    if len(magnitude_list):
        x_vals, y_vals, jd_vals = [], [], []
        plot_filename = "{}_r_{}_d_{}_jd_{}_{}_magnitude_azimuth_elevation.{}".format(config.stationID, r, d, e_jd, l_jd, plot_format)

        for elevation in el_list:
            y_vals.append(elevation - pp.alt_centre)

        for azimuth in az_list:
            x_vals.append((((azimuth - pp.az_centre) -180 ) % 360) - 180 )

        title = "{} plot of magnitudes against azimuth and elevation at RA {} Dec {} between jd {:2f} and {:2f}".format(config.stationID,r, d, e_jd, l_jd)
        log.info(title)
        plt.figure(figsize=(areaToGoldenRatioXY(16*12, rotate=True)))

        plt.plot(marker='o', edgecolor='k', label='Magnitude', s=100, c='none', zorder=3)
        plt.scatter(x_vals, y_vals, c=magnitude_list, zorder=3)
        plt.colorbar(label="Magnitude")
        plt.xlabel("Azimuth normalised to camera pointing of {:.1f} degrees +ve from North".format(pp.az_centre))
        plt.ylabel("Elevation normalised to camera pointing of {:.1f} degrees above horizon".format(pp.alt_centre))

        plt.title(title)
        return plt, plot_filename

    else:

        return None, None


def renderMagnitudeElevationPlot(config, pp, magnitude_list, elevation_list, e_jd, l_jd, r, d, plot_format=".png"):
    """
    Given a config file, magnitude list, elevation list render a plot showing magnitude variation against time.

    Arguments:
        config: [config] RMS Config instance.
        magnitude_list: [list] List of magnitudes.
        elevation_list: [list] List of elevations relative to local horizon.
        e_jd: [float] Earliest time in julian date, only used for title.
        l_jd: [float] Latest time in julian date, only used for title.
        r: [float] Right ascension, only used for title.
        d: [float] Declination, only user for title.

    Keyword arguments:
        plot_format: [str] Optional, default png.

    Return:
        plt: [object] Matplot plot instance.
        plot_filename: [str] Filename where the plot was saved.
    """


    if len(magnitude_list):
        x_vals, y_vals, jd_vals = [], [], []
        plot_filename = "{}_r_{}_d_{}_jd_{}_{}_magnitude_elevation.{}".format(config.stationID, r, d, e_jd, l_jd, plot_format)
        for jd, mag in magnitude_list:
            jd_vals.append(jd)
            y_vals.append(mag)

        median_jd =  (min(jd_vals) + max(jd_vals)) /2

        jd_vals_norm = []
        for jd in jd_vals:
            jd_vals_norm.append(jd - median_jd)



        for elevation in elevation_list:
            x_vals.append(elevation - pp.alt_centre)


        title = "{} plot of magnitudes against elevation at RA {} Dec {}".format(config.stationID,r, d)
        plt.figure(figsize=(areaToGoldenRatioXY(16*12, rotate=True)))

        plt.plot(marker='o', edgecolor='k', label='Elevation', s=100, c='none', zorder=3)
        plt.scatter(x_vals, y_vals, c=jd_vals_norm,  zorder=3)
        plt.colorbar(label="Time (jd) - normalise on {:.2f}".format(median_jd))
        plt.ylabel("Magnitude")
        plt.xlabel("Elevation normalised to camera pointing of {:.1f} degrees above horizon".format(pp.alt_centre))

        plt.title(title)

        return plt, plot_filename

    else:
        return None, None


def renderMagnitudeAzimuthPlot(config, pp, magnitude_list, azimuth_list, e_jd, l_jd, r, d, plot_format=".png"):
    """
    Given a config file, magnitude list, elevation list render a plot showing magnitude variation against time.

    Arguments:
        config: [config] RMS Config instance.
        magnitude_list: [list] List of magnitudes.
        azimuth_list: [list] List of azimuth relative to local horizon.
        e_jd: [float] Earliest time in julian date, only used for title.
        l_jd: [float] Latest time in julian date, only used for title.
        r: [float] Right ascension, only used for title.
        d: [float] Declination, only user for title.

    Keyword arguments:
        plot_format: [str] Optional, default png.

    Return:
        plt: [object] Matplot plot instance.
        plot_filename: [str] Filename where the plot was saved.
    """


    if len(magnitude_list):
        x_vals, y_vals, jd_vals = [], [], []
        plot_filename = "{}_r_{}_d_{}_jd_{}_{}_magnitude_azimuth.{}".format(config.stationID, r, d, e_jd, l_jd, plot_format)
        for jd, mag in magnitude_list:
            jd_vals.append(jd)
            y_vals.append(mag)

        median_jd =  (min(jd_vals) + max(jd_vals)) /2

        jd_vals_norm = []
        for jd in jd_vals:
            jd_vals_norm.append(jd - median_jd)



        for azimuth in azimuth_list:
            x_vals.append((((azimuth - pp.az_centre) - 180 ) % 360 ) - 180)


        title = "{} plot of magnitudes against azimuth at RA {} Dec {}".format(config.stationID,r, d)
        plt.figure(figsize=(areaToGoldenRatioXY(16*12, rotate=True)))

        plt.plot(marker='o', edgecolor='k', label='Azimuth', s=100, c='none', zorder=3)
        plt.scatter(x_vals, y_vals, c=jd_vals_norm,  zorder=3)
        plt.colorbar(label="Time (jd) - normalise on {:.2f}".format(median_jd))
        plt.ylabel("Magnitude")
        plt.xlabel("Azimuth normalised to camera pointing of {:.1f} clockwise degrees from North".format(pp.alt_centre))

        plt.title(title)

        return plt, plot_filename

    else:
        return None, None


def renderMagnitudeTimePlot(config, magnitude_list, elevation_list, e_jd, l_jd, r, d, plot_format=".png"):
    """
    Given a config file, magnitude list, elevation list render a plot showing magnitude variation against time.

    Arguments:
        config: [config] RMS Config instance.
        magnitude_list: [list] List of magnitudes.
        elevation_list: [list] List of elevations relative to local horizon.
        e_jd: [float] Earliest time in julian date, only used for title.
        l_jd: [float] Latest time in julian date, only used for title.
        r: [float] Right ascension, only used for title.
        d: [float] Declination, only user for title.

    Keyword arguments:
        plot_format: [str] Optional, default png.

    Return:
        plt: [object] Matplot plot instance.
        plot_filename: [str] Filename where the plot was saved.
    """
    if len(magnitude_list):
        x_vals, y_vals = [], []
        plot_filename = "{}_r_{}_d_{}_jd_{}_{}_magnitude.{}".format(config.stationID, r, d, e_jd, l_jd, plot_format)
        for jd, mag in magnitude_list:
            x_vals.append(jd2Date(float(jd), dt_obj=True))
            y_vals.append(mag)

        start_time, end_time = min(x_vals).strftime("%Y-%m-%d %H:%M:%S"), max(x_vals).strftime("%Y-%m-%d %H:%M:%S")
        title = "{} plot of magnitudes against time at RA {} Dec {} from {} to {}".format(config.stationID, r, d, start_time, end_time)
        plt.figure(figsize=(areaToGoldenRatioXY(16*12, rotate=True)))

        plt.plot(marker='o', edgecolor='k', label='Elevation', s=100, c='none', zorder=3)
        plt.scatter(x_vals, y_vals, c=elevation_list, zorder=3)
        plt.gca().invert_yaxis()
        plt.colorbar(label="Elevation from Horizontal (degrees)")
        seconds_of_observation = (max(x_vals) - min(x_vals)).total_seconds()
        seconds_of_observation = max(1,seconds_of_observation)
        interval_between_ticks = seconds_of_observation/6
        tick_offsets = np.arange(0, seconds_of_observation, interval_between_ticks)
        x_tick_list = []
        date_form = DateFormatter("%Y-%m-%d %H:%M:%S")
        plt.gca().xaxis.set_major_formatter(date_form)
        for offset in tick_offsets:
            x_tick_list.append((min(x_vals) + datetime.timedelta(seconds=offset)).strftime("%Y-%m-%d %H:%M:%S"))
        plt.gca().set_xticks(x_tick_list)
        plt.gca().set_xticklabels(x_tick_list, color='black', fontweight='normal', fontsize='10',
                                  horizontalalignment='center')
        plt.xlabel("Time (UTC)")
        plt.ylabel("Magnitude")

        plt.title(title)

        return plt, plot_filename

    else:
        return None, None

def renderMagnitudeHistogram(config, magnitude_list, e_jd, l_jd, r, d, plot_format=".png"):
    """
    Given a config file, magnitude list, elevation list render a plot showing magnitude variation against time.

    Arguments:
        config: [config] RMS Config instance.
        magnitude_list: [list] List of magnitudes.
        e_jd: [float] Earliest time in julian date, only used for title.
        l_jd: [float] Latest time in julian date, only used for title.
                r: [float] Right ascension, only used for title.
        d: [float] Declination, only user for title.

    Keyword arguments:
        plot_format: [str] Optional, default png.

    Return:
        plt: [object] Matplot plot instance.
        plot_filename: [str] Filename where the plot was saved.
    """
    if len(magnitude_list):
        x_vals, y_vals = [], []
        plot_filename = "{}_r_{}_d_{}_jd_{}_{}_magnitude_histogram.{}".format(config.stationID, r, d, e_jd, l_jd, plot_format)
        for jd, mag in magnitude_list:
            x_vals.append(jd2Date(float(jd), dt_obj=True))
            y_vals.append(mag)

        start_time, end_time = min(x_vals).strftime("%Y-%m-%d %H:%M:%S"), max(x_vals).strftime("%Y-%m-%d %H:%M:%S")
        title = "{} Histogram of magnitudes at RA {} Dec {} from JD {} to {}".format(config.stationID, r, d,
                                                                                          start_time, end_time)
        plt.figure(figsize=(areaToGoldenRatioXY(16*12, rotate=True)))

        plt.hist(y_vals, bins=30, edgecolor='k', label='Magnitude')
        plt.xlabel("Magnitude")
        plt.ylabel("Frequency")

        plt.title(title)

        return plt, plot_filename

    else:
        return None, None


def dictToMagnitudeElevationPlot(config, pp, observations_dict, event, file_path=None):
    """
    Given a config file, an observations dict, and an event specification return the path to a plot.

    Arguments:
        config: [object] RMS config instance.
        observations_dict: [dict] Dictionary of observations.
        event: [object] Event specification instance.

    Keyword Arguments:
        file_path: [str] Path to the location where the plot should be saved.

    Return:
        file_path: [str] Path to the location where the file was actually saved.
    """

    magnitude_list, elevation_list = [], []
    if not len(observations_dict):
        return None

    # Initialise variables
    r, d, plt = 0,0, None

    for j in observations_dict:
        observations = observations_dict.get(j)
        magnitude_list.append([j, observations['photometry']['mag']])
        elevation_list.append(observations['coords']['horizontal']['el'])
        r = observations['coords']['equatorial']['ra']
        d = observations['coords']['equatorial']['dec']

    plt, fn = renderMagnitudeElevationPlot(config, pp, magnitude_list, elevation_list, event.jd_start, event.jd_end, round(r, 2), round(d, 2))

    if plt is None:
        return
    else:
        file_path = fn if file_path is None else file_path
        plt.savefig(file_path)
    return file_path


def dictToMagnitudeAzimuthPlot(config, pp, observations_dict, event, file_path=None):
    """
    Given a config file, an observations dict, and an event specification return the path to a plot.

    Arguments:
        config: [object] RMS config instance.
        observations_dict: [dict] Dictionary of observations.
        event: [object] Event specification instance.

    Keyword Arguments:
        file_path: [str] Path to the location where the plot should be saved.

    Return:
        file_path: [str] Path to the location where the file was actually saved.
    """

    magnitude_list, azimuth_list = [], []
    if not len(observations_dict):
        return None

    # Initialise variables
    r, d, plt = 0,0, None

    for j in observations_dict:
        observations = observations_dict.get(j)
        magnitude_list.append([j, observations['photometry']['mag']])
        azimuth_list.append(observations['coords']['horizontal']['az'])
        r = observations['coords']['equatorial']['ra']
        d = observations['coords']['equatorial']['dec']

    plt, fn = renderMagnitudeAzimuthPlot(config, pp, magnitude_list, azimuth_list, event.jd_start, event.jd_end, round(r, 2), round(d, 2))

    if plt is None:

        return None
    else:
        file_path = fn if file_path is None else file_path
        plt.savefig(file_path)

    return file_path

def dictToMagnitudeTimePlot(config, observations_dict, event, file_path=None):
    """
    Given a config file, an observations dict, and an event specification return the path to a plot.

    Arguments:
        config: [object] RMS config instance.
        observations_dict: [dict] Dictionary of observations.
        event: [object] Event specification instance.

    Keyword Arguments:
        file_path: [str] Path to the location where the plot should be saved.

    Return:
        file_path: [str] Path to the location where the file was actually saved.
    """

    magnitude_list, elevation_list = [], []
    if not len(observations_dict):
        return None

    # Initialise variables
    r, d, plt = 0,0, None

    for j in observations_dict:
        observations = observations_dict.get(j)
        magnitude_list.append([j, observations['photometry']['mag']])
        elevation_list.append(observations['coords']['horizontal']['el'])
        r = observations['coords']['equatorial']['ra']
        d = observations['coords']['equatorial']['dec']

    plt, fn = renderMagnitudeTimePlot(config, magnitude_list, elevation_list, event.jd_start, event.jd_end, round(r, 2), round(d, 2))

    if plt is None:

        return
    else:
        file_path = fn if file_path is None else file_path
        plt.savefig(file_path)

    return file_path

def dictToMagnitudeHistogram(config, observations_dict, event, file_path=None):
    """
    Given a config file, an observations dict, and an event specification return the path to a plot.

    Arguments:
        config: [object] RMS config instance.
        observations_dict: [dict] Dictionary of observations.
        event: [object] Event specification instance.

    Keyword Arguments:
        file_path: [str] Path to the location where the plot should be saved.

    Return:
        file_path: [str] Path to the location where the file was actually saved.
    """

    magnitude_list, elevation_list = [], []
    if not len(observations_dict):
        return None

    # Initialise variables
    r, d, plt = 0,0, None

    for j in observations_dict:
        observations = observations_dict.get(j)
        magnitude_list.append([j, observations['photometry']['mag']])
        r = observations['coords']['equatorial']['ra']
        d = observations['coords']['equatorial']['dec']

    plt, fn = renderMagnitudeHistogram(config, magnitude_list, event.jd_start, event.jd_end, round(r,2), round(d,2))

    if plt is None:

        return
    else:
        file_path = fn if file_path is None else file_path
        plt.savefig(file_path)

    return file_path



def filterCalstarByJD(calstar, config, e_jd, l_jd):
    """
    Given a CALSTAR, config file and a jd range, return the fits files, sorted ascending, within that range.

    Arguments:
        calstar: [struct] CALSTAR structure.
        config: [config] RMS config instance.
        e_jd: [float] Earliest julian date.
        l_jd: [float] Latest julian date.

    Return:
        fits_paths: [list] List of full paths to the fits files within jd range.
    """

    filtered_fits = []
    for fits_file, star_list in calstar[0]:

        # Get date_time jd of this file
        date_time, jd = rmsTimeExtractor(fits_file, asTuple=True)

        # Skip anything which is not in the time window
        if not (e_jd < jd < l_jd):
            continue

        # If too few stars on this specific observation, then ignore
        if len(star_list) < config.min_matched_stars:
            continue
        filtered_fits.append([fits_file, star_list])

    return sorted(filtered_fits)

def getFitsPaths(path_to_search, jd_start, jd_end=None, prefix="FF", extension="fits"):
    """
    Given a list of directories, find the FF files within the jd_range
    Arguments:
        path_to_search: [str] Path to search
        jd_start: [float] Julian start date.
        jd_end: [float] Julian end date.

    Keyword arguments:
        prefix: [str] Optional default FF
        extension: [str] Optional default fits

    Return:
        fits_paths: [list] A list of all the fits files between the JD range
    """
    directories_to_search = filterDirectoriesByJD(path_to_search, jd_start, jd_end)
    jd_end = jd_start if jd_end is None else jd_start

    fits_paths = []
    for directory in directories_to_search:
        directory_list = os.listdir(directory)
        directory_list.sort()
        station_id = os.path.basename(directory).split("_")[0].upper()
        for file_name in directory_list:
            if file_name.startswith("{}_{}".format(prefix, station_id))  \
                                and file_name.endswith(".{}".format(extension)):
                file_jd = rmsTimeExtractor(file_name, asJD=True)
                if file_jd is not None:
                    if jd_start <= file_jd <= jd_end:
                        fits_paths.append(os.path.join(path_to_search, directory, file_name))

    return fits_paths


def dictMagsRaDec(config, r, d, e_jd=0, l_jd=np.inf, max_number_of_images=300, write_log=False):
    """
    Given a config, radec and an optional JD range, return a dictionary of observation information.

    Arguments:
        config: [config] RMS config instance.
        r: [float] Right ascension, degrees.
        d: [float] Declination, degrees.

    Keyword arguments:
        e_jd: [float] Earliest Julian date, optional default 0.
        l_jd: [float] Latest Julian date, optional default infinity.
        write_log: [bool] Optional, default falsem, write to logs

    Return:
        observation_sequence_dict: [dict] JD is key, contains information about observations.
    """

    full_path_to_archived = os.path.expanduser(os.path.join(str(config.data_dir), str(config.archived_dir)))
    full_path_to_default_platepar = os.path.join(config.config_file_path, config.platepar_name)

    directories_to_search = filterDirectoriesByJD(full_path_to_archived, e_jd, l_jd)
    observation_sequence_dict = {}
    number_of_directories_to_search, directories_searched = len(directories_to_search), 0
    for search_dir in directories_to_search:
        image_count = 0
        keys_of_images_list = []
        for j in observation_sequence_dict:
            if 'pixels' in observation_sequence_dict[j]:
                image_count += 1
                keys_of_images_list.append(j)

        if image_count > max_number_of_images:
            if write_log:
                log.info("Sequence dict contains {} images, deleting {} images, selected at random to reach {}"
                     .format(image_count, image_count - max_number_of_images, max_number_of_images))

            while image_count > max_number_of_images:
                random_image_key = random.choice(keys_of_images_list)
                image_count -= 1
                value = observation_sequence_dict.pop(random_image_key)
                index_from_image_list = keys_of_images_list.index(random_image_key)
                keys_of_images_list.pop(index_from_image_list)
                del random_image_key, value

        else:
            if write_log:
                log.info("Sequence dict has {} images".format(image_count))

        dir_jd = rmsTimeExtractor(search_dir, asJD=True)
        directories_searched += 1


        full_path = os.path.join(full_path_to_archived, search_dir)
        full_path_to_session_platepar = os.path.join(full_path, config.platepar_name)
        platepars_all_recalibrated_path = os.path.join(full_path, config.platepars_recalibrated_name)


        pp = Platepar()
        if os.path.exists(platepars_all_recalibrated_path):
            pp_mid_recal = Platepar()
            with open(platepars_all_recalibrated_path, 'r') as fh:
                pp_recal_json = json.load(fh)
                if len(pp_recal_json):
                    midpoint = int(len(pp_recal_json)/2)
                    for fits, i in zip(pp_recal_json, range(0,midpoint)):
                        pass
                    pp_mid_recal.loadFromDict(pp_recal_json[fits])
                    recalibrated_platepar_loaded = True
                else:
                    recalibrated_platepar_loaded = False
        else:
            pp_mid_recal = None
            recalibrated_platepar_loaded = False
            pp_recal_json = None

        # Read in a platepar in the following preference order
        # session platepar, default platepar, the middle recalibrated platepar
        # if no success with any of these, then continue to the next directory
        if os.path.exists(full_path_to_session_platepar):
            pp.read(full_path_to_session_platepar)
        elif os.path.exists(full_path_to_default_platepar):
            os.path.exists(full_path_to_default_platepar)
            pp.read(full_path_to_default_platepar)
        elif recalibrated_platepar_loaded:
            pp = pp_mid_recal
        else:
            continue

        if write_log:
            log.info("Searching directory {} jd={:.2f}, {} of {} for radec:({:.1f},{:.1f}) degrees, camera az,el:({:.1f},{:.1f}) degrees"
                 .format(os.path.basename(search_dir), dir_jd, directories_searched, number_of_directories_to_search, r,
                         d, pp.az_centre, pp.alt_centre))

        # Read in the CALSTARS file

        search_dir_split = os.path.basename(search_dir).split("_")
        session_date, session_time, session_microseconds = search_dir_split[1], search_dir_split[2], search_dir_split[3]
        calstar_name = "CALSTARS_{}_{}_{}_{}.txt".format(config.stationID,session_date, session_time, session_microseconds)
        full_path_calstar = os.path.join(search_dir, calstar_name)
        if os.path.exists(full_path_calstar):
            calstars_path, calstars_name = os.path.dirname(full_path_calstar), os.path.basename(full_path_calstar)
            calstar = readCALSTARS(calstars_path, calstars_name)

        else:
            if write_log:
                log.warnings("Did not find {:s} in {:s}".format(calstar_name, search_dir))
            continue

        dict_from_calstar = calstarRaDecToDict(full_path, config, pp, pp_recal_json, r, d, e_jd, l_jd, calstar)


        if dict_from_calstar is not None:
            observation_sequence_dict.update(dict_from_calstar)

    return observation_sequence_dict



def calstarRaDecToDict(data_dir_path, config, pp, pp_recal_json, r_target, d_target, e_jd, l_jd, calstar,
                       search_sky_radius_degrees=1, centre_on_calstar_coords=True, write_log=False):
    """
    Return a dictionary of information about observations drawn from radec files, and excised images from fits files.

    Arguments:
        data_dir_path: [str] Path to the directory containing the mask file.
        config: [config] RMS config instance.
        pp: [platepar] Platepar instance.
        pp_recal_json: [str] JSON string of recalibrated platepars.
        r_target: [float] Right ascension, degrees, of target.
        d_target: [float] Declination, degrees, of target.
        e_jd: [float] Earliest Julian date to consider.
        l_jd: [float] Latest Julian date to consider
        calstar: [struct] CALSTAR structure.

    Keyword arguments:
        search_sky_radius_degrees: [float] Optional, default 1, radius around radec to find CALSTAR reference.
        centre_on_calstar_coords: [bool] Optional, default True, take the CALSTAR coordinates for the centre of image to excise.

    Return:
        sequence_dict: [dict] Key JD of observation information from this station.
    """

    if write_log:
        log.info("Search CALSTARS file for ra,dec:({:.2f},{:.2f})".format(r_target, d_target))
    observations_with_image_count, observations_without_image_count, total_observations = 0, 0, 0
    captured_directory_path = os.path.join(config.data_dir, config.captured_dir)
    candidate_fits = filterCalstarByJD(calstar, config, e_jd, l_jd)

    if write_log:
        log.info("Processing {} candidate fits files".format(len(candidate_fits)))
    sequence_dict = dict()
    iteration_counter, step = 0, round(len(candidate_fits)/5)
    for fits_file, star_list in candidate_fits:
        iteration_counter += 1
        if iteration_counter % step == 0:
            if write_log:
                log.info("Working on fits {} of {}".format(iteration_counter, len(candidate_fits)))
        date_time, jd = rmsTimeExtractor(fits_file, asTuple=True)
        if pp_recal_json is not None:
            if fits_file in pp_recal_json:
                # If we have a platepar in pp_recal then use it, else just use the last platepar
                pp.loadFromDict(pp_recal_json[fits_file])

        containsRaDec, _, _ = plateparFitsContainsRaDec(r_target, d_target, pp, fits_file, data_dir_path, check_mask=False)
        if not containsRaDec:
            continue
        # Overwrite vignetting coefficient with platepar value

        jd_list, y_list, x_list, intens_sum_list, bg_lvl_list, amp_list, FWHM_list, snr_list, NSatPx_list = (
            [], [], [], [], [], [], [], [], [])

        # Build up lists of data for this image
        for y, x, intens_sum, amplitude, FWHM, bg_lvl, snr, NSatPx in star_list:
            jd_list.append(jd)
            x_list.append(x)
            y_list.append(y)
            intens_sum_list.append(intens_sum)
            bg_lvl_list.append(bg_lvl)
            amp_list.append(amplitude)
            FWHM_list.append(FWHM)
            snr_list.append(snr)
            NSatPx_list.append(NSatPx)

        # Convert to arrays
        jd_arr, x_data, y_data, level_data = np.array(jd_list), np.array(x_list), np.array(y_list), np.array(intens_sum_list)

        # Process data into RaDec and apply magnitude corrections. The CALSTARS entries are stars, so they go
        #   through the star path (catalog directions, like the target they are compared with and the image
        #   coordinates computed back from them below)
        jd, ra, dec, mag_arr = xyToRaDecPP(jd_arr, x_data, y_data, level_data, pp,
                                       jd_time=True, extinction_correction=True)

        for j, x, y, intens_sum, r, d, bg, amp, FWHM, mag, x_cs, y_cs, snr, NSatPX in zip(jd, x_list, y_list,
                                                                intens_sum_list, ra, dec, bg_lvl_list,
                                                                 amp_list, FWHM_list, mag_arr, x_list,
                                                                 y_list, snr_list, NSatPx_list):
            az, el = trueRaDec2ApparentAltAz(r, d, j, pp.lat, pp.lon, refraction=False)
            radius = np.hypot(y - pp.Y_res/2, x - pp.X_res/2)
            actual_deviation_degrees = angularSeparationDeg(r_target, d_target, r, d)
            vignetting, offset = pp.vignetting_coeff, pp.mag_lev
            if correctVignetting(intens_sum, radius, vignetting) > 0.00001:
                mag_recalc = 0 - 2.5*np.log10(correctVignetting(intens_sum, radius, vignetting)) + offset
                mag_recalc = extinctionCorrectionApparentToTrue([mag_recalc], [x], [y], j, pp)[0]
            else:
                mag_recalc = 0

            if mag == np.inf or actual_deviation_degrees >= search_sky_radius_degrees:
                continue




            path_to_ff = os.path.join(data_dir_path, fits_file)
            if not os.path.exists(path_to_ff):
                fits_time_jd = rmsTimeExtractor(path_to_ff, asJD=True)
                path_to_ff = getFitsPaths(captured_directory_path, fits_time_jd)
                if len(path_to_ff):
                    path_to_ff = path_to_ff[0]
                else:
                    path_to_ff = None


            x_from_radec_arr, y_from_radec_arr = raDecToXYPP(np.array([r]), np.array([d]), np.array([j]), pp)
            x_from_radec, y_from_radec = x_from_radec_arr[0], y_from_radec_arr[0]
            if centre_on_calstar_coords:
                x_centre, y_centre = round(x), round(y)
            else:

                x_centre, y_centre = round(x_from_radec), round(y_from_radec)



            if path_to_ff is not None:
                observation_dict = {"fits": fits_file,
                                    "coords": {
                                        "image_coords_from_calstar": {"x": x, "y": y},
                                        "image_coords_from_radec": {"x": x_from_radec, "y": y_from_radec},
                                        "horizontal": {"az": az, "el": el},
                                        "equatorial": {"ra": r, "dec": d}},
                                    "radius": radius,
                                    "photometry": {"bg": bg,
                                                   "amp": amp,
                                                   "FWHM": FWHM,
                                                   "mag": mag,
                                                   "mag_recalc": mag_recalc,
                                                   "p_offset": offset,
                                                   "p_vig": vignetting,
                                                   "snr": snr,
                                                   "nsatpx": NSatPX},
                                    "deviation_from_expected_centre_degrees": actual_deviation_degrees,
                                    "pixels": readCroppedFF(path_to_ff, x_centre, y_centre).tolist()}

                # This has an image, so overwrite something without an image
                if j in sequence_dict:
                    if 'pixels' not in sequence_dict[j]:
                        sequence_dict[j] = observation_dict
                        observations_with_image_count += 1
                        observations_without_image_count -= 1
                else:
                    sequence_dict[j] = observation_dict
                    total_observations += 1

            else:
                observation_dict = {"fits": fits_file,
                                    "coords": {
                                        "image_coords_from_calstar": {"x": x, "y": y},
                                        "image_coords_from_radec": {"x": x_from_radec, "y": y_from_radec},
                                        "horizontal": {"az": az, "el": el},
                                        "equatorial": {"ra": r, "dec": d}},
                                    "radius": radius,
                                    "photometry":   {"bg": bg,
                                                    "amp": amp,
                                                    "FWHM": FWHM,
                                                    "mag": mag,
                                                    "mag_recalc": mag_recalc,
                                                    "p_offset": offset,
                                                    "p_vig": vignetting,
                                                    "snr": snr,
                                                    "nsatpx": NSatPX},
                                    "deviation_from_expected_centre_degrees": actual_deviation_degrees}
                # Only add if this j is not already in the dict
                if j not in sequence_dict:
                    sequence_dict[j] = observation_dict
                    observations_without_image_count += 1
                    total_observations += 1


    if write_log:
        log.info("From this directory:")
        log.info("  Observations with images    {}".format(observations_with_image_count))
        log.info("  Observations without images {}".format(observations_without_image_count))
        log.info("  Total observations:         {}".format(total_observations))

    return sequence_dict


def rmsTimeExtractor(rms_time, asTuple = False, asJD = False, delimiter = None):
    """
    General purpose function to convert *20240819*010235*{123 | 123456} into a datetime object or JD.

    Arguments:
        rms_time: [str] RMS time string, can include a full path, in which case only basename evalued

    Keyword arguments
        asTuple: [bool] Optional, default False, return as a tuple of dt, and JD
        asJD: [bool] Optional, default False, return as a Julian Date
        delimiter: [str] Optional, default None, delimiter to use. If not given, will guess based on first non alpha numeric

    Return:
        time: [various] Time extracted from string
    """

    # Initialise variables
    year, month, day, hour, minute, second = None, None, None, None, None, None

    dt = None
    rms_time = os.path.basename(rms_time)
    # remove any dots, might be filename extension
    rms_time = rms_time.split(".")[0] if "." in rms_time else rms_time

    # Initialise delim in case nothing is detected
    delim = "_"
    # find the delimiter, which is probably the first non alphanumeric character
    if delimiter is None:
        for c in rms_time:
            if c.isnumeric() or c.isalpha():
                continue
            else:
                delim = c
                break
    if delim not in rms_time:
        return None

    field_list = rms_time.split(delim)
    field_count = len(field_list)

    consecutive_time_date_fields = 0

    # Parse rms filename, datestring into a date time object
    for field, field_no in zip(field_list, range (0, field_count)):
        field = field.split(".")[0] if "." in field else field
        if field.isnumeric():
            consecutive_time_date_fields += 1

        # Handle year month day
        if consecutive_time_date_fields == 1:
            if len(field) == 8 or len(field) == 6:

                # This looks like a date field so process the date field
                str_date = field_list[field_no]
                if len(str_date) == 8:
                    year, month, day = int(str_date[:4]), int(str_date[4:6]), int(str_date[6:8])
                    dt = datetime.datetime(year=int(year), month=int(month), day=int(day))

                # Handle 2 digit year format
                if len(str_date) == 6:
                    year, month, day = 2000 + int(str_date[:2]), int(str_date[2:4]), int(str_date[4:6])
                    dt = datetime.datetime(year=int(year), month=month, day=day)
            else:
                dt = 0

        # Handle hour minute second
        if consecutive_time_date_fields == 2:
            if len(field) == 6:
                # Found two consecutive numeric fields followed by a non numeric
                # These are date and time
                str_time = field_list[field_no]
                hour, minute, second = int(str_time[:2]), int(str_time[2:4]), int(str_time[4:6])
                dt = datetime.datetime(year, month , day, hour, minute, second)
            elif len(field) == 4:
                str_time = field_list[field_no]
                hour, minute, second = int(str_time[:2]), int(str_time[2:4]), 0
                dt = datetime.datetime(year, month, day, hour, minute, second)
            else:
                # if the second field is not of length 6 then reset the counter
                consecutive_time_date_fields = 0

        # Handle fractional seconds
        if consecutive_time_date_fields == 3:
            if field.isnumeric():
                # Convert any arbitrary length next field to microseconds
                us = int(field)*(10**(6 - len(field)))
                dt = datetime.datetime(year, month, day, hour, minute, second, microsecond=int(us))
                # Stop looping in all cases
                break
            else:
                # Stop looping in call cases
                break

    if dt is None:
        return dt

    if asTuple:
        return dt, datetime2JD(dt)

    if asJD:
        return datetime2JD(dt)
    else:
        return dt

def checkMaskxy(x, y, mask_path, mask=None):

    """
    True if Point x,y is clear of the mask. If no mask is found at mask_path, returns True

    Arguments:
        x: [int] x coordinate on image.
        y: [int] y coordinate on image.
        mask_path: [str] Path to a mask, not used if a mask is passed.

    Keyword Arguments:
        mask: [struct] Mask structure, optional, default none. Saves time.

    Return:
        [bool]: True if visible, else False.
    """

    if mask is None:
        if os.path.exists(mask_path):
            if os.path.splitext(mask_path) == "bmp":
                m = loadMask(mask_path)
            else:
                path_name = os.path.join(mask_path, "mask.bmp")
                default_mask = os.path.join(getRmsRootDir(), "mask.bmp")
                if os.path.exists(path_name):
                    m = loadMask(os.path.join(mask_path, "mask.bmp"))
                elif os.path.exists(default_mask):
                    m = loadMask(os.path.join(default_mask))
                else:
                    return True
        else:
            return True
    else:
        m = mask

    if m.img[y, x] == 255:
        return True
    else:
        return False

def plateparFitsContainsRaDec(r, d, source_pp, file_name, mask_dir, check_mask=True, mask=None):

    """
    Does a fits file, with a given platepar, contain given radec coordinates?

    Arguments:
        r: [float] right_ascension degrees.
        d: [float] declination degrees.
        source_pp: [object] platepar.
        file_name: [str] file name of the fits file.
        mask_dir: [path] directory holding the mask file.

    Keyword arguments:
        check_mask: [bool] Optional, default true, check if mask is obstructing view of object.
        mask: [struct] mask object, passing the mask in saves time if the same mask will be used lots of times.

    Return:
        [bool] True if contains radec, unobstructed by the mask if check_mask selected.
        x: [float] x coordinate on image.
        y: [float] y coordinate on image.
    """

    # Get the image time from the file_name
    source_JD = rmsTimeExtractor(file_name, asJD=True)

    # Convert r,d to source image coordinates
    r_array = np.array([r])
    d_array = np.array([d])
    jd_arr = np.array([rmsTimeExtractor(file_name, asJD=True)])
    x_arr = np.array([source_pp.X_res/2])
    y_arr = np.array([source_pp.Y_res/2])
    level_arr = np.array([1])
    _, r_centre_pp, dec_centre_pp, _ = xyToRaDecPP(jd_arr, x_arr, y_arr, level_arr, source_pp, jd_time=True)

    # Check the angle, to prevent false positives for objects behind the camera
    angle_from_centre = angularSeparationDeg(r, d, r_centre_pp, dec_centre_pp)[0]

    # this prevents spurious coordinates being generated for r, d outside fov
    if angle_from_centre > max(source_pp.fov_h, source_pp.fov_v)/2:
        return False, 0, 0

    source_x, source_y = raDecToXYPP(r_array, d_array, source_JD, source_pp)
    source_x, source_y = round(source_x[0]), round(source_y[0])

    if 0 < source_x < source_pp.X_res and 0 < source_y < source_pp.Y_res:
        if check_mask:
            if checkMaskxy(source_x,source_y, mask_dir, mask=mask):

                return True, source_x, source_y
            else:
                return False, 0, 0
        else:
            return True, source_x, source_y
    else:
        return False, 0, 0

def renderContactSheet(config, e_jd, l_jd, contact_sheet_array, headings_list, position_list, r=None, d=None, plot_format='png'):

    """
    Given an array, render a contact sheet.

    Arguments:
        config: [config] config for the system.
        e_jd: [float] earliest jd for the event.
        l_jd: [float] latest jd for the event.
        contact_sheet_array: [array] array of the image.
        headings_list: [list] list of headings, usually time for each column.
        position_list: [list] list of the positions.

    Keyword arguments:
        r: [float] right ascension of the object being plotted.
        d: [float] declination of the object being plotted.
        plot_format: [str] format to write out - any format supported by matplotlib.

    Return:
        plt: [object] matplotlib plot.
        plot_filename: [string] path to saved plot.
    """


    if r is None or d is None:
        return None, ""
    r, d = round(r, 2), round(d, 2)
    if len(contact_sheet_array) and len(headings_list) and len(position_list):
        plt.figure(figsize=(16, 12))
        axes = plt.gca()

        plot_filename = "{}_r_{}_d_{}_jd_{}_{}_contact_sheet.{}".format(config.stationID,
                                                                        r, d, e_jd, l_jd, plot_format)
        axes.imshow(contact_sheet_array, cmap='gray')
        start_time = rmsTimeExtractor(headings_list[0]).strftime("%Y-%m-%d %H:%M:%S")
        end_time = rmsTimeExtractor(headings_list[-1]).strftime("%Y-%m-%d %H:%M:%S")
        axes.set_title("{} RA {}, Dec {} from {} to {}".format(config.stationID, r, d, start_time, end_time))
        axes.title.set_size(20)
        plt.xticks(position_list, headings_list, color='black', fontweight='normal', fontsize='10',
                   horizontalalignment='center',  rotation=90)
        return plt, plot_filename
    else:
        return None, ""

def assembleContactSheet(thumbnail_list, x_across=None, border = 1):

    """
    Give a list of thumbnails, assemble into a "contact sheet".

    Arguments:
        thumbnail_list: [list] list of image data.

    Keyword arguments:
        x_across: [int] horizontal width of the plot, default None calculates golden ratio.
        border: [int] separation between thumbnails.

    Return:
        contact_sheet_array: [array] array of the image.
        headings_list: [list] list of the date of the fits file for the image at the top of each column.
        position_list: [list] list of the plot coordinates for the headings.
    """

    contact_sheet_array, headings_list, position_list  = None, [], []
    thumbnail_count = len(thumbnail_list)
    if thumbnail_count < 1:
        return [], [], []

    fits, thumbnail = thumbnail_list[0]

    y_res, x_res = len(thumbnail) + border*2, len(thumbnail[0]) + border*2
    pixels = y_res*x_res*thumbnail_count
    if x_across is None:
        # We are free to calculate our own dimensions, so use golden ratio
        across, down = areaToGoldenRatioXY(pixels)
        across = int(np.ceil(across/x_res)*x_res)
        down = int(np.ceil(down/y_res)*y_res)

        #create an array of zeros
        contact_sheet_array = np.zeros((across, down))

        tn = 0

        for y in range(0, down, y_res):
            if tn == thumbnail_count:
                break
            fits, _ = thumbnail_list[tn]
            headings_list.append(rmsTimeExtractor(fits).strftime("%Y%m%d_%H%M%S"))
            position_list.append(y)
            for x in range(0, across, x_res):
                if tn == thumbnail_count:
                    break

                fits, thumbnail = thumbnail_list[tn]
                contact_sheet_array[x + border:x + x_res - border, y + border:y + y_res - border] = thumbnail
                tn += 1


    return contact_sheet_array, headings_list, position_list

def jd2RMSStyle(jd):
    """
    Given a Julian date, return an RMS style date string

    Arguments:
        jd: [float] Julian date

    Return:
        rms_style_date:[str]
    """

    year,month,day,hour,minute,second,microsecond = jd2Date(jd)
    rms_style_date = "{:04d}{:02d}{:02d}_{:02d}{:02d}{:02d}".format(year,month,day,hour,minute,second)
    return rms_style_date

def areaToGoldenRatioXY(count, rotate=False):
    """
    Given a number of squares, compute the sides of a golden ratio rectangle to contain those squares.

    Arguments:

        count:[float] number of squares
    Keyword arguments:
        rotate:[bool] Optional, default false, rotate the sides

    Return:
        across:[int] Number of squares across
        down:[int] Number of squares down
    """

    gr = (1 + 5**0.5)/2
    down = np.ceil((count*gr)**0.5)

    if down < 1:
        return 0, 0

    across = np.ceil(count/down)

    if rotate:
        return int(down), int(across)
    else:
        return int(across), int(down)

def getFitsPathsAndCoordsRadec(config, earliest_jd, latest_jd, r=None, d=None):
    """
    Arguments:
        config: [config] RMS config instance for the event.
        earliest_jd: [float] Earliest JD considered.
        latest_jd: [float] Latest JD to be considered.
    Keyword arguments
        r: [float] Optional, default None - right ascension, degrees, of object of interest
        d: [float] Optional, default None - declination, degrees, of object of interest

    Return:
        fits_paths_and_coordinates:[list] of [fits_path, x, y] where x and y are the coordinates of radec on image
    """


    full_path_to_captured = os.path.expanduser(os.path.join(config.data_dir, config.captured_dir))
    directories_to_search = filterDirectoriesByJD(full_path_to_captured, earliest_jd, latest_jd)

    stationID = config.stationID


    fits_paths_and_coordinates, mask = [], None
    for directory in directories_to_search:
        mask_path = os.path.join(directory, config.mask_file)
        default_mask_path = os.path.join(getRmsRootDir(), config.mask_file)
        if os.path.exists(mask_path):
            mask = loadMask(mask_path)
        elif os.path.exists(default_mask_path):
            mask = loadMask(default_mask_path)

        pp_path = os.path.join(directory, config.platepar_name)
        pp = None
        if os.path.exists(pp_path):
            pp = Platepar()
            pp.read(pp_path)
        elif os.path.exists(os.path.join(getRmsRootDir(), config.platepar_name)):
            pp = Platepar()
            pp.read(os.path.join(getRmsRootDir(), config.platepar_name))
        elif pp is None:
            continue

        directory_list = os.listdir(directory)
        directory_list.sort()

        for file_name in directory_list:
            if file_name.startswith('FF') and file_name.endswith('.fits') and len(file_name.split('_')) == 6:
                if not earliest_jd < rmsTimeExtractor(file_name, asJD=True) < latest_jd:
                    continue

                if file_name.split('_')[1] == stationID:
                    if r is None and d is None:
                        contains_radec, x, y = True, 0, 0
                    else:

                        contains_radec, x, y = plateparFitsContainsRaDec(r, d, pp, file_name,
                                                                         config.mask_file, check_mask=True, mask=mask)
                    if contains_radec:
                        fits_paths_and_coordinates.append([os.path.join(directory,file_name), x, y])

    return fits_paths_and_coordinates

def createThumbnails(config, r, d, earliest_jd=0, latest_jd=np.inf, max_thumbnails=200, write_log=False):
    """
    Create thumbnails of an object excised from fits files between earliest and latest JD.

    Arguments:
        config: [config] RMS config instance for the event.
        r: [float] right ascension of object in degrees.
        d: [float] declination of object in degrees.
        earliest_jd: [float] earliest jd considered.
        latest_jd: [float] latest jd considered.

    Keyword arguments:
        max_thumbnails: [int] Optional, default 100
        write_log: [bool] Optional, default False, write to logger

    Return:
        thumbnail_list: [list] list of thumbnails.
    """

    # get the paths to all the fits files in the jd window
    if write_log:
        log.info("Looking for fits files between {} and {} at {},{}".format(jd2Date(earliest_jd, dt_obj=True), jd2Date(latest_jd, dt_obj=True), r, d))
    path_coords_list = getFitsPathsAndCoordsRadec(config, earliest_jd, latest_jd, r, d)
    if write_log:
        log.info("Got a list of length {}".format(len(path_coords_list)))
    # initialise a list to hold the cropped image data
    thumbnail_list = []
    fits_len = len(path_coords_list)
    if write_log:
        if fits_len == 0:
            log.info("Did not find ra, dec ({:.2f},{:.2f}) in {} fits files".format(r, d, fits_len))
        elif fits_len == 1:
            log.info("Found ra,dec ({:.2f},{:.2f}) degrees in {} fits file".format(r, d, fits_len))
        else:
            log.info("Found ra,dec ({:.2f},{:.2f}) degrees in {} fits files".format(r, d, fits_len))


    path_coords_list = shortenList(path_coords_list, max_thumbnails)
    fits_len = len(path_coords_list)
    processed, increment = 0, int(fits_len/4)
    increment = max(increment,1)

    for fits_path, x, y in path_coords_list:
        if processed % increment == 0:
            if write_log:
                log.info("Processed {} out of {} thumbnails".format(processed, fits_len))
        thumbnail_list.append([fits_path, readCroppedFF(fits_path, x, y)])
        processed += 1

    return thumbnail_list


def shortenList(input_list, length):
    """
    Given a list and a target length return a list which is of that length by picking
    values from the list at appropriate points. It will not extend a list.

    Arguments:
        input_list: [list] List to be changed
        length: [int] desired length

    Return:
        [list] list of items
    """

    output_list = []
    list_len = len(input_list)
    # Guard against divide by 0
    if length == 0:
        return output_list
    elif list_len > length:
        step_size_float = list_len/length
        next_item_count_float, item_count_int = 0, 0
        for p in input_list:
            if next_item_count_float <= item_count_int:
                output_list.append(p)
                next_item_count_float += step_size_float
            item_count_int += 1


    else:
        output_list = input_list
    return output_list


def saveThumbnailsRaDec(r, d, e_jd=0, l_jd=np.inf, config=None, file_path=None, max_thumbnails=1000):
    """
    Given a right ascension and declination in degrees, plot thumbnails excised from fits files.

    Arguments:
        r: [float] right ascension, degrees, of object.
        d: [float] declination, degrees, of object.

    Keyword arguments:

        e_jd: [float] optional, default 0, earliest JD of interest.
        l_jd: [float] optional, default infinity, latest JD interest.
        config: [config] optional, RMS config instance for the event.
        file_path: [string] optional, file path to be written.
        max_thumbnails: [int] optional, default 100, maximum number of thumbnails

    Return:
        filename: [string] location where thumbnails have been saved.
    """

    target_dir = os.path.dirname(file_path)
    if not os.path.exists(target_dir):
        mkdirP(target_dir)

    thumbnail_list = createThumbnails(config, r, d, earliest_jd=e_jd, latest_jd=l_jd, max_thumbnails=max_thumbnails)
    contact_sheet, headings_list, position_list = assembleContactSheet(thumbnail_list)
    plt, fn = renderContactSheet(config, e_jd, l_jd, contact_sheet, headings_list, position_list, r, d)
    if plt is None:
        return None
    else:
        filename = fn if file_path is None else file_path
        plt.savefig(filename)
        return filename

def exciseFromFF(ff, x_centre, y_centre, width = 50, height = 50, allow_drift_in=False):
    """
    Given a fits structure, and coordinates in that structure, excise a part of that image.

    Arguments:
        ff: [struct] FITS data.
        x_centre: [int] x centre of image to be excised.
        y_centre: [int] y centre of image to be excised.

    Keyword arguments:
        width: [int] Optional, default 50 - width of image to be excised.
        height: [int] Optional, default 50 - height of image to be excised.
        allow_drift_in: [bool] Optional, default false. If True move excised image away from edge to avoid.

    Return:
        ff_excised: [img] Array of intensities, width x height excised from ff.
    """

    # Get resolution
    x_res, y_res = ff.ncols, ff.nrows

    if allow_drift_in:
        # This allows an object to drift into the field of view
        # Establish where we can safely place the centre
        x_centre = max(0.5*width, x_centre)
        x_centre = min(x_res - 0.5*width, x_centre)
        y_centre = max(0.5*height, y_centre)
        y_centre = min(y_res - 0.5*height, y_centre)

        # Compute crop bounds
        x_min, y_min = round(x_centre - 0.5*width), round(y_centre - 0.5*height)
        x_max, y_max = x_min + width, y_min + height

        # Crop into a new array
        print("Cropping from {},{} to {},{}".format(x_min, x_max, y_min, y_max))
        ff_excised = ff.maxpixel[y_min:y_max, x_min:x_max]

    else:
        # This always keeps the centre of the target in the centre of thumbnail
        # This allows an object to drift into the field of view
        # Establish where we can safely place the centre


        x_min, y_min = round(x_centre - 0.5*width), round(y_centre - 0.5*height)
        x_max, y_max = x_min + width, y_min + height

        if 0 < x_min and x_max < x_res and  0 < y_min and y_max < y_res:
            # This is the simple case, the cropped section is fully contained within the source
            ff_excised = ff.maxpixel[y_min:y_max, x_min:x_max]
        else:
            # Create a new array of zero
            ff_excised = np.zeros((height, width))
            for y_source in range (y_min, y_max):
                for x_source in range (x_min, x_max):
                    if 0 < y_source and y_source < y_res and 0 < x_source and x_source < x_res:
                        x_dest, y_dest = x_source - x_min, y_source - y_min
                        ff_excised[y_dest, x_dest] = ff.maxpixel[y_source, x_source]

    return ff_excised

def readCroppedFF(path, x, y, width=20, height=20, allow_drift_in = False):
    """
    Given a path to a fits file, and coordinates in that image, excise a part of that image.

    Arguments:
        path [string]: full path to the ff file to be read
        x [int]: x coordinates of the centre of the cropped region
        y [int]: y coordinates of the centre of the cropped region
        width [int]: optional, default 50, width of crop
        height [int]: optional, default 50, height of crop
    Return:
        [array] : 2D array of pixel intensities
    """

    ff = read(os.path.dirname(path), os.path.basename(path), memmap=False)

    if ff is None:
        return ff

    return exciseFromFF(ff, x, y, width, height, allow_drift_in)

def filterDirByJD(directory_path, config, e_jd, l_jd):
    """
    Passed a directory path, filter the contents only for files which end in .fits,
    start with FF_XX0001, where XX0001 is the station code, and are within the jd window.

    Arguments:
        directory_path: [str] Path to the directory to be filtered.
        config: [config] RMS config instance.
        e_jd: [float] the earliest JD to be considered.
        l_jd: [float] the latest JD to be considered.

    Return:
        filtered_fits: [list] list of the filenames of the fits files which are within the window.
    """

    filtered_fits = []
    directory_list = os.listdir(directory_path)
    station_code = config.stationID
    for fits_file in directory_list:
        # Get date_time jd of this file
        if fits_file.startswith("FF_{}".format(station_code)) and fits_file.endswith(".fits"):
            date_time, jd = rmsTimeExtractor(fits_file, asTuple=True)
            # Skip anything which is not in the time window
            if not (e_jd < jd < l_jd):
                continue
            filtered_fits.append(fits_file)

    filtered_fits.sort()

    return filtered_fits

def filterDirectoriesByJD(path, earliest_jd, latest_jd = None, write_log=False):

    """
    Returns a list of directories inclusive of the earliest and latest jd
    The earliest directory returned will be the first directory dated
    before the earliest jd.
    The latest directory returned will be the last directory dated before
    the latest jd

    Arguments:
        path [string]: path to directory to be filtered.
        earliest_jd [float]: earliest jd to include.

    Keyword arguments:
        latest_jd: [float] latest jd to include, if none then only the directory containing earliest is returned
        write_logs: [bool] optional, default False, write logs

    Return:
        filtered list of directories
    """
    latest_jd = earliest_jd if latest_jd is None else latest_jd
    directory_list = []
    path = os.path.expanduser(path)
    if not os.path.exists(path):
        return directory_list
    for obj in os.listdir(os.path.expanduser(path)):
        if os.path.isdir(os.path.join(path, obj)):
            directory_list.append(os.path.join(path, obj))

    directory_list.sort(reverse=True)

    filtered_by_jd = []
    for directory in directory_list:

        # Get the jd of this directory, if it can't be parsed then continue
        jd_dir = rmsTimeExtractor(directory, asJD=True)

        if jd_dir is None:
            continue

        # If the start time of this directory is less than the latest_target append to the list
        if jd_dir < latest_jd:
            if write_log:
                log.info("Object {} has a jd of {}, adding.".format(directory, jd_dir))
            filtered_by_jd.append(directory)

        # As soon as a directory has been added which is before the earliest_jd
        # stop appending break the loop; everything else has already been processed
        if rmsTimeExtractor(directory, asJD=True) < earliest_jd:
            break


    # Sort the list so that the oldest is at the top.
    filtered_by_jd.sort()
    if write_log:
        log.info("Searched for directories between jd {:.2f}, {:.2f}".format(earliest_jd, latest_jd))
    for directory in filtered_by_jd:
        jd_dir = rmsTimeExtractor(directory, asJD=True)
        if write_log:
            log.info("Directory {} has a jd of {:.2f}, between {:.2f} and {:.2f} added".format(os.path.basename(directory), jd_dir, earliest_jd, latest_jd))

    return filtered_by_jd

def latLonAlt2ECEFDeg(lat, lon, h):
    """ Convert geographical coordinates to Earth centered - Earth fixed coordinates.

    Arguments:
        lat: [float] latitude in degrees (+north)
        lon: [float] longitude in degrees (+east)
        h: [float] elevation in metres (WGS84)

    Return:
        (x, y, z): [tuple of floats] ECEF coordinates

    """

    # Call library function, after converting to radians
    return latLonAlt2ECEF(np.radians(lat), np.radians(lon), h)

def angularSeparationVectDeg(vect1, vect2):
    """ Calculates angle between vectors in radians.
        Uses library function, in radions , but converts return to degrees
        This function is to reduce inline conversion calls """

    return np.degrees(angularSeparationVect(vect1,vect2))

def calculateClosestPoint(beg_lat, beg_lon, beg_ele, end_lat, end_lon, end_ele, ref_lat, ref_lon, ref_ele):

        """
        Calculate the closest approach of a trajectory to a reference point

        refer to https://globalmeteornetwork.groups.io/g/main/topic/96374390#8250


        Args:
            beg_lat: [float] Starting latitude of the trajectory
            beg_lon: [float] Starting longitude of the trajectory
            beg_ele: [float] Beginning height of the trajectory
            end_lat: [float] Ending latitude of the trajectory
            end_lon: [float] Ending longitude of the trajectory
            end_ele: [float] Ending height of the trajectory
            ref_lat: [float] Station latitude
            ref_lon: [float] Station longitude
            ref_ele: [float] Station height

        Return:
            start_dis: Distance from station to start of trajectory
            end_dist: Distance from station to end of trajectory
            closest_dist: Distance at the closest point (possibly outside the start and end)

        """

        # Convert coordinates to ECEF
        beg_ecef = np.array(latLonAlt2ECEFDeg(beg_lat, beg_lon, beg_ele))
        end_ecef = np.array(latLonAlt2ECEFDeg(end_lat, end_lon, end_ele))
        ref_ecef = np.array(latLonAlt2ECEFDeg(ref_lat, ref_lon, ref_ele))

        traj_vec = vectNorm(end_ecef - beg_ecef)
        start_vec, end_vec = (ref_ecef - beg_ecef), (ref_ecef - end_ecef)
        start_dist, end_dist = (np.sqrt((np.sum(start_vec**2)))), (np.sqrt((np.sum(end_vec**2))))

        # Consider whether vector is zero length by looking at start and end
        if [beg_lat, beg_lon, beg_ele] != [end_lat, end_lon, end_ele]:

            # Vector start and end points are different, calculate the projection of the ref vect onto the traj vector
            proj_vec = beg_ecef + np.dot(start_vec, traj_vec)*traj_vec

            # Hence, calculate the vector at the nearest point, and the closest distance
            closest_vec = ref_ecef - proj_vec
            closest_dist = (np.sqrt(np.sum(closest_vec**2)))

        else:

            # Vector has zero length, do not try to calculate projection
            closest_dist = start_dist

        return start_dist, end_dist, closest_dist

def revAz(azim):

    """
        Reverse an azimuth by normalising and reversing

        arguments:
            azim: [float] azimuth in degrees
        return:
            azim_rev: [float] azimuth in the reverse direction in degrees

        """

    azim_nrm = azim % 360
    azim_rev = azim_nrm + 180 if azim_nrm < 180 else azim_nrm - 180
    return azim_rev

def ecefV2LatLonAlt(ecef_vect):
    """
        Convert ECEF vector (meters) to lat(deg),lon(deg),ht(km)

        arguments: ecef_vector

        return: lat,lon,ht

        """

    lat, lon, ht = ecef2LatLonAlt(ecef_vect[0], ecef_vect[1], ecef_vect[2])
    return np.degrees(lat), np.degrees(lon), ht/1000

def randomword(length):

    """
    https://stackoverflow.com/questions/2030053/how-to-generate-random-strings-in-python
    
    Generates a random string of letters    
    
    """


    letters = string.ascii_lowercase
    return ''.join(random.choice(letters) for i in range(length))

def platepar2AltAz(rp):

    """

    arguments:
        rp: Platepar

    Return:
        Ra_d : [degrees] Ra of the platepar at its creation date
        dec_d : [degrees] Dec of the platepar at its creation date
        JD : [float] JD of the platepar creation
        lat : [float] lat of the station
        lon : [float] lon of the station

    """

    # RA_d/dec_d are epoch-of-date coordinates, see Platepar.computeRefAltAz
    return np.array(rp.computeRefAltAz())

def angDif(a1, a2):

    """
    Get the minimum difference between two angles, always positive

    arguments:
        a1:[float] angle(degrees)
        a2:[float] angle(degrees)

    return:
        [float] difference between angles


    """

    normalised = abs(a1-a2) % 360
    return min(360-normalised, normalised)

def convertGMNTimeToPOSIX(timestring):

    """
    Converts the filenaming time convention used by GMN into posix

    arguments:
        timestring: [string] time represented as a string e.g. 20230527_032115

    Return:
        posix compatible time
    """


    # remove any trailing decimal part of timestring
    if "." in timestring:
        timestring, _, _ = timestring.partition(".")

    try:
        dt_object = datetime.datetime.strptime(timestring.strip(), "%Y%m%d_%H%M%S")
    except:
        log.error("Badly formatted time {}".format(timestring))
        # return a time which will be safe but cannot produce any output
        dt_object = datetime.datetime.strptime("20000101_000000".strip(), "%Y%m%d_%H%M%S")
    return dt_object

def createATestEvent07():


    """
    Creates an event for testing

    arguments:

    Return:
        event: [event]

    """

    test_event = EventContainer("", 0, 0, 0)
    test_event.setValue("EventTime", "20230526_205441")
    test_event.setValue("TimeTolerance", 60)
    test_event.setValue("EventLat", -32.263726)
    test_event.setValue("EventLatStd", 0.31)
    test_event.setValue("EventLon", 116.016066)
    test_event.setValue("EventLonStd", 0.32)
    test_event.setValue("EventHt", 89.0537)
    test_event.setValue("EventHtStd", 15)
    test_event.setValue("CloseRadius", 152)
    test_event.setValue("FarRadius", 153)

    test_event.setValue("EventLat2", -32.187818)
    test_event.setValue("EventLat2Std", 0.33)
    test_event.setValue("EventLon2", 116.111370)
    test_event.setValue("EventLon2Std", 0.34)
    test_event.setValue("EventHt2", 80.8778)
    test_event.setValue("EventHt2Std", 0.35)

    test_uuid = "28e4a2d7-4111-4a72-8a30-969f71fc9207"
    test_event.setValue("uuid", test_uuid)

    return test_event

def createATestEvent08():

    """
    Creates an event for testing

    arguments:

    Return:
        event: [event]

    """

    test_event = EventContainer("", 0, 0, 0)
    test_event.setValue("EventTime", "20230601_124235")
    test_event.setValue("TimeTolerance", 60)
    test_event.setValue("EventLat", 45)
    test_event.setValue("EventLatStd", 0)
    test_event.setValue("EventLon", 179)
    test_event.setValue("EventLonStd", 0)
    test_event.setValue("EventHt", 100)
    test_event.setValue("EventHtStd", 0)
    test_event.setValue("CloseRadius", 152)
    test_event.setValue("FarRadius", 153)

    test_event.setValue("EventLat2", 0)
    test_event.setValue("EventLat2Std", 0)
    test_event.setValue("EventLon2", 0)
    test_event.setValue("EventLon2Std", 0)
    test_event.setValue("EventHt2", 0)
    test_event.setValue("EventHt2Std", 0)

    test_event.setValue("EventAzim", 0)
    test_event.setValue("EventElev", 0)



    test_uuid = "28e4a2d7-4111-4a72-8a30-969f71fc9207"
    test_event.setValue("uuid", test_uuid)

    return test_event

def gcDistDeg(lat1, lon1, lat2, lon2):

    """
    Uses Haversine formula to return great circle distance. This function is only used for testing other
    functions

    arguments:
        lat1: [float] latitude of point 1 (degrees)
        lon1: [float] latitude of point 1 (degrees)
        lat2: [float] latitude of point 2 (degrees)
        lon2: [float] latitude of point 2 (degrees)

    ReturnReturn:
        [float] great circle distance (km)


    """

    lat1, lon1 = np.radians(lat1), np.radians(lon1)
    lat2, lon2 = np.radians(lat2), np.radians(lon2)
    delta_lat, delta_lon = (lat2 - lat1)/2 , (lon2 - lon1)/2

    t1 = np.sin(delta_lat)**2
    t2 = np.sin(delta_lon)**2*np.cos(lat1)*np.cos(lat2)

    if (abs(t1) - abs(t2)) < 1e-10:
        return 0
    else:
        return 2*np.arcsin((t1 + t2)**0.5)*6371.009

def testRevAz():

    """
    Generates random angles and confirms that the angle difference to reversed is 180 degrees


    return:
        [bool]

    """
    t = EventContainer("",0,0,0)
    success = True

    for test in range(3000):
        test_azim = random.uniform(-5000,5000)
        success = success if angDif(test_azim, revAz(test_azim)) == 180 else False
        if not success:
            return False


    return success

def testIsReasonable():
    """
    Checks isReasonble function by generating events


    return:
        [bool]

    """

    t = EventContainer("",0,0,0)
    t.setValue("EventLat", "45")
    t.setValue("EventLon", "-27")
    t.setValue("TimeTolerance", "5")

    success = True
    success = success if t.isReasonable() else False
    t.setValue("TimeTolerance", "301")
    success = success if not t.isReasonable() else False
    t.setValue("TimeTolerance", "299")
    success = success if t.isReasonable() else False
    t.lat = ""
    success = success if not t.isReasonable() else False
    t.setValue("EventLat", "-180")
    success = success if t.isReasonable() else False
    t.lon = ""
    success = success if not t.isReasonable() else False
    t.setValue("EventLon", "-32")
    success = success if t.isReasonable() else False

    return success

def testHasCartSD():

    """
    tests hasCartSD function by testing events
    tests hasCardSD function by testing events


    return:
        [bool]

    """

    t = EventContainer("", 0, 0, 0)
    t.setValue("EventLat", "45")
    t.setValue("EventLon", "-27")
    t.setValue("TimeTolerance", "5")

    success = True
    success = success if not t.hasCartSD() else False
    t.setValue("EventCartStd",1)
    success = success if t.hasCartSD() else False
    t.setValue("EventCartStd", 0)
    success = success if not t.hasCartSD() else False
    t.setValue("EventCart2Std", 1)
    success = success if t.hasCartSD() else False
    t.setValue("EventCart2Std", 0)
    success = success if not t.hasCartSD() else False

    return success

def testHasPolarSD():

    t = EventContainer("", 0, 0, 0)
    t.setValue("EventLat", "45")
    t.setValue("EventLon", "-27")
    t.setValue("TimeTolerance", "5")

    success = True
    success = success if not t.hasPolarSD() else False
    t.setValue("EventLatStd",1)
    success = success if t.hasPolarSD() else False
    t.setValue("EventLatStd", 0)
    success = success if not t.hasPolarSD() else False
    t.setValue("EventLonStd", 1)
    success = success if t.hasPolarSD() else False
    t.setValue("EventLonStd", 0)
    success = success if not t.hasPolarSD() else False
    t.setValue("EventLat2Std", 1)
    success = success if t.hasPolarSD() else False
    t.setValue("EventLat2Std", 0)
    success = success if not t.hasPolarSD() else False
    t.setValue("EventLon2Std", 1)
    success = success if t.hasPolarSD() else False
    t.setValue("EventLon2Std", 0)
    success = success if not t.hasPolarSD() else False

    return success

def testEventToECEFVector():

    """
    Tests conversion of events to ECEF vectors by reversing and using haversine


    return:
        [bool]

    """

    t = EventContainer("", 0, 0, 0)

    success = True

    for test in range(1000):
        iLon, iLon2, iLat,iLat2 = np.random.uniform(-1000,1000,4)

        iHt, iHt2 = np.random.uniform(-50,1000,2)

        t.setValue("EventLat", iLat)
        t.setValue("EventLon", iLon)
        t.setValue("EventHt", iHt)
        t.setValue("EventLat2", iLat2)
        t.setValue("EventLon2", iLon2)
        t.setValue("EventHt2", iHt2)

        v1,v2 = t.eventToECEFVector()
        lat,lon,ht = ecef2LatLonAlt(v1[0],v1[1],v1[2])
        lat2, lon2, ht2 = ecef2LatLonAlt(v2[0], v2[1], v2[2])
        ht, ht2 = ht/1000, ht2/1000
        lat, lon, lat2, lon2 = np.degrees(lat), np.degrees(lon), np.degrees(lat2), np.degrees(lon2)

        success = success if gcDistDeg(iLat, iLon, lat, lon) < 0.1  else False
        success = success if gcDistDeg(iLat2, iLon2, lat2, lon2) < 0.1 else False

        success = success if abs(iHt-ht) < 0.1 else False
        success = success if abs(iHt2 - ht2) < 0.1 else False

        if not success:
            print("fail")
            print(gcDistDeg(iLat, iLon, lat, lon))
            print(gcDistDeg(iLat2, iLon2, lat2, lon2))
            time.sleep(30)

    return success


def testEventCreation():

    """
    Tests creation and modification of events


    return:
        [bool]
    """

    success = True


    event = createATestEvent08()
    # print(event.eventToString())
    event.latLonAzElToLatLonLatLon()

    success = success if event.azim == 0 and event.elev == 45 else False

    # print(event.eventToString())
    event = createATestEvent08()
    event.setValue("EventAzim", 91)
    event.setValue("EventElev", 0)
    event.latLonAzElToLatLonLatLon()

    success = success if event.azim == 91 and event.elev == 45 else False
    success = success if gcDistDeg(45, 178, event.lat, event.lon) < 0.1 else False
    success = success if gcDistDeg(45, -179, event.lat2, event.lon2) < 0.1 else False
    success = success if abs(event.ht - 101) < 0.1 else False
    success = success if abs(event.ht2 - 20) < 0.1 else False

    # print(event.eventToString())
    event = createATestEvent08()
    event.setValue("EventAzim", 179)
    event.setValue("EventElev", 0)
    event.latLonAzElToLatLonLatLon()

    success = success if event.azim == 179 and event.elev == 45 else False
    success = success if gcDistDeg(45, 178, event.lat, event.lon) < 0.1 else False
    success = success if gcDistDeg(44.278, 179.017, event.lat2, event.lon2) < 0.1 else False
    success = success if abs(event.ht - 101) < 0.1 else False
    success = success if abs(event.ht2 - 20) < 0.1 else False

    event = createATestEvent08()
    event.setValue("EventAzim", 270)
    event.setValue("EventElev", 0)
    event.latLonAzElToLatLonLatLon()
    success = success if event.azim == 270 and event.elev == 45 else False
    success = success if gcDistDeg(45, 179, event.lat, event.lon) < 0.1 else False
    success = success if gcDistDeg(45, 178, event.lat2, event.lon2) < 0.1 else False
    success = success if abs(event.ht - 101) < 0.1 else False
    success = success if abs(event.ht2 - 20) < 0.1 else False

    event = createATestEvent08()
    event.setValue("EventAzim", 1)
    event.setValue("EventElev", 45)
    event.latLonAzElToLatLonLatLon()
    success = success if event.azim == 1 and event.elev == 45 else False

    success = success if gcDistDeg(44.99, 179, event.lat, event.lon) < 0.1 else False

    success = success if gcDistDeg(45.722, 179.018, event.lat2, event.lon2) < 0.1 else False
    success = success if abs(event.ht - 101) < 0.1 else False
    success = success if abs(event.ht2 - 20) < 0.1 else False

    # print(event.eventToString())
    event = createATestEvent08()
    event.setValue("EventAzim", -1)
    event.setValue("EventElev", 90)
    event.latLonAzElToLatLonLatLon()

    success = success if event.azim == -1 and event.elev == 45 else False
    success = success if gcDistDeg(44.99, 179, event.lat, event.lon) < 0.1 else False
    success = success if gcDistDeg(45.722, 179, event.lat2, event.lon2) < 0.1 else False
    success = success if abs(event.ht - 101) < 0.1 else False
    success = success if abs(event.ht2 - 20) < 0.1 else False


    # print(event.eventToString())
    event = createATestEvent08()
    event.setValue("EventAzim", 30)
    event.setValue("EventElev", 78)
    event.latLonAzElToLatLonLatLon()

    success = success if event.azim == 30 and event.elev == 78 else False
    success = success if event.azim == 30 and event.elev == 78 else False
    success = success if gcDistDeg(44.998, 178.998, event.lat, event.lon) < 0.1 else False
    success = success if gcDistDeg(45.132, 179.108, event.lat2, event.lon2) < 0.1 else False
    success = success if abs(event.ht - 101) < 0.1 else False
    success = success if abs(event.ht2 - 20) < 0.1 else False

    return success

def testApplyCartesianSD():


    """
    Tests application of standard deviation to cartesian coordinates


    return:
        [bool]
    """


    success = True
    event = createATestEvent07()
    event_population = []
    event.cart_std, event.cart2_std = 1000,2000
    event_population = event.appendPopulation(event_population, 1000)
    event_population = event.applyCartesianSD(event_population, seed = 0) # pass a seed for repeatability

    x1l,y1l,z1l = [],[],[]
    x2l,y2l,z2l = [],[],[]

    e = event
    for e in event_population:

        x1, y1, z1 = latLonAlt2ECEFDeg(e.lat, e.lon, e.ht*1000)
        x2, y2, z2 = latLonAlt2ECEFDeg(e.lat2, e.lon2, e.ht2*1000)
        x1l.append(x1)
        y1l.append(y1)
        z1l.append(z1)
        x2l.append(x2)
        y2l.append(y2)
        z2l.append(z2)
    xstd, ystd, zstd = np.std(x1l), np.std(y1l), np.std(z1l)
    success = success if abs(xstd - event.cart_std) < 100 else False
    success = success if abs(ystd - event.cart_std) < 100 else False
    success = success if abs(zstd - event.cart_std) < 100 else False

    x2std, y2std, z2std = np.std(x2l), np.std(y2l), np.std(z2l)
    success = success if abs(x2std - event.cart2_std) < 100 else False
    success = success if abs(y2std - event.cart2_std) < 100 else False
    success = success if abs(z2std - event.cart2_std) < 100 else False



    xmn, ymn, zmn = np.mean(x1l), np.mean(y1l), np.mean(z1l)
    x2mn, y2mn, z2mn = np.mean(x2l), np.mean(y2l), np.mean(z2l)
    lat,lon,ht = ecef2LatLonAlt(xmn,ymn,zmn)
    lat2, lon2, ht2 = ecef2LatLonAlt(x2mn+50, y2mn+50 , z2mn+50 )
    lat, lon, lat2, lon2 = np.degrees(lat) , np.degrees(lon),np.degrees(lat2), np.degrees(lon2)
    success = success if gcDistDeg(lat, lon, event.lat, event.lon) < 0.1 else False
    success = success if gcDistDeg(lat2, lon2, event.lat2, event.lon2) < 0.1 else False
    success = success if abs(e.ht - ht/1000) < 10 and (e.ht2 -  ht2/1000) < 10 else False

    return success

def testApplyPolarSD():

    """
    Tests application of standard deviation to polar coordinates


    return:
         [bool]
    """

    success = True
    event = createATestEvent07()
    event_population = []
    event.lat_std, event.lon_std, event.ht_std, event.lat2_std, event.lon2_std,event.ht2_std = 0.01,0.02,1,0.05,0.6,5
    event_population = event.appendPopulation(event_population, 10000)
    event_population = event.applyPolarSD(event_population, seed = 0) # pass a seed for repeatbility

    lat1l,lon1l,ht1l = [],[],[]
    lat2l,lon2l,ht2l = [],[],[]

    e = event
    for e in event_population:

        lat1l.append(e.lat)
        lon1l.append(e.lon)
        ht1l.append(e.ht)

        lat2l.append(e.lat2)
        lon2l.append(e.lon2)
        ht2l.append(e.ht2)



    lat1std, lon1std, ht1std = np.std(lat1l), np.std(lon1l), np.std(ht1l)
    success = success if abs(lat1std - event.lat_std) < 0.01 else False
    success = success if abs(lon1std - event.lon_std) < 0.01 else False
    success = success if abs(ht1std - event.ht_std) < 0.1 else False

    lat2std, lon2std, ht2std = np.std(lat2l), np.std(lon2l), np.std(ht2l)
    success = success if abs(lat2std - event.lat2_std) < 0.01 else False
    success = success if abs(lon2std - event.lon2_std) < 0.01 else False
    success = success if abs(ht2std - event.ht2_std) < 0.1 else False






    lat1mn, lon1mn, ht1mn = np.mean(lat1l), np.mean(lon1l), np.mean(ht1l)
    lat2mn, lon2mn, ht2mn = np.mean(lat2l), np.mean(lon2l), np.mean(ht2l)

    success = success if gcDistDeg(lat1mn, lon1mn, event.lat, event.lon) < 0.1 else False
    success = success if gcDistDeg(lat2mn, lon2mn, event.lat2, event.lon2) < 0.1 else False
    success = success if abs(e.ht - ht1mn) < 5 and (e.ht2 - ht2mn) < 10 else False
    return success

def testsanitise():

    success = True

    if "This_string_is_safe" == sanitise("This string is safe", space_substitution="_", log_changes= False):
        success = success
    else:
        success = False

    if "Thisstringis_alsosafebuthasspacesstripped" == sanitise("This string is _ also safe but has spaces stripped", log_changes= False):
        success = success
    else:
        success = False

    if "This_string_is_-_also_safe_but_has_spaces_converted_to_us" == sanitise("This string is - also safe but has spaces converted to us", space_substitution="_", log_changes= False):
        success = success
    else:
        success = False


    if "This string is - not  safe but has spaces left in place" == sanitise("This string is - not ?.,`?/%%^&* safe but has spaces left in place", space_substitution=" ", log_changes= False):
        success = success
    else:
        success = False

    return success


def testTimeObjectCreator():

    success = True
    if convertGMNTimeToPOSIX("20250319_181910.0") == convertGMNTimeToPOSIX("20250319_181910"):
        success = success
    else:
        success = False


    return success

def testIndividuals(logging = True):


    """
    Control function to check individual functions

    arguments:

    return:
        [bool]


    """

    individuals_success = True

    if testTimeObjectCreator():
        individuals_success = individuals_success
        if logging:
            log.info("TimeObjectCreator passed tests")
    else:
        individuals_success = False
        log.error("TimeObjectCreator failed tests")

    if testsanitise():
        if logging:
            log.info("sanitise passed tests")
    else:
        log.error("sanitise failed tests")
        individuals_success = False


    if testRevAz():
        if logging:
            log.info("revAz passed tests")
    else:
        log.error("revAz failed tests")
        individuals_success = False

    if testIsReasonable():
        if logging:
            log.info("isReasonable passed tests")
    else:
        log.error("isReasonable failed tests")
        individuals_success = False

    if testHasCartSD():
        if logging:
            log.info("hasCartSD passed tests")
    else:
        log.error("hasCartSD failed tests")
        individuals_success = False


    if testHasPolarSD():
        if logging:
            log.info("hasPolarSD passed tests")
    else:
        log.error("hasPolarSD failed tests")
        individuals_success = False

    if abs(gcDistDeg(31.7, 26.3, 45.1, 31.2) - 1549.2) < 0.5:
        if logging:
            log.info("GC Dist passed test")
    else:
        log.error("GC Dist failed test")
        individuals_success = False

    if testEventToECEFVector():
        if logging:
            log.info("eventToECEFVector passed tests")
    else:
        log.error("eventToECEFVector failed tests")
        individuals_success = False


    if convertGMNTimeToPOSIX("20210925_163127") == datetime.datetime(2021, 9, 25, 16, 31, 27):
        if logging:
            log.info("convertgmntimetoposix success")
    else:
        log.error("convertgmntimetoposix fail")
        individuals_success = False


    if testEventCreation():
        if logging:
            log.info("Event Creation success")
    else:
        log.error("Event Creation fail")

    if testApplyCartesianSD():
        if logging:
            log.info("Apply Cartesian SD success")
    else:
        log.error("Apply Cartesian SD fail")
        individuals_success = False

    if testApplyPolarSD():
        if logging:
            log.info("Apply Polar SD success")
    else:
        log.error("Apply Polar SD fail")
        individuals_success = False

    return individuals_success

if __name__ == "__main__":

    import argparse

    arg_parser = argparse.ArgumentParser(description="""Check a web page for trajectories, and upload relevant data. \
        """, formatter_class=argparse.RawTextHelpFormatter)

    arg_parser.add_argument('-c', '--config', nargs=1, metavar='CONFIG_PATH', type=str,
                            help="Path to a config file which will be used instead of the default one.")

    arg_parser.add_argument('-o', '--oneshot', dest='one_shot', default=False, action="store_true",
                            help="Run once, and terminate.")

    arg_parser.add_argument('-d', '--deletedb', dest='delete_db', default=False, action="store_true",
                            help="Delete the event_monitor database at initialisation.")

    arg_parser.add_argument('-k', '--keepfiles', dest='keepfiles', default=False, action="store_true",
                            help="Keep working files")

    arg_parser.add_argument('-n', '--noupload', dest='noupload', default=False, action="store_true",
                            help="Do not upload")


    cml_args = arg_parser.parse_args()

    # Load the config file
    if cml_args.config is None:
        syscon = cr.loadConfigFromDirectory(".config", os.getcwd())
    else:
        syscon = cr.loadConfigFromDirectory(cml_args.config, os.getcwd())
    # Set the web page to monitor

    print(f"Loaded config for {syscon.stationID}")

    if testIndividuals():
        log.info("Individual function test success")
        print("Individual function test success")
    else:
        log.error("Individual function test fail")
        print("Individual function test fail")


    try:
        # Add a random string after the URL to defeat caching


        # Bound the download, a stalled or slow connection must not hang the check
        web_page = downloadWatchlist(syscon.event_monitor_webpage)


    except:

        log.info("Nothing found at {}".format(syscon.event_monitor_webpage))

    event_monitor_db_path = os.path.join(os.path.expanduser(syscon.data_dir), syscon.event_monitor_db_name)
    if cml_args.delete_db and os.path.isfile(event_monitor_db_path):
        os.unlink(event_monitor_db_path)

    em = EventMonitor(syscon)

    # Keep the working files and skip the uploads if asked
    em.keep_files = cml_args.keepfiles
    em.no_upload = cml_args.noupload

    if cml_args.one_shot:

        em.getEventsAndCheck()

        # The upload attempts of one check are capped, so a single run checks again while events wait for their
        #   upload and the last check uploaded something or left an event untried (untried events go first). Every
        #   check uploads an event or tries a new one, so the run ends; the count of checks is bounded too
        for _ in range(1000):
            untried = [uuid for uuid in em.uploads_deferred if uuid not in em.upload_tried_at]
            if em.no_upload or (not em.uploads_deferred) or ((em.uploads_done == 0) and (not untried)):
                break
            em.checkEvents(em.config)

    else:

        em.start()
