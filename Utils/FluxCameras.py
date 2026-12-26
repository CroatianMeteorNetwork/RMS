""" Compare the numbers of meteors which the cameras record.

Some cameras always record fewer meteors than the others do under the same conditions, and some record more. They also
measure the same meteors fainter or brighter than the others do, relative to the stars. The collection area of every
camera is therefore multiplied by a factor, just like visual observers have a perception coefficient. The factors only
follow from the meteors of the cameras themselves.
"""

from __future__ import print_function, division, absolute_import

import csv
import os
from time import monotonic, sleep

import numpy as np

try:
    import fcntl
except ImportError:

    # Windows doesn't have file locks of this type
    fcntl = None


# Error of a camera and the part of it which the cameras of a country share, relative to the flux. These errors remain
#   if the factor of the camera is well known. They were measured as the scatter of the recorded relative to the
#   expected numbers in 8574 seasons of single cameras, with factors which only came from the other seasons.
CAMERA_ERROR = 0.17
COUNTRY_ERROR = 0.06

# Scatter of the factors between the cameras, and between the countries. The errors of a camera without a factor are
#   larger by this, so they are 0.30 and 0.10 in total.
CAMERA_SPREAD = 0.25
COUNTRY_SPREAD = 0.08

# A camera can change with time, so other seasons count less the further away they are: exp(-|years|/CAMERA_MEMORY).
#   Values between 1 and 8 predict the numbers in a season almost equally well.
CAMERA_MEMORY = 1.0

# A run only holds the lock of the table for a moment. If another one still has it after this time (s), it hangs
LOCK_TIMEOUT = 60.0


def calculateSeason(jd, sol):
    """ Season of an observation. A new season starts at the equinox in March, not at New Year. In this way showers
        which are active around New Year aren't divided.

    Arguments:
        jd: [float] Julian date.
        sol: [float] Solar longitude in degrees.

    Return:
        (season, time):
            season: [int] Year in which the season started.
            time: [float] Time in years, for the distance between two seasons.
    """

    time = 2000 + (jd - 2451545.0)/365.24219

    return int(round(time - sol/360.0)), time


def lockFile(lock_file):
    """ Lock a file so that only one run at a time changes the table. Another run is waited for, but not forever.

    Arguments:
        lock_file: [file] Open file which is only used for the lock. The lock ends when it is closed.

    Return:
        [bool] False if another run still holds the lock after LOCK_TIMEOUT, True if the table can be changed.
    """

    if fcntl is None:
        return True

    deadline = monotonic() + LOCK_TIMEOUT
    while True:
        try:
            fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True

        # Another run holds the lock
        except BlockingIOError:
            if monotonic() >= deadline:
                return False
            sleep(0.05)

        # Some network drives don't support locks. The file stays complete without them.
        except OSError as e:
            print("The table of the cameras can't be locked: {:s}".format(str(e)))
            return True


class CameraTable(object):
    """ Numbers of meteors which the cameras recorded in every season of a shower, and the numbers which were expected
        from all cameras together. The ratio of both is the factor of a camera.

    The factor for a season only follows from the other seasons, including those of other showers. This way, the
    activity curve of the season can't influence itself.
    """

    def __init__(self, path=None):
        """ Load the table, or start an empty one if there is no file yet.

        Keyword arguments:
            path: [str] CSV file with the table.
        """

        self.path = path
        self.load()


    def load(self):
        """ Read the table from its file, if there is one. """

        # Time, recorded and expected number of meteors: {station: {(shower code, season): (time, recorded, expected)}}
        self.counts = {}

        if (self.path is not None) and os.path.isfile(self.path):
            with open(self.path) as f:
                for row in csv.DictReader(f):
                    self.counts.setdefault(row['station'], {})[(row['shower'], int(row['season']))] = \
                        tuple(float(row[name]) for name in ('time', 'recorded', 'expected'))

        self._computeMeanFactor()


    def _computeMeanFactor(self):
        """ The factors are relative to their mean, weighted by the expected numbers of meteors. They change how much
            the cameras contribute, but not the mean flux of all cameras.
        """

        rows = [row for seasons in self.counts.values() for row in seasons.values()]
        recorded, expected = [sum(row[column] for row in rows) for column in (1, 2)]

        self.mean_factor = recorded/expected if (recorded > 0) and (expected > 0) else 1.0


    def evaluate(self, station, shower_code, season, time):
        """ Factor of a camera in a season.

        Arguments:
            station: [str] Station code.
            shower_code: [str] Code of the shower.
            season: [int] Season, see calculateSeason.
            time: [float] Time in years.

        Return:
            (factor, uncertainty):
                factor: [float] Recorded relative to the expected numbers of meteors.
                uncertainty: [float] Between 1 if nothing is known about the camera and 0 if the factor is certain.
        """

        others = [row for key, row in self.counts.get(station, {}).items() if key != (shower_code, season)]
        times, recorded, expected = np.array(others, dtype=float).reshape(-1, 3).T
        weights = np.exp(-np.abs(times - time)/CAMERA_MEMORY)

        # The factors of all cameras are known to scatter around 1. This has the same weight as this number of meteors.
        prior = 1.0/CAMERA_SPREAD**2
        total = prior + np.sum(weights*expected)

        return (prior + np.sum(weights*recorded)/self.mean_factor)/total, prior/total


    def update(self, shower_code, season, counts):
        """ Replace the numbers of a season.

        Arguments:
            shower_code: [str] Code of the shower.
            season: [int] Season, see calculateSeason.
            counts: [dict] Time in years, recorded and expected number of meteors of every station.
        """

        for seasons in self.counts.values():
            seasons.pop((shower_code, season), None)

        for station, row in counts.items():
            self.counts.setdefault(station, {})[(shower_code, season)] = tuple(row)

        self._computeMeanFactor()


    def save(self):
        """ Write the table to its file. """

        # Write a new file first, so that the table isn't lost if the program is stopped
        temporary_path = '{:s}.{:d}.tmp'.format(self.path, os.getpid())
        with open(temporary_path, 'w') as f:
            f.write("station,shower,season,time,recorded,expected\n")
            for station in sorted(self.counts):
                for (shower_code, season), (time, recorded, expected) in sorted(self.counts[station].items()):
                    f.write("{:s},{:s},{:d},{:.3f},{:.0f},{:.1f}\n".format(station, shower_code, season, time, recorded,
                        expected))

        # Other runs always find either the old or the new file
        os.replace(temporary_path, self.path)


    def updateFile(self, shower_code, season, counts):
        """ Replace the numbers of a season in the table and in its file. Nothing changes if another run doesn't
            release the file, the next run of the shower then adds the numbers.

        Arguments:
            shower_code: [str] Code of the shower.
            season: [int] Season, see calculateSeason.
            counts: [dict] Time in years, recorded and expected number of meteors of every station.
        """

        # Another run can have added other seasons to the file, so read it again. Only one run changes it at a time.
        with open(self.path + '.lock', 'w') as lock_file:
            if not lockFile(lock_file):
                print("Another run has locked the table of the cameras for more than {:.0f} s, the numbers of "
                    "{:s} {:d} aren't added".format(LOCK_TIMEOUT, shower_code, season))
                return None

            self.load()
            self.update(shower_code, season, counts)
            self.save()
