""" Reading the trajectory points from the report file of a WMPL solution. """

from __future__ import print_function, division, absolute_import

import io
import re

import numpy as np

from RMS.GeoidHeightEGM96 import wgs84toMSLHeight


# Names under which the columns are looked for, without the unit and in any case. The first name which is found is used
STATION_NAMES = ("station id", "station", "station code")
LATITUDE_NAMES = ("latitude", "lat")
LONGITUDE_NAMES = ("longitude", "lon", "long")
HEIGHT_NAMES = ("height", "ht", "elevation", "altitude", "height wgs84")

# Name of the column with the heights above the WGS84 ellipsoid, the other heights are above sea level
WGS84_HEIGHT_NAME = "height wgs84"

# Units of the columns, as the factors which convert them to degrees and meters
ANGLE_UNITS = {"deg": 1.0}
LENGTH_UNITS = {"m": 1.0, "km": 1000.0}



def splitColumnName(column):
    """ Split the title of a column into its name and unit, e.g. "Height (km)" into "height" and "km".

    Arguments:
        column: [str] Title of the column.

    Return:
        (name, unit): [tuple of str] Name and unit in lower case, the unit is None if the title has none.
    """

    match = re.match(r"^(.*?)\s*[\(\[]([^\)\]]*)[\)\]]\s*$", column.strip())

    if match:
        name, unit = match.groups()
        unit = unit.strip().lower()
    else:
        name, unit = column, None

    return " ".join(name.lower().split()), unit



def findColumn(columns, names, units=None):
    """ Find a column of the table by its name.

    Arguments:
        columns: [list] (name, unit) of every column, see splitColumnName.
        names: [tuple of str] Accepted names, in the order of preference.

    Keyword arguments:
        units: [dict] Factors of the accepted units. None if the column has no unit.

    Return:
        (index, factor): [tuple] Index of the column and the factor of its unit. None if there is no such column.
    """

    for name in names:
        for index, (column_name, unit) in enumerate(columns):

            if column_name != name:
                continue

            if units is None:
                return index, None

            # A value in an unknown unit would end up at a wrong place, so it is not guessed
            if unit not in units:
                raise ValueError("The unit of the column '{:s}' is not known: {}".format(name, unit))

            return index, units[unit]

    return None



def findPointColumns(line):
    """ Find the columns of the station and the coordinates in a line, if the line is the header of a table of points.

    Arguments:
        line: [str] Line of the report.

    Return:
        [list] (index, factor) of the station, latitude, longitude and height. None if any of them is missing.
    """

    columns = [splitColumnName(column) for column in line.split(",")]

    # Compare the names before the units, as other tables of the report have columns with other units
    for names in (STATION_NAMES, LATITUDE_NAMES, LONGITUDE_NAMES, HEIGHT_NAMES):
        if not any(name in names for name, _ in columns):
            return None

    return [findColumn(columns, STATION_NAMES), findColumn(columns, LATITUDE_NAMES, ANGLE_UNITS),
            findColumn(columns, LONGITUDE_NAMES, ANGLE_UNITS), findColumn(columns, HEIGHT_NAMES, LENGTH_UNITS)]



def readWMPLReportPoints(file_path):
    """ Read the trajectory points from a WMPL report. The table is found by the names of its columns, not by its title
        or its place in the file, so the order of the columns, new columns and other units (m or km) make no difference.

    Arguments:
        file_path: [str] Path to the report file.

    Return:
        [list] (station ID, latitude, longitude, height) of every point, in degrees and meters. The heights
            are above sea level.
    """

    with io.open(file_path, encoding="utf-8", errors="replace") as f:
        lines = f.read().splitlines()

    points = []
    point_columns = None

    for line in lines:

        # Look for the header of the table
        if point_columns is None:
            point_columns = findPointColumns(line)

            # See what the heights are measured from
            if point_columns is not None:
                height_name, _ = splitColumnName(line.split(",")[point_columns[3][0]])
                wgs84_heights = (height_name == WGS84_HEIGHT_NAME)

            continue

        # Skip a line which only underlines the header
        if line.strip() and not line.strip(" -=,"):
            continue

        # The table ends with an empty line
        if not line.strip():
            break

        entries = [entry.strip() for entry in line.split(",")]

        # Read the station and the coordinates in degrees and meters
        try:
            station_id = entries[point_columns[0][0]]
            coordinates = [float(entries[index])*factor for index, factor in point_columns[1:]]

        except (IndexError, ValueError):
            raise ValueError("The line of the table can't be read: {:s}".format(line.strip()[:80]))

        # The other heights in RMS are above sea level
        if wgs84_heights:
            lat, lon, height = coordinates
            coordinates[2] = wgs84toMSLHeight(np.radians(lat), np.radians(lon), height)

        points.append((station_id, coordinates[0], coordinates[1], coordinates[2]))

    if point_columns is None:
        raise ValueError("There is no table with the station, latitude, longitude and height of the points")

    if not points:
        raise ValueError("The table of the points is empty")

    return points
