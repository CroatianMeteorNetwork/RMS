""" Tests of the reading of the trajectory points from WMPL reports. """

from __future__ import print_function, division, absolute_import

import numpy as np
import pytest

from RMS.Formats.WMPLReport import readWMPLReportPoints
from RMS.GeoidHeightEGM96 import mslToWGS84Height


# Points as (station, latitude, longitude, height in m)
POINTS = [("CA0001", 43.264201, -80.771998, 95123.45), ("CA0002", 43.251000, -80.760000, 90001.00)]

# Another table of the reports, which also has stations and coordinates but no heights of points
STATIONS_TABLE = ["Stations", "--------",
    "        ID, Lon +E (deg), Lat +N (deg),  Ht (m)", "    CA0001,   -81.315650,    43.192630,  324.00", ""]


def writeReport(path, title, header, rows, before=()):
    """ Write a report with one table of points between other text. """

    lines = ["Input measurement type: Right Ascension", ""] + list(before) + [title, "-"*len(title), header] \
        + [", ".join(row) for row in rows] + ["", "Notes", "-----", "- Height (m) is in the EGM96 datum, a, b, c"]

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return str(path)


def checkPoints(points):
    """ Compare the points with the ones which were written. """

    assert [point[0] for point in points] == [point[0] for point in POINTS]
    for point, expected in zip(points, POINTS):
        assert point[1:] == pytest.approx(expected[1:], abs=1e-6)



def test_straight_line_report(tmp_path):
    """ The present layout of the report, with the heights in meters. """

    path = writeReport(tmp_path/"a_report.txt", "Points",
        " No,     Station ID,  Ignore,  Time (s), X (m), Latitude (deg), Longitude (deg), Height (m), Range (m)",
        [["0", st, "0", "0.1", "1.0", "%.6f" % lat, "%+.6f" % lon, "%.2f" % ht, "5"] for st, lat, lon, ht in POINTS])

    checkPoints(readWMPLReportPoints(path))


def test_geocentric_report(tmp_path):
    """ The heights of the geocentric report are in kilometers. """

    path = writeReport(tmp_path/"a_report.txt", "Points",
        " No,  Station ID,  Ignore, X (km), Latitude (deg), Longitude (deg), Height (km), Speed (km/s)",
        [["0", st, "0", "1.0", "%.6f" % lat, "%+.6f" % lon, "%.5f" % (ht/1000), "7"] for st, lat, lon, ht in POINTS])

    checkPoints(readWMPLReportPoints(path))


def test_heights_above_ellipsoid(tmp_path):
    """ Heights above the WGS84 ellipsoid are converted to heights above sea level (36 m apart here). """

    rows = []
    for station, lat, lon, ht in POINTS:
        ht_wgs84 = mslToWGS84Height(np.radians(lat), np.radians(lon), ht)
        assert ht_wgs84 - ht == pytest.approx(-36, abs=1)
        rows.append([station, "%.6f" % lat, "%+.6f" % lon, "%.9f" % (ht_wgs84/1000)])

    path = writeReport(tmp_path/"a_report.txt", "Points",
        "Station ID, Latitude (deg), Longitude (deg), Height WGS84 (km)", rows)

    checkPoints(readWMPLReportPoints(path))


def test_changed_layout(tmp_path):
    """ Another order, other titles of the table and columns, new columns and another case change nothing. """

    path = writeReport(tmp_path/"a_report.txt", "Trajectory points",
        "height [KM],new column (x), LON (deg), station, Lat (deg)",
        [["%.5f" % (ht/1000), "abc", "%.6f" % lon, st, "%.6f" % lat] for st, lat, lon, ht in POINTS])

    checkPoints(readWMPLReportPoints(path))


@pytest.mark.parametrize("header, message", [
    ("No, Station ID, Latitude (deg), Longitude (deg)", "no table"),
    ("Station ID, Latitude (deg), Longitude (deg), Height (ft)", "unit"),
    ("Station ID, Latitude (rad), Longitude (deg), Height (m)", "unit"),
    ("Station ID, Latitude (deg), Longitude (deg), Height", "unit"),
])
def test_not_guessed(tmp_path, header, message):
    """ A missing column or an unknown unit is reported, the points are not put at a wrong place. """

    path = writeReport(tmp_path/"a_report.txt", "Points", header, [["CA0001", "43.2", "-80.7", "95000"]])

    with pytest.raises(ValueError, match=message):
        readWMPLReportPoints(path)


def test_broken_table(tmp_path):
    """ An empty table and a line which is cut short are errors. """

    header = "Station ID, Latitude (deg), Longitude (deg), Height (m)"

    with pytest.raises(ValueError, match="empty"):
        readWMPLReportPoints(writeReport(tmp_path/"a_report.txt", "Points", header, []))

    with pytest.raises(ValueError, match="can't be read"):
        readWMPLReportPoints(writeReport(tmp_path/"b_report.txt", "Points", header, [["CA0001", "43.2"]]))
