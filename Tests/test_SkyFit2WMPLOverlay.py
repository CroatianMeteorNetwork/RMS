"""
Tests of the overlay of WMPL trajectory solutions in SkyFit2. The points of a report have to be drawn where the station
sees them, for reports with the heights in meters and in kilometers, and nothing of the overlay is saved.

The tests run offscreen on a synthetic night.
"""

import os

import numpy as np
import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

pytest.importorskip("pyqtgraph")
pytest.importorskip("cv2")

import Utils.SkyFit2 as SF
from RMS.Astrometry.ApplyAstrometry import xyToRaDecPP
from RMS.Astrometry.Conversions import AEH2LatLonAlt, date2JD, jd2Date, trueRaDec2ApparentAltAz

# The offscreen SkyFit2 on a synthetic night (fixtures)
from Tests.test_SkyFit2StateBeginningTime import STATE_NAME, STATION_ID, openTool, qapp, quietMessages, stationDir


# Image positions of the trajectory points (px), and the stations which observed them
PIXELS = [(150.0, 100.0), (320.0, 180.0), (500.0, 300.0)]
STATIONS = ["CA0001", "CA0002", "CA0001"]

# Height of the points above the sea level (m)
POINT_HEIGHT = 90000.0


def writeReport(pt, path, height_unit):
    """ Write a report with points which the station sees at PIXELS.

    Arguments:
        pt: [PlateTool] The tool with the image and the platepar.
        path: [str] Path of the report.
        height_unit: [str] m or km.

    Return:
        path: [str] Path of the report.
    """

    jd = date2JD(*pt.img_handle.currentTime())
    x, y = np.array(PIXELS).T
    # The directions as they are measured for a meteor and given to WMPL
    _, ra, dec, _ = xyToRaDecPP([jd2Date(jd)]*len(x), x, y, np.ones(len(x)), pt.platepar, extinction_correction=False,
        measurement=True, precompute_pointing_corr=True)

    lines = ["Points", "------", "No, Station ID, Height ({:s}), Latitude (deg), Longitude (deg)".format(height_unit)]
    for i, station_id in enumerate(STATIONS):

        # The point in the true direction of the pixel, at the given height
        azim, elev = trueRaDec2ApparentAltAz(ra[i], dec[i], jd, pt.platepar.lat, pt.platepar.lon, refraction=False)
        _, lat, lon, height = AEH2LatLonAlt(azim, elev, POINT_HEIGHT, pt.platepar.lat, pt.platepar.lon, pt.platepar.elev)
        lines.append("{:d}, {:s}, {:.6f}, {:.7f}, {:+.7f}".format(i, station_id,
            height/{"m": 1.0, "km": 1000.0}[height_unit], lat, lon))

    with open(path, 'w') as f:
        f.write("\n".join(lines) + "\n\n")

    return path


@pytest.fixture
def tool(openTool, stationDir, monkeypatch):
    """ SkyFit2 with a function which loads a report as if it was chosen in the file dialog. """

    pt = openTool()

    def load(path):
        monkeypatch.setattr(SF.QtWidgets.QFileDialog, "getOpenFileName", staticmethod(lambda *a, **k: (path, "")))
        pt.loadWMPLSolutionDialog()

    return pt, load, stationDir


@pytest.mark.parametrize("fov_h, height_unit", [(88.0, "m"), (88.0, "km"), (5.0, "m")])
def testPointsAreDrawnWhereTheyAreSeen(tool, fov_h, height_unit):
    """ The points are drawn at their pixels, for both units of the height, on a wide and on a narrow field. The annual
        aberration of the stars (up to 20 arcsec) must not be applied to them, which is up to 0.7 px on the narrow one.
    """

    pt, load, dir_path = tool
    pt.platepar.fov_h, pt.platepar.fov_v = fov_h, fov_h*pt.platepar.Y_res/pt.platepar.X_res
    pt.platepar.F_scale = pt.platepar.X_res/fov_h
    assert pt.platepar.aberration

    load(writeReport(pt, os.path.join(dir_path, "a_report.txt"), height_unit))

    assert len(pt.wmpl_solutions) == 1
    drawn = np.array(pt.wmpl_solutions[0]['markers'].getData()).T

    # The markers are drawn half a pixel further, as all overlays
    np.testing.assert_allclose(drawn - 0.5, PIXELS, atol=0.1)
    assert all(station in pt.wmpl_legend.toHtml() for station in STATIONS)


def testSwitchingAndRemoving(tool):
    """ Solutions can be hidden and removed, and no more than one per marker can be loaded. """

    pt, load, dir_path = tool
    path = writeReport(pt, os.path.join(dir_path, "a_report.txt"), "m")

    for _ in range(len(SF.WMPL_SOLUTION_SYMBOLS) + 1):
        load(path)
    assert len(pt.wmpl_solutions) == len(SF.WMPL_SOLUTION_SYMBOLS)

    pt.toggleWMPLSolution(0)
    assert [solution['markers'].isVisible() for solution in pt.wmpl_solutions[:2]] == [False, True]

    while pt.wmpl_solutions:
        pt.removeWMPLSolution(0)
    assert not pt.wmpl_legend.isVisible()


def testUnreadableReportIsRefused(tool, monkeypatch):
    """ A file without the table is reported and changes nothing. """

    pt, load, dir_path = tool
    messages = []
    monkeypatch.setattr(SF, "qmessagebox", lambda *a, **k: messages.append(k['message']))

    path = os.path.join(dir_path, "b_report.txt")
    with open(path, 'w') as f:
        f.write("Not a trajectory report\n")
    load(path)

    assert len(messages) == 1 and "no table" in messages[0]
    assert not pt.wmpl_solutions


def testOverlayIsNotSaved(tool):
    """ A state saved with a solution loaded does not hold it, and the solution stays loaded. """

    pt, load, dir_path = tool
    load(writeReport(pt, os.path.join(dir_path, "a_report.txt"), "m"))

    pt.saveState()
    saved = SF.loadPickle(dir_path, STATE_NAME)
    names = saved if isinstance(saved, dict) else vars(saved)

    assert not [name for name in names if 'wmpl' in name.lower()]
    assert len(pt.wmpl_solutions) == 1
