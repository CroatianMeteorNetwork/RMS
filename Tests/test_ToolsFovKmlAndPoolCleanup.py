""" Tests for fovKML empty mask polygons and QueuedPool Manager cleanup in TrackStack and FluxBatch. """

from __future__ import print_function, division, absolute_import

import ast
import os
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from RMS.Astrometry.ApplyAstrometry import rotationWrtHorizonToPosAngle
from RMS.Astrometry.Conversions import JD2HourAngle, latLonAlt2ECEF
from RMS.Formats.Platepar import Platepar
from RMS.Routines.FOVArea import xyHt2Geo
import Utils.FOVKML as fovkml_mod


@pytest.mark.parametrize("sides", [
    [],
    [[], [], [], []],
    [[], [[43.1, -81.1, 100000.0], [43.2, -81.0, 100000.0]], [], []],
])
@pytest.mark.parametrize("plot_station", [True, False])
def testFovKMLEmptySidesAndPolygons(tmp_path, monkeypatch, sides, plot_station):
    """ fovKML must write a valid KML when mask coverage leaves some or all FOV sides empty. """

    pp = SimpleNamespace(station_code="XX0001", lat=43.0, lon=-81.0, elev=250.0)
    monkeypatch.setattr(fovkml_mod, "fovArea",
        lambda platepar, mask, area_ht, side_points, elev_limit=5: sides)

    kml_path = fovkml_mod.fovKML(str(tmp_path), pp, plot_station=plot_station)
    assert os.path.isfile(kml_path)

    with open(kml_path, "r", encoding="utf-8") as f:
        xml_text = f.read()

    # Output must parse as well-formed XML
    root = ET.fromstring(xml_text)
    assert root.tag.endswith("kml")

    # Non-empty sides produce at least one Polygon; empty sides produce none
    has_any_side = any(len(s) > 0 for s in sides)
    assert ("<Polygon>" in xml_text) is has_any_side


@pytest.mark.parametrize("area_ht, limited", [(100000, True), (70000, True), (25000, False)])
def testFovKMLStopsAtTheLargestRange(tmp_path, area_ht, limited):
    """ The plotted area of a camera which sees the horizon ends 350 km from the station (issue #815). The area at
        25 km ends closer, at the elevation of 5 degrees. """

    # A camera with its lower part below the horizon
    pp = Platepar()
    pp.station_code = "XX0001"
    pp.lat, pp.lon, pp.elev = 43.0, -81.0, 250.0
    pp.X_res, pp.Y_res = 1280, 720
    pp.F_scale = 1280/90.0
    pp.resetDistortionParameters()
    pp.x_poly_fwd[:2] = pp.x_poly_rev[:2] = 0.0
    pp.JD = 2461000.5
    pp.Ho = JD2HourAngle(pp.JD)%360
    pp.az_centre, pp.alt_centre, pp.rotation_from_horiz = 120.0, 20.0, 0.0
    pp.updateRefRADec(skip_rot_update=True)
    pp.pos_angle_ref = rotationWrtHorizonToPosAngle(pp, pp.rotation_from_horiz)
    assert xyHt2Geo(pp, 640, 360, area_ht)[0] < 300000

    kml_path = fovkml_mod.fovKML(str(tmp_path), pp, area_ht=area_ht, plot_station=False)

    with open(kml_path) as f:
        coordinates = f.read().split("<coordinates>")[1].split("</coordinates>")[0].split()

    # Range from the station to every corner of the polygon
    station = np.array(latLonAlt2ECEF(np.radians(pp.lat), np.radians(pp.lon), pp.elev))
    ranges = []
    for point in coordinates:
        lon, lat, ht = map(float, point.split(","))
        ranges.append(np.linalg.norm(np.array(latLonAlt2ECEF(np.radians(lat), np.radians(lon), ht)) - station))

    if limited:
        assert max(ranges) == pytest.approx(350000, rel=0.01)
    else:
        assert 200000 < max(ranges) < 260000


@pytest.mark.parametrize("rel_path", [
    "Utils/TrackStack.py",
    "Utils/FluxBatch.py",
])
def testToolScriptsShutDownQueuedPoolManagerInFinally(rel_path):
    """ TrackStack and FluxBatch must call shutdownManager() inside a finally block after QueuedPool use. """

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    src_path = os.path.join(repo_root, rel_path)
    with open(src_path, "r", encoding="utf-8") as f:
        tree = ast.parse(f.read(), filename=rel_path)

    guarded_pools = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Try):
            has_start = any(
                isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute)
                and sub.func.attr == "startPool"
                for stmt in node.body for sub in ast.walk(stmt)
            )
            has_shutdown = any(
                isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute)
                and sub.func.attr == "shutdownManager"
                for stmt in node.finalbody for sub in ast.walk(stmt)
            )
            if has_start and has_shutdown:
                guarded_pools.append(node.lineno)

    assert len(guarded_pools) >= 1, "{} must guard startPool() with finally shutdownManager()".format(rel_path)
