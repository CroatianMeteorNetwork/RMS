# RPi Meteor Station
# Copyright (C) 2026 David Rollinson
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


""" Intersect Cartesian line segments with an infinite polygonal field of view. It is based on the
Cyrus-Beck algorithm for clipping a line segment against a standard rectangle.

https://web.archive.org/web/20101203041134/http://cs1.bradley.edu/public/jcm/cs535CyrusBeck.html

"""



import numpy as np
from RMS.Math import vectNorm, vectMag



# IMPORTS REQUIRED FOR TEST CODE ONLY

import json as json
import os as os
import urllib.request
import tempfile
import time

from RMS.Astrometry.Conversions import latLonAlt2ECEF, AER2ECEF, ecef2LatLonAlt
from RMS.Astrometry.ApplyAstrometry import xyToAltAzPP
from RMS.Formats.Platepar import Platepar
from RMS.Misc import mkdirP


def validatePyramidDefinition(pyramid_apex, pyramid_corners):
    """ Check the dimensions and finiteness of a pyramid definition.

    Arguments:
        pyramid_apex: [ndarray] Three-dimensional apex.
        pyramid_corners: [ndarray] At least three 3D cross-section corners.

    Return:
        [bool] True if the shapes and values are valid. This does not check
            convexity, corner ordering, or geometric degeneracy.
    """

    # Check that the origin of the pyramid (i.e. the station) is defined in 3 dimensions
    if  pyramid_apex.shape != (3,):
        return False

    # Require at least three 3D corners to define a polygonal cross-section
    if pyramid_corners.ndim != 2 or pyramid_corners.shape[1] != 3 or len(pyramid_corners) < 3:
        return False

    # Check that all points are finite, otherwise the intersection test will fail
    if not np.all(np.isfinite(pyramid_apex)) or not np.all(np.isfinite(pyramid_corners)):
        return False

    return True



def validateVector(start_point, end_point):
    """ Check the dimensions and finiteness of a segment's endpoints.

    Arguments:
        start_point: [ndarray] Three-dimensional start point.
        end_point: [ndarray] Three-dimensional end point.

    Return:
        [bool] True if both endpoints are finite 3D vectors, including if they coincide.
    """

    # Check that the start and end points of the vector are defined in 3 dimensions
    if start_point.shape != (3,) or end_point.shape != (3,):
        return False

    # Check that all points are finite, otherwise the intersection test will fail
    if not np.all(np.isfinite(start_point)) or not np.all(np.isfinite(end_point)):
        return False

    return True

def constructFoVPlanes(pyramid_apex, pyramid_corners):
    """ Construct side planes from adjacent corners and the pyramid apex.

    Arguments:
        pyramid_apex: [ndarray] Three-dimensional apex.
        pyramid_corners: [ndarray] Cross-section corners in cyclic order.

    Return:
        [list of tuples] Pairs of vectors from the apex to adjacent corners,
            including the pair joining the last corner to the first.
    """

    planes_defined_by_vector_pairs = []

    # Construct one side plane for each pair of adjacent corners
    for i in range(len(pyramid_corners)):

        # Pick corners, wrapping around
        vector_to_corner_a = pyramid_corners[i] - pyramid_apex
        vector_to_corner_b = pyramid_corners[(i + 1)%len(pyramid_corners)] - pyramid_apex

        planes_defined_by_vector_pairs.append((vector_to_corner_a, vector_to_corner_b))

    return planes_defined_by_vector_pairs


def constructPlaneInwardPerpendiculars(planes_defined_by_vector_pairs, forward):
    """ Construct inward-facing unit normals for the pyramid's side planes.

    Arguments:
        planes_defined_by_vector_pairs: [list of tuples] Pairs of vectors from the apex.
        forward: [ndarray] Vector pointing into the pyramid.

    Return:
        [list or None] Unit normals oriented toward forward, or None if a
            vector pair cannot define a plane.
    """

    plane_inward_perpendiculars = []

    for vector_to_corner_a, vector_to_corner_b in planes_defined_by_vector_pairs:

        # Compute the perpendicular vector to the plane defined by the two corners and the apex
        normal = np.cross(vector_to_corner_a, vector_to_corner_b)
        normal_mag = np.linalg.norm(normal)

        if normal_mag == 0.0:
            return None

        normal = vectNorm(normal)

        # Corners need not be supplied in a particular winding, but the pyramid centre
        # must lie on the inward side of every plane
        if np.dot(normal, forward) < 0.0:
            normal = -normal

        # Add this vector to the list of plane normals
        plane_inward_perpendiculars.append(normal)

    return plane_inward_perpendiculars


def intervalRemainsAfterClipping(start_relative, end_relative, plane_inward_perpendiculars, forward, tolerance):
    """ Clip a segment against the pyramid's side and forward-facing half-spaces.

    The segment is parameterized from 0 at its start to 1 at its end. Each
    inward unit normal defines a plane through the apex; the accepted half-space
    includes points whose signed distance is at least -tolerance.

    Arguments:
        start_relative: [ndarray] Segment start relative to the apex.
        end_relative: [ndarray] Segment end relative to the apex.
        plane_inward_perpendiculars: [list of ndarray or None] Inward unit
            normals to the side planes.
        forward: [ndarray] Unit normal to the forward-facing plane.
        tolerance: [float] Non-negative signed-distance tolerance.

    Return:
        [bool] True if the clipped interval contains at least one point;
            False if it is empty or the side normals are unavailable.
    """

    if not plane_inward_perpendiculars:
        return False


    # Initialise the interval of the vector
    t_enter, t_exit = 0.0, 1.0

    for normal in plane_inward_perpendiculars + [forward]:
        # Compute the signed perpendicular distances from the plane associated with this normal
        start_distance, end_distance = np.dot(normal, start_relative), np.dot(normal, end_relative)
        distance_delta = end_distance - start_distance

        if start_distance >= -tolerance and end_distance >= -tolerance:
            continue
        if start_distance < -tolerance and end_distance < -tolerance:
            return False

        plane_boundary = (-tolerance - start_distance)/distance_delta

        # Carry out the clipping by adjusting the segment's parameter interval [t_enter, t_exit]
        if distance_delta > 0.0:
            t_enter = max(t_enter, plane_boundary)
        else:
            t_exit = min(t_exit, plane_boundary)

        # Reject an empty interval; a single-point contact is an intersection.
        if t_enter > t_exit:
            return False

    # Vector intersects the pyramid
    return True

def vectorIntersectsPyramid(start_point, end_point, pyramid, tolerance=1e-9):

    """ Check whether a line segment intersects an infinite convex polygonal pyramid.

    All coordinates must be Cartesian and use the same units. The pyramid is
    unbounded beyond its cross-section; corners must be in cyclic order.

    Arguments:
        start_point: [array-like] Start point of the segment in 3D space.
        end_point: [array-like] End point of the segment in 3D space.
        pyramid: [tuple] (apex, corners), where apex is a 3D point and corners
            contains at least three 3D points defining a convex cross-section
            around the forward direction, in cyclic order.

    Keyword arguments:
        tolerance: [float] Non-negative, finite signed-distance tolerance in
            coordinate units for the side and forward-facing planes.

    Return:
        [bool] True if the segment intersects or lies within the pyramid,
            including a single-point contact. False for invalid dimensions,
            non-finite points, a degenerate plane or invalid tolerance.

    The pyramid must unpack into exactly two array-convertible elements;
    malformed inputs can raise a TypeError or ValueError.

    """

    pyramid_apex, pyramid_corners = pyramid

    # Convert inputs into arrays
    start_point = np.asarray(start_point, dtype=np.float64)
    end_point = np.asarray(end_point, dtype=np.float64)
    pyramid_apex = np.asarray(pyramid_apex, dtype=np.float64)
    pyramid_corners = np.asarray(pyramid_corners, dtype=np.float64)

    # Validate the pyramid definition
    if not validatePyramidDefinition(pyramid_apex, pyramid_corners):
        return False

    # Validate the vector definition
    if not validateVector(start_point, end_point):
        return False

    if not np.isfinite(tolerance) or tolerance < 0:
        return False

    # Compute the start and end points of the segment relative to the apex of the pyramid
    start_relative, end_relative = start_point - pyramid_apex, end_point - pyramid_apex

    # The average corner direction excludes the apex and gives an inward, forward direction
    # This calculation is only reliable in cartesian coordinates

    forward = np.mean(pyramid_corners - pyramid_apex, axis=0)
    forward_mag = vectMag(forward)

    # Check that the vector has some length, so that a direction must exist
    if forward_mag == 0.0:
        return False

    # Normalise
    forward = vectNorm(forward)

    # Construct the planes which define the pyramid, each defined by two vectors from the apex to adjacent corners
    planes_defined_by_vector_pairs = constructFoVPlanes(pyramid_apex, pyramid_corners)

    # Construct the perpendicular vectors to each plane, pointing inward toward the pyramid centre
    plane_inward_perpendiculars = constructPlaneInwardPerpendiculars(planes_defined_by_vector_pairs, forward)

    # Check to see if the vector has any interval after clipping has been completed
    interval_remains_after_clipping = intervalRemainsAfterClipping(start_relative, end_relative, plane_inward_perpendiculars, forward, tolerance)

    return interval_remains_after_clipping



### TEST CODE BELOW ###

def resizeECEFSegment(start_ecef, end_ecef, length):
    """ Resize an ECEF segment symmetrically about its midpoint.

    Arguments:
        start_ecef: [array-like] Start point in ECEF metres.
        end_ecef: [array-like] End point in ECEF metres.
        length: [float] Desired total length in metres, non-negative and finite.

    Return:
        [tuple] New (start, end) ECEF points as arrays. Their direction and
            midpoint are unchanged; a smaller length shortens the segment.

    Raises:
        ValueError: If the endpoints are invalid or coincident, or the length
            is invalid.
    """
    start = np.asarray(start_ecef, dtype=np.float64)
    end = np.asarray(end_ecef, dtype=np.float64)
    if not validateVector(start, end):
        raise ValueError("ECEF endpoints must be finite 3D points")
    length = float(length)
    if not np.isfinite(length) or length < 0:
        raise ValueError("Segment length must be non-negative and finite")
    direction = end - start
    magnitude = np.hypot.reduce(direction)
    if not np.isfinite(magnitude) or magnitude == 0:
        raise ValueError("ECEF endpoints must define a finite non-zero direction")
    midpoint = start/2 + end/2
    half_vector = (direction/magnitude)*(length/2)
    new_start, new_end = midpoint - half_vector, midpoint + half_vector
    if not validateVector(new_start, new_end):
        raise ValueError("Resized endpoints are not finite")
    return new_start, new_end


def ppToECEF(pp):
    """ Convert a platepar's station position to Earth-centred, Earth-fixed coordinates.

    Arguments:
        pp: [Platepar] Calibration containing latitude, longitude and WGS84 elevation.

    Return:
        [ndarray] Station position (x, y, z) in ECEF metres.
    """
    return np.array(latLonAlt2ECEFDeg(pp.lat, pp.lon, pp.elev))

def ppToPyramid(pp):
    """ Construct an ECEF pyramid approximating a platepar's field of view.

    Arguments:
        pp: [Platepar] Calibration containing station position and image geometry.

    Return:
        [tuple] (apex, corners), where apex is the station position in ECEF
            metres and corners is a (4, 3) array of ECEF points one metre
            from the station along the image-corner directions, in cyclic order.
            The pyramid extends beyond these points.
    """
    apex = ppToECEF(pp)
    corners_x = [0, pp.X_res, pp.X_res, 0]
    corners_y = [0, 0, pp.Y_res, pp.Y_res]
    elevations, azimuths = xyToAltAzPP(corners_x, corners_y, pp)
    corners = np.array(AER2ECEF(azimuths, elevations, 1, pp.lat, pp.lon, pp.elev)).T
    return apex, corners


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


def downloadTrajectorySummary(
        url="https://globalmeteornetwork.org/data/traj_summary_data/daily/"
            "traj_summary_20261213_solrange_261.0-262.0.txt"):
    """ Download a daily trajectory summary and save its endpoints as JSON.

    Keyword arguments:
        url: [str] URL of the semicolon-delimited trajectory summary text file.

    Return:
        trajectories: [dict] Entries keyed by unique trajectory identifier, with LatBeg,
            LonBeg, HtBeg, LatEnd, LonEnd, HtEnd and Participating Stations fields.
            Heights are in metres; Participating Stations is a comma-separated string.
            The JSON is saved under ~/RMS_data/Trajectories with the input file's basename.
    """

    with urllib.request.urlopen(url, timeout=120) as response:
        lines = response.read().decode("utf-8-sig").splitlines()

    numeric_fields = ("LatBeg", "LonBeg", "HtBeg", "LatEnd", "LonEnd", "HtEnd")
    columns = None
    trajectories = {}
    for line_number, line in enumerate(lines, 1):
        line = line.strip()
        if not line:
            continue
        if line.startswith("#"):
            header = [field.strip() for field in line.lstrip("#").split(";")]
            if header[0] == "Unique trajectory":
                columns = {field: header.index(field) for field in numeric_fields}
                columns["Participating Stations"] = header.index("Participating")
                column_count = len(header)
            continue
        if columns is None:
            raise ValueError("Trajectory summary header missing before line {}".format(line_number))

        values = [field.strip() for field in line.split(";")]
        if len(values) != column_count:
            raise ValueError("Unexpected trajectory column count on line {}".format(line_number))
        identifier = values[0]
        if not identifier or identifier in trajectories:
            raise ValueError("Missing or duplicate trajectory identifier on line {}".format(line_number))
        entry = {}
        for field in numeric_fields:
            value = float(values[columns[field]])
            if not np.isfinite(value):
                raise ValueError("Non-finite {} on line {}".format(field, line_number))
            entry[field] = value*1000 if field in ("HtBeg", "HtEnd") else value
        entry["Participating Stations"] = values[columns["Participating Stations"]]
        trajectories[identifier] = entry

    if columns is None:
        raise ValueError("Trajectory summary header missing")

    output_dir = os.path.expanduser("~/RMS_data/Trajectories")
    mkdirP(output_dir)
    filename = os.path.basename(urllib.parse.urlparse(url).path)
    output_path = os.path.join(output_dir, os.path.splitext(filename)[0] + ".json")
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=output_dir,
                                         delete=False) as output:
            temporary_path = output.name
            json.dump(trajectories, output, indent=2, allow_nan=False)
        os.replace(temporary_path, output_path)
    finally:
        if temporary_path is not None and os.path.exists(temporary_path):
            os.unlink(temporary_path)
    print("Saved %d trajectories to %s" % (len(trajectories), output_path))
    return trajectories



def checkTrajectorySummaryFOV(
        summary_path="~/RMS_data/Trajectories/traj_summary_20261213_solrange_261.0-262.0.json",
        pp=None):
    """ Compare trajectory intersections with the station's recorded participation.

    Keyword arguments:
        summary_path: [str] Trajectory JSON created by downloadTrajectorySummary. Defaults to the
            2026-12-13 summary in ~/RMS_data/Trajectories.
        pp: [Platepar or None] Station calibration. None loads ~/source/RMS/platepar_cmn2010.cal.

    Return:
        mismatches: [dict] Lists under participating_without_intersection and
            intersecting_without_participation. The first contains identifiers; the second contains
            strings combining an identifier and the set of participating stations. The lists are
            also printed. An intersection without participation does not necessarily imply a
            missed detection.
    """

    if pp is None:
        pp = Platepar()
        pp.read(os.path.expanduser("~/source/RMS/platepar_cmn2010.cal"))
    station_code = pp.station_code.strip()
    if not station_code:
        raise ValueError("Platepar station_code is missing")
    with open(os.path.expanduser(summary_path), encoding="utf-8") as summary:
        trajectories = json.load(summary)
    if not isinstance(trajectories, dict):
        raise ValueError("Trajectory summary must be a dictionary keyed by identifier")

    pyramid = ppToPyramid(pp)
    mismatches = {"participating_without_intersection": [], "intersecting_without_participation": []}
    for identifier, trajectory in trajectories.items():
        coordinates = np.array([trajectory[field] for field in
                                ("LatBeg", "LonBeg", "HtBeg", "LatEnd", "LonEnd", "HtEnd")],
                               dtype=np.float64)
        if not np.all(np.isfinite(coordinates)):
            raise ValueError("Non-finite coordinates for trajectory {}".format(identifier))
        start_ecef = latLonAlt2ECEFDeg(*coordinates[:3])
        end_ecef = latLonAlt2ECEFDeg(*coordinates[3:])
        intersects = vectorIntersectsPyramid(start_ecef, end_ecef, pyramid)

        stations = {station.strip() for station in trajectory["Participating Stations"].split(",")}
        participated = station_code in stations
        if participated and not intersects:
            mismatches["participating_without_intersection"].append(identifier)
        elif intersects and not participated:
            mismatches["intersecting_without_participation"].append(f"{identifier}, {stations}")

    for category, identifiers in mismatches.items():
        print("%s: %s (%d trajectories): %s" % (station_code, category, len(identifiers), identifiers))
    return mismatches


def ecefToLatLonAltDeg(ecef):
    """ Convert Earth-centred, Earth-fixed coordinates to geographical coordinates.

    Arguments:
        ecef: [array-like] ECEF coordinates (x, y, z) in metres.

    """

    x, y, z = ecef

    lat, lon, h = ecef2LatLonAlt(x, y, z)

    return np.degrees(lat), np.degrees(lon), h

if __name__ == "__main__":


    ### Simple example of use

    pp = Platepar()
    pp.read(os.path.expanduser("~/source/RMS//Tests/ExampleStationData/au0004.cal"))


    # Conduct two tests - one positive
    start_ecef = latLonAlt2ECEFDeg(-32.6125110,  115.667449,  79295.5)
    end_ecef = latLonAlt2ECEFDeg(-32.5904310,115.824375,  68953.0)
    intersects = vectorIntersectsPyramid(start_ecef, end_ecef, ppToPyramid(pp))

    print("Expect true Intersects:", intersects)


    # One negative
    start_ecef = latLonAlt2ECEFDeg(+32.6125110,  115.667449,  79295.5)
    end_ecef = latLonAlt2ECEFDeg(+32.5904310,115.824375,  68953.0)
    intersects = vectorIntersectsPyramid(start_ecef, end_ecef, ppToPyramid(pp))

    print("Expect false Intersects:", intersects)


    # Now take the initial positive test, and lengthen the vector so that neither the start point nor
    # the end point is inside the pyramid, but the vector still intersects it.

    start_ecef = np.array(latLonAlt2ECEFDeg(-32.6125110, 115.667449, 79295.5))
    end_ecef = np.array(latLonAlt2ECEFDeg(-32.5904310, 115.824375, 68953.0))

    # Resize the segment to be 1000 times longer, symmetrically about its midpoint
    start_ecef, end_ecef = resizeECEFSegment(start_ecef, end_ecef, 1000 * np.linalg.norm(end_ecef - start_ecef))
    start_x, start_y, start_z = start_ecef
    end_x, end_y, end_z = end_ecef
    print("New start and end geographic coordinates:", ecefToLatLonAltDeg(start_ecef), ecefToLatLonAltDeg(end_ecef))
    print("From midway between Africa and Perth, to somewhere around Honolulu")
    print("This tests that a vector which transits the FoV, but has neither start nor end point inside the FoV is still detected as intersecting the FoV.")
    intersects = vectorIntersectsPyramid(start_ecef, end_ecef, ppToPyramid(pp))

    print("Expect true Intersects:", intersects)

    # Convert a trajectory into ECEF coordinates


    pp = Platepar()

    # Run a test against a whole degree of trajectory summaries
    pp.read(os.path.expanduser("~/source/RMS/Tests/ExampleStationData/au0004.cal"))
    print(f"Loaded platepar for station {pp.station_code.strip()}")
    print("Downloading trajectory summary")
    downloadTrajectorySummary()
    print(f"Downloaded trajectory summary")
    checkTrajectorySummaryFOV(pp=pp,
                              summary_path="~/RMS_data/Trajectories/traj_summary_20261213_solrange_261.0-262.0.json")