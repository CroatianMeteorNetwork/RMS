""" Make a DXF outline of a physical light occluder from a mask image and a platepar.

The masked regions of the image (value 0, e.g. street lights) are mapped through the platepar to a plane
perpendicular to the optical axis at a given distance in front of the lens. The DXF holds the shape an
opaque plate in that plane must have to block them. All lengths are in mm.

A pixel's chief ray leaves the entrance pupil in the direction (tx, ty) and, at the plane, the beam of
that pixel is a disk of radius pupil/2 centred at D*(tx, ty). With M the masked region in tangent
coordinates, F the frame border and r = pupil/2 + margin, the DXF layers are:

    CLEAR           D*F grown by r      what the camera sees through at the plane
    OCCLUDER_FULL   D*M grown by r      blocks every masked direction completely (kept pixels next to the
                                        mask edge are partly vignetted)
    OCCLUDER_SAFE   D*M shrunk by r     never touches the beam of a kept pixel (masked pixels next to the
                                        mask edge are only partly blocked, thin features vanish)
    OPENING_FULL    CLEAR - OCCLUDER_FULL
    OPENING_SAFE    CLEAR - OCCLUDER_SAFE
    AXIS            a 10 mm cross on the optical axis

The plate is never mounted exactly where it was designed to be. Given a registration tolerance - how far
the plate may sit off sideways and up or down (as angles seen from the lens), how far it may be rotated
about the optical axis, and how far off its distance may be - three more layers hold the outlines which
work wherever within the tolerance the plate ends up:

    CLEAR_TOL       CLEAR at every placement within the tolerance
    OCCLUDER_TOL    OCCLUDER_FULL at every placement within the tolerance: blocks every masked direction
                    completely however the plate sits
    OPENING_TOL     CLEAR_TOL - OCCLUDER_TOL

Coordinates: x = image +x, y = image +y (down), origin on the optical axis, as seen from behind the
camera looking out.

Needs the shapely and ezdxf packages (pip install shapely ezdxf).
"""

from __future__ import print_function, division, absolute_import, unicode_literals

import os
import sys
import logging
import argparse

import numpy as np
import cv2

from RMS.Formats.Platepar import Platepar
from RMS.Astrometry.ApplyAstrometry import xyToRaDecPP
from RMS.Astrometry.Conversions import trueRaDec2ApparentAltAz
from RMS.Astrometry.CyFunctions import refractionScale


DXF_LAYERS = ["CLEAR", "OCCLUDER_FULL", "OCCLUDER_SAFE", "OPENING_FULL", "OPENING_SAFE"]

# Only written when a registration tolerance is given
DXF_TOLERANCE_LAYERS = ["CLEAR_TOL", "OCCLUDER_TOL", "OPENING_TOL"]


def _importGeometryPackages():
    """ Import shapely and ezdxf when they are needed, so that RMS does not depend on them. """

    try:
        import shapely
        import shapely.ops
        import shapely.affinity
        import shapely.geometry
        import ezdxf

    except ImportError as e:
        raise ImportError("The occluder DXF export needs the shapely and ezdxf packages ({:s}). "
            "Install them with: pip install shapely ezdxf".format(str(e)))

    # ezdxf logs every table it creates at the INFO level
    logging.getLogger("ezdxf").setLevel(logging.WARNING)

    return shapely, ezdxf


def pixelsToDirections(platepar, x, y, jd):
    """ Convert image pixels to unit vectors in the local (East, North, Up) frame, as the camera sees
        them (apparent directions at the given Julian date).

    Arguments:
        platepar: [Platepar object]
        x: [array like] Image X coordinates (px).
        y: [array like] Image Y coordinates (px).
        jd: [float] Julian date.

    Return:
        v: [ndarray (N, 3)] Unit vectors.
    """

    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = len(x)

    _, ra, dec, _ = xyToRaDecPP([float(jd)]*n, x, y, [1]*n, platepar, extinction_correction=False,
        jd_time=True, precompute_pointing_corr=True)

    azim, alt = trueRaDec2ApparentAltAz(np.asarray(ra, dtype=np.float64), np.asarray(dec, dtype=np.float64),
        float(jd), float(platepar.lat), float(platepar.lon), refraction=bool(platepar.refraction),
        refraction_scale=refractionScale(float(platepar.elev)))

    azim = np.radians(azim)
    alt = np.radians(alt)

    return np.column_stack([np.cos(alt)*np.sin(azim), np.cos(alt)*np.cos(azim), np.sin(alt)])


class TangentFrame(object):
    def __init__(self, platepar, jd, centre, h_px=10.0):
        """ Tangent plane about the optical axis: (tx, ty) = (v.e1/v.c, v.e2/v.c), with e1 along image +x
            and e2 along image +y.

        Arguments:
            platepar: [Platepar object]
            jd: [float] Julian date.
            centre: [tuple] (x, y) pixel of the optical axis.

        Keyword arguments:
            h_px: [float] Pixel offset used to find the image axes on the sky.
        """

        cx, cy = centre

        v = pixelsToDirections(platepar, [cx, cx + h_px, cx, cx - h_px, cx],
            [cy, cy, cy + h_px, cy, cy - h_px], jd)
        c, vx, vy, vmx, vmy = v

        self.c = c/np.linalg.norm(c)

        # Image +x defines +tx
        dx = vx - vmx
        e1 = dx - np.dot(dx, self.c)*self.c
        self.e1 = e1/np.linalg.norm(e1)

        # Image +y defines the sign of +ty
        e2 = np.cross(self.c, self.e1)
        if np.dot(vy - vmy, e2) < 0:
            e2 = -e2

        self.e2 = e2


    def project(self, v):
        """ Project unit vectors (N, 3) to tangent coordinates (N, 2). """

        z = v.dot(self.c)

        return np.column_stack([v.dot(self.e1)/z, v.dot(self.e2)/z])


def frameBorderPixels(x_res, y_res, step_px=2.0):
    """ Sample the frame border [0, x_res] x [0, y_res] every step_px as one loop. """

    nx = max(2, int(round(x_res/step_px)))
    ny = max(2, int(round(y_res/step_px)))

    xs = np.linspace(0, x_res, nx + 1)
    ys = np.linspace(0, y_res, ny + 1)

    x = np.concatenate([xs[:-1], np.full(ny, x_res), xs[::-1][:-1], np.full(ny, 0.0)])
    y = np.concatenate([np.full(nx, 0.0), ys[:-1], np.full(nx, y_res), ys[::-1][:-1]])

    return x, y


def maskRegionsPixels(mask_img, min_area_px):
    """ Masked region (mask == 0) as a shapely geometry in pixel coordinates, with holes. Pixel i covers
        [i, i + 1), so the frame spans [0, X_res] x [0, Y_res].

    Arguments:
        mask_img: [ndarray] Mask image, 0 = masked.
        min_area_px: [int] Masked blobs smaller than this are dropped.

    Return:
        region: [shapely geometry]
    """

    shapely, _ = _importGeometryPackages()

    masked = (mask_img == 0).astype(np.uint8)

    # Drop small blobs
    n, labels, stats, _ = cv2.connectedComponentsWithStats(masked, connectivity=8)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < min_area_px:
            masked[labels == i] = 0

    contours, hierarchy = cv2.findContours(masked, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)

    if hierarchy is None:
        return shapely.geometry.MultiPolygon()

    hierarchy = hierarchy[0]

    polygons = []
    for i, contour in enumerate(contours):

        # Holes are handled with their parent
        if hierarchy[i][3] != -1:
            continue

        outer = contour[:, 0, :].astype(float) + 0.5

        if len(outer) < 3:
            continue

        holes = []
        j = hierarchy[i][2]
        while j != -1:
            hole = contours[j][:, 0, :].astype(float) + 0.5
            if len(hole) >= 3:
                holes.append(hole)
            j = hierarchy[j][0]

        polygon = shapely.geometry.Polygon(outer, holes)
        if not polygon.is_valid:
            polygon = polygon.buffer(0)

        polygons.append(polygon)

    region = shapely.ops.unary_union(polygons)

    # Contours run through pixel centres, the pixels extend half a pixel beyond them
    region = region.buffer(0.5, join_style=2)

    # Straight pixel edges are curves in the tangent plane
    region = shapely.segmentize(region, 2.0)

    return region


def _asPolygons(geom):
    """ List of the polygons in a shapely geometry. """

    if geom.is_empty:
        return []

    if hasattr(geom, "geoms"):
        return [g for g in geom.geoms if (g.geom_type == "Polygon") and (g.area > 0)]

    return [geom] if geom.geom_type == "Polygon" else []


def opticalAxisPixel(platepar, axis):
    """ Pixel of the optical axis: the distortion centre of the platepar (the lens barrel) for
        "distortion", the image centre for "image". """

    if axis == "distortion":
        return [float(c) for c in platepar.getDistortionCentre()]

    return [platepar.X_res/2.0, platepar.Y_res/2.0]


def toleranceBuffer(geom, distance, shift_x=0.0, shift_y=0.0, rotation=0.0, distance_tol=0.0, step=0.25):
    """ Grow an outline at the plane to what it covers at every placement of the plate within the
        registration tolerance. The plate may be rotated about the optical axis, be nearer or farther
        than designed, and sit off sideways and up or down by anything inside an ellipse.

    Arguments:
        geom: [shapely geometry] Outline at the plane (mm), origin on the optical axis.
        distance: [float] Distance of the plane from the lens (mm).

    Keyword arguments:
        shift_x: [float] Tolerance of the plate position along image x, as the angle it subtends at the
            lens (deg). The plate may be off by distance*tan(shift_x) mm either way.
        shift_y: [float] Same along image y (deg).
        rotation: [float] Tolerance of the plate rotation about the optical axis, either way (deg).
        distance_tol: [float] Tolerance of the plate distance, either way (mm).
        step: [float] The rotation and the distance are sampled so that no point of the outline moves
            more than this between two samples (mm).

    Return:
        [shapely geometry] The grown outline.
    """

    shapely, _ = _importGeometryPackages()

    if geom.is_empty:
        return geom


    def farthestPoint(g):
        x_min, y_min, x_max, y_max = g.bounds
        return max(np.hypot(x, y) for x in (x_min, x_max) for y in (y_min, y_max))

    def sweep(g, travel, transform, values):

        # The outline at a sample of placements. A point of it moves at most 'step' from one sample to
        #   the next, so growing the union by half of that covers what lies between the samples.
        n = int(np.ceil(travel/step)) + 1
        copies = [transform(g, value) for value in np.linspace(values[0], values[1], max(n, 2))]

        return shapely.ops.unary_union(copies).buffer(step/2.0, quad_segs=4)


    # Rotation about the optical axis: nothing on the axis, the most at the edge of the field
    if rotation > 0:
        geom = sweep(geom, 2*farthestPoint(geom)*np.radians(rotation),
            lambda g, angle: shapely.affinity.rotate(g, angle, origin=(0, 0)), (-rotation, rotation))

    # A plate that is nearer covers more of the field, one that is farther covers less: the outline
    #   which covers a direction at the distance d is the one at the nominal distance scaled by d/distance
    if distance_tol > 0:
        fraction = min(distance_tol/distance, 0.9)
        geom = sweep(geom, 2*farthestPoint(geom)*fraction,
            lambda g, s: shapely.affinity.scale(g, xfact=s, yfact=s, origin=(0, 0)),
            (1 - fraction, 1 + fraction))

    # Offset in the plane by anything inside an ellipse. Growing by an ellipse is growing by a circle in
    #   coordinates in which the ellipse is one.
    a = distance*np.tan(np.radians(shift_x))
    b = distance*np.tan(np.radians(shift_y))

    if (a > 0) or (b > 0):

        a = max(a, 1e-3)
        b = max(b, 1e-3)

        geom = shapely.affinity.scale(geom, xfact=1.0, yfact=a/b, origin=(0, 0))
        geom = geom.buffer(a, quad_segs=32)
        geom = shapely.affinity.scale(geom, xfact=1.0, yfact=b/a, origin=(0, 0))

    return geom


def occluderFromMask(mask_img, platepar, distance=150.0, pupil=4.2, margin=0.5, axis="distortion",
    min_area_px=200, simplify=0.2, min_piece=4.0, jd=None, shift_x=0.0, shift_y=0.0, rotation=0.0,
    distance_tol=0.0):
    """ Compute the occluder outlines at a plane in front of the lens.

    Arguments:
        mask_img: [ndarray] Mask image (Y_res, X_res), 0 = direction to block.
        platepar: [Platepar object]

    Keyword arguments:
        distance: [float] Distance of the plane from the entrance pupil (mm). At 150 mm the few mm between
            the lens front and the pupil do not matter.
        pupil: [float] Entrance pupil diameter (mm), focal length divided by the f-number.
        margin: [float] Extra radius on the pupil disk (mm).
        axis: [str] "distortion" - optical axis at the distortion centre of the platepar (the lens
            barrel), "image" - at the image centre.
        min_area_px: [int] Masked blobs smaller than this are dropped.
        simplify: [float] Polyline tolerance at the plane (mm).
        min_piece: [float] Pieces smaller than this area are dropped (mm^2).
        jd: [float] Julian date at which the platepar is evaluated. None for the platepar reference time.
        shift_x: [float] Registration tolerance of the plate along image x, as an angle seen from the
            lens (deg). See toleranceBuffer.
        shift_y: [float] Same along image y (deg).
        rotation: [float] Registration tolerance of the plate rotation about the optical axis (deg).
        distance_tol: [float] Registration tolerance of the plate distance (mm).

    Return:
        layers: [dict] Shapely geometry per DXF layer name (see DXF_LAYERS), and "SHADOW_FULL":
            everything a plate cut to OCCLUDER_FULL shadows, at least partly, when it sits exactly in
            place. With a registration tolerance, also the DXF_TOLERANCE_LAYERS and "SHADOW_TOL":
            everything a plate cut to OCCLUDER_TOL can shadow, at least partly, when it sits anywhere
            within the tolerance. The shadows are not outlines to cut, they show what is lost.
    """

    shapely, _ = _importGeometryPackages()

    if mask_img.ndim > 2:
        mask_img = mask_img[:, :, 0]

    if mask_img.shape != (platepar.Y_res, platepar.X_res):
        raise ValueError("The mask ({:d}x{:d}) does not match the platepar ({:d}x{:d})".format(
            mask_img.shape[1], mask_img.shape[0], platepar.X_res, platepar.Y_res))

    if jd is None:
        jd = float(platepar.JD)

    frame = TangentFrame(platepar, jd, opticalAxisPixel(platepar, axis))
    radius = pupil/2.0 + margin


    def projectRing(coords):
        xy = np.array(coords)[:-1]
        return frame.project(pixelsToDirections(platepar, xy[:, 0], xy[:, 1], jd))

    def projectPolygon(polygon):
        projected = shapely.geometry.Polygon(projectRing(polygon.exterior.coords),
            [projectRing(hole.coords) for hole in polygon.interiors])
        return projected if projected.is_valid else projected.buffer(0)

    def dropSmall(geom):
        return shapely.ops.unary_union([p for p in _asPolygons(geom) if p.area >= min_piece])


    # Frame border and masked region in tangent coordinates
    border_x, border_y = frameBorderPixels(platepar.X_res, platepar.Y_res)
    frame_t = shapely.geometry.Polygon(frame.project(pixelsToDirections(platepar, border_x, border_y, jd)))
    if not frame_t.is_valid:
        frame_t = frame_t.buffer(0)

    region_px = maskRegionsPixels(mask_img, min_area_px)
    region_t = shapely.ops.unary_union([projectPolygon(p) for p in _asPolygons(region_px)])

    # Scale to the plane and apply the pupil disk
    frame_mm = shapely.affinity.scale(frame_t, xfact=distance, yfact=distance, origin=(0, 0))
    region_mm = shapely.affinity.scale(region_t, xfact=distance, yfact=distance, origin=(0, 0))

    clear = shapely.geometry.polygon.orient(frame_mm.buffer(radius, quad_segs=64), sign=1.0)
    occluder_full = region_mm.buffer(radius, quad_segs=32)
    occluder_safe = dropSmall(region_mm.buffer(-radius, quad_segs=32))

    # Along the frame edge the two buffered boundaries coincide, a small extra buffer on the blocking side
    #   avoids slivers in the plate cutout
    opening_full = dropSmall(clear.difference(occluder_full.buffer(0.2)))
    opening_safe = dropSmall(clear.difference(occluder_safe))

    layers = {"CLEAR": clear, "OCCLUDER_FULL": occluder_full, "OCCLUDER_SAFE": occluder_safe,
        "OPENING_FULL": opening_full, "OPENING_SAFE": opening_safe}

    # The beam of a pixel is as wide as the pupil, so the plate dims the sky that far beyond its edge
    #   even when it sits exactly in place
    layers["SHADOW_FULL"] = occluder_full.buffer(radius, quad_segs=16)

    # Outlines that hold wherever the plate sits within the registration tolerance
    if (shift_x > 0) or (shift_y > 0) or (rotation > 0) or (distance_tol > 0):

        def grow(geom):
            return toleranceBuffer(geom.simplify(0.05, preserve_topology=True), distance, shift_x=shift_x,
                shift_y=shift_y, rotation=rotation, distance_tol=distance_tol)

        clear_tol = grow(frame_mm).buffer(radius, quad_segs=64)
        occluder_tol = grow(region_mm).buffer(radius, quad_segs=32)
        opening_tol = dropSmall(clear_tol.difference(occluder_tol.buffer(0.2)))

        # The plate as cut, at every placement, and the width of the beam around it
        shadow_tol = grow(occluder_tol).buffer(radius, quad_segs=16)

        layers.update({"CLEAR_TOL": clear_tol, "OCCLUDER_TOL": occluder_tol, "OPENING_TOL": opening_tol,
            "SHADOW_TOL": shadow_tol})

    for name in layers:
        layers[name] = layers[name].simplify(simplify, preserve_topology=True)

    return layers


def planeToImage(geoms, platepar, distance, axis="distortion", jd=None, grid_px=8, max_size=4000):
    """ Draw outlines at the plane into the image: a pixel is set where the middle of its beam meets
        the outline.

    Arguments:
        geoms: [list] Shapely geometries at the plane (mm), e.g. layers of occluderFromMask.
        platepar: [Platepar object]
        distance: [float] Distance of the plane from the lens (mm).

    Keyword arguments:
        axis: [str] See occluderFromMask.
        jd: [float] Julian date at which the platepar is evaluated. None for the platepar reference time.
        grid_px: [int] The platepar is evaluated on a grid of this spacing and interpolated (px).
        max_size: [int] Largest side of the picture of the plane the outlines are drawn in (px).

    Return:
        images: [list] One (Y_res, X_res) bool array per geometry.
    """

    from scipy.interpolate import RectBivariateSpline

    if jd is None:
        jd = float(platepar.JD)

    frame = TangentFrame(platepar, jd, opticalAxisPixel(platepar, axis))

    x_res, y_res = int(platepar.X_res), int(platepar.Y_res)

    # Where the beam of each pixel meets the plane (mm). Pixel i is centred on i + 0.5.
    grid_x = np.linspace(0.5, x_res - 0.5, max(2, x_res//grid_px))
    grid_y = np.linspace(0.5, y_res - 0.5, max(2, y_res//grid_px))
    mesh_x, mesh_y = np.meshgrid(grid_x, grid_y)

    plane = distance*frame.project(pixelsToDirections(platepar, mesh_x.ravel(), mesh_y.ravel(), jd))

    pixels_x, pixels_y = np.arange(x_res) + 0.5, np.arange(y_res) + 0.5
    plane_x = RectBivariateSpline(grid_y, grid_x, plane[:, 0].reshape(mesh_x.shape), kx=1, ky=1)(pixels_y,
        pixels_x)
    plane_y = RectBivariateSpline(grid_y, grid_x, plane[:, 1].reshape(mesh_x.shape), kx=1, ky=1)(pixels_y,
        pixels_x)

    # Picture of the part of the plane the image looks through
    x_min, x_max = plane_x.min(), plane_x.max()
    y_min, y_max = plane_y.min(), plane_y.max()
    res = max(x_max - x_min, y_max - y_min)/float(max_size)

    width = int(np.ceil((x_max - x_min)/res)) + 2
    height = int(np.ceil((y_max - y_min)/res)) + 2

    col = np.clip(np.round((plane_x - x_min)/res).astype(int), 0, width - 1)
    row = np.clip(np.round((plane_y - y_min)/res).astype(int), 0, height - 1)

    images = []
    for geom in geoms:

        # All the rings at once: fillPoly fills by the even-odd rule, which leaves the holes empty
        rings = []
        for polygon in _asPolygons(geom):
            for ring in [polygon.exterior] + list(polygon.interiors):
                xy = np.asarray(ring.coords)
                rings.append(np.round(np.column_stack([(xy[:, 0] - x_min)/res,
                    (xy[:, 1] - y_min)/res])).astype(np.int32))

        picture = np.zeros((height, width), dtype=np.uint8)
        if rings:
            cv2.fillPoly(picture, rings, 1)

        images.append(picture[row, col] > 0)

    return images


def writeOccluderDXF(file_path, layers):
    """ Write the occluder outlines as closed polylines, one DXF layer per outline, units mm.

    Arguments:
        file_path: [str] Path of the DXF file.
        layers: [dict] Output of occluderFromMask.
    """

    _, ezdxf = _importGeometryPackages()
    from ezdxf import units

    doc = ezdxf.new("R2010")
    doc.units = units.MM
    doc.header["$INSUNITS"] = units.MM
    msp = doc.modelspace()

    for i, name in enumerate(DXF_LAYERS + [name for name in DXF_TOLERANCE_LAYERS if name in layers]):
        doc.layers.add(name=name, color=(i%6) + 1)
        for polygon in _asPolygons(layers[name]):
            for ring in [polygon.exterior] + list(polygon.interiors):
                msp.add_lwpolyline(list(ring.coords)[:-1], close=True, dxfattribs={"layer": name})

    doc.layers.add(name="AXIS", color=8)
    msp.add_line((-5, 0), (5, 0), dxfattribs={"layer": "AXIS"})
    msp.add_line((0, -5), (0, 5), dxfattribs={"layer": "AXIS"})

    doc.saveas(file_path)


def occluderSummary(layers, distance):
    """ One-paragraph description of the outlines. """

    def size(geom):
        if geom.is_empty:
            return "empty"
        x_min, y_min, x_max, y_max = geom.bounds
        return "{:.0f} x {:.0f} mm".format(x_max - x_min, y_max - y_min)

    clear = layers["CLEAR"]
    full = layers["OCCLUDER_FULL"].intersection(clear)
    safe = layers["OCCLUDER_SAFE"].intersection(clear)

    summary = ("Plane at {:.0f} mm: clear opening {:s}.\n"
        "OCCLUDER_FULL: {:s} in {:d} piece(s), {:.0f}% of the clear area.\n"
        "OCCLUDER_SAFE: {:s} in {:d} piece(s), {:.0f}% of the clear area.").format(distance, size(clear),
        size(full), len(_asPolygons(layers["OCCLUDER_FULL"])), 100.0*full.area/clear.area,
        size(safe), len(_asPolygons(layers["OCCLUDER_SAFE"])), 100.0*safe.area/clear.area)

    if "OCCLUDER_TOL" in layers:
        tol = layers["OCCLUDER_TOL"].intersection(clear)
        summary += ("\nOCCLUDER_TOL (with the registration tolerance): {:s} in {:d} piece(s), {:.0f}% of "
            "the clear area.").format(size(tol), len(_asPolygons(layers["OCCLUDER_TOL"])),
            100.0*tol.area/clear.area)

    return summary


def exportOccluderDXF(file_path, mask_img, platepar, **kwargs):
    """ Compute the occluder outlines and write them to a DXF file.

    Arguments:
        file_path: [str] Path of the DXF file.
        mask_img: [ndarray] Mask image, 0 = direction to block.
        platepar: [Platepar object]

    Keyword arguments:
        See occluderFromMask.

    Return:
        summary: [str] Description of the outlines.
    """

    layers = occluderFromMask(mask_img, platepar, **kwargs)

    if layers["OCCLUDER_FULL"].is_empty:
        raise ValueError("The mask has no masked region to block.")

    writeOccluderDXF(file_path, layers)

    return occluderSummary(layers, kwargs.get("distance", 150.0))



if __name__ == "__main__":

    ### COMMAND LINE ARGUMENTS

    arg_parser = argparse.ArgumentParser(description="""Make a DXF outline of a physical light occluder
        from a mask image and a platepar.""")

    arg_parser.add_argument('platepar', metavar='PLATEPAR', type=str,
        help="Path to the platepar file.")

    arg_parser.add_argument('mask', metavar='MASK', type=str,
        help="Path to the mask image, 0 = direction to block.")

    arg_parser.add_argument('-d', '--distance', metavar='MM', type=float, default=150.0,
        help="Distance of the occluder plane from the lens (mm). 150 by default.")

    arg_parser.add_argument('-p', '--pupil', metavar='MM', type=float, default=4.2,
        help="Entrance pupil diameter (mm), focal length divided by the f-number. 4.2 by default.")

    arg_parser.add_argument('-m', '--margin', metavar='MM', type=float, default=0.5,
        help="Extra radius on the pupil disk (mm). 0.5 by default.")

    arg_parser.add_argument('-a', '--axis', choices=["distortion", "image"], default="distortion",
        help="Optical axis at the distortion centre of the platepar (default) or at the image centre.")

    arg_parser.add_argument('-s', '--shift', metavar='DEG', type=float, nargs='+', default=[0.0],
        help="""Registration tolerance: how far the plate may sit off its place, as an angle seen from the
        lens. One value for any direction, or two for left/right and up/down. 0 by default.""")

    arg_parser.add_argument('-r', '--rotation', metavar='DEG', type=float, default=0.0,
        help="Registration tolerance: how far the plate may be rotated about the optical axis. 0 by default.")

    arg_parser.add_argument('--disttol', metavar='MM', type=float, default=0.0,
        help="Registration tolerance: how far off the distance of the plate may be. 0 by default.")

    arg_parser.add_argument('-o', '--output', metavar='DXF', type=str, default=None,
        help="""Path of the DXF file. By default occluder_<station>_az<azimuth>_alt<altitude>_<distance>mm.dxf
        next to the mask, the name SkyFit2 gives it.""")

    cml_args = arg_parser.parse_args()

    #########################

    platepar = Platepar()
    if not platepar.read(cml_args.platepar):
        sys.exit("Cannot read the platepar: " + cml_args.platepar)

    mask_img = cv2.imread(cml_args.mask, cv2.IMREAD_GRAYSCALE)
    if mask_img is None:
        sys.exit("Cannot read the mask: " + cml_args.mask)

    dxf_path = cml_args.output
    if dxf_path is None:
        dxf_path = os.path.join(os.path.dirname(os.path.abspath(cml_args.mask)),
            "occluder_{:s}_az{:03d}_alt{:02d}_{:.0f}mm.dxf".format(str(platepar.station_code),
                int(round(platepar.az_centre))%360, int(round(platepar.alt_centre)), cml_args.distance))

    print(exportOccluderDXF(dxf_path, mask_img, platepar, distance=cml_args.distance, pupil=cml_args.pupil,
        margin=cml_args.margin, axis=cml_args.axis, shift_x=cml_args.shift[0], shift_y=cml_args.shift[-1],
        rotation=cml_args.rotation, distance_tol=cml_args.disttol))

    print("DXF saved to:", dxf_path)
