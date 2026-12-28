# RPi Meteor Station
# Copyright (C) 2016  Dario Zubovic, Denis Vida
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

from __future__ import print_function, absolute_import, division

import argparse
from time import time
import datetime
import sys, os
import traceback

import numpy as np
import cv2
import scipy.ndimage as ndimage

# Plotting
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from mpl_toolkits.mplot3d import Axes3D

# RMS imports
from RMS.Astrometry.Conversions import jd2Date, trueRaDec2ApparentAltAz
import RMS.ConfigReader as cr
from RMS.DetectionTools import getThresholdedStripe3DPoints, loadImageCalibration, binImageCalibration, \
    dilateCoordinates
from RMS.Formats.AsgardEv import writeEv
from RMS.Formats.AST import xyToRaDecAST
from RMS.Formats import FFfile
from RMS.Formats import FTPdetectinfo
from RMS.Formats import FRbin
from RMS.Formats.FrameInterface import detectInputType
from RMS.Formats.AST import loadAST
from RMS.Logger import LoggingManager, getLogger
from RMS.Misc import mkdirP
from RMS.Routines import Kht
from RMS.Routines.Grouping3D import find3DLines, getAllPoints
from RMS.Routines.CompareLines import compareLines
from RMS.Routines import MaskImage
from RMS.Routines import Image
from RMS.Routines import RollingShutterCorrection
from RMS.Routines.Image import thresholdFF, signalToNoise, CoordinateFilter

# Morphology - Cython init
import pyximport
pyximport.install(setup_args={'include_dirs':[np.get_include()]})
import RMS.Routines.MorphCy as morph
from RMS.Routines.BinImageCy import binImage

# If True, all detection details will be logged
VERBOSE_DEBUG = False


# Get the logger from the main module
log = getLogger("rmslogger")



def logDebug(*log_str):
    """ Log detection debug messages. """

    if VERBOSE_DEBUG:

        log_str = map(str, log_str)

        log.debug(" ".join(log_str))




def getPolarLine(x1, y1, x2, y2, img_h, img_w):
    """ Calculate polar line coordinates (Hough transform coordinates) rho and theta given the 2 points that 
        define a line in Cartesian coordinates. Coordinate system starts in the image center, to replicate 
        the used HT implementation.
    
    Arguments:
        x1: [float] X component of the first point
        y1: [float] Y component of the first point
        x2: [float] X component of the second point
        y2: [float] Y component of the second point
    
    Return:
        (rho, theta): [tuple of floats] rho (distance in px) and theta (angle in degrees) polar line 
            coordinates
    """

    x0 = float(img_w)/2
    y0 = float(img_h)/2

    dx = float(x2 - x1)
    dy = float(y2 - y1)

    # Calculate polar line coordinates
    theta = -np.arctan2(dx, dy)
    rho = (dy * x0 - dx * y0 + x2*y1 - y2*x1) / np.sqrt(dy**2 + dx**2)
    
    # Correct for quadrant
    if rho > 0:
        theta += np.pi
    else:
        rho = -rho

    return rho, np.degrees(theta)



def _getCartesian(rho, theta):
        """ Convert rho and theta to cartesian x and y points.
        """
        
        return np.cos(np.radians(theta))*rho, np.sin(np.radians(theta))*rho



def mergeLines(line_list, min_distance, img_w, img_h, last_count=0):
    """ Merge similar lines defined by rho and theta.
    
    Arguments:
        line_list: [list] A list of (rho, phi, min_frame, max_frame) tuples which define a KHT line.
        min_distance: [float] Minimum distance between two vectors described by line parameters for the lines 
            to be joined.
        img_w: [int] Image width.
        img_h: [int] Image height.

    Keyword arguments:
        last_count: [int] Used for recursion, default is 0 and it should be left as is!

    Return:
        final_list: [list] List of (rho, phi, min_frame, max_frame) tuples after line merging.

    """


    # Return if less than 2 lines
    if len(line_list) < 2:
        return line_list

    final_list = []
    paired_indices = []

    for i, line1 in enumerate(line_list):

        # Skip if the line was paired
        if i in paired_indices:
            continue

        found_pair = False

        # Get polar coordinates of line
        rho1, theta1, min_frame1, max_frame1 = line1

        

        for j, line2 in enumerate(line_list[i+1:]):

            # Get real j index in respect to line_list
            j = i + j + 1

            # Skip if the line was paired
            if j in paired_indices:
                continue

            # Get polar coordinates of line
            rho2, theta2, min_frame2, max_frame2 = line2

            # If the minimum frame of this line is larger than the maximum frame of the reference line
            #   skip this loop because there is no time overlap, and we know the lines are ordered by frame
            if min_frame2 > max_frame1:
                break


            # If there is no time overlap, skip this pair
            if not ((max_frame1 >= min_frame2) and (min_frame1 <= max_frame2)):
                continue


            # Check if the points are close enough
            if compareLines(rho1, theta1, rho2, theta2, img_h, img_w) < min_distance:

                # Remove old lines
                paired_indices.append(i)
                paired_indices.append(j)

                # Get cartesian coordinates of a point described by the polar vector
                x1, y1 = _getCartesian(rho1, theta1)

                # Get cartesian coordinates of a point described by the polar vector
                x2, y2 = _getCartesian(rho2, theta2)

                # Merge line
                x_avg = (x1 + x2)/2
                y_avg = (y2 + y1)/2

                # Return to polar space
                theta_avg = np.degrees(np.arctan2(y_avg, x_avg))
                rho_avg = np.sqrt(x_avg**2 + y_avg**2)

                # Choose the frame range
                frame_min = min((line1[2], line2[2]))
                frame_max = max((line1[3], line2[3]))

                # Add merged lines to line list
                final_list.append([rho_avg, theta_avg, frame_min, frame_max])

                found_pair = True

                break

        # Add point back to the list if pair was not found
        if not found_pair:
            final_list.append([rho1, theta1, line1[2], line1[3]])

    # Use recursion until the number of lines stabilizes
    if len(final_list) != last_count:
        final_list = mergeLines(final_list, min_distance, img_w, img_h, len(final_list))

    return final_list



def merge3DLines(line_list, vect_angle_thresh, last_count=0, max_distance=None):
    """ Merge similar lines found by the 3D detector. 

        Calculate the vector between the first point of the first line and the last point of the second line, 
        and then compares the angle difference to individual line vectors. If all vecters have angles that are 
        close enough, merge the line. Frame ranges also have to overlap to merge the line. With max_distance,
        the end points of both lines also have to lie within max_distance px of the line through the earliest and
        the latest of them, in the image.
    
    Arguments:
        line_list: [list] A list of lines found by grouping3D algorithm.
        vect_angle_thresh: [float] Minimum angle between vectors to merge the lines.

    Keyword arguments:
        last_count: [int] Used for recursion, default is 0 and it should be left as is!
        max_distance: [float] Largest distance (px) of the end points of both lines from the line through the
            earliest and the latest of them, in the image. None (default) does not check it.
    
    Return:
        final_list: [list] A list of merged lines.

    """

    def _vectorAngle(v1, v2):
        """ Calculate an angle (in degrees) between two vectors.

        Arguments:
            v1: [ndarray] first vector
            v2: [ndarray] second vector

        Return:
            angle: [float] angle in degrees
        """

        # Calculate angle between vectors
        cosang = np.dot(v1, v2)
        sinang = np.linalg.norm(np.cross(v1, v2))
        angle = np.degrees(np.arctan2(sinang, cosang))

        if angle > 180:
            angle = abs(angle - 360)

        elif angle < 0:
            angle = abs(angle)

        return angle


    def _imageDistance(point, start, end):
        """ Distance (px) of a point from the line through start and end, in the image (x, y only). """

        dx, dy = end[0] - start[0], end[1] - start[1]
        length = np.hypot(dx, dy)
        if length == 0:
            return np.hypot(point[0] - start[0], point[1] - start[1])

        return abs(dx*(point[1] - start[1]) - dy*(point[0] - start[0]))/length


    def _outermostEnds(points):
        """ The end points of two lines sorted by frame, with the earliest and the latest one first and last.
            Of end points in the same frame, the pair farthest apart is taken: the end points of a short
            meteor found twice often share their frames, and the line between the wrong ones points a few
            degrees off it.
        """

        frame_min = min(point[2] for point in points)
        frame_max = max(point[2] for point in points)
        first, last = max(((i, j) for i in range(len(points)) for j in range(len(points))
            if (i != j) and (points[i][2] == frame_min) and (points[j][2] == frame_max)),
            key=lambda pair: np.hypot(points[pair[1]][0] - points[pair[0]][0],
                points[pair[1]][1] - points[pair[0]][1]))
        middle = sorted((points[k] for k in range(len(points)) if k not in (first, last)),
            key=lambda point: point[2])

        return [points[first]] + middle + [points[last]]


    # Return if less than 2 lines
    if len(line_list) < 2:
        return line_list

    # Sort the lines by the frames of their points, so the vector from the first point of a line to the last
    #   point of a line after it in the list points forward in time (with a later segment first it pointed
    #   back, about 180 deg from both lines, and the segments of one meteor were never merged)
    line_list = sorted(line_list, key=lambda l: (l[0][2], l[1][2]))

    final_list = []
    paired_indices = []

    for i, line1 in enumerate(line_list):

        # Skip if the line is already paired
        if i in paired_indices:
            continue

        # Extract first point
        x11, y11, z11 = line1[0]

        # Extract second point
        x12, y12, z12 = line1[1]

        # Get frame range
        line1_fmin, line1_fmax = line1[4:6]

        # Create a vector from line points
        v1 = np.array([x12-x11, y12-y11, z12-z11])

        found_pair = False

        for j, line2 in enumerate(line_list[i+1:]):

            # Get real j index value with respect to line_list
            j = j + i + 1

            # Skip if the line is already paired
            if j in paired_indices:
                continue

            # Extract first point
            x21, y21, z21 = line2[0]

            # Extract second point
            x22, y22, z22 = line2[1]

            # Get frame range
            line2_fmin, line2_fmax = line2[4:6]

            # Create a vector from line points
            v2 = np.array([x22-x21, y22-y21, z22-z21])


            # Create a vector from the first point of the first line and the last point of the second line
            v_both = np.array([x22 - x11, y22 - y11, z22 - z11])

            # Calculate the angle between the v_both and v1
            vect_angle1 = _vectorAngle(v1, v_both)

            # Calculate the angle between the v_both and v1
            vect_angle2 = _vectorAngle(v2, v_both)


            # Check if the vector angles are close enough to the vector that connects them
            if (vect_angle1 < vect_angle_thresh) and (vect_angle2 < vect_angle_thresh):

                # Check if the frames overlap
                if set(range(line1_fmin, line1_fmax+1)).intersection(range(line2_fmin, line2_fmax+1)):

                    # Both lines have to lie along the line through their earliest and latest end points:
                    #   two objects moving in similar directions at the same time pass the angle check also
                    #   when they are far apart in the image, and the merged line has only one of them in its
                    #   stripe, or neither
                    ends = _outermostEnds((line1[0], line1[1], line2[0], line2[1]))
                    if (max_distance is not None) and \
                        (max(_imageDistance(point, ends[0], ends[-1]) for point in ends[1:-1]) > max_distance):

                        continue

                    # Choose the frame range
                    frame_min = min((line1_fmin, line2_fmin))
                    frame_max = max((line1_fmax, line2_fmax))

                    # Remove old lines
                    paired_indices.append(i)
                    paired_indices.append(j)

                    found_pair = True

                    # Add merged line to the list, running from the earliest to the latest end point of the
                    #   two (with the end points of the first segment only, the line of a long meteor stopped
                    #   where its first segment did)
                    final_list.append([ends[0], ends[-1], max(line1[2], line2[2]), max(line1[3], line2[3]),
                        frame_min, frame_max])

                    break

        # Add point back to the list if pair was not found
        if not found_pair:
            final_list.append(line1)

    # Use recursion until the number of lines stabilizes
    if len(final_list) != last_count:
        final_list = merge3DLines(final_list, vect_angle_thresh, len(final_list), max_distance=max_distance)

    return final_list



# Windows with more threshold passers than this skip the isolated-pixel count of the early-out and go
# straight to the morphology: with that many passers a line is likely anyway, and the count would cost
# more than it saves
EARLY_OUT_MAX_PASSERS = 5000


def countNonIsolated(xs, ys, nrows, ncols):
    """ Number of threshold passers that survive MorphCy.clean, counted on the passer list instead of
        the image: a passer is kept if it has at least one bright 8-neighbour. clean never visits row
        0 or column 0, so passers there are kept regardless. This is exact for clean (a pixel with a
        neighbour also keeps that neighbour, so there is no cascade), and it is what the 3D stage sees
        of a window, since it cleans the window image before taking its points.

    Arguments:
        xs, ys: [ndarray int] Passer coordinates.
        nrows, ncols: [int] Image size.

    Return:
        [int] Number of passers kept by clean.
    """

    if len(xs) == 0:
        return 0

    xs = np.asarray(xs, dtype=np.intp)
    ys = np.asarray(ys, dtype=np.intp)
    keys = np.sort(ys*ncols + xs)

    has_neighbour = np.zeros(len(xs), dtype=bool)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            ny = ys + dy
            nx = xs + dx
            inside = (ny >= 0) & (ny < nrows) & (nx >= 0) & (nx < ncols)
            nk = ny[inside]*ncols + nx[inside]
            found = keys[np.minimum(np.searchsorted(keys, nk), len(keys) - 1)] == nk
            has_neighbour[np.flatnonzero(inside)[found]] = True

    return int(np.count_nonzero(has_neighbour | (ys == 0) | (xs == 0)))


# Pieces slower than this (px/frame) have no direction to compare when merging detections
MERGE_MIN_SPEED = 0.5

# Pieces with fewer centroids have no reliable direction or speed: a few centroids of a saturated blob can
#   point 30 deg off the track they lie on, so only the fit of one track through both decides for them
MERGE_MIN_CENTROIDS_DIRECTION = 10

# The largest ratio of the speeds of two pieces of one event (a fireball slows down, not by half)
MERGE_MAX_SPEED_RATIO = 2.0


def trackVelocity(centroids):
    """ Velocity of a detection from a line fitted to its centroids in time.

    Arguments:
        centroids: [ndarray] Centroids with all columns (frame, sequence number, X, Y, ...).

    Return:
        [ndarray] (vx, vy) in pixels per frame.
    """

    return np.array([np.polyfit(centroids[:, 0], centroids[:, 2], 1)[0],
        np.polyfit(centroids[:, 0], centroids[:, 3], 1)[0]])


# Stretches of points taken along one line, at most. A gap ends a stretch of the points of a line
LINE_MAX_STRETCHES = 3

# Share of the centroids of a detection which must lie in the cutouts of an FR line to be on that line
FR_LINE_MIN_SHARE = 0.8


def loadFRFile(img_handle):
    """ Load the FR file which the fireball detection of the capture saved for the FF file being detected on.

    Arguments:
        img_handle: [FrameInterface instance] Input of the detection.

    Return:
        [fr_struct] The FR file, or None if the input is not an FF file, or it has no readable FR file.
    """

    if img_handle.input_type != 'ff':
        return None

    ff_name = img_handle.name()
    fr_name = 'FR_' + ff_name[3:].rsplit('.', 1)[0] + '.bin'
    if not os.path.isfile(os.path.join(img_handle.dir_path, fr_name)):
        return None

    try:
        return FRbin.read(img_handle.dir_path, fr_name)

    except Exception as e:
        log.warning('The FR file {:s} could not be read: {:s}'.format(fr_name, repr(e)))
        return None


def frLineOf(centroids, fr):
    """ Find the FR line which holds a detection: the fireball detection of the capture followed the object
        with its cutouts, and the centroids of the detection lie in them.

    Arguments:
        centroids: [ndarray] Centroids of the detection, all columns (frame, sequence number, X, Y, ...). The
            sequence number is the frame in the FF file.
        fr: [fr_struct] The FR file of the FF file, or None.

    Return:
        [int] Index of the line in the FR file which holds at least FR_LINE_MIN_SHARE of the centroids at
            their frames, or None.
    """

    if fr is None:
        return None

    for line in range(fr.lines):

        cutouts = {int(t): (yc, xc, size) for t, yc, xc, size in zip(fr.t[line], fr.yc[line], fr.xc[line],
            fr.size[line])}

        inside = 0
        for row in centroids:
            cutout = cutouts.get(int(row[1]))
            if cutout is None:
                continue

            # The cutout starts half its size before its centre (see RMS.Formats.FrameInterface)
            yc, xc, size = cutout
            if (0 <= row[2] - (xc - size//2) < size) and (0 <= row[3] - (yc - size//2) < size):
                inside += 1

        if inside >= FR_LINE_MIN_SHARE*len(centroids):
            return line

    return None


def ffThresholdConnected(img_thres, maxframe, half_window, frame, x1, y1, x2, y2):
    """ Fraction of the segment between two points which passes the threshold of the FF file, in the pixels
        which peaked within half_window frames of the given frame (as the threshold of a time window of the
        line search). A segment inside one extended object is lit along its whole length, a segment between
        two separate objects is not. From windowThresholdConnected of the video-detection branch.

    Arguments:
        img_thres: [ndarray] Thresholded FF file (thresholdFF).
        maxframe: [ndarray] Frame of the maximum of every pixel.
        half_window: [float] Frames from the given frame of the pixels taken.
        frame: [float] Frame of the points.
        x1, y1, x2, y2: [float] The segment end points (image coordinates).

    Return:
        [float] Fraction of the segment above the threshold.
    """

    h, w = img_thres.shape

    # Sample the segment every half pixel, at the nearest pixels
    n = max(2, int(np.ceil(2*np.hypot(x2 - x1, y2 - y1))) + 1)
    xs = np.clip(np.round(np.linspace(x1, x2, n)).astype(int), 0, w - 1)
    ys = np.clip(np.round(np.linspace(y1, y2, n)).astype(int), 0, h - 1)

    lit = (img_thres[ys, xs] > 0) & (np.abs(maxframe[ys, xs].astype(np.float64) - frame) <= half_window)

    return np.mean(lit)


def sameExtendedObject(centroids1, centroids2, connected):
    """ Check if two detections in the same frames are one extended object found around different lines (the
        halo or the train of a bright meteor): the image is above the threshold all the way between their
        centroids in most of the shared frames (at least 90% of the segment in 80% of up to 5 sampled frames,
        as removeDuplicateDetections of the video-detection branch).

    Arguments:
        centroids1: [ndarray] Centroids of the first detection, all columns (frame, sequence number, X, Y, ...).
        centroids2: [ndarray] Centroids of the second detection, the same way.
        connected: [function] connected(frame, x1, y1, x2, y2) gives the fraction of the segment between two
            points which is above the threshold.

    Return:
        [bool] True if they are one object.
    """

    _, idx1, idx2 = np.intersect1d(np.round(centroids1[:, 0], 1), np.round(centroids2[:, 0], 1),
        return_indices=True)
    if len(idx1) < 0.5*min(len(centroids1), len(centroids2)):
        return False

    samples = np.unique(np.linspace(0, len(idx1) - 1, 5).astype(int))
    lit = [connected(centroids1[idx1[k], 0], centroids1[idx1[k], 2], centroids1[idx1[k], 3],
        centroids2[idx2[k], 2], centroids2[idx2[k], 3]) >= 0.9 for k in samples]

    return np.mean(lit) >= 0.8


def apartInSameFrames(centroids1, centroids2, max_distance):
    """ Check if two detections are in different places at the same time: in the frames both cover, the
        centroids of the shorter one lie more than max_distance px (median) from the position of the longer
        one at the same time. The position is interpolated at the frame of every centroid, as the frames of
        two objects in different rows differ by the rolling shutter correction.

    Arguments:
        centroids1: [ndarray] Centroids of the first detection, all columns (frame, sequence number, X, Y,
            ...), sorted by frame.
        centroids2: [ndarray] Centroids of the second detection, the same way.
        max_distance: [float] Largest median distance of one object (px).

    Return:
        [bool] True if they are apart in at least 2 shared frames.
    """

    if len(centroids1) < len(centroids2):
        centroids1, centroids2 = centroids2, centroids1

    shared = centroids2[(centroids2[:, 0] >= centroids1[0, 0] - 0.5) & (centroids2[:, 0] <= centroids1[-1, 0] + 0.5)]
    if len(shared) < 2:
        return False

    x = np.interp(shared[:, 0], centroids1[:, 0], centroids1[:, 2])
    y = np.interp(shared[:, 0], centroids1[:, 0], centroids1[:, 3])

    return np.median(np.hypot(shared[:, 2] - x, shared[:, 3] - y)) > max_distance


def sameEvent(centroids1, centroids2, config, fr_lines=(None, None), connected=None):
    """ Check if two detections in one image are pieces of one moving object: a bright meteor found as two
        or three lines, or a plane broken up by its blinking lights.

        The pieces must be close in time (overlapping, or apart by at most merge_det_max_gap frames) and lie
        on one track: the motion of the longer piece, fitted to its 10 centroids nearest in time to the
        shorter one (so a fireball may slow down along it), must reach 90% of the centroids of the shorter one
        within merge_det_max_distance pixels, plus a tenth of the motion over the frames it is carried over
        (twice the distance for pieces in the same frames, duplicates around different lines of one bright
        object). Two meteors at the same
        time are in different places, and a second meteor on the same line at another speed is not where the
        first one would be. Pieces long enough to have a direction must also move in the same direction
        (vect_angle_thresh) at a similar speed.

        If both detections lie in the cutouts of one FR line (see frLineOf), the fireball detection of the
        capture followed them as one object, and that is enough instead of the gap and the track: a bright
        meteor which flares or saturates can leave pieces too far apart or off a smooth track. The direction
        and the speed are still compared, and pieces in the same frames must be in one place (twice
        merge_det_max_distance, or inside one extended object): the cutouts of a fireball can also hold
        another meteor at the same time, whose piece is too short for its direction to count.

    Arguments:
        centroids1: [ndarray] Centroids of the first detection, all columns (frame, sequence number, X, Y,
            ...), sorted by frame.
        centroids2: [ndarray] Centroids of the second detection, the same way.
        config: [Config] Configuration object.

    Keyword arguments:
        fr_lines: [tuple] FR lines holding the two detections (see frLineOf), None for a detection in none.
            (None, None) by default.
        connected: [function] connected(frame, x1, y1, x2, y2), the fraction of the segment between two points
            above the threshold: detections in the same frames lit all the way between them are one object
            (see sameExtendedObject). None by default.

    Return:
        [bool] True if the detections are one object.
    """

    # Followed as one object by the fireball detection of the capture
    one_fr_line = (fr_lines[0] is not None) and (fr_lines[0] == fr_lines[1])

    # Frames between the end of one piece and the start of the other, negative if they overlap
    gap = max(centroids2[0, 0] - centroids1[-1, 0], centroids1[0, 0] - centroids2[-1, 0])
    if (gap > config.merge_det_max_gap) and (not one_fr_line):
        return False

    # The same direction and a similar speed, when both pieces are long enough and move enough to have one
    v1, v2 = trackVelocity(centroids1), trackVelocity(centroids2)
    speed1, speed2 = np.hypot(*v1), np.hypot(*v2)
    if (min(len(centroids1), len(centroids2)) >= MERGE_MIN_CENTROIDS_DIRECTION) \
            and (min(speed1, speed2) >= MERGE_MIN_SPEED):

        angle = np.degrees(np.arccos(np.clip(np.dot(v1, v2)/(speed1*speed2), -1, 1)))
        if angle > config.vect_angle_thresh:
            return False

        if max(speed1, speed2)/min(speed1, speed2) > MERGE_MAX_SPEED_RATIO:
            return False

    if one_fr_line:

        # Two objects at once in the cutouts, not one object in two places
        if (gap < 0) and apartInSameFrames(centroids1, centroids2, 2*config.merge_det_max_distance):
            return (connected is not None) and sameExtendedObject(centroids1, centroids2, connected)

        return True

    # The motion of the longer piece, from its centroids nearest in time to the shorter one, carried over to
    #   the frames of the shorter one. The tolerance of every centroid grows by a tenth of the motion over the
    #   frames it is carried over, from the nearest frame of the longer piece. Pieces
    #   in the same frames are duplicates found around different lines of one bright object, whose centroids
    #   can be off its track by the size of its blob, so their tolerance is doubled
    if len(centroids1) < len(centroids2):
        centroids1, centroids2 = centroids2, centroids1
        v1, v2 = v2, v1

    nearest = np.argsort(np.abs(centroids1[:, 0] - np.median(centroids2[:, 0])))[:MERGE_MIN_CENTROIDS_DIRECTION]
    near = centroids1[np.sort(nearest)]
    degree = 1 if np.ptp(near[:, 0]) > 0 else 0
    x_pred = np.polyval(np.polyfit(near[:, 0], near[:, 2], degree), centroids2[:, 0])
    y_pred = np.polyval(np.polyfit(near[:, 0], near[:, 3], degree), centroids2[:, 0])
    residuals = np.hypot(x_pred - centroids2[:, 2], y_pred - centroids2[:, 3])

    carried = np.min(np.abs(centroids2[:, 0][:, None] - centroids1[:, 0][None, :]), axis=1)
    tolerance = config.merge_det_max_distance*(2 if (gap < 0) else 1) + 0.1*np.hypot(*v1)*carried

    if np.percentile(residuals - tolerance, 90) <= 0:
        return True

    # Off the track, but in the same frames and inside one extended object
    return (connected is not None) and (gap < 0) and sameExtendedObject(centroids1, centroids2, connected)


def joinCentroids(centroids1, centroids2):
    """ Centroids of two pieces of one event as one detection, sorted by frame. Where both pieces have a
        centroid in the same frame (the same pixels found twice), the one with the larger intensity is kept.

    Arguments:
        centroids1: [ndarray] Centroids of the first piece, all columns (frame, sequence number, X, Y,
            intensity, ...).
        centroids2: [ndarray] Centroids of the second piece, the same way.

    Return:
        [ndarray] The joined centroids.
    """

    rows = np.vstack((centroids1, centroids2))
    rows = rows[np.argsort(rows[:, 0], kind='stable')]

    joined = []
    for row in rows:

        # The same frame: the rolling shutter correction moves a frame by less than this for a small
        #   difference in the row, and the half-frames of interlaced video are 0.5 apart
        if joined and (abs(row[0] - joined[-1][0]) < 0.25):
            if row[4] > joined[-1][4]:
                joined[-1] = row
            continue

        joined.append(row)

    return np.array(joined)


def mergeDetections(detections, config, nrows, ncols, binning=1, fr=None, connected=None):
    """ Merge the detections which are pieces of one event (see sameEvent).

    The detection finds lines in windows of time_window_size frames and checks every line on its own, so
    a bright meteor (whose halo, flare or train makes several lines) or a plane (whose lights blink, so it
    is found in pieces) can come out as several detections. merge3DLines joins only lines which overlap in
    frames, and nothing compared the detections after centroiding.

    Arguments:
        detections: [list] Detections as [rho_cams, theta_cams, centroids], the centroids with all columns
            (frame, sequence number, X, Y, intensity, background, SNR, saturated pixels).
        config: [Config] Configuration object.
        nrows: [int] Number of rows of the image the detection ran on.
        ncols: [int] Number of columns of the image the detection ran on.

    Keyword arguments:
        binning: [int] Binning factor of that image: the centroids are in the pixels of the unbinned
            image, the CAMS line coordinates in the binned one. 1 by default.
        fr: [fr_struct] FR file of the FF file, used if merge_det_use_fr is on (see sameEvent). None by
            default.
        connected: [function] Threshold connection between two points (see sameEvent). None by default.

    Return:
        [list] The detections, merged ones as one.
    """

    if (not config.merge_detections) or (len(detections) < 2):
        return detections

    detections = sorted(detections, key=lambda detection: detection[2][0, 0])

    # The FR line holding every detection, if any
    if not config.merge_det_use_fr:
        fr = None
    fr_lines = [frLineOf(detection[2], fr) for detection in detections]

    merged = True
    while merged:
        merged = False

        for i in range(len(detections)):
            for j in range(i + 1, len(detections)):

                if not sameEvent(detections[i][2], detections[j][2], config,
                        fr_lines=(fr_lines[i], fr_lines[j]), connected=connected):
                    continue

                logDebug('Merging the detection at frames {:.1f} - {:.1f} into the one at frames {:.1f} - '
                    '{:.1f}'.format(detections[j][2][0, 0], detections[j][2][-1, 0], detections[i][2][0, 0],
                    detections[i][2][-1, 0]))

                centroids = joinCentroids(detections[i][2], detections[j][2])

                # The CAMS line from the first to the last centroid (flipped Y axis), in the binned image
                x1, y1 = centroids[0, 2]/binning, centroids[0, 3]/binning
                x2, y2 = centroids[-1, 2]/binning, centroids[-1, 3]/binning
                rho_cams, theta_cams = getPolarLine(x1, nrows - y1, x2, nrows - y2, nrows, ncols)

                detections[i] = [rho_cams, theta_cams, centroids]
                del detections[j]

                if fr_lines[i] is None:
                    fr_lines[i] = frLineOf(centroids, fr)
                del fr_lines[j]

                merged = True
                break

            if merged:
                break

    return detections


def frCentroids(centroids, fr, img_handle, config, mask=None, flat_struct=None, dark=None, edge_filter=None):
    """ Centroids and photometry of a detection from the raw frames of the FR file, where it has them.

    An FF file keeps one value per pixel: the maximum, and the frame it was in. A pixel lit in several frames
    counts in one of them only, so a bright meteor whose blob is wider than its motion in one frame loses
    most of its light in every frame, and a saturated pixel is put in the first frame it saturated in, which
    pulls the centroid forward. The FR file has the whole frames of the cutouts. In every frame of the
    detection with a cutout holding it, the object is the group of threshold passers (k1_det, j1_det, over
    the avepixel and the stdpixel of the FF file) nearest to the centroid of the FF file or to the track of
    the detection, at most merge_det_max_distance px from it. Its centroid, intensity, background, SNR and
    saturated pixels are computed as from the FF file, on the frame calibrated (dark, flat, mask, gamma) as
    the FF file was. Frames inside the detection without a centroid, e.g. between merged pieces, are added.

    Only for 8-bit FF files (the FR frames are 8-bit) of progressive video.

    Arguments:
        centroids: [ndarray] Centroids of the detection, all columns (frame, sequence number, X, Y,
            intensity, background, SNR, saturated pixels), sorted by frame.
        fr: [fr_struct] FR file of the FF file.
        img_handle: [FrameInterface instance] Input of the detection, an FF file, calibrated.
        config: [Config] Configuration object.

    Keyword arguments:
        mask: [MaskStructure] Mask of the detection. None by default.
        flat_struct: [FlatStruct] Flat of the detection. None by default.
        dark: [ndarray] Dark of the detection. None by default.
        edge_filter: [CoordinateFilter] Filter of the centroids close to the edge or the mask. None by default.

    Return:
        [ndarray] The centroids, with the frames held by the FR file computed from it.
    """

    ff = img_handle.ff
    if (img_handle.input_type != 'ff') or (config.deinterlace_order >= 0):
        return centroids

    bit_depth = Image.effectiveBitDepth(ff.maxpixel, config.bit_depth)
    if bit_depth != 8:
        return centroids

    line = frLineOf(centroids, fr)
    if line is None:
        return centroids

    gamma_wp = 2**bit_depth - 1
    saturation_threshold_report = int(round(0.98*gamma_wp))
    nrows, ncols = ff.maxpixel.shape

    avepixel = ff.avepixel.astype(np.float32)
    stdpixel = ff.stdpixel.astype(np.float32)
    if config.gamma != 1.0:
        avepixel_gamma = Image.gammaCorrectionImage(avepixel, config.gamma, wp=gamma_wp, out_type=np.float32)
        stdpixel_gamma = Image.gammaCorrectionImage(stdpixel, config.gamma, wp=gamma_wp, out_type=np.float32)
    else:
        avepixel_gamma, stdpixel_gamma = avepixel, stdpixel
    stdpixel_gamma = np.where(stdpixel_gamma == 0, 1, stdpixel_gamma)

    # The track of the detection, to look for the object in frames without a centroid
    degree = 2 if len(centroids) >= 10 else 1
    x_track = np.polyfit(centroids[:, 1], centroids[:, 2], degree)
    y_track = np.polyfit(centroids[:, 1], centroids[:, 3], degree)

    rows = {int(row[1]): row for row in centroids}
    cutouts = {int(t): (int(yc) - int(size)//2, int(xc) - int(size)//2, frame)
        for t, yc, xc, size, frame in zip(fr.t[line], fr.yc[line], fr.xc[line], fr.size[line], fr.frames[line])}

    replaced = 0
    for i in range(int(centroids[0, 1]), int(centroids[-1, 1]) + 1):

        if i not in cutouts:
            continue

        # Where the object should be
        if i in rows:
            x_pred, y_pred = rows[i][2], rows[i][3]
        else:
            x_pred, y_pred = np.polyval(x_track, i), np.polyval(y_track, i)

        # The part of the cutout on the image
        y0, x0, cutout = cutouts[i]
        y_a, y_b = max(y0, 0), min(y0 + cutout.shape[0], nrows)
        x_a, x_b = max(x0, 0), min(x0 + cutout.shape[1], ncols)
        if (y_a >= y_b) or (x_a >= x_b):
            continue

        # The raw frame on the whole image, calibrated as the FF file was
        frame = np.zeros((nrows, ncols), np.uint8)
        frame[y_a:y_b, x_a:x_b] = cutout[y_a - y0:y_b - y0, x_a - x0:x_b - x0]
        frame_raw = frame[y_a:y_b, x_a:x_b].copy()

        if dark is not None:
            frame = Image.applyDark(frame, dark)

        if flat_struct is not None:
            frame = Image.applyFlat(frame, flat_struct)

        if mask is not None:
            frame = MaskImage.applyMask(frame, mask)

        frame = frame[y_a:y_b, x_a:x_b].astype(np.float32)
        ave = avepixel[y_a:y_b, x_a:x_b]
        std = stdpixel[y_a:y_b, x_a:x_b]

        # Threshold passers, grouped, and the group nearest to where the object should be
        passers = (frame - ave) > (config.k1_det*std + config.j1_det)
        if not passers.any():
            continue

        groups, _ = ndimage.label(passers, structure=np.ones((3, 3)))
        ys, xs = np.nonzero(passers)
        distances = np.hypot(xs + x_a - x_pred, ys + y_a - y_pred)
        nearest = np.argmin(distances)
        if distances[nearest] > config.merge_det_max_distance:
            continue

        source = groups == groups[ys[nearest], xs[nearest]]

        # Background subtracted, gamma corrected light of the object
        if config.gamma != 1.0:
            frame = Image.gammaCorrectionImage(frame, config.gamma, wp=gamma_wp, out_type=np.float32)
        signal = np.clip(frame - avepixel_gamma[y_a:y_b, x_a:x_b], 0, None)*source

        # Centroid weighted as on the FF file, by the signal over the standard deviation
        weights = signal/stdpixel_gamma[y_a:y_b, x_a:x_b]
        weights_sum = np.sum(weights)
        if weights_sum == 0:
            continue

        source_ys, source_xs = np.mgrid[y_a:y_b, x_a:x_b]
        x_centroid = float(np.sum(weights*source_xs)/weights_sum)
        y_centroid = float(np.sum(weights*source_ys)/weights_sum)

        if edge_filter is not None:
            _, valid = edge_filter.filterCoordinates(np.array([[x_centroid, y_centroid]]))
            if not valid[0]:
                continue

        intensity = int(np.sum(signal))
        background_intensity = np.median(avepixel_gamma[y_a:y_b, x_a:x_b][source])
        source_px_count = int(np.sum(source))
        snr = signalToNoise(intensity, source_px_count, background_intensity,
            np.mean(ff.stdpixel[y_a:y_b, x_a:x_b][source])) if intensity > 0 else 0
        saturated_count = int(np.sum(frame_raw[source] >= saturation_threshold_report))

        # Rolling shutter correction of the frame, at the row of the new centroid
        frame_no = i
        if config.deinterlace_order == -1:
            frame_no = RollingShutterCorrection.correctFrameTime(i, y_centroid, nrows, config,
                fps=rollingShutterFPS(img_handle, config),
                cropped=RollingShutterCorrection.croppedInput(img_handle.input_type))

        rows[i] = np.array([frame_no, i, x_centroid, y_centroid, intensity, background_intensity, snr,
            saturated_count], dtype=np.float64)
        replaced += 1

    logDebug('Centroids from the FR file: {:d} frames'.format(replaced))

    return np.array([rows[i] for i in sorted(rows)])


# Track extension on FF files: threshold in standard deviations over the avepixel (no j1_det: the end of a meteor
#   on a dark sky is lost to the fixed offset), smallest group of pixels, missed frames in a row which end it, and
#   the most frames added at either end
EXTEND_TRACK_K = 3.0
EXTEND_TRACK_MIN_PIXELS = 3
EXTEND_TRACK_MAX_MISSES = 2
EXTEND_TRACK_MAX_FRAMES = 50


def extendTrack(centroids, img_handle, config, edge_filter=None, maxpixel_raw=None):
    """ Add the frames of a detection the thresholds missed: the faint start and end of a meteor, and frames
        inside it without a centroid. Along the track of the detection, frame after frame outwards from both
        ends and in the gaps, the object is the group of pixels which peaked in that frame (maxframe) at least
        EXTEND_TRACK_K standard deviations over the avepixel, of EXTEND_TRACK_MIN_PIXELS pixels or more, nearest
        to where the track puts it and at most merge_det_max_distance px (or half the motion in one frame) from
        it. Noise rarely makes such a group: in a random 17x17 px box of an FF file, 99% hold at most one pixel
        of a given frame above 3 sigma. An end stops after EXTEND_TRACK_MAX_MISSES frames in a row without it.
        Centroid and photometry as on the FF file in detectMeteors.

        Only for FF files of progressive video.

    Arguments:
        centroids: [ndarray] Centroids of the detection, all columns (frame, sequence number, X, Y,
            intensity, background, SNR, saturated pixels), sorted by frame.
        img_handle: [FrameInterface instance] Input of the detection, an FF file, calibrated.
        config: [Config] Configuration object.

    Keyword arguments:
        edge_filter: [CoordinateFilter] Filter of the centroids close to the edge or the mask. None by default.
        maxpixel_raw: [ndarray] The maxpixel image as recorded, before the dark, the flat and the mask, for the
            saturated pixel count. None counts them on the calibrated maxpixel.

    Return:
        [ndarray] The centroids with the frames found added.
    """

    ff = img_handle.ff
    if (img_handle.input_type != 'ff') or (config.deinterlace_order >= 0) or (len(centroids) < 3):
        return centroids

    nrows, ncols = ff.maxpixel.shape
    if maxpixel_raw is None:
        maxpixel_raw = ff.maxpixel
    gamma_wp = 2**Image.effectiveBitDepth(ff.maxpixel, config.bit_depth) - 1
    saturation_threshold_report = int(round(0.98*gamma_wp))

    # The track, in sequence numbers
    degree = 2 if len(centroids) >= 10 else 1
    x_track = np.polyfit(centroids[:, 1], centroids[:, 2], degree)
    y_track = np.polyfit(centroids[:, 1], centroids[:, 3], degree)
    first, last = int(centroids[0, 1]), int(centroids[-1, 1])
    speed = np.hypot(centroids[-1, 2] - centroids[0, 2], centroids[-1, 3] - centroids[0, 3])/max(last - first, 1)
    radius = max(config.merge_det_max_distance, 0.5*speed)
    n_frames = int(getattr(ff, 'nframes', 0) or 0) or (int(ff.maxframe.max()) + 1)

    def _find(i):
        """ Centroid row of the object in frame i, None if it is not there. """

        x_pred, y_pred = np.polyval(x_track, i), np.polyval(y_track, i)
        y_a, y_b = max(int(y_pred - radius), 0), min(int(y_pred + radius) + 2, nrows)
        x_a, x_b = max(int(x_pred - radius), 0), min(int(x_pred + radius) + 2, ncols)
        if (y_a >= y_b) or (x_a >= x_b):
            return None

        maxpixel = ff.maxpixel[y_a:y_b, x_a:x_b].astype(np.float32)
        avepixel = ff.avepixel[y_a:y_b, x_a:x_b].astype(np.float32)
        stdpixel = np.maximum(ff.stdpixel[y_a:y_b, x_a:x_b].astype(np.float32), 1)
        passers = (ff.maxframe[y_a:y_b, x_a:x_b] == i) & (maxpixel - avepixel > EXTEND_TRACK_K*stdpixel)
        if np.count_nonzero(passers) < EXTEND_TRACK_MIN_PIXELS:
            return None

        groups, _ = ndimage.label(passers, structure=np.ones((3, 3)))
        ys, xs = np.nonzero(passers)
        distances = np.hypot(xs + x_a - x_pred, ys + y_a - y_pred)
        nearest = np.argmin(distances)
        if distances[nearest] > radius:
            return None

        source = groups == groups[ys[nearest], xs[nearest]]
        if np.count_nonzero(source) < EXTEND_TRACK_MIN_PIXELS:
            return None

        # Gamma corrected light over the background, and the centroid weighted by it over the deviation
        maxpixel_gamma = Image.gammaCorrectionImage(maxpixel, config.gamma, wp=gamma_wp, out_type=np.float32)
        avepixel_gamma = Image.gammaCorrectionImage(avepixel, config.gamma, wp=gamma_wp, out_type=np.float32)
        stdpixel_gamma = Image.gammaCorrectionImage(stdpixel, config.gamma, wp=gamma_wp, out_type=np.float32)
        stdpixel_gamma[stdpixel_gamma == 0] = 1
        signal = np.clip(maxpixel_gamma - avepixel_gamma, 0, None)*source
        weights = signal/stdpixel_gamma
        weights_sum = np.sum(weights)
        if weights_sum == 0:
            return None

        source_ys, source_xs = np.mgrid[y_a:y_b, x_a:x_b]
        x_centroid = float(np.sum(weights*source_xs)/weights_sum)
        y_centroid = float(np.sum(weights*source_ys)/weights_sum)

        if edge_filter is not None:
            _, valid = edge_filter.filterCoordinates(np.array([[x_centroid, y_centroid]]))
            if not valid[0]:
                return None

        intensity = int(np.sum(signal))
        background_intensity = np.median(avepixel_gamma[source])
        source_px_count = int(np.sum(source))
        snr = signalToNoise(intensity, source_px_count, background_intensity,
            np.mean(stdpixel[source])) if intensity > 0 else 0
        saturated_count = int(np.sum(maxpixel_raw[y_a:y_b, x_a:x_b][source] >= saturation_threshold_report))

        frame_no = i
        if config.deinterlace_order == -1:
            frame_no = RollingShutterCorrection.correctFrameTime(i, y_centroid, nrows, config,
                fps=rollingShutterFPS(img_handle, config),
                cropped=RollingShutterCorrection.croppedInput(img_handle.input_type))

        return np.array([frame_no, i, x_centroid, y_centroid, intensity, background_intensity, snr,
            saturated_count], dtype=np.float64)

    rows = {int(row[1]): row for row in centroids}

    # Gaps inside the detection
    for i in range(first, last + 1):
        if i not in rows:
            row = _find(i)
            if row is not None:
                rows[i] = row

    # Outwards from both ends
    for step, start in ((-1, first), (1, last)):
        misses = 0
        i = start + step
        while (0 <= i < n_frames) and (abs(i - start) <= EXTEND_TRACK_MAX_FRAMES):
            row = _find(i)
            if row is None:
                misses += 1
                if misses >= EXTEND_TRACK_MAX_MISSES:
                    break
            else:
                rows[i] = row
                misses = 0
            i += step

    added = len(rows) - len(centroids)
    logDebug('Track extension: {:d} frames added'.format(added))

    return np.array([rows[i] for i in sorted(rows)])


def checkWhiteRatio(img_thres, ff, max_white_ratio, diagnostics=None):
    """ Checks if there are too many threshold passers on an image.

    Arguments:
        img_thres: [ndarray] Thresholded image.
        ff: [FF object] FF whose planes were thresholded.
        max_white_ratio: [float] Maximum allowed ratio between threshold passers and all pixels.

    Keyword arguments:
        diagnostics: [dict] If given, the outcome of the check is recorded in it (see getLines) so the
            caller can report a night whose images were mostly skipped. None by default.

    Return:
        [bool] True if the image passed the check, False if it should be skipped.
    """

    # Compute the ratio between the number of threshold passers and all pixels
    white_ratio = float(np.count_nonzero(img_thres))/(ff.nrows*ff.ncols)

    logDebug('white ratio: {:.6f}'.format(white_ratio))

    passed = white_ratio <= max_white_ratio

    if diagnostics is not None:
        diagnostics['white_ratio_checks'] = diagnostics.get('white_ratio_checks', 0) + 1
        diagnostics['white_ratio_max'] = max(white_ratio, diagnostics.get('white_ratio_max', 0.0))

    if not passed:

        # A single skipped image is normal (bright, cloudy or twilight sky where the maxpixel runs far
        # above the average over a large area), so it is only logged at debug level. A station whose
        # images are mostly skipped is reported once for the whole night by the caller of detection,
        # from the diagnostics recorded here
        log.debug(("Too many threshold passers! White ratio is {:.4f}, which is higher than the "
            "max_white_ratio threshold: {:.4f}, skipping the image.").format(white_ratio, max_white_ratio))

        if diagnostics is not None:

            diagnostics['white_ratio_rejections'] = diagnostics.get('white_ratio_rejections', 0) + 1

            # Measure how far the maxpixel noise floor sits above the temporal noise the threshold is
            # built from. On a healthy camera the median maxpixel excess over avepixel is a few
            # stdpixel. Video paths that smooth per-pixel temporal noise (software re-encoded or some
            # IP camera streams) shrink stdpixel far below the excess, which puts the k1*stdpixel + j1
            # threshold under the noise floor on every clear image
            if 'maxpixel_excess_median' not in diagnostics:
                excess = ff.maxpixel.astype(np.float64) - ff.avepixel.astype(np.float64)
                diagnostics['maxpixel_excess_median'] = float(np.median(excess))
                diagnostics['stdpixel_median'] = float(np.median(ff.stdpixel))

    return passed




def getLines(img_handle, k1, j1, time_slide, time_window_size, max_lines, max_white_ratio, \
    mask=None, flat_struct=None, dark=None, debug=False, diagnostics=None, min_points=0):
    """ Get (rho, phi) pairs for each meteor present on the image using KHT.

    Arguments:
        img_handle: [FrameInterface instance] Object with common interface to various input formats.
        k1: [float] weight parameter for the standard deviation during thresholding
        j1: [float] absolute threshold above average during thresholding
        time_slide: [int] subdivision size of the time axis (256 will be divided into 256/time_slide parts)
        time_window_size: [int] size of the time window which will be slided over the time axis
        max_lines: [int] maximum number of lines to find by KHT
        max_white_ratio: [float] max ratio between write and all pixels after thresholding
        mask: [MaskStruct] Mask structure.
        flat_struct: [FlatStruct]  Flat frame structure.
        dark: [ndarray] Dark frame.
        debug: [bool] Show the thresholded image of every time window. False by default.
        diagnostics: [dict] If given, the white ratio checks are recorded in it: 'white_ratio_checks'
            and 'white_ratio_rejections' count the checks and the skipped images (one check per FF, or
            one per time window for other inputs), 'white_ratio_max' is the largest ratio seen, and
            'maxpixel_excess_median' and 'stdpixel_median' describe the noise floor of the first
            skipped image, and 'windows_skipped' counts the time windows skipped for having fewer
            passers than min_points. None by default.
        min_points: [int] Time windows with fewer threshold passers than this skip the morphology
            and the KHT: no line found in them could survive the 3D stage, which needs at least this
            many points from the same window's passers (config.min_pixels_det). On a quiet night 86%
            of the windows are below 9 passers, so this removes most of the per-FF detection cost.
            0 disables the early-out.


    Return:
        [list] a list of all found lines
    """

    line_results = []


    # If the input is a single FF file, threshold the image right away
    if img_handle.input_type == 'ff':

        # Threshold the FF
        img_thres = thresholdFF(img_handle.ff, k1, j1, mask=mask)

        # # Show thresholded image
        # show("thresholded ALL", img_thres)

        # Check if there are too many threshold passers, if so report that no lines were found
        if not checkWhiteRatio(img_thres, img_handle.ff, max_white_ratio, diagnostics=diagnostics):
            return line_results

        # Coordinates and frames of the threshold passers, for the per-window passer counts below
        # (the passers are few, so this is far cheaper than building each window's image first)
        if min_points > 0:
            passer_ys, passer_xs = np.nonzero(img_thres)
            passer_frames = img_handle.ff.maxframe[passer_ys, passer_xs]


    # Subdivide the image by time into overlapping parts (decreases noise when searching for meteors)
    for i in range(0, int(np.ceil(img_handle.total_frames/time_slide)) - 1):

        frame_min = i*time_slide
        frame_max = i*time_slide + time_window_size


        # If an FF file is used
        if img_handle.input_type == 'ff':

            # Skip the window if it cannot hold a detectable line (see min_points): fewer passers than
            # that, or fewer surviving the lonely-pixel removal the 3D stage applies - isolated noise
            # passers are what a threshold near the noise lets through, and they never reach it
            if min_points > 0:

                in_window = (passer_frames >= frame_min) & (passer_frames <= frame_max)
                n_window = np.count_nonzero(in_window)

                if (n_window < min_points) or ((n_window <= EARLY_OUT_MAX_PASSERS) \
                        and (countNonIsolated(passer_xs[in_window], passer_ys[in_window],
                            img_handle.ff.nrows, img_handle.ff.ncols) < min_points)):

                    if diagnostics is not None:
                        diagnostics['windows_skipped'] = diagnostics.get('windows_skipped', 0) + 1

                    continue
            
            # Select the time range of the thresholded image
            img = FFfile.selectFFFrames(img_thres, img_handle.ff, frame_min, frame_max)


        # If not, load a range of frames and threshold it
        else:

            # Load the frame chunk
            t1 = time()
            img_handle.loadChunk(first_frame=frame_min, read_nframes=(frame_max - frame_min + 1))

            logDebug('Time to load chunk of {:d} frames: {:.2f} s'.format(frame_max - frame_min + 1, time() - t1))

            # If making the synthetic FF has failed, skip it
            if not img_handle.ff.successful:
                logDebug('Skipped frame range due to failed synthetic FF generation: frames {:d} to {:d}'.format(\
                    frame_min, frame_max))
                continue

            # Print the time
            logDebug("Frame: {:d}, Time: {:s}".format(frame_min, str(img_handle.currentTime(dt_obj=True))))

            # Apply the mask, dark, flat
            img_handle = preprocessFF(img_handle, mask, flat_struct, dark)

            # Threshold the frame chunk
            img = thresholdFF(img_handle.ff, k1, j1, mask=mask)

            # Check if there are too many threshold passers, if so report that no lines were found
            if not checkWhiteRatio(img, img_handle.ff, max_white_ratio, diagnostics=diagnostics):
                continue

            # Skip the window if it cannot hold a detectable line (see min_points and the FF path)
            if min_points > 0:

                w_ys, w_xs = np.nonzero(img)

                if (len(w_xs) < min_points) or ((len(w_xs) <= EARLY_OUT_MAX_PASSERS) \
                        and (countNonIsolated(w_xs, w_ys, img.shape[0], img.shape[1]) < min_points)):

                    if diagnostics is not None:
                        diagnostics['windows_skipped'] = diagnostics.get('windows_skipped', 0) + 1

                    continue


        if debug:
            ### Show maxpixel and thresholded image

            if img_handle.input_type == 'ff':
                maxpix_img = FFfile.selectFFFrames(img_handle.ff.maxpixel, img_handle.ff, frame_min, frame_max)

            else:
                maxpix_img = img_handle.ff.maxpixel


            # Auto levels on maxpixel
            min_lvl = np.percentile(img_handle.ff.maxpixel[2:], 1)
            max_lvl = np.percentile(img_handle.ff.maxpixel[2:], 99.0)

            # Adjust levels
            maxpixel_autolevel = Image.adjustLevels(maxpix_img, min_lvl, 1.0, max_lvl)

            show2(str(frame_min) + "-" + str(frame_max) + " threshold", np.concatenate((maxpixel_autolevel, \
                img.astype(maxpix_img.dtype)*(2**(maxpix_img.itemsize*8) - 1)), axis=1))

            ###


        # # Show maxpixel of the thresholded part
        # mask = np.zeros(shape=img.shape)
        # mask[np.where(img)] = 1
        # show('thresh max', ff.maxpixel*mask)

        ### Apply morphological operations to prepare the image for KHT

        # Morphological operations:
            # 1 - clean (Remove lonely pixels)
            # 2 - bridge (Connect close pixels)
            # 3 - close (Close surrounded pixels)
            # 4 - thin (Thin all lines to 1px width)
            # 1 - Remove lonely pixels
        img = morph.morphApply(img, [1, 2, 3, 4, 1])


        if debug:
            # Show morphed image
            show(str(frame_min) + "-" + str(frame_max) + " morph", img)


        # Get image shape
        w, h = img.shape[1], img.shape[0]

        # Convert the image to feed it into the KHT (C-contiguous uint8, 0 or 255)
        img_flatten = np.ascontiguousarray((img.flatten().astype(np.int16) * 255).astype(np.uint8))

        # Predefine the line output
        lines = np.empty((max_lines, 2), np.double)

        # Call the KHT line finding
        # Parameters: cluster_min_size (px), cluster_min_deviation, delta, kernel_min_height, n_sigmas
        length = Kht.khtLineDetection(lines, img_flatten, w, h, max_lines, 9, 2, 0.1, 0.004, 1)
        
        # Cut the line array to the number of found lines
        lines = lines[:length]


        # Skip further operations if there are no lines
        frame_lines = []
        if lines.any():
            for rho, theta in lines:
                line_results.append([rho, theta, frame_min, frame_max])
                frame_lines.append([rho, theta, frame_min, frame_max])


        if debug:
            if frame_lines:
                plotLines(img_handle.ff, frame_lines)


    return line_results


def splitCentroids(centroids, max_distance, frame_gap_multiplier=3.5):
    """ Split the centroids of a line into stretches where the object was not seen: a gap in frames longer
        than frame_gap_multiplier times the median step (as filterCentroids strips at the ends), or a jump
        in position longer than max_distance per frame of the step (a fast meteor missing in one frame is
        twice as far in the next one, and is not two objects).

    Arguments:
        centroids: [list] Centroids [frame, sequence number, X, Y, ...], sorted by frame.
        max_distance: [float] Largest step in position within a stretch per frame (px).

    Keyword arguments:
        frame_gap_multiplier: [float] Largest step in frames within a stretch, in median steps. 3.5 by
            default.

    Return:
        [list] Stretches as lists of centroids, in order.
    """

    if len(centroids) < 3:
        return [centroids]

    centroids_array = np.array(centroids, dtype=np.float64)
    frame_steps = np.diff(centroids_array[:, 0])
    position_steps = np.hypot(np.diff(centroids_array[:, 2]), np.diff(centroids_array[:, 3]))
    max_frame_step = frame_gap_multiplier*max(np.median(frame_steps), 0.5)

    stretches = [[centroids[0]]]
    for centroid, frame_step, position_step in zip(centroids[1:], frame_steps, position_steps):

        if (frame_step > max_frame_step) or (position_step > max_distance*max(round(frame_step), 1)):
            stretches.append([])

        stretches[-1].append(centroid)

    return stretches


def filterCentroids(centroids, centroid_max_deviation, max_distance):
    """ Check for linearity in centroid data and reject the points which are too far off. 

    Arguments:
        centroids: [list] a list of [frame, X, Y, level] centroid coordinates
        centroid_max_deviation: [float] max deviation from the fitted line, centroids above this get rejected
        max_distance: [float] max distance between 2 ends of centroid chains which connects them
    
    Return:
        centroids: [list] a filtered list of centroids (see input centroids for details)

    """

    def _pointDistance(x1, y1, x2, y2):
        """ Distance between 2 points in 2D Cartesian coordinates.
        """

        return np.sqrt((x2-x1)**2 + (y2-y1)**2)



    def _LSQfit(y, x):
        """ Least squares fit.
        """

        A = np.vstack([x, np.ones(len(x)).astype(np.float64)]).T
        m, c = np.linalg.lstsq(A, y, rcond=-1)[0]

        return m, c



    def _connectBrokenChains(chains, max_distance, last_count=0):
        """ Connect broken chains of centroids.
        """

        filtered_chains = []
        paired_indices = []
        for i, chain1 in enumerate(chains):

            # SKip if chain already connected
            if i in paired_indices:
                continue

            # Get last point of first chain
            x1 = chain1[-1][2]
            y1 = chain1[-1][3]

            found_pair = False
            for j, chain2 in enumerate(chains[i+1:]):

                # Correct for real position in the chain
                j = j + i + 1

                # Skip if chain already connected
                if j in paired_indices:
                    continue

                # Get first point of the second chain
                x2 = chain2[0][2]
                y2 = chain2[0][3]

                # Check if chains connect
                if _pointDistance(x1, y1, x2, y2) <= max_distance:

                    # Concatenate chains
                    filtered_chains.append(chain1 + chain2)

                    paired_indices.append(i)
                    paired_indices.append(j)

                    found_pair = True

                    break

            if not found_pair:
                filtered_chains.append(chain1)

        # Iteratively connect chains until all chains are connected
        if len(filtered_chains) != last_count:
            filtered_chains = _connectBrokenChains(chains, max_distance, len(filtered_chains))

        return filtered_chains


    def _filterFrameGaps(centroids, frame_diff_multiplier=3.5):
        """ Filter centroid chains with gaps in frames. All chains with a gap of more than 2 frames will be 
            stripped at the edges. 
        """

        # Filter edge frame outliers until a stable set is achieved

        prev_len = np.inf
        while len(centroids) < prev_len:

            prev_len = len(centroids)
            frame_array = centroids[:,0]

            # Compute median frame difference
            frame_diffs = frame_array[1:] - frame_array[:-1]
            frame_diff_med = np.median(frame_diffs)
            
            mask_array = np.ones_like(frame_array)

            # If frame differences in the first half are larger than 2x the median frame difference, cull them
            for i in range(len(frame_diffs)//2):
                if frame_diffs[i] > frame_diff_multiplier*frame_diff_med:
                    mask_array[i] = 0

            # If frame differences in the last half are larger than 2x the median frame difference, cull them
            for i in range(len(frame_diffs)//2, len(frame_diffs)):
                if frame_diffs[i] > frame_diff_multiplier*frame_diff_med:
                    mask_array[i + 1] = 0

            # Filter centroids by mask
            centroids = centroids[np.where(mask_array)]

        return centroids


    # Skip centroid correction if there are not enough centroids
    if len(centroids) < 3:
        return centroids

    centroids_array = np.array(centroids).astype(np.float64)

    # Filter centroids of frame gaps
    centroids_array = _filterFrameGaps(centroids_array)

    # Skip centroid correction if there are not enough centroids
    if len(centroids) < 3:
        return centroids

        

    # Separate by individual columns of the centroid array
    frame_array = centroids_array[:,0]
    x_array = centroids_array[:,2]
    y_array = centroids_array[:,3]

    # LSQ fit by both axes
    try:
        mX, cX = _LSQfit(x_array, frame_array)
        mY, cY = _LSQfit(y_array, frame_array)
    except Exception as e:
        log.debug('Fitting centroid X and Y progressions in time failed with message:\n' + repr(e))
        log.debug(repr(traceback.format_exception(*sys.exc_info())))
        log.debug('Filtering centroids failed at fitting X and Y progressions in time, skipping filtering...')
        logDebug('x_array:', x_array)
        logDebug('y_array:', y_array)
        return centroids

    filtered_centroids = []

    # Distances between points and fitted line
    point_deviations = _pointDistance(x_array, y_array, mX*frame_array + cX, mY*frame_array + cY)

    # Calculate median deviation
    mean_deviation = np.median(point_deviations)

    # Take points with satisfactory deviation
    good_centroid_indices = np.where(np.logical_not(point_deviations > mean_deviation*centroid_max_deviation + 1))
    filtered_centroids = centroids_array[good_centroid_indices].tolist()

    # Go through all points and separate by chains of centroids (divided by max distance)
    chains = []
    chain_index = 0
    for i in range(len(filtered_centroids)-1):

        if i == 0:
            # Initialize the first chain on the first point
            chains.append([filtered_centroids[i]])

        # Current point position
        x1 = filtered_centroids[i][2]
        y1 = filtered_centroids[i][3]

        # Next point position
        x2 = filtered_centroids[i+1][2]
        y2 = filtered_centroids[i+1][3]

        # Check if the current and the next point are sufficiently close
        if _pointDistance(x1, y1, x2, y2) <= max_distance:
            chains[chain_index].append(filtered_centroids[i+1])
        else:
            # Make new chain
            chains.append([filtered_centroids[i+1]])
            chain_index += 1
            

    # Connect broken chains
    filtered_chains = _connectBrokenChains(chains, max_distance)


    # Choose the chain with the greatest length
    chain_lengths = [len(chain) for chain in filtered_chains]
    max_chain_length = max(chain_lengths)

    best_chain = filtered_chains[chain_lengths.index(max_chain_length)]


    return best_chain


def checkAngularVelocity3D(detected_line, config, correct_binning=False):
    """ Check the angular velocity of the detection, and reject those too slow or too fast to be meteors. 
        The minimum ang. velocity is 0.5 deg/s, while maximum is 35 deg/s (Peter Gural, private comm.).
    
    Arguments:
        detected_line: [list] A list which contains the 3D coordinates of the detected line.
        config: [config object] configuration object (loaded from the .config file)

    Keyword arguments:
        correct_binning: [bool] Correct the centroids for binning.
    
    Return:
        ang_vel, ang_vel_status: [float, bool]
            - ang_vel - angular velovity in deg/s
            - ang_vel_status - True if the velocity is in the meteor ang. velocity range, False otherwise

    """

    # Get coordinates of 2 points that describe the line
    x1, y1, z1 = detected_line[0]
    x2, y2, z2 = detected_line[1]

    # Correct the points for binning
    if correct_binning and (config.detection_binning_factor > 1):
        x1 *= config.detection_binning_factor
        y1 *= config.detection_binning_factor
        x2 *= config.detection_binning_factor
        y2 *= config.detection_binning_factor


    # Compute the average angular velocity in px per frame
    ang_vel = np.sqrt((x2 - x1)**2 + (y2 - y1)**2)/(z2 - z1)

    # Convert to px/sec
    ang_vel = ang_vel*config.fps

    # Convert to deg/sec
    scale = (config.fov_h/float(config.height) + config.fov_w/float(config.width))/2.0
    ang_vel = ang_vel*scale

    # Check if the meteor is in the possible angular velocity range (deg/s)
    if (ang_vel >= config.ang_vel_min and ang_vel <= config.ang_vel_max):
        return ang_vel, True

    else:
        return ang_vel, False



def checkAngularVelocity(centroids, config):
    """ Check the angular velocity of the detected centroids, and reject those too slow or too fast to be 
        meteors. The minimum ang. velocity is 0.5 deg/s, while maximum is 35 deg/s (Peter Gural, private 
        comm.).
    
    Arguments:
        centroids: [ndarray] meteor centroids from the detector
        config: [config object] configuration object (loaded from the .config file)
    
    Return:
        ang_vel, ang_vel_status: [float, bool]
            - ang_vel - angular velocity in deg/s
            - ang_vel_status - True if the velocity is in the meteor ang. velocity range, False otherwise

    """

    # Calculate the angular velocity in px/frame
    first_centroid = centroids[0]
    last_centroid = centroids[-1]
    
    frame1, _, x1, y1 = first_centroid[:4]
    frame2, _, x2, y2 = last_centroid[:4]

    # The length is divided by the number of frames of the track and not by the number of elapsed frames, which is
    #   one less. The velocity is therefore too low, by 25% for a track of 4 frames and by 10% for one of 10.
    #   This is kept on purpose: it raises the lower limit for short tracks, which rejects edges of moving clouds.
    #   With the elapsed frames, such false detections were added on real nights (see issue #1310)
    ang_vel = np.sqrt((x2 - x1)**2 + (y2 - y1)**2)/float(frame2 - frame1 + 1)

    # Convert to px/sec
    ang_vel = ang_vel*config.fps

    # Convert to deg/sec
    scale = (config.fov_h/float(config.height) + config.fov_w/float(config.width))/2.0
    ang_vel = ang_vel*scale

    # Check if the meteor is in the possible angular velocity range (deg/s)
    if (ang_vel >= config.ang_vel_min and ang_vel <= config.ang_vel_max):
        return ang_vel, True

    else:
        return ang_vel, False




def show(name, img):
    """ COnvert the given image to uint8 and show it. """

    cv2.imshow(name, img.astype(np.uint8)*255)
    cv2.moveWindow(name, 0, 0)
    cv2.waitKey(0)
    cv2.destroyWindow(name)



def show2(name, img):
    """ Show the given image. """

    cv2.imshow(name, img)
    cv2.moveWindow(name, 0, 0)
    cv2.waitKey(0)
    cv2.destroyWindow(name)



def showAutoLevels(img):

    # Auto levels
    min_lvl = np.percentile(img[2:], 1)
    max_lvl = np.percentile(img[2:], 99.0)

    # Adjust levels
    img_autolevel = Image.adjustLevels(img, min_lvl, 1.0, max_lvl)

    plt.imshow(img_autolevel, cmap='gray')
    plt.show()

    ###




def plotLines(ff, line_list):
    """ Plot lines on the image.
    """

    img = np.copy(ff.maxpixel)


    # Auto adjust levels
    min_lvl = np.percentile(img[2:], 1)
    max_lvl = np.percentile(img[2:], 99.0)

    # Adjust levels
    img = Image.adjustLevels(img, min_lvl, 1.0, max_lvl)

    hh = img.shape[0]/2.0
    hw = img.shape[1]/2.0

    # Compute the maximum level value
    max_lvl = 2**(img.itemsize*8) - 1

    for rho, theta, frame_min, frame_max in line_list:
        theta = np.deg2rad(theta)
        
        a = np.cos(theta)
        b = np.sin(theta)
        x0 = a*rho
        y0 = b*rho

        x1 = int(x0 + 1000*(-b) + hw)
        y1 = int(y0 + 1000*(a) + hh)
        x2 = int(x0 - 1000*(-b) + hw)
        y2 = int(y0 - 1000*(a) + hh)
        
        cv2.line(img, (x1, y1), (x2, y2), (max_lvl, 0, max_lvl), 1)
        
    show2("KHT", img)



def show3DCloud(ff, xs, ys, zs, detected_line=None, stripe_points=None, config=None):
    """ Shows 3D point cloud of stripe points.
    """

    if detected_line is None:
        detected_line = []

    logDebug('points: ', len(xs))

    # Plot points in 3D
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')

    ax.scatter(xs, ys, zs)

    if detected_line and len(stripe_points):

        xs = [detected_line[0][1], detected_line[1][1]]
        ys = [detected_line[0][0], detected_line[1][0]]
        zs = [detected_line[0][2], detected_line[1][2]]
        ax.plot(ys, xs, zs, c = 'r')

        x1, x2 = ys
        y1, y2 = xs
        z1, z2 = zs

        detected_points = getAllPoints(stripe_points, x1, y1, z1, x2, y2, z2, config, 
            fireball_detection=False)

        if detected_points.any():

            detected_points = np.array(detected_points)

            xs = detected_points[:,0]
            ys = detected_points[:,1]
            zs = detected_points[:,2]

            ax.scatter(xs, ys, zs, c = 'r', s = 40)

    # Set limits
    plt.xlim((0, ff.ncols))
    plt.ylim((0, ff.nrows))
    ax.set_zlim((0, 255))

    plt.show()

    plt.clf()
    plt.close()



def preprocessFF(img_handle, mask, flat_struct, dark):
    """ Apply the mask, dark and flat to FF file in img_handle. """


    if not img_handle.ff.calibrated:

        # Apply the dark frame to maxpixel and avepixel    
        if dark is not None:
            img_handle.ff.maxpixel = Image.applyDark(img_handle.ff.maxpixel, dark)
            img_handle.ff.avepixel = Image.applyDark(img_handle.ff.avepixel, dark)


        # Apply the flat to maxpixel and avepixel
        if flat_struct is not None:

            img_handle.ff.maxpixel = Image.applyFlat(img_handle.ff.maxpixel, flat_struct)
            img_handle.ff.avepixel = Image.applyFlat(img_handle.ff.avepixel, flat_struct)


        # Mask the FF file
        img_handle.ff = MaskImage.applyMask(img_handle.ff, mask, ff_flag=True)

        # Set the FF calibration status to True
        img_handle.ff.calibrated = True


    return img_handle



def thresholdAndCorrectGammaFF(img_handle, config, mask):
    """ Prepare the FF for centroid extraction by performing gamma correction. """

    # Threshold the FF
    img_thres = thresholdFF(img_handle.ff, config.k1_det, config.j1_det)


    # Gamma correct image files (white point scaled to the bit depth of the image data, which may be lower
    #   than the configured one, e.g. 8-bit FF files from live capture)
    gamma_wp = 2**Image.effectiveBitDepth(img_handle.ff.maxpixel, config.bit_depth) - 1
    maxpixel_gamma_corr = Image.gammaCorrectionImage(img_handle.ff.maxpixel, config.gamma, wp=gamma_wp,
                                                     out_type=np.float32)
    avepixel_gamma_corr = Image.gammaCorrectionImage(img_handle.ff.avepixel, config.gamma, wp=gamma_wp,
                                                     out_type=np.float32)
    stdpixel_gamma_corr = Image.gammaCorrectionImage(img_handle.ff.stdpixel, config.gamma, wp=gamma_wp,
                                                     out_type=np.float32)

    # Make sure there are no zeros in standard deviation
    stdpixel_gamma_corr[stdpixel_gamma_corr == 0] = 1

    # Calculate weights for centroiding (apply gamma correction on both images)
    max_avg_corrected = maxpixel_gamma_corr - avepixel_gamma_corr
    flattened_weights = (max_avg_corrected).astype(np.float32)/stdpixel_gamma_corr


    # At the end, a check that the detection has a surface brightness above the background will be performed.
    # The assumption here is that the peak of the meteor should have the intensity which is at least
    # that of a patch of 4x4 pixels that are of the mean background brightness
    min_patch_intensity = 4*4*(np.mean(maxpixel_gamma_corr - avepixel_gamma_corr) \
        + config.k1_det*np.mean(stdpixel_gamma_corr) + config.j1)

    # Apply a special minimum path intensity multiplier
    min_patch_intensity *= config.min_patch_intensity_multiplier

    # Correct the minimum patch intensity if the image was binned with the 'avg' method
    if (img_handle != 'ff') and (config.detection_binning_method == 'avg'):
        min_patch_intensity *= config.detection_binning_factor**2


    return img_thres, max_avg_corrected, flattened_weights, min_patch_intensity



def extendFrameRange(frame_min, frame_max, frame_extension, total_frames):
    """ Extend the frame range of a detected line on both sides and cap it to the frames that exist.

    Arguments:
        frame_min: [int] First frame of the line.
        frame_max: [int] Last frame of the line.
        frame_extension: [int] Number of frames to add on each side.
        total_frames: [int] Total number of frames in the input.

    Return:
        (frame_min, frame_max): [tuple of ints] Extended frame range.
    """

    # Work with plain ints, as under NumPy 2 an unsigned NumPy scalar keeps its type and wraps around below
    #   zero instead of going negative (e.g. uint16 1 - 3 -> 65534, which the cap below wouldn't catch)
    frame_min = int(frame_min) - int(frame_extension)
    frame_max = int(frame_max) + int(frame_extension)

    # Cap the range to the first and the last frame
    frame_min = max(frame_min, 0)
    frame_max = min(frame_max, int(total_frames) - 1)

    return frame_min, frame_max




def detectMeteors(img_handle, config, flat_struct=None, dark=None, mask=None, asgard=False, debug=False, \
    diagnostics=None, window_early_out=True):
    """ Detect meteors on the given image. Here are the steps in the detection:
            - input image (FF bin format file) is thresholded (converted to black and white)
            - several morphological operations are applied to clean the image
            - image is then broken into several image "windows" (these "windows" are reconstructed from the input FF file, given
              an input frame range (e.g. 64-128) which helps reduce the noise further)
            - on each "window" the Kernel-based Hough transform is performed to find any lines on the image
            - similar lines are joined
            - stripe around the lines is extracted
            - 3D line finding (third dimension is time) is applied to check if the line propagates in time
            - centroiding is performed, which calculates the position and intensity of meteor on each frame
    
    Arguments:
        img_handle: [FrameInterface instance] Object which has a common interface to various input files.
        config: [config object] configuration object (loaded from the .config file)

    Keyword arguments:
        flat_struct: [Flat struct] Structure containing the flat field. None by default.
        dark: [ndarray] Dark frame. None by default.
        mask: [ndarray] Mask image. None by default.
        asgard: [bool] If True, the vid file sequence number will be added in with the frame. False by 
            default, in which case only the frame number will be in the centroids.
        debug: [bool] If True, graphs for testing the detection settings will be shown. False by default.
        diagnostics: [dict] If given, the white ratio checks are recorded in it (see getLines). None by
            default.
        window_early_out: [bool] Skip the time windows that hold fewer threshold passers than
            config.min_pixels_det (see getLines). True by default; False reproduces the exhaustive
            behaviour, for equivalence checks.
    
    Return:
        meteor_detections: [list] a list of detected meteors, with these elements:
            - rho: [float] meteor line distance from image center (polar coordinates, in pixels)
            - theta: [float] meteor line angle from image center (polar coordinates, in degrees)
            - centroids: [list] [frame, X, Y, level] list of meteor points
    """


    t1 = time()
    t_all = time()


    # Set up an object for filtering centroids too close to the edge or the mask
    edge_filter = CoordinateFilter((config.height, config.width), mask, config.detection_border)

    # Bin the mask, dark and flat, only when not running on FF files
    if (img_handle.input_type != 'ff') and (config.detection_binning_factor > 1):

        # Bin the calibration images
        mask, dark, flat_struct = binImageCalibration(config, mask, dark, flat_struct)


    # Do all image processing on single FF file, if given
    # Otherwise, the image processing will be done on every frame chunk that is extracted
    if img_handle.input_type == 'ff':

        # If the FF file could not be loaded, skip it
        if img_handle.ff is None:
            logDebug("FF file could not be loaded, skipping it...")
            return []

        # Save the maxpixel image as recorded, before the dark, the flat and the mask are applied to it,
        #   for the saturated pixel count of the centroids (the mask is applied to the maxpixel in place)
        ff_maxpixel_raw = np.copy(img_handle.ff.maxpixel)

        # Apply mask and flat to FF
        img_handle = preprocessFF(img_handle, mask, flat_struct, dark)


    # Get lines on the image
    line_list = getLines(img_handle, config.k1_det, config.j1_det, config.time_slide, config.time_window_size,
        config.max_lines_det, config.max_white_ratio, mask=mask, \
        flat_struct=flat_struct, dark=dark, debug=debug, diagnostics=diagnostics,
        min_points=(config.min_pixels_det if window_early_out else 0))

    # logDebug('List of lines:', line_list)


    # Init meteor list
    meteor_detections = []

    # Only if there are some lines in the image
    if len(line_list):

        # Join similar lines
        line_list = mergeLines(line_list, config.line_min_dist, img_handle.ff.ncols, img_handle.ff.nrows)

        logDebug('Time for finding lines:', time() - t1)

        logDebug('Number of KHT lines: ', len(line_list))

        # # Plot lines
        # plotLines(img_handle.ff, line_list)


        filtered_lines = []

        # Analyze stripes of each line
        # This step makes sure that there is a linear propagation of the detections in time
        for line in line_list:

            rho, theta, frame_min, frame_max = line

            logDebug('\n--------------------------------')
            logDebug('    rho,  theta, frame_min, frame_max')
            logDebug("{:7.2f}, {:6.2f}, {:9d}, {:9d}".format(rho, theta, frame_min, frame_max))


            # If FF files are not used as input, reconstruct it
            if img_handle.input_type != 'ff':

                # Compute the FF for this chunk
                t1 = time()
                img_handle.loadChunk(first_frame=frame_min, read_nframes=(frame_max - frame_min + 1))

                logDebug('Time to load chunk of {:d} frames: {:.2f} s'.format(frame_max - frame_min + 1, time() - t1))

                # Apply mask and flat to FF
                img_handle = preprocessFF(img_handle, mask, flat_struct, dark)

                # ### PLOT CHUNK
                # img = img_handle.ff.maxpixel - img_handle.ff.avepixel

                # # Auto adjust levels
                # min_lvl = np.percentile(img[2:], 1)
                # max_lvl = np.percentile(img[2:], 99.0)

                # # Adjust levels
                # img = Image.adjustLevels(img, min_lvl, 1.0, max_lvl)

                # # Show the image chunk, average subtracted
                # plt.imshow(img, cmap='gray')
                # plt.show()
                # ### ###

                logDebug('Checking temporal propagation at frames {:d} - {:d} and time: {:s}'.format(
                    frame_min, frame_max, img_handle.name())
                    )
                

            # Extract (x, y, frame) of thresholded frames, i.e. pixel and frame locations of threshold passers
            t1 = time()
            xs, ys, zs = getThresholdedStripe3DPoints(config, img_handle, frame_min, frame_max, rho, theta, \
                mask, flat_struct, dark, debug=VERBOSE_DEBUG)
            
            logDebug('Time for thresholding and stripe extraction: {:.3f}'.format(time() - t1))

            # Limit the number of points to search if too large
            if len(zs) > config.max_points_det:

                # Extract weights of each point
                maxpix_elements = img_handle.ff.maxpixel[ys,xs].astype(np.float64)
                weights = maxpix_elements/np.sum(maxpix_elements)

                # Random sample the point, sampling is weighted by pixel intensity.
                # Use a fixed-seed local generator so reprocessing the same data is
                # reproducible (the global RNG is unseeded; this matches the seeded-RNG
                # convention used elsewhere in RMS, e.g. ApplyRecalibrate).
                rng = np.random.default_rng(0)
                indices = rng.choice(len(zs), config.max_points_det, replace=False, p=weights)
                ys = ys[indices]
                xs = xs[indices]
                zs = zs[indices]

            # Make an array to feed into the grouping algorithm
            stripe_points = np.vstack((xs, ys, zs))
            stripe_points = np.swapaxes(stripe_points, 0, 1)
            
            # Sort stripe points by frame
            stripe_points = stripe_points[stripe_points[:,2].argsort()]

            t1 = time()

            logDebug('finding lines...')

            # Find a single line in the point cloud
            detected_line = find3DLines(stripe_points, time(), config, fireball_detection=False)

            logDebug('time for GROUPING: {:.3f}'.format(time() - t1))

            # Extract the first and only line if any
            if detected_line:
                detected_line = detected_line[0]

                # logDebug(detected_line)
                

                # Check the detection if it has the proper angular velocity (correct for binning if not 
                #   using FF files as input)
                ang_vel, ang_vel_status = checkAngularVelocity3D(detected_line, config, 
                    correct_binning=(img_handle.input_type != 'ff'))

                if not ang_vel_status:
                    logDebug(detected_line)
                    logDebug('Rejected at initial stage due to the angular velocity: {:.2f} deg/s'.format(ang_vel))
                    continue

                # # Show 3D cloud
                # show3DCloud(img_handle.ff, xs, ys, zs, detected_line, stripe_points, config)

                # Add the line to the results list
                filtered_lines.append(detected_line)

            else:
                logDebug('No temporal propagation found!')


        # Merge similar lines in 3D, only lines which both lie in the stripe the merged line is centroided in
        #   (stripe_width_factor 1.5 below, half of the stripe on each side of the line)
        filtered_lines = merge3DLines(filtered_lines, config.vect_angle_thresh,
            max_distance=1.5*config.stripe_width/2)

        # logDebug('after filtering:')
        # logDebug(filtered_lines)


        # If the input is a single FF file, threshold the image right away and do gamma correction
        if img_handle.input_type == 'ff':

            img_thres, max_avg_corrected, flattened_weights, \
                min_patch_intensity = thresholdAndCorrectGammaFF(img_handle, config, mask)


        # Go through all detected and filtered lines and compute centroids
        for detected_line in filtered_lines:

            # Get frame range
            frame_min = detected_line[4]
            frame_max = detected_line[5]

            # Check if the line covers a minimum frame range
            if (abs(frame_max - frame_min) + 1 < config.line_minimum_frame_range_det):
                continue

            # Extend the frame range for several frames, just to be sure to catch all parts of the meteor
            frame_min, frame_max = extendFrameRange(frame_min, frame_max, config.frame_extension,
                img_handle.total_frames)

            logDebug(detected_line)

            # Get coordinates of 2 points that describe the line
            x1, y1, z1 = detected_line[0]
            x2, y2, z2 = detected_line[1]

            # Convert Cartesian line coordinates to polar
            rho, theta = getPolarLine(x1, y1, x2, y2, img_handle.ff.nrows, img_handle.ff.ncols)

            # Skip the line if rho could not be computed
            if np.isnan(rho):
                continue

            # Convert Cartesian line coordinate to CAMS compatible polar coordinates (flipped Y axis)
            rho_cams, theta_cams = getPolarLine(x1, img_handle.ff.nrows - y1, x2, img_handle.ff.nrows - y2, \
                img_handle.ff.nrows, img_handle.ff.ncols)


            # logDebug('converted rho, theta')
            # logDebug(rho, theta)

            # If other input types are given, load the frames and preprocess them
            if img_handle.input_type != 'ff':
                
                # Compute the FF for this chunk
                img_handle.loadChunk(first_frame=frame_min, read_nframes=(frame_max - frame_min + 1))

                # Preprocess image for this chunk
                img_handle = preprocessFF(img_handle, mask, flat_struct, dark)

                img_thres, max_avg_corrected, flattened_weights, \
                    min_patch_intensity = thresholdAndCorrectGammaFF(img_handle, config, mask)

                logDebug('Centroiding frames {:d} - {:d} and time: {:s}'.format(frame_min, frame_max,
                    img_handle.name()))
                


            # Extract (x, y, frame) of thresholded frames, i.e. pixel and frame locations of threshold passers
            t1 = time()
            xs, ys, zs = getThresholdedStripe3DPoints(config, img_handle, frame_min, frame_max, rho, theta, \
                mask, flat_struct, dark, stripe_width_factor=1.5, centroiding=True, \
                point1=detected_line[0], point2=detected_line[1], debug=False)
            logDebug('Time for thresholding and stripe extraction: {:.3f}'.format(time() - t1))


            # Make an array to feed into the centroiding algorithm
            stripe_points = np.vstack((xs, ys, zs))
            stripe_points = np.swapaxes(stripe_points, 0, 1)
            
            # Sort stripe points by frame
            stripe_points = stripe_points[stripe_points[:,2].argsort()]

            # # Show 3D cloud
            # show3DCloud(img_handle.ff, xs, ys, zs, detected_line, stripe_points, config)

            # Get the points of the line, one stretch after another: the points are grouped along the line
            #   and a gap (gap_threshold_det) ends a stretch, so the first stretch was all that was kept of a line
            #   with gaps, e.g. a plane whose lights blink or two meteors one after the other on one line. The
            #   stretches become detections of their own, and mergeDetections joins those of one object
            line_segments = []
            remaining_points = stripe_points
            for _ in range(LINE_MAX_STRETCHES):

                line_points = getAllPoints(remaining_points, x1, y1, z1, x2, y2, z2, config,
                    fireball_detection=False)
                if not line_points.any():
                    break

                line_segments.append(line_points)

                # The rest of the points, for the next stretch
                on_line = set(map(tuple, np.asarray(line_points, dtype=np.int64)))
                remaining_points = remaining_points[np.array([tuple(point) not in on_line
                    for point in np.asarray(remaining_points, dtype=np.int64)], dtype=bool)]
                if len(remaining_points) < config.min_pixels_det:
                    break

            # Skip if no points were returned
            if not line_segments:
                logDebug('No line found in line refinement...')
                continue

            for line_points in line_segments:

                # Skip if the points cover too small a frame range
                frame_range = abs(np.max(line_points[:,2]) - np.min(line_points[:,2])) + 1
                if frame_range < config.line_minimum_frame_range_det:
                    logDebug('Too small frame range! {:d} < {:d}'.format(frame_range, \
                        config.line_minimum_frame_range_det))
                    continue
            
            
                avepixel_img = img_handle.ff.avepixel

                # Get the bit depth of the image data, which may be lower than the configured one (e.g. 8-bit FF
                #   files from live capture), and scale the gamma white point and saturation level to it
                bit_depth = Image.effectiveBitDepth(img_handle.ff.maxpixel, config.bit_depth)
                gamma_wp = 2**bit_depth - 1

                # Threshold for the reported numbers of saturated pixels (98% of the dynamic range)
                saturation_threshold_report = int(round(0.98*gamma_wp))
            
                # Apply the gamma correction to the average pixel image if needed
                if config.gamma != 1.0:
                    avepixel_img = Image.gammaCorrectionImage(avepixel_img, config.gamma,
                        wp=gamma_wp, out_type=np.float32)

                # Calculate centroids
                centroids = []
                for i in range(frame_min, frame_max + 1):

                    t_centroid = time()
                
                    # Select pixel indicies belonging to a given frame
                    frame_pixels_inds = np.where(line_points[:,2] == i)
                
                    # Get pixel positions in a given frame (pixels belonging to a found line)
                    frame_pixels = line_points[frame_pixels_inds].astype(np.int64)

                    # Get pixel positions in a given frame (pixels belonging to the whole stripe)
                    frame_pixels_stripe = stripe_points[np.where(stripe_points[:,2] == i)].astype(np.int64)

                    # Skip if there are no pixels in the frame
                    if not len(frame_pixels):
                        continue

                    # Dilate the coordinates to encompass more pixels for photometry and centroiding
                    # Only for non-FF files
                    if img_handle.input_type != 'ff':

                        frame_pixels_stripe = dilateCoordinates(
                            frame_pixels_stripe, config.height, config.width, width=config.centroid_dilation
                            )

                    # Calculate centroids by half-frame
                    for half_frame in range(2):

                        # Apply deinterlacing if it is present in the video
                        if config.deinterlace_order >= 0:

                            # Deinterlace by fields (line lixels)
                            half_frame_pixels = frame_pixels[frame_pixels[:,1]%2 == (config.deinterlace_order 
                                + half_frame)%2]

                            # Deinterlace by fields (stripe pixels)
                            half_frame_pixels_stripe = frame_pixels_stripe[frame_pixels_stripe[:,1] % 2 == (config.deinterlace_order 
                                + half_frame)%2]


                            # Skip if there are no pixels in the half-frame
                            if not len(half_frame_pixels):
                                continue

                            # Calculate half-frame value
                            frame_no = i + half_frame*0.5


                        # No deinterlacing
                        else:

                            # Skip the second half frame
                            if half_frame == 1:
                                continue

                            half_frame_pixels = frame_pixels
                            half_frame_pixels_stripe = frame_pixels_stripe
                            frame_no = i


                        # Get maxpixel-avepixel values of given pixel indices (this will be used as weights)
                        max_weights = flattened_weights[half_frame_pixels[:,1], half_frame_pixels[:,0]]

                        # Compute the sum of the weights on the given frame
                        max_weights_sum = np.sum(max_weights)

                        # If the sum of the weights is zero, skip the frame
                        if max_weights_sum == 0:
                            continue

                        # Calculate weighted centroids
                        x_weighted = half_frame_pixels[:,0]*np.transpose(max_weights)
                        x_centroid = np.sum(x_weighted.astype(np.float64))/float(max_weights_sum)

                        y_weighted = half_frame_pixels[:,1]*np.transpose(max_weights)
                        y_centroid = np.sum(y_weighted.astype(np.float64))/float(max_weights_sum)


                        # Correct the rolling shutter effect: the row of the centroid is read later than the top row,
                        #   by its share of the readout time of the sensor (see RMS.Routines.RollingShutterCorrection)
                        if config.deinterlace_order == -1:

                            # Compute the corrected frame time, with the row and the height of the image before the
                            #   binning (the crop of the capture is in the rows of the unbinned image, and only the
                            #   inputs from the RMS capture are cropped)
                            bin_factor = config.detection_binning_factor if (img_handle.input_type != 'ff') else 1
                            frame_no = RollingShutterCorrection.correctFrameTime(frame_no, y_centroid*bin_factor,
                                img_handle.ff.maxpixel.shape[0]*bin_factor, config,
                                fps=rollingShutterFPS(img_handle, config),
                                cropped=RollingShutterCorrection.croppedInput(img_handle.input_type))


                        # Get current frame if video or images are used as input
                        if img_handle.input_type != 'ff':

                            ### Extract intensity from frame ###

                            # Load the frame
                            img_handle.setFrame(int(frame_no))
                            fr_img = img_handle.loadFrame()

                            # Save a raw copy on which saturation will be checked
                            fr_img_raw = np.copy(fr_img)

                            # Get the frame sequence number (frame number since the beginning of the recording)
                            seq_num = img_handle.getSequenceNumber()

                            # Apply dark frame
                            if dark is not None:
                                fr_img = Image.applyDark(fr_img, dark)


                            # Apply the flat to frame
                            if flat_struct is not None:
                                fr_img = Image.applyFlat(fr_img, flat_struct)


                            # Mask the image
                            if mask is not None:
                                fr_img = MaskImage.applyMask(fr_img, mask)

                            # Apply gamma correction
                            if config.gamma != 1.0:
                                fr_img = Image.gammaCorrectionImage(fr_img, config.gamma,
                                    wp=gamma_wp, out_type=np.float32)

                            # Subtract average
                            max_avg_corrected = Image.applyDark(fr_img, avepixel_img)

                        else:

                            # If the FF file is used, set the sequence number to the current frame number
                            seq_num = i

                            # Check the saturation on the maxpixel image as recorded, the thresholded image
                            #   only holds 0 and 1
                            fr_img_raw = ff_maxpixel_raw


                        # Calculate intensity as the sum of threshold passer pixels on the stripe
                        intensity_values = max_avg_corrected[half_frame_pixels_stripe[:,1], 
                                half_frame_pixels_stripe[:,0]]

                        intensity = int(np.sum(intensity_values))


                        # Calculate the background intensity as the media of the pixel values on the avepixel
                        #   in the same area as the meteor
                        background_intensity = np.median(avepixel_img[half_frame_pixels_stripe[:,1], 
                                half_frame_pixels_stripe[:,0]])
                    
                    
                        #### Compute the signal-to-noise ratio

                        if intensity > 0:

                            # Count the number of threshold passer pixels in the stripe
                            source_px_count = np.sum(intensity_values > 0)

                            # Compute the standard deviation of the background
                            background_std = np.mean(img_handle.ff.stdpixel[half_frame_pixels_stripe[:,1],
                                half_frame_pixels_stripe[:,0]])

                            # Compute the SNR
                            snr = signalToNoise(intensity, source_px_count, background_intensity, background_std)

                        else:
                            snr = 0

                        ###


                        # Count the number of saturated pixels (on original, non-gamma corrected image)
                        saturated_count = np.sum(
                            fr_img_raw[half_frame_pixels_stripe[:,1], half_frame_pixels_stripe[:,0]]
                                >= saturation_threshold_report
                            )


                        # Rescale the centroid position and intensity back to the pre-binned size
                        if (img_handle.input_type != 'ff') and (config.detection_binning_factor > 1):
                            x_centroid *= config.detection_binning_factor
                            y_centroid *= config.detection_binning_factor

                            # Rescale the intensity only if the binning method was 'average'
                            if config.detection_binning_method == 'avg':
                                intensity *= config.detection_binning_factor**2

                        logDebug("centroid: fr {:>12.3f}, x {:>7.2f}, y {:>7.2f}, intens {:d}, runtime: {:.6f} s".format(frame_no, \
                            x_centroid, y_centroid, intensity, time() - t_centroid))

                        # Add computed centroid to the centroid list
                        centroids.append([
                            frame_no, seq_num, 
                            x_centroid, y_centroid, 
                            intensity, background_intensity, snr, saturated_count
                            ])


                # Split the centroids where the object was not seen (a gap in frames or a jump in position), and
                #   check every stretch on its own. filterCentroids keeps one chain of centroids, so the object after
                #   a gap was lost: a plane whose lights blink, or a second meteor on the same line
                for centroids in splitCentroids(centroids, config.centroids_max_distance):


                    # Filter centroids (confirm propagation)
                    centroids = filterCentroids(centroids, config.centroids_max_deviation, 
                        config.centroids_max_distance)

                    # Convert to numpy array for easy slicing
                    centroids = np.array(centroids)


                    logDebug('Filtering centroids close to the edge or the mask...')

                    # Extract x and y coordinates
                    centroid_xy = centroids[:, 2:4]

                    # Filter out centroids that are too close to the edge or the mask
                    _, valid_flags = edge_filter.filterCoordinates(centroid_xy)
                    centroids = centroids[valid_flags]

                    # Reject the solution if there are too few centroids
                    if len(centroids) < config.line_minimum_frame_range_det:
                        logDebug('Rejected due to too few frames!')
                        continue

                    # Check that the detection has a surface brightness above the background
                    # The assumption here is that the peak of the meteor should have the intensity which is at least
                    # that of a patch of 4x4 pixels that are of the mean background brightness
                    if np.max(centroids[:, 4]) < min_patch_intensity:
                        logDebug('Rejected due to too low max patch intensity:', np.max(centroids[:, 4]), ' < ', \
                            min_patch_intensity)
                        continue


                    # Check the detection if it has the proper angular velocity
                    ang_vel, ang_vel_status = checkAngularVelocity(centroids, config)
                    if not ang_vel_status:
                        logDebug('Rejected due to the angular velocity: {:.2f} deg/s'.format(ang_vel))
                        continue


                    # Append the result to the meteor detections
                    meteor_detections.append([rho_cams, theta_cams, centroids])


                    logDebug('Running time:', time() - t_all)


            
            # # Plot centroids to image
            # fig, (ax1, ax2) = plt.subplots(nrows=2)
            
            # ax1.imshow(ff.maxpixel - ff.avepixel, cmap='gray')
            # ax1.scatter(centroids[:,1], centroids[:,2], s=5, c='r', edgecolors='none')

            # # Plot lightcurve
            # ax2.plot(centroids[:,0], centroids[:,3])

            # # # Plot relative angular velocity
            # # ang_vels = []
            # # fr_prev, x_prev, y_prev, _ = centroids[0]
            # # for fr, x, y, _ in centroids[1:]:
            # #     dx = x - x_prev
            # #     dy = y - y_prev
            # #     dfr = fr - fr_prev

            # #     ddist = np.sqrt(dx**2 + dy**2)
            # #     dt = dfr/config.fps

            # #     ang_vels.append(ddist/dt)

            # #     x_prev = x
            # #     y_prev = y
            # #     fr_prev = fr

            # # ax2.plot(ang_vels)

            # plt.show()



    # The FR file of the FF file, with the raw frames of a fireball
    fr = None
    if meteor_detections and ((config.merge_detections and config.merge_det_use_fr) or config.fr_photometry):
        fr = loadFRFile(img_handle)

    # On FF files, whether two detections are inside one extended object, from the thresholded image of the
    #   pixels which peaked near the frame
    connected = None
    if meteor_detections and (img_handle.input_type == 'ff'):
        img_thres_ff = thresholdFF(img_handle.ff, config.k1_det, config.j1_det)
        def connected(frame, x1, y1, x2, y2):
            return ffThresholdConnected(img_thres_ff, img_handle.ff.maxframe, config.time_window_size/2.0, frame,
                x1, y1, x2, y2)

    # Merge the pieces of one event found as separate detections
    meteor_detections = mergeDetections(meteor_detections, config, img_handle.ff.nrows, img_handle.ff.ncols,
        binning=(config.detection_binning_factor if (img_handle.input_type != 'ff') else 1), fr=fr,
        connected=connected)

    # Centroids and photometry of the frames the FR file holds
    if (fr is not None) and config.fr_photometry:
        meteor_detections = [[rho_cams, theta_cams, frCentroids(centroids, fr, img_handle, config, mask=mask,
            flat_struct=flat_struct, dark=dark, edge_filter=edge_filter)]
            for rho_cams, theta_cams, centroids in meteor_detections]

    # Frames of the detections the thresholds missed, at their ends and inside them. After the FR photometry,
    #   which finds the FR line of a detection by its centroids: the frames added outside the cutouts would hide it
    if config.extend_track:
        meteor_detections = [[rho_cams, theta_cams, extendTrack(centroids, img_handle, config,
            edge_filter=edge_filter, maxpixel_raw=(ff_maxpixel_raw if (img_handle.input_type == 'ff') else None))]
            for rho_cams, theta_cams, centroids in meteor_detections]

    # If the FTPdetectinfo format is requested, exclude the sequence number column from centroids
    if not asgard:
        meteor_detections = [[rho_cams, theta_cams, np.delete(centroids, 1, axis=1)]
            for rho_cams, theta_cams, centroids in meteor_detections]

    return meteor_detections



def rollingShutterFPS(img_handle, config):
    """ The frame rate in which the rolling shutter correction of a centroid is expressed (as the fractional part
        of its frame): the frame rate of the input, or the frame rate of the camera (config.fps) when the frames have
        their own times. Those frames are not evenly spaced (e.g. a timelapse, single frames of the camera seconds
        apart), and the readout of the rows takes a part of a frame period of the camera, not of their spacing (see
        ftpCentroidFrames).

    Arguments:
        img_handle: [InputType] The input of the detection.
        config: [Config] The configuration (fps is the frame rate of the camera).

    Return:
        [float] The frame rate.
    """

    if getattr(img_handle, 'frame_time_table', None) is not None:
        return config.fps

    return getattr(img_handle, 'fps', None)


def ftpCentroidFrames(img_handle, centroids, ff_name, fps):
    """ The centroids of a detection on an input whose frames have their own times (e.g. a timelapse, frames timed
        from FT files, see RMS.Formats.FrameTimes), with the frame numbers which give the times of the centroids
        when the FTPdetectinfo file is read back (the time in the FF name plus the frame number over the frame
        rate of the file). The frames are not evenly spaced, so the frame index over the frame rate is not the time.

    Arguments:
        img_handle: [InputType] The input of the detection.
        centroids: [ndarray] The centroids, the frame (with the rolling shutter correction as its fractional part,
            a fraction of a frame period of the camera, see rollingShutterFPS) in the first column.
        ff_name: [str] The FF name of the detection in the file.
        fps: [float] The frame rate given to writeFTPdetectinfo (the frame rate of the camera).

    Return:
        [ndarray] A copy of the centroids with the frame numbers of the file.
    """

    # The time of every centroid: the time of its frame plus the fractional part of a frame of the camera
    centroid_times = [img_handle.currentFrameTime(frame_no=int(fr), dt_obj=True)
                      + datetime.timedelta(seconds=(fr - int(fr))/fps) for fr in centroids[:, 0]]

    # The frame numbers which give these times when read back
    centroids = centroids.astype(np.float64)
    centroids[:, 0] = FTPdetectinfo.timesToFrames(centroid_times, ff_name, fps)

    return centroids


if __name__ == "__main__":



    ### COMMAND LINE ARGUMENTS

    # Init the command line arguments parser
    arg_parser = argparse.ArgumentParser(description="Run RMS meteor detection on given data.")

    arg_parser.add_argument('dir_path', nargs='+', metavar='DIR_PATH', type=str, \
        help='Path to the folder with FF or image files, or path to a video file. If images or videos are given, their names must be in the format: YYYYMMDD_hhmmss.uuuuuu, or the beginning time has to be given.')

    arg_parser.add_argument('-c', '--config', nargs=1, metavar='CONFIG_PATH', type=str, \
        help="Path to a config file which will be used instead of the default one.")

    arg_parser.add_argument('-o', '--outdir', nargs=1, metavar='OUTDIR', type=str, \
        help="Path to the output directory where the detections will be saved.")

    arg_parser.add_argument('-t', '--timebeg', nargs=1, metavar='TIME', type=str, \
        help="The beginning time of the video file in the YYYYMMDD_hhmmss.uuuuuu format. Not needed for FF or vid files.")

    arg_parser.add_argument('-f', '--fps', metavar='FPS', type=float, \
        help="Frames per second when images are used. If not given, it will be read from the config file. Not needed for FF or vid files.")

    arg_parser.add_argument('--frametimes', metavar='FRAME_TIMES_PATH', type=str, \
        help="File with the time of every frame of a single input (a video, an image folder or FF files), for frames which are not evenly spaced: a JSON file ({frame index: time} or a list of times, as YYYYMMDD_HHMMSS_mmm, ISO 8601 or Unix seconds), or the FT files of the capture for a video of the capture or FF files (an FT_*.bin file, a folder of them or an *_FT.tar.bz2 archive). The *_frametimes.json next to a timelapse is used without it.")

    arg_parser.add_argument('-g', '--gamma', metavar='CAMERA_GAMMA', type=float, \
        help="Camera gamma value. Science grade cameras have 1.0, consumer grade cameras have 0.45. Adjusting this is essential for good photometry, and doing star photometry through SkyFit can reveal the real camera gamma.")

    arg_parser.add_argument('-a', '--asgard', nargs=1, metavar='ASGARD_PLATE', type=str, \
        help="""Write output as ASGARD event files, not CAMS FTPdetectinfo. The path to an AST plate is taken as the argument.""")

    arg_parser.add_argument('-p', '--photoff', metavar='ASGARD_PHOTOMETRIC_OFFSET', type=float, \
        help="""Photometric offset used when the ASGARD AST plate is given. Mandatory argument if --asgard is used.""")

    arg_parser.add_argument('--preloadvid', action="store_true", \
        help="""Preload the video file into memory. This can speed up the detection process, but it requires a lot of memory. Only use for short videos. """)

    arg_parser.add_argument('-d', '--debug', action="store_true", \
        help="""Show debug info on the screen. """)

    arg_parser.add_argument('-i', '--debugplots', action="store_true", \
        help="""Show graphs (calibrated image, thresholded image, detected lines) which can help adjust the detection settings. """)

    # Parse the command line arguments
    cml_args = arg_parser.parse_args()

    #########################


    # Load the config file
    config = cr.loadConfigFromDirectory(cml_args.config, cml_args.dir_path)


    # If camera gamma was given, change the value in config
    if cml_args.gamma is not None:
        config.gamma = cml_args.gamma


    # Parse the beginning time into a datetime object
    if cml_args.timebeg is not None:

        beginning_time = datetime.datetime.strptime(cml_args.timebeg[0], "%Y%m%d_%H%M%S.%f")

    else:
        beginning_time = None



    # Check if a correct AST file was given for ASGARD data and if the photometric offset is given
    if cml_args.asgard is not None:

        # Extract the path to the platepar file
        ast_path = cml_args.asgard[0]

        # Quit if the AST file does not exist
        if not os.path.isfile(ast_path):
            print()
            print('The AST file could not be loaded: {:s}'.format(ast_path))
            print('Exiting...')
            sys.exit()

        # Load the AST plate
        ast = loadAST(*os.path.split(ast_path))

        

        # Check if the photometric offset is given
        photom_offset = cml_args.photoff

        if photom_offset is None:
            print()
            print('The photometric offset has to be given with argument --photoff if the AST plate is given with the --asgard argument.')
            print('Exiting...')
            sys.exit()



    # Measure time taken for the detection
    time_whole = time()


    ### Init the logger

    log_manager = LoggingManager()
    log_manager.initLogging(config, 'detection_', safedir=os.path.dirname(cml_args.dir_path[0]))

    log = getLogger("rmslogger")

    ######

    # Check if a list of files is given
    if len(cml_args.dir_path) > 1:

        # A file of frame times belongs to a single input
        if cml_args.frametimes is not None:
            print("The frame times file is only used with a single input, it is ignored")

        img_handle_list = []

        # If it is, load files individually as separate image handles
        for file_path in cml_args.dir_path:

            file_path = file_path.replace('"', '')

            img_handle = detectInputType(file_path, config, beginning_time=beginning_time, fps=cml_args.fps, \
                detection=True, preload_video=cml_args.preloadvid)

            img_handle_list.append(img_handle)


        # Set the first image handle as the main one
        img_handle_main = img_handle_list[0]


        # If folders with images are given, dump the detections in the parent directory
        if img_handle_main.input_type == 'images':
            
            # Set the main directory to be the parent directory of all files
            main_dir = os.path.abspath(os.path.join(img_handle_main.dir_path, os.pardir))

        # For all else, dump detections into the directory with the data file
        else:
            main_dir = img_handle_main.dir_path



    else:
        dir_path_input = cml_args.dir_path[0].replace('"', '')

        # Detect the input file format
        img_handle_main = detectInputType(dir_path_input, config, beginning_time=beginning_time, \
            fps=cml_args.fps, detection=True, preload_video=cml_args.preloadvid,
            frame_times=cml_args.frametimes)

        img_handle_list = []

        # If the input format are FF files, break them down into single FF files
        if img_handle_main.input_type == 'ff':
            if not img_handle_main.single_ff:

                # Go through all FF files and add them as individual files
                for file_name in img_handle_main.ff_list:

                    img_handle = detectInputType(os.path.join(dir_path_input, file_name), config, \
                        skip_ff_dir=True, detection=True, frame_times=cml_args.frametimes)

                    img_handle_list.append(img_handle)


        # Otherwise, just add the main image handle to the list
        if len(img_handle_list) == 0:
            img_handle_list.append(img_handle_main)


        # Set the main directory to the the given input directory
        main_dir = img_handle_main.dir_path



    # Check if the output directory was given. If not, the detection will be saved in the input directory
    if cml_args.outdir:
        out_dir = cml_args.outdir[0]

        # Make sure the output directory exists
        mkdirP(out_dir)

    else:
        out_dir = main_dir


    # If debug is on, enable debug logging
    if cml_args.debug:
        VERBOSE_DEBUG = True


    # Load mask, dark, flat
    mask, dark, flat_struct = loadImageCalibration(main_dir, config, dtype=img_handle_main.ff.dtype, \
        byteswap=img_handle_main.byteswap)


    # Init results list
    results_list = []

    # Open a file for results
    results_path = out_dir
    results_name = config.stationID + "_" + img_handle_main.beginning_datetime.strftime("%Y%m%d_%H%M%S_%f")

    if cml_args.debug:
        results_file = open(os.path.join(results_path, results_name + '_results.txt'), 'w')

    total_meteors = 0

    # Run meteor search on every file
    for img_handle in img_handle_list:

        logDebug('--------------------------------------------')
        logDebug(img_handle.name())

        # Run the meteor detection algorithm
        meteor_detections = detectMeteors(img_handle, config, flat_struct=flat_struct, dark=dark, mask=mask, \
            debug=cml_args.debugplots, asgard=(cml_args.asgard is not None))

        # Suppress numpy scientific notation printing
        np.set_printoptions(suppress=True)

        meteor_No = 1
        for meteor in meteor_detections:

            rho, theta, centroids = meteor

            first_pick_time = img_handle.currentFrameTime(frame_no=int(centroids[0][0]), dt_obj=True)

            if cml_args.debug:
                # Print detection to file
                results_file.write('-------------------------------------------------------\n')
                results_file.write(str(first_pick_time) + '\n')
                results_file.write(str(rho) + ',' + str(theta) + '\n')

            # Write the time in results file instead of the frame
            res_centroids = centroids.tolist()
            for entry in res_centroids:
                entry[0] = (img_handle.currentFrameTime(frame_no=int(entry[0]), \
                    dt_obj=True) - first_pick_time).total_seconds()

            if cml_args.debug:
                results_file.write(str(np.array(res_centroids)) + '\n')

            # For FF files, take the existing FF name, encoding the time as FF + pick_frame
            if img_handle.input_type == 'ff':
                ff_file_name = img_handle.name()

            # For non-FF inputs, construct the FF name from the station ID and the first pick time
            # To keep an accurate time, reset the frames so that the first pick is at frame 0
            else:

                # Construct the FF file name from the time of the first pick
                ff_file_name = FFfile.constructFFName(config.stationID, first_pick_time)

                # Reset the frame numbers so that the first pick is at frame 0 (not with the times of the frames,
                #   see below)
                # frame[i] - int(frame[0]) to preserve the rolling shutter correction encoded as the 
                #   fractional part of the frame number
                if getattr(img_handle, 'frame_time_table', None) is None:
                    centroids[:,0] -= int(centroids[0,0])

            # With the times of the frames (e.g. a timelapse, frames timed from FT files), the frame numbers in the
            #   file give the times of the centroids (a copy, the frames are still used below for the event files)
            if getattr(img_handle, 'frame_time_table', None) is not None:
                centroids = ftpCentroidFrames(img_handle, centroids, ff_file_name, config.fps)


            # Append to the results list
            results_list.append([ff_file_name, meteor_No, rho, theta, centroids])
            meteor_No += 1

            total_meteors += 1



        # Write output as ASGARD event file
        if cml_args.asgard is not None:

            # count of multiple simultaneous detections (within the same second)
            multi_event = 0
            prev_fn_time = 0

            # Go through all centroids
            for meteor in meteor_detections:

                rho, theta, centroids = meteor


                # Extract centroid columns
                frame_array, seq_array, x_array, y_array, intensity_array, _, _, _ = centroids.T


                # Compute frame time for every centroid
                time_array = []
                for entry in centroids:

                    # Compute the datetime for every frame
                    frame_time = img_handle.currentFrameTime(frame_no=int(entry[0]))
                    time_array.append(frame_time)


                ### Compute alt/az and magnitudes
                
                # Compute ra/dec
                jd_array, ra_array, dec_array, mag_array = xyToRaDecAST(time_array, x_array, y_array, \
                    intensity_array, ast, photom_offset)

                # Compute alt/az
                azim_array = []
                alt_array = []
                for jd, ra, dec in zip(jd_array, ra_array, dec_array):

                    # The RA/Dec are J2000, so they go back through the frame of date (no refraction, as
                    #   in xyToRaDecAST)
                    azim, alt = trueRaDec2ApparentAltAz(ra, dec, jd, np.degrees(ast.lat), np.degrees(ast.lon),
                        refraction=False)

                    azim_array.append(azim)
                    alt_array.append(alt)

                ###

                # Construct an input array for ASGARD event file function
                ev_array = np.array([frame_array, seq_array, jd_array, intensity_array, x_array, y_array, \
                    azim_array, alt_array, mag_array]).T


                ### Construct the file name for the event file

                # Find the time of the peak
                jd_peak = jd_array[mag_array.argmin()]


                # Construct the time part of the file name
                fn_time = jd2Date(jd_peak, dt_obj=True)
                fn_time = fn_time.strftime('%Y%m%d_%H%M%S')

                # If the previous file name was the same, increment the multi detect count
                if fn_time == prev_fn_time:
                    multi_event += 1
                else:
                    # Reset when at least one second ticks over
                    multi_event = 0

                prev_fn_time = fn_time

                # Construct a file name for the event
                # multi_event is used to assign a letter to multiple detections
                # first 0 = 'A', 1 = 'B', 2 = 'C', etc.
                # ex. ev_20190604_010203A_01A.txt
                file_name = 'ev_' + fn_time + chr(ord('A') + multi_event) + "_" + config.stationID + '.txt'

                ###


                # Write the ev file - use .vid file vidinfo for metadata if available
                if hasattr(img_handle, "vidinfo"):
                    writeEv(results_path, file_name, ev_array, ast, multi_event, \
                        ast_input=True, vidinfo=img_handle.vidinfo)
                else:
                    writeEv(results_path, file_name, ev_array, ast, multi_event, ast_input=True)


    if cml_args.debug:
        results_file.close()


    # Write output as CAMS FTPdetectinfo files
    if cml_args.asgard is None:

        ftpdetectinfo_name = 'FTPdetectinfo_' + results_name + '.txt'

        # Write FTPdetectinfo file
        FTPdetectinfo.writeFTPdetectinfo(results_list, results_path, ftpdetectinfo_name, results_path, 
            config.stationID, config.fps)
                


    print('Time for the whole directory:', time() - time_whole)
    print('Detected meteors:', total_meteors)
