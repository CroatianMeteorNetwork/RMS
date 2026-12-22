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
import logging

import numpy as np
import cv2
import scipy.optimize as opt
import scipy.special

# Plotting
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from mpl_toolkits.mplot3d import Axes3D

# RMS imports
from RMS.Astrometry.Conversions import jd2Date, trueRaDec2ApparentAltAz
import RMS.ConfigReader as cr
from RMS.DetectionTools import getThresholdedStripe3DPoints, loadImageCalibration, binImageCalibration, \
    dilateCoordinates, windowPoints, getWindowStripePoints, windowThresholdConnected
from RMS.Formats.AsgardEv import writeEv
from RMS.Formats.AST import xyToRaDecAST
from RMS.Formats import FFfile
from RMS.Formats import FTPdetectinfo
from RMS.Formats.FrameInterface import detectInputType
from RMS.Formats.AST import loadAST
from RMS.Logger import LoggingManager, getLogger
from RMS.Misc import mkdirP
from RMS.Routines.LineFinder3D import find3DLines, getAllPoints, stitch3DLines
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
from RMS.Routines import SequentialRANSAC

# Get the logger from the main module
log = getLogger("rmslogger")



def logDebug(*log_str):
    """ Log detection debug messages. """

    log_str = map(str, log_str)
    log.debug(" ".join(log_str))


def _centroidCropDiagHeader():
    """ Return the CSV header for centroid crop diagnostics.

    Return:
        [str] CSV header line.
    """

    # Keep the header centralized so the initialization path and direct-call
    # fallback cannot drift apart.
    return (
        'file,detection_index,frame_no,seq_num,crop_x_min,crop_x_max,crop_y_min,crop_y_max,'
        'x_weighted,y_weighted,x_gauss_init,y_gauss_init,x_centroid,y_centroid,'
        'x_line_model,y_line_model,dx_centroid_line,dy_centroid_line,'
        'line_pixel_count,stripe_pixel_count,threshold_pixel_count,positive_intensity_pixel_count,'
        'intensity,background_intensity,snr,saturated_count,gaussian_used\n')


def _lineModelPositionForFrame(detected_line, frame_no):
    """ Interpolate the detected 3D line position at the given frame.

    Arguments:
        detected_line: [tuple] Two 3D points defining the detected line, in
            (x, y, frame) coordinates.
        frame_no: [float] Frame number at which the line position is needed.

    Return:
        (x, y): [tuple of floats] Interpolated image coordinates.
    """

    # The detected line is stored as two points in (x, y, frame) space.
    x1, y1, z1 = detected_line[0]
    x2, y2, z2 = detected_line[1]

    # If both endpoints have the same frame coordinate, interpolation is
    # undefined; return the first endpoint as the safest diagnostic reference.
    dz = float(z2 - z1)
    if abs(dz) <= 1e-9:
        return float(x1), float(y1)

    # Linearly interpolate along the frame axis to get the model position at
    # the centroided frame.
    t = (float(frame_no) - float(z1))/dz

    return float(x1) + t*float(x2 - x1), float(y1) + t*float(y2 - y1)


def _filterCropPoints(points, x_min, x_max, y_min, y_max):
    """ Return crop-local x/y arrays for points inside the crop bounds.

    Arguments:
        points: [ndarray] Pixel coordinates as (x, y, frame) rows.
        x_min, x_max, y_min, y_max: [int] Crop bounds in image coordinates.

    Return:
        (x_arr, y_arr): [tuple of ndarrays] Pixel coordinates relative to the
            crop origin.
    """

    # Empty point sets are common when a frame has no selected pixels in a given
    # class; return empty arrays that can be passed directly to scatter().
    if points is None or len(points) == 0:
        return np.array([], dtype=np.float32), np.array([], dtype=np.float32)

    points = np.asarray(points)

    # Keep only points inside the inclusive crop bounds.
    mask = (
        (points[:, 0] >= x_min) & (points[:, 0] <= x_max) &
        (points[:, 1] >= y_min) & (points[:, 1] <= y_max))

    if not np.any(mask):
        return np.array([], dtype=np.float32), np.array([], dtype=np.float32)

    # Convert image coordinates to crop-local coordinates for plotting.
    return (
        points[mask, 0].astype(np.float32) - float(x_min),
        points[mask, 1].astype(np.float32) - float(y_min))


def _imshowDiagnosticCrop(ax, crop, title):
    """ Draw a diagnostic crop with robust contrast.

    Arguments:
        ax: [matplotlib.axes.Axes] Axis on which the crop will be drawn.
        crop: [ndarray] 2D image crop.
        title: [str] Panel title.

    Return:
        None
    """

    # Robust percentile contrast makes both faint and bright crops readable
    # without a separate normalization path for every diagnostic image type.
    crop = np.asarray(crop).astype(np.float32)
    finite = crop[np.isfinite(crop)]

    if finite.size:
        vmin = float(np.percentile(finite, 1))
        vmax = float(np.percentile(finite, 99))

        # Avoid invalid imshow limits on constant-valued crops.
        if vmax <= vmin:
            vmax = vmin + 1.0

    else:
        # If the crop is all NaN/inf, draw a harmless blank scale.
        vmin = 0.0
        vmax = 1.0

    # Diagnostics are image-inspection panels, so axes ticks are intentionally
    # hidden and nearest-neighbour interpolation preserves pixel boundaries.
    ax.imshow(crop, cmap='gray', origin='upper', vmin=vmin, vmax=vmax, interpolation='nearest')
    ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])


def _drawCentroidDiagnosticOverlays(ax, x_min, x_max, y_min, y_max, detected_line,
                                    threshold_frame_pixels, line_frame_pixels, stripe_frame_pixels,
                                    x_weighted, y_weighted, x_gauss_init, y_gauss_init,
                                    x_centroid, y_centroid, x_line, y_line):
    """ Draw detector-selected pixels, centroids, and the 3D line model on a crop axis.

    Arguments:
        ax: [matplotlib.axes.Axes] Axis on which overlays will be drawn.
        x_min, x_max, y_min, y_max: [int] Crop bounds in image coordinates.
        detected_line: [tuple] Original detected 3D RANSAC line.
        threshold_frame_pixels: [ndarray] Threshold pixels in the current frame.
        line_frame_pixels: [ndarray] Pixels selected for centroiding.
        stripe_frame_pixels: [ndarray] Broader stripe pixels used for photometry.
        x_weighted, y_weighted: [float] Intensity-weighted centroid.
        x_gauss_init, y_gauss_init: [float] Gaussian initial centroid.
        x_centroid, y_centroid: [float] Final centroid.
        x_line, y_line: [float] Original line-model position.

    Return:
        None
    """

    # Convert all diagnostic pixel classes to crop-local coordinates once, then
    # draw them on the same image coordinate system.
    threshold_x, threshold_y = _filterCropPoints(threshold_frame_pixels, x_min, x_max, y_min, y_max)
    line_x, line_y = _filterCropPoints(line_frame_pixels, x_min, x_max, y_min, y_max)
    stripe_x, stripe_y = _filterCropPoints(stripe_frame_pixels, x_min, x_max, y_min, y_max)

    # Draw the original 3D RANSAC line as a reference. This may intentionally
    # differ from curve-selected centroid pixels.
    x1, y1 = float(detected_line[0][0]), float(detected_line[0][1])
    x2, y2 = float(detected_line[1][0]), float(detected_line[1][1])
    ax.plot([x1 - x_min, x2 - x_min], [y1 - y_min, y2 - y_min], '--',
            c='white', linewidth=0.8, alpha=0.8, label='3d line')

    # Cyan boxes are the broad stripe pixels used for photometry.
    if stripe_x.size:
        ax.scatter(stripe_x, stripe_y, s=8, marker='s', facecolors='none',
                   edgecolors='cyan', linewidths=0.6, label='stripe')

    # Orange boxes are the raw threshold pixels before centroid-mask selection.
    if threshold_x.size:
        ax.scatter(threshold_x, threshold_y, s=7, marker='s',
                   c='orange', alpha=0.35, linewidths=0, label='threshold')

    # Green boxes are the actual pixels used to form the weighted centroid.
    if line_x.size:
        ax.scatter(line_x, line_y, s=10, marker='s',
                   c='lime', alpha=0.75, linewidths=0, label='line')

    # Overlay all centroid stages so bias can be traced from seed to final pick.
    ax.scatter([x_weighted - x_min], [y_weighted - y_min], s=55, marker='+',
               c='yellow', linewidths=1.2, label='weighted')
    ax.scatter([x_gauss_init - x_min], [y_gauss_init - y_min], s=45, marker='x',
               c='magenta', linewidths=1.0, label='gauss init')
    ax.scatter([x_centroid - x_min], [y_centroid - y_min], s=35, marker='o',
               facecolors='none', edgecolors='red', linewidths=1.1, label='final')
    ax.scatter([x_line - x_min], [y_line - y_min], s=35, marker='.',
               c='white', linewidths=0, label='line model')

    # Fix axes to the crop extent so empty overlays do not autoscale the panel.
    ax.set_xlim(-0.5, x_max - x_min + 0.5)
    ax.set_ylim(y_max - y_min + 0.5, -0.5)


def saveCentroidCropDiagnostic(diag_path, img_name, detected_line_index, frame_no, seq_num,
                               raw_img, bg_img, maxpixel_img, avepixel_img, stdpixel_img,
                               threshold_img, flattened_weights_img, detected_line,
                               threshold_frame_pixels, line_frame_pixels, stripe_frame_pixels,
                               x_weighted, y_weighted, x_gauss_init, y_gauss_init,
                               x_centroid, y_centroid, intensity, background_intensity,
                               snr, saturated_count, positive_intensity_pixel_count, gaussian_used):
    """ Write a centroid crop diagnostic CSV row and PNG panel.

    Arguments:
        diag_path: [str] Directory in which diagnostic files will be written.
        img_name: [str] Input image/video name.
        detected_line_index: [int] Index of the detected line being centroided.
        frame_no: [float] Frame number being dumped.
        seq_num: [int] Sequence number in the input stream.
        raw_img: [ndarray] Raw frame or maxpixel image.
        bg_img: [ndarray] Background-subtracted image used for centroiding.
        maxpixel_img, avepixel_img, stdpixel_img: [ndarrays] FF statistics images.
        threshold_img: [ndarray] Threshold mask image.
        flattened_weights_img: [ndarray] Background-subtracted weights image.
        detected_line: [tuple] Original detected 3D RANSAC line.
        threshold_frame_pixels: [ndarray] Threshold pixels in the frame.
        line_frame_pixels: [ndarray] Pixels selected for centroiding.
        stripe_frame_pixels: [ndarray] Broader stripe pixels used for photometry.
        x_weighted, y_weighted: [float] Weighted centroid.
        x_gauss_init, y_gauss_init: [float] Gaussian initial centroid.
        x_centroid, y_centroid: [float] Final centroid.
        intensity: [float] Integrated intensity.
        background_intensity: [float] Local background level.
        snr: [float] Signal-to-noise ratio.
        saturated_count: [int] Number of saturated pixels.
        positive_intensity_pixel_count: [int] Count of positive-intensity pixels.
        gaussian_used: [bool] True if the final centroid came from a Gaussian fit.

    Return:
        None
    """

    # Diagnostics are best-effort only; invalid image inputs simply skip the
    # frame instead of affecting centroiding or detection results.
    if raw_img is None or bg_img is None:
        return

    raw_img = np.asarray(raw_img)
    bg_img = np.asarray(bg_img)

    # The panel expects ordinary 2D image arrays. Anything else is malformed
    # for this diagnostic and is ignored.
    if raw_img.ndim != 2 or bg_img.ndim != 2:
        return

    mkdirP(diag_path)

    # Centre the crop on the weighted centroid, not the final Gaussian centroid.
    # This shows the exact detector-selected pixel set used to seed centroiding.
    crop_radius = 20
    x0 = int(round(x_weighted))
    y0 = int(round(y_weighted))

    # Clamp crop bounds to the image edge. Bounds are inclusive because all
    # later slices use x_max + 1 and y_max + 1.
    x_min = max(0, x0 - crop_radius)
    x_max = min(raw_img.shape[1] - 1, x0 + crop_radius)
    y_min = max(0, y0 - crop_radius)
    y_max = min(raw_img.shape[0] - 1, y0 + crop_radius)

    # Degenerate crops can happen only at malformed image sizes, but guard here
    # so diagnostic generation never interrupts detection.
    if x_max <= x_min or y_max <= y_min:
        return

    # Extract the same crop from every image product that explains centroiding:
    # raw signal, FF statistics, threshold mask, and flattened detector weights.
    raw_crop = raw_img[y_min:y_max + 1, x_min:x_max + 1]
    bg_crop = bg_img[y_min:y_max + 1, x_min:x_max + 1]
    maxpixel_crop = np.asarray(maxpixel_img)[y_min:y_max + 1, x_min:x_max + 1]
    avepixel_crop = np.asarray(avepixel_img)[y_min:y_max + 1, x_min:x_max + 1]
    stdpixel_crop = np.asarray(stdpixel_img)[y_min:y_max + 1, x_min:x_max + 1]
    threshold_crop = np.asarray(threshold_img)[y_min:y_max + 1, x_min:x_max + 1]
    weights_crop = np.asarray(flattened_weights_img)[y_min:y_max + 1, x_min:x_max + 1]

    # Compute the original straight-line model position for comparison with the
    # selected/final centroid in both the CSV and overlay.
    x_line, y_line = _lineModelPositionForFrame(detected_line, frame_no)

    # Create the CSV on demand. The caller normally initializes it once per run,
    # but this keeps the function useful if called directly.
    csv_path = os.path.join(diag_path, 'centroid_crop_diag.csv')
    if not os.path.exists(csv_path):
        with open(csv_path, 'w') as fh:
            fh.write(_centroidCropDiagHeader())

    # Keep CSV fields in the same order as _centroidCropDiagHeader(). The row
    # records both absolute centroid positions and offsets from the line model.
    csv_row = (
        os.path.basename(img_name), int(detected_line_index), float(frame_no), int(seq_num),
        x_min, x_max, y_min, y_max,
        float(x_weighted), float(y_weighted), float(x_gauss_init), float(y_gauss_init),
        float(x_centroid), float(y_centroid), x_line, y_line,
        float(x_centroid) - x_line, float(y_centroid) - y_line,
        len(line_frame_pixels), len(stripe_frame_pixels), len(threshold_frame_pixels),
        int(positive_intensity_pixel_count), int(intensity), float(background_intensity),
        float(snr), int(saturated_count), int(gaussian_used))

    with open(csv_path, 'a') as fh:
        fh.write(
            '{:s},{:d},{:.3f},{:d},{:d},{:d},{:d},{:d},'
            '{:.6f},{:.6f},{:.6f},{:.6f},{:.6f},{:.6f},'
            '{:.6f},{:.6f},{:.6f},{:.6f},{:d},{:d},{:d},{:d},'
            '{:d},{:.6f},{:.6f},{:d},{:d}\n'.format(*csv_row))

    # Build the diagnostic panel as a compact 2x4 grid. Every panel receives
    # the same overlays so the selected pixels can be compared across products.
    fig, axes = plt.subplots(2, 4, figsize=(13.5, 7.0), dpi=140)
    axes = axes.ravel()

    # The last panel intentionally repeats the background-subtracted crop; it is
    # reserved for reading the overlays without switching to another image product.
    panels = [
        (raw_crop, 'raw frame'),
        (maxpixel_crop, 'maxpixel'),
        (avepixel_crop, 'avepixel'),
        (stdpixel_crop, 'stdpixel'),
        (bg_crop, 'background subtracted'),
        (weights_crop, 'flattened weights'),
        (threshold_crop, 'threshold mask'),
        (bg_crop, 'pixels, mask, centroids'),
    ]

    # Draw all image products with the same crop bounds and overlay geometry.
    for ax, (crop, title) in zip(axes, panels):
        _imshowDiagnosticCrop(ax, crop, title)
        _drawCentroidDiagnosticOverlays(
            ax, x_min, x_max, y_min, y_max, detected_line,
            threshold_frame_pixels, line_frame_pixels, stripe_frame_pixels,
            x_weighted, y_weighted, x_gauss_init, y_gauss_init,
            x_centroid, y_centroid, x_line, y_line)

    # A small legend is enough because every panel uses the same marker schema.
    axes[-1].legend(loc='upper right', fontsize=5, framealpha=0.75)
    fig.suptitle('det {:d} frame {:.3f}'.format(int(detected_line_index), float(frame_no)), fontsize=10)
    fig.tight_layout()

    # Include the fractional frame in the file name; replacing "." avoids
    # ambiguous multi-extension names.
    frame_label = '{:08.3f}'.format(float(frame_no)).replace('.', 'p')
    png_name = 'centroid_crop_diag_det{:02d}_frame{:s}.png'.format(
        int(detected_line_index), frame_label)

    # Save and close immediately to keep long diagnostic runs from accumulating
    # figure objects in memory.
    fig.savefig(os.path.join(diag_path, png_name), bbox_inches='tight')
    plt.close(fig)


def fitCentroidCurvePixelSelector(stripe_points, flattened_weights, config):
    """ Build a fast per-frame centroid pixel selector around a fitted motion curve.

    The curve is fitted from the brightest thresholded stripe pixel in each frame.
    This keeps the initial 3D RANSAC line for detection, but avoids using its
    straight-line inlier tube for centroiding when the apparent motion is curved.

    Arguments:
        stripe_points: [ndarray] Thresholded stripe pixels as (x, y, frame) rows.
        flattened_weights: [ndarray] Background-subtracted threshold weights.
        config: [Config] RMS configuration object. Uses centroid_curve_* options.

    Return:
        selector: [dict or None] Dictionary with per-frame selected pixels,
            fitted x/y polynomial coefficients, and diagnostic counts. None is
            returned if too few usable frames are available or the fit fails.
    """

    if stripe_points is None or len(stripe_points) == 0:
        return None

    # Normalize config values here so the main centroid loop does not need to
    # know about fallback/default behaviour.
    order = max(1, int(getattr(config, 'centroid_curve_order', 2)))
    radius = float(getattr(config, 'centroid_curve_radius', 4.0))
    min_frames = max(order + 1, int(getattr(config, 'centroid_curve_min_frames', 8)))
    clip_sigma = float(getattr(config, 'centroid_curve_clip_sigma', 3.0))

    # A non-positive selection radius cannot define a useful centroid mask.
    if radius <= 0:
        return None

    # Work on a float copy for fitting, but keep integer indices for looking up
    # image weights and for the final per-frame pixel lists.
    points = np.asarray(stripe_points).astype(np.float64)
    if len(points) == 0:
        return None

    xs = points[:, 0].astype(np.int64)
    ys = points[:, 1].astype(np.int64)
    frames = points[:, 2].astype(np.int64)

    # Discard any point outside the weights image before indexing into it.
    # This protects diagnostic/experimental configs from malformed inputs.
    valid = (
        (xs >= 0) & (xs < flattened_weights.shape[1]) &
        (ys >= 0) & (ys < flattened_weights.shape[0]))

    if not np.any(valid):
        return None

    # Keep the filtered coordinate arrays aligned so the frame/weight lookups
    # refer to the same rows.
    points = points[valid]
    xs = xs[valid]
    ys = ys[valid]
    frames = frames[valid]

    # The flattened weights are the same positive background-subtracted values
    # used by weighted centroiding, so they make good curve-fit peak weights.
    weights = flattened_weights[ys, xs].astype(np.float64)

    # Use one robust anchor per frame: the brightest background-subtracted stripe
    # pixel. This keeps the fit O(N) in stripe pixels and avoids a second search.
    peak_rows = []
    for frame in np.unique(frames):

        # Gather all stripe pixels belonging to this frame.
        frame_inds = np.where(frames == frame)[0]
        if len(frame_inds) == 0:
            continue

        # Skip frames whose stripe points have no positive signal after
        # background subtraction.
        frame_weights = weights[frame_inds]
        if frame_weights.size == 0 or np.nanmax(frame_weights) <= 0:
            continue

        # The brightest point is used as the frame's curve anchor. Store frame,
        # x, y, and a positive weight for the polynomial fit.
        peak_idx = frame_inds[int(np.nanargmax(frame_weights))]
        peak_rows.append((
            float(frames[peak_idx]),
            float(points[peak_idx, 0]),
            float(points[peak_idx, 1]),
            max(1.0, float(weights[peak_idx]))))

    # Require enough independent frame anchors to constrain the requested curve.
    if len(peak_rows) < min_frames:
        return None

    # Split anchors into separate arrays for polynomial fitting.
    peak_rows = np.asarray(peak_rows, dtype=np.float64)
    peak_frames = peak_rows[:, 0]
    peak_x = peak_rows[:, 1]
    peak_y = peak_rows[:, 2]
    peak_weights = peak_rows[:, 3]

    # Fit x(frame) and y(frame) independently. The order is clipped to the number
    # of available anchor frames so a sparse detection can still fall back cleanly.
    fit_order = min(order, len(peak_rows) - 1)
    keep = np.ones(len(peak_rows), dtype=bool)
    x_coeff = y_coeff = None

    # Reject bad anchor frames using a median/MAD residual gate. This is intended
    # for occasional noise peaks, not for changing detection membership.
    for _ in range(3):

        # If clipping removed too many anchors, leave the last valid fit in place.
        if np.sum(keep) < fit_order + 1:
            break

        try:

            # Fit x(frame) and y(frame) with sqrt-intensity weights so bright,
            # stable peak frames influence the curve more without dominating it.
            x_coeff = np.polyfit(peak_frames[keep], peak_x[keep], fit_order,
                                 w=np.sqrt(peak_weights[keep]))
            y_coeff = np.polyfit(peak_frames[keep], peak_y[keep], fit_order,
                                 w=np.sqrt(peak_weights[keep]))

        except (TypeError, ValueError, np.linalg.LinAlgError):
            return None

        # Residuals are measured in image pixels against the current curve fit.
        pred_x = np.polyval(x_coeff, peak_frames)
        pred_y = np.polyval(y_coeff, peak_frames)
        resid = np.hypot(peak_x - pred_x, peak_y - pred_y)

        # A zero/negative clip sigma is the documented way to disable clipping.
        if clip_sigma <= 0:
            break

        resid_keep = resid[keep]

        # Do not clip when too few residuals remain to estimate a stable scale.
        if resid_keep.size < fit_order + 2:
            break

        # Median/MAD is used instead of mean/std because the rejected points are
        # exactly the occasional bad peak anchors we are trying to suppress.
        med = float(np.median(resid_keep))
        mad = float(np.median(np.abs(resid_keep - med)))
        scale = 1.4826*mad if mad > 0 else float(np.std(resid_keep))

        if scale <= 0:
            break

        # Stop once the clipping mask stabilizes.
        new_keep = resid <= med + clip_sigma*scale
        if np.array_equal(new_keep, keep):
            break

        keep = new_keep

    # If all fitting attempts failed, fall back to the original straight-line
    # centroid mask by returning None.
    if x_coeff is None or y_coeff is None:
        return None

    # Select only existing stripe pixels near the fitted curve. This changes the
    # centroiding mask only; detection and photometry stripe pixels are unchanged.
    pred_x_all = np.polyval(x_coeff, points[:, 2])
    pred_y_all = np.polyval(y_coeff, points[:, 2])
    curve_mask = ((points[:, 0] - pred_x_all)**2 + (points[:, 1] - pred_y_all)**2) <= radius*radius
    curve_points = points[curve_mask].astype(np.int64)

    if len(curve_points) == 0:
        return None

    # Pre-bucket selected points by frame so the centroid loop can do an O(1)
    # dictionary lookup instead of filtering the whole stripe every frame.
    points_by_frame = {}
    for frame in np.unique(curve_points[:, 2]):
        points_by_frame[int(frame)] = curve_points[curve_points[:, 2] == frame]

    # Return fit metadata as well as pixels; the counts are written to debug
    # logs and help confirm that the curve selector is actually being used.
    return {
        'points_by_frame': points_by_frame,
        'x_coeff': x_coeff,
        'y_coeff': y_coeff,
        'radius': radius,
        'peak_count': int(len(peak_rows)),
        'kept_peak_count': int(np.sum(keep)),
        'selected_point_count': int(len(curve_points)),
    }


def fitGaussianCentroid2DPatch(patch, x_origin, y_origin, x_init, y_init, max_shift=2.5, max_nfev=80,
                               method='rotated_lsq'):
    """Refine a centroid by fitting a 2D Gaussian on a small image patch.

    The fit is deliberately bounded and initialized from the intensity-weighted centroid so it stays fast and
    falls back safely when the local image patch is too weak or ill-conditioned.

    Arguments:
        patch: [np.ndarray] 2D image patch.
        x_origin: [int] X origin of the patch.
        y_origin: [int] Y origin of the patch.
        x_init: [float] Initial guess for the X centroid.
        y_init: [float] Initial guess for the Y centroid.
        max_shift: [float] Maximum shift from the initial guess.
        max_nfev: [int] Maximum number of iterations.
        method: [str] Fitting method. Options:
            'rotated_lsq' - rotated 2D Gaussian with eigendecomposition-seeded multi-start
                (default, best for elongated meteor PSFs).
            'axis_lsq'   - axis-aligned 2D Gaussian, single least-squares solve (faster
                but less accurate on elongated streaks).

    Return:
        (x_centroid, y_centroid): [tuple of floats] Centroid coordinates.
    """

    if (not np.isfinite(x_init)) or (not np.isfinite(y_init)):
        return None

    patch = patch.astype(np.float32)
    if not np.all(np.isfinite(patch)):
        return None

    y_ind, x_ind = np.indices(patch.shape, dtype=np.float32)

    # Convert the global init to patch-local coordinates and reject if outside the patch.
    xo0 = float(x_init - x_origin)
    yo0 = float(y_init - y_origin)

    if (xo0 < 0) or (xo0 > patch.shape[1] - 1) or (yo0 < 0) or (yo0 > patch.shape[0] - 1):
        return None

    # Estimate background from the 20th percentile; clip negative residuals to zero.
    offset0 = float(np.percentile(patch, 20))
    weights = patch - offset0
    weights[weights < 0] = 0
    weight_sum = float(np.sum(weights))
    if weight_sum <= 0:
        return None

    amp0 = float(np.max(patch) - offset0)
    if amp0 <= 0:
        return None

    # Moment-based sigma seed from the background-subtracted weights, clipped to a
    # compact PSF-like range so the optimiser starts close to the true solution.
    dx = x_ind - xo0
    dy = y_ind - yo0
    sx0 = np.sqrt(np.sum(weights*dx**2)/weight_sum)
    sy0 = np.sqrt(np.sum(weights*dy**2)/weight_sum)
    cov_xy = float(np.sum(weights*dx*dy)/weight_sum)
    max_sigma = max(1.0, min(patch.shape)/2.0)
    sx0 = float(np.clip(sx0, 0.8, max_sigma))
    sy0 = float(np.clip(sy0, 0.8, max_sigma))

    # Axis-aligned 2D Gaussian model (params: amp, xo, yo, sigma_x, sigma_y, offset).
    def _residual_axis(params):
        amp, xo, yo, sigma_x, sigma_y, offset = params
        model = offset + amp*np.exp(-(((x_ind - xo)**2)/(2*sigma_x**2)
                                      + ((y_ind - yo)**2)/(2*sigma_y**2)))
        return (model - patch).ravel()

    # Rotated 2D Gaussian model; theta is the rotation angle of the PSF major axis.
    def _residual_rotated(params):
        amp, xo, yo, sigma_major, sigma_minor, theta, offset = params
        cos_t = np.cos(theta)
        sin_t = np.sin(theta)
        x_rel = x_ind - xo
        y_rel = y_ind - yo
        x_rot = x_rel*cos_t + y_rel*sin_t
        y_rot = -x_rel*sin_t + y_rel*cos_t
        model = offset + amp*np.exp(-((x_rot**2)/(2*sigma_major**2)
                                      + (y_rot**2)/(2*sigma_minor**2)))
        return (model - patch).ravel()

    # Box-constrain the centroid so it cannot drift beyond max_shift from the init.
    lo_x = max(0.0, xo0 - max_shift)
    hi_x = min(float(patch.shape[1] - 1), xo0 + max_shift)
    lo_y = max(0.0, yo0 - max_shift)
    hi_y = min(float(patch.shape[0] - 1), yo0 + max_shift)

    if (lo_x >= hi_x) or (lo_y >= hi_y):
        return None

    # Allow the amplitude bound to exceed the patch peak to handle PSF truncation at edges.
    amp_upper = float(max(amp0*6, amp0 + 1.0))
    offset_lower = float(np.min(patch))
    offset_upper = float(np.max(patch))

    if method == 'axis_lsq':
        # Single least-squares solve; no multi-start needed for the axis-aligned model.
        p0 = np.array([amp0, xo0, yo0, sx0, sy0, offset0], dtype=np.float64)
        lower = [0.0, lo_x, lo_y, 0.5, 0.5, offset_lower]
        upper = [amp_upper, hi_x, hi_y, float(max_sigma*1.5), float(max_sigma*1.5), offset_upper]
        p0 = np.minimum(np.maximum(p0, lower), upper)

        try:
            res = opt.least_squares(_residual_axis, p0, bounds=(lower, upper), max_nfev=max_nfev, method='trf')
        except (ValueError, RuntimeError, FloatingPointError):
            return None
    else:
        # Seed sigma_major, sigma_minor, and theta from the 2x2 intensity moment covariance
        # so the initial Gaussian already has roughly the right size and orientation.
        cov = np.array([[sx0**2, cov_xy], [cov_xy, sy0**2]], dtype=np.float64)
        try:
            eig_val, eig_vec = np.linalg.eigh(cov)
        except np.linalg.LinAlgError:
            eig_val = np.array([sy0**2, sx0**2], dtype=np.float64)
            eig_vec = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)

        order = np.argsort(eig_val)[::-1]
        eig_val = eig_val[order]
        eig_vec = eig_vec[:, order]
        sigma_major0 = float(np.clip(np.sqrt(max(eig_val[0], 0.25)), 0.8, max_sigma*1.5))
        sigma_minor0 = float(np.clip(np.sqrt(max(eig_val[1], 0.25)), 0.5, max_sigma))
        theta0 = float(np.arctan2(eig_vec[1, 0], eig_vec[0, 0]))

        lower = [0.0, lo_x, lo_y, 0.5, 0.5, -np.pi, offset_lower]
        upper = [amp_upper, hi_x, hi_y, float(max_sigma*2.0), float(max_sigma*1.5), np.pi, offset_upper]
        base = np.array([amp0, xo0, yo0, sigma_major0, sigma_minor0, theta0, offset0], dtype=np.float64)

        # Record cost at the moment-seeded start; any result that raises cost is rejected.
        initial_cost = 0.5*np.sum(_residual_rotated(base)**2)
        best_res = None
        angle_seeds = [theta0, theta0 + np.pi/2.0, 0.0]
        sigma_seeds = [(sigma_major0, sigma_minor0), (max(sigma_major0, 1.5), 0.8)]

        # Multi-start: 3 angle x 2 sigma seeds = 6 starts.
        # Seeds are ordered best-estimate first.  We exit as soon as a seed produces a
        # result that (a) beats the moment-seeded cost, (b) has physical parameters, and
        # (c) is within max_shift of the init; this is the common case for well-exposed
        # meteors and avoids running all 6 seeds unnecessarily.
        found_valid = False
        for theta_seed in angle_seeds:
            theta_seed = ((theta_seed + np.pi) % (2*np.pi)) - np.pi
            for sigma_major_seed, sigma_minor_seed in sigma_seeds:
                p0 = base.copy()
                p0[3] = sigma_major_seed
                p0[4] = sigma_minor_seed
                p0[5] = theta_seed
                p0 = np.minimum(np.maximum(p0, lower), upper)
                try:
                    res_current = opt.least_squares(
                        _residual_rotated, p0, bounds=(lower, upper), max_nfev=max_nfev, method='trf',
                        loss='soft_l1', f_scale=max(1.0, amp0/4.0))
                except (ValueError, RuntimeError, FloatingPointError):
                    continue

                if (best_res is None) or (res_current.cost < best_res.cost):
                    best_res = res_current

                # Early exit: first seed that beats the initial cost and passes basic
                # validity checks wins; remaining seeds rarely improve centroid accuracy
                # enough to justify the per-seed optimizer cost.
                if best_res is not None and np.isfinite(best_res.cost) \
                        and best_res.cost < initial_cost \
                        and best_res.x[0] > 0 \
                        and np.all(np.asarray(best_res.x[3:5]) > 0) \
                        and np.hypot(x_origin + best_res.x[1] - x_init,
                                     y_origin + best_res.x[2] - y_init) <= max_shift:
                    found_valid = True
                    break
            if found_valid:
                break

        if best_res is None:
            return None

        res = best_res

    # Reject failed or degenerate fits.
    if (method == 'axis_lsq') and (not res.success):
        return None

    # For rotated_lsq, reject if the optimiser raised cost above the moment-seeded start.
    if (method != 'axis_lsq') and (not np.isfinite(res.cost) or (res.cost > initial_cost)):
        return None

    amp = res.x[0]
    xo = res.x[1]
    yo = res.x[2]
    if (amp <= 0) or np.any(np.asarray(res.x[3:5]) <= 0):
        return None

    # Final shift guard: reject if the optimiser drifted past the allowed radius.
    x_fit = x_origin + xo
    y_fit = y_origin + yo
    if np.hypot(x_fit - x_init, y_fit - y_init) > max_shift:
        return None

    return float(x_fit), float(y_fit)


def fitGaussianCentroid2D(img, x_init, y_init, segment_radius=4, max_shift=2.5, max_nfev=80,
                          method='rotated_lsq'):
    """ Refine a centroid by fitting a small 2D Gaussian around the initial centroid.

    This wrapper extracts a bounded square patch around the current centroid and
    delegates the actual fit to fitGaussianCentroid2DPatch.

    Arguments:
        img: [ndarray] Background-subtracted image.
        x_init: [float] Initial centroid X in image coordinates.
        y_init: [float] Initial centroid Y in image coordinates.

    Keyword arguments:
        segment_radius: [int] Half-size of the square patch, in pixels.
        max_shift: [float] Maximum fitted-centroid shift from the initial pick.
        max_nfev: [int] Maximum optimizer function evaluations.
        method: [str] Gaussian fit method, e.g. rotated_lsq or axis_lsq.

    Return:
        (x_centroid, y_centroid): [tuple of floats or None] Refined image
            coordinates, or None if the patch or fit is invalid.
    """

    # Invalid initial centroids cannot define a reliable extraction patch.
    if (not np.isfinite(x_init)) or (not np.isfinite(y_init)):
        return None

    # Build a square image patch around the rounded initial centroid.
    nrows, ncols = img.shape
    x0_int = int(round(x_init))
    y0_int = int(round(y_init))
    radius = max(2, int(segment_radius))

    # Clamp patch bounds to the image edge so edge detections still get a fit.
    x_min = max(0, x0_int - radius)
    x_max = min(ncols - 1, x0_int + radius)
    y_min = max(0, y0_int - radius)
    y_max = min(nrows - 1, y0_int + radius)

    # A Gaussian fit needs at least a small 2D neighbourhood.
    if (x_max - x_min + 1 < 3) or (y_max - y_min + 1 < 3):
        return None

    patch = img[y_min:y_max + 1, x_min:x_max + 1]

    # Keep the model-fitting code in one patch-based implementation.
    return fitGaussianCentroid2DPatch(
        patch, x_min, y_min, x_init, y_init, max_shift=max_shift, max_nfev=max_nfev, method=method)




def fitMovingGaussianCentroid2DPatch(patch, x_origin, y_origin, x_init, y_init,
                                     omega, L_init, sigma_init=2.0,
                                     max_shift=3.0, max_nfev=300, L_tight=False,
                                     return_diagnostics=False):
    """Refine a centroid by fitting a moving 2D Gaussian (Veres et al. 2012) on a patch.

    Models the streak as Gaussian cross-track and boxcar along-track via error functions.
    Track angle omega is fixed from line detection. Tries 9 (sigma, L) seed combinations
    and returns the best-cost result.

    Arguments:
        patch: [ndarray] Background-subtracted image patch, shape (h, w).
        x_origin: [float] Global X of the patch left edge.
        y_origin: [float] Global Y of the patch top edge.
        x_init: [float] Initial centroid X in global coords.
        y_init: [float] Initial centroid Y in global coords.
        omega: [float] Track angle in radians (atan2(dy, dx)).
        L_init: [float] Initial along-track length estimate in pixels.

    Keyword arguments:
        sigma_init: [float] Initial cross-track sigma. 2.0 by default.
        max_shift: [float] Max centroid shift from x_init/y_init. 3.0 by default.
        max_nfev: [int] Max function evaluations per seed. 300 by default.
        L_tight: [bool] If True, use a single L seed and tight bounds [0.5*L, 2*L]
            instead of 3 seeds with loose bounds. Use when L is known from angular
            velocity (kinematic method). False by default.
        return_diagnostics: [bool] If True return ((x_fit, y_fit), diag_dict) on success
            or (None, None) on failure instead of the normal (x_fit, y_fit) / None.
            diag_dict keys: initial_cost, best_cost, cost_ratio, centroid_shift,
            L_fit, sigma_fit, level_sum_fit, L_at_lower, L_at_upper,
            sigma_at_lower, sigma_at_upper.  False by default.

    Return:
        tuple or None: (x_fit, y_fit) in global coords, or None if fit failed.
            When return_diagnostics is True, returns ((x_fit, y_fit), diag_dict) on
            success or (None, None) on failure.
    """

    if not (np.isfinite(x_init) and np.isfinite(y_init) and np.isfinite(omega)):
        return (None, None) if return_diagnostics else None

    patch = patch.astype(np.float32)
    if not np.all(np.isfinite(patch)):
        return (None, None) if return_diagnostics else None

    # Convert the global init to patch-local coordinates and reject if outside the patch.
    xo0 = float(x_init - x_origin)
    yo0 = float(y_init - y_origin)
    if xo0 < 0 or xo0 > patch.shape[1] - 1 or yo0 < 0 or yo0 > patch.shape[0] - 1:
        return (None, None) if return_diagnostics else None

    # Estimate background from the 20th percentile; use total above-background flux as the
    # initial integrated amplitude (level_sum0).
    offset0 = float(np.percentile(patch, 20))
    amp = patch - offset0
    amp[amp < 0] = 0
    level_sum0 = float(np.sum(amp))
    if level_sum0 <= 0:
        return (None, None) if return_diagnostics else None

    # Box-constrain the centroid to within max_shift of the initial position.
    lo_x = max(0.0, xo0 - max_shift)
    hi_x = min(float(patch.shape[1] - 1), xo0 + max_shift)
    lo_y = max(0.0, yo0 - max_shift)
    hi_y = min(float(patch.shape[0] - 1), yo0 + max_shift)
    if lo_x >= hi_x or lo_y >= hi_y:
        return (None, None) if return_diagnostics else None

    # Snap L and sigma to valid ranges, then precompute the pixel coordinate grids and
    # angle trig that are shared by every residual evaluation.
    L_clipped = max(1.0, float(L_init))
    sigma_clipped = max(0.5, float(sigma_init))

    y_ind, x_ind = np.indices(patch.shape, dtype=np.float64)
    cos_w = float(np.cos(omega))
    sin_w = float(np.sin(omega))
    _sqrt2 = np.sqrt(2.0)
    _sqrt2pi = np.sqrt(2.0*np.pi)
    f_scale = max(1.0, float(np.max(amp)) / 4.0)
    _erf = scipy.special.erf

    def _residual(params):
        # Moving-Gaussian model (Veres et al. 2012): Gaussian cross-track x boxcar along-track.
        # x_m, y_m are pixel coordinates rotated into the along-track (x_m) and cross-track
        # (y_m) frame using the fixed track angle omega.  The along-track boxcar of length L
        # is expressed as the difference of two error functions, giving an analytically
        # integrated streak profile.  level_sum is the total integrated flux (not peak
        # amplitude); the factor 1/(2*sigma*sqrt(2*pi)*L) normalises the PSF volume to 1.
        level_sum, sigma, xo, yo, L = params
        x_m = (x_ind - xo) * cos_w + (y_ind - yo) * sin_w
        y_m = -(x_ind - xo) * sin_w + (y_ind - yo) * cos_w
        model = offset0 + (level_sum / (2.0*sigma * _sqrt2pi * L)) \
            * np.exp(-y_m**2 / (2.0*sigma**2)) \
            * (_erf((x_m + L * 0.5) / (sigma * _sqrt2))
               - _erf((x_m - L * 0.5) / (sigma * _sqrt2)))
        return (model - patch).ravel()

    # Parameter bounds: [level_sum, sigma, xo, yo, L].
    # ASTRA-inspired: tight sigma (+/-35% of initial) prevents the optimiser from fitting
    # background structure instead of the streak. Tight L (+/-50%) keeps the streak length
    # physically plausible. level_sum floored at 5% of initial estimate to reject dark fits.
    # L_tight (kinematic): single seed, bounds [0.5*L, 1.5*L] pinned to angular velocity.
    L_lower = max(0.5, L_clipped * 0.5)
    L_upper = L_clipped * 1.5
    lower = [max(1.0, level_sum0 * 0.05),
             max(0.3, sigma_clipped * 0.2),
             lo_x, lo_y, L_lower]
    upper = [level_sum0 * 12.0,
             sigma_clipped * 1.5,
             hi_x, hi_y, L_upper]
    # Guarantee upper > lower (degenerate patch can make sigma_clipped very small)
    upper[1] = max(upper[1], lower[1] + 0.1)
    upper[4] = max(upper[4], lower[4] + 0.5)

    # Baseline cost at the nominal initial guess. Any fit that fails to improve
    # on this is rejected because the optimizer escaped to a worse local minimum.
    p0_nominal = np.clip([level_sum0, sigma_clipped, xo0, yo0, L_clipped], lower, upper)
    initial_cost = 0.5 * float(np.sum(_residual(p0_nominal)**2))

    if L_tight:
        L_seeds = [L_clipped]
        sigma_seeds = [sigma_clipped, max(lower[1], sigma_clipped * 0.7)]
    else:
        # 3 sigma x 3 L seeds = 9 starting points; keeps the best-cost result.
        sigma_seeds = [sigma_clipped, max(lower[1], sigma_clipped * 0.7),
                       min(upper[1], sigma_clipped * 1.3)]
        L_seeds = [L_clipped, max(L_lower, L_clipped * 0.7), min(L_upper, L_clipped * 1.3)]

    # Seeds are ordered best-estimate first (sigma_clipped, L_clipped).  Exit as soon as
    # a seed produces physical parameters within max_shift; the common case for
    # well-exposed frames.  Remaining seeds are tried only when the first fails.
    best_res = None
    best_cost = np.inf
    found_valid = False

    for sigma_s in sigma_seeds:
        if found_valid:
            break
        for L_s in L_seeds:
            p0 = np.clip([level_sum0, sigma_s, xo0, yo0, L_s], lower, upper)
            try:
                res = opt.least_squares(_residual, p0, bounds=(lower, upper),
                                        max_nfev=max_nfev, method='trf',
                                        loss='soft_l1', f_scale=f_scale)
            except (ValueError, RuntimeError, FloatingPointError):
                continue
            if np.isfinite(res.cost) and res.cost < best_cost:
                best_cost = res.cost
                best_res = res
            # Early exit: first valid, in-range result wins.
            if best_res is not None:
                lf, sf, xof, yof, Lf = best_res.x
                if lf > 0 and sf > 0 and Lf > 0 and \
                        np.hypot(x_origin + xof - x_init, y_origin + yof - y_init) <= max_shift:
                    found_valid = True
                    break

    if best_res is None:
        return (None, None) if return_diagnostics else None

    # Reject fits with non-physical parameters.
    level_fit, sigma_fit, xo_fit, yo_fit, L_fit = best_res.x
    if level_fit <= 0 or sigma_fit <= 0 or L_fit <= 0:
        return (None, None) if return_diagnostics else None

    # Final shift guard: reject if the optimiser drifted past the allowed radius.
    x_fit = x_origin + xo_fit
    y_fit = y_origin + yo_fit
    if np.hypot(x_fit - x_init, y_fit - y_init) > max_shift:
        return (None, None) if return_diagnostics else None

    # Reject if the optimiser degraded the fit relative to the nominal initial guess.
    if best_res.cost > initial_cost:
        return (None, None) if return_diagnostics else None

    if return_diagnostics:
        diag = {
            'initial_cost': float(initial_cost),
            'best_cost': float(best_res.cost),
            'cost_ratio': float(best_res.cost / initial_cost) if initial_cost > 0 else float('inf'),
            'centroid_shift': float(np.hypot(x_fit - x_init, y_fit - y_init)),
            'L_fit': float(L_fit),
            'sigma_fit': float(sigma_fit),
            'level_sum_fit': float(level_fit),
            'L_at_lower': bool(abs(L_fit - lower[4]) < 0.02),
            'L_at_upper': bool(abs(L_fit - upper[4]) < 0.02),
            'sigma_at_lower': bool(abs(sigma_fit - lower[1]) < 0.02),
            'sigma_at_upper': bool(abs(sigma_fit - upper[1]) < 0.02),
        }
        return (float(x_fit), float(y_fit)), diag

    return float(x_fit), float(y_fit)


def fitMovingGaussianCentroid2D(img, x_init, y_init, omega, L_init,
                                sigma_init=2.0, max_shift=3.0, max_nfev=300, L_tight=False,
                                return_diagnostics=False):
    """Extract a track-aware patch and fit a moving Gaussian centroid.

    Computes the axis-aligned bounding box of the rotated streak envelope (with
    3-sigma cross-track padding) and passes the extracted patch to
    fitMovingGaussianCentroid2DPatch.

    Arguments:
        img: [ndarray] Background-subtracted image, shape (H, W).
        x_init: [float] Initial centroid X in global coords.
        y_init: [float] Initial centroid Y in global coords.
        omega: [float] Track angle in radians.
        L_init: [float] Along-track length estimate in pixels.

    Keyword arguments:
        sigma_init: [float] Initial cross-track sigma. 2.0 by default.
        max_shift: [float] Max centroid shift. 3.0 by default.
        max_nfev: [int] Max function evaluations per seed. 300 by default.
        L_tight: [bool] Passed through to fitMovingGaussianCentroid2DPatch. False by default.
        return_diagnostics: [bool] Passed through to fitMovingGaussianCentroid2DPatch. False by default.

    Return:
        tuple or None: (x_fit, y_fit) in global coords, or None if fit failed.
    """

    # The wrapper has no meaningful fallback if the seed centroid or track angle
    # is invalid, so fail before extracting a patch.
    if not (np.isfinite(x_init) and np.isfinite(y_init) and np.isfinite(omega)):
        return (None, None) if return_diagnostics else None

    # Normalize the dimensions used for the rotated streak envelope.
    nrows, ncols = img.shape
    sigma_use = max(0.5, float(sigma_init))
    L_use = max(1.0, float(L_init))

    # Convert the rotated streak envelope into an axis-aligned bounding box.
    L_half = L_use / 2.0 + 3.0*sigma_use
    cross_half = 3.0*sigma_use
    abs_cos = abs(np.cos(omega))
    abs_sin = abs(np.sin(omega))
    dx = L_half * abs_cos + cross_half * abs_sin
    dy = L_half * abs_sin + cross_half * abs_cos

    # Clamp the extracted patch to image bounds.
    x_min = max(0, int(x_init - dx) - 1)
    x_max = min(ncols - 1, int(x_init + dx) + 1)
    y_min = max(0, int(y_init - dy) - 1)
    y_max = min(nrows - 1, int(y_init + dy) + 1)

    # The moving Gaussian model needs a true 2D patch, even for edge detections.
    if (x_max - x_min + 1 < 3) or (y_max - y_min + 1 < 3):
        return (None, None) if return_diagnostics else None

    # Pass the crop and its global origin to the patch fitter.
    return fitMovingGaussianCentroid2DPatch(
        img[y_min:y_max + 1, x_min:x_max + 1], x_min, y_min, x_init, y_init,
        omega, L_init, sigma_init=sigma_init, max_shift=max_shift, max_nfev=max_nfev,
        L_tight=L_tight, return_diagnostics=return_diagnostics)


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
    rho = (dy*x0 - dx*y0 + x2*y1 - y2*x1)/np.sqrt(dy**2 + dx**2)
    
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



def mergeRansacLines(line_list, img_w, img_h, angle_thresh=15.0, dist_thresh_factor=1.0, 
    gap_thresh_factor=2.0, last_count=0):
    """ Merge similar RANSAC line segments across different frame windows using 3D space-time geometry.

    Each line segment is treated as a 3D line in (x, y, frame*velocity) space, where velocity
    (pixels/frame) converts the frame dimension to pixel-equivalent units. This prevents merging of 
    collinear but temporally separated tracks (e.g. two different meteors on the same spatial line 
    but at different times).

    When frame ranges overlap, only 2D spatial geometry is used (direction angle and perpendicular
    distance), because the frame ranges are time window boundaries - not the actual meteor duration -
    so velocity computed from spatial_length/frame_range would be meaningless.

    When frame ranges do NOT overlap, strict 3D space-time checks are applied to prevent merging 
    of collinear but temporally separate tracks.

    Merging criteria:
        1. Direction angles must be similar (2D when frames overlap, 3D otherwise)
        2. Midpoint-to-line perpendicular distance must be small (2D or 3D as above)
        3. 3D longitudinal gap must be small (segments overlap or are close in space-time)

    Arguments:
        line_list: [list] A list of [rho, theta, frame_min, frame_max, x1, y1, x2, y2] entries
            from the RANSAC line finder.
        img_w: [int] Image width in pixels.
        img_h: [int] Image height in pixels.

    Keyword arguments:
        angle_thresh: [float] Maximum angular difference (degrees) between direction vectors.
            Default 15.0.
        dist_thresh_factor: [float] Perpendicular distance threshold as a multiple of the 
            image diagonal/100. Default 1.0 (approx 22px for 1080p).
        gap_thresh_factor: [float] Maximum 3D longitudinal gap as a multiple of the image 
            diagonal/100. Default 2.0 (approx 44px for 1080p).
        last_count: [int] Used for recursion, default is 0 and it should be left as is!

    Return:
        final_list: [list] Merged list of [rho, theta, frame_min, frame_max, x1, y1, x2, y2].
    """

    # Return if less than 2 lines
    if len(line_list) < 2:
        return line_list

    # Compute thresholds based on image diagonal
    diag = np.sqrt(img_w**2 + img_h**2)
    perp_dist_thresh = dist_thresh_factor*diag/100.0
    gap_thresh = gap_thresh_factor*diag/100.0

    # Sort by frame_min for efficient processing
    line_list = sorted(line_list, key=lambda l: l[2])

    final_list = []
    paired_indices = []

    for i in range(len(line_list)):

        if i in paired_indices:
            continue

        found_pair = False

        rho1, theta1, fmin1, fmax1, x1a, y1a, x1b, y1b = line_list[i][:8]

        # Spatial length and velocity of segment 1
        len1_spatial = np.sqrt((x1b - x1a)**2 + (y1b - y1a)**2)
        if len1_spatial < 1e-9:
            final_list.append(list(line_list[i][:8]))
            continue
        frange1 = max(fmax1 - fmin1, 1)
        vel1 = len1_spatial/frange1  # pixels per frame

        for j in range(i + 1, len(line_list)):

            if j in paired_indices:
                continue

            rho2, theta2, fmin2, fmax2, x2a, y2a, x2b, y2b = line_list[j][:8]

            # Spatial length and velocity of segment 2
            len2_spatial = np.sqrt((x2b - x2a)**2 + (y2b - y2a)**2)
            if len2_spatial < 1e-9:
                continue
            frange2 = max(fmax2 - fmin2, 1)
            vel2 = len2_spatial/frange2

            # Determine if frame ranges overlap
            frames_overlap = (fmax1 >= fmin2) and (fmin1 <= fmax2)

            if frames_overlap:
                # Frame ranges overlap: use 2D spatial checks for direction and distance
                # (Frame ranges are window boundaries, not actual meteor duration, so velocity
                #  from spatial_length/frame_range is meaningless for 3D direction)

                # 2D spatial direction angle
                v1_2d = np.array([x1b - x1a, y1b - y1a], dtype=np.float64)
                v1_2d /= np.linalg.norm(v1_2d)
                v2_2d = np.array([x2b - x2a, y2b - y2a], dtype=np.float64)
                v2_2d_len = np.linalg.norm(v2_2d)
                if v2_2d_len < 1e-9:
                    continue
                v2_2d /= v2_2d_len

                cos_angle_2d = min(abs(np.dot(v1_2d, v2_2d)), 1.0)
                angle_diff = np.degrees(np.arccos(cos_angle_2d))
                if angle_diff > angle_thresh:
                    continue

                # 2D spatial perpendicular distance
                mid2x = (x2a + x2b)/2.0
                mid2y = (y2a + y2b)/2.0
                perp_dist = abs(v1_2d[0]*(mid2y - y1a) - v1_2d[1]*(mid2x - x1a))
                if perp_dist > perp_dist_thresh:
                    continue

                mid1x = (x1a + x1b)/2.0
                mid1y = (y1a + y1b)/2.0
                perp_dist2 = abs(v2_2d[0]*(mid1y - y2a) - v2_2d[1]*(mid1x - x2a))
                if perp_dist2 > perp_dist_thresh:
                    continue

                # --- Spatial gap/containment check for overlapping time windows ---
                # Project segment 2 onto segment 1's direction
                t1s = 0.0
                t1e = len1_spatial
                t2s = (x2a - x1a)*v1_2d[0] + (y2a - y1a)*v1_2d[1]
                t2e = (x2b - x1a)*v1_2d[0] + (y2b - y1a)*v1_2d[1]
                t2s_proj, t2e_proj = min(t2s, t2e), max(t2s, t2e)

                # Check for spatial gap
                if t2s_proj > t1e:
                    spatial_gap = t2s_proj - t1e
                elif t2e_proj < t1s:
                    spatial_gap = t1s - t2e_proj
                else:
                    spatial_gap = 0

                # Rule 1: If there's a spatial gap during overlapping time windows, reject if it's too large.
                # Tracks broken by noise may appear as two segments in the same window, so we allow 
                # a small gap up to gap_thresh.
                if spatial_gap > gap_thresh:
                    continue

            else:
                # Frame ranges do NOT overlap: use strict 3D space-time checks
                # This prevents merging of collinear but temporally separate tracks

                # Frame scale: average velocity converts frames to pixel-equivalent units
                frame_scale = (vel1 + vel2)/2.0
                if frame_scale < 1e-9:
                    frame_scale = 1.0

                # 3D points: (x, y, frame*frame_scale)
                p1a = np.array([x1a, y1a, fmin1*frame_scale])
                p1b = np.array([x1b, y1b, fmax1*frame_scale])
                p2a = np.array([x2a, y2a, fmin2*frame_scale])
                p2b = np.array([x2b, y2b, fmax2*frame_scale])

                # 3D direction angle
                d1 = p1b - p1a
                d1_len = np.linalg.norm(d1)
                if d1_len < 1e-9:
                    continue
                d1_unit = d1/d1_len

                d2 = p2b - p2a
                d2_len = np.linalg.norm(d2)
                if d2_len < 1e-9:
                    continue
                d2_unit = d2/d2_len

                cos_angle = min(abs(np.dot(d1_unit, d2_unit)), 1.0)
                angle_diff_3d = np.degrees(np.arccos(cos_angle))
                if angle_diff_3d > angle_thresh:
                    continue

                # 3D perpendicular distance
                mid2 = (p2a + p2b)/2.0
                rel = mid2 - p1a
                proj_along = np.dot(rel, d1_unit)
                perp_vec = rel - proj_along*d1_unit
                perp_dist_3d = np.linalg.norm(perp_vec)
                if perp_dist_3d > perp_dist_thresh:
                    continue

                mid1 = (p1a + p1b)/2.0
                rel2 = mid1 - p2a
                proj_along2 = np.dot(rel2, d2_unit)
                perp_vec2 = rel2 - proj_along2*d2_unit
                perp_dist2_3d = np.linalg.norm(perp_vec2)
                if perp_dist2_3d > perp_dist_thresh:
                    continue

                # 3D longitudinal gap check
                t1_start = 0.0
                t1_end = d1_len
                t2_start = np.dot(p2a - p1a, d1_unit)
                t2_end = np.dot(p2b - p1a, d1_unit)

                t2_min = min(t2_start, t2_end)
                t2_max = max(t2_start, t2_end)

                if t2_min > t1_end:
                    gap = t2_min - t1_end
                elif t2_max < t1_start:
                    gap = t1_start - t2_max
                else:
                    gap = 0

                if gap > gap_thresh:
                    continue

            # --- Merge! ---
            paired_indices.append(i)
            paired_indices.append(j)

            # Merged frame range
            new_fmin = min(fmin1, fmin2)
            new_fmax = max(fmax1, fmax2)

            # Extend spatial endpoints using 2D projection along segment 1's spatial direction
            vx1 = (x1b - x1a)/len1_spatial
            vy1 = (y1b - y1a)/len1_spatial
            t_s1 = 0.0
            t_e1 = len1_spatial
            t_s2 = (x2a - x1a)*vx1 + (y2a - y1a)*vy1
            t_e2 = (x2b - x1a)*vx1 + (y2b - y1a)*vy1
            new_t_min = min(t_s1, t_e1, t_s2, t_e2)
            new_t_max = max(t_s1, t_e1, t_s2, t_e2)

            new_x1 = x1a + vx1*new_t_min
            new_y1 = y1a + vy1*new_t_min
            new_x2 = x1a + vx1*new_t_max
            new_y2 = y1a + vy1*new_t_max

            # Recompute rho, theta from the new endpoints
            new_rho, new_theta = SequentialRANSAC.getPolarLine(new_x1, new_y1, new_x2, new_y2, 
                                                               img_w, img_h)

            final_list.append([new_rho, new_theta, new_fmin, new_fmax, 
                               new_x1, new_y1, new_x2, new_y2])

            found_pair = True
            break

        # If no pair found, keep the original line
        if not found_pair:
            final_list.append(list(line_list[i][:8]))

    # Use recursion until the number of lines stabilizes
    if len(final_list) != last_count:
        final_list = mergeRansacLines(final_list, img_w, img_h, angle_thresh, dist_thresh_factor,
                                      gap_thresh_factor, len(final_list))

    return final_list



def merge3DLines(line_list, img_w, img_h, dist_thresh_factor=2.0, last_count=0, dist_thresh=None):
    """ Merge essentially duplicate 3D lines that overlap in time by verifying their kinematics.
    
    Arguments:
        line_list: [list] A list of lines found by grouping3D algorithm.
        img_w: [int] Image width in pixels.
        img_h: [int] Image height in pixels.

    Keyword arguments:
        dist_thresh_factor: [float] Maximum physical gap limit based on image diagonal, 
            allows joining of closely parallel tracks.
        last_count: [int] Used for recursion, default is 0 and it should be left as is!
        dist_thresh: [float] Maximum distance between the lines (px) at the beginning and the end of their
            common frames, instead of the one given by dist_thresh_factor. None by default.
    
    Return:
        final_list: [list] A list of merged lines.
    """

    # Return if less than 2 lines
    if len(line_list) < 2:
        return line_list

    diag = (img_w**2 + img_h**2)**0.5
    spatial_dist_thresh = dist_thresh_factor * diag / 100.0
    if dist_thresh is not None:
        spatial_dist_thresh = dist_thresh

    final_list = []
    paired_indices = set()

    # Function to extract expected 2D spatial pos from line parameters at given frame
    def get_pos(dl, f):
        p1 = dl[0]
        p2 = dl[1]
        df = p2[2] - p1[2]
        if abs(df) < 1e-6:
            return [p1[0], p1[1]]
        t = (f - p1[2]) / df
        x = p1[0] + t * (p2[0] - p1[0])
        y = p1[1] + t * (p2[1] - p1[1])
        import numpy as np
        return np.array([x, y])

    import numpy as np
    for i in range(len(line_list)):
        if i in paired_indices:
            continue

        L1 = line_list[i]
        L1_fmin, L1_fmax = L1[4], L1[5]
        found_pair = False

        for j in range(i + 1, len(line_list)):
            if j in paired_indices:
                continue

            L2 = line_list[j]
            L2_fmin, L2_fmax = L2[4], L2[5]

            # 1. Temporal Overlap Check
            overlap_fmin = max(L1_fmin, L2_fmin)
            overlap_fmax = min(L1_fmax, L2_fmax)

            # The lines of the same object overlap for most of their time, a line which only touches the
            #   end of another one is another object (or a part of it which doesn't follow the line)
            min_overlap = 0.5*min(L1_fmax - L1_fmin, L2_fmax - L2_fmin)

            if overlap_fmax - overlap_fmin >= min_overlap:
                # They overlap in time. Check spatial distance during this overlapping window.
                pos1_start = get_pos(L1, overlap_fmin)
                pos2_start = get_pos(L2, overlap_fmin)
                dist_start = np.linalg.norm(np.array(pos1_start) - np.array(pos2_start))

                pos1_end = get_pos(L1, overlap_fmax)
                pos2_end = get_pos(L2, overlap_fmax)
                dist_end = np.linalg.norm(np.array(pos1_end) - np.array(pos2_end))

                if dist_start < spatial_dist_thresh and dist_end < spatial_dist_thresh:
                    paired_indices.add(i)
                    paired_indices.add(j)
                    found_pair = True
                    
                    # Merge L2 into L1
                    all_points = [L1[0], L1[1], L2[0], L2[1]]
                    # Find min f and max f points
                    min_idx = np.argmin([p[2] for p in all_points])
                    max_idx = np.argmax([p[2] for p in all_points])
                    
                    merged_line = [
                        all_points[min_idx], 
                        all_points[max_idx], 
                        max(L1[2], L2[2]), 
                        max(L1[3], L2[3]), 
                        min(L1_fmin, L2_fmin), 
                        max(L1_fmax, L2_fmax)
                    ]
                    final_list.append(merged_line)
                    break
        
        if not found_pair:
            final_list.append(L1)

    # Use recursion until the number of lines stabilizes
    if len(final_list) != last_count:
        final_list = merge3DLines(final_list, img_w, img_h, dist_thresh_factor, len(final_list),
            dist_thresh=dist_thresh)

    return final_list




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
    mask=None, flat_struct=None, dark=None, debug=False, kht_cluster_min_size=9, kht_cluster_min_deviation=2, \
    kht_delta=0.1, kht_kernel_min_height=0.004, kht_n_sigmas=1, kht_morph_ops=[1, 2, 3, 4, 1], \
    line_finder_algorithm='kht', ransac_max_lines=10, ransac_min_pixels=10, ransac_distance_thresh=2.0, \
    ransac_min_line_length=20.0, ransac_max_gap=20.0, frame_range=None, border=5, config=None,
    window_points=None, diagnostics=None):
    """ Get (rho, phi) pairs for each meteor present on the image using KHT.

    Arguments:
        img_handle: [FrameInterface instance] Object with common interface to various input formats.
        k1: [float] weight parameter for the standard deviation during thresholding
        j1: [float] absolute threshold above average during thresholding
        time_slide: [int] subdivision size of the time axis (256 will be divided into 256/time_slide parts)
        time_window_size: [int] size of the time window which will be slided over the time axis
        max_lines: [int] maximum number of lines to find by KHT
        max_white_ratio: [float] max ratio between write and all pixels after thresholding

    Keyword arguments:
        mask: [MaskStruct] Mask structure.
        flat_struct: [FlatStruct] Flat frame structure.
        dark: [ndarray] Dark frame.
        debug: [bool] If True, print debug information and show debug images.
        kht_cluster_min_size: [int] Minimum cluster size for KHT.
        kht_cluster_min_deviation: [float] Minimum cluster deviation for KHT.
        kht_delta: [float] Delta parameter for KHT.
        kht_kernel_min_height: [float] Minimum kernel height for KHT.
        kht_n_sigmas: [float] Number of sigmas for KHT.
        kht_morph_ops: [list] List of morphological operations to apply before line detection.
        line_finder_algorithm: [str] Algorithm to use for line finding: 'kht' or 'ransac'.
        ransac_max_lines: [int] Maximum number of lines to find with RANSAC.
        ransac_min_pixels: [int] Minimum number of inlier pixels per line for RANSAC.
        ransac_distance_thresh: [float] Maximum perpendicular distance (px) from the line for RANSAC
            inlier classification.
        ransac_min_line_length: [float] Minimum length of a line segment in pixels for RANSAC.
        ransac_max_gap: [float] Maximum gap (px) allowed within a line segment for RANSAC.

        frame_range: [tuple] Optional (start_frame, end_frame) to restrict detection to a range of frames.
            If given, only frame chunks overlapping this range will be processed. The end frame will be 
            padded up to the next time_window_size boundary.
        border: [int] Number of pixels to mask out from the border of the image.
        window_points: [list] If a list is given and the input is not an FF file, the threshold passers of
            every time window are appended to it as WindowPoints, with the frame in which each pixel peaked.
            They are used to search for lines in 3D without reading the frames again.
        diagnostics: [dict] If given, the white ratio checks are recorded in it: 'white_ratio_checks'
            and 'white_ratio_rejections' count the checks and the skipped images (one check per FF, or
            one per time window for other inputs), 'white_ratio_max' is the largest ratio seen, and
            'maxpixel_excess_median' and 'stdpixel_median' describe the noise floor of the first
            skipped image. None by default.

    Return:
        [list] A list of all found lines. Each entry is [rho, theta, frame_min, frame_max] for KHT,
            or [rho, theta, frame_min, frame_max, x_start, y_start, x_end, y_end] for RANSAC.
    """

    line_results = []


    # If the input is a single FF file, threshold the image right away
    if img_handle.input_type == 'ff':

        # Threshold the FF
        ff_thresh = thresholdFF(img_handle.ff, k1, j1, mask=mask, border=border)

        # # Show thresholded image
        # showImage("thresholded ALL", ff_thresh, convert_to_uint8=True)

        # Check if there are too many threshold passers, if so report that no lines were found
        if not checkWhiteRatio(ff_thresh, img_handle.ff, max_white_ratio, diagnostics=diagnostics):
            return line_results


    # Determine the frame range to process
    if frame_range is not None:
        range_start, range_end = frame_range
        # Pad the end frame up to the next time_window_size boundary
        range_end = int(np.ceil(range_end/time_window_size)*time_window_size)
        range_end = min(range_end, img_handle.total_frames)
    else:
        range_start = 0
        range_end = img_handle.total_frames

    # Convert the frame range bounds into sliding time window indices
    total_windows = max(0, int(np.ceil(img_handle.total_frames/time_slide)) - 1)
    if frame_range is not None:
        first_window = max(0, int(np.ceil((range_start - time_window_size)/float(time_slide))))
        last_window = min(total_windows - 1, int(np.floor(range_end/float(time_slide))))
    else:
        first_window = 0
        last_window = total_windows - 1

    # Subdivide the image by time into overlapping parts (decreases noise when searching for meteors)
    for i in range(first_window, last_window + 1):

        frame_min = i*time_slide
        frame_max = i*time_slide + time_window_size

        # Skip chunks outside the requested frame range
        if frame_range is not None:
            if frame_max < range_start or frame_min > range_end:
                continue


        # If an FF file is used
        if img_handle.input_type == 'ff':
            
            # Select the time range of the thresholded image
            img_thresh = FFfile.selectFFFrames(ff_thresh, img_handle.ff, frame_min, frame_max)


        # If not, load a range of frames and threshold it
        else:

            # Load the frame chunk
            t1 = time()
            img_handle.loadChunk(first_frame=frame_min, read_nframes=(frame_max - frame_min + 1))

            logDebug('Time to load chunk of {:g} frames: {:.2f} s'.format(frame_max - frame_min + 1, time() - t1))

            # If making the synthetic FF has failed, skip it
            if not img_handle.ff.successful:
                logDebug('Skipped frame range due to failed synthetic FF generation: frames {:g} to {:g}'.format(\
                    frame_min, frame_max))
                continue

            # Print the time
            logDebug("Frame: {:g}, Time: {:s}".format(frame_min, str(img_handle.currentTime(dt_obj=True))))

            # Apply the mask, dark, flat
            img_handle = preprocessFF(img_handle, mask, flat_struct, dark)

            # Threshold the frame chunk
            img_thresh = thresholdFF(img_handle.ff, k1, j1, mask=mask, mask_ave_bright=True, border=border)

            # Check if there are too many threshold passers, if so report that no lines were found
            if not checkWhiteRatio(img_thresh, img_handle.ff, max_white_ratio, diagnostics=diagnostics):
                continue

            # Keep the threshold passers with the frame in which they peaked, as the points of an FF file
            if window_points is not None:
                window_points.append(windowPoints(img_handle.ff, img_thresh, frame_min, frame_max))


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

            # showImage(str(frame_min) + "-" + str(frame_max) + " threshold", np.concatenate(
            #         (
            #             maxpixel_autolevel,
            #             img_thresh.astype(maxpix_img.dtype)*(2**(maxpix_img.itemsize*8) - 1)
            #         ), axis=1)
            #     )

            ###


        # # Show maxpixel of the thresholded part
        # mask = np.zeros(shape=img.shape)
        # mask[np.where(img)] = 1
        # showImage('thresh max', ff.maxpixel*mask, convert_to_uint8=True)

        ### Apply morphological operations to prepare the image for KHT

        # Morphological operations:
            # 1 - clean (Remove lonely pixels)
            # 2 - bridge (Connect close pixels)
            # 3 - close (Close surrounded pixels)
            # 4 - thin (Thin all lines to 1px width)
        img_morph = morph.morphApply(img_thresh, kht_morph_ops)


        # if debug:
        #     # Show morphed image
        #     showImage(str(frame_min) + "-" + str(frame_max) + " morph", img_morph, convert_to_uint8=True)


        # Get image shape
        w, h = img_morph.shape[1], img_morph.shape[0]

        # Convert the image to feed it into the KHT (C-contiguous uint8, 0 or 255)
        img_flatten = np.ascontiguousarray((img_morph.flatten().astype(np.int16)*255).astype(np.uint8))

        # Predefine the line output
        lines = np.empty((max_lines, 2), np.double)

        # Parameter checking to ensure types are correct, the KHT module needs specific types
        kht_cluster_min_size = int(kht_cluster_min_size)
        kht_cluster_min_deviation = float(kht_cluster_min_deviation)
        kht_delta = float(kht_delta)
        kht_kernel_min_height = float(kht_kernel_min_height)
        kht_n_sigmas = float(kht_n_sigmas)

        # Use line segment RANSAC instead of Kernel-based Hough Transform
        if line_finder_algorithm == 'ransac':
            
            # Run Sequential RANSAC
            ransac_lines = SequentialRANSAC.findLines(img_morph, ransac_max_lines, ransac_min_pixels, \
                ransac_distance_thresh, ransac_min_line_length, ransac_max_gap, debug=debug)
            
            lines = np.array(ransac_lines)

        else:

            # The compiled KHT module is imported only when it is used (after pyximport is registered at the top of
            #   the module, so it can be rebuilt), the RANSAC line finder works without it
            from RMS.Routines import Kht

            # Call the KHT line finding
            # Parameters: cluster_min_size (px), cluster_min_deviation, delta, kernel_min_height, n_sigmas
            length = Kht.khtLineDetection(lines, img_flatten, w, h, max_lines, kht_cluster_min_size, \
                kht_cluster_min_deviation, kht_delta, kht_kernel_min_height, kht_n_sigmas)
            
            # Cut the line array to the number of found lines
            lines = lines[:length]


        # Skip further operations if there are no lines
        frame_lines = []
        if lines.any():
            for line in lines:
                
                # Check if line contains extent info (only for RANSAC)
                if len(line) == 6:
                     rho, theta, x1, y1, x2, y2 = line
                     line_entry = [rho, theta, frame_min, frame_max, x1, y1, x2, y2]
                else:
                    # KHT returns 2 values (rho, theta)
                    rho = line[0]
                    theta = line[1]
                    line_entry = [rho, theta, frame_min, frame_max]
                
                line_results.append(line_entry)
                frame_lines.append(line_entry)

        if debug:
        #if False:
            # Create a summary image showing: 
            # a) Raw stack,
            # b) Thresholded stack, 
            # c) Morphological operations result, 
            # d) KHT lines
            # Merge the lines on the frame for plotting purposes
            plot_lines_list = frame_lines
            if line_finder_algorithm == 'ransac':
                 plot_lines_list = mergeRansacLines(frame_lines, img_handle.ff.ncols, img_handle.ff.nrows)
            else:
                 plot_lines_list = mergeLines(frame_lines, config.line_min_dist, img_handle.ff.ncols, img_handle.ff.nrows)

            # Fill in the summary image (2x2 grid)
            # Initialize as 3-channel BGR
            img_summary = np.zeros((img_handle.ff.nrows*2, img_handle.ff.ncols*2, 3), dtype=np.uint8)

            # Top-Left: Maxpixel (Auto-leveled, same as plotLines)
            mp_img = np.copy(maxpix_img)
            min_lvl = np.percentile(mp_img[2:], 1)
            max_lvl = np.percentile(mp_img[2:], 99.0)
            if mp_img.dtype == np.uint8:
                mp_img = Image.adjustLevels(mp_img, min_lvl, 1.0, max_lvl)
            else:
                # Clip and scale to 8-bit (same as plotLines for 16-bit images)
                mp_img = np.clip(mp_img, min_lvl, max_lvl)
                mp_img = ((mp_img - min_lvl)/(max_lvl - min_lvl)*255).astype(np.uint8)

            # Convert to BGR if grayscale
            mp_bgr = mp_img
            if len(mp_bgr.shape) == 2:
                mp_bgr = cv2.cvtColor(mp_bgr, cv2.COLOR_GRAY2BGR)
            img_summary[:img_handle.ff.nrows, 0:img_handle.ff.ncols] = mp_bgr

            # Top-Right: Thresholded
            # Convert to BGR
            thresh_bgr = img_thresh.astype(maxpix_img.dtype)*(2**(maxpix_img.itemsize*8) - 1)
            if len(thresh_bgr.shape) == 2:
                thresh_bgr = cv2.cvtColor(thresh_bgr, cv2.COLOR_GRAY2BGR)
            img_summary[:img_handle.ff.nrows, img_handle.ff.ncols:img_handle.ff.ncols*2] = thresh_bgr

            # Bottom-Left: Morph
            # Convert to BGR
            morph_bgr = img_morph.astype(np.uint8)*255
            if len(morph_bgr.shape) == 2:
                morph_bgr = cv2.cvtColor(morph_bgr, cv2.COLOR_GRAY2BGR)
            img_summary[img_handle.ff.nrows:img_handle.ff.nrows*2, 0:img_handle.ff.ncols] = morph_bgr

            # Bottom-Right: KHT/RANSAC Lines (Already BGR from plotLines)
            img_summary[img_handle.ff.nrows:img_handle.ff.nrows*2, img_handle.ff.ncols:img_handle.ff.ncols*2] = \
                plotLines(img_handle.ff, plot_lines_list, show_image=False)

            showImage(str(frame_min) + "-" + str(frame_max), img_summary)

    return line_results


def filterCentroids(centroids, centroid_max_deviation, max_distance, debug=False, 
        filter_frame_gaps=True):
    """ Check for linearity in centroid data and reject the points which are too far off. 

    Arguments:
        centroids: [list] a list of [frame, seq, X, Y, level, ...] centroid coordinates
        centroid_max_deviation: [float] max deviation from the fitted line, centroids above this get rejected
        max_distance: [float] max distance between 2 ends of centroid chains which connects them
        debug: [bool] If True, show a debug plot of all centroids and rejections.
        filter_frame_gaps: [bool] If True, filter out centroids with large frame gaps at the edges.
    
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
        logDebug('filterCentroids: Only {:g} centroids, skipping filtering'.format(len(centroids)))
        return centroids

    centroids_array = np.array(centroids).astype(np.float64)
    logDebug('filterCentroids: Input {:g} centroids, frame range {:.1f} - {:.1f}'.format(
        len(centroids_array), centroids_array[0,0], centroids_array[-1,0]))

    # Filter centroids of frame gaps
    if filter_frame_gaps:
        centroids_array = _filterFrameGaps(centroids_array)
        logDebug('filterCentroids: After frame gap filtering: {:g} centroids'.format(len(centroids_array)))
    else:
        logDebug('filterCentroids: Frame gap filtering disabled')

    # Skip centroid correction if there are not enough centroids
    if len(centroids_array) < 3:
        logDebug('filterCentroids: Too few centroids after frame gap filter, returning {:g}'.format(
            len(centroids_array)))
        return centroids_array.tolist()

        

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
    logDebug('filterCentroids: Median deviation from line: {:.3f} px'.format(mean_deviation))

    # Take points with satisfactory deviation
    good_centroid_indices = np.where(np.logical_not(point_deviations > mean_deviation*centroid_max_deviation + 1))
    filtered_centroids = centroids_array[good_centroid_indices].tolist()
    logDebug('filterCentroids: After deviation filtering: {:g}/{:g} centroids kept (max_dev={:.1f})'.format(
        len(filtered_centroids), len(centroids_array), centroid_max_deviation))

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

    # Log chain information
    chain_lengths = [len(chain) for chain in filtered_chains]
    logDebug('filterCentroids: Chain splitting found {:g} chains, lengths: {:s}'.format(
        len(filtered_chains), str(chain_lengths)))

    # Choose the chain with the greatest length
    max_chain_length = max(chain_lengths)

    best_chain = filtered_chains[chain_lengths.index(max_chain_length)]
    logDebug('filterCentroids: Selected longest chain with {:g} centroids (frame {:.1f} - {:.1f})'.format(
        len(best_chain), best_chain[0][0], best_chain[-1][0]))


    # Debug plot showing all centroids and rejections
    if debug:

        all_centroids = np.array(centroids).astype(np.float64)
        best_chain_arr = np.array(best_chain)

        # Identify rejected centroids at each stage
        # Frame gap rejected: in original but not in centroids_array after gap filter
        gap_rejected_mask = np.ones(len(all_centroids), dtype=bool)
        for ca in centroids_array:
            dists = np.abs(all_centroids[:, 0] - ca[0]) + np.abs(all_centroids[:, 2] - ca[2])
            match = np.argmin(dists)
            if dists[match] < 0.01:
                gap_rejected_mask[match] = False
        gap_rejected = all_centroids[gap_rejected_mask]

        # Deviation rejected: in centroids_array but not in filtered_centroids
        filtered_arr = np.array(filtered_centroids)
        dev_rejected_mask = np.ones(len(centroids_array), dtype=bool)
        for fc in filtered_arr:
            dists = np.abs(centroids_array[:, 0] - fc[0]) + np.abs(centroids_array[:, 2] - fc[2])
            match = np.argmin(dists)
            if dists[match] < 0.01:
                dev_rejected_mask[match] = False
        dev_rejected = centroids_array[dev_rejected_mask]

        # Chain rejected: in filtered_centroids but not in best_chain
        chain_rejected_mask = np.ones(len(filtered_arr), dtype=bool)
        for bc in best_chain_arr:
            dists = np.abs(filtered_arr[:, 0] - bc[0]) + np.abs(filtered_arr[:, 2] - bc[2])
            match = np.argmin(dists)
            if dists[match] < 0.01:
                chain_rejected_mask[match] = False
        chain_rejected = filtered_arr[chain_rejected_mask]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

        # --- X,Y spatial plot ---
        ax1.plot(all_centroids[:, 2], all_centroids[:, 3], '.', color='lightgray', 
                markersize=4, label='All ({:g})'.format(len(all_centroids)))

        if len(gap_rejected):
            ax1.plot(gap_rejected[:, 2], gap_rejected[:, 3], 'x', color='red', 
                    markersize=6, label='Frame gap ({:g})'.format(len(gap_rejected)))
        if len(dev_rejected):
            ax1.plot(dev_rejected[:, 2], dev_rejected[:, 3], 'x', color='orange', 
                    markersize=6, label='Deviation ({:g})'.format(len(dev_rejected)))
        if len(chain_rejected):
            ax1.plot(chain_rejected[:, 2], chain_rejected[:, 3], 'x', color='blue', 
                    markersize=6, label='Other chain ({:g})'.format(len(chain_rejected)))

        ax1.plot(best_chain_arr[:, 2], best_chain_arr[:, 3], 'o', color='lime', 
                markersize=3, label='Selected ({:g})'.format(len(best_chain_arr)))

        ax1.set_xlabel('X (px)')
        ax1.set_ylabel('Y (px)')
        ax1.set_title('Centroid Filtering - Spatial')
        ax1.legend(fontsize=8)
        ax1.set_aspect('equal')
        ax1.invert_yaxis()

        # --- Frame vs X/Y progression ---
        ax2.plot(all_centroids[:, 0], all_centroids[:, 2], '.', color='lightgray', markersize=3)
        ax2.plot(best_chain_arr[:, 0], best_chain_arr[:, 2], 'o', color='lime', markersize=3, 
                label='X selected')

        if len(gap_rejected):
            ax2.plot(gap_rejected[:, 0], gap_rejected[:, 2], 'x', color='red', markersize=5)
        if len(dev_rejected):
            ax2.plot(dev_rejected[:, 0], dev_rejected[:, 2], 'x', color='orange', markersize=5)
        if len(chain_rejected):
            ax2.plot(chain_rejected[:, 0], chain_rejected[:, 2], 'x', color='blue', markersize=5)

        # Plot fitted line
        fr_range = np.array([centroids_array[0, 0], centroids_array[-1, 0]])
        ax2.plot(fr_range, mX*fr_range + cX, '--', color='green', linewidth=1, label='LSQ fit')

        ax2.set_xlabel('Frame')
        ax2.set_ylabel('X (px)')
        ax2.set_title('Frame vs X Progression')
        ax2.legend(fontsize=8)

        fig.suptitle('filterCentroids Debug', fontsize=12)
        fig.tight_layout()
        plt.show()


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


def showImage(name, img, convert_to_uint8=False):
    """ 
    Show the given image using matplotlib, mimicking cv2.imshow behavior.
    Closes on 'Space' or 'Enter'. Exits program on 'Ctrl+C'.
    """

    if convert_to_uint8:
        img_to_show = img.astype(np.uint8)*255
    else:
        img_to_show = img

    img_height, img_width = img_to_show.shape[:2]

    # Setup figure without toolbar
    plt.rcParams['toolbar'] = 'None' 
    fig, ax = plt.subplots()

    # Set Dark Background
    dark_gray = '#2A2A2A'  # slightly lighter than pure black for contrast
    fig.patch.set_facecolor(dark_gray)
    ax.set_facecolor(dark_gray)
    
    # Set window title
    manager = fig.canvas.manager
    if manager is not None:
        manager.set_window_title(name)

    # Configure Axes
    ax.axis('off')
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1) # No margins

    # Set appropriate aspect and display
    if img_to_show.ndim == 2:
        ax.imshow(img_to_show, cmap='gray', interpolation='nearest')
    elif img_to_show.ndim == 3 and img_to_show.shape[2] == 3:
        # Assume BGR if 3 channel, convert to RGB for matplotlib
        ax.imshow(cv2.cvtColor(img_to_show, cv2.COLOR_BGR2RGB), interpolation='nearest')
    else:
        ax.imshow(img_to_show, interpolation='nearest')

    # Handle DPI scaling for accurate window size if possible
    dpi = fig.dpi
    fig.set_size_inches(img_width/dpi, img_height/dpi, forward=True)

    # Mutable state to track exit condition across the inner function scope
    state = {'exit_program': False}

    def _on_key(event):
        # Check specifically for desired keys. 
        # Matplotlib standardizes these names across backends.
        if event.key in [' ', 'enter']:
            plt.close(fig)
        elif event.key == 'ctrl+c':
            state['exit_program'] = True
            plt.close(fig)
        # Any other key is ignored by this handler

    # Connect the handler
    fig.canvas.mpl_connect('key_press_event', _on_key)

    # Display and block until closed. 
    # This allows standard OS window management (changing focus) to work correctly.
    plt.show(block=True)

    # Check if we need to kill the whole program
    if state['exit_program']:
        raise KeyboardInterrupt
    

def showAutoLevels(img):

    # Auto levels
    min_lvl = np.percentile(img[2:], 1)
    max_lvl = np.percentile(img[2:], 99.0)

    # Adjust levels
    img_autolevel = Image.adjustLevels(img, min_lvl, 1.0, max_lvl)

    plt.imshow(img_autolevel, cmap='gray')
    plt.show()

    ###



def showDetectionSummary(results_list, config):
    """ Show a summary of all detections, 6 per figure page, using matplotlib subplots.

    Each subplot shows the maxpixel image (auto-leveled) cropped around the detection, with the 
    centroid track drawn in yellow.

    Arguments:
        results_list: [list] List of [ff_file_name, meteor_no, rho, theta, centroids, maxpixel] entries.
            centroids columns: [frame, X, Y, level, ...] (non-asgard) or [frame, seq, X, Y, level, ...] (asgard).
            maxpixel: [ndarray] The maxpixel image from the FF file.
        config: [config object] Configuration object.
    """

    if not results_list:
        print("No detections to summarize.")
        return

    # Number of detections per figure page
    n_per_page = 6
    n_cols = 3
    n_rows = 2

    # Group results into pages
    for page_start in range(0, len(results_list), n_per_page):
        page_items = results_list[page_start:page_start + n_per_page]

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 10))
        axes = axes.flatten()

        for idx, ax in enumerate(axes):

            if idx < len(page_items):
                ff_name, meteor_no, rho, theta, centroids, maxpixel = page_items[idx]

                # Extract x, y from centroids
                # Raw format: [frame, seq, X, Y, intensity, bg_intensity, snr, saturated_count]
                # Asgard keeps seq:     8 cols: [frame, seq, X, Y, intensity, ...]
                # Non-asgard deletes seq: 7 cols: [frame, X, Y, intensity, ...]
                if centroids.shape[1] >= 8:
                    # Asgard format: seq is column 1
                    cx = centroids[:, 2]
                    cy = centroids[:, 3]
                else:
                    # Non-asgard: seq was deleted, X=col1, Y=col2
                    cx = centroids[:, 1]
                    cy = centroids[:, 2]

                # Compute crop region around the detection with padding
                img_h, img_w = maxpixel.shape[:2]
                pad = 50

                # Compute the bounding box of centroids
                cx_min, cx_max = np.min(cx), np.max(cx)
                cy_min, cy_max = np.min(cy), np.max(cy)

                # Ensure a minimum crop size so very narrow tracks are still visible
                min_crop_size = 200
                cx_center = (cx_min + cx_max)/2.0
                cy_center = (cy_min + cy_max)/2.0
                half_w = max((cx_max - cx_min)/2.0 + pad, min_crop_size/2.0)
                half_h = max((cy_max - cy_min)/2.0 + pad, min_crop_size/2.0)

                x_min = max(0, int(cx_center - half_w))
                x_max = min(img_w, int(cx_center + half_w))
                y_min = max(0, int(cy_center - half_h))
                y_max = min(img_h, int(cy_center + half_h))

                # Crop the maxpixel image
                crop = maxpixel[y_min:y_max, x_min:x_max].copy()

                # Auto-level the crop
                if crop.size > 0:
                    min_lvl = np.percentile(crop, 1)
                    max_lvl = np.percentile(crop, 99.5)
                    if max_lvl > min_lvl:
                        crop = np.clip(crop, min_lvl, max_lvl)
                        crop = ((crop - min_lvl)/(max_lvl - min_lvl)*255).astype(np.uint8)
                    else:
                        crop = np.zeros_like(crop, dtype=np.uint8)

                # Show the cropped maxpixel as background
                ax.imshow(crop, cmap='gray', aspect='auto', 
                          extent=[x_min, x_max, y_max, y_min])

                # Draw centroid track as yellow line on top
                ax.plot(cx, cy, '-', color='yellow', linewidth=2, alpha=0.8)

                # Mark start (green) and end (red)
                ax.plot(cx[0], cy[0], 'o', color='lime', markersize=6, zorder=5)
                ax.plot(cx[-1], cy[-1], 's', color='red', markersize=6, zorder=5)

                ax.set_title("{:s} #{:g}".format(os.path.basename(ff_name), meteor_no), fontsize=9)
                ax.set_xlim(x_min, x_max)
                ax.set_ylim(y_max, y_min)  # inverted y
                ax.tick_params(labelsize=7)

            else:
                ax.axis('off')

        fig.suptitle("Detection Summary (Page {:d}/{:d})".format(
            page_start // n_per_page + 1,
            (len(results_list) + n_per_page - 1) // n_per_page),
            fontsize=14)
        fig.tight_layout()
        plt.show()



def plotLines(ff, line_list, show_image=True):
    """ Plot lines on the image.
    """

    img = np.copy(ff.maxpixel)

    # Auto adjust levels
    min_lvl = np.percentile(img[2:], 1)
    max_lvl = np.percentile(img[2:], 99.0)

    # If the image is 8, bit
    if img.dtype == np.uint8:

        # Adjust levels
        img = Image.adjustLevels(img, min_lvl, 1.0, max_lvl)

    else:
        # Squish into 8-bit (clip bright values)
        img = np.clip(img, min_lvl, max_lvl)
        img = (img - min_lvl)/(max_lvl - min_lvl)*255
        img = img.astype(np.uint8)



    hh = img.shape[0]/2.0
    hw = img.shape[1]/2.0

    # Convert to color to support colored markers
    if len(img.shape) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    # Compute max level for color scaling (assuming 8-bit or 16-bit)
    # If 16-bit, colors might need scaling or we just use max_lvl
    # cv2.line expects color to match depth.
    # If image is 16-bit, max_lvl is 65535.
    
    # Create overlay for transparency
    overlay = img.copy()

    for line in line_list:
        
        if len(line) >= 8:
            # RANSAC line with extent
            # [rho, theta, frame_min, frame_max, x1, y1, x2, y2]
            rho, theta, _, _, x1, y1, x2, y2 = line[:8]
            
            # Draw segment (thick, semi-transparent)
            # Yellow color in BGR: (0, max_lvl, max_lvl)
            cv2.line(overlay, (int(x1), int(y1)), (int(x2), int(y2)), (0, max_lvl, max_lvl), 5)
            
        else:
            # Standard infinite line (Magenta)
            rho, theta, frame_min, frame_max = line[:4]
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
            
    # Apply transparency
    alpha = 0.5
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
    
    if show_image:
        showImage("KHT", img)

    return img




def show3DCloud(ff, xs, ys, zs, detected_line=None, stripe_points=None, config=None,
    all_detected_lines=None):
    """ Shows 3D point cloud of stripe points with all detected lines overlaid.

    Arguments:
        ff: [FF object] FF file object.
        xs, ys, zs: [ndarrays] Point cloud coordinates.

    Keyword arguments:
        detected_line: [list] The chosen best-fit line. Format: [(x1,y1,z1), (x2,y2,z2), ...].
        stripe_points: [ndarray] All stripe points (used to extract points for the chosen line).
        config: [config object] Configuration object.
        all_detected_lines: [list] All candidate lines from find3DLines to plot. None by default.
    """

    if detected_line is None:
        detected_line = []

    logDebug('points: ', len(xs))

    # Plot points in 3D
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')

    ax.scatter(xs, ys, zs, s=5, alpha=0.3, c='tab:blue')

    # Colours for candidate lines (distinct from the chosen line's red)
    line_colors = ['tab:orange', 'tab:green', 'tab:purple', 'tab:cyan',
                   'tab:olive', 'tab:pink', 'tab:brown']

    # Plot ALL detected lines with distinct colours and numbered labels
    if all_detected_lines:
        for idx_dl, dl in enumerate(all_detected_lines):
            lx = [dl[0][0], dl[1][0]]
            ly = [dl[0][1], dl[1][1]]
            lz = [dl[0][2], dl[1][2]]

            col = line_colors[idx_dl % len(line_colors)]
            ax.plot(lx, ly, lz, c=col, linewidth=2, alpha=0.7)

            # Label at midpoint
            mx = (lx[0] + lx[1])/2.0
            my = (ly[0] + ly[1])/2.0
            mz = (lz[0] + lz[1])/2.0
            ax.text(mx, my, mz, '{:g}'.format(idx_dl), color='white', fontsize=10,
                fontweight='bold', ha='center', va='bottom',
                bbox=dict(facecolor=col, alpha=0.7, edgecolor='none', pad=1))

    # Highlight the chosen line in red and show its associated points
    if detected_line and len(stripe_points):

        xs_l = [detected_line[0][0], detected_line[1][0]]
        ys_l = [detected_line[0][1], detected_line[1][1]]
        zs_l = [detected_line[0][2], detected_line[1][2]]
        ax.plot(xs_l, ys_l, zs_l, c='r', linewidth=3, label='chosen')

        x1, y1, z1 = detected_line[0][0], detected_line[0][1], detected_line[0][2]
        x2, y2, z2 = detected_line[1][0], detected_line[1][1], detected_line[1][2]

        detected_points = getAllPoints(stripe_points, x1, y1, z1, x2, y2, z2, config,
            fireball_detection=False)

        if detected_points.any():

            detected_points = np.array(detected_points)

            ax.scatter(detected_points[:,0], detected_points[:,1], detected_points[:,2],
                c='r', s=40, label='chosen pts')

    # Set limits
    ax.set_xlim((0, ff.ncols))
    ax.set_ylim((0, ff.nrows))
    ax.set_xlabel('X (px)')
    ax.set_ylabel('Y (px)')
    ax.set_zlabel('Frame')

    plt.show()

    plt.clf()
    plt.close()



def preprocessFF(img_handle, mask, flat_struct, dark):
    """ Apply the mask, dark and flat to FF file in img_handle. """


    if not img_handle.ff.calibrated:

        # Apply the dark frame to maxpixel and avepixel (don't apply to stdpixel as it doesn't include the DC component anyway)
        if dark is not None:
            img_handle.ff.maxpixel = Image.applyDark(img_handle.ff.maxpixel, dark)
            img_handle.ff.avepixel = Image.applyDark(img_handle.ff.avepixel, dark)


        # Apply the flat to maxpixel, avepixel and stdpixel
        if flat_struct is not None:

            img_handle.ff.maxpixel = Image.applyFlat(img_handle.ff.maxpixel, flat_struct)
            img_handle.ff.avepixel = Image.applyFlat(img_handle.ff.avepixel, flat_struct)
            img_handle.ff.stdpixel = Image.applyFlat(img_handle.ff.stdpixel, flat_struct)


        # Mask the FF file
        img_handle.ff = MaskImage.applyMask(img_handle.ff, mask, ff_flag=True)

        # Set the FF calibration status to True
        img_handle.ff.calibrated = True


    return img_handle



def thresholdAndCorrectGammaFF(img_handle, config, mask, mask_ave_bright=True):
    """ Prepare the FF for centroid extraction by performing gamma correction. """

    # Threshold the FF
    img_thres = thresholdFF(img_handle.ff, config.k1_det, config.j1_det, mask=mask, mask_ave_bright=mask_ave_bright, border=config.detection_border)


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




def subframePickTime(img_handle, frame, fps):
    """ Return the sub-frame accurate time of a (possibly fractional) frame number. The integer part selects
        the frame whose time is read from the image handle; the fractional part (rolling shutter /
        deinterlace) is added as a sub-frame offset using the given fps.

    Arguments:
        img_handle: [FrameInterface instance] Image data handle.
        frame: [float] Frame number.
        fps: [float] Frames per second used for the fractional part.

    Return:
        [datetime] Time of the frame.
    """

    frame_int = int(frame)
    frac = frame - frame_int

    return img_handle.currentFrameTime(frame_no=frame_int, dt_obj=True) + datetime.timedelta(seconds=frac/fps)


def stitchedLineDeviation(line, pieces):
    """ Largest distance of the end points of the stitched pieces from the stitched line, at the same frames.

    Arguments:
        line: [list] Stitched 3D line, [(x1, y1, f1), (x2, y2, f2), ...].
        pieces: [list] The stitched 3D lines, in the same format.

    Return:
        [float] The largest distance (px).
    """

    (x1, y1, f1), (x2, y2, f2) = line[0], line[1]
    if f2 == f1:
        return 0.0

    dev = 0.0
    for piece in pieces:
        for x, y, f in piece[:2]:
            t = (f - f1)/(f2 - f1)
            dev = max(dev, np.hypot(x - (x1 + t*(x2 - x1)), y - (y1 + t*(y2 - y1))))

    return dev


def extendPieces(pieces):
    """ Extend the pieces of a stitched track in time to the middle of the gaps between them, along their own
        motion, so the whole track is centroided.

    Arguments:
        pieces: [list] 3D lines [(x1, y1, f1), (x2, y2, f2), points, quality, f_first, f_last], sorted in
            time.

    Return:
        [list] The extended pieces.
    """

    def pointAt(piece, frame):
        (x1, y1, f1), (x2, y2, f2) = piece[0], piece[1]
        t = (frame - f1)/(f2 - f1) if f2 != f1 else 0.0
        return (x1 + t*(x2 - x1), y1 + t*(y2 - y1), frame)

    extended = []
    for i, piece in enumerate(pieces):

        f_first, f_last = piece[0][2], piece[1][2]
        if (i > 0) and (pieces[i - 1][1][2] < f_first):
            f_first = (pieces[i - 1][1][2] + f_first)/2.0
        if (i < len(pieces) - 1) and (pieces[i + 1][0][2] > f_last):
            f_last = (pieces[i + 1][0][2] + f_last)/2.0

        extended.append([pointAt(piece, f_first), pointAt(piece, f_last), piece[2], piece[3],
                         int(round(f_first)), int(round(f_last))])

    return extended


def joinContinuousDetections(meteor_detections, max_gap_frames, max_gap_spatial, max_dist, img_h, img_w,
    x_col=1, fit_length=20.0, bin_factor=1):
    """ Join the detections of the pieces of one track: a detection which begins where another one ends
        (within max_gap_frames, or within max_gap_spatial px of motion for slow objects), at the position
        extrapolated from the end of the other one, and moving in the same direction with a similar speed.

    Arguments:
        meteor_detections: [list] Detections as [rho, theta, centroids], centroids are rows of
            [frame, ..., x, y, ...].
        max_gap_frames: [float] Maximum number of frames between the detections.
        max_gap_spatial: [float] Maximum motion between the detections (px), for longer gaps in frames.
        max_dist: [float] Maximum distance of the beginning of a detection from the extrapolated end of the
            other one (px).
        img_h: [int] Image height, for the polar line coordinates.
        img_w: [int] Image width, for the polar line coordinates.

    Keyword arguments:
        x_col: [int] Column of x in the centroids, y is in the next column. 1 by default.
        fit_length: [float] The motion at the ends is estimated from the centroids within this distance of the
            end (px), at least 10 centroids. 20 by default.
        bin_factor: [int] Binning factor of the detection. The centroids are in the unbinned image, while
            max_gap_spatial, max_dist, fit_length and the image size are in the binned image, as the polar
            line coordinates of the detections. 1 by default.

    Return:
        [list] Detections, with the joined ones as one.
    """

    def endCentroids(cent, last):
        """ The centroids at the beginning or the end, within fit_length px of it (at least 10). """
        cent = cent[np.argsort(cent[:, 0])]
        if last:
            cent = cent[::-1]
        dist = np.hypot(cent[:, x_col] - cent[0, x_col], cent[:, x_col + 1] - cent[0, x_col + 1])
        n = max(10, int(np.searchsorted(np.maximum.accumulate(dist), fit_length)))
        return cent[:n]

    def motion(cent):
        """ Linear fits of x and y vs frame. """
        fr = cent[:, 0]
        if np.ptp(fr) == 0:
            return None
        px = np.polyfit(fr, cent[:, x_col], 1)
        py = np.polyfit(fr, cent[:, x_col + 1], 1)
        return px, py

    # Distances in the unbinned image of the centroids
    max_gap_spatial = max_gap_spatial*bin_factor
    max_dist = max_dist*bin_factor
    fit_length = fit_length*bin_factor

    detections = sorted(meteor_detections, key=lambda det: np.min(np.asarray(det[2])[:, 0]))

    joined = True
    while joined:
        joined = False

        for i in range(len(detections)):
            cent_a = np.asarray(detections[i][2])
            motion_a = motion(endCentroids(cent_a, True))
            if motion_a is None:
                continue

            for j in range(len(detections)):
                if j == i:
                    continue

                cent_b = np.asarray(detections[j][2])
                gap = np.min(cent_b[:, 0]) - np.max(cent_a[:, 0])

                # B has to begin after A (they may overlap) and end after it
                if (np.min(cent_b[:, 0]) <= np.min(cent_a[:, 0])) \
                        or (np.max(cent_b[:, 0]) <= np.max(cent_a[:, 0])):
                    continue

                # The gap has to be short in frames, or in the motion of a slow object
                speed_a = np.hypot(motion_a[0][0], motion_a[1][0])
                if (gap > max_gap_frames) and (gap*speed_a > max_gap_spatial):
                    continue

                start_b = endCentroids(cent_b, False)
                motion_b = motion(start_b)
                if motion_b is None:
                    continue

                # If they overlap in time, B follows A in the shared frames. Otherwise the beginning of B is
                #   on the extrapolated motion of A
                _, idx_a, idx_b = np.intersect1d(cent_a[:, 0], cent_b[:, 0], return_indices=True)
                if len(idx_a):
                    dist = np.median(np.hypot(cent_a[idx_a, x_col] - cent_b[idx_b, x_col],
                                              cent_a[idx_a, x_col + 1] - cent_b[idx_b, x_col + 1]))
                else:
                    pred_x = np.polyval(motion_a[0], start_b[:, 0])
                    pred_y = np.polyval(motion_a[1], start_b[:, 0])
                    dist = np.median(np.hypot(start_b[:, x_col] - pred_x, start_b[:, x_col + 1] - pred_y))

                if dist > max_dist:
                    continue

                # Same direction and similar speed
                vel_a = np.array([motion_a[0][0], motion_a[1][0]])
                vel_b = np.array([motion_b[0][0], motion_b[1][0]])
                speed_a, speed_b = np.linalg.norm(vel_a), np.linalg.norm(vel_b)
                if (speed_a == 0) or (speed_b == 0):
                    continue
                if np.degrees(np.arccos(np.clip(np.dot(vel_a, vel_b)/(speed_a*speed_b), -1, 1))) > 10:
                    continue
                if not (2/3.0 < speed_b/speed_a < 1.5):
                    continue

                # Join, the frames of B after the end of A are added
                cent = np.vstack([cent_a, cent_b[cent_b[:, 0] > np.max(cent_a[:, 0])]])
                # The polar line in the binned image, as for the other detections
                (xa, ya), (xb, yb) = (cent[[0, -1], x_col:x_col + 2] - (bin_factor - 1)/2.0)/bin_factor
                rho, theta = getPolarLine(xa, img_h - ya, xb, img_h - yb, img_h, img_w)
                logDebug('Joined the detections of frames {:.0f}-{:.0f} and {:.0f}-{:.0f}'.format(
                    cent_a[0, 0], cent_a[-1, 0], cent_b[0, 0], cent_b[-1, 0]))

                detections[i] = [rho, theta, cent]
                del detections[j]
                joined = True
                break

            if joined:
                break

    return detections


def removeDuplicateDetections(meteor_detections, max_dist, max_along_dist, x_col=1, connected=None,
    max_connected_dist=None, max_connected_along=None, min_coincident=None):
    """ Remove the detections which follow the same object as a longer detection. At least half of their
        frames are shared with it, and in the shared frames the centroids are closer than max_dist across the
        direction of motion and closer than max_along_dist along it (median). The centroids of an extended
        object (e.g. a bright one) can be shifted along its track when it is found around more than one line,
        and across it by up to its width: such detections are duplicates if the image is above the threshold
        all the way between them.

    Arguments:
        meteor_detections: [list] Detections as [rho, theta, centroids], centroids are rows of
            [frame, ..., x, y, ...].
        max_dist: [float] Maximum median distance of the centroids across the direction of motion (px).
        max_along_dist: [float] Maximum median distance of the centroids along the direction of motion (px).

    Keyword arguments:
        x_col: [int] Column of x in the centroids, y is in the next column. 1 by default.
        connected: [function] connected(frame, x1, y1, x2, y2) gives the fraction of the segment between two
            points which is above the threshold (None if unknown). None by default, in which case only
            max_dist is used.
        max_connected_dist: [float] Maximum median distance across the direction of motion of the centroids of
            the same extended object (px). None by default.
        max_connected_along: [float] Maximum median distance along the direction of motion of the centroids of
            the same object measured twice (e.g. on the wing or the trail of a bright object), which is a duplicate
            if the image is above the threshold all the way between them (px). None by default, in which case
            only max_along_dist is used.
        min_coincident: [float] Fraction of the frames of a detection in which its centroids are closer than
            max_dist to those of a longer detection, without a break from the beginning or to the end of their
            shared frames, at which it is a duplicate whatever the medians are (a second detection of an object can
            begin away from it and run into it, while two objects which cross are this close only in a few frames
            in the middle). None by default (only the medians are used).

    Return:
        [list] Detections without duplicates, in the original order.
    """

    def sameExtendedObject(cent, cent_kept, idx, idx_kept):
        """ The image is above the threshold between the centroids in most of the sampled shared frames. """
        samples = np.unique(np.linspace(0, len(idx) - 1, 5).astype(int))
        lit = []
        for k in samples:
            frac = connected(cent[idx[k], 0], cent[idx[k], x_col], cent[idx[k], x_col + 1],
                             cent_kept[idx_kept[k], x_col], cent_kept[idx_kept[k], x_col + 1])
            if frac is not None:
                lit.append(frac >= 0.9)
        return (len(lit) > 0) and (np.mean(lit) >= 0.8)

    # Longest first, so a duplicate is removed in favour of the longer detection
    order = sorted(range(len(meteor_detections)), key=lambda i: -len(meteor_detections[i][2]))

    kept = []
    for i in order:

        cent = np.asarray(meteor_detections[i][2])
        duplicate = False

        for j in kept:

            cent_kept = np.asarray(meteor_detections[j][2])
            _, idx, idx_kept = np.intersect1d(cent[:, 0], cent_kept[:, 0], return_indices=True)
            if len(idx) < 0.5*len(cent):
                continue

            diff_x = cent[idx, x_col] - cent_kept[idx_kept, x_col]
            diff_y = cent[idx, x_col + 1] - cent_kept[idx_kept, x_col + 1]

            # The same object in many of the frames, from where it runs into the longer detection to its end (or from
            #   its beginning to where it runs off): the close frames are at one end of the shared frames (two
            #   objects which cross are close in the middle of them)
            if min_coincident is not None:

                # The close frames from the beginning and to the end of the shared frames, without a break
                close = np.hypot(diff_x, diff_y) < max_dist
                lead = len(close) if close.all() else int(np.argmin(close))
                trail = len(close) if close.all() else int(np.argmin(close[::-1]))
                if max(lead, trail) >= min_coincident*len(cent):
                    duplicate = True
                    break

            # Direction of motion of the longer detection
            direction = np.zeros(2)
            if np.ptp(cent_kept[:, 0]) > 0:
                direction = np.array([np.polyfit(cent_kept[:, 0], cent_kept[:, x_col + k], 1)[0]
                                      for k in (0, 1)])
            speed = np.linalg.norm(direction)

            if speed > 0:
                direction /= speed
                along = np.median(np.abs(diff_x*direction[0] + diff_y*direction[1]))
                across = np.median(np.abs(diff_x*direction[1] - diff_y*direction[0]))
            else:
                along, across = 0.0, np.median(np.hypot(diff_x, diff_y))

            if along < max_along_dist:
                if across < max_dist:
                    duplicate = True
                elif (connected is not None) and (max_connected_dist is not None) \
                        and (across < max_connected_dist):
                    duplicate = sameExtendedObject(cent, cent_kept, idx, idx_kept)

            # Further along the motion, on the same line: the same object measured twice if the image is lit all
            #   the way between them (two objects moving together have no light between them)
            elif (connected is not None) and (max_connected_along is not None) and (along < max_connected_along) \
                    and (across < max_dist):
                duplicate = sameExtendedObject(cent, cent_kept, idx, idx_kept)

            if duplicate:
                break

        if duplicate:
            logDebug('Removed a duplicate detection of {:d} centroids'.format(len(cent)))
        else:
            kept.append(i)

    return [meteor_detections[i] for i in sorted(kept)]


def detectMeteors(img_handle, config, flat_struct=None, dark=None, mask=None, asgard=False, debug=False, \
    frame_range=None, diagnostics=None):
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
        frame_range: [tuple] Optional (start_frame, end_frame) to restrict detection to a range of frames.
        diagnostics: [dict] If given, the white ratio checks are recorded in it (see getLines). None by
            default.
    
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


    # Threshold passers of the line search windows, for the search of lines in 3D (not used for FF files,
    #   which have their own maxframe)
    window_points = [] if img_handle.input_type != 'ff' else None

    # Get lines on the image
    line_list = getLines(img_handle, config.k1_det, config.j1_det, config.time_slide, config.time_window_size, 
        config.max_lines_det, config.max_white_ratio, mask=mask, \
        flat_struct=flat_struct, dark=dark, debug=debug, kht_cluster_min_size=config.kht_cluster_min_size, \
        kht_cluster_min_deviation=config.kht_cluster_min_deviation, kht_delta=config.kht_delta, \
        kht_kernel_min_height=config.kht_kernel_min_height, kht_n_sigmas=config.kht_n_sigmas, \
        kht_morph_ops=config.kht_morph_ops, line_finder_algorithm=config.line_finder_algorithm, \
        ransac_max_lines=config.ransac_max_lines, ransac_min_pixels=config.ransac_min_pixels, \
        ransac_distance_thresh=config.ransac_distance_thresh, ransac_min_line_length=config.ransac_min_line_length, \
        ransac_max_gap=config.ransac_max_gap, frame_range=frame_range, border=config.detection_border, \
        config=config, window_points=window_points, diagnostics=diagnostics)

    # logDebug('List of lines:', line_list)


    # Init meteor list
    meteor_detections = []

    # Only if there are some lines in the image
    if len(line_list):

        # Print and store pre-merge lines when debug is enabled
        if debug:
            logDebug('Lines before merging: ', len(line_list))
            for li, line in enumerate(line_list):
                if len(line) >= 8:
                    logDebug('  Line {:g}: rho={:.2f}, theta={:.2f}, frames={:g}-{:g}, '
                             'start=({:.1f}, {:.1f}), end=({:.1f}, {:.1f})'.format(
                             li, line[0], line[1], int(line[2]), int(line[3]),
                             line[4], line[5], line[6], line[7]))
                else:
                    logDebug('  Line {:g}: rho={:.2f}, theta={:.2f}, frames={:g}-{:g}'.format(
                             li, line[0], line[1], int(line[2]), int(line[3])))

        # Save pre-merge lines for plotting
        pre_merge_lines = [list(l[:8]) if len(l) >= 8 else list(l[:4]) for l in line_list]

        # Join similar lines
        if config.line_finder_algorithm == 'ransac':
            line_list = mergeRansacLines(line_list, img_handle.ff.ncols, img_handle.ff.nrows)
        else:
            line_list = mergeLines(line_list, config.line_min_dist, img_handle.ff.ncols, img_handle.ff.nrows)

        logDebug('Time for finding lines:', time() - t1)

        logDebug('Lines after merging: ', len(line_list))

        # Print final merged line list when debug is enabled
        if debug:
            for li, line in enumerate(line_list):
                if len(line) >= 8:
                    logDebug('  Line {:g}*: rho={:.2f}, theta={:.2f}, frames={:g}-{:g}, '
                             'start=({:.1f}, {:.1f}), end=({:.1f}, {:.1f})'.format(
                             li, line[0], line[1], int(line[2]), int(line[3]),
                             line[4], line[5], line[6], line[7]))
                else:
                    logDebug('  Line {:g}*: rho={:.2f}, theta={:.2f}, frames={:g}-{:g}'.format(
                             li, line[0], line[1], int(line[2]), int(line[3])))

            # Collect all frame ranges for consistent colormap across both plots
            all_lines_combined = pre_merge_lines + [list(l[:8]) if len(l) >= 8 else list(l[:4]) for l in line_list]
            all_fmin = [l[2] for l in all_lines_combined]
            all_fmax = [l[3] for l in all_lines_combined]
            cmap = plt.cm.plasma
            norm = plt.Normalize(vmin=min(all_fmin), vmax=max(all_fmax))

            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8))

            # --- Left subplot: Before merging ---
            ax1.set_xlim(0, img_handle.ff.ncols)
            ax1.set_ylim(img_handle.ff.nrows, 0)
            ax1.set_aspect('equal')
            ax1.set_facecolor('black')
            ax1.set_title('Before merging ({:d} lines)'.format(len(pre_merge_lines)))
            ax1.set_xlabel('X (px)')
            ax1.set_ylabel('Y (px)')

            for li, line in enumerate(pre_merge_lines):
                if len(line) >= 8:
                    _, _, fmin_l, fmax_l, lx1, ly1, lx2, ly2 = line[:8]
                    ax1.plot([lx1, lx2], [ly1, ly2], '-', color='white', linewidth=2)
                    ax1.plot(lx1, ly1, 'o', color=cmap(norm(fmin_l)), markersize=4)
                    ax1.plot(lx2, ly2, 's', color=cmap(norm(fmax_l)), markersize=4)
                    mid_x, mid_y = (lx1 + lx2)/2.0, (ly1 + ly2)/2.0
                    ax1.text(mid_x, mid_y, str(li), color='yellow', fontsize=9,
                             ha='center', va='bottom', fontweight='bold')
                else:
                    rho_l, theta_l, fmin_l, fmax_l = line[:4]
                    color = cmap(norm((fmin_l + fmax_l)/2.0))
                    theta_rad = np.deg2rad(theta_l)
                    a, b = np.cos(theta_rad), np.sin(theta_rad)
                    x0 = a*rho_l + img_handle.ff.ncols/2.0
                    y0 = b*rho_l + img_handle.ff.nrows/2.0
                    ax1.plot([x0 - 1000*(-b), x0 + 1000*(-b)],
                             [y0 - 1000*a, y0 + 1000*a], '-', color=color, linewidth=1)
                    ax1.text(x0, y0, str(li), color='yellow', fontsize=9,
                             ha='center', va='bottom', fontweight='bold')

            # --- Right subplot: After merging ---
            ax2.set_xlim(0, img_handle.ff.ncols)
            ax2.set_ylim(img_handle.ff.nrows, 0)
            ax2.set_aspect('equal')
            ax2.set_facecolor('black')
            ax2.set_title('After merging ({:d} lines)'.format(len(line_list)))
            ax2.set_xlabel('X (px)')
            ax2.set_ylabel('Y (px)')

            for li, line in enumerate(line_list):
                if len(line) >= 8:
                    _, _, fmin_l, fmax_l, lx1, ly1, lx2, ly2 = line[:8]
                    ax2.plot([lx1, lx2], [ly1, ly2], '-', color='white', linewidth=2)
                    ax2.plot(lx1, ly1, 'o', color=cmap(norm(fmin_l)), markersize=4)
                    ax2.plot(lx2, ly2, 's', color=cmap(norm(fmax_l)), markersize=4)
                    mid_x, mid_y = (lx1 + lx2)/2.0, (ly1 + ly2)/2.0
                    ax2.text(mid_x, mid_y, '{:d}*'.format(li), color='cyan', fontsize=9,
                             ha='center', va='bottom', fontweight='bold')
                else:
                    rho_l, theta_l, fmin_l, fmax_l = line[:4]
                    color = cmap(norm((fmin_l + fmax_l)/2.0))
                    theta_rad = np.deg2rad(theta_l)
                    a, b = np.cos(theta_rad), np.sin(theta_rad)
                    x0 = a*rho_l + img_handle.ff.ncols/2.0
                    y0 = b*rho_l + img_handle.ff.nrows/2.0
                    ax2.plot([x0 - 1000*(-b), x0 + 1000*(-b)],
                             [y0 - 1000*a, y0 + 1000*a], '-', color=color, linewidth=1)
                    ax2.text(x0, y0, '{:d}*'.format(li), color='cyan', fontsize=9,
                             ha='center', va='bottom', fontweight='bold')

            sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
            sm.set_array([])
            #plt.colorbar(sm, ax=[ax1, ax2], label='Frame index', orientation='horizontal')
            plt.tight_layout()
            plt.show()

        # # Plot lines
        # plotLines(img_handle.ff, line_list)


        filtered_lines = []

        logDebug('\n================================')
        logDebug('Lines to analyze: {:g}'.format(len(line_list)))
        logDebug('================================')
        for li, line in enumerate(line_list):
            if len(line) >= 8:
                rho, theta, fmin, fmax, lx1, ly1, lx2, ly2 = line[:8]
                dx = lx2 - lx1
                dy = ly2 - ly1
                length = np.sqrt(dx**2 + dy**2)
                logDebug('  Line {:g}: rho={:.2f}, theta={:.2f}, frames={:g}-{:g}, '
                         'start=({:.2f}, {:.2f}), end=({:.2f}, {:.2f}), len={:.2f} px'.format(
                         li, rho, theta, int(fmin), int(fmax), lx1, ly1, lx2, ly2, length))
            else:
                rho, theta, fmin, fmax = line[:4]
                logDebug('  Line {:g}: rho={:.2f}, theta={:.2f}, frames={:g}-{:g}'.format(
                         li, rho, theta, int(fmin), int(fmax)))
        logDebug('================================')

        # Analyze stripes of each line
        # This step makes sure that there is a linear propagation of the detections in time
        for line in line_list:

            line_start = None
            line_end = None
            
            if len(line) >= 8:
                rho, theta, frame_min, frame_max, x1, y1, x2, y2 = line[:8]
                line_start = (x1, y1)
                line_end = (x2, y2)
            else:
                rho, theta, frame_min, frame_max = line[:4]

            logDebug('\n--------------------------------')
            logDebug('    rho,  theta, frame_min, frame_max')
            logDebug("{:7.2f}, {:6.2f}, {:9g}, {:9g}".format(rho, theta, frame_min, frame_max))


            # Extract (x, y, frame) of threshold passers in the stripe around the line. For frame-based input,
            #   these are the threshold passers of the line search windows, with the frame in which each pixel
            #   peaked (as for FF files), so the frames don't have to be read and thresholded again
            t1 = time()
            if window_points is not None:

                xs, ys, zs = getWindowStripePoints(config, window_points, frame_min, frame_max, rho, theta,
                    img_handle.ff.nrows, img_handle.ff.ncols, line_start=line_start, line_end=line_end)

            else:

                xs, ys, zs, _ = getThresholdedStripe3DPoints(config, img_handle, frame_min, frame_max, rho, \
                    theta, mask, flat_struct, dark, debug=debug, line_start=line_start, line_end=line_end)

            logDebug('Time for thresholding and stripe extraction: {:.3f}'.format(time() - t1))

            # Limit the number of points to search if too large. The fixed seed makes the detection
            #   reproducible
            if len(zs) > config.max_points_det:
                indices = np.random.RandomState(0).choice(len(zs), config.max_points_det, replace=False)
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
            
            # # Print the point cloud used for line search
            # if debug:
            #     logDebug(f"Point cloud used for line search ({len(stripe_points)} points):")
            #     for pt in stripe_points:
            #         logDebug(f"  {pt[0]:.2f}, {pt[1]:.2f}, {pt[2]:.2f}")

            # Find all lines in the point cloud
            detected_lines = find3DLines(stripe_points, time(), config, fireball_detection=False)

            logDebug('time for GROUPING: {:.3f}'.format(time() - t1))

            # Extract the appropriate line(s) and stitch them together
            if detected_lines:

                if debug:
                    logDebug('All found 3D lines:')
                    for idx_dl, dl in enumerate(detected_lines):
                        dx = dl[1][0] - dl[0][0]
                        dy = dl[1][1] - dl[0][1]
                        df = dl[1][2] - dl[0][2]
                        mx, my = 0.0, 0.0
                        if abs(df) > 1e-6:
                            mx = dx/df
                            my = dy/df
                        logDebug(f"  {idx_dl:2g}: ({dl[0][0]:.2f}, {dl[0][1]:.2f}, {dl[0][2]:.2f}) -> ({dl[1][0]:.2f}, {dl[1][1]:.2f}, {dl[1][2]:.2f})  dx/df: {mx:6.2f}, dy/df: {my:6.2f}  [{dl[2]:g} pts, f:{dl[4]:g}-{dl[5]:g}]")

                # Save all detected lines for visualization
                all_detected_lines = list(detected_lines)

                # Determine the reference line coordinates (from 2D line)
                ref_line_coords = None
                if line_start is not None and line_end is not None:
                    ref_line_coords = (line_start[0], line_start[1], line_end[0], line_end[1])
                else:
                    theta_rad = np.deg2rad(theta)
                    a, b = np.cos(theta_rad), np.sin(theta_rad)
                    x0 = a*rho + img_handle.ff.ncols/2.0
                    y0 = b*rho + img_handle.ff.nrows/2.0
                    ref_line_coords = (x0 - 1000*(-b), y0 - 1000*a, x0 + 1000*(-b), y0 + 1000*a)
                
                # Stitch segments together to form the full meteor track
                # Using 10deg angular threshold and configurable spatial threshold
                img_diag = np.sqrt(config.width**2 + config.height**2)
                frame_scale = img_diag/256.0 if img_diag > 0 else 1.0
                detected_line = stitch3DLines(
                    detected_lines, 
                    ref_line_coords, 
                    ref_has_frames=False,
                    frame_scale=frame_scale,
                    dist_thresh=config.ransac3d_stitch_dist_thresh,
                    debug=debug
                )

                if detected_line is None:
                    logDebug('No matching 3D line found after stitching!')
                    continue

                if debug:
                    logDebug('Stitched 3D line: {}'.format(detected_line))

                logDebug(detected_line)
                

                # Check the detection if it has the proper angular velocity (correct for binning if not 
                #   using FF files as input)
                ang_vel, ang_vel_status = checkAngularVelocity3D(detected_line, config, 
                    correct_binning=(img_handle.input_type != 'ff'))

                if not ang_vel_status:
                    logDebug(detected_line)
                    logDebug('Rejected at initial stage due to the angular velocity: {:.5f} deg/s'.format(ang_vel))
                    continue

                # Show 3D cloud with all candidate lines
                if debug:
                    show3DCloud(img_handle.ff, xs, ys, zs, detected_line, stripe_points, config,
                        all_detected_lines=all_detected_lines)

                # A long track which is not straight (e.g. across a wide field lens, or accelerating) is not
                #   followed by one line. It is centroided piece by piece, and the pieces are joined
                #   afterwards
                pieces = detected_line[6]
                if (len(pieces) > 1) \
                        and (stitchedLineDeviation(detected_line, pieces) > config.ransac3d_distance_thresh):

                    logDebug('The track is not straight, centroiding its {:d} pieces'.format(len(pieces)))
                    for piece in extendPieces(pieces):
                        if checkAngularVelocity3D(piece, config,
                                correct_binning=(img_handle.input_type != 'ff'))[1]:
                            filtered_lines.append(piece)

                else:
                    filtered_lines.append(detected_line[:6])

            else:
                logDebug('No temporal propagation found!')


        # Merge similar lines in 3D
        # Merge the duplicates of the same object, found around different 2D lines. Only lines closer than the
        #   3D inlier distance are the same object, a wider limit merges separate objects moving side by side
        filtered_lines = merge3DLines(filtered_lines, img_handle.ff.ncols, img_handle.ff.nrows,
            dist_thresh=config.ransac3d_distance_thresh)

        # logDebug('after filtering:')
        # logDebug(filtered_lines)


        # If the input is a single FF file, threshold the image right away and do gamma correction
        if img_handle.input_type == 'ff':

            img_thres, max_avg_corrected, flattened_weights, \
                min_patch_intensity = thresholdAndCorrectGammaFF(img_handle, config, mask)


        # Before centroiding, print a summary of all lines and their parameters that are 
        #   going to be used for centroiding
        if debug:
            logDebug('\n================================')
            logDebug('Lines to be centroided: {:g}'.format(len(filtered_lines)))
            logDebug('================================')
            for li, dl in enumerate(filtered_lines):
                x1, y1, f1 = dl[0]
                x2, y2, f2 = dl[1]
                pts_count = dl[2]
                f_min, f_max = dl[4], dl[5]
                df = f2 - f1
                if abs(df) > 1e-6:
                    dx_df = (x2 - x1)/df
                    dy_df = (y2 - y1)/df
                    x0 = x1 - dx_df*f1
                    y0 = y1 - dy_df*f1
                else:
                    dx_df = dy_df = x0 = y0 = 0.0
                spatial_len = np.sqrt((x2 - x1)**2 + (y2 - y1)**2)
                logDebug('  Line {:g}:'.format(li))
                logDebug('    Start: ({:.2f}, {:.2f}) f={:.2f}  ->  End: ({:.2f}, {:.2f}) f={:.2f}'.format(
                    x1, y1, f1, x2, y2, f2))
                logDebug('    Frames: {:g} - {:g} ({:g} frames), {:g} pts, {:.2f} px length'.format(
                    f_min, f_max, f_max - f_min + 1, pts_count, spatial_len))
                logDebug('    dx/df: {:.2f}, dy/df: {:.2f}, x0: {:.2f}, y0: {:.2f}'.format(
                    dx_df, dy_df, x0, y0))
            logDebug('================================')

            # Show a 3D plot of all detected tracks if there are more than 2
            if len(filtered_lines) > 2:
                show3DCloud(img_handle.ff, [], [], [], config=config, all_detected_lines=filtered_lines)

        # Initialise the optional centroid crop diagnostic output directory.
        # When centroid_crop_diag_path is set, the centroid loop writes one PNG panel
        # per sampled frame (raw / maxpixel / avepixel / bg-subtracted / weight / mask /
        # overlay) plus one CSV row into centroid_crop_diag.csv.  The CSV is created
        # (header only) here so that the per-frame appends inside the centroid loop do
        # not need to check whether the file already exists.
        centroid_crop_diag_path = getattr(config, 'centroid_crop_diag_path', None)
        if centroid_crop_diag_path:
            mkdirP(centroid_crop_diag_path)
            with open(os.path.join(centroid_crop_diag_path, 'centroid_crop_diag.csv'), 'w') as diag_fh:
                diag_fh.write(_centroidCropDiagHeader())
            logDebug('Writing centroid crop diagnostics to {:s}'.format(centroid_crop_diag_path))

        # Pre-compute per-track frame exclusion sets: when two detected tracks are within
        # centroid_track_proximity_px of each other in (x, y) at a given frame, those frames
        # are excluded from centroiding for both tracks to prevent cross-contamination.
        # Set centroid_track_proximity_px = 0 (default) to disable.
        _proximity_px = float(getattr(config, 'centroid_track_proximity_px', 0.0))
        track_excluded_frames = {i: set() for i in range(len(filtered_lines))}
        if _proximity_px > 0 and len(filtered_lines) > 1:
            for _i, _li in enumerate(filtered_lines):
                _fmin_i = int(_li[4])
                _fmax_i = int(_li[5])
                for _j, _lj in enumerate(filtered_lines):
                    if _j <= _i:
                        continue
                    _fmin_j = int(_lj[4])
                    _fmax_j = int(_lj[5])
                    _f_lo = max(_fmin_i, _fmin_j)
                    _f_hi = min(_fmax_i, _fmax_j)
                    if _f_lo > _f_hi:
                        continue
                    for _f in range(_f_lo, _f_hi + 1):
                        _xi, _yi = _lineModelPositionForFrame(_li, _f)
                        _xj, _yj = _lineModelPositionForFrame(_lj, _f)
                        if np.hypot(_xi - _xj, _yi - _yj) < _proximity_px:
                            track_excluded_frames[_i].add(_f)
                            track_excluded_frames[_j].add(_f)
            _n_excl = sum(len(v) for v in track_excluded_frames.values())
            if _n_excl:
                log.info('Track proximity exclusion ({:.1f} px): {:d} frame-slots masked across {:d} tracks'.format(
                    _proximity_px, _n_excl, sum(1 for v in track_excluded_frames.values() if v)))

        # Go through all detected and filtered lines and compute centroids
        for detected_line_index, detected_line in enumerate(filtered_lines):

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

            # Spatial track angle for moving Gaussian centroid fitting (fixed per detection)
            moving_gaussian_omega = np.arctan2(float(y2 - y1), float(x2 - x1))

            # Determine the Gaussian fitting method for this detection.
            # L_kinematic (px/frame from the 3D RANSAC line) seeds the along-track length for
            # both 'moving' and 'kinematic'. The pixel-spread estimator is not used because it
            # overestimates L badly (reflects PSF/threshold scatter, not actual trail length).
            #
            # Two configurable fallback thresholds:
            #   centroid_moving_gaussian_min_speed  - fall back to rotated_lsq (with
            #       moving_gaussian_fallback=True, suppressing peak+5x5) when
            #       line_speed < threshold.  Default 0.2 px/frame.  Near-stationary targets
            #       have undefined omega and avepixel cancels the per-frame peak signal, so the
            #       static Gaussian without peak init is more reliable.
            #   centroid_moving_gaussian_sigma_init - also fall back when L_kinematic <
            #       sigma_init.  At L << sigma the moving model has a flat loss landscape and
            #       the optimizer wanders; rotated_lsq converges better in this regime.
            gauss_fit_method = config.centroid_gaussian_fit_method
            moving_gaussian_fallback = False
            L_kinematic = 0.0
            if gauss_fit_method in ('moving', 'kinematic'):
                dz_frames = abs(float(z2 - z1))
                line_speed_px_per_frame = (
                    np.hypot(float(x2 - x1), float(y2 - y1)) / dz_frames if dz_frames > 0 else 0.0)
                min_speed = config.centroid_moving_gaussian_min_speed
                if min_speed > 0 and line_speed_px_per_frame < min_speed:
                    gauss_fit_method = 'rotated_lsq'
                    moving_gaussian_fallback = True
                else:
                    L_kinematic = line_speed_px_per_frame
                    if L_kinematic < config.centroid_moving_gaussian_sigma_init:
                        gauss_fit_method = 'rotated_lsq'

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
                
                # Compute the FF for this chunk. The background and its noise are estimated from at least half
                #   a time window around a short detection, as a few tens of frames give a noisy threshold
                n_bg = max(frame_max - frame_min + 1, config.time_window_size//2)
                first_bg = int(max(0, min((frame_min + frame_max)//2 - n_bg//2,
                                          img_handle.total_frames - n_bg)))
                img_handle.loadChunk(first_frame=first_bg, read_nframes=n_bg)

                # Preprocess image for this chunk
                img_handle = preprocessFF(img_handle, mask, flat_struct, dark)

                img_thres, max_avg_corrected, flattened_weights, \
                    min_patch_intensity = thresholdAndCorrectGammaFF(img_handle, config, mask, mask_ave_bright=True)

                logDebug('Centroiding frames {:g} - {:g}, file: {:s}'.format(frame_min, frame_max, img_handle.name()))
                


            # Extract (x, y, frame) of thresholded frames, i.e. pixel and frame locations of threshold passers
            t1 = time()
            xs, ys, zs, ws = getThresholdedStripe3DPoints(config, img_handle, frame_min, frame_max, rho, theta, \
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

            # Get points of the given line
            line_points = getAllPoints(stripe_points, x1, y1, z1, x2, y2, z2, config, 
                fireball_detection=False)

            # Skip if no points were returned
            if not line_points.any():
                logDebug('No line found in line refinement...')
                continue

            # Skip if the points cover too small a frame range
            frame_range = int(abs(np.max(line_points[:,2]) - np.min(line_points[:,2]))) + 1
            if frame_range < config.line_minimum_frame_range_det:
                logDebug('Too small frame range! {:g} < {:g}'.format(frame_range, \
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

            # If no per-frame calibration is needed, centroid photometry can operate only on stripe pixels.
            # This avoids gamma-correcting and subtracting the whole frame for every centroided frame.
            fast_frame_photometry = (img_handle.input_type != 'ff') and (dark is None) \
                and (flat_struct is None) and (mask is None)
            # Build the curved-track pixel selector once per detected line using the
            # thresholded stripe pixels already extracted above.  This replaces the
            # straight 3D-line tube with pixels selected around a polynomial curve fit
            # through the per-frame brightest stripe pixels, improving centroid accuracy
            # when the track curves significantly across the sensor.  Falls back to the
            # straight-line pixel set when the fit has too few anchors or fails.
            centroid_curve_selector = None
            if bool(getattr(config, 'centroid_curve_refine', False)):
                centroid_curve_selector = fitCentroidCurvePixelSelector(stripe_points, flattened_weights, config)
                if centroid_curve_selector is not None:
                    logDebug('Centroid curve selector: {:g} peaks ({:g} kept), {:g} selected points, radius {:.2f}'.format(
                        centroid_curve_selector['peak_count'],
                        centroid_curve_selector['kept_peak_count'],
                        centroid_curve_selector['selected_point_count'],
                        centroid_curve_selector['radius']))
                else:
                    logDebug('Centroid curve selector unavailable; using straight-line points')

            # Centroid loop accumulators
            centroids = []
            skipped_no_pixels = 0
            skipped_zero_weights = 0
            frames_centroided = 0

            # Crop-diagnostic gate: active only when a path is configured and either
            # all detections are requested (detection_index < 0) or the index matches
            # the current detected line.  Limits are read once here so the inner loop
            # does not call getattr on every frame.
            centroid_crop_diag_detection_index = int(getattr(
                config, 'centroid_crop_diag_detection_index', 0))
            centroid_crop_diag_enabled = centroid_crop_diag_path \
                and ((centroid_crop_diag_detection_index < 0)
                     or (detected_line_index == centroid_crop_diag_detection_index))
            centroid_crop_diag_max_frames = max(0, int(getattr(
                config, 'centroid_crop_diag_max_frames', 80)))
            centroid_crop_diag_every_n = max(1, int(getattr(
                config, 'centroid_crop_diag_every_n', 10)))
            centroid_crop_diag_dumped = 0
            for i in range(frame_min, frame_max + 1):

                # Skip frames where another track passes within the proximity exclusion radius.
                if i in track_excluded_frames.get(detected_line_index, ()):
                    skipped_no_pixels += 1
                    continue

                t_centroid = time()

                # Select pixel indicies belonging to a given frame
                frame_pixels_inds = np.where(line_points[:,2] == i)
                
                # Get pixel positions in a given frame (pixels belonging to a found line)
                frame_pixels = line_points[frame_pixels_inds].astype(np.int64)

                # When available, replace the straight-line centroiding mask with
                # pixels selected around the fitted curve for this frame.
                if centroid_curve_selector is not None:
                    curve_frame_pixels = centroid_curve_selector['points_by_frame'].get(int(i))
                    if curve_frame_pixels is not None and len(curve_frame_pixels):
                        frame_pixels = curve_frame_pixels.astype(np.int64)

                # Get pixel positions in a given frame (pixels belonging to the whole stripe)
                frame_pixels_stripe = stripe_points[np.where(stripe_points[:,2] == i)].astype(np.int64)
                threshold_frame_pixels = frame_pixels_stripe.copy()

                # Skip if there are no pixels in the frame
                if not len(frame_pixels):
                    skipped_no_pixels += 1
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
                        skipped_zero_weights += 1
                        continue

                    # Calculate weighted centroids
                    x_weighted = half_frame_pixels[:,0]*np.transpose(max_weights)
                    x_centroid = np.sum(x_weighted.astype(np.float64))/float(max_weights_sum)

                    y_weighted = half_frame_pixels[:,1]*np.transpose(max_weights)
                    y_centroid = np.sum(y_weighted.astype(np.float64))/float(max_weights_sum)

                    x_centroid_weighted = x_centroid
                    y_centroid_weighted = y_centroid

                    # Use the flattened-weights centroid as the default Gaussian fit initialisation.
                    # For fast-moving video targets this is refined below using the per-frame peak pixel.
                    x_gauss_init = x_centroid
                    y_gauss_init = y_centroid

                    gaussian_fit_enabled = config.centroid_gaussian_fit and (config.deinterlace_order < 0)
                    gaussian_centroid = None


                    # Set default moving Gaussian geometry (overridden below for the moving method)
                    moving_L_init = max(1.0, float(config.centroid_gaussian_fit_radius) * 2.0)
                    moving_sigma_init = config.centroid_moving_gaussian_sigma_init

                    if gaussian_fit_enabled and gauss_fit_method in ('moving', 'kinematic'):

                        # Project stripe pixels onto the along- and cross-track axes
                        cos_omega = np.cos(moving_gaussian_omega)
                        sin_omega = np.sin(moving_gaussian_omega)
                        pixels_x = half_frame_pixels[:, 0].astype(np.float64) - x_centroid
                        pixels_y = half_frame_pixels[:, 1].astype(np.float64) - y_centroid
                        along_track = pixels_x * cos_omega + pixels_y * sin_omega
                        cross_track = -pixels_x * sin_omega + pixels_y * cos_omega

                        # Use the polynomial-curve derivative as a per-frame L estimate so
                        # accelerating/decelerating targets get a correct streak length each frame.
                        # Fall back to the RANSAC average when no curve fit is available.
                        # Clip to [0.4, 2.5] × L_kinematic so endpoint noise on short tracks
                        # cannot push the seed outside a physically reasonable range.
                        if centroid_curve_selector is not None and L_kinematic > 0:
                            _xd = np.polyval(np.polyder(centroid_curve_selector['x_coeff']), float(i))
                            _yd = np.polyval(np.polyder(centroid_curve_selector['y_coeff']), float(i))
                            _L_poly = float(np.hypot(_xd, _yd))
                            moving_L_init = max(0.5, float(np.clip(_L_poly,
                                                                    L_kinematic * 0.4,
                                                                    L_kinematic * 2.5)))
                        else:
                            moving_L_init = max(0.5, L_kinematic)

                        # Estimate cross-track sigma from pixels near the trail centre to avoid
                        # background pixels on large patches dominating the moment calculation
                        central_mask = np.abs(along_track) <= moving_L_init
                        if central_mask.sum() >= 2:
                            central_weights = max_weights.astype(np.float64)[central_mask]
                            central_weight_sum = float(np.sum(central_weights))
                            if central_weight_sum > 0:
                                central_weights_norm = central_weights / central_weight_sum
                                moving_sigma_init = float(
                                    np.clip(np.sqrt(np.sum(central_weights_norm * cross_track[central_mask]**2)), 0.5, 5.0))

                    # Correct the rolling shutter effect: the row of the centroid is read later than the top row,
                    #   by its share of the readout time of the sensor (see RMS.Routines.RollingShutterCorrection)
                    if config.deinterlace_order == -1:

                        # Compute the corrected frame time, with the row and the height of the image before the
                        #   binning (the crop of the capture is in the rows of the unbinned image, and only the
                        #   inputs from the RMS capture are cropped)
                        bin_factor = config.detection_binning_factor if (img_handle.input_type != 'ff') else 1
                        frame_no = RollingShutterCorrection.correctFrameTime(frame_no,
                            y_centroid*bin_factor + (bin_factor - 1)/2.0,
                            img_handle.ff.maxpixel.shape[0]*bin_factor, config,
                            fps=rollingShutterFPS(img_handle, config),
                            cropped=RollingShutterCorrection.croppedInput(img_handle.input_type))


                    # Get current frame if video or images are used as input
                    if img_handle.input_type != 'ff':

                        ### Extract intensity from frame ###

                        # Load the frame
                        img_handle.setFrame(int(frame_no))
                        fr_img = img_handle.loadFrame()

                        # Get the frame sequence number (frame number since the beginning of the recording)
                        seq_num = img_handle.getSequenceNumber()

                        stripe_y = half_frame_pixels_stripe[:, 1]
                        stripe_x = half_frame_pixels_stripe[:, 0]
                        fr_img_raw = fr_img

                        if fast_frame_photometry:
                            stripe_values = fr_img[stripe_y, stripe_x]
                            if config.gamma != 1.0:
                                stripe_values = Image.gammaCorrectionImage(
                                    stripe_values, config.gamma, wp=gamma_wp, out_type=np.float32)
                            else:
                                stripe_values = stripe_values.astype(np.float32)

                            intensity_values = stripe_values - avepixel_img[stripe_y, stripe_x]
                            intensity_values[intensity_values < 0] = 0

                            # Refine the Gaussian init using the brightest stripe pixel and its
                            # 5x5 neighbourhood centroid. Applied for static methods and 'kinematic'
                            # (moving Gaussian with L pinned to RANSAC velocity). Skipped for
                            # 'moving' (uses flattened-weights centroid as along-track midpoint)
                            # and for the moving-to-static fallback on near-stationary targets
                            # (avepixel cancels the stationary source signal making the per-frame
                            # peak noise-dominated).
                            if gaussian_fit_enabled \
                                    and gauss_fit_method != 'moving' \
                                    and not moving_gaussian_fallback \
                                    and intensity_values.size > 0 \
                                    and np.max(intensity_values) > 0:

                                # Find the peak pixel and compute a weighted centroid within a
                                # 5x5 neighbourhood around it
                                peak_idx = int(np.argmax(intensity_values))
                                peak_x = int(stripe_x[peak_idx])
                                peak_y = int(stripe_y[peak_idx])
                                neighbor_mask = ((stripe_x >= peak_x - 2) & (stripe_x <= peak_x + 2) &
                                                 (stripe_y >= peak_y - 2) & (stripe_y <= peak_y + 2))
                                neighbor_weights = intensity_values[neighbor_mask].astype(np.float64)
                                neighbor_weight_sum = float(np.sum(neighbor_weights))
                                if neighbor_weight_sum > 0:
                                    x_gauss_init = float(np.dot(
                                        stripe_x[neighbor_mask].astype(np.float64), neighbor_weights)) \
                                        / neighbor_weight_sum
                                    y_gauss_init = float(np.dot(
                                        stripe_y[neighbor_mask].astype(np.float64), neighbor_weights)) \
                                        / neighbor_weight_sum
                                else:
                                    x_gauss_init = float(peak_x)
                                    y_gauss_init = float(peak_y)

                            if gaussian_fit_enabled:
                                if gauss_fit_method in ('moving', 'kinematic'):

                                    # Compute the axis-aligned bounding box of the rotated streak
                                    # envelope with 3-sigma cross-track padding
                                    sigma_padded = max(0.5, moving_sigma_init)
                                    abs_cos_omega = abs(np.cos(moving_gaussian_omega))
                                    abs_sin_omega = abs(np.sin(moving_gaussian_omega))
                                    patch_half_dx = (moving_L_init / 2.0 + 3.0*sigma_padded)*abs_cos_omega \
                                                    + 3.0*sigma_padded * abs_sin_omega
                                    patch_half_dy = (moving_L_init / 2.0 + 3.0*sigma_padded) * abs_sin_omega \
                                                    + 3.0*sigma_padded * abs_cos_omega
                                    mg_x_min = max(0, int(x_gauss_init - patch_half_dx) - 1)
                                    mg_x_max = min(fr_img.shape[1] - 1, int(x_gauss_init + patch_half_dx) + 1)
                                    mg_y_min = max(0, int(y_gauss_init - patch_half_dy) - 1)
                                    mg_y_max = min(fr_img.shape[0] - 1, int(y_gauss_init + patch_half_dy) + 1)
                                    fit_patch = fr_img[mg_y_min:mg_y_max + 1, mg_x_min:mg_x_max + 1]
                                    if config.gamma != 1.0:
                                        fit_patch = Image.gammaCorrectionImage(
                                            fit_patch.astype(np.float32), config.gamma, wp=gamma_wp,
                                            out_type=np.float32)
                                    else:
                                        fit_patch = fit_patch.astype(np.float32)
                                    fit_patch = fit_patch \
                                        - avepixel_img[mg_y_min:mg_y_max + 1, mg_x_min:mg_x_max + 1]
                                    fit_patch[fit_patch < 0] = 0
                                    gaussian_centroid = fitMovingGaussianCentroid2DPatch(
                                        fit_patch, mg_x_min, mg_y_min, x_gauss_init, y_gauss_init,
                                        moving_gaussian_omega, moving_L_init,
                                        sigma_init=moving_sigma_init,
                                        max_shift=config.centroid_gaussian_fit_max_shift,
                                        max_nfev=config.centroid_gaussian_fit_max_nfev,
                                        L_tight=(gauss_fit_method == 'kinematic'))
                                else:
                                    # Static Gaussian: extract a square patch centred on the
                                    # (peak-refined) init and subtract the average frame.
                                    fit_radius = max(2, int(config.centroid_gaussian_fit_radius))
                                    x0_fit = int(round(x_gauss_init))
                                    y0_fit = int(round(y_gauss_init))
                                    x_fit_min = max(0, x0_fit - fit_radius)
                                    x_fit_max = min(fr_img.shape[1] - 1, x0_fit + fit_radius)
                                    y_fit_min = max(0, y0_fit - fit_radius)
                                    y_fit_max = min(fr_img.shape[0] - 1, y0_fit + fit_radius)
                                    fit_patch = fr_img[y_fit_min:y_fit_max + 1, x_fit_min:x_fit_max + 1]
                                    if config.gamma != 1.0:
                                        fit_patch = Image.gammaCorrectionImage(
                                            fit_patch.astype(np.float32), config.gamma, wp=gamma_wp,
                                            out_type=np.float32)
                                    else:
                                        fit_patch = fit_patch.astype(np.float32)
                                    fit_patch = fit_patch - avepixel_img[y_fit_min:y_fit_max + 1,
                                                                          x_fit_min:x_fit_max + 1]
                                    fit_patch[fit_patch < 0] = 0
                                    gaussian_centroid = fitGaussianCentroid2DPatch(
                                        fit_patch, x_fit_min, y_fit_min, x_gauss_init, y_gauss_init,
                                        max_shift=config.centroid_gaussian_fit_max_shift,
                                        max_nfev=config.centroid_gaussian_fit_max_nfev,
                                        method=gauss_fit_method)

                        else:
                            # Save a raw copy on which saturation will be checked
                            fr_img_raw = np.copy(fr_img)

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
                            intensity_values = max_avg_corrected[stripe_y, stripe_x]

                            # Refine the Gaussian init using the brightest stripe pixel and its
                            # 5x5 neighbourhood centroid (see fast-path above for rationale)
                            if gaussian_fit_enabled \
                                    and gauss_fit_method != 'moving' \
                                    and not moving_gaussian_fallback:
                                stripe_weights_clipped = np.maximum(intensity_values, 0).astype(np.float64)
                                if stripe_weights_clipped.size > 0 and np.max(stripe_weights_clipped) > 0:
                                    peak_idx = int(np.argmax(stripe_weights_clipped))
                                    peak_x = int(stripe_x[peak_idx])
                                    peak_y = int(stripe_y[peak_idx])
                                    neighbor_mask = ((stripe_x >= peak_x - 2) & (stripe_x <= peak_x + 2) &
                                                     (stripe_y >= peak_y - 2) & (stripe_y <= peak_y + 2))
                                    neighbor_weights = stripe_weights_clipped[neighbor_mask]
                                    neighbor_weight_sum = float(np.sum(neighbor_weights))
                                    if neighbor_weight_sum > 0:
                                        x_gauss_init = float(np.dot(
                                            stripe_x[neighbor_mask].astype(np.float64), neighbor_weights)) \
                                            / neighbor_weight_sum
                                        y_gauss_init = float(np.dot(
                                            stripe_y[neighbor_mask].astype(np.float64), neighbor_weights)) \
                                            / neighbor_weight_sum
                                    else:
                                        x_gauss_init = float(peak_x)
                                        y_gauss_init = float(peak_y)

                            if gaussian_fit_enabled:
                                if gauss_fit_method in ('moving', 'kinematic'):
                                    # Moving Gaussian on the full background-subtracted frame.
                                    gaussian_centroid = fitMovingGaussianCentroid2D(
                                        max_avg_corrected, x_gauss_init, y_gauss_init,
                                        moving_gaussian_omega, moving_L_init,
                                        sigma_init=moving_sigma_init,
                                        max_shift=config.centroid_gaussian_fit_max_shift,
                                        max_nfev=config.centroid_gaussian_fit_max_nfev,
                                        L_tight=(gauss_fit_method == 'kinematic'))
                                else:
                                    # Static Gaussian on the full background-subtracted frame.
                                    gaussian_centroid = fitGaussianCentroid2D(
                                        max_avg_corrected, x_gauss_init, y_gauss_init,
                                        segment_radius=config.centroid_gaussian_fit_radius,
                                        max_shift=config.centroid_gaussian_fit_max_shift,
                                        max_nfev=config.centroid_gaussian_fit_max_nfev,
                                        method=gauss_fit_method)

                    else:

                        # If the FF file is used, set the sequence number to the current frame number
                        seq_num = i

                        # Check the saturation on the maxpixel image as recorded, the thresholded image
                        #   only holds 0 and 1
                        fr_img_raw = ff_maxpixel_raw
                        stripe_y = half_frame_pixels_stripe[:, 1]
                        stripe_x = half_frame_pixels_stripe[:, 0]
                        intensity_values = max_avg_corrected[stripe_y, stripe_x]
                        if gaussian_fit_enabled:
                            if gauss_fit_method in ('moving', 'kinematic'):
                                # Moving Gaussian on the accumulated max-avg image (no per-frame
                                # frames available for FF input).
                                gaussian_centroid = fitMovingGaussianCentroid2D(
                                    max_avg_corrected, x_gauss_init, y_gauss_init,
                                    moving_gaussian_omega, moving_L_init,
                                    sigma_init=moving_sigma_init,
                                    max_shift=config.centroid_gaussian_fit_max_shift,
                                    max_nfev=config.centroid_gaussian_fit_max_nfev,
                                    L_tight=(gauss_fit_method == 'kinematic'))
                            else:
                                # Static Gaussian on the accumulated max-avg image.
                                gaussian_centroid = fitGaussianCentroid2D(
                                    max_avg_corrected, x_gauss_init, y_gauss_init,
                                    segment_radius=config.centroid_gaussian_fit_radius,
                                    max_shift=config.centroid_gaussian_fit_max_shift,
                                    max_nfev=config.centroid_gaussian_fit_max_nfev,
                                    method=gauss_fit_method)

                    # Moving-Gaussian outlier check: compare the fitted centroid to the
                    # per-frame weighted centroid (the Gaussian's own starting point).
                    # If the optimizer drifted more than centroid_moving_gaussian_max_deviation
                    # pixels from that starting point it likely landed on a spurious local minimum
                    # (background star, cosmic ray).  Retry with the weighted centroid as seed
                    # and max_shift clamped to the threshold so the spurious minimum is excluded.
                    # If the retry also fails or still drifts, fall back to the weighted centroid.
                    # Disabled when centroid_moving_gaussian_max_deviation == 0.
                    use_patch = (img_handle.input_type != 'ff') and fast_frame_photometry
                    gauss_max_dev = config.centroid_moving_gaussian_max_deviation
                    if gaussian_centroid is not None \
                            and gauss_max_dev > 0 \
                            and gauss_fit_method in ('moving', 'kinematic'):
                        if np.hypot(gaussian_centroid[0] - x_centroid_weighted,
                                    gaussian_centroid[1] - y_centroid_weighted) > gauss_max_dev:
                            # Retry seeded from the weighted centroid but with a tighter search
                            # radius that excludes the spurious local minimum found earlier.
                            # fit_patch is only defined for the fast-photometry video path.
                            if use_patch:
                                retry_centroid = fitMovingGaussianCentroid2DPatch(
                                    fit_patch, mg_x_min, mg_y_min,
                                    x_centroid_weighted, y_centroid_weighted,
                                    moving_gaussian_omega, moving_L_init,
                                    sigma_init=moving_sigma_init,
                                    max_shift=gauss_max_dev,
                                    max_nfev=config.centroid_gaussian_fit_max_nfev,
                                    L_tight=(gauss_fit_method == 'kinematic'))
                            else:
                                retry_centroid = fitMovingGaussianCentroid2D(
                                    max_avg_corrected,
                                    x_centroid_weighted, y_centroid_weighted,
                                    moving_gaussian_omega, moving_L_init,
                                    sigma_init=moving_sigma_init,
                                    max_shift=gauss_max_dev,
                                    max_nfev=config.centroid_gaussian_fit_max_nfev,
                                    L_tight=(gauss_fit_method == 'kinematic'))
                            if retry_centroid is not None and \
                                    np.hypot(retry_centroid[0] - x_centroid_weighted,
                                             retry_centroid[1] - y_centroid_weighted) <= gauss_max_dev:
                                gaussian_centroid = retry_centroid
                            else:
                                # Retry also wandered or failed; fall back to weighted centroid.
                                gaussian_centroid = None

                    if gaussian_centroid is not None:
                        x_centroid, y_centroid = gaussian_centroid

                    gaussian_compare_path = getattr(config, 'centroid_gaussian_compare_path', None)
                    if gaussian_compare_path and gaussian_fit_enabled:
                        with open(gaussian_compare_path, 'a') as fh:
                            fh.write('{:s},{:d},{:.6f},{:.6f},{:.6f},{:.6f},{:.6f},{:.6f},{:d}\n'.format(
                                os.path.basename(img_handle.name()), detected_line_index, frame_no,
                                x_centroid_weighted, y_centroid_weighted,
                                x_centroid, y_centroid, intensity_values.size,
                                int(gaussian_centroid is not None)))

                    # For moving/kinematic methods log per-frame fit diagnostics when requested.
                    moving_gauss_diag_path = getattr(config, 'centroid_moving_gaussian_diag_path', None)
                    if moving_gauss_diag_path and gaussian_fit_enabled \
                            and gauss_fit_method in ('moving', 'kinematic'):
                        if use_patch:
                            diag_result = fitMovingGaussianCentroid2DPatch(
                                fit_patch, mg_x_min, mg_y_min,
                                x_centroid_weighted, y_centroid_weighted,
                                moving_gaussian_omega, moving_L_init,
                                sigma_init=moving_sigma_init,
                                max_shift=config.centroid_gaussian_fit_max_shift,
                                max_nfev=config.centroid_gaussian_fit_max_nfev,
                                L_tight=(gauss_fit_method == 'kinematic'),
                                return_diagnostics=True)
                        else:
                            diag_result = fitMovingGaussianCentroid2D(
                                max_avg_corrected,
                                x_centroid_weighted, y_centroid_weighted,
                                moving_gaussian_omega, moving_L_init,
                                sigma_init=moving_sigma_init,
                                max_shift=config.centroid_gaussian_fit_max_shift,
                                max_nfev=config.centroid_gaussian_fit_max_nfev,
                                L_tight=(gauss_fit_method == 'kinematic'),
                                return_diagnostics=True)
                        diag_centroid, fit_diag = diag_result
                        if fit_diag is not None:
                            with open(moving_gauss_diag_path, 'a') as diag_fh:
                                diag_fh.write(
                                    '{},{},{:.3f},{:.4f},{:.4f},{:.4f},{:.4f},'
                                    '{:.6f},{:.6f},{:.6f},{:.4f},{},{},{},{}\n'.format(
                                        os.path.basename(img_handle.name()),
                                        detected_line_index, frame_no,
                                        x_centroid_weighted, y_centroid_weighted,
                                        diag_centroid[0] if diag_centroid is not None else float('nan'),
                                        diag_centroid[1] if diag_centroid is not None else float('nan'),
                                        fit_diag['initial_cost'], fit_diag['best_cost'],
                                        fit_diag['cost_ratio'], fit_diag['centroid_shift'],
                                        int(fit_diag['L_at_lower']), int(fit_diag['L_at_upper']),
                                        int(fit_diag['sigma_at_lower']), int(fit_diag['sigma_at_upper'])))

                    # Calculate intensity as the sum of threshold passer pixels on the stripe
                    intensity = int(np.sum(intensity_values))


                    # Calculate the background intensity as the media of the pixel values on the avepixel
                    #   in the same area as the meteor
                    background_intensity = np.median(avepixel_img[stripe_y, stripe_x])
                    
                    
                    #### Compute the signal-to-noise ratio

                    if intensity > 0:

                        # Count the number of threshold passer pixels in the stripe
                        source_px_count = int(np.sum(intensity_values > 0))

                        # Compute the standard deviation of the background
                        background_std = np.mean(img_handle.ff.stdpixel[half_frame_pixels_stripe[:,1],
                            half_frame_pixels_stripe[:,0]])

                        # Compute the SNR
                        snr = signalToNoise(intensity, source_px_count, background_intensity, background_std)

                    else:
                        source_px_count = 0
                        snr = 0

                    ###


                    # Count the number of saturated pixels (on original, non-gamma corrected image)
                    saturated_count = np.sum(
                        fr_img_raw[stripe_y, stripe_x] >= saturation_threshold_report
                        )

                    #### Write centroid crop diagnostic panel (optional) ####

                    # Written after centroiding so the PNG overlay shows the final
                    # centroid alongside the selected pixels and Gaussian init.
                    # Sampling is controlled by centroid_crop_diag_every_n (stride over
                    # centroided frames) and capped at centroid_crop_diag_max_frames total
                    # panels to avoid filling disk on long tracks.
                    if centroid_crop_diag_enabled \
                            and centroid_crop_diag_dumped < centroid_crop_diag_max_frames \
                            and ((frames_centroided % centroid_crop_diag_every_n) == 0):
                        try:
                            # Assemble the raw and background-subtracted images for the panel.
                            # For video input with no dark/flat/mask (fast photometry path)
                            # the background-subtracted view is reconstructed from the current
                            # frame on the fly.  For the full-calibration path and FF files,
                            # max_avg_corrected already contains the correct bg-subtracted image.
                            if img_handle.input_type != 'ff':
                                raw_diag_img = fr_img_raw
                                if fast_frame_photometry:
                                    if config.gamma != 1.0:
                                        bg_diag_img = Image.gammaCorrectionImage(
                                            fr_img.astype(np.float32), config.gamma, out_type=np.float32)
                                    else:
                                        bg_diag_img = fr_img.astype(np.float32)
                                    bg_diag_img = bg_diag_img - avepixel_img
                                    bg_diag_img[bg_diag_img < 0] = 0
                                else:
                                    bg_diag_img = max_avg_corrected
                            else:
                                # FF input: the accumulated maxpixel image serves as the
                                # "raw" view; there are no individual frames to show.
                                raw_diag_img = img_handle.ff.maxpixel
                                bg_diag_img = max_avg_corrected

                            saveCentroidCropDiagnostic(
                                centroid_crop_diag_path, img_handle.name(), detected_line_index,
                                frame_no, seq_num, raw_diag_img, bg_diag_img,
                                img_handle.ff.maxpixel, img_handle.ff.avepixel, img_handle.ff.stdpixel,
                                img_thres, flattened_weights, detected_line,
                                threshold_frame_pixels, half_frame_pixels, half_frame_pixels_stripe,
                                x_centroid_weighted, y_centroid_weighted, x_gauss_init, y_gauss_init,
                                x_centroid, y_centroid, intensity, background_intensity, snr,
                                saturated_count, source_px_count, gaussian_centroid is not None)
                            centroid_crop_diag_dumped += 1

                        except Exception as e:
                            log.debug('Centroid crop diagnostic failed on frame {:.3f}: {}'.format(
                                frame_no, repr(e)))

                    # Rescale the centroid position and intensity back to the pre-binned size. Pixel centres
                    #   are at integer coordinates, so the centre of the binned pixel i is at
                    #   bin_factor*i + (bin_factor - 1)/2 on the full size image
                    if (img_handle.input_type != 'ff') and (config.detection_binning_factor > 1):
                        bin_factor = config.detection_binning_factor
                        x_centroid = x_centroid*bin_factor + (bin_factor - 1)/2.0
                        y_centroid = y_centroid*bin_factor + (bin_factor - 1)/2.0

                        # Rescale the intensity only if the binning method was 'average'
                        if config.detection_binning_method == 'avg':
                            intensity *= config.detection_binning_factor**2

                    logDebug("centroid: fr {:>12.3f}, x {:>7.2f}, y {:>7.2f}, intens {:g}, runtime: {:.6f} s".format(frame_no, \
                        x_centroid, y_centroid, intensity, time() - t_centroid))

                    # Add computed centroid to the centroid list
                    centroids.append([
                        frame_no, seq_num, 
                        x_centroid, y_centroid, 
                        intensity, background_intensity, snr, saturated_count
                        ])
                    frames_centroided += 1

            logDebug('Centroiding summary: {:g} frames in range, {:g} centroided, '
                '{:g} skipped (no pixels), {:g} skipped (zero weights)'.format(
                frame_max - frame_min + 1, frames_centroided, skipped_no_pixels, 
                skipped_zero_weights))


            # Filter centroids (confirm propagation)
            n_before_filter = len(centroids)
            centroids = filterCentroids(centroids, config.centroids_max_deviation, 
                config.centroids_max_distance, debug=debug, 
                filter_frame_gaps=config.centroids_filter_frame_gaps)

            # Convert to numpy array for easy slicing
            centroids = np.array(centroids)
            logDebug('After filterCentroids: {:g} -> {:g} centroids'.format(
                n_before_filter, len(centroids)))


            logDebug('Filtering centroids close to the edge or the mask...')

            # Extract x and y coordinates
            centroid_xy = centroids[:, 2:4]

            # Filter out centroids that are too close to the edge or the mask
            _, valid_flags = edge_filter.filterCoordinates(centroid_xy)
            n_before_edge = len(centroids)
            centroids = centroids[valid_flags]
            logDebug('After edge/mask filtering: {:g} -> {:g} centroids'.format(
                n_before_edge, len(centroids)))

            # Reject the solution if there are too few centroids
            if len(centroids) < config.line_minimum_frame_range_det:
                logDebug('REJECTED: Too few centroids after filtering: {:g} < {:g} (line_minimum_frame_range_det)'.format(
                    len(centroids), config.line_minimum_frame_range_det))
                continue

            # Check that the detection has a surface brightness above the background
            if np.max(centroids[:, 4]) < min_patch_intensity:
                logDebug('REJECTED: Max patch intensity too low: {:.1f} < {:.1f} (min_patch_intensity)'.format(
                    np.max(centroids[:, 4]), min_patch_intensity))
                continue


            # Check the detection if it has the proper angular velocity
            ang_vel, ang_vel_status = checkAngularVelocity(centroids, config)
            if not ang_vel_status:
                logDebug('REJECTED: Angular velocity out of range: {:.2f} deg/s'.format(ang_vel))
                continue

            logDebug('ACCEPTED: {:g} centroids, frame range {:.1f} - {:.1f}, ang_vel {:.2f} deg/s'.format(
                len(centroids), centroids[0,0], centroids[-1,0], ang_vel))

            # If the FTPdetectinfo format is requested, exclude the sequence number column from centroids
            if not asgard:
                centroids = np.delete(centroids, 1, axis=1)


            # Append the result to the meteor detections
            meteor_detections.append([rho_cams, theta_cams, centroids])


            logDebug('Running time:', time() - t_all)


            
            # Plot centroids to image
            if debug:
                fig, (ax1, ax2) = plt.subplots(nrows=2, figsize=(10, 8))
                
                ax1.imshow(img_handle.ff.maxpixel - img_handle.ff.avepixel, cmap='gray')
                ax1.scatter(centroids[:,1], centroids[:,2], s=5, c='r', edgecolors='none')
                ax1.set_title('Centroids on maxpixel - avepixel')

                # Plot lightcurve
                ax2.plot(centroids[:,0], centroids[:,3])
                ax2.set_xlabel('Frame')
                ax2.set_ylabel('Intensity')
                ax2.set_title('Lightcurve')

                fig.tight_layout()
                plt.show()


    # The same object can be detected around different lines (e.g. both edges of a wide track). For
    #   frame-based input, the thresholded images of the time windows tell whether two detections are inside
    #   one extended object (the centroids are scaled to the unbinned image, the windows are binned)
    # The centroids are in the unbinned image, the distances of the detection in the binned image
    bin_factor = config.detection_binning_factor if (img_handle.input_type != 'ff') else 1

    connected = None
    if window_points:
        def toBinned(coord):
            return (coord - (bin_factor - 1)/2.0)/bin_factor
        def connected(frame, x1, y1, x2, y2):
            return windowThresholdConnected(window_points, frame, toBinned(x1), toBinned(y1), toBinned(x2),
                toBinned(y2))

    meteor_detections = removeDuplicateDetections(meteor_detections,
        bin_factor*config.ransac3d_distance_thresh, bin_factor*config.stripe_width, x_col=(2 if asgard else 1), connected=connected,
        max_connected_dist=bin_factor*config.stripe_width/2.0)

    # Join the pieces of tracks which were centroided piece by piece
    meteor_detections = joinContinuousDetections(meteor_detections, config.ransac3d_max_gap_frame,
        config.ransac3d_max_gap_spatial, config.ransac3d_stitch_dist_thresh, img_handle.ff.nrows,
        img_handle.ff.ncols, x_col=(2 if asgard else 1), bin_factor=bin_factor)

    # Once detection is done on this data, clear the cache for the thresholding function
    Image.thresholdImgMemoCache.clearCache()
    Image.thresholdImgWithWeightsMemoCache.clearCache()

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


def encodesAccurateTimes(img_handle):
    """ Whether the frame numbers of a detection in FTPdetectinfo are set from the accurate times of its frames with
        the measured frame rate of the input (UWO vid/PNG, FRIPON/FITS). An input with a table of frame times (e.g.
        --frametimes) is not: its frame numbers are set from the table (ftpCentroidFrames), as its rolling shutter
        offsets are fractions of a frame period of the camera, not of the spacing of its images (rollingShutterFPS).

    Arguments:
        img_handle: [InputType] The input of the detection.

    Return:
        [bool] True if the frame numbers are set from the accurate times with the measured frame rate.
    """

    return img_handle.hasAccurateTime() and (getattr(img_handle, 'frame_time_table', None) is None)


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
        help="Show debug info on the screen.")

    arg_parser.add_argument('-i', '--debugplots', action="store_true", \
        help="""Show graphs (calibrated image, thresholded image, detected lines) which can help adjust the detection settings. """)

    arg_parser.add_argument('--frames', metavar='START,END', type=str, \
        help="""Restrict detection to a range of frames, e.g. --frames 0,1000. The end frame will be padded up to the next chunk window boundary. """)

    arg_parser.add_argument('--debugcentroids', action='store_true', \
        help="Write centroid diagnostic output (per-frame PNG crop panels + CSV, moving Gaussian fit CSV, "
             "weighted-vs-Gaussian comparison CSV) to the output directory. "
             "All detections are sampled at every centroided frame.")

    # Parse the command line arguments
    cml_args = arg_parser.parse_args()

    #########################

    # Resolve input paths to absolute paths so that bare relative file names (e.g. 'dump.vid') don't
    #   collapse to an empty directory when their parent is derived
    cml_args.dir_path = [os.path.abspath(dir_path) for dir_path in cml_args.dir_path]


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
    if cml_args.debug:
        console_level = logging.DEBUG
    else:
        console_level = logging.INFO

    log_manager = LoggingManager()
    log_manager.initLogging(config, 'detection_', safedir=os.path.dirname(cml_args.dir_path[0]), 
                            console_level=console_level)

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
        


    # Load mask, dark, flat
    mask, dark, flat_struct = loadImageCalibration(main_dir, config, dtype=img_handle_main.ff.dtype, \
        byteswap=img_handle_main.byteswap)


    # Init results list
    results_list = []

    # Separate list for debug summary (includes maxpixel reference)
    debug_summary_list = []

    # Open a file for results
    results_path = out_dir
    results_name = config.stationID + "_" + img_handle_main.beginning_datetime.strftime("%Y%m%d_%H%M%S_%f")

    # All centroid diagnostic outputs are gated on --debugcentroids so they
    # never appear in routine detection runs.
    config.centroid_gaussian_compare_path = None
    config.centroid_crop_diag_path = None
    config.centroid_moving_gaussian_diag_path = None
    config.centroid_crop_diag_max_frames = 9999   # effectively unlimited
    config.centroid_crop_diag_detection_index = -1 # all detections
    config.centroid_crop_diag_every_n = 1          # every centroided frame

    if cml_args.debugcentroids:
        diag_subdir = os.path.join(results_path, 'centroid_diag')
        mkdirP(diag_subdir)
        config.centroid_crop_diag_path = diag_subdir

        if config.centroid_gaussian_fit:
            config.centroid_gaussian_compare_path = os.path.join(
                results_path, results_name + '_gaussian_centroids.csv')
            with open(config.centroid_gaussian_compare_path, 'w') as fh:
                fh.write('source,track_index,frame,x_weighted,y_weighted,x_gaussian,y_gaussian,n_pixels,fit_success\n')

            if config.centroid_gaussian_fit_method in ('moving', 'kinematic'):
                config.centroid_moving_gaussian_diag_path = os.path.join(
                    results_path, results_name + '_moving_gauss_diag.csv')
                with open(config.centroid_moving_gaussian_diag_path, 'w') as fh:
                    fh.write('source,track_index,frame,x_weighted,y_weighted,'
                             'x_diag,y_diag,initial_cost,best_cost,cost_ratio,'
                             'centroid_shift,L_at_lower,L_at_upper,'
                             'sigma_at_lower,sigma_at_upper\n')

        log.info('Writing centroid diagnostics to {:s}'.format(diag_subdir))

    if cml_args.debug:
        results_file = open(os.path.join(results_path, results_name + '_results.txt'), 'w')

    total_meteors = 0

    # Parse the optional frame range
    frame_range = None
    if cml_args.frames is not None:
        try:
            parts = cml_args.frames.split(',')
            frame_range = (int(parts[0]), int(parts[1]))
            print('Restricting detection to frames {:g} - {:g}'.format(frame_range[0], frame_range[1]))
        except (ValueError, IndexError):
            print('Error: --frames must be in the format START,END (e.g. --frames 0,1000)')
            sys.exit(1)

    # Run meteor search on every file
    for img_handle in img_handle_list:

        logDebug('--------------------------------------------')
        logDebug(img_handle.name())

        # Run the meteor detection algorithm
        meteor_detections = detectMeteors(img_handle, config, flat_struct=flat_struct, dark=dark, mask=mask, \
            debug=cml_args.debugplots, asgard=(cml_args.asgard is not None), frame_range=frame_range)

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

            # Measured fps to write for this meteor (None -> use the run-wide config fps)
            meteor_fps = None

            # For FF files, take the existing FF name, encoding the time as FF + pick_frame
            if img_handle.input_type == 'ff':
                ff_file_name = img_handle.name()

            # For inputs with accurate per-frame timestamps (UWO vid/PNG, FRIPON/FITS), encode the real
            #   frame times into the (reference time, frame number) + measured fps representation so it
            #   round-trips to the true timestamp: frame = (actual_time - ref_time)*fps_measured, and a
            #   reader recovers actual_time = ref_time + frame/fps_measured.
            #   Inputs with a table of frame times (e.g. --frametimes) are encoded from the table below instead, as
            #   their rolling shutter offsets are in frames of the camera, not of the image spacing (rollingShutterFPS)
            elif encodesAccurateTimes(img_handle):

                # Round the measured fps to the precision actually stored in the FTPdetectinfo header
                #   (2 decimals). The fps is only a scaling constant for the frame axis, so the per-frame
                #   times round-trip exactly as long as the same value is used to encode the frame numbers
                #   here and to decode them on read (the header value). Using the full-precision fps here
                #   while the reader uses the rounded header value would introduce a drift that grows with
                #   time from the reference (~1 ms over a 10 s event).
                fps_meas = round(img_handle.fps, 2)

                # Full sub-frame-accurate time of the first pick
                ref_time_full = subframePickTime(img_handle, centroids[0][0], fps_meas)

                # Construct the FF file name from the first pick time (millisecond precision)
                ff_file_name = FFfile.constructFFName(config.stationID, ref_time_full)

                # Use the millisecond-truncated reference time that a reader will recover from the FF
                #   name, so the round-trip is exactly consistent
                ref_time = FFfile.filenameToDatetime(ff_file_name)

                # Recompute frame numbers from the real times relative to the reference time. Operate on a
                #   copy so the original frames are preserved for the ASGARD loop below.
                centroids = centroids.copy()
                for entry in centroids:
                    entry[0] = (subframePickTime(img_handle, entry[0], fps_meas) - ref_time).total_seconds()\
                        *fps_meas

                meteor_fps = fps_meas

            # For other non-FF inputs, construct the FF name from the station ID and the first pick time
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
            #   file give the times of the centroids (a copy, the frames are still used below for the event files).
            #   Not for an input with accurate frame times, whose frame numbers were already set from the times
            #   above (with the measured frame rate)
            if (meteor_fps is None) and (getattr(img_handle, 'frame_time_table', None) is not None):
                centroids = ftpCentroidFrames(img_handle, centroids, ff_file_name, config.fps)


            # Append to the results list (carry the measured fps when available so the FTPdetectinfo
            #   header reflects the true fps for this meteor)
            if meteor_fps is not None:
                results_list.append([ff_file_name, meteor_No, rho, theta, centroids, meteor_fps])
            else:
                results_list.append([ff_file_name, meteor_No, rho, theta, centroids])

            # Store data for debug summary (includes maxpixel for image display)
            if cml_args.debugplots:
                debug_summary_list.append([ff_file_name, meteor_No, rho, theta, centroids, 
                    np.copy(img_handle.ff.maxpixel)])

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

    # Show a summary of all detections if debug plots are enabled
    if cml_args.debugplots and debug_summary_list:
        showDetectionSummary(debug_summary_list, config)
