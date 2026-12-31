""" Find the flares of a fireball in the light of its frames.

The fireball is cut out of every frame in a box like the one of the FR files, and the counts of the box above
the sky are its light curve. If the box is saturated and the whole frame is known, the light of the whole
frame is taken. A flare is a peak of the light curve in magnitudes, or a step to a brighter level, if it is
larger than the noise. The limits are low, as it is easier for the user to discard a wrong flare than to see
one which is missing.

The light is not calibrated. Only the frame in which every flare reaches its peak is given, not where the
flare begins and ends.
"""

from __future__ import print_function, division, absolute_import

import collections

import numpy as np
from scipy.signal import find_peaks

from RMS.Routines.SkyNoise import robustStd


# A peak or a step has to be this high (mag), and higher than the noise of the light curve by this factor (a
#   step by twice of it). The noise is taken up to this time before and after it (s)
MIN_RISE, NOISE_FACTOR, NOISE_TIME = 0.035, 2.8, 1.0

# It also has to be higher than the noise of the sky by this factor. In magnitudes this noise grows as the
#   fireball fades
SKY_FACTOR = 6.0

# A peak rises and falls within the first time, and a step rises within the second one and stays bright (s)
PEAK_TIME, STEP_TIME = 0.6, 0.08

# This part of the brightest light is added before the logarithm is taken, so the noise is not amplified where
#   the fireball is faint
LIGHT_FLOOR = 0.02

# Level of a saturated pixel on the scale from 0 to 255, and the part of the box which has to be saturated for
#   taking the light of the whole frame
SATURATED_LEVEL, SATURATED_PART = 250, 0.2

# Side of the box relative to the longer side of the image, as the boxes of 100 px of RMS on 1280 px
BOX_FRACTION = 100/1280.0

# The light of the whole frame counts from this many times its noise
MIN_FRAME_LIGHT = 30

# Time before the first and after the last pick in which flares are looked for, while the frame is still lit
#   up (s)
TIME_BEFORE, TIME_AFTER = 0.32, 1.0

# Frames without the meteor before and after these times, for the background and the light of the empty frame
EMPTY_TIME, EMPTY_FRAMES = 3.0, 60

# Fewest frames and picks with which flares can be found
MIN_FRAMES, MIN_PICKS = 8, 3

# Boxes of an FR file with a smaller side are not used (px)
MIN_BOX = 20


# Cut-out of the meteor on one frame: the frame, the centre (px), and the images of the meteor and of the
#   background on the scale from 0 to 255. The background is None if it is not known
MeteorBox = collections.namedtuple('MeteorBox', ['frame', 'yc', 'xc', 'image', 'background'])

# Flare: the frame in which it reaches its peak, and how much brighter it is than the light around it (mag)
Flare = collections.namedtuple('Flare', ['frame', 'rise'])

# Light curve of the meteor: the frames, the counts above the background, their noise, and if they are of the
#   whole frame and not only of the box
LightCurve = collections.namedtuple('LightCurve', ['frames', 'counts', 'noise', 'whole_frame'])


### Light of the box ###


def boxLight(box):
    """ Light of a box above its background.

    Arguments:
        box: [MeteorBox] The box.

    Return:
        [float] Sum of the pixels.
    """

    background = np.median(box.image) if (box.background is None) else box.background
    return np.maximum(box.image.astype(float) - background, 0).sum()


def mergeFrames(boxes):
    """ Keep one box per frame, the one with the most light, sorted by frame.

    Arguments:
        boxes: [list] MeteorBox of every detection.

    Return:
        [list] Sorted MeteorBox objects.
    """

    best = {}
    for box in boxes:
        if (box.frame not in best) or (boxLight(box) > boxLight(best[box.frame])):
            best[box.frame] = box

    return [best[frame] for frame in sorted(best)]


def brightSpot(img):
    """ Position of the brightest 2% of the pixels relative to the centre of an image.

    Arguments:
        img: [ndarray] Image.

    Return:
        [tuple] y, x: [floats] Position (px).
    """

    # Without any light there is no spot
    y, x = np.nonzero(img >= max(np.percentile(img, 98), 1))
    if not len(y):
        return 0.0, 0.0

    return y.mean() - (img.shape[0] - 1)/2.0, x.mean() - (img.shape[1] - 1)/2.0


def boxCounts(boxes):
    """ Light of the boxes above the sky.

    Arguments:
        boxes: [list] MeteorBox of every frame, sorted by frame and one per frame.

    Return:
        [tuple] counts, saturated, side: [ndarray, ndarray, int] Counts and saturated part of every box, and
            the side of the square in which they were taken (px).
    """

    images = [box.image.astype(float) - (0 if (box.background is None) else box.background) for box in boxes]

    # RMS changes the size of the boxes, which would make steps in the light. So the light is taken in a
    #   square of the size of the smallest box, which follows the bright spot of the meteor
    side = min(min(img.shape) for img in images)
    spots = np.array([brightSpot(img) if (min(img.shape) > side) else (0.0, 0.0) for img in images])
    spots = np.pad(spots, ((2, 2), (0, 0)), mode='edge')
    spots = [np.median(spots[k:k + 5], 0) for k in range(len(images))]

    counts, saturated, edges = [], [], []
    for box, img, spot in zip(boxes, images, spots):

        y, x = [int(np.clip(round((size - side)/2.0 + shift), 0, size - side))
                for size, shift in zip(img.shape, spot)]
        square = (slice(y, y + side), slice(x, x + side))

        counts.append(img[square].sum())
        saturated.append((box.image[square] >= SATURATED_LEVEL).mean())
        edges.append(np.median(np.concatenate([edge.ravel() for edge in (img[:3], img[-3:], img[:, :3],
                                                                         img[:, -3:])])))

    # The level of the sky is the same on all frames, as a flare also lights up the edge of the box
    return np.array(counts) - np.percentile(edges, 10)*side**2, np.array(saturated), side


### Light of the whole frame ###


def emptyFrameLight(light):
    """ Level and noise of the sum of the whole frame without the meteor.

    Arguments:
        light: [ndarray] Sums of the frames.

    Return:
        [tuple] level, noise: [floats]
    """

    # The noise is the change between consecutive frames among the darkest ones
    dark = light <= np.percentile(light, 40)
    changes = np.diff(light)[dark[1:] & dark[:-1]]
    level = np.percentile(light, 5)
    noise = max(robustStd(changes)/2**0.5, 1.0) if (len(changes) > 4) else 1e-4*level

    return level, max(noise, 1e-9)


def wholeFrameCounts(frames, frame_light, fps):
    """ Light of the whole frame, which still rises when the box is saturated.

    Arguments:
        frames: [ndarray] Frames of the meteor.
        frame_light: [dict] Sum of the whole frame, as {frame: sum}, also of some frames without the meteor.
        fps: [float] Frames per second.

    Return:
        [tuple] counts, noise: [ndarray, float] Light of the frames above the level without the meteor, and
            its noise.
    """

    near = [k for k in sorted(frame_light) if (frames[0] - fps <= k <= frames[-1] + fps)]
    level, noise = emptyFrameLight(np.array([frame_light[k] for k in near], float))

    return np.array([frame_light[k] for k in frames], float) - level, noise


### Finding the flares ###


def skyNoise(counts):
    """ Noise of a light curve on its fainter half, where it is the noise of the sky.

    Arguments:
        counts: [ndarray] Light above the background.

    Return:
        [float] Noise (counts).
    """

    # The second differences don't see the trend of the light. Their noise is larger by this factor
    return robustStd(np.diff(counts, 2)[counts[1:-1] <= np.median(counts)])/6**0.5


def findRises(counts, floor, fps):
    """ Find the peaks and the steps of a light curve.

    Arguments:
        counts: [ndarray] Light above the background on every frame.
        floor: [float] Lowest light which is added before the logarithm is taken (counts).
        fps: [float] Frames per second.

    Return:
        [dict] Height (mag) of every peak and step, as {index: height}.
    """

    light = np.maximum(counts, 0) + max(LIGHT_FLOOR*np.percentile(counts, 95), floor)
    curve = 2.5*np.log10(light)

    # Lowest height on every frame. The flares of the rest of the meteor would raise the noise, so it is taken
    #   around the frame
    changes, half = np.diff(curve, 2), max(int(round(NOISE_TIME*fps)), 6)
    noise = [robustStd(changes[max(i - 1 - half, 0):i + half]) for i in range(len(curve))]
    noise = np.minimum(noise, robustStd(changes))/6**0.5
    limit = np.maximum(NOISE_FACTOR*noise, SKY_FACTOR*1.0857*skyNoise(counts)/light)
    limit = np.maximum(limit, MIN_RISE)

    ### Peaks ###

    peaks, properties = find_peaks(curve, prominence=MIN_RISE, wlen=max(int(round(PEAK_TIME*fps)) | 1, 5))
    rises = {int(i): float(height) for i, height in zip(peaks, properties['prominences'])
             if height >= limit[i]}

    ### Steps, after which the light stays bright ###

    step = max(int(round(STEP_TIME*fps)), 1)
    near, wide = max(int(round(2*STEP_TIME*fps)), 2), max(int(round(5*STEP_TIME*fps)), 4)
    change = np.r_[np.zeros(step), curve[step:] - curve[:-step]]

    for i in range(step + near, len(curve) - near):

        # The fastest rise around, which is not the one of a peak
        if (change[i] < change[i - near:i + near + 1].max()) or any(-step <= j - i <= near for j in rises):
            continue

        # Leave out how fast the light rises anyway
        around = np.r_[change[max(i - wide, step):i - step], change[i + step + 1:i + wide]]
        height = change[i] - max(np.median(around), 0)

        stays = abs(np.median(curve[i + 1:i + 1 + near]) - curve[i]) <= change[i]/2
        if stays and (height >= max(limit[i], 2*NOISE_FACTOR*noise[i])):
            rises[i] = float(height)

    ### If the light stays bright before it is highest, take the frame where the rise ends ###

    ends = {}
    for i, height in rises.items():

        end = i
        while (end > 0) and (curve[i] - curve[end - 1] <= min(MIN_RISE, height/3)):
            end -= 1

        # A peak can be on two frames, and the brighter one is taken
        if (i in peaks) and (i - end == 1):
            end = i

        ends[end] = max(height, ends.get(end, 0))

    return ends


def findFlares(boxes, fps, frame_light=None):
    """ Find the flares of a meteor.

    Arguments:
        boxes: [list] MeteorBox of every frame.
        fps: [float] Frames per second.

    Keyword arguments:
        frame_light: [dict] Sum of the whole frame, as {frame: sum}. The light of the box stays flat while it
            is saturated, so the flares are looked for in the whole frame there. None by default (e.g. for FR
            files, which only have the box).

    Return:
        [tuple] flares, light_curve: Flare objects sorted by frame, and the LightCurve, None if there are too
            few frames. It is of the whole frame if the box is saturated and the whole frame is known.
    """

    boxes = mergeFrames(boxes)
    if len(boxes) < MIN_FRAMES:
        return [], None

    frames = np.array([box.frame for box in boxes])
    counts, saturated, side = boxCounts(boxes)
    rises = findRises(counts, side**2, fps)
    light_curve = LightCurve(frames, counts, skyNoise(counts), False)

    if (saturated.max() >= SATURATED_PART) and frame_light and all(k in frame_light for k in frames):

        counts, noise = wholeFrameCounts(frames, frame_light, fps)
        light_curve = LightCurve(frames, counts, noise, True)

        # The flares of the whole frame replace those of the box where it is saturated
        whole = {i: height for i, height in findRises(counts, 1.0, fps).items()
                 if saturated[max(i - 1, 0):i + 2].max() >= SATURATED_PART}
        rises = {i: height for i, height in rises.items() if all(abs(i - j) > 2 for j in whole)}
        rises.update(whole)

    return [Flare(int(frames[i]), rises[i]) for i in sorted(rises)], light_curve


### Boxes from an FR file or from the frames of a video ###


def pickPosition(frame, pick_frames, pick_values):
    """ Position of the meteor on a frame from the picks: interpolated between them, and along a line through
        the closest picks before the first and after the last one.

    Arguments:
        frame: [int] Frame.
        pick_frames: [ndarray] Sorted frames of the picks.
        pick_values: [ndarray] One coordinate of the picks.

    Return:
        [float] The coordinate on the frame.
    """

    if pick_frames[0] <= frame <= pick_frames[-1]:
        return float(np.interp(frame, pick_frames, pick_values))

    closest = slice(0, 6) if (frame < pick_frames[0]) else slice(-6, None)
    return float(np.polyval(np.polyfit(pick_frames[closest], pick_values[closest], 1), frame))


def cutBox(img, yc, xc, side):
    """ Cut a square out of an image. Outside of the image its edge is repeated.

    Arguments:
        img: [ndarray] Image.
        yc, xc: [int] Centre of the square.
        side: [int] Side of the square (px).

    Return:
        [ndarray] The square.
    """

    y_beg, x_beg = yc - side//2, xc - side//2
    y = np.clip(np.arange(y_beg, y_beg + side), 0, img.shape[0] - 1)
    x = np.clip(np.arange(x_beg, x_beg + side), 0, img.shape[1] - 1)

    return img[np.ix_(y, x)].copy()


def boxesFromFR(fr, picks=None, line=None, background=None):
    """ Take the boxes of a meteor out of an FR file: those of the lines which follow the picks, or without
        picks those of one line.

    Arguments:
        fr: [fr_struct] Contents of the FR file.

    Keyword arguments:
        picks: [dict] Positions of the meteor, as {frame: (x, y)}, at least MIN_PICKS. None by default.
        line: [int] Index of the line to take if there are no picks. None by default, for the one with the
            most light.
        background: [ndarray] Average image of the FF file of the same time. None by default, then the sky
            level of every box is its background.

    Return:
        [list] MeteorBox objects.
    """

    lines = []
    for i in range(fr.lines):

        boxes = []
        for frame, yc, xc, img in zip(fr.t[i], fr.yc[i], fr.xc[i], fr.frames[i]):

            # The last row and column of a box with an odd size are empty, so they are left out
            yc, xc, side = int(yc), int(xc), min(img.shape)//2*2
            if side >= MIN_BOX:
                boxes.append(MeteorBox(int(frame), yc, xc, img[:side, :side],
                    None if (background is None) else cutBox(background, yc, xc, side).astype(np.float32)))

        lines.append(boxes)

    ### Without picks, take one line ###

    if picks is None:

        if (line is None) and lines:
            line = int(np.argmax([sum(boxLight(box) for box in boxes) for boxes in lines]))

        return lines[line] if lines else []

    ### Take the lines in which the meteor is in the box on most of the frames between the picks ###

    pick_frames = np.array(sorted(picks))
    pick_x, pick_y = np.array([picks[frame] for frame in pick_frames], float).T

    # An FR file can also have other meteors
    followed = []
    for boxes in lines:

        inside = [(abs(pickPosition(box.frame, pick_frames, pick_y) - box.yc) <= box.image.shape[0]/2.0)
                  and (abs(pickPosition(box.frame, pick_frames, pick_x) - box.xc) <= box.image.shape[1]/2.0)
                  for box in boxes if pick_frames[0] <= box.frame <= pick_frames[-1]]

        if inside and (np.mean(inside) > 0.5):
            followed += boxes

    return followed


def frameRange(first_pick, last_pick, fps, total_frames):
    """ Frames to read for finding the flares of a meteor.

    Arguments:
        first_pick, last_pick: [int] Frames of the first and the last pick.
        fps: [float] Frames per second.
        total_frames: [int] Number of frames there are.

    Return:
        [tuple] first, last: [ints] The first and the last frame to read.
    """

    first = first_pick - int(round(TIME_BEFORE*fps)) - int(EMPTY_TIME*fps)
    last = last_pick + int(round(TIME_AFTER*fps)) + EMPTY_FRAMES

    return max(first, 0), min(last, total_frames - 1)


def boxesFromFrames(images, picks, fps, span=None):
    """ Cut the meteor out of the frames of a video, along its picks.

    Arguments:
        images: [iterable] (frame, image) of the frames of frameRange, in order. The images go from 0 to 255.
            Only a few are kept in memory.
        picks: [dict] Positions of the meteor, as {frame: (x, y)}, at least MIN_PICKS.
        fps: [float] Frames per second.

    Keyword arguments:
        span: [tuple] Frames of the first and the last pick, if there are more picks than those which give the
            position. None by default.

    Return:
        [tuple] boxes, frame_light: The MeteorBox objects and the sums of the whole frames, as {frame: sum}.
    """

    pick_frames = np.array(sorted(picks))
    pick_x, pick_y = np.array([picks[frame] for frame in pick_frames], float).T
    first_pick, last_pick = (pick_frames[0], pick_frames[-1]) if (span is None) else span
    first, last = first_pick - int(round(TIME_BEFORE*fps)), last_pick + int(round(TIME_AFTER*fps))

    ### Read the frames ###

    cuts, frame_light, empty_before, empty_after, side = [], {}, [], [], 0
    for frame, img in images:

        side = int(round(BOX_FRACTION*max(img.shape)/2))*2
        frame_light[frame] = float(img.sum(dtype=np.float64))

        # Keep a few frames without the meteor for the background
        if (frame < first - 5) and (frame%2 == 0):
            empty_before = (empty_before + [img])[-15:]
        elif (frame > last + 5) and (frame%5 == 0):
            empty_after.append(img)

        if first <= frame <= last:
            yc, xc = [int(np.clip(round(pickPosition(frame, pick_frames, values)), 0, size - 1))
                      for values, size in ((pick_y, img.shape[0]), (pick_x, img.shape[1]))]
            cuts.append((frame, yc, xc, cutBox(img, yc, xc, side)))

    if not cuts:
        return [], frame_light

    ### Keep the frames outside the picks only while the frame is lit up ###

    # With a faint meteor there is just the sky, in which flares would be found by chance
    level, noise = emptyFrameLight(np.array([frame_light[frame] for frame in sorted(frame_light)]))
    lit = lambda frame: (frame in frame_light) and (frame_light[frame] - level > MIN_FRAME_LIGHT*noise)

    while (first_pick - 1 >= cuts[0][0]) and lit(first_pick - 1):
        first_pick -= 1
    while (last_pick + 1 <= cuts[-1][0]) and lit(last_pick + 1):
        last_pick += 1

    ### Background ###

    empty = empty_after if (len(empty_after) >= 3) else empty_before
    background = np.median(empty, 0).astype(np.float32) if (len(empty) >= 3) else None

    boxes = [MeteorBox(frame, yc, xc, img, None if (background is None) else cutBox(background, yc, xc, side))
             for frame, yc, xc, img in cuts if first_pick <= frame <= last_pick]

    return boxes, frame_light
