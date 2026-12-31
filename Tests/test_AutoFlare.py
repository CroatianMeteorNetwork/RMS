"""
Tests of the flare detector, on synthetic meteors with known flares.
"""

import numpy as np
import pytest

from RMS.Formats.FRbin import fr_struct
from RMS.Routines import AutoFlare


FPS = 25.0
WIDTH, HEIGHT = 640, 360

# Frames with the meteor, frames of the whole video, and level of the sky
FIRST, LAST, TOTAL = 100, 150, 260
SKY = 30


def position(frame):
    """ True position (x, y) of the meteor on a frame. """

    return 100 + 7.0*(frame - FIRST), 80 + 3.0*(frame - FIRST)


def renderFrames(flares, peak=60.0, amplitude=1.5, seed=1, sigma=1.8):
    """ Frames of a meteor which moves over a noisy sky.

    Arguments:
        flares: [list] Frames of the peaks of the flares.

    Keyword arguments:
        peak: [float] Height of the meteor above the sky without the flares (counts). Above 225 it saturates.
        amplitude: [float] Amplitude of the flares (mag).
        seed: [int] Seed of the noise.
        sigma: [float] Size of the meteor (px).

    Return:
        [list] Images (uint8).
    """

    # The noise of every frame is another part of the same large image, which is much faster than making it
    #   every time
    rng = np.random.RandomState(seed)
    noise = rng.normal(0, 2, (HEIGHT + 100, WIDTH + 100)).astype(np.float32)
    images = []

    for frame in range(TOTAL):

        y0, x0 = rng.randint(0, 100, 2)
        img = SKY + noise[y0:y0 + HEIGHT, x0:x0 + WIDTH]

        if FIRST <= frame <= LAST:

            # The meteor gets brighter and then fainter, and a flare rises faster than it decays
            magnitude = -2.0*(1 - ((frame - FIRST)/float(LAST - FIRST)*2 - 1)**2)
            for flare in flares:
                magnitude -= amplitude*np.exp(-abs(frame - flare)/(0.7 if (frame < flare) else 1.8))

            # The meteor is round and only covers a part of the image
            x, y = position(frame)
            half = int(8.4*sigma)
            y_beg, x_beg = max(int(y) - half, 0), max(int(x) - half, 0)
            y_end, x_end = min(int(y) + half + 1, HEIGHT), min(int(x) + half + 1, WIDTH)
            y_grid, x_grid = np.mgrid[y_beg:y_end, x_beg:x_end]
            dist2 = (x_grid - x)**2 + (y_grid - y)**2
            img[y_grid, x_grid] += peak*10**(-0.4*(magnitude + 2.0))*np.exp(-dist2/(2*sigma**2))

        images.append(np.clip(np.rint(img), 0, 255).astype(np.uint8))

    return images


def cutMeteor(images, picks=None, **kwargs):
    """ Boxes and light of the frames, from picks on every fifth frame if they are not given. """

    if picks is None:
        picks = {frame: position(frame) for frame in range(FIRST, LAST + 1, 5)}

    first, last = AutoFlare.frameRange(min(picks), max(picks), FPS, len(images))
    return AutoFlare.boxesFromFrames(((frame, images[frame]) for frame in range(first, last + 1)), picks, FPS,
                                     **kwargs)


def assertFound(found, expected):
    """ Check that exactly the expected flares were found, up to a frame from their peak. """

    flares, _ = found
    assert len(flares) == len(expected)
    for flare, frame in zip(flares, expected):
        assert abs(flare.frame - frame) <= 1
        assert flare.rise >= AutoFlare.MIN_RISE


@pytest.mark.parametrize("expected", [[], [125], [115, 133]])
def test_faint_meteor(expected):
    """ The flares of a meteor which does not saturate are found on a video, and nothing on one without
        flares. """

    boxes, _ = cutMeteor(renderFrames(expected))

    # The frame is not lit up, so only the frames with picks are used
    assert [box.frame for box in boxes] == list(range(FIRST, LAST + 1))
    assert boxes[0].image.shape == (50, 50)

    assertFound(AutoFlare.findFlares(boxes, FPS), expected)


def test_saturated_meteor():
    """ The flares of a fireball are found although its core is saturated. If this is a large part of the box,
        they are found in the light of the whole frame. """

    boxes, frame_light = cutMeteor(renderFrames([115, 133], peak=1500.0, amplitude=2.0))
    assert max(box.image.max() for box in boxes) == 255
    assertFound(AutoFlare.findFlares(boxes, FPS), [115, 133])
    assertFound(AutoFlare.findFlares(boxes, FPS, frame_light=frame_light), [115, 133])

    boxes, frame_light = cutMeteor(renderFrames([115, 133], peak=1500.0, amplitude=2.0, sigma=6.0))
    in_box, in_frame = [AutoFlare.findFlares(boxes, FPS, frame_light=light) for light in (None, frame_light)]
    assertFound(in_frame, [115, 133])

    assert in_frame[1].whole_frame and (not in_box[1].whole_frame)


def test_light_curve():
    """ The light curve is of the box for a faint meteor and of the whole frame for a saturated one, with the
        flares as its peaks. """

    for peak, sigma, whole_frame in ((60.0, 1.8, False), (1500.0, 6.0, True)):

        boxes, frame_light = cutMeteor(renderFrames([125], peak=peak, amplitude=2.0, sigma=sigma))
        _, light_curve = AutoFlare.findFlares(boxes, FPS, frame_light=frame_light)

        assert light_curve.whole_frame == whole_frame
        assert light_curve.frames.tolist() == [box.frame for box in boxes]
        assert light_curve.frames[np.argmax(light_curve.counts)] == 125
        assert light_curve.counts.max() > 20*light_curve.noise


def test_step():
    """ Light which suddenly rises and stays bright is a flare, and light which rises slowly is none. """

    frames = np.arange(60)
    noise = np.random.RandomState(1).normal(0, 20, len(frames))

    step = 1e4*10**(0.4*np.where(frames < 30, 0, 0.5)) + noise
    rises = AutoFlare.findRises(step, 1.0, FPS)
    assert len(rises) == 1
    (i, height), = rises.items()
    assert abs(i - 30) <= 2 and abs(height - 0.5) < 0.05

    slow = 1e4*10**(0.4*2.0*frames/len(frames)) + noise
    assert AutoFlare.findRises(slow, 1.0, FPS) == {}


def test_light_stays_bright():
    """ If the light stays bright after a rise, the flare is on the frame where the rise ends, also if the
        light is a bit higher later. """

    # The light rises on two frames and is highest five frames later
    magnitude = np.zeros(60)
    magnitude[30], magnitude[31:37], magnitude[36], magnitude[37:] = 0.25, 0.4, 0.42, 0.2
    noise = np.random.RandomState(1).normal(0, 20, len(magnitude))

    assert list(AutoFlare.findRises(1e4*10**(0.4*magnitude) + noise, 1.0, FPS)) == [31]

    # A peak which is almost as bright one frame earlier
    magnitude[33:] = 0
    magnitude[30], magnitude[31], magnitude[32] = 0.2, 0.38, 0.4
    assert list(AutoFlare.findRises(1e4*10**(0.4*magnitude) + noise, 1.0, FPS)) == [32]


def test_noise_of_the_other_flares():
    """ Strong flares at the end of a meteor don't hide a small one at its beginning. """

    rng = np.random.RandomState(1)
    magnitude = np.where(np.arange(200) < 20, 0, 0.15)
    magnitude[80:] += rng.uniform(0, 1, 120)

    rises = AutoFlare.findRises(1e4*10**(0.4*magnitude) + rng.normal(0, 20, len(magnitude)), 1.0, FPS)
    assert [i for i in rises if i < 70] == [20]


def test_close_flares():
    """ Two flares of a saturated fireball which are 2 frames apart are both found in the light of the whole
        frame. """

    boxes, frame_light = cutMeteor(renderFrames([125, 127], peak=1500.0, amplitude=3.0, sigma=6.0))
    assertFound(AutoFlare.findFlares(boxes, FPS, frame_light=frame_light), [125, 127])


def test_size_of_the_boxes():
    """ The size of the boxes of an FR file changes, and those with an odd size have an empty row and column
        at their end. Both don't change the light. """

    images = renderFrames([])
    frames = list(range(FIRST, LAST + 1))
    counts = {}

    for name, sizes in (('same', [48]), ('changing', [48, 61, 75, 80])):

        fr = fr_struct()
        fr.lines = 1
        sizes = [sizes[(i//5)%len(sizes)] for i in range(len(frames))]
        centres = [[int(value) for value in position(frame)] for frame in frames]
        boxes = [AutoFlare.cutBox(images[frame], y, x, size)
                 for frame, (x, y), size in zip(frames, centres, sizes)]
        for box in boxes:
            if len(box)%2:
                box[-1], box[:, -1] = 0, 0

        fr.t, fr.frames = [frames], [boxes]
        fr.xc, fr.yc = [[centre[i] for centre in centres] for i in range(2)]
        fr.xc, fr.yc = [fr.xc], [fr.yc]
        flares, light_curve = AutoFlare.findFlares(AutoFlare.boxesFromFR(fr), FPS)
        assert flares == []
        counts[name] = light_curve.counts

    assert np.abs(counts['same'] - counts['changing']).max() < 0.1*counts['same'].max()


def test_flare_after_the_last_pick():
    """ The frames after the picks are looked at while the fireball lights them up. """

    picks = {frame: position(frame) for frame in range(FIRST, 129, 4)}
    boxes, frame_light = cutMeteor(renderFrames([133], peak=3000.0, amplitude=2.5), picks)
    assert boxes[-1].frame > 133
    assertFound(AutoFlare.findFlares(boxes, FPS, frame_light=frame_light), [133])


def test_scale_of_the_images():
    """ Images with 16 bits give the same flares, if they come on the scale from 0 to 255. """

    images = renderFrames([115, 133])
    expected, _ = AutoFlare.findFlares(cutMeteor(images)[0], FPS)

    images = [(img.astype(np.uint16)*257).astype(np.float32)*(255.0/65535) for img in images]
    flares, _ = AutoFlare.findFlares(cutMeteor(images)[0], FPS)

    assert [flare.frame for flare in flares] == [flare.frame for flare in expected]
    assert np.allclose([flare.rise for flare in flares], [flare.rise for flare in expected], atol=1e-3)


@pytest.mark.parametrize("with_background", [True, False])
def test_fr_file(with_background):
    """ The flares are found in the boxes of an FR file. Another meteor in the file is left out. """

    images = renderFrames([115, 133])
    fr = fr_struct()
    fr.lines = 2

    for shift in (0, 150):
        frames = list(range(FIRST, LAST + 1))
        centres = [position(frame) for frame in frames]
        xc, yc = [int(x) for x, _ in centres], [int(y) + shift for _, y in centres]
        fr.t.append(frames)
        fr.xc.append(xc)
        fr.yc.append(yc)
        fr.size.append([48]*len(frames))
        fr.frameNum.append(len(frames))
        fr.frames.append([AutoFlare.cutBox(images[frame], y, x, 48) for frame, x, y in zip(frames, xc, yc)])

    picks = {frame: position(frame) for frame in (FIRST, 120, 140)}
    background = np.median(images[::20], 0) if with_background else None
    boxes = AutoFlare.boxesFromFR(fr, picks, background=background)

    # Also the frames outside of the picks are used, but only of this meteor
    assert [box.frame for box in boxes] == list(range(FIRST, LAST + 1))
    assert [box.yc for box in boxes] == fr.yc[0]
    assertFound(AutoFlare.findFlares(boxes, FPS), [115, 133])

    # Without picks, one line is taken: the given one, or the one with the meteor, as the other one only has
    #   the sky
    for line, i in ((None, 0), (0, 0), (1, 1)):
        assert [box.yc for box in AutoFlare.boxesFromFR(fr, line=line, background=background)] == fr.yc[i]

    # The picks of a meteor which is not in the file
    assert AutoFlare.boxesFromFR(fr, {frame: (600, 20) for frame in picks}) == []


def test_too_short():
    """ A meteor on a few frames has no flares, and is no error. """

    boxes, _ = cutMeteor(renderFrames([125]))

    assert AutoFlare.findFlares([], FPS) == ([], None)
    assert AutoFlare.findFlares(boxes[:AutoFlare.MIN_FRAMES - 1], FPS) == ([], None)


def test_edge_of_the_image():
    """ A box which goes over the edge of the image repeats the edge. """

    img = np.arange(12).reshape(3, 4)

    assert AutoFlare.cutBox(img, 0, 0, 4).tolist() == [[0, 0, 0, 1], [0, 0, 0, 1], [0, 0, 0, 1], [4, 4, 4, 5]]
    assert AutoFlare.cutBox(img, 2, 3, 2).tolist() == [[6, 7], [10, 11]]
    assert AutoFlare.cutBox(img, 1, 1, 3).tolist() == [[0, 1, 2], [4, 5, 6], [8, 9, 10]]
