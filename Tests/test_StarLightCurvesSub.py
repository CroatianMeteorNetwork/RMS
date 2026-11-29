""" Background within a light-curve block (RMS.StarLightCurves.subBackground). """

from __future__ import absolute_import, division, print_function

import numpy as np

from RMS.StarLightCurves import (ANNULUS_DX, ANNULUS_DY, SUB_FRAMES, annulusBackground,
                                 linearAverage, subBackground, subWindows)


H, W, N = 80, 120, 64

# Decode table of a gamma 0.5 camera: linear = 255*(code/255)^2
LUT = (255.0*(np.arange(256)/255.0)**2).astype(np.float32)


def makeFrames(level_codes, seed=1, noise=2.0):
    """ Frames of N noisy sky pixels at the given code level per frame. """

    rng = np.random.RandomState(seed)
    level = np.broadcast_to(np.asarray(level_codes, dtype=np.float64), (N,))
    f = level[:, None, None] + noise*rng.standard_normal((N, H, W))

    return np.clip(np.round(f), 0, 255).astype(np.uint8)


def average16(frames):
    """ The block's average image in 8.8 fixed point, as compressFrames stores it. """

    return np.round(frames.astype(np.float64).mean(axis=0)*256).astype(np.uint16)


def reference(frames, yy, xx, keep, sub_of, n_sub):
    """ subBackground in plain numpy. """

    out = np.full((n_sub, len(yy)), np.nan)
    for m in range(n_sub):
        lin = LUT[frames[sub_of == m]].astype(np.float64)
        for s in range(len(yy)):
            if keep[s].any():
                out[m, s] = lin[:, yy[s][keep[s]], xx[s][keep[s]]].mean()

    return out


def test_subWindows():

    first, sub_of = subWindows(256)
    assert len(first) == 256//SUB_FRAMES
    assert np.all(np.bincount(sub_of) == SUB_FRAMES)
    assert np.all(first == np.arange(0, 256, SUB_FRAMES))

    # A short block: the last sub-window takes what is left
    first, sub_of = subWindows(3*SUB_FRAMES + 5)
    assert len(first) == 4
    assert np.bincount(sub_of).tolist() == [SUB_FRAMES]*3 + [5]
    assert sub_of[first[-1]] == 3 and sub_of[first[-1] - 1] == 2


def test_matchesReference():

    frames = makeFrames(60.0)
    ave_lin = linearAverage(LUT, average16(frames))

    # In the open, and two whose annulus leaves the image (corner and edge)
    x = np.array([60.2, 9.0, 111.4, 30.7])
    y = np.array([40.6, 8.0, 71.0, 20.1])
    bg, yy, xx, keep = annulusBackground(ave_lin, x, y, return_pixels=True)

    assert np.allclose(bg, annulusBackground(ave_lin, x, y), equal_nan=True)
    assert keep[0].sum() > 0.9*len(ANNULUS_DX)
    assert keep[1].sum() < keep[0].sum() - 20
    assert (yy.min() >= 0) and (yy.max() < H) and (xx.min() >= 0) and (xx.max() < W)

    first, sub_of = subWindows(N)
    sub = subBackground(frames, LUT, yy, xx, keep, sub_of, len(first))
    assert sub.shape == (len(first), len(x)) and sub.dtype == np.float32
    assert np.allclose(sub, reference(frames, yy, xx, keep, sub_of, len(first)), rtol=1e-6)

    # The star order does not matter (the kernel measures in row order)
    rev = subBackground(frames, LUT, yy[::-1], xx[::-1], keep[::-1], sub_of, len(first))
    assert np.array_equal(rev[:, ::-1], sub)


def test_followsTheSkyWithinTheBlock():

    # The sky brightens by 6 codes over the block, in steps of one sub-window
    first, sub_of = subWindows(N)
    level = 60.0 + 6.0*sub_of/float(len(first) - 1)
    frames = makeFrames(level)
    ave_lin = linearAverage(LUT, average16(frames))

    x, y = np.array([60.0, 35.5]), np.array([40.0, 30.5])
    bg, yy, xx, keep = annulusBackground(ave_lin, x, y, return_pixels=True)
    sub = subBackground(frames, LUT, yy, xx, keep, sub_of, len(first))

    # Expected linear level of each sub-window: the decoded level plus the noise's share
    # (E[c^2] = level^2 + sigma^2, rounding included in the 2.0 code noise to well within 0.05)
    expect = (level[first]**2 + 2.0**2 + 1/12.0)/255.0
    assert np.all(np.abs(sub - expect[:, None]) < 0.05)

    # The block's one value sits between the ends, more than 1 linear code from either
    assert np.all(sub[-1] - bg > 1.0) and np.all(bg - sub[0] > 1.0)

    # The sub-windows' mean is the block's background, but for the decode of the average code
    assert np.all(np.abs(sub.mean(axis=0) - bg) < 0.1)


def test_clippedPixelsStayOut():

    frames = makeFrames(60.0)

    # A neighbour star inside the annulus of the first position, lit only in the first sub-window:
    # bright enough on the average image to be clipped, so no sub-window sees it
    frames[:SUB_FRAMES, 39:42, 68:71] = 250
    ave_lin = linearAverage(LUT, average16(frames))

    x, y = np.array([60.0]), np.array([40.0])
    bg, yy, xx, keep = annulusBackground(ave_lin, x, y, return_pixels=True)
    hit = (yy[0] >= 39) & (yy[0] < 42) & (xx[0] >= 68) & (xx[0] < 71)
    assert hit.sum() == 9 and not keep[0][hit].any()

    first, sub_of = subWindows(N)
    sub = subBackground(frames, LUT, yy, xx, keep, sub_of, len(first))
    assert abs(sub[0, 0] - sub[1:, 0].mean()) < 0.05


def test_noPixelKept():

    frames = makeFrames(60.0)
    first, sub_of = subWindows(N)
    yy = np.zeros((2, 5), dtype=np.intp)
    xx = np.zeros((2, 5), dtype=np.intp)
    keep = np.zeros((2, 5), dtype=bool)
    keep[1] = True

    sub = subBackground(frames, LUT, yy, xx, keep, sub_of, len(first))
    assert np.all(np.isnan(sub[:, 0])) and np.all(np.isfinite(sub[:, 1]))
