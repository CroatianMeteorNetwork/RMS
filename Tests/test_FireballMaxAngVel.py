""" Tests of the largest velocity of a fireball, which depends on the field of view. """

from __future__ import print_function, division, absolute_import

import numpy as np
import pytest

import RMS.ConfigReader as cr
from RMS.Routines.Grouping3D import findCoefficients, maxFireballVelocity
from RMS.VideoExtraction import Extractor


def _config(fov_w=87, fov_h=45, fps=25.0, ang_vel_max=51.0):
    """ Config object of a 1280x720 camera with the given field of view (deg). """

    config = cr.Config()
    config.width, config.height = 1280, 720
    config.fov_w, config.fov_h = fov_w, fov_h
    config.fps = fps
    config.f = 16
    config.ang_vel_max = ang_vel_max

    return config


def _line(velocity, frames=20):
    """ Line in the format of find3DLines, moving along X by the given number of subsampled pixels per frame. """

    return [np.array([10.0, 0.0, 0.0]), np.array([10.0, velocity*frames, float(frames)]), 0, 0, 0, frames]


@pytest.mark.parametrize("config", [None, _config(), _config(fov_w=20, fov_h=11, ang_vel_max=5.0), _config(0, 0)])
def testLimitIsNeverBelowTwoSubsampledPixelsPerFrame(config):
    """ The limit of wide lenses stays the same, and it is also used if the field of view is not known. """

    assert maxFireballVelocity(config) == 2.0
    assert len(findCoefficients([_line(1.99)], config)) == 1
    assert len(findCoefficients([_line(2.01)], config)) == 0


@pytest.mark.parametrize("fov_w, fov_h, fps", [(20, 11, 25.0), (20, 11, 50.0), (40, 22, 25.0)])
def testNarrowLensesAllowTheFastestMeteors(fov_w, fov_h, fps):
    """ On narrow lenses the limit is the largest angular velocity of a meteor. """

    config = _config(fov_w, fov_h, fps)

    # Velocity in subsampled pixels per frame of a line with the given angular velocity (deg/s)
    scale = (fov_w/1280.0 + fov_h/720.0)/2

    def velocity(ang_vel):
        return ang_vel/scale/fps/16

    assert len(findCoefficients([_line(velocity(50.0))], config)) == 1
    assert len(findCoefficients([_line(velocity(52.0))], config)) == 0


@pytest.mark.parametrize("fov_w, fov_h, found", [(12.8, 7.2, True), (87, 45, False)])
def testFastFireballIsCutOutOnNarrowLens(fov_w, fov_h, found):
    """ The whole extractor cuts out a fireball which crosses a narrow field at 32 deg/s. The same motion in pixels would
        be more than 200 deg/s on a wide lens, and is ignored there. """

    config = _config(fov_w, fov_h)
    config.width, config.height = 640, 360

    # A bright spot moves by 64 px, i.e. 4 subsampled pixels, per frame
    frames = np.random.default_rng(1).normal(30, 2, (256, 360, 640)).astype(np.uint8)
    for i in range(10):
        frames[100 + i, 170:186, 64*i:64*i + 24] = 250

    # Compress the frames as the capture does
    extractor = Extractor.__new__(Extractor)
    extractor.config, extractor.mask, extractor.filename = config, None, 'test'
    extractor.frames = frames
    extractor.compressed = np.array([frames.max(axis=0), frames.argmax(axis=0), frames.mean(axis=0),
        frames.std(axis=0)]).astype(np.uint8)

    clips = []
    extractor.save = clips.extend
    extractor.executeAll()

    assert len(clips) == found

    # The spot is within the cut-out in the frames in which it moves
    if found:
        size_pos = {int(t): (y, x, size) for y, x, t, size in clips[0][1]}
        for i in range(1, 9):
            y, x, size = size_pos[100 + i]
            assert abs(y - 178) <= size/2.0 and abs(x - (64*i + 12)) <= size/2.0
