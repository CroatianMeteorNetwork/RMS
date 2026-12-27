"""Tests for the limit on the angular velocity of fireballs (fireball_max_ang_vel)."""

from __future__ import print_function, division, absolute_import

import os

import pytest

np = pytest.importorskip("numpy")

import RMS.ConfigReader as cr
from RMS.Routines.Grouping3D import findCoefficients, maxFireballVelocity


def _config(max_ang_vel=0, fov_w=87, fov_h=45, fps=25.0):
    config = cr.Config()
    config.width, config.height = 1280, 720
    config.fov_w, config.fov_h = fov_w, fov_h
    config.fps = fps
    config.f = 16
    config.fireball_max_ang_vel = max_ang_vel
    return config


def _line(velocity, frames=20):
    """ Line in the format of find3DLines, moving along X by the given number of subsampled px per frame. """
    return [np.array([10.0, 0.0, 0.0]), np.array([10.0, velocity*frames, float(frames)]), 0, 0, 0, frames]


@pytest.mark.parametrize("config", [None, _config(), _config(fov_w=20, fov_h=11), _config(max_ang_vel=-1)])
def testDefaultLimitIsTwoSubsampledPixelsPerFrame(config):
    assert maxFireballVelocity(config) == 2.0
    assert len(findCoefficients([_line(1.99)], config)) == 1
    assert len(findCoefficients([_line(2.01)], config)) == 0


@pytest.mark.parametrize("fov_w, fov_h, fps", [(87, 45, 25.0), (20, 11, 25.0), (20, 11, 50.0)])
def testLimitInDegreesPerSecond(fov_w, fov_h, fps):
    config = _config(60, fov_w, fov_h, fps)

    # Velocity in subsampled px/frame of a line with the given angular velocity
    scale = (fov_w/1280.0 + fov_h/720.0)/2
    velocity = lambda ang_vel: ang_vel/scale/fps/16

    assert len(findCoefficients([_line(velocity(59.0))], config)) == 1
    assert len(findCoefficients([_line(velocity(61.0))], config)) == 0


def testOptionIsReadFromTheConfigFile(tmp_path):
    path = os.path.join(str(tmp_path), ".config")

    with open(path, "w") as f:
        f.write("[System]\nstationID: XX0001\n[FireballDetection]\nfireball_max_ang_vel: 60.5\n")
    assert cr.parse(path, strict=False).fireball_max_ang_vel == 60.5

    with open(path, "w") as f:
        f.write("[System]\nstationID: XX0001\n[FireballDetection]\nmax_lines: 5\n")
    assert cr.parse(path, strict=False).fireball_max_ang_vel == 0


def testTemplateKeepsThePresentLimit():
    template = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".config")
    assert maxFireballVelocity(cr.parse(template, strict=False)) == 2.0
