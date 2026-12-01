""" Tests of small BufferedCapture helpers: the check of the video_crop config value and the release of the
    raw frame arrays.
"""

from __future__ import print_function, division, absolute_import

import numpy as np
import pytest

from RMS.BufferedCapture import BufferedCapture, validVideoCrop


@pytest.mark.parametrize('crop_str', ['', '   ', None])
def testValidVideoCropRejectsEmpty(crop_str):
    """ An empty crop has no tokens to check; it must be rejected, not turned into a bare 'videocrop !'
        pipeline element.
    """

    assert validVideoCrop(crop_str) is False


@pytest.mark.parametrize('crop_str, expected', [
    ('top=10 bottom=20 left=0 right=5', True),
    ('left=8', True),
    ('top=-1', False),
    ('top=10 middle=3', False),
    ('top10', False),
    ])
def testValidVideoCropWellFormed(crop_str, expected):
    """ Guard: well-formed specs are accepted and malformed ones rejected, as before. """

    assert validVideoCrop(crop_str) is expected


def testReleaseRawArraysClearsShape():
    """ releaseRawArrays must clear the shape of the raw arrays along with the arrays themselves. """

    # A capture object with raw arrays set up as initRawFrameArrays leaves them, without starting a process
    bc = BufferedCapture.__new__(BufferedCapture)
    bc.raw_frame_saver = None
    bc.current_raw_frame_shape = (4, 6)
    bc.raw_array_shape = (3, 4, 6)
    bc.shared_raw_array_base = None
    bc.shared_raw_array = np.zeros((3, 4, 6), dtype=np.uint8)
    bc.shared_raw_array_base2 = None
    bc.shared_raw_array2 = np.zeros((3, 4, 6), dtype=np.uint8)

    bc.releaseRawArrays()

    assert bc.current_raw_frame_shape is None
    assert bc.raw_array_shape is None
