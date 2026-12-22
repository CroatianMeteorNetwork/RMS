""" The FF files are only wanted at night: by day only the single frames are saved. The capture hands its blocks of 256
    frames to the compression, which writes the FF files. These tests run the capture loop through a day, an evening, a
    night and a morning, and check every block which is handed over.
"""

from __future__ import print_function, division, absolute_import

import types
from collections import deque

import numpy as np
import pytest

from RMS.BufferedCapture import BufferedCapture
from RMS.Misc import AtomicFlag


BLOCK = 256


class StartTime(object):
    def __init__(self, on_ready):
        """ Stands in for the shared start time of a frame buffer: a value above 0 hands the block over.

        Arguments:
            on_ready: [function] Called when a block is handed over.
        """

        self.on_ready = on_ready
        self.time = 0


    @property
    def value(self):
        """ The start time of the block. """

        return self.time


    @value.setter
    def value(self, value):
        """ Set the start time of the block. """

        self.time = value
        if value > 0:
            self.on_ready()


def captureBlocks(media_backend, changes, daytime):
    """ Run the capture loop, with frames which hold their own number.

    Arguments:
        media_backend: [str] 'gst' or 'cv2'.
        changes: [list] Numbers of the frames at which the mode changes between day and night, and the last one at
            which the capture ends.
        daytime: [bool] The mode at the start.

    Return:
        (blocks, night_frames): [tuple]
            - blocks: [list] The frame numbers of every block which was handed to the compression.
            - night_frames: [set] The numbers of all the frames which were read during the night.
    """

    bc = BufferedCapture.__new__(BufferedCapture)
    bc.config = types.SimpleNamespace(media_backend=media_backend, fps=25.0, save_frames=False, save_frame_times=False,
        report_dropped_frames=False, continuous_capture=True, switch_camera_modes=False, uyvy_pixelformat=False,
        roi_up=0, roi_down=2, roi_left=0, roi_right=2, gst_queue_size=100, raw_video_save=False)

    bc.video_file, bc.video_device_type, bc.device = None, media_backend, object()
    bc.media_backend_override = False
    bc.exit = AtomicFlag()
    bc.daytime_mode = types.SimpleNamespace(value=daytime)
    bc.last_daytime_mode = None
    bc.heartbeat = types.SimpleNamespace(value=0)
    bc.dropped_frames, bc.late_frames = types.SimpleNamespace(value=0), types.SimpleNamespace(value=-1)
    bc.dropped_frames_timestamps = deque()
    bc.time_for_drop = 1e9
    bc.convert_to_gray = False
    bc.initVideoDevice = lambda: True
    bc.releaseResources = lambda: None

    # The buffers hold the frame numbers, so they can be told apart
    bc.array1, bc.array2 = np.full((BLOCK, 2, 2), -1), np.full((BLOCK, 2, 2), -1)
    blocks = []
    bc.start_time1 = StartTime(lambda: blocks.append(bc.array1[:, 0, 0].tolist()))
    bc.start_time2 = StartTime(lambda: blocks.append(bc.array2[:, 0, 0].tolist()))

    numbers = iter(range(10**9))
    night_frames = set()

    def _read():
        """ The next frame. The mode changes, or the capture ends, just before the given frames are read. """

        number = next(numbers)
        if number in changes[:-1]:
            bc.daytime_mode.value = not bc.daytime_mode.value
        if number >= changes[-1]:
            bc.exit.set()

        if not bc.daytime_mode.value:
            night_frames.add(number)

        return True, np.full((2, 2), number), 1e6 + number/25.0

    bc.read = _read
    bc.captureFrames()

    return blocks, night_frames


# The mode changes in the first block, in the middle of later blocks, at the first and at the last frame of a block (the
#   OpenCV capture skips 10 frames at its start)
@pytest.mark.parametrize("evening", [100, 2*BLOCK + 100, 2*BLOCK, 2*BLOCK + 10, 3*BLOCK - 1, 3*BLOCK + 9])
@pytest.mark.parametrize("media_backend", ["gst", "cv2"])
def test_only_blocks_of_the_night_are_compressed(media_backend, evening):
    """ Day, evening, night, morning and day again: a block with a single frame of the day is never handed over, and
        only the blocks which are under way at a change of the mode are lost.
    """

    morning = evening + 5*BLOCK + 37
    blocks, night_frames = captureBlocks(media_backend, [evening, morning, morning + 3*BLOCK], daytime=True)

    for block in blocks:
        assert block == list(range(block[0], block[0] + BLOCK)), "The block holds frames of another block"
        assert night_frames.issuperset(block), "The block holds frames of the day"

    assert 3 <= len(blocks) <= 5


@pytest.mark.parametrize("media_backend", ["gst", "cv2"])
def test_second_night(media_backend):
    """ The buffers still hold the end of the first night when the second one begins: nothing of it comes back. """

    evening = 5*BLOCK + 50
    blocks, night_frames = captureBlocks(media_backend, [3*BLOCK + 50, evening, 9*BLOCK], daytime=False)

    # Blocks of both nights
    assert (blocks[0][-1] < 3*BLOCK + 50) and (blocks[-1][0] >= evening)

    for block in blocks:
        assert block == list(range(block[0], block[0] + BLOCK))
        assert night_frames.issuperset(block)


@pytest.mark.parametrize("media_backend", ["gst", "cv2"])
def test_no_block_by_day(media_backend):
    """ A capture which only runs by day hands nothing to the compression. """

    assert captureBlocks(media_backend, [6*BLOCK], daytime=True)[0] == []
