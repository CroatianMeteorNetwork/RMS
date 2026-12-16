""" Tests of the dropped and late frame counts of the capture (#980): a gap of k + 1 frame intervals holds k
    missing frames, and with the OpenCV backend (frame times are the read times) the late reads are not counted
    as dropped frames in the observation summary, only the frames which never arrive.
"""

from __future__ import print_function, division, absolute_import

import json
import logging
import multiprocessing
import os

import numpy as np
import pytest

from RMS.BufferedCapture import missingFrameCount, lateFrameCount
from RMS.Formats.ObservationSummary import OBSERVATION_SUMMARY_WORKING_NAME_JSON, getObservationSummaryDict
from RMS.Misc import getRMSStyleFileName
import RMS.StartCapture as sc

# StartCapture creates its logger only when run as a script
if not hasattr(sc, 'log'):
    sc.log = logging.getLogger("rmslogger")


FPS = 25.0
DT = 1.0/FPS

# Gap above which the capture checks a frame for dropped frames (BufferedCapture.time_for_drop)
TIME_FOR_DROP = 1.5*DT


def _countDropped(timestamps):
    """ Dropped frames counted as the capture counts them, gap by gap. """

    total = 0
    for t_prev, t_next in zip(timestamps[:-1], timestamps[1:]):
        if (t_next - t_prev) >= TIME_FOR_DROP:
            total += missingFrameCount(t_next - t_prev, FPS)

    return total


@pytest.mark.parametrize('k', [1, 2, 5, 25])
def testMissingFramesCountedOnce(k):
    """ k frames missing from exact frame times are counted as k dropped frames, not k + 1. """

    timestamps = np.concatenate([np.arange(0, 10)*DT, np.arange(10 + k, 20 + k)*DT])

    assert _countDropped(timestamps) == k


def testNoMissingFramesWithJitter():
    """ Guard: consecutive frames with timing jitter below half a frame count no dropped frames. """

    rng = np.random.default_rng(0)
    timestamps = np.arange(1000)*DT + rng.uniform(-0.2, 0.2, 1000)*DT

    assert _countDropped(timestamps) == 0
    assert missingFrameCount(DT, FPS) == 0


def _lateReads(n, rng, lost=()):
    """ Read times of an OpenCV reader which is busy now and then, after which it drains the frames queued in
        the driver at about 1 ms per read (as simulated for #980). The frames with the given indices never arrive.
    """

    arrival = np.delete(np.arange(n)*DT, list(lost))

    read = np.empty(len(arrival))
    t = 0.0
    for i in range(len(arrival)):
        if rng.random() < 0.02:
            t += rng.uniform(0.5, 3.0)*DT
        t = max(t + 0.001, arrival[i] + 0.002 + 0.004*rng.random())
        read[i] = t

    return read


def testLateReadsAreNotLostFrames():
    """ An OpenCV reader which is late now and then but loses no frame: the gaps between the read times look like
        dropped frames, but the frame deficit since the start of the capture is zero.
    """

    rng = np.random.default_rng(1)
    read = _lateReads(int(3600*FPS), rng)

    # The per-gap count sees the late reads as dropped frames
    assert _countDropped(read) > 0

    assert lateFrameCount(read[-1] - read[0], FPS, len(read)) == 0


def testLostFramesAreLate():
    """ Frames which never arrive at an OpenCV reader add up in the frame deficit. """

    rng = np.random.default_rng(2)
    read = _lateReads(int(600*FPS), rng, lost=range(5000, 5007))

    assert lateFrameCount(read[-1] - read[0], FPS, len(read)) == 7


class _StoppedCapture(object):
    """ Stand-in for a stopped BufferedCapture with the given late frame count (-1: not measured). """

    def __init__(self, late_frames):

        self.late_frames = multiprocessing.Value('i', late_frames, lock=False)


@pytest.mark.parametrize('late_frames', [0, 12])
def testLateFramesInObservationSummary(tmp_path, late_frames):
    """ The OpenCV capture records its late frames next to the dropped frames in the observation summary. """

    night_dir = str(tmp_path)
    obs_dict = getObservationSummaryDict(night_dir)
    sc.addCaptureFrameCounts(obs_dict, _StoppedCapture(late_frames), 3)

    with open(getRMSStyleFileName(night_dir, OBSERVATION_SUMMARY_WORKING_NAME_JSON)) as f:
        summary = json.load(f)

    assert summary['dropped_frames'] == '3'
    assert summary['late_frames'] == str(late_frames)


def testNoLateFramesWithoutMeasurement(tmp_path):
    """ A capture which didn't measure late frames (GStreamer backend) records only the dropped frames. """

    night_dir = str(tmp_path)
    obs_dict = getObservationSummaryDict(night_dir)
    sc.addCaptureFrameCounts(obs_dict, _StoppedCapture(-1), 3)

    with open(getRMSStyleFileName(night_dir, OBSERVATION_SUMMARY_WORKING_NAME_JSON)) as f:
        summary = json.load(f)

    assert summary['dropped_frames'] == '3'
    assert 'late_frames' not in summary
