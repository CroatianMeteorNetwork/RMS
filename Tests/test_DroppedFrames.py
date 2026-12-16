""" Tests of the dropped and late frame counts of the capture (#980): a gap of k + 1 frame intervals holds k
    missing frames, and with the OpenCV backend (frame times are the read times) the late reads are not counted
    as dropped frames in the observation summary, only the frames which never arrive.
"""

from __future__ import print_function, division, absolute_import

import datetime
import json
import logging
import multiprocessing
import os
import time
import types
from collections import deque

import numpy as np
import pytest

from RMS.BufferedCapture import BufferedCapture, missingFrameCount, lateFrameCount
from RMS.Formats.ObservationSummary import OBSERVATION_SUMMARY_WORKING_NAME_JSON, getObservationSummaryDict
from RMS.Misc import AtomicFlag, getRMSStyleFileName
import RMS.BufferedCapture as BufferedCaptureModule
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


def _runCaptureLoop(monkeypatch, read_times, media_backend='cv2', media_backend_override=False, skip_frames=True,
                    on_read=None, clock_step=None, failed_read=None, video_files=None):
    """ Run BufferedCapture.captureFrames on a camera stand-in whose frames have the given read times (10 skipped
        frames, unless skip_frames is False, and whole blocks of 256 frames), and return the dropped and late frame
        counts it publishes. on_read(bc, n) is called before the read of the n-th frame (0 is the first).
        clock_step=(n, seconds) steps the system clock (not the monotonic one) by the given seconds from the n-th
        frame on. failed_read=n makes the n-th read attempt fail. video_files=(list, opened) reads the frames from
        the opened file of the given list of video files instead of a camera.
    """

    # The monotonic clock of the capture is the read time of the last frame, the other clocks are the real ones and
    #   the waits are skipped
    clock = [0.0]
    monkeypatch.setattr(BufferedCaptureModule, 'time', types.SimpleNamespace(time=time.time,
        monotonic=lambda: clock[0], sleep=lambda seconds: None))

    bc = BufferedCapture.__new__(BufferedCapture)

    bc.config = types.SimpleNamespace(media_backend=media_backend, fps=FPS, save_frames=False,
        save_frame_times=False, report_dropped_frames=False, continuous_capture=False, switch_camera_modes=False,
        roi_up=0, roi_down=4, roi_left=0, roi_right=4, uyvy_pixelformat=False, gst_queue_size=100)

    bc.video_file = None
    bc.video_files = None
    if video_files is not None:
        bc.video_files, bc.video_file = video_files
    # The first frames are skipped only when an OpenCV device is opened at the start
    bc.video_device_type = "cv2" if skip_frames else "gst"
    bc.media_backend_override = media_backend_override
    bc.convert_to_gray = False
    bc.last_daytime_mode = None
    bc.timestamp_buffer = []
    bc.time_for_drop = TIME_FOR_DROP

    bc.dropped_frames = multiprocessing.Value('i', 0, lock=False)
    bc.dropped_frames_timestamps = deque()
    bc.late_frames = multiprocessing.Value('i', -1, lock=False)
    bc.daytime_mode = multiprocessing.Value('b', False, lock=False)
    bc.heartbeat = multiprocessing.Value('d', 0.0, lock=False)
    bc.start_time1 = multiprocessing.Value('d', 0.0, lock=False)
    bc.start_time2 = multiprocessing.Value('d', 0.0, lock=False)
    bc.array1 = np.zeros((256, 4, 4), dtype=np.uint8)
    bc.array2 = np.zeros((256, 4, 4), dtype=np.uint8)
    bc.exit = AtomicFlag()

    # The camera: a frame with the next read time. The stop is requested with the last one, so the capture ends at
    #   the end of that block
    times = list(read_times)
    frame = np.zeros((4, 4), dtype=np.uint8)
    attempts = [0]

    def read():
        if on_read is not None:
            on_read(bc, len(read_times) - len(times))
        attempts[0] += 1
        if attempts[0] - 1 == failed_read:
            return False, None, None
        n = len(read_times) - len(times)
        t = times.pop(0)
        if not times:
            bc.exit.set()
        clock[0] = t
        if (clock_step is not None) and (n >= clock_step[0]):
            t += clock_step[1]
        return True, frame, t

    bc.read = read
    bc.releaseResources = lambda: None
    bc.initVideoDevice = lambda: True
    bc.isGrayscale = lambda frame: None
    bc.reset_count = -1

    bc.captureFrames()

    return bc.dropped_frames.value, bc.late_frames.value


@pytest.mark.parametrize('media_backend, override', [('cv2', False), ('gst', True)])
def testCaptureLoopPublishesLateFrames(monkeypatch, media_backend, override):
    """ The capture loop publishes the late frames of an OpenCV capture (also the fallback from GStreamer): 7 frames
        lost in the last block of late reads count as 7 late frames, also when they are lost just before the last
        read.
    """

    rng = np.random.default_rng(3)

    # 10 skipped frames and 3 blocks of 256 frames, the 7 lost frames just before the last read
    n = 10 + 3*256
    read = _lateReads(n + 7, rng, lost=range(n - 1, n + 6))

    dropped, late = _runCaptureLoop(monkeypatch, read, media_backend=media_backend, media_backend_override=override)

    assert late == 7
    assert dropped >= 7


def testCaptureLoopLateFramesFromTheFirstFallbackFrame(monkeypatch):
    """ After a fallback from GStreamer to OpenCV during the capture (no frames skipped at the start), the late
        frames are counted from the first frame read: 7 frames lost in the first block count.
    """

    rng = np.random.default_rng(4)
    read = _lateReads(3*256 + 7, rng, lost=range(100, 107))

    dropped, late = _runCaptureLoop(monkeypatch, read, media_backend='gst', media_backend_override=True,
        skip_frames=False)

    assert late == 7


def testCaptureLoopLateFramesIgnoreClockSteps(monkeypatch):
    """ A step of the system clock during the capture is not counted as late frames (the late frames use the
        monotonic clock).
    """

    rng = np.random.default_rng(6)
    read = _lateReads(10 + 3*256, rng)

    dropped, late = _runCaptureLoop(monkeypatch, read, clock_step=(400, 30.0))

    assert late == 0


def testCaptureLoopPublishesLateFramesOfAnInterruptedBlock(monkeypatch):
    """ A capture stopped in the middle of a block by a failed read keeps the late frames up to its last read. """

    rng = np.random.default_rng(8)

    # 10 skipped frames, a full block and 100 frames of the next one with 7 frames lost among them
    n = 10 + 256 + 100
    read = _lateReads(n + 7, rng, lost=range(10 + 256 + 50, 10 + 256 + 57))

    # The stop is requested and the read after the last frame fails
    def onRead(bc, i):
        if i == n:
            bc.exit.set()

    dropped, late = _runCaptureLoop(monkeypatch, read, on_read=onRead, failed_read=n)

    assert late == 7


def testCaptureLoopFailedWarmUpReadIsNotAFrame(monkeypatch):
    """ A failed read among the frames skipped at the start is not counted as a frame read, so it doesn't hide a
        lost frame.
    """

    rng = np.random.default_rng(7)
    read = _lateReads(9 + 3*256 + 1, rng, lost=[500])

    dropped, late = _runCaptureLoop(monkeypatch, read, failed_read=3)

    assert late == 1


@pytest.mark.parametrize('fallback_again', [False, True])
def testCaptureLoopRetryRestartsLateFrames(monkeypatch, fallback_again):
    """ A day/night transition retries GStreamer after a fallback to OpenCV, and restarts the late frames: none if
        GStreamer works again, and only the new losses if it falls back to OpenCV again (not the 7 frames lost
        before the transition).
    """

    rng = np.random.default_rng(5)
    read = _lateReads(3*256 + 7, rng, lost=range(100, 107))

    def onRead(bc, n):

        # Night to day during the second block, the transition is handled at its end
        if n == 300:
            bc.daytime_mode.value = True

        # The reconnection after the transition, with GStreamer or with the fallback again
        if n == 2*256:
            bc.media_backend_override = fallback_again

    dropped, late = _runCaptureLoop(monkeypatch, read, media_backend='gst', media_backend_override=True,
        skip_frames=False, on_read=onRead)

    assert late == (0 if fallback_again else -1)


def testCaptureLoopLeavesGStreamerUnmeasured(monkeypatch):
    """ A GStreamer capture has true frame times: no late frames are measured, only the dropped frames. """

    timestamps = np.concatenate([np.arange(0, 400)*DT, np.arange(405, 405 + 378)*DT])
    assert len(timestamps) == 10 + 3*256

    dropped, late = _runCaptureLoop(monkeypatch, timestamps, media_backend='gst')

    assert late == -1
    assert dropped == 5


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


def testCaptureLoopVideoFileTimes(monkeypatch):
    """ The frames of a list of video files are timed from the name of the file opened first, also when the first
        file of the list could not be opened and was skipped.
    """

    files = ["XX0001_20240713_050000_000000.avi", "XX0001_20240713_053000_000000.avi"]

    blocks = []
    def onRead(bc, n):
        """ Record the time of the first frame of each block, as published after the block. """
        if (n > 0) and (n%256 == 0):
            blocks.append(bc.start_time1.value if (n//256)%2 == 1 else bc.start_time2.value)

    _runCaptureLoop(monkeypatch, np.arange(3*256)/FPS, skip_frames=False, on_read=onRead,
        video_files=(files, files[1]))

    t_open = (datetime.datetime(2024, 7, 13, 5, 30, 0) - datetime.datetime(1970, 1, 1)).total_seconds()

    assert blocks
    assert blocks[0] == pytest.approx(t_open)
