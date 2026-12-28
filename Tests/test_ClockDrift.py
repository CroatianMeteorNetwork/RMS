""" Tests of the correction of the frame times for the drift of the camera clock, on simulated streams. """

from __future__ import print_function, division, absolute_import

import types

import numpy as np
import pytest

import RMS.BufferedCapture as BufferedCaptureModule
from RMS.BufferedCapture import BufferedCapture
from RMS.ClockDrift import ClockDrift, SlidingMinimum, START_WINDOW, TRACKING_WINDOW, MAX_CHANGE


FPS = 25.0

# Unix time of the start of the simulated streams
START = 1.8e9


def _simulate(hours, drift=0.0, extra_delay=None, clock_step=None, seed=0):
    """ Correct the times of a simulated stream.

    Arguments:
        hours: [float] Length of the stream.

    Keyword arguments:
        drift: [float] Drift of the camera clock (parts per million), negative if it is slow.
        extra_delay: [tuple] Beginning, end (s) and size (s) of an additional delay of the frames.
        clock_step: [tuple] Time (s) and size (s) of a step of the computer clock.
        seed: [int] Seed of the random delays.

    Return:
        (t, stream, corrections): [tuple of ndarrays] True time, time by the camera clock and correction of every
            frame, in seconds from the start.
    """

    rng = np.random.default_rng(seed)
    t = np.arange(int(3600*hours*FPS))/FPS
    stream = t*(1 + drift*1e-6)

    # The frames arrive late by 40 ms, and by a random delay which can only be positive
    arrival = START + t + 0.04 + rng.exponential(0.005, len(t))

    if extra_delay is not None:
        beg, end, size = extra_delay
        arrival[(t >= beg) & (t < end)] += size

    if clock_step is not None:
        arrival[t >= clock_step[0]] += clock_step[1]

    clock_drift = ClockDrift(FPS)
    corrections = np.array([clock_drift.update(s, a) for s, a in zip(stream.tolist(), arrival.tolist())])

    return t, stream, corrections


def testSlidingMinimum():
    """ The minimum is the one of the last values. """

    values = np.random.default_rng(1).normal(size=500)
    window = SlidingMinimum(37)

    for i, value in enumerate(values):
        window.append(value)
        assert window.minimum() == values[max(0, i - 36):i + 1].min()
        assert window.isFull() == (i >= 36)


@pytest.mark.parametrize('drift', [-20.0, -13.2, 13.2, 50.0])
def testDriftIsRemoved(drift):
    """ The drift of a camera clock is removed, and only the one before the correction begins is left. """

    t, stream, corrections = _simulate(3, drift=drift)
    error = stream + corrections - t

    # Without the correction the error grows to more than 100 ms
    assert abs(stream[-1] - t[-1]) > 0.1

    # The error stays the same after both windows are full
    later = t > 2*TRACKING_WINDOW
    assert np.ptp(error[later]) < 0.001
    assert abs(np.polyfit(t[later], error[later], 1)[0]) < 0.1e-6

    # What is left is not more than the drift during the first window
    assert abs(error[-1]) < abs(drift)*1e-6*START_WINDOW + 0.001


def testTimesDoNotJump():
    """ The correction begins at zero and never changes by more than the limit, also when the longer window takes
        over. """

    t, _, corrections = _simulate(0.5, drift=-13.2)

    assert np.all(corrections[t < START_WINDOW - 1/FPS] == 0)
    assert np.max(np.abs(np.diff(corrections))) <= MAX_CHANGE*(1 + 1e-9)


def testNoDriftNoCorrection():
    """ The times of a camera with a perfect clock stay the same within a small part of a frame. """

    assert np.max(np.abs(_simulate(2)[2])) < 0.0005


def testShortDelayIsIgnored():
    """ Frames which arrive later for a few minutes, e.g. on a busy network, do not change the correction. """

    corrections = _simulate(1, extra_delay=(1800, 2100, 0.05))[2]
    assert np.max(np.abs(corrections)) < 0.0005


def testStepOfTheComputerClockIsSpread():
    """ A small step of the computer clock is followed without a jump. """

    corrections = _simulate(1.5, clock_step=(1800, 0.1))[2]

    assert np.max(np.abs(np.diff(corrections))) <= MAX_CHANGE*(1 + 1e-9)
    assert corrections[-1] == pytest.approx(0.1, abs=0.001)


@pytest.mark.parametrize('step', [-30.0, 30.0])
@pytest.mark.parametrize('beg', [300, 1800])
def testLargeStepIsIgnored(beg, step):
    """ The correction stays if one of the clocks is set to another time, and goes on with the drift. """

    t, stream, corrections = _simulate(1.5, drift=-13.2, clock_step=(beg, step))

    assert np.max(np.abs(np.diff(corrections))) <= MAX_CHANGE*(1 + 1e-9)
    assert abs(stream[-1] + corrections[-1] - t[-1]) < 0.02


class _FakeProbeInfo(object):
    def __init__(self, pts):
        """ Information of a pad probe with a buffer with the given PTS. """

        self.pts = pts

    def get_buffer(self):
        return types.SimpleNamespace(pts=self.pts)


@pytest.fixture
def capture(monkeypatch):
    """ A capture object with a drift correction, without a process and without GStreamer. """

    monkeypatch.setattr(BufferedCaptureModule, 'Gst', types.SimpleNamespace(
        CLOCK_TIME_NONE=2**64 - 1, PadProbeReturn=types.SimpleNamespace(OK='ok'),
        Format=types.SimpleNamespace(TIME='time')), raising=False)

    bc = BufferedCapture.__new__(BufferedCapture)
    bc.arrival_times = {}
    bc.clock_drift = ClockDrift(FPS)

    return bc


def testArrivalTimesAreMatchedByPTS(capture):
    """ Every frame is used with its own arrival time, and the times of dropped frames don't pile up. """

    for i in range(5000):
        assert capture.noteArrivalTime(None, _FakeProbeInfo(i)) == 'ok'
    assert len(capture.arrival_times) <= BufferedCaptureModule.MAX_ARRIVAL_TIMES
    assert 4999 in capture.arrival_times

    # A frame without a PTS is not noted, and an error doesn't stop the frame
    capture.noteArrivalTime(None, _FakeProbeInfo(2**64 - 1))
    assert 2**64 - 1 not in capture.arrival_times
    assert capture.noteArrivalTime(None, None) == 'ok'

    used = []
    capture.clock_drift = types.SimpleNamespace(correction=0.25, update=lambda *args: used.append(args) or 0.5)
    capture.arrival_times = {int(1e9): 1000.0}

    # The second time, there is no arrival time any more and the present correction is used
    assert capture.clockDriftCorrection(int(1e9), 1.1) == 0.5
    assert capture.clockDriftCorrection(int(1e9), 1.1) == 0.25
    assert used == [(1.1, 1000.0)]

    # No correction without a running pipeline
    capture.clock_drift = None
    assert capture.clockDriftCorrection(1, 1.0) == 0.0


def testRawVideoSegmentHasTheTimeOfItsFrames(capture, tmp_path):
    """ The name of a raw video segment has the same correction as the times of the frames. """

    capture.config = types.SimpleNamespace(stationID='XX0001', data_dir=str(tmp_path), video_dir='VideoFiles')
    capture.start_timestamp = START
    capture.last_pts_correction_ns = 0
    capture.last_running_time_ns = None
    capture.last_segment_savetime = 0
    capture.clock_drift.correction = 0.4

    sample = types.SimpleNamespace(get_buffer=lambda: types.SimpleNamespace(pts=int(10e9)), get_segment=lambda: None)
    capture.moveSegment(None, 0, sample)

    assert capture.last_segment_savetime == pytest.approx(START + 10.4, abs=1e-6)
