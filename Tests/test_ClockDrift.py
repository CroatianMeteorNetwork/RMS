""" Tests of the correction of the frame times for the drift of the camera clock, on simulated streams. """

from __future__ import print_function, division, absolute_import

import types

import numpy as np
import pytest

import RMS.BufferedCapture as BufferedCaptureModule
from RMS.BufferedCapture import BufferedCapture
from RMS.ClockDrift import ClockDrift, SlidingMinimum, START_WINDOW, TRACKING_WINDOW, MAX_CHANGE, \
    JUMP_WINDOW, STEADY_WINDOW


FPS = 25.0

# Unix time of the start of the simulated streams
START = 1.8e9


def _simulate(hours, drift=0.0, extra_delay=None, clock_step=None, camera_step=None, recovery=None, missing=None,
    wrong=None, seed=0):
    """ Correct the times of a simulated stream.

    Arguments:
        hours: [float] Length of the stream.

    Keyword arguments:
        drift: [float] Drift of the camera clock (parts per million), negative if it is slow.
        extra_delay: [tuple] Beginning, end (s) and size (s) of an additional delay of the frames.
        clock_step: [tuple] Time (s) and size (s) of a step of the computer clock.
        camera_step: [tuple] Time (s) and size (s) of a step of the camera clock.
        recovery: [float] Time (s) in which the pipeline makes up for 63 percent of the step of the camera clock.
        missing: [tuple] Beginning and end (s) of an interruption of the video.
        wrong: [tuple] Beginning, end (s) and size (s) of an error of a few time stamps.
        seed: [int] Seed of the random delays.

    Return:
        (t, stream, corrections): [tuple of ndarrays] True time, time by the camera clock and correction of every
            frame, in seconds from the start.
    """

    rng = np.random.default_rng(seed)
    t = np.arange(int(3600*hours*FPS))/FPS
    if missing is not None:
        t = t[(t < missing[0]) | (t >= missing[1])]
    stream = t*(1 + drift*1e-6)

    # The frames arrive late by 40 ms, and by a random delay which can only be positive
    arrival = START + t + 0.04 + rng.exponential(0.005, len(t))

    if extra_delay is not None:
        beg, end, size = extra_delay
        arrival[(t >= beg) & (t < end)] += size

    if clock_step is not None:
        arrival[t >= clock_step[0]] += clock_step[1]

    if camera_step is not None:
        since = np.maximum(t - camera_step[0], 0)
        stream += np.where(t >= camera_step[0], camera_step[1], 0)*(np.exp(-since/recovery) if recovery else 1)

    if wrong is not None:
        stream[(t >= wrong[0]) & (t < wrong[1])] += wrong[2]

    # The video decoder doesn't let a time stamp go back. These frames get the last time stamp and no arrival time
    decoded = np.maximum.accumulate(stream)
    arrivals = [a if same else None for a, same in zip(arrival.tolist(), (decoded == stream).tolist())]

    clock_drift = ClockDrift(FPS)
    corrections = np.array([clock_drift.update(s, a) for s, a in zip(decoded.tolist(), arrivals)])

    return t, decoded, corrections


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


@pytest.mark.parametrize('step', [-5.0, -0.257, -0.075, 0.626, 5.0])
@pytest.mark.parametrize('beg', [60, 300, 1800])
def testStepOfTheCameraClockIsFollowedAtOnce(beg, step):
    """ The frame times stay right if the camera sets its clock, and the drift is followed as before. """

    t, stream, corrections = _simulate(1, drift=-13.2, camera_step=(beg, step))
    error = stream + corrections - t

    # Until the size of the step is known, the times are as precise as the arrival times. The time stamps which would go
    #   back are lost, i.e. the first ones after a step back
    beg += max(-step, 0) + 1/FPS
    assert np.max(np.abs(error[t >= beg])) < 0.06

    # The error is as small as without the step when the size is known
    assert np.max(np.abs(error[t > beg + JUMP_WINDOW])) < 0.004


@pytest.mark.parametrize('step', [-0.257, 0.626])
def testStepWhichThePipelineCorrects(step):
    """ Older versions of GStreamer bring the time stamps back by themselves, and the correction must not stay. """

    t, stream, corrections = _simulate(1, drift=-13.2, camera_step=(1800, step), recovery=5.5)
    error = stream + corrections - t

    assert np.max(np.abs(error[t >= 1800 + max(-step, 0) + 1/FPS])) < 0.08
    assert np.max(np.abs(error[t > 1840])) < 0.02


def testMissingFramesAreNotAStep():
    """ The correction doesn't change if frames are missing. """

    assert np.max(np.abs(_simulate(1, missing=(1800, 1803))[2])) < 0.0005


@pytest.mark.parametrize('step', [-0.257, 0.626])
def testStepWhileFramesAreMissing(step):
    """ A step of the camera clock is also found if the video is interrupted at the same time. """

    t, stream, corrections = _simulate(1, drift=-13.2, camera_step=(1801, step), missing=(1800, 1801))
    error = stream + corrections - t

    # A step back looks like a slower network at first
    assert np.max(np.abs(error[t > 1801 + 1/FPS + (JUMP_WINDOW if step > 0 else STEADY_WINDOW)])) < 0.004


def testBusyNetworkAfterMissingFrames():
    """ An interruption which is followed by a busy network does not change the correction. """

    for end in (1840, 2100):
        t = np.arange(int(3600*FPS))/FPS
        clock_drift = ClockDrift(FPS)
        busy = (t >= 1801) & (t < end)
        arrival = START + t + 0.04 + np.where(busy, 0.2 + 0.12*np.sin((t - 1801)/9), 0)

        corrections = [clock_drift.update(s, a) for s, a, missing in zip(t.tolist(), arrival.tolist(),
            ((t >= 1800) & (t < 1801)).tolist()) if not missing]

        assert np.max(np.abs(corrections)) < 0.0005


def testWrongTimeStampsAreIgnored():
    """ A few time stamps which are too far ahead don't change the correction of the later frames. """

    t, stream, corrections = _simulate(1, drift=-13.2, wrong=(1800, 1800.4, 0.3))
    assert np.max(np.abs((stream + corrections - t)[t > 1801])) < 0.004

    # The clock is set at the same time, as reported for a real camera
    t, stream, corrections = _simulate(1, drift=-13.2, camera_step=(1800, 0.626), missing=(1800.1, 1800.8),
        wrong=(1800, 1800.1, 0.3))
    assert np.max(np.abs((stream + corrections - t)[t > 1802 + JUMP_WINDOW])) < 0.004


def testDriftIsFollowedWithManyInterruptions():
    """ The drift is removed even if frames are missing all the time. """

    clock_drift = ClockDrift(FPS)
    t = np.array([x for x in (np.arange(int(3*3600*FPS))/FPS).tolist() if x%3 > 0.2])
    error = np.array([1e-6*50*x + clock_drift.update(x*(1 + 50e-6), START + x + 0.04) for x in t.tolist()])

    assert np.max(np.abs(error[t > 2*TRACKING_WINDOW])) < 50e-6*START_WINDOW + 0.002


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
    capture.clock_drift = types.SimpleNamespace(update=lambda *args: used.append(args) or 0.5)
    capture.arrival_times = {int(1e9): 1000.0}

    # The second time, there is no arrival time any more
    assert capture.clockDriftCorrection(int(1e9), 1.1) == 0.5
    capture.clockDriftCorrection(int(1e9), 1.1)
    assert used == [(1.1, 1000.0), (1.1, None)]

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
    capture.clock_drift.frame_correction = 0.4

    sample = types.SimpleNamespace(get_buffer=lambda: types.SimpleNamespace(pts=int(10e9)), get_segment=lambda: None)
    capture.moveSegment(None, 0, sample)

    assert capture.last_segment_savetime == pytest.approx(START + 10.4, abs=1e-6)


@pytest.mark.parametrize('step', [-0.257, 0.626])
def testRawVideoSegmentDuringAStep(capture, tmp_path, step):
    """ The time of a segment is also right if it begins while the size of a step of the camera clock is measured. """

    capture.config = types.SimpleNamespace(stationID='XX0001', data_dir=str(tmp_path), video_dir='VideoFiles')
    capture.start_timestamp = START
    capture.last_pts_correction_ns = 0
    capture.last_running_time_ns = None

    # Give all frames to the correction until two seconds after the step
    t = np.arange(int(302*FPS))/FPS
    for time_now, stream_time in zip(t.tolist(), np.where(t >= 300, t + step, t).tolist()):
        capture.clock_drift.update(stream_time, START + time_now + 0.04)

    # Its size is not known yet, but the frames already have the right times, and so must have the segment
    assert capture.clock_drift.correction == 0
    pts = int(1e9*(302 + step))
    capture.moveSegment(None, 0, types.SimpleNamespace(get_segment=lambda: None,
        get_buffer=lambda: types.SimpleNamespace(pts=pts)))
    assert capture.last_segment_savetime == pytest.approx(START + 302, abs=0.002)


@pytest.mark.parametrize('decoder', [True, False])
def testSmoothingFollowsAStepBack(capture, decoder):
    """ The smoothing starts anew if the camera sets its clock back, instead of keeping the old times for hours. """

    capture.config = types.SimpleNamespace(fps=FPS)
    for name, value in dict(startup_flag=True, last_calculated_fps=0, last_calculated_fps_n=0, expected_m=1e9/FPS,
        reset_count=-1, n=0, sum_x=0, sum_y=0, sum_xx=0, sum_xy=0, startup_frames=25*60*10, b=0, b_error_debt=0,
        m_jump_error=0, last_m_err=float('inf'), last_m_err_n=0, last_smoothing_pts=0).items():
        setattr(capture, name, value)

    pts = 1e9 + np.arange(int(1800*FPS))*1e9/FPS
    pts[int(1200*FPS):] -= 0.25e9

    # The decoder keeps the last time stamp instead of going back
    if decoder:
        pts = np.maximum.accumulate(pts)

    smoothed = np.array([capture.smoothPTS(p) for p in pts.tolist()])

    assert np.max(np.abs(smoothed - pts)[int(1201*FPS):]) < 1e6
    assert np.max(np.abs(smoothed - pts)[:int(1200*FPS)]) < 1e6
    assert capture.reset_count == 0
