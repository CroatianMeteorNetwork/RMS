""" Tests of the time in the name of the raw video segments. """

from __future__ import print_function, division, absolute_import

import time
import types

import pytest

import RMS.BufferedCapture as BufferedCaptureModule
from RMS.BufferedCapture import BufferedCapture


# Correction for the drift of the camera clock (s)
DRIFT_CORRECTION = 0.4


@pytest.fixture
def lateFrame():
    """ Read a frame half a second after it arrived.

    Return:
        (bc, sample, timestamp): [tuple] Capture object, sample with the frame as a segment gets it, and the time
            of the frame.
    """

    if not BufferedCaptureModule.GST_IMPORTED:
        pytest.skip("GStreamer is not available")

    from gi.repository import Gst
    Gst.init(None)

    bc = BufferedCapture.__new__(BufferedCapture)
    bc.video_file = None
    bc.media_backend_override = False
    bc.start_timestamp = time.time()
    bc.frame_shape = (48, 64, 3)
    bc.config = types.SimpleNamespace(media_backend='gst', fps=25.0)
    bc._disc_corr = DRIFT_CORRECTION

    # The smoothing moves the frames by 3 ms
    bc.smoothPTS = lambda pts: pts + 3000000

    bc.pipeline = Gst.parse_launch("appsrc name=src is-live=true format=time "
        "caps=video/x-raw,format=BGR,width=64,height=48,framerate=25/1 ! appsink name=appsink sync=0")
    bc.device = bc.pipeline.get_by_name("appsink")
    bc.pipeline.set_state(Gst.State.PLAYING)

    try:
        buf = Gst.Buffer.new_wrapped(b"\x10"*(64*48*3))
        buf.pts = Gst.SECOND//100
        bc.pipeline.get_by_name("src").emit("push-buffer", buf)

        time.sleep(0.5)
        ret, _, timestamp = bc.read()
        assert ret

    finally:
        bc.pipeline.set_state(Gst.State.NULL)

    return bc, types.SimpleNamespace(get_buffer=lambda: buf, get_segment=lambda: None), timestamp


def testSegmentHasTheTimeOfItsFirstFrame(lateFrame):
    """ The delay of the read is not in the name, and the drift correction is in it once. """

    bc, sample, timestamp = lateFrame

    assert timestamp == pytest.approx(bc.start_timestamp + 0.013 + DRIFT_CORRECTION, abs=1e-5)
    assert bc.segmentTimestamp(sample) == pytest.approx(timestamp, abs=1e-5)


def testSegmentIsNamedBySEI(lateFrame, monkeypatch):
    """ The time of the SEI has priority, and the measurement mode logs how far off the other time is. """

    bc, sample, timestamp = lateFrame
    bc._sei_ts_active = True
    bc._sei_by_pts = {}
    bc._sei_tb = types.SimpleNamespace(estimate=lambda pts: timestamp - 0.005)

    messages = []
    monkeypatch.setattr(BufferedCaptureModule.log, 'info', lambda msg, *args: messages.append(msg % args))

    assert bc.segmentTimestamp(sample) == pytest.approx(timestamp - 0.005, abs=1e-6)
    assert messages == ["RMS_SEI_PROBE segment: name without SEI - SEI = 5.00 ms, corr=400.00 ms"]
