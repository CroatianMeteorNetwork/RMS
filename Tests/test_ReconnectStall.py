""" A stream stall is waited out only while the frames are on SEI time. Without it the PTS may be
re-anchored during the stall, so read() asks for a reconnect on the first gap. """

import pytest

import RMS.BufferedCapture as bc
from RMS.ConfigReader import Config

pytestmark = pytest.mark.skipif(not bc.GST_IMPORTED, reason="GStreamer missing")


class _Device(object):
    """ Appsink without frames for the first n_gaps pulls. """
    def __init__(self, n_gaps):
        self.n_gaps, self.pulls = n_gaps, 0

    def emit(self, *args):
        self.pulls += 1
        return None if self.pulls <= self.n_gaps else self

    def get_property(self, name):
        return False

    def get_buffer(self):
        return None     # read() stops here, once the stall is over


class _Exit(object):
    def is_set(self):
        return False


@pytest.mark.parametrize("sei_active, pulls", [(False, 1), (True, 4)])
def test_stall_is_waited_out_only_on_sei_time(sei_active, pulls):
    capture = bc.BufferedCapture.__new__(bc.BufferedCapture)
    capture.config = Config()
    capture.config.media_backend = "gst"
    capture.video_file, capture.media_backend_override = None, False
    capture.exit, capture._sei_ts_active = _Exit(), sei_active
    capture.device = _Device(3)

    assert capture.read()[0] is False
    assert capture.device.pulls == pulls
