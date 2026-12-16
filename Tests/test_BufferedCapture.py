""" Tests of small BufferedCapture helpers: the check of the video_crop config value, the release of the
    raw frame arrays, and the opening of a video file as the video source.
"""

from __future__ import print_function, division, absolute_import

import os
import subprocess
import sys
import time
import types

import cv2
import numpy as np
import pytest

import RMS.BufferedCapture as BufferedCaptureModule
from RMS.BufferedCapture import BufferedCapture, validVideoCrop
from RMS.Misc import AtomicFlag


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


### Video file as the video source ###

def _makeVideoFileCapture(video_file, media_backend='cv2'):
    """ A capture object reading the given video file, set up as BufferedCapture.__init__ leaves the attributes
        initVideoDevice uses, without starting a process.
    """

    bc = BufferedCapture.__new__(BufferedCapture)
    bc.video_file = video_file
    bc.device = None
    bc.video_device_type = None
    bc.exit = AtomicFlag()
    bc.config = types.SimpleNamespace(media_backend=media_backend, gst_decoder='avdec_h264',
        gst_colorspace='GRAY8')

    return bc


def _writeTestVideo(dir_path):
    """ Write a short MJPG video, named like a capture (the name holds the time of the first frame). """

    path = os.path.join(str(dir_path), "XX0001_20240713_052714_473898.avi")

    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 25, (64, 48))
    for i in range(30):
        writer.write(np.full((48, 64, 3), i, dtype=np.uint8))
    writer.release()

    return path


def testVideoFileOpensWithOpenCV(tmp_path):
    """ A video file which opens is a connected video source: initVideoDevice must report success, otherwise
        run() waits for the device to be connected forever (#421).
    """

    bc = _makeVideoFileCapture(_writeTestVideo(tmp_path))

    assert bc.initVideoDevice() is True
    assert bc.device.isOpened()
    assert bc.video_device_type == "cv2"
    assert not bc.exit.is_set()

    bc.device.release()


def testMissingVideoFileStopsCapture(tmp_path):
    """ A video file which can't be opened stops the capture instead of being waited for like a camera. """

    bc = _makeVideoFileCapture(os.path.join(str(tmp_path), "XX0001_20240713_052714_473898.avi"))

    assert bc.initVideoDevice() is False
    assert bc.device is None
    assert bc.exit.is_set()


def testGStreamerFailureFallsBackToOpenCV(tmp_path, monkeypatch):
    """ If GStreamer can't read the file (e.g. its decoder is not installed), OpenCV reads it. """

    def failingGstVideoFile(*args, **kwargs):
        raise ValueError("Could not obtain sample.")

    monkeypatch.setattr(BufferedCaptureModule, 'GST_IMPORTED', True)
    monkeypatch.setattr(BufferedCaptureModule, 'GstVideoFile', failingGstVideoFile)

    bc = _makeVideoFileCapture(_writeTestVideo(tmp_path), media_backend='gst')

    assert bc.initVideoDevice() is True
    assert isinstance(bc.device, cv2.VideoCapture)
    assert bc.video_device_type == "cv2"

    bc.device.release()


def _openUnreadableFile(path):
    """ Open the given file with GStreamer as the capture does and print the outcome (run in a subprocess by
        testUnreadableFileWithGStreamerStopsCapture).
    """

    bc = _makeVideoFileCapture(path, media_backend='gst')
    ret = bc.initVideoDevice()

    print("RESULT", ret, bc.device is None, bc.exit.is_set())


@pytest.mark.skipif(not BufferedCaptureModule.GST_IMPORTED, reason="GStreamer is not available")
def testUnreadableFileWithGStreamerStopsCapture(tmp_path):
    """ GStreamer must report a file it can't decode instead of blocking on the first frame, and the capture
        stops when OpenCV can't read the file either. The file is opened in a subprocess, so a blocking read
        fails the test instead of hanging the test run.
    """

    path = os.path.join(str(tmp_path), "XX0001_20240713_052714_473898.mkv")
    with open(path, 'wb') as f:
        f.write(b"This is not a video file.\n"*200)

    # Run from the repository root, so the subprocess imports the same RMS and Tests packages
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    code = "import Tests.test_BufferedCapture as t; t._openUnreadableFile({!r})".format(path)

    try:
        out = subprocess.run([sys.executable, "-c", code], cwd=repo_root, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, timeout=120, universal_newlines=True).stdout

    except subprocess.TimeoutExpired:
        pytest.fail("Opening an undecodable file with GStreamer blocked")

    assert "RESULT False True True" in out, out


def _writeGstTestVideo(dir_path, n_frames):
    """ Encode a short noise video to H.264 in a Matroska file, as the capture saves raw video. """

    from gi.repository import Gst
    Gst.init(None)

    path = os.path.join(str(dir_path), "XX0001_20240713_052714_473898.mkv")
    try:
        pipeline = Gst.parse_launch("videotestsrc num-buffers={} pattern=snow ! "
            "video/x-raw,width=64,height=48,framerate=25/1 ! x264enc ! h264parse ! matroskamux ! "
            "filesink location={}".format(n_frames, path))
    except Exception as e:
        pytest.skip("GStreamer can't encode the test video: {}".format(e))

    pipeline.set_state(Gst.State.PLAYING)
    pipeline.get_bus().timed_pop_filtered(30*Gst.SECOND, Gst.MessageType.EOS | Gst.MessageType.ERROR)
    pipeline.set_state(Gst.State.NULL)

    return path


@pytest.mark.skipif(not BufferedCaptureModule.GST_IMPORTED, reason="GStreamer is not available")
def testVideoFileOpensWithGStreamer(tmp_path):
    """ A video file read by GStreamer is reported as opened, and all of its frames are read, also when the
        reader pauses (as the capture does while it waits for the compression) and keeps the frames.
    """

    n_frames = 300
    bc = _makeVideoFileCapture(_writeGstTestVideo(tmp_path, n_frames), media_backend='gst')

    assert bc.initVideoDevice() is True
    assert bc.video_device_type == "gst"
    assert bc.deviceIsOpened()

    frames = []
    for i in range(n_frames):

        ret, frame = bc.device.read()
        if not ret:
            break

        frames.append(frame)

        # Let the decoder run ahead and fill its buffers
        if i == 0:
            time.sleep(1.0)

    bc.device.release()

    # Every frame is read, the first one too (it was pulled when the file was opened)
    assert frames[0].shape == (48, 64)
    assert len(frames) == n_frames

    # The kept frames are not overwritten by the later ones (every noise frame is different)
    assert len(set(frame.tobytes() for frame in frames)) == len(frames)
