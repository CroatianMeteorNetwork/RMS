""" Tests of small BufferedCapture helpers: the check of the video_crop config value, the release of the
    raw frame arrays, and the opening of a video file as the video source.
"""

from __future__ import print_function, division, absolute_import

import datetime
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
            "filesink location=\"{}\"".format(n_frames, path))
    except Exception as e:
        pytest.skip("GStreamer can't encode the test video: {}".format(e))

    pipeline.set_state(Gst.State.PLAYING)
    pipeline.get_bus().timed_pop_filtered(30*Gst.SECOND, Gst.MessageType.EOS | Gst.MessageType.ERROR)
    pipeline.set_state(Gst.State.NULL)

    return path


def _gstH264DecoderAvailable():
    """ Check if GStreamer has a decoder for H.264 video, independently of the capture code. """

    from gi.repository import Gst
    Gst.init(None)

    decoders = Gst.ElementFactory.list_get_elements(
        Gst.ELEMENT_FACTORY_TYPE_DECODER | Gst.ELEMENT_FACTORY_TYPE_MEDIA_VIDEO, Gst.Rank.MARGINAL)
    h264 = Gst.ElementFactory.list_filter(decoders, Gst.Caps.from_string("video/x-h264"), Gst.PadDirection.SINK,
        False)

    return len(h264) > 0


def _readGstVideoFile(path, n_frames):
    """ Read the given video file with GStreamer as the capture does, pausing after the first frame (as the capture
        does while it waits for the compression), and print the outcome (run in a subprocess by
        testVideoFileOpensWithGStreamer).
    """

    bc = _makeVideoFileCapture(path, media_backend='gst')
    opened = bc.initVideoDevice()
    device_type = bc.video_device_type

    frames = []
    for i in range(n_frames):

        ret, frame = bc.device.read()
        if not ret:
            break

        frames.append(frame)

        # Let the decoder run ahead and fill its buffers
        if i == 0:
            time.sleep(1.0)

    # The next read is the end of the file
    ret_end, _ = bc.device.read()

    bc.device.release()

    # Every noise frame is different, so frames overwritten by later ones show up as duplicates
    print("RESULT", opened, device_type, frames[0].shape, len(frames), len(set(f.tobytes() for f in frames)),
        ret_end)


@pytest.mark.skipif(not BufferedCaptureModule.GST_IMPORTED, reason="GStreamer is not available")
def testVideoFileOpensWithGStreamer(tmp_path):
    """ A video file read by GStreamer is reported as opened, and all of its frames are read, the first one too,
        also when the reader pauses and keeps the frames, and the read after the last frame is the end of the file.
        The file is read in a subprocess, so a decoder deadlock fails the test instead of hanging the test run.
    """

    if not _gstH264DecoderAvailable():
        pytest.skip("GStreamer has no H.264 decoder")

    # A directory with a space in its name, as a video file given with -i can have
    video_dir = tmp_path/"video files"
    video_dir.mkdir()

    n_frames = 300
    path = _writeGstTestVideo(video_dir, n_frames)

    # Run from the repository root, so the subprocess imports the same RMS and Tests packages
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    code = "import Tests.test_BufferedCapture as t; t._readGstVideoFile({!r}, {:d})".format(path, n_frames)

    try:
        out = subprocess.run([sys.executable, "-c", code], cwd=repo_root, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, timeout=120, universal_newlines=True).stdout

    except subprocess.TimeoutExpired:
        pytest.fail("Reading the video file with GStreamer blocked")

    assert "RESULT True gst (48, 64) 300 300 False" in out, out


# The time value of GStreamer which stands for no time
GST_NO_TIME = 2**64 - 1


def _makeSegmentCapture(tmp_path, monkeypatch, start_timestamp):
    """ Make a capture object as it is while a pipeline which saves the raw video runs, with a stub of GStreamer.

    Arguments:
        tmp_path: [Path] Data directory of the station.
        monkeypatch: [MonkeyPatch] pytest fixture to replace the GStreamer module with the stub.
        start_timestamp: [float] Unix time of the start of the pipeline (s).

    Return:
        [BufferedCapture] The capture object, its process is not started.
    """

    monkeypatch.setattr(BufferedCaptureModule, 'Gst', types.SimpleNamespace(CLOCK_TIME_NONE=GST_NO_TIME,
        Format=types.SimpleNamespace(TIME=3)), raising=False)

    bc = BufferedCapture.__new__(BufferedCapture)
    bc.config = types.SimpleNamespace(stationID='XX0001', data_dir=str(tmp_path), video_dir='VideoFiles')
    bc.start_timestamp = start_timestamp
    bc.last_pts_correction_ns = 0
    bc.last_running_time_ns = None
    bc.last_segment_savetime = start_timestamp

    return bc


def _makeSample(pts):
    """ Make a stub of the first GStreamer sample of a video segment, with the running time equal to its PTS.

    Arguments:
        pts: [int] Presentation time of the sample (ns).

    Return:
        [SimpleNamespace] The sample.
    """

    return types.SimpleNamespace(get_buffer=lambda: types.SimpleNamespace(pts=pts),
        get_segment=lambda: types.SimpleNamespace(to_running_time=lambda time_format, value: value))


def _segmentTime(path):
    """ Read the time of a video segment from its file name.

    Arguments:
        path: [str] Path of the segment.

    Return:
        [float] Unix time (s).
    """

    name_time = datetime.datetime.strptime(os.path.basename(path), 'XX0001_%Y%m%d_%H%M%S_%f_video.mkv')

    return (name_time - datetime.datetime(1970, 1, 1)).total_seconds()


@pytest.mark.parametrize('pts', [0, 40*10**6, 30*10**9, 23*3600*10**9])
def testVideoSegmentNamedByItsFirstSample(tmp_path, monkeypatch, pts):
    """ Guard: a segment with a good time is named by the start of the pipeline plus the time of its first sample. """

    start_timestamp = 1790000000.25
    bc = _makeSegmentCapture(tmp_path, monkeypatch, start_timestamp)

    path = bc.moveSegment(None, 0, _makeSample(pts))

    assert _segmentTime(path) == pytest.approx(start_timestamp + pts/1e9, abs=2e-6)
    assert os.path.isdir(os.path.dirname(path))


def testVideoSegmentWithWildTimeIsFiledNow(tmp_path, monkeypatch):
    """ A wild time of the first sample (a camera which restarted its clock) must not put the segment into a directory
        centuries ahead (or raise, with a 32-bit time_t), it is named by the last good frame, or the current time.
    """

    now = time.time()
    bc = _makeSegmentCapture(tmp_path, monkeypatch, now - 60)

    # No frame was read yet: the current time
    assert abs(_segmentTime(bc.moveSegment(None, 0, _makeSample(2**63))) - now) < 30

    # The last frame read was 50 s after the start
    bc.last_running_time_ns = 50*10**9
    assert _segmentTime(bc.moveSegment(None, 1, _makeSample(2**63))) == pytest.approx(now - 10, abs=1e-3)


def testVideoSegmentWithoutTimeKeepsTheEarlierSegment(tmp_path, monkeypatch):
    """ A segment without a time after a restart of the pipeline must not get the name of the segment before it, which
        would be overwritten.
    """

    bc = _makeSegmentCapture(tmp_path, monkeypatch, time.time() - 60)

    first_path = bc.moveSegment(None, 0, _makeSample(30*10**9))
    second_path = bc.moveSegment(None, 0, _makeSample(GST_NO_TIME))

    assert second_path != first_path
