""" Tests of small BufferedCapture helpers: the check of the video_crop config value, the release of the
    raw frame arrays, the opening of a video file as the video source, the reading of a live GStreamer pipeline, and the
    GStreamer messages in the log.
"""

from __future__ import print_function, division, absolute_import

import multiprocessing
import os
import subprocess
import sys
import threading
import time
import types

import cv2
import numpy as np
import pytest

import RMS.BufferedCapture as BufferedCaptureModule
import RMS.ConfigReader as ConfigReader
from RMS.BufferedCapture import BufferedCapture, validVideoCrop
from RMS.Misc import AtomicFlag, frameBufferShape, obfuscatePassword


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


def testSingleChannelFrameIsGrayscale():
    """ A GRAY8 frame is reported as grayscale, not as a color frame because its columns differ. """

    bc = BufferedCapture.__new__(BufferedCapture)
    gray = np.random.RandomState(0).randint(0, 255, (720, 1280), dtype=np.uint8)
    color = np.random.RandomState(0).randint(0, 255, (720, 1280, 3), dtype=np.uint8)

    assert bc.isGrayscale(gray) is True
    assert bc.isGrayscale(np.zeros((720, 1280), dtype=np.uint8)) is True

    # The channels of a color camera are compared as before
    assert bc.isGrayscale(np.dstack([gray]*3))
    assert not bc.isGrayscale(color)
    assert bc.isGrayscale(np.zeros((720, 1280, 3), dtype=np.uint8)) is None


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


### Reading a live GStreamer pipeline ###

def _makeGstCapture(protocol='tcp'):
    """ A capture object which reads frames of 64x48 px from a GStreamer pipeline, without starting a process.

    Keyword arguments:
        protocol: [str] Transport of the RTSP stream, tcp or udp.

    Return:
        bc: [BufferedCapture]
    """

    bc = BufferedCapture.__new__(BufferedCapture)
    bc.video_file = None
    bc.media_backend_override = False
    bc.device = None
    bc.pipeline = None
    bc._bus_thread = None
    bc.start_timestamp = 0
    bc.last_raw_pts = None
    bc.frame_shape = (48, 64, 3)
    bc.config = types.SimpleNamespace(media_backend='gst', protocol=protocol, fps=25.0, camera_buffer=1,
        camera_latency=0.05, deviceID='rtsp://127.0.0.1/test', udp_buffer_size=524288, gst_queue_size=100,
        video_scale_width=None, video_scale_height=None, video_crop=None)

    # The smoothing of the frame times has its own state and is not tested here
    bc.smoothPTS = lambda pts: pts

    return bc


@pytest.mark.skipif(not BufferedCaptureModule.GST_IMPORTED, reason="GStreamer is not available")
@pytest.mark.parametrize('protocol, stall', [('tcp', 0.75), ('udp', 2.2)])
def testReadBridgesShortStall(protocol, stall):
    """ A stall which does not lose the stream is waited out: up to 1 s, and with UDP the 2 s for which the jitter
        buffer holds the stream after a lost packet. A failed read builds the pipeline again and loses about 15 s. """

    from gi.repository import Gst
    Gst.init(None)

    bc = _makeGstCapture(protocol)
    bc.pipeline = Gst.parse_launch("appsrc name=src is-live=true format=time "
        "caps=video/x-raw,format=BGR,width=64,height=48,framerate=25/1 ! appsink name=appsink sync=0")
    bc.device = bc.pipeline.get_by_name("appsink")
    bc.pipeline.set_state(Gst.State.PLAYING)

    # The next frame of the stream comes after the stall
    def pushFrame():
        time.sleep(stall)
        buf = Gst.Buffer.new_wrapped(b"\x10"*(64*48*3))
        buf.pts = Gst.SECOND
        bc.pipeline.get_by_name("src").emit("push-buffer", buf)

    source = threading.Thread(target=pushFrame)
    source.start()

    try:
        ret, frame, _ = bc.read()
    finally:
        source.join()
        bc.pipeline.set_state(Gst.State.NULL)

    assert ret
    assert frame.shape == (48, 64, 3)


@pytest.mark.skipif(not BufferedCaptureModule.GST_IMPORTED, reason="GStreamer is not available")
@pytest.mark.parametrize('wait, jump, expected', [(1.2, 1.24, False), (1.2, 0.08, True), (0, 1.24, True)])
def testLongStallIsADisconnection(wait, jump, expected):
    """ With UDP, packets which were held up for more than 1 s start the clock of the stream anew: the frame comes after
        a wait and its PTS has jumped. A lost packet has no jump, and a slow reader does not wait. """

    from gi.repository import Gst
    Gst.init(None)

    bc = _makeGstCapture('udp')
    bc.pipeline = Gst.parse_launch("appsrc name=src is-live=true format=time "
        "caps=video/x-raw,format=BGR,width=64,height=48,framerate=25/1 ! appsink name=appsink sync=0")
    bc.device = bc.pipeline.get_by_name("appsink")
    bc.pipeline.set_state(Gst.State.PLAYING)

    # Two frames, the second one after the wait
    def pushFrames():
        for delay, pts in ((0, 1), (wait, 1 + jump)):
            time.sleep(delay)
            buf = Gst.Buffer.new_wrapped(b"\x10"*(64*48*3))
            buf.pts = int(pts*Gst.SECOND)
            bc.pipeline.get_by_name("src").emit("push-buffer", buf)

    source = threading.Thread(target=pushFrames)
    source.start()

    try:
        assert bc.read()[0]

        # Without a wait, the second frame is there before it is read
        if wait == 0:
            source.join()
            time.sleep(0.2)
        assert bc.read()[0] == expected
    finally:
        source.join()
        bc.pipeline.set_state(Gst.State.NULL)


@pytest.mark.skipif(not BufferedCaptureModule.GST_IMPORTED, reason="GStreamer is not available")
def testFrameTimeWithoutStartDelay(monkeypatch):
    """ The time the pipeline takes from its start to PLAYING, where its clock starts, is not in the frame times. """

    from gi.repository import Gst
    Gst.init(None)

    delay = 0.5
    bc = _makeGstCapture()

    # A live test source instead of the camera, which notes when each frame was taken
    pipeline = Gst.parse_launch("videotestsrc name=src is-live=true ! "
        "video/x-raw,format=BGR,width=64,height=48,framerate=25/1 ! appsink name=appsink sync=0")
    taken = {}

    def noteTime(pad, info):
        taken[info.get_buffer().pts] = time.time()
        return Gst.PadProbeReturn.OK

    pipeline.get_by_name("src").get_static_pad("src").add_probe(Gst.PadProbeType.BUFFER, noteTime)
    monkeypatch.setattr(Gst, 'parse_launch', lambda pipeline_str: pipeline)

    # A slow computer: the pipeline waits before the change to PLAYING
    def slowStateChange(pipeline, target_state, timeout=60):
        if target_state == Gst.State.PLAYING:
            time.sleep(delay)
        return BufferedCapture.handleStateChange(bc, pipeline, target_state, timeout)

    bc.handleStateChange = slowStateChange

    pts_read = []
    bc.smoothPTS = lambda pts: pts_read.append(pts) or pts

    errors = []
    try:
        bc.device = bc.createGstreamDevice('BGR', max_retries=1)
        for _ in range(10):
            ret, _, timestamp = bc.read()
            assert ret
            errors.append(timestamp - taken[pts_read[-1]])
    finally:
        bc._bus_should_exit = True
        pipeline.set_state(Gst.State.NULL)

    # Only the configured camera delay is subtracted: 1 frame at 25 fps and 0.05 s
    assert abs(np.median(errors) + 0.09) < 0.1, errors


### GStreamer messages in the log ###

def _runGstLogging(gst_python):
    """ Run the start of the capture process up to the opening of the camera, make a GStreamer element fail and print
        the messages which reached the RMS log (run in a subprocess by testGStreamerMessagesReachLog).

    Arguments:
        gst_python: [bool] Behave as with the gst-python package, whose functions raise an error before Gst.init().
    """

    from gi.repository import Gst

    if gst_python:

        real_init, real_set_active = Gst.init, Gst.debug_set_active

        def notInitialized(*args):
            raise RuntimeError("Please call Gst.init(argv) before using GStreamer")

        def init(argv):
            Gst.debug_set_active = real_set_active
            return real_init(argv)

        Gst.debug_set_active, Gst.init = notInitialized, init

    messages = []
    BufferedCaptureModule.gstDebugLogger = lambda category, *args: messages.append(category.get_name())
    BufferedCaptureModule.initChildProcess = lambda *args: None

    # run() ends when the camera can't be opened
    config = ConfigReader.Config()
    array = multiprocessing.Array('B', int(np.prod(frameBufferShape(config))))
    start_time = multiprocessing.Value('d', 0.0)

    bc = BufferedCapture(array, start_time, array, start_time, config)
    bc.parent_pid = os.getppid()
    bc.initVideoDevice = bc.exit.set
    bc.run()

    Gst.init(None)
    pipeline = Gst.parse_launch("filesrc location=/does/not/exist ! fakesink")
    pipeline.set_state(Gst.State.PLAYING)
    pipeline.set_state(Gst.State.NULL)

    print("RESULT", "filesrc" in messages, int(Gst.debug_get_default_threshold()))


@pytest.mark.skipif(not BufferedCaptureModule.GST_IMPORTED, reason="GStreamer is not available")
@pytest.mark.parametrize('gst_debug, gst_python', [('2', False), ('2', True), ('2,rtspsrc:5', False)])
def testGStreamerMessagesReachLog(gst_debug, gst_python):
    """ The GStreamer messages go to the RMS log also with gst-python installed, and with a level for one element. """

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    code = "import Tests.test_BufferedCapture as t; t._runGstLogging({!r})".format(gst_python)

    out = subprocess.run([sys.executable, "-c", code], cwd=repo_root, env=dict(os.environ, GST_DEBUG=gst_debug),
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120, universal_newlines=True).stdout

    assert "RESULT True 2" in out, out


### Complete GStreamer pipeline as the device ###

@pytest.mark.parametrize("device, expected", [
    ("v4l2src device=/dev/video0 ! videoconvert ! appsink sync=0 name=appsink", True),
    ('videotestsrc ! appsink name = "appsink"', True),
    ("rtsp://192.168.42.10:554/user=admin&password=&channel=1&stream=0.sdp", False),
    ("v4l2src ! videoconvert ! appsink", False),
    ("v4l2src name=appsinksource ! appsink", False),
    (0, False),
])
def testIsCustomPipeline(device, expected):
    """ Only a pipeline which names its appsink is taken as it is, all other devices are opened as before. """

    assert BufferedCaptureModule.isCustomPipeline(device) == expected


def _makeCustomPipelineCapture(pixel_format, gst_colorspace, extra=""):
    """ A capture object whose device is a complete pipeline with a live test source.

    Arguments:
        pixel_format: [str] Format of the frames of the pipeline.
        gst_colorspace: [str] Format in the config.

    Keyword arguments:
        extra: [str] Another branch of the pipeline.

    Return:
        bc: [BufferedCapture]
    """

    bc = _makeGstCapture()
    bc.config.deviceID = ("videotestsrc is-live=true ! video/x-raw,format={:s},width=64,height=48,framerate=25/1 ! "
        "appsink name=appsink sync=0 {:s}".format(pixel_format, extra))
    bc.config.gst_colorspace = gst_colorspace
    bc.config.gst_decoder = 'decodebin'
    bc.config.raw_video_save = False
    bc.config.raw_video_duration = 30
    bc.config.width, bc.config.height = 64, 48
    bc.night_data_dir = None
    bc.reset_count = 0
    bc.convert_to_gray = False

    return bc


@pytest.mark.skipif(not BufferedCaptureModule.GST_IMPORTED, reason="GStreamer is not available")
@pytest.mark.parametrize("pixel_format, shape", [("BGR", (48, 64, 3)), ("GRAY8", (48, 64))])
def testCustomPipelineIsUsedAsGiven(pixel_format, shape):
    """ The frames of a complete pipeline are read with the times of the GStreamer backend. """

    bc = _makeCustomPipelineCapture(pixel_format, pixel_format)

    try:
        assert bc.initVideoDevice()
        assert bc.video_device_type == "gst"
        assert not bc.media_backend_override

        errors, timestamps = [], []
        for _ in range(10):
            ret, frame, timestamp = bc.read()
            assert ret
            assert frame.shape == shape
            timestamps.append(timestamp)
            errors.append(timestamp - time.time())

    finally:
        bc._bus_should_exit = True
        bc.pipeline.set_state(BufferedCaptureModule.Gst.State.NULL)

    # The frames are 40 ms apart, and only the configured camera delay (0.09 s) is subtracted
    assert np.allclose(np.diff(timestamps), 0.04, atol=0.002)
    assert abs(np.median(errors) + 0.09) < 0.1, errors


def _failIfOpenCVIsUsed(monkeypatch):
    """ Fail the test if the device is given to OpenCV. """

    monkeypatch.setattr(BufferedCaptureModule.cv2, 'VideoCapture', lambda *args: pytest.fail("OpenCV was used"))


@pytest.mark.skipif(not BufferedCaptureModule.GST_IMPORTED, reason="GStreamer is not available")
def testCustomPipelineWithWrongFormat(monkeypatch, caplog):
    """ Frames in another format than the configured one would be read wrongly, so the pipeline is not used. """

    _failIfOpenCVIsUsed(monkeypatch)
    bc = _makeCustomPipelineCapture("GRAY8", "BGR")
    bc.releaseRawArrays = lambda: None

    with caplog.at_level("INFO"):
        assert not bc.initVideoDevice()

    assert "gst_colorspace is BGR" in caplog.text


@pytest.mark.skipif(not BufferedCaptureModule.GST_IMPORTED, reason="GStreamer is not available")
def testCustomPipelineIsTriedAgain(monkeypatch):
    """ A camera which is missing at the start or was disconnected is used as soon as it is back. OpenCV can't open a
        pipeline, so the capture must not change to it. """

    _failIfOpenCVIsUsed(monkeypatch)
    bc = _makeCustomPipelineCapture("BGR", "BGR")
    bc.releaseRawArrays = lambda: None
    working_device = bc.config.deviceID

    # The source can't be opened
    bc.config.deviceID = "filesrc location=/nonexistent/camera ! appsink name=appsink"
    for _ in range(2):
        t_start = time.time()
        assert not bc.initVideoDevice()
        assert bc.device is None
        assert not bc.media_backend_override

        # The smoothing of the frame times is switched off after many resets, which a missing camera must not cause
        assert bc.reset_count == 0

        # The callers repeat the attempts and update the heartbeat between them, so one attempt has to be short
        assert time.time() - t_start < 5

    # The source is back
    bc.config.deviceID = working_device
    try:
        assert bc.initVideoDevice()
        assert bc.video_device_type == "gst"
        assert bc.read()[0]

    finally:
        bc._bus_should_exit = True
        bc.pipeline.set_state(BufferedCaptureModule.Gst.State.NULL)


@pytest.mark.skipif(not BufferedCaptureModule.GST_IMPORTED, reason="GStreamer is not available")
@pytest.mark.skipif(not os.path.isdir("/proc/self/fd"), reason="The open files can only be counted on Linux")
def testFailedPipelineLeavesNoFilesOpen(monkeypatch):
    """ A pipeline with a missing plugin is started again and again, so a failed attempt must not leave files open. """

    _failIfOpenCVIsUsed(monkeypatch)
    bc = _makeCustomPipelineCapture("BGR", "BGR")
    bc.releaseRawArrays = lambda: None
    bc.config.deviceID = "videotestsrc ! nonexistentelement ! appsink name=appsink"

    # The first attempt also opens the files which GStreamer needs all the time
    assert not bc.initVideoDevice()
    n_files = len(os.listdir("/proc/self/fd"))

    for _ in range(3):
        assert not bc.initVideoDevice()

    assert len(os.listdir("/proc/self/fd")) == n_files


@pytest.mark.skipif(not BufferedCaptureModule.GST_IMPORTED, reason="GStreamer is not available")
@pytest.mark.parametrize("location", ['"rtsp://192.0.2.1:554"', "rtspt://192.0.2.1/live", "rtsps://192.0.2.1/live"])
def testCustomPipelineIsNotProbed(monkeypatch, location):
    """ The address can be written in many ways in a pipeline, so it is not looked for, and the pipeline is started. """

    _failIfOpenCVIsUsed(monkeypatch)
    bc = _makeCustomPipelineCapture("BGR", "BGR")
    bc.releaseRawArrays = lambda: None
    bc.config.deviceID = "rtspsrc location={:s} ! decodebin ! videoconvert ! appsink name=appsink".format(location)
    bc.probeRtspService = lambda *args, **kwargs: pytest.fail("The address was probed")

    started = []
    bc.startGstPipeline = lambda pipeline_str, **kwargs: started.append(pipeline_str)

    assert not bc.initVideoDevice()
    assert started == [bc.config.deviceID]


@pytest.mark.skipif(not BufferedCaptureModule.GST_IMPORTED, reason="GStreamer is not available")
def testCameraAddressIsOpenedAsBefore(monkeypatch):
    """ Guard: a camera address is probed first, and is given to OpenCV if GStreamer can't open it. """

    opened = []
    monkeypatch.setattr(BufferedCaptureModule.cv2, 'VideoCapture', lambda device: opened.append(device))

    bc = _makeCustomPipelineCapture("BGR", "BGR")
    bc.releaseRawArrays = lambda: None
    bc.config.deviceID = "rtsp://192.0.2.1:554/user=admin&password=&channel=1&stream=0.sdp"
    bc.config.initialize_camera = bc.config.continuous_capture = False
    bc.config.rms_root_dir, bc.config.stationID = "", "XX0001"
    bc.createGstreamDevice = lambda *args, **kwargs: False

    # The camera does not answer
    bc.probeRtspService = lambda: (False, BufferedCaptureModule.RtspProbeResult.TIMEOUT)
    assert not bc.initVideoDevice()
    assert not opened

    # The camera answers, but the pipeline does not start
    bc.probeRtspService = lambda: (True, BufferedCaptureModule.RtspProbeResult.SUCCESS)
    assert bc.initVideoDevice()
    assert opened == [bc.config.deviceID]
    assert bc.media_backend_override


@pytest.mark.skipif(not BufferedCaptureModule.GST_IMPORTED, reason="GStreamer is not available")
def testCustomPipelineVideoSetting(monkeypatch, caplog):
    """ A pipeline which saves the video while raw_video_save is off, or the other way round, is reported. """

    bc = _makeCustomPipelineCapture("BGR", "BGR")
    bc.startGstPipeline = lambda pipeline_str, **kwargs: pipeline_str
    device = bc.config.deviceID

    with caplog.at_level("WARNING"):
        assert bc.createGstreamDevice('BGR') == device
        assert "raw_video_save" not in caplog.text

        bc.createGstreamDevice('BGR', video_file_dir="videos")
        assert "raw_video_save is on, but the pipeline does not save" in caplog.text

        bc.config.deviceID = device + " videotestsrc ! x264enc ! splitmuxsink name=splitmuxsink0"
        bc.createGstreamDevice('BGR')
        assert "raw_video_save is off, but the pipeline saves" in caplog.text


@pytest.mark.parametrize("text, expected", [

    # The address of a camera, with the password as a parameter
    ("rtsp://192.0.2.1:554/user=admin&password=SECRET&channel=1&stream=0.sdp",
     "rtsp://192.0.2.1:554/user=admin&password=****&channel=1&stream=0.sdp"),
    ('rtspsrc location="rtsp://192.0.2.1:554/user=admin&password=SECRET" ! appsink name=appsink',
     'rtspsrc location="rtsp://192.0.2.1:554/user=admin&password=****" ! appsink name=appsink'),

    ("rtsp://192.0.2.1:554/user=admin&channel=1&password=SECRET",
     "rtsp://192.0.2.1:554/user=admin&channel=1&password=****"),
    ("rtsp://192.0.2.1:554/username=admin&password=SEC'RET&channel=1",
     "rtsp://192.0.2.1:554/username=admin&password=****&channel=1"),

    # The password in front of the address
    ("rtsp://admin:SECRET@192.0.2.1:554/live", "rtsp://admin:****@192.0.2.1:554/live"),
    ("RTSP://admin:SECRET@192.0.2.1:554/live", "RTSP://admin:****@192.0.2.1:554/live"),
    ("http://admin:SECRET@192.0.2.1/video", "http://admin:****@192.0.2.1/video"),
    ("rtspsrc location=rtspt://admin:SEC@RET@192.0.2.1/live ! appsink name=appsink",
     "rtspsrc location=rtspt://admin:****@192.0.2.1/live ! appsink name=appsink"),

    # The password as a property of the source
    ('rtspsrc location=rtsp://192.0.2.1/live user-id=admin user-pw=SECRET ! appsink name=appsink',
     'rtspsrc location=rtsp://192.0.2.1/live user-id=admin user-pw=**** ! appsink name=appsink'),
    ('rtspsrc user-pw = "SECRET WORD" location=rtsp://192.0.2.1/live ! appsink name=appsink',
     'rtspsrc user-pw = "****" location=rtsp://192.0.2.1/live ! appsink name=appsink'),
    ("rtspsrc user-pw='SECRET WORD' location=rtsp://192.0.2.1/live ! appsink name=appsink",
     "rtspsrc user-pw='****' location=rtsp://192.0.2.1/live ! appsink name=appsink"),

    # Nothing to hide: no password, an empty one and the default one
    ("rtsp://192.0.2.1:554/live", "rtsp://192.0.2.1:554/live"),
    ("rtsp://192.0.2.1:554/user=admin&password=&channel=1&stream=0.sdp",
     "rtsp://192.0.2.1:554/user=admin&password=&channel=1&stream=0.sdp"),
    ("rtsp://192.0.2.1:554/user=admin&password=password&channel=1",
     "rtsp://192.0.2.1:554/user=admin&password=password&channel=1"),
    ("v4l2src device=/dev/video0 ! appsink name=appsink", "v4l2src device=/dev/video0 ! appsink name=appsink"),
    ("0", "0"),
])
def testPasswordIsHidden(text, expected):
    """ The password of the camera is hidden in the log, in all ways in which it can be given. """

    assert obfuscatePassword(text) == expected


@pytest.mark.skipif(not BufferedCaptureModule.GST_IMPORTED, reason="GStreamer is not available")
def testPasswordIsNotLogged(monkeypatch, caplog):
    """ The password is in no message of the log when a device is opened. """

    _failIfOpenCVIsUsed(monkeypatch)
    bc = _makeCustomPipelineCapture("BGR", "BGR")
    bc.releaseRawArrays = lambda: None
    bc.config.deviceID = "filesrc location=/nonexistent/rtsp://admin:SECRET@192.0.2.1 ! appsink name=appsink"

    with caplog.at_level("DEBUG"):
        assert not bc.initVideoDevice()

    assert "admin:****@192.0.2.1" in caplog.text
    assert "SECRET" not in caplog.text
