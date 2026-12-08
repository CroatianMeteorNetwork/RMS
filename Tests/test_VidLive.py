"""
Tests of the reading of a .vid file which is still being written (InputTypeUWOVid with live=True): only the frames
written so far are read (a frame whose end is at least a frame below the size of the file), the reader waits for
new frames, frame numbers never wrap around to the first frame, frames read while they were being written (a torn
or stale frame: its header of another kind, its counter not following the frame before it, its time far from the
model of the timestamps) are read again and give up with a clear error, the model of the timestamps built from the
frames so far is the model of the complete file at its end, and the frames and times are those of the finished
file read as usual.
"""

import threading
import time

import numpy as np
import pytest

import RMS.ConfigReader as cr
import RMS.Formats.FrameInterface as fi
from RMS.Formats import Vid
from RMS.Formats.FrameBuffer import SegmentBuffer
from RMS.Formats.FrameInterface import InputTypeUWOVid, LiveFrameError, detectInputType

from Tests.test_VidTimeRepair import regular


WIDTH, HEIGHT = 128, 256
SEQLEN = WIDTH*HEIGHT*2

# Writes of the writer (bytes), as a recorder writes a frame in parts
WRITE_BYTES = 65536


def frameBytes(k, t, counter, magic=0x10000):
    """ One frame of the vid format: the header in its first bytes, then distinct pixels.

    Arguments:
        k: [int] Index of the frame (for the pixels).
        t: [float] Timestamp (Unix s).
        counter: [int] Frame counter.

    Keyword arguments:
        magic: [int] Magic number of the header. 0x10000 by default.

    Return:
        [bytes] The frame.
    """

    # The timestamp in seconds and microseconds
    ts = int(np.floor(t))
    tu = int(round((t - ts)*1e6))
    if tu == 1000000:
        ts, tu = ts + 1, 0

    # The header (magic, size of the frame, counter, timestamp, size of the image), then the pixels
    header = b''.join([
        np.array([magic, SEQLEN, 116, 0, counter], dtype=np.uint32).tobytes(),
        np.array([ts, tu], dtype=np.int32).tobytes(),
        np.array([1, WIDTH, HEIGHT, 16], dtype=np.int16).tobytes(),
        np.array([0, 0, 0, 0], dtype=np.uint16).tobytes(),
        np.array([30000, 0], dtype=np.uint32).tobytes(),
        bytes(64)])
    data = bytearray(((np.arange(SEQLEN//2) + 13*k)%60000).astype(np.uint16).tobytes())
    data[:len(header)] = header

    return bytes(data)


def recording(n, off=(), lost=()):
    """ The frames of a recording of n frames, with the seconds field off by a second in the given frames and a
        frame lost after the given frames. """

    times, counters = regular(n, lost=lost)
    times[list(off)] -= 1.0

    return [frameBytes(k, times[k], counters[k]) for k in range(n)]


class SlowWriter(threading.Thread):
    def __init__(self, path, frames, delay=0.0):
        """ Appends frames to a file in parts of WRITE_BYTES ('ab'), as a recorder writing a file, from a thread.
            It can be paused, and stopped with a part of a frame written.

        Arguments:
            path: [str] The file.
            frames: [list] Frames to append (bytes).

        Keyword arguments:
            delay: [float] Wait after every frame (s). 0 by default.
        """

        # The file and its frames, and how many of them are written
        super(SlowWriter, self).__init__(daemon=True)
        self.path = path
        self.frames = frames
        self.delay = delay
        self.running = threading.Event()
        self.running.set()
        self.written = 0


    def run(self):
        """ Append the frames, waiting while paused. """

        # Every frame in parts, flushed so a reader sees every part
        with open(self.path, 'ab') as f:
            for frame in self.frames:
                self.running.wait()
                for i in range(0, len(frame), WRITE_BYTES):
                    f.write(frame[i:i + WRITE_BYTES])
                    f.flush()
                self.written += 1
                if self.delay:
                    time.sleep(self.delay)


def writeFrames(path, frames, mode='ab'):
    """ Write frames to a file at once. """

    with open(path, mode) as f:
        for frame in frames:
            f.write(frame)


def openLive(path, **kwargs):
    """ A live handle of the file. """

    kwargs.setdefault('chunk_frames', 16)

    return InputTypeUWOVid(str(path), cr.Config(), live=True, **kwargs)


@pytest.fixture
def noWait(monkeypatch):
    """ No wait between the reads of frames read again. """

    monkeypatch.setattr(fi, 'LIVE_RETRY_WAIT', 0.0)


def test_frames_written_so_far(tmp_path):
    path = str(tmp_path/'test.vid')
    frames = recording(60)
    writeFrames(path, frames[:20], mode='wb')

    # The frames whose end is a frame below the size of the file
    handle = openLive(path)
    assert handle.total_frames == 19
    assert handle.availableFrames() == 19

    # A torn tail (half a frame written) is not read, nor the frame before it
    writeFrames(path, [frames[20], frames[21][:SEQLEN//2]])
    assert handle.availableFrames() == 20
    assert openLive(path, live_margin_frames=0).availableFrames() == 21

    # The rest of the frame, and more frames
    writeFrames(path, [frames[21][SEQLEN//2:]] + frames[22:30])
    assert handle.availableFrames() == 29
    assert handle.total_fr_chunks == 29//16

    # A finished file is read to its last whole frame
    handle.finishLive()
    assert handle.total_frames == 30


def test_no_wrap(tmp_path):
    path = str(tmp_path/'test.vid')
    writeFrames(path, recording(20), mode='wb')
    handle = openLive(path)

    # A frame which is not written yet is an error, never the first frame
    for fr in (19, 25, -1):
        with pytest.raises(LiveFrameError):
            handle.setFrame(fr)
    with pytest.raises(LiveFrameError):
        handle.loadFrameBlock(19, 4)
    with pytest.raises(LiveFrameError):
        handle.currentFrameTime(frame_no=22)
    with pytest.raises(LiveFrameError):
        handle.loadChunk(first_frame=32)

    # The frames up to the last one which can be read
    frames, times = handle.loadFrameBlock(16, 10)
    assert len(frames) == 3
    handle.setFrame(18)
    with pytest.raises(LiveFrameError):
        handle.nextFrame()

    # Nor does a segment of the input in memory wrap around
    buffer = SegmentBuffer(handle, 32)
    buffer.load(0, 16)
    buffer.setFrame(20)
    with pytest.raises(LiveFrameError):
        buffer.loadFrame()


def test_waits_for_the_writer(tmp_path):
    path = str(tmp_path/'test.vid')
    frames = recording(80)
    writeFrames(path, frames[:10], mode='wb')
    handle = openLive(path)

    # The writer appends frames slowly, the reader waits for them
    writer = SlowWriter(path, frames[10:], delay=0.005)
    writer.start()
    assert handle.waitForFrames(60, timeout=20) >= 60
    frames_read, _ = handle.loadFrameBlock(30, 30)
    assert len(frames_read) == 30
    writer.join()

    # The time is up before frames which never come
    t0 = time.time()
    assert handle.waitForFrames(200, timeout=0.3, poll=0.05) == 79
    assert time.time() - t0 >= 0.3

    # A finished file is not waited for
    handle.finishLive()
    assert handle.waitForFrames(200) == 80


def test_writer_pause(tmp_path):
    path = str(tmp_path/'test.vid')
    frames = recording(60)
    writeFrames(path, frames[:10], mode='wb')
    handle = openLive(path)

    # The writer pauses after some frames: the wait ends with the frames so far
    writer = SlowWriter(path, frames[10:])
    writer.running.clear()
    writer.start()
    assert handle.waitForFrames(30, timeout=0.3, poll=0.05) == 9

    # And continues
    writer.running.set()
    assert handle.waitForFrames(59, timeout=20) == 59
    writer.join()


def test_bad_frame_read_again(tmp_path, monkeypatch, noWait):
    path = str(tmp_path/'test.vid')
    frames = recording(30)

    # Frame 15 is read with a wrong header (e.g. a stale page while it was written), and is right when read
    #   again (after it is dropped from the page cache)
    bad = bytearray(frames[15])
    bad[:4] = bytes(4)
    writeFrames(path, frames[:15] + [bytes(bad)] + frames[16:], mode='wb')
    dropped = []

    def drop(fid, first, n_frames, seqlen):
        """ Dropping the frames from the page cache: frame 15 is right when it is read again. """

        # The frames dropped, and frame 15 as it was written whole
        dropped.append((first, n_frames))
        with open(path, 'r+b') as f:
            f.seek(15*SEQLEN)
            f.write(frames[15][:4])

    # The frames read live are those of the file read as usual, frame 15 read again once
    monkeypatch.setattr(fi, 'dropFromPageCache', drop)
    handle = openLive(path, chunk_frames=8)
    frames_read, _ = handle.loadFrameBlock(10, 10)
    assert dropped == [(15, 5)]
    assert handle.vid_counters[15] == handle.vid_counters[14] + 1
    offline = InputTypeUWOVid(path, cr.Config(), chunk_frames=16)
    ref, _ = offline.loadFrameBlock(10, 10)
    assert all(np.array_equal(a, b) for a, b in zip(frames_read, ref))


@pytest.mark.parametrize("problem", ["magic", "counter", "time"])
def test_bad_frame_gives_up(tmp_path, noWait, problem):
    path = str(tmp_path/'test.vid')
    times, counters = regular(60)
    frames = [frameBytes(k, times[k], counters[k]) for k in range(60)]

    # A frame at the moving end which stays wrong: a header of another kind, a counter which jumps, a time far from
    #   the counter (in the model of the timestamps of the frames before it)
    if problem == 'magic':
        frames[45] = frameBytes(45, times[45], counters[45], magic=0x20000)
    elif problem == 'counter':
        frames[45] = frameBytes(45, times[45], counters[45] + 2)
    else:
        frames[45] = frameBytes(45, times[45] + 60, counters[45])
    writeFrames(path, frames[:40], mode='wb')
    handle = openLive(path, live_read_tries=3)
    handle.refreshTimeModel()
    writeFrames(path, frames[40:])

    # The frames before it are read; the frame itself (also as the first of a read, after the frame before it) is
    #   an error after the tries
    assert len(handle.loadFrameBlock(0, 45)[0]) == 45
    for first in (40, 45):
        with pytest.raises(LiveFrameError, match='Frame 45'):
            handle.loadFrameBlock(first, 10)


def test_time_model_and_frames_as_finished_file(tmp_path):
    path = str(tmp_path/'test.vid')
    frames = recording(400, off=[50, 51, 300], lost=[120])
    writeFrames(path, frames[:40], mode='wb')
    handle = openLive(path)

    # The frames are read in blocks as they are written, the model of the timestamps is built again
    writer = SlowWriter(path, frames[40:])
    writer.start()
    read, times = [], []
    while len(read) < 400:
        n = handle.waitForFrames(len(read) + 64, timeout=20)
        if writer.written == len(frames) - 40:
            handle.finishLive()
            n = handle.total_frames
        if n > len(read):
            handle.refreshTimeModel()
            f, t = handle.loadFrameBlock(len(read), n - len(read))
            read += [x.copy() for x in f]
            times += t
    writer.join()

    # The model at the end is the model of the finished file
    with open(path, 'rb') as f:
        assert str(handle.vid_time_model) == str(Vid.frameTimeModel(f))

    # The frames and times are those of the finished file read as usual (the seconds field corrected)
    offline = InputTypeUWOVid(path, cr.Config(), chunk_frames=16)
    ref, ref_times = offline.loadFrameBlock(0, 400)
    assert all(np.array_equal(a, b) for a, b in zip(read, ref))
    assert times[60:] == ref_times[60:]
    assert offline.total_frames == handle.total_frames == 400
    assert handle.fps == pytest.approx(offline.fps, rel=1e-3)


def test_chunk_and_frame_as_finished_file(tmp_path):
    path = str(tmp_path/'test.vid')
    writeFrames(path, recording(100), mode='wb')
    handle = openLive(path)
    offline = InputTypeUWOVid(path, cr.Config(), chunk_frames=16)

    # A chunk and single frames of the frames written are those of the finished file
    a, b = handle.loadChunk(first_frame=32), offline.loadChunk(first_frame=32)
    assert np.array_equal(a.maxpixel, b.maxpixel)
    assert handle.frame_chunk_unix_times == offline.frame_chunk_unix_times
    for i in (5, 77):
        handle.setFrame(i)
        offline.setFrame(i)
        assert np.array_equal(handle.loadFrame(), offline.loadFrame())
        assert handle.currentFrameTime(frame_no=i + 1) == offline.currentFrameTime(frame_no=i + 1)


def test_open_live(tmp_path):

    # Nothing written yet
    path = str(tmp_path/'test.vid')
    writeFrames(path, [], mode='wb')
    with pytest.raises(LiveFrameError):
        openLive(path)

    # Only .vid files are read live
    writeFrames(path, recording(10), mode='wb')
    handle = detectInputType(path, cr.Config(), detection=True, live=True)
    assert handle.live and (handle.total_frames == 9)
    with pytest.raises(ValueError):
        detectInputType(str(tmp_path/'test.mp4'), cr.Config(), live=True)


@pytest.mark.parametrize("gap_frames", [640, 3200])
def test_gap_in_the_recording(tmp_path, noWait, gap_frames):
    """ A gap in the recording longer than LIVE_TIME_TOLERANCE after the model of the timestamps was built from the
        frames before it: the frames after the gap are read (as from the whole file, which has no model then),
        not taken for frames read while they were written. """

    path = str(tmp_path/'test.vid')
    times, counters = regular(1000, lost=[600], n_lost=gap_frames)
    frames = [frameBytes(k, times[k], counters[k]) for k in range(1000)]

    # The model from the frames before the gap, then the frames after it
    writeFrames(path, frames[:500], mode='wb')
    handle = openLive(path, live_read_tries=2)
    assert handle.refreshTimeModel() is not None
    writeFrames(path, frames[500:])
    handle.refreshTimeModel()

    # The frames across the gap, with the times of the whole file read as usual
    frames_read, times_read = handle.loadFrameBlock(550, 100)
    assert len(frames_read) == 100
    offline = InputTypeUWOVid(path, cr.Config(), chunk_frames=16)
    ref_frames, ref_times = offline.loadFrameBlock(550, 100)
    assert times_read == ref_times
    assert all(np.array_equal(a, b) for a, b in zip(frames_read, ref_frames))


def test_one_frame_far_from_the_model_read_again(tmp_path, noWait):
    """ A single frame at the moving end whose time is far from the model (not a gap: the frames after it follow
        the model) still fails after its reads, also after the model is built again. """

    # A recording with the time of frame 45 a minute off, written after the model of the first frames
    path = str(tmp_path/'test.vid')
    times, counters = regular(80)
    frames = [frameBytes(k, times[k], counters[k]) for k in range(80)]
    frames[45] = frameBytes(45, times[45] + 60, counters[45])
    writeFrames(path, frames[:40], mode='wb')
    handle = openLive(path, live_read_tries=3)
    handle.refreshTimeModel()
    writeFrames(path, frames[40:])
    assert handle.refreshTimeModel() is not None
    with pytest.raises(LiveFrameError, match='Frame 45'):
        handle.loadFrameBlock(40, 10)


@pytest.mark.parametrize("fixed", [True, False])
def test_zero_filled_first_frame_read_again(tmp_path, monkeypatch, noWait, fixed):
    """ The first frame of a live block read which is still zero-filled (not written yet, e.g. a page of a network
        file system ahead of the data) is read again, and read whole once it is written; if it stays zero-filled
        the read fails with LiveFrameError (not with an error of the shape of the frames). """

    path = str(tmp_path/'test.vid')
    frames = recording(30)
    writeFrames(path, frames[:20] + [bytes(len(frames[20]))] + frames[21:], mode='wb')

    # Dropping the frames from the page cache: the frame is written whole meanwhile, or not
    def drop(fid, first, n_frames, seqlen):
        """ The frame written whole when its pages are dropped (if it gets fixed). """

        # The writer finishes the frame
        if fixed:
            with open(path, 'r+b') as f:
                f.seek(20*SEQLEN)
                f.write(frames[20])

    # Read again until it is whole (as the file read as usual), or a failure of the read if it stays zero-filled
    monkeypatch.setattr(fi, 'dropFromPageCache', drop)
    handle = openLive(path, live_read_tries=3)
    if fixed:
        frames_read, _ = handle.loadFrameBlock(20, 5)
        offline = InputTypeUWOVid(path, cr.Config(), chunk_frames=16)
        ref, _ = offline.loadFrameBlock(20, 5)
        assert all(np.array_equal(a, b) for a, b in zip(frames_read, ref))
    else:
        with pytest.raises(LiveFrameError, match='Frame 20'):
            handle.loadFrameBlock(20, 5)
