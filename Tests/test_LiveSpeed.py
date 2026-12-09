"""
Tests of the speed-ups of the processing of a growing .vid file (live): the frames read ahead of the reader in a
background thread (LiveReadahead, which the reads take from memory, with frames and times those of the file read as
usual, only frames written whole, a jump when the reads go elsewhere, and the reads of the file itself after an error
of the thread).
"""

import time

import numpy as np

import RMS.ConfigReader as cr
import RMS.Formats.FrameInterface as fi
from RMS.Formats.FrameInterface import InputTypeUWOVid

from Tests.test_VidLive import SEQLEN, SlowWriter, openLive, recording, writeFrames


def waitFor(condition, timeout=10.0):
    """ Wait until the condition is true or the time is up, and return it. """

    t0 = time.time()
    while (not condition()) and (time.time() - t0 < timeout):
        time.sleep(0.02)

    return condition()


### The readahead ###

def test_readahead_frames_as_read_directly(tmp_path):
    path = str(tmp_path/'test.vid')
    frames = recording(400, off=[50, 51, 300], lost=[120])
    writeFrames(path, frames[:40], mode='wb')
    handle = openLive(path)
    handle.startReadahead(64)
    readahead = handle.readahead

    # The frames are read in blocks as they are written, most of them from the readahead, which never holds more
    #   frames than it may
    writer = SlowWriter(path, frames[40:], delay=0.005)
    writer.start()
    read, times, held = [], [], 0
    while len(read) < 400:
        n = handle.waitForFrames(len(read) + 32, timeout=20)
        if writer.written == len(frames) - 40:
            handle.finishLive()
            n = handle.total_frames
        held = max(held, readahead.end - readahead.start)
        if n > len(read):
            handle.refreshTimeModel()
            f, t = handle.loadFrameBlock(len(read), n - len(read))
            read += [x.copy() for x in f]
            times += t
            time.sleep(0.3)
    writer.join()
    assert readahead.frames_taken > 200
    assert held <= 64

    # The frames and times are those of the finished file read as usual
    offline = InputTypeUWOVid(path, cr.Config(), chunk_frames=16)
    ref, ref_times = offline.loadFrameBlock(0, 400)
    assert all(np.array_equal(a, b) for a, b in zip(read, ref))
    assert times[60:] == ref_times[60:]

    # The thread stops (and closes the file) when it is told to
    handle.stopReadahead()
    readahead.thread.join(5)
    assert not readahead.thread.is_alive()
    assert readahead.ring is None


def test_readahead_only_whole_frames(tmp_path):
    path = str(tmp_path/'test.vid')
    frames = recording(40)
    writeFrames(path, frames[:20] + [frames[20][:SEQLEN//2]], mode='wb')
    handle = openLive(path)
    handle.startReadahead(100)

    # The frames whose end is a frame below the size of the file, as the reader counts them, not the torn tail
    assert waitFor(lambda: handle.readahead.end == 19)
    time.sleep(3*fi.LIVE_READAHEAD_POLL)
    assert handle.readahead.end == 19

    # The rest of the frames, all of them once the file is finished
    writeFrames(path, [frames[20][SEQLEN//2:]] + frames[21:])
    assert waitFor(lambda: handle.readahead.end == 39)
    handle.finishLive()
    assert waitFor(lambda: handle.readahead.end == 40)
    handle.stopReadahead()


def test_readahead_jumps_with_the_reads(tmp_path):
    path = str(tmp_path/'test.vid')
    writeFrames(path, recording(200), mode='wb')
    handle = openLive(path)
    handle.finishLive()
    handle.startReadahead(32, first_frame=10)
    readahead = handle.readahead
    offline = InputTypeUWOVid(path, cr.Config(), chunk_frames=16)

    # The frames held from the first frame on, as far as there is room
    assert waitFor(lambda: readahead.end == 42)
    raw = np.empty((20, SEQLEN//2), dtype=np.uint16)
    assert readahead.take(10, raw) == 20
    assert readahead.start == 30

    # A read after the frames held: the readahead jumps after it, and its frames are those of the file
    assert waitFor(lambda: readahead.end == 62)
    f, _ = handle.loadFrameBlock(100, 10)
    assert readahead.start == 110
    assert waitFor(lambda: readahead.end == 142)
    f, _ = handle.loadFrameBlock(110, 40)
    ref, _ = offline.loadFrameBlock(110, 40)
    assert all(np.array_equal(a, b) for a, b in zip(f, ref))
    assert readahead.frames_taken == 20 + 32
    handle.stopReadahead()


def test_readahead_error_reads_directly(tmp_path, monkeypatch):
    path = str(tmp_path/'test.vid')
    writeFrames(path, recording(100), mode='wb')

    # The thread fails at its first read: it stops, and the reads read the file
    def failingRead(*args):
        raise OSError('test error')

    monkeypatch.setattr(fi, 'readVidPart', failingRead)
    handle = openLive(path)
    handle.startReadahead(50)
    assert waitFor(lambda: not handle.readahead.thread.is_alive())
    assert 'test error' in handle.readahead.error

    f, _ = handle.loadFrameBlock(0, 60)
    ref, _ = InputTypeUWOVid(path, cr.Config(), chunk_frames=16).loadFrameBlock(0, 60)
    assert len(f) == 60
    assert all(np.array_equal(a, b) for a, b in zip(f, ref))
    assert handle.readahead.frames_taken == 0


def test_readahead_only_live(tmp_path):
    path = str(tmp_path/'test.vid')
    writeFrames(path, recording(40), mode='wb')

    # A finished file read as usual is not read ahead
    handle = InputTypeUWOVid(path, cr.Config(), chunk_frames=16)
    handle.startReadahead(50)
    assert handle.readahead is None
