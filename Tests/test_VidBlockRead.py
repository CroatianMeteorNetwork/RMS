"""
Tests of the reading of many consecutive .vid frames at once (RMS.Formats.Vid.readFrames, and
InputTypeUWOVid.loadFrameBlock used by the segments of the matched filter): the frames, their headers and their
times are exactly those of the reading one frame at a time, also with a corrected seconds field, at the end of a
file with a partial frame, and in a segment of the input held in memory.
"""

import numpy as np
import pytest

import RMS.ConfigReader as cr
from RMS.Formats import Vid
from RMS.Formats.FrameBuffer import SegmentBuffer
from RMS.Formats.FrameInterface import InputTypeUWOVid

from Tests.test_VidTimeRepair import regular, writeVid


WIDTH, HEIGHT = 32, 16
SEQLEN = WIDTH*HEIGHT*2


def writeTestVid(path, n=100, partial=0):
    """ A vid file of n frames with distinct pixels and a seconds field off in a few frames, then partial bytes of
        a frame which was not written whole.

    Arguments:
        path: [Path] Path of the file.

    Keyword arguments:
        n: [int] Number of frames. 100 by default.
        partial: [int] Bytes of the partial frame at the end. 0 by default.
    """

    # The frames with the seconds field off by one in a few of them
    times, counters = regular(n)
    times[[3, 40, 41]] -= 1.0
    writeVid(str(path), times, counters, width=WIDTH, height=HEIGHT)

    # Distinct pixels after the header of every frame, so that a frame read from the wrong place is noticed
    with open(str(path), 'r+b') as f:
        for k in range(n):
            f.seek(k*SEQLEN + 128)
            f.write((np.arange((SEQLEN - 128)//2) + 7*k).astype(np.uint16).tobytes())
    if partial:
        with open(str(path), 'ab') as f:
            f.write(bytes(partial))


def referenceFrames(path, n):
    """ The frames and the headers of the vid file read one frame at a time. """

    # Every frame and its header as readFrame gives them
    frames, headers = [], []
    st = Vid.VidStruct()
    with open(str(path), 'rb') as f:
        for _ in range(n):
            frames.append(Vid.readFrame(st, f).copy())
            headers.append({k: v for k, v in vars(st).items() if k not in ('frames', 'img_data')})

    return frames, headers


@pytest.mark.parametrize("first, n_frames, parallel", [(0, 64, 8), (40, 64, 8), (90, 20, 8), (95, 3, 8),
                                                       (99, 5, 3), (100, 4, 2), (10, 1, 8), (0, 100, 1)])
def test_frames_as_read_one_at_a_time(tmp_path, first, n_frames, parallel):
    # A file which ends with a partial frame, read in blocks from the given frame
    path = tmp_path/'test.vid'
    writeTestVid(path, partial=SEQLEN//3)
    ref_frames, ref_headers = referenceFrames(path, 100)

    with open(str(path), 'rb') as f:
        f.seek(first*SEQLEN)
        headers, frames = Vid.readFrames(f, SEQLEN, n_frames, parallel=parallel)
        position = f.tell()

    # Only whole frames, and the file is left after them
    expected = max(0, min(n_frames, 100 - first))
    assert len(frames) == expected
    assert position == (first + expected)*SEQLEN

    # The frames and the headers as read one at a time
    for k in range(expected):
        st = Vid.VidStruct()
        Vid.setHeader(st, headers[k])
        assert frames[k].dtype == ref_frames[first + k].dtype
        assert np.array_equal(frames[k], ref_frames[first + k])
        assert all(getattr(st, name) == value for name, value in ref_headers[first + k].items())


def test_block_times_as_one_at_a_time(tmp_path):
    # A file with frames whose seconds field is off
    path = tmp_path/'test.vid'
    writeTestVid(path)

    # The frames and times one at a time
    single = InputTypeUWOVid(str(path), cr.Config(), chunk_frames=16)
    ref = []
    for i in range(100):
        single.setFrame(i)
        ref.append((single.loadFrame().copy(), single.currentFrameTime(frame_no=i, dt_obj=True)))

    # The same in blocks, with the seconds field corrected in the same frames
    block = InputTypeUWOVid(str(path), cr.Config(), chunk_frames=16)
    frames, times = [], []
    for first in range(0, 100, 30):
        f, t = block.loadFrameBlock(first, 30)
        frames += f
        times += t

    # The same frames and times, and the same frames corrected
    assert len(frames) == 100
    assert all(np.array_equal(a, b[0]) for a, b in zip(frames, ref))
    assert times == [b[1] for b in ref]
    assert block.vid_repaired_frames == single.vid_repaired_frames
    assert len(block.vid_repaired_frames) == 3
    assert all(block.currentFrameTime(frame_no=i, dt_obj=True) == ref[i][1] for i in range(100))


def test_segment_as_one_at_a_time(tmp_path, monkeypatch):
    # The segments of a file are the same read in blocks or one frame at a time
    path = tmp_path/'test.vid'
    writeTestVid(path)

    def segment(blocks):
        """ Two overlapping segments read in blocks of frames, or one frame at a time. """

        # The segments in memory, the second one keeping the frames it shares with the first one
        handle = InputTypeUWOVid(str(path), cr.Config(), chunk_frames=16)
        if not blocks:
            monkeypatch.setattr(handle, 'loadFrameBlock', None, raising=False)
        buffer = SegmentBuffer(handle, 60)
        buffer.load(0, 60)
        first = (buffer.frames[:60].copy(), list(buffer.times))
        buffer.load(30, 90)
        return first, (buffer.frames[:60].copy(), list(buffer.times))

    for (frames_a, times_a), (frames_b, times_b) in zip(segment(True), segment(False)):
        assert np.array_equal(frames_a, frames_b)
        assert times_a == times_b


@pytest.mark.parametrize("fail_at", [0, 3, 15])
def test_chunk_size_after_failed_read(tmp_path, monkeypatch, fail_at):
    path = tmp_path/'test.vid'
    writeTestVid(path)
    handle = InputTypeUWOVid(str(path), cr.Config(), chunk_frames=16)

    # A frame which can't be read ends the chunk: its size is the number of frames read before it
    read = handle.readNextFrame
    calls = []

    def failing(metadata_only=False):
        """ The read of a frame, which fails after fail_at frames. """

        # Counted, and nothing read after fail_at frames
        calls.append(1)
        if len(calls) > fail_at:
            return None
        return read(metadata_only=metadata_only)

    monkeypatch.setattr(handle, 'readNextFrame', failing)
    handle.loadChunk(first_frame=32)
    assert handle.current_fr_chunk_size == fail_at
    assert len(handle.frame_chunk_unix_times) == fail_at
