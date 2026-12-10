"""
Tests of the two speed-ups of the processing of a growing .vid file (live): the frames read ahead of the reader in
a background thread (LiveReadahead, which the reads take from memory, with frames and times those of the file read
as usual, only frames written whole, a jump when the reads go elsewhere, the reads of the file itself after an
error of the thread, and memory which forked processes don't get), and the stars of the chunks of the frames in memory extracted by worker processes
(ChunkStarsPool, with the stars, their order, the names of the chunks and the calls of the chunk callback those of
the extraction of one chunk after the other, the chunks extracted by the caller at once when a worker dies at work or
idle or gives an error, and after one wait when a worker hangs, a pool which always closes at once, and workers which
end with the pool and when the process which started them is gone).
"""

import multiprocessing
import os
import signal
import threading
import time

import numpy as np
import pytest

import RMS.ConfigReader as cr
import RMS.ExtractStars as es
import RMS.Formats.FrameInterface as fi
from RMS.ExtractStars import ChunkStarsPool, extractStarsImgHandle
from RMS.Formats.FrameBuffer import SegmentBuffer
from RMS.Formats.FrameInterface import InputTypeUWOVid

from Tests.test_VidLive import SEQLEN, WIDTH, HEIGHT, SlowWriter, openLive, recording, writeFrames
from Tests.test_VidTimeRepair import regular


def waitFor(condition, timeout=10.0):
    """ Wait until the condition is true or the time is up, and return it. """

    t0 = time.time()
    while (not condition()) and (time.time() - t0 < timeout):
        time.sleep(0.02)

    return condition()


def gone(pid):
    """ Whether a process is gone (or a zombie, ended but not reaped yet). """

    try:
        with open('/proc/{:d}/stat'.format(pid)) as f:
            return f.read().split(')')[-1].split()[0] == 'Z'
    except OSError:
        return True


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


def _mapped(address, queue):
    """ Whether an address is mapped in this process (from /proc/self/maps), given to the queue. """

    mapped = False
    with open('/proc/self/maps') as f:
        for line in f:
            lo, hi = [int(x, 16) for x in line.split()[0].split('-')]
            mapped = mapped or (lo <= address < hi)
    queue.put(mapped)


@pytest.mark.skipif(not os.path.exists('/proc/self/maps'), reason='needs /proc')
def test_readahead_memory_not_forked(tmp_path):
    path = str(tmp_path/'test.vid')
    writeFrames(path, recording(100), mode='wb')
    handle = openLive(path)
    handle.startReadahead(50)
    assert waitFor(lambda: handle.readahead.end > 0)

    # The frames read ahead are in memory which a forked process (e.g. a worker of the star extraction) doesn't
    #   get, so it never keeps a copy of the pages which the thread writes again
    address = handle.readahead.ring.ctypes.data
    ctx = multiprocessing.get_context('fork')
    queue = ctx.Queue()
    _mapped(address, queue)
    assert queue.get(timeout=10)
    proc = ctx.Process(target=_mapped, args=(address, queue))
    proc.start()
    assert not queue.get(timeout=30)
    proc.join(10)
    handle.stopReadahead()


def test_readahead_only_live(tmp_path):
    path = str(tmp_path/'test.vid')
    writeFrames(path, recording(40), mode='wb')

    # A finished file read as usual is not read ahead
    handle = InputTypeUWOVid(path, cr.Config(), chunk_frames=16)
    handle.startReadahead(50)
    assert handle.readahead is None


### The workers of the star extraction ###

def starFrameBytes(k, t, counter, stars, rng):
    """ One frame of the vid format with Gaussian stars on a noisy background.

    Arguments:
        k: [int] Index of the frame.
        t: [float] Timestamp (Unix s).
        counter: [int] Frame counter.
        stars: [ndarray] Rows of (x, y, amplitude).
        rng: [np.random.Generator] Noise.

    Return:
        [bytes] The frame.
    """

    # The image: background, noise and the stars (moving slowly)
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH]
    img = 1000.0 + rng.normal(0, 5, (HEIGHT, WIDTH))
    for x, y, amp in stars:
        img += amp*np.exp(-((xx - x - 0.01*k)**2 + (yy - y)**2)/(2*1.3**2))
    data = bytearray(np.clip(img, 0, 65535).astype(np.uint16).tobytes())

    # The header (as in a recording, see Tests.test_VidLive.frameBytes)
    ts = int(np.floor(t))
    tu = int(round((t - ts)*1e6))
    header = b''.join([
        np.array([0x10000, SEQLEN, 116, 0, counter], dtype=np.uint32).tobytes(),
        np.array([ts, tu], dtype=np.int32).tobytes(),
        np.array([1, WIDTH, HEIGHT, 16], dtype=np.int16).tobytes(),
        np.array([0, 0, 0, 0], dtype=np.uint16).tobytes(),
        np.array([30000, 0], dtype=np.uint32).tobytes(),
        bytes(64)])
    data[:len(header)] = header

    return bytes(data)


@pytest.fixture
def starVid(tmp_path):
    """ A .vid file of 6 chunks of 32 frames with stars (the third chunk too bright), its configuration and a mask
        of a corner. """

    rng = np.random.default_rng(1)
    n = 6*32
    times, counters = regular(n)
    stars = np.column_stack([rng.uniform(15, WIDTH - 15, 25), rng.uniform(15, HEIGHT - 15, 25),
                             rng.uniform(300, 3000, 25)])
    frames = [starFrameBytes(k, times[k], counters[k], stars, rng) for k in range(n)]

    # The third chunk is brighter than the limit of the median brightness
    for k in range(64, 96):
        img = np.frombuffer(frames[k], dtype=np.uint16).copy()
        img[64:] = 60000
        frames[k] = img.tobytes()
    path = str(tmp_path/'stars.vid')
    writeFrames(path, frames, mode='wb')

    config = cr.Config()
    config.stationID = 'XX0001'
    config.bit_depth = 16
    config.width, config.height = WIDTH, HEIGHT

    return path, config


def test_star_pool_as_one_chunk_after_the_other(starVid):
    path, config = starVid

    # The chunk callback records its calls (the chunk, the images and the time of the chunk), and names the chunks
    def recorder(calls):
        def callback(img_handle, ff):
            first = img_handle.current_frame_chunk*img_handle.chunk_frames
            calls.append((first, ff.nframes, ff.maxpixel.copy(), ff.avepixel.copy(), ff.stdpixel.copy(),
                          img_handle.currentFrameTime(frame_no=first)))
            return 'FF_XX0001_chunk_{:03d}.fits'.format(first) if first != 128 else None
        return callback

    # The frames in memory (a segment from frame 16, so the first chunk is made in the runner), one chunk after the
    #   other and by the workers
    results = []
    for shared in (False, True):
        handle = InputTypeUWOVid(path, config, detection=True, chunk_frames=32, live=True)
        handle.finishLive()
        buffer = SegmentBuffer(handle, 200, shared=shared)
        buffer.load(16, 192)
        calls = []
        if shared:
            pool = ChunkStarsPool(buffer, config, 2)
            pending = pool.submit(0, 6, chunk_callback=recorder(calls))
            position = (buffer.current_frame, buffer.current_frame_chunk)
            star_list = pending.result()
            pool.close()
        else:
            star_list = extractStarsImgHandle(buffer, config=config, chunk_range=(0, 6),
                                              chunk_callback=recorder(calls))
            position = (buffer.current_frame, buffer.current_frame_chunk)
        results.append((star_list, calls, position, (buffer.current_frame, buffer.current_frame_chunk)))

    (serial, serial_calls, serial_position, _), (pooled, pooled_calls, pooled_position, after) = results

    # The same stars of the same chunks, in order, under the same names (from the callback, or from the time of
    #   the chunk), without the chunk which is too bright (scipy's least squares fit doesn't repeat every fit to
    #   the last bit, also in one process, so the stars are compared to 1e-6)
    assert len(serial) == 5
    assert [entry[0] for entry in pooled] == [entry[0] for entry in serial]
    assert serial[3][0].startswith('FF_XX0001_') and ('chunk' not in serial[3][0])
    assert all(len(entry[1]) > 10 for entry in serial)
    for a, b in zip(serial, pooled):
        assert np.allclose(np.array(a[1], dtype=np.float64), np.array(b[1], dtype=np.float64), rtol=1e-6,
                           atol=1e-6)

    # The callback is called for every chunk, in order, with the same images and times
    assert [c[:2] for c in pooled_calls] == [c[:2] for c in serial_calls] == [(32*k, 32) for k in range(6)]
    for a, b in zip(serial_calls, pooled_calls):
        assert all(np.array_equal(x, y) for x, y in zip(a[2:5], b[2:5]))
        assert a[5] == b[5]

    # The segment is left after the chunks, as the extraction one chunk after the other leaves it
    assert pooled_position == serial_position
    assert after == pooled_position


def workerPids(pool):
    """ The PIDs of the workers of a pool. """

    return [w['process'].pid for w in pool.workers]


def within(function, timeout):
    """ Run a function in a thread, and fail if it doesn't end within the time (s), so a test never hangs.

    Return:
        The value of the function (its error is raised again).
    """

    out = {}

    def run():
        try:
            out['value'] = function()
        except BaseException as e:
            out['error'] = e

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(timeout)
    assert not thread.is_alive(), 'did not end within {:.0f} s'.format(timeout)
    if 'error' in out:
        raise out['error']

    return out.get('value')


def closeWithin(pool, timeout):
    """ Close a pool from a thread, and whether it closed within the time. """

    thread = threading.Thread(target=pool.close, daemon=True)
    thread.start()
    thread.join(timeout)

    return not thread.is_alive()


def test_star_pool_workers_end_with_the_pool(starVid):
    path, config = starVid
    handle = InputTypeUWOVid(path, config, detection=True, chunk_frames=32)
    buffer = SegmentBuffer(handle, 200, shared=True)
    buffer.load(0, 192)
    pool = ChunkStarsPool(buffer, config, 2)
    pids = workerPids(pool)
    pool.submit(0, 2).result()

    assert closeWithin(pool, 10)
    assert not pool.failed
    assert all(waitFor(lambda: gone(pid), timeout=5) for pid in pids)


@pytest.fixture
def starsOneByOne(starVid):
    """ The stars of the 6 chunks of the star .vid file, one chunk after the other, with the file and its
        configuration. """

    path, config = starVid
    handle = InputTypeUWOVid(path, config, detection=True, chunk_frames=32)
    buffer = SegmentBuffer(handle, 200)
    buffer.load(0, 192)

    return path, config, extractStarsImgHandle(buffer, config=config, chunk_range=(0, 6))


def assertSameStars(serial, pooled):
    """ The same chunks with the same stars (to 1e-6, see test_star_pool_as_one_chunk_after_the_other). """

    assert [entry[0] for entry in pooled] == [entry[0] for entry in serial]
    for a, b in zip(serial, pooled):
        assert np.allclose(np.array(a[1], dtype=np.float64), np.array(b[1], dtype=np.float64), rtol=1e-6,
                           atol=1e-6)


def sharedPool(path, config):
    """ A pool of 2 workers of the frames of the star .vid file in memory. """

    handle = InputTypeUWOVid(path, config, detection=True, chunk_frames=32)
    buffer = SegmentBuffer(handle, 200, shared=True)
    buffer.load(0, 192)

    return ChunkStarsPool(buffer, config, 2)


_WORK = es._chunkStarsWork


def _workOrDie(index, n):
    """ The work of a worker of the star extraction, which dies at the chunk at frame 32 of the frames in memory. """

    if index == 32:
        os._exit(1)

    return _WORK(index, n)


def _workOrHang(index, n):
    """ The work of a worker of the star extraction, which hangs at the chunk at frame 32 of the frames in memory. """

    if index == 32:
        time.sleep(3600)

    return _WORK(index, n)


def _workOrFail(index, n):
    """ The work of a worker of the star extraction, which gives an error at the chunk at frame 32. """

    if index == 32:
        raise MemoryError('test')

    return _WORK(index, n)


@pytest.mark.parametrize('work', [_workOrDie, _workOrFail])
def test_star_pool_worker_dies_at_work(starsOneByOne, monkeypatch, work):
    path, config, serial = starsOneByOne
    monkeypatch.setattr(es, 'CHUNK_STARS_TIMEOUT', 600.0)

    # A worker dies (or gives an error) at the second chunk: the pool sees it at once (no wait for the timeout),
    #   the chunks which the workers didn't give are extracted by the process which waits for them, with the same
    #   stars, the pool is marked failed and closes at once
    monkeypatch.setattr(es, '_chunkStarsWork', work)
    pool = sharedPool(path, config)
    pooled = within(lambda: pool.submit(0, 6).result(), 60)
    assert pool.failed
    assert closeWithin(pool, 10)
    assertSameStars(serial, pooled)


def test_star_pool_idle_workers_killed(starsOneByOne, monkeypatch):
    path, config, serial = starsOneByOne
    monkeypatch.setattr(es, 'CHUNK_STARS_TIMEOUT', 600.0)

    # The workers are killed while they wait for chunks (e.g. by the system when the memory runs out): the pool
    #   sees it, the chunks are extracted by the caller at once, with the same stars, and the pool closes at once
    pool = sharedPool(path, config)
    within(lambda: pool.submit(0, 1).result(), 60)
    for pid in workerPids(pool):
        os.kill(pid, signal.SIGKILL)
    assert waitFor(lambda: pool.failed, timeout=10)
    pooled = within(lambda: pool.submit(0, 6).result(), 60)
    assert closeWithin(pool, 10)
    assertSameStars(serial, pooled)

    # One idle worker killed, the other alive: the same
    pool = sharedPool(path, config)
    within(lambda: pool.submit(0, 1).result(), 60)
    os.kill(workerPids(pool)[0], signal.SIGKILL)
    assert waitFor(lambda: pool.failed, timeout=10)
    pooled = within(lambda: pool.submit(0, 6).result(), 60)
    assert closeWithin(pool, 10)
    assertSameStars(serial, pooled)


def test_star_pool_worker_hangs(starsOneByOne, monkeypatch):
    path, config, serial = starsOneByOne
    monkeypatch.setattr(es, 'CHUNK_STARS_TIMEOUT', 3.0)

    # A worker hangs at the second chunk: after one wait for all chunks the rest are extracted by the caller, with
    #   the same stars, and the pool (with the hanging worker) closes at once
    monkeypatch.setattr(es, '_chunkStarsWork', _workOrHang)
    pool = sharedPool(path, config)
    pids = workerPids(pool)
    pooled = within(lambda: pool.submit(0, 6).result(), 3.0 + 30)
    assert pool.failed
    assert closeWithin(pool, 10)
    assert all(waitFor(lambda: gone(pid), timeout=5) for pid in pids)
    assertSameStars(serial, pooled)


def _startPoolAndDie(path, config, queue):
    """ A process which starts the workers of the star extraction, gives their PIDs and is killed. """

    handle = InputTypeUWOVid(path, config, detection=True, chunk_frames=32)
    buffer = SegmentBuffer(handle, 200, shared=True)
    buffer.load(0, 64)
    pool = ChunkStarsPool(buffer, config, 2)
    queue.put(workerPids(pool))
    time.sleep(0.5)
    os.kill(os.getpid(), signal.SIGKILL)


def test_star_pool_workers_end_with_their_parent(starVid, monkeypatch):
    path, config = starVid
    monkeypatch.setattr(es, 'CHUNK_STARS_PARENT_CHECK', 0.2)

    # The workers of a process which is killed end soon after it
    queue = multiprocessing.get_context('fork').Queue()
    proc = multiprocessing.get_context('fork').Process(target=_startPoolAndDie, args=(path, config, queue))
    proc.start()
    pids = queue.get(timeout=60)
    proc.join(10)
    assert proc.exitcode == -signal.SIGKILL
    assert all(waitFor(lambda: gone(pid), timeout=10) for pid in pids)


def test_star_pool_needs_fork(monkeypatch):

    # Another start method (the workers would not share the frames in memory): no pool
    monkeypatch.setattr(multiprocessing, 'get_start_method', lambda allow_none=False: 'forkserver')
    assert not ChunkStarsPool.available()
