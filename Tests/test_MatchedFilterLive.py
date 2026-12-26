"""
Tests of the live matched filter (RMS.MatchedFilterDetection.LiveMatchedFilterRunner) on synthetic inputs which
grow as they are processed: every block of frames is searched once, no frame is read before it is written, the
objects are found as in the whole input, the rows of a track which crosses the end of a piece are published by the
pieces in turn with one identity, and a track with a short head before the end of a piece is published whole by
the next piece.
"""

import collections

import numpy as np
import pytest

import RMS.MatchedFilterDetection as mfd
from RMS.Formats.FrameInterface import LiveFrameError
from RMS.MatchedFilterDetection import LiveMatchedFilterRunner, MatchedFilterDetector

from Tests.test_MatchedFilter import _SynthHandle, config, linearObject, truthError  # noqa: F401


class _GrowingHandle(_SynthHandle):
    """ A synthetic input which is still being written: only its first frames can be read, more as the test
        writes them (see write). """

    live = True
    chunk_frames = 128

    def __init__(self, objects, final_frames, **kwargs):
        """ An input of the given objects which will have final_frames frames, none written yet, with the number of
            reads of every frame. """

        super(_GrowingHandle, self).__init__(objects, total_frames=0, **kwargs)
        self.final_frames = final_frames
        self.total_fr_chunks = 1
        self.reads = collections.Counter()

    def write(self, n):
        """ n frames are written. """

        self.total_frames = min(n, self.final_frames)

    def availableFrames(self):
        """ The frames written so far. """
        return self.total_frames

    def finishLive(self):
        """ The input is written whole. """
        self.total_frames = self.final_frames

    def loadFrame(self, avepixel=False):
        """ The current frame, counted; an error if it is not written yet. """

        # A frame which is not written yet can't be read
        if not (0 <= self.current_frame < self.total_frames):
            raise LiveFrameError('frame {:d} not written yet'.format(self.current_frame))
        self.reads[self.current_frame] += 1

        return super(_GrowingHandle, self).loadFrame(avepixel)


@pytest.fixture
def noStars(monkeypatch):
    """ No star extraction (the synthetic frames are searched without the stars), in the runner (not by the
        workers of the star extraction). """

    monkeypatch.setattr(mfd, 'LIVE_STAR_WORKERS', 0)
    monkeypatch.setattr(mfd, 'extractStarsFrameInterface', lambda *args, **kwargs: [])
    monkeypatch.setattr(mfd, 'chunkFirstFrames', lambda *args, **kwargs: [])


def runLive(handle, config, step=128, piece_frames=1024, platepar=None):
    """ Process a growing input as its frames are written in steps, publishing every piece which can be
        published, then finish it.

    Arguments:
        handle: [_GrowingHandle] The input.
        config: [Config] Configuration.

    Keyword arguments:
        step: [int] Frames written at a time. 128 by default.
        piece_frames: [int] Frames of a piece. 1024 by default.
        platepar: [Platepar] Platepar of the camera. None by default.

    Return:
        (runner, pieces): The runner and the published pieces.
    """

    # The runner of the input, searched without stars
    if platepar is None:
        config.ff_min_stars = 0
    runner = LiveMatchedFilterRunner(handle, config, piece_frames=piece_frames, track_prefix='T', platepar=platepar)

    # The frames written step by step, every piece published as soon as it can be, and the last pieces at the end
    pieces = []
    for n in range(step, handle.final_frames + step, step):
        handle.write(n)
        runner.addFrames(n)
        while True:
            piece = runner.publish()
            if piece is None:
                break
            pieces.append(piece)
    pieces += runner.finish()

    return runner, pieces


def tracksOf(pieces):
    """ The rows of every track over the pieces, with the pieces which published them. """

    tracks = collections.defaultdict(list)
    for piece in pieces:
        for det, link in zip(piece.detections, piece.links):
            tracks[link['track']].append((piece, det[2], link))

    return tracks


def test_pieces_link_tracks_across_their_ends(config, noStars, monkeypatch):

    # A track across the end of the first piece, one within it, and one later
    across = linearObject(4.0, 20, 30, 0.08, 0.05, 600, 1500)
    inside = linearObject(4.0, 90, 100, -0.1, 0.0, 100, 600)
    late = linearObject(4.0, 30, 100, 0.05, -0.08, 1700, 2400)
    handle = _GrowingHandle([across, inside, late], 2560)

    # Every block is searched once
    searched = collections.Counter()
    search = MatchedFilterDetector.searchBlockAt

    def countSearch(self, k):
        """ The search of a block, counted. """
        searched[self.block_starts[k]] += 1
        return search(self, k)

    monkeypatch.setattr(MatchedFilterDetector, 'searchBlockAt', countSearch)
    runner, pieces = runLive(handle, config)
    assert sorted(searched) == list(range(0, 2560, 256))
    assert set(searched.values()) == {1}

    # The pieces follow each other over the whole input
    assert [p.first_frame for p in pieces] == [0, 1024, 2048]
    assert [p.end_frame for p in pieces] == [1024, 2048, 2560]

    # Every object is one track, measured near its true positions, its rows in order and every frame once
    tracks = tracksOf(pieces)
    assert len(tracks) == 3
    for obj in (across, inside, late):
        found = [t for t, parts in tracks.items()
                 if np.median(truthError(np.vstack([c for _, c, _ in parts]), obj)) < 1.0]
        assert len(found) == 1
        rows = np.vstack([c for _, c, _ in tracks[found[0]]])
        assert np.all(np.diff(rows[:, 0]) > 0)
        assert rows[-1, 0] - rows[0, 0] > 0.7*(obj['f1'] - obj['f0'])

    # The track across the end of the first piece: published by both pieces with the identity of the first one,
    #   each with its own rows
    parts = [parts for parts in tracks.values() if len(parts) == 2][0]
    (p0, c0, l0), (p1, c1, l1) = parts
    assert (p0.index, p1.index) == (0, 1)
    assert l0['track'] == l1['track'] == 'T:0:{:d}'.format(int(l0['track'].split(':')[-1]))
    assert l0['continues'] and (not l0['continued']) and l1['continued'] and (not l1['continues'])
    assert c0[-1, 0] < 1024 <= c1[0, 0]

    # The pieces have the same objects as the whole input searched at once
    whole = _SynthHandle([across, inside, late], total_frames=2560)
    offline = mfd.outputRows(MatchedFilterDetector(whole, config).run(), config.mf_per_frame_rows)
    assert len(offline) == 3


def test_short_head_published_by_the_next_piece(config, noStars):

    # An object which appears shortly before the end of the first piece
    obj = linearObject(5.0, 20, 40, 0.1, 0.05, 1020, 1700)
    handle = _GrowingHandle([obj], 2304)
    runner, pieces = runLive(handle, config)

    # The first piece leaves it to the second one, which publishes it whole as a new track
    tracks = tracksOf(pieces)
    assert len(tracks) == 1
    parts = list(tracks.values())[0]
    assert [p.index for p, _, _ in parts] == [1]
    piece, rows, link = parts[0]
    assert rows[0, 0] < 1024 and (not link['continued'])
    assert link['track'] == 'T:1:1'
    assert pieces[0].summary['deferred'] == 1


@pytest.mark.parametrize('step', [96, 3072])
def test_frames_read_once_and_only_when_written(config, noStars, step):

    # The frames are read once each (a rolling segment in memory), never before they are written (a frame which is
    #   not written is an error, see _GrowingHandle), also when much more is written than a piece (the frames are
    #   read as the pieces are published)
    obj = linearObject(4.0, 20, 30, 0.08, 0.05, 300, 1200)
    handle = _GrowingHandle([obj], 3072)
    runner, pieces = runLive(handle, config, step=step)
    assert sorted(handle.reads) == list(range(3072))
    assert max(handle.reads.values()) == 1
    assert runner.buffer.frames_outside == 0

    # The pieces follow each other over the whole input, and the object is found
    assert [p.first_frame for p in pieces] == [0, 1024, 2048]
    assert [p.end_frame for p in pieces] == [1024, 2048, 3072]
    tracks = tracksOf(pieces)
    assert len(tracks) == 1
    rows = np.vstack([c for _, c, _ in list(tracks.values())[0]])
    assert np.median(truthError(rows, obj)) < 1.0

    # Nothing is published before its frames and the frames after it are searched
    assert runner.publish() is None


def test_resume_with_running_state_as_uninterrupted(config, noStars):
    """ A processing resumed after a published piece with the running state of the runner (see runnerState, kept
        through pickle as by the monitor) publishes the next pieces as the processing which didn't stop: the same
        tracks with the same identities and rows. """

    import pickle

    # Objects across the cuts after the first and the second piece, and one in the third piece
    objects = [linearObject(4.0, 20, 30, 0.08, 0.05, 600, 2300), linearObject(4.0, 90, 100, -0.1, 0.0, 1900, 2600),
               linearObject(4.0, 30, 100, 0.05, -0.08, 2200, 2900)]
    _, whole = runLive(_GrowingHandle(objects, 3072), config)

    # The same input processed until the first piece is published, its state saved, then resumed
    handle = _GrowingHandle(objects, 3072)
    config.ff_min_stars = 0
    runner = LiveMatchedFilterRunner(handle, config, piece_frames=1024, track_prefix='T')
    first = []
    for n in range(128, 3072 + 128, 128):
        handle.write(n)
        runner.addFrames(n)
        piece = runner.publish()
        if piece is not None:
            first.append(piece)
            break
    state = pickle.loads(pickle.dumps(runner.runnerState()))
    assert state['next_frame'] == 1024

    # The same input written again from the beginning, the runner resumed with the state after the first piece (all
    #   blocks of its window read and searched again)
    resumed_handle = _GrowingHandle(objects, 3072)
    resumed = LiveMatchedFilterRunner(resumed_handle, config, piece_frames=1024, track_prefix='T', start_frame=1024,
                                      resume=state)
    assert (resumed.first_block == 0) and (resumed.origin == 0) and (resumed.resume_searched == state['searched'])
    # The next pieces as the frames are written
    pieces = []
    for n in range(128, 3072 + 128, 128):
        resumed_handle.write(n)
        resumed.addFrames(n)
        while True:
            piece = resumed.publish()
            if piece is None:
                break
            pieces.append(piece)
    pieces += resumed.finish()

    # The pieces after the first one: the same tracks, identities and rows
    assert [p.first_frame for p in pieces] == [p.first_frame for p in whole[1:]]
    for a, b in zip(pieces, whole[1:]):
        assert [link['track'] for link in a.links] == [link['track'] for link in b.links]
        for da, db in zip(a.detections, b.detections):
            assert np.array_equal(da[2][:, 0], db[2][:, 0])
            assert np.max(np.abs(da[2][:, 1:3] - db[2][:, 1:3])) < 0.02


def test_input_shorter_than_a_block(config, noStars):
    """ An input which ends before a whole block of the search (192 frames) is searched at its end as one shorter
        block, as the whole input searched at once, and its object is published. """

    obj = linearObject(5.0, 20, 30, 0.2, 0.1, 10, 180)
    runner, pieces = runLive(_GrowingHandle([obj], 192), config, step=64)

    # One piece with the object, as the input searched at once
    whole = _SynthHandle([obj], total_frames=192)
    offline = mfd.outputRows(MatchedFilterDetector(whole, config).run(), config.mf_per_frame_rows)
    assert len(offline) == 1
    assert [(p.first_frame, p.end_frame) for p in pieces] == [(0, 192)]
    assert len(pieces[0].detections) == 1
    assert np.median(truthError(pieces[0].detections[0][2], obj)) < 1.0


def test_short_piece_has_the_stars_of_its_chunk(config, monkeypatch):
    """ A piece in which no whole chunk of the star extraction begins (a short piece at the end of an input which
        grew after its end, here frames 1400 - 1450 with chunks of 128 frames) gets the stars of the chunk it is in,
        for its calibration, as a longer piece has the stars of its chunks. """

    # A star list of every whole chunk, named by its first frame
    def stars(img_handle, config, chunk_frames=128, chunk_range=(0, 0), **kwargs):
        """ One star in every chunk. """
        return [['FF_XX0001_20261207_000000_000_{:07d}.fits'.format(k*chunk_frames), np.ones((1, 8))]
                for k in range(*chunk_range)]

    def firsts(star_list, img_handle, frame_range=None):
        """ The first frames of the chunks, from their names. """
        return [int(entry[0].split('_')[-1].split('.')[0]) for entry in star_list]

    monkeypatch.setattr(mfd, 'LIVE_STAR_WORKERS', 0)
    monkeypatch.setattr(mfd, 'extractStarsFrameInterface', stars)
    monkeypatch.setattr(mfd, 'chunkFirstFrames', firsts)

    # The input resumed at frame 1400, which ends at 1450
    config.ff_min_stars = 0
    handle = _GrowingHandle([linearObject(4.0, 20, 30, 0.08, 0.05, 900, 1440)], 1450)
    handle.write(1450)
    runner = LiveMatchedFilterRunner(handle, config, piece_frames=1024, track_prefix='T', start_frame=1400)
    runner.addFrames(1450)
    pieces = runner.finish()
    assert [(p.first_frame, p.end_frame) for p in pieces] == [(1400, 1450)]
    assert [int(entry[0].split('_')[-1].split('.')[0]) for entry in pieces[0].star_list] == [1280]


def test_aperture_correction_stars_at_their_frames_after_a_gap(config, monkeypatch):
    """ After a gap in the recording the chunks of the stars are not where their time and the frame rate put them:
        the aperture correction of a piece takes the stars of the chunks at their frames (as the input searched
        with a gap, see chunkFirstFrames), so the stars after the gap are in the window of the piece. """

    from RMS.Formats.FFfile import constructFFName, filenameToDatetime
    from Tests.test_MatchedFilter import _GapHandle

    # An input processed live, with a gap in its recording
    class _GrowingGapHandle(_GapHandle):
        """ A growing input with a gap in the recording after frame 600 (2000 frames missing). """

        live = True
        chunk_frames = 128

        def __init__(self, objects, final_frames):
            """ The input, all of its frames written. """

            # The frames with the gap, and their chunks
            super(_GrowingGapHandle, self).__init__(objects, 600, 2000, total_frames=final_frames)
            self.final_frames = final_frames
            self.total_frames = final_frames
            self.total_fr_chunks = final_frames//128

        def availableFrames(self):
            """ All frames are written. """
            return self.total_frames

    # One star in every chunk, named by the time of its first frame
    def stars(img_handle, config, chunk_frames=128, chunk_range=(0, 0), **kwargs):
        """ The stars of the chunks, named by their times. """
        return [[constructFFName('XX0001', img_handle.currentFrameTime(frame_no=k*chunk_frames, dt_obj=True)),
                 np.ones((1, 8))] for k in range(*chunk_range)]

    monkeypatch.setattr(mfd, 'LIVE_STAR_WORKERS', 0)
    monkeypatch.setattr(mfd, 'extractStarsFrameInterface', stars)

    # The frames of the stars which the aperture correction of every piece is given
    calls = []
    correction = MatchedFilterDetector.apertureCorrection

    def recorded(self, star_list, first_frames=None):
        """ The aperture correction, with its arguments recorded. """
        calls.append((self.frame_first, self.frame_end, first_frames))
        return correction(self, star_list, first_frames=first_frames)

    monkeypatch.setattr(MatchedFilterDetector, 'apertureCorrection', recorded)

    # An object after the gap (frames 700 - 1500, moving with the time), processed live
    config.ff_min_stars = 0
    handle = _GrowingGapHandle([linearObject(5.0, -120, -70, 0.08, 0.05, 700, 1500)], 2048)
    runner = LiveMatchedFilterRunner(handle, config, piece_frames=1024, track_prefix='T')
    runner.addFrames(2048)
    pieces = [p for p in [runner.publish()] if p is not None] + runner.finish()
    assert any(p.detections for p in pieces)

    # The stars at the frames of their chunks, also after the gap, where their time and the frame rate would put
    #   them 2000 frames later, outside of the window of the piece
    assert calls
    for first, end, first_frames in calls:
        assert first_frames == runner.star_firsts[:len(first_frames)]
        after = [k*128 for k in range(len(runner.star_list)) if first <= k*128 < end and k*128 > 600]
        assert all(f in first_frames for f in after)
    begin = handle.beginning_datetime
    t = (filenameToDatetime(runner.star_list[10][0]) - begin).total_seconds()
    assert round(t*handle.fps) == 10*128 + 2000
