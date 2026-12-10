"""
Tests of the live processing of the monitor (RMS.MonitorProcessFrameInterface, monitor_live): a file which is still
being recorded is followed by a live worker and published in pieces, each in its own results directory with the
recalibrated platepars written last, every piece once (also after a restart or when the file grows again after its
end); the monitor continues the files whose live processing stopped, and doesn't take the results of the pieces
for files; the night report joins the pieces of a track into one detection.
"""

import json
import os
import re
import time

import numpy as np
import pytest

import RMS.ConfigReader as cr
import RMS.MonitorProcessFrameInterface as mpfi
from RMS.Formats import FTPdetectinfo
from RMS.Formats.FFfile import constructFFName, filenameToDatetime
from RMS.MonitorNightReport import joinLinkedTracks, pieceLinks, readDoneFlag

from Tests.test_MonitorNightReport import TEMPLATE_PLATEPAR
from Tests.test_VidLive import SlowWriter, recording, writeFrames


def liveConfig(tmp_path, end_wait=1.0, piece_frames=1024):
    """ A config file for live processing (from the config template).

    Arguments:
        tmp_path: [Path] Directory of the config file.

    Keyword arguments:
        end_wait: [float] monitor_live_end_wait (s). 1 by default.
        piece_frames: [int] monitor_live_piece_frames. 1024 by default.

    Return:
        [str] Path of the config file.
    """

    # The template with the options of the live processing, on the CPU
    with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), '.config')) as f:
        text = f.read()

    values = {'monitor_live': 'true', 'monitor_live_end_wait': str(end_wait),
              'monitor_live_piece_frames': str(piece_frames), 'mf_enable': 'true', 'mf_replace_detection': 'true',
              'mf_gpu': 'off', 'monitor_save_images': 'false', 'monitor_auto_calibration': 'false'}
    for key, value in values.items():
        text = re.sub(r'^' + key + r':.*$', '{}: {}'.format(key, value), text, flags=re.M)

    path = str(tmp_path/'live.config')
    with open(path, 'w') as f:
        f.write(text)

    return path


def test_live_capable():

    config = cr.Config()
    config.monitor_live = config.mf_enable = config.mf_replace_detection = True
    assert mpfi.liveCapable(config, 'vid')
    assert mpfi.liveCapable(config, 'VID')

    # Only .vid files, and only with the matched filter replacing the normal detection
    assert not mpfi.liveCapable(config, 'mkv')
    config.mf_replace_detection = False
    assert not mpfi.liveCapable(config, 'vid')

    # Off by default
    assert not mpfi.liveCapable(cr.Config(), 'vid')


def test_live_files(tmp_path):
    # The output directory, with live processing on
    output_dir = str(tmp_path/'out')
    config = cr.Config()
    config.monitor_live = config.mf_enable = config.mf_replace_detection = True

    def resultsDir(uid, state, done=False):
        """ The results directory of a file processed live, with its state (and its done flag). """

        # The directory of the file as the monitor names it, with the state written by its worker
        path = os.path.join(output_dir, '2026', '202612', '20261207', uid)
        os.makedirs(path, exist_ok=True)
        with open(os.path.join(path, mpfi.LIVE_STATE_NAME), 'w') as f:
            json.dump(state, f)
        if done:
            with open(os.path.join(path, 'done.flag'), 'w') as f:
                json.dump({'night': 'n'}, f)
        return path

    # A file whose live processing stopped, and one which ended, noted as at the start of the monitor
    stopped = resultsDir('a', {'finished': False, 'pieces': []})
    ended = resultsDir('b', {'finished': True, 'size_bytes': 100}, done=True)
    live = mpfi.LiveFiles(output_dir, config, 'vid')
    for path in (stopped, ended):
        live.note(path, os.listdir(path))
    live.note(str(tmp_path), [])

    # A file whose live processing stopped is continued whatever its size, a file which ended only if it grew
    input_b = str(tmp_path/'b.vid')
    with open(input_b, 'wb') as f:
        f.write(bytes(100))
    assert live.continues('a', str(tmp_path/'a.vid'))
    assert not live.continues('b', input_b)
    with open(input_b, 'ab') as f:
        f.write(bytes(10))
    assert live.continues('b', input_b)
    assert not live.continues('c', input_b)

    # After its worker, the state of a file is read again
    resultsDir('a', {'finished': True, 'size_bytes': 5}, done=True)
    live.finished('a')
    assert 'a' not in live.unfinished and (live.ended['a'] == 5)

    # Nothing is continued without live processing
    assert not mpfi.LiveFiles(output_dir, cr.Config(), 'vid').continues('a', str(tmp_path/'a.vid'))


def test_live_busy(tmp_path):
    old, new = str(tmp_path/'old.vid'), str(tmp_path/'new.vid')
    for path, mtime in ((old, 1000.0), (new, 2000.0)):
        with open(path, 'wb') as f:
            f.write(b'x')
        os.utime(path, (mtime, mtime))

    # A newer file gets a live worker while the older one ends, not the other way round
    assert not mpfi.liveBusy(new, [old])
    assert mpfi.liveBusy(old, [new])
    assert mpfi.liveBusy(new, [new])
    assert not mpfi.liveBusy(new, [])


def test_piece_results():

    # The results of a piece are not those of a file
    assert mpfi.isPieceResults(['done.flag', mpfi.PIECE_DONE_NAME])
    assert not mpfi.isPieceResults(['done.flag', 'FTPdetectinfo_XX0001_20261207_010203_000000.txt'])


class _Buffer(object):
    """ The frames of an input for the results of a piece: their times and the frame rate. """

    input_type = 'vid'
    fps = 32.0
    beginning_datetime = filenameToDatetime('FF_XX0001_20261207_010203_000_0000000.fits')
    vid_time_model = None

    def currentFrameTime(self, frame_no=None, dt_obj=False):
        """ The time of a frame, at the frame rate from the beginning. """
        import datetime
        return self.beginning_datetime + datetime.timedelta(seconds=frame_no/self.fps)


class _Runner(object):
    """ A runner whose pieces are given (see LivePublisher). """

    def __init__(self):
        """ No piece published yet. """
        self.buffer = self.img_handle = _Buffer()
        self.frames_end = 0
        self.published = 0
        self.n_pieces = 0

    def runnerState(self):
        """ The running state of the runner (see LiveMatchedFilterRunner.runnerState). """
        return {'runner_version': 1, 'next_frame': self.published}

    def resumeState(self):
        """ The state of the runner (see LiveMatchedFilterRunner.resumeState). """
        return {'next_frame': self.published, 'n_pieces': self.n_pieces, 'open_tracks': [], 'last_window': []}


def piece(index, first, end, tracks):
    """ A piece with a detection of every given track (its rows over the frames of the piece).

    Arguments:
        index: [int] Index of the piece.
        first, end: [int] First frame and end of the piece.
        tracks: [list] Track identities of its detections.

    Return:
        [LivePiece] The piece.
    """

    from RMS.MatchedFilterDetection import LivePiece

    # A detection along a line over the piece for every track, linked to it
    detections, links = [], []
    for track in tracks:
        frames = np.arange(first, end, 8, dtype=np.float64)
        rows = np.column_stack([frames, 100 + 0.1*frames, 200 + 0.05*frames, np.full(len(frames), 500.0),
                                np.full(len(frames), 10.0), np.full(len(frames), 8.0), np.zeros(len(frames))])
        detections.append([1.0, 2.0, rows])
        links.append({'track': track, 'continued': first > 0, 'continues': True})

    return LivePiece(index, first, end, detections, links, [], {'piece': index, 'searched': True,
                                                                 'timing_s': {'total': 1.0}})


def test_publisher(tmp_path, monkeypatch):
    # The results directory of a file, its config and its platepar
    output_dir = str(tmp_path/'out')
    results_dir = os.path.join(output_dir, '2026', '202612', '20261207', 'dump_01')
    os.makedirs(results_dir)
    config_path = liveConfig(tmp_path)
    config = cr.parse(config_path)
    config.stationID = 'XX0001'
    platepar_path = str(tmp_path/'platepar_cmn2010.cal')
    with open(platepar_path, 'w') as f:
        f.write('{}')

    # The recalibration writes the recalibrated platepars to the name it is given (a temporary one), and checks
    #   that the platepars are not there yet under their own name
    calls = []

    def recalibrate(piece_dir, recal_config, proc_log=None, keep_temp=False):
        """ The recalibration of a piece, which leaves the recalibrated platepars in their temporary file. """

        # Not under their own name until the piece is complete
        assert keep_temp
        assert not os.path.isfile(os.path.join(piece_dir, config.platepars_recalibrated_name))
        with open(os.path.join(piece_dir, recal_config.platepars_recalibrated_name + '.tmp'), 'w') as f:
            json.dump({}, f)
        calls.append(piece_dir)

    monkeypatch.setattr(mpfi, 'recalibrateResults', recalibrate)

    runner = _Runner()
    publisher = mpfi.LivePublisher('/in/dump_01.vid', results_dir, output_dir, 'dump_01', config, config_path, runner,
                                   128, {'night': 'n'}, platepar_path=platepar_path)
    record = publisher.publish(piece(0, 0, 1024, ['dump_01:0:1']))

    # The piece next to the results of the file, with the results of a file, complete
    piece_dir = publisher.pieceDir(0)
    assert os.path.basename(piece_dir) == 'dump_01_f000000'
    assert os.path.dirname(piece_dir) == os.path.dirname(results_dir)
    files = sorted(os.listdir(piece_dir))
    assert [f for f in files if f.startswith('FTPdetectinfo_')] == ['FTPdetectinfo_XX0001_20261207_010203_000000.txt']
    assert any(f.startswith('CALSTARS_') for f in files)
    for name in (config.platepars_recalibrated_name, mpfi.PIECE_DONE_NAME, 'done.flag', 'platepar_cmn2010.cal',
                 'live.config', 'matched_filter_done.json'):
        assert name in files
    assert not any(f.endswith('.tmp') for f in files)
    assert calls == [piece_dir]

    # The links with the names of the detections in the FTPdetectinfo, the done flag of a piece
    with open(os.path.join(piece_dir, 'matched_filter_done.json')) as f:
        summary = json.load(f)
    entry = FTPdetectinfo.readFTPdetectinfo(piece_dir, files[[f.startswith('FTPdetectinfo_') for f in files].index(
        True)])[0]
    assert summary['links'][0]['track'] == 'dump_01:0:1'
    assert (summary['links'][0]['ff_name'], summary['links'][0]['meteor_no']) == (entry[0], int(entry[2]))
    assert summary['total_frames'] == 1024
    assert readDoneFlag(piece_dir)['live_piece']['first_frame'] == 0
    assert pieceLinks(piece_dir, readDoneFlag(piece_dir)) == {(entry[0], 1): 'dump_01:0:1'}

    # The piece is in the state, with its delay
    with open(os.path.join(results_dir, mpfi.LIVE_STATE_NAME)) as f:
        state = json.load(f)
    assert [p['dir'] for p in state['pieces']] == [os.path.relpath(piece_dir, output_dir)]
    assert record['delay_s'] is not None

    # A piece recorded in the state whose results are not complete (the processing stopped) is completed once,
    #   with the recalibrated platepars renamed last
    publisher.publish(piece(1, 1024, 2048, ['dump_01:0:1']))
    piece_dir_1 = publisher.pieceDir(1024)
    name = config.platepars_recalibrated_name
    os.replace(os.path.join(piece_dir_1, name), os.path.join(piece_dir_1, name + '.tmp'))
    for file_name in ('done.flag', mpfi.PIECE_DONE_NAME):
        os.remove(os.path.join(piece_dir_1, file_name))
    with open(os.path.join(results_dir, mpfi.LIVE_STATE_NAME)) as f:
        state = json.load(f)
    again = mpfi.LivePublisher('/in/dump_01.vid', results_dir, output_dir, 'dump_01', config, config_path, runner,
                               128, {'night': 'n'}, platepar_path=platepar_path, state=state)
    # Completed once: the complete piece is left as it is
    done_time = os.path.getmtime(os.path.join(piece_dir, 'done.flag'))
    for rec in again.state['pieces']:
        again.complete(rec)
    assert os.path.isfile(os.path.join(piece_dir_1, name))
    assert os.path.isfile(os.path.join(piece_dir_1, 'done.flag'))
    assert os.path.getmtime(os.path.join(piece_dir, 'done.flag')) == done_time
    assert calls == [piece_dir, piece_dir_1]


def test_recalibrate_atomic(tmp_path, monkeypatch):
    """ The recalibrated platepars are written to a temporary file which is renamed at the end (also when the
        results are recalibrated again, e.g. with a new platepar), or left to the caller with keep_temp. """

    config = cr.Config()
    name = config.platepars_recalibrated_name
    ftp_path = str(tmp_path/'FTPdetectinfo_XX0001_20261207_010203_000000.txt')
    with open(str(tmp_path/name), 'w') as f:
        json.dump({'old': 1}, f)

    def applyRecalibrate(path, recal_config, **kwargs):
        """ The recalibration, which writes the recalibrated platepars to the name it is given. """

        # The old platepars stay whole while the new ones are written
        assert recal_config.platepars_recalibrated_name == name + '.tmp'
        with open(str(tmp_path/name)) as f:
            assert json.load(f) in ({'old': 1}, {'new': 1})
        with open(os.path.join(os.path.dirname(path), recal_config.platepars_recalibrated_name), 'w') as f:
            json.dump({'new': 1}, f)

    monkeypatch.setattr(mpfi, 'applyRecalibrate', applyRecalibrate)
    mpfi.recalibrateAtomic(ftp_path, config)
    with open(str(tmp_path/name)) as f:
        assert json.load(f) == {'new': 1}
    assert not os.path.isfile(str(tmp_path/name) + '.tmp')

    mpfi.recalibrateAtomic(ftp_path, config, keep_temp=True)
    assert os.path.isfile(str(tmp_path/name) + '.tmp')


def test_join_linked_tracks():
    t0 = filenameToDatetime('FF_XX0001_20261207_010203_000_0000000.fits')
    import datetime
    ff_a = constructFFName('XX0001', t0)
    ff_b = constructFFName('XX0001', t0 + datetime.timedelta(seconds=32.0))
    calibration = 'Recalibrated'

    def entry(ff_name, frames, cal=calibration):
        """ A detection of the night with the given frames. """
        return [ff_name, 1, 1.0, 2.0, [[f, 1.0, 2.0] for f in frames], 32.0, cal]

    meteors = [entry(ff_a, [1000, 1010, 1020]), entry(ff_b, [0, 10]), entry(ff_b, [5, 6], cal=None),
               entry(ff_a, [3, 4])]
    joined, sources = joinLinkedTracks(meteors, ['t1', 't1', 't2', None], sources=['a', 'b', 'b', 'c'])

    # The two pieces of the track are one detection named by the first piece, the frames of the second one
    #   counted from its name (32 s later); the others stay
    assert len(joined) == 3
    assert joined[0][0] == ff_a
    assert [line[0] for line in joined[0][4]] == pytest.approx([1000, 1010, 1020, 1024, 1034])
    assert joined[0][6] == calibration
    assert sources == ['a', 'b', 'c']

    # A track with an uncalibrated piece is not calibrated
    joined, _ = joinLinkedTracks([entry(ff_a, [1]), entry(ff_b, [2], cal=None)], ['t', 't'])
    assert (len(joined) == 1) and (joined[0][6] is None)


def test_live_status(tmp_path):
    results_dir = str(tmp_path)
    assert mpfi.liveStatus(results_dir) is None

    state = {'unique_id': 'dump_01', 'frames_read': 4096,
             'pieces': [{'delay_s': 40.0 + i, 'compute_s': 16.0, 'real_s': 32.0, 'published_utc': 'x'}
                        for i in range(3)]}
    with open(os.path.join(results_dir, mpfi.LIVE_STATE_NAME), 'w') as f:
        json.dump(state, f)

    status = mpfi.liveStatus(results_dir)
    assert status['pieces'] == 3
    assert status['last_delay_s'] == 42.0
    assert status['delay_s_recent']['median'] == 41.0
    assert status['compute_to_real_recent'] == 0.5


def pieceDirs(output_dir):
    """ The results directories of the pieces in the output directory, {first frame: path}. """

    out = {}
    for root, dirs, files in os.walk(output_dir):
        if mpfi.PIECE_DONE_NAME in files:
            out[int(root.rsplit('_f', 1)[1])] = root

    return out


def test_process_live_file(tmp_path):
    """ A synthetic recording processed live: it is published in pieces while it is written, ends when it hasn't
        grown for monitor_live_end_wait (the last file, no newer file next to it), and when it grows again after
        its end it is continued with new pieces, none published twice. The frames have no stars, so nothing is
        detected. """

    config_path = liveConfig(tmp_path, end_wait=3.0, piece_frames=512)
    input_dir, output_dir = tmp_path/'in', str(tmp_path/'out')
    input_dir.mkdir()
    path = str(input_dir/'dump_00000001_01F.vid')
    frames = recording(2200)

    # The recording is written while it is processed, and stops (no file follows it)
    writeFrames(path, frames[:40], mode='wb')
    writer = SlowWriter(path, frames[40:1400], delay=0.001)
    writer.start()
    assert mpfi.processLiveFile(path, config_path, None, output_dir, 128, unique_id='dump_00000001_01F')
    writer.join()

    # It ended soon after the last write: the wait without growth and the last pieces (well below ten times the
    #   wait)
    assert time.time() - os.path.getmtime(path) < 20

    # Whole pieces of 512 frames, the last one to the end of the file, with the done flag of the file at its end
    pieces = pieceDirs(output_dir)
    assert sorted(pieces) == [0, 512, 1024]
    results_dir = mpfi.findLiveDir(output_dir, 'dump_00000001_01F')
    info = readDoneFlag(results_dir)
    assert info['live'] and (info['frames'] == 1400) and (info['size_bytes'] == os.path.getsize(path))
    assert not any(f.startswith(('FTPdetectinfo_', 'CALSTARS_')) for f in os.listdir(results_dir))
    with open(os.path.join(pieces[1024], mpfi.PIECE_DONE_NAME)) as f:
        assert json.load(f)['end_frame'] == 1400
    times = {first: os.path.getmtime(os.path.join(p, 'done.flag')) for first, p in pieces.items()}

    # The file grows again: it is continued after the last piece, nothing is published again
    live = mpfi.LiveFiles(output_dir, cr.parse(config_path), 'vid')
    live.finished('dump_00000001_01F')
    assert not live.continues('dump_00000001_01F', path)
    writeFrames(path, frames[1400:2200])
    assert live.continues('dump_00000001_01F', path)
    assert mpfi.processLiveFile(path, config_path, None, output_dir, 128, unique_id='dump_00000001_01F')
    pieces = pieceDirs(output_dir)
    assert sorted(pieces) == [0, 512, 1024, 1400, 1536]
    assert all(os.path.getmtime(os.path.join(pieces[first], 'done.flag')) == t for first, t in times.items())
    assert readDoneFlag(results_dir)['frames'] == 2200
    with open(os.path.join(results_dir, mpfi.LIVE_STATE_NAME)) as f:
        state = json.load(f)
    assert state['finished'] and (state['next_frame'] == 2200)
    assert [p['first_frame'] for p in state['pieces']] == [0, 512, 1024, 1400, 1536]


def test_process_live_file_bad_frame(tmp_path, monkeypatch):
    """ A frame which stays wrong (a header of another kind) ends the live processing as a failure, with the pieces
        before it published and recorded, so it is continued after them (the failed files are retried). """

    import RMS.Formats.FrameInterface as fi
    from Tests.test_VidLive import frameBytes
    from Tests.test_VidTimeRepair import regular

    # No wait between the reads of a frame read again, and the input of the recording
    monkeypatch.setattr(fi, 'LIVE_RETRY_WAIT', 0.0)
    config_path = liveConfig(tmp_path, end_wait=1.0, piece_frames=512)
    input_dir, output_dir = tmp_path/'in', str(tmp_path/'out')
    input_dir.mkdir()
    path = str(input_dir/'dump_00000001_01F.vid')

    # A recording with a frame which stays wrong near its end
    times, counters = regular(2600)
    frames = [frameBytes(k, times[k], counters[k]) for k in range(2600)]
    frames[2300] = frameBytes(2300, times[2300], counters[2300], magic=0x20000)
    # Written while it is processed live
    writeFrames(path, frames[:40], mode='wb')
    writer = SlowWriter(path, frames[40:], delay=0.001)
    writer.start()
    assert not mpfi.processLiveFile(path, config_path, None, output_dir, 128, unique_id='dump_00000001_01F')
    writer.join()

    # The pieces before the frame are published, the file has no done flag, and its state is not finished
    assert sorted(pieceDirs(output_dir)) == [0, 512]
    results_dir = mpfi.findLiveDir(output_dir, 'dump_00000001_01F')
    assert not os.path.isfile(os.path.join(results_dir, 'done.flag'))
    with open(os.path.join(results_dir, mpfi.LIVE_STATE_NAME)) as f:
        assert not json.load(f).get('finished')
    live = mpfi.LiveFiles(output_dir, cr.parse(config_path), 'vid')
    live.finished('dump_00000001_01F')
    assert live.continues('dump_00000001_01F', path)


def test_force_processes_live_file_whole(tmp_path):
    """ A file processed live which is processed again whole (--force) gets the whole results in its results
        directory, and its pieces, state and summary are removed then (not before, so it always has one set of
        results); a directory named like a piece which has the results of another input stays. """

    config_path = liveConfig(tmp_path, end_wait=1.0, piece_frames=512)
    input_dir, output_dir = tmp_path/'in', str(tmp_path/'out')
    input_dir.mkdir()
    path = str(input_dir/'dump_00000001_01F.vid')
    # A complete recording, processed live first
    writeFrames(path, recording(1400), mode='wb')
    assert mpfi.processLiveFile(path, config_path, None, output_dir, 128, unique_id='dump_00000001_01F')
    results_dir = mpfi.findLiveDir(output_dir, 'dump_00000001_01F')
    assert len(mpfi.livePieceDirs(results_dir)) == 3

    # The results of another input whose name looks like a piece
    other = results_dir + '_f999999'
    os.makedirs(other)
    with open(os.path.join(other, 'done.flag'), 'w') as f:
        json.dump({'night': 'n'}, f)
    assert len(mpfi.livePieceDirs(results_dir)) == 3

    # Processed whole: the whole results and their done flag, no pieces, no live state
    assert mpfi.processFile(path, config_path, None, output_dir, 128, unique_id='dump_00000001_01F')
    assert pieceDirs(output_dir) == {}
    assert mpfi.livePieceDirs(results_dir) == []
    files = os.listdir(results_dir)
    assert any(f.startswith('FTPdetectinfo_') for f in files) and any(f.startswith('CALSTARS_') for f in files)
    assert not any(f in files for f in (mpfi.LIVE_STATE_NAME, mpfi.LIVE_SUMMARY_NAME, mpfi.LIVE_CALIBRATION_DIR))
    info = readDoneFlag(results_dir)
    assert ('live' not in info) and (info['input_file'] == os.path.abspath(path))
    assert os.path.isfile(os.path.join(other, 'done.flag'))


def test_runner_state_fallback(tmp_path):
    """ The running state is used only if it is of this version and of the last published piece; a missing,
        damaged, old or other state is not (the processing resumes with a few blocks of context then). """

    import gzip
    import pickle

    from RMS.MatchedFilterDetection import LIVE_STATE_VERSION

    results_dir = str(tmp_path)
    path = os.path.join(results_dir, mpfi.LIVE_RUNNER_NAME)

    def write(state):
        """ Write a running state as the monitor does. """
        with gzip.open(path, 'wb') as f:
            pickle.dump(state, f)

    # Missing, damaged
    assert mpfi.readRunnerState(results_dir, 1024) is None
    with open(path, 'wb') as f:
        f.write(b'not a state')
    assert mpfi.readRunnerState(results_dir, 1024) is None

    # Of another version, of another piece, and the right one
    write({'runner_version': LIVE_STATE_VERSION + 1, 'next_frame': 1024})
    assert mpfi.readRunnerState(results_dir, 1024) is None
    write({'runner_version': LIVE_STATE_VERSION, 'next_frame': 2048})
    assert mpfi.readRunnerState(results_dir, 1024) is None
    write({'runner_version': LIVE_STATE_VERSION, 'next_frame': 1024})
    assert mpfi.readRunnerState(results_dir, 1024)['next_frame'] == 1024


def test_last_pieces_recorded_one_at_a_time(tmp_path, monkeypatch):
    """ The pieces published at the end of a file are recorded one at a time, each with the state after it: a
        processing which stops while it publishes them resumes with the pieces not published, none lost. """

    config_path = liveConfig(tmp_path, end_wait=1.0, piece_frames=512)
    input_dir, output_dir = tmp_path/'in', str(tmp_path/'out')
    input_dir.mkdir()
    path = str(input_dir/'dump_00000001_01F.vid')
    writeFrames(path, recording(1400), mode='wb')

    # The publication of the last piece fails once (the pieces from frame 512 are published at the end of the
    #   file, as the blocks after them are not written)
    publish = mpfi.LivePublisher.publish
    failed = []

    def failing(self, piece):
        """ The publication of a piece, which fails once for the last one. """

        # The first time the last piece is published, the processing stops
        if (piece.first_frame == 1024) and (not failed):
            failed.append(1)
            raise RuntimeError('stopped')
        return publish(self, piece)

    monkeypatch.setattr(mpfi.LivePublisher, 'publish', failing)
    assert not mpfi.processLiveFile(path, config_path, None, output_dir, 128, unique_id='dump_00000001_01F')

    # The state is that after the last published piece
    results_dir = mpfi.findLiveDir(output_dir, 'dump_00000001_01F')
    with open(os.path.join(results_dir, mpfi.LIVE_STATE_NAME)) as f:
        state = json.load(f)
    assert [p['first_frame'] for p in state['pieces']] == [0, 512]
    assert state['next_frame'] == 1024

    # Resumed, the last piece is published
    assert mpfi.processLiveFile(path, config_path, None, output_dir, 128, unique_id='dump_00000001_01F')
    assert sorted(pieceDirs(output_dir)) == [0, 512, 1024]


def test_given_up_live_file_not_continued(tmp_path):
    """ A file whose live processing stopped is not continued once it is given up (it failed or was killed too
        often), while a file which ended and grew is still continued, also after failures of earlier runs. """

    # A file whose live processing stopped, noted as at the start of the monitor
    output_dir = str(tmp_path/'out')
    config = cr.Config()
    config.monitor_live = config.mf_enable = config.mf_replace_detection = True
    path = os.path.join(output_dir, '2026', '202612', '20261207', 'a')
    os.makedirs(path)
    with open(os.path.join(path, mpfi.LIVE_STATE_NAME), 'w') as f:
        json.dump({'finished': False, 'pieces': []}, f)
    live = mpfi.LiveFiles(output_dir, config, 'vid')
    live.note(path, os.listdir(path))

    # Continued after a failure, not after MAX_FAILURES failures or MAX_KILLS kills
    input_a = str(tmp_path/'a.vid')
    assert live.continues('a', input_a, {'count': 1})
    assert not live.continues('a', input_a, {'count': mpfi.MAX_FAILURES})
    assert not live.continues('a', input_a, {'count': 0, 'kills': mpfi.MAX_KILLS})

    # A file which ended and grew
    with open(str(tmp_path/'b.vid'), 'wb') as f:
        f.write(bytes(10))
    live.ended['b'] = 5
    assert live.continues('b', str(tmp_path/'b.vid'), {'count': 1})


@pytest.mark.parametrize('astrometry', [False, True])
def test_piece_calibrated_only_with_astrometry(tmp_path, monkeypatch, astrometry):
    """ A piece is marked calibrated in its done flag only if its detections got the astrometry (the recalibration
        skips them without the stars of a chunk). """

    # The results directory of a file, its config and its platepar
    output_dir = str(tmp_path/'out')
    results_dir = os.path.join(output_dir, '2026', '202612', '20261207', 'dump_01')
    os.makedirs(results_dir)
    config_path = liveConfig(tmp_path)
    config = cr.parse(config_path)
    config.stationID = 'XX0001'
    platepar_path = str(tmp_path/'platepar_cmn2010.cal')
    with open(platepar_path, 'w') as f:
        f.write('{}')

    def recalibrate(piece_dir, recal_config, proc_log=None, keep_temp=False):
        """ The recalibration, which applies the astrometry to the detections or skips it. """

        # The detections written again as calibrated, and the recalibrated platepars
        name = [n for n in os.listdir(piece_dir) if n.startswith('FTPdetectinfo_')][0]
        if astrometry:
            meteors = [[e[0], int(e[2]), e[9], e[10], [line[1:] for line in e[11]]]
                       for e in FTPdetectinfo.readFTPdetectinfo(piece_dir, name)]
            FTPdetectinfo.writeFTPdetectinfo(meteors, piece_dir, name, piece_dir, 'XX0001', 32.0,
                                             calibration='Recalibrated with RMS', celestial_coords_given=True)
            with open(os.path.join(piece_dir, recal_config.platepars_recalibrated_name + '.tmp'), 'w') as f:
                json.dump({}, f)

    monkeypatch.setattr(mpfi, 'recalibrateResults', recalibrate)
    publisher = mpfi.LivePublisher('/in/dump_01.vid', results_dir, output_dir, 'dump_01', config, config_path,
                                   _Runner(), 128, {'night': 'n', 'calibrated': True}, platepar_path=platepar_path)
    record = publisher.publish(piece(0, 0, 1024, ['dump_01:0:1']))
    assert readDoneFlag(publisher.pieceDir(0))['calibrated'] == astrometry
    assert record['calibrated'] == astrometry


def test_chunk_of_two_pieces_merged_once(tmp_path):
    """ The stars of a chunk which two pieces have (a short piece has the stars of the chunk it is in) are merged
        once for the calibration of the file. """

    from RMS.Formats import CALSTARS

    config = cr.Config()
    stars = np.array([[10.0, 20.0, 100.0, 50.0, 2.0, 10.0, 5.0, 0.0]])
    names = ['FF_XX0001_20261207_010203_000_0000000.fits', 'FF_XX0001_20261207_010207_000_0000128.fits']

    # Two pieces with the second chunk in both
    dirs = []
    for i, chunks in enumerate(([names[0], names[1]], [names[1]])):
        d = str(tmp_path/'piece{:d}'.format(i))
        os.makedirs(d)
        CALSTARS.writeCALSTARS([[n, stars] for n in chunks], d, 'CALSTARS_XX0001.txt', 'XX0001', 720, 1280,
                               chunk_frames=128)
        dirs.append(d)

    assert mpfi.mergePieceStars(dirs, str(tmp_path/'merged'), 'CALSTARS_merged.txt', config) == 2
    merged = CALSTARS.readCALSTARS(str(tmp_path/'merged'), 'CALSTARS_merged.txt')[0]
    assert sorted(entry[0] for entry in merged) == names


def test_growth_during_the_end_continued(tmp_path, monkeypatch):
    """ A file which grows again while its last pieces are published (after the end of its frames was fixed) is
        recorded with the frames which were processed, so the frames written meanwhile are continued with new
        pieces, none published twice; a part of a frame written after them doesn't continue it. """

    # A recording of 1400 frames so far
    config_path = liveConfig(tmp_path, end_wait=1.0, piece_frames=512)
    input_dir, output_dir = tmp_path/'in', str(tmp_path/'out')
    input_dir.mkdir()
    path = str(input_dir/'dump_00000001_01F.vid')
    frames = recording(1800)
    writeFrames(path, frames[:1400], mode='wb')

    # The recording continues while the last pieces are published, then stops
    publish = mpfi.LivePublisher.publish

    def growing(self, piece):
        """ The publication of a piece, during which the recording writes more frames (once). """

        # More frames when the last piece of the first end is published
        if (piece.end_frame == 1400) and (os.path.getsize(path) < 1800*len(frames[0])):
            writeFrames(path, frames[1400:1800])
        return publish(self, piece)

    monkeypatch.setattr(mpfi.LivePublisher, 'publish', growing)
    assert mpfi.processLiveFile(path, config_path, None, output_dir, 128, unique_id='dump_00000001_01F')
    results_dir = mpfi.findLiveDir(output_dir, 'dump_00000001_01F')
    assert readDoneFlag(results_dir)['frames'] == 1400

    # The frames written meanwhile are continued, after the pieces published
    live = mpfi.LiveFiles(output_dir, cr.parse(config_path), 'vid')
    live.finished('dump_00000001_01F')
    assert live.continues('dump_00000001_01F', path)
    assert mpfi.processLiveFile(path, config_path, None, output_dir, 128, unique_id='dump_00000001_01F')
    assert sorted(pieceDirs(output_dir)) == [0, 512, 1024, 1400, 1536]
    assert readDoneFlag(results_dir)['frames'] == 1800

    # Part of a frame written after the end doesn't continue the file
    live.finished('dump_00000001_01F')
    writeFrames(path, [frames[0][:1000]])
    assert not live.continues('dump_00000001_01F', path)


def test_links_named_when_a_detection_is_not_in_the_ftpdetectinfo(tmp_path):
    """ The links of a piece name every detection in the FTPdetectinfo by its FF name and number, as the
        FTPdetectinfo was written, also when the FTPdetectinfo can't be read back with all detections (a detection
        without a valid centroid is not read). """

    # The results directory of a file and its config
    output_dir = str(tmp_path/'out')
    results_dir = os.path.join(output_dir, '2026', '202612', '20261207', 'dump_01')
    os.makedirs(results_dir)
    config_path = liveConfig(tmp_path)
    config = cr.parse(config_path)
    config.stationID = 'XX0001'

    # Three detections, the second without valid centroids
    p = piece(0, 0, 1024, ['dump_01:0:1', 'dump_01:0:2', 'dump_01:0:3'])
    p.detections[1][2][:, 1:3] = np.nan
    publisher = mpfi.LivePublisher('/in/dump_01.vid', results_dir, output_dir, 'dump_01', config, config_path,
                                   _Runner(), 128, {'night': 'n'})
    publisher.publish(p)

    # All three named, in the order they were written, the readable ones as read back
    with open(os.path.join(publisher.pieceDir(0), 'matched_filter_done.json')) as f:
        links = json.load(f)['links']
    assert [(link['ff_name'], link['meteor_no']) for link in links] == [(links[0]['ff_name'], k) for k in (1, 2, 3)]
    name = [n for n in os.listdir(publisher.pieceDir(0)) if n.startswith('FTPdetectinfo_')][0]
    entries = FTPdetectinfo.readFTPdetectinfo(publisher.pieceDir(0), name)
    assert [(e[0], int(e[2])) for e in entries] == [(links[0]['ff_name'], 1), (links[0]['ff_name'], 3)]


def test_recalibration_replaces_the_ftpdetectinfo_whole(tmp_path, monkeypatch):
    """ The recalibration of a results directory (also of published pieces, again at the end of a live file or by
        the backfill) writes the FTPdetectinfo and the ECSV files elsewhere and puts them in place by renames, so
        a reader of the results never sees them partly written; the recalibrated platepars come last. """

    # A results directory with its detections, stars and platepar
    config = cr.Config()
    results_dir = str(tmp_path)
    ftp_name = 'FTPdetectinfo_XX0001_20261207_010203_000000.txt'
    for name, text in ((ftp_name, 'old detections'), ('CALSTARS_XX0001.txt', 'stars'),
                       (config.platepar_name, '{}')):
        with open(os.path.join(results_dir, name), 'w') as f:
            f.write(text)

    def applyRecalibrate(path, recal_config, **kwargs):
        """ The recalibration, which rewrites the FTPdetectinfo and writes an ECSV file next to it, while the
            results directory still has the old ones whole.

        Arguments:
            path: [str] The FTPdetectinfo which is recalibrated.
            recal_config: [Config] Configuration of the recalibration.
        """

        # The results directory is untouched while the recalibration writes
        with open(os.path.join(results_dir, ftp_name)) as f:
            assert f.read() == 'old detections'
        assert os.path.dirname(path) != results_dir

        # The recalibrated detections, their ECSV file and the recalibrated platepars
        work = os.path.dirname(path)
        assert sorted(os.listdir(work)) == sorted([ftp_name, 'CALSTARS_XX0001.txt', config.platepar_name])
        for name, text in ((os.path.basename(path), 'new detections'), ('a.ecsv', 'ecsv'),
                           (recal_config.platepars_recalibrated_name, '{}')):
            with open(os.path.join(work, name), 'w') as f:
                f.write(text)

    monkeypatch.setattr(mpfi, 'applyRecalibrate', applyRecalibrate)
    mpfi.recalibrateAtomic(os.path.join(results_dir, ftp_name), config, load_all=True, ecsv_out=True)

    # The new files in place, nothing of the work left
    with open(os.path.join(results_dir, ftp_name)) as f:
        assert f.read() == 'new detections'
    assert sorted(os.listdir(results_dir)) == sorted([ftp_name, 'CALSTARS_XX0001.txt', config.platepar_name, 'a.ecsv',
                                                      config.platepars_recalibrated_name])


def test_trailing_image_pair_before_the_last_piece(tmp_path, monkeypatch):
    """ With the image pairs of the chunks saved, the pair of the frames after the last whole chunk (at least half
        a chunk) is saved before the last piece is published, so its detections are assigned to it (as for a whole
        file), not to the chunk before. """

    # A recording of 1500 frames: 11 whole chunks of 128 frames and 92 frames after them
    config_path = liveConfig(tmp_path, end_wait=1.0, piece_frames=512)
    with open(config_path) as f:
        text = f.read()
    with open(config_path, 'w') as f:
        f.write(re.sub(r'^monitor_save_images:.*$', 'monitor_save_images: true', text, flags=re.M))
    input_dir, output_dir = tmp_path/'in', str(tmp_path/'out')
    input_dir.mkdir()
    path = str(input_dir/'dump_00000001_01F.vid')
    writeFrames(path, recording(1500), mode='wb')

    # The first frames of the saved image pairs when every piece is published
    publish = mpfi.LivePublisher.publish
    saved = {}

    def recorded(self, piece):
        """ The publication of a piece, with the image pairs saved so far recorded. """
        saved[piece.first_frame] = [entry[0] for entry in self.image_saver.chunk_images]
        return publish(self, piece)

    monkeypatch.setattr(mpfi.LivePublisher, 'publish', recorded)
    assert mpfi.processLiveFile(path, config_path, None, output_dir, 128, unique_id='dump_00000001_01F')

    # The pair of the trailing frames is there when the last piece (frames 1024 - 1500) is published
    assert 1408 in saved[1024]


def test_live_starts_now():
    """ A file being recorded gets its live worker without a free worker, up to LIVE_WORKERS_PER_CAMERA live workers
        of its camera; beyond them, and a file which is continued, only with a free worker. """

    cap = mpfi.LIVE_WORKERS_PER_CAMERA
    assert mpfi.liveStartsNow(True, 0, 5, 1)
    assert mpfi.liveStartsNow(True, cap - 1, 5, 1)
    assert not mpfi.liveStartsNow(True, cap, 5, 1)
    assert mpfi.liveStartsNow(True, cap, 0, 1)
    assert not mpfi.liveStartsNow(False, 0, 1, 1)
    assert mpfi.liveStartsNow(False, 0, 0, 1)


class _FakeWorker(object):
    """ A worker of the monitor (see startWorker) which runs until the test ends it. """

    count = 0

    def __init__(self, live):

        # A PID which no staged copy has
        _FakeWorker.count += 1
        self.pid = 4000000 + _FakeWorker.count
        self.live = live
        self.start_time = time.monotonic()
        self.exitcode = None

    def is_alive(self):
        return self.exitcode is None

    def join(self, timeout=None):
        return None

    def terminate(self):
        if self.exitcode is None:
            self.exitcode = -15

    def kill(self):
        if self.exitcode is None:
            self.exitcode = -9


# Seconds between the looks of the monitor in the tests of the live workers, which tell the looks from other sleeps
_POLL = 0.0123


@pytest.mark.parametrize('multicam', [False, True])
def test_recorded_files_start_live_without_free_workers(tmp_path, monkeypatch, multicam):
    """ With nproc 1 taken by a file processed whole, the files being recorded by every camera get their live
        workers right away, also while the workers of the files before them are still finishing (two cameras
        rolling over at once in the multi-camera monitor); a camera has at most LIVE_WORKERS_PER_CAMERA live workers
        started without a free worker (the next file being recorded waits, logged once, until one ends); the files
        processed whole still wait for a free worker, the live workers count as busy. """

    config_path = liveConfig(tmp_path)
    cam_ids = ['CAMA', 'CAMB'] if multicam else ['CAMA']
    dirs = {}
    for cam_id in cam_ids:
        dirs[cam_id] = (tmp_path/cam_id/'in', tmp_path/cam_id/'out')
        for path in dirs[cam_id]:
            path.mkdir(parents=True)

    # Files of an earlier night processed whole: 3 of the first camera, 1 of the second
    t_old = time.time() - 3600
    for cam_id, n_old in zip(cam_ids, (3, 1)):
        for i in range(n_old):
            path = str(dirs[cam_id][0]/'dump_0000000{:d}_old.vid'.format(i))
            with open(path, 'wb') as f:
                f.write(bytes(1000))
            os.utime(path, (t_old, t_old))

    # The recordings, written in order (the later file is always newer)
    clock = [time.time()]

    def record(cam_id, index):
        """ Write to the file of a camera with the given index, as the recorder does. """
        path = str(dirs[cam_id][0]/'dump_1000000{:d}_rec.vid'.format(index))
        with open(path, 'ab') as f:
            f.write(bytes(1000))
        clock[0] += 0.5
        os.utime(path, (clock[0], clock[0]))

    # Every started worker: (look, camera, file, live)
    workers = {}
    started = []
    look = [0]
    out_cams = {str(out): cam_id for cam_id, (_, out) in dirs.items()}

    def startWorker(file_path, args, kwargs, live=False):
        """ A worker which runs until the test ends it. """
        proc = _FakeWorker(live)
        key = (out_cams[str(args[3])], kwargs['unique_id'])
        workers[key] = proc
        started.append((look[0], key[0], key[1], live))
        return proc

    monkeypatch.setattr(mpfi, 'startWorker', startWorker)

    warnings = []
    monkeypatch.setattr(mpfi.log, 'warning', lambda msg, *args, **kwargs: warnings.append(msg))

    def end(cam_id=None, uid=None):
        """ End the workers (of a camera and file, all by default) successfully. """
        for (c, u), proc in workers.items():
            if ((cam_id is None) or (c == cam_id)) and ((uid is None) or (u == uid)) and proc.is_alive():
                proc.exitcode = 0

    # What happens between the looks of the monitor (after look i): the files of every camera are recorded and
    #   roll over at once, the third file of the first camera starts while its first two still have workers
    steps = [
        lambda: [record(c, 1) for c in cam_ids],
        lambda: [record(c, 2) for c in cam_ids],
        lambda: [record(c, 2) for c in cam_ids],
        lambda: record('CAMA', 3),
        lambda: record('CAMA', 3),
        lambda: (record('CAMA', 3), end('CAMA', 'dump_10000001_rec')),
        lambda: end(),
    ]
    for c in cam_ids:
        record(c, 1)

    real_sleep = time.sleep

    def _sleep(seconds):
        """ The looks of the monitor run the steps, then the monitor stops. """
        if seconds != _POLL:
            real_sleep(min(seconds, 0.01))
            return
        if look[0] >= len(steps):
            raise KeyboardInterrupt
        steps[look[0]]()
        look[0] += 1

    monkeypatch.setattr(mpfi.time, 'sleep', _sleep)

    if multicam:
        ini_path = tmp_path/'multicam.ini'
        ini_path.write_text('[Global]\nnproc = 1\nfile_type = vid\npoll_interval = {}\n\n'.format(_POLL)
                            + '\n'.join('[{:s}]\ninput_dir = {:s}\noutput_dir = {:s}\nconfig = {:s}\n'
                                         'platepar = {:s}\n'.format(cam_id, str(dirs[cam_id][0]),
                                                                     str(dirs[cam_id][1]), config_path,
                                                                     TEMPLATE_PLATEPAR)
                                         for cam_id in cam_ids))
        mpfi.monitorMultipleCameras(str(ini_path), report_mode='none')
    else:
        mpfi.monitorDirectory(str(dirs['CAMA'][0]), 'vid', config_path, TEMPLATE_PLATEPAR, str(dirs['CAMA'][1]),
                              nproc=1, poll_interval=_POLL, report_mode='none')

    live_starts = [(i, c, u) for i, c, u, live in started if live]
    whole_starts = [(i, c, u) for i, c, u, live in started if not live]

    # The first file of an earlier night takes the only worker at the first look
    assert [i for i, _, _ in whole_starts[:1]] == [0]

    # The files being recorded start at the look which sees them grow (the second files while the workers of the
    #   first ones are still running), the third file of the first camera when its first file ends
    expected = [(1, c, 'dump_10000001_rec') for c in cam_ids] + [(3, c, 'dump_10000002_rec') for c in cam_ids] \
        + [(6, 'CAMA', 'dump_10000003_rec')]
    assert sorted(live_starts) == sorted(expected)

    # The third file waited for the end of a live worker, noted once
    waiting = [msg for msg in warnings if 'waits for a free worker' in msg]
    assert len(waiting) == 1 and ('dump_10000003_rec' in waiting[0])

    # The files processed whole wait while the live workers run, then one at a time
    assert [i for i, _, _ in whole_starts] == [0, 7]


@pytest.mark.parametrize('multicam', [False, True])
def test_recorded_files_continued_live_without_free_workers(tmp_path, monkeypatch, multicam):
    """ After a restart of the monitor, the file which every camera is recording is continued live as soon as it is
        seen to grow, also when the files whose recording ended before the restart (continued too) took all nproc
        workers; each file gets one worker. """

    config_path = liveConfig(tmp_path)
    cam_ids = ['CAMA', 'CAMB'] if multicam else ['CAMA']
    dirs = {}
    now = time.time()
    for cam_id in cam_ids:
        dirs[cam_id] = (tmp_path/cam_id/'in', tmp_path/cam_id/'out')
        for path in dirs[cam_id]:
            path.mkdir(parents=True)

        # Two files whose live processing stopped with the monitor: the first one was recorded to its end, the
        #   second one is being recorded
        for i, age in ((1, 10.0), (2, 5.0)):
            path = str(dirs[cam_id][0]/'dump_1000000{:d}_rec.vid'.format(i))
            with open(path, 'wb') as f:
                f.write(bytes(1000))
            os.utime(path, (now - age, now - age))
            results_dir = dirs[cam_id][1]/'2026'/'202612'/'20261207'/'dump_1000000{:d}_rec'.format(i)
            results_dir.mkdir(parents=True)
            with open(str(results_dir/mpfi.LIVE_STATE_NAME), 'w') as f:
                json.dump({'finished': False, 'pieces': []}, f)

    def record(cam_id):
        """ Write to the file which the camera is recording. """
        path = str(dirs[cam_id][0]/'dump_10000002_rec.vid')
        with open(path, 'ab') as f:
            f.write(bytes(1000))
        os.utime(path, None)

    # The files of an input directory in the order of their names, so the file recorded to its end is looked at
    #   first and takes the only worker
    real_listdir = os.listdir
    input_dirs = [str(in_dir) for in_dir, _ in dirs.values()]
    monkeypatch.setattr(mpfi.os, 'listdir', lambda path='.': sorted(real_listdir(path))
                        if str(path) in input_dirs else real_listdir(path))

    # Every started worker: (look, camera, file, live)
    started = []
    look = [0]
    out_cams = {str(out): cam_id for cam_id, (_, out) in dirs.items()}

    def startWorker(file_path, args, kwargs, live=False):
        """ A worker which runs until the monitor stops. """
        started.append((look[0], out_cams[str(args[3])], kwargs['unique_id'], live))
        return _FakeWorker(live)

    monkeypatch.setattr(mpfi, 'startWorker', startWorker)

    # The cameras record between the looks of the monitor
    steps = [lambda: [record(c) for c in cam_ids]]*2
    real_sleep = time.sleep

    def _sleep(seconds):
        """ The looks of the monitor run the steps, then the monitor stops. """
        if seconds != _POLL:
            real_sleep(min(seconds, 0.01))
            return
        if look[0] >= len(steps):
            raise KeyboardInterrupt
        steps[look[0]]()
        look[0] += 1

    monkeypatch.setattr(mpfi.time, 'sleep', _sleep)

    if multicam:
        ini_path = tmp_path/'multicam.ini'
        ini_path.write_text('[Global]\nnproc = 1\nfile_type = vid\npoll_interval = {}\n\n'.format(_POLL)
                            + '\n'.join('[{:s}]\ninput_dir = {:s}\noutput_dir = {:s}\nconfig = {:s}\n'
                                         'platepar = {:s}\n'.format(cam_id, str(dirs[cam_id][0]),
                                                                     str(dirs[cam_id][1]), config_path,
                                                                     TEMPLATE_PLATEPAR)
                                         for cam_id in cam_ids))
        mpfi.monitorMultipleCameras(str(ini_path), report_mode='none')
    else:
        mpfi.monitorDirectory(str(dirs['CAMA'][0]), 'vid', config_path, TEMPLATE_PLATEPAR, str(dirs['CAMA'][1]),
                              nproc=1, poll_interval=_POLL, report_mode='none')

    # The file recorded to its end of the first camera takes the only worker at the first look, the files being
    #   recorded start live at the next look (when they are seen to grow), the other files wait
    assert all(live for _, _, _, live in started)
    assert sorted((i, c, u) for i, c, u, _ in started) == sorted(
        [(0, 'CAMA', 'dump_10000001_rec')] + [(1, c, 'dump_10000002_rec') for c in cam_ids])
