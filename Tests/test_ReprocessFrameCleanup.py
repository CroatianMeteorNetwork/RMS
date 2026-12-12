""" Tests of the last step of processFramesFiles, which removes the frame directories left empty after the
    timelapses were made. A directory that could not be removed for another reason than still having
    files (e.g. no permission) was skipped without a word, so frame directories piled up unnoticed.
"""

from __future__ import print_function, division, absolute_import

import errno
import os
import types
from datetime import datetime

import RMS.Reprocess as rp


class _LogRecorder(object):
    """ Stand-in for the module logger which keeps the messages of every level. """

    def __init__(self):
        self.messages = {'debug': [], 'info': [], 'warning': [], 'error': []}

    def _record(self, level, msg, *args, **kwargs):
        self.messages[level].append(msg % args if args else msg)

    def debug(self, msg, *args, **kwargs):
        self._record('debug', msg, *args)

    def info(self, msg, *args, **kwargs):
        self._record('info', msg, *args)

    def warning(self, msg, *args, **kwargs):
        self._record('warning', msg, *args)

    def error(self, msg, *args, **kwargs):
        self._record('error', msg, *args)


def _runCleanup(tmp_path, monkeypatch, fail_empty_dir=False):
    """ Run processFramesFiles on a frame directory with one empty and one non-empty day directory, with the
        timelapse and archive steps stubbed out.

    Arguments:
        tmp_path: [Path] Temporary directory of the test.
        monkeypatch: [MonkeyPatch] The pytest monkeypatch fixture.

    Keyword arguments:
        fail_empty_dir: [bool] Make the removal of the empty day directory fail with a permission error.
            False by default.

    Return:
        (frame_dir, empty_dir, full_dir, log): [tuple] The frame directory, the empty and the non-empty
            day directory, and the recorded log messages.
    """

    frame_dir = os.path.join(str(tmp_path), 'FramesFiles')
    empty_dir = os.path.join(frame_dir, '2026', '20261010-283')
    full_dir = os.path.join(frame_dir, '2026', '20261011-284')
    os.makedirs(empty_dir)
    os.makedirs(full_dir)
    with open(os.path.join(full_dir, 'XX0001_20261011_120000_000.jpg'), 'w') as f:
        f.write('frame')

    config = types.SimpleNamespace(data_dir=str(tmp_path), frame_dir='FramesFiles', frame_cleanup='delete')

    # Stub out the timelapse and archive steps, only the directory clean-up runs
    monkeypatch.setattr(rp, 'cleanupTempArtifacts', lambda config: None)
    monkeypatch.setattr(rp, 'listImageBlocksBefore', lambda cutoff, frame_dir: [])
    monkeypatch.setattr(rp, 'generateTimelapseFromFrameBlocks', lambda *args, **kwargs: [])
    monkeypatch.setattr(rp, 'archiveFrameTimelapse', lambda *args, **kwargs: [])

    log = _LogRecorder()
    monkeypatch.setattr(rp, 'log', log)

    # Optionally make the removal of the empty directory fail as if there were no permission to remove it
    real_rmdir = os.rmdir

    def fakeRmdir(path):
        if fail_empty_dir and (os.path.abspath(path) == os.path.abspath(empty_dir)):
            raise OSError(errno.EACCES, os.strerror(errno.EACCES), path)
        real_rmdir(path)

    monkeypatch.setattr(os, 'rmdir', fakeRmdir)

    rp.processFramesFiles(config, cutoff_utc=datetime(2026, 10, 12))

    return frame_dir, empty_dir, full_dir, log


def testFrameDirectoryRemovalFailureIsLogged(tmp_path, monkeypatch):
    """ An empty frame directory which cannot be removed must be reported as a warning naming it. """

    _, empty_dir, _, log = _runCleanup(tmp_path, monkeypatch, fail_empty_dir=True)

    # The directory is still there and the failure is in the log
    assert os.path.isdir(empty_dir)
    assert any(empty_dir in msg for msg in log.messages['warning'])


def testNonEmptyFrameDirectoryKeptQuietly(tmp_path, monkeypatch):
    """ Guard: empty directories are removed, a directory with files is kept, and neither gives a warning.
    """

    _, empty_dir, full_dir, log = _runCleanup(tmp_path, monkeypatch)

    # The empty day directory is gone, the one with a frame and its year directory are kept
    assert not os.path.exists(empty_dir)
    assert os.path.isdir(full_dir)

    # Keeping a directory with files is normal, so it is not a warning
    assert log.messages['warning'] == []
    assert log.messages['error'] == []
