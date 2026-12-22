""" Tests of the FR*.bin reader and writer. FRbin.write always raised (it replaced the file path with
    os.path.join() called without arguments, and indexed the per-line lists as 2D arrays), and FRbin.read
    opened its file without closing it. The files of the French stations, whose codes start with FR as well, were
    written without the FR prefix and the .bin suffix, so they were not archived.
"""

from __future__ import print_function, division, absolute_import

import io

import numpy as np
import pytest

import RMS.ConfigReader as cr
from RMS.ArchiveDetections import selectFiles
from RMS.Formats import FRbin


FR_NAME = 'FR_XX0001_20260101_000000_000_0000000.bin'


def _makeFR():
    """ Make an FR structure with two lines, the second one with frames of two sizes.

    Return:
        fr: [fr_struct instance]
    """

    fr = FRbin.fr_struct()
    fr.lines = 2
    fr.frameNum = [2, 3]
    fr.yc = [[10, 11], [100, 102, 104]]
    fr.xc = [[20, 21], [200, 203, 206]]
    fr.t = [[5, 6], [40, 41, 42]]
    fr.size = [[2, 2], [4, 4, 6]]
    fr.frames = [
        [np.array([[1, 2], [3, 4]], dtype=np.uint8), np.array([[5, 6], [7, 8]], dtype=np.uint8)],
        [np.arange(16, dtype=np.uint8).reshape(4, 4), np.full((4, 4), 255, dtype=np.uint8),
         np.arange(36, dtype=np.uint8).reshape(6, 6)],
        ]

    return fr


def _recordOpenedFiles(monkeypatch):
    """ Make FRbin open its files through a wrapper which keeps every opened file object, so a test can
        check that each one was closed (a kept reference stops CPython from closing them on its own).

    Arguments:
        monkeypatch: [MonkeyPatch] The pytest monkeypatch fixture.

    Return:
        opened: [list] The file objects opened by FRbin, filled while the test runs.
    """

    opened = []

    def recordingOpen(*args, **kwargs):
        f = io.open(*args, **kwargs)
        opened.append(f)
        return f

    monkeypatch.setattr(FRbin, 'open', recordingOpen, raising=False)

    return opened


def testFRbinWriteReadRoundTrip(tmp_path):
    """ A structure written by write() must be read back unchanged by read(). """

    # Write the structure and read it back
    fr = _makeFR()
    FRbin.write(fr, str(tmp_path), FR_NAME)
    fr_read = FRbin.read(str(tmp_path), FR_NAME)

    # Every value and every cutout is the same
    assert fr_read.lines == fr.lines
    assert [int(n) for n in fr_read.frameNum] == fr.frameNum
    assert fr_read.yc == fr.yc
    assert fr_read.xc == fr.xc
    assert fr_read.t == fr.t
    assert fr_read.size == fr.size
    for frames_read, frames in zip(fr_read.frames, fr.frames):
        for frame_read, frame in zip(frames_read, frames):
            assert np.array_equal(frame_read, frame)


def testFRbinWriteMatchesWriteArray(tmp_path):
    """ A file made by writeArray (as the capture writes them), read and written again by write(), must have
        the same bytes.
    """

    fr = _makeFR()

    # The clips as VideoExtraction gives them to writeArray: frames of the largest size of the line, and
    #   for every frame (y centre, x centre, time, size)
    clips = []
    for i in range(fr.lines):
        size_max = max(fr.size[i])
        frames = np.zeros((fr.frameNum[i], size_max, size_max), dtype=np.uint8)
        sizepos = np.zeros((fr.frameNum[i], 4), dtype=np.uint32)
        for z in range(fr.frameNum[i]):
            size = fr.size[i][z]
            frames[z, :size, :size] = fr.frames[i][z]
            sizepos[z] = (fr.yc[i][z], fr.xc[i][z], fr.t[i][z], size)
        clips.append((frames, sizepos))

    # Write the clips as the capture does, then read that file and write it again with write()
    (tmp_path/'a').mkdir()
    (tmp_path/'b').mkdir()
    FRbin.writeArray(clips, str(tmp_path/'a'), FR_NAME)
    FRbin.write(FRbin.read(str(tmp_path/'a'), FR_NAME), str(tmp_path/'b'), FR_NAME)

    assert (tmp_path/'b'/FR_NAME).read_bytes() == (tmp_path/'a'/FR_NAME).read_bytes()


def testFRbinReadClosesFile(tmp_path, monkeypatch):
    """ read() must close its file, after a normal read and after a truncated file made it fail. """

    # Write a file, then keep every file read() opens
    FRbin.write(_makeFR(), str(tmp_path), FR_NAME)
    opened = _recordOpenedFiles(monkeypatch)

    # Normal read
    FRbin.read(str(tmp_path), FR_NAME)
    assert len(opened) == 1
    assert opened[0].closed

    # A file cut in the middle of the second line
    data = (tmp_path/FR_NAME).read_bytes()
    (tmp_path/FR_NAME).write_bytes(data[:60])
    with pytest.raises((IndexError, ValueError)):
        FRbin.read(str(tmp_path), FR_NAME)
    assert len(opened) == 2
    assert opened[1].closed


@pytest.mark.parametrize('station', ['XX0001', 'FR0001'])
def testFRbinNameWithoutPrefix(tmp_path, station):
    """ The capture gives the name without the FR prefix and the .bin suffix, and both have to be added. The codes
        of the French stations start with FR, which must not be taken for the prefix.
    """

    base_name = station + '_20260101_000000_000_0000000'
    full_name = 'FR_' + base_name + '.bin'
    clips = [(np.ones((2, 4, 4), dtype=np.uint8), np.array([[10, 20, 0, 4], [11, 21, 1, 4]]))]

    # Write the file as the capture does
    FRbin.writeArray(clips, str(tmp_path), base_name)
    assert [path.name for path in tmp_path.iterdir()] == [full_name]
    assert FRbin.validFRName(full_name)

    # The file can be read by either name
    for name in (base_name, full_name):
        assert FRbin.read(str(tmp_path), name).yc == [[10, 11]]

    # write() names the file in the same way
    (tmp_path/'copy').mkdir()
    FRbin.write(FRbin.read(str(tmp_path), base_name), str(tmp_path/'copy'), base_name)
    assert [path.name for path in (tmp_path/'copy').iterdir()] == [full_name]


@pytest.mark.parametrize('station', ['XX0001', 'FR0001'])
def testFRbinArchived(tmp_path, station):
    """ A fireball file written by the capture is selected for the archive. The FF files in the .bin format of a
        station whose code starts with FR are not taken for FR files.
    """

    base_name = station + '_20260101_000000_000_0000000'
    other_ff = 'FF_' + station + '_20260102_010000_000_0010240.bin'

    # A night with a fireball, its FF file, and an FF file of another date with nothing on it
    FRbin.writeArray([(np.ones((1, 4, 4), dtype=np.uint8), np.array([[10, 20, 0, 4]]))], str(tmp_path), base_name)
    for name in ('FF_' + base_name + '.bin', other_ff):
        (tmp_path/name).write_bytes(b'')

    config = cr.Config()
    selected = selectFiles(config, str(tmp_path), [])

    assert 'FR_' + base_name + '.bin' in selected
    assert 'FF_' + base_name + '.bin' in selected
    assert other_ff not in selected
