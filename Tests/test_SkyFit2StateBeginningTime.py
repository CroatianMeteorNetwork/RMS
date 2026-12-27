"""
Tests of the times of a SkyFit2 state file.

- The beginning time given for a video without a time in its name (-t) was not saved in the state, so the state could
  not be opened again without giving it. It is saved now, a time given when the state is opened comes first, and the
  time of a session is not used for a state of another input.
- A state saved before the readout time of the rolling shutter could be set was measured with the correction over the
  whole frame, and keeps it.
- A state saved with its image handle, as earlier versions did on a folder of images, can be opened.

The tests run offscreen on a small synthetic night, and are skipped when Qt is not available.
"""

import datetime
import os

import numpy as np
import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

pytest.importorskip("pyqtgraph")
cv2 = pytest.importorskip("cv2")

try:
    import Utils.SkyFit2 as SF
except SystemExit:
    pytest.skip("SkyFit2 could not import its Qt dependencies", allow_module_level=True)

from pyqtgraph.Qt import QtWidgets

import RMS.ConfigReader as cr
import RMS.Routines.CustomPyqtgraphClasses as CPC
from RMS.Formats import FFfile
from RMS.Formats.FFStruct import FFStruct
from RMS.Formats.Platepar import Platepar
from RMS.Pickling import loadPickle, savePickle


REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Station code and image size of the synthetic night
STATION_ID = "XX0001"
WIDTH, HEIGHT = 640, 360

STATE_NAME = 'skyFitMR_latest.state'

# Beginning times given for the videos, which have no time in their names
TIME_1 = datetime.datetime(2026, 1, 2, 3, 4, 5, 678000)
TIME_2 = datetime.datetime(2026, 2, 3, 4, 5, 6)


@pytest.fixture(scope="module")
def qapp():
    """ The offscreen QApplication shared by the tests. """

    app = QtWidgets.QApplication.instance()
    if app is None:
        try:
            app = QtWidgets.QApplication([])
        except Exception as e:
            pytest.skip("No Qt application could be created: {}".format(e))

    return app


@pytest.fixture
def quietMessages(monkeypatch):
    """ Do not show the SkyFit2 message boxes, and answer questions with Yes. """

    monkeypatch.setattr(SF, "qmessagebox", lambda *a, **k: None)
    monkeypatch.setattr(CPC, "qmessagebox", lambda *a, **k: None)

    yes = QtWidgets.QMessageBox.StandardButton.Yes
    monkeypatch.setattr(QtWidgets.QMessageBox, "question", staticmethod(lambda *a, **k: yes))
    for name in ("warning", "information", "critical"):
        monkeypatch.setattr(QtWidgets.QMessageBox, name, staticmethod(lambda *a, **k: None))
    monkeypatch.setattr(QtWidgets.QMessageBox, "exec", lambda self: 0, raising=False)
    monkeypatch.setattr(QtWidgets.QMessageBox, "exec_", lambda self: 0, raising=False)


@pytest.fixture
def stationDir(tmp_path):
    """ A synthetic night folder with a config, a platepar, two FF files and two videos without a time in their names.
    """

    dir_path = str(tmp_path/STATION_ID)
    os.makedirs(dir_path)

    # The config template of RMS with the station code and the image size of the test
    with open(os.path.join(REPO_DIR, ".config")) as f:
        lines = f.read().splitlines()
    values = {'stationID': STATION_ID, 'width': WIDTH, 'height': HEIGHT, 'fps': 25.0}
    for i, line in enumerate(lines):
        name = line.split(':')[0].strip()
        if name in values:
            lines[i] = "{:s}: {}".format(name, values.pop(name))
    assert not values
    with open(os.path.join(dir_path, ".config"), 'w') as f:
        f.write("\n".join(lines) + "\n")

    # A platepar which looks at the zenith region
    pp = Platepar()
    pp.station_code = STATION_ID
    pp.lat, pp.lon, pp.elev = 43.0, -81.0, 300.0
    pp.X_res, pp.Y_res = WIDTH, HEIGHT
    pp.fov_h, pp.fov_v = 88.0, 47.0
    pp.F_scale = WIDTH/pp.fov_h
    pp.JD, pp.RA_d, pp.dec_d = 2461042.75, 120.0, 45.0
    pp.updateRefAltAz()
    pp.write(os.path.join(dir_path, "platepar_cmn2010.cal"))

    # Two FF files with a noisy background
    rng = np.random.RandomState(1)
    for second in (10, 20):
        ff = FFStruct()
        ff.nrows, ff.ncols, ff.nbits, ff.nframes, ff.first, ff.camno, ff.fps = HEIGHT, WIDTH, 8, 256, 0, STATION_ID, 25.0
        ff.starttime = "2026-01-02 03:04:{:02d}.000".format(second)
        ff.avepixel = rng.randint(28, 33, (HEIGHT, WIDTH)).astype(np.uint8)
        ff.maxpixel = ff.avepixel + 6
        ff.stdpixel = np.full((HEIGHT, WIDTH), 2, dtype=np.uint8)
        ff.maxframe = rng.randint(0, 256, (HEIGHT, WIDTH)).astype(np.uint8)
        FFfile.write(ff, dir_path, "FF_{:s}_20260102_0304{:02d}_000_0000000.fits".format(STATION_ID, second),
                     fmt='fits')

    for name in ("fireball.avi", "other.avi"):
        writer = cv2.VideoWriter(os.path.join(dir_path, name), cv2.VideoWriter_fourcc(*"MJPG"), 25.0, (WIDTH, HEIGHT))
        if not writer.isOpened():
            pytest.skip("OpenCV cannot write the test video")
        for i in range(12):
            writer.write(np.full((HEIGHT, WIDTH, 3), 20 + i, dtype=np.uint8))
        writer.release()

    return dir_path


@pytest.fixture
def openTool(qapp, stationDir, quietMessages):
    """ Function which opens SkyFit2 on an input of the station folder. The tools are closed after the test. """

    tools = []

    def _open(name="", **kwargs):
        """ Open an input, or a state file the way it is opened from the command line (without __init__). """

        if name.endswith(".state"):
            pt = SF.PlateTool.__new__(SF.PlateTool)
            super(SF.PlateTool, pt).__init__()
            tools.append(pt)
            pt.loadState(stationDir, name, **kwargs)

        else:
            config = cr.loadConfigFromDirectory('.config', stationDir)
            pt = SF.PlateTool(os.path.join(stationDir, name) if name else stationDir, config, **kwargs)
            tools.append(pt)

        qapp.processEvents()

        return pt

    yield _open

    for pt in tools:
        pt.close()
        pt.deleteLater()
    qapp.processEvents()


def removeBeginningTime(station_dir):
    """ Turn the saved state into one saved before the beginning time was kept in the state. """

    state = loadPickle(station_dir, STATE_NAME)
    state.pop('beginning_time', None)
    savePickle(state, station_dir, STATE_NAME)


def testStateKeepsBeginningTime(openTool, stationDir):
    """ A state of a video with a given beginning time opens again without giving it, with the same frame times. """

    pt = openTool("fireball.avi", beginning_time=TIME_1)
    frame_time = pt.img_handle.currentFrameTime(frame_no=5, dt_obj=True)
    pt.saveState()

    # Saving again keeps it too
    for _ in range(2):
        pt = openTool(STATE_NAME)
        assert pt.beginning_time == TIME_1
        assert pt.img_handle.beginning_datetime == TIME_1
        assert pt.img_handle.currentFrameTime(frame_no=5, dt_obj=True) == frame_time
        pt.saveState()


def testGivenBeginningTimeComesFirst(openTool, stationDir):
    """ The time given when the state is opened is used instead of the saved one (e.g. to correct it). """

    openTool("fireball.avi", beginning_time=TIME_1).saveState()

    pt = openTool(STATE_NAME, beginning_time=TIME_2)
    assert pt.beginning_time == TIME_2
    assert pt.img_handle.beginning_datetime == TIME_2


def testLoadStateFromSession(openTool, stationDir):
    """ A state loaded in a session on another video has its own beginning time. """

    openTool("fireball.avi", beginning_time=TIME_1).saveState()

    pt = openTool("other.avi", beginning_time=TIME_2)
    pt.loadState(stationDir, STATE_NAME)

    assert pt.img_handle.file_name == "fireball.avi"
    assert pt.beginning_time == TIME_1
    assert pt.img_handle.beginning_datetime == TIME_1


def testOldStateTakesTimeOfSessionOnSameInput(openTool, stationDir):
    """ A state without a beginning time takes the one of the session if it has the same video open. """

    pt = openTool("fireball.avi", beginning_time=TIME_1)
    pt.saveState()
    removeBeginningTime(stationDir)

    pt.loadState(stationDir, STATE_NAME)
    assert pt.beginning_time == TIME_1
    assert pt.img_handle.beginning_datetime == TIME_1


def testOldStateDoesNotTakeTimeOfOtherInput(openTool, stationDir):
    """ A state without a beginning time does not take the one of a session on another input. """

    openTool().saveState()
    removeBeginningTime(stationDir)

    pt = openTool("other.avi", beginning_time=TIME_2)
    pt.loadState(stationDir, STATE_NAME)

    assert pt.img_handle.input_type == 'ff'
    assert pt.beginning_time is None


def testOtherFolderDropsBeginningTime(openTool, stationDir):
    """ The time given for a video is not kept (and saved in a state) for a folder opened after it. """

    pt = openTool("fireball.avi", beginning_time=TIME_1)

    assert pt.changeStation(stationDir)
    assert pt.img_handle.input_type == 'ff'
    assert pt.beginning_time is None


def testOldStateWithItsImageHandle(openTool, stationDir):
    """ A state which still has its image handle, as the ones saved by earlier versions on a folder of images, can be
        opened. """

    pt = openTool()
    pt.saveState()
    state = loadPickle(stationDir, STATE_NAME)
    assert 'img_handle' not in state
    state['img_handle'] = pt.img_handle
    savePickle(state, stationDir, STATE_NAME)

    pt = openTool(STATE_NAME)
    assert pt.img_handle.input_type == 'ff'
    assert pt.img.data.shape == (WIDTH, HEIGHT)


def testOldStateKeepsRollingShutterTiming(openTool, stationDir):
    """ A state saved before the readout time could be set keeps the correction it was measured with: the row of the
        pick over the height of the image, in frames. """

    # A state of a rolling shutter camera, without the option
    pt = openTool("fireball.avi", beginning_time=TIME_1)
    pt.config.deinterlace_order = -1
    pt.saveState()
    state = loadPickle(stationDir, STATE_NAME)
    del state['config'].rolling_shutter_readout
    savePickle(state, stationDir, STATE_NAME)

    # The timing is the same after opening it, and after saving and opening it again
    for _ in range(2):
        pt = openTool(STATE_NAME, beginning_time=TIME_1)
        assert pt.config.deinterlace_order == -1
        for row in (0.0, 90.0, 350.0):
            frame = pt.getRollingShutterCorrectedFrameNo(5, {'y_centroid': row})
            assert frame == pytest.approx(5 + row/HEIGHT, abs=1e-9)
        pt.saveState()
