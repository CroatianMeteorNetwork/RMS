"""
Tests of the times of a SkyFit2 state file.

- The beginning time given for a video without a time in its name (-t) was not saved in the state, so the state could
  not be opened again without giving it. It is saved now, a time given when the state is opened comes first, and the
  time of a session is not used for a state of another input.
- A state saved before the readout time of the rolling shutter could be set was measured with the correction over the
  whole frame, and keeps it.

The tests run offscreen on a copy of the example station AU000A, and are skipped when Qt is not available.
"""

import datetime
import os
import shutil
import tarfile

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
from RMS.Pickling import loadPickle, savePickle


REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATIONS_ARCHIVE = os.path.join(REPO_DIR, "Tests", "ExampleStationData", "stations.tar.bz2")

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


@pytest.fixture(scope="module")
def stationArchive(tmp_path_factory):
    """ The example station AU000A, extracted once per module. """

    if not os.path.isfile(STATIONS_ARCHIVE):
        pytest.skip("The example station archive is missing")

    out_dir = str(tmp_path_factory.mktemp("stations"))
    with tarfile.open(STATIONS_ARCHIVE, "r:bz2") as tar:
        members = [m for m in tar.getmembers() if m.name.startswith("Stations/AU000A")]
        tar.extractall(out_dir, members=members)

    return os.path.join(out_dir, "Stations", "AU000A")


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
def stationDir(stationArchive, tmp_path):
    """ A copy of the example station with two videos without a time in their names. """

    dir_path = str(tmp_path/"AU000A")
    shutil.copytree(stationArchive, dir_path)

    for name in ("fireball.avi", "other.avi"):
        writer = cv2.VideoWriter(os.path.join(dir_path, name), cv2.VideoWriter_fourcc(*"MJPG"), 25.0, (1280, 720))
        if not writer.isOpened():
            pytest.skip("OpenCV cannot write the test video")
        for i in range(12):
            writer.write(np.full((720, 1280, 3), 20 + i, dtype=np.uint8))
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
        for row in (0.0, 180.0, 700.0):
            frame = pt.getRollingShutterCorrectedFrameNo(5, {'y_centroid': row})
            assert frame == pytest.approx(5 + row/720.0, abs=1e-9)
        pt.saveState()
