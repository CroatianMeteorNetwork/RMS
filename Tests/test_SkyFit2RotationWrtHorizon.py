"""
Tests of the rotation w.r.t. the horizon which SkyFit2 stores in the platepar (rotation_from_horiz).

The stored rotation is applied again whenever the pointing is moved with the rotation kept: the jump to the next
star (CTRL + U), WASD, the az/alt boxes and the station location. The digit keys 1-8, Up/Down, the distortion type
and flag keys, the scale and distortion boxes, the asymmetry box and the restore of the defaults change the plate
without updating it, so the next CTRL + U turned the plate (by 44 deg after the key 1 on a radial7-odd plate). The
tests check that after every such edit the stored rotation (and the Rot horiz box) is the rotation of the plate,
and that the moves which keep the rotation then keep it.

The tests run offscreen on a copy of the example station AU000A (a radial9-odd plate), and are skipped when Qt is
not available.
"""

import os
import shutil
import tarfile

import numpy as np
import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

pytest.importorskip("pyqtgraph")

try:
    import Utils.SkyFit2 as SF
except SystemExit:
    pytest.skip("SkyFit2 could not import its Qt dependencies", allow_module_level=True)

from pyqtgraph.Qt import QtCore, QtGui, QtWidgets

import RMS.ConfigReader as cr
import RMS.Routines.CustomPyqtgraphClasses as CPC
from RMS.Astrometry.ApplyAstrometry import rotationWrtHorizon
from RMS.Pickling import loadPickle, savePickle


REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATIONS_ARCHIVE = os.path.join(REPO_DIR, "Tests", "ExampleStationData", "stations.tar.bz2")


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
def plateTool(qapp, stationArchive, tmp_path, monkeypatch):
    """ A SkyFit2 PlateTool on a fresh copy of the example station, with no message boxes. """

    # A fresh copy of the station for each test
    dir_path = str(tmp_path / "AU000A")
    shutil.copytree(stationArchive, dir_path)

    # Do not show the message boxes
    monkeypatch.setattr(SF, "qmessagebox", lambda *a, **k: None)
    monkeypatch.setattr(CPC, "qmessagebox", lambda *a, **k: None)

    config = cr.loadConfigFromDirectory('.config', dir_path)
    pt = SF.PlateTool(dir_path, config)
    qapp.processEvents()

    yield pt

    pt.close()
    pt.deleteLater()
    qapp.processEvents()


def pressKey(pt, monkeypatch, key, modifier=None):
    """ Send a key press to the plate tool, with the given modifier held down.

    Arguments:
        pt: [PlateTool] The plate tool.
        monkeypatch: [MonkeyPatch] Used to report the modifier, which keyPressEvent reads from the application.
        key: [Qt.Key] Key to press.

    Keyword arguments:
        modifier: [Qt.KeyboardModifier] Modifier held down. None (default) for no modifier.
    """

    # No modifier by default
    if modifier is None:
        modifier = QtCore.Qt.KeyboardModifier.NoModifier

    # keyPressEvent reads the modifiers from the application, not from the event
    monkeypatch.setattr(QtWidgets.QApplication, "keyboardModifiers", staticmethod(lambda: modifier))
    monkeypatch.setattr(QtWidgets.QApplication, "queryKeyboardModifiers", staticmethod(lambda: modifier))

    # Press the key
    event = QtGui.QKeyEvent(QtCore.QEvent.Type.KeyPress, key, modifier)
    pt.keyPressEvent(event)


def angleDiff(a, b):
    """ Difference of two angles in degrees, wrapped to [-180, 180). """

    return (a - b + 180)%360 - 180


def assertRotationInSync(pt):
    """ The stored rotation w.r.t. the horizon and the Rot horiz box are the rotation of the plate. """

    actual = rotationWrtHorizon(pt.platepar)

    assert abs(angleDiff(pt.platepar.rotation_from_horiz, actual)) < 1e-9
    assert abs(angleDiff(pt.tab.param_manager.rotation_from_horiz.value(), actual)) < 1e-6


###################################################################################################
# KEYBOARD
###################################################################################################

@pytest.mark.parametrize("key_name, modifier_name", [
    ("Key_1", "NoModifier"), ("Key_2", "NoModifier"), ("Key_5", "NoModifier"), ("Key_6", "NoModifier"),
    ("Key_Up", "NoModifier"), ("Key_Down", "NoModifier"), ("Key_B", "NoModifier"), ("Key_3", "ControlModifier")])
def testKeyEditKeepsRotationInSync(plateTool, monkeypatch, key_name, modifier_name):
    """ After a key which edits the distortion, the scale or the distortion type, the stored rotation is the
        rotation of the plate, and CTRL + U (no move of the pointing) leaves the plate as it is. """

    pt = plateTool

    # The edit
    pressKey(pt, monkeypatch, getattr(QtCore.Qt.Key, key_name),
             getattr(QtCore.Qt.KeyboardModifier, modifier_name))

    assertRotationInSync(pt)

    # The jump to the next star does not turn the plate
    pos_angle_before = pt.platepar.pos_angle_ref
    pressKey(pt, monkeypatch, QtCore.Qt.Key.Key_U, QtCore.Qt.KeyboardModifier.ControlModifier)

    assert abs(angleDiff(pt.platepar.pos_angle_ref, pos_angle_before)) < 1e-6


def testMovesAfterDistortionKeyKeepHorizonRotation(plateTool, monkeypatch):
    """ After the key 1 (the distortion centre), CTRL + U, D and the az box keep the rotation of the plate w.r.t.
        the horizon. """

    pt = plateTool
    pm = pt.tab.param_manager

    # Move the distortion centre
    pressKey(pt, monkeypatch, QtCore.Qt.Key.Key_1)
    rotation = rotationWrtHorizon(pt.platepar)

    # Jump to the next star
    pressKey(pt, monkeypatch, QtCore.Qt.Key.Key_U, QtCore.Qt.KeyboardModifier.ControlModifier)
    assert abs(angleDiff(rotationWrtHorizon(pt.platepar), rotation)) < 1e-6

    # Pan right (the position angle is solved numerically for the new pointing, to about 1e-4 deg)
    pressKey(pt, monkeypatch, QtCore.Qt.Key.Key_D)
    assert abs(angleDiff(rotationWrtHorizon(pt.platepar), rotation)) < 1e-3

    # Enter the azimuth of the box again
    pm.az_centre.setValue(pt.platepar.az_centre)
    pm.onAzChanged()
    assert abs(angleDiff(rotationWrtHorizon(pt.platepar), rotation)) < 1e-3


def testKeysWhichSetTheRotationKeepIt(plateTool, monkeypatch):
    """ The keys which set the rotation themselves keep their value: V keeps the rotation which was entered (it
        is not replaced by the rotation computed back from the position angle). A guard: this already worked. """

    pt = plateTool

    # Enter a FOV centre with a rotation of 12.3 deg
    monkeypatch.setattr(pt, "getFOVcentre", lambda: (pt.platepar.RA_d + 1.0, pt.platepar.dec_d, 12.3, "none"))
    pressKey(pt, monkeypatch, QtCore.Qt.Key.Key_V)

    assert pt.platepar.rotation_from_horiz == 12.3


###################################################################################################
# FIT PARAMETERS TAB
###################################################################################################

def testScaleBoxKeepsRotationInSync(plateTool):
    """ A new scale in the box updates the stored rotation and the Rot horiz box. """

    pt = plateTool
    pm = pt.tab.param_manager

    pm.F_scale.setValue(pm.F_scale.value()*1.05)
    pm.onScaleChanged()

    assertRotationInSync(pt)


def testDistortionBoxKeepsRotationInSync(plateTool):
    """ A new distortion coefficient (the table writes it into the platepar and emits the signal) updates the
        stored rotation. """

    pt = plateTool

    pt.platepar.x_poly_fwd[0] += 0.1
    pt.platepar.x_poly_rev[0] += 0.1
    pt.tab.param_manager.onFitParametersChanged()

    assertRotationInSync(pt)


def testAsymmetryBoxKeepsRotationInSync(plateTool):
    """ Turning the asymmetry correction off updates the stored rotation (the box was not connected). """

    pt = plateTool
    pm = pt.tab.param_manager
    assert pt.platepar.asymmetry_corr

    pm.asymmetryCorr.setChecked(False)
    pm.onAsymmetryCorrToggled()

    assert not pt.platepar.asymmetry_corr
    assertRotationInSync(pt)


def testRestoreDefaultsKeepsRotationInSync(plateTool):
    """ Restoring the default model of the Fit Parameters tab updates the stored rotation (the button was not
        connected). """

    pt = plateTool
    pm = pt.tab.param_manager

    # A model other than the default one
    pt.platepar.setDistortionType("poly3+radial")
    pt.platepar.x_poly_fwd[1] = 1.0
    pt.platepar.x_poly_rev[1] = 1.0
    pt.platepar.rotation_from_horiz = rotationWrtHorizon(pt.platepar)
    pm.updatePlatepar()

    pm.onRestoreDefaults()

    assert pt.platepar.distortion_type != "poly3+radial"
    assertRotationInSync(pt)


###################################################################################################
# STATE FILES
###################################################################################################

def testStateWithOldRotationLoadsInSync(plateTool, qapp):
    """ A state saved by an older version with the rotation from before an edit of the plate loads with the
        rotation of the plate. """

    pt = plateTool

    # A state whose stored rotation is 10 deg off the plate
    pt.saveState()
    state = loadPickle(pt.dir_path, 'skyFitMR_latest.state')
    state['platepar'].rotation_from_horiz += 10.0
    savePickle(state, pt.dir_path, 'old_rotation.state')

    pt.loadState(pt.dir_path, 'old_rotation.state')
    qapp.processEvents()

    assertRotationInSync(pt)
