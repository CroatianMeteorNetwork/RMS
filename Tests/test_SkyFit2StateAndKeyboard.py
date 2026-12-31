"""
Tests of loading SkyFit2 state files and of the keyboard edits of the platepar.

- A state file saved by an older version of SkyFit2 (e.g. master) lacks the attributes and the config options added
  since, and crashed on load (e.g. AttributeError on platepar_modified or _show_calibration_dialog_on_start).
- A state file restored the mask brush and draw flags without their buttons, so a state saved with the brush on
  left the brush painting with its button unchecked.
- CTRL + 7 set a distortion type index past the end of the list (IndexError), and CTRL + 1 and CTRL + 2 also ran
  the plain 1 and 2 keys, which moved the X offset of the new distortion model by 0.5 px.
- The keyboard edits of the platepar (WASD, Q/E, the scale, the digit keys) did not mark it as modified, so the
  File Manager did not warn about the unsaved platepar when the station was changed.
- Keys 1-4 moved the offsets of the polynomial models only: on a radial model they moved the distortion centre
  by ~320 px or edited unused or other terms (aspect, asymmetry with a forced centre). They now move the
  distortion centre of every model by half a pixel times the key increment, and keys 5-8 only edit the
  polynomial models.

The tests run offscreen on a copy of the example station AU000A, and are skipped when Qt is not available.
"""

import copy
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
from RMS.Pickling import loadPickle, savePickle


REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATIONS_ARCHIVE = os.path.join(REPO_DIR, "Tests", "ExampleStationData", "stations.tar.bz2")


# Attributes of PlateTool.__init__ which are not in the state files saved by master
NEW_STATE_ATTRIBUTES = [
    "_file_manager_custom_locations", "_original_band_ratios", "_original_catalog_file", "_original_config_gamma",
    "_show_calibration_dialog_on_start", "_show_file_manager_on_start", "apparent_mag_corr_enabled",
    "auto_compute_sattracks", "camera_fps", "closest_planet_indx", "dark_source_path", "fig_astrometry",
    "fig_photometry", "flat_image_data", "flat_source_path", "frame_times_path", "geo_marker_scale",
    "label_mag_limit", "last_mask_dir", "mask_brush_erasing", "mask_brush_last_pos", "mask_brush_max_undo",
    "mask_brush_mode", "mask_brush_painting", "mask_brush_radius", "mask_brush_stroke_history",
    "mask_current_polygon", "mask_dragging_vertex", "mask_draw_mode", "mask_paint_layer", "mask_polygons",
    "mask_source_path", "mask_use_flat_background", "override_gamma", "override_intensity_threshold",
    "override_max_feature_ratio", "override_max_stars", "override_neighborhood_size",
    "override_roundness_threshold", "override_segment_radius", "platepar_modified", "selected_stars_visible",
    "show_constellations", "show_spectral_type", "show_star_names", "star_detection_override_data",
    "star_detection_override_enabled", "startup_mask",
]

# Some of the config options which are not in the config of a state file saved by master
NEW_CONFIG_OPTIONS = ["frame_time_offset", "rolling_shutter_readout", "platepar_distortion_type", "video_crop"]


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
def stationDir(stationArchive, tmp_path):
    """ A fresh copy of the example station for each test. """

    dir_path = str(tmp_path / "AU000A")
    shutil.copytree(stationArchive, dir_path)

    return dir_path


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
def plateTool(qapp, stationDir, quietMessages):
    """ A SkyFit2 PlateTool on a fresh copy of the example station. """

    config = cr.loadConfigFromDirectory('.config', stationDir)
    pt = SF.PlateTool(stationDir, config)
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


###################################################################################################
# STATE FILES
###################################################################################################

def testLoadOldStateFile(plateTool, stationDir, qapp):
    """ A state file without the attributes and the config options added since master loads at startup and can
        be used. """

    # Save a state and remove what master does not save
    plateTool.saveState()
    state = loadPickle(stationDir, 'skyFitMR_latest.state')
    for key in NEW_STATE_ATTRIBUTES:
        state.pop(key, None)
    for option in NEW_CONFIG_OPTIONS:
        delattr(state['config'], option)
    del state['config'].catalog_mag_limit_configured
    state['config'].catalog_mag_limit = 8.5
    savePickle(state, stationDir, 'old.state')

    # Load it the way SkyFit2 does it for a state file given on the command line (without __init__)
    pt = SF.PlateTool.__new__(SF.PlateTool)
    super(SF.PlateTool, pt).__init__()
    pt.loadState(stationDir, 'old.state')
    qapp.processEvents()

    # The new attributes have their defaults, and the config options the default config values
    assert pt.platepar_modified is False
    assert pt.override_intensity_threshold == pt.config.intensity_threshold
    default_config = cr.Config()
    for option in NEW_CONFIG_OPTIONS:
        assert getattr(pt.config, option) == getattr(default_config, option)

    # The limiting magnitude of the config file is the one of the state
    assert pt.config.catalog_mag_limit_configured == 8.5

    # The parts which read them work
    pt.updateFileManagerButton()
    pt.isConfigModified()
    pt.updateCalstars()
    pt.nextImg()
    pt.changeMode('manualreduction')
    pt.changeMode('skyfit')

    # Close the tool loaded from the state
    pt.close()
    pt.deleteLater()
    qapp.processEvents()


def testLoadStateMidSessionResetsMaskModes(plateTool, stationDir, qapp):
    """ Loading a state saved with the mask brush on leaves no brush flags without their button. """

    # The Mask tab
    pt = plateTool
    tab = pt.tab
    mask_idx = tab.indexOf(tab.mask)

    # Paint with the brush on the Mask tab and save the state in the middle of the stroke
    tab.setCurrentIndex(mask_idx)
    tab.onTabBarClicked(mask_idx)
    tab.mask.brush_button.setChecked(True)
    pt.toggleMaskBrushMode()
    pt.brushStrokeBegin()
    pt.brushPaintAt(300, 300)
    pt.saveState()

    # Leave the Mask tab, then load the state
    tab.setCurrentIndex(0)
    tab.onTabBarClicked(0)
    pt.loadState(stationDir, 'skyFitMR_latest.state')
    qapp.processEvents()

    # The brush is off, with its button, and the image can be panned again outside of the Mask tab
    assert not pt.mask_brush_mode
    assert not pt.mask_brush_painting
    assert not tab.mask.brush_button.isChecked()
    assert pt.img_frame.panning_enabled == (tab.currentIndex() != mask_idx)


###################################################################################################
# KEYBOARD
###################################################################################################

@pytest.mark.parametrize("digit, dist_type", [(1, "poly3+radial"), (2, "poly3+radial3"), (3, "radial3-odd"),
                                              (4, "radial5-odd"), (5, "radial7-odd"), (6, "radial9-odd"),
                                              (7, None), (8, None), (0, None)])
def testCtrlDigitDistortionShortcuts(plateTool, monkeypatch, digit, dist_type):
    """ CTRL + 1..6 set the distortion type listed in the Help and nothing else; the other CTRL + digit keys do
        nothing (no IndexError, no edit of the distortion coefficients). """

    # Start from a model which none of the keys sets
    pt = plateTool
    pt.platepar.setDistortionType("radial5-all")
    before = copy.deepcopy(pt.platepar)

    pressKey(pt, monkeypatch, getattr(QtCore.Qt.Key, "Key_{:d}".format(digit)),
             QtCore.Qt.KeyboardModifier.ControlModifier)

    # Unbound keys leave the platepar as it was
    if dist_type is None:
        expected = before

    # The bound keys set a fresh model of the type
    else:
        expected = copy.deepcopy(before)
        expected.setDistortionType(dist_type)

        assert pt.dist_type_index == pt.platepar.distortion_type_list.index(dist_type)
        assert pt.platepar_modified

    # No coefficient and no extinction edits by the plain digit keys
    assert pt.platepar.distortion_type == expected.distortion_type
    for name in ("x_poly_fwd", "x_poly_rev", "y_poly_fwd", "y_poly_rev"):
        assert np.array_equal(getattr(pt.platepar, name), getattr(expected, name))
    assert pt.platepar.extinction_scale == expected.extinction_scale


@pytest.mark.parametrize("key_name", ["Key_W", "Key_A", "Key_S", "Key_D", "Key_Q", "Key_E", "Key_Up", "Key_Down",
                                      "Key_1", "Key_4", "Key_5", "Key_8", "Key_9", "Key_G"])
def testKeyboardEditMarksPlateparModified(plateTool, monkeypatch, key_name):
    """ Keyboard edits of the platepar mark it as modified (unsaved in the File Manager). """

    # Start from a saved platepar in the SkyFit mode
    pt = plateTool
    assert pt.mode == 'skyfit'
    pt.platepar_modified = False

    # G (equal aspect) is a radial model option, 5-8 edit the terms of the polynomial models
    if key_name == "Key_G":
        pt.platepar.setDistortionType("radial5-odd")
    elif key_name in ("Key_5", "Key_8"):
        pt.platepar.setDistortionType("poly3+radial")

    pressKey(pt, monkeypatch, getattr(QtCore.Qt.Key, key_name))

    assert pt.platepar_modified


@pytest.mark.parametrize("key_name, modifier_name", [("Key_M", "NoModifier"), ("Key_H", "NoModifier"),
                                                      ("Key_Right", "NoModifier"), ("Key_Left", "NoModifier"),
                                                      ("Key_Plus", "NoModifier"), ("Key_U", "ControlModifier"),
                                                      ("Key_Space", "ShiftModifier")])
def testKeyboardViewKeysKeepPlateparUnmodified(plateTool, monkeypatch, key_name, modifier_name):
    """ Keys which do not edit the platepar do not mark it as modified, also those which derive RA/Dec again from
        the pointing (the jump to the next star). """

    # Start from a saved platepar
    pt = plateTool
    pt.platepar_modified = False

    pressKey(pt, monkeypatch, getattr(QtCore.Qt.Key, key_name),
             getattr(QtCore.Qt.KeyboardModifier, modifier_name))

    assert not pt.platepar_modified


def testPlateparFingerprintTolerance():
    """ Float rounding and the 0/360 deg wrap are not changes of the platepar, a real nudge is. """

    # Fingerprints which differ only in the azimuth
    fingerprint = lambda az: ((az, 45.0, 10.0, 0.0, 14.5, "radial5-odd"), (np.zeros(3),))

    assert not SF.PlateTool._plateparFingerprintsDiffer(fingerprint(359.9999999999999), fingerprint(0.0))
    assert not SF.PlateTool._plateparFingerprintsDiffer(fingerprint(120.0), fingerprint(120.0 + 1e-13))
    assert SF.PlateTool._plateparFingerprintsDiffer(fingerprint(120.0), fingerprint(120.001))


def testHelpListsTheCtrlDigitDistortionTypes():
    """ The keyboard reference of the Help lists the CTRL + digit distortion types in the order of the keys. """

    from types import SimpleNamespace

    import RMS.Routines.SkyFitHelp as SkyFitHelp

    # The page of the SkyFit shortcuts
    page = SkyFitHelp._topic_shortcuts_skyfit(SimpleNamespace(ctrl_label="CTRL"))

    # CTRL + 1..N, with the two poly3 types and the odd radial orders
    names = [name for _, name in SF.CTRL_DIGIT_DISTORTION_TYPES]
    assert "CTRL + 1..{:d}".format(len(names)) in page
    assert names[:2] == ["poly3+radial", "poly3+radial3"]
    assert names[2:] == ["radial{:d}-odd".format(order) for order in (3, 5, 7, 9)]
    assert "poly3+radial, poly3+radial3, radial3/5/7/9" in page


###################################################################################################
# DISTORTION CENTRE KEYS
###################################################################################################

def _distortionCentrePx(pp):
    """ The distortion centre (or the offsets of a polynomial model) of a platepar in pixels. """

    if pp.distortion_type.startswith("radial"):
        return pp.x_poly_fwd[0]*pp.X_res/2.0, pp.x_poly_fwd[1]*pp.Y_res/2.0, \
            pp.x_poly_rev[0]*pp.X_res/2.0, pp.x_poly_rev[1]*pp.Y_res/2.0

    return pp.x_poly_fwd[0], pp.y_poly_fwd[0], pp.x_poly_rev[0], pp.y_poly_rev[0]


@pytest.mark.parametrize("dist_type", ["poly3+radial", "poly3+radial5", "radial3-odd", "radial5-odd",
                                       "radial7-odd", "radial9-odd", "radial4-all"])
@pytest.mark.parametrize("key_name, dx, dy", [("Key_1", 0.5, 0.0), ("Key_2", -0.5, 0.0), ("Key_3", 0.0, 0.5),
                                               ("Key_4", 0.0, -0.5)])
def testDigitKeysMoveTheDistortionCentreOfEveryModel(plateTool, monkeypatch, dist_type, key_name, dx, dy):
    """ Keys 1/2 move the distortion centre right/left and 3/4 down/up by half a pixel times the key increment, in
        the units of each distortion model, and change nothing else. """

    pt = plateTool
    pt.platepar.setDistortionType(dist_type)
    pt.platepar.force_distortion_centre = False
    pt.platepar.setDistortionType(dist_type)
    before = copy.deepcopy(pt.platepar)
    centre_before = _distortionCentrePx(before)

    pressKey(pt, monkeypatch, getattr(QtCore.Qt.Key, key_name))

    # The centre moved by the step in pixels, in both the forward and the reverse model
    centre_after = _distortionCentrePx(pt.platepar)
    assert np.allclose(np.array(centre_after) - np.array(centre_before), [dx, dy, dx, dy], atol=1e-9)

    # Nothing else in the coefficients changed
    for name in ("x_poly_fwd", "x_poly_rev", "y_poly_fwd", "y_poly_rev"):
        a, b = np.array(getattr(before, name)), np.array(getattr(pt.platepar, name))
        if dist_type.startswith("radial"):
            skip = [0, 1] if name.startswith("x_") else []
        else:
            skip = [0]
        keep = [i for i in range(len(a)) if i not in skip]
        assert np.array_equal(a[keep], b[keep])

    assert pt.platepar_modified


def testDistortionCentreStepFollowsTheKeyIncrement(plateTool, monkeypatch):
    """ The step is half a pixel times the key increment (+/- keys). """

    pt = plateTool
    pt.platepar.setDistortionType("radial7-odd")
    pt.key_increment = 10.0
    x_before = pt.platepar.x_poly_fwd[0]*pt.platepar.X_res/2.0

    pressKey(pt, monkeypatch, QtCore.Qt.Key.Key_1)

    assert pt.platepar.x_poly_fwd[0]*pt.platepar.X_res/2.0 - x_before == pytest.approx(5.0)


@pytest.mark.parametrize("key_name", ["Key_1", "Key_2", "Key_3", "Key_4", "Key_5", "Key_6", "Key_7", "Key_8"])
def testForcedCentreAndRadialModelsKeepTheCoefficients(plateTool, monkeypatch, key_name):
    """ With the distortion centre forced to the image centre there is no centre to move, so 1-4 change nothing
        (they used to edit the aspect and asymmetry terms); keys 5-8 edit the polynomial terms only, so on a radial
        model they change nothing either. """

    pt = plateTool
    pt.platepar.setDistortionType("radial5-odd")
    pt.platepar.force_distortion_centre = True
    pt.platepar.setDistortionType("radial5-odd")
    before = copy.deepcopy(pt.platepar)

    pressKey(pt, monkeypatch, getattr(QtCore.Qt.Key, key_name))

    for name in ("x_poly_fwd", "x_poly_rev", "y_poly_fwd", "y_poly_rev"):
        assert np.array_equal(getattr(pt.platepar, name), getattr(before, name))


def testHelpDescribesTheDistortionCentreKeys():
    """ The keyboard reference says that 1-4 move the distortion centre of any model. """

    import RMS.Routines.SkyFitHelp as SH

    import inspect
    source = inspect.getsource(SH)
    assert "Distortion centre right / left, down / up" in source
