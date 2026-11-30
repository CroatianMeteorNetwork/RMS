"""
Tests of loading SkyFit2 state files.

- A state file saved by an older version of SkyFit2 (e.g. master) lacks the attributes and the config options added
  since, and crashed on load (e.g. AttributeError on platepar_modified or _show_calibration_dialog_on_start).
- A state file restored the mask brush and draw flags without their buttons, so a state saved with the brush on
  left the brush painting with its button unchecked.

The tests run offscreen on a copy of the example station AU000A, and are skipped when Qt is not available.
"""

import os
import shutil
import tarfile

import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

pytest.importorskip("pyqtgraph")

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
