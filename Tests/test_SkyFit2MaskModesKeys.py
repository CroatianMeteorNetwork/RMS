""" Tests of the SkyFit2 mask editor, the mode and tab switches and the keyboard handling.

- A mask of another size than the image was decomposed into polygons at the size of the file, while only the paint
  layer was resampled to the image, so the overlay, the saved mask and the mask of the star detection disagreed.
- The editor treated the gray pixels of a mask as masked, while RMS only masks the pixels equal to 0, and Invert
  also masked the holes of the masked regions (and simplified the result), so it was not an exact inversion.
- A mode switch reopened the old tab index, which is another tab after the tabs of the mode were rebuilt, without
  the tab change logic: from the Mask tab the brush mode, the brush cursor and the panning lock stayed on in the
  other mode.
- The ManualReduction button was enabled on an empty start (no data), and pressing it raised on the missing image
  and left the GUI half switched.
- Opening the Help (Help menu, SHIFT + F1, the help buttons) set the tab directly without the tab change logic, so
  from the Mask tab the brush mode and the panning lock stayed on.
- Changing the image on the Mask tab replaced the flat shown as the background of the mask editing with the image.
- CTRL + Z on the Mask tab with no brush stroke to undo went on to the SkyFit shortcut and fitted the plate.
- The arrow keys were taken from a focused slider, combo box or list (e.g. an open combo box popup) for the image
  navigation and the scale; only the spin boxes kept them.

The mask editor tests run on a stand-in with the mask methods of PlateTool and no GUI. The other tests run offscreen
on a SkyFit2 PlateTool on a copy of the example station AU000A.
"""

from __future__ import print_function, division, absolute_import

import os
import shutil
import tarfile
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')


# Image size (px) of the data in the mask editor tests
IMG_WIDTH = 320
IMG_HEIGHT = 180

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATIONS_ARCHIVE = os.path.join(REPO_DIR, "Tests", "ExampleStationData", "stations.tar.bz2")


@pytest.fixture(scope="module")
def qapp():
    """ The offscreen QApplication shared by the tests, skipped when Qt or pyqtgraph are not available. """

    pg = pytest.importorskip("pyqtgraph")

    app = pg.Qt.QtWidgets.QApplication.instance()
    if app is None:
        try:
            app = pg.Qt.QtWidgets.QApplication([])
        except Exception as e:
            pytest.skip("No Qt application could be created: {}".format(e))

    return app


@pytest.fixture(scope="module")
def skyfit2(qapp):
    """ The SkyFit2 module, skipped when it cannot import its Qt dependencies. """

    try:
        import Utils.SkyFit2 as SF
    except SystemExit:
        pytest.skip("SkyFit2 could not import its Qt dependencies")

    return SF


@pytest.fixture
def maskEditor(skyfit2):
    """ A stand-in with the mask editor methods of PlateTool and no GUI, on an image of IMG_WIDTH x IMG_HEIGHT. """

    PlateTool = skyfit2.PlateTool

    # The mask editor methods under test, taken from PlateTool
    class MaskEditor(object):
        loadMaskImage = PlateTool.loadMaskImage
        generateMaskImage = PlateTool.generateMaskImage
        invertMaskPolygons = PlateTool.invertMaskPolygons

        # The GUI updates are not needed
        def updateMaskDisplay(self):
            return None

        def _updateMaskStatus(self):
            return None

    pt = MaskEditor()
    pt.mask = None
    pt.mask_polygons = []
    pt.mask_current_polygon = []
    pt.mask_paint_layer = None
    pt.mask_brush_stroke_history = []

    # The image data is indexed as (x, y)
    pt.img = SimpleNamespace(data=np.zeros((IMG_WIDTH, IMG_HEIGHT), dtype=np.uint8))

    # The Mask tab only records what it is told
    pt.tab = SimpleNamespace(mask=SimpleNamespace(setUndoEnabled=lambda enabled: None,
                                                  setUnsaved=lambda unsaved: None))

    return pt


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

    dir_path = str(tmp_path/"AU000A")
    shutil.copytree(stationArchive, dir_path)

    return dir_path


@pytest.fixture
def quietMessages(skyfit2, monkeypatch):
    """ Do not show the SkyFit2 message boxes, and answer questions with Yes. """

    import RMS.Routines.CustomPyqtgraphClasses as CPC
    QtWidgets = skyfit2.QtWidgets

    monkeypatch.setattr(skyfit2, "qmessagebox", lambda *a, **k: None)
    monkeypatch.setattr(CPC, "qmessagebox", lambda *a, **k: None)

    yes = QtWidgets.QMessageBox.StandardButton.Yes
    monkeypatch.setattr(QtWidgets.QMessageBox, "question", staticmethod(lambda *a, **k: yes))
    for name in ("warning", "information", "critical"):
        monkeypatch.setattr(QtWidgets.QMessageBox, name, staticmethod(lambda *a, **k: None))


@pytest.fixture
def plateTool(qapp, skyfit2, stationDir, quietMessages):
    """ A SkyFit2 PlateTool on a fresh copy of the example station, shown offscreen. """

    import RMS.ConfigReader as cr

    config = cr.loadConfigFromDirectory('.config', stationDir)
    pt = skyfit2.PlateTool(stationDir, config)
    pt.show()
    qapp.processEvents()

    yield pt

    pt.close()
    pt.deleteLater()
    qapp.processEvents()


def openMaskTab(pt):
    """ Open the Mask tab the way a click on its tab does.

    Arguments:
        pt: [PlateTool] The plate tool.
    """

    mask_index = pt.tab.indexOf(pt.tab.mask)
    pt.tab.setCurrentIndex(mask_index)
    pt.tab.onTabBarClicked(mask_index)


def pressKey(pt, monkeypatch, key, modifier=None):
    """ Send a key press to the plate tool, with the given modifier held down.

    Arguments:
        pt: [PlateTool] The plate tool.
        monkeypatch: [MonkeyPatch] Used to report the modifier, which keyPressEvent reads from the application.
        key: [Qt.Key] Key to press.

    Keyword arguments:
        modifier: [Qt.KeyboardModifier] Modifier held down. None (default) for no modifier.
    """

    from pyqtgraph.Qt import QtCore, QtGui, QtWidgets

    # No modifier by default
    if modifier is None:
        modifier = QtCore.Qt.KeyboardModifier.NoModifier

    # keyPressEvent reads the modifiers from the application, not from the event
    monkeypatch.setattr(QtWidgets.QApplication, "keyboardModifiers", staticmethod(lambda: modifier))
    monkeypatch.setattr(QtWidgets.QApplication, "queryKeyboardModifiers", staticmethod(lambda: modifier))

    # Press the key
    event = QtGui.QKeyEvent(QtCore.QEvent.Type.KeyPress, key, modifier)
    pt.keyPressEvent(event)


def startBrush(pt):
    """ Turn the mask brush on the way its button does.

    Arguments:
        pt: [PlateTool] The plate tool.
    """

    pt.tab.mask.brush_button.setChecked(True)
    pt.toggleMaskBrushMode()


###################################################################################################
# MASK EDITOR
###################################################################################################

def testMaskOfAnotherSizeIsResizedBeforeDecomposing(maskEditor):
    """ A mask of half the image size is resized to the image, and the edited mask (polygons and paint layer),
        the mask used by the star detection and the resized raster are the same. """

    pt = maskEditor

    # A mask of half the size, with a rectangle whose edges do not fall on even pixels
    mask_img = np.full((IMG_HEIGHT//2, IMG_WIDTH//2), 255, dtype=np.uint8)
    mask_img[11:52, 21:73] = 0
    expected = cv2.resize(mask_img, (IMG_WIDTH, IMG_HEIGHT), interpolation=cv2.INTER_NEAREST)

    pt.loadMaskImage(mask_img)

    # The polygons alone already cover the resized rectangle, not the one in the coordinates of the file
    polygons_only = np.full((IMG_HEIGHT, IMG_WIDTH), 255, dtype=np.uint8)
    for polygon in pt.mask_polygons:
        cv2.fillPoly(polygons_only, [np.array(polygon, dtype=np.int32)], 0)
    assert np.mean(polygons_only != expected) < 0.01

    # With the paint layer, the edited mask is the resized raster, the same as the mask of the star detection
    assert np.array_equal(pt.generateMaskImage(), expected)
    assert np.array_equal(pt.mask.img, expected)


def testMaskOfTheImageSizeIsKept(maskEditor):
    """ A mask of the image size is loaded unchanged (guard, this already worked). """

    pt = maskEditor

    mask_img = np.full((IMG_HEIGHT, IMG_WIDTH), 255, dtype=np.uint8)
    mask_img[20:100, 40:150] = 0

    pt.loadMaskImage(mask_img)

    assert np.array_equal(pt.generateMaskImage(), mask_img)
    assert np.array_equal(pt.mask.img, mask_img)


def testGrayMaskPixelsAreUnmasked(maskEditor):
    """ As in RMS, only the pixels equal to 0 are masked: the gray pixels of a mask are unmasked in the editor
        and in the saved mask. """

    pt = maskEditor

    mask_img = np.full((IMG_HEIGHT, IMG_WIDTH), 255, dtype=np.uint8)
    mask_img[10:60, 10:60] = 0
    mask_img[100:150, 200:280] = 128
    mask_img[120:130, 20:30] = 1

    pt.loadMaskImage(mask_img)

    expected = np.where(mask_img > 0, 255, 0).astype(np.uint8)
    assert np.array_equal(pt.generateMaskImage(), expected)
    assert np.array_equal(pt.mask.img == 0, mask_img == 0)


def testInvertMaskIsExact(maskEditor):
    """ Invert swaps the masked and the unmasked pixels exactly, also for a masked region with an unmasked hole
        (e.g. the sky of an all-sky mask) with a masked island in it, and twice gives the mask back. """

    pt = maskEditor

    # A masked frame edge around an unmasked disc, with a masked tree in the disc
    mask_img = np.zeros((IMG_HEIGHT, IMG_WIDTH), dtype=np.uint8)
    cv2.circle(mask_img, (IMG_WIDTH//2, IMG_HEIGHT//2), 85, 255, -1)
    cv2.rectangle(mask_img, (150, 140), (170, 175), 0, -1)

    pt.loadMaskImage(mask_img)
    assert np.array_equal(pt.generateMaskImage(), mask_img)

    pt.invertMaskPolygons()
    assert np.array_equal(pt.generateMaskImage(), 255 - mask_img)

    pt.invertMaskPolygons()
    assert np.array_equal(pt.generateMaskImage(), mask_img)


###################################################################################################
# MODE AND TAB SWITCHES
###################################################################################################

@pytest.mark.parametrize("start_mode", ["skyfit", "manualreduction"])
def testModeSwitchKeepsMaskTabAndLeavesBrush(plateTool, start_mode):
    """ A mode switch on the Mask tab keeps the Mask tab open, leaves the brush mode and keeps the overlays of
        the mode hidden. """

    pt = plateTool

    # Brush on, on the Mask tab of the start mode
    pt.changeMode(start_mode)
    openMaskTab(pt)
    startBrush(pt)
    assert pt.mask_brush_mode and pt.brush_cursor.isVisible()

    # Switch to the other mode
    other_mode = "manualreduction" if start_mode == "skyfit" else "skyfit"
    pt.changeMode(other_mode)

    # Still on the Mask tab, with the brush off and the panning still locked by the Mask tab
    assert pt.tab.currentWidget() is pt.tab.mask
    assert pt.tab.index == pt.tab.currentIndex()
    assert not pt.mask_brush_mode
    assert not pt.brush_cursor.isVisible()
    assert not pt.img_frame.panning_enabled
    assert not pt.pick_marker.isVisible()


def testModeSwitchFromSkyFitOnlyTabUnlocksPanning(plateTool):
    """ Switching to the manual reduction from a tab which only the SkyFit mode has (Station) does not open
        the Mask tab without its tab change logic, and the panning stays free. """

    pt = plateTool

    station_index = pt.tab.indexOf(pt.tab.geolocation)
    pt.tab.setCurrentIndex(station_index)
    pt.tab.onTabBarClicked(station_index)

    pt.changeMode("manualreduction")

    assert pt.tab.currentWidget() is not pt.tab.mask
    assert pt.tab.index == pt.tab.currentIndex()
    assert pt.img_frame.panning_enabled


def testManualReductionWithoutData(skyfit2, qapp, quietMessages, monkeypatch):
    """ Without data the ManualReduction button is disabled and the manual reduction cannot be entered. """

    # Start empty, without the File Manager which opens on an empty start
    monkeypatch.setattr(skyfit2.PlateTool, "showCalibrationFilesDialog", lambda self, *args, **kwargs: None)
    pt = skyfit2.PlateTool()
    qapp.processEvents()

    try:
        assert not pt.hasData()
        assert not pt.manualreduction_button.isEnabled()

        # A switch to the manual reduction is refused, the mode stays SkyFit
        pt.changeMode('manualreduction')
        assert pt.mode == 'skyfit'

    finally:
        pt.close()
        pt.deleteLater()
        qapp.processEvents()


def testHelpFromMaskTabLeavesBrush(plateTool):
    """ Opening the Help from the Mask tab runs the tab change logic, which leaves the brush mode. """

    pt = plateTool

    # Brush on, on the Mask tab
    openMaskTab(pt)
    startBrush(pt)
    assert pt.mask_brush_mode and (not pt.img_frame.panning_enabled)

    # Help menu
    pt.openHelp()

    assert pt.tab.currentWidget() is pt.tab.help
    assert pt.tab.index == pt.tab.currentIndex()
    assert not pt.mask_brush_mode
    assert not pt.brush_cursor.isVisible()
    assert pt.img_frame.panning_enabled


def testNextImageKeepsMaskFlatBackground(plateTool):
    """ Changing the image on the Mask tab keeps the flat shown as the background of the mask editing. """

    pt = plateTool

    # A flat of the image size, shown as the background on the Mask tab (the image data is indexed as (x, y))
    img_width, img_height = pt.img.data.shape[:2]
    pt.flat_image_data = np.full((img_height, img_width), 77, dtype=np.uint8)
    pt.mask_use_flat_background = True
    openMaskTab(pt)
    assert np.all(pt.img.image == 77)

    # Next image
    pt.nextImg(n=1)

    assert np.all(pt.img.image == 77)


###################################################################################################
# KEYBOARD
###################################################################################################

def testCtrlZOnMaskTabNeverFits(plateTool, monkeypatch):
    """ CTRL + Z on the Mask tab with no brush stroke to undo does not fit the plate. """

    QtCore = pytest.importorskip("pyqtgraph").Qt.QtCore

    pt = plateTool

    # Note the fits instead of running them
    fits = []
    pt.fitPickedStars = lambda *args, **kwargs: fits.append(1)

    # CTRL + Z on the Mask tab, nothing to undo
    openMaskTab(pt)
    pt.mask_brush_stroke_history = []
    pressKey(pt, monkeypatch, QtCore.Qt.Key.Key_Z, QtCore.Qt.KeyboardModifier.ControlModifier)

    assert fits == []

    # Off the Mask tab, CTRL + Z still fits the plate
    pt.tab.showTab(pt.tab.indexOf(pt.tab.hist))
    pressKey(pt, monkeypatch, QtCore.Qt.Key.Key_Z, QtCore.Qt.KeyboardModifier.ControlModifier)

    assert fits == [1]


def testArrowKeysLeftToSlidersAndCombos(plateTool):
    """ The arrow keys are left to focused sliders, combo boxes and lists, and elsewhere still go to the
        image navigation. """

    QtCore = pytest.importorskip("pyqtgraph").Qt.QtCore
    QtGui = pytest.importorskip("pyqtgraph").Qt.QtGui

    pt = plateTool

    # Note the image changes instead of running them
    steps = []
    pt.nextImg = lambda n=1: steps.append(n)

    right = QtGui.QKeyEvent(QtCore.QEvent.Type.KeyPress, QtCore.Qt.Key.Key_Right,
        QtCore.Qt.KeyboardModifier.NoModifier)

    # A Star Detection slider, the distortion type combo box and its popup list keep the arrow keys
    combo = pt.tab.param_manager.distortion_type
    for widget in (pt.tab.star_detection.max_stars_slider, combo, combo.view()):
        assert pt.eventFilter(widget, right) is False

    assert steps == []

    # Elsewhere (e.g. the Levels tab) the arrow keys change the image
    assert pt.eventFilter(pt.tab.hist, right) is True
    assert steps == [1]
