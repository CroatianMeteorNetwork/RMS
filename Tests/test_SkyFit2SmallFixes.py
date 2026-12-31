""" Tests of the smaller SkyFit2 fixes.

- The mask brush had an undo (CTRL + Z on the Mask tab) but no redo, and CTRL + SHIFT + Z on the Mask tab reset the
  distortion and fitted the plate. It is now the brush redo, with a redo history that a new stroke clears.
- Load matched pairs gave no warning when the pairs were saved at another time of the image than the current one,
  and rebuilt the catalog stars from the saved values, so e.g. a band ratio change since the save was not applied to
  their magnitudes.
- The pointing indicator hid itself on any error without saying why.
- The mouse release position was read with QMouseEvent.pos(), which Qt6 deprecates in favour of position().
- A held key was tracked once per auto-repeated press but untracked by one release, so e.g. a released 0 key still
  counted as held for the manual reduction clicks.
- The geo point marker size used the aspect of the frame size in the config instead of the displayed image.
- The pointing indicator changed its bounds before notifying Qt (prepareGeometryChange), in setData and on every
  zoom, so Qt could keep stale bounds in its scene index.
- Turning the auto levels off raised if no manual levels were saved before they were turned on.
- Bare except clauses (which also catch KeyboardInterrupt and SystemExit) in SkyFit2 and its GUI classes.
- The info buttons and the Help tab used a circled i character which most UI fonts lack. Qt5 searches the other
  installed fonts for it, which crashed SkyFit2 on startup (segmentation fault) with an incomplete font cache.

The mask editor and the pairs tests run on stand-ins with the methods of PlateTool under test and no GUI. The keyboard tests run
offscreen on a SkyFit2 PlateTool on a copy of the example station AU000A.
"""

from __future__ import print_function, division, absolute_import

import ast
import json
import os
import shutil
import tarfile
from types import SimpleNamespace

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
def brushEditor(skyfit2):
    """ A stand-in with the mask brush methods of PlateTool and no GUI, on an image of IMG_WIDTH x IMG_HEIGHT. """

    PlateTool = skyfit2.PlateTool

    # The mask brush methods under test, taken from PlateTool
    class BrushEditor(object):
        brushStrokeBegin = PlateTool.brushStrokeBegin
        brushPaintAt = PlateTool.brushPaintAt
        undoBrushStroke = PlateTool.undoBrushStroke
        redoBrushStroke = getattr(PlateTool, 'redoBrushStroke', None)
        clearBrushStrokes = PlateTool.clearBrushStrokes

        # The paint layer snapshots, if PlateTool has them as methods
        if hasattr(PlateTool, '_paintLayerSnapshot'):
            _paintLayerSnapshot = PlateTool._paintLayerSnapshot
            _restorePaintLayerSnapshot = PlateTool._restorePaintLayerSnapshot

        # The GUI updates are not needed
        def updateMaskOverlayImage(self):
            return None

        def updateMaskDisplay(self):
            return None

        def _updateMaskStatus(self):
            return None

    pt = BrushEditor()
    pt.mask_paint_layer = None
    pt.mask_brush_stroke_history = []
    pt.mask_brush_redo_history = []
    pt.mask_brush_max_undo = 50
    pt.mask_brush_radius = 10
    pt.mask_brush_erasing = False
    pt.mask_brush_last_pos = None

    # The image data is indexed as (x, y)
    pt.img = SimpleNamespace(data=np.zeros((IMG_WIDTH, IMG_HEIGHT), dtype=np.uint8))

    # The Mask tab only records the state of the undo button
    pt.tab = SimpleNamespace(mask=SimpleNamespace(undo_enabled=None, setUnsaved=lambda unsaved: None))
    pt.tab.mask.setUndoEnabled = lambda enabled: setattr(pt.tab.mask, 'undo_enabled', enabled)

    return pt


def paintStroke(pt, points):
    """ Paint a brush stroke through the given points, the way a mouse drag does.

    Arguments:
        pt: [BrushEditor] The brush editor.
        points: [list] (x, y) image points of the stroke.
    """

    pt.mask_brush_last_pos = None
    pt.brushStrokeBegin()
    for x, y in points:
        pt.brushPaintAt(x, y)

    pt.mask_brush_last_pos = None


def paintLayerCopy(pt):
    """ A copy of the paint layer, or None if there is none.

    Arguments:
        pt: [BrushEditor] The brush editor.

    Return:
        [ndarray] Copy of the paint layer, or None.
    """

    if pt.mask_paint_layer is None:
        return None

    return pt.mask_paint_layer.copy()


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
    """ Do not show the SkyFit2 message boxes, and answer questions with Yes. Return the shown messages. """

    import RMS.Routines.CustomPyqtgraphClasses as CPC
    QtWidgets = skyfit2.QtWidgets

    # Note the messages instead of showing them
    messages = []
    monkeypatch.setattr(skyfit2, "qmessagebox", lambda *a, **k: messages.append(k.get('message', a)))
    monkeypatch.setattr(CPC, "qmessagebox", lambda *a, **k: messages.append(k.get('message', a)))

    yes = QtWidgets.QMessageBox.StandardButton.Yes
    monkeypatch.setattr(QtWidgets.QMessageBox, "question", staticmethod(lambda *a, **k: yes))
    for name in ("warning", "information", "critical"):
        monkeypatch.setattr(QtWidgets.QMessageBox, name, staticmethod(lambda *a, **k: None))

    return messages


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


###################################################################################################
# MASK BRUSH REDO
###################################################################################################

def testBrushRedoRestoresTheUndoneStroke(brushEditor):
    """ An undone brush stroke is redone, and can be undone again. """

    pt = brushEditor
    assert pt.redoBrushStroke is not None, "PlateTool has no brush redo"

    # Two strokes
    paintStroke(pt, [(40, 40), (60, 45)])
    after_first = paintLayerCopy(pt)
    paintStroke(pt, [(200, 100), (230, 120)])
    after_second = paintLayerCopy(pt)

    # Undo the second stroke, then redo it
    pt.undoBrushStroke()
    assert np.array_equal(pt.mask_paint_layer, after_first)

    pt.redoBrushStroke()
    assert np.array_equal(pt.mask_paint_layer, after_second)
    assert pt.tab.mask.undo_enabled is True

    # Undo both strokes and redo both, in order
    pt.undoBrushStroke()
    pt.undoBrushStroke()
    assert pt.mask_paint_layer is None
    assert pt.tab.mask.undo_enabled is False

    pt.redoBrushStroke()
    assert np.array_equal(pt.mask_paint_layer, after_first)
    pt.redoBrushStroke()
    assert np.array_equal(pt.mask_paint_layer, after_second)

    # Nothing left to redo: the paint layer stays as it is
    pt.redoBrushStroke()
    assert np.array_equal(pt.mask_paint_layer, after_second)

    # The redone strokes can be undone again
    pt.undoBrushStroke()
    assert np.array_equal(pt.mask_paint_layer, after_first)


def testNewStrokeClearsTheRedo(brushEditor):
    """ A new brush stroke after an undo clears the redo history, as in any editor. """

    pt = brushEditor

    # A stroke, undone
    paintStroke(pt, [(40, 40), (60, 45)])
    pt.undoBrushStroke()

    # A new stroke
    paintStroke(pt, [(200, 100), (230, 120)])
    after_new = paintLayerCopy(pt)

    # The undone stroke can no longer be redone over the new one
    pt.redoBrushStroke()
    assert np.array_equal(pt.mask_paint_layer, after_new)


def testClearBrushStrokesClearsTheRedo(brushEditor):
    """ Clearing the brush strokes also clears the redo history. """

    pt = brushEditor

    # A stroke, undone, then all strokes cleared
    paintStroke(pt, [(40, 40), (60, 45)])
    pt.undoBrushStroke()
    pt.clearBrushStrokes()

    # Nothing to redo
    pt.redoBrushStroke()
    assert pt.mask_paint_layer is None


def testCtrlShiftZOnMaskTabIsTheBrushRedo(plateTool, monkeypatch):
    """ CTRL + SHIFT + Z on the Mask tab redoes the undone brush stroke and never resets the distortion or fits the
        plate, also with nothing to redo. Off the Mask tab it still resets the distortion and fits. """

    QtCore = pytest.importorskip("pyqtgraph").Qt.QtCore

    pt = plateTool
    ctrl_shift = QtCore.Qt.KeyboardModifier.ControlModifier | QtCore.Qt.KeyboardModifier.ShiftModifier

    # Note the fits and the distortion resets instead of running them
    fits = []
    resets = []
    pt.fitPickedStars = lambda *args, **kwargs: fits.append(1)
    pt.platepar.resetDistortionParameters = lambda *args, **kwargs: resets.append(1)

    # A brush stroke on the Mask tab, undone with CTRL + Z
    openMaskTab(pt)
    pt.mask_brush_radius = 10
    pt.mask_brush_last_pos = None
    pt.brushStrokeBegin()
    pt.brushPaintAt(50, 50)
    pt.mask_brush_last_pos = None
    painted = pt.mask_paint_layer.copy()

    pressKey(pt, monkeypatch, QtCore.Qt.Key.Key_Z, QtCore.Qt.KeyboardModifier.ControlModifier)
    assert pt.mask_paint_layer is None

    # CTRL + SHIFT + Z redoes the stroke
    pressKey(pt, monkeypatch, QtCore.Qt.Key.Key_Z, ctrl_shift)
    assert np.array_equal(pt.mask_paint_layer, painted)

    # With nothing left to redo it is still taken by the Mask tab
    pressKey(pt, monkeypatch, QtCore.Qt.Key.Key_Z, ctrl_shift)
    assert np.array_equal(pt.mask_paint_layer, painted)

    assert fits == []
    assert resets == []

    # Off the Mask tab, CTRL + SHIFT + Z still resets the distortion and fits the plate
    pt.tab.showTab(pt.tab.indexOf(pt.tab.hist))
    pressKey(pt, monkeypatch, QtCore.Qt.Key.Key_Z, ctrl_shift)

    assert resets == [1]
    assert fits == [1]


def testKeyboardReferenceListsTheMaskKeys():
    """ The SkyFit keyboard reference lists the brush undo and redo of the Mask tab. """

    from RMS.Routines.SkyFitHelp import _topic_shortcuts_skyfit

    page = _topic_shortcuts_skyfit(None)

    assert "On the Mask tab" in page
    assert "Redo the undone brush stroke" in page


###################################################################################################
# LOAD MATCHED PAIRS
###################################################################################################

# Time of the current image in the pairs tests (Y, M, D, h, m, s, ms)
PAIRS_IMAGE_TIME = (2021, 10, 6, 23, 30, 0, 0)


@pytest.fixture
def pairsLoader(skyfit2, tmp_path, monkeypatch):
    """ A stand-in with the matched pairs loading of PlateTool and no GUI. The warnings shown are noted in
        pt.messages. """

    PlateTool = skyfit2.PlateTool

    # The pairs file of the data folder
    pairs_path = str(tmp_path/"skyfit_matched_pairs.json")

    # The pairs loading under test, taken from PlateTool
    class PairsLoader(object):
        loadPairs = PlateTool.loadPairs

        # The catalog lookup, if PlateTool has it
        if hasattr(PlateTool, '_lookupCatalogStar'):
            _lookupCatalogStar = PlateTool._lookupCatalogStar

        def _pairsFilePath(self):
            return pairs_path

        def _currentImageKey(self):
            return "FF_XX0001_20211006_233000_000_0000000.fits"

        # The GUI updates are not needed
        def updatePairedStars(self):
            return None

    pt = PairsLoader()
    pt.pairs_path = pairs_path
    pt.img_handle = SimpleNamespace(currentTime=lambda: PAIRS_IMAGE_TIME)
    pt.status_bar = SimpleNamespace(showMessage=lambda msg: None)
    pt.paired_stars = None

    # The loaded catalog: RA, Dec (deg) and magnitude
    pt.catalog_stars = np.array([[100.0, 20.0, 3.4], [101.0, 21.0, 4.0]])

    # Note the warnings instead of showing them
    pt.messages = []
    monkeypatch.setattr(skyfit2, "qmessagebox", lambda *a, **k: pt.messages.append(k.get('message', a)))

    return pt


def writePairs(pt, jd, pairs):
    """ Write the pairs file of the stand-in with the pairs of its current image.

    Arguments:
        pt: [PairsLoader] The stand-in.
        jd: [float] Julian date the pairs were saved for.
        pairs: [list] (ra, dec, mag) of the catalog stars of the pairs.
    """

    entries = []
    for i, (ra, dec, mag) in enumerate(pairs):
        entries.append({'x': 100.0 + 10*i, 'y': 50.0, 'fwhm': 2.0, 'intens_acc': 1000.0, 'snr': 20.0,
                        'saturated': False, 'ra': ra, 'dec': dec, 'mag': mag, 'type': 'star'})

    data = {'format': 'skyfit_matched_pairs', 'version': 2,
            'images': {pt._currentImageKey(): {'jd': jd, 'pairs': entries}}}

    with open(pt.pairs_path, 'w') as f:
        json.dump(data, f)


def testLoadPairsWarnsOnAnotherImageTime(skyfit2, pairsLoader):
    """ Loading pairs saved at another time of the image than the current one warns, pairs saved at the time of the
        current image don't. """

    pt = pairsLoader
    jd = skyfit2.date2JD(*PAIRS_IMAGE_TIME)

    # Saved at the time of the current image: no warning
    writePairs(pt, jd, [(100.0, 20.0, 3.4)])
    pt.loadPairs()

    assert pt.messages == []
    assert len(pt.paired_stars) == 1

    # Saved 30 s earlier: a warning, and the pairs are still loaded
    writePairs(pt, jd - 30/86400.0, [(100.0, 20.0, 3.4)])
    pt.loadPairs()

    assert len(pt.messages) == 1
    assert "30.0 s" in pt.messages[0]
    assert len(pt.paired_stars) == 1


def testLoadPairsLooksStarsUpInTheCatalog(skyfit2, pairsLoader):
    """ The stars of the loaded pairs come from the loaded catalog (e.g. its current magnitude), and a star which
        is not in the loaded catalog keeps its saved values. """

    pt = pairsLoader
    jd = skyfit2.date2JD(*PAIRS_IMAGE_TIME)

    # A star of the catalog saved with another magnitude (e.g. before a band ratio change) and a slightly
    #   different position, and a star which is not in the loaded catalog
    writePairs(pt, jd, [(100.0 + 1e-4, 20.0, 3.0), (150.0, -10.0, 6.5)])
    pt.loadPairs()

    stars = [pair[4] for pair in pt.paired_stars.paired_stars]

    # The catalog star with its values from the loaded catalog
    assert stars[0].coords() == (100.0, 20.0, 3.4)

    # The star which is not in the loaded catalog as saved
    assert stars[1].coords() == (150.0, -10.0, 6.5)


###################################################################################################
# POINTING INDICATOR
###################################################################################################

def testPointingIndicatorErrorIsReported(skyfit2, capsys):
    """ An error while updating the pointing indicator hides it and is reported once, not on every redraw. """

    PlateTool = skyfit2.PlateTool

    # A platepar which fails to give the optical axis
    class BrokenPlatepar(object):
        def getDistortionCentre(self):
            raise ValueError("no optical axis")

    # The pointing indicator update under test, taken from PlateTool
    class IndicatorUpdater(object):
        updatePointingIndicator = PlateTool.updatePointingIndicator

    pt = IndicatorUpdater()
    pt.mode = 'skyfit'
    pt.platepar = BrokenPlatepar()

    # The indicator only records whether it is shown
    pt.pointing_indicator = SimpleNamespace(shown=True)
    pt.pointing_indicator.hide = lambda: setattr(pt.pointing_indicator, 'shown', False)

    # Two redraws
    pt.updatePointingIndicator()
    pt.updatePointingIndicator()

    # The indicator is hidden and the error reported once
    output = capsys.readouterr().out
    assert pt.pointing_indicator.shown is False
    assert output.count("no optical axis") == 1


###################################################################################################
# QT6 MOUSE POSITION
###################################################################################################

class Qt6MouseRelease(object):
    """ A mouse release event with the Qt6 position() and without the deprecated pos(). """

    def __init__(self, x, y):
        self.x = x
        self.y = y

    def type(self):
        QtCore = pytest.importorskip("pyqtgraph").Qt.QtCore
        return QtCore.QEvent.Type.MouseButtonRelease

    def button(self):
        QtCore = pytest.importorskip("pyqtgraph").Qt.QtCore
        return QtCore.Qt.MouseButton.LeftButton

    def position(self):
        QtCore = pytest.importorskip("pyqtgraph").Qt.QtCore
        return QtCore.QPointF(self.x, self.y)


def testMouseReleaseUsesQt6Position(skyfit2):
    """ The mouse release on the image is handled from the Qt6 position(), without the deprecated pos(). """

    QtCore = pytest.importorskip("pyqtgraph").Qt.QtCore

    PlateTool = skyfit2.PlateTool

    # The event filter under test, taken from PlateTool, on a view which maps the widget position to the scene by
    #   an offset
    class ReleaseFilter(object):
        eventFilter = PlateTool.eventFilter

    viewport = object()
    pt = ReleaseFilter()
    pt.view_widget = SimpleNamespace(viewport=lambda: viewport,
                                     mapToScene=lambda p: QtCore.QPointF(p.x() + 100, p.y() + 200))

    # Note the handled releases
    releases = []
    pt.handleMouseRelease = lambda button, x, y: releases.append((button, x, y))

    # The release is handled at the scene position of the rounded widget position, and not consumed
    assert pt.eventFilter(viewport, Qt6MouseRelease(12.4, 7.6)) is False
    assert releases == [(QtCore.Qt.MouseButton.LeftButton, 112, 208)]


def testMouseEventPosOnTheInstalledQt(qapp):
    """ mouseEventPos gives the widget position of a mouse event of the installed Qt binding. """

    pg = pytest.importorskip("pyqtgraph")
    QtCore, QtGui = pg.Qt.QtCore, pg.Qt.QtGui

    from RMS.Routines.CustomPyqtgraphClasses import mouseEventPos

    # A mouse release at (12, 8) in its widget
    event = QtGui.QMouseEvent(QtCore.QEvent.Type.MouseButtonRelease, QtCore.QPointF(12, 8), QtCore.QPointF(12, 8),
        QtCore.Qt.MouseButton.LeftButton, QtCore.Qt.MouseButton.LeftButton, QtCore.Qt.KeyboardModifier.NoModifier)

    assert mouseEventPos(event) == QtCore.QPoint(12, 8)


###################################################################################################
# HELD KEYS
###################################################################################################

def testAutoRepeatedKeyIsUntrackedOnRelease(plateTool, monkeypatch):
    """ A key held down with auto-repeat (several presses, one release) is no longer tracked as held after its
        release. """

    pg = pytest.importorskip("pyqtgraph")
    QtCore, QtGui = pg.Qt.QtCore, pg.Qt.QtGui

    pt = plateTool
    no_modifier = QtCore.Qt.KeyboardModifier.NoModifier

    # The 0 key held down: a press and two auto-repeated presses
    pressKey(pt, monkeypatch, QtCore.Qt.Key.Key_0)
    for _ in range(2):
        pt.keyPressEvent(QtGui.QKeyEvent(QtCore.QEvent.Type.KeyPress, QtCore.Qt.Key.Key_0, no_modifier, "0", True))

    assert QtCore.Qt.Key.Key_0 in pt.keys_pressed

    # Released once
    pt.keyReleaseEvent(QtGui.QKeyEvent(QtCore.QEvent.Type.KeyRelease, QtCore.Qt.Key.Key_0, no_modifier))

    assert QtCore.Qt.Key.Key_0 not in pt.keys_pressed


###################################################################################################
# GEO POINT MARKERS
###################################################################################################

def testGeoMarkerSizeUsesTheImageAspect(skyfit2):
    """ The geo point marker size follows the displayed image, not the frame size in the config. """

    PlateTool = skyfit2.PlateTool

    # The marker size under test, taken from PlateTool
    class MarkerSizer(object):
        geoMarkerSize = PlateTool.geoMarkerSize

    # A square image shown in a 1000 x 650 px frame, with a 16:9 frame size in the config
    pt = MarkerSizer()
    pt.geo_marker_scale = 1.0
    pt.config = SimpleNamespace(width=1280, height=720)
    pt.img_frame = SimpleNamespace(width=lambda: 1000, height=lambda: 650)
    pt.img = SimpleNamespace(data=np.zeros((720, 720), dtype=np.uint8))

    # The square image is 650 px tall on the screen, which gives the reference size of 10 px
    assert pt.geoMarkerSize() == pytest.approx(10.0)

    # Before an image is loaded, the config aspect is used: the image would be 562.5 px tall
    pt.img = SimpleNamespace(data=None)
    assert pt.geoMarkerSize() == pytest.approx(562.5/65.0)


###################################################################################################
# POINTING INDICATOR BOUNDS
###################################################################################################

def recordingIndicator():
    """ A pointing indicator which notes its bounds whenever it notifies Qt of a geometry change.

    Return:
        [PointingIndicator] The indicator, with the noted bounds in its rects attribute.
    """

    from RMS.Routines.CustomPyqtgraphClasses import PointingIndicator

    class RecordingIndicator(PointingIndicator):
        def prepareGeometryChange(self):
            self.rects.append(self.boundingRect())
            super(RecordingIndicator, self).prepareGeometryChange()

    indicator = RecordingIndicator()
    indicator.rects = []

    return indicator


def testPointingIndicatorNotifiesBeforeItsBoundsChange(qapp):
    """ setData notifies Qt of the geometry change while the bounds are still the old ones. """

    indicator = recordingIndicator()
    before = indicator.boundingRect()

    # A step bar much longer than the arrow, which makes the bounds larger
    indicator.setData(0.0, 0.0, 180.0, 45.0, 2000.0, 1, True)

    assert indicator.rects == [before]
    assert indicator.boundingRect() != before


def testPointingIndicatorBoundsChangeOnlyOnRefresh(qapp):
    """ A zoom changes the bounds of the indicator only through refresh, which notifies Qt first. """

    pg = pytest.importorskip("pyqtgraph")

    # The indicator in a shown view
    widget = pg.GraphicsLayoutWidget()
    widget.resize(400, 300)
    view_box = widget.addViewBox()
    view_box.setRange(xRange=(0, 400), yRange=(0, 300), padding=0)

    indicator = recordingIndicator()
    view_box.addItem(indicator, ignoreBounds=True)
    widget.show()
    qapp.processEvents()

    indicator.setData(0.0, 0.0, 180.0, 45.0, 300.0, 1, True)
    qapp.processEvents()
    before = indicator.boundingRect()

    # Zoom in 4x: the bounds don't change behind the back of Qt
    view_box.setRange(xRange=(0, 100), yRange=(0, 75), padding=0)
    qapp.processEvents()
    assert indicator.boundingRect() == before

    # The refresh notifies Qt with the old bounds, then takes the new zoom
    indicator.rects = []
    indicator.refresh()

    assert indicator.rects == [before]
    assert indicator.boundingRect().width() > before.width()

    widget.close()
    widget.deleteLater()
    qapp.processEvents()


###################################################################################################
# BUTTON LABELS
###################################################################################################

def testButtonAndTabLabelsNeedNoFallbackFont(plateTool):
    """ The labels of the buttons and of the right side tabs only have Latin-1 characters, which every UI font
        has, so Qt does not have to search the other installed fonts to show the window. """

    QtWidgets = pytest.importorskip("pyqtgraph").Qt.QtWidgets

    pt = plateTool

    labels = [button.text() for button in pt.findChildren(QtWidgets.QAbstractButton)]
    labels += [pt.tab.tabText(i) for i in range(pt.tab.count())]

    assert "Help" in labels
    assert [label for label in labels if any(ord(char) > 255 for char in label)] == []


def testVignettingInfoButtonsOpenTheirMessages(plateTool, monkeypatch):
    """ A click on each vignetting info button opens its own message. """

    QtWidgets = pytest.importorskip("pyqtgraph").Qt.QtWidgets

    # Note the titles of the opened messages instead of waiting for the user to close them
    titles = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "setWindowTitle", lambda self, title: titles.append(title))
    monkeypatch.setattr(QtWidgets.QMessageBox, "exec", lambda self: 0)

    param_manager = plateTool.tab.param_manager
    param_manager.vignetting_info_button.click()
    param_manager.vignetting_fixed_info_button.click()

    assert len(titles) == 2
    assert titles[0] != titles[1]
    assert titles[1] == "Measuring Vignetting Coefficient"


###################################################################################################
# LEVELS
###################################################################################################

def testAutoLevelsOffWithoutSavedManualLevels(qapp):
    """ Turning the auto levels off without saved manual levels keeps the current levels instead of raising. """

    from RMS.Routines.CustomPyqtgraphClasses import HistogramLUTItem

    hist = HistogramLUTItem()
    hist.setLevels(10, 200)

    # Auto levels on, without the toggle which saves the manual levels
    hist.auto_levels = True
    hist.saved_manual_levels = None

    hist.toggleAutoLevels()

    assert hist.auto_levels is False
    assert tuple(hist.getLevels()) == pytest.approx((10, 200))


###################################################################################################
# EXCEPT CLAUSES
###################################################################################################

@pytest.mark.parametrize("rel_path", ["Utils/SkyFit2.py", "RMS/Routines/CustomPyqtgraphClasses.py"])
def testNoBareExcept(rel_path):
    """ SkyFit2 and its GUI classes have no bare except clauses, which would also catch KeyboardInterrupt and
        SystemExit. """

    with open(os.path.join(REPO_DIR, rel_path)) as f:
        tree = ast.parse(f.read())

    # Line numbers of the bare except clauses
    bare = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.ExceptHandler) and (node.type is None)]

    assert bare == []
