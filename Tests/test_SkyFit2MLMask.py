"""
Tests of the ML Mask button in SkyFit2. The mask it makes has to be the edited mask, it is not saved by itself, and the
changes of the current mask are not lost without a question.

The tests run offscreen on a synthetic night, with a stand-in for the network.
"""

import os

import numpy as np
import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

pytest.importorskip("pyqtgraph")
cv2 = pytest.importorskip("cv2")

import Utils.SkyFit2 as SF

# The offscreen SkyFit2 on a synthetic night (fixtures)
from Tests.test_SkyFit2StateBeginningTime import HEIGHT, WIDTH, openTool, qapp, quietMessages, stationDir


# Mask which the stand-in for the network makes: the lower half of the image
ML_MASK = np.full((HEIGHT, WIDTH), 255, dtype=np.uint8)
ML_MASK[HEIGHT//2:] = 0

# Mask drawn by hand: the upper left corner
HAND_MASK = np.full((HEIGHT, WIDTH), 255, dtype=np.uint8)
HAND_MASK[:50, :80] = 0


@pytest.fixture
def tool(openTool, stationDir, monkeypatch):
    """ SkyFit2 on a night with a flat, with the network replaced, and the list of the shown messages. """

    cv2.imwrite(os.path.join(stationDir, "flat.bmp"), np.full((HEIGHT, WIDTH), 120, dtype=np.uint8))
    monkeypatch.setattr(SF.AutoMask, "predictMask", lambda flat: ML_MASK.copy())

    # The button is disabled where no TFLite runtime is installed
    monkeypatch.setattr(SF, "TFLITE_AVAILABLE", True)

    messages = []
    monkeypatch.setattr(SF, "qmessagebox", lambda *a, **k: messages.append(k['message']))

    return openTool(), messages


def starsBehind(pt, mask):
    """ Count the drawn catalog stars which are on the masked part of the image. """

    x, y = pt.cat_star_markers.getData()

    return np.sum(mask[(np.array(y) - 0.5).astype(int), (np.array(x) - 0.5).astype(int)] == 0)


def testMaskIsLoadedInTheEditor(tool):
    """ The mask is loaded exactly and marked as not saved, and the catalog stars behind it are not drawn. """

    pt, messages = tool
    assert starsBehind(pt, ML_MASK) > 0

    pt.tab.mask.auto_mask_button.click()

    np.testing.assert_array_equal(pt.generateMaskImage(), ML_MASK)
    np.testing.assert_array_equal(pt.mask.img, ML_MASK)
    assert pt.tab.mask.unsaved
    assert starsBehind(pt, ML_MASK) == 0
    assert not messages


@pytest.mark.parametrize("answer, expected_mask", [("Yes", ML_MASK), ("No", HAND_MASK)])
def testUnsavedChangesAreNotLostWithoutAQuestion(tool, monkeypatch, answer, expected_mask):
    """ A mask with changes which are not saved is replaced only if the user agrees. """

    pt, _ = tool
    pt.loadMaskImage(HAND_MASK)
    pt.tab.mask.setUnsaved(True)

    button = getattr(SF.QtWidgets.QMessageBox.StandardButton, answer)
    monkeypatch.setattr(SF.QtWidgets.QMessageBox, "question", staticmethod(lambda *a, **k: button))
    pt.tab.mask.auto_mask_button.click()

    np.testing.assert_array_equal(pt.generateMaskImage(), expected_mask)


@pytest.mark.parametrize("answer", ["Yes", "No"])
def testUnfinishedPolygonIsNotLostWithoutAQuestion(tool, monkeypatch, answer):
    """ The points of a polygon which is still being drawn are dropped only if the user agrees. """

    pt, _ = tool
    pt.loadMaskImage(HAND_MASK)
    points = [(20, 90), (60, 90)]
    for x, y in points:
        pt.addMaskPoint(x, y)
    assert not pt.tab.mask.unsaved

    button = getattr(SF.QtWidgets.QMessageBox.StandardButton, answer)
    monkeypatch.setattr(SF.QtWidgets.QMessageBox, "question", staticmethod(lambda *a, **k: button))
    pt.tab.mask.auto_mask_button.click()

    assert pt.mask_current_polygon == ([] if answer == "Yes" else points)
    np.testing.assert_array_equal(pt.mask.img, ML_MASK if answer == "Yes" else HAND_MASK)


def testSavedMaskIsReplacedWithoutAQuestion(tool, monkeypatch):
    """ There is no question if the current mask has no changes. """

    pt, _ = tool
    pt.loadMaskImage(HAND_MASK)

    monkeypatch.setattr(SF.QtWidgets.QMessageBox, "question", staticmethod(lambda *a, **k: pytest.fail("question")))
    pt.tab.mask.auto_mask_button.click()

    np.testing.assert_array_equal(pt.generateMaskImage(), ML_MASK)


@pytest.mark.parametrize("trouble", ["no flat", "network"])
def testTroubleKeepsTheMask(tool, monkeypatch, trouble):
    """ If there is no flat or the network can't be used, the user is told and the current mask stays. """

    pt, messages = tool
    pt.loadMaskImage(HAND_MASK)

    if trouble == "no flat":
        pt.flat_image_data = None
    else:
        def predictMask(flat):
            raise ValueError("unsupported operation")
        monkeypatch.setattr(SF.AutoMask, "predictMask", predictMask)

    pt.tab.mask.auto_mask_button.click()

    assert len(messages) == 1
    np.testing.assert_array_equal(pt.generateMaskImage(), HAND_MASK)
    assert not pt.tab.mask.unsaved
