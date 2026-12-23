"""
Tests of the correction of the detected stars by hand in SkyFit2 (Mark Stars in the Star Detection tab).

The stars marked by the user are measured with the star fit of the star extractor, so they are on the same scale as the
detections, and the corrections must reach everything which reads the detections. The tests run offscreen on a
synthetic night with stars in the first image.
"""

import os

import numpy as np
import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

pytest.importorskip("pyqtgraph")
pytest.importorskip("cv2")

import Utils.SkyFit2 as SF
from pyqtgraph.Qt import QtCore, QtTest
from RMS.ExtractStars import extractStarsFF
from RMS.Formats import FFfile
from RMS.Routines.Image import FlatStruct

# The offscreen SkyFit2 on a synthetic night (fixtures)
from Tests.test_SkyFit2StateBeginningTime import HEIGHT, STATE_NAME, STATION_ID, WIDTH, openTool, qapp, \
    quietMessages, stationDir


FF_NAME = "FF_{:s}_20260102_030410_000_0000000.fits".format(STATION_ID)
FF_NAME_2 = "FF_{:s}_20260102_030420_000_0000000.fits".format(STATION_ID)

# The stars in the first image: X, Y, peak, sigma (px)
STARS = [(100.3, 80.2, 90, 1.3), (200.6, 90.4, 60, 1.2), (320.1, 150.7, 120, 1.4), (420.5, 250.1, 45, 1.3),
    (500.2, 60.8, 80, 1.2), (150.9, 280.3, 70, 1.4)]


@pytest.fixture
def starDir(stationDir):
    """ The synthetic night with stars in the first image. """

    ff = FFfile.read(stationDir, FF_NAME)
    y_ind, x_ind = np.indices((HEIGHT, WIDTH))
    img = ff.avepixel.astype(np.float64)
    for x, y, peak, sigma in STARS:
        img += peak*np.exp(-((x_ind - x)**2 + (y_ind - y)**2)/(2*sigma**2))
    ff.avepixel = np.clip(np.round(img), 0, 255).astype(np.uint8)
    ff.maxpixel = np.clip(ff.avepixel.astype(int) + 6, 0, 255).astype(np.uint8)
    ff.array = None
    FFfile.write(ff, stationDir, FF_NAME, fmt='fits')

    return stationDir


@pytest.fixture
def tool(starDir, openTool):
    """ SkyFit2 on the image with the stars, with all of them but the first two among the detections.

    Return:
        (pt, rows): [tuple] The tool, and the measurements of all stars by the star extractor in the order of STARS.
    """

    pt = openTool()

    # Measure the stars with the extractor, with the S/N on the scale of the CALSTARS file which SkyFit2 made for the
    #   night
    extra_info = {}
    _, x, y, amplitude, intensity, fwhm, background, snr, saturated = extractStarsFF(starDir, FF_NAME,
        config=pt.config, extra_info=extra_info)
    snr, _ = pt.redetectionSNR(snr, extra_info, tuple(pt.activeStarFitSettings()))
    rows = np.array(list(zip(y, x, intensity, amplitude, fwhm, background, snr, saturated)), dtype=np.float64)
    order = [int(np.argmin(np.hypot(rows[:, 1] - star[0], rows[:, 0] - star[1]))) for star in STARS]
    rows = rows[order]
    assert len(set(order)) == len(STARS)

    pt.calstars = {FF_NAME: rows[2:].tolist()}
    pt.updateCalstars()

    return pt, rows


def pointAt(pt, x, y):
    """ Put the mouse at a position of the image (the mouse coordinates are half a pixel larger). """

    pt.mouse_x, pt.mouse_y = x + 0.5, y + 0.5


def testMarkedStarIsMeasuredLikeTheDetections(tool):
    """ A star marked with an inaccurate click gets the measurements which the star extractor has for it. """

    pt, rows = tool
    pointAt(pt, STARS[0][0] + 2, STARS[0][1] - 1)
    pt.markStar()

    stars, is_marked = pt.getDetectedStars(return_marked=True)
    assert is_marked.tolist() == [False]*4 + [True]

    # The position to 0.01 px, the intensity, the amplitude, the size, the background and the S/N to 0.5 %
    np.testing.assert_allclose(stars[-1, :2], rows[0, :2], atol=0.01)
    np.testing.assert_allclose(stars[-1, 2:7], rows[0, 2:7], rtol=0.005)
    assert stars[-1, 7] == rows[0, 7]


def testMarkedStarIsMeasuredAgainForOtherSettings(tool):
    """ When the image is re-detected with another gamma, the marked star is measured with it too, and is again on the
        first scale when the override is switched off. """

    pt, rows = tool
    pointAt(pt, *STARS[0][:2])
    pt.markStar()

    # A re-detection of the other stars with a gamma of 0.5
    gamma = 0.5
    pt.star_detection_override_data[FF_NAME] = rows[2:].tolist()
    pt.star_detection_override_settings[FF_NAME] = (pt.config.segment_radius, pt.config.roundness_threshold,
        pt.config.max_feature_ratio, gamma)
    pt.star_detection_override_enabled = True

    config_gamma = pt.config.gamma
    pt.config.gamma = gamma
    _, x, y, _, intensity, _, _, _, _ = extractStarsFF(pt.dir_path, FF_NAME, config=pt.config)
    pt.config.gamma = config_gamma
    expected = intensity[int(np.argmin(np.hypot(np.array(x) - STARS[0][0], np.array(y) - STARS[0][1])))]

    assert abs(expected/rows[0, 2] - 1) > 0.2
    assert pt.getDetectedStars()[-1, 2] == pytest.approx(expected, rel=0.005)

    pt.star_detection_override_enabled = False
    assert pt.getDetectedStars()[-1, 2] == pytest.approx(rows[0, 2], rel=0.005)


def testStarFoundByALaterDetectionIsNotCountedTwice(tool):
    """ A marked star which a later re-detection finds as well is in the list once, as a detection. """

    pt, rows = tool
    pointAt(pt, *STARS[0][:2])
    pt.markStar()

    pt.star_detection_override_data[FF_NAME] = (rows + [0.3, -0.3, 0, 0, 0, 0, 0, 0]).tolist()
    pt.star_detection_override_enabled = True
    stars, is_marked = pt.getDetectedStars(return_marked=True)
    assert len(stars) == len(STARS)
    assert not np.any(is_marked)


def testNothingIsMarkedOnEmptySkyOrOnADetection(tool):
    """ A click on a detected star or far from any star adds nothing. """

    pt, _ = tool

    pointAt(pt, STARS[2][0] + 1, STARS[2][1])
    pt.markStar()
    assert not pt.star_detection_marked.get(FF_NAME)

    # The fit must not go to a star outside of the aperture
    pointAt(pt, STARS[0][0] + pt.star_aperture_radius + 3, STARS[0][1])
    pt.markStar()
    for x, y in pt.star_detection_marked.get(FF_NAME, []):
        assert np.hypot(x - STARS[0][0], y - STARS[0][1]) > 2


def testRemovedDetectionStaysRemovedAndCanBeBroughtBack(tool):
    """ A removed detection stays removed after a re-detection, and a left click brings it back as it was. """

    pt, rows = tool
    pointAt(pt, STARS[2][0], STARS[2][1])
    pt.unmarkStar()
    np.testing.assert_array_equal(pt.getDetectedStars(), rows[3:])

    # The same star re-detected at a position which differs by a fraction of a pixel
    pt.star_detection_override_data[FF_NAME] = (rows[2:] + [0.2, 0.2, 0, 0, 0, 0, 0, 0]).tolist()
    pt.star_detection_override_enabled = True
    assert len(pt.getDetectedStars()) == 3
    pt.star_detection_override_enabled = False

    pt.markStar()
    np.testing.assert_array_equal(pt.getDetectedStars(), rows[2:])
    assert not pt.star_detection_marked.get(FF_NAME)


def testUnmarkAndClear(tool):
    """ A right click takes out a marked star without removing a detection, Clear Marks undoes everything. """

    pt, rows = tool
    for star in STARS[:2]:
        pointAt(pt, *star[:2])
        pt.markStar()
    pointAt(pt, *STARS[0][:2])
    pt.unmarkStar()

    # The second marked star is left, with its own measurement
    np.testing.assert_allclose(pt.getDetectedStars()[-1, :2], rows[1, :2], atol=0.01)
    assert len(pt.getDetectedStars()) == 5
    assert not pt.star_detection_removed

    pointAt(pt, *STARS[3][:2])
    pt.unmarkStar()
    pt.tab.star_detection.clear_marks_button.click()
    np.testing.assert_array_equal(pt.getDetectedStars(), rows[2:])


def testMarksOnAnImageWithoutDetectionsAndWithFewerColumns(tool):
    """ Stars can be marked without any detections, and are cut to the columns of older CALSTARS files. """

    pt, rows = tool
    pt.calstars = {FF_NAME: rows[2:, :4].tolist()}
    pointAt(pt, *STARS[0][:2])
    pt.markStar()
    assert pt.getDetectedStars().shape == (5, 4)

    pt.calstars = {}
    assert pt.getDetectedStars().shape == (1, 8)


def testClicksOnTheImage(tool, qapp):
    """ With Mark Stars on, a click on the image marks or removes a star. Leaving the tab turns it off. """

    pt, _ = tool
    pt.show()

    # The info panel covers the first star
    pt.label1.hide()

    pt.tab.showTab(pt.tab.indexOf(pt.tab.star_detection))
    pt.tab.star_detection.mark_stars_checkbox.setChecked(True)
    qapp.processEvents()

    def click(x, y, button):
        """ Press and release the button on a position of the image, with real mouse events. """

        scene_pos = pt.img_frame.mapViewToScene(QtCore.QPointF(x + 0.5, y + 0.5))
        widget_pos = pt.view_widget.mapFromScene(scene_pos)
        QtTest.QTest.mouseClick(pt.view_widget.viewport(), button, pos=widget_pos)
        qapp.processEvents()

    click(STARS[0][0], STARS[0][1], QtCore.Qt.MouseButton.LeftButton)
    assert len(pt.star_detection_marked[FF_NAME]) == 1
    click(STARS[3][0], STARS[3][1], QtCore.Qt.MouseButton.RightButton)
    assert len(pt.star_detection_removed[FF_NAME]) == 1

    pt.tab.showTab(0)
    assert not pt.star_marking_mode
    assert not pt.tab.star_detection.mark_stars_checkbox.isChecked()


def testStateKeepsTheMarksAndUnticksTheBox(tool):
    """ The corrections are kept in the state file. Loading it into a session with Mark Stars ticked unticks the box,
        as the marking is off after the load. """

    pt, _ = tool
    pointAt(pt, *STARS[0][:2])
    pt.markStar()
    pointAt(pt, *STARS[3][:2])
    pt.unmarkStar()
    stars = pt.getDetectedStars()
    pt.saveState()

    pt.clearStarMarks()
    pt.tab.star_detection.mark_stars_checkbox.setChecked(True)
    pt.loadState(pt.dir_path, STATE_NAME)

    np.testing.assert_allclose(pt.getDetectedStars(), stars)
    assert not pt.star_marking_mode
    assert not pt.tab.star_detection.mark_stars_checkbox.isChecked()


def testOlderStateHasNoMarks(tool):
    """ A state saved by a version without the marking does not get the corrections made in this session. """

    pt, _ = tool

    # Save a state as the older versions did
    names = ('star_detection_marked', 'star_detection_removed', 'star_detection_marked_data')
    for name in names:
        delattr(pt, name)
    pt.saveState()
    for name in names:
        setattr(pt, name, {})
    stars = pt.getDetectedStars()

    # Mark a star and remove a detection, then load the older state
    pointAt(pt, *STARS[0][:2])
    pt.markStar()
    pointAt(pt, *STARS[3][:2])
    pt.unmarkStar()
    pt.loadState(pt.dir_path, STATE_NAME)

    np.testing.assert_allclose(pt.getDetectedStars(), stars)


def testMarksAreForgottenWithTheStation(tool):
    """ The marks belong to the images of a station and are reset with it. """

    pt, _ = tool
    pointAt(pt, *STARS[0][:2])
    pt.markStar()
    pt.tab.star_detection.mark_stars_checkbox.setChecked(True)

    pt._resetStationState()
    assert not pt.star_detection_marked and not pt.star_detection_marked_data
    assert not pt.star_marking_mode


def testBestFrameIsChosenFromTheCorrectedStars(tool, monkeypatch):
    """ Find Best Frame scores the images with the stars marked and without the removed ones. """

    pt, rows = tool
    pt.calstars[FF_NAME_2] = rows[2:].tolist()
    pointAt(pt, *STARS[0][:2])
    pt.markStar()
    pt.star_detection_removed[FF_NAME_2] = [(rows[2, 1], rows[2, 0]), (rows[3, 1], rows[3, 0])]

    counts = {}

    def selectBestFrame(data, *args, **kwargs):
        counts.update({name: len(stars) for name, stars in data.items()})
        return None, 0.0, {}

    monkeypatch.setattr(SF, "selectBestFrame", selectBestFrame)
    pt.findBestFrame()
    assert counts == {FF_NAME: 5, FF_NAME_2: 2}


def testFindBestFrameUsesTheSettingsOfTheDetections(tool, monkeypatch):
    """ The marked stars of an image which is not shown are taken as measured with the settings of its detections, also
        if they were measured with other settings after that. """

    pt, rows = tool
    pointAt(pt, *STARS[0][:2])
    pt.markStar()

    # Look at the image with a re-detection with another gamma, and then without it
    pt.star_detection_override_data[FF_NAME] = rows[2:].tolist()
    pt.star_detection_override_settings[FF_NAME] = (pt.config.segment_radius, pt.config.roundness_threshold,
        pt.config.max_feature_ratio, 0.5)
    pt.star_detection_override_enabled = True
    intensity_gamma = pt.getDetectedStars()[-1, 2]
    assert abs(intensity_gamma/rows[0, 2] - 1) > 0.2
    pt.star_detection_override_enabled = False

    # The search only looks at the marked star
    found = []
    def selectBestFrame(calstars, *args, **kwargs):
        found.append(np.array(calstars[FF_NAME])[-1, 2])
        return None, None, {}

    monkeypatch.setattr(SF, "selectBestFrame", selectBestFrame)
    monkeypatch.setattr(SF.QtWidgets.QMessageBox, "warning", lambda *args: None)

    # Search from the other image, with the re-detected stars and then with those of the CALSTARS file
    pt.nextImg()
    assert pt.img_handle.name() == FF_NAME_2
    pt.star_detection_override_snr_version[FF_NAME] = pt.calstarsSNRVersion()
    pt.findBestFrame()
    del pt.star_detection_override_data[FF_NAME]
    pt.findBestFrame()

    assert found == pytest.approx([intensity_gamma, rows[0, 2]], rel=0.005)


@pytest.mark.parametrize("override", [False, True])
def testMarkOnImageWithoutDetections(tool, override):
    """ A star can be marked and unmarked on an image on which no stars were detected, neither by the extractor nor in
        the re-detection. """

    pt, rows = tool
    pt.calstars = {FF_NAME: []}
    if override:
        pt.star_detection_override_data = {FF_NAME: []}
        pt.star_detection_override_enabled = True
    pt.updateCalstars()

    # A right click where nothing is does nothing
    pointAt(pt, *STARS[0][:2])
    pt.unmarkStar()
    assert len(pt.getDetectedStars()) == 0

    pt.markStar()
    stars = pt.getDetectedStars()
    assert len(stars) == 1
    np.testing.assert_allclose(stars[0, :2], rows[0, :2], atol=0.01)

    pt.unmarkStar()
    assert len(pt.getDetectedStars()) == 0


def addStar(pt, x, y, peak, sigma=1.3):
    """ Put a star into the average pixel of the current image. """

    ff = pt.img_handle.ff
    y_ind, x_ind = np.indices(ff.avepixel.shape)
    img = ff.avepixel + peak*np.exp(-((x_ind - x)**2 + (y_ind - y)**2)/(2*sigma**2))
    ff.avepixel = np.clip(np.round(img), 0, 255).astype(np.uint8)


def testMarkedStarStaysTheSameNextToABrighterOne(tool):
    """ A marked star is not replaced by a brighter one next to it when it is measured again with a larger aperture. """

    pt, _ = tool
    addStar(pt, 300, 240, 40)
    addStar(pt, 308, 240, 150)
    pt.star_aperture_radius = 5
    for x in (300, 308):
        pointAt(pt, x, 240)
        pt.markStar()

    pt.star_aperture_radius = 9
    pt.star_detection_marked_data.clear()
    stars, is_marked = pt.getDetectedStars(return_marked=True)
    np.testing.assert_allclose(np.sort(stars[is_marked, 1]), [300, 308], atol=0.5)


def testMarkedStarIsMeasuredAgainWithTheFlat(tool):
    """ After a flat was loaded, a marked star is measured with it, as the re-detected stars are. """

    pt, rows = tool
    pointAt(pt, *STARS[0][:2])
    pt.markStar()
    without_flat = pt.getDetectedStars()[-1, 2]

    # The star is where the flat is darker
    flat = np.where(np.indices((HEIGHT, WIDTH))[1] < 150, 100.0, 130.0)
    pt.flat_struct = FlatStruct(flat.T)
    with_flat = pt.getDetectedStars()[-1, 2]
    assert with_flat/without_flat > 1.1

    pt.redetectStars()
    stars = np.array(pt.star_detection_override_data[FF_NAME])
    redetected = stars[np.argmin(np.hypot(stars[:, 1] - STARS[0][0], stars[:, 0] - STARS[0][1])), 2]
    assert with_flat == pytest.approx(redetected, rel=0.005)


def testMarkedStarsAreOnlyMeasuredOnTheAveragePixel(tool, monkeypatch):
    """ In the manual reduction another image may be shown, so the marked stars keep their measurements there. """

    pt, rows = tool
    pointAt(pt, *STARS[0][:2])
    pt.markStar()

    # Other settings of the star fit, with another image on the screen
    pt.star_detection_override_data[FF_NAME] = rows[2:].tolist()
    pt.star_detection_override_settings[FF_NAME] = (pt.config.segment_radius, pt.config.roundness_threshold,
        pt.config.max_feature_ratio, 0.8)
    pt.star_detection_override_enabled = True
    pt.changeMode('manualreduction')
    with monkeypatch.context() as patch:
        patch.setattr(pt, "limitingMagnitudeImage", lambda: np.zeros((HEIGHT, WIDTH), dtype=np.uint8))
        assert len(pt.getDetectedStars()) == 5

    pt.changeMode('skyfit')
    stars = pt.getDetectedStars()
    assert len(stars) == 5
    np.testing.assert_allclose(stars[-1, :2], rows[0, :2], atol=0.05)


def testRightClickRemovesTheNearestStar(tool):
    """ A false detection next to a marked star is removed, and the star stays. The mark of a star which was detected
        later does not come back when the detection is removed. """

    pt, rows = tool
    pt.star_aperture_radius = 5
    pointAt(pt, *STARS[0][:2])
    pt.markStar()

    # The marked star is detected too now, with a false detection 4 px away
    false = rows[0] + [4, 0, 0, 0, 0, 0, 0, 0]
    pt.calstars = {FF_NAME: np.vstack([rows, false]).tolist()}
    pointAt(pt, false[1], false[0])
    pt.unmarkStar()
    np.testing.assert_array_equal(pt.getDetectedStars(), rows)

    pointAt(pt, *STARS[0][:2])
    pt.unmarkStar()
    np.testing.assert_array_equal(pt.getDetectedStars(), rows[1:])


def testRemovedDetectionNextToAnotherOneIsBroughtBack(tool):
    """ A left click on a removed detection brings it back, also with another star within the aperture. """

    pt, rows = tool
    pt.star_aperture_radius = 5
    near = rows[2] + [4, 0, 0, 0, 0, 0, 0, 0]
    pt.calstars = {FF_NAME: np.vstack([rows[2:], near]).tolist()}
    detected = pt.getDetectedStars()

    pointAt(pt, near[1], near[0])
    pt.unmarkStar()
    assert len(pt.getDetectedStars()) == len(detected) - 1
    pt.markStar()
    np.testing.assert_array_equal(pt.getDetectedStars(), detected)
