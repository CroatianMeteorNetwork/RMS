""" Tests of the navigation slider of SkyFit2: it moves through the images in SkyFit mode, and through the frames of
the video or the FF file in manual reduction. They run offscreen, and are skipped when Qt is not available. """

import os

import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

pytest.importorskip("pyqtgraph")
pytest.importorskip("cv2")

# The offscreen SkyFit2 on a synthetic night (fixtures)
from Tests.test_SkyFit2StateBeginningTime import TIME_1, openTool, qapp, quietMessages, stationDir


def testSliderFollowsTheMode(openTool):
    """ The slider has the images in SkyFit mode and the frames of the FF file in manual reduction, and keeps the
        image when the mode changes. """

    pt = openTool()
    slider, label = pt.image_navigation_slider, pt.image_navigation_label
    slider.setValue(2)
    assert pt.img_handle.current_ff_index == 1

    pt.changeMode('manualreduction')
    assert (slider.minimum(), slider.maximum(), slider.value()) == (0, 255, pt.img.getFrame())

    # The slider moves the frame, and follows the frame changed with the keys
    slider.setValue(100)
    assert pt.img.getFrame() == 100
    pt.nextImg(-10)
    assert (slider.value(), label.text()) == (90, 'Frame: 90 / 255')
    assert pt.img_handle.current_ff_index == 1

    pt.changeMode('skyfit')
    assert (slider.minimum(), slider.maximum(), slider.value()) == (1, 2, 2)
    assert label.text() == 'Image: 2 / 2'
    slider.setValue(1)
    assert pt.img_handle.current_ff_index == 0


def testSliderOnVideo(openTool):
    """ A video has no images to go through, so the slider is only shown in manual reduction. """

    pt = openTool("fireball.avi", beginning_time=TIME_1)
    slider = pt.image_navigation_slider
    assert slider.isHidden()

    pt.changeMode('manualreduction')
    assert not slider.isHidden()
    slider.setValue(slider.maximum())
    assert pt.img.getFrame() == pt.img_handle.total_frames - 1

    # Dragging loads the frame only when the slider is released
    slider.setSliderDown(True)
    slider.setSliderPosition(3)
    assert pt.img.getFrame() == pt.img_handle.total_frames - 1
    slider.setSliderDown(False)
    assert pt.img.getFrame() == 3

    pt.changeMode('skyfit')
    assert slider.isHidden()
