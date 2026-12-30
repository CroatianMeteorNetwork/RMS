"""
Tests of the clicks on faint sources in SkyFit2. The centre of mass has negative weights for the pixels darker than the
background, so the centroid of a faint source could be far outside the aperture (issue #1345). The clicks are made in
SkyFit2 which runs offscreen on a synthetic night. Skipped when Qt is not available.
"""

import os

import numpy as np
import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

pytest.importorskip("pyqtgraph")
pytest.importorskip("cv2")

from pyqtgraph.Qt import QtCore

# The offscreen SkyFit2 on a synthetic night (fixtures)
from Tests.test_SkyFit2StateBeginningTime import openTool, qapp, quietMessages, stationDir


CTRL, NO_KEY = QtCore.Qt.KeyboardModifier.ControlModifier, QtCore.Qt.KeyboardModifier.NoModifier

# Position of the clicks, aperture radius (px), level of the background and its noise outside the aperture
X, Y = 200, 100
RADIUS = 5
BACKGROUND = 100
NOISE = 15


def openWithSource(openTool, mode, source):
    """ Open SkyFit2 on an image with a noisy background and the given pixels at the position of the clicks. The
        aperture itself has no noise.

    Arguments:
        openTool: [function] Fixture which opens SkyFit2.
        mode: [str] 'manualreduction' or 'skyfit'.
        source: [list] Pixels of the source as (x, y, level), with the position relative to the click and the level
            above the background.

    Return:
        [PlateTool] SkyFit2.
    """

    pt = openTool()
    pt.changeMode(mode)
    pt.star_aperture_radius = RADIUS

    # The noise is a pattern of three levels, so its median is the level of the background
    x_ind, y_ind = np.indices((60, 60)) - 30
    noise = NOISE*((x_ind + y_ind)%3 - 1)*(np.hypot(x_ind, y_ind) > RADIUS)

    # Stars are measured on the average pixel image, and picks on the shown frame
    for image in (pt.img.data, pt.img_handle.ff.avepixel.T):
        image[X - 30:X + 30, Y - 30:Y + 30] = BACKGROUND + noise
        for x, y, level in source:
            image[X + x, Y + y] = BACKGROUND + level

    # Only the centroiding of the click is tested, not the stars found on the image before
    pt.getDetectedStars = lambda *args, **kwargs: None

    return pt


def click(pt, x, y, modifiers=NO_KEY):
    """ Click on a position of the image with the left button. """

    pt.mouse_x, pt.mouse_y = x + 0.5, y + 0.5
    pt.cursor.setMode(0)
    pt.handleStarPick(QtCore.Qt.MouseButton.LeftButton, modifiers)


# A bright pixel on one side and a dark one on the other nearly cancel each other: the sum is 5, and the centre of mass
#   is 76 px away from the click
FAINT = [(4, 0, 50), (-4, 0, -45)]
BRIGHT = [(x, y, 80) for x in range(0, 3) for y in range(1, 4)]


def test_faint_source_is_not_picked(openTool, capsys):
    """ A pick outside the aperture is refused with a message, and can still be set by hand. """

    pt = openWithSource(openTool, 'manualreduction', FAINT)
    x_centroid, _, _, intensity, _, _ = pt.centroid(prev_x_cent=X, prev_y_cent=Y)
    assert (intensity > 0) and (x_centroid > X + 50)

    click(pt, X, Y)
    assert not any(pick['x_centroid'] is not None for pick in pt.pick_list.values())
    assert "outside the aperture" in capsys.readouterr().out

    click(pt, X + 1, Y, modifiers=CTRL)
    pick = pt.pick_list[pt.img.getFrame()]
    assert (pick['x_centroid'], pick['y_centroid']) == (X + 1, Y)


@pytest.mark.parametrize("dx, dy", [(0, 0), (3, 0), (-2, 4), (0.4, -1.5)])
def test_bright_source_is_picked(openTool, capsys, dx, dy):
    """ The picks of brighter sources don't change, also with a click at the edge of the source. """

    pt = openWithSource(openTool, 'manualreduction', BRIGHT)
    click(pt, X + dx, Y + dy)

    pick = pt.pick_list[pt.img.getFrame()]
    assert np.hypot(pick['x_centroid'] - (X + 1), pick['y_centroid'] - (Y + 2)) < 1.5
    assert "Skipping" not in capsys.readouterr().out


def test_faint_star_is_not_selected(openTool, capsys):
    """ A click on a faint star is ignored instead of selecting a star far away, and a brighter one is selected. """

    pt = openWithSource(openTool, 'skyfit', FAINT)
    click(pt, X, Y)
    assert pt.cursor.mode == 0
    assert "outside the aperture" in capsys.readouterr().out

    pt = openWithSource(openTool, 'skyfit', BRIGHT)
    click(pt, X, Y)
    assert pt.cursor.mode == 1
    assert (pt.x_centroid, pt.y_centroid) == pytest.approx((X + 1, Y + 2), abs=0.1)


# The end of a fireball on a sharpened video: a small bright source with a dark ring, which is not the same on all sides.
#   Its pixels nearly cancel those of the source
RING = [(x, y, 150 if max(abs(x), abs(y)) <= 1 else -90 if y < 0 else -70)
        for x in range(-2, 3) for y in range(-2, 3)]


@pytest.mark.parametrize("dx, dy", [(0, 0), (1, 0), (0, 2), (-1, -1)])
def test_dark_ring_around_the_source(openTool, capsys, dx, dy):
    """ The pick is on the source, and not pushed away from it by the dark ring. The ring still counts for the
        intensity. """

    pt = openWithSource(openTool, 'manualreduction', RING)
    click(pt, X + dx, Y + dy)

    pick = pt.pick_list[pt.img.getFrame()]
    assert (pick['x_centroid'], pick['y_centroid']) == pytest.approx((X, Y), abs=0.5)
    assert "Skipping" not in capsys.readouterr().out

    intensity = pt.centroid(prev_x_cent=X, prev_y_cent=Y)[3]
    assert intensity == pytest.approx(sum(level for _, _, level in RING))
