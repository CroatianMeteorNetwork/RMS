""" Test of the great circle which guides the picking in the manual reduction of SkyFit2. The part of the circle
behind the camera is far outside the range of the lens distortion, which folds it back into the image. """

import datetime
import os
import types

import numpy as np
import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

pytest.importorskip("pyqtgraph")

from RMS.Formats.Platepar import Platepar
from RMS.Misc import getRmsRootDir
from Utils.SkyFit2 import PlateTool


TEMPLATE = os.path.join(getRmsRootDir(), 'share', 'platepar_templates', 'template_generic_720p_4mm.cal')


class LineItem(object):
    """ Stand-in for the line on the image, which keeps its data. """

    def setPen(self, pen):
        pass

    def clear(self):
        self.x, self.y, self.connect = [], [], []

    def setData(self, x, y, connect):
        self.x, self.y, self.connect = np.array(x), np.array(y), np.array(connect).astype(bool)


@pytest.mark.parametrize("angle", np.arange(0, 180, 30))
def testGreatCircleHasNoFoldedParts(angle):
    """ The line has no jumps, and runs close to the straight track of the picks through the image centre. """

    pt = PlateTool.__new__(PlateTool)
    pt.platepar = Platepar()
    pt.platepar.read(TEMPLATE)
    pt.meas_ground_points = False
    pt.great_circle_line = LineItem()
    pt.fragment_picks = {}
    pt.fragment_great_circle_lines = {}

    # All frames at the same time
    dt = datetime.datetime(2026, 1, 2, 3, 4, 5)
    pt.img_handle = types.SimpleNamespace(
        currentFrameTime=lambda frame_no=None, dt_obj=False: dt if dt_obj else (2026, 1, 2, 3, 4, 5, 0))

    # Picks along a line through the image centre, where the distortion does not bend it much
    x_centre, y_centre = pt.platepar.X_res/2, pt.platepar.Y_res/2
    direction = np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])
    pt.pick_list = {}
    for frame, dist in enumerate(np.linspace(-100, 100, 5)):
        x, y = np.array([x_centre, y_centre]) + dist*direction
        pt.pick_list[frame] = {'mode': 1, 'x_centroid': x, 'y_centroid': y}

    pt.updateGreatCircle()
    line = pt.great_circle_line

    # The line crosses the whole image
    along = (line.x - x_centre)*direction[0] + (line.y - y_centre)*direction[1]
    assert along.min() < -0.9*y_centre
    assert along.max() > 0.9*y_centre

    # No connected points far apart, and no other lines next to the track
    steps = np.hypot(np.diff(line.x), np.diff(line.y))[line.connect[:-1]]
    assert steps.max() < 10
    across = -(line.x - x_centre)*direction[1] + (line.y - y_centre)*direction[0]
    assert np.abs(across).max() < 60

    # Every part of the track is drawn once (the first and the last sample of the circle are the same point)
    assert np.sum(np.diff(np.sort(along)) < 0.5) <= 1
