"""
Tests of the dark and the flat in the star extraction of SkyFit2 (the Star Detection tab).

SkyFit2 keeps the loaded dark and flat in the orientation of the shown image, but the stars are extracted from the
files, which are transposed to it. Frames of another shape are not applied, so the re-detection of an image which is not
square silently left them out. The tests run offscreen on a synthetic night.
"""

import os

import numpy as np
import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

pytest.importorskip("pyqtgraph")
pytest.importorskip("cv2")

from RMS.ExtractStars import extractStarsFF
from RMS.Routines.Image import FlatStruct

# The offscreen SkyFit2 on a synthetic night with stars (fixtures)
from Tests.test_SkyFit2MarkStars import FF_NAME, starDir, tool
from Tests.test_SkyFit2StateBeginningTime import HEIGHT, WIDTH, openTool, qapp, quietMessages, stationDir


@pytest.fixture
def calibratedTool(tool):
    """ SkyFit2 with a dark and a flat which are different along both axes.

    Return:
        (pt, dark, flat): [tuple] The tool, and the frames in the orientation of the files.
    """

    pt, _ = tool
    y_ind, x_ind = np.indices((HEIGHT, WIDTH))
    dark = np.where(y_ind < 120, 3, 6).astype(np.uint8)
    flat = np.where(x_ind < 250, 100.0, 140.0) + np.where(y_ind < 120, 0.0, 15.0)

    pt.dark = dark.T
    pt.flat_struct = FlatStruct(flat.T)

    return pt, dark, flat


def testRedetectionAppliesTheDarkAndTheFlat(calibratedTool):
    """ The re-detected stars are the ones which the star extractor finds with the dark and the flat. """

    pt, dark, flat = calibratedTool

    def intensities(star_list):
        order = np.argsort(star_list[1])
        return np.array(star_list[4])[order]

    flat_struct = FlatStruct(flat)
    flat_struct.flat_avg = pt.flat_struct.flat_avg
    expected = intensities(extractStarsFF(pt.dir_path, FF_NAME, config=pt.config, dark=dark,
        flat_struct=flat_struct))
    plain = intensities(extractStarsFF(pt.dir_path, FF_NAME, config=pt.config))
    assert np.max(np.abs(expected/plain - 1)) > 0.05

    pt.redetectStars()
    stars = np.array(pt.star_detection_override_data[FF_NAME])
    np.testing.assert_allclose(stars[np.argsort(stars[:, 1]), 2], expected, rtol=1e-6)


def testNoiseOfTheNightIsMeasuredAgainWithAnotherFlat(calibratedTool, monkeypatch):
    """ The noise factor for the S/N of the re-detected stars belongs to the dark and the flat it was measured with. """

    import Utils.SkyFit2 as SF

    pt, dark, flat = calibratedTool
    shapes = []

    def measureNightSkyNoise(*args, **kwargs):
        shapes.append((kwargs['dark'].shape, kwargs['flat_struct'].flat_img.shape))
        return None

    monkeypatch.setattr(SF, "measureNightSkyNoise", measureNightSkyNoise)
    settings = (pt.config.segment_radius, pt.config.roundness_threshold, pt.config.max_feature_ratio, 0.5)
    pt.redetectionNoiseFactor(settings)
    pt.redetectionNoiseFactor(settings)
    assert shapes == [((HEIGHT, WIDTH), (HEIGHT, WIDTH))]

    pt.flat_struct = FlatStruct(flat.T + 20)
    pt.redetectionNoiseFactor(settings)
    assert len(shapes) == 2
