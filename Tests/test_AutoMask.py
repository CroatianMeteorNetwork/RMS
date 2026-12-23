""" Tests of the draft of the mask which is made from a flat by a small neural network (RMS.Routines.AutoMask). """

import numpy as np
import pytest

pytest.importorskip("cv2")

from RMS.MLFilter import TFLITE_AVAILABLE
from RMS.Routines.AutoMask import MODEL_HEIGHT, MODEL_WIDTH, inputChannels, predictMask


def syntheticFlat(height, width, with_hill=True):
    """ Make a flat with a sky which is brighter towards the horizon, and a dark hill at the bottom.

    Return:
        [tuple] Flat and a boolean array which is True on the hill.
    """

    y, x = np.mgrid[:height, :width]
    hill = with_hill & (y/height > 0.86 + 0.035*np.sin(14*x/width))

    rng = np.random.default_rng(3)
    flat = np.where(hill, 18, 110 + 50*y/height) + rng.normal(0, 3, (height, width))

    return np.clip(flat, 0, 255).astype(np.uint8), hill


def testUniformFlatHasNoStructure():
    """ The noise of a uniform flat is not stretched, so both channels are close to zero. """

    rng = np.random.default_rng(1)
    flat = (120 + rng.integers(-2, 3, (720, 1280))).astype(np.uint8)

    channels = inputChannels(flat)

    assert channels.shape == (2, MODEL_HEIGHT, MODEL_WIDTH)
    assert channels.dtype == np.float32
    assert np.abs(channels).max() < 0.2


def testDarkObjectStandsOut():
    """ A dark object is darker than the image in the first channel, and stands out from the sky in the second. """

    flat = np.full((720, 1280), 200, dtype=np.uint8)
    flat[300:400, 600:700] = 20

    relative, tophat = inputChannels(flat)

    # The object is at (260, 140) at the size of the network
    assert relative[140, 260] == -2
    assert tophat[140, 260] == pytest.approx(180/128)
    assert tophat[10, 10] == 0


@pytest.mark.skipif(not TFLITE_AVAILABLE, reason="No TFLite runtime is installed")
@pytest.mark.parametrize("height, width", [(720, 1280), (1080, 1920), (576, 720)])
def testHillIsMasked(height, width):
    """ The hill is masked and the sky is not, on images of different sizes. """

    flat, hill = syntheticFlat(height, width)

    mask = predictMask(flat)

    assert mask.shape == flat.shape
    assert set(np.unique(mask)) == {0, 255}
    assert np.mean(mask[hill] == 0) > 0.98
    assert np.mean(mask[~hill] == 0) < 0.06


@pytest.mark.skipif(not TFLITE_AVAILABLE, reason="No TFLite runtime is installed")
def testClearSkyIsNotMasked():
    """ Nothing is masked on a flat without objects. """

    flat, _ = syntheticFlat(720, 1280, with_hill=False)

    assert np.mean(predictMask(flat) == 0) < 0.001
