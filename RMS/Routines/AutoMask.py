""" Make a draft of the mask from a flat with a small neural network (a U-Net), trained on the flats and the hand-made
    masks of GMN cameras.

The draft has to be checked and corrected in SkyFit2 before it is used, as small objects are often missed. The training
code and the results of the tests are in https://github.com/aman-cs-dev/gmn-sky-mask, see also Guides/AutoMask.md.
"""

from __future__ import print_function, division, absolute_import

import os

import cv2
import numpy as np

from RMS.MLFilter import Interpreter
from RMS.Misc import getRmsRootDir


# The trained network in the share directory. A new version gets a new name, as every version has its own input channels
MODEL_FILE = "automask_unet_v2.tflite"

# Size of the images on which the network works (px)
MODEL_WIDTH, MODEL_HEIGHT = 512, 288

# Side of the square in which a pixel is compared with its surroundings, at the size above (px)
TOPHAT_SIZE = 121

# A pixel is masked if the network gives it at least this probability of being an object. The limit is low, as an object
#   which is not masked does more harm than a bit of sky which is
OBJECT_PROBABILITY_MIN = 0.10


def inputChannels(flat):
    """ Make the two input channels of the network from a flat, in the same way as in the training.

    Arguments:
        flat: [2d uint8 ndarray] Grayscale flat.

    Return:
        [3d float32 ndarray] Channels of the shape (2, MODEL_HEIGHT, MODEL_WIDTH): the brightness relative to the whole
            image (-2 to 2), and how much darker a pixel is than its surroundings (0 to 1.5).
    """

    small = cv2.resize(flat, (MODEL_WIDTH, MODEL_HEIGHT), interpolation=cv2.INTER_AREA).astype(np.float32)

    # Brightness relative to the whole image. The lower limit of the standard deviation keeps the noise of a uniform
    #   flat from being stretched
    relative = np.clip((small - small.mean())/max(float(small.std()), 8.0), -4, 4)/2

    # The closing fills everything that is dark and smaller than the square with the brightness around it, so trees and
    #   buildings in front of a brighter sky stand out in the difference
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (TOPHAT_SIZE, TOPHAT_SIZE))
    tophat = np.clip((cv2.morphologyEx(small, cv2.MORPH_CLOSE, kernel) - small)/128, 0, 1.5)

    return np.stack([relative, tophat]).astype(np.float32)


def predictMask(flat, model_path=None):
    """ Make a draft of the mask from a flat.

    Arguments:
        flat: [2d ndarray] Grayscale flat.

    Keyword arguments:
        model_path: [str] Path to the network. None by default, when the one from the share directory is used.

    Return:
        [2d uint8 ndarray] Mask of the size of the flat (0 = masked, 255 = not masked).
    """

    if model_path is None:
        model_path = os.path.join(getRmsRootDir(), "share", MODEL_FILE)

    # Load the network
    interpreter = Interpreter(model_path)
    interpreter.allocate_tensors()

    # Get the probability that a pixel is an object
    channels = inputChannels(np.clip(flat, 0, 255).astype(np.uint8))
    interpreter.set_tensor(interpreter.get_input_details()[0]['index'], channels[np.newaxis])
    interpreter.invoke()
    probability = interpreter.get_tensor(interpreter.get_output_details()[0]['index'])[0, 0]

    # Mask the objects at the full size of the flat
    height, width = flat.shape
    probability = cv2.resize(probability, (width, height), interpolation=cv2.INTER_LINEAR)

    return np.where(probability >= OBJECT_PROBABILITY_MIN, 0, 255).astype(np.uint8)
