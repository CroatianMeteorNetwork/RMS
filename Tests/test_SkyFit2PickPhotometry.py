"""
Tests of the photometry of the manual reduction picks in SkyFit2. The pixels coloured on a frame are measured on that
frame: also when the maxpixel or the avepixel (SkyFit mode) is shown when the photometry is computed, and before the
picks are saved. The FF file tests run on SkyFit2 offscreen, and are skipped when Qt is not available.
"""

import glob
import os
import types

import numpy as np
import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

pytest.importorskip("pyqtgraph")
pytest.importorskip("cv2")

import RMS.ConfigReader as cr
from RMS.Formats import FFfile
from Utils.SkyFit2 import PlateTool

# The offscreen SkyFit2 on a synthetic night (fixtures)
from Tests.test_SkyFit2StateBeginningTime import openTool, qapp, quietMessages, stationDir


# A 6x6 block of coloured pixels. The meteor covers its lower half on the frame of the pick, and its upper half,
#   brighter, on the next frame. So the maxpixel has more light in the block than any of the frames
PICK_FRAME = 100
PIXELS = [(x, y) for x in range(300, 306) for y in range(200, 206)]
METEOR_LEVEL = 150
NEXT_FRAME_LEVEL = 220


@pytest.fixture
def meteorDir(stationDir):
    """ The synthetic night with one FF file, with the meteor on two frames. """

    ff_names = sorted(os.path.basename(path) for path in glob.glob(os.path.join(stationDir, "FF_*.fits")))
    os.remove(os.path.join(stationDir, ff_names[1]))

    ff = FFfile.read(stationDir, ff_names[0])
    ff.maxpixel[203:206, 300:306] = METEOR_LEVEL
    ff.maxframe[203:206, 300:306] = PICK_FRAME
    ff.maxpixel[200:203, 300:306] = NEXT_FRAME_LEVEL
    ff.maxframe[200:203, 300:306] = PICK_FRAME + 1
    ff.array = None
    FFfile.write(ff, stationDir, ff_names[0], fmt='fits')

    return stationDir


def openPick(openTool):
    """ SkyFit2 in manual reduction on the frame of the pick, with its pixels coloured and not measured yet.

    Arguments:
        openTool: [function] The fixture which opens SkyFit2.

    Return:
        pt, pick, signal: [PlateTool, dict, int] SkyFit2, the pick, and the light of the meteor above the background
            on the frame of the pick.
    """

    pt = openTool()
    pt.changeMode('manualreduction')
    pt.nextImg(PICK_FRAME - pt.img.getFrame())

    pick = {'x_centroid': 302.5, 'y_centroid': 204.0, 'mode': 1, 'intensity_sum': 1, 'photometry_pixels': PIXELS[:],
            'background_intensity': 0, 'snr': 1.0, 'saturated': False}
    pt.pick_list[PICK_FRAME] = pick

    avepixel = pt.img_handle.ff.avepixel.astype(int)
    signal = np.sum(METEOR_LEVEL - avepixel[203:206, 300:306])

    return pt, pick, signal


def savedIntensities(dir_path):
    """ The integrated pixel values in the ECSV file of the folder.

    Arguments:
        dir_path: [str] Path to the folder.

    Return:
        [list] The values as integers.
    """

    ecsv_path, = glob.glob(os.path.join(dir_path, "*.ecsv"))
    with open(ecsv_path) as f:
        lines = [line.strip().split(',') for line in f if not line.startswith('#')]

    index = lines[0].index('integrated_pixel_value')

    return [int(line[index]) for line in lines[1:]]


@pytest.mark.parametrize("measured_before", [True, False])
def test_maxpixel_view_does_not_change_the_photometry(openTool, meteorDir, measured_before):
    """ Leaving the frame with the maxpixel shown measures the pick on its frame, also if the pixels were coloured on
        the maxpixel and never measured before. """

    pt, pick, signal = openPick(openTool)
    if measured_before:
        pt.computeIntensitySum()
        assert pick['intensity_sum'] == pytest.approx(signal, rel=0.05)

    pt.toggleImageType()
    assert pt.img.img_showing == 'maxpixel'
    pt.nextImg(1)

    assert pick['intensity_sum'] == pytest.approx(signal, rel=0.05)

    # The maxpixel is still shown
    assert pt.img.img_showing == 'maxpixel'


def test_saving_in_skyfit_mode_measures_the_frame(openTool, meteorDir):
    """ Ctrl+S in SkyFit mode, where the avepixel is shown, saves the photometry of the frame every time. """

    pt, pick, signal = openPick(openTool)
    pt.changeMode('skyfit')

    for _ in range(2):
        pt.saveFTPdetectinfo(ECSV_saved=pt.saveECSV())
        assert savedIntensities(meteorDir) == [pytest.approx(signal, rel=0.05)]
        assert pick['intensity_sum'] == pytest.approx(signal, rel=0.05)

    assert pt.img.img_showing == 'avepixel'


def test_ecsv_has_the_photometry_of_the_shown_frame(openTool, meteorDir):
    """ The pixels coloured on the last frame are measured when the picks are saved without leaving it. """

    pt, _, signal = openPick(openTool)
    assert pt.saveECSV()

    assert savedIntensities(meteorDir) == [pytest.approx(signal, rel=0.05)]


def test_dfn_image_is_measured_as_shown():
    """ A DFN image has no frames: it is shown as the avepixel in manual reduction, and is measured there (with the
        DFN exposure correction of 431). """

    data = np.full((640, 360), 20.0)
    for x, y in PIXELS:
        data[x, y] = 70.0

    pick = {'photometry_pixels': PIXELS[:], 'intensity_sum': 1, 'background_intensity': 0, 'snr': 1.0,
            'saturated': False}

    pt = PlateTool.__new__(PlateTool)
    pt.img = types.SimpleNamespace(data=data, img_showing='avepixel', frameImage=lambda: None)
    pt.img_handle = types.SimpleNamespace(input_type='dfn')
    pt.config = cr.Config()
    pt.dark, pt.flat_struct, pt.mask = None, None, None
    pt.no_background_subtraction, pt.peripheral_background_subtraction = False, False
    pt.saturation_threshold = 250
    pt.getCurrentPick = lambda: pick

    pt.computeIntensitySum()

    assert pick['intensity_sum'] == 431*50*len(PIXELS)
