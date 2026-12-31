"""
Tests of loading a SkyFit2 state from a running session (File > Load state) which has nothing in common with the
state: a session started with no input, on images of another size, or with other catalog stars.

The tests run offscreen on a small synthetic night, and are skipped when Qt is not available.
"""

import glob
import os
import shutil

import numpy as np
import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

pytest.importorskip("pyqtgraph")
pytest.importorskip("cv2")

import RMS.ConfigReader as cr
from RMS.Formats import FFfile
from RMS.Formats.Platepar import Platepar
from RMS.Pickling import loadPickle, savePickle
from Utils.SkyFit2 import PlateTool

# The offscreen SkyFit2 on a synthetic night (fixtures)
from Tests.test_SkyFit2StateBeginningTime import HEIGHT, STATE_NAME, STATION_ID, WIDTH, openTool, qapp, \
    quietMessages, stationDir


# Size of the images of the second station
SMALL_WIDTH, SMALL_HEIGHT = 300, 200


@pytest.fixture
def smallDir(stationDir, tmp_path):
    """ A copy of the synthetic night with smaller images. """

    dir_path = str(tmp_path/"small"/STATION_ID)
    shutil.copytree(stationDir, dir_path)

    for ff_path in glob.glob(os.path.join(dir_path, "FF_*.fits")):
        ff_name = os.path.basename(ff_path)
        ff = FFfile.read(dir_path, ff_name)
        ff.array = None
        ff.nrows, ff.ncols = SMALL_HEIGHT, SMALL_WIDTH
        for name in ('avepixel', 'maxpixel', 'stdpixel', 'maxframe'):
            setattr(ff, name, getattr(ff, name)[:SMALL_HEIGHT, :SMALL_WIDTH])
        FFfile.write(ff, dir_path, ff_name, fmt='fits')

    platepar_path = os.path.join(dir_path, "platepar_cmn2010.cal")
    pp = Platepar()
    pp.read(platepar_path)
    pp.X_res, pp.Y_res = SMALL_WIDTH, SMALL_HEIGHT
    pp.write(platepar_path)

    config_path = os.path.join(dir_path, ".config")
    with open(config_path) as f:
        config_str = f.read()
    config_str = config_str.replace("width: {:d}".format(WIDTH), "width: {:d}".format(SMALL_WIDTH))
    config_str = config_str.replace("height: {:d}".format(HEIGHT), "height: {:d}".format(SMALL_HEIGHT))
    with open(config_path, 'w') as f:
        f.write(config_str)

    return dir_path


@pytest.fixture
def openDir(qapp, quietMessages, monkeypatch):
    """ Function which opens SkyFit2 on a folder, or with no input. The windows are closed after the test. """

    # With no input the File Manager opens on its own, and its window waits for the user
    monkeypatch.setattr(PlateTool, "showCalibrationFilesDialog", lambda self, save_ftype=None: None)

    tools = []

    def _open(dir_path=None):

        config = cr.Config() if dir_path is None else cr.loadConfigFromDirectory('.config', dir_path)
        pt = PlateTool(dir_path, config)
        tools.append(pt)
        qapp.processEvents()

        return pt

    yield _open

    for pt in tools:
        pt.close()
        pt.deleteLater()
    qapp.processEvents()


def testLoadStateWithNoInput(openTool, openDir, stationDir):
    """ A state is loaded in a session started with no input, with its images and picks. """

    pt = openTool()
    pt.pick_list = {5: {'x_centroid': 100.0, 'y_centroid': 50.0, 'mode': 1, 'intensity_sum': 1,
                        'photometry_pixels': None, 'background_intensity': 0, 'snr': 1.0, 'saturated': False}}
    pt.saveState()

    pt = openDir()
    assert not pt.hasData()
    pt.loadState(stationDir, STATE_NAME)

    assert pt.img_handle.input_type == 'ff'
    assert pt.img.data.shape == (WIDTH, HEIGHT)
    assert list(pt.pick_list) == [5]

    # The other image and the manual reduction work after it
    pt.nextImg(1)
    pt.changeMode('manualreduction')
    pt.nextImg(1)


@pytest.mark.parametrize("state_is_small", [True, False])
def testLoadStateOfAnotherImageSize(openDir, stationDir, smallDir, state_is_small):
    """ The saturation mask and the view follow the image size of the loaded state. """

    state_dir, session_dir = (smallDir, stationDir) if state_is_small else (stationDir, smallDir)
    size = (SMALL_WIDTH, SMALL_HEIGHT) if state_is_small else (WIDTH, HEIGHT)

    openDir(state_dir).saveState()

    pt = openDir(session_dir)
    pt.loadState(state_dir, STATE_NAME)

    assert pt.img.data.shape == size
    assert pt.saturation_mask.image.shape == size + (4,)

    # The view is limited to the image along one of the axes
    x_limits, y_limits = pt.img_frame.state['limits']['xLimits'], pt.img_frame.state['limits']['yLimits']
    assert (x_limits[1] == size[0]) or (y_limits[1] == size[1])


@pytest.mark.parametrize("stars_visible", [True, False])
def testLoadOldStateWithAnotherCatalog(openTool, stationDir, stars_visible):
    """ A state saved without the names and types of its catalog stars does not take the ones of the session, which
        has another number of stars. The catalog star display is not one of them and stays as in the session. """

    openTool().saveState()

    # Turn the state into one of an older version with a longer catalog
    state = loadPickle(stationDir, STATE_NAME)
    for key in [key for key in state if key.startswith('catalog_stars_') or key.startswith('_star_label')]:
        del state[key]
    state['catalog_stars'] = np.vstack([state['catalog_stars'], state['catalog_stars']])
    savePickle(state, stationDir, STATE_NAME)

    pt = openTool()
    pt.catalog_stars_visible = stars_visible
    pt.loadState(stationDir, STATE_NAME)

    assert len(pt.catalog_stars) == len(state['catalog_stars'])
    assert pt.catalog_stars_spectral_type is None
    assert pt.catalog_stars_visible is stars_visible
