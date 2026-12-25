"""
Tests of the photometry of the manual reduction picks in SkyFit2. The pixels coloured on a frame are measured on that
frame: also when the maxpixel or the avepixel (SkyFit mode) is shown when the photometry is computed, and before the
picks are saved. The photometry pixels file (--photpixels, or Save Photometry Pixels in the GUI) has the pixels of the
same measurement. The FF file tests run on SkyFit2 offscreen, and are skipped when Qt is not available.
"""

import glob
import os
import types

import numpy as np
import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

pytest.importorskip("pyqtgraph")
pytest.importorskip("cv2")

from astropy.io import ascii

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


def measuringTool(input_type='ff', star_pixel=None, nobg=False, peribg=False):
    """ A stand-in for SkyFit2 with what the photometry uses and no GUI, on a frame with the coloured pixels 50 above
        a flat background of 20.

    Keyword arguments:
        input_type: [str] Input type of the image handle. 'ff' by default.
        star_pixel: [tuple] Pixel (x, y) with a star on the avepixel. None by default.
        nobg: [bool] No background subtraction. False by default.
        peribg: [bool] Subtract the peripheral background. False by default.

    Return:
        pt, pick: [PlateTool, dict] The stand-in, and the pick with its pixels coloured and not measured yet.
    """

    avepixel = np.full((640, 360), 20.0)
    data = avepixel.copy()
    for x, y in PIXELS:
        data[x, y] = 70.0

    if star_pixel is not None:
        avepixel[star_pixel] = 200.0

    pick = {'photometry_pixels': PIXELS[:], 'intensity_sum': 1, 'background_intensity': 0, 'snr': 1.0,
            'saturated': False}

    pt = PlateTool.__new__(PlateTool)
    pt.img = types.SimpleNamespace(data=data, img_showing='frame', frameImage=lambda: None)
    pt.img_handle = types.SimpleNamespace(input_type=input_type, use_fr_files=False,
                                          ff=types.SimpleNamespace(avepixel=avepixel.T))
    pt.config = cr.Config()
    pt.dark, pt.flat_struct, pt.mask = None, None, None
    pt.no_background_subtraction, pt.peripheral_background_subtraction = nobg, peribg
    pt.saturation_threshold = 250
    pt.save_photometry_pixels = True
    pt.getCurrentPick = lambda: pick

    return pt, pick


def test_dfn_image_is_measured_as_shown():
    """ A DFN image has no frames: it is shown as the avepixel in manual reduction, and is measured there (with the
        DFN exposure correction of 431). """

    pt, pick = measuringTool(input_type='dfn')
    pt.img.img_showing = 'avepixel'

    pt.computeIntensitySum()

    assert pick['intensity_sum'] == 431*50*len(PIXELS)


@pytest.mark.parametrize("background_kwargs, background", [
    (dict(nobg=True), 0.0),
    (dict(peribg=True), 20.0),
    (dict(), 20.0),
    ])
def test_pixel_values_add_up_to_the_intensity_sum(background_kwargs, background):
    """ With every background subtraction (none, peripheral, avepixel) the stored pixels are the coloured ones, with
        the frame value as raw intensity, the background that was subtracted, and background-subtracted intensities
        whose sum is the intensity sum of the pick. """

    pt, pick = measuringTool(**background_kwargs)
    pt.computeIntensitySum()
    values = pick['photometry_pixel_values']

    assert sorted(zip(values['x'], values['y'])) == sorted(PIXELS)
    assert np.allclose(values['intensity_raw'], 70)
    assert np.allclose(values['background'], background)
    assert np.allclose(values['intensity_nobg'], 70 - background)
    assert np.sum(values['intensity_nobg']) == pytest.approx(pick['intensity_sum'])


def test_star_masked_pixels_are_left_out_of_the_intensity_sum():
    """ A coloured pixel on a star of the avepixel does not count in the intensity sum: its background and its
        background-subtracted intensity are NaN, and the other pixels add up to the sum. """

    pt, pick = measuringTool(star_pixel=PIXELS[7])
    pt.computeIntensitySum()
    values = pick['photometry_pixel_values']
    on_star = (values['x'] == PIXELS[7][0]) & (values['y'] == PIXELS[7][1])

    assert np.count_nonzero(on_star) == 1
    assert np.array_equal(np.isnan(values['intensity_nobg']), on_star)
    assert np.array_equal(np.isnan(values['background']), on_star)
    assert pick['intensity_sum'] == 50*(len(PIXELS) - 1)
    assert np.nansum(values['intensity_nobg']) == pytest.approx(pick['intensity_sum'])


def test_values_are_only_kept_from_the_last_computation_with_the_option_on():
    """ The values are not stored with the option off, and a new computation drops the old ones: with the option off,
        or with the coloured pixels removed, nothing of a previous photometry is left to be saved. """

    pt, pick = measuringTool()

    for option, pixels in [(False, PIXELS), (True, PIXELS), (False, PIXELS), (True, PIXELS), (True, [])]:
        pt.save_photometry_pixels = option
        pick['photometry_pixels'] = pixels[:]
        pt.computeIntensitySum()

        assert ('photometry_pixel_values' in pick) == (option and len(pixels) > 0)


@pytest.mark.parametrize("img_showing", ['frame', 'maxpixel', 'avepixel'])
def test_pixel_values_are_those_of_the_frame(openTool, meteorDir, img_showing):
    """ The raw intensities are read from the frame of the pick, like the intensity sum, also while the maxpixel or
        the avepixel (SkyFit mode) is shown. """

    pt, pick, _ = openPick(openTool)
    pt.save_photometry_pixels = True
    frame = pt.img.data.copy()

    if img_showing == 'maxpixel':
        pt.toggleImageType()
    elif img_showing == 'avepixel':
        pt.changeMode('skyfit')
    assert pt.img.img_showing == img_showing

    pt.computeIntensitySum()
    values = pick['photometry_pixel_values']

    assert np.array_equal(values['intensity_raw'], frame[values['x'], values['y']])
    assert np.count_nonzero(values['intensity_raw'] == METEOR_LEVEL) == len(PIXELS)//2
    assert int(abs(np.nansum(values['intensity_nobg']))) == pick['intensity_sum']


def test_saved_pixels_match_the_ecsv_picks(openTool, meteorDir, capsys):
    """ The pixels file is next to the ECSV file, with the same name and a _photometry_pixels.csv ending, and astropy
        reads it. Its rows join the picks by the datetime; a pixel at the position of a pick has the sky coordinates
        of the pick (to the last written digit), and the pixels of a pick add up to its integrated pixel value. The
        pick whose photometry was computed with the option off is not in the file and is reported. """

    # The pick of the frame measured with the option off, then a pick on the next frame, at the centre of a pixel
    pt, pick, _ = openPick(openTool)
    pt.computeIntensitySum()
    pt.nextImg(1)
    pt.pick_list[PICK_FRAME + 1] = dict(pick, x_centroid=302.0, y_centroid=201.0, photometry_pixels=PIXELS[:])

    # Without the option only the ECSV file is saved
    assert pt.saveECSV()
    assert not glob.glob(os.path.join(meteorDir, "*_photometry_pixels.csv"))

    pt.save_photometry_pixels = True
    assert pt.saveECSV()

    ecsv_path, = glob.glob(os.path.join(meteorDir, "*.ecsv"))
    pixels_path, = glob.glob(os.path.join(meteorDir, "*_photometry_pixels.csv"))
    assert pixels_path == ecsv_path[:-len('.ecsv')] + "_photometry_pixels.csv"

    picks = ascii.read(ecsv_path, format='ecsv')
    pixels = ascii.read(pixels_path, format='ecsv')

    assert pixels.colnames == ['datetime', 'frame', 'fragment', 'x_image', 'y_image', 'ra', 'dec', 'azimuth',
                               'altitude', 'intensity_raw', 'background', 'intensity_nobg']
    assert pixels['x_image'].dtype.kind == 'i'
    assert str(pixels['ra'].unit) == 'deg'
    assert pixels.meta['ecsv_file'] == os.path.basename(ecsv_path)

    assert sorted(zip(pixels['x_image'], pixels['y_image'])) == sorted(PIXELS)
    assert set(pixels['frame']) == {PICK_FRAME + 1}
    assert set(pixels['fragment']) == {0}
    assert set(pixels['datetime']) == {picks['datetime'][1]}

    at_pick, = pixels[(pixels['x_image'] == 302) & (pixels['y_image'] == 201)]
    for coord in ['ra', 'dec', 'azimuth', 'altitude']:
        assert abs(at_pick[coord] - picks[coord][1]) <= 1.5e-6

    assert int(abs(np.nansum(pixels['intensity_nobg']))) == picks['integrated_pixel_value'][1]

    assert "frames {:d} were not saved".format(PICK_FRAME) in capsys.readouterr().out


def test_checkbox_follows_the_option_of_a_loaded_state(openTool, meteorDir):
    """ The checkbox turns the option on, and shows the option of a state loaded in a running session. """

    pt = openTool()
    checkbox = pt.tab.settings.save_photometry_pixels
    assert not pt.save_photometry_pixels and not checkbox.isChecked()

    # Save a state with the option on
    checkbox.click()
    assert pt.save_photometry_pixels and checkbox.isChecked()
    pt.saveState()
    state_name, = [os.path.basename(path) for path in glob.glob(os.path.join(meteorDir, "*_latest.state"))]

    # Load it with the option off
    checkbox.click()
    assert not pt.save_photometry_pixels and not checkbox.isChecked()
    pt.loadState(meteorDir, state_name)

    assert pt.save_photometry_pixels
    assert pt.tab.settings.save_photometry_pixels.isChecked()
