"""
Tests of the fragments and flares in the manual reduction of SkyFit2. The picks are made with clicks in SkyFit2 which
runs offscreen on a synthetic night, and are checked in the saved ECSV files. Skipped when Qt is not available.
"""

import datetime
import glob
import os
import types

import numpy as np
import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

pytest.importorskip("pyqtgraph")
pytest.importorskip("cv2")

from pyqtgraph.Qt import QtCore, QtGui, QtTest, QtWidgets

import Utils.SkyFit2 as SF
from RMS.Astrometry.ApplyAstrometryECSV import applyAstrometryECSV
from RMS.Formats import FFfile
from RMS.Formats.FTPdetectinfo import readFTPdetectinfo
from RMS.Routines.CustomPyqtgraphClasses import fragmentStyle

# The offscreen SkyFit2 on a synthetic night (fixtures)
from Tests.test_SkyFit2StateBeginningTime import STATE_NAME, openTool, qapp, quietMessages, stationDir


# Frames of the fireball, and the level of the light of the main and the additional fragment above the background
FRAMES = list(range(100, 106))
MAIN_LEVEL, FRAGMENT_LEVEL = 150, 90

# Columns of the files before there were fragments
MAIN_COLUMNS = ("datetime,ra,dec,azimuth,altitude,x_image,y_image,integrated_pixel_value,background_pixel_value,"
                "saturated_pixels,mag_data,err_minus_mag,err_plus_mag,snr").split(',')

LEFT, RIGHT = QtCore.Qt.MouseButton.LeftButton, QtCore.Qt.MouseButton.RightButton
CTRL, NO_KEY = QtCore.Qt.KeyboardModifier.ControlModifier, QtCore.Qt.KeyboardModifier.NoModifier


def position(frame, fragment_id=0):
    """ True position of a fragment on the image.

    Arguments:
        frame: [int] Frame.

    Keyword arguments:
        fragment_id: [int] Number of the fragment, which are 12 px apart. 0 by default (the main fragment).

    Return:
        [tuple] x, y.
    """

    i = frame - FRAMES[0]
    return 200 + 16*i, 100 + 8*i + 12*fragment_id


@pytest.fixture
def fireballDir(stationDir):
    """ The synthetic night, with a main fragment and one additional fragment on the first FF file. """

    ff_name = sorted(os.path.basename(path) for path in glob.glob(os.path.join(stationDir, "FF_*.fits")))[0]
    ff = FFfile.read(stationDir, ff_name)

    # Every fragment is a square of 5x5 px
    for frame in FRAMES:
        for fragment_id, level in ((0, MAIN_LEVEL), (1, FRAGMENT_LEVEL)):
            x, y = position(frame, fragment_id)
            square = (slice(y - 2, y + 3), slice(x - 2, x + 3))
            ff.maxpixel[square] = ff.avepixel[square] + level
            ff.maxframe[square] = frame

    ff.array = None
    FFfile.write(ff, stationDir, ff_name, fmt='fits')

    return stationDir


@pytest.fixture
def pt(openTool, fireballDir):
    """ SkyFit2 in manual reduction on the synthetic fireball. """

    pt = openTool()
    pt.changeMode('manualreduction')

    # A global shutter, so the times are those of the frames
    pt.config.deinterlace_order = -2

    return pt


def goTo(pt, frame):
    """ Show a frame.

    Arguments:
        pt: [PlateTool] SkyFit2.
        frame: [int] Frame.
    """

    pt.nextImg(frame - pt.img.getFrame())
    assert pt.img.getFrame() == frame


def select(pt, fragment_id):
    """ Select the fragment to pick in the tab. """

    pt.tab.annotations.selectFragment(fragment_id)


def click(pt, x, y, button=LEFT, colour=False, modifiers=CTRL):
    """ Click on the image.

    Arguments:
        pt: [PlateTool] SkyFit2.
        x, y: [float] Position of the click.

    Keyword arguments:
        button: [Qt.MouseButton] Mouse button, the left one by default.
        colour: [bool] Colour the pixels (as with SHIFT). False by default.
        modifiers: [Qt.KeyboardModifier] Held keys. CTRL by default, which takes the position of the click.
    """

    pt.mouse_x, pt.mouse_y = x + 0.5, y + 0.5
    pt.cursor.setMode(2 if colour else 0)
    pt.handleStarPick(button, modifiers)
    pt.cursor.setMode(0)


def pickFragment(pt, fragment_id, frames, colour=False):
    """ Pick a fragment on the given frames, at its true positions.

    Arguments:
        pt: [PlateTool] SkyFit2.
        fragment_id: [int] Number of the fragment.
        frames: [list] Frames to pick.

    Keyword arguments:
        colour: [bool] Colour its pixels too. False by default.
    """

    select(pt, fragment_id)
    for frame in frames:
        goTo(pt, frame)
        click(pt, *position(frame, fragment_id))
        if colour:
            click(pt, *position(frame, fragment_id), colour=True)


def pressKey(pt, key, modifiers=NO_KEY, monkeypatch=None):
    """ Press a key.

    Arguments:
        pt: [PlateTool] SkyFit2.
        key: [Qt.Key] The key.

    Keyword arguments:
        modifiers: [Qt.KeyboardModifier] Held modifier keys, none by default.
        monkeypatch: [MonkeyPatch] Needed to hold modifier keys. None by default.
    """

    if monkeypatch is not None:
        for name in ('keyboardModifiers', 'queryKeyboardModifiers'):
            monkeypatch.setattr(QtWidgets.QApplication, name, staticmethod(lambda: modifiers | NO_KEY))

    event = QtGui.QKeyEvent(QtCore.QEvent.Type.KeyPress, int(key), modifiers)
    pt.keyPressEvent(event)
    pt.keyReleaseEvent(QtGui.QKeyEvent(QtCore.QEvent.Type.KeyRelease, int(key), modifiers))


def save(pt):
    """ Save the ECSV file and read it.

    Arguments:
        pt: [PlateTool] SkyFit2.

    Return:
        path, header, names, rows: [str, list, list, list] Path to the file, its header lines, the names of the
            columns, and the rows as {name: value} with the values as strings.
    """

    assert pt.saveECSV()
    path, = glob.glob(os.path.join(pt.dir_path, "*_RMS_*.ecsv"))
    with open(path) as f:
        lines = f.read().splitlines()

    header = [line for line in lines if line.startswith('#')]
    names, *rows = [[value.strip() for value in line.split(',')] for line in lines if not line.startswith('#')]
    assert all(len(row) == len(names) for row in rows)

    # The header declares the same columns
    assert [line.split('name: ')[1].split(',')[0] for line in header if 'datatype: ' in line] == names

    return path, header, names, [dict(zip(names, row)) for row in rows]


def writeOldFile(path, new_path):
    """ Write an ECSV file as it was before there were fragments, from a file with them.

    Arguments:
        path: [str] Path to the file with the fragments.
        new_path: [str] Path to the new file.
    """

    with open(path) as f:
        lines = f.read().splitlines()
    with open(new_path, 'w') as f:
        for line in lines:
            f.write((line if line.startswith('#') else ','.join(line.split(',')[:14])) + "\n")


def test_reduction_without_fragments_has_the_same_file_as_before(pt):
    """ Without fragments and annotations, the file has only the columns which it always had. """

    pickFragment(pt, 0, FRAMES)
    _, header, names, rows = save(pt)

    assert names == MAIN_COLUMNS
    assert "# - {no_frags: 1}" in header
    assert len(rows) == len(FRAMES)

    # Marks which are set and taken back leave nothing in the file
    for key in (QtCore.Qt.Key.Key_B, QtCore.Qt.Key.Key_X):
        pressKey(pt, key)
        assert save(pt)[2] != MAIN_COLUMNS
        pressKey(pt, key)
        assert save(pt)[2] == MAIN_COLUMNS


def test_fragments_do_not_change_the_main_fragment(pt):
    """ The columns of the main fragment are the same with and without additional fragments. """

    pickFragment(pt, 0, FRAMES, colour=True)
    _, _, _, rows_before = save(pt)

    pickFragment(pt, 1, FRAMES[2:5])
    pickFragment(pt, 3, FRAMES[1:3])
    _, header, names, rows = save(pt)

    assert names[:14] == MAIN_COLUMNS
    assert "# - {no_frags: 4}" in header
    for before, after in zip(rows_before, rows):
        assert {name: after[name] for name in MAIN_COLUMNS} == before

    # Every fragment has the same columns, also number 2 which was not picked
    assert names[14:17] == ['frame_number', 'flare', 'trajectory_use']
    assert names[17:] == [name + str(k) for k in (1, 2, 3) for name in MAIN_COLUMNS]
    assert all(row['x_image2'] == '' for row in rows)

    # The positions are on the right frames
    for row in rows:
        frame = int(row['frame_number'])
        assert (row['x_image1'] != '') == (frame in FRAMES[2:5])
        if row['x_image1']:
            assert (float(row['x_image1']), float(row['y_image1'])) == position(frame, 1)


def test_only_coloured_fragments_have_a_magnitude(pt):
    """ A fragment without coloured pixels has no invented magnitude. """

    pickFragment(pt, 0, FRAMES, colour=True)
    pickFragment(pt, 1, FRAMES[:2], colour=True)
    pickFragment(pt, 1, FRAMES[2:])
    pickFragment(pt, 2, FRAMES[:2])
    rows = save(pt)[3]

    light = ('integrated_pixel_value', 'background_pixel_value', 'mag_data', 'err_minus_mag', 'err_plus_mag')
    for i, row in enumerate(rows):
        assert all((row[name + '1'] != '') == (i < 2) for name in light)
        assert all(row[name + '2'] == '' for name in light)
        assert (row['ra1'] != '') and ((row['ra2'] != '') == (i < 2))


def test_photometry_of_close_fragments(pt):
    """ The light of a fragment is not a part of the background of the other, and no pixel is counted twice. """

    pt.cursor.setRadius(5)
    frame = FRAMES[0]
    pickFragment(pt, 0, [frame], colour=True)
    pickFragment(pt, 1, [frame], colour=True)

    # Try to colour the main fragment as a part of the additional one, and go on as in the program
    click(pt, *position(frame), colour=True)
    goTo(pt, frame + 1)

    row, = save(pt)[3]
    assert float(row['integrated_pixel_value']) == pytest.approx(25*MAIN_LEVEL, rel=0.05)
    assert float(row['integrated_pixel_value1']) == pytest.approx(25*FRAGMENT_LEVEL, rel=0.05)


def test_only_additional_fragments_are_saved(pt):
    """ The main fragment can be outside of the image of a station which sees another one. """

    pickFragment(pt, 1, FRAMES[:4])
    path, _, _, rows = save(pt)

    assert [int(row['frame_number']) for row in rows] == FRAMES[:4]
    assert all((row['x_image'] == '') and (row['flare'] == '') and row['datetime'] for row in rows)

    pt.clearAllPicks()
    pt.loadPicksFromFile({'file_path': path})
    assert save(pt)[3] == rows


def test_file_is_loaded_and_saved_the_same(pt):
    """ The positions and the marks of all fragments survive saving and loading. """

    pickFragment(pt, 0, FRAMES)
    pressKey(pt, QtCore.Qt.Key.Key_B)
    goTo(pt, FRAMES[1])
    pressKey(pt, QtCore.Qt.Key.Key_X)
    pickFragment(pt, 1, FRAMES[2:5])
    path, _, names, rows = save(pt)
    assert [row['flare'] for row in rows] == ['False']*5 + ['True']
    assert [row['trajectory_use'] for row in rows] == ['True', 'False'] + ['True']*4

    # Files edited by hand can end with an empty line
    with open(path, 'a') as f:
        f.write("\n")

    pt.clearAllPicks()
    pt.loadPicksFromFile({'file_path': path})
    assert save(pt)[2:] == (names, rows)

    # The next clicks are for the main fragment again
    assert pt.selectedFragment() == 0


def test_loaded_picks_keep_their_photometry(pt):
    """ The photometry in the file stays with the picks until their pixels are coloured again. """

    # The last frames of the additional fragment have no photometry
    pickFragment(pt, 0, FRAMES, colour=True)
    pickFragment(pt, 1, FRAMES[:3], colour=True)
    pickFragment(pt, 1, FRAMES[3:])
    path, _, names, rows = save(pt)
    assert float(rows[0]['integrated_pixel_value']) == pytest.approx(25*MAIN_LEVEL, rel=0.05)

    # The photometry is computed on every frame which is shown, and the file does not have the coloured pixels
    pt.clearAllPicks()
    pt.loadPicksFromFile({'file_path': path})
    for frame in FRAMES:
        goTo(pt, frame)
    assert save(pt)[2:] == (names, rows)

    # A new position does not take the S/N of the click, as the light was not measured again
    select(pt, 0)
    goTo(pt, FRAMES[1])
    click(pt, *position(FRAMES[1], 1), modifiers=NO_KEY)
    moved = save(pt)[3]
    assert moved[1]['y_image'] != rows[1]['y_image']
    for name in ('integrated_pixel_value', 'background_pixel_value', 'saturated_pixels', 'snr'):
        assert [row[name] for row in moved] == [row[name] for row in rows]

    # Colour a part of the fragment on another frame. Only this pick is measured again
    pt.star_aperture_radius = 1
    goTo(pt, FRAMES[4])
    click(pt, *position(FRAMES[4]), colour=True)
    measured = save(pt)[3]
    assert [new == old for new, old in zip(measured, moved)] == [True]*4 + [False, True]
    assert 1 < int(measured[4]['integrated_pixel_value']) < 0.9*int(rows[4]['integrated_pixel_value'])

    # There is no photometry after the pixels are removed
    click(pt, *position(FRAMES[4]), button=RIGHT, colour=True)
    assert [int(row['integrated_pixel_value']) for row in save(pt)[3]] \
        == [int(row['integrated_pixel_value']) if i != 4 else 1 for i, row in enumerate(rows)]


@pytest.mark.parametrize("readout, roi", [(0, None), (0.01, None), (0.01, (100, 460))])
def test_file_of_a_rolling_shutter_camera_is_loaded(pt, readout, roi):
    """ The times in the file have the delay of the image row, also with a measured readout time and a crop. """

    pt.config.deinterlace_order = -1
    pt.config.rolling_shutter_readout = readout
    if roi is not None:
        pt.config.roi_up, pt.config.roi_down = roi
        pt.config.height_device = roi[1] + 100

    # Without fragments and marks, the file does not have the numbers of the frames
    pickFragment(pt, 0, FRAMES, colour=True)
    path, _, names, rows = save(pt)
    assert names == MAIN_COLUMNS

    # The times are not those of the frames
    times = [datetime.datetime.strptime(row['datetime'], "%Y-%m-%dT%H:%M:%S.%f") for row in rows]
    delays = [(time - pt.img_handle.currentFrameTime(frame_no=frame, dt_obj=True)).total_seconds()
              for frame, time in zip(FRAMES, times)]
    assert min(delays) > 0.0005

    pt.clearAllPicks()
    pt.loadPicksFromFile({'file_path': path})
    assert sorted(pt.pick_list) == FRAMES
    assert [{k: v for k, v in row.items() if k != 'datetime'} for row in save(pt)[3]] \
        == [{k: v for k, v in row.items() if k != 'datetime'} for row in rows]

    # The file of another camera, which took its frames at other times, is refused
    with open(path) as f:
        text = f.read()
    for row, time in zip(rows, times):
        text = text.replace(row['datetime'], (time + datetime.timedelta(milliseconds=3)).isoformat())
    with open(path, 'w') as f:
        f.write(text)
    assert pt.loadECSV(path) == (None, None)


def test_file_of_astra_is_read(pt, tmp_path):
    """ The file which ASTRA saves has the same columns in its header and in the line with the names. """

    from astropy.table import Table
    from Utils.Astra import ASTRA

    pickFragment(pt, 0, FRAMES, colour=True)
    goTo(pt, FRAMES[0])

    astra = ASTRA.__new__(ASTRA)
    astra.pick_list, astra.img_obj, astra.config = pt.pick_list, pt.img_handle, pt.config
    astra.ecsv_save_path = str(tmp_path)
    assert astra.saveECSV(pt.platepar)

    path, = glob.glob(os.path.join(str(tmp_path), "*_ASTRA_*.ecsv"))
    assert Table.read(path, format='ascii.ecsv').colnames == MAIN_COLUMNS

    # SkyFit2 reads the photometry of this file too
    picks, _ = pt.loadECSV(path)
    for name in ('intensity_sum', 'background_intensity', 'saturated'):
        assert [picks[frame][name] for frame in FRAMES] == [int(pt.pick_list[frame][name]) for frame in FRAMES]


@pytest.mark.parametrize("source", ["ecsv", "state"])
def test_old_files_do_not_keep_the_fragments_of_the_session(pt, fireballDir, source):
    """ Loading a file which was saved before there were fragments leaves none from the picks before it. """

    pickFragment(pt, 0, FRAMES)
    pickFragment(pt, 1, FRAMES)
    path = save(pt)[0]

    if source == "ecsv":
        old_path = os.path.join(fireballDir, "old.ecsv")
        writeOldFile(path, old_path)
        pt.loadPicksFromFile({'file_path': old_path})

    else:
        from RMS.Pickling import loadPickle, savePickle
        pt.saveState()
        state = loadPickle(fireballDir, STATE_NAME)
        del state['fragment_picks']
        savePickle(state, fireballDir, STATE_NAME)
        pt.loadState(fireballDir, STATE_NAME)

    _, _, names, rows = save(pt)
    assert names == MAIN_COLUMNS
    assert len(rows) == len(FRAMES)


def test_state_keeps_the_fragments(pt, fireballDir):
    """ The picks of all fragments, their pixels and marks are in the state file. """

    pickFragment(pt, 0, FRAMES, colour=True)
    pressKey(pt, QtCore.Qt.Key.Key_B)
    pickFragment(pt, 1, FRAMES[1:3], colour=True)
    rows = save(pt)[3]
    pt.saveState()

    pt.clearAllPicks()
    pt.loadState(fireballDir, STATE_NAME)
    assert save(pt)[3] == rows


@pytest.mark.parametrize("change", ["other time", "no such frame"])
def test_file_of_another_recording_is_refused(pt, fireballDir, change):
    """ The frame numbers of a file of another recording are not taken, and the picks in the program stay. """

    pickFragment(pt, 0, FRAMES)
    pickFragment(pt, 1, FRAMES)
    path, _, _, rows = save(pt)

    with open(path) as f:
        text = f.read()
    if change == "other time":
        text = text.replace("2026-01-02T03:04", "2026-01-02T04:04")
    else:
        text = text.replace("{:6d},".format(FRAMES[-1]), "  1000,")
    other_path = os.path.join(fireballDir, "other.ecsv")
    with open(other_path, 'w') as f:
        f.write(text)

    click(pt, 50, 50, button=RIGHT)
    rows = save(pt)[3]
    pt.loadPicksFromFile({'file_path': other_path})
    assert save(pt)[3] == rows


def test_file_of_another_program(pt, fireballDir, monkeypatch):
    """ Fragments without a frame number are placed by the time, NaN is not a position, and any number is loaded. """

    pickFragment(pt, 0, FRAMES)
    with open(save(pt)[0]) as f:
        lines = [','.join(line.split(',')) for line in f.read().splitlines() if not line.startswith('#')]

    path = os.path.join(fireballDir, "other.ecsv")
    with open(path, 'w') as f:
        f.write("# %ECSV 0.9\n" + lines[0] + ",x_image1,y_image1,x_image23,y_image23\n")
        for i, line in enumerate(lines[1:]):
            f.write(line + (",50.0,60.0" if i < 2 else ",nan,nan") + ",10.0,20.0\n")

    messages = []
    monkeypatch.setattr(SF, "qmessagebox", lambda title="", **kwargs: messages.append(title))
    pt.clearAllPicks()
    pt.loadPicksFromFile({'file_path': path})
    assert messages == []

    rows = save(pt)[3]
    assert [row['x_image1'] for row in rows] == ['50.000']*2 + ['']*4
    assert [row['x_image23'] for row in rows] == ['10.000']*6


def test_many_fragments(pt, fireballDir):
    """ The number of fragments is not limited: they are saved and loaded the same, all of them can be selected, and
        the first 48 look different. """

    numbers = list(range(1, 31))
    pickFragment(pt, 0, FRAMES)
    for number in numbers:
        select(pt, number)
        for frame in FRAMES[:2]:
            goTo(pt, frame)
            click(pt, 20*number, 40 + 5*(frame - FRAMES[0]))

    path, header, names, rows = save(pt)
    assert "# - {no_frags: 31}" in header
    assert names[-14:] == [name + "30" for name in MAIN_COLUMNS]
    assert [float(rows[0]['x_image{:d}'.format(number)]) for number in numbers] == [20*number for number in numbers]

    with open(path) as f:
        saved = f.read()
    pt.clearAllPicks()
    pt.loadPicksFromFile({'file_path': path})
    assert sorted(pt.fragment_picks) == numbers
    with open(save(pt)[0]) as f:
        assert f.read() == saved

    # The list always has the next free number too
    annotations = pt.tab.annotations
    listed = [annotations.fragment.itemData(i) for i in range(annotations.fragment.count())]
    assert listed == annotations.fragmentNumbers() == list(range(32))

    # Every fragment has its style on the image, and its number is shown on the frames with its picks
    goTo(pt, FRAMES[1])
    styles = [fragmentStyle(number)[0] + (str(fragmentStyle(number)[1]),) for number in range(1, 49)]
    assert len(set(styles)) == 48
    assert all(pt.fragment_labels[number].isVisible() for number in numbers)
    symbols = [spot for spot in pt.pick_marker.data['symbol']]
    assert all(symbols.count(fragmentStyle(number)[1]) >= 2 for number in numbers)
    goTo(pt, FRAMES[4])
    assert not any(label.isVisible() for label in pt.fragment_labels.values())

    # All great circles are gone with the picks
    assert all(len(pt.fragment_great_circle_lines[number].getData()[0]) for number in numbers)
    pt.clearAllPicks()
    pt.updateGreatCircle()
    assert not any(np.size(line.getData()[0]) for line in pt.fragment_great_circle_lines.values()
                   if line.getData()[0] is not None)


def test_load_is_reverted_with_the_fragments(pt, fireballDir):
    """ The picks of all fragments before a load come back when the load is reverted. """

    pickFragment(pt, 0, FRAMES)
    path = save(pt)[0]
    old_path = os.path.join(fireballDir, "old.ecsv")
    writeOldFile(path, old_path)

    pickFragment(pt, 1, FRAMES[:3])
    rows = save(pt)[3]

    pt.loadPicksFromFile({'file_path': old_path})
    assert save(pt)[2] == MAIN_COLUMNS
    pt.astra_dialog = None
    pt.checkASTRACanRun = pt.checkKalmanCanRun = pt.checkPickRevertCanRun = lambda: None
    pt.reverseASTRAPicks()
    assert save(pt)[3] == rows


def test_astra_keeps_the_marks_and_the_fragments(pt):
    """ The picks of ASTRA replace the positions of the main fragment only. """

    pickFragment(pt, 0, FRAMES)
    pressKey(pt, QtCore.Qt.Key.Key_X)
    pickFragment(pt, 1, FRAMES[:3])
    rows = save(pt)[3]

    # The results have the same frames, 1 px off
    results = {frame: dict(pick, x_centroid=pick['x_centroid'] + 1, photometry_pixels=np.array([[10, 10], [10, 11]]))
               for frame, pick in pt.pick_list.items()}
    for pick in results.values():
        pick.pop('trajectory_use', None)
        pick.pop('flare', None)
    pt.integrateASTRAResults(types.SimpleNamespace(getResults=lambda skyfit_format: results,
                                                   getTotalPicks=lambda: 6, getMinSnr=lambda: 5))

    new_rows = save(pt)[3]
    assert [row['trajectory_use'] for row in new_rows] == ['True']*5 + ['False']
    for old, new in zip(rows, new_rows):
        assert float(new['x_image']) == float(old['x_image']) + 1
        assert new['x_image1'] == old['x_image1']

    # The pixels of ASTRA are an array
    goTo(pt, FRAMES[0])
    click(pt, 11, 10, colour=True)


def test_removed_pick_loses_its_marks(pt):
    """ A mark belongs to the pick, and does not stay for a pick made later on the same frame. """

    pickFragment(pt, 0, FRAMES)
    pressKey(pt, QtCore.Qt.Key.Key_B)
    pressKey(pt, QtCore.Qt.Key.Key_X)
    click(pt, 0, 0, button=RIGHT)

    _, _, names, rows = save(pt)
    assert names == MAIN_COLUMNS
    assert len(rows) == len(FRAMES) - 1

    pickFragment(pt, 0, FRAMES[-1:])
    assert save(pt)[2] == MAIN_COLUMNS


def test_right_click_removes_the_selected_fragment_only(pt):
    """ The picks of the other fragments stay. """

    pickFragment(pt, 0, FRAMES)
    pickFragment(pt, 1, FRAMES)
    pickFragment(pt, 2, FRAMES)
    select(pt, 1)
    click(pt, 0, 0, button=RIGHT)

    last = save(pt)[3][-1]
    assert last['x_image'] and (not last['x_image1']) and last['x_image2']


def test_dfn_gap_and_shift_of_the_frames(pt):
    """ The gaps of the DFN shutter are marked on the main fragment, and all fragments move when the first frame is
        found from the sequence of the shutter. """

    pickFragment(pt, 0, FRAMES[:-1])
    pickFragment(pt, 1, FRAMES[:-1])

    # A gap clicked while the additional fragment is selected
    goTo(pt, FRAMES[-1])
    pt.img.img_handle.input_type = 'dfn'
    try:
        click(pt, *position(FRAMES[-1]), modifiers=QtCore.Qt.KeyboardModifier.AltModifier)
    finally:
        pt.img.img_handle.input_type = 'ff'
    assert pt.pick_list[FRAMES[-1]]['mode'] == 0

    pt.resetPickFrames(FRAMES[0] + 20)
    rows = save(pt)[3]
    assert [int(row['frame_number']) for row in rows] == [frame + 20 for frame in FRAMES[:-1]]
    for frame, row in zip(FRAMES, rows):
        assert (float(row['x_image1']), float(row['y_image1'])) == position(frame, 1)


def test_change_of_the_fragment_number(pt, monkeypatch):
    """ A wrong number is corrected without picking again. """

    def changeTo(number):
        """ Type a new number of the selected fragment. """

        monkeypatch.setattr(QtWidgets.QInputDialog, "getInt", staticmethod(lambda *args: (number, True)))
        pt.tab.annotations.change_number.click()

    pickFragment(pt, 0, FRAMES)
    pickFragment(pt, 1, FRAMES[:2])
    pickFragment(pt, 2, FRAMES[3:])

    select(pt, 1)
    changeTo(2)
    rows = save(pt)[3]
    assert [bool(row['x_image2']) for row in rows] == [True, True, False, False, False, False]
    assert [bool(row['x_image1']) for row in rows] == [False, False, False, True, True, True]
    assert pt.selectedFragment() == 2

    # A free number leaves the old one empty
    changeTo(15)
    assert sorted(pt.fragment_picks) == [1, 15]
    assert pt.selectedFragment() == 15

    # A fragment without picks is only selected by its number, and does not take the picks of another one
    select(pt, 7)
    changeTo(1)
    assert sorted(pt.fragment_picks) == [1, 15]
    assert pt.selectedFragment() == 1

    # The number of the main fragment is fixed
    select(pt, 0)
    assert not pt.tab.annotations.change_number.isEnabled()


def test_keys(pt, monkeypatch):
    """ The keys select and mark, but not together with CTRL, which has other shortcuts. The tab does not take the
        keyboard, or SPACE would change the last clicked mark instead of the frame. """

    pickFragment(pt, 0, FRAMES)
    pickFragment(pt, 1, FRAMES)
    pickFragment(pt, 3, FRAMES)
    select(pt, 0)
    tab = pt.tab.annotations

    # The key goes through the fragments with picks, then to a new one, and starts again
    selected = []
    for _ in range(5):
        pressKey(pt, QtCore.Qt.Key.Key_N)
        selected.append(pt.selectedFragment())
    assert selected == [1, 3, 4, 0, 1]

    select(pt, 0)
    for key in (QtCore.Qt.Key.Key_B, QtCore.Qt.Key.Key_X, QtCore.Qt.Key.Key_N):
        pressKey(pt, key, modifiers=CTRL, monkeypatch=monkeypatch)
    assert pt.selectedFragment() == 0
    assert not any(pick.get('flare', False) or (not pick.get('trajectory_use', True))
                   for pick in pt.pick_list.values())

    for widget in (tab.fragment, tab.flare, tab.trajectory_use, pt.fragment_wheel):
        assert widget.focusPolicy() == QtCore.Qt.FocusPolicy.NoFocus


def test_wheel(pt, qapp):
    """ While the key is held, a fragment is chosen on the wheel with the mouse or the scroll wheel, and taken when the
        key is released. The image gets no clicks from it. """

    wheel = pt.fragment_wheel
    image = pt.view_widget.viewport()
    pickFragment(pt, 0, FRAMES)
    pickFragment(pt, 12, FRAMES[:3])
    select(pt, 0)
    pt.show()
    picks = {fragment_id: dict(fragment) for fragment_id, fragment in pt.allPicks().items()}

    def hold():
        """ Hold the key until the wheel is shown, with the repeated events which a held key sends. """

        QtTest.QTest.keyPress(image, QtCore.Qt.Key.Key_N)
        for _ in range(100):
            repeated = QtGui.QKeyEvent(QtCore.QEvent.Type.KeyPress, QtCore.Qt.Key.Key_N, NO_KEY, "n", True)
            qapp.sendEvent(image, repeated)
            QtTest.QTest.qWait(10)
            if wheel.isVisible():
                return

        raise AssertionError("The wheel is not shown")

    def moveTo(number):
        """ Move the mouse close to a number on the wheel. """

        i = wheel.numbers.index(number)
        pos = QtCore.QPoint(int(wheel.center[0] + wheel.x[i] + 3), int(wheel.center[1] + wheel.y[i] - 3))
        QtTest.QTest.mouseMove(wheel, pos)
        QtTest.QTest.qWait(20)

        return pos

    def scroll(n_steps):
        """ Turn the scroll wheel down. """

        pos = QtCore.QPointF(*wheel.center)
        qapp.sendEvent(wheel, QtGui.QWheelEvent(pos, pos, QtCore.QPoint(), QtCore.QPoint(0, -120*n_steps),
                       QtCore.Qt.MouseButton.NoButton, NO_KEY, QtCore.Qt.ScrollPhase.NoScrollPhase, False))

    # A short press only goes to the next fragment
    QtTest.QTest.keyClick(image, QtCore.Qt.Key.Key_N)
    QtTest.QTest.qWait(2*wheel.HOLD_TIME)
    assert pt.selectedFragment() == 12
    assert not wheel.isVisible()

    # The wheel covers the image and has all numbers, also those without picks
    select(pt, 0)
    hold()
    assert wheel.numbers == list(range(10)) + [12, 13]
    assert wheel.marked == 12
    assert wheel.size() == pt.view_widget.size()
    assert not wheel.grab().toImage().isNull()

    # The mouse marks the number
    moveTo(5)
    assert wheel.marked == 5
    assert pt.selectedFragment() == 12
    QtTest.QTest.keyRelease(image, QtCore.Qt.Key.Key_N)
    assert pt.selectedFragment() == 5
    assert not wheel.isVisible()

    # The scroll wheel goes on from the marked one, and around the end
    hold()
    assert wheel.marked == 12
    wheel.mark(9)
    scroll(1)
    assert wheel.marked == 12
    scroll(2)
    assert wheel.marked == 0
    scroll(-1)
    assert wheel.marked == 13
    QtTest.QTest.keyRelease(image, QtCore.Qt.Key.Key_N)
    assert pt.selectedFragment() == 13

    # A click takes it too, and is not a pick on the image
    hold()
    QtTest.QTest.mouseClick(wheel, LEFT, pos=moveTo(3))
    assert not wheel.isVisible()
    QtTest.QTest.keyRelease(image, QtCore.Qt.Key.Key_N)
    assert pt.selectedFragment() == 3
    assert pt.allPicks() == picks

    # The release of the key is not seen in another window
    hold()
    wheel.isActiveWindow = lambda: False
    qapp.sendEvent(wheel, QtCore.QEvent(QtCore.QEvent.Type.ActivationChange))
    assert not wheel.isVisible()


@pytest.mark.parametrize("n_numbers, width, height", [(2, 900, 700), (10, 900, 700), (60, 900, 700), (400, 300, 200)])
def test_places_on_the_wheel(pt, n_numbers, width, height):
    """ The numbers do not overlap, however many there are, and the wheel stays in the image as long as it fits. """

    wheel = pt.fragment_wheel
    pt.view_widget.setFixedSize(width, height)
    wheel.annotations = types.SimpleNamespace(selectedFragment=lambda: 0, pickedFrames=dict,
                                              fragmentNumbers=lambda *args: list(range(n_numbers)))
    wheel.open()

    assert len(wheel.x) == len(wheel.y) == n_numbers
    distances = np.hypot(wheel.x[:, None] - wheel.x, wheel.y[:, None] - wheel.y) + 1e3*np.eye(n_numbers)
    assert np.min(distances) > 0.9*wheel.spacing

    # Clockwise from the top
    assert abs(wheel.x[0]) < 1e-6 and wheel.y[0] < 0
    assert (n_numbers < 3) or (wheel.x[1] > 0)

    for center, size in zip(wheel.center, (width, height)):
        margin = min(center, size - center)
        assert (margin >= wheel.radius - 1e-6) or (abs(margin - size/2) < 1e-6)

    assert not wheel.grab().toImage().isNull()


def test_click_right_after_the_key(pt):
    """ A fast click picks the next fragment, and does not open the wheel. """

    pt.keyPressEvent(QtGui.QKeyEvent(QtCore.QEvent.Type.KeyPress, int(QtCore.Qt.Key.Key_N), NO_KEY))
    assert pt.fragment_wheel.timer.isActive()

    event = types.SimpleNamespace(button=lambda: LEFT, scenePos=lambda: QtCore.QPointF(10, 10))
    pt.onMousePressed(event)
    assert not pt.fragment_wheel.timer.isActive()
    assert pt.selectedFragment() == 1


def test_rolling_shutter_times_of_the_fragments(pt):
    """ Every fragment has the time of its own row of the image. """

    pickFragment(pt, 0, FRAMES)
    pickFragment(pt, 1, FRAMES[:3])
    pt.config.deinterlace_order = -1

    path, _, names, rows = save(pt)
    for row in rows:

        # Later rows are read later: 12 px of 360 px in a frame of 0.04 s
        diff = float(row['datetime1'][-9:]) - float(row['datetime'][-9:])
        assert (0.0005 < diff < 0.0025) if row['x_image1'] else (diff < 0)

    # The rolling shutter times are close enough to load the file
    pt.clearAllPicks()
    pt.loadPicksFromFile({'file_path': path})
    assert save(pt)[2:] == (names, rows)


@pytest.mark.parametrize("fragment_id", [0, 1])
def test_new_position_has_its_own_snr(pt, fragment_id):
    """ A pick which is moved to another position gets the S/N of that position, not of the first click. """

    select(pt, fragment_id)
    goTo(pt, FRAMES[0])
    snr = []

    # The additional fragment is fainter than the main one
    for k in (0, 1, 0):
        click(pt, *position(FRAMES[0], k), modifiers=NO_KEY)
        snr.append(save(pt)[3][0]['snr' + (str(fragment_id) if fragment_id else '')])

    assert snr[0] == snr[2]
    assert float(snr[1]) < 0.9*float(snr[0])


def test_markers_keep_their_pens(pt):
    """ Drawing the picks again takes the same pens. New ones filled the cache of the markers, and SkyFit2 failed after
        some hundred picks. """

    pickFragment(pt, 0, FRAMES[:3])
    pressKey(pt, QtCore.Qt.Key.Key_X)
    pickFragment(pt, 1, FRAMES[:3])

    pens = {id(pen) for pen in pt.pick_marker.data['pen']}
    pt.updatePicks()
    assert {id(pen) for pen in pt.pick_marker.data['pen']} == pens


def test_great_circles(pt):
    """ Every fragment has its own great circle. A pick which is not used in the trajectory is not used in the circle,
        and it is fitted again when a pick is removed. """

    def distance(line, frame, fragment_id):
        """ Distance of the true position of a fragment from a line on the image (px). """

        x, y = line.getData()
        x_true, y_true = position(frame, fragment_id)
        return np.min(np.hypot(x - x_true - 0.5, y - y_true - 0.5))

    main_line = pt.great_circle_line
    pickFragment(pt, 0, FRAMES[:3])
    assert main_line.opts['pen'].color().getRgb()[:3] == (138, 43, 226)
    assert distance(main_line, FRAMES[-1], 0) < 1.5

    # A bad pick turns the circle, until it is not used
    goTo(pt, FRAMES[4])
    click(pt, 300, 250)
    assert distance(main_line, FRAMES[-1], 0) > 10
    pressKey(pt, QtCore.Qt.Key.Key_X)
    assert distance(main_line, FRAMES[-1], 0) < 1.5
    pressKey(pt, QtCore.Qt.Key.Key_X)
    click(pt, 0, 0, button=RIGHT)
    assert distance(main_line, FRAMES[-1], 0) < 1.5

    # The lines of the fragments have the colours of their markers
    pickFragment(pt, 2, FRAMES[:3])
    line = pt.fragment_great_circle_lines[2]
    assert distance(line, FRAMES[-1], 2) < 1.5
    assert line.opts['pen'].color().getRgb()[:3] == SF.FRAGMENT_COLORS[2]
    assert main_line.opts['pen'].color().getRgb()[:3] == SF.FRAGMENT_COLORS[0]

    # A straight line of ground points is not a great circle
    pt.meas_ground_points = True
    pt.updateGreatCircle()
    assert all((item.getData()[0] is None) or (len(item.getData()[0]) == 0) for item in (main_line, line))


def test_new_image_has_no_fragments(pt):
    """ In the SkyFit mode, the next image starts without picks and with the main fragment selected. """

    pickFragment(pt, 0, FRAMES)
    pickFragment(pt, 1, FRAMES)
    pt.changeMode('skyfit')
    pt.nextImg(1)

    assert (not pt.pick_list) and (not pt.fragment_picks)
    assert pt.selectedFragment() == 0


def test_light_curve(pt, monkeypatch):
    """ The light curve has the measured points of every fragment, and only the main one without fragments. """

    monkeypatch.setattr(SF.plt.Figure, "show", lambda self: None)

    pickFragment(pt, 0, FRAMES, colour=True)
    pt.showLightcurve()
    axes = SF.plt.gcf().axes[0]
    assert len(axes.containers) == 1
    assert axes.get_legend() is None

    pickFragment(pt, 1, FRAMES[:4], colour=True)
    pickFragment(pt, 2, FRAMES[:4])
    pt.showLightcurve()
    axes = SF.plt.gcf().axes[0]
    assert [len(container.lines[0].get_xdata()) for container in axes.containers] == [6, 4]
    assert np.all(axes.containers[1].lines[0].get_ydata() > axes.containers[0].lines[0].get_ydata()[:4])
    SF.plt.close('all')


def test_other_programs_read_the_file(pt, fireballDir):
    """ ASTRA skips the frames without the main fragment, and the Kalman filter says that it cannot take them. """

    from Utils.Astra import loadECSV as loadAstra
    from Utils.KalmanFilter import loadECSV as loadKalman

    pickFragment(pt, 0, FRAMES[:4])
    pickFragment(pt, 1, FRAMES)
    path = save(pt)[0]

    picks = loadAstra(path, fireballDir, pt.img_handle)
    assert sorted(picks) == FRAMES[:4]
    assert picks[FRAMES[1]]['x_centroid'] == position(FRAMES[1])[0]

    with pytest.raises(Exception, match="without a main fragment"):
        loadKalman(path)


def test_new_astrometry_of_the_fragments(pt, fireballDir):
    """ Applying a platepar to the file computes the coordinates of every fragment again, and keeps the rest. """

    from astropy.table import Table

    pickFragment(pt, 0, FRAMES[:4], colour=True)
    pressKey(pt, QtCore.Qt.Key.Key_B)
    pickFragment(pt, 1, FRAMES[1:3], colour=True)
    pickFragment(pt, 2, FRAMES[3:])
    path = save(pt)[0]
    before = Table.read(path, format='ascii.ecsv')

    pt.platepar.star_list = []

    # The same platepar gives the same values
    applyAstrometryECSV(fireballDir, os.path.basename(path), None, platepar=pt.platepar)
    same = Table.read(path, format='ascii.ecsv')
    assert same.meta['no_frags'] == 3
    for name in before.colnames:
        assert list(np.ma.getmaskarray(before[name])) == list(np.ma.getmaskarray(same[name])), name
        if name[:3] in ('ra', 'ra1', 'ra2', 'dec', 'azi', 'alt', 'mag'):
            assert np.ma.allclose(before[name], same[name], atol=0.006 if name[:3] == 'mag' else 2e-6), name
        elif name[:8] != 'datetime':
            assert np.all(np.ma.filled(before[name] == same[name], True)), name

    # A platepar which looks elsewhere moves all of them
    pt.platepar.RA_d += 1.0
    pt.platepar.updateRefAltAz()
    applyAstrometryECSV(fireballDir, os.path.basename(path), None, platepar=pt.platepar)
    moved = Table.read(path, format='ascii.ecsv')
    for name in ('ra', 'ra1', 'ra2'):
        assert np.ma.min(np.ma.abs(moved[name] - before[name])) > 0.5


@pytest.mark.parametrize("main_frames", [FRAMES[:4], []])
def test_calibration_error_at_the_main_fragment(pt, fireballDir, monkeypatch, main_frames):
    """ The error of the calibration in the header is the one at the main fragment, without the frames where only another
        fragment was picked. If the main fragment was not picked at all, there is none. """

    from astropy.table import Table

    # Keep the points at which SkyFit2 and the converter ask for the error
    points = []

    def calibrationErrorMeta(platepar, x_data, y_data):
        points.append(list(zip(x_data, y_data)))
        return {'calib_error_offset_arcsec': 5.0}

    for module in ("Utils.SkyFit2", "RMS.Astrometry.ApplyAstrometryECSV"):
        monkeypatch.setattr(module + ".calibrationErrorMeta", calibrationErrorMeta)

    if main_frames:
        pickFragment(pt, 0, main_frames)
    pickFragment(pt, 1, FRAMES)
    path = save(pt)[0]
    assert ('calib_error_offset_arcsec' in Table.read(path, format='ascii.ecsv').meta) == bool(main_frames)

    pt.platepar.star_list = []
    applyAstrometryECSV(fireballDir, os.path.basename(path), None, platepar=pt.platepar)
    assert ('calib_error_offset_arcsec' in Table.read(path, format='ascii.ecsv').meta) == bool(main_frames)

    assert len(points) == (2 if main_frames else 0)
    for given in points:
        np.testing.assert_allclose(given, [position(frame) for frame in main_frames], atol=0.01)


def test_fragments_are_separate_meteors_in_ftpdetectinfo(pt, fireballDir):
    """ In the FTPdetectinfo file fragment k is meteor k + 1, also if a number in between is not used, and the main
        picks which are not used in the trajectory are left out. All of them have sky coordinates. """

    pickFragment(pt, 0, FRAMES, colour=True)
    pickFragment(pt, 1, FRAMES[2:], colour=True)
    pickFragment(pt, 3, FRAMES[:2])

    # A main pick with a poor position
    select(pt, 0)
    goTo(pt, FRAMES[3])
    pt.tab.annotations.trajectory_use.click()

    assert not pt.saveFTPdetectinfo()
    name, = [name for name in os.listdir(fireballDir) if name.endswith("_manual.txt")]
    meteors = {int(meteor[2]): np.array(meteor[11], dtype=float) for meteor in readFTPdetectinfo(fireballDir, name)}

    assert sorted(meteors) == [1, 2, 4]
    expected = {1: (0, FRAMES[:3] + FRAMES[4:]), 2: (1, FRAMES[2:]), 4: (3, FRAMES[:2])}
    for number, (fragment_id, frames) in expected.items():

        # The columns are the calibration status, frame, X, Y, RA, Dec, ...
        measurements = meteors[number]
        np.testing.assert_allclose(measurements[:, 1], frames)
        np.testing.assert_allclose(measurements[:, 2:4], [position(frame, fragment_id) for frame in frames], atol=0.01)
        assert np.all(measurements[:, 4:6] != 0)


def test_ftpdetectinfo_without_a_main_fragment(pt, fireballDir):
    """ If only an additional fragment was picked, it keeps its number. """

    pickFragment(pt, 1, FRAMES)
    assert not pt.saveFTPdetectinfo()
    name, = [name for name in os.listdir(fireballDir) if name.endswith("_manual.txt")]
    assert [int(meteor[2]) for meteor in readFTPdetectinfo(fireballDir, name)] == [2]


@pytest.mark.parametrize("no_centroid_yet", [False, True])
def test_position_set_by_hand_keeps_the_snr_of_the_pick(pt, no_centroid_yet):
    """ CTRL + click only sets the position, so the pick does not get the S/N which was measured on another frame. """

    # The second pick is on the fainter fragment, so it has another S/N
    for frame, fragment_id in ((FRAMES[0], 0), (FRAMES[1], 1)):
        goTo(pt, frame)
        click(pt, *position(frame, fragment_id), modifiers=NO_KEY)
    before = save(pt)[3]
    assert before[0]['snr'] != before[1]['snr']

    # As after a restart, if the picks were loaded from a file
    if no_centroid_yet:
        pt.snr_centroid = None

    x, y = position(FRAMES[0])
    goTo(pt, FRAMES[0])
    click(pt, x + 1, y)
    after = save(pt)[3][0]
    assert float(after['x_image']) == x + 1
    assert (after['snr'], after['saturated_pixels']) == (before[0]['snr'], before[0]['saturated_pixels'])


def test_kalman_button_follows_the_used_picks(pt):
    """ The Kalman filter needs 3 picks which are used in the trajectory, so its button changes with the checkbox while
        the ASTRA dialog is open. """

    pickFragment(pt, 0, FRAMES[:3])
    status = []
    pt.astra_dialog = types.SimpleNamespace(setKalmanStatus=lambda ready, text: status.append(ready))

    # Leave out one of the three picks, and take it again
    goTo(pt, FRAMES[0])
    pt.tab.annotations.trajectory_use.click()
    assert status == [False]
    pt.tab.annotations.trajectory_use.click()
    assert status == [False, "WARN"]

    pt.astra_dialog = None


def test_kalman_leaves_out_unused_picks(pt):
    """ A pick with a poor position which is not used in the trajectory does not move the others. """

    pickFragment(pt, 0, FRAMES)
    goTo(pt, FRAMES[3])
    x, y = position(FRAMES[3])
    click(pt, x + 10, y - 10)
    pt.tab.annotations.trajectory_use.click()

    result = pt.runKalmanFromConfig({'kalman': {'sigma_xy (px)': 0.5, 'sigma_vxy (%)': 20, 'Monotonicity': True,
                                                'save results': False}})
    used = FRAMES[:3] + FRAMES[4:]
    assert result['frame_indices'] == used
    np.testing.assert_allclose(result['xypicks'], [position(frame) for frame in used], atol=0.1)

    # It stays where it is
    pt.applyKalmanResults(result)
    assert (pt.pick_list[FRAMES[3]]['x_centroid'], pt.pick_list[FRAMES[3]]['y_centroid']) == (x + 10, y - 10)


def test_kalman_of_a_file_leaves_out_unused_picks(pt, tmp_path):
    """ The filter run on a saved file does the same: the unused pick is not filtered, and keeps its row. """

    from Utils.KalmanFilter import KalmanFilter, loadECSV, saveECSV

    pickFragment(pt, 0, FRAMES)
    goTo(pt, FRAMES[3])
    x, y = position(FRAMES[3])
    click(pt, x + 10, y - 10)
    pt.tab.annotations.trajectory_use.click()
    path, _, names, rows = save(pt)

    picks, times = loadECSV(path)
    used = FRAMES[:3] + FRAMES[4:]
    np.testing.assert_allclose(picks, [position(frame) for frame in used], atol=0.1)
    assert len(times) == len(used)

    kalman_filter = KalmanFilter(measurements=picks, times=times, sigma_xy=0.5, perc_sigma_vxy=20)
    np.testing.assert_allclose(kalman_filter.getPicks(), [position(frame) for frame in used], atol=0.1)
    saveECSV(kalman_filter.getPicks() + 0.25, kalman_filter.getTimes(), pt.platepar, str(tmp_path), path)

    # Only the used picks have new positions, and nothing else has changed
    new_path, = glob.glob(os.path.join(str(tmp_path), "*_kalman.ecsv"))
    with open(new_path) as f:
        new_names, *new_rows = [line.split(',') for line in f.read().splitlines() if not line.startswith('#')]
    assert new_names == names
    for i, (row, new_row) in enumerate(zip(rows, new_rows)):
        new_row = dict(zip(new_names, new_row))
        moved = 0.25 if i != 3 else 0
        assert abs(float(new_row['x_image']) - float(row['x_image']) - moved) < 0.15*(i != 3) + 1e-9
        assert (new_row['ra'] == row['ra'].strip() or float(new_row['ra']) == float(row['ra'])) == (i == 3)
        assert new_row['trajectory_use'] == row['trajectory_use']


@pytest.mark.parametrize('unused', [None, 3])
def test_kalman_of_a_file_with_only_image_positions(pt, tmp_path, unused):
    """ The directions on the sky and the use of the picks don't have to be in the file, and the image positions can be
        whole numbers. """

    from astropy.table import Table
    from Utils.KalmanFilter import loadECSV, saveECSV

    # A file of another program, without the directions
    table = Table()
    table['datetime'] = ['2026-08-12T03:04:05.{:06d}'.format(40000*i) for i in range(len(FRAMES))]
    table['x_image'] = [int(round(position(frame)[0])) for frame in FRAMES]
    table['y_image'] = [int(round(position(frame)[1])) for frame in FRAMES]
    if unused is not None:
        table['trajectory_use'] = [str(i != unused) for i in range(len(FRAMES))]
    path = os.path.join(str(tmp_path), "other.ecsv")
    table.write(path, format='ascii.ecsv', delimiter=',')

    picks, times = loadECSV(path)
    saveECSV(picks + 0.25, times, pt.platepar, str(tmp_path), path)
    new_table = Table.read(path + '_kalman.ecsv', format='ascii.ecsv')

    # The new positions are not rounded, and only the unused pick has no direction
    used = np.arange(len(FRAMES)) != unused
    np.testing.assert_allclose(new_table['x_image'], table['x_image'] + 0.25*used, atol=1e-9)
    np.testing.assert_allclose(new_table['y_image'], table['y_image'] + 0.25*used, atol=1e-9)
    for name in ['ra', 'dec', 'azimuth', 'altitude']:
        assert np.array_equal(~np.ma.getmaskarray(new_table[name]), used)
        assert np.all(np.isfinite(np.ma.getdata(new_table[name])[used]))

    # The filtered file can be read again
    np.testing.assert_allclose(loadECSV(path + '_kalman.ecsv')[0], picks + 0.25, atol=1e-9)


def test_loaded_state_starts_with_the_main_fragment(pt, fireballDir):
    """ The fragment which was selected in the previous event is not picked in the loaded one. """

    pickFragment(pt, 0, FRAMES[1:])
    pt.saveState()
    select(pt, 3)
    pt.loadState(fireballDir, STATE_NAME)
    assert pt.selectedFragment() == 0

    goTo(pt, FRAMES[0])
    click(pt, *position(FRAMES[0]))
    assert sorted(pt.pick_list) == FRAMES
    assert not any(pt.fragment_picks.values())


def test_numbers_of_close_fragments(pt):
    """ The numbers of close picks are stacked instead of covering each other, and are next to their picks again when
        the image is zoomed in. """

    goTo(pt, FRAMES[0])
    for number in range(1, 6):
        select(pt, number)
        click(pt, 200 + 3*number, 100)

    def places():
        """ Rectangles of the numbers on the screen. """
        QtWidgets.QApplication.processEvents()
        labels = [pt.fragment_labels[number] for number in range(1, 6)]
        return [label.mapRectToScene(label.boundingRect()).adjusted(1, 1, -1, -1) for label in labels]

    def overlaps(rects):
        return sum(a.intersects(b) for i, a in enumerate(rects) for b in rects[:i])

    # On the whole image all of them are above each other, with the first one at its usual place
    pt.img_frame.setRange(xRange=(0, pt.platepar.X_res), yRange=(0, pt.platepar.Y_res), padding=0)
    rects = places()
    assert overlaps(rects) == 0
    assert all(0 <= a.top() - b.bottom() < 5 for a, b in zip(rects, rects[1:]))
    assert pt.fragment_labels[1].anchor.y() == pytest.approx(1.3)

    # The numbers are arranged again by the zoom alone
    pt.img_frame.setRange(xRange=(195, 220), yRange=(90, 110), padding=0)
    rects = places()
    assert overlaps(rects) == 0
    assert all(pt.fragment_labels[number].anchor.y() == pytest.approx(1.3) for number in range(1, 6))

    pt.img_frame.setRange(xRange=(0, pt.platepar.X_res), yRange=(0, pt.platepar.Y_res), padding=0)
    assert overlaps(places()) == 0


def test_next_image_removes_the_numbers_of_the_fragments(pt):
    """ The number on the image and the number of picks in the tab go away with the fragments. """

    names = [pt.tab.annotations.fragment.itemText(i) for i in range(3)]
    pickFragment(pt, 1, FRAMES[:2])
    assert pt.tab.annotations.fragment.itemText(1) != names[1]

    select(pt, 0)
    pt.changeMode('skyfit')
    pt.nextImg(1)
    pt.changeMode('manualreduction')
    assert [pt.tab.annotations.fragment.itemText(i) for i in range(3)] == names
    assert not pt.fragment_labels[1].isVisible()


def test_astra_does_not_take_the_pixels_of_a_fragment(pt):
    """ The light of a pixel is only counted once, also if ASTRA has coloured it for the main fragment too. """

    pickFragment(pt, 1, FRAMES[:1], colour=True)
    pickFragment(pt, 0, FRAMES, colour=True)
    rows = save(pt)[3]
    goTo(pt, FRAMES[2])

    # The results of ASTRA also have the pixels of the fragment
    taken = pt.pickPixels(pt.fragment_picks[1][FRAMES[0]])
    results = {frame: dict(pick) for frame, pick in pt.pick_list.items()}
    own = pt.pickPixels(results[FRAMES[0]])
    results[FRAMES[0]].update(photometry_pixels=np.array(own + taken), intensity_sum=99999)
    pt.integrateASTRAResults(types.SimpleNamespace(getResults=lambda skyfit_format: results,
                                                   getTotalPicks=lambda: 6, getMinSnr=lambda: 5))

    # The picks have the light of their own pixels, and the same frame is shown
    assert pt.img.getFrame() == FRAMES[2]
    assert set(pt.pickPixels(pt.pick_list[FRAMES[0]])) == set(own)
    for old, new in zip(rows, save(pt)[3]):
        for column in ('integrated_pixel_value', 'integrated_pixel_value1'):
            assert new[column] == old[column]
