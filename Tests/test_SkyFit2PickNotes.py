"""
Tests of the notes on the picks in the manual reduction of SkyFit2. The notes are typed in the Annotations tab of
SkyFit2 which runs offscreen on a synthetic night, and are checked in the saved ECSV files. Skipped when Qt is not
available.
"""

import os
import types

import numpy as np
import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

pytest.importorskip("pyqtgraph")
pytest.importorskip("cv2")

from pyqtgraph.Qt import QtCore, QtTest

from RMS.Astrometry.ApplyAstrometryECSV import applyAstrometryECSV
from RMS.Routines.CustomPyqtgraphClasses import MAX_NOTE_LENGTH, cleanNote

# SkyFit2 on a synthetic fireball (fixtures), and the functions which work with it
from Tests.test_SkyFit2Fragments import FRAMES, MAIN_COLUMNS, RIGHT
from Tests.test_SkyFit2Fragments import click, fireballDir, goTo, pickFragment, position, pt, save, select
from Tests.test_SkyFit2StateBeginningTime import STATE_NAME, openTool, qapp, quietMessages, stationDir


def writeNote(pt, fragment_id, frame, text):
    """ Type a note on a pick, after the text which is already there.

    Arguments:
        pt: [PlateTool] SkyFit2.
        fragment_id: [int] Number of the fragment.
        frame: [int] Frame of the pick.
        text: [str] Note.
    """

    select(pt, fragment_id)
    goTo(pt, frame)
    assert pt.tab.annotations.note.isEnabled()
    QtTest.QTest.keyClicks(pt.tab.annotations.note, text)


def notes(rows, column):
    """ The notes of a column of the file, as {index of the row: note}. """

    return {i: row[column] for i, row in enumerate(rows) if row[column]}


def test_notes_have_their_own_columns(pt):
    """ The notes are in the last columns, only for the fragments which have any. The rest of the file is the same. """

    pickFragment(pt, 0, FRAMES)
    pickFragment(pt, 1, FRAMES[:4])
    pickFragment(pt, 2, FRAMES[2:])
    _, _, names_before, rows_before = save(pt)

    writeNote(pt, 0, FRAMES[1], "behind a cloud")
    writeNote(pt, 2, FRAMES[2], "splits here")
    writeNote(pt, 2, FRAMES[5], "last frame; doubtful")
    _, _, names, rows = save(pt)

    assert names == names_before + ['note', 'note2']
    assert notes(rows, 'note') == {1: "behind a cloud"}
    assert notes(rows, 'note2') == {2: "splits here", 5: "last frame; doubtful"}
    assert [{name: row[name] for name in names_before} for row in rows] == rows_before


def test_notes_alone(pt):
    """ Without fragments and marks, the notes are the only additional column. The file is loaded without the frame
        numbers, and has no column again when the notes are deleted. """

    pickFragment(pt, 0, FRAMES)
    writeNote(pt, 0, FRAMES[3], "bright star nearby")
    path, _, names, rows = save(pt)
    assert names == MAIN_COLUMNS + ['note']

    pt.clearAllPicks()
    pt.loadPicksFromFile({'file_path': path})
    assert [frame for frame, pick in pt.pick_list.items() if pick.get('note')] == [FRAMES[3]]
    assert save(pt)[3] == rows

    # Spaces are not a note
    goTo(pt, FRAMES[3])
    pt.tab.annotations.note.clear()
    pt.tab.annotations.note.textEdited.emit('')
    writeNote(pt, 0, FRAMES[4], "   ")
    assert save(pt)[2] == MAIN_COLUMNS


@pytest.mark.parametrize("source", ["ecsv", "state"])
def test_notes_are_loaded(pt, fireballDir, source):
    """ The notes of all fragments survive saving and loading, and are shown again. """

    pickFragment(pt, 0, FRAMES)
    pickFragment(pt, 3, FRAMES[1:3])
    writeNote(pt, 0, FRAMES[0], "first point")
    writeNote(pt, 3, FRAMES[2], "gone after this frame")
    path, _, names, rows = save(pt)
    pt.saveState()

    pt.clearAllPicks()
    if source == "ecsv":
        pt.loadPicksFromFile({'file_path': path})
    else:
        pt.loadState(fireballDir, STATE_NAME)

    assert save(pt)[2:] == (names, rows)

    for fragment_id, frame, note in ((0, FRAMES[0], "first point"), (0, FRAMES[1], ""),
                                     (3, FRAMES[2], "gone after this frame")):
        select(pt, fragment_id)
        goTo(pt, frame)
        assert pt.tab.annotations.note.text() == note


def test_field_belongs_to_the_pick(pt):
    """ The field shows the note of the selected fragment on this frame, and can't be used without a pick. A note is
        removed with its pick. """

    field = pt.tab.annotations.note
    pickFragment(pt, 0, FRAMES[:2])
    pickFragment(pt, 1, FRAMES[1:3])
    writeNote(pt, 0, FRAMES[1], "main")
    writeNote(pt, 1, FRAMES[1], "fragment")

    # (Fragment, frame, note shown, None if there is no pick)
    for fragment_id, frame, note in ((0, 1, "main"), (1, 1, "fragment"), (0, 0, ""), (1, 0, None), (0, 2, None),
                                     (1, 2, "")):
        select(pt, fragment_id)
        goTo(pt, FRAMES[frame])
        assert field.isEnabled() == (note is not None)
        assert field.text() == (note or "")

    # A pick made later on the same frame starts without a note
    select(pt, 0)
    goTo(pt, FRAMES[1])
    click(pt, 0, 0, button=RIGHT)
    assert (not field.isEnabled()) and (field.text() == "")
    click(pt, *position(FRAMES[1]))
    assert field.isEnabled() and (field.text() == "")
    assert save(pt)[2][-1] == 'note1'


def test_characters_of_the_notes(pt):
    """ Characters which can't be saved are left out while typing and pasting, and the cursor stays in its place. """

    field = pt.tab.annotations.note
    pickFragment(pt, 0, FRAMES)

    # Paste and type
    field.insert(u'Fragmentaci\xf3n, "doble" #1\n')
    field.textEdited.emit(field.text())
    assert field.text() == "Fragmentacion doble 1"
    QtTest.QTest.keyClicks(field, ", (end)#")
    assert field.text() == "Fragmentacion doble 1 (end)"

    # In the middle of the text
    field.setCursorPosition(5)
    QtTest.QTest.keyClicks(field, "a,b#c")
    assert field.text() == "Fragmabcentacion doble 1 (end)"
    assert field.cursorPosition() == 8

    # The length is limited
    QtTest.QTest.keyClicks(field, "x"*(MAX_NOTE_LENGTH + 10))
    assert len(field.text()) == MAX_NOTE_LENGTH
    assert notes(save(pt)[3], 'note') == {5: field.text()}

    # A note from another program is cleaned before it is written
    pt.pick_list[FRAMES[0]]['note'] = u' \xbd, "two"\n#three\u2192 '
    assert notes(save(pt)[3], 'note')[0] == "twothree"


def test_every_program_reads_the_notes(pt, fireballDir):
    """ Every character which a note can have is read by astropy, by SkyFit2 and by np.loadtxt as WMPL uses it, also
        after a platepar was applied to the file. """

    from astropy.table import Table
    from Utils.Astra import loadECSV as loadAstra
    from Utils.KalmanFilter import loadECSV as loadKalman

    # The ends of a note are stripped, so the space is in the middle
    allowed = cleanNote(''.join(chr(i) for i in range(33, 127)))
    note = allowed[:40] + ' ' + allowed[40:]
    assert len(allowed) == 94 - 3

    pickFragment(pt, 0, FRAMES)
    pickFragment(pt, 1, FRAMES[:3])
    pt.pick_list[FRAMES[0]]['note'] = pt.fragment_picks[1][FRAMES[1]]['note'] = note
    path, _, names, _ = save(pt)

    pt.platepar.star_list = []
    for _ in range(2):

        table = Table.read(path, format='ascii.ecsv')
        assert (str(table['note'][0]), str(table['note1'][1])) == (note, note)

        data = np.loadtxt(path, comments='#', delimiter=',', dtype=str)
        assert (data[1, names.index('note')].strip(), data[2, names.index('note1')].strip()) == (note, note)

        picks, fragment_picks = pt.loadECSV(path)
        assert (picks[FRAMES[0]]['note'], fragment_picks[1][FRAMES[1]]['note']) == (note, note)

        assert sorted(loadAstra(path, fireballDir, pt.img_handle)) == FRAMES
        loadKalman(path)

        applyAstrometryECSV(fireballDir, os.path.basename(path), None, platepar=pt.platepar)


def test_astra_keeps_the_notes(pt):
    """ The picks of ASTRA replace the positions, and the notes stay on their frames. """

    pickFragment(pt, 0, FRAMES)
    writeNote(pt, 0, FRAMES[2], "saturated")

    results = {frame: {key: value for key, value in pick.items() if key != 'note'}
               for frame, pick in pt.pick_list.items()}
    pt.integrateASTRAResults(types.SimpleNamespace(getResults=lambda skyfit_format: results, getTotalPicks=lambda: 6,
                                                   getMinSnr=lambda: 5))
    assert notes(save(pt)[3], 'note') == {2: "saturated"}


@pytest.mark.parametrize("key", [QtCore.Qt.Key.Key_Return, QtCore.Qt.Key.Key_Escape])
def test_keyboard(pt, qapp, key):
    """ The letters go into the note while it is written, and are shortcuts again after ENTER and ESC. """

    field = pt.tab.annotations.note
    pickFragment(pt, 0, FRAMES)
    pt.show()
    pt.tab.setCurrentWidget(pt.tab.annotations)
    pt.activateWindow()
    qapp.processEvents()
    field.setFocus()
    qapp.processEvents()
    if qapp.focusWidget() is not field:
        pytest.skip("This Qt platform does not give the keyboard to a window")

    # N, B and X are shortcuts of the fragments, D and SPACE change the frame
    QtTest.QTest.keyClicks(field, "nbx d")
    assert (field.text() == "nbx d") and (pt.selectedFragment() == 0) and (pt.img.getFrame() == FRAMES[-1])
    assert not pt.pick_list[FRAMES[-1]].get('flare', False)

    # The key which leaves the field does nothing else
    QtTest.QTest.keyClick(field, key)
    qapp.processEvents()
    assert (not field.hasFocus()) and (pt.img.getFrame() == FRAMES[-1])
    assert field.text() == "nbx d"

    QtTest.QTest.keyClicks(qapp.focusWidget() or pt, "b")
    assert (field.text() == "nbx d") and pt.pick_list[FRAMES[-1]]['flare']


def test_field_without_a_pick_gives_the_keyboard_back(pt, qapp):
    """ When a frame without a pick is shown while a note is written, no button gets the keyboard. """

    field = pt.tab.annotations.note
    pickFragment(pt, 0, FRAMES[:3])
    pt.show()
    pt.tab.setCurrentWidget(pt.tab.annotations)
    pt.activateWindow()
    qapp.processEvents()
    field.setFocus()
    qapp.processEvents()
    if qapp.focusWidget() is not field:
        pytest.skip("This Qt platform does not give the keyboard to a window")

    goTo(pt, FRAMES[4])
    qapp.processEvents()
    assert (not field.isEnabled()) and (qapp.focusWidget() is None)
