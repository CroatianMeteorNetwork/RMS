"""
Tests of finding the flares in the manual reduction of SkyFit2, which runs offscreen on a synthetic fireball
in a video, in an image sequence and in FR files. Skipped when Qt is not available.
"""

import glob
import os
import shutil

import numpy as np
import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

pytest.importorskip("pyqtgraph")
cv2 = pytest.importorskip("cv2")

from pyqtgraph.Qt import QtCore, QtTest, QtWidgets

import Utils.SkyFit2 as SF
from RMS.Formats import FFfile, FRbin
from RMS.Routines import AutoFlare

# The synthetic meteor, SkyFit2 on a synthetic night (fixtures), and the functions which work with it
from Tests.test_AutoFlare import FIRST, FPS, HEIGHT, LAST, WIDTH, position, renderFrames
from Tests.test_SkyFit2Fragments import RIGHT, click, goTo, pressKey, save
from Tests.test_SkyFit2StateBeginningTime import TIME_1, openTool, qapp, quietMessages, stationDir


# Peaks of the flares. There are picks on every third frame, one of them is on the first flare
FLARES = [115, 134]
PICKED = list(range(FIRST, LAST + 1, 3))

CHECKED, UNCHECKED = QtCore.Qt.CheckState.Checked, QtCore.Qt.CheckState.Unchecked


@pytest.fixture(scope="module")
def frames():
    """ Images of the fireball. """

    return renderFrames(FLARES)


@pytest.fixture
def messages(monkeypatch, quietMessages):
    """ The texts of the message boxes, which are not shown. SkyFit2 opens without looking for stars, which
        takes long.
    """

    texts = []
    monkeypatch.setattr(SF, "qmessagebox", lambda message="", **kwargs: texts.append(message))
    monkeypatch.setattr(SF, "extractStarsAndSave", lambda *args, **kwargs: [])

    return texts


@pytest.fixture
def pt(openTool, stationDir, frames, messages):
    """ SkyFit2 in manual reduction on the video of the fireball. """

    writer = cv2.VideoWriter(os.path.join(stationDir, "fireball.avi"), cv2.VideoWriter_fourcc(*"MJPG"), FPS,
                             (WIDTH, HEIGHT))
    for img in frames:
        writer.write(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
    writer.release()

    pt = openTool("fireball.avi", beginning_time=TIME_1)
    pt.changeMode('manualreduction')
    pt.config.deinterlace_order = -2

    return pt


def pick(pt, picked=PICKED):
    """ Pick the main fragment on the given frames, at its true positions. """

    for frame in picked:
        goTo(pt, frame)
        click(pt, *position(frame))


def find(pt):
    """ Press the button, and check that SkyFit2 stays on the same frame.

    Return:
        [list] Frames of the flares in the list.
    """

    frame = pt.img.getFrame()
    pt.tab.annotations.find_flares.click()
    assert pt.img.getFrame() == pt.img_handle.current_frame == frame

    return [flare['frame'] for flare in pt.tab.annotations.found_flares]


def rows(pt):
    """ Texts of the list. """

    flare_list = pt.tab.annotations.flare_list
    return [flare_list.item(i).text() for i in range(flare_list.count())]


def ticks(pt):
    """ State of the checkboxes of the list. """

    flare_list = pt.tab.annotations.flare_list
    return [flare_list.item(i).checkState() for i in range(flare_list.count())]


def tick(pt, i, state):
    """ Tick or untick a flare of the list. The marks are changed after the event. """

    pt.tab.annotations.flare_list.item(i).setCheckState(state)
    QtWidgets.QApplication.processEvents()


def marks(pt):
    """ Frames of the picks which are marked as flares. """

    return [frame for frame, pick in pt.goodPicks(0).items() if pick.get('flare', False)]


def assertFlares(found):
    """ Check that the flares of the synthetic fireball were found, up to a frame from their peaks. """

    assert len(found) == len(FLARES)
    assert all(abs(frame - flare) <= 1 for frame, flare in zip(found, FLARES))


def test_video(pt):
    """ The flares are marked on the picks. A flare between the picks gets its own pick, which is not used in
        the trajectory, and all other picks stay as they are. """

    pick(pt)
    before = {frame: dict(pick) for frame, pick in pt.pick_list.items()}

    found = find(pt)
    assertFlares(found)
    assert marks(pt) == found
    assert ticks(pt) == [CHECKED]*2
    assert "2 flares found" in pt.tab.annotations.flares_info.text()

    # At least one of the flares is not on a picked frame
    added = [frame for frame in pt.pick_list if frame not in before]
    assert added and set(added) <= set(found)
    for frame in added:
        x, y = position(frame)
        assert abs(pt.pick_list[frame]['x_centroid'] - x) < 1
        assert abs(pt.pick_list[frame]['y_centroid'] - y) < 1
        assert not pt.pick_list[frame]['trajectory_use']

    for frame in before:
        if frame not in found:
            assert pt.pick_list[frame] == before[frame]

    # Looking again gives the same
    picks = {frame: dict(pick) for frame, pick in pt.pick_list.items()}
    assert find(pt) == found
    assert pt.pick_list == picks


def test_untick(pt):
    """ Unticking a flare takes back its mark, and the pick if it was added. Ticking it marks it again. """

    pick(pt)
    before = {frame: dict(pick, flare=False) for frame, pick in pt.goodPicks(0).items()}
    found = find(pt)

    tick(pt, 0, UNCHECKED)
    assert marks(pt) == found[1:]
    assert ticks(pt) == [UNCHECKED, CHECKED]

    tick(pt, 0, CHECKED)
    assert marks(pt) == found

    for i in range(2):
        tick(pt, i, UNCHECKED)
    assert {frame: dict(pick, flare=False) for frame, pick in pt.goodPicks(0).items()} == before
    assert not any('auto_flare' in pick for pick in pt.pick_list.values())

    # The key for a flare also changes the list
    tick(pt, 0, CHECKED)
    goTo(pt, found[0])
    pressKey(pt, QtCore.Qt.Key.Key_B)
    assert ticks(pt) == [UNCHECKED]*2


def test_click_on_a_flare(pt):
    """ A click on a row of the list shows the frame of the flare. """

    pick(pt)
    found = find(pt)
    goTo(pt, LAST)

    annotations = pt.tab.annotations
    annotations.flare_list.itemClicked.emit(annotations.flare_list.item(1))
    QtWidgets.QApplication.processEvents()
    assert pt.img.getFrame() == found[1]
    assert annotations.flare.isChecked()


def test_click_on_a_checkbox(pt, qapp):
    """ A real click on the checkbox of a flare changes its mark and shows its frame. """

    pick(pt)
    found = find(pt)
    goTo(pt, LAST)
    pt.show()
    pt.tab.setCurrentWidget(pt.tab.annotations)
    qapp.processEvents()

    flare_list = pt.tab.annotations.flare_list
    row = flare_list.visualItemRect(flare_list.item(1))
    QtTest.QTest.mouseClick(flare_list.viewport(), QtCore.Qt.MouseButton.LeftButton,
                            pos=QtCore.QPoint(row.left() + 10, row.center().y()))
    qapp.processEvents()

    assert ticks(pt) == [CHECKED, UNCHECKED]
    assert marks(pt) == found[:1]
    assert pt.img.getFrame() == found[1]


def test_light_curve(pt):
    """ The light curve is shown with the numbers of the flares, and a click on it shows the frame. """

    annotations = pt.tab.annotations
    assert annotations.flare_plot is None

    pick(pt)
    found = find(pt)
    plot = annotations.flare_plot
    assert not plot.isHidden()
    assert [plot.numbers[i].toPlainText() for i in range(2)] == ['1', '2']
    assert list(plot.peaks.xData) == found

    # The flares are peaks of the curve, and the line is on this frame
    for frame in found:
        assert max(plot.light[k] for k in range(frame - 1, frame + 2)) \
            == max(plot.light[k] for k in range(frame - 3, frame + 4))
    assert plot.current.value() == pt.img.getFrame()

    plot.sigFrameClicked.emit(120)
    assert pt.img.getFrame() == plot.current.value() == 120

    # Without the picks there are no flares
    pt.clearAllPicks()
    assert plot.isHidden() and (rows(pt) == [])


def test_mark_outside_of_the_light_curve(pt):
    """ The light curve follows the marks made by hand at once, and is extended to those outside of it. The
        flares which were found stay as they are. """

    pick(pt, [frame for frame in PICKED if frame <= 139])
    found = find(pt)
    plot = pt.tab.annotations.flare_plot
    before = dict(plot.light)
    assert max(before) == 139

    # A mark within the light curve
    goTo(pt, 106)
    pressKey(pt, QtCore.Qt.Key.Key_B)
    assert list(plot.peaks.xData) == [106] + found
    assert plot.light == before

    # One after its end
    goTo(pt, 147)
    click(pt, *position(147))
    pressKey(pt, QtCore.Qt.Key.Key_B)
    assert list(plot.peaks.xData) == [106] + found + [147]
    assert [number.toPlainText() for number in plot.numbers] == ['1', '2', '3', '4']
    assert list(plot.light) == list(range(FIRST, 148))
    assert plot.getPlotItem().getViewBox().viewRange()[0][1] > 147
    assert [flare['frame'] for flare in pt.tab.annotations.found_flares] == found
    assert marks(pt) == [106] + found + [147]

    # Without the mark
    pressKey(pt, QtCore.Qt.Key.Key_B)
    assert list(plot.peaks.xData) == [106] + found


def test_current_flare_is_highlighted(pt):
    """ The flare of the current frame is selected in the list and larger in the light curve. """

    pick(pt)
    found = find(pt)
    annotations = pt.tab.annotations
    plot = annotations.flare_plot

    def highlighted():
        """ Rows which are highlighted in the list, in the peaks and in the numbers. """

        sizes = list(plot.peaks.opts['symbolSize'])
        fonts = [number.textItem.font().pointSizeF() for number in plot.numbers]
        return [annotations.flare_list.row(item) for item in annotations.flare_list.selectedItems()], \
            [i for i, size in enumerate(sizes) if size > min(sizes)], \
            [i for i, font in enumerate(fonts) if font > min(fonts)]

    for i, frame in enumerate(found):
        goTo(pt, frame)
        assert highlighted() == ([i], [i], [i])

        # A flare which is not marked is still in the list
        tick(pt, i, UNCHECKED)
        QtWidgets.QApplication.processEvents()
        assert highlighted() == ([i], [i], [i])

        goTo(pt, frame + 3)
        assert highlighted() == ([], [], [])


def test_numbers_do_not_cover_each_other(pt, qapp):
    """ Every number is over its peak in the light curve, and leaves the others free if the flares are close,
        also after zooming in. """

    pick(pt, range(FIRST, LAST + 1))
    find(pt)
    pt.show()
    pt.tab.setCurrentWidget(pt.tab.annotations)

    # More flares close to the first one
    for frame in (FLARES[0] - 6, FLARES[0] - 3, FLARES[0] + 3, FLARES[0] + 6):
        goTo(pt, frame)
        pressKey(pt, QtCore.Qt.Key.Key_B)

    plot = pt.tab.annotations.flare_plot
    for first, last in ((FIRST, LAST), (FIRST, 2*LAST - FIRST), (FLARES[0] - 10, FLARES[0] + 10)):

        plot.setXRange(first, last)
        qapp.processEvents()

        # The numbers have a margin of 4 px
        rects = [number.mapRectToDevice(number.boundingRect()).adjusted(4, 4, -4, -4)
                 for number in plot.numbers]
        assert len(rects) == 6 and all(rect.width() > 0 for rect in rects)
        assert not any(a.intersects(b) for i, a in enumerate(rects) for b in rects[:i])

        # They also leave the peaks free
        peaks = [plot.getPlotItem().getViewBox().mapViewToDevice(number.pos()) for number in plot.numbers]
        assert not any(rect.contains(peak) for rect in rects for peak in peaks)
        assert all(rect.left() - 4 <= peak.x() <= rect.right() + 4 for rect, peak in zip(rects, peaks))


def test_list_takes_the_free_space(pt, qapp):
    """ The list grows with the window, and there is no empty space between it and the light curve. """

    pt.show()
    pt.tab.setCurrentWidget(pt.tab.annotations)
    pick(pt)
    annotations = pt.tab.annotations

    # Without a list the button stays at the top
    qapp.processEvents()
    top = annotations.find_flares.y()
    find(pt)

    heights = []
    for height in (900, 1300):
        pt.resize(1400, height)
        qapp.processEvents()
        gap = annotations.flare_plot.geometry().top() - annotations.flare_list.geometry().bottom()
        assert 0 < gap < 2*annotations.fontMetrics().lineSpacing()
        assert annotations.find_flares.y() == top
        heights.append(annotations.flare_list.height())

    # The window can be limited by the screen
    assert heights[1] > heights[0] or (pt.height() < 1000)


def test_marks_made_by_hand_stay(pt):
    """ A flare which was marked by hand keeps its marks, and has its row in the list without a checkbox. """

    pick(pt, range(FIRST, LAST + 1))
    by_hand = [105] + list(range(FLARES[0] - 1, FLARES[0] + 4))
    for frame in by_hand:
        goTo(pt, frame)
        pressKey(pt, QtCore.Qt.Key.Key_B)

    # The marks are in the list before anything was looked for
    assert rows(pt) == ["1: frame 105, by hand", "2: frames 114-118, by hand"]
    before = {frame: dict(pick) for frame, pick in pt.pick_list.items()}

    found = find(pt)
    assertFlares(found)
    assert marks(pt) == by_hand + found[1:]
    assert rows(pt)[0] == "1: frame 105, by hand"
    assert rows(pt)[1].startswith("2: frames 114-118, by hand, +") and rows(pt)[1].endswith(" mag")
    assert rows(pt)[2].startswith("3: frame {:d}, ".format(found[1]))

    # Only the other flare can be unticked, and then everything is as before
    checkable = [bool(pt.tab.annotations.flare_list.item(i).flags() & QtCore.Qt.ItemFlag.ItemIsUserCheckable)
                 for i in range(3)]
    assert checkable == [False, False, True]
    tick(pt, 2, UNCHECKED)
    assert marks(pt) == by_hand
    assert {frame: dict(pick, flare=pick.get('flare', False)) for frame, pick in pt.goodPicks(0).items()} \
        == {frame: dict(pick, flare=pick.get('flare', False)) for frame, pick in before.items()}


def test_mark_next_to_a_found_flare(pt):
    """ A mark next to a found flare is the same flare, and one further away has its own row. """

    pick(pt, range(FIRST, LAST + 1))
    first, second = find(pt)
    rise = rows(pt)[0].split(', ')[1]

    for frame in (first - 1, first - 8):
        goTo(pt, frame)
        pressKey(pt, QtCore.Qt.Key.Key_B)

    assert rows(pt)[:2] == ["1: frame {:d}, by hand".format(first - 8),
                            "2: frames {:d}-{:d}, {:s}".format(first - 1, first, rise)]
    assert len(rows(pt)) == 3

    # The mark made by hand stays when the found flare is unticked
    tick(pt, 1, UNCHECKED)
    assert marks(pt) == [first - 8, first - 1, second]
    assert rows(pt)[1:3] == ["2: frame {:d}, by hand".format(first - 1),
                             "3: frame {:d}, {:s}".format(first, rise)]


def test_marks_far_from_the_found_flares(pt):
    """ Marks with a frame between them are separate flares, also without a pick on it and after the picks are
        loaded from the file. Only the flares get picks. """

    picked = [100, 125, 150]
    pick(pt, picked)
    found = find(pt)
    by_hand = [103, 104, 106]
    for frame in by_hand:
        goTo(pt, frame)
        click(pt, *position(frame))
        pressKey(pt, QtCore.Qt.Key.Key_B)

    expected = ["1: frames 103-104", "2: frame 106"] \
        + ["{:d}: frame {:d}".format(i, frame) for i, frame in enumerate(found, 3)]
    for _ in range(2):
        assert marks(pt) == by_hand + found
        assert list(pt.goodPicks(0)) == sorted(picked + by_hand + found)
        assert [row.split(',')[0] for row in rows(pt)] == expected

        # Looking again changes nothing
        assert find(pt) == found

    path = save(pt)[0]
    pt.clearAllPicks()
    pt.loadPicksFromFile({'file_path': path})
    assert [row.split(',')[0] for row in rows(pt)] == expected


def test_looking_again(pt):
    """ Looking again keeps the flares unticked which were unticked before, and moves the added picks with the
        others.
    """

    pick(pt)
    found = find(pt)
    i, frame = [(i, frame) for i, frame in enumerate(found) if frame not in PICKED][0]
    x = pt.pick_list[frame]['x_centroid']

    tick(pt, 1 - i, UNCHECKED)

    # Another position of the closest pick
    goTo(pt, frame - frame%3 + 1)
    pt.pick_list[pt.img.getFrame()]['x_centroid'] += 6

    assert find(pt) == found
    assert marks(pt) == [frame]
    assert 1 < pt.pick_list[frame]['x_centroid'] - x < 6


def test_changed_pick_stays(pt):
    """ An added pick which was then made by hand is used in the trajectory, and is not removed with its mark.
        """

    pick(pt)
    found = find(pt)
    i, frame = [(i, frame) for i, frame in enumerate(found) if frame not in PICKED][0]

    goTo(pt, frame)
    x, y = position(frame)
    click(pt, x + 2, y)
    assert pt.pick_list[frame]['flare'] and pt.pick_list[frame].get('trajectory_use', True)

    tick(pt, i, UNCHECKED)
    assert abs(pt.pick_list[frame]['x_centroid'] - x - 2) < 0.1
    assert frame not in marks(pt)


def test_two_flares_without_picks_between_them(pt):
    """ Two flares with no pick between them only get their own picks, which are removed with them. """

    pick(pt, [100, 110, 140, 150])
    flares = [dict(zip(('frame', 'rise', 'x', 'y'), (frame, 0.9) + position(frame))) for frame in (120, 124)]

    pt.markFoundFlares(flares, [120, 124])
    assert list(pt.goodPicks(0)) == [100, 110, 120, 124, 140, 150]
    assert marks(pt) == [120, 124]

    pt.markFoundFlares(flares, [124])
    assert list(pt.goodPicks(0)) == [100, 110, 124, 140, 150]

    # A mark made by hand can be the rest of the same flare
    goTo(pt, 126)
    click(pt, *position(126))
    pressKey(pt, QtCore.Qt.Key.Key_B)
    pt.markFoundFlares(flares, [124])
    assert list(pt.goodPicks(0)) == [100, 110, 124, 126, 140, 150]
    assert marks(pt) == [124, 126]
    click(pt, *position(126), button=RIGHT)

    pt.markFoundFlares(flares, [])
    assert list(pt.goodPicks(0)) == [100, 110, 140, 150]


def test_saved_file(pt):
    """ The marks are in the ECSV file, and are loaded from it. """

    pick(pt)
    found = find(pt)
    path, _, _, rows = save(pt)

    assert [int(row['frame_number']) for row in rows if row['flare'] == 'True'] == found
    assert [int(row['frame_number']) for row in rows if row['trajectory_use'] == 'False'] \
        == [frame for frame in found if frame not in PICKED]

    pt.clearAllPicks()
    assert pt.tab.annotations.flare_list.count() == 0

    pt.loadPicksFromFile({'file_path': path})
    assert marks(pt) == found


def test_too_few_picks(pt, messages):
    """ Without enough picks the user is told so, and nothing changes. """

    assert find(pt) == []
    pick(pt, [110, 130])
    assert find(pt) == []

    assert len(messages) == 2
    assert all("at least 3 frames" in message for message in messages)
    assert (marks(pt) == []) and (list(pt.goodPicks(0)) == [110, 130])

    # The gaps and removed picks don't count
    goTo(pt, 130)
    click(pt, *position(130), button=RIGHT)
    pick(pt, [140, 150])
    assertFlares(find(pt))


def test_night(openTool, stationDir, frames, messages):
    """ On an FF file, the light is taken from its FR file. Without it, the user is told that it is needed.
        The flares are not shown on the next file. """

    ff_path = sorted(glob.glob(os.path.join(stationDir, "FF_*.fits")))[0]
    name = os.path.basename(ff_path)

    # The meteor of the video in the FF file
    ff = FFfile.read(stationDir, name)
    images = np.array(frames[:256])
    ff.maxpixel, ff.maxframe = images.max(0), images.argmax(0).astype(np.uint8)
    ff.avepixel = np.median(images[::16], 0).astype(np.uint8)
    ff.array = None
    FFfile.write(ff, stationDir, name, fmt='fits')

    pt = openTool()
    pt.changeMode('manualreduction')

    assert find(pt) == []
    assert "FR file" in messages[0]

    # The boxes which follow the meteor
    fr = FRbin.fr_struct()
    fr.lines = 1
    fr.t = [list(range(FIRST, LAST + 1))]
    fr.xc, fr.yc = [[[int(position(frame)[i]) for frame in fr.t[0]]] for i in (0, 1)]
    fr.size = [[48]*len(fr.t[0])]
    fr.frameNum = [len(fr.t[0])]
    fr.frames = [[AutoFlare.cutBox(frames[frame], y, x, 48)
                  for frame, x, y in zip(fr.t[0], fr.xc[0], fr.yc[0])]]
    FRbin.write(fr, stationDir, "FR" + name[2:].replace('.fits', '.bin'))

    # The boxes follow the meteor, so no picks are needed
    found = find(pt)
    assertFlares(found)
    assert marks(pt) == found

    # Only the flares get picks
    assert list(pt.goodPicks(0)) == found
    for frame in found:
        assert np.allclose([pt.pick_list[frame][key] for key in ('x_centroid', 'y_centroid')],
                           position(frame), atol=1)

    # The list stays when all flares are unticked, so they can be ticked again
    pt.markFoundFlares(pt.tab.annotations.found_flares, [])
    assert ticks(pt) == [UNCHECKED]*2
    assert not pt.goodPicks(0)
    for i in range(2):
        tick(pt, i, CHECKED)
    assert marks(pt) == found

    # With picks
    pick(pt)
    assert find(pt) == marks(pt) == found
    assert len(messages) == 1

    # A flare marked by hand on a frame which is not in the FR file is also shown in the light curve
    plot = pt.tab.annotations.flare_plot
    goTo(pt, LAST + 30)
    click(pt, 500, 300)
    pressKey(pt, QtCore.Qt.Key.Key_B)
    assert list(plot.peaks.xData) == found + [LAST + 30]
    assert max(plot.light) == LAST
    assert plot.getPlotItem().getViewBox().viewRange()[0][1] > LAST + 30

    pt.changeMode('skyfit')
    pt.nextImg()
    assert pt.tab.annotations.flare_list.count() == 0
    assert not pt.tab.annotations.found_flares


def test_images(openTool, stationDir, frames, messages):
    """ The flares are found on a sequence of images with 16 bits. """

    dir_path = os.path.join(stationDir, "images")
    os.makedirs(dir_path)
    shutil.copy(os.path.join(stationDir, "platepar_cmn2010.cal"), dir_path)
    for i, img in enumerate(frames[:220]):
        cv2.imwrite(os.path.join(dir_path, "20260102_030405.{:03d}000.png".format(i)),
                    img.astype(np.uint16)*257)

    pt = openTool("images", beginning_time=TIME_1, fps=FPS)
    pt.config.bit_depth = 16
    pt.changeMode('manualreduction')
    pick(pt)
    assertFlares(find(pt))
