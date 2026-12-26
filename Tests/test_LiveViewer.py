""" Unit tests for the windows on the screen: the live image and the slideshow of the last night, which are open day and
    night during the continuous capture (issue #745), and the viewer processes behind them. No window is opened here,
    the window library is replaced by a stand-in.
"""

from __future__ import print_function, division, absolute_import

import multiprocessing
import os
import signal
import subprocess
import sys
import time

import cv2
import numpy as np
import pytest

import RMS.StartCapture as sc
import Utils.LiveViewer as lv
from RMS.Formats import FFfile
from RMS.Formats.FFStruct import FFStruct
from Tests.test_PolarCapture import CaptureHarness, FakeProcess


HEIGHT, WIDTH = 48, 64

STATION = "XX0001"

RMS_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))


### STAND-INS ###

class FakeViewer(object):
    """ A viewer without a process, which keeps a list of all viewers made. """

    made = []

    def __init__(self, dir_path, **kwargs):
        self.dir_path = dir_path
        self.kwargs = kwargs
        self.exit = multiprocessing.Event()
        self.running = False
        self.exitcode = None
        FakeViewer.made.append(self)

    def start(self):
        self.running = True

    def is_alive(self):
        return self.running

    def join(self, timeout=None):
        assert not self.running

    def stop(self):
        self.running = False


class FakeScreen(object):
    """ Stand-in for the window functions of OpenCV. The time runs on only while the viewer waits. """

    def __init__(self, monkeypatch):

        # Time (s), and pairs (time, name of the window, image) of everything which was shown
        self.time = 0.0
        self.shown = []
        self.loads = []
        self.moved = []

        # Called with the time after every wait
        self.on_wait = None

        for name in ('resizeWindow', 'moveWindow'):
            monkeypatch.setattr(lv.cv2, name, lambda *args, **kwargs: self.moved.append(args))
        monkeypatch.setattr(lv.cv2, 'namedWindow', lambda *args, **kwargs: None)
        monkeypatch.setattr(lv.cv2, 'imshow', lambda name, img: self.shown.append((self.time, name, img)))
        monkeypatch.setattr(lv.cv2, 'waitKey', lambda ms: self.wait(ms/1000.0))
        monkeypatch.setattr(lv.time, 'monotonic', lambda: self.time)
        monkeypatch.setattr(lv.time, 'sleep', self.wait)

        # Count how often files are loaded
        load_image, read_ff = lv.loadImage, lv.readFF
        monkeypatch.setattr(lv, 'loadImage',
            lambda path, **kwargs: self.loads.append(path) or load_image(path, **kwargs))
        monkeypatch.setattr(lv, 'readFF',
            lambda path, name, **kwargs: self.loads.append(name) or read_ff(path, name, **kwargs))


    def wait(self, seconds):
        self.time += max(seconds, 0.0)
        if self.on_wait is not None:
            self.on_wait(self.time)

        return -1


    def run(self, viewer, script, duration):
        """ Run the viewer in this process.

        Arguments:
            viewer: [LiveViewer] The viewer, not started.
            script: [list] Pairs (time, function), each function is called once when the time comes.
            duration: [float] Time after which the viewer is stopped (s).
        """

        script = list(script)

        def onWait(now):
            while script and (now >= script[0][0]):
                script.pop(0)[1]()
            if now >= duration:
                viewer.exit.set()

        self.on_wait = onWait
        viewer.show()


def makeNight(archived_dir, name, levels):
    """ Make an archived night.

    Arguments:
        archived_dir: [Path] Directory of the archived nights.
        name: [str] Name of the night without the station.
        levels: [list] Level of the maxpixel of every FF file.

    Return:
        [Path] Directory of the night.
    """

    night_dir = archived_dir/"{:s}_{:s}".format(STATION, name)
    night_dir.mkdir(parents=True)

    for i, level in enumerate(levels):
        addFF(night_dir, i, level)

    return night_dir


def addFF(night_dir, number, level):
    """ Write one FF file with one level in the whole maxpixel. """

    ff = FFStruct()
    ff.nrows, ff.ncols, ff.nframes, ff.fps = HEIGHT, WIDTH, 256, 25
    ff.starttime = "2026-12-22T00:00:00.000"
    ff.maxpixel = np.full((HEIGHT, WIDTH), level, dtype=np.uint8)
    ff.maxframe = ff.avepixel = ff.stdpixel = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)

    FFfile.write(ff, str(night_dir), "FF_{:s}_20261222_{:06d}_000_0000000.fits".format(STATION, number), fmt='fits')


def levelsShown(screen):
    """ Get the levels of the images shown so far (at the bottom, the text is at the top). """

    return [int(img[-1].max()) for _, _, img in screen.shown]


def replaceImage(path, image):
    """ Replace an image file at once, as the capture does. """

    temp_path = str(path) + '.new.png'
    cv2.imwrite(temp_path, image)
    os.replace(temp_path, str(path))


### CAPTURE LOOP ###

@pytest.fixture
def viewers(monkeypatch):
    """ Replace the viewers of the capture by stand-ins.

    Return:
        [list] All viewers which were made.
    """

    FakeViewer.made = []
    monkeypatch.setattr(lv, 'LiveViewer', FakeViewer)
    monkeypatch.setattr(sc, 'LiveViewer', FakeViewer)

    # Every test starts without windows
    if hasattr(sc, 'CAPTURE_WINDOWS'):
        monkeypatch.setattr(sc, 'CAPTURE_WINDOWS', lv.CaptureWindows())

    return FakeViewer.made


def watchCapture(monkeypatch, harness, viewers):
    """ Note the option live_jpg at the start of every capture, and which windows are open at every wait.

    Return:
        (live_jpg, waits): [tuple of lists] Values of the option, and (daytime, paths of the open viewers).
    """

    live_jpg, waits = [], []

    class Capture(FakeProcess):
        def __init__(self, *args, **kwargs):
            FakeProcess.__init__(self)

            # The real process gets a copy of the config here
            live_jpg.append(harness.config.live_jpg)

    monkeypatch.setattr(sc, 'BufferedCapture', Capture)
    wait = sc.wait

    def watchedWait(*args, **kwargs):
        waits.append((bool(harness.daytime_mode.value),
            sorted([os.path.basename(viewer.dir_path) for viewer in viewers if viewer.running])))
        return wait(*args, **kwargs)

    monkeypatch.setattr(sc, 'wait', watchedWait)

    return live_jpg, waits


@pytest.mark.parametrize('live, slideshow', [(True, True), (True, False), (False, True), (False, False)])
def testWindowsStayOpenDayAndNight(monkeypatch, tmp_path, viewers, live, slideshow):
    """ Each window which is on is opened once, by day too, and stays through the changes of the mode. Both are closed
        when the capture is stopped. The process which saves the frames by day is told to write live.jpg.
    """

    harness = CaptureHarness(monkeypatch, tmp_path, start_daytime=True)
    harness.config.live_maxpixel_enable = live
    harness.config.slideshow_enable = slideshow
    live_jpg, waits = watchCapture(monkeypatch, harness, viewers)

    harness.run(['night', 'day', 'cut', 'night', 'cut', 'stop'])

    expected = ['ArchivedFiles']*slideshow + ['live.jpg']*live
    assert waits == [(daytime, expected) for daytime in (True, False, True, True, False, False)]
    assert live_jpg == [live]

    assert len(viewers) == len(expected)
    assert not any([viewer.running for viewer in viewers])


def testTwoWindowsDoNotCoverEachOther(tmp_path, viewers, monkeypatch):
    """ One window has the size of the image, two are next to each other with half of it, and have own names. """

    harness = CaptureHarness(monkeypatch, tmp_path, start_daytime=True)
    harness.config.width, harness.config.height = 1280, 720
    harness.config.live_maxpixel_enable = True

    windows = lv.CaptureWindows()
    windows.open(harness.config)
    windows.close()

    harness.config.slideshow_enable = True
    windows.open(harness.config)

    assert [viewer.kwargs['geometry'] for viewer in viewers] == [(0, 0, 1280, 720), (0, 0, 640, 360),
        (640, 0, 640, 360)]
    assert len(set([viewer.kwargs['banner_text'] for viewer in viewers[1:]])) == 2


def testClosedWindowOpensAgainWithTheNextMode(monkeypatch, tmp_path, viewers):
    """ A viewer which ended by an error does not stop the capture and comes back once at the next change of the mode,
        and a viewer which cannot be started is left out.
    """

    harness = CaptureHarness(monkeypatch, tmp_path, start_daytime=False)
    harness.config.live_maxpixel_enable = True
    _, waits = watchCapture(monkeypatch, harness, viewers)

    # The display goes away during the first night
    def breakViewer(harness):
        if len(viewers) == 1:
            viewers[0].running = False
            viewers[0].exitcode = -6

    harness.on_process = breakViewer
    harness.run(['day', 'night', 'stop'])

    assert [paths for _, paths in waits] == [['live.jpg']]*3
    assert len(viewers) == 2

    # No memory for a new process
    def failingStart(self):
        raise OSError("Cannot allocate memory")

    monkeypatch.setattr(FakeViewer, 'start', failingStart)
    lv.CaptureWindows().open(harness.config)


def testRestartedCaptureHasNoSecondWindow(monkeypatch, tmp_path, viewers):
    """ The windows stay open while the computer waits to reboot. If the reboot does not happen, the capture starts
        again, with one window of each kind.
    """

    harness = CaptureHarness(monkeypatch, tmp_path, start_daytime=False)
    harness.config.live_maxpixel_enable = True
    harness.config.slideshow_enable = True
    harness.config.reboot_after_processing = True
    monkeypatch.setattr(sc, 'REBOOT_PENDING_CAPTURE', None)
    monkeypatch.setattr(sc, '_pending_capture_atexit', True)
    _, waits = watchCapture(monkeypatch, harness, viewers)

    # The first capture returns after the night and waits for the reboot
    harness.script = ['day']
    sc.runCapture(harness.config, upload_manager=harness.upload_manager, daytime_mode=harness.daytime_mode,
        camera_mode_switch_trigger=harness.trigger, session_cut=harness.session_cut,
        session_cut_time=harness.session_cut_time)
    assert len([viewer for viewer in viewers if viewer.running]) == 2
    sc.stopPendingCapture()

    harness.run(['stop'])

    assert [paths for _, paths in waits] == [['ArchivedFiles', 'live.jpg']]*2
    assert not any([viewer.running for viewer in viewers])


def testStandardModeIsUnchanged(monkeypatch, tmp_path, viewers):
    """ Without the continuous capture only the live window of the night is opened and closed, as before. """

    harness = CaptureHarness(monkeypatch, tmp_path, start_daytime=False)
    harness.config.continuous_capture = False
    harness.config.live_maxpixel_enable = True
    harness.config.slideshow_enable = True
    live_jpg, waits = watchCapture(monkeypatch, harness, viewers)

    harness.script = ['stop']
    monkeypatch.setattr(sc, 'STOP_CAPTURE', False)
    with pytest.raises(SystemExit):
        sc.runCapture(harness.config, duration=10, upload_manager=harness.upload_manager,
            daytime_mode=harness.daytime_mode)

    assert waits == [(False, ['live.jpg'])]
    assert live_jpg == [False]
    assert len(viewers) == 1
    assert not viewers[0].running

    # The window has the size of the image
    assert viewers[0].kwargs['image']
    assert viewers[0].kwargs.get('geometry') is None


### CONTENT OF THE WINDOWS ###

def testLiveImageIsReadOnlyWhenItChanged(monkeypatch, tmp_path):
    """ The image is loaded and drawn once for every change, in its colours, and stays when the file is gone. """

    path = tmp_path/"live.png"
    replaceImage(path, np.full((HEIGHT, WIDTH), 30, dtype=np.uint8))

    # A colour image of the day (BGR)
    day_image = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    day_image[:] = (200, 60, 20)

    screen = FakeScreen(monkeypatch)
    viewer = lv.LiveViewer(str(path), image=True, banner_text="live", geometry=(100, 0, 320, 240))
    screen.run(viewer, [(600, lambda: replaceImage(path, day_image)), (1200, lambda: path.unlink())], 3600)

    assert len(screen.loads) == 2
    assert [name for _, name, _ in screen.shown] == ["live"]*2
    assert screen.shown[0][2].shape == (HEIGHT, WIDTH)
    assert tuple(screen.shown[1][2][-1, 0]) == (200, 60, 20)

    # A new image is on the screen within the interval of the checks
    assert 600 <= screen.shown[1][0] <= 606

    # The window is put in its place once
    assert screen.moved == [("live", 320, 240), ("live", 100, 0)]


def testBrokenAndMissingLiveImage(monkeypatch, tmp_path):
    """ Without an image, or with a broken one, a note is shown until there is a good one. """

    path = tmp_path/"live.png"

    screen = FakeScreen(monkeypatch)
    viewer = lv.LiveViewer(str(path), image=True)
    screen.run(viewer, [(20, lambda: path.write_bytes(b"half")),
        (40, lambda: replaceImage(path, np.full((HEIGHT, WIDTH), 90, dtype=np.uint8)))], 60)

    assert levelsShown(screen) == [0, 0, 90]
    assert [name for _, name, _ in screen.shown] == ["LiveViewer"]*3


def testSlideshowChangesToTheNewNight(monkeypatch, tmp_path):
    """ The slideshow shows the latest night which has FF files, over and over, and goes on with the new night when it
        was archived.
    """

    makeNight(tmp_path, "20261219_170000_000000", [10])
    makeNight(tmp_path, "20261220_170000_000000", [20, 21])

    # A cloudy night, another station, and an archive file
    makeNight(tmp_path, "20261221_170000_000000", [])
    (tmp_path/"YY0001_20261222_170000_000000").mkdir()
    (tmp_path/(STATION + "_20261221_170000_000000_detected.tar.bz2")).write_bytes(b"archive")

    screen = FakeScreen(monkeypatch)
    viewer = lv.LiveViewer(str(tmp_path), station_id=STATION, slideshow_pause=5.0)
    screen.run(viewer, [(300, lambda: makeNight(tmp_path, "20261222_170000_000000", [40, 41, 42]))], 600)

    # All images of the old night in turn, then only the new night from its first detection
    levels = levelsShown(screen)
    new = levels.index(40)
    assert levels[:new] == ([20, 21]*new)[:new]
    assert levels[new:] == ([40, 41, 42]*len(levels))[:len(levels) - new]
    assert 300 <= screen.shown[new][0] <= 300 + lv.NIGHT_CHECK_INTERVAL + 5

    # One image per interval
    assert len(levels) <= 600/5 + 1


def testSlideshowWithOneDetectionReadsItOnce(monkeypatch, tmp_path):
    """ A single detection is read and drawn once, and a second one is shown when it comes. """

    night_dir = makeNight(tmp_path, "20261220_170000_000000", [20])

    screen = FakeScreen(monkeypatch)
    viewer = lv.LiveViewer(str(tmp_path), station_id=STATION, slideshow_pause=5.0)
    screen.run(viewer, [(1000, lambda: addFF(night_dir, 1, 30))], 1062)

    assert levelsShown(screen)[:2] == [20, 30]
    assert screen.shown[1][0] >= 1000


def testSlideshowSurvivesBrokenFiles(monkeypatch, tmp_path):
    """ Files which cannot be read are left out, and nights which are deleted or cannot be listed do not end the
        slideshow. Without any night nothing is shown.
    """

    screen = FakeScreen(monkeypatch)
    archived_dir = tmp_path/"ArchivedFiles"
    viewer = lv.LiveViewer(str(archived_dir), station_id=STATION, slideshow_pause=5.0)

    def cutShort():
        """ Cut the second file of a new night short, and make the third one empty. """
        night_dir = makeNight(archived_dir, "20261220_170000_000000", [20, 21, 22, 23])
        names = sorted(os.listdir(str(night_dir)))
        whole = (night_dir/names[1]).read_bytes()
        (night_dir/names[1]).write_bytes(whole[:len(whole)//2])
        (night_dir/names[2]).write_bytes(b"")

    def deleteNight():
        """ Delete the night, but keep the directory above it. """
        for path in archived_dir.glob("*/*"):
            path.unlink()

    screen.run(viewer, [(100, cutShort), (400, deleteNight)], 700)

    assert min([time_shown for time_shown, _, _ in screen.shown]) >= 100
    assert max([time_shown for time_shown, _, _ in screen.shown]) <= 405
    assert set(levelsShown(screen)) == set([20, 23])


### PROCESSES ###

def waitUntilRunning(pid):
    """ Wait until the process of a viewer is at work, which takes a while if it has to import RMS first. The viewer
        lowers its priority then.

    Arguments:
        pid: [int] PID of the viewer.
    """

    deadline = time.time() + 60
    while (os.getpriority(os.PRIO_PROCESS, pid) < 19) and (time.time() < deadline):
        time.sleep(0.1)

    time.sleep(1)


@pytest.fixture
def pretendDisplay(monkeypatch):
    """ A display which is never used, as the viewers have nothing to show. """

    monkeypatch.setenv('DISPLAY', ':987')


@pytest.mark.skipif(os.name != 'posix', reason='POSIX priorities')
@pytest.mark.parametrize('method', multiprocessing.get_all_start_methods())
def testViewerProcessStopsFast(tmp_path, pretendDisplay, method):
    """ The process starts with every start method (it is pickled in all but fork), and stops within a few seconds. """

    method_before = multiprocessing.get_start_method()
    multiprocessing.set_start_method(method, force=True)

    viewer = lv.LiveViewer(str(tmp_path), station_id=STATION, slideshow_pause=3600.0, geometry=(0, 0, 640, 360))

    try:
        viewer.start()

        # It keeps running until it is stopped, whatever the length of the pause
        waitUntilRunning(viewer.pid)
        assert viewer.is_alive()

        time_stop = time.time()
        viewer.stop()
        assert not viewer.is_alive()
        assert viewer.exitcode == 0
        assert time.time() - time_stop < 4

    finally:
        multiprocessing.set_start_method(method_before, force=True)
        if viewer.is_alive():
            viewer.kill()


@pytest.mark.skipif(os.name != 'posix', reason='POSIX signals')
def testHangingViewerIsKilled(tmp_path, monkeypatch, pretendDisplay):
    """ A viewer which does not react any more, e.g. as the display does not answer, does not hold up the end of the
        program.
    """

    monkeypatch.setattr(lv, 'STOP_TIMEOUT', 0.5)
    monkeypatch.setattr(lv, 'KILL_TIMEOUT', 0.5)

    viewer = lv.LiveViewer(str(tmp_path), station_id=STATION)
    viewer.daemon = True
    viewer.start()

    # A stopped process ignores everything but SIGKILL
    os.kill(viewer.pid, signal.SIGSTOP)

    windows = lv.CaptureWindows()
    windows.viewers['live'] = viewer

    time_stop = time.time()
    windows.close()
    viewer.join(2)
    assert time.time() - time_stop < 4
    assert not viewer.is_alive()


@pytest.mark.skipif(not sys.platform.startswith('linux'), reason='the check is for Linux')
def testNoDisplay(tmp_path, monkeypatch):
    """ Without a display the viewer ends by itself, without an abort by the window library. """

    for name in ('DISPLAY', 'WAYLAND_DISPLAY', 'QT_QPA_PLATFORM'):
        monkeypatch.delenv(name, raising=False)

    viewer = lv.LiveViewer(str(tmp_path/"live.jpg"), image=True)
    viewer.start()
    viewer.join(30)
    assert viewer.exitcode == 0


@pytest.mark.skipif(not os.path.isdir('/proc'), reason='needs /proc')
@pytest.mark.parametrize('method', [name for name in ('fork', 'forkserver')
    if name in multiprocessing.get_all_start_methods()])
@pytest.mark.parametrize('ending', ['kill', 'exit'])
def testNoWindowStaysBehind(tmp_path, pretendDisplay, method, ending):
    """ The viewer ends with the capture program, also if that is killed, or exits without closing the windows. """

    script = '\n'.join(["import multiprocessing, sys, time",
        "sys.path.insert(0, {!r})".format(RMS_ROOT),
        "from types import SimpleNamespace",
        "from Utils.LiveViewer import CaptureWindows",
        "if __name__ == '__main__':",
        "    multiprocessing.set_start_method({!r})".format(method),
        "    windows = CaptureWindows()",
        "    windows.open(SimpleNamespace(live_maxpixel_enable=False, slideshow_enable=True, stationID='XX0001',",
        "        data_dir={!r}, archived_dir='.', width=640, height=360))".format(str(tmp_path)),
        "    print(windows.viewers['latest detections'].pid)",
        "    sys.stdout.flush()",
        "    time.sleep({:d})".format(8 if ending == 'exit' else 60)])
    script_path = tmp_path/"program.py"
    script_path.write_text(script)

    program = subprocess.Popen([sys.executable, str(script_path)], stdout=subprocess.PIPE)
    try:
        pid = int(program.stdout.readline())

        waitUntilRunning(pid)
        assert os.path.isdir('/proc/{:d}'.format(pid))

        if ending == 'kill':
            program.kill()
        program.wait(30)

        # The process is gone, or only its entry waits to be collected
        deadline = time.time() + 10
        while time.time() < deadline:
            try:
                with open('/proc/{:d}/stat'.format(pid)) as f:
                    if f.read().rsplit(')', 1)[1].split()[0] == 'Z':
                        break
            except (OSError, IOError):
                break
            time.sleep(0.2)
        else:
            pytest.fail("The viewer is still running")

    finally:
        if program.poll() is None:
            program.kill()
        program.stdout.close()
