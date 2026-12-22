""" Unit tests for live.jpg: the latest image of the camera in the data directory, the maxpixel at night and the latest
    saved frame by day. The file is replaced at once, so a reader never gets a part of it.
"""

from __future__ import print_function, division, absolute_import

import multiprocessing
import os
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import RMS.Compression as compression
import RMS.RawFrameSave as rfs
import RMS.Routines.Image as image_module


# 2026-12-22 12:00:00 UTC
NOON = 1797940800.0

HEIGHT, WIDTH = 120, 400


def makeSaver(tmp_path, daytime=True, live_jpg=True, shape=(4, HEIGHT, WIDTH, 3)):
    """ Make a raw frame saver which is not started, with a config which has only the needed options.

    Arguments:
        tmp_path: [Path] Data directory.

    Keyword arguments:
        daytime: [bool] Daytime mode of the camera.
        live_jpg: [bool] Value of the option live_jpg.
        shape: [tuple] Shape of the buffer of the frames.

    Return:
        [RawFrameSaver] The saver.
    """

    config = SimpleNamespace(data_dir=str(tmp_path), stationID="XX0001", live_jpg=live_jpg, uyvy_pixelformat=False,
        frame_file_type='png', png_compression=3, jpgs_quality=90)

    def double():
        return multiprocessing.Value('d', 0.0)

    return rfs.RawFrameSaver(str(tmp_path/"FramesFiles"), multiprocessing.Array('B', int(np.prod(shape))), double(),
        multiprocessing.Array('B', int(np.prod(shape))), double(), multiprocessing.Array('d', shape[0]),
        multiprocessing.Array('d', shape[0]), daytime, config, shape)


def frame(level, shape=(HEIGHT, WIDTH, 3)):
    """ A frame with one level in all pixels.

    Arguments:
        level: [int or tuple] Level of the pixels, or one per channel.

    Keyword arguments:
        shape: [tuple] Shape of the frame.

    Return:
        [ndarray] The frame.
    """

    image = np.zeros(shape, dtype=np.uint8)
    image[:] = level

    return image


def liveImage(tmp_path):
    """ Read live.jpg.

    Arguments:
        tmp_path: [Path] Data directory.

    Return:
        [ndarray] The image as it is in the file (BGR if it has colour), None if there is no file.
    """

    return cv2.imread(str(tmp_path/"live.jpg"), cv2.IMREAD_UNCHANGED)


def testNewestFrameOfTheDayWithItsColour(tmp_path):
    """ By day live.jpg is the newest frame of the block in its colours, with the label at the bottom, and the saved
        frame is not changed. Frames after the end mark of the block are not used.
    """

    # A blue frame (BGR) is the newest one, the last is left over from an earlier block
    frames = [frame(10), frame((200, 60, 20)), frame(250)]
    makeSaver(tmp_path).updateLiveJPG(list(zip(frames, [NOON, NOON + 5, 0])))

    live = liveImage(tmp_path)
    assert live.shape == (HEIGHT, WIDTH, 3)
    assert np.allclose(live[:80].mean(axis=(0, 1)), (200, 60, 20), atol=4)

    # The label is only in the lowest lines
    assert live[HEIGHT - 20:].std() > live[:80].std()
    assert live[HEIGHT - 20:, :, 2].max() > 200

    assert np.array_equal(frames[1], frame((200, 60, 20)))
    assert os.listdir(str(tmp_path)) == ['live.jpg']


def testLabelIsTheSameByDayAndAtNight(tmp_path, monkeypatch):
    """ The label has the station and the date and time in UTC in both modes. """

    labels = []
    put_text = cv2.putText
    monkeypatch.setattr(image_module.cv2, 'putText',
        lambda image, text, *args, **kwargs: labels.append(text) or put_text(image, text, *args, **kwargs))

    saver = makeSaver(tmp_path)
    saver.updateLiveJPG([(frame(10), NOON)])

    # The arrays of the compressed block: maxpixel, maxframe, average and standard deviation
    compressed = np.zeros((4, HEIGHT, WIDTH), dtype=np.uint8)
    compressed[0] = 90
    compression.Compressor.saveLiveJPG(SimpleNamespace(config=saver.config), compressed, NOON)

    assert labels == ["XX0001 2026-12-22 12:00:00 UTC"]*2
    assert liveImage(tmp_path).shape == (HEIGHT, WIDTH)
    assert abs(liveImage(tmp_path)[:80].mean() - 90) < 2


@pytest.mark.parametrize('daytime, live_jpg', [(False, True), (True, False)])
def testNotWrittenAtNightOrWithoutTheOption(tmp_path, daytime, live_jpg):
    """ The saved frames of the night do not replace the maxpixel, and nothing is written without the option. """

    makeSaver(tmp_path, daytime=daytime, live_jpg=live_jpg).updateLiveJPG([(frame(10), NOON)])

    assert os.listdir(str(tmp_path)) == []


def testFrameWithTwoChannels(tmp_path):
    """ Of a frame with two channels (yuyv) the luma is shown. """

    makeSaver(tmp_path).updateLiveJPG([(frame((70, 128), (HEIGHT, WIDTH, 2)), NOON)])

    assert liveImage(tmp_path).shape == (HEIGHT, WIDTH)
    assert abs(liveImage(tmp_path)[:80].mean() - 70) < 2


def testAtMostOneWritePerTenSeconds(tmp_path, monkeypatch):
    """ Blocks of frames which come fast do not write the image every time. """

    saver = makeSaver(tmp_path)

    # The time in s of the blocks, the clock runs on in the module of the saver only
    clock = [0.0]
    written = []
    monkeypatch.setattr(rfs, 'time', SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(rfs, 'saveLiveImage', lambda *args, **kwargs: written.append(clock[0]))

    for clock[0] in (0, 2, 4, 6, 8, 10, 12, 20, 70):
        saver.updateLiveJPG([(frame(10), NOON + clock[0])])

    assert written == [0, 10, 20, 70]


def testInterruptedWriteKeepsTheLastImage(tmp_path, monkeypatch):
    """ The new image is written under another name, so an interrupted write leaves the last image whole, by day and at
        night.
    """

    saver = makeSaver(tmp_path)
    saver.updateLiveJPG([(frame(40), NOON)])
    before = (tmp_path/"live.jpg").read_bytes()

    def halfWrite(path, image, **kwargs):
        """ Write the start of a file, as when the disk gets full. """
        with open(path, 'wb') as f:
            f.write(b"half")
        raise IOError("No space left on device")

    monkeypatch.setattr(image_module, 'saveImage', halfWrite)
    monkeypatch.setattr(compression, 'saveImage', halfWrite, raising=False)

    # Neither of the two raises an error
    saver.live_jpg_time = None
    saver.updateLiveJPG([(frame(80), NOON + 10)])
    assert (tmp_path/"live.jpg").read_bytes() == before

    compression.Compressor.saveLiveJPG(SimpleNamespace(config=saver.config),
        np.zeros((4, HEIGHT, WIDTH), dtype=np.uint8), NOON + 20)
    assert (tmp_path/"live.jpg").read_bytes() == before


@pytest.mark.parametrize('broken', [False, True])
def testSaverProcessUpdatesTheImage(tmp_path, monkeypatch, broken):
    """ The process which saves the frames writes live.jpg, and an error there does not stop the saving: the frames of
        two blocks are on the disk in both cases.
    """

    # A directory in the place of live.jpg makes every update fail
    if broken:
        (tmp_path/"live.jpg").mkdir()

    saver = makeSaver(tmp_path)
    saver.ensureViews()
    saver.start()

    try:
        blocks = [(saver.array1, saver.timeStamps1, saver.start_time1),
            (saver.array2, saver.timeStamps2, saver.start_time2)]
        for i, (array, timestamps, start_time) in enumerate(blocks):

            # Fill the buffer as the capture does, and wait until the saver gives it back
            array[:] = 50
            timestamps[:] = NOON + 20*i + 5*np.arange(len(timestamps))
            start_time.value = NOON + 20*i

            deadline = time.time() + 60
            while (start_time.value != 0) and (time.time() < deadline):
                time.sleep(0.05)
            assert start_time.value == 0

    finally:
        saver.exit.set()
        saver.join(30)
        if saver.is_alive():
            saver.terminate()

    names = [name for _, _, files in os.walk(str(tmp_path/"FramesFiles")) for name in files]
    assert len(names) == 8
    assert broken or (abs(liveImage(tmp_path)[:80].mean() - 50) < 2)
