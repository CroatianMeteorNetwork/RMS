""" Saved frames go from the capture process to the saver process one at a time (RMS.RawFrameSave). """

from __future__ import print_function, division, absolute_import

import multiprocessing
import os
import time

import cv2
import numpy as np
import pytest

from RMS.ConfigReader import Config
from RMS.FrameMetadata import fillRow, readImageMeta
from RMS.RawFrameSave import FrameSlots, RawFrameSaver, slotCount, SLOTS_MAX, SLOTS_MIN

SHAPE = (24, 32, 3)


def _config(**kw):
    config = Config()
    config.stationID, config.frame_file_type, config.save_frame_metadata = "XX0001", "png", False
    for k, v in kw.items():
        setattr(config, k, v)
    return config


def _files(tmp_path):
    return sorted(os.path.join(r, f) for r, _, fs in os.walk(str(tmp_path)) for f in fs)


def _drain(slots, timeout=30):
    t0 = time.time()
    while (slots.waiting() or slots.inProgress()) and time.time() - t0 < timeout:
        time.sleep(0.01)
    assert not slots.waiting() and not slots.inProgress()


def testSlotCount():
    assert slotCount(5) == 4 and slotCount(10) == SLOTS_MIN and slotCount(60) == SLOTS_MIN
    assert slotCount(1) == SLOTS_MAX and slotCount(0.04) == SLOTS_MAX
    assert slotCount(None) == SLOTS_MAX and slotCount(0) == SLOTS_MAX


def testSlotsHandOverInTimeOrderAndRefuseWhenFull():
    slots = FrameSlots(3, SHAPE)
    assert slots.take() is None and slots.waiting() == []
    for k in range(3):
        assert slots.put(np.full(SHAPE, k, np.uint8), 100.0 + k)
    assert not slots.put(np.full(SHAPE, 9, np.uint8), 200.0)          # every slot waiting: not taken
    assert len(slots.waiting()) == 3

    i = slots.take()
    frame, ts, meta, stack = slots.item(i)
    assert ts == 100.0 and np.all(frame == 0) and stack is None
    assert slots.inProgress() == [i] and len(slots.waiting()) == 2
    assert not slots.put(np.full(SHAPE, 9, np.uint8), 200.0)          # a frame being saved keeps its slot
    slots.done(i)

    assert slots.put(np.full(SHAPE, 3, np.uint8), 103.0)              # the freed slot, with a later frame
    got = []
    for _ in range(3):
        i = slots.take()
        got.append((slots.item(i)[1], int(slots.item(i)[0][0, 0, 0])))
        slots.done(i)
    assert got == [(101.0, 1), (102.0, 2), (103.0, 3)]                # earliest first, whatever the slot
    assert slots.take() is None


def testSlotsCarryTheExposureRecordAndTheStackRow():
    slots = FrameSlots(2, SHAPE, dtype=np.uint16, stacked=True)
    rec = (50.0, 0.001234, 40.0, {"exp_s": 0.001234, "again": 2.0}, 7)
    assert slots.put(np.full(SHAPE, 800, np.uint16), 50.0, fill_meta=lambda row: fillRow(row, rec), stack=(8, 49.8, 50.1))
    assert slots.put(np.full(SHAPE, 900, np.uint16), 55.0)
    frame, ts, meta, stack = slots.item(slots.take())
    want = np.empty_like(meta)
    fillRow(want, rec)
    assert np.array_equal(meta, want, equal_nan=True) and list(stack) == [8, 49.8, 50.1] and frame.dtype == np.uint16
    empty = np.empty_like(meta)
    fillRow(empty, None)
    assert np.array_equal(slots.item(slots.waiting()[0])[2], empty, equal_nan=True)


@pytest.mark.parametrize("method", [m for m in ("fork", "forkserver", "spawn") if m in multiprocessing.get_all_start_methods()])
def testEachFrameIsSavedAsItArrives(tmp_path, method):
    """ A frame is on disk a moment after it is handed over, not when a block has filled; under every start
        method the saver process sees the capture process's slots. """
    ctx_before = multiprocessing.get_start_method(allow_none=True)
    multiprocessing.set_start_method(method, force=True)
    try:
        slots = FrameSlots(4, SHAPE)
        saver = RawFrameSaver(str(tmp_path), slots, True, _config())
        saver.start()
        try:
            delays = []
            for k in range(6):
                assert slots.put(np.full(SHAPE, 10*k, np.uint8), 1.7e9 + 5*k)
                t0 = time.time()
                while len(_files(tmp_path)) < k + 1 and time.time() - t0 < 30:
                    time.sleep(0.005)
                _drain(slots)
                delays.append(time.time() - t0)
            # the first waits for the process to come up; after that a frame is saved within the poll and its encode
            assert max(delays[1:]) < 1.0
        finally:
            saver.stop()
            saver.join(10)
        assert not saver.is_alive()
    finally:
        multiprocessing.set_start_method(ctx_before, force=True)
    files = _files(tmp_path)
    assert len(files) == 6 and all(f.endswith("_d.png") for f in files)
    assert [int(cv2.imread(f, cv2.IMREAD_UNCHANGED)[0, 0, 0]) for f in files] == [10*k for k in range(6)]


def testStopSavesTheFramesStillWaiting(tmp_path):
    """ On a mode switch or shutdown the frames the saver process had not taken are saved by stop(), once. """
    slots = FrameSlots(4, SHAPE)
    saver = RawFrameSaver(str(tmp_path), slots, False, _config(save_frame_metadata=True))
    rec = (1.7e9, 0.02, 40.0, {"exp_s": 0.02, "again": 1.0}, 7)
    for k in range(3):                                                 # the saver process never started
        assert slots.put(np.full(SHAPE, k, np.uint8), 1.7e9 + 5*k, fill_meta=lambda row: fillRow(row, rec))
    saver.stop()
    files = _files(tmp_path)
    assert len(files) == 3 and all(f.endswith("_n.png") for f in files)
    assert not slots.waiting() and readImageMeta(files[0])["exp_us"] == 20000
    saver.stop()                                                       # twice a day, per camera: nothing more to do
    assert len(_files(tmp_path)) == 3


def testStopWaitsForTheFrameBeingWritten(tmp_path):
    """ stop() lets the saver process finish its frame before flushing, so no frame is written twice at once. """
    big = (1080, 1920, 3)
    slots = FrameSlots(3, big)
    saver = RawFrameSaver(str(tmp_path), slots, True, _config(png_compression=6))
    saver.start()
    try:
        rng = np.random.RandomState(1)
        frame = rng.randint(0, 255, big).astype(np.uint8)            # noise: a slow encode
        _drain(slots)
        time.sleep(0.5)                                                # the process is up
        for k in range(3):
            assert slots.put(frame, 1.7e9 + 5*k)
        time.sleep(0.1)                                                # the first is being written
    finally:
        saver.stop()
        saver.join(10)
    assert not saver.is_alive()
    files = _files(tmp_path)
    assert len(files) == 3
    for f in files:
        assert np.array_equal(cv2.imread(f, cv2.IMREAD_UNCHANGED), frame)
