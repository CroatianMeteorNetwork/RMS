# RPi Meteor Station
# Copyright (C) 2015  Dario Zubovic
# 
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
# 
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
# 
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.

from __future__ import print_function, division, absolute_import

import os
import sys
import ctypes
import traceback
import time
import multiprocessing
from math import ceil, floor

import cv2
import numpy as np

from RMS.Logger import getLogger, getLoggingQueue, initChildProcess
from RMS.Misc import mkdirP, setParentDeathSignal, AtomicFlag
from RMS.HighlightRebuild import rebuildGreen, rebuildGreenInvert
from RMS.FrameMetadata import NFIELDS as META_FIELDS, fillRow, rowToDict, writeImage, greenCeiling
from RMS.FrameStack import STACK_SCALE, stackToImage

# Get the logger from the main module
log = getLogger("rmslogger")


# A saved frame is handed from the capture process to the saver process as soon as it is taken.
# The slots between them only have to outlast a pause of the saver (a disk or writeback stall):
# this many seconds of frames, within the slot count limits. One 1080p colour frame is 6 MB
# (12 MB as a 16-bit stack), so the default 5 s interval holds 4 slots, 25-50 MB.
SLOT_BACKLOG_S = 20.0
SLOTS_MIN, SLOTS_MAX = 2, 8

# The saver looks for a new frame this often (seconds): what a frame waits before it is encoded
SLOT_POLL_S = 0.05

# The saver's line in the log, every this many seconds: often enough to show in the terminal that
# frames are being saved (the blocks it replaced logged a line every 25-50 s)
SUMMARY_EVERY_S = 30.0

# stop() waits this long for the saver process to finish the frame it is writing
STOP_WAIT_S = 4.0


def slotCount(interval):
    """ How many frame slots to keep for frames saved every `interval` seconds. """

    try:
        interval = float(interval)
    except (TypeError, ValueError):
        interval = 0.0

    if not interval > 0:
        return SLOTS_MAX

    return int(min(SLOTS_MAX, max(SLOTS_MIN, ceil(SLOT_BACKLOG_S/interval))))


class FrameSlots(object):
    """ The frames on their way from the capture process to the saver process: a few slots in
        shared memory, each holding one frame with its timestamp, exposure record and stack row.

        One writer (capture: put) and one reader (the saver: take, done), without locks: a
        process killed mid-way cannot leave one held (see RMS.Misc.AtomicFlag). Each slot has a
        state, a double: 0 free, t > 0 a frame of time t waiting to be saved, -t that frame being
        saved. The writer fills a free slot and stores its state last; the reader only looks at
        slots whose state it read twice the same (a torn 32-bit read cannot repeat), and frees a
        slot once its file is written. So a slot is touched by one side at a time.

        When no slot is free the frame is not taken (put returns False): the saver has been stuck
        for the whole backlog, and capture must not wait for it.
    """

    def __init__(self, n_slots, frame_shape, dtype=np.uint8, stacked=False):
        """
        Arguments:
            n_slots: [int] Number of slots (slotCount).
            frame_shape: [tuple] Shape of one frame, (h, w) or (h, w, channels).

        Keyword arguments:
            dtype: numpy.uint8, or numpy.uint16 for stacks (sums of frames, RMS.FrameStack).
            stacked: [bool] Frames are stacks: each slot also carries (frame count, first frame
                time, last frame time).
        """

        self.n_slots = int(n_slots)
        self.frame_shape = tuple(int(x) for x in frame_shape)
        self.dtype = np.dtype(dtype)
        ctype = ctypes.c_uint16 if self.dtype == np.uint16 else ctypes.c_uint8

        # multiprocessing.Array BASE objects: they reach the saver process by inheritance under
        # fork, spawn and forkserver alike. The numpy views are built per process (_views)
        self.state_base = multiprocessing.Array(ctypes.c_double, self.n_slots, lock=False)
        self.frames_base = multiprocessing.Array(ctype, self.n_slots*int(np.prod(self.frame_shape)), lock=False)
        self.meta_base = multiprocessing.Array(ctypes.c_double, self.n_slots*META_FIELDS, lock=False)
        self.stack_base = multiprocessing.Array(ctypes.c_double, self.n_slots*3, lock=False) if stacked else None

        self._v = None
        self._next = 0


    def __getstate__(self):
        # A numpy view pickles by value and would disconnect from the shared memory
        d = dict(self.__dict__)
        d['_v'] = None
        return d


    def _views(self):
        if self._v is None:
            state = np.ctypeslib.as_array(self.state_base)
            frames = np.ctypeslib.as_array(self.frames_base).reshape((self.n_slots,) + self.frame_shape)
            meta = np.ctypeslib.as_array(self.meta_base).reshape(self.n_slots, META_FIELDS)
            stack = None if self.stack_base is None else np.ctypeslib.as_array(self.stack_base).reshape(self.n_slots, 3)
            self._v = (state, frames, meta, stack)
        return self._v


    @property
    def nbytes(self):
        """ Size of the frame slots in bytes. """
        return self.n_slots*int(np.prod(self.frame_shape))*self.dtype.itemsize


    def _state(self, i):
        """ A slot's state, read until two reads agree. """
        state = self._views()[0]
        v2 = float(state[i])
        for _ in range(3):
            v1 = float(state[i])
            v2 = float(state[i])
            if v1 == v2:
                break
        return v2


    def put(self, frame, timestamp, fill_meta=None, stack=None):
        """ Capture side: hand over one frame. The frame is copied into a free slot.

        Arguments:
            frame: [ndarray] The frame (or the stack's sum), of the slots' shape and dtype.
            timestamp: [float] Its time, > 0.

        Keyword arguments:
            fill_meta: function(row) that writes the frame's exposure record into the slot's
                row (RMS.FrameMetadata.fillRow), or None for a frame without one.
            stack: (frame count, first frame time, last frame time) of a stack, or None.

        Return:
            [bool] False when every slot is still waiting for the saver: the frame is not taken.
        """

        state, frames, meta, stack_rows = self._views()

        for k in range(self.n_slots):
            i = (self._next + k) % self.n_slots
            if state[i] == 0:
                break
        else:
            return False

        frames[i] = frame
        if fill_meta is not None:
            fill_meta(meta[i])
        else:
            fillRow(meta[i], None)
        if stack_rows is not None:
            stack_rows[i] = stack if stack is not None else (0, 0, 0)

        # Stored last: from here the slot is the saver's
        state[i] = float(timestamp)
        self._next = (i + 1) % self.n_slots

        return True


    def take(self):
        """ Saver side: the waiting frame with the earliest time, marked as being saved.

        Return:
            [int] Its slot, or None when no frame is waiting.
        """

        best, best_t = None, 0.0
        for i in range(self.n_slots):
            t = self._state(i)
            if t > 0 and (best is None or t < best_t):
                best, best_t = i, t

        if best is not None:
            self._views()[0][best] = -best_t

        return best


    def item(self, i):
        """ (frame, timestamp, meta row, stack row or None) of a slot, as saveFramesToDisk takes
            them. The frame is a view of the slot; the rows are copies. """

        state, frames, meta, stack_rows = self._views()

        return (frames[i], abs(self._state(i)), meta[i].copy(), None if stack_rows is None else stack_rows[i].copy())


    def done(self, i):
        """ Saver side: the slot's frame is on disk, the slot is free again. """
        self._views()[0][i] = 0.0


    def waiting(self):
        """ The slots holding a frame not yet taken by the saver, earliest first. """
        t = [(self._state(i), i) for i in range(self.n_slots)]
        return [i for ti, i in sorted(t) if ti > 0]


    def inProgress(self):
        """ The slots whose frame the saver has taken and not finished. """
        return [i for i in range(self.n_slots) if self._state(i) < 0]


class RawFrameSaver(multiprocessing.Process):
    """ Saves the frames the capture process hands over (FrameSlots) as image files, each as soon
        as it arrives. The encoding takes a few tenths of a second per frame, which is why it is
        not done in the capture loop.
    """

    running = False

    def __init__(self, saved_frames_dir, slots, daytime_mode, config):
        """

        Arguments:
            saved_frames_dir: directory to save raw frames to
            slots: [FrameSlots] The shared slots the capture process puts the frames into. Uint16
                slots hold stacks (config.frame_stack), saved as 16-bit PNG means (RMS.FrameStack).
                The exposure record carried with each frame (RMS.FrameMetadata rows) is embedded
                in the saved image when config.save_frame_metadata is on.
            daytime_mode: [bool] True if the camera is in daytime mode, False if in nightime mode
            config: configuration class

        """

        super(RawFrameSaver, self).__init__()

        self.saved_frames_dir = saved_frames_dir
        self.slots = slots
        self.daytime_mode = daytime_mode
        self.config = config

        # What the summary line reports (see saveFramesToDisk and run)
        self._stats = None

        self.total_saved_frames = 0
        self.day_of_year = time.strftime("%j", time.gmtime())

        # Lock-free flags: this process is terminated/SIGKILLed in the normal disconnect
        # path, and a killed process must not be able to orphan an Event lock (see AtomicFlag)
        self.exit = AtomicFlag()
        self.run_exited = AtomicFlag()

        # Grab the logging queue on the parent side so the child can re-attach logging
        # under the 'forkserver'/'spawn' start methods (handlers are not inherited there)
        self.logging_queue = getLoggingQueue()

        # PID of the logical parent (BufferedCapture). __init__ runs in the parent, so this
        # is captured correctly under fork, spawn AND forkserver - unlike os.getppid(),
        # which under forkserver returns the fork-server, not BufferedCapture. Used in run()
        # to self-terminate if the parent dies without setting our exit Event (watchdog
        # force-kill), so an orphan can never linger and leak its buffer. Start-method- and
        # platform-agnostic, so it works across Python 3.6-3.14.
        self.parent_pid = os.getpid()


    def saveFramesToDisk(self, frametimes, daytime_mode=False, summarize=True):
        """Saves raw image frames to disk with timestamp-based filenames.

        This method calculates each filename using station ID, the UTC date
        and time from the timestamp, and the milliseconds part of the timestamp
        to ensure uniqueness, and then saves the frames in the specified format
        to the saved_frames_dir directory.

        Each file is stored in a path based on its time:
        saved_frames_dir/YYYY/YYYYMMDD-DoY/YYYYMMDD-DoY_HH/stationID_YYYYMMDD_HHMMSS_MMM.ttt

        Where 'DoY' is day of year and 'ttt' is either the jpg or png file type.

        Arguments
        ---------
            frametimes : [List] list of (frame, timestamp, meta row or None, stack row or None)

        Keyword arguments
        -----------------
            summarize : [bool] Log what was saved and rebuilt in this call (True by default). The
                saver process saves one frame per call and passes False: the figures are then
                added to its running totals, logged every SUMMARY_EVERY_S (logSummary).
        """

        frame_count = sum(1 for item in frametimes if item[1] != 0)
        if summarize and frame_count > 0:
            mode_str = "day" if daytime_mode else "night"
            log.info("Saving %d raw frames to disk (%s mode)", frame_count, mode_str)

        # Daytime highlight rebuild (config.day_highlight_rebuild, off by default): frames whose
        # green sits on a clip plateau below full scale (WB gains scaled down by podcontrol's WB
        # rung) get green rebuilt from red/blue, so raw-saturated areas are not magenta.
        # config.day_highlight_method: 'chroma' (any camera) or 'invert' (cameras at satu 255,
        # needs the frame's exposure record). Counted per block and logged once.
        rebuild = daytime_mode and getattr(self.config, 'day_highlight_rebuild', False)
        invert = getattr(self.config, 'day_highlight_method', 'chroma') == 'invert'
        rebuilt = []

        embed = getattr(self.config, 'save_frame_metadata', False)
        n_meta = 0

        for item in frametimes:

            frame, timestamp = item[0], item[1]
            meta_row = item[2] if len(item) > 2 else None
            stack_row = item[3] if len(item) > 3 else None
            frame_info = None

            # If timestamp is 0, then we've reached the end and this is the last block 
            if timestamp == 0:
                break

            # A stack: the sum of its frames -> 16-bit mean, STACK_SCALE per 8-bit code
            stack_n = 0
            if stack_row is not None:
                stack_n = int(stack_row[0])
                frame = stackToImage(frame, stack_n)

            # Handle when frame has only two channels (yuyv/uyvy)
            # OpenCV only supports 1, 3, or 4 color channels
            if (len(frame.shape) == 3) and (frame.shape[2] == 2):
                # If UYVY image given, luma (Y) channel is channel 1
                if self.config.uyvy_pixelformat:
                    frame = frame[:, :, 1]
                
                # Otherwise, take the first available channel
                else:
                    frame = frame[:, :, 0]

            if rebuild:
                try:
                    # The rebuild works on 8-bit codes: a 16-bit stack is rebuilt through its 8-bit
                    # rounding, and only the pixels the rebuild changed take the rebuilt values
                    frame8 = frame if frame.dtype == np.uint8 else \
                        cv2.addWeighted(frame, 1.0/STACK_SCALE, frame, 0.0, 0.0, dtype=cv2.CV_8U)
                    if invert:
                        new8, info = rebuildGreenInvert(frame8, rowToDict(meta_row))
                    else:
                        new8, info = rebuildGreen(frame8, ceiling=greenCeiling(meta_row))
                    if info is not None:
                        if frame.dtype == np.uint8:
                            frame = new8
                        else:
                            changed = np.any(new8 != frame8, axis=-1)
                            frame[changed] = new8[changed].astype(np.uint16)*STACK_SCALE
                        rebuilt.append(info)
                        frame_info = info
                except Exception as e:
                    log.warning("Highlight rebuild failed, frame saved as captured: {0}".format(e))

            # In case the timestamp day changes mid-block
            if self.day_of_year != time.strftime("%j", time.gmtime(timestamp)):
                
                # Adjust values for the day change
                self.total_saved_frames = 0
                self.day_of_year = time.strftime("%j", time.gmtime(timestamp))


            # Generate names for the file and path
            date_string = time.strftime("%Y%m%d_%H%M%S", time.gmtime(timestamp))
            timed_dir_string = time.strftime("%Y/%Y%m%d-%j/%Y%m%d-%j_%H", time.gmtime(timestamp))

            # Calculate milliseconds
            millis = int((timestamp - floor(timestamp))*1000)

            # Suffix for indicating if the camera is in daytime or nighttime mode
            mode_suffix = ""
            if daytime_mode:
                mode_suffix = "_d"
            else:
                mode_suffix = "_n"

            # Create the filename (stacks are always 16-bit PNG)
            if (self.config.frame_file_type == 'png') or stack_n:
                file_extension = '.png'
            else:
                file_extension = '.jpg'

            filename = "{0}_{1}_{2:03d}{3}{4}".format(
                str(self.config.stationID).zfill(3),
                date_string,
                millis,
                mode_suffix,
                file_extension
            )

            # Full path for saving the file
            frame_dir_path = os.path.join(self.saved_frames_dir, timed_dir_string)
            mkdirP(frame_dir_path)
            frame_path = os.path.join(frame_dir_path, filename)

            # Write the image file (with the frame's exposure record embedded, if enabled)
            try:
                if file_extension == '.png':
                    params = [int(cv2.IMWRITE_PNG_COMPRESSION), self.config.png_compression]

                    # 16-bit: the RLE strategy writes the same size in half the time (0.43 vs 0.9 s
                    # for a 1080p colour stack at level 3)
                    if frame.dtype == np.uint16:
                        params += [int(cv2.IMWRITE_PNG_STRATEGY), int(cv2.IMWRITE_PNG_STRATEGY_RLE)]
                else:
                    params = [int(cv2.IMWRITE_JPEG_QUALITY), self.config.jpgs_quality]

                meta = rowToDict(meta_row) if embed else None
                if embed and frame_info is not None:
                    meta = dict(meta or {})
                    meta["highlight_rebuild"] = {k: (round(v, 4) if isinstance(v, float) else v)
                                                 for k, v in frame_info.items()}

                # A stack always says what it is: frames averaged, their time span, and the scale
                # of the 16-bit values (codes = value/stack_scale)
                if stack_n:
                    meta = dict(meta or {})
                    meta.update(stack_n=stack_n, stack_scale=STACK_SCALE,
                                stack_t0=round(float(stack_row[1]), 6), stack_t1=round(float(stack_row[2]), 6))
                if meta:
                    meta["saved_utc"] = round(float(timestamp), 6)
                    n_meta += 1
                    writeImage(frame_path, frame, params, meta)
                else:
                    cv2.imwrite(frame_path, frame, params)

                log.debug("Frame saved: {0}".format(filename))

            except Exception as e:
                log.error("Could not save frame to disk: {0}".format(e))

            self.total_saved_frames += 1

        if not summarize:
            st = self._stats
            if st is not None:
                st["frames"] += frame_count
                st["meta"] += n_meta
                st["rebuilt"] += len(rebuilt)
                if rebuilt:
                    st["last_rebuilt"] = rebuilt[-1]
                    st["clipped"] = max([st["clipped"]] + [r["clipped"] for r in rebuilt])
            return

        if embed and frame_count > 0 and n_meta < frame_count:
            log.debug("Frame metadata embedded in %d of %d frames (no exposure record for the rest)", n_meta, frame_count)

        if rebuilt:
            self._logRebuilt(rebuilt[-1], len(rebuilt), frame_count, max(r["clipped"] for r in rebuilt))


    @staticmethod
    def _logRebuilt(last, n_rebuilt, frame_count, clipped):
        if last.get("method") == "invert":
            detail = "plane G = %.2f R + %.2f B, record ceiling %d" % (last["k_r"], last["k_b"], last["ceiling"])
        else:
            detail = "ratios %s kR %.2f kB %.2f" % (last["ratios"], last["k_r"], last["k_b"])
        log.info("Highlight rebuild (%s): %d of %d frames (green plateau %d, %.1f%% clipped max, %s)",
                 last.get("method", "chroma"), n_rebuilt, frame_count, last["plateau"], 100*clipped, detail)


    def _resetStats(self):
        self._stats = {"since": time.time(), "frames": 0, "meta": 0, "rebuilt": 0, "last_rebuilt": None,
                       "clipped": 0.0, "save_s": 0.0, "save_max_s": 0.0, "wait_max_s": 0.0}


    def logSummary(self):
        """ One line for the frames saved since the last one: how many, how long a save took, how
            long a frame waited for the saver, and the highlight rebuilds. """

        st = self._stats
        if st is None or not st["frames"]:
            self._resetStats()
            return

        log.info("Saved %d raw frames in %.0f s (%s mode): %.2f s per frame, %.2f s the longest; "
                 "a frame waited %.2f s at most", st["frames"], time.time() - st["since"],
                 "day" if self.daytime_mode else "night", st["save_s"]/st["frames"], st["save_max_s"],
                 st["wait_max_s"])

        if getattr(self.config, 'save_frame_metadata', False) and st["meta"] < st["frames"]:
            log.debug("Frame metadata embedded in %d of %d frames (no exposure record for the rest)",
                      st["meta"], st["frames"])

        if st["rebuilt"]:
            self._logRebuilt(st["last_rebuilt"], st["rebuilt"], st["frames"], st["clipped"])

        self._resetStats()


    def stop(self):
        """ Stop saving frames. Called in the capture process, on shutdown and on every day/night
            mode switch: the saver process finishes the frame it is writing and exits, and the
            frames still waiting in the slots are saved here.
        """

        self.exit.set()
        log.debug('Raw frame saver exit flag set')

        slots = getattr(self, 'slots', None)
        if slots is None:
            log.debug('Raw frame saver slots already released - nothing to flush')
            return

        # Let the saver process finish its frame, so that the flush below is the only one taking
        # frames from the slots. A process that was never started, or has died, is not waited for
        t_beg = time.monotonic()
        while (not self.run_exited.is_set()) and (time.monotonic() - t_beg < STOP_WAIT_S):
            try:
                if (self.pid is None) or (not self.is_alive()):
                    break
            except (AssertionError, ValueError):
                break                           # not this process's child: nothing to tell from
            time.sleep(0.05)

        busy = slots.inProgress()
        if busy:
            # Still being written by a saver stuck on the disk, or lost with a saver that died
            log.warning("%d raw frame(s) taken by the frame saver were not finished", len(busy))

        leftovers = []
        for i in slots.waiting():
            frame, ts, meta, stack = slots.item(i)
            leftovers.append((i, (frame.copy(), ts, meta, stack)))

        if leftovers:
            log.info("Flushing %d tail-end raw frames before shutdown", len(leftovers))
            self.saveFramesToDisk([item for _, item in leftovers], self.daytime_mode)

            # Free the slots so that nothing saves them again
            for i, _ in leftovers:
                slots.done(i)

        # Drop this process's reference to the shared memory
        self.slots = None


    def start(self):
        """ Start raw frame saving.
        """

        super(RawFrameSaver, self).start()


    def run(self):
        """ Save each frame the capture process hands over, as it arrives.
        """

        # Die if our parent BufferedCapture dies (e.g. watchdog force-kill). Without this
        # the orphaned saver loops forever on a shared exit flag that is never set,
        # holding its frame slots; hundreds accumulated and ran the box out of memory.
        # Set as early as possible. Note that under forkserver this fires on the wrong
        # parent's death, which is why the os.kill() liveness probe in the loop below
        # complements it.
        setParentDeathSignal()

        # Re-establish logging and signal handling in the child (no-op under 'fork')
        initChildProcess(self.logging_queue, self.config)

        slots = self.slots
        self._resetStats()
        last_probe = time.monotonic()

        try:
            # Repeat until the raw frame saver is stopped from the outside
            while not self.exit.is_set():

                i = slots.take()

                if i is None:

                    # Forkserver-safe orphan guard: if the logical parent (BufferedCapture)
                    # is gone, our exit flag will never be set, so self-terminate instead
                    # of spinning here forever holding the frame slots. Complements
                    # PR_SET_PDEATHSIG (which doesn't fire correctly under forkserver).
                    # POSIX only: on Windows signal 0 is CTRL_C_EVENT, so os.kill(pid, 0)
                    # is not a liveness probe there. ProcessLookupError (ESRCH) rather than
                    # OSError, so an EPERM on a live parent isn't mistaken for death.
                    if (os.name == 'posix') and (time.monotonic() - last_probe >= 0.1):
                        last_probe = time.monotonic()
                        try:
                            os.kill(self.parent_pid, 0)
                        except ProcessLookupError:
                            log.warning('RawFrameSaver: parent process %d gone, exiting orphan',
                                        self.parent_pid)
                            self.run_exited.set()
                            return None

                    if time.time() - self._stats["since"] >= SUMMARY_EVERY_S:
                        self.logSummary()

                    time.sleep(SLOT_POLL_S)
                    continue

                item = slots.item(i)
                t = time.time()

                self.saveFramesToDisk([item], self.daytime_mode, summarize=False)

                # The frame is on disk: the slot is the capture process's again
                slots.done(i)

                dt = time.time() - t
                st = self._stats
                st["save_s"] += dt
                st["save_max_s"] = max(st["save_max_s"], dt)

                # How long the frame waited: from when the capture process had it to when the saver
                # took it. (For a single frame that is its own time; a stack is handed over after
                # its last frame.) Only meaningful with the clock the frames are stamped with
                t_ready = item[3][2] if (item[3] is not None and item[3][0] > 0) else item[1]
                st["wait_max_s"] = max(st["wait_max_s"], t - float(t_ready))

                log.debug("Raw frame saving time: {:.3f} s".format(dt))

            self.logSummary()
            log.debug('Raw frame saver run exit')
            self.run_exited.set()

        except KeyboardInterrupt:
            log.info("RawFrameSaver process received interrupt signal. Shutting down gracefully...")
            self.exit.set()
            self.run_exited.set()
        except Exception as e:
            log.error("Error in RawFrameSaver process: {}".format(e))
            log.debug(repr(traceback.format_exception(*sys.exc_info())))
            self.exit.set()
            self.run_exited.set()
