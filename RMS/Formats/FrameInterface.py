""" Module which provides a common functional interface for loading video frames/images from different
    input data formats. """

from __future__ import print_function, division, absolute_import

import os
import sys
import copy
import datetime
import mmap
import threading
import time
import weakref
from collections import OrderedDict


# Rawpy for DFN images
try:
    import rawpy
except ImportError:
    pass


import cv2
import numpy as np
from astropy.io import fits

from RMS.Astrometry.Conversions import unixTime2Date, datetime2UnixTime
from RMS.Misc import UTCFromTimestamp
from RMS.Formats.FFfile import read as readFF
from RMS.Formats.FFfile import reconstructFrame as reconstructFrameFF
from RMS.Formats.FFfile import validFFName, filenameToDatetime
from RMS.Formats.FFfile import getMiddleTimeFF, selectFFFrames
from RMS.Formats.FRbin import read as readFR, validFRName
from RMS.Formats.FrameTimes import FrameTimeTable, loadFrameTimes, findFrameTimesFile, frameTimesPaths, \
    isCaptureTimesSource, parseTimelapseName, readCaptureTimes, alignCaptureTimes, readVideoTimestamps, \
    snapCaptureTimes
from RMS.Formats.Vid import readFrame as readVidFrame
from RMS.Formats.Vid import readFrames as readVidFrames
from RMS.Formats.Vid import readFramesInto as readVidFramesInto
from RMS.Formats.Vid import readPart as readVidPart
from RMS.Formats.Vid import splitFrames as splitVidFrames
from RMS.Formats.Vid import dropFromPageCache
from RMS.Formats.Vid import HEADER_DTYPE as VID_HEADER_DTYPE
from RMS.Formats.Vid import setHeader as setVidHeader
from RMS.Formats.Vid import VidStruct
from RMS.Formats.Vid import frameTimeModel as vidFrameTimeModel
from RMS.Formats.Vid import repairFrameTime as repairVidFrameTime
from RMS.Formats.Vid import sampleTimeModel, wholeSecondsOff
from RMS.GeoidHeightEGM96 import wgs84toMSLHeight
from RMS.Routines import Image
from RMS.Routines.GstreamerCapture import GstVideoFile
from RMS.Logger import getLogger

# Get the logger from the main module
log = getLogger("rmslogger")


# Define a single, safe messagebox function
def messagebox(title, message):
    """
    Displays a message box if a GUI is available, otherwise prints to the console.
    It prioritizes Qt if a QApplication instance is running, then falls back
    to Tkinter, and finally to the console.
    """
    
    # First, try Qt. This is the most specific and desired case.
    try:
        # Go through the pyqtgraph proxy so the binding matches the one the GUI already loaded.
        # Importing raw PyQt5 here would either miss the running QApplication or pull a second
        # Qt binding into the process.
        from pyqtgraph.Qt import QtWidgets

    except Exception:
        # This means no Qt binding (or pyqtgraph) is installed. pyqtgraph raises a plain
        # Exception rather than an ImportError when it cannot find a binding, so catch broadly
        # here. We'll just fall through and try the next option.
        QtWidgets = None

    # Check if a QApplication instance already exists
    if (QtWidgets is not None) and QtWidgets.QApplication.instance():

        # If it exists, we can safely create and show a message box
        msg_box = QtWidgets.QMessageBox()
        msg_box.setWindowTitle(title)
        msg_box.setText(message)
        msg_box.exec()
        return # Success, so we exit the function

    # Second, check for a display and try Tkinter as a fallback
    if os.environ.get('DISPLAY'):
        try:
            # tkinter is part of the standard library
            import tkinter as tk
            from tkinter import messagebox
            
            # We need to create a temporary, hidden root window
            root = tk.Tk()
            root.withdraw() # Hide the main window
            messagebox.showinfo(title, message)
            root.destroy() # Clean up the root window
            return # Success
        except ImportError:
            # Should be rare, but if tkinter is missing
            pass
            
    # Ultimate fallback: if no GUI is available or works, print to console
    print(f"{title}: {message}")


GST_IMPORTED = False
try:
    import gi
    gi.require_version('Gst', '1.0')
    from gi.repository import Gst
    GST_IMPORTED = True
except:
    pass

# Import cython functions
import pyximport
pyximport.install(setup_args={'include_dirs': [np.get_include()]})
from RMS.Routines.DynamicFTPCompressionCy import FFMimickInterface


# ConstantsO
UWO_MAGICK_CAMO = 1144018537
UWO_MAGICK_EMCCD = 1141003881
UWO_MAGICK_ASGARD = 38037846

# Most headers of UWO PNG frame dumps read besides the 64 sampled frames to build the model of their
#   timestamps (see InputTypeImages.uwoTimeModel): each is a whole image read, so fewer than for vid files
MAX_DENSE_PNG_HEADERS = 128

# A .vid file which is still being written (live, see InputTypeUWOVid): a frame is read when its end is at least
#   this many frames below the size of the file (the recorder writes a frame in several writes, and the size seen
#   over a network file system can be ahead of the data)
LIVE_MARGIN_FRAMES = 1

# Reads of frames of a growing file whose header doesn't follow the frames before it (e.g. read while it was
#   written): the frames are dropped from the page cache and read again, up to this many times, this long apart (s)
LIVE_READ_TRIES = 5
LIVE_RETRY_WAIT = 0.2

# A timestamp further than this (s) from the model of the timestamps is not of a frame written whole (the seconds
#   field off by a whole second or two, which is corrected, and lost frames are well within it), unless the newest
#   frames are all off alike (a longer gap in the recording, see timeModelContradicted)
LIVE_TIME_TOLERANCE = 10.0

# Number of the last frames of a growing file which have to be off the model of the timestamps alike for a gap in the
#   recording (see timeModelContradicted)
LIVE_GAP_CHECK_FRAMES = 4


class LiveFrameError(IOError):
    """ A frame of a file which is still being written can't be read: it is not written yet, or its header doesn't
        follow the frames before it after repeated reads. """


# The readahead of a growing file (see LiveReadahead): frames read at once (16 frames of 512x512 px are 8 MB), and the
#   time between its looks at the size of the file once it has read all frames written so far, or while it holds as
#   many frames as it can (s)
LIVE_READAHEAD_FRAMES = 16
LIVE_READAHEAD_POLL = 0.25

# Most memory of the frames read ahead (bytes, 576 MB are a piece and a block of 512x512 px frames), whatever the size
#   of the frames
LIVE_READAHEAD_MAX_BYTES = 640*1024**2


def privateMemory(n_bytes):
    """ Memory of this process which the processes forked from it don't get (madvise MADV_DONTFORK where the system
        has it, otherwise as any memory).

    Arguments:
        n_bytes: [int] Size of the memory.

    Return:
        [mmap.mmap] The memory (anonymous, private), a bytearray where there are no such mappings.
    """

    # Systems without private anonymous mappings (e.g. Windows) get memory as usual
    if not (hasattr(mmap, 'MAP_PRIVATE') and hasattr(mmap, 'MAP_ANONYMOUS')):
        return bytearray(n_bytes)

    memory = mmap.mmap(-1, n_bytes, flags=(mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS))
    if hasattr(mmap, 'MADV_DONTFORK'):
        try:
            memory.madvise(mmap.MADV_DONTFORK)
        except OSError:
            log.debug('The memory of the readahead could not be kept from forked processes')

    return memory


class LiveReadahead(object):
    def __init__(self, path, seqlen, capacity, first_frame=0, margin_frames=LIVE_MARGIN_FRAMES, finished=False,
                 read_frames=LIVE_READAHEAD_FRAMES, poll=LIVE_READAHEAD_POLL):
        """ Reads the frames of a .vid file which is still being written ahead of its reader, in a background
            thread, into memory, so the reader takes them from there (see take) instead of waiting for the file
            (e.g. on the network file system of the recorder, where reading the frames of a piece takes seconds,
            which the thread spreads over the time the frames are written). The frames are read whole only (as the
            reader reads them, see InputTypeUWOVid.availableFrames), as they are written, at most capacity frames
            ahead of the last frame taken. They are not left in the page cache for the reader: a network file system
            drops the cached pages of a file which another machine changes when it sees the change.
            The thread opens the file itself, never writes to it, closes it when it stops (see stop, also when the
            reader is gone), and stops at the first error (logged once): the reader then reads all frames itself.

        Arguments:
            path: [str] Path to the .vid file.
            seqlen: [int] Size of one frame in bytes.
            capacity: [int] Most frames held.

        Keyword arguments:
            first_frame: [int] The first frame to read. 0 by default.
            margin_frames: [int] A frame is read when its end is at least this many frames below the size of the
                file (until the file is finished, see finish). LIVE_MARGIN_FRAMES by default.
            finished: [bool] The file is finished already (all its whole frames are read). False by default.
            read_frames: [int] Frames read at once. LIVE_READAHEAD_FRAMES by default.
            poll: [float] Time between the looks at the size of the file (s). LIVE_READAHEAD_POLL by default.
        """

        # The file, its frames, and how far ahead they are read (at most LIVE_READAHEAD_MAX_BYTES of frames)
        self.path = path
        self.seqlen = int(seqlen)
        self.capacity = max(min(int(capacity), LIVE_READAHEAD_MAX_BYTES//self.seqlen), 1)
        self.margin_frames = int(margin_frames)
        self.finished = bool(finished)
        self.read_frames = max(int(read_frames), 1)
        self.poll = poll

        # The frames held, in a ring (frame f in row f % capacity), from start to end, and the generation of the
        #   range, which changes when the reader jumps to other frames (a read of the thread for the range before
        #   is then dropped). The ring is in memory which processes forked from this one don't get (e.g. the
        #   workers of the star extraction): otherwise each would keep a copy of every page which the thread
        #   writes again after the fork
        self.memory = privateMemory(self.capacity*(self.seqlen//2)*2)
        self.ring = np.frombuffer(self.memory, dtype=np.uint16).reshape(self.capacity, self.seqlen//2)
        self.start = self.end = int(first_frame)
        self.generation = 0

        # The frames read by the thread and taken by the reader, and the error which stopped the thread
        self.frames_read = 0
        self.frames_taken = 0
        self.error = None

        # The thread, which stops when it is told to (or at its first error)
        self.stopped = False
        self.cond = threading.Condition()
        self.thread = threading.Thread(target=self.run, name='vid-readahead', daemon=True)
        self.thread.start()


    def writtenFrames(self):
        """ The frames written whole so far: those whose end is at least margin_frames below the size of the file
            (all whole frames once it is finished), as the reader counts them (see InputTypeUWOVid.availableFrames).
        """

        whole = os.stat(self.path).st_size//self.seqlen

        return whole if self.finished else whole - self.margin_frames


    def run(self):
        """ The thread: read the next frames into the ring as they are written, while there is room for them. """

        fd = None
        try:
            fd = os.open(self.path, os.O_RDONLY)
            while True:

                # The next frame to read and the room for frames, in this generation of the range
                with self.cond:
                    if self.stopped:
                        break
                    generation, frame = self.generation, self.end
                    room = self.start + self.capacity - self.end

                # As many frames as are written and fit, up to the end of the ring (the rest wraps to its beginning
                #   in the next read); none: wait for the file to grow or the reader to take frames
                n = min(self.read_frames, room, self.writtenFrames() - frame, self.capacity - frame%self.capacity)
                if n <= 0:
                    with self.cond:
                        if (not self.stopped) and (generation == self.generation):
                            self.cond.wait(self.poll)
                    continue

                # The frames are read straight into their rows, which the reader doesn't take from until they are
                #   in the range, and are kept if the range didn't jump meanwhile
                slot = frame%self.capacity
                n_read = readVidPart(fd, memoryview(self.ring[slot:slot + n]).cast('B'), frame*self.seqlen)
                n_read //= self.seqlen
                with self.cond:
                    if (generation == self.generation) and (frame == self.end):
                        self.end += n_read
                        self.frames_read += n_read

                # Fewer frames than the size promised (e.g. the file was cut): wait before reading again
                if n_read < n:
                    time.sleep(self.poll)

        except Exception as e:
            self.error = repr(e)
            log.warning('The readahead of {:s} stopped, its frames are read directly: {:s}'.format(
                os.path.basename(self.path), self.error))

        finally:
            if fd is not None:
                os.close(fd)

            # The frames are not needed any more
            with self.cond:
                self.stopped = True
                self.ring = None
                self.memory = None
                self.start = self.end


    def take(self, first_frame, out):
        """ Copy the frames held from first_frame on into out, as many as there are (consecutive). The frames before
            the end of out are not held any more, the thread reads on after them; a read elsewhere (before the frames
            held or after them) makes the thread jump there.

        Arguments:
            first_frame: [int] The first frame to take.
            out: [ndarray] Where the frames go, one frame of seqlen bytes per row (uint16).

        Return:
            [int] The number of frames copied into the first rows of out (0 if the first frame is not held).
        """

        first_frame = int(first_frame)
        with self.cond:
            n = 0
            if (self.ring is not None) and (self.start <= first_frame < self.end):

                # The frames, in at most two parts (the ring wraps around)
                n = min(len(out), self.end - first_frame)
                i = 0
                while i < n:
                    slot = (first_frame + i)%self.capacity
                    m = min(n - i, self.capacity - slot)
                    out[i:i + m] = self.ring[slot:slot + m]
                    i += m
                self.frames_taken += n

            # The frames after the read are held from now on: those held are kept, otherwise the thread jumps to
            #   them (a read of frames before the range doesn't change it)
            end = first_frame + len(out)
            if self.start <= end <= self.end:
                self.start = end
            elif end > self.end:
                self.start = self.end = end
                self.generation += 1
            self.cond.notify_all()

        return n


    def finish(self):
        """ The file is finished: all its whole frames are read. """

        self.finished = True


    def stop(self, timeout=None):
        """ Stop the thread (it closes the file and drops the frames held).

        Keyword arguments:
            timeout: [float] Longest wait for the thread to stop (s), e.g. while a read of a network file system
                hangs. None by default (it is not waited for).
        """

        with self.cond:
            self.stopped = True
            self.cond.notify_all()
        if timeout is not None:
            self.thread.join(timeout)


def getCacheID(first_frame, size):
    """ Get the frame chunk ID. """

    return "first:{:d},size:{:d}".format(int(first_frame), int(size))


def computeFramesToRead(read_nframes, total_frames, chunk_frames, first_frame):
    ### Compute the number of frames to read

    if read_nframes == -1:
        frames_to_read = total_frames

    else:

        # If the number of frames to read was not given, use the default value
        if read_nframes is None:
            frames_to_read = chunk_frames

        else:
            frames_to_read = read_nframes

        # Make sure not to try to read more frames than there's available
        if first_frame + frames_to_read > total_frames:
            frames_to_read = total_frames - first_frame

    return int(frames_to_read)


def estimateFPS(unix_times):
    """ Estimate the frame rate from the times of consecutive frames. The intervals far from the median
        interval (e.g. a dropped frame or a step of the clock at the beginning of a file) are left out, and the
        rate is the number of the other intervals divided by their duration. Unlike the median alone, this
        isn't biased by time stamps rounded to more than the frame interval (e.g. to 10 ms at 32 FPS).

    Arguments:
        unix_times: [list] Unix times (in seconds) of consecutive frames.

    Return:
        fps: [float] Frames per second. None if there are fewer than two frames or they span no time.
    """

    if len(unix_times) < 2:
        return None

    intervals = np.diff(np.asarray(unix_times, dtype=np.float64))
    median = np.median(intervals)
    if median > 0:
        kept = intervals[(intervals > 0.5*median) & (intervals < 1.5*median)]
        if len(kept) and (np.sum(kept) > 0):
            return len(kept)/np.sum(kept)

    # E.g. a time stamp repeated for pairs of frames: the rate from the whole span
    duration = unix_times[-1] - unix_times[0]
    if duration <= 0:
        return None

    return (len(unix_times) - 1)/duration


def validFFImageName(file_name):
    """ Check if the given file is an FF file which the FF image handle can open.

    Besides the FF formats which validFFName recognizes by the extension, this accepts the names of PNG
    pseudo-FF files (FF*.png), e.g. the in-memory placeholders which SkyFit2 adds with addMemoryFF for frames
    without an image. The PNG format is only accepted here, where it is asked for explicitly, so the directory
    scans of RMS never take a PNG image for an FF file.

    Arguments:
        file_name: [str] Name of the file.

    Return:
        [bool] True if the file is an FF file (FITS, bin or PNG).
    """

    return validFFName(file_name) or validFFName(file_name, fmt='png')


class InputType(object):

    # The times of the frames from a file with the time of every frame (FrameTimes.FrameTimeTable, see
    #   setFrameTimes), None when the input times its frames in its own way
    frame_time_table = None
    frame_times_source = None

    def __init__(self):
        """ Template class for all input types. """

        self.current_frame = 0
        self.total_frames = 1

        # Only used for image mode
        self.single_image_mode = False

    def nextChunk(self):
        pass

    def prevChunk(self):
        pass

    def loadChunk(self, first_frame=None, read_nframes=None):
        pass

    def name(self, beginning=False):
        pass

    def currentTime(self, dt_obj=False):
        pass

    def nextFrame(self):
        """ Increment the current frame. """

        self.current_frame = (self.current_frame + 1)%self.total_frames

    def prevFrame(self):
        """ Decrement the current frame. """

        self.current_frame = (self.current_frame - 1)%self.total_frames

    def setFrame(self, fr_num):
        """ Set the current frame.

        Arguments:
            fr_num: [float] Frame number to set.
        """

        self.current_frame = fr_num%self.total_frames

    def loadFrame(self, avepixel=False):
        pass

    def getSequenceNumber(self):
        """ Returns the frame sequence number for the current frame.

        Return:
            [int] Frame sequence number.
        """

        return self.current_frame

    def currentFrameTime(self, frame_no=None, dt_obj=False):
        pass

    def hasAccurateTime(self):
        """ Indicate whether this input exposes accurate per-frame timestamps (e.g. GPS-stamped frames).

        When True, currentFrameTime() returns the real time of each frame (not a fixed-fps assumption),
        and self.fps holds the fps measured from those timestamps.

        Return:
            [bool] False by default.
        """

        return False

    def frameTimeOffset(self):
        """ The correction added to the timestamps of the frames when they are read (s), frame_time_offset of the
            config, 0 without a config. It is applied where an input gets its times (the time of its beginning, or
            the timestamps of its frames), so the names of the frames and the times of everything measured on
            them follow.

        Return:
            [float] The correction (s).
        """

        return float(getattr(getattr(self, 'config', None), 'frame_time_offset', 0.0))

    def offsetDatetime(self, dt):
        """ A time of the input (datetime) corrected by frame_time_offset, None stays None. """

        if (dt is None) or (self.frameTimeOffset() == 0):
            return dt

        return dt + datetime.timedelta(seconds=self.frameTimeOffset())

    def offsetUnixTime(self, ts, tu):
        """ A time of the input as Unix seconds and microseconds, corrected by frame_time_offset (in integer
            microseconds, so the times stay exact).

        Arguments:
            ts: [int] Unix time, seconds.
            tu: [int] Microseconds.

        Return:
            (ts, tu): [tuple of int] The corrected time.
        """

        total = int(ts)*1000000 + int(tu) + int(round(self.frameTimeOffset()*1e6))

        return total//1000000, total%1000000

    def setFrameTimes(self, frame_times, source=None):
        """ Time the frames of the input from a file with the time of every frame (a JSON file, see
            RMS.Formats.FrameTimes) or from given times. A file which cannot be used is ignored with a warning, and
            the frames are timed as without it.

        Arguments:
            frame_times: [str or dict] Path to the JSON file, or the times of the frames as
                {frame index: datetime}.

        Keyword arguments:
            source: [str] Where the given times come from, for the messages. None by default.

        Return:
            [bool] True if the frames are timed from the file.
        """

        # A description of the source for the messages
        if source is None:
            source = "the given frame times" if isinstance(frame_times, dict) else str(frame_times)

        # Read the times
        try:
            if not isinstance(frame_times, dict):
                frame_times = loadFrameTimes(frame_times)

            table = FrameTimeTable(frame_times)

        except (IOError, OSError, ValueError) as e:
            log.warning("The frame times from {:s} cannot be used ({:s}), the frames are timed without them"\
                .format(source, str(e)))
            return False

        self.frame_time_table = table
        self.frame_times_source = source

        return True

    def tableFrameTime(self, frame_no):
        """ The time of a frame from the frame times (corrected by frame_time_offset), see setFrameTimes.

        Arguments:
            frame_no: [float] Frame index.

        Return:
            [datetime] The time of the frame.
        """

        return self.offsetDatetime(self.frame_time_table.time(frame_no))

    def chunkFrameCount(self, first_frame):
        """ The number of frames of the chunk which begins at the given frame (the chunk size, fewer at the end of
            the input), as loadChunk reads them.

        Arguments:
            first_frame: [int] The first frame of the chunk.

        Return:
            [int] The number of frames.
        """

        return computeFramesToRead(None, self.total_frames, self.chunk_frames, first_frame)

    def tableChunkTime(self, first_frame, n_frames, beginning=False):
        """ The time of a chunk of frames from the frame times (corrected by frame_time_offset): the mean time of
            its frames, or the time of its first frame.

        Arguments:
            first_frame: [int] The first frame of the chunk.
            n_frames: [int] The number of frames of the chunk.

        Keyword arguments:
            beginning: [bool] The time of the first frame instead of the mean time. False by default.

        Return:
            [datetime] The time of the chunk.
        """

        t_first = self.tableFrameTime(first_frame)
        if beginning or (n_frames <= 1):
            return t_first

        # The mean time of the frames of the chunk
        secs = [(self.tableFrameTime(first_frame + i) - t_first).total_seconds() for i in range(int(n_frames))]

        return t_first + datetime.timedelta(seconds=float(np.mean(secs)))

    def logFrameTimes(self, n_frames=None):
        """ Log where the times of the frames come from, how many frames have times and the gaps between the
            frames (once, when the input is opened).

        Keyword arguments:
            n_frames: [int] The number of frames of the input. self.total_frames by default.
        """

        if self.frame_time_table is None:
            return

        if n_frames is None:
            n_frames = self.total_frames

        table = self.frame_time_table

        # The frames of the input without times, and the times of frames the input does not have
        missing = table.missing(n_frames)
        extra = [i for i in table.frame_times if i >= n_frames]

        if missing:
            log.warning("{:d} of the {:d} frames have no time in {:s} (first: {:d}), they are timed between the "
                        "nearest frames with times".format(len(missing), n_frames, self.frame_times_source,
                                                            missing[0]))

        if extra:
            log.warning("{:s} has the times of {:d} frames beyond the {:d} frames of the input"\
                .format(self.frame_times_source, len(extra), n_frames))

        # The gaps between the frames (missing frames)
        gaps = table.gaps()
        gaps_str = ", ".join("{:.1f} s before frame {:d}".format(step, fr) for fr, step in gaps[:5])
        if len(gaps) > 5:
            gaps_str += ", ..."

        msg = "Frames timed from {:s}: {:d} of {:d} frames, beginning {:s}, median spacing {:.3f} s, {:d} gaps{:s}"\
            .format(self.frame_times_source, n_frames - len(missing), n_frames,
                    str(self.tableFrameTime(0)), table.spacing, len(gaps), (": " + gaps_str) if gaps else "")
        log.info(msg)
        print(msg)

    def getTargetDtype(self, first_frame_data=None):
        """ Determine the target dtype based on the target bit depth of the input images and the
            processing configuration.

        If binning with 'sum' method is used, the target dtype is forced to uint16 to prevent overflow.
        Otherwise, it depends on the input data's bit depth.
        """

        # Check if bit depth should be at least uint16 to handle potential overflow from sum binning
        if hasattr(self, 'config'):
            if self.config.detection_binning_factor > 1 and \
                self.config.detection_binning_method == 'sum':
                return np.uint16

        # Check the bit depth of input data
        if first_frame_data is not None:
            if first_frame_data.dtype == np.uint8:
                return np.uint8
            else:
                return np.uint16

        # Standard default is uint16 for robustness
        return np.uint16

class InputTypeFRFF(InputType):
    def __init__(self, dir_path, config, single_ff=False, use_fr_files=False, frame_times=None):
        """ Input file type handle for FF files.

        Arguments:
            dir_path: [str] Path to directory with FF files.
            config: [ConfigStruct object]

        Keyword arguments:
            single_ff: [bool] If True, a single FF file should be given as input, and not a directory with FF
                files. False by default.
            detection: [bool] Indicates that the input is used for detection. False by default. Has no effect
                for FF files.
            use_fr_files: [bool] Include FR files together with FF files. False by default, only used in SkyFit.
            frame_times: [str, list or ndarray] FT files of the capture (or the capture times read from them, see
                RMS.Formats.FrameTimes): the frames of an FF file are then the captured frames from the one at
                the time in its name on. None by default (the frames are timed from the name and the frame rate).

        """

        self.input_type = 'ff'

        self.dir_path = dir_path
        self.file_name = os.path.basename(self.dir_path)
        self.config = config

        # The time of an FF file is its name, which the results of its detections refer to (e.g. the FTPdetectinfo
        #   files), so it can't be corrected when the file is read: the timestamps of FF files are corrected when
        #   they are recorded (camera_latency)
        if self.frameTimeOffset() != 0:
            log.warning('frame_time_offset ({:.4f} s) is not applied to FF files, whose times are their names: '
                        'use camera_latency in the capture'.format(self.frameTimeOffset()))

        self.use_fr_files = use_fr_files

        self.__nrows = None
        self.__ncols = None

        self.single_ff = single_ff

        # This type of input should have the calstars file
        self.require_calstars = False

        # Don't byteswap the images
        self.byteswap = False

        if self.single_ff:
            log.debug('Using file: {}'.format(self.dir_path))
        else:
            if use_fr_files:
                log.debug('Using FF and/or FR files from: {}'.format(self.dir_path))
            else:
                log.debug('Using FF files from: {}'.format(self.dir_path))


        # List of FF and FR file names
        self.ff_list = []  
        self.current_ff_index = 0
        self.ff = None

        # Add the single FF file to the list
        if self.single_ff:
            self.dir_path, file_name = os.path.split(self.dir_path)
            self.ff_list.append(file_name)

        else:

            # Get a list of FF files in the folder
            for file_name in os.listdir(dir_path):
                if validFFName(file_name):
                    self.ff_list.append(file_name)

                # Add FR files to the list only if they are used
                if self.use_fr_files:
                    if validFRName(file_name):
                        self.ff_list.append(file_name)


        # Check that there are any FF files in the folder
        if not self.ff_list:
            messagebox(title='File list warning', message='No FF files in the selected folder!')

            sys.exit()

        # Sort the FF list
        self.ff_list = sorted(self.ff_list, key=lambda x: x[2:] + x[:2])

        self.current_frame_list = [None]*len(self.ff_list)  # each file has their own current frame
        self.line_list = [0]*len(self.ff_list)  # the line stored for each file (0 to self.line_numer[i])
        self.line_number = [1]*len(self.ff_list)  # number of lines for each file

        # Number for frames to read by default
        self.total_frames = 256

        # Total chunks (i.e. FF files)
        self.total_fr_chunks = len(self.ff_list)

        # Cahcne for whole FF files
        self.cache = {}

        # FF structures which only exist in memory, by file name (see addMemoryFF)
        self.memory_ffs = {}

        # Cache for individual frames
        self.cache_frames = {}

        # Load the first chunk for initing parameters
        self.loadChunk()

        self.fps = self.config.fps

        # The capture times of the frames from the FT files (Unix seconds), and the times of the frames of every FF
        #   file matched to them (see frame_time_table)
        self.capture_times = None
        self.ff_frame_tables = {}
        if frame_times is not None:
            self.setCaptureTimes(frame_times)

    def setCaptureTimes(self, frame_times):
        """ Time the frames of the FF files from the capture times in FT files: the frames of an FF file are the
            captured frames from the one at the time in its name on. FF files without matching capture times are
            timed from their name and the frame rate.

        Arguments:
            frame_times: [str, list or ndarray] FT files, folders or archives, or the capture times read from them.

        Return:
            [bool] True if the frames of at least one FF file are timed from the capture times.
        """

        # Only the capture times of FT files time the frames of FF files
        if not isCaptureTimesSource(frame_times):
            log.warning("The frames of FF files are timed only from FT files, {:s} is not used"\
                .format(str(frame_times)))
            return False

        # Read the capture times
        try:
            if isinstance(frame_times, np.ndarray):
                capture_times = frame_times
                self.frame_times_source = "the FT files"
            else:
                capture_times = readCaptureTimes(frame_times)
                self.frame_times_source = str(frame_times)

        except (IOError, OSError, ValueError) as e:
            log.warning("The FT files {:s} cannot be used ({:s}), the frames are timed from the names of the FF "
                        "files".format(str(frame_times), str(e)))
            return False

        self.capture_times = capture_times
        self.ff_frame_tables = {}

        # The FF files with matching capture times
        n_timed = sum(self.ffFrameTable(name) is not None for name in self.ff_list)

        msg = "Frames of {:d} of the {:d} FF files timed from {:s}".format(n_timed, len(self.ff_list),
                                                                           self.frame_times_source)
        log.info(msg)
        print(msg)

        return n_timed > 0

    def ffFrameTable(self, ff_name):
        """ The times of the frames of an FF file from the capture times (FrameTimes.FrameTimeTable), None
            without capture times at the time in its name.

        Arguments:
            ff_name: [str] Name of the FF (or FR) file.
        """

        capture_times = getattr(self, 'capture_times', None)
        if capture_times is None:
            return None

        # Match the capture times to the frames once per file
        if ff_name not in self.ff_frame_tables:
            try:
                frame_times = alignCaptureTimes(capture_times, filenameToDatetime(ff_name), self.total_frames)
                self.ff_frame_tables[ff_name] = FrameTimeTable(frame_times)

            except (ValueError, IndexError):
                self.ff_frame_tables[ff_name] = None

        return self.ff_frame_tables[ff_name]

    @property
    def frame_time_table(self):
        """ The times of the frames of the current FF file from the capture times, None without them. """

        return self.ffFrameTable(self.name())

    def tableFrameTime(self, frame_no):
        """ The time of a frame of the current FF file from the capture times. frame_time_offset is not applied, as
            to the names of the FF files (see __init__).
        """

        return self.frame_time_table.time(frame_no)

    @property
    def current_line(self):
        return self.line_list[self.current_ff_index]

    @current_line.setter
    def current_line(self, line):
        self.line_list[self.current_ff_index] = line

    @property
    def nrows(self):
        return self.__nrows

    @nrows.setter
    def nrows(self, nrows):
        self.__nrows = nrows
        for file in self.cache.keys():
            if self.cache[file] is not None:
                if self.cache[file].nrows is None:
                    self.cache[file].nrows = nrows

    @property
    def ncols(self):
        return self.__ncols

    @ncols.setter
    def ncols(self, ncols):
        self.__ncols = ncols
        for file in self.cache.keys():
            if self.cache[file].ncols is None:
                self.cache[file].ncols = ncols

    @property
    def beginning_datetime(self):
        return filenameToDatetime(self.name())

    def addMemoryFF(self, file_name, ff):
        """ Add an FF structure which only exists in memory (e.g. a placeholder for a frame without an image)
            to the end of the file list, so nothing has to be written to the data directory.

        Arguments:
            file_name: [str] FF file name the frame is known by (the time is taken from it).
            ff: [FFStruct] The FF structure.

        Return:
            index: [int] Index of the file in the file list.
        """

        # Handles unpickled from the state files of earlier versions do not have the attribute
        if not hasattr(self, 'memory_ffs'):
            self.memory_ffs = {}

        # Store the structure, and drop a cached copy of an earlier structure with the same name
        self.memory_ffs[file_name] = ff
        self.cache.pop(file_name, None)

        # Extend the per-file lists along with the file list
        if file_name not in self.ff_list:
            self.ff_list.append(file_name)
            self.current_frame_list.append(None)
            self.line_list.append(0)
            self.line_number.append(1)
            self.total_fr_chunks = len(self.ff_list)

        return self.ff_list.index(file_name)

    def _readFF(self, file_name):
        """ Read an FF file of the file list, from memory if it was added with addMemoryFF.

        Arguments:
            file_name: [str] FF file name.

        Return:
            ff: [FFStruct] The FF structure, None if it could not be read.
        """

        # A shallow copy is returned, as some readers replace the image arrays of the returned structure
        memory_ffs = getattr(self, 'memory_ffs', {})
        if file_name in memory_ffs:
            return copy.copy(memory_ffs[file_name])

        # Read the file from disk
        return readFF(self.dir_path, file_name)

    def nextChunk(self):
        """ Go to the next FF file. """

        self.current_ff_index = (self.current_ff_index + 1)%len(self.ff_list)

    def prevChunk(self):
        """ Go to the previous FF file. """

        self.current_ff_index = (self.current_ff_index - 1)%len(self.ff_list)


    def loadChunk(self, first_frame=None, read_nframes=None):
        """ Load the frame chunk file.

        Keyword arguments:
            first_frame: [int] First frame to read.
            read_nframes: [int] Number of frames to read. If not given (None), self.chunk_frames frames will be
                read. If -1, all frames will be read in.
        """

        # Load pure FF or FR files
        if (first_frame is None) and (read_nframes is None):
            
            # Find which file read
            file_name = self.name()

            # Save and load file from cache
            if file_name in self.cache:
                ff = self.cache[file_name]

            elif validFFImageName(file_name):
                
                # Load the FF file from disk (or from memory, see addMemoryFF)
                ff = self._readFF(file_name)

                # Put the FF into separate cache
                self.cache[file_name] = ff

            else:
                # Load the FR files from disk
                ff = readFR(self.dir_path, file_name)
                ff.nrows = self.nrows
                ff.ncols = self.ncols
                self.cache[file_name] = ff

                self.line_number[self.current_ff_index] = ff.lines

            # when calling loadChunk on an image never called before, set the current frame to the start
            # if it's an FR file, otherwise set it to 0
            if self.current_frame is None:
                if validFFImageName(file_name):
                    self.current_frame = 0
                else:
                    self.current_frame = ff.t[self.current_line][0]


        # If it contains at least one FF file
        elif any([validFFImageName(ff_file) for ff_file in self.ff_list]):

            if first_frame == -1:
                first_frame = 0

            total_ff_frames = len([x for x in self.ff_list if validFFImageName(x)])*256
            frames_to_read = computeFramesToRead(read_nframes, total_ff_frames, 256, first_frame)
            ffs_to_read = self.ff_list[first_frame//256:(first_frame + frames_to_read)//256 + 1]

            # If there is only one FF to read, reconstruct given frames
            if len(ffs_to_read) == 1:
                file_name = ffs_to_read[0]

                # Compute the range of frames to read
                min_frame = first_frame%256
                max_frame = (first_frame + frames_to_read)%256

                # Read the FF file
                ff = self._readFF(file_name)

                # Select the frames
                ff.maxpixel = selectFFFrames(ff.maxpixel, ff, min_frame, max_frame)

            # If there are more FFs to read, make a fake FF
            else:

                # Init an empty FF structure
                # For multiple FFs, determine the dtype from the first reconstructed FF
                ref_ff = self._readFF(ffs_to_read[0])
                target_dtype = self.getTargetDtype(ref_ff.maxpixel)
                
                ff = FFMimickInterface(self.nrows, self.ncols, target_dtype, res_size=self.config.background_reservoir_size,
            median_threads=self.config.median_threads)

                # Store maxpixel selections, avepixels, stdpixels
                maxpixel_list = []
                avepixel_list = []
                stdpixel_list = []

                # Read the FF files that have to read and reconstruct the frames
                for i, file_name in enumerate(ffs_to_read):
                    # Compute the range of frames to read
                    min_frame = 0
                    max_frame = 255

                    if i == 0:
                        min_frame = first_frame%256

                    elif i == len(ffs_to_read) - 1:
                        max_frame = (first_frame + frames_to_read)%256

                    # Read the FF file
                    ff_temp = self._readFF(file_name)

                    # Reconstruct the maxpixel in the given frame range
                    maxpixel = selectFFFrames(ff_temp.maxpixel, ff_temp, min_frame, max_frame)

                    # Reconstruct the avepixel in the given frame range
                    avepixel = selectFFFrames(ff_temp.avepixel, ff_temp, min_frame, max_frame)

                    # Store the computed frames
                    maxpixel_list.append(maxpixel)
                    avepixel_list.append(avepixel)
                    stdpixel_list.append(ff_temp.stdpixel)

                # Immediately extract the appropriate frames
                if len(maxpixel_list) == 1:

                    ff.maxpixel = maxpixel_list[0]
                    ff.avepixel = avepixel_list[0]
                    ff.stdpixel = stdpixel_list[0]

                # Otherwise, compute the combined FF
                else:
                    maxpixel_list = np.array(maxpixel_list)
                    avepixel_list = np.array(avepixel_list)
                    stdpixel_list = np.array(stdpixel_list)

                    ff.maxpixel = np.max(maxpixel_list, axis=0)

                    # The maximum of the avepixel is taken because only the frame range of avepixel is taken
                    ff.avepixel = np.max(avepixel_list, axis=0)

                    ff.stdpixel = np.max(stdpixel_list, axis=0)

        # If there are only FR files
        else:  

            if first_frame == -1:
                first_frame = 0


            # Load the given FR file
            ff = readFR(self.dir_path, self.ff_list[self.current_ff_index]) 
            ff.nrows = self.nrows
            ff.ncols = self.ncols

            self.line_number[self.current_ff_index] = ff.lines

            fr_files = [ff]
            fr_file_frames = [fr.frameNum for fr in fr_files]  # number of frames in each fr file
            total_frames = sum(sum(x) for x in fr_file_frames)
            frames_to_read = computeFramesToRead(read_nframes, total_frames, 256, first_frame)

            frame_list = []
            img_count = np.full((self.ncols, self.nrows), -1, dtype=np.float64)
            stop = False

            # Go through every line in every FR file
            for fr, line_list in enumerate(fr_file_frames):
                for line, frame_count_line in enumerate(line_list):
                    # don't do anything until you get to the first frame
                    if first_frame > 0:
                        first_frame -= frame_count_line

                    if first_frame <= 0 < frames_to_read:
                        min_frame = (frame_count_line - abs(first_frame))%frame_count_line
                        max_frame = min(frame_count_line, min_frame + frames_to_read)

                        # Create a fake FF using FR frames
                        for i in range(min_frame, max_frame + 1):

                            # Init an empty image
                            img = np.zeros((self.ncols, self.nrows), float)

                            # Compute indices on the image where the FR file will be pasted
                            x_img = np.arange(int(fr_files[fr].xc[line][i] - fr_files[fr].size[line][i]//2),
                                              int(fr_files[fr].xc[line][i] + fr_files[fr].size[line][i]//2))
                            y_img = np.arange(int(fr_files[fr].yc[line][i] - fr_files[fr].size[line][i]//2),
                                              int(fr_files[fr].yc[line][i] + fr_files[fr].size[line][i]//2))
                            X_img, Y_img = np.meshgrid(x_img, y_img)

                            # Compute FR frame coordinates
                            y_frame = np.arange(len(y_img))
                            x_frame = np.arange(len(x_img))
                            Y_frame, X_frame = np.meshgrid(y_frame, x_frame)

                            # Paste frame onto the image
                            img[X_img, Y_img] = fr_files[fr].frames[line][i][Y_frame, X_frame]
                            img_count[X_img, Y_img] += 1

                            frame_list.append(img)

                        first_frame = 0
                        frames_to_read -= frame_count_line

                    if frames_to_read <= 0:
                        stop = True
                        break
                if stop:
                    break

            frame_list = np.array(frame_list)

            # calculate maxpixel
            ff.maxpixel = np.swapaxes(np.max(frame_list, axis=0), 0, 1).astype(np.uint8)

            # calculate avepixel
            img_count[img_count <= 0] = 1
            img = np.sum(frame_list, axis=0)
            ff.avepixel = np.swapaxes(img/img_count, 0, 1).astype(np.uint8)

            ff.stdpixel = np.zeros_like(ff.avepixel)

        
        self.ff = ff

        # Set the fixed dtype of uint8 to the FF
        if self.ff is not None:
            self.ff.dtype = np.uint8
                
        # Store the loaded file to cache for faster loading (always just have a cache of 1)
        self.cache = {}
        self.cache[file_name] = self.ff

        return ff
    

    def setCurrentFF(self, ff_name):
        """ Set the current FF file. """

        if ff_name in self.ff_list:
            self.current_ff_index = self.ff_list.index(ff_name)

            # Load the chunk
            self.loadChunk()

    @property
    def current_ff_file(self):
        return self.name()

    @property
    def current_frame(self):
        return self.current_frame_list[self.current_ff_index]

    @current_frame.setter
    def current_frame(self, frame):
        self.current_frame_list[self.current_ff_index] = frame

    def name(self, beginning=None):
        """ Return the name of the FF file. """

        return self.ff_list[self.current_ff_index]

    def currentTime(self, dt_obj=False, beginning=False):
        """ Return the middle time of the current image. 
        
        Keyword arguments:
            dt_obj: [bool] If True, a datetime object will be returned instead of a tuple.
            beginning: [bool] If True, the beginning time of the file will be returned instead of the middle
                time of the chunk.
        """

        # With the capture times of the frames, the time of the first frame or of the middle of the file (at half
        #   of its frames, as getMiddleTimeFF)
        if self.frame_time_table is not None:

            dt = self.tableFrameTime(0 if beginning else self.total_frames/2)

            if dt_obj:
                return dt
            else:
                return dt.year, dt.month, dt.day, dt.hour, dt.minute, dt.second, dt.microsecond/1000

        # Get the datetime of the beginning of the FF file
        if beginning:

            dt = filenameToDatetime(self.name())

            if dt_obj:
                return dt
            else:
                return dt.year, dt.month, dt.day, dt.hour, dt.minute, dt.second, dt.microsecond

        # Get the middle time of the FF file
        else:

            if dt_obj:

                return datetime.datetime(*getMiddleTimeFF(self.name(), self.fps, ret_milliseconds=False))

            else:
                return getMiddleTimeFF(self.name(), self.fps, ret_milliseconds=True)

    def nextLine(self):
        self.current_line = (self.current_line + 1)%self.line_number[self.current_ff_index]

    def prevLine(self):
        self.current_line = (self.current_line - 1)%self.line_number[self.current_ff_index]

    def nextFrame(self):
        self.current_frame = self.current_frame + 1

        # Increment FR line index
        if self.current_frame >= self.total_frames:
            self.nextLine()

        self.current_frame %= self.total_frames

    def prevFrame(self):
        self.current_frame = self.current_frame - 1

        # Decrement FR line index
        if self.current_frame < 0:
            self.prevLine()

        self.current_frame %= self.total_frames

    def setFrame(self, fr_num):

        # Increment/decrement line number in the FR file
        if fr_num > self.total_frames:
            self.nextLine()
        elif fr_num < 0:
            self.prevLine()

        self.current_frame = fr_num%self.total_frames

    def loadFrame(self, avepixel=False):
        """ Load the current frame. """

        # Find which file read
        file_name = self.name()

        # Save and load file from cache
        if file_name in self.cache:
            ff_frame = self.cache[file_name]

        elif validFFImageName(file_name):

            # Load the FF file from disk (or from memory, see addMemoryFF)
            ff_frame = self._readFF(file_name)

            # Put the FF into separate cache
            self.cache[file_name] = ff_frame

        # Read the FR file from disk
        else:
            ff_frame = readFR(self.dir_path, file_name)
            ff_frame.nrows = self.nrows
            ff_frame.ncols = self.ncols
            self.cache[file_name] = ff_frame

            # If there is a corresponding FF file in the folder, reconstruct the frame from it



        if self.current_frame is None:
            if validFFImageName(file_name):
                self.current_frame = 0
            else:
                self.current_frame = ff_frame.t[self.current_line][0]


        # Get frame from file
        if validFFImageName(file_name):
            
            # Reconstruct the frame from an FF file
            frame = reconstructFrameFF(ff_frame, self.current_frame%self.total_frames, \
                                       avepixel=avepixel)
        else:

            # For FR files

            # If there is no underlying FF file, make a blank background
            if self.nrows is None or self.nrows is None:
                
                # Get the maximum extent of the meteor frames
                y_size = max(
                    max(np.array(ff_frame.yc[i]) + np.array(ff_frame.size[i])//2) for i in range(ff_frame.lines))
                x_size = max(
                    max(np.array(ff_frame.xc[i]) + np.array(ff_frame.size[i])//2) for i in range(ff_frame.lines))

                # Make the image square
                img_size = max(y_size, x_size)

                frame = np.zeros((img_size, img_size), np.uint8)
            else:
                frame = np.zeros((self.nrows, self.ncols), np.uint8)

            # Compute the index of the frame in the FR bin structure
            frame_indx = int(self.current_frame) - ff_frame.t[self.current_line][0]

            # Reconstruct the frame if it is within the bounds
            if (frame_indx < ff_frame.frameNum[self.current_line]) and (frame_indx >= 0):

                # Get the center position of the detection on the current frame
                yc = ff_frame.yc[self.current_line][frame_indx]
                xc = ff_frame.xc[self.current_line][frame_indx]

                # Get the size of the window
                size = ff_frame.size[self.current_line][frame_indx]

                # Paste the frames onto the big image
                y_img = np.arange(int(yc - size//2), int(yc + size//2))
                x_img = np.arange(int(xc - size//2), int(xc + size//2))

                Y_img, X_img = np.meshgrid(y_img, x_img)


                y_frame = np.arange(len(y_img))
                x_frame = np.arange(len(x_img))

                Y_frame, X_frame = np.meshgrid(y_frame, x_frame)

                frame[Y_img, X_img] = ff_frame.frames[self.current_line][frame_indx][Y_frame, X_frame]

        return frame



    def currentFrameTime(self, frame_no=None, dt_obj=False):
        """ Return the time of the frame. """

        if frame_no is None:
            frame_no = self.current_frame

        # The time of the frame from the capture times, or from the name of the file and the frame rate
        if self.frame_time_table is not None:
            dt = self.tableFrameTime(frame_no)

        else:

            # Compute the datetime of the current frame
            dt = self.beginning_datetime + datetime.timedelta(seconds=frame_no/self.fps)

        if dt_obj:
            return dt

        else:
            return (dt.year, dt.month, dt.day, dt.hour, dt.minute, dt.second, dt.microsecond/1000)


class InputTypeVideo(InputType):
    def __init__(self, dir_path, config, beginning_time=None, detection=False, preload_video=False, 
                 flipud=False, chunk_frames=None, frame_times=None):
        """ Input file type handle for video files.
        
        Arguments:
            dir_path: [str] Path to the video file.
            config: [ConfigStruct object]

        Keyword arguments:
            beginning_time: [datetime] datetime of the beginning of the video. Optional, None by default.
            detection: [bool] Indicates that the input is used for detection. False by default. This will
                control whether the binning is applied or not.
            preload_video: [bool] If True, the whole video will be loaded into memory. False by default.
                Only use for small videos due to memory constraints.
            flipud: [bool] If True, the video frames will be flipped upside down. False by default.
            chunk_frames: [int] Number of frames to be used for averaging and maxpixels. 256 by default.
            frame_times: [str, list, ndarray or dict] The time of every frame (see RMS.Formats.FrameTimes): a
                JSON file, FT files of the capture (or the capture times read from them) for a video of the
                capture, or {frame index: datetime}. None by default, then the frametimes file next to a timelapse
                is used.
        """

        self.input_type = 'video'

        # Separate dir path and file name
        self.file_path = dir_path
        self.dir_path, self.file_name = os.path.split(dir_path)

        self.config = config

        self.preload_video = preload_video

        self.flipud = flipud

        # Set the number of frames to be used for averaging and maxpixels
        if chunk_frames is None:
            chunk_frames = 256
        self.chunk_frames = chunk_frames


        self.ff = None

        # This type of input probably won't have any calstars files
        self.require_calstars = False

        # Don't byteswap the images
        self.byteswap = False

        # Remove the file extension
        file_name_noext = ".".join(self.file_name.split('.')[:-1])

        # A timelapse of the saved frames has the time of its first frame (whole seconds) in its name, and the
        #   times of its frames in the frametimes file next to it
        timelapse_name = parseTimelapseName(self.file_name)
        json_path = findFrameTimesFile(self.file_path)
        self.timelapse = (timelapse_name is not None) or (json_path is not None)

        # The times of the frames: the given file, or the frametimes file next to a timelapse. FT files time the
        #   frames of a video of the capture, not of a timelapse (its frames are seconds apart)
        if frame_times is None:
            frame_times = json_path

        elif self.timelapse and isCaptureTimesSource(frame_times):
            log.warning("FT files time the frames of the videos of the capture, not of a timelapse: they are not "
                        "used for {:s}".format(self.file_name))
            frame_times = json_path

        if beginning_time is None:

            time_formats_to_try = ["%Y%m%d_%H%M%S.%f", "%Y%m%d_%H%M%S", "%Y%m%d-%H%M%S.%f", "%Y%m%d-%H%M%S"]
            self.beginning_datetime = None

            for fmt in time_formats_to_try:
                try:
                    self.beginning_datetime = datetime.datetime.strptime(file_name_noext, fmt)
                    break
                except ValueError:
                    pass

            # If no formats matched, try the RMS video file format, e.g. CAWE01_20240611_020430_954145_video.mkv
            if self.beginning_datetime is None:
                
                try:
                    fn_data = file_name_noext.split('_')
                    fn_timestamp = fn_data[1] + '_' + fn_data[2] + '_' + fn_data[3]
                    self.beginning_datetime = datetime.datetime.strptime(fn_timestamp, "%Y%m%d_%H%M%S_%f")

                # Not the name of a video of the capture either
                except (ValueError, IndexError):
                    self.beginning_datetime = None

            # A timelapse begins at the time of its first frame in its name
            if (self.beginning_datetime is None) and (timelapse_name is not None):
                self.beginning_datetime = timelapse_name[1]

            # Without a beginning, the frames can only be timed from a file of frame times
            if (self.beginning_datetime is None) and (frame_times is None):
                self.exitWithoutBeginning()

        else:
            self.beginning_datetime = beginning_time

        self.detection = detection

        print('Using video file:', self.file_path)


        # If gstreamer is available and the media backend is set to gst, use it
        if GST_IMPORTED and (self.config.media_backend == 'gst'):

            try:
                self.cap = GstVideoFile(self.file_path, decoder=self.config.gst_decoder,
                                            video_format="BGR")
            except Exception as e:
                log.info("Error initializing GStreamer, switching to OpenCV. Error: {}".format(e))
                self.cap = cv2.VideoCapture(self.file_path)

        else:

            # Open the video file
            self.cap = cv2.VideoCapture(self.file_path)

        self.current_frame_chunk = 0

        # Prop values: https://stackoverflow.com/questions/11420748/setting-camera-parameters-in-opencv-python

        # Get the FPS
        self.fps = self.cap.get(5)

        # Get the total time number of video frames in the file
        self.total_frames = int(self.cap.get(7))

        # Get the image size
        self.nrows = int(self.cap.get(4))
        self.ncols = int(self.cap.get(3))

        # Apply the binning if the detection is used
        if self.detection:
            self.nrows = self.nrows//self.config.detection_binning_factor
            self.ncols = self.ncols//self.config.detection_binning_factor

        print('FPS from video:', self.fps)
        print('Total frames:', self.total_frames)

        # Time the frames from the file of frame times, or from their timestamps snapped to the FT files of the
        #   capture
        if frame_times is not None:
            if isCaptureTimesSource(frame_times):
                self.setCaptureTimes(frame_times)
            else:
                self.setFrameTimes(frame_times)

        # A timelapse without the times of its frames (see below)
        self.timelapse_without_times = False

        if self.frame_time_table is not None:

            # The beginning is the time of the first frame, and the frame rate the median rate of the frames
            self.beginning_datetime = self.frameTimesBeginning(beginning_time)
            self.fps = 1.0/self.frame_time_table.spacing

        # Without a beginning, the frames cannot be timed
        elif self.beginning_datetime is None:
            self.exitWithoutBeginning()

        # A timelapse without the times of its frames: the frames are spaced by the interval of the saved frames
        #   (the frame rate of the video is its playback rate), which is wrong after the frames which were not
        #   saved (see timelapseWithoutTimesMessage)
        elif self.timelapse:
            self.fps = 1.0/self.config.frame_save_aligned_interval
            self.timelapse_without_times = True
            log.warning(self.timelapseWithoutTimesMessage())

        # The timestamps of the frames corrected by frame_time_offset (the frames are timed from the beginning)
        self.beginning_datetime = self.offsetDatetime(self.beginning_datetime)

        # Log where the times of the frames come from
        self.logFrameTimes()

        # Compute the number of frame chunks
        self.total_fr_chunks = self.total_frames//self.chunk_frames
        if self.total_fr_chunks == 0:
            self.total_fr_chunks = 1

        self.current_fr_chunk_size = self.chunk_frames

        self.current_frame = 0

        self.cache = OrderedDict()
        self.cache_size = 16 if self.preload_video else 1

        # List for storing the video frames if needed
        self.video_frames = []

        # Preload the video into memory if needed
        if self.preload_video:
            
            print()
            print("Loading the full video into memory...")

            memory_size_mb = self.nrows*self.ncols*self.total_frames/1024/1024
            print("Memory needed: {:.2f} MB".format(memory_size_mb))

            self.video_frames = self.loadFullVideo()

            # Update total_frames to the actual number of frames loaded, as CAP_PROP_FRAME_COUNT
            # can over-report for some codecs/containers
            if len(self.video_frames) != self.total_frames:
                print("Warning: Video reported {:d} frames but only {:d} were readable.".format(
                    self.total_frames, len(self.video_frames)))
                self.total_frames = len(self.video_frames)

                # Recompute the number of frame chunks
                self.total_fr_chunks = self.total_frames//self.chunk_frames
                if self.total_fr_chunks == 0:
                    self.total_fr_chunks = 1

        # Load the initial chunk
        self.loadChunk()

    def setCaptureTimes(self, frame_times):
        """ Time the frames of a video of the capture from their own timestamps (the time in the name of the video
            plus the presentation time of the frame), snapped to the capture times of the FT files within half a
            frame. The FT files hold the frames the capture processed, which can be fewer than the frames saved in
            the video, so the frames are not matched by their order. A frame without an FT entry keeps its own time.

        Arguments:
            frame_times: [str, list or ndarray] FT files, folders or archives, or the capture times read from them.

        Return:
            [bool] True if the frames are timed from their timestamps.
        """

        # The time of the first frame from the name of the video (without frame_time_offset)
        if self.beginning_datetime is None:
            log.warning("The FT files are not used for {:s}: the time of its first frame is not known"\
                .format(self.file_name))
            return False

        # The capture times, and the times of the frames from their timestamps
        try:
            capture_times = frame_times if isinstance(frame_times, np.ndarray) else readCaptureTimes(frame_times)
            frame_secs = datetime2UnixTime(self.beginning_datetime) + readVideoTimestamps(self.file_path)

        except (IOError, OSError, ValueError) as e:
            log.warning("The FT files are not used for {:s} ({:s}), the frames are timed from the beginning and "
                        "the frame rate".format(self.file_name, str(e)))
            return False

        # Snap the frames to the capture times
        snapped, matched = snapCaptureTimes(frame_secs, capture_times)
        if not np.any(matched):
            log.warning("No frame of {:s} has a capture time in the FT files, the frames are timed from their "
                        "timestamps".format(self.file_name))

        # The number of frames is the number of timestamps (the number from the video file is an estimate)
        self.total_frames = len(snapped)

        source = "the timestamps of the frames snapped to the FT files ({:d} of {:d} frames snapped, median "\
            "shift {:.4f} s)".format(int(np.sum(matched)), len(snapped),
                                     float(np.median((snapped - frame_secs)[matched])) if np.any(matched) else 0.0)

        return self.setFrameTimes({k: UTCFromTimestamp.utcfromtimestamp(float(t)) for k, t in enumerate(snapped)},
                                  source=source)

    def exitWithoutBeginning(self):
        """ Tell the user that the time of the beginning cannot be read, and exit. """

        messagebox(title="Input error", \
        message="The time of the beginning cannot be read from the file name! Either change the name of the file to be in the YYYYMMDD_hhmmss format, or specify the beginning time using command line options.")

        sys.exit()

    def frameTimesBeginning(self, beginning_time=None):
        """ The beginning of a video with frame times: the time of its first frame (without frame_time_offset).
            A beginning time given by the user is not used, the frames are timed from the frame times.

        Keyword arguments:
            beginning_time: [datetime] The beginning time given by the user. None by default.

        Return:
            [datetime] The time of the first frame.
        """

        beginning = self.frame_time_table.time(0)

        # Tell the user that the given beginning time is not used when it is not the time of the first frame
        if (beginning_time is not None) and (abs((beginning_time - beginning).total_seconds()) > 0.5):
            log.warning("The given beginning time {:s} is not used: the frames of {:s} are timed from {:s}, which "
                        "begins at {:s}".format(str(beginning_time), self.file_name, self.frame_times_source,
                                                str(beginning)))

        return beginning

    def timelapseWithoutTimesMessage(self):
        """ The warning for a timelapse without the times of its frames, which is timed every
            frame_save_aligned_interval from the time in its name.
        """

        return ("The timelapse {:s} has no usable frame times file next to it ({:s}). Its frames are timed every "
                "{:.1f} s from {:s}, the time in its name.\n\n"
                "Frames which were not saved (e.g. when the capture was interrupted) are missing from the video, "
                "and every frame after them is then timed too early, by a multiple of {:.1f} s. The time printed "
                "on each frame is the real time of the frame and can be used to check.\n\n"
                "To time every frame correctly, keep the *_frametimes.json file next to the video, or give it "
                "with --frametimes.").format(self.file_name, os.path.basename(frameTimesPaths(self.file_path)[0]),
                                             self.config.frame_save_aligned_interval, str(self.beginning_datetime),
                                             self.config.frame_save_aligned_interval)

    def nextChunk(self):
        """ Go to the next frame chunk. """

        self.current_frame_chunk += 1
        self.current_frame_chunk = self.current_frame_chunk%self.total_fr_chunks

        # Update the current frame
        self.current_frame = self.current_frame_chunk*self.chunk_frames

    def prevChunk(self):
        """ Go to the previous frame chunk. """

        self.current_frame_chunk -= 1
        self.current_frame_chunk = self.current_frame_chunk%self.total_fr_chunks

        # Update the current frame
        self.current_frame = self.current_frame_chunk*self.chunk_frames

    def loadChunk(self, first_frame=None, read_nframes=None):
        """ Load the frame chunk file. 
    
        Keyword arguments:
            first_frame: [int] First frame to read.
            read_nframes: [int] Number of frames to read. If not given (None), self.chunk_frames frames will be
                read. If -1, all frames will be read in.
        """

        # If all frames should be taken, set the frame to 0
        if read_nframes == -1:

            first_frame = 0

            self.cap.set(1, 0)

        # Otherwise, set it to the appropriate chunk
        else:

            # Compute the first frame if it wasn't given
            if first_frame is None:
                first_frame = self.current_frame_chunk*self.chunk_frames

            # Make sure the first frame is within the limits
            first_frame = first_frame%self.total_frames

        if not self.preload_video:
            
            # Set the first frame location
            self.cap.set(1, first_frame)

        # Compute the number of frames to read
        frames_to_read = computeFramesToRead(read_nframes, self.total_frames, self.chunk_frames, first_frame)

        # Get the cache ID
        cache_id = getCacheID(first_frame, frames_to_read)

        # Check if this chunk has been cached
        if cache_id in self.cache:
            frame, self.current_fr_chunk_size = self.cache.pop(cache_id)
            self.cache[cache_id] = [frame, self.current_fr_chunk_size]
            self.ff = frame
            return frame

        # Determine target dtype (assume uint8 if not yet initialized, then update)
        target_dtype = self.getTargetDtype()

        # Init making the FF structure
        ff_struct_fake = FFMimickInterface(self.nrows, self.ncols, target_dtype, res_size=self.config.background_reservoir_size,
            median_threads=self.config.median_threads)

        # If there are no frames to read, return an empty array
        if frames_to_read == 0 or frames_to_read == -1:
            print('There are no frames to read!')
            return ff_struct_fake

        print('Frames to read: ' + str(frames_to_read), end='')

        # Load the chunk of frames
        # Load the chunk of frames
        for i in range(frames_to_read):

            # Read a preloaded frame
            if self.preload_video:
                frame = self.video_frames[first_frame + i]

            else:
                # Read the frame
                frame = self.loadVideoFrame()

                # If the end of the video files was reached, stop the loop
                if frame is None:
                    break

            # Add frame for FF processing
            ff_struct_fake.addFrame(frame.astype(np.uint16))

            # Update the target dtype of the FF struct based on the first frame if needed
            if i == 0:
                ff_struct_fake.dtype = self.getTargetDtype(frame)

        
        # Print the total number of read frames in the same line
        print(' - loaded: {:d}'.format(ff_struct_fake.nframes), flush=True)

        # If no frames have been read, return an empty structure
        if ff_struct_fake.nframes == 0:
            return ff_struct_fake

        self.current_fr_chunk_size = i + 1

        # Finish making the fake FF file
        ff_struct_fake.finish()

        # Store the FF struct to cache to avoid recomputing repeated overlapping video windows.
        self.cache[cache_id] = [ff_struct_fake, self.current_fr_chunk_size]
        while len(self.cache) > self.cache_size:
            self.cache.popitem(last=False)

        # Set the computed chunk as the current FF
        self.ff = ff_struct_fake

        return ff_struct_fake

    def name(self, beginning=False):
        """ Return the name of the chunk, which is just the time of the middle of the current frame chunk. 
            Alternatively, the beginning of the whole file can be returned.

        Keyword arguments:
            beginning: [bool] If True, the beginning time of the file will be returned instead of the middle
                time of the chunk.
        """

        if beginning:
            return str(self.beginning_datetime)
        else:
            return str(self.currentTime(dt_obj=True))

    def currentTime(self, dt_obj=False, beginning=False):
        """ Return the mean time of the current image. 
        
        Keyword arguments:
            dt_obj: [bool] If True, a datetime object will be returned instead of a tuple.
            beginning: [bool] If True, the beginning time of the file will be returned instead of the middle
                time of the chunk.
        """

        # With the times of the frames, the mean time of the frames of the chunk (or the time of its first frame)
        if self.frame_time_table is not None:
            first_frame = self.current_frame_chunk*self.chunk_frames
            dt = self.tableChunkTime(first_frame, self.chunkFrameCount(first_frame), beginning=beginning)

        else:

            if beginning:
                middle_frame = 0
            else:
                middle_frame = self.current_fr_chunk_size/2

            # Compute number of seconds since the beginning of the video file to the mean time of the frame chunk
            seconds_since_beginning = (self.current_frame_chunk*self.chunk_frames + middle_frame)/self.fps

            # Compute the absolute time
            dt = self.beginning_datetime + datetime.timedelta(seconds=seconds_since_beginning)

        if dt_obj:
            return dt

        else:
            return dt.year, dt.month, dt.day, dt.hour, dt.minute, dt.second, dt.microsecond/1000
        
    def loadVideoFrame(self):
        """ Load the next video frame in line. """

        # Read the frame
        ret, frame = self.cap.read()

        if frame is None:
            return None

        # Convert frame to grayscale
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Flip the frame if needed
        if self.flipud:
            frame = np.flipud(frame)

        # Bin the frame
        if self.detection and (self.config.detection_binning_factor > 1):
            frame = Image.binImage(frame, self.config.detection_binning_factor,
                                   self.config.detection_binning_method)
            
        return frame


    def loadFrame(self, avepixel=False):
        """ Load the current frame. """

        # If the video was preloaded, return the frame from the list
        if self.preload_video:
            return self.video_frames[self.current_frame]
        
        else:

            # Set the frame location
            self.cap.set(1, self.current_frame)

            return self.loadVideoFrame()

    def currentFrameTime(self, frame_no=None, dt_obj=False):
        """ Return the time of the frame. """

        if frame_no is None:
            frame_no = self.current_frame

        # The time of the frame from the times of the frames, or from the beginning and the frame rate
        if self.frame_time_table is not None:
            dt = self.tableFrameTime(frame_no)

        else:

            # Compute the datetime of the current frame
            dt = self.beginning_datetime + datetime.timedelta(seconds=frame_no/self.fps)

        if dt_obj:
            return dt

        else:
            return dt.year, dt.month, dt.day, dt.hour, dt.minute, dt.second, dt.microsecond/1000
        
    def loadFullVideo(self):
        """ Load the full video in memory. """

        # Set the frame location
        self.cap.set(1, 0)

        video_frames = []

        for i in range(self.total_frames):

            if (i%100 == 0) or (i == self.total_frames - 1):
                print('Loading frame: {:4d}/{:4d}'.format(i, self.total_frames), end='\r', flush=True)

            frame = self.loadVideoFrame()

            # If the end of the video files was reached, stop the loop
            if frame is None:
                break

            video_frames.append(frame)

        # After preloading all frames into RAM, avoid seeking GStreamer back to frame 0:
        # a flush seek on an EOS'd pipeline deadlocks GStreamer's internal threads.
        # The cap position is irrelevant once video_frames is populated.
        if not self.preload_video:
            self.cap.set(1, self.current_frame)

        return video_frames


class InputTypeUWOVid(InputType):
    def readNextFrame(self, metadata_only=False):
        """ Read the next frame of the vid file into self.vid, with its timestamp corrected by frame_time_offset
            (every time of the input comes from the timestamps of its frames).

        Keyword arguments:
            metadata_only: [bool] Read only the header of the frame (its time), not the image. False by default.

        Return:
            [ndarray] The frame, as from Vid.readFrame (None with metadata_only).
        """

        # The header is read if the file doesn't end before the frame (the image is not read with metadata_only)
        file_pos = self.vid_file.tell()
        frame = readVidFrame(self.vid, self.vid_file, metadata_only=metadata_only)
        header_read = (frame is not None) or (metadata_only and (self.vid_file.tell() > file_pos))
        self.correctFrameTime(header_read)

        return frame


    def correctFrameTime(self, frame_read=True):
        """ Correct the timestamp of the frame in self.vid: a seconds field off by whole seconds from the frame
            counter (see Vid.frameTimeModel), then frame_time_offset.

        Keyword arguments:
            frame_read: [bool] Whether a frame (or its header) was read. At the end of the file nothing was read
                and self.vid still holds the previous frame, whose time is already corrected, so nothing is
                changed. True by default.
        """

        # Nothing was read (the end of the file): the time of the previous frame is not corrected again
        if not frame_read:
            return

        # A seconds field off by whole seconds is corrected from the frame counter, before frame_time_offset
        if repairVidFrameTime(self.vid, self.vid_time_model) != 0:
            if not self.vid_repaired_frames:
                log.info('Frames of {:s} with the seconds field of the timestamp off, corrected from the '
                         'frame counter (the first at frame counter {:d})'.format(self.file_name, self.vid.seq))
            self.vid_repaired_frames.add(self.vid.seq)

        self.vid.ts, self.vid.tu = self.offsetUnixTime(self.vid.ts, self.vid.tu)


    def loadFrameBlock(self, first_frame, n_frames):
        """ Load consecutive frames with one read of the file. The frames and their times are those of loadFrame
            and currentFrameTime one frame at a time, but the one large read is much faster where every read waits
            on a busy disk (e.g. the network file system of a recorder which is also writing or being read).

        Arguments:
            first_frame: [int] First frame to load.
            n_frames: [int] Number of frames to load.

        Return:
            frames, times: [list of ndarray], [list of datetime] The frames and their times, fewer than n_frames
                at the end of the file (or of the frames written so far, see readLiveFrames).
        """

        # The frames of a file which is still being written are only those written so far, checked
        if self.live:
            headers, raw_frames = self.readLiveFrames(first_frame, n_frames)
        else:
            self.vid_file.seek(first_frame*self.vidinfo.seqlen)
            headers, raw_frames = readVidFrames(self.vid_file, self.vidinfo.seqlen, n_frames)

        frames, times = [], []
        for k in range(len(raw_frames)):

            # The header and the time of the frame, as readNextFrame gives them
            setVidHeader(self.vid, headers[k])
            self.correctFrameTime()

            # The frame as loadFrame gives it: binned, then flipped
            frame = raw_frames[k]
            if self.detection and (self.config.detection_binning_factor > 1):
                frame = Image.binImage(frame, self.config.detection_binning_factor,
                                       self.config.detection_binning_method)
            if self.flipud:
                frame = np.flipud(frame)

            # The frame is the current one, and its time is kept for currentFrameTime
            self.current_frame = first_frame + k
            self.current_frame_time = unixTime2Date(self.vid.ts, self.vid.tu, dt_obj=True)
            self.utime_frame_dict[self.current_frame] = (self.vid.ts, self.vid.tu)

            frames.append(frame)
            times.append(self.current_frame_time)

        return frames, times


    ### A file which is still being written (live) ###

    def availableFrames(self):
        """ The number of frames which can be read. Of a file which is still being written (live), the frames
            whose end is at least live_margin_frames below the size of the file now (all whole frames once the
            file is finished, see finishLive); total_frames follows them (it never goes down).

        Return:
            [int] Number of frames.
        """

        if not self.live:
            return self.total_frames

        # The size of the file now (the path is looked up again, so a network file system shows the new size)
        whole = os.stat(self.vid_path).st_size//self.vid_seqlen
        n = whole if self.live_finished else whole - self.live_margin_frames

        # The frames and the chunks of the input grow with the file
        if n > self.total_frames:
            self.total_frames = n
            self.total_fr_chunks = max(n//self.chunk_frames, 1)

        return self.total_frames


    def waitForFrames(self, end, timeout=None, poll=0.2):
        """ Wait until the frames before the given end can be read (see availableFrames), the file is finished,
            or the time is up.

        Arguments:
            end: [int] The frame after the last frame which is waited for.

        Keyword arguments:
            timeout: [float] Longest wait (s). None by default (until the frames are there or the file is
                finished).
            poll: [float] Time between the looks at the size of the file (s). 0.2 by default.

        Return:
            [int] The number of frames which can be read, fewer than end if the file was finished before or
                the time was up.
        """

        # Look at the size of the file until the frames are there, the file is finished or the time is up
        t0 = time.time()
        while True:
            n = self.availableFrames()
            if (n >= end) or (not self.live) or self.live_finished:
                return n
            if (timeout is not None) and (time.time() - t0 >= timeout):
                return n
            time.sleep(poll)


    def finishLive(self):
        """ The file is finished (the recorder has stopped writing it): all its whole frames can be read, and the
            model of the timestamps is built from all of them, as for a finished file. """

        # All whole frames are read, also by the readahead
        self.live_finished = True
        if self.readahead is not None:
            self.readahead.finish()
        self.availableFrames()
        self.refreshTimeModel()


    def startReadahead(self, capacity, first_frame=0):
        """ Read the frames of a file which is still being written ahead of the reads, in the background (see
            LiveReadahead): the reads of the frames from first_frame on take them from memory. Only for a growing
            file (live), once.

        Arguments:
            capacity: [int] Most frames read ahead.

        Keyword arguments:
            first_frame: [int] The first frame which will be read. 0 by default.
        """

        if (not self.live) or (self.readahead is not None) or (capacity <= 0):
            return

        # The thread stops with the reader, also when the reader is dropped without stopReadahead
        self.readahead = LiveReadahead(self.vid_path, self.vid_seqlen, capacity, first_frame=first_frame,
                                       margin_frames=self.live_margin_frames, finished=self.live_finished)
        weakref.finalize(self, self.readahead.stop)


    def stopReadahead(self):
        """ Stop reading the frames ahead (see startReadahead), the next reads read the file. """

        if self.readahead is not None:
            self.readahead.stop()
            self.readahead = None


    def refreshTimeModel(self):
        """ Build the model of the timestamps from the frames written so far (see Vid.frameTimeModel), and the
            frame rate from the times of the frames read so far. A model which can't be fitted (e.g. too few
            frames yet) keeps the last one, unless the newest frames don't follow it (a gap in the recording, see
            timeModelContradicted): then there is no model, as for a whole file with the gap, and the frames are
            not checked against it.

        Return:
            [tuple] The model of the timestamps, None if there is none.
        """

        # The model of all frames so far; if it can't be fitted, the last one, unless the newest frames contradict it
        n_frames = self.availableFrames()
        model = vidFrameTimeModel(self.vid_file, n_frames=n_frames)
        if model is not None:
            self.vid_time_model = model
        elif (self.vid_time_model is not None) and self.timeModelContradicted(n_frames):
            log.warning('The timestamps of the newest frames of {:s} do not follow the frame counter as the '
                        'frames before them (a gap in the recording): their times are not checked against a model, '
                        'as for a whole file with a gap'.format(self.file_name))
            self.vid_time_model = None

        # The frame rate from the times of the frames read so far, in order
        times = [ts + tu/1000000.0 for _, (ts, tu) in sorted(self.utime_frame_dict.items())]
        fps = estimateFPS(times)
        if fps is not None:
            self.fps = fps

        return self.vid_time_model


    def timeModelContradicted(self, n_frames, n_check=LIVE_GAP_CHECK_FRAMES):
        """ Whether the newest frames of a growing file don't follow the model of the timestamps, consistently: all
            of the last frames are off the model by more than LIVE_TIME_TOLERANCE, by the same amount (within the
            tolerance) and with consecutive counters, as after a gap in the recording. A frame read while it was
            written is off alone, and is read again (see liveFrameProblem).

        Arguments:
            n_frames: [int] The frames which can be read.

        Keyword arguments:
            n_check: [int] Number of the last frames checked. LIVE_GAP_CHECK_FRAMES by default.

        Return:
            [bool] True if the newest frames contradict the model.
        """

        if (self.vid_time_model is None) or (n_frames < n_check):
            return False

        # The headers of the last frames
        headers = []
        for k in range(n_frames - n_check, n_frames):
            data = os.pread(self.vid_file.fileno(), VID_HEADER_DTYPE.itemsize, k*self.vid_seqlen)
            if len(data) < VID_HEADER_DTYPE.itemsize:
                return False
            headers.append(np.frombuffer(data, dtype=VID_HEADER_DTYPE)[0])

        # Frames of this file, one after the other
        seq = np.array([int(h['seq']) for h in headers])
        if any(int(h['magic']) != self.vidinfo.magic for h in headers) or np.any(np.diff(seq) != 1):
            return False

        # All off the model by the same amount, beyond the tolerance
        counter, seconds, offset, period = self.vid_time_model[:4]
        off = np.array([int(h['ts']) + int(h['tu'])/1000000.0 for h in headers]) \
            - (seconds + offset + period*(seq - counter))

        return bool(np.all(np.abs(off) > LIVE_TIME_TOLERANCE) and (np.ptp(off) < LIVE_TIME_TOLERANCE))


    def readLiveFrames(self, first_frame, n_frames):
        """ Read frames of a file which is still being written, at most until the frames written so far. A frame
            read while it was being written (or a stale page of a network file system) doesn't follow the frames
            before it (see liveFrameProblem): its frames are dropped from the page cache and read again, up to
            live_read_tries times.

        Arguments:
            first_frame: [int] First frame to read.
            n_frames: [int] Number of frames to read.

        Return:
            headers, frames: [ndarray] As Vid.readFrames.
        """

        seqlen = self.vidinfo.seqlen

        # Only the frames written so far, never frames from the beginning in place of those not written yet
        available = self.availableFrames()
        if (first_frame < 0) or (first_frame >= available):
            raise LiveFrameError('Frame {:d} of {:s} is not written yet ({:d} frames so far)'.format(
                int(first_frame), self.file_name, available))
        n_frames = min(n_frames, available - first_frame)

        # Read, and read again what doesn't follow the frames before it
        for attempt in range(self.live_read_tries):
            headers, raw_frames = self.readLiveBlock(first_frame, n_frames, readahead=(attempt == 0))
            problem = self.liveFrameProblem(first_frame, headers, n_frames)
            if problem is None:
                break

            k, reason = problem
            log.info('Frame {:d} of {:s}: {:s}, read again'.format(first_frame + k, self.file_name, reason))
            dropFromPageCache(self.vid_file, first_frame + k, n_frames - k, seqlen)
            time.sleep(LIVE_RETRY_WAIT)
        else:
            raise LiveFrameError('Frame {:d} of {:s}: {:s} in {:d} reads'.format(first_frame + k, self.file_name,
                                                                                 reason, self.live_read_tries))

        # The counters of the frames read, which the next frames have to follow
        for k in range(len(headers)):
            self.vid_counters[first_frame + k] = int(headers['seq'][k])

        return headers, raw_frames


    def readLiveBlock(self, first_frame, n_frames, readahead=True):
        """ Read consecutive frames of a growing file as they are in it: those read ahead (see startReadahead),
            the rest from the file (see Vid.readFrames).

        Arguments:
            first_frame: [int] First frame to read.
            n_frames: [int] Number of frames to read.

        Keyword arguments:
            readahead: [bool] Take the frames read ahead (otherwise all are read from the file, e.g. again after a
                frame which was not whole). True by default.

        Return:
            headers, frames: [ndarray] As Vid.readFrames, fewer frames at the end of the file.
        """

        seqlen = self.vidinfo.seqlen

        # The frames read ahead, then the others from the file, in one array as one read of the file gives them
        raw = np.empty((n_frames, seqlen//2), dtype=np.uint16)
        n = 0
        if readahead and (self.readahead is not None):
            n = self.readahead.take(first_frame, raw)
        self.vid_file.seek((first_frame + n)*seqlen)
        n += readVidFramesInto(self.vid_file, seqlen, raw[n:])

        return splitVidFrames(raw[:n], shape=(self.vidinfo.ht, self.vidinfo.wid))


    def liveFrameProblem(self, first_frame, headers, n_frames):
        """ The first frame read from a growing file which is not a frame written whole: fewer frames than
            asked, a header of another kind than the first frame of the file (magic, size and dimensions of the
            frames), a frame counter which doesn't follow the frame before it, or a timestamp far from the model of
            the timestamps.

        Arguments:
            first_frame: [int] First frame read.
            headers: [ndarray] Their headers (Vid.HEADER_DTYPE).
            n_frames: [int] Number of frames which were to be read.

        Return:
            [tuple] (index in the frames read, reason), None if all frames are whole.
        """

        # Fewer frames than asked: the read reached the end of the file
        if len(headers) < n_frames:
            return len(headers), 'only {:d} of {:d} frames read'.format(len(headers), n_frames)

        # Every frame: a header of the kind of the first frame, its counter and its timestamp
        model = self.vid_time_model
        previous = self.vid_counters.get(first_frame - 1)
        for k in range(n_frames):
            header = headers[k]
            if (int(header['magic']) != self.vidinfo.magic) or (int(header['seqlen']) != self.vidinfo.seqlen) \
                    or (int(header['ht']) != self.vidinfo.ht) or (int(header['wid']) != self.vidinfo.wid):
                return k, 'header not of a frame'

            # The counter goes up by one from frame to frame
            seq = int(header['seq'])
            if (previous is not None) and (seq != previous + 1):
                return k, 'frame counter {:d} after {:d}'.format(seq, previous)
            previous = seq

            # The timestamp is near the time of the counter in the model
            if model is not None:
                counter, seconds, offset, period = model[:4]
                predicted = seconds + offset + period*(seq - counter)
                if abs(int(header['ts']) + int(header['tu'])/1000000.0 - predicted) > LIVE_TIME_TOLERANCE:
                    return k, 'timestamp far from the frame counter'

        return None


    def readLiveFrame(self, block, i):
        """ One of the frames read from a growing file (see readLiveFrames) as readNextFrame gives it: with its
            header in self.vid and its time corrected.

        Arguments:
            block: [tuple] (headers, frames) as readLiveFrames gives them.
            i: [int] Index of the frame among them.

        Return:
            [ndarray] The frame, None past the frames read.
        """

        headers, frames = block
        if i >= len(frames):
            return None

        setVidHeader(self.vid, headers[i])
        self.correctFrameTime()

        return frames[i]


    def __init__(self, file_path, config, detection=False, chunk_frames=128, flipud=False, live=False,
                 live_margin_frames=LIVE_MARGIN_FRAMES, live_read_tries=LIVE_READ_TRIES):
        """ Input file type handle for UWO .vid files.
        
        Arguments:
            file_path: [str] Path to the vid file.
            config: [ConfigStruct object]

        Keyword arguments:
            detection: [bool] Indicates that the input is used for detection. False by default. This will
                control whether the binning is applied or not.
            chunk_frames: [int] Number of frames to be used for averaging and maxpixels. 128 by default.
            live: [bool] The file is still being written: only the frames written so far are read (see
                availableFrames), checked (see readLiveFrames), and frame numbers don't wrap around. At least one
                frame has to be written. False by default.
            live_margin_frames: [int] With live, a frame is read when its end is at least this many frames
                below the size of the file. LIVE_MARGIN_FRAMES by default.
            live_read_tries: [int] With live, most reads of frames which are not whole. LIVE_READ_TRIES by default.

        """
        self.input_type = 'vid'

        # A file which is still being written (see availableFrames), and the frame counters of its frames read
        #   so far, which the next frames have to follow
        self.live = live
        self.live_finished = False
        self.live_margin_frames = int(live_margin_frames)
        self.live_read_tries = max(int(live_read_tries), 1)
        self.vid_counters = {}

        # The frames read ahead of the reads of a growing file, in the background (see startReadahead)
        self.readahead = None

        # Separate directory path and file name
        self.vid_path = file_path
        self.dir_path, vid_file = os.path.split(file_path)

        self.file_name = vid_file

        self.config = config

        self.detection = detection

        # Set the number of frames to be used for averaging and maxpixels
        if chunk_frames is None:
            chunk_frames = 128
        self.chunk_frames = chunk_frames

        self.flipud = flipud

        self.ff = None

        # This type of input probably won't have any calstars files
        self.require_calstars = False

        # Byteswap the images
        self.byteswap = True

        print('Using vid file:', self.vid_path)

        # Open the vid file
        self.vid = VidStruct()
        self.vid_file = open(self.vid_path, 'rb', buffering=65536)

        # Of a file which is still being written, the frames written so far (from the size of a frame in the
        #   header of the first one)
        if self.live:
            self.total_frames = 0
            self.total_fr_chunks = 1
            words = np.frombuffer(os.pread(self.vid_file.fileno(), 8, 0), dtype=np.uint32)
            self.vid_seqlen = int(words[1]) if len(words) == 2 else 0
            if (self.vid_seqlen == 0) or (self.availableFrames() < 1):
                raise LiveFrameError('No frame of {:s} is written yet'.format(self.file_name))

        # The model of the timestamps from the frame counter, which corrects a seconds field off by whole
        #   seconds in the frames read (see readNextFrame), and the counters of the corrected frames. Without
        #   a model a frame whose seconds field is off keeps a time off by whole seconds, so it is a warning (of a
        #   growing file it is built again with more frames, see refreshTimeModel)
        self.vid_time_model = vidFrameTimeModel(self.vid_file, n_frames=(self.total_frames if self.live else None))
        self.vid_repaired_frames = set()
        if (self.vid_time_model is None) and (not self.live):
            log.warning('The timestamps of {:s} could not be checked against the frame counter, frames with '
                        'the seconds field off are not corrected'.format(self.file_name))

        # Read one video frame and rewind to beginning
        self.readNextFrame()
        self.vidinfo = copy.deepcopy(self.vid)
        self.vid_file.seek(0)

        # Try reading the beginning time of the video from the name
        self.beginning_datetime = unixTime2Date(self.vidinfo.ts, self.vidinfo.tu, dt_obj=True)

        self.current_frame_chunk = 0
        self.current_frame = 0
        self.current_fr_chunk_size = 0

        # Get the total time number of video frames in the file (of a growing file, those written so far, and the
        #   counter of its first frame, which the next frames follow)
        if self.live:
            self.vid_counters[0] = self.vidinfo.seq
        else:
            self.total_frames = os.path.getsize(self.vid_path)//self.vidinfo.seqlen

        # Get the image size
        self.nrows = self.vidinfo.ht
        self.ncols = self.vidinfo.wid

        # Apply the binning if the detection is used
        if self.detection:
            self.nrows = self.nrows//self.config.detection_binning_factor
            self.ncols = self.ncols//self.config.detection_binning_factor

        # Compute the number of frame chunks
        self.total_fr_chunks = self.total_frames//self.chunk_frames
        if self.total_fr_chunks == 0:
            self.total_fr_chunks = 1

        self.frame_chunk_unix_times = []

        self.cache = {}

        # Init the dictionary for storing unix times of corresponding frames that were already loaded
        self.utime_frame_dict = {}

        # Do the initial load
        self.loadChunk()

        # Estimate the FPS from the frame times, use the one from the config file if it cannot be estimated
        self.fps = estimateFPS(self.frame_chunk_unix_times)
        if self.fps is None:
            self.fps = self.config.fps
            print('Using FPS from config file: ', self.fps)

    def nextChunk(self):
        """ Go to the next frame chunk (of a growing file, without going around to the first one). """

        self.current_frame_chunk += 1
        if not self.live:
            self.current_frame_chunk = self.current_frame_chunk%self.total_fr_chunks

        # Update the current frame
        self.current_frame = self.current_frame_chunk*self.chunk_frames

    def prevChunk(self):
        """ Go to the previous frame chunk (of a growing file, not before the first one). """

        self.current_frame_chunk -= 1
        if self.live:
            self.current_frame_chunk = max(self.current_frame_chunk, 0)
        else:
            self.current_frame_chunk = self.current_frame_chunk%self.total_fr_chunks

        # Update the current frame
        self.current_frame = self.current_frame_chunk*self.chunk_frames

    def nextFrame(self):
        """ Increment the current frame (of a growing file, an error past the frames written so far). """

        self.setFrame(self.current_frame + 1)

    def prevFrame(self):
        """ Decrement the current frame (of a growing file, an error before the first frame). """

        self.setFrame(self.current_frame - 1)

    def setFrame(self, fr_num):
        """ Set the current frame. Of a growing file, a frame which is not written yet is an error, never another
            frame (frame numbers don't wrap around).

        Arguments:
            fr_num: [int] Frame number to set.
        """

        if not self.live:
            self.current_frame = fr_num%self.total_frames
            return

        fr_num = int(fr_num)
        if (fr_num < 0) or ((fr_num >= self.total_frames) and (fr_num >= self.availableFrames())):
            raise LiveFrameError('Frame {:d} of {:s} is not written yet ({:d} frames so far)'.format(
                fr_num, self.file_name, self.total_frames))
        self.current_frame = fr_num

    def loadChunk(self, first_frame=None, read_nframes=None):
        """ Load the frame chunk file. 
    
        Keyword arguments:
            first_frame: [int] First frame to read.
            read_nframes: [int] Number of frames to read. If not given (None), self.chunk_frames frames will be
                read. If -1, all frames will be read in.

        Return:
            [FFMimickInterface] The images of the chunk.
        """

        # If all frames should be taken, set the frame to 0
        if read_nframes == -1:

            first_frame = 0

        # Otherwise, set it to the appropriate chunk or given first frame
        else:

            # Compute the first frame if not given
            if first_frame is None:
                first_frame = self.current_frame_chunk*self.chunk_frames

            # Make sure the first frame is within the limits (a frame of a growing file which is not written yet
            #   is an error when it is read, see readLiveFrames)
            if not self.live:
                first_frame = first_frame%self.total_frames

        # Compute the number of frames to read
        frames_to_read = computeFramesToRead(read_nframes, self.total_frames, self.chunk_frames, first_frame)

        # Get the cache ID
        cache_id = getCacheID(first_frame, frames_to_read)

        # Check if this chunk has been cached
        if cache_id in self.cache:
            frame, self.frame_chunk_unix_times, self.current_fr_chunk_size = self.cache[cache_id]
            return frame

        # Set the vid file pointer to the right byte
        self.vid_file.seek(first_frame*self.vidinfo.seqlen)

        # Determine target dtype (assume uint16 if not yet initialized, then update)
        target_dtype = self.getTargetDtype()

        # Init making the FF structure
        ff_struct_fake = FFMimickInterface(self.nrows, self.ncols, target_dtype, res_size=self.config.background_reservoir_size,
            median_threads=self.config.median_threads)

        self.frame_chunk_unix_times = []

        # The frames of a growing file are read at once and checked (see readLiveFrames), then taken one by one
        live_block = self.readLiveFrames(first_frame, frames_to_read) if self.live else None

        # Load the chunk of frames, counting the frames which were read
        n_read = 0
        for i in range(frames_to_read):

            try:
                frame = self.readLiveFrame(live_block, i) if self.live else self.readNextFrame()
            except:
                frame = None

            # If the end of the vid file was reached, stop the loop
            if frame is None:
                break
            n_read += 1

            frame = frame.astype(np.uint16)

            # Bin the frame
            if self.detection and (self.config.detection_binning_factor > 1):
                frame = Image.binImage(frame, self.config.detection_binning_factor,
                                       self.config.detection_binning_method)

            unix_time = self.vid.ts + self.vid.tu/1000000.0

            # Add the unix time to list
            self.frame_chunk_unix_times.append(unix_time)

            # Flip the frame if needed
            if self.flipud:
                frame = np.flipud(frame)

            # Add frame for FF processing (the frame should already be uint16)
            ff_struct_fake.addFrame(frame.astype(np.uint16))

            # Update the target dtype of the FF struct based on the first frame if needed
            if i == 0:
                ff_struct_fake.dtype = self.getTargetDtype(frame)

            unix_time_lst = (self.vid.ts, self.vid.tu)
            if unix_time_lst not in self.utime_frame_dict:
                self.utime_frame_dict[first_frame + i] = unix_time_lst

        # The size of the chunk is the number of frames read (fewer if a frame could not be read)
        self.current_fr_chunk_size = n_read

        # Finish making the fake FF file
        ff_struct_fake.finish()

        # Store the FF struct to cache to avoid recomputing
        self.cache = {}

        # Save the computed FF to cache
        self.cache[cache_id] = [ff_struct_fake, self.frame_chunk_unix_times, self.current_fr_chunk_size]

        # Set the computed chunk as the current FF
        self.ff = ff_struct_fake

        return ff_struct_fake

    def name(self, beginning=False):
        """ Return the name of the chunk, which is just the time of the middle of the current frame chunk. 
            Alternatively, the beginning of the whole file can be returned.

        Keyword arguments:
            beginning: [bool] If True, the beginning time of the file will be returned instead of the middle
                time of the chunk.
        """

        if beginning:
            return str(self.beginning_datetime)
        else:
            return str(self.currentTime(dt_obj=True))

    def currentTime(self, dt_obj=False, beginning=False):
        """ Return the mean time of the current image. 
        
        Keyword arguments:
            dt_obj: [bool] If True, a datetime object will be returned instead of a tuple.
            beginning: [bool] If True, the beginning time of the file will be returned instead of the middle
                time of the chunk.

        """

        if beginning:
            
            beg_utime = self.frame_chunk_unix_times[0]

            beg_ts = int(beg_utime)
            beg_tu = int((beg_utime - beg_ts)*1000000)

            return unixTime2Date(beg_ts, beg_tu, dt_obj=dt_obj)

        else:
            # Compute the mean UNIX time
            mean_utime = np.mean(self.frame_chunk_unix_times)

            mean_ts = int(mean_utime)
            mean_tu = int((mean_utime - mean_ts)*1000000)

            return unixTime2Date(mean_ts, mean_tu, dt_obj=dt_obj)

    def loadFrame(self, avepixel=False):
        """ Load the current frame.

        Keyword arguments:
            avepixel: [bool] Not used for .vid files. False by default.

        Return:
            [ndarray] The frame.
        """

        # A frame of a growing file is read checked (see readLiveFrames), as a block of one frame
        if self.live:
            frames, _ = self.loadFrameBlock(self.current_frame, 1)
            return frames[0]

        # Set the vid file pointer to the right byte
        self.vid_file.seek(self.current_frame*self.vidinfo.seqlen)

        # Load a frame
        frame = self.readNextFrame()

        # Bin the frame
        if self.detection and (self.config.detection_binning_factor > 1):
            frame = Image.binImage(frame, self.config.detection_binning_factor, \
                                   self.config.detection_binning_method)

        # Save the frame time
        self.current_frame_time = unixTime2Date(self.vid.ts, self.vid.tu, dt_obj=True)

        unix_time_lst = (self.vid.ts, self.vid.tu)
        if unix_time_lst not in self.utime_frame_dict:
            self.utime_frame_dict[self.current_frame] = unix_time_lst

        # Flip the frame if needed
        if self.flipud:
            frame = np.flipud(frame)

        return frame

    def getSequenceNumber(self):
        """ Returns the frame sequence number for the current frame. For vid files this is the frame number
            since the beginning of the recording.

        Return:
            [int] Frame sequence number.
        """

        return self.vid.seq

    def currentFrameTime(self, frame_no=None, dt_obj=False):
        """ Return the time of the frame.

        Keyword arguments:
            frame_no: [int] The frame. None by default (the current frame).
            dt_obj: [bool] Return a datetime. False by default (a tuple).

        Return:
            [datetime or tuple] The time of the frame.
        """

        if frame_no is None:

            # Load the frame time if it wasn't loaded yet
            if not hasattr(self, 'current_frame_time'):
                self.loadFrame()
            
            dt = self.current_frame_time


        else:

            # If the frame number was given, read it from the dictionary or from the file
            if frame_no in self.utime_frame_dict:
                dt = unixTime2Date(*self.utime_frame_dict[frame_no], dt_obj=True)


            # A frame of a growing file is read checked, as a block of one frame, keeping the current frame
            elif self.live:
                current = (self.current_frame, getattr(self, 'current_frame_time', None))
                self.loadFrameBlock(frame_no, 1)
                self.current_frame, self.current_frame_time = current
                dt = unixTime2Date(*self.utime_frame_dict[frame_no], dt_obj=True)

            else:

                # Set the vid file to the right frame
                self.vid_file.seek(frame_no*self.vidinfo.seqlen)

                # Read the header of the frame (its time), not the image
                self.readNextFrame(metadata_only=True)

                # Store the current time to the dictionary
                unix_time_lst = (self.vid.ts, self.vid.tu)
                if unix_time_lst not in self.utime_frame_dict:
                    self.utime_frame_dict[frame_no] = unix_time_lst

                # Revert the vid file pointer to the current frame in the image handle
                self.vid_file.seek((self.current_frame + 1)*self.vidinfo.seqlen)

                dt = unixTime2Date(*unix_time_lst, dt_obj=True)

        if dt_obj:
            return dt

        else:
            return (dt.year, dt.month, dt.day, dt.hour, dt.minute, dt.second, dt.microsecond/1000)

    def hasAccurateTime(self):
        """ UWO vid files carry accurate per-frame GPS timestamps. """

        return True




class InputTypeFrameBlock(InputType):
    def __init__(self, file_path, config, detection=False, chunk_frames=128, flipud=False):
        """ Input file type handle for frame block files (.fblk, see RMS.Formats.FrameBlock): one file per block
            of frames, read through a memory map, with the time of every frame.

        Arguments:
            file_path: [str] Path to the block file.
            config: [ConfigStruct object]

        Keyword arguments:
            detection: [bool] Indicates that the input is used for detection, which applies the binning. False
                by default.
            chunk_frames: [int] Number of frames to be used for averaging and maxpixels. 128 by default.
            flipud: [bool] Flip the frames vertically. False by default.
        """

        from RMS.Formats.FrameBlock import FrameBlockReader

        self.input_type = 'fblk'

        # The file and the options of the handle, as for the other inputs
        self.block_path = file_path
        self.dir_path, self.file_name = os.path.split(file_path)
        self.config = config
        self.detection = detection
        self.chunk_frames = chunk_frames if chunk_frames is not None else 128
        self.flipud = flipud
        self.ff = None
        self.require_calstars = False
        self.byteswap = False

        # The frames are read through a memory map; the values of a camera of fewer than 16 bits are shifted to
        #   span 16 bits, as in the 16-bit FITS files of such cameras
        self.reader = FrameBlockReader(file_path)
        self.total_frames = self.reader.n_frames
        if self.total_frames == 0:
            raise ValueError('{} has no complete frames'.format(file_path))
        # Every frame has its own time, at the point of its exposure given by frame_block_time (the middle by
        #   default): the block keeps the time of the start of the integration (see RMS.Formats.FrameBlock), and
        #   the position of a moving object measured on a frame is its position at the middle of the exposure. The
        #   input begins at the first frame
        exposure_s = np.asarray(self.reader.table['exposure_us'], dtype=np.float64)/1e6
        self.frame_start_unix_times = np.asarray(self.reader.times, dtype=np.float64) + self.frameTimeOffset()
        exposure_fraction = {'start': 0.0, 'middle': 0.5, 'end': 1.0}[getattr(config, 'frame_block_time', 'middle')]
        self.frame_unix_times = self.frame_start_unix_times + exposure_fraction*exposure_s
        self.beginning_datetime = unixTime2Date(*self._unixTimeParts(self.frame_unix_times[0]), dt_obj=True)

        # Start at the first frame of the first chunk
        self.current_frame_chunk = 0
        self.current_frame = 0
        self.current_fr_chunk_size = 0

        # The image size, binned for the detection
        self.nrows = self.reader.height
        self.ncols = self.reader.width
        if self.detection:
            self.nrows = self.nrows//self.config.detection_binning_factor
            self.ncols = self.ncols//self.config.detection_binning_factor

        # The chunks of frames (the FF-like images), and the cache of the last chunk loaded
        self.total_fr_chunks = max(1, self.total_frames//self.chunk_frames)
        self.frame_chunk_unix_times = []
        self.cache = {}

        # The frame rate from the times of the starts of the frames (the middles move with the exposure if it
        #   changes), from the config if it can't be measured
        self.fps = estimateFPS(list(self.frame_start_unix_times))
        if self.fps is None:
            self.fps = self.config.fps

        # The first chunk is loaded, as the other inputs do
        self.loadChunk()

    @staticmethod
    def _unixTimeParts(unix_time):
        """ Unix time as (seconds, microseconds). """

        # Whole seconds, and the rest in microseconds
        ts = int(unix_time)
        return ts, int(round((unix_time - ts)*1000000))

    def nextChunk(self):
        """ Go to the next frame chunk. """

        # After the last chunk comes the first one again
        self.current_frame_chunk = (self.current_frame_chunk + 1)%self.total_fr_chunks
        self.current_frame = self.current_frame_chunk*self.chunk_frames

    def prevChunk(self):
        """ Go to the previous frame chunk. """

        # Before the first chunk comes the last one
        self.current_frame_chunk = (self.current_frame_chunk - 1)%self.total_fr_chunks
        self.current_frame = self.current_frame_chunk*self.chunk_frames

    def _frame(self, i):
        """ Frame i, binned and flipped as configured. """

        # The values span 16 bits, as in the FITS frames of the same camera
        frame = self.reader.frame(i, shift_to_16bit=True)

        # Binned for the detection, and flipped if configured
        if self.detection and (self.config.detection_binning_factor > 1):
            frame = Image.binImage(frame, self.config.detection_binning_factor,
                                   self.config.detection_binning_method)
        if self.flipud:
            frame = np.flipud(frame)

        return frame

    def loadChunk(self, first_frame=None, read_nframes=None):
        """ Load a chunk of frames into an FF-like structure (see InputTypeUWOVid.loadChunk). """

        # The first frame of the chunk: the beginning of the input for all frames, or the current chunk
        if read_nframes == -1:
            first_frame = 0
        else:
            if first_frame is None:
                first_frame = self.current_frame_chunk*self.chunk_frames
            first_frame = first_frame%self.total_frames

        frames_to_read = computeFramesToRead(read_nframes, self.total_frames, self.chunk_frames, first_frame)

        # The same chunk again comes from the cache
        cache_id = getCacheID(first_frame, frames_to_read)
        if cache_id in self.cache:
            frame, self.frame_chunk_unix_times, self.current_fr_chunk_size = self.cache[cache_id]
            return frame

        # The frames of the chunk are added to an FF-like structure (max, average and standard deviation images),
        #   with the time of every frame
        ff_struct_fake = FFMimickInterface(self.nrows, self.ncols, self.getTargetDtype(),
                                           res_size=self.config.background_reservoir_size,
                                           median_threads=self.config.median_threads)

        self.frame_chunk_unix_times = []
        n = 0
        for i in range(first_frame, min(first_frame + frames_to_read, self.total_frames)):

            # The frames are uint16 already (not copied again; the chunk keeps no reference to them)
            frame = self._frame(i)
            ff_struct_fake.addFrame(np.asarray(frame, dtype=np.uint16))
            if n == 0:
                ff_struct_fake.dtype = self.getTargetDtype(frame)
            self.frame_chunk_unix_times.append(float(self.frame_unix_times[i]))
            n += 1

        # The images of the chunk, kept as the last chunk loaded
        self.current_fr_chunk_size = n
        ff_struct_fake.finish()

        self.cache = {cache_id: [ff_struct_fake, self.frame_chunk_unix_times, self.current_fr_chunk_size]}
        self.ff = ff_struct_fake

        return ff_struct_fake

    def name(self, beginning=False):
        """ The time of the middle of the current chunk, or of the beginning of the block. """

        # The beginning of the input, or the time of the current chunk
        if beginning:
            return str(self.beginning_datetime)

        return str(self.currentTime(dt_obj=True))

    def currentTime(self, dt_obj=False, beginning=False):
        """ The mean time of the current chunk, or its beginning. """

        # The first frame of the chunk, or the mean time of its frames
        unix_time = self.frame_chunk_unix_times[0] if beginning else float(np.mean(self.frame_chunk_unix_times))

        return unixTime2Date(*self._unixTimeParts(unix_time), dt_obj=dt_obj)

    def loadFrame(self, avepixel=False):
        """ Load the current frame. """

        # The time of the frame is kept for the caller, as the other inputs do
        self.current_frame_time = unixTime2Date(*self._unixTimeParts(self.frame_unix_times[self.current_frame]),
                                                dt_obj=True)

        return self._frame(self.current_frame)

    def getSequenceNumber(self):
        """ The frame counter of the camera for the current frame. """

        return int(self.reader.table['counter'][self.current_frame])

    def currentFrameTime(self, frame_no=None, dt_obj=False):
        """ The time of a frame (the current one by default), at the point of its exposure given by
            frame_block_time (the middle by default).
        """

        # The time of the frame from the frame table
        i = self.current_frame if frame_no is None else frame_no
        dt = unixTime2Date(*self._unixTimeParts(self.frame_unix_times[i]), dt_obj=True)

        # As a datetime, or as a tuple with milliseconds
        if dt_obj:
            return dt

        return (dt.year, dt.month, dt.day, dt.hour, dt.minute, dt.second, dt.microsecond/1000)

    def hasAccurateTime(self):
        """ Block files carry the time of every frame. """

        return True




class InputTypeImages(InputType):
    def __init__(self, dir_path, config, beginning_time=None, fps=None, detection=False, flipud=False,
                 chunk_frames=64, frame_times=None):
        """ Input file type handle for a folder with images.

        Arguments:
            dir_path: [str] Path to the vid file.
            config: [ConfigStruct object]
        Keyword arguments:
            beginning_time: [datetime] datetime of the beginning of the video. Optional, None by default.
            fps: [float] Known FPS of the images. None by default, in which case it will be read from the
                config file.
            detection: [bool] Indicates that the input is used for detection. False by default. This will
                control whether the binning is applied or not.
            flipud: [bool] If True, the video frames will be flipped upside down. False by default.
            chunk_frames: [int] Number of frames to be used for averaging and maxpixels. 64 by default.
            frame_times: [str or dict] The time of every image in the order of their names (see
                RMS.Formats.FrameTimes): a JSON file, or {frame index: datetime}. None by default.

        """

        self.input_type = 'images'

        self.dir_path = dir_path
        self.file_name = os.path.basename(self.dir_path)
        self.config = config

        self.detection = detection

        self.flipud = flipud

        # Set the number of frames to be used for averaging and maxpixels
        if chunk_frames is None:
            chunk_frames = 64
        self.chunk_frames = chunk_frames

        self.ff = None
        self.cache = {}

        self.dt_frame_time = None
        self.frame_dt_list = None

        # This type of input probably won't have any calstars files
        self.require_calstars = False

        # Dictionary which holds the time of every frame, used for fast frame time lookup
        self.frame_dt_dict = {}

        self.fripon_mode = False
        self.fits_mode = False
        self.fits_header = None
        self.cabernet_status = False

        img_types = ['.png', '.jpg', '.jpeg', '.bmp', '.fit', '.fits', '.tif']

        # Add raw formats if rawpy is installed
        if 'rawpy' in sys.modules:
            img_types += ['.nef', '.cr2']

        self.img_list = []

        ### Find images in the given folder ###
        for file_name in sorted(os.listdir(self.dir_path)):

            # Check if the file ends with support file extensions
            for fextens in img_types:

                if file_name.lower().endswith(fextens):

                    # Don't take flats, biases, darks, etc.
                    if ('flat' in file_name.lower()) or ('dark' in file_name.lower()) \
                            or ('bias' in file_name.lower()) or ('grid' in file_name.lower()):
                        continue

                    self.img_list.append(file_name)
                    break

        if len(self.img_list) == 0:
            messagebox(title='Input error',
            message="Can't find any images in the given directory! Only PNG, JPG and BMP are supported!")
            sys.exit()

        ### ###

        ### Filter the file list so only the images with most extension types are used ###

        extensions = [entry.split('.')[-1] for entry in self.img_list]
        unique = np.unique(extensions, return_counts=True)
        most_common_extension = unique[0][np.argmax(unique[1])].lower()

        self.img_list = [entry for entry in self.img_list if entry.lower().endswith(most_common_extension)]

        ###


        # Compute the total number of used frames
        self.total_frames = len(self.img_list)



        self.single_image_mode = False

        # If there is only one image, enable the single image mode
        if self.total_frames == 1:

            self.single_image_mode = True

            print()
            print("Single image mode")



        # Whether the time of the beginning is the time of the first frame from its header (see below)
        beginning_from_frames = False

        ### Try to detect if the given images are UWO-style PNGs ###

        self.uwo_png_mode = False

        # The model of the timestamps of UWO PNG frame dumps from their frame counter (see uwoTimeModel), which
        #   corrects a seconds field off by whole seconds in the frames read, and the counters of the corrected frames
        self.png_time_model = None
        self.png_repaired_frames = set()

        # Load the first image
        img = self.loadFrame(fr_no=0)

        # Get the magick type
        self.uwo_magick_type = self.getUWOMagickType(img)

        if self.uwo_magick_type is not None:

            self.uwo_png_mode = True

            # The timestamp model of frame dumps whose headers carry a frame counter, before any time is read.
            #   Without a model a frame whose seconds field is off keeps a time off by whole seconds
            if self.uwo_magick_type == "emccd":
                self.png_time_model = self.uwoTimeModel()
                if self.png_time_model is None:
                    log.warning('The timestamps of the frames in {:s} could not be checked against the frame '
                                'counter, frames with the seconds field off are not corrected'.format(
                                    self.dir_path))

            # Get the beginning time
            self.loadFrame(fr_no=0)
            beginning_time = self.dt_frame_time
            beginning_from_frames = True

            print('UWO PNG mode')

        ###

        # Decide if images need to be byteswapped
        if self.uwo_png_mode:
            self.byteswap = True

        else:
            self.byteswap = False


        # If the resolution differs from the one in the config file, change it and write out a warning
        if (img.shape[0] != self.config.height) or (img.shape[1] != self.config.width):
            self.config.height = img.shape[0]
            self.config.width = img.shape[1]
            print()
            print("WARNING! The image resolution differs from the resolution set in the config file.")
            print("Image resolution set to {:d} x {:d} px".format(self.config.width, self.config.height))
            


        # If during the frame loading it was deterined that the images are in the FRIPON or FITS format
        if self.fripon_mode or self.fits_mode:

            # if self.fripon_mode:
            #     print()
            #     print("FRIPON mode")
            #     print()
            
            # elif self.fits_mode:
            #     print()
            #     print("FITS mode")
            #     print()

            ### Sort the frames according to the fits header time ###
            
            frame_time_list = []
            for i in range(self.total_frames):
                self.loadFrame(fr_no=i)
                frame_time_list.append(self.dt_frame_time)

            # Sort the image list according to the frame time
            self.img_list = [x for _, x in sorted(zip(frame_time_list, self.img_list))]

            # Load the first frame to get the beginning time
            self.loadFrame(fr_no=0)

            ### ###

            # Set the begin time
            beginning_time = self.dt_frame_time
            beginning_from_frames = True


            if self.fripon_mode:

                # Load info for CABERNET
                if self.cabernet_status:

                    # Try to get the station ID if present
                    if "SITE" in self.fits_header:
                        self.config.stationID = self.fits_header["SITE"].strip("'").strip()

                    else:

                        # Find comment line with station name
                        station_comment = [line for line in self.fits_header["COMMENT"] if "CABERNET at " in line]

                        if len(station_comment):
                            station_id = " ".join(station_comment[0].split()[2:]).strip("'").strip()
                        else:
                            station_id = "CABERNET-STAT"

                        self.config.stationID = station_id

                    self.config.latitude = np.degrees(self.fits_header["LATITUDE"])
                    self.config.longitude = np.degrees(self.fits_header["LONGITUD"])
                    self.config.elevation = wgs84toMSLHeight(np.radians(self.config.latitude), 
                        np.radians(self.config.longitude), self.fits_header["ALTITUDE"], self.config) # WGS84 in fits

                    # Set approximate FOV
                    self.config.fov_w = 40
                    self.config.fov_h = 27

                    # Set magnitude limit
                    self.config.catalog_mag_limit = 6.0


                # Load info for FRIPON all-sky cameras
                elif ("PROGRAM" in self.fits_header) and (self.fits_header["PROGRAM"].strip() == "FreeTure"):

                    # Set station parameters if in the FRIPON mode
                    self.config.stationID = self.fits_header["TELESCOP"].strip()
                    self.config.latitude = self.fits_header["SITELAT"]
                    self.config.longitude = self.fits_header["SITELONG"]
                    self.config.elevation = self.fits_header["SITEELEV"] # MSL

                    # Set the catalog to the GMN catalog
                    self.config.star_catalog_path = os.path.join(self.config.rms_root_dir, "Catalogs")
                    self.config.star_catalog_file = "GMN_StarCatalog"

                    # Set approximate FOV
                    self.config.fov_h = 180
                    self.config.fov_w = 200

                    # Set magnitude limit
                    self.config.catalog_mag_limit = 3.5

                # Non-FreeTrue fit file
                else:
                    pass



                self.config.width = self.fits_header["NAXIS1"]
                self.config.height = self.fits_header["NAXIS2"]
                self.config.fps = self.fps

                # Global shutter
                self.config.deinterlace_order = -2

            



        # Check if the beginning time was given (it will be read from the PNG if the UWO format is given)
        if beginning_time is None:

            try:
                # Try reading the beginning time of the video from the name if time is not given
                self.beginning_datetime = datetime.datetime.strptime(os.path.basename(self.dir_path), \
                                                                     "%Y%m%d_%H%M%S.%f")

            except:

                # With a file of frame times, the beginning is the time of the first image (see below)
                if frame_times is None:
                    messagebox(title='Input error',
                    message='The time of the beginning cannot be read from the file name! Either change the name of the file to be in the YYYYMMDD_hhmmss format, or specify the beginning time using command line options.')
                    sys.exit()

                self.beginning_datetime = None

        else:
            self.beginning_datetime = beginning_time

        # The times of the images from a file of frame times (not in the single image mode, whose frames are not
        #   images), the beginning is then the time of the first image
        if (frame_times is not None) and (self.total_frames > 1):
            if self.setFrameTimes(frame_times):
                self.beginning_datetime = self.frame_time_table.time(0)
                beginning_from_frames = False

        # Without a beginning, the images cannot be timed
        if self.beginning_datetime is None:
            messagebox(title='Input error',
            message='The time of the beginning cannot be read from the file name! Either change the name of the file to be in the YYYYMMDD_hhmmss format, or specify the beginning time using command line options.')
            sys.exit()

        # The time of the beginning corrected by frame_time_offset, unless it is the time of the first frame read
        #   from its header, which was corrected when the frame was read
        if not beginning_from_frames:
            self.beginning_datetime = self.offsetDatetime(self.beginning_datetime)



        print('Using folder:', self.dir_path)

        self.current_frame_chunk = 0


        self.current_frame = 0
        self.current_img_file = self.img_list[self.current_frame]



        if self.single_image_mode:

            # Start at frame 100 to accommodate reversing picks, set the max number of frames to 1024
            self.current_frame = 100
            self.total_frames = 1024


        # Load the first image
        img = self.loadFrame()

        # Get the image size (the binning correction doesn't have to be applied because the image is already
        #   binned)
        self.nrows = img.shape[0]
        self.ncols = img.shape[1]

        # Get the image dtype
        self.img_dtype = img.dtype

        self.current_fr_chunk_size = self.chunk_frames

        # Compute the number of frame chunks
        self.total_fr_chunks = self.total_frames//self.chunk_frames
        if self.total_fr_chunks == 0:
            self.total_fr_chunks = 1
            self.current_fr_chunk_size = self.chunk_frames = self.total_frames


        # Do the initial load
        self.loadChunk()



        ### SET THE FPS ###

        # Estimate the FPS from the frame times if UWO pngs or FITS frames (with the time of every frame in
        #   DATE-OBS) are given, as the FPS in the config may not be the one of the camera
        if (self.uwo_png_mode or (self.fits_mode and not self.fripon_mode)) and not self.single_image_mode:

            # Convert datetimes to Unix times
            unix_times = [datetime2UnixTime(dt) for dt in self.frame_dt_list]

            # Keep the given FPS if it cannot be estimated from the frame times
            fps_est = estimateFPS(unix_times)
            if fps_est is not None:
                fps = fps_est


        # If FPS is not given, use one from the config file
        if fps is None:

            # Don't use the config file if FRIPON files are used
            if not self.fripon_mode:
                self.fps = self.config.fps
                print('Using FPS from config file: ', self.fps)

        else:

            self.fps = fps
            print('Using FPS:', self.fps)

        ### ###


        # With the times of the images, the frame rate is the median rate of the images
        if self.frame_time_table is not None:
            self.fps = 1.0/self.frame_time_table.spacing

        if self.single_image_mode:

            # Correct the time so that the given time starts on frame 100
            self.beginning_datetime -= datetime.timedelta(seconds=self.current_frame/self.fps)

            print("Beginning time is now relative to frame 100!")
            print()


        print('Total frames:', self.total_frames)

        # Log where the times of the images come from
        self.logFrameTimes()


    def nextChunk(self):
        """ Go to the next frame chunk. """

        if not self.single_image_mode:

            self.current_frame_chunk += 1
            self.current_frame_chunk = self.current_frame_chunk%self.total_fr_chunks

            self.current_frame = self.current_frame_chunk*self.chunk_frames


    def prevChunk(self):
        """ Go to the previous frame chunk. """

        if not self.single_image_mode:

            self.current_frame_chunk -= 1
            self.current_frame_chunk = self.current_frame_chunk%self.total_fr_chunks

            self.current_frame = self.current_frame_chunk*self.chunk_frames


    def loadChunk(self, first_frame=None, read_nframes=None):
        """ Load the frame chunk file.

        Keyword arguments:
            first_frame: [int] First frame to read.
            read_nframes: [int] Number of frames to read. If not given (None), self.chunk_frames frames will be
                read. If -1, all frames will be read in.
        """

        # Compute the first index of the chunk
        if read_nframes == -1:
            first_frame = 0

        else:

            # Compute the first frame if it wasn't given
            if first_frame is None:
                first_frame = self.current_frame_chunk*self.chunk_frames

            # Make sure the first frame is within the limits
            first_frame = first_frame%self.total_frames



        # In the single image mode, only read one frame
        if self.single_image_mode:

            frames_to_read = 1

        else:

            # Compute the number of frames to read
            frames_to_read = computeFramesToRead(read_nframes, self.total_frames, self.chunk_frames, \
                first_frame)


        # Get the cache ID
        cache_id = getCacheID(first_frame, frames_to_read)

        # Check if this chunk has been cached
        if cache_id in self.cache:
            frame, self.frame_dt_list, self.current_fr_chunk_size = self.cache[cache_id]
            return frame

        # Determine target dtype (assume uint16 if not yet initialized, then update)
        target_dtype = self.getTargetDtype()

        # Init making the FF structure
        # Update the FF struct's target dtype based on the first frame's bit depth
        target_dtype = self.getTargetDtype()
        ff_struct_fake = FFMimickInterface(self.nrows, self.ncols, target_dtype, res_size=self.config.background_reservoir_size,
            median_threads=self.config.median_threads)

        self.frame_dt_list = []

        # Load the chunk of frames
        for i in range(frames_to_read):

            # Compute the image index
            img_indx = first_frame + i

            # Stop the loop if the ends of images has been reached
            if img_indx >= self.total_frames:
                break

            # Load the image
            frame = self.loadFrame(fr_no=img_indx)

            # Add frame for FF processing
            ff_struct_fake.addFrame(frame.astype(np.uint16))

            # Update the target dtype of the FF struct based on the first frame if needed
            if i == 0:
                ff_struct_fake.dtype = self.getTargetDtype(frame)

            # Add the datetime of the frame to list of the UWO png is used
            if self.uwo_png_mode or self.fripon_mode or self.fits_mode:
                self.frame_dt_list.append(self.currentFrameTime(frame_no=img_indx, dt_obj=True))

        self.current_fr_chunk_size = i

        # Finish making the fake FF file
        ff_struct_fake.finish()

        # Store the FF struct to cache to avoid recomputing
        self.cache = {}

        self.cache[cache_id] = [ff_struct_fake, self.frame_dt_list, self.current_fr_chunk_size]

        # Set the computed chunk as the current FF
        self.ff = ff_struct_fake

        return ff_struct_fake


    def nextFrame(self):
        """ Increment current frame. """

        self.current_frame = (self.current_frame + 1)%self.total_frames


        # In the single image mode, continuously cycle through the same frame
        if self.single_image_mode:
            pass
        else:
            self.current_img_file = self.img_list[self.current_frame]


    def prevFrame(self):
        """ Increment current frame. """

        self.current_frame = (self.current_frame - 1)%self.total_frames

        # In the single image mode, continuously cycle through the same frame
        if self.single_image_mode:
            pass
        else:
            self.current_img_file = self.img_list[self.current_frame]


    def setFrame(self, fr_num):
        """ Set the current frame.

        Arguments:
            fr_num: [float] Frame number to set.
        """

        self.current_frame = fr_num%self.total_frames


        # In the single image mode, don't change the image
        if self.single_image_mode:
            pass

        else:
            self.current_img_file = self.img_list[self.current_frame]


    def _printFitsHeaderOnce(self, header, mode_label):
        """ Print the FITS header of the first image loaded from this directory.

            Loading every frame of a FITS image sequence used to dump the full header each time, which
            flooded the console when stepping through images in SkyFit2. The header is the same for all
            images of a sequence, so it is shown once per input directory.

        Arguments:
            header: [astropy Header] Header of the FITS file being loaded.
            mode_label: [str] Short label of the FITS flavour detected (e.g. "FRIPON mode").
        """

        # Only the first image of the sequence is reported
        if getattr(self, "_fits_header_printed", False):
            return

        self._fits_header_printed = True

        print(mode_label)

        # Print the header, one card per line
        print("\nFITS Header:")
        print("\n" + "="*80)
        for key, value in header.items():
            print(f"{key}: {value}")
        print("="*80 + "\n")


    @staticmethod
    def _computeFloatFitsMapping(frame):
        """ Compute (offset, scale) for a float FITS image, or None if it has no finite nonzero range.

        Arguments:
            frame: [ndarray] Floating point image.

        Return:
            [tuple or None] (offset, scale) when the image has finite levels, else None.
        """

        finite_mask = np.isfinite(frame)
        if not np.any(finite_mask):
            return None

        finite_vals = frame[finite_mask]
        offset = float(np.min(finite_vals))
        value_range = float(np.max(finite_vals)) - offset
        if (not np.isfinite(value_range)) or (value_range <= 0):
            return None

        if (value_range <= 1) or (value_range > 65535):
            scale = 65535.0/value_range
        else:
            scale = 1.0

        if not np.isfinite(scale):
            return None

        return (offset, scale)


    def _findFloatFitsMapping(self, current_img_file=None):
        """ Look ahead through the directory's .fits files for the first float frame with finite levels.

        Keyword arguments:
            current_img_file: [str] File already inspected, skipped during the scan.

        Return:
            [tuple or None] (offset, scale) from the first non-constant float frame, or None.
        """

        for fname in getattr(self, "img_list", []):
            if (fname == current_img_file) or (not fname.lower().endswith('.fits')):
                continue
            try:
                with open(os.path.join(self.dir_path, fname), 'rb') as f:
                    with fits.open(f) as fits_file:
                        data = fits_file[0].data
                        if (data is not None) and np.issubdtype(data.dtype, np.floating):
                            mapping = self._computeFloatFitsMapping(data)
                            if mapping is not None:
                                return mapping
            except Exception:
                continue

        return None


    def _floatFitsToUint16(self, frame, current_img_file=None):
        """ Convert a floating point FITS image to uint16 with a mapping fixed for the sequence.

            The offset and scale are taken from the first float image of this directory with a
            finite, nonzero range, and reused for every later one: a per-image offset (the old
            frame - min(frame)) made the levels jump from image to image. The minimum is moved to 0
            (NaN-safe). The values are rescaled only when their range does not fit uint16 as it is:
            a range <= 1 (normalised [0, 1] images would otherwise collapse to 0 and 1) or > 65535.
            If the first loaded image is constant or all-NaN, the remaining .fits files in the
            directory are scanned to establish the sequence mapping up front so initial frames
            and chunk statistics stay consistent with reloaded frames. NaN pixels become 0.

        Arguments:
            frame: [ndarray] Floating point image.

        Keyword arguments:
            current_img_file: [str] File name of the frame currently being loaded.

        Return:
            [ndarray] uint16 image.
        """

        mapping = getattr(self, "_float_fits_mapping", None)

        # Fix the mapping on the first float image of the sequence which has finite levels
        if mapping is None:
            mapping = self._computeFloatFitsMapping(frame)
            if (mapping is None) and (not getattr(self, "_float_fits_mapping_scanned", False)):
                self._float_fits_mapping_scanned = True
                mapping = self._findFloatFitsMapping(current_img_file=current_img_file)

            if mapping is not None:
                self._float_fits_mapping = mapping
            else:
                finite_mask = np.isfinite(frame)
                offset = float(np.min(frame[finite_mask])) if np.any(finite_mask) else 0.0
                mapping = (offset if np.isfinite(offset) else 0.0, 1.0)

        offset, scale = mapping

        # Apply the mapping, zero NaN pixels and clip non-finite/out-of-range values to uint16
        frame = (frame.astype(np.float64) - offset)*scale
        frame = np.where(np.isnan(frame), 0.0, frame)
        frame = np.clip(frame, 0.0, 65535.0)
        return frame.astype(np.uint16)


    def loadFrame(self, avepixel=None, fr_no=None):
        """ Loads the current frame.

        Keyword arguments:
            avepixel: [bool] Does nothing, just for function interface consistency with other input types.
            fr_no: [int] Load a specific frame. None by default, then the current frame will be loaded.
        """

        # If a special frame number was given, use that one
        if fr_no is not None:
            current_img_file = self.img_list[fr_no]

        else:
            current_img_file = self.current_img_file
            fr_no = self.current_frame


        # In the single image mode (but not for UWO), the frame will not change, so load it from the cache 
        #   if available
        single_image_key = "single_image"
        if self.single_image_mode and (not self.uwo_png_mode) and (not self.fripon_mode) and (not self.fits_mode):
            if single_image_key in self.cache:
                
                # Load the frame from cache
                frame = self.cache[single_image_key]

                return frame



        # Load an .NEF file
        if current_img_file.lower().endswith('.nef') or current_img_file.lower().endswith('.cr2'):
            
            # .nef files will not be brought here if rawpy is not installed

            # Load the raw image
            frame = Image.loadRaw(os.path.join(self.dir_path, current_img_file))


        # Load a FRIPON fit file
        if current_img_file.lower().endswith('.fit'):

            # Load the data from a fits file
            with open(os.path.join(self.dir_path, current_img_file), 'rb') as f:

                # Open the image data
                fits_file = fits.open(f)
                frame = fits_file[0].data

                # Flip image vertically for FRIPON (not CABERNET)
                if not self.cabernet_status:
                    frame = np.flipud(frame)

                # Load the header
                head = fits_file[0].header

                # Save the FRIPON header
                self.fits_header = head

                # Load the frame time
                timestamp_stripped = head["DATE-OBS"].strip("=").strip("'").strip()
                try:
                    # Use fromisoformat to handle ISO 8601 formats (including timezone offsets)
                    self.dt_frame_time = datetime.datetime.fromisoformat(timestamp_stripped)

                    # Ensure the datetime is offset-naive UTC for consistency
                    if self.dt_frame_time.tzinfo is not None:
                        self.dt_frame_time = self.dt_frame_time.astimezone(datetime.timezone.utc).replace(tzinfo=None)

                except ValueError:
                    # Fallback to existing strptime patterns if fromisoformat fails
                    try:
                        self.dt_frame_time = datetime.datetime.strptime(timestamp_stripped, "%Y-%m-%dT%H:%M:%S.%f")
                    except ValueError:
                        self.dt_frame_time = datetime.datetime.strptime(timestamp_stripped, "%Y-%m-%dT%H:%M:%S")
                self.dt_frame_time = self.offsetDatetime(self.dt_frame_time)

                # If CABERNET is used, set a fixed FPS
                if "COMMENT" in head:
                    self.cabernet_status = bool(len([line for line in head["COMMENT"] if "CABERNET" in line]))
                else:
                    self.cabernet_status = False

                if self.cabernet_status:
                    self.fps = 95.129375951

                # If not, read the FPS from the header
                else:
                    self.fps = 1.0/head["EXPOSURE"]


                # Indicate that a FRIPON fit file is read
                self.fripon_mode = True

                self._printFitsHeaderOnce(fits_file[0].header, "FRIPON mode")


        # Loads a non-FRIPON FITS image
        elif current_img_file.lower().endswith('.fits'):
            
            # Load the data from a fits file
            with open(os.path.join(self.dir_path, current_img_file), 'rb') as f:

                # Open the image data
                fits_file = fits.open(f)
                frame = fits_file[0].data

                # Load the header
                header = fits_file[0].header

                # Save the header
                self.fits_header = header

                # Images with the time of the frame in the header (DATE-OBS) are timed from it (FITS mode),
                #   others are a plain image sequence timed from the beginning time and the frame rate
                fits_timed = "DATE-OBS" in header
                if fits_timed:

                    # Load the frame time
                    timestamp_stripped = header["DATE-OBS"].strip("=").strip("'").strip()
                    try:
                        # Use fromisoformat to handle ISO 8601 formats (including timezone offsets)
                        self.dt_frame_time = datetime.datetime.fromisoformat(timestamp_stripped)

                        # Ensure the datetime is offset-naive UTC for consistency
                        if self.dt_frame_time.tzinfo is not None:
                            self.dt_frame_time = self.dt_frame_time.astimezone(datetime.timezone.utc).replace(tzinfo=None)

                    except ValueError:
                        # Fallback to existing strptime patterns if fromisoformat fails
                        try:
                            self.dt_frame_time = datetime.datetime.strptime(timestamp_stripped, "%Y-%m-%dT%H:%M:%S.%f")
                        except ValueError:
                            self.dt_frame_time = datetime.datetime.strptime(timestamp_stripped, "%Y-%m-%dT%H:%M:%S")

                    # The timestamp corrected by frame_time_offset
                    self.dt_frame_time = self.offsetDatetime(self.dt_frame_time)

                # Show the FITS header of the first image loaded from this directory, so the
                # calibration format is visible without flooding the output on every frame
                self._printFitsHeaderOnce(header, "FITS mode")

                # If the fits image type is floating point, convert it to uint16
                if np.issubdtype(frame.dtype, np.floating):
                    frame = self._floatFitsToUint16(frame, current_img_file=current_img_file)

                # # Flip image vertically
                # frame = np.flipud(frame)

                # Set the fits mode if the images carry their times
                if fits_timed:
                    self.fits_mode = True

        # Load a normal image
        else:

            # Get the current image if it's not an NEF file (e.g. png, jpg...)
            frame = cv2.imread(os.path.join(self.dir_path, current_img_file), -1)


        
        # Convert the image to black and white if it's 8 bit and has colors
        if (8*frame.itemsize == 8) and (frame.ndim == 3):
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


        # If UWO PNG's are used, byteswap the image and read the image time
        if self.uwo_png_mode:

            # Read time from an 8-bit image
            if (8*frame.itemsize == 8):


                # Read the time from an ASGARD image
                if frame[0][3] == 2:
                    ts = (frame[0][15] << 24) + (frame[0][14] << 16) + (frame[0][13] << 8) + frame[0][12]
                    tu = (frame[0][19] << 24) + (frame[0][18] << 16) + (frame[0][17] << 8) + frame[0][16]

                # Read the time from an ASGARD mancut image
                else:
                    ts = (frame[0][23] << 24) + (frame[0][22] << 16) + (frame[0][21] << 8) + frame[0][20]
                    tu = (frame[0][27] << 24) + (frame[0][26] << 16) + (frame[0][25] << 8) + frame[0][24]

            else:
                
                # Byteswap if it's the UWO style 16-bit png
                frame = frame.byteswap()

                if self.uwo_magick_type == "emccd":
                    # Read the time from the image for 16 bit images
                    ts = frame[0][6] + (frame[0][7] << 16)
                    tu = frame[0][8] + (frame[0][9] << 16)

                    # A seconds field off by whole seconds is corrected from the frame counter (see
                    #   uwoTimeModel), before frame_time_offset
                    if self.png_time_model is not None:
                        seq = int(frame[0][14]) + (int(frame[0][15]) << 16)
                        n = wholeSecondsOff(int(ts), int(tu), seq, self.png_time_model)
                        if n != 0:
                            if not self.png_repaired_frames:
                                log.info('Frames in {:s} with the seconds field of the timestamp off, corrected '
                                         'from the frame counter (the first at frame counter {:d})'.format(
                                             self.dir_path, seq))
                            self.png_repaired_frames.add(seq)
                            ts = int(ts) - n

                else:

                    # Read the time from the image for 16 bit images
                    ts = frame[0][10] + (frame[0][11] << 16)
                    tu = frame[0][12] + (frame[0][13] << 16)


            frame_dt = unixTime2Date(*self.offsetUnixTime(ts, tu), dt_obj=True)

            self.dt_frame_time = frame_dt


        if self.uwo_png_mode or self.fripon_mode or self.fits_mode:

            # Save the frame time of the current frame
            if fr_no not in self.frame_dt_dict:
                self.frame_dt_dict[fr_no] = self.dt_frame_time

        
        # Flip the image vertically if needed
        if self.flipud:
            frame = np.flipud(frame)


        # Bin the frame
        if self.detection and (self.config.detection_binning_factor > 1):
            frame = Image.binImage(frame, self.config.detection_binning_factor,
                                   self.config.detection_binning_method)


        # In the single image mode, store the frame to memory so it doesn't have to be reloaded
        if self.single_image_mode:
            self.cache[single_image_key] = frame


        return frame


    def name(self, beginning=False):
        """ Return the name of the chunk, which is just the time of the middle of the current frame chunk.
            Alternatively, the beginning of the whole file can be returned.

        Keyword arguments:
            beginning: [bool] If True, the beginning time of the file will be returned instead of the middle
                time of the chunk.
        """

        if beginning:
            return str(self.beginning_datetime)

        else:
            return str(self.currentTime(dt_obj=True))

    def currentTime(self, dt_obj=False, beginning=False):
        """ Return the mean time of the current image. 
        
        Keyword arguments:
            dt_obj: [bool] If True, a datetime object will be returned instead of a tuple.
            beginning: [bool] If True, the beginning time of the file will be returned instead of the middle
                time of the chunk.
        """

        # With the times of the images, the mean time of the images of the chunk (or the time of its first image)
        if self.frame_time_table is not None:
            first_frame = self.current_frame_chunk*self.chunk_frames
            dt = self.tableChunkTime(first_frame, self.chunkFrameCount(first_frame), beginning=beginning)

        elif self.uwo_png_mode or self.fripon_mode or self.fits_mode:

            # Convert datetimes to Unix times
            unix_times = [datetime2UnixTime(dt) for dt in self.frame_dt_list]

            if beginning:
                    
                # Compute the beginning unix time of the time chunk
                unix_time = np.min(unix_times)

            else:

                # Compute the mean of unix times
                unix_time = np.mean(unix_times)

            ts = int(unix_time)
            tu = (unix_time - ts)*1000000

            dt = unixTime2Date(ts, tu, dt_obj=True)

        else:

            if beginning:
                middle_frame = 0

            else:
                middle_frame = self.current_fr_chunk_size//2

            # Compute number of seconds since the beginning of the video file to the mean time of the frame chunk
            seconds_since_beginning = (self.current_frame_chunk*self.chunk_frames + middle_frame)/self.fps

            # Compute the absolute time
            dt = self.beginning_datetime + datetime.timedelta(seconds=seconds_since_beginning)

        if dt_obj:

            return dt

        else:
            return (dt.year, dt.month, dt.day, dt.hour, dt.minute, dt.second, dt.microsecond/1000)

    def currentFrameTime(self, frame_no=None, dt_obj=False):
        """ Return the time of the frame. """

        if frame_no is None:
            frame_no = self.current_frame

        # The time of the image from the times of the images
        if self.frame_time_table is not None:
            dt = self.tableFrameTime(frame_no)

        # If the UWO png or FRIPON fit is used, return the time read from the file
        elif (self.uwo_png_mode or self.fripon_mode or self.fits_mode) and (not self.cabernet_status):

            # If the frame number is not given, return the time of the current frame
            if frame_no is None:

                dt = self.dt_frame_time


            # Otherwise, load the frame time
            else:

                # If the frame number is not in the dictionary, load the frame and read the time from it
                if frame_no not in self.frame_dt_dict:
                    current_frame_backup = self.current_frame

                    # Load the time from the given frame
                    self.loadFrame(fr_no=frame_no)

                    # Load back the current frame
                    self.loadFrame(fr_no=current_frame_backup)

                # Read the frame time from the dictionary
                dt = self.frame_dt_dict[frame_no]


        else:

            # Compute the datetime of the current frame
            dt = self.beginning_datetime + datetime.timedelta(seconds=frame_no/self.fps)

        if dt_obj:
            return dt

        else:
            return (dt.year, dt.month, dt.day, dt.hour, dt.minute, dt.second, dt.microsecond/1000)

    def hasAccurateTime(self):
        """ UWO PNGs and FRIPON/FITS image sequences carry accurate per-frame timestamps read from the
            files (CABERNET uses a fixed assumed fps, so it is excluded). Mirrors the real-time branch in
            currentFrameTime().
        """

        return (self.uwo_png_mode or self.fripon_mode or self.fits_mode) and (not self.cabernet_status)


    def uwoTimeModel(self, n_samples=64, max_dense=MAX_DENSE_PNG_HEADERS):
        """ The model of the timestamps of UWO PNG frame dumps from their frame counter, from the headers of
            frames spread over the input (see Vid.sampleTimeModel: the header of every frame carries its
            timestamp and a frame counter, and a few frames can have a seconds field off by whole seconds).

        Keyword arguments:
            n_samples: [int] Number of frames sampled. 64 by default.
            max_dense: [int] Most headers read besides the sampled frames, when those alone can't give the
                model. MAX_DENSE_PNG_HEADERS by default.

        Return:
            [tuple] The model (see Vid.fitTimeModel), or None if the counter doesn't give the timestamps.
        """

        # The header words of a frame: the first row, byteswapped as when the frame is read (see loadFrame)
        def readHeader(k):
            img = cv2.imread(os.path.join(self.dir_path, self.img_list[k]), -1)
            if (img is None) or (img.dtype != np.uint16) or (self.getUWOMagickType(img) != "emccd"):
                return None
            row = img[0].byteswap().astype(np.int64)
            return int(row[14] + (row[15] << 16)), int(row[6] + (row[7] << 16)), int(row[8] + (row[9] << 16))

        return sampleTimeModel(self.total_frames, readHeader, n_samples=n_samples, max_dense=max_dense)


    def getUWOMagickType(self, img):
        """ Return the type of the UWO PNG image. """

        # Read in the magick number as a uint32
        # Use first 4 bytes of raw image data to handle any width pixels
        magicknum = np.frombuffer(img.tobytes()[:4], dtype=np.uint32)[0]

        # Define the magick numbers for different UWO PNGs
        uwo_magick_num_list = [UWO_MAGICK_CAMO, UWO_MAGICK_EMCCD, UWO_MAGICK_ASGARD]

        # Check the magick number for UWO PNGs
        if magicknum in uwo_magick_num_list:

            # Set the magick type
            if magicknum == UWO_MAGICK_CAMO:
                uwo_magick_type = "camo"
            elif magicknum == UWO_MAGICK_EMCCD:
                uwo_magick_type = "emccd"
            elif magicknum == UWO_MAGICK_ASGARD:
                uwo_magick_type = "asgard"

            return uwo_magick_type

        else:
            return None


class InputTypeDFN(InputType):
    def __init__(self, file_path, config, beginning_time=None, fps=None, frame_times=None):
        """ Input file type handle for a folder with images.

        Arguments:
            dir_path: [str] Path to the vid file.
            config: [ConfigStruct object]

        Keyword arguments:
            beginning_time: [datetime] datetime of the beginning of the video. Optional, None by default.
            fps: [float] Known FPS of the images. None by default, in which case it will be read from the
                config file.
            detection: [bool] Indicates that the input is used for detection. False by default. This will
                control whether the binning is applied or not.
            frame_times: [str or dict] The times of the frames of the image (the frames of the picks, from 100
                on), see RMS.Formats.FrameTimes: a JSON file or {frame index: datetime}. None by default.

        """
        self.input_type = 'dfn'

        self.dir_path, self.image_file = os.path.split(file_path)
        self.config = config

        self.byteswap = False

        # Set the frames to a global shutter, so no correction is applied
        self.config.deinterlace_order = -2

        # This type of input probably won't have any calstars files
        self.require_calstars = False

        if 'rawpy' in sys.modules:
            ### Find images in the given folder ###
            img_types = ['.png', '.jpg', '.jpeg', '.bmp', '.tif', '.fits', '.nef', '.cr2']
        else:
            img_types = ['.png', '.jpg', '.jpeg', '.bmp', '.tif', '.fits']

        self.beginning_datetime = beginning_time

        # Check if the file ends with support file extensions
        if self.beginning_datetime is None and \
                any([self.image_file.lower().endswith(fextens) for fextens in img_types]):
            try:
                
                # Extract the DFN timestamp from the file name
                image_filename_split = self.image_file.split("_")
                date_str = image_filename_split[1]
                time_str = image_filename_split[2]
                datetime_str = date_str + "_" + time_str
                
                beginning_datetime = datetime.datetime.strptime(
                    datetime_str,
                    "%Y-%m-%d_%H%M%S")

                self.beginning_datetime = beginning_datetime

            except:
                messagebox(title='Input error', \
                    message="Can't parse given DFN file name!")
                sys.exit()

        # The time of the beginning corrected by frame_time_offset
        self.beginning_datetime = self.offsetDatetime(self.beginning_datetime)

        print('Using folder:', self.dir_path)


        # DFN frames start at 100 to accommodate picking previous frames, and 1024 picks total are allowed
        self.current_frame = 100
        self.total_frames = 1024

        self.ff = None

        # Load the first image
        img = self.loadImage()

        # Get the image size (the binning correction doesn't have to be applied because the image is already
        #   binned)
        self.nrows = img.shape[0]
        self.ncols = img.shape[1]
        self.img_dtype = img.dtype

        if self.nrows > self.ncols:
            temp = self.nrows
            self.nrows = self.ncols
            self.ncols = temp
            img = np.rot90(img)

        target_dtype = self.getTargetDtype(img)
        self.ff = FFMimickInterface(self.nrows, self.ncols, target_dtype, res_size=self.config.background_reservoir_size,
            median_threads=self.config.median_threads)
        self.ff.addFrame(img.astype(np.uint16))
        self.ff.finish()

        # If FPS is not given, use one from the config file
        if fps is None:
            self.fps = self.config.fps
            print('Using FPS from config file: ', self.fps)

        else:
            self.fps = fps
            print('Using FPS:', self.fps)

        # The times of the frames from a file of frame times
        if frame_times is not None:
            if self.setFrameTimes(frame_times):
                msg = "Frames timed from {:s}: {:d} frames with times".format(self.frame_times_source,
                                                                           len(self.frame_time_table.frame_times))
                log.info(msg)
                print(msg)


    def loadImage(self):

        # Load the NEF file
        if self.image_file.lower().endswith('.nef') or self.image_file.lower().endswith('.cr2'):
            
            # .nef files will not be brought here if rawpy is not installed
            # get raw data from .nef file and get image from it
            raw = rawpy.imread(os.path.join(self.dir_path, self.image_file))
            frame = raw.postprocess(gamma=(1,1), output_bps=16, no_auto_bright=True, no_auto_scale=True, \
                output_color=rawpy.ColorSpace.sRGB)

            # Convert the image to grayscale
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)

            
        else:
            # Get the current image
            frame = cv2.imread(os.path.join(self.dir_path, self.image_file), -1)

        # Convert the image to black and white if it's 8 bit
        if 8*frame.itemsize == 8:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        return frame

    def loadChunk(self, first_frame=None, read_nframes=None):
        """ Load the frame chunk file.

        Keyword arguments:
            first_frame: [int] First frame to read.
            read_nframes: [int] Number of frames to read. If not given (None), self.chunk_frames frames will be
                read. If -1, all frames will be read in.
        """
        return self.ff

    def name(self, beginning=False):
        return self.image_file

    def currentTime(self, dt_obj=False, beginning=False):
        """ Return the mean time of the current image.

        Keyword arguments:
            dt_obj: [bool] If True, a datetime object will be returned instead of a tuple.
            beginning: [bool] If True, the beginning time of the file will be returned instead of the middle
                time of the chunk.
        """

        if beginning:
            delta_t = 0
        else:
            delta_t = datetime.timedelta(seconds=self.total_frames/self.fps/2)

        # Compute the datetime of the current frame
        dt = self.beginning_datetime + delta_t

        if dt_obj:
            return dt

        else:
            return dt.year, dt.month, dt.day, dt.hour, dt.minute, dt.second, dt.microsecond/1000

    def currentFrameTime(self, frame_no=None, dt_obj=False):
        if frame_no is None:
            frame_no = self.current_frame

        # The time of the frame from the times of the frames
        if self.frame_time_table is not None:
            dt = self.tableFrameTime(frame_no)

        else:

            # Compute the datetime of the current frame
            dt = self.beginning_datetime + datetime.timedelta(seconds=frame_no/self.fps)

        if dt_obj:
            return dt

        else:
            return dt.year, dt.month, dt.day, dt.hour, dt.minute, dt.second, dt.microsecond/1000


def detectInputType(input_path, config, beginning_time=None, fps=None, skip_ff_dir=False, detection=False,
    use_fr_files=False, preload_video=False, flipud=False, chunk_frames=None, frame_times=None, live=False):
    """ Given the folder of a file, detect the input format.

    Arguments:
        input_path: [str] Input directory path (e.g. dir with FF files or path to a video file).
        config: [Config Struct]

    Keyword arguments:
        beginning_time: [datetime] Datetime of the video beginning. Optional, only can be given for
            video input formats.
        fps: [float] Frames per second, used only when images in a folder are used. If it's not given,
            it will be read from the config file.
        skip_ff_dir: [bool] Skip the input type where there are multiple FFs in the same directory. False
            by default. This is only used for ManualReduction.
        detection: [bool] Indicates that the input is used for detection. False by default. This will
                control whether the binning is applied or not. No effect on FF image handle.
        use_fr_files: [bool] Include FR files together with FF files. False by default, only used in SkyFit.
        preload_video: [bool] Preload the video file. False by default. This is only used for video files.
            Uses a lot of memory, so only use for small videos.
        flipud: [bool] Flip the image vertically. False by default.
        chunk_frames: [int] Number of frames to read in a chunk. None by default, in which case the defaults
            will be used specified for each input type.
        frame_times: [str, list, ndarray or dict] The time of every frame (see RMS.Formats.FrameTimes): a JSON
            file or {frame index: datetime} (videos, image folders, DFN images), or FT files of the capture or the
            capture times read from them (FF files, videos of the capture). None by default.
        live: [bool] The file is still being written (only .vid files, see InputTypeUWOVid). False by default.

    Return:
        [FrameInterface] The frame interface of the input.
    """
    

    if os.path.isdir(input_path):

        # Detect input type if a directory is given
        img_handle = detectInputTypeFolder(input_path, config, beginning_time=beginning_time, fps=fps,
            skip_ff_dir=skip_ff_dir, detection=detection, use_fr_files=use_fr_files, flipud=flipud,
            chunk_frames=chunk_frames, frame_times=frame_times)
        
    else:
        # Detect input type if a path to a file is given
        img_handle = detectInputTypeFile(input_path, config, beginning_time=beginning_time, fps=fps,
            detection=detection, preload_video=preload_video, flipud=flipud,
            chunk_frames=chunk_frames, frame_times=frame_times, live=live)

    return img_handle


def detectInputTypeFolder(input_dir, config, beginning_time=None, fps=None, skip_ff_dir=False, \
    detection=False, use_fr_files=False, flipud=False, chunk_frames=None, frame_times=None):
    """ Given the folder of a file, detect the input format.

    Arguments:
        input_path: [str] Input directory path (e.g. dir with FF files).
        config: [Config Struct]

    Keyword arguments:
        beginning_time: [datetime] Datetime of the video beginning. Optional, only can be given for
            when images in a directory as used.
        fps: [float] Frames per second, used only when images in a folder are used. If it's not given,
            it will be read from the config file.
        skip_ff_dir: [bool] Skip the input type where there are multiple FFs in the same directory. False
            by default. This is only used for ManualReduction.
        detection: [bool] Indicates that the input is used for detection. False by default. This will
                control whether the binning is applied or not. No effect on FF image handle.
        use_fr_files: [bool] Include FR files together with FF files. False by default, only used in SkyFit.
        flipud: [bool] Flip the image vertically. False by default.
        chunk_frames: [int] Number of frames to read in a chunk. None by default, in which case the defaults
            will be used specified for each input type.
        frame_times: [str, list, ndarray or dict] The time of every frame (see RMS.Formats.FrameTimes): a JSON
            file or {frame index: datetime} (image folders), or FT files of the capture or the capture times read
            from them (FF files). None by default.

    """

    ### Find images in the given folder ###
    img_types = ['.png', '.jpg', '.jpeg', '.bmp', '.fit', '.tif', '.fits']

    if 'rawpy' in sys.modules:
        img_types += ['.nef', '.cr2']
        

    img_handle = None
    
    # If the given dir path is a directory, search for FF files or individual images
    if not os.path.isdir(input_dir):
        return None


    # Check if there are valid FF names in the directory
    if any([validFFName(ff_file) or validFRName(ff_file) for ff_file in os.listdir(input_dir)]):


        # If FR files are not used, only check for FF files
        if not use_fr_files:
            if not any([validFFName(ff_file) for ff_file in os.listdir(input_dir)]):
                log.info("No FF files found in directory!")
                return None


        if skip_ff_dir:
            messagebox(title='FF directory',
            message='ManualReduction only works on individual FF files, and not directories with FF files!')
            return None

        else:
            # Init the image handle for FF files in a directory
            img_handle = InputTypeFRFF(input_dir, config, use_fr_files=use_fr_files, frame_times=frame_times)
            img_handle.ncols = config.width
            img_handle.nrows = config.height

    elif any([any(file.lower().endswith(x) for x in img_types) for file in os.listdir(input_dir)]) and \
            config.width != 4912 and config.width != 7360:
        img_handle = InputTypeImages(input_dir, config, beginning_time=beginning_time, fps=fps,
                                     detection=detection, flipud=flipud, chunk_frames=chunk_frames,
                                     frame_times=frame_times)

    return img_handle


def checkIfVideoFile(file_name):
    """ Check if the given file is a supported video file format. 

    Arguments:
        file_name: [str] File name to check.

    Return:
        [bool] True if the file is a video file, False otherwise.

    """

    if file_name.lower().endswith('.mp4') or file_name.lower().endswith('.avi') \
        or file_name.lower().endswith('.mkv') or file_name.lower().endswith('.wmv') \
        or file_name.lower().endswith('.mov'):

        return True
    
    return False


def detectInputTypeFile(input_file, config, beginning_time=None, fps=None, detection=False, 
                        preload_video=False, flipud=False, chunk_frames=None, frame_times=None, live=False):
    """ Given a file, detect the input format.

    Arguments:
        input_path: [str] Input file path (e.g. path to a video file).
        config: [Config Struct]

    Keyword arguments:
        beginning_time: [datetime] Datetime of the video beginning. Optional, only can be given for
            video input formats.
        fps: [float] Frames per second, used only for a DFN image. If it's not given, it will be read from 
            the config file.
        detection: [bool] Indicates that the input is used for detection. False by default. This will
                control whether the binning is applied or not. No effect on FF image handle.
        preload_video: [bool] Preload the video file. False by default. This is only used for video files.
        flipud: [bool] Flip the image vertically. False by default.
        chunk_frames: [int] Number of frames to read in a chunk. None by default, in which case the defaults
            will be used specified for each input type.
        frame_times: [str, list, ndarray or dict] The time of every frame (see RMS.Formats.FrameTimes): a JSON
            file or {frame index: datetime} (videos, DFN images), or FT files of the capture or the capture times
            read from them (FF files, videos of the capture). None by default.
        live: [bool] The file is still being written (only .vid files, see InputTypeUWOVid). False by default.

    Return:
        [FrameInterface] The frame interface of the file.
    """

    # Only .vid files can be read while they are being written
    if live and (not input_file.endswith('.vid')):
        raise ValueError('Only .vid files can be read while they are being written: {:s}'.format(input_file))

    # If the given path is a file, look for a single FF file, video files, or vid files
    dir_path, file_name = os.path.split(input_file)

    # Check if a single FF file was given
    if validFFName(file_name) or validFRName(file_name):

        # Init the image handle for FF a single FF file
        img_handle = InputTypeFRFF(input_file, config, single_ff=True, frame_times=frame_times)
        img_handle.ncols = config.width
        img_handle.nrows = config.height

    # Check if the given file is a video file
    elif checkIfVideoFile(file_name):

        # Init the image hadle for video files
        img_handle = InputTypeVideo(input_file, config, beginning_time=beginning_time,
                                    detection=detection, preload_video=preload_video, flipud=flipud,
                                    chunk_frames=chunk_frames, frame_times=frame_times)

    # Check if the given file is a frame block file
    elif file_name.lower().endswith('.fblk'):

        img_handle = InputTypeFrameBlock(input_file, config, detection=detection, flipud=flipud,
                                         chunk_frames=chunk_frames)

    # Check if the given files is the UWO .vid format
    elif file_name.endswith('.vid'):

        # Init the image handle for UWO-type .vid files
        img_handle = InputTypeUWOVid(input_file, config, detection=detection, flipud=flipud, 
                                     chunk_frames=chunk_frames, live=live)

    elif config.width == 4912 or config.width == 7360:
        img_handle = InputTypeDFN(input_file, config, beginning_time=beginning_time, fps=fps,
                                  frame_times=frame_times)

    else:
        messagebox(title="Input format error",
                             message="Couldn\'t find the file type given")
        return None

    return img_handle


if __name__ == "__main__":

    import argparse

    import matplotlib.pyplot as plt

    import RMS.ConfigReader as cr

    ### Functions for testing

    ### COMMAND LINE ARGUMENTS

    # Init the command line arguments parser
    arg_parser = argparse.ArgumentParser(description="""Test.""", formatter_class=argparse.RawTextHelpFormatter)

    arg_parser.add_argument('dir_path', metavar='DIRPATH', type=str, nargs=1, \
                            help='Path to data.')

    # Parse the command line arguments
    cml_args = arg_parser.parse_args()

    #########################

    # Load the configuration file
    config = cr.parse(".config")

    # Test creating a fake FF
    nframes = 64
    img_h = 20
    img_w = 20

    # Use determine target dtype based on the generated frames
    target_dtype = np.uint8 if getattr(config, 'bit_depth', 8) <= 8 else np.uint16
    ff = FFMimickInterface(img_h, img_w, target_dtype, res_size=config.background_reservoir_size,
        median_threads=config.median_threads)

    frames = np.random.normal(10000, 500, size=(nframes, img_h, img_w)).astype(np.uint16)

    for frame in frames:
        ff.addFrame(frame.astype(np.uint16))

    ff.finish()

    # Compute real values
    avepixel = np.mean(frames, axis=0)
    stdpixel = np.std(frames, axis=0)

    print('Std mean ff:', np.mean(ff.stdpixel))
    print('Std mean:', np.mean(stdpixel))
    print('Mean diff:', np.mean(stdpixel - ff.stdpixel))
    plt.imshow(stdpixel - ff.stdpixel)
    plt.show()

    print('ave mean ff:', np.mean(ff.avepixel))
    print('ave mean:', np.mean(avepixel))
    print('Mean diff:', np.mean(avepixel - ff.avepixel))
    plt.imshow(avepixel - ff.avepixel)
    plt.show()

    # # Load the appropriate files
    # img_handle = detectInputType(cml_args.dir_path[0], config)

    # chunk_size = 64

    # for i in range(img_handle.total_frames//chunk_size + 1):

    #     first_frame = i*chunk_size

    #     # Load a chunk of frames
    #     ff = img_handle.loadChunk(first_frame=first_frame, read_nframes=chunk_size)

    #     print(first_frame, first_frame + chunk_size)
    #     plt.imshow(ff.maxpixel - ff.avepixel, cmap='gray')
    #     plt.show()

    #     # Show stdpixel
    #     plt.imshow(ff.stdpixel, cmap='gray')
    #     plt.show()

    #     # Show thresholded image
    #     thresh_img = (ff.maxpixel - ff.avepixel) > (1.0*ff.stdpixel + 30)
    #     plt.imshow(thresh_img, cmap='gray')
    #     plt.show()
