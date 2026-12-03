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


import os
import sys
import traceback
import time
import datetime
import multiprocessing
import signal
from math import floor
import numpy as np
import cv2


from RMS.VideoExtraction import Extractor
from RMS.Formats import FFfile, FFStruct
from RMS.Formats import FieldIntensities
from RMS.Logger import getLogger, getLoggingQueue, initChildProcess, flushChildLogging, \
    LOG_CHILD_EXIT_FLUSH_TIMEOUT
from RMS.Misc import UTCFromTimestamp, frameBufferShape, AtomicFlag, stableDoubleRead, setParentDeathSignal, \
    exitIfParentGone, startParentWatch
from RMS.Routines.Image import saveImage

# Import Cython functions
import pyximport
pyximport.install(setup_args={'include_dirs':[np.get_include()]})
from RMS.CompressionCy import compressFrames


# Get the logger from the main module
log = getLogger("rmslogger")


def blockToCompress(start_time1, start_time2, exit_time=None):
    """ Choose the frame buffer to compress next.

    Arguments:
        start_time1: [float] Start time of the block in the first buffer: > 0 when the block is ready, 0 while
            the buffer is being filled, -1 while it is being compressed.
        start_time2: [float] Same for the second buffer.

    Keyword arguments:
        exit_time: [float] Time of the stop request, None (by default) if the compression is not stopping. When
            stopping, only the blocks which started before the request are compressed, the oldest first.

    Return:
        [int] 1 or 2 for the buffer to compress, None if no block is to be compressed.
    """

    # Normal operation: take whichever block is ready
    if exit_time is None:

        if start_time1 > 0:
            return 1

        if start_time2 > 0:
            return 2

        return None

    # Stopping: only the blocks captured before the stop request belong to this compressor, a newer one is
    #   left for the compressor which takes over
    candidates = [(start_time, buffer_index) for buffer_index, start_time
        in ((1, start_time1), (2, start_time2)) if 0 < start_time < exit_time]

    if not candidates:
        return None

    return min(candidates)[1]


def stopAction(start_time1, start_time2, exit_time):
    """ Decide what the compression does after it was asked to stop.

    The capture may keep running (e.g. when the next night is started right away), so the buffers are not
    expected to both become empty: a block which started before the stop request is compressed, and the
    compression exits as soon as nothing older than the request is waiting.

    Arguments:
        start_time1: [float] Start time of the block in the first buffer (see blockToCompress).
        start_time2: [float] Same for the second buffer.
        exit_time: [float] Time of the stop request.

    Return:
        [str] 'compress' to compress a waiting block first, 'exit' if nothing is left to compress, 'wait' if
            a block is still being compressed.
    """

    # A block from before the stop request is still waiting
    if blockToCompress(start_time1, start_time2, exit_time=exit_time) is not None:
        return 'compress'

    # Nothing is waiting (buffers being filled), or only newer blocks which the next compressor takes
    if (start_time1 >= 0) and (start_time2 >= 0):
        return 'exit'

    return 'wait'



class Compressor(multiprocessing.Process):
    """Compress list of numpy arrays (video frames).

        Output is in Four-frame Temporal Pixel (FTP) format. See the Jenniskens et al., 2011 paper about the
        CAMS project for more info.

    """

    running = False
    
    def __init__(self, data_dir, array1, start_time1, array2, start_time2, config, detector=None):
        """

        Arguments:
            array1: multiprocessing.Array base for the first frame buffer (the numpy
                view is rebuilt per-process via frameBufferShape - see RMS.Misc)
            start_time1: float in shared memory that holds time of first frame in array1
            array2: multiprocessing.Array base for the second frame buffer
            start_time2: float in shared memory that holds time of first frame in array2
            config: configuration class

        Keyword arguments:
            detector: [Detector object] Handle to Detector object used for running star extraction and
                meteor detection.

        """
        
        super(Compressor, self).__init__()
        
        self.data_dir = data_dir
        # array1/array2 are multiprocessing.Array BASE objects (picklable across forkserver/spawn).
        # The numpy views over them are rebuilt in run() so they stay backed by the same shared
        # memory the capture process writes into; a numpy view passed here would pickle by value.
        self.array1_base = array1
        self.array2_base = array2
        self.array1 = None
        self.array2 = None
        self.start_time1 = start_time1
        self.start_time2 = start_time2
        self.config = config

        self.detector = detector

        # Lock-free flags: these are set/polled across processes and must never be able to
        # deadlock, even if a process sharing them is killed (see AtomicFlag)
        self.exit = AtomicFlag()

        # Time of the stop request, set before the exit flag. The blocks which started before it are still
        #   compressed by this compressor, the newer ones are left to the next one
        self.exit_time = multiprocessing.Value('d', 0.0, lock=False)

        # Lock-free flag: an mp.Event deadlocks if a process sharing it is OOM-killed while
        # holding its internal semaphore (see AtomicFlag). Only .set()/.is_set() are used here.
        self.run_exited = AtomicFlag()

        # Grab the logging queue on the parent side so the child can re-attach logging
        # under the 'forkserver'/'spawn' start methods (handlers are not inherited there)
        self.logging_queue = getLoggingQueue()

        # PID of the logical parent, recorded here because __init__ runs in the parent. The compression stops
        #   when the parent is gone (see run())
        self.parent_pid = os.getpid()


    def compress(self, frames):
        """ Compress frames to the FTP-compatible array and extract sums of intensities per every field.

        NOTE: The standard deviation calculation is performed in a non-standard way due to performance 
            concerns. The end result is the same as a proper calculation due to the usage of low-precision
            8-bit unsigned integers, so the difference does not matter.
        
        Arguments:
            frames: [3D ndarray] grayscale frames stored as 3d numpy array
        
        Return:
            [3D ndarray]: in format: (N, y, x) where N is a member of [0, 1, 2, 3]

        """
        
        # Run cythonized compression
        ftp_array, fieldsum = compressFrames(frames, self.config.deinterlace_order)

        return ftp_array, fieldsum
    


    def saveFF(self, arr, startTime, N):
        """ Write metadata and data array to FF file and return filenames for FF and FS files
        
        Arguments:
            arr: [3D ndarray] 3D numpy array in format: (N, y, x) where N is [0, 4)
            startTime: [float] seconds and fractions of a second from epoch to first frame
            N: [int] frame counter (ie. 0000512)
        """
        
        # Generate the name for the file
        date_string = time.strftime("%Y%m%d_%H%M%S", time.gmtime(startTime))

        # Calculate microseconds and milliseconds
        micros = int((startTime - floor(startTime))*1000000)
        millis = int((startTime - floor(startTime))*1000)
        

        filename_millis = str(self.config.stationID).zfill(3) +  "_" + date_string + "_" + str(millis).zfill(3) \
            + "_" + str(N).zfill(7)
        
        filename_micros = str(self.config.stationID).zfill(3) +  "_" + date_string + "_" + str(micros).zfill(6) \
            + "_" + str(N).zfill(7)

        ff = FFStruct.FFStruct()
        ff.array = arr
        ff.nrows = arr.shape[1]
        ff.ncols = arr.shape[2]
        ff.nbits = self.config.bit_depth
        ff.nframes = 256
        ff.first = N + 256
        ff.camno = self.config.stationID
        ff.fps = self.config.fps

        if sys.version_info[0] == 2:
            # Python 2 code
            dt = UTCFromTimestamp.utcfromtimestamp(startTime)
            ff.starttime = dt.strftime('%Y-%m-%dT%H:%M:%S.%fZ')

        else:
            # Python 3 code
            dt = UTCFromTimestamp.utcfromtimestamp(startTime)
            ff.starttime = dt.isoformat(timespec='microseconds')
        
        # Write the FF file
        FFfile.write(ff, self.data_dir, filename_millis, fmt=self.config.ff_format,
                     compress=self.config.hdu_compress)
        
        return filename_millis, filename_micros


    def saveLiveJPG(self, array, startTime):
        """ Save a live.jpg file to the data directory with the latest compressed image. """


        # Name of the file
        live_name = 'live.jpg'

        # Generate the name for the file
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(startTime))

        maxpixel, _, _, _ = np.split(array, 4, axis=0)
        maxpixel = np.array(maxpixel[0])

        # Draw text to image
        font = cv2.FONT_HERSHEY_SIMPLEX
        text = self.config.stationID + " " + timestamp + " UTC"
        cv2.putText(maxpixel, text, (10, maxpixel.shape[0] - 6), font, 0.4, (255, 255, 255), 1, \
            cv2.LINE_AA)

        # Save the labelled image to disk
        try:
            # Save the file to disk
            saveImage(os.path.join(self.config.data_dir, live_name), maxpixel)
        except:
            log.error("Could not save {:s} to disk!".format(live_name))
    


    def stop(self):
        """ Stop compression.
        """

        # Remember when the stop was requested, then ask the compression to stop
        self.exit_time.value = time.time()
        self.exit.set()
        log.debug('Compression exit flag set')

            
        log.debug('Joining compression...')


        t_beg = time.time()

        # Wait until everything is done
        while not self.run_exited.is_set():
            
            time.sleep(0.01)

            # Do not wait more than a minute, just terminate the compression thread then
            if (time.time() - t_beg) > 60:
                log.debug('Waited more than 60 seconds for compression to end, killing it...')
                break

        log.debug('Compression joined!')

        # A compressor which has not finished within the wait gets a few more seconds before it is terminated,
        #   and if it finishes in them, it still gets the time for its log flush below. There is no interrupt
        #   step: the compressor ignores SIGINT (initChildProcess), so an interrupt would only delay the stop
        if (not self.run_exited.is_set()) and self.is_alive():
            self.join(5)

        # A compressor which finished its work may still be writing out its last log records. Killing it in the
        #   middle of a write would leave the logging queue's shared write lock taken for good and wedge the logging
        #   of every other process, so it gets as long as its flush may take (the flush gives up by itself once the
        #   queue was abandoned, or at its time limit)
        if self.run_exited.is_set() and self.is_alive():
            self.join(LOG_CHILD_EXIT_FLUSH_TIMEOUT + 5)

        # If the process still did not exit, terminate it
        if self.is_alive():
            log.warning("Compression process still alive, forcing termination")
            try:
                self.terminate()

            except ProcessLookupError:
                log.info("Compression process already terminated")
            except Exception as e:
                log.error("Terminating the compression process failed: {}".format(e))

            # A bare join() would hang forever on a process that ignores SIGTERM -
            # bound the wait and escalate to SIGKILL (review finding)
            self.join(5)

            if self.is_alive():
                log.warning("Compression process survived terminate, sending SIGKILL...")
                try:
                    os.kill(self.pid, signal.SIGKILL)
                except (OSError, AttributeError):
                    pass

            # Reap the zombie (returns at once if it is already dead). Bounded: a process stuck in
            #   uninterruptible I/O survives even SIGKILL until the I/O completes, and an unbounded join would
            #   wedge the capture shutdown on it, so the process is left behind instead
            self.join(5)
            if self.is_alive():
                log.warning("Compression process survived SIGKILL (stuck in uninterruptible I/O?), "
                    "leaving it without joining")

        # A compressor which was never started has nothing to reap (join() would raise)
        elif self.pid is None:
            log.debug("Compression process was never started, nothing to reap")

        else:
            # Process is not alive but may not have been joined yet - reap it
            log.debug("Compression process not alive, joining to reap resources")
            self.join(timeout=5)

        # Return the detector and live viewer objects because they were updated in this namespace
        return self.detector
    


    def start(self):
        """ Start compression.
        """
        
        super(Compressor, self).start()
    


    def run(self):
        """ Retrieve frames from list, convert, compress and save them.
        """

        # Die with the parent: an orphaned compressor would keep running after StartCapture was killed,
        #   next to the compressor of the restarted instance
        death_signal = setParentDeathSignal()

        # Re-establish logging and signal handling in the child (no-op under 'fork')
        initChildProcess(self.logging_queue, self.config)

        # Exit if the parent died before the death signal was armed, and keep watching the parent where the
        #   death signal does not see it (forkserver). The block in hand is compressed and saved before the
        #   normal exit, so the grace is longer
        exitIfParentGone(self.parent_pid, 'Compressor')
        startParentWatch(self.parent_pid, 'Compressor', self.exit, death_signal=death_signal, grace=45.0)

        # Rebuild numpy views over the shared frame buffers in this process. Under forkserver/spawn
        # the views cannot be inherited, so build them here from the shared multiprocessing.Array
        # base objects - this is the same shared memory the capture process writes frames into.
        frame_buffer_shape = frameBufferShape(self.config)
        self.array1 = np.ctypeslib.as_array(self.array1_base.get_obj()).reshape(frame_buffer_shape)
        self.array2 = np.ctypeslib.as_array(self.array2_base.get_obj()).reshape(frame_buffer_shape)

        n = 0
        exit_wait_start = None
        
        # Repeat until the compressor is killed from the outside
        while True:

            # Graceful exit: the blocks captured before the stop request are compressed first, then the loop
            #   exits without waiting for the capture to stop (it may go on into the next night)
            stopping = self.exit.is_set()
            if stopping:

                # Start timeout counter on first exit request
                if exit_wait_start is None:
                    exit_wait_start = time.time()
                    log.info("Finishing the compression before exit...")

                # Force exit after 30 seconds
                elif time.time() - exit_wait_start > 30:
                    log.warning("Forced exit after 30s timeout - frames may be lost")
                    break

                action = stopAction(stableDoubleRead(self.start_time1), stableDoubleRead(self.start_time2),
                    stableDoubleRead(self.exit_time))

                if action == 'exit':
                    break

                # Sleep briefly to avoid busy-waiting while a block is still being compressed
                if action == 'wait':
                    time.sleep(0.1)
                    continue

            # Block until frames are available
            while (self.start_time1.value == 0) and (self.start_time2.value == 0):

                # Exit function if process was stopped from the outside
                if self.exit.is_set():

                    log.debug('Compression run exit')

                    self.run_exited.set()

                    # os._exit() skips the logging queue's feeder thread, so push the buffered records out
                    #   first or the last ones never reach the log (stop() waits for the flush)
                    flushChildLogging()
                    os._exit(0)

                time.sleep(0.1)

                

            t = time.time()

            
            buffer_one = True

            # Stable reads: the 0 -> t transition of these lock-free doubles can
            # tear on 32-bit ARM and a torn value passes the > 0 gate with a
            # timestamp wrong by up to ~1024 s (review finding)
            start_time1_val = stableDoubleRead(self.start_time1)
            start_time2_val = stableDoubleRead(self.start_time2)

            # Pick the block to compress, when stopping only one which started before the stop request
            buffer_index = blockToCompress(start_time1_val, start_time2_val,
                exit_time=(stableDoubleRead(self.exit_time) if stopping else None))

            if buffer_index == 1:

                # Retrieve time of first frame
                startTime = float(start_time1_val)

                # Copy frames
                frames = self.array1

                # Tell the capture thread to wait until the compression is completed by setting this to -1
                self.start_time1.value = -1
                buffer_one = True

            elif buffer_index == 2:

                # Retrieve time of first frame
                startTime = float(start_time2_val)

                # Copy frames
                frames = self.array2

                # Tell the capture thread to wait until the compression is completed
                self.start_time2.value = -1
                buffer_one = False

            else:

                # Wait until data is available
                log.debug("Compression waiting for frames...")
                time.sleep(0.1)
                continue

            
            log.debug("Compressing frame block with start time at: {:s}".format(str(startTime)))

            #log.debug("memory copy: " + str(time.time() - t) + "s")
            t = time.time()
            
            
            # Run the compression
            compressed, field_intensities = self.compress(frames)

            # Once the compression is done, tell the capture thread to keep filling the buffer
            if buffer_one:
                self.start_time1.value = 0

            else:
                self.start_time2.value = 0


            # Cut out the compressed frames to the proper size
            compressed = compressed[:, :self.config.height, :self.config.width]
            
            log.info("Compression time: {:.3f} s".format(time.time() - t))
            t = time.time()
            
            # Save the compressed image
            filename_millis, filename_micros = self.saveFF(compressed, startTime, n*256)
            n += 1
            
            log.info("Saving time: {:.3f} s".format(time.time() - t))


            # Save a live.jpg file to the data directory
            if self.config.live_jpg:
                log.debug("Saving live jpg")
                self.saveLiveJPG(compressed, startTime)


            # Save the extracted intensities per every field
            FieldIntensities.saveFieldIntensitiesBin(field_intensities, self.data_dir, filename_micros)

            # Run the extractor on the LIVE ping-pong buffer (fixed memory: no per-block
            # copy). With two buffers the extractor has at most about one block before
            # capture, having filled the other buffer, wraps back and starts overwriting
            # this one - and less than that in practice, since the handshake was released
            # (start_time -> 0) and the FF/JPG/intensities saved above before we get here.
            # A normal-night extraction finishes inside that window; a slow one (noisy sky,
            # long find3DLines) can outrun it, and then capture overwrites the block
            # mid-read and that single FR clip is corrupted. That is the original pre-#935
            # behavior, kept deliberately: on memory-limited Raspberry Pis a rare lost
            # fireball clip is cheaper than a per-block snapshot copy, and FF files and
            # detection are unaffected. Pass the mp.Array BASE, not a numpy view - the base
            # crosses the process boundary by handle under 'fork' and 'forkserver'/'spawn'
            # alike, while a view would be pickled by value (~236 MB, stalling compression
            # and spiking RSS).
            if self.config.enable_fireball_detection:
                frames_base = self.array1_base if buffer_one else self.array2_base
                extractor = Extractor(self.config, self.data_dir)
                extractor.start(frames_base, frames.shape, compressed, filename_millis)

                log.debug('Extractor started for: ' + filename_millis)


            # Fully format the filename (this could not have been done before as the extractor has to add
            # the FR prefix to the given file name)
            filename = "FF_" + filename_millis + "." + self.config.ff_format


            # Run the detection on the file, if the detector handle was given
            if self.detector is not None:

                # Add the file to the detector queue
                self.detector.addJob([self.data_dir, filename, self.config])
                log.debug('Added file for detection: {:s}'.format(filename))



        log.debug('Compression run exit')

        time.sleep(1.0)
        self.run_exited.set()

        # os._exit() below skips the logging queue's feeder thread, so push the buffered records out first
        #   or the last ones of the night never reach the log (stop() waits for the flush)
        flushChildLogging()

        # Force-exit the process. The forked QueuedPool Manager proxy threads
        # hold open socket connections that survive even after dropping all
        # Python references. os._exit() is the only reliable way to terminate
        # the process without waiting for those threads.
        os._exit(0)


