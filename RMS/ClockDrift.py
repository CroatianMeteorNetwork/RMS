""" Correction of the frame times for the drift of the camera clock.

The time stamps (PTS) of a video stream are counted by the clock of the camera, which is not steered by anything and
runs too fast or too slow by some 10 parts per million, i.e. by about half a second in a night. The time of the
computer is kept right by NTP, so the drift can be measured with the times at which the frames arrive.

A single arrival time is not precise, but a frame can only arrive late, never early. The smallest difference between
the arrival time and the PTS in a window of several minutes is therefore a steady measure. Only its change since the
start is used, so the times at the beginning of a run and the calibrated camera_latency stay as they are.
"""

from __future__ import print_function, division, absolute_import

from collections import deque

from RMS.Logger import getLogger

# Get the logger from the main module
log = getLogger("rmslogger")


# Length (s) of the window used at the start. The correction begins when it is full
START_WINDOW = 120.0

# Length (s) of the window used later. A longer window is less sensitive to changes of the delay, e.g. at dusk when the
#   exposure and the size of the frames change
TRACKING_WINDOW = 600.0

# Largest change of the correction (s) per frame, i.e. 500 parts per million at 25 FPS. It follows the clock of any
#   camera, and spreads a step of the computer clock over many frames
MAX_CHANGE = 20e-6

# A larger difference (s) than this is not a drift, but a step of one of the clocks. The correction ignores it
MAX_DIFFERENCE = 2.0

# Time between two log messages with the present correction (s)
LOG_INTERVAL = 3600.0


class SlidingMinimum(object):
    def __init__(self, length):
        """ Minimum of the last values. The time per value does not depend on the length of the window.

        Arguments:
            length: [int] Number of values in the window.
        """

        self.length = length
        self.count = 0

        # Index and value of the candidates for the minimum, both increasing
        self.candidates = deque()


    def append(self, value):
        """ Add a value to the window.

        Arguments:
            value: [float] The value.
        """

        # Older values which are not smaller can't be the minimum any more
        while self.candidates and self.candidates[-1][1] >= value:
            self.candidates.pop()

        self.candidates.append((self.count, value))
        self.count += 1

        # Remove the values which have left the window
        while self.candidates[0][0] < self.count - self.length:
            self.candidates.popleft()


    def isFull(self):
        """ Check if the window has as many values as its length.

        Return:
            [bool] True if the window is full.
        """

        return self.count >= self.length


    def minimum(self):
        """ Get the minimum of the values in the window.

        Return:
            [float] The minimum.
        """

        return self.candidates[0][1]


class ClockDrift(object):
    def __init__(self, fps):
        """ Correction of the frame times of one run of the video pipeline for the drift of the camera clock.

        Arguments:
            fps: [float] Frames per second.
        """

        self.start_window = SlidingMinimum(max(2, int(START_WINDOW*fps)))
        self.tracking_window = SlidingMinimum(max(2, int(TRACKING_WINDOW*fps)))

        # Minimum of each window which corresponds to no correction
        self.start_reference = None
        self.tracking_reference = None

        # Present correction (s), which is added to the frame times
        self.correction = 0.0

        # Number of frames between two log messages, and since the last one
        self.log_frames = max(1, int(LOG_INTERVAL*fps))
        self.frames_since_log = 0


    def update(self, stream_time, arrival_time):
        """ Update the correction with a new frame.

        Arguments:
            stream_time: [float] Time of the frame by the clock of the camera, from the start of the run (s).
            arrival_time: [float] Unix time at which the frame arrived at the computer.

        Return:
            [float] Correction to be added to the time of the frame (s).
        """

        delay = arrival_time - stream_time
        self.start_window.append(delay)
        self.tracking_window.append(delay)

        # No correction until the first window is full. Its minimum is the reference
        if not self.start_window.isFull():
            return self.correction

        if self.start_reference is None:
            self.start_reference = self.start_window.minimum()

        # Measure the change of the delay since the reference
        if self.tracking_window.isFull():

            # The minimum of a longer window is lower if the clocks drift apart. The difference goes to the reference,
            #   so the frame times don't jump when the longer window takes over
            if self.tracking_reference is None:
                self.tracking_reference = self.tracking_window.minimum() - self.correction

            measured = self.tracking_window.minimum() - self.tracking_reference

        else:
            measured = self.start_window.minimum() - self.start_reference

        change = measured - self.correction

        # Keep the correction if one of the clocks was set to another time
        if abs(change) > MAX_DIFFERENCE:

            log.warning("Camera clock drift: the clock of the camera or the computer jumped by {:.3f} s, the "
                "correction stays at {:.1f} ms".format(change, 1000*self.correction))

            if self.tracking_window.isFull():
                self.tracking_reference = self.tracking_window.minimum() - self.correction
            else:
                self.start_reference = self.start_window.minimum() - self.correction

        else:
            self.correction += min(max(change, -MAX_CHANGE), MAX_CHANGE)

        self.frames_since_log += 1
        if self.frames_since_log >= self.log_frames:
            self.frames_since_log = 0
            log.info("Camera clock drift: the frame times are corrected by {:.1f} ms".format(1000*self.correction))

        return self.correction
