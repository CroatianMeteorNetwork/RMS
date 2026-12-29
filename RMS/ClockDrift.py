""" Correction of the frame times for the drift of the camera clock.

The time stamps (PTS) of a video stream are counted by the clock of the camera, which is not steered by anything and
runs too fast or too slow by some 10 parts per million, i.e. by about half a second in a night. The time of the
computer is kept right by NTP, so the drift can be measured with the times at which the frames arrive.

A single arrival time is not precise, but a frame can only arrive late, never early. The smallest difference between
the arrival time and the PTS in a window of several minutes is therefore a steady measure. Only its change since the
start is used, so the times at the beginning of a run and the calibrated camera_latency stay as they are.

Some cameras also set their clock from time to time, which moves all later time stamps by up to a second. The smallest
difference changes by the same amount, and this is followed at once.
"""

from __future__ import print_function, division, absolute_import

from collections import deque

import numpy as np

from RMS.Logger import getLogger

# Get the logger from the main module
log = getLogger("rmslogger")


# Length (s) of the window used at the start, and to measure the size of a jump of the time stamps. The correction
#   begins when it is full
START_WINDOW = 120.0

# Length (s) of the window used later. A longer window is less sensitive to changes of the delay, e.g. at dusk when the
#   exposure and the size of the frames change
TRACKING_WINDOW = 600.0

# Largest change of the correction (s) per frame, i.e. 500 parts per million at 25 FPS. It follows the clock of any
#   camera, and spreads a step of the computer clock over many frames
MAX_CHANGE = 20e-6

# A larger difference (s) than this is not a drift, but a step of one of the clocks. The correction ignores it
MAX_DIFFERENCE = 2.0

# Smallest jump of the time stamps (s) which is followed at once. The camera may have set its clock if the time between
#   two frames differs from the frame rate by more than this. If frames are missing instead, the delay stays the same
MIN_JUMP = 0.05

# The size of a jump is measured when the delay stays the same within STEADY_DELAY (s) for JUMP_WINDOW (s). Older
#   versions of GStreamer bring the time stamps back to the clock of the computer in half a minute after a jump
JUMP_WINDOW = 5.0
STEADY_DELAY = 0.01

# Longest time (s) for which the size is measured. If frames are missing as well, a jump back looks like a busy network,
#   and it is only followed if the delay stays the same for the whole time
STEADY_WINDOW = 60.0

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


    def shift(self, change):
        """ Add a number to all values in the window.

        Arguments:
            change: [float] The number.
        """

        self.candidates = deque((index, value + change) for index, value in self.candidates)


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

        # Correction of the last frame with an arrival time (s). It is different while the size of a jump is measured
        self.frame_correction = 0.0

        # Time between two frames (s), time of the last frame by the camera clock, and number of frames without an
        #   arrival time since then
        self.frame_interval = 1.0/fps
        self.last_stream_time = None
        self.frames_skipped = 0

        # Delays of the frames after a possible jump of the time stamps, None if there was none. They are not used for
        #   the drift until the size of the jump is known
        self.jump_delays = None
        self.moved_back = False
        self.second_frames = max(1, int(round(fps)))
        self.jump_frames = max(2, int(JUMP_WINDOW*self.second_frames))
        self.steady_frames = max(2, int(STEADY_WINDOW*self.second_frames))

        # Number of frames between two log messages, and since the last one
        self.log_frames = max(1, int(LOG_INTERVAL*fps))
        self.frames_since_log = 0


    def update(self, stream_time, arrival_time):
        """ Update the correction with a new frame.

        Arguments:
            stream_time: [float] Time of the frame by the clock of the camera, from the start of the run (s).
            arrival_time: [float] Unix time at which the frame arrived at the computer, None if it is not known.

        Return:
            [float] Correction to be added to the time of the frame (s).
        """

        # A frame without an arrival time gets the present correction, so the times don't jump
        if arrival_time is None:
            self.frames_skipped += 1
            return self.correction

        delay = arrival_time - stream_time

        # Keep the delays after a possible jump of the time stamps apart until its size is known
        self.checkForJump(stream_time)
        if self.jump_delays is None:
            self.start_window.append(delay)
            self.tracking_window.append(delay)
        else:
            self.jump_delays.append(delay)
            self.followJump()

        self.followDrift()

        # Use the arrival time until the size of a jump is known. A frame can't arrive early, and all frames seem to
        #   arrive late if the time stamps moved back
        correction = self.correction
        if self.jump_delays is not None:

            change = delay - self.start_window.minimum()
            if (change < -MIN_JUMP) or (self.moved_back and (change > MIN_JUMP)):
                correction += change

        self.frame_correction = correction

        return correction


    def followDrift(self):
        """ Change the correction slowly to the present drift of the camera clock. """

        # No correction until the first window is full. Its minimum is the reference
        if not self.start_window.isFull():
            return None

        if self.start_reference is None:
            self.start_reference = self.start_window.minimum() - self.correction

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


    def checkForJump(self, stream_time):
        """ Check if the time stamps may have jumped. The time since the last frame doesn't match the frame rate then.

        Arguments:
            stream_time: [float] Time of the frame by the clock of the camera, from the start of the run (s).
        """

        expected_time = None
        if self.last_stream_time is not None:
            expected_time = self.last_stream_time + (self.frames_skipped + 1)*self.frame_interval

        self.last_stream_time = stream_time
        self.frames_skipped = 0

        # There has to be some video before the jump to compare to
        if (expected_time is None) or (self.start_window.count < self.jump_frames):
            return None

        # The time stamps moved back. This also ends a measurement which began with a few wrong time stamps
        if stream_time - expected_time < -MIN_JUMP:

            if self.jump_delays is not None:
                self.addDelays(self.jump_delays, self.start_window.minimum())

            self.jump_delays = []
            self.moved_back = True

        # The time stamps jumped ahead, or frames are missing
        elif (stream_time - expected_time > MIN_JUMP) and (self.jump_delays is None):
            self.jump_delays = []
            self.moved_back = False


    def followJump(self):
        """ Change the correction at once by the size of a jump of the time stamps, when it is known. """

        smallest_delay = self.start_window.minimum()
        jump = self.measureJump(smallest_delay)

        if jump is None:
            return None

        if jump != 0:

            # The delays from before the jump change by the same amount, to go on with the drift
            self.correction += jump
            self.start_window.shift(jump)
            self.tracking_window.shift(jump)

            log.info("Camera clock drift: the time stamps of the camera jumped by {:.1f} ms, the frame times are now "
                "corrected by {:.1f} ms".format(-1000*jump, 1000*self.correction))

        # The first delays after the jump are left out, in which it was not steady yet
        self.addDelays(self.jump_delays[-self.jump_frames:], smallest_delay + jump)
        self.jump_delays = None


    def measureJump(self, smallest_delay):
        """ Measure the change of the delay after a possible jump of the time stamps.

        Arguments:
            smallest_delay: [float] Smallest delay before the jump (s).

        Return:
            [float] Change of the delay by the jump (s), 0 if there was no jump, or None if it is not known yet.
        """

        # Check once per second
        count = len(self.jump_delays)
        if (count < self.jump_frames) or (count%self.second_frames != 0):
            return None

        # Take the smallest delay of every second, and measure the jump from the last ones
        smallest = [min(self.jump_delays[i:i + self.second_frames]) for i in range(0, count, self.second_frames)]
        last = smallest[-(self.jump_frames//self.second_frames):]
        jump = float(np.median(last)) - smallest_delay

        # The delay is the same as before if frames were missing, but the time stamps did not jump
        steady = np.ptp(last) < STEADY_DELAY
        if steady and (abs(jump) <= MIN_JUMP):
            return 0

        # The delay is smaller after a jump ahead, and larger after a jump back
        if steady and ((jump < 0) or self.moved_back):
            return jump

        if count < self.steady_frames:
            return None

        # On a busy network the delay is larger, and it changes all the time
        if (jump > 0) and (np.ptp(np.percentile(smallest, [10, 90])) > STEADY_DELAY):
            return 0

        return jump if abs(jump) > MIN_JUMP else 0


    def addDelays(self, delays, smallest_delay):
        """ Add delays to the windows. A frame can't arrive early, so the time stamps of those which seem to are wrong,
            and they are left out.

        Arguments:
            delays: [list] Delays of the frames (s).
            smallest_delay: [float] Smallest delay of the right time stamps (s).
        """

        for delay in delays:
            if delay > smallest_delay - STEADY_DELAY:
                self.start_window.append(delay)
                self.tracking_window.append(delay)
