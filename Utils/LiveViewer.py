""" Monitors a given directory for FF files, and shows them on the screen as new ones get created. It can
    also do slideshows, and it has the windows which are open day and night during the continuous capture.
"""

from __future__ import print_function, division, absolute_import


import os
import signal
import sys
import time
import multiprocessing

import cv2
import numpy as np
from PIL import Image
from PIL import ImageFont
from PIL import ImageDraw
# tkinter import that works on both Python 2 and 3
try:
    import tkinter
except:
    import Tkinter as tkinter

from RMS.Formats.FFfile import read as readFF
from RMS.Logger import getLogger, getLoggingQueue, initChildProcess
from RMS.Misc import AtomicFlag, setParentDeathSignal, exitIfParentGone, startParentWatch
from RMS.Formats.FFfile import validFFName
from RMS.Routines.Image import loadImage


# Get the logger from the main module
log = getLogger("rmslogger")


# Longest time without a look at the exit flag (s). The windows react to the mouse in the meantime
PAUSE_STEP = 0.5

# Time between two looks for a newer night with detections (s)
NIGHT_CHECK_INTERVAL = 60.0

# How long a stopped viewer gets to end by itself, and then after each stronger signal (s)
STOP_TIMEOUT = 5.0
KILL_TIMEOUT = 2.0


# Load the default font
PIL_FONT = ImageFont.load_default()



def drawText(img_arr, img_text):
    """ Draws text on the image represented as a numpy array.
    """

    # Convert the array to PIL image
    im = Image.fromarray(np.uint8(img_arr))
    im = im.convert('RGB')
    draw = ImageDraw.Draw(im)

    # Draw the text on the image, in the upper left corner
    draw.text((0, 0), img_text, (255,255,0), font=PIL_FONT)
    draw = ImageDraw.Draw(im)

    # Convert the type of the image to grayscale, with one color
    try:
        if len(img_arr[0][0]) != 3:
            im = im.convert('L')
    except:
        im = im.convert('L')

    im = np.array(im)
    del draw

    return im


class LiveViewer(multiprocessing.Process):
    def __init__(self, dir_path, image=False, slideshow=False, slideshow_pause=2.0, banner_text="", \
        update_interval=5.0, station_id=None, geometry=None):
        """ Monitors a given directory for FF files, and shows them on the screen as new ones get created. It can
            also do slideshows. 

        Arguments:
            dir_path: [str] Directory to monitor for new FF files.
            
        Keyword arguments:
            image: [bool] Monitor a single image file and show on the screen as it updates.
            slideshow: [bool] Start a slide show instead of monitoring the folder for new files.
            slideshow_pause: [float] Number of seconds between slideshow updated. 2 by default.
            banner_text: [str] Banner text that will be shown on the screen.
            update_interval: [float] Number of seconds for checking the given directory for new files.
            station_id: [str] If given, dir_path is the directory with the archived nights, and the slideshow
                always shows the latest night of this station which has FF files. None by default.
            geometry: [tuple] Place and size of the window on the screen (x, y, width, height) in pixels. The
                window can then be resized with the mouse. None by default, the window has the size of the image
                and is in the upper left corner.
        """

        super(LiveViewer, self).__init__()

        self.dir_path = dir_path

        self.image = image
        self.slideshow = slideshow
        self.slideshow_pause = slideshow_pause
        self.banner_text = banner_text
        self.update_interval = update_interval
        self.station_id = station_id
        self.geometry = geometry

        self.exit = AtomicFlag()

        self.first_image = True

        # __init__ runs in the parent. The child needs its PID to notice that it is gone, and the logging queue to
        #   log (neither is inherited with every start method)
        self.parent_pid = os.getpid()
        self.logging_queue = getLoggingQueue()


    def pause(self, pause_time):
        """ Wait with the window working in the meantime. Ends at once if the viewer should stop, or if a key is
            pressed in the window, which shows the next image.

        Arguments:
            pause_time: [float] Time to wait (s).
        """

        time_end = time.monotonic() + pause_time

        while not self.exit.is_set():

            time_step = time.monotonic()
            step = min(PAUSE_STEP, time_end - time_step)
            if step <= 0:
                break

            # Nothing was shown yet, so there is no window to take care of
            if self.first_image:
                time.sleep(step)
                continue

            if cv2.waitKey(max(1, int(1000*step))) != -1:
                break

            # Without a window (closed with the mouse) OpenCV does not wait
            time.sleep(max(0, step - (time.monotonic() - time_step)))



    def updateImage(self, img, text, pause_time, banner_text=""):
        """ Update the image on the screen. 
        
        Arguments:
            img: [2D ndarray] Image to show on the screen as a numpy array.
            text: [str] Text that will be printed on the image.
        """

        img = drawText(img, text)

        if not banner_text:
            banner_text = "LiveViewer"

        # The window with a given size scales the image, and does not get the size of the image. It has no toolbar,
        #   which would take away a good part of a small window
        if self.geometry is not None:
            cv2.namedWindow(banner_text, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO | cv2.WINDOW_GUI_NORMAL)

        # Update the image on the screen
        cv2.imshow(banner_text, img)

        # If this is the first image, move it to its place, the upper left corner by default. Afterwards the window
        #   stays where the operator puts it
        if self.first_image:

            if self.geometry is None:
                cv2.moveWindow(banner_text, 0, 0)

            else:
                x, y, width, height = self.geometry
                cv2.resizeWindow(banner_text, width, height)
                cv2.moveWindow(banner_text, x, y)

            self.first_image = False


        self.pause(pause_time)


    def startSlideshow(self):
        """ Start a slideshow. 
        """

        # Make a list of FF files in the given directory
        ff_list = [file_name for file_name in sorted(os.listdir(self.dir_path)) if validFFName(file_name)]

        # Exit if no FF files were found
        if not ff_list:
            print("No FF files in the given directory to use for a slideshow!")
            self.exit.set()
            return None

        # Go through the list of FF files and show them on the screen
        first_run = True
        while not self.exit.is_set():
            for ff_name in ff_list:

                # Stop the loop if the slideshow should stop
                if self.exit.is_set():
                    break

                # Load the FF file
                ff = readFF(self.dir_path, ff_name, verbose=False)
                text = ff_name

                # If the FF files was loaded, show the maxpixel
                if ff is not None:
                    img = ff.maxpixel

                else:

                    # If an FF files could not be loaded on the first run, show an empty image
                    if first_run:
                        img = np.zeros((720, 1280))
                        text = "The FF file {:s} could not be loaded.".format(ff_name)

                    # Otherwise, just wait one more pause interval
                    else:
                        time.sleep(self.slideshow_pause)
                        continue


                # Update the image on the screen
                self.updateImage(img, text, self.slideshow_pause, banner_text=self.banner_text)

                first_run = False



    def findLatestNight(self):
        """ Find the latest archived night of the station which has FF files.

        Return:
            (night_dir, ff_list): [tuple]
                - night_dir: [str] Path to the directory of the night, None if there is no such night.
                - ff_list: [list] Sorted names of its FF files.
        """

        night_names = [name for name in os.listdir(self.dir_path) if name.startswith(self.station_id)]

        # The names have the date and time, so the latest night is the last one
        for night_name in sorted(night_names, reverse=True):

            night_dir = os.path.join(self.dir_path, night_name)

            # Not a directory, not readable, or deleted just now
            try:
                ff_list = sorted([name for name in os.listdir(night_dir) if validFFName(name)])
            except OSError:
                continue

            if ff_list:
                return night_dir, ff_list

        return None, []


    def showLatestNight(self):
        """ Show a slideshow of the latest archived night which has FF files, and go on with the next night as soon
            as it is there. Runs until the viewer is stopped.
        """

        night_dir, ff_list = None, []
        ff_index = 0
        ff_shown = None
        time_checked = None

        # FF files of the night which could not be read, each is logged once
        unreadable = set()

        while not self.exit.is_set():

            # Look for a newer night, and for files which were added to this one, while it was still being archived
            if (time_checked is None) or (time.monotonic() - time_checked >= NIGHT_CHECK_INTERVAL):

                time_checked = time.monotonic()
                night_dir_prev = night_dir

                # If the disk cannot be read at the moment, the slideshow goes on with what it has
                try:
                    night_dir, ff_list = self.findLatestNight()
                except OSError as e:
                    log.warning("LiveViewer: could not look for the archived nights: {}".format(repr(e)))

                # A new night starts with its first detection
                if night_dir != night_dir_prev:
                    ff_index = 0
                    unreadable = set()

            # Show the next detection. A single one is on the screen already
            if ff_list:

                ff_name = ff_list[ff_index%len(ff_list)]
                ff_index += 1
                ff_path = os.path.join(night_dir, ff_name)

                if ff_path != ff_shown:

                    # Without a memory map a file which is cut short cannot end the process
                    try:
                        img = np.array(readFF(night_dir, ff_name, verbose=False, memmap=False).maxpixel)
                        if img.ndim != 2:
                            raise ValueError("no maxpixel in the file")

                    except Exception as e:
                        img = None
                        if ff_name not in unreadable:
                            unreadable.add(ff_name)
                            log.warning("LiveViewer: could not read {:s}: {}".format(ff_path, repr(e)))

                    if img is not None:
                        ff_shown = ff_path
                        self.updateImage(img, ff_name, self.slideshow_pause, banner_text=self.banner_text)
                        continue

            self.pause(self.slideshow_pause)


    def monitorDir(self):
        """ Monitor the given directory and show new FF files on the screen. """

        # Create a list of FF files in the given directory
        ff_list = []


        showing_empty = False

        # Repeat until the process is killed from the outside
        while not self.exit.is_set():

            # Monitor the given folder for new FF files
            new_ffs = [file_name for file_name in sorted(os.listdir(self.dir_path)) \
                if validFFName(file_name) and (file_name not in ff_list)]


            # If there are no FF files in the directory, show an empty image
            if (not len(ff_list)) and (not len(new_ffs)) and (not showing_empty):
                text = "No FF files found in the given directory as of yet: {:s}".format(self.dir_path)
                img = np.zeros((720, 1280))
                showing_empty = None


            # If there are new FF files, update the image
            if len(new_ffs):

                new_ff = new_ffs[-1]
                text = new_ff

                # Load the new FF
                ff = readFF(self.dir_path, new_ff, verbose=False)

                if ff is not None:
                    img = ff.maxpixel

                else:
                    time.sleep(self.update_interval)
                    continue

                showing_empty = False

                # Add new FF files to the list
                ff_list += new_ffs

            # If there are no FF files, wait
            else:
                if showing_empty is not None:
                    time.sleep(self.update_interval)
                    continue


            if showing_empty is not True:
                self.updateImage(img, text, self.update_interval, banner_text=self.banner_text)


            # Set the proper flag if not showing any FF files
            if showing_empty is None:
                showing_empty = True


    def imageState(self):
        """ Get the state of the image file, which differs after the file was replaced or changed.

        Return:
            [tuple] Modification time, size and inode of the file, None if there is no file.
        """

        try:
            state = os.stat(self.dir_path)
        except OSError:
            return None

        return state.st_mtime, state.st_size, state.st_ino


    def showImage(self):
        """ Show one image file on the screen and refresh it when the file changes. """

        # Repeat until the process is killed from the outside
        first_run = True
        state_shown = None
        while not self.exit.is_set():

            # The state is taken before the image is loaded, so a change in between is seen the next time
            state = self.imageState()

            # Leave the last image on the screen until there is a new one
            if (not first_run) and ((state is None) or (state == state_shown)):
                self.pause(self.update_interval)
                continue

            # Load the image. OpenCV shows colour images in the BGR order
            try:
                img = loadImage(self.dir_path, flatten=0)
                if img.ndim == 3:
                    img = img[:, :, 2::-1]
                text = ""

            except Exception:
                img = np.zeros((720, 1280), dtype='uint8')
                text = "The image {:s} could not be loaded.".format(self.dir_path)

            self.updateImage(img, text, self.update_interval, banner_text=self.banner_text)

            first_run = False
            state_shown = state


    def run(self):
        """ Main processing loop. """

        # End together with the parent process, whichever way it ends
        death_signal = setParentDeathSignal()

        # Log through the parent. During the capture the parent takes care of Ctrl+C, on the command line it ends
        #   the viewer
        initChildProcess(self.logging_queue, ignore_sigint=(self.logging_queue is not None))

        exitIfParentGone(self.parent_pid, 'LiveViewer')
        startParentWatch(self.parent_pid, 'LiveViewer', self.exit, death_signal=death_signal)

        # Try setting the process niceness (available only on Unix systems)
        try:
            os.nice(20)
        except Exception as e:
            print('Setting niceness failed with message:\n' + repr(e))

        # Without a display the window library would abort the process
        if sys.platform.startswith('linux') and (not any([os.environ.get(name) for name in
                ('DISPLAY', 'WAYLAND_DISPLAY', 'QT_QPA_PLATFORM')])):
            log.error("LiveViewer: there is no display to show the images on")
            return None

        # The images are only for the operator, so any error just closes the window
        try:
            self.show()
        except Exception as e:
            log.error("LiveViewer: the window was closed by an error: {}".format(repr(e)))


    def show(self):
        """ Show what the viewer was made for, until it is stopped. """

        # Show the detections of the latest night
        if self.station_id is not None:
            self.showLatestNight()

        # Show image if a file is given
        elif os.path.isfile(self.dir_path) or self.image:
            self.showImage()

        elif os.path.isdir(self.dir_path):

            if self.slideshow:
                self.startSlideshow()

            else:
                self.monitorDir()

        else:
            self.exit.set()
            return None



    def stop(self):
        """ Stop the viewer and wait until it ended, at most about 10 s. """

        self.exit.set()
        self.join(STOP_TIMEOUT)

        # The viewer hangs, e.g. because the display does not answer
        if self.is_alive():
            log.warning("LiveViewer did not stop in time, terminating it")
            self.terminate()
            self.join(KILL_TIMEOUT)

        if self.is_alive() and hasattr(signal, 'SIGKILL'):
            os.kill(self.pid, signal.SIGKILL)
            self.join(KILL_TIMEOUT)



class CaptureWindows(object):
    def __init__(self):
        """ The windows which are open day and night during the continuous capture: the live image of the camera
            (live_maxpixel_enable) and the slideshow of the detections of the last night (slideshow_enable). Nothing
            here ever raises an error into the capture.
        """

        # Running viewers by the name of the window
        self.viewers = {}


    def open(self, config):
        """ Open the windows which are on in the config and are not open. A window which is open stays as it is.

        Arguments:
            config: [Config] Configuration object.
        """

        # The live window shows live.jpg, the maxpixel at night and the newest saved frame by day
        wanted = []
        if config.live_maxpixel_enable:
            wanted.append(('live', os.path.join(config.data_dir, 'live.jpg'), {'image': True}))

        if config.slideshow_enable:
            wanted.append(('latest detections', os.path.join(config.data_dir, config.archived_dir),
                {'slideshow': True, 'slideshow_pause': 5.0, 'station_id': str(config.stationID)}))

        for i, (name, path, options) in enumerate(wanted):

            viewer = self.viewers.get(name)
            if viewer is not None:
                if viewer.is_alive():
                    continue

                log.warning("The {:s} window was not open any more (exit code {}), opening it again".format(name,
                    viewer.exitcode))
                del self.viewers[name]

            # Two windows are next to each other, each with half of the size of the image
            width, height = config.width//len(wanted), config.height//len(wanted)

            try:
                viewer = LiveViewer(path, banner_text="{} {:s}".format(config.stationID, name),
                    geometry=(i*width, 0, width, height), **options)

                # The viewer never keeps the program from exiting
                viewer.daemon = True
                viewer.start()

                self.viewers[name] = viewer
                log.info("Opened the {:s} window".format(name))

            except Exception as e:
                log.error("Could not open the {:s} window: {}".format(name, repr(e)))


    def close(self):
        """ Close all windows, does nothing if none is open. """

        viewers = list(self.viewers.values())
        self.viewers = {}

        # Ask all of them first, so they end at the same time
        for viewer in viewers:
            viewer.exit.set()

        for viewer in viewers:
            try:
                viewer.stop()
            except Exception as e:
                log.error("Could not close a window: {}".format(repr(e)))

        if viewers:
            log.info("Closed the windows")




if __name__ == "__main__":

    import argparse

    ### COMMAND LINE ARGUMENTS

    # Init the command line arguments parser
    arg_parser = argparse.ArgumentParser(description="Monitor the given folder for new FF files and show them on the screen.")

    arg_parser.add_argument('dir_path', metavar='DIR_PATH', type=str, \
        help="Directory to monitor for FF files.")

    arg_parser.add_argument('-i', '--image', action="store_true", \
        help="Monitor an image file and show on the screen.")

    arg_parser.add_argument('-s', '--slideshow', action="store_true", \
        help="Start a slide show (infinite repeat) of FF files in the given folder.")

    arg_parser.add_argument('-p', '--pause', metavar='SLIDESHOW_PAUSE', default=2, type=float, \
        help="Pause between frames in slideshow. 2 seconds by default.")

    arg_parser.add_argument('-u', '--update', metavar='UPDATE_INTERVAL', default=5, type=float, \
        help="Time between image refreshes. 5 seconds by default.")

    # Parse the command line arguments
    cml_args = arg_parser.parse_args()

    #########################

    lv = LiveViewer(cml_args.dir_path, image=cml_args.image, slideshow=cml_args.slideshow, \
        slideshow_pause=cml_args.pause, update_interval=cml_args.update)
    lv.start()