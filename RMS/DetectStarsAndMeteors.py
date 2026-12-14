# RPi Meteor Station
# Copyright (C) 2016  Dario Zubovic, Denis Vida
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

import sys
import gc
import os
import time
import argparse

import numpy as np

# RMS imports
import RMS.ConfigReader as cr
from RMS.Formats import FTPdetectinfo
from RMS.Formats import CALSTARS
from RMS.Formats.FFfile import validFFName, constructFFName, filenameToDatetime
from RMS.Formats.FrameInterface import detectInputType, detectInputTypeFile, checkIfVideoFile
from RMS.ExtractStars import extractStarsFF, hasSkySNR, skySNRStarList
from RMS.ExtractStarsFrameInterface import extractStarsFrameInterface
from RMS.Detection import detectMeteors, subframePickTime, ftpCentroidFrames
from RMS.DetectionTools import loadImageCalibration
from RMS.QueuedPool import QueuedPool
from RMS.Logger import LoggingManager, getLogger
from RMS.Misc import RmsDateTime, mkdirP, setMultiprocessingStartMethod


# Get the logger from the main module
log = getLogger("rmslogger")



def detectStarsAndMeteorsFrameInterface(
        img_handle, config, 
        flat_struct=None, dark=None, mask=None, chunk_frames=128, chunk_callback=None, extra_info=None
        ):
    """ Extract stars and detect meteors on the given image handle. This is most useful for videos and 
        directories with images.

    Arguments:
        img_handle: [ImageHandle] Image handle object.
        config: [Configuration object] configuration object.

    Keyword arguments:
        flat_struct: [Flat struct] Structure containing the flat field. None by default.
        dark: [ndarray]
        mask: [MaskStruct]
        chunk_frames: [int] Number of frames to stacked image on which the stars will be extracted.
        chunk_callback: [callable] Called for every star extraction chunk, see
            ExtractStars.extractStarsImgHandle. None by default.
        extra_info: [dict] If given, the S/N of the stars is the S/N against the sky and 'snr_noise' is set for the
            CALSTARS file (see ExtractStars.extractStarsImgHandle). None by default.

    Return:
        [img_handle, star_list, meteor_list]:
            - img_handle: [ImageHandle] Image handle object.
            - star_list: [list] List of stars detected in the image.
            - meteor_list: [list] List of detected meteors.
        
    """

    log.info('Running detection on file: ' + img_handle.file_name)
    
    # Run star extraction on the image handle
    star_list = extractStarsFrameInterface(img_handle, config, chunk_frames=chunk_frames, 
        flat_struct=flat_struct, dark=dark, mask=mask, save_calstars=False, chunk_callback=chunk_callback,
        extra_info=extra_info)
    

    # Get the maximum number of stars on any chunks
    max_stars = max([len(star_data) for _, star_data in star_list]) if star_list else 0

    
    log.info('Max. detected stars on all frame chunks: {:d}'.format(max_stars))

    # Rewind the video to the beginning
    img_handle.setFrame(0)

    # Run meteor detection if there are enough stars on the image
    if max_stars >= config.ff_min_stars:
            
        log.debug('At least ' + str(config.ff_min_stars) + ' stars, detecting meteors...')
        
        # Run the detection
        meteor_list = detectMeteors(img_handle, config, flat_struct=flat_struct, dark=dark, mask=mask)
        
        log.info(img_handle.file_name + ' detected meteors: ' + str(len(meteor_list)))

    else:
        log.info('Not enough stars for meteor detection: {:d} < {:d}'.format(max_stars, config.ff_min_stars))
        meteor_list = []


    return star_list, meteor_list


def chunkForFrame(chunk_images, frame):
    """ Find the saved chunk which contains the given frame.

    Arguments:
        chunk_images: [list] List of (first_frame, nframes, ff_name) of the saved chunks, sorted by the first
            frame.
        frame: [float] Frame number.

    Return:
        [str] FF name of the chunk which contains the frame. If no chunk contains it, the name of the last
            chunk which starts before the frame, or None if there is no such chunk.
    """

    preceding = None

    for first_frame, nframes, ff_name in chunk_images:

        if first_frame > frame:
            break

        if frame < first_frame + nframes:
            return ff_name

        preceding = ff_name

    return preceding


def saveResultsFrameInterface(star_list, meteor_list, img_handle, config, chunk_frames=128, output_suffix='',
                              output_dir=None, write_empty=True, chunk_images=None, meteor_names=None, snr_noise=None):
    """ Save detection results to CALSTARS and FTPdetectinfo files.
    
    Arguments:
        star_list: [list] List of stars detected in the image.
        meteor_list: [list] List of detected meteors.
        img_handle: [ImageHandle] Image handle object.
        config: [Configuration object] configuration object.

    Keyword arguments:
        chunk_frames: [int] Number of frames to stacked image on which the stars will be extracted.
        output_suffix: [str] Suffix to add to the output files.
        chunk_images: [list] List of (first_frame, nframes, ff_name) of chunks saved as FF image pairs. If
            given, every meteor is assigned to the chunk which contains its first pick, and its frames are
            given relative to the beginning of the chunk. None by default.
        meteor_names: [list] If given, the (FF name, meteor number) of every meteor in the FTPdetectinfo is
            appended to it, in the order of meteor_list. None by default.
        snr_noise: [dict] The noise of the star extractor if the S/N of the stars is the S/N against the sky
            (extra_info['snr_noise'] of detectStarsAndMeteorsFrameInterface), see CALSTARS.writeCALSTARS. None by
            default (the S/N of the CCD equation).

    Return:
        [output_dir, calstars_name, ftpdetectinfo_name]: The output directory and file names
    
    """

    if output_dir is None:
        output_dir = img_handle.dir_path

    # Construct the name of the CALSTARS file by using the camera code and the time of the first frame (of the input
    #   itself for an input with frames of another one in front, see RMS.Formats.FrameChain)
    timestamp = getattr(img_handle, 'name_datetime', img_handle.beginning_datetime).strftime("%Y%m%d_%H%M%S_%f")
    prefix = "{:s}_{:s}".format(config.stationID, timestamp)

    suffix = ''
    if len(output_suffix):
        suffix = '_' + output_suffix

    # Bypass empty outputs if requested
    if not write_empty and len(star_list) == 0:
        log.info("No stars extracted, skipping writing CALSTARS.")
        calstars_name = None
    else:

        # Generate the name for the CALSTARS file
        calstars_name = 'CALSTARS_' + prefix + suffix + '.txt'

        # Write detected stars to the CALSTARS file. Pass the image handle's fps (measured from real
        #   per-frame timestamps when available) so the chunk timing does not depend on the config fps.
        CALSTARS.writeCALSTARS(star_list, output_dir, calstars_name,
                            config.stationID, config.height, config.width, chunk_frames=chunk_frames,
                            fps=img_handle.fps, snr_noise=snr_noise)
  
        log.info("Stars extracted and written to {:s}".format(calstars_name))

    # Bypass empty outputs if requested
    if not write_empty and len(meteor_list) == 0:
        log.info("No meteors detected, skipping writing FTPdetectinfo.")
        ftpdetectinfo_name = None
    else:
        # Generate FTPdetectinfo file name
        ftpdetectinfo_name = 'FTPdetectinfo_' + prefix + suffix + '.txt'

        results_list = []

        # Meteors are numbered per FF name, as several meteors can be in the same chunk
        meteor_counts = {}

        for meteor in meteor_list:

            rho, theta, centroids = meteor

            # Measured fps to write for this meteor (None -> use the config fps)
            meteor_fps = None

            # Find the saved chunk image which contains the first pick
            chunk_name = chunkForFrame(chunk_images, centroids[0][0]) if chunk_images else None

            # Construct FF file name if it's not available
            if img_handle.input_type == 'ff':
                ff_file_name = img_handle.name()

            # Non-FF inputs: assign the meteor to the saved chunk, or name it after the time of the first pick
            #   if the chunk images are not saved. The frames are computed from the real frame times relative
            #   to the time in the name, using the measured fps (rounded to the precision stored in the
            #   FTPdetectinfo file), so the time of every pick is recovered exactly as name time + frame/fps,
            #   also if the frame rate differs from the config or frames were dropped
            else:

                if chunk_name is not None:
                    ff_file_name = chunk_name
                else:
                    first_pick_time = img_handle.currentFrameTime(frame_no=int(centroids[0][0]), dt_obj=True)
                    ff_file_name = constructFFName(config.stationID, first_pick_time)

                centroids = np.array(centroids, dtype=np.float64)

                # An input with a table of frame times (e.g. --frametimes, a timelapse): the frames are not
                #   evenly spaced and the fractional part of a frame (rolling shutter) is a fraction of a frame
                #   period of the camera, so the frame numbers are set from the table with the frame rate of the
                #   camera (the frame rate in the header, see ftpCentroidFrames)
                if getattr(img_handle, 'frame_time_table', None) is not None:
                    centroids = ftpCentroidFrames(img_handle, centroids, ff_file_name, config.fps)

                # Other inputs: the frame numbers are set from the real frame times with the measured frame rate
                else:

                    fps_meas = round(img_handle.fps, 2)
                    ref_time = filenameToDatetime(ff_file_name)

                    for entry in centroids:
                        entry[0] = (subframePickTime(img_handle, entry[0], fps_meas) - ref_time).total_seconds()\
                            *fps_meas

                    meteor_fps = fps_meas

            meteor_counts[ff_file_name] = meteor_counts.get(ff_file_name, 0) + 1
            meteor_No = meteor_counts[ff_file_name]
            if meteor_names is not None:
                meteor_names.append((ff_file_name, meteor_No))

            # Append to the results list
            if meteor_fps is not None:
                results_list.append([ff_file_name, meteor_No, rho, theta, centroids, meteor_fps])
            else:
                results_list.append([ff_file_name, meteor_No, rho, theta, centroids])

        # Write FTPdetectinfo file
        FTPdetectinfo.writeFTPdetectinfo(results_list, output_dir, ftpdetectinfo_name,
                                         output_dir, config.stationID, config.fps)

    return output_dir, calstars_name, ftpdetectinfo_name


def detectStarsAndMeteors(ff_directory, ff_name, config, flat_struct=None, dark=None, mask=None):
    """ Run the star extraction and subsequently runs meteor detection on the FF file if there are enough
        stars on the image.

    Arguments:
        ff_directory: [str] path to the directory where the FF files are located.
        ff_name: [str] name of the FF file.
        config: [Configuration object] configuration object.

    Keyword arguments:
        flat_struct: [Flat struct] Structure containing the flat field. None by default.
        dark: [ndarray]
        mask: [MaskStruct]

    Return:
        [ff_name, star_list, meteor_list, diagnostics] detected stars and meteors, and the detection
            diagnostics dict (white ratio checks, see Detection.getLines, which meteor detection fills when it
            runs, and the S/N of the stars against the sky with a noise factor of 1, 'snr_sky', for the CALSTARS
            file).

    """

    log.info('Running detection on file: ' + ff_name)

    # Detection diagnostics, filled in by the meteor detection
    diagnostics = {}


    # Construct the image handle for the detection
    img_handle = detectInputType(os.path.join(ff_directory, ff_name), config, skip_ff_dir=True, \
        detection=True)

    
    # If the FF file could not be loaded, skip processing
    if img_handle.input_type == 'ff':

        # If the FF file could not be loaded, skip it
        if img_handle.ff is None:
            return ff_name, [[], [], [], []], [], diagnostics



    # Load mask, dark, flat
    mask, dark, flat_struct = loadImageCalibration(ff_directory, config, dtype=img_handle.ff.dtype, \
        byteswap=img_handle.byteswap)


    # Run star extraction on FF files, keeping the S/N of the stars against the sky (with a noise factor of 1)
    #   for the CALSTARS file
    extraction_info = {}
    star_list = extractStarsFF(ff_directory, ff_name, config=config, 
                               flat_struct=flat_struct, dark=dark, mask=mask, extra_info=extraction_info)
    diagnostics['snr_sky'] = extraction_info.get('snr_sky', [])


    log.info('Detected stars: ' + str(len(star_list[1])))


    # Run meteor detection if there are enough stars on the image
    if len(star_list[1]) >= config.ff_min_stars:

        log.info('At least ' + str(config.ff_min_stars) + ' stars, detecting meteors...')

        # Run the detection
        meteor_list = detectMeteors(img_handle, config, flat_struct=flat_struct, dark=dark, mask=mask, \
            diagnostics=diagnostics)

        log.info(ff_name + ' detected meteors: ' + str(len(meteor_list)))

    else:
        meteor_list = []



    return ff_name, star_list, meteor_list, diagnostics



# Fraction of the night's meteor detection runs skipped by the white ratio check above which the night is
# reported as a threshold fault. A healthy station skips a few images a night at most (measured ~7 in
# 90,000 FFs across 20 stations), even in bad weather, since bright sky raises stdpixel together with
# the signal and cloudy images rarely have enough stars for meteor detection to run at all. A station
# whose threshold sits below its noise floor skips nearly every clear image and is blind to meteors.
WHITE_RATIO_SKIP_WARN_FRACTION = 0.5

# Minimum number of meteor detection runs before the fraction above is judged, so a handful of twilight
# images at the start or end of a night cannot trip it
WHITE_RATIO_SKIP_MIN_IMAGES = 10


def reportWhiteRatioSkips(detection_results):
    """ Warn once for the night if meteor detection was skipped by the white ratio check on most images
        it ran on. A single skipped image is normal and stays at debug level in the detection; only a
        night that is mostly skipped is a fault worth an operator's attention.

    Arguments:
        detection_results: [list] Outputs of detectStarsAndMeteors, with the diagnostics dict.

    Return:
        skipped: [int] Number of images on which meteor detection was skipped.
        checked: [int] Number of images on which meteor detection ran.
    """

    checked = 0
    skipped = 0
    white_ratios = []
    excess_medians = []
    std_medians = []

    for _, _, _, diagnostics in detection_results:

        # Only count images on which meteor detection ran (enough stars), so cloudy images stay out of
        # the denominator
        checks = diagnostics.get('white_ratio_checks', 0)
        if checks == 0:
            continue

        checked += 1

        # An image is skipped when every one of its checks failed (one per FF, one per time window for
        # other inputs)
        if diagnostics.get('white_ratio_rejections', 0) == checks:

            skipped += 1
            white_ratios.append(diagnostics['white_ratio_max'])
            excess_medians.append(diagnostics['maxpixel_excess_median'])
            std_medians.append(diagnostics['stdpixel_median'])


    if (checked >= WHITE_RATIO_SKIP_MIN_IMAGES) and (skipped > WHITE_RATIO_SKIP_WARN_FRACTION*checked):

        log.warning(("Meteor detection was skipped on {:d} of {:d} images with enough stars ({:.0f}%) "
            "because more than max_white_ratio of the frame passed the k1/j1 threshold (median white "
            "ratio {:.2f}). The k1*stdpixel + j1 threshold sits below the maxpixel noise floor, so the "
            "station is blind to meteors on clear sky. Bright sky does not do this, as it raises "
            "stdpixel with the signal. On the skipped images the median maxpixel - avepixel is {:.1f} "
            "ADU against a median stdpixel of {:.1f} ADU: if the excess is many times the stdpixel, "
            "the video path smooths per-pixel temporal noise (software re-encoded or some IP camera "
            "streams), otherwise k1/j1 are too low for this camera. Raise j1 (or k1).").format(
            skipped, checked, 100.0*skipped/checked, np.median(white_ratios), np.median(excess_medians),
            np.median(std_medians)))


    return skipped, checked



def starRows(star_data):
    """ The stars detected on an image as rows of a CALSTARS file.

    Arguments:
        star_data: [list] Stars of an image as given by the star extraction (extractStarsFF: the image name,
            then x, y, amplitude, intensity, FWHM, background, SNR, saturated pixels), or older results with fewer
            columns (x, y, background, intensity; or the image name, x, y, background, intensity, FWHM).

    Return:
        [list] Rows of the stars (y, x, intensity, amplitude, FWHM, background, SNR, saturated pixels), empty if
            no stars were found.
    """

    if len(star_data) == 4:

        x2, y2, background, intensity = star_data

        amplitude = np.zeros_like(x2).tolist()
        fwhm = (np.zeros_like(x2) - 1).tolist()
        snr = np.ones_like(x2).tolist()
        saturated_count = np.zeros_like(x2).tolist()

    elif len(star_data) == 6:
        _, x2, y2, background, intensity, fwhm = star_data

        amplitude = np.zeros_like(x2).tolist()
        snr = np.ones_like(x2).tolist()
        saturated_count = np.zeros_like(x2).tolist()

    else:
        _, x2, y2, amplitude, intensity, fwhm, background, snr, saturated_count = star_data

    if not len(x2):
        return []

    # CALSTARS format: Y(0) X(1) IntensSum(2) Ampltd(3) FWHM(4) BgLvl(5) SNR(6) NSatPx(7)
    # Note: intensity=IntensSum (integrated), amplitude=Ampltd (peak)
    return list(zip(y2, x2, intensity, amplitude, fwhm, background, snr, saturated_count))


def saveDetections(detection_results, ff_dir, config, output_suffix=''):
    """ Save detection to CALSTARS and FTPdetectinfo files. 
    
    Arguments:
        detection_results: [list] A list of outputs from detectStarsAndMeteors function.
        ff_dir: [str] Path to the night directory.
        config: [Config obj]

    Keyword arguments:
        output_suffix: [str] Suffix to add to the output files.

    Return:
        calstars_name: [str] Name of the CALSTARS file.
        ftpdetectinfo_name: [str] Name of the FTPdetectinfo file.
        ff_detected: [list] A list of FF files with detections.
    """


    ### SAVE DETECTIONS TO FILE

    # Init data lists
    star_list = []
    meteor_list = []
    ff_detected = []

    # Remove all 'None' results, which were errors
    detection_results = [res for res in detection_results if res is not None]

    # Results restored from detection backups written before the diagnostics were added have three
    # elements
    detection_results = [tuple(res) + ({},) if len(res) == 3 else tuple(res) for res in detection_results]

    # Sort by FF name
    detection_results = sorted(detection_results, key=lambda x: x[0])


    # Count the number of detected meteors
    meteors_num = 0
    for _, _, meteor_data, _ in detection_results:
        for meteor in meteor_data:
            meteors_num += 1

    log.info('TOTAL: ' + str(meteors_num) + ' detected meteors.')

    # Report a night on which the white ratio check skipped most of the meteor detection
    reportWhiteRatioSkips(detection_results)


    # Save the detections to a file
    snr_sky_list = []
    for ff_name, star_data, meteor_data, diagnostics in detection_results:

        # Skip if no stars were found
        star_rows = starRows(star_data)
        if not star_rows:
            continue

        # Add star info to the star list, with the S/N against the sky (None in the results of older versions)
        star_list.append([ff_name, star_rows])
        snr_sky_list.append(diagnostics.get('snr_sky') if isinstance(diagnostics, dict) else None)

        # Handle the detected meteors
        meteor_No = 1
        for meteor in meteor_data:

            rho, theta, centroids = meteor

            # Append to the results list
            meteor_list.append([ff_name, meteor_No, rho, theta, centroids])
            meteor_No += 1


        # Add the FF file to the archive list if a meteor was detected on it
        if meteor_data:
            ff_detected.append(ff_name)



    dir_name = os.path.basename(os.path.abspath(ff_dir))
    if dir_name.startswith(config.stationID):
        prefix = dir_name
    else:
        prefix = "{:s}_{:s}".format(config.stationID, dir_name)

    suffix = ''
    if len(output_suffix):
        suffix = '_' + output_suffix

    # Generate the name for the CALSTARS file
    calstars_name = 'CALSTARS_' + prefix + suffix + '.txt'

    # Create the ff_dir if it doesn't exist
    if not os.path.exists(ff_dir):
        os.makedirs(ff_dir)

    # The S/N of the stars against the sky, with the noise of the night, if every image has it (the
    #   calibration of the images is needed only then)
    mask = dark = flat_struct = None
    if hasSkySNR(star_list, snr_sky_list):
        mask, dark, flat_struct = loadImageCalibration(ff_dir, config)
    star_list, snr_noise = skySNRStarList(star_list, snr_sky_list, ff_dir, config, flat_struct=flat_struct,
        dark=dark, mask=mask)

    # Write detected stars to the CALSTARS file. FF input has no per-frame timestamps, so record the
    #   config fps for the timing reconstruction.
    CALSTARS.writeCALSTARS(star_list, ff_dir, calstars_name, config.stationID, config.height,
        config.width, fps=config.fps, snr_noise=snr_noise)

    # Generate FTPdetectinfo file name
    ftpdetectinfo_name = 'FTPdetectinfo_' + os.path.basename(ff_dir) + suffix + '.txt'

    # Write FTPdetectinfo file
    FTPdetectinfo.writeFTPdetectinfo(meteor_list, ff_dir, ftpdetectinfo_name, ff_dir, 
        config.stationID, config.fps)


    return calstars_name, ftpdetectinfo_name, ff_detected




def detectStarsAndMeteorsDirectory(dir_path, config, output_suffix=''):
    """ Extract stars and detect meteors on all FF files in the given folder. 

    Arguments:
        dir_path: [str] Path to the directory with FF files.
        config: [Config obj]

    Keyword arguments:
        output_suffix: [str] Suffix to add to the output files.

    Return:
        calstars_name: [str] Name of the CALSTARS file.
        ftpdetectinfo_name: [str] Name of the FTPdetectinfo file.
        ff_detected: [list] A list of FF files with detections.
    """

    # Get paths to every FF bin file in a directory 
    ff_dir = dir_path
    ff_dir = os.path.abspath(ff_dir)
    ff_list = [ff_name for ff_name in sorted(os.listdir(ff_dir)) if validFFName(ff_name)]


    # Check if there are any file in the directory
    if not len(ff_list):

        log.info("No files for processing found!")
        return None, None, None, None


    log.info('Starting detection...')

    # Initialize the detector
    detector = QueuedPool(detectStarsAndMeteors, cores=config.num_cores, log=log, backup_dir=ff_dir, \
        input_queue_maxsize=None, config=config)

    # Start the detection
    detector.startPool()

    # Give detector jobs
    for ff_name in ff_list:

        while True:
            
            # Add a job as long as there are available workers to receive it
            if detector.available_workers.value() > 0:
                log.info('Adding for detection: {}'.format(ff_name))
                detector.addJob([ff_dir, ff_name, config], wait_time=0)
                break
            else:
                time.sleep(0.1)



    log.info('Waiting for the detection to finish...')

    # Wait for the detector to finish and close it
    detector.closePool()

    log.info('Detection finished!')

    log.info('Collecting results...')

    # Get the detection results from the queue
    detection_results = detector.getResults()
    detector.shutdownManager()


    # Save detection to disk
    calstars_name, ftpdetectinfo_name, ff_detected = saveDetections(detection_results, ff_dir, config, 
                                                                    output_suffix=output_suffix)


    return calstars_name, ftpdetectinfo_name, ff_detected, detector



def detectStarsAndMeteorsInVideoFile(video_path, config, chunk_frames=None, output_suffix='', output_dir=None, write_empty=True):
    """ Given a video file, perform both star and meteor detection.

    Arguments:
        video_path: [str] path to a video file.
        config: [Config Struct]


    Keyword arguments:
        chunk_frames: [int] Number of frames to read in a chunk. None by default, in which case the defaults
            will be used specified for each input type.
        output_suffix: [str] Suffix to add to the output files.
        output_dir: [str] Directory where to save the output files if different the video file source directory.
        write_empty: [bool] If True, write the output files even if there are no stars or meteors detected.

    Return:
      [output_dir, calstars_name, ftpdetectinfo_name]: The output directory and file names
    """        

    # Load the video file
    img_handle = detectInputTypeFile(video_path, config, detection=True, preload_video=True, chunk_frames=chunk_frames)

    # Load the calibration files
    mask, dark, flat_struct = loadImageCalibration(img_handle.dir_path, config, 
        dtype=img_handle.ff.dtype, byteswap=img_handle.byteswap)

    # Run detection on the video, with the S/N of the stars against the sky
    snr_info = {}
    star_list, meteor_list = detectStarsAndMeteorsFrameInterface(img_handle, config, 
        flat_struct=flat_struct, dark=dark, mask=mask, chunk_frames=img_handle.chunk_frames, extra_info=snr_info)
    
    # Save the results
    file_dir, calstars_name, ftpdetectinfo_name = saveResultsFrameInterface(star_list, meteor_list, img_handle, config, 
        chunk_frames=img_handle.chunk_frames, output_suffix=output_suffix, output_dir=output_dir, write_empty=write_empty,
        snr_noise=snr_info.get('snr_noise'))
    
    # Release the video handle
    if img_handle.input_type == 'video':

        print("Releasing video handle... ", end="")
        img_handle.cap.release()
        print("Done!")
            
    # Explicitly clear the heavy list of numpy arrays to avoid GC gen-lag
    if hasattr(img_handle, 'video_frames'):
        img_handle.video_frames.clear()

    # Delete the image handle to free up memory
    del img_handle

    # Force immediate garbage collection to reclaim memory from cyclic references
    gc.collect()

    # Return the output directory and the names of the output files
    return file_dir, calstars_name, ftpdetectinfo_name



if __name__ == "__main__":

    # Pin the multiprocessing start method for consistent behavior across Python versions
    # (3.6-3.14). Must be done before any Process/Pool is created.
    setMultiprocessingStartMethod()

    ### COMMAND LINE ARGUMENTS

    # Init the command line arguments parser
    arg_parser = argparse.ArgumentParser(description="Detect stars and meteors in the given folder.")

    arg_parser.add_argument('dir_path', metavar='DIR_PATH', type=str, \
        help='Path to the folder with FF files.')

    arg_parser.add_argument('-c', '--config', nargs=1, metavar='CONFIG_PATH', type=str, \
        help="Path to a config file which will be used instead of the default one.")
    
    arg_parser.add_argument('--multivid', action='store_true', \
        help="Flag to indicate that the data path is a directory containing multiple video files.")

    arg_parser.add_argument('--preloadvid', action='store_true', \
        help="Flag to indicate that the video should be preloaded into memory.")
    
    arg_parser.add_argument('--chunk_frames', type=int, default=128, \
        help="Number of frames to use to stack an image on which the stars will be extracted. Only "
        "applicable for non-FF files.")
    
    arg_parser.add_argument('--prefix', type=str, default='detection_', \
        help="Prefix to add to log files")   
    
    arg_parser.add_argument('--suffix', type=str, default='', \
        help="Suffix to add to the output files.")

    arg_parser.add_argument('--out_dir', type=str, \
        help="Directory where to save the output files.")

    arg_parser.add_argument('--debug', action='store_true', help="Enable verbose logging.")

    arg_parser.add_argument('--write_empty', action='store_true', help="Enable writing empty output files (only applies to --multivid, True otherwise).")
    
    # Parse the command line arguments
    cml_args = arg_parser.parse_args()

    #########################

    # Load the config file
    config = cr.loadConfigFromDirectory(cml_args.config, cml_args.dir_path)


    ### Init the logger
    log_manager = LoggingManager()
    log_manager.initLogging(config, cml_args.prefix, safedir=cml_args.dir_path)
    log = getLogger("rmslogger")

    # Ensure the output directory exists
    if cml_args.out_dir is not None:
        mkdirP(cml_args.out_dir)

    ######

    time_start = RmsDateTime.utcnow()

    if cml_args.multivid:

        log.info('Running detection on a directory with multiple video files...')

        video_paths = []
        for file_name in sorted(os.listdir(cml_args.dir_path)):

            file_path = os.path.join(cml_args.dir_path, file_name)

            if checkIfVideoFile(file_path):
                video_paths.append(file_path)

        # Run the detection on each video file
        for video_path in video_paths:
            detectStarsAndMeteorsInVideoFile(video_path, config, chunk_frames=cml_args.chunk_frames, output_suffix=cml_args.suffix, output_dir=cml_args.out_dir, write_empty=cml_args.write_empty)


        # Print the total run time
        elapsed_time = RmsDateTime.utcnow() - time_start
        if len(video_paths) > 0:
            avg_time = elapsed_time.total_seconds()/len(video_paths)
        else:
            avg_time = 0.0
        log.info('Total time taken: {} for {:d} files, average {:.2f} s/file.'.format(
            str(elapsed_time), len(video_paths), avg_time))

    else:

        # Detect the file type
        img_handle = detectInputType(cml_args.dir_path, config, skip_ff_dir=False, detection=True, 
                                     chunk_frames=cml_args.chunk_frames, preload_video=cml_args.preloadvid)

        # If the directory contains FF files, run detection on them using a pool of workers
        if img_handle.input_type == 'ff':

            # Run detection on the folder
            _, _, _, detector = detectStarsAndMeteorsDirectory(cml_args.dir_path, config, 
                                                               output_suffix=cml_args.suffix, output_dir=cml_args.out_dir)

            # Delete backup files
            detector.deleteBackupFiles()

            log.info('Total time taken: {}'.format(RmsDateTime.utcnow() - time_start))

        # Otherwise, run the detection on the given input type (e.g. directory with images)
        else:

            # Load the calibration files
            mask, dark, flat_struct = loadImageCalibration(img_handle.dir_path, config, 
                dtype=img_handle.ff.dtype, byteswap=img_handle.byteswap)

            # Run detection on the image
            snr_info = {}
            star_list, meteor_list = detectStarsAndMeteorsFrameInterface(
                img_handle, config, flat_struct=flat_struct, dark=dark, mask=mask,
                chunk_frames=img_handle.chunk_frames, extra_info=snr_info
                )
            
            # Save the results
            saveResultsFrameInterface(star_list, meteor_list, img_handle, config, 
                chunk_frames=img_handle.chunk_frames, output_suffix=cml_args.suffix,
                snr_noise=snr_info.get('snr_noise'))
            
            log.info('Total time taken: {}'.format(RmsDateTime.utcnow() - time_start))
