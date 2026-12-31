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
import argparse

import numpy as np

# RMS imports
import RMS.ConfigReader as cr
from RMS.Formats import FTPdetectinfo
from RMS.Formats import CALSTARS
from RMS.Formats.FFfile import validFFName, constructFFName
from RMS.Formats.FrameInterface import detectInputType, detectInputTypeFile, checkIfVideoFile
from RMS.ExtractStars import extractStarsFF, hasSkySNR, skySNRStarList
from RMS.ExtractStarsFrameInterface import extractStarsFrameInterface
from RMS.Detection import detectMeteors
from RMS.DetectionTools import loadImageCalibration
from RMS.QueuedPool import QueuedPool
from RMS.Logger import LoggingManager, getLogger
from RMS.Misc import RmsDateTime, setMultiprocessingStartMethod


# Get the logger from the main module
log = getLogger("rmslogger")


# Largest number of times the detection is started on a directory. A run leaves images without a result if e.g. the
#   system ended one of its processes because there was no memory left
MAX_DETECTION_RUNS = 3



def detectStarsAndMeteorsFrameInterface(
        img_handle, config, 
        flat_struct=None, dark=None, mask=None, chunk_frames=128, extra_info=None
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

    Return:
        [img_handle, star_list, meteor_list]:
            - img_handle: [ImageHandle] Image handle object.
            - star_list: [list] List of stars detected in the image.
            - meteor_list: [list] List of detected meteors.
        
    """

    log.info('Running detection on file: ' + img_handle.file_name)
    
    # Load mask, dark, flat
    mask, dark, flat_struct = loadImageCalibration(img_handle.dir_path, config, dtype=img_handle.ff.dtype, 
                                                  byteswap=img_handle.byteswap)
    
    # Run star extraction on the image handle
    star_list = extractStarsFrameInterface(img_handle, config, chunk_frames=chunk_frames, 
        flat_struct=flat_struct, dark=dark, mask=mask, save_calstars=False, extra_info=extra_info)
    

    # Get the maximum number of stars on any chunks
    try:
        
        max_stars = max([len(star_entry[1]) for star_entry in star_list if len(star_entry) > 1]) \
                    if star_list else 0
    
    except (IndexError, TypeError, ValueError):
        max_stars = 0

    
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


def saveResultsFrameInterface(star_list, meteor_list, img_handle, config, chunk_frames=128, output_suffix='',
                              snr_noise=None):
    """ Save detection results to CALSTARS and FTPdetectinfo files.
    
    Arguments:
        star_list: [list] List of stars detected in the image.
        meteor_list: [list] List of detected meteors.
        img_handle: [ImageHandle] Image handle object.
        config: [Configuration object] configuration object.

    Keyword arguments:
        chunk_frames: [int] Number of frames to stacked image on which the stars will be extracted.
        output_suffix: [str] Suffix to add to the output files.

    Return:
        None
    
    """

     # Construct the name of the CALSTARS file by using the camera code and the time of the first frame
    timestamp = img_handle.beginning_datetime.strftime("%Y%m%d_%H%M%S_%f")
    prefix = "{:s}_{:s}".format(config.stationID, timestamp)

    suffix = ''
    if len(output_suffix):
        suffix = '_' + output_suffix

    # Generate the name for the CALSTARS file
    calstars_name = 'CALSTARS_' + prefix + suffix + '.txt'

    # Write detected stars to the CALSTARS file
    CALSTARS.writeCALSTARS(star_list, img_handle.dir_path, calstars_name, 
                        config.stationID, config.height, config.width, chunk_frames=chunk_frames,
                        snr_noise=snr_noise)
    
    log.info("Stars extracted and written to {:s}".format(calstars_name))

    # Generate FTPdetectinfo file name
    ftpdetectinfo_name = 'FTPdetectinfo_' + prefix + suffix + '.txt'

    results_list = []
    meteor_No = 1
    for meteor in meteor_list:

        rho, theta, centroids = meteor

        # Get the time of the first frame in the detection
        first_pick_time = img_handle.currentFrameTime(frame_no=int(centroids[0][0]), dt_obj=True)

        # Construct FF file name if it's not available
        if img_handle.input_type == 'ff':
            ff_file_name = img_handle.name()

        # For non-FF inputs, construct the FF name from the station ID and the first pick time
        # To keep an accurate time, reset the frames so that the first pick is at frame 0
        else:
            ff_file_name = constructFFName(config.stationID, first_pick_time)

            # Reset the frame numbers so that the first pick is at frame 0 
            # frame[i] - int(frame[0]) to preserve the rolling shutter correction encoded as the 
            #   fractional part of the frame number
            centroids[:,0] -= int(centroids[0,0])

        # Append to the results list
        results_list.append([ff_file_name, meteor_No, rho, theta, centroids])

    # Write FTPdetectinfo file
    FTPdetectinfo.writeFTPdetectinfo(results_list, img_handle.dir_path, ftpdetectinfo_name, 
                                     img_handle.dir_path, config.stationID, config.fps)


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

    # Write detected stars to the CALSTARS file
    CALSTARS.writeCALSTARS(star_list, ff_dir, calstars_name, config.stationID, config.height, 
        config.width, snr_noise=snr_noise)

    # Generate FTPdetectinfo file name
    ftpdetectinfo_name = 'FTPdetectinfo_' + os.path.basename(ff_dir) + suffix + '.txt'

    # Write FTPdetectinfo file
    FTPdetectinfo.writeFTPdetectinfo(meteor_list, ff_dir, ftpdetectinfo_name, ff_dir, 
        config.stationID, config.fps)


    return calstars_name, ftpdetectinfo_name, ff_detected




def runDetector(ff_list, ff_dir, config):
    """ Run the detection on the given FF files with a pool of workers.

    Arguments:
        ff_list: [list] Names of the FF files.
        ff_dir: [str] Path to the directory with the FF files.
        config: [Config obj]

    Return:
        detection_results: [list] Outputs of detectStarsAndMeteors, None for a file on which it failed. They can be
            incomplete if the detector failed.
        detector: [QueuedPool instance] Handle to the detector, whose processes were already ended.
    """

    log.info('Starting detection...')

    # Initialize the detector. The workers get the config once, and not with the job of every file
    detector = QueuedPool(detectStarsAndMeteors, cores=config.num_cores, log=log, backup_dir=ff_dir, \
        input_queue_maxsize=None, func_kwargs={'config': config}, config=config, \
        backup_tag=config.settings_digest)

    detection_results = []
    try:

        # Give detector jobs
        for ff_name in ff_list:
            detector.addJob([ff_dir, ff_name], wait_time=0)

        # Start the detection
        detector.startPool()

        log.info('Waiting for the detection to finish...')

        # Wait for the detector to finish and close it
        detector.closePool()

        log.info('Detection finished!')

        log.info('Collecting results...')

        # Get the detection results from the queue
        detection_results = detector.getResults()

    # What was done until now is not lost, the workers store every result in the directory
    except Exception:
        log.exception('The detector failed, the results are taken from the backup files')

    finally:
        detector.shutdownManager()

    return detection_results, detector



def completeDetections(ff_dir, config, detection_results=None):
    """ Run the detection on all FF files in a directory which have no result yet. Files left without a result, e.g.
        because the detector ran out of memory, are given to a new detector as long as this gets any further.

    Files on which the detection itself fails are left out in the end. If there are files which the detector never got
    to, an error is raised, so the night isn't taken for processed and is continued later from the backup files.

    Arguments:
        ff_dir: [str] Path to the directory with FF files.
        config: [Config obj]

    Keyword arguments:
        detection_results: [list] Outputs of detectStarsAndMeteors from before. None by default.

    Return:
        detection_results: [list] Outputs of detectStarsAndMeteors, one per FF file.
        detector: [QueuedPool instance] Handle to the last detector, None if every file had a result.
    """

    ff_dir = os.path.abspath(ff_dir)
    ff_list = [ff_name for ff_name in sorted(os.listdir(ff_dir)) if validFFName(ff_name)]

    # Keep one result per file. A failed detection gave None, so such a file has no result
    results = {result[0]: result for result in (detection_results or []) if result is not None}

    detector = None
    tried = set()
    for _ in range(MAX_DETECTION_RUNS):

        # The files on which the detection already failed come last, so they can't hold up the others again
        missing = [ff_name for ff_name in ff_list if ff_name not in results]
        missing.sort(key=lambda ff_name: ff_name in tried)
        if not missing:
            break

        if len(missing) < len(ff_list):
            log.warning('{:d} of {:d} images have no detection results, running the detection on them...'.format(
                len(missing), len(ff_list)))

        new_results, detector = runDetector(missing, ff_dir, config)

        # Results which got lost with the detector are still in the backup files
        new_results = {result[0]: result for result in new_results if result is not None}
        for ff_name in missing:
            if ff_name not in new_results:
                result = detector.loadBackupFile([ff_dir, ff_name])
                if result is not None:
                    new_results[ff_name] = result

        # The workers take the files in the given order. Stop if no other file was reached and nothing new was found
        newly_tried = set(missing[:detector.started_jobs.value()]) - tried
        if (not new_results) and (not newly_tried):
            break

        results.update(new_results)
        tried.update(newly_tried)


    # Never take a night for processed while there are images which were not tried
    missing = [ff_name for ff_name in ff_list if ff_name not in results]
    not_tried = [ff_name for ff_name in missing if ff_name not in tried]
    if not_tried:
        raise RuntimeError('The detection did not get to {:d} of {:d} images in {:s}'.format(len(not_tried),
            len(ff_list), ff_dir))

    if missing:
        log.error('The detection failed on {:d} of {:d} images, which are left out. The first ones: {:s}'.format(
            len(missing), len(ff_list), ', '.join(missing[:10])))

    return list(results.values()), detector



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
        detector: [QueuedPool instance] Handle to the detector.
    """

    # Get paths to every FF bin file in a directory 
    ff_dir = dir_path
    ff_dir = os.path.abspath(ff_dir)
    ff_list = [ff_name for ff_name in sorted(os.listdir(ff_dir)) if validFFName(ff_name)]


    # Check if there are any file in the directory
    if not len(ff_list):

        log.info("No files for processing found!")
        return None, None, None, None


    # Run the detection on all files
    detection_results, detector = completeDetections(ff_dir, config)


    # Save detection to disk
    calstars_name, ftpdetectinfo_name, ff_detected = saveDetections(detection_results, ff_dir, config, 
                                                                    output_suffix=output_suffix)


    return calstars_name, ftpdetectinfo_name, ff_detected, detector





if __name__ == "__main__":

    # Pin the multiprocessing start method for consistent behavior across Python versions
    # (3.6-3.14). Must be done before any Process/Pool is created.
    setMultiprocessingStartMethod()

    time_start = RmsDateTime.utcnow()


    ### COMMAND LINE ARGUMENTS

    # Init the command line arguments parser
    arg_parser = argparse.ArgumentParser(description="Detect stars and meteors in the given folder.")

    arg_parser.add_argument('dir_path', metavar='DIR_PATH', type=str, \
        help='Path to the folder with FF files.')

    arg_parser.add_argument('-c', '--config', nargs=1, metavar='CONFIG_PATH', type=str, \
        help="Path to a config file which will be used instead of the default one.")
    
    arg_parser.add_argument('--multivid', action='store_true', \
        help="Flag to indicate that the data path is a directory containing multiple video files.")
    
    arg_parser.add_argument('--chunk_frames', type=int, default=128, \
        help="Number of frames to use to stack an image on which the stars will be extracted. Only "
        "applicable for non-FF files.")
    
    arg_parser.add_argument('--suffix', type=str, default='', \
        help="Suffix to add to the output files.")

    # Parse the command line arguments
    cml_args = arg_parser.parse_args()

    #########################

    # Load the config file
    config = cr.loadConfigFromDirectory(cml_args.config, cml_args.dir_path)


    ### Init the logger
    log_manager = LoggingManager()
    log_manager.initLogging(config, 'detection_', safedir=cml_args.dir_path)

    log = getLogger("rmslogger")

    ######

    if cml_args.multivid:

        log.info('Running detection on a directory with multiple video files...')

        video_paths = []
        for file_name in sorted(os.listdir(cml_args.dir_path)):

            file_path = os.path.join(cml_args.dir_path, file_name)

            if checkIfVideoFile(file_path):
                video_paths.append(file_path)

        # Run the detection on each video file
        for video_path in video_paths:

            # Load the video file
            img_handle = detectInputTypeFile(video_path, config, detection=True, preload_video=True, 
                                             chunk_frames=cml_args.chunk_frames)

            # Load the calibration files
            mask, dark, flat_struct = loadImageCalibration(img_handle.dir_path, config, 
                dtype=img_handle.ff.dtype, byteswap=img_handle.byteswap)

            # Run detection on the video
            snr_info = {}
            star_list, meteor_list = detectStarsAndMeteorsFrameInterface(img_handle, config, 
                flat_struct=flat_struct, dark=dark, mask=mask, chunk_frames=img_handle.chunk_frames,
                extra_info=snr_info)
            
            # Save the results
            saveResultsFrameInterface(star_list, meteor_list, img_handle, config, 
                chunk_frames=img_handle.chunk_frames, output_suffix=cml_args.suffix,
                snr_noise=snr_info.get('snr_noise'))
            
            # Release the video handle
            if img_handle.input_type == 'video':

                print("Releasing video handle... ", end="")
                img_handle.cap.release()
                print("Done!")
            
            # Delete the image handle to free up memory
            del img_handle

            # Collect garbage
            gc.collect()

    else:

        # Detect the file type
        img_handle = detectInputType(cml_args.dir_path, config, skip_ff_dir=False, detection=True, 
                                     chunk_frames=cml_args.chunk_frames)

        # If the directory contains FF files, run detection on them using a pool of workers
        if img_handle.input_type == 'ff':

            # Run detection on the folder
            _, _, _, detector = detectStarsAndMeteorsDirectory(cml_args.dir_path, config, 
                                                               output_suffix=cml_args.suffix)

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
