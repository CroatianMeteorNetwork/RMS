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

from __future__ import absolute_import, division, print_function

import logging
import math
import os
import sys
from RMS.CompileArgs import getCompileArgs
from RMS.Misc import getRmsRootDir
from Utils.GenerateTimelapse import isFfmpegWorking
import matplotlib.colors as mcolors

# Consolidated version-specific imports and definitions
if sys.version_info[0] == 3:
    from configparser import NoOptionError, RawConfigParser
else:
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
    from ConfigParser import NoOptionError, RawConfigParser
    FileNotFoundError = IOError  # Map FileNotFoundError to IOError in Python 2

# Module logger - propagates to the root logger, so warnings end up in the night log once logging is
# initialized, and on the console before that
log = logging.getLogger(__name__)


# Used to determine if ML filtering is available
TFLITE_AVAILABLE = False

# Used to determine detection parameters which will change in ML filtering is available
try:
    from ai_edge_litert.interpreter import Interpreter       # 1 – new LiteRT
    TFLITE_AVAILABLE = True
except ImportError:
    try:
        from tflite_runtime.interpreter import Interpreter    # 2 – legacy wheel
        TFLITE_AVAILABLE = True
    except ImportError:
        try:
            from tensorflow.lite.python.interpreter import Interpreter  # 3 – full TF
            TFLITE_AVAILABLE = True
        except ImportError:
            pass


# Platform selection of compile arguments lives in RMS.CompileArgs so that setup.py
# and the .pyxbld files can use it without importing this module's heavy dependencies
choosePlatform = getCompileArgs




def loadConfigFromDirectory(cml_args_config, dir_path):
    """ Given an input from argparse for the config file and the current directory, return the proper config
        file to load. 

    Arguments:
        cml_args_config: [None/str/list] Input from cml_args.config from argparse.
        dir_path: [list or str] Path to the working directory, or multiple paths.

    Return:
        config: [Config instance] Loaded config file.

    """

    # If the dir path is given as a string, use that dir path
    if isinstance(dir_path, str):
        pass

    # If dir path is a list with more than 1 entry, take the parent directory of the first directory in the 
    # list
    else:

        # If there are more than 1 element, take the parent of the 1st
        if len(dir_path) > 1:
            dir_path = os.path.join(os.path.abspath(dir_path), os.pardir)

        # Otherwise, take the one and only path in the list
        else:
            dir_path = dir_path[0]


    # If the given path is a file, take the parent
    if os.path.isfile(dir_path):
        dir_path = os.path.dirname(dir_path)


    if cml_args_config is not None:

        config_file = None

        # If the config should be taken from the data directory, find it and load it. The config will be
        #   loaded only if there's one file with '.config' in the directory
        if cml_args_config[0] == '.':

            # Locate all files in the data directory that end with '.config'
            config_files = [file_name for file_name in os.listdir(dir_path) 
                if (file_name.endswith('.config') or file_name.endswith('dfnstation.cfg')) 
                and not (file_name == 'bak.config')]

            # If there is exactly one config file, use it
            if len(config_files) == 1:
                config_file = os.path.join(os.path.abspath(dir_path), config_files[0])

            elif len(config_files) > 1:
                print('There are several config files in the given directory, choose one and provide the full path to it:')
                for cfile in config_files:
                    print('    {:s}'.format(os.path.join(dir_path, cfile)))

        else:
            # Load the config file from the full path
            config_file = os.path.abspath(cml_args_config[0].replace('"', ''))


        if config_file is None:
            raise FileNotFoundError("A config file could not be found in directory: {:s}, config arg: {}".format(
                dir_path, cml_args_config))

        print('Loading config file:', config_file)

        # Load the given config file
        config = parse(config_file)

    # If the config file is not given, load the default config file
    else:
        # Load the default configuration file
        config = parse(".config")
        print("Loading the default config!")


    # Decode this night with the camera response saved with it (power law if none)
    from RMS.Routines.Response import useNightResponse
    useNightResponse(config, dir_path)

    return config




class Config:
    def __init__(self):

        # Get the path to the RMS root directory
        self.rms_root_dir = getRmsRootDir()

        # default config file absolute path
        self.config_file_name = os.path.join(self.rms_root_dir, '.config')
        self.config_file_path = os.path.dirname(self.config_file_name)

        ##### System
        self.stationID = "XX0001"

        # Accurate coordinates of the camera (private)
        self.latitude = 0
        self.longitude = 0
        self.elevation = 0
        self.cams_code = 0

        # Public low-accuracy coordinates (shown on the GMN website)
        self.pub_latitude = None
        self.pub_longitude = None
        self.pub_elevation = None

        # Show this camera on the GMN weblog
        self.weblog_enable = True

        # The description that will be shown on the weblog (e.g. location, pointing direction)
        self.weblog_description = ""

        # Camera network (e.g. national networks, used for grouping on the weblog)
        self.network_name = None
        # Camera group (e.g. a camera cluster or a location with multiple cameras)
        self.camera_group_name = None


        self.external_script_run = False
        self.external_script_log = False
        self.auto_reprocess_external_script_run = False
        self.external_script_path = None
        self.external_function_name = "rmsExternal"

        self.reboot_after_processing = False
        self.reboot_lock_file = ".reboot_lock"

        self.time_server = "time.cloudflare.com"

        ##### Capture
        self.deviceID = 0

        # Transport Layer Protocol: tcp or udp
        self.protocol = "tcp"

        # Per-socket UDP receive buffer size in bytes for the rtspsrc element (gst
        # backend). Larger values give RTP bursts more room and prevent UDP
        # RcvbufErrors -> dropped frames. Requires net.core.rmem_max >= this value
        # (see Scripts/UpdateBuffers.sh) or the kernel clamps it back.
        self.udp_buffer_size = 16777216

        # Media backend to use for capture. Options are gst, cv2, or v4l2
        self.media_backend = "gst"

        # Colorspace to use for the gstreamer media backend (e.g. BGR, GRAY8)
        self.gst_colorspace = "BGR"

        # Decoder for the gstreamer media backend (e.g. decodebin, avdec_h264, nvh264dec)
        self.gst_decoder = "avdec_h264"

        # How the legacy GStreamer timestamp origin is anchored (gst backend):
        #   "paused"          - wallclock captured before the PAUSED transition (prerelease default)
        #   "playing_basetime"- wallclock reconstructed from the pipeline base_time right after
        #                       PLAYING (removes the connect-gap scatter; robust to preroll blocking)
        # See BufferedCapture.createGstreamDevice. Default keeps existing behaviour fleet-wide.
        self.origin_anchor = "paused"

        # Max buffers per GStreamer queue element (lower values reduce memory usage on multi-cam systems)
        self.gst_queue_size = 100

        # Path to the json file containing camera settings
        self.camera_settings_path = "./camera_settings.json"

        # ONVIF camera control (Utils.CameraControlONVIF) credentials, port and settings file
        self.onvif_user = "admin"
        self.onvif_password = ""
        self.onvif_port = 80
        self.camera_settings_path_onvif = "./camera_settings_onvif.json"

        # Whether to run the one-time camera setup defined in camera_settings.json
        self.initialize_camera = False

        # Toggle raw video saving in data_dir/video_dir
        self.raw_video_save = False

        # Duration of the raw video segment (seconds)
        self.raw_video_duration = 30

        # Bitrate the raw video is recorded at (Mbit/s), declared by the operator. Used to reserve
        #   disk space for the next capture; None estimates it from the video already on disk
        self.raw_video_bitrate_mbps = None

        # How many seconds of raw video the capture may hold in memory when the disk pauses
        # (writeback bursts, dawn processing) before the camera feels it. The byte cap scales
        # with free memory, so this is safe at any bitrate and on any host.
        self.raw_video_buffer_sec = 60.0

        self.uyvy_pixelformat = False

        self.width = 1280
        self.height = 720
        self.width_device = self.width
        self.height_device = self.height
        self.video_scale_width = None
        self.video_scale_height = None
        self.video_crop = None
        self.fps = 25.0

        # Camera buffer in number of frames. This will applied a buffer/fps correction to
        # the timestamps when in GStreamer Standalone mode
        self.camera_buffer = 1

        # Camera latency in seconds. This will applied an offset to the timestamps
        # when in GStreamer Standalone mode
        self.camera_latency = 0.05


        self.report_dropped_frames = False

        # Region of interest, -1 disables the range
        self.roi_left = -1
        self.roi_right = -1
        self.roi_up = -1
        self.roi_down = -1

        self.brightness = 0
        self.contrast = 0

        self.bit_depth = 8
        self.gamma = 1.0

        # Camera response: 'auto' = decode with the camera's own table when it serves one (science
        # firmware `gamma decode`, saved per night as camera_response.json), else the power law of
        # gamma; 'off' = always the power law. config.response holds the table in use (None = power)
        self.response_table = 'auto'
        self.response = None

        self.ff_format = 'fits'

        # Also store the sub-ADU residual of the average frame, in an extra FITS plane (AVERESID)
        self.ff_avepixel16 = True

        # Also store the sub-code residual of the standard deviation frame, in an extra FITS
        # plane (STDRESID)
        self.ff_stdpixel16 = True
        
        self.fov_w = 64.0
        self.fov_h = 35.0
        # Defaults for the stock IMX291 camera at 25 fps and 720p, which has a rolling shutter
        self.deinterlace_order = -1

        # Rolling shutter scan rate: time to scan the image's rows, in seconds. The stock IMX291
        # firmware keeps the 30 fps line period at 25 fps (HMAX 4400 at 148.5 MHz = 29.63 us) and
        # makes 720p by downscaling all 1080 sensor rows: 1080 x 29.63 us = 32.0 ms at 720p and
        # 1080p alike. Cameras that report their line period (RMSP SEI) override it exactly
        self.scan_rate = 0.032

        self.mask_file = "mask.bmp"

        self.data_dir = "~/RMS_data"
        self.log_dir = "logs"
        self.captured_dir = "CapturedFiles"
        self.archived_dir = "ArchivedFiles"
        self.frame_dir = "FramesFiles"
        self.video_dir = "VideoFiles"
        self.times_dir = "TimeFiles"

        # days of logfiles to keep
        self.logdays_to_keep = 30

        # Console logging level
        self.console_log_level = 'INFO'

        # Log file logging level
        self.log_file_log_level = 'DEBUG'

        # Toggle logging stdout messages
        self.log_stdout = False

        # ArchDirs and bzs to keep
        # keep this many ArchDirs. Zero means keep them all
        self.arch_dirs_to_keep = 20
        # keep this many compressed ArchDirs. Zero means keep them all
        self.bz2_files_to_keep = 20

        # CaptDirs to keep
        # keep this many CapDirs. Zero means keep them all
        self.capt_dirs_to_keep = 8

        # Frame dirs to keep
        # Keep this many frame dirs (days)
        # Zero means keep them all
        self.frame_days_to_keep = 4

        # Video dirs to keep
        # Keep this many video dirs (days)
        # Zero means keep them all
        self.video_days_to_keep = 2

        # Timestamp dirs to keep
        # Keep this many ft file (timestamp) folders (days)
        # Zero means keep them all
        self.times_days_to_keep = 8

        # Space quotas in GB



        # Space allocation for all of rms_data

        # Enable quota management
        self.quota_management_enabled = False


        # Space allocation for all of rms_data
        self.rms_data_quota = None

        # Of that allocation for all of rms_data, this is set aside for archived directories
        self.arch_dir_quota = None

        # Of that allocation for all of rms_data, this is set aside for bz2 files
        self.bz2_files_quota = None

        # Of that allocation for all of rms_data, this is set aside for log files
        self.log_files_quota = None

        # Of that allocation for all of rms_data, this is set aside for continuous capture
        self.continuous_capture_quota = None


        # Extra space to leave on disk for the archive (in GB) after the captured files have been taken
        #   into account
        self.extra_space_gb = 6

        # Enable/disable showing maxpixel on the screen (off by default)
        self.live_maxpixel_enable = False

        # Enable/disable saving a live.jpg file in the data directory with the latest image
        self.live_jpg = False

        # location of ffmpeg if available - default is to assume it is in the path
        self.ffmpeg_binary = 'ffmpeg'

        # Toggle saving of frame time files (FT files) to times_dir
        self.save_frame_times = True

        # Per-star light curves measured on every frame of each block at compression time
        # (RMS.StarLightCurves), saved as LC_*.npz next to each FF. The stars are those of the
        # catalog to catalog_mag_limit as configured
        self.star_light_curves = False

        # Toggle saving video frames at a set interval to the frame_dir
        self.save_frames = True

        # The file extension for saved frames ('jpg' or 'png')
        self.frame_file_type = 'jpg'

        # Set JPEG quality for the saved frames for jpg file type
        self.jpgs_quality = 90

        # Set PNG compression for the saved frames for png file type
        self.png_compression = 3

        # Rebuild the green of raw-saturated highlights in saved DAY frames (magenta under
        # scaled-down WB gains; OpenIPC cameras with podcontrol's WB rung). See RMS.HighlightRebuild.
        self.day_highlight_rebuild = False

        # How: 'chroma' (any camera) or 'invert' (cameras at ISP saturation 255, with the RMSP
        # exposure record; undoes the x1.99 saturation, rebuilds green, re-applies it)
        self.day_highlight_method = 'chroma'

        # Embed each saved frame's exposure record (RMSP SEI: capture time, exposure, gains, WB,
        # temperature) as a JSON line in the PNG/JPEG. See RMS.FrameMetadata.
        self.save_frame_metadata = False

        # Saved frame = mean of this many consecutive frames centred on each save tick, saved as a 16-bit
        # PNG (value = 256 * mean 8-bit code). 1 = the single tick frame. See RMS.FrameStack.
        self.frame_stack = 1

        # Set the time interval for saving video frames (s) aligned on reference epoch (not exposed in .config)
        self.frame_save_aligned_interval = 5.0

        # Set whether to delete, archive, or leave saved frames after making timelapse ('delete', 'tar', 'none')
        self.frame_cleanup = 'delete'

        # State directory of podsky (the pod's sky-loss maps). Where it exists, the frames timelapse archive
        #   takes in podsky's files of the camera's day (RMS.PodskyFiles); where it does not, nothing changes
        self.podsky_state_dir = os.path.join("~", ".local", "state", "podsky")

        # Enable/disable showing a slideshow of last night's meteor detections on the screen during the day
        self.slideshow_enable = False

        # Automatically reprocess broken capture directories
        self.auto_reprocess = True

        # Give up on a capture directory after this many failed auto-reprocess attempts. 0 disables
        #   the guard and retries forever
        self.auto_reprocess_max_attempts = 3

        # Also auto-reprocess nights which look processed but have no directory in ArchivedFiles.
        #   Off by default because retention and quota management delete ArchivedFiles independently
        #   of CapturedFiles, so a missing archive does not reliably mean the night is unprocessed
        self.reprocess_if_archive_missing = False

        # File in the captured directory which records how far processing got and how many
        #   auto-reprocess attempts have failed
        self.processing_status_file = ".rms_processing_status"

        # Flag file which indicates that the previously processed files are loaded during capture resume
        self.capture_resume_flag_file = ".capture_resuming"

        # Wait an additional time (seconds) after the capture is supposed to start. Used for multi-camera 
        #   systems for a staggered capture start
        self.capture_wait_seconds = 0

        # Randomize the wait time between 0 and capture_wait_seconds. Used for multi-camera systems
        self.capture_wait_randomize = False

        # Run detection and the rest of postprocessing at the end of the night, instead of parallel to capture
        self.postprocess_at_end = False

        # Wait an additional time (in seconds) to start the detection thread. If postprocess_at_end is set to 
        #   false, the delay will occur after the beginning of capture, and if it's set to true, the delay 
        #   will occur after the capture ends
        self.postprocess_delay = 0

        # Run capture continuously, during the day or night
        self.continuous_capture = False

        # Switch camera settings between day/night modes, for when continuous_capture is enabled
        self.switch_camera_modes = False

        ##### Upload

        # Flag determining if uploading is enabled or not
        self.upload_enabled = True

        # Flag determining if uploading splitting is enabled or not
        self.upload_split = True

        # Delay upload after files are added to the queue by the given number of minutes
        self.upload_delay = 0

        # Address of the upload server
        self.hostname = ''

        # SSH port
        self.host_port = 22

        # Location of the SSH private key
        self.rsa_private_key = os.path.expanduser("~/.ssh/id_rsa")

        # Name of the file where the upload queue will be stored
        self.upload_queue_file = "FILES_TO_UPLOAD.inf"

        # Directory on server where the files will be uploaded to
        self.remote_dir = 'files'

        # 1 - Normal, 2 - Skip uploading FFs, 3 - Skip FFs and FRs
        self.upload_mode = 1

        self.event_monitor_enabled = True
        self.event_monitor_db_name = "event_monitor.db"
        self.event_monitor_webpage = "https://globalmeteornetwork.org/events/event_watchlist.txt"
        self.event_monitor_remote_dir = "files/event_monitor"
        self.event_monitor_check_interval = 30
        self.event_monitor_check_interval_fast = 5




        ##### Compression

        # RICE_1-compress (lossless) the FF planes that compress: MAXPIXEL, AVEPIXEL, STDPIXEL
        self.hdu_compress = False

        ##### Weave compilation arguments
        self.extra_compile_args = getCompileArgs()
        
        ##### FireballDetection

        self.enable_fireball_detection = True

        self.f = 16                    # subsampling factor
        self.max_time = 25             # maximum time for line finding
        
        # params for Extractor.findPoints()
        self.white_avg_level = 220     # ignore images which have the average frame above this level

        # Minimum angular velocity (deg/s) of a 3D line for fireball extraction; 0 = disabled
        self.fireball_ang_vel_min = 0.0
        self.min_level = 40            # ignore pixel if below this level
        self.min_pixels = 8            # minimum number of pixels required to add event point
        self.k1 = 4                    # k1 factor for thresholding
        self.j1 = 5                    # absolute levels above average in thresholding
        self.max_points_per_frame = 30 # ignore frame if there are too many points in it (ie. flare)
        self.max_per_frame_factor = 10 # multiplied with median number of points for flare detection
        self.max_points = 190          # if there are too many points in total after flare removal, randomize them
        self.min_frames = 4            # minimum number of frames
        
        # params for Extractor.testPoints()
        self.min_points = 4            # minimum number of event points
        
        # params for Extractor.extract()
        self.before = 0.15             # percentage of frames to extrapolate before detected start of meteor trail
        self.after = 0.3               # percentage of frames to extrapolate after detected end of meteor trail
        self.limitForSize = 0.90
        self.minSize = 40
        self.maxSize = 192
        
        # params for Grouping3D
        self.distance_threshold = 4900  # maximum distance between the line and the point to be takes as a part of the same line
        self.gap_threshold = 16900      # maximum allowed gap between points
        self.line_minimum_frame_range = 3   # minimum range of frames that a line should cover (eliminates flash detections)
        self.line_distance_const = 4   # constant that determines the influence of average point distance on the line quality
        self.point_ratio_threshold = 0.7# ratio of how many points must be close to the line before considering searching for another line
        self.max_lines = 5             # maximum number of lines

        ##### MeteorDetection
        
        # KHT detection parameters
        self.ff_min_stars = 10
        
        self.detection_binning_factor = 1
        self.detection_binning_method = 'avg'

        self.k1_det = 1.5 # weight for stddev in thresholding for faint meteor detection
        self.j1_det = 9 # absolute levels above average in thresholding for faint meteor detection
        self.max_white_ratio = 0.07 # maximum ratio of white to all pixels on a thresholded image (used to avoid searching on very messed up images)
        self.time_window_size = 64 # size of the time window which will be slided over the time axis
        self.time_slide = 32 # subdivision size of the time axis (256 will be divided into 256/time_slide parts)
        self.max_lines_det = 30 # maximum number of lines to be found on the time segment with KHT
        self.line_min_dist = 40 # Minimum distance between KHT lines in Cartesian space to merge them (used for merging similar lines after KHT)
        self.stripe_width = 20 # width of the stripe around the line

        # 3D line finding for meteor detection
        self.max_points_det = 600 # maximum number of points during 3D line search in faint meteor detection (used to minimize runtime)
        self.distance_threshold_det = 50**2 # maximum distance between the line and the point to be takes as a part of the same line
        self.gap_threshold_det = 500**2 # maximum allowed gap between points
        self.min_pixels_det = 10 # minimum number of pixels in a strip
        self.line_minimum_frame_range_det = 4 # minimum number of frames per one detection
        self.line_distance_const_det = 4 # constant that determines the influence of average point distance on the line quality
        self.max_time_det = 10 # maximum time in seconds for which line finding algorithm can run

        # 3D line merging parameters
        self.vect_angle_thresh = 20 # angle similarity between 2 lines in a stripe to be merged
        self.frame_extension = 3 # how many frames to check during centroiding before and after the initially determined frame range

        # Number of pixels to dilate the centroid mask beyond the thresholded image
        self.centroid_dilation = 2

        # Centroid filtering parameters
        self.centroids_max_deviation = 2 # maximum deviation of a centroid point from a LSQ fitted line (if above max, it will be rejected)
        self.centroids_max_distance = 30 # maximum distance in pixels between centroids (used for filtering spurious centroids)

        # Angular velocity filtering parameter - detections slower or faster than these angular velocities
        # will be rejected (deg/s)
        self.ang_vel_min = 0.5
        self.ang_vel_max = 35.0

        # By default the peak of the meteor should be at least 16x brighter than the background. This is the multiplier that scales this number (1.0 = 16x).
        self.min_patch_intensity_multiplier = 0.0

        # Minimum signal to noise ratio of a whole track (sum of per-frame intensities over the noise of
        # that sum), a statistical acceptance test independent of the per-pixel threshold. 0 = disabled
        self.track_snr_min = 0.0

        # FF meteor photometry (RMS/Routines/FFMeteorPhotometry.py): report an unthresholded aperture
        # sum around each frame's segment instead of the threshold-passer sum, corrected for the light
        # the FF drops at frame boundaries. Photometry only - detection decisions are unchanged
        self.ff_aperture_photometry = True
        self.ff_aperture_halfwidth = 4.5
        self.ff_aperture_margin = 6.0
        self.ff_split_correction = True
        self.ff_split_correction_max_loss = 0.25

        # Filtering by machine learning
        self.ml_filter = 0.5

        # Path to the ML model
        self.ml_model_file = 'hyper_model.tflite'
        self.ml_model_path = os.path.join(self.rms_root_dir, "share", self.ml_model_file)

        # Detection border (in pixels) - detections too close to the border of the mask will be rejected
        self.detection_border = 5

        # Number of CPU cores to use for detection. 0 means all available cores, -1 all but one core (default)
        self.num_cores = -1

        ##### StarExtraction

        # Extraction parameters
        self.max_global_intensity = 230 # maximum median intensity of an image (8-bit scale) before it is discarded as too bright to contain stars
        self.border = 10 #  apply a mask on the detections by removing all that are too close to the given image border (in pixels)
        self.neighborhood_size = 10 # size of the neighbourhood for the maximum search (in pixels)
        self.intensity_threshold = 5 # a threshold for cutting the detections which are too faint (0-255)
        self.max_stars = 200 # An upper limit on number of stars before the PSF fitting (more than that would take too long to process)

        # PSF fit and filtering
        self.segment_radius = 4 # radius (in pixels) of image segment around the detected star on which to perform the fit
        self.roundness_threshold = 0.5 # minimum ratio of 2D Gaussian sigma X and sigma Y to be taken as a stars (hot pixels are narrow, while stars are round)
        self.star_gate_factor = 3.0 # star candidacy gate as a multiple of the measured
                                    # image-noise contrast (dimensionless; the gate is
                                    # noise-adaptive - lower = deeper + more false
                                    # candidates, higher = shallower + cleaner). Per
                                    # camera: fixed-pattern-dominated sensors need 10-15,
                                    # measured by SkyFit2's star detection tuner
        self.max_feature_ratio = 0.8 # maximum ratio between 2 sigma of the star and the image segment area

        # Hot pixel blacklist - for cameras with in-camera hot pixel filtering disabled. Detections
        # which recur at the same pixel across the night are blacklisted in hot_pixels_file
        # (config dir), removed from CALSTARS, and excluded from the ff_min_stars meteor gate
        # during capture. The file is re-read on every FF, so external updates (SkyFit priming,
        # python -m RMS.HotPixels) take effect immediately, even mid-capture.
        self.hot_pixels_filter = True
        self.hot_pixels_file = 'hotpixels.json'
        self.hot_pixels_radius = 2.0 # match/cluster radius in pixels
        self.hot_pixels_min_count = 15 # a pixel must recur on at least this many FFs...
        self.hot_pixels_min_frac = 0.01 # ...and on this fraction of the night's star-bearing FFs.
                                        # Kept low on purpose: the PSF roundness filter hides hot
                                        # pixels on most FFs and their surfacing rate swings
                                        # night-to-night (1-10% measured on US005A), so the real
                                        # discriminators are the coverage/drift/span gates - chance
                                        # coincidences at one pixel reaching even the min_count
                                        # floor are Poisson-negligible
        self.hot_pixels_min_span_minutes = 45.0 # recurrence must span this much of the night
        self.hot_pixels_max_age_days = 14 # entries unseen for this many days are dropped


        ##### Calibration
        self.use_flat = False
        self.flat_file = 'flat.bmp'
        self.flat_min_imgs = 20

        self.use_dark = False
        self.dark_file = 'dark.bmp'

        self.star_catalog_path = os.path.join(self.rms_root_dir, 'Catalogs')
        self.star_catalog_file = 'GMN_StarCatalog'

        # Catalog band ratios for Sony CMOS cameras
        #                                   B     V     R     I    G     BP    RP
        self.star_catalog_band_ratios = [0.15, 0.30, 0.25, 0.30, 0.00, 0.0, 0.00]

        self.platepar_name = 'platepar_cmn2010.cal'
        self.platepars_flux_recalibrated_name = 'platepars_flux_recalibrated.json'

        # Flux noise term (RMS.MeteorNoise): correct the meteor limiting magnitude for how the meteor
        # detection threshold (k1_det, j1_det, frame-to-frame noise) compares with the star gate the
        # sensitivity map was measured with. Needs a sensitivity map fitted with the star gate
        # reference; without one the flux runs as before
        self.flux_noise_term = True

        # Calibration constant of the noise term (mag): the camera whose meteor threshold sits this
        # far above its star gate in linear light gets no correction. Sets the absolute flux scale,
        # so it is one network-wide value (Utils/CalibrateMeteorNoise.py), not a per-camera one
        self.flux_noise_c0 = 2.5
        self.platepars_recalibrated_name = 'platepars_all_recalibrated.json'

        # Platepar template directory
        self.platepar_template_dir = os.path.join(self.rms_root_dir, 'share', 'platepar_templates')

        # Name of the platepar file on the server
        self.platepar_remote_name = 'platepar_latest.cal'
        self.remote_platepar_dir = 'platepars'

        # Download remote mask
        self.mask_download_permissive = True
        self.mask_remote_name = 'mask_latest.bmp'
        self.remote_mask_dir = 'masks'


        self.catalog_mag_limit = 5.5

        # The catalog_mag_limit as set in the config file. Processing may change catalog_mag_limit
        # at run time (e.g. inferring it from the detected stars); this keeps the operator's value,
        # which decides whether automatic code may use the full GMN catalog.
        self.catalog_mag_limit_configured = self.catalog_mag_limit

        self.calstars_files_N = 400 # How many calstars FF files to evaluate

        self.calstars_min_stars = 500 # Minimum number of stars to use

        # Minimum acceptable calibration residual (px)
        self.dist_check_threshold = 0.33 

        # Threshold for quick recalibration (px)
        self.dist_check_quick_threshold = 0.4 

        self.min_matched_stars = 20

        # Maximum number of stars to use for recalibration on a single FF
        self.recalibration_max_stars = 200

        # Minimum fraction of detected stars that a per-FF recalibration fit
        #   must match to be accepted (guards against sparse spurious fits
        #   chaining forward on cloudy nights)
        self.recalibration_min_match_fraction = 0.6

        ##### Thumbnails
        self.thumb_bin = 4
        self.thumb_stack = 5
        self.thumb_n_width = 10

        ##### Stack
        self.stack_mask = False


        ##### Timelapse
        self.timelapse_generate_captured = True
        self.timelapse_generate_from_frames = True

        # Concurrent flux stages allowed per MACHINE, across every station on it.
        # Co-located cameras share a sunrise, so their night processing reaches its
        # heavy phase together, and that phase's cost is set by the night's star
        # record count rather than by camera resolution - it does not shrink with
        # smaller sensors. Six coinciding peaks is what OOM-kills a multi-camera
        # box. A single-camera station always gets a slot, so this default is a
        # no-op there. 0 disables the gate.
        self.flux_stage_slots = 2

        # Concurrent passes over the captured FF files allowed per MACHINE, for the thumbnails, stack
        # and timelapse made when a night is archived. Each pass reads tens of GB; on one hard disk
        # several at once only compete for it, and are no faster together than one after another.
        # A single-camera station always gets the slot. 0 disables the gate.
        self.archive_pass_slots = 1

        # H.264 CRF of the frames timelapse (colour; grayscale uses CRF + 2)
        self.timelapse_frames_crf = 25

        # x264 threads for the frames timelapse
        self.timelapse_frames_threads = 2

        # Exposure de-jump of the frames timelapse: frames with exposure metadata are scaled to the
        # exposure smoothed over this time scale (s), so exposure steps become ramps. Frames are only
        # darkened, never brightened, so no highlight is clipped. 0 disables.
        self.timelapse_frames_dejump_s = 120.0

        # 10-bit frames timelapse (H.264 High 10, keeps the 16-bit stacked frames' precision): CRF per
        # mode (constant quantizer), raised together for a day predicted over the size budget (MB per
        # camera-day, 0 = no budget), but never past the per-mode maximum (quality wins)
        self.timelapse_frames_10bit = False
        self.timelapse_frames_crf_day = 16.0
        self.timelapse_frames_crf_night = 22.0
        self.timelapse_frames_crf_max_day = 20.0
        self.timelapse_frames_crf_max_night = 25.0
        self.timelapse_frames_budget_mb = 300.0


        #### Shower association

        # Path to the shower file
        self.shower_path = os.path.join(self.rms_root_dir, 'share')
        self.shower_file_name = 'established_showers.csv'

        # Path to flux showers
        self.showers_flux_file_name = 'flux_showers.csv'

        # Path to file with shower activity parameters
        self.shower_activity_file_name = "flux_activity.csv"

        # Sporadic ZHR to be used in the dial on the flux website
        self.background_sporadic_zhr = 25

        # Path to the template flux dial SVG file
        self.flux_dial_template_svg = os.path.join(self.rms_root_dir, 'share', 'flux_dial_template.svg')

        # Name of the yearly ZHR overview plot
        self.yearly_zhr_plot_name = 'yearly_zhr_overview.png'

        # colour scheme to use for showers
        self.shower_color_map = 'viridis'
        self.sporadic_color ='gray'


        #### EGM96 vs WGS84 heights file

        self.egm96_path = os.path.join(self.rms_root_dir, 'share')
        self.egm96_file_name = 'WW15MGH.DAC'

        # How many degrees in solar longitude to check from the shower peak for showers that don't have
        # a specified beginning and end
        self.shower_lasun_threshold = 2.0

        # Maximum distance from shower radiant (degrees)
        self.shower_max_radiant_separation = 7.5

        #### Event Monitor

        self.event_monitor_db_name = "event_monitor.db"


def normalizeParameter(param, config, binning=1):
    """ Normalize detection parameters for fireball detection to be size independent.
    
    Arguments:
        param: [float] parameter to be normalized
        config: [Config]
        binning: [int] Bin multiplier.
        
    Return:
        normalized param
    """

    width_factor = config.width/binning/config.f/720
    height_factor = config.height/binning/config.f/576

    return param*width_factor*height_factor


def normalizeParameterMeteor(param, config, binning=1):
    """ Normalize detection parameters for fireball detection to be size independent.
    
    Arguments:
        param: [float] parameter to be normalized
        config: [Config]
        binning: [int] Bin multiplier.
        
    Return:
        normalized param
    """

    width_factor = config.width/binning/720
    height_factor = config.height/binning/576

    return param*width_factor*height_factor



def removeInlineComments(cfgparser, delimiter):
    """ Removes inline comments from config file. """
    for section in cfgparser.sections():
        [cfgparser.set(section, item[0], item[1].split(delimiter)[0].strip()) for item in cfgparser.items(section)]



def parse(path, strict=True):
    """ Parses config file at the given path and returns the corresponding Config object.

    Arguments:
        path: [str] path to file (.config or dfnstation.cfg)
        strict: [bool]

    Returns:
        config: [Config]

    """

    delimiter = ";"

    try:
        # Python 3
        parser = RawConfigParser(inline_comment_prefixes=(delimiter), strict=strict)

        parser.read(path, encoding='utf-8')

    except:
        # Python 2
        parser = RawConfigParser()

        parser.read(path)


    # Remove inline comments
    removeInlineComments(parser, delimiter)
    
    config = Config()

    # Store parsed config file name
    config.config_file_name = path
    config.config_file_path = os.path.dirname(path)

    # Parse an RMS config file
    if os.path.basename(path).endswith('.config'):
        parseConfigFile(config, parser)

    # Parse a DFN config file
    elif os.path.basename(path) == 'dfnstation.cfg':
        parseDFNStation(config, parser)

    else:
        raise RuntimeError('Unknown config file name: {}'.format(os.path.basename(path)))


    # Disable upload if the default station name is used
    if config.stationID == "XX0001":
        log.warning("Disabled upload because the default station code is used!")
        config.upload_enabled = False
    

    return config



def parseConfigFile(config, parser):
    parseSystem(config, parser)
    parseCapture(config, parser)
    parseBuildArgs(config, parser)
    parseUpload(config, parser)
    parseCompression(config, parser)
    parseFireballDetection(config, parser)
    parseMeteorDetection(config, parser)
    parseStarExtraction(config, parser)
    parseCalibration(config, parser)
    parseThumbnails(config, parser)
    parseStack(config, parser)
    parseTimelapse(config, parser)
    parseColors(config, parser)


def parseDFNStation(config, parser):
    section = 'station'
    if not parser.has_section(section):
        return

    if parser.has_option(section, "location"):
        config.stationID = parser.get(section, "location").replace("_", "").replace(" ", "")

    if parser.has_option(section, "lat"):
        config.latitude = parser.getfloat(section, "lat")

    if parser.has_option(section, "lon"):
        config.longitude = parser.getfloat(section, "lon")

    if parser.has_option(section, "altitude"):
        config.elevation = parser.getfloat(section, "altitude")

    config.fov_h = 150
    config.fov_w = 200
    config.width = 7360
    config.height = 4912
    config.fps = 20
    config.gamma = 1
    config.bit_depth = 16
    config.catalog_mag_limit = 4.5

    config.star_catalog_path = 'Catalogs'
    config.star_catalog_file = 'GMN_StarCatalog'
    config.platepar_name = 'platepar_cmn2010.cal'
    config.deinterlace_order = -2


def parseSystem(config, parser):
    
    section= "System"
    if not parser.has_section(section):
        raise RuntimeError("Not configured!")
    
    try:
        config.stationID = parser.get(section, "stationID")
    except NoOptionError:
        raise RuntimeError("Not configured!")


    if parser.has_option(section, "latitude"):
        config.latitude = parser.getfloat(section, "latitude")

    if parser.has_option(section, "longitude"):
        config.longitude = parser.getfloat(section, "longitude")

    if parser.has_option(section, "elevation"):
        config.elevation = parser.getfloat(section, "elevation")
        

    if parser.has_option(section, "cams_code"):
        config.cams_code = parser.getint(section, "cams_code")


    if parser.has_option(section, "weblog_enable"):
        config.weblog_enable = parser.getboolean(section, "weblog_enable")

    if parser.has_option(section, "weblog_description"):
        config.weblog_description = parser.get(section, "weblog_description")

    if parser.has_option(section, "network_name"):
        config.network_name = parser.get(section, "network_name")
        if config.network_name.lower() == "none":
            config.network_name = None

    if parser.has_option(section, "camera_group_name"):
        config.camera_group_name = parser.get(section, "camera_group_name")
        if config.camera_group_name.lower() == "none":
            config.camera_group_name = None
    
    if parser.has_option(section, "external_script_run"):
        config.external_script_run = parser.getboolean(section, "external_script_run")

    if parser.has_option(section, "external_script_log"):
        config.external_script_log = parser.getboolean(section, "external_script_log")

    if parser.has_option(section, "auto_reprocess_external_script_run"):
        config.auto_reprocess_external_script_run = parser.getboolean(section, 
            "auto_reprocess_external_script_run")

    if parser.has_option(section, "external_script_path"):
        config.external_script_path = parser.get(section, "external_script_path")

    if parser.has_option(section, "external_function_name"):
        config.external_function_name = parser.get(section, "external_function_name")


    if parser.has_option(section, "reboot_after_processing"):
        config.reboot_after_processing = parser.getboolean(section, "reboot_after_processing")

    if parser.has_option(section, "reboot_lock_file"):
        config.reboot_lock_file = parser.get(section, "reboot_lock_file")

    if parser.has_option(section, "flux_stage_slots"):
        config.flux_stage_slots = max(0, parser.getint(section, "flux_stage_slots"))

    if parser.has_option(section, "archive_pass_slots"):
        config.archive_pass_slots = max(0, parser.getint(section, "archive_pass_slots"))

    if parser.has_option(section, "time_server"):
        time_server = parser.get(section, "time_server").strip()
        if time_server != '':
            config.time_server = time_server

    if parser.has_option(section, "event_monitor_db_name"):
        config.event_monitor_db_name = parser.get(section, "event_monitor_db_name")


    if parser.has_option(section, "public_latitude"):
        config.pub_latitude = parser.getfloat(section, "public_latitude")

    if parser.has_option(section, "public_longitude"):
        config.pub_longitude = parser.getfloat(section, "public_longitude")

    if parser.has_option(section, "public_elevation"):
        config.pub_elevation = parser.getfloat(section, "public_elevation")


def parseCapture(config, parser):
    section = "Capture"
    
    if not parser.has_section(section):
        return

    if parser.has_option(section, "data_dir"):
        
        config.data_dir = parser.get(section, "data_dir")

        # Parse the home folder appropriately
        if config.data_dir[0] == '~':
            
            config.data_dir = config.data_dir.replace('~', '')
            
            # Remove the directory separator if it is at the beginning of the path
            if config.data_dir[0] == os.sep:
                config.data_dir = config.data_dir[1:]
            
            config.data_dir = os.path.join(os.path.expanduser('~'), config.data_dir)
    

    if parser.has_option(section, "log_dir"):
        config.log_dir = parser.get(section, "log_dir")

    if parser.has_option(section, "logdays_to_keep"):
        config.logdays_to_keep = int(parser.get(section, "logdays_to_keep"))

    log_level_mapping = {0: 'CRITICAL',1: 'ERROR',2: 'WARNING',3: 'INFO',4: 'DEBUG'}
    
    if parser.has_option(section, "console_log_level"):
        config.console_log_level = parser.getint(section, "console_log_level")
        config.console_log_level = log_level_mapping[min(max(config.console_log_level, 0), 4)]

    if parser.has_option(section, "log_file_log_level"):
        config.log_file_log_level = parser.getint(section, "log_file_log_level")
        config.log_file_log_level = log_level_mapping[min(max(config.log_file_log_level, 0), 4)]

    if parser.has_option(section, "log_stdout"):
        config.log_stdout = parser.getboolean(section, "log_stdout")

    if parser.has_option(section, "arch_dirs_to_keep"):
        config.arch_dirs_to_keep = int(parser.get(section, "arch_dirs_to_keep"))

    if parser.has_option(section, "bz2_files_to_keep"):
        config.bz2_files_to_keep = int(parser.get(section, "bz2_files_to_keep"))

    if parser.has_option(section, "capt_dirs_to_keep"):
        config.capt_dirs_to_keep = int(parser.get(section, "capt_dirs_to_keep"))

    if parser.has_option(section, "frame_days_to_keep"):
        config.frame_days_to_keep = int(parser.get(section, "frame_days_to_keep"))

    if parser.has_option(section, "video_days_to_keep"):
        config.video_days_to_keep = int(parser.get(section, "video_days_to_keep"))

    if parser.has_option(section, "times_days_to_keep"):
        config.times_days_to_keep = int(parser.get(section, "times_days_to_keep"))

    if parser.has_option(section, "quota_management_enabled"):
        config.quota_management_enabled = parser.getboolean(section, "quota_management_enabled")

    # Legacy option for quota management
    if parser.has_option(section, "quota_management_disabled"):
        config.quota_management_enabled = not parser.getboolean(section, "quota_management_disabled")

    if parser.has_option(section, "rms_data_quota"):
        config.rms_data_quota = float(parser.get(section, "rms_data_quota"))

    if parser.has_option(section, "arch_dir_quota"):
        config.arch_dir_quota = float(parser.get(section, "arch_dir_quota"))

    if parser.has_option(section, "bz2_files_quota"):
        config.bz2_files_quota = float(parser.get(section, "bz2_files_quota"))

    if parser.has_option(section, "log_files_quota"):
        config.log_files_quota = float(parser.get(section, "log_files_quota"))

    if parser.has_option(section, "continuous_capture_quota"):
        config.continuous_capture_quota = float(parser.get(section, "continuous_capture_quota"))

    if parser.has_option(section, "captured_dir"):
        config.captured_dir = parser.get(section, "captured_dir")
    
    if parser.has_option(section, "archived_dir"):
        config.archived_dir = parser.get(section, "archived_dir")

    if parser.has_option(section, "frame_dir"):
        config.frame_dir = parser.get(section, "frame_dir")

    if parser.has_option(section, "video_dir"):
        config.video_dir = parser.get(section, "video_dir")

    if parser.has_option(section, "times_dir"):
        config.times_dir = parser.get(section, "times_dir")

    if parser.has_option(section, "width"):
        config.width = parser.getint(section, "width")

        # Save original input image size
        config.width_device = config.width

       
    if parser.has_option(section, "height"):
        config.height = parser.getint(section, "height")

        # Save original input image size
        config.height_device = config.height


    # for scaling and or cropping source raw video for further processing
    if parser.has_option(section, "video_scale_width"):
        config.video_scale_width = parser.getint(section, "video_scale_width")

    if parser.has_option(section, "video_scale_height"):
        config.video_scale_height = parser.getint(section, "video_scale_height")

    if parser.has_option(section, "video_crop"):
        config.video_crop = parser.get(section, "video_crop").strip()
        # Treat an empty value or the literal "none" as disabled
        if config.video_crop == "" or config.video_crop.lower() == "none":
            config.video_crop = None


    if parser.has_option(section, "report_dropped_frames"):
        config.report_dropped_frames = parser.getboolean(section, "report_dropped_frames")


    # Parse the region of interest boundaries
    if parser.has_option(section, "roi_left"):
        config.roi_left = parser.getint(section, "roi_left")

    if parser.has_option(section, "roi_right"):
        config.roi_right = parser.getint(section, "roi_right")

    if parser.has_option(section, "roi_up"):
        config.roi_up = parser.getint(section, "roi_up")

    if parser.has_option(section, "roi_down"):
        config.roi_down = parser.getint(section, "roi_down")


    # Compute the width and the height from the region of interest, if given
    if config.roi_left > config.roi_right:
        config.roi_left, config.roi_right = config.roi_right, config.roi_left

    if (config.roi_left < 0) or (config.roi_left > config.width):
        config.roi_left = 0

    if (config.roi_right < 0) or (config.roi_right > config.width):
        config.roi_right = config.width

    # Choose the correct ROI for up/down
    if config.roi_up > config.roi_down:
        config.roi_up, config.roi_down = config.roi_down, config.roi_up

    if (config.roi_up < 0) or (config.roi_up > config.height):
        config.roi_up = 0

    if (config.roi_down < 0) or (config.roi_down > config.height):
        config.roi_down = config.height


    # Recompute the width and height from ROI
    config.width = config.roi_right - config.roi_left
    config.height = config.roi_down - config.roi_up


    if parser.has_option(section, "brightness"):
        config.brightness = parser.getint(section, "brightness")

    if parser.has_option(section, "contrast"):
        config.contrast = parser.getint(section, "contrast")

    if parser.has_option(section, "bit_depth"):
        config.bit_depth = parser.getint(section, "bit_depth")

    if parser.has_option(section, "gamma"):
        config.gamma = parser.getfloat(section, "gamma")

    if parser.has_option(section, "response_table"):
        config.response_table = parser.get(section, "response_table").strip().lower()
    
    if parser.has_option(section, "device"):
        config.deviceID = parser.get(section, "device")

    # Try converting the device ID to integer (meaning that it is a real device
    try:
        config.deviceID = int(config.deviceID)
    except:

        # If it fails, it's probably a RTSP stream
        pass

    if parser.has_option(section, "protocol"):
        config.protocol = parser.get(section, "protocol").strip().lower()

    if parser.has_option(section, "udp_buffer_size"):
        config.udp_buffer_size = parser.getint(section, "udp_buffer_size")

    if parser.has_option(section, "media_backend"):
        config.media_backend = parser.get(section, "media_backend").strip().lower()

    if parser.has_option(section, "gst_colorspace"):
        gst_colorspace = parser.get(section, "gst_colorspace").strip()

        # Normalize the formats explicitly supported by RMS, while preserving the case of other
        # GStreamer formats (e.g. RGBx and v210) whose canonical names are case-sensitive.
        supported_gst_colorspaces = {'bgr': 'BGR', 'gray8': 'GRAY8'}
        config.gst_colorspace = supported_gst_colorspaces.get(gst_colorspace.lower(), gst_colorspace)

    if parser.has_option(section, "gst_decoder"):
        config.gst_decoder = parser.get(section, "gst_decoder")

    if parser.has_option(section, "origin_anchor"):
        config.origin_anchor = parser.get(section, "origin_anchor").strip().lower()

    if parser.has_option(section, "gst_queue_size"):
        # Clamp to >= 1: in GStreamer max-size-buffers=0 means *unlimited*, which would
        # defeat the purpose of this setting and risk OOM.
        config.gst_queue_size = max(1, parser.getint(section, "gst_queue_size"))

    if parser.has_option(section, "camera_settings_path") and os.path.isfile(parser.get(section, "camera_settings_path")):
        config.camera_settings_path = parser.get(section, "camera_settings_path")
    else:
        station_specific_file = os.path.expanduser(os.path.join(config.config_file_path,'camera_settings.json'))
        if os.path.isfile(station_specific_file):
            config.camera_settings_path = station_specific_file
        else:    
            config.camera_settings_path = './camera_settings.json'
    print(f'Camera settings file: {config.camera_settings_path}')

    if parser.has_option(section, "onvif_user"):
        config.onvif_user = parser.get(section, "onvif_user")

    if parser.has_option(section, "onvif_password"):
        config.onvif_password = parser.get(section, "onvif_password")

    if parser.has_option(section, "onvif_port"):
        config.onvif_port = parser.getint(section, "onvif_port")

    if parser.has_option(section, "camera_settings_path_onvif"):
        config.camera_settings_path_onvif = parser.get(section, "camera_settings_path_onvif")

    if parser.has_option(section, "initialize_camera"):
        config.initialize_camera = parser.getboolean(section, "initialize_camera")

    if parser.has_option(section, "raw_video_save"):
        config.raw_video_save = parser.getboolean(section, "raw_video_save")

    if parser.has_option(section, "raw_video_duration"):
        config.raw_video_duration = parser.getfloat(section, "raw_video_duration")

        # If the duration is negative, set it to 256 frames at the current FPS
        if config.raw_video_duration < 0:
            config.raw_video_duration = 256.0/float(config.fps)

    if parser.has_option(section, "raw_video_bitrate_mbps"):
        config.raw_video_bitrate_mbps = parser.getfloat(section, "raw_video_bitrate_mbps")

    if parser.has_option(section, "raw_video_buffer_sec"):
        config.raw_video_buffer_sec = parser.getfloat(section, "raw_video_buffer_sec")


    if parser.has_option(section, "force_v4l2"):
        force_v4l2 = parser.getboolean(section, "force_v4l2")

        if force_v4l2:
            config.media_backend = "v4l2"

    if parser.has_option(section, "uyvy_pixelformat"):
        config.uyvy_pixelformat = parser.getboolean(section, "uyvy_pixelformat")

    if parser.has_option(section, "fps"):
        config.fps = parser.getfloat(section, "fps")

        # Limit the FPS to 1 million, as the time precision of datetime is 1 us
        if config.fps > 1000000:
            config.fps = 1000000
            log.warning("The FPS has been limited to 1,000,000!")

    if parser.has_option(section, "camera_buffer"):
        config.camera_buffer = parser.getint(section, "camera_buffer")

    if parser.has_option(section, "camera_latency"):
        config.camera_latency = parser.getfloat(section, "camera_latency")

    if parser.has_option(section, "ff_format"):
        config.ff_format = parser.get(section, "ff_format")

    if parser.has_option(section, "ff_avepixel16"):
        config.ff_avepixel16 = parser.getboolean(section, "ff_avepixel16")

    if parser.has_option(section, "ff_stdpixel16"):
        config.ff_stdpixel16 = parser.getboolean(section, "ff_stdpixel16")

    if parser.has_option(section, "fov_w"):
        config.fov_w = parser.getfloat(section, "fov_w")

    if parser.has_option(section, "fov_h"):
        config.fov_h = parser.getfloat(section, "fov_h")


    if (config.fov_w <= 0) or (config.fov_h <= 0):
        log.error('The field of view in the config file (fov_h and fov_w) have to be positive numbers!')
        log.error('Make sure to set the approximate FOV size correctly!')
        sys.exit()


    if parser.has_option(section, "deinterlace_order"):
        config.deinterlace_order = parser.getint(section, "deinterlace_order")

    if parser.has_option(section, "scan_rate"):
        scan_rate_str = parser.get(section, "scan_rate")
        # Convert fraction to float if needed. (e.g. 1/30 = 0.0333333)
        if '/' in scan_rate_str:
            numerator, denominator = map(float, scan_rate_str.split('/'))
            config.scan_rate = numerator/denominator
        else:
            config.scan_rate = float(scan_rate_str)

    if parser.has_option(section, "mask"):
        config.mask_file = os.path.basename(parser.get(section, "mask"))


    if parser.has_option(section, "extra_space_gb"):
        config.extra_space_gb = parser.getfloat(section, "extra_space_gb")


    # Enable/disable showing maxpixel on the screen
    if parser.has_option(section, "live_maxpixel_enable"):
        config.live_maxpixel_enable = parser.getboolean(section, "live_maxpixel_enable")

    # Enable/disable showing maxpixel on the screen
    if parser.has_option(section, "live_jpg"):
        config.live_jpg = parser.getboolean(section, "live_jpg")

    # Toggle saving of frame time files (FT files) to times_dir
    if parser.has_option(section, "save_frame_times"):
        config.save_frame_times = parser.getboolean(section, "save_frame_times")

    # Per-star light curves at compression time
    if parser.has_option(section, "star_light_curves"):
        config.star_light_curves = parser.getboolean(section, "star_light_curves")
    
    # obtain the path to a working ffmpeg, if available
    config.ffmpeg_binary = isFfmpegWorking()

    # Enable/disable saving video frames - automatically off if FFmpeg is missing.
    # If the option is absent from the config, fall back to the class default.
    save_requested = parser.getboolean(section, "save_frames", fallback=config.save_frames)
    if save_requested and not config.ffmpeg_binary:
        log.warning("save_frames requested but FFmpeg not available - disabling.")
        config.save_frames = False
    else:
        config.save_frames = save_requested

    if parser.has_option(section, "frame_file_type"):
        config.frame_file_type = parser.get(section, "frame_file_type").strip().lower()

    # Load the JPEG quality
    if parser.has_option(section, "jpgs_quality"):
        config.jpgs_quality = parser.getint(section, "jpgs_quality")

        # Must be an integer between 0 and 100
        if not 0 <= config.jpgs_quality <= 100:
            config.jpgs_quality = 90
            log.warning("The jpgs_quality must be between 0 and 100. It has been reset to 90!")

    # Load the PNG compression
    if parser.has_option(section, "png_compression"):
        config.png_compression = parser.getint(section, "png_compression")

        # Must be an integer between 0 and 9
        if not 0 <= config.png_compression <= 9:
            config.png_compression = 3
            log.warning("The png_compression must be between 0 and 9. It has been reset to 3!")


    # Rebuild the green of raw-saturated highlights in saved day frames
    if parser.has_option(section, "day_highlight_rebuild"):
        config.day_highlight_rebuild = parser.getboolean(section, "day_highlight_rebuild")

    if parser.has_option(section, "day_highlight_method"):
        config.day_highlight_method = parser.get(section, "day_highlight_method").strip().lower()
        if config.day_highlight_method not in ("chroma", "invert"):
            log.warning("day_highlight_method must be 'chroma' or 'invert', not '{0}'. "
                        "It has been reset to 'chroma'!".format(config.day_highlight_method))
            config.day_highlight_method = "chroma"

    # Embed per-frame exposure metadata in saved frames
    if parser.has_option(section, "save_frame_metadata"):
        config.save_frame_metadata = parser.getboolean(section, "save_frame_metadata")

    # Burst stacking of the saved frames
    if parser.has_option(section, "frame_stack"):
        config.frame_stack = parser.getint(section, "frame_stack")
        if not 1 <= config.frame_stack <= 32:
            log.warning("frame_stack must be 1..32, not {0}. It has been reset to 1!".format(config.frame_stack))
            config.frame_stack = 1

    # Load the interval for saving video frame
    if parser.has_option(section, "frame_save_aligned_interval"):
        config.frame_save_aligned_interval = parser.getfloat(section, "frame_save_aligned_interval")

    # Set whether to delete, archive, or leave saved frames after making timelapse ('delete', 'tar', 'none')
    if parser.has_option(section, "frame_cleanup"):
        config.frame_cleanup = parser.get(section, "frame_cleanup").strip().lower()

    # State directory of podsky, whose files of the day go into the frames timelapse archive
    if parser.has_option(section, "podsky_state_dir"):
        config.podsky_state_dir = parser.get(section, "podsky_state_dir").strip()

    # Enable/disable showing a slideshow of last night's meteor detections on the screen during the day
    if parser.has_option(section, "slideshow_enable"):
        config.slideshow_enable = parser.getboolean(section, "slideshow_enable")


    # Enable/disable auto reprocessing
    if parser.has_option(section, "auto_reprocess"):
        config.auto_reprocess = parser.getboolean(section, "auto_reprocess")

    # Load the cap on failed auto-reprocess attempts per capture directory
    if parser.has_option(section, "auto_reprocess_max_attempts"):
        config.auto_reprocess_max_attempts = int(parser.get(section, "auto_reprocess_max_attempts"))

        if config.auto_reprocess_max_attempts < 0:
            config.auto_reprocess_max_attempts = 0

    # Enable/disable reprocessing nights whose ArchivedFiles directory is missing
    if parser.has_option(section, "reprocess_if_archive_missing"):
        config.reprocess_if_archive_missing = parser.getboolean(section,
            "reprocess_if_archive_missing")

    # Load name of the capture resume flag file
    if parser.has_option(section, "capture_resume_flag_file"):
        config.capture_resume_flag_file = parser.get(section, "capture_resume_flag_file")


    # Load the time for waiting after the capture is supposed to start, to stagger multi-camera start times
    if parser.has_option(section, "capture_wait_seconds"):
        config.capture_wait_seconds = parser.getint(section, "capture_wait_seconds")

    # Load if the capture time should be randomized
    if parser.has_option(section, "capture_wait_randomize"):
        config.capture_wait_randomize = parser.getboolean(section, "capture_wait_randomize")


    # Run detection and the rest of postprocessing at the end of the night, instead of in parallel to capture
    if parser.has_option(section, "postprocess_at_end"):
        config.postprocess_at_end = parser.getboolean(section, "postprocess_at_end")

    # Load the time for waiting before postprocessing begins
    if parser.has_option(section, "postprocess_delay"):
        config.postprocess_delay = parser.getint(section, "postprocess_delay")

    # Load option to run capture continuously, during the day or night
    if parser.has_option(section, "continuous_capture"):
        config.continuous_capture = parser.getboolean(section, "continuous_capture")

    # Load option to switch camera settings between day/night modes, for when continuous_capture is enabled
    if parser.has_option(section, "switch_camera_modes"):
        config.switch_camera_modes = parser.getboolean(section, "switch_camera_modes")


def parseUpload(config, parser):
    section = "Upload"
    
    if not parser.has_section(section):
        return

    # Enable/disable upload
    if parser.has_option(section, "upload_enabled"):
        config.upload_enabled = parser.getboolean(section, "upload_enabled")

    # Enable uploading images in one archive and data derived from images in another
    if parser.has_option(section, "upload_split"):
        config.upload_split = parser.getboolean(section, "upload_split")

    # Address of the upload server
    if parser.has_option(section, "hostname"):
        config.hostname = parser.get(section, "hostname")

    # Upload delay
    if parser.has_option(section, "upload_delay"):
        config.upload_delay = parser.getfloat(section, "upload_delay")

    # SSH port
    if parser.has_option(section, "host_port"):
        config.host_port = parser.getint(section, "host_port")

    # Location of the SSH private key
    if parser.has_option(section, "rsa_private_key"):
        config.rsa_private_key = os.path.expanduser(parser.get(section, "rsa_private_key"))

    # Name of the file where the upload queue will be stored
    if parser.has_option(section, "upload_queue_file"):
        config.upload_queue_file = parser.get(section, "upload_queue_file")

    # Directory on the server where the detected files will be uploaded to
    if parser.has_option(section, "remote_dir"):
        config.remote_dir = parser.get(section, "remote_dir")

    # SSH port
    if parser.has_option(section, "upload_mode"):
        config.upload_mode = parser.getint(section, "upload_mode")

    # Event monitor enabled
    if parser.has_option(section, "event_monitor_enabled"):
        config.event_monitor_enabled = parser.getboolean(section, "event_monitor_enabled")


    # Name to use for eventmonitor database
    if parser.has_option(section, "event_monitor_db_name"):
        config.event_monitor_webpage = parser.get(section, "event_monitor_db_name")

    # Address to look for watchlist
    if parser.has_option(section, "event_monitor_webpage"):
        config.event_monitor_webpage = parser.get(section, "event_monitor_webpage")

    # Directory on the server where the events will be uploaded to
    if parser.has_option(section, "event_monitor_remote_dir"):
        config.event_monitor_remote_dir = parser.get(section, "event_monitor_remote_dir")

    if parser.has_option(section, "event_monitor_check_interval"):
        config.event_monitor_check_interval = parser.getint(section, "event_monitor_check_interval")

    if parser.has_option(section, "event_monitor_check_interval_fast"):
        config.event_monitor_check_interval_fast = parser.getint(section, "event_monitor_check_interval_fast")


def parseBuildArgs(config, parser):
    section = "Build"
    
    if not parser.has_section(section):
        return
    
    linux_pc_weave = None
    win_pc_weave = None
    rpi_weave = None

    if parser.has_option(section, "rpi_weave"):
        rpi_weave = parser.get(section, "rpi_weave").split()

    if parser.has_option(section, "linux_pc_weave"):
        linux_pc_weave = parser.get(section, "linux_pc_weave").split()

    if parser.has_option(section, "win_pc_weave"):
        win_pc_weave = parser.get(section, "win_pc_weave").split()
        

    # Pick the compile arguments for the system this is running on, keeping the
    # defaults for any option not set in the config file
    config.extra_compile_args = getCompileArgs(win_pc_weave, rpi_weave, linux_pc_weave)



def parseCompression(config, parser):
    section = "Compression"
    if not parser.has_section(section):
        return

    if parser.has_option(section, "hdu_compress"):
        config.hdu_compress = parser.getboolean(section, "hdu_compress")



def parseFireballDetection(config, parser):
    section = "FireballDetection"
    
    if not parser.has_section(section):
        return

    if parser.has_option(section, "enable_fireball_detection"):
        config.enable_fireball_detection = parser.getboolean(section, "enable_fireball_detection")
    
    if parser.has_option(section, "subsampling_size"):
        config.f = parser.getint(section, "subsampling_size")
        
    if parser.has_option(section, "max_time"):
        config.max_time = parser.getint(section, "max_time")

    if parser.has_option(section, "white_avg_level"):
        config.white_avg_level = parser.getint(section, "white_avg_level")

    if parser.has_option(section, "fireball_ang_vel_min"):
        config.fireball_ang_vel_min = parser.getfloat(section, "fireball_ang_vel_min")
    
    if parser.has_option(section, "minimal_level"):
        config.min_level = parser.getint(section, "minimal_level")
    
    if parser.has_option(section, "minimum_pixels"):
        config.min_pixels = parser.getint(section, "minimum_pixels")
    
    if parser.has_option(section, "k1"):
        config.k1 = parser.getfloat(section, "k1")

    if parser.has_option(section, "j1"):
        config.j1 = parser.getint(section, "j1")
    
    if parser.has_option(section, "max_points_per_frame"):
        config.max_points_per_frame = parser.getint(section, "max_points_per_frame")
    
    if parser.has_option(section, "max_per_frame_factor"):
        config.max_per_frame_factor = parser.getint(section, "max_per_frame_factor")
    
    if parser.has_option(section, "max_points"):
        config.max_points = parser.getint(section, "max_points")
    
    if parser.has_option(section, "min_frames"):
        config.min_frames = parser.getint(section, "min_frames")
    
    if parser.has_option(section, "min_points"):
        config.min_points = parser.getint(section, "min_points")
    
    if parser.has_option(section, "extend_before"):
        config.before = parser.getfloat(section, "extend_before")
    
    if parser.has_option(section, "extend_after"):
        config.after = parser.getfloat(section, "extend_after")
    
    if parser.has_option(section, "min_window_size"):
        config.minSize = parser.getint(section, "min_window_size")
    
    if parser.has_option(section, "max_window_size"):
        config.maxSize = parser.getint(section, "max_window_size")
    
    if parser.has_option(section, "threshold_for_size"):
        config.limitForSize = parser.getfloat(section, "threshold_for_size")
    
    if parser.has_option(section, "distance_threshold"):
        config.distance_threshold = parser.getint(section, "distance_threshold")**2
    
    config.distance_threshold = normalizeParameter(config.distance_threshold, config)
    
    if parser.has_option(section, "gap_threshold"):
        config.gap_threshold = parser.getint(section, "gap_threshold")**2
    
    config.gap_threshold = normalizeParameter(config.gap_threshold, config)

    if parser.has_option(section, "line_minimum_frame_range"):
        config.line_minimum_frame_range = parser.getint(section, "line_minimum_frame_range")
    
    if parser.has_option(section, "line_distance_const"):
        config.line_distance_const = parser.getint(section, "line_distance_const")
    
    if parser.has_option(section, "point_ratio_threshold"):
        config.point_ratio_threshold = parser.getfloat(section, "point_ratio_threshold")        
    
    if parser.has_option(section, "max_lines"):
        config.max_lines = parser.getint(section, "max_lines")
    



def parseMeteorDetection(config, parser):
    section = "MeteorDetection"
    
    if not parser.has_section(section):
        return

    if parser.has_option(section, "ff_min_stars"):
        config.ff_min_stars = parser.getint(section, "ff_min_stars")


    if parser.has_option(section, "detection_binning_factor"):
        bin_factor = parser.getint(section, "detection_binning_factor")
        # config.detection_binning_factor

        # Check that the given bin size is a factor of 2
        if bin_factor > 1:
            if math.log(bin_factor, 2)/int(math.log(bin_factor, 2)) != 1:
                log.warning('The given binning factor is not a factor of 2! Defaulting to 1...')
                bin_factor = 1
        
        config.detection_binning_factor = bin_factor


    if parser.has_option(section, "detection_binning_method"):
        bin_method = parser.get(section, "detection_binning_method").strip().lower()

        bin_method_list = ['sum', 'avg']
        if bin_method not in bin_method_list:
            log.warning('The binning method {:s} is not an allowed binning method: {}. '
                        'Defaulting to avg...'.format(bin_method, bin_method_list))
            bin_method = 'avg'

        config.detection_binning_method = bin_method

    
    if parser.has_option(section, "k1"):
        config.k1_det = parser.getfloat(section, "k1")

    if parser.has_option(section, "j1"):
        config.j1_det = parser.getint(section, "j1")

    if parser.has_option(section, "max_white_ratio"):
        config.max_white_ratio = parser.getfloat(section, "max_white_ratio")

    if parser.has_option(section, "time_window_size"):
        config.time_window_size = parser.getint(section, "time_window_size")

    if parser.has_option(section, "time_slide"):
        config.time_slide = parser.getint(section, "time_slide")

    if parser.has_option(section, "max_lines_det"):
        config.max_lines_det = parser.getint(section, "max_lines_det")

    if parser.has_option(section, "line_min_dist"):
        config.line_min_dist = parser.getint(section, "line_min_dist")


    # Parse the distance threshold
    if parser.has_option(section, "distance_threshold_det"):
        config.distance_threshold_det = parser.getint(section, "distance_threshold_det")**2


    # If the distance is > 20 (in old configs before the scaling fix), rescale using the old function
    if config.distance_threshold_det > 20**2:

        config.distance_threshold_det = normalizeParameter(config.distance_threshold_det, config, 
            binning=config.detection_binning_factor)
    else:

        config.distance_threshold_det = normalizeParameterMeteor(config.distance_threshold_det, config, 
            binning=config.detection_binning_factor)


    # Parse the gap threshold
    if parser.has_option(section, "gap_threshold_det"):
        config.gap_threshold_det = parser.getint(section, "gap_threshold_det")**2

    # If the gap is > 100px (in old configs before the scaling fix), rescale using the old function
    if config.gap_threshold > 100**2:

        config.gap_threshold_det = normalizeParameter(config.gap_threshold_det, config, 
            binning=config.detection_binning_factor)

    else:
        config.gap_threshold_det = normalizeParameterMeteor(config.gap_threshold_det, config, 
            binning=config.detection_binning_factor)



    if parser.has_option(section, "min_pixels_det"):
        config.min_pixels_det = parser.getint(section, "min_pixels_det")

    if parser.has_option(section, "line_minimum_frame_range_det"):
        config.line_minimum_frame_range_det = parser.getint(section, "line_minimum_frame_range_det")

    if parser.has_option(section, "line_distance_const_det"):
        config.line_distance_const_det = parser.getint(section, "line_distance_const_det")

    if parser.has_option(section, "max_time_det"):
        config.max_time_det = parser.getint(section, "max_time_det")

    if parser.has_option(section, "stripe_width"):
        config.stripe_width = parser.getint(section, "stripe_width")

    if parser.has_option(section, "max_points_det"):
        config.max_points_det = parser.getint(section, "max_points_det")

    # Note: the legacy kht_build_dir / kht_binary_name / kht_binary_extension options are
    # no longer used. KHT is now a regular Cython extension (RMS.Routines.Kht) imported
    # through the normal Python import machinery, so these options are silently ignored if
    # present in an existing config file.

    if parser.has_option(section, "vect_angle_thresh"):
        config.vect_angle_thresh = parser.getint(section, "vect_angle_thresh")

    if parser.has_option(section, "frame_extension"):
        config.frame_extension = parser.getint(section, "frame_extension")

    if parser.has_option(section, "centroid_dilation"):
        config.centroid_dilation = parser.getint(section, "centroid_dilation")


    if parser.has_option(section, "centroids_max_deviation"):
        config.centroids_max_deviation = parser.getfloat(section, "centroids_max_deviation")

    if parser.has_option(section, "centroids_max_distance"):
        config.centroids_max_distance = parser.getint(section, "centroids_max_distance")


    if parser.has_option(section, "ang_vel_min"):
        config.ang_vel_min = parser.getfloat(section, "ang_vel_min")

    if parser.has_option(section, "ang_vel_max"):
        config.ang_vel_max = parser.getfloat(section, "ang_vel_max")


    if parser.has_option(section, "min_patch_intensity_multiplier"):
        config.min_patch_intensity_multiplier = parser.getfloat(section, "min_patch_intensity_multiplier")

    if parser.has_option(section, "track_snr_min"):
        config.track_snr_min = parser.getfloat(section, "track_snr_min")

    if parser.has_option(section, "ff_aperture_photometry"):
        config.ff_aperture_photometry = parser.getboolean(section, "ff_aperture_photometry")

    if parser.has_option(section, "ff_aperture_halfwidth"):
        config.ff_aperture_halfwidth = parser.getfloat(section, "ff_aperture_halfwidth")

    if parser.has_option(section, "ff_aperture_margin"):
        config.ff_aperture_margin = parser.getfloat(section, "ff_aperture_margin")

    if parser.has_option(section, "ff_split_correction"):
        config.ff_split_correction = parser.getboolean(section, "ff_split_correction")

    if parser.has_option(section, "ff_split_correction_max_loss"):
        config.ff_split_correction_max_loss = parser.getfloat(section, "ff_split_correction_max_loss")

    if parser.has_option(section, "ml_model_file"):
        config.ml_model_file = parser.get(section, "ml_model_file")
        config.ml_model_path = os.path.join(config.rms_root_dir, "share", config.ml_model_file)

    if parser.has_option(section, "ml_filter"):
        # since most of the old configs have threshold 0.85, and the current model is calibrated to 0.5,
        # we need to rescale the value here - only for new model
        if (config.ml_model_file == "hyper_model.tflite"):
            config.ml_filter = parser.getfloat(section, "ml_filter") * 0.5/0.85
        else:
            config.ml_filter = parser.getfloat(section, "ml_filter")

        # Disable the min_patch_intensity filter if the ML filter is used and the ML library is available
        if TFLITE_AVAILABLE and (config.ml_filter > 0):
            config.min_patch_intensity_multiplier = 0

    if parser.has_option(section, "detection_border"):
        config.detection_border = parser.getint(section, "detection_border")


    if parser.has_option(section, "num_cores"):
        config.num_cores = parser.getint(section, "num_cores")

        if config.num_cores <= 0:
            config.num_cores = -1


def parseStarExtraction(config, parser):
    section = "StarExtraction"
    
    if not parser.has_section(section):
        return

    if parser.has_option(section, "max_global_intensity"):
        config.max_global_intensity = parser.getint(section, "max_global_intensity")

    if parser.has_option(section, "border"):
        config.border = parser.getint(section, "border")

    if parser.has_option(section, "neighborhood_size"):
        config.neighborhood_size = parser.getint(section, "neighborhood_size")

    if parser.has_option(section, "intensity_threshold"):
        config.intensity_threshold = parser.getint(section, "intensity_threshold")

    if parser.has_option(section, "max_stars"):
        config.max_stars = parser.getint(section, "max_stars")

    if parser.has_option(section, "segment_radius"):
        config.segment_radius = parser.getint(section, "segment_radius")

    if parser.has_option(section, "star_gate_factor"):
        config.star_gate_factor = parser.getfloat(section, "star_gate_factor")

    if parser.has_option(section, "roundness_threshold"):
        config.roundness_threshold = parser.getfloat(section, "roundness_threshold")

    if parser.has_option(section, "max_feature_ratio"):
        config.max_feature_ratio = parser.getfloat(section, "max_feature_ratio")

    if parser.has_option(section, "hot_pixels_filter"):
        config.hot_pixels_filter = parser.getboolean(section, "hot_pixels_filter")

    if parser.has_option(section, "hot_pixels_file"):
        config.hot_pixels_file = os.path.basename(parser.get(section, "hot_pixels_file"))

    if parser.has_option(section, "hot_pixels_radius"):
        config.hot_pixels_radius = parser.getfloat(section, "hot_pixels_radius")

    if parser.has_option(section, "hot_pixels_min_count"):
        config.hot_pixels_min_count = parser.getint(section, "hot_pixels_min_count")

    if parser.has_option(section, "hot_pixels_min_frac"):
        config.hot_pixels_min_frac = parser.getfloat(section, "hot_pixels_min_frac")

    if parser.has_option(section, "hot_pixels_min_span_minutes"):
        config.hot_pixels_min_span_minutes = parser.getfloat(section, "hot_pixels_min_span_minutes")

    if parser.has_option(section, "hot_pixels_max_age_days"):
        config.hot_pixels_max_age_days = parser.getint(section, "hot_pixels_max_age_days")



def parseCalibration(config, parser):
    section = "Calibration"
    
    if not parser.has_section(section):
        return

    if parser.has_option(section, "use_flat"):
        config.use_flat = parser.getboolean(section, "use_flat")

    if parser.has_option(section, "flat_file"):
        config.flat_file = parser.get(section, "flat_file")

    if parser.has_option(section, "flat_min_imgs"):
        config.flat_min_imgs = parser.getint(section, "flat_min_imgs")


    if parser.has_option(section, "use_dark"):
        config.use_dark = parser.getboolean(section, "use_dark")

    if parser.has_option(section, "dark_file"):
        config.dark_file = parser.get(section, "dark_file")



    if parser.has_option(section, "star_catalog_path"):

        cat_path = parser.get(section, "star_catalog_path")

        config.star_catalog_path = cat_path
        config.star_catalog_path = os.path.join(config.rms_root_dir, config.star_catalog_path)

        # Use the whole catalog path if the resulting directory doesn't exist
        if not os.path.exists(config.star_catalog_path):
            config.star_catalog_path = cat_path
            

    if parser.has_option(section, "star_catalog_file"):
        config.star_catalog_file = parser.get(section, "star_catalog_file")

    if parser.has_option(section, "star_catalog_band_ratios"):
        
        ratios_str = parser.get(section, "star_catalog_band_ratios")

        # Parse the ratios as a list of floats
        config.star_catalog_band_ratios = list(map(float, ratios_str.split(',')))

        # Add zeros to the end of the list if it is too short (need 7 numbers)
        while len(config.star_catalog_band_ratios) < 7:
            config.star_catalog_band_ratios.append(0.0)

        # If they're all zero, use the V band
        if all([x == 0 for x in config.star_catalog_band_ratios]):
            config.star_catalog_band_ratios[1] = 1.0
            log.warning('All band ratios are zero! Using the V band as the default band ratio...')


    if parser.has_option(section, "platepar_name"):
        config.platepar_name = os.path.basename(parser.get(section, "platepar_name"))

    if parser.has_option(section, "platepars_flux_recalibrated_name"):
        config.platepar_flux_recalibrated_name = parser.get(section, "platepars_flux_recalibrated_name")

    if parser.has_option(section, "platepars_recalibrated_name"):
        config.platepars_recalibrated_name = parser.get(section, "platepars_recalibrated_name")

    if parser.has_option(section, "flux_noise_term"):
        config.flux_noise_term = parser.getboolean(section, "flux_noise_term")

    if parser.has_option(section, "flux_noise_c0"):
        config.flux_noise_c0 = parser.getfloat(section, "flux_noise_c0")

    if parser.has_option(section, "platepar_template_dir"):
        config.platepar_template_dir = parser.get(section, "platepar_template_dir")

    if parser.has_option(section, "platepar_remote_name"):
        config.platepar_remote_name = parser.get(section, "platepar_remote_name")

    if parser.has_option(section, "remote_platepar_dir"):
        config.remote_platepar_dir = parser.get(section, "remote_platepar_dir")

    if parser.has_option(section, "catalog_mag_limit"):
        config.catalog_mag_limit = parser.getfloat(section, "catalog_mag_limit")
        config.catalog_mag_limit_configured = config.catalog_mag_limit

    if parser.has_option(section, "calstars_files_N"):
        config.calstars_files_N = parser.getint(section, "calstars_files_N")

    if parser.has_option(section, "dist_check_threshold"):
        config.dist_check_threshold = parser.getfloat(section, "dist_check_threshold")

    if parser.has_option(section, "dist_check_quick_threshold"):
        config.dist_check_quick_threshold = parser.getfloat(section, "dist_check_quick_threshold")

    if parser.has_option(section, "calstars_min_stars"):
        config.calstars_min_stars = parser.getint(section, "calstars_min_stars")

    if parser.has_option(section, "min_matched_stars"):
        config.min_matched_stars = parser.getint(section, "min_matched_stars")

    if parser.has_option(section, "recalibration_max_stars"):
        config.recalibration_max_stars = parser.getint(section, "recalibration_max_stars")

    if parser.has_option(section, "recalibration_min_match_fraction"):
        config.recalibration_min_match_fraction = parser.getfloat(
            section, "recalibration_min_match_fraction")

    if parser.has_option(section, "mask_download_permissive"):
        config.mask_download_permissive = parser.getboolean(section, "mask_download_permissive")

    if parser.has_option(section, "mask_remote_name"):
        config.mask_remote_name = parser.get(section, "mask_remote_name")

    if parser.has_option(section, "remote_mask_dir"):
        config.remote_mask_dir = parser.get(section, "remote_mask_dir")




def parseThumbnails(config, parser):
    section = "Thumbnails"
    
    if not parser.has_section(section):
        return


    if parser.has_option(section, "thumb_bin"):
        config.thumb_bin = parser.getint(section, "thumb_bin")

    if parser.has_option(section, "thumb_stack"):
        config.thumb_stack = parser.getint(section, "thumb_stack")

    if parser.has_option(section, "thumb_n_width"):
        config.thumb_n_width = parser.getint(section, "thumb_n_width")



def parseStack(config, parser):
    section = "Stack"
    
    if not parser.has_section(section):
        return

    try:
        if parser.has_option(section, "stack_mask"):
            config.stack_mask = parser.getboolean(section, "stack_mask")
    except ValueError:
        config.stack_mask = False


def parseTimelapse(config, parser):
    section = "Timelapse"

    if not parser.has_section(section):
        return
    
    if parser.has_option(section, "timelapse_generate_captured"):
        config.timelapse_generate_captured = parser.getboolean(section, "timelapse_generate_captured")

    if parser.has_option(section, "timelapse_generate_from_frames"):
        config.timelapse_generate_from_frames = parser.getboolean(section, "timelapse_generate_from_frames")

    if parser.has_option(section, "timelapse_frames_crf"):
        config.timelapse_frames_crf = parser.getint(section, "timelapse_frames_crf")

    if parser.has_option(section, "timelapse_frames_threads"):
        config.timelapse_frames_threads = max(1, parser.getint(section, "timelapse_frames_threads"))

    if parser.has_option(section, "timelapse_frames_dejump_s"):
        config.timelapse_frames_dejump_s = max(0.0, parser.getfloat(section, "timelapse_frames_dejump_s"))

    if parser.has_option(section, "timelapse_frames_10bit"):
        config.timelapse_frames_10bit = parser.getboolean(section, "timelapse_frames_10bit")

    # Each option read by its literal name, so Utils.AuditConfig finds it
    if parser.has_option(section, "timelapse_frames_crf_day"):
        config.timelapse_frames_crf_day = parser.getfloat(section, "timelapse_frames_crf_day")

    if parser.has_option(section, "timelapse_frames_crf_night"):
        config.timelapse_frames_crf_night = parser.getfloat(section, "timelapse_frames_crf_night")

    if parser.has_option(section, "timelapse_frames_crf_max_day"):
        config.timelapse_frames_crf_max_day = parser.getfloat(section, "timelapse_frames_crf_max_day")

    if parser.has_option(section, "timelapse_frames_crf_max_night"):
        config.timelapse_frames_crf_max_night = parser.getfloat(section, "timelapse_frames_crf_max_night")

    for key in ("timelapse_frames_crf_day", "timelapse_frames_crf_night",
                "timelapse_frames_crf_max_day", "timelapse_frames_crf_max_night"):
        setattr(config, key, min(51.0, max(0.0, float(getattr(config, key)))))

    # A maximum below its target would make the target unreachable
    config.timelapse_frames_crf_max_day = max(config.timelapse_frames_crf_max_day, config.timelapse_frames_crf_day)
    config.timelapse_frames_crf_max_night = max(config.timelapse_frames_crf_max_night,
                                                config.timelapse_frames_crf_night)

    if parser.has_option(section, "timelapse_frames_budget_mb"):
        config.timelapse_frames_budget_mb = max(0.0, parser.getfloat(section, "timelapse_frames_budget_mb"))


def parseColors(config, parser):
    section = "Colors"
    
    if not parser.has_section(section):
        return

    if parser.has_option(section, "shower_color_map"):
        config.shower_color_map = parser.get(section, "shower_color_map")
        
    if parser.has_option(section, "sporadic_color"):
        config.sporadic_color = parser.get(section, "sporadic_color")
        if config.sporadic_color not in mcolors.CSS4_COLORS:
            config.sporadic_color = 'gray'
