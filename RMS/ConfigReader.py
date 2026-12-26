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

import datetime
import logging
import math
import os
import sys
from RMS.CompileArgs import getCompileArgs
from RMS.Logger import installEarlyLogBuffer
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


# Distortion types of a platepar (see Platepar.setDistortionType), the options of platepar_distortion_type
PLATEPAR_DISTORTION_TYPES = ("poly3+radial", "poly3+radial3", "poly3+radial5", "radial3-all", "radial4-all",
                             "radial5-all", "radial3-odd", "radial5-odd", "radial7-odd", "radial9-odd")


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


    # If the given path is a file, take the parent. Resolve to an absolute path first so that a bare
    #   relative file name (e.g. 'dump.vid') yields the current directory instead of an empty string.
    if os.path.isfile(dir_path):
        dir_path = os.path.dirname(os.path.abspath(dir_path))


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


    return config




class Config:
    def __init__(self):
        """ The configuration with the default values of all options (see parse). """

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

        # Max buffers per GStreamer queue element (lower values reduce memory usage on multi-cam systems)
        self.gst_queue_size = 100

        # Path to the json file containing camera settings
        self.camera_settings_path = "./camera_settings.json"

        # Whether to run the one-time camera setup defined in camera_settings.json
        self.initialize_camera = False

        # Toggle raw video saving in data_dir/video_dir
        self.raw_video_save = False

        # Duration of the raw video segment (seconds)
        self.raw_video_duration = 30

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

        # The point of the exposure of every frame at which the frames of frame block (.fblk) files are timed:
        #   'start', 'middle' or 'end'. The blocks record the time of the start of the integration; the position
        #   of a moving object measured on a frame is its position at the middle of the exposure
        self.frame_block_time = 'middle'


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

        self.ff_format = 'fits'
        
        self.fov_w = 64.0
        self.fov_h = 35.0
        self.deinterlace_order = -2

        # Rolling shutter (deinterlace_order -1): the measured time in which the sensor reads all its rows (s), 0
        #   for the whole frame period (see RMS.Routines.RollingShutterCorrection)
        self.rolling_shutter_readout = 0.0

        # Correction of the timestamps of the frames (s), added when the frames of a recording are read for
        #   processing (true time = timestamp + correction), see .config
        self.frame_time_offset = 0.0

        # Brightness-dependent shift of the measured centroids (px): a bright source is measured off its true
        #   position by A*F + C*F^2 along each image axis, with F = 10^(-0.4*(mag - 5)); the coefficients
        #   [A_x, C_x, A_y, C_y] (all zero: no correction) and the magnitude brighter than which the shift is held
        #   at its value at that magnitude (see .config)
        self.centroid_bright_shift = [0.0, 0.0, 0.0, 0.0]
        self.centroid_bright_shift_mag_limit = 3.0
        # What the shift is a function of: 'magnitude' or 'intensity' (the charge, ADU), and for the intensity, the
        #   knees of its linear and quadratic terms and the intensity above which it is held (ADU)
        self.centroid_bright_shift_basis = 'magnitude'
        self.centroid_bright_shift_knees = [0.0, 0.0]
        self.centroid_bright_shift_intensity_limit = 2.5e5
        # The factor of the position in the image which scales the shift, a cubic along each axis: 1 + B_x1*xn +
        #   B_x2*xn^2 + B_x3*xn^3 + B_y1*yn + B_y2*yn^2 + B_y3*yn^3 with xn, yn from -1 to +1 across the image; the
        #   coefficients [B_x1, B_x2, B_x3, B_y1, B_y2, B_y3] (all zero: the shift doesn't depend on the position)
        self.centroid_bright_shift_position = [0.0]*6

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

        # Toggle saving video frames at a set interval to the frame_dir
        self.save_frames = True

        # The file extension for saved frames ('jpg' or 'png')
        self.frame_file_type = 'jpg'

        # Set JPEG quality for the saved frames for jpg file type
        self.jpgs_quality = 90

        # Set PNG compression for the saved frames for png file type
        self.png_compression = 3

        # Set the time interval for saving video frames (s) aligned on reference epoch (not exposed in .config)
        self.frame_save_aligned_interval = 5.0

        # Set whether to delete, archive, or leave saved frames after making timelapse ('delete', 'tar', 'none')
        self.frame_cleanup = 'delete'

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

        # Enable real-time detection
        # TBD: normal detection will need a configuration item to enable/disable it.
        # TBD: It that case, no doubt some other settings must be overridden or rejected
        self.realtime_video_detection = False
        self.realtime_video_detection_night_subdir = "RealtimeVideoDetection"
        # Allow for an overrideing config for realtime video detection
        self.realtime_video_detection_config_file = None
        self.realtime_video_detection_config = None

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

        # Frame requests: send the single frames saved during the time windows requested for the camera soon
        #   after each window ends (see RMS/FrameRequests.py). On by default (false opts out), needs save_frames
        self.frame_requests = True

        # What is done with the frames of an ended window: 'dry_run' (only log), 'outbox' (pack them into
        #   data_dir/FrameRequests/outbox), 'upload' (pack them and put them up for the normal upload; only
        #   logged if the station does not upload)
        self.frame_requests_mode = "upload"

        self.event_monitor_enabled = True
        self.event_monitor_db_name = "event_monitor.db"
        self.event_monitor_webpage = "https://globalmeteornetwork.org/events/event_watchlist.txt"
        self.event_monitor_remote_dir = "files/event_monitor"
        self.event_monitor_check_interval = 30
        self.event_monitor_check_interval_fast = 5




        ##### Weave compilation arguments
        self.extra_compile_args = getCompileArgs()
        
        ##### FireballDetection

        self.enable_fireball_detection = True

        self.f = 16                    # subsampling factor
        self.max_time = 25             # maximum time for line finding
        
        # params for Extractor.findPoints()
        self.white_avg_level = 220     # ignore images which have the average frame above this level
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
        self.point_ratio_threshold = 0.7 # another line is sought while the points on the best line over the number of candidate lines are below this (see Grouping3Dcy.find3DLines)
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

        # Background estimation parameters
        self.background_reservoir_size = 64

        # Number of threads of the median and the noise of the background of every frame chunk (0 for all CPU
        #   cores), e.g. when there are more CPU cores than cameras
        self.median_threads = 1

        # KHT Line finding parameters
        # Minimum number of pixels required to form a valid cluster
        self.kht_cluster_min_size = 9
        
        # Minimum width (spread) of the Gaussian kernel perpendicular to the line
        self.kht_cluster_min_deviation = 2

        # Discretization step size for the parameter space (angle)
        self.kht_delta = 0.1

        # Minimum peak height for a Gaussian kernel to be cast into the accumulator
        self.kht_kernel_min_height = 0.004

        # Number of standard deviations (sigma) used to define the extent of the Gaussian kernel
        self.kht_n_sigmas = 1

        # Morphological operations to prepare the image for KHT
        # 1 - clean (Remove lonely pixels)
        # 2 - bridge (Connect close pixels)
        # 3 - close (Close surrounded pixels)
        # 4 - thin (Thin all lines to 1px width)
        self.kht_morph_ops = [1, 2, 3, 4, 1]

        # 3D line finding for meteor detection
        self.max_points_det = 600 # maximum number of points during 3D line search in faint meteor detection (used to minimize runtime)
        self.distance_threshold_det = 50**2 # maximum distance between the line and the point to be takes as a part of the same line
        self.gap_threshold_det = 500**2 # maximum allowed gap between points
        self.min_pixels_det = 10 # minimum number of pixels in a strip
        self.line_minimum_frame_range_det = 4 # minimum number of frames per one detection
        self.line_distance_const_det = 4 # constant that determines the influence of average point distance on the line quality
        self.max_time_det = 10 # maximum time in seconds for which line finding algorithm can run

        # Line finder algorithm: 'kht' or 'ransac'
        self.line_finder_algorithm = 'kht'

        ### Sequential RANSAC 2D line finder parameters ###

        # Maximum number of 2D line candidates extracted
        # from a projected time segment before post-filtering.
        self.ransac_max_lines = 10

        # Minimum number of threshold pixels required for a 2D RANSAC line.
        # Higher values reject noise; lower values allow shorter/fainter tracks.
        self.ransac_min_pixels = 10

        # Maximum perpendicular pixel distance from a 2D RANSAC line for a point
        # to be counted as an inlier.
        self.ransac_distance_thresh = 4.0

        # Minimum accepted 2D line length in pixels.
        self.ransac_min_line_length = 20.0

        # Maximum gap in pixels between consecutive inlier pixels along a 2D line.
        self.ransac_max_gap = 20.0

        # Maximum allowed frame gap when validating 3D continuity of detections
        # produced by the sequential 2D RANSAC path.
        self.ransac_max_gap_frame_det = 30.0

        # Maximum allowed spatial gap in pixels when validating 3D continuity of
        # detections produced by the sequential 2D RANSAC path.
        self.ransac_max_gap_spatial_det = 50.0

        ### RANSAC 3D line finder parameters ###

        # 3D RANSAC: maximum number of (x, y, frame) line candidates returned
        # from each thresholded point cloud.
        self.ransac3d_max_lines = 5

        # Minimum number of threshold points required for a valid 3D RANSAC line.
        self.ransac3d_min_points = 10

        # Maximum 3D distance from a candidate (x, y, frame) line for a point to
        # be counted as an inlier. Frame is internally scaled to image pixels.
        self.ransac3d_distance_thresh = 4.0

        # Maximum frame gap between neighbouring inlier points on a 3D line.
        self.ransac3d_max_gap_frame = 30.0

        # Maximum spatial pixel gap between neighbouring inlier points on a 3D line.
        self.ransac3d_max_gap_spatial = 50.0

        # Minimum frame span required for a valid 3D line.
        self.ransac3d_min_frames = 4.0

        # Number of random line hypotheses tested per 3D RANSAC search pass.
        self.ransac3d_iterations = 100

        # Maximum distance used when stitching nearby 3D line fragments with
        # similar directions into one candidate detection.
        self.ransac3d_stitch_dist_thresh = 5.0

        ### Line postprocessing and centroid frame-range parameters ###

        # Maximum direction angle difference, in degrees, for merging line
        # fragments found in the same stripe.
        self.vect_angle_thresh = 20

        # Number of frames added before/after the initially found line range
        # when extracting pixels for centroiding and photometry.
        self.frame_extension = 3

        ### Centroid mask and photometry aperture parameters ###

        # Number of pixels by which the thresholded stripe mask is dilated for
        # centroid photometry on video/image inputs.
        self.centroid_dilation = 2

        ### Gaussian centroid refinement parameters ###

        # Enable bounded Gaussian centroid refinement after the weighted centroid
        # is computed. Disabled keeps the intensity-weighted centroid.
        self.centroid_gaussian_fit = False

        # Gaussian fitting model: rotated_lsq, axis_lsq, moving, or kinematic.
        self.centroid_gaussian_fit_method = 'rotated_lsq'

        # Half-size of the square patch for static Gaussian fits, in pixels.
        self.centroid_gaussian_fit_radius = 4

        # Maximum allowed fitted-centroid shift from the initial centroid, in pixels.
        self.centroid_gaussian_fit_max_shift = 2.5

        # Maximum optimizer function evaluations per Gaussian fit.
        self.centroid_gaussian_fit_max_nfev = 80

        # Optional CSV path for weighted-vs-Gaussian centroid comparison output.
        self.centroid_gaussian_compare_path = None

        # Initial cross-track sigma, in pixels, for moving/kinematic Gaussian fits.
        self.centroid_moving_gaussian_sigma_init = 2.0

        # Minimum RANSAC speed, in px/frame, required to use moving/kinematic fits.
        self.centroid_moving_gaussian_min_speed = 0.2

        # Maximum allowed moving/kinematic Gaussian drift from the weighted
        # centroid before retry/fallback. Zero disables this rejection.
        self.centroid_moving_gaussian_max_deviation = 0.0

        # Optional CSV path for per-frame moving/kinematic Gaussian fit diagnostics.
        self.centroid_moving_gaussian_diag_path = None

        ### Centroid crop diagnostic output parameters ###

        # Per-frame centroid crop diagnostics. Disabled unless a path is given.
        self.centroid_crop_diag_path = None

        # Maximum number of diagnostic frame crops to write per detection.
        self.centroid_crop_diag_max_frames = 80

        # Detection index to dump for crop diagnostics. Negative means all detections.
        self.centroid_crop_diag_detection_index = 0

        # Diagnostic sampling stride: dump every Nth centroided frame.
        self.centroid_crop_diag_every_n = 10

        ### Curved centroid pixel selector parameters ###

        # Centroid-only curved motion selector. Detection still uses the 3D
        # RANSAC line, but centroiding pixels may be selected around this curve.
        self.centroid_curve_refine = False

        # Polynomial order used for x(frame), y(frame) curve fits.
        self.centroid_curve_order = 2

        # Pixel radius around the fitted curve used to select centroiding pixels.
        self.centroid_curve_radius = 4.0

        # Minimum number of usable frame peaks needed before fitting a curve.
        self.centroid_curve_min_frames = 8

        # Robust clipping threshold, in sigma, for rejecting bad curve anchor peaks.
        self.centroid_curve_clip_sigma = 3.0

        # Centroid filtering parameters
        self.centroids_max_deviation = 2 # maximum deviation of a centroid point from a LSQ fitted line (if above max, it will be rejected)
        self.centroids_max_distance = 30 # maximum distance in pixels between centroids (used for filtering spurious centroids)
        self.centroids_filter_frame_gaps = True # filter out centroids with large frame gaps at the edges

        # Angular velocity filtering parameter - detections slower or faster than these angular velocities
        # will be rejected (deg/s)
        self.ang_vel_min = 0.5
        self.ang_vel_max = 35.0

        # By default the peak of the meteor should be at least 16x brighter than the background. This is the multiplier that scales this number (1.0 = 16x).
        self.min_patch_intensity_multiplier = 0.0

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
        self.max_global_intensity = 150 # maximum mean intensity of an image before it is discarded as too bright
        self.border = 10 #  apply a mask on the detections by removing all that are too close to the given image border (in pixels)
        self.neighborhood_size = 10 # size of the neighbourhood for the maximum search (in pixels)
        self.intensity_threshold = 5 # a threshold for cutting the detections which are too faint (0-255)
        self.max_stars = 200 # An upper limit on number of stars before the PSF fitting (more than that would take too long to process)

        # PSF fit and filtering
        self.segment_radius = 4 # radius (in pixels) of image segment around the detected star on which to perform the fit
        self.roundness_threshold = 0.5 # minimum ratio of 2D Gaussian sigma X and sigma Y to be taken as a stars (hot pixels are narrow, while stars are round)
        self.max_feature_ratio = 0.8 # maximum ratio between 2 sigma of the star and the image segment area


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
        self.platepars_recalibrated_name = 'platepars_all_recalibrated.json'

        # Platepar template directory
        self.platepar_template_dir = os.path.join(self.rms_root_dir, 'share', 'platepar_templates')

        # Name of the platepar file on the server
        self.platepar_remote_name = 'platepar_latest.cal'
        self.remote_platepar_dir = 'platepars'

        # Model of a platepar fitted from scratch by AutoPlatepar, of a new platepar in SkyFit2 and of its default
        #   settings: the distortion type and the flags of the radial distortion types
        self.platepar_distortion_type = 'radial7-odd'
        self.platepar_equal_aspect = True
        self.platepar_asymmetry_corr = True
        self.platepar_decentering_corr = False
        self.platepar_force_distortion_centre = False

        # Download remote mask
        self.mask_download_permissive = True
        self.mask_remote_name = 'mask_latest.bmp'
        self.remote_mask_dir = 'masks'

        # Automatic calibration (see RMS.Astrometry.AutoCalibration): fit and install a platepar from the stars,
        #   minutes between the checks whether a clearly better platepar can be fitted, fit the vignetting also when
        #   a platepar exists, and only save the fitted platepars as candidates without installing them. The
        #   default config file turns it on; a config file without the option keeps it off
        self.auto_calibration = False
        self.auto_calibration_interval = 30.0
        self.auto_calibration_fit_vignetting = False
        self.auto_calibration_dry_run = False

        # Largest scatter of the photometric fits of the chunks (mag) and largest median photometric residual of a
        #   zone of the image (mag) for a good platepar
        self.auto_calibration_max_mag_stddev = 0.25
        self.auto_calibration_max_zone_mag_residual = 0.3

        # Limits of a sky with haze or clouds, on which a platepar whose photometry alone fails is kept and
        #   the photometry is recorded as unreliable instead of refitted: the photometric offsets (zero
        #   points) of the chunks scatter by more than this (mag), their median is fainter than the platepar's
        #   by more than this (mag), or fewer than this fraction of the chunks are clear. Tuned per camera
        self.auto_calibration_haze_zero_point_scatter = 0.1
        self.auto_calibration_haze_zero_point_offset = 0.25
        self.auto_calibration_haze_min_clear_fraction = 0.5

        # Automatic calibration of a classic camera without a platepar during the night: minutes after the first
        #   platepar before it is checked on new stars and refitted, minutes before the next attempt after a failed
        #   one, attempts per night, and workers of the joint fit at the end of the night
        self.auto_calibration_check_min = 30.0
        self.auto_calibration_retry_min = 10.0
        self.auto_calibration_max_fits = 5
        self.auto_calibration_nproc = 2

        # Periodic refit of the lens distortion on the recent nights: days between the refits (0 turns them off)
        #   and the number of nights
        self.auto_calibration_refit_days = 7.0
        self.auto_calibration_refit_nights = 14

        # Stars brighter than this catalog magnitude are left out of the joint fits of the lens distortion over
        #   many nights (at the end of the night and in the periodic refit), as their centroids are shifted along
        #   the rows on some sensors. None keeps all stars
        self.auto_calibration_bright_star_mag = None


        self.catalog_mag_limit = 5.5

        self.calstars_files_N = 400 # How many calstars FF files to evaluate

        self.calstars_min_stars = 500 # Minimum number of stars to use

        # Minimum acceptable calibration residual (px)
        self.dist_check_threshold = 0.33 

        # Threshold for quick recalibration (px)
        self.dist_check_quick_threshold = 0.4 

        self.min_matched_stars = 20

        # Maximum number of stars to use for recalibration on a single FF
        self.recalibration_max_stars = 200

        # Minimum fraction of the possible star matches (the detected stars, or the catalog stars in the
        #   image if there are fewer) that a per-FF recalibration fit must match to be accepted (guards
        #   against sparse spurious fits chaining forward on cloudy nights)
        self.recalibration_min_match_fraction = 0.6

        # Refine the pointing of every per-FF recalibration by least squares on the matched stars (the search
        #   alone stops within its tolerance, about dist_check_threshold)
        self.recalibration_lsq_refine = True

        ##### Thumbnails
        self.thumb_bin = 4
        self.thumb_stack = 5
        self.thumb_n_width = 10

        ##### Stack
        self.stack_mask = False


        ##### Timelapse
        self.timelapse_generate_captured = True
        self.timelapse_generate_from_frames = True


        ##### Monitor processing (RMS.MonitorProcessFrameInterface)

        # Save the max pixel and average pixel images of every star extraction chunk as FF-equivalent PNG
        #   image pairs, which are needed for the night reports
        self.monitor_save_images = True

        # When to generate the night report: 'sunrise' (after the end of the night once all its data is
        #   processed), 'idle' (whenever all data is processed), 'external' (only on a trigger file or from
        #   the command line), or 'none'
        self.monitor_report_mode = 'sunrise'

        # Minutes without new processed files before a night report is generated
        self.monitor_report_quiet_min = 15.0

        # Time of day (UTC, HH:MM) of a partial report of the night, made with the data processed until then
        #   if the processing of the night is not finished yet. Empty disables it
        self.monitor_partial_report_time = ''

        # Hours after the end of the night (sunrise) after which its files which were not processed yet are
        #   skipped, so the processing doesn't overflow into the following night. 0 disables it
        self.monitor_night_cutoff_hours = 0.0

        # Upload the night archive after the report (also requires upload_enabled)
        self.monitor_upload = False

        # Delete the image pairs of reported nights after this many days (0 keeps them)
        self.monitor_delete_images_days = 0

        # Delete old data from the output directory like normal RMS does in the data directory (old night
        #   directories, archives and logs, by capt_dirs_to_keep, arch_dirs_to_keep, the quotas, and the free
        #   space needed for the next night)
        self.monitor_delete_old_data = True

        # Save the most confident recalibrated platepar of the night (most matched stars, lowest residual) and
        #   use it for the following data
        self.monitor_update_platepar = True

        # Calibrate the camera automatically: fit a platepar from the stars when there is none, and fit it again
        #   when the platepar no longer fits the stars on a clear sky
        self.monitor_auto_calibration = False

        # Minutes of clear sky between the attempts to fit a better platepar than the current one
        self.monitor_auto_calibration_interval = 30.0

        # Fit the vignetting coefficient also when a platepar exists (it is always fitted without one)
        self.monitor_auto_calibration_fit_vignetting = False

        # Only save the fitted platepars as candidates, don't use them
        self.monitor_auto_calibration_dry_run = False

        # Refit the lens distortion on the recent nights at the night report, every auto_calibration_refit_days
        #   days on the newest auto_calibration_refit_nights nights (see MonitorNightReport.periodicRefit). Only
        #   with monitor_auto_calibration
        self.monitor_auto_calibration_periodic_refit = True

        # Save every calibrated detection as an ECSV file (in the ECSV directory of the night)
        self.monitor_save_ecsv = False

        # Additional night products
        self.monitor_shower_association = False
        self.monitor_fov_kml = False
        self.monitor_flux = False
        self.monitor_observation_summary = False

        # Local directory to which every input file is copied before it is processed, for inputs on a slow
        #   network. Empty disables it
        self.monitor_staging_dir = ''

        # Continuous detection over the consecutive files of a recording: a file which follows the previous file
        #   without missing frames is searched with the last chunks of frames of the previous file in front of it,
        #   and the detections of an object which crosses the boundary are joined into one, kept in the results of
        #   the file where it begins (see RMS.ContinuousResults). Only with the matched filter replacing the normal
        #   detection, without mf_buffer_memory
        self.monitor_continuous = False
        self.monitor_continuous_chunks = 1

        # Live processing of the files which are still being recorded (.vid): a growing file is followed by a
        #   worker from the start, and its detections are published in pieces of monitor_live_piece_frames frames
        #   (see MonitorProcessFrameInterface.processLiveFile). A file ends when it hasn't grown for
        #   monitor_live_end_wait seconds (a file which grows again later is continued)
        self.monitor_live = False
        self.monitor_live_piece_frames = 1024
        self.monitor_live_end_wait = 30.0

        # Keep the live status of the monitor in a JSON file in the output directory (monitor_status.json), for
        #   external monitoring, rewritten every given number of seconds and after every processed file
        self.monitor_status = True
        self.monitor_status_interval = 60.0


        #### Matched-filter detection of faint moving objects (RMS.MatchedFilterDetection)

        # Run the matched-filter detection on every file in the monitor, after the normal detection
        self.mf_enable = False

        # With mf_enable, the matched filter replaces the normal detection in the monitor: its detections are the
        #   results of every file (FTPdetectinfo, night report, archive); the stars are still extracted
        self.mf_replace_detection = False

        # Number of frames processed together (background, masks and search)
        self.mf_block_frames = 256

        # Detection threshold of the velocity search (sigma of the best velocity)
        self.mf_threshold = 5.0

        # Frames summed in the runs which are searched for the full range of speeds (longer runs find fainter
        #   fast objects, at a higher cost), and in a run for slow objects (0 disables)
        self.mf_run_frames = [8, 16]
        self.mf_slow_run_frames = 32

        # Search the full range of speeds (otherwise only slow objects are searched)
        self.mf_velocity_search = True

        # Speed range of the detected objects (deg/s)
        self.mf_ang_vel_min = 0.01
        self.mf_ang_vel_max = 2.0

        # Minimum number of linked runs of a track
        self.mf_min_hits = 3

        # Minimum motion of a detection over its duration, in PSF widths (FWHM)
        self.mf_min_displacement = 3.0

        # Minimum duration of a detection (frames)
        self.mf_min_frames = 20

        # PSF sigma (px), 0 estimates it from the stars
        self.mf_psf_sigma = 0.0

        # Largest position error of a measurement (px). The measurements combine as few frames as possible
        #   (up to mf_max_measure_frames) to keep the position error below it
        self.mf_max_pos_error = 0.5
        self.mf_max_measure_frames = 8

        # Minimum signal-to-noise ratio of the fitted amplitude of a measurement
        self.mf_min_sample_snr = 3.0

        # The position uncertainties of the fit are multiplied by this, to match the errors measured on objects
        #   added to real frames (the noise is not exactly Gaussian, and stars are not perfectly removed)
        self.mf_sigma_scale = 1.3

        # Minimum number of measurements of a detection
        self.mf_min_centroids = 6

        # Minimum combined significance of a detection: the PSF-weighted signal summed along its track over all
        #   frames, minus the same at times when the object is elsewhere (sigma)
        self.mf_track_significance = 12.0

        # A detection whose light is less concentrated at its centre than this, compared with the brightest axis
        #   through it (a thin linear structure, e.g. a trail, or light left along the path of a bright source which
        #   crossed the field), is rejected. 0 turns the test off
        self.mf_line_concentration = 0.5

        # A detection whose light is at least this wide (in PSF sigmas) is not a point source but an extended
        #   structure (e.g. a wisp of a thin cloud drifting across the field), and is rejected. On recorded data,
        #   objects are at 1-2. 0 turns the test off
        self.mf_max_width = 2.5

        # Largest RMS distance of a detection across its direction of motion from one smooth path over its whole
        #   length (a quadratic in time, which follows the curvature of a real track): mf_track_deviation_fwhm PSF
        #   FWHMs (the scatter of the measurements) plus mf_track_deviation_length times the length of the track
        #   (the bending of a long track beyond the smooth path, e.g. by the distortion of a wide-field lens). Both
        #   are dimensionless, so they hold for cameras of other fields of view. A track which wanders sideways
        #   more is rejected. mf_track_deviation_fwhm 0 turns the test off
        self.mf_track_deviation_fwhm = 0.6
        self.mf_track_deviation_length = 0.005

        # Stars brighter than this in the median of the frames (in the noise of the sky in one frame) are masked
        self.mf_star_threshold = 3.0

        # The normalized frames are clipped to +/- this before the search (single frame outliers)
        self.mf_clip = 10.0

        # Moving sources brighter than this in a frame (in the noise of one pixel) leave faint trails along their
        #   row and column on some sensors; these rows and columns are left out of the search in that frame. 0
        #   disables it
        self.mf_trail_level = 25.0

        # The noise of every pixel, which the frames are divided by, is estimated from few samples (64 per block,
        #   15% error, different in every pixel); dividing by it multiplies the image of an object by a fixed pixel
        #   pattern, which shifts its measured position the same way in every frame. With this option the noise of
        #   a pixel is never taken below the local noise of the sky, which removes the part of the pattern below
        #   it; pixels which are noisier than the sky (stars, hot pixels, the rows of bright moving objects) keep
        #   their own noise, so no pixel becomes more significant than it was
        self.mf_noise_sky_floor = True

        # Pixels above the threshold in more than this fraction of all runs of the input are masked as static
        self.mf_persistence = 0.2

        # Margin from the image edge (px)
        self.mf_edge_margin = 8

        # Use the GPU for the search: auto (if CUDA is available), on, off
        self.mf_gpu = 'auto'

        # The positions of the measurements are combined over the measurements within +-this many frames (a
        #   local quadratic fit of the track), which reduces their errors 2 to 5 times but makes the positions of
        #   nearby measurements correlated; 0 (the default) reports the measured positions
        self.mf_smooth_frames = 0

        # One row per frame in the results: the measurements of faint objects combine several frames, and with this
        #   option the positions of their frames are interpolated between the measurements (the intensity of every
        #   frame is kept, for light curves at the full frame rate). By default there is one row per measurement:
        #   its position as measured, at the middle of its frames, with the mean intensity of its frames, so every
        #   row is an independent measurement
        self.mf_per_frame_rows = False

        # Largest number of candidate tracks measured per file, or per segment of a file read in segments (the
        #   strongest ones), a safety limit of the processing time in bad conditions (e.g. thin clouds, very bright
        #   stars). The measurement of more candidates costs little, and the strength of a candidate tells little
        #   whether it is real
        self.mf_max_tracks = 1000

        # Largest gap (frames) between the hits of a track, e.g. between the flashes of a flashing object
        self.mf_link_max_gap = 96

        # Tiers of the velocity search: a tier with the bin B searches the speeds up to mf_tier_speed*B px per frame,
        #   and the faster speeds are searched on frames binned twice as much, up to mf_max_bin (see
        #   MatchedFilterDetector.searchTiers). 0 searches all speeds on 2x2 bins
        self.mf_tier_speed = 2.0
        self.mf_max_bin = 8

        # A fast object is a streak in every frame: sum the whole streak of every frame (several samples per frame
        #   along the motion, see velocitySamples), instead of only its middle. More sensitive to fast objects, at
        #   the cost of more search time
        self.mf_streak_search = False

        # Faint objects: the hits of the search down to this threshold are linked into chains along straight tracks
        #   over the whole input, and the chains whose signal summed along them is significant are measured like the
        #   other tracks (see MatchedFilterDetector.faintTracks). An object below mf_threshold in most runs is then
        #   still found from the runs where the noise adds to it. 0 disables it
        self.mf_faint_threshold = 0.0

        # Largest number of faint chains measured per file (or segment), the most significant ones
        self.mf_faint_max_tracks = 50

        # Saturation level of the raw frames (ADU): the saturated pixels are left out of the position fits and
        #   counted in the saturation column of the detections. 0 uses 98% of the range of the bit depth (some
        #   cameras saturate well below it)
        self.mf_saturation_level = 0

        # Number of CPU threads of the matched filter (0 = all cores). With several monitor workers, all cores
        #   divided by the number of workers avoids oversubscribing the CPU
        self.mf_threads = 0

        # Memory of the frames read at once (GB per file being processed). With it, a .vid file is read once, in
        #   segments of as many frames as fit, and every pass over the frames (stars, background, search,
        #   measurement) takes them from memory; neighbouring segments share mf_segment_overlap frames, and the
        #   detections found in both are joined. 0 reads the frames from the file for every pass
        self.mf_buffer_memory = 0.0

        # Memory for the normalized frames kept from the search for the measurement of the tracks (GB per file),
        #   which then doesn't read and normalize them again. 0 reads them again
        self.mf_cache_memory = 0.0
        self.mf_segment_overlap = 512

        # Clouded sky: the stars of every chunk of frames are matched to the catalog, and where the stars are
        #   fainter than on clear sky by more than mf_cloud_max_offset (mag), or reliably seen stars are missing, the
        #   sky is clouded (see RMS.Routines.SkyQuality). The clouded regions are not searched, and the measurements
        #   on clouded sky are removed, as their positions and magnitudes can't be trusted. It needs the stars and
        #   the platepar. The clear-sky brightness of every star is kept across the files of the camera, with a log
        #   of the conditions of every chunk, in its output directory (sky_reference_*.npz, sky_conditions_*.csv)
        self.mf_cloud_filter = True
        self.mf_cloud_max_offset = 0.15

        # Smallest number of stars of the clearest chunk which have to match the catalog for the sky quality: with a
        #   calibration matching fewer, the sky quality is not known (every chunk would look clouded) and the
        #   clouded sky is not excluded
        self.mf_cloud_min_matched = 30

        # Correct the positions of the detections for the motion of the camera from frame to frame (e.g. a mount which
        #   sways in the wind), measured on the stars (see RMS.Routines.CameraMotion). It needs the stars and the
        #   platepar. The detections of a camera which stands still are left as they were measured
        self.mf_camera_motion = True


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



def hasNonEmptyOption(parser, section, option):
    """ Return True when the option exists in the section and its value is non-blank.

    Arguments:
        parser: [RawConfigParser] Loaded configuration parser.
        section: [str] Section name.
        option: [str] Option name.

    Return:
        [bool] True if the option exists and its value is not blank.
    """

    if not parser.has_option(section, option):
        return False

    value = parser.get(section, option)

    return (value is not None) and (value.strip() != '')



def parse(path, strict=True):
    """ Parses config file at the given path and returns the corresponding Config object.

    Arguments:
        path: [str] path to file (.config or dfnstation.cfg)
        strict: [bool]

    Returns:
        config: [Config]

    """

    # Keep the warnings of the config parser until logging is initialized, so they also get into the night
    #   log (see installEarlyLogBuffer)
    installEarlyLogBuffer()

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
    parseMonitorProcessing(config, parser)
    parseMatchedFilter(config, parser)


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


    # Optional scaling and/or cropping of the source raw video for further processing. An empty value
    #   keeps the default (no scaling) instead of failing the whole config
    if hasNonEmptyOption(parser, section, "video_scale_width"):
        config.video_scale_width = parser.getint(section, "video_scale_width")

    if hasNonEmptyOption(parser, section, "video_scale_height"):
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

    # UDP receive buffer for the GStreamer rtspsrc element (an empty value keeps the default)
    if hasNonEmptyOption(parser, section, "udp_buffer_size"):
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

    if parser.has_option(section, "initialize_camera"):
        config.initialize_camera = parser.getboolean(section, "initialize_camera")

    if parser.has_option(section, "raw_video_save"):
        config.raw_video_save = parser.getboolean(section, "raw_video_save")

    if parser.has_option(section, "raw_video_duration"):
        config.raw_video_duration = parser.getfloat(section, "raw_video_duration")

        # If the duration is negative, set it to 256 frames at the current FPS
        if config.raw_video_duration < 0:
            config.raw_video_duration = 256.0/float(config.fps)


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

    if parser.has_option(section, "frame_block_time"):
        block_time = parser.get(section, "frame_block_time").strip().lower()

        block_time_list = ['start', 'middle', 'end']
        if block_time not in block_time_list:
            log.warning('The frame block time {:s} is not one of {}. Defaulting to middle...'.format(
                block_time, block_time_list))
            block_time = 'middle'

        config.frame_block_time = block_time

    if parser.has_option(section, "ff_format"):
        config.ff_format = parser.get(section, "ff_format")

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

    if parser.has_option(section, "rolling_shutter_readout"):
        config.rolling_shutter_readout = parser.getfloat(section, "rolling_shutter_readout")

    if parser.has_option(section, "frame_time_offset"):
        config.frame_time_offset = parser.getfloat(section, "frame_time_offset")

    # The brightness-dependent centroid shift: four coefficients, or the option is ignored
    if parser.has_option(section, "centroid_bright_shift"):
        shift_str = parser.get(section, "centroid_bright_shift")
        try:
            shift = [float(v) for v in shift_str.replace(",", " ").split()]
        except ValueError:
            shift = []
        if len(shift) == 4:
            config.centroid_bright_shift = shift
        else:
            log.error("centroid_bright_shift needs 4 numbers (A_x, C_x, A_y, C_y), got: {:s}; no correction"
                      .format(shift_str))

    if parser.has_option(section, "centroid_bright_shift_mag_limit"):
        config.centroid_bright_shift_mag_limit = parser.getfloat(section, "centroid_bright_shift_mag_limit")

    # What the shift is a function of: 'magnitude' or 'intensity'; anything else is an error, and the magnitude
    #   is kept
    if parser.has_option(section, "centroid_bright_shift_basis"):
        basis = parser.get(section, "centroid_bright_shift_basis").strip().lower()
        if basis in ('magnitude', 'intensity'):
            config.centroid_bright_shift_basis = basis
        else:
            log.error("centroid_bright_shift_basis must be magnitude or intensity, got: {:s}; magnitude used"
                      .format(basis))

    # The knees of the linear and the quadratic terms of the intensity basis: two numbers, or the option is ignored
    if parser.has_option(section, "centroid_bright_shift_knees"):
        knees_str = parser.get(section, "centroid_bright_shift_knees")
        try:
            knees = [float(v) for v in knees_str.replace(",", " ").split()]
        except ValueError:
            knees = []
        if len(knees) == 2:
            config.centroid_bright_shift_knees = knees
        else:
            log.error("centroid_bright_shift_knees needs 2 numbers (linear, quadratic; ADU), got: {:s}; 0, 0 used"
                      .format(knees_str))

    if parser.has_option(section, "centroid_bright_shift_intensity_limit"):
        config.centroid_bright_shift_intensity_limit = parser.getfloat(section,
                                                                       "centroid_bright_shift_intensity_limit")

    # The coefficients of the position factor of the shift: six numbers, or the option is ignored
    if parser.has_option(section, "centroid_bright_shift_position"):
        position_str = parser.get(section, "centroid_bright_shift_position")
        try:
            position = [float(v) for v in position_str.replace(",", " ").split()]
        except ValueError:
            position = []
        if len(position) == 6:
            config.centroid_bright_shift_position = position
        else:
            log.error("centroid_bright_shift_position needs 6 numbers (B_x1, B_x2, B_x3, B_y1, B_y2, B_y3), got: "
                      "{:s}; the shift doesn't depend on the position".format(position_str))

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


    # Load the interval for saving video frame
    if parser.has_option(section, "frame_save_aligned_interval"):
        config.frame_save_aligned_interval = parser.getfloat(section, "frame_save_aligned_interval")

    # Set whether to delete, archive, or leave saved frames after making timelapse ('delete', 'tar', 'none')
    if parser.has_option(section, "frame_cleanup"):
        config.frame_cleanup = parser.get(section, "frame_cleanup").strip().lower()

    # Enable/disable showing a slideshow of last night's meteor detections on the screen during the day
    if parser.has_option(section, "slideshow_enable"):
        config.slideshow_enable = parser.getboolean(section, "slideshow_enable")


    # Enable/disable auto reprocessing
    if parser.has_option(section, "auto_reprocess"):
        config.auto_reprocess = parser.getboolean(section, "auto_reprocess")

    # Load the cap on failed auto-reprocess attempts per capture directory (an empty value keeps the default)
    if hasNonEmptyOption(parser, section, "auto_reprocess_max_attempts"):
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

    # Configure real-time detection.
    # TBD: normal detection will need a configuration item to enable/disble it.
    # TBD: It that case, no doubt some other settings must be overrifden or rejected 
    if parser.has_option(section, "realtime_video_detection"):
        config.realtime_video_detection = parser.getboolean(section, "realtime_video_detection")

    # The subdirectory of the nightly data directory used for realtime video detection
    if parser.has_option(section, "realtime_video_detection_night_subdir"):
        config.realtime_video_detection_night_subdir = parser.get(section, "realtime_video_detection_night_subdir")
        
    # Support having an entirely separate config file for realtime video detections
    if parser.has_option(section, "realtime_video_detection_config_file"):
        config.realtime_video_detection_config_file = parser.get(section, "realtime_video_detection_config_file")
        config.realtime_video_detection_config = parse(os.path.join(config.config_file_path, config.realtime_video_detection_config_file))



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

    # Frame requests on/off
    if parser.has_option(section, "frame_requests"):
        config.frame_requests = parser.getboolean(section, "frame_requests")

    # What is done with the frames of the requested windows (an empty value keeps the default)
    if hasNonEmptyOption(parser, section, "frame_requests_mode"):
        mode = parser.get(section, "frame_requests_mode").strip().lower()

        if mode in ("dry_run", "outbox", "upload"):
            config.frame_requests_mode = mode

        else:
            log.warning("Unknown frame_requests_mode '{:s}', using '{:s}'!".format(mode,
                config.frame_requests_mode))

    # Event monitor enabled
    if parser.has_option(section, "event_monitor_enabled"):
        config.event_monitor_enabled = parser.getboolean(section, "event_monitor_enabled")


    # Name to use for eventmonitor database (an empty value keeps the default or the name from [System])
    if parser.has_option(section, "event_monitor_db_name"):
        db_name = parser.get(section, "event_monitor_db_name").strip()
        if db_name:
            config.event_monitor_db_name = db_name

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
    pass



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

    if parser.has_option(section, "kht_cluster_min_size"):
        config.kht_cluster_min_size = parser.getfloat(section, "kht_cluster_min_size")

    if parser.has_option(section, "kht_cluster_min_deviation"):
        config.kht_cluster_min_deviation = parser.getfloat(section, "kht_cluster_min_deviation")

    if parser.has_option(section, "kht_delta"):
        config.kht_delta = parser.getfloat(section, "kht_delta")

    if parser.has_option(section, "kht_kernel_min_height"):
        config.kht_kernel_min_height = parser.getfloat(section, "kht_kernel_min_height")

    # Load the background reservoir size
    if parser.has_option(section, "background_reservoir_size"):
        config.background_reservoir_size = parser.getint(section, "background_reservoir_size")

    # Number of threads of the background of the frame chunks
    if parser.has_option(section, "median_threads"):
        config.median_threads = parser.getint(section, "median_threads")

    if parser.has_option(section, "kht_n_sigmas"):
        config.kht_n_sigmas = parser.getfloat(section, "kht_n_sigmas")

    if parser.has_option(section, "kht_morph_ops"):
        ops_str = parser.get(section, "kht_morph_ops")
        config.kht_morph_ops = [int(x.strip()) for x in ops_str.split(',')]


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

    if parser.has_option(section, "line_finder_algorithm"):
        config.line_finder_algorithm = parser.get(section, "line_finder_algorithm")

    if parser.has_option(section, "ransac_max_lines"):
        config.ransac_max_lines = parser.getint(section, "ransac_max_lines")

    if parser.has_option(section, "ransac_min_pixels"):
        config.ransac_min_pixels = parser.getint(section, "ransac_min_pixels")

    if parser.has_option(section, "ransac_distance_thresh"):
        config.ransac_distance_thresh = parser.getfloat(section, "ransac_distance_thresh")

    if parser.has_option(section, "ransac_min_line_length"):
        config.ransac_min_line_length = parser.getfloat(section, "ransac_min_line_length")

    if parser.has_option(section, "ransac_max_gap"):
        config.ransac_max_gap = parser.getfloat(section, "ransac_max_gap")

    if parser.has_option(section, "ransac_max_gap_frame_det"):
        config.ransac_max_gap_frame_det = parser.getfloat(section, "ransac_max_gap_frame_det")
        
    if parser.has_option(section, "ransac_max_gap_spatial_det"):
        config.ransac_max_gap_spatial_det = parser.getfloat(section, "ransac_max_gap_spatial_det")

    # 3D Line Finder (RANSAC 3D) parameters
    if parser.has_option(section, "ransac3d_max_lines"):
        config.ransac3d_max_lines = parser.getint(section, "ransac3d_max_lines")

    if parser.has_option(section, "ransac3d_min_points"):
        config.ransac3d_min_points = parser.getint(section, "ransac3d_min_points")

    if parser.has_option(section, "ransac3d_distance_thresh"):
        config.ransac3d_distance_thresh = parser.getfloat(section, "ransac3d_distance_thresh")

    if parser.has_option(section, "ransac3d_max_gap_frame"):
        config.ransac3d_max_gap_frame = parser.getfloat(section, "ransac3d_max_gap_frame")

    if parser.has_option(section, "ransac3d_max_gap_spatial"):
        config.ransac3d_max_gap_spatial = parser.getfloat(section, "ransac3d_max_gap_spatial")

    if parser.has_option(section, "ransac3d_min_frames"):
        config.ransac3d_min_frames = parser.getfloat(section, "ransac3d_min_frames")

    if parser.has_option(section, "ransac3d_iterations"):
        config.ransac3d_iterations = parser.getint(section, "ransac3d_iterations")

    if parser.has_option(section, "ransac3d_stitch_dist_thresh"):
        config.ransac3d_stitch_dist_thresh = parser.getfloat(section, "ransac3d_stitch_dist_thresh")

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

    if parser.has_option(section, "centroid_gaussian_fit"):
        config.centroid_gaussian_fit = parser.getboolean(section, "centroid_gaussian_fit")

    if parser.has_option(section, "centroid_gaussian_fit_method"):
        config.centroid_gaussian_fit_method = parser.get(section, "centroid_gaussian_fit_method")

    if parser.has_option(section, "centroid_gaussian_fit_radius"):
        config.centroid_gaussian_fit_radius = parser.getint(section, "centroid_gaussian_fit_radius")

    if parser.has_option(section, "centroid_gaussian_fit_max_shift"):
        config.centroid_gaussian_fit_max_shift = parser.getfloat(section, "centroid_gaussian_fit_max_shift")

    if parser.has_option(section, "centroid_gaussian_fit_max_nfev"):
        config.centroid_gaussian_fit_max_nfev = parser.getint(section, "centroid_gaussian_fit_max_nfev")

    if parser.has_option(section, "centroid_moving_gaussian_sigma_init"):
        config.centroid_moving_gaussian_sigma_init = parser.getfloat(
            section, "centroid_moving_gaussian_sigma_init")

    if parser.has_option(section, "centroid_moving_gaussian_min_speed"):
        config.centroid_moving_gaussian_min_speed = parser.getfloat(
            section, "centroid_moving_gaussian_min_speed")

    if parser.has_option(section, "centroid_moving_gaussian_max_deviation"):
        config.centroid_moving_gaussian_max_deviation = parser.getfloat(
            section, "centroid_moving_gaussian_max_deviation")

    if parser.has_option(section, "centroid_curve_refine"):
        config.centroid_curve_refine = parser.getboolean(section, "centroid_curve_refine")

    if parser.has_option(section, "centroid_curve_order"):
        config.centroid_curve_order = parser.getint(section, "centroid_curve_order")

    if parser.has_option(section, "centroid_curve_radius"):
        config.centroid_curve_radius = parser.getfloat(section, "centroid_curve_radius")

    if parser.has_option(section, "centroid_curve_min_frames"):
        config.centroid_curve_min_frames = parser.getint(section, "centroid_curve_min_frames")

    if parser.has_option(section, "centroid_curve_clip_sigma"):
        config.centroid_curve_clip_sigma = parser.getfloat(section, "centroid_curve_clip_sigma")

    if parser.has_option(section, "centroids_max_deviation"):
        config.centroids_max_deviation = parser.getfloat(section, "centroids_max_deviation")

    if parser.has_option(section, "centroids_max_distance"):
        config.centroids_max_distance = parser.getint(section, "centroids_max_distance")

    if parser.has_option(section, "centroids_filter_frame_gaps"):
        config.centroids_filter_frame_gaps = parser.getboolean(section, "centroids_filter_frame_gaps")


    if parser.has_option(section, "ang_vel_min"):
        config.ang_vel_min = parser.getfloat(section, "ang_vel_min")

    if parser.has_option(section, "ang_vel_max"):
        config.ang_vel_max = parser.getfloat(section, "ang_vel_max")


    if parser.has_option(section, "min_patch_intensity_multiplier"):
        config.min_patch_intensity_multiplier = parser.getfloat(section, "min_patch_intensity_multiplier")

    # Name of the ML model file in the share directory (an empty value keeps the default model rather than
    #   pointing the path at the share directory itself)
    if hasNonEmptyOption(parser, section, "ml_model_file"):
        config.ml_model_file = parser.get(section, "ml_model_file").strip()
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

    if parser.has_option(section, "roundness_threshold"):
        config.roundness_threshold = parser.getfloat(section, "roundness_threshold")

    if parser.has_option(section, "max_feature_ratio"):
        config.max_feature_ratio = parser.getfloat(section, "max_feature_ratio")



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
        config.platepars_flux_recalibrated_name = parser.get(section, "platepars_flux_recalibrated_name")

    if parser.has_option(section, "platepars_recalibrated_name"):
        config.platepars_recalibrated_name = parser.get(section, "platepars_recalibrated_name")

    if parser.has_option(section, "platepar_template_dir"):
        config.platepar_template_dir = parser.get(section, "platepar_template_dir")

    if parser.has_option(section, "platepar_remote_name"):
        config.platepar_remote_name = parser.get(section, "platepar_remote_name")

    if parser.has_option(section, "remote_platepar_dir"):
        config.remote_platepar_dir = parser.get(section, "remote_platepar_dir")

    # The model of a platepar fitted from scratch. An unknown distortion type keeps the default, as every fit would
    #   fail with it
    if parser.has_option(section, "platepar_distortion_type"):
        distortion_type = parser.get(section, "platepar_distortion_type").strip()
        if distortion_type in PLATEPAR_DISTORTION_TYPES:
            config.platepar_distortion_type = distortion_type
        else:
            log.warning("Unknown platepar_distortion_type '{:s}', using {:s}. Options: {:s}".format(
                distortion_type, config.platepar_distortion_type, ", ".join(PLATEPAR_DISTORTION_TYPES)))

    if parser.has_option(section, "platepar_equal_aspect"):
        config.platepar_equal_aspect = parser.getboolean(section, "platepar_equal_aspect")

    if parser.has_option(section, "platepar_asymmetry_corr"):
        config.platepar_asymmetry_corr = parser.getboolean(section, "platepar_asymmetry_corr")

    if parser.has_option(section, "platepar_decentering_corr"):
        config.platepar_decentering_corr = parser.getboolean(section, "platepar_decentering_corr")

    if parser.has_option(section, "platepar_force_distortion_centre"):
        config.platepar_force_distortion_centre = parser.getboolean(section, "platepar_force_distortion_centre")

    if parser.has_option(section, "catalog_mag_limit"):
        config.catalog_mag_limit = parser.getfloat(section, "catalog_mag_limit")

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

    if parser.has_option(section, "recalibration_lsq_refine"):
        config.recalibration_lsq_refine = parser.getboolean(section, "recalibration_lsq_refine")

    if parser.has_option(section, "mask_download_permissive"):
        config.mask_download_permissive = parser.getboolean(section, "mask_download_permissive")

    if parser.has_option(section, "mask_remote_name"):
        config.mask_remote_name = parser.get(section, "mask_remote_name")

    if parser.has_option(section, "remote_mask_dir"):
        config.remote_mask_dir = parser.get(section, "remote_mask_dir")

    # Automatic calibration
    if parser.has_option(section, "auto_calibration"):
        config.auto_calibration = parser.getboolean(section, "auto_calibration")

    if parser.has_option(section, "auto_calibration_interval"):
        config.auto_calibration_interval = parser.getfloat(section, "auto_calibration_interval")

    if parser.has_option(section, "auto_calibration_fit_vignetting"):
        config.auto_calibration_fit_vignetting = parser.getboolean(section, "auto_calibration_fit_vignetting")

    if parser.has_option(section, "auto_calibration_dry_run"):
        config.auto_calibration_dry_run = parser.getboolean(section, "auto_calibration_dry_run")

    if parser.has_option(section, "auto_calibration_max_mag_stddev"):
        config.auto_calibration_max_mag_stddev = parser.getfloat(section, "auto_calibration_max_mag_stddev")

    if parser.has_option(section, "auto_calibration_max_zone_mag_residual"):
        config.auto_calibration_max_zone_mag_residual = parser.getfloat(section,
                                                                        "auto_calibration_max_zone_mag_residual")

    # The limits of a sky with haze or clouds. A limit of the zero points which isn't positive would take
    #   every sky as hazy, and a clear fraction outside 0-1 every sky or none: the default is kept then
    if parser.has_option(section, "auto_calibration_haze_zero_point_scatter"):
        value = parser.getfloat(section, "auto_calibration_haze_zero_point_scatter")
        if value > 0:
            config.auto_calibration_haze_zero_point_scatter = value
        else:
            log.warning("The auto_calibration_haze_zero_point_scatter must be positive, using {:.2f}".format(
                config.auto_calibration_haze_zero_point_scatter))

    if parser.has_option(section, "auto_calibration_haze_zero_point_offset"):
        value = parser.getfloat(section, "auto_calibration_haze_zero_point_offset")
        if value > 0:
            config.auto_calibration_haze_zero_point_offset = value
        else:
            log.warning("The auto_calibration_haze_zero_point_offset must be positive, using {:.2f}".format(
                config.auto_calibration_haze_zero_point_offset))

    if parser.has_option(section, "auto_calibration_haze_min_clear_fraction"):
        value = parser.getfloat(section, "auto_calibration_haze_min_clear_fraction")
        if 0 <= value <= 1:
            config.auto_calibration_haze_min_clear_fraction = value
        else:
            log.warning("The auto_calibration_haze_min_clear_fraction must be between 0 and 1, using "
                        "{:.2f}".format(config.auto_calibration_haze_min_clear_fraction))

    if parser.has_option(section, "auto_calibration_check_min"):
        config.auto_calibration_check_min = parser.getfloat(section, "auto_calibration_check_min")

    if parser.has_option(section, "auto_calibration_retry_min"):
        config.auto_calibration_retry_min = parser.getfloat(section, "auto_calibration_retry_min")

    if parser.has_option(section, "auto_calibration_max_fits"):
        config.auto_calibration_max_fits = parser.getint(section, "auto_calibration_max_fits")

    if parser.has_option(section, "auto_calibration_nproc"):
        config.auto_calibration_nproc = parser.getint(section, "auto_calibration_nproc")

    if parser.has_option(section, "auto_calibration_refit_days"):
        config.auto_calibration_refit_days = parser.getfloat(section, "auto_calibration_refit_days")

    if parser.has_option(section, "auto_calibration_refit_nights"):
        config.auto_calibration_refit_nights = parser.getint(section, "auto_calibration_refit_nights")

    # The magnitude of the bright stars left out of the joint fits, none (or empty) to keep all stars
    if parser.has_option(section, "auto_calibration_bright_star_mag"):
        value = parser.get(section, "auto_calibration_bright_star_mag").strip()
        if value.lower() in ('', 'none'):
            config.auto_calibration_bright_star_mag = None
        else:
            try:
                config.auto_calibration_bright_star_mag = float(value)
            except ValueError:
                log.error("The auto_calibration_bright_star_mag must be a magnitude or none, not {:s}; all stars "
                          "are kept".format(value))
                config.auto_calibration_bright_star_mag = None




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


# When the monitor generates the night reports, see monitor_report_mode
MONITOR_REPORT_MODES = ('sunrise', 'idle', 'external', 'none')


def parseMatchedFilter(config, parser):
    section = "MatchedFilter"

    if not parser.has_section(section):
        return

    for name in ("mf_enable", "mf_velocity_search", "mf_replace_detection", "mf_cloud_filter", "mf_streak_search",
                 "mf_per_frame_rows", "mf_noise_sky_floor", "mf_camera_motion"):
        if parser.has_option(section, name):
            setattr(config, name, parser.getboolean(section, name))

    if parser.has_option(section, "mf_run_frames"):
        run_frames = [int(v) for v in parser.get(section, "mf_run_frames").split(",") if v.strip()]
        if run_frames and all(v > 0 for v in run_frames):
            config.mf_run_frames = run_frames
        else:
            print("Invalid mf_run_frames, using {:s}".format(str(config.mf_run_frames)))

    for name in ("mf_block_frames", "mf_slow_run_frames", "mf_min_hits",
                 "mf_max_measure_frames", "mf_min_centroids", "mf_edge_margin", "mf_min_frames", "mf_threads",
                 "mf_smooth_frames", "mf_saturation_level", "mf_max_tracks", "mf_link_max_gap", "mf_max_bin",
                 "mf_cloud_min_matched", "mf_segment_overlap", "mf_faint_max_tracks"):
        if parser.has_option(section, name):
            setattr(config, name, parser.getint(section, name))

    for name in ("mf_threshold", "mf_ang_vel_min", "mf_ang_vel_max", "mf_psf_sigma", "mf_max_pos_error",
                 "mf_min_sample_snr", "mf_star_threshold", "mf_persistence", "mf_clip", "mf_trail_level", "mf_min_displacement",
                 "mf_sigma_scale", "mf_track_significance", "mf_tier_speed", "mf_cloud_max_offset",
                 "mf_buffer_memory", "mf_cache_memory", "mf_line_concentration", "mf_max_width",
                 "mf_track_deviation_fwhm", "mf_track_deviation_length", "mf_faint_threshold"):
        if parser.has_option(section, name):
            setattr(config, name, parser.getfloat(section, name))

    if parser.has_option(section, "mf_gpu"):
        gpu = parser.get(section, "mf_gpu").strip().lower()
        if gpu in ("auto", "on", "off"):
            config.mf_gpu = gpu
        else:
            print("Unknown mf_gpu '{:s}', using '{:s}'".format(gpu, config.mf_gpu))


def parseMonitorProcessing(config, parser):
    """ Read the options of the monitor (RMS.MonitorProcessFrameInterface) from the [MonitorProcessing] section.

    Arguments:
        config: [Config] Configuration, updated.
        parser: [ConfigParser] The parsed config file.
    """

    section = "MonitorProcessing"

    if not parser.has_section(section):
        return

    if parser.has_option(section, "monitor_save_images"):
        config.monitor_save_images = parser.getboolean(section, "monitor_save_images")

    if parser.has_option(section, "monitor_report_mode"):
        report_mode = parser.get(section, "monitor_report_mode").strip().lower()

        if report_mode in MONITOR_REPORT_MODES:
            config.monitor_report_mode = report_mode
        else:
            print("Unknown monitor_report_mode '{:s}', using '{:s}'".format(report_mode,
                config.monitor_report_mode))

    if parser.has_option(section, "monitor_report_quiet_min"):
        config.monitor_report_quiet_min = parser.getfloat(section, "monitor_report_quiet_min")

    if parser.has_option(section, "monitor_partial_report_time"):
        partial_time = parser.get(section, "monitor_partial_report_time").strip()

        try:
            if partial_time:
                datetime.datetime.strptime(partial_time, "%H:%M")
            config.monitor_partial_report_time = partial_time

        except ValueError:
            print("Invalid monitor_partial_report_time '{:s}' (HH:MM expected), partial reports are "
                  "disabled".format(partial_time))

    if parser.has_option(section, "monitor_night_cutoff_hours"):
        config.monitor_night_cutoff_hours = parser.getfloat(section, "monitor_night_cutoff_hours")

    if parser.has_option(section, "monitor_upload"):
        config.monitor_upload = parser.getboolean(section, "monitor_upload")

    if parser.has_option(section, "monitor_delete_images_days"):
        config.monitor_delete_images_days = parser.getfloat(section, "monitor_delete_images_days")

    if parser.has_option(section, "monitor_delete_old_data"):
        config.monitor_delete_old_data = parser.getboolean(section, "monitor_delete_old_data")

    if parser.has_option(section, "monitor_update_platepar"):
        config.monitor_update_platepar = parser.getboolean(section, "monitor_update_platepar")

    if parser.has_option(section, "monitor_auto_calibration"):
        config.monitor_auto_calibration = parser.getboolean(section, "monitor_auto_calibration")

    # The interval of the monitor is also the interval of the shared automatic calibration
    #   (RMS.Astrometry.AutoCalibration reads auto_calibration_interval)
    if parser.has_option(section, "monitor_auto_calibration_interval"):
        config.monitor_auto_calibration_interval = parser.getfloat(section, "monitor_auto_calibration_interval")
        config.auto_calibration_interval = config.monitor_auto_calibration_interval

    if parser.has_option(section, "monitor_auto_calibration_fit_vignetting"):
        config.monitor_auto_calibration_fit_vignetting = parser.getboolean(section,
                                                                           "monitor_auto_calibration_fit_vignetting")

    if parser.has_option(section, "monitor_auto_calibration_dry_run"):
        config.monitor_auto_calibration_dry_run = parser.getboolean(section, "monitor_auto_calibration_dry_run")

    if parser.has_option(section, "monitor_auto_calibration_periodic_refit"):
        config.monitor_auto_calibration_periodic_refit = parser.getboolean(section,
                                                                           "monitor_auto_calibration_periodic_refit")

    if parser.has_option(section, "monitor_save_ecsv"):
        config.monitor_save_ecsv = parser.getboolean(section, "monitor_save_ecsv")

    if parser.has_option(section, "monitor_shower_association"):
        config.monitor_shower_association = parser.getboolean(section, "monitor_shower_association")

    if parser.has_option(section, "monitor_fov_kml"):
        config.monitor_fov_kml = parser.getboolean(section, "monitor_fov_kml")

    if parser.has_option(section, "monitor_flux"):
        config.monitor_flux = parser.getboolean(section, "monitor_flux")

    if parser.has_option(section, "monitor_observation_summary"):
        config.monitor_observation_summary = parser.getboolean(section, "monitor_observation_summary")

    if parser.has_option(section, "monitor_continuous"):
        config.monitor_continuous = parser.getboolean(section, "monitor_continuous")

    if parser.has_option(section, "monitor_continuous_chunks"):
        config.monitor_continuous_chunks = max(parser.getint(section, "monitor_continuous_chunks"), 1)

    if parser.has_option(section, "monitor_live"):
        config.monitor_live = parser.getboolean(section, "monitor_live")

    if parser.has_option(section, "monitor_live_piece_frames"):
        config.monitor_live_piece_frames = max(parser.getint(section, "monitor_live_piece_frames"), 1)

    if parser.has_option(section, "monitor_live_end_wait"):
        config.monitor_live_end_wait = max(parser.getfloat(section, "monitor_live_end_wait"), 1.0)

    if parser.has_option(section, "monitor_staging_dir"):
        staging_dir = parser.get(section, "monitor_staging_dir").strip()
        config.monitor_staging_dir = os.path.expanduser(staging_dir) if staging_dir else ''

    if parser.has_option(section, "monitor_status"):
        config.monitor_status = parser.getboolean(section, "monitor_status")

    if parser.has_option(section, "monitor_status_interval"):
        config.monitor_status_interval = max(parser.getfloat(section, "monitor_status_interval"), 1.0)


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
