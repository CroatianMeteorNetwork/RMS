""" Freeing up space for new observations by deleting old files. """


import sys
import ctypes
import os
import errno
import stat
import platform
import shutil
import datetime
import time
import glob
import argparse
import subprocess

import ephem

from RMS.Astrometry.Conversions import datetime2UnixTime
from RMS.CaptureDuration import captureDuration
from RMS.ConfigReader import loadConfigFromDirectory
from RMS.FrameRequests import keepFramesFrom
from RMS.Logger import LoggingManager, getLogger
from RMS.Misc import FRAME_DIR_FORMAT, RmsDateTime, UTCFromTimestamp
from RMS.UploadManager import queuedFiles
from Utils.GenerateTimelapse import IMAGE_PATTERN

# Get the logger from the main module
log = getLogger("rmslogger")


# The raw frames of the last RAW_FRAME_DAYS_MIN days are never deleted by their age, whatever frame_days_to_keep is,
#   as the frames of the last night may still wait for the timelapse
RAW_FRAME_DAYS_MIN = 2

# Directory in the data directory with the uploaded event archives which are kept (see event_monitor_keep_days)
EVENT_ARCHIVE_DIR = "EventMonitorArchive"

# An archive which waits for the upload window is not deleted by the number of files to keep or the quotas during
#   this many days. After that the window is too short, and the archives must not pile up without a limit
UPLOAD_WAIT_DAYS = 7


# Python 2 doesn't have the timestamp function, so make one
if (sys.version_info[0] < 3) or (sys.version_info[1] < 4):
    
    # python version < 3.3
    def timestamp(date):
        return time.mktime(date.timetuple())

else:

    def timestamp(date):
        return date.timestamp()


def quotaReport(capt_dir_quota, config, after=False):
    """
    Args:
        capt_dir_quota : GB allowance for captured directories
        config : station configuration file
        after : optional, default false, selects an appropriate report header

    Returns:
        str : \n delimited report suitable for printing or logging
    """

    captured_dir = os.path.join(config.data_dir, config.captured_dir)
    archived_dir = os.path.join(config.data_dir, config.archived_dir)
    log_dir = os.path.join(config.data_dir, config.log_dir)

    frames_files = os.path.join(config.data_dir, config.frame_dir)
    time_files = os.path.join(config.data_dir, config.times_dir)
    video_files = os.path.join(config.data_dir, config.video_dir)

    frames_files_used_space = usedSpace(frames_files)
    time_files_used_space = usedSpace(time_files)
    video_files_used_space = usedSpace(video_files)
    archived_dir_used_space = usedSpace(archived_dir)
    captured_dir_used_space = usedSpace(captured_dir)
    log_dir_used_space = usedSpace(log_dir)
    data_dir_used_space = usedSpace(config.data_dir)
    size_archived_dirs = sizeArchivedDirs(config)
    size_bz2_files = sizeBz2Files(config)

    continuous_capture_used_space = frames_files_used_space + time_files_used_space + video_files_used_space

    if config.log_files_quota != 0:
        log_files_pc = 100 * log_dir_used_space / config.log_files_quota
    else:
        log_files_pc = 0

    if config.continuous_capture_quota != 0:
        continuous_capture_pc = 100 * continuous_capture_used_space / config.continuous_capture_quota
    else:
        continuous_capture_pc = 0

    if config.bz2_files_quota != 0:
        bz2_files_pc = 100 * size_bz2_files / config.bz2_files_quota
    else:
        bz2_files_pc = 0

    if config.arch_dir_quota != 0:
        arch_dir_pc = 100 * size_archived_dirs / config.arch_dir_quota
    else:
        arch_dir_pc = 0

    if config.arch_dir_quota + config.bz2_files_quota != 0:
        total_arch_pc = 100 * archived_dir_used_space / (config.arch_dir_quota + config.bz2_files_quota)
    else:
        total_arch_pc = 0

    if config.rms_data_quota != 0:
        total_rms_data_pc = 100 * data_dir_used_space / config.rms_data_quota
    else:
        total_rms_data_pc = 0

    if capt_dir_quota != 0:
        captured_dir_pc = 100 * captured_dir_used_space / capt_dir_quota
    else:
        captured_dir_pc = 0

    usage = shutil.disk_usage(config.data_dir)

    rep = "\n\n"
    rep += ("--------------------------------------------------------------\n")
    if after:
        rep += ("Directory quotas after management\n")
    else:
        rep += ("Directory quotas before management\n")
    rep += ("--------------------------------------------------------------\n")
    rep += ("Usage and quotas\n")
    rep += "\n"
    rep += ("                                           Used     Quota\n")


    rep += ("                       frames files : {:7.02f}GB\n".format(frames_files_used_space))
    rep += ("                         time files : {:7.02f}GB\n".format(time_files_used_space))
    rep += ("                        video files : {:7.02f}GB\n".format(video_files_used_space))
    rep += ("                                        ----------------------\n")
    rep += ("       total for continuous capture : {:7.02f}GB {:7.02f}GB {:3.0f}%\n".format(continuous_capture_used_space, config.continuous_capture_quota, continuous_capture_pc))
    rep += ("\n")
    rep += ("                          bz2 files : {:7.02f}GB {:7.02f}GB {:3.0f}%\n".format(size_bz2_files, config.bz2_files_quota, bz2_files_pc))
    rep += ("               archived directories : {:7.02f}GB {:7.02f}GB {:3.0f}%\n".format(size_archived_dirs, config.arch_dir_quota, arch_dir_pc))
    rep += ("                                        ----------------------\n")
    rep += (" bz2 files and archived directories : {:7.02f}GB {:7.02f}GB {:3.0f}%\n".format(archived_dir_used_space , config.arch_dir_quota + config.bz2_files_quota, total_arch_pc))
    rep += ("\n")
    rep += ("               captured directories : {:7.02f}GB {:7.02f}GB {:3.0f}%\n".format(captured_dir_used_space, capt_dir_quota, captured_dir_pc))
    rep += ("                          log files : {:7.02f}GB {:7.02f}GB {:3.0f}%\n".format(log_dir_used_space,config.log_files_quota, log_files_pc))
    rep += ("                                        ----------------------\n")
    rep += ("                 total for RMS_data : {:7.02f}GB {:7.02f}GB {:3.0f}%\n".format(data_dir_used_space, config.rms_data_quota, total_rms_data_pc))
    rep += "\n"
    rep += (" logical partition information\n")
    if usage.total > 0:
        rep += ("      partition containing RMS_data : {:7.02f}GB {:7.02f}GB {:3.0f}%\n".format(usage.used / (1024 ** 3), usage.total / (1024 ** 3) , 100 * usage.used / usage.total))
    else:
        rep += ("      partition containing RMS_data : {:7.02f}GB {:7.02f}GB\n".format(usage.used / (1024 ** 3), usage.total / (1024 ** 3)))
    rep += ("--------------------------------------------------------------\n")

    return rep

def availableSpace(dirname):
    """
    Returns the number of free bytes on the drive that p is on.

    Source: https://atlee.ca/blog/posts/blog20080223getting-free-diskspace-in-python.html
    """

    if platform.system() == 'Windows':

        free_bytes = ctypes.c_ulonglong(0)

        ctypes.windll.kernel32.GetDiskFreeSpaceExW(ctypes.c_wchar_p(dirname), None, None,
            ctypes.pointer(free_bytes))

        return free_bytes.value

    else:
        st = os.statvfs(dirname)

        return st.f_bavail*st.f_frsize


def usedSpaceRecursive(obj_path):
    """
    Calculates space used by recursion

    Args:
        obj_path : path from which to start searching

    Returns:
        GB file size of files found in directory path
    """

    obj_path = os.path.expanduser(obj_path)
    n = 0
    if os.path.isdir(obj_path):
        n += 4.024 / (1024 ** 2) # allowance for size of directory node 4.0k
        for directory_entry in os.listdir(obj_path):
            directory_entry_path = os.path.join(obj_path, directory_entry)
            if os.path.islink(directory_entry_path):
                continue
            if os.path.isfile(directory_entry_path):
                n += os.path.getsize(directory_entry_path) / 1024 ** 3
            else:
                n += usedSpace(directory_entry_path)
    else:
        n += os.path.getsize(obj_path) / 1024 ** 3
    return n

def usedSpaceFromOS(obj_path):
    """
    Calculates used space by a call to du

    Args:
        obj_path : path from which to start searching

    Returns:
        GB file size of files found in directory path
    """
    obj_path = os.path.expanduser(obj_path)
    byte_encode = subprocess.check_output(["du", "-d0", obj_path])
    text = byte_encode.decode(encoding="utf-8")
    value = text.split("\t")[0]

    return float(value) / (1024 ** 2)


def usedSpaceNoRecursion(obj_path):
    """
    Calculates used space using os.walk()

    Args:
        obj_path : path from which to start searching

    Returns:
        GB file size of files found in directory path
        """

    obj_path = os.path.expanduser(obj_path)
    path_list, n = os.walk(obj_path), 0

    if os.path.isfile(obj_path):
        n += os.path.getsize(obj_path) / 1024 ** 3

    for root, directory_list, file_list in path_list:
        time.sleep(0.001)
        for _ in directory_list:
            n += 4.024 / 1024 ** 2
        for file_name in file_list:
            n += os.path.getsize(os.path.join(root, file_name)) / 1024 ** 3
    return n

def usedSpace(obj):
    """
    Args:
        obj (): file system object from where to start searching

    Returns:
        size beneath this object in GB (bytes / 1024 **3 )
    """

    obj = os.path.expanduser((obj))
    return usedSpaceNoRecursion(obj)


def objectsToDeleteByTime(top_level_dir, directories_list, quota_gb=0):
    """
    Return a list of the oldest files to delete to reduce the size of all the files in a list
    of directories to a quota 
    
    Args:
        top_level_dir : path to top level directory
        directory_path_list : list of paths to directories to be examined
        quota_gb : allowed quota in gb
    
    Returns:
        list of files to be deleted
    
    """

    # Strategy

    # Make three lists and zip together into file dates, file paths, file sizes in GB
    # Reverse sort by date
    # Iterate through the list adding up the sizes until the accumulator > quota
    # Then start appending the paths to the delete list

    accumulated_size = 0
    accumulated_deletion_size = 0
    objects_to_delete = []
    logged_deletion_start_time = False

    if len(directories_list) == 0:
        log.warn("objectsToDelete by time passed an empty list of directories")
    elif len(directories_list) == 1:
        log.info("Managing directory {}".format(directories_list[0]))
    elif len(directories_list) > 1:
        log.info("Managing directories:")
        for directory in directories_list:
            log.info("    {}".format(directory))

    file_dates_list, file_paths_list, file_sizes_list, file_date_path_size_list  = [], [], [], []
    # iterate through all the files in each of the directories building up three lists of path, sizes and dates
    for directory_path in directories_list:
        log.info("Working on directory {}".format(directory_path))
        for root, directory_list, file_list in os.walk(os.path.join(top_level_dir, directory_path)):
            for file_name in file_list:
                # sleep to allow other processes to run
                time.sleep(0.0001)
                file_paths_list.append(os.path.join(root, file_name))
                file_sizes_list.append(os.path.getsize(os.path.join(root, file_name)))
                file_dates_list.append(os.path.getmtime(os.path.join(root, file_name)))
            # combine the three lists into one list sorted by date, newest first
            file_date_path_size_list = list(reversed(sorted(list(zip(file_dates_list, file_paths_list, file_sizes_list)))))


    for file_date_path_size in file_date_path_size_list:
        accumulated_size += file_date_path_size[2] / (1024 ** 3)
        if accumulated_size > quota_gb:
            accumulated_deletion_size += file_date_path_size[2] / (1024 ** 3)
            if not logged_deletion_start_time:
                log.info("Deleting files before {}".format(UTCFromTimestamp.utcfromtimestamp(file_date_path_size[0]).strftime('%Y%m%d_%H%M%S')))
                logged_deletion_start_time = True
            objects_to_delete.append(file_date_path_size[1])
        pass
    log.info("Quota allowance is                {:7.03f}GB".format(quota_gb))
    log.info("Total size of files found is      {:7.03f}GB".format(accumulated_size))

    if logged_deletion_start_time:
        log.info("Total size of files to delete is  {:7.03f}GB".format(accumulated_deletion_size))
        log.info("Size after management will be     {:7.03f}GB".format(accumulated_size - accumulated_deletion_size))
    else:
        log.info("Within quota, not required to delete any files.")
        time.sleep(1)

    return objects_to_delete

def objectsToDelete(object_path, stationID, quota_gb=0, bz2=False):
    """
    Args:
        object_path: path to directory to be checked
        quota_gb: target size of objects in directory
        bz2: look at bz2 files if set true, else only work on directories

    Returns:
        list of full paths to file system objects for deletion
    """

    if (quota_gb == 0) or (quota_gb is None):
        log.info("Disc quota system disabled for {:s}".format(object_path))
        return []

    # get a list of objects
    if bz2:
        object_list = getBz2Files(object_path, stationID)
    else:
        object_list = getNightDirs(object_path, stationID)


    # reverse it to put newest at top
    object_list.reverse()

    # initialise variables and a list
    n, objects_to_delete = 0, []

    # iterate through building up an accumulator, once the accumulator passes quota
    # append items to delete to the list. This means that the space used will be under quota
    # if all these items are deleted
    for obj in object_list:
        obj_size = usedSpace(os.path.join(object_path,obj))
        n += obj_size
        if n > quota_gb:
            log.info("{}, size {:.1f}GB marked for deletion".format(obj, obj_size))
            objects_to_delete.append(os.path.join(object_path,obj))

    return objects_to_delete

def rmList(delete_list, dummy_run=True, log_deletions=True):
    """
    Args:
        delete_list (): list of full paths to objects to be deleted
        dummy_run (): optional, default True, conducts a dummy run with no deletions

    Returns:
        None
    """

    if delete_list is None:
        log.warn("rmList passed a list of None")
        return

    files_to_delete_count = len(delete_list)
    if not log_deletions:

        if files_to_delete_count < 1:
            log.info("Nothing to delete")
        elif files_to_delete_count == 1:
            log.info("Deleting {} file".format(files_to_delete_count))
        elif files_to_delete_count > 1:
            log.info("Deleting {} files, anticipated time {:.0f} seconds".format(files_to_delete_count, files_to_delete_count / 100))

    elif len(delete_list) > 100:
        log.info("Deleting {} files, anticipated time {:.0f} seconds, files will not be logged individually"
                            .format(files_to_delete_count, files_to_delete_count / 500))
        log_deletions = False

    for full_path in delete_list:
        # sleep to allow other threads to run
        time.sleep(0.001)

        full_path = os.path.expanduser(full_path)
        try:
            if dummy_run:
                if log_deletions:
                    log.info("Config setting inhibited deletion of {}".format(os.path.basename(full_path)))
            else:
                if os.path.exists(full_path):
                    if os.path.isdir(full_path):
                        shutil.rmtree(full_path)
                        if log_deletions:
                            log.info("Deleted directory {}".format(os.path.basename(full_path)))
                    if os.path.isfile(full_path):
                        os.remove(full_path)
                        if log_deletions:
                            log.info("Deleted file {}".format(os.path.basename(full_path)))
                else:
                    log.warning("Attempted to delete {}, which did not exist".format(full_path))
        except:
            log.info("Could not delete {}".format(os.path.basename(full_path)))


def sizeArchivedDirs(config):
    """
    Args:
        config (): Station config file

    Returns:
        size in bytes of the archived directories
    """

    archived_path = os.path.join(config.data_dir, config.archived_dir)
    directory_list = getNightDirs(os.path.join(config.data_dir, config.archived_dir), config.stationID)
    directory_list.reverse()

    n = 0
    for directory in directory_list:
        dir_size = usedSpace(os.path.join(archived_path, directory))
        n += dir_size
    return n


def sizeBz2Files(config):
    """
    Args:
        config ():Station config file

    Returns:
        size in GB of all the .bz2 files in the archived directory
    """

    file_list = getBz2Files(os.path.join(config.data_dir, config.archived_dir), config.stationID)
    file_list.reverse()
    bz2_path = os.path.join(config.data_dir, config.archived_dir)

    n = 0
    for bz2_file in file_list:
        file_size = os.path.getsize(os.path.join(bz2_path, bz2_file))

        n += file_size / (1024 ** 3)

    return n


def keptPathSet(keep_paths):
    """ Normalize the paths which must not be deleted, so they can be compared to the paths found on disk.

    Arguments:
        keep_paths: [list] Paths of directories or files, or None. None entries are ignored.

    Return:
        [set] Real paths of the kept objects.
    """

    if not keep_paths:
        return set()

    return set(os.path.realpath(path) for path in keep_paths if path)


def isKept(path, keep):
    """ Check if the path is one of the kept objects.

    Arguments:
        path: [str] Path of a directory or a file.
        keep: [set] Real paths of the kept objects, made by keptPathSet.

    Return:
        [bool] True if the object must not be deleted.
    """

    return bool(keep) and (os.path.realpath(path) in keep)


def filesWaitingForWindow(config):
    """ Find the files which wait for the upload window and must not be deleted meanwhile.

    Arguments:
        config: [Config] Station configuration.

    Return:
        [list] Paths of the files in the upload queue which are not older than UPLOAD_WAIT_DAYS. Empty without an
            upload window.
    """

    if not (config.upload_enabled and config.upload_window):
        return []

    try:
        oldest_time = time.time() - 86400*UPLOAD_WAIT_DAYS
        return [path for path in queuedFiles(config)
            if os.path.isfile(path) and (os.path.getmtime(path) >= oldest_time)]

    except (OSError, ValueError) as e:
        log.warning("The files waiting for the upload could not be read: {}".format(e))
        return []


def getEventArchives(data_dir, station_id):
    """ Find the uploaded event archives which were kept on the station (see event_monitor_keep_days).

    Arguments:
        data_dir: [str] Path to the RMS data directory.
        station_id: [str] Station code, only the archives of this station are returned.

    Return:
        [list] Pairs (modification time, path) of the archives, sorted from the oldest to the newest.
    """

    archives = []
    pattern = os.path.join(glob.escape(data_dir), EVENT_ARCHIVE_DIR, "{:s}_*.tar.bz2".format(station_id))
    for path in glob.glob(pattern):

        # Skip an archive which was deleted meanwhile
        try:
            archives.append((os.path.getmtime(path), path))
        except OSError:
            continue

    return sorted(archives)


def deleteEventArchives(data_dir, config, space_needed=None):
    """ Delete the kept event archives which are too old, or the oldest ones until there is enough free space.

    Arguments:
        data_dir: [str] Path to the RMS data directory.
        config: [Config] Station configuration.

    Keyword arguments:
        space_needed: [float] Free space needed (bytes): the oldest archives are deleted until it is free. None
            by default, the archives older than event_monitor_keep_days are deleted. When this option is 0, the
            archives kept before it was changed stay until the space is needed.
    """

    oldest_time = time.time() - 86400*config.event_monitor_keep_days

    n_deleted = 0
    for modified, path in getEventArchives(data_dir, config.stationID):

        # Stop at the first archive which can stay, the rest is newer
        if space_needed is not None:
            if availableSpace(data_dir) > space_needed:
                break
        elif (config.event_monitor_keep_days <= 0) or (modified >= oldest_time):
            break

        try:
            os.remove(path)
            n_deleted += 1
        except OSError as e:
            log.warning("The event archive {:s} could not be deleted: {}".format(path, e))

    if n_deleted:
        log.info("Deleted {:d} kept event archives".format(n_deleted))


def getNightDirs(dir_path, stationID):
    """ Returns a sorted list of directories in the given directory which conform to the captured directories
        names. 

    Arguments:
        dir_path: [str] Path to the data directory.
        stationID: [str] Name of the station. The directory will have to contain this string to be taken
            as the night directory.

    Return:
        dir_list: [list] A list of night directories in the data directory.

    """

    # Get a list of directories in the given directory
    if not os.path.exists(dir_path):
        return []
    dir_list = [dir_name for dir_name in os.listdir(dir_path) if os.path.isdir(os.path.join(dir_path, dir_name))]

    # Get a list of directories which conform to the captured directories names
    dir_list = [dir_name for dir_name in dir_list if (len(dir_name.split('_')) > 3) and (stationID in dir_name)]
    dir_list = sorted(dir_list)

    return dir_list


def getRawItems(dir_path, in_video_dir=False, unique=False):
    """ Designed to work with dir_path = frame_dir, video_dir, OR times_dir
        For video_dir: returns a sorted list of directories with mkv clips
        For frame_dir: returns a sorted list of processed frames-(archive, timelapse, json) files
        For times_dir: returns a sorted list of processed frame times (ft file) archives
        
        Directories are not added for frame_dir or times_dir as they may not have gone through post-processing;
        post-processing ensures raw directories for these are removed

    Arguments:
        dir_path: [str] Path to the raw video / frames / frame times directory.
        in_video_dir: [bool] Set this to True when dir_path is video directory. False by default.
        unique: [bool] Set this to True to get unique files by date 

    Return:
        dir_list: [list] A list of directories / files in the raw video / frame / frame time directories,
            each corresponding to one day of data

    """

    # Helper function to check frames file conditions
    def isProcessedFrameFile(path):
        suffix = [
            '_frametimes.json',
            '_frames_timelapse.mp4',
            '_frames_timelapse.tar',
            '_frames_timelapse.tar.gz',
            '_frames_timelapse.tar.bz2',
            '_frames.tar',
            '_frames.tar.gz',
            '_frames.tar.bz2',
            '_FT.tar',
            '_FT.tar.bz2'
        ]
        return (os.path.isfile(path) and any(path.endswith(end) for end in suffix))

    # Get a list of directories / files in the given directory
    if not os.path.exists(dir_path):
        return []
    
    raw_list = []

    # All of raw video, frame, and frame time directories follow Year/Day/Hour/ hierarchy for files.
    for entry in os.listdir(dir_path):
        entry_path = os.path.join(dir_path, entry)

        if not os.path.isdir(entry_path):
            if not in_video_dir and isProcessedFrameFile(entry_path):
                raw_list.append(entry_path)        # collect the .mp4 / .json / .tar.*
            continue                               # then move on to next entry

        if in_video_dir:
            raw_list += [
                os.path.join(entry_path, day_dir)
                for day_dir in os.listdir(entry_path)
                if os.path.isdir(os.path.join(entry_path, day_dir))
            ]
        else:
            raw_list += [
                os.path.join(entry_path, day_file)
                for day_file in os.listdir(entry_path)
                if isProcessedFrameFile(os.path.join(entry_path, day_file))
            ]

    # Output files with unique dates - used for counting frame files (in days) in the main function deleteOldObservations
    # The local function above isProcessedFrameFiles lists the multiple frames data files suffixes that could exist for 
    # a single day
    if unique:
        unique_dates = []
        temp_path_list = []

        for raw_item in raw_list:
            date = os.path.basename(raw_item).split('_')[1] # YYYYMMDD-DoY
            if date not in unique_dates:
                temp_path_list += [raw_item]
                unique_dates += [date]

        raw_list = temp_path_list

    return sorted(raw_list)


def isLinkOrJunction(path):
    """ Whether the path is a symbolic link or a Windows junction, which may lead to data elsewhere.

    Arguments:
        path: [str] Path.

    Return:
        [bool] True for a link or a junction (or a path which cannot be checked).
    """

    if os.path.islink(path):
        return True

    # Junctions (os.path.isjunction from Python 3.12, the reparse point attribute before)
    isjunction = getattr(os.path, "isjunction", None)
    if (isjunction is not None) and isjunction(path):
        return True

    try:
        attributes = getattr(os.lstat(path), "st_file_attributes", 0)
    except OSError:
        return True

    return bool(attributes & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0))


def getRawFrameDays(frame_dir):
    """ Returns the day directories of the raw frames (the first two levels of RMS.Misc.FRAME_DIR_FORMAT,
        frame_dir/YYYY/YYYYMMDD-DDD), oldest first. The processed frame files (timelapses, archives) are not in
        them.

    Arguments:
        frame_dir: [str] Path to the frame directory.

    Return:
        day_list: [list] A list of (date, path) tuples, the date as a naive datetime of the start of the UTC day.
    """

    # The formats of the year and the day directories, as RMS.RawFrameSave makes them
    year_format, day_format = FRAME_DIR_FORMAT.split('/')[:2]

    def listDir(dir_path):
        """ The names in a directory, none if it cannot be listed (e.g. removed meanwhile by the timelapse).

        Arguments:
            dir_path: [str] Path to the directory.

        Return:
            [list] The names, empty for an empty directory or one which could not be listed (logged).
        """
        try:
            return os.listdir(dir_path)
        except OSError as e:
            log.warning("Could not list {}: {}".format(dir_path, e))
            return []

    if not os.path.isdir(frame_dir):
        return []

    day_list = []

    # Only the year and day directories with the names RMS gives them, anything else is left alone
    for year_name in listDir(frame_dir):

        # A linked year directory (link or junction) may lead to an archive elsewhere, it is never entered
        year_path = os.path.join(frame_dir, year_name)
        if (not os.path.isdir(year_path)) or isLinkOrJunction(year_path):
            continue

        for day_name in listDir(year_path):

            day_path = os.path.join(year_path, day_name)
            if (not os.path.isdir(day_path)) or isLinkOrJunction(day_path):
                continue

            # The day directory in the directory of its year, exactly as RMS names them
            try:
                date = datetime.datetime.strptime(day_name, day_format)
            except ValueError:
                continue

            if (date.strftime(year_format) != year_name) or (date.strftime(day_format) != day_name):
                continue

            day_list.append((date, day_path))

    return sorted(day_list)


def sharesStorage(path_a, path_b):
    """ Whether two directories are the same, or one is inside the other (after resolving links).

    Arguments:
        path_a: [str] Path to a directory.
        path_b: [str] Path to a directory.

    Return:
        [bool] True if they overlap.
    """

    real_a = os.path.realpath(path_a)
    real_b = os.path.realpath(path_b)

    return (real_a == real_b) or real_a.startswith(real_b.rstrip(os.sep) + os.sep) \
        or real_b.startswith(real_a.rstrip(os.sep) + os.sep)


def removeTree(dir_path, station_id=None):
    """ Deletes the saved frames in a directory and its subdirectories (images named as RMS.RawFrameSave names
        them, see Utils.GenerateTimelapse.IMAGE_PATTERN), without following links or Windows junctions inside it
        (also on the Python versions whose shutil.rmtree follows junctions), then the directories left empty.
        Any other file stays, with its directory. A file which cannot be deleted is logged and skipped.

    Arguments:
        dir_path: [str] Path to the directory.

    Keyword arguments:
        station_id: [str] Only the frames of this station are deleted, e.g. in a directory shared with other
            stations. None by default, the frames of any station.

    Return:
        (n_files, n_bytes): [tuple] Number of frames deleted and their size in bytes.
    """

    n_files = 0
    n_bytes = 0

    # The directory is checked again just before it is entered, in case it was replaced by a link meanwhile
    if isLinkOrJunction(dir_path):
        log.error("{} became a link, not entered".format(dir_path))
        return n_files, n_bytes

    try:
        entries = list(os.scandir(dir_path))
    except OSError as e:
        log.error("Could not list {}: {}".format(dir_path, e))
        return n_files, n_bytes

    for entry in entries:

        # Directories are emptied first, links and junctions are never entered (nor deleted)
        if isLinkOrJunction(entry.path):
            continue

        if entry.is_dir(follow_symlinks=False):
            files, size = removeTree(entry.path, station_id=station_id)
            n_files += files
            n_bytes += size
            continue

        # Only the saved frames (of the station) are deleted
        match = IMAGE_PATTERN.match(entry.name)
        if (match is None) or ((station_id is not None) and (match.group("station") != station_id)):
            continue

        try:
            size = entry.stat(follow_symlinks=False).st_size
            os.remove(entry.path)

        except OSError as e:
            log.error("Failed to delete {}: {}".format(entry.path, e))
            continue

        n_files += 1
        n_bytes += size

    # The directory is removed if nothing is left in it
    try:
        os.rmdir(dir_path)
    except OSError as e:
        if e.errno not in (errno.ENOTEMPTY, errno.EEXIST):
            log.error("Failed to delete {}: {}".format(dir_path, e))

    return n_files, n_bytes


def deleteOldRawFrameDays(frame_dir, days_to_keep, keep_from=None, now=None, station_id=None):
    """ Deletes the day directories of raw frames older than the given number of days, also the frames which
        were never made into a timelapse (the timelapse failed or is off, or frame_cleanup is none). A day is
        deleted only when all of it is older, and never when it holds frames from keep_from on.

    Arguments:
        frame_dir: [str] Path to the frame directory.
        days_to_keep: [float] Days before now from which the raw frames are kept.

    Keyword arguments:
        keep_from: [datetime] Naive UTC time, the frames from it on are kept (frames of requested windows not
            packed yet, see RMS.FrameRequests.keepFramesFrom). None by default.
        now: [datetime] Naive UTC time. None by default, the current time.
        station_id: [str] Only the frames of this station are deleted (named as RMS.RawFrameSave names them), the
            frames of other stations sharing the directory are kept with their days. None by default, the frames
            of any station.

    Return:
        (n_deleted, gb_deleted): [tuple] Number of days whose frames were deleted, and their size in GB.
    """

    if now is None:
        now = RmsDateTime.utcnow()

    # Only the days which ended before the cutoff are deleted. Days to keep reaching back before the earliest
    #   date there is keep everything
    try:
        cutoff = now - datetime.timedelta(days=days_to_keep)
    except OverflowError:
        return 0, 0.0

    if (keep_from is not None) and (keep_from < cutoff):
        cutoff = keep_from

    # The station code as it is written into the names of the frames
    if station_id is not None:
        station_id = str(station_id).zfill(3)

    n_deleted = 0
    gb_deleted = 0.0

    for date, day_path in getRawFrameDays(frame_dir):

        # Days are sorted, the first one ending after the cutoff ends the deletion
        if date + datetime.timedelta(days=1) > cutoff:
            break

        # The frames which cannot be deleted are logged and skipped, the others are deleted
        n_files, n_bytes = removeTree(day_path, station_id=station_id)

        # Days with no frames of the station left to delete are not counted
        if n_files:
            n_deleted += 1
        gb_deleted += n_bytes/1024**3

    return n_deleted, gb_deleted


def getBz2Files(dir_path, stationID):
    """ Returns a sorted list of bz2 files in the given directory which conform to the RMS compress archdir names. 

    Arguments:
        dir_path: [str] Path to the data directory.
        stationID: [str] Name of the station. The file will have to contain this string to be taken 
        as a compressed archdir.

    Return:
        dir_list: [list] A list of bz2 files in the data directory.

    """

    # Get a list of files in the given directory
    if not os.path.exists(dir_path):
        return []
    bz2_list = [bz2_name for bz2_name in os.listdir(dir_path) if os.path.isfile(os.path.join(dir_path, bz2_name))]

    # Get a list of files which conform to the required pattern
    bz2_list = [bz2_name for bz2_name in bz2_list if (len(bz2_name.split('_')) > 3) and (stationID in bz2_name)]
    bz2_list = sorted(bz2_list)

    return bz2_list



def deleteNightFolders(dir_path, config, delete_all=False, keep=None):
    """ Deletes captured data directories to free up disk space. Either only one directory will be deleted
        (the oldest one), or all directories will be deleted (if delete_all = True).

    Arguments:
        dir_path: [str] Path to the data directory.
        config: [Configuration object]

    Keyword arguments:
        delete_all: [bool] If True, all data folders will be deleted. False by default.
        keep: [set] Real paths of the directories which must not be deleted (see keptPathSet). None by
            default.

    Return:
        dir_list: [list] A list of remaining night directories in the data directory, without the kept ones.

    """

    # Get the list of night directories, the kept ones are neither deleted nor counted as remaining
    dir_list = [dir_name for dir_name in getNightDirs(dir_path, config.stationID)
        if not isKept(os.path.join(dir_path, dir_name), keep)]

    # Delete the night directories
    for dir_name in dir_list:
        
        # Delete the next directory in the list, i.e. the oldest one
        try:
            shutil.rmtree(os.path.join(dir_path, dir_name))
        except OSError:
            continue

        # If only one (first) directory should be deleted, break the loop
        if not delete_all:
            break


    # Return the list of remaining night directories
    return [dir_name for dir_name in getNightDirs(dir_path, config.stationID)
        if not isKept(os.path.join(dir_path, dir_name), keep)]


def deleteRawItems(dir_path, delete_all=False, in_video_dir=False, unique=False):
    """ Designed to work with dir_path = frame_dir, video_dir, OR times_dir
        Uses the output of getRawItems. It deletes single item(s) unless delete_all = True.

        For video_dir: delete a single day's directory with mkv clips, 
        For frame_dir: delete a single day's SET of processed frames-(archive, timelapse, json) files
        For times_dir: delete a single day's archive of processed frame times (ft file)
        
        Directories are not deleted for frame_dir or times_dir as they may not have gone through post-processing;
        post-processing ensures raw directories for these are removed

    Arguments:
        dir_path: [str] Path to the raw video / frames / frame times directory.
        delete_all: [bool] If True, all raw video / frame / frame time data will be deleted. False by default.
        in_video_dir: [bool] Set this to True when dir_path is video directory. False by default.
        unique: [bool] Set this to True to get unique files by date 

    Return:
        dir_list: [list] A list of remaining raw video/frame directories/files in the data directory.
    """

    # Get the list of raw directories/files
    del_list = getRawItems(dir_path, in_video_dir=in_video_dir)

    # Delete the raw video / frames directories / files, respectively
    for item in del_list:
        
        # Delete the next directory or file(s) in the list, i.e. the oldest ones
        try:
            # For frames_dir or times_dir
            if not in_video_dir:
                
                # For frame files, each day has a triplet of files: an archive (gz or bz2), a timelapse, and a json file
                # We match file date for this batch of files for one day. The file base names are of type STATIONID_YYYYMMDD-DoY_*
                date_str = os.path.basename(item).split('_')[1]

                # Delete all files with this target date
                files_to_delete = [path for path in del_list if date_str in os.path.basename(path)]

                for file in files_to_delete:
                    os.remove(file)

            # For video_dir
            else:
                shutil.rmtree(item)

        except OSError:
            continue

        # If only one (first) directory should be deleted, break the loop
        if not delete_all:
            break

    # Return the list of remaining raw video / frame / frame time directories
    return getRawItems(dir_path, in_video_dir=in_video_dir, unique=unique)



def getFiles(dir_path, stationID):
    """ Returns a sorted list of files in the given directory which conform to the captured file names.

    Arguments:
        dir_path: [str] Path to the data directory.
        stationID: [str] Name of the station. The file name will have to contain this string

    Return:
        file_list: [list] A list of files the data directory.

    """

    # Get list of files in the given directory
    file_list = [file_name for file_name in os.listdir(dir_path) if os.path.isfile(os.path.join(dir_path, file_name))]

    # Filter files containing station ID in its name
    file_list = [file_name for file_name in file_list if (len(file_name.split('_')) > 3) and (stationID in file_name)]

    return sorted(file_list)



def deleteFiles(dir_path, config, delete_all=False, keep=None):
    """ Deletes data files free up disk space. Either only one file will be deleted
        (the oldest one), or all files will be deleted (if delete_all = True).

    Arguments:
        dir_path: [str] Path to the data directory.
        config: [Configuration object]

    Keyword arguments:
        delete_all: [bool] If True, all data folders will be deleted. False by default.
        keep: [set] Real paths of the files which must not be deleted (see keptPathSet). None by default.

    Return:
        file_list: [list] A list of remaining files in the data directory, without the kept ones.

    """

    # Get sorted list of files in dir_path, the kept ones are neither deleted nor counted as remaining
    file_list = [file_name for file_name in getFiles(dir_path, config.stationID)
        if not isKept(os.path.join(dir_path, file_name), keep)]

    # Delete first file or all files
    for file_name in file_list:

        try:
            os.remove(os.path.join(dir_path, file_name))
        except:
            print('There was an error deleting the file: ', os.path.join(dir_path, file_name))

        # break for loop when deleting only one file
        if not delete_all:
            break

    return [file_name for file_name in getFiles(dir_path, config.stationID)
        if not isKept(os.path.join(dir_path, file_name), keep)]




def nextNightSpaceNeeded(config, duration):
    """ The approximate disk space needed for a night of capture: the FF files, the extra space always kept free,
        and the raw videos and frames if they are saved.

    Arguments:
        config: [Config] The station configuration.
        duration: [float] Duration of the capture in seconds.

    Return:
        [float] The needed space in bytes.
    """

    # Calculate the approx. size of the FF files of the night
    next_night_bytes = (duration*config.fps)/256*config.width*config.height*4

    # Always leave at least 2 GB free for archive
    next_night_bytes += config.extra_space_gb*(1024**3)


    # Calculating space for raw frames and videos.
    # In case of continuous capture, frames and videos will be captured throughout the day (86400 seconds).
    # Else, they will happen as long as nighttime capture is runnning

    if config.continuous_capture:
        duration = 86400

    if config.raw_video_save:

        # Taking a ~0.25 Mbps average video bitrate (default 720p capture @ 25 fps)
        raw_video_bytes = duration*0.25*(1024**2)

        # Roughly scaling for higher resolutions
        raw_video_bytes *= (config.width*config.height)/(1280*720)

        # Roughly scaling for fps
        raw_video_bytes *= (config.fps)/(25)

        next_night_bytes += raw_video_bytes


    if config.save_frames: # (estimated value of 3GB maximum for 24 hours)
        next_night_bytes += 3*(1024**3)

    return next_night_bytes



def deleteOldObservations(data_dir, captured_dir, archived_dir, config, duration=None, keep_paths=None):
    """ Deletes old observation directories to free up space for new ones.

    Arguments:
        data_dir: [str] Path to the RMS data directory which contains the Captured and Archived directories
        captured_dir: [str] Captured directory name.
        archived_dir: [str] Archived directory name.
        config: [Configuration object]

    Keyword arguments:
        duration: [float] Duration of next video capturing in seconds. If None (by default), duration will
            be calculated for the next night.
        keep_paths: [list] Night directories and archive files which must not be deleted, e.g. a night which
            was just processed and whose archives are still waiting to be uploaded. None by default.

    Return:
        [bool]: True if there's enough space for the next night's data, False if not.

    """

    captured_dir = os.path.join(data_dir, captured_dir)
    archived_dir = os.path.join(data_dir, archived_dir)
    frame_dir = os.path.join(data_dir, config.frame_dir)
    video_dir = os.path.join(data_dir, config.video_dir)
    times_dir = os.path.join(data_dir, config.times_dir)

    # Objects which must not be deleted
    keep = keptPathSet(keep_paths)

    # clear down logs first
    log.info('clearing down log files')
    deleteOldLogfiles(data_dir, config)

    # next purge out any old ArchivedFiles folders, compressed files, and video clips
    log.info('clearing down old data')
    # The files waiting for the upload window are kept here and by the quotas, but not when the space for the next
    #   night has to be freed below
    keep_waiting = keep | keptPathSet(filesWaitingForWindow(config))
    deleteOldDirs(data_dir, config, keep=keep_waiting)


    if config.quota_management_enabled:
        # calculate the captured directory allowance and print to log
        if (config.rms_data_quota is None or
            config.arch_dir_quota is None or
            config.bz2_files_quota is None or
            config.continuous_capture_quota is None or
            config.log_files_quota is None):
            log.info("Deleting files by space quota is not enabled, some quota is None.")
        else:
            capt_dir_quota = config.rms_data_quota
            capt_dir_quota -= config.arch_dir_quota
            capt_dir_quota -= config.bz2_files_quota
            capt_dir_quota -= config.continuous_capture_quota
            capt_dir_quota -= config.log_files_quota

            if capt_dir_quota <= 0:
                log.warning("No quota allocation remains for captured directories, please increase rms_data_quota")
                capt_dir_quota = 0

            deleteByQuota(archived_dir, capt_dir_quota, captured_dir, config, keep=keep_waiting)

    # Calculate the approximate needed disk space for the next night

    # If the duration of capture is not given
    if duration is None:

        # Time of next local noon
        #ct = RmsDateTime.utcnow()
        #noon_time = datetime.datetime(ct.year, ct.month, ct.date, 12)

        # Initialize the observer and find the time of next noon
        o = ephem.Observer()  
        o.lat = str(config.latitude)
        o.long = str(config.longitude)
        o.elevation = config.elevation
        sun = ephem.Sun()

        try:
            sunrise = o.previous_rising(sun, start=ephem.now())
            noon_time = o.next_transit(sun, start=sunrise).datetime()

        except (ephem.NeverUpError, ephem.AlwaysUpError):
            # Polar night/day: the Sun never crosses the horizon, so there is no
            # rising/transit. captureDuration() below handles polar conditions
            # itself, so fall back to the current time as the reference point.
            log.warning("Polar day/night: no Sun rising/transit; using current time for disk estimate")
            noon_time = RmsDateTime.utcnow()

        # if ct.hour > 12:
        #     noon_time += datetime.timedelta(days=1)


        # Get the duration of the next night
        _, duration = captureDuration(config.latitude, config.longitude, config.elevation, 
            current_time=noon_time)


    # Calculate the approx. size for the next night
    next_night_bytes = nextNightSpaceNeeded(config, duration)

    ######

    log.info("Need {:.2f} GB for next night".format(next_night_bytes/1024/1024/1024))


    # The kept event archives are copies of uploaded files, so they go before any other data
    if availableSpace(data_dir) <= next_night_bytes:
        deleteEventArchives(data_dir, config, space_needed=next_night_bytes)

    # If there's enough free space, don't do anything
    if availableSpace(data_dir) > next_night_bytes:
        return True


    # Intermittently delete captured and archived directories until there's enough free space
    prev_available_space = availableSpace(data_dir)
    log.info("Available space before deleting: {:.2f} GB".format(prev_available_space/1024/1024/1024))
    nothing_deleted_count = 0
    free_space_status = False
    while True:

        # Delete one day of video directory data
        video_dirs_remaining = deleteRawItems(video_dir, in_video_dir=True)

        log.info("Deleted dir(s) in video files directory: {:s}".format(video_dir))
        log.info("Free space: {:.2f} GB".format(availableSpace(data_dir)/1024/1024/1024))

        # Break if there's enough space
        if availableSpace(data_dir) > next_night_bytes:
            free_space_status = True
            break


        # Delete one day of frame directory data
        frame_dirs_remaining = deleteRawItems(frame_dir)

        log.info("Deleted files in frame directory: {:s}".format(frame_dir))
        log.info("Free space: {:.2f} GB".format(availableSpace(data_dir)/1024/1024/1024))

        # Break if there's enough space
        if availableSpace(data_dir) > next_night_bytes:
            free_space_status = True
            break


        # Delete one captured directory
        captured_dirs_remaining = deleteNightFolders(captured_dir, config, keep=keep)

        log.info("Deleted dir in captured directory: {:s}".format(captured_dir))
        log.info("Free space: {:.2f} GB".format(availableSpace(data_dir)/1024/1024/1024))

        # Break if there's enough space
        if availableSpace(data_dir) > next_night_bytes:
            free_space_status = True
            break


        # Delete one archived directory
        archived_dirs_remaining = deleteNightFolders(archived_dir, config, keep=keep)

        log.info("Deleted dir in archived directory: {:s}".format(archived_dir))
        log.info("Free space: {:.2f} GB".format(availableSpace(data_dir)/1024/1024/1024))

        # Break if there's enough space
        if availableSpace(data_dir) > next_night_bytes:
            free_space_status = True
            break


        # Delete one day of times directory data
        times_dirs_remaining = deleteRawItems(times_dir)

        log.info("Deleted dir(s) in ft files directory: {:s}".format(times_dir))
        log.info("Free space: {:.2f} GB".format(availableSpace(data_dir)/1024/1024/1024))

        # Break if there's enough space
        if availableSpace(data_dir) > next_night_bytes:
            free_space_status = True
            break


        # Wait 10 seconds between deletes. This helps to balance out the space distribution if multiple
        #   instances of RMS are running on the same system
        log.info("Still not enough space, waiting 10 s...")
        time.sleep(10)

        # If no folders left to delete, try to delete archived files
        if (len(captured_dirs_remaining) + len(archived_dirs_remaining) + 
            len(frame_dirs_remaining) + len(video_dirs_remaining) + len(times_dirs_remaining) == 0):

            log.info("Deleted all Capture, Archived, Frame, Video and Time directories, deleting archived bz2 files...")

            archived_files_remaining = deleteFiles(archived_dir, config, keep=keep)

            # If there's nothing left to delete, return False
            if len(archived_files_remaining) == 0:
                free_space_status = False
                break


        # Break the there's enough space
        if availableSpace(data_dir) > next_night_bytes:
            free_space_status = True
            break


        # If nothing was deleted in this loop, count how may time this happened
        if availableSpace(data_dir) == prev_available_space:
            log.info("Nothing got deleted...")
            nothing_deleted_count += 1

        else:
            nothing_deleted_count = 0


        # If nothing was deleted for 100 loops, indicate that no more space can be freed
        if nothing_deleted_count >= 100:
            free_space_status = False
            break

        prev_available_space = availableSpace(data_dir)


    # If there is still not enough space, wait 10 seconds to see if perhaps other users are clearing their
    #   space if this is a multiuser setup
    if free_space_status is False:

        time.sleep(10)

        # If there's still not enough space, return False
        if availableSpace(data_dir) < next_night_bytes:
            return False


    return True


def deleteByQuota(archived_dir, capt_dir_quota, captured_dir, config, keep=None):
    """
    By quotas deletes the oldest files in each section. This method does
    not delete log files.

    Args:
        archived_dir (): Full path to the archive directory
        capt_dir_quota (): Quota for captured directories
        captured_dir (): Path to the captured directoreis
        config (): Station config
        keep (): optional, set of real paths of night directories and archives which must not be deleted
            (see keptPathSet)

    Returns:
        None
    """

    log.info("Starting quota based disc space management...")

    # Log the actual use and quotas before the start of the work
    log.info(quotaReport(capt_dir_quota, config, after=False))

    # Manage size of the captured directory
    delete_list = objectsToDelete(captured_dir, config.stationID, capt_dir_quota, bz2=False)
    delete_list = [path for path in delete_list if not isKept(path, keep)]
    rmList(delete_list, dummy_run= not config.quota_management_enabled)

    # Manage the size of the archived directory
    delete_list = objectsToDelete(archived_dir, config.stationID, config.arch_dir_quota, bz2=False)
    delete_list = [path for path in delete_list if not isKept(path, keep)]
    rmList(delete_list, dummy_run= not config.quota_management_enabled)

    # Manage the size of the bz2 files
    delete_list = objectsToDelete(archived_dir, config.stationID, config.bz2_files_quota, bz2=True)
    delete_list = [path for path in delete_list if not isKept(path, keep)]
    rmList(delete_list, dummy_run= not config.quota_management_enabled)

    # Manage the size of the log files
    delete_list = objectsToDeleteByTime(config.data_dir, [config.log_dir], config.log_files_quota)
    rmList(delete_list, dummy_run=not config.quota_management_enabled)

    # Manage the size of the continuous capture directories
    delete_list = objectsToDeleteByTime(config.data_dir,
                                        [config.frame_dir, config.times_dir, config.video_dir],
                                        config.continuous_capture_quota)
    rmList(delete_list, dummy_run=not config.quota_management_enabled)


    # Log the actual use and the quotas after the work
    log.info(quotaReport(capt_dir_quota, config, after=True))


def deleteOldDirs(data_dir, config, keep=None):
    """ Deletes the oldest night directories, raw data and archives above the configured counts to keep.

    Arguments:
        data_dir: [str] Path to the RMS data directory.
        config: [Configuration object]

    Keyword arguments:
        keep: [set] Real paths of the night directories and archive files which must not be deleted (see
            keptPathSet). They do not count towards the numbers to keep. None by default.
    """

    # Deleting old archived dirs
    archived_dir = os.path.join(data_dir, config.archived_dir)
    orig_count = 0
    final_count = 0
    if config.arch_dirs_to_keep > 0:
        # The kept directories are neither counted nor deleted
        archdir_list = [dir_name for dir_name in getNightDirs(archived_dir, config.stationID)
            if not isKept(os.path.join(archived_dir, dir_name), keep)]
        orig_count = len(archdir_list)
        while len(archdir_list) > config.arch_dirs_to_keep:
            prev_length = len(archdir_list)
            archdir_list = deleteNightFolders(archived_dir, config, keep=keep)
            if len(archdir_list) == prev_length:
                log.error("Failed to delete folder from ArchivedFiles. Exiting loop.")
                break
        final_count = len(archdir_list)
    log.info('Purged {} older folders from ArchivedFiles'.format(orig_count - final_count))


    # Deleting old captured dirs
    orig_count = 0
    final_count = 0
    captured_dir = os.path.join(data_dir, config.captured_dir)
    if config.capt_dirs_to_keep > 0:
        # The kept directories are neither counted nor deleted
        captdir_list = [dir_name for dir_name in getNightDirs(captured_dir, config.stationID)
            if not isKept(os.path.join(captured_dir, dir_name), keep)]
        orig_count = len(captdir_list)
        while len(captdir_list) > config.capt_dirs_to_keep:
            prev_length = len(captdir_list)
            captdir_list = deleteNightFolders(captured_dir, config, keep=keep)
            if len(captdir_list) == prev_length:
                log.error("Failed to delete folder from CapturedFiles. Exiting loop.")
                break
        final_count = len(captdir_list)
    log.info('Purged {} older folders from CapturedFiles'.format(orig_count - final_count))


    # Deleting old kept event archives
    deleteEventArchives(data_dir, config)


    # Deleting old frame dir files
    orig_count = 0
    final_count = 0
    frame_dir = os.path.join(data_dir, config.frame_dir)
    if config.frame_days_to_keep > 0:
        framedir_list = getRawItems(frame_dir, unique=True)
        orig_count = len(framedir_list)
        while len(framedir_list) > config.frame_days_to_keep:
            prev_length = len(framedir_list)
            framedir_list = deleteRawItems(frame_dir, unique=True)
            if len(framedir_list) == prev_length:
                log.error("Failed to delete folder from FrameFiles. Exiting loop.")
                break
        final_count = len(framedir_list)
    log.info('Purged old files from {} days in FrameFiles'.format(orig_count - final_count))


    # Deleting old raw frames: the day directories older than frame_days_to_keep, but at least the last
    #   RAW_FRAME_DAYS_MIN days are kept for the timelapse, and the frames of the requested windows not packed yet.
    #   This also deletes the frames which were never made into a timelapse, so they cannot fill the disk
    # The day directories of the videos and the FT files have the same names, so the whole days are deleted only
    #   if the frame directory does not share its storage with them (or is the data directory itself)
    shared_dirs = [path for path in (os.path.join(data_dir, config.video_dir), os.path.join(data_dir,
        config.times_dir)) if sharesStorage(frame_dir, path)]
    if os.path.realpath(frame_dir) == os.path.realpath(data_dir):
        shared_dirs.append(data_dir)
    if (config.frame_days_to_keep > 0) and shared_dirs:
        log.warning("Old raw frames not purged: FrameFiles shares its storage with {}".format(
            ", ".join(shared_dirs)))

    elif config.frame_days_to_keep > 0:

        # One clock for the age of the frames and for the frame requests
        now = RmsDateTime.utcnow()
        now_unix = datetime2UnixTime(now)

        # When the windows of the frame requests cannot be read, all raw frames are kept this time. A failure
        #   here never stops the rest of the cleanup or the capture
        try:
            n_days, gb_deleted = deleteOldRawFrameDays(frame_dir,
                max(config.frame_days_to_keep, RAW_FRAME_DAYS_MIN),
                keep_from=keepFramesFrom(config, now=now_unix, unreadable=datetime.datetime.min), now=now,
                station_id=config.stationID)
            log.info('Purged raw frames of {} days from FrameFiles ({:.2f} GB)'.format(n_days, gb_deleted))

        except Exception:
            log.exception("Purging the old raw frames from FrameFiles failed")


    # Deleting old video dirs
    orig_count = 0
    final_count = 0
    video_dir = os.path.join(data_dir, config.video_dir)
    if config.video_days_to_keep > 0:
        videodir_list = getRawItems(video_dir, in_video_dir=True)
        orig_count = len(videodir_list)
        while len(videodir_list) > config.video_days_to_keep:
            prev_length = len(videodir_list)
            videodir_list = deleteRawItems(video_dir, in_video_dir=True)
            if len(videodir_list) == prev_length:
                log.error("Failed to delete folder from VideoFiles. Exiting loop.")
                break
        final_count = len(videodir_list)
    log.info('Purged {} days of old folders from VideoFiles'.format(orig_count - final_count))


    # Deleting old video timestamp (ft file) archives.
    orig_count = 0
    final_count = 0
    times_dir = os.path.join(data_dir, config.times_dir)
    if config.times_days_to_keep > 0:
        timesdir_list = getRawItems(times_dir)
        orig_count = len(timesdir_list)
        while len(timesdir_list) > config.times_days_to_keep:
            prev_length = len(timesdir_list)
            timesdir_list = deleteRawItems(times_dir)
            if len(timesdir_list) == prev_length:
                log.error("Failed to delete folder from TimeFiles. Exiting loop.")
                break
        final_count = len(timesdir_list)
    log.info('Purged {} days of old folders from TimeFiles'.format(orig_count - final_count))


    # Deleting old bz2 files
    orig_count = 0
    final_count = 0
    if config.bz2_files_to_keep > 0:
        # The kept archives are neither counted nor deleted
        bz2_list = [file_name for file_name in getBz2Files(archived_dir, config.stationID)
            if not isKept(os.path.join(archived_dir, file_name), keep)]
        orig_count = len(bz2_list)
        while len(bz2_list) > config.bz2_files_to_keep:
            try:
                os.remove(os.path.join(archived_dir, bz2_list[0]))
                bz2_list.pop(0)
            except OSError as e:
                log.error("Failed to delete file {}: {}. Exiting loop.".format(bz2_list[0], e))
                break
        final_count = len(bz2_list)
    log.info('Purged {} older bz2 files from ArchivedFiles'.format(orig_count - final_count))
    return


def deleteOldLogfiles(data_dir, config, days_to_keep=None):
    """ Deletes old observation directories to free up space for new ones.

    Arguments:
        data_dir: [str] Path to the RMS data directory which contains the Captured and Archived directories
        config: [Configuration object]
        days_to_keep: [int] number of days to retain, default None means read from config file
    """
    log_dir = os.path.join(data_dir, config.log_dir)
    
    # Date to purge before
    if days_to_keep is None:
        days_to_keep = int(config.logdays_to_keep)
    date_to_purge_to = datetime.datetime.now() - datetime.timedelta(days=days_to_keep)
    date_to_purge_to = timestamp(date_to_purge_to)

    # Only going to purge RMS log files
    flist = glob.glob1(log_dir, 'log*.log*')

    for fl in flist:

        log_file_path = os.path.join(log_dir, fl)

        # Check if the file exists and check if it should be purged
        if os.path.isfile(log_file_path):

            # Get the file modification time
            file_mtime = os.stat(log_file_path).st_mtime

            # If the file is older than the date to purge to and days_to_keep > 0
            # delete it
            if file_mtime < date_to_purge_to and days_to_keep > 0:
                try:
                    os.remove(log_file_path)
                    log.info("deleted {}".format(fl))
                except Exception as e:
                    log.warning('unable to delete {}: '.format(log_file_path) + repr(e))
                

if __name__ == '__main__':
    """ Delete old data to free up space for next night's run
    """
    arg_parser = argparse.ArgumentParser(description=""" Deleting old observations.""")
    arg_parser.add_argument('-c', '--config', nargs=1, metavar='CONFIG_PATH', type=str, help="Path to a config file")
    cml_args = arg_parser.parse_args()

    print("Disc use routine checks - these should all produce similar results")
    print("Used space no recursion   {:.5f}GB".format(usedSpaceNoRecursion("~/source/RMS")))
    print("Used space with recursion {:.5f}GB".format(usedSpaceRecursive("~/source/RMS")))
    print("Used space from OS        {:.5f}GB".format(usedSpaceFromOS("~/source/RMS")))

    cfg_path = os.path.abspath('.') # default to using config from current folder
    cfg_file = '.config'

    if cml_args.config:
        if os.path.isfile(cml_args.config[0]):
            cfg_path, cfg_file = os.path.split(cml_args.config[0])
    config = loadConfigFromDirectory(cfg_file, cfg_path)

    # Initialize the logger
    log_manager = LoggingManager()
    log_manager.initLogging(config)
    log = getLogger("rmslogger")

    if not os.path.isdir(config.data_dir):
        log.info('Data Dir not found {}'.format(config.data_dir))
    else:
        log.info('deleting obs from {}'.format(config.data_dir))
        deleteOldObservations(config.data_dir, config.captured_dir, config.archived_dir, config)
