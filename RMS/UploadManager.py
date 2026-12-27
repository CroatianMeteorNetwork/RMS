""" Functions for uploading files to server via SFTP. """

import errno
import hashlib
import logging
import os
import ctypes
import multiprocessing
import random
import time
import sys
import threading

from queue import Empty
from multiprocessing import Manager

import paramiko
from paramiko.sftp import CMD_EXTENDED, CMD_STATUS

from RMS.Logger import LoggingManager, getLogger, getLoggingQueue, initChildProcess
from RMS.Misc import mkdirP, UTCFromTimestamp, runWithTimeout, AtomicFlag, BoundedLock, \
    setParentDeathSignal, exitIfParentGone, startParentWatch
from RMS.UploadWindow import UploadWindow

# Suppress Paramiko internal errors before they appear in logs
getLogger("paramiko.transport").setLevel(logging.CRITICAL)
getLogger("paramiko.auth_handler").setLevel(logging.CRITICAL)

QueueEmpty = Empty

# Get the logger from the main module
log = logging.getLogger("rmslogger")


# Files are uploaded under a temporary name ending in this suffix and renamed once complete
PARTIAL_UPLOAD_SUFFIX = '.part'

# Size of one SFTP write in bytes, the same as paramiko's put() uses
UPLOAD_CHUNK_SIZE = 32768

# A resumed upload starts this many bytes before the end of the partial upload on the server. The last
#   writes before an interruption may not have reached the disk of the server intact (e.g. if the server
#   crashed), and this is more than paramiko keeps in flight (its SSH channel window of 2 MiB)
UPLOAD_RESUME_BACK_OFF = 4*1024*1024

# Number of bytes before the resume point which are compared with the local file before resuming
UPLOAD_RESUME_CHECK_SIZE = 64*1024

# Partial uploads not written to in this many days are removed from the remote directory
PARTIAL_UPLOAD_MAX_AGE_DAYS = 7

# Urgent upload safeguards (used for time-critical frame requests):
# Random startup delay before opening an urgent SFTP connection, so many stations finishing the same window
#   do not hit sshd at the exact same second
URGENT_JITTER_S = 20.0

# Exponential cool-off after a failed urgent upload (5 min -> 10 -> 20 -> 40 -> 60 min + jitter). While in
#   cool-off, urgent files fall back to the normal queue without opening new SSH connections; resets on any
#   successful upload
URGENT_COOLDOWN_S = 300.0
URGENT_MAX_COOLDOWN_S = 3600.0
URGENT_COOLDOWN_JITTER_S = 60.0

# Longer cool-off when SSH authentication is rejected (e.g. bad/unauthorized key), so a misconfigured station
#   does not pummel sshd or trip fail2ban
URGENT_AUTH_COOLDOWN_S = 3600.0
URGENT_AUTH_MAX_COOLDOWN_S = 7200.0

# Longest wait for an upload queue lock (s) before going on without it. The queue locks are held for at most
#   about a second (a queue drain, a 1 s queue read, a small queue file rewrite), never during an upload, so
#   this leaves ample room for a slow SD card. A longer wait means that the holder died with the lock taken
QUEUE_LOCK_TIMEOUT_S = 10.0

# Restarts of an upload manager process which died (SupervisedUploadManager): at most UPLOAD_RESTART_MAX
#   restarts within a rolling window of UPLOAD_RESTART_WINDOW_S, each after a wait which starts at
#   UPLOAD_RESTART_BACKOFF_S and doubles with every restart in the window. The process is checked every
#   UPLOAD_WATCHDOG_INTERVAL_S
UPLOAD_RESTART_MAX = 3
UPLOAD_RESTART_WINDOW_S = 3600.0
UPLOAD_RESTART_BACKOFF_S = 30.0
UPLOAD_WATCHDOG_INTERVAL_S = 10.0

# Longest wait (s) of a call which queues files for the end of an upload manager restart. A restart reads the
#   queue of the dead process (bounded by QUEUE_LOCK_TIMEOUT_S per lock) and starts a new process
UPLOAD_RESTART_LOCK_TIMEOUT_S = 60.0

# Fingerprints of local files, keyed by the path, size and modification time of the file
_FINGERPRINT_CACHE = {}


def existsRemoteDirectory(sftp,path):
    """ Check if a directory exists on the remote server.

    Arguments:
        sftp: [paramiko.SFTPClient object] Connection handle.
        path: [str] Path to the directory to be checked.

    Returns:
        [bool] True if the directory exists, False otherwise.
    """

    try:
        # Get files in directory above target
        listing = sftp.listdir(os.path.dirname(path))

        # Is the required directory name in the filelist
        if os.path.basename(path) in listing:

            # Is the required directory name actually a directory
            sftp_return = str(sftp.stat(path))

            if sftp_return[0] == 'd':
                return True
            else:
                log.error("{} must be a directory, but was not.".format(path))
                log.error("stat returns {}".format(sftp_return))
                return False
        else:
            return False
        
    except Exception:
        log.error("Failure whilst checking that directory {} exists".format(path))
        return False

def createRemoteDirectory(sftp, path):
    """ Recursively create a directory tree on the remote server.
    
    Arguments:
        sftp: [paramiko.SFTPClient object] Connection handle.
        path: [str] Path to the directory to be created.

    Return:
        [bool] True if successful, False otherwise.
    """

    # Check if the path is absolute
    is_abspath = False
    if path.startswith('/') or path.startswith('\\'):
        is_abspath = True

    try:
        # Split the path into segments
        folders = []
        while path not in ('', '/', '\\'):
            path, folder = os.path.split(path)
            if folder:
                folders.append(folder)
        
        # Reverse the list to create from top to bottom
        folders.reverse()

        # Recursively create directory tree
        path = ''
        for i, folder in enumerate(folders):

            # Join the path (if it's the first folder, don't add a slash in front to avoid make it absolute)
            if (i == 0) and (not is_abspath):
                path = folder
            else:
                path = path + '/' + folder

            # Check if the directory exists
            try:
                sftp.stat(path)
                log.debug("Directory '{}' already exists.".format(path))

            except FileNotFoundError:

                sftp.mkdir(path)
                log.debug("Directory '{}' created.".format(path))
            
            except Exception as e:
                log.error("Unable to stat directory '{}': {}".format(path, e))
                return False
        
        return True
    

    except Exception as e:

        # Log the exception (assuming a logging setup is in place)
        log.error("Unable to create directory '{0}': {1}".format(path, e))
        return False


def getSSHClient(hostname,
                 port=22,
                 username=None,
                 key_filename=None,
                 timeout=300,
                 banner_timeout=300,
                 auth_timeout=300,
                 keepalive_interval=30,
                 hard_timeout=600,
                 error_info=None):
    """
    Establishes an SSH connection and returns an SSH client.
    Handles key-based authentication first, then falls back to the SSH agent.
    Returns an SSH client or None.

    The hard_timeout parameter provides a backstop timeout that wraps the entire
    connection attempt, in case paramiko's internal timeouts don't trigger properly
    (e.g., due to network edge cases or half-open connections).

    If error_info (a dict) is passed and SSH authentication is rejected, error_info['auth_failed']
    is set to True.
    """
    log.debug("Paramiko version: {}".format(paramiko.__version__))
    log.debug("Establishing SSH connection to: {}:{}...".format(hostname, port))

    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    key_auth_failed = False

    def doConnectWithKey():
        """Inner function to attempt SSH connection with key file."""
        ssh.connect(
            hostname,
            port=port,
            username=username,
            key_filename=key_filename,
            timeout=timeout,
            banner_timeout=banner_timeout,
            auth_timeout=auth_timeout,
            look_for_keys=False,
            allow_agent=False  # Avoid potential hangs from broken SSH agent (paramiko #2147)
        )
        return True

    # Try key_filename first if provided
    if key_filename:
        # Use hard timeout wrapper around ssh.connect()
        success, result, exception = runWithTimeout(doConnectWithKey, timeout=hard_timeout,
                                                     on_late_completion=lambda c=ssh: c.close())

        if not success:
            log.error("SSH connection timed out after {} seconds (hard timeout)".format(hard_timeout))
            try:
                ssh.close()
            except Exception:
                pass
            return None

        if exception is not None:
            # Handle specific exceptions (check AuthenticationException before its parent SSHException)
            if isinstance(exception, paramiko.AuthenticationException):
                key_auth_failed = True
                log.warning("Server rejected our key - it may not be authorized")
            elif isinstance(exception, paramiko.SSHException):
                log.warning("SSH error with provided key: {}".format(str(exception)))
            elif isinstance(exception, ValueError):
                log.warning("Key validation error.")
            elif isinstance(exception, IOError):
                log.warning("IO error with key file: {}".format(str(exception)))
            else:
                log.warning("Unexpected error with key file: {}".format(str(exception)))

            # Close the client before attempting agent auth to ensure clean state
            try:
                ssh.close()
            except Exception as e:
                # Log cleanup failures at debug level; do not interrupt fallback auth.
                log.debug("Error while closing SSH client after key auth failure: %s", e)
        else:
            # Connection successful
            log.debug("SSHClient connected successfully (key file).")

            transport = ssh.get_transport()
            if transport and keepalive_interval > 0:
                transport.set_keepalive(keepalive_interval)
                log.debug("Keepalive set to {} seconds".format(keepalive_interval))

            return ssh

    # Try agent-based authentication if key auth fails or was not attempted
    # Create a fresh SSHClient to ensure clean state
    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())

    def doConnectWithAgent():
        """Inner function to attempt SSH connection with agent fallback."""
        ssh.connect(
            hostname,
            port=port,
            username=username,
            look_for_keys=True,
            timeout=timeout,
            banner_timeout=banner_timeout,
            auth_timeout=auth_timeout
        )
        return True

    # Use hard timeout wrapper around ssh.connect()
    success, result, exception = runWithTimeout(doConnectWithAgent, timeout=hard_timeout,
                                                 on_late_completion=lambda c=ssh: c.close())

    if not success:
        log.error("SSH connection timed out after {} seconds (hard timeout)".format(hard_timeout))
        try:
            ssh.close()
        except Exception as e:
            log.debug("Failed to close SSH client after timeout: %s", e)
        return None

    if exception is not None:
        if isinstance(exception, paramiko.AuthenticationException):
            log.warning("Agent authentication failed. No valid authorized keys found.")
            if error_info is not None:
                error_info['auth_failed'] = True
        else:
            log.warning("SSH connection failed during agent fallback: {}".format(str(exception)))
            if key_auth_failed and (error_info is not None):
                error_info['auth_failed'] = True
        return None

    log.debug("SSHClient connected via agent fallback.")

    transport = ssh.get_transport()
    if transport and keepalive_interval > 0:
        transport.set_keepalive(keepalive_interval)
        log.debug("Keepalive set to {} seconds".format(keepalive_interval))

    return ssh

def getSFTPClient(ssh, sftp_timeout=300):
    """
    Opens an SFTP session from an established SSH client.
    If SFTP fails or times out, logs the error and returns None.

    Arguments:
        ssh: [paramiko.SSHClient] An established SSH client.
        sftp_timeout: [int] Maximum time in seconds to wait for SFTP session to open.
            Default is 300 seconds (5 minutes) to accommodate slow connections.
    """
    if ssh is None:
        log.error("Cannot open SFTP session: SSH client is None.")
        return None

    log.debug("Attempting to open SFTP connection...")

    # Use hard timeout wrapper around open_sftp() to prevent indefinite hangs
    success, sftp, exception = runWithTimeout(ssh.open_sftp, timeout=sftp_timeout,
                                              on_late_completion=lambda c=ssh: c.close())

    if not success:
        log.error("SFTP connection timed out after {} seconds".format(sftp_timeout))
        return None

    if exception is not None:
        log.error("Failed to open SFTP connection: {}".format(exception))
        return None

    log.debug("SFTP connection established.")
    return sftp


def getSSHAndSFTP(hostname, sftp_timeout=300, **kwargs):
    """
    Wrapper function that returns both SSH and SFTP clients.
    If SSH fails, SFTP is not attempted.

    Arguments:
        hostname: [str] Server name or IP address.
        sftp_timeout: [int] Maximum time in seconds to wait for SFTP session to open.
        **kwargs: Additional arguments passed to getSSHClient.
    """
    ssh = getSSHClient(hostname, **kwargs)
    sftp = getSFTPClient(ssh, sftp_timeout=sftp_timeout) if ssh else None
    return ssh, sftp


def fileFingerprint(file_path):
    """ Compute an identifier of the content of a file: the first 16 hex digits of its SHA-256 hash. It is
        cached by the path, size and modification time of the file, so it is computed only once per version
        of the file, however many times its upload is tried.

    Arguments:
        file_path: [str] Path to the file.

    Return:
        [str] The first 16 hex digits of the SHA-256 hash of the file.
    """

    # Identify the version of the file by its path, size and modification time
    file_stat = os.stat(file_path)
    cache_key = (os.path.abspath(file_path), file_stat.st_size, file_stat.st_mtime_ns)

    if cache_key not in _FINGERPRINT_CACHE:

        # Keep the cache small, the upload manager runs for weeks
        if len(_FINGERPRINT_CACHE) > 100:
            _FINGERPRINT_CACHE.clear()

        # Hash the file in blocks of 1 MiB
        sha = hashlib.sha256()
        with open(file_path, 'rb') as f:
            for block in iter(lambda: f.read(1024*1024), b''):
                sha.update(block)

        _FINGERPRINT_CACHE[cache_key] = sha.hexdigest()[:16]

    return _FINGERPRINT_CACHE[cache_key]


def partialUploadName(file_name, file_path):
    """ Name under which a file is uploaded until it is complete: the file name, the fingerprint of its
        content and the partial upload suffix. An archive rebuilt under the same name gets another partial
        name, so an upload is never resumed onto the bytes of a different file.

    Arguments:
        file_name: [str] Name of the file on the server.
        file_path: [str] Path to the local file.

    Return:
        [str] Name of the partial upload.
    """

    return "{:s}.{:s}{:s}".format(file_name, fileFingerprint(file_path), PARTIAL_UPLOAD_SUFFIX)


def remoteMatchesLocal(sftp, remote_file, local_file, end_offset):
    """ Check that the UPLOAD_RESUME_CHECK_SIZE bytes before the given offset are the same in a remote file
        and in the local file.

    Arguments:
        sftp: [paramiko.SFTPClient object] Connection handle.
        remote_file: [str] Path to the remote file.
        local_file: [str] Path to the local file.
        end_offset: [int] Offset at which the compared bytes end.

    Return:
        [bool] True if the bytes are the same, False otherwise.
    """

    check_size = min(UPLOAD_RESUME_CHECK_SIZE, end_offset)

    # Read the bytes from the server
    with sftp.open(remote_file, 'rb') as remote_handle:
        remote_handle.seek(end_offset - check_size)
        remote_bytes = remote_handle.read(check_size)

    # Read the same bytes from the local file
    with open(local_file, 'rb') as f:
        f.seek(end_offset - check_size)
        local_bytes = f.read(check_size)

    return remote_bytes == local_bytes


def findPartialUpload(sftp, local_file, dir_remote):
    """ Find the partial upload of a file on the server and the point from which its upload can resume.

        The partial upload carries a fingerprint of the file content in its name (see partialUploadName). Its
        last UPLOAD_RESUME_BACK_OFF bytes are not trusted, because the last writes before an interruption may
        not have reached the disk of the server intact, so the upload resumes that many bytes before its end.
        The UPLOAD_RESUME_CHECK_SIZE bytes before the resume point are compared with the local file, and if
        they differ, or if the partial upload is larger than the file, the upload starts from the beginning.

        Partial uploads of other versions of the file, and partial uploads in the remote directory which have
        not been written to in PARTIAL_UPLOAD_MAX_AGE_DAYS days, are removed.

    Arguments:
        sftp: [paramiko.SFTPClient object] Connection handle.
        local_file: [str] Path to the local file.
        dir_remote: [str] Remote directory where the file is uploaded.

    Return:
        (remote_part_file, resume_offset): [tuple]
            - remote_part_file: [str] Path of the partial upload on the server.
            - resume_offset: [int] Byte from which the upload resumes, 0 if it starts from the beginning.
    """

    # Name of the partial upload of this version of the file
    file_name = os.path.basename(local_file)
    local_file_size = os.path.getsize(local_file)
    part_name = partialUploadName(file_name, local_file)
    remote_part_file = dir_remote + '/' + part_name

    # Find the partial upload of this file, and remove the partial uploads of other versions of it and old
    #   ones (e.g. of files which were deleted on the station before their upload completed)
    part_size = None
    for attr in sftp.listdir_attr(dir_remote):

        if not attr.filename.endswith(PARTIAL_UPLOAD_SUFFIX):
            continue

        if attr.filename == part_name:
            part_size = attr.st_size
            continue

        is_other_version = attr.filename.startswith(file_name + '.')
        is_old = (attr.st_mtime is not None) \
            and ((time.time() - attr.st_mtime) > PARTIAL_UPLOAD_MAX_AGE_DAYS*24*3600)

        if is_other_version or is_old:

            log.info("Removing the partial upload {:s}".format(attr.filename))

            try:
                sftp.remove(dir_remote + '/' + attr.filename)

            except IOError as e:
                log.warning("Could not remove the partial upload {:s}: {}".format(attr.filename, e))


    # Without a partial upload of this file, or with one larger than the file, start from the beginning
    if (part_size is None) or (part_size > local_file_size):
        return remote_part_file, 0

    # Cut back the end of the partial upload, which may not have been written intact
    resume_offset = max(part_size - UPLOAD_RESUME_BACK_OFF, 0)

    # Check that the partial upload holds this file before the resume point
    if (resume_offset > 0) and not remoteMatchesLocal(sftp, remote_part_file, local_file, resume_offset):
        log.info("The partial upload {:s} differs from the local file, starting from the beginning".format(
            part_name))
        return remote_part_file, 0

    return remote_part_file, resume_offset


def confirmRemoteWrites(sftp, remote_handle):
    """ Wait for the server to confirm all pipelined writes to a file, and raise the first failed write.
        paramiko checks these replies in batches while writing and drops the replies still pending when the
        file is closed, so a failed write near the end of the file would otherwise go unnoticed.

    Arguments:
        sftp: [paramiko.SFTPClient object] Connection handle.
        remote_handle: [paramiko.SFTPFile object] Remote file open for pipelined writing.
    """

    # The pending writes are not in paramiko's public interface, skip the check if this changes
    pending = getattr(remote_handle, '_reqs', None)
    if pending is None:
        return

    # Read the reply to every pending write, a failed write raises an IOError
    while pending:
        reply_type, _ = sftp._read_response(pending.popleft())

        if reply_type != CMD_STATUS:
            raise IOError("Unexpected reply of the server to a write")


def syncRemoteFile(sftp, remote_handle):
    """ Ask the server to write a file to its disk (the fsync@openssh.com extension), so an upload which is
        renamed afterwards survives a crash of the server. Servers which do not offer the extension, or refuse
        it, are skipped. A sync which fails on the server raises an IOError, so the upload is kept for the
        next try instead of being renamed.

    Arguments:
        sftp: [paramiko.SFTPClient object] Connection handle.
        remote_handle: [paramiko.SFTPFile object] Open remote file.

    Return:
        [bool] True if the server confirmed the sync, False if it does not offer it.
    """

    # paramiko has no public call for this extension
    try:
        sftp._request(CMD_EXTENDED, 'fsync@openssh.com', remote_handle.handle)
        return True

    except IOError as e:

        # paramiko reports a refused request as EACCES, and an unknown one only by the text of the reply of
        #   the server ("Operation unsupported"). Any other error is a failed sync (e.g. a disk error)
        if (e.errno == errno.EACCES) or ('unsupported' in str(e).lower()):
            return False

        raise


def writePartialUpload(sftp, local_file, remote_part_file, resume_offset, callback=None):
    """ Write a file to its partial upload on the server, from the given offset to the end of the file.

    Arguments:
        sftp: [paramiko.SFTPClient object] Connection handle.
        local_file: [str] Path to the local file.
        remote_part_file: [str] Path of the partial upload on the server.
        resume_offset: [int] Byte from which to write, 0 to start a new partial upload.

    Keyword arguments:
        callback: [function] Called after every write with the number of bytes of the file on the server, the
            size of the file and the number of bytes written in this upload. None by default.
    """

    local_file_size = os.path.getsize(local_file)

    # Open the partial upload: keep its first resume_offset bytes, or create it empty
    remote_mode = 'r+b' if (resume_offset > 0) else 'wb'
    with open(local_file, 'rb') as f, sftp.open(remote_part_file, remote_mode) as remote_handle:

        # Cut off the end of the partial upload, which is written again
        if resume_offset > 0:
            remote_handle.truncate(resume_offset)

        f.seek(resume_offset)
        remote_handle.seek(resume_offset)

        # Send the writes without waiting for the reply to each, as paramiko's put() does
        remote_handle.set_pipelined(True)

        # Write the rest of the file in chunks
        bytes_sent = 0
        while True:

            data = f.read(UPLOAD_CHUNK_SIZE)
            if not data:
                break

            remote_handle.write(data)
            bytes_sent += len(data)

            if callback is not None:
                callback(resume_offset + bytes_sent, local_file_size, bytes_sent)

        # Make sure that every write succeeded and is on the disk of the server before the file is renamed
        confirmRemoteWrites(sftp, remote_handle)
        syncRemoteFile(sftp, remote_handle)


# Define a class to track progress and share values between the callback and the main thread
class ProgressTracker(object):
    def __init__(self, total_bytes):
        self.total_bytes = total_bytes
        self.uploaded_bytes = 0
        self.last_percent = 0
        self.start_time = time.time()

        # Bytes written in this upload, without the part of a resumed upload which was already on the server
        self.sent_bytes = 0


def uploadSFTP(hostname, username, dir_local, dir_remote, file_list, port=22,
               rsa_private_key=os.path.expanduser('~/.ssh/id_rsa'),
               allow_dir_creation=False,
               connect_timeout=300,
               banner_timeout=300,
               auth_timeout=300,
               keepalive_interval=30,
               resume_offsets=None,
               error_info=None,
               progress_callback=None):
    """ Upload the given list of files using SFTP with progress reporting.
        The upload only supports uploading files from one local directory to one remote directory.
        The files are uploaded only if they do not already exist on the server, or if they are of
        different size than the local files.

        Each file is written under a temporary name and given its final name only once it is complete, so
        the server never takes a file which is still being written. An interrupted upload is resumed by the
        next upload of the same file (see findPartialUpload).

        The RSA private key is used for authentication. If the key is not found, the function will try to
        use the keys from the SSH agent (if available). Passphrase-protected keys are not supported.

    Arguments:
        hostname: [str] Server name or IP address.
        username: [str] Username used for connecting to the server.
        dir_local: [str] Path to the local directory where the local files are located.
        dir_remote: [str] Path on the server where the files will be stored. It can be relative to the user's
            home directory, or an absolute path.
        file_list: [list or strings] A list of files to be uploaded to the server. These should only be
            file names, not full paths. The full path is constructed from the dir_local (on the local 
            machine) and the dir_remote (on the server).

    Keyword arguments:
        port: [int] SSH port. 22 by default.
        rsa_private_key: [str] Path to the SSH private key. ~/.ssh/id_rsa by default.
        allow_dir_creation: [bool] Create a remote directory if it doesn't exist. False by default.
        resume_offsets: [dict] If given, the byte from which the upload of each file started (0 for an
            upload from the beginning) is stored in it, keyed by the entry in file_list. It is stored before
            the file is written, so it is also there if the upload fails. None by default.
        progress_callback: [function] Called with the number of bytes of the file on the server after every
            write, e.g. to show that a long upload makes progress. None by default.

    Return:
        [bool] True if upload successful, false otherwise.
    """

    # If the file list is empty, don't do anything
    if not file_list:
        log.info('No files to upload!')
        return True

    # Connect and use paramiko SFTP to negotiate SSH2 across the connection
    # The whole thing is in a try block because if an error occurs, the connection will be closed at the end

    ssh = None
    sftp = None

    try:
        # Connect with timeouts
        ssh_kwargs = dict(
            port=port,
            username=username,
            key_filename=rsa_private_key,
            timeout=connect_timeout,
            banner_timeout=banner_timeout,
            auth_timeout=auth_timeout,
            keepalive_interval=keepalive_interval
        )
        if error_info is not None:
            ssh_kwargs['error_info'] = error_info

        ssh, sftp = getSSHAndSFTP(hostname, **ssh_kwargs)

        if ssh is None or sftp is None:
            log.error("Unable to establish SSH/SFTP connection to {}:{}".format(hostname, port))
            return False

        # Optionally ensure remote directory exists
        if allow_dir_creation:
            log.debug("Checking/creating remote dir '{}'".format(dir_remote))
            if not existsRemoteDirectory(sftp, dir_remote):
                createRemoteDirectory(sftp, dir_remote)

        # Verify remote dir
        try:
            sftp.stat(dir_remote)
        except Exception as e:
            log.error("Remote directory '{}' does not exist or is not accessible: {}".format(dir_remote, e))
            return False

        # Go through all files
        for fname in file_list:

            # Path to the local file
            local_file = os.path.join(dir_local, fname)

            # Get the size of the local file
            local_file_size = os.lstat(local_file).st_size

            # Path to the remote file
            remote_file = dir_remote + '/' + os.path.basename(fname)

            # Check if the remote file already exists and skip it if it has the same size as the local file
            try:
                remote_info = sftp.lstat(remote_file)
                
                # If the remote and the local file are of the same size, skip it
                if local_file_size == remote_info.st_size:
                    log.debug("The file '{}' already exists on the server and is the same size. Skipping.".format(remote_file))
                    continue
            
            except IOError as e:
                # Means remote file doesn't exist yet, so proceed
                pass
            
            # Initialize the progress tracker
            tracker = ProgressTracker(local_file_size)

            update_interval = 1  # Update progress every 1% for large files or 5% for small files
            if tracker.total_bytes > 100*1024*1024:  # For files over 100MB, update more frequently
                update_interval = 0.5

            # Define a callback function for progress reporting
            def progressCallback(bytes_transferred, _, bytes_sent):
                """ Callback function to report upload progress. 
                    It updates the tracker and prints the progress to the console.
                """

                tracker.uploaded_bytes = bytes_transferred
                tracker.sent_bytes = bytes_sent

                # Report the progress to the caller
                if progress_callback is not None:
                    progress_callback(bytes_transferred)
                
                # Calculate percentage
                if tracker.total_bytes > 0:
                    percent_complete = round(100.0*tracker.uploaded_bytes/tracker.total_bytes, 1)
                    
                    # Only update when the percentage changes by at least update_interval
                    # Also prevent duplicate 100% messages
                    if (percent_complete >= tracker.last_percent + update_interval and tracker.last_percent < 100.0) \
                        or (percent_complete == 100.0 and tracker.last_percent != 100.0):
                        
                        elapsed_time = time.time() - tracker.start_time
                        
                        # Calculate transfer speed
                        if elapsed_time > 0:
                            # Only count the bytes written in this upload, not the part of a resumed
                            #   upload which was already on the server
                            transfer_rate = tracker.sent_bytes/elapsed_time/1024  # KB/s
                            
                            # Format as MB/s if over 1024 KB/s
                            if transfer_rate > 1024:
                                transfer_rate_str = "{:.2f} MB/s".format(transfer_rate/1024)
                            else:
                                transfer_rate_str = "{:.2f} KB/s".format(transfer_rate)
                            
                            # Estimate time remaining
                            if percent_complete > 0 and percent_complete < 100.0:
                                time_remaining = (tracker.total_bytes - tracker.uploaded_bytes)/(1024*transfer_rate)
                                # Format time remaining
                                if time_remaining > 60:
                                    time_str = "{:.1f} min remaining".format(time_remaining/60)
                                else:
                                    time_str = "{:.0f} sec remaining".format(time_remaining)
                                
                                print('[{:.1f}%] Uploading: {} ({}/{}) @ {} - {}'.format(
                                    percent_complete,
                                    os.path.basename(local_file),
                                    formatSize(tracker.uploaded_bytes),
                                    formatSize(tracker.total_bytes),
                                    transfer_rate_str,
                                    time_str,
                                    end=''
                                ))
                            else:
                                # At 100%, show "complete" instead of remaining time
                                if percent_complete == 100.0:
                                    print('[100.0%] Upload complete: {} ({}/{}) @ {}'.format(
                                        os.path.basename(local_file),
                                        formatSize(tracker.uploaded_bytes),
                                        formatSize(tracker.total_bytes),
                                        transfer_rate_str
                                    ))
                                else:
                                    print('[{:.1f}%] Uploading: {} ({}/{}) @ {}'.format(
                                        percent_complete,
                                        os.path.basename(local_file),
                                        formatSize(tracker.uploaded_bytes),
                                        formatSize(tracker.total_bytes),
                                        transfer_rate_str,
                                        end=''
                                    ))
                        
                        else:
                            print('[{:.1f}%] Uploading: {} ({}/{})'.format(
                                percent_complete,
                                os.path.basename(local_file),
                                formatSize(tracker.uploaded_bytes),
                                formatSize(tracker.total_bytes), 
                                end=''
                            ))
                        
                        tracker.last_percent = percent_complete
            
            # Upload the file under a temporary name and give it its final name only once complete. The
            #   server picks up uploads by name and can take a file that is still being written over a slow
            #   link (it ignores the .part name). Find an earlier interrupted upload of the file to resume
            temp_remote_file, resume_offset = findPartialUpload(sftp, local_file, dir_remote)

            # Report where the upload starts before writing, so the caller knows it also if the upload fails
            if resume_offsets is not None:
                resume_offsets[fname] = resume_offset

            # Upload the file to the server if it isn't already there
            if resume_offset > 0:
                log.info('Resuming upload of ' + local_file + ' at {} of {} to '.format(
                    formatSize(resume_offset), formatSize(local_file_size)) + remote_file)
            else:
                log.info('Starting upload of ' \
                         + local_file + ' ({}) to '.format(formatSize(local_file_size)) + remote_file)

            writePartialUpload(sftp, local_file, temp_remote_file, resume_offset, callback=progressCallback)
            log.debug("Upload completed, verifying...")

            # Check that the size of the remote file is correct, indicating a successful upload
            remote_info = sftp.lstat(temp_remote_file)

            # If the sizes differ, keep the partial upload, the next try resumes it
            if local_file_size != remote_info.st_size:
                log.error('File verification failed: local size {} != remote size {}'.format(
                    formatSize(local_file_size), formatSize(remote_info.st_size)))
                return False

            log.debug("File upload verified: {:s}".format(remote_file))

            # posix_rename replaces a file of the same name, which a plain SFTP rename refuses. On a server
            #   without it, remove the old file first
            try:
                sftp.posix_rename(temp_remote_file, remote_file)

            except IOError:
                try:
                    sftp.remove(remote_file)
                except IOError:
                    pass

                sftp.rename(temp_remote_file, remote_file)

        return True

    except Exception as e:
        log.error("Exception during SFTP upload: {}".format(e), exc_info=True)
        return False

    finally:
        # Close SFTP and SSH if open
        if sftp is not None:
            log.debug("Closing SFTP channel")
            sftp.close()
        if ssh is not None:
            log.debug("Closing SSH client connection")
            ssh.close()

# Helper function to format file sizes in human-readable format
def formatSize(size_bytes):
    """Format a size in bytes into a human-readable string"""
    if size_bytes < 1024:
        return "{} B".format(size_bytes)
    elif size_bytes < 1024*1024:
        return "{:.2f} KB".format(size_bytes/1024)
    elif size_bytes < 1024*1024*1024:
        return "{:.2f} MB".format(size_bytes/(1024*1024))
    else:
        return "{:.2f} GB".format(size_bytes/(1024*1024*1024))


def queueFilePaths(config):
    """ Paths of the files which keep the upload queues on the disk.

    Arguments:
        config: [Config] Configuration.

    Return:
        (queue, urgent, urgent_fallback): [tuple] The regular queue, the urgent queue (with the urgent files being
            uploaded), and the regular queue used instead of the first one when regular uploads are disabled.
    """

    base_queue_path = os.path.join(config.data_dir, getattr(config, 'upload_queue_file', 'FILES_TO_UPLOAD.inf'))

    return base_queue_path, base_queue_path + '.urgent', base_queue_path + '.urgent_fallback'


def queuedFiles(config):
    """ Files still waiting to be uploaded, read from the queue files on the disk. A file stays in them until it
        is uploaded: an urgent file which fails to upload is written into the regular queue before it leaves the
        urgent one, and the regular queue file is rewritten only after a successful upload. The files are
        therefore known even when the upload manager is not running or was restarted.

    Arguments:
        config: [Config] Configuration.

    Return:
        [set] Absolute paths of the queued files.

    Raises:
        OSError, ValueError: A queue file exists but cannot be read.
    """

    files = set()

    for path in queueFilePaths(config):

        # A missing queue file holds no files (the urgent queue file is removed when it is empty)
        try:
            with open(path) as f:
                lines = f.read().splitlines()

        except FileNotFoundError:
            continue

        # The queued paths, in the same form as the paths they are compared with
        for file_name in lines:
            if file_name:
                files.add(os.path.abspath(os.path.expanduser(file_name)))

    return files


class UploadManager(multiprocessing.Process):
    def __init__(self, config):
        """ Uploads all processed data which has not yet been uploaded to the server. The files will be tried 
            to be uploaded every 15 minutes, until successful. 
        
        """


        super(UploadManager, self).__init__()

        self.config = config

        # These will be defined in .run()
        self._mgr = Manager()
        self.file_queue      = self._mgr.Queue()

        # The file queue lock is BOUNDED for the same reason as the urgent queue lock below: the upload process
        #   takes it for up to 1 s at the end of every upload run (the last queue read), and if it is killed
        #   then, a Manager lock stays taken and addFiles() and addUrgentFiles() in the parent block forever
        self.file_queue_lock = BoundedLock('upload file_queue', timeout=QUEUE_LOCK_TIMEOUT_S)

        # Separate queue for time-critical uploads (e.g. frame requests) that bypass upload_delay.
        #   urgent_in_flight tracks items currently drained by uploadUrgentData() so concurrent
        #   addUrgentFiles() writes never drop in-flight files from the crash-recovery file.
        self.urgent_queue      = self._mgr.Queue()
        self.urgent_in_flight  = self._mgr.list()

        # The urgent queue lock is BOUNDED: it is taken by the parent (frame requests) and by this process,
        #   which stop() can terminate() and the OOM killer can SIGKILL while it holds the lock. A Manager
        #   lock is never released when its holder dies, so every later addUrgentFiles() blocked forever, and
        #   the frame request worker with it. The lock is held only while the queue is drained and the small
        #   .urgent file is rewritten (never during an upload), so a wait of QUEUE_LOCK_TIMEOUT_S means
        #   that its holder is gone
        self.urgent_queue_lock = BoundedLock('upload urgent_queue', timeout=QUEUE_LOCK_TIMEOUT_S)

        # Construct the path to the queue backup file. When normal archive uploads are disabled
        #   (upload_enabled: false, UploadManager running only for frame requests), isolate the
        #   fallback queue file so stale _metadata/_imgdata entries in FILES_TO_UPLOAD.inf are never
        #   picked up and uploaded.
        base_queue_path, self.urgent_queue_file_path, self.urgent_fallback_queue_file_path = \
            queueFilePaths(self.config)
        if getattr(self.config, 'upload_enabled', True):
            self.upload_queue_file_path = base_queue_path
        else:
            self.upload_queue_file_path = self.urgent_fallback_queue_file_path

        # Lock-free flag: stop() escalates to terminate(), which must not be able to
        # orphan an Event lock (see AtomicFlag)
        self.exit = AtomicFlag()

        # Lock-free flag polled in run() so urgent uploads are picked up within ~1 s
        self.urgent_pending = AtomicFlag()

        # Same hazard class as `exit`: this is a set/poll bool written by the
        # child (which stop() can terminate() and the OOM killer can SIGKILL)
        # and polled by the main process to gate the pre-reboot wait - a kill
        # mid-assignment on a locked Value orphans the semaphore and the
        # reboot poll blocks forever (review finding)
        self.upload_in_progress = AtomicFlag()

        # These timing variables must be shared between processes using multiprocessing.Value() because
        # 
        # - When upload_manager.start() is called, it creates a NEW process with its own memory space
        # - The parent process (StartCapture) and child process (UploadManager) have separate instances
        # - Parent calls addFiles() and delayNextUpload() to control timing
        # - Child runs the upload loop and checks these timing variables
        # - Without shared memory, parent's timing changes are invisible to child process
        # - This caused upload delays to be ignored and coordination issues during shutdown
        #
        # Using multiprocessing.Value() creates shared memory that both processes can access
        # Value format: 'd' = double precision float (for timestamp storage)
        # Convention: 0.0 = None/not set, >0.0 = unix timestamp
        
        # Time when the upload was run last. The locks are BOUNDED: they are
        # acquired by both processes and the child can die by terminate()/OOM
        # kill while holding one - a plain Lock then wedges the survivor
        # forever (review finding); a stale timestamp read is harmless
        self.last_runtime = multiprocessing.Value('d', 0.0, lock=False)
        self.last_runtime_lock = BoundedLock('upload last_runtime')

        # Time when the next upload should be run (used for delaying the upload)
        self.next_runtime = multiprocessing.Value('d', 0.0, lock=False)
        self.next_runtime_lock = BoundedLock('upload next_runtime')

        # Cool-off state for urgent uploads (and SSH auth rejections): while time.time() < urgent_cooldown_until,
        #   urgent uploads fall back to the normal queue instead of opening new SSH connections
        self.urgent_cooldown_until = multiprocessing.Value('d', 0.0, lock=False)
        self.urgent_backoff_s = multiprocessing.Value('d', 0.0, lock=False)
        self.urgent_cooldown_lock = BoundedLock('upload urgent_cooldown')

        # Time window of the regular uploads. Without the regular uploads there are only urgent files, which do not
        #   wait for it
        if getattr(self.config, 'upload_enabled', True):
            self.upload_window = UploadWindow(getattr(self.config, 'upload_window', ''),
                getattr(self.config, 'upload_window_timezone', 'local'))
        else:
            self.upload_window = UploadWindow()

        # Urgent files which failed to upload and are now in the regular queue, they still do not wait for the window.
        #   Used only in the upload process, and kept in a file so that they are known after a restart too
        self.urgent_fallback_files = set()
        self.no_window_file_path = base_queue_path + '.no_window'

        # State of the window at the last check (None before the first one), and the files left when it closed last
        self.window_was_open = None
        self.files_left_at_close = set()

        # Grab the logging queue on the parent side so the child can re-attach logging
        # under the 'forkserver'/'spawn' start methods (handlers are not inherited there)
        self.logging_queue = getLoggingQueue()

        # PID of the logical parent, recorded here because __init__ runs in the parent. The upload manager
        #   stops when the parent is gone (see run())
        self.parent_pid = os.getpid()


    def __getstate__(self):
        """ Return a picklable representation of the manager.

        Required under the 'forkserver'/'spawn' start methods (the default on Linux from
        Python 3.14), where .start() pickles self and sends it to the child. The SyncManager
        instance (self._mgr) is not picklable and is not needed in the child - the parent
        keeps it alive, and the Queue/list proxies it created (self.file_queue,
        self.urgent_queue, self.urgent_in_flight) are picklable and reconnect on the child side.
        The bounded queue locks go to the child when it starts, like the other multiprocessing
        primitives. Under 'fork' no pickling occurs, so this is never called and behavior is
        unchanged.
        """
        state = self.__dict__.copy()
        state['_mgr'] = None
        return state



    def start(self):
        """ Starts the upload manager. """

        super(UploadManager, self).start()



    def stop(self, timeout=5*60):
        """ Stops the upload manager.
        
        Keyword arguments:
            timeout: [int] Maximum time to wait for the upload manager to stop, in seconds. Default is 60 seconds.
        """

        self.exit.set()
        self.join(timeout)
        if not self.is_alive():
            log.info("UploadManager stopped successfully.")
            self._shutdownManager()
            return

        log.warning("UploadManager did not stop within the timeout period of {} seconds.".format(timeout))
        self.terminate()

        short_wait = 5
        self.join(short_wait)
        if self.is_alive():
            log.error(
                "UploadManager still alive after terminate() & %d more seconds. "
                "It may be stuck in a non-interruptible blocking call, sending SIGKILL.",
                short_wait
            )

            # Kill the process which did not react to the terminate
            self.kill()

        else:
            log.info("UploadManager terminated (after forced terminate).")

        # Reap the zombie (returns at once if it is already dead). Bounded: a process stuck in uninterruptible
        #   I/O (an NFS share, a wedged USB disk) survives even SIGKILL, and an unbounded join would wedge the
        #   shutdown of StartCapture on it, so the process is left behind instead
        self.join(short_wait)
        if self.is_alive():
            log.warning("UploadManager survived SIGKILL (stuck in uninterruptible I/O?), leaving it without "
                "joining")

        self._shutdownManager()


    def _shutdownManager(self):
        """ Shut down the Manager server process (parent side) so its semaphores are released
            at shutdown instead of being reclaimed by the resource_tracker (which warns under
            the 'forkserver'/'spawn' start methods). A no-op in child processes, where _mgr is
            None (see __getstate__). Safe to call more than once.
        """
        mgr = getattr(self, '_mgr', None)
        if mgr is not None:
            try:
                mgr.shutdown()
            except Exception:
                pass
            self._mgr = None



    def _enqueueNormal(self, file_list, wake=True):
        """ Add files to the regular upload queue without duplicating existing entries.

        Keyword arguments:
            wake: [bool] If True (default), reset last_runtime so run() uploads on the next tick. Pass False
                when falling back from a failed/cooling-off urgent upload so we do not immediately retry.
        """

        # Load the existing items in the queue (can't be under lock, as it would block the queue)
        existing_items = set(self.getFileList())

        # Add new files to the queue
        with self.file_queue_lock:

            new_files = [f for f in file_list if f not in existing_items]

            for file_name in new_files:
                self.file_queue.put(file_name)

        time.sleep(0.1)

        # Save only if new files were added. The new files are named explicitly, so they are saved even if the
        #   queue snapshot misses them (a snapshot taken without the bounded lock, after its holder died, can
        #   run while another thread has the queue drained)
        if new_files:

            self.saveQueue(overwrite=False, extra_files=new_files)

            if wake:
                # Make sure the data gets uploaded right away
                with self.last_runtime_lock:
                    self.last_runtime.value = 0.0


    def _enqueueUrgentFallback(self, file_list):
        """ Move urgent files which could not be uploaded to the regular queue, without an immediate retry. They do not
            wait for the upload window there.

        Arguments:
            file_list: [list] Paths of the files.
        """

        # Saved before the files are in the regular queue, so they are never there without their urgent status
        self.urgent_fallback_files.update(file_list)
        self._saveUrgentFallbackFiles()

        self._enqueueNormal(file_list, wake=False)


    def _saveUrgentFallbackFiles(self):
        """ Save the names of the urgent files in the regular queue to disk. The file is removed if there are none, and it
            is not written if the uploads have no time window, as it is not needed then.
        """

        try:
            if self.urgent_fallback_files and self.upload_window.isSet():

                mkdirP(self.config.data_dir)

                # Replace the file in one step, so it is complete also if the power is lost
                tmp_path = '{:s}.{:d}.tmp'.format(self.no_window_file_path, os.getpid())
                with open(tmp_path, 'w') as f:
                    for file_name in sorted(self.urgent_fallback_files):
                        f.write(file_name + '\n')
                os.replace(tmp_path, self.no_window_file_path)

            elif os.path.exists(self.no_window_file_path):
                os.remove(self.no_window_file_path)

        # Without the file they only wait for the window after a restart
        except OSError as e:
            log.warning("Could not save the list of the urgent files in the upload queue: {}".format(e))


    def _loadUrgentFallbackFiles(self):
        """ Load the names of the urgent files in the regular queue, saved before a restart. """

        if not os.path.exists(self.no_window_file_path):
            return

        try:
            with open(self.no_window_file_path) as f:
                saved_files = set(line.rstrip('\r\n') for line in f)
        except OSError as e:
            log.warning("Could not read the list of the urgent files in the upload queue: {}".format(e))
            return

        # Files which were uploaded in the meantime are left out
        self.urgent_fallback_files.update(saved_files & set(self.getFileList()))


    def addFiles(self, file_list):
        """ Adds a list of files to be uploaded to the queue. """

        self._enqueueNormal(file_list, wake=True)


    def _snapshotUrgentLocked(self):
        """ Return a list snapshot of urgent_queue while caller holds urgent_queue_lock (or went on without
            it after the bounded wait).
        """

        items = []
        while True:
            try:
                items.append(self.urgent_queue.get_nowait())
            except Empty:
                break
            except Exception as e:
                log.error("Unexpected error while draining urgent_queue: {}".format(e), exc_info=True)
                break

        for item in items:
            self.urgent_queue.put(item)

        return items


    def _writeUrgentQueueFileLocked(self):
        """ Persist all in-flight and queued urgent files to disk while caller holds urgent_queue_lock,
            removing the file when empty.
        """

        items = []
        seen = set()
        for f in list(self.urgent_in_flight) + self._snapshotUrgentLocked():
            if f is not None and f not in seen:
                seen.add(f)
                items.append(f)

        mkdirP(self.config.data_dir)
        if not items:
            try:
                if os.path.exists(self.urgent_queue_file_path):
                    os.remove(self.urgent_queue_file_path)
            except OSError:
                pass
            return

        # The temporary file is unique to the process and thread: two writers which went on without the
        #   bounded lock must not write into one temporary file, and each os.replace() stays atomic
        tmp_path = '{:s}.{:d}.{:d}.tmp'.format(self.urgent_queue_file_path, os.getpid(), threading.get_ident())
        with open(tmp_path, 'w') as f:
            for file_name in items:
                f.write(file_name + '\n')
        os.replace(tmp_path, self.urgent_queue_file_path)


    def getUrgentFileList(self):
        """ Safely get a snapshot of all items in the urgent queue, preserving order. """

        with self.urgent_queue_lock:
            return self._snapshotUrgentLocked()


    def _migrateUrgentFallbackQueue(self):
        """ When regular uploads are enabled, migrate any pending frame-request files left in
            .urgent_fallback (from when upload_enabled was False) into the active queue file.
        """

        fallback_path = getattr(self, 'urgent_fallback_queue_file_path', None)
        if (not fallback_path) or (fallback_path == self.upload_queue_file_path) or (not os.path.exists(fallback_path)):
            return

        filenames = []
        try:
            with open(fallback_path) as f:
                for line in f:
                    file_name = line.replace('\n', '').replace('\r', '')
                    if not file_name:
                        continue
                    if not os.path.isfile(file_name):
                        log.warning("Local fallback urgent file not found: {:s}".format(file_name))
                        continue
                    filenames.append(file_name)
        except OSError as e:
            log.warning("Could not read urgent fallback upload queue file: {}".format(e))
            return

        if filenames:
            self._enqueueUrgentFallback(filenames)

        try:
            os.remove(fallback_path)
        except OSError:
            pass


    def loadUrgentQueue(self):
        """ Load any leftover urgent files saved before a restart into the urgent queue, and migrate any
            .urgent_fallback entries if regular uploads were re-enabled.
        """

        self._migrateUrgentFallbackQueue()

        if not os.path.exists(self.urgent_queue_file_path):
            return

        filenames = []
        try:
            with open(self.urgent_queue_file_path) as f:
                for line in f:
                    file_name = line.replace('\n', '').replace('\r', '')
                    if not file_name:
                        continue
                    if not os.path.isfile(file_name):
                        log.warning("Local urgent file not found: {:s}".format(file_name))
                        continue
                    filenames.append(file_name)
        except OSError as e:
            log.warning("Could not read urgent upload queue file: {}".format(e))
            return

        if filenames:
            self.addUrgentFiles(filenames)


    def addUrgentFiles(self, file_list):
        """ Queue time-critical files (e.g. frame requests) for immediate upload without touching
            last_runtime or next_runtime (so normal night archives keep their upload_delay).
        """

        if not file_list:
            return

        normal_items = set(self.getFileList())

        with self.urgent_queue_lock:
            existing = set(self._snapshotUrgentLocked()) | set(self.urgent_in_flight) | normal_items
            new_files = []
            for f in file_list:
                if f not in existing:
                    self.urgent_queue.put(f)
                    existing.add(f)
                    new_files.append(f)

            if new_files:
                self._writeUrgentQueueFileLocked()
                self.urgent_pending.set()


    def _urgentCooldownRemaining(self):
        """ Seconds remaining in the urgent upload cool-off, or 0.0 if not cooling off. """

        lock = getattr(self, 'urgent_cooldown_lock', None)
        until = getattr(self, 'urgent_cooldown_until', None)
        if lock is None or until is None:
            return 0.0

        with lock:
            return max(0.0, until.value - time.time())


    def _recordUrgentFailure(self, auth_failed=False):
        """ Enter or extend the cool-off after a failed upload, returning the cool-off duration (s). """

        lock = getattr(self, 'urgent_cooldown_lock', None)
        until = getattr(self, 'urgent_cooldown_until', None)
        backoff = getattr(self, 'urgent_backoff_s', None)
        if lock is None or until is None or backoff is None:
            return 0.0

        with lock:
            prev = backoff.value
            if auth_failed:
                if prev < URGENT_AUTH_COOLDOWN_S:
                    base = URGENT_AUTH_COOLDOWN_S
                else:
                    base = min(prev*2, URGENT_AUTH_MAX_COOLDOWN_S)
            else:
                if prev <= 0:
                    base = URGENT_COOLDOWN_S
                else:
                    base = min(prev*2, URGENT_MAX_COOLDOWN_S)

            jitter = random.uniform(0.0, URGENT_COOLDOWN_JITTER_S)
            wait = base + jitter
            backoff.value = base
            until.value = time.time() + wait
            cooldown_until = until.value

        reason = "SSH authentication rejected" if auth_failed else "upload failed"
        log.warning("Urgent uploads cooling off for {:.1f} min ({:s})".format(wait/60.0, reason))

        # On SSH auth rejection, also hold back the normal queue so it does not hammer sshd with the same key
        if auth_failed:
            next_lock = getattr(self, 'next_runtime_lock', None)
            next_val = getattr(self, 'next_runtime', None)
            if next_lock is not None and next_val is not None:
                with next_lock:
                    if next_val.value < cooldown_until:
                        next_val.value = cooldown_until

        return wait


    def _resetUrgentCooldown(self):
        """ Clear any active urgent upload cool-off after a successful upload. """

        lock = getattr(self, 'urgent_cooldown_lock', None)
        until = getattr(self, 'urgent_cooldown_until', None)
        backoff = getattr(self, 'urgent_backoff_s', None)
        if lock is None or until is None or backoff is None:
            return

        with lock:
            until.value = 0.0
            backoff.value = 0.0


    def uploadUrgentData(self, jitter_s=URGENT_JITTER_S):
        """ Upload currently queued urgent files immediately (with startup jitter and cool-off).

        Each batch gets one SFTP attempt per local directory. If the upload fails or a cool-off is active,
        the files are moved to the normal queue (without waking an immediate retry) so they go out on the
        next regular upload run and survive restarts.
        """

        if self.upload_in_progress.is_set():
            return

        self.upload_in_progress.set()

        try:
            # Drain all currently queued urgent files into urgent_in_flight while holding urgent_queue_lock,
            #   so concurrent addUrgentFiles() calls always preserve in-flight entries on disk until each
            #   batch succeeds or is persisted to the fallback queue
            with self.urgent_queue_lock:
                files = []
                while True:
                    try:
                        files.append(self.urgent_queue.get_nowait())
                    except Empty:
                        break
                self.urgent_in_flight[:] = files
                self._writeUrgentQueueFileLocked()

            if not files:
                return

            # Filter out files that no longer exist on disk
            existing_files = []
            for file_name in files:
                if os.path.isfile(file_name):
                    existing_files.append(file_name)
                else:
                    log.warning("Local urgent file not found: {:s}".format(file_name))

            if not existing_files:
                with self.urgent_queue_lock:
                    self.urgent_in_flight[:] = []
                    self._writeUrgentQueueFileLocked()
                return

            if len(existing_files) != len(files):
                with self.urgent_queue_lock:
                    self.urgent_in_flight[:] = existing_files
                    self._writeUrgentQueueFileLocked()

            # While cooling off, fall back to the normal queue without opening a new SSH connection
            remaining = self._urgentCooldownRemaining()
            if remaining > 0:
                log.info("Urgent uploads cooling off ({:.1f} min left); moving {:d} file(s) to normal queue".format(
                    remaining/60.0, len(existing_files)))
                self._enqueueUrgentFallback(existing_files)
                with self.urgent_queue_lock:
                    self.urgent_in_flight[:] = []
                    self._writeUrgentQueueFileLocked()
                return

            # Small random spread so stations finishing the same window do not connect simultaneously
            if jitter_s and jitter_s > 0:
                delay = random.uniform(0.0, jitter_s)
                end_wait = time.time() + delay
                while (not self.exit.is_set()) and (time.time() < end_wait):
                    time.sleep(min(0.5, max(0.0, end_wait - time.time())))

                if self.exit.is_set():
                    self._enqueueUrgentFallback(existing_files)
                    with self.urgent_queue_lock:
                        self.urgent_in_flight[:] = []
                        self._writeUrgentQueueFileLocked()
                    return

            # Group by local directory so multiple files from the same outbox go in one SFTP session
            batches = {}
            batch_order = []
            for file_name in existing_files:
                data_path, f_name = os.path.split(file_name)
                if data_path not in batches:
                    batches[data_path] = []
                    batch_order.append(data_path)
                batches[data_path].append((file_name, f_name))

            for idx, data_path in enumerate(batch_order):
                batch_items = batches[data_path]
                f_names = [f_name for _, f_name in batch_items]
                error_info = {}

                upload_status = uploadSFTP(
                    self.config.hostname,
                    self.config.stationID.lower(),
                    data_path,
                    self.config.remote_dir,
                    f_names,
                    rsa_private_key=self.config.rsa_private_key,
                    port=self.config.host_port,
                    error_info=error_info
                )

                if upload_status:
                    log.info("Urgent upload successful ({:d} file(s))!".format(len(f_names)))
                    self._resetUrgentCooldown()
                    in_flight = [fn for dp in batch_order[idx + 1:] for fn, _ in batches[dp]]
                    with self.urgent_queue_lock:
                        self.urgent_in_flight[:] = in_flight
                        self._writeUrgentQueueFileLocked()
                else:
                    auth_failed = bool(error_info.get('auth_failed'))
                    self._recordUrgentFailure(auth_failed=auth_failed)

                    # Move this failed batch and any remaining batches to the normal queue (no second connect)
                    failed_files = [fn for dp in batch_order[idx:] for fn, _ in batches[dp]]
                    log.warning("Urgent upload failed; moving {:d} file(s) to normal queue".format(len(failed_files)))
                    self._enqueueUrgentFallback(failed_files)
                    with self.urgent_queue_lock:
                        self.urgent_in_flight[:] = []
                        self._writeUrgentQueueFileLocked()
                    break

        finally:
            self.upload_in_progress.clear()

            # Clear urgent_pending atomically only if no new urgent files arrived while we were uploading
            with self.urgent_queue_lock:
                if not self._snapshotUrgentLocked():
                    self.urgent_pending.clear()
                else:
                    self.urgent_pending.set()


    def getFileList(self):
        """ Safely get a snapshot of all items in the queue, preserving order, with thread/process lock. """

        items = []

        with self.file_queue_lock:

            # Drain the queue
            while True:
                try:
                    item = self.file_queue.get_nowait()
                    items.append(item)
                except Empty:
                    break
                except Exception as e:
                    log.error("Unexpected error while draining file_queue: {}".format(e), exc_info=True)
                    break

            # Restore the queue
            for item in items:
                self.file_queue.put(item)

        return items


    def loadQueue(self):
        """ Load a list of files to be uploaded from a file. """

        # Check if the queue file exists, if not, create it
        if not os.path.exists(self.upload_queue_file_path):
            self.saveQueue(overwrite=True)
            self._migrateUrgentFallbackQueue()
            return None


        # Phase 1: read file from disk without holding the lock
        filenames = []
        if os.path.exists(self.upload_queue_file_path):

            with open(self.upload_queue_file_path) as f:
                
                for file_name in f:

                    file_name = file_name.replace('\n', '').replace('\r', '')

                    # Skip empty names
                    if len(file_name) == 0:
                        continue

                    # Make sure the file for upload exists
                    if not os.path.isfile(file_name):
                        log.warning("Local file not found: {:s}".format(file_name))
                        log.warning("Skipping it...")
                        continue

                    # Add the file name to the list
                    filenames.append(file_name)


        # Phase 2: compare with what's already in the queue
        existing = set(self.getFileList())   # getFileList briefly acquires + releases the lock
        to_enqueue = [fn for fn in filenames if fn not in existing]

        # Phase 3: add only missing files under the lock
        if to_enqueue:
            with self.file_queue_lock:
                for fn in to_enqueue:
                    self.file_queue.put(fn)

        # The urgent files among them do not wait for the upload window
        self._loadUrgentFallbackFiles()

        # Recover any pending frame-request fallback files if upload_enabled was turned back on
        self._migrateUrgentFallbackQueue()



    def saveQueue(self, overwrite=False, extra_files=None):
        """ Save the list of file to upload to disk, for bookkeeping in case of a power failure. 
    
        Keyword arguments:
            overwrite: [bool] If True, the holding file will be overwritten. Otherwise (default), the entries
                that are not in the file will be added at the end of the file.
            extra_files: [list] Files which are saved even if they are missing from the queue snapshot (e.g.
                files just queued by the caller). None by default.
        """

        # Convert the queue to a list, and add the files which must be saved even if the snapshot missed them
        file_list = self.getFileList()
        if extra_files:
            file_list += [f for f in extra_files if f not in file_list]

        # Make the data directory if it doesn't exist
        mkdirP(self.config.data_dir)

        # If overwrite is true, save the queue to the holding file completely
        if overwrite:

            # Create the queue file
            with open(self.upload_queue_file_path, 'w') as f:
                for file_name in file_list:
                    f.write(file_name + '\n')

        else:

            # Load the list from the file and make sure to write only the entries not already in the file

            # Get a list of entries in the holding file
            existing_list = []
            try:
                with open(self.upload_queue_file_path) as f:
                    for file_name in f:
                        file_name = file_name.replace('\n', '').replace('\r', '')
                        existing_list.append(file_name)
            except FileNotFoundError:
                log.warning("Upload queue file not found: {:s}".format(self.upload_queue_file_path))
                log.warning("Creating a new upload queue file.")

                # If the file does not exist, create it
                with open(self.upload_queue_file_path, 'w') as f:
                    pass

            # Save to disk only those entires which are not already there
            with open(self.upload_queue_file_path, 'a') as f:
                for file_name in file_list:
                    if file_name not in existing_list and file_name is not None:
                        f.write(file_name + '\n')




    def _checkWindow(self):
        """ Check if the upload window is open, and log when this changes. When it closes, the files which are left are
            counted, to warn if the window is too short.

        Return:
            [bool] True if the regular files can be uploaded now.
        """

        is_open = self.upload_window.isOpen()
        if (is_open == self.window_was_open) or (not self.upload_window.isSet()):
            return is_open

        # The window at the start, or its change
        if self.window_was_open is None:
            log.info(self.upload_window.describe())
        else:
            log.info("The upload window is {:s} now".format("open" if is_open else "closed"))
        closed_now = (self.window_was_open is True) and (not is_open)
        self.window_was_open = is_open

        if not is_open:

            files_left = set(self.getFileList())
            if files_left:
                log.info("{:d} files wait for the upload window".format(len(files_left)))

            # Files which were left at the last closing too had a whole window
            if closed_now:
                n_stuck = len(files_left & self.files_left_at_close)
                if n_stuck:
                    log.warning("{:d} files were not uploaded during a whole upload window. If the uploads do not "
                        "fail, the window is too short, please make it longer!".format(n_stuck))
                self.files_left_at_close = files_left

        return is_open


    def _takeNextFile(self):
        """ Take the next file which can be uploaded now from the queue. Outside of the upload window these are only the
            urgent files, the others stay in the queue.

        Return:
            [str] Path of the file, None if there is none.
        """

        if self.upload_window.isOpen():
            with self.file_queue_lock:
                try:
                    return self.file_queue.get(timeout=1)
                except QueueEmpty:
                    return None

        if not self.urgent_fallback_files:
            return None

        # Take the first urgent file out, and put the others back in the same order
        next_file = None
        with self.file_queue_lock:

            waiting = []
            while True:
                try:
                    file_name = self.file_queue.get_nowait()
                except QueueEmpty:
                    break

                if (next_file is None) and (file_name in self.urgent_fallback_files):
                    next_file = file_name
                else:
                    waiting.append(file_name)

            for file_name in waiting:
                self.file_queue.put(file_name)

        # Forget the urgent files which are not in the queue any more
        if next_file is None:
            self.urgent_fallback_files.clear()
            self._saveUrgentFallbackFiles()

        return next_file


    def uploadData(self, retries=5):
        """ Pulls the upload list from a file, tries to upload the file, and if it fails it saves the list of 
            failed files to disk. 

        Keyword arguments:
            retries: [int] Number of tried to upload a file before giving up. Default is 5.
        """

        # Skip uploading if the upload is already in progress
        if self.upload_in_progress.is_set():
            return


        # Set flag that the upload as in progress
        self.upload_in_progress.set()

        try:
            # Read the file list from disk
            self.loadQueue()

            tries = 0

            # Furthest point from which the upload of each file was resumed. A failed upload which resumed
            #   further than any try before it shows that the previous try moved the file forward, so it is
            #   not counted as a failed try, and a link which keeps dropping still gets a large file through
            furthest_resume_offsets = {}

            # Go through every file and upload it to server
            while True:

                # Get a file from the queue. A file which is being uploaded when the upload window closes is finished,
                #   but no other one is started
                file_name = self._takeNextFile()
                if file_name is None:
                    break  # nothing left to do

                if not os.path.isfile(file_name):
                    log.warning("Local file not found: {:s}".format(file_name))
                    log.warning("Skipping it...")
                    continue

                # Separate the path to the file and the file name
                data_path, f_name = os.path.split(file_name)

                # Upload the file via SFTP (use the lowercase version of the station ID as the username)
                resume_offsets = {}
                error_info = {}
                upload_status = uploadSFTP(self.config.hostname, self.config.stationID.lower(), data_path, \
                    self.config.remote_dir, [f_name], rsa_private_key=self.config.rsa_private_key,
                    port=self.config.host_port, resume_offsets=resume_offsets, error_info=error_info)

                # If the upload was successful, rewrite the holding file, which will remove the uploaded file
                if upload_status:
                    log.info('Upload successful!')
                    self.saveQueue(overwrite=True)
                    tries = 0
                    if hasattr(self, '_resetUrgentCooldown'):
                        self._resetUrgentCooldown()

                # If SSH authentication was rejected, stop rapid retries immediately and enter a long cool-off
                elif error_info.get('auth_failed'):
                    with self.file_queue_lock:
                        self.file_queue.put(file_name)

                    log.warning("SSH authentication failed; stopping retries and entering cool-off.")
                    if hasattr(self, '_recordUrgentFailure'):
                        self._recordUrgentFailure(auth_failed=True)
                    break

                # If the upload failed, put the file back on the list and wait a bit
                else:

                    # Check if this try resumed further than all earlier ones, i.e. the file is moving forward
                    resume_offset = resume_offsets.get(f_name, 0)
                    furthest_resume_offset = furthest_resume_offsets.get(file_name, 0)
                    moved_forward = resume_offset > furthest_resume_offset
                    furthest_resume_offsets[file_name] = max(resume_offset, furthest_resume_offset)

                    # A file which is moving forward is retried after the shortest delay without counting a try
                    if moved_forward:
                        log.warning('Uploading failed, but the upload is moving forward (resumed at {})! '
                                    'Retrying...'.format(formatSize(resume_offset)))
                        delay = 15

                    else:
                        log.warning('Uploading failed! Retry {:d} of {:d}'.format(tries + 1, retries))

                        tries += 1

                        # Progressive retry delay: 15s * 2^(attempt-1), capped at 8 minutes
                        delay = min(15*(2**(tries - 1)), 480)

                    with self.file_queue_lock:
                        self.file_queue.put(file_name)

                    if delay < 60:
                        log.info("Waiting %.0f s before next retry...", delay)
                    else:
                        log.info("Waiting %.1f min before next retry...", delay/60)
                    time.sleep(delay)

                # Check if the upload was tried too many times
                if tries >= retries:
                    break

        finally:
            # Set the flag that the upload is done
            self.upload_in_progress.clear()


    def delayNextUpload(self, delay=0):
        """ Delay the upload by the given number of seconds from now. Zero by default. """

        # A delay which ends after the upload window would move the files to the next one, where the delay set after
        #   the next night could do the same, so they would never be uploaded
        if delay > 0:
            closing = self.upload_window.nextClosing()
            if (closing is not None) and (time.time() + delay >= closing):
                log.warning("The upload delay of {:.1f} min is ignored, it is longer than the rest of the upload "
                    "window".format(delay/60))
                delay = 0

        # Set the next run time using a delay
        with self.next_runtime_lock:
            self.next_runtime.value = time.time() + delay

            if delay > 0:
                # Log the delay
                next_time_str = UTCFromTimestamp.utcfromtimestamp(self.next_runtime.value).strftime('%Y-%m-%d %H:%M:%S')
                log.info("Upload delayed for {:.1f} min until {:s} UTC".format(delay/60, next_time_str))
            else:
                # Log that the upload will run immediately
                log.info("Upload will run immediately")



    def run(self):
        """ Try uploading the files every 15 minutes. """

        # Die with the parent: an orphaned upload manager would keep working on the upload queue file after
        #   StartCapture was killed, next to the upload manager of the restarted instance
        death_signal = setParentDeathSignal()

        # Re-establish logging and signal handling in the child (no-op under 'fork')
        initChildProcess(self.logging_queue, self.config)

        # Exit if the parent died before the death signal was armed, and keep watching the parent where the
        #   death signal does not see it (forkserver)
        exitIfParentGone(self.parent_pid, 'UploadManager')
        startParentWatch(self.parent_pid, 'UploadManager', self.exit, death_signal=death_signal)

        # Load the file queue from disk (and any leftover urgent files from a previous run)
        self.loadQueue()
        self.loadUrgentQueue()

        with self.last_runtime_lock:
            self.last_runtime.value = 0.0

        while not self.exit.is_set():

            # Handle urgent uploads first (bypasses 15-min cadence and upload_delay; respects cool-off)
            if self.urgent_pending.is_set():
                self.uploadUrgentData()
                if self.exit.is_set():
                    break

            # The waits below sleep after the lock is released: sleeping while holding it kept the lock taken
            #   nearly all the time, so addFiles() and delayNextUpload() in the parent timed out on it and
            #   logged that a process had died holding it

            # Check if the upload should be run (if 15 minutes are up)
            with self.last_runtime_lock:
                wait = (self.last_runtime.value > 0) and ((time.time() - self.last_runtime.value) < 15*60)

            if wait:
                time.sleep(1)
                continue

            # Check if the upload delay is up
            with self.next_runtime_lock:
                wait = (self.next_runtime.value > 0) and (time.time() < self.next_runtime.value)

            if wait:
                time.sleep(1)
                continue

            # Outside of the upload window the files stay in the queue, except the urgent ones. The upload does not
            #   count as in progress meanwhile, so a reboot after the processing does not wait for the window
            if (not self._checkWindow()) and (not self.urgent_fallback_files):
                time.sleep(1)
                continue

            with self.last_runtime_lock:
                self.last_runtime.value = time.time()

            # Run the upload procedure
            self.uploadData()

            time.sleep(0.1)



class SupervisedUploadManager(object):
    """ An upload manager whose process is started again if it dies (killed by the OOM killer, a crash), so the
        uploads do not stop until RMS is restarted. If it keeps dying (more than max_restarts times within
        restart_window), it is not restarted again and an error is logged; the queued files stay in the queue
        files on disk and are uploaded after the next start of RMS.

    It is used like UploadManager: start(), stop(), is_alive(), addFiles(), addUrgentFiles() and
    delayNextUpload(). All other attributes are those of the upload manager which currently runs. A stop()
    is never taken for a death.
    """

    def __init__(self, config, max_restarts=UPLOAD_RESTART_MAX, restart_window=UPLOAD_RESTART_WINDOW_S,
            backoff=UPLOAD_RESTART_BACKOFF_S, check_interval=UPLOAD_WATCHDOG_INTERVAL_S):
        """
        Arguments:
            config: [Config] Configuration.

        Keyword arguments:
            max_restarts: [int] Most restarts within restart_window. UPLOAD_RESTART_MAX by default.
            restart_window: [float] Length of the rolling window of the restart count (s).
                UPLOAD_RESTART_WINDOW_S by default.
            backoff: [float] Wait before the first restart in the window (s), doubled with every further
                restart in the window. UPLOAD_RESTART_BACKOFF_S by default.
            check_interval: [float] Time between the checks of the upload manager process (s).
                UPLOAD_WATCHDOG_INTERVAL_S by default.
        """

        self.config = config
        self.max_restarts = max_restarts
        self.restart_window = restart_window
        self.backoff = backoff
        self.check_interval = check_interval

        # The upload manager which does the uploads, replaced by a new one when its process dies
        self.manager = UploadManager(config)

        # Times of the restarts (monotonic, s), to count the restarts within the rolling window
        self.restart_times = []

        # Set when the restarts were given up after too many deaths
        self.gave_up = False

        # Serialises the swap of the upload manager with the calls which queue files, so no file goes to the
        #   dead upload manager after its queue was carried over to the new one
        self._lock = threading.Lock()

        # Set when stop() begins (no restarts from then on) and when the upload manager has stopped (the
        #   watchdog thread ends)
        self._stopping = threading.Event()
        self._stopped = threading.Event()

        self._started = False
        self._watchdog = None


    def __getattr__(self, name):
        """ Return the attributes which are not set here (e.g. upload_in_progress) from the running upload
            manager.
        """

        # The upload manager itself is looked up here only before __init__ has set it
        if name == 'manager':
            raise AttributeError(name)

        return getattr(self.manager, name)


    def start(self):
        """ Start the upload manager and the watchdog thread which restarts it if it dies. """

        self.manager.start()
        self._started = True

        self._watchdog = threading.Thread(target=self._watch, name='rms-upload-watchdog')
        self._watchdog.daemon = True
        self._watchdog.start()


    def is_alive(self):
        """ True from start() until stop(), also while a dead upload manager waits for its restart or after the
            restarts were given up, so the callers always call stop(), which releases the resources of the
            upload manager.
        """

        return self._started and (not self._stopping.is_set())


    def stop(self, timeout=5*60):
        """ Stop the upload manager. It is not restarted after this.

        Keyword arguments:
            timeout: [float] Longest wait for the upload manager to stop on its own (s), see UploadManager.stop().
        """

        # Stop the restarts first, so the upload manager stopped below is not taken for dead and restarted
        self._stopping.set()

        # Wait for a restart in progress, so the upload manager which it starts is the one which is stopped
        acquired = self._acquireLock()
        manager = self.manager
        if acquired:
            self._lock.release()

        try:
            manager.stop(timeout=timeout)

        finally:

            # End the watchdog thread only after the upload manager has stopped (see _watch())
            self._stopped.set()
            if self._watchdog is not None:
                self._watchdog.join(10)


    def addFiles(self, file_list):
        """ Add files to the regular upload queue (see UploadManager.addFiles()). """

        self._callLocked('addFiles', file_list)


    def addUrgentFiles(self, file_list):
        """ Add files to the urgent upload queue (see UploadManager.addUrgentFiles()). """

        self._callLocked('addUrgentFiles', file_list)


    def delayNextUpload(self, delay=0):
        """ Delay the next regular upload (see UploadManager.delayNextUpload()). """

        self._callLocked('delayNextUpload', delay=delay)


    def _acquireLock(self):
        """ Wait for a restart in progress to finish, at most UPLOAD_RESTART_LOCK_TIMEOUT_S.

        Return:
            [bool] True if the lock was acquired (the caller releases it), False if the wait timed out.
        """

        acquired = self._lock.acquire(timeout=UPLOAD_RESTART_LOCK_TIMEOUT_S)
        if not acquired:
            log.warning("The upload manager restart did not finish within {:.0f} s, going on without "
                "waiting for it".format(UPLOAD_RESTART_LOCK_TIMEOUT_S))

        return acquired


    def _callLocked(self, method_name, *args, **kwargs):
        """ Call a method of the running upload manager, after a restart in progress has finished. """

        acquired = self._acquireLock()
        try:
            return getattr(self.manager, method_name)(*args, **kwargs)

        finally:
            if acquired:
                self._lock.release()


    def _watch(self):
        """ Watchdog thread: check the upload manager process and restart it if it died. """

        # The thread runs until the upload manager has stopped, not only until stop() begins: under 'fork' the
        #   death signal of an upload manager started by this thread fires when this thread ends (see
        #   setParentDeathSignal), which would kill it in the middle of its stop
        while not self._stopped.wait(self.check_interval):

            # No restarts once the stop has begun
            if self._stopping.is_set():
                continue

            # A failed check or restart is logged and tried again at the next check (the restarts stay capped)
            try:
                self._checkManager()
            except Exception:
                log.warning("The check of the upload manager failed", exc_info=True)


    def _checkManager(self):
        """ Restart the upload manager if its process died, unless it was restarted too often. """

        manager = self.manager
        if self.gave_up or manager.is_alive():
            return

        log.error("The upload manager process died (exit code {}).".format(manager.exitcode))

        # Count the restarts within the rolling window
        now = time.monotonic()
        self.restart_times = [t for t in self.restart_times if (now - t) < self.restart_window]

        # Give up after too many restarts. The dead process can not finish its upload, so it does not delay
        #   a reboot
        if len(self.restart_times) >= self.max_restarts:
            self.gave_up = True
            manager.upload_in_progress.clear()
            log.error("The upload manager died {:d} times within {:.0f} min, it is not restarted again. "
                "No files are uploaded until RMS is restarted; the queued files stay in the upload queue "
                "file.".format(len(self.restart_times) + 1, self.restart_window/60))
            return

        # Wait before the restart, longer after every restart in the window (a stop ends the wait)
        delay = self.backoff*2**len(self.restart_times)
        log.info("Restarting the upload manager in {:.0f} s (restart {:d} of at most {:d} within {:.0f} "
            "min)...".format(delay, len(self.restart_times) + 1, self.max_restarts, self.restart_window/60))
        if self._stopping.wait(delay):
            return

        # Restart under the lock, so no file is queued with the dead upload manager meanwhile. The restart
        #   counts even if it fails, so a restart which keeps failing is capped too
        acquired = self._acquireLock()
        try:
            if self._stopping.is_set():
                return

            self.restart_times.append(time.monotonic())
            self.manager = self._restart(manager)

        finally:
            if acquired:
                self._lock.release()

        log.info("The upload manager was restarted (PID {}).".format(self.manager.pid))

        # A stop which did not wait for this restart to finish (see _acquireLock()) stopped the dead upload
        #   manager, so the new one is stopped here
        if self._stopping.is_set():
            self.manager.stop()


    def _restart(self, old):
        """ Start a new upload manager in place of a dead one, with the files queued in the dead one.

        Arguments:
            old: [UploadManager] The upload manager whose process died.

        Return:
            [UploadManager] The new upload manager, started.
        """

        # The files queued in the memory of the dead upload manager. They are also in the queue files, which
        #   the new upload manager loads when it starts, but a process killed while it rewrote a queue file can
        #   leave it cut short
        normal_files = []
        urgent_files = []
        try:
            normal_files = old.getFileList()
            urgent_files = list(old.urgent_in_flight) + old.getUrgentFileList()
        except Exception:
            log.warning("The queue of the dead upload manager could not be read, using the upload queue files",
                exc_info=True)

        new = UploadManager(self.config)

        # Keep the upload delay and the cool-off of the urgent uploads (plain reads: the dead process can have
        #   left their locks taken)
        new.next_runtime.value = old.next_runtime.value
        new.urgent_cooldown_until.value = old.urgent_cooldown_until.value
        new.urgent_backoff_s.value = old.urgent_backoff_s.value

        # Load the queue files first: queueing an urgent file rewrites the urgent queue file from the queue in
        #   memory, which would drop the files found only on disk (e.g. drained from the urgent queue by the dead
        #   process just before it died)
        new.loadQueue()
        new.loadUrgentQueue()

        # Then queue the files of the dead upload manager which are missing on disk. Each file is queued once,
        #   also when the new process loads the queue files again as it starts
        if normal_files:
            new._enqueueNormal(normal_files, wake=False)
        if urgent_files:
            new.addUrgentFiles(urgent_files)

        new.start()

        # Reap the dead process and shut down its queue server
        old.join(1)
        old._shutdownManager()

        return new





if __name__ == "__main__":

    # Set up a fake config file
    class FakeConf(object):
        def __init__(self):

            self.username = 'dvida'

            # remote hostname where SSH server is running
            self.hostname = 'gmn.uwo.ca'
            self.host_port = 22
            self.remote_dir = 'files'
            self.stationID = 'dvida'
            self.rsa_private_key = os.path.expanduser("~/.ssh/id_rsa")

            self.upload_queue_file = 'FILES_TO_UPLOAD.inf'

            self.data_dir = os.path.join(os.path.expanduser('~'), 'RMS_data')
            self.log_dir = 'logs'


    config = FakeConf()

    dir_local = '/home/dvida/Desktop'

    # # Test uploading a single file
    # uploadSFTP(
    #     config.hostname, config.stationID, 
    #     dir_local, dir_remote, file_list, 
    #     rsa_private_key=config.rsa_private_key
    #     )
    

    # Test directly uploading files and remote directory creation
    dir_local = "C:\\temp\\dir2\\dir3"
    remote_dir = "files/upload_test/dir2/dir3"
    uploadSFTP(
        config.hostname, config.stationID, 
        dir_local, remote_dir, 
        ['test.txt'], 
        rsa_private_key=config.rsa_private_key,
        allow_dir_creation=True
        )
    
    sys.exit()


    ### Test the upload manager ###

    # Init the logger
    log_manager = LoggingManager()
    log_manager.initLogging(config)

    up = UploadManager(config)
    up.start()

    time.sleep(2)

    up.addFiles([os.path.join(dir_local, 'test.txt')])

    time.sleep(1)

    up.addFiles([os.path.join(dir_local, 'test2.txt')])
    up.addFiles([os.path.join(dir_local, 'test3.txt')])

    up.uploadData()

    up.stop()

    ### ###