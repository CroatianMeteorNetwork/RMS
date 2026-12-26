""" Send a platepar from this computer to a station over SSH, or fetch the one the station has.

The platepar is checked against the .config on the station and compared with the platepar the station has now.
It is written only after a confirmation. The old platepar is kept on the station as
replaced_<UTC time>_<platepar name>.

    python -m Utils.SendPlatepar platepar_cmn2010.cal rms@192.168.1.20
    python -m Utils.SendPlatepar platepar_cmn2010.cal rms@192.168.1.20:source/Stations/XX0001/.config
    python -m Utils.SendPlatepar --fetch platepar_from_station.cal rms@192.168.1.20

When the station uses the new platepar:

- The platepar is read at the end of a night, when the night is processed (RMS.Reprocess.getPlatepar). A
  running station needs no restart, and the night being captured is already reduced with the new platepar. The
  start of a capture also reads it, but only for the size of the field of view.
- A station which is processing a night at this moment has already read the old platepar, and if the calibration
  check of that night succeeds it writes the refined old platepar over the new one. Do not send a platepar while
  a night is being processed.
- After every night with a successful calibration check, the station writes the platepar with the refined
  pointing into the same file. With auto_calibration it can also replace it with its own fit.
- A platepar waiting for the station on the server (platepar_latest.cal) is downloaded at the start of the next
  capture or processing, and replaces the one sent with this tool (RMS.DownloadPlatepar).
"""

from __future__ import print_function, division, absolute_import

import argparse
import base64
import datetime
import errno
import getpass
import hashlib
import logging
import os
import posixpath
import re
import shutil
import socket
import stat
import sys
import tempfile
import uuid

import numpy as np
import paramiko

import RMS.ConfigReader as cr
from RMS.Astrometry.ApplyAstrometry import rotationWrtHorizon
from RMS.Formats.Platepar import Platepar
from RMS.Math import angularSeparationDeg
from RMS.Misc import RmsDateTime, runWithTimeout
from RMS.UploadManager import syncRemoteFile


# Folder of the .config on a station with one camera, and the folder with one subfolder per camera on a station
#   with several cameras, both in the home directory
RMS_DIR = "source/RMS"
STATIONS_DIR = "source/Stations"

# Largest .config and platepar which are read (bytes), so a wrong path can't fill the memory
MAX_FILE_SIZE = 20*1024*1024

# Largest difference between the location in the platepar and in the .config of the station. A shift of 1 km turns
#   the sky by 0.5 arcmin. The heights may differ by the height of the geoid, which is up to about 100 m
MAX_DISTANCE_KM = 1.0
MAX_HEIGHT_DIFFERENCE_M = 150.0

# Length of one degree on the surface of the Earth (km)
KM_PER_DEG = 111.2

# The checks of the platepar against the .config. The station ignores a platepar which fails one of the second
#   group (see RMS.Reprocess.getPlatepar)
CHECKS = ("station", "resolution", "fov", "location")
CHECKS_OF_STATION = ("station", "resolution", "fov")

# Platepar values which must be finite numbers
NUMERIC_ATTRIBUTES = ("lat", "lon", "elev", "JD", "X_res", "Y_res", "fov_h", "fov_v", "RA_d", "dec_d",
                      "pos_angle_ref", "F_scale", "mag_0", "mag_lev")



class SendError(Exception):
    """ A reason not to send the platepar, with a message for the user. """


class UnknownHostKey(paramiko.SSHException):
    """ The host key of the station is not in the known_hosts file. """

    def __init__(self, key):
        """
        Arguments:
            key: [paramiko.PKey] The key the host has shown.
        """

        super(UnknownHostKey, self).__init__("Unknown host key")
        self.key = key


class LoginError(Exception):
    """ The host key is right, but none of the keys or the password was accepted. """

    def __init__(self, reason, needs_passphrase):
        """
        Arguments:
            reason: [Exception] Error of the SSH library.
            needs_passphrase: [bool] Whether a key could not be used without its passphrase.
        """

        super(LoginError, self).__init__(repr(reason))
        self.needs_passphrase = needs_passphrase


class RefuseUnknownHost(paramiko.MissingHostKeyPolicy):
    """ Refuse a host which is not in the known_hosts file, before anything is sent to it. """

    def missing_host_key(self, client, hostname, key):
        """ Called by paramiko when the host is not known. """
        raise UnknownHostKey(key)



### Connection ###

def parseTarget(target, port=None):
    """ Split the address of the station given on the command line.

    Arguments:
        target: [str] user@host, user@host:path, user@host:port or user@host:port:path. An IPv6 address is given
            in square brackets.

    Keyword arguments:
        port: [int] Port given with the option. None by default.

    Return:
        (username, hostname, port, path): [tuple] The path is None if it is not given.
    """

    match = re.match(r'^([^@]+)@(\[[^\]]+\]|[^:@\[\]]+)(?::(.*))?$', target)

    # The target itself is not repeated in the message, it could hold a password
    if match is None:
        raise SendError("The station has to be given as user@host or user@host:path/to/.config")

    username, hostname, path = match.groups()

    # A password on the command line is seen by everyone on the computer
    if ":" in username:
        raise SendError("Do not give a password on the command line, it is asked for when it is needed")

    # Take the port from the front of the path
    port_match = re.match(r'^(\d+)(?::(.*))?$', path or '')
    if port_match is not None:

        target_port, path = int(port_match.group(1)), port_match.group(2)

        if (port is not None) and (port != target_port):
            raise SendError("Two different ports are given: {:d} and {:d}".format(port, target_port))

        port = target_port

    if port is None:
        port = 22

    if not (0 < port < 65536):
        raise SendError("The port {:d} is not valid".format(port))

    # The known_hosts file has the host names in lower case
    return username, hostname.strip('[]').lower(), port, (path or None)


def keyFingerprint(key):
    """ Fingerprint of a host key, as ssh and ssh-keygen show it.

    Arguments:
        key: [paramiko.PKey] The key.

    Return:
        [str] Type and SHA256 fingerprint of the key.
    """

    digest = base64.b64encode(hashlib.sha256(key.asbytes()).digest()).decode('ascii').rstrip('=')

    return "{:s} SHA256:{:s}".format(key.get_name(), digest)


def keyNeedsPassphrase(key_file):
    """ Check if a private key is protected with a passphrase.

    Arguments:
        key_file: [str] Path of the private key.

    Return:
        [bool] True if it is.
    """

    # paramiko reads a key only with the class of its type, and the error of a wrong type hides the missing
    #   passphrase if the types are tried by its client
    for key_class in (paramiko.RSAKey, paramiko.ECDSAKey, paramiko.Ed25519Key):
        try:
            key_class.from_private_key_file(key_file)
            return False
        except paramiko.PasswordRequiredException:
            return True
        except Exception:
            continue

    return False


def openSSH(username, hostname, port, key_file=None, timeout=30, password=None, passphrase=None):
    """ Try to connect to a station once. The host key is checked before the login.

    Arguments:
        username: [str] User on the station.
        hostname: [str] Name or address of the station.
        port: [int] SSH port.

    Keyword arguments:
        key_file: [str] SSH private key. None by default, then the SSH agent and the keys in ~/.ssh are tried.
        timeout: [float] Longest wait for a reply of the station (s).
        password: [str] Password of the user. None by default.
        passphrase: [str] Passphrase of the private key. None by default.

    Return:
        [paramiko.SSHClient] The connected client.
    """

    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(RefuseUnknownHost())

    # The known hosts of the user and of the computer
    for path in (os.path.expanduser("~/.ssh/known_hosts"), "/etc/ssh/ssh_known_hosts"):
        if os.path.isfile(path):
            try:
                ssh.load_system_host_keys(path)
            except Exception as e:
                raise SendError("The known hosts in {:s} can't be read: {!r}".format(path, e))

    # The timeouts of paramiko cover the single steps, runWithTimeout the whole (e.g. the lookup of the name)
    success, _, exception = runWithTimeout(ssh.connect, args=(hostname,), kwargs=dict(
        port=port, username=username, password=password, passphrase=passphrase, key_filename=key_file,
        look_for_keys=(key_file is None), timeout=timeout,
        banner_timeout=timeout, auth_timeout=timeout), timeout=4*timeout, on_late_completion=ssh.close)

    if not success:
        ssh.close()
        raise SendError("No connection to {:s} port {:d} after {:.0f} s".format(hostname, port, 4*timeout))

    if exception is not None:

        # An error of the host key is reported as it is. Any other error on an open connection with a known host
        #   key is one of the login (paramiko has no common class for these)
        login_failed = isinstance(exception, paramiko.AuthenticationException)
        if isinstance(exception, (paramiko.SSHException, ValueError)) \
                and (not isinstance(exception, (UnknownHostKey, paramiko.BadHostKeyException))):
            try:
                ssh.get_transport().get_remote_server_key()
                login_failed = True
            except (paramiko.SSHException, AttributeError):
                pass

        ssh.close()

        if login_failed:
            raise LoginError(exception, isinstance(exception, paramiko.PasswordRequiredException)
                             or ((key_file is not None) and keyNeedsPassphrase(key_file)))

        raise exception

    return ssh


def connectStation(username, hostname, port, key_file=None, timeout=30):
    """ Connect to a station. The keys are tried first, then the user is asked for the passphrase of the key or
        the password, if there is a terminal.

    Arguments:
        username: [str] User on the station.
        hostname: [str] Name or address of the station.
        port: [int] SSH port.

    Keyword arguments:
        key_file: [str] SSH private key. None by default, then the SSH agent and the keys in ~/.ssh are tried.
        timeout: [float] Longest wait for a reply of the station (s).

    Return:
        (ssh, sftp): [tuple] The connected paramiko.SSHClient and paramiko.SFTPClient.
    """

    if (key_file is not None) and (not os.path.isfile(key_file)):
        raise SendError("There is no SSH key {:s}".format(key_file))

    login = "{:s}@{:s}".format(username, hostname)

    # The name of the host as in the known_hosts file
    known_name = hostname if port == 22 else "[{:s}]:{:d}".format(hostname, port)

    # Only a user at a terminal can be asked
    can_ask = sys.stdin.isatty()

    secrets = {}
    while True:

        try:
            ssh = openSSH(username, hostname, port, key_file=key_file, timeout=timeout, **secrets)
            break

        except UnknownHostKey as e:
            raise SendError("The host key of {:s} is not known on this computer, nothing was sent. It has shown "
                "the key\n    {:s}\nIf this is the key of the station (on the station: ssh-keygen -lf "
                "/etc/ssh/ssh_host_<type>_key.pub), connect once with\n    ssh -p {:d} {:s}\nconfirm the key "
                "there, and run this again.".format(known_name, keyFingerprint(e.key), port, login))

        except paramiko.BadHostKeyException as e:
            raise SendError("THE HOST KEY OF {:s} IS NOT THE ONE IN THE KNOWN HOSTS, nothing was sent. Another "
                "computer may be answering in place of the station. It has shown the key\n    {:s}\ninstead "
                "of\n    {:s}\nOnly if you know why it changed (e.g. the station was installed again), remove "
                "the old key with\n    ssh-keygen -R '{:s}'\nand connect once with ssh to add the new "
                "one.".format(known_name, keyFingerprint(e.key), keyFingerprint(e.expected_key), known_name))

        except LoginError as e:

            if (not can_ask) or ('password' in secrets):
                raise SendError("The station did not accept the login of {:s} ({:s})".format(login, str(e)))

            # Ask for the passphrase of a protected key once, then for the password
            if e.needs_passphrase and (not secrets):
                secrets = {'passphrase': getpass.getpass("Passphrase of the SSH key (empty to use the password "
                                                         "of the station): ")}
                if secrets['passphrase']:
                    continue

            secrets = {'password': getpass.getpass("Password of {:s}: ".format(login))}

        except (paramiko.SSHException, EOFError, OSError, ValueError) as e:
            raise SendError("The connection to {:s} failed: {!r}".format(known_name, e))

    # Notice a station which went away while the user reads the comparison
    ssh.get_transport().set_keepalive(30)

    success, sftp, exception = runWithTimeout(ssh.open_sftp, timeout=2*timeout, on_late_completion=ssh.close)
    if (not success) or (exception is not None):
        ssh.close()
        raise SendError("The station did not open the file transfer (SFTP): {!r}".format(exception))

    # Every request to the station has a timeout
    sftp.get_channel().settimeout(timeout)

    return ssh, sftp



### Files on the station ###

def readRemoteFile(sftp, path):
    """ Read a file on the station.

    Arguments:
        sftp: [paramiko.SFTPClient] Connection handle.
        path: [str] Path of the file.

    Return:
        [bytes] Content of the file, None if there is no such file.
    """

    try:
        with sftp.open(path, 'rb') as f:
            data = f.read(MAX_FILE_SIZE + 1)

    except IOError as e:
        if e.errno == errno.ENOENT:
            return None
        raise

    if len(data) > MAX_FILE_SIZE:
        raise SendError("{:s} on the station is too large".format(path))

    return data


def statRemoteFile(sftp, path):
    """ Attributes of a file on the station (the target of a link), None if there is no such file. """

    try:
        return sftp.stat(path)

    except IOError as e:
        if e.errno == errno.ENOENT:
            return None
        raise


def findRemoteConfig(sftp, path=None, station_code=None):
    """ Find the .config of the station.

    Arguments:
        sftp: [paramiko.SFTPClient] Connection handle.

    Keyword arguments:
        path: [str] Path of the .config or its folder, relative to the home directory if it is not absolute.
            None by default, then the usual folders are tried.
        station_code: [str] Station code of the platepar, for the folder of the camera on a station with several
            cameras. None by default.

    Return:
        [str] Absolute path of the .config.
    """

    if path is not None:

        # The server does not know ~, but it starts in the home directory
        path = re.sub(r'^~(/+|$)', '', path) or '.'
        candidates = [path]

    else:

        # The camera of a station with several cameras goes first, as an unused .config usually stays in the RMS
        #   folder there. The station code is used in a path only if it looks like one
        candidates = [RMS_DIR]
        if re.match(r'^[A-Za-z0-9_-]+$', str(station_code or '')):
            candidates.insert(0, "{:s}/{}".format(STATIONS_DIR, station_code))

    home = sftp.normalize('.')
    tried = []
    for candidate in candidates:

        config_path = posixpath.join(home, candidate)

        # A folder stands for the .config in it
        attributes = statRemoteFile(sftp, config_path)
        if (attributes is not None) and stat.S_ISDIR(attributes.st_mode):
            config_path = posixpath.join(config_path, '.config')
            attributes = statRemoteFile(sftp, config_path)

        if attributes is not None:
            return config_path

        tried.append(config_path)

    raise SendError("There is no .config on the station at {:s}. Give its path as user@host:path/to/.config"
                    .format(" or ".join(tried)))


def readRemoteConfig(sftp, config_path):
    """ Read the .config of the station with the RMS config reader.

    Arguments:
        sftp: [paramiko.SFTPClient] Connection handle.
        config_path: [str] Path of the .config on the station.

    Return:
        [Config] The configuration of the station.
    """

    if not config_path.endswith('.config'):
        raise SendError("{:s} is not a .config file".format(config_path))

    data = readRemoteFile(sftp, config_path)
    if data is None:
        raise SendError("There is no {:s} on the station".format(config_path))

    # The config reader needs a file on the disk
    temp_dir = tempfile.mkdtemp(prefix="rms_send_platepar_")
    try:
        temp_path = os.path.join(temp_dir, '.config')
        with open(temp_path, 'wb') as f:
            f.write(data)

        config = cr.parse(temp_path)

    except Exception as e:
        raise SendError("The {:s} on the station can't be read: {!r}".format(config_path, e))

    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

    if config.platepar_name in ('', '.', '..'):
        raise SendError("The {:s} on the station has no valid platepar_name".format(config_path))

    return config


def writeRemoteFile(sftp, path, data, reference, created):
    """ Write a new file on the station, with the permissions and the owner of another file, and check it by
        reading it back.

    Arguments:
        sftp: [paramiko.SFTPClient] Connection handle.
        path: [str] Path of the file. It must not exist.
        data: [bytes] Content of the file.
        reference: [paramiko.SFTPAttributes] Attributes of the file with the permissions and the owner to use.
        created: [list] The path is added to it once the file is created.
    """

    # Every write is confirmed by the station before the next one
    with sftp.open(path, 'wx') as f:

        created.append(path)
        f.write(data)

        # RMS rewrites the platepar after a night, so the file has to belong to the user who runs RMS
        owner = f.stat().st_uid
        if owner != reference.st_uid:
            try:
                f.chown(reference.st_uid, reference.st_gid)
            except IOError:
                raise SendError("The files of the station belong to another user. Log in as the user who runs RMS")

        f.chmod((reference.st_mode & 0o666) | stat.S_IRUSR | stat.S_IWUSR)

        # Have the file on the disk before it gets its final name
        syncRemoteFile(sftp, f)

    if readRemoteFile(sftp, path) != data:
        raise SendError("{:s} on the station is not the same as what was sent".format(path))


def connectionLost(sftp, exception):
    """ Tell whether a request failed because the connection is gone, rather than being refused by the station.

    Arguments:
        sftp: [paramiko.SFTPClient] Connection handle.
        exception: [Exception] The exception raised by the request.

    Return:
        [bool] True if it is not known what the station did.
    """

    return isinstance(exception, (KeyboardInterrupt, EOFError, socket.timeout, ConnectionError,
                                  paramiko.SSHException)) or sftp.get_channel().closed


def installRemotePlatepar(sftp, platepar_path, data, old_data, reference):
    """ Put the platepar in place on the station. It is written under a temporary name in the same folder and
        checked, the old platepar is copied, and only then the new one is renamed over the old one in one step.

    Arguments:
        sftp: [paramiko.SFTPClient] Connection handle.
        platepar_path: [str] Path of the platepar on the station.
        data: [bytes] The new platepar.
        old_data: [bytes] The platepar on the station which was compared with the new one, None if there was none.
        reference: [paramiko.SFTPAttributes] Attributes of the file with the permissions and the owner to use.

    Return:
        [str] Path of the copy of the old platepar, None if there was none.
    """

    dir_path, name = posixpath.split(platepar_path)
    stamp = RmsDateTime.utcnow().strftime('%Y%m%d_%H%M%S')

    # The copy of the old platepar is named as the automatic calibration does it
    temp_path = posixpath.join(dir_path, '.{:s}.upload_{:s}_{:s}'.format(name, stamp, uuid.uuid4().hex[:8]))
    backup_path = None
    old_note = "It had none before"
    if old_data is not None:
        backup_path = posixpath.join(dir_path, 'replaced_{:s}_{:s}'.format(stamp, name))
        old_note = "The old one is in {:s}".format(backup_path)

    created = []

    def _fail(e, sent):
        """ Remove the files written so far and raise the reason of the failure.

        Arguments:
            e: [Exception] What went wrong.
            sent: [bool] Whether the request to rename the platepar was sent.
        """

        lost = connectionLost(sftp, e)
        reason = str(e) if isinstance(e, SendError) else repr(e)

        # Without a reply to the rename nobody knows whether it was done, so the copy has to stay
        if sent and lost:
            raise SendError("The connection was lost while the platepar was put in place ({:s}). Run this again "
                "with --dry-run to see which platepar the station has. {:s}".format(reason, old_note))

        # The old platepar is still in place, so neither file is needed
        left = list(created)
        if not lost:
            for path in created:
                try:
                    sftp.remove(path)
                    left.remove(path)
                except Exception:
                    break

        raise SendError("The platepar was not sent, the station still has the old one: {:s}{:s}".format(reason,
            "\nThese files stay on the station and can be deleted: {:s}".format(", ".join(left)) if left else ""))

    # Write the new platepar and the copy of the old one
    try:
        writeRemoteFile(sftp, temp_path, data, reference, created)
        if old_data is not None:
            writeRemoteFile(sftp, backup_path, old_data, reference, created)

        # The station may have written its platepar since the comparison (e.g. at the end of a night)
        if readRemoteFile(sftp, platepar_path) != old_data:
            raise SendError("the station has changed its platepar in the meantime, run this again")

    except (Exception, KeyboardInterrupt) as e:
        _fail(e, False)

    # Replace the old platepar in one step, so the station never sees an incomplete or a missing one
    try:
        sftp.posix_rename(temp_path, platepar_path)
    except (Exception, KeyboardInterrupt) as e:
        _fail(e, True)

    # Make sure that the station has the new one now
    try:
        installed = (readRemoteFile(sftp, platepar_path) == data)
    except (Exception, KeyboardInterrupt) as e:
        raise SendError("The platepar was put in place, but it could not be read back ({!r}). Run this again "
            "with --dry-run to check which platepar the station has. {:s}".format(e, old_note))

    if not installed:
        raise SendError("The platepar was put in place, but the station has a different one now. RMS on the "
            "station may have just written it. {:s}".format(old_note))

    return backup_path



### Platepar checks ###

def loadPlatepar(data):
    """ Load a platepar with the RMS reader and check that it can be used.

    Arguments:
        data: [bytes] Content of the platepar file.

    Return:
        [Platepar] The platepar, with the azimuth, the altitude and the rotation of the centre computed.
    """

    # The reader needs a file on the disk
    temp_dir = tempfile.mkdtemp(prefix="rms_send_platepar_")
    try:
        temp_path = os.path.join(temp_dir, 'platepar.cal')
        with open(temp_path, 'wb') as f:
            f.write(data)

        platepar = Platepar()
        platepar.read(temp_path, fmt='json')

        # Values which are missing or not numbers would only fail on the station
        values = [float(getattr(platepar, name)) for name in NUMERIC_ATTRIBUTES]
        for name in ("x_poly_fwd", "x_poly_rev", "y_poly_fwd", "y_poly_rev"):
            values += [float(value) for value in getattr(platepar, name)]

        if not np.all(np.isfinite(values)):
            raise ValueError("a value is not a finite number")

        if min(platepar.F_scale, platepar.X_res, platepar.Y_res, platepar.fov_h, platepar.fov_v) <= 0:
            raise ValueError("the scale, the resolution or the field of view is not positive")

        # Compute the pointing instead of taking the stored one, which can be old
        platepar.az_centre, platepar.alt_centre = platepar.computeRefAltAz()
        platepar.rotation_from_horiz = rotationWrtHorizon(platepar)

    except Exception as e:
        raise SendError("not a valid platepar ({!r})".format(e))

    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

    return platepar


def findMismatches(platepar, config):
    """ Compare the platepar with the configuration of the station.

    Arguments:
        platepar: [Platepar] The platepar.
        config: [Config] Configuration of the station.

    Return:
        [list] A (check, message) pair for everything which does not match, the check being one of CHECKS.
    """

    mismatches = []

    # The same three checks as in RMS.Reprocess.getPlatepar, the station ignores a platepar which fails them
    if platepar.station_code != config.stationID:
        mismatches.append(("station", "the platepar is of station {}, the station is {}".format(
            platepar.station_code, config.stationID)))

    if (int(platepar.X_res) != int(config.width)) or (int(platepar.Y_res) != int(config.height)):
        mismatches.append(("resolution", "the platepar is for {:d}x{:d} px, the station has {:d}x{:d} px".format(
            int(platepar.X_res), int(platepar.Y_res), int(config.width), int(config.height))))

    fov_ratio = np.hypot(platepar.fov_h, platepar.fov_v)/np.hypot(config.fov_w, config.fov_h)
    if (fov_ratio < 0.5) or (fov_ratio > 2):
        mismatches.append(("fov", "the field of view of the platepar is {:.1f}x{:.1f} deg, the .config of the "
            "station has {:.1f}x{:.1f} deg".format(platepar.fov_h, platepar.fov_v, config.fov_w, config.fov_h)))

    # The station replaces the location in the platepar with its own, which turns the pointing if they differ
    distance = KM_PER_DEG*angularSeparationDeg(platepar.lon, platepar.lat, config.longitude, config.latitude)
    height_difference = abs(platepar.elev - config.elevation)
    if (distance > MAX_DISTANCE_KM) or (height_difference > MAX_HEIGHT_DIFFERENCE_M):
        mismatches.append(("location", "the location in the platepar is {:.1f} km and {:.0f} m in height from "
            "the one in the .config of the station".format(distance, height_difference)))

    return mismatches


def formatComparison(old, new):
    """ A short table of the platepar on the station and the new one.

    Arguments:
        old: [Platepar] Platepar on the station, None if there is none which can be read.
        new: [Platepar] The new platepar.

    Return:
        [str] The table.
    """

    rows = [
        ("Station code", lambda pp: str(pp.station_code)),
        ("Reference time (UTC)", lambda pp: pp.time.strftime('%Y-%m-%d %H:%M:%S')),
        ("Azimuth of the centre (deg)", lambda pp: "{:.3f}".format(pp.az_centre)),
        ("Altitude of the centre (deg)", lambda pp: "{:.3f}".format(pp.alt_centre)),
        ("Rotation from horizon (deg)", lambda pp: "{:.3f}".format(pp.rotation_from_horiz)),
        ("Scale (arcmin/px)", lambda pp: "{:.4f}".format(60.0/pp.F_scale)),
        ("Field of view (deg)", lambda pp: "{:.1f} x {:.1f}".format(pp.fov_h, pp.fov_v)),
        ("Distortion model", lambda pp: str(pp.distortion_type)),
        ("Photometric offset (mag)", lambda pp: "{:.2f}".format(pp.mag_lev)),
        ("Number of stars", lambda pp: str(len(pp.star_list or []))),
    ]

    lines = ["{:<30s}{:<24s}{:s}".format("", "On the station", "New")]
    for name, value in rows:
        lines.append("{:<30s}{:<24s}{:s}".format(name, '-' if old is None else value(old), value(new)))

    if old is not None:
        lines.append("The centres of the two are {:.3f} deg apart.".format(angularSeparationDeg(
            old.az_centre, old.alt_centre, new.az_centre, new.alt_centre)))

    return "\n".join(lines)


def describeUse(config):
    """ When the station starts to use the platepar and what can replace it (see the start of this module).

    Arguments:
        config: [Config] Configuration of the station.

    Return:
        [str] Text for the user.
    """

    lines = ["When the station uses it:",
        "- At the end of the night, when the night is processed. A running station needs no restart, and the "
        "night being captured is already reduced with it.",
        "- If the station is processing a night right now, it goes on with the old platepar and may write that "
        "one back at the end. Check it later with --dry-run in that case, and send the platepar again.",
        "- After every night with a good calibration the station writes its refined pointing into this file."]

    if config.auto_calibration and (not config.auto_calibration_dry_run):
        lines.append("- The automatic calibration is on at this station, it can replace the platepar with its "
                     "own fit.")

    lines.append("- If a platepar for this station is waiting on the server ({:s}), the station downloads it at "
        "the start of the next capture or processing and it replaces this one.".format(
            config.platepar_remote_name))

    return "\n".join(lines)



### The tool ###

def sendPlatepar(sftp, data, platepar, config_path=None, allowed=(), assume_yes=False, dry_run=False):
    """ Check a platepar against a station, show the comparison, ask, and send it.

    Arguments:
        sftp: [paramiko.SFTPClient] Connection handle.
        data: [bytes] Content of the platepar file, sent as it is.
        platepar: [Platepar] The same platepar, loaded.

    Keyword arguments:
        config_path: [str] Path of the .config on the station or its folder. None to try the usual folders.
        allowed: [list] Checks (see CHECKS) which are allowed to fail. None are by default.
        assume_yes: [bool] Do not ask for the confirmation. False by default.
        dry_run: [bool] Only check and compare, write nothing. False by default.

    Return:
        [bool] False if the user said no, True otherwise.
    """

    config_path = findRemoteConfig(sftp, config_path, platepar.station_code)
    config = readRemoteConfig(sftp, config_path)
    platepar_path = posixpath.join(posixpath.dirname(config_path), config.platepar_name)
    print("Station {:s}, config {:s}".format(config.stationID, config_path))


    ### Check the platepar against the .config of the station ###

    refused = []
    for check, message in findMismatches(platepar, config):

        if check not in allowed:
            refused.append("- {:s} (--allow {:s})".format(message, check))
            continue

        print("WARNING: {:s}{:s}".format(message,
            ". The station will not use this platepar" if check in CHECKS_OF_STATION else ""))

    if refused:
        raise SendError("The platepar does not match the station, nothing was sent. The option in brackets sends "
                        "it anyway:\n{:s}".format("\n".join(refused)))


    ### Compare it with the platepar on the station ###

    # Replace the file a link points to, not the link
    try:
        if stat.S_ISLNK(sftp.lstat(platepar_path).st_mode):
            platepar_path = sftp.normalize(platepar_path)
    except IOError as e:
        if e.errno != errno.ENOENT:
            raise

    old_data = readRemoteFile(sftp, platepar_path)

    old_platepar = None
    if old_data is None:
        print("The station has no platepar ({:s})".format(platepar_path))

    else:
        attributes = sftp.stat(platepar_path)
        print("Platepar on the station: {:s}, written {:%Y-%m-%d %H:%M:%S} UTC".format(platepar_path,
            datetime.datetime(1970, 1, 1) + datetime.timedelta(seconds=attributes.st_mtime or 0)))

        if old_data == data:
            print("The station already has this platepar, there is nothing to do.")
            return True

        try:
            old_platepar = loadPlatepar(old_data)
        except SendError as e:
            print("WARNING: the platepar on the station is {:s}".format(str(e)))

    print("\n{:s}\n".format(formatComparison(old_platepar, platepar)))


    ### Ask and send ###

    if dry_run:
        print("Dry run, nothing was written.")
        return True

    if not assume_yes:

        # Without anybody to answer, the answer is no
        try:
            answer = input("Send the new platepar to the station? [y/N] ")
        except EOFError:
            answer = ''

        if answer.strip().lower() not in ('y', 'yes'):
            print("Nothing was sent.")
            return False

    # The first platepar of a station gets the owner and the permissions of the .config
    reference = sftp.stat(config_path if old_data is None else platepar_path)
    backup_path = installRemotePlatepar(sftp, platepar_path, data, old_data, reference)

    print("The platepar was sent and checked: {:s}".format(platepar_path))
    if backup_path is not None:
        print("The old one is in {:s}".format(backup_path))
    print("\n{:s}".format(describeUse(config)))

    return True


def fetchPlatepar(sftp, local_path, config_path=None):
    """ Save the platepar of a station on this computer.

    Arguments:
        sftp: [paramiko.SFTPClient] Connection handle.
        local_path: [str] File to write. It must not exist.

    Keyword arguments:
        config_path: [str] Path of the .config on the station or its folder. None to try the usual folder.
    """

    config_path = findRemoteConfig(sftp, config_path)
    config = readRemoteConfig(sftp, config_path)
    platepar_path = posixpath.join(posixpath.dirname(config_path), config.platepar_name)

    data = readRemoteFile(sftp, platepar_path)
    if data is None:
        raise SendError("Station {:s} has no platepar ({:s})".format(config.stationID, platepar_path))

    # Never write over a file on this computer
    with open(local_path, 'xb') as f:
        f.write(data)

    print("Station {:s}: {:s} saved to {:s}".format(config.stationID, platepar_path, local_path))


def main(args=None):
    """ Run the tool.

    Keyword arguments:
        args: [list] Command line arguments. None by default, for those of the program.

    Return:
        [int] Exit code: 0 on success, 1 if the platepar was not sent.
    """

    arg_parser = argparse.ArgumentParser(description="""Send a platepar to a station over SSH. It is checked \
against the .config of the station and compared with the platepar there, and sent after a confirmation. The old \
platepar is kept on the station.""", epilog="""The host key of the station has to be in ~/.ssh/known_hosts \
(connect once with ssh). ~/.ssh/config is not read. The station uses the platepar when it processes the next \
night, without a restart. Do not send one while it is processing a night, and note that a platepar waiting on \
the server replaces it.""")

    arg_parser.add_argument('platepar', metavar='PLATEPAR', type=str,
        help="Platepar file to send. With --fetch, the file to write.")

    arg_parser.add_argument('station', metavar='USER@HOST[:PORT][:PATH]', type=str,
        help="""The station, and the path of its .config or the folder with it. By default the .config is taken \
from ~/{:s}/<station code of the platepar>, or from ~/{:s}.""".format(STATIONS_DIR, RMS_DIR))

    arg_parser.add_argument('-p', '--port', metavar='PORT', type=int, help="SSH port. 22 by default.")

    arg_parser.add_argument('-i', '--identity', metavar='KEY_FILE', type=str,
        help="SSH private key to try first. By default the SSH agent and the keys in ~/.ssh are tried, then "
             "the password is asked for.")

    arg_parser.add_argument('-t', '--timeout', metavar='SECONDS', type=float, default=30,
        help="Longest wait for a reply of the station. 30 s by default.")

    arg_parser.add_argument('-y', '--yes', action="store_true", help="Send without asking, for scripts.")

    arg_parser.add_argument('-n', '--dry-run', action="store_true",
        help="Check and compare the platepar, but write nothing.")

    arg_parser.add_argument('--allow', metavar='CHECK', action='append', choices=CHECKS, default=[],
        help="Send the platepar although this check fails: {:s}. Can be repeated.".format(", ".join(CHECKS)))

    arg_parser.add_argument('--fetch', action="store_true",
        help="Save the platepar of the station to PLATEPAR instead. An existing file is not overwritten.")

    cml_args = arg_parser.parse_args(args)

    if not cml_args.timeout > 0:
        arg_parser.error("the timeout has to be positive")

    if cml_args.fetch and (cml_args.yes or cml_args.dry_run or cml_args.allow):
        arg_parser.error("--fetch writes nothing on the station, it can't be used with --yes, --dry-run or "
                         "--allow")

    # The errors of the connection are reported below, without the messages of the SSH library
    logging.getLogger('paramiko').setLevel(logging.CRITICAL)

    ssh = None
    try:
        username, hostname, port, config_path = parseTarget(cml_args.station, port=cml_args.port)

        # Check the local file before the station is contacted
        if cml_args.fetch:
            if os.path.exists(cml_args.platepar):
                raise SendError("{:s} already exists".format(cml_args.platepar))

        else:
            with open(cml_args.platepar, 'rb') as f:
                data = f.read()

            try:
                platepar = loadPlatepar(data)
            except SendError as e:
                raise SendError("{:s} is {:s}".format(cml_args.platepar, str(e)))

        ssh, sftp = connectStation(username, hostname, port, key_file=cml_args.identity,
                                   timeout=cml_args.timeout)

        if cml_args.fetch:
            fetchPlatepar(sftp, cml_args.platepar, config_path=config_path)
            return 0

        done = sendPlatepar(sftp, data, platepar, config_path=config_path, allowed=cml_args.allow,
                            assume_yes=cml_args.yes, dry_run=cml_args.dry_run)

        return 0 if done else 1

    except SendError as e:
        print("ERROR: {:s}".format(str(e)), file=sys.stderr)

    except (EOFError, OSError, paramiko.SSHException) as e:
        print("ERROR: {!r}. Nothing was changed on the station.".format(e), file=sys.stderr)

    except KeyboardInterrupt:
        print("\nStopped, nothing was changed on the station.", file=sys.stderr)

    finally:
        if ssh is not None:
            ssh.close()

    return 1



if __name__ == "__main__":

    sys.exit(main())
