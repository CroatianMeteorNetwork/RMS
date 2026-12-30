""" Open a night archive (*.tar.bz2) as if it was a night folder: the archive is extracted into a temporary folder,
    and everything saved into that folder is copied next to the archive before the folder is removed.
"""

from __future__ import print_function, division, absolute_import

import atexit
import errno
import ntpath
import os
import re
import shutil
import signal
import tarfile
import tempfile
import threading

from RMS.Formats.FFfile import validFFName
from RMS.Formats.FRbin import validFRName


# Extension of the night archives
ARCHIVE_SUFFIX = ".tar.bz2"

# The two halves of a night uploaded as a split pair (see RMS.ArchiveDetections.archiveDetections). The images are
#   in one, CALSTARS and the products derived from the night only in the other
SPLIT_PARTNERS = {"_imgdata": "_metadata", "_metadata": "_imgdata"}

# The archives which are open now
_OPEN_ARCHIVES = []


class NightArchiveError(Exception):
    """ The archive cannot be opened, the message is meant for the user. """


def isNightArchive(path):
    """ Check if the path is an archive which can be opened in place of a night folder.

    Arguments:
        path: [str] Path to a file or a folder.

    Return:
        [bool] True for an existing *.tar.bz2 file.
    """

    return path.lower().endswith(ARCHIVE_SUFFIX) and os.path.isfile(path)


def splitArchiveName(archive_path):
    """ Split the name of an archive into the name of the night and the kind of the archive.

    Arguments:
        archive_path: [str] Path to the archive.

    Return:
        (night_name, kind): [tuple of str] The kind is "_detected", "_imgdata", "_metadata", or empty for an
            archive with any other name.
    """

    name = os.path.basename(archive_path)[:-len(ARCHIVE_SUFFIX)]
    match = re.match(r"(.+)(_detected|_imgdata|_metadata)$", name)

    return match.groups() if match else (name, "")


def findSplitPartner(archive_path):
    """ Find the other archive of a split pair next to the given one.

    Arguments:
        archive_path: [str] Path to the archive.

    Return:
        [str] Path to the other archive, None if there is none (or the archive is not one of a pair).
    """

    night_name, kind = splitArchiveName(archive_path)
    if kind not in SPLIT_PARTNERS:
        return None

    partner_path = os.path.join(os.path.dirname(archive_path), night_name + SPLIT_PARTNERS[kind] + ARCHIVE_SUFFIX)

    return partner_path if os.path.isfile(partner_path) else None


def memberParts(name):
    """ Split the name of an archive member into path components, refusing names which lead out of the folder.

    The tarfile extraction filters do this only on newer Python versions, so the names are checked here.

    Arguments:
        name: [str] Name of the member.

    Return:
        parts: [list of str] Path components, empty for the top folder itself.
    """

    # Take both kinds of separators, an archive can be opened on any system
    name_unix = name.replace("\\", "/")
    parts = [part for part in name_unix.split("/") if part not in ("", ".")]

    # An absolute path, a step up, or a drive letter (which resets a joined path on Windows)
    if name_unix.startswith("/") or (".." in parts) or any(ntpath.splitdrive(part)[0] for part in parts):
        raise NightArchiveError("it has a file which would be written outside of the folder: {:s}".format(name))

    return parts


def extractArchive(archive_path, dir_path):
    """ Extract the regular files of an archive into a folder. Files which are already there are kept.

    Links and special files are skipped, so nothing can be written through a link. RMS puts none into its archives.

    Arguments:
        archive_path: [str] Path to the archive.
        dir_path: [str] Path to an existing folder.
    """

    # The files of the archive extracted before this one
    existing = set(listFiles(dir_path))

    try:
        with tarfile.open(archive_path, "r:bz2") as tar:

            for member in tar:

                parts = memberParts(member.name)
                if (not parts) or member.isdir():
                    continue

                if not member.isfile():
                    print("Skipping {:s}, it is not a regular file".format(member.name))
                    continue

                if os.path.join(*parts) in existing:
                    continue

                # Write the content only: the owner, permissions and times in the archive are not needed
                file_path = os.path.join(dir_path, *parts)
                if not os.path.isdir(os.path.dirname(file_path)):
                    os.makedirs(os.path.dirname(file_path))

                with open(file_path, "wb") as f:
                    shutil.copyfileobj(tar.extractfile(member), f, 1024*1024)

    except (tarfile.TarError, EOFError, OSError) as e:

        # An error of the system (full disk, no permission) has a number, one of the decompression does not
        if getattr(e, "errno", None) is not None:

            message = str(e)
            if e.errno in (errno.ENOSPC, getattr(errno, "EDQUOT", None)):
                message = "there is not enough space in {:s}. Free some space, or set the TMPDIR environment " \
                    "variable to a folder on a larger disk".format(tempfile.gettempdir())

            raise NightArchiveError(message)

        raise NightArchiveError("it is damaged or incomplete ({:s})".format(str(e)))


def listFiles(dir_path):
    """ List all files in a folder and its subfolders, with what is needed to notice that they changed.

    Arguments:
        dir_path: [str] Path to the folder.

    Return:
        files: [dict] Path relative to the folder: (size, modification time).
    """

    files = {}
    for root, _, names in os.walk(dir_path):
        for name in names:
            file_path = os.path.join(root, name)

            # A temporary file can be gone by now
            try:
                stat = os.stat(file_path)
            except OSError:
                continue

            files[os.path.relpath(file_path, dir_path)] = (stat.st_size, stat.st_mtime_ns)

    return files


class NightArchive(object):
    def __init__(self, archive_path):
        """ A night archive extracted into a temporary folder. If one of a split pair is given and the other one is
            next to it, both are extracted.

        Files which are saved or changed in the temporary folder are copied by keepSavedFiles into a new folder next
        to the archive (in the home folder if that is not possible), made when the first file is saved. An existing
        folder is never used, so files saved earlier are not overwritten. The archive is never changed.

        Arguments:
            archive_path: [str] Path to the archive.
        """

        self.archive_path = os.path.abspath(archive_path)
        self.night_name, kind = splitArchiveName(self.archive_path)

        # The folder with the saved files, None until a file is saved
        self.results_dir = None

        # Files at the time they were extracted or last copied, None until the extraction is done
        self.known_files = None

        # Only the process which opened the archive cleans up, not its forked children
        self.pid = os.getpid()

        partner_path = findSplitPartner(self.archive_path)

        # There is nothing to show without the images
        if (kind == "_metadata") and (partner_path is None):
            raise NightArchiveError("Cannot open {:s}: it has no FF files. Put the _imgdata archive of the same "
                "night next to it.".format(self.archive_path))

        if (kind == "_imgdata") and (partner_path is None):
            print("The _metadata archive of the night is not next to the _imgdata archive, so there is no list of "
                "detected stars (CALSTARS)")

        try:
            self.temp_dir = tempfile.mkdtemp(prefix="skyfit2_")
        except OSError as e:
            raise NightArchiveError("Cannot make a temporary folder: {:s}".format(str(e)))

        _OPEN_ARCHIVES.append(self)

        # Extract the given archive first, so its files are used if the two differ
        try:
            for path in [self.archive_path] + ([partner_path] if partner_path is not None else []):
                print("Extracting {:s} ...".format(path))
                try:
                    extractArchive(path, self.temp_dir)
                except NightArchiveError as e:
                    raise NightArchiveError("Cannot open {:s}: {:s}".format(path, str(e)))

            self.dir_path = self.findNightFolder()

            # A night without detections is archived without FF files
            if (kind != "") and not any(validFFName(name) or validFRName(name) for name in os.listdir(self.dir_path)):
                raise NightArchiveError("Cannot open {:s}: it has no FF or FR files.".format(self.archive_path))

        # Leave nothing behind, also if interrupted from the keyboard
        except BaseException:
            self.close()
            raise

        self.known_files = listFiles(self.dir_path)


    def findNightFolder(self):
        """ Find the folder with the extracted files: the temporary folder, or the only folder in it if the archive
            was made with the night folder itself.

        Return:
            [str] Path to the folder.
        """

        dir_path = self.temp_dir
        names = os.listdir(dir_path)
        while (len(names) == 1) and os.path.isdir(os.path.join(dir_path, names[0])):
            dir_path = os.path.join(dir_path, names[0])
            names = os.listdir(dir_path)

        return dir_path


    def makeResultsDir(self):
        """ Make a new folder for the saved files. """

        # A name with underscores would look like a night folder to the clean-up of old data on a station, which
        #   would in time delete it (see RMS.DeleteOldObservations.getNightDirs)
        name = "SkyFit2-" + self.night_name.replace("_", "-")

        error = None
        for parent_dir in (os.path.dirname(self.archive_path), os.path.expanduser("~")):

            # Take the first name which is free
            number = 1
            while True:
                results_dir = os.path.join(parent_dir, name + ("-{:d}".format(number) if number > 1 else ""))
                try:
                    os.mkdir(results_dir)
                    self.results_dir = results_dir
                    return None

                except OSError as e:
                    if not os.path.lexists(results_dir):
                        error = e
                        break

                number += 1

        raise error


    def keepSavedFiles(self):
        """ Copy the files which were saved or changed since the last call out of the temporary folder.

        Return:
            (copied, errors): [tuple of lists of str] Names of the copied files, and messages about those which could
                not be copied (they are tried again on the next call).
        """

        copied, errors = [], []

        # Nothing can be saved before the archive is extracted
        if self.known_files is None:
            return copied, errors

        for name, file_state in sorted(listFiles(self.dir_path).items()):

            if self.known_files.get(name) == file_state:
                continue

            part_path = None
            try:
                if self.results_dir is None:
                    self.makeResultsDir()

                file_path = os.path.join(self.results_dir, name)
                if not os.path.isdir(os.path.dirname(file_path)):
                    os.makedirs(os.path.dirname(file_path))

                # Replace an earlier copy only when the new one is complete
                part_path = file_path + ".part"
                shutil.copyfile(os.path.join(self.dir_path, name), part_path)
                os.replace(part_path, file_path)

            except OSError as e:

                # Leave no incomplete copy behind
                if (part_path is not None) and os.path.isfile(part_path):
                    os.remove(part_path)

                errors.append("{:s}: {:s}".format(name, str(e)))
                continue

            # The state before the copy, so a file which was still being written is copied again
            self.known_files[name] = file_state
            copied.append(name)

        return copied, errors


    def close(self):
        """ Copy the saved files and remove the temporary folder. It is kept if a file could not be copied.

        Return:
            errors: [list of str] Messages about the files which could not be copied.
        """

        if (self not in _OPEN_ARCHIVES) or (self.pid != os.getpid()):
            return []

        _, errors = self.keepSavedFiles()
        _OPEN_ARCHIVES.remove(self)

        if errors:
            errors.append("The files are still in {:s}, copy them from there".format(self.dir_path))
            print("Files saved in SkyFit2 could not be copied:\n  " + "\n  ".join(errors))
            return errors

        if self.results_dir is not None:
            print("The files saved from {:s} are in: {:s}".format(os.path.basename(self.archive_path),
                self.results_dir))

        shutil.rmtree(self.temp_dir, ignore_errors=True)
        if os.path.exists(self.temp_dir):
            print("The temporary folder could not be removed: {:s}".format(self.temp_dir))

        return []


def findOpenArchive(dir_path):
    """ Find the open archive which was extracted into the given folder.

    Arguments:
        dir_path: [str] Path to a folder.

    Return:
        [NightArchive] The archive, None if the folder is an ordinary one.
    """

    for archive in _OPEN_ARCHIVES:
        if (archive.known_files is not None) and (os.path.abspath(dir_path) == os.path.abspath(archive.dir_path)):
            return archive

    return None


def closeArchives(keep_dir=None):
    """ Close the open archives (see NightArchive.close).

    Keyword arguments:
        keep_dir: [str] The archive extracted into this folder stays open. None by default.

    Return:
        errors: [list of str] Messages about the saved files which could not be copied.
    """

    keep_archive = findOpenArchive(keep_dir) if keep_dir is not None else None

    errors = []
    for archive in list(_OPEN_ARCHIVES):
        if archive is not keep_archive:
            errors += archive.close()

    return errors


def _closeOnSignal(signum, frame):
    """ Close the archives when the program is told to end, then end the way it would have without this. """

    closeArchives()
    signal.signal(signum, signal.SIG_DFL)
    os.kill(os.getpid(), signum)


def openNightArchive(archive_path):
    """ Extract a night archive into a temporary folder, which is removed when the program ends or when the archive
        is closed (see NightArchive).

    Arguments:
        archive_path: [str] Path to the archive.

    Return:
        [NightArchive] The archive, its dir_path is the folder to open. NightArchiveError is raised if the archive
            cannot be opened.
    """

    # Python does not run the exit functions when it is ended by a signal (kill, a closed terminal)
    if threading.current_thread() is threading.main_thread():
        for name in ("SIGTERM", "SIGHUP"):
            signum = getattr(signal, name, None)
            if (signum is not None) and (signal.getsignal(signum) == signal.SIG_DFL):
                signal.signal(signum, _closeOnSignal)

    return NightArchive(archive_path)


# Runs on a normal exit and after an error
atexit.register(closeArchives)
