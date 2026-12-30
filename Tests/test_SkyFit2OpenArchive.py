"""
Tests of opening a night archive (*.tar.bz2) in SkyFit2: the extraction into a temporary folder
(RMS.Routines.NightArchive), and the files saved from it, which have to outlive that folder.

The archives are small synthetic ones, except in the tests of the SkyFit2 window, which run offscreen on the example
station AU000A and are skipped when Qt is not available.
"""

import errno
import io
import os
import signal
import subprocess
import sys
import tarfile
import tempfile
import time

import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from RMS.DeleteOldObservations import getNightDirs
from RMS.Routines import NightArchive


REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATIONS_ARCHIVE = os.path.join(REPO_DIR, "Tests", "ExampleStationData", "stations.tar.bz2")

NIGHT = "XX0001_20261122_224710_123456"
FF_NAME = "FF_XX0001_20261122_224720_000_0000256.fits"

# What the archives of a night hold: the calibration files are in both of a split pair, CALSTARS only in _metadata
CALIBRATION = {".config": b"config", "platepar_cmn2010.cal": b"platepar", "mask.bmp": b"mask"}
IMGDATA = dict(CALIBRATION, **{FF_NAME: b"image"})
METADATA = dict(CALIBRATION, **{"CALSTARS_XX0001.txt": b"stars"})


@pytest.fixture(autouse=True)
def tempRoot(tmp_path, monkeypatch):
    """ Make the temporary folders in a folder of the test, close the archives and restore the signals after it. """

    temp_root = tmp_path/"temp"
    temp_root.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(temp_root))

    # The home folder is where the saved files go when the folder of the archive cannot be written into
    home_dir = tmp_path/"home"
    home_dir.mkdir()
    monkeypatch.setenv("HOME", str(home_dir))
    monkeypatch.setenv("USERPROFILE", str(home_dir))

    handlers = {name: signal.getsignal(getattr(signal, name)) for name in ("SIGTERM", "SIGHUP")
                if hasattr(signal, name)}

    yield temp_root

    NightArchive.closeArchives()
    for name, handler in handlers.items():
        signal.signal(getattr(signal, name), handler)


def writeArchive(path, files, extra_members=()):
    """ Write a synthetic archive, with the names stored the way RMS.Misc.archiveDir does it.

    Arguments:
        path: [Path] Path to the archive.
        files: [dict] File name: content (bytes).

    Keyword arguments:
        extra_members: [list] TarInfo of members without content (links), added after the files.

    Return:
        [str] Path to the archive.
    """

    path.parent.mkdir(exist_ok=True)

    with tarfile.open(str(path), "w:bz2") as tar:
        for name, content in files.items():
            info = tarfile.TarInfo(name if (os.path.isabs(name) or name.startswith("..")) else "./" + name)
            info.size = len(content)
            tar.addfile(info, io.BytesIO(content))

        for info in extra_members:
            tar.addfile(info)

    return str(path)


def readFolder(dir_path):
    """ Read all files of a folder.

    Arguments:
        dir_path: [str or Path] Path to the folder.

    Return:
        [dict] Path relative to the folder: content (bytes).
    """

    files = {}
    for name in NightArchive.listFiles(str(dir_path)):
        with open(os.path.join(str(dir_path), name), "rb") as f:
            files[name] = f.read()

    return files


def saveFile(archive, name, content):
    """ Write a file into the folder of an open archive, as SkyFit2 does when something is saved. """

    with open(os.path.join(archive.dir_path, name), "wb") as f:
        f.write(content)


### Extraction ###

def testDetectedArchiveIsExtractedAndRemoved(tmp_path, tempRoot):
    """ The folder has the files of the archive, nothing is copied if nothing was saved, and the folder is gone after
        closing. """

    files = dict(IMGDATA, **METADATA)
    path = writeArchive(tmp_path/"night"/(NIGHT + "_detected.tar.bz2"), files)
    assert NightArchive.isNightArchive(path)

    archive = NightArchive.openNightArchive(path)
    assert readFolder(archive.dir_path) == files
    assert NightArchive.findOpenArchive(archive.dir_path) is archive

    assert archive.keepSavedFiles() == ([], [])
    assert NightArchive.closeArchives() == []
    assert os.listdir(str(tempRoot)) == []
    assert os.listdir(str(tmp_path/"night")) == [NIGHT + "_detected.tar.bz2"]
    assert NightArchive.findOpenArchive(archive.dir_path) is None


def testArchiveWithTheNightFolder(tmp_path):
    """ An archive made with the night folder in it opens that folder. """

    path = writeArchive(tmp_path/"a"/"night.tar.bz2", {NIGHT + "/" + name: data for name, data in IMGDATA.items()})

    archive = NightArchive.openNightArchive(path)
    assert os.path.basename(archive.dir_path) == NIGHT
    assert readFolder(archive.dir_path) == IMGDATA


@pytest.mark.parametrize("opened, other", [("_imgdata", "_metadata"), ("_metadata", "_imgdata")])
def testSplitPairIsExtractedTogether(tmp_path, opened, other):
    """ Either one of a split pair opens both, and a file which differs is taken from the opened one. """

    contents = {"_imgdata": dict(IMGDATA), "_metadata": dict(METADATA)}
    contents[other]["platepar_cmn2010.cal"] = b"platepar of the other archive"
    for kind, files in contents.items():
        writeArchive(tmp_path/"night"/(NIGHT + kind + ".tar.bz2"), files)

    # The archive of another night is left alone
    writeArchive(tmp_path/"night"/("XX0001_20261123_224710_123456" + other + ".tar.bz2"), {"other.txt": b"x"})

    archive = NightArchive.openNightArchive(str(tmp_path/"night"/(NIGHT + opened + ".tar.bz2")))
    assert readFolder(archive.dir_path) == dict(IMGDATA, **METADATA)


def testImagesWithoutMetadataOpen(tmp_path):
    """ The image half of a pair opens on its own, it has the images and the calibration files. """

    path = writeArchive(tmp_path/"night"/(NIGHT + "_imgdata.tar.bz2"), IMGDATA)
    assert readFolder(NightArchive.openNightArchive(path).dir_path) == IMGDATA


@pytest.mark.parametrize("kind, message", [("_metadata", "_imgdata archive"), ("_detected", "no FF or FR files")])
def testArchiveWithoutImages(tmp_path, tempRoot, kind, message):
    """ The metadata half on its own, and a night without detections, have nothing to show and the user is told. """

    path = writeArchive(tmp_path/"night"/(NIGHT + kind + ".tar.bz2"), METADATA)

    with pytest.raises(NightArchive.NightArchiveError, match=message):
        NightArchive.openNightArchive(path)

    assert os.listdir(str(tempRoot)) == []


@pytest.mark.parametrize("name", ["../evil.txt", "sub/../../evil.txt", "/evil.txt", "..\\evil.txt", "C:\\evil.txt",
                                  "sub/C:evil.txt", "\\\\server\\share\\evil.txt"])
def testMemberOutsideOfTheFolder(tmp_path, tempRoot, name):
    """ An archive with a file which would land outside of the folder is refused, and nothing is left. """

    path = tmp_path/"night"/(NIGHT + "_detected.tar.bz2")
    path.parent.mkdir()
    with tarfile.open(str(path), "w:bz2") as tar:
        info = tarfile.TarInfo(name)
        info.size = 4
        tar.addfile(info, io.BytesIO(b"evil"))

    with pytest.raises(NightArchive.NightArchiveError, match="outside of the folder"):
        NightArchive.openNightArchive(str(path))

    assert os.listdir(str(tempRoot)) == []
    assert not [name for name in readFolder(tmp_path) if "evil" in name]


@pytest.mark.parametrize("link_type", [tarfile.SYMTYPE, tarfile.LNKTYPE])
def testNothingIsWrittenThroughALink(tmp_path, link_type):
    """ Links are skipped, so a file stored below a link to a folder outside stays in the extracted folder. """

    outside = tmp_path/"outside"
    outside.mkdir()

    link = tarfile.TarInfo("link")
    link.type = link_type
    link.linkname = str(outside)

    path = tmp_path/"night"/(NIGHT + "_detected.tar.bz2")
    path.parent.mkdir()
    with tarfile.open(str(path), "w:bz2") as tar:
        tar.addfile(link)
        for name in (FF_NAME, "link/file.txt"):
            info = tarfile.TarInfo(name)
            info.size = 4
            tar.addfile(info, io.BytesIO(b"data"))

    archive = NightArchive.openNightArchive(str(path))
    assert os.listdir(str(outside)) == []
    assert readFolder(archive.dir_path) == {FF_NAME: b"data", os.path.join("link", "file.txt"): b"data"}


@pytest.mark.parametrize("damage", ["truncated", "truncated end", "flipped", "empty", "not an archive"])
def testDamagedArchive(tmp_path, tempRoot, damage):
    """ A damaged or incomplete archive gives a message with its name, and nothing is left. """

    # Random data, so the archive is several compressed blocks long
    path = writeArchive(tmp_path/"night"/(NIGHT + "_detected.tar.bz2"), {FF_NAME: os.urandom(2500000)})
    with open(path, "rb") as f:
        data = f.read()

    middle = len(data)//2
    data = {"truncated": data[:middle], "truncated end": data[:-1000], "empty": b"", "not an archive": b"text"*1000,
            "flipped": data[:middle] + bytes([data[middle] ^ 255]) + data[middle + 1:]}[damage]
    with open(path, "wb") as f:
        f.write(data)

    with pytest.raises(NightArchive.NightArchiveError, match="damaged or incomplete") as e:
        NightArchive.openNightArchive(path)

    assert path in str(e.value)
    assert os.listdir(str(tempRoot)) == []


def testFullDisk(tmp_path, tempRoot, monkeypatch):
    """ A full disk gives a message which tells where the space is needed, and nothing is left. """

    path = writeArchive(tmp_path/"night"/(NIGHT + "_detected.tar.bz2"), IMGDATA)

    def copyfileobj(*args):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(NightArchive.shutil, "copyfileobj", copyfileobj)

    with pytest.raises(NightArchive.NightArchiveError, match="not enough space") as e:
        NightArchive.openNightArchive(path)

    assert (str(tempRoot) in str(e.value)) and ("TMPDIR" in str(e.value))
    assert os.listdir(str(tempRoot)) == []


### Saved files ###

def testSavedFilesAreKeptNextToTheArchive(tmp_path, tempRoot):
    """ New and changed files, also in subfolders, end up next to the archive, which does not change. """

    path = writeArchive(tmp_path/"night"/(NIGHT + "_detected.tar.bz2"), IMGDATA)
    with open(path, "rb") as f:
        archive_data = f.read()

    archive = NightArchive.openNightArchive(path)
    saveFile(archive, "platepar_cmn2010.cal", b"refitted platepar")
    saveFile(archive, "skyFitMR_latest.state", b"state")
    assert archive.keepSavedFiles() == (["platepar_cmn2010.cal", "skyFitMR_latest.state"], [])
    assert archive.keepSavedFiles() == ([], [])

    # Saved again, and a file in a new folder saved just before the end
    saveFile(archive, "platepar_cmn2010.cal", b"refitted platepar, again")
    os.mkdir(os.path.join(archive.dir_path, "ASTRA_Kalman_Results"))
    saveFile(archive, os.path.join("ASTRA_Kalman_Results", "picks.csv"), b"picks")
    assert NightArchive.closeArchives() == []

    assert os.path.dirname(archive.results_dir) == str(tmp_path/"night")
    assert readFolder(archive.results_dir) == {
        "platepar_cmn2010.cal": b"refitted platepar, again", "skyFitMR_latest.state": b"state",
        os.path.join("ASTRA_Kalman_Results", "picks.csv"): b"picks"}

    with open(path, "rb") as f:
        assert f.read() == archive_data
    assert os.listdir(str(tempRoot)) == []


def testEarlierSavedFilesAreNotOverwritten(tmp_path):
    """ Every time the archive is opened, the saved files go into a new folder. """

    path = writeArchive(tmp_path/"night"/(NIGHT + "_detected.tar.bz2"), IMGDATA)

    results_dirs = []
    for content in (b"first", b"second"):
        archive = NightArchive.openNightArchive(path)
        saveFile(archive, "platepar_cmn2010.cal", content)
        NightArchive.closeArchives()
        results_dirs.append(archive.results_dir)

    assert [readFolder(dir_path) for dir_path in results_dirs] == [
        {"platepar_cmn2010.cal": b"first"}, {"platepar_cmn2010.cal": b"second"}]


def testSavedFilesAreNotTakenForANight(tmp_path):
    """ The clean-up of old data on a station does not take the folder with the saved files for a night folder. """

    path = writeArchive(tmp_path/"ArchivedFiles"/(NIGHT + "_detected.tar.bz2"), IMGDATA)
    (tmp_path/"ArchivedFiles"/NIGHT).mkdir()

    archive = NightArchive.openNightArchive(path)
    saveFile(archive, "platepar_cmn2010.cal", b"refitted platepar")
    NightArchive.closeArchives()

    assert os.path.isdir(archive.results_dir)
    assert getNightDirs(str(tmp_path/"ArchivedFiles"), "XX0001") == [NIGHT]


def failingMkdir(monkeypatch, parent_dirs):
    """ Let os.mkdir fail in the given folders, like in folders which cannot be written into (the tests can run as
        root, for which the permissions do not matter). """

    mkdir = os.mkdir

    def _mkdir(path, *args, **kwargs):
        if os.path.dirname(str(path)) in parent_dirs:
            raise PermissionError(errno.EACCES, "Permission denied", str(path))
        return mkdir(path, *args, **kwargs)

    monkeypatch.setattr(os, "mkdir", _mkdir)


def testReadOnlyArchiveFolder(tmp_path, tempRoot, monkeypatch):
    """ If the folder of the archive cannot be written into, the saved files go to the home folder. """

    path = writeArchive(tmp_path/"night"/(NIGHT + "_detected.tar.bz2"), IMGDATA)
    archive = NightArchive.openNightArchive(path)
    saveFile(archive, "platepar_cmn2010.cal", b"refitted platepar")

    failingMkdir(monkeypatch, [str(tmp_path/"night")])
    assert NightArchive.closeArchives() == []

    assert os.path.dirname(archive.results_dir) == str(tmp_path/"home")
    assert readFolder(archive.results_dir) == {"platepar_cmn2010.cal": b"refitted platepar"}
    assert os.listdir(str(tempRoot)) == []


def testTemporaryFolderStaysIfFilesCannotBeCopied(tmp_path, monkeypatch):
    """ If the saved files cannot be copied anywhere, the temporary folder stays and the user is told where it is. """

    path = writeArchive(tmp_path/"night"/(NIGHT + "_detected.tar.bz2"), IMGDATA)
    archive = NightArchive.openNightArchive(path)
    saveFile(archive, "platepar_cmn2010.cal", b"refitted platepar")

    failingMkdir(monkeypatch, [str(tmp_path/"night"), str(tmp_path/"home")])
    errors = NightArchive.closeArchives()

    assert "platepar_cmn2010.cal" in errors[0]
    assert archive.dir_path in errors[-1]
    assert readFolder(archive.dir_path)["platepar_cmn2010.cal"] == b"refitted platepar"


@pytest.mark.parametrize("ending", ["normal", "error", "sigterm"])
def testProgramEnd(tmp_path, tempRoot, ending):
    """ The saved files are copied and the temporary folder is removed when the program ends, after an error, and when
        it is told to end. """

    if (ending == "sigterm") and (os.name == "nt"):
        pytest.skip("No signal handling on Windows")

    path = writeArchive(tmp_path/"night"/(NIGHT + "_detected.tar.bz2"), IMGDATA)

    script = "\n".join([
        "import os, sys, time",
        "from RMS.Routines.NightArchive import openNightArchive",
        "archive = openNightArchive(sys.argv[1])",
        "with open(os.path.join(archive.dir_path, 'platepar_cmn2010.cal'), 'w') as f: f.write('refitted')",
        "print('ready', flush=True)",
        {"normal": "sys.exit(0)", "error": "raise RuntimeError('test')", "sigterm": "time.sleep(60)"}[ending]])

    env = dict(os.environ, TMPDIR=str(tempRoot), TEMP=str(tempRoot), TMP=str(tempRoot))
    env["PYTHONPATH"] = os.pathsep.join([REPO_DIR] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    process = subprocess.Popen([sys.executable, "-c", script, path], env=env, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE)

    try:
        while process.stdout.readline().strip() not in (b"ready", b""):
            pass
        if ending == "sigterm":
            process.terminate()
        process.communicate(timeout=60)
    finally:
        if process.poll() is None:
            process.kill()

    # The exit code is the one the program has without an open archive
    assert process.returncode == {"normal": 0, "error": 1, "sigterm": -getattr(signal, "SIGTERM", 0)}[ending]
    assert os.listdir(str(tempRoot)) == []

    results_dir, = [name for name in os.listdir(str(tmp_path/"night")) if name.startswith("SkyFit2-")]
    assert readFolder(tmp_path/"night"/results_dir) == {"platepar_cmn2010.cal": b"refitted"}


### SkyFit2 window ###

@pytest.fixture(scope="module")
def skyfit2():
    """ The SkyFit2 module, with an offscreen Qt application. """

    pytest.importorskip("pyqtgraph")
    try:
        import Utils.SkyFit2 as SF
    except SystemExit:
        pytest.skip("SkyFit2 could not import its Qt dependencies")

    from pyqtgraph.Qt import QtWidgets
    SF.test_app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    return SF


@pytest.fixture(scope="module")
def stationFiles(tmp_path_factory):
    """ The files of the example station AU000A, with one mask pixel set so its mask can be recognised. """

    import cv2

    if not os.path.isfile(STATIONS_ARCHIVE):
        pytest.skip("The example station archive is missing")

    files = {}
    with tarfile.open(STATIONS_ARCHIVE, "r:bz2") as tar:
        for member in tar.getmembers():
            if member.name.startswith("Stations/AU000A/") and member.isfile():
                files[os.path.basename(member.name)] = tar.extractfile(member).read()

    # Mask the upper left corner
    ff_name = sorted(name for name in files if name.startswith("FF_"))[0]
    dir_path = str(tmp_path_factory.mktemp("ff"))
    with open(os.path.join(dir_path, ff_name), "wb") as f:
        f.write(files[ff_name])

    from RMS.Formats.FFfile import read as readFF
    import numpy as np
    mask = np.full(readFF(dir_path, ff_name).maxpixel.shape, 255, dtype=np.uint8)
    mask[:50, :100] = 0
    files["mask.bmp"] = cv2.imencode(".bmp", mask)[1].tobytes()

    return files


@pytest.fixture
def messages(skyfit2, monkeypatch):
    """ Record the message boxes of SkyFit2 instead of showing them. """

    import RMS.Routines.CustomPyqtgraphClasses as CPC
    from pyqtgraph.Qt import QtWidgets

    shown = []
    for module in (skyfit2, CPC):
        monkeypatch.setattr(module, "qmessagebox", lambda *a, **k: shown.append(k.get("message")))
    for name in ("exec", "exec_"):
        monkeypatch.setattr(QtWidgets.QMessageBox, name, lambda self: shown.append(self.text()) or 0, raising=False)

    return shown


def openTool(skyfit2, dir_path):
    """ Open SkyFit2 on a folder.

    Arguments:
        skyfit2: [module] Utils.SkyFit2.
        dir_path: [str] Path to the folder.

    Return:
        [PlateTool] The SkyFit2 window.
    """

    pt = skyfit2.PlateTool(dir_path, skyfit2.cr.loadConfigFromDirectory('.', dir_path))
    skyfit2.test_app.processEvents()

    return pt


def testSkyFit2OpensTheArchiveLikeItsFolder(skyfit2, stationFiles, messages, tmp_path, tempRoot):
    """ The config, platepar, mask and stars are those of the archive, like in the folder extracted by hand. The saved
        platepar and state are next to the archive, also after the window is closed. """

    folder = tmp_path/"by_hand"
    folder.mkdir()
    for name, content in stationFiles.items():
        (folder/name).write_bytes(content)

    path = writeArchive(tmp_path/"night"/"AU000A_20250817_100000_000000_detected.tar.bz2", stationFiles)
    pt_folder = openTool(skyfit2, str(folder))
    pt = openTool(skyfit2, NightArchive.openNightArchive(path).dir_path)

    assert pt.config.config_file_path == pt.dir_path
    assert pt.config.stationID == pt_folder.config.stationID == "AU000A"
    assert pt.platepar_file == os.path.join(pt.dir_path, os.path.basename(pt_folder.platepar_file))
    assert pt.platepar.jsonStr() == pt_folder.platepar.jsonStr()
    assert (pt.mask.img == pt_folder.mask.img).all() and (pt.mask.img[:50, :100] == 0).all()
    assert repr(pt.calstars) == repr(pt_folder.calstars) and len(pt.calstars) > 0
    assert pt.img_handle.name() == pt_folder.img_handle.name()

    # Opening alone saves nothing
    pt.keepArchiveFiles()
    assert os.listdir(str(tmp_path/"night")) == [os.path.basename(path)]

    # Save, and let the timer copy the files
    pt.platepar.RA_d += 0.1
    pt.savePlatepar()
    pt.saveState()
    archive = NightArchive.findOpenArchive(pt.dir_path)
    pt.archive_timer.setInterval(10)
    t_end = time.time() + 30
    while (archive.results_dir is None) and (time.time() < t_end):
        skyfit2.test_app.processEvents()
        time.sleep(0.01)

    saved = readFolder(archive.results_dir)
    assert sorted(saved) == sorted([os.path.basename(pt.platepar_file), "skyFitMR_latest.state"])
    assert archive.results_dir in pt.status_bar.currentMessage()

    # The File Manager shows the archive and where the files are
    text = skyfit2.CalibrationFilesDialog(pt)._station_path_label.text()
    assert ("_detected.tar.bz2" in text) and (os.path.basename(archive.results_dir) in text)

    # A file saved right before the window is closed
    pt.platepar.RA_d += 0.1
    pt.savePlatepar()
    pt.close()
    pt_folder.close()

    platepar = skyfit2.Platepar()
    platepar.read(os.path.join(archive.results_dir, os.path.basename(pt.platepar_file)), use_flat=False)
    assert platepar.RA_d == pytest.approx(pt.platepar.RA_d)
    assert os.listdir(str(tempRoot)) == []
    assert messages == []


def testFileManagerOpensAnArchive(skyfit2, stationFiles, messages, tmp_path, tempRoot):
    """ The File Manager opens archives. One which cannot be opened leaves the loaded one as it was, and the archive
        which is left is closed with its saved files copied. """

    first = writeArchive(tmp_path/"first"/"AU000A_20250817_100000_000000_detected.tar.bz2", stationFiles)
    second = writeArchive(tmp_path/"second"/"AU000A_20250818_100000_000000_detected.tar.bz2", stationFiles)
    without_config = writeArchive(tmp_path/"third"/"AU000A_20250819_100000_000000_detected.tar.bz2",
        {name: data for name, data in stationFiles.items() if not name.endswith(".config")})
    damaged = tmp_path/"damaged_detected.tar.bz2"
    damaged.write_bytes(b"text")

    folder = tmp_path/"folder"
    folder.mkdir()
    for name, content in stationFiles.items():
        (folder/name).write_bytes(content)

    # From a folder to an archive
    pt = openTool(skyfit2, str(folder))
    dlg = skyfit2.CalibrationFilesDialog(pt)
    dlg._openPath(first)
    first_dir = pt.dir_path
    assert os.path.dirname(first_dir) == str(tempRoot)
    assert messages == []

    # The open dialogs start next to the archive, not in the temporary folder
    assert dlg._openStartDir() == str(tmp_path/"first")

    # Neither a damaged archive nor one without a config changes what is loaded
    for path in (str(damaged), without_config):
        dlg._openPath(path)
        assert len(messages) == 1
        assert messages.pop()
        assert pt.dir_path == first_dir
        assert os.listdir(str(tempRoot)) == [os.path.basename(first_dir)]

    # From one archive to another
    pt.savePlatepar()
    dlg._openPath(second)
    assert os.listdir(str(tempRoot)) == [os.path.basename(pt.dir_path)]
    assert pt.dir_path != first_dir
    results_dir, = [name for name in os.listdir(str(tmp_path/"first")) if name.startswith("SkyFit2-")]
    assert list(readFolder(tmp_path/"first"/results_dir)) == ["platepar_cmn2010.cal"]

    # And back to the folder
    dlg._openPath(str(folder))
    assert pt.dir_path == str(folder)
    assert os.listdir(str(tempRoot)) == []

    pt.close()


def testEndedWhileADialogIsOpen(tmp_path, tempRoot, stationFiles):
    """ SkyFit2 can be told to end while it waits in a dialog during the loading, and removes the temporary folder. """

    if os.name == "nt":
        pytest.skip("No signal handling on Windows")
    pytest.importorskip("pyqtgraph")

    # Without a platepar SkyFit2 asks what to do
    path = writeArchive(tmp_path/"night"/"AU000A_20250817_100000_000000_detected.tar.bz2",
        {name: data for name, data in stationFiles.items() if not name.endswith(".cal")})

    script = "\n".join([
        "import runpy, sys",
        "from pyqtgraph.Qt import QtWidgets",
        "box_exec = QtWidgets.QMessageBox.exec",
        "QtWidgets.QMessageBox.exec = lambda self: print('dialog', flush=True) or box_exec(self)",
        "sys.argv = ['SkyFit2', sys.argv[1]]",
        "runpy.run_module('Utils.SkyFit2', run_name='__main__')"])
    env = dict(os.environ, TMPDIR=str(tempRoot))
    env["PYTHONPATH"] = os.pathsep.join([REPO_DIR] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    process = subprocess.Popen([sys.executable, "-c", script, path], env=env, cwd=str(tmp_path),
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    try:
        line = None
        while line not in (b"dialog", b""):
            line = process.stdout.readline()
            line = line.strip() if line else b""
            if (line == b"") and (process.poll() is None):
                line = None

        assert line == b"dialog"
        assert len(os.listdir(str(tempRoot))) == 1
        process.terminate()
        process.communicate(timeout=60)
    finally:
        if process.poll() is None:
            process.kill()

    assert process.returncode == -signal.SIGTERM
    assert os.listdir(str(tempRoot)) == []


def testCommandLine(tmp_path, tempRoot):
    """ The command line takes an archive, and ends with a message if it cannot be opened. """

    pytest.importorskip("pyqtgraph")

    path = writeArchive(tmp_path/"night"/(NIGHT + "_metadata.tar.bz2"), METADATA)
    env = dict(os.environ, TMPDIR=str(tempRoot))
    env["PYTHONPATH"] = os.pathsep.join([REPO_DIR] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    process = subprocess.Popen([sys.executable, "-m", "Utils.SkyFit2", path], env=env, cwd=str(tmp_path),
        stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        _, stderr = process.communicate(timeout=120)
    finally:
        if process.poll() is None:
            process.kill()

    assert process.returncode == 1
    assert "Put the _imgdata archive of the same night next to it" in stderr.decode()
    assert "Traceback" not in stderr.decode()
