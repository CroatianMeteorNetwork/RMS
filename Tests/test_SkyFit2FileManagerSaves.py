""" Headless tests for SkyFit2 File Manager platepar naming and mask save handling. """

from __future__ import print_function, division, absolute_import

import os
from types import SimpleNamespace

import numpy as np
import pytest


# The Qt application of the tests, kept referenced so it is not garbage collected while widgets exist
_QT_APP = []


@pytest.fixture(scope="module")
def skyfit2():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pg = pytest.importorskip("pyqtgraph")
    QtWidgets = pg.Qt.QtWidgets
    if QtWidgets.QApplication.instance() is None:
        _QT_APP.append(QtWidgets.QApplication([]))
    return pytest.importorskip("Utils.SkyFit2")


def _makeDialogStub(skyfit2, pt):
    dlg = skyfit2.CalibrationFilesDialog.__new__(skyfit2.CalibrationFilesDialog)
    dlg.plate_tool = pt
    dlg._refreshAll = lambda: None
    return dlg


def testFileManagerPlateparSavesUnderConfigName(skyfit2, monkeypatch, tmp_path):
    """ The File Manager always saves the platepar under config.platepar_name, also back into the folder it
        was loaded from under another name (the name the capture and the processing read). """

    folder_a = tmp_path/"station_a"
    folder_b = tmp_path/"station_b"
    folder_a.mkdir()
    folder_b.mkdir()

    written = []
    errors = []
    pp = SimpleNamespace(write=lambda dest, fmt=None, fov=None: written.append(dest))
    pt = SimpleNamespace(
        config=SimpleNamespace(platepar_name="platepar_cmn2010.cal"),
        platepar=pp,
        platepar_fmt="json",
        platepar_file=str(folder_a/"custom_pick.cal"),
        platepar_modified=True,
        updateFileManagerButton=lambda: None,
    )

    monkeypatch.setattr(skyfit2, "computeFOVSize", lambda p: (60.0, 35.0))
    monkeypatch.setattr(skyfit2, "qmessagebox", lambda **kw: errors.append(kw))

    dlg = _makeDialogStub(skyfit2, pt)

    dlg._saveFile("Platepar", [str(folder_a), str(folder_b)])
    assert written == [str(folder_a/"platepar_cmn2010.cal"), str(folder_b/"platepar_cmn2010.cal")]
    assert pt.platepar_modified is False
    assert errors == []


def _makeStationTree(tmp_path):
    """ A station folder with a .config, a night folder (with its copy of the .config) under the data
        directory, and a plain folder. """

    station = tmp_path/"Stations"/"XX0001"
    data_dir = tmp_path/"RMS_data"
    night = data_dir/"CapturedFiles"/"XX0001_20261130_000000_000000"
    plain = tmp_path/"plain"
    for folder in (station, night, plain):
        folder.mkdir(parents=True)
    for folder in (station, night):
        (folder/".config").write_text("[System]\nstationID: XX0001\n")

    return station, data_dir, night, plain


def testFileManagerStationFolderDetection(skyfit2, tmp_path):
    """ Only a folder with a .config outside the data folder and the RMS data directory is a station folder. """

    station, data_dir, night, plain = _makeStationTree(tmp_path)

    pt = SimpleNamespace(
        config=SimpleNamespace(data_dir=str(data_dir), platepar_name="platepar_cmn2010.cal"),
        dir_path=str(night),
        hasData=lambda: True,
    )
    dlg = _makeDialogStub(skyfit2, pt)

    assert dlg._isStationFolder(str(station))
    assert not dlg._isStationFolder(str(night))
    assert not dlg._isStationFolder(str(plain))


def testFileManagerAsksBeforeInstallingIntoStationFolder(skyfit2, monkeypatch, tmp_path):
    """ Saving a platepar or a mask into a station folder asks first and names the files; other file types and
        other folders save without asking. """

    station, data_dir, night, plain = _makeStationTree(tmp_path)

    pt = SimpleNamespace(
        config=SimpleNamespace(data_dir=str(data_dir), platepar_name="platepar_cmn2010.cal",
                               mask_file="mask_station.bmp"),
        dir_path=str(night),
        hasData=lambda: True,
    )
    dlg = _makeDialogStub(skyfit2, pt)

    asked = []
    answer = [False]

    def _askInstall(title, message):
        asked.append((title, message))
        return answer[0]

    dlg._askInstall = _askInstall
    home = os.path.expanduser("~")

    def _shown(path):
        return ("~" + path[len(home):]) if path.startswith(home) else path

    # Not a station folder: no question
    assert dlg._confirmInstall("Platepar", [str(night), str(plain)])
    assert asked == []

    # Station folder: asked, with the files listed; Cancel stops the save
    assert not dlg._confirmInstall("Platepar", [str(night), str(station)])
    title, message = asked[-1]
    assert "station folder" in title
    assert "platepar_cmn2010.cal" in message
    assert _shown(str(station)) in message
    assert _shown(str(night)) in message
    assert "next capture" in message
    assert "station folder" in message

    # Save goes ahead; the station's .config names no mask, so the mask there is the RMS default mask.bmp
    answer = [True]
    assert dlg._confirmInstall("Mask", [str(station)])
    assert "<b>mask.bmp</b>" in asked[-1][1]
    assert _shown(str(station)) in asked[-1][1]

    # Other file types are not asked about here
    n_asked = len(asked)
    assert dlg._confirmInstall("Flat", [str(station)])
    assert len(asked) == n_asked


def testFileManagerMaskSaveUpdatesDetectionMaskAndChecksImwrite(skyfit2, monkeypatch, tmp_path):
    """ Mask save must update pt.mask, refilter catalog stars, and report imwrite failure instead of saved. """

    mask_arr = np.full((64, 64), 255, dtype=np.uint8)
    mask_arr[:10, :10] = 0
    unsaved_calls = []
    star_updates = []
    status_updates = []
    errors = []

    pt = SimpleNamespace(
        generateMaskImage=lambda: mask_arr,
        mask_source_path="/old/mask.bmp",
        mask=None,
        updateStars=lambda only_update_catalog=False: star_updates.append(only_update_catalog),
        updateFileManagerButton=lambda: None,
        _updateMaskStatus=lambda: status_updates.append(list(unsaved_calls)),
        tab=SimpleNamespace(mask=SimpleNamespace(setUnsaved=lambda v: unsaved_calls.append(v))),
    )

    monkeypatch.setattr(skyfit2, "qmessagebox", lambda **kw: errors.append(kw))
    dlg = _makeDialogStub(skyfit2, pt)

    # 1. Failed imwrite -> reported via error dialog, does not update mask_source_path or clear unsaved
    monkeypatch.setattr(skyfit2.cv2, "imwrite", lambda p, img: False)
    dlg._saveFile("Mask", [str(tmp_path)])
    assert len(errors) == 1
    assert "failed" in errors[-1]["message"].lower()
    assert pt.mask_source_path == "/old/mask.bmp"
    assert pt.mask is None
    assert unsaved_calls == []
    assert star_updates == []
    assert status_updates == []

    # 2. Successful imwrite -> no error dialog, updates pt.mask, refilters catalog stars, clears unsaved
    monkeypatch.setattr(skyfit2.cv2, "imwrite", lambda p, img: True)
    dlg._saveFile("Mask", [str(tmp_path)])
    assert len(errors) == 1
    assert pt.mask_source_path == os.path.join(str(tmp_path), "mask.bmp")
    assert pt.mask is not None
    assert np.array_equal(pt.mask.img, mask_arr)
    assert star_updates == [True]
    assert unsaved_calls == [False]

    # The status text is updated after the mask was marked as saved
    assert status_updates == [[False]]


def testFileManagerInstallQuestionDefaultsToCancel(skyfit2, monkeypatch):
    """ The install question offers Save and Cancel, with Cancel as the default button. """

    QMessageBox = skyfit2.QtWidgets.QMessageBox
    seen = {}

    def _exec(box):
        seen['buttons'] = box.standardButtons()
        seen['default'] = box.standardButton(box.defaultButton())
        return QMessageBox.StandardButton.Cancel

    monkeypatch.setattr(QMessageBox, "exec", _exec)

    dlg = skyfit2.CalibrationFilesDialog.__new__(skyfit2.CalibrationFilesDialog)
    skyfit2.QtWidgets.QDialog.__init__(dlg)

    assert dlg._askInstall("Install platepar into the station folder", "<p>Save?</p>") is False
    assert seen['default'] == QMessageBox.StandardButton.Cancel
    assert seen['buttons'] & QMessageBox.StandardButton.Save


def testFileManagerMaskLoadFromFolderUsesConfigName(skyfit2, monkeypatch, tmp_path):
    """ Loading a mask from a folder reads the config's mask name, the file a save writes there. """

    monkeypatch.setattr(skyfit2, "qmessagebox", lambda **kw: None)

    (tmp_path/"mask.bmp").write_bytes(b"old")
    (tmp_path/"mask_station.bmp").write_bytes(b"new")

    loaded = []
    pt = SimpleNamespace(
        config=SimpleNamespace(mask_file="mask_station.bmp", data_dir=str(tmp_path/"RMS_data")),
        loadMaskFromFile=lambda path: loaded.append(path) or True,
        hasData=lambda: True,
        dir_path=str(tmp_path/"night"),
    )
    dlg = _makeDialogStub(skyfit2, pt)
    dlg._loadFile("Mask", str(tmp_path))

    assert loaded == [str(tmp_path/"mask_station.bmp")]


def _makeInstallTree(tmp_path, platepar_name="platepar_station.cal", mask="mask_station.bmp"):
    """ A home with a multi-camera station folder ~/source/Stations/XX0001 (its .config naming the platepar and
        the mask), a single-camera ~/source/RMS of another station, and a night folder under ~/RMS_data. """

    home = tmp_path/"home"
    station = home/"source"/"Stations"/"XX0001"
    rms_dir = home/"source"/"RMS"
    data_dir = home/"RMS_data"
    night = data_dir/"CapturedFiles"/"XX0001_20261130_000000_000000"
    for folder in (station, rms_dir, night):
        folder.mkdir(parents=True)

    (station/".config").write_text("[System]\nstationID: XX0001\n\n[Capture]\nmask: {:s}\n\n"
                                   "[Calibration]\nplatepar_name: {:s}\n".format(mask, platepar_name))
    (rms_dir/".config").write_text("[System]\nstationID: XX0002\n")
    (night/".config").write_text("[System]\nstationID: XX0001\n")

    return home, station, rms_dir, data_dir, night


def _installStub(skyfit2, monkeypatch, home, data_dir, night, config_file_path):
    monkeypatch.setenv("HOME", str(home))
    pt = SimpleNamespace(
        config=SimpleNamespace(stationID="XX0001", data_dir=str(data_dir), config_file_path=str(config_file_path),
                               rms_root_dir=str(home/"source"/"RMS"), platepar_name="platepar_cmn2010.cal",
                               mask_file="mask.bmp"),
        dir_path=str(night),
        hasData=lambda: True,
    )
    return _makeDialogStub(skyfit2, pt)


def testInstallFindsMultiCameraStationFolderAndItsNames(skyfit2, monkeypatch, tmp_path):
    """ The install goes to ~/source/Stations/<stationID>/ (not the night folder the config was loaded from,
        nor ~/source/RMS of another station), under the names in that folder's own .config. """

    home, station, rms_dir, data_dir, night = _makeInstallTree(tmp_path)
    dlg = _installStub(skyfit2, monkeypatch, home, data_dir, night, config_file_path=night)

    assert dlg._stationFolderForInstall() == os.path.realpath(str(station))
    assert dlg._targetFileName("Platepar", str(station)) == "platepar_station.cal"
    assert dlg._targetFileName("Mask", str(station)) == "mask_station.bmp"

    # Outside a station folder the loaded config's names are used
    assert dlg._targetFileName("Platepar", str(night)) == "platepar_cmn2010.cal"
    assert dlg._targetFileName("Mask", str(night)) == "mask.bmp"


def testInstallUsesConfigFolderWhenItIsTheStationFolder(skyfit2, monkeypatch, tmp_path):
    """ With no ~/source/Stations/<stationID>/, the folder of the loaded config is used if it is a station folder. """

    home, station, rms_dir, data_dir, night = _makeInstallTree(tmp_path)
    other = tmp_path/"cams"/"XX0001"
    other.mkdir(parents=True)
    (other/".config").write_text("[System]\nstationID: XX0001\n")
    import shutil
    shutil.rmtree(str(station))

    dlg = _installStub(skyfit2, monkeypatch, home, data_dir, night, config_file_path=other)
    assert dlg._stationFolderForInstall() == os.path.realpath(str(other))


def testInstallIntoStationFolderAsksThenSaves(skyfit2, monkeypatch, tmp_path):
    """ Ctrl+Shift+S: asks first, saves into the station folder on Save, nothing on Cancel; without a station
        folder the user picks one. """

    home, station, rms_dir, data_dir, night = _makeInstallTree(tmp_path)
    dlg = _installStub(skyfit2, monkeypatch, home, data_dir, night, config_file_path=night)

    saved = []
    asked = []
    answer = [False]
    dlg._saveFile = lambda ftype, paths, save_lm=False: saved.append((ftype, paths))

    def _askInstall(title, message):
        asked.append(message)
        return answer[0]

    dlg._askInstall = _askInstall

    # Cancel: nothing saved
    assert dlg.installIntoStationFolder("Platepar") is None
    assert saved == []
    assert "platepar_station.cal" in asked[-1]

    # Save
    answer = [True]
    assert dlg.installIntoStationFolder("Platepar") == os.path.realpath(str(station))
    assert saved == [("Platepar", [os.path.realpath(str(station))])]

    # No station folder: the picked folder is used, after asking
    import shutil
    shutil.rmtree(str(station))
    picked = tmp_path/"picked"
    picked.mkdir()
    monkeypatch.setattr(skyfit2.QtWidgets.QFileDialog, "getExistingDirectory",
                        staticmethod(lambda *a, **k: str(picked)))
    n_asked = len(asked)
    assert dlg.installIntoStationFolder("Platepar") == os.path.realpath(str(picked))
    assert len(asked) == n_asked + 1
    assert saved[-1] == ("Platepar", [os.path.realpath(str(picked))])

    # Picker cancelled: nothing saved
    monkeypatch.setattr(skyfit2.QtWidgets.QFileDialog, "getExistingDirectory", staticmethod(lambda *a, **k: ""))
    n_saved = len(saved)
    assert dlg.installIntoStationFolder("Platepar") is None
    assert len(saved) == n_saved


def testCtrlShiftSInstallsPlatepar(skyfit2):
    """ Ctrl+Shift+S is bound to installing the platepar into the station folder, Ctrl+S to the save in place. """

    import inspect
    src = inspect.getsource(skyfit2.PlateTool.setupUI) if hasattr(skyfit2.PlateTool, 'setupUI') \
        else inspect.getsource(skyfit2.PlateTool)
    assert "self.install_platepar_action.setShortcut('Ctrl+Shift+S')" in src
    assert "self.install_platepar_action.triggered.connect(self.installPlateparIntoStation)" in src


def testInstallUsesRMSDefaultsWhenStationConfigOmitsNames(skyfit2, monkeypatch, tmp_path):
    """ A station .config without platepar_name or mask gets the RMS default names (what its capture reads),
        not the custom names of the loaded config. """

    home, station, rms_dir, data_dir, night = _makeInstallTree(tmp_path)
    (station/".config").write_text("[System]\nstationID: XX0001\n")

    dlg = _installStub(skyfit2, monkeypatch, home, data_dir, night, config_file_path=night)
    dlg.plate_tool.config.platepar_name = "platepar_custom.cal"
    dlg.plate_tool.config.mask_file = "mask_custom.bmp"

    import RMS.ConfigReader as cr
    defaults = cr.Config()

    assert dlg._targetFileName("Platepar", str(station)) == defaults.platepar_name
    assert dlg._targetFileName("Mask", str(station)) == defaults.mask_file

    # Outside a station folder the loaded config's names stay
    assert dlg._targetFileName("Platepar", str(night)) == "platepar_custom.cal"
    assert dlg._targetFileName("Mask", str(night)) == "mask_custom.bmp"


def testInstallNamesMatchConfigReaderWithInlineComments(skyfit2, monkeypatch, tmp_path):
    """ Inline comments after ';' (also without a space before them) are removed from the station's file names,
        as the config reader does, so the install writes the files the capture reads. """

    home, station, rms_dir, data_dir, night = _makeInstallTree(tmp_path)
    (station/".config").write_text("[System]\nstationID: XX0001\n\n[Capture]\nmask: mask_a.bmp;the mask\n\n"
                                   "[Calibration]\nplatepar_name: custom.cal;station calibration\n")

    dlg = _installStub(skyfit2, monkeypatch, home, data_dir, night, config_file_path=night)

    import RMS.ConfigReader as cr
    config = cr.parse(str(station/".config"), strict=False)

    assert dlg._targetFileName("Platepar", str(station)) == config.platepar_name == "custom.cal"
    assert dlg._targetFileName("Mask", str(station)) == config.mask_file == "mask_a.bmp"


def testInstallPrefersLoadedConfigFolderOverRMSCheckout(skyfit2, monkeypatch, tmp_path):
    """ With no multi-camera folder, the folder of the loaded config wins over a ~/source/RMS of the same station. """

    home, station, rms_dir, data_dir, night = _makeInstallTree(tmp_path)
    import shutil
    shutil.rmtree(str(station))
    (rms_dir/".config").write_text("[System]\nstationID: XX0001\n")
    active = tmp_path/"active"/"XX0001"
    active.mkdir(parents=True)
    (active/".config").write_text("[System]\nstationID: XX0001\n")

    dlg = _installStub(skyfit2, monkeypatch, home, data_dir, night, config_file_path=active)
    assert dlg._stationFolderForInstall() == os.path.realpath(str(active))

    # Config loaded from the night folder: ~/source/RMS of the same station is used
    dlg = _installStub(skyfit2, monkeypatch, home, data_dir, night, config_file_path=night)
    assert dlg._stationFolderForInstall() == os.path.realpath(str(rms_dir))
