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

    # Save goes ahead; the mask uses the config's mask name
    answer = [True]
    assert dlg._confirmInstall("Mask", [str(station)])
    assert "mask_station.bmp" in asked[-1][1]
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
    errors = []

    pt = SimpleNamespace(
        generateMaskImage=lambda: mask_arr,
        mask_source_path="/old/mask.bmp",
        mask=None,
        updateStars=lambda only_update_catalog=False: star_updates.append(only_update_catalog),
        updateFileManagerButton=lambda: None,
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

    # 2. Successful imwrite -> no error dialog, updates pt.mask, refilters catalog stars, clears unsaved
    monkeypatch.setattr(skyfit2.cv2, "imwrite", lambda p, img: True)
    dlg._saveFile("Mask", [str(tmp_path)])
    assert len(errors) == 1
    assert pt.mask_source_path == os.path.join(str(tmp_path), "mask.bmp")
    assert pt.mask is not None
    assert np.array_equal(pt.mask.img, mask_arr)
    assert star_updates == [True]
    assert unsaved_calls == [False]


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
