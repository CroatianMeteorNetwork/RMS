""" Tests of the contents of the night archives with the split upload (issue #952).

    With upload_split the night goes up in two archives: _imgdata with the images and _metadata with the data
    derived from them. The calibration files (config, platepar, mask, flat, recalibrated platepars) and the frame
    times (FT archive, read by SkyFit2 from the folder of the images) go into both, so the images can be calibrated
    and timed on their own, but the products derived from the night (timelapse, flux, KML, summaries, plots,
    reports) only into _metadata, so they are not uploaded twice. Without the split, the one
    _detected archive keeps everything.

    The night is processed by RMS.Reprocess.processNight on a synthetic night directory, with the detection,
    calibration and the products stubbed to write small files with the names RMS gives them. Nothing is read from
    real station data.
"""

from __future__ import print_function, division, absolute_import

import os
import shutil
import tarfile
import datetime

import numpy as np
import pytest

import RMS.ArchiveDetections as ad
import RMS.Astrometry.NightCalibration as NightCalibration
import RMS.ConfigReader as cr
import RMS.Reprocess as rp


STATION = "XX0001"
NIGHT = "XX0001_20261215_013355_478445"

FF_NAMES = ["FF_XX0001_20261215_020000_000_0000000.fits", "FF_XX0001_20261215_030000_000_0010240.fits"]
FR_NAME = "FR_XX0001_20261215_020000_000_0000000.bin"

# The calibration files and the frame times, in both archives
CALIBRATION = [".config", "mask.bmp", "platepar_cmn2010.cal", "platepars_all_recalibrated.json",
    "platepars_flux_recalibrated.json", "flat.bmp", "XX0001_20261214-348_FT.tar.bz2"]

# The products derived from the night, only in _metadata (and _detected)
DERIVED = [NIGHT + "_timelapse.mp4", "flux_XX0001_20261215.json",
    "flux_XX0001_20261215.ecsv", "XX0001-100km.kml", "XX0001-70km.kml", "XX0001-25km.kml",
    NIGHT + "_observation_summary.txt", NIGHT + "_observation_summary.json", NIGHT + "_config_audit_report.txt",
    NIGHT + "_ff_intervals.png"]


def touch(path, size=10):
    """ Write a small file. """

    with open(path, "wb") as f:
        f.write(b"\0"*size)

    return path


class FakePlatepar(object):
    """ Platepar stand-in which only writes itself. """

    vignetting_coeff = 0.0

    def write(self, path, fmt=None):
        touch(path)


def makeNight(tmp_path, upload_split):
    """ Synthetic station: config directory with the config, mask and platepar, a night directory with FF, FR, the
        detection results, and a day of FT files. """

    config_dir = tmp_path/"config"
    config_dir.mkdir()
    data_dir = tmp_path/"RMS_data"
    night_dir = data_dir/"CapturedFiles"/NIGHT
    night_dir.mkdir(parents=True)

    config = cr.Config()
    config.stationID = STATION
    config.data_dir = str(data_dir)
    config.config_file_path = str(config_dir)
    config.config_file_name = touch(str(config_dir/".config"))
    touch(str(config_dir/config.mask_file))
    touch(str(config_dir/"platepar_cmn2010.cal"))
    config.upload_split = upload_split
    config.upload_mode = 1
    config.ml_filter = 0
    config.cams_code = 0
    config.auto_calibration = False
    config.save_frame_times = True
    config.timelapse_generate_captured = True
    config.timelapse_gamma = 0.6
    config.stack_mask = False

    for name in FF_NAMES + [FR_NAME]:
        touch(str(night_dir/name), size=1000)

    # A day of FT files, archived into the FT tar by processNight
    ft_day = data_dir/config.times_dir/"2026"/"20261214-348"
    ft_day.mkdir(parents=True)
    touch(str(ft_day/"FT_XX0001_20261214_020000.bin"))

    return config, str(night_dir)


# The UTC clock of the processing, frozen after the day of the FT files so that they are always archived
NOW = datetime.datetime(2026, 12, 16, 8, 0, 0)


@pytest.fixture
def stubs(monkeypatch):
    """ Detection, calibration and products stubbed to write small files with their RMS names, and the clock
        frozen at NOW. """

    def saveDetections(detection_results, night_dir, config):
        """ Write an empty CALSTARS and FTPdetectinfo into the night directory.

        Return:
            (calstars_name, ftpdetectinfo_name, ff_detected): [tuple] Their names, and all FF files as detected.
        """
        touch(os.path.join(night_dir, "CALSTARS_" + NIGHT + ".txt"))
        touch(os.path.join(night_dir, "FTPdetectinfo_" + NIGHT + ".txt"))
        return "CALSTARS_" + NIGHT + ".txt", "FTPdetectinfo_" + NIGHT + ".txt", list(FF_NAMES)

    def getPlatepar(config, night_dir):
        """ A platepar stand-in, with the path of the platepar in the config directory and its format. """
        return FakePlatepar(), os.path.join(config.config_file_path, "platepar_cmn2010.cal"), "txt"

    def recalibrate(night_dir, ftp_path, calstars_data, config, platepar):
        """ Write the recalibrated platepars file into the night directory.

        Return:
            (recalibrated_platepars, _): [tuple] No recalibrated platepars.
        """
        touch(os.path.join(night_dir, config.platepars_recalibrated_name))
        return {}, None

    def fovKML(night_dir, platepar, mask=None, plot_station=False, area_ht=100000):
        """ Write a KML file for the height into the night directory and return its path. """
        return touch(os.path.join(night_dir, "XX0001-{:d}km.kml".format(int(area_ht/1000))))

    def prepareFluxFiles(config, night_dir, ftp_path, mask=None, platepar=None):
        """ Write the flux files and the platepars recalibrated for the flux into the night directory. """
        for name in ("flux_XX0001_20261215.json", "flux_XX0001_20261215.ecsv", config.platepars_flux_recalibrated_name):
            touch(os.path.join(night_dir, name))

    def generateTimelapse(night_dir, output_file=None, gamma=None):
        """ Write the timelapse with the given name into the night directory, only with the gamma of the config. """
        assert gamma == 0.6
        touch(os.path.join(night_dir, output_file), size=5000)

    def plotFFTimeIntervals(night_dir, fps=None):
        """ Write the plot of the intervals into the night directory.

        Return:
            (jitter_quality, dropped_frame_rate, plot_path): [tuple] Fixed values and the path of the plot.
        """
        return 99.0, 0.1, touch(os.path.join(night_dir, NIGHT + "_ff_intervals.png"))

    def finalizeObservationSummary(config, night_dir):
        """ Write the observation summaries into the night directory and return their paths (txt, json). """
        return (touch(os.path.join(night_dir, NIGHT + "_observation_summary.txt")),
            touch(os.path.join(night_dir, NIGHT + "_observation_summary.json")))

    # The clock of the processing
    monkeypatch.setattr(rp, "RmsDateTime", type("FrozenClock", (object,), {"utcnow": staticmethod(lambda: NOW)}))

    # Detection and calibration
    monkeypatch.setattr(rp, "saveDetections", saveDetections)
    monkeypatch.setattr(rp, "readFTPdetectinfo", lambda *args, **kwargs: [])
    monkeypatch.setattr(rp, "getPlatepar", getPlatepar)
    monkeypatch.setattr(rp.CALSTARS, "readCALSTARS", lambda *args, **kwargs: ([], None))
    monkeypatch.setattr(rp, "autoCheckFit", lambda config, platepar, calstars_data: (platepar, True))
    monkeypatch.setattr(rp, "recalibrateIndividualFFsAndApplyAstrometry", recalibrate)
    monkeypatch.setattr(rp, "FTPdetectinfo2UFOOrbitInput", lambda *args, **kwargs: None)
    monkeypatch.setattr(rp, "generateCalibrationReport", lambda *args, **kwargs: None)
    monkeypatch.setattr(rp, "showerAssociation", lambda *args, **kwargs: None)
    monkeypatch.setattr(rp, "loadMask", lambda path: None)
    monkeypatch.setattr(rp, "fovKML", fovKML)
    monkeypatch.setattr(rp, "prepareFluxFiles", prepareFluxFiles)

    # Products of the night
    monkeypatch.setattr(rp, "plotFieldsums", lambda *args, **kwargs: None)
    monkeypatch.setattr(rp, "archiveFieldsums", lambda *args, **kwargs: None)
    monkeypatch.setattr(rp, "makeFlat", lambda night_dir, config: np.zeros((4, 4), dtype=np.uint8))
    monkeypatch.setattr(rp, "generateTimelapse", generateTimelapse)
    monkeypatch.setattr(rp, "plotFFTimeIntervals", plotFFTimeIntervals)
    monkeypatch.setattr(rp, "compareConfigs", lambda *args, **kwargs: "audit")
    monkeypatch.setattr(rp, "finalizeObservationSummary", finalizeObservationSummary)
    monkeypatch.setattr(rp, "serialize", lambda *args, **kwargs: "")
    monkeypatch.setattr(rp, "getObservationSummaryDict", lambda *args, **kwargs: {})
    monkeypatch.setattr(rp, "addObsParam", lambda *args, **kwargs: None)
    monkeypatch.setattr(rp, "saveObservationSummaryDict", lambda *args, **kwargs: None)

    # Thumbnails, stacks and logs of the archive
    monkeypatch.setattr(ad, "generateThumbnails", lambda night_dir, config, kind, **kwargs: os.path.basename(
        touch(os.path.join(night_dir, "{:s}_{:s}_thumbs.jpg".format(NIGHT, kind)))))
    monkeypatch.setattr(ad, "stackFFs", lambda *args, **kwargs: (None, None))
    monkeypatch.setattr(ad, "makeLogArchives", lambda config, night_dir: touch(os.path.join(night_dir,
        NIGHT + "_logs.tar.bz2")))


def members(archive_path):
    """ Base names of the files in an archive. """

    with tarfile.open(archive_path) as tar:
        return set(os.path.basename(m.name) for m in tar.getmembers() if m.isfile())


@pytest.mark.parametrize('keep', [False, True])
def test_older_night_keeps_the_station_platepar(tmp_path, stubs, monkeypatch, keep):
    """ The refined platepar of a night becomes the one of the station, but not if a newer night was processed already.
        It is saved in the night directory and archived in both cases. """

    config, night_dir = makeNight(tmp_path, upload_split=False)
    station_path = os.path.join(config.config_file_path, config.platepar_name)
    with open(station_path, 'w') as f:
        f.write('newest night')

    # An older night must not start the joint fit of the automatic calibration either
    config.auto_calibration = True
    fits = []
    monkeypatch.setattr(NightCalibration, 'endOfNightCalibration',
        lambda config, night_dir, calstars_name, *platepar, **kwargs: fits.append(night_dir) or platepar)

    _, archive_name, _, _, _ = rp.processNight(night_dir, config, detection_results=[], keep_station_platepar=keep)

    with open(station_path) as f:
        assert (f.read() == 'newest night') == keep
    assert fits == ([] if keep else [night_dir])
    assert os.path.isfile(os.path.join(night_dir, config.platepar_name))
    assert config.platepar_name in members(archive_name)


def test_split_archives(tmp_path, stubs):
    """ _imgdata gets the images and the calibration files, but none of the derived products; _metadata gets the
        derived products and the calibration files, but no images. """

    config, night_dir = makeNight(tmp_path, upload_split=True)

    _, archive_name, imgdata_name, metadata_name, _ = rp.processNight(night_dir, config, detection_results=[])

    assert archive_name is None
    imgdata = members(imgdata_name)
    metadata = members(metadata_name)

    # The images only in _imgdata
    for name in FF_NAMES + [FR_NAME]:
        assert name in imgdata
        assert name not in metadata

    # The calibration files and the frame times in both
    for name in CALIBRATION:
        assert name in imgdata, name
        assert name in metadata, name

    # The derived products only in _metadata
    for name in DERIVED:
        assert name in metadata, name
        assert name not in imgdata, name

    # The detection results and the CALSTARS stay in _metadata only
    for name in ("CALSTARS_" + NIGHT + ".txt", "FTPdetectinfo_" + NIGHT + ".txt"):
        assert name in metadata
        assert name not in imgdata

    # Nothing else in _imgdata
    assert imgdata == set(FF_NAMES + [FR_NAME] + CALIBRATION)


def test_single_archive_unchanged(tmp_path, stubs):
    """ Without the split, the _detected archive has the images, the calibration files and the derived products. """

    config, night_dir = makeNight(tmp_path, upload_split=False)

    _, archive_name, imgdata_name, metadata_name, _ = rp.processNight(night_dir, config, detection_results=[])

    assert (imgdata_name is None) and (metadata_name is None)
    detected = members(archive_name)

    for name in FF_NAMES + [FR_NAME] + CALIBRATION + DERIVED + ["CALSTARS_" + NIGHT + ".txt"]:
        assert name in detected, name


def test_archive_detections_without_derived(tmp_path, monkeypatch, stubs):
    """ Called with only extra_files (as before), archiveDetections puts them into both split archives. """

    config, night_dir = makeNight(tmp_path, upload_split=True)
    extra = touch(str(tmp_path/"extra.json"))
    archived_path = os.path.join(config.data_dir, config.archived_dir, NIGHT)

    _, imgdata_name, metadata_name = ad.archiveDetections(night_dir, archived_path, list(FF_NAMES), config,
        extra_files=[extra])

    assert "extra.json" in members(imgdata_name)
    assert "extra.json" in members(metadata_name)


def test_sample_ffs_in_both(tmp_path, stubs):
    """ When the FF files are not uploaded (upload_mode 2), the sample FF files for the calibration go into both
        archives, as before. """

    config, night_dir = makeNight(tmp_path, upload_split=True)
    config.upload_mode = 2

    _, _, imgdata_name, metadata_name, _ = rp.processNight(night_dir, config, detection_results=[])

    imgdata = members(imgdata_name)
    metadata = members(metadata_name)
    for name in FF_NAMES:
        assert name in imgdata
        assert name in metadata
    assert not any(name in imgdata for name in DERIVED)


def test_retry_after_interrupted_archive(tmp_path, stubs):
    """ A retry after an interrupted earlier run (of an older version): a derived product left in the _imgdata
        staging directory does not go into the archive, but the FT archive staged then (made only once, its FT
        files are gone) still does. """

    config, night_dir = makeNight(tmp_path, upload_split=True)

    # The FT files were archived by the earlier run
    shutil.rmtree(os.path.join(config.data_dir, config.times_dir))

    staging_dir = os.path.join(config.data_dir, config.archived_dir, NIGHT + "_imgdata")
    os.makedirs(staging_dir)
    touch(os.path.join(staging_dir, NIGHT + "_timelapse.mp4"))
    touch(os.path.join(staging_dir, "XX0001_20261214-348_FT.tar.bz2"))

    _, _, imgdata_name, _, _ = rp.processNight(night_dir, config, detection_results=[])

    imgdata = members(imgdata_name)
    assert NIGHT + "_timelapse.mp4" not in imgdata
    assert "XX0001_20261214-348_FT.tar.bz2" in imgdata


def test_custom_flux_platepars_name(tmp_path, stubs):
    """ The platepars recalibrated for the flux are archived under their configured name, also when the name does
        not contain "flux", as a calibration file in both archives. """

    config, night_dir = makeNight(tmp_path, upload_split=True)
    config.platepars_flux_recalibrated_name = "custom_calibration.json"

    _, _, imgdata_name, metadata_name, _ = rp.processNight(night_dir, config, detection_results=[])

    assert "custom_calibration.json" in members(imgdata_name)
    assert "custom_calibration.json" in members(metadata_name)
