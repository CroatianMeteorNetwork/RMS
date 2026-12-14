"""
Tests of the S/N of the CALSTARS files against the sky (version 2) and of its readers.

The S/N of the older CALSTARS files is the CCD equation on the counts of the average image, several times lower
than the true S/N of the stars. The star extraction now keeps the S/N of each star against the sky with a noise
factor of 1 (the scatter of the sky around the star over the star area), and the CALSTARS file divides it by the
noise factor of the night, measured on a few FF files with test stars, and says so in its header (the SNR and
Floor lines). The readers of the S/N (the joint distortion fit, the frame score of the automatic platepar, the
calibration report, SkyFit2) treat the older files as before.

The tests run on a copy of the example station AU000A.
"""

import os
import shutil
import tarfile

import numpy as np
import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import RMS.ConfigReader as cr
from RMS.Formats import CALSTARS


REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATIONS_ARCHIVE = os.path.join(REPO_DIR, "Tests", "ExampleStationData", "stations.tar.bz2")

# Two stars in the CALSTARS columns Y X IntensSum Ampltd FWHM BgLvl SNR NSatPx
STARS = [(100.0, 200.0, 5000, 300, 2.5, 40, 123.45, 0), (150.0, 250.0, 3000, 200, 2.4, 41, 1234.5, 0)]
FF_NAME = "FF_XX0001_20261021_201500_123_0000512.fits"


# The Qt application of the SkyFit2 tests, kept for the whole session (the widgets of later tests need it alive)
QT_APPLICATIONS = []


@pytest.fixture(scope="module")
def stationArchive(tmp_path_factory):
    """ The example station AU000A, extracted once per module. """

    if not os.path.isfile(STATIONS_ARCHIVE):
        pytest.skip("The example station archive is missing")

    out_dir = str(tmp_path_factory.mktemp("stations"))
    with tarfile.open(STATIONS_ARCHIVE, "r:bz2") as tar:
        members = [m for m in tar.getmembers() if m.name.startswith("Stations/AU000A")]
        tar.extractall(out_dir, members=members)

    return os.path.join(out_dir, "Stations", "AU000A")


@pytest.fixture
def stationDir(stationArchive, tmp_path):
    """ A fresh copy of the example station for each test. """

    dir_path = str(tmp_path / "AU000A")
    shutil.copytree(stationArchive, dir_path)

    return dir_path


def calstarsName(dir_path):
    """ The name of the CALSTARS file of a directory. """

    return sorted(name for name in os.listdir(dir_path) if name.startswith("CALSTARS"))[0]


def testWriteAndReadTheSNRVersion(tmp_path):
    """ A file with the noise of the night has the SNR and Floor header lines and the S/N with one decimal up to
        999.9; a file without it is of version 1, with the S/N capped at 99.99, as before. Both read the same
        stars. """

    dir_path = str(tmp_path)

    # The older file
    CALSTARS.writeCALSTARS([[FF_NAME, STARS]], dir_path, "CALSTARS_v1.txt", "XX0001", 720, 1280)
    info = CALSTARS.readCALSTARSSNRInfo(dir_path, "CALSTARS_v1.txt")
    assert info == {'version': 1, 'noise_factor': None, 'flux_floor': None, 'snr_cap': CALSTARS.SNR_CAP_V1}
    stars, _ = CALSTARS.readCALSTARS(dir_path, "CALSTARS_v1.txt")
    assert [star[6] for star in stars[0][1]] == [99.99, 99.99]

    # The file with the S/N against the sky
    CALSTARS.writeCALSTARS([[FF_NAME, STARS]], dir_path, "CALSTARS_v2.txt", "XX0001", 720, 1280, fps=25.0,
                           snr_noise={'noise_factor': 2.137, 'flux_floor': 0.0512})
    info = CALSTARS.readCALSTARSSNRInfo(dir_path, "CALSTARS_v2.txt")
    assert info['version'] == CALSTARS.SNR_VERSION == 2
    assert info['noise_factor'] == pytest.approx(2.137)
    assert info['flux_floor'] == pytest.approx(0.0512)
    assert info['snr_cap'] == CALSTARS.SNR_CAP_V2
    stars, frames, fps = CALSTARS.readCALSTARS(dir_path, "CALSTARS_v2.txt", return_fps=True)
    assert [star[6] for star in stars[0][1]] == [123.5, 999.9]
    assert fps == 25.0
    assert stars[0][1][0][:6] == [100.0, 200.0, 5000, 300, 2.5, 40]

    # A missing file has no S/N information
    assert CALSTARS.readCALSTARSSNRInfo(dir_path, "CALSTARS_missing.txt") is None


def testExtractionKeepsTheSNRAgainstTheSky(stationDir):
    """ The star extraction returns the S/N of the CCD equation as before, and gives the S/N against the sky with
        a noise factor of 1 in extra_info, on the calibrated image before the mask. """

    from RMS.DetectionTools import loadImageCalibration
    from RMS.ExtractStars import extractStarsFF
    from RMS.Formats.FFfile import read as readFF
    from RMS.Routines import SkyNoise

    config = cr.loadConfigFromDirectory('.config', stationDir)
    ff_name = [name for name in os.listdir(stationDir) if name.startswith("FF_")][0]
    mask, dark, flat_struct = loadImageCalibration(stationDir, config)

    extra_info = {}
    result = extractStarsFF(stationDir, ff_name, config=config, flat_struct=flat_struct, dark=dark, mask=mask,
                            extra_info=extra_info)
    _, x_arr, y_arr, _, intensity, fwhm, _, snr, _ = result
    assert len(x_arr) > 20

    # The returned S/N is unchanged (the CCD equation, a few times lower than the S/N against the sky)
    assert len(extra_info['snr_sky']) == len(x_arr)
    assert np.median(np.array(extra_info['snr_sky'])/np.array(snr)) > 2

    # The S/N against the sky is the one of SkyNoise with a noise factor of 1
    ff = readFF(stationDir, ff_name)
    expected = SkyNoise.backgroundLimitedSNR(ff.avepixel, x_arr, y_arr, intensity, fwhm, gamma=config.gamma,
                                             bit_depth=config.bit_depth, noise_factor=1.0)
    assert np.allclose(extra_info['snr_sky'], expected, equal_nan=True)


def testNightNoiseAndTheSNRStarList(stationDir, monkeypatch):
    """ The noise of the night is measured on the FF files of the stars; the star list gets the S/N against the
        sky (divided by the factor) only if every file has it. """

    from RMS import ExtractStars

    config = cr.loadConfigFromDirectory('.config', stationDir)
    star_list, _ = CALSTARS.readCALSTARS(stationDir, calstarsName(stationDir))

    # The noise of the night of the example station
    noise = ExtractStars.measureNightSkyNoise(stationDir, star_list, config, n_ff=1)
    assert noise['n_ff'] == 1
    assert 1.0 < noise['noise_factor'] < 4.0
    assert 0.0 <= noise['flux_floor'] < 0.3

    # The S/N against the sky of every star, divided by a factor of 2; NaN (no sky around a star) becomes 0
    monkeypatch.setattr(ExtractStars, "measureNightSkyNoise",
                        lambda *a, **k: {'noise_factor': 2.0, 'flux_floor': 0.05, 'n_ff': 1})
    snr_sky = [[10.0*(i + 1) for i in range(len(stars))] for _, stars in star_list]
    snr_sky[0][0] = np.nan
    new_list, snr_noise = ExtractStars.skySNRStarList(star_list, snr_sky, stationDir, config)
    assert snr_noise['noise_factor'] == 2.0
    assert new_list[0][1][0][6] == 0.0
    assert new_list[0][1][1][6] == pytest.approx(10.0)
    assert [list(star[:6]) + [star[7]] for star in new_list[0][1]] \
        == [list(star[:6]) + [star[7]] for star in star_list[0][1]]

    # A file without the S/N against the sky (results of an older version): the S/N stays the older one
    new_list, snr_noise = ExtractStars.skySNRStarList(star_list, [None]*len(star_list), stationDir, config)
    assert snr_noise is None
    assert new_list is star_list


def testSaveDetectionsWritesTheSNRVersion(stationDir, monkeypatch):
    """ The detections of a night are saved with the S/N against the sky (version 2) if every image has it, and
        with the S/N of the CCD equation (version 1) if the results of an older version (backups) do not. """

    from RMS import DetectStarsAndMeteors, ExtractStars

    config = cr.loadConfigFromDirectory('.config', stationDir)
    star_list, _ = CALSTARS.readCALSTARS(stationDir, calstarsName(stationDir))
    ff_name, stars = star_list[0]
    stars = np.array(stars)
    star_data = [ff_name, stars[:, 1], stars[:, 0], stars[:, 3], stars[:, 2], stars[:, 4], stars[:, 5],
                 stars[:, 6], stars[:, 7]]
    monkeypatch.setattr(ExtractStars, "measureNightSkyNoise",
                        lambda *a, **k: {'noise_factor': 2.0, 'flux_floor': 0.05, 'n_ff': 1})

    # Every image with the S/N against the sky
    for name in os.listdir(stationDir):
        if name.startswith("CALSTARS"):
            os.remove(os.path.join(stationDir, name))
    results = [(ff_name, star_data, [], {'snr_sky': list(10.0*np.ones(len(stars)))})]
    calstars_name, _, _ = DetectStarsAndMeteors.saveDetections(results, stationDir, config)
    info = CALSTARS.readCALSTARSSNRInfo(stationDir, calstars_name)
    assert info['version'] == 2 and info['noise_factor'] == 2.0
    saved, _ = CALSTARS.readCALSTARS(stationDir, calstars_name)
    assert np.allclose([star[6] for star in saved[0][1]], 5.0)

    # A result of an older version, without it
    results = [(ff_name, star_data, [], {})]
    calstars_name, _, _ = DetectStarsAndMeteors.saveDetections(results, stationDir, config)
    assert CALSTARS.readCALSTARSSNRInfo(stationDir, calstars_name)['version'] == 1


def testExtractStarsAndSaveWritesTheSNRVersion(stationDir):
    """ The standalone star extraction writes the S/N against the sky with the noise of the night. """

    from RMS.ExtractStars import extractStarsAndSave

    config = cr.loadConfigFromDirectory('.config', stationDir)
    for name in os.listdir(stationDir):
        if name.startswith("CALSTARS"):
            os.remove(os.path.join(stationDir, name))

    extractStarsAndSave(config, stationDir)
    name = calstarsName(stationDir)
    info = CALSTARS.readCALSTARSSNRInfo(stationDir, name)
    assert info['version'] == 2
    assert 1.0 < info['noise_factor'] < 4.0
    stars, _ = CALSTARS.readCALSTARS(stationDir, name)
    assert len(stars[0][1]) > 20


def testFrameScoreAndExclusionByTheVersion(tmp_path):
    """ The S/N part of the frame score is full at a mean S/N of 10 for the older files and 30 for the S/N
        against the sky; the limiting magnitude leaves out the stars at the cap of the version. """

    from RMS.Astrometry.ApplyAstrometry import limitingMagnitudeExcludeMask
    from RMS.Astrometry.AutoPlatepar import SNR_SCORE_FULL, scoreFrameQuality, snrScoreFull

    dir_v1 = str(tmp_path/"v1")
    dir_v2 = str(tmp_path/"v2")
    os.makedirs(dir_v1)
    os.makedirs(dir_v2)
    CALSTARS.writeCALSTARS([[FF_NAME, STARS]], dir_v1, "CALSTARS_XX0001.txt", "XX0001", 720, 1280)
    CALSTARS.writeCALSTARS([[FF_NAME, STARS]], dir_v2, "CALSTARS_XX0001.txt", "XX0001", 720, 1280,
                           snr_noise={'noise_factor': 2.0, 'flux_floor': 0.05})
    assert snrScoreFull(dir_v1) == SNR_SCORE_FULL[1] == 10.0
    assert snrScoreFull(dir_v2) == SNR_SCORE_FULL[2] == 30.0

    # A frame of 20 stars of S/N 15: full on the old scale, half on the new one
    stars = np.array([[100.0 + i, 200.0, 1000, 100, 2.5, 40, 15.0, 0] for i in range(20)])
    assert scoreFrameQuality(stars)[1]['snr_score'] == 1.0
    assert scoreFrameQuality(stars, snr_full=30.0)[1]['snr_score'] == pytest.approx(0.5)

    # The cap of the exclusion
    snr = [99.99, 150.0, 999.9]
    assert list(limitingMagnitudeExcludeMask(snr)) == [True, True, True]
    assert list(limitingMagnitudeExcludeMask(snr, snr_cap=CALSTARS.SNR_CAP_V2)) == [False, False, True]


def rewriteAsVersion2(dir_path, noise_factor=1.7, flux_floor=0.03):
    """ Rewrite the CALSTARS file of a directory with the S/N against the sky (the S/N values kept). """

    name = calstarsName(dir_path)
    star_list, chunk_frames = CALSTARS.readCALSTARS(dir_path, name)
    CALSTARS.writeCALSTARS(star_list, dir_path, name, "AU000A", 720, 1280, chunk_frames=chunk_frames,
                           snr_noise={'noise_factor': noise_factor, 'flux_floor': flux_floor})

    return name


def testCalibrationReportUsesTheNoiseOfTheFile(stationDir, monkeypatch):
    """ The calibration report takes the noise factor of the night from a CALSTARS file with the S/N against the
        sky, and leaves out the stars at its cap (999.9); with an older file it measures the factor itself. """

    import matplotlib
    matplotlib.use('Agg')
    import Utils.CalibrationReport as CalibrationReport

    calls = []
    orig = CalibrationReport.SkyNoise.backgroundLimitedSNR

    def record(*args, **kwargs):
        calls.append(kwargs)
        return orig(*args, **kwargs)

    caps = []
    orig_exclude = CalibrationReport.limitingMagnitudeExcludeMask

    def recordExclude(snr_arr, saturated=None, **kwargs):
        caps.append(kwargs.get('snr_cap'))
        return orig_exclude(snr_arr, saturated=saturated, **kwargs)

    monkeypatch.setattr(CalibrationReport.SkyNoise, "backgroundLimitedSNR", record)
    monkeypatch.setattr(CalibrationReport, "limitingMagnitudeExcludeMask", recordExclude)
    config = cr.loadConfigFromDirectory('.config', stationDir)

    # The older file
    CalibrationReport.generateCalibrationReport(config, stationDir)
    assert calls[-1]['noise_factor'] is None
    assert caps[-1] == CALSTARS.SNR_CAP_V1

    # The file with the S/N against the sky
    rewriteAsVersion2(stationDir, noise_factor=1.7)
    CalibrationReport.generateCalibrationReport(config, stationDir)
    assert calls[-1]['noise_factor'] == pytest.approx(1.7)
    assert caps[-1] == CALSTARS.SNR_CAP_V2


def testSkyFitReadsTheSNRVersion(stationDir, monkeypatch):
    """ SkyFit2 keeps which S/N the loaded CALSTARS file has: the cap of the limiting magnitude and the S/N of a
        full frame score follow it. """

    pytest.importorskip("pyqtgraph")
    try:
        import Utils.SkyFit2 as SF
    except SystemExit:
        pytest.skip("SkyFit2 could not import its Qt dependencies")
    from pyqtgraph.Qt import QtWidgets
    import RMS.Routines.CustomPyqtgraphClasses as CPC

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    QT_APPLICATIONS.append(app)
    monkeypatch.setattr(SF, "qmessagebox", lambda *a, **k: None)
    monkeypatch.setattr(CPC, "qmessagebox", lambda *a, **k: None)

    for version in (1, 2):
        if version == 2:
            rewriteAsVersion2(stationDir)
        pt = SF.PlateTool(stationDir, cr.loadConfigFromDirectory('.config', stationDir))
        app.processEvents()
        assert pt.calstars_snr_info['version'] == version
        assert pt.calstarsSNRCap() == (CALSTARS.SNR_CAP_V1 if version == 1 else CALSTARS.SNR_CAP_V2)
        assert pt.calstarsSNRScoreFull() == (10.0 if version == 1 else 30.0)
        pt.close()
        pt.deleteLater()
        app.processEvents()


def skyFitPlateTool(stationDir, monkeypatch):
    """ SkyFit2's PlateTool on the station offscreen (skipped without Qt), with the application. """

    pytest.importorskip("pyqtgraph")
    try:
        import Utils.SkyFit2 as SF
    except SystemExit:
        pytest.skip("SkyFit2 could not import its Qt dependencies")
    from pyqtgraph.Qt import QtWidgets
    import RMS.Routines.CustomPyqtgraphClasses as CPC

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    QT_APPLICATIONS.append(app)
    monkeypatch.setattr(SF, "qmessagebox", lambda *a, **k: None)
    monkeypatch.setattr(CPC, "qmessagebox", lambda *a, **k: None)
    pt = SF.PlateTool(stationDir, cr.loadConfigFromDirectory('.config', stationDir))
    app.processEvents()

    return SF, pt, app


def testSkyFitRedetectionOnTheScaleOfTheCalstars(stationDir, monkeypatch):
    """ The stars re-detected in SkyFit2 get the S/N of the loaded CALSTARS file: against the sky over the noise
        factor of the night for a file with it (the factor of the header with the settings of the CALSTARS, else
        measured once for the settings), the CCD equation for an older file. The best frame and the cap of the
        limiting magnitude use only detections on the scale of the CALSTARS. """

    rewriteAsVersion2(stationDir, noise_factor=2.0)
    SF, pt, app = skyFitPlateTool(stationDir, monkeypatch)

    # Record the extraction of the re-detections
    extractions = []
    orig_extract = SF.extractStarsFF

    def recordExtraction(*args, **kwargs):
        result = orig_extract(*args, **kwargs)
        extractions.append((result, dict(kwargs.get('extra_info') or {})))
        return result

    monkeypatch.setattr(SF, "extractStarsFF", recordExtraction)

    # The noise of the night for other settings, measured once
    measured = []

    def measureNoise(*args, **kwargs):
        measured.append(args[2].segment_radius)
        return {'noise_factor': 3.0, 'flux_floor': 0.02, 'n_ff': 1}

    monkeypatch.setattr(SF, "measureNightSkyNoise", measureNoise)

    # Re-detection with the settings of the CALSTARS: the factor of the header
    ff_name = pt.img_handle.name()
    segment_radius, roundness_threshold, max_feature_ratio, gamma = pt.calstarsStarFitSettings()
    pt.override_segment_radius = segment_radius
    pt.override_roundness_threshold = roundness_threshold
    pt.override_max_feature_ratio = max_feature_ratio
    pt.override_gamma = gamma
    pt.redetectStars()
    result, extra_info = extractions[-1]
    snr_sky = np.array(extra_info['snr_sky'])
    snr = np.array(pt.star_detection_override_data[ff_name])[:, 6]
    assert pt.star_detection_override_snr_version[ff_name] == CALSTARS.SNR_VERSION
    assert np.allclose(snr, np.clip(np.nan_to_num(snr_sky/2.0), 0, CALSTARS.SNR_CAP_V2))
    assert not np.allclose(snr, result[7])
    assert not measured

    # Other settings: the factor measured for them, once
    pt.override_segment_radius = segment_radius + 1
    pt.redetectStars()
    pt.redetectStars()
    assert measured == [segment_radius + 1]
    snr_sky = np.array(extractions[-1][1]['snr_sky'])
    snr = np.array(pt.star_detection_override_data[ff_name])[:, 6]
    assert np.allclose(snr, np.clip(np.nan_to_num(snr_sky/3.0), 0, CALSTARS.SNR_CAP_V2))

    # The cap of the limiting magnitude of the image follows the version of its detections
    assert pt.detectionsSNRCap(ff_name) == CALSTARS.SNR_CAP_V2

    # The best frame takes the re-detection on the scale of the CALSTARS, not one of an older state
    merged = []

    class Stop(Exception):
        """ Ends the search of the best frame once the merged detections are recorded. """

    def recordMerged(calstars_dict, *args, **kwargs):
        merged.append(dict(calstars_dict))
        raise Stop()

    monkeypatch.setattr(SF, "selectBestFrame", recordMerged)
    with pytest.raises(Stop):
        pt.findBestFrame()
    assert merged[-1][ff_name] is pt.star_detection_override_data[ff_name]
    pt.star_detection_override_snr_version[ff_name] = 1
    with pytest.raises(Stop):
        pt.findBestFrame()
    assert merged[-1][ff_name] is pt.calstars[ff_name]
    assert pt.detectionsSNRCap(ff_name) == CALSTARS.SNR_CAP_V1

    pt.close()
    pt.deleteLater()
    app.processEvents()


def testSkyFitRedetectionWithAnOlderCalstars(stationDir, monkeypatch):
    """ With an older CALSTARS file the re-detected stars keep the S/N of the CCD equation, as the file. """

    SF, pt, app = skyFitPlateTool(stationDir, monkeypatch)
    extractions = []
    orig_extract = SF.extractStarsFF

    def recordExtraction(*args, **kwargs):
        result = orig_extract(*args, **kwargs)
        extractions.append(result)
        return result

    monkeypatch.setattr(SF, "extractStarsFF", recordExtraction)

    ff_name = pt.img_handle.name()
    pt.redetectStars()
    assert pt.star_detection_override_snr_version[ff_name] == 1
    assert np.allclose(np.array(pt.star_detection_override_data[ff_name])[:, 6], extractions[-1][7])
    assert pt.detectionsSNRCap(ff_name) == CALSTARS.SNR_CAP_V1

    pt.close()
    pt.deleteLater()
    app.processEvents()


def testSkyFitReadsTheVersionOfAGeneratedCalstars(stationDir, monkeypatch):
    """ Without a CALSTARS file SkyFit2 extracts the stars and writes one; it reads which S/N the written file
        has. """

    from RMS import ExtractStars

    os.remove(os.path.join(stationDir, calstarsName(stationDir)))
    monkeypatch.setattr(ExtractStars, "measureNightSkyNoise",
                        lambda *a, **k: {'noise_factor': 2.5, 'flux_floor': 0.02, 'n_ff': 1})

    SF, pt, app = skyFitPlateTool(stationDir, monkeypatch)
    assert pt.calstars
    assert pt.calstars_snr_info['version'] == CALSTARS.SNR_VERSION
    assert pt.calstars_snr_info['noise_factor'] == pytest.approx(2.5)
    assert pt.calstarsSNRScoreFull() == 30.0

    pt.close()
    pt.deleteLater()
    app.processEvents()


def makeSyntheticChunkHandle(tmp_path, sky_level=40.0, n_chunks=3):
    """ Synthetic FrameInterface-like chunk handle with noisy star-field averages. """

    import datetime
    from types import SimpleNamespace

    H, W = 240, 320
    rng = np.random.RandomState(42)
    yy, xx = np.mgrid[0:H, 0:W]

    # Place 16 well-separated Gaussian stars inside the frame
    stars = [(40 + 60*ix, 40 + 45*iy, 60.0 + 15.0*((ix + iy) % 3))
             for ix in range(4) for iy in range(4)]

    chunks = []
    for k in range(n_chunks):
        img = sky_level + rng.normal(0.0, 2.0, size=(H, W))
        for sx, sy, amp in stars:
            img += amp*np.exp(-((xx - sx)**2 + (yy - sy)**2)/(2.0*1.2**2))
        chunks.append(np.clip(np.round(img), 0, 255).astype(np.uint8))

    dt0 = datetime.datetime(2026, 1, 20, 1, 0, 0)

    class ChunkHandle:
        dir_path = str(tmp_path)
        file_name = "synthetic_video.bin"
        input_type = "video"
        beginning_datetime = dt0
        total_fr_chunks = n_chunks
        chunk_frames = 128
        byteswap = False
        fps = 25.0

        def __init__(self):
            self.current_frame_chunk = 0
            self.ff = SimpleNamespace(dtype=np.uint8, avepixel=chunks[0])

        def setFrame(self, fr):
            self.current_frame_chunk = 0

        def loadChunk(self):
            return SimpleNamespace(avepixel=chunks[self.current_frame_chunk])

        def nextChunk(self):
            self.current_frame_chunk = min(self.current_frame_chunk + 1, n_chunks - 1)

        def currentTime(self, dt_obj=True, beginning=True):
            return dt0 + datetime.timedelta(seconds=5*self.current_frame_chunk)

        def currentFrameTime(self, frame_no=None, dt_obj=True):
            # The chunks are 5 s apart, as currentTime gives them
            return dt0 + datetime.timedelta(seconds=5*(frame_no//self.chunk_frames))

    return ChunkHandle()


def testExtractStarsFrameInterfaceWritesTheSNRVersion(tmp_path):
    """ extractStarsFrameInterface measures sky noise on frame chunks and writes a v2 CALSTARS file with
        background-limited S/N (independent of sky pedestal) and noise metadata. """

    from RMS.ExtractStarsFrameInterface import extractStarsFrameInterface

    config = cr.Config()
    config.stationID = "TEST01"
    config.width = 320
    config.height = 240
    config.bit_depth = 8
    config.gamma = 1.0
    config.max_global_intensity = 220
    config.border = 10
    config.neighborhood_size = 10
    config.intensity_threshold = 12
    config.segment_radius = 4
    config.roundness_threshold = 0.5
    config.max_feature_ratio = 0.8
    config.max_stars = 200

    median_snrs = []
    for sub, sky_level in (("low", 30.0), ("high", 130.0)):
        out_dir = tmp_path/sub
        out_dir.mkdir()
        handle = makeSyntheticChunkHandle(out_dir, sky_level=sky_level, n_chunks=3)
        info = {}
        star_list = extractStarsFrameInterface(handle, config, chunk_frames=128,
            save_calstars=True, extra_info=info)

        assert star_list
        assert info['snr_noise'] is not None
        assert 0.5 < info['snr_noise']['noise_factor'] < 2.0
        assert info['snr_noise']['n_ff'] == 3

        cal_files = [n for n in os.listdir(out_dir) if n.startswith("CALSTARS_")]
        assert len(cal_files) == 1
        read_stars, chunk_frames = CALSTARS.readCALSTARS(str(out_dir), cal_files[0])
        snr_info = CALSTARS.readCALSTARSSNRInfo(str(out_dir), cal_files[0])
        assert chunk_frames == 128
        assert snr_info['version'] == CALSTARS.SNR_VERSION
        assert snr_info['noise_factor'] == pytest.approx(info['snr_noise']['noise_factor'], abs=0.01)
        assert snr_info['flux_floor'] == pytest.approx(info['snr_noise']['flux_floor'], abs=0.01)

        snrs = [row[6] for _, stars in read_stars for row in stars]
        assert len(snrs) >= 15
        median_snrs.append(float(np.median(snrs)))

    # Background-limited S/N is invariant to a +100 ADU sky pedestal (the CCD equation drops markedly)
    assert median_snrs[1] == pytest.approx(median_snrs[0], rel=0.15)


def testSaveResultsFrameInterfaceWritesTheSNRVersion(tmp_path):
    """ detectStarsAndMeteorsFrameInterface + saveResultsFrameInterface propagate snr_noise to write a v2
        CALSTARS file. """

    from RMS.DetectStarsAndMeteors import detectStarsAndMeteorsFrameInterface, saveResultsFrameInterface

    config = cr.Config()
    config.stationID = "TEST02"
    config.width = 320
    config.height = 240
    config.bit_depth = 8
    config.gamma = 1.0
    config.max_global_intensity = 220
    config.border = 10
    config.neighborhood_size = 10
    config.intensity_threshold = 12
    config.segment_radius = 4
    config.roundness_threshold = 0.5
    config.max_feature_ratio = 0.8
    config.max_stars = 200
    config.ff_min_stars = 999  # skip meteor detection in this star-extraction test

    handle = makeSyntheticChunkHandle(tmp_path, sky_level=40.0, n_chunks=2)
    snr_info = {}
    star_list, meteor_list = detectStarsAndMeteorsFrameInterface(handle, config,
        chunk_frames=128, extra_info=snr_info)
    assert snr_info['snr_noise'] is not None
    assert meteor_list == []

    saveResultsFrameInterface(star_list, meteor_list, handle, config,
        chunk_frames=128, snr_noise=snr_info.get('snr_noise'))

    cal_files = [n for n in os.listdir(tmp_path) if n.startswith("CALSTARS_")]
    assert len(cal_files) == 1
    read_info = CALSTARS.readCALSTARSSNRInfo(str(tmp_path), cal_files[0])
    assert read_info['version'] == CALSTARS.SNR_VERSION
    assert read_info['noise_factor'] == pytest.approx(snr_info['snr_noise']['noise_factor'], abs=0.01)


def testExtractStarsImgHandleBoundsNoiseSamplingAttempts(tmp_path, monkeypatch):
    """ extractStarsImgHandle samples evenly across long inputs and strictly caps extractorNoise attempts
        at 20 even when measurements return NaN. """

    from RMS import ExtractStars
    from RMS.Routines import SkyNoise

    config = cr.Config()
    config.stationID = "TEST03"
    config.width = 320
    config.height = 240
    config.bit_depth = 8
    config.gamma = 1.0
    config.max_global_intensity = 220
    config.border = 10
    config.neighborhood_size = 10
    config.intensity_threshold = 12
    config.segment_radius = 4
    config.roundness_threshold = 0.5
    config.max_feature_ratio = 0.8
    config.max_stars = 200

    # Fast stub for extractStars so a 50-chunk handle runs in milliseconds
    fake_stars = (
        [50.0, 100.0, 150.0, 200.0, 250.0, 80.0],
        [60.0, 80.0, 100.0, 120.0, 140.0, 160.0],
        [80.0]*6, [600.0]*6, [2.8]*6, [40.0]*6, [12.0]*6, [0]*6
    )
    monkeypatch.setattr(ExtractStars, "extractStars", lambda *a, **k: fake_stars)
    monkeypatch.setattr(SkyNoise, "backgroundLimitedSNR", lambda *a, **k: np.full(6, 20.0))

    for return_nan in (False, True):
        calls = []

        def fakeNoise(*a, **k):
            calls.append(k.get('seed'))
            if return_nan:
                return {'noise_factor': np.nan, 'flux_floor_extractor': np.nan, 'flux_floor': np.nan}
            return {'noise_factor': 1.25, 'flux_floor_extractor': 0.04, 'flux_floor': 0.05}

        monkeypatch.setattr(SkyNoise, "extractorNoise", fakeNoise)
        handle = makeSyntheticChunkHandle(tmp_path, sky_level=40.0, n_chunks=50)
        info = {}
        ExtractStars.extractStarsImgHandle(handle, config=config, extra_info=info)

        assert len(calls) == 20
        if return_nan:
            assert info['snr_noise'] is None
        else:
            assert info['snr_noise']['n_ff'] == 20
            assert info['snr_noise']['noise_factor'] == pytest.approx(1.25)
