"""
Tests of the stars left out of the limiting magnitude fit (log10(S/N) vs magnitude).

The S/N saved in the CALSTARS files is capped at 99.99 and the flux of saturated stars is clipped, so both
flatten the fit at the bright end. SkyFit2 left out only the saturated stars and the calibration report none, so
the two gave different limiting magnitudes for the same stars. Both now leave out the same ones
(limitingMagnitudeExcludeMask).

The SkyFit2 test runs offscreen on a copy of the example station AU000A, and is skipped when Qt is not available.
"""

import os
import shutil
import tarfile

import numpy as np
import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import RMS.ConfigReader as cr
from RMS.Astrometry.ApplyAstrometry import limitingMagnitude
from RMS.Formats.CALSTARS import readCALSTARS, writeCALSTARS


REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATIONS_ARCHIVE = os.path.join(REPO_DIR, "Tests", "ExampleStationData", "stations.tar.bz2")

# S/N given to the saturated stars in the tests, to find them among the stars of the fit
SATURATED_SNR = 12.34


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


def recordLimitingMagnitude(records):
    """ A stand-in for limitingMagnitude which records the S/N and the exclusion mask of each fit.

    Arguments:
        records: [list] The (snr_arr, exclude_mask) of each fit are appended to it.

    Return:
        [function] The stand-in.
    """

    def record(mags, snr_arr, snr_targets=(5, 10), exclude_mask=None):
        records.append((np.array(snr_arr, dtype=np.float64), exclude_mask))
        return limitingMagnitude(mags, snr_arr, snr_targets=snr_targets, exclude_mask=exclude_mask)

    return record


def testExcludeMaskFlagsCappedAndSaturatedStars():
    """ The stars at the S/N cap and the saturated ones are flagged; an unknown saturation (-1 in older CALSTARS
        files, or None) is not saturated. """

    from RMS.Astrometry.ApplyAstrometry import limitingMagnitudeExcludeMask

    # Capped, saturated, normal, unknown saturation, above the cap (a S/N measured in SkyFit2)
    snr = np.array([99.99, 50.0, 30.0, 10.0, 120.0])
    saturated = np.array([0, 3, 0, -1, 0])

    # With the number of saturated pixels, without it, and with saturation flags
    assert list(limitingMagnitudeExcludeMask(snr, saturated=saturated)) == [True, True, False, False, True]
    assert list(limitingMagnitudeExcludeMask(snr)) == [True, False, False, False, True]
    assert list(limitingMagnitudeExcludeMask(list(snr), saturated=[False, True, False, False, False])) \
        == [True, True, False, False, True]


def testCalibrationReportExcludesCappedAndSaturatedStars(stationDir, monkeypatch):
    """ The limiting magnitude fit of the calibration report leaves out the stars at the S/N cap and the saturated
        ones of the CALSTARS file. """

    # The report draws its plots without a screen
    import matplotlib
    matplotlib.use('Agg')

    import Utils.CalibrationReport as CalibrationReport

    # Put three stars at the S/N cap and saturate three others in the CALSTARS file
    calstars_name = [f for f in os.listdir(stationDir) if f.startswith("CALSTARS")][0]
    star_list, chunk_frames = readCALSTARS(stationDir, calstars_name)
    ff_name, star_data = star_list[0]
    star_data = [list(star) for star in star_data]
    for star in star_data[:3]:
        star[6] = 99.99
    for star in star_data[3:6]:
        star[6] = SATURATED_SNR
        star[7] = 4
    writeCALSTARS([[ff_name, star_data]], stationDir, calstars_name, "AU000A", 720, 1280,
                  chunk_frames=chunk_frames)

    # Run the report and record its limiting magnitude fit
    records = []
    monkeypatch.setattr(CalibrationReport, "limitingMagnitude", recordLimitingMagnitude(records))
    config = cr.loadConfigFromDirectory('.config', stationDir)
    CalibrationReport.generateCalibrationReport(config, stationDir)

    # One fit
    assert len(records) == 1
    snr_arr, exclude_mask = records[0]

    # The capped and the saturated stars were matched, and are exactly the ones left out
    expected = (snr_arr >= 99.99) | (snr_arr == SATURATED_SNR)
    assert np.sum(snr_arr >= 99.99) == 3
    assert np.sum(snr_arr == SATURATED_SNR) == 3
    assert exclude_mask is not None
    assert list(exclude_mask) == list(expected)


@pytest.fixture
def plateTool(stationDir, monkeypatch):
    """ A SkyFit2 PlateTool on a fresh copy of the example station, without its message boxes. """

    # SkyFit2 needs Qt
    pytest.importorskip("pyqtgraph")

    try:
        import Utils.SkyFit2 as SF
    except SystemExit:
        pytest.skip("SkyFit2 could not import its Qt dependencies")

    from pyqtgraph.Qt import QtWidgets
    import RMS.Routines.CustomPyqtgraphClasses as CPC

    # The offscreen Qt application
    app = QtWidgets.QApplication.instance()
    if app is None:
        try:
            app = QtWidgets.QApplication([])
        except Exception as e:
            pytest.skip("No Qt application could be created: {}".format(e))

    # No message boxes
    monkeypatch.setattr(SF, "qmessagebox", lambda *a, **k: None)
    monkeypatch.setattr(CPC, "qmessagebox", lambda *a, **k: None)

    pt = SF.PlateTool(stationDir, cr.loadConfigFromDirectory('.config', stationDir))
    app.processEvents()

    yield SF, pt

    # Close the tool
    pt.close()
    pt.deleteLater()
    app.processEvents()


def testSkyFitLimitingMagnitudeExcludesCappedAndSaturatedStars(plateTool, monkeypatch):
    """ The limiting magnitude fit of SkyFit2 leaves out the stars at the S/N cap, like the calibration report,
        and the saturated ones. """

    SF, pt = plateTool

    # Pair 12 stars of the platepar: three at the S/N cap, one saturated
    pt.paired_stars = SF.PairedStars()
    for i, (x, y, intens, ra, dec, mag) in enumerate(np.array(pt.platepar.star_list)[:12, 1:]):
        snr = 99.99 if i < 3 else 5.0 + i
        pt.paired_stars.addPair(x, y, 2.0, intens, SF.CatalogStar(ra, dec, mag), snr=snr, saturated=(i == 3))

    # Run the photometry and record its limiting magnitude fit
    records = []
    monkeypatch.setattr(SF, "limitingMagnitude", recordLimitingMagnitude(records))
    pt.photometry()

    # One fit, without the first four stars
    assert len(records) == 1
    _, exclude_mask = records[0]
    assert list(exclude_mask) == [True]*4 + [False]*8
