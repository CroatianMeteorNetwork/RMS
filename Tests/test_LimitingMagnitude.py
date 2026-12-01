"""
Tests of the limiting magnitude of the calibration report and SkyFit2 (log10(S/N) vs magnitude).

The S/N saved in the CALSTARS files is capped at 99.99 and the flux of saturated stars is clipped, so both
flatten the fit at the bright end. SkyFit2 left out only the saturated stars and the calibration report none, so
the two gave different limiting magnitudes for the same stars. Both now leave out the same ones
(limitingMagnitudeExcludeMask).

The S/N of the CALSTARS files counts the background level as noise, which made it 5-16 times too low on real
nights, and the free slope of the fit came out far too flat, so the limiting magnitude at S/N = 5 was 0.3-6 mag
instead of 6-8. The S/N is now measured against the noise of the sky around each star
(Image.backgroundLimitedSNR) and the slope is fixed at -0.4.

The SkyFit2 tests run offscreen on a copy of the example station AU000A, and are skipped when Qt is not
available.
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
from RMS.Formats.FFfile import read as readFF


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
    """ A stand-in for limitingMagnitude which records the inputs and the result of each fit.

    Arguments:
        records: [list] A dict with the magnitudes ('mags'), the S/N ('snr'), the exclusion mask ('exclude')
            and the result ('result') of each fit is appended to it.

    Return:
        [function] The stand-in.
    """

    def record(mags, snr_arr, snr_targets=(5, 10), exclude_mask=None):
        result = limitingMagnitude(mags, snr_arr, snr_targets=snr_targets, exclude_mask=exclude_mask)
        records.append({'mags': np.array(mags, dtype=np.float64), 'snr': np.array(snr_arr, dtype=np.float64),
                        'exclude': exclude_mask, 'result': result})
        return result

    return record


def recordExcludeMask(module, records):
    """ A stand-in for limitingMagnitudeExcludeMask of the given module which records the S/N it gets (the S/N
        of the CALSTARS file or of the pairs).

    Arguments:
        module: [module] The module whose limitingMagnitudeExcludeMask is replaced.
        records: [list] The S/N of each call is appended to it.

    Return:
        [function] The stand-in.
    """

    orig = module.limitingMagnitudeExcludeMask

    def record(snr_arr, saturated=None):
        records.append(np.array(snr_arr, dtype=np.float64))
        return orig(snr_arr, saturated=saturated)

    return record


def recordBackgroundSNR(module, records):
    """ A stand-in for backgroundLimitedSNR of the given module which records its inputs and its result.

    Arguments:
        module: [module] The module whose backgroundLimitedSNR is replaced.
        records: [list] A dict with the image ('img'), the star columns ('x', 'y', 'intens', 'fwhm') and the
            result ('snr') of each call is appended to it.

    Return:
        [function] The stand-in.
    """

    orig = module.backgroundLimitedSNR

    def record(img, x_arr, y_arr, intens_arr, fwhm_arr, **kwargs):
        snr_arr = orig(img, x_arr, y_arr, intens_arr, fwhm_arr, **kwargs)
        records.append({'img': np.array(img), 'x': np.array(x_arr, dtype=np.float64),
                        'y': np.array(y_arr, dtype=np.float64), 'intens': np.array(intens_arr, dtype=np.float64),
                        'fwhm': np.array(fwhm_arr, dtype=np.float64), 'snr': snr_arr})
        return snr_arr

    return record


def starImage(stars, fwhm, noise, background=50.0, shape=(200, 300), seed=0):
    """ A synthetic image with Gaussian stars on a flat background with white noise.

    Arguments:
        stars: [list] (x, y, intensity) of each star.
        fwhm: [float] FWHM of the stars (px).
        noise: [float] Standard deviation of the noise per pixel.

    Keyword arguments:
        background: [float] Background level.
        shape: [tuple] Image shape (rows, columns).
        seed: [int] Seed of the noise.

    Return:
        img: [ndarray] The image (float).
    """

    rng = np.random.default_rng(seed)
    img = background + rng.normal(0, noise, shape)

    # Add the stars, normalized to their intensities
    sigma = fwhm/2.355
    y_ind, x_ind = np.indices(shape)
    for x, y, intens in stars:
        img += intens*np.exp(-((x_ind - x)**2 + (y_ind - y)**2)/(2*sigma**2))/(2*np.pi*sigma**2)

    return img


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

    # Run the report and record its limiting magnitude fit, and the CALSTARS S/N of its exclusion
    records = []
    calstars_snr = []
    monkeypatch.setattr(CalibrationReport, "limitingMagnitude", recordLimitingMagnitude(records))
    monkeypatch.setattr(CalibrationReport, "limitingMagnitudeExcludeMask",
                        recordExcludeMask(CalibrationReport, calstars_snr))
    config = cr.loadConfigFromDirectory('.config', stationDir)
    CalibrationReport.generateCalibrationReport(config, stationDir)

    # One fit
    assert len(records) == 1
    assert len(calstars_snr) == 1
    snr_arr = calstars_snr[0]
    exclude_mask = records[0]['exclude']

    # The capped and the saturated stars were matched, and are exactly the ones left out
    expected = (snr_arr >= 99.99) | (snr_arr == SATURATED_SNR)
    assert np.sum(snr_arr >= 99.99) == 3
    assert np.sum(snr_arr == SATURATED_SNR) == 3
    assert exclude_mask is not None
    assert list(exclude_mask) == list(expected)


def testBackgroundLimitedSNRMeasuresTheSkyNoise():
    """ The S/N of stars is their intensity over the measured sky noise of the star area, and does not depend on
        the background level (the S/N of the CALSTARS files does). """

    from RMS.Routines.Image import backgroundLimitedSNR

    # Stars of different intensities on a sky with a noise of 1.5 counts
    fwhm = 2.5
    noise = 1.5
    stars = [(40 + 50*i, 40 + 60*j, 100.0*(1 + i + 5*j)) for i in range(5) for j in range(3)]
    x_arr, y_arr, intens_arr = np.array(stars).T
    img = starImage(stars, fwhm, noise)

    # The expected S/N: the intensity over the noise of the sum over the 3 sigma ellipse
    star_px_area = np.pi*(3*fwhm/2.355)**2
    expected = intens_arr/(noise*np.sqrt(star_px_area))

    snr = backgroundLimitedSNR(img, x_arr, y_arr, intens_arr, [fwhm]*len(stars))
    assert np.allclose(snr, expected, rtol=0.1)

    # A brighter sky with the same noise gives the same S/N
    snr_bright_sky = backgroundLimitedSNR(img + 100, x_arr, y_arr, intens_arr, [fwhm]*len(stars))
    assert np.allclose(snr_bright_sky, snr, rtol=1e-4)

    # A star without a FWHM gets the median FWHM, a star off the image has no S/N
    fwhm_arr = [fwhm]*len(stars)
    fwhm_arr[0] = 0
    snr_no_fwhm = backgroundLimitedSNR(img, list(x_arr) + [1000], list(y_arr) + [1000],
                                       list(intens_arr) + [100], fwhm_arr + [fwhm])
    assert np.allclose(snr_no_fwhm[:-1], snr)
    assert np.isnan(snr_no_fwhm[-1])


def testLimitingMagnitudeWithADetectionThreshold():
    """ Stars detected only above a S/N threshold, with scatter in their S/N, give the true limiting magnitude
        (no bias from a fitted slope). """

    # The true limiting magnitude at S/N = 5, and the S/N = 10 one with the slope of -0.4
    lm_true = 7.0
    lm10_true = lm_true - 2.5*np.log10(2)

    # 100 nights of 40 stars between magnitudes 2 and 6.5, with a scatter of 0.15 dex in the S/N, of which only
    #   the stars with S/N >= 15 are detected
    lm5_list = []
    lm10_list = []
    for seed in range(100):
        rng = np.random.default_rng(seed)
        mags = rng.uniform(2.0, 6.5, 40)
        snr = 5*10**(0.4*(lm_true - mags))*10**rng.normal(0, 0.15, len(mags))
        detected = snr >= 15

        result = limitingMagnitude(mags[detected], snr[detected])
        lm5_list.append(result['lm'][5])
        lm10_list.append(result['lm'][10])

    # No bias, and a small scatter from night to night
    assert abs(np.mean(lm5_list) - lm_true) < 0.1
    assert abs(np.mean(lm10_list) - lm10_true) < 0.1
    assert np.std(lm5_list) < 0.1


def testCalibrationReportLimitingMagnitudeFromSkyNoise(stationDir, monkeypatch):
    """ The calibration report measures the S/N of the limiting magnitude against the sky noise of the FF file,
        and all matched stars, which the extractor detected, are brighter than its S/N = 10 limit. """

    # The report draws its plots without a screen
    import matplotlib
    matplotlib.use('Agg')

    import Utils.CalibrationReport as CalibrationReport

    # Run the report and record its limiting magnitude fit and its S/N measurement
    records = []
    snr_records = []
    monkeypatch.setattr(CalibrationReport, "limitingMagnitude", recordLimitingMagnitude(records))
    monkeypatch.setattr(CalibrationReport.Image, "backgroundLimitedSNR",
                        recordBackgroundSNR(CalibrationReport.Image, snr_records))
    config = cr.loadConfigFromDirectory('.config', stationDir)
    CalibrationReport.generateCalibrationReport(config, stationDir)

    # One fit, with the measured S/N
    assert len(records) == 1
    assert len(snr_records) == 1
    assert np.array_equal(records[0]['snr'], snr_records[0]['snr'], equal_nan=True)

    # The S/N was measured on the average pixel of the FF file of the CALSTARS stars (no dark or flat here)
    calstars_name = [f for f in os.listdir(stationDir) if f.startswith("CALSTARS")][0]
    ff_name, star_data = readCALSTARS(stationDir, calstars_name)[0][0]
    ff = readFF(stationDir, ff_name)
    assert np.array_equal(snr_records[0]['img'], ff.avepixel)
    star_data = np.array(star_data)
    for x, y, intens, fwhm in zip(snr_records[0]['x'], snr_records[0]['y'], snr_records[0]['intens'],
                                  snr_records[0]['fwhm']):
        i = np.argmin(np.hypot(star_data[:, 1] - x, star_data[:, 0] - y))
        assert np.allclose(star_data[i, [1, 0, 2, 4]], [x, y, intens, fwhm])

    # The matched stars were detected, so 90 % of them are brighter than the S/N = 10 limit
    result = records[0]['result']
    assert result is not None
    assert result['lm'][10] > np.percentile(records[0]['mags'], 90)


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
    assert list(records[0]['exclude']) == [True]*4 + [False]*8


def testSkyFitLimitingMagnitudeFromSkyNoise(plateTool, monkeypatch):
    """ SkyFit2 measures the S/N of its limiting magnitude against the sky noise of the FF file, like the
        calibration report. """

    SF, pt = plateTool

    # Pair 12 stars of the platepar
    star_list = np.array(pt.platepar.star_list)[:12, 1:]
    pt.paired_stars = SF.PairedStars()
    for x, y, intens, ra, dec, mag in star_list:
        pt.paired_stars.addPair(x, y, 2.0, intens, SF.CatalogStar(ra, dec, mag), snr=5.0, saturated=False)

    # Run the photometry and record its limiting magnitude fit and its S/N measurement
    records = []
    snr_records = []
    monkeypatch.setattr(SF, "limitingMagnitude", recordLimitingMagnitude(records))
    monkeypatch.setattr(SF, "backgroundLimitedSNR", recordBackgroundSNR(SF, snr_records))
    pt.photometry()

    # One fit, with the S/N measured on the average pixel of the FF file at the paired stars
    assert len(records) == 1
    assert len(snr_records) == 1
    assert np.array_equal(records[0]['snr'], snr_records[0]['snr'], equal_nan=True)
    assert np.array_equal(snr_records[0]['img'], pt.img_handle.ff.avepixel)
    assert np.allclose(snr_records[0]['x'], star_list[:, 0])
    assert np.allclose(snr_records[0]['y'], star_list[:, 1])
    assert np.allclose(snr_records[0]['intens'], star_list[:, 2])

    # The paired stars were detected, so 90 % of them are brighter than the S/N = 10 limit
    result = records[0]['result']
    assert result is not None
    assert result['lm'][10] > np.percentile(records[0]['mags'], 90)
