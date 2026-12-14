"""
Tests of the limiting magnitude of the calibration report and SkyFit2 (log10(S/N) vs magnitude).

The S/N saved in the CALSTARS files is capped at 99.99 and the flux of saturated stars is clipped, so both
flatten the fit at the bright end. SkyFit2 left out only the saturated stars and the calibration report none, so
the two gave different limiting magnitudes for the same stars. Both now leave out the same ones
(limitingMagnitudeExcludeMask).

The S/N of the CALSTARS files counts the background level as noise, which made it 5-16 times too low on real
nights, and the free slope of the fit came out far too flat, so the limiting magnitude at S/N = 5 was 0.3-6 mag
instead of 6-8. The S/N is now measured against the noise the extractor's intensity has on empty sky
(SkyNoise.backgroundLimitedSNR) and the slope is fixed at -0.4. The noise of FF averages is correlated between
neighbouring pixels, so the scatter of the sky pixels alone (white noise) would make the S/N about two times too
high; the tests use white and correlated noise with a known truth.

The SkyFit2 tests run offscreen on a copy of the example station AU000A, and are skipped when Qt is not
available.
"""

import os
import shutil
import tarfile

import numpy as np
import pytest
import scipy.ndimage as ndi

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

    def record(mags, snr_arr, snr_targets=(5, 10), exclude_mask=None, **kwargs):
        result = limitingMagnitude(mags, snr_arr, snr_targets=snr_targets, exclude_mask=exclude_mask, **kwargs)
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

    def record(snr_arr, saturated=None, **kwargs):
        records.append(np.array(snr_arr, dtype=np.float64))
        return orig(snr_arr, saturated=saturated, **kwargs)

    return record


def recordBackgroundSNR(module, records):
    """ A stand-in for backgroundLimitedSNR of the given module which records its inputs and its result.

    Arguments:
        module: [module] The module whose backgroundLimitedSNR is replaced.
        records: [list] A dict with the image ('img'), the star columns ('x', 'y', 'intens', 'fwhm'), the keyword
            arguments ('kwargs') and the result ('snr') of each call is appended to it.

    Return:
        [function] The stand-in.
    """

    orig = module.backgroundLimitedSNR

    def record(img, x_arr, y_arr, intens_arr, fwhm_arr, **kwargs):
        snr_arr = orig(img, x_arr, y_arr, intens_arr, fwhm_arr, **kwargs)
        records.append({'img': np.array(img), 'x': np.array(x_arr, dtype=np.float64),
                        'y': np.array(y_arr, dtype=np.float64), 'intens': np.array(intens_arr, dtype=np.float64),
                        'fwhm': np.array(fwhm_arr, dtype=np.float64), 'kwargs': kwargs, 'snr': snr_arr})
        return snr_arr

    return record


def starImage(stars, fwhm, noise, background=50.0, shape=(200, 300), seed=0, correlated=False):
    """ A synthetic image with Gaussian stars on a flat background with white or correlated noise.

    Arguments:
        stars: [list] (x, y, intensity) of each star.
        fwhm: [float] FWHM of the stars (px).
        noise: [float] Standard deviation of the noise per pixel.

    Keyword arguments:
        background: [float] Background level.
        shape: [tuple] Image shape (rows, columns).
        seed: [int] Seed of the noise.
        correlated: [bool] Smooth the noise with a Gaussian of 1 px (correlated between neighbouring pixels,
            as on FF files), keeping its per-pixel standard deviation. False by default.

    Return:
        img: [ndarray] The image (float).
    """

    rng = np.random.default_rng(seed)
    noise_img = rng.normal(0, 1, shape)
    if correlated:
        noise_img = ndi.gaussian_filter(noise_img, 1.0)
        noise_img /= np.std(noise_img)
    img = background + noise*noise_img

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


def starGrid(shape, spacing, intens, seed):
    """ Stars of one intensity on a grid, each at a random place within a pixel.

    Arguments:
        shape: [tuple] Image shape (rows, columns).
        spacing: [int] Distance between the stars (px), also from the image edges.
        intens: [float or ndarray] Intensity of the stars (one value, or one per star).
        seed: [int] Seed of the places.

    Return:
        [list] (x, y, intensity) of each star.
    """

    # The grid nodes, each moved within a pixel
    rng = np.random.default_rng(seed)
    places = [(x + rng.uniform(-0.5, 0.5), y + rng.uniform(-0.5, 0.5))
              for y in range(spacing, shape[0] - spacing + 1, spacing)
              for x in range(spacing, shape[1] - spacing + 1, spacing)]
    intens = np.broadcast_to(intens, (len(places),))

    return [(x, y, i) for (x, y), i in zip(places, intens)]


def fitStars(img, stars):
    """ Measure stars with the star extractor's fit (ExtractStars.fitPSF) from where the star detection would
        start them (SkyNoise.detectionStart).

    Arguments:
        img: [ndarray] The image.
        stars: [list] (x, y, intensity) of each star.

    Return:
        (x, y, intens, fwhm, true_intens): [tuple of ndarrays] The fitted stars found at their place, and their
            true intensities.
    """

    from RMS.ExtractStars import fitPSF

    from RMS.Routines.SkyNoise import detectionStart

    # Fit all stars from where the star detection would start them
    img = img.astype(np.float32)
    starts = [detectionStart(img, x, y) for x, y, _ in stars]
    x_init = [x for x, _ in starts]
    y_init = [y for _, y in starts]
    x_arr, y_arr, _, intens, sigma_y, sigma_x, _, _, _ = fitPSF(img, np.median(img), x_init, y_init)

    # Match the fitted stars to the true ones (within 2 px)
    out = []
    for x, y, i, sy, sx in zip(x_arr, y_arr, intens, sigma_y, sigma_x):
        dist = [np.hypot(x - xs, y - ys) for xs, ys, _ in stars]
        j = int(np.argmin(dist))
        if dist[j] <= 2.0:
            out.append((x, y, i, 2.355*np.sqrt((sx**2 + sy**2)/2), stars[j][2]))

    return tuple(np.array(col) for col in zip(*out))


@pytest.mark.parametrize("correlated", [False, True])
def testBackgroundLimitedSNRAgreesWithTheScatterOfStars(correlated):
    """ The noise behind the S/N of faint stars is the true scatter of their intensities (stars of one intensity
        measured by the extractor), with white noise and with noise correlated between neighbouring pixels. With
        correlated noise, the scatter of the sky pixels alone (a factor of 1) gives a S/N far too high. """

    from RMS.Routines.SkyNoise import backgroundLimitedSNR, robustStd

    # About 300 faint stars (S/N about 4) on a sky with a noise of 2 counts
    fwhm = 2.4
    noise = 2.0
    shape = (600, 900)
    white_noise = noise*np.sqrt(np.pi*(3*fwhm/2.355)**2)
    intens_true = (10.0 if correlated else 4.5)*white_noise
    stars = starGrid(shape, 40, intens_true, seed=1)
    img = starImage(stars, fwhm, noise, shape=shape, seed=2, correlated=correlated)

    # Measure them as the extractor does
    x_arr, y_arr, intens_arr, fwhm_arr, _ = fitStars(img, stars)
    assert len(x_arr) > 150

    # The true noise of their intensities, and the noise behind their S/N
    true_noise = robustStd(intens_arr)
    snr = backgroundLimitedSNR(img, x_arr, y_arr, intens_arr, fwhm_arr)
    assert np.all(np.isfinite(snr))
    reported_noise = np.median(intens_arr/snr)
    assert abs(reported_noise/true_noise - 1) < 0.15

    # Assuming white noise (#1254 before this fix) is right only for white noise
    snr_white = backgroundLimitedSNR(img, x_arr, y_arr, intens_arr, fwhm_arr, noise_factor=1.0)
    white_reported = np.median(intens_arr/snr_white)
    if correlated:
        assert white_reported/true_noise < 0.6
    else:
        assert abs(white_reported/true_noise - 1) < 0.25


def testBackgroundLimitedSNRSkyLevelAndMissingValues():
    """ The S/N does not depend on the background level (the S/N of the CALSTARS files does), a star without a
        FWHM gets the median FWHM, a star on a sky of one value the median scatter of the sky, and a star off
        the image has no S/N. """

    from RMS.Routines.SkyNoise import backgroundLimitedSNR

    # Stars of different intensities on a sky with a noise of 1.5 counts, the noise factor given
    fwhm = 2.5
    stars = [(40 + 50*i, 40 + 60*j, 100.0*(1 + i + 5*j)) for i in range(5) for j in range(3)]
    x_arr, y_arr, intens_arr = np.array(stars).T
    img = starImage(stars, fwhm, 1.5)
    snr = backgroundLimitedSNR(img, x_arr, y_arr, intens_arr, [fwhm]*len(stars), noise_factor=1.0)
    assert np.all(np.isfinite(snr))

    # A brighter sky with the same noise gives the same S/N
    snr_bright_sky = backgroundLimitedSNR(img + 100, x_arr, y_arr, intens_arr, [fwhm]*len(stars),
                                          noise_factor=1.0)
    assert np.allclose(snr_bright_sky, snr, rtol=1e-4)

    # A star without a FWHM gets the median FWHM, a star off the image has no S/N
    fwhm_arr = [fwhm]*len(stars)
    fwhm_arr[0] = 0
    snr_no_fwhm = backgroundLimitedSNR(img, list(x_arr) + [1000], list(y_arr) + [1000],
                                       list(intens_arr) + [100], fwhm_arr + [fwhm], noise_factor=1.0)
    assert np.allclose(snr_no_fwhm[:-1], snr)
    assert np.isnan(snr_no_fwhm[-1])

    # A star whose sky is of one value (a quiet camera) gets the median scatter of the sky of the others
    flat_sky = img.copy()
    x_last, y_last = int(x_arr[-1]), int(y_arr[-1])
    flat_sky[y_last - 20:y_last + 21, x_last - 20:x_last + 21] = 50.0
    snr_flat = backgroundLimitedSNR(flat_sky, x_arr, y_arr, intens_arr, [fwhm]*len(stars), noise_factor=1.0)
    assert np.all(np.isfinite(snr_flat))
    assert np.allclose(snr_flat[:-1], snr[:-1])

    # Without room for the empty places the noise cannot be measured, and no S/N is given
    assert np.all(np.isnan(backgroundLimitedSNR(img[:40, :40], [20], [20], [100], [fwhm])))


def testLimitingMagnitudeOnASyntheticNight():
    """ The limiting magnitude of a synthetic FF average with correlated noise, from the stars the extractor
        detects, is the magnitude at which the true S/N of a star is 5 (within 0.2 mag: the factor, the truth and
        the median of the stars are each measured to about 5 %). """

    from RMS.Routines.SkyNoise import backgroundLimitedSNR, robustStd

    fwhm = 2.4
    noise = 1.5
    shape = (720, 1280)
    mag_zero = 12.0

    # The truth: the scatter of the extractor's intensity of faint stars (S/N about 4) of one intensity, so the
    #   limiting magnitude at S/N = 5 is where the intensity is 5 times that scatter
    white_noise = noise*np.sqrt(np.pi*(3*fwhm/2.355)**2)
    probe = starGrid(shape, 40, 10*white_noise, seed=3)
    probe_img = np.round(starImage(probe, fwhm, noise, background=40.0, shape=shape, seed=4, correlated=True))
    true_noise = robustStd(fitStars(probe_img, probe)[2])
    lm_true = mag_zero - 2.5*np.log10(5*true_noise)

    # A night: stars from magnitude 2 to 7 (intensity 10**(-0.4*(mag - mag_zero))) on another noise image, of
    #   which those with a true S/N >= 15 are detected (the extractor finds stars down to a S/N of 10-35)
    rng = np.random.default_rng(5)
    places = starGrid(shape, 60, 1.0, seed=6)
    mags = rng.uniform(2.0, 7.0, len(places))
    stars = [(x, y, 10**(-0.4*(m - mag_zero))) for (x, y, _), m in zip(places, mags)]
    img = np.round(starImage(stars, fwhm, noise, background=40.0, shape=shape, seed=7, correlated=True))
    detected = [star for star in stars if star[2] >= 15*true_noise]
    x_arr, y_arr, intens_arr, fwhm_arr, intens_true = fitStars(img, detected)
    mags_detected = mag_zero - 2.5*np.log10(intens_true)

    # The limiting magnitude from the S/N against the measured noise
    snr = backgroundLimitedSNR(img, x_arr, y_arr, intens_arr, fwhm_arr)
    result = limitingMagnitude(mags_detected, snr)
    assert abs(result['lm'][5] - lm_true) < 0.2

    # Assuming white noise puts it far too faint
    snr_white = backgroundLimitedSNR(img, x_arr, y_arr, intens_arr, fwhm_arr, noise_factor=1.0)
    assert limitingMagnitude(mags_detected, snr_white)['lm'][5] - lm_true > 0.5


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
    """ The calibration report measures the S/N of the limiting magnitude against the noise of the extractor's
        intensity on the FF file, away from all its stars, and the matched stars, which the extractor detected,
        are brighter than its S/N = 5 limit. """

    # The report draws its plots without a screen
    import matplotlib
    matplotlib.use('Agg')

    import Utils.CalibrationReport as CalibrationReport

    # Run the report and record its limiting magnitude fit and its S/N measurement
    records = []
    snr_records = []
    monkeypatch.setattr(CalibrationReport, "limitingMagnitude", recordLimitingMagnitude(records))
    monkeypatch.setattr(CalibrationReport.SkyNoise, "backgroundLimitedSNR",
                        recordBackgroundSNR(CalibrationReport.SkyNoise, snr_records))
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

    # The noise was measured with the settings of the star fit, away from all stars of the FF file
    kwargs = snr_records[0]['kwargs']
    assert kwargs['segment_radius'] == config.segment_radius
    assert np.allclose(kwargs['x_avoid'], star_data[:, 1])
    assert np.allclose(kwargs['y_avoid'], star_data[:, 0])
    assert np.all(np.isfinite(snr_records[0]['snr']))

    # The matched stars were detected (the extractor finds stars down to a S/N of about 5-10 against the sky), so
    #   90 % of them are brighter than the S/N = 5 limit
    result = records[0]['result']
    assert result is not None
    assert result['lm'][5] > np.percentile(records[0]['mags'], 90)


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


def pairDetectedStars(SF, pt, indices):
    """ Pair detected stars of the current image, as the automatic pairing does (their position, intensity and
        FWHM), with catalog stars whose magnitudes follow the intensities (12 - 2.5*log10(I)).

    Arguments:
        SF: [module] Utils.SkyFit2.
        pt: [PlateTool] The tool.
        indices: [list] Indices of the detected stars.

    Return:
        [ndarray] The paired detected stars (CALSTARS columns).
    """

    star_data = np.array(pt.getDetectedStars())[indices]
    ra_dec = np.array(pt.platepar.star_list)[:len(indices), 4:6]
    for (y, x, intens, _, fwhm, _, snr, nsat), (ra, dec) in zip(star_data, ra_dec):
        pt.paired_stars.addPair(x, y, fwhm, intens, SF.CatalogStar(ra, dec, 12 - 2.5*np.log10(intens)),
                                snr=snr, saturated=(nsat > 0))

    return star_data


def testSkyFitLimitingMagnitudeFromSkyNoise(plateTool, monkeypatch):
    """ SkyFit2 measures the S/N of its limiting magnitude against the noise of each pair's own measurement: the
        pairs of detected stars against the extractor's noise on the FF file, like the calibration report, and
        the manual picks, whose intensity centroid measures in an aperture, against the noise of that aperture on
        empty sky. """

    SF, pt = plateTool
    from RMS.Routines.SkyNoise import annulusSkyStd

    # 12 detected stars paired as by the automatic pairing, and 3 manual picks on other detected stars
    pt.paired_stars = SF.PairedStars()
    star_data = pairDetectedStars(SF, pt, list(range(12)))
    picks = []
    for (y, x), (ra, dec) in zip(np.array(pt.getDetectedStars())[12:15, :2],
                                 np.array(pt.platepar.star_list)[12:15, 4:6]):
        x_c, y_c, fwhm, intens, snr, saturated = pt.centroid(prev_x_cent=x, prev_y_cent=y)
        pt.paired_stars.addPair(x_c, y_c, fwhm, intens, SF.CatalogStar(ra, dec, 12 - 2.5*np.log10(intens)),
                                snr=snr, saturated=saturated)
        picks.append((x_c, y_c, intens))

    # Run the photometry and record its limiting magnitude fit and its S/N measurement
    records = []
    snr_records = []
    monkeypatch.setattr(SF, "limitingMagnitude", recordLimitingMagnitude(records))
    monkeypatch.setattr(SF, "backgroundLimitedSNR", recordBackgroundSNR(SF, snr_records))
    pt.photometry()

    # One fit; the extractor's S/N measured on the average pixel of the FF file at the detected stars only
    assert len(records) == 1
    assert len(snr_records) == 1
    assert np.array_equal(snr_records[0]['img'], pt.img_handle.ff.avepixel)
    assert np.allclose(snr_records[0]['x'], star_data[:, 1])
    assert np.allclose(snr_records[0]['y'], star_data[:, 0])
    assert np.allclose(snr_records[0]['intens'], star_data[:, 2])
    assert np.array_equal(records[0]['snr'][:12], snr_records[0]['snr'], equal_nan=True)

    # The noise factor was measured on the image with the settings of the star fit
    assert np.isfinite(snr_records[0]['kwargs']['noise_factor'])
    assert snr_records[0]['kwargs']['segment_radius'] == pt.config.segment_radius

    # The manual picks: their intensity over the noise of the aperture of centroid at their sky
    img = pt.limitingMagnitudeImage()
    radius = pt.star_aperture_radius
    aperture_noise = pt.limitingMagnitudeApertureNoise(img, radius)
    assert np.isfinite(aperture_noise) and (aperture_noise > 0)
    img_corr = img.astype(np.float32)
    for (x, y, intens), snr in zip(picks, records[0]['snr'][12:]):
        assert snr == pytest.approx(intens/(aperture_noise*annulusSkyStd(img_corr, x, y, radius, 2*radius)))

    # The paired stars were detected, so 90 % of them are brighter than the S/N = 5 limit
    result = records[0]['result']
    assert result is not None
    assert result['lm'][5] > np.percentile(records[0]['mags'], 90)


def testCentroidApertureIntensityRepeatsCentroid(plateTool):
    """ The measurement of the manual picks' noise is the intensity centroid measures, on stars and on empty
        sky, so the noise is that of the picks' own measurement. """

    SF, pt = plateTool

    img = pt.limitingMagnitudeImage()
    places = [tuple(row) for row in np.array(pt.getDetectedStars())[:5, [1, 0]]] \
        + [(300.3, 200.7), (640.0, 360.5), (900.6, 500.2)]
    for x, y in places:
        intens = pt.centroid(prev_x_cent=x, prev_y_cent=y)[3]
        expected = SF.centroidApertureIntensity(img, x, y, pt.star_aperture_radius, pt.config.gamma,
                                                pt.config.bit_depth)
        assert expected == pytest.approx(intens, rel=1e-4, abs=1e-3)


def testSkyFitPairsFromDetectedStars(plateTool):
    """ The pairs with the position and the intensity of a detected star are told apart from the manual picks,
        also from a pick placed on a detected star (centroid measures its own intensity there). """

    SF, pt = plateTool

    star_data = np.array(pt.getDetectedStars())[:3]
    x_arr = list(star_data[:, 1]) + [star_data[0, 1], 400.0]
    y_arr = list(star_data[:, 0]) + [star_data[0, 0], 300.0]
    intens_arr = list(star_data[:, 2]) + [pt.centroid(prev_x_cent=star_data[0, 1],
                                                      prev_y_cent=star_data[0, 0])[3], 100.0]

    assert list(pt.pairsFromDetectedStars(x_arr, y_arr, intens_arr)) == [True, True, True, False, False]


def manualPick(pt, x, y, radius_pick, radius_pair):
    """ Make a manual pick as with the mouse and the keyboard: click on the star with one aperture radius, change
        the radius (as with the mouse wheel), and pair the pick with the closest catalog star (Return).

    Arguments:
        pt: [PlateTool] The tool.
        x: [float] X coordinate of the star.
        y: [float] Y coordinate of the star.
        radius_pick: [float] The aperture radius when the star is clicked.
        radius_pair: [float] The aperture radius when the pair is made.

    Return:
        [list] The new pair entry.
    """

    from pyqtgraph.Qt import QtCore, QtGui

    # Click on the star in the star picking mode
    pt.star_pick_mode = True
    pt.star_aperture_radius = radius_pick
    pt.mouse_x, pt.mouse_y = x + 0.5, y + 0.5
    pt.handleStarPick(QtCore.Qt.MouseButton.LeftButton, QtCore.Qt.KeyboardModifier.NoModifier)

    # Another radius, then pair it
    pt.star_aperture_radius = radius_pair
    pt.keyPressEvent(QtGui.QKeyEvent(QtCore.QEvent.Type.KeyPress, QtCore.Qt.Key.Key_Return,
                                     QtCore.Qt.KeyboardModifier.NoModifier))

    return pt.paired_stars.paired_stars[-1]


def testSkyFitManualPicksKeepTheirApertureRadius(plateTool):
    """ A manual pick keeps the aperture radius centroid measured it with, also when the radius is changed before
        the pair is made and when other pairs are removed. """

    SF, pt = plateTool

    star_data = np.array(pt.getDetectedStars())
    pt.paired_stars = SF.PairedStars()
    first = manualPick(pt, star_data[20, 1], star_data[20, 0], 3.0, 6.0)
    second = manualPick(pt, star_data[21, 1], star_data[21, 0], 6.0, 4.0)
    assert first[4].aperture_radius == 3.0
    assert second[4].aperture_radius == 6.0

    # The intensity of the pick is the one measured with its radius
    pt.star_aperture_radius = 3.0
    assert first[3] == pytest.approx(pt.centroid(prev_x_cent=first[0], prev_y_cent=first[1])[3], rel=1e-6)

    # Removing the first pair leaves the radius of the second with it
    pt.paired_stars.removeClosestPair(first[0], first[1])
    assert len(pt.paired_stars) == 1
    assert pt.paired_stars.paired_stars[0][4].aperture_radius == 6.0


def testSkyFitManualPickSNRWithItsOwnRadius(plateTool, monkeypatch):
    """ The S/N of each manual pick in the limiting magnitude is measured with the noise of the aperture radius it
        was measured with; a pick without a known radius (older states and pair files) takes the current one. """

    SF, pt = plateTool
    from RMS.Routines.SkyNoise import annulusSkyStd

    # 12 detected stars, and manual picks measured with the radii 3 and 6 px and one without a radius
    pt.paired_stars = SF.PairedStars()
    pairDetectedStars(SF, pt, list(range(12)))
    picks = []
    for (y, x), (ra, dec), radius in zip(np.array(pt.getDetectedStars())[12:15, :2],
                                         np.array(pt.platepar.star_list)[12:15, 4:6], (3.0, 6.0, None)):
        pt.star_aperture_radius = 5.0 if radius is None else radius
        x_c, y_c, fwhm, intens, snr, saturated = pt.centroid(prev_x_cent=x, prev_y_cent=y)
        star = SF.CatalogStar(ra, dec, 12 - 2.5*np.log10(intens))
        if radius is not None:
            star.aperture_radius = radius
        pt.paired_stars.addPair(x_c, y_c, fwhm, intens, star, snr=snr, saturated=saturated)
        picks.append((x_c, y_c, intens, 5.0 if radius is None else radius))

    # The current radius is 5 px; record the limiting magnitude fit
    pt.star_aperture_radius = 5.0
    records = []
    monkeypatch.setattr(SF, "limitingMagnitude", recordLimitingMagnitude(records))
    pt.photometry()

    # Each pick against the aperture noise of its own radius
    img = pt.limitingMagnitudeImage()
    for (x, y, intens, radius), snr in zip(picks, records[0]['snr'][12:]):
        noise = pt.limitingMagnitudeApertureNoise(img, radius)
        assert snr == pytest.approx(intens/(noise*annulusSkyStd(img.astype(np.float32), x, y, radius, 2*radius)))

    # The noise of each radius (and gamma) is kept for the image
    assert sorted(pt._lm_aperture_noise_cache[1].keys()) == [(3.0, pt.config.gamma), (5.0, pt.config.gamma),
                                                             (6.0, pt.config.gamma)]


def testSkyFitPickRadiusSavedWithStateAndPairsFile(plateTool):
    """ The aperture radius of a manual pick is saved with the pairs file and the state (a pickle of the pairs),
        and pairs of older files and states, which do not have it, give None (the current radius is used). """

    import json
    import pickle

    SF, pt = plateTool

    # A manual pick with a radius and a pair without one
    star_data = np.array(pt.getDetectedStars())
    pt.paired_stars = SF.PairedStars()
    manualPick(pt, star_data[20, 1], star_data[20, 0], 3.5, 5.0)
    pairDetectedStars(SF, pt, [0])

    # The pairs file round trip
    pt.savePairs()
    pt.paired_stars = SF.PairedStars()
    pt.loadPairs()
    assert [entry[4].aperture_radius for entry in pt.paired_stars.paired_stars] == [3.5, None]

    # A pairs file written before the radius was saved
    path = pt._pairsFilePath()
    with open(path) as f:
        data = json.load(f)
    for pairs in data['images'].values():
        for pair in pairs['pairs']:
            pair.pop('aperture_radius', None)
    with open(path, 'w') as f:
        json.dump(data, f)
    pt.loadPairs()
    assert [entry[4].aperture_radius for entry in pt.paired_stars.paired_stars] == [None, None]

    # The pickle of the state keeps the radius, and an object pickled before the radius existed has none
    star = SF.CatalogStar(10.0, 20.0, 3.0)
    star.aperture_radius = 4.5
    assert pickle.loads(pickle.dumps(star)).aperture_radius == 4.5
    old_star = SF.CatalogStar(10.0, 20.0, 3.0)
    state = old_star.__dict__.copy()
    restored = SF.CatalogStar.__new__(SF.CatalogStar)
    restored.__dict__.update(state)
    assert restored.aperture_radius is None


def testSkyFitAutomaticPairsStayExtractorPairsAfterRedetection(plateTool, monkeypatch):
    """ The pairs of an automatic alignment keep that their intensity is the extractor's, with the settings of the
        star fit at the time of pairing, when the stars are re-detected with other settings or the re-detection
        is switched on: their S/N is measured with the extractor's noise factor for those settings. Pairs
        without the stored measurement (older states and pair files) are inferred from the current detections. """

    SF, pt = plateTool

    # The automatic alignment pairs the detected stars
    assert pt._runQuickAlignment(pointing_only=True)
    n_pairs = len(pt.paired_stars)
    assert n_pairs > 20
    settings_at_pairing = tuple(pt.activeStarFitSettings())
    for entry in pt.paired_stars.paired_stars:
        assert entry[4].measured_by == 'extractor'
        assert tuple(entry[4].star_fit_settings) == settings_at_pairing

    # The stars are re-detected with other settings (moved by a pixel, other intensities) and the re-detection
    #   is switched on
    redetected = np.array(pt.getDetectedStars(), dtype=np.float64)
    redetected[:, :2] += 1.0
    redetected[:, 2] *= 1.3
    ff_name = SF.convertFRNameToFF(pt.img_handle.name())
    pt.star_detection_override_data = {ff_name: redetected}
    pt.star_detection_override_enabled = True
    pt.override_segment_radius = pt.config.segment_radius + 2
    pt.override_roundness_threshold = 0.3
    pt.override_max_feature_ratio = 0.9
    pt.override_gamma = pt.config.gamma
    assert tuple(pt.activeStarFitSettings()) != settings_at_pairing

    # Record the extractor's S/N and the settings of its noise factors
    snr_records = []
    factor_settings = []
    orig_factor = SF.PlateTool.limitingMagnitudeNoiseFactor

    def recordFactor(self, img, fwhm, star_fit_settings=None):
        factor_settings.append(star_fit_settings)
        return orig_factor(self, img, fwhm, star_fit_settings=star_fit_settings)

    monkeypatch.setattr(SF.PlateTool, "limitingMagnitudeNoiseFactor", recordFactor)
    monkeypatch.setattr(SF, "backgroundLimitedSNR", recordBackgroundSNR(SF, snr_records))
    pt.photometry()

    # All pairs measured as extractor pairs, with the settings at the time of pairing
    assert len(snr_records) == 1
    assert len(snr_records[0]['x']) == n_pairs
    assert snr_records[0]['kwargs']['segment_radius'] == settings_at_pairing[0]
    assert factor_settings == [settings_at_pairing]

    # Pairs without the stored measurement fall back to the current detections, which no longer have them
    for entry in pt.paired_stars.paired_stars:
        entry[4].measured_by = None
        entry[4].star_fit_settings = None
    assert not np.any(pt.pairsFromDetectedStars([e[0] for e in pt.paired_stars.paired_stars],
                                                [e[1] for e in pt.paired_stars.paired_stars],
                                                [e[3] for e in pt.paired_stars.paired_stars]))


def testSkyFitPairMeasurementSavedWithThePairsFile(plateTool):
    """ The measurement of the pairs (extractor with its settings, or manual pick with its radius) is saved with
        the pairs file and loaded back; pairs of an older file have none. """

    SF, pt = plateTool

    # An automatic pair and a manual pick
    star_data = np.array(pt.getDetectedStars())
    pt.paired_stars = SF.PairedStars()
    pt.paired_stars.addPair(star_data[0, 1], star_data[0, 0], star_data[0, 4], star_data[0, 2],
                            pt.tagDetectedStarPair(SF.CatalogStar(10.0, 20.0, 3.0)))
    manualPick(pt, star_data[20, 1], star_data[20, 0], 3.5, 5.0)

    # The round trip
    pt.savePairs()
    pt.paired_stars = SF.PairedStars()
    pt.loadPairs()
    objs = [entry[4] for entry in pt.paired_stars.paired_stars]
    assert [obj.measured_by for obj in objs] == ['extractor', 'aperture']
    assert tuple(objs[0].star_fit_settings) == tuple(pt.activeStarFitSettings())
    assert objs[1].star_fit_settings is None
    assert [obj.aperture_radius for obj in objs] == [None, 3.5]


def testSkyFitManualPickKeepsItsGamma(plateTool, monkeypatch):
    """ A manual pick keeps the gamma centroid measured it with when the gamma is changed before the pair is made
        (in the Star Detection tab), its S/N uses the aperture noise and the sky scatter of that gamma, and the
        gamma is saved with the pairs file (an older file has none: the current gamma is used). """

    SF, pt = plateTool
    from RMS.Routines.Image import gammaCorrectionImage
    from RMS.Routines.SkyNoise import annulusSkyStd

    # A pick measured with gamma 1.0, the gamma changed to 0.8 before the pairing
    star_data = np.array(pt.getDetectedStars())
    pt.paired_stars = SF.PairedStars()
    pairDetectedStars(SF, pt, list(range(12)))
    pt.config.gamma = 1.0
    pt.star_pick_mode = True
    pt.star_aperture_radius = 5.0
    pt.mouse_x, pt.mouse_y = star_data[20, 1] + 0.5, star_data[20, 0] + 0.5
    from pyqtgraph.Qt import QtCore, QtGui
    pt.handleStarPick(QtCore.Qt.MouseButton.LeftButton, QtCore.Qt.KeyboardModifier.NoModifier)
    pt.config.gamma = 0.8
    pt.keyPressEvent(QtGui.QKeyEvent(QtCore.QEvent.Type.KeyPress, QtCore.Qt.Key.Key_Return,
                                     QtCore.Qt.KeyboardModifier.NoModifier))
    pick = pt.paired_stars.paired_stars[-1]
    assert pick[4].aperture_gamma == 1.0

    # Its S/N with the aperture noise and the sky scatter of gamma 1.0
    records = []
    monkeypatch.setattr(SF, "limitingMagnitude", recordLimitingMagnitude(records))
    pt.photometry()
    img = pt.limitingMagnitudeImage()
    noise = pt.limitingMagnitudeApertureNoise(img, 5.0, gamma=1.0)
    img_corr = gammaCorrectionImage(img.astype(np.float32), 1.0, bp=0, wp=(2**pt.config.bit_depth - 1),
                                    out_type=np.float32)
    assert records[0]['snr'][-1] == pytest.approx(pick[3]/(noise*annulusSkyStd(img_corr, pick[0], pick[1], 5.0,
                                                                                 10.0)))
    assert (5.0, 0.8) not in pt._lm_aperture_noise_cache[1]

    # The pairs file keeps the gamma
    pt.savePairs()
    pt.paired_stars = SF.PairedStars()
    pt.loadPairs()
    assert pt.paired_stars.paired_stars[-1][4].aperture_gamma == 1.0
    assert pt.paired_stars.paired_stars[0][4].aperture_gamma is None


def testSkyFitRedetectionKeepsItsSettings(plateTool):
    """ A re-detection of the image keeps the settings of the star fit it was made with: changing the sliders of
        the Star Detection tab afterwards does not change the settings the detected stars and their pairs are
        measured with. """

    SF, pt = plateTool

    # Re-detect with a segment radius of 5 px and a roundness threshold of 0.4
    pt.override_segment_radius = 5
    pt.override_roundness_threshold = 0.4
    pt.override_max_feature_ratio = 0.8
    pt.override_gamma = pt.config.gamma
    pt.redetectStars()
    ff_name = SF.convertFRNameToFF(pt.img_handle.name())
    assert pt.star_detection_override_enabled
    assert ff_name in pt.star_detection_override_data
    settings = (5, 0.4, 0.8, pt.config.gamma)
    assert tuple(pt.star_detection_override_settings[ff_name]) == settings

    # The sliders changed without re-detecting
    pt.updateSegmentRadius(8)
    pt.updateRoundnessThreshold(0.2)
    assert tuple(pt.activeStarFitSettings()) == settings

    # The automatic pairs made now are tagged with the settings of the re-detection
    obj = pt.tagDetectedStarPair(SF.CatalogStar(10.0, 20.0, 3.0))
    assert tuple(obj.star_fit_settings) == settings


def testSkyFitCalstarsSettingsKeptWhenTheConfigChanges(plateTool):
    """ The settings of the star fit of the CALSTARS stars are those of the config they were loaded with: writing
        new star detection settings into the config (File Manager save), loading another config (File Manager)
        or switching the re-detection on and off does not change them, and the gamma of the CALSTARS is restored
        when the re-detection is switched off; loading the CALSTARS again takes the settings of the config. """

    SF, pt = plateTool
    import RMS.ConfigReader as cr

    # The settings when the CALSTARS were loaded
    loaded = (pt.config.segment_radius, pt.config.roundness_threshold, pt.config.max_feature_ratio,
              pt.config.gamma)
    assert tuple(pt.calstars_star_fit_settings) == loaded
    assert tuple(pt.activeStarFitSettings()) == loaded

    # The File Manager writes the star detection settings into the loaded config
    pt.config.segment_radius = loaded[0] + 3
    pt.config.roundness_threshold = 0.2
    pt.config.max_feature_ratio = 0.95
    assert tuple(pt.activeStarFitSettings()) == loaded
    assert tuple(pt.tagDetectedStarPair(SF.CatalogStar(10.0, 20.0, 3.0)).star_fit_settings) == loaded

    # Another config loaded by the File Manager, with another gamma
    config_path = os.path.join(pt.dir_path, '.config')
    new_config = cr.parse(config_path)
    new_config.gamma = 0.7
    pt.config = new_config
    assert tuple(pt.activeStarFitSettings()) == loaded

    # The re-detection switched on with another gamma and off again: the CALSTARS gamma is restored
    pt.override_gamma = 0.6
    pt.toggleStarDetectionOverride()
    assert pt.config.gamma == 0.6
    pt.toggleStarDetectionOverride()
    assert pt.config.gamma == loaded[3]
    assert tuple(pt.activeStarFitSettings()) == loaded

    # Loading the CALSTARS again takes the settings of the config of that time
    pt.config.segment_radius = 6
    pt.loadCalstars()
    assert tuple(pt.calstars_star_fit_settings) == (6, pt.config.roundness_threshold,
                                                    pt.config.max_feature_ratio, pt.config.gamma)
