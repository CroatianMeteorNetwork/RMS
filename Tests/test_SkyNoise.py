"""
Tests of the noise of measurements on the sky (RMS.Routines.SkyNoise).

The noise of the FF averages of the video cameras is correlated between neighbouring pixels, so the noise of a
star's intensity is not the per-pixel scatter times the square root of the number of pixels. The helpers measure
the noise of a measurement by making the same measurement on empty sky. Here they are checked against the known
truth on synthetic images: white noise, and correlated noise (white noise smoothed with a Gaussian of 1 px, which
makes the noise of a star-sized sum about two times the white-noise expectation, as on real FF files).
"""

import math

import numpy as np
import pytest
import scipy.ndimage as ndi

from RMS.Routines import SkyNoise


def noiseImage(shape, noise, correlated, seed, background=40.0):
    """ A flat sky with white or correlated noise of a given per-pixel standard deviation.

    Arguments:
        shape: [tuple] Image shape (rows, columns).
        noise: [float] Standard deviation of the noise per pixel.
        correlated: [bool] Smooth the white noise with a Gaussian of 1 px (correlated noise), or not.
        seed: [int] Seed of the noise.

    Keyword arguments:
        background: [float] Background level.

    Return:
        img: [ndarray] The image (float).
    """

    rng = np.random.RandomState(seed)
    white = rng.normal(0, 1, shape)

    # Smooth the noise and bring it back to the given per-pixel scatter
    if correlated:
        white = ndi.gaussian_filter(white, 1.0)
        white /= np.std(white)

    return background + noise*white


def gaussianStar(shape, x, y, intens, sigma):
    """ A Gaussian star of a given intensity (sum) at a given position, on an empty image.

    Arguments:
        shape: [tuple] Image shape (rows, columns).
        x: [float] X (column) coordinate.
        y: [float] Y (row) coordinate.
        intens: [float] Intensity (sum of the pixels).
        sigma: [float] Gaussian sigma (px).

    Return:
        [ndarray] The star image.
    """

    y_ind, x_ind = np.indices(shape)

    return intens*np.exp(-((x_ind - x)**2 + (y_ind - y)**2)/(2*sigma**2))/(2*np.pi*sigma**2)


def fitPlaces(img, x_arr, y_arr, intens, sigma):
    """ Put a Gaussian star at each place of an image, one at a time, and measure it with the star extractor.

    Arguments:
        img: [ndarray] The image.
        x_arr: [ndarray] X coordinates of the places.
        y_arr: [ndarray] Y coordinates of the places.
        intens: [float] Intensity of the stars.
        sigma: [float] Gaussian sigma of the stars (px).

    Return:
        [list] The intensities of the stars the extractor found at their place.
    """

    from RMS.ExtractStars import fitPSF

    intens_list = []
    for x, y in zip(x_arr, y_arr):

        # Add the star to a cut-out around the place and fit it from where the star detection would start it
        x0, y0 = int(x) - 7, int(y) - 7
        cut = img[y0:y0 + 15, x0:x0 + 15] + intens*SkyNoise._pixelGaussian((15, 15), x - x0, y - y0, sigma)
        x_start, y_start = SkyNoise.detectionStart(cut, x - x0, y - y0)
        fit = fitPSF(cut.astype(np.float32), 40.0, [x_start], [y_start])

        # Keep the stars found at their place
        if (len(fit[0]) == 1) and (math.hypot(fit[0][0] - (x - x0), fit[1][0] - (y - y0)) <= 2.0):
            intens_list.append(fit[3][0])

    return intens_list


def testRobustStd():
    """ The robust standard deviation of normal values is their standard deviation, and outliers do not change
        it. """

    rng = np.random.RandomState(0)
    values = rng.normal(5.0, 2.0, 20000)
    assert abs(SkyNoise.robustStd(values) - 2.0) < 0.05

    # 5 % of large outliers and NaNs
    values[:1000] = 1e6
    values[1000:1100] = np.nan
    assert abs(SkyNoise.robustStd(values) - 2.0) < 0.15

    # No finite values
    assert np.isnan(SkyNoise.robustStd([np.nan, np.nan]))


def testAnnulusSkyStd():
    """ The annulus gives the per-pixel noise of the sky, also with a star in it, and nothing off the image. """

    img = noiseImage((200, 200), 2.0, False, seed=1)
    assert abs(SkyNoise.annulusSkyStd(img, 100.3, 99.6, 8, 14) - 2.0) < 0.2

    # A bright star in the annulus is clipped out
    img_star = img + gaussianStar(img.shape, 111, 100, 5000.0, 1.0)
    assert abs(SkyNoise.annulusSkyStd(img_star, 100.3, 99.6, 8, 14) - 2.0) < 0.25

    # Off the image there are not enough sky pixels
    assert np.isnan(SkyNoise.annulusSkyStd(img, -30, -30, 8, 14))


def testEmptySkyPositions():
    """ The empty places keep away from the stars, the masked pixels and the edges, and are repeatable. """

    shape = (300, 400)
    x_stars = [100, 200, 300]
    y_stars = [150, 150, 150]
    mask = np.full(shape, 255, dtype=np.uint8)
    mask[:, :120] = 0

    x_arr, y_arr = SkyNoise.emptySkyPositions(shape, 200, 20, x_avoid=x_stars, y_avoid=y_stars,
                                              avoid_radius=15, mask=mask, seed=3)
    assert len(x_arr) == 200

    # Away from the stars, the edges and the mask (20 px margin)
    for xs, ys in zip(x_stars, y_stars):
        assert np.all(np.hypot(x_arr - xs, y_arr - ys) >= 15)
    assert np.all((x_arr >= 20) & (x_arr <= shape[1] - 21) & (y_arr >= 20) & (y_arr <= shape[0] - 21))
    assert np.all(x_arr >= 120 + 20 - 1)

    # The same seed gives the same places, another one others
    x2, y2 = SkyNoise.emptySkyPositions(shape, 200, 20, x_avoid=x_stars, y_avoid=y_stars, mask=mask, seed=3)
    assert np.array_equal(x_arr, x2) and np.array_equal(y_arr, y2)
    x3, _ = SkyNoise.emptySkyPositions(shape, 200, 20, x_avoid=x_stars, y_avoid=y_stars, mask=mask, seed=4)
    assert not np.array_equal(x_arr, x3)

    # An image smaller than the margins has no places
    x4, _ = SkyNoise.emptySkyPositions((30, 30), 10, 20)
    assert len(x4) == 0


@pytest.mark.parametrize("correlated", [False, True])
def testEmptySkyNoiseOfAnAperture(correlated):
    """ The noise of an aperture measurement from empty places of one image is its true noise (its scatter at
        one place over many noise images), with white and with correlated noise. The white-noise formula
        (apertureNoise) holds only for white noise. """

    noise = 2.0

    def measure(img, x, y):
        return SkyNoise.apertureIntensity(img, x, y, 3.0, 8.0, 14.0)

    # The truth: the same measurement on 600 noise images, each at a random place within a pixel (the number of
    #   pixels in the aperture changes with the place)
    rng = np.random.RandomState(11)
    truth = SkyNoise.robustStd([measure(noiseImage((40, 40), noise, correlated, seed), 20 + rng.uniform(-0.5, 0.5),
                                        20 + rng.uniform(-0.5, 0.5)) for seed in range(600)])

    # The empty places of one image
    img = noiseImage((400, 600), noise, correlated, seed=1000)
    measured, n_used = SkyNoise.emptySkyNoise(img, measure, 15, n_positions=400)
    assert n_used == 400
    assert abs(measured/truth - 1) < 0.12

    # The white-noise formula is right for white noise and far too low for correlated noise
    white = SkyNoise.apertureNoise(noise, 19.7, 20.2, 3.0, 8.0, 14.0)
    if correlated:
        assert truth/white > 1.5
    else:
        assert abs(truth/white - 1) < 0.1


@pytest.mark.parametrize("correlated", [False, True])
def testExtractorNoiseFactor(correlated):
    """ The extractor's noise factor is the true scatter of the intensity the extractor measures for faint stars,
        in units of the white-noise expectation, with white and with correlated noise. """

    noise = 2.0
    sigma = 1.0
    white_scale = noise*math.sqrt(math.pi*(3*sigma)**2)

    # The factor measured on one image (without the flux floor, which is small at a S/N of 5)
    img = noiseImage((400, 600), noise, correlated, seed=1000)
    factor, n_used = SkyNoise.extractorNoiseFactor(img, sigma, 4, n_positions=600, flux_floor=0.0)
    assert n_used > 400

    # The truth: stars at the S/N of the factor (5), put one at a time at 300 places of each of 4 other noise
    #   images and fitted by the extractor from where the star detection would start them
    intens = []
    for seed in range(4):
        truth_img = noiseImage((400, 600), noise, correlated, seed=2000 + seed)
        x_arr, y_arr = SkyNoise.emptySkyPositions(truth_img.shape, 300, 20, seed=seed)
        intens += fitPlaces(truth_img, x_arr, y_arr, 5*factor*white_scale, sigma)
    truth = SkyNoise.robustStd(intens)/white_scale
    assert abs(factor/truth - 1) < 0.15

    # Correlated noise makes the extractor's intensity much noisier than white noise
    if correlated:
        assert factor > 1.5


def testTemporalNoise():
    """ The noise per pixel of raw frames is the scatter of each pixel over the frames, also with an object
        crossing some frames. """

    rng = np.random.RandomState(2)
    noise_map = np.linspace(1.0, 10.0, 50)[None, :]*np.ones((40, 1))
    frames = 100.0 + noise_map[None]*rng.normal(0, 1, (300, 40, 50))

    # A bright object in 10 frames
    frames[:10, 20, 25] += 1000

    measured = SkyNoise.temporalNoise(frames)
    assert np.median(np.abs(measured/noise_map - 1)) < 0.05
    assert abs(measured[20, 25]/noise_map[20, 25] - 1) < 0.15


def testApertureNoiseOnWhiteFrames():
    """ The noise of an aperture measurement on one frame with white noise is the white-noise formula, with a
        noise map or one value. """

    noise = 3.0
    rng = np.random.RandomState(5)
    values = [SkyNoise.apertureIntensity(100 + noise*rng.normal(0, 1, (40, 40)), 20.2, 19.6, 3.0, 8.0, 14.0)
              for _ in range(2000)]
    predicted = SkyNoise.apertureNoise(np.full((40, 40), noise), 20.2, 19.6, 3.0, 8.0, 14.0)
    assert abs(np.std(values)/predicted - 1) < 0.06
    assert SkyNoise.apertureNoise(noise, 20.2, 19.6, 3.0, 8.0, 14.0) == pytest.approx(predicted)

    # A map too small for the annulus gives no noise
    assert np.isnan(SkyNoise.apertureNoise(np.full((20, 20), noise), 10, 10, 3.0, 8.0, 14.0))


def testSnrTotalAndMagnitudeError():
    """ The S/N of the flux is the S/N against the sky for faint objects and stops at the flux floor for bright
        ones; the photon noise lowers it; the magnitude error follows the S/N of the flux. """

    # Faint: the sky noise dominates
    assert SkyNoise.snrTotal(30.0, 10.0) == pytest.approx(3.0, rel=0.03)

    # Bright: 1/flux_floor
    assert SkyNoise.snrTotal(1e7, 10.0, flux_floor=0.08) == pytest.approx(12.5, rel=0.001)

    # Photon noise of 4 ADU per unit of intensity on 400 ADU, no sky noise and no floor: sqrt(400/4) = 10
    assert SkyNoise.snrTotal(400.0, 0.0, flux_floor=0.0, shot_gain=4.0) == pytest.approx(10.0)

    # Arrays, and the magnitude error of a 10 % flux error
    snr = SkyNoise.snrTotal(np.array([30.0, 1e7]), np.array([10.0, 10.0]))
    assert snr.shape == (2,)
    assert SkyNoise.magnitudeError(10.0) == pytest.approx(0.10857, rel=1e-3)
    assert np.isnan(SkyNoise.magnitudeError(0.0))


def testEmptySkyNoiseNormalizedByTheLocalSky():
    """ With the measurements divided by the scatter of the sky around them, the empty-sky noise times the local
        scatter is the true noise of a measurement on a darker and on a brighter part of the sky. """

    def measure(img, x, y):
        return SkyNoise.apertureIntensity(img, x, y, 3.0, 8.0, 14.0)

    def localScatter(img, x, y):
        return SkyNoise.annulusSkyStd(img, x, y, 8.0, 14.0)

    # The noise is 1 count on the left half of the image and 3 counts on the right half
    img = noiseImage((400, 800), 1.0, True, seed=1000)
    img[:, 400:] = 40.0 + 3.0*(img[:, 400:] - 40.0)
    noise, n_used = SkyNoise.emptySkyNoise(img, measure, 15, n_positions=400, normalize=localScatter)
    assert n_used == 400

    # The truth on each half: the measurement on 300 noise images with the noise of that half
    rng = np.random.RandomState(12)
    for sky_noise, x_place in ((1.0, 200), (3.0, 600)):
        values = []
        for seed in range(300):
            sky = 40.0 + sky_noise*(noiseImage((40, 40), 1.0, True, seed) - 40.0)
            values.append(measure(sky, 20 + rng.uniform(-0.5, 0.5), 20 + rng.uniform(-0.5, 0.5)))
        predicted = noise*np.median([localScatter(img, x_place, y) for y in range(50, 350, 30)])
        assert abs(predicted/SkyNoise.robustStd(values) - 1) < 0.15


def quietCameraNight(seed):
    """ The average pixel of a quiet camera (a static sky of little noise, integer values) seen through a flat
        with a response of 0.76 on a part of the image (as in the corners of real cameras): the flat stretches the
        steps of the integer values and truncates the results again.

    Arguments:
        seed: [int] Seed of the noise.

    Return:
        (raw_img, flat_struct, img): [tuple] The average pixel (uint8), the flat (flat_img, flat_avg) and the
            calibrated image (the flat applied as Image.applyFlat does).
    """

    from types import SimpleNamespace
    from RMS.Routines.Image import applyFlat

    rng = np.random.RandomState(seed)
    raw_img = np.round(20 + 0.5*rng.normal(0, 1, (300, 400))).astype(np.uint8)

    # The flat: a response of 0.76 on the left part of the image
    flat_img = np.full(raw_img.shape, 1000.0)
    flat_img[:, :300] = 760.0
    flat_struct = SimpleNamespace(flat_img=flat_img, flat_avg=1000.0)

    return raw_img, flat_struct, applyFlat(raw_img, flat_struct)


def testExtractorNoiseFactorWithTheRawImage():
    """ With the raw image and the flat, the test stars of the factor go through the rounding of the raw pixels
        and the truncation of the flat-fielded values like real stars: the factor is the scatter of stars put
        into the raw images of other nights and measured by the extractor. (On the real FF files of a quiet camera
        with a vignetted flat this raised the factor by 20-45 %, see the PR.) """

    from RMS.ExtractStars import fitPSF
    from RMS.Routines.Image import applyFlat

    sigma = 1.0
    white_scale = math.sqrt(math.pi*(3*sigma)**2)

    # The factor measured with the raw image (left part of the image, where the flat is strong)
    raw_img, flat_struct, img = quietCameraNight(seed=1)
    mask = np.zeros(img.shape, dtype=np.uint8)
    mask[:, :280] = 255
    kwargs = dict(mask=mask, n_positions=400, flux_floor=0.0)
    factor_raw, _ = SkyNoise.extractorNoiseFactor(img, sigma, 4, raw_img=raw_img, flat_struct=flat_struct, **kwargs)

    # The truth: stars put into the raw images of other nights as their light, rounded, the flat applied, and
    #   measured by the extractor
    errors = []
    for seed in range(2, 5):
        raw_img, flat_struct, img = quietCameraNight(seed)
        img_corr = img.astype(np.float32)
        x_arr, y_arr = SkyNoise.emptySkyPositions(img.shape, 150, 20, mask=mask, seed=seed)
        sky_std = np.median([SkyNoise.annulusSkyStd(img_corr, x, y, 7.1, 12.1) for x, y in zip(x_arr, y_arr)])
        flux = 5*factor_raw*sky_std*white_scale
        for x, y in zip(x_arr, y_arr):
            x0, y0 = int(x) - 7, int(y) - 7
            star = flux*SkyNoise._pixelGaussian((15, 15), x - x0, y - y0, sigma)
            raw_cut = raw_img[y0:y0 + 15, x0:x0 + 15].astype(np.float64) + star*0.76
            cut = applyFlat(np.round(raw_cut).astype(np.uint8),
                            type(flat_struct)(flat_img=flat_struct.flat_img[y0:y0 + 15, x0:x0 + 15],
                                              flat_avg=flat_struct.flat_avg))
            x_start, y_start = SkyNoise.detectionStart(cut, x - x0, y - y0)
            fit = fitPSF(cut.astype(np.float32), float(np.median(img)), [x_start], [y_start])
            if (len(fit[0]) == 1) and (math.hypot(fit[0][0] - (x - x0), fit[1][0] - (y - y0)) <= 2.0):
                errors.append(fit[3][0]/(sky_std*white_scale))
    truth = SkyNoise.robustStd(errors)

    assert abs(factor_raw/truth - 1) < 0.2


def testExtractorFluxFloorWithTheFlatNoise():
    """ The flux floor of bright stars holds the extractor's own floor, and with the flat noise the pixel noise of
        the flat (a flat with 15 % pixel noise adds about 4 % to every star). """

    from types import SimpleNamespace
    from RMS.Routines.Image import applyFlat

    # A sky with white noise, and a flat with 15 % pixel noise (the true response is flat)
    rng = np.random.RandomState(3)
    raw_img = np.round(40 + 2.0*rng.normal(0, 1, (400, 600))).astype(np.uint8)
    flat_struct = SimpleNamespace(flat_img=1000.0*(1 + 0.15*rng.normal(0, 1, raw_img.shape)), flat_avg=1000.0)
    img = applyFlat(raw_img, flat_struct)
    kwargs = dict(raw_img=raw_img, flat_struct=flat_struct, n_positions=300)

    floor_extractor, n_used = SkyNoise.extractorFluxFloor(img, 1.0, 4, 1.0, flat_noise=False, **kwargs)
    floor_flat, _ = SkyNoise.extractorFluxFloor(img, 1.0, 4, 1.0, flat_noise=True, **kwargs)
    assert n_used > 200

    # The flat noise over a star of sigma 1 px adds about 0.15/sqrt(4 pi sigma^2) = 4.2 %, in quadrature
    flat_part = math.sqrt(max(floor_flat**2 - floor_extractor**2, 0.0))
    assert 0.025 < flat_part < 0.06
    assert floor_extractor < 0.08

    # Both together
    noise = SkyNoise.extractorNoise(img, 1.0, 4, **kwargs)
    assert noise['flux_floor'] >= noise['flux_floor_extractor']
    assert 0.5 < noise['noise_factor'] < 2.0


def testSnrMagnitudeError():
    """ Magnitude errors combine background-limited S/N, the relative flux floor, optional shot noise, and
        any systematic zero-point scatter in quadrature. """

    # At high S/N, the relative flux floor limits the random magnitude error instead of collapsing to zero
    err_high = SkyNoise.snrMagnitudeError(1000.0, flux_floor=SkyNoise.FLUX_FLOOR_FRAME, systematic=0.0)
    expected_floor = SkyNoise.MAG_PER_RELATIVE_FLUX*SkyNoise.FLUX_FLOOR_FRAME
    assert err_high == pytest.approx(expected_floor, rel=1e-3)
    assert err_high > 0.11

    # Systematic zero-point scatter adds in quadrature
    err_sys = SkyNoise.snrMagnitudeError(20.0, flux_floor=0.08, systematic=0.10)
    snr_tot = SkyNoise.snrTotal(1.0, 1.0/20.0, flux_floor=0.08)
    expected = math.sqrt(SkyNoise.magnitudeError(snr_tot)**2 + 0.10**2)
    assert err_sys == pytest.approx(expected, rel=1e-6)

    # Optional source shot noise lowers S/N_tot and increases magnitude error
    err_no_shot = SkyNoise.snrMagnitudeError(20.0, flux_floor=0.0, shot_gain=0.0, intens=400.0)
    err_shot = SkyNoise.snrMagnitudeError(20.0, flux_floor=0.0, shot_gain=4.0, intens=400.0)
    assert err_shot > err_no_shot

    # Array input and invalid/non-positive S/N values produce NaN
    arr = SkyNoise.snrMagnitudeError(np.array([5.0, 0.0, -3.0, np.nan]), flux_floor=0.11, systematic=0.05)
    assert arr.shape == (4,)
    assert np.isfinite(arr[0])
    assert np.all(np.isnan(arr[1:]))
    assert np.isnan(SkyNoise.snrMagnitudeError(0.0))


@pytest.mark.parametrize("correlated", [False, True])
def testFootprintSkyNoise(correlated):
    """ footprintSkyNoise reproduces the true empty-sky scatter for both compact and elongated footprints,
        capturing spatial noise correlation, optional local background subtraction, and pixel masks. """

    noise = 3.0
    img = noiseImage((320, 480), noise, correlated, seed=101) - 40.0

    # Compact 5x5 disk and elongated diagonal streak footprints
    yy, xx = np.mgrid[-2:3, -2:3]
    compact_fp = (xx**2 + yy**2) <= 2.3**2
    streak_fp = np.zeros((12, 16), dtype=bool)
    for t in np.linspace(0, 1, 40):
        r = int(round(1 + 9*t))
        c = int(round(1 + 13*t))
        streak_fp[max(0, r - 1):r + 2, max(0, c - 1):c + 2] = True

    for fp in (compact_fp, streak_fp):
        est, n_used = SkyNoise.footprintSkyNoise(img, fp, n_positions=400, seed=7)
        assert n_used == 400

        # Ground truth from independent noise realisations
        dr, dc = np.nonzero(fp)
        fh, fw = fp.shape
        gt_sums = []
        for s in range(6):
            im_s = noiseImage((200, 240), noise, correlated, seed=200 + s) - 40.0
            rng_s = np.random.RandomState(300 + s)
            rr = rng_s.randint(0, 200 - fh, size=100)
            cc = rng_s.randint(0, 240 - fw, size=100)
            gt_sums.append(np.sum(im_s[rr[:, None] + dr[None, :], cc[:, None] + dc[None, :]], axis=1))
        truth = SkyNoise.robustStd(np.concatenate(gt_sums))

        assert abs(est/truth - 1.0) < 0.18
        if correlated:
            assert est > 1.5*noise*math.sqrt(int(np.count_nonzero(fp)))

    # Peripheral background subtraction removes a constant pedestal and scales with sqrt(N + pi/2*N^2/M) on
    #   white noise
    if not correlated:
        padded = np.pad(compact_fp, 3, mode='constant', constant_values=False)
        bg_fp = ~padded
        est_bg, n_bg = SkyNoise.footprintSkyNoise(img + 120.0, padded, bg_footprint=bg_fp,
            n_positions=500, seed=11)
        assert n_bg == 500
        n_fp = int(np.count_nonzero(padded))
        m_bg = int(np.count_nonzero(bg_fp))
        expected_bg = noise*math.sqrt(n_fp + (math.pi/2.0)*(n_fp**2)/m_bg)
        assert abs(est_bg/expected_bg - 1.0) < 0.15

    # Masked region with huge outliers must not contaminate the noise estimate
    img_out = img.copy()
    mask = np.ones(img.shape, dtype=np.uint8)
    img_out[:120, :] = 5000.0
    mask[:120, :] = 0
    est_masked, n_m = SkyNoise.footprintSkyNoise(img_out, compact_fp, mask=mask, n_positions=300, seed=5)
    est_clean, _ = SkyNoise.footprintSkyNoise(img, compact_fp, n_positions=300, seed=5)
    assert n_m == 300
    assert abs(est_masked/est_clean - 1.0) < 0.15

    # Edge cases: empty footprint or constant image return NaN
    assert np.isnan(SkyNoise.footprintSkyNoise(img, np.zeros((5, 5), dtype=bool))[0])
    assert np.isnan(SkyNoise.footprintSkyNoise(np.zeros((64, 64)), compact_fp)[0])

    # Spatially varying noise: local_bg_std scales the footprint noise to the local sky scatter
    if not correlated:
        rng_v = np.random.RandomState(23)
        var_img = rng_v.normal(0.0, 2.0, size=(240, 320)).astype(np.float32)
        var_img[:80, :100] *= 4.0  # small 8-ADU noisy corner inside a 2-ADU frame
        est_quiet, _ = SkyNoise.footprintSkyNoise(var_img, compact_fp, local_bg_std=2.0, n_positions=300, seed=9)
        est_noisy, _ = SkyNoise.footprintSkyNoise(var_img, compact_fp, local_bg_std=8.0, n_positions=300, seed=9)
        assert est_noisy/est_quiet == pytest.approx(4.0, rel=0.05)
        assert abs(est_noisy/(8.0*math.sqrt(int(np.count_nonzero(compact_fp)))) - 1.0) < 0.20

        # A constant sky pedestal (e.g. no_background_subtraction) must not inflate locally normalized noise
        est_pedestal, _ = SkyNoise.footprintSkyNoise(var_img + 100.0, compact_fp, local_bg_std=8.0,
            n_positions=300, seed=9)
        assert est_pedestal == pytest.approx(est_noisy, rel=1e-6)

        # Long diagonal footprint with mask + local_bg_std runs fast and stays memory-bounded
        long_fp = np.zeros((160, 200), dtype=bool)
        for k in range(150):
            long_fp[k, int(round(k*1.2))] = True
            long_fp[k, int(round(k*1.2)) + 1] = True
        full_valid = np.ones(img.shape, dtype=bool)
        est_long, n_long = SkyNoise.footprintSkyNoise(img, long_fp, mask=full_valid, local_bg_std=noise,
            n_positions=100, seed=13)
        assert n_long == 100
        assert abs(est_long/(noise*math.sqrt(int(np.count_nonzero(long_fp)))) - 1.0) < 0.25


@pytest.mark.parametrize("correlated", [False, True])
def testFfFootprintSkyNoise(correlated):
    """ ffFootprintSkyNoise recovers single-frame footprint noise from FF avepixel and stdpixel for both
        white and spatially correlated frame cubes, and respects local_slice and gamma. """

    import scipy.ndimage

    rng = np.random.RandomState(17)
    H, W = 240, 320
    cube = rng.normal(0.0, 5.0, size=(128, H, W)).astype(np.float32)
    if correlated:
        for k in range(128):
            cube[k] = scipy.ndimage.gaussian_filter(cube[k], sigma=1.1)
        cube *= 5.0/float(np.std(cube))
    cube = np.clip(45.0 + cube, 0.0, 255.0)
    ave = np.mean(cube, axis=0)
    stdp = np.std(cube, axis=0)

    yy, xx = np.mgrid[-2:3, -2:3]
    fp = (xx**2 + yy**2) <= 2.3**2
    dr, dc = np.nonzero(fp)
    fh, fw = fp.shape

    # Ground-truth single-frame footprint scatter on frame - ave
    gt_sums = []
    for k in range(0, 128, 8):
        df = cube[k] - ave
        rr = rng.randint(5, H - fh - 5, size=50)
        cc = rng.randint(5, W - fw - 5, size=50)
        gt_sums.append(np.sum(df[rr[:, None] + dr[None, :], cc[:, None] + dc[None, :]], axis=1))
    truth = SkyNoise.robustStd(np.concatenate(gt_sums))

    est = SkyNoise.ffFootprintSkyNoise(ave, stdp, fp, gamma=1.0, bit_depth=8, n_positions=300, seed=0)
    assert abs(est/truth - 1.0) < 0.25
    if correlated:
        assert est > 1.5*5.0*math.sqrt(int(np.count_nonzero(fp)))

    # local_slice uses local stdpixel when noise varies across the frame
    if not correlated:
        std_var = np.full((H, W), 2.0, dtype=np.float32)
        std_var[100:180, 100:220] = 8.0
        est_low = SkyNoise.ffFootprintSkyNoise(ave, std_var, fp, local_slice=(slice(10, 60), slice(10, 60)))
        est_high = SkyNoise.ffFootprintSkyNoise(ave, std_var, fp, local_slice=(slice(110, 170), slice(110, 210)))
        assert est_high/est_low == pytest.approx(4.0, rel=0.05)

        # Flat-corrected floating-point sky above wp (e.g. sky=150, std=5, flat gain=2 -> 300 +/- 10) must
        #   not be clipped at wp=255
        from types import SimpleNamespace
        ave_bright = np.clip(150.0 + rng.normal(0.0, 1.0, size=(H, W)), 0.0, 255.0).astype(np.float32)
        std_bright = np.full((H, W), 5.0, dtype=np.float32)
        flat_2x = SimpleNamespace(flat_img=np.full((H, W), 500.0, dtype=np.float32), flat_avg=1000.0)
        est_flat = SkyNoise.ffFootprintSkyNoise(ave_bright, std_bright, fp, gamma=1.0, bit_depth=8,
            flat_struct=flat_2x, local_slice=(slice(80, 140), slice(80, 140)))
        expected_flat = 10.0*math.sqrt(int(np.count_nonzero(fp)))
        assert np.isfinite(est_flat)
        assert abs(est_flat/expected_flat - 1.0) < 0.25


def testFfNoiseMapsAreKept(monkeypatch):
    """ The noise of the whole FF file is only computed once for all picks on it, and again when anything changes. """

    from types import SimpleNamespace
    import scipy.ndimage

    calls = []
    gaussian_filter = scipy.ndimage.gaussian_filter
    monkeypatch.setattr(scipy.ndimage, "gaussian_filter", lambda *args, **kwargs:
                        calls.append(1) or gaussian_filter(*args, **kwargs))

    rng = np.random.RandomState(3)
    ave = rng.randint(30, 50, size=(120, 160)).astype(np.uint8)
    std = rng.randint(2, 6, size=(120, 160)).astype(np.uint8)
    mask = np.ones((120, 160), dtype=bool)
    flat = SimpleNamespace(flat_img=rng.uniform(90, 110, size=(120, 160)), flat_avg=100.0)
    small, large = np.ones((5, 5), dtype=bool), np.ones((21, 21), dtype=bool)

    def noise(footprint, kept):
        """ The noise with the kept maps, checked against the noise with new ones. """

        kwargs = {'gamma': 0.8, 'mask': mask, 'flat_struct': flat}
        n_calls = len(calls)
        value = SkyNoise.ffFootprintSkyNoise(ave, std, footprint, **kwargs)
        assert len(calls) - n_calls == (0 if kept else 1)

        SkyNoise.FF_NOISE_CACHE.clear()
        assert SkyNoise.ffFootprintSkyNoise(ave, std, footprint, **kwargs) == value

        return value

    # Another size only needs another filter. A copy of the image with the same values is the same image
    SkyNoise.FF_NOISE_CACHE.clear()
    first = noise(small, kept=False)
    ave = ave.copy()
    assert noise(small, kept=True) == first
    noise(large, kept=False)

    # Changes in place are noticed too
    ave[10:60, 10:90] += 30
    assert noise(small, kept=False) != first
    std[:] = std + 2
    noise(small, kept=False)
    mask[:40] = False
    noise(small, kept=False)
    flat.flat_img[:, 80:] *= 2
    noise(small, kept=False)

    # The memory does not grow with the number of sizes
    for size in range(16, 16 + 3*SkyNoise.MAX_FILTERED_IMAGES):
        SkyNoise.ffFootprintSkyNoise(ave, std, np.ones((size, 3), dtype=bool))
    assert len(SkyNoise.FF_NOISE_CACHE['last'][2]) <= SkyNoise.MAX_FILTERED_IMAGES


def testRegionBackgroundSNR():
    """ regionBackgroundSNR uses empirically measured noise_bg when valid, falls back to white-noise scaling
        otherwise, and never depends on the sky background level. """

    # Empirical noise_bg takes priority over bg_std
    assert SkyNoise.regionBackgroundSNR(250.0, 25, bg_std=2.0, noise_bg=50.0) == pytest.approx(5.0)

    # White-noise fallback without and with median background variance term
    assert SkyNoise.regionBackgroundSNR(100.0, 25, bg_std=2.0) == pytest.approx(10.0)
    expected_bg = 100.0/(2.0*math.sqrt(25.0 + (math.pi/2.0)*(25.0**2)/100.0))
    assert SkyNoise.regionBackgroundSNR(100.0, 25, bg_std=2.0, bg_px_count=100) == pytest.approx(expected_bg)

    # Invalid / non-positive inputs return 0.0
    assert SkyNoise.regionBackgroundSNR(0.0, 25, 2.0) == 0.0
    assert SkyNoise.regionBackgroundSNR(-10.0, 25, 2.0) == 0.0
    assert SkyNoise.regionBackgroundSNR(100.0, 25, 0.0, noise_bg=np.nan) == 0.0
    assert SkyNoise.regionBackgroundSNR(None, 25, 2.0) == 0.0
