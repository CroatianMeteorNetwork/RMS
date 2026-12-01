""" The noise of measurements on the sky, the signal to noise ratio against it and the magnitude error.

Two numbers describe how good a measurement of a star (or of a meteor in one frame) is:

    - S/N against the sky (backgroundLimitedSNR): the intensity over the noise the same measurement has
        on empty sky. It says how clearly the object stands out from the sky, and is the S/N of the limiting
        magnitude, of detection thresholds and of position weights.
    - S/N of the flux (snrTotal): the sky noise plus the object's own photon noise plus a floor of relative
        flux scatter that does not average down with the sky noise (the star extractor's own error and the
        flat on FF averages, scintillation on single frames). It says how precise the brightness is, and gives
        the magnitude error (magnitudeError).

The noise of the FF averages of the video cameras is not white. The cameras' encoding and noise reduction make
the noise of neighbouring pixels similar (on single frames as well as on the average), and the frames repeat
much of the noise of the previous ones. So neither the scatter of the sky pixels times the square root of the
number of pixels of a measurement, nor stdpixel divided by the square root of the number of frames, is the
noise of a star's intensity; on real FF files the first is about two times too small. Here the noise of a
measurement is measured by making the same measurement at empty places of the same image
(emptySkyNoise, extractorNoiseFactor). On raw frames of cameras with white noise the noise of one
frame is measured per pixel over time (temporalNoise) and adds up like white noise (apertureNoise).
"""

from __future__ import print_function, division, absolute_import

import math
import warnings

import numpy as np

from RMS.Routines.Image import effectiveBitDepth, gammaCorrectionImage


# The relative flux scatter which does not average down with the sky noise. On FF averages: the error of the
#   star extractor's intensity and the flat field (6-9 % measured by injecting stars into real FF files, 5-7 %
#   in the repeatability of real stars). On one raw frame: scintillation (11-12 % per frame on small lenses)
FLUX_FLOOR_FF = 0.08
FLUX_FLOOR_FRAME = 0.11

# 1/ln(10)*2.5, the magnitude error of a relative flux error of 1
MAG_PER_RELATIVE_FLUX = 2.5/math.log(10)



def robustStd(values):
    """ Robust standard deviation, 1.4826 times the median absolute deviation from the median.

    Arguments:
        values: [array like] Values. NaNs are ignored.

    Return:
        [float] The robust standard deviation, NaN if there are no finite values.
    """

    # Only the finite values
    values = np.asarray(values, dtype=np.float64).ravel()
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return np.nan

    return 1.4826*float(np.median(np.abs(values - np.median(values))))



def annulusSkyStd(img, x, y, r_inner, r_outer, min_pixels=10):
    """ The scatter of the sky pixels in an annulus around a position, without stars and hot pixels.

    Arguments:
        img: [ndarray] Image (rows, columns).
        x: [float] X (column) coordinate of the centre. Pixel centres are at integer coordinates.
        y: [float] Y (row) coordinate of the centre.
        r_inner: [float] Inner radius of the annulus (px).
        r_outer: [float] Outer radius of the annulus (px).

    Keyword arguments:
        min_pixels: [int] Fewest sky pixels for a valid result.

    Return:
        [float] Standard deviation of the sky pixels after 3 sigma clipping, NaN if there are too few pixels
            (e.g. at the image edge) or no scatter.
    """

    # Cut out the square around the annulus
    nrows, ncols = img.shape
    x_min = max(int(np.floor(x - r_outer)), 0)
    x_max = min(int(np.ceil(x + r_outer)) + 1, ncols)
    y_min = max(int(np.floor(y - r_outer)), 0)
    y_max = min(int(np.ceil(y + r_outer)) + 1, nrows)
    if (x_min >= x_max) or (y_min >= y_max):
        return np.nan

    # Take the pixels of the annulus
    cutout = img[y_min:y_max, x_min:x_max]
    y_ind, x_ind = np.indices(cutout.shape)
    dist = np.hypot(x_ind + x_min - x, y_ind + y_min - y)
    sky = cutout[(dist >= r_inner) & (dist < r_outer)].astype(np.float64)

    # Leave out other stars and hot pixels: 3 sigma clipping around the median
    for _ in range(3):
        if len(sky) < min_pixels:
            break
        sky = sky[np.abs(sky - np.median(sky)) <= 3*np.std(sky)]

    # Too few sky pixels or no scatter: the noise is unknown
    if len(sky) < min_pixels:
        return np.nan
    noise = float(np.std(sky))
    if noise <= 0:
        return np.nan

    return noise



def apertureIntensity(img, x, y, r_aperture, r_inner, r_outer):
    """ Aperture photometry: the sum of the pixels within r_aperture minus the median of an annulus per pixel.

    Arguments:
        img: [ndarray] Image (rows, columns).
        x: [float] X (column) coordinate. Pixel centres are at integer coordinates.
        y: [float] Y (row) coordinate.
        r_aperture: [float] Radius of the aperture (px).
        r_inner: [float] Inner radius of the background annulus (px).
        r_outer: [float] Outer radius of the background annulus (px).

    Return:
        [float] The background subtracted intensity, NaN if the annulus is not inside the image.
    """

    # Cut out the square around the annulus, which has to be inside the image
    nrows, ncols = img.shape
    x_min, x_max = int(np.floor(x - r_outer)), int(np.ceil(x + r_outer)) + 1
    y_min, y_max = int(np.floor(y - r_outer)), int(np.ceil(y + r_outer)) + 1
    if (x_min < 0) or (y_min < 0) or (x_max > ncols) or (y_max > nrows):
        return np.nan
    cutout = img[y_min:y_max, x_min:x_max].astype(np.float64)

    # Sum the aperture and subtract the median of the annulus
    y_ind, x_ind = np.indices(cutout.shape)
    dist = np.hypot(x_ind + x_min - x, y_ind + y_min - y)
    aperture = dist <= r_aperture
    background = np.median(cutout[(dist >= r_inner) & (dist < r_outer)])

    return float(np.sum(cutout[aperture]) - np.count_nonzero(aperture)*background)



def emptySkyPositions(img_shape, n_positions, margin, x_avoid=None, y_avoid=None, avoid_radius=15.0,
        mask=None, seed=0):
    """ Random positions on the image away from known stars and from masked pixels.

    Arguments:
        img_shape: [tuple] (rows, columns) of the image.
        n_positions: [int] Number of positions.
        margin: [float] Distance from the image edges and from masked pixels (px), e.g. the outer radius of
            the measurement.

    Keyword arguments:
        x_avoid: [array like] X coordinates of the stars to stay away from. None by default.
        y_avoid: [array like] Y coordinates of the stars to stay away from. None by default.
        avoid_radius: [float] Distance from the stars (px).
        mask: [ndarray or MaskStructure] Mask image, 0 where masked. None by default.
        seed: [int] Seed of the random positions, so the result is repeatable.

    Return:
        (x_arr, y_arr): [tuple of ndarrays] The positions, fewer than n_positions if the image has not
            enough room.
    """

    # No room for places inside the margins
    nrows, ncols = img_shape
    margin = int(math.ceil(margin))
    if (nrows <= 2*margin + 1) or (ncols <= 2*margin + 1):
        return np.array([]), np.array([])

    # The stars to stay away from
    if x_avoid is None or y_avoid is None:
        x_avoid, y_avoid = np.array([]), np.array([])
    x_avoid = np.asarray(x_avoid, dtype=np.float64).ravel()
    y_avoid = np.asarray(y_avoid, dtype=np.float64).ravel()
    keep = np.isfinite(x_avoid) & np.isfinite(y_avoid)
    x_avoid, y_avoid = x_avoid[keep], y_avoid[keep]

    # The masked pixels (0 in the mask image), if the mask is of the size of the image
    mask_img = getattr(mask, 'img', mask)
    if (mask_img is not None) and (np.shape(mask_img) != tuple(img_shape)):
        mask_img = None

    # Draw positions until there are enough of them or too many were rejected
    rng = np.random.RandomState(seed)
    x_list, y_list = [], []
    for _ in range(20*n_positions):
        if len(x_list) >= n_positions:
            break

        # A random position inside the margins
        x = rng.uniform(margin, ncols - margin - 1)
        y = rng.uniform(margin, nrows - margin - 1)

        # Stay away from the stars
        if len(x_avoid) and (np.min((x_avoid - x)**2 + (y_avoid - y)**2) < avoid_radius**2):
            continue

        # Stay away from the masked pixels
        if mask_img is not None:
            yi, xi = int(y), int(x)
            if np.any(mask_img[yi - margin:yi + margin + 1, xi - margin:xi + margin + 1] == 0):
                continue

        # An empty place
        x_list.append(x)
        y_list.append(y)

    return np.array(x_list), np.array(y_list)



def emptySkyNoise(img, measure, margin, x_avoid=None, y_avoid=None, mask=None, n_positions=300, seed=0,
        normalize=None):
    """ The noise of a measurement, from the same measurement at random empty places of the image.

        This holds whatever the noise is like (correlated between pixels or not), as long as the measurement
        is the one used for the objects, e.g. apertureIntensity with the same radii. With normalize, each
        measurement is divided by a local scale of the noise at its place (e.g. the scatter of the sky pixels
        around it, annulusSkyStd), so the result is the noise per unit of that scale and holds across an image
        whose sky is brighter in some parts: the noise at an object is then the result times its own scale.

    Arguments:
        img: [ndarray] Image (rows, columns), as the objects are measured on.
        measure: [function] measure(img, x, y) returns the measured intensity at (x, y).
        margin: [float] Distance of the places from the image edges and from masked pixels (px), at least the
            outer radius of the measurement.

    Keyword arguments:
        x_avoid: [array like] X coordinates of the stars, to measure away from them. None by default.
        y_avoid: [array like] Y coordinates of the stars. None by default.
        mask: [ndarray or MaskStructure] Mask image, 0 where masked. None by default.
        n_positions: [int] Number of places (300 measure the noise to about 5 %).
        seed: [int] Seed of the random places, so the result is repeatable.
        normalize: [function] normalize(img, x, y) returns the local scale of the noise at (x, y), by which
            each measurement is divided. None by default (the measurements as they are).

    Return:
        (noise, n_used): [tuple] The robust standard deviation of the (normalized) measurements (NaN if fewer
            than 30 places could be measured) and the number of places used.
    """

    x_arr, y_arr = emptySkyPositions(img.shape, n_positions, margin, x_avoid=x_avoid, y_avoid=y_avoid,
        mask=mask, seed=seed)

    # Measure at every place, divided by the local scale if given, and keep the measurements inside the image
    values = np.array([measure(img, x, y) for x, y in zip(x_arr, y_arr)], dtype=np.float64)
    if normalize is not None:
        values = values/np.array([normalize(img, x, y) for x, y in zip(x_arr, y_arr)], dtype=np.float64)
    values = values[np.isfinite(values)]
    if len(values) < 30:
        return np.nan, len(values)

    return robustStd(values), len(values)



def _fitInjectedStars(img, img_median, x_arr, y_arr, flux, sigma, segment_radius, gamma, gamma_wp, bit_depth,
        roundness_threshold, max_feature_ratio, rng):
    """ Put a Gaussian star at each place of an image, one at a time, and measure it with ExtractStars.fitPSF.

    Arguments:
        img: [ndarray] Image (rows, columns) before the gamma correction.
        img_median: [float] Median of the image (the starting background of the fit).
        x_arr: [ndarray] X coordinates of the places.
        y_arr: [ndarray] Y coordinates of the places.
        flux: [float] Intensity of the stars, in the gamma corrected units of the extractor's intensity.
        sigma: [float] Gaussian sigma of the stars (px).
        segment_radius: [int] Radius of the segment of the star fit (px).
        gamma: [float] Gamma of the camera.
        gamma_wp: [int] White point of the gamma correction.
        bit_depth: [int] Bit depth of the image.
        roundness_threshold: [float] Roundness threshold of the star fit.
        max_feature_ratio: [float] Maximum feature ratio of the star fit.
        rng: [RandomState] Random numbers for the starting positions of the fits.

    Return:
        found: [ndarray] For each place, the measured intensity, NaN if the extractor did not find the star at
            its place.
    """

    # Import here, as the star extractor imports a lot more than this module needs
    from RMS.ExtractStars import fitPSF

    # Integer images get integer pixel values, the cut-outs reach 3 px beyond the segment of the fit
    is_integer = np.issubdtype(img.dtype, np.integer)
    half = segment_radius + 3

    found = np.full(len(x_arr), np.nan)
    for i, (x, y) in enumerate(zip(x_arr, y_arr)):

        # Cut out the place and add the star in the linear (gamma corrected) units
        x0, y0 = int(x) - half, int(y) - half
        cut = img[y0:y0 + 2*half + 1, x0:x0 + 2*half + 1].astype(np.float64)
        y_ind, x_ind = np.indices(cut.shape)
        x_c, y_c = x - x0, y - y0
        star = flux*np.exp(-((x_ind - x_c)**2 + (y_ind - y_c)**2)/(2*sigma**2))/(2*np.pi*sigma**2)
        if gamma != 1.0:
            lin = gammaCorrectionImage(cut, gamma, wp=gamma_wp, out_type=np.float64) + star
            cut = gamma_wp*(np.clip(lin, 0, None)/gamma_wp)**gamma
        else:
            cut = cut + star

        # Integer images hold integer pixel values
        if is_integer:
            cut = np.clip(np.round(cut), 0, gamma_wp)

        # Fit the star from a position within half a pixel, as from the star detection (without the warnings of
        #   the fits of the faintest stars)
        x_init = x_c + rng.uniform(-0.5, 0.5)
        y_init = y_c + rng.uniform(-0.5, 0.5)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            fit = fitPSF(cut.astype(np.float32), img_median, [x_init], [y_init], gamma=gamma,
                segment_radius=segment_radius, roundness_threshold=roundness_threshold,
                max_feature_ratio=max_feature_ratio, bit_depth=bit_depth)

        # Keep the stars the extractor finds at their place
        if (len(fit[0]) == 1) and (math.hypot(fit[0][0] - x_c, fit[1][0] - y_c) <= 2.0):
            found[i] = fit[3][0]

    return found



def extractorNoiseFactor(img, sigma, segment_radius, x_avoid=None, y_avoid=None, mask=None, gamma=1.0,
        bit_depth=8, roundness_threshold=0.5, max_feature_ratio=0.8, n_positions=300, snr_target=5.0,
        flux_floor=FLUX_FLOOR_FF, seed=0):
    """ How much noisier the star extractor's intensity of a faint star is than white noise of the same
        per-pixel scatter, measured with the extractor itself.

        Gaussian stars of one intensity are put at random empty places of the image, one at a time, and measured
        with ExtractStars.fitPSF like real stars. The errors of the intensities are divided by their white-noise
        expectation, the scatter of the sky pixels in the annulus around the place (annulusSkyStd, 3 FWHM out,
        at least 5 px, 5 px wide) times the square root of the star area pi*(3 sigma)**2. Their robust scatter,
        without the flux floor, is the factor. A first round with brighter stars sets the intensity of the
        second, so the stars of the second come out at a S/N of about snr_target.

        Measuring with the extractor itself includes the noise it adds by fitting the position and the size of
        faint stars: on real FF files the intensity of a faint star scatters about 1.5 times more than a linear
        fit of a Gaussian and a constant at a fixed position would on the same empty places.

    Arguments:
        img: [ndarray] Image (rows, columns) the stars are measured on, before the gamma correction (as given to
            the extractor, e.g. the average pixel of an FF file with the dark and the flat applied).
        sigma: [float] Gaussian sigma of the stars (px).
        segment_radius: [int] Radius of the segment of the star fit (px), config.segment_radius.

    Keyword arguments:
        x_avoid: [array like] X coordinates of the stars, to measure away from them. None by default.
        y_avoid: [array like] Y coordinates of the stars. None by default.
        mask: [ndarray or MaskStructure] Mask image, 0 where masked. None by default.
        gamma: [float] Gamma of the camera (config.gamma).
        bit_depth: [int] Bit depth of the image (config.bit_depth).
        roundness_threshold: [float] config.roundness_threshold of the star fit.
        max_feature_ratio: [float] config.max_feature_ratio of the star fit.
        n_positions: [int] Number of places (300 measure the factor to about 8 %, a third of them also make the
            first round).
        snr_target: [float] S/N of the stars of the second round.
        flux_floor: [float] Relative flux scatter of the extractor which does not average down
            (FLUX_FLOOR_FF), taken out of the measured scatter.
        seed: [int] Seed of the random places, so the result is repeatable.

    Return:
        (factor, n_used): [tuple] The factor (NaN if fewer than 30 stars could be measured) and the number of
            measured stars of the second round.
    """

    # The bit depth, the white point and the median of the image as in the star extractor, and the gamma
    #   corrected image for the sky scatter
    img = np.asarray(img)
    bit_depth = effectiveBitDepth(img, bit_depth)
    gamma_wp = 2**bit_depth - 1
    img_median = float(np.median(img))
    img_corr = gammaCorrectionImage(img.astype(np.float32), gamma, wp=gamma_wp, out_type=np.float32)

    # The annulus around the places (3 FWHM out, at least 5 px, 5 px wide), and the margin for it and for the
    #   cut-outs
    r_inner = max(3*2.355*sigma, 5.0)
    r_outer = r_inner + 5.0
    margin = max(r_outer, segment_radius + 3) + 1

    # Empty places away from the stars and the mask, and the scatter of the sky pixels around them
    x_arr, y_arr = emptySkyPositions(img.shape, n_positions, margin, x_avoid=x_avoid, y_avoid=y_avoid,
        avoid_radius=max(15.0, 2*segment_radius), mask=mask, seed=seed)
    sky_std_arr = np.array([annulusSkyStd(img_corr, x, y, r_inner, r_outer) for x, y in zip(x_arr, y_arr)])
    valid = np.isfinite(sky_std_arr)
    x_arr, y_arr, sky_std_arr = x_arr[valid], y_arr[valid], sky_std_arr[valid]
    if len(x_arr) < 30:
        return np.nan, 0

    # The white-noise expectation of the intensity at the median sky
    white_scale = math.sqrt(math.pi*(3*sigma)**2)
    white_noise = np.median(sky_std_arr)*white_scale

    # The settings of the fits, and the random starting positions
    rng = np.random.RandomState(seed)
    fit_args = (sigma, segment_radius, gamma, gamma_wp, bit_depth, roundness_threshold, max_feature_ratio, rng)

    def factorFromStars(x_sel, y_sel, sky_sel, flux, floor):
        """ The robust scatter of the intensity errors in units of the white-noise expectation of each place,
            without the flux floor, and the number of stars found. """

        # Measure the stars, and keep those the extractor found
        found = _fitInjectedStars(img, img_median, x_sel, y_sel, flux, *fit_args)
        ok = np.isfinite(found)
        if np.count_nonzero(ok) < 30:
            return np.nan, int(np.count_nonzero(ok))

        # The errors around the median intensity (which holds the extractor's bias), one intensity for all
        #   places, so the error of the local sky scatter does not enter the measured intensities
        errors = (found[ok] - np.median(found[ok]))/(sky_sel[ok]*white_scale)

        # Their scatter, without the flux floor
        var_bg = robustStd(errors)**2 - (floor*np.median(found[ok])/white_noise)**2

        return math.sqrt(max(var_bg, 0.0)), int(np.count_nonzero(ok))

    # First round: stars at 10 times the white-noise expectation, found nearly always
    n_first = max(len(x_arr)//3, 30)
    factor_first, _ = factorFromStars(x_arr[:n_first], y_arr[:n_first], sky_std_arr[:n_first], 10*white_noise,
        0.0)
    if not np.isfinite(factor_first):
        return np.nan, 0

    # Second round: stars at the target S/N
    flux = snr_target*max(factor_first, 0.5)*white_noise

    return factorFromStars(x_arr, y_arr, sky_std_arr, flux, flux_floor)



def temporalNoise(frames):
    """ The noise of one frame per pixel, from the scatter of each pixel over the frames.

        For raw frames of cameras whose noise is white (the noise of neighbouring pixels and of consecutive
        frames independent), this is the noise of one frame; a measurement on a frame then has the noise
        given by apertureNoise.

    Arguments:
        frames: [ndarray] Frames (frame, rows, columns) of a static sky, dark (and flat) applied as for the
            measurement. Moving objects are tolerated (robust statistics).

    Return:
        [ndarray] Noise per pixel (rows, columns): 1.4826 times the median absolute deviation of the pixel from
            its median over the frames.
    """

    # The median of each pixel over the frames, and the scatter around it
    frames = np.asarray(frames, dtype=np.float32)
    median = np.median(frames, axis=0)

    return 1.4826*np.median(np.abs(frames - median[None]), axis=0)



def apertureNoise(noise_map, x, y, r_aperture, r_inner, r_outer):
    """ The noise of apertureIntensity on one frame with white noise, from the noise per pixel.

        The sum of the variances of the aperture pixels, plus the error of the background: the median of the
        annulus has the variance pi/2 times that of the mean, and is subtracted from every aperture pixel.

    Arguments:
        noise_map: [ndarray or float] Noise per pixel (rows, columns), e.g. from temporalNoise, or one value
            for the whole image.
        x: [float] X (column) coordinate. Pixel centres are at integer coordinates.
        y: [float] Y (row) coordinate.
        r_aperture: [float] Radius of the aperture (px).
        r_inner: [float] Inner radius of the background annulus (px).
        r_outer: [float] Outer radius of the background annulus (px).

    Return:
        [float] The noise of the intensity, NaN if the annulus is not inside the image.
    """

    # The pixel coordinates around the position
    x_min, x_max = int(np.floor(x - r_outer)), int(np.ceil(x + r_outer)) + 1
    y_min, y_max = int(np.floor(y - r_outer)), int(np.ceil(y + r_outer)) + 1
    y_ind, x_ind = np.mgrid[y_min:y_max, x_min:x_max]
    dist = np.hypot(x_ind - x, y_ind - y)
    aperture = dist <= r_aperture
    annulus = (dist >= r_inner) & (dist < r_outer)

    # The noise of the pixels: one value, or the map cut out at the aperture
    if np.ndim(noise_map) == 0:
        noise = np.full(dist.shape, float(noise_map))
    else:
        nrows, ncols = noise_map.shape
        if (x_min < 0) or (y_min < 0) or (x_max > ncols) or (y_max > nrows):
            return np.nan
        noise = noise_map[y_min:y_max, x_min:x_max].astype(np.float64)

    # The variance of the aperture sum and of the background subtracted from it
    n_ap = np.count_nonzero(aperture)
    var_sum = np.sum(noise[aperture]**2)
    var_bg = math.pi/2*np.mean(noise[annulus]**2)/np.count_nonzero(annulus)

    return math.sqrt(var_sum + n_ap**2*var_bg)



def snrTotal(intens, noise_bg, flux_floor=FLUX_FLOOR_FF, shot_gain=0.0):
    """ The S/N of the flux of a measurement: sky noise, the object's own photon noise and the flux floor.

        S/N_tot = I/sqrt(noise_bg**2 + shot_gain*I + (flux_floor*I)**2)

    Arguments:
        intens: [float or ndarray] Background subtracted intensity.
        noise_bg: [float or ndarray] Noise of the same measurement on empty sky (intens/noise_bg is the S/N
            against the sky).

    Keyword arguments:
        flux_floor: [float] Relative flux scatter which does not average down (FLUX_FLOOR_FF on FF averages,
            FLUX_FLOOR_FRAME on one raw frame).
        shot_gain: [float] Variance of the object's photon noise per unit of intensity: ADU per detected
            electron times the excess noise factor squared, divided by the number of averaged frames. 0 by
            default (negligible on FF averages of video cameras).

    Return:
        [float or ndarray] S/N of the flux.
    """

    # Work with arrays and with single values alike
    intens = np.asarray(intens, dtype=np.float64)
    noise_bg = np.asarray(noise_bg, dtype=np.float64)

    # The photon noise of the object only exists for a positive intensity
    shot_var = shot_gain*np.clip(intens, 0, None)

    return intens/np.sqrt(noise_bg**2 + shot_var + (flux_floor*intens)**2)



def magnitudeError(snr):
    """ The 1 sigma magnitude error for a given S/N of the flux (snrTotal): 2.5/ln(10)/(S/N).

    Arguments:
        snr: [float or ndarray] S/N of the flux.

    Return:
        [float or ndarray] Magnitude error, NaN for a non-positive S/N.
    """

    # The first-order error of a relative flux error 1/(S/N), none for a non-positive S/N
    snr = np.asarray(snr, dtype=np.float64)
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(snr > 0, MAG_PER_RELATIVE_FLUX/snr, np.nan)



def backgroundLimitedSNR(img, x_arr, y_arr, intens_arr, fwhm_arr, gamma=1.0, bit_depth=8, segment_radius=4,
        roundness_threshold=0.5, max_feature_ratio=0.8, mask=None, x_avoid=None, y_avoid=None,
        noise_factor=None):
    """ The S/N of stars against the noise their intensity has on empty sky (the S/N against the sky).

        The noise of each star is the scatter of the sky pixels in an annulus around it (3 FWHM out, at least
        5 px, 5 px wide), times the square root of the star area of the extractor's S/N (the 3 sigma ellipse),
        times the factor by which the extractor's intensity on empty places of the same image is noisier than
        this white-noise expectation (extractorNoiseFactor). The S/N is proportional to the star intensity.

    Arguments:
        img: [ndarray] The image the intensities were measured on (rows, columns), e.g. the average pixel of an
            FF file with the dark and the flat applied.
        x_arr: [ndarray] X (column) image coordinates of the stars.
        y_arr: [ndarray] Y (row) image coordinates of the stars.
        intens_arr: [ndarray] Background subtracted intensities of the stars (sums of the gamma corrected
            pixels, like IntensSum of CALSTARS).
        fwhm_arr: [ndarray] FWHM of the stars (px). A star without a positive FWHM gets the median of the others.

    Keyword arguments:
        gamma: [float] Gamma of the camera. The sky pixels are gamma corrected like the stars by the extractor.
        bit_depth: [int] Bit depth of the image, for the white point of the gamma correction.
        segment_radius: [int] Radius of the segment of the star fit (px), config.segment_radius.
        roundness_threshold: [float] config.roundness_threshold of the star fit.
        max_feature_ratio: [float] config.max_feature_ratio of the star fit.
        mask: [ndarray or MaskStructure] Mask image, 0 where masked, to measure the noise away from it. None by
            default.
        x_avoid: [array like] X coordinates of all stars of the image (also those not given), to measure the
            noise away from them. The given stars are always avoided.
        y_avoid: [array like] Y coordinates of all stars of the image.
        noise_factor: [float] The factor of extractorNoiseFactor, if already known. Measured on the image if
            None (default).

    Return:
        snr_arr: [ndarray] S/N per star, NaN where the noise could not be measured.
    """

    # The star columns as arrays, no S/N where the noise cannot be measured
    img = np.asarray(img)
    x_arr = np.atleast_1d(np.array(x_arr, dtype=np.float64))
    y_arr = np.atleast_1d(np.array(y_arr, dtype=np.float64))
    intens_arr = np.atleast_1d(np.array(intens_arr, dtype=np.float64))
    fwhm_arr = np.atleast_1d(np.array(fwhm_arr, dtype=np.float64))

    snr_arr = np.full(len(x_arr), np.nan)

    # Give the stars without a valid FWHM the median FWHM of the others
    fwhm_valid = np.isfinite(fwhm_arr) & (fwhm_arr > 0)
    if not np.any(fwhm_valid):
        return snr_arr
    fwhm_arr = np.where(fwhm_valid, fwhm_arr, np.median(fwhm_arr[fwhm_valid]))

    # Gamma correct the image like the star pixels, with the white point of the star extractor
    gamma_wp = 2**effectiveBitDepth(img, bit_depth) - 1
    img_corr = gammaCorrectionImage(img.astype(np.float32), gamma, wp=gamma_wp, out_type=np.float32)

    # Measure how much noisier the extractor's intensity is than white noise, at empty places of the image
    #   away from the stars, for the median star size
    if noise_factor is None:
        x_stars, y_stars = x_arr, y_arr
        if (x_avoid is not None) and (y_avoid is not None):
            x_stars = np.concatenate([x_stars, np.asarray(x_avoid, dtype=np.float64).ravel()])
            y_stars = np.concatenate([y_stars, np.asarray(y_avoid, dtype=np.float64).ravel()])
        noise_factor, _ = extractorNoiseFactor(img, np.median(fwhm_arr)/2.355, segment_radius,
            x_avoid=x_stars, y_avoid=y_stars, mask=mask, gamma=gamma, bit_depth=bit_depth,
            roundness_threshold=roundness_threshold, max_feature_ratio=max_feature_ratio)

    # Without the factor the noise is unknown
    if not np.isfinite(noise_factor):
        return snr_arr

    for i, (x, y, intens, fwhm) in enumerate(zip(x_arr, y_arr, intens_arr, fwhm_arr)):

        # Skip the stars without a position or an intensity
        if not (np.isfinite(x) and np.isfinite(y) and np.isfinite(intens)):
            continue

        # The scatter of the sky pixels in the annulus around the star
        r_inner = max(3*fwhm, 5.0)
        sky_std = annulusSkyStd(img_corr, x, y, r_inner, r_inner + 5.0)
        if not np.isfinite(sky_std):
            continue

        # The noise of the extractor's intensity: the white-noise expectation over the star area of the
        #   extractor's S/N (the 3 sigma ellipse), times the measured factor
        sigma = fwhm/2.355
        star_px_area = np.pi*(3*sigma)**2
        snr_arr[i] = intens/(noise_factor*sky_std*np.sqrt(star_px_area))

    return snr_arr
