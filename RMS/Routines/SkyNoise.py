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



def _pixelGaussian(shape, x, y, sigma):
    """ A Gaussian of unit volume integrated over the pixels (pixel centres at integer coordinates), as the light of
        a star falls on the pixels.

    Arguments:
        shape: [tuple] (rows, columns) of the cut-out.
        x: [float] X (column) coordinate of the centre in the cut-out.
        y: [float] Y (row) coordinate of the centre in the cut-out.
        sigma: [float] Gaussian sigma (px).

    Return:
        [ndarray] The fraction of the light in every pixel.
    """

    from scipy.special import erf

    # The fractions between the pixel edges along each axis
    x_edges = np.arange(shape[1] + 1) - 0.5
    y_edges = np.arange(shape[0] + 1) - 0.5
    x_frac = 0.5*np.diff(erf((x_edges - x)/(math.sqrt(2)*sigma)))
    y_frac = 0.5*np.diff(erf((y_edges - y)/(math.sqrt(2)*sigma)))

    return np.outer(y_frac, x_frac)



def detectionStart(img, x, y, search_radius=2):
    """ The position from which the star extractor starts the fit of a star (ExtractStars.extractStars): the
        local maximum of the image smoothed by a 2x2 mean, plus half a pixel, here the maximum within
        search_radius of the star.

    Arguments:
        img: [ndarray] Image or cut-out (rows, columns) with the star.
        x: [float] X (column) coordinate of the star.
        y: [float] Y (row) coordinate of the star.

    Keyword arguments:
        search_radius: [int] Half size of the box searched for the maximum (px).

    Return:
        (x_start, y_start): [tuple] The starting position.
    """

    import scipy.ndimage

    # The image smoothed as by the star detection
    smoothed = scipy.ndimage.convolve(img.astype(np.float64), np.full((2, 2), 0.25))

    # The maximum near the star, and the half pixel of the detection
    x0 = max(int(round(x)) - search_radius, 0)
    y0 = max(int(round(y)) - search_radius, 0)
    box = smoothed[y0:int(round(y)) + search_radius + 1, x0:int(round(x)) + search_radius + 1]
    y_max, x_max = np.unravel_index(np.argmax(box), box.shape)

    return x0 + x_max + 0.5, y0 + y_max + 0.5



def _fitInjectedStars(img, img_median, x_arr, y_arr, flux, sigma, segment_radius, gamma, gamma_wp, bit_depth,
        roundness_threshold, max_feature_ratio, raw_img=None, dark=None, flat_struct=None, response_gain=None,
        return_fwhm=False):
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

    Keyword arguments:
        raw_img: [ndarray] The image before the dark and the flat (e.g. the average pixel of the FF file), from
            which img was made. If given, the star is put into it, as the light of a real star, rounded to its
            integer pixel values, and the dark and the flat are applied to the cut-out as to the image (see
            extractorNoiseFactor). None by default (the star is put into img).
        dark: [ndarray] The dark subtracted from raw_img. None by default.
        flat_struct: [FlatStruct] The flat applied to raw_img (flat_img and flat_avg). None by default.
        response_gain: [ndarray] The true response of the pixels (relative to the flat average), by which the
            star's light enters raw_img. None by default: the flat (the star comes out of the flat exactly).
            With a smoothed flat, the pixel noise of the flat goes into the measured intensities.
        return_fwhm: [bool] Also return the fitted FWHM of the stars. False by default.

    Return:
        found: [ndarray] For each place, the measured intensity, NaN if the extractor did not find the star at
            its place. With return_fwhm, (found, fwhm_found) with the fitted FWHM of each star (NaN likewise).
    """

    # Import here, as the star extractor imports a lot more than this module needs
    from RMS.ExtractStars import fitPSF

    # Integer images get integer pixel values, the cut-outs reach 3 px beyond the segment of the fit
    is_integer = np.issubdtype(img.dtype, np.integer)
    half = segment_radius + 3

    found = np.full(len(x_arr), np.nan)
    fwhm_found = np.full(len(x_arr), np.nan)
    for i, (x, y) in enumerate(zip(x_arr, y_arr)):

        # Cut out the place and the star in the linear (gamma corrected) units of the extractor's intensity
        x0, y0 = int(x) - half, int(y) - half
        cut_slice = (slice(y0, y0 + 2*half + 1), slice(x0, x0 + 2*half + 1))
        cut = img[cut_slice].astype(np.float64)
        x_c, y_c = x - x0, y - y0
        star = flux*_pixelGaussian(cut.shape, x_c, y_c, sigma)

        # Add the star in the gamma corrected units and go back to the units of the image
        if gamma != 1.0:
            lin = gammaCorrectionImage(cut, gamma, wp=gamma_wp, out_type=np.float64) + star
            cut_star = gamma_wp*(np.clip(lin, 0, None)/gamma_wp)**gamma
        else:
            cut_star = cut + star

        # With the image before the calibration: the star's light enters the raw pixels (the change of the
        #   calibrated pixels taken back through the flat), which are rounded to integers like the average of the
        #   frames, and the dark and the flat are applied as to the whole image (integer results truncated)
        if raw_img is not None:
            flat_gain = 1.0
            if (flat_struct is not None) and (flat_struct.flat_img.shape == raw_img.shape):
                flat_gain = flat_struct.flat_img[cut_slice].astype(np.float64)/flat_struct.flat_avg
            star_gain = flat_gain if response_gain is None else response_gain[cut_slice]
            cut_raw = raw_img[cut_slice].astype(np.float64) + (cut_star - cut)*star_gain
            if np.issubdtype(raw_img.dtype, np.integer):
                cut_raw = np.clip(np.round(cut_raw), 0, np.iinfo(raw_img.dtype).max)
            if (dark is not None) and (dark.shape == raw_img.shape):
                cut_raw = np.clip(cut_raw - dark[cut_slice], 0, None)
            cut = cut_raw/flat_gain
            if is_integer:
                cut = np.floor(np.clip(cut, 0, np.iinfo(img.dtype).max))

        # Without it: the star is added to the calibrated image, integer images hold integer pixel values
        else:
            cut = cut_star
            if is_integer:
                cut = np.clip(np.round(cut), 0, gamma_wp)

        # Fit the star from where the star detection would start it (without the warnings of the fits of the
        #   faintest stars)
        x_init, y_init = detectionStart(cut, x_c, y_c)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            fit = fitPSF(cut.astype(np.float32), img_median, [x_init], [y_init], gamma=gamma,
                segment_radius=segment_radius, roundness_threshold=roundness_threshold,
                max_feature_ratio=max_feature_ratio, bit_depth=bit_depth)

        # Keep the stars the extractor finds at their place
        if (len(fit[0]) == 1) and (math.hypot(fit[0][0] - x_c, fit[1][0] - y_c) <= 2.0):
            found[i] = fit[3][0]

            # The FWHM as the extractor writes it (the mean quadratic sigma of the two axes)
            fwhm_found[i] = 2.355*math.sqrt((fit[4][0]**2 + fit[5][0]**2)/2.0)

    if return_fwhm:
        return found, fwhm_found

    return found



def extractorNoiseFactor(img, sigma, segment_radius, x_avoid=None, y_avoid=None, mask=None, gamma=1.0,
        bit_depth=8, roundness_threshold=0.5, max_feature_ratio=0.8, n_positions=300, snr_target=5.0,
        flux_floor=FLUX_FLOOR_FF, seed=0, raw_img=None, dark=None, flat_struct=None):
    """ How much noisier the star extractor's intensity of a faint star is than white noise of the same
        per-pixel scatter, measured with the extractor itself.

        Gaussian stars of one intensity (integrated over the pixels) are put at random empty places of the image,
        one at a time, and measured with ExtractStars.fitPSF like real stars, from where the star detection would
        start the fit (detectionStart). The errors of the intensities are divided by their white-noise
        expectation as the S/N of the stars takes it (backgroundLimitedSNR), the scatter of the sky pixels in the
        annulus around the place (annulusSkyStd, 3 FWHM out, at least 5 px, 5 px wide) times the square root of
        the star area pi*(3 sigma)**2 with the sigma the extractor fitted to each star (faint stars come out
        4-19 % wider than the median of the stars, which would otherwise make their S/N up to 13 % too low).
        Their robust scatter, without the flux floor, is the factor. A first round with brighter stars sets the
        intensity of the second, so the stars of the second come out at a S/N of about snr_target.

        Measuring with the extractor itself includes the noise it adds by fitting the position and the size of
        faint stars: on real FF files the intensity of a faint star scatters about 1.5 times more than a linear
        fit of a Gaussian and a constant at a fixed position would on the same empty places. The floor of the
        extractor (flux_floor) is taken out of the scatter; measured for the night (extractorFluxFloor without the
        flat noise), it brings the S/N of injected faint stars within 10 % of their scatter on most cameras, while
        the fixed FLUX_FLOOR_FF takes out too much on cameras whose floor is small.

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
        raw_img: [ndarray] The image before the dark and the flat, from which img was made (e.g. the average
            pixel of the FF file). If given, the stars are put into it as the light of real stars and rounded to
            its integer values, and the dark and the flat are applied to them as to the image. On cameras whose
            sky noise is small this matters: the rounding of the raw pixels, scaled by the flat, is a part of the
            noise of a real star. None by default (the stars are put into img).
        dark: [ndarray] The dark subtracted from raw_img. None by default.
        flat_struct: [FlatStruct] The flat applied to raw_img. None by default.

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

    # The settings of the fits
    fit_args = (sigma, segment_radius, gamma, gamma_wp, bit_depth, roundness_threshold, max_feature_ratio)

    def factorFromStars(x_sel, y_sel, sky_sel, flux, floor):
        """ The robust scatter of the intensity errors in units of the white-noise expectation of each place,
            without the flux floor, and the number of stars found. """

        # Measure the stars, and keep those the extractor found
        found, fwhm_found = _fitInjectedStars(img, img_median, x_sel, y_sel, flux, *fit_args, raw_img=raw_img,
            dark=dark, flat_struct=flat_struct, return_fwhm=True)
        ok = np.isfinite(found) & np.isfinite(fwhm_found) & (fwhm_found > 0)
        if np.count_nonzero(ok) < 30:
            return np.nan, int(np.count_nonzero(ok))

        # The white-noise expectation of each star with its fitted size, as in its S/N
        star_scale = np.sqrt(np.pi*(3*fwhm_found[ok]/2.355)**2)

        # The errors around the median intensity (which holds the extractor's bias), one intensity for all
        #   places, so the error of the local sky scatter does not enter the measured intensities
        errors = (found[ok] - np.median(found[ok]))/(sky_sel[ok]*star_scale)

        # Their scatter, without the flux floor
        floor_part = floor*np.median(found[ok])/(np.median(sky_sel[ok]*star_scale))
        var_bg = robustStd(errors)**2 - floor_part**2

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



def extractorFluxFloor(img, sigma, segment_radius, noise_factor, x_avoid=None, y_avoid=None, mask=None,
        gamma=1.0, bit_depth=8, roundness_threshold=0.5, max_feature_ratio=0.8, n_positions=200, snr_target=100.0,
        seed=0, raw_img=None, dark=None, flat_struct=None, flat_noise=True):
    """ The relative scatter of the star extractor's intensity of bright stars, which does not average down with
        the sky noise (the flux floor of snrTotal), measured with the extractor itself.

        Bright Gaussian stars of one intensity (S/N against the sky of about snr_target) are put at empty places of
        the image and measured with ExtractStars.fitPSF; the robust relative scatter of their intensities, without
        the part of the sky noise, is the floor. It holds the error of the fit (larger for a small segment of the
        fit) and, with the raw image and the flat, the pixel noise of the flat: the stars' light enters through
        the smoothed flat (the true response) and is divided by the flat as measured.

    Arguments:
        img: [ndarray] Image (rows, columns) the stars are measured on (see extractorNoiseFactor).
        sigma: [float] Gaussian sigma of the stars (px).
        segment_radius: [int] Radius of the segment of the star fit (px), config.segment_radius.
        noise_factor: [float] The noise factor of the image (extractorNoiseFactor), to set the intensity.

    Keyword arguments:
        x_avoid: [array like] X coordinates of the stars, to measure away from them. None by default.
        y_avoid: [array like] Y coordinates of the stars. None by default.
        mask: [ndarray or MaskStructure] Mask image, 0 where masked. None by default.
        gamma: [float] Gamma of the camera (config.gamma).
        bit_depth: [int] Bit depth of the image (config.bit_depth).
        roundness_threshold: [float] config.roundness_threshold of the star fit.
        max_feature_ratio: [float] config.max_feature_ratio of the star fit.
        n_positions: [int] Number of places.
        snr_target: [float] S/N against the sky of the stars (lower if their peak would come near saturation).
        seed: [int] Seed of the random places, so the result is repeatable.
        raw_img: [ndarray] The image before the dark and the flat (see extractorNoiseFactor). None by default.
        dark: [ndarray] The dark of raw_img. None by default.
        flat_struct: [FlatStruct] The flat of raw_img. None by default.
        flat_noise: [bool] Include the pixel noise of the flat (True by default). Without it, the floor is the
            extractor's own, as in the stars of extractorNoiseFactor.

    Return:
        (flux_floor, n_used): [tuple] The relative scatter (NaN if fewer than 30 stars could be measured) and the
            number of measured stars.
    """

    import scipy.ndimage

    # The bit depth, the white point and the median of the image as in the star extractor, and the gamma
    #   corrected image for the sky scatter
    img = np.asarray(img)
    bit_depth = effectiveBitDepth(img, bit_depth)
    gamma_wp = 2**bit_depth - 1
    img_median = float(np.median(img))
    img_corr = gammaCorrectionImage(img.astype(np.float32), gamma, wp=gamma_wp, out_type=np.float32)

    # Empty places and the scatter of the sky around them (the annulus of backgroundLimitedSNR)
    r_inner = max(3*2.355*sigma, 5.0)
    r_outer = r_inner + 5.0
    margin = max(r_outer, segment_radius + 3) + 1
    x_arr, y_arr = emptySkyPositions(img.shape, n_positions, margin, x_avoid=x_avoid, y_avoid=y_avoid,
        avoid_radius=max(15.0, 2*segment_radius), mask=mask, seed=seed)
    sky_std_arr = np.array([annulusSkyStd(img_corr, x, y, r_inner, r_outer) for x, y in zip(x_arr, y_arr)])
    valid = np.isfinite(sky_std_arr)
    if np.count_nonzero(valid) < 30:
        return np.nan, 0

    # The intensity of the stars, at the target S/N against the median sky, but with the peak below 80 % of the
    #   white point on the median sky (a saturated star is not measured like the others, and its flux is clipped)
    white_noise = np.median(sky_std_arr[valid])*math.sqrt(math.pi*(3*sigma)**2)
    flux = snr_target*noise_factor*white_noise
    peak_max = 0.8*gamma_wp - float(np.median(img_corr))
    if peak_max > 0:
        flux = min(flux, peak_max*2*np.pi*sigma**2)
    snr_target = flux/(noise_factor*white_noise)

    # The true response of the pixels: the flat smoothed over 2 px, so its pixel noise is a part of the floor
    response_gain = None
    if flat_noise and (raw_img is not None) and (flat_struct is not None) \
            and (flat_struct.flat_img.shape == raw_img.shape):
        response_gain = scipy.ndimage.gaussian_filter(flat_struct.flat_img.astype(np.float64), 2.0)\
            /flat_struct.flat_avg

    # Measure the stars, and keep those the extractor found
    found = _fitInjectedStars(img, img_median, x_arr[valid], y_arr[valid], flux, sigma, segment_radius, gamma,
        gamma_wp, bit_depth, roundness_threshold, max_feature_ratio, raw_img=raw_img, dark=dark,
        flat_struct=flat_struct, response_gain=response_gain)
    found = found[np.isfinite(found)]
    if len(found) < 30:
        return np.nan, len(found)

    # The relative scatter, without the part of the sky noise
    var_rel = (robustStd(found)/np.median(found))**2 - (1.0/snr_target)**2

    return math.sqrt(max(var_rel, 0.0)), len(found)



def extractorNoise(img, sigma, segment_radius, flat_noise=True, **kwargs):
    """ The noise factor of the star extractor and its flux floor, measured on an image with test stars: first the
        floor of the extractor alone (extractorFluxFloor, the factor only sets the intensity of its bright test
        stars), then the factor without that floor (extractorNoiseFactor), then the floor with the pixel noise of
        the flat, for the magnitude errors.

    Arguments:
        img: [ndarray] Image (rows, columns) the stars are measured on (see extractorNoiseFactor).
        sigma: [float] Gaussian sigma of the stars (px).
        segment_radius: [int] Radius of the segment of the star fit (px), config.segment_radius.

    Keyword arguments:
        flat_noise: [bool] Also measure the floor with the pixel noise of the flat (True by default; False saves
            its test stars when only the factor is needed).
        The other keyword arguments of extractorNoiseFactor (x_avoid, y_avoid, mask, gamma, bit_depth,
            roundness_threshold, max_feature_ratio, seed, raw_img, dark, flat_struct).

    Return:
        [dict] 'noise_factor', 'flux_floor_extractor' (the floor of the extractor alone) and 'flux_floor' (with
            the pixel noise of the flat if flat_noise, else the extractor's), NaN where they could not be
            measured.
    """

    # The floor of the extractor alone, with a typical factor for the intensity of its test stars
    floor_extractor, _ = extractorFluxFloor(img, sigma, segment_radius, 2.0, flat_noise=False, **kwargs)

    # The factor without that floor (the fixed floor if it could not be measured)
    factor, _ = extractorNoiseFactor(img, sigma, segment_radius,
        flux_floor=floor_extractor if np.isfinite(floor_extractor) else FLUX_FLOOR_FF, **kwargs)

    # The floor with the pixel noise of the flat
    floor = floor_extractor
    if flat_noise and np.isfinite(factor):
        floor, _ = extractorFluxFloor(img, sigma, segment_radius, factor, flat_noise=True, **kwargs)
        if not np.isfinite(floor):
            floor = floor_extractor

    return {'noise_factor': factor, 'flux_floor_extractor': floor_extractor, 'flux_floor': floor}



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



def snrMagnitudeError(snr_bg, flux_floor=FLUX_FLOOR_FRAME, systematic=0.0, shot_gain=0.0, intens=None):
    """ The 1 sigma magnitude error from a background-limited S/N, combining sky noise, the relative flux
        floor, optional source shot noise, and an optional systematic magnitude error (e.g. zero-point scatter
        platepar.mag_lev_stddev) in quadrature.

    Arguments:
        snr_bg: [float or ndarray] S/N against the sky (intensity over empty-sky noise).

    Keyword arguments:
        flux_floor: [float] Relative flux scatter that does not average down (FLUX_FLOOR_FRAME on single
            frames, FLUX_FLOOR_FF or the night's measured floor on FF averages).
        systematic: [float] Systematic magnitude error added in quadrature (mag). 0.0 by default.
        shot_gain: [float] Variance of the object's photon noise per unit of intensity (see snrTotal). 0.0 by
            default.
        intens: [float or ndarray] Background subtracted intensity, needed only when shot_gain > 0. None by
            default.

    Return:
        [float or ndarray] Total 1 sigma magnitude error (mag), NaN where snr_bg is non-positive or non-finite.
    """

    scalar = np.ndim(snr_bg) == 0
    snr_arr = np.asarray(snr_bg, dtype=np.float64)

    with np.errstate(divide='ignore', invalid='ignore'):
        valid = np.isfinite(snr_arr) & (snr_arr > 0)
        if (intens is not None) and (shot_gain > 0):
            intens_arr = np.asarray(intens, dtype=np.float64)
            noise_bg = np.where(valid, intens_arr/snr_arr, np.nan)
            snr_tot = snrTotal(intens_arr, noise_bg, flux_floor=flux_floor, shot_gain=shot_gain)
        else:
            noise_rel = np.where(valid, 1.0/snr_arr, np.nan)
            snr_tot = snrTotal(1.0, noise_rel, flux_floor=flux_floor)

        mag_err_random = magnitudeError(snr_tot)
        mag_err_total = np.sqrt(mag_err_random**2 + float(systematic)**2)

    if scalar:
        return float(mag_err_total)

    return mag_err_total



def footprintSkyNoise(img, footprint, bg_footprint=None, mask=None, local_bg_std=None, n_positions=200,
        min_samples=20, seed=0):
    """ The background noise of summing pixels over an arbitrary 2D footprint (circular aperture or meteor
        streak mask) on an image, measured at random empty places of the same image.

        Because the exact pixel footprint is evaluated on the real image, this captures any spatial noise
        correlation (e.g. video compression or ISP smoothing on meteor cameras) as well as white noise on raw
        frames, without assuming a circular shape. When local_bg_std is given, each random placement's sum is
        normalized by the sky scatter around that placement and scaled to local_bg_std so spatially varying
        noise across the frame (e.g. moon glow or vignetting) is reflected at the source position.

    Arguments:
        img: [ndarray] 2D image (rows, columns) in the same units as the intensity sum (gamma corrected if the
            intensity is gamma corrected, and background subtracted if bg_footprint is None).
        footprint: [ndarray] 2D boolean array marking the photometric pixels (True where summed).

    Keyword arguments:
        bg_footprint: [ndarray] Optional 2D boolean array of the same shape as footprint marking local
            background pixels whose median is subtracted per pixel of footprint at each placement (for static
            or peripheral-background measurements). None by default (img is already background subtracted).
        mask: [ndarray or MaskStructure] Optional valid-pixel mask of the same shape as img (0/False where
            masked or excluded, e.g. camera mask or bright stars). None by default.
        local_bg_std: [float] Optional local per-pixel sky scatter (robustStd) around the measured source on
            the same image. When positive and finite, normalizes each sampled sum by its own local sky scatter
            and rescales to local_bg_std. None by default.
        n_positions: [int] Number of random placements to sample. 200 by default.
        min_samples: [int] Fewest valid placements required for a finite result. 20 by default.
        seed: [int] Seed of the random placements, so the result is repeatable. 0 by default.

    Return:
        (noise, n_used): [tuple] Robust standard deviation of the empty-sky sums (NaN if too few placements
            fit or the scatter is zero) and the number of placements used.
    """

    img = np.asarray(img, dtype=np.float64)
    if img.ndim != 2:
        return np.nan, 0

    fp = np.asarray(footprint, dtype=bool)
    if (fp.ndim != 2) or (not np.any(fp)):
        return np.nan, 0

    # Trim footprint (and bg_footprint if given) to the tight bounding box of active pixels
    if bg_footprint is not None:
        bg_fp = np.asarray(bg_footprint, dtype=bool)
        if (bg_fp.shape != fp.shape) or (not np.any(bg_fp)):
            bg_fp = None
    else:
        bg_fp = None

    active = fp if bg_fp is None else (fp | bg_fp)
    rows_any = np.any(active, axis=1)
    cols_any = np.any(active, axis=0)
    r_idx = np.nonzero(rows_any)[0]
    c_idx = np.nonzero(cols_any)[0]
    r0_trim, r1_trim = int(r_idx[0]), int(r_idx[-1]) + 1
    c0_trim, c1_trim = int(c_idx[0]), int(c_idx[-1]) + 1

    fp = fp[r0_trim:r1_trim, c0_trim:c1_trim]
    if bg_fp is not None:
        bg_fp = bg_fp[r0_trim:r1_trim, c0_trim:c1_trim]

    use_local_norm = (local_bg_std is not None) and np.isfinite(local_bg_std) and (float(local_bg_std) > 0)
    ring_coords = None
    max_ring_samples = 256
    if use_local_norm:
        # Use a wide, strided outer ring (pad=12, stride 2, capped at max_ring_samples) around the footprint
        #   so per-placement scatter is stable on correlated noise without unbounded memory on long streaks
        pad = 12
        fp_pad = np.pad(fp, pad, mode='constant', constant_values=False)
        if bg_fp is not None:
            bg_pad = np.pad(bg_fp, pad, mode='constant', constant_values=False)
        else:
            bg_pad = None
        ring_cand = ~fp_pad if (bg_pad is None) else (~(fp_pad | bg_pad))
        rr_all, cc_all = np.nonzero(ring_cand)
        keep = ((rr_all % 2) == 0) & ((cc_all % 2) == 0)
        rr_ring, cc_ring = rr_all[keep], cc_all[keep]
        if len(rr_ring) > max_ring_samples:
            sel = np.linspace(0, len(rr_ring) - 1, max_ring_samples).astype(np.intp)
            rr_ring, cc_ring = rr_ring[sel], cc_ring[sel]
        if (fp_pad.shape[0] < img.shape[0]) and (fp_pad.shape[1] < img.shape[1]) and (len(rr_ring) >= 10):
            fp = fp_pad
            bg_fp = bg_pad
            ring_coords = (rr_ring, cc_ring)
        elif (bg_fp is not None) and (int(np.count_nonzero(bg_fp)) >= 10):
            bdr_tmp, bdc_tmp = np.nonzero(bg_fp)
            if len(bdr_tmp) > max_ring_samples:
                sel = np.linspace(0, len(bdr_tmp) - 1, max_ring_samples).astype(np.intp)
                bdr_tmp, bdc_tmp = bdr_tmp[sel], bdc_tmp[sel]
            ring_coords = (bdr_tmp, bdc_tmp)
        else:
            use_local_norm = False

    fp_h, fp_w = fp.shape
    nrows, ncols = img.shape
    max_r = nrows - fp_h
    max_c = ncols - fp_w
    if (max_r <= 0) or (max_c <= 0):
        return np.nan, 0

    # Optional valid-pixel mask (0/False where masked)
    mask_img = getattr(mask, 'img', mask)
    if (mask_img is not None) and (np.shape(mask_img) == img.shape):
        valid_mask = np.asarray(mask_img) != 0
    else:
        valid_mask = None

    dr, dc = np.nonzero(fp)
    n_fp = len(dr)
    check_parts_r = [dr]
    check_parts_c = [dc]
    if bg_fp is not None:
        bdr, bdc = np.nonzero(bg_fp)
        check_parts_r.append(bdr)
        check_parts_c.append(bdc)
    else:
        bdr = bdc = None
    if ring_coords is not None:
        rdr, rdc = ring_coords
        check_parts_r.append(rdr)
        check_parts_c.append(rdc)
    else:
        rdr = rdc = None

    check_r = np.concatenate(check_parts_r) if len(check_parts_r) > 1 else dr
    check_c = np.concatenate(check_parts_c) if len(check_parts_c) > 1 else dc

    # Bound peak working memory (~1 MB per chunk) regardless of footprint area
    max_chunk_elems = 100000
    eval_chunk = max(1, max_chunk_elems//max(len(check_r), 1))

    # Draw random top-left corners away from masked pixels
    rng = np.random.RandomState(seed)
    r_list, c_list = [], []
    if valid_mask is None:
        n_draw = min(n_positions, (max_r + 1)*(max_c + 1))
        r_arr = rng.randint(0, max_r + 1, size=n_draw)
        c_arr = rng.randint(0, max_c + 1, size=n_draw)
    else:
        # Draw in memory-bounded chunks and filter placements that overlap masked pixels
        max_candidates = max(n_positions*40, 2560)
        drawn = 0
        while (len(r_list) < n_positions) and (drawn < max_candidates):
            batch = min(eval_chunk, max_candidates - drawn)
            drawn += batch
            rr = rng.randint(0, max_r + 1, size=batch)
            cc = rng.randint(0, max_c + 1, size=batch)
            ok = np.all(valid_mask[rr[:, None] + check_r[None, :], cc[:, None] + check_c[None, :]], axis=1)
            if np.any(ok):
                need = n_positions - len(r_list)
                r_list.extend(rr[ok][:need].tolist())
                c_list.extend(cc[ok][:need].tolist())
        r_arr = np.asarray(r_list, dtype=np.intp)
        c_arr = np.asarray(c_list, dtype=np.intp)

    if len(r_arr) < min_samples:
        return np.nan, int(len(r_arr))

    # Evaluate the footprint sums (and optional local-ring scatters) in memory-bounded chunks
    n_pos = len(r_arr)
    sums = np.empty(n_pos, dtype=np.float64)
    place_std = np.empty(n_pos, dtype=np.float64) if (use_local_norm and (rdr is not None)) else None

    for i0 in range(0, n_pos, eval_chunk):
        i1 = min(i0 + eval_chunk, n_pos)
        rr = r_arr[i0:i1]
        cc = c_arr[i0:i1]

        fp_vals = img[rr[:, None] + dr[None, :], cc[:, None] + dc[None, :]]
        chunk_sums = np.sum(fp_vals, axis=1)
        if bg_fp is not None:
            bg_vals = img[rr[:, None] + bdr[None, :], cc[:, None] + bdc[None, :]]
            chunk_sums = chunk_sums - n_fp*np.median(bg_vals, axis=1)
        sums[i0:i1] = chunk_sums

        if place_std is not None:
            ring_vals = img[rr[:, None] + rdr[None, :], cc[:, None] + rdc[None, :]]
            ring_med = np.median(ring_vals, axis=1, keepdims=True)
            place_std[i0:i1] = 1.4826*np.median(np.abs(ring_vals - ring_med), axis=1)

    finite = np.isfinite(sums)
    n_used = int(np.count_nonzero(finite))
    if n_used < min_samples:
        return np.nan, n_used

    # When requested, center the sampled sums (so any constant sky pedestal does not couple with
    #   per-placement scatter fluctuations), normalize by local sky scatter, and scale to local_bg_std
    if place_std is not None:
        ok_norm = finite & np.isfinite(place_std) & (place_std > 0)
        if int(np.count_nonzero(ok_norm)) >= min_samples:
            centered_sums = sums[ok_norm] - float(np.median(sums[ok_norm]))
            norm_noise = robustStd(centered_sums/place_std[ok_norm])
            if np.isfinite(norm_noise) and (norm_noise > 0):
                return float(norm_noise*float(local_bg_std)), int(np.count_nonzero(ok_norm))

    noise = robustStd(sums[finite])
    if (not np.isfinite(noise)) or (noise <= 0):
        return np.nan, n_used

    return float(noise), n_used



# Results of ffNoiseMaps for the last image as (inputs, maps, {hp_sigma: filtered image and its scatter}), under the key
#   'last'. An entry is never changed for another image but replaced as a whole, so that threads don't mix them up
FF_NOISE_CACHE = {}

# Number of filtered images which are kept
MAX_FILTERED_IMAGES = 4


def ffNoiseMaps(avepixel, stdpixel, hp_sigma, gamma=1.0, bit_depth=8, mask=None, dark=None, flat_struct=None):
    """ The part of ffFootprintSkyNoise which is the same for all footprints of a size on an FF file. It takes most of
        the time, and the picks of a meteor are measured one by one on the same FF file, so the results of the last
        image are kept.

    Arguments:
        avepixel: [ndarray] 2D FF avepixel image (raw ADU, before dark/flat/gamma).
        stdpixel: [ndarray] 2D FF stdpixel image (same shape as avepixel, raw ADU per-pixel single-frame std).
        hp_sigma: [float] Standard deviation of the Gaussian smoothing which removes the sky gradients (px).

    Keyword arguments:
        gamma, bit_depth, mask, dark, flat_struct: See ffFootprintSkyNoise.

    Return:
        sigma_1_map, valid, ave_hp, s_ave: [ndarray, ndarray, ndarray, float] Per-pixel single-frame noise, the pixels
            which can be used, the high-pass filtered avepixel, and its scatter (NaN if there is none). The arrays are
            kept, so they are read-only.
    """

    import scipy.ndimage

    mask_img = getattr(mask, 'img', mask)

    # Everything the results depend on. The values are compared, so an image which was changed in place is noticed too
    inputs = [avepixel, stdpixel, mask_img, dark, getattr(flat_struct, 'flat_img', None),
              getattr(flat_struct, 'flat_avg', None), gamma, bit_depth]
    entry = FF_NOISE_CACHE.get('last')

    if (entry is None) or (not all(np.array_equal(new, old) for new, old in zip(inputs, entry[0]))):

        ave_f = np.asarray(avepixel, dtype=np.float32)
        std_f = np.asarray(stdpixel, dtype=np.float32)
        wp = float(2**bit_depth - 1)

        # Apply dark to avepixel (a constant dark offset does not change temporal stdpixel)
        if dark is not None:
            from RMS.Routines.Image import applyDark
            ave_d = applyDark(ave_f, dark).astype(np.float32)
        else:
            ave_d = ave_f

        # Propagate stdpixel through any flat field and gamma correction around the sky level ave_d. Do not
        #   upper-clip floating-point values at wp so flat-corrected skies above wp preserve their real noise,
        #   matching gammaCorrectionImage on floating-point frames.
        hi_raw = np.clip(ave_d + std_f, 0.0, None)
        lo_raw = np.clip(ave_d - std_f, 0.0, None)
        mid_raw = np.clip(ave_d, 0.0, None)

        if flat_struct is not None:
            from RMS.Routines.Image import applyFlat
            ave_proc = applyFlat(mid_raw, flat_struct).astype(np.float32)
            hi_proc = applyFlat(hi_raw, flat_struct).astype(np.float32)
            lo_proc = applyFlat(lo_raw, flat_struct).astype(np.float32)
        else:
            ave_proc = mid_raw
            hi_proc = hi_raw
            lo_proc = lo_raw

        ave_g = gammaCorrectionImage(np.clip(ave_proc, 0.0, None), gamma, bp=0, wp=wp, out_type=np.float32)
        hi_g = gammaCorrectionImage(np.clip(hi_proc, 0.0, None), gamma, bp=0, wp=wp, out_type=np.float32)
        lo_g = gammaCorrectionImage(np.clip(lo_proc, 0.0, None), gamma, bp=0, wp=wp, out_type=np.float32)

        # Centered difference where ave - std stays non-negative, one-sided upward near 0
        near_low = (ave_d - std_f) < 0.0
        sigma_1_map = np.where(near_low, hi_g - ave_g, 0.5*(hi_g - lo_g))

        if (mask_img is not None) and (np.shape(mask_img) == ave_f.shape):
            valid = np.asarray(mask_img) != 0
        else:
            valid = np.ones(ave_f.shape, dtype=bool)

        for image in (sigma_1_map, valid, ave_g):
            image.flags.writeable = False

        entry = ([None if value is None else np.array(value) for value in inputs], (sigma_1_map, valid, ave_g), {})
        FF_NOISE_CACHE['last'] = entry

    _, (sigma_1_map, valid, ave_g), filtered = entry

    # Remove the large-scale sky gradients without affecting the pixel-to-pixel correlation, once for every size
    results = filtered.get(hp_sigma)
    if results is None:

        ave_hp = ave_g - scipy.ndimage.gaussian_filter(ave_g, sigma=hp_sigma)
        ave_hp.flags.writeable = False

        hp_vals = ave_hp[valid]
        hp_vals = hp_vals[np.isfinite(hp_vals)]
        s_ave = np.nan
        if hp_vals.size >= 2:
            med = float(np.median(hp_vals))
            mad_s = 1.4826*float(np.median(np.abs(hp_vals - med)))
            if mad_s > 0:
                clipped = hp_vals[np.abs(hp_vals - med) <= 3.0*mad_s]
                if clipped.size >= 2:
                    s_ave = float(np.std(clipped))
            if not np.isfinite(s_ave):
                s_ave = float(np.std(hp_vals))

        if len(filtered) >= MAX_FILTERED_IMAGES:
            filtered.clear()

        results = (ave_hp, s_ave)
        filtered[hp_sigma] = results

    return (sigma_1_map, valid) + results



def ffFootprintSkyNoise(avepixel, stdpixel, footprint, gamma=1.0, bit_depth=8, mask=None, local_slice=None,
        dark=None, flat_struct=None, n_positions=200, min_samples=20, seed=0):
    """ Single-frame empty-sky noise of summing pixels over an arbitrary 2D footprint on an FF file, where a
        reconstructed frame only holds maxpixel values at ~1/256 of pixels and equals avepixel everywhere else.

        Combines the per-pixel single-frame temporal scatter (stdpixel, propagated through any flat and gamma
        correction at the local sky level) with the spatial noise correlation factor of the exact footprint
        measured on the high-pass filtered avepixel image.

    Arguments:
        avepixel: [ndarray] 2D FF avepixel image (raw ADU, before dark/flat/gamma).
        stdpixel: [ndarray] 2D FF stdpixel image (same shape as avepixel, raw ADU per-pixel single-frame std).
        footprint: [ndarray] 2D boolean array marking the photometric pixels (True where summed).

    Keyword arguments:
        gamma: [float] Camera gamma used for photometry. 1.0 by default.
        bit_depth: [int] Bit depth of the image. 8 by default.
        mask: [ndarray or MaskStructure] Optional valid-pixel mask of the same shape as avepixel (0/False
            where masked or excluded, e.g. camera mask and bright stars). None by default.
        local_slice: [tuple of slice] Optional (slice0, slice1) selecting the local neighbourhood of the
            source for measuring the local per-pixel stdpixel noise. None by default (uses whole valid image).
        dark: [ndarray] Optional dark frame (same shape as avepixel). None by default.
        flat_struct: [Flat struct] Optional flat field structure (same shape as avepixel). None by default.
        n_positions: [int] Number of random placements for measuring the spatial correlation factor. 200 by
            default.
        min_samples: [int] Fewest valid placements required for measuring the correlation factor. 20 by default.
        seed: [int] Seed of the random placements. 0 by default.

    Return:
        [float] Single-frame empty-sky noise of the footprint sum in gamma-corrected units, NaN if it could
            not be estimated.
    """

    if (np.ndim(avepixel) != 2) or (np.shape(stdpixel) != np.shape(avepixel)):
        return np.nan

    fp = np.asarray(footprint, dtype=bool)
    n_fp = int(np.count_nonzero(fp))
    if (fp.ndim != 2) or (n_fp == 0):
        return np.nan

    # Noise of the whole image, which is the same for all footprints of this size
    hp_sigma = max(15.0, float(max(fp.shape)))
    sigma_1_map, valid, ave_hp, s_ave = ffNoiseMaps(avepixel, stdpixel, hp_sigma, gamma=gamma, bit_depth=bit_depth,
        mask=mask, dark=dark, flat_struct=flat_struct)

    # Local per-pixel single-frame noise if a local crop slice is given, else global median over valid pixels
    sigma_1 = np.nan
    if local_slice is not None:
        local_vals = sigma_1_map[local_slice]
        local_valid = valid[local_slice]
        local_finite = local_vals[local_valid & np.isfinite(local_vals) & (local_vals > 0)]
        if local_finite.size > 0:
            sigma_1 = float(np.median(local_finite))

    if (not np.isfinite(sigma_1)) or (sigma_1 <= 0):
        global_finite = sigma_1_map[valid & np.isfinite(sigma_1_map) & (sigma_1_map > 0)]
        if global_finite.size == 0:
            return np.nan
        sigma_1 = float(np.median(global_finite))

    # Spatial correlation factor of the exact footprint on high-pass filtered avepixel
    nf_ave, _ = footprintSkyNoise(ave_hp, fp, mask=valid, n_positions=n_positions, min_samples=min_samples,
        seed=seed)

    if np.isfinite(nf_ave) and np.isfinite(s_ave) and (s_ave > 0):
        corr = max(1.0, nf_ave/(s_ave*math.sqrt(n_fp)))
    else:
        corr = 1.0

    return float(corr*sigma_1*math.sqrt(n_fp))



def regionBackgroundSNR(intensity, source_px_count, bg_std, bg_px_count=None, noise_bg=None):
    """ Background-limited S/N of a pixel-sum measurement (a manual pick or a meteor streak in one frame).

        Uses an empirically measured empty-sky noise (noise_bg, e.g. from footprintSkyNoise or
        emptySkyNoise) when available. Otherwise falls back to white-noise scaling of bg_std over
        source_px_count pixels (plus the median-background variance term when bg_px_count is given). Never
        counts the sky level as Poisson noise.

    Arguments:
        intensity: [float] Background subtracted intensity sum.
        source_px_count: [int or float] Number of pixels summed in the source footprint.
        bg_std: [float] Per-pixel sky scatter (used only when noise_bg is None or invalid).

    Keyword arguments:
        bg_px_count: [int or float] Number of background pixels whose median was subtracted from each source
            pixel (adds pi/2*N**2/M to the white-noise variance fallback). None when the background was
            subtracted from a multi-frame average (avepixel). None by default.
        noise_bg: [float] Empirically measured empty-sky noise of the same footprint (from footprintSkyNoise).
            None by default.

    Return:
        [float] S/N against the sky (0.0 if intensity or noise is non-positive or non-finite).
    """

    if (intensity is None) or (source_px_count is None):
        return 0.0

    intensity = float(intensity)
    source_px_count = float(source_px_count)
    if (not np.isfinite(intensity)) or (intensity <= 0) or (not np.isfinite(source_px_count)) or (source_px_count <= 0):
        return 0.0

    # Preferred: empirically measured empty-sky noise of the exact footprint
    if (noise_bg is not None) and np.isfinite(noise_bg) and (noise_bg > 0):
        return float(intensity/float(noise_bg))

    # Fallback: white-noise scaling of the local sky scatter
    if (bg_std is None) or (not np.isfinite(bg_std)) or (bg_std <= 0):
        return 0.0

    n_eff = source_px_count
    if (bg_px_count is not None) and np.isfinite(bg_px_count) and (bg_px_count > 0):
        n_eff = n_eff + (math.pi/2.0)*(source_px_count**2)/float(bg_px_count)

    return float(intensity/(float(bg_std)*math.sqrt(n_eff)))



def backgroundLimitedSNR(img, x_arr, y_arr, intens_arr, fwhm_arr, gamma=1.0, bit_depth=8, segment_radius=4,
        roundness_threshold=0.5, max_feature_ratio=0.8, mask=None, x_avoid=None, y_avoid=None,
        noise_factor=None, raw_img=None, dark=None, flat_struct=None):
    """ The S/N of stars against the noise their intensity has on empty sky (the S/N against the sky).

        The noise of each star is the scatter of the sky pixels in an annulus around it (3 FWHM out, at least
        5 px, 5 px wide), times the square root of the star area of the extractor's S/N (the 3 sigma ellipse),
        times the factor by which the extractor's intensity on empty places of the same image is noisier than
        this white-noise expectation (extractorNoise: the factor without the floor of the extractor). The S/N is
        proportional to the star intensity.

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
        raw_img: [ndarray] The image before the dark and the flat, for the measurement of the factor (see
            extractorNoiseFactor). None by default.
        dark: [ndarray] The dark of raw_img. None by default.
        flat_struct: [FlatStruct] The flat of raw_img. None by default.

    Return:
        snr_arr: [ndarray] S/N per star, NaN where the noise could not be measured (no factor, or a star off the
            image or without a position or an intensity).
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
        noise_factor = extractorNoise(img, np.median(fwhm_arr)/2.355, segment_radius, flat_noise=False,
            x_avoid=x_stars, y_avoid=y_stars, mask=mask, gamma=gamma, bit_depth=bit_depth,
            roundness_threshold=roundness_threshold, max_feature_ratio=max_feature_ratio, raw_img=raw_img,
            dark=dark, flat_struct=flat_struct)['noise_factor']

    # Without the factor the noise is unknown
    if not np.isfinite(noise_factor):
        return snr_arr

    # The scatter of the sky pixels in the annulus around every star
    sky_std_arr = np.full(len(x_arr), np.nan)
    for i, (x, y, fwhm) in enumerate(zip(x_arr, y_arr, fwhm_arr)):
        if np.isfinite(x) and np.isfinite(y):
            r_inner = max(3*fwhm, 5.0)
            sky_std_arr[i] = annulusSkyStd(img_corr, x, y, r_inner, r_inner + 5.0)

    # A star on the image whose annulus gives no scatter (too few pixels at the edge, or a sky of one integer
    #   value around it on a quiet camera) gets the median scatter of the others
    nrows, ncols = img.shape
    on_image = np.isfinite(x_arr) & np.isfinite(y_arr) & (x_arr >= 0) & (x_arr <= ncols - 1) & (y_arr >= 0) \
        & (y_arr <= nrows - 1)
    measured = np.isfinite(sky_std_arr)
    if np.any(measured):
        sky_std_arr[on_image & ~measured] = np.median(sky_std_arr[measured])

    # The noise of the extractor's intensity: the white-noise expectation over the star area of the extractor's
    #   S/N (the 3 sigma ellipse), times the measured factor
    star_px_area = np.pi*(3*fwhm_arr/2.355)**2
    with np.errstate(invalid='ignore', divide='ignore'):
        snr_arr = intens_arr/(noise_factor*sky_std_arr*np.sqrt(star_px_area))

    return snr_arr
