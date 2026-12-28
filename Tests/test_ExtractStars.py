"""
Tests of the star extraction at the bit depth of the image data (ExtractStars, Image.effectiveBitDepth), of
the border and of the user mask, and of the table of stars printed by the ExtractStars command line.

The intensity threshold, the too-bright cutoff and the saturation level of the star extraction are given for
8-bit data and scaled to the bit depth. The configured bit depth describes the camera, but FF files from live
capture are always 8-bit, so the scaling has to follow the data: 8-bit images must give the same stars
whatever bit depth is configured. The tests use synthetic star fields of Gaussian stars on a flat background
with noise.
"""

import datetime
from types import SimpleNamespace

import numpy as np
import scipy.ndimage as ndimage
import scipy.optimize as opt

import RMS.ExtractStars as ExtractStars
from RMS.Math import fitTwoDGaussians, twoDGaussian
from RMS.Routines import Image, MaskImage


def starField(n_stars=40, height=200, width=300, scale=1, dtype=np.uint8, seed=3):
    """ A synthetic star field and the true star positions.

    Keyword arguments:
        n_stars: [int] Number of stars. 40 by default.
        height: [int] Image height in pixels. 200 by default.
        width: [int] Image width in pixels. 300 by default.
        scale: [float] Factor which scales the 8-bit levels to the bit depth of the image. 1 by default.
        dtype: [data-type] Data type of the image. np.uint8 by default.
        seed: [int] Seed of the random numbers. 3 by default.

    Return:
        (img, stars):
            - img: [ndarray] The image.
            - stars: [list] (y, x, amplitude) of every star, the amplitude in 8-bit units.
    """

    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width]

    # Place Gaussian stars on a flat background (8-bit levels)
    stars = [(rng.uniform(20, height - 20), rng.uniform(20, width - 20), rng.uniform(40, 200))
             for _ in range(n_stars)]
    img = np.zeros((height, width)) + 30.0
    for y, x, amp in stars:
        img += amp*np.exp(-((yy - y)**2 + (xx - x)**2)/(2*1.3**2))

    # Add noise, scale to the bit depth of the image and quantize
    img = scale*(img + rng.normal(0, 2, (height, width)))
    img = np.clip(img, 0, np.iinfo(dtype).max).astype(dtype)

    return img, stars


def starFieldAt(positions, height=200, width=300, amplitude=150, sigma=1.3):
    """ A noiseless star field of Gaussian stars at the given positions on a flat background.

    Arguments:
        positions: [list] (y, x) position of every star in pixels.

    Keyword arguments:
        height: [int] Image height in pixels. 200 by default.
        width: [int] Image width in pixels. 300 by default.
        amplitude: [float] Amplitude of every star in 8-bit units. 150 by default.
        sigma: [float] Sigma of the Gaussian profile of a star. 1.3 by default.

    Return:
        [ndarray] The image.
    """

    yy, xx = np.mgrid[0:height, 0:width]

    # Place Gaussian stars on a flat background
    img = np.zeros((height, width)) + 30.0
    for y, x in positions:
        img += amplitude*np.exp(-((yy - y)**2 + (xx - x)**2)/(2*sigma**2))

    return np.clip(img, 0, np.iinfo(np.uint8).max).astype(np.uint8)


def starConfig(bit_depth):
    """ The star extraction settings of the default config, with the given bit depth.

    Arguments:
        bit_depth: [int] Configured bit depth.

    Return:
        [SimpleNamespace] The config.
    """

    return SimpleNamespace(
        max_global_intensity=150, border=10, neighborhood_size=10, intensity_threshold=18,
        segment_radius=4, roundness_threshold=0.5, max_feature_ratio=0.8, bit_depth=bit_depth,
        gamma=1.0, max_stars=1000, stationID='XX0001'
    )


def fakeFFRead(monkeypatch, img):
    """ Make FFfile.read return an FF file whose average pixel image is the given image.

    Arguments:
        monkeypatch: [MonkeyPatch] The pytest monkeypatch fixture.
        img: [ndarray] The average pixel image.
    """

    monkeypatch.setattr(ExtractStars.FFfile, 'read',
                        lambda ff_dir, ff_name: SimpleNamespace(avepixel=img.copy()))


def test_effective_bit_depth_caps_integer_images():
    """ The bit depth is capped at the size of an integer data type, never raised, and kept for
        floating-point images. """

    # 8-bit data with a larger configured bit depth
    assert Image.effectiveBitDepth(np.zeros(2, dtype=np.uint8), 12) == 8
    assert Image.effectiveBitDepth(np.zeros(2, dtype=np.uint8), 8) == 8

    # 16-bit containers keep the configured bit depth, also when it is lower
    assert Image.effectiveBitDepth(np.zeros(2, dtype=np.uint16), 12) == 12
    assert Image.effectiveBitDepth(np.zeros(2, dtype=np.uint16), 16) == 16
    assert Image.effectiveBitDepth(np.zeros(2, dtype=np.uint16), 8) == 8

    # Floating-point images don't tell the bit depth
    assert Image.effectiveBitDepth(np.zeros(2, dtype=np.float32), 12) == 12


def test_extract_stars_ignores_config_bit_depth_above_data_depth():
    """ 8-bit data with a larger configured bit depth gives the same stars as with bit_depth = 8. """

    img, _ = starField()
    img_median = np.median(img)

    # The reference extraction at the bit depth of the data
    ref = ExtractStars.extractStars(img, img_median=img_median, bit_depth=8)
    assert len(ref[0]) > 20

    # Larger configured bit depths must not change the stars
    for bit_depth in (10, 12, 16):
        res = ExtractStars.extractStars(img, img_median=img_median, bit_depth=bit_depth)
        assert len(res[0]) == len(ref[0])
        assert np.allclose(res[0], ref[0])
        assert np.allclose(res[1], ref[1])
        assert np.allclose(res[3], ref[3])


def test_extract_stars_border_does_not_add_a_candidate():
    """ The border mask removes the candidates in the border and does not mark the whole masked border as
        one more candidate. """

    # Two stars in the middle of the image and one close to the left border
    img = starFieldAt([(60, 60), (140, 220), (30, 5)])
    extra_info = {}

    ExtractStars.extractStars(img, img_median=np.median(img), border=10, extra_info=extra_info)

    # Only the two stars in the middle of the image are candidates
    assert extra_info['num_candidates'] == 2


def test_extract_stars_mask_does_not_add_a_candidate():
    """ The user mask removes the stars under it and does not mark the whole masked region as one more
        candidate. """

    # Two stars, and a mask which keeps only the first of them
    img = starFieldAt([(60, 60), (140, 220)])
    mask_img = np.zeros(img.shape, dtype=np.uint8)
    mask_img[50:70, 50:70] = 255
    extra_info = {}

    ExtractStars.extractStars(img, img_median=np.median(img), border=10,
                              mask=MaskImage.MaskStructure(mask_img), extra_info=extra_info)

    # Only the star in the kept part of the mask is a candidate
    assert extra_info['num_candidates'] == 1


def test_extract_stars_ignores_mask_of_another_size():
    """ A mask which does not have the size of the image is ignored and does not raise an error. """

    # Two stars, and a mask of another size
    img = starFieldAt([(60, 60), (140, 220)])
    extra_info = {}

    ExtractStars.extractStars(img, img_median=np.median(img), border=10,
                              mask=MaskImage.MaskStructure(np.full((100, 100), 255, dtype=np.uint8)),
                              extra_info=extra_info)

    # Both stars are candidates
    assert extra_info['num_candidates'] == 2


def test_extract_stars_with_too_many_candidates():
    """ An image with more candidates than the limit is not skipped: stars from the whole image are extracted,
        although a noisy bright corner has most of the candidates. """

    img, stars = starField(n_stars=60, height=400, width=600)

    # The glare of the Moon in a corner: a steep gradient and strong noise
    rng = np.random.default_rng(1)
    yy, xx = np.mgrid[0:400, 0:600]
    glare = np.exp(-(yy**2 + xx**2)/(2*70.0**2))
    img = np.clip(img + 150*glare + 40*glare*rng.normal(0, 1, img.shape), 0, 255).astype(np.float32)

    extra_info = {}
    limit = 80
    status = ExtractStars.extractStars(img, max_star_candidates=limit, extra_info=extra_info)
    assert extra_info['num_candidates'] > limit
    assert status is not False
    assert len(status[0]) <= limit

    # Nearly all stars outside the glare are found, on every side of the image
    found = [(y, x) for y, x, _ in stars if np.hypot(y, x) > 250]
    found_all = len(found)
    found = [(y, x) for y, x in found
             if np.min(np.hypot(np.array(status[0]) - x, np.array(status[1]) - y)) < 1.5]
    assert len(found) > 0.85*found_all
    assert len(set((y > 200, x > 300) for y, x in found)) == 4


def test_select_star_candidates_as_a_plain_search(monkeypatch):
    """ The selected candidates are those which a plain search over the pixels of every candidate gives, and the
        whole image is not sorted for them, which takes seconds on a Raspberry Pi. """

    def _sortsTheImage(*args, **kwargs):
        raise AssertionError("The functions of scipy for labeled images sort the whole image")

    monkeypatch.setattr(ExtractStars.ndimage, 'maximum', _sortsTheImage)
    monkeypatch.setattr(ExtractStars.ndimage, 'maximum_position', _sortsTheImage)

    # Noise with candidates of one to four pixels
    rng = np.random.RandomState(4)
    img = rng.uniform(0, 100, (180, 320))
    img_min = np.zeros_like(img)
    corners = np.zeros(img.shape, dtype=bool)
    corners[2:-2:6, 2:-2:6] = rng.uniform(size=corners[2:-2:6, 2:-2:6].shape) < 0.5
    maxima = corners | (np.roll(corners, 1, axis=0) & (rng.uniform(size=img.shape) < 0.5))
    labeled, num_objects = ExtractStars.ndimage.label(maxima)

    # The limit gives 5 x 5 tiles and 4 candidates in each of them
    limit = 100
    selected = ExtractStars.selectStarCandidates(img, img_min, labeled, num_objects, limit, 10)

    # The brightest pixel of every candidate and its tile (the background is zero)
    peaks = []
    for label in range(1, num_objects + 1):
        value, y, x = max((img[y, x], y, x) for y, x in np.argwhere(labeled == label))
        peaks.append((value, label, (y*5//img.shape[0], x*5//img.shape[1])))
    peaks.sort(reverse=True)

    # The best four of every tile, and then the best of the rest
    first, rest, taken = [], [], {}
    for _, label, tile in peaks:
        taken[tile] = taken.get(tile, 0) + 1
        (first if (taken[tile] <= 4) else rest).append(label)

    assert num_objects > 2*limit
    assert selected.tolist() == sorted((first + rest)[:limit])


def test_extract_stars_limit_does_not_change_other_images():
    """ The extraction does not depend on the limit as long as there are not more candidates. """

    img, _ = starField()
    extra_info = {}
    reference = ExtractStars.extractStars(img.astype(np.float32), max_star_candidates=1000, extra_info=extra_info)
    status = ExtractStars.extractStars(img.astype(np.float32), max_star_candidates=extra_info['num_candidates'])

    for ref_values, values in zip(reference, status):
        assert np.array_equal(ref_values, values)


def test_extract_stars_on_an_overcast_image_with_too_many_candidates():
    """ The noise of an overcast image has many maxima, but no stars are extracted from it. """

    # Clouds with some noise, as on the average of the frames
    rng = np.random.default_rng(3)
    yy, xx = np.mgrid[0:400, 0:600]
    img = 70 + 10*np.sin(xx/90.0)*np.cos(yy/70.0) + ndimage.gaussian_filter(rng.normal(0, 5, (400, 600)), 0.7)
    img = np.round(img).astype(np.uint8)

    # All maxima are fitted, and dozens of them look like stars
    extra_info = {}
    status = ExtractStars.extractStars(img, intensity_threshold=4, max_star_candidates=100000,
                                       extra_info=extra_info)
    assert len(status[0]) > 20

    # Above the limit these false stars are removed
    status = ExtractStars.extractStars(img, intensity_threshold=4,
                                       max_star_candidates=extra_info['num_candidates'] - 1)
    assert len(status[0]) == 0


def test_extract_stars_next_to_bright_clouds():
    """ Faint stars in a clear part of the sky are found although clouds raise the median of the image far above
        the level of the sky next to the stars. """

    # Bright clouds on two thirds of the image, and stars only on the dark rest
    rng = np.random.default_rng(4)
    positions = [(y, x) for y in range(30, 380, 40) for x in range(430, 580, 40)]
    yy, xx = np.mgrid[0:400, 0:600]
    img = 40 + 50/(1 + np.exp((xx - 390)/4.0)) + rng.normal(0, 0.5, (400, 600))
    for y, x in positions:
        img += 16*np.exp(-((yy - y)**2 + (xx - x)**2)/(2*1.1**2))
    img = np.round(img).astype(np.uint8)
    assert np.median(img) > 80

    status = ExtractStars.extractStars(img, intensity_threshold=8)

    # All stars are found at the right places
    distances = [np.min(np.hypot(np.array(status[0]) - x, np.array(status[1]) - y)) for y, x in positions]
    assert np.max(distances) < 0.3


def test_extract_very_bright_stars():
    """ Stars which saturate more than half of the fitted segment are extracted, at the right place. """

    # The brighter of the two stars saturates 37 of the 64 pixels
    rng = np.random.default_rng(6)
    yy, xx = np.mgrid[0:200, 0:300]
    img = 30 + rng.normal(0, 0.7, (200, 300))
    stars = [(80.3, 100.4, 1600, 1.7), (120.2, 200.1, 500, 1.5)]
    for y, x, amplitude, sigma in stars:
        img += amplitude*np.exp(-((yy - y)**2 + (xx - x)**2)/(2*sigma**2))
    img = np.clip(np.round(img), 0, 255).astype(np.uint8)
    assert np.count_nonzero(img[76:84, 96:104] == 255) > 32

    status = ExtractStars.extractStars(img, intensity_threshold=18)

    assert len(status[0]) == 2
    for y, x, _, _ in stars:
        i = np.argmin(np.hypot(np.array(status[0]) - x, np.array(status[1]) - y))
        assert np.hypot(status[0][i] - x, status[1][i] - y) < 0.2

        # The background is the one of the sky
        assert abs(status[5][i] - 30) < 5


def test_fit_gaussians_as_scipy():
    """ The fit of many Gaussians at once gives the same Gaussians as fitting them one by one with scipy. """

    # Round and elongated stars at various angles with some noise, the brightest ones are saturated
    rng = np.random.default_rng(5)
    y_ind, x_ind = np.indices((8, 8))
    saturation = 255*np.ones((8, 8))
    segments = []
    for i in range(60):
        params = (rng.uniform(15, 400), 4 + rng.uniform(-0.7, 0.7), 4 + rng.uniform(-0.7, 0.7),
                  rng.uniform(0.8, 1.6), rng.uniform(0.8, 1.6), rng.uniform(-np.pi, np.pi), 40)
        segments.append(twoDGaussian((y_ind, x_ind, saturation), *params).reshape(8, 8)
                        + rng.normal(0, 0.5, (8, 8)))
    segments = np.minimum(segments, 255)

    offset_init = np.median(segments, axis=(1, 2))
    amplitude_init = np.max(segments, axis=(1, 2)) - offset_init
    init_params = np.array([[amplitude_init[i], 4, 4, 1, offset_init[i]] for i in range(len(segments))])
    fit_params, converged = fitTwoDGaussians(segments, init_params, 255)
    assert np.all(converged)

    for segment, params, init in zip(segments, fit_params, init_params):

        popt, _ = opt.curve_fit(twoDGaussian, (y_ind, x_ind, saturation), segment.ravel(),
                                p0=(init[0], 4, 4, 1, 1, 0, init[4]), maxfev=1000)

        # The same Gaussian, whatever sigma is called sigma Y
        assert np.allclose(twoDGaussian((y_ind, x_ind, saturation), *params),
                           twoDGaussian((y_ind, x_ind, saturation), *popt), atol=0.02)
        assert np.allclose(params[1:3], popt[1:3], atol=0.001)
        assert np.allclose(sorted(params[3:5]), sorted(np.abs(popt[3:5])), atol=0.001)

        # Sigma Y is the one along the axis which is closer to the Y axis of the image
        assert abs(params[5]) <= np.pi/4 + 1e-9


def test_fit_gaussians_rejects_what_is_not_a_star():
    """ Segments with invalid pixels or with a dark spot are not fitted, and they don't disturb the others. """

    y_ind, x_ind = np.indices((8, 8))
    star = 40 + 50*np.exp(-((y_ind - 4)**2 + (x_ind - 4)**2)/(2*1.2**2))
    invalid = star.copy()
    invalid[2, 3] = np.nan
    segments = np.array([star, invalid, 80 - star, star])

    params, converged = fitTwoDGaussians(segments, [[50, 4, 4, 1, 40]]*4, 255)

    assert list(converged) == [True, False, False, True]
    assert np.allclose(params[[0, 3], :5], [50, 4, 4, 1.2, 1.2], atol=1e-3)


def test_extract_stars_ff_uses_data_bit_depth(monkeypatch):
    """ extractStarsFF on an 8-bit FF file with config.bit_depth = 12 finds the same stars as with 8. """

    # An 8-bit FF file with the star field
    img, _ = starField()
    fakeFFRead(monkeypatch, img)

    # Extract the stars with both configured bit depths
    results = []
    for bit_depth in (8, 12):
        results.append(ExtractStars.extractStarsFF('.', 'FF_test.fits', config=starConfig(bit_depth)))

    # The same stars at the same positions
    assert len(results[0][1]) > 20
    assert len(results[1][1]) == len(results[0][1])
    assert np.allclose(results[1][1], results[0][1])
    assert np.allclose(results[1][2], results[0][2])


def test_extract_stars_ff_skips_bright_8bit_image(monkeypatch):
    """ The too-bright cutoff is applied at the bit depth of the data: an 8-bit FF file brighter than
        max_global_intensity is skipped also when config.bit_depth = 12. """

    # An 8-bit image whose median (200) is above the cutoff (150)
    img, _ = starField()
    img = np.clip(img.astype(np.int32) + 170, 0, 255).astype(np.uint8)
    fakeFFRead(monkeypatch, img)

    # Record the calls of the star extraction
    calls = []

    def recordExtraction(*args, **kwargs):
        """ Record the call and report a failed extraction. """

        calls.append(kwargs)

        return False

    monkeypatch.setattr(ExtractStars, 'extractStars', recordExtraction)

    # The image is skipped before the extraction with both configured bit depths
    for bit_depth in (8, 12):
        ExtractStars.extractStarsFF('.', 'FF_test.fits', config=starConfig(bit_depth))

    assert calls == []


def test_extract_stars_img_handle_uses_data_bit_depth():
    """ extractStarsImgHandle on 8-bit frame chunks with config.bit_depth = 12 finds the same stars as with
        8. """

    # An 8-bit star field
    img, _ = starField()

    class ChunkHandle(object):
        """ An image handle with a single chunk whose average pixel image is the star field. """

        total_fr_chunks = 1
        chunk_frames = 256

        def setFrame(self, frame):
            """ Go to the given frame (there is only one chunk). """

        def loadChunk(self):
            """ Return the chunk, with the star field as its average pixel image. """

            return SimpleNamespace(avepixel=img.copy())

        def currentTime(self, dt_obj=False, beginning=False):
            """ Return the time of the beginning of the chunk. """

            return datetime.datetime(2026, 11, 23, 0, 0, 0)

        def nextChunk(self):
            """ Go to the next chunk (there is none). """

    # Extract the stars with both configured bit depths
    star_lists = []
    for bit_depth in (8, 12):
        star_lists.append(ExtractStars.extractStarsImgHandle(ChunkHandle(), config=starConfig(bit_depth)))

    # The same rows of the same chunk
    _, rows_8 = star_lists[0][0]
    _, rows_12 = star_lists[1][0]
    assert len(rows_8) > 20
    assert len(rows_12) == len(rows_8)
    assert np.allclose(np.array(rows_12), np.array(rows_8))


def test_extract_stars_auto_finds_stars_on_16bit_image():
    """ extractStarsAuto scales its 8-bit thresholds to the bit depth once: a 16-bit star field gives the
        stars. """

    # The star field at 16 bits, and the stars extracted from it
    img, stars = starField(scale=256, dtype=np.uint16)
    x_data, y_data = ExtractStars.extractStarsAuto(img, bit_depth=16)[:2]

    # Most of the true stars are found at their positions (blended pairs and stars near the border may
    #   be missed)
    found = 0
    for y, x, _ in stars:
        if len(x_data) and (np.min(np.hypot(np.array(x_data) - x, np.array(y_data) - y)) < 0.5):
            found += 1

    assert found >= 0.75*len(stars)


def test_extract_stars_auto_on_8bit_ff_with_larger_header_bit_depth():
    """ An 8-bit FF file whose header gives a larger bit depth (written with config.bit_depth = 12, which
        AstrometryNet hands to extractStarsAuto) gives the same stars as with bit_depth = 8. """

    # The stars of an 8-bit field with the bit depth of the data and with the one of the FF header
    img, _ = starField()
    ref = ExtractStars.extractStarsAuto(img, bit_depth=8)
    res = ExtractStars.extractStarsAuto(img, bit_depth=12)

    # The same stars at the same positions
    assert len(ref[0]) > 20
    assert len(res[0]) == len(ref[0])
    assert np.allclose(res[0], ref[0])
    assert np.allclose(res[1], ref[1])


def test_print_star_table_uses_calstars_column_order(capsys):
    """ The table of the command line prints the CALSTARS columns (Y X IntensSum Ampltd ...) under the right
        headers. """

    # Y = 10.5, X = 20.25, IntensSum = 500, Ampltd = 50, FWHM = 2.5, BgLvl = 30, SNR = 12.5, NSatPx = 0
    ExtractStars.printStarTable([(10.5, 20.25, 500.0, 50.0, 2.5, 30.0, 12.5, 0)])

    # The headers, and the values of the row under them
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines[0].split()[:4] == ['ROW', 'COL', 'amp', 'intens']
    assert lines[1].split()[:4] == ['10.50', '20.25', '50', '500']
