"""
Tests of the meteor detection (Detection): the gamma white point at the bit depth of the image data, and a
bright fireball found in pieces reported as one detection.

With a gamma other than 1, the detection linearizes the images with a white point of 2**bit_depth - 1. FF
files from live capture are always 8-bit, so the white point has to follow the data: an 8-bit FF file must
give the same weights, intensities and backgrounds whatever bit depth is configured. The tests use small
synthetic FF files.
"""

import os
from types import SimpleNamespace

import numpy as np

import RMS.ConfigReader as cr
import RMS.Detection as Detection
from RMS.Formats import FFfile
from RMS.Formats.FFStruct import FFStruct
from RMS.Formats.FrameInterface import detectInputType
from RMS.Routines.Image import FlatStruct


# Size of the synthetic FF files
FF_HEIGHT = 240
FF_WIDTH = 320


def writeMeteorFF(dir_path, seed=1, peak=150.0):
    """ Write an 8-bit FF file with one meteor moving across the image between frames 100 and 140.

    Arguments:
        dir_path: [str] Directory to write the FF file into.

    Keyword arguments:
        seed: [int] Seed of the random numbers. 1 by default.
        peak: [float] Brightness of the meteor above the background at its head, in ADU. 150.0 by
            default, which keeps the meteor below the saturation level of an 8-bit FF file; a larger
            value saturates the pixels the meteor passes over.

    Return:
        [str] Name of the FF file.
    """

    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:FF_HEIGHT, 0:FF_WIDTH]

    # The background: average, standard deviation, maximum above the average and frames of the maxima
    avepixel = np.full((FF_HEIGHT, FF_WIDTH), 30.0) + rng.normal(0, 1, (FF_HEIGHT, FF_WIDTH))
    stdpixel = np.full((FF_HEIGHT, FF_WIDTH), 3.0)
    maxpixel = avepixel + 2*np.abs(rng.normal(0, 3, (FF_HEIGHT, FF_WIDTH)))
    maxframe = rng.integers(0, 256, (FF_HEIGHT, FF_WIDTH)).astype(np.float64)

    # Move a Gaussian meteor along a line, keeping the maximum of every pixel and its frame
    x_beg, y_beg, x_end, y_end = 60.0, 60.0, 260.0, 180.0
    frame_beg, frame_end = 100, 140
    for frame in range(frame_beg, frame_end + 1):
        t = (frame - frame_beg)/(frame_end - frame_beg)
        x_cent = x_beg + t*(x_end - x_beg)
        y_cent = y_beg + t*(y_end - y_beg)
        level = avepixel + peak*np.exp(-((xx - x_cent)**2 + (yy - y_cent)**2)/(2*1.2**2))

        brighter = level > maxpixel
        maxpixel[brighter] = level[brighter]
        maxframe[brighter] = frame

    # Pack the images into an 8-bit FF file
    ff = FFStruct()
    ff.nrows, ff.ncols = FF_HEIGHT, FF_WIDTH
    ff.nbits, ff.nframes, ff.first, ff.camno, ff.fps = 8, 256, 256, 'XX0001', 25.0
    ff.starttime = '2026-11-23T00:00:00.000000'
    ff.array = np.zeros((4, FF_HEIGHT, FF_WIDTH), np.uint8)
    for i, img in enumerate((maxpixel, maxframe, avepixel, stdpixel)):
        ff.array[i] = np.clip(np.round(img), 0, 255)

    ff_name = 'FF_XX0001_20261123_000000_000_0000256.fits'
    FFfile.write(ff, dir_path, ff_name, fmt='fits')

    return ff_name


def test_gamma_white_point_uses_data_bit_depth(monkeypatch):
    """ An 8-bit FF file with config.bit_depth = 12 is gamma corrected with the 8-bit white point. """

    # The thresholding is memoized on the FF object and is not under test here
    monkeypatch.setattr(Detection, 'thresholdFF', lambda ff, k1, j1: None)

    # A random 8-bit FF file
    rng = np.random.default_rng(0)
    maxpixel = rng.integers(50, 255, (16, 16)).astype(np.uint8)
    avepixel = rng.integers(10, 50, (16, 16)).astype(np.uint8)
    stdpixel = rng.integers(1, 10, (16, 16)).astype(np.uint8)
    ff = SimpleNamespace(maxpixel=maxpixel, avepixel=avepixel, stdpixel=stdpixel,
                         maxframe=np.zeros_like(maxpixel), nrows=16, ncols=16)
    img_handle = SimpleNamespace(ff=ff)

    # Prepare the FF file with both configured bit depths
    results = []
    for bit_depth in (8, 12):
        config = SimpleNamespace(k1_det=1.5, j1_det=9, j1=5, gamma=0.8, bit_depth=bit_depth,
                                 min_patch_intensity_multiplier=2.0, detection_binning_method='avg',
                                 detection_binning_factor=1)
        results.append(Detection.thresholdAndCorrectGammaFF(img_handle, config, None))

    # The gamma corrected image, weights and patch intensity don't depend on the configured bit depth
    assert np.allclose(results[0][1], results[1][1])
    assert np.allclose(results[0][2], results[1][2])
    assert np.isclose(results[0][3], results[1][3])


def test_detected_meteor_does_not_depend_on_config_bit_depth(tmp_path):
    """ With gamma 0.45, a meteor on an 8-bit FF file is detected with the same centroids, intensities,
        backgrounds and SNRs whether config.bit_depth is 8 or 12. """

    # An 8-bit FF file with a meteor
    ff_name = writeMeteorFF(str(tmp_path))

    # Detect the meteor with both configured bit depths
    detections = []
    for bit_depth in (8, 12):

        # The default config for the size of the FF file, with a gamma other than 1
        config = cr.Config()
        config.width, config.height = FF_WIDTH, FF_HEIGHT
        config.gamma = 0.45
        config.bit_depth = bit_depth

        # Load the FF file for the detection and detect the meteor
        img_handle = detectInputType(os.path.join(str(tmp_path), ff_name), config, skip_ff_dir=True,
                                     detection=True)
        detections.append(Detection.detectMeteors(img_handle, config))

    # One meteor, with the same centroids (frame, X, Y, intensity, background, SNR, saturated pixels)
    assert len(detections[0]) == 1
    assert len(detections[1]) == 1
    centroids_8 = np.array(detections[0][0][2])
    centroids_12 = np.array(detections[1][0][2])
    assert len(centroids_8) > 20
    assert centroids_12.shape == centroids_8.shape
    assert np.allclose(centroids_12, centroids_8)


def test_saturated_count_uses_maxpixel_as_recorded(tmp_path):
    """ The saturated pixel count of a centroid is taken from the maxpixel of the FF file as recorded,
        before the dark and the flat are applied to it, and not from the thresholded image which only
        holds 0 and 1. A meteor that saturates pixels is reported with a count above 0 and one that does
        not with 0, and a dark that brings the recorded maximum below the saturation level does not
        zero the count of the meteor that did saturate. """

    def saturatedCounts(name, peak, dark=None, flat_struct=None):
        """ Detect a meteor in a synthetic FF file and return the saturated pixel counts of its
            centroids.

        Arguments:
            name: [str] Name of the subdirectory of tmp_path to write the FF file into.
            peak: [float] Brightness of the meteor above the background, passed to writeMeteorFF.

        Keyword arguments:
            dark: [ndarray] Dark frame given to the detection. None by default.
            flat_struct: [FlatStruct] Flat field given to the detection. None by default.

        Return:
            [ndarray] The saturated pixel count of every centroid of the detected meteor.
        """

        # Write the FF file into its own directory
        dir_path = str(tmp_path / name)
        os.makedirs(dir_path)
        ff_name = writeMeteorFF(dir_path, peak=peak)

        # The default config for the size of the FF file
        config = cr.Config()
        config.width, config.height = FF_WIDTH, FF_HEIGHT

        # Load the FF file, detect the meteor and take the saturated pixel column (the last one) of the
        #   centroids
        img_handle = detectInputType(os.path.join(dir_path, ff_name), config, skip_ff_dir=True,
                                     detection=True)
        detections = Detection.detectMeteors(img_handle, config, flat_struct=flat_struct, dark=dark)

        assert len(detections) == 1
        counts = np.array(detections[0][2])[:, 6]
        assert len(counts) > 0

        return counts

    # A meteor that saturates pixels of the 8-bit FF file is reported with a saturated count above 0
    assert np.all(saturatedCounts('saturating', 230.0) > 0)

    # A meteor that does not saturate is reported with a saturated count of 0
    assert np.all(saturatedCounts('not_saturating', 150.0) == 0)

    # A dark that subtracts 10 ADU from every pixel brings the recorded maximum of 255 to 245, below
    #   the saturation level of 250, but the count of the saturating meteor stays above 0
    dark = np.full((FF_HEIGHT, FF_WIDTH), 10, np.uint8)
    assert np.all(saturatedCounts('dark', 230.0, dark=dark) > 0)

    # A flat field does not change the count of the saturating meteor
    flat_struct = FlatStruct(np.full((FF_HEIGHT, FF_WIDTH), 200.0))
    assert np.all(saturatedCounts('flat', 230.0, flat_struct=flat_struct) > 0)


def writeFireballFF(dir_path, height=720, width=1280, seed=1):
    """ Write an 8-bit FF file with a bright fireball with a wide halo, saturating, between frames 60 and 120.
        The halo makes several lines, so the detection finds the fireball in pieces.

    Arguments:
        dir_path: [str] Directory to write the FF file into.

    Keyword arguments:
        height: [int] Height of the image. 720 by default.
        width: [int] Width of the image. 1280 by default.
        seed: [int] Seed of the random numbers. 1 by default.

    Return:
        [str] Name of the FF file.
    """

    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width]

    avepixel = np.full((height, width), 30.0) + rng.normal(0, 1, (height, width))
    stdpixel = np.full((height, width), 3.0)
    maxpixel = avepixel + 2*np.abs(rng.normal(0, 3, (height, width)))
    maxframe = rng.integers(0, 256, (height, width)).astype(np.float64)

    x_beg, y_beg, x_end, y_end = 200.0, 150.0, 1000.0, 550.0
    frame_beg, frame_end = 60, 120
    for frame in range(frame_beg, frame_end + 1):
        t = (frame - frame_beg)/(frame_end - frame_beg)
        x_cent = x_beg + t*(x_end - x_beg)
        y_cent = y_beg + t*(y_end - y_beg)
        level = avepixel + 600.0*np.exp(-((xx - x_cent)**2 + (yy - y_cent)**2)/(2*8.0**2))

        brighter = level > maxpixel
        maxpixel[brighter] = level[brighter]
        maxframe[brighter] = frame

    ff = FFStruct()
    ff.nrows, ff.ncols = height, width
    ff.nbits, ff.nframes, ff.first, ff.camno, ff.fps = 8, 256, 256, 'XX0001', 25.0
    ff.starttime = '2026-11-23T00:00:00.000000'
    ff.array = np.zeros((4, height, width), np.uint8)
    for i, img in enumerate((maxpixel, maxframe, avepixel, stdpixel)):
        ff.array[i] = np.clip(np.round(img), 0, 255)

    ff_name = 'FF_XX0001_20261123_000000_000_0000256.fits'
    FFfile.write(ff, dir_path, ff_name, fmt='fits')

    return ff_name


def test_fireball_found_in_pieces_is_one_detection(tmp_path):
    """ A fireball whose halo the detection finds as several lines is reported as one detection, with every
        frame once, and as several without the merging of detections. """

    ff_name = writeFireballFF(str(tmp_path))

    counts = {}
    for merge in (False, True):

        config = cr.Config()
        config.width, config.height = 1280, 720
        config.merge_detections = merge

        img_handle = detectInputType(os.path.join(str(tmp_path), ff_name), config, skip_ff_dir=True,
                                     detection=True)
        detections = Detection.detectMeteors(img_handle, config)
        counts[merge] = len(detections)

        if merge:
            centroids = np.array(detections[0][2])
            assert len(np.unique(centroids[:, 0])) == len(centroids)
            assert len(centroids) > 30

    assert counts[False] > 1
    assert counts[True] == 1


def writeWideMeteorFFandFR(dir_path, amplitude=200.0, sigma=3.0, speed=1.5, seed=1):
    """ Write an 8-bit FF file and its FR file with a meteor whose blob is wider than its motion in one frame,
        between frames 100 and 140. The FR file has a 64 px cutout of every frame from 96 to 144.

    Arguments:
        dir_path: [str] Directory to write the files into.

    Keyword arguments:
        amplitude: [float] Peak of the meteor above the background. 200 by default.
        sigma: [float] Width of the meteor (px). 3 by default.
        speed: [float] Speed of the meteor (px/frame). 1.5 by default.
        seed: [int] Seed of the random numbers. 1 by default.

    Return:
        (ff_name, truth): [tuple] Name of the FF file, and {frame: (x, y, light of the meteor)} of the frames
            with the meteor.
    """

    from RMS.Formats import FRbin

    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:FF_HEIGHT, 0:FF_WIDTH]

    avepixel = np.full((FF_HEIGHT, FF_WIDTH), 30.0)
    stdpixel = np.full((FF_HEIGHT, FF_WIDTH), 3.0)
    maxpixel = np.zeros((FF_HEIGHT, FF_WIDTH))
    maxframe = np.zeros((FF_HEIGHT, FF_WIDTH))

    frame_beg, frame_end = 100, 140
    x_beg, y_beg = 60.0, 60.0
    vx, vy = 0.857*speed, 0.514*speed
    size = 64

    fr = FRbin.fr_struct()
    fr.lines = 1
    fr.t, fr.yc, fr.xc, fr.size, fr.frames = [[]], [[]], [[]], [[]], [[]]
    truth = {}

    for frame in range(256):

        img = avepixel + rng.normal(0, 3, (FF_HEIGHT, FF_WIDTH))
        frame_track = min(max(frame, frame_beg), frame_end)
        x_cent = x_beg + vx*(frame_track - frame_beg)
        y_cent = y_beg + vy*(frame_track - frame_beg)

        if frame_beg <= frame <= frame_end:
            meteor = amplitude*np.exp(-((xx - x_cent)**2 + (yy - y_cent)**2)/(2*sigma**2))
            truth[frame] = (x_cent, y_cent, np.sum(np.clip(img + meteor, 0, 255) - np.clip(img, 0, 255)))
            img = img + meteor

        img = np.clip(np.round(img), 0, 255)

        # The maximum of every pixel and its frame
        brighter = img > maxpixel
        maxpixel[brighter] = img[brighter]
        maxframe[brighter] = frame

        # The cutout of the FR file, around the meteor
        if frame_beg - 4 <= frame <= frame_end + 4:
            xc, yc = int(x_cent), int(y_cent)
            fr.t[0].append(frame)
            fr.yc[0].append(yc)
            fr.xc[0].append(xc)
            fr.size[0].append(size)
            fr.frames[0].append(img[yc - size//2:yc + size//2, xc - size//2:xc + size//2].astype(np.uint8))

    fr.frameNum = [len(fr.t[0])]

    ff = FFStruct()
    ff.nrows, ff.ncols = FF_HEIGHT, FF_WIDTH
    ff.nbits, ff.nframes, ff.first, ff.camno, ff.fps = 8, 256, 256, 'XX0001', 25.0
    ff.starttime = '2026-11-23T00:00:00.000000'
    ff.array = np.zeros((4, FF_HEIGHT, FF_WIDTH), np.uint8)
    for i, img in enumerate((maxpixel, maxframe, avepixel, stdpixel)):
        ff.array[i] = np.clip(np.round(img), 0, 255)

    ff_name = 'FF_XX0001_20261123_000000_000_0000256.fits'
    FFfile.write(ff, dir_path, ff_name, fmt='fits')
    FRbin.write(fr, dir_path, 'FR_XX0001_20261123_000000_000_0000256.bin')

    return ff_name, truth


def test_photometry_from_FR_file_keeps_light_the_FF_file_loses(tmp_path):
    """ A meteor wider than its motion in one frame: from the FF file most of its light is lost (a pixel lit
        in several frames counts in one of them only), from the FR file nearly all of it is measured, and the
        centroids stay on the meteor. """

    ff_name, truth = writeWideMeteorFFandFR(str(tmp_path))

    results = {}
    for fr_photometry in (False, True):

        config = cr.Config()
        config.width, config.height = FF_WIDTH, FF_HEIGHT
        config.gamma = 1.0
        config.fr_photometry = fr_photometry

        img_handle = detectInputType(os.path.join(str(tmp_path), ff_name), config, skip_ff_dir=True,
                                     detection=True)
        detections = Detection.detectMeteors(img_handle, config)
        assert len(detections) == 1

        # Measured over true light, and the distance from the true position, in the frames of the meteor
        centroids = np.array(detections[0][2])
        ratios, errors = [], []
        for frame, x, y, intensity in centroids[:, :4]:
            frame = int(round(frame))
            if frame in truth:
                x_true, y_true, light = truth[frame]
                ratios.append(intensity/light)
                errors.append(np.hypot(x - x_true, y - y_true))

        assert len(ratios) > 30
        results[fr_photometry] = (np.median(ratios), np.median(errors))

    assert results[False][0] < 0.5
    assert results[True][0] > 0.8
    assert results[True][1] < 0.3


def writeTracksFF(dir_path, tracks, seed=1):
    """ Write an 8-bit FF file with objects moving along straight tracks, lit in the given frames.

    Arguments:
        dir_path: [str] Directory to write the FF file into.
        tracks: [list] (x_beg, y_beg, x_end, y_end, frame_beg, frame_end, lit) of every object, lit a function
            of the frame telling whether the object is seen in it.

    Keyword arguments:
        seed: [int] Seed of the random numbers. 1 by default.

    Return:
        [str] Name of the FF file.
    """

    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:FF_HEIGHT, 0:FF_WIDTH]

    avepixel = np.full((FF_HEIGHT, FF_WIDTH), 30.0) + rng.normal(0, 1, (FF_HEIGHT, FF_WIDTH))
    stdpixel = np.full((FF_HEIGHT, FF_WIDTH), 3.0)
    maxpixel = avepixel + 2*np.abs(rng.normal(0, 3, (FF_HEIGHT, FF_WIDTH)))
    maxframe = rng.integers(0, 256, (FF_HEIGHT, FF_WIDTH)).astype(np.float64)

    for x_beg, y_beg, x_end, y_end, frame_beg, frame_end, lit in tracks:
        for frame in range(frame_beg, frame_end + 1):
            if not lit(frame):
                continue

            t = (frame - frame_beg)/(frame_end - frame_beg)
            x_cent = x_beg + t*(x_end - x_beg)
            y_cent = y_beg + t*(y_end - y_beg)
            level = avepixel + 150.0*np.exp(-((xx - x_cent)**2 + (yy - y_cent)**2)/(2*1.2**2))

            brighter = level > maxpixel
            maxpixel[brighter] = level[brighter]
            maxframe[brighter] = frame

    ff = FFStruct()
    ff.nrows, ff.ncols = FF_HEIGHT, FF_WIDTH
    ff.nbits, ff.nframes, ff.first, ff.camno, ff.fps = 8, 256, 256, 'XX0001', 25.0
    ff.starttime = '2026-11-23T00:00:00.000000'
    ff.array = np.zeros((4, FF_HEIGHT, FF_WIDTH), np.uint8)
    for i, img in enumerate((maxpixel, maxframe, avepixel, stdpixel)):
        ff.array[i] = np.clip(np.round(img), 0, 255)

    ff_name = 'FF_XX0001_20261123_000000_000_0000256.fits'
    FFfile.write(ff, dir_path, ff_name, fmt='fits')

    return ff_name


def detectTracks(dir_path, tracks, merge=True):
    """ Detect the objects of writeTracksFF() with the default config. Return the centroids of every detection. """

    ff_name = writeTracksFF(dir_path, tracks)

    config = cr.Config()
    config.width, config.height = FF_WIDTH, FF_HEIGHT
    config.merge_detections = merge

    img_handle = detectInputType(os.path.join(dir_path, ff_name), config, skip_ff_dir=True, detection=True)

    return [np.array(centroids) for _, _, centroids in Detection.detectMeteors(img_handle, config)]


def test_object_seen_again_after_a_gap_is_kept(tmp_path):
    """ An object unseen for 12 frames (a blinking light) was detected until the gap only: one line was
        found through both parts, and only one chain of centroids was kept. Both parts are detected, and
        merged into one detection. """

    blinking = [(40, 40, 280, 200, 60, 132, lambda frame: not (90 < frame <= 102))]

    pieces = detectTracks(str(tmp_path), blinking, merge=False)
    assert len(pieces) == 2
    assert pieces[1][0, 0] > 100

    merged = detectTracks(str(tmp_path), blinking)
    assert len(merged) == 1
    assert merged[0][0, 0] < 65
    assert merged[0][-1, 0] > 125


def test_two_meteors_one_after_another_on_one_line(tmp_path):
    """ The second of two meteors on one line, at different speeds, was lost; both are detected and kept
        apart. """

    always = lambda frame: True
    meteors = [(30, 30, 130, 90, 50, 80, always), (170, 114, 290, 186, 100, 120, always)]

    detections = detectTracks(str(tmp_path), meteors)
    assert len(detections) == 2
    assert detections[0][-1, 0] <= 81
    assert detections[1][0, 0] >= 99
