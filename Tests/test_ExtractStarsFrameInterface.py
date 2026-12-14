"""
Tests for star extraction on frame interface inputs (RMS.ExtractStars.extractStarsImgHandle) and for matching
meteors to the star extraction chunks during recalibration (RMS.Astrometry.ApplyRecalibrate.ftpMatchTimes).

A fake image handle with chunks of known content is used, so every chunk can be identified by its pixel
values.
"""

import datetime

import numpy as np
import pytest

import RMS.ConfigReader as cr
import RMS.ExtractStars as es
from RMS.DetectionTools import binImageCalibration
from RMS.Routines.Image import binImage
from RMS.Astrometry.ApplyRecalibrate import ftpMatchTimes
from RMS.Formats import FFfile


BEG_TIME = datetime.datetime(2025, 12, 25, 10, 0, 0)


class _FakeFF(object):
    def __init__(self, avepixel):
        self.avepixel = avepixel
        self.maxpixel = avepixel


class _FakeHandle(object):
    """ Image handle mimicking the video handles: chunks of chunk_frames frames. The left half of each chunk
        image is the given chunk level and the right half is one count brighter, so the median rounds down to
        the chunk level and masking the left half raises it by one.
    """

    input_type = 'video'

    def __init__(self, chunk_levels, chunk_frames=128, fps=100.0):

        self.chunk_levels = chunk_levels
        self.total_fr_chunks = len(chunk_levels)
        self.chunk_frames = chunk_frames
        self.fps = fps
        self.current_frame_chunk = 0
        self.current_frame = 0

        # Keep the loaded chunks, as a real handle caches them
        self.cache = {}
        self.loaded_chunks = []

    def setFrame(self, fr_num):
        self.current_frame = fr_num

    def nextChunk(self):
        self.current_frame_chunk = (self.current_frame_chunk + 1)%self.total_fr_chunks
        self.current_frame = self.current_frame_chunk*self.chunk_frames

    def loadChunk(self, first_frame=None, read_nframes=None):

        chunk = self.current_frame_chunk
        self.loaded_chunks.append(chunk)

        if chunk not in self.cache:
            self.cache[chunk] = _FakeFF(self.chunkImage(chunk))

        return self.cache[chunk]

    def chunkImage(self, chunk):
        img = np.full((64, 64), self.chunk_levels[chunk], dtype=np.uint16)
        img[:, 32:] += 1
        return img

    def currentFrameTime(self, frame_no=None, dt_obj=False):
        return BEG_TIME + datetime.timedelta(seconds=frame_no/self.fps)

    def currentTime(self, dt_obj=False, beginning=False):

        # Like the real handles, the chunk time computed through a float can be a microsecond early
        return self.currentFrameTime(frame_no=self.current_frame_chunk*self.chunk_frames) \
            - datetime.timedelta(microseconds=1)


class _Mask(object):
    """ Mask structure which masks out the left half of the image. """

    def __init__(self, shape=(64, 64)):
        self.img = np.ones(shape, dtype=np.uint8)
        self.img[:, :shape[1]//2] = 0


@pytest.fixture
def config():

    config = cr.Config()
    config.stationID = 'XX0001'
    config.bit_depth = 8
    config.max_global_intensity = 150

    return config


@pytest.fixture
def fake_extract(monkeypatch):
    """ Replace the star extraction with a stub which returns one star (x=10, y=20, intensity 1000, FWHM 2.5)
        whose amplitude is the median of the image, and fails for medians listed in fail_levels.
    """

    calls = {'fail_levels': set()}

    def _extractStars(img, **kwargs):

        level = int(np.median(img))
        if level in calls['fail_levels']:
            return False

        one = lambda v: np.array([v])
        return one(10.0), one(20.0), one(level), one(1000), one(2.5), one(5), one(8.0), one(0)

    monkeypatch.setattr(es, 'extractStars', _extractStars)

    return calls


def _starLevels(star_list):
    """ Return the image median (stored as the amplitude) of every entry in the star list. """
    return [int(entry[1][0][3]) for entry in star_list]


### Chunk loop ###

def test_all_chunks_processed_in_order(config, fake_extract):

    handle = _FakeHandle([10, 20, 30, 40])
    star_list = es.extractStarsImgHandle(handle, config=config)

    assert handle.loaded_chunks == [0, 1, 2, 3]
    assert _starLevels(star_list) == [10, 20, 30, 40]


def test_failed_chunk_advances_to_next(config, fake_extract):

    fake_extract['fail_levels'] = {20}

    handle = _FakeHandle([10, 20, 30, 40])
    star_list = es.extractStarsImgHandle(handle, config=config)

    # The failed chunk must not be loaded again in place of the following chunks
    assert handle.loaded_chunks == [0, 1, 2, 3]
    assert _starLevels(star_list) == [10, 30, 40]


def test_bright_chunk_is_skipped_not_fatal(config, fake_extract):

    # Chunk 1 is above max_global_intensity (150)
    handle = _FakeHandle([10, 200, 30, 40])
    star_list = es.extractStarsImgHandle(handle, config=config)

    assert handle.loaded_chunks == [0, 1, 2, 3]
    assert _starLevels(star_list) == [10, 30, 40]


def test_no_stars_returns_empty_list(config, fake_extract):

    handle = _FakeHandle([200, 200])

    assert es.extractStarsImgHandle(handle, config=config) == []


def test_handle_reset_to_first_chunk(config, fake_extract):

    handle = _FakeHandle([10, 20, 30])

    # Start from a chunk other than the first one
    handle.current_frame_chunk = 2

    es.extractStarsImgHandle(handle, config=config)

    assert handle.loaded_chunks == [0, 1, 2]
    assert handle.current_frame_chunk == 0


def test_masking_does_not_modify_cached_chunk(config, fake_extract):

    handle = _FakeHandle([10, 20])
    star_list = es.extractStarsImgHandle(handle, mask=_Mask(), config=config)

    # The mask was applied (the masked left half is set to the mean of the right half)...
    assert _starLevels(star_list) == [11, 21]

    # ... but not to the cached chunks
    for chunk in range(len(handle.chunk_levels)):
        assert np.array_equal(handle.cache[chunk].avepixel, handle.chunkImage(chunk))


def test_ff_names_use_chunk_start_time(config, fake_extract):

    handle = _FakeHandle([10, 20, 30], chunk_frames=128, fps=100.0)
    star_list = es.extractStarsImgHandle(handle, config=config)

    # Chunks start at 0, 1.28 and 2.56 s, without the microsecond error of the float chunk time
    assert [entry[0] for entry in star_list] == [
        'FF_XX0001_20251225_100000_000_0000000.fits',
        'FF_XX0001_20251225_100001_280_0000000.fits',
        'FF_XX0001_20251225_100002_560_0000000.fits',
    ]


### Binning ###

@pytest.mark.parametrize('method, intens_factor, level_factor', [('avg', 4, 1), ('sum', 1, 4)])
def test_binned_stars_are_rescaled(config, fake_extract, method, intens_factor, level_factor):

    config.detection_binning_factor = 2
    config.detection_binning_method = method

    star_list = es.extractStarsImgHandle(_FakeHandle([10]), config=config)

    y, x, intens, ampl, fwhm, bg, snr, n_sat = star_list[0][1][0]

    # The centre of the binned pixel i is at 2*i + 0.5 on the full size image
    assert (y, x, fwhm) == (40.5, 20.5, 5.0)
    assert intens == 1000*intens_factor

    # The peak and background levels of summed pixels are scaled to the full size pixels
    assert (ampl, bg, snr, n_sat) == (10/level_factor, 5/level_factor, 8.0, 0)


class _BinnedStarHandle(_FakeHandle):
    """ Image handle which returns a binned frame with synthetic Gaussian stars, as the video handles bin the
        frames for detection.
    """

    def __init__(self, stars, bin_factor, shape=(256, 384), sigma=2.5, method='avg'):

        super(_BinnedStarHandle, self).__init__([0])

        # Render the stars at the full image size (pixel centres are at integer coordinates)
        yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
        img = np.full(shape, 20.0)
        for x0, y0 in stars:
            img += 200*np.exp(-((xx - x0)**2 + (yy - y0)**2)/(2*sigma**2))

        self.img_binned = binImage(np.clip(np.round(img), 0, 255).astype(np.uint16), bin_factor, method)

    def chunkImage(self, chunk):
        return self.img_binned


@pytest.mark.parametrize('method', ['avg', 'sum'])
@pytest.mark.parametrize('bin_factor', [2, 4])
def test_binned_star_positions_match_full_size(config, bin_factor, method):

    config.detection_binning_factor = bin_factor
    config.detection_binning_method = method

    # Stars at the full image size, at different subpixel positions
    stars = [(100.0, 60.0), (300.3, 200.7), (222.0, 150.5), (160.6, 120.2)]

    # The summed 4x4 background (16 x 20) is above the bright chunk limit of 8-bit data, unless the limit is
    #   scaled to the summed levels
    star_list = es.extractStarsImgHandle(_BinnedStarHandle(stars, bin_factor, method=method), config=config)
    assert star_list

    extracted = [(x, y) for y, x in (entry[:2] for entry in star_list[0][1])]
    assert len(extracted) == len(stars)

    # Every star is unbinned to its full size position
    for x0, y0 in stars:
        dist = min(np.hypot(x - x0, y - y0) for x, y in extracted)
        assert dist < 0.1

    # The background level is the one of the full size pixels (20) for both binning methods
    backgrounds = [entry[5] for entry in star_list[0][1]]
    assert all(abs(bg - 20) < 3 for bg in backgrounds)


def test_summed_binning_sums_the_dark(config):

    config.detection_binning_factor = 2
    config.detection_binning_method = 'sum'

    dark = np.full((4, 4), 100, dtype=np.uint8)
    _, dark_binned, _ = binImageCalibration(config, None, dark, None)

    # The dark is summed like the frames, in 16 bits
    assert dark_binned.dtype == np.uint16
    assert np.all(dark_binned == 400)


def test_calibration_is_binned_for_binned_frames(config, fake_extract):

    config.detection_binning_factor = 2

    # The mask has the full image size, the chunks are binned
    mask = _Mask(shape=(128, 128))
    star_list = es.extractStarsImgHandle(_FakeHandle([10]), mask=mask, config=config)

    # The binned mask was applied, and the original mask is unchanged
    assert _starLevels(star_list) == [11]
    assert mask.img.shape == (128, 128)


### Matching meteors to CALSTARS chunks in recalibration ###

def _closestChunk(meteor_list, fps_list, chunk_names, chunk_frames, fps):

    calstars_datetime_dict = {name: FFfile.getMiddleTimeFF(name, fps, dt_obj=True, ff_frames=chunk_frames)
                              for name in chunk_names}

    ftp_times = ftpMatchTimes(meteor_list, fps_list, calstars_datetime_dict)

    return {ff_name: min(calstars_datetime_dict,
                         key=lambda x: abs((t - calstars_datetime_dict[x]).total_seconds()))
            for ff_name, t in ftp_times.items()}


def _chunkNames(n, chunk_frames, fps):
    return [FFfile.constructFFName('XX0001', BEG_TIME + datetime.timedelta(seconds=i*chunk_frames/fps))
            for i in range(n)]


@pytest.mark.parametrize('seconds_into_chunk', [0.1, 1.0, 2.5, 3.9])
def test_first_pick_name_matched_to_containing_chunk(seconds_into_chunk):

    # 128-frame chunks at 32 fps are 4 s long; the meteor begins in chunk 1
    fps = 32.0
    chunk_names = _chunkNames(4, 128, fps)

    pick_time = BEG_TIME + datetime.timedelta(seconds=4 + seconds_into_chunk)
    ff_name = FFfile.constructFFName('XX0001', pick_time)
    meteor_list = [[ff_name, 1, 0, 0, [[0.0, 10, 20], [1.0, 11, 21]]]]

    assert _closestChunk(meteor_list, [fps], chunk_names, 128, fps)[ff_name] == chunk_names[1]


def test_name_in_calstars_matched_to_itself():

    # A meteor late in an FF (frame 250 of 256) is still matched to its own FF
    fps = 25.0
    chunk_names = _chunkNames(3, 256, fps)
    meteor_list = [[chunk_names[1], 1, 0, 0, [[250.0, 10, 20]]]]

    assert _closestChunk(meteor_list, [fps], chunk_names, 256, fps)[chunk_names[1]] == chunk_names[1]


def test_first_frame_offset_is_used():

    # The name is 0.5 s into chunk 0, but the meteor begins 184 frames (5.75 s) later, in chunk 1
    fps = 32.0
    chunk_names = _chunkNames(3, 128, fps)
    ff_name = FFfile.constructFFName('XX0001', BEG_TIME + datetime.timedelta(seconds=0.5))
    meteor_list = [[ff_name, 1, 0, 0, [[184.0, 10, 20]]]]

    assert _closestChunk(meteor_list, [fps], chunk_names, 128, fps)[ff_name] == chunk_names[1]


def test_chunk_sky_snr_on_the_gamma_scale_of_the_extraction(config):

    # 8-bit frames with a larger configured bit depth and a gamma: the star extraction runs on a float copy, so its
    #   gamma white point is that of the configured bit depth, and the S/N against the sky must be measured on the
    #   same scale, as if the frames were given as floats
    config.bit_depth = 16
    config.gamma = 0.45

    rng = np.random.default_rng(1)
    img = rng.normal(20.0, 2.0, (256, 256))
    yy, xx = np.mgrid[0:256, 0:256]
    for x0, y0 in [(60, 70), (180, 90), (120, 190), (200, 200), (40, 200)]:
        img += 120.0*np.exp(-((xx - x0)**2 + (yy - y0)**2)/(2*1.5**2))
    img = np.clip(np.round(img), 0, 255).astype(np.uint8)

    settings = {
        'max_global_intensity': config.max_global_intensity, 'border': config.border,
        'neighborhood_size': config.neighborhood_size, 'intensity_threshold': config.intensity_threshold,
        'segment_radius': config.segment_radius, 'roundness_threshold': config.roundness_threshold,
        'max_feature_ratio': config.max_feature_ratio, 'debug': False,
        'bin_factor': 1, 'intens_factor': 1, 'level_factor': 1, 'bit_depth': config.bit_depth,
    }

    status = es.chunkStars(img, config, settings)
    assert status and len(status[0]) >= 3

    snr_int, _ = es.chunkSkySNR(img, config, settings, status)
    snr_float, _ = es.chunkSkySNR(img.astype(np.float32), config, settings, status)

    assert np.allclose(snr_int, snr_float, rtol=1e-6)
