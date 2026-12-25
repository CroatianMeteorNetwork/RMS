"""
Tests of background-limited meteor/pick S/N and flux-floor magnitude errors in SkyFit2 and ASTRA.

Manual star/meteor picks (SkyFit2.centroid), meteor photometry (SkyFit2.computeIntensitySum and
ASTRA.computeIntensitySum), and ECSV magnitude errors (SkyFit2.saveECSV and ASTRA.saveECSV) now use
background-limited S/N (never counting the sky background level as Poisson noise) and compute magnitude
errors from S/N_tot (SkyNoise.snrMagnitudeError with FLUX_FLOOR_FRAME and zero-point scatter in quadrature).
"""

import datetime
import math
import os
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.ndimage

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from RMS.Formats.Platepar import Platepar
from RMS.Routines import SkyNoise


def makeNoisyFrame(shape, sigma, correlated=False, seed=0):
    """ Zero-mean 2D noise frame with per-pixel std close to sigma (white or spatially correlated). """

    rng = np.random.RandomState(seed)
    img = rng.normal(0.0, sigma, size=shape).astype(np.float32)
    if correlated:
        img = scipy.ndimage.gaussian_filter(img, sigma=1.2)
        img *= sigma/float(np.std(img))
    return img


def makeSimplePlatepar(width=320, height=240, mag_lev_stddev=0.08):
    """ Minimal valid Platepar for ECSV export tests. """

    pp = Platepar()
    pp.X_res = width
    pp.Y_res = height
    pp.lat = 43.0
    pp.lon = -81.0
    pp.elev = 300.0
    pp.RA_d = 120.0
    pp.dec_d = 45.0
    pp.JD = 2460000.5
    pp.F_scale = 20.0
    pp.mag_lev = 10.0
    pp.mag_lev_stddev = mag_lev_stddev
    pp.station_code = "TEST01"
    pp.star_list = []
    return pp


@pytest.fixture(scope="module")
def skyfit2():
    """ The SkyFit2 module, skipped without Qt. """

    pytest.importorskip("pyqtgraph")
    try:
        import Utils.SkyFit2 as SF
    except SystemExit:
        pytest.skip("SkyFit2 could not import its Qt dependencies")

    return SF


@pytest.mark.parametrize("correlated", [False, True])
def testAstraComputeIntensitySumBackgroundLimited(correlated):
    """ ASTRA.computeIntensitySum returns background-limited S/N that captures spatial correlation and does
        not depend on the sky background level. """

    from Utils.Astra import ASTRA

    H, W = 240, 320
    sigma = 4.0
    noise = makeNoisyFrame((H, W), sigma, correlated=correlated, seed=11)

    # Compact 5x5 photometric footprint around (160, 120)
    cx, cy = 160, 120
    photom_pixels = np.array([[cx + dx, cy + dy] for dy in range(-2, 3) for dx in range(-2, 3)],
                             dtype=np.int64)
    fp = np.ones((5, 5), dtype=bool)
    true_noise, _ = SkyNoise.footprintSkyNoise(noise, fp, n_positions=400, seed=1)

    # Inject a known total flux across the 5x5 footprint
    target_snr = 12.0
    signal = np.zeros((H, W), dtype=np.float32)
    signal[cy - 2:cy + 3, cx - 2:cx + 3] = (target_snr*true_noise)/25.0

    snrs = []
    for sky_level in (25.0, 150.0):
        astra = ASTRA.__new__(ASTRA)
        astra.config = SimpleNamespace(bit_depth=8, gamma=1.0)
        astra.img_obj = SimpleNamespace(input_type='video')
        astra.dark = None
        astra.flat_struct = None
        astra.corrected_avepixel = np.full((H, W), sky_level, dtype=np.float32)
        astra.raw_avepixel = astra.corrected_avepixel
        astra.raw_stdpixel = None
        astra.star_mask = np.zeros((H, W), dtype=bool)
        astra.saturation_threshold = 250.0
        astra.save_animation = False
        astra.verbose = False
        astra.photometry_pixels = []
        astra.saturated_bool_list = []
        astra.abs_level_sums = []
        astra.background_levels = []

        unsub = np.clip(sky_level + noise + signal, 0.0, 255.0).astype(np.float32)
        corr = np.ma.masked_array((unsub - sky_level).astype(np.float32), mask=astra.star_mask)
        snr = astra.computeIntensitySum(photom_pixels, (float(cx), float(cy)), corr, unsub, unsub)
        snrs.append(snr)

    # Background-limited S/N matches target_snr and is invariant to the sky background level
    assert abs(snrs[0]/target_snr - 1.0) < 0.25
    assert snrs[1] == pytest.approx(snrs[0], rel=0.05)


def testAstraSaveECSVMetadataAndErrors(tmp_path):
    """ ASTRA.saveECSV writes snr_definition='background_limited' and magnitude errors from snrMagnitudeError
        with FLUX_FLOOR_FRAME and zero-point scatter in quadrature. """

    from Utils.Astra import ASTRA

    pp = makeSimplePlatepar(mag_lev_stddev=0.08)
    dt0 = datetime.datetime(2026, 1, 15, 2, 0, 0)

    class DummyImgObj:
        input_type = 'video'
        beginning_datetime = dt0

        def currentFrameTime(self, frame_no=0, dt_obj=False):
            t = dt0 + datetime.timedelta(seconds=frame_no/25.0)
            if dt_obj:
                return t
            return (t.year, t.month, t.day, t.hour, t.minute, t.second, t.microsecond/1000.0)

    astra = ASTRA.__new__(ASTRA)
    astra.img_obj = DummyImgObj()
    astra.config = SimpleNamespace(stationID="TEST01")
    astra.ecsv_save_path = str(tmp_path)
    astra.pick_list = {
        0: {'x_centroid': 160.0, 'y_centroid': 120.0, 'mode': 1, 'intensity_sum': 5000,
            'background_intensity': 30, 'saturated': False, 'snr': 5.0},
        1: {'x_centroid': 162.0, 'y_centroid': 121.0, 'mode': 1, 'intensity_sum': 50000,
            'background_intensity': 30, 'saturated': False, 'snr': 80.0},
    }

    assert astra.saveECSV(pp) is True
    ecsv_files = list(tmp_path.glob("*.ecsv"))
    assert len(ecsv_files) == 1

    text = ecsv_files[0].read_text()
    assert "{snr_definition: 'background_limited'}" in text

    data_lines = [line for line in text.splitlines() if line and not line.startswith("#")][1:]
    assert len(data_lines) == 2

    for line, snr_val in zip(data_lines, (5.0, 80.0)):
        cols = [c.strip() for c in line.split(",")]
        err_minus = float(cols[11])
        err_plus = float(cols[12])
        expected = SkyNoise.snrMagnitudeError(snr_val, flux_floor=SkyNoise.FLUX_FLOOR_FRAME,
            systematic=pp.mag_lev_stddev)
        assert err_plus == pytest.approx(expected, abs=0.015)
        assert err_minus == pytest.approx(-expected, abs=0.015)

    # At S/N = 80, the 0.11 per-frame flux floor dominates over 1/SNR (old formula gave ~0.08 mag)
    high_err = float(data_lines[1].split(",")[12])
    assert high_err > 0.13


def testSkyFit2CentroidBackgroundLimitedSNR(skyfit2):
    """ SkyFit2.centroid computes background-limited S/N using empty-sky aperture noise, independent of the
        sky background level. """

    H, W = 240, 320
    noise = makeNoisyFrame((H, W), 3.0, correlated=False, seed=21)
    cx, cy = 160, 120
    yy, xx = np.mgrid[0:H, 0:W]
    star = 90.0*np.exp(-((xx - cx)**2 + (yy - cy)**2)/(2.0*1.5**2))

    snrs = []
    for sky_level in (25.0, 140.0):
        img = np.clip(sky_level + noise + star, 0.0, 255.0).astype(np.float32)

        pt = skyfit2.PlateTool.__new__(skyfit2.PlateTool)
        pt.mode = 'manualreduction'
        pt.img_handle = SimpleNamespace(ff=None)
        pt.img = SimpleNamespace(data=img.T, img_showing="frame")
        pt.dark = None
        pt.flat_struct = None
        pt.mask = None
        pt.platepar = SimpleNamespace(X_res=W, Y_res=H)
        pt.config = SimpleNamespace(gamma=1.0, bit_depth=8)
        pt.star_aperture_radius = 4
        pt.saturation_threshold = 250.0
        pt._lm_aperture_noise_cache = None
        pt.getDetectedStars = lambda: None
        pt.updateBottomLabel = lambda: None

        _, _, _, _, snr, _ = pt.centroid(prev_x_cent=float(cx), prev_y_cent=float(cy))
        snrs.append(snr)

    assert snrs[0] > 20.0
    assert snrs[1] == pytest.approx(snrs[0], rel=0.05)


def testSkyFit2ComputeIntensitySumModes(skyfit2):
    """ SkyFit2.computeIntensitySum computes background-limited S/N across real-frame avepixel subtraction,
        FF-mode stdpixel/correlation estimation, and peripheral background subtraction. """

    H, W = 240, 320
    cx, cy = 160, 120
    photom_coords = [(cx + dx, cy + dy) for dx in range(-2, 3) for dy in range(-2, 3)]
    fp = np.ones((5, 5), dtype=bool)

    # 1) Real-frame avepixel subtraction: S/N matches target and is invariant to sky level
    noise = makeNoisyFrame((H, W), 4.0, correlated=True, seed=31)
    true_noise, _ = SkyNoise.footprintSkyNoise(noise, fp, n_positions=400, seed=3)
    target_snr = 15.0
    signal = np.zeros((H, W), dtype=np.float32)
    signal[cy - 2:cy + 3, cx - 2:cx + 3] = (target_snr*true_noise)/25.0

    snrs_video = []
    for sky_level in (25.0, 145.0):
        frame = np.clip(sky_level + noise + signal, 0.0, 255.0).astype(np.float32)
        ave = np.full((H, W), sky_level, dtype=np.float32)
        pick = {'photometry_pixels': list(photom_coords), 'intensity_sum': 0, 'snr': 0.0,
                'background_intensity': 0, 'saturated': False}

        pt = skyfit2.PlateTool.__new__(skyfit2.PlateTool)
        pt.img = SimpleNamespace(data=frame.T, img_showing="frame")
        pt.img_handle = SimpleNamespace(input_type='video', ff=SimpleNamespace(avepixel=ave, stdpixel=None),
                                        use_fr_files=False)
        pt.dark = None
        pt.flat_struct = None
        pt.mask = None
        pt.config = SimpleNamespace(gamma=1.0, bit_depth=8)
        pt.no_background_subtraction = False
        pt.peripheral_background_subtraction = False
        pt.saturation_threshold = 250.0
        pt.save_photometry_pixels = False
        pt.getCurrentPick = lambda p=pick: p
        pt.computeIntensitySum()
        snrs_video.append(pick['snr'])

    assert abs(snrs_video[0]/target_snr - 1.0) < 0.25
    assert snrs_video[1] == pytest.approx(snrs_video[0], rel=0.05)

    # 2) FF reconstructed frame: uses stdpixel + spatial correlation even though frame - ave is ~0 everywhere
    ave_ff = np.clip(40.0 + makeNoisyFrame((H, W), 1.0, correlated=False, seed=32), 0.0, 255.0).astype(np.float32)
    std_ff = np.full((H, W), 5.0, dtype=np.float32)
    rec_frame = ave_ff.copy()
    rec_frame[cy - 2:cy + 3, cx - 2:cx + 3] += 10.0  # total intensity = 250; white noise = 5*5 = 25 -> S/N ~ 10
    pick_ff = {'photometry_pixels': list(photom_coords), 'intensity_sum': 0, 'snr': 0.0,
               'background_intensity': 0, 'saturated': False}

    pt_ff = skyfit2.PlateTool.__new__(skyfit2.PlateTool)
    pt_ff.img = SimpleNamespace(data=rec_frame.T, img_showing="frame")
    pt_ff.img_handle = SimpleNamespace(input_type='ff', ff=SimpleNamespace(avepixel=ave_ff, stdpixel=std_ff),
                                       use_fr_files=False)
    pt_ff.dark = None
    pt_ff.flat_struct = None
    pt_ff.mask = None
    pt_ff.config = SimpleNamespace(gamma=1.0, bit_depth=8)
    pt_ff.no_background_subtraction = False
    pt_ff.peripheral_background_subtraction = False
    pt_ff.saturation_threshold = 250.0
    pt_ff.save_photometry_pixels = False
    pt_ff.getCurrentPick = lambda: pick_ff
    pt_ff.computeIntensitySum()

    # True single-frame S/N is ~250 / (5*sqrt(25)) = 10 (not inflated by avepixel's 1 ADU scatter)
    assert 6.0 < pick_ff['snr'] < 13.0

    # FF reconstructed frame with peripheral_background_subtraction also uses stdpixel (not avepixel scatter)
    pick_ff_periph = {'photometry_pixels': list(photom_coords), 'intensity_sum': 0, 'snr': 0.0,
                      'background_intensity': 0, 'saturated': False}
    pt_ff.peripheral_background_subtraction = True
    pt_ff.getCurrentPick = lambda: pick_ff_periph
    pt_ff.computeIntensitySum()
    assert 4.0 < pick_ff_periph['snr'] < pick_ff['snr']

    # 3) Peripheral background mode: invariant to sky pedestal
    white_noise = makeNoisyFrame((H, W), 3.0, correlated=False, seed=33)
    snrs_periph = []
    for sky_level in (30.0, 150.0):
        frame_p = np.clip(sky_level + white_noise, 0.0, 255.0).astype(np.float32)
        frame_p[cy - 2:cy + 3, cx - 2:cx + 3] += 12.0
        pick_p = {'photometry_pixels': list(photom_coords), 'intensity_sum': 0, 'snr': 0.0,
                  'background_intensity': 0, 'saturated': False}

        pt_p = skyfit2.PlateTool.__new__(skyfit2.PlateTool)
        pt_p.img = SimpleNamespace(data=frame_p.T, img_showing="frame")
        pt_p.img_handle = SimpleNamespace(input_type='images', single_image_mode=True)
        pt_p.dark = None
        pt_p.flat_struct = None
        pt_p.mask = None
        pt_p.config = SimpleNamespace(gamma=1.0, bit_depth=8)
        pt_p.no_background_subtraction = False
        pt_p.peripheral_background_subtraction = True
        pt_p.saturation_threshold = 250.0
        pt_p.save_photometry_pixels = False
        pt_p.getCurrentPick = lambda p=pick_p: p
        pt_p.computeIntensitySum()
        snrs_periph.append(pick_p['snr'])

    assert snrs_periph[0] > 10.0
    assert snrs_periph[1] == pytest.approx(snrs_periph[0], rel=0.05)


def testSkyFit2SaveECSVMetadataAndErrors(skyfit2, tmp_path):
    """ SkyFit2.saveECSV writes snr_definition='background_limited', computes err_plus_mag from
        snrMagnitudeError with FLUX_FLOOR_FRAME, and handles zero/None SNR without inf. """

    pp = makeSimplePlatepar(mag_lev_stddev=0.07)
    dt0 = datetime.datetime(2026, 1, 15, 3, 0, 0)

    class DummyHandle:
        input_type = 'video'
        beginning_datetime = dt0
        fps = 25.0

        def currentFrameTime(self, frame_no=0, dt_obj=False):
            t = dt0 + datetime.timedelta(seconds=frame_no/25.0)
            if dt_obj:
                return t
            return (t.year, t.month, t.day, t.hour, t.minute, t.second, t.microsecond/1000.0)

    pt = skyfit2.PlateTool.__new__(skyfit2.PlateTool)
    pt.platepar = pp
    pt.img_handle = DummyHandle()
    pt.config = SimpleNamespace(stationID="TEST01", deinterlace_order=-2)
    pt.mag_band_string = "V"
    pt.dir_path = str(tmp_path)
    pt.meas_ground_points = False
    pt.exposure_ratio = 1.0
    pt.save_photometry_pixels = False
    pt.perFrameTimes = lambda: False

    # The photometry of the shown frame is measured before saving, here the picks have it already
    pt.computeIntensitySum = lambda: None
    pt.pick_list = {
        0: {'x_centroid': 160.0, 'y_centroid': 120.0, 'mode': 1, 'intensity_sum': 4000,
            'background_intensity': 25, 'saturated': False, 'snr': 6.0},
        1: {'x_centroid': 162.0, 'y_centroid': 121.0, 'mode': 1, 'intensity_sum': 60000,
            'background_intensity': 25, 'saturated': False, 'snr': 90.0},
        2: {'x_centroid': 164.0, 'y_centroid': 122.0, 'mode': 1, 'intensity_sum': 100,
            'background_intensity': 25, 'saturated': False, 'snr': 0.0},
    }

    assert pt.saveECSV() is True
    ecsv_files = list(tmp_path.glob("*.ecsv"))
    assert len(ecsv_files) == 1

    text = ecsv_files[0].read_text()
    assert "{snr_definition: 'background_limited'}" in text

    data_lines = [line for line in text.splitlines() if line and not line.startswith("#")][1:]
    assert len(data_lines) == 3

    for line, snr_val in zip(data_lines[:2], (6.0, 90.0)):
        cols = [c.strip() for c in line.split(",")]
        err_minus = float(cols[11])
        err_plus = float(cols[12])
        expected = SkyNoise.snrMagnitudeError(snr_val, flux_floor=SkyNoise.FLUX_FLOOR_FRAME,
            systematic=pp.mag_lev_stddev)
        assert err_plus == pytest.approx(expected, abs=0.015)
        assert err_minus == pytest.approx(-expected, abs=0.015)

    # Zero S/N row falls back cleanly to systematic error only (no inf/NaN)
    zero_cols = [c.strip() for c in data_lines[2].split(",")]
    assert float(zero_cols[12]) == pytest.approx(pp.mag_lev_stddev, abs=0.01)
    assert math.isfinite(float(zero_cols[12]))


def testSpatiallyVaryingNoiseScalesToLocalCorner(skyfit2):
    """ Both ASTRA and SkyFit2 scale empirical footprint noise to the local sky scatter when a meteor falls in
        a small noisy corner of a mostly quiet frame. """

    from Utils.Astra import ASTRA

    H, W = 240, 320
    noise = makeNoisyFrame((H, W), 2.0, correlated=False, seed=41)
    noise[:90, :110] *= 4.0  # 8 ADU noise in upper-left corner, 2 ADU across the rest

    # Same meteor intensity placed in the quiet region vs the 4x noisier corner
    flux_per_px = 16.0  # total flux = 400 over 5x5 -> S/N ~ 40 in quiet (sigma=2*5=10), ~10 in noisy (sigma=8*5=40)
    positions = [(220, 170), (50, 45)]

    astra_snrs = []
    skyfit_snrs = []
    for cx, cy in positions:
        photom_pixels = np.array([[cx + dx, cy + dy] for dy in range(-2, 3) for dx in range(-2, 3)],
                                 dtype=np.int64)
        photom_coords = [(cx + dx, cy + dy) for dx in range(-2, 3) for dy in range(-2, 3)]
        frame = np.clip(60.0 + noise, 0.0, 255.0).astype(np.float32)
        frame[cy - 2:cy + 3, cx - 2:cx + 3] += flux_per_px
        ave = np.full((H, W), 60.0, dtype=np.float32)

        astra = ASTRA.__new__(ASTRA)
        astra.config = SimpleNamespace(bit_depth=8, gamma=1.0)
        astra.img_obj = SimpleNamespace(input_type='video')
        astra.dark = None
        astra.flat_struct = None
        astra.corrected_avepixel = ave
        astra.raw_avepixel = ave
        astra.raw_stdpixel = None
        astra.star_mask = np.zeros((H, W), dtype=bool)
        astra.saturation_threshold = 250.0
        astra.save_animation = False
        astra.verbose = False
        astra.photometry_pixels = []
        astra.saturated_bool_list = []
        astra.abs_level_sums = []
        astra.background_levels = []
        corr = np.ma.masked_array((frame - ave).astype(np.float32), mask=astra.star_mask)
        astra_snrs.append(astra.computeIntensitySum(photom_pixels, (float(cx), float(cy)), corr, frame, frame))

        pick = {'photometry_pixels': list(photom_coords), 'intensity_sum': 0, 'snr': 0.0,
                'background_intensity': 0, 'saturated': False}
        pt = skyfit2.PlateTool.__new__(skyfit2.PlateTool)
        pt.img = SimpleNamespace(data=frame.T, img_showing="frame")
        pt.img_handle = SimpleNamespace(input_type='video', ff=SimpleNamespace(avepixel=ave, stdpixel=None),
                                        use_fr_files=False)
        pt.dark = None
        pt.flat_struct = None
        pt.mask = None
        pt.config = SimpleNamespace(gamma=1.0, bit_depth=8)
        pt.no_background_subtraction = False
        pt.peripheral_background_subtraction = False
        pt.saturation_threshold = 250.0
        pt.save_photometry_pixels = False
        pt.getCurrentPick = lambda p=pick: p
        pt.computeIntensitySum()
        skyfit_snrs.append(pick['snr'])

    # In the 4x noisier corner, S/N must drop by ~4x (not stay near the quiet-frame value)
    assert 2.5 < astra_snrs[0]/astra_snrs[1] < 6.0
    assert 2.5 < skyfit_snrs[0]/skyfit_snrs[1] < 6.0
