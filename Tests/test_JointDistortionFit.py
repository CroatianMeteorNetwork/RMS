"""
Tests of the joint fit of the lens distortion on the stars of many nights (RMS.Astrometry.JointDistortionFit).

The synthetic nights are made with a known distortion (a real 1280x720 calibration, radial7-odd with the asymmetry
correction) and a different pointing on every night: catalog stars are put on the images of the chunks of every
night by that distortion with the night's pointing, measured with a noise, and written to a CALSTARS file in the
directory of the night. The platepar of every night has the night's pointing but a wrong distortion (the stars are
off by up to about a pixel at the corners), as does the starting platepar of the fit. The fit has to recover the
known distortion, which the nights of the fit and a held-out night show.

The pointing transfer carries the pointing of a platepar over to another distortion (transferPointing).
"""

import copy
import json
import logging
import multiprocessing
import os
import shutil
import signal
import time

import cv2
import numpy as np
import pytest

import RMS.ConfigReader as cr

# The fit imports this module when it is needed. The first import sets the level of the log, so it is done here and not
#   during the test which checks that the fit keeps the level
import RMS.Astrometry.AutoCalibration as ac

from RMS.Astrometry import JointDistortionFit
from RMS.Astrometry.ApplyAstrometry import raDecToXYPP, xyToRaDecPP
from RMS.Astrometry.AutoPlatepar import loadCatalogStars
from RMS.Astrometry.Conversions import date2JD, jd2Date, JD2HourAngle
from RMS.Astrometry.JointDistortionFit import (CORNER_NAMES, MODEL_CHECK_RADIUS, QC_DEFAULTS, TRANSFER_MAX_RMS,
                                               ZONE_GRID, heldOutNights, jointDistortionFit, mappingDifference,
                                               matchStars, modelSanity, qualityControl, readNights, readPlatepar,
                                               residualStats, transferPointing)
from RMS.Formats import CALSTARS
from RMS.Formats.FFfile import getMiddleTimeFF
from RMS.Formats.Platepar import Platepar
from RMS.Misc import getRmsRootDir


# Noise of the measured star positions (px), and the faintest synthetic star
NOISE_PX = 0.1
LIM_MAG = 6.0

# Number of nights, chunks per night (minutes apart), and the held-out night
N_NIGHTS = 4
N_CHUNKS = 3
CHUNK_MINUTES = 30
HELD_OUT = 2

# The wrong distortion of the platepars of the nights: stars moved outwards by this much (px) at the corners
WRONG_DISTORTION_PX = 1.0

# The distortion of a platepar which is far off: more than the limit of the transfer of a pointing between two
#   platepars of the same camera (TRANSFER_MAX_RMS), which is an rms over the image after the pointing is fitted
FAR_OFF_PX = 9.0

# The photometry of the starting platepar, which the fit has to keep (a vignetting coefficient which the fit must
#   neither fit nor reset)
START_MAG_LEV = 10.3
START_VIGNETTING = 0.0012


def makePlatepar():
    """ A real 1280x720 calibration, radial7-odd with the asymmetry correction and an equal aspect. """

    pp = Platepar()
    pp.lat, pp.lon, pp.elev = 50.192509, 5.254718, 295.0
    pp.X_res, pp.Y_res = 1280, 720
    pp.F_scale = 15.600916448923877
    pp.RA_d, pp.dec_d, pp.pos_angle_ref = 349.8434689573242, -4.063815352866793, 19.34236856738213
    pp.JD, pp.Ho = 2461018.279334375, 358.3338455827907
    pp.refraction = True
    pp.equal_aspect, pp.asymmetry_corr, pp.force_distortion_centre = True, True, False
    pp.setDistortionType("radial7-odd", reset_params=True)
    pp.x_poly_fwd = np.array([-0.0017811686386760266, 0.031678484905771256, -0.007740143231304088,
                              -1.0140484087110697, 0.06835307986186301, 0.010258192855205479,
                              0.005386010898662939])
    pp.x_poly_rev = np.array([-0.0017856520990328477, 0.03170770867400316, 0.007074982440201784,
                              0.4820702423628897, 0.06802381881224333, -0.001903408962282129,
                              0.00014273818898309323])
    pp.y_poly_fwd = np.array([0.5, 0, 0, 0, 0, 0, 0], dtype=np.float64)
    pp.y_poly_rev = np.array([0.5, 0, 0, 0, 0, 0, 0], dtype=np.float64)
    pp.updateRefAltAz()
    pp.mag_lev = 10.5
    pp.vignetting_coeff = 0.0

    return pp


def makeConfig():
    """ The default configuration for a 1280x720 camera, with the catalog limit of the synthetic stars. """

    config = cr.Config()
    config.width, config.height = 1280, 720
    config.catalog_mag_limit = LIM_MAG
    config.use_flat = True

    return config


def withPointing(pp, jd, d_az, d_alt, d_rot, d_scale):
    """ The platepar with the pointing of another night: the camera turned by the given angles (deg) and the scale
        changed by the given share, at the reference time jd. """

    pp = copy.deepcopy(pp)
    rotation = pp.rotationWrtHorizon()
    pp.JD, pp.Ho = jd, JD2HourAngle(jd)
    pp.az_centre += d_az
    pp.alt_centre += d_alt
    pp.rotation_from_horiz = rotation + d_rot
    pp.updateRefRADec(preserve_rotation=True)
    pp.F_scale *= 1 + d_scale

    return pp


def grid(pp, n=25, margin=20):
    """ Image positions on a grid over the image (inside a margin). """

    xs, ys = np.meshgrid(np.linspace(margin, pp.X_res - margin, n), np.linspace(margin, pp.Y_res - margin, n))

    return xs.ravel(), ys.ravel()


def gridDifference(pa, pb):
    """ The largest distance (px) between the image positions with the two platepars of the sky positions of a grid
        over the image of platepar pa (at its reference time). """

    x, y = grid(pa)
    _, ra, dec, _ = xyToRaDecPP(np.full(x.size, pa.JD), x, y, np.ones(x.size), pa, extinction_correction=False,
                                jd_time=True)
    xa, ya = raDecToXYPP(np.asarray(ra), np.asarray(dec), pa.JD, pa)
    xb, yb = raDecToXYPP(np.asarray(ra), np.asarray(dec), pa.JD, pb)

    return np.max(np.hypot(xb - xa, yb - ya))


def wrongDistortion(pp, corner_px=WRONG_DISTORTION_PX):
    """ A platepar of the same type whose stars are moved outwards by up to corner_px at the corners: fitted on a
        grid of the platepar's stars with their image positions moved. """

    x, y = grid(pp, n=40)
    _, ra, dec, _ = xyToRaDecPP(np.full(x.size, pp.JD), x, y, np.ones(x.size), pp, extinction_correction=False,
                                jd_time=True)

    # The stars moved outwards by a share of the radius which grows with its square
    cx, cy = pp.X_res/2.0, pp.Y_res/2.0
    share = corner_px/np.hypot(cx, cy)*((x - cx)**2 + (y - cy)**2)/(cx**2 + cy**2)
    x_moved, y_moved = x + (x - cx)*share, y + (y - cy)*share

    wrong = copy.deepcopy(pp)
    wrong.fitAstrometry(pp.JD, np.column_stack([x_moved, y_moved, np.ones(x.size)]),
                        np.column_stack([ra, dec, np.full(x.size, 5.0)]))

    return wrong


def chunkName(jd):
    """ The name of an FF file which starts at the given time. """

    year, month, day, hour, minute, second, millisecond = jd2Date(jd)

    return "FF_XX0001_{:04d}{:02d}{:02d}_{:02d}{:02d}{:02d}_{:03d}_0000000.fits".format(
        year, month, day, hour, minute, int(second), int(millisecond))


def chunkStars(pp, jd, catalog_stars, rng, noise=NOISE_PX, shift=None):
    """ The stars of a chunk as CALSTARS rows: the catalog stars on the image with the platepar, with the noise.

    Arguments:
        pp: [Platepar] Platepar of the chunk.
        jd: [float] Julian date of the chunk.
        catalog_stars: [ndarray] Catalog stars (ra, dec, mag).
        rng: [Generator] Random generator of the noise.

    Keyword arguments:
        noise: [float] Noise of the positions (px). NOISE_PX by default.
        shift: [function] Shift of the measured x of the stars (px) from their x, y and magnitude, e.g. of the
            bright ones. None by default (no shift).

    Return:
        [ndarray] The stars as CALSTARS rows.
    """

    # The catalog stars near the centre of the field of view
    _, ra_c, dec_c, _ = xyToRaDecPP([jd2Date(jd)], [pp.X_res/2], [pp.Y_res/2], [1], pp, extinction_correction=False)
    ra, dec, mag = catalog_stars[:, 0], catalog_stars[:, 1], catalog_stars[:, 2]
    cos_sep = np.sin(np.radians(dec))*np.sin(np.radians(dec_c[0])) \
        + np.cos(np.radians(dec))*np.cos(np.radians(dec_c[0]))*np.cos(np.radians(ra - ra_c[0]))
    near = cos_sep > np.cos(np.radians(60))
    ra, dec, mag = ra[near], dec[near], mag[near]

    # Their image positions, those inside the image, with the noise
    x, y = raDecToXYPP(ra, dec, jd, pp)
    inside = (x > 15) & (x < pp.X_res - 15) & (y > 15) & (y < pp.Y_res - 15)
    x, y, mag = x[inside], y[inside], mag[inside]
    x = x + rng.normal(0, noise, x.size)
    y = y + rng.normal(0, noise, y.size)
    if shift is not None:
        x = x + shift(x, y, mag)

    # The intensities follow the photometry of the platepar
    intensity = 10**((pp.mag_lev - mag)/2.5)
    n = x.size

    return np.column_stack([y, x, intensity, intensity/10, np.full(n, 2.5), np.full(n, 10.0), np.full(n, 50.0),
                            np.zeros(n)])


def makeNights(tmp_path_factory, config, truth, start, prefix, n_nights=N_NIGHTS, n_chunks=N_CHUNKS,
               noise=NOISE_PX, shift=None):
    """ Synthetic nights: a directory per night with a CALSTARS file of stars put on the images by the known
        distortion with the night's pointing, and a platepar with the night's pointing on the starting distortion.

    Arguments:
        tmp_path_factory: [TempPathFactory] Factory of the directories.
        config: [Config] Configuration.
        truth: [Platepar] The known distortion.
        start: [Platepar] The starting distortion.
        prefix: [str] Prefix of the names of the directories.

    Keyword arguments:
        n_nights: [int] Number of nights. N_NIGHTS by default.
        n_chunks: [int] Number of chunks of every night. N_CHUNKS by default.
        noise: [float] Noise of the star positions (px). NOISE_PX by default.
        shift: [function] Shift of the measured x of the stars (see chunkStars). None by default.

    Return:
        (dirs, pointings): the directories and the true platepar of every night.
    """

    catalog_stars = loadCatalogStars(config, config.catalog_mag_limit, jd=truth.JD)
    rng = np.random.default_rng(0)

    dirs, pointings = [], []
    for n in range(n_nights):

        # The pointing of the night, a few nights apart: the camera turned and refocused a little
        jd_night = truth.JD + 3*n
        pointing = withPointing(truth, jd_night, 0.3*n, -0.2*n, 0.1*n, 0.0005*n)

        # The chunks of the night, their stars at the middle of the chunk (the time of the recalibration)
        star_list = []
        for c in range(n_chunks):
            name = chunkName(jd_night + c*CHUNK_MINUTES/1440.0)
            jd = date2JD(*getMiddleTimeFF(name, config.fps, ret_milliseconds=True, ff_frames=256))
            star_list.append([name, chunkStars(pointing, jd, catalog_stars, rng, noise=noise,
                                               shift=shift).tolist()])

        # The directory of the night, with the night's pointing on the starting distortion
        dir_path = str(tmp_path_factory.mktemp("{:s}_{:d}".format(prefix, n)))
        CALSTARS.writeCALSTARS(star_list, dir_path, "CALSTARS_XX0001.txt", "XX0001", truth.Y_res, truth.X_res)
        transferPointing(start, pointing, max_rms=None)[0].write(os.path.join(dir_path, config.platepar_name))

        dirs.append(dir_path)
        pointings.append(pointing)

    return dirs, pointings


@pytest.fixture(scope="module")
def nights(tmp_path_factory):
    """ The synthetic nights of a known distortion, with a wrong distortion in the platepars of the nights and in
        the starting platepar (see makeNights).

    Return:
        (config, truth, start, dirs, pointings): the configuration, the known distortion, the starting platepar
            (the wrong distortion), the directories and the true platepar of every night.
    """

    config = makeConfig()
    truth = makePlatepar()
    start = wrongDistortion(truth)
    start.mag_lev, start.vignetting_coeff = START_MAG_LEV, START_VIGNETTING
    dirs, pointings = makeNights(tmp_path_factory, config, truth, start, "night")

    return config, truth, start, dirs, pointings


@pytest.fixture(scope="module")
def fit(nights):
    """ The joint fit of the synthetic nights, one night held out. """

    config, truth, start, dirs, pointings = nights
    fitted, report = jointDistortionFit(dirs, start, config, distortion_type="radial7-odd",
                                        holdout=(N_NIGHTS, HELD_OUT), n_iter=2, chunk_step=1, nproc=4)

    return fitted, report


def test_transfer_onto_the_same_platepar():
    """ The pointing of a platepar carried over to itself doesn't change it. """

    pp = makePlatepar()
    transferred, rms = transferPointing(pp, pp)

    assert rms < 1e-4
    assert gridDifference(pp, transferred) < 1e-3
    assert abs(transferred.RA_d - pp.RA_d) < 1e-6
    assert abs(transferred.dec_d - pp.dec_d) < 1e-6


def test_transfer_recovers_a_pointing():
    """ The pointing of another night carried over to the same distortion is that night's pointing. """

    pp = makePlatepar()
    pointing = withPointing(pp, pp.JD + 10, 1.0, -0.5, 0.3, 0.002)

    # Start from the platepar with its own pointing: only the distortion is kept
    transferred, rms = transferPointing(pp, pointing)

    assert rms < 1e-3
    assert gridDifference(pointing, transferred) < 1e-2
    assert abs(transferred.F_scale/pointing.F_scale - 1) < 1e-6
    assert abs(transferred.pos_angle_ref - pointing.pos_angle_ref) < 1e-4


def test_transfer_onto_another_distortion():
    """ Carried over to a distortion with a different centre, the pointing puts the stars where the pointing
        platepar does, which copying the pointing parameters doesn't. """

    pp = makePlatepar()

    # The same lens with the distortion centre elsewhere, its own pointing fitted to the platepar
    other = copy.deepcopy(pp)
    for coeffs in (other.x_poly_fwd, other.x_poly_rev):
        coeffs[0] += 0.01
        coeffs[1] -= 0.01
    other, rms_models = transferPointing(other, pp)

    # Another night's pointing, carried over and copied
    pointing = withPointing(pp, pp.JD + 10, 1.0, -0.5, 0.3, 0.002)
    transferred, rms = transferPointing(other, pointing)
    copied = copy.deepcopy(other)
    for name in ('RA_d', 'dec_d', 'JD', 'Ho', 'pos_angle_ref', 'F_scale'):
        setattr(copied, name, getattr(pointing, name))

    # The transfer is as close as the two distortions allow (as on the night they were matched on), the copy is
    #   several times further off
    assert rms < 1.1*rms_models
    assert gridDifference(pointing, transferred) < 1.1*gridDifference(pp, other)
    assert gridDifference(pointing, copied) > 3*gridDifference(pointing, transferred)


def test_held_out_nights():
    """ Every N-th night from the K-th, or the nights of the given directories. """

    nights = [{'dir': 'night_{:d}'.format(n)} for n in range(10)]

    assert heldOutNights(nights, None) == set()
    assert heldOutNights(nights, (4, 1)) == {1, 5, 9}
    assert heldOutNights(nights, ['night_3', 'night_7']) == {3, 7}


def test_fit_recovers_the_distortion(nights, fit):
    """ The fitted distortion with the pointing of every night (also the held-out one) puts the stars where the
        known distortion does, much closer than the noise of the stars, while the starting one is far off. """

    config, truth, start, dirs, pointings = nights
    fitted, report = fit

    assert fitted.distortion_type == "radial7-odd"
    for pointing in pointings:
        assert gridDifference(pointing, transferPointing(start, pointing)[0]) > 3*NOISE_PX
        #   The largest difference is 0.006-0.043 px, depending on the noise and on the stars of the catalog
        assert gridDifference(pointing, transferPointing(fitted, pointing)[0]) < 0.6*NOISE_PX


def test_residuals_of_the_fit(nights, fit):
    """ After the fit the residuals of the stars of the fit are the noise, also in the corners. """

    config, truth, start, dirs, pointings = nights
    fitted, report = fit

    # The rms distance of the noise in both coordinates (arcsec)
    noise = np.sqrt(2)*NOISE_PX*3600/truth.F_scale

    first, last = report['iterations'][0], report['iterations'][-1]
    assert last['recalibrated'] == report['chunks']
    assert last['stats']['rms'] < 1.15*noise
    assert last['stats']['rms'] < first['stats']['rms']
    for dx, dy, n in last['stats']['corners'].values():
        assert np.hypot(dx, dy) < 0.5*noise

    # The photometry of the starting platepar is kept (the recalibration of the reference chunk fitted another
    #   zero point)
    assert fitted.vignetting_coeff == START_VIGNETTING
    assert fitted.mag_lev == START_MAG_LEV


def test_held_out_night_fits(nights, fit):
    """ The held-out night fits the fitted distortion to the noise, better than its own platepar. """

    config, truth, start, dirs, pointings = nights
    fitted, report = fit

    noise = np.sqrt(2)*NOISE_PX*3600/truth.F_scale

    assert report['held_out'] == [dirs[HELD_OUT]]
    held = report['held_out_stats']
    assert held['fitted']['recalibrated'] == N_CHUNKS
    assert held['fitted']['stats']['rms'] < 1.15*noise
    assert held['fitted']['stats']['rms'] < held['start']['stats']['rms']


class _Records(logging.Handler):
    """ Keeps the messages of a logger. """

    def __init__(self):
        logging.Handler.__init__(self, level=logging.DEBUG)
        self.messages = []

    def emit(self, record):
        self.messages.append(record.getMessage())


@pytest.fixture(scope="module")
def fit_poly(nights):
    """ The joint fit of the synthetic nights with another distortion type (poly3+radial5), without workers, with
        the messages of the log kept.

    Return:
        (fitted, report, messages, levels): the fitted platepar, the report, the messages of the log, and the level
            of the log before and after the fit.
    """

    config, truth, start, dirs, pointings = nights
    rms_log = logging.getLogger("rmslogger")
    previous_level = rms_log.level
    rms_log.setLevel(logging.INFO)
    records = _Records()
    rms_log.addHandler(records)
    try:
        fitted, report = jointDistortionFit(dirs, start, config, distortion_type="poly3+radial5", n_iter=1,
                                            chunk_step=1, nproc=1)
        levels = (logging.INFO, rms_log.level)
    finally:
        rms_log.removeHandler(records)
        rms_log.setLevel(previous_level)

    return fitted, report, records.messages, levels


def test_type_change_without_workers(nights, fit_poly):
    """ Another distortion type is fitted from no distortion and the change is logged; without workers the
        log keeps its level and every iteration is logged. """

    config, truth, start, dirs, pointings = nights
    fitted, report, messages, levels = fit_poly

    noise = np.sqrt(2)*NOISE_PX*3600/truth.F_scale

    # The new type fits the stars nearly to the noise (it can't describe the known distortion exactly)
    assert fitted.distortion_type == "poly3+radial5"
    assert report['distortion_type'] == "poly3+radial5"
    assert report['iterations'][-1]['stats']['rms'] < 1.2*noise
    for pointing in pointings:
        assert gridDifference(pointing, transferPointing(fitted, pointing)[0]) < 2*NOISE_PX

    # The change of the type and the iterations are logged, and the level of the log is the same after the fit
    assert any('changes from radial7-odd' in message for message in messages)
    assert any(message.startswith('Iteration 1') for message in messages)
    assert levels[0] == levels[1]

    # No data of the recalibration stays behind in this process
    assert not JointDistortionFit._worker_data


def test_cli_keeps_the_type_and_carries_the_pointing(nights, fit_poly, tmp_path, monkeypatch):
    """ The command line: without a type the one of the starting platepar is kept (not the config's), and the
        result is written with the pointing of the given platepar. """

    config, truth, start, dirs, pointings = nights
    fitted_poly = fit_poly[0]

    # The starting platepar of another type than the config's
    config = copy.deepcopy(config)
    config.platepar_distortion_type = "radial7-odd"
    monkeypatch.setattr(cr, "loadConfigFromDirectory", lambda *args: config)
    start_path = str(tmp_path/"start.cal")
    fitted_poly.write(start_path)

    out_path = str(tmp_path/"joint.cal")
    pointing_path = os.path.join(dirs[1], config.platepar_name)
    code = JointDistortionFit.main(dirs + ['-p', start_path, '-o', out_path, '--iter', '1', '--nproc', '2',
                                           '--holdout', '4:3', '--pointing', pointing_path, '--noqc'])
    assert code == 0
    assert os.path.isfile(os.path.join(str(tmp_path), "joint_report.txt"))

    # The type is kept, and the platepar has the pointing of the night (the reference chunk is of another night)
    written = readPlatepar(out_path, True)
    assert written.distortion_type == "poly3+radial5"
    #   The largest difference is 0.13-0.22 px, depending on the noise and on the stars of the catalog
    assert gridDifference(pointings[1], written) < 3*NOISE_PX
    assert written.vignetting_coeff == fitted_poly.vignetting_coeff


def test_cli_stops_on_unreadable_platepars(nights, tmp_path, monkeypatch):
    """ A starting platepar or a platepar of the pointing which can't be read stops the command line with an
        error, before anything is written; so does a number of iterations below 1. """

    config, truth, start, dirs, pointings = nights
    monkeypatch.setattr(cr, "loadConfigFromDirectory", lambda *args: config)
    start_path = str(tmp_path/"start.cal")
    start.write(start_path)
    out_path = str(tmp_path/"joint.cal")

    assert JointDistortionFit.main(dirs + ['-p', str(tmp_path/"missing.cal"), '-o', out_path]) == 1
    assert JointDistortionFit.main(dirs + ['-p', start_path, '-o', out_path, '--pointing',
                                           str(tmp_path/"missing.cal")]) == 1
    assert not os.path.exists(out_path)

    with pytest.raises(SystemExit) as e:
        JointDistortionFit.main(dirs + ['-p', start_path, '-o', out_path, '--iter', '0'])
    assert e.value.code != 0


def test_unreadable_platepars(nights, tmp_path):
    """ Platepars which can't be read or describe no image are none, a night with one starts from the starting
        platepar, and the pointing isn't carried over from a broken platepar or between different cameras. """

    config, truth, start, dirs, pointings = nights

    # A file which isn't a platepar, and a platepar without a scale
    garbage = tmp_path/"garbage.cal"
    garbage.write_text("not a platepar\n")
    assert readPlatepar(str(garbage), True) is None
    assert readPlatepar(str(tmp_path/"missing.cal"), True) is None
    no_scale = json.loads(start.jsonStr())
    no_scale['F_scale'] = -1.0
    (tmp_path/"no_scale.cal").write_text(json.dumps(no_scale))
    assert readPlatepar(str(tmp_path/"no_scale.cal"), True) is None

    # A night with a platepar which can't be read is used without it
    night_dir = tmp_path/"night"
    shutil.copytree(dirs[0], str(night_dir))
    shutil.copy(str(garbage), str(night_dir/config.platepar_name))
    nights_read = readNights([str(night_dir)], config)
    assert len(nights_read) == 1
    assert nights_read[0]['platepar'] is None

    # The pointing isn't carried over from a platepar without a scale, nor to a lens without the distortion
    broken = copy.deepcopy(start)
    broken.F_scale = -1.58
    with pytest.raises(ValueError):
        transferPointing(start, broken)
    no_distortion = copy.deepcopy(truth)
    no_distortion.resetDistortionParameters()
    with pytest.raises(ValueError):
        transferPointing(no_distortion, truth)
    assert transferPointing(no_distortion, truth, max_rms=None)[1] > 1.0


def test_failures(nights, tmp_path, caplog):
    """ No fit without iterations or without usable chunks; the nights whose stars are all below the minimum SNR
        are left out with a warning. """

    config, truth, start, dirs, pointings = nights

    with pytest.raises(ValueError):
        jointDistortionFit(dirs, start, config, n_iter=0)

    # Too few stars in every chunk
    few = copy.deepcopy(config)
    few.ff_min_stars = 100000
    with pytest.raises(ValueError):
        jointDistortionFit(dirs, start, few, n_iter=1, nproc=1)

    # The SNR of all stars (50) below the minimum of their CALSTARS files (the older version, without the SNR
    #   header line): no night is used, and the warning says why
    with caplog.at_level(logging.WARNING, logger="rmslogger"):
        assert readNights(dirs, config, snr_min=60, snr_min_v1=60) == []
        with pytest.raises(ValueError):
            jointDistortionFit(dirs, start, config, n_iter=1, snr_min=60, snr_min_v1=60, nproc=1)
    assert any('SNR >= 60.0' in record.getMessage() for record in caplog.records)


def test_snr_min_by_the_version_of_the_calstars(nights, tmp_path):
    """ The minimum SNR of a night is the one of the version of its CALSTARS files: the S/N against the sky (with
        the SNR header line) takes snr_min, the older S/N of the CCD equation takes snr_min_v1. """

    config, truth, start, dirs, pointings = nights

    # The stars of a night (all of SNR 50), written in an older file and in a file with the S/N against the sky
    star_list, _ = CALSTARS.readCALSTARS(dirs[0], "CALSTARS_XX0001.txt")
    dir_v1 = str(tmp_path/"night_v1")
    dir_v2 = str(tmp_path/"night_v2")
    os.makedirs(dir_v1)
    os.makedirs(dir_v2)
    CALSTARS.writeCALSTARS(star_list, dir_v1, "CALSTARS_XX0001.txt", "XX0001", truth.Y_res, truth.X_res)
    CALSTARS.writeCALSTARS(star_list, dir_v2, "CALSTARS_XX0001.txt", "XX0001", truth.Y_res, truth.X_res,
                           snr_noise={'noise_factor': 2.0, 'flux_floor': 0.05})
    assert JointDistortionFit.calstarsSNRVersion(dir_v1) == 1
    assert JointDistortionFit.calstarsSNRVersion(dir_v2) == CALSTARS.SNR_VERSION

    # A minimum of 60 on the new scale and 40 on the old one keeps the older night only, and the other way round
    kept = readNights([dir_v1, dir_v2], config, snr_min=60, snr_min_v1=40)
    assert [night['dir'] for night in kept] == [dir_v1]
    assert kept[0]['snr_min'] == 40
    kept = readNights([dir_v1, dir_v2], config, snr_min=40, snr_min_v1=60)
    assert [night['dir'] for night in kept] == [dir_v2]
    assert kept[0]['snr_min'] == 40

    # Neither night kept: the error gives both minimums
    with pytest.raises(ValueError, match=r"SNR >= 60.0, >= 70.0 in older CALSTARS files"):
        jointDistortionFit([dir_v1, dir_v2], start, config, snr_min=60, snr_min_v1=70, nproc=1)

    # The report gives the minimum of the nights with older files
    report = {'distortion_type': 'radial3-odd', 'nights': [dir_v1, dir_v2], 'held_out': [], 'chunks': 10,
              'match_radius': 1.0, 'lim_mag': 6.0, 'snr_min': 15.0, 'snr_min_v1': 10.0,
              'snr_min_nights': [10.0, 15.0], 'iterations': [{'iteration': 0, 'stats': None, 'recalibrated': 0}],
              'night_stats': []}
    header = JointDistortionFit.formatReport(report).split('\n')[1]
    assert 'SNR >= 15.0 (10.0 for 1 nights with older CALSTARS files)' in header


class KillsItsProcess(object):
    """ A platepar which kills the process it is recalibrated in, as the system does when the memory is full. """

    def __getattr__(self, name):
        if name.startswith('__'):
            raise AttributeError(name)
        os.kill(os.getpid(), signal.SIGKILL)


class NeverDone(object):
    """ A platepar whose recalibration never ends. """

    def __getattr__(self, name):
        if name.startswith('__'):
            raise AttributeError(name)
        time.sleep(600)


def _brokenTasks(platepar, config, n=4):
    """ Tasks of the recalibration (see recalibrateChunks) with the given object as the platepar of all of them, and
        the data of the workers. """

    jd = date2JD(2026, 11, 5, 2, 0, 0)
    tasks = [(k, platepar, chunkName(jd), jd, np.ones((20, 8)), 256) for k in range(n)]

    return tasks, (np.zeros((1, 3)), np.zeros((1, 3)), config, 1.0, LIM_MAG, None)


@pytest.mark.parametrize("method", ['fork', 'forkserver'])
def test_killed_worker_ends_the_recalibration(monkeypatch, method):
    """ When a process of the recalibration is killed (e.g. by the system, when a small computer runs out of memory),
        the fit ends with an error instead of waiting for its results forever. """

    monkeypatch.setattr(JointDistortionFit, 'multiprocessing', multiprocessing.get_context(method))
    tasks, data = _brokenTasks(KillsItsProcess(), makeConfig())

    start = time.time()
    with pytest.raises(RuntimeError, match="ended without its results"):
        JointDistortionFit.recalibrateChunks(tasks, data, nproc=2)
    assert time.time() - start < 60
    assert not [p for p in multiprocessing.active_children() if p.name == 'Recalibration']


def test_recalibration_given_up_by_the_stop_check(nights):
    """ The check which is given to the fit ends it at once, also while its processes are busy, and none of them is
        left running. """

    config = makeConfig()

    def _late(calls, n):
        """ A check which gives up at its n-th call. """
        def _check():
            calls.append(time.time())
            if len(calls) >= n:
                raise RuntimeError("no time left")
        return _check

    # In parallel, with processes which never end by themselves
    calls = []
    tasks, data = _brokenTasks(NeverDone(), config)
    with pytest.raises(RuntimeError, match="no time left"):
        JointDistortionFit.recalibrateChunks(tasks, data, nproc=2, stop_check=_late(calls, 3))
    assert calls[-1] - calls[0] < 60
    assert not [p for p in multiprocessing.active_children() if p.name == 'Recalibration']

    # In this process, between two chunks. The log is as loud as before
    level = logging.getLogger("rmslogger").level
    config, _, start, dirs, _ = nights
    calls = []
    with pytest.raises(RuntimeError, match="no time left"):
        jointDistortionFit(dirs, start, config, n_iter=1, chunk_step=1, nproc=1, stop_check=_late(calls, 5))
    assert len(calls) == 5
    assert logging.getLogger("rmslogger").level == level
    assert not JointDistortionFit._worker_data


def test_recalibration_the_same_with_and_without_workers(nights):
    """ The recalibrated chunks don't depend on the number of processes. """

    config, _, start, dirs, _ = nights
    chunks = JointDistortionFit.readChunks(dirs[0], config)
    tasks = [(k, start, chunk[0], chunk[1], chunk[2], chunk[3]) for k, chunk in enumerate(chunks)]
    catalog_stars = loadCatalogStars(config, 5.0, jd=chunks[0][1])
    data = (catalog_stars, catalog_stars, config, 3.0, 5.0, None)

    alone, parallel = [JointDistortionFit.recalibrateChunks(tasks, data, nproc=nproc) for nproc in (1, 2)]
    assert sorted(alone) == sorted(parallel) == [task[0] for task in tasks]
    for key, (platepar, matched) in alone.items():
        assert len(matched) and np.array_equal(matched, parallel[key][1])
        assert platepar.RA_d == parallel[key][0].RA_d


def test_held_out_numpy_and_missing_dirs(caplog):
    """ The held-out nights take numpy integers, and directories which are not among the nights are reported. """

    nights = [{'dir': 'night_{:d}'.format(n)} for n in range(10)]

    assert heldOutNights(nights, (np.int64(4), np.int64(1))) == {1, 5, 9}
    with caplog.at_level(logging.WARNING, logger="rmslogger"):
        assert heldOutNights(nights, ['night_3', 'elsewhere']) == {3}
    assert any('elsewhere' in record.getMessage() for record in caplog.records)


def test_match_stars_one_to_one_and_isolated():
    """ A star is matched only to an isolated catalog star within the match radius, which no other star matches. """

    pp = makePlatepar()
    jd = pp.JD

    # Catalog stars at chosen image positions: an isolated one, a close pair, one which two stars are near, and one
    #   too far from its star
    cat_xy = np.array([[400.0, 300.0], [700.0, 400.0], [702.0, 400.0], [900.0, 200.0], [500.0, 500.0]])
    _, ra, dec, _ = xyToRaDecPP(np.full(len(cat_xy), jd), cat_xy[:, 0], cat_xy[:, 1], np.ones(len(cat_xy)), pp,
                                extinction_correction=False, jd_time=True)
    catalog_stars = np.column_stack([ra, dec, np.full(len(cat_xy), 3.0)])
    x_cat, y_cat = raDecToXYPP(np.array(ra), np.array(dec), jd, pp)

    # The stars (CALSTARS rows: y, x, intensity, amplitude, FWHM, background, SNR, saturated)
    star_xy = [(x_cat[0] + 0.2, y_cat[0]), (x_cat[1], y_cat[1]), (x_cat[3] + 0.2, y_cat[3]),
               (x_cat[3] - 0.2, y_cat[3]), (x_cat[4] + 1.5, y_cat[4])]
    stars = np.array([[y, x, 1000, 100, 2.5, 10, 50, 0] for x, y in star_xy], dtype=np.float64)

    matched = matchStars(pp, jd, stars, catalog_stars, 1.0, 6.0)

    # Only the isolated catalog star is matched, to its star
    assert len(matched) == 1
    assert np.allclose(matched[0, :2], star_xy[0])
    assert np.allclose(matched[0, 4:6], catalog_stars[0, :2])
    assert np.allclose(matched[0, 7:9], [x_cat[0], y_cat[0]])


def test_residual_stats():
    """ The residual statistics: distances, the radial component (outwards positive), zones and corners. """

    # Stars (x, y) with their catalog stars (x, y) on a 100x100 image at 2 arcsec/px: one right of the centre
    #   moved outwards, one left of the centre moved the same way (inwards), one in the top left corner moved up
    stars = [(90, 50, 89, 50), (10, 50, 9, 50), (5, 5, 5, 6)]
    matched = np.zeros((len(stars), 9))
    for i, (x, y, x_cat, y_cat) in enumerate(stars):
        matched[i, [0, 1, 7, 8]] = x, y, x_cat, y_cat
    stats = residualStats(matched, np.full(len(stars), 2.0), 100, 100)

    assert stats['n'] == 3
    assert np.isclose(stats['median'], 2.0)
    assert np.isclose(stats['rms'], 2.0)

    # The two stars at 40 px from the centre cancel in the radial mean, the corner star is moved up, so outwards
    #   by its share along the diagonal
    ring = [r for r in stats['radial'] if r[0] <= 40 < r[1]][0]
    assert ring[3] == 2 and np.isclose(ring[2], 0.0)
    corner_ring = [r for r in stats['radial'] if r[0] <= np.hypot(45, 45) < r[1]][0]
    assert corner_ring[3] == 1 and np.isclose(corner_ring[2], 2.0/np.sqrt(2))

    # The zones (rows from the top) and the corners
    assert stats['zones'][1][2] == (2.0, 0.0, 1)
    assert stats['zones'][1][0] == (2.0, 0.0, 1)
    assert stats['zones'][0][0] == (0.0, -2.0, 1)
    assert stats['corners']['TL'] == (0.0, -2.0, 1)
    assert stats['corners']['BR'][2] == 0 and np.isnan(stats['corners']['BR'][0])

    assert residualStats(np.zeros((0, 9)), np.zeros(0), 100, 100) is None


def test_warning_when_the_fit_gets_worse(caplog):
    """ A final distortion whose residuals are clearly larger than an earlier one's is reported. """

    def _iterations(values):
        return [{'stats': {'rms': value}} for value in values]

    with caplog.at_level(logging.WARNING, logger="rmslogger"):
        assert JointDistortionFit._warnIfWorse(_iterations([5.0, 4.0, 4.5]))
        assert not JointDistortionFit._warnIfWorse(_iterations([5.0, 4.0, 4.02]))


# The decentering of the known distortion of the decentering tests (p1, p2, p3, p4 of the sky to image mapping),
#   which moves the stars by up to about 0.9 px after the pointing is fitted, and the nights, chunks and noise (px)
#   of its synthetic nights (a smaller noise, as the asymmetry correction takes up a part of the decentering)
DECENTERING = [0.0002, -0.00015, 0.0001, 0.0]
DECENTERED_NIGHTS = 4
DECENTERED_CHUNKS = 2
DECENTERED_NOISE = 0.05


@pytest.fixture(scope="module")
def decentered_nights(tmp_path_factory):
    """ The synthetic nights of a known distortion with the decentering correction, the platepars of the nights and
        the starting platepar without it (the same distortion otherwise).

    Return:
        (config, truth, start, dirs, pointings): as the nights fixture.
    """

    config = makeConfig()
    truth = makePlatepar()
    truth.remapCoeffsForFlagChange('decentering_corr', True)
    truth.x_poly_rev[-4:] = DECENTERING
    start = makePlatepar()
    dirs, pointings = makeNights(tmp_path_factory, config, truth, start, "decentered", n_nights=DECENTERED_NIGHTS,
                                 n_chunks=DECENTERED_CHUNKS, noise=DECENTERED_NOISE)

    return config, truth, start, dirs, pointings


@pytest.fixture(scope="module")
def decentering_on(decentered_nights):
    """ The joint fit of the decentered nights with the decentering correction switched on. """

    config, truth, start, dirs, pointings = decentered_nights

    return jointDistortionFit(dirs, start, config, n_iter=2, chunk_step=1, nproc=4, decentering=True)[0]


def decenteringCoeffsClose(coeffs):
    """ Whether fitted decentering coefficients are those of the known distortion: p1 and p3 within 20%, p2 within
        30%, p4 near zero (the radial terms and the asymmetry correction take up a part of the decentering, so the
        coefficients are not exactly those of the known distortion even when the stars are fitted to the noise).

    Arguments:
        coeffs: [list] Fitted p1, p2, p3, p4.

    Return:
        [bool] True if they are close.
    """

    p1, p2, p3, p4 = coeffs
    return (abs(p1/DECENTERING[0] - 1) < 0.2) and (abs(p3/DECENTERING[2] - 1) < 0.2) \
        and (abs(p2/DECENTERING[1] - 1) < 0.3) and (abs(p4) < 0.1*DECENTERING[0])


def test_decentering_switched_on_recovers_it(decentered_nights, decentering_on):
    """ Switched on, the decentering correction is fitted: its coefficients are those of the known distortion and
        the fitted distortion puts the stars where the known one does, much closer than the noise. """

    config, truth, start, dirs, pointings = decentered_nights
    fitted = decentering_on

    assert fitted.decentering_corr and (fitted.distortion_type == "radial7-odd")
    assert decenteringCoeffsClose(fitted.x_poly_rev[-4:])
    for pointing in pointings:
        assert gridDifference(pointing, transferPointing(start, pointing, max_rms=None)[0]) > 10*DECENTERED_NOISE
        assert gridDifference(pointing, transferPointing(fitted, pointing)[0]) < 0.5*DECENTERED_NOISE


def test_decentering_kept_off_by_default(decentered_nights, decentering_on):
    """ Not asked for, the decentering correction stays off as in the starting platepar. Without it the radial
        distortion and its asymmetry correction take up most of the decentering, but leave several times more
        than the fit with it. """

    config, truth, start, dirs, pointings = decentered_nights
    fitted = jointDistortionFit(dirs, start, config, n_iter=1, chunk_step=1, nproc=4)[0]

    assert not fitted.decentering_corr
    assert fitted.poly_length == start.poly_length
    for pointing in pointings:
        assert gridDifference(pointing, transferPointing(fitted, pointing)[0]) \
            > 2*gridDifference(pointing, transferPointing(decentering_on, pointing)[0])


def test_decentering_kept_on_by_default(decentered_nights, decentering_on):
    """ Not asked for, the decentering correction of a starting platepar which has it stays on and is refitted. """

    config, truth, start, dirs, pointings = decentered_nights
    fitted = jointDistortionFit(dirs, decentering_on, config, n_iter=1, chunk_step=1, nproc=4)[0]

    assert fitted.decentering_corr
    assert decenteringCoeffsClose(fitted.x_poly_rev[-4:])


def test_decentering_switched_off_from_the_command_line(decentered_nights, decentering_on, tmp_path, monkeypatch):
    """ Switched off on the command line, the decentering coefficients are dropped from the fitted platepar. """

    config, truth, start, dirs, pointings = decentered_nights
    monkeypatch.setattr(cr, "loadConfigFromDirectory", lambda *args: config)
    start_path, out_path = str(tmp_path/"start.cal"), str(tmp_path/"joint.cal")
    decentering_on.write(start_path)

    assert JointDistortionFit.main(dirs + ['-p', start_path, '-o', out_path, '--iter', '1', '--step', '2',
                                           '--nproc', '4', '--decentering', 'off', '--noqc']) == 0
    written = readPlatepar(out_path, True)
    assert not written.decentering_corr
    assert written.poly_length == start.poly_length
    assert len(written.x_poly_rev) == start.poly_length


def test_decentering_switched_on_with_a_type_change_from_the_command_line(nights, fit_poly, tmp_path,
                                                                         monkeypatch):
    """ On the command line, a type change with the decentering correction switched on fits the new radial type
        with the correction (from no distortion), from a starting platepar of a polynomial type. """

    config, truth, start, dirs, pointings = nights
    monkeypatch.setattr(cr, "loadConfigFromDirectory", lambda *args: config)
    start_path, out_path = str(tmp_path/"start.cal"), str(tmp_path/"joint.cal")
    fit_poly[0].write(start_path)

    assert JointDistortionFit.main(dirs + ['-p', start_path, '-o', out_path, '--iter', '2', '--step', '2',
                                           '--nproc', '4', '-t', 'radial7-odd', '--decentering', 'on', '--noqc']) == 0
    written = readPlatepar(out_path, True)
    assert written.distortion_type == "radial7-odd"
    assert written.decentering_corr
    assert len(written.x_poly_rev) == written.poly_length == start.poly_length + 4


def test_decentering_with_a_polynomial_type_fails(nights, fit_poly, tmp_path, monkeypatch):
    """ The decentering correction exists only for the radial types: switched on with a polynomial type the fit
        fails before it starts, the command line with an error. """

    config, truth, start, dirs, pointings = nights

    with pytest.raises(ValueError):
        jointDistortionFit(dirs, fit_poly[0], config, decentering=True)
    with pytest.raises(ValueError):
        jointDistortionFit(dirs, start, config, distortion_type="poly3+radial5", decentering=True)

    monkeypatch.setattr(cr, "loadConfigFromDirectory", lambda *args: config)
    start_path, out_path = str(tmp_path/"start.cal"), str(tmp_path/"joint.cal")
    start.write(start_path)
    assert JointDistortionFit.main(dirs + ['-p', start_path, '-o', out_path, '-t', 'poly3+radial5',
                                           '--decentering', 'on']) == 1
    assert not os.path.exists(out_path)



# The limits of the quality control for the few chunks of the synthetic nights
SMALL_QC = {'min_chunks': 3, 'min_held_chunks': 1, 'min_zone_stars': 0, 'judge_min_chunks': 1}


@pytest.fixture(scope="module")
def fit_held_chunks(nights):
    """ The joint fit of the synthetic nights with the middle chunk of every night held out (and no night held
        out), with the quality control for few chunks. """

    config, truth, start, dirs, pointings = nights

    # The synthetic stars have neither vignetting nor extinction, which the judgement of the photometry would see
    start = copy.deepcopy(start)
    start.vignetting_coeff = 0.0
    start.extinction_scale = 0.0

    return jointDistortionFit(dirs, start, config, distortion_type="radial7-odd", n_iter=3, max_iter=8,
                              chunk_step=1, nproc=4, holdout_chunks=N_CHUNKS, qc_options=SMALL_QC)


def test_held_out_chunks_of_the_nights_of_the_fit(nights, fit_held_chunks):
    """ Every N-th chunk of the nights of the fit is held out: the middle chunk of every night, judged with the
        starting platepars and with the fitted distortion, which is better on them. """

    config, truth, start, dirs, pointings = nights
    fitted, report = fit_held_chunks

    noise = np.sqrt(2)*NOISE_PX*3600/truth.F_scale

    assert report['held_out'] == []
    assert report['chunks'] == N_NIGHTS*(N_CHUNKS - 1)
    assert report['held_chunks'] == N_NIGHTS
    held = report['held_out_stats']
    assert [night[0] for night in held['fitted']['nights']] == dirs
    assert held['fitted']['recalibrated'] == N_NIGHTS
    assert held['fitted']['stats']['rms'] < 1.2*noise
    assert held['fitted']['stats']['rms'] < held['start']['stats']['rms']

    # Every chunk is in the fit or held out, never both
    with pytest.raises(ValueError):
        jointDistortionFit(dirs, start, config, holdout_chunks=1)


def test_held_out_chunks_logged_after_the_chunk_limit(nights, caplog):
    """ With a limit on the number of chunks, the log counts the held-out chunks of the nights of the fit among the
        held-out chunks which are kept, never more than the kept ones. """

    config, truth, start, dirs, pointings = nights
    start = copy.deepcopy(start)
    start.vignetting_coeff = 0.0
    start.extinction_scale = 0.0

    # The middle chunk of every night held out (one per night), at most 2 of them kept
    with caplog.at_level(logging.INFO, logger="rmslogger"):
        fitted, report = jointDistortionFit(dirs, start, config, distortion_type="radial7-odd", n_iter=1,
                                            chunk_step=1, nproc=1, holdout_chunks=N_CHUNKS, max_chunks=2,
                                            qc_options=SMALL_QC)

    assert report['held_chunks'] == 2
    lines = [record.getMessage() for record in caplog.records if 'chunks in the fit' in record.getMessage()]
    assert lines and lines[0].endswith("2 held out (2 of them from the nights of the fit)")


def test_chunks_held_out_by_name(nights):
    """ The chunks named in holdout_names are held out of the nights of the fit, as every N-th chunk is. """

    config, truth, start, dirs, pointings = nights
    start = copy.deepcopy(start)
    start.vignetting_coeff = 0.0
    start.extinction_scale = 0.0

    # The middle chunk of every night, by name
    names = [JointDistortionFit.readChunks(dir_path, config)[N_CHUNKS//2][0] for dir_path in dirs]
    fitted, report = jointDistortionFit(dirs, start, config, distortion_type="radial7-odd", n_iter=1, chunk_step=1,
                                        nproc=4, holdout_names=names, qc_options=SMALL_QC)

    assert report['held_out'] == []
    assert report['chunks'] == N_NIGHTS*(N_CHUNKS - 1)
    assert report['held_chunks'] == N_NIGHTS


def test_quality_control_accepts_a_good_fit(fit_held_chunks):
    """ A fit which recovers the distortion meets every check of the quality control, and the report lists them;
        the mapping converged, without more fits than asked for. """

    fitted, report = fit_held_chunks

    qc = report['qc']
    assert qc['ok'], qc
    names = [check['name'] for check in qc['checks']]
    for name in ('chunks of the fit', 'held-out chunks', 'held-out stars not worse', 'no held-out zone worse',
                 'worst held-out zone not worse',
                 'judged on the held-out chunks', 'converged', 'few outlier chunks',
                 'change from the starting platepar', 'no fold-over', 'forward and reverse agree'):
        assert name in names
    assert report['iterations'][-2]['change_px'][0] < QC_DEFAULTS['max_change_px']
    assert len(report['iterations']) == 3 + 1
    assert 'Quality control: OK' in JointDistortionFit.formatReport(report)


def _failed(fitted, start, report, config, **options):
    """ The names of the failed checks of the quality control with the given limits (judgement off). """

    limits = dict(QC_DEFAULTS, judge=False, **SMALL_QC)
    limits.update(options)

    return qualityControl(fitted, start, report, config, limits)['failed']


def test_quality_control_failures(nights, fit_held_chunks, monkeypatch):
    """ Every check fails when its condition isn't met: too few chunks or stars in a zone, worse held-out stars or
        zones, no convergence, many outlier chunks, a mapping far from the start, no held-out stars. """

    config, truth, start, dirs, pointings = nights
    fitted, report = fit_held_chunks

    assert _failed(fitted, start, report, config) == []

    # Too few chunks, held-out chunks, stars in a zone; too few hours or too short a night
    assert _failed(fitted, start, report, config, min_chunks=1000) == ['chunks of the fit']
    assert _failed(fitted, start, report, config, min_held_chunks=1000) == ['held-out chunks']
    assert 'stars in every zone and corner' in _failed(fitted, start, report, config, min_zone_stars=10**6)
    assert qualityControl(fitted, start, report, config, dict(QC_DEFAULTS, judge=False, min_hours=2.0,
                                                              min_span_hours=4.0, **SMALL_QC),
                          clear_hours=1.0, longest_span_hours=3.0)['failed'] == ['hours of clear sky',
                                                                                 'span of the night']

    # The held-out stars worse than with the starting platepars, overall and in the central zone
    worse = copy.deepcopy(report)
    after = worse['held_out_stats']['fitted']['stats']
    after['median'] *= 10
    after['zones'][1][1] = (500.0, 500.0, 100)
    failed = _failed(fitted, start, worse, config)
    assert 'held-out stars not worse' in failed and 'no held-out zone worse' in failed
    assert 'worst held-out zone not worse' in failed

    # Without held-out stars
    no_held = copy.deepcopy(report)
    no_held.pop('held_out_stats')
    assert set(_failed(fitted, start, no_held, config)) == {'held-out chunks', 'held-out stars not worse'}

    # No held-out zone with enough stars to compare
    failed = _failed(fitted, start, report, config, min_zone_stars=10**6)
    assert 'no held-out zone worse' in failed and 'worst held-out zone not worse' in failed

    # Not converged, or many outlier chunks
    unconverged = copy.deepcopy(report)
    unconverged['iterations'][-2]['change_px'] = (1.0, 2.0)
    assert _failed(fitted, start, unconverged, config) == ['converged']
    outliers = copy.deepcopy(report)
    outliers['iterations'][-1]['outlier_chunks'] = report['chunks']
    assert _failed(fitted, start, outliers, config) == ['few outlier chunks']

    # A mapping far from the starting platepar's
    assert _failed(fitted, start, report, config, max_model_change_diag=1e-6) == ['change from the starting platepar']

    # The two directions of the mapping disagree by more than the limit, which is accepted only if those of the
    #   starting platepar don't agree better, and never by more than a few pixels
    for start_px, fitted_px, failed in ((3.0, 2.0, []), (1.0, 2.0, ['forward and reverse agree']),
                                        (30.0, 4.9, []), (30.0, 5.1, ['forward and reverse agree']),
                                        (np.inf, 0.4, []), (np.inf, 2.0, ['forward and reverse agree']),
                                        (np.inf, np.inf, ['forward and reverse agree'])):
        roundtrips = {id(start): start_px, id(fitted): fitted_px}
        monkeypatch.setattr(JointDistortionFit, 'modelSanity', lambda platepar: (0, roundtrips[id(platepar)]))
        assert _failed(fitted, start, report, config) == failed


def test_start_far_off_is_refitted(tmp_path_factory):
    """ A camera whose platepar is far off gets the right distortion: the fitted distortion differs from the
        platepars of the nights by more than the limit of the transfer of a pointing, which doesn't stop the fit
        (such a platepar needs the fit the most). At first only the stars near the centre match, so it takes more
        fits than usual, which are made because the mapping still changes. """

    # Fewer stars than in the other nights, for the time of the test
    config, truth = makeConfig(), makePlatepar()
    config.catalog_mag_limit = 5.0
    start = wrongDistortion(truth, corner_px=FAR_OFF_PX)
    start.vignetting_coeff = 0.0
    start.extinction_scale = 0.0
    dirs, pointings = makeNights(tmp_path_factory, config, truth, start, "far_off", n_nights=3)

    # The true distortion is too far from the platepars for a transfer with the limit
    assert transferPointing(truth, start, max_rms=None)[1] > TRANSFER_MAX_RMS
    with pytest.raises(ValueError):
        transferPointing(truth, start)

    fitted, report = jointDistortionFit(dirs, start, config, n_iter=3, max_iter=8, chunk_step=1, nproc=4,
                                        holdout_chunks=N_CHUNKS, qc_options=SMALL_QC)

    # The last round only recalibrates the chunks with the final distortion
    assert 3 < len(report['iterations']) - 1 <= 8
    assert report['qc']['ok'], report['qc']
    for pointing in pointings:
        assert gridDifference(pointing, transferPointing(fitted, pointing)[0]) < 2*NOISE_PX


def cornerMask(*corners):
    """ A mask image of the camera with the given corners (names of CORNER_NAMES) masked, a little more than the
        corners of the statistics of the residuals. """

    mask = np.full((720, 1280), 255, dtype=np.uint8)
    for name in corners:
        rows = slice(0, 150) if name[0] == 'T' else slice(-150, None)
        columns = slice(0, 250) if name[1] == 'L' else slice(-250, None)
        mask[rows, columns] = 0

    return mask


def test_open_zones():
    """ The zones and corners which can have stars: all of them without a mask or with a mask of another size, not
        the corner behind a tree (the zone of the grid around it is still mostly open), none of a masked image. """

    pp = makePlatepar()
    n_zones = ZONE_GRID**2

    def _opened(mask):
        return JointDistortionFit._openZones(ac._usableArea(mask, pp, 0))

    everything = [True]*(n_zones + len(CORNER_NAMES))
    assert _opened(None) == everything
    assert _opened(cornerMask()) == everything
    assert _opened(np.zeros((576, 720), dtype=np.uint8)) == everything

    for name in CORNER_NAMES:
        opened = _opened(cornerMask(name))
        assert opened[:n_zones] == everything[:n_zones]
        assert opened[n_zones:] == [corner != name for corner in CORNER_NAMES]

    assert not any(_opened(np.zeros((720, 1280), dtype=np.uint8)))


def test_masked_corner_needs_no_stars(nights, fit_held_chunks):
    """ A corner without stars fails the quality control if it is open, and doesn't if it is masked: a camera with a
        tree in a corner can be refitted. """

    config, truth, start, dirs, pointings = nights
    fitted, report = fit_held_chunks

    # No stars in the bottom right corner
    report = copy.deepcopy(report)
    report['iterations'][-1]['stats']['corners']['BR'] = (np.nan, np.nan, 0)

    limits = dict(QC_DEFAULTS, judge=False)
    limits.update(SMALL_QC, min_zone_stars=1)
    for mask, failed in ((None, True), (cornerMask('TL'), True), (cornerMask('BR'), False),
                         (np.zeros((720, 1280), dtype=np.uint8), True)):
        qc = qualityControl(fitted, start, report, config, limits, mask=mask)
        assert ('stars in every zone and corner' in qc['failed']) == failed, qc


def test_change_behind_the_mask_does_not_count(nights, fit_held_chunks):
    """ Platepars are compared only where the image isn't masked: a starting platepar which is wrong far from the
        centre differs less from the right one if the sides of the image are masked, so the quality control accepts a
        fit which changed the mapping a lot only behind the mask. An image which is masked almost completely is
        compared as a whole. """

    config, truth, start, dirs, pointings = nights
    fitted, report = fit_held_chunks
    far_off = wrongDistortion(truth, corner_px=FAR_OFF_PX)
    mask = np.full((720, 1280), 255, dtype=np.uint8)
    mask[:, :250] = 0
    mask[:, -250:] = 0
    usable_px = ac._usableArea(mask, truth, 0)

    rms, change = mappingDifference(truth, far_off, max_radius=MODEL_CHECK_RADIUS)
    rms_open, change_open = mappingDifference(truth, far_off, usable_px=usable_px, max_radius=MODEL_CHECK_RADIUS)
    assert (rms_open < 0.85*rms) and (change_open < 0.85*change)
    assert transferPointing(truth, far_off, max_rms=None, usable_px=usable_px)[1] == pytest.approx(rms_open/np.sqrt(2))
    assert mappingDifference(truth, far_off, usable_px=np.zeros((720, 1280), dtype=bool),
                             max_radius=MODEL_CHECK_RADIUS) == (rms, change)

    # The limit of the change between the two
    limits = dict(QC_DEFAULTS, judge=False)
    limits.update(SMALL_QC, max_model_change_diag=(change + change_open)/2/np.hypot(1280, 720))
    for mask_img, failed in ((None, ['change from the starting platepar']), (mask, [])):
        assert qualityControl(truth, far_off, report, config, limits, mask=mask_img)['failed'] == failed


def test_change_in_the_outermost_corners_does_not_count(nights, fit_held_chunks):
    """ A first platepar from a few images can be far off in the outermost corners, where it had no stars: the quality
        control accepts a fit which changed the mapping a lot only there, and refuses one which changed it by more
        than the limit in the rest of the image. """

    config, truth, start, dirs, pointings = nights
    fitted, report = fit_held_chunks
    far_off = wrongDistortion(truth, corner_px=FAR_OFF_PX)

    # The change is the largest in the corners
    _, change = mappingDifference(truth, far_off)
    _, change_inner = mappingDifference(truth, far_off, max_radius=MODEL_CHECK_RADIUS)
    assert change_inner < 0.85*change

    # If only the outermost corners are open, they are compared
    y, x = np.mgrid[0:720, 0:1280]
    corners_px = np.hypot(x - 640, y - 360) > MODEL_CHECK_RADIUS*np.hypot(640, 360)
    assert mappingDifference(truth, far_off, usable_px=corners_px, max_radius=MODEL_CHECK_RADIUS) \
        == mappingDifference(truth, far_off, usable_px=corners_px)

    # A limit between the two, and a limit below both
    limits = dict(QC_DEFAULTS, judge=False)
    limits.update(SMALL_QC)
    for limit, failed in (((change + change_inner)/2, []), (0.9*change_inner, ['change from the starting platepar'])):
        limits['max_model_change_diag'] = limit/np.hypot(1280, 720)
        assert qualityControl(truth, far_off, report, config, limits)['failed'] == failed


def test_camera_with_a_masked_corner_is_refitted(nights, monkeypatch):
    """ The joint fit of a camera with a tree in a corner, where it never has stars, meets the quality control and is
        right where the image is open. """

    config, truth, start, dirs, pointings = nights
    mask = cornerMask('BR')
    readChunks = JointDistortionFit.readChunks

    def _behindTheTree(dir_path, config):
        """ The chunks without the stars of the masked corner. """
        chunks = []
        for chunk in readChunks(dir_path, config):
            stars = chunk[2]
            is_open = mask[stars[:, 0].astype(int), stars[:, 1].astype(int)] > 0
            chunks.append(tuple(chunk[:2]) + (stars[is_open],) + tuple(chunk[3:]))
        return chunks

    monkeypatch.setattr(JointDistortionFit, 'readChunks', _behindTheTree)

    # The corner has no stars at all, all the others need some
    fitted, report = jointDistortionFit(dirs, start, config, n_iter=2, chunk_step=1, nproc=4,
                                        holdout_chunks=N_CHUNKS, qc_options=dict(SMALL_QC, min_zone_stars=1), mask=mask)
    assert report['iterations'][-1]['stats']['corners']['BR'][2] == 0
    assert report['qc']['failed'] == []

    # Compared with the true mapping where the image is open
    truth_moved, _ = transferPointing(truth, fitted, max_rms=None)
    rms, _ = mappingDifference(fitted, truth_moved, usable_px=ac._usableArea(mask, truth, 0))
    assert rms < 2*NOISE_PX


def test_cli_uses_the_mask_of_the_newest_night(nights, tmp_path, monkeypatch):
    """ The command line gives the mask of the newest night to the fit, and none if that night has no mask (not the
        one of the RMS directory, which can be of another camera). """

    config, truth, start, dirs, pointings = nights
    monkeypatch.setattr(cr, "loadConfigFromDirectory", lambda *args: config)
    start_path = str(tmp_path/"start.cal")
    start.write(start_path)

    # The fit is replaced by one which keeps the mask it gets and fails
    masks = []

    def _fit(*args, **kwargs):
        masks.append(kwargs['mask'])
        raise ValueError("no fit in this test")

    monkeypatch.setattr(JointDistortionFit, "jointDistortionFit", _fit)

    # Two nights, only the newer one with a mask
    old, new = tmp_path/"XX0001_20261201_000000_000000", tmp_path/"XX0001_20261202_000000_000000"
    old.mkdir()
    new.mkdir()
    cv2.imwrite(str(new/config.mask_file), cornerMask('BR'))

    arguments = ['-p', start_path, '-o', str(tmp_path/"joint.cal")]
    assert JointDistortionFit.main([str(new) + os.sep, str(old)] + arguments) == 1
    assert JointDistortionFit.main([str(old)] + arguments) == 1
    assert np.array_equal(masks[0], cornerMask('BR'))
    assert masks[1] is None


def test_model_sanity():
    """ A good distortion neither folds over nor disagrees between its directions; one with a huge high-order term
        folds over at the edges of the image. """

    pp = makePlatepar()
    folds, roundtrip = modelSanity(pp)
    assert folds == 0
    assert roundtrip < 0.2

    folded = copy.deepcopy(pp)
    folded.x_poly_rev = np.array(folded.x_poly_rev)
    folded.x_poly_rev[5] = 50.0
    folds, roundtrip = modelSanity(folded)
    assert (folds > 0) or (roundtrip > QC_DEFAULTS['max_roundtrip_px'])

    # The mapping of a platepar against itself doesn't differ
    assert mappingDifference(pp, pp)[1] < 1e-3


def test_outlier_chunks_are_left_out():
    """ A chunk whose residuals are far larger than the others' is an outlier, and so are all chunks of a night
        whose residuals are far larger than the other nights'. """

    def _stars(dist, n=30):
        stars = np.zeros((n, 9))
        stars[:, 0], stars[:, 7] = 100.0 + dist, 100.0
        stars[:, 3] = 50.0
        return stars

    pp = makePlatepar()
    results = {(n, c): (pp, _stars(0.2)) for n in range(4) for c in range(5)}
    results[(0, 2)] = (pp, _stars(2.0))
    assert JointDistortionFit._outliers(results, list(results), 0) == {(0, 2)}

    results = {(n, c): (pp, _stars(0.2 if n else 0.5)) for n in range(4) for c in range(5)}
    assert JointDistortionFit._outliers(results, list(results), 0) == set((0, c) for c in range(5))


def test_cli_exit_code_of_a_failed_quality_control(nights, fit_poly, tmp_path, monkeypatch):
    """ A fit which fails its quality control (the synthetic nights have too few chunks for the default limits)
        is written with its report, and the command line ends with exit code 2. """

    config, truth, start, dirs, pointings = nights
    monkeypatch.setattr(cr, "loadConfigFromDirectory", lambda *args: config)
    start_path, out_path = str(tmp_path/"start.cal"), str(tmp_path/"joint.cal")
    start.write(start_path)

    assert JointDistortionFit.main(dirs + ['-p', start_path, '-o', out_path, '--iter', '1', '--nproc', '2',
                                           '--holdoutchunks', '3', '--maxchunks', '6']) == 2
    assert os.path.isfile(out_path)
    with open(os.path.join(str(tmp_path), "joint_report.txt")) as f:
        assert 'Quality control: FAIL (chunks of the fit' in f.read()


def test_held_out_baseline_of_the_starting_distortion(nights):
    """ With the held-out baseline 'start', the held-out nights are compared with the starting distortion (with
        their pointing carried over), not with their own platepars: starting from the known distortion, its
        held-out residuals are the noise, while the platepars of the nights (the wrong distortion) are worse. """

    config, truth, start, dirs, pointings = nights
    noise = np.sqrt(2)*NOISE_PX*3600/truth.F_scale

    reports = {}
    for baseline in ('night', 'start'):
        reports[baseline] = jointDistortionFit(dirs, truth, config, holdout=(N_NIGHTS, HELD_OUT), n_iter=1,
                                               chunk_step=1, nproc=4, qc=False, holdout_baseline=baseline)[1]

    assert reports['start']['held_out_stats']['start']['stats']['rms'] < 1.15*noise
    assert reports['night']['held_out_stats']['start']['stats']['rms'] > 1.3*noise

    with pytest.raises(ValueError):
        jointDistortionFit(dirs, truth, config, holdout_baseline='other')


def test_quality_control_selects_clear_chunks_with_the_mask(nights, fit_held_chunks, monkeypatch):
    """ The judgement of the quality control selects the clear held-out chunks with the mask of the camera. """

    config, truth, start, dirs, pointings = nights
    fitted, report = fit_held_chunks

    masks = []
    mask_img = cornerMask()
    monkeypatch.setattr(ac, 'clearChunks', lambda chunks, width, height, mask=None, **kwargs:
                        masks.append(mask) or [])
    qc = qualityControl(fitted, start, report, config, dict(QC_DEFAULTS, **SMALL_QC),
                        judge_groups=[('night', fitted, start, [('FF', 0.0, np.zeros((3, 8)), 256)])],
                        mask=mask_img)
    assert (len(masks) == 1) and (masks[0] is mask_img)
    assert 'judged on the held-out chunks' in qc['failed']


def test_quality_control_judges_only_the_astrometry(nights, fit_held_chunks, monkeypatch):
    """ The judgement of the quality control is of the astrometry only: the fit keeps the photometry of its
        start, so held-out chunks on which the photometry fails (e.g. haze) don't fail a fit whose astrometry
        is good. """

    config, truth, start, dirs, pointings = nights
    fitted, report = fit_held_chunks

    # Clear held-out chunks on which the astrometry is good and the photometry fails
    score = ac.CalibrationScore()
    score.chunks = score.recalibrated = 10
    score.zone_stars = np.full(len(score.zones), 50)
    score.zone_share = np.full(len(score.zones), 0.95)
    score.zone_mag_residual = np.zeros(len(score.zones))
    score.dist = 0.2
    score.mag_lev_stddev = np.full(10, 0.4)
    monkeypatch.setattr(ac, 'clearChunks', lambda chunks, *args, **kwargs: chunks)
    monkeypatch.setattr(ac, 'scorePlatepar', lambda *args, **kwargs: score)
    monkeypatch.setattr(ac, '_loadCatalog', lambda config, jd, lim_mag=None: None)

    chunks = [('FF', 0.0, np.zeros((3, 8)), 256)]*10
    qc = qualityControl(fitted, start, report, config, dict(QC_DEFAULTS, **SMALL_QC),
                        judge_groups=[('night', fitted, start, chunks)])
    assert ac.judgeScore(score)[0] is False
    check = [check for check in qc['checks'] if check['name'] == 'judged on the held-out chunks'][0]
    assert check['ok'], check


def test_chunks_timed_by_the_frame_rate_of_the_header(tmp_path):
    """ The chunks of a CALSTARS file with the frame rate in its header are timed with it, and their duration
        (for the hours of clear sky of the quality control) is that of the header's frame rate. """

    config = makeConfig()
    config.fps = 25.0
    name = 'FF_XX0001_20261105_101112_345_0000000.fits'
    CALSTARS.writeCALSTARS([[name, [(10.0, 20.0, 100, 10, 2.0, 5, 20.0, 0)]]], str(tmp_path), 'CALSTARS_test.txt',
                           'XX0001', 720, 1280, chunk_frames=128, fps=10.0)

    chunk = JointDistortionFit.readChunks(str(tmp_path), config)[0]
    assert chunk[1] == pytest.approx(date2JD(*getMiddleTimeFF(name, 10.0, ret_milliseconds=True, ff_frames=128)),
                                     abs=1e-9)
    assert chunk[3] == 128
    assert chunk[4] == pytest.approx(12.8)


# Stars brighter than this magnitude are shifted along the rows in the synthetic nights of the bright stars, by up to
#   BRIGHT_SHIFT_PX on one side of the image (a shift which changes across the image bends the fitted distortion)
BRIGHT_MAG = 4.0
BRIGHT_SHIFT_PX = 1.0


@pytest.fixture(scope="module")
def bright_nights(tmp_path_factory):
    """ The synthetic nights (see the fixture nights) with the bright stars shifted along the rows, more on the left
        of the image than on the right. """

    config = makeConfig()
    truth = makePlatepar()
    start = wrongDistortion(truth)

    def _shift(x, y, mag):
        return np.where(mag < BRIGHT_MAG, BRIGHT_SHIFT_PX*(1 - x/truth.X_res), 0.0)

    dirs, pointings = makeNights(tmp_path_factory, config, truth, start, "bright", shift=_shift)

    return config, truth, start, dirs, pointings


def test_match_stars_leaves_out_bright_stars():
    """ The stars matched to catalog stars brighter than bright_mag are left out, and a bright catalog star still
        keeps a faint star next to it from being matched (the two are measured blended). """

    pp = makePlatepar()
    jd = pp.JD

    # Isolated bright and faint catalog stars, and a faint one next to a bright one
    cat_xy = np.array([[400.0, 300.0], [700.0, 400.0], [900.0, 200.0], [902.0, 200.0]])
    mags = np.array([3.0, 5.0, 3.0, 5.0])
    _, ra, dec, _ = xyToRaDecPP(np.full(len(cat_xy), jd), cat_xy[:, 0], cat_xy[:, 1], np.ones(len(cat_xy)), pp,
                                extinction_correction=False, jd_time=True)
    catalog_stars = np.column_stack([ra, dec, mags])
    x_cat, y_cat = raDecToXYPP(np.array(ra), np.array(dec), jd, pp)

    # A star on every catalog star but the bright one of the pair
    star_xy = [(x_cat[i] + 0.2, y_cat[i]) for i in (0, 1, 3)]
    stars = np.array([[y, x, 1000, 100, 2.5, 10, 50, 0] for x, y in star_xy], dtype=np.float64)

    # Without the limit the two isolated stars are matched, the faint star of the pair isn't
    matched = matchStars(pp, jd, stars, catalog_stars, 1.0, 6.0)
    assert sorted(matched[:, 6]) == [3.0, 5.0]

    # With it only the faint isolated star
    matched = matchStars(pp, jd, stars, catalog_stars, 1.0, 6.0, bright_mag=BRIGHT_MAG)
    assert len(matched) == 1
    assert matched[0, 6] == 5.0
    assert np.allclose(matched[0, :2], star_xy[1])


def test_bright_stars_left_out_of_the_fit(bright_nights):
    """ With the bright stars shifted along the rows, the fit on all stars is bent by them; with the bright stars
        left out (by the config) the fit recovers the known distortion and its stars and residuals have no bright
        star. """

    config, truth, start, dirs, pointings = bright_nights

    # All stars
    fitted_all, report_all = jointDistortionFit(dirs, start, config, distortion_type="radial7-odd", n_iter=2,
                                                chunk_step=1, nproc=4)
    assert report_all['bright_mag'] is None
    assert np.min(report_all['stars']['fit'][:, 6]) < BRIGHT_MAG

    # The bright stars left out by the config
    config = copy.deepcopy(config)
    config.auto_calibration_bright_star_mag = BRIGHT_MAG
    fitted, report = jointDistortionFit(dirs, start, config, distortion_type="radial7-odd", n_iter=2,
                                        chunk_step=1, nproc=4)
    assert report['bright_mag'] == BRIGHT_MAG
    assert np.min(report['stars']['fit'][:, 6]) >= BRIGHT_MAG
    assert 'brighter than mag {:.1f} left out'.format(BRIGHT_MAG) in JointDistortionFit.formatReport(report)

    # The fit without the bright stars puts the stars where the known distortion does, the one with them doesn't
    error_all = max(gridDifference(pointing, transferPointing(fitted_all, pointing)[0]) for pointing in pointings)
    error = max(gridDifference(pointing, transferPointing(fitted, pointing)[0]) for pointing in pointings)
    assert error < 0.5*error_all
    assert error < 0.4*NOISE_PX


def test_bright_stars_brighter_than_the_limit(nights):
    """ Leaving out the stars as bright as the faintest matched ones would leave none, which is an error. """

    config, truth, start, dirs, pointings = nights

    with pytest.raises(ValueError):
        jointDistortionFit(dirs, start, config, n_iter=1, nproc=1, bright_mag=LIM_MAG)


@pytest.mark.parametrize("value, expected", [(None, None), ("none", None), ("4.5", 4.5), ("bright", None)])
def test_bright_star_mag_option(tmp_path, value, expected):
    """ The option auto_calibration_bright_star_mag: none (the default) keeps all stars, a magnitude leaves out the
        brighter ones, anything else is an error which keeps all stars. """

    text = open(os.path.join(getRmsRootDir(), '.config')).read()
    if value is not None:
        text = text.replace('auto_calibration_bright_star_mag: none',
                            'auto_calibration_bright_star_mag: {:s}'.format(value))
    path = tmp_path/'test.config'
    path.write_text(text)

    assert cr.parse(str(path)).auto_calibration_bright_star_mag == expected
