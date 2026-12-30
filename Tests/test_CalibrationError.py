""" The error of the astrometric calibration at a meteor (ApplyAstrometry.calibrationError), which moves all points of
    a meteor together, and the places where it is written: the ECSV header and the recalibrated platepars.

The real error is known on synthetic images: the stars are placed with a platepar which has a decentering distortion,
and the calibration only knows a radial one, so the distortion error is of the size of the one on real cameras.
"""

import copy
import json
import os

import pytest

np = pytest.importorskip("numpy")
QTable = pytest.importorskip("astropy.table").QTable

from RMS.Astrometry import ApplyAstrometry, ApplyRecalibrate
from RMS.Astrometry.ApplyAstrometry import CALIB_ERROR_KEYS, calibrationError, calibrationErrorMeta, xyToRaDecPP
from RMS.Astrometry.ApplyAstrometryECSV import applyAstrometryECSV
from RMS.Formats import Platepar as PlateparModule
from RMS.Formats.Platepar import Platepar
from RMS.Misc import getRmsRootDir


TEMPLATE = os.path.join(getRmsRootDir(), 'share', 'platepar_templates', 'template_generic_720p_4mm.cal')

# Scatter of the star centroids along one image axis (px)
STAR_NOISE = 0.15


def _realPlatepar(decentering=0.0008):
    """ Helper: the template platepar with a decentering distortion of the given size, which the calibration does
        not know. """

    pp = Platepar()
    pp.read(TEMPLATE)
    if decentering:
        pp.decentering_corr = True
        coeffs = np.zeros(len(pp.x_poly_fwd) + 4)
        coeffs[:len(pp.x_poly_fwd)] = pp.x_poly_fwd
        coeffs[-4:] = [decentering, -decentering, 0.0, 0.0]
        pp.x_poly_fwd = coeffs

    return pp


def _directions(pp, x_data, y_data):
    """ Helper: unit vectors of the directions of image points at the reference time of the platepar. """

    ra_data, dec_data = PlateparModule.getPairedStarsSkyPositions(np.asarray(x_data), np.asarray(y_data), pp.JD, pp)

    return PlateparModule._raDecToUnitVectors(ra_data, dec_data)


def _calibrate(real, rng, n_stars=80, noise=STAR_NOISE, x_max=1260.0):
    """ Helper: the platepar whose pointing is fitted on noisy stars placed with the real platepar. The stars are left
        of x_max. """

    # Stars on the image, and their catalog positions
    x_stars, y_stars = rng.uniform(20.0, x_max, n_stars), rng.uniform(20.0, 700.0, n_stars)
    ra_data, dec_data = PlateparModule.getPairedStarsSkyPositions(x_stars, y_stars, real.JD, real)
    img_stars = np.column_stack([x_stars, y_stars, np.full(n_stars, 100.0)])
    img_stars[:, :2] += rng.normal(0.0, noise, (n_stars, 2))
    catalog_stars = np.column_stack([ra_data, dec_data, np.full(n_stars, 3.0)])

    # Fit the pointing, with the distortion of the template
    pp = Platepar()
    pp.read(TEMPLATE)
    pp.fitPointing(real.JD, img_stars, catalog_stars, fixed_scale=True)
    pp.star_list = [[real.JD] + list(img) + list(cat) for img, cat in zip(img_stars, catalog_stars)]

    return pp


def _realError(real, pp, x_data, y_data):
    """ Helper: the offset and the tilt of the real error of a platepar at evenly spaced points of a meteor, along one
        direction on the sky (arcsec). """

    error = 3600*np.degrees(_directions(pp, x_data, y_data) - _directions(real, x_data, y_data))
    along = np.linspace(-1.0, 1.0, len(x_data))

    return np.sqrt(np.sum(np.mean(error, axis=0)**2)/2), np.sqrt(np.sum((along.dot(error)/np.sum(along**2))**2)/2)


def testErrorMatchesTheRealOne():
    """ The given offset and tilt are of the size of the real ones for meteors all over the image, with and without a
        distortion the calibration does not know, while the residuals of the stars are larger than the offset. """

    rng = np.random.default_rng(1)

    for decentering, ratio_min, ratio_max in ((0.0008, 0.7, 1.2), (0.0, 0.15, 0.8)):

        real = _realPlatepar(decentering=decentering)
        ratios, star_ratios = [], []
        for _ in range(12):

            pp = _calibrate(real, rng)
            for _ in range(8):

                # A meteor in a random direction, 100 to 400 px long
                length, angle = rng.uniform(100.0, 400.0), rng.uniform(0.0, 2*np.pi)
                x_mid, y_mid = rng.uniform(220.0, 1060.0), rng.uniform(220.0, 500.0)
                x_data = x_mid + np.linspace(-0.5, 0.5, 11)*length*np.cos(angle)
                y_data = y_mid + np.linspace(-0.5, 0.5, 11)*length*np.sin(angle)

                given = calibrationError(pp, x_data, y_data)
                real_error = _realError(real, pp, x_data, y_data)
                ratios.append([real_error[0]/given[0], real_error[1]/given[1]])
                star_ratios.append(real_error[0]/given[2])

        # RMS of the real error over the given one, for the offset and the tilt
        offset_ratio, tilt_ratio = np.sqrt(np.mean(np.array(ratios)**2, axis=0))
        assert ratio_min < offset_ratio < ratio_max
        assert tilt_ratio < 1.3

        # The residuals of the stars are larger than the error
        assert np.sqrt(np.mean(np.array(star_ratios)**2)) < 0.7*min(offset_ratio, 1.0)


def testErrorOutsideOfTheStars():
    """ The error is larger for a meteor away from the calibration stars, and smaller with less noise. """

    x_data, y_data = np.linspace(1150.0, 1230.0, 11), np.linspace(560.0, 690.0, 11)
    real = _realPlatepar(decentering=0.0)

    everywhere = calibrationError(_calibrate(real, np.random.default_rng(2)), x_data, y_data)
    left_part = calibrationError(_calibrate(real, np.random.default_rng(2), x_max=600.0), x_data, y_data)
    low_noise = calibrationError(_calibrate(real, np.random.default_rng(2), noise=0.015), x_data, y_data)

    assert left_part[0] > 3*everywhere[0]
    assert left_part[1] > 1.5*everywhere[1]
    assert low_noise[0] < 0.2*everywhere[0]

    # The scatter of the stars themselves is given (4 arcmin per px)
    assert everywhere[2] == pytest.approx(STAR_NOISE*3600/real.F_scale, rel=0.2)


def testErrorOnlyFromTheStarsOfTheFit(monkeypatch):
    """ There is no error without enough stars or if the pointing was changed after the fit, and the swapped image
        coordinates of platepars recalibrated by earlier versions give the same error. """

    x_data, y_data = np.linspace(500.0, 700.0, 11), np.linspace(300.0, 400.0, 11)
    pp = _calibrate(_realPlatepar(), np.random.default_rng(3))
    errors = calibrationError(pp, x_data, y_data)

    # Image coordinates in the order (y, x)
    swapped = copy.deepcopy(pp)
    swapped.star_list = [[row[0], row[2], row[1]] + row[3:] for row in pp.star_list]
    assert calibrationError(swapped, x_data, y_data) == pytest.approx(errors)

    # The pointing moved by a few pixels
    moved = copy.deepcopy(pp)
    PlateparModule.PointingOffsets(pp).apply(moved, [3.0, 0.0, 0.0])
    warnings = []
    monkeypatch.setattr(ApplyAstrometry.log, 'warning', lambda message, **kwargs: warnings.append(message))
    assert calibrationError(moved, x_data, y_data) is None
    assert (len(warnings) == 1) and ("does not match its calibration stars" in warnings[0])

    # Too few stars, or none
    for star_list in (pp.star_list[:5], [], None):
        few = copy.deepcopy(pp)
        few.star_list = star_list
        assert calibrationError(few, x_data, y_data) is None
        assert calibrationErrorMeta(few, x_data, y_data) == {}

    # One point has an offset but no tilt, and a star list which cannot be read gives nothing
    assert calibrationError(pp, x_data[:1], y_data[:1])[0] > 0
    assert calibrationErrorMeta(pp, x_data, y_data) == {key: round(value, 2) for key, value \
        in zip(CALIB_ERROR_KEYS, errors)}
    broken = copy.deepcopy(pp)
    broken.star_list = [['a', 'b']]*20
    assert calibrationErrorMeta(broken, x_data, y_data) == {}


def testApplyAstrometryECSVWritesTheError(tmp_path):
    """ ApplyAstrometryECSV writes the error of the platepar at the picks next to the other header entries, and
        removes the one of an earlier platepar if it is not known. """

    # Picks across the image
    picks = QTable()
    x_data, y_data = np.linspace(500.0, 700.0, 11), np.linspace(300.0, 400.0, 11)
    picks['datetime'] = ["2025-03-19T18:18:58.{:06d}".format(40000*i) for i in range(len(x_data))]
    picks['x_image'], picks['y_image'] = x_data, y_data
    ecsv_path = str(tmp_path/"meteor.ecsv")
    picks.write(ecsv_path, format='ascii.ecsv', delimiter=',')

    pp = _calibrate(_realPlatepar(), np.random.default_rng(4))
    applyAstrometryECSV(str(tmp_path), "meteor.ecsv", None, platepar=pp)
    meta = QTable.read(ecsv_path, format='ascii.ecsv').meta
    assert {key: meta[key] for key in CALIB_ERROR_KEYS} == calibrationErrorMeta(pp, x_data, y_data)
    assert meta['calib_error_offset_arcsec'] > 0
    assert meta['astrometry_number_stars'] == 80

    # A platepar without stars
    pp.star_list = []
    applyAstrometryECSV(str(tmp_path), "meteor.ecsv", None, platepar=pp)
    meta = QTable.read(ecsv_path, format='ascii.ecsv').meta
    assert not any(key in meta for key in CALIB_ERROR_KEYS)
    assert meta['astrometry_number_stars'] == 0


def testSkyFit2WritesTheError(tmp_path):
    """ SkyFit2 writes the error at the picks with a position, without the gaps. """

    skyfit2 = pytest.importorskip("Utils.SkyFit2")
    from Tests.test_FrameTimes import InputTypeVideo, makeConfig, makePlateTool, writeTimelapse

    pt = makePlateTool(skyfit2, InputTypeVideo(writeTimelapse(tmp_path), makeConfig()), makeConfig(), -2)

    # Without calibration stars nothing is written
    assert skyfit2.PlateTool.saveECSV(pt)
    ecsv_path = str(next(tmp_path.glob("*.ecsv")))
    assert not any(key in QTable.read(ecsv_path, format='ascii.ecsv').meta for key in CALIB_ERROR_KEYS)

    # A calibrated platepar and three picks, of which the last is a gap
    pt.platepar = _calibrate(_realPlatepar(), np.random.default_rng(5))
    for i, pick in enumerate(pt.pick_list.values()):
        pick.update(x_centroid=500.0 + 50*i, y_centroid=300.0 + 20*i, mode=int(i < 2))
    assert skyfit2.PlateTool.saveECSV(pt)

    table = QTable.read(ecsv_path, format='ascii.ecsv')
    expected = calibrationErrorMeta(pt.platepar, [500.0, 550.0], [300.0, 320.0])
    assert len(table) == 2
    assert {key: table.meta[key] for key in CALIB_ERROR_KEYS} == expected


def testRecalibratedPlateparsHaveTheError(tmp_path, monkeypatch):
    """ The recalibration of a night writes the error at the meteors into the recalibrated platepar of their FF file:
        the largest one of two meteors, and none for a failed recalibration or an FF file without a meteor. A loaded
        platepar does not keep it. """

    from Tests.test_ApplyRecalibrate import ffName, makeConfig

    config = makeConfig()
    ff_names = [ffName(i) for i in range(8)]
    good = _calibrate(_realPlatepar(), np.random.default_rng(6))

    # The recalibration of the FF file 6 fails, so its platepar is used as it is
    def recalibrate(platepar, ff_processing_list, *args, **kwargs):
        recalibrated = {}
        for ff_name in ff_processing_list:
            recalibrated[ff_name] = copy.deepcopy(good)
            recalibrated[ff_name].auto_recalibrated = (ff_name != ff_names[6])
        return recalibrated

    # Rows of a meteor: frame, x, y, RA, Dec, azimuth, altitude, intensity, magnitude, background, S/N, saturated
    def meteor(x_beg, y_beg):
        return [[i, x_beg + 5*i, y_beg + 3*i, 0, 0, 0, 0, 100, 0, 10, 10, 0] for i in range(10)]

    # Two meteors on the FF file 1, and one on the FF file 6
    meteor_list = [[ff_names[1], 1, 0.0, 0.0, meteor(600.0, 350.0)], [ff_names[1], 2, 0.0, 0.0, meteor(30.0, 30.0)],
        [ff_names[6], 1, 0.0, 0.0, meteor(600.0, 350.0)]]

    monkeypatch.setattr(ApplyRecalibrate.StarCatalog, 'readStarCatalog',
                        lambda *args, **kwargs: (np.zeros((0, 3)), None, config.star_catalog_band_ratios))
    monkeypatch.setattr(ApplyRecalibrate.FTPdetectinfo, 'readFTPdetectinfo',
                        lambda *args, **kwargs: ('XX0001', config.fps, meteor_list))
    monkeypatch.setattr(ApplyRecalibrate.FTPdetectinfo, 'writeFTPdetectinfo', lambda *args, **kwargs: None)
    monkeypatch.setattr(ApplyRecalibrate, 'recalibratePlateparsForFF', recalibrate)

    ftpdetectinfo_path = tmp_path/'FTPdetectinfo_XX0001_20230228_180000_000000.txt'
    ftpdetectinfo_path.write_text('')
    calstars_data = ([[ff_name, np.zeros((0, 8))] for ff_name in ff_names], 256)
    ApplyRecalibrate.recalibrateIndividualFFsAndApplyAstrometry(str(tmp_path), str(ftpdetectinfo_path),
                                                                calstars_data, config, good, generate_plot=False)

    platepars = json.loads((tmp_path/config.platepars_recalibrated_name).read_text())
    errors = [calibrationErrorMeta(good, *np.array(entry[4])[:, 1:3].T) for entry in meteor_list]
    assert errors[1]['calib_error_offset_arcsec'] > errors[0]['calib_error_offset_arcsec']
    assert {key: platepars[ff_names[1]][key] for key in CALIB_ERROR_KEYS} == errors[1]
    for ff_name in platepars:
        if ff_name != ff_names[1]:
            assert not any(key in platepars[ff_name] for key in CALIB_ERROR_KEYS)
    assert ff_names[6] in platepars

    # The error is not a part of the calibration
    pp = Platepar()
    pp.loadFromDict(platepars[ff_names[1]])
    assert not any(hasattr(pp, key) for key in CALIB_ERROR_KEYS)
