""" The ECSV header says how the calibration refracted the stars and which refraction was taken out of the
    measured directions (refractionMeta): whether any, whose, by which formula and with which scale of the station
    height, and the astrometric models of the platepar's fit and of the code which converted the picks.
"""

import os

import pytest

np = pytest.importorskip("numpy")
QTable = pytest.importorskip("astropy.table").QTable

from RMS.Misc import getRmsRootDir
from RMS.Formats.Platepar import ASTROMETRY_MODEL, Platepar, fitRecordEntry
from RMS.Astrometry.ApplyAstrometry import refractionMeta
from RMS.Astrometry.ApplyAstrometryECSV import applyAstrometryECSV
from RMS.Astrometry.CyFunctions import refractionScale


TEMPLATE = os.path.join(getRmsRootDir(), 'share', 'platepar_templates', 'template_generic_720p_4mm.cal')

CORRECTED = {'refraction_corrected': True, 'refraction_target': 'star', 'refraction_model': 'bennett'}


def _platepar(refraction, measurement_correction=False, elev=700.0, fitted_now=False):
    """ Helper: the template platepar with the given refraction settings and station height, fitted with the
        current astrometric model if fitted_now (the template has no fit record: model 1). """

    pp = Platepar()
    pp.read(TEMPLATE)
    pp.elev = elev
    pp.refraction = refraction
    pp.measurement_apparent_to_true_refraction = measurement_correction
    if fitted_now:
        pp.fit_record['distortion'] = fitRecordEntry('test')

    return pp


def _checkCorrected(meta, elev=700.0):
    """ Helper: a star's refraction was taken out, with the scale of the station height. """

    assert {key: meta[key] for key in CORRECTED} == CORRECTED
    assert meta['refraction_scale'] == pytest.approx(refractionScale(elev))
    assert meta['refraction_scale'] < 1.0


def testMetaFollowsThePlatepar():
    """ A star's refraction is taken out when the plate is fitted with refraction or the measurements are
        corrected afterwards. Otherwise, and for ground picks, nothing is. The calibration entries say whether
        the stars were refracted in the fit and with which model, against the model of the code.
    """

    for pp in (_platepar(True), _platepar(False, measurement_correction=True)):
        meta = refractionMeta(pp)
        _checkCorrected(meta)
        assert meta['calib_refraction'] is pp.refraction

    assert refractionMeta(_platepar(False)) == {'calib_refraction': False, 'calib_astrometry_model': 1,
        'astrometry_model': ASTROMETRY_MODEL, 'refraction_corrected': False}

    # Ground picks are converted with the platepar switched off the refraction, the stars were refracted
    pp = _platepar(True)
    ground = Platepar()
    ground.read(TEMPLATE)
    ground.switchToGroundPicks()
    meta = refractionMeta(pp, measurement_platepar=ground)
    assert (meta['calib_refraction'], meta['refraction_corrected']) == (True, False)
    assert 'refraction_target' not in meta

    # A platepar of an older model than the code (the template) against one fitted now
    assert refractionMeta(_platepar(True))['calib_astrometry_model'] == 1
    assert refractionMeta(_platepar(True, fitted_now=True))['calib_astrometry_model'] == ASTROMETRY_MODEL


@pytest.mark.parametrize("refraction", [True, False])
def testApplyAstrometryECSVWritesIt(tmp_path, refraction):
    """ ApplyAstrometryECSV writes the entries into the header, next to the GFE ones, and they read back. """

    picks = QTable()
    picks['datetime'] = ["2025-03-19T18:18:58.{:06d}".format(40000*i) for i in range(5)]
    picks['x_image'] = np.linspace(300.0, 500.0, 5)
    picks['y_image'] = np.linspace(200.0, 300.0, 5)
    picks.write(str(tmp_path/"meteor.ecsv"), format='ascii.ecsv', delimiter=',')

    pp = _platepar(refraction, fitted_now=True)
    applyAstrometryECSV(str(tmp_path), "meteor.ecsv", None, platepar=pp)
    meta = QTable.read(str(tmp_path/"meteor.ecsv"), format='ascii.ecsv').meta

    assert meta['obs_elevation'] == 700.0
    assert meta['calib_refraction'] is refraction
    assert meta['calib_astrometry_model'] == meta['astrometry_model'] == ASTROMETRY_MODEL
    assert meta['refraction_corrected'] is refraction
    if refraction:
        _checkCorrected(meta)
    else:
        assert 'refraction_target' not in meta


@pytest.mark.parametrize("ground_points", [False, True])
def testSkyFit2SaveECSVWritesIt(tmp_path, ground_points):
    """ SkyFit2 writes the entries of the platepar it converts the picks with: none taken out of ground picks,
        whose stars were still refracted in the calibration. """

    skyfit2 = pytest.importorskip("Utils.SkyFit2")
    from Tests.test_FrameTimes import InputTypeVideo, makeConfig, makePlateTool, writeTimelapse

    pt = makePlateTool(skyfit2, InputTypeVideo(writeTimelapse(tmp_path), makeConfig()), makeConfig(), -2)
    pt.platepar.refraction = True
    pt.meas_ground_points = ground_points
    assert skyfit2.PlateTool.saveECSV(pt)

    meta = QTable.read(str(next(tmp_path.glob("*.ecsv"))), format='ascii.ecsv').meta
    assert meta['calib_refraction'] is True
    assert meta['astrometry_model'] == ASTROMETRY_MODEL
    assert meta['refraction_corrected'] is (not ground_points)
    if not ground_points:
        _checkCorrected(meta, elev=pt.platepar.elev)
