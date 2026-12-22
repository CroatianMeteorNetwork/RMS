""" Unit tests for local and remote astrometry.net solve hints and orientation in RMS.Astrometry. """

from __future__ import print_function, division, absolute_import

import datetime
import inspect
from types import SimpleNamespace

import numpy as np
import pytest

import RMS.Astrometry.AstrometryNet as AstrometryNet
import RMS.Astrometry.AstrometryNetNova as AstrometryNetNova
import RMS.Astrometry.AutoPlatepar as AutoPlatepar
from RMS.Astrometry.AstrometryNetNova import rotationEqStandard


def _fakeAstrometry(record):
    """ Build a stand-in for the astrometry package that records solver hints and input stars. """

    class SizeHint(object):
        def __init__(self, **kwargs):
            record['hint'] = kwargs

    class Solution(object):
        def has_match(self):
            return False

    class Solver(object):
        def __init__(self, index_files):
            return None

        def solve(self, stars=None, size_hint=None, position_hint=None, solution_parameters=None):
            record['stars'] = np.array(stars, copy=True) if stars is not None else None
            return Solution()

    def indexFiles(cache_directory=None, scales=None):
        record['scales'] = scales

    return SimpleNamespace(
        SizeHint=SizeHint, Solver=Solver, series_4100=SimpleNamespace(index_files=indexFiles),
        SolutionParameters=lambda **kwargs: None, Action=SimpleNamespace(STOP=0, CONTINUE=1)
    )


def _solveStarList(monkeypatch, fov_w_range, fov_w_hint, with_centre, with_intensities=True, verbose=False):
    """ Run a star-list solve with the fake solver and return the recorded hints and true scale. """

    record = {}
    monkeypatch.setattr(AstrometryNet, 'astrometry', _fakeAstrometry(record), raising=False)

    width, height = 1920, 1080
    rng = np.random.RandomState(0)
    x_data = rng.uniform(0, width, 400)
    y_data = rng.uniform(0, height, 400)

    centre = dict(x_center=width/2, y_center=height/2) if with_centre else {}
    intensities = rng.uniform(1, 10, 400) if with_intensities else None

    AstrometryNet.astrometryNetSolveLocal(
        x_data=x_data, y_data=y_data, fov_w_range=fov_w_range, fov_w_hint=fov_w_hint,
        input_intensities=intensities, verbose=verbose, **centre
    )

    true_scale = fov_w_hint*3600.0/width if fov_w_hint is not None else None
    return record, true_scale


@pytest.mark.parametrize("fov", [60, 100, 120, 150, 180])
def testStarListSizeHintContainsTruePixelScale(monkeypatch, fov):
    """ The pixel scale hint of a star-list solve must contain the true scale, also for wide FOVs. """

    record, true_scale = _solveStarList(monkeypatch, [0.75*fov, 1.5*fov], fov, with_centre=True)

    hint = record['hint']
    assert hint['lower_arcsec_per_pixel'] <= true_scale <= hint['upper_arcsec_per_pixel']
    assert np.isclose(hint['lower_arcsec_per_pixel'], 0.75*true_scale)
    assert np.isclose(hint['upper_arcsec_per_pixel'], 1.5*true_scale)


@pytest.mark.parametrize("fov", [60, 100, 120, 150])
def testStarListSizeHintWithoutImageCentre(monkeypatch, fov):
    """ Without an image or centre the width comes from the extent of all (unfiltered) stars. """

    record, true_scale = _solveStarList(monkeypatch, [0.75*fov, 1.5*fov], fov, with_centre=False)

    hint = record['hint']
    assert hint['lower_arcsec_per_pixel'] <= true_scale <= hint['upper_arcsec_per_pixel']
    assert np.isclose(hint['lower_arcsec_per_pixel'], 0.75*true_scale, rtol=0.02)


@pytest.mark.parametrize("with_centre", [True, False])
def testWideFOVHintWithoutRange(monkeypatch, with_centre):
    """ A wide FOV hint without a FOV range must still give a scale hint around the hinted FOV. """

    record, true_scale = _solveStarList(monkeypatch, None, 120, with_centre=with_centre)

    hint = record['hint']
    assert hint['lower_arcsec_per_pixel'] <= true_scale <= hint['upper_arcsec_per_pixel']
    assert np.isclose(hint['upper_arcsec_per_pixel'], 2*hint['lower_arcsec_per_pixel'])


@pytest.mark.parametrize("ra_mid, dra_true", [
    (0.001, 0.002),
    (359.999, -0.002),
    (120.0, 0.002),
    (359.999, 0.002),
])
def testRotationEqStandardWrapsRA(ra_mid, dra_true):
    """ The orientation must not flip by 180 deg when the RA difference straddles RA = 0 in either direction. """

    ra_right = (ra_mid - dra_true)%360
    rot = rotationEqStandard(ra_mid, 30.001, ra_right, 30.0)

    expected = np.degrees(np.arctan2(0.001, dra_true))%360
    assert np.isclose(rot, expected)


def testDebugPrintIsGatedBehindVerbose(monkeypatch, capsys):
    """ The FOV hint print must appear only when verbose=True. """

    _solveStarList(monkeypatch, [45.0, 90.0], 60.0, with_centre=True, verbose=False)
    out_quiet = capsys.readouterr().out
    assert "fov_w_hint" not in out_quiet

    _solveStarList(monkeypatch, [45.0, 90.0], 60.0, with_centre=True, verbose=True)
    out_verbose = capsys.readouterr().out
    assert "fov_w_hint" in out_verbose


def testRandomStarSubsampleIsReproducibleAndLeavesGlobalRNGAlone(monkeypatch):
    """ Without intensities, subsampling must pick identical stars across calls without mutating global RNG. """

    np.random.seed(12345)
    before_state = np.random.get_state()[1].copy()
    r1, _ = _solveStarList(monkeypatch, [45.0, 90.0], 60.0, with_centre=True, with_intensities=False)
    after_state = np.random.get_state()[1].copy()
    r2, _ = _solveStarList(monkeypatch, [45.0, 90.0], 60.0, with_centre=True, with_intensities=False)

    assert np.array_equal(r1['stars'], r2['stars'])
    assert np.array_equal(before_state, after_state)


def testVerboseSolveLeavesTheLogLevelAlone(monkeypatch):
    """ A verbose solve must not change the level of the shared RMS logger: the processes forked after it
        inherit the level, and their debug records would be dropped.
    """

    import logging

    # The shared logger at the debug level of a station, and its own level put back afterwards
    log = logging.getLogger('rmslogger')
    level = log.level
    log.setLevel(logging.DEBUG)
    try:
        _solveStarList(monkeypatch, [45.0, 90.0], 60.0, with_centre=True, verbose=True)
        assert log.level == logging.DEBUG

    finally:
        log.setLevel(level)


class _NoMatchSolution(object):
    def has_match(self):
        return False


class _NewSolver(object):
    call = None

    def __init__(self, index_files):
        pass

    def solve(self, stars, size_hint, position_hint, solution_parameters):
        _NewSolver.call = {
            'stars': stars,
            'position_hint': position_hint,
        }
        return _NoMatchSolution()


class _LegacySolver(object):
    call = None

    def __init__(self, index_files):
        pass

    def solve(self, stars_xs, stars_ys, size_hint, position_hint, solution_parameters):
        _LegacySolver.call = {
            'stars_xs': stars_xs,
            'stars_ys': stars_ys,
            'position_hint': position_hint,
        }
        return _NoMatchSolution()


def _fakePositionAstrometry(solver_class):
    return SimpleNamespace(
        Solver=solver_class,
        PositionHint=lambda **kwargs: SimpleNamespace(**kwargs),
        SolutionParameters=lambda **kwargs: SimpleNamespace(**kwargs),
        Action=SimpleNamespace(STOP='stop', CONTINUE='continue'),
        series_4100=SimpleNamespace(index_files=lambda **kwargs: []),
    )


@pytest.mark.parametrize('solver_class', [_NewSolver, _LegacySolver])
def testLocalSolverForwardsPositionHintForSupportedApis(monkeypatch, solver_class):
    """ Position hints reach both the current and legacy astrometry solver APIs. """

    solver_class.call = None
    monkeypatch.setattr(AstrometryNet, 'astrometry', _fakePositionAstrometry(solver_class), raising=False)

    result = AstrometryNet.astrometryNetSolveLocal(
        x_data=np.array([10.0, 20.0, 30.0]),
        y_data=np.array([15.0, 25.0, 35.0]),
        position_hint=(370, 45, 20),
    )

    assert result is None
    assert solver_class.call is not None
    hint = solver_class.call['position_hint']
    assert (hint.ra_deg, hint.dec_deg, hint.radius_deg) == (10.0, 45.0, 20.0)


def testLocalSolverPreservesBlindSolveDefault(monkeypatch):
    """ Omitting a position hint keeps the original blind-solve behavior. """

    _NewSolver.call = None
    monkeypatch.setattr(AstrometryNet, 'astrometry', _fakePositionAstrometry(_NewSolver), raising=False)

    result = AstrometryNet.astrometryNetSolveLocal(
        x_data=np.array([10.0, 20.0, 30.0]),
        y_data=np.array([15.0, 25.0, 35.0]),
    )

    assert result is None
    assert _NewSolver.call['position_hint'] is None


def testRemoteCoordinateAndImageFallbacksPreservePositionHint(monkeypatch):
    """ A failed coordinate solve keeps the hint when retrying with the image and fallback server. """

    calls = []

    def fakeNovaSolve(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            return None
        if len(calls) == 2:
            raise RuntimeError('primary image upload failed')
        return 'remote solution'

    monkeypatch.setattr(AstrometryNet, 'ASTROMETRY_NET_AVAILABLE', False)
    monkeypatch.setattr(AstrometryNet, 'novaAstrometryNetSolve', fakeNovaSolve)

    position_hint = (123.0, 45.0, 20.0)
    result = AstrometryNet.astrometryNetSolve(
        img=np.zeros((10, 10), dtype=np.uint8),
        x_data=np.array([1.0, 2.0]),
        y_data=np.array([3.0, 4.0]),
        position_hint=position_hint,
    )

    assert result == 'remote solution'
    assert [call['position_hint'] for call in calls] == [position_hint, position_hint, position_hint]
    assert calls[0]['img'] is None
    assert calls[1]['img'] is not None
    assert calls[0]['api_url'] == AstrometryNet.PRIMARY_API_URL
    assert calls[2]['api_url'] == AstrometryNet.FALLBACK_API_URL


def testLocalExceptionRemoteFallbackPreservesPositionHint(monkeypatch):
    """ A local solver error does not turn the remote retry into a blind solve. """

    calls = []

    def failLocalSolve(**kwargs):
        raise RuntimeError('local failure')

    def fakeNovaSolve(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise RuntimeError('primary server error')
        return 'remote solution'

    monkeypatch.setattr(AstrometryNet, 'ASTROMETRY_NET_AVAILABLE', True)
    monkeypatch.setattr(AstrometryNet, 'astrometryNetSolveLocal', failLocalSolve)
    monkeypatch.setattr(AstrometryNet, 'novaAstrometryNetSolve', fakeNovaSolve)

    position_hint = (123.0, 45.0, 20.0)
    result = AstrometryNet.astrometryNetSolve(
        x_data=np.array([1.0, 2.0]),
        y_data=np.array([3.0, 4.0]),
        position_hint=position_hint,
    )

    assert result == 'remote solution'
    assert [call['position_hint'] for call in calls] == [position_hint, position_hint]
    assert calls[0]['api_url'] == AstrometryNet.PRIMARY_API_URL
    assert calls[1]['api_url'] == AstrometryNet.FALLBACK_API_URL


def testRemoteSolverTranslatesPositionHintToUploadFields(monkeypatch):
    """ Remote submissions translate position_hint to upload fields and omit them when None. """

    class FakeClient(object):
        upload_args = None

        def __init__(self, apiurl=None):
            pass

        def login(self, api_key):
            pass

        def upload(self, **kwargs):
            FakeClient.upload_args = kwargs
            return {'status': 'failure'}

    monkeypatch.setattr(AstrometryNetNova, 'Client', FakeClient)

    result = AstrometryNetNova.novaAstrometryNetSolve(
        x_data=[1.0, 2.0],
        y_data=[3.0, 4.0],
        api_url='https://example.invalid/api/',
        position_hint=(370, 45, 20),
    )

    assert result is False
    assert FakeClient.upload_args['center_ra'] == 10.0
    assert FakeClient.upload_args['center_dec'] == 45.0
    assert FakeClient.upload_args['radius'] == 20.0

    FakeClient.upload_args = None
    result_blind = AstrometryNetNova.novaAstrometryNetSolve(
        x_data=[1.0, 2.0],
        y_data=[3.0, 4.0],
        api_url='https://example.invalid/api/',
    )

    assert result_blind is False
    assert 'center_ra' not in FakeClient.upload_args
    assert 'center_dec' not in FakeClient.upload_args
    assert 'radius' not in FakeClient.upload_args


def testAutoFitPreservesApiOrderAndWideRetryHint(monkeypatch):
    """ Existing positional slots stay fixed and the wide retry keeps its position hint. """

    parameters = list(inspect.signature(AutoPlatepar.autoFitPlatepar).parameters)
    assert parameters[:15] == [
        'dir_path', 'config', 'catalog_stars', 'platepar_template', 'fov_w_hint', 'ff_name',
        'distortion_type', 'equal_aspect', 'asymmetry_corr', 'force_distortion_centre',
        'refraction', 'photometric_sigma', 'fwhm_mult', 'wide_fov_search', 'final_catalog_stars',
    ]
    assert 'position_hint' in parameters

    ff_name = 'FF_test.bin'
    star_data = np.array([
        [float(i), float(i + 1), 100.0, 1.0, 2.5, 0.0, 5.0, 0.0]
        for i in range(12)
    ])

    monkeypatch.setattr(AutoPlatepar.os, 'listdir', lambda path: ['CALSTARS_test.txt'])
    monkeypatch.setattr(AutoPlatepar.CALSTARS, 'readCALSTARS',
                        lambda path, name, **kwargs: ([(ff_name, star_data)], 256, 25.0))
    monkeypatch.setattr(AutoPlatepar, 'getMaskFile', lambda path, config: None)
    monkeypatch.setattr(AutoPlatepar, 'frameReferenceTime',
                        lambda name, fps, ff_frames=256: (datetime.datetime(2026, 1, 1), 2460000.0))
    monkeypatch.setattr(AutoPlatepar, 'JD2HourAngle', lambda jd: 123.0)

    class FakePlatepar(object):
        def __init__(self):
            self.lat = 0.0
            self.lon = 0.0
            self.elev = 0.0
            self.X_res = 0
            self.Y_res = 0
            self.station_code = ''

        def addVignettingCoeff(self, use_flat=False):
            pass

    monkeypatch.setattr(AutoPlatepar, 'Platepar', FakePlatepar)

    solver_hints = []
    monkeypatch.setattr(AutoPlatepar, 'astrometryNetSolve',
                        lambda **kwargs: solver_hints.append(kwargs['position_hint']))

    recursive_calls = []
    retry_result = object()

    def fakeAutoFit(*args, **kwargs):
        recursive_calls.append(kwargs)
        return retry_result

    original_auto_fit = AutoPlatepar.autoFitPlatepar
    monkeypatch.setattr(AutoPlatepar, 'autoFitPlatepar', fakeAutoFit)

    config = SimpleNamespace(
        latitude=45.0,
        longitude=16.0,
        elevation=100.0,
        width=1920,
        height=1080,
        stationID='TEST',
        fov_w=75.0,
        fps=25.0,
    )
    position_hint = (123.0, 45.0, 20.0)

    result = original_auto_fit(
        '/unused', config, np.empty((0, 3)), ff_name=ff_name,
        verbose=False, position_hint=position_hint)

    assert result is retry_result
    assert solver_hints == [position_hint]
    assert len(recursive_calls) == 1
    assert recursive_calls[0]['wide_fov_search'] is True
    assert recursive_calls[0]['position_hint'] == position_hint
