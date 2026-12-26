""" Unit tests for local and remote astrometry.net solve hints and orientation in RMS.Astrometry. """

from __future__ import print_function, division, absolute_import

import json

from types import SimpleNamespace

import numpy as np
import pytest

import RMS.Astrometry.AstrometryNet as AstrometryNet
import RMS.Astrometry.AstrometryNetNova as AstrometryNetNova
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


@pytest.mark.parametrize('local_available', [False, True])
def testRemoteSolversGetThePositionHint(monkeypatch, local_available):
    """ Every remote attempt (coordinates only, image, fallback server) searches around the given pointing, both
        without the local solver and after it fails.

    Arguments:
        monkeypatch: [pytest fixture] Replaces the solvers.
        local_available: [bool] Whether the local solver is installed (it fails with an error then).
    """

    calls = []

    def failLocalSolve(**kwargs):
        """ A local solver which stops with an error. """
        raise RuntimeError('local failure')

    def remoteSolve(**kwargs):
        """ Record the request: no solution from the coordinates, an error of the first server, a solution. """

        calls.append(kwargs)
        if len(calls) == 1:
            return None
        if len(calls) == 2:
            raise RuntimeError('image upload failed')

        return 'solution'

    monkeypatch.setattr(AstrometryNet, 'ASTROMETRY_NET_AVAILABLE', local_available)
    monkeypatch.setattr(AstrometryNet, 'astrometryNetSolveLocal', failLocalSolve)
    monkeypatch.setattr(AstrometryNet, 'novaAstrometryNetSolve', remoteSolve)

    hint = (123.0, 45.0, 20.0)
    result = AstrometryNet.astrometryNetSolve(img=np.zeros((10, 10), dtype=np.uint8), x_data=np.array([1.0, 2.0]),
                                              y_data=np.array([3.0, 4.0]), position_hint=hint)

    assert result == 'solution'
    assert [call['position_hint'] for call in calls] == [hint]*3
    assert [call['img'] is None for call in calls] == [True, False, True]
    assert [call['api_url'] for call in calls] == [AstrometryNet.PRIMARY_API_URL]*2 \
        + [AstrometryNet.FALLBACK_API_URL]


@pytest.mark.parametrize('position_hint, fields', [
    ((370, 45, 20), {'center_ra': 10.0, 'center_dec': 45.0, 'radius': 20.0}),
    (None, {})])
def testPositionHintUploadFields(monkeypatch, position_hint, fields):
    """ The hint is sent in the fields of the astrometry.net API, and nothing is sent for a search of the whole
        sky. A refused upload is a failed solve (None), so that the next server is tried.

    Arguments:
        monkeypatch: [pytest fixture] Replaces the client of the service.
        position_hint: [tuple] (ra, dec, radius) in degrees, or None.
        fields: [dict] The expected fields of the upload.
    """

    uploads = []

    class RefusingClient(object):
        """ A client whose uploads are recorded and refused. """

        def __init__(self, apiurl=None):
            pass

        def login(self, api_key):
            pass

        def upload(self, **kwargs):
            uploads.append(kwargs)
            return {'status': 'failure'}

    monkeypatch.setattr(AstrometryNetNova, 'Client', RefusingClient)

    result = AstrometryNetNova.novaAstrometryNetSolve(x_data=[1.0, 2.0], y_data=[3.0, 4.0],
                                                      api_url='https://example.invalid/api/',
                                                      position_hint=position_hint)

    assert result is None
    assert {key: uploads[0][key] for key in ('center_ra', 'center_dec', 'radius') if key in uploads[0]} == fields


def testServerWhichDoesNotAnswerIsGivenUp(monkeypatch):
    """ Every request to a plate solving server has a time limit, so a server which doesn't answer can't stop a
        station. """

    timeouts = []

    def _urlopen(request, timeout=None):
        """ Answers of a server which solves the field, up to the download of the solution. """

        timeouts.append(timeout)
        url = request if isinstance(request, str) else request.get_full_url()
        if url.endswith('wcs_file'):
            raise IOError("no answer")

        answer = {'status': 'success', 'session': 'x', 'subid': 1, 'jobs': ['a']}
        return SimpleNamespace(read=lambda: json.dumps(answer).encode())

    monkeypatch.setattr(AstrometryNetNova, 'urlopen', _urlopen)
    monkeypatch.setattr(AstrometryNetNova.time, 'sleep', lambda seconds: None)
    with pytest.raises(IOError):
        AstrometryNetNova.novaAstrometryNetSolve(x_data=np.arange(20.0), y_data=np.arange(20.0),
                                                 api_url='http://127.0.0.1/api/')

    # The login, the upload, the status of the field, that of the job, the calibration and the solution
    assert len(timeouts) >= 5
    assert all(timeout == AstrometryNetNova.URL_TIMEOUT for timeout in timeouts)
