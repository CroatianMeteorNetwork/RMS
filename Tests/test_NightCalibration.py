"""
Tests of the automatic calibration of a classic camera during the night and at its end
(RMS.Astrometry.NightCalibration).

The fits and the scores are replaced by stand-ins whose outcome each test sets, so the tests check the decisions:
when a platepar is fitted, installed, checked and refitted, the retries and their limit, that the installed platepar
is only ever replaced by a better one, that a platepar whose photometry alone fails gets only its photometry
refitted, the reading of the stars of the detection, and the decisions at the end of the night.
"""

from __future__ import print_function, division, absolute_import

import copy
import datetime
import json
import os
import signal
import threading
import time

import numpy as np
import pytest

import RMS.ConfigReader as cr
import RMS.Astrometry.AutoCalibration as ac
import RMS.Astrometry.NightCalibration as nc
from RMS.Formats.Platepar import Platepar


JD0 = 2461000.0


# A vignetting coefficient with which the stand-in photometry fails
BAD_VIGNETTING = 0.0012

# The mask image of the stand-in camera, without a masked part
MASK_IMG = np.full((720, 1280), 255, dtype=np.uint8)


class _Score(object):
    """ A stand-in score: whether its astrometry and its photometry are good, a value which compares
        platepars, and the zero points of the chunks (for the measured sky, see AutoCalibration.judgeSky). """

    def __init__(self, astrometry_ok, value, photometry_ok=True, mag_lev=()):
        self.astrometry_ok, self.photometry_ok, self.value = astrometry_ok, photometry_ok, value
        self.ok = astrometry_ok and photometry_ok
        self.mag_lev = np.array(mag_lev, dtype=np.float64)

    def magLevScatter(self):
        return float(np.std(self.mag_lev)) if (len(self.mag_lev) > 1) else np.nan

    def toDict(self):
        return {'ok': self.ok, 'value': self.value}


def _verdict(score):
    """ The stand-in judgement of a score, its astrometry and photometry separately. """

    astrometry_reasons = [] if score.astrometry_ok else ['astrometry fails']
    photometry_reasons = [] if score.photometry_ok else ['photometry fails']

    return {'ok': score.ok, 'reasons': astrometry_reasons + photometry_reasons,
            'astrometry_ok': score.astrometry_ok, 'astrometry_reasons': astrometry_reasons,
            'photometry_ok': score.photometry_ok, 'photometry_reasons': photometry_reasons}


def _platepar(value):
    """ A platepar whose quality is its mag_lev (the stand-in scores read it). """

    pp = Platepar()
    pp.X_res, pp.Y_res = 1280, 720
    pp.mag_lev = value

    return pp


def _chunks(minutes, start=0):
    """ Chunks every minute, from the given minute, as (name, jd, stars). """

    return [('FF_XX0001_{:06d}.fits'.format(start + m), JD0 + (start + m)/1440.0, np.zeros((40, 8)))
            for m in range(minutes)]


@pytest.fixture
def setup(tmp_path, monkeypatch):
    """ A config with the platepar installed in a temporary directory, and stand-ins for the fits and scores.

    Return:
        (config, night_dir, plan): plan sets the outcomes: 'first' (list of the values of the first fits, None
            for a failure, a negative value for a platepar which fails on held-out chunks), 'refit' (value of
            the refits, None for a failure), 'good_above' (a platepar is good on new stars if its value is
            above it), 'first_vignetting' (vignetting coefficient of the first fits), 'photometry_fails' (the
            photometry of a platepar with BAD_VIGNETTING fails), 'sky_photometric' (False: the refit of the
            photometry finds haze, and the zero points of the chunks of the scores scatter by 0.2 mag), and
            'calls' records the fits.
    """

    # The chunks of _chunks are a minute long
    config = cr.Config()
    config.fps = 256/60.0
    config.config_file_path = str(tmp_path/"config")
    os.makedirs(config.config_file_path)
    night_dir = str(tmp_path/"night")
    os.makedirs(night_dir)

    plan = {'first': [], 'refit': None, 'good_above': 0, 'calls': [], 'sky_photometric': True,
            'photometry_fails': False}

    def _fitCandidate(chunk_dirs, pool, held_out, catalog_stars, config, **kwargs):
        plan['calls'].append(('first', len(pool), kwargs.get('fit_vignetting')))
        value = plan['first'].pop(0) if plan['first'] else None
        if value is None:
            return None, {'reason': 'no fit'}
        platepar = _platepar(value)
        platepar.vignetting_coeff = plan.get('first_vignetting', platepar.vignetting_coeff)
        if (kwargs.get('judge_photometry', True) and plan['photometry_fails']
                and (platepar.vignetting_coeff == BAD_VIGNETTING)):
            return None, {'reason': 'only 0 sections are good on the held-out chunks'}
        assert kwargs['first_fit']
        return platepar, {}

    def _jointFit(dir_paths, platepar, config, **kwargs):
        plan['calls'].append(('refit', platepar.mag_lev, kwargs.get('max_chunks')))
        plan['holdout_names'] = kwargs.get('holdout_names')
        plan['joint_kwargs'] = kwargs
        if plan['refit'] is None:
            return None, None
        report = {'qc': {'ok': plan.get('qc_ok', True), 'failed': [] if plan.get('qc_ok', True) else ['converged'],
                         'checks': []},
                  'nights': [], 'held_out': [], 'distortion_type': 'radial7-odd', 'chunks': 0, 'match_radius': 1,
                  'lim_mag': 6, 'snr_min': 0, 'iterations': [{'iteration': 0, 'recalibrated': 0, 'stats': None}]}

        # The joint fit keeps the photometry of its start
        fitted = _platepar(plan['refit'])
        fitted.vignetting_coeff = platepar.vignetting_coeff
        return fitted, report

    def _score(platepar, chunks, *args, **kwargs):
        bad_photometry = plan['photometry_fails'] and (platepar.vignetting_coeff == BAD_VIGNETTING)

        # The zero points of the chunks at the platepar's, scattering on a sky with haze
        zero_points = np.full(10, platepar.mag_lev)
        if not plan['sky_photometric']:
            zero_points[::2] -= 0.4
        return _Score(platepar.mag_lev > plan['good_above'], platepar.mag_lev,
                      photometry_ok=(not bad_photometry), mag_lev=zero_points)

    def _refitFailingPhotometry(platepar, score, fit_chunks, held_out, catalog_stars, config, **kwargs):
        plan['calls'].append(('photometry', platepar.mag_lev, len(fit_chunks), len(held_out)))
        if not plan['sky_photometric']:
            return None, {'reliable': False, 'reason': 'the sky is not photometric: haze'}
        refitted = copy.deepcopy(platepar)
        refitted.vignetting_coeff = 0.0005
        return refitted, {'reliable': True, 'reason': 'photometry refitted'}

    monkeypatch.setattr(ac, 'fitCandidate', _fitCandidate)
    monkeypatch.setattr(ac, 'scorePlatepar', _score)
    monkeypatch.setattr(ac, 'judgeScore', lambda score: (score.ok, [] if score.ok else ['fails']))
    monkeypatch.setattr(ac, 'judgeScoreSplit', _verdict)
    monkeypatch.setattr(ac, 'refitFailingPhotometry', _refitFailingPhotometry)
    monkeypatch.setattr(ac, 'candidateIsBetter', lambda cand, cur: (cand.value > cur.value,
                                                                    'value {:.1f}'.format(cand.value)))
    monkeypatch.setattr(ac, 'clearChunks', lambda chunks, *args, **kwargs: list(chunks))
    monkeypatch.setattr(ac, '_loadCatalog', lambda config, jd, lim_mag=None: None)
    monkeypatch.setattr(nc, '_quietJointFit', _jointFit)
    monkeypatch.setattr(nc, '_mask', lambda config, night_dir: None)
    monkeypatch.setattr(nc, 'writeChunks', lambda *args, **kwargs: None)
    monkeypatch.setattr(nc, 'skyStable', lambda chunks, now_jd: True)
    _vignettingStandIn(monkeypatch, plan)

    return config, night_dir, plan


def _vignettingStandIn(monkeypatch, plan):
    """ A stand-in refit of the vignetting: it records the value of the platepar it refits ('vig_calls') and,
        if plan['vig_kept'], returns a copy whose value is higher by 0.25. """

    plan.setdefault('vig_kept', False)
    plan.setdefault('vig_calls', [])

    def _refitVignetting(platepar, chunks, catalog_stars, config, ff_frames=256, mask=None):
        plan['vig_calls'].append(platepar.mag_lev)
        plan['vig_chunks'] = [chunk[0] for chunk in chunks]
        if plan['vig_kept']:
            refitted = copy.deepcopy(platepar)
            refitted.mag_lev += 0.25
            return refitted, {'kept': True, 'reason': 'better'}
        return platepar, {'kept': False, 'reason': 'not better'}

    monkeypatch.setattr(ac, 'refitVignetting', _refitVignetting)


def _run(calibration, minutes):
    """ The calibration of the night stepped every minute up to the given minute. """

    actions = []
    for m in range(1, minutes + 1):
        action = calibration.update(_chunks(m))
        if action:
            actions.append((m, action))

    return actions


def _installed(config):
    """ The value of the installed platepar, None if there is none. """

    pp = ac._platepar(nc.installPath(config), False)
    return None if pp is None else pp.mag_lev


def test_first_platepar_installed_then_checked_and_refitted(setup):
    """ The first platepar is installed as soon as there are enough clear chunks; after the check time it is
        checked on new stars and refitted, the better refit is installed, and when it is good the night is done. """

    config, night_dir, plan = setup
    plan['first'] = [2.0]
    plan['refit'] = 3.0
    plan['good_above'] = 1.5

    calibration = nc.NightCalibration(config, night_dir)
    actions = _run(calibration, 120)

    # Installed at the first chunk count which allows a fit
    assert actions[0][0] == ac.MIN_CLEAR_CHUNKS
    assert 'installed the first platepar' in actions[0][1]

    # Checked after the check time on new chunks, the refit installed and the night done
    check_minute = ac.MIN_CLEAR_CHUNKS + int(config.auto_calibration_check_min)
    assert actions[1][0] == check_minute
    assert 'installed the refit' in actions[1][1] and 'done for the night' in actions[1][1]
    assert len(actions) == 2
    assert _installed(config) == 3.0
    assert calibration.state['done'] and (calibration.state['attempts'] == 2)

    # The refit started from the installed platepar, with a bounded number of chunks; the first fit fitted the
    #   vignetting (no flat)
    assert plan['calls'][1] == ('refit', 2.0, nc.NIGHT_REFIT_MAX_CHUNKS)
    assert plan['calls'][0][2] is True

    # The first platepar is kept as replaced
    assert any(name.startswith('replaced_') for name in os.listdir(config.config_file_path))


def test_failed_fits_are_retried_up_to_the_limit(setup):
    """ A first fit which fails (no fit, or failing on held-out chunks) is retried after the retry time, at most
        auto_calibration_max_fits times a night; nothing is installed. """

    config, night_dir, plan = setup
    plan['first'] = [None, -1.0, None, None, None, None]
    plan['good_above'] = 0.0

    calibration = nc.NightCalibration(config, night_dir)
    actions = _run(calibration, 200)

    attempts = [m for m, action in actions if 'first fit' in action]
    assert len(attempts) == config.auto_calibration_max_fits
    assert np.all(np.diff(attempts) == int(config.auto_calibration_retry_min))
    assert 'no more attempts' in actions[-1][1]
    assert _installed(config) is None


def test_installed_platepar_never_replaced_by_a_worse_one(setup):
    """ A refit which isn't better is not installed; while the installed platepar fails on new stars, the next
        attempt comes after the retry time with stars after the last check, until the limit. """

    config, night_dir, plan = setup
    plan['first'] = [1.0]
    plan['refit'] = 0.5
    plan['good_above'] = 0.9

    # The first platepar is good on its held-out chunks, then fails on the new stars
    calibration = nc.NightCalibration(config, night_dir)
    calibration.update(_chunks(ac.MIN_CLEAR_CHUNKS))
    assert _installed(config) == 1.0
    plan['good_above'] = 5.0
    actions = _run(calibration, 300)

    refits = [(m, action) for m, action in actions if action.startswith('attempt')]
    assert len(refits) == config.auto_calibration_max_fits - 1
    assert all('kept the installed platepar' in action for _, action in refits)
    assert _installed(config) == 1.0

    # The first check after the check time, the next ones after the retry time
    minutes = [m for m, _ in refits]
    assert minutes[0] == ac.MIN_CLEAR_CHUNKS + int(config.auto_calibration_check_min)
    assert np.all(np.diff(minutes) == int(config.auto_calibration_retry_min))


def test_platepar_of_the_operator_is_kept(setup, monkeypatch):
    """ A platepar which the operator installs during the night is never replaced, neither before a fit nor when it
        comes during one. """

    config, night_dir, plan = setup
    plan['first'] = [2.0, 2.0]

    # Before the first fit
    calibration = nc.NightCalibration(config, night_dir)
    assert calibration.update(_chunks(ac.MIN_CLEAR_CHUNKS - 1)) is None
    ac.writePlatepar(_platepar(5.0), nc.installPath(config))
    assert 'got a platepar in the meantime' in calibration.update(_chunks(ac.MIN_CLEAR_CHUNKS))
    assert not plan['calls']
    assert (_installed(config) == 5.0) and calibration.state['done']

    # During the first fit
    os.remove(nc.installPath(config))
    os.remove(os.path.join(night_dir, nc.STATE_NAME))
    fitCandidate = ac.fitCandidate

    def _slowFit(*args, **kwargs):
        ac.writePlatepar(_platepar(6.0), nc.installPath(config))
        return fitCandidate(*args, **kwargs)

    monkeypatch.setattr(ac, 'fitCandidate', _slowFit)
    calibration = nc.NightCalibration(config, night_dir)
    assert 'got a platepar in the meantime' in calibration.update(_chunks(ac.MIN_CLEAR_CHUNKS))
    assert (_installed(config) == 6.0) and calibration.state['done']

    # After the first platepar was installed, during its refit
    monkeypatch.setattr(ac, 'fitCandidate', fitCandidate)
    plan['first'], plan['refit'] = [2.0], 3.0
    jointFit = nc._quietJointFit

    def _slowRefit(*args, **kwargs):
        ac.writePlatepar(_platepar(7.0), nc.installPath(config))
        os.utime(nc.installPath(config), (1e9, 1e9))
        return jointFit(*args, **kwargs)

    monkeypatch.setattr(nc, '_quietJointFit', _slowRefit)
    os.remove(nc.installPath(config))
    os.remove(os.path.join(night_dir, nc.STATE_NAME))
    calibration = nc.NightCalibration(config, night_dir)
    assert 'installed the first platepar' in calibration.update(_chunks(ac.MIN_CLEAR_CHUNKS))
    minutes = ac.MIN_CLEAR_CHUNKS + int(config.auto_calibration_check_min) + 1
    assert 'got a platepar in the meantime' in calibration.update(_chunks(minutes))
    assert (_installed(config) == 7.0) and calibration.state['done']


def test_check_waits_for_new_stars(setup):
    """ The check needs enough clear chunks taken after the installed platepar: without new clear chunks (e.g.
        clouds after the install) nothing is done and no attempt is counted. """

    config, night_dir, plan = setup
    plan['first'] = [1.0]
    plan['refit'] = 2.0

    calibration = nc.NightCalibration(config, night_dir)
    calibration.update(_chunks(ac.MIN_CLEAR_CHUNKS))
    assert calibration.state['attempts'] == 1

    # Long after the check time, but no chunk after the install
    late = [(name, JD0 + 0.5, stars) for name, _, stars in _chunks(ac.MIN_CLEAR_CHUNKS)]
    calibration.state['installed_jd'] = calibration.state['check_from_jd'] = JD0 + 0.5
    calibration.state['next_attempt_jd'] = JD0
    assert calibration.update(late) is None
    assert calibration.state['attempts'] == 1


def test_state_survives_a_restart(setup):
    """ The state is kept in the night directory: a calibration started again (e.g. after a restart of the
        capture) continues where the previous one was. """

    config, night_dir, plan = setup
    plan['first'] = [1.0]

    calibration = nc.NightCalibration(config, night_dir)
    calibration.update(_chunks(ac.MIN_CLEAR_CHUNKS))

    again = nc.NightCalibration(config, night_dir)
    assert again.state['attempts'] == 1
    assert again.state['installed'] == nc.installPath(config)
    assert again.update(_chunks(ac.MIN_CLEAR_CHUNKS + 1)) is None


def test_dry_run_installs_nothing(setup):
    """ In a dry run the platepars are saved as candidates next to the install path, which stays empty. """

    config, night_dir, plan = setup
    plan['first'] = [1.0]

    calibration = nc.NightCalibration(config, night_dir, dry_run=True)
    calibration.update(_chunks(ac.MIN_CLEAR_CHUNKS))

    assert not os.path.isfile(nc.installPath(config))
    assert os.path.isfile(os.path.join(config.config_file_path, 'candidate_' + config.platepar_name))


def test_flat_fielded_camera_fits_no_vignetting(setup):
    """ A camera with a flat gets no vignetting fit in its first platepar. """

    config, night_dir, plan = setup
    config.use_flat = True
    plan['first'] = [1.0]

    nc.NightCalibration(config, night_dir).update(_chunks(ac.MIN_CLEAR_CHUNKS))
    assert plan['calls'][0][2] is False


def test_read_detection_backups(tmp_path):
    """ The stars of the detection are read from its backup files once each, as CALSTARS rows; files which can't
        be read yet are read later. """

    from RMS.Pickling import savePickle
    from RMS.QueuedPool import BackupContainer

    night_dir = str(tmp_path)
    star_data = ['FF_A.fits', [10.0, 20.0], [5.0, 6.0], [100, 200], [1000, 2000], [2.0, 2.5], [30, 40], [8.0, 9.0],
                 [0, 1]]
    savePickle(BackupContainer(['dir', 'FF_A.fits'], ['FF_A.fits', star_data, [], {}]), night_dir,
               'rms_queue_bkup_1_abc.pickle')
    savePickle(BackupContainer(['dir', 'FF_B.fits'], ['FF_B.fits', ['FF_B.fits', [], [], [], [], [], [], [], []],
                                                      [], {}]), night_dir, 'rms_queue_bkup_2_abc.pickle')
    with open(os.path.join(night_dir, 'rms_queue_bkup_3_abc.pickle'), 'w') as f:
        f.write('partial')

    seen = set()
    chunks = nc.readDetectionBackups(night_dir, seen)
    assert [name for name, _ in chunks] == ['FF_A.fits']
    rows = chunks[0][1]
    assert rows.shape == (2, 8)
    assert list(rows[0]) == [5.0, 10.0, 1000, 100, 2.0, 30, 8.0, 0]

    # Read once; the partial file is tried again
    assert nc.readDetectionBackups(night_dir, seen) == []
    assert 'rms_queue_bkup_3_abc.pickle' not in seen


def _endOfNight(setup, monkeypatch, platepar, fitted_tonight, chunks=240, recording_follows=False):
    """ The end of the night with the given platepar, on chunks of the given number of minutes. """

    config, night_dir, plan = setup
    monkeypatch.setattr(ac, 'readChunks', lambda night_dir, config, file_name=None: (_chunks(chunks), 256))
    if fitted_tonight:
        nc.writeState(night_dir, dict(nc.readState(night_dir), installed=nc.installPath(config)))
    path = nc.installPath(config)
    if platepar is not None:
        ac.writePlatepar(platepar, path)

    return nc.endOfNightCalibration(config, night_dir, 'CALSTARS.txt', platepar, path, 'json', nproc=1,
                                    recording_follows=recording_follows)


def test_end_of_night_installs_a_good_joint_fit(setup, monkeypatch):
    """ The platepar installed tonight is refitted on the whole night, and the fit which is good its quality
        control is installed and used for the night. """

    config, night_dir, plan = setup
    plan['refit'] = 3.0

    platepar, path, fmt = _endOfNight(setup, monkeypatch, _platepar(1.0), True)
    assert platepar.mag_lev == 3.0
    assert _installed(config) == 3.0
    assert os.path.isfile(os.path.join(night_dir, 'auto_calibration_joint_report.txt'))

    # The quality control limits of a night: hours of clear sky over a share of the night
    assert plan['calls'][-1] == ('refit', 1.0, nc.END_MAX_CHUNKS)


def test_end_of_night_keeps_the_platepar_when_the_fit_fails(setup, monkeypatch):
    """ A joint fit which fails its quality control is not installed, the platepar of the night is kept. """

    config, night_dir, plan = setup
    plan['refit'] = 3.0
    plan['qc_ok'] = False

    platepar, path, fmt = _endOfNight(setup, monkeypatch, _platepar(1.0), True)
    assert platepar.mag_lev == 1.0
    assert _installed(config) == 1.0


def test_end_of_night_keeps_a_good_existing_platepar(setup, monkeypatch):
    """ An existing platepar (not fitted tonight) which is good on the night's stars is kept without a fit; one
        which fails is refitted. """

    config, night_dir, plan = setup
    plan['refit'] = 3.0
    plan['good_above'] = 0.5

    platepar, _, _ = _endOfNight(setup, monkeypatch, _platepar(1.0), False)
    assert platepar.mag_lev == 1.0
    assert not [call for call in plan['calls'] if call[0] == 'refit']

    plan['good_above'] = 2.0
    platepar, _, _ = _endOfNight(setup, monkeypatch, _platepar(1.0), False)
    assert platepar.mag_lev == 3.0


def test_end_of_night_without_time_for_the_fit(setup, monkeypatch):
    """ When the next recording starts soon there is no joint fit, as the recording waits for the processing. A night
        which is processed again by hand has no such limit. The fit itself has a time limit. """

    config, night_dir, plan = setup
    plan['refit'] = 3.0
    monkeypatch.setattr(ac, 'readChunks', lambda night_dir, config, file_name=None: (_chunks(240), 256))
    hours = {'left': nc.REFIT_MIN_FREE_HOURS - 0.1}
    monkeypatch.setattr(nc, '_hoursToRecording', lambda config, now: hours['left'])
    nc.writeState(night_dir, dict(nc.readState(night_dir), installed=nc.installPath(config)))

    def _night(recording_follows):
        ac.writePlatepar(_platepar(1.0), nc.installPath(config))
        plan['calls'] = []
        platepar, _, _ = nc.endOfNightCalibration(config, night_dir, 'CALSTARS.txt', _platepar(1.0),
                                                  nc.installPath(config), 'json', nproc=1,
                                                  recording_follows=recording_follows)
        return platepar.mag_lev, len([call for call in plan['calls'] if call[0] == 'refit'])

    assert _night(True) == (1.0, 0)
    assert _night(False) == (3.0, 1)
    hours['left'] = nc.REFIT_MIN_FREE_HOURS + 0.1
    assert _night(True) == (3.0, 1)
    assert plan['joint_kwargs']['stop_check'].hours == nc.END_MAX_FIT_HOURS

    # Nor is a first platepar fitted, the plate solving servers can take long to answer
    os.remove(nc.installPath(config))
    for left, n_fits in ((nc.REFIT_MIN_FREE_HOURS - 0.1, 0), (nc.REFIT_MIN_FREE_HOURS + 0.1, 1)):
        hours['left'] = left
        plan['calls'] = []
        nc.endOfNightCalibration(config, night_dir, 'CALSTARS.txt', None, None, None, nproc=1, recording_follows=True)
        assert len([call for call in plan['calls'] if call[0] == 'first']) == n_fits


def test_end_of_night_keeps_a_platepar_installed_during_the_fit(setup, monkeypatch):
    """ A platepar which the operator installs during the joint fit of the night is kept, whether the fit is good or
        not. The night, which was recorded before it, is reduced with the previous one, whose refinement isn't saved
        to the platepar of the operator. """

    config, night_dir, plan = setup
    plan['refit'] = 3.0
    jointFit = nc._quietJointFit

    def _slowFit(*args, **kwargs):
        ac.writePlatepar(_platepar(6.0), nc.installPath(config))
        os.utime(nc.installPath(config), (1e9, 1e9))
        return jointFit(*args, **kwargs)

    monkeypatch.setattr(nc, '_quietJointFit', _slowFit)
    for plan['qc_ok'] in (True, False):
        platepar, path, _ = _endOfNight(setup, monkeypatch, _platepar(1.0), True)
        assert platepar.mag_lev == 1.0
        assert _installed(config) == 6.0

        # The processing reads the platepar of the night from its path
        assert path == os.path.join(night_dir, config.platepar_name)
        assert ac._platepar(path, config.use_flat).mag_lev == 1.0
        os.remove(path)


def test_stopped_end_of_night_is_fitted_the_next_night(setup, monkeypatch):
    """ Ctrl+C gives up the joint fit at the end of a night. For an existing platepar this isn't the fit of the next
        days. """

    config, night_dir, plan = setup
    plan['good_above'] = 2.0
    stopping = {'now': True}
    monkeypatch.setattr(ac, 'readChunks', lambda night_dir, config, file_name=None: (_chunks(240), 256))
    monkeypatch.setattr(nc, '_hoursToRecording', lambda config, now: 9.0)
    path = nc.installPath(config)
    ac.writePlatepar(_platepar(1.0), path)

    def _night():
        nc.endOfNightCalibration(config, night_dir, 'CALSTARS.txt', _platepar(1.0), path, 'json', nproc=1,
                                 recording_follows=True, stopped=lambda: stopping['now'])
        return nc._readRefitState(config)

    assert _night() == {}
    stopping['now'] = False
    assert 'last_night_fit_utc' in _night()


def test_end_of_night_without_enough_clear_sky_for_the_fit(setup, monkeypatch):
    """ A joint fit which can't meet its quality control, as the sky was clear for too short, isn't made at all. For
        an existing platepar it doesn't count as the fit of the next days, so the next clear night gets one. """

    config, night_dir, plan = setup
    plan['refit'] = 3.0
    plan['good_above'] = 2.0
    monkeypatch.setattr(nc, '_hoursToRecording', lambda config, now: 9.0)

    def _night(minutes, clear_minutes, fitted_tonight=False):
        """ The value of the platepar and the number of joint fits after a night with clear sky at its start. """

        monkeypatch.setattr(ac, 'clearChunks', lambda chunks, *args, **kwargs: list(chunks)[:clear_minutes])
        plan['calls'] = []
        platepar, _, _ = _endOfNight(setup, monkeypatch, _platepar(1.0), fitted_tonight, chunks=minutes,
                                     recording_follows=True)
        return platepar.mag_lev, len([call for call in plan['calls'] if call[0] == 'refit'])

    # Clear for less than 2 h, then for less than half of a longer night
    assert _night(120, 110) == (1.0, 0)
    assert _night(600, 290) == (1.0, 0)
    assert nc._readRefitState(config) == {}

    # The next night is clear for long enough
    assert _night(600, 310) == (3.0, 1)

    # The same for a platepar which was installed during the night
    assert _night(600, 290, fitted_tonight=True) == (1.0, 0)
    assert _night(600, 310, fitted_tonight=True) == (3.0, 1)


def test_failing_platepar_is_not_fitted_every_night(setup, monkeypatch):
    """ An existing platepar whose astrometry keeps failing while its joint fit fails the quality control is fitted
        again only after some days. The time is saved before the fit, so a computer which can't do it (e.g. it runs
        out of memory) doesn't try it every night. """

    config, night_dir, plan = setup
    plan['refit'] = 3.0
    plan['good_above'] = 2.0
    plan['qc_ok'] = False
    monkeypatch.setattr(nc, '_hoursToRecording', lambda config, now: 9.0)

    def _fits(recording_follows=True):
        plan['calls'] = []
        platepar, _, _ = _endOfNight(setup, monkeypatch, _platepar(1.0), False, recording_follows=recording_follows)
        assert platepar.mag_lev == 1.0
        return len([call for call in plan['calls'] if call[0] == 'refit'])

    # A night which is processed again by hand always gets its fit, and doesn't take the one of the station
    assert _fits(recording_follows=False) == 1
    assert _fits(recording_follows=False) == 1

    assert _fits() == 1
    assert _fits() == 0

    # Some days later
    state = nc._readRefitState(config)
    then = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=nc.END_RETRY_DAYS + 0.1)
    nc._writeRefitState(config, dict(state, last_night_fit_utc=nc._timeText(then)))
    assert _fits() == 1

    # A fit which ends the whole program
    def _crash(*args, **kwargs):
        raise SystemExit

    nc._writeRefitState(config, {})
    monkeypatch.setattr(nc, '_quietJointFit', _crash)
    with pytest.raises(SystemExit):
        _fits()
    assert _fits() == 0

    # The platepar which was installed tonight is fitted on the whole night in any case
    nc.writeState(night_dir, dict(nc.readState(night_dir), installed=nc.installPath(config)))
    with pytest.raises(SystemExit):
        _fits()


def test_end_of_night_without_a_platepar(setup, monkeypatch):
    """ Without a platepar (e.g. the night processed again, or no clear sky during the night) one is fitted from
        scratch on the night and refitted; if the joint fit fails, the one from scratch is installed if it
        is good. """

    config, night_dir, plan = setup
    plan['first'] = [1.0, 1.0]
    plan['refit'] = 3.0
    plan['qc_ok'] = False

    platepar, _, _ = _endOfNight(setup, monkeypatch, None, False)
    assert platepar.mag_lev == 1.0
    assert _installed(config) == 1.0


def test_end_of_night_without_clear_sky(setup, monkeypatch):
    """ A night with too little clear sky changes nothing. """

    config, night_dir, plan = setup
    plan['refit'] = 3.0

    platepar, _, _ = _endOfNight(setup, monkeypatch, _platepar(1.0), True, chunks=ac.MIN_CLEAR_CHUNKS - 1)
    assert platepar.mag_lev == 1.0
    assert not plan['calls']


def test_sky_stable():
    """ The sky is stable once the stars per chunk stop growing: not while they grow at dusk, nor without enough
        chunks to compare. """

    def _night(counts):
        return [('FF_{:d}'.format(m), JD0 + m/1440.0, np.zeros((n, 8))) for m, n in enumerate(counts)]

    dusk = _night([10 + 5*m for m in range(20)])
    assert not nc.skyStable(dusk, dusk[-1][1])

    dark = _night([100]*20)
    assert nc.skyStable(dark, dark[-1][1])

    assert not nc.skyStable(dark[:3], dark[2][1])


def test_night_calibration_process_starts_and_stops(tmp_path):
    """ The calibration of the night runs in its own process next to the capture and stops when the capture ends,
        also while it waits for new stars. StartCapture starts it only for a camera without a platepar when the
        automatic calibration is on. """

    import time

    import RMS.StartCapture as sc

    config = cr.Config()
    config.config_file_path = str(tmp_path/"config")
    os.makedirs(config.config_file_path)
    night_dir = str(tmp_path/"night")
    os.makedirs(night_dir)

    # Turned off: nothing starts
    config.auto_calibration = False
    sc.startNightCalibration(config, night_dir)
    assert night_dir not in sc.NIGHT_CALIBRATIONS

    # On (the default), without a platepar: it runs until it is stopped
    config.auto_calibration = cr.Config().auto_calibration
    assert config.auto_calibration
    sc.startNightCalibration(config, night_dir)
    calibration = sc.NIGHT_CALIBRATIONS[night_dir]
    time.sleep(1)
    assert calibration.process.is_alive()
    start = time.time()
    sc.stopNightCalibration(night_dir)
    assert not calibration.process.is_alive()
    assert time.time() - start < 30
    assert night_dir not in sc.NIGHT_CALIBRATIONS

    # With a platepar nothing starts
    with open(nc.installPath(config), 'w') as f:
        f.write('{}')
    sc.startNightCalibration(config, night_dir)
    assert night_dir not in sc.NIGHT_CALIBRATIONS

    # Unless the calibration of the night installed it and isn't done (the capture was restarted): it resumes
    nc.writeState(night_dir, dict(nc.readState(night_dir), installed=nc.installPath(config), done=False))
    sc.startNightCalibration(config, night_dir)
    assert night_dir in sc.NIGHT_CALIBRATIONS
    sc.stopNightCalibration(night_dir)

    # A finished calibration doesn't start again
    nc.writeState(night_dir, dict(nc.readState(night_dir), done=True))
    sc.startNightCalibration(config, night_dir)
    assert night_dir not in sc.NIGHT_CALIBRATIONS


def test_killed_night_calibration_does_not_block_the_capture(tmp_path):
    """ When the process of the calibration was killed (e.g. by the system, when the memory was full), the end of the
        capture doesn't wait for it. """

    config = cr.Config()
    config.config_file_path = str(tmp_path)
    calibration = nc.NightCalibrationProcess(config, str(tmp_path))
    time.sleep(2)
    os.kill(calibration.process.pid, signal.SIGKILL)
    calibration.process.join(10)

    # In a thread, so the test ends if it blocks
    stopping = threading.Thread(target=calibration.stop)
    stopping.daemon = True
    stopping.start()
    stopping.join(30)
    assert not stopping.is_alive()


def test_platepar_of_the_last_attempt_is_checked(setup):
    """ A first platepar installed by the last allowed attempt is still checked on new stars after the check time
        (without another fit), which ends the night. """

    config, night_dir, plan = setup
    config.auto_calibration_max_fits = 1
    plan['first'] = [2.0]
    plan['refit'] = 3.0
    plan['good_above'] = 1.0

    calibration = nc.NightCalibration(config, night_dir)
    actions = _run(calibration, 120)

    assert 'installed the first platepar' in actions[0][1]
    assert actions[1][0] == ac.MIN_CLEAR_CHUNKS + int(config.auto_calibration_check_min)
    assert 'checked the platepar of the last attempt' in actions[1][1] and 'done for the night' in actions[1][1]
    assert len(actions) == 2
    assert not [call for call in plan['calls'] if call[0] == 'refit']
    assert calibration.state['done'] and (calibration.state['attempts'] == 1)
    assert _installed(config) == 2.0


def test_photometry_alone_failing_during_the_night_refits_only_the_photometry(setup):
    """ When only the photometry of the installed platepar fails on new stars, the distortion isn't refitted
        with the joint fit: only the photometry is refitted (on the chunks before the new ones, judged on the
        new ones) and installed, which ends the night as the platepar is then good. """

    config, night_dir, plan = setup
    plan['first'] = [2.0]
    plan['first_vignetting'] = BAD_VIGNETTING
    plan['refit'] = 3.0
    plan['good_above'] = 1.5

    # The first platepar is good on its held-out chunks, then its photometry fails on the new stars
    calibration = nc.NightCalibration(config, night_dir)
    calibration.update(_chunks(ac.MIN_CLEAR_CHUNKS))
    assert _installed(config) == 2.0
    plan['photometry_fails'] = True
    actions = _run(calibration, 120)

    assert 'installed the refitted photometry' in actions[0][1] and 'done for the night' in actions[0][1]
    assert not [call for call in plan['calls'] if call[0] == 'refit']
    assert [call[1] for call in plan['calls'] if call[0] == 'photometry'] == [2.0]
    platepar = ac._platepar(nc.installPath(config), False)
    assert (platepar.mag_lev == 2.0) and (platepar.vignetting_coeff == pytest.approx(0.0005))
    entry = calibration.state['history'][-1]
    assert entry['verdict']['photometry_ok'] and entry['photometry']['reliable']


def test_first_platepar_with_a_failing_photometry(setup):
    """ A camera without a platepar gets the first one whose astrometry is good. A photometry which fails is written
        to the log, and refitted by the next attempt. """

    config, night_dir, plan = setup
    plan['first'] = [2.0]
    plan['first_vignetting'] = BAD_VIGNETTING
    plan['good_above'] = 1.5
    plan['photometry_fails'] = True

    calibration = nc.NightCalibration(config, night_dir)
    actions = _run(calibration, 120)

    # Installed by the first attempt
    assert actions[0][0] == ac.MIN_CLEAR_CHUNKS
    assert 'installed the first platepar' in actions[0][1] and 'photometry is not reliable yet' in actions[0][1]
    first = calibration.state['history'][0]
    assert first['verdict']['astrometry_ok'] and (not first['verdict']['photometry_ok'])

    # The next one only refits the photometry, and the platepar is good then
    assert 'installed the refitted photometry' in actions[1][1] and 'done for the night' in actions[1][1]
    platepar = ac._platepar(nc.installPath(config), False)
    assert (platepar.mag_lev == 2.0) and (platepar.vignetting_coeff == pytest.approx(0.0005))


@pytest.mark.parametrize("photometric", [True, False])
def test_first_platepar_at_the_end_of_the_night_with_a_failing_photometry(setup, monkeypatch, photometric):
    """ A platepar fitted from scratch at the end of the night only needs a good astrometry too. Its photometry is
        refitted after the joint fit, or recorded as not reliable if there was haze. """

    config, night_dir, plan = setup
    plan['first'] = [2.0]
    plan['first_vignetting'] = BAD_VIGNETTING
    plan['refit'] = 3.0
    plan['good_above'] = 1.5
    plan['photometry_fails'] = True
    plan['sky_photometric'] = photometric

    result, _, _ = _endOfNight(setup, monkeypatch, None, False)
    assert result.mag_lev == 3.0
    assert result.vignetting_coeff == pytest.approx(0.0005 if photometric else BAD_VIGNETTING)
    assert nc.readState(night_dir)['end_of_night']['photometry']['reliable'] is photometric


def test_start_which_is_not_good_is_never_installed(setup, monkeypatch):
    """ A platepar fitted from scratch at the end of the night which isn't good yet starts the joint fit. Only the
        joint fit can be installed: if it fails, the camera still has no platepar. """

    config, night_dir, plan = setup
    plan['good_above'] = 1.0
    plan['photometry_fails'] = True
    plan['first_vignetting'] = BAD_VIGNETTING

    # The joint fit is good
    plan['first'] = [0.5]
    plan['refit'] = 3.0
    result, _, _ = _endOfNight(setup, monkeypatch, None, False)
    assert (result.mag_lev == 3.0) and (_installed(config) == 3.0)
    assert ('refit', 0.5) in [call[:2] for call in plan['calls']]

    # The joint fit fails
    os.remove(nc.installPath(config))
    plan['first'] = [0.5]
    plan['refit'] = None
    result, _, _ = _endOfNight(setup, monkeypatch, None, False)
    assert (result is None) and (_installed(config) is None)


def test_photometry_failing_on_haze_during_the_night_is_recorded(setup):
    """ On a sky with haze the photometry which fails alone isn't refitted, nor the distortion: the installed
        platepar is kept, the photometry of the new stars is recorded as unreliable, and it is checked again
        after the retry time, up to the limit of the attempts. """

    config, night_dir, plan = setup
    plan['first'] = [2.0]
    plan['first_vignetting'] = BAD_VIGNETTING
    plan['refit'] = 3.0
    plan['good_above'] = 1.5
    plan['sky_photometric'] = False

    calibration = nc.NightCalibration(config, night_dir)
    calibration.update(_chunks(ac.MIN_CLEAR_CHUNKS))
    plan['photometry_fails'] = True
    actions = _run(calibration, 300)

    attempts = [action for _, action in actions if action.startswith('attempt')]
    assert len(attempts) == config.auto_calibration_max_fits - 1
    assert all('photometry not reliable' in action for action in attempts)
    assert not [call for call in plan['calls'] if call[0] == 'refit']
    platepar = ac._platepar(nc.installPath(config), False)
    assert (platepar.mag_lev == 2.0) and (platepar.vignetting_coeff == pytest.approx(BAD_VIGNETTING))
    assert all(entry['photometry']['reliable'] is False for entry in calibration.state['history']
               if 'photometry' in entry)


def test_end_of_night_photometry_alone_failing(setup, monkeypatch):
    """ An existing platepar whose photometry alone fails on the night's stars isn't refitted with the joint
        fit: only its photometry is refitted and installed; on a sky with haze the platepar is kept and the
        photometry of the night is recorded as unreliable. The judgement is recorded with the night. """

    config, night_dir, plan = setup
    plan['refit'] = 3.0
    plan['good_above'] = 0.5
    plan['photometry_fails'] = True
    platepar = _platepar(1.0)
    platepar.vignetting_coeff = BAD_VIGNETTING

    result, _, _ = _endOfNight(setup, monkeypatch, platepar, False)
    assert not [call for call in plan['calls'] if call[0] == 'refit']
    assert (result.mag_lev == 1.0) and (result.vignetting_coeff == pytest.approx(0.0005))
    record = nc.readState(night_dir)['end_of_night']
    assert record['verdict']['astrometry_ok'] and (not record['verdict']['photometry_ok'])
    assert record['photometry']['reliable'] is True

    # On a sky with haze the platepar is kept
    plan['sky_photometric'] = False
    result, _, _ = _endOfNight(setup, monkeypatch, platepar, False)
    assert result.vignetting_coeff == pytest.approx(BAD_VIGNETTING)
    assert nc.readState(night_dir)['end_of_night']['photometry']['reliable'] is False
    assert not [call for call in plan['calls'] if call[0] == 'refit']


def test_end_of_night_both_failing_refits_the_astrometry_then_the_photometry(setup, monkeypatch):
    """ An existing platepar whose astrometry and photometry both fail: the joint fit refits the astrometry in
        the model of the platepar (no other distortion type is asked for) keeping its photometry, then the
        photometry of the fit is refitted separately, and the night is reduced with both. """

    config, night_dir, plan = setup
    plan['refit'] = 3.0
    plan['good_above'] = 2.0
    plan['photometry_fails'] = True
    platepar = _platepar(1.0)
    platepar.vignetting_coeff = BAD_VIGNETTING

    result, _, _ = _endOfNight(setup, monkeypatch, platepar, False)
    assert [call[:2] for call in plan['calls']] == [('refit', 1.0), ('photometry', 3.0)]
    assert plan['joint_kwargs'].get('distortion_type') is None
    assert (result.mag_lev == 3.0) and (result.vignetting_coeff == pytest.approx(0.0005))
    assert _installed(config) == 3.0


def test_end_of_night_photometry_failing_of_the_platepar_installed_tonight(setup, monkeypatch):
    """ The platepar installed tonight is judged on the night's stars before its joint fit: a photometry which
        fails there (e.g. haze later in the night) is refitted separately on the joint fit, which keeps it; on
        a sky with haze the joint fit is installed and the photometry of the night is recorded as unreliable;
        if the astrometry of the platepar the night is reduced with fails as well, its photometry is recorded
        as unreliable without a refit. A failing photometry is never installed without a record. """

    config, night_dir, plan = setup
    plan['refit'] = 3.0
    plan['photometry_fails'] = True
    platepar = _platepar(1.0)
    platepar.vignetting_coeff = BAD_VIGNETTING

    # A clear sky: the joint fit refits the astrometry, then its photometry is refitted separately
    result, _, _ = _endOfNight(setup, monkeypatch, platepar, True)
    assert [call[:2] for call in plan['calls']] == [('refit', 1.0), ('photometry', 3.0)]
    assert (result.mag_lev == 3.0) and (result.vignetting_coeff == pytest.approx(0.0005))
    assert _installed(config) == 3.0
    record = nc.readState(night_dir)['end_of_night']
    assert record['verdict']['astrometry_ok'] and (not record['verdict']['photometry_ok'])
    assert record['sky']['photometry_ok'] is False
    assert record['photometry']['reliable'] is True

    # A sky with haze: the joint fit is installed with the photometry it kept, recorded as unreliable
    plan['calls'] = []
    plan['sky_photometric'] = False
    result, _, _ = _endOfNight(setup, monkeypatch, platepar, True)
    assert [call[:2] for call in plan['calls']] == [('refit', 1.0), ('photometry', 3.0)]
    assert (result.mag_lev == 3.0) and (result.vignetting_coeff == pytest.approx(BAD_VIGNETTING))
    record = nc.readState(night_dir)['end_of_night']
    assert record['photometry']['reliable'] is False
    assert record['sky']['limits_exceeded'] == ['zero_point_scatter']

    # The astrometry fails too and the joint fit fails its quality control: the platepar is kept, its
    #   photometry can't be refitted and is recorded as unreliable
    plan['calls'] = []
    plan['sky_photometric'] = True
    plan['good_above'] = 2.0
    plan['qc_ok'] = False
    result, _, _ = _endOfNight(setup, monkeypatch, platepar, True)
    assert [call[:2] for call in plan['calls']] == [('refit', 1.0)]
    assert (result.mag_lev == 1.0) and (result.vignetting_coeff == pytest.approx(BAD_VIGNETTING))
    record = nc.readState(night_dir)['end_of_night']
    assert record['photometry']['reliable'] is False
    assert record['photometry']['reason'].startswith('not refitted, the astrometry fails')


def test_old_night_state_is_read(setup, monkeypatch):
    """ The state of a night written by an older version (without the record of the end of the night) is read,
        and kept when the end of the night records its judgement. """

    config, night_dir, plan = setup
    with open(os.path.join(night_dir, nc.STATE_NAME), 'w') as f:
        json.dump({'attempts': 2, 'next_attempt_jd': None, 'installed': None, 'installed_jd': None,
                   'check_from_jd': None, 'done': True, 'history': [{'jd': JD0, 'action': 'old'}]}, f)
    plan['good_above'] = 0.5
    plan['photometry_fails'] = True
    platepar = _platepar(1.0)
    platepar.vignetting_coeff = BAD_VIGNETTING

    _endOfNight(setup, monkeypatch, platepar, False)
    state = nc.readState(night_dir)
    assert (state['attempts'] == 2) and (state['history'][0]['action'] == 'old')
    assert state['end_of_night']['photometry']['reliable'] is True


def test_sky_of_the_night_recorded_and_summarized(setup, monkeypatch, caplog):
    """ The measured sky of the check of the installed platepar during the night is recorded with its
        judgement, as is that of its judgement on the night's stars at the end of the night; the sky of the
        night's judgements is then summarized in one line, in the log, the state of the night and the report
        of the joint fit of the night. """

    import logging

    config, night_dir, plan = setup
    plan['first'] = [2.0]
    plan['refit'] = 3.0
    plan['good_above'] = 1.5

    # The check during the night records the measured sky with the judgement
    calibration = nc.NightCalibration(config, night_dir)
    _run(calibration, 120)
    checks = [entry for entry in calibration.state['history'] if 'sky' in entry]
    assert len(checks) == 1
    sky = checks[0]['sky']
    assert (sky['zero_point_scatter'], sky['zero_point_offset'], sky['clear_fraction']) == (0.0, 0.0, 1.0)
    assert (sky['limits_exceeded'] == []) and (sky['photometry_ok'] is True)

    # The end of the night: the platepar installed tonight judged on the night's stars (recorded as well) and
    #   its joint fit, then the summary of both judgements
    with caplog.at_level(logging.INFO, logger='rmslogger'):
        _endOfNight(setup, monkeypatch, _platepar(3.0), True)
    assert "sky of the night: 2 judged, 0 hazy (0 of the 0 with a failing photometry)" in caplog.text
    record = nc.readState(night_dir)['end_of_night']
    assert record['verdict']['ok'] and (record['sky']['limits_exceeded'] == [])
    assert record['sky_summary'].startswith('2 judged, 0 hazy')
    assert record['sky_statistics']['judged'] == 2
    with open(os.path.join(night_dir, nc.JOINT_REPORT_NAME)) as f:
        assert 'Sky of the night (haze limits): ' + record['sky_summary'] in f.read()


def test_end_of_night_judgement_records_the_sky(setup, monkeypatch):
    """ The judgement of an existing platepar at the end of the night is recorded with the measured sky, also
        when it is good; on a sky with haze the limit which decided is recorded, and the summary counts the
        night as hazy with a failing photometry. A night processed again replaces the record, and without a
        joint fit no report is written. """

    config, night_dir, plan = setup
    plan['good_above'] = 0.5
    platepar = _platepar(1.0)
    platepar.vignetting_coeff = BAD_VIGNETTING

    # A sky with haze: the photometry fails, the zero points scatter by 0.2 mag
    plan['photometry_fails'] = True
    plan['sky_photometric'] = False
    _endOfNight(setup, monkeypatch, platepar, False)
    record = nc.readState(night_dir)['end_of_night']
    assert record['sky']['zero_point_scatter'] == pytest.approx(0.2)
    assert record['sky']['limits_exceeded'] == ['zero_point_scatter']
    assert record['sky']['photometry_ok'] is False
    assert record['photometry']['reliable'] is False
    assert record['sky_summary'].startswith('1 judged, 1 hazy (1 of the 1 with a failing photometry)')
    assert not os.path.isfile(os.path.join(night_dir, nc.JOINT_REPORT_NAME))

    # The night processed again on a clear sky with a good platepar: the record of the first time is replaced
    plan['photometry_fails'] = False
    plan['sky_photometric'] = True
    _endOfNight(setup, monkeypatch, platepar, False)
    record = nc.readState(night_dir)['end_of_night']
    assert record['verdict']['ok'] and (record['sky']['limits_exceeded'] == [])
    assert 'photometry' not in record
    assert record['sky_summary'].startswith('1 judged, 0 hazy')


### Periodic refit over many nights ###

def _stats(worst):
    """ Residual statistics whose worst zone is the given size (arcsec). """

    zones = [[(0.1, 0.0, 100)]*3 for _ in range(3)]
    zones[0][0] = (worst, 0.0, 100)

    return {'zones': zones, 'corners': {name: (0.1, 0.0, 100) for name in ('TL', 'TR', 'BL', 'BR')}, 'rms': 50.0}


@pytest.fixture
def refit(tmp_path, monkeypatch):
    """ Archived nights with a stand-in fit: plan sets the clear hours of every night, the verdict of the quality
        control and the worst zone before and after.

    Return:
        (config, plan)
    """

    config = cr.Config()
    config.config_file_path = str(tmp_path/"config")
    os.makedirs(config.config_file_path)
    config.data_dir = str(tmp_path/"data")
    archived = os.path.join(config.data_dir, config.archived_dir)
    for n in range(20):
        os.makedirs(os.path.join(archived, '{:s}_202611{:02d}_000000_000000'.format(config.stationID, n + 1)))
    ac.writePlatepar(_platepar(1.0), nc.installPath(config))

    plan = {'hours': {}, 'qc_ok': True, 'before': 30.0, 'after': 5.0, 'calls': []}

    def _readChunks(night_dir, config, file_name=None):
        hours = plan['hours'].get(os.path.basename(night_dir), 2.0)
        n = int(hours*3600*config.fps/256)
        return [('FF_{:05d}'.format(m), JD0 + m/1e4, np.full((10, 8), 2.0)) for m in range(n)], 256

    def _jointFit(dir_paths, platepar, config, **kwargs):
        plan['calls'].append((sorted(os.path.basename(d) for d in dir_paths), kwargs.get('holdout'),
                              kwargs.get('holdout_baseline')))
        plan['qc_mask'] = kwargs.get('mask')
        plan['stop_check'], plan['max_chunks'] = kwargs.get('stop_check'), kwargs.get('max_chunks')
        report = {'qc': {'ok': plan['qc_ok'], 'failed': [] if plan['qc_ok'] else ['converged'], 'checks': []},
                  'held_out_stats': {'start': {'stats': _stats(plan['before'])},
                                     'fitted': {'stats': _stats(plan['after'])}},
                  'nights': [], 'held_out': [], 'distortion_type': 'radial7-odd', 'chunks': 0, 'match_radius': 1,
                  'lim_mag': 6, 'snr_min': 0, 'iterations': [{'iteration': 0, 'recalibrated': 0, 'stats': None}]}
        fitted = _platepar(2.0)
        fitted.F_scale = 3600.0/60.0
        return fitted, report

    # The lock of the refit isn't the one of this computer
    monkeypatch.setattr(nc.tempfile, 'gettempdir', lambda: str(tmp_path))

    monkeypatch.setattr(ac, 'readChunks', _readChunks)
    def _clearChunks(chunks, *args, **kwargs):
        plan['masks'].append(kwargs.get('mask'))
        return list(chunks)

    plan['masks'] = []
    monkeypatch.setattr(ac, 'clearChunks', _clearChunks)
    monkeypatch.setattr(nc, '_mask', lambda config, night_dir: type('Mask', (), {'img': MASK_IMG})())
    monkeypatch.setattr(nc, '_quietJointFit', _jointFit)
    monkeypatch.setattr(nc, 'writeChunks', lambda chunks, dir_path, *args, **kwargs: os.makedirs(dir_path,
                                                                                                 exist_ok=True))
    import RMS.Astrometry.JointDistortionFit as jdf
    monkeypatch.setattr(jdf, 'transferPointing', lambda platepar, pointing, **kwargs: (platepar, 0.0))
    monkeypatch.setattr(jdf, 'formatReport', lambda report: '')
    monkeypatch.setattr(ac, '_loadCatalog', lambda config, jd, lim_mag=None: None)
    _vignettingStandIn(monkeypatch, plan)

    return config, plan


def test_joint_fits_go_on_until_they_converge(monkeypatch):
    """ The joint fits of the night calibration make more fits than usual if the mapping still changes, which a
        platepar far off needs (an explicit number is kept); their errors are logged and give no platepar. """

    import RMS.Astrometry.JointDistortionFit as jdf

    calls = []
    monkeypatch.setattr(jdf, 'jointDistortionFit', lambda *args, **kwargs: calls.append(kwargs) or ('fitted', {}))

    assert nc._quietJointFit(['night'], None, None, n_iter=nc.JOINT_ITERATIONS) == ('fitted', {})
    assert nc._quietJointFit(['night'], None, None, n_iter=1, max_iter=2) == ('fitted', {})
    assert [(call['n_iter'], call['max_iter']) for call in calls] == [(nc.JOINT_ITERATIONS, nc.JOINT_MAX_ITERATIONS),
                                                                      (1, 2)]
    assert nc.JOINT_MAX_ITERATIONS > nc.JOINT_ITERATIONS

    def _fails(*args, **kwargs):
        raise ValueError("no stars")

    monkeypatch.setattr(jdf, 'jointDistortionFit', _fails)
    assert nc._quietJointFit(['night'], None, None) == (None, None)


def test_refit_on_the_newest_clear_nights(refit):
    """ The refit uses the newest nights with enough clear sky, every few held out, and installs a clearly better
        fit; it isn't run again before the interval. """

    config, plan = refit
    plan['hours']['{:s}_20261120_000000_000000'.format(config.stationID)] = 0.5
    now = datetime.datetime(2026, 11, 21, 9, tzinfo=datetime.timezone.utc)

    action = nc.periodicRefit(config, nproc=1, now=now)
    assert action.startswith('installed the refit')
    assert _installed(config) == 2.0

    nights, holdout, baseline = plan['calls'][0]
    assert len(nights) == config.auto_calibration_refit_nights
    assert '{:s}_20261120_000000_000000'.format(config.stationID) not in nights
    assert '{:s}_20261119_000000_000000'.format(config.stationID) in nights
    assert holdout == nc.REFIT_HOLDOUT

    # The held-out nights are compared with the platepar of the camera, which the refit would replace
    assert baseline == 'start'

    # The clear chunks are judged with the mask, also in the quality control of the fit
    assert plan['masks'] and all(mask is MASK_IMG for mask in plan['masks'])
    assert plan['qc_mask'] is MASK_IMG

    # Not again within the interval, again after it
    assert nc.periodicRefit(config, nproc=1, now=now + datetime.timedelta(days=3)) is None
    assert nc.periodicRefit(config, nproc=1, now=now + datetime.timedelta(days=8)) is not None


def test_refit_not_installed_unless_clearly_better(refit):
    """ A refit which fails the quality control, or whose worst zone isn't better by the needed number of standard
        errors, isn't installed; nor without enough nights of clear sky. """

    config, plan = refit
    now = datetime.datetime(2026, 11, 21, 9, tzinfo=datetime.timezone.utc)

    plan['qc_ok'] = False
    assert 'quality control' in nc.periodicRefit(config, nproc=1, now=now)
    assert _installed(config) == 1.0

    # The worst zone better by less than 3 standard errors (3 x 50"/sqrt(100) = 15")
    plan['qc_ok'], plan['after'] = True, 20.0
    assert 'not clearly better' in nc.periodicRefit(config, nproc=1, now=now + datetime.timedelta(days=8))
    assert _installed(config) == 1.0

    # Too few clear nights
    plan['hours'] = {name: 0.5 for name in os.listdir(os.path.join(config.data_dir, config.archived_dir))}
    assert 'only 0 nights' in nc.periodicRefit(config, nproc=1, now=now + datetime.timedelta(days=16))


def test_refit_postponed_before_the_next_recording(refit):
    """ The next recording waits for the refit, so it isn't started shortly before the recording or during the night,
        and comes after a later night. """

    config, plan = refit
    day = datetime.datetime(2026, 11, 21, tzinfo=datetime.timezone.utc)

    # At the longitude 0 on the equator the recording starts at about 18 UTC
    assert 7.5 < nc._hoursToRecording(config, day + datetime.timedelta(hours=10)) < 8.5
    assert nc._hoursToRecording(config, day + datetime.timedelta(hours=23)) == 0

    # Two hours before the recording and at night: postponed, and not counted as a refit
    for hour in (16, 23):
        assert nc.periodicRefit(config, nproc=1, now=day + datetime.timedelta(hours=hour)) is None
        assert not os.path.isfile(os.path.join(config.config_file_path, nc.REFIT_STATE_NAME))
    assert not plan['calls']

    # The next morning there is enough time
    assert nc.periodicRefit(config, nproc=1, now=day + datetime.timedelta(hours=33)).startswith('installed')


def test_one_camera_of_a_computer_is_refitted_at_a_time(refit, monkeypatch):
    """ While another program refits a camera, the refit of this one is postponed to a later night. The lock is free
        again after a refit, also after one which ended with an error, and a refit without a lock file is still
        made. """

    fcntl = pytest.importorskip('fcntl')
    config, plan = refit
    now = datetime.datetime(2026, 11, 21, 9, tzinfo=datetime.timezone.utc)
    lock_path = os.path.join(nc.tempfile.gettempdir(), nc.REFIT_LOCK_NAME)

    # Another camera
    with open(lock_path, 'w') as other:
        fcntl.flock(other, fcntl.LOCK_EX)
        assert nc.periodicRefit(config, nproc=1, now=now) is None
        assert nc._readRefitState(config) == {}

    # A refit which ends with an error, then a normal one
    refitNights = nc.refitNights

    def _broken(*args, **kwargs):
        raise ValueError

    monkeypatch.setattr(nc, 'refitNights', _broken)
    with pytest.raises(ValueError):
        nc.periodicRefit(config, nproc=1, now=now)
    monkeypatch.setattr(nc, 'refitNights', refitNights)
    assert nc.periodicRefit(config, nproc=1, now=now + datetime.timedelta(days=8)) is not None

    # The file can't be made
    monkeypatch.setattr(nc.tempfile, 'gettempdir', lambda: os.path.join(config.data_dir, 'missing'))
    assert nc.periodicRefit(config, nproc=1, now=now + datetime.timedelta(days=16)) is not None


def test_refit_has_a_time_limit(refit, monkeypatch):
    """ The refit is given up after some hours, and before the next recording. """

    config, plan = refit
    limits = []
    fitLimit = nc.FitLimit

    def _limit(hours, stopped=None):
        limits.append(fitLimit(hours, stopped=stopped))
        return limits[-1]

    monkeypatch.setattr(nc, 'FitLimit', _limit)
    now = datetime.datetime(2026, 11, 21, 9, tzinfo=datetime.timezone.utc)
    for k, hours_left in enumerate((20.0, nc.REFIT_MIN_FREE_HOURS)):
        monkeypatch.setattr(nc, '_hoursToRecording', lambda config, now: hours_left)
        assert nc.periodicRefit(config, nproc=1, now=now + datetime.timedelta(days=8*k)) is not None
        assert plan['stop_check'] is limits[-1]

    assert [limit.hours for limit in limits] == [nc.REFIT_MAX_HOURS, nc.REFIT_MIN_FREE_HOURS - nc.REFIT_SPARE_HOURS]


def test_refit_which_took_too_long_gets_fewer_chunks(refit, monkeypatch):
    """ A slow computer isn't given the same refit again which it couldn't do in time: the next ones get fewer chunks,
        and so do the joint fits at the end of a night. """

    config, plan = refit
    now = datetime.datetime(2026, 11, 21, 9, tzinfo=datetime.timezone.utc)
    jointFit = nc._quietJointFit

    def _slowFit(*args, **kwargs):
        """ A fit which reaches its time limit. """
        jointFit(*args, **kwargs)
        kwargs['stop_check'].t_end = 0
        with pytest.raises(RuntimeError):
            kwargs['stop_check']()
        return None, None

    monkeypatch.setattr(nc, '_quietJointFit', _slowFit)
    n_chunks = []
    for week in range(4):
        assert nc.periodicRefit(config, nproc=1, now=now + datetime.timedelta(days=8*week)).startswith('kept')
        n_chunks.append(plan['max_chunks'])
    assert n_chunks == [nc.REFIT_MAX_CHUNKS, nc.REFIT_MAX_CHUNKS//2, nc.REFIT_MAX_CHUNKS//4, nc.REFIT_MAX_CHUNKS//4]
    assert nc._fitChunks(nc._readRefitState(config), nc.END_MAX_CHUNKS) == round(nc.END_MAX_CHUNKS*nc.MIN_FIT_SHARE)

    # A fit which is done in time keeps the number
    monkeypatch.setattr(nc, '_quietJointFit', jointFit)
    for week in (4, 5):
        assert nc.periodicRefit(config, nproc=1, now=now + datetime.timedelta(days=8*week)).startswith('installed')
        assert plan['max_chunks'] == nc.REFIT_MAX_CHUNKS//4


def test_refit_with_a_damaged_night(refit, monkeypatch):
    """ A star list which can't be read only costs its own night. """

    config, plan = refit
    readChunks = ac.readChunks
    damaged = '{:s}_20261120_000000_000000'.format(config.stationID)

    def _readChunks(night_dir, config, file_name=None):
        if os.path.basename(night_dir) == damaged:
            raise UnicodeDecodeError('utf-8', b'x', 0, 1, 'damaged')
        return readChunks(night_dir, config, file_name=file_name)

    monkeypatch.setattr(ac, 'readChunks', _readChunks)
    now = datetime.datetime(2026, 11, 21, 9, tzinfo=datetime.timezone.utc)
    assert nc.periodicRefit(config, nproc=1, now=now).startswith('installed')
    nights, _, _ = plan['calls'][-1]
    assert (damaged not in nights) and (len(nights) == config.auto_calibration_refit_nights)


def test_refit_keeps_few_chunks_of_a_night(refit, monkeypatch):
    """ Only as many chunks of a night go to the fit as it can take, as it keeps those of all nights in the
        memory. """

    config, plan = refit
    written = []
    monkeypatch.setattr(nc, 'writeChunks', lambda chunks, dir_path, *args, **kwargs: written.append(
        (os.makedirs(dir_path), [chunk[1] for chunk in chunks])))
    now = datetime.datetime(2026, 11, 21, 9, tzinfo=datetime.timezone.utc)
    assert nc.periodicRefit(config, nproc=1, now=now) is not None

    # Spread over the whole night of 703 chunks
    assert len(written) == config.auto_calibration_refit_nights
    for _, times in written:
        assert len(times) == nc.REFIT_MAX_CHUNKS
        assert (times[0] == JD0) and (times[-1] == pytest.approx(JD0 + 702/1e4))


def test_refit_keeps_a_platepar_installed_during_it(refit, monkeypatch):
    """ A platepar which the operator installs during the hours of a refit is kept. """

    config, plan = refit
    jointFit = nc._quietJointFit

    def _slowFit(*args, **kwargs):
        ac.writePlatepar(_platepar(6.0), nc.installPath(config))
        os.utime(nc.installPath(config), (1e9, 1e9))
        return jointFit(*args, **kwargs)

    monkeypatch.setattr(nc, '_quietJointFit', _slowFit)
    now = datetime.datetime(2026, 11, 21, 9, tzinfo=datetime.timezone.utc)
    assert 'replaced during the refit' in nc.periodicRefit(config, nproc=1, now=now)
    assert _installed(config) == 6.0


def test_fit_limit(monkeypatch):
    """ The limit gives up a fit when its time is over or when the program is stopping. """

    clock = {'t': 1000.0}
    monkeypatch.setattr(nc.time, 'monotonic', lambda: clock['t'])
    stopping = {'now': False}
    limit = nc.FitLimit(2.0, stopped=lambda: stopping['now'])

    limit()
    clock['t'] += 2*3600 - 1
    limit()
    stopping['now'] = True
    with pytest.raises(RuntimeError, match='stopping'):
        limit()
    assert not limit.expired
    stopping['now'] = False
    clock['t'] += 1
    with pytest.raises(RuntimeError, match='2.0 h'):
        limit()
    assert limit.expired


def test_refit_which_fails_is_not_repeated_every_night(refit, monkeypatch):
    """ The time of the refit is saved before it: if the whole program is killed during it (e.g. the computer runs out
        of memory), the next one comes after the usual days. A refit which was stopped with the program comes after the
        next night. """

    config, plan = refit
    now = datetime.datetime(2026, 11, 21, 9, tzinfo=datetime.timezone.utc)
    jointFit = nc._quietJointFit

    def _killed(*args, **kwargs):
        raise SystemExit

    monkeypatch.setattr(nc, '_quietJointFit', _killed)
    with pytest.raises(SystemExit):
        nc.periodicRefit(config, nproc=1, now=now)
    assert nc._readRefitState(config)['last_action'] == 'started'
    assert nc.periodicRefit(config, nproc=1, now=now + datetime.timedelta(days=1)) is None

    # Stopped with Ctrl+C a week later: nothing is installed, and the state is the one before
    later = now + datetime.timedelta(days=8)
    monkeypatch.setattr(nc, '_quietJointFit', lambda *args, **kwargs: (None, None))
    before = nc._readRefitState(config)
    assert nc.periodicRefit(config, nproc=1, now=later, stopped=lambda: True) is None
    assert nc._readRefitState(config) == before
    monkeypatch.setattr(nc, '_quietJointFit', jointFit)
    assert nc.periodicRefit(config, nproc=1, now=later, stopped=lambda: False).startswith('installed')


def test_broken_state_of_the_refit(refit):
    """ A state which can't be read, or a time in the future (saved while the clock was wrong), doesn't stop the
        refits. """

    config, plan = refit
    now = datetime.datetime(2026, 11, 21, 9, tzinfo=datetime.timezone.utc)
    path = os.path.join(config.config_file_path, nc.REFIT_STATE_NAME)
    for text in ('{"last_refit_utc": "2026-', '[]', '{"last_refit_utc": 5}',
                 '{"last_refit_utc": "2036-02-07 06:28:16"}'):
        with open(path, 'w') as f:
            f.write(text)
        assert nc.periodicRefit(config, nproc=1, now=now) is not None
        assert nc._readRefitState(config)['last_refit_utc'] == '2026-11-21 09:00:00'


def test_refit_of_a_platepar_which_is_far_off(refit, monkeypatch):
    """ The refit of a camera whose platepar is off by more than the limit of the transfer of a pointing can be
        installed: the fitted distortion gets the pointing of the platepar without that limit. """

    import RMS.Astrometry.JointDistortionFit as jdf

    # The real transfer of the pointing, which the other tests replace
    monkeypatch.undo()
    config, plan = refit
    start = _platepar(1.0)
    start.F_scale = 15.6
    start.setDistortionType('radial3-odd', reset_params=True)
    start.updateRefAltAz()
    fitted = copy.deepcopy(start)
    fitted.mag_lev = 2.0
    fitted.x_poly_fwd[-1] = fitted.x_poly_rev[-1] = 0.03
    with pytest.raises(ValueError):
        jdf.transferPointing(fitted, start)

    report = {'qc': {'ok': True, 'failed': []}, 'held_out_stats': {'start': {'stats': _stats(30.0)},
                                                                   'fitted': {'stats': _stats(5.0)}}}
    monkeypatch.setattr(nc, '_quietJointFit', lambda *args, **kwargs: (fitted, report))
    refitted, _, reason = nc._refitDistortion(['night'], start, config, None, 1)
    assert refitted.mag_lev == 2.0, reason


def test_refit_off(refit):
    """ With auto_calibration_refit_days 0 there is no refit. """

    config, plan = refit
    config.auto_calibration_refit_days = 0
    assert nc.periodicRefit(config, nproc=1) is None
    assert not plan['calls']


def test_worst_zones_compared_over_the_same_zones():
    """ The worst zone before and after a refit is taken over the same zones (enough stars in both): a zone which
        loses its stars after the fit doesn't make the fit look better. """

    before, after = _stats(60.0), _stats(61.0)
    after['zones'][0][0] = (61.0, 0.0, 5)
    worst_before, n_before, worst_after = nc._worstZones(before, after, 10)
    assert worst_before == pytest.approx(0.1) and worst_after == pytest.approx(0.1)

    # The zone with enough stars in both counts
    assert nc._worstZones(_stats(60.0), _stats(61.0), 10) == (60.0, 100, 61.0)

    # No zone with enough stars
    assert nc._worstZones(_stats(60.0), _stats(61.0), 1000) is None


def test_vignetting_not_refitted_unless_asked(setup, monkeypatch):
    """ Without auto_calibration_fit_vignetting (the default) the vignetting of an existing platepar is never
        refitted: neither in the refits during the night nor at its end. """

    config, night_dir, plan = setup
    plan['first'] = [2.0]
    plan['refit'] = 3.0
    plan['good_above'] = 1.5
    _run(nc.NightCalibration(config, night_dir), 120)
    _endOfNight(setup, monkeypatch, _platepar(3.0), True)

    assert not plan['vig_calls']


def test_vignetting_refitted_during_the_night(setup):
    """ With auto_calibration_fit_vignetting the refit during the night also gets its vignetting refitted, before
        it is compared with the installed platepar. """

    config, night_dir, plan = setup
    config.auto_calibration_fit_vignetting = True
    plan['first'] = [2.0]
    plan['refit'] = 3.0
    plan['good_above'] = 1.5
    plan['vig_kept'] = True

    _run(nc.NightCalibration(config, night_dir), 120)
    assert plan['vig_calls'] == [3.0]
    assert _installed(config) == 3.25


def test_vignetting_of_a_good_platepar_refitted_at_the_end_of_the_night(setup, monkeypatch):
    """ With auto_calibration_fit_vignetting a good existing platepar gets only its vignetting refitted at the end
        of the night, installed if it is kept; nothing changes if it isn't, nor for a camera with a flat. """

    config, night_dir, plan = setup
    config.auto_calibration_fit_vignetting = True
    plan['refit'] = 3.0
    plan['good_above'] = 0.5

    platepar, _, _ = _endOfNight(setup, monkeypatch, _platepar(1.0), False)
    assert platepar.mag_lev == 1.0
    assert plan['vig_calls'] == [1.0]

    plan['vig_kept'] = True
    platepar, _, _ = _endOfNight(setup, monkeypatch, _platepar(1.0), False)
    assert platepar.mag_lev == 1.25
    assert _installed(config) == 1.25
    assert not [call for call in plan['calls'] if call[0] == 'refit']

    config.use_flat = True
    plan['vig_calls'] = []
    platepar, _, _ = _endOfNight(setup, monkeypatch, _platepar(1.0), False)
    assert platepar.mag_lev == 1.0
    assert not plan['vig_calls']


def test_joint_fit_of_the_night_starts_from_the_refitted_vignetting(setup, monkeypatch):
    """ With auto_calibration_fit_vignetting the joint fit of the night starts from the platepar with its
        vignetting refitted, so its quality control judges it; if the fit fails its quality control, the platepar
        with the refitted vignetting is installed. """

    config, night_dir, plan = setup
    config.auto_calibration_fit_vignetting = True
    plan['refit'] = 3.0
    plan['qc_ok'] = False
    plan['vig_kept'] = True

    platepar, _, _ = _endOfNight(setup, monkeypatch, _platepar(1.0), True)
    assert plan['calls'][-1][:2] == ('refit', 1.25)
    assert platepar.mag_lev == 1.25
    assert _installed(config) == 1.25

    # The vignetting is fitted only on the chunks the joint fit is fitted on, never on those it is checked on
    held = plan['holdout_names']
    assert held and (len(held) == 240//nc.END_HOLDOUT_CHUNKS)
    assert plan['vig_chunks'] and not (set(plan['vig_chunks']) & set(held))
    assert len(plan['vig_chunks']) + len(held) == 240


def test_vignetting_refitted_in_the_periodic_refit(refit):
    """ With auto_calibration_fit_vignetting the periodic refit also refits the vignetting on the newest night:
        of the fitted platepar if it replaces the camera's, otherwise of the camera's; a kept vignetting alone is
        installed too. """

    config, plan = refit
    config.auto_calibration_fit_vignetting = True
    plan['vig_kept'] = True
    now = datetime.datetime(2026, 11, 21, 9, tzinfo=datetime.timezone.utc)

    # The distortion not clearly better: the camera's platepar with the refitted vignetting
    plan['after'] = 20.0
    action = nc.periodicRefit(config, nproc=1, now=now)
    assert 'vignetting refitted' in action
    assert plan['vig_calls'] == [1.0]
    assert _installed(config) == 1.25

    # The distortion clearly better: the fitted platepar with the refitted vignetting
    plan['after'] = 5.0
    action = nc.periodicRefit(config, nproc=1, now=now + datetime.timedelta(days=8))
    assert plan['vig_calls'][-1] == 2.0
    assert _installed(config) == 2.25


@pytest.mark.parametrize("fps", [15.0, 25.0])
def test_written_chunks_keep_their_times(tmp_path, fps):
    """ Chunks timed with a frame rate other than the config's (e.g. a night recorded before the frame rate was
        changed, timed by the header of its CALSTARS file) keep their times and durations when they are written for
        the fits and read back; the clear hours count them at their frame rate. """

    from RMS.Astrometry import JointDistortionFit
    from RMS.Astrometry.Conversions import date2JD
    from RMS.Formats.FFfile import getMiddleTimeFF

    config = cr.Config()
    config.fps = 25.0
    names = ['FF_{:s}_20261105_{:02d}{:02d}00_000_000000.fits'.format(config.stationID, 1 + m//60, m%60)
             for m in range(20)]
    stars = np.zeros((40, 8))
    chunks = [(name, date2JD(*getMiddleTimeFF(name, fps, ret_milliseconds=True, ff_frames=256)), stars)
              for name in names]

    assert nc.chunksFps(chunks, config, ff_frames=256) == pytest.approx(fps, rel=1e-6)

    nc.writeChunks(chunks, str(tmp_path), config, ff_frames=256)
    read = JointDistortionFit.readChunks(str(tmp_path), config)
    assert [chunk[0] for chunk in read] == names
    assert np.allclose([chunk[1] for chunk in read], [chunk[1] for chunk in chunks], rtol=0, atol=1e-3/86400)
    assert all(chunk[4] == pytest.approx(256/fps, rel=1e-5) for chunk in read)

    read, ff_frames = ac.readChunks(str(tmp_path), config)
    assert np.allclose([chunk[1] for chunk in read], [chunk[1] for chunk in chunks], rtol=0, atol=1e-3/86400)
