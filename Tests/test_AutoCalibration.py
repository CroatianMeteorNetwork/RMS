""" Tests of the automatic calibration (RMS.Astrometry.AutoCalibration): the zones of the image, the clear sky, the
    judgement of a platepar, the agreement of the sections and the decisions of the controller. """

from __future__ import print_function, division, absolute_import

import copy
import json
import os

import numpy as np
import pytest

import RMS.ConfigReader as cr
import RMS.Astrometry.AutoCalibration as ac
from RMS.Formats.Platepar import Platepar


# The repository config and a platepar template
REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_CONFIG = os.path.join(REPO_DIR, '.config')
TEMPLATE_PLATEPAR = os.path.join(REPO_DIR, 'share', 'platepar_templates', 'template_generic_720p_4mm.cal')


def _stars(x, y, fwhm=2.0):
    """ CALSTARS rows of stars at the given positions. """

    # Only the positions, the intensity and the width are set
    x, y = np.atleast_1d(x), np.atleast_1d(y)
    rows = np.zeros((len(x), 8))
    rows[:, ac.STAR_Y] = y
    rows[:, ac.STAR_X] = x
    rows[:, ac.STAR_INTENSITY] = 1000
    rows[:, ac.STAR_FWHM] = fwhm

    return rows


def _score(zone_share, zone_stars=50, recalibrated=10, chunks=10, dist=0.2, mag_stddev=0.08, mag_residual=0.0):
    """ A score with the given values of the zones. """

    # The same values in every zone and chunk, apart from the given match shares
    score = ac.CalibrationScore()
    score.zone_share = np.array(zone_share, dtype=np.float64)
    score.zone_stars = np.full(len(score.zones), zone_stars)
    score.zone_mag_residual = np.full(len(score.zones), mag_residual)
    score.recalibrated = recalibrated
    score.chunks = chunks
    score.dist = dist
    score.mag_lev = np.full(chunks, 10.0)
    score.mag_lev_stddev = np.full(chunks, mag_stddev)

    return score


### Zones ###

@pytest.mark.parametrize('width, height', [(512, 512), (1920, 1080)])
def test_zones_cover_the_image(width, height):
    """ Every position is in one ring, the positions of the outer frame are in one side, and the sides have a similar
        area for any aspect ratio. """

    # A dense grid of positions over the image
    x, y = np.meshgrid(np.arange(0, width, 4) + 0.5, np.arange(0, height, 4) + 0.5)
    membership = ac.zoneMembership(x.ravel(), y.ravel(), width, height)
    rings, sides = membership[:4], membership[4:]

    assert np.all(np.sum(rings, axis=0) == 1)
    assert np.all(np.sum(sides, axis=0) <= 1)

    # The sides of the outer frame have a similar area (within a factor of 2)
    areas = np.sum(sides, axis=1)
    assert areas.min() > 0.5*areas.max()


def test_zone_of_the_corner_and_the_centre():
    """ The zones of the centre, a corner and the middle of the right edge. """

    membership = ac.zoneMembership([256, 2, 510], [256, 2, 256], 512, 512)
    names = ac.zoneNames()

    # The centre is in the inner ring, the corner in the outer ring and on the left or the top side, the middle of
    #   the right edge on the right side
    assert membership[names.index('r0-25'), 0]
    assert membership[names.index('r75-100'), 1]
    assert membership[names.index('side_left'), 1] or membership[names.index('side_top'), 1]
    assert membership[names.index('side_right'), 2]


### Clear sky ###

def test_coverage_counts_only_unmasked_cells():
    """ The coverage of the stars counts only the cells which are mostly not masked. """

    # Stars only in the left half
    x, y = np.meshgrid(np.linspace(10, 250, 8), np.linspace(10, 500, 8))
    stars = _stars(x.ravel(), y.ravel())
    assert ac.chunkCoverage(stars, 512, 512) < 0.6

    # With the right half masked, the stars cover the whole usable image
    mask = np.ones((512, 512), np.uint8)
    mask[:, 256:] = 0
    assert ac.chunkCoverage(stars, 512, 512, mask=mask) == pytest.approx(1.0)


def test_clear_chunks():
    """ A chunk is clear if it has enough stars compared to the clearest chunks, which cover the image. """

    # A clear chunk, one with few stars, and one with stars in only a part of the image
    rng = np.random.default_rng(1)
    full = _stars(rng.uniform(0, 512, 200), rng.uniform(0, 512, 200))
    cloudy = full[:40]
    half = full[full[:, ac.STAR_X] < 200]

    chunks = [('a', 1.0, full), ('b', 2.0, full), ('c', 3.0, cloudy), ('d', 4.0, half)]
    assert [name for name, _, _ in ac.clearChunks(chunks, 512, 512)] == ['a', 'b']

    # Against the reference of the camera, a sky with fewer stars than usual is not clear
    assert ac.clearChunks(chunks, 512, 512, reference_stars=500) == []


### Judgement ###

def test_judge_accepts_a_platepar_which_fits_everywhere():
    """ A platepar which fits the stars in all zones is good. """

    ok, reasons = ac.judgeScore(_score([0.95]*8))
    assert ok, reasons


@pytest.mark.parametrize('kwargs, reason', [
    # A bad outer ring, few recalibrated chunks, stars far from the catalog, and bad photometry
    ({'zone_share': [0.95, 0.95, 0.95, 0.2, 0.95, 0.95, 0.95, 0.95]}, 'zone r75-100'),
    ({'zone_share': [0.95]*8, 'recalibrated': 5}, 'recalibrated'),
    ({'zone_share': [0.95]*8, 'dist': 0.6}, 'distance'),
    ({'zone_share': [0.95]*8, 'mag_stddev': 0.3}, 'photometric scatter'),
    ({'zone_share': [0.95]*8, 'mag_residual': 0.4}, 'photometric residual'),
    ({'zone_share': [0.95]*8, 'mag_residual': -0.35}, 'photometric residual'),
])
def test_judge_fails(kwargs, reason):
    """ A platepar fails if a zone, the recalibration, the distances or the photometry are bad. """

    # The platepar fails for the given reason
    ok, reasons = ac.judgeScore(_score(**kwargs))
    assert not ok
    assert any(reason in r for r in reasons), reasons


def test_zones_without_enough_stars_are_not_judged():
    """ A zone with too few stars doesn't fail the platepar. """

    score = _score([0.95, 0.95, 0.95, 0.0, 0.95, 0.95, 0.95, 0.95])
    score.zone_stars[3] = ac.MIN_ZONE_STARS - 1

    assert ac.judgeScore(score)[0]


def test_candidate_comparison():
    """ A candidate is used only if it is good and is clearly better without being worse in any zone. """

    good = _score([0.95]*8)
    edge = _score([0.95, 0.95, 0.9, 0.3, 0.8, 0.8, 0.8, 0.8])

    # Without a platepar, and against a failing platepar, a good candidate is better
    assert ac.candidateIsBetter(good, None)[0]
    assert ac.candidateIsBetter(good, edge)[0]

    # A candidate which is about as good is not used, nor one which fails
    assert not ac.candidateIsBetter(copy.deepcopy(good), good)[0]
    assert not ac.candidateIsBetter(edge, None)[0]

    # A candidate which is worse in a zone is not used even if its worst zone is better
    current = _score([0.95, 0.95, 0.95, 0.8, 0.95, 0.95, 0.95, 0.95])
    candidate = _score([0.95, 0.85, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95])
    assert not ac.candidateIsBetter(candidate, current)[0]

    # A clearly better worst zone without any worse zone is better
    candidate = _score([0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95])
    assert ac.candidateIsBetter(candidate, current)[0]


### Agreement of the sections ###

def _platepar():
    """ A platepar without distortion, so its forward and reverse mappings agree exactly (the forward and reverse
        distortion of the templates are not fitted to each other). """

    # The template without the distortion
    platepar = Platepar()
    assert platepar.read(TEMPLATE_PLATEPAR) is not False
    for name in ['x_poly_fwd', 'y_poly_fwd', 'x_poly_rev', 'y_poly_rev']:
        setattr(platepar, name, np.zeros_like(getattr(platepar, name)))

    # A station and a pointing high in the sky (the template points at the horizon from the equator)
    platepar.lat, platepar.lon = 45.0, -80.0
    platepar.az_centre, platepar.alt_centre = 180.0, 60.0
    platepar.updateRefRADec()

    return platepar


def test_section_difference_ignores_the_pointing():
    """ Platepars which differ only in the pointing agree (the recalibration refits it), a different distortion
        doesn't. """

    platepar = _platepar()
    jd = platepar.JD

    assert ac.sectionDifference(platepar, platepar, jd, 2.0)[1] < 0.01

    # A different pointing (rotation and position)
    pointed = copy.deepcopy(platepar)
    pointed.pos_angle_ref += 0.5
    pointed.RA_d += 0.2
    assert ac.sectionDifference(platepar, pointed, jd, 2.0)[1] < 0.2

    # A different distortion
    distorted = copy.deepcopy(platepar)
    distorted.x_poly_rev = distorted.x_poly_rev.copy()
    distorted.y_poly_rev = distorted.y_poly_rev.copy()
    distorted.x_poly_rev[5] += 0.05
    distorted.y_poly_rev[5] += 0.05
    assert ac.sectionDifference(platepar, distorted, jd, 2.0)[1] > ac.MAX_SECTION_DIFF_MAX


def test_agreeing_subset():
    """ The largest group of sections which all agree with each other. """

    # Sections 0, 1 and 3 agree with each other, 2 with none
    agree = [[True, True, False, True],
             [True, True, False, True],
             [False, False, True, False],
             [True, True, False, True]]

    assert ac._agreeingSubset(4, agree) == [0, 1, 3]


### Controller ###

@pytest.fixture
def camera(tmp_path, monkeypatch):
    """ A camera with an output directory, and a file whose clear chunks are given directly. The fit and the
        scoring of platepars are replaced: the platepars carry their score in score_share (the worst zone
        share, an attribute which is neither of the astrometry nor of the photometry, as a candidate carries
        the photometry of the platepar it would replace). A platepar whose vignetting coefficient is
        BAD_VIGNETTING fails the photometry (its scatter), and with state['haze'] the zero points of the
        chunks scatter as on a sky with haze. """

    # A 512x512 camera with the automatic calibration
    config = cr.parse(REPO_CONFIG)
    config.width, config.height = 512, 512
    config.auto_calibration = True
    output_dir = str(tmp_path/'out')
    os.makedirs(output_dir)

    rng = np.random.default_rng(2)
    state = {'jd': 2461000.5, 'candidate_share': 0.95, 'fits': 0, 'haze': False, 'models': [],
             'model_fails': False}

    def _readChunks(results_dir, config):
        """ The chunks of a file at the current time of the state. """

        # Ten chunks of 150 stars, a minute apart, from the time of the file
        jd = state['jd']
        return [('FF_XX0001_{:d}'.format(i), jd + i/1440.0, _stars(rng.uniform(0, 512, 150),
                                                                   rng.uniform(0, 512, 150)))
                for i in range(10)], 256

    def _scorePlatepar(platepar, chunks, catalog_stars, config, **kwargs):
        """ The score of the share stored in score_share of the platepar, in the outer ring, with the
            photometry of its vignetting coefficient and of the sky. """

        share = platepar.score_share
        bad_photometry = (platepar.vignetting_coeff == BAD_VIGNETTING)
        score = _score([share, 0.95, 0.95, share, 0.95, 0.95, 0.95, 0.95], mag_stddev=(0.35 if bad_photometry
                                                                                      else 0.08))

        # The zero points of the chunks at the offset of the platepars, scattering on a sky with haze
        score.mag_lev = np.full(score.chunks, ZERO_POINT)
        if state['haze']:
            score.mag_lev[::2] -= 0.4
        return score

    def _fitCandidate(chunk_dirs, section_chunks, held_out, catalog_stars, config, **kwargs):
        """ A candidate with the share of state['candidate_share']; none in the model of a platepar with
            state['model_fails']. """

        # The fits are counted with their options and models, the candidate has the share of
        #   state['candidate_share']
        state['fits'] += 1
        state['fit_kwargs'] = kwargs
        state['models'].append(kwargs.get('model'))
        if state['model_fails'] and (kwargs.get('model') is not None):
            return None, {'sections': [], 'reason': 'only 1 sections agree'}
        platepar = _platepar()
        platepar.score_share = state['candidate_share']
        platepar.mag_lev = ZERO_POINT
        return platepar, {'sections': []}

    # Replace the reading of the stars, the fit, the scoring and the catalog
    monkeypatch.setattr(ac, 'readChunks', _readChunks)
    monkeypatch.setattr(ac, 'scorePlatepar', _scorePlatepar)
    monkeypatch.setattr(ac, 'fitCandidate', _fitCandidate)
    monkeypatch.setattr(ac, '_loadCatalog', lambda config, jd: None)

    def _process(name, platepar_path=None, dry_run=False):
        """ Run the automatic calibration on the next file, return its judgement. """

        # The results of the file, and the time moves 10 minutes to the next file
        results_dir = str(tmp_path/name)
        os.makedirs(results_dir, exist_ok=True)
        result = ac.autoCalibrateFile(results_dir, config, output_dir, platepar_path, dry_run=dry_run,
                                      fit_vignetting=config.auto_calibration_fit_vignetting)
        state['jd'] += 10/1440.0
        return result

    return config, output_dir, state, _process


# The photometric offset of the platepars of the camera fixture and of the zero points of the chunks, and a
#   vignetting coefficient which fails the photometry there
ZERO_POINT = 10.0
BAD_VIGNETTING = 0.0012

# The share of a platepar which is good, but not so good that no candidate could be better (see canBeImproved)
GOOD_SHARE = 0.87


def _writePlatepar(path, share, vignetting_coeff=None):
    """ Write a platepar which scores the given share in the camera fixture (and fails its photometry with
        BAD_VIGNETTING), return its path. """

    # The share the platepar scores is stored in score_share
    platepar = _platepar()
    platepar.score_share = share
    platepar.mag_lev = ZERO_POINT
    if vignetting_coeff is not None:
        platepar.vignetting_coeff = vignetting_coeff
    platepar.write(path)

    return path


def test_first_platepar_is_installed(camera):
    """ Without a platepar, a candidate which is good is installed right away. """

    from RMS.Astrometry.AutoCalibration import autoPlateparPath

    config, output_dir, state, process = camera

    # The candidate fitted on the first file is installed
    result = process('file1')
    assert result['action'] == 'installed the first platepar'
    assert result['installed'] == autoPlateparPath(output_dir, config)
    assert os.path.isfile(result['installed'])

    # The judgement is saved with the results of the file, and the state of the camera
    with open(os.path.join(os.path.dirname(output_dir), 'file1', ac.FILE_RESULT_NAME)) as f:
        assert json.load(f)['action'] == 'installed the first platepar'
    assert len(ac.readState(output_dir)['installs']) == 1


def test_good_platepar_is_kept_and_checked_periodically(camera, tmp_path):
    """ A good platepar is kept, and a better one is looked for after the interval. """

    config, output_dir, state, process = camera
    good = _writePlatepar(str(tmp_path/'good.cal'), GOOD_SHARE)

    # A candidate which is not better is not used
    assert process('file1', good)['action'] == 'candidate not better'

    # The next files are only judged until the interval of the periodic check has elapsed
    assert process('file2', good)['action'] == 'judged'
    assert process('file3', good)['action'] == 'judged'
    assert state['fits'] == 1
    process('file4', good)
    assert state['fits'] == 2


def test_checks_of_a_good_platepar_get_rarer(camera, tmp_path):
    """ The time between the fits of a candidate doubles while the same good platepar is in use, up to a day, and
        starts over with another platepar. """

    config, output_dir, state, process = camera
    good = _writePlatepar(str(tmp_path/'good.cal'), GOOD_SHARE)

    # A file every 31 minutes (the time moves by 10 with every file), the minutes at which a candidate is fitted
    fitted = []
    for i in range(160):
        fits = state['fits']
        process('file{:d}'.format(i), good)
        state['jd'] += 21/1440.0
        if state['fits'] > fits:
            fitted.append(31*i)

    # The first file after 30, 60, 120, 240, 480 and 960 minutes, and then after a day
    assert list(np.diff(fitted)) == [31, 62, 124, 248, 496, 961, 1457, 1457]

    # Another platepar is checked on the first file, which is more than 30 minutes after the last fit, and again after
    #   the first interval
    _writePlatepar(good, GOOD_SHARE)
    os.utime(good, (1e9, 1e9))
    fits = state['fits']
    process('new1', good)
    state['jd'] += 21/1440.0
    process('new2', good)
    assert state['fits'] == fits + 2


def test_no_candidate_is_fitted_if_none_can_win(camera, tmp_path):
    """ No candidate is fitted for a platepar whose worst zone matches almost all stars, as none can match clearly
        more. It is still judged, and a candidate is fitted right away when it fails. """

    config, output_dir, state, process = camera
    best = _writePlatepar(str(tmp_path/'best.cal'), 0.95)

    # Judged on every file, never fitted
    for i in range(12):
        result = process('file{:d}'.format(i), best)
        assert (result['action'] == 'judged') and result['current']['ok']
    assert state['fits'] == 0

    # The camera moved
    _writePlatepar(best, 0.2)
    process('moved', best)
    assert state['fits'] == 1


@pytest.mark.parametrize('worst, improvable', [(0.95, False), (0.91, False), (0.9, True), (0.8, True)])
def test_can_be_improved(worst, improvable):
    """ A platepar can only be improved if a candidate which matches all stars is clearly better. """

    current = _score([worst] + [0.95]*7)
    assert ac.canBeImproved(current) is improvable
    if not improvable:
        assert not ac.candidateIsBetter(_score([1.0]*8), current)[0]


def test_good_platepar_is_replaced_by_a_clearly_better_one(camera, tmp_path):
    """ A candidate which is clearly better than a good platepar replaces it after the confirmation. """

    config, output_dir, state, process = camera
    good = _writePlatepar(str(tmp_path/'good.cal'), 0.8)

    assert process('file1', good)['action'] == 'candidate waits for the confirmation'
    process('file2', good)
    assert process('file3', good)['action'] == 'installed the confirmed candidate'


@pytest.fixture
def shortFiles(camera, monkeypatch):
    """ The camera with files of a minute, and the number of judgements of platepars (scores['n']). """

    config, output_dir, state, process = camera
    scores = {'n': 0}
    score = ac.scorePlatepar

    def _count(*args, **kwargs):
        """ The scoring of a platepar, counted. """
        scores['n'] += 1
        return score(*args, **kwargs)

    monkeypatch.setattr(ac, 'scorePlatepar', _count)

    def _short(name, platepar_path=None, **kwargs):
        """ Process a file, the next one begins slightly more than a minute later. """
        result = process(name, platepar_path, **kwargs)
        state['jd'] -= 8.99/1440.0
        return result

    return config, output_dir, state, scores, _short


def test_good_platepar_is_not_judged_on_every_short_file(shortFiles, tmp_path):
    """ The judgement takes longer than the detection of a file of 30 s: a platepar whose astrometry is good is judged
        every JUDGE_MINUTES, and at once if another version is in use. The last verdict holds for the files in between,
        so they are not calibrated again when a better platepar is installed (see
        MonitorProcessFrameInterface._needsCalibration). """

    config, output_dir, state, scores, process = shortFiles
    good = _writePlatepar(str(tmp_path/'good.cal'), GOOD_SHARE)

    # Judged on the first file (with the periodic fit), and again 5 minutes later
    actions, judged = [], []
    for i in range(12):
        before = scores['n']
        result = process('file{:d}'.format(i), good)
        actions.append(result['action'])
        judged.append(scores['n'] > before)
        assert ('score' in result['current']) is judged[-1]
        assert ac.plateparVerdict(result)['ok'] is True
        assert result['judged_platepar'] == good
        assert result['clear_chunks'] == 10
    assert [i for i, value in enumerate(judged) if value] == [0, 5, 10]
    assert actions[1] == ac.RECENTLY_JUDGED and actions[5] == 'judged'

    # The saved judgement of a file in between
    with open(os.path.join(os.path.dirname(output_dir), 'file1', ac.FILE_RESULT_NAME)) as f:
        assert ac.plateparVerdict(json.load(f))['ok'] is True

    # The files in between are in the window
    assert len(ac.readState(output_dir)['files']) == 12

    # A file finished late, older than the last judged one by less than 5 minutes
    state['jd'] -= 5/1440.0
    assert process('late', good)['action'] == ac.RECENTLY_JUDGED
    state['jd'] += 4/1440.0

    # Another version of the platepar at the same path is judged at once
    _writePlatepar(good, 0.95)
    os.utime(good, (1.8e9, 1.8e9))
    assert 'score' in process('new_version', good)['current']


def test_failing_platepar_is_judged_on_every_file(shortFiles, tmp_path):
    """ A platepar whose astrometry fails is judged on every file until it is replaced, and the one on trial until its
        test. """

    config, output_dir, state, scores, process = shortFiles
    state['candidate_share'] = 0.3
    bad = _writePlatepar(str(tmp_path/'bad.cal'), 0.4)
    for i in range(4):
        verdict = process('file{:d}'.format(i), bad)['current']
        assert (verdict['astrometry_ok'] is False) and ('score' in verdict)
    assert ac.readState(output_dir)['judged'] is None


def test_candidate_is_confirmed_in_time_with_short_files(shortFiles, tmp_path):
    """ A candidate which waits for its confirmation is judged as soon as the later chunks span CONFIRM_MINUTES, also
        if the platepar in use was judged a minute before. """

    config, output_dir, state, scores, process = shortFiles
    good = _writePlatepar(str(tmp_path/'good.cal'), GOOD_SHARE)
    assert process('file0', good)['action'] == 'candidate not better'

    # A candidate fitted on the chunks up to now
    pending = _writePlatepar(os.path.join(output_dir, 'auto_pending_' + config.platepar_name), 0.95)
    saved = ac.readState(output_dir)
    saved['pending'] = {'path': pending, 'fitted_jd': saved['judged']['jd'], 'reason': 'test'}
    ac.writeState(output_dir, saved)

    results = [process('file{:d}'.format(i), good) for i in range(1, 17)]
    assert [i for i, result in enumerate(results, 1) if 'pending' in result] == [15]
    assert [i for i, result in enumerate(results, 1) if 'score' in result['current']] == [5, 10, 15]


def test_failing_platepar_is_replaced_after_confirmation(camera, tmp_path):
    """ A failing platepar which is not far worse than the candidate is replaced by it once it is confirmed on
        later chunks. """

    from RMS.Astrometry.AutoCalibration import autoPlateparPath

    config, output_dir, state, process = camera
    bad = _writePlatepar(str(tmp_path/'bad.cal'), 0.75)

    # The candidate waits for the confirmation on a later file
    result = process('file1', bad)
    assert result['current']['ok'] is False
    assert result['action'] == 'candidate waits for the confirmation'
    assert not os.path.isfile(autoPlateparPath(output_dir, config))

    # No new candidate is fitted while one waits, and it is confirmed once there are 15 minutes of chunks after the
    #   fitted ones which it was not fitted on (the second file after it, with files of 10 minutes)
    result = process('file2', bad)
    assert result['action'] == 'candidate waits for the confirmation'
    assert state['fits'] == 1

    # Confirmed on the second file after the fit, the saved candidate is removed
    pending_path = ac.readState(output_dir)['pending']['path']
    result = process('file3', bad)
    assert result['action'] == 'installed the confirmed candidate'
    assert os.path.isfile(autoPlateparPath(output_dir, config))
    assert not os.path.isfile(pending_path)


def test_unconfirmed_candidate_is_dropped(camera, tmp_path, monkeypatch):
    """ A candidate which isn't better on the later chunks is dropped. """

    config, output_dir, state, process = camera
    bad = _writePlatepar(str(tmp_path/'bad.cal'), 0.75)

    process('file1', bad)
    assert ac.readState(output_dir)['pending'] is not None

    # On the next file the candidate fails (e.g. it was fitted on a sky which changed), so it is dropped
    pending_path = ac.readState(output_dir)['pending']['path']
    _writePlatepar(pending_path, 0.1)
    process('file2', bad)
    result = process('file3', bad)
    assert result['pending']['better'] is False
    assert result['action'] != 'installed the confirmed candidate'

    # As the platepar still fails, a new candidate is fitted in its place
    assert state['fits'] == 2
    assert ac.readState(output_dir)['pending']['fitted_jd'] > state['jd'] - 15/1440.0


def test_dry_run_installs_nothing(camera):
    """ A dry run saves the candidate only, the camera keeps running without a platepar. """

    from RMS.Astrometry.AutoCalibration import autoPlateparPath

    config, output_dir, state, process = camera

    # A file processed in a dry run, without a platepar
    results_dir = os.path.join(os.path.dirname(output_dir), 'file1')
    os.makedirs(results_dir)
    result = ac.autoCalibrateFile(results_dir, config, output_dir, None, dry_run=True)

    # Nothing is installed, the candidate is saved only
    assert result['installed'] is None
    assert result['action'] == 'dry run: installed the first platepar'
    assert not os.path.isfile(autoPlateparPath(output_dir, config))
    assert os.path.isfile(os.path.join(output_dir, 'auto_candidate_' + config.platepar_name))
    assert ac.readState(output_dir)['installs'][-1]['dry_run'] is True


def test_dry_run_judges_its_candidate_as_installed(camera):
    """ A dry run takes its saved candidate as the platepar in use, so it decides as it would with the candidate
        installed, and doesn't fit a new first platepar on every file. """

    from RMS.Astrometry.AutoCalibration import autoPlateparPath

    config, output_dir, state, process = camera

    for i in range(3):
        results_dir = os.path.join(os.path.dirname(output_dir), 'file{:d}'.format(i))
        os.makedirs(results_dir)
        result = ac.autoCalibrateFile(results_dir, config, output_dir, None, dry_run=True)
        state['jd'] += 10/1440.0

    # The candidate of the first file is judged on the next ones, nothing is fitted again within the interval
    assert result['action'] == 'judged'
    assert result['current']['ok'] is True
    assert state['fits'] == 1
    assert not os.path.isfile(autoPlateparPath(output_dir, config))


@pytest.fixture
def logged(monkeypatch):
    """ The errors and the info lines logged by the automatic calibration. """

    lines = {'error': [], 'info': []}
    monkeypatch.setattr(ac.log, 'error', lambda message, *args, **kwargs: lines['error'].append(message))
    monkeypatch.setattr(ac.log, 'info', lambda message, *args, **kwargs: lines['info'].append(message))

    return lines


def _setTime(path, t):
    """ Set the modification time of a file (the version of a platepar). """

    os.utime(path, (t, t))


def test_dry_run_alarm_while_the_platepar_in_use_fails(camera, tmp_path, logged):
    """ The camera was moved while the automatic calibration runs as a dry run: the dry run fits a candidate which
        is good and only saves it, while the files are still processed with the platepar in use, which fails. The
        platepar in use is judged as well as the candidate, an error says so (once per change of the alarm, and
        again after a while), the alarm is kept for the status, and nothing is installed. Once the platepar in use
        is good again, the alarm is cleared. """

    from RMS.Astrometry.AutoCalibration import autoPlateparPath

    config, output_dir, state, process = camera
    candidate_path = os.path.join(output_dir, 'auto_candidate_' + config.platepar_name)

    # The platepar in use no longer fits the stars (the camera was moved)
    in_use = _writePlatepar(str(tmp_path/'in_use.cal'), 0.1)
    _setTime(in_use, 1000.0)

    # On the first file the candidate is fitted and saved; the platepar in use fails, the alarm starts
    result = process('file1', in_use, dry_run=True)
    assert result['action'] == 'dry run: installed the platepar on trial'
    assert result['in_use']['path'] == in_use and result['in_use']['ok'] is False
    assert os.path.isfile(candidate_path)
    assert len(logged['error']) == 1
    assert 'the platepar in use {:s} FAILS'.format(in_use) in logged['error'][0]
    assert 'no candidate platepar which is good was saved yet' in logged['error'][0]

    # On the next file the saved candidate is judged as if it were installed and is good, while the platepar in
    #   use still fails on the same chunks: the error says where the candidate is and how to install it
    result = process('file2', in_use, dry_run=True)
    assert result['judged_platepar'] == candidate_path
    assert result['current']['ok'] is True
    assert result['in_use']['ok'] is False
    assert ac.plateparVerdict(result)['ok'] is False
    assert len(logged['error']) == 2
    assert ('the dry run is on (monitor_auto_calibration_dry_run: true) and the platepar in use {:s} FAILS'.format(
        in_use) in logged['error'][1])
    assert ('a candidate platepar which is good was saved to {:s}, set monitor_auto_calibration_dry_run: false to '
            'install it'.format(candidate_path) in logged['error'][1])

    # The log of the judgement says which platepar is which
    assert any(line.startswith('Automatic calibration (dry run): the platepar in use {:s} FAILS'.format(in_use))
               for line in logged['info'])
    assert any(line.startswith('Automatic calibration (dry run): the saved candidate {:s}, which is not used, is '
                               'good'.format(candidate_path)) for line in logged['info'])

    # The alarm is kept for the status, and nothing is installed
    alarm = ac.readState(output_dir)['dry_run_alarm']
    assert alarm['platepar'] == in_use and alarm['candidate'] == candidate_path
    assert alarm['platepar_mtime'] == 1000.0
    assert not os.path.isfile(autoPlateparPath(output_dir, config))
    assert all(entry['dry_run'] for entry in ac.readState(output_dir)['installs'])

    # The same alarm is not logged again on every file, only after DRY_RUN_ALARM_LOG_MINUTES
    process('file3', in_use, dry_run=True)
    assert len(logged['error']) == 2
    saved = ac.readState(output_dir)
    saved['dry_run_alarm']['logged_unix'] -= (ac.DRY_RUN_ALARM_LOG_MINUTES + 1)*60
    ac.writeState(output_dir, saved)
    process('file4', in_use, dry_run=True)
    assert len(logged['error']) == 3

    # The platepar in use is good again (e.g. it was fitted again manually): the alarm is cleared
    _writePlatepar(in_use, 0.95)
    _setTime(in_use, os.path.getmtime(candidate_path) + 10)
    result = process('file5', in_use, dry_run=True)
    assert result['in_use']['ok'] is True
    assert 'dry_run_alarm' not in ac.readState(output_dir)
    assert any('is good again' in line for line in logged['info'])
    assert len(logged['error']) == 3


def test_dry_run_without_alarm_while_the_platepar_in_use_passes(camera, tmp_path, logged):
    """ A dry run whose platepar in use is good raises no alarm, and its judgement names the platepar in use. """

    config, output_dir, state, process = camera
    good = _writePlatepar(str(tmp_path/'good.cal'), 0.95)

    result = process('file1', good, dry_run=True)
    assert result['in_use']['path'] == good and result['in_use']['ok'] is True
    assert ac.plateparVerdict(result)['ok'] is True
    assert 'dry_run_alarm' not in ac.readState(output_dir)
    assert logged['error'] == []
    assert any(line.startswith('Automatic calibration (dry run): the platepar in use {:s} is good'.format(good))
               for line in logged['info'])


def test_without_dry_run_the_judgement_is_unchanged(camera, tmp_path, logged):
    """ Without the dry run the failing platepar is replaced as before, the judgement has no separate platepar in
        use and no alarm; an alarm of an earlier dry run is cleared once the dry run is turned off. """

    from RMS.Astrometry.AutoCalibration import autoPlateparPath

    config, output_dir, state, process = camera
    bad = _writePlatepar(str(tmp_path/'bad.cal'), 0.1)

    # An alarm left by a dry run
    saved = ac.readState(output_dir)
    saved['dry_run_alarm'] = {'platepar': bad, 'platepar_mtime': os.path.getmtime(bad), 'candidate': None,
                              'reasons': [], 'message': 'failing', 'logged_unix': 0}
    ac.writeState(output_dir, saved)

    # The failing platepar is replaced on trial right away, as without the dry run before
    result = process('file1', bad)
    assert result['action'] == 'installed the platepar on trial'
    assert result['installed'] == autoPlateparPath(output_dir, config)
    assert 'in_use' not in result
    assert ac.plateparVerdict(result) is result['current']

    # The log of the judgement is as before, and the alarm is cleared without an error
    assert any(line.startswith('Automatic calibration: the platepar FAILS on ') for line in logged['info'])
    assert 'dry_run_alarm' not in ac.readState(output_dir)
    assert logged['error'] == []


def test_terrible_platepar_is_replaced_on_trial_and_kept(camera, tmp_path):
    """ A platepar which is far worse than the candidate is replaced right away, and the new platepar is kept once
        it is good on the chunks of the following CONFIRM_MINUTES. """

    from RMS.Astrometry.AutoCalibration import autoPlateparPath

    config, output_dir, state, process = camera
    bad = _writePlatepar(str(tmp_path/'bad.cal'), 0.2)

    # Installed on trial right away, the replaced platepar is kept for a roll back, and its version reported so the
    #   files calibrated with it are calibrated again
    result = process('file1', bad)
    assert result['action'] == 'installed the platepar on trial'
    assert result['replaced_platepar_mtime'] == pytest.approx(os.path.getmtime(bad))
    assert result['installed'] == autoPlateparPath(output_dir, config)
    trial = ac.readState(output_dir)['trial']
    assert os.path.isfile(trial['previous'])

    # A file still processed with the replaced platepar (by another worker) judges the trial platepar, nothing is
    #   fitted while it is tested
    result = process('file2', bad)
    assert result['action'] == 'the platepar on trial is tested'
    assert result['current']['ok'] is True
    assert state['fits'] == 1

    # It is good on the chunks after the fit, so it is kept
    result = process('file3', autoPlateparPath(output_dir, config))
    assert result['action'] == 'kept the platepar on trial'
    assert ac.readState(output_dir)['trial'] is None
    assert not os.path.isfile(trial['previous'])
    with open(autoPlateparPath(output_dir, config)) as f:
        assert json.load(f)['score_share'] == pytest.approx(0.95)


def test_failing_trial_platepar_is_rolled_back(camera, tmp_path):
    """ A platepar on trial which fails on the following chunks, where the replaced one is clearly better, is
        replaced by the previous platepar again. """

    from RMS.Astrometry.AutoCalibration import autoPlateparPath

    config, output_dir, state, process = camera
    bad = _writePlatepar(str(tmp_path/'bad.cal'), 0.2)
    process('file1', bad)
    trial = ac.readState(output_dir)['trial']

    # The sky changes: the trial platepar fails on the later chunks, while the previous one fits them
    _writePlatepar(autoPlateparPath(output_dir, config), 0.1)
    trial_mtime = os.path.getmtime(autoPlateparPath(output_dir, config))
    _writePlatepar(trial['previous'], 0.95)
    process('file2', bad)
    result = process('file3', bad)

    # The previous platepar is put back, and the version of the rejected platepar is reported, so the files
    #   calibrated with it are calibrated again
    assert result['action'] == 'rolled back the platepar on trial'
    assert result['replaced_platepar_mtime'] == pytest.approx(trial_mtime)
    assert result['installed'] == autoPlateparPath(output_dir, config)
    with open(autoPlateparPath(output_dir, config)) as f:
        assert json.load(f)['score_share'] == pytest.approx(0.95)
    assert ac.readState(output_dir)['trial'] is None


def test_failing_trial_platepar_without_a_better_previous_is_refitted(camera, tmp_path):
    """ A platepar on trial which fails, while the replaced one is no better, is replaced by a new fit. """

    from RMS.Astrometry.AutoCalibration import autoPlateparPath

    config, output_dir, state, process = camera
    bad = _writePlatepar(str(tmp_path/'bad.cal'), 0.2)
    process('file1', bad)

    # The trial platepar fails on the later chunks, the previous one too
    _writePlatepar(autoPlateparPath(output_dir, config), 0.1)
    process('file2', bad)
    result = process('file3', bad)

    # A new candidate is fitted, far better than the failing trial platepar, so it goes on trial
    assert result['trial']['kept'] is False
    assert result['action'] == 'installed the platepar on trial'
    assert state['fits'] == 2


def test_not_enough_clear_sky(camera, monkeypatch):
    """ Without enough clear chunks nothing is judged or fitted. """

    config, output_dir, state, process = camera
    monkeypatch.setattr(ac, 'clearChunks', lambda *args, **kwargs: [])

    assert process('file1')['action'] == 'not enough clear sky'
    assert state['fits'] == 0


def test_installing_keeps_the_replaced_platepar(tmp_path):
    """ Installing a platepar keeps the one it replaces. """

    from RMS.Astrometry.AutoCalibration import autoPlateparPath

    config = cr.parse(REPO_CONFIG)
    output_dir = str(tmp_path)

    ac.installPlatepar(_platepar(), output_dir, config, 'first')
    ac.installPlatepar(_platepar(), output_dir, config, 'second')

    assert os.path.isfile(autoPlateparPath(output_dir, config))
    assert len([name for name in os.listdir(output_dir) if name.startswith('auto_replaced_')]) == 1


def test_damaged_state_starts_over(tmp_path):
    """ A damaged state file is replaced by a new state. """

    with open(ac.statePath(str(tmp_path)), 'w') as f:
        f.write('{damaged')

    assert ac.readState(str(tmp_path))['installs'] == []


def test_failed_first_attempt_is_retried_with_more_clear_sky(camera, monkeypatch):
    """ Without a platepar, a failed attempt is retried as soon as the clear chunks in the window grew enough, not
        only after RETRY_MINUTES (e.g. short files of a new camera). """

    config, output_dir, state, process = camera

    # The candidate fails at first
    state['candidate_share'] = 0.2
    clear = {'n': 4}
    monkeypatch.setattr(ac, 'clearChunks', lambda chunks, *args, **kwargs: chunks[:clear['n']])

    # Files of a minute: 4 clear chunks each, the window grows by 4 per file
    def _short(name):
        """ Process a file of a minute. """

        # The next file begins a minute later
        result = process(name)
        state['jd'] -= 9/1440.0
        return result

    # The first attempt is made with 8 clear chunks, and fails
    assert _short('file1')['action'] == 'not enough clear sky'
    assert _short('file2')['action'].startswith('candidate not better')
    assert state['fits'] == 1

    # 12 clear chunks are 1.5 times the 8 of the first attempt, so it is retried (and fails again), then 16 are
    #   not 1.5 times 12, but 20 are
    assert _short('file3')['action'].startswith('candidate not better')
    assert _short('file4')['action'] == 'judged'
    state['candidate_share'] = 0.95
    assert _short('file5')['action'] == 'installed the first platepar'
    assert state['fits'] == 3


def test_candidate_with_worse_photometry_is_not_used():
    """ A candidate whose photometry is worse in a zone is not used. """

    current = _score([0.95, 0.95, 0.95, 0.8, 0.95, 0.95, 0.95, 0.95], mag_residual=0.05)
    candidate = _score([0.95]*8, mag_residual=0.2)

    # The candidate is better in the worst zone but its photometry is worse
    better, reason = ac.candidateIsBetter(candidate, current)
    assert not better
    assert 'photometry' in reason


@pytest.mark.parametrize('current_worst, current_share, far_better', [
    (0.6, 0.6, True),      # The candidate matches 1.58 times the stars of the worst zone
    (0.75, 0.75, False),   # 1.27 times: the candidate waits for the confirmation
    (0.75, 0.5, True),     # 1.9 times the stars over the whole image (e.g. chunks not recalibrated)
    (0.0, 0.0, True),      # Nothing matches
])
def test_far_better_candidate(current_worst, current_share, far_better):
    """ A candidate is installed on trial only if it matches TRIAL_MATCH_RATIO times the share of the stars of a
        failing platepar, over the whole image or in the worst zone. """

    candidate = _score([0.95]*8)
    candidate.share = 0.95
    current = _score([current_worst] + [0.95]*7)
    current.share = current_share

    assert ac.candidateIsFarBetter(candidate, current) is far_better


def test_good_platepar_is_never_replaced_on_trial():
    """ A platepar which is good is not replaced on trial, however much better the candidate is. """

    candidate = _score([0.95]*8)
    candidate.share = 0.95
    current = _score([0.5]*8)
    current.share = 0.5

    assert ac.judgeScore(current)[0]
    assert not ac.candidateIsFarBetter(candidate, current)


def test_older_file_finishing_late_makes_no_decision(camera, tmp_path):
    """ A file older than the last decision (a worker which finished late) is judged and its chunks are kept, but
        no platepar is fitted, installed or put on trial from its older window. """

    config, output_dir, state, process = camera
    good = _writePlatepar(str(tmp_path/'good.cal'), GOOD_SHARE)

    # A newer file makes the periodic attempt
    state['jd'] += 30/1440.0
    process('newer', good)
    decided = ac.readState(output_dir)['last_attempt_jd']
    assert state['fits'] == 1

    # An older file finishes later: judged only, the state of the decisions doesn't go back
    state['jd'] -= 30/1440.0
    result = process('older', good)
    assert result['action'] == 'judged'
    assert state['fits'] == 1
    assert ac.readState(output_dir)['last_attempt_jd'] == decided


def test_fit_is_hinted_with_the_pointing_of_a_good_platepar(camera, tmp_path):
    """ The periodic fit of a camera whose platepar is good searches only around its pointing (much faster); a fit
        without a platepar or for a failing one searches the whole sky, so a camera which moved is still found. """

    config, output_dir, state, process = camera

    # Without a platepar: no hint
    process('file0')
    assert state['fit_kwargs'].get('position_hint') is None

    # A good platepar: a hint around its pointing, with a radius of a few fields of view
    good = _writePlatepar(str(tmp_path/'good.cal'), GOOD_SHARE)
    state['jd'] += 60/1440.0
    process('file1', good)
    hint = state['fit_kwargs'].get('position_hint')
    assert hint is not None
    ra, dec, radius = hint
    assert (0 <= ra < 360) and (-90 <= dec <= 90) and (radius > 10)

    # A failing platepar: no hint
    bad = _writePlatepar(str(tmp_path/'bad.cal'), 0.75)
    state['jd'] += 60/1440.0
    process('file2', bad)
    assert state['fit_kwargs'].get('position_hint') is None


def test_installed_platepar_never_missing_during_an_install(tmp_path, monkeypatch):
    """ While a platepar replaces the installed one, the installed path always exists (other workers read it
        without the lock). """

    from RMS.Astrometry.AutoCalibration import autoPlateparPath

    config = cr.parse(REPO_CONFIG)
    output_dir = str(tmp_path)
    ac.installPlatepar(_platepar(), output_dir, config, 'first')

    # The write of the new platepar finds the old one still in place
    seen = []
    real_write = ac.writePlatepar
    monkeypatch.setattr(ac, 'writePlatepar', lambda pp, path: (seen.append(os.path.isfile(path)),
                                                                 real_write(pp, path)))
    ac.installPlatepar(_platepar(), output_dir, config, 'second')

    assert seen == [True]
    assert os.path.isfile(autoPlateparPath(output_dir, config))
    assert len([name for name in os.listdir(output_dir) if name.startswith('auto_replaced_')]) == 1


def test_reprocessing_an_older_night_still_fits(camera):
    """ A file much older than the last attempt (an older night processed again) is not a late worker: without a
        platepar a candidate is fitted for it. """

    config, output_dir, state, process = camera
    state['candidate_share'] = 0.2

    # The last attempt is from a file a day later
    process('newer')
    assert state['fits'] == 1
    state['jd'] -= 1.0
    process('older')
    assert state['fits'] == 2


def test_unreadable_trial_platepar_ends_the_trial(camera, tmp_path):
    """ A platepar on trial which can't be read ends the trial instead of failing every following file. """

    from RMS.Astrometry.AutoCalibration import autoPlateparPath

    config, output_dir, state, process = camera
    bad = _writePlatepar(str(tmp_path/'bad.cal'), 0.2)
    process('file1', bad)
    assert ac.readState(output_dir)['trial'] is not None

    with open(autoPlateparPath(output_dir, config), 'w') as f:
        f.write('{damaged')
    process('file2', bad)
    assert ac.readState(output_dir)['trial'] is None


def test_mask_drops_mostly_masked_zones_and_the_mask_edge():
    """ With a mask, a zone mostly under the mask is not judged, and detections next to the mask (e.g. lit branches
        of a tree, half-hidden stars) are not counted, so a good platepar doesn't fail on them. """

    import cv2

    # A platepar and a chunk of stars which all match (the catalog is made from the stars themselves)
    pp = _platepar()
    pp.X_res, pp.Y_res = 512, 512
    config = cr.parse(REPO_CONFIG)
    rng = np.random.default_rng(1)
    x, y = rng.uniform(5, 507, 800), rng.uniform(5, 507, 800)
    stars = _stars(x, y, fwhm=2.0)

    # The bottom right corner is masked, and a tree on the left side with unmatched detections along its edge
    mask = np.full((512, 512), 255, np.uint8)
    mask[380:, 380:] = 0
    cv2.circle(mask, (40, 256), 60, 0, -1)
    keep = mask[y.astype(int), x.astype(int)] > 0
    stars = stars[keep]
    edge = cv2.dilate((mask == 0).astype(np.uint8), np.ones((5, 5), np.uint8)) & (mask > 0)
    ey, ex = np.nonzero(edge)
    k = rng.choice(len(ex), 150, replace=False)
    spurious = _stars(ex[k] + 0.3, ey[k] + 0.3, fwhm=2.0)

    # Matching: every real star is matched, the spurious ones are not
    def _match(platepar, jd, chunk_stars, catalog_stars, lim_mag, match_radius):
        n = len(chunk_stars)
        dist = np.where(np.arange(n) < len(stars), 0.1, np.inf)
        return dist, np.zeros(n), np.zeros(n), np.zeros(n)

    import unittest.mock
    with unittest.mock.patch.object(ac, 'matchChunk', _match):
        chunks = [('FF_XX0001_20251225_010000_000_0000000.fits', 2461000.5, np.vstack([stars, spurious]))]
        without = ac.scorePlatepar(pp, chunks, None, config, recalibrate=False)
        masked = ac.scorePlatepar(pp, chunks, None, config, recalibrate=False, mask=mask)

    left = without.zones.index('side_left')
    assert without.zone_share[left] < 0.8
    assert masked.zone_share[left] > 0.99

    # The masked corner: the outer ring there is mostly masked, but the ring has other corners; a zone which is
    #   mostly masked is not judged
    mask2 = np.full((512, 512), 255, np.uint8)
    mask2[256:, :] = 0
    mask2[:, :180] = 0
    with unittest.mock.patch.object(ac, 'matchChunk', _match):
        masked2 = ac.scorePlatepar(pp, [chunks[0][:2] + (stars,)], None, config, recalibrate=False, mask=mask2)
    assert not masked2.judged()[masked2.zones.index('side_bottom')]
    assert not masked2.judged()[masked2.zones.index('side_left')]


def test_sections_which_fail_on_held_out_chunks_are_dropped(monkeypatch):
    """ A section fitted to a wrong solution (it can pair many stars of its own chunk) fails on the held-out chunks
        and is dropped before the agreement: two sections which are good and agree give the candidate, one wrong fit no
        longer blocks it. """

    import RMS.Astrometry.AutoPlatepar as ap

    config = cr.parse(REPO_CONFIG)
    chunks = [('FF_XX0001_20251225_0100{:02d}_000_0000000.fits'.format(i), 2461000.5 + i/1440.0,
               _stars(np.linspace(10, 500, 60), np.linspace(10, 500, 60))) for i in range(8)]

    # Sections 0 and 3 are wrong fits (their mag_lev marks them), 1 and 2 are good
    calls = {'n': 0}

    def _fit(dir_path, config, catalog_stars, ff_name=None, **kwargs):
        pp = _platepar()
        pp.mag_lev = 0.05 if calls['n'] in (0, 3) else 0.95
        calls['n'] += 1
        return pp, list(range(80)), ff_name

    monkeypatch.setattr(ap, 'autoFitPlatepar', _fit)
    # A wrong fit matches few stars on the held-out chunks, which can't be recalibrated with it
    monkeypatch.setattr(ac, 'scorePlatepar', lambda pp, *a, **k: _score([pp.mag_lev]*8,
                                                                        recalibrated=(0 if pp.mag_lev < 0.5 else 10)))
    monkeypatch.setattr(ac, 'sectionDifference', lambda a, b, jd, fwhm: (0.0, 0.0) if a.mag_lev == b.mag_lev
                        else (5.0, 10.0))
    monkeypatch.setattr(ac, 'fitPhotometry', lambda *a, **k: {})

    candidate, info = ac.fitCandidate({c[0]: '.' for c in chunks}, chunks, chunks[:2], None, config)

    assert candidate is not None, info
    assert candidate.mag_lev == pytest.approx(0.95)
    assert len(info['agreeing_sections']) == 2
    assert sum(1 for s in info['sections'] if s.get('held_out_ok') is False) == 2


def test_sections_are_judged_with_their_own_photometry(monkeypatch):
    """ A new camera: the sections come from the plate solver with the default vignetting coefficient, which can be
        far from the camera's (e.g. a wide 1080p camera without a flat). Every section's photometry, with its
        vignetting, is fitted before it is judged on the held-out chunks, as the candidate is; otherwise every
        section fails on the photometry alone. """

    import RMS.Astrometry.AutoPlatepar as ap

    config = cr.parse(REPO_CONFIG)
    chunks = [('FF_XX0001_20251225_0100{:02d}_000_0000000.fits'.format(i), 2461000.5 + i/1440.0,
               _stars(np.linspace(10, 500, 60), np.linspace(10, 500, 60))) for i in range(8)]

    # The plate solver gives every section the default vignetting coefficient
    def _fit(dir_path, config, catalog_stars, ff_name=None, **kwargs):
        pp = _platepar()
        pp.vignetting_coeff = 0.00067
        return pp, list(range(80)), ff_name

    monkeypatch.setattr(ap, 'autoFitPlatepar', _fit)

    # The fitted photometry finds the camera's coefficient, with which the photometry is good; with the default one
    #   the photometric residual of the outer zone fails the judgement
    fitted = []

    def _photometry(platepar, chunks, catalog_stars, config, ff_frames=256, fit_vignetting=False):
        if fit_vignetting:
            platepar.vignetting_coeff = 0.00027
        fitted.append(fit_vignetting)
        return {'vignetting_coeff': platepar.vignetting_coeff, 'vignetting_fitted': fit_vignetting}

    def _scorePlatepar(pp, *args, **kwargs):
        score = _score([0.95]*8)
        if pp.vignetting_coeff != 0.00027:
            score.zone_mag_residual = np.full(len(score.zones), -0.57)
        return score

    monkeypatch.setattr(ac, 'fitPhotometry', _photometry)
    monkeypatch.setattr(ac, 'scorePlatepar', _scorePlatepar)
    monkeypatch.setattr(ac, 'sectionDifference', lambda a, b, jd, fwhm: (0.0, 0.0))

    candidate, info = ac.fitCandidate({c[0]: '.' for c in chunks}, chunks, chunks[:2], None, config,
                                      fit_vignetting=True)

    # Every section is good with its own photometry, and the candidate keeps the fitted coefficient
    assert candidate is not None, info
    assert all(s.get('held_out_ok') for s in info['sections'] if s['fitted'])
    assert candidate.vignetting_coeff == pytest.approx(0.00027)
    assert all(fitted)


def test_flat_fielded_camera_never_fits_vignetting(monkeypatch):
    """ A camera with a flat (use_flat): the flat corrects the vignetting, so even when the vignetting fit is asked
        for (e.g. a first platepar, or the vignetting option on), it isn't fitted and the coefficient stays 0. """

    import RMS.Astrometry.AutoPlatepar as ap

    config = cr.parse(REPO_CONFIG)
    chunks = [('FF_XX0001_20251225_0100{:02d}_000_0000000.fits'.format(i), 2461000.5 + i/1440.0,
               _stars(np.linspace(10, 500, 60), np.linspace(10, 500, 60))) for i in range(8)]

    # The plate solver of flat fielded stars gives a coefficient of 0
    def _fit(dir_path, config, catalog_stars, ff_name=None, use_flat=False, **kwargs):
        pp = _platepar()
        pp.vignetting_coeff = 0.0 if use_flat else 0.00067
        return pp, list(range(80)), ff_name

    monkeypatch.setattr(ap, 'autoFitPlatepar', _fit)

    # A vignetting fit would give a coefficient
    fitted = []

    def _photometry(platepar, chunks, catalog_stars, config, ff_frames=256, fit_vignetting=False):
        if fit_vignetting:
            platepar.vignetting_coeff = 0.00027
        fitted.append(fit_vignetting)
        return {'vignetting_coeff': platepar.vignetting_coeff, 'vignetting_fitted': fit_vignetting}

    monkeypatch.setattr(ac, 'fitPhotometry', _photometry)
    monkeypatch.setattr(ac, 'scorePlatepar', lambda pp, *args, **kwargs: _score([0.95]*8))
    monkeypatch.setattr(ac, 'sectionDifference', lambda a, b, jd, fwhm: (0.0, 0.0))

    # Asked for, with a coefficient given (the one of an existing platepar): neither is used with a flat
    candidate, info = ac.fitCandidate({c[0]: '.' for c in chunks}, chunks, chunks[:2], None, config,
                                      use_flat=True, fit_vignetting=True, vignetting_coeff=0.00067)

    assert candidate is not None, info
    assert fitted and (not any(fitted))
    assert candidate.vignetting_coeff == 0.0


### Chunk times ###

def _writeChunk(dir_path, name, x, y, ff_frames):
    """ Write a CALSTARS file with one chunk of stars at the given positions. """

    from RMS.Formats import CALSTARS

    rows = [[yi, xi, 1000, 100, 2.0, 20, 50, 0] for xi, yi in zip(x, y)]
    CALSTARS.writeCALSTARS([[name, rows]], str(dir_path), 'CALSTARS_XX0001_test.txt', 'XX0001', 720, 1280,
                           chunk_frames=ff_frames)


def test_chunk_time_is_the_middle_of_its_frames(tmp_path):
    """ The stars of a chunk are measured on its frames stacked together, so the time of a chunk is the middle of its
        frames, the same as the recalibration of the chunk uses, not the time of its first frame. """

    from RMS.Astrometry.Conversions import date2JD, datetime2JD
    from RMS.Formats import FFfile

    config = cr.parse(REPO_CONFIG)
    config.fps = 10.0
    name = 'FF_XX0001_20261021_031500_000_0000000.fits'
    _writeChunk(tmp_path, name, [100.0], [200.0], 128)

    chunks, ff_frames = ac.readChunks(str(tmp_path), config)

    # 128 frames at 10 fps: the middle is 6.4 s after the first frame
    assert ff_frames == 128
    assert abs((chunks[0][1] - datetime2JD(FFfile.filenameToDatetime(name)))*86400 - 6.4) < 1e-3
    assert chunks[0][1] == date2JD(*FFfile.getMiddleTimeFF(name, config.fps, ret_milliseconds=True, ff_frames=128))


def test_chunk_read_from_its_calstars_is_scored_at_its_time(tmp_path):
    """ A platepar which fits the stars of a chunk exactly scores a distance near zero on the chunk read from its
        CALSTARS file: the stars are where the sky was in the middle of the chunk (128 frames at 10 fps, 6.4 s after
        its first frame, which would shift the stars by about 0.4 px on this camera). """

    from RMS.Astrometry.ApplyAstrometry import xyToRaDecPP
    from RMS.Astrometry.Conversions import date2JD
    from RMS.Formats import FFfile

    config = cr.parse(REPO_CONFIG)
    config.width, config.height, config.fps = 1280, 720, 10.0
    platepar = _platepar()
    name = 'FF_XX0001_20261021_031500_000_0000000.fits'
    jd_mid = date2JD(*FFfile.getMiddleTimeFF(name, config.fps, ret_milliseconds=True, ff_frames=128))

    # Stars over the image, and the catalog stars where they are on the sky in the middle of the chunk
    rng = np.random.default_rng(3)
    x, y = rng.uniform(40, 1240, 200), rng.uniform(40, 680, 200)
    _, ra, dec, _ = xyToRaDecPP(np.full(len(x), jd_mid), x, y, np.ones(len(x)), platepar,
                                extinction_correction=False, jd_time=True)
    catalog_stars = np.column_stack([ra, dec, np.full(len(x), 3.0)])
    _writeChunk(tmp_path, name, x, y, 128)

    # The chunk read from its file and scored with the platepar as it is
    chunks, ff_frames = ac.readChunks(str(tmp_path), config)
    score = ac.scorePlatepar(platepar, chunks, catalog_stars, config, ff_frames=ff_frames, recalibrate=False)

    assert score.n_matched > 150
    assert score.dist < 0.02


def test_chunks_timed_by_the_frame_rate_of_the_calstars_header(tmp_path, monkeypatch):
    """ The chunks of a CALSTARS file with the measured frame rate in its header are timed with it (not with the
        frame rate of the config), and their recalibration uses the same time. """

    import RMS.Astrometry.ApplyRecalibrate as ar
    from RMS.Astrometry.Conversions import date2JD
    from RMS.Formats import CALSTARS
    from RMS.Formats.FFfile import getMiddleTimeFF

    config = cr.Config()
    config.fps = 25.0
    name = 'FF_XX0001_20261105_101112_345_0000000.fits'
    CALSTARS.writeCALSTARS([[name, [(10.0, 20.0, 100, 10, 2.0, 5, 20.0, 0)]]], str(tmp_path), 'CALSTARS_test.txt',
                           'XX0001', 720, 1280, chunk_frames=128, fps=10.0)

    chunks, ff_frames = ac.readChunks(str(tmp_path), config)
    assert ff_frames == 128
    assert chunks[0][1] == pytest.approx(date2JD(*getMiddleTimeFF(name, 10.0, ret_milliseconds=True,
                                                                  ff_frames=128)), abs=1e-9)

    # The recalibration of the chunk at that time: the frame rate it is given puts the middle of the chunk there
    seen = []
    monkeypatch.setattr(ar, 'recalibratePlateparsForFF', lambda platepar, names, calstars, catalog, config, **kw:
                        seen.append(config.fps) or {})
    ac.recalibrateChunk(Platepar(), name, chunks[0][2], None, config, ff_frames, jd=chunks[0][1])
    ac.recalibrateChunk(Platepar(), name, chunks[0][2], None, config, ff_frames)
    assert seen[0] == pytest.approx(10.0, rel=1e-4)
    assert seen[1] == 25.0
    assert config.fps == 25.0


def test_median_fwhm_of_measured_widths_only():
    """ The width of the stars is the median of the measured widths: the -1 of older CALSTARS files (no width)
        is left out, and without any measured width it is the default. """

    stars = np.zeros((5, 8))
    stars[:, ac.STAR_FWHM] = [-1, -1, -1, 3.0, 3.0]
    assert ac.medianFWHM([('a', 0.0, stars)]) == 3.0

    stars[:, ac.STAR_FWHM] = -1
    assert ac.medianFWHM([('a', 0.0, stars)]) == ac.DEFAULT_FWHM
    assert ac.medianFWHM([]) == ac.DEFAULT_FWHM


def test_detections_next_to_the_mask_left_out_of_the_photometry(monkeypatch):
    """ The photometry of a chunk is fitted only on the stars in the usable area of the mask, as the score is. """

    seen = []
    monkeypatch.setattr(ac, 'recalibrateChunk', lambda pp, name, stars, cat, config, ff, jd=None: (pp, True))
    monkeypatch.setattr(ac, 'matchChunk', lambda pp, jd, stars, cat, lim, radius: (
        np.zeros(len(stars)), np.zeros(len(stars)), np.zeros(len(stars)), np.full(len(stars), 5.0)))
    monkeypatch.setattr(ac, 'extinctionCorrectionTrueToApparent', lambda mag, ra, dec, jd, pp: mag)

    def _fit(intensity, radius, mags, fixed_vignetting=None):
        seen.append(len(intensity))
        return [10.0], 0.1, None, None, None, None

    monkeypatch.setattr(ac, 'photometryFitRobust', _fit)

    config = cr.Config()
    config.min_matched_stars = 3
    pp = Platepar()
    pp.X_res, pp.Y_res = 100, 100
    pp.vignetting_coeff = 0.0

    # 10 stars on the left, 10 on the right half which is masked
    stars = np.zeros((20, 8))
    stars[:, ac.STAR_Y] = 50
    stars[:10, ac.STAR_X], stars[10:, ac.STAR_X] = 20, 80
    stars[:, ac.STAR_INTENSITY] = 1000
    stars[:, ac.STAR_FWHM] = 2.0
    mask = np.ones((100, 100), dtype=np.uint8)
    mask[:, 50:] = 0

    ac.scorePlatepar(pp, [('FF', 0.0, stars)], None, config, mask=mask)
    assert seen == [10]


def test_fitted_vignetting_within_the_limit_of_a_platepar(monkeypatch):
    """ The fitted vignetting coefficient is at most the one a platepar keeps when it is read, so the coefficient
        which is judged is the one which is used: for stars whose brightness falls off far more than the limit, the
        fit stops at it. """

    from RMS.Astrometry.ApplyAstrometry import limitVignettingCoefficient

    pp = Platepar()
    pp.X_res, pp.Y_res = 1280, 720
    pp.vignetting_coeff = 0.0
    config = cr.Config()
    config.min_matched_stars = 3

    # Stars to the corners whose magnitudes need a coefficient beyond the limit
    rng = np.random.default_rng(1)
    n = 200
    x, y = rng.uniform(0, 1280, n), rng.uniform(0, 720, n)
    radius = np.hypot(x - 640, y - 360)
    true_coeff = 0.0025
    mags = rng.uniform(2, 5, n)
    intensity = 10**(-0.4*(mags - 10.0))*np.cos(true_coeff*radius)**4
    stars = np.zeros((n, 8))
    stars[:, ac.STAR_X], stars[:, ac.STAR_Y], stars[:, ac.STAR_INTENSITY], stars[:, ac.STAR_FWHM] = \
        x, y, intensity, 2.0

    monkeypatch.setattr(ac, 'recalibrateChunk', lambda pp, name, stars, cat, config, ff, jd=None: (pp, True))
    monkeypatch.setattr(ac, 'matchChunk', lambda pp, jd, s, cat, lim, radius: (np.zeros(n), np.zeros(n),
                                                                               np.zeros(n), mags))
    monkeypatch.setattr(ac, 'extinctionCorrectionTrueToApparent', lambda mag, ra, dec, jd, pp: mag)

    coeff, reason = ac._jointVignetting(pp, [('FF', 0.0, stars)], None, config, 256)
    limit = limitVignettingCoefficient(1280, 720, np.inf)
    assert coeff <= limit*(1 + 1e-6)
    assert coeff == pytest.approx(limit, rel=0.02)


def test_default_config_turns_auto_calibration_on_and_a_missing_option_keeps_it_off(tmp_path):
    """ The default config file turns automatic calibration on, an older config file without the option keeps
    it off.
    """

    # The default config file has the option on
    assert cr.parse(REPO_CONFIG).auto_calibration

    # The same config file without the option keeps it off
    with open(REPO_CONFIG) as f:
        lines = [line for line in f if not line.startswith("auto_calibration:")]

    old_config = tmp_path/".config"
    old_config.write_text("".join(lines))

    assert not cr.parse(str(old_config)).auto_calibration


def _vignettedChunks(monkeypatch, true_coeff, n_chunks=12, n_stars=400):
    """ Clear chunks whose star brightness falls off with the given vignetting coefficient, with the recalibration
        and the catalog match replaced by stand-ins (every star matched, at its catalog magnitude).
    """

    rng = np.random.default_rng(3)
    chunks, mags_of = [], {}
    for i in range(n_chunks):
        x, y = rng.uniform(0, 1280, n_stars), rng.uniform(0, 720, n_stars)
        radius = np.hypot(x - 640, y - 360)
        mags = rng.uniform(2, 5, n_stars)
        intensity = 10**(-0.4*(mags - 10.0))*np.cos(true_coeff*radius)**4*10**(-0.4*rng.normal(0, 0.03, n_stars))
        stars = np.zeros((n_stars, 8))
        stars[:, ac.STAR_X], stars[:, ac.STAR_Y], stars[:, ac.STAR_INTENSITY], stars[:, ac.STAR_FWHM] = \
            x, y, intensity, 2.0
        name = 'FF_{:02d}'.format(i)
        chunks.append((name, JD_CHUNKS + i/1440.0, stars))
        mags_of[id(stars)] = mags

    monkeypatch.setattr(ac, 'recalibrateChunk', lambda pp, name, stars, cat, config, ff, jd=None: (pp, True))
    monkeypatch.setattr(ac, 'matchChunk', lambda pp, jd, stars, cat, lim, radius: (
        np.zeros(len(stars)), np.zeros(len(stars)), np.zeros(len(stars)), mags_of[id(stars)]))
    monkeypatch.setattr(ac, 'extinctionCorrectionTrueToApparent', lambda mag, ra, dec, jd, pp: mag)

    return chunks


JD_CHUNKS = 2461000.0


@pytest.mark.parametrize("start_coeff, kept", [(0.0, True), (0.0008, False)])
def test_vignetting_refit_kept_only_if_the_photometry_gets_better(monkeypatch, start_coeff, kept):
    """ The vignetting coefficient of an existing platepar is refitted on half of the clear chunks and kept only if
        the photometry of the other half gets better: a platepar without vignetting gets the camera's, one which
        already has it keeps its own.
    """

    chunks = _vignettedChunks(monkeypatch, 0.0008)
    config = cr.Config()
    config.min_matched_stars = 3
    pp = Platepar()
    pp.X_res, pp.Y_res = 1280, 720
    pp.vignetting_coeff = start_coeff

    refitted, info = ac.refitVignetting(pp, chunks, None, config)
    assert info['kept'] == kept, info['reason']
    if kept:
        assert refitted is not pp
        assert refitted.vignetting_coeff == pytest.approx(0.0008, rel=0.1)
        assert pp.vignetting_coeff == start_coeff
    else:
        assert refitted is pp


def test_vignetting_refit_enabled():
    """ The vignetting of an existing platepar is refitted only if asked for, and never with a flat. """

    config = cr.Config()
    assert not ac.vignettingRefitEnabled(config)
    config.auto_calibration_fit_vignetting = True
    assert ac.vignettingRefitEnabled(config)
    config.use_flat = True
    assert not ac.vignettingRefitEnabled(config)


### Astrometry and photometry judged and refitted separately ###

# A vignetting coefficient with which the photometry of the camera fixture is good
GOOD_VIGNETTING = 0.0005


def _assertSameAstrometry(platepar, other):
    """ Every parameter of two platepars apart from the photometry is identical (bit for bit, as written). """

    from RMS.Astrometry.JointDistortionFit import PHOTOMETRY_PARAMETERS

    # The photometry of the other platepar set to the first one's, then the two have to be written the same
    first, second = copy.deepcopy(platepar), copy.deepcopy(other)
    for name in PHOTOMETRY_PARAMETERS:
        setattr(second, name, getattr(first, name, None))

    assert first.jsonStr() == second.jsonStr()


def _refitVignettingStandIn(monkeypatch, calls):
    """ A refit of the vignetting which finds GOOD_VIGNETTING, and also moves the astrometry of its copy,
        which must never reach the platepar whose photometry is refitted. The number of chunks of every call
        is recorded. """

    def _refitVignetting(platepar, chunks, catalog_stars, config, ff_frames=256, mask=None):
        calls.append(len(chunks))
        trial = copy.deepcopy(platepar)
        trial.vignetting_coeff = GOOD_VIGNETTING
        trial.RA_d += 1.0
        trial.score_share = 0.5
        return trial, {'kept': True, 'reason': 'better'}

    monkeypatch.setattr(ac, 'refitVignetting', _refitVignetting)


def test_judgement_split_into_astrometry_and_photometry():
    """ The astrometry and the photometry of a platepar are judged separately, and together as before. """

    # Only the photometry fails
    verdict = ac.judgeScoreSplit(_score([0.95]*8, mag_stddev=0.35))
    assert verdict['astrometry_ok'] and (not verdict['photometry_ok'])
    assert verdict['photometry_reasons'] == ['photometric scatter 0.35 mag']

    # Only the astrometry fails
    verdict = ac.judgeScoreSplit(_score([0.95, 0.95, 0.95, 0.2, 0.95, 0.95, 0.95, 0.95]))
    assert (not verdict['astrometry_ok']) and verdict['photometry_ok']

    # Both, the reasons of the astrometry first
    score = _score([0.95, 0.95, 0.95, 0.2, 0.95, 0.95, 0.95, 0.95], mag_residual=0.4)
    verdict = ac.judgeScoreSplit(score)
    assert ac.judgeScore(score) == (False, verdict['astrometry_reasons'] + verdict['photometry_reasons'])
    assert verdict['reasons'] == verdict['astrometry_reasons'] + verdict['photometry_reasons']


def test_photometry_alone_failing_is_no_reason_for_a_new_astrometry():
    """ A candidate of the astrometry replaces a platepar whose photometry alone fails only if it is clearly
        better, as for a good platepar, and never on trial; one whose astrometry fails is replaced by any good
        candidate, also one whose photometry fails as well while the current photometry fails (both are
        refitted separately). """

    candidate = _score([0.95]*8)
    candidate.share = 0.95
    hazy = _score([0.9]*8, mag_stddev=0.35)
    hazy.share = 0.5

    # Not better (the worst zone isn't clearly better), and not on trial
    assert not ac.candidateIsBetter(candidate, hazy)[0]
    assert not ac.candidateIsFarBetter(candidate, hazy)

    # The astrometry fails as well: a candidate whose photometry fails too replaces it
    both = _score([0.95, 0.95, 0.95, 0.2, 0.95, 0.95, 0.95, 0.95], mag_stddev=0.35)
    hazy_candidate = _score([0.95]*8, mag_stddev=0.35)
    assert ac.candidateIsBetter(hazy_candidate, both)[0]

    # A candidate whose photometry fails doesn't replace a platepar whose photometry is good
    astrometry_fails = _score([0.95, 0.95, 0.95, 0.2, 0.95, 0.95, 0.95, 0.95])
    assert not ac.candidateIsBetter(hazy_candidate, astrometry_fails)[0]


def test_photometry_alone_failing_refits_only_the_photometry(camera, tmp_path, monkeypatch):
    """ A platepar whose astrometry is good but whose photometry fails (here its vignetting) gets only its
        photometry refitted: no candidate of the astrometry is fitted, the refit waits for the confirmation on
        a later file like a candidate, and the installed platepar has every parameter but the photometry
        exactly as before. """

    from RMS.Astrometry.AutoCalibration import autoPlateparPath

    config, output_dir, state, process = camera
    config.auto_calibration_fit_vignetting = True
    config.use_flat = False
    vignetting_calls = []
    _refitVignettingStandIn(monkeypatch, vignetting_calls)
    path = _writePlatepar(str(tmp_path/'vignetted.cal'), 0.95, vignetting_coeff=BAD_VIGNETTING)

    # The photometry alone fails: its refit waits for the confirmation, nothing else is fitted
    result = process('file1', path)
    assert result['current']['astrometry_ok'] and (not result['current']['photometry_ok'])
    assert result['action'] == 'refitted photometry waits for the confirmation'
    assert result['photometry']['reliable'] is True
    assert ac.readState(output_dir)['pending']['kind'] == 'photometry'
    assert vignetting_calls

    # Confirmed on the second file after the refit
    assert process('file2', path)['action'] == 'candidate waits for the confirmation'
    result = process('file3', path)
    assert result['action'] == 'installed the confirmed photometry'

    # No candidate of the astrometry was ever fitted, and the installed platepar differs only in its
    #   photometry
    assert state['fits'] == 0
    installed, before = Platepar(), Platepar()
    installed.read(autoPlateparPath(output_dir, config))
    before.read(path)
    assert installed.vignetting_coeff == pytest.approx(GOOD_VIGNETTING)
    assert before.vignetting_coeff == pytest.approx(BAD_VIGNETTING)
    _assertSameAstrometry(before, installed)


@pytest.mark.parametrize('haze, reason', [(True, 'the sky is not photometric'),
                                          (False, 'the refitted photometry fails too')])
def test_photometry_failing_on_haze_or_not_fixed_is_recorded(camera, tmp_path, monkeypatch, haze, reason):
    """ A photometry which fails on a sky with haze is recorded as unreliable without a refit, and so is one
        whose refit fails as well (here the vignetting isn't refitted for the camera); the platepar is kept,
        and no candidate of the astrometry is fitted, also after the interval of the periodic fit. """

    from RMS.Astrometry.AutoCalibration import autoPlateparPath

    config, output_dir, state, process = camera
    state['haze'] = haze
    refits = []
    real_refit = ac.refitPhotometry
    monkeypatch.setattr(ac, 'refitPhotometry',
                        lambda *args, **kwargs: refits.append(1) or real_refit(*args, **kwargs))
    path = _writePlatepar(str(tmp_path/'hazy.cal'), 0.95, vignetting_coeff=BAD_VIGNETTING)

    for i in range(5):
        result = process('file{:d}'.format(i), path)
        if result['action'] != 'judged':
            assert result['action'].startswith('photometry not reliable: ' + reason)
            assert result['photometry']['reliable'] is False

    # The refit only without haze, nothing installed or pending, no candidate fitted
    assert bool(refits) is (not haze)
    assert ac.readState(output_dir)['pending'] is None
    assert not os.path.isfile(autoPlateparPath(output_dir, config))
    assert state['fits'] == 0


def test_astrometric_refit_keeps_the_model_and_the_photometry(camera, tmp_path):
    """ A platepar whose astrometry fails is refitted in its own model (here another distortion type than the
        config's), the model of the config is tried only if no candidate can be fitted in it; the candidate
        carries the photometry of the platepar it would replace. """

    config, output_dir, state, process = camera

    # A platepar of another distortion type than the config's, with its own photometry, whose astrometry fails
    platepar = _platepar()
    platepar.setDistortionType('poly3+radial5', reset_params=True)
    platepar.score_share = 0.75
    platepar.mag_lev, platepar.vignetting_coeff = ZERO_POINT, 0.0007
    path = str(tmp_path/'poly.cal')
    platepar.write(path)

    # Fitted in its model, the candidate waits for the confirmation with the photometry of the platepar
    result = process('file1', path)
    assert result['action'] == 'candidate waits for the confirmation'
    assert [model['distortion_type'] for model in state['models']] == ['poly3+radial5']
    assert state['fit_kwargs']['judge_photometry'] is True
    pending = ac._platepar(ac.readState(output_dir)['pending']['path'], False)
    assert pending.vignetting_coeff == pytest.approx(0.0007)
    assert pending.mag_lev == pytest.approx(ZERO_POINT)

    # No candidate in its model: the model of the config is fitted next
    os.remove(ac.readState(output_dir)['pending']['path'])
    state['models'], state['model_fails'] = [], True
    state['jd'] += 30/1440.0
    result = process('file2', path)
    assert [None if model is None else model['distortion_type'] for model in state['models']] \
        == ['poly3+radial5', None]
    assert result['candidate']['models_tried'][0]['reason'] == 'only 1 sections agree'


def test_model_of_the_candidates():
    """ The candidates are fitted in the model of the platepar in use, then in the config's if it is another
        one; without a platepar in the config's. """

    config = cr.parse(REPO_CONFIG)
    platepar = _platepar()

    assert ac.candidateModels(None, config) == [None]
    assert ac.candidateModels(platepar, config) == [{'distortion_type': 'radial7-odd', 'equal_aspect': True,
                                                     'asymmetry_corr': True, 'decentering_corr': False,
                                                     'force_distortion_centre': False}]

    platepar.setDistortionType('poly3+radial5', reset_params=True)
    models = ac.candidateModels(platepar, config)
    assert (models[0]['distortion_type'] == 'poly3+radial5') and (models[1] is None)


def test_both_failing_are_refitted_separately(camera, tmp_path, monkeypatch):
    """ A platepar whose astrometry and photometry both fail: the astrometry is refitted first (its sections
        judged only on the astrometry, the candidate keeps the photometry of the platepar), then the
        photometry of the new astrometry is refitted on its own and confirmed. """

    from RMS.Astrometry.AutoCalibration import autoPlateparPath

    config, output_dir, state, process = camera
    config.auto_calibration_fit_vignetting = True
    config.use_flat = False
    _refitVignettingStandIn(monkeypatch, [])
    path = _writePlatepar(str(tmp_path/'moved.cal'), 0.2, vignetting_coeff=BAD_VIGNETTING)

    # The astrometry far worse than the candidate's: on trial with the photometry of the platepar
    result = process('file1', path)
    assert result['action'] == 'installed the platepar on trial'
    assert state['fit_kwargs']['judge_photometry'] is False
    trial = ac._platepar(autoPlateparPath(output_dir, config), False)
    assert trial.vignetting_coeff == pytest.approx(BAD_VIGNETTING)

    # The trial is kept on its astrometry, although its photometry fails
    assert process('file2', path)['action'] == 'the platepar on trial is tested'
    result = process('file3', path)
    assert result['action'] == 'kept the platepar on trial'
    assert result['trial']['photometry_ok'] is False

    # Then only the photometry of the new astrometry is refitted, and confirmed
    assert process('file4', path)['action'] == 'refitted photometry waits for the confirmation'
    process('file5', path)
    assert process('file6', path)['action'] == 'installed the confirmed photometry'
    assert state['fits'] == 1
    installed = ac._platepar(autoPlateparPath(output_dir, config), False)
    assert installed.vignetting_coeff == pytest.approx(GOOD_VIGNETTING)
    _assertSameAstrometry(trial, installed)


def test_old_state_file_is_read(camera, tmp_path):
    """ The state of an older version (files without the number of their chunks, a pending candidate without
        its kind, keys missing) is read: the candidate is confirmed as a candidate of the astrometry. """

    from RMS.Astrometry.AutoCalibration import autoPlateparPath

    config, output_dir, state, process = camera
    bad = _writePlatepar(str(tmp_path/'bad.cal'), 0.75)
    pending = _writePlatepar(os.path.join(output_dir, 'auto_pending_' + config.platepar_name), 0.95)
    old_dir = str(tmp_path/'old')
    os.makedirs(old_dir)
    old = {'files': [{'results_dir': old_dir, 'start_jd': state['jd'] - 15/1440.0,
                      'end_jd': state['jd'] - 5/1440.0, 'clear': []}],
           'star_counts': [150]*20, 'last_attempt_jd': state['jd'] - 20/1440.0,
           'pending': {'path': pending, 'fitted_jd': state['jd'] - 10/1440.0, 'reason': 'old'},
           'trial': None, 'installs': []}
    with open(ac.statePath(output_dir), 'w') as f:
        json.dump(old, f)

    result = process('file1', bad)
    assert result['pending']['kind'] == 'astrometry'
    assert result['action'] == 'installed the confirmed candidate'
    assert os.path.isfile(autoPlateparPath(output_dir, config))
    assert ac.readState(output_dir)['history'] == []


def test_photometry_refit_keeps_the_astrometry_exactly(monkeypatch):
    """ The refit of the photometry alone fits the vignetting (if it is refitted for the camera) and the
        photometric offset, and keeps every other parameter of the platepar bit for bit; without the
        vignetting refit only the offset is fitted. """

    chunks = _vignettedChunks(monkeypatch, 0.0008)
    config = cr.Config()
    config.min_matched_stars = 3
    config.auto_calibration_fit_vignetting = True
    config.use_flat = False
    platepar = _platepar()
    platepar.vignetting_coeff = 0.0
    platepar.mag_lev = 5.0
    before = copy.deepcopy(platepar)

    refitted, info = ac.refitPhotometry(platepar, chunks, None, config)
    assert info['vignetting']['kept']
    assert refitted.vignetting_coeff == pytest.approx(0.0008, rel=0.1)
    assert refitted.mag_lev == pytest.approx(10.0, abs=0.05)
    _assertSameAstrometry(before, refitted)
    assert platepar.jsonStr() == before.jsonStr()

    # Without the vignetting refit (the default, or a flat) only the offset
    config.auto_calibration_fit_vignetting = False
    refitted, info = ac.refitPhotometry(platepar, chunks, None, config)
    assert 'vignetting' not in info
    assert refitted.vignetting_coeff == 0.0
    _assertSameAstrometry(before, refitted)


def test_photometry_refit_takes_a_sample_of_many_chunks(monkeypatch):
    """ A window of short chunks has hundreds of them. The photometric offset is refitted on a sample spread over
        the whole window, so the refit doesn't hold up the next files, and it is as good as with all of them. """

    # Many chunks whose photometric offset changes slowly over the window by 0.2 mag, around 10.0
    n_chunks = 300
    chunks = _vignettedChunks(monkeypatch, 0.0008, n_chunks=n_chunks, n_stars=60)
    for i, (_, _, stars) in enumerate(chunks):
        stars[:, ac.STAR_INTENSITY] *= 10**(0.4*0.2*(i/(n_chunks - 1.0) - 0.5))

    # The chunks which are recalibrated are recorded
    recalibrated = []
    monkeypatch.setattr(ac, 'recalibrateChunk', lambda pp, name, stars, cat, config, ff, jd=None:
                        recalibrated.append(name) or (pp, True))

    # Only the offset is refitted
    config = cr.Config()
    config.min_matched_stars = 3
    config.auto_calibration_fit_vignetting = False
    platepar = _platepar()
    platepar.vignetting_coeff = 0.0008
    platepar.mag_lev = 5.0
    refitted, _ = ac.refitPhotometry(platepar, chunks, None, config)

    # The offset of the middle of the window, from a few chunks which include its first and its last one
    assert refitted.mag_lev == pytest.approx(10.0, abs=0.03)
    assert len(recalibrated) <= 2*ac.MAX_HELD_OUT
    assert {chunks[0][0], chunks[-1][0]} <= set(recalibrated)


def test_sky_is_photometric():
    """ A sky is not photometric if the zero points of the chunks scatter, if they are much fainter than the
        platepar's, or if few chunks are clear; the measured values are given with the limits which
        decided. """

    platepar = _platepar()
    platepar.mag_lev = 10.0
    clear = _score([0.95]*8)
    sky = ac.judgeSky(clear, platepar, clear_share=0.9)
    assert sky['photometric'] and (sky['limits_exceeded'] == []) and (sky['reason'] == '')
    assert (sky['zero_point_scatter'], sky['zero_point_offset'], sky['clear_fraction']) == (0.0, 0.0, 0.9)
    assert sky['limits'] == {'zero_point_scatter': 0.1, 'zero_point_offset': 0.25, 'clear_fraction': 0.5}

    # The zero points scatter by 0.2 mag, their median is 0.2 mag fainter (within the limit)
    scattered = _score([0.95]*8)
    scattered.mag_lev = np.array([10.0, 9.6]*5)
    sky = ac.judgeSky(scattered, platepar)
    assert (sky['limits_exceeded'] == ['zero_point_scatter']) and ('scatters' in sky['reason'])
    assert sky['zero_point_scatter'] == pytest.approx(0.2)
    assert sky['zero_point_offset'] == pytest.approx(0.2)
    assert sky['clear_fraction'] is None

    faint = _score([0.95]*8)
    faint.mag_lev = np.full(10, 9.6)
    sky = ac.judgeSky(faint, platepar)
    assert (sky['limits_exceeded'] == ['zero_point_offset']) and ('fainter' in sky['reason'])
    assert sky['zero_point_offset'] == pytest.approx(0.4)

    # Few clear chunks
    sky = ac.judgeSky(clear, platepar, clear_share=0.3)
    assert (sky['limits_exceeded'] == ['clear_fraction']) and ('clear' in sky['reason'])

    # Each limit of the config moves the decision
    config = cr.Config()
    config.auto_calibration_haze_zero_point_scatter = 0.3
    config.auto_calibration_haze_zero_point_offset = 0.5
    config.auto_calibration_haze_min_clear_fraction = 0.2
    for score, clear_share in ((scattered, None), (faint, None), (clear, 0.3)):
        assert not ac.judgeSky(score, platepar, clear_share=clear_share)['photometric']
        assert ac.judgeSky(score, platepar, config=config, clear_share=clear_share)['photometric']


def _parseCalibration(text):
    """ A default config with the given options of the [Calibration] section parsed. """

    from configparser import RawConfigParser

    config = cr.Config()
    parser = RawConfigParser()
    parser.read_string("[Calibration]\n" + text)
    cr.parseCalibration(config, parser)

    return config


def test_haze_limits_are_options_of_the_config(caplog):
    """ The haze limits are options of the config, whose defaults (also those of the default config file) are
        the module's; a value which would take every sky as hazy, or none, keeps the default. """

    import logging

    # The defaults are the module's
    defaults = {'zero_point_scatter': ac.HAZE_ZERO_POINT_SCATTER,
                'zero_point_offset': ac.HAZE_ZERO_POINT_OFFSET,
                'clear_fraction': ac.HAZE_MIN_CLEAR_FRACTION}
    assert ac.hazeLimits(None) == defaults
    assert ac.hazeLimits(cr.Config()) == defaults
    assert ac.hazeLimits(cr.parse(REPO_CONFIG)) == defaults

    # Values set in the config file
    config = _parseCalibration("auto_calibration_haze_zero_point_scatter: 0.2\n"
                               "auto_calibration_haze_zero_point_offset: 0.4\n"
                               "auto_calibration_haze_min_clear_fraction: 0.3\n")
    assert ac.hazeLimits(config) == {'zero_point_scatter': 0.2, 'zero_point_offset': 0.4,
                                     'clear_fraction': 0.3}

    # Values out of their range keep the defaults, with a warning each
    with caplog.at_level(logging.WARNING, logger=cr.log.name):
        config = _parseCalibration("auto_calibration_haze_zero_point_scatter: 0\n"
                                   "auto_calibration_haze_zero_point_offset: -0.1\n"
                                   "auto_calibration_haze_min_clear_fraction: 1.5\n")
    assert ac.hazeLimits(config) == defaults
    assert caplog.text.count('auto_calibration_haze_') == 3


@pytest.mark.parametrize('scatter_limit, refitted', [(None, False), (0.3, True)])
def test_haze_limit_of_the_config_decides_and_is_recorded(camera, tmp_path, monkeypatch, scatter_limit,
                                                          refitted):
    """ The zero points of the chunks scatter by 0.2 mag: with the default limit the sky is hazy and the
        photometry which fails isn't refitted, with a limit of 0.3 mag in the config it is refitted (and fails
        again, the vignetting isn't refitted for the camera). The measured values and the limits which decided
        are saved with the verdict of the file. """

    config, output_dir, state, process = camera
    state['haze'] = True
    if scatter_limit is not None:
        config.auto_calibration_haze_zero_point_scatter = scatter_limit
    refits = []
    real_refit = ac.refitPhotometry
    monkeypatch.setattr(ac, 'refitPhotometry',
                        lambda *args, **kwargs: refits.append(1) or real_refit(*args, **kwargs))
    path = _writePlatepar(str(tmp_path/'hazy.cal'), 0.95, vignetting_coeff=BAD_VIGNETTING)

    # The decision follows the limit
    result = process('file1', path)
    assert bool(refits) is refitted
    reason = 'the refitted photometry fails too' if refitted else 'the sky is not photometric'
    assert result['action'].startswith('photometry not reliable: ' + reason)

    # The measured sky next to the verdict, and with the record of the photometry it decided
    sky = result['current']['sky']
    assert sky['zero_point_scatter'] == pytest.approx(0.2)
    assert sky['zero_point_offset'] == pytest.approx(0.2)
    assert sky['clear_fraction'] == 1.0
    assert sky['limits_exceeded'] == ([] if refitted else ['zero_point_scatter'])
    assert sky['limits']['zero_point_scatter'] == (scatter_limit or ac.HAZE_ZERO_POINT_SCATTER)
    assert result['photometry']['sky'] == sky

    # The same in the saved result of the file
    with open(os.path.join(str(tmp_path/'file1'), ac.FILE_RESULT_NAME)) as f:
        saved = json.load(f)
    assert saved['current']['sky'] == sky
    assert saved['current']['photometry_ok'] is False


def test_night_name():
    """ The night of a time is the date of the local noon before it, at any longitude. """

    from RMS.Astrometry.Conversions import date2JD

    # West: 22:00 and 10:00 local time (UTC-5:24) are of the night which began on the 14th, 13:00 isn't
    assert ac.nightName(date2JD(2026, 11, 15, 3, 0, 0), -81.0) == '20261114'
    assert ac.nightName(date2JD(2026, 11, 15, 15, 0, 0), -81.0) == '20261114'
    assert ac.nightName(date2JD(2026, 11, 15, 18, 30, 0), -81.0) == '20261115'

    # East: 00:04 and 11:04 local time (UTC+1:04) are of the night which began on the 14th
    assert ac.nightName(date2JD(2026, 11, 14, 23, 0, 0), 16.0) == '20261114'
    assert ac.nightName(date2JD(2026, 11, 15, 10, 0, 0), 16.0) == '20261114'


def test_sky_summary_of_a_night():
    """ The summary of the measured sky of a night: how many judgements found haze (of all and of those whose
        photometry failed), the median and the tail of every quantity next to its limit, and how many were
        beyond it. """

    def _sky(scatter, offset, clear, exceeded, photometry_ok):
        """ A measured sky with the given values. """
        return {'zero_point_scatter': scatter, 'zero_point_offset': offset, 'clear_fraction': clear,
                'limits_exceeded': exceeded, 'photometry_ok': photometry_ok}

    # Five judgements: one hazy by the clear fraction (its photometry good), one by the zero points (failing),
    #   and a failing photometry on a clear sky
    skies = [_sky(0.02, 0.05, 0.9, [], True), _sky(0.03, -0.02, 1.0, [], False),
             _sky(0.04, 0.10, 0.3, ['clear_fraction'], True), _sky(0.05, 0.08, 0.8, [], True),
             _sky(0.25, 0.45, 0.7, ['zero_point_scatter', 'zero_point_offset'], False)]

    # The line and its numbers
    summary, statistics = ac.skySummary(skies)
    assert summary == ("5 judged, 2 hazy (1 of the 2 with a failing photometry); "
                       "zero point scatter median 0.04, 90th percentile 0.17 mag (limit 0.10, beyond it 1); "
                       "zero point offset median +0.08, 90th percentile +0.31 mag (limit 0.25, beyond it 1); "
                       "clear fraction median 0.80, 10th percentile 0.46 (limit 0.50, beyond it 1)")
    assert (statistics['judged'], statistics['hazy'], statistics['photometry_failing'],
            statistics['hazy_photometry_failing']) == (5, 2, 2, 1)
    assert statistics['zero_point_scatter']['p90'] == pytest.approx(0.17)
    assert statistics['clear_fraction']['p10'] == pytest.approx(0.46)
    json.dumps(statistics)

    # Without values
    summary, statistics = ac.skySummary([_sky(None, None, None, [], True)])
    assert summary.startswith('1 judged, 0 hazy') and ('clear fraction not measured' in summary)


def test_sky_of_the_files_summarized_per_night(camera, tmp_path, caplog):
    """ The measured sky of every judged file is collected for its night; the first file of the next night
        logs the summary of the night before it and keeps it in the state. A file of an earlier night (e.g. a
        late one) isn't added to the night being collected. """

    import logging

    config, output_dir, state, process = camera
    path = _writePlatepar(str(tmp_path/'good.cal'), 0.95)
    first_night = ac.nightName(state['jd'], config.longitude)
    next_night = ac.nightName(state['jd'] + 1.0, config.longitude)

    # Three files of a night, then the first of the next one
    for i in range(3):
        process('file{:d}'.format(i), path)
    with caplog.at_level(logging.INFO, logger='rmslogger'):
        state['jd'] += 1.0
        process('next', path)
    assert "sky of the night {:s}: 3 judged, 0 hazy".format(first_night) in caplog.text

    # The summary of the night kept in the state, the next night collected
    saved = ac.readState(output_dir)
    assert [night['night'] for night in saved['sky_nights']] == [first_night]
    assert saved['sky_nights'][0]['statistics']['judged'] == 3
    assert (saved['sky_night']['night'] == next_night) and (len(saved['sky_night']['skies']) == 1)
    assert saved['sky_night']['skies'][0]['zero_point_scatter'] == 0.0

    # A file of the night before isn't mixed in
    state['jd'] -= 1.0
    process('late', path)
    assert len(ac.readState(output_dir)['sky_night']['skies']) == 1


@pytest.mark.parametrize('judge_photometry', [True, False])
def test_sections_judged_on_the_astrometry_alone_when_asked(monkeypatch, judge_photometry):
    """ The sections of a candidate are fitted in the given model, and judged on their photometry too unless
        asked not to (the photometry of the platepar in use fails as well, e.g. haze): then a photometry which
        fails on the held-out chunks doesn't stop the new astrometry. """

    import RMS.Astrometry.AutoPlatepar as ap

    config = cr.parse(REPO_CONFIG)
    chunks = [('FF_XX0001_20251225_0100{:02d}_000_0000000.fits'.format(i), 2461000.5 + i/1440.0,
               _stars(np.linspace(10, 500, 60), np.linspace(10, 500, 60))) for i in range(8)]

    # The sections are fitted in the given model, their photometry fails on the held-out chunks (haze)
    models = []

    def _fit(dir_path, config, catalog_stars, ff_name=None, distortion_type=None, **kwargs):
        models.append(distortion_type)
        return _platepar(), list(range(80)), ff_name

    monkeypatch.setattr(ap, 'autoFitPlatepar', _fit)
    monkeypatch.setattr(ac, 'fitPhotometry', lambda *a, **k: {})
    monkeypatch.setattr(ac, 'scorePlatepar', lambda pp, *a, **k: _score([0.95]*8, mag_stddev=0.35))
    monkeypatch.setattr(ac, 'sectionDifference', lambda a, b, jd, fwhm: (0.0, 0.0))

    model = {'distortion_type': 'poly3+radial5', 'equal_aspect': True, 'asymmetry_corr': False,
             'decentering_corr': False, 'force_distortion_centre': False}
    candidate, info = ac.fitCandidate({c[0]: '.' for c in chunks}, chunks, chunks[:2], None, config,
                                      model=model, judge_photometry=judge_photometry)

    assert set(models) == {'poly3+radial5'}
    assert (candidate is not None) is (not judge_photometry)
