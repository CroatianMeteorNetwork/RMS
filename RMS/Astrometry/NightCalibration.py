""" Automatic calibration of a classic camera (StartCapture): a platepar during the night when there is none, and the
joint fit of the lens distortion on the whole night at its end.

During the night (NightCalibration, run by runNightCalibration in a low-priority process next to the capture): the
stars which the detection measures on every FF file are read from its backup files in the night directory. As soon
as there are enough clear chunks and the twilight is over, a platepar is fitted from scratch
(AutoCalibration.fitCandidate) and, if its astrometry is good on chunks it wasn't fitted on, installed at once. Its
photometry can still fail, because without a platepar the camera would have no calibration at all, and the photometry
is refitted later. After auto_calibration_check_min minutes the platepar is checked on
new stars (clear chunks taken after it was installed, not used in any fit), and a new one is fitted on all the
clear chunks so far, starting from the installed one (a joint fit of the night so far, see
JointDistortionFit). The two are scored on the same new chunks and the better one is installed. If the installed
platepar is then good, the fitting of the night is done; otherwise, or if no platepar could be fitted, the next
attempt comes auto_calibration_retry_min minutes later with more stars, up to auto_calibration_max_fits attempts a
night. The installed platepar is replaced only by a better one, so it never gets worse during the night.

At the end of the night (endOfNightCalibration, called by Reprocess.processNight before the night is reduced):
the platepar installed during the night (or a platepar fitted from scratch on the night's stars, if none was,
or an existing platepar whose astrometry fails on the night's stars) is refitted with the joint fit on all
clear chunks of the night, every few chunks held out. It is installed only if it meets the quality control of
the joint fit; the replaced platepar is kept. The night is then reduced with the installed platepar as usual.

Every few days, after the night was processed and queued for the upload (periodicRefit, called by StartCapture), the
lens distortion is refitted on the recent nights, and the refit is installed if it is clearly better.

On a small computer a joint fit takes up to hours, so the fits have a time limit and aren't started shortly before the
next recording (REFIT_MIN_FREE_HOURS), and a platepar whose astrometry keeps failing isn't fitted every night
(END_RETRY_DAYS).

The astrometry and the photometry of a platepar are judged separately (AutoCalibration.judgeScoreSplit). The
joint fit refits the astrometry and keeps the photometry of its start. A platepar whose photometry alone fails
(e.g. on a night with haze) is never refitted with it: only its photometry is refitted, or, on a sky with haze
or clouds, the photometry of the night is recorded as unreliable (AutoCalibration.refitFailingPhotometry); a
photometry which fails together with the astrometry is refitted the same way after the astrometry. At the end
of the night the platepar installed during the night is judged on the night's stars as well: a photometry of
it which fails there (e.g. haze later in the night) is handled the same way after its joint fit.

The sky of every judgement is measured against the haze limits of the config (AutoCalibration.judgeSky) and
recorded with it. At the end of the night the measured values are summarized in one line (summarizeNightSky),
in the log, the state of the night and the report of its joint fit, so the limits can be tuned per camera.
"""

from __future__ import print_function, division, absolute_import

import datetime
import errno
import json
import multiprocessing
import os
import shutil
import tempfile
import time

import numpy as np

from RMS.Astrometry import AutoCalibration as ac
from RMS.Logger import getLogger, getLoggingQueue, initChildProcess
from RMS.Misc import AtomicFlag, exitIfParentGone, setParentDeathSignal, startParentWatch


log = getLogger("rmslogger")


# Name of the state of the calibration of a night, in the night directory
STATE_NAME = 'auto_calibration_night.json'

# Directory of the star lists of the fits, in the night directory
WORK_DIR = 'auto_calibration'

# Name of the report of the joint fit of the night, in the night directory
JOINT_REPORT_NAME = 'auto_calibration_joint_report.txt'

# Seconds between the reads of the new stars during the night
POLL_SECONDS = 60

# At most this many clear chunks in the joint fit of the night so far (during the night), and in the joint fit of
#   the whole night (at its end), and at most this many held out, spread evenly in time; this bounds the time of the
#   fits on a Raspberry Pi
NIGHT_REFIT_MAX_CHUNKS = 60
END_MAX_CHUNKS = 150

# At the end of the night every N-th clear chunk is held out of the joint fit, which needs this many hours of clear
#   chunks, spread over this share of the night (from its first to its last chunk)
END_HOLDOUT_CHUNKS = 4
END_MIN_HOURS = 2.0
END_MIN_SPAN_SHARE = 0.5

# The joint fit at the end of the night is given up after this many hours, as the rest of the processing of the night
#   waits for it. An existing platepar whose astrometry keeps failing is fitted again only after this many days
END_MAX_FIT_HOURS = 1.0
END_RETRY_DAYS = 7

# A joint fit which wasn't done in time is made with half of the chunks the next time, down to this share of them. A
#   slow computer would else give up every fit at the same point
MIN_FIT_SHARE = 0.25

# The first fit waits until the number of stars per chunk stops growing (the end of the twilight, or clouds
#   clearing): the median of the last STABLE_MINUTES must not exceed that of the STABLE_MINUTES before by more than
#   STABLE_GROWTH. A fit while the sky is still darkening has few stars and wastes one of the attempts of the night
STABLE_MINUTES = 5.0
STABLE_GROWTH = 1.1

# Number of fits of the distortion in a joint fit, and the largest number if the mapping still changes after them. A
#   platepar which is a few pixels off in the corners needs 4 to 6 fits, a better one converges in the first three
JOINT_ITERATIONS = 3
JOINT_MAX_ITERATIONS = 8

# Minimum SNR of the stars of a joint fit, for the CALSTARS files with the S/N against the sky (version 2). The S/N
#   of the older files is not used (JOINT_SNR_MIN_V1 = 0): it is on another scale, and the clear chunks and the
#   matching select their stars
JOINT_SNR_MIN = 15.0
JOINT_SNR_MIN_V1 = 0



def installPath(config):
    """ Path of the platepar of a classic camera, which the processing reads (Reprocess.getPlatepar).

    Arguments:
        config: [Config] Configuration.

    Return:
        [str] Path of the platepar.
    """

    return os.path.join(config.config_file_path, config.platepar_name)


def installPlatepar(platepar, path, reason, dry_run=False):
    """ Install a platepar: written atomically to its path, keeping the previous one with the time it was replaced
        in its name (replaced_<UTC time>_<name>). In a dry run it is only saved as a candidate next to it
        (candidate_<name>).

    Arguments:
        platepar: [Platepar] The platepar.
        path: [str] Path of the installed platepar.
        reason: [str] Why it is installed (logged).

    Keyword arguments:
        dry_run: [bool] Only save the platepar as a candidate. False by default.

    Return:
        [str] Path of the written platepar.
    """

    dir_path, name = os.path.split(path)

    # In a dry run only a candidate, which nothing uses
    if dry_run:
        path = os.path.join(dir_path, 'candidate_' + name)

    # The replaced platepar is kept, copied so the installed path never goes missing
    elif os.path.isfile(path):
        stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d_%H%M%S')
        shutil.copy2(path, os.path.join(dir_path, 'replaced_{:s}_{:s}'.format(stamp, name)))

    ac.writePlatepar(platepar, path)
    log.info("Automatic calibration: {:s} platepar saved to {:s} ({:s})".format(
        'candidate' if dry_run else 'new', path, reason))

    return path


def readState(night_dir):
    """ The state of the calibration of a night.

    Arguments:
        night_dir: [str] Night directory.

    Return:
        [dict] The state, a new one if there is none or it can't be read.
    """

    state = {'attempts': 0, 'next_attempt_jd': None, 'installed': None, 'installed_jd': None,
             'check_from_jd': None, 'done': False, 'history': []}

    path = os.path.join(night_dir, STATE_NAME)
    if os.path.isfile(path):
        try:
            with open(path) as f:
                state.update(json.load(f))
        except Exception as e:
            log.warning("The state of the automatic calibration of the night can't be read ({:s}), starting "
                        "over".format(repr(e)))

    return state


def writeState(night_dir, state):
    """ Write the state of the calibration of a night atomically.

    Arguments:
        night_dir: [str] Night directory.
        state: [dict] The state.
    """

    path = os.path.join(night_dir, STATE_NAME)
    with open(path + '.tmp', 'w') as f:
        json.dump(state, f, indent=4, sort_keys=True, default=ac._jsonDefault)
    os.replace(path + '.tmp', path)


def chunksFps(chunks, config, ff_frames=256):
    """ The frame rate the middle times of chunks were computed with (e.g. the one of the header of their CALSTARS
        file, see AutoCalibration.readChunks), from the time of their names and their middle times.

    Arguments:
        chunks: [list] Chunks as (name, jd, stars).
        config: [Config] Configuration.

    Keyword arguments:
        ff_frames: [int] Number of frames of a chunk. 256 by default.

    Return:
        [float] The frame rate, config.fps if it can't be told or is the config's within 1e-4 of it.
    """

    from RMS.Astrometry.Conversions import datetime2JD
    from RMS.Formats.FFfile import filenameToDatetime

    # Half a chunk is the time from the start in the name to the middle
    rates = []
    for chunk in chunks:
        try:
            half = (chunk[1] - datetime2JD(filenameToDatetime(chunk[0])))*86400.0
        except Exception:
            continue
        if half > 0:
            rates.append(ff_frames/2.0/half)

    if not rates:
        return config.fps

    fps = float(np.median(rates))
    if abs(fps - config.fps) <= 1e-4*config.fps:
        return config.fps

    return fps


def writeChunks(chunks, dir_path, config, ff_frames=256):
    """ Write chunks to the only CALSTARS file of a directory (which the plate solver and the joint fit read), with
        the frame rate of their times in its header (see chunksFps), so they are read back at the same times.

    Arguments:
        chunks: [list] Chunks as (name, jd, stars).
        dir_path: [str] Directory, emptied of other CALSTARS files.
        config: [Config] Configuration.

    Keyword arguments:
        ff_frames: [int] Number of frames of a chunk. 256 by default.
    """

    from RMS.Formats import CALSTARS

    # The directory has only this CALSTARS file
    if not os.path.isdir(dir_path):
        os.makedirs(dir_path)

    for name in os.listdir(dir_path):
        if name.startswith('CALSTARS'):
            os.remove(os.path.join(dir_path, name))

    # The chunks in time order
    star_list = [[name, [tuple(row) for row in stars]] for name, _, stars in sorted(chunks, key=lambda c: c[1])]
    CALSTARS.writeCALSTARS(star_list, dir_path, 'CALSTARS_{:s}_auto.txt'.format(config.stationID),
                           config.stationID, config.height, config.width, chunk_frames=ff_frames,
                           fps=chunksFps(chunks, config, ff_frames=ff_frames))


def skyStable(chunks, now_jd):
    """ Whether the number of stars per chunk has stopped growing (see STABLE_MINUTES, STABLE_GROWTH).

    Arguments:
        chunks: [list] Chunks as (name, jd, stars), sorted in time.
        now_jd: [float] Julian date of now.

    Return:
        [bool] True if the last STABLE_MINUTES have no more stars than the STABLE_MINUTES before, within the
            growth (False without chunks in both).
    """

    step = STABLE_MINUTES/1440.0
    recent = [len(stars) for _, jd, stars in chunks if jd > now_jd - step]
    before = [len(stars) for _, jd, stars in chunks if now_jd - 2*step < jd <= now_jd - step]
    if (not recent) or (not before):
        return False

    return np.median(recent) <= STABLE_GROWTH*max(np.median(before), 1)


def _mask(config, night_dir, default_as_backup=True):
    """ The mask of the camera.

    Arguments:
        config: [Config] Configuration.
        night_dir: [str] Night directory, where the mask is looked for first (then in the config directory).

    Keyword arguments:
        default_as_backup: [bool] Whether the mask of the config directory is used if the night has none. True by
            default.

    Return:
        [MaskStructure] The mask, None without one.
    """

    # A mask which can't be loaded is no mask
    try:
        from RMS.Routines.MaskImage import getMaskFile
        return getMaskFile(night_dir, config, default_as_backup=default_as_backup)

    except Exception as e:
        log.warning("Automatic calibration: the mask can't be loaded ({:s})".format(repr(e)))
        return None


class FitLimit(object):
    """ A limit on the time of a joint fit, to be given to it as its stop_check (see
        JointDistortionFit.jointDistortionFit). """

    def __init__(self, hours, stopped=None):
        """ Start the time of the fit.

        Arguments:
            hours: [float] The fit is given up this many hours from now.

        Keyword arguments:
            stopped: [function] Tells whether the fit has to be given up at once (e.g. as Ctrl+C was pressed). None by
                default.
        """

        self.hours = hours
        self.t_end = time.monotonic() + 3600.0*hours
        self._stopped = stopped

        # Whether the fit was given up as it took too long
        self.expired = False


    def stopped(self):
        """ Whether the fit has to be given up as the program is stopping. """

        return (self._stopped is not None) and bool(self._stopped())


    def __call__(self):
        """ Raise an error when the fit has to be given up. """

        if self.stopped():
            raise RuntimeError("the program is stopping")
        if time.monotonic() >= self.t_end:
            self.expired = True
            raise RuntimeError("it isn't done after {:.1f} h".format(self.hours))



def _quietJointFit(dir_paths, platepar, config, **kwargs):
    """ The joint fit of the distortion (JointDistortionFit.jointDistortionFit) on the given directories, its
        errors logged and returned as None.

    Arguments:
        dir_paths: [list] Directories with CALSTARS files.
        platepar: [Platepar] Starting platepar.
        config: [Config] Configuration.

    Keyword arguments:
        The keyword arguments of jointDistortionFit (the minimum SNR is JOINT_SNR_MIN, and JOINT_SNR_MIN_V1 for
            the older CALSTARS files).

    Return:
        (platepar, report): [tuple] The fitted platepar and the report, (None, None) if the fit failed.
    """

    from RMS.Astrometry.JointDistortionFit import jointDistortionFit

    # The fit record of the fitted platepar names the night calibration
    kwargs.setdefault('fit_by', 'NightCalibration')

    # More fits than asked for if they are needed to converge
    kwargs.setdefault('max_iter', JOINT_MAX_ITERATIONS)

    try:
        return jointDistortionFit(dir_paths, platepar, config, snr_min=JOINT_SNR_MIN, snr_min_v1=JOINT_SNR_MIN_V1,
            **kwargs)

    except Exception as e:
        log.warning("Automatic calibration: the joint fit failed: {:s}".format(repr(e)))
        return None, None



class NightCalibration(object):
    """ The calibration of a classic camera without a platepar during the night (see the module docstring).

    Arguments:
        config: [Config] Configuration.
        night_dir: [str] Night directory (the state and the star lists of the fits are kept there).

    Keyword arguments:
        platepar_path: [str] Path of the installed platepar. installPath(config) by default.
        mask: [MaskStructure] Mask of the camera. None by default, in which case it is loaded (see _mask).
        dry_run: [bool] Only save the fitted platepars as candidates. config.auto_calibration_dry_run by default.
    """

    def __init__(self, config, night_dir, platepar_path=None, mask=None, dry_run=None):

        self.config = config
        self.night_dir = night_dir
        self.platepar_path = platepar_path if platepar_path is not None else installPath(config)
        self.mask = mask if mask is not None else _mask(config, night_dir)
        self.mask_img = getattr(self.mask, 'img', None)
        self.dry_run = config.auto_calibration_dry_run if dry_run is None else dry_run
        self.work_dir = os.path.join(night_dir, WORK_DIR)
        self.state = readState(night_dir)


    def _installed(self):
        """ The platepar installed during this night.

        Return:
            [Platepar] The platepar, None if there is none.
        """

        path = self.state.get('installed')
        if path is None:
            return None

        return ac._platepar(path, self.config.use_flat)


    def _othersPlatepar(self):
        """ Whether the camera got a platepar from someone else (e.g. the operator) since the calibration started or
            installed its last one. It is never replaced during the night.

        Return:
            [bool] True if there is a platepar which this calibration didn't install.
        """

        return os.path.isfile(self.platepar_path) and (_mtime(self.platepar_path) != self.state.get('installed_mtime'))


    def _install(self, platepar, reason, jd):
        """ Install a platepar, unless the camera got one from someone else during the fit.

        Arguments:
            platepar: [Platepar] The platepar.
            reason: [str] Why it is installed (logged).
            jd: [float] Julian date of the last chunk.

        Return:
            [bool] True if it was installed.
        """

        if self._othersPlatepar():
            return False

        self.state['installed'] = installPlatepar(platepar, self.platepar_path, reason, dry_run=self.dry_run)
        self.state['installed_mtime'] = _mtime(self.platepar_path)
        self.state['installed_jd'] = jd

        return True


    def _keepOthersPlatepar(self, jd):
        """ End the calibration of the night, as the camera got a platepar from someone else.

        Arguments:
            jd: [float] Julian date of the last chunk.

        Return:
            [str] What was done.
        """

        self.state['done'] = True

        return self._record(jd, 'the camera got a platepar in the meantime, it is kept')


    def _record(self, jd, action, **details):
        """ Record an action of the calibration in the state (saved) and the log.

        Arguments:
            jd: [float] Julian date of the action (of the last chunk).
            action: [str] What was done.

        Keyword arguments:
            Details saved with the action (e.g. the score).

        Return:
            [str] The action.
        """

        entry = dict(jd=jd, action=action, **details)
        self.state['history'].append(entry)
        writeState(self.night_dir, self.state)
        log.info("Automatic calibration of the night: {:s}".format(action))

        return action


    def update(self, chunks, ff_frames=256):
        """ Take the next step of the calibration with the chunks of the night so far.

        Arguments:
            chunks: [list] All chunks of the night so far as (name, jd, stars), the stars as CALSTARS rows.

        Keyword arguments:
            ff_frames: [int] Number of frames of a chunk. 256 by default.

        Return:
            [str] What was done, None if nothing.
        """

        config, state = self.config, self.state
        if state['done'] or (not chunks):
            return None

        chunks = sorted(chunks, key=lambda chunk: chunk[1])
        now_jd = chunks[-1][1]
        if self._othersPlatepar():
            return self._keepOthersPlatepar(now_jd)

        # After the last fit of the night nothing more is fitted, but a platepar installed by it is still checked
        #   on new stars
        current = self._installed()
        no_more_fits = state['attempts'] >= config.auto_calibration_max_fits
        if no_more_fits and ((current is None) or (state['check_from_jd'] != state['installed_jd'])):
            state['done'] = True
            return self._record(now_jd, 'no more attempts tonight ({:d})'.format(state['attempts']))

        # Nothing until the time of the next attempt
        if (state['next_attempt_jd'] is not None) and (now_jd < state['next_attempt_jd'] - 1.0/86400):
            return None

        clear = ac.clearChunks(chunks, int(config.width), int(config.height), mask=self.mask_img)
        self._chunks = chunks

        if current is None:
            return self._firstFit(clear, now_jd, ff_frames)

        return self._checkAndRefit(current, clear, now_jd, ff_frames, refit=(not no_more_fits))


    def _firstFit(self, clear, now_jd, ff_frames):
        """ Fit the first platepar of the night from scratch on the clear chunks so far, install it if it is good on
            held-out chunks.

        Arguments:
            clear: [list] Clear chunks so far.
            now_jd: [float] Julian date of the last chunk.
            ff_frames: [int] Number of frames of a chunk.

        Return:
            [str] What was done, None if nothing.
        """

        config, state = self.config, self.state

        # Enough clear sky to fit and judge, with no more stars coming as the sky darkens
        if (len(clear) < ac.MIN_CLEAR_CHUNKS) or (not skyStable(self._chunks, now_jd)):
            return None

        # Every other clear chunk can be held out, the platepar is fitted on sections of the others
        held_out = ac.spreadChunks(clear[1::2], ac.MAX_HELD_OUT)
        held_names = set(name for name, _, _ in held_out)
        pool = [chunk for chunk in clear if chunk[0] not in held_names]

        all_dir = os.path.join(self.work_dir, 'all')
        writeChunks(clear, all_dir, config, ff_frames=ff_frames)
        catalog_stars = ac._loadCatalog(config, now_jd)

        state['attempts'] += 1
        candidate, info = ac.fitCandidate({name: all_dir for name, _, _ in clear}, pool, held_out, catalog_stars,
                                          config, mask=self.mask, use_flat=config.use_flat,
                                          fit_vignetting=(not config.use_flat), ff_frames=ff_frames,
                                          judge_photometry=False, first_fit=True, fit_by='NightCalibration')

        # Only the astrometry has to be good. The camera has no calibration at all so far, and a photometry which
        #   fails (e.g. because of haze, or if one side of the image is darker) is refitted by the next attempts
        score, verdict = None, None
        if candidate is not None:
            score = ac.scorePlatepar(candidate, held_out, catalog_stars, config, ff_frames=ff_frames,
                                     mask=self.mask_img)
            verdict = ac.judgeScoreSplit(score)
            ok, reasons = verdict['astrometry_ok'], verdict['astrometry_reasons']
        else:
            ok, reasons = False, [info.get('reason', 'no candidate')]

        # A platepar which fails waits for more stars
        if not ok:
            state['next_attempt_jd'] = now_jd + config.auto_calibration_retry_min/1440.0
            return self._record(now_jd, 'first fit {:d} failed: {:s}'.format(state['attempts'], '; '.join(reasons)),
                                fit=info)

        # Installed at once, and checked on new stars later. The fit takes minutes, a platepar which was installed
        #   during it is kept
        if not self._install(candidate, 'first platepar of the night', now_jd):
            return self._keepOthersPlatepar(now_jd)
        state['check_from_jd'] = now_jd
        state['next_attempt_jd'] = now_jd + config.auto_calibration_check_min/1440.0

        action = 'installed the first platepar (fit {:d})'.format(state['attempts'])
        if not verdict['photometry_ok']:
            action += ', its photometry is not reliable yet ({:s})'.format('; '.join(verdict['photometry_reasons']))

        return self._record(now_jd, action, score=score.toDict(), verdict=verdict)


    def _checkAndRefit(self, current, clear, now_jd, ff_frames, refit=True):
        """ Check the installed platepar on new stars, fit a new one on all clear chunks so far starting from
            it, and install the better of the two. A platepar whose photometry alone fails on the new stars
            keeps its astrometry: no new platepar is fitted, only its photometry is refitted (see
            AutoCalibration.refitFailingPhotometry), as is a photometry which fails after the new fit.

        Arguments:
            current: [Platepar] The installed platepar.
            clear: [list] Clear chunks so far.
            now_jd: [float] Julian date of the last chunk.
            ff_frames: [int] Number of frames of a chunk.

        Keyword arguments:
            refit: [bool] Also fit a new platepar (an attempt of the night). False only checks the installed one
                (after the last attempt), which ends the night's calibration. True by default.

        Return:
            [str] What was done, None if nothing.
        """

        config, state = self.config, self.state

        # The new stars: clear chunks taken after the installed platepar was last checked or installed
        new = [chunk for chunk in clear if chunk[1] > state['check_from_jd']]
        if len(new) < ac.MIN_CLEAR_CHUNKS:
            return None
        check = ac.spreadChunks(new, ac.MAX_HELD_OUT)
        check_names = set(name for name, _, _ in check)
        fit_chunks = [chunk for chunk in clear if chunk[0] not in check_names]

        catalog_stars = ac._loadCatalog(config, now_jd)

        # The installed platepar on the new stars, its astrometry and photometry judged separately
        current_score = ac.scorePlatepar(current, check, catalog_stars, config, ff_frames=ff_frames,
                                         mask=self.mask_img)
        verdict = ac.judgeScoreSplit(current_score)
        photometry_only = verdict['astrometry_ok'] and (not verdict['photometry_ok'])

        # A new platepar from all clear chunks so far except the new ones it is checked on, starting from the
        #   installed one (an attempt of the night). Not if the photometry alone fails: the joint fit refits
        #   the distortion, which the photometry has nothing to do with
        candidate = None
        if refit:
            state['attempts'] += 1
        if refit and (not photometry_only):
            fit_dir = os.path.join(self.work_dir, 'fit')
            writeChunks(fit_chunks, fit_dir, config, ff_frames=ff_frames)
            candidate, _ = _quietJointFit([fit_dir], current, config, n_iter=JOINT_ITERATIONS, chunk_step=1,
                                          max_chunks=NIGHT_REFIT_MAX_CHUNKS, nproc=1, qc=False)

            # The vignetting of the refit is refitted on the same chunks if asked for (it stays independent of
            #   the new chunks the refit is compared on)
            if (candidate is not None) and ac.vignettingRefitEnabled(config):
                candidate, info = ac.refitVignetting(candidate, fit_chunks, catalog_stars, config,
                                                     ff_frames=ff_frames, mask=self.mask_img)
                log.info("Automatic calibration of the night: {:s} the refitted vignetting ({:s})".format(
                    'kept' if info['kept'] else 'did not keep', info['reason']))

        # Both scored on the same new chunks, the better one is installed
        best, best_score, action = current, current_score, 'kept the installed platepar'
        if candidate is not None:
            candidate_score = ac.scorePlatepar(candidate, check, catalog_stars, config, ff_frames=ff_frames,
                                               mask=self.mask_img)
            better, reason = ac.candidateIsBetter(candidate_score, current_score)
            if better:
                if not self._install(candidate, 'refit: ' + reason, now_jd):
                    return self._keepOthersPlatepar(now_jd)
                best, best_score, action = candidate, candidate_score, 'installed the refit ({:s})'.format(reason)
            else:
                action += ' (refit: {:s})'.format(reason)
        elif refit and photometry_only:
            action += ' (only its photometry fails, no refit of the astrometry)'
        elif refit:
            action += ' (the refit failed)'
        else:
            action = 'checked the platepar of the last attempt'

        # The sky of the new stars measured against the haze limits, with the photometry of the platepar which
        #   is judged on it and whether that photometry is good, recorded with the judgement for the tuning of
        #   the limits of the camera
        best_verdict = ac.judgeScoreSplit(best_score)
        new_chunks = sum(1 for chunk in self._chunks if chunk[1] > state['check_from_jd'])
        clear_share = len(new)/max(1, new_chunks)
        sky = dict(ac.judgeSky(best_score, best, config=config, clear_share=clear_share),
                   photometry_ok=best_verdict['photometry_ok'])

        # A photometry which fails while the astrometry is good (of the installed platepar, also one just
        #   refitted) is refitted separately on the same chunks, its astrometry unchanged; on a sky with haze
        #   or clouds it is recorded as unreliable
        photometry = None
        if refit and best_verdict['astrometry_ok'] and (not best_verdict['photometry_ok']):
            refitted, photometry = ac.refitFailingPhotometry(best, best_score, fit_chunks, check,
                                                             catalog_stars, config, clear_share=clear_share,
                                                             ff_frames=ff_frames, mask=self.mask_img)
            if refitted is not None:
                if not self._install(refitted, photometry['reason'], now_jd):
                    return self._keepOthersPlatepar(now_jd)
                best, best_score = refitted, ac.scorePlatepar(refitted, check, catalog_stars, config,
                                                              ff_frames=ff_frames, mask=self.mask_img)
                best_verdict = ac.judgeScoreSplit(best_score)
                action += ', installed the refitted photometry'
            else:
                action += ', photometry not reliable ({:s})'.format(photometry['reason'])

        # The next new stars are those after this attempt
        state['check_from_jd'] = now_jd

        # Done if the installed platepar is good on the new stars (or after the check of the last attempt),
        #   otherwise the next attempt comes later. The judgement of the installed platepar is recorded with
        #   its astrometry and photometry separately, and with the measured sky
        ok, reasons = best_verdict['ok'], best_verdict['reasons']
        details = {'score': best_score.toDict(), 'verdict': best_verdict, 'sky': sky}
        if photometry is not None:
            details['photometry'] = photometry
        if not refit:
            state['done'] = True
            return self._record(now_jd, '{:s}: it is {:s} on new stars; done for the night'.format(
                action, 'good' if ok else 'not good ({:s})'.format('; '.join(reasons))), **details)
        if ok:
            state['done'] = True
            return self._record(now_jd, 'attempt {:d}: {:s}, it is good on new stars; done for the night'.format(
                state['attempts'], action), **details)

        state['next_attempt_jd'] = now_jd + config.auto_calibration_retry_min/1440.0
        return self._record(now_jd, 'attempt {:d}: {:s}, it fails on new stars ({:s})'.format(
            state['attempts'], action, '; '.join(reasons)), **details)



def readDetectionBackups(night_dir, seen):
    """ The stars of the FF files the detection finished since the last read, from its backup files in the night
        directory (see QueuedPool.saveBackupFile).

    Arguments:
        night_dir: [str] Night directory.
        seen: [set] Names of the backup files already read, updated in place.

    Return:
        [list] New chunks as (FF name, stars), the stars as CALSTARS rows.
    """

    from RMS.DetectStarsAndMeteors import starRows
    from RMS.Pickling import loadPickle

    chunks = []
    for name in sorted(os.listdir(night_dir)):
        if (name in seen) or (not name.startswith('rms_queue_bkup_')) or (not name.endswith('.pickle')):
            continue

        # A file which is still being written is read the next time
        try:
            backup = loadPickle(night_dir, name)
            ff_name, star_data = backup.outputs[0], backup.outputs[1]
        except Exception:
            continue

        seen.add(name)
        rows = starRows(star_data)
        if rows:
            chunks.append((ff_name, np.array(rows, dtype=np.float64)))

    return chunks


def _chunkJD(ff_name, config, ff_frames=256):
    """ The Julian date of the middle of a chunk from its FF name.

    Arguments:
        ff_name: [str] FF name.
        config: [Config] Configuration.

    Keyword arguments:
        ff_frames: [int] Number of frames of a chunk. 256 by default.

    Return:
        [float] The Julian date, None if the name has no time.
    """

    # The middle of the chunk, as the recalibration uses it
    from RMS.Astrometry.Conversions import date2JD
    from RMS.Formats.FFfile import getMiddleTimeFF

    try:
        return date2JD(*getMiddleTimeFF(ff_name, config.fps, ret_milliseconds=True, ff_frames=ff_frames))
    except Exception:
        return None


def runNightCalibration(config, night_dir, stop_event, poll_seconds=POLL_SECONDS):
    """ Calibrate a classic camera during the night (see NightCalibration), reading the stars of the detection as it
        runs, until the stop event is set or the night's fitting is done. Runs at a low priority.

    Arguments:
        config: [Config] Configuration.
        night_dir: [str] Night directory.
        stop_event: [AtomicFlag] Set at the end of the capture.

    Keyword arguments:
        poll_seconds: [float] Seconds between the reads of the new stars. POLL_SECONDS by default.
    """

    # The capture and the detection go first
    try:
        os.nice(19)
    except (AttributeError, OSError):
        pass

    calibration = NightCalibration(config, night_dir)
    seen, chunks = set(), []
    while not stop_event.is_set():

        # The new stars, then the next step
        try:
            for ff_name, stars in readDetectionBackups(night_dir, seen):
                jd = _chunkJD(ff_name, config)
                if jd is not None:
                    chunks.append((ff_name, jd, stars))
            calibration.update(chunks)

        # The calibration never stops the capture
        except Exception as e:
            log.warning("Automatic calibration of the night failed: {:s}".format(repr(e)))

        if calibration.state['done']:
            break

        stop_event.wait(poll_seconds)


def _nightCalibrationProcess(config, night_dir, stop_event, parent_pid, logging_queue):
    """ The process of the calibration of the night (see runNightCalibration).

    Arguments:
        config: [Config] Configuration.
        night_dir: [str] Night directory.
        stop_event: [AtomicFlag] Set at the end of the capture.
        parent_pid: [int] PID of the process which started this one.
        logging_queue: [multiprocessing.Queue] Queue of the log, None if there is none.
    """

    # It ends with the capture, also if that is killed. Otherwise it would go on next to the calibration of the
    #   restarted capture
    death_signal = setParentDeathSignal()
    initChildProcess(logging_queue, config)
    exitIfParentGone(parent_pid, 'NightCalibration')
    startParentWatch(parent_pid, 'NightCalibration', stop_event, death_signal=death_signal)

    runNightCalibration(config, night_dir, stop_event)


class NightCalibrationProcess(object):
    """ The calibration of the night in its own process, next to the capture (see runNightCalibration). """

    def __init__(self, config, night_dir):
        """ Start the calibration of the night in its own process.

        Arguments:
            config: [Config] Configuration.
            night_dir: [str] Night directory.
        """

        # The process stops when the flag is set (or at the end of the main process)
        self.stop_event = AtomicFlag()
        self.process = multiprocessing.Process(target=_nightCalibrationProcess, name='NightCalibration',
                                               args=(config, night_dir, self.stop_event, os.getpid(),
                                                     getLoggingQueue()))
        self.process.daemon = True
        self.process.start()
        log.info("Automatic calibration of the night started (no platepar)")


    def stop(self, timeout=600):
        """ Stop the calibration at the end of the capture, waiting for a fit in progress up to the timeout.

        Keyword arguments:
            timeout: [float] Seconds to wait. 600 by default.
        """

        # A fit in progress finishes, a hung one is ended
        self.stop_event.set()
        self.process.join(timeout)
        if self.process.is_alive():
            log.warning("Automatic calibration of the night didn't stop in {:d} s, it is terminated".format(timeout))
            self.process.terminate()
            self.process.join(10)



def nightHoldout(clear):
    """ The clear chunks of a night which its joint fit holds out: every END_HOLDOUT_CHUNKS-th chunk.

    Arguments:
        clear: [list] Clear chunks of the night as (name, jd, stars), in time order.

    Return:
        [set] Names of the held-out chunks.
    """

    return set(chunk[0] for chunk in clear[END_HOLDOUT_CHUNKS//2::END_HOLDOUT_CHUNKS])


def jointFitNight(clear, start, config, night_dir, night_hours, ff_frames=256, nproc=1,
                  max_chunks=END_MAX_CHUNKS, mask=None, stop_check=None):
    """ The joint fit of the lens distortion on the clear chunks of a night, the chunks of nightHoldout held out,
        with the quality control of a night (END_MIN_HOURS of clear chunks over END_MIN_SPAN_SHARE of the
        night). The report of the fit is written to the night directory (auto_calibration_joint_report.txt).

    Arguments:
        clear: [list] Clear chunks of the night as (name, jd, stars).
        start: [Platepar] Starting platepar.
        config: [Config] Configuration.
        night_dir: [str] Night directory (the star lists of the fit go to its WORK_DIR).
        night_hours: [float] Hours from the first to the last chunk of the night.

    Keyword arguments:
        ff_frames: [int] Number of frames of a chunk. 256 by default.
        nproc: [int] Workers of the fit. 1 by default.
        max_chunks: [int] At most this many chunks in the fit and held out. END_MAX_CHUNKS by default.
        mask: [ndarray] Mask image of the camera (0 is masked), for the quality control. None by default.
        stop_check: [function] Raises an error when the fit has to be given up (see FitLimit). None by default.

    Return:
        (fitted, report): [tuple] The fitted platepar and the report with the verdict of the quality control
            (report['qc']['ok']), (None, None) if the fit failed.
    """

    from RMS.Astrometry.JointDistortionFit import formatReport

    # The clear chunks of the night in the only CALSTARS file of a directory of the fit
    fit_dir = os.path.join(night_dir, WORK_DIR, 'night')
    writeChunks(clear, fit_dir, config, ff_frames=ff_frames)

    # Every few clear chunks held out, with enough clear sky over the night
    fitted, report = _quietJointFit([fit_dir], start, config, n_iter=JOINT_ITERATIONS, chunk_step=1,
                                    holdout_names=nightHoldout(clear), max_chunks=max_chunks, nproc=nproc,
                                    qc_options={'min_hours': END_MIN_HOURS,
                                                'min_span_hours': END_MIN_SPAN_SHARE*night_hours}, mask=mask,
                                    stop_check=stop_check)

    # The report of the fit is kept with the night
    if report is not None:
        with open(os.path.join(night_dir, JOINT_REPORT_NAME), 'w') as f:
            f.write(formatReport(report))

    return fitted, report


def endOfNightCalibration(config, night_dir, calstars_name, platepar, platepar_path, platepar_fmt, dry_run=None,
                          nproc=None, recording_follows=False, stopped=None):
    """ The joint fit of the lens distortion on the clear chunks of the whole night (see the module docstring),
        before the night is reduced. The measured sky of the judgements of the night (during the night and at
        its end) is then summarized in one line (see summarizeNightSky), for the tuning of the haze limits.

    Arguments:
        config: [Config] Configuration.
        night_dir: [str] Night directory.
        calstars_name: [str] Name of the CALSTARS file of the night.
        platepar: [Platepar] Platepar of the night (Reprocess.getPlatepar), None if there is none.
        platepar_path: [str] Its path, the platepar is installed there (installPath(config) if there is none).
        platepar_fmt: [str] Its format.

    Keyword arguments:
        dry_run: [bool] Only save the fitted platepars as candidates. config.auto_calibration_dry_run by default.
        nproc: [int] Workers of the joint fit. config.auto_calibration_nproc by default.
        recording_follows: [bool] This computer records the next night after the processing, so there is no joint fit
            if the next recording starts soon, and the one of a failing platepar isn't made every night. False by
            default (e.g. a night which is processed again by hand).
        stopped: [function] Tells whether the program is asked to stop, then the joint fit is given up. None by
            default.

    Return:
        (platepar, platepar_path, platepar_fmt): [tuple] The platepar to reduce the night with, and the path its
            refinement is saved to: in the night directory if the camera got a platepar from someone else in the
            meantime.
    """

    # The record of an earlier end of this night (the night processed again) is replaced by this one
    state = readState(night_dir)
    if state.pop('end_of_night', None) is not None:
        writeState(night_dir, state)

    # The report of the joint fit as it was before, to tell whether this end of the night wrote it
    report_path = os.path.join(night_dir, JOINT_REPORT_NAME)
    report_before = _mtime(report_path)

    # The calibration of the end of the night
    read_time = _mtime(platepar_path if platepar_path is not None else installPath(config))
    result = _endOfNightCalibration(config, night_dir, calstars_name, platepar, platepar_path, platepar_fmt,
                                    read_time, dry_run=dry_run, nproc=nproc, recording_follows=recording_follows,
                                    stopped=stopped)

    # A platepar which someone else (e.g. the operator) installed during the fits stays the one of the camera. The
    #   night was recorded before it, so it is still reduced with the previous one, saved with the night
    if (platepar is not None) and (result[0] is platepar) and (_mtime(platepar_path) != read_time):
        log.info("Automatic calibration at the end of the night: the camera got a platepar in the meantime, it is kept")
        night_path = os.path.join(night_dir, config.platepar_name)
        ac.writePlatepar(platepar, night_path)
        result = (platepar, night_path, platepar_fmt)

    # The sky of the night in one line, in the log, the state and the report of the joint fit of the night. It
    #   never changes the platepar the night is reduced with
    try:
        summarizeNightSky(night_dir, config, report_path=(report_path if _mtime(report_path) != report_before
                                                          else None))
    except Exception as e:
        log.warning("Automatic calibration: the sky of the night can't be summarized ({:s})".format(repr(e)))

    return result


def _mtime(path):
    """ The time a file was last changed.

    Arguments:
        path: [str] Path of the file.

    Return:
        [float] The time (s), None if there is no file.
    """

    return os.path.getmtime(path) if os.path.isfile(path) else None


def summarizeNightSky(night_dir, config, report_path=None):
    """ Summarize the measured sky of the judgements of a night (see AutoCalibration.skySummary): those
        during the night and the one at its end. The summary is logged in one line and kept in the state of
        the night ('end_of_night'), so a person tuning the haze limits of a camera sees what they would have
        to be.

    Arguments:
        night_dir: [str] Night directory.
        config: [Config] Configuration, with the haze limits.

    Keyword arguments:
        report_path: [str] A report of the night the summary is added to. None by default (none).

    Return:
        [str] The summary.
    """

    # The measured skies of the judgements of the night: during the night, then at its end
    state = readState(night_dir)
    skies = [entry['sky'] for entry in state['history'] if entry.get('sky')]
    end_of_night = state.setdefault('end_of_night', {})
    if end_of_night.get('sky'):
        skies.append(end_of_night['sky'])

    # Their distribution in one line of the log
    summary, statistics = ac.skySummary(skies, config=config)
    log.info("Automatic calibration of the night: sky of the night: {:s}".format(summary))

    # Kept with the night, and added to its report
    end_of_night.update({'sky_summary': summary, 'sky_statistics': statistics})
    writeState(night_dir, state)
    if report_path is not None:
        with open(report_path, 'a') as f:
            f.write('\nSky of the night (haze limits): {:s}\n'.format(summary))

    return summary


def _noTimeReason(config, recording_follows, now=None):
    """ Why there is no time for a long fit at the end of a night: the next recording, which waits for the processing,
        starts soon.

    Arguments:
        config: [Config] Configuration.
        recording_follows: [bool] This computer records the next night after the processing.

    Keyword arguments:
        now: [datetime] The time now (UTC). None by default (the clock).

    Return:
        [str] The reason, None if there is enough time.
    """

    if not recording_follows:
        return None

    now = now if now is not None else datetime.datetime.now(datetime.timezone.utc)
    hours_left = _hoursToRecording(config, now)
    if hours_left < REFIT_MIN_FREE_HOURS:
        return '{:.1f} h until the next recording, {:.1f} h are needed'.format(hours_left, REFIT_MIN_FREE_HOURS)

    return None


def _nightFitReason(config, clear, night_hours, weekly, recording_follows, ff_frames=256, now=None):
    """ Why there is no joint fit at the end of a night: it couldn't meet its quality control as there is too little
        clear sky, the next recording starts soon, or the platepar of the camera was fitted a few days ago already (a
        platepar whose astrometry keeps failing would be fitted every night).

    Arguments:
        config: [Config] Configuration.
        clear: [list] Clear chunks of the night as (name, jd, stars).
        night_hours: [float] Hours from the first to the last chunk of the night.
        weekly: [bool] The joint fit is made only every END_RETRY_DAYS days.
        recording_follows: [bool] This computer records the next night after the processing.

    Keyword arguments:
        ff_frames: [int] Number of frames of a chunk. 256 by default.
        now: [datetime] The time now (UTC). None by default (the clock).

    Return:
        [str] The reason, None if the joint fit can be made.
    """

    # The clear sky which the quality control of jointFitNight asks for
    clear_hours = len(clear)*ff_frames/chunksFps(clear, config, ff_frames=ff_frames)/3600.0
    span_hours = (clear[-1][1] - clear[0][1])*24.0
    if (clear_hours < END_MIN_HOURS) or (span_hours < END_MIN_SPAN_SHARE*night_hours):
        return '{:.1f} h of clear sky over {:.1f} h, at least {:.1f} h over {:.1f} h are needed'.format(
            clear_hours, span_hours, END_MIN_HOURS, END_MIN_SPAN_SHARE*night_hours)

    no_time = _noTimeReason(config, recording_follows, now=now)
    if no_time is not None:
        return no_time

    if weekly:
        now = now if now is not None else datetime.datetime.now(datetime.timezone.utc)
        days = _daysSince(_readRefitState(config).get('last_night_fit_utc'), now)
        if (days is not None) and (days < END_RETRY_DAYS):
            return 'the last one was {:.1f} days ago, the next one comes after {:d} days'.format(days, END_RETRY_DAYS)

    return None


def _endOfNightCalibration(config, night_dir, calstars_name, platepar, platepar_path, platepar_fmt, read_time,
                           dry_run=None, nproc=None, recording_follows=False, stopped=None):
    """ The joint fit of the lens distortion on the clear chunks of the whole night, see endOfNightCalibration
        (without the summary of the sky of the night).

    Arguments:
        config: [Config] Configuration.
        night_dir: [str] Night directory.
        calstars_name: [str] Name of the CALSTARS file of the night.
        platepar: [Platepar] Platepar of the night (Reprocess.getPlatepar), None if there is none.
        platepar_path: [str] Its path, the platepar is installed there (installPath(config) if there is none).
        platepar_fmt: [str] Its format.
        read_time: [float] The time its file was last changed when it was read (see _mtime).

    Keyword arguments:
        dry_run: [bool] Only save the fitted platepars as candidates. config.auto_calibration_dry_run by
            default.
        nproc: [int] Workers of the joint fit. config.auto_calibration_nproc by default.
        recording_follows: [bool] This computer records the next night after the processing. False by default.
        stopped: [function] Tells whether the program is asked to stop. None by default.

    Return:
        (platepar, platepar_path, platepar_fmt): [tuple] The platepar to reduce the night with.
    """

    from RMS.Astrometry.AutoCalibration import readChunks

    dry_run = config.auto_calibration_dry_run if dry_run is None else dry_run
    nproc = config.auto_calibration_nproc if nproc is None else nproc
    if platepar_path is None:
        platepar_path = installPath(config)

    state = readState(night_dir)
    mask = _mask(config, night_dir)
    mask_img = getattr(mask, 'img', None)

    # The clear chunks of the night
    chunks, ff_frames = readChunks(night_dir, config, file_name=calstars_name)
    clear = ac.clearChunks(chunks, int(config.width), int(config.height), mask=mask_img)
    if len(clear) < ac.MIN_CLEAR_CHUNKS:
        log.info("Automatic calibration at the end of the night: not enough clear sky ({:d} clear chunks)".format(
            len(clear)))
        return platepar, platepar_path, platepar_fmt

    held_out = ac.spreadChunks(clear[1::2], ac.MAX_HELD_OUT)
    held_names = set(name for name, _, _ in held_out)
    fit_chunks = [chunk for chunk in clear if chunk[0] not in held_names]
    catalog_stars = ac._loadCatalog(config, clear[len(clear)//2][1])
    fitted_tonight = state.get('installed') is not None

    # The start of the joint fit: the platepar installed tonight, a platepar fitted from scratch on the night
    #   if there is none, or an existing platepar whose astrometry fails on the night's stars. An existing
    #   platepar which is good is kept as it is; one whose photometry alone fails gets only its photometry
    #   refitted. A photometry which fails on the night's stars (of the platepar installed tonight, or with
    #   the astrometry of an existing one) is handled after the joint fit
    start = platepar
    start_good = True
    photometry_fails = False
    clear_share = len(clear)/len(chunks)
    if start is None:

        # Without a solution the plate solving servers are asked for up to half an hour
        no_time = _noTimeReason(config, recording_follows)
        if no_time is not None:
            log.info("Automatic calibration at the end of the night: no platepar is fitted ({:s})".format(no_time))
            return platepar, platepar_path, platepar_fmt

        all_dir = os.path.join(night_dir, WORK_DIR, 'all')
        writeChunks(clear, all_dir, config, ff_frames=ff_frames)
        start, info = ac.fitCandidate({name: all_dir for name, _, _ in clear}, fit_chunks, held_out,
                                      catalog_stars, config, mask=mask, use_flat=config.use_flat,
                                      fit_vignetting=(not config.use_flat), ff_frames=ff_frames,
                                      judge_photometry=False, first_fit=True, for_joint_fit=True,
                                      fit_by='NightCalibration')
        if start is None:
            log.info("Automatic calibration at the end of the night: no platepar could be fitted ({:s})".format(
                info.get('reason', '')))
            return platepar, platepar_path, platepar_fmt
        verdict = ac.judgeScoreSplit(ac.scorePlatepar(start, held_out, catalog_stars, config, ff_frames=ff_frames,
                                                      mask=mask_img))

        # A platepar which isn't good yet can still start the joint fit, but it is never installed itself
        start_good = verdict['astrometry_ok']
        if not start_good:
            log.info("Automatic calibration at the end of the night: the platepar fitted from scratch is only used "
                     "to start the joint fit ({:s})".format('; '.join(verdict['astrometry_reasons'])))

        # The photometry is refitted after the joint fit
        photometry_fails = not verdict['photometry_ok']

    elif fitted_tonight:

        # The platepar installed tonight is refitted on the whole night in any case (it was fitted on the
        #   stars of a part of it). It is judged on the night's stars first, the judgement recorded: a
        #   photometry which fails there (e.g. haze later in the night) is refitted or recorded as unreliable
        #   after the joint fit, which keeps it
        _, verdict = _judgeNight(platepar, held_out, catalog_stars, config, night_dir, state, clear_share,
                                 ff_frames=ff_frames, mask=mask_img)
        photometry_fails = not verdict['photometry_ok']
        if photometry_fails:
            log.info("Automatic calibration at the end of the night: the photometry of the platepar "
                     "installed tonight fails on the night's stars ({:s})".format(
                         '; '.join(verdict['photometry_reasons'])))

    else:

        # An existing platepar judged on the night's stars, the judgement recorded with the night
        score, verdict = _judgeNight(platepar, held_out, catalog_stars, config, night_dir, state, clear_share,
                                     ff_frames=ff_frames, mask=mask_img)
        if verdict['ok']:

            # A good platepar gets only its vignetting refitted, if asked for and if that improves the photometry
            if ac.vignettingRefitEnabled(config):
                refitted, info = ac.refitVignetting(platepar, clear, catalog_stars, config, ff_frames=ff_frames,
                                                    mask=mask_img)
                if info['kept']:
                    return _installNight(refitted, platepar, platepar_path, platepar_fmt, config,
                                         'vignetting refitted on the night ({:s})'.format(info['reason']),
                                         dry_run, read_time)

            log.info("Automatic calibration at the end of the night: the platepar is good, it is kept")
            return platepar, platepar_path, platepar_fmt

        # The photometry alone fails: the distortion isn't refitted, only the photometry (nothing on a sky
        #   with haze or clouds, then the photometry of the night is recorded as unreliable)
        if verdict['astrometry_ok']:
            refitted, info = ac.refitFailingPhotometry(platepar, score, fit_chunks, held_out, catalog_stars,
                                                       config, clear_share=clear_share,
                                                       ff_frames=ff_frames, mask=mask_img)
            _recordNight(night_dir, state, photometry=info)
            if refitted is not None:
                return _installNight(refitted, platepar, platepar_path, platepar_fmt, config,
                                     '{:s} on the night'.format(info['reason']), dry_run, read_time)
            log.info("Automatic calibration at the end of the night: only the photometry fails, the platepar "
                     "is kept, the photometry of the night is not reliable ({:s})".format(info['reason']))
            return platepar, platepar_path, platepar_fmt

        photometry_fails = not verdict['photometry_ok']
        log.info("Automatic calibration at the end of the night: the astrometry of the platepar fails "
                 "({:s})".format('; '.join(verdict['reasons'])))

    # The vignetting of the start is refitted first if asked for, on the chunks the joint fit is fitted on, so the
    #   quality control of the joint fit (which keeps the photometry of its start) judges it on chunks which were
    #   used in neither fit
    from_scratch = start is not platepar
    if ac.vignettingRefitEnabled(config):
        joint_held = nightHoldout(clear)
        start, info = ac.refitVignetting(start, [chunk for chunk in clear if chunk[0] not in joint_held],
                                         catalog_stars, config, ff_frames=ff_frames, mask=mask_img)
        log.info("Automatic calibration at the end of the night: {:s} the refitted vignetting ({:s})".format(
            'kept' if info['kept'] else 'did not keep', info['reason']))

    # The joint fit of the whole night, if there is enough clear sky and time for it. The one of an existing platepar
    #   isn't made every night, and its time is saved before it: if the computer can't do it (e.g. it runs out of
    #   memory), it isn't tried again the next night
    fitted, report = None, None
    weekly = (platepar is not None) and (not fitted_tonight) and recording_follows
    night_hours = (chunks[-1][1] - chunks[0][1])*24.0
    not_made = _nightFitReason(config, clear, night_hours, weekly, recording_follows, ff_frames=ff_frames)
    if not_made is None:
        refit_state = _readRefitState(config)
        if weekly:
            _writeRefitState(config, dict(refit_state, last_night_fit_utc=_timeText()))
        limit = FitLimit(END_MAX_FIT_HOURS, stopped=stopped)
        fitted, report = jointFitNight(clear, start, config, night_dir, night_hours, ff_frames=ff_frames,
                                       nproc=nproc, mask=mask_img, stop_check=limit,
                                       max_chunks=_fitChunks(refit_state, END_MAX_CHUNKS))

        # Fewer chunks the next time if it took too long, and the next night is tried if the program is stopping
        if limit.expired:
            _fewerChunks(config)
        elif weekly and (fitted is None) and limit.stopped():
            _writeRefitState(config, refit_state)

    # Installed if it meets the quality control; otherwise the start is installed if it isn't yet (it was good on
    #   held-out chunks)
    installed, reason = None, None
    if (fitted is not None) and report['qc']['ok']:
        installed, reason = fitted, 'joint fit of the night'
    else:
        if not_made is not None:
            failure = 'was not made: ' + not_made
        elif report is None:
            failure = 'failed'
        else:
            failure = 'fails its quality control: ' + ', '.join(report['qc']['failed'])

        if (start is not platepar) and start_good:
            installed, reason = start, '{:s} (the joint fit {:s})'.format(
                'fitted from scratch on the night' if from_scratch else 'vignetting refitted on the night', failure)
        elif platepar is None:
            log.info("Automatic calibration at the end of the night: the joint fit {:s}, the camera still has no "
                     "platepar".format(failure))
            return platepar, platepar_path, platepar_fmt
        else:
            log.info("Automatic calibration at the end of the night: the joint fit {:s}, the astrometry of the "
                     "platepar is kept".format(failure))

    # A photometry which failed on the night's stars is judged again on the platepar the night is reduced with
    #   (the joint fit keeps the photometry of its start). If it still fails, it is refitted separately with
    #   the astrometry unchanged, or recorded as unreliable on a sky with haze or clouds. If the astrometry of
    #   that platepar fails, its photometry can't be refitted and is recorded as unreliable too, so a failing
    #   photometry is never installed without a record
    base = installed if installed is not None else platepar
    base_score, base_verdict = None, None
    if photometry_fails:
        base_score = ac.scorePlatepar(base, held_out, catalog_stars, config, ff_frames=ff_frames,
                                      mask=mask_img)
        base_verdict = ac.judgeScoreSplit(base_score)
    if (base_verdict is not None) and (not base_verdict['photometry_ok']):
        if base_verdict['astrometry_ok']:
            refitted, info = ac.refitFailingPhotometry(base, base_score, fit_chunks, held_out, catalog_stars,
                                                       config, clear_share=clear_share, ff_frames=ff_frames,
                                                       mask=mask_img)
        else:
            refitted, info = None, {'reliable': False, 'reason': 'not refitted, the astrometry fails: '
                                    + '; '.join(base_verdict['astrometry_reasons'])}
        _recordNight(night_dir, state, photometry=info)
        if refitted is not None:
            installed = refitted
            reason = '{:s}{:s} on the night'.format('' if reason is None else reason + '; ', info['reason'])
        else:
            log.info("Automatic calibration at the end of the night: the photometry of the night is not "
                     "reliable ({:s})".format(info['reason']))

    if installed is None:
        return platepar, platepar_path, platepar_fmt

    return _installNight(installed, platepar, platepar_path, platepar_fmt, config, reason, dry_run, read_time)


def _judgeNight(platepar, held_out, catalog_stars, config, night_dir, state, clear_share, ff_frames=256,
                mask=None):
    """ Judge the platepar of a night on the night's stars at its end, its astrometry and photometry
        separately, and record the judgement with the night, with the sky of the night measured against the
        haze limits (and whether the photometry judged on it is good), for the tuning of the limits.

    Arguments:
        platepar: [Platepar] The platepar of the night.
        held_out: [list] Clear chunks of the night (name, jd, stars) it is judged on.
        catalog_stars: [ndarray] Catalog stars (ra, dec, mag).
        config: [Config] Configuration, with the haze limits.
        night_dir: [str] Night directory.
        state: [dict] The state of the night (see readState), updated and saved.
        clear_share: [float] Share of the chunks of the night which are clear.

    Keyword arguments:
        ff_frames: [int] Number of frames of a chunk. 256 by default.
        mask: [ndarray] Mask image (0 is masked). None by default.

    Return:
        (score, verdict): [tuple] The score of the platepar (see AutoCalibration.scorePlatepar) and its
            judgement (see AutoCalibration.judgeScoreSplit).
    """

    # The platepar scored on the chunks, its astrometry and photometry judged separately
    score = ac.scorePlatepar(platepar, held_out, catalog_stars, config, ff_frames=ff_frames, mask=mask)
    verdict = ac.judgeScoreSplit(score)

    # The judgement recorded with the measured sky
    sky = dict(ac.judgeSky(score, platepar, config=config, clear_share=clear_share),
               photometry_ok=verdict['photometry_ok'])
    _recordNight(night_dir, state, verdict=verdict, sky=sky)

    return score, verdict


def _recordNight(night_dir, state, **details):
    """ Record the judgement of the platepar of a night at its end (its astrometry and photometry separately),
        the measured sky of the night and whether the photometry of the night is reliable, in the state of the
        night.

    Arguments:
        night_dir: [str] Night directory.
        state: [dict] The state of the night (see readState), updated and saved.

    Keyword arguments:
        verdict: [dict] The judgement of the platepar (see AutoCalibration.judgeScoreSplit).
        sky: [dict] The measured sky the platepar was judged on (see AutoCalibration.judgeSky), with whether
            its photometry is good there ('photometry_ok').
        photometry: [dict] What was done about a photometry which fails (see
            AutoCalibration.refitFailingPhotometry), with whether the photometry of the night is 'reliable'.
    """

    state.setdefault('end_of_night', {}).update(details)
    writeState(night_dir, state)


def _installNight(installed, platepar, platepar_path, platepar_fmt, config, reason, dry_run, read_time):
    """ Install the platepar of the end of the night and read it back as the platepar the night is reduced with. A
        platepar which someone else installed in the meantime is kept.

    Arguments:
        installed: [Platepar] The platepar to install.
        platepar: [Platepar] The platepar of the night until now (None if there is none).
        platepar_path: [str] Its path, the platepar is installed there.
        platepar_fmt: [str] Its format.
        config: [Config] Configuration.
        reason: [str] Why it is installed.
        dry_run: [bool] Only save it as a candidate.
        read_time: [float] The time the file of the platepar was last changed when it was read (see _mtime).

    Return:
        (platepar, platepar_path, platepar_fmt): [tuple] The platepar to reduce the night with (the one until now
            in a dry run, or if another one was installed in the meantime).
    """

    if (not dry_run) and (_mtime(platepar_path) != read_time):
        return platepar, platepar_path, platepar_fmt

    path = installPlatepar(installed, platepar_path, reason, dry_run=dry_run)
    if dry_run:
        return platepar, platepar_path, platepar_fmt

    from RMS.Formats.Platepar import Platepar
    new_platepar = Platepar()
    fmt = new_platepar.read(path, use_flat=config.use_flat)

    return new_platepar, path, fmt




### Periodic refit over many nights ###

# Name of the state of the periodic refit (and of the last joint fit of a single night), in the config directory, and
#   the format of its times (UTC)
REFIT_STATE_NAME = 'auto_calibration_refit.json'
REFIT_TIME_FORMAT = '%Y-%m-%d %H:%M:%S'

# Directory of the star lists of the refit, in the data directory
REFIT_WORK_DIR = 'auto_calibration_refit'

# Name of the lock of the refit, in the directory of the temporary files: a computer with several cameras refits one of
#   them at a time
REFIT_LOCK_NAME = 'rms_calibration_refit.lock'

# A night is used in the refit only with this many hours of clear chunks, and the refit needs this many nights
REFIT_MIN_CLEAR_HOURS = 1.0
REFIT_MIN_NIGHTS = 4

# Every N-th night from the K-th is held out of the refit, and at most this many chunks are in the fit (and held out)
REFIT_HOLDOUT = (4, 1)
REFIT_MAX_CHUNKS = 400

# The refit, and the joint fit at the end of a night, start only with at least this many hours left until the next
#   recording, which waits for them. The refit took an hour on a Raspberry Pi 4 and may take longer on older ones
#   (20 to 25 minutes on a PC). It is given up after REFIT_MAX_HOURS, or REFIT_SPARE_HOURS before the recording
REFIT_MIN_FREE_HOURS = 3.0
REFIT_MAX_HOURS = 3.0
REFIT_SPARE_HOURS = 0.5

# The refit replaces the platepar only if the worst zone or corner of the held-out nights gets better by at least
#   this many standard errors of its mean residual (besides the quality control of the joint fit). A share of the
#   width of the stars was tried first: 0.1 FWHM is 50" on the 1280x720 cameras of the network, more than the mean
#   residuals of their corners, so a refit which made the worst corner 18" better (57" -> 39") was not used
REFIT_MIN_GAIN_SE = 3.0


def _worstZones(before, after, min_stars):
    """ The largest mean residual of the zones and corners before and after a fit, over the same zones: those
        with enough stars in both.

    Arguments:
        before: [dict] Residual statistics before (see JointDistortionFit.residualStats).
        after: [dict] Residual statistics after.
        min_stars: [int] Minimum number of stars of a zone.

    Return:
        (worst_before, n_before, worst_after): [tuple] The largest mean residual before (arcsec) and the number
            of stars of its zone, and the largest after, None if no zone has enough stars in both.
    """

    from RMS.Astrometry.JointDistortionFit import CORNER_NAMES

    def _zones(stats):
        """ The zones and corners of the statistics as (dx, dy, n). """
        return [zone for row in stats['zones'] for zone in row] + [stats['corners'][name] for name in CORNER_NAMES]

    # Only the zones with enough stars and a mean residual in both
    pairs = [(b, a) for b, a in zip(_zones(before), _zones(after))
             if (min(b[2], a[2]) >= max(min_stars, 1)) and np.all(np.isfinite(list(b[:2]) + list(a[:2])))]
    if not pairs:
        return None

    worst_before, n_before = max((np.hypot(b[0], b[1]), b[2]) for b, _ in pairs)
    worst_after = max(np.hypot(a[0], a[1]) for _, a in pairs)

    return worst_before, n_before, worst_after


def _readRefitState(config):
    """ The state of the periodic refit and of the last joint fit of a single night.

    Arguments:
        config: [Config] Configuration.

    Return:
        [dict] The state, empty if there is none or it can't be read.
    """

    path = os.path.join(config.config_file_path, REFIT_STATE_NAME)
    if not os.path.isfile(path):
        return {}

    try:
        with open(path) as f:
            return dict(json.load(f))
    except Exception as e:
        log.warning("Automatic calibration: the state of the refit can't be read ({:s})".format(repr(e)))
        return {}


def _writeRefitState(config, state):
    """ Write the state of the periodic refit atomically (see _readRefitState).

    Arguments:
        config: [Config] Configuration.
        state: [dict] The state.
    """

    path = os.path.join(config.config_file_path, REFIT_STATE_NAME)
    with open(path + '.tmp', 'w') as f:
        json.dump(state, f, indent=4, sort_keys=True)
    os.replace(path + '.tmp', path)


def _fitChunks(state, max_chunks):
    """ The largest number of chunks of a joint fit on this computer (see MIN_FIT_SHARE).

    Arguments:
        state: [dict] State of the refits (see _readRefitState).
        max_chunks: [int] The number for a computer which is fast enough.

    Return:
        [int] The number of chunks.
    """

    return int(round(max_chunks*state.get('fit_share', 1.0)))


def _fewerChunks(config):
    """ Save that the next joint fits get half of the chunks, as the last one wasn't done in time.

    Arguments:
        config: [Config] Configuration.
    """

    state = _readRefitState(config)
    share = max(MIN_FIT_SHARE, state.get('fit_share', 1.0)/2)
    _writeRefitState(config, dict(state, fit_share=share))
    log.info("Automatic calibration: the joint fit took too long, the next one gets {:.0f}% of the chunks".format(
        100*share))


def _timeText(now=None):
    """ A time as text for the state of the refit.

    Keyword arguments:
        now: [datetime] The time (UTC). None by default (the clock).

    Return:
        [str] The time.
    """

    now = now if now is not None else datetime.datetime.now(datetime.timezone.utc)

    return now.strftime(REFIT_TIME_FORMAT)


def _daysSince(time_text, now):
    """ Days since a time of the state of the refit.

    Arguments:
        time_text: [str] The time (see _timeText), None if there is none.
        now: [datetime] The time now (UTC).

    Return:
        [float] The days. None without a time, or if it is in the future (the clock was wrong when it was saved).
    """

    try:
        then = datetime.datetime.strptime(time_text, REFIT_TIME_FORMAT).replace(tzinfo=datetime.timezone.utc)
    except (TypeError, ValueError):
        return None

    days = (now - then).total_seconds()/86400.0

    return days if days >= 0 else None


def _hoursToRecording(config, now):
    """ Hours left until the next recording of the night starts.

    Arguments:
        config: [Config] Configuration.
        now: [datetime] The time now (UTC).

    Return:
        [float] Hours until the start of the recording, 0 if it is night now.
    """

    from RMS.CaptureDuration import captureDuration

    # The start is True during the night, when the recording should already be running
    now = now.replace(tzinfo=None)
    start_time, _ = captureDuration(config.latitude, config.longitude, config.elevation, current_time=now)
    if isinstance(start_time, bool):
        return 0.0

    return (start_time - now).total_seconds()/3600.0


def refitNights(night_dirs, platepar, config, work_dir, max_nights=None, nproc=1, stop_check=None,
                max_chunks=REFIT_MAX_CHUNKS):
    """ Refit the lens distortion of a platepar on the clear chunks of many nights with the joint fit (every few
        nights held out), and decide whether it replaces the platepar: the fit has to meet its quality control,
        and the worst zone or corner of the held-out nights has to get better by REFIT_MIN_GAIN_SE standard errors
        of its mean residual, both compared with the given platepar (its distortion with the pointing of every
        night). The fitted distortion gets the pointing of the given platepar. With auto_calibration_fit_vignetting
        the vignetting is also refitted on the newest night (see AutoCalibration.refitVignetting).

    Arguments:
        night_dirs: [list] Directories of the nights with their CALSTARS files (and platepars), the newest first.
        platepar: [Platepar] The platepar of the camera.
        config: [Config] Configuration.
        work_dir: [str] Directory of the star lists of the fit (emptied first).

    Keyword arguments:
        max_nights: [int] At most this many nights (the newest with enough clear sky). None by default (all).
        nproc: [int] Workers of the fit. 1 by default.
        stop_check: [function] Raises an error when the fit has to be given up (see FitLimit). None by default.
        max_chunks: [int] At most this many chunks in the fit (and held out). REFIT_MAX_CHUNKS by default.

    Return:
        (platepar, report, reason): [tuple] The platepar which replaces the given one (None if it isn't
            replaced), the report of the joint fit (None if there was no fit) and why.
    """

    if os.path.isdir(work_dir):
        shutil.rmtree(work_dir)

    # The newest nights with enough clear sky, each with its clear chunks (and its platepar, the start of its
    #   pointing) in a directory of the fit
    selected, mask_img, newest_clear, newest_ff_frames = [], None, None, 256
    for night_dir in night_dirs:
        if (max_nights is not None) and (len(selected) >= max_nights):
            break
        if stop_check is not None:
            try:
                stop_check()
            except RuntimeError as e:
                return None, None, 'given up: {!s}'.format(e)

        # A damaged star list only costs its own night
        try:
            chunks, ff_frames = ac.readChunks(night_dir, config)
        except Exception as e:
            log.warning("Automatic calibration: the stars of {:s} can't be read ({:s})".format(night_dir, repr(e)))
            continue

        # The clear chunks judged with the mask of the night (or of the camera), as during the night
        mask = _mask(config, night_dir)
        clear = ac.clearChunks(chunks, int(config.width), int(config.height), mask=getattr(mask, 'img', None))

        # The mask of the newest night is the one of the quality control
        if (mask_img is None) and (mask is not None):
            mask_img = getattr(mask, 'img', None)
        if len(clear)*ff_frames/chunksFps(clear, config, ff_frames=ff_frames)/3600.0 < REFIT_MIN_CLEAR_HOURS:
            continue

        # The clear chunks of the newest night are the ones of the refit of the vignetting
        if newest_clear is None:
            newest_clear, newest_ff_frames = clear, ff_frames

        # No more chunks than the fit can take from one night: it keeps all nights in the memory
        fit_dir = os.path.join(work_dir, os.path.basename(os.path.normpath(night_dir)))
        writeChunks(ac.spreadChunks(clear, max_chunks), fit_dir, config, ff_frames=ff_frames)
        night_platepar = os.path.join(night_dir, config.platepar_name)
        if os.path.isfile(night_platepar):
            shutil.copy2(night_platepar, os.path.join(fit_dir, config.platepar_name))
        selected.append(fit_dir)

    if len(selected) < REFIT_MIN_NIGHTS:
        return None, None, 'only {:d} nights with {:.0f} h of clear sky'.format(len(selected), REFIT_MIN_CLEAR_HOURS)

    fitted, report, reason = _refitDistortion(selected, platepar, config, mask_img, nproc, stop_check=stop_check,
                                              max_chunks=max_chunks)

    # The vignetting of the platepar the camera will have is refitted on the newest night if asked for, also when
    #   the distortion isn't replaced
    if ac.vignettingRefitEnabled(config):
        base = platepar if fitted is None else fitted
        catalog_stars = ac._loadCatalog(config, newest_clear[len(newest_clear)//2][1])
        refitted, info = ac.refitVignetting(base, newest_clear, catalog_stars, config, ff_frames=newest_ff_frames,
                                            mask=mask_img)
        if info['kept']:
            fitted = refitted
            reason += '; vignetting refitted ({:s})'.format(info['reason'])
        else:
            reason += '; vignetting kept ({:s})'.format(info['reason'])

    return fitted, report, reason


def _refitDistortion(selected, platepar, config, mask_img, nproc, stop_check=None, max_chunks=REFIT_MAX_CHUNKS):
    """ The joint fit of the lens distortion of the periodic refit and the decision whether it replaces the
        platepar (see refitNights).

    Arguments:
        selected: [list] Directories of the nights of the fit.
        platepar: [Platepar] The platepar of the camera.
        config: [Config] Configuration.
        mask_img: [ndarray] Mask image for the quality control, None if there is none.
        nproc: [int] Workers of the fit.

    Keyword arguments:
        stop_check: [function] Raises an error when the fit has to be given up (see FitLimit). None by default.
        max_chunks: [int] At most this many chunks in the fit (and held out). REFIT_MAX_CHUNKS by default.

    Return:
        (platepar, report, reason): [tuple] The fitted platepar if it replaces the given one (None otherwise), the
            report of the joint fit (None if it failed) and why.
    """

    from RMS.Astrometry.JointDistortionFit import transferPointing

    # The joint fit on the nights, every few nights held out, which are compared with the platepar of the camera
    #   (its distortion with the pointing of every night carried over), the one the fit would replace
    fitted, report = _quietJointFit(selected, platepar, config, n_iter=JOINT_ITERATIONS, chunk_step=1,
                                    holdout=REFIT_HOLDOUT, max_chunks=max_chunks, nproc=nproc,
                                    holdout_baseline='start', mask=mask_img, stop_check=stop_check)
    if fitted is None:
        return None, None, 'the joint fit failed'
    if not report['qc']['ok']:
        return None, report, 'it fails the quality control ({:s})'.format(', '.join(report['qc']['failed']))

    # The worst zone of the held-out nights has to get clearly better: by a few standard errors of its mean
    #   residual (the rms residual of the held-out stars over the square root of the stars of the zone)
    from RMS.Astrometry.JointDistortionFit import QC_DEFAULTS
    held = report['held_out_stats']
    min_stars = QC_DEFAULTS['min_zone_stars']
    worst = _worstZones(held['start']['stats'], held['fitted']['stats'], min_stars)
    if worst is None:
        return None, report, 'no held-out zone with enough stars to compare'
    worst_before, n_before, worst_after = worst
    gain = worst_before - worst_after
    needed = REFIT_MIN_GAIN_SE*held['start']['stats']['rms']/np.sqrt(max(n_before, 1))
    if gain < needed:
        return None, report, 'not clearly better (worst zone {:+.2f}", needed {:.2f}")'.format(gain, needed)

    # The fitted distortion with the pointing of the platepar of the camera, whose distortion may be off by any
    #   amount (the quality control limits the change of the model)
    fitted, _ = transferPointing(fitted, platepar, max_rms=None,
                                 usable_px=ac._usableArea(mask_img, platepar, 0))

    return fitted, report, 'the worst zone {:.2f}" better on {:d} nights'.format(gain, len(selected))


def _takeRefitLock():
    """ Take the lock of the periodic refit. After an update the refits of all cameras of a computer are due on the
        same morning, and each of them needs its processors and a lot of memory for up to hours.

    Return:
        [file] The open lock file, which holds the lock until it is closed (or until this program ends). None if
            another camera is being refitted. If there can't be a lock (e.g. the file can't be opened), an open file
            without one, so the refit is made anyway.
    """

    # The file may belong to another user of the computer, reading it is enough for the lock
    path = os.path.join(tempfile.gettempdir(), REFIT_LOCK_NAME)
    lock_file = None
    for mode in ('a', 'r'):
        try:
            lock_file = open(path, mode)
            break
        except (IOError, OSError):
            continue

    try:
        import fcntl
    except ImportError:
        fcntl = None

    if (lock_file is None) or (fcntl is None):
        return lock_file if lock_file is not None else open(os.devnull)

    try:
        fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except (IOError, OSError) as e:
        if e.errno in (errno.EWOULDBLOCK, errno.EACCES):
            lock_file.close()
            return None

    return lock_file


def periodicRefit(config, nproc=None, now=None, stopped=None):
    """ The periodic refit of the lens distortion of a classic camera on its recent nights (see refitNights):
        every auto_calibration_refit_days days, on the newest auto_calibration_refit_nights archived nights with
        enough clear sky. It is postponed if the next recording starts soon (REFIT_MIN_FREE_HOURS) or if another
        camera of the computer is being refitted, and given up if it takes too long (REFIT_MAX_HOURS). The state (the
        time of the last refit and its outcome) is kept in the config directory, the report with the star lists of the
        fit in the data directory.

    Arguments:
        config: [Config] Configuration.

    Keyword arguments:
        nproc: [int] Workers of the fit. config.auto_calibration_nproc by default.
        now: [datetime] The time now (UTC). None by default (the clock).
        stopped: [function] Tells whether the program is asked to stop, then the refit is given up and comes after a
            later night. None by default.

    Return:
        [str] What was done, None if it wasn't time for a refit or it was stopped.
    """

    if config.auto_calibration_refit_days <= 0:
        return None

    nproc = config.auto_calibration_nproc if nproc is None else nproc
    now = now if now is not None else datetime.datetime.now(datetime.timezone.utc)

    # Only every few days
    state = _readRefitState(config)
    days = _daysSince(state.get('last_refit_utc'), now)
    if (days is not None) and (days < config.auto_calibration_refit_days):
        return None

    # Not if the next recording would have to wait for the refit, which then comes after a later night
    hours_left = _hoursToRecording(config, now)
    if hours_left < REFIT_MIN_FREE_HOURS:
        log.info("Automatic calibration, periodic refit: postponed, {:.1f} h until the next recording (needs "
                 "{:.1f} h)".format(hours_left, REFIT_MIN_FREE_HOURS))
        return None

    # The platepar of the camera
    platepar_path = installPath(config)
    read_time = _mtime(platepar_path)
    platepar = ac._platepar(platepar_path, config.use_flat)
    if platepar is None:
        return None

    # One camera of the computer at a time, this one comes after a later night if another one is being refitted
    lock_file = _takeRefitLock()
    if lock_file is None:
        log.info("Automatic calibration, periodic refit: postponed, another camera of this computer is being refitted")
        return None

    # The refit, which ends well before the next recording
    with lock_file:
        limit = FitLimit(min(REFIT_MAX_HOURS, hours_left - REFIT_SPARE_HOURS), stopped=stopped)
        return _refitRecentNights(config, platepar, platepar_path, read_time, state, now, nproc, limit)


def _refitRecentNights(config, platepar, platepar_path, read_time, state, now, nproc, limit):
    """ The periodic refit when it is due (see periodicRefit).

    Arguments:
        config: [Config] Configuration.
        platepar: [Platepar] Platepar of the camera.
        platepar_path: [str] Its path.
        read_time: [float] The time its file was last changed when it was read (see _mtime).
        state: [dict] State of the refits (see _readRefitState).
        now: [datetime] The time now (UTC).
        nproc: [int] Workers of the fit.
        limit: [FitLimit] The time limit of the refit.

    Return:
        [str] What was done, None if it was stopped.
    """

    from RMS.Astrometry.JointDistortionFit import formatReport

    # The archived nights of the camera, the newest first
    archived = os.path.join(config.data_dir, config.archived_dir)
    night_dirs = []
    if os.path.isdir(archived):
        night_dirs = sorted((os.path.join(archived, name) for name in os.listdir(archived)
                             if name.startswith(config.stationID) and os.path.isdir(os.path.join(archived, name))),
                            reverse=True)

    # The time of this refit is saved before it, also if nothing is installed then: if the computer can't do it (e.g.
    #   it runs out of memory), it isn't tried again every night
    _writeRefitState(config, dict(state, last_refit_utc=_timeText(now), last_action='started'))

    # The refit, None if it isn't better than the platepar of the camera
    work_dir = os.path.join(config.data_dir, REFIT_WORK_DIR)
    fitted, report, reason = refitNights(night_dirs, platepar, config, work_dir, nproc=nproc, stop_check=limit,
                                         max_nights=config.auto_calibration_refit_nights,
                                         max_chunks=_fitChunks(state, REFIT_MAX_CHUNKS))

    # A refit which was stopped with the program is made after the next night
    if (fitted is None) and limit.stopped():
        _writeRefitState(config, state)
        log.info("Automatic calibration, periodic refit: stopped, it comes after a later night")
        return None

    # The report next to the star lists of the fit
    if report is not None:
        with open(os.path.join(work_dir, 'auto_calibration_refit_report.txt'), 'w') as f:
            f.write(formatReport(report))

    # Installed if it is clearly better, unless the camera got another platepar in the meantime
    if (fitted is not None) and (_mtime(platepar_path) != read_time):
        action = 'kept the platepar, which was replaced during the refit'
    elif fitted is not None:
        installPlatepar(fitted, platepar_path, 'refit on the recent nights: ' + reason,
                        dry_run=config.auto_calibration_dry_run)
        action = 'installed the refit ({:s})'.format(reason)
    else:
        action = 'kept the platepar ({:s})'.format(reason)
    log.info("Automatic calibration, periodic refit: {:s}".format(action))

    # The outcome, and fewer chunks the next time if it took too long
    _writeRefitState(config, dict(state, last_refit_utc=_timeText(now), last_action=action))
    if limit.expired:
        _fewerChunks(config)

    return action


def replayNight(night_dir, config, out_dir, step_minutes=1.0, nproc=None):
    """ Replay the automatic calibration of a recorded night: its chunks (from its CALSTARS file) are given to the
        calibration of the night in time order, as the detection would give them, a step every few minutes of data;
        then the end of the night follows. Nothing is changed in the night directory: the platepars, the state and
        the star lists of the fits are written to the output directory, which stands for both the config
        directory and the night directory. The time the fits take is not simulated.

    Arguments:
        night_dir: [str] Directory of the recorded night, with its CALSTARS file (and a mask, if any).
        config: [Config] Configuration of the camera.
        out_dir: [str] Output directory.

    Keyword arguments:
        step_minutes: [float] Minutes of data between the steps of the calibration. 1 by default.
        nproc: [int] Workers of the joint fit at the end of the night. config.auto_calibration_nproc by default.

    Return:
        (state, platepar): [tuple] The state of the calibration of the night, and the platepar installed at the
            end (None if there is none).
    """

    from RMS.Astrometry.AutoCalibration import readChunks

    if not os.path.isdir(out_dir):
        os.makedirs(out_dir)

    # The output directory is the config directory (where the platepar is installed) and the night directory
    config.config_file_path = out_dir
    calstars_names = sorted(name for name in os.listdir(night_dir) if name.startswith('CALSTARS')
                            and name.endswith('.txt'))
    if not calstars_names:
        raise ValueError("No CALSTARS file in {:s}".format(night_dir))
    shutil.copy2(os.path.join(night_dir, calstars_names[0]), os.path.join(out_dir, calstars_names[0]))
    if os.path.isfile(os.path.join(night_dir, config.mask_file)):
        shutil.copy2(os.path.join(night_dir, config.mask_file), os.path.join(out_dir, config.mask_file))

    chunks, ff_frames = readChunks(out_dir, config, file_name=calstars_names[0])
    if not chunks:
        raise ValueError("No chunks in {:s}".format(calstars_names[0]))

    # The night step by step, as the stars come in
    calibration = NightCalibration(config, out_dir, platepar_path=installPath(config), dry_run=False)
    step = step_minutes/1440.0
    t = chunks[0][1] + step
    while (t <= chunks[-1][1] + step) and (not calibration.state['done']):
        calibration.update([chunk for chunk in chunks if chunk[1] <= t], ff_frames=ff_frames)
        t += step

    # The end of the night
    platepar = ac._platepar(installPath(config), config.use_flat)
    platepar, _, _ = endOfNightCalibration(config, out_dir, calstars_names[0], platepar, installPath(config),
                                           'json', dry_run=False, nproc=nproc)

    return readState(out_dir), platepar


def main(argv=None):
    """ The command line interface: replay the automatic calibration of a recorded night (see replayNight).

    Keyword arguments:
        argv: [list] Command line arguments. None by default, in which case those of the program are used.

    Return:
        [int] Exit code: 0 if a platepar was installed, 1 otherwise.
    """

    import argparse

    import RMS.ConfigReader as cr

    arg_parser = argparse.ArgumentParser(description="Replay the automatic calibration of a recorded night of a "
                                         "camera without a platepar: during the night and at its end.")
    arg_parser.add_argument('night_dir', metavar='NIGHT_DIR', type=str,
                            help="Directory of the night, with its CALSTARS file.")
    arg_parser.add_argument('-c', '--config', nargs=1, metavar='CONFIG_PATH', type=str,
                            help="Path to the config file of the camera.")
    arg_parser.add_argument('-o', '--out', metavar='OUT_DIR', type=str, required=True,
                            help="Output directory (platepars, state, reports).")
    arg_parser.add_argument('--nproc', metavar='N_PROC', type=int,
                            help="Workers of the joint fit at the end of the night.")
    cml_args = arg_parser.parse_args(argv)

    config = cr.loadConfigFromDirectory(cml_args.config, cml_args.night_dir)
    getLogger("rmslogger", level="INFO")

    state, platepar = replayNight(cml_args.night_dir, config, cml_args.out, nproc=cml_args.nproc)
    for entry in state['history']:
        print('{:s}  {:s}'.format(str(ac.jd2Date(entry['jd'], dt_obj=True))[:19], entry['action']))
    print('Installed platepar: {:s}'.format(installPath(config) if platepar is not None else 'none'))

    return 0 if platepar is not None else 1


if __name__ == "__main__":

    import sys

    sys.exit(main())
