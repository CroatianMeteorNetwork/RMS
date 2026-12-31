""" Tests for the detection of a whole night: no image is left in the queue, the results stored by an interrupted run
    are used again, images left without a result are detected again, and the results take little memory in the queue.
"""

import glob
import multiprocessing
import os
import pickle
import shutil
import signal
import time

import pytest

import RMS.ConfigReader as cr
import RMS.DetectStarsAndMeteors as dsm
import RMS.QueuedPool as QP
from RMS.Misc import getRmsRootDir

posix_only = pytest.mark.skipif(os.name != 'posix', reason='The processes are ended by POSIX signals')

FF_NAMES = ['FF_XX0001_20260101_{:02d}0000_000_0000000.fits'.format(hour) for hour in range(6)]

# The image during whose detection a process is killed
KILL_NAME = FF_NAMES[2]


def fakeDetection(ff_dir, ff_name, config):
    """ Stand-in for the detection on an image, which notes every call in the directory of the images. """

    with open(os.path.join(ff_dir, 'calls.txt'), 'a') as f:
        f.write(ff_name + '\n')

    return ff_name, [ff_name, [1.0], [2.0]], [], {}


def killOnce(ff_dir, ff_name, pid):
    """ Kill the given process during the detection on one image, as the system does if there is no memory left. """

    marker = os.path.join(ff_dir, 'killed')
    if (ff_name == KILL_NAME) and (not os.path.exists(marker)):
        open(marker, 'w').close()
        os.kill(pid, signal.SIGKILL)


def workerKilledDetection(ff_dir, ff_name, config):
    """ Detection whose worker is killed once. """

    killOnce(ff_dir, ff_name, os.getpid())
    return fakeDetection(ff_dir, ff_name, config)


def queuesKilledDetection(ff_dir, ff_name, config):
    """ Detection during which the process holding the queues is killed once. """

    with open(os.path.join(ff_dir, 'queues.pid')) as f:
        killOnce(ff_dir, ff_name, int(f.read()))
    return fakeDetection(ff_dir, ff_name, config)


def double(value):
    """ Job for the tests of the pool alone. """
    return [2*value]


class ImpatientPool(QP.QueuedPool):
    """ Pool which gives up on a lost job after seconds, and notes the process which holds its queues. """

    def __init__(self, *args, **kwargs):
        super(ImpatientPool, self).__init__(*args, worker_timeout=4, **kwargs)
        with open(os.path.join(self.bkup_dir, 'queues.pid'), 'w') as f:
            f.write(str(self.manager._process.pid))


@pytest.fixture(params=['fork', 'forkserver'])
def start_method(request):
    """ Run a test with both start methods of processes, the second one is the default from Python 3.14 on. """

    if request.param not in multiprocessing.get_all_start_methods():
        pytest.skip('No {:s} on this system'.format(request.param))

    previous = multiprocessing.get_start_method()
    multiprocessing.set_start_method(request.param, force=True)
    yield request.param
    multiprocessing.set_start_method(previous, force=True)


@pytest.fixture
def night(tmp_path, monkeypatch):
    """ A station with a night of images and a detection which takes no time.

    Return:
        (config_path, night_dir, saved): [tuple] Path of the config file, the night directory, and a list which gets
            the names of the images whose results are saved.
    """

    config_path = str(tmp_path/'.config')
    shutil.copy(os.path.join(getRmsRootDir(), '.config'), config_path)

    night_dir = str(tmp_path/'XX0001_20260101_000000_000000')
    os.makedirs(night_dir)
    addImages(night_dir, FF_NAMES)

    saved = []

    def saveDetections(detection_results, ff_dir, config, output_suffix=''):
        saved[:] = sorted(result[0] for result in detection_results if result is not None)
        return 'CALSTARS.txt', 'FTPdetectinfo.txt', []

    monkeypatch.setattr(dsm, 'detectStarsAndMeteors', fakeDetection)
    monkeypatch.setattr(dsm, 'saveDetections', saveDetections)

    return config_path, night_dir, saved


def addImages(night_dir, ff_names):
    """ Add empty images to the night directory. """

    for ff_name in ff_names:
        open(os.path.join(night_dir, ff_name), 'w').close()


def readConfig(config_path):
    """ Read the config file, the detection runs on two cores. """

    config = cr.parse(config_path)
    config.num_cores = 2

    return config


def calls(night_dir):
    """ Names of the images in the order in which the detection ran on them. """

    with open(os.path.join(night_dir, 'calls.txt')) as f:
        return f.read().split()


def fastClock(monkeypatch, rate):
    """ Make the clock of closePool faster than the one of the workers, which were already started. """

    begin, real_time = time.time(), time.time
    monkeypatch.setattr(QP, 'time', type('Clock', (), {'sleep': staticmethod(time.sleep),
        'time': staticmethod(lambda: begin + rate*(real_time() - begin))}))


### The pool ###

def testJobsLeftWhileWorkersLookIdle(start_method, monkeypatch, tmp_path):
    """ On a computer out of memory a worker can take minutes to get its next job. The pool was then closed after 100 s
        and the night went on without the images which were still queued. """

    pool = QP.QueuedPool(double, cores=1, backup_dir=None, print_state=False, worker_wait_inbetween_jobs=1.0)
    pool.addJob([0], wait_time=0)
    pool.startPool()
    while pool.output_queue.qsize() == 0:
        time.sleep(0.05)

    # The worker rests for 1 s after every job, which are 200 s of the pool's clock
    pool.addJob([1], wait_time=0)
    pool.addJob([2], wait_time=0)
    fastClock(monkeypatch, 200)
    pool.closePool()

    assert sorted(pool.getResults()) == [[0], [2], [4]]
    pool.shutdownManager()


def testResultsAreSmallInTheQueue(tmp_path):
    """ The queue holds the results of the whole night, as Python objects they took several times more memory. """

    pool = QP.QueuedPool(double, cores=1, backup_dir=None, print_state=False)
    pool.addJob([4], wait_time=0)
    pool.startPool()
    pool.closePool()

    entry = pool.output_queue.get()
    assert isinstance(entry, bytes)
    assert pickle.loads(entry) == [8]
    pool.shutdownManager()


def testOnlyOwnBackupsAreDeleted(tmp_path):
    """ Extracting the stars in a night directory must not delete the stored results of the running detection. """

    others = ['rms_queue_bkup_detectStarsAndMeteors_0123456789abcdef.pickle',
        'rms_queue_bkup_detectStarsAndMeteors_12.tmp', 'rms_queue_bkup_double_more_0123456789abcdef.pickle',
        'FF_1.fits']
    own = ['rms_queue_bkup_double_0123456789abcdef.pickle', 'rms_queue_bkup_double_123.tmp',
        'rms_queue_bkup_17_a1b2c3d4e.pickle']
    addImages(str(tmp_path), others + own)

    pool = QP.QueuedPool(double, cores=1, backup_dir=str(tmp_path), print_state=False)
    pool.deleteBackupFiles()
    pool.shutdownManager()

    assert sorted(os.listdir(str(tmp_path))) == sorted(others)


def testResultWhichCannotBeStored(monkeypatch, tmp_path):
    """ A full disk doesn't stop the worker, the result only can't be used by a later run. """

    def fullDisk(*args):
        raise OSError('No space left on device')

    pool = QP.QueuedPool(double, cores=1, backup_dir=str(tmp_path), print_state=False)
    monkeypatch.setattr(QP, 'savePickle', fullDisk)
    pool.saveBackupFile([1], [2])
    assert pool.loadBackupFile([1]) is None
    pool.shutdownManager()


### The detection of a night ###

def testResultsOfInterruptedRunAreUsed(start_method, night):
    """ The capture takes the field of view from the platepar, and the night directory has a copy of the config file.
        Neither may make the stored results useless when the interrupted night is continued. """

    config_path, night_dir, saved = night

    # The capture got to a part of the images
    for ff_name in FF_NAMES[4:]:
        os.remove(os.path.join(night_dir, ff_name))
    config = readConfig(config_path)
    config.fov_w, config.fov_h = config.fov_w + 3.21, config.fov_h + 1.23
    dsm.detectStarsAndMeteorsDirectory(night_dir, config)

    # The night is continued with the copy of the config file
    addImages(night_dir, FF_NAMES)
    shutil.copy(config_path, night_dir)
    dsm.detectStarsAndMeteorsDirectory(night_dir, readConfig(os.path.join(night_dir, '.config')))

    assert saved == FF_NAMES
    assert sorted(calls(night_dir)) == FF_NAMES


def testOtherSettingsAndDamagedFiles(night):
    """ The images are detected again after a change of the settings, or if their stored result can't be read. """

    config_path, night_dir, saved = night
    dsm.detectStarsAndMeteorsDirectory(night_dir, readConfig(config_path))

    # A power cut left one empty file
    stored = sorted(glob.glob(os.path.join(night_dir, 'rms_queue_bkup_*.pickle')))
    assert len(stored) == len(FF_NAMES)
    open(stored[0], 'w').close()
    dsm.detectStarsAndMeteorsDirectory(night_dir, readConfig(config_path))
    assert saved == FF_NAMES
    assert len(calls(night_dir)) == len(FF_NAMES) + 1

    # The operator changed a setting of the star detection
    with open(config_path) as f:
        text = f.read()
    assert text.count('\nff_min_stars: ') == 1
    with open(config_path, 'w') as f:
        f.write(text.replace('\nff_min_stars: ', '\nff_min_stars: 1'))
    dsm.detectStarsAndMeteorsDirectory(night_dir, readConfig(config_path))
    assert saved == FF_NAMES
    assert len(calls(night_dir)) == 2*len(FF_NAMES) + 1


@posix_only
@pytest.mark.parametrize('detection', [workerKilledDetection, queuesKilledDetection])
def testImagesOfKilledProcessAreDetected(night, monkeypatch, detection):
    """ The system kills a process if there is no memory left. The images which got lost with a worker, or with the
        process holding all the results, get their result in the end. """

    config_path, night_dir, saved = night
    multiprocessing.set_start_method('fork', force=True)
    monkeypatch.setattr(dsm, 'detectStarsAndMeteors', detection)
    monkeypatch.setattr(dsm, 'QueuedPool', ImpatientPool)

    dsm.detectStarsAndMeteorsDirectory(night_dir, readConfig(config_path))

    assert os.path.exists(os.path.join(night_dir, 'killed'))
    assert saved == FF_NAMES
    assert sorted(calls(night_dir)) == FF_NAMES


def testNightIsCompletedWhenProcessed(night, monkeypatch):
    """ The processing of a night detects the images which got no result during the capture. """

    pytest.importorskip('paramiko')
    import RMS.Reprocess as rp

    class Saved(Exception):
        """ Ends the processing once the detections are saved. """

    def saveDetections(detection_results, ff_dir, config):
        raise Saved(sorted(result[0] for result in detection_results if result is not None))

    monkeypatch.setattr(rp, 'saveDetections', saveDetections)
    config_path, night_dir, _ = night

    # One result came twice, and the detection failed on another image
    results = [(FF_NAMES[0], [], [], {}), (FF_NAMES[0], [], [], {}), None, (FF_NAMES[5], [], [], {})]
    with pytest.raises(Saved) as saved:
        rp.processNight(night_dir, readConfig(config_path), detection_results=results)

    assert saved.value.args[0] == FF_NAMES
    assert sorted(calls(night_dir)) == FF_NAMES[1:5]


class _Detector(object):
    """ Handle to a detector which was run. """

    def __init__(self, n_started):
        self.started_jobs = QP.SafeValue(n_started)

    def loadBackupFile(self, inputs):
        return None


def runsOfDetector(monkeypatch, runs):
    """ Replace the detector by given runs.

    Arguments:
        runs: [list] The names of the images with a result and the number of images taken from the queue, for each run.

    Return:
        given: [list] Gets the images which are given to the detector in every run.
    """

    given = []

    def runDetector(ff_list, ff_dir, config):
        names, n_started = runs[len(given)]
        given.append(list(ff_list))
        return [None] + [(ff_name, [], [], {}) for ff_name in names], _Detector(n_started)

    monkeypatch.setattr(dsm, 'runDetector', runDetector)

    return given


def testImagesOnWhichTheDetectionFails(night, monkeypatch):
    """ Images on which the detection fails are tried again after all the others, and then left out. """

    _, night_dir, _ = night
    a, b, c, d, e, f = FF_NAMES

    # The first run hung on an image with half of them done, the second one got to all others
    given = runsOfDetector(monkeypatch, [([a, c], 3), ([d, e, f], 4), ([], 1)])
    results, _ = dsm.completeDetections(night_dir, None)

    assert given == [FF_NAMES, [d, e, f, b], [b]]
    assert sorted(result[0] for result in results) == [a, c, d, e, f]


@pytest.mark.parametrize('runs', [[([], 0)], [([name], 1) for name in FF_NAMES]])
def testNightWithUntriedImagesIsNotFinished(night, monkeypatch, runs):
    """ A night isn't taken for processed if the detector never got to some of its images, neither when it does nothing
        nor when it has to be started again and again. """

    _, night_dir, _ = night
    given = runsOfDetector(monkeypatch, runs)

    with pytest.raises(RuntimeError):
        dsm.completeDetections(night_dir, None)
    assert len(given) == min(len(runs), dsm.MAX_DETECTION_RUNS)
