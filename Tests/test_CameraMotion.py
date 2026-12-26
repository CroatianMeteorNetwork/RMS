"""
Tests of the correction of the detections for the motion of the camera (RMS.Routines.CameraMotion) on synthetic frames:
stars which drift with the sky and an object in front of them, all moved by the same offsets from frame to frame.
"""

import datetime
import types

import numpy as np
import pytest

import RMS.MatchedFilterDetection as mfd
import RMS.Routines.CameraMotion as cm
from RMS.Astrometry.ApplyAstrometry import raDecToXYPP, xyToRaDecPP
from RMS.Astrometry.ApplyRecalibrate import ftpMatchTimes
from RMS.Astrometry.Conversions import datetime2JD, jd2Date
from RMS.DetectStarsAndMeteors import saveResultsFrameInterface
from RMS.Formats.FFfile import constructFFName, filenameToDatetime, getMiddleTimeFF
from RMS.Formats.FTPdetectinfo import readFTPdetectinfo
from RMS.Formats.Platepar import Platepar
from RMS.Routines.CameraMotion import CameraMotion

from Tests.test_MatchedFilter import NOISE, PSF_SIGMA, SIZE, SKY, config, linearObject  # noqa: F401 (a fixture)
from Tests.test_MatchedFilterLive import _GrowingHandle, runLive


WIDTH, HEIGHT, FPS, SIGMA = 320, 240, 25.0, 1.0
CHUNK = 100
BEGIN = datetime.datetime(2026, 12, 25, 23, 0, 0)


@pytest.fixture(scope='module')
def platepar():
    """ A platepar of a camera with a field of 10 degrees, which looks to the south. """

    pp = Platepar()
    pp.X_res, pp.Y_res = WIDTH, HEIGHT
    pp.lat, pp.lon, pp.elev = 43.0, -81.0, 300.0
    pp.JD = datetime2JD(BEGIN)
    pp.az_centre, pp.alt_centre, pp.rotation_from_horiz = 180.0, 40.0, 0.0
    pp.pos_angle_ref = 0.0
    pp.F_scale = 32.0
    pp.updateRefRADec()

    return pp


def renderStar(img, x, y, peak, sigma):
    """ Add a star with a Gaussian PSF to an image. """

    r = int(5*sigma) + 1
    x0, y0 = int(round(x)), int(round(y))
    gx = np.exp(-(np.arange(x0 - r, x0 + r + 1) - x)**2/(2*sigma**2))
    gy = np.exp(-(np.arange(y0 - r, y0 + r + 1) - y)**2/(2*sigma**2))
    img[y0 - r:y0 + r + 1, x0 - r:x0 + r + 1] += peak*np.outer(gy, gx)


def sway(n_frames, x=0.3, y=0.1, seed=5):
    """ The motion of a mount in the wind: vibrations at 7.1 and 7.8 Hz whose strength changes, and slow gusts (px, RMS
        along x and y). """

    rng = np.random.RandomState(seed)
    t = np.arange(n_frames)/FPS
    motion = np.zeros((n_frames, 2))
    for i, rms in enumerate((x, y)):
        phase = rng.uniform(0, 2*np.pi, 4)
        v = np.sin(2*np.pi*7.1*t + phase[0])*(1 + 0.5*np.sin(0.7*t + phase[1])) \
            + 0.7*np.sin(2*np.pi*0.21*t + phase[2]) + 0.5*np.sin(2*np.pi*7.8*t + phase[3])
        motion[:, i] = rms*v/np.std(v) if rms else 0.0

    return motion


class _Sky(object):
    """ An input with stars which move with the sky, and the camera with its motion: it stands for the frame interface
        and for the detector, which reads and calibrates its frames. """

    input_type = 'images'
    psf_sigma = SIGMA
    det_bin = 1

    def __init__(self, platepar, n_frames, motion, n_stars=60, noise=1.0, seed=1, binning=1, gap=None):
        """ Stars at random positions, at least 14 px apart.

        Arguments:
            platepar: [Platepar] Platepar of the camera.
            n_frames: [int] Number of frames.
            motion: [ndarray] Offsets of the camera (dx, dy) in every frame (px).

        Keyword arguments:
            n_stars, noise, seed: The number of stars, the noise of a pixel and the seed.
            binning: [int] The frames are given binned, the positions are not. 1 by default.
            gap: [tuple] (frame, seconds): so many seconds of the recording are missing before the frame. None by
                default.
        """

        rng = np.random.RandomState(seed)
        self.img_handle = self
        self.total_frames, self.motion, self.noise = n_frames, motion, noise
        self.det_bin, self.rng_seed = binning, seed
        self.width, self.height = WIDTH//binning, HEIGHT//binning
        self.nrows, self.ncols = HEIGHT, WIDTH
        self.chunk_frames, self.fps = CHUNK, FPS
        self.beginning_datetime = BEGIN
        self.reads = []

        # The time of every frame (s)
        self.seconds = np.arange(n_frames)/FPS
        if gap is not None:
            self.seconds[gap[0]:] += gap[1]

        # The stars at the beginning, and where the sky takes them
        xy = []
        while len(xy) < n_stars:
            p = rng.uniform((18, 18), (WIDTH - 18, HEIGHT - 18))
            if all(np.hypot(*(p - q)) > 14 for q in xy):
                xy.append(p)
        xy = np.array(xy)

        # Their paths are linear, from their positions at the beginning to those of the last frame
        jd0 = datetime2JD(BEGIN)
        _, ra, dec, _ = xyToRaDecPP([jd2Date(jd0)]*n_stars, xy[:, 0], xy[:, 1], np.ones(n_stars), platepar,
                                    extinction_correction=False)
        first = np.array(raDecToXYPP(np.array(ra), np.array(dec), jd0, platepar))
        jd1 = jd0 + self.seconds[-1]/86400.0
        velocity = (np.array(raDecToXYPP(np.array(ra), np.array(dec), jd1, platepar)) - first)/self.seconds[-1]
        self.star_paths = first[None] + velocity[None]*self.seconds[:, None, None]
        self.peaks = noise*10**rng.uniform(1.0, 1.8, n_stars)

    def currentFrameTime(self, frame_no=0, dt_obj=True):
        """ The time of a frame. """
        return BEGIN + datetime.timedelta(seconds=float(self.seconds[frame_no]))

    def frame(self, k):
        """ A frame with the stars, moved by the offset of the camera. """

        rng = np.random.RandomState(1000*self.rng_seed + k)
        img = rng.normal(100.0, self.noise, (HEIGHT, WIDTH))
        for (x, y), peak in zip(self.star_paths[k].T + self.motion[k], self.peaks):
            renderStar(img, x, y, peak, SIGMA*self.det_bin)
        b = self.det_bin
        return img.reshape(HEIGHT//b, b, WIDTH//b, b).mean(axis=(1, 3)).astype(np.float32)

    def readFrames(self, first, n, step=1, saturation=False):
        """ The frames as the detector reads them. """

        self.reads += list(range(first, first + n))
        frames = np.array([self.frame(k) for k in range(first, first + n)])
        return (frames, np.zeros(frames.shape, dtype=np.uint8)) if saturation else frames

    def starList(self, chunks=None):
        """ The stars of the chunks as the star extraction gives them (the mean positions during the chunk), with the
            first frames of the chunks. """

        star_list, firsts = [], []
        for first in (range(0, self.total_frames - CHUNK + 1, CHUNK) if chunks is None else chunks):
            part = slice(first, first + CHUNK)
            x, y = np.mean(self.star_paths[part], axis=0) + np.mean(self.motion[part], axis=0)[:, None]
            rows = [(yy, xx, 100*p, p, 2.4, 100, 10*p, 0) for xx, yy, p in zip(x, y, self.peaks)]
            star_list.append([constructFFName('XX0001', self.currentFrameTime(first)), rows])
            firsts.append(first)

        return star_list, firsts


def track(sky, first, last, n=1, x0=60.0, y0=50.0, vx=0.15, vy=0.1, error=0.0, seed=3):
    """ A detection which was measured without errors in runs of n frames: its path, moved by the camera.

    Return:
        (cent, truth): The rows of the detection with the columns of the measurements, and the path (x, y) at the
            measurements.
    """

    rng = np.random.RandomState(seed)
    rows, truth = [], []
    for k in range(first, last - n + 1, n):
        f = np.arange(k, k + n)
        mid = np.mean(f)
        path = np.array([x0 + vx*mid, y0 + vy*mid])
        x, y = path + np.mean(sky.motion[f], axis=0) + error*rng.normal(0, 1, 2)
        truth.append(path)
        for ff in f:
            rows.append([ff, x + vx*(ff - mid), y + vy*(ff - mid), 500.0, 100.0, 20.0, 0, mid, x, y, n])

    return np.array(rows, dtype=np.float64), np.array(truth)


def firstRow(sky, frame):
    """ The frame and the time of a row, as MatchedFilterDetection.firstSavedRows gives them. """

    return frame, sky.currentFrameTime(int(frame)) + datetime.timedelta(seconds=(frame - int(frame))/FPS)


def correct(sky, platepar, cents, first_rows=None, **kwargs):
    """ Measure the motion and correct the detections, as the detection does. The first saved rows are the first
        measurements by default. """

    motion = CameraMotion(platepar, CHUNK, FPS, binning=sky.det_bin)
    motion.addStars(*sky.starList())
    detections = [[0.0, 0.0, cent] for cent in cents]
    if first_rows is None:
        first_rows = [firstRow(sky, cent[0, 7]) for cent in cents]
    motion.measure(detections, sky, first_rows, **kwargs)

    return motion, [det[2] for det in motion.correct(detections, first_rows, **kwargs)]


def pointing(sky, first):
    """ The mean offset of the camera during a chunk. """
    return np.mean(sky.motion[first:first + CHUNK], axis=0)


@pytest.mark.parametrize('n', [1, 4])
def test_positions_follow_the_path_without_the_motion(platepar, n):

    # A detection over three chunks, which begins in the second one
    sky = _Sky(platepar, 500, sway(500))
    cent, truth = track(sky, 130, 380, n=n)
    motion, (out,) = correct(sky, platepar, [cent])

    # The rows of the measurements are on the path of the object, moved by the pointing during the chunk of the first
    #   row, whose platepar the detection gets
    rows = mfd.measurementRows(out)
    error = rows[:, 1:3] - truth - pointing(sky, 100)
    before = mfd.measurementRows(cent)[:, 1:3] - truth - pointing(sky, 100)
    assert np.all(np.std(error, axis=0) < 0.03/np.sqrt(n) + 0.005)
    assert np.all(np.abs(np.mean(error, axis=0)) < 0.01)
    assert np.std(before[:, 0]) > (5 if n == 1 else 2)*np.std(error[:, 0])

    # Nothing else is changed, and the given rows are not
    assert np.array_equal(out[:, [0, 3, 4, 5, 6, 7, 10]], cent[:, [0, 3, 4, 5, 6, 7, 10]])
    assert np.array_equal(cent, track(sky, 130, 380, n=n)[0])

    # The rows of the frames are moved with their measurements
    per_frame = mfd.outputRows([[0, 0, out]], True)[0][2]
    path = np.c_[60 + 0.15*per_frame[:, 0], 50 + 0.1*per_frame[:, 0]] + pointing(sky, 100)
    assert np.std(per_frame[:, 1] - path[:, 0]) < 0.06

    # Only the chunks of the detection were read, once each
    assert sorted(sky.reads) == list(range(100, 400))
    summary = motion.summary()
    assert summary['corrected'] == 1
    assert np.allclose(summary['rms_px'], np.std(sky.motion[100:400], axis=0), rtol=0.3)


def test_steady_camera_is_left_as_measured(platepar):

    sky = _Sky(platepar, 300, np.zeros((300, 2)))
    cent, _ = track(sky, 0, 300)
    motion, (out,) = correct(sky, platepar, [cent])
    assert out is cent
    assert motion.summary()['corrected'] == 0


def test_only_the_axis_which_moves_is_corrected(platepar):

    sky = _Sky(platepar, 300, sway(300, x=0.0, y=0.2))
    cent, truth = track(sky, 0, 300)
    _, (out,) = correct(sky, platepar, [cent])
    assert np.array_equal(out[:, 1], cent[:, 1]) and np.array_equal(out[:, 8], cent[:, 8])
    assert np.std(out[:, 9] - truth[:, 1]) < 0.03


def test_too_few_stars(platepar):

    # Without enough stars nothing is measured
    sky = _Sky(platepar, 300, sway(300), n_stars=cm.MIN_STARS - 1)
    cent, _ = track(sky, 0, 300)
    motion, (out,) = correct(sky, platepar, [cent])
    assert out is cent
    assert motion.summary() is None

    # Without stars in one chunk (a cloud), only the rows there are left as they were measured
    sky = _Sky(platepar, 400, sway(400))
    motion = CameraMotion(platepar, CHUNK, FPS)
    star_list, firsts = sky.starList()
    star_list[2] = [star_list[2][0], star_list[2][1][:3]]
    motion.addStars(star_list, firsts)
    cent, truth = track(sky, 0, 400)
    motion.measure([[0, 0, cent]], sky, [firstRow(sky, 0)])
    out = motion.correct([[0, 0, cent]], [firstRow(sky, 0)])[0][2]
    cloud = (cent[:, 0] >= 200) & (cent[:, 0] < 300)
    assert np.array_equal(out[cloud], cent[cloud])
    assert np.std(out[~cloud, 8] - truth[~cloud, 0]) < 0.03


def test_frames_next_to_the_chunks(platepar):

    # The frames after the last whole chunk have no stars of their own, those of the last chunk are followed on
    sky = _Sky(platepar, 260, sway(260))
    cent, truth = track(sky, 110, 260)
    _, (out,) = correct(sky, platepar, [cent])
    assert np.std(out[:, 8] - truth[:, 0]) < 0.03
    assert max(sky.reads) == 259


def test_gap_in_the_recording(platepar):

    # The sky moves on in the 2 s which are missing within the first chunk (by more than the PSF)
    sky = _Sky(platepar, 200, sway(200), gap=(60, 2.0))
    assert np.hypot(*(sky.star_paths[60] - sky.star_paths[59])[:, 0]) > 0.2
    cent, truth = track(sky, 0, 200)
    _, (out,) = correct(sky, platepar, [cent])
    assert np.std(out[:, 8] - truth[:, 0]) < 0.03


def test_binned_frames(platepar):

    # The positions of the stars and of the detections are those of the full image
    sky = _Sky(platepar, 200, sway(200, x=0.8, y=0.4), binning=2, noise=2.0)
    cent, truth = track(sky, 0, 200)
    motion, (out,) = correct(sky, platepar, [cent])
    assert np.std(out[:, 8] - truth[:, 0]) < 0.08
    assert np.allclose(motion.summary()['rms_px'], np.std(sky.motion, axis=0), rtol=0.3)


def test_published_part_of_a_track(platepar):

    # The rows from frame 200 on are saved, with the stars of the chunks from there: the positions are relative to the
    #   pointing during the first of these chunks
    sky = _Sky(platepar, 400, sway(400))
    cent, truth = track(sky, 40, 390)
    _, (out,) = correct(sky, platepar, [cent], first_rows=[firstRow(sky, 200)], references=[200, 300])
    error = out[:, 8:10] - truth - pointing(sky, 200)
    assert np.all(np.std(error, axis=0) < 0.03) and np.all(np.abs(np.mean(error, axis=0)) < 0.01)


@pytest.mark.parametrize('first, expected', [(0, 0), (99, 0), (100.4, 100), (100.6, 100), (199.5, 100), (399, 300)])
@pytest.mark.parametrize('chunk_images', [False, True])
def test_reference_is_the_chunk_of_the_recalibration(platepar, first, expected, chunk_images):
    """ The chunk whose middle is nearest to the first row, as in ApplyRecalibrate. """

    sky = _Sky(platepar, 400, np.zeros((400, 2)))
    motion = CameraMotion(platepar, CHUNK, FPS, chunk_images=chunk_images)
    motion.addStars(*sky.starList())
    assert motion.referenceChunk(firstRow(sky, first)) == expected


@pytest.mark.parametrize('chunk_images, frame, references, expected', [
    (False, 90, None, 100), (True, 90, None, 0), (False, 30, None, 0), (True, 90, [100], 100), (True, 150, None, 100)])
def test_reference_with_missing_frames(platepar, chunk_images, frame, references, expected):
    """ Two seconds are missing before frame 60, so frame 90 is nearer in time to the middle of the second chunk (which
        the recalibration computes from the time in its name and the frame rate). A detection which is named after the
        image of the chunk with its first row gets the platepar of this chunk, if it has stars. """

    sky = _Sky(platepar, 300, np.zeros((300, 2)), gap=(60, 2.0))
    motion = CameraMotion(platepar, CHUNK, FPS, chunk_images=chunk_images)
    star_list, firsts = sky.starList()
    motion.addStars(star_list, firsts)
    row = firstRow(sky, frame)
    assert motion.referenceChunk(row, references=references) == expected

    # The same as the recalibration of a detection without a chunk image
    if not chunk_images:
        middles = {name: getMiddleTimeFF(name, FPS, ff_frames=CHUNK, dt_obj=True) for name, _ in star_list}
        name = constructFFName('XX0001', row[1])
        rows = [[(row[1] - filenameToDatetime(name)).total_seconds()*FPS, 0, 0]]
        saved_time = ftpMatchTimes([[name, 1, 0, 0, rows]], [FPS], middles)[name]
        nearest = min(middles, key=lambda key: abs((saved_time - middles[key]).total_seconds()))
        assert [entry[0] for entry in star_list].index(nearest) == firsts.index(expected)


@pytest.mark.parametrize('per_frame_rows, begin, shutter, expected', [
    (False, None, False, 100.5), (True, None, False, 99), (False, 150, False, 152.5), (True, 150, False, 150),
    (True, None, True, 99.5), (False, 500, False, 100.5)])
def test_first_saved_row(platepar, config, monkeypatch, per_frame_rows, begin, shutter, expected):
    """ The platepar of a detection is chosen by its first saved row: the middle of the first measurement of frames
        99 to 102 is in the chunk which begins at frame 100, also if the first frame is not. """

    def _shutter(detections, img_handle, config):
        """ A rolling shutter which reads the row half a frame later. """
        for det in detections:
            det[2][:, 0] += 0.5
        return detections

    config.mf_per_frame_rows = per_frame_rows
    if shutter:
        monkeypatch.setattr(mfd, 'correctRollingShutter', _shutter)
    sky = _Sky(platepar, 300, np.zeros((300, 2)))
    cent, _ = track(sky, 99, 240, n=4)
    before = cent.copy()
    ((frame, time),) = mfd.firstSavedRows([[0, 0, cent]], sky, config, begin=begin)
    assert frame == expected
    assert abs((time - firstRow(sky, expected)[1]).total_seconds()) < 1e-5

    # The detection itself is not changed
    assert np.array_equal(cent, before)


@pytest.mark.parametrize('per_frame_rows', [False, True])
@pytest.mark.parametrize('image_fps, table', [(FPS, False), (1.0, True)])
def test_time_of_the_first_row_is_the_saved_one(platepar, config, tmp_path, image_fps, table, per_frame_rows):
    """ The time by which the platepar of a detection is chosen is the one which is read from the saved file, with
        missing frames, and for images with their own times, in which the rows of the rolling shutter are read at the
        rate of the camera and not at the one of the images. """

    config.fps, config.mf_per_frame_rows = FPS, per_frame_rows
    config.deinterlace_order, config.rolling_shutter_readout = -1, 0.032
    config.height, config.width = HEIGHT, WIDTH
    sky = _Sky(platepar, 300, np.zeros((300, 2)))
    sky.fps, sky.seconds = image_fps, np.arange(300)/image_fps
    sky.seconds[99:] += 1.2
    if table:
        sky.frame_time_table = {k: sky.currentFrameTime(k) for k in range(300)}
    cent, _ = track(sky, 98, 240, n=3)
    detections = [[0, 0, cent]]
    ((frame, time),) = mfd.firstSavedRows(detections, sky, config)
    assert frame != int(frame)

    # Save the detection, and read the time of its first row as the recalibration does
    rows = mfd.correctRollingShutter(mfd.outputRows(detections, per_frame_rows), sky, config)
    _, _, name = saveResultsFrameInterface([], rows, sky, config, chunk_frames=CHUNK, output_dir=str(tmp_path),
                                           write_empty=False)
    meteors = readFTPdetectinfo(str(tmp_path), name, ret_input_format=True)[2]
    saved_fps = readFTPdetectinfo(str(tmp_path), name)[0][4]
    (saved,) = ftpMatchTimes(meteors, [saved_fps], {}).values()
    assert abs((time - saved).total_seconds()) < 1e-3


def test_positions_refer_to_the_chunk_of_the_first_saved_row(platepar, config):
    """ The positions of a detection whose first measurement begins just before a chunk are relative to the pointing
        during this chunk, whose platepar it gets. """

    # The camera points half a pixel to the side during the chunk before
    motion = sway(300)
    motion[:100, 0] += 0.5
    sky = _Sky(platepar, 300, motion)
    cent, truth = track(sky, 99, 240, n=4)
    _, (out,) = correct(sky, platepar, [cent], first_rows=mfd.firstSavedRows([[0, 0, cent]], sky, config))
    error = out[::4, 8:10] - truth
    assert np.all(np.abs(np.mean(error - pointing(sky, 100), axis=0)) < 0.01)
    assert np.abs(np.mean(error[:, 0]) - pointing(sky, 0)[0]) > 0.4


def test_errors_of_the_star_positions_do_not_add_up(platepar, monkeypatch):
    """ The mean position of a star is wrong by a few hundredths of a pixel, depending on where in a pixel the star is.
        Over a long detection of a steady camera these errors must not add up to a drift, and nothing is corrected. """

    n_chunks, rng = 30, np.random.RandomState(7)
    motion = CameraMotion(platepar, CHUNK, FPS)
    monkeypatch.setattr(CameraMotion, 'skyMotion', lambda self, x, y, jd1, jd2: np.zeros((len(x), 2)))
    stars = rng.uniform(20, 220, (40, 2))
    for k in range(n_chunks):

        # Every chunk has other stars in part, and noise of 0.01 px in the offsets of its frames
        positions = (stars + rng.normal(0, 0.03, stars.shape))[rng.permutation(40)[:34]]
        motion.stars[k*CHUNK] = np.zeros((34, 8))
        motion.begins[k*CHUNK] = BEGIN + datetime.timedelta(seconds=k*CHUNK/FPS)
        motion.chunks[k*CHUNK] = cm.ChunkMotion(k*CHUNK, rng.normal(0, 0.01, (CHUNK, 2)),
                                                np.full((CHUNK, 2), 0.01), 0.0, positions)

    offsets, _, errors = motion.offsetsFrom(0, np.arange(n_chunks*CHUNK))
    drift = np.mean(offsets[-5*CHUNK:], axis=0)
    assert np.all(np.abs(drift) < 0.02)
    assert np.allclose(errors[-1], 0.03*np.sqrt(2.0/29), rtol=0.4)
    assert np.array_equal(errors[0], [0, 0])

    sky = types.SimpleNamespace(motion=np.zeros((n_chunks*CHUNK, 2)))
    cent, _ = track(sky, 0, n_chunks*CHUNK)
    assert motion.correct([[0, 0, cent]], [(0, BEGIN)])[0][2] is cent


@pytest.mark.parametrize('n_measurements, photometry', [(5, False), (5, True), (2, True), (1, True)])
def test_frames_at_the_ends_of_a_detection(platepar, monkeypatch, n_measurements, photometry):
    """ The positions of the frames before the middle of the first measurement and after the one of the last are
        extrapolated from the measurements, so after the correction they have to be those which the corrected
        measurements give, also in frames with photometry only. """

    # Measurements of 10 frames of an object, and the same shifted by the motion of the camera
    rng, n_frames = np.random.RandomState(5), 10
    cent = np.zeros((n_measurements, 8 + 2*n_frames))
    cent[:, 0] = 24.5 + n_frames*np.arange(n_measurements)
    cent[:, 1], cent[:, 2] = 50 + 0.4*cent[:, 0], 80 - 0.2*cent[:, 0]
    cent[:, 3:7], cent[:, 7], cent[:, 8:8 + n_frames] = [500, 100, 9, 0], n_frames, 500
    shifts = rng.uniform(-1, 1, (n_measurements, 2))
    shifted = cent.copy()
    shifted[:, 1:3] += shifts

    # The photometry starts before the first measurement and ends after the last one
    phot = None
    if photometry:
        frames = np.arange(5, 40 + n_frames*n_measurements)
        phot = frames, np.full(len(frames), 500.0), np.zeros(len(frames)), np.full(len(frames), 60.0)

    motion = CameraMotion(platepar, CHUNK, FPS)
    motion.chunks[0] = cm.ChunkMotion(0, np.zeros((CHUNK, 2)), np.zeros((CHUNK, 2)), 0.0, np.zeros((10, 2)))
    monkeypatch.setattr(CameraMotion, 'referenceChunk', lambda self, first_row, references=None: 0)
    monkeypatch.setattr(CameraMotion, 'measurementShifts', lambda self, reference, frames: shifts)
    rows = mfd.perFrameRows(shifted, n_frames, phot)
    out = motion.correct([[0, 0, rows]], [(rows[0, 0], BEGIN)])[0][2]
    assert np.allclose(out, mfd.perFrameRows(cent, n_frames, phot), atol=1e-9, equal_nan=True)
    assert not np.allclose(out[:, 1:3], rows[:, 1:3], atol=1e-3)


def test_outliers_and_missing_stars():
    """ The common offset with stars which are missing in some frames, an object which crosses a star, and a star which
        doesn't move with the others. """

    rng = np.random.RandomState(2)
    truth = sway(200)[:, 0]
    offsets = truth[:, None] + rng.uniform(-0.5, 0.5, 30) + rng.normal(0, 0.05, (200, 30))
    offsets[50:90, :5] = np.nan
    offsets[120:125, 7] += 3.0
    offsets[:, 9] = np.linspace(-1, 1, 200)
    offsets[150] = np.nan

    common, errors, means = cm.commonOffset(offsets)
    assert np.isnan(common[150]) and np.isnan(errors[150])
    ok = np.arange(200) != 150
    difference = common[ok] - truth[ok]
    assert np.std(difference) < 1.3*0.05/np.sqrt(29)
    assert np.std(difference) == pytest.approx(np.mean(errors[ok]), rel=0.25)

    # The mean positions of the stars relative to each other
    assert np.std(means[10:] - np.nanmean(offsets[:, 10:] - truth[:, None], axis=0)) < 0.01


### In the detection ###

def test_detection_without_the_correction(config, platepar):
    """ No correction without the option, the platepar or the chunks of the stars, nor with smoothed positions. """

    handle = types.SimpleNamespace(chunk_frames=CHUNK, fps=FPS)
    config.mf_camera_motion, config.mf_smooth_frames = True, 0
    assert isinstance(mfd.newCameraMotion(handle, config, platepar), CameraMotion)
    assert mfd.newCameraMotion(handle, config, None) is None
    assert mfd.newCameraMotion(types.SimpleNamespace(), config, platepar) is None
    config.mf_smooth_frames = 32
    assert mfd.newCameraMotion(handle, config, platepar) is None
    config.mf_camera_motion, config.mf_smooth_frames = False, 0
    assert mfd.newCameraMotion(handle, config, platepar) is None


def test_failure_leaves_the_detections_as_they_were(platepar, config, monkeypatch):

    sky = _Sky(platepar, 200, sway(200))
    cent, _ = track(sky, 0, 200)
    detections = [[0.0, 0.0, cent]]
    motion = CameraMotion(platepar, CHUNK, FPS)

    def fail(*args, **kwargs):
        raise ValueError('no frames')

    monkeypatch.setattr(sky, 'readFrames', fail)
    mfd.measureCameraMotion(motion, detections, sky, *sky.starList(), img_handle=sky, config=config)
    out = mfd.correctCameraMotion(motion, detections, sky, config)
    assert out[0][2] is cent
    monkeypatch.setattr(motion, 'correct', fail)
    assert mfd.correctCameraMotion(motion, detections, sky, config) is detections


class _SwayingHandle(_GrowingHandle):
    """ The synthetic input of the tests of the matched filter, seen by a camera which sways: the stars and the objects
        are moved by the offset of the camera in every frame. """

    def __init__(self, objects, n_frames, motion):
        """ An input of n_frames frames, none written yet (see _GrowingHandle).

        Arguments:
            objects: [list] The moving objects (see linearObject), as a steady camera would see them.
            n_frames: [int] Number of frames.
            motion: [ndarray] Offsets of the camera (dx, dy) in every frame (px).
        """

        def seen(obj):
            """ The object with its positions in the image. """
            frames = np.arange(n_frames)
            return dict(obj, pos=lambda f: tuple(v + np.interp(f, frames, motion[:, i])
                                                 for i, v in enumerate(obj['pos'](f))))

        super(_SwayingHandle, self).__init__([seen(obj) for obj in objects], n_frames, n_stars=0)
        self.motion = motion
        self.total_fr_chunks = n_frames//self.chunk_frames

        # Stars on a grid with random offsets, so that they are alone in their patches
        rng = np.random.RandomState(4)
        grid = [(x, y) for x in (18, 48, 78, 108) for y in (18, 48, 78, 108)]
        self.positions = np.array(grid) + rng.uniform(-2, 2, (16, 2))
        self.peaks = NOISE*rng.uniform(8, 25, 16)

    def loadFrame(self, avepixel=False):
        """ The current frame, with the stars where the camera sees them. """

        self.stars = np.zeros((SIZE, SIZE))
        for (x, y), peak in zip(self.positions + self.motion[self.current_frame], self.peaks):
            renderStar(self.stars, x, y, peak, PSF_SIGMA)

        return super(_SwayingHandle, self).loadFrame(avepixel)

    def starList(self, img_handle=None, config=None, chunk_range=None, **kwargs):
        """ The stars of the chunks, in place of the star extraction. """

        chunks = range(self.total_fr_chunks) if chunk_range is None else range(*chunk_range)
        entries = []
        for first in [c*self.chunk_frames for c in chunks]:
            xy = self.positions + np.mean(self.motion[first:first + self.chunk_frames], axis=0)
            entries.append([constructFFName('XX0001', self.currentFrameTime(frame_no=first, dt_obj=True)),
                            [(y, x, 2*np.pi*p, p, 2.355, SKY, p/NOISE*10, 0) for (x, y), p in zip(xy, self.peaks)]])

        return entries


@pytest.mark.parametrize('mode', ['whole', 'segments', 'live'])
def test_detections_of_a_swaying_camera(config, platepar, monkeypatch, mode):
    """ The detections of an input searched whole, in segments and live follow the path of the object, not the motion of
        the camera: their rows are relative to the pointing during the chunk whose platepar they get. """

    n_frames = 1024
    obj = linearObject(10.0, 14, 33, 0.15, 0.0, 70, 700)
    motion = sway(n_frames, x=0.4, y=0.2)
    handle = _SwayingHandle([obj], n_frames, motion)

    # The stars stand still in these frames, and there is no sky for the cloud filter
    monkeypatch.setattr(CameraMotion, 'skyMotion', lambda self, x, y, jd1, jd2: np.zeros((len(x), 2)))
    monkeypatch.setattr(mfd, 'extractStarsFrameInterface', handle.starList)
    monkeypatch.setattr(mfd, 'LIVE_STAR_WORKERS', 0)
    config.mf_cloud_filter = False
    config.ff_min_stars = 5

    # The detections, each with the first frame it is saved from
    if mode == 'live':
        _, pieces = runLive(handle, config, piece_frames=512, platepar=platepar)
        found = [(piece.first_frame, det[2]) for piece in pieces for det in piece.detections]
        summaries = [piece.summary['camera_motion'] for piece in pieces]
        assert len(found) == 2
    else:

        # All frames are there
        handle.write(n_frames)
        handle.live = False
        if mode == 'whole':
            detections, detector = mfd.detectMatchedFilter(handle, config, star_list=handle.starList(),
                                                           platepar=platepar, return_detector=True)
        else:
            _, detections, detector, _ = mfd.detectMatchedFilterSegments(handle, config, 640, platepar=platepar)
        found = [(0, det[2]) for det in detections]
        summaries = [detector.summary()['camera_motion']]
        assert len(found) == 1

    for begin, rows in found:
        assert rows[-1, 0] - rows[0, 0] > 170

        # The errors relative to the pointing during the chunk of the first row (without the correction 0.22 px in x)
        first = int(max(rows[0, 0], begin))//handle.chunk_frames*handle.chunk_frames
        reference = np.mean(motion[first:first + handle.chunk_frames], axis=0)
        error = rows[:, 1:3] - np.array([obj['pos'](f) for f in rows[:, 0]]) - reference
        assert np.all(np.std(error, axis=0) < 0.1)
        assert np.all(np.abs(np.mean(error, axis=0)) < 0.03)

    # The motion is in the summary
    for summary in summaries:
        assert summary['corrected'] == 1
        assert np.allclose(summary['rms_px'], [0.4, 0.2], rtol=0.35)
