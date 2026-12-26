""" The motion of the camera from frame to frame, from the stars.

A camera whose mount sways, e.g. in the wind, moves by up to a pixel or more from one frame to the next. The platepar is
recalibrated on the stars of a chunk of averaged frames, so it is right for the mean pointing during the chunk, but an
object is measured in single frames (or in the mean of a few), and its positions follow every motion of the camera. The
stars follow it as well, all of them by the same amount:

    1. The brightest stars of a chunk are followed through its frames, with a fit of the PSF in every frame.
    2. The motion of the sky, which is known from the platepar, is taken off, and the mean offset of all stars in a
       frame is the offset of the camera in that frame from its mean pointing during the chunk.
    3. The mean positions of the stars which two chunks have in common give the shift of the pointing between them.
       Every chunk is compared directly with the one which the positions refer to, so that the errors don't add up from
       chunk to chunk.

The positions of a detection are corrected with the offsets in its frames from the pointing during the chunk whose
platepar it gets in the recalibration. A camera which stands still is recognized by an offset which is not clearly
larger than its error, and its detections are left exactly as they were measured.
"""

from __future__ import print_function, division, absolute_import

import collections
import math
import warnings

import numpy as np

import numba
from scipy.spatial import cKDTree

from RMS.Astrometry.ApplyAstrometry import raDecToXYPP, xyToRaDecPP
from RMS.Astrometry.Conversions import datetime2JD, jd2Date
from RMS.Formats.FFfile import filenameToDatetime
from RMS.Routines.MatchedFilterKernels import fitMovingPSF


# The number of stars which are followed, the brightest ones of a chunk (more hardly improve the mean, as they are
#   fainter), and the smallest number of stars which give the offset of a frame
MAX_STARS = 40
MIN_STARS = 8

# A star is used if it was measured in at least this fraction of the frames of its chunk
MIN_MEASURED_FRACTION = 0.8

# The smallest scatter of a star which its weight is computed with (px), so that a few very bright stars don't make up
#   the whole mean
MIN_SCATTER = 0.02

# The measurements of a star more than this many times its scatter from the other stars are left out, e.g. where an
#   object is in front of it
OUTLIER_SCATTER = 3.5

# The offsets have to be this many times larger than their errors (both RMS over the measurements of a detection) to be
#   a motion of the camera. Smaller ones are mostly the errors of the stars, which would only add noise
MIN_SIGNIFICANCE = 2.0

# The largest distance of a star from where it is expected in another chunk (px)
MATCH_RADIUS = 2.0

# The number of frames which are read at once, to limit the memory
READ_FRAMES = 32


# The motion of the camera during a chunk: the first frame which was measured, the offsets (dx, dy) in the frames from
#   the mean pointing during the chunk (px, NaN where they are not known) and their errors, the mean time of the chunk
#   (Julian date), and the mean positions of its stars at that time
ChunkMotion = collections.namedtuple('ChunkMotion', ['first', 'offsets', 'errors', 'jd', 'positions'])


@numba.njit(parallel=True, cache=True)
def followStars(frames, skip, x, y, sigma, radius):
    """ Fit the positions of stars in every frame.

    Arguments:
        frames: [ndarray] float32 frames, shape (n_frames, height, width).
        skip: [ndarray] uint8 mask of the pixels which are left out (saturated), same shape as frames.
        x, y: [ndarray] Expected positions of the stars (px), shape (n_frames, n_stars).
        sigma: [float] PSF sigma (px).
        radius: [int] Half size of the fitted patch (px).

    Return:
        [ndarray] Offsets (dx, dy) of the stars from their expected positions (px), shape (n_frames, n_stars, 2), NaN
            where a star was not measured.
    """

    n_frames, n_stars = x.shape
    height, width = frames.shape[1:]
    offsets = np.full((n_frames, n_stars, 2), np.nan)
    dt = np.zeros(1)

    for k in numba.prange(n_frames):
        for j in range(n_stars):

            # The whole patch has to be in the image
            xp, yp = x[k, j], y[k, j]
            if (xp < radius) or (yp < radius) or (xp > width - 1 - radius) or (yp > height - 1 - radius):
                continue

            # A star which is not well above the noise of the frame is not measured (the fit could be of the noise)
            fit = fitMovingPSF(frames[k:k + 1], skip[k:k + 1], xp, yp, dt, 0.0, 0.0, sigma, radius)
            if np.isfinite(fit[0]) and (fit[2] > 4*fit[6]):
                offsets[k, j, 0] = fit[0] - xp
                offsets[k, j, 1] = fit[1] - yp

    return offsets


def commonOffset(offsets):
    """ The offset which all stars have in common in every frame: the mean of the stars, weighted by their scatter.
        Every star is taken relative to its own mean, so the errors of the expected positions don't matter.

    Arguments:
        offsets: [ndarray] Offsets of the stars along one axis (px), shape (n_frames, n_stars), NaN where a star was
            not measured.

    Return:
        (common, errors, means): [tuple of ndarrays]
            - common: Common offset in every frame, NaN with fewer than MIN_STARS stars.
            - errors: Error of the common offset in every frame.
            - means: Mean offset of every star, without the common offset.
    """

    # Frames without any star have no median, which numpy warns about
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', category=RuntimeWarning)

        # Start with the medians, which a few outliers don't change
        means = np.nanmedian(offsets, axis=0)
        common = np.nanmedian(offsets - means, axis=1)

        for _ in range(3):

            # The scatter of every star around the common offset is its error in a frame
            residuals = offsets - means - common[:, None]
            scatter = np.maximum(1.4826*np.nanmedian(np.abs(residuals), axis=0), MIN_SCATTER)
            weights = 1.0/scatter**2
            used = np.abs(residuals) <= OUTLIER_SCATTER*scatter

            # The mean of a star over the frames in which it was measured, without the common offset of these frames,
            #   and then the common offset of the frames, without the means of the stars
            means = np.nanmean(np.where(used, offsets - common[:, None], np.nan), axis=0)
            total = np.sum(used*weights, axis=1)
            enough = np.sum(used, axis=1) >= MIN_STARS
            total[~enough] = np.nan
            common = np.sum(np.where(used, offsets - means, 0.0)*weights, axis=1)/total

    return common, 1.0/np.sqrt(total), means


def shiftsOfFrames(frames, middles, shifts):
    """ The shifts of single frames from those of the measurements, in the same way as the positions of the frames are
        computed from the positions of the measurements (see MatchedFilterDetection.perFrameRows): interpolated between
        the measurements, and extrapolated beyond them with the slope at the ends. The corrected positions of the
        frames are then those which the corrected measurements give.

    Arguments:
        frames: [ndarray] The frames.
        middles: [ndarray] Middle frames of the measurements, sorted.
        shifts: [ndarray] Shifts of the measurements along one axis (px).

    Return:
        [ndarray] Shifts of the frames along the axis (px).
    """

    result = np.interp(frames, middles, shifts)
    if len(middles) > 1:
        slopes = np.diff(shifts)/np.diff(middles)
        result += np.minimum(frames - middles[0], 0)*slopes[0] + np.maximum(frames - middles[-1], 0)*slopes[-1]

    return result


class CameraMotion(object):
    def __init__(self, platepar, chunk_frames, fps, binning=1, chunk_images=False):
        """ The motion of the camera during the chunks of an input, measured where the detections need it.

        Arguments:
            platepar: [Platepar] Platepar of the camera, for the motion of the sky.
            chunk_frames: [int] Number of frames in a chunk of the star extraction.
            fps: [float] Frame rate.

        Keyword arguments:
            binning: [int] Binning of the frames of the detection. The motion is measured in binned pixels, while the
                positions of the stars and of the detections are not binned. 1 by default.
            chunk_images: [bool] The images of the chunks are saved, and the detections are named after them (see
                referenceChunk). False by default.
        """

        self.platepar = platepar
        self.chunk_frames = int(chunk_frames)
        self.fps = float(fps)
        self.binning = int(binning)
        self.chunk_images = chunk_images

        # The stars of the chunks, the times of the chunks in their names and the motion measured during them (None if
        #   it can't be), by the first frame of the chunk
        self.stars = {}
        self.begins = {}
        self.chunks = {}

        # The number of corrected detections and the chunks which their offsets are from (see correct), and the time
        #   of the processing (s)
        self.corrected = 0
        self.used_chunks = set()
        self.seconds = 0.0


    def addStars(self, star_list, first_frames):
        """ Add the stars of the chunks which were not added yet.

        Arguments:
            star_list: [list] Stars of the chunks, [ff_name, [(y, x, intensity, amplitude, fwhm, background, snr,
                saturated), ...]] per chunk (see extractStarsFrameInterface).
            first_frames: [list] First frame of every chunk, negative if it is not known (see
                SkyQuality.chunkFirstFrames).
        """

        for entry, first in zip(star_list, first_frames):
            if (first >= 0) and (int(first) not in self.stars) and len(entry[1]):
                self.stars[int(first)] = np.array([row[:8] for row in entry[1]], dtype=np.float64)
                self.begins[int(first)] = filenameToDatetime(entry[0])


    ### The chunks which a detection needs ###

    def chunkOf(self, frames):
        """ The chunk whose stars give the offsets in the frames: the chunk which a frame is in, or the one next to a
            frame which is in none (e.g. at the end of the input), if it is less than a chunk away.

        Arguments:
            frames: [ndarray] Frames.

        Return:
            [ndarray] First frame of the chunk of every frame, -1 where there is none.
        """

        frames = np.asarray(frames)
        firsts = np.array(sorted(self.stars), dtype=np.int64)
        if len(firsts) == 0:
            return np.full(frames.shape, -1, dtype=np.int64)

        # The last chunk which begins at or before the frame, and the first one for the frames before all chunks
        chunk = firsts[np.maximum(np.searchsorted(firsts, frames, side='right') - 1, 0)]
        near = (frames >= chunk - self.chunk_frames) & (frames < chunk + 2*self.chunk_frames)

        return np.where(near, chunk, -1)


    def referenceChunk(self, first_row, references=None):
        """ The chunk whose platepar a detection gets in the recalibration: the one which contains its first row if the
            detection is named after the image of the chunk, and otherwise the one whose middle is nearest in time to
            its first row. They differ if frames are missing in the chunk. The chunks are matched as in
            ApplyRecalibrate.ftpMatchTimes, by the times in their names.

        Arguments:
            first_row: [tuple] Frame [float] and time [datetime] of the first row which is saved of the detection.

        Keyword arguments:
            references: [list] First frames of the chunks which are saved with the detection. None by default (all).

        Return:
            [int] First frame of the chunk, None without chunks.
        """

        firsts = np.array(sorted(self.stars if references is None else references), dtype=np.int64)
        if len(firsts) == 0:
            return None

        # The chunk which contains the first row
        frame, time = first_row
        inside = firsts[(firsts <= frame) & (frame < firsts + self.chunk_frames)]
        if self.chunk_images and len(inside):
            return int(inside[-1])

        # The chunk whose middle is nearest in time
        half = self.chunk_frames/2.0/self.fps
        distances = [abs((time - self.begins[first]).total_seconds() - half) for first in firsts]

        return int(firsts[np.argmin(distances)])


    @staticmethod
    def measurementFrames(cent):
        """ The measurements which the rows of a detection are from, and their frames.

        Arguments:
            cent: [ndarray] Rows of every frame of a detection, with the columns of the measurements (see
                MatchedFilterDetection.perFrameRows).

        Return:
            (middles, frames): [tuple] The middle frame of every measurement [ndarray], and its frames [list of
                ndarrays].
        """

        known = np.isfinite(cent[:, 7])
        middles, index = np.unique(cent[known, 7], return_index=True)
        n_frames = np.round(cent[known, 10][index]).astype(int)

        return middles, [np.round(middle - (n - 1)/2.0 + np.arange(n)).astype(np.int64)
                         for middle, n in zip(middles, n_frames)]


    ### The motion during a chunk ###

    def measure(self, detections, detector, first_rows, references=None):
        """ Measure the motion of the camera during the chunks which the detections need: those of their frames, and the
            one whose platepar they get. The frames are read again, so for an input which is read in segments this is
            done while the segment of the detections is in memory.

        Arguments:
            detections: [list] Detections as [rho, theta, centroids], the centroids with the columns of the
                measurements.
            detector: [MatchedFilterDetector] The detector, which reads and calibrates the frames.
            first_rows: [list] Frame and time of the first row which is saved of every detection (see referenceChunk).

        Keyword arguments:
            references: [list] As for referenceChunk.
        """

        # The first and the last frame which are needed with the stars of every chunk
        total_frames = detector.img_handle.total_frames
        needed = collections.defaultdict(list)
        for (_, _, cent), first_row in zip(detections, first_rows):
            _, frames = self.measurementFrames(cent)
            if not frames:
                continue
            frames = np.concatenate(frames)
            frames = frames[(frames >= 0) & (frames < total_frames)]
            chunks = self.chunkOf(frames)
            for first in np.unique(chunks[chunks >= 0]):
                needed[int(first)] += [int(np.min(frames[chunks == first])), int(np.max(frames[chunks == first]))]

            # The mean pointing during the chunk whose platepar the detection gets
            reference = self.referenceChunk(first_row, references=references)
            if reference in self.stars:
                needed[reference].append(reference)

        # The stars are followed through the whole chunk, and through the needed frames next to it
        for first in sorted(needed):
            lo = min(needed[first] + [first])
            hi = min(max(needed[first] + [first + self.chunk_frames - 1]) + 1, total_frames)

            # Measured already, e.g. for the detections of an earlier segment
            if first in self.chunks:
                done = self.chunks[first]
                if (done is None) or ((lo >= done.first) and (hi <= done.first + len(done.offsets))):
                    continue
            self.chunks[first] = self.measureChunk(first, lo, hi, detector)


    def measureChunk(self, first, lo, hi, detector):
        """ Follow the brightest stars of a chunk, for the offsets of the camera in its frames.

        Arguments:
            first: [int] First frame of the chunk.
            lo, hi: [int] The first measured frame, and the frame after the last one.
            detector: [MatchedFilterDetector] The detector, which reads and calibrates the frames.

        Return:
            [ChunkMotion] The motion, None without enough stars.
        """

        # The patch around a star has to hold its PSF and the motion of the camera
        sigma = detector.psf_sigma
        if sigma is None:
            return None
        radius = int(math.ceil(3*sigma + 1)) + 1

        # The brightest stars which are not saturated, away from the edge of the image, and alone in their patch
        stars = self.stars[first]
        x, y = self.toBinned(stars[:, 1]), self.toBinned(stars[:, 0])
        distances = cKDTree(np.c_[x, y]).query(np.c_[x, y], k=2)[0][:, 1]
        margin = 2*radius
        good = (stars[:, 7] == 0) & (distances > 2*radius) & (x > margin) & (x < detector.width - margin) \
            & (y > margin) & (y < detector.height - margin)
        index = np.nonzero(good)[0]
        index = index[np.argsort(-stars[index, 6], kind='stable')][:MAX_STARS]
        if len(index) < MIN_STARS:
            return None
        x, y = x[index], y[index]

        # The times of the frames relative to the first frame of the chunk (s), with the gaps of the recording. The
        #   positions of the stars are those in the middle of the chunk
        begin = detector.img_handle.currentFrameTime(frame_no=first, dt_obj=True)
        seconds = np.array([(detector.img_handle.currentFrameTime(frame_no=f, dt_obj=True) - begin).total_seconds()
                            for f in range(lo, hi)])
        in_chunk = (np.arange(lo, hi) >= first) & (np.arange(lo, hi) < first + self.chunk_frames)
        middle = float(np.mean(seconds[in_chunk]))
        jd = datetime2JD(begin.replace(tzinfo=None)) + middle/86400.0

        # Where the sky moves the stars in every frame. The motion is linear over the time of a chunk
        half = max(float(np.ptp(seconds))/2, 0.5)
        velocity = (self.skyMotion(x, y, jd, jd + half/86400.0) - self.skyMotion(x, y, jd, jd - half/86400.0))/(2*half)
        x_frames = x + velocity[:, 0]*(seconds - middle)[:, None]
        y_frames = y + velocity[:, 1]*(seconds - middle)[:, None]

        # Fit the stars in all frames
        offsets = np.full((hi - lo, len(x), 2), np.nan)
        for k in range(0, hi - lo, READ_FRAMES):
            part = slice(k, min(k + READ_FRAMES, hi - lo))
            frames, saturated = detector.readFrames(lo + k, part.stop - k, saturation=True)
            offsets[part] = followStars(frames, saturated, x_frames[part], y_frames[part], float(sigma), radius)

        # Only the stars which are measured in most of the frames of the chunk are used
        used = np.mean(np.isfinite(offsets[in_chunk, :, 0]), axis=0) >= MIN_MEASURED_FRACTION
        if np.sum(used) < MIN_STARS:
            return None
        offsets, positions = offsets[:, used], np.c_[x, y][used]

        # The offset which the stars have in common, relative to its mean during the chunk, and the mean positions of
        #   the stars
        common, errors = np.zeros((hi - lo, 2)), np.zeros((hi - lo, 2))
        for i in range(2):
            common[:, i], errors[:, i], means = commonOffset(offsets[:, :, i])
            known = in_chunk & np.isfinite(common[:, i])
            if not np.any(known):
                return None
            mean = np.mean(common[known, i])
            common[:, i] -= mean
            positions[:, i] += means + mean

        return ChunkMotion(lo, common, errors, jd, positions)


    def toBinned(self, x):
        """ Convert image coordinates to the pixels of the binned frames (pixel centres are whole numbers in both). """

        return (np.asarray(x, dtype=np.float64) - (self.binning - 1)/2.0)/self.binning


    def skyMotion(self, x, y, jd1, jd2):
        """ How far the motion of the sky moves stars in the image between two times.

        Arguments:
            x, y: [ndarray] Positions of the stars at the first time (px, binned).
            jd1, jd2: [float] The times (Julian date).

        Return:
            [ndarray] The motion (dx, dy) of every star (px, binned).
        """

        # The equatorial coordinates of the stars, from their positions at the first time
        x, y = np.asarray(x)*self.binning + (self.binning - 1)/2.0, np.asarray(y)*self.binning + (self.binning - 1)/2.0
        _, ra, dec, _ = xyToRaDecPP([jd2Date(jd1)]*len(x), x, y, np.ones(len(x)), self.platepar,
                                    extinction_correction=False)

        # The difference of their computed positions at both times
        x1, y1 = raDecToXYPP(np.array(ra), np.array(dec), jd1, self.platepar)
        x2, y2 = raDecToXYPP(np.array(ra), np.array(dec), jd2, self.platepar)

        return np.c_[x2 - x1, y2 - y1]/float(self.binning)


    def pointingShift(self, first1, first2):
        """ The shift of the mean pointing between two chunks, from the mean positions of the stars which were followed
            in both.

        Arguments:
            first1, first2: [int] First frames of the chunks.

        Return:
            (shift, error): [tuple of ndarrays] The shift (dx, dy) in px (binned) and its error, None if the chunks
                don't have enough stars in common.
        """

        # The stars of the first chunk where the sky moves them until the second one, and the nearest stars there
        chunk1, chunk2 = self.chunks[first1], self.chunks[first2]
        x, y = chunk1.positions.T
        expected = chunk1.positions + self.skyMotion(x, y, chunk1.jd, chunk2.jd)
        distances, index = cKDTree(chunk2.positions).query(expected)
        same = distances <= MATCH_RADIUS
        if np.sum(same) < MIN_STARS:
            return None

        # The mean of their shifts, without the stars far from the median. All stars have the same weight: the errors of
        #   the mean positions are hardly smaller for bright stars, as they depend on where in a pixel the star is
        shifts = chunk2.positions[index[same]] - expected[same]
        residuals = np.abs(shifts - np.median(shifts, axis=0))
        used = residuals <= OUTLIER_SCATTER*np.maximum(1.4826*np.median(residuals, axis=0), 1e-6)
        n_used = np.sum(used, axis=0)
        shift = np.sum(shifts*used, axis=0)/n_used

        return shift, np.sqrt(np.sum(used*(shifts - shift)**2, axis=0)/n_used/np.maximum(n_used - 1, 1))


    ### The correction of the detections ###

    def offsetsFrom(self, reference, frames):
        """ The offsets of the camera in the given frames from its mean pointing during a chunk.

        Arguments:
            reference: [int] First frame of the chunk.
            frames: [ndarray] Frames.

        Return:
            (offsets, errors, shift_errors): [tuple of ndarrays] Offsets (dx, dy) in px (binned), NaN where they are not
                known, their errors from frame to frame, and the errors of the shift of the pointing from the chunk,
                which all frames of another chunk have in common.
        """

        offsets, errors, shift_errors = [np.full((len(frames), 2), np.nan) for _ in range(3)]

        # The measured chunks which hold any of the frames, before and after the reference
        firsts = [first for first, chunk in self.chunks.items() if (chunk is not None) and (first != reference)
                  and (chunk.first <= np.max(frames)) and (chunk.first + len(chunk.offsets) > np.min(frames))]
        before = sorted([first for first in firsts if first < reference], reverse=True)
        after = sorted([first for first in firsts if first > reference])

        # The shift of the pointing from the reference to every chunk, from the stars which both have in common. Where
        #   too few of them are still in the image, it is taken over the last chunk in between
        shifts = {reference: (np.zeros(2), np.zeros(2))}
        for chunks in (before, after):
            previous = reference
            for first in chunks:
                shift = self.pointingShift(reference, first)

                # Over the chunk in between, whose shift is known, the shifts and their errors add up
                if (shift is None) and (previous != reference):
                    step = self.pointingShift(previous, first)
                    if step is not None:
                        shift = (shifts[previous][0] + step[0], np.hypot(shifts[previous][1], step[1]))

                if shift is not None:
                    shifts[first] = shift
                    previous = first

        self.used_chunks.update(shifts)

        # In every frame, the shift of the pointing during its chunk and the motion within the chunk. The frames in no
        #   chunk with a measured motion are taken from another chunk whose stars were followed through them
        chunk_of = self.chunkOf(frames)
        for own in (True, False):
            for first in sorted(shifts):
                chunk = self.chunks[first]
                index = frames - chunk.first
                ok = np.isnan(offsets[:, 0]) & (index >= 0) & (index < len(chunk.offsets))
                if own:
                    ok &= chunk_of == first
                offsets[ok] = shifts[first][0] + chunk.offsets[index[ok]]
                errors[ok] = chunk.errors[index[ok]]
                shift_errors[ok] = shifts[first][1]

        return offsets, errors, shift_errors


    def correct(self, detections, first_rows, references=None):
        """ Correct the positions of the detections for the motion of the camera from its mean pointing during the chunk
            whose platepar they get (see measure, which has to be called before). Along an axis on which the motion is
            not clearly larger than its error, the positions are left as they were measured, and so are the measurements
            in whose frames the motion is not known.

        Arguments:
            detections: [list] Detections as [rho, theta, centroids], the centroids with the columns of the
                measurements (see MatchedFilterDetection.perFrameRows).
            first_rows: [list] Frame and time of the first row which is saved of every detection.

        Keyword arguments:
            references: [list] As for referenceChunk.

        Return:
            [list] The detections, with new centroids where they were corrected.
        """

        self.corrected, self.used_chunks = 0, set()

        corrected = []
        for (rho, theta, cent), first_row in zip(detections, first_rows):

            # The offsets in the frames of the measurements
            shifts = None
            middles, frames = self.measurementFrames(cent)
            reference = self.referenceChunk(first_row, references=references)
            if frames and (self.chunks.get(reference) is not None):
                shifts = self.measurementShifts(reference, frames)
            if shifts is None:
                corrected.append([rho, theta, cent])
                continue

            # Correct the positions of the measurements, and those of the frames, which are computed from them
            cent = np.array(cent, dtype=np.float64)
            known = np.isfinite(cent[:, 7])
            index = np.searchsorted(middles, cent[known, 7])
            for i in range(2):
                cent[:, 1 + i] -= shiftsOfFrames(cent[:, 0], middles, shifts[:, i])
                cent[known, 8 + i] -= shifts[index, i]
            corrected.append([rho, theta, cent])
            self.corrected += 1

        return corrected


    def measurementShifts(self, reference, frames):
        """ How far the motion of the camera shifted the measurements of a detection.

        Arguments:
            reference: [int] First frame of the chunk whose platepar the detection gets.
            frames: [list of ndarrays] Frames of every measurement.

        Return:
            [ndarray] Shifts (dx, dy) of the measurements in the image (px, not binned), zero where they are not known
                or not significant. None if all are zero.
        """

        # The mean offset in the frames of a measurement, if it is known in at least half of them
        offsets, errors, common_errors = self.offsetsFrom(reference, np.concatenate(frames))
        shifts, shift_errors = np.full((len(frames), 2), np.nan), np.full((len(frames), 2), np.nan)
        end = 0
        for i, measurement in enumerate(frames):
            part = slice(end, end + len(measurement))
            end = part.stop
            known = np.all(np.isfinite(offsets[part]), axis=1)
            if 2*np.sum(known) >= len(measurement):
                shifts[i] = np.mean(offsets[part][known], axis=0)
                shift_errors[i] = np.sqrt(np.sum(errors[part][known]**2, axis=0)/np.sum(known)**2
                                          + np.mean(common_errors[part][known]**2, axis=0))

        # The motion of the camera along every axis is judged over the whole detection
        known = np.isfinite(shifts[:, 0])
        if not np.any(known):
            return None
        rms, rms_error = [np.sqrt(np.mean(v[known]**2, axis=0)) for v in (shifts, shift_errors)]
        significant = rms >= MIN_SIGNIFICANCE*rms_error
        if not np.any(significant):
            return None

        return np.where(known[:, None] & significant, shifts, 0.0)*self.binning


    def summary(self):
        """ The motion of the camera during the detections which were corrected last, for the log and the summary of the
            input.

        Return:
            [dict] 'rms_px': RMS of the offsets of the camera in the frames from its mean pointing during their chunk,
                along x and y (px, not binned), 'corrected': number of corrected detections. None if the motion was not
                measured.
        """

        if not self.used_chunks:
            return None
        offsets = np.concatenate([self.chunks[first].offsets for first in self.used_chunks])
        rms = np.sqrt(np.nanmean(offsets**2, axis=0))*self.binning

        return {'rms_px': [round(float(v), 3) for v in rms], 'corrected': int(self.corrected)}
