""" Measure the population index of a meteor shower from the numbers of meteors seen by different cameras.

    A camera with a fainter limiting magnitude sees more meteors, and the population index says how many more. All
    cameras which observe at the same time are under the same shower, so the shares of the meteors they record depend
    on their exposures, on their limiting magnitudes and on the index, but not on the activity. Only cameras observing
    at the same time are compared, which means that no assumption about the activity profile is needed, and no
    magnitudes of individual meteors are used.

    Let E be the exposure of a camera computed with the index r0 and M its reference magnitude, i.e. the exposure
    weighted limiting magnitude of its field. For a different index r the exposure is E*(r/r0)**(M - 6.5). If N meteors
    were recorded by all cameras in one time bin, the number of each camera follows a multinomial distribution with
    the probabilities p = E*exp(x*M)/sum(E*exp(x*M)), x = ln(r/r0). The most likely x is found from all time bins.

    There are fewer bright meteors than a power law predicts. The exposures E already take this into account, so the
    index doesn't depend on the limiting magnitudes of the cameras. It's valid at +1.5 and for fainter meteors.

    The method and its tests are described in Guides/FluxGeometry.md.
"""

from __future__ import print_function, division, absolute_import

import collections

import numpy as np
import scipy.linalg
import scipy.special


# Uncertainty of the population index in the shower table, as a standard deviation of ln(r). It covers indices from
#   about 1.6 to 3.0 for a table value of 2.2. The table value matters for showers with few meteors, or if only one
#   year is used, where it has a weight of about 10%.
TABLE_INDEX_ERROR = 0.3

# Scatter of ln(r) between the years of the same shower which the statistical errors don't explain (0.10 +- 0.02 from 25
#   returns of 8 showers). In a given year most showers deviate in the same direction, so it mainly comes from the
#   changing set of cameras and not from the meteoroids. More meteors don't reduce it, but more years do.
YEAR_SCATTER = 0.10

# Uncertainty of ln(r) common to all years. It comes from the relations between the limiting magnitudes and the
#   photometric zero points (0.04) and the lenses (0.05), and from the number of missing bright meteors (0.02).
SYSTEMATIC_ERROR = 0.07

# Every camera records more or fewer meteors than expected by about this factor (as ln), always in the same direction.
#   It's the median of 30 returns of 13 showers. The scatter can only be measured with many cameras, so it's never
#   assumed to be smaller.
CAMERA_SCATTER = 0.27

# The index is measured in intervals which hold the same amount of information. The information is the inverse
#   variance of ln(r), so an interval at the lower limit gives the index to about 10%. The number is limited per year.
MIN_INFORMATION = 100
MAX_INTERVALS = 20

# Solar longitude in degrees over which the index can change. The measurements of a year are predicted best from the
#   other years with this value. Shorter changes are not repeated in other years. They come from the different cameras
#   which observe at different times of the day.
CHANGE_LENGTH = 2.5

# Trial values for the size of the change and for the additional random scatter of the intervals, both in ln(r)
CHANGE_AMPLITUDES = (0.03, 0.06, 0.1, 0.15, 0.2, 0.3)
EXTRA_SCATTERS = (0.0, 0.03, 0.06, 0.1, 0.15, 0.2)

# The index is only allowed to change if this is strongly supported by the measurements. This is the smallest value of
#   2*ln(B), where B is the ratio of the probabilities of the measurements for a changing and for a constant index.
MIN_EVIDENCE = 6.0


# Numbers of meteors of all cameras, one entry per camera and time bin: solar longitude (deg), index of the time bin,
#   index of the camera, meteors, exposure (m^2 h), reference magnitude and season, i.e. the return of the shower. Only
#   equal time bins are compared.
CameraCounts = collections.namedtuple('CameraCounts',
    ['sol', 'time_bin', 'camera', 'meteors', 'exposure', 'reference_mag', 'season'])



def informationEdges(counts, min_information=MIN_INFORMATION, max_intervals=MAX_INTERVALS):
    """ Divide the activity into intervals which measure the index equally well.

    Arguments:
        counts: [CameraCounts] Meteors of all cameras.

    Keyword arguments:
        min_information: [float] Smallest information per interval, i.e. the inverse variance of ln(r).
        max_intervals: [int] Largest number of intervals.

    Return:
        [ndarray] Edges of the intervals in degrees of solar longitude.
    """

    # The information in one time bin is the number of meteors times the variance of the limiting magnitudes
    _, group = np.unique(counts.time_bin, return_inverse=True)
    total = np.bincount(group, counts.exposure)
    mean = np.bincount(group, counts.exposure*counts.reference_mag)/total
    square = np.bincount(group, counts.exposure*counts.reference_mag**2)/total
    information = np.bincount(group, counts.meteors)*np.maximum(square - mean**2, 0)
    sol = np.bincount(group, counts.sol)/np.bincount(group)

    # Bins of different years at the same solar longitude go to the same interval
    order = np.argsort(sol)
    cumulative = np.cumsum(information[order])
    number = int(np.clip(cumulative[-1]//min_information, 1, max_intervals))
    limits = cumulative[-1]*np.arange(1, number)/number
    inner = sol[order][np.minimum(np.searchsorted(cumulative, limits), len(order) - 1)]

    # Widen the outer edges slightly, so that the first and the last bin are included
    return np.unique(np.concatenate(([sol.min() - 1e-3], inner, [sol.max() + 1e-3])))


def measureIndexIntervals(counts, edges):
    """ Measure ln(r/r0) in intervals of solar longitude from cameras observing at the same time.

    Arguments:
        counts: [CameraCounts] Meteors of all cameras, with the exposures computed for the index r0.
        edges: [ndarray] Edges of the intervals in degrees of solar longitude.

    Return:
        (values, covariance, information):
            - values: [ndarray] ln(r/r0) per interval.
            - covariance: [ndarray] Covariance matrix of the values.
            - information: [ndarray] Inverse variance of each value from the numbers of meteors alone.
    """

    size = len(edges) - 1
    interval = np.clip(np.searchsorted(edges, counts.sol, side='right') - 1, 0, size - 1)

    # The time bins are the units in which cameras are compared
    _, first, group = np.unique(counts.time_bin, return_index=True, return_inverse=True)
    group_interval = interval[first]
    interval = group_interval[group]
    group_meteors = np.bincount(group, counts.meteors)

    # Find the most likely index in all intervals at once using Newton's method
    values = np.zeros(size)
    for _ in range(50):

        # Share of the meteors expected for each camera. The magnitudes are shifted to keep the powers small.
        share = counts.exposure*np.exp(values[interval]*(counts.reference_mag - 5))
        share /= np.bincount(group, share)[group]

        # Difference of the limiting magnitude of each camera from the mean of its time bin
        mean_mag = np.bincount(group, share*counts.reference_mag)
        offset = counts.reference_mag - mean_mag[group]

        score = np.bincount(interval, counts.meteors*offset, size)
        information = np.bincount(group_interval, group_meteors*np.bincount(group, share*offset**2), size)
        step = np.clip(score/np.maximum(information, 1e-9), -0.3, 0.3)
        values += step
        if np.abs(step).max() < 1e-6:
            break

    information = np.maximum(information, 1e-9)

    # Sum the differences between the recorded and expected meteors, weighted by the magnitude offset, per camera
    expected = group_meteors[group]*share
    n_cameras = int(counts.camera.max()) + 1
    residual = np.bincount(counts.camera, (counts.meteors - expected)*offset, n_cameras)
    cell = counts.camera*size + interval
    leverage = np.bincount(cell.astype(int), expected*offset, n_cameras*size).reshape(n_cameras, size)

    # Every camera records a few tens of percent more or fewer meteors than expected, always by the same factor. Find
    #   the size of this scatter from the residuals which are larger than the counting noise.
    scatter = (np.sum(residual**2) - information.sum())/max(np.sum(leverage.sum(axis=1)**2), 1e-9)
    scatter = max(scatter, CAMERA_SCATTER**2)

    # The same cameras contribute to several intervals, so this scatter makes the errors of the intervals correlated
    covariance = np.diag(1/information) + scatter*leverage.T.dot(leverage)/np.outer(information, information)

    return values, covariance, information



class PopulationIndex(object):
    def __init__(self, table_index, counts=None, reference=None, table_error=TABLE_INDEX_ERROR,
        year_scatter=YEAR_SCATTER, systematic=SYSTEMATIC_ERROR):
        """ Population index along the activity of a shower, with its uncertainty.

        The measurements are described by a mean level, a smooth change along the activity which is the same in all
        years, and a constant deviation of every year. The value in the shower table is used as an additional, uncertain
        measurement of the level. If the change is not clearly required by the measurements, the index is constant.

        The level measured in a single year is not reliable, see YEAR_SCATTER. If the index from all years is given,
        it's used as it is, and the measurements are only kept for comparison.

        Arguments:
            table_index: [float] Population index in the shower table, for which the exposures were computed.

        Keyword arguments:
            counts: [CameraCounts] Meteors of all cameras. If None, the table value is used.
            reference: [PopulationIndex] Index of the same shower measured from all years, for the same table value.
            table_error: [float] Standard deviation of ln(r) of the table value. If it's zero, the index is fixed and
                has no uncertainty.
            year_scatter: [float] Standard deviation of the deviations of the years in ln(r).
            systematic: [float] Standard deviation of ln(r) common to all years.
        """

        self.table_index = table_index
        self.table_error = table_error
        self.year_scatter = year_scatter
        self.systematic = systematic

        # The index from all years is only useful if it was measured
        self.reference = reference if (reference is not None and reference.measured) else None
        if self.reference is not None and not np.isclose(self.reference.table_index, table_index):
            raise ValueError("The reference population index was computed for a different table value.")

        # Measurements of ln(r/r0) in intervals of solar longitude, one entry per year and interval. The deviations are
        #   the differences of the year from the common level.
        self.sol = np.empty(0)
        self.beg = np.empty(0)
        self.end = np.empty(0)
        self.season = np.empty(0)
        self.values = np.empty(0)
        self.errors = np.empty(0)
        self.deviations = np.empty(0)

        # Size of the change along the activity and additional scatter of the intervals, both in ln(r)
        self.change = (0.0, 0.0)
        self.evidence = 0.0

        if (counts is not None) and len(counts.sol):
            self._measure(counts)

        # Compute the mean level, which starts from the value in the table
        self.level, self.level_error = 0.0, table_error
        if self.reference is not None:
            self.level, self.level_error = self.reference.level, self.reference.level_error
        elif len(self.values):
            self.level, self.level_error = [x[0] for x in self._smooth([self.sol[0]], 0.0, self.change[1])]


    @property
    def measured(self):
        """ [bool] True if the cameras gave a measurement of the index, in these data or in the ones of all years. """

        return (len(self.values) > 0) or (self.reference is not None)


    @property
    def fixed(self):
        """ [bool] True if the index was given by the user and has no uncertainty. """

        return (not self.measured) and (self.table_error == 0)


    @property
    def changes(self):
        """ [bool] True if the index changes along the activity. """

        return self.change[0] > 0 if self.reference is None else self.reference.changes


    def _measure(self, counts):
        """ Measure the index in intervals of every year and find out if it changes along the activity. """

        columns, covariances = [], []
        for season in np.unique(counts.season):

            year = CameraCounts(*[column[counts.season == season] for column in counts])
            edges = informationEdges(year)
            values, covariance, information = measureIndexIntervals(year, edges)

            # Without cameras of different depth there is no information about the index. This is also the case in
            #   intervals which are shorter than the time bins.
            used = information > 1
            if not used.any():
                continue

            # Place the measurement at the mean time of the meteors
            size = len(values)
            interval = np.clip(np.searchsorted(edges, year.sol, side='right') - 1, 0, size - 1)
            meteors = np.bincount(interval, year.meteors, size)
            sol = np.bincount(interval, year.meteors*year.sol, size)/np.maximum(meteors, 1)

            columns.append([column[used] for column in (sol, edges[:-1], edges[1:], np.full(size, season), values,
                np.sqrt(np.diag(covariance)))])
            covariances.append(covariance[np.ix_(used, used)])

        if not columns:
            return None

        self.sol, self.beg, self.end, self.season, self.values, self.errors = np.concatenate(columns, axis=1)
        self._covariance = scipy.linalg.block_diag(*covariances)

        # Only compare the year with the index from all years
        if self.reference is not None:
            difference = self.values - self.reference.logIndex(self.sol)[0]
            self.deviations = np.full(len(difference), np.average(difference, weights=1/self.errors**2))
            return None

        # Average the probabilities of the measurements over all trial values, with and without a change
        trials = [(amplitude, scatter) for amplitude in CHANGE_AMPLITUDES for scatter in EXTRA_SCATTERS]
        constant_trials = [(0.0, scatter) for scatter in EXTRA_SCATTERS]
        evidence, constant_evidence = [[self._logEvidence(*trial) for trial in group]
            for group in (trials, constant_trials)]
        self.evidence = 2*(scipy.special.logsumexp(evidence) - np.log(len(trials))
            - scipy.special.logsumexp(constant_evidence) + np.log(len(constant_trials)))

        # Use the most probable values
        self.change = constant_trials[np.argmax(constant_evidence)]
        if self.evidence > MIN_EVIDENCE:
            self.change = trials[np.argmax(evidence)]

        # The expected deviation of a year is the part of its residuals which is common to all of its intervals
        residuals = np.linalg.solve(self._totalCovariance(*self.change), self.values)
        self.deviations = self.year_scatter**2*np.array([np.sum(residuals[self.season == season])
            for season in self.season])


    def _changeCovariance(self, sol1, sol2, amplitude):
        """ Covariance of the change of the index at two solar longitudes, for a smooth change of the given size. """

        return amplitude**2*np.exp(-0.5*(np.subtract.outer(sol1, sol2)/CHANGE_LENGTH)**2)


    def _totalCovariance(self, amplitude, scatter):
        """ Covariance of the measurements from their errors, the deviations of the years, the level and the change. """

        same_year = np.equal.outer(self.season, self.season)
        return self._covariance + scatter**2*np.eye(len(self.sol)) + self.year_scatter**2*same_year \
            + self.table_error**2 + self._changeCovariance(self.sol, self.sol, amplitude)


    def _logEvidence(self, amplitude, scatter):
        """ Logarithm of the probability of the measurements for the given size of the change and scatter. """

        factor = np.linalg.cholesky(self._totalCovariance(amplitude, scatter))
        normalized = np.linalg.solve(factor, self.values)

        return -0.5*normalized.dot(normalized) - np.sum(np.log(np.diag(factor)))


    def _smooth(self, sol, amplitude, scatter):
        """ Compute the most probable ln(r/r0) and its standard deviation for the given size of the change. """

        cross = self.table_error**2 + self._changeCovariance(sol, self.sol, amplitude)
        gain = np.linalg.solve(self._totalCovariance(amplitude, scatter), cross.T).T
        variance = self.table_error**2 + amplitude**2 - np.sum(gain*cross, axis=1)

        return gain.dot(self.values), np.sqrt(np.maximum(variance, 0) + self.systematic**2)


    def logIndex(self, sol):
        """ Evaluate ln(r/r0) and its standard deviation.

        Arguments:
            sol: [ndarray] Solar longitudes in degrees.

        Return:
            (values, errors): [tuple of ndarrays]
        """

        if self.reference is not None:
            return self.reference.logIndex(sol)

        sol = np.atleast_1d(np.asarray(sol, dtype=float))
        if not self.changes:
            return np.full(len(sol), self.level), np.full(len(sol), self.level_error)

        # Use the same revolution as the measurements. The index stays constant before the first and after the last one.
        sol = sol + 360*np.rint((np.mean(self.sol) - np.where(np.isfinite(sol), sol, 0))/360)
        sol = np.clip(sol, np.min(self.sol), np.max(self.sol))

        return self._smooth(sol, *self.change)


    def evaluate(self, sol, sigma=1.0):
        """ Evaluate the population index and its limits.

        Arguments:
            sol: [ndarray] Solar longitudes in degrees.

        Keyword arguments:
            sigma: [float] Half-width of the limits in standard deviations.

        Return:
            (index, lower, upper): [tuple of ndarrays]
        """

        values, errors = self.logIndex(sol)

        return tuple(self.table_index*np.exp(values + k*sigma*errors) for k in (0, -1, 1))


    def __str__(self):
        """ Summary of the measurement in one line. """

        if not self.measured:
            return "Population index = {:.2f} ({:s})".format(self.table_index,
                "fixed" if self.fixed else "shower table, not measured")

        index, lower, upper = [self.table_index*np.exp(self.level + k*self.level_error) for k in (0, -1, 1)]
        status = "Population index = {:.2f} ({:.2f} - {:.2f}), shower table {:.2f}, {:s}".format(index, lower, upper,
            self.table_index, "from all years, " if self.reference is not None else "")
        if not self.changes:
            return status + "constant"

        source = self if self.reference is None else self.reference
        curve = source.evaluate(np.linspace(np.min(source.sol), np.max(source.sol), 200))[0]
        return status + "changes between {:.2f} and {:.2f}".format(curve.min(), curve.max())
