""" Measure the population index of a meteor shower from the numbers of meteors seen by different cameras.

    A camera with a fainter limiting magnitude sees more meteors, and the population index says how many more. All
    cameras which observe at the same time are under the same shower, so the shares of the meteors they record depend on
    their time-area products, on their limiting magnitudes and on the index, but not on the activity. Only cameras
    observing at the same time are compared, which means that no assumption about the activity profile is needed, and no
    magnitudes of individual meteors are used.

    Let E be the time-area product of a camera computed with the index r0 and M its reference magnitude, i.e. the
    time-area product weighted limiting magnitude of its field. For a different index r the time-area product is
    E*(r/r0)**(M - 6.5). If N meteors were recorded by all cameras in one time bin, the number of each camera follows a
    multinomial distribution with the probabilities p = E*exp(x*M)/sum(E*exp(x*M)), x = ln(r/r0). The most likely x is
    found from all time bins.

    There are fewer bright meteors than a power law predicts. The time-area products E already take this into account,
    so the index doesn't depend on the limiting magnitudes of the cameras. It's valid at +1.5 and for fainter meteors.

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

# Scatter of ln(r) between the seasons of a shower which the statistical errors don't explain (0.11 +- 0.02 from 63
#   seasons of 9 showers). A season is one return of the shower seen from one part of the world. The parts of the world
#   differ as much as the years, so the scatter comes from the cameras and not from the meteoroids. More meteors don't
#   reduce it, but more seasons do.
SEASON_SCATTER = 0.11

# Uncertainty of ln(r) common to all years. It comes from the relation between the limiting magnitudes and the
#   photometric zero points (0.04), from differences between the lenses (0.04), and from the number of missing bright
#   meteors (0.03).
SYSTEMATIC_ERROR = 0.07

# Every camera records more or fewer meteors than expected by about this factor (as ln), always in the same direction.
#   It's the median of 30 returns of 13 showers. The scatter can only be measured with many cameras, so it's never
#   assumed to be smaller.
CAMERA_SCATTER = 0.27

# The index is measured in intervals which hold the same amount of information. The information is the inverse
#   variance of ln(r), so an interval at the lower limit gives the index to about 10%. The number is limited per season.
MIN_INFORMATION = 100
MAX_INTERVALS = 20

# The index is described by a constant and one dip, after which it returns to the same constant. The dip is a Gaussian
#   in ln(r). A dense core with larger particles in a wide background gives such a dip. This is the standard deviation
#   of its size before the measurement. A rise is as probable as a dip, so noise gives neither of them.
DIP_SIZE = 0.2

# Smallest standard deviation of the dip, as a fraction of the period in which the middle half of the meteors were
#   recorded and in degrees. Narrower dips would rather come from the cameras which observe at different hours.
MIN_DIP_WIDTH = 0.25
MIN_DIP_WIDTH_DEG = 0.1

# Number of widths which are tried, from the smallest one to half of the observed period
N_DIP_WIDTHS = 12

# Trial values for the additional random scatter of the intervals in ln(r)
EXTRA_SCATTERS = (0.0, 0.03, 0.06, 0.1, 0.15, 0.2)


# Numbers of meteors of all cameras, one entry per camera and time bin: solar longitude (deg), index of the time bin,
#   index of the camera, meteors, time-area product (m^2 h), reference magnitude and season, i.e. one return of the
#   shower seen from one part of the world. Only equal time bins are compared.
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

    # Bins at the same solar longitude go to the same interval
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
        counts: [CameraCounts] Meteors of all cameras, with the time-area products computed for the index r0.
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



# Constants with one dip which were fitted to the measurements of ln(r), one entry per centre and width of the dip:
#   centre and standard deviation of the dip in degrees, level outside of the dip, size of the dip (negative if ln(r)
#   falls), their variances and covariance, and the logarithm of the probability of the measurements.
DipFits = collections.namedtuple('DipFits', ['centre', 'width', 'level', 'size', 'level_variance', 'size_variance',
    'covariance', 'log_probability'])


def fitDips(sol, values, covariance, level_error, widths):
    """ Fit a constant with one dip or rise to the measurements, for many centres and widths of the dip.

    The level and the size of the dip follow from linear equations. Before the measurement both are expected at zero,
    with the standard deviations level_error and DIP_SIZE.

    Arguments:
        sol: [ndarray] Solar longitudes of the measurements in degrees.
        values: [ndarray] Measured ln(r/r0).
        covariance: [ndarray] Covariance matrix of the measurements.
        level_error: [float] Standard deviation of the level before the measurement.
        widths: [ndarray] Standard deviations of the dips in degrees.

    Return:
        (dips, constant): [tuple of DipFits] All fits with a dip, and the fit without one.
    """

    # The centre can be anywhere between the first and the last measurement, in steps of a fifth of the width. All
    #   widths are equally probable, so the centres of the same width share the probability
    first, last = np.min(sol), np.max(sol)
    centres = [np.linspace(first, last, int(np.ceil(5*(last - first)/width)) + 1) for width in widths]
    n_centres = np.array([len(centre) for centre in centres])
    centre, width = np.concatenate(centres), np.repeat(widths, n_centres)
    log_prior = -np.log(np.repeat(n_centres, n_centres))
    profiles = np.exp(-0.5*(np.subtract.outer(sol, centre)/width)**2)

    # Divide the measurements and the terms of the model by the errors, so that all of them are independent
    factor = np.linalg.cholesky(covariance)
    scaled = np.linalg.solve(factor, np.column_stack((values, np.ones(len(sol)), profiles)))
    data, constant, dips = scaled[:, 0], scaled[:, 1], scaled[:, 2:]
    log_probability = -0.5*data.dot(data) - np.sum(np.log(np.diag(factor)))

    # Elements of the normal equations for the level and the size, including what is known before the measurement
    level_weight, size_weight = constant.dot(constant) + 1/level_error**2, np.sum(dips**2, axis=0) + 1/DIP_SIZE**2
    mixed = constant.dot(dips)
    level_data, size_data = constant.dot(data), data.dot(dips)
    determinant = level_weight*size_weight - mixed**2

    # Solve them for all dips
    level = (size_weight*level_data - mixed*size_data)/determinant
    size = (level_weight*size_data - mixed*level_data)/determinant
    dip_probability = log_probability + 0.5*(level*level_data + size*size_data) \
        - 0.5*np.log(determinant*(level_error*DIP_SIZE)**2)
    dips = DipFits(centre, width, level, size, size_weight/determinant, level_weight/determinant, -mixed/determinant,
        dip_probability + log_prior)

    # Without a dip there is only the level
    level = level_data/level_weight
    zero = np.zeros(1)
    constant = DipFits(np.array([np.mean(sol)]), np.array([np.inf]), np.array([level]), zero,
        np.array([1/level_weight]), zero, zero,
        np.array([log_probability + 0.5*level*level_data - 0.5*np.log(level_weight*level_error**2)]))

    return dips, constant


class PopulationIndex(object):
    def __init__(self, table_index, counts=None, reference=None, table_error=TABLE_INDEX_ERROR,
        season_scatter=SEASON_SCATTER, systematic=SYSTEMATIC_ERROR):
        """ Population index along the activity of a shower, with its uncertainty.

        The measurements are described by a constant index with one dip, which is the same in all seasons, and a
        constant deviation of every season. A season is one return of the shower seen from one part of the world. The
        value in the shower table is used as an additional, uncertain measurement of the level.

        The curves for all centres and widths of the dip are averaged, weighted by how probable they make the
        measurements. A clear dip is thus shown in full, an uncertain one in part, and noise gives a flat curve.

        The level measured in a single year is not reliable, see SEASON_SCATTER. If the index from all years is given,
        it's used as it is, and the measurements are only kept for comparison.

        Arguments:
            table_index: [float] Population index in the shower table, for which the time-area products were computed.

        Keyword arguments:
            counts: [CameraCounts] Meteors of all cameras. If None, the table value is used.
            reference: [PopulationIndex] Index of the same shower measured from all years, for the same table value.
            table_error: [float] Standard deviation of ln(r) of the table value. If it's zero, the index is fixed and
                has no uncertainty.
            season_scatter: [float] Standard deviation of the deviations of the seasons in ln(r).
            systematic: [float] Standard deviation of ln(r) common to all seasons.
        """

        self.table_index = table_index
        self.table_error = table_error
        self.season_scatter = season_scatter
        self.systematic = systematic

        # The index from all years is only useful if it was measured
        self.reference = reference if (reference is not None and reference.measured) else None
        if self.reference is not None and not np.isclose(self.reference.table_index, table_index):
            raise ValueError("The reference population index was computed for a different table value.")

        # Measurements of ln(r/r0) in intervals of solar longitude, one entry per season and interval. The deviations
        #   are the differences of the season from the common level.
        self.sol = np.empty(0)
        self.beg = np.empty(0)
        self.end = np.empty(0)
        self.season = np.empty(0)
        self.values = np.empty(0)
        self.errors = np.empty(0)
        self.deviations = np.empty(0)

        # Averaged curve of ln(r/r0) and its standard deviation
        self.curve_sol = np.empty(0)
        self.curve = np.empty(0)
        self.curve_errors = np.empty(0)

        # How much more probable the measurements are with a dip than with a constant index, as 2*ln of the ratio.
        #   Values above 6 are strong evidence
        self.evidence = 0.0

        # The mean level is the value in the table if there are no measurements
        self.level, self.level_error = 0.0, table_error
        if self.reference is not None:
            self.level, self.level_error = self.reference.level, self.reference.level_error

        if (counts is not None) and len(counts.sol):
            self._measure(counts)


    @property
    def measured(self):
        """ [bool] True if the cameras gave a measurement of the index, in these data or in the ones of all years. """

        return (len(self.values) > 0) or (self.reference is not None)


    @property
    def fixed(self):
        """ [bool] True if the index was given by the user and has no uncertainty. """

        return (not self.measured) and (self.table_error == 0)


    def _measure(self, counts):
        """ Measure the index in intervals of every season and find out if it changes along the activity. """

        columns, covariances = [], []
        for season in np.unique(counts.season):

            season_counts = CameraCounts(*[column[counts.season == season] for column in counts])
            edges = informationEdges(season_counts)
            values, covariance, information = measureIndexIntervals(season_counts, edges)

            # Without cameras of different depth there is no information about the index. This is also the case in
            #   intervals which are shorter than the time bins.
            used = information > 1
            if not used.any():
                continue

            # Place the measurement at the mean time of the meteors
            size = len(values)
            interval = np.clip(np.searchsorted(edges, season_counts.sol, side='right') - 1, 0, size - 1)
            meteors = np.bincount(interval, season_counts.meteors, size)
            sol = np.bincount(interval, season_counts.meteors*season_counts.sol, size)/np.maximum(meteors, 1)

            columns.append([column[used] for column in (sol, edges[:-1], edges[1:], np.full(size, season), values,
                np.sqrt(np.diag(covariance)))])
            covariances.append(covariance[np.ix_(used, used)])

        if not columns:
            return None

        self.sol, self.beg, self.end, self.season, self.values, self.errors = np.concatenate(columns, axis=1)
        self._covariance = scipy.linalg.block_diag(*covariances)

        # Only compare the seasons with the index from all years
        if self.reference is not None:
            difference = self.values - self.reference.logIndex(self.sol)[0]
            self.deviations = np.zeros(len(difference))
            for season in np.unique(self.season):
                used = self.season == season
                self.deviations[used] = np.average(difference[used], weights=1/self.errors[used]**2)
            return None

        # Find the period in which the middle half of the meteors were recorded, for the smallest width of a dip
        order = np.argsort(counts.sol)
        cumulative = np.cumsum(counts.meteors[order])
        beg, end = np.interp([0.25, 0.75], cumulative/cumulative[-1], counts.sol[order])
        self._averageDips(end - beg)


    def _averageDips(self, duration):
        """ Compute the average of all curves with a dip which can explain the measurements.

        Arguments:
            duration: [float] Period in which the middle half of the meteors were recorded, in degrees.
        """

        first, last = np.min(self.sol), np.max(self.sol)
        narrowest = max(MIN_DIP_WIDTH*duration, MIN_DIP_WIDTH_DEG)
        widths = np.geomspace(narrowest, max(narrowest, (last - first)/2), N_DIP_WIDTHS)

        # Fit the dips for all values of the additional scatter. The deviation of a season is common to its intervals
        same_season = np.equal.outer(self.season, self.season)
        covariances = [self._covariance + self.season_scatter**2*same_season + scatter**2*np.eye(len(self.sol))
            for scatter in EXTRA_SCATTERS]
        dips, constants = zip(*[fitDips(self.sol, self.values, covariance, self.table_error, widths)
            for covariance in covariances])

        # Compare the average probabilities of the measurements with and without a dip
        total = scipy.special.logsumexp([fit.log_probability for fit in dips])
        constant_probability = np.concatenate([fit.log_probability for fit in constants])
        self.evidence = 2*(total - np.log(N_DIP_WIDTHS) - scipy.special.logsumexp(constant_probability))

        # The mean level is the most probable constant index
        best = np.argmax(constant_probability)
        self.level = constants[best].level[0]
        self.level_error = np.hypot(np.sqrt(constants[best].level_variance[0]), self.systematic)

        # Add up the results for all values of the additional scatter, weighted by their probabilities. The centres and
        #   widths are the same for all of them
        dips = DipFits(*np.swapaxes(dips, 0, 1))
        weights = np.exp(dips.log_probability - total)
        addUp = lambda values: np.sum(weights*values, axis=0)

        # Average the curves. They go on after the last measurement until the widest dip has ended
        self.curve_sol = np.linspace(first - 4*widths[-1], last + 4*widths[-1], 3000)
        profiles = np.exp(-0.5*(np.subtract.outer(self.curve_sol, dips.centre[0])/dips.width[0])**2)
        self.curve = np.sum(addUp(dips.level)) + profiles.dot(addUp(dips.size))

        # The error includes the differences between the curves. It follows from the mean square of all of them
        mean_square = np.sum(addUp(dips.level**2 + dips.level_variance)) \
            + 2*profiles.dot(addUp(dips.level*dips.size + dips.covariance)) \
            + (profiles**2).dot(addUp(dips.size**2 + dips.size_variance))
        self.curve_errors = np.sqrt(mean_square - self.curve**2 + self.systematic**2)

        # The expected deviation of a season is the part of its residuals which is common to all of its intervals
        residuals = np.linalg.solve(covariances[best], self.values - self.logIndex(self.sol)[0])
        self.deviations = self.season_scatter**2*same_season.dot(residuals)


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
        if not len(self.values):
            return np.full(len(sol), self.level), np.full(len(sol), self.level_error)

        # Use the same revolution as the measurements
        sol = sol + 360*np.rint((np.mean(self.sol) - np.where(np.isfinite(sol), sol, 0))/360)

        return tuple(np.interp(sol, self.curve_sol, column) for column in (self.curve, self.curve_errors))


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

        source = self if self.reference is None else self.reference
        curve = source.evaluate(np.linspace(np.min(source.sol), np.max(source.sol), 200))[0]
        return status + "between {:.2f} and {:.2f} along the activity".format(curve.min(), curve.max())
