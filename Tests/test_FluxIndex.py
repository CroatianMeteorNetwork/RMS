""" Test the measurement of the population index from cameras with different limiting magnitudes. """

from __future__ import print_function, division, absolute_import

import numpy as np
import pytest

from Utils.FluxIndex import CAMERA_SCATTER, CameraCounts, PopulationIndex, TABLE_INDEX_ERROR


TABLE_INDEX = 2.0


def simulateCounts(index, meteors=60, n_cameras=40, n_bins=200, seasons=(0,), scatter=0.0, seed=1):
    """ Simulate the counts of cameras which observe the same shower at the same time.

    Arguments:
        index: [function or float] Population index as a function of the solar longitude.

    Keyword arguments:
        meteors: [float] Mean number of meteors of all cameras per time bin.
        n_cameras: [int] Number of cameras.
        n_bins: [int] Number of time bins per season.
        seasons: [tuple] Years of observations.
        scatter: [float] Constant random deviation of every camera, as a standard deviation of ln(number).
        seed: [int] Seed of the random numbers.

    Return:
        [CameraCounts]
    """

    rng = np.random.default_rng(seed)
    if not callable(index):
        constant = index
        index = lambda sol: np.full(len(sol), constant)

    # Give every camera its own depth and efficiency
    camera_mag = rng.uniform(0.5, 3.5, n_cameras)
    efficiency = np.exp(scatter*rng.standard_normal(n_cameras))

    columns = []
    for season in seasons:
        time_bin, camera = [x.ravel() for x in np.meshgrid(np.arange(n_bins), np.arange(n_cameras), indexing='ij')]
        sol = 100 + 5*time_bin/n_bins

        # The limiting magnitudes also change a bit during the night. The exposures are computed for the table index.
        mag = camera_mag[camera] + 0.2*rng.standard_normal(len(camera))
        exposure = rng.uniform(0.5, 1.5, len(camera))*TABLE_INDEX**(mag - 6.5)

        # The activity changes with time, but this must not affect the index
        rate = exposure*(index(sol)/TABLE_INDEX)**(mag - 6.5)*efficiency[camera]
        activity = 1 + np.sin(time_bin/10.)**2
        rate *= activity*meteors*n_bins/np.sum(rate*activity)

        columns.append((sol, season*n_bins + time_bin, camera, rng.poisson(rate).astype(float), exposure, mag,
            np.full(len(sol), season)))

    counts = CameraCounts(*[np.concatenate(column) for column in zip(*columns)])

    # The measurement gets only the time bins with at least one meteor
    _, group = np.unique(counts.time_bin, return_inverse=True)
    used = np.bincount(group, counts.meteors)[group] > 0

    return CameraCounts(*[column[used] for column in counts])


@pytest.mark.parametrize('true_index', [1.6, 2.0, 2.8])
def test_constant_index_is_recovered(true_index):
    """ The index is measured without a bias, whatever the activity and the value in the table. """

    index = PopulationIndex(TABLE_INDEX, simulateCounts(true_index), table_error=100, year_scatter=0, systematic=0)

    assert index.measured
    assert not index.changes
    assert abs(np.log(index.evaluate([102.])[0][0]/true_index)) < 4*index.level_error
    assert index.level_error < 0.07


def test_errors_include_the_scatter_of_cameras():
    """ Cameras which always record too many or too few meteors make the index less certain. """

    deviations = []
    for seed in range(12):
        index = PopulationIndex(TABLE_INDEX, simulateCounts(2.2, scatter=0.3, seed=seed), table_error=100,
            year_scatter=0, systematic=0)
        deviations.append((index.level - np.log(2.2/TABLE_INDEX))/index.level_error)

    # The deviations have to be about as large as the errors
    assert 0.5 < np.sqrt(np.mean(np.square(deviations))) < 1.7


@pytest.mark.parametrize('n_cameras', [2, 3, 5])
def test_errors_with_few_cameras(n_cameras):
    """ The scatter can't be measured with a few cameras, so the error has to assume the usual one. """

    deviations = []
    for seed in range(40):
        counts = simulateCounts(2.2, n_cameras=n_cameras, scatter=CAMERA_SCATTER, seed=seed)
        index = PopulationIndex(TABLE_INDEX, counts, table_error=100, year_scatter=0, systematic=0)
        if index.measured:
            deviations.append((index.level - np.log(2.2/TABLE_INDEX))/index.level_error)

    assert len(deviations) > 30
    assert np.sqrt(np.mean(np.square(deviations))) < 1.5


def test_short_intervals():
    """ Many meteors in a short time don't give intervals without any data. """

    counts = simulateCounts(2.2, meteors=4000, n_bins=6)
    index = PopulationIndex(TABLE_INDEX, counts)
    assert index.measured
    assert np.all((index.sol >= index.beg) & (index.sol <= index.end))
    assert np.all(index.errors < 1)


def test_fixed_index():
    """ An index given by the user has no uncertainty. """

    index = PopulationIndex(TABLE_INDEX, table_error=0.0, systematic=0.0)
    np.testing.assert_array_equal(index.evaluate([100., 101.], sigma=2.), np.full((3, 2), TABLE_INDEX))
    assert index.fixed and "fixed" in str(index)
    assert not PopulationIndex(TABLE_INDEX).fixed


def test_change_needs_evidence():
    """ A clear change along the activity is found, but the noise of a constant index is never reported as one. """

    # The mean level is not known well, so compare the size of the change
    slope = lambda sol: 2.4 - 0.2*(sol - 100)
    index = PopulationIndex(TABLE_INDEX, simulateCounts(slope, meteors=400, scatter=0.2))
    assert index.changes
    beg, end = index.evaluate([100.5, 104.5])[0]
    assert end/beg == pytest.approx(1.5/2.3, abs=0.06)

    # The index stays at the last value outside of the measurements
    limits = index.evaluate([np.min(index.sol), np.max(index.sol)])[0]
    np.testing.assert_allclose(index.evaluate([90., 120.])[0], limits)
    np.testing.assert_allclose(index.evaluate([90. + 360, 120. - 360])[0], limits)

    # A change within a day can't be told apart from the change of the cameras, so the curve stays smooth
    daily = lambda sol: 2.2 + 0.4*np.sin(2*np.pi*sol)
    index = PopulationIndex(TABLE_INDEX, simulateCounts(daily, meteors=400, scatter=0.2))
    curve = index.evaluate(np.linspace(100, 105, 100))[0]
    assert np.ptp(curve) < 0.2

    for seed in range(6):
        assert not PopulationIndex(TABLE_INDEX, simulateCounts(2.2, meteors=400, scatter=0.2, seed=seed)).changes


def test_few_meteors_keep_the_table_value():
    """ The table value is used if there are no meteors, only one camera or hardly any information. """

    for counts in (None, simulateCounts(3., n_cameras=1)):
        index = PopulationIndex(TABLE_INDEX, counts)
        value, lower, upper = index.evaluate([101.])
        assert not index.measured
        assert value[0] == TABLE_INDEX
        assert np.log(upper/lower)[0]/2 == pytest.approx(TABLE_INDEX_ERROR)

    # A handful of meteors shifts the table value only a little
    index = PopulationIndex(TABLE_INDEX, simulateCounts(3., meteors=0.05))
    assert TABLE_INDEX < index.evaluate([101.])[0][0] < 2.6
    assert 0.15 < index.level_error < TABLE_INDEX_ERROR


def test_years_with_different_levels():
    """ Every year has a deviation of its own, which must not be mistaken for a change along the activity. """

    # The first year was only observed before the peak and has an index which is 15% higher
    first, second = [simulateCounts(level, meteors=400, seasons=(season,), seed=season)
        for season, level in [(0, 2.3), (1, 2.0)]]
    early = first.sol < 102
    counts = CameraCounts(*[np.concatenate((a[early], b)) for a, b in zip(first, second)])
    index = PopulationIndex(TABLE_INDEX, counts)
    assert not index.changes
    assert 2.0 < index.evaluate([102.])[0][0] < 2.3

    # The measurements agree with each other without the deviations of the years
    adjusted = [np.mean((index.values - index.deviations)[index.season == season]) for season in (0, 1)]
    assert adjusted[0] - adjusted[1] < 0.05
    assert index.deviations[0] - index.deviations[-1] > 0.08


def test_more_years_give_a_better_level():
    """ The deviations of single years average out, but the uncertainty common to all years remains. """

    one, four = [PopulationIndex(TABLE_INDEX, simulateCounts(2.2, meteors=400, n_cameras=300, seasons=seasons),
        table_error=10, year_scatter=0.1, systematic=0.04).level_error for seasons in ((0,), (0, 1, 2, 3))]
    assert one == pytest.approx(np.hypot(0.1, 0.04), rel=0.1)
    assert four == pytest.approx(np.hypot(0.05, 0.04), rel=0.1)


def test_reference_from_all_years():
    """ A single year uses the index from all years, and its own measurements are only kept for comparison. """

    slope = lambda sol: 2.4 - 0.2*(sol - 100)
    reference = PopulationIndex(TABLE_INDEX, simulateCounts(slope, meteors=400, seasons=(0, 1, 2)))
    curve = reference.evaluate([100.5, 104.5])

    # The level measured in one year deviates because of the cameras which were used in it
    year = PopulationIndex(TABLE_INDEX, simulateCounts(lambda sol: 0.85*slope(sol), meteors=400, seed=3),
        reference=reference)
    np.testing.assert_allclose(year.evaluate([100.5, 104.5]), curve)
    assert year.changes and "from all years" in str(year)
    assert np.exp(year.deviations[0]) == pytest.approx(0.85, abs=0.04)

    # The measurements follow the curve if this deviation is removed
    difference = year.values - year.deviations - reference.logIndex(year.sol)[0]
    assert np.sqrt(np.mean((difference/year.errors)**2)) < 1.6

    # A year without cameras of different depth uses the index from all years
    year = PopulationIndex(TABLE_INDEX, simulateCounts(3., n_cameras=1), reference=reference)
    np.testing.assert_allclose(year.evaluate([100.5, 104.5]), curve)
    assert year.measured and not len(year.values)

    # An index which was not measured or belongs to a different table value can't be a reference
    assert PopulationIndex(TABLE_INDEX, reference=PopulationIndex(TABLE_INDEX)).reference is None
    with pytest.raises(ValueError):
        PopulationIndex(2.5, reference=reference)
