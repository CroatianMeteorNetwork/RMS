""" Physical and numerical checks of the experimental meteor recovery integral. """

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import expit

from Utils.FluxEfficiency import blockRecoveryArea, recoveryArea


@pytest.mark.parametrize("r, slope", [(1.5, 2.0), (2.5, 4.67), (3.0, 1.2)])
def test_magnitude_integral(r, slope):
    """ Compare with direct integration over the bright and faint tails. """

    def density(mag):
        """ Expected detections per magnitude for unit reference flux.

        Arguments:
            mag: [float] Absolute peak magnitude.

        Return:
            [float] Detected fraction per magnitude relative to the flux at +6.5.
        """

        return np.log(r)*r**(mag - 6.5)*expit(slope*(4.2 - mag))

    expected = quad(density, -100, 350, points=[4.2], epsabs=1e-12)[0]
    assert recoveryArea([3, 7], r, 4.2, slope) == pytest.approx(10*expected, rel=1e-9)


def test_population_scaling():
    """ A sharp detector recovers the standard area law, including weighted durations. """

    assert recoveryArea([2, 3], 2, [5.5, 6.5], 1e8) == pytest.approx(4)
    assert recoveryArea([2, 3], 2, [5.5, 6.5], 1e8, reference_mag=5.5) == pytest.approx(8)
    expected = recoveryArea(2, 2, 5.5, 3) + recoveryArea(3, 2, 6.5, 5)
    assert recoveryArea([2, 3], 2, [5.5, 6.5], [3, 5]) == pytest.approx(expected)
    assert recoveryArea([], 2, [], 3) == 0


@pytest.mark.parametrize("area,r,midpoint,slope", [
    (1, 1, 5, 4), (1, np.inf, 5, 4), (1, 2, 5, np.log(2)), (1, 2, 5, 0.5),
    (1, 2, np.nan, 3), (1, 2, 5, np.inf), (-1, 2, 5, 4), ([1, 2], 2, [[4], [5]], 3)
])
def test_invalid_model(area, r, midpoint, slope):
    """ Invalid models cannot yield usable exposure. """

    with pytest.raises(ValueError):
        recoveryArea(area, r, midpoint, slope)


def test_local_speed_and_throughput():
    """ Two active layers, one masked cell and one cell at the radiant. """

    cfg = SimpleNamespace(rad_dist_min=10, ang_vel_min=4)
    blocks = (np.array([90, 100]), np.array([0, 1, 0, 0]), np.array([100, 200, 0, 100]),
        np.zeros(4), np.radians([0, 0, 0, 90]), np.array([0.5, 1, 0, 1]),
        np.array([1e5, 2e5, 0, 1e5]))

    def calibration(speed):
        """ Verify the angular speed at each block and supply a sharp reference curve.

        Arguments:
            speed: [ndarray] Angular speeds in degrees per second.

        Return:
            [tuple] Recovery midpoints and common slope per magnitude.
        """

        np.testing.assert_allclose(speed, np.degrees([0.2, 0.1]))
        return np.array([6.5, 5.5]), 1e8

    r = 10**0.4
    result = blockRecoveryArea(blocks, [0.4, 0.6], 0, 90, 20000, cfg, r, calibration)
    assert result == pytest.approx(40*0.5 + 120*0.25/r)

    # If no cell survives, the model is never evaluated.
    cfg.ang_vel_min = 20
    assert blockRecoveryArea(blocks, [0.4, 0.6], 0, 90, 20000, cfg, r, None) == 0
    with pytest.raises(ValueError):
        blockRecoveryArea(blocks, [1, 1], 0, 90, 20000, cfg, r, calibration)
