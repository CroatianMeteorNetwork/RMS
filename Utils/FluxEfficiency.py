""" Experimental meteor recovery integrals for comparison with the standard flux calculation.

    The caller supplies a calibration and any radiant elevation weighting. There is no default
    calibration. The returned area already refers to the reference magnitude.
"""

import numpy as np

from RMS.Math import angularSeparation


def recoveryArea(area, population_index, peak_mag_50, slope, reference_mag=6.5):
    """ Integrate logistic detection probability against a power-law magnitude distribution.

    For magnitude m, recovery is 1/(1 + exp(slope*(m - peak_mag_50))). The incident density
    per unit reference flux is log(r)*r**(m - reference_mag), with r the population index.
    Substituting t = exp(slope*(m - peak_mag_50)) gives the integral of
    t**(u - 1)/(1 + t) over positive t, equal to pi/sin(pi*u) for u = log(r)/slope in (0, 1).

    Arguments:
        area: [array] One geometric area per sample, including height and duration weights.
        population_index: [float] Count ratio per magnitude, greater than one.
        peak_mag_50: [array] Absolute peak magnitude at 50 percent recovery per sample.
        slope: [array] Positive log-odds loss per magnitude, scalar or one per sample.

    Keyword arguments:
        reference_mag: [float] Faint limit of the reference population.

    Return:
        [float] Effective area in the same units as the input areas.
    """

    # Reject divergent faint tails and ambiguous broadcasting across samples.
    if not np.isfinite(population_index) or population_index <= 1 or not np.isfinite(reference_mag):
        raise ValueError("Expected a finite reference magnitude and population index above one")

    area = np.atleast_1d(np.asarray(area, dtype=float))
    if area.ndim != 1 or not np.all(np.isfinite(area)) or np.any(area < 0):
        raise ValueError("Areas must be a vector of finite nonnegative values")

    peak_mag_50 = np.broadcast_to(np.asarray(peak_mag_50, dtype=float), area.shape)
    slope = np.broadcast_to(np.asarray(slope, dtype=float), area.shape)
    log_r = np.log(population_index)
    if not np.all(np.isfinite(peak_mag_50)) or not np.all(np.isfinite(slope)) or np.any(slope <= log_r):
        raise ValueError("Expected finite midpoints and slopes greater than log(population_index)")

    # NumPy uses the normalized sinc, so the sharp-cutoff limit of the divisor is one.
    with np.errstate(over='raise', invalid='raise'):
        return float(np.sum(area*np.exp(log_r*(peak_mag_50 - reference_mag))/np.sinc(log_r/slope)))


def blockRecoveryArea(blocks, weights, radiant_azim, radiant_elev, v_init, flux_config,
                      population_index, calibration):
    """ Evaluate recovery at each unmasked height and field position for a single time bin.

    Arguments:
        blocks: [tuple] Geometry from Flux._areaBlocks, with angles in radians and ranges in metres.
        weights: [array] Height probabilities in layer order, summing to one.
        radiant_azim: [float] Apparent radiant azimuth in degrees.
        radiant_elev: [float] Apparent radiant elevation in degrees.
        v_init: [float] Apparent speed in metres per second.
        flux_config: [FluxConfig] Provides the radiant distance and angular speed cuts.
        population_index: [float] Count ratio per magnitude.
        calibration: [callable] Given angular speeds in degrees per second, return the instrumental
            peak magnitudes at 50 percent recovery and the positive log-odds slopes. Include
            trailing in this calibration. Range and field sensitivity are applied here.

    Return:
        [float] Area in square metres at +6.5 before any radiant elevation weighting.
    """

    heights, layer, area, azim, elev, sensitivity, distance = blocks
    weights = np.asarray(weights, dtype=float)
    if weights.shape != (len(heights),) or np.any(weights < 0) or not np.isclose(weights.sum(), 1.0):
        raise ValueError("Expected a probability for every height layer")
    if not np.all(np.isfinite([radiant_azim, radiant_elev, v_init])) or v_init <= 0:
        raise ValueError("Expected a finite radiant and positive speed")

    # Skip unused layers and masked blocks before taking logarithms or dividing by range.
    weighted = area*weights[layer]
    if not np.all(np.isfinite(weighted)) or np.any(weighted < 0):
        raise ValueError("Invalid weighted block area")
    active = weighted > 0
    for values in (azim, elev, distance, sensitivity):
        if not np.all(np.isfinite(values[active])):
            raise ValueError("Non-finite active block geometry")
    if np.any(distance[active] <= 0) or np.any(sensitivity[active] < 0):
        raise ValueError("Invalid range or sensitivity")

    active &= sensitivity > 0
    separation = angularSeparation(np.radians(radiant_azim), np.radians(radiant_elev),
        azim[active], elev[active])
    speed = np.degrees(v_init*np.sin(separation)/distance[active])
    keep = (np.degrees(separation) >= flux_config.rad_dist_min) & (speed >= flux_config.ang_vel_min)

    # Convert the instrumental threshold to a peak magnitude at 100 km once per block.
    if not np.any(keep):
        return 0.0
    midpoint, slope = calibration(speed[keep])
    throughput = sensitivity[active][keep]*(1e5/distance[active][keep])**2
    absolute = np.asarray(midpoint) + 2.5*np.log10(throughput)
    return recoveryArea(weighted[active][keep], population_index, absolute, slope)
