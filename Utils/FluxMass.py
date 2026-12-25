""" Convert the magnitudes of shower meteors to masses, and the population index to the mass index.

The mass of a meteoroid follows from the light which it radiates during its whole flight, and not only from the
brightness at the peak. How long a meteor of a given brightness shines depends on the structure of the meteoroid, so the
conversion is different for every shower. It was measured with light curves from cameras which record meteors down to
about +7 mag. The light curves of the GMN cameras aren't used, because they miss the faint beginnings and ends, and
bright meteors are saturated.

The values are in share/flux_masses.csv and the method is described in Guides/FluxGeometry.md.
"""

from __future__ import print_function, division, absolute_import

import os
import re

import numpy as np


# Peak magnitude of the masses in the table
MASS_REFERENCE_MAG = 1.5

# Relation for showers without light curves: the mean slope of the measured showers and the mean mass in kg at the
#   reference magnitude for 40 km/s, which decreases as the speed to the power of -2.89. The slopes of the measured
#   showers scatter by 0.21 and their masses by 15%.
MEAN_MASS_SLOPE = 2.47
MEAN_REFERENCE_MASS = 6.7e-6
MEAN_MASS_SPEED_EXPONENT = -2.89


class MassRelation(object):
    """ Relation between the peak magnitude M and the mass m of the meteoroids of a shower:

        log10(m) = log10(reference_mass) - (M - 1.5)/slope

    The magnitudes are those of the GMN cameras at 100 km, for a radiant at the zenith. The fluxes refer to the same
    magnitudes.
    """

    def __init__(self, reference_mass, slope, measured):
        """
        Arguments:
            reference_mass: [float] Mass of a meteoroid which makes a meteor with a peak of +1.5 mag (kg).
            slope: [float] Change of the magnitude if the mass changes by a factor of 10.
            measured: [bool] True if the values are from light curves of this shower, False if they are the mean of
                other showers.
        """

        self.reference_mass = reference_mass
        self.slope = slope
        self.measured = measured


    def mass(self, mag):
        """ Mass of a meteoroid in kg, given the absolute peak magnitude of the meteor. """

        return self.reference_mass*10**((MASS_REFERENCE_MAG - mag)/self.slope)


    def massIndex(self, population_index):
        """ Differential mass index, given the population index. """

        return 1 + self.slope*np.log10(population_index)


    def populationIndex(self, mass_index):
        """ Population index, given the differential mass index. """

        return 10**((mass_index - 1)/self.slope)



def loadMassRelation(config, shower_code, v_init=np.nan):
    """ Load the relation between the magnitudes and the masses of a shower.

    Arguments:
        config: [Config object]
        shower_code: [str] Code of the shower in capital or small letters. Outbursts of a single year (e.g. oAND2021)
            use the values of the annual shower.

    Keyword arguments:
        v_init: [float] Initial speed in m/s. It's only used for the masses of showers without light curves.

    Return:
        [MassRelation] The mean relation of the measured showers if there are no light curves of this shower.
    """

    # Find the annual shower of an outburst
    shower_code = shower_code.upper()
    outburst = re.match(r"O([A-Z]{3})\d{4}$", shower_code)
    if outburst:
        shower_code = outburst.group(1)

    # Look for the shower in the table, where the masses are in milligrams
    with open(os.path.join(config.shower_path, config.flux_masses_file_name)) as f:
        for line in f:

            if line.startswith("#") or not line.strip():
                continue

            entry = [value.strip() for value in line.split("|")]
            if entry[0] == shower_code:
                return MassRelation(1e-6*float(entry[7]), float(entry[4]), True)

    return MassRelation(MEAN_REFERENCE_MASS*(v_init/40e3)**MEAN_MASS_SPEED_EXPONENT, MEAN_MASS_SLOPE, False)
