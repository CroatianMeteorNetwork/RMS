""" Tests of the parsing of the file names in the [Calibration] section of the config file: a name set in the config
file must reach the option the rest of RMS reads.
"""

from __future__ import print_function, division, absolute_import

from RMS import ConfigReader as cr


def _parseCalibrationOptions(options):
    """ Parse a minimal [Calibration] section with the given options into a default config.

    Arguments:
        options: [dict] Option names and the values as they would be written in the config file.

    Return:
        config: [Config] Default config with the [Calibration] section parsed.
    """

    parser = cr.RawConfigParser()
    parser.add_section('Calibration')

    for option, value in options.items():
        parser.set('Calibration', option, value)

    config = cr.Config()
    cr.parseCalibration(config, parser)

    return config


def testFluxRecalibratedPlateparsName():
    """ A custom name of the flux recalibrated platepars file is used, as the name of the other recalibrated
    platepars file is.
    """

    config = _parseCalibrationOptions({
        'platepars_flux_recalibrated_name': 'custom_flux_platepars.json',
        'platepars_recalibrated_name': 'custom_platepars.json',
    })

    assert config.platepars_flux_recalibrated_name == 'custom_flux_platepars.json'
    assert config.platepars_recalibrated_name == 'custom_platepars.json'

    # The misspelled attribute the parser used to set is not created
    assert not hasattr(config, 'platepar_flux_recalibrated_name')


def testFluxRecalibratedPlateparsNameDefault():
    """ Without the option in the config file, the default name is kept. """

    config = _parseCalibrationOptions({})

    assert config.platepars_flux_recalibrated_name == 'platepars_flux_recalibrated.json'
