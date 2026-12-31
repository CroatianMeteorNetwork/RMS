""" Checks for the conversion of magnitudes to masses. """

import datetime
import os
from types import SimpleNamespace

import numpy as np
import pytest

from RMS.ConfigReader import Config
from Utils import Flux, FluxBatch
from Utils.FluxFitActivityCurve import loadFluxCSV
from Utils.FluxMass import loadMassRelation, referenceMass, trailLuminousEfficiency


@pytest.mark.parametrize('speed, efficiency', [(15, 0.60), (20, 1.02), (31, 1.40), (40, 1.25), (67, 0.45)])
def test_luminous_efficiency(speed, efficiency):
    """ The efficiency of the whole trail is the highest at about 31 km/s. """

    assert 100*trailLuminousEfficiency(1e3*speed) == pytest.approx(efficiency, abs=0.006)
    assert trailLuminousEfficiency(31e3) >= trailLuminousEfficiency(1e3*speed)


def test_reference_mass():
    """ The kinetic energy of the meteoroid multiplied by the efficiency is the energy of the light. """

    # The cameras which recorded the light curves would measure this meteor at +1.7 mag
    mass = referenceMass(40e3, 0.2)
    radiated_energy = 945*10**(-0.4*1.7)*0.2
    assert 0.5*mass*40e3**2*0.0125 == pytest.approx(radiated_energy, rel=0.005)


def test_table():
    """ The masses in the table follow from the speeds and the durations of the light. """

    config = Config()
    with open(os.path.join(config.shower_path, config.flux_masses_file_name)) as f:
        entries = [[value.strip() for value in line.split('|')] for line in f if not line.startswith('#')]
    assert len(entries) == 29

    for code, _, speed, _, slope, _, duration, mass, _ in entries:

        # The table has the speeds and durations with three digits
        assert float(mass) == pytest.approx(1e6*referenceMass(1e3*float(speed), float(duration)), rel=0.01)

        # The mean relation describes all showers, but the light curves of the Taurids are longer
        relation, mean = [loadMassRelation(config, name, 1e3*float(speed)) for name in (code, 'XXX')]
        assert relation.measured and not mean.measured
        assert relation.mass(1.5)/mean.mass(1.5) == pytest.approx(1.5 if code in ('STA', 'NTA') else 1.05, rel=0.35)
        assert float(slope) == pytest.approx(mean.slope, abs=0.45)


@pytest.mark.parametrize('code, slope, mass', [('GEM', 2.73, 4.80e-6), ('gem', 2.73, 4.80e-6),
    ('oAND2021', 2.42, 32.8e-6)])
def test_measured_shower(code, slope, mass):
    """ Outbursts have the values of the annual shower, and the slope belongs to both the mass and the mass index. """

    relation = loadMassRelation(Config(), code)
    assert relation.measured
    assert relation.mass(1.5) == pytest.approx(mass)
    assert relation.mass(1.5 + slope) == pytest.approx(mass/10)
    assert relation.massIndex(10) == pytest.approx(1 + slope)
    np.testing.assert_allclose(relation.massIndex(relation.populationIndex(np.array([1.5, 2.]))), [1.5, 2.])


@pytest.mark.parametrize('code', ['AUR', 'oM2024H1', 'oWir2023'])
def test_other_shower(code):
    """ Showers without light curves have the mean relation. The speed is only needed for the masses. """

    relation = loadMassRelation(Config(), code, 66.5e3)
    assert not relation.measured
    assert relation.mass(1.5) == pytest.approx(2.32e-6, rel=0.01)
    assert loadMassRelation(Config(), code).massIndex(2.) == pytest.approx(1 + 2.47*np.log10(2))


@pytest.mark.parametrize('block_geometry', [True, False])
def test_batch(monkeypatch, tmp_path, block_geometry):
    """ The new calculation gives the masses and the mass index of the shower. The original one doesn't change. """

    # Five hours with 10 meteors in every bin
    grid = np.radians(261. + 0.01*np.arange(21))
    values = np.ones(20)
    row = (grid, [datetime.datetime(2025, 12, 13)], 10*values, 1e9*values, values, 4*values, 45*values, 90*values,
        20*values, 36e3*values) + ((1.5*values,) if block_geometry else ())
    monkeypatch.setattr(FluxBatch, 'computeTimeIntervalsParallel', lambda *a, **k: [])
    monkeypatch.setattr(FluxBatch, 'loadShower', lambda *a, **k: SimpleNamespace(name='GEM'))
    monkeypatch.setattr(FluxBatch, 'calculateFixedBins', lambda *a, **k: (grid, []))
    monkeypatch.setattr(FluxBatch, 'computeBatchFluxParallel', lambda *a, **k: ([], [('XX0001', row)], [], [2.]))
    fbr = FluxBatch.fluxBatch(Config(), 'GEM', Flux.calculateMassIndex(2.), [], min_meteors=50, min_tap=0,
        min_bin_duration=0., block_geometry=block_geometry, measure_index=False, metadata_dir=str(tmp_path))

    # Read the values from the table with the results
    path = FluxBatch.saveBatchFluxCSV(fbr, str(tmp_path), 'flux')
    meta = loadFluxCSV(path).meta
    assert meta['r'] == 2.
    if block_geometry:
        assert meta['s'] == pytest.approx(1 + 2.73*np.log10(2), abs=0.005)
        assert meta['m_lim @ +6.5M'] == pytest.approx(4.80e-6*10**(-5/2.73), rel=0.01)
        assert meta['Mass slope'] == 2.73
    else:
        assert meta['s'] == pytest.approx(1 + 2.5*np.log10(2), abs=0.005)
        assert meta['m_lim @ +6.5M'] == pytest.approx(Flux.massVerniani(6.5, 36.), rel=0.01)
        assert 'Mass slope' not in meta
