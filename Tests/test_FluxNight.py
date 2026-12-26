""" Checks of the flux of one simulated night of a station. """

import datetime
from types import SimpleNamespace

import numpy as np
import pytest

from RMS.Astrometry.Conversions import apparentAltAz2TrueRADec, datetime2JD, raDec2Vector, \
    trueRaDec2ApparentAltAz, vector2RaDec
from RMS.ConfigReader import Config
from RMS.Formats.Platepar import Platepar
from RMS.Formats.Showers import FluxShowers, loadRadiantShowers
from RMS.Math import vectNorm
from Utils import Flux, ShowerAssociation


FF_NAME = 'FF_XX0001_20260620_010000_000_0000000.fits'


@pytest.fixture
def config():
    """ Configuration of a station in the Mediterranean. """

    config = Config()
    config.stationID = 'XX0001'
    config.latitude, config.longitude, config.elevation, config.fps = 35., 15., 100., 25.

    return config


@pytest.fixture
def computeNight(config, tmp_path, monkeypatch):
    """ Function which computes the fixed bins of a clear night in June 2026 without meteors of the given shower. """

    platepar = Platepar()
    platepar.lat, platepar.lon, platepar.elev = config.latitude, config.longitude, config.elevation
    platepar.X_res, platepar.Y_res, platepar.F_scale, platepar.mag_lev = 1280, 720, 15., 10.
    platepar.RA_d, platepar.dec_d = 280., 60.
    platepar.updateRefAltAz()
    areas = Flux.collectingArea(platepar, ht_min=70, ht_max=120, dht=10, elev_limit=20)

    # The station recorded meteors, but none of them belongs to the shower
    monkeypatch.setattr(Flux, 'readFTPdetectinfo', lambda *args: [FF_NAME])
    monkeypatch.setattr(Flux.Platepar, 'findBestPlatepar', staticmethod(lambda *args: platepar))
    monkeypatch.setattr(Flux, 'loadRecalibratedPlatepar', lambda *args, **kwargs: {FF_NAME: platepar})
    monkeypatch.setattr(Flux, 'getMaskFile', lambda *args, **kwargs: None)
    monkeypatch.setattr(Flux, 'getSensorCharacterization', lambda *args, **kwargs: {FF_NAME: [2.]})
    monkeypatch.setattr(Flux, 'getCollectingArea', lambda *args, **kwargs: (areas, 1.))
    monkeypatch.setattr(Flux, 'showerAssociation', lambda *args, **kwargs: ({}, []))

    def run(shower_code, **kwargs):
        start = datetime.datetime(2026, 6, 20, 0, 0)
        interval = (start, start + datetime.timedelta(hours=3))
        grid, years = Flux.calculateFixedBins([interval], [], SimpleNamespace(name=shower_code, mass_index=1.7))

        # The folder of the tables is different for every run, so nothing is read from an earlier one
        metadata_dir = tmp_path/'run{:d}'.format(len(list(tmp_path.iterdir())))
        metadata_dir.mkdir()
        return Flux.computeFlux(config, str(tmp_path), str(tmp_path/'FTPdetectinfo.txt'), shower_code, *interval, 1.7,
            forced_bins=(years[0][1], grid), compute_single=False, show_plots=False, metadata_dir=str(metadata_dir),
            **kwargs)[-1]

    return run


@pytest.mark.parametrize('block_geometry', [False, True])
def test_radiant_without_meteors(config, computeNight, block_geometry):
    """ The area of a night without meteors of the shower is computed for the radiant with which meteors are assigned.
        It can be several degrees away from the one in the general list of showers.
    """

    _, times, numbers, areas, _, _, elevations = computeNight('PPS', block_geometry=block_geometry)[:7]
    middle = len(elevations)//2
    jd = (datetime2JD(times[middle]) + datetime2JD(times[middle + 1]))/2

    flux_shower = FluxShowers(config).showerObjectFromCode('PPS')
    general_shower, = [shower for shower in loadRadiantShowers(config) if shower.name == 'PPS']
    expected = []
    for shower in (flux_shower, general_shower):
        ra, dec, _ = shower.computeApparentRadiant(config.latitude, config.longitude, jd)
        expected.append(trueRaDec2ApparentAltAz(ra, dec, jd, config.latitude, config.longitude, refraction=False)[1])

    assert not np.any(numbers)
    assert np.sum(areas) > 0
    assert abs(expected[0] - expected[1]) > 3
    assert elevations[middle] == pytest.approx(expected[0], abs=0.1)


def test_reference_height(computeNight):
    """ The height in the table of showers sets the collecting area of the new calculation. The usual one keeps the
        height of the velocity model.
    """

    areas = {(blocks, height): np.sum(computeNight('PPS', block_geometry=blocks, ref_height=height)[3])
        for blocks in (False, True) for height in (None, 85.)}
    assert areas[False, None] > 0
    assert areas[False, 85.] == pytest.approx(areas[False, None], rel=1e-6)
    assert abs(areas[True, 85.]/areas[True, None] - 1) > 0.02


def simulateMeteors(config, shower, time, number=60):
    """ Detections of meteors which come exactly from the radiant of a shower. """

    jd = datetime2JD(time)
    shower.computeApparentRadiant(config.latitude, config.longitude, jd)
    radiant = vectNorm(raDec2Vector(shower.ra, shower.dec))
    generator = np.random.default_rng(1)

    meteors = []
    while len(meteors) < number:

        # Take directions high in the sky which aren't close to the radiant
        ra, dec = apparentAltAz2TrueRADec(generator.uniform(0, 360), generator.uniform(40, 85), jd, config.latitude,
            config.longitude, refraction=False)
        middle = vectNorm(raDec2Vector(ra, dec))
        distance = np.arccos(np.dot(radiant, middle))
        if not np.radians(25) < distance < np.radians(80):
            continue

        # Move them away from the radiant at the speed of a meteor of the shower at a distance of 110 km
        direction = vectNorm(np.cross(np.cross(radiant, middle), middle))
        steps = shower.v_init*np.sin(distance)/110e3*(np.arange(13) - 6)/config.fps
        path = [vector2RaDec(middle*np.cos(step) + direction*np.sin(step)) for step in steps]
        measurements = [[1, float(i), 0., 0., ra, dec, 0., 0., 100., 2., 0., 0., 0.]
            for i, (ra, dec) in enumerate(path)]

        name = 'FF_XX0001_{:s}_000_{:07d}.fits'.format(time.strftime('%Y%m%d_%H%M%S'), len(meteors))
        meteors.append((name, 'XX0001', 1., len(measurements), config.fps, 0, 0, 0, 0, 0, 0, measurements))

    return meteors


@pytest.mark.parametrize('code, time, excluded', [('oCCY2025', (2025, 9, 15, 20), 'oCCY2020'),
    ('oCCY2020', (2020, 9, 15, 20), 'oCCY2025'), ('oAND2021', (2021, 11, 28, 20), 'AND'),
    ('AND', (2021, 11, 28, 20), 'oAND2021')])
def test_meteors_of_outbursts(config, monkeypatch, code, time, excluded):
    """ An outburst only takes meteors in its own year, and other entries of the same shower don't take any from the one
        whose flux is computed.
    """

    time = datetime.datetime(*time)
    showers = FluxShowers(config)
    target = showers.showerObjectFromCode(code)
    meteors = simulateMeteors(config, showers.showerObjectFromCode(code), time)
    monkeypatch.setattr(ShowerAssociation, 'readFTPdetectinfo', lambda *args, **kwargs: meteors)

    def assign(**kwargs):
        associations, _ = ShowerAssociation.showerAssociation(config, [__file__], flux_showers=True, **kwargs)
        return [shower.name for _, shower in associations.values() if shower is not None]

    # Without a target, only outbursts of other years are left out
    names = assign()
    assert (excluded in names) == showers.showerObjectFromCode(excluded).isActiveSeason(time, time)

    # A few meteors fit other showers better by chance
    names = assign(target_shower=target)
    assert excluded not in names
    assert names.count(code) > 0.8*len(meteors)
