"""
Tests of the weights of SkyFit2's photometric fit and of the S/N shown with the paired stars.

The fit was weighted by clip(S/N, 0, 10)/10 on the S/N of the CALSTARS files (or of the picks), the CCD equation,
whose scale depends on the version of the file and the camera. The weights now come from the magnitude error of
every star (the S/N of its flux: the S/N against the sky of its own measurement and the flux floor of the night),
with a systematic error of 0.1 mag, and the S/N shown with the stars is the S/N against the sky.

The SkyFit2 test runs offscreen on a copy of the example station AU000A, and is skipped when Qt is not available.
"""

import os
import shutil
import tarfile

import numpy as np
import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import RMS.ConfigReader as cr
from RMS.Formats import CALSTARS


REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATIONS_ARCHIVE = os.path.join(REPO_DIR, "Tests", "ExampleStationData", "stations.tar.bz2")


@pytest.fixture(scope="module")
def skyfit2():
    """ The SkyFit2 module, skipped without Qt. """

    pytest.importorskip("pyqtgraph")
    try:
        import Utils.SkyFit2 as SF
    except SystemExit:
        pytest.skip("SkyFit2 could not import its Qt dependencies")

    return SF


def testPhotometryWeights(skyfit2):
    """ The weight of a star is the inverse of its magnitude error (from the S/N of its flux) and the systematic
        error; a star without a S/N gets the median weight. """

    from RMS.Routines.SkyNoise import magnitudeError, snrTotal

    intens = np.array([1000.0, 1000.0, 1000.0, 1000.0])
    snr = np.array([5.0, 20.0, 200.0, np.nan])
    weights = skyfit2.photometryWeights(intens, snr, 0.03)

    # The expected weights of the first three stars
    mag_err = magnitudeError(snrTotal(intens[:3], intens[:3]/snr[:3], flux_floor=0.03))
    assert np.allclose(weights[:3], 1/np.sqrt(mag_err**2 + skyfit2.PHOTOMETRY_SYSTEMATIC_MAG**2))

    # Fainter stars weigh less, the bright ones are limited by the floor and the systematic error
    assert weights[0] < weights[1] < weights[2] < 1/skyfit2.PHOTOMETRY_SYSTEMATIC_MAG
    assert weights[3] == pytest.approx(np.median(weights[:3]))


@pytest.fixture
def plateTool(skyfit2, tmp_path, monkeypatch):
    """ A SkyFit2 PlateTool on a fresh copy of the example station. """

    from pyqtgraph.Qt import QtWidgets
    import RMS.Routines.CustomPyqtgraphClasses as CPC

    if not os.path.isfile(STATIONS_ARCHIVE):
        pytest.skip("The example station archive is missing")
    out_dir = str(tmp_path/"stations")
    with tarfile.open(STATIONS_ARCHIVE, "r:bz2") as tar:
        members = [m for m in tar.getmembers() if m.name.startswith("Stations/AU000A")]
        tar.extractall(out_dir, members=members)
    station = os.path.join(out_dir, "Stations", "AU000A")

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    monkeypatch.setattr(skyfit2, "qmessagebox", lambda *a, **k: None)
    monkeypatch.setattr(CPC, "qmessagebox", lambda *a, **k: None)

    def make(version2=False):
        if version2:
            name = sorted(n for n in os.listdir(station) if n.startswith("CALSTARS"))[0]
            star_list, frames = CALSTARS.readCALSTARS(station, name)
            CALSTARS.writeCALSTARS(star_list, station, name, "AU000A", 720, 1280, chunk_frames=frames,
                                   snr_noise={'noise_factor': 2.0, 'flux_floor': 0.037})
        pt = skyfit2.PlateTool(station, cr.loadConfigFromDirectory('.config', station))
        app.processEvents()
        return pt

    tools = []

    def factory(version2=False):
        tools.append(make(version2))
        return tools[-1]

    yield factory

    for pt in tools:
        pt.close()
        pt.deleteLater()
    app.processEvents()


def pairDetectedStars(SF, pt, n):
    """ Pair n detected stars as the automatic pairing does, with magnitudes following their intensities. """

    star_data = np.array(pt.getDetectedStars())[:n]
    ra_dec = np.array(pt.platepar.star_list)[:n, 4:6]
    for (y, x, intens, _, fwhm, _, snr, nsat), (ra, dec) in zip(star_data, ra_dec):
        star = pt.tagDetectedStarPair(SF.CatalogStar(ra, dec, 12 - 2.5*np.log10(intens)))
        pt.paired_stars.addPair(x, y, fwhm, intens, star, snr=snr, saturated=(nsat > 0))

    return star_data


def testPhotometryFitWeightedByMagnitudeErrors(skyfit2, plateTool, monkeypatch):
    """ The photometric fit is weighted by the errors of the magnitudes of the pairs from their S/N against the
        sky, and the S/N kept for the display is that S/N. """

    SF = skyfit2
    pt = plateTool()
    pt.paired_stars = SF.PairedStars()
    star_data = pairDetectedStars(SF, pt, 15)

    # Record the weights of the fit
    calls = []
    orig = SF.photometryFit

    def record(*args, **kwargs):
        calls.append(kwargs.get('weights'))
        return orig(*args, **kwargs)

    monkeypatch.setattr(SF, "photometryFit", record)
    pt.photometry()

    # The weights from the S/N against the sky of the pairs and the floor of the image
    snr = pt.limitingMagnitudeSNR(star_data[:, 1], star_data[:, 0], star_data[:, 2], star_data[:, 4],
                                  sources=['extractor']*15)
    assert np.allclose(pt.photom_snr, snr, equal_nan=True)
    expected = SF.photometryWeights(star_data[:, 2], snr, pt.photometryFluxFloor())
    assert np.allclose(calls[0], expected)

    # Not the old weights on the S/N of the CALSTARS file
    assert not np.allclose(calls[0]/np.sum(calls[0]), np.clip(star_data[:, 6], 0, 10)/np.sum(
        np.clip(star_data[:, 6], 0, 10)))


def testPhotometryFluxFloorOfTheNight(skyfit2, plateTool):
    """ The flux floor of the photometry is the one of a CALSTARS file with the S/N against the sky, else the one
        measured with the noise of the limiting magnitude on the image of the photometry, else the fixed one (not
        the floor of another image or station). """

    from RMS.Routines.SkyNoise import FLUX_FLOOR_FF

    SF = skyfit2

    # An older file: the fixed floor until the noise was measured, then the measured one
    pt = plateTool()
    assert pt.photometryFluxFloor() == FLUX_FLOOR_FF
    pt.paired_stars = SF.PairedStars()
    pairDetectedStars(SF, pt, 15)
    pt.photometry()
    key, measured = pt._lm_noise_factor_cache
    floors = [floor for _, floor in measured.values()]
    assert 0.0 <= pt.photometryFluxFloor() < 0.3
    assert pt.photometryFluxFloor() == pytest.approx(np.median(floors))

    # The floor of another image (e.g. before the image changed) is not used for this one
    pt._lm_noise_factor_cache = ((1, 1), {(2.0, 4, 0.5, 0.8, 1.0): (2.0, 0.5)})
    assert pt.photometryFluxFloor() == FLUX_FLOOR_FF
    assert key == pt.limitingMagnitudeImageKey(pt.limitingMagnitudeImage())

    # A new station starts without the floors of the previous one
    pt._lm_noise_factor_cache = (key, measured)
    pt._resetStationState()
    assert pt._lm_noise_factor_cache is None
    assert pt.photometryFluxFloor() == FLUX_FLOOR_FF

    # A file with the S/N against the sky: its floor
    pt = plateTool(version2=True)
    assert pt.photometryFluxFloor() == pytest.approx(0.037)
