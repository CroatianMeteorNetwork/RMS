""" Tests of the SkyFit2 fits, the star detection tuning, the temporary catalogs and the state files.

- The test of the quick alignment with the config LM (SHIFT + Q) aligned at the time of the first frame of the FF
  file, not at the time of the image which the quick alignment it simulates uses.
- A radial model fitted to fewer stars than its distortion needs changed nothing, and SkyFit2 did not say that only
  the pointing could be fitted.
- The band ratio fit left out all saturated and variable stars without the fallback of the photometry fit, so with
  fewer than 3 stars left it reported the initial ratio with "Fit stddev: inf".
- An aborted star detection tuning left the values of its last probe in the config (intensity threshold, segment
  radius, max feature ratio, roundness threshold), and even a successful one left the last two.
- The catalogs read at another limiting magnitude for a moment (the deep catalog of the tuning, the probes of the
  catalog LM search and of the LM balancing, the tuned catalog of the NN fits) replaced the loaded catalog and the
  names and band magnitudes of its stars.
- A state reopened on the first image, not on the image it was saved on (the image handle is not saved with the
  state), and the best frame placeholder, which only exists in memory, was lost.

The tests run offscreen on a SkyFit2 PlateTool on a copy of the example station AU000A, and are skipped when Qt is
not available.
"""

from __future__ import print_function, division, absolute_import

import os
import shutil
import tarfile

import numpy as np
import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')


REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATIONS_ARCHIVE = os.path.join(REPO_DIR, "Tests", "ExampleStationData", "stations.tar.bz2")


@pytest.fixture(scope="module")
def qapp():
    """ The offscreen QApplication shared by the tests, skipped when Qt or pyqtgraph are not available. """

    pg = pytest.importorskip("pyqtgraph")

    app = pg.Qt.QtWidgets.QApplication.instance()
    if app is None:
        try:
            app = pg.Qt.QtWidgets.QApplication([])
        except Exception as e:
            pytest.skip("No Qt application could be created: {}".format(e))

    return app


@pytest.fixture(scope="module")
def skyfit2(qapp):
    """ The SkyFit2 module, skipped when it cannot import its Qt dependencies. """

    try:
        import Utils.SkyFit2 as SF
    except SystemExit:
        pytest.skip("SkyFit2 could not import its Qt dependencies")

    return SF


@pytest.fixture(scope="module")
def stationArchive(tmp_path_factory):
    """ The example station AU000A, extracted once per module. """

    if not os.path.isfile(STATIONS_ARCHIVE):
        pytest.skip("The example station archive is missing")

    out_dir = str(tmp_path_factory.mktemp("stations"))
    with tarfile.open(STATIONS_ARCHIVE, "r:bz2") as tar:
        members = [m for m in tar.getmembers() if m.name.startswith("Stations/AU000A")]
        tar.extractall(out_dir, members=members)

    return os.path.join(out_dir, "Stations", "AU000A")


@pytest.fixture
def stationDir(stationArchive, tmp_path):
    """ A fresh copy of the example station for each test. """

    dir_path = str(tmp_path/"AU000A")
    shutil.copytree(stationArchive, dir_path)

    return dir_path


@pytest.fixture
def quietMessages(skyfit2, monkeypatch):
    """ Do not show the SkyFit2 message boxes, and answer questions with Yes. """

    import RMS.Routines.CustomPyqtgraphClasses as CPC
    QtWidgets = skyfit2.QtWidgets

    monkeypatch.setattr(skyfit2, "qmessagebox", lambda *a, **k: None)
    monkeypatch.setattr(CPC, "qmessagebox", lambda *a, **k: None)

    yes = QtWidgets.QMessageBox.StandardButton.Yes
    monkeypatch.setattr(QtWidgets.QMessageBox, "question", staticmethod(lambda *a, **k: yes))
    for name in ("warning", "information", "critical"):
        monkeypatch.setattr(QtWidgets.QMessageBox, name, staticmethod(lambda *a, **k: None))


@pytest.fixture
def plateTool(qapp, skyfit2, stationDir, quietMessages):
    """ A SkyFit2 PlateTool on a fresh copy of the example station. """

    import RMS.ConfigReader as cr

    config = cr.loadConfigFromDirectory('.config', stationDir)
    pt = skyfit2.PlateTool(stationDir, config)
    qapp.processEvents()

    yield pt

    pt.close()
    pt.deleteLater()
    qapp.processEvents()


def pairBrightestStars(skyfit2, pt, n_stars, saturated=False):
    """ Pair the brightest catalog stars in the image with their own image positions.

    Arguments:
        skyfit2: [module] The SkyFit2 module.
        pt: [PlateTool] The plate tool.
        n_stars: [int] Number of stars to pair.

    Keyword arguments:
        saturated: [bool] Flag the paired stars as saturated. False by default.
    """

    from RMS.Astrometry.Conversions import date2JD

    # Image positions of the catalog stars at the time of the image, away from the edges
    jd = date2JD(*pt.img_handle.currentTime())
    x, y, _ = skyfit2.getCatalogStarsImagePositions(pt.catalog_stars, jd, pt.platepar)
    in_image = (x > 50) & (x < pt.platepar.X_res - 50) & (y > 50) & (y < pt.platepar.Y_res - 50)
    idx = np.where(in_image)[0]
    idx = idx[np.argsort(pt.catalog_stars[idx, 2])][:n_stars]

    # Pair them, with the intensity of their magnitude
    pt.paired_stars = skyfit2.PairedStars()
    for i in idx:
        ra, dec, mag = pt.catalog_stars[i][:3]
        pt.paired_stars.addPair(x[i], y[i], 2.5, 10**(-0.4*(mag - 12.0)), skyfit2.CatalogStar(ra, dec, mag),
            snr=50, saturated=saturated)


###################################################################################################
# FITS
###################################################################################################

def testFitWithTooFewStarsForDistortionSaysSo(skyfit2, plateTool):
    """ A fit of a radial model to fewer stars than its distortion needs tells the user that only the pointing
        was fitted. """

    pt = plateTool
    assert pt.platepar.distortion_type.startswith("radial")
    assert not pt.fit_only_pointing

    # Enough stars for a fit, but too few for the distortion
    n_stars = pt.platepar.poly_length
    assert n_stars >= pt.getMinFitStars()
    pairBrightestStars(skyfit2, pt, n_stars)

    pt.fitPickedStars()

    assert "Only the pointing was fitted" in pt.status_bar.currentMessage()


def testConfigLMQuickAlignUsesImageTime(skyfit2, plateTool, monkeypatch):
    """ The quick alignment test with the config LM aligns at the time of the image, as tryQuickAlignment does. """

    pt = plateTool

    # Note the times the alignment is called with
    calls = []

    def _align(config, platepar, calstars_time, detected_stars, **kwargs):
        calls.append(list(calstars_time))
        return platepar, config.catalog_mag_limit

    monkeypatch.setattr(skyfit2, "alignPlatepar", _align)

    pt.testQuickAlignWithConfigMagLimit()

    assert calls == [list(pt.img_handle.currentTime())]


###################################################################################################
# PHOTOMETRY
###################################################################################################

def testPhotometryExcludeListFallback(skyfit2):
    """ The exclusions are relaxed step by step until at least 3 stars remain. """

    # Enough stars left without the saturated and the variable ones
    saturated = [True, False, False, False, False, False]
    variable = [False, True, False, False, False, False]
    assert skyfit2.photometryExcludeList(saturated, variable) == [True, True, False, False, False, False]

    # The variable star has to be used
    saturated = [True, True, False, False, False]
    variable = [False, False, True, False, False]
    assert skyfit2.photometryExcludeList(saturated, variable) == [True, True, False, False, False]

    # The saturated stars have to be used as well
    saturated = [True, True, True, False]
    assert skyfit2.photometryExcludeList(saturated, [False]*4) == [False]*4


def testBandRatioFitWithSaturatedStars(skyfit2, plateTool, monkeypatch, capsys):
    """ The band ratio fit falls back to the saturated stars like the photometry fit, instead of reporting a
        ratio fitted to no stars. """

    import matplotlib.pyplot as plt

    pt = plateTool
    if getattr(pt, 'catalog_stars_bp', None) is None:
        pytest.skip("The example catalog has no BP/RP magnitudes")

    # No plot windows
    monkeypatch.setattr(plt, "show", lambda *args, **kwargs: None)

    # Only saturated stars paired
    pairBrightestStars(skyfit2, pt, 8, saturated=True)
    capsys.readouterr()

    pt.fitBandRatio()

    out = capsys.readouterr().out
    assert "Fit stddev:" in out
    assert "Fit stddev: inf" not in out


###################################################################################################
# STAR DETECTION TUNING
###################################################################################################

def testAbortedTuningRestoresConfig(plateTool):
    """ An aborted star detection tuning leaves the detection parameters of the config as they were loaded. """

    pt = plateTool
    names = ["max_stars", "intensity_threshold", "segment_radius", "max_feature_ratio", "roundness_threshold"]

    # Overrides which differ from the config, which the probes patch into the config
    pt.override_max_feature_ratio = pt.config.max_feature_ratio + 0.1
    pt.override_roundness_threshold = pt.config.roundness_threshold + 0.1
    before = {name: getattr(pt.config, name) for name in names}

    # Abort at the last step, after all the detection probes ran
    pt._findOptimalCatalogLM = lambda *args, **kwargs: None

    pt.tuneStarDetection()

    assert {name: getattr(pt.config, name) for name in names} == before


###################################################################################################
# CATALOG
###################################################################################################

def testCatalogProbeKeepsLoadedCatalog(plateTool):
    """ A temporary catalog read at another limiting magnitude leaves the loaded catalog and the data of its
        stars alone. """

    pt = plateTool
    catalog = pt.catalog_stars
    names = pt.catalog_stars_common_names
    n_stars = len(catalog)

    # A deeper catalog
    deep = pt.readCatalogStars(pt.cat_lim_mag + 2.0)

    assert len(deep) > n_stars
    assert pt.catalog_stars is catalog
    assert pt.catalog_stars_common_names is names
    assert (names is None) or (len(names) == n_stars)


def testOptimalCatalogLMSearchKeepsLoadedCatalog(plateTool):
    """ The catalog LM search of the tuning probes other limiting magnitudes without replacing the loaded
        catalog. """

    from RMS.Astrometry.Conversions import date2JD

    pt = plateTool
    catalog = pt.catalog_stars
    names = pt.catalog_stars_common_names

    # The detected stars of the image, (y, x, ...) in the CALSTARS order
    stars = np.array(pt.calstars[pt.img_handle.name()])
    jd = date2JD(*pt.img_handle.currentTime())

    pt._findOptimalCatalogLM(jd, stars[:, 1], stars[:, 0], target_matches=len(stars)//2)

    assert pt.catalog_stars is catalog
    assert pt.catalog_stars_common_names is names


###################################################################################################
# STATE FILES
###################################################################################################

@pytest.mark.parametrize("at_startup", [pytest.param(False, id="mid-session"), pytest.param(True, id="startup")])
def testStateOnPlaceholderReopensOnPlaceholder(skyfit2, plateTool, stationDir, qapp, at_startup):
    """ A state saved while the best frame placeholder (in memory only) is shown reopens on it, at its time,
        both when it is loaded at startup and in a running session. """

    import RMS.ConfigReader as cr

    pt = plateTool

    # Add a placeholder image, with the stars of the image, and go to it
    placeholder_name = "FF_AU000A_20250817_200000_000_0600000_placeholder.png"
    pt.calstars[placeholder_name] = pt.calstars[pt.img_handle.name()]
    img_width, img_height = pt.img.data.shape[:2]
    index = pt.img_handle.addMemoryFF(placeholder_name,
        skyfit2.ffStructFromImage(np.full((img_height, img_width), 24, dtype=np.uint8)))
    pt.nextImg(n=index - pt.img_handle.current_ff_index)
    saved_time = pt.img_handle.currentTime()
    assert pt.img_handle.name() == placeholder_name

    pt.saveState()

    # Load the state the way SkyFit2 does it for a state given on the command line (without __init__), or in
    #   another running session
    if at_startup:
        pt2 = skyfit2.PlateTool.__new__(skyfit2.PlateTool)
        super(skyfit2.PlateTool, pt2).__init__()
    else:
        config = cr.loadConfigFromDirectory('.config', stationDir)
        pt2 = skyfit2.PlateTool(stationDir, config)

    try:
        pt2.loadState(stationDir, 'skyFitMR_latest.state')
        qapp.processEvents()

        # On the placeholder, at its time, with its image, and nothing written to the data directory
        assert pt2.img_handle.name() == placeholder_name
        assert pt2.img_handle.currentTime() == saved_time
        assert np.all(pt2.img_handle.loadChunk().avepixel == 24)
        assert not any("_placeholder" in file_name for file_name in os.listdir(stationDir))
        assert 'memory_ffs' not in vars(pt2)

    finally:
        pt2.close()
        pt2.deleteLater()
        qapp.processEvents()
