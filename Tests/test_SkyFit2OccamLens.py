""" Tests of the Occam-Bayes lens in SkyFit2 (the fit itself is tested in test_OccamLens.py).

- The option freezes those which the lens does not use, as they are: neither the mouse nor their keys change
  them.
- The fit of the paired stars goes through the lens only when the option is on, and gives a radial7-odd
  platepar. Auto Fit ends with it.
- Pairs which do not give a lens leave the platepar as it was.
- The state file keeps the option, and an old state file without it loads with the option off.

The tests run offscreen on a SkyFit2 PlateTool on a copy of the example station AU000A, and are skipped when
Qt is not available.
"""

from __future__ import print_function, division, absolute_import

import copy
import os
import shutil
import tarfile

import numpy as np
import pytest

from RMS.Routines.SkyFitHelp import buildHelpTopic

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')


REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATIONS_ARCHIVE = os.path.join(REPO_DIR, "Tests", "ExampleStationData", "stations.tar.bz2")

# Check boxes and lists of the Fit Parameters tab which the Occam-Bayes lens does not use, and those which it
#   does
FROZEN = ["fit_only_pointing", "fixed_scale", "eqAspect", "asymmetryCorr", "decenteringCorr", "fdistortion",
          "distortion_type"]
USED = ["refraction", "exactReverse"]

# Attributes of the platepar which hold the astrometric fit
FIT_ATTRIBUTES = ["RA_d", "dec_d", "pos_angle_ref", "F_scale", "distortion_type", "equal_aspect",
                  "asymmetry_corr", "force_distortion_centre", "decentering_corr", "x_poly_fwd", "x_poly_rev",
                  "y_poly_fwd", "y_poly_rev"]


@pytest.fixture(scope="module")
def qapp():
    """ The offscreen QApplication shared by the tests, skipped when Qt or pyqtgraph are not available.

    Return:
        [QApplication] The application.
    """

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
    """ The SkyFit2 module, skipped when it cannot import its Qt dependencies.

    Return:
        [module] The SkyFit2 module.
    """

    try:
        import Utils.SkyFit2 as SF
    except SystemExit:
        pytest.skip("SkyFit2 could not import its Qt dependencies")

    return SF


@pytest.fixture(scope="module")
def stationArchive(tmp_path_factory):
    """ The example station AU000A, extracted once per module.

    Return:
        [str] Path of the directory of the station.
    """

    if not os.path.isfile(STATIONS_ARCHIVE):
        pytest.skip("The example station archive is missing")

    out_dir = str(tmp_path_factory.mktemp("stations"))
    with tarfile.open(STATIONS_ARCHIVE, "r:bz2") as tar:
        members = [m for m in tar.getmembers() if m.name.startswith("Stations/AU000A")]
        tar.extractall(out_dir, members=members)

    return os.path.join(out_dir, "Stations", "AU000A")


@pytest.fixture
def messages(skyfit2, monkeypatch):
    """ The SkyFit2 message boxes, which are not shown. Questions are answered with Yes.

    Return:
        [list] Their texts, which are added as the boxes come.
    """

    import RMS.Routines.CustomPyqtgraphClasses as CPC
    QtWidgets = skyfit2.QtWidgets

    texts = []

    def keepMessage(*args, **kwargs):
        """ Keep the text of a message box.

        Arguments:
            args: [tuple] Arguments of qmessagebox, not used.
            kwargs: [dict] Its keyword arguments, with the text in message.
        """

        texts.append(kwargs.get("message", ""))

    monkeypatch.setattr(skyfit2, "qmessagebox", keepMessage)
    monkeypatch.setattr(CPC, "qmessagebox", keepMessage)

    yes = QtWidgets.QMessageBox.StandardButton.Yes
    monkeypatch.setattr(QtWidgets.QMessageBox, "question", staticmethod(lambda *a, **k: yes))
    for name in ("warning", "information", "critical"):
        monkeypatch.setattr(QtWidgets.QMessageBox, name, staticmethod(lambda *a, **k: None))

    return texts


@pytest.fixture
def plateTool(qapp, skyfit2, stationArchive, tmp_path, messages):
    """ A SkyFit2 PlateTool on a fresh copy of the example station.

    Return:
        [PlateTool] The plate tool, which is closed after the test.
    """

    import RMS.ConfigReader as cr

    station_dir = str(tmp_path/"AU000A")
    shutil.copytree(stationArchive, station_dir)

    config = cr.loadConfigFromDirectory('.config', station_dir)
    pt = skyfit2.PlateTool(station_dir, config)
    qapp.processEvents()

    yield pt

    pt.close()
    pt.deleteLater()
    qapp.processEvents()


def pressKey(skyfit2, pt, monkeypatch, key_name, modifier_names=()):
    """ Send a key press to the plate tool, with the given modifiers held down.

    Arguments:
        skyfit2: [module] The SkyFit2 module.
        pt: [PlateTool] The plate tool.
        monkeypatch: [MonkeyPatch] Used to report the modifiers, which keyPressEvent reads from the
            application.
        key_name: [str] Name of the key in Qt.Key.

    Keyword arguments:
        modifier_names: [tuple] Names of the modifiers in Qt.KeyboardModifier. None is held down by default.
    """

    QtCore, QtGui, QtWidgets = skyfit2.QtCore, skyfit2.QtGui, skyfit2.QtWidgets
    held = QtCore.Qt.KeyboardModifier.NoModifier
    for name in modifier_names:
        held = held | getattr(QtCore.Qt.KeyboardModifier, name)

    monkeypatch.setattr(QtWidgets.QApplication, "keyboardModifiers", staticmethod(lambda: held))
    monkeypatch.setattr(QtWidgets.QApplication, "queryKeyboardModifiers", staticmethod(lambda: held))
    pt.keyPressEvent(QtGui.QKeyEvent(QtCore.QEvent.Type.KeyPress, getattr(QtCore.Qt.Key, key_name), held))


def pairStars(skyfit2, pt, n_stars):
    """ Pair the brightest catalog stars in the image with the positions which the platepar gives them.

    Arguments:
        skyfit2: [module] The SkyFit2 module.
        pt: [PlateTool] The plate tool.
        n_stars: [int] Number of stars to pair.
    """

    from RMS.Astrometry.Conversions import date2JD

    # The catalog stars in the image, without those behind the camera, which are also projected into it
    jd = date2JD(*pt.img_handle.currentTime())
    _, catalog_stars = pt.filterCatalogStarsInsideFOV(pt.catalog_stars)
    x, y, _ = skyfit2.getCatalogStarsImagePositions(catalog_stars, jd, pt.platepar)
    in_image = (x > 50) & (x < pt.platepar.X_res - 50) & (y > 50) & (y < pt.platepar.Y_res - 50)
    idx = np.where(in_image)[0]
    idx = idx[np.argsort(catalog_stars[idx, 2])][:n_stars]
    assert len(idx) == n_stars

    # Pair them, with the intensity of their magnitude
    pt.paired_stars = skyfit2.PairedStars()
    for i in idx:
        ra, dec, mag = catalog_stars[i][:3]
        pt.paired_stars.addPair(x[i], y[i], 2.5, 10**(-0.4*(mag - 12.0)), skyfit2.CatalogStar(ra, dec, mag),
            snr=50, saturated=False)


def fitAttributes(pp):
    """ The astrometric fit of a platepar.

    Arguments:
        pp: [Platepar] The platepar.

    Return:
        [dict] Copies of its values, by the names of the attributes.
    """

    return {name: copy.deepcopy(getattr(pp, name)) for name in FIT_ATTRIBUTES}


def sameFit(fit1, fit2):
    """ Check if two astrometric fits are the same.

    Arguments:
        fit1: [dict] The values of one fit (see fitAttributes).
        fit2: [dict] Those of the other one.

    Return:
        [bool] True if all values are the same.
    """

    return all(np.array_equal(fit1[name], fit2[name]) for name in FIT_ATTRIBUTES)


###################################################################################################
# FROZEN OPTIONS
###################################################################################################

def testOptionFreezesWhatTheLensDoesNotUse(plateTool):
    """ The options which the lens does not use turn grey as they are and cannot be clicked. They come back
        when the option is turned off. """

    pt = plateTool
    tab = pt.tab.param_manager
    boxes = [name for name in FROZEN if name != "distortion_type"]

    # Some of them ticked and some not. The lens is always fitted with the pointing, so "Only fit pointing" is
    #   unticked
    tab.fixed_scale.click()
    tab.fit_only_pointing.click()
    assert pt.fixed_scale and pt.fit_only_pointing
    before = {name: getattr(tab, name).isChecked() for name in boxes}
    before["fit_only_pointing"] = False
    distortion_type = tab.distortion_type.currentIndex()
    platepar = fitAttributes(pt.platepar)

    # Nothing happens to the options which the lens does not use when they are clicked
    tab.occam_lens.click()
    assert pt.occam_lens and not pt.fit_only_pointing
    for name in boxes:
        getattr(tab, name).click()
    assert not any(getattr(tab, name).isEnabled() for name in FROZEN)
    assert before == {name: getattr(tab, name).isChecked() for name in boxes}
    assert tab.distortion_type.currentIndex() == distortion_type

    # The others can still be changed
    assert all(getattr(tab, name).isEnabled() for name in USED)

    # Everything comes back, and the platepar is still the one before
    tab.occam_lens.click()
    assert not pt.occam_lens
    assert all(getattr(tab, name).isEnabled() for name in FROZEN)
    assert before == {name: getattr(tab, name).isChecked() for name in boxes}
    assert sameFit(fitAttributes(pt.platepar), platepar)


def testHelpOfTheLens(plateTool, monkeypatch):
    """ The button next to the option opens the help page of the lens. """

    # Keep the page which the button asks for instead of opening the help window
    topics = []
    monkeypatch.setattr(plateTool, 'openHelpTopic', topics.append)
    plateTool.tab.param_manager.occam_help_button.click()

    assert topics == ['occam_lens']
    assert "The Occam-Bayes lens" in buildHelpTopic(plateTool, topics[0])


def testOptionFreezesTheKeys(skyfit2, plateTool, monkeypatch):
    """ The keys of the options which the lens does not use do nothing, and the status bar says why. """

    pt = plateTool
    pt.platepar.setDistortionType("radial5-odd")
    pt.tab.param_manager.updatePlatepar()
    pt.tab.param_manager.occam_lens.click()
    pt.platepar_modified = False
    platepar = fitAttributes(pt.platepar)

    keys = [("Key_{:d}".format(digit), ("ControlModifier",)) for digit in range(1, 7)]
    keys += [(key_name, ()) for key_name in ("Key_B", "Key_G", "Key_Y")]
    for key_name, modifier_names in keys:
        pt.status_bar.clearMessage()
        pressKey(skyfit2, pt, monkeypatch, key_name, modifier_names)

        assert sameFit(fitAttributes(pt.platepar), platepar)
        assert not pt.platepar_modified
        assert "Occam-Bayes lens" in pt.status_bar.currentMessage()

    # They work again when it is off, and the status bar does not say the opposite any more
    pt.tab.param_manager.occam_lens.click()
    assert pt.status_bar.currentMessage() == ""
    pressKey(skyfit2, pt, monkeypatch, "Key_Y")
    assert pt.platepar.asymmetry_corr != platepar["asymmetry_corr"]


def testRestoreDefaultsTurnsTheLensOff(plateTool):
    """ The Restore Defaults button goes back to the fit with the distortion type. """

    tab = plateTool.tab.param_manager
    tab.onRestoreDefaults()
    assert tab.isAtDefaults()

    tab.occam_lens.click()
    assert not tab.isAtDefaults()

    tab.restore_defaults_button.click()
    assert tab.isAtDefaults()
    assert not plateTool.occam_lens
    assert all(getattr(tab, name).isEnabled() for name in FROZEN)


###################################################################################################
# FITS
###################################################################################################

def testFitOfAFewStars(skyfit2, plateTool):
    """ With the option on, the fit of a few pairs gives a radial7-odd platepar which goes through them, and
        says how well they determine the lens. """

    # Fewer stars than the coefficients of the distortion type, which are not looked at
    pt = plateTool
    pairStars(skyfit2, pt, 8)
    pt.platepar.setDistortionType("poly3+radial3")
    pt.tab.param_manager.updatePlatepar()
    pt.tab.param_manager.occam_lens.click()
    pt.fitPickedStars()

    # The platepar and its record
    assert pt.platepar.distortion_type == "radial7-odd"
    assert pt.platepar_modified
    assert len(pt.platepar.star_list) == 8
    assert pt.platepar.fit_record["distortion"]["by"] == "SkyFit2"

    # The pairs are at their stars
    star_list = np.array(pt.platepar.star_list)
    x, y, _ = skyfit2.getCatalogStarsImagePositions(star_list[:, 4:7], star_list[0, 0], pt.platepar)
    assert np.max(np.hypot(x - star_list[:, 1], y - star_list[:, 2])) < 0.5

    # What the window shows
    assert pt.status_bar.currentMessage().startswith("Occam-Bayes lens fitted to 8 stars")
    assert pt.tab.param_manager.distortion_type.currentText() == "radial7-odd"
    assert not pt.tab.param_manager.distortion_type.isEnabled()
    assert pt.tab.param_manager.fit_astrometry_button.isEnabled()


def testFitDropsTheOldCoefficients(skyfit2, plateTool):
    """ The tab keeps the coefficients which a change of the distortion type hides. Those from before a fit of
        the lens do not come back after it. """

    # The last coefficient of radial9-odd is hidden by radial7-odd
    pt = plateTool
    tab = pt.tab.param_manager
    pairStars(skyfit2, pt, 8)
    pt.platepar.setDistortionType("radial9-odd", reset_params=True)
    pt.platepar.x_poly_fwd[-1] = 0.01
    tab.updatePlatepar()
    tab.distortion_type.setCurrentText("radial7-odd")
    assert pt.platepar.distortion_type == "radial7-odd"

    tab.occam_lens.click()
    pt.fitPickedStars()
    tab.occam_lens.click()
    tab.distortion_type.setCurrentText("radial9-odd")
    assert pt.platepar.distortion_type == "radial9-odd"
    assert pt.platepar.x_poly_fwd[-1] == 0


@pytest.mark.parametrize("occam_lens, fit_only_pointing", [(False, False), (False, True), (True, True)])
def testOtherFitsDoNotUseTheLens(skyfit2, plateTool, monkeypatch, occam_lens, fit_only_pointing):
    """ Without the option the fit is that of the distortion type, and so is a fit of the pointing only with
        the option on or off. """

    def noLens(*args, **kwargs):
        """ The fit of the lens, which must not be called. """

        raise AssertionError("The Occam-Bayes lens was fitted")

    monkeypatch.setattr(skyfit2, "fitAstrometryOccam", noLens)

    pt = plateTool
    pairStars(skyfit2, pt, 15)
    distortion_type = pt.platepar.distortion_type
    pt.occam_lens, pt.fit_only_pointing = occam_lens, fit_only_pointing
    pt.fitPickedStars()

    assert pt.platepar.distortion_type == distortion_type
    assert pt.platepar.fit_record["pointing"]["by"] == "SkyFit2"


def testAutoFitEndsWithTheLens(plateTool, monkeypatch):
    """ Auto Fit ends with the lens, also with fewer pairs than it needs for a distortion type, and the status
        bar says how uncertain it is. """

    def noSolution(*args, **kwargs):
        """ The solution of astrometry.net, which is not needed.

        Arguments:
            args: [tuple] Arguments of _solveAstrometryNet, not used.
            kwargs: [dict] Its keyword arguments, not used.
        """

        raise AssertionError("Auto Fit did not work from the platepar")

    monkeypatch.setattr(plateTool, "_solveAstrometryNet", noSolution)

    # The 9 brightest detected stars, with one of them twice because Auto Fit needs 10. It pairs it once
    pt = plateTool
    stars = np.array(pt.getDetectedStars())
    stars = stars[np.argsort(-stars[:, 2])][[0, 0, 1, 2, 3, 4, 5, 6, 7, 8]]
    stars[0, :2] += 0.7
    pt.calstars[pt.img_handle.name()] = stars

    pt.tab.param_manager.occam_lens.click()
    pt.autoFitAstrometryNet()

    assert len(pt.paired_stars) == 9
    assert pt.platepar.distortion_type == "radial7-odd"
    assert pt.platepar.fit_record["distortion"]["by"] == "SkyFit2"
    assert pt.status_bar.currentMessage().startswith("Occam-Bayes lens fitted to 9 stars")


def testAutoFitWithAstrometryNetEndsWithTheLens(skyfit2, plateTool, monkeypatch):
    """ Auto Fit also ends with the lens when it has to start from a solution of astrometry.net. """

    from RMS.Astrometry.ApplyAstrometry import rotationWrtStandard

    # The solution, and the pairs which Auto Fit finds with it
    pt = plateTool
    pp = pt.platepar
    solution = (pp.RA_d, pp.dec_d, rotationWrtStandard(pp), pp.F_scale, pt.config.fov_w, pt.config.fov_h,
        None, None)
    pairStars(skyfit2, pt, 9)
    pairs = np.array(pt.paired_stars.imageCoords()), np.array(pt.paired_stars.skyCoords())
    monkeypatch.setattr(pt, "tryQuickAlignment", lambda *args, **kwargs: False)
    monkeypatch.setattr(pt, "_solveAstrometryNet", lambda *args, **kwargs: solution)
    monkeypatch.setattr(type(pp), "fitAstrometry", lambda *args, **kwargs: pairs)

    pt.tab.param_manager.occam_lens.click()
    pt.autoFitAstrometryNet()

    assert len(pt.paired_stars) == 9
    assert pt.platepar.distortion_type == "radial7-odd"
    assert pt.platepar.fit_record["distortion"]["by"] == "SkyFit2"
    assert pt.status_bar.currentMessage().startswith("Occam-Bayes lens fitted to 9 stars")


def testHeldOutCheckUsesTheLens(skyfit2, plateTool, monkeypatch):
    """ The held-out RMSD, which tells if a fit follows the errors of the stars, is that of the lens when the
        option is on. """

    n_fitted = []

    def fakeFit(pp, jd, img_stars, catalog_stars, **kwargs):
        """ Keep the number of stars and leave the platepar as it is, in the place of fitAstrometryOccam.

        Arguments:
            pp: [Platepar] Platepar, not changed.
            jd: [float] Julian date, not used.
            img_stars: [ndarray] Image stars in rows, which are counted.
            catalog_stars: [ndarray] Catalog stars, not used.
            kwargs: [dict] Other arguments, not used.
        """

        n_fitted.append(len(img_stars))

    monkeypatch.setattr(skyfit2, "fitAstrometryOccam", fakeFit)

    # The stars are at the positions of the platepar, so without a fit their RMSD is zero
    pt = plateTool
    pairStars(skyfit2, pt, 30)
    pt.occam_lens = True
    rmsd, n_folds = pt.crossValidatedRMSD(n_folds=5, min_stars=30)

    assert n_folds == 5
    assert n_fitted == 5*[24]
    assert rmsd < 0.01


def testTooFewStarsForTheCamera(skyfit2, plateTool, monkeypatch):
    """ The RMSD and the status bar say when the lens needs more stars, which the residuals do not show. """

    from RMS.Astrometry import OccamLens

    pt = plateTool
    tab = pt.tab.param_manager
    pairStars(skyfit2, pt, 8)
    tab.occam_lens.click()
    pt.fitPickedStars()
    assert "FEW STARS" not in tab.rmsd_label.text()
    assert "pair more" not in pt.status_bar.currentMessage()

    # The same stars, as if they left the lens too uncertain
    monkeypatch.setattr(OccamLens, "MAX_UNCERTAINTY", 0.0)
    pt.fitPickedStars()
    assert "FEW STARS" in tab.rmsd_label.text()
    assert "pair more" in pt.status_bar.currentMessage()

    # The distortion types do not have this check
    tab.occam_lens.click()
    pt.fitPickedStars()
    assert "FEW STARS" not in tab.rmsd_label.text()


@pytest.mark.parametrize("modifier_names", [("ControlModifier",), ("ControlModifier", "ShiftModifier")])
def testPairsWhichGiveNoLensLeaveThePlatepar(skyfit2, plateTool, monkeypatch, messages, modifier_names):
    """ A fit which fails says so, and leaves the platepar as it was and the window ready for another. With
        shift the fit of the distortion type first resets the distortion, which the lens does not need. """

    # The same star again and again
    pt = plateTool
    pairStars(skyfit2, pt, 1)
    pt.paired_stars.paired_stars = 6*pt.paired_stars.paired_stars
    assert len(pt.paired_stars) == 6

    # The tab keeps the aspect of the platepar while it is taken as equal
    tab = pt.tab.param_manager
    pt.platepar.setDistortionType("radial7-odd")
    pt.platepar.remapCoeffsForFlagChange("equal_aspect", False)
    pt.platepar.x_poly_fwd[2] = 0.004
    tab.updatePlatepar()
    tab.eqAspect.click()
    assert pt.platepar.equal_aspect

    tab.occam_lens.click()
    pt.platepar_modified = False
    platepar = fitAttributes(pt.platepar)
    pressKey(skyfit2, pt, monkeypatch, "Key_Z", modifier_names)

    assert "do not give a lens" in messages[-1]
    assert "do not give a lens" in pt.status_bar.currentMessage()
    assert sameFit(fitAttributes(pt.platepar), platepar)
    assert not pt.platepar_modified
    assert tab.fit_astrometry_button.text() == "Fit"
    assert tab.fit_astrometry_button.isEnabled()

    # The aspect is still there for the fits without the lens
    tab.occam_lens.click()
    tab.eqAspect.click()
    assert pt.platepar.x_poly_fwd[2] == 0.004


###################################################################################################
# STATE FILES
###################################################################################################

def testStateKeepsTheOption(plateTool, qapp):
    """ The state file keeps the option, and one saved before there was a lens loads with it off. """

    from RMS.Pickling import loadPickle, savePickle

    # Save a state with the option on, and the same as an old one
    pt = plateTool
    pt.tab.param_manager.occam_lens.click()
    pt.saveState()
    state = loadPickle(pt.dir_path, 'skyFitMR_latest.state')
    del state['occam_lens']
    savePickle(state, pt.dir_path, 'old.state')

    for state_name, occam_lens in [('old.state', False), ('skyFitMR_latest.state', True)]:
        pt.loadState(pt.dir_path, state_name)
        qapp.processEvents()

        tab = pt.tab.param_manager
        assert pt.occam_lens is occam_lens
        assert tab.occam_lens.isChecked() == occam_lens
        assert all(getattr(tab, name).isEnabled() != occam_lens for name in FROZEN)
