""" Tests of Platepar.fitAstrometry with fewer stars than the distortion model needs.

The radial distortion models fit the pointing together with the distortion, so the separate pointing fit only ran
for the polynomial models or a fit of the pointing alone. With fewer stars than the distortion needs, the
distortion fit was skipped as well, and a radial fit changed nothing while it was reported as done.

The tests use the platepar of the example station AU000A and the stars it was fitted on.
"""

from __future__ import print_function, division, absolute_import

import contextlib
import copy
import io
import os
import tarfile

import numpy as np
import pytest

from RMS.Formats.Platepar import Platepar


REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATIONS_ARCHIVE = os.path.join(REPO_DIR, "Tests", "ExampleStationData", "stations.tar.bz2")
PLATEPAR_MEMBER = "Stations/AU000A/platepar_cmn2010.cal"


@pytest.fixture(scope="module")
def platepar(tmp_path_factory):
    """ The platepar of the example station AU000A (radial9-odd, with its star list). """

    if not os.path.isfile(STATIONS_ARCHIVE):
        pytest.skip("The example station archive is missing")

    out_dir = str(tmp_path_factory.mktemp("stations"))
    with tarfile.open(STATIONS_ARCHIVE, "r:bz2") as tar:
        tar.extractall(out_dir, members=[tar.getmember(PLATEPAR_MEMBER)])

    pp = Platepar()
    pp.read(os.path.join(out_dir, PLATEPAR_MEMBER))

    return pp


def fitWithOffsetPointing(pp, n_stars, fit_only_pointing):
    """ Fit the platepar, with its pointing moved by 0.5 deg in RA, to the first stars of its star list.

    Arguments:
        pp: [Platepar] Platepar with a star list.
        n_stars: [int] Number of stars to fit.
        fit_only_pointing: [bool] Fit only the pointing.

    Return:
        (ra_start, pp_fit): [tuple] RA of the moved pointing (deg) and the fitted platepar.
    """

    # The stars of the star list: (JD, x, y, intensity, RA, Dec, mag)
    star_list = np.array(pp.star_list)
    jd = star_list[0, 0]
    img_stars = star_list[:n_stars, 1:4]
    catalog_stars = star_list[:n_stars, 4:7]

    # Start from a pointing 0.5 deg off in RA
    pp_fit = copy.deepcopy(pp)
    pp_fit.RA_d += 0.5
    pp_fit.updateRefAltAz()
    ra_start = pp_fit.RA_d

    # Fit, without the printout
    with contextlib.redirect_stdout(io.StringIO()):
        pp_fit.fitAstrometry(jd, img_stars, catalog_stars, first_platepar_fit=True,
            fit_only_pointing=fit_only_pointing)

    return ra_start, pp_fit


def testRadialFitWithTooFewStarsFitsPointing(platepar):
    """ A radial model fitted to fewer stars than its distortion needs fits the pointing, the same as a fit of the
        pointing alone. """

    assert platepar.distortion_type.startswith("radial")

    # One star fewer than the distortion needs
    n_stars = platepar.poly_length

    ra_start, pp_pointing = fitWithOffsetPointing(platepar, n_stars, fit_only_pointing=True)
    _, pp_full = fitWithOffsetPointing(platepar, n_stars, fit_only_pointing=False)

    # The pointing moved, and to the same place as with a fit of the pointing alone
    assert abs(pp_full.RA_d - ra_start) > 0.1
    assert pp_full.RA_d == pytest.approx(pp_pointing.RA_d, abs=1e-6)
    assert pp_full.dec_d == pytest.approx(pp_pointing.dec_d, abs=1e-6)


def testRadialFitWithEnoughStarsFitsDistortion(platepar):
    """ With enough stars the radial model still fits the pointing together with the distortion (guard, this
        already worked). """

    n_stars = len(platepar.star_list)

    ra_start, pp_full = fitWithOffsetPointing(platepar, n_stars, fit_only_pointing=False)

    # The pointing moved and the distortion was fitted
    assert abs(pp_full.RA_d - ra_start) > 0.1
    assert not np.array_equal(pp_full.x_poly_rev, platepar.x_poly_rev)
