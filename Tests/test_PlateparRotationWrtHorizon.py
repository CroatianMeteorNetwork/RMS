""" Tests of the rotation w.r.t. the horizon stored in the platepar (rotation_from_horiz) after a fit.

Platepar.fitAstrometry updated the stored rotation together with the reference pointing, before its last fit of
the forward distortion, which turns the image w.r.t. the horizon too. The stored rotation was then off by up to
0.17 deg on real plates, and a move of the pointing which keeps the rotation (updateRefRADec with
preserve_rotation, e.g. the jump to the next star in SkyFit2) turned the plate by that much.
"""

from __future__ import print_function, division, absolute_import

import numpy as np
import pytest

from RMS.Astrometry.ApplyAstrometry import rotationWrtHorizon
from Tests.test_RecalibrateLSQRefine import makeImage, makePlatepar, perturbed


@pytest.mark.parametrize("dist_type", ["radial7-odd", "poly3+radial"])
def testFitStoresRotationOfFittedPlate(dist_type):
    """ After a fit the stored rotation is the rotation of the fitted plate, and a move of the pointing which keeps
        the rotation (here to the same pointing) does not turn the plate. """

    # Synthetic stars of a real radial7-odd calibration
    truth = makePlatepar()
    catalog_stars, rows = makeImage(truth)
    img_stars = np.column_stack([rows[:, 1], rows[:, 0], rows[:, 2]])

    # Fit from a plate a bit off, with a new model for the polynomial distortion
    pp = perturbed(truth)
    if dist_type != pp.distortion_type:
        pp.setDistortionType(dist_type, reset_params=True)
    pp.updateRefAltAz()

    pp.fitAstrometry(truth.JD, img_stars, catalog_stars, first_platepar_fit=(dist_type != truth.distortion_type))

    # The stored rotation is the rotation of the fitted plate
    assert abs(pp.rotation_from_horiz - rotationWrtHorizon(pp)) < 1e-9

    # Keeping the rotation does not turn the plate
    pos_angle = pp.pos_angle_ref
    pp.updateRefRADec(preserve_rotation=True)
    assert abs((pp.pos_angle_ref - pos_angle + 180)%360 - 180) < 1e-6
