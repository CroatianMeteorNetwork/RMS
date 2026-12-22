"""
Tests of the stripe indices around a meteor line (DetectionTools.getStripeIndices).

The stripe is computed in a coordinate system centred on the image, where the centre is at
img_h/2 and img_w/2. For an odd image size the centre is a half-integer, which must not drop the
last row or column of the image or shift the stripe. The tests check that every row and column of
an odd-sized image can be part of the stripe, and that the stripe has exactly the pixels which are
within half of its width from the line.
"""

import numpy as np
import pytest

from RMS.DetectionTools import getStripeIndices


def test_stripe_indices_odd_height_covers_last_row():
    """ A stripe around a near-vertical line covers the last row of an odd-height image. """
    img_h, img_w = 9, 8

    # A near-vertical line (theta = 0) through the image; every row must be reachable.
    indicesy, indicesx = getStripeIndices(0.0, 0.0, 5, img_h, img_w)

    assert set(indicesy.tolist()) == set(range(img_h))
    assert indicesy.min() >= 0 and indicesy.max() < img_h
    assert indicesx.min() >= 0 and indicesx.max() < img_w


def test_stripe_indices_odd_width_covers_last_column():
    """ A stripe around a near-horizontal line covers the last column of an odd-width image. """
    img_h, img_w = 8, 9

    # A near-horizontal line (theta = 89.9 degrees) through the image; every column must be
    # reachable.
    indicesy, indicesx = getStripeIndices(0.0, 89.9, 5, img_h, img_w)

    assert set(indicesx.tolist()) == set(range(img_w))
    assert indicesy.min() >= 0 and indicesy.max() < img_h
    assert indicesx.min() >= 0 and indicesx.max() < img_w


def test_stripe_indices_odd_size_slanted_line_position():
    """ The stripe of a slanted line on an odd-sized image is at the correct position.

    The line x + y = 9 goes through the centre of the image at (4.5, 4.5), so in column 4 it is at
    row 5 and the stripe covers 2.5*sqrt(2) = 3.5 rows on each side.
    """
    indicesy, indicesx = getStripeIndices(0.0, 45.0, 5, 9, 9)

    rows_in_col4 = sorted(indicesy[indicesx == 4].tolist())
    assert rows_in_col4 == list(range(2, 9))


def test_stripe_indices_odd_size_indices_in_bounds():
    """ All stripe indices of odd-sized images are valid image indices. """
    for img_h, img_w in [(5, 7), (11, 3), (3, 11)]:
        for rho, theta in [(0.0, 0.0), (1.5, 30.0), (-2.0, 89.9), (0.5, 120.0), (3.0, 200.0)]:
            indicesy, indicesx = getStripeIndices(rho, theta, 5, img_h, img_w)

            assert indicesy.min() >= 0 and indicesy.max() < img_h
            assert indicesx.min() >= 0 and indicesx.max() < img_w


@pytest.mark.parametrize('img_h, img_w', [(8, 10), (10, 8), (9, 11), (11, 9), (8, 9), (9, 8)])
def test_stripe_indices_match_line_distance(img_h, img_w):
    """ The stripe has exactly the pixels within half of its width from the line, for even and odd sizes. """
    stripe_width = 5

    for rho in [-2.0, 0.0, 1.5]:

        # Not at multiples of 90 degrees, where the function moves the angle slightly
        for theta in [20.0, 45.0, 89.5, 100.0, 160.0, 215.0, 300.0]:

            # Distance of every pixel from the line, one by one
            expected = set()
            for y in range(img_h):
                for x in range(img_w):
                    dist = (x - img_w/2.0)*np.cos(np.radians(theta)) \
                        + (y - img_h/2.0)*np.sin(np.radians(theta)) - rho

                    if abs(dist) <= stripe_width/2.0:
                        expected.add((y, x))

            indicesy, indicesx = getStripeIndices(rho, theta, stripe_width, img_h, img_w)

            # Every pixel of the stripe is given once
            assert len(indicesy) == len(expected)
            assert set(zip(indicesy.tolist(), indicesx.tolist())) == expected
