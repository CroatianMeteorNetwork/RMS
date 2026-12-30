"""
Tests of the stripe indices around a meteor line (DetectionTools.getStripeIndices).

The stripe is computed in a coordinate system centred on the image, where the centre is at
img_h/2 and img_w/2. For an odd image size the centre is a half-integer, and iterating over
integer offsets from the centre produced half-integer pixel indices which were truncated when
converted to uint16: the last row or column of the image was dropped and the stripe was shifted
by half a pixel. The tests check that every row and column of an odd-sized image can be part of
the stripe, and that the results for even image sizes are unchanged.
"""

import time

import numpy as np

from RMS.DetectionTools import getStripeIndices


def test_stripe_indices_odd_height_covers_last_row():
    """ A stripe around a near-vertical line covers the last row of an odd-height image.

    Before the fix the row indices were the integer offsets from the half-integer centre plus
    img_h/2, which are half-integers for an odd height and were truncated to 0..img_h-2, dropping
    the last row of the image.
    """
    img_h, img_w = 9, 8

    # A near-vertical line (theta = 0) through the image; every row must be reachable.
    indicesy, indicesx = getStripeIndices(0.0, 0.0, 5, img_h, img_w)

    assert set(indicesy.tolist()) == set(range(img_h))
    assert indicesy.min() >= 0 and indicesy.max() < img_h
    assert indicesx.min() >= 0 and indicesx.max() < img_w


def test_stripe_indices_odd_width_covers_last_column():
    """ A stripe around a near-horizontal line covers the last column of an odd-width image.

    Before the fix the column indices were the integer offsets from the half-integer centre plus
    img_w/2, which are half-integers for an odd width and were truncated to 0..img_w-2, dropping
    the last column of the image.
    """
    img_h, img_w = 8, 9

    # A near-horizontal line (theta = 89.9 degrees) through the image; every column must be
    # reachable.
    indicesy, indicesx = getStripeIndices(0.0, 89.9, 5, img_h, img_w)

    assert set(indicesx.tolist()) == set(range(img_w))
    assert indicesy.min() >= 0 and indicesy.max() < img_h
    assert indicesx.min() >= 0 and indicesx.max() < img_w


def test_stripe_indices_odd_size_slanted_line_position():
    """ The stripe of a slanted line on an odd-sized image is at the correct position.

    This checks the half-pixel shift, not just the coverage: the old code, and a fix that floored
    the centre to an integer, both put the stripe of getStripeIndices(0.0, 45.0, 5, 9, 9) in
    column 4 at rows 0 to 7, while the stripe centred on the line must be at rows 1 to 7.
    """
    indicesy, indicesx = getStripeIndices(0.0, 45.0, 5, 9, 9)

    rows_in_col4 = sorted(indicesy[indicesx == 4].tolist())
    assert rows_in_col4 == list(range(1, 8))


def test_stripe_indices_odd_size_indices_in_bounds():
    """ All stripe indices of odd-sized images are valid image indices. """
    for img_h, img_w in [(5, 7), (11, 3), (3, 11)]:
        for rho, theta in [(0.0, 0.0), (1.5, 30.0), (-2.0, 89.9), (0.5, 120.0), (3.0, 200.0)]:
            indicesy, indicesx = getStripeIndices(rho, theta, 5, img_h, img_w)

            assert indicesy.min() >= 0 and indicesy.max() < img_h
            assert indicesx.min() >= 0 and indicesx.max() < img_w


def test_stripe_indices_of_an_almost_vertical_line():
    """ Lines just below 180 and 360 degrees give the stripe of a vertical line, in no time.

    At these angles the stripe is millions of pixels long in every column. All of them were checked if they are inside
    the image, so the detection was stuck on such a line for minutes or more.
    """
    img_h, img_w = 40, 60

    time_start = time.time()
    for rho, theta in [(10.0, 360 - 1e-5), (-10.0, 180 - 1e-5)]:
        indicesy, indicesx = getStripeIndices(rho, theta, 5, img_h, img_w)

        # The stripe is 5 px wide, 10 px to the right of the image center, on all rows
        assert set(indicesx.tolist()) == set(range(38, 43))
        assert set(indicesy.tolist()) == set(range(img_h))
        assert len(indicesy) == 5*img_h

    assert time.time() - time_start < 2


def test_stripe_indices_even_size_unchanged():
    """ The stripe indices for even image sizes are unchanged by the odd-size fix.

    The expected values were produced by the implementation before the fix; the fix must not
    change any result for even image sizes. The first two cases compare the full ordered (row,
    column) arrays, so moving pixels within the stripe would fail them; the remaining cases pin
    only the rows, the columns and the number of indices.
    """
    # Full ordered arrays for two small cases, one per branch of the function.
    full_cases = [
        (0.5, 20.0, 5, 4, 6,
         [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3],
         [1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4]),
        (-1.0, 89.9, 3, 6, 4,
         [0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2],
         [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3]),
    ]

    for rho, theta, stripe_width, img_h, img_w, exp_y, exp_x in full_cases:
        indicesy, indicesx = getStripeIndices(rho, theta, stripe_width, img_h, img_w)

        assert indicesy.tolist() == exp_y
        assert indicesx.tolist() == exp_x

    # (rho, theta, stripe_width, img_h, img_w, expected unique rows, expected unique cols,
    #  expected number of indices)
    cases = [
        (1.5, 20.0, 5, 8, 10, list(range(8)), [2, 3, 4, 5, 6, 7, 8, 9], 42),
        (-2.0, 89.9, 3, 10, 8, [1, 2, 3], list(range(8)), 24),
        (2.0, 100.0, 5, 8, 10, [3, 4, 5, 6, 7], list(range(10)), 39),
        (0.0, 45.0, 7, 8, 8, list(range(8)), list(range(8)), 52),
    ]

    for rho, theta, stripe_width, img_h, img_w, exp_y, exp_x, exp_n in cases:
        indicesy, indicesx = getStripeIndices(rho, theta, stripe_width, img_h, img_w)

        assert sorted(set(indicesy.tolist())) == exp_y
        assert sorted(set(indicesx.tolist())) == exp_x
        assert len(indicesy) == exp_n
        assert len(indicesx) == exp_n