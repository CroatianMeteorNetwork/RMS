""" Tests of the skipped time windows in the meteor detection and of the iterative Frechet distance. """

from __future__ import print_function, division, absolute_import

import math

import numpy as np
import pytest

from RMS.Detection import countNonIsolated
from RMS.Routines import MorphCy as morph
from RMS.Routines.CompareLines import frechetDist


@pytest.mark.parametrize('n_passers', [0, 1, 9, 50, 400, 3000])
def testCountMatchesTheLonelyPixelRemoval(n_passers):
    """ The count on the list of passers is the number of pixels which MorphCy.clean keeps. """

    rng = np.random.default_rng(n_passers)

    for _ in range(20):

        # Random passers, some of them on the image edges and in pairs
        img = np.zeros((90, 160), dtype=np.uint8)
        ys, xs = rng.integers(0, 90, n_passers), rng.integers(0, 160, n_passers)
        img[ys, xs] = 1
        img[ys[::5], np.minimum(xs[::5] + 1, 159)] = 1

        ys, xs = np.nonzero(img)
        cleaned = morph.clean(img.copy())

        assert countNonIsolated(xs, ys, *img.shape) == np.count_nonzero(cleaned)


def _frechetRecursive(p, q):
    """ The discrete Frechet distance by its recursive definition, as a reference. """

    table = {}

    def dist(i, j):
        if (i, j) not in table:
            d = math.sqrt((q[j][0] - p[i][0])**2 + (q[j][1] - p[i][1])**2)
            before = [dist(a, b) for a, b in ((i - 1, j), (i - 1, j - 1), (i, j - 1)) if a >= 0 and b >= 0]
            table[i, j] = max(min(before), d) if before else d
        return table[i, j]

    return dist(len(p) - 1, len(q) - 1)


@pytest.mark.parametrize('n, m', [(1, 1), (1, 7), (7, 1), (10, 10), (4, 9)])
def testFrechetDistanceMatchesTheDefinition(n, m):
    """ The iterative Frechet distance is identical to the recursive one. """

    rng = np.random.default_rng(1)

    for _ in range(50):
        p, q = rng.uniform(-500, 500, (n, 2)), rng.uniform(-500, 500, (m, 2))
        assert frechetDist(p, q) == _frechetRecursive(p, q)
