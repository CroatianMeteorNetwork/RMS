""" Tests for the meteor mask of Utils.TrackStack (option --mask-meteors). """

from __future__ import print_function, division, absolute_import

from types import SimpleNamespace

import numpy as np

from Utils.TrackStack import METEOR_MASK_RADIUS, findFTPFile, flattenOutsideMask, makeMeteorMask, shouldInclude


def testMeteorMaskKeepsOnlyTheSurroundingsOfTheTracks():
    """ The image is kept around the meteors and inside the mask of the camera, and dropped everywhere else. """

    # The mask of the camera hides the bottom of the image
    mask_img = np.full((720, 1280), 255, dtype=np.uint8)
    mask_img[600:] = 0

    # Two meteors, one of which goes into the masked part
    meteor_mask = makeMeteorMask([[(200.2, 100.4), (400.0, 300.0)], [(1000, 500), (1000, 700)]], mask_img)

    # The middle of the first track is kept, up to the radius to its side (the track is at 45 deg)
    radius = METEOR_MASK_RADIUS*720
    inside, outside = int((radius - 4)/np.sqrt(2)), int((radius + 4)/np.sqrt(2))
    assert meteor_mask[200, 300] == 255
    assert meteor_mask[200 - inside, 300 + inside] == 255
    assert meteor_mask[200 - outside, 300 + outside] == 0

    # The second one only outside the mask of the camera, and the rest of the image is dropped
    assert meteor_mask[550, 1000] == 255
    assert meteor_mask[650, 1000] == 0
    assert meteor_mask[100, 800] == 0

    # Nothing is left of an image without meteors, and the mask of the camera is not changed
    assert not makeMeteorMask([], mask_img).any()
    assert mask_img[:600].all()


def testOnlyTheNoiseIsLeftOutsideTheMask():
    """ A trail outside the mask disappears in the noise, which stays, and the inside is not changed. """

    img = np.random.default_rng(1).integers(0, 12, (200, 300)).astype(np.uint8)
    img[50, 10:140] = 200
    img[50, 160:290] = 200

    mask_img = np.zeros_like(img)
    mask_img[:, 150:] = 255
    result = flattenOutsideMask(img, mask_img)

    assert np.array_equal(result[:, 150:], img[:, 150:])
    assert result[:, :150].max() < 12
    assert abs(result[100:, :150].mean() - img[100:, :150].mean()) < 0.5
    assert result.dtype == np.uint8


def testShouldIncludeUsesTheNumberOfTheMeteor():
    """ Of two meteors on one FF file, only the one of the chosen shower is included. """

    associations = {('FF_a.fits', 1.0): [None, None], ('FF_a.fits', 2.0): [None, SimpleNamespace(name='GEM')]}

    assert not shouldInclude(['GEM'], 'night/FF_a.fits', associations)
    assert shouldInclude(['GEM'], 'night/FF_a.fits', associations, meteor_no=2.0)
    assert shouldInclude(None, 'night/FF_a.fits', {}, meteor_no=2.0)


def testFindFTPFileSkipsTheCopies(tmp_path):
    """ The file of the station is found, not the copies made during the processing, and None if there is none.

    Arguments:
        tmp_path: [pytest fixture] Temporary directory.
    """

    config = SimpleNamespace(stationID='XX0001')
    assert findFTPFile(str(tmp_path), config) is None

    names = ['FTPdetectinfo_XX0001_n_backup_1.txt', 'FTPdetectinfo_XX0001_n_unfiltered.txt',
             'FTPdetectinfo_XX0001_n.txt', 'FTPdetectinfo_XX0002_n.txt']
    for name in names:
        (tmp_path/name).write_text('')

    assert findFTPFile(str(tmp_path), config) == str(tmp_path/'FTPdetectinfo_XX0001_n.txt')
