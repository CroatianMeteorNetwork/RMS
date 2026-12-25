""" A night without stars is not extracted again by the flux stage, unless its extraction failed. """

from __future__ import absolute_import, division, print_function

import os

import pytest

from RMS.ConfigReader import Config
from RMS.DetectStarsAndMeteors import saveDetections
from RMS.Formats import CALSTARS
from Utils import Flux


FF_NAMES = ["FF_XX0001_20261224_01020{:d}_456_0000256.fits".format(i) for i in range(3)]
CAL_NAME = "CALSTARS_XX0001_20261224.txt"

# y, x, intensity, amplitude, fwhm, background, snr, saturated_count
STAR = (100.25, 200.75, 28.0, 10, 3.0, 32, 12.3, 0)


def night(tmp_path, star_list, examined=len(FF_NAMES)):
    for ff_name in FF_NAMES:
        (tmp_path/ff_name).write_bytes(b"")
    if star_list is not None:
        CALSTARS.writeCALSTARS(star_list, str(tmp_path), CAL_NAME, "XX0001", 720, 1280, examined=examined)
    return str(tmp_path)


@pytest.fixture
def extractions(monkeypatch):
    """ Directories the star extraction was run on. """

    calls = []

    def fake(config, dir_path):
        calls.append(dir_path)
        return []

    monkeypatch.setattr(Flux, "extractStarsAndSave", fake)

    return calls


def characterize(dir_path):
    return Flux.sensorCharacterization(Config(), None, dir_path, [])


def test_starlessNightNotExtractedAgain(tmp_path, extractions):
    assert characterize(night(tmp_path, [])) is False
    assert extractions == []


def test_nightWithStarsUsesItsCALSTARS(tmp_path, extractions):
    assert characterize(night(tmp_path, [[FF_NAMES[0], [STAR]]])) == {}
    assert extractions == []


def test_missingCALSTARSIsExtracted(tmp_path, extractions):
    characterize(night(tmp_path, None))
    assert len(extractions) == 1


def test_starsWithoutFWHMAreExtracted(tmp_path, extractions):
    star = STAR[:4] + (-1.0,) + STAR[5:]
    characterize(night(tmp_path, [[FF_NAMES[0], [star]]]))
    assert len(extractions) == 1


def test_fileWithoutTheCountIsExtracted(tmp_path, extractions):
    characterize(night(tmp_path, [], examined=None))
    assert len(extractions) == 1


def test_fileCutShortIsExtracted(tmp_path, extractions):
    dir_path = night(tmp_path, [])
    cal_path = os.path.join(dir_path, CAL_NAME)

    with open(cal_path) as f:
        text = f.read()
    assert "#"*74 + "\n" in text
    with open(cal_path, 'w') as f:
        f.write(text.replace("#"*74 + "\n", ""))

    characterize(dir_path)
    assert len(extractions) == 1


def noStars(ff_name):
    return ff_name, [ff_name] + [[] for _ in range(8)], [], {}


def unreadable(ff_name):
    return ff_name, [[], [], [], []], [], {}


@pytest.mark.parametrize("results, extracted", [
    # Cloudy night
    ([noStars(name) for name in FF_NAMES], 0),
    # Reading a corrupted FF file again does not help
    ([unreadable(FF_NAMES[0])] + [noStars(name) for name in FF_NAMES[1:]], 0),
    # Every job failed, or one of them (QueuedPool gives None)
    ([None]*3, 1),
    ([None] + [noStars(name) for name in FF_NAMES[1:]], 1),
    # A killed worker leaves no result
    ([noStars(name) for name in FF_NAMES[1:]], 1),
    ([], 1),
])
def test_failedDetectionIsNotACloudyNight(tmp_path, extractions, results, extracted):
    dir_path = night(tmp_path, None)

    config = Config()
    config.hot_pixels_filter = False
    saveDetections(results, dir_path, config)

    characterize(dir_path)
    assert len(extractions) == extracted
