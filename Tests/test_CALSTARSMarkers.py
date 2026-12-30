""" The FWHM of a CALSTARS file is read the same whichever header line marks its definition. """

from __future__ import print_function, division, absolute_import

import math
import os

import pytest

from RMS.Formats.CALSTARS import readCALSTARS


FF_NAME = "FF_XX0001_20261212_010203_456_0000256.fits"
SEPARATOR = "="*74


def writeFile(dir_path, marker_lines, fwhm, nframes=128):
    """ Write a CALSTARS file of one star with the given optional header lines. """

    lines = [SEPARATOR, "RMS star extractor", "Cal time = FF header time plus Nframes/(2*FPS) seconds",
        "      Y       X IntensSum Ampltd  FWHM  BgLvl   SNR NSatPx", SEPARATOR, "FF folder = " + str(dir_path),
        "Cam #   = XX0001", "Nrows   = 1080", "Ncols   = 1920", "Nframes = {:d}".format(nframes)]
    lines += marker_lines
    lines += ["Nstars  = -1", SEPARATOR, FF_NAME, "Star area dim = -1", "Integ pixels  = -1",
        " 100.25  200.75        28     10 {:5.2f}     32 12.34      0".format(fwhm), "#"*74]

    file_name = "CALSTARS_XX0001_test.txt"
    with open(os.path.join(str(dir_path), file_name), 'w') as f:
        f.write("\n".join(lines) + "\n")

    return file_name


@pytest.mark.parametrize("marker_lines, fwhm_file, fwhm_read", [
    # No marker: the older FWHM, larger by sqrt(2)
    ([], 3.0*math.sqrt(2), 3.0),
    (["Version = 1"], 3.0*math.sqrt(2), 3.0),
    # Either marker: the FWHM of a round star, as written
    (["Version = 2"], 3.0, 3.0),
    (["FWHM    = 2.355*sqrt((sigma_x^2 + sigma_y^2)/2)"], 3.0, 3.0),
    (["FWHM    = 2.355*sqrt((sigma_x^2 + sigma_y^2)/2)", "FPS     = 25.000000",
        "SNR     = I/(c*sig_sky*sqrt(pi*(3*sigma)^2)), c = 1.310, version 2", "Floor   = 0.0490"], 3.0, 3.0),
    (["FWHM    = 2.355*sqrt((sigma_x^2 + sigma_y^2)/2)", "Version = 2"], 3.0, 3.0),
])
def test_fwhmMarkers(tmp_path, marker_lines, fwhm_file, fwhm_read):

    file_name = writeFile(tmp_path, marker_lines, fwhm_file)
    star_list, chunk_frames = readCALSTARS(str(tmp_path), file_name)

    assert chunk_frames == 128
    assert len(star_list) == 1
    assert star_list[0][0] == FF_NAME
    assert len(star_list[0][1]) == 1
    assert star_list[0][1][0][4] == pytest.approx(fwhm_read, abs=0.006)


def test_fwhmNotMeasured(tmp_path):
    """ A FWHM of -1 (not measured) is left as it is. """

    file_name = writeFile(tmp_path, [], -1.0)
    star_list, _ = readCALSTARS(str(tmp_path), file_name)

    assert star_list[0][1][0][4] == -1.0
