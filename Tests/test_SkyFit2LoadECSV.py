"""
Tests of the loading of the picks from an ECSV file in SkyFit2 (PlateTool.loadECSV).

The saturated_pixels column is a boolean, which saveECSV writes as True or False, so a loaded pick must be
saturated only where the column reads True. The light of the picks is in the integrated_pixel_value column.
"""

import datetime
from types import SimpleNamespace

import pytest


FRAME_TIME_0 = datetime.datetime(2026, 10, 21, 20, 15, 0)
FRAME_DT = datetime.timedelta(seconds=0.04)

# The header line and two rows as saveECSV writes them, the first pick not saturated and the second saturated
ECSV_LINES = [
    "# %ECSV 0.9",
    "# schema: astropy-2.0",
    "datetime,ra,dec,azimuth,altitude,x_image,y_image,integrated_pixel_value,background_pixel_value,"
    "saturated_pixels,mag_data,err_minus_mag,err_plus_mag,snr",
    "2026-10-21T20:15:00.040000,123.456789, +12.345678, 45.678901, +34.567890,  500.000,  300.000,"
    "      1000,        20,False,  +2.50, -0.10, +0.10,     25.00",
    "2026-10-21T20:15:00.080000,123.466789, +12.355678, 45.688901, +34.577890,  510.000,  305.000,"
    "     90000,        20,True ,  -1.50, -0.05, +0.05,    400.00",
]


@pytest.fixture(scope="module")
def loadECSV():
    skyfit2 = pytest.importorskip("Utils.SkyFit2")

    # A stand-in with only the frame times which loadECSV reads
    pt = skyfit2.PlateTool.__new__(skyfit2.PlateTool)
    pt.img_handle = SimpleNamespace(
        total_frames=5,
        currentFrameTime=lambda frame_no, dt_obj: FRAME_TIME_0 + frame_no*FRAME_DT
    )

    return pt.loadECSV


def test_saturated_pixels_column_is_parsed_as_boolean(loadECSV, tmp_path):

    ecsv_path = tmp_path / "picks.ecsv"
    ecsv_path.write_text("\n".join(ECSV_LINES) + "\n")

    pick_list, fragment_picks = loadECSV(str(ecsv_path))

    assert sorted(pick_list) == [1, 2]
    assert fragment_picks == {}
    assert pick_list[1]['saturated'] is False
    assert pick_list[2]['saturated'] is True


@pytest.mark.parametrize("value, intensity", [("      1000", 1000), ("1234.6", 1234), ("", 1), ("nan", 1), ("0", 1),
    ("-20", 1), (None, 1)])
def test_light_of_the_picks_is_loaded(loadECSV, tmp_path, value, intensity):
    """ The intensity is taken from the file, and it is 1 if the file has no usable value or not the column. """

    lines = [line.replace("      1000", value or "") for line in ECSV_LINES]
    if value is None:
        lines = [line.replace("integrated_pixel_value", "other") for line in lines]

    ecsv_path = tmp_path / "picks.ecsv"
    ecsv_path.write_text("\n".join(lines) + "\n")

    pick_list, _ = loadECSV(str(ecsv_path))

    assert pick_list[1]['intensity_sum'] == intensity
    assert pick_list[2]['intensity_sum'] == (90000 if value is not None else 1)
    assert pick_list[1]['photometry_pixels'] is None


def test_nan_in_the_file_is_not_loaded(loadECSV, tmp_path):
    """ Other programs write NaN for what they did not measure, which can't be saved again as a whole number. """

    lines = [line.replace("        20,", "nan,").replace("     25.00", "nan") for line in ECSV_LINES]
    ecsv_path = tmp_path / "picks.ecsv"
    ecsv_path.write_text("\n".join(lines) + "\n")

    pick_list, _ = loadECSV(str(ecsv_path))

    assert (pick_list[1]['background_intensity'], pick_list[1]['snr']) == (0, 1)
    assert (pick_list[2]['background_intensity'], pick_list[2]['snr']) == (0, 400)
