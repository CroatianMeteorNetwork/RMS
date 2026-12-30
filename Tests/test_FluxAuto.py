""" Check automatic flux products without station data. """

import datetime
import os
import re
from types import SimpleNamespace

import numpy as np
import pytest

from Utils import FluxAuto, FluxBatch, FluxFitActivityCurve
from Utils.Flux import BLOCK_GEOMETRY
from Utils.FluxCameras import CameraTable


def makeNight(tmp_path):
    """ Create a station night that overlaps the Geminid peak.

    Arguments:
        tmp_path: [Path] Temporary directory for station data.

    Return:
        [SimpleNamespace] Configuration for directory discovery.
    """

    # Only directory discovery needs an on-disk calibration file.
    night = tmp_path/"XX0001_20251213_210000_000000_detected"
    night.mkdir()
    (night/"platepar.cal").touch()
    share = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "share")
    return SimpleNamespace(platepar_name="platepar.cal", shower_path=share,
        shower_activity_file_name="flux_activity.csv")


def makeShower(name, params=None):
    """ Construct an annual shower for the automatic selection.

    Arguments:
        name: [str] Shower code.

    Keyword arguments:
        params: [dict] Optional per-shower binning rules.

    Return:
        [SimpleNamespace] Shower with a December activity window.
    """

    return SimpleNamespace(name=name, lasun_beg=256., lasun_max=262., lasun_end=266.,
        ref_height=90.3, mass_index=1.7, flux_binning_params=params, flux_year="annual", isAnnual=lambda: True)


@pytest.mark.parametrize("use_blocks", [False, True])
def test_automatic_geometry(tmp_path, monkeypatch, use_blocks):
    """ Check automatic output selection and isolated binning for both time ranges. """

    # A custom bin size for the first shower must not change the next one.
    config = makeNight(tmp_path)
    showers = [makeShower("GEM", {"yearly": {"min_tap": 17}}), makeShower("HYD")]
    catalog = SimpleNamespace(activeShowers=lambda *args, **kwargs: showers)
    monkeypatch.setattr(FluxAuto, "FluxShowers", lambda config: catalog)
    calls = []

    def recordBatch(config, code, index, directories, **kwargs):
        """ Record the observing parameters and simulate a populated result. """

        assert len(directories) == 1
        calls.append((code, kwargs))
        season = 2025 if kwargs["index_reference"] is not None else None
        return SimpleNamespace(shower=makeShower(code), comb_flux=[1.], population_index=len(calls),
            camera_counts=None if season is None else (season, {"XX0001": (2025.95, 30., 60.)}))

    # Keep the real tally writer to check the output location.
    products = []
    monkeypatch.setattr(FluxAuto, "fluxBatch", recordBatch)
    monkeypatch.setattr(FluxAuto, "plotBatchFlux", lambda *args, **kwargs: None)
    monkeypatch.setattr(FluxAuto, "saveBatchFluxCSV", lambda result, path, name: products.append((path, name)))
    monkeypatch.setattr(FluxAuto, "reportCameraTally", lambda *args, **kwargs: "tally")

    # Omitting the option must retain the legacy paths and geometry.
    options = {"block_geometry": True} if use_blocks else {}
    cache = str(tmp_path/"flux.sqlite")
    FluxAuto.fluxAutoRun(config, str(tmp_path), datetime.datetime(2025, 12, 14), cache_path=cache, **options)
    yearly, all_years = [("GEM", 17), ("HYD", 50)], [("GEM", 100), ("HYD", 100)]
    expected = all_years + yearly if use_blocks else yearly + all_years

    # The per-block geometry uses the short bins of FluxBatch instead of those in the shower table
    assert [code for code, _ in calls] == [code for code, _ in expected]
    assert [args["min_tap"] for _, args in calls] == [2 if use_blocks else limit for _, limit in expected]
    durations = [args["min_bin_duration"] for _, args in calls]
    assert durations == (4*[0.5] if use_blocks else [0.5, 1.0, 1.0, 1.0])
    assert all(args["block_geometry"] == use_blocks and args["cache_path"] == cache for _, args in calls)

    # The yearly data of every shower use its population index from all years
    assert [args["index_reference"] for _, args in calls] == [None, None] + ([1, 2] if use_blocks else [None, None])
    assert all(args["measure_index"] for _, args in calls)

    # The numbers of the cameras in the reference year are kept for other seasons
    table = tmp_path/"flux_cameras.csv"
    assert table.is_file() == use_blocks
    assert all((args["camera_table"] is not None) == use_blocks for _, args in calls)
    if use_blocks:
        assert CameraTable(str(table)).counts == {"XX0001": {("GEM", 2025): (2025.95, 30., 60.),
            ("HYD", 2025): (2025.95, 30., 60.)}}

    # Check the published names and ensure trial results have a separate default destination.
    target = tmp_path/FluxAuto.BLOCK_GEOMETRY if use_blocks else tmp_path
    assert len(products) == 4
    for path, name in products:
        assert path == str(target)
        assert os.path.isfile(target/(name + "_camera_tally.txt"))


@pytest.mark.parametrize("binning, expected", [
    ({"all_years": {"min_tap": 40}, "yearly": {"min_tap": 30}}, [40, 30]),
    ({"yearly": {"min_tap": 30}}, [2, 30])])
def test_custom_binning(tmp_path, monkeypatch, binning, expected):
    """ Check that limits given by the user are used with the per-block geometry, but not those of the shower table. """

    config = makeNight(tmp_path)
    catalog = SimpleNamespace(activeShowers=lambda *args, **kwargs: [makeShower("GEM", {"yearly": {"min_tap": 17}})])
    monkeypatch.setattr(FluxAuto, "FluxShowers", lambda config: catalog)
    limits = []
    monkeypatch.setattr(FluxAuto, "fluxBatch", lambda *args, **kwargs: limits.append(kwargs["min_tap"]))

    FluxAuto.fluxAutoRun(config, str(tmp_path), datetime.datetime(2025, 12, 14), block_geometry=True,
        custom_binning_dict=binning)
    assert limits == expected


@pytest.mark.parametrize("result", [None, SimpleNamespace(comb_flux=[])])
def test_empty_automatic_window(tmp_path, monkeypatch, result):
    """ Leave an existing product intact if there is no accepted flux bin. """

    # Simulate a quiet night that does not reach the minimum time-area product.
    config = makeNight(tmp_path)
    shower = makeShower("GEM")
    catalog = SimpleNamespace(showerObjectFromCode=lambda code: shower)
    monkeypatch.setattr(FluxAuto, "FluxShowers", lambda config: catalog)
    monkeypatch.setattr(FluxAuto, "fluxBatch", lambda *args, **kwargs: result)
    monkeypatch.setattr(FluxAuto, "plotBatchFlux", lambda *args, **kwargs: pytest.fail("empty plot"))
    target = tmp_path/"products"
    target.mkdir()
    product = target/"flux_GEM_sol=256.00-266.00_year_2025.csv"
    product.write_text("earlier measurements")
    FluxAuto.fluxAutoRun(config, str(tmp_path), datetime.datetime(2025, 12, 14), output_dir=str(target),
        shower_code="GEM", skip_allyear=True)
    assert product.read_text() == "earlier measurements"


def test_cloudy_batch(monkeypatch):
    """ Stop before aggregating measurements for an entirely cloudy interval. """

    monkeypatch.setattr(FluxBatch, "computeTimeIntervalsParallel", lambda *args, **kwargs: [])
    monkeypatch.setattr(FluxBatch, "loadShower", lambda *args, **kwargs: makeShower("GEM"))
    assert FluxBatch.fluxBatch(None, "GEM", 1.7, [], block_geometry=True) is None


def test_activity_files(tmp_path):
    """ A reference curve left behind by an earlier run cannot substitute for a measured rate. """

    # Keep both formats accepted by the activity fitter.
    names = ["GEM_year_2025.csv", "PER.ecsv"]
    for name in names + ["GEM_year_2025_reference.csv", "GEM.png", "ORI_reference.csv"]:
        (tmp_path/name).touch()
    assert FluxFitActivityCurve._activityFiles(str(tmp_path)) == [str(tmp_path/name) for name in names]


def test_activity_model_rates(tmp_path):
    """ The rates of the activity file are used as given, because the conversion of the flux may have changed. """

    (tmp_path/"activity.csv").write_text(
        "# Shower | Year | Comp. | Sol peak | Flux bg | Flux peak | ZHR bg | ZHR peak | Bp | Bm\n"
        "GEM | annual | 1 | 262.2 | 0.1 | 60.0 | 0.9 | 150.0 | 0.3 | 1.1\n"
        "GEM | annual | 2 | 261.6 | 0 | 4.2 | 0 | 20.0 | 2.3 | 1.9\n")
    config = SimpleNamespace(shower_path=str(tmp_path), shower_activity_file_name="activity.csv")
    model = FluxFitActivityCurve.loadFluxActivity(config)["GEM"]
    assert (model.base_fit.background_zhr, model.base_fit.peak_zhr) == (0.9, 150.0)
    assert [fit.peak_zhr for fit in model.additional_fits] == [20.0]


def test_activity_shape():
    """ The activity has a round maximum with the given rate, and changes exponentially far away from it. """

    activity = lambda sol: FluxFitActivityCurve.showerActivity(sol, 359., 2., 20., 0.4, 1.6)

    # The maximum is at the given solar longitude, also if the activity continues beyond 360 deg
    sol = np.arange(355, 365, 0.001)
    assert abs(sol[np.argmax(activity(sol%360))] - 359) < 0.002
    assert activity(359.) == pytest.approx(22)

    # One degree changes the rate by a factor of 10^Bp before and 10^Bm after the maximum
    assert np.log10((activity(350.) - 2)/(activity(349.) - 2)) == pytest.approx(0.4, abs=0.001)
    assert np.log10((activity(6.) - 2)/(activity(7.) - 2)) == pytest.approx(1.6, abs=0.001)


def test_measured_zhr(tmp_path):
    """ Only results of all years with the per-block geometry are shown together with the activity model. """

    def writeTable(name, geometry):
        """ Write a table with one bin. The last row has only the end of the bin. """
        (tmp_path/name).write_text("# Shower = GEM\n# CI int. = 95.0 %\n# Geometry = {:s}\n"
            "# Sol bin start (deg), TAP-weighted Sol (deg), ZHR, ZHR CI low, ZHR CI high\n"
            "261.9,262.0,100.0,80.4,119.6\n262.1,,,,\n".format(geometry))

    writeTable("flux_GEM_sol=256.00-266.00_year_2025.csv", BLOCK_GEOMETRY)
    writeTable("flux_GEM_sol=256.00-267.00_all_years.csv", "original")
    assert FluxFitActivityCurve.loadMeasuredZHR(str(tmp_path)) == {}

    # The confidence interval is converted to a standard error
    writeTable("flux_GEM_sol=256.00-266.00_all_years.csv", BLOCK_GEOMETRY)
    (sol, zhr, error), = FluxFitActivityCurve.loadMeasuredZHR(str(tmp_path)).values()
    assert (list(sol), list(zhr)) == ([262.], [100.])
    assert error == pytest.approx([10], abs=0.01)


def test_dial_background():
    """ The grey arc of the dial ends at the rate of the sporadic meteors. """

    template = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "share",
        "flux_dial_template.svg")

    for rate in (10, 50):
        svg = FluxAuto.generateZHRDialSVG(template, 60, rate)
        arc = re.search(r'<path[^>]*id="sporadic-portion"[^>]*>', svg).group(0)
        x, y = [float(number) for number in re.search(r' 0 0 1 (\S+) (\S+) L', arc).groups()]

        # The dial goes from 0 on the left to 100 on the right, over the top
        assert np.degrees(np.arctan2(462 - y, 501.667 - x)) == pytest.approx(rate*1.8, abs=0.01)


@pytest.mark.parametrize("block_geometry", [False, True])
def test_website_zhr_equation(tmp_path, block_geometry):
    """ The page states how the ZHR was calibrated, but only for the graphs in which it was. """

    shower = SimpleNamespace(iau_code_int=4, name="GEM", name_full="Geminids")
    results = {"GEM": [shower, [["night", datetime.datetime(2024, 12, 14)], ["night", datetime.datetime(2025, 12, 14)]],
        "GEM.png", "GEM_full.png"]}
    FluxAuto.generateWebsite(str(tmp_path), SimpleNamespace(showers=[]), datetime.datetime(2025, 12, 14), results,
        results, "https://example.org", "<svg></svg>", "yearly.png", block_geometry=block_geometry)
    page = (tmp_path/"index.html").read_text()

    equation = "m<sub>eye</sub> = m<sub>camera</sub> + 2.05 + 2.5 log<sub>10</sub>(v / 50 km s<sup>&minus;1</sup>)"
    assert page.count(equation) == (2 if block_geometry else 0)
    assert ("Koschack" in page) == block_geometry

    # The masses come from the light curves of the showers, or from the relation of photographic meteors
    assert ("First holistic modelling" in page) == block_geometry
    assert ("Verniani" in page) != block_geometry
    for placeholder in ("PLOT_DESCRIPTION", "REFERENCE_ZHR", "REFERENCE_MASS", "MEASURED_POINTS"):
        assert placeholder not in page


@pytest.mark.parametrize("measured_points", [False, True])
def test_website_measured_points(tmp_path, measured_points):
    """ The page only explains the measurements in the graph of the whole year if there are any. """

    FluxAuto.generateWebsite(str(tmp_path), SimpleNamespace(showers=[]), datetime.datetime(2025, 12, 14), {}, {},
        "https://example.org", "<svg></svg>", "yearly.png", measured_points=measured_points)
    page = (tmp_path/"index.html").read_text()
    assert ("averaged over the years" in page) == measured_points
    assert ("model which is also used for the dial. The grey area" in page) != measured_points
