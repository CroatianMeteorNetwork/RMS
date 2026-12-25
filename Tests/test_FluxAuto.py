""" Check automatic flux products without station data. """

import datetime
import os
from types import SimpleNamespace

import pytest

from Utils import FluxAuto, FluxBatch, FluxFitActivityCurve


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
        return SimpleNamespace(shower=makeShower(code), comb_flux=[1.], population_index=len(calls))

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

    # Simulate a quiet night that does not reach the minimum exposure.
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
