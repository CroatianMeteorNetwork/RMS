""" Tests of loading another config in the SkyFit2 File Manager with a platepar in memory. The platepar kept the
    values of the old config. """

from __future__ import print_function, division, absolute_import

import os
from types import SimpleNamespace

import pytest

import RMS.ConfigReader as cr
from RMS.Formats.Platepar import Platepar


@pytest.fixture(scope="module")
def skyfit2():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("pyqtgraph")
    return pytest.importorskip("Utils.SkyFit2")


def _makeConfig():
    """ Make a synthetic station config. """

    config = cr.Config()
    config.stationID = "XX0001"
    config.latitude, config.longitude, config.elevation = 45.0, 15.0, 200.0
    config.width, config.height, config.gamma = 1280, 720, 1.0

    return config


@pytest.mark.parametrize("option, value, attribute", [
    ("latitude", 46.0, "lat"), ("longitude", 16.0, "lon"), ("elevation", 300.0, "elev"), ("width", 1920, "X_res"),
    ("height", 1080, "Y_res"), ("gamma", 0.45, "gamma"), ("stationID", "XX0002", "station_code"),
    ])
def testPlateparFollowsConfig(skyfit2, option, value, attribute):
    """ Every value taken from the config is copied, and a change of any of them is reported, so the platepar is
        marked as not saved. """

    config = _makeConfig()
    tool = SimpleNamespace(config=config)
    platepar = Platepar()

    # The first config, applying it again changes nothing
    assert skyfit2.PlateTool.syncPlateparFromConfig(tool, platepar)
    assert not skyfit2.PlateTool.syncPlateparFromConfig(tool, platepar)

    # A config in which one value is different
    setattr(config, option, value)
    assert skyfit2.PlateTool.syncPlateparFromConfig(tool, platepar)
    assert getattr(platepar, attribute) == value
