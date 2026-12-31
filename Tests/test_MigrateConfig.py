""" Tests of merging a station config into a new template with MigrateConfig. An option written differently than in
    the template (an empty value in the template, no space after the colon, other capitalisation) was written twice,
    which RMS cannot read, or lost. """

from __future__ import print_function, division, absolute_import

import io
from types import SimpleNamespace

import pytest

try:
    from configparser import RawConfigParser
except ImportError:
    from ConfigParser import RawConfigParser

from Utils import MigrateConfig


TEMPLATE = """[System]
stationID: XX0001

[Capture]
; Address of the camera
device: rtsp://192.0.2.1:554/default

[Build]
linux_pc_weave: -O3
win_pc_weave:
"""


def _migrate(tmp_path, monkeypatch, config_text):
    """ Merge the given config into the template and read the result as RMS does.

    Return:
        parser: [RawConfigParser] The merged config.
    """

    config_path = tmp_path/".config"
    template_path = tmp_path/".configTemplate"
    config_path.write_text(config_text)
    template_path.write_text(TEMPLATE)

    # The log of the script is kept in a module variable, made when it is run from the command line
    monkeypatch.setattr(MigrateConfig, 'log_buffer', io.StringIO(), raising=False)

    args = SimpleNamespace(output=None, recent=False)
    new_config, station_id = MigrateConfig.updateConfig(str(config_path), str(template_path), args, backup=False)
    assert station_id == "XX0002"

    # A repeated option raises an error here
    parser = RawConfigParser(inline_comment_prefixes=(";",))
    parser.read(new_config)

    return parser


@pytest.mark.parametrize("section, option, line, value", [
    ("Build", "win_pc_weave", "win_pc_weave: -Wall", "-Wall"),
    ("Build", "linux_pc_weave", "linux_pc_weave:-O2", "-O2"),
    ("Capture", "device", "device: rtsp://192.0.2.9:554/own", "rtsp://192.0.2.9:554/own"),
    ("Capture", "device", "Device: rtsp://192.0.2.9:554/own", "rtsp://192.0.2.9:554/own"),
    ])
def test_station_value_is_kept(tmp_path, monkeypatch, section, option, line, value):
    """ The value of the station replaces the one of the template, however the option is written. """

    config_text = "[System]\nstationID: XX0002\n\n[{:s}]\n{:s}\n".format(section, line)
    parser = _migrate(tmp_path, monkeypatch, config_text)

    assert parser.get(section, option) == value


def test_template_values_are_added(tmp_path, monkeypatch):
    """ Options the station config does not have come from the template, and the section keeps its other values. """

    parser = _migrate(tmp_path, monkeypatch, "[System]\nStationID: XX0002\n")

    assert parser.get("System", "stationID") == "XX0002"
    assert parser.get("Capture", "device") == "rtsp://192.0.2.1:554/default"
    assert parser.get("Build", "win_pc_weave") == ""
