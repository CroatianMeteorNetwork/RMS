""" Unit tests for the option timelapse_gamma: the gamma of the timelapse of the FF files. """

from __future__ import print_function, division, absolute_import

import os
import re

import numpy as np
import pytest

import RMS.ConfigReader as cr
import Utils.GenerateTimelapse as gt


RMS_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

FF_NAME = "FF_XX0001_20261215_010203_004_0000000.fits"


def parseWithGamma(tmp_path, value):
    """ Parse the template of the config file with the given value of timelapse_gamma.

    Arguments:
        tmp_path: [Path] Directory in which the config file is written.
        value: [str] Text of the value, or None to leave the option out.

    Return:
        [Config] The parsed configuration.
    """

    with open(os.path.join(RMS_ROOT, '.config')) as f:
        text = f.read()

    # Replace the line with the option, or take it out as in the config files of the running stations
    pattern = re.compile(r'^timelapse_gamma: .*\n', re.MULTILINE)
    assert pattern.search(text)
    text = pattern.sub('' if value is None else 'timelapse_gamma: {:s}\n'.format(value), text)

    config_path = str(tmp_path/'.config')
    with open(config_path, 'w') as f:
        f.write(text)

    return cr.parse(config_path)


@pytest.mark.parametrize('value, expected', [(None, 0.77), ('0.77', 0.77), ('0.5', 0.5), ('1', 1.0), ('5', 5.0)])
def testGammaIsReadFromTheConfig(tmp_path, value, expected):
    """ A valid gamma is used, and a config file without the option keeps the present look of the video. """

    assert parseWithGamma(tmp_path, value).timelapse_gamma == expected


@pytest.mark.parametrize('value', ['0', '-1', '0.01', '50', 'nan', 'inf', 'bright', '0,77'])
def testWrongGammaFallsBackWithAWarning(tmp_path, caplog, value):
    """ A value which is not a number or out of range gives the default and a warning which names the value. """

    assert parseWithGamma(tmp_path, value).timelapse_gamma == 0.77
    assert any("timelapse_gamma '{:s}'".format(value) in message for message in caplog.messages)


@pytest.mark.parametrize('kwargs, expected', [({}, 'gammaval(0.77)'), ({'gamma': 0.5}, 'gammaval(0.5)')])
def testGammaReachesFfmpeg(tmp_path, monkeypatch, kwargs, expected):
    """ The gamma is written into the ffmpeg filter, by default the one used before the option existed. """

    (tmp_path/FF_NAME).write_bytes(b'')

    # Stand-ins for the FF file and for ffmpeg, only the command is checked
    class FakeFF(object):
        nrows = 32
        maxpixel = np.zeros((32, 32), dtype=np.uint8)

    commands = []
    monkeypatch.setattr(gt, 'readFF', lambda *args, **kws: FakeFF())
    monkeypatch.setattr(gt, 'isFfmpegWorking', lambda: 'ffmpeg')
    monkeypatch.setattr(gt.subprocess, 'call', lambda command, **kws: commands.append(command))

    gt.generateTimelapse(str(tmp_path), output_file='night_timelapse.mp4', **kwargs)

    assert expected in commands[-1]
