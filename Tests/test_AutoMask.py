"""
Tests of RMS.Routines.AutoMask, the ML Mask of SkyFit2 (a mask made from flat.bmp by a small TFLite U-Net).

The model input is made of two channels, built in inputChannels(): the brightness relative to the picture
(clipped, scaled to -2 .. 2) and a black top-hat (how much darker a dot is than the closing of the picture with a
121 x 121 square, scaled to 0 .. 1.5). The tests check their shape and values on small synthetic flats.

The model file is looked for in share/automask/ or taken from RMS_AUTOMASK_MODEL, and is downloaded once from a
link with its SHA-256 checked. The tests of this part use a local file:// link, which the module accepts only
when it is given through the environment variable RMS_AUTOMASK_URL, so they need no network. A file whose checksum
does not match must never be left in place.

Making a mask with the real model is not tested here: the model file is not part of the repository, and the
tests must not need it. The code before the model runs (the checks of the picture, the input channels) is tested.
"""

import hashlib
import os

import numpy as np
import pytest

from RMS.Routines import AutoMask


W, H = AutoMask.W, AutoMask.H


def _darkPatchFlat():
    """ A 1280x720 flat: sky of 200 with a dark 100x100 patch (about 40x40 at the model size) of 20. """

    flat = np.full((720, 1280), 200, dtype=np.uint8)
    flat[300:400, 600:700] = 20

    return flat


def test_inputChannelsShapeAndRange():
    """ The input is (2, 288, 512) float32, channel 0 inside -2 .. 2 and channel 1 inside 0 .. 1.5, for a flat of
        any size. """

    for shape in ((720, 1280), (1080, 1920), (288, 512)):
        rng = np.random.default_rng(1)
        flat = rng.integers(0, 256, size=shape).astype(np.uint8)

        x = AutoMask.inputChannels(flat)

        assert x.shape == (2, H, W)
        assert x.dtype == np.float32
        assert x[0].min() >= -2.0 and x[0].max() <= 2.0
        assert x[1].min() >= 0.0 and x[1].max() <= 1.5


def test_inputChannelsFlatPicture():
    """ A picture of one brightness has no structure: both channels are zero (the standard deviation is floored at
        8, so a uniform flat does not blow up the scaling). """

    x = AutoMask.inputChannels(np.full((720, 1280), 120, dtype=np.uint8))

    assert np.allclose(x, 0.0)


def test_inputChannelsDarkPatch():
    """ A dark patch in a bright sky is negative in channel 0 and high in the black top-hat (channel 1), and the
        top-hat is zero far from the patch. """

    x = AutoMask.inputChannels(_darkPatchFlat())

    # The patch is at x 600..700 of 1280 and y 300..400 of 720 (scale 0.4), so its centre is at x 260, y 140
    cy, cx = 140, 260
    assert x[0, cy, cx] < -0.5
    assert x[1, cy, cx] > 1.0

    assert x[1, 10, 10] == pytest.approx(0.0, abs=1e-6)
    assert x[1, 270, 500] == pytest.approx(0.0, abs=1e-6)


def test_modelPathFromEnvironment(monkeypatch, tmp_path):
    """ RMS_AUTOMASK_MODEL is used instead of the downloaded file; a path that does not exist is an error. """

    model = tmp_path / "model.tflite"
    model.write_bytes(b"not a real model")

    monkeypatch.setenv(AutoMask.MODEL_PATH_ENV, str(model))
    assert AutoMask.modelPath() == str(model)

    monkeypatch.setenv(AutoMask.MODEL_PATH_ENV, str(tmp_path / "missing.tflite"))
    with pytest.raises(AutoMask.AutoMaskError):
        AutoMask.modelPath()


def test_modelPathInModelDir(monkeypatch, tmp_path):
    """ Without the environment variable, the model is looked for as MODEL_FILE in MODEL_DIR; None means that it
        still has to be downloaded. """

    monkeypatch.delenv(AutoMask.MODEL_PATH_ENV, raising=False)
    monkeypatch.setattr(AutoMask, "MODEL_DIR", str(tmp_path))

    assert AutoMask.modelPath() is None

    (tmp_path / AutoMask.MODEL_FILE).write_bytes(b"x")
    assert AutoMask.modelPath() == os.path.join(str(tmp_path), AutoMask.MODEL_FILE)


def test_modelUrlFromEnvironment(monkeypatch):
    """ RMS_AUTOMASK_URL replaces the built-in link. """

    monkeypatch.delenv(AutoMask.MODEL_URL_ENV, raising=False)
    assert AutoMask.modelUrl() == AutoMask.MODEL_URL

    monkeypatch.setenv(AutoMask.MODEL_URL_ENV, "https://example.invalid/other.tflite")
    assert AutoMask.modelUrl() == "https://example.invalid/other.tflite"


def test_downloadModelChecksum(monkeypatch, tmp_path):
    """ A download whose SHA-256 matches is saved; one that does not match raises an error and leaves neither the
        model file nor the partial file behind. """

    data = b"pretend this is a model file" * 100
    source = tmp_path / "source.tflite"
    source.write_bytes(data)

    url = source.as_uri()
    monkeypatch.setenv(AutoMask.MODEL_URL_ENV, url)

    # Matching checksum
    dest = tmp_path / "out" / "model.tflite"
    progress = []
    path = AutoMask.downloadModel(url=url, dest=str(dest), sha256=hashlib.sha256(data).hexdigest(),
                                  progress=lambda done, total: progress.append(done))
    assert path == str(dest)
    assert dest.read_bytes() == data
    assert not os.path.exists(str(dest) + ".part")
    assert progress and progress[-1] == len(data)

    # Wrong checksum: nothing is left in place
    dest2 = tmp_path / "out2" / "model.tflite"
    with pytest.raises(AutoMask.AutoMaskError):
        AutoMask.downloadModel(url=url, dest=str(dest2), sha256="0"*64)
    assert not dest2.exists()
    assert not os.path.exists(str(dest2) + ".part")


def test_downloadModelRejectsInsecureLinks(monkeypatch, tmp_path):
    """ Only https links are accepted, and a file:// link only when it comes from RMS_AUTOMASK_URL. """

    source = tmp_path / "source.tflite"
    source.write_bytes(b"x")
    dest = tmp_path / "model.tflite"

    monkeypatch.delenv(AutoMask.MODEL_URL_ENV, raising=False)

    with pytest.raises(AutoMask.AutoMaskError):
        AutoMask.downloadModel(url="http://example.invalid/model.tflite", dest=str(dest), sha256="0"*64)

    with pytest.raises(AutoMask.AutoMaskError):
        AutoMask.downloadModel(url=source.as_uri(), dest=str(dest), sha256="0"*64)

    assert not dest.exists()


def test_predictMaskRejectsColourPicture():
    """ The flat must be a single-channel picture. """

    with pytest.raises(AutoMask.AutoMaskError):
        AutoMask.predictMask(np.zeros((720, 1280, 3), dtype=np.uint8))
