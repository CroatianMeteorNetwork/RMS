""" Make an object mask (0 = object, 255 = sky) from a flat image with a trained U-Net, run with TensorFlow Lite.

No PyTorch is needed: the model is a .tflite file and runs on the same TFLite runtime that RMS already installs
(ai-edge-litert / tflite-runtime, see requirements.txt).

The model file is NOT part of the repository. It is looked for in share/automask/ (ignored by git); if it is not there,
it is downloaded once from the GitHub Release page (MODEL_URL) and saved there. See Guides/AutoMask.md.
"""

import hashlib
import importlib.util
import os
import urllib.parse
import urllib.request

import cv2
import numpy as np

# ---------------- model ----------------
MODEL_VERSION = 2                                   # change together with MODEL_FILE, MODEL_URL and MODEL_SHA256
MODEL_FILE = "unet_v{}.tflite".format(MODEL_VERSION)   # name of the saved file (the version is in the name on purpose)
MODEL_URL = "https://github.com/aman-cs-dev/gmn-sky-mask/releases/download/model-v2/unet_v2.tflite"   # GitHub Release file
# v2 = small U-Net (base 24, distilled), input: standardized brightness + black top-hat, 4,441,904 bytes
# (v1 = U-Net with a ResNet34 encoder, input: plain brightness + standardized brightness, 24.7 MB, SHA-256 4137cedeae48c90f848ba026df1f91f01b081d1f398aeaaa8126b4ed9c2da854)
MODEL_SHA256 = "1de086cc677fac65286aa4768415feab2de2e71173f4fff0ad21306fb4c91c60"   # checked after every download
MODEL_SIZE_MB = 4.4                                 # about; shown in the download question

MODEL_PATH_ENV = "RMS_AUTOMASK_MODEL"   # path to a model file on this computer: used instead of the download
MODEL_URL_ENV = "RMS_AUTOMASK_URL"      # a different download link (tests); a file:// link is only accepted from here

# Folder where the model is kept (inside the cloned repository)
MODEL_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "share", "automask"))

CUTOFF = 0.10       # a dot is object when the model chance is at least this (low = paints more, which is the safer error)
W, H = 512, 288     # size the model works at
TOPHAT_SIZE = 121   # side of the square window of the black top-hat input channel (at the model's 512x288 size)

RUNTIME_HINT = ("RMS normally installs a TFLite runtime with:\n\n    pip install -r requirements.txt\n\n"
                "(ai-edge-litert on newer Python, tflite-runtime on older Python).")

_cache = {}


class AutoMaskError(Exception):
    """ A problem the user can understand and act on. The message is meant to be shown in a box. """


def tfliteInstalled():
    """ True if a TFLite runtime can be found (it is not imported, so this is fast). """

    return any(importlib.util.find_spec(name) is not None for name in ("ai_edge_litert", "tflite_runtime", "tensorflow"))


def _interpreterClass():
    """ The TFLite Interpreter class, from the first runtime that is installed (the same order as RMS/MLFilter.py). """

    try:
        from ai_edge_litert.interpreter import Interpreter
        return Interpreter
    except ImportError:
        pass

    try:
        from tflite_runtime.interpreter import Interpreter
        return Interpreter
    except ImportError:
        pass

    try:
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
        from tensorflow.lite.python.interpreter import Interpreter
        return Interpreter
    except ImportError:
        pass

    raise AutoMaskError("ML Mask needs a TensorFlow Lite runtime, which is not installed.\n\n{}".format(RUNTIME_HINT))


def modelUrl():
    """ The link the model is downloaded from ('' if none is set yet). """

    return os.environ.get(MODEL_URL_ENV) or MODEL_URL


def modelPath():
    """ Path of the model file that will be used, or None if it still has to be downloaded. """

    path = os.environ.get(MODEL_PATH_ENV)
    if path:
        if not os.path.isfile(path):
            raise AutoMaskError("{} points to a file that does not exist:\n{}".format(MODEL_PATH_ENV, path))
        return path

    path = os.path.join(MODEL_DIR, MODEL_FILE)

    return path if os.path.isfile(path) else None


def _remove(path):
    try:
        os.remove(path)
    except OSError:
        pass


def downloadModel(url=None, dest=None, sha256=None, progress=None):
    """ Download the model once, check it, and save it. The file is only put in place when its checksum matches.

    Keyword arguments:
        url: [str] Link to download from. Default: modelUrl().
        dest: [str] Where to save the file. Default: share/automask/<MODEL_FILE>.
        sha256: [str] Expected SHA-256 of the file. Default: MODEL_SHA256.
        progress: [function] Called as progress(bytes_done, bytes_total); total is 0 if unknown.

    Return:
        [str] Path of the saved model.
    """

    from_env = os.environ.get(MODEL_URL_ENV)
    url = url or modelUrl()
    dest = dest or os.path.join(MODEL_DIR, MODEL_FILE)
    sha256 = sha256 or MODEL_SHA256

    if not url:
        raise AutoMaskError("The ML Mask model is not available for download yet.\n\nIf you have the model file, set the "
                            "environment variable {} to its path.".format(MODEL_PATH_ENV))

    # Only https links; a file:// link is accepted only when it was given through the environment (for tests)
    scheme = urllib.parse.urlparse(url).scheme.lower()
    if not ((scheme == "https") or ((scheme == "file") and (url == from_env))):
        raise AutoMaskError("The model link must start with https://\n{}".format(url))

    part = dest + ".part"
    digest = hashlib.sha256()

    try:
        os.makedirs(os.path.dirname(dest), exist_ok=True)

        with urllib.request.urlopen(url, timeout=30) as response, open(part, "wb") as out:
            total = int(response.headers.get("Content-Length") or 0)
            done = 0
            while True:
                chunk = response.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk)
                digest.update(chunk)
                done += len(chunk)
                if progress is not None:
                    progress(done, total)

    except Exception as e:
        _remove(part)
        raise AutoMaskError("The model could not be downloaded from\n{}\n\n{}\n\nIf you have the file, set {} to its "
                            "path.".format(url, e, MODEL_PATH_ENV))

    if digest.hexdigest() != sha256.lower():
        _remove(part)
        raise AutoMaskError("The downloaded model file is damaged or is not the expected file (checksum does not match). "
                            "It was deleted.")

    os.replace(part, dest)

    return dest


def _loadInterpreter(path):
    """ Load the model and keep it for the next call. Return (interpreter, input details, output details). """

    if path in _cache:
        return _cache[path]

    Interpreter = _interpreterClass()

    try:
        interpreter = Interpreter(model_path=path)
        interpreter.allocate_tensors()
        inp = interpreter.get_input_details()[0]
        out = interpreter.get_output_details()[0]
    except Exception as e:
        raise AutoMaskError("The model file could not be loaded (damaged file, wrong file, or a TFLite runtime that is too "
                            "old for it):\n{}\n{}".format(path, e))

    shape = tuple(int(s) for s in inp["shape"])
    if shape not in ((1, 2, H, W), (1, H, W, 2)):
        raise AutoMaskError("The model file does not have the expected input shape (1, 2, {}, {}); it has {}.".format(
            H, W, shape))

    _cache[path] = (interpreter, inp, out)

    return _cache[path]


def inputChannels(flat):
    """ Build the two input channels of the model from a flat image.

    Arguments:
        flat: [2d uint8 ndarray] Grayscale flat image.

    Return:
        [ndarray] Shape (2, H, W), float32: channel 0 = brightness relative to this picture, channel 1 = black top-hat
            (how much darker a dot is than the closing of the picture with a 121x121 square; large at dark objects
            in a brighter area). Same formulas as in the training script.
    """

    small = cv2.resize(flat, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32)

    relative = np.clip((small - small.mean())/max(float(small.std()), 8.0), -4, 4)/2

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (TOPHAT_SIZE, TOPHAT_SIZE))
    tophat = np.clip((cv2.morphologyEx(small, cv2.MORPH_CLOSE, kernel) - small)/128, 0, 1.5)

    return np.stack([relative, tophat]).astype(np.float32)


def predictMask(flat, model_path=None):
    """ Make a mask from a flat image.

    Arguments:
        flat: [2d ndarray] Grayscale flat image.

    Keyword arguments:
        model_path: [str] Model file to use. Default: the one from modelPath(), downloaded first if needed.

    Return:
        [2d uint8 ndarray] Mask of the same size as the flat: 0 = object (masked), 255 = sky.
    """

    flat = np.asarray(flat)
    if flat.ndim != 2:
        raise AutoMaskError("The flat must be a single-channel (grayscale) image.")

    # Check the runtime first, so nobody downloads a model that cannot be used
    _interpreterClass()

    path = model_path or modelPath()
    if path is None:
        path = downloadModel()

    interpreter, inp, out = _loadInterpreter(path)

    # Two input channels: brightness relative to this picture, and the black top-hat
    flat = np.clip(flat, 0, 255).astype(np.uint8)
    x = inputChannels(flat)

    if tuple(inp["shape"]) == (1, H, W, 2):
        x = np.transpose(x, (1, 2, 0))

    interpreter.set_tensor(inp["index"], x[None].astype(inp["dtype"]))
    interpreter.invoke()
    prob = np.squeeze(interpreter.get_tensor(out["index"])).astype(np.float32)      # probabilities (the model ends with a sigmoid)

    prob = cv2.resize(prob, (flat.shape[1], flat.shape[0]), interpolation=cv2.INTER_LINEAR)

    return np.where(prob >= CUTOFF, 0, 255).astype(np.uint8)
