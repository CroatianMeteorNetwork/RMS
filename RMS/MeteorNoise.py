""" Noise term between the stellar and the meteor limiting magnitude.

The sensitivity map measures how deep a camera sees stars. Stars are found on the average of the
FF block, against the star candidate gate (ExtractStars.starGate: star_gate_factor times the median
local contrast of the average). That contrast is set mostly by the fixed-pattern noise of the
sensor, which averaging does not remove. Meteors are found on single frames, against
k1_det*stdpixel + j1_det (the frame-to-frame noise plus a fixed floor). The two thresholds do not
scale together: a camera with little fixed-pattern noise, a dark sky (through the camera
response), or lowered k1_det/j1_det sees stars and meteors to different depths. Taking the meteor
limit as the stellar limit plus range and angular velocity losses only then gets the flux wrong.

Both thresholds are converted to linear light at the local sky level through the camera
response. The term added to the meteor limiting magnitude is

    dm = -(2.5 log10(T_lin / G_ref_lin) - c0)

- G_ref_lin: the star gate in linear light on the frames the sensitivity map was fitted on (what
  the map's stellar LM corresponds to), stored per map block. The gate is taken at the nominal
  star_gate_factor (NOMINAL_GATE_FACTOR), not at the station's: the stellar LM of the map hardly
  moves with the factor (the PSF fit and the catalog match, not the candidate gate, set the faint
  end), so a station's own factor would shift its term by 2.5 log10(factor/nominal) without any
  change in how deep it sees. Two pods at gate factors 2 and 2.5 disagreed on the flux by 18% with
  the station's factor and agreed within 4% with the nominal one.
- T_lin: the meteor threshold in linear light in the time bin.
- c0: a fixed constant (config flux_noise_c0). It sets which camera gets no correction, and with it
  the absolute flux scale; it is calibrated on typical network cameras, so it does not depend on
  other cameras of the same installation and the term works the same for a single camera.

Everything else comes from the camera's own FFs.
"""

from __future__ import absolute_import, division, print_function

import os

import numpy as np

from RMS.ExtractStars import starGate, starImageFF, NOISE_CONTRAST_FACTOR
from RMS.Formats.FFStruct import stdpixelFloat
from RMS.Routines import Image
from RMS.Routines.Response import responseOf


# Side of the square tiles the sky level and the frame-to-frame noise are taken from (px)
TILE_PX = 40

# Fraction of the pixels of a tile kept for its mean frame-to-frame noise (the rest: stars, hot pixels)
TRIM_KEEP = 0.95

# Default c0 (mag). Keeps a camera whose meteor threshold sits 2.5 mag above its star gate in linear
# light unchanged; replace with the network calibration (Utils/CalibrateMeteorNoise.py)
DEFAULT_C0 = 2.5

# Largest correction applied either way (mag), against a broken frame or response
MAX_TERM = 1.5

# Gate factor the star gate of the term is taken at, whatever the station's star_gate_factor
NOMINAL_GATE_FACTOR = NOISE_CONTRAST_FACTOR


def gateFactor(config):
    """ The star_gate_factor star extraction uses on this station. """

    factor = getattr(config, 'star_gate_factor', None)

    return float(factor) if factor else NOISE_CONTRAST_FACTOR


def gateReference(sensitivity_map, config):
    """ The map's star gate reference at the nominal gate factor, per block (flat array), or None.

    Maps store it at the nominal factor and say so (star_gate_ref_factor). Older maps stored it at
    the station's factor; it is scaled in linear light, which is exact for a linear response and
    within a few percent for gamma 0.5 at the usual gate-to-sky ratios.
    """

    g = getattr(sensitivity_map, 'star_gate_lin_ref', None) if sensitivity_map is not None else None
    if g is None:
        return None

    ref_factor = getattr(sensitivity_map, 'star_gate_ref_factor', None) or gateFactor(config)

    return np.asarray(g, dtype=np.float64).ravel()*(NOMINAL_GATE_FACTOR/float(ref_factor))


def _linear(config, values):
    """ Code values -> linear light with the camera response (white point at the bit depth). """

    wp = 2**config.bit_depth - 1
    v = np.asarray(values, dtype=np.float32).reshape(1, -1)

    return Image.gammaCorrectionImage(v, responseOf(config), wp=wp, out_type=np.float32)[0].astype(np.float64)


def _tiles(img, tile):
    """ The pixels of every tile x tile square as (ty, tx, tile*tile); incomplete edge tiles dropped. """

    ty, tx = img.shape[0]//tile, img.shape[1]//tile

    return img[:ty*tile, :tx*tile].reshape(ty, tile, tx, tile).transpose(0, 2, 1, 3).reshape(ty, tx, tile*tile)


def _tileMedians(img, tile):
    """ Median of every tile x tile square. """

    return np.median(_tiles(img, tile), axis=2)


def _tileTrimmedMeans(img, tile, keep=TRIM_KEEP):
    """ Mean of the lowest `keep` fraction of every tile x tile square (drops stars and hot pixels).

    The meteor threshold is k1_det*stdpixel + j1_det pixel by pixel, so its typical value is a mean
    over pixels. A median would snap to whole codes on the 8-bit stdpixel of FFs without stdpixel16
    (1 or 2 for a noise of 1.5), a third of a magnitude either way.
    """

    t = np.sort(_tiles(img, tile), axis=2)

    return np.mean(t[:, :, :max(1, int(keep*t.shape[2]))], axis=2)


def ffDirs(night_dir, config):
    """ Directories to look for a night's FF files in: the night directory, then its CapturedFiles
        counterpart (ArchivedFiles keeps only the FFs with detections; CapturedFiles keeps them all
        for recent nights). """

    dirs = [night_dir]
    captured = os.path.join(os.path.expanduser(config.data_dir), config.captured_dir,
                            os.path.basename(os.path.normpath(night_dir)))
    if os.path.isdir(captured) and (os.path.realpath(captured) != os.path.realpath(night_dir)):
        dirs.append(captured)

    return dirs


def ffThresholds(ff, config, x, y, mask=None, dark=None, flat_struct=None):
    """ The star gate and the meteor threshold of an FF in linear light at the given positions.

    Arguments:
        ff: [FF struct] FF file.
        config: [Config]
        x, y: [array] Image positions (px), e.g. the centres of the sensitivity map blocks.

    Keyword arguments:
        mask, dark, flat_struct: as for star extraction.

    Return:
        dict(gate_adu, g_lin, t_lin) - gate_adu is the gate star extraction applies, g_lin the gate
        at the nominal factor (NOMINAL_GATE_FACTOR) in linear light; g_lin and t_lin are arrays
        along x, y - or None if the gate cannot be measured (frame mostly masked or clipped).
    """

    img, quant_step = starImageFF(ff, config, dark=dark, flat_struct=flat_struct, mask=mask)
    img = np.asarray(img, dtype=np.float32)

    gate = starGate(img, mask=mask, border=config.border, neighborhood_size=config.neighborhood_size,
        bit_depth=config.bit_depth, factor=gateFactor(config), quant_step=quant_step)

    if gate is None:
        return None

    gate_adu = float(gate[0])

    # The gate is proportional to the factor (above the floor, which only guards a flat image)
    gate_nom_adu = gate_adu*NOMINAL_GATE_FACTOR/gateFactor(config)

    # Sky level of the average and frame-to-frame noise near every position
    sky_t = _tileMedians(img, TILE_PX)
    sig_t = _tileTrimmedMeans(np.asarray(stdpixelFloat(ff), dtype=np.float32), TILE_PX)

    iy = np.clip((np.asarray(y, dtype=np.float64)//TILE_PX).astype(int), 0, sky_t.shape[0] - 1)
    ix = np.clip((np.asarray(x, dtype=np.float64)//TILE_PX).astype(int), 0, sky_t.shape[1] - 1)
    sky = sky_t[iy, ix].astype(np.float64)
    sig = sig_t[iy, ix].astype(np.float64)

    wp = 2**config.bit_depth - 1
    sky_lin = _linear(config, sky)
    g_lin = _linear(config, np.minimum(sky + gate_nom_adu, wp)) - sky_lin
    t_lin = _linear(config, np.minimum(sky + config.k1_det*sig + config.j1_det, wp)) - sky_lin

    return dict(gate_adu=gate_adu, g_lin=g_lin, t_lin=t_lin)


def termMag(t_lin, g_ref_lin, c0=DEFAULT_C0):
    """ Correction to the meteor limiting magnitude (mag, negative = shallower than the stars imply).

    Arguments:
        t_lin: [float or array] Meteor threshold in linear light.
        g_ref_lin: [float or array] Star gate of the map's reference frames in linear light.

    Keyword arguments:
        c0: [float] Calibration constant (mag).

    Return:
        [float or array] dm, clipped to +-MAX_TERM; NaN where an input is not positive.
    """

    t = np.asarray(t_lin, dtype=np.float64)
    g = np.asarray(g_ref_lin, dtype=np.float64)

    with np.errstate(divide='ignore', invalid='ignore'):
        dm = -(2.5*np.log10(t/g) - c0)

    dm = np.where((t > 0) & (g > 0), np.clip(dm, -MAX_TERM, MAX_TERM), np.nan)

    return float(dm) if dm.ndim == 0 else dm


# FFs read per flux time bin for its meteor threshold
FFS_PER_BIN = 3


class BinNoiseTerm(object):
    """ The noise term of flux time bins for one camera-night: samples a few FFs of every bin,
        compares their meteor threshold with the sensitivity map's star gate reference and returns
        one correction per bin (median over the map blocks). FF measurements are cached, so the
        fixed and the variable bins of a night share them.
    """

    def __init__(self, config, ff_dir, sensitivity_map, c0=None):
        """
        Arguments:
            config: [Config]
            ff_dir: [str] Directory with the night's FF files.
            sensitivity_map: [SensitivityMap] Map with star_gate_lin_ref.

        Keyword arguments:
            c0: [float] Calibration constant (default: config.flux_noise_c0).
        """

        from RMS.DetectionTools import loadImageCalibration

        self.config = config
        self.ff_dir = ff_dir
        self.ff_dirs = ffDirs(ff_dir, config)
        self.c0 = float(c0 if c0 is not None else getattr(config, 'flux_noise_c0', DEFAULT_C0))
        self.g_ref = gateReference(sensitivity_map, config)
        self.x, self.y = sensitivity_map.blockCentres(sensitivity_map.x_res, sensitivity_map.y_res)

        try:
            self.mask, self.dark, self.flat_struct = loadImageCalibration(ff_dir, config)
        except Exception:
            self.mask, self.dark, self.flat_struct = None, None, None

        self._cache = {}


    @classmethod
    def forNight(cls, config, ff_dir, sensitivity_map):
        """ The term for a night, or None when it is disabled or the map has no star gate reference. """

        if not getattr(config, 'flux_noise_term', True):
            return None

        if (sensitivity_map is None) or (getattr(sensitivity_map, 'star_gate_lin_ref', None) is None):
            return None

        if (sensitivity_map.x_res is None) or (sensitivity_map.y_res is None):
            return None

        return cls(config, ff_dir, sensitivity_map)


    def _thresholds(self, ff_name):

        if ff_name not in self._cache:

            from RMS.Formats import FFfile

            thr = None
            ff_dir = next((d for d in self.ff_dirs if os.path.isfile(os.path.join(d, ff_name))), None)
            try:
                ff = FFfile.read(ff_dir, ff_name) if ff_dir is not None else None
                if ff is not None:
                    thr = ffThresholds(ff, self.config, self.x, self.y, mask=self.mask, dark=self.dark,
                        flat_struct=self.flat_struct)
            except Exception:
                thr = None

            self._cache[ff_name] = None if thr is None else thr["t_lin"]

        return self._cache[ff_name]


    def binTerm(self, ff_names):
        """ Correction to the meteor LM of a time bin (mag), or 0.0 if none of its FFs can be read.

        Arguments:
            ff_names: [list] FF file names of the bin.

        Return:
            [float] dm.
        """

        ff_names = sorted(ff_names)
        if not ff_names:
            return 0.0

        idx = np.unique(np.linspace(0, len(ff_names) - 1, min(FFS_PER_BIN, len(ff_names))).astype(int))
        t = [self._thresholds(ff_names[i]) for i in idx]
        t = [v for v in t if v is not None]

        if not t:
            return 0.0

        dm = termMag(np.median(np.array(t), axis=0), self.g_ref, c0=self.c0)
        dm = dm[np.isfinite(dm)]

        return float(np.median(dm)) if len(dm) else 0.0
