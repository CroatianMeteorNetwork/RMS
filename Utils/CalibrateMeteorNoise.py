""" Calibrate the flux noise term constant c0 (config flux_noise_c0) on network cameras.

The noise term (RMS.MeteorNoise) corrects the meteor limiting magnitude by
-(2.5 log10(T_lin/G_lin) - c0): T_lin is the meteor detection threshold and G_lin the star gate at
the nominal gate factor (RMS.MeteorNoise.NOMINAL_GATE_FACTOR, whatever the station's
star_gate_factor), both in linear light. c0 sets which camera gets no correction, and with it the absolute flux scale.
The network's published fluxes come from cameras without the term, so c0 is set to the typical
2.5 log10(T_lin/G_lin) of those cameras: on average the term then leaves them unchanged and only
corrects the cameras that differ from the typical one (dark skies, little fixed-pattern noise,
lowered k1_det/j1_det).

This measures 2.5 log10(T_lin/G_lin) on dark, clear frames of every night given, with the same code
the flux uses (RMS.MeteorNoise.ffThresholds), and reports it per station-night and per station, with
the station settings that drive it.

Inputs are night directories or night archives (.tar.bz2/.tar.gz/.tgz, e.g. the uploaded detected
archives); directories are searched recursively. An archive is only partly extracted, to a temporary
directory that is removed afterwards. Nothing is written next to the inputs.

Usage:
    python -m Utils.CalibrateMeteorNoise <dir or archive> [...] -o results.csv
        [--ffs-per-night 20] [--workers 4] [--gamma 1.0] [--res 1280x720]
"""

from __future__ import absolute_import, division, print_function

import argparse
import csv
import glob
import logging
import os
import re
import shutil
import sys
import tarfile
import tempfile
from multiprocessing import Pool

import numpy as np


ARCHIVE_EXT = (".tar.bz2", ".tar.gz", ".tgz")
FF_RE = re.compile(r"FF_\w+?_(\d{8})_(\d{6})_(\d{3})_\d+\.fits$")
NBX, NBY = 4, 3

# A frame is clear when it has at least this fraction of the night's 90th percentile star count
CLEAR_FRACTION = 0.5

FIELDS = ["station", "night", "source", "n_ffs", "offset_mag", "offset_p16", "offset_p84", "sky_adu",
          "sigma_adu", "gate_adu", "gamma", "k1_det", "j1_det", "star_gate_factor", "bit_depth", "width",
          "height", "avepixel16", "stdpixel16", "use_flat", "use_dark", "note"]


# Archives that never hold a night's FF files
NOT_NIGHT_RE = re.compile(r"(_logs|_fieldsums)\.(tar|tgz)")

ARCHIVE_PART_RE = re.compile(r"(_(imgdata|metadata|detected|data))?(\.tar\.bz2|\.tar\.gz|\.tgz)$")


def findNights(paths):
    """ Night inputs under the given paths: a night directory (with a CALSTARS and FF files), or the
        archives of one night (a single detected archive, or split ones such as _imgdata +
        _metadata, grouped by the name before the suffix). Each input is a tuple of paths. """

    dirs, archives = set(), set()
    for p in paths:
        if os.path.isfile(p) and p.endswith(ARCHIVE_EXT):
            archives.add(os.path.abspath(p))
        elif os.path.isdir(p):
            for root, _, files in os.walk(p):
                if any(f.startswith("CALSTARS") and f.endswith(".txt") for f in files) \
                        and any(f.startswith("FF_") and f.endswith(".fits") for f in files):
                    dirs.add(os.path.abspath(root))
                archives.update(os.path.abspath(os.path.join(root, f)) for f in files if f.endswith(ARCHIVE_EXT)
                                and not NOT_NIGHT_RE.search(f))

    groups = {}
    for f in archives:
        groups.setdefault(ARCHIVE_PART_RE.sub("", f), []).append(f)

    return sorted([(d,) for d in dirs] + [tuple(sorted(g)) for g in groups.values()])


def _ffTime(name):
    import datetime
    m = FF_RE.search(os.path.basename(name))
    if not m:
        return None
    return datetime.datetime.strptime(m.group(1) + m.group(2) + m.group(3), "%Y%m%d%H%M%S%f")


KEEP_FILES = (".config", "platepar_cmn2010.cal", "mask.bmp", "flat.bmp", "dark.bmp")


def _isKeep(name):
    b = os.path.basename(name)
    return (b in KEEP_FILES) or (b.startswith("CALSTARS") and b.endswith(".txt"))


def _streamExtract(archives, dest, want):
    """ One streaming pass over each archive (bz2 can't seek): extract the regular files whose base
        name `want(name)` accepts into dest, flattened to their base names. Returns the base names of
        all FF files seen. Archive paths are never used for writing. """

    seen = []
    for arc in archives:
        with tarfile.open(arc, "r|*") as tf:
            for m in tf:
                if not m.isfile():
                    continue
                base = os.path.basename(m.name)
                if FF_RE.search(base):
                    seen.append(base)
                if want(base):
                    src = tf.extractfile(m)
                    with open(os.path.join(dest, base), "wb") as fo:
                        shutil.copyfileobj(src, fo)

    return seen


def measureNight(args):
    """ Measure one night. Returns a dict row for the CSV (with a note on why a night is skipped). """

    paths, ffs_per_night = args
    path = paths[0]
    logging.disable(logging.CRITICAL)

    import RMS.ConfigReader as cr
    from RMS.Astrometry.Conversions import date2JD
    from RMS.DetectionTools import loadImageCalibration
    from RMS.Formats import FFfile
    from RMS.Formats.CALSTARS import readCALSTARS
    from RMS.Formats.FFStruct import stdpixelFloat
    from RMS.Formats.Platepar import Platepar
    from RMS.MeteorNoise import ffThresholds
    from RMS.Routines.MaskImage import getMaskFile
    from Utils.FitLightDome import sunAltitude, moonAltPhase, SUN_ALT_MAX, MOON_PHASE_MAX

    row = dict(source=";".join(paths), note="")
    tmp = None
    archives = None

    try:
        if os.path.isfile(path):
            archives = list(paths)
            tmp = tempfile.mkdtemp(prefix="cal_noise_")
            night_dir = tmp
            ff_names = sorted(set(_streamExtract(archives, tmp, _isKeep)))
        else:
            night_dir = path
            ff_names = [f for f in os.listdir(path) if FF_RE.search(f)]

        cfg_path = os.path.join(night_dir, ".config")
        if not os.path.isfile(cfg_path):
            row["note"] = "no .config"
            return row
        config = cr.parse(cfg_path)

        row.update(station=str(config.stationID), gamma=config.gamma, k1_det=config.k1_det,
                   j1_det=config.j1_det, star_gate_factor=getattr(config, "star_gate_factor", None),
                   bit_depth=config.bit_depth, use_flat=config.use_flat, use_dark=config.use_dark)

        cal = [f for f in os.listdir(night_dir) if f.startswith("CALSTARS") and f.endswith(".txt")]
        if not cal or not ff_names:
            row["note"] = "no CALSTARS or FF files"
            return row
        calstars = dict(readCALSTARS(night_dir, cal[0])[0])

        pp = Platepar()
        pp_path = os.path.join(night_dir, "platepar_cmn2010.cal")
        if os.path.isfile(pp_path):
            pp.read(pp_path)
            lat, lon = pp.lat, pp.lon
        else:
            lat, lon = config.latitude, config.longitude

        # Dark (sun below SUN_ALT_MAX, moon down or thin) and clear (stars) frames
        counts = np.array([len(calstars.get(f, [])) for f in ff_names])
        if not len(counts) or counts.max() == 0:
            row["note"] = "no stars"
            return row
        clear_min = max(config.ff_min_stars, CLEAR_FRACTION*np.percentile(counts[counts > 0], 90))
        good = []
        for f, n in zip(ff_names, counts):
            t = _ffTime(f)
            if (t is None) or (n < clear_min):
                continue
            jd = date2JD(t.year, t.month, t.day, t.hour, t.minute, t.second, t.microsecond/1000)
            if sunAltitude(jd, lat, lon) > SUN_ALT_MAX:
                continue
            moon_alt, moon_phase = moonAltPhase(jd, lat, lon)
            if (moon_alt > 0) and (moon_phase > MOON_PHASE_MAX):
                continue
            good.append(f)

        if len(good) < 3:
            row["note"] = "fewer than 3 dark clear frames"
            return row

        good = sorted(good, key=_ffTime)
        picks = [good[i] for i in np.unique(np.linspace(0, len(good) - 1, ffs_per_night).astype(int))]
        row["night"] = _ffTime(picks[0]).strftime("%Y%m%d")

        if archives is not None:
            wanted = set(picks)
            _streamExtract(archives, night_dir, lambda b: b in wanted)

        mask = getMaskFile(night_dir, config, default_as_backup=False)
        try:
            _, dark, flat_struct = loadImageCalibration(night_dir, config)
        except Exception:
            dark, flat_struct = None, None

        offs, sky, sig, gates = [], [], [], []
        for f in picks:
            ff = FFfile.read(night_dir, f)
            if ff is None:
                continue
            h, w = ff.avepixel.shape
            row.update(width=w, height=h, avepixel16=getattr(ff, "avepixel16", None) is not None,
                       stdpixel16=getattr(ff, "stdpixel16", None) is not None)
            yy, xx = np.meshgrid((np.arange(NBY) + 0.5)*h/NBY, (np.arange(NBX) + 0.5)*w/NBX, indexing="ij")
            xx, yy = xx.ravel(), yy.ravel()

            # Blocks whose centre is masked out are not part of the camera's field
            if (mask is not None) and (mask.img.shape == (h, w)):
                ok = mask.img[yy.astype(int), xx.astype(int)] > 0
                xx, yy = xx[ok], yy[ok]
            if not len(xx):
                continue

            thr = ffThresholds(ff, config, xx, yy, mask=mask, dark=dark, flat_struct=flat_struct)
            if thr is None:
                continue
            with np.errstate(divide="ignore", invalid="ignore"):
                o = 2.5*np.log10(thr["t_lin"]/thr["g_lin"])
            o = o[np.isfinite(o)]
            if len(o):
                offs.append(float(np.median(o)))
                gates.append(thr["gate_adu"])
                a = ff.avepixel.astype(float)
                if np.any(a > 0):
                    sky.append(float(np.median(a[a > 0])))
                sig.append(float(np.mean(np.asarray(stdpixelFloat(ff), float))))

        if len(offs) < 3:
            row["note"] = "fewer than 3 measurable frames"
            return row

        row.update(n_ffs=len(offs), offset_mag=round(float(np.median(offs)), 4),
                   offset_p16=round(float(np.percentile(offs, 16)), 4),
                   offset_p84=round(float(np.percentile(offs, 84)), 4),
                   sky_adu=round(float(np.median(sky)), 2) if sky else None,
                   sigma_adu=round(float(np.median(sig)), 3), gate_adu=round(float(np.median(gates)), 4))
        return row

    except Exception as e:
        row["note"] = "error: {}".format(e)
        return row

    finally:
        if tmp is not None:
            shutil.rmtree(tmp, ignore_errors=True)


def summarize(rows, gamma=None, res=None):
    """ Per-station medians and the network c0 (median over stations). """

    sel = [r for r in rows if r.get("offset_mag") is not None]
    if gamma is not None:
        sel = [r for r in sel if r.get("gamma") is not None and abs(float(r["gamma"]) - gamma) < 1e-6]
    if res is not None:
        w, h = (int(v) for v in res.lower().split("x"))
        sel = [r for r in sel if r.get("width") == w and r.get("height") == h]

    per_station = {}
    for r in sel:
        per_station.setdefault(r["station"], []).append(float(r["offset_mag"]))
    st = {k: float(np.median(v)) for k, v in per_station.items()}

    return st, sel


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help="Night directories, night archives, or directories holding them.")
    ap.add_argument("-o", "--output", default="meteor_noise_calibration.csv", help="Per station-night CSV.")
    ap.add_argument("--ffs-per-night", type=int, default=20, help="Dark clear frames measured per night.")
    ap.add_argument("--workers", type=int, default=2, help="Nights measured in parallel.")
    ap.add_argument("--gamma", type=float, default=None, help="Summary only over cameras with this gamma.")
    ap.add_argument("--res", default=None, help="Summary only over this resolution, e.g. 1280x720.")
    a = ap.parse_args(argv)

    nights = findNights(a.paths)
    print("{:d} nights found".format(len(nights)), flush=True)

    rows = []
    with Pool(a.workers) as pool:
        for i, row in enumerate(pool.imap_unordered(measureNight, [(n, a.ffs_per_night) for n in nights])):
            rows.append(row)
            if row.get("offset_mag") is not None:
                print("[{:d}/{:d}] {} {} offset {:+.3f} mag ({:d} FFs)".format(i + 1, len(nights), row["station"],
                      row["night"], row["offset_mag"], row["n_ffs"]), flush=True)
            else:
                print("[{:d}/{:d}] skipped {}: {}".format(i + 1, len(nights), row["source"], row["note"]), flush=True)

    with open(a.output, "w", newline="") as fo:
        wr = csv.DictWriter(fo, fieldnames=FIELDS, extrasaction="ignore")
        wr.writeheader()
        for r in sorted(rows, key=lambda r: (str(r.get("station")), str(r.get("night")))):
            wr.writerow(r)

    st, sel = summarize(rows, gamma=a.gamma, res=a.res)
    print("\nPer-station 2.5 log10(T_lin/G_lin), median over nights ({:d} station-nights, {:d} stations):".format(
        len(sel), len(st)))
    for k in sorted(st):
        print("   {:s} {:+.3f}".format(k, st[k]))
    if st:
        v = np.array(list(st.values()))
        print("\nc0 (median over stations): {:.3f} mag   spread p16-p84 {:.3f}..{:.3f}, sd {:.3f}, "
              "error of the median ~{:.3f}".format(np.median(v), np.percentile(v, 16), np.percentile(v, 84),
              np.std(v), 1.253*np.std(v)/np.sqrt(len(v))))
    print("Per station-night table: {}".format(os.path.abspath(a.output)))


if __name__ == "__main__":
    main()
