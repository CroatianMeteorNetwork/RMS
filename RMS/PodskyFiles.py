""" The podsky files of a camera's day, for the frames timelapse archive.

podsky (the pod's sky-loss maps) writes into its state directory, per camera and day,
<state>/days/<YYYYMMDD>/<ID>.day.json: the camera's files of that day (the loss maps <ID>.sky, the day record
<ID>.bin and its description), each with its size and sha256, and the calibration the day was read under.
podsky closes a day minutes after the last day frame; the timelapse archive is built hours later, after the
night's processing, so the archive step does not wait: it takes what is there.

For a timelapse this module finds the manifests whose maps fall in the timelapse's time range, checks every
listed file against its size and checksum, and returns the files to put in the archive together with a note
that says what was put in and what was not, and why. The note goes into the archive too, so the archive
says for itself whether it carries podsky's files.

A camera's night has the same under <state>/nights/<YYYYMMDD>/<ID>.night.json (the night named by its evening's
date): the pod's night map on the camera's blocks, <ID>.sky. It goes into the archive of the night's timelapse
under podsky/nights/<night>/, and the note lists it under "nights".

Nothing of podsky is imported: a manifest is JSON.
"""

from __future__ import print_function, division, absolute_import

import calendar
import datetime
import hashlib
import json
import os
import re

from RMS.Logger import getLogger

log = getLogger("rmslogger")


# Layout of the note written into the archive (2: "nights" beside "days")
NOTE_LAYOUT = 2

# The note's file name ends with this, in place of the timelapse's frames_timelapse.mp4
NOTE_SUFFIX = "podsky.json"

# podsky's manifest of a camera's day, in <state>/days/<YYYYMMDD>/
MANIFEST_SUFFIX = ".day.json"

# Directory of podsky's files inside the archive, under the archive's top directory
ARCHIVE_DIR = "podsky"

# What podsky keeps per camera: (the note's list, the state directory's subdirectory, the manifest's suffix, the
#   key of the directory's name in the note's entry, the directories under ARCHIVE_DIR in the archive)
KINDS = [("days", "days", MANIFEST_SUFFIX, "day", []),
         ("nights", "nights", ".night.json", "night", ["nights"])]

_RANGE_RE = re.compile(r"_(\d{8}-\d{6})_to_(\d{8}-\d{6})_")


def timelapseTimeRange(video_path):
    """ The UTC time range a frames timelapse covers, from its file name
    (<ID>_<YYYYMMDD-HHMMSS>_to_<YYYYMMDD-HHMMSS>_frames_timelapse.mp4).

    Arguments:
        video_path: [str] Path of the timelapse .mp4.

    Return:
        (t_start, t_end): [tuple of float] Unix times, or None when the name does not hold a range.
    """

    match = _RANGE_RE.search(os.path.basename(video_path))
    if match is None:
        return None

    try:
        t_start, t_end = [calendar.timegm(datetime.datetime.strptime(s, "%Y%m%d-%H%M%S").timetuple())
                          for s in match.groups()]
    except ValueError:
        return None

    return float(t_start), float(t_end)


def notePath(video_path):
    """ Path of the podsky note of a frames timelapse, next to the video.

    Arguments:
        video_path: [str] Path of the timelapse .mp4.

    Return:
        [str] Path of the note.
    """

    name = os.path.basename(video_path)
    if name.endswith("frames_timelapse.mp4"):
        name = name[:-len("frames_timelapse.mp4")] + NOTE_SUFFIX
    else:
        name = os.path.splitext(name)[0] + "_" + NOTE_SUFFIX

    return os.path.join(os.path.dirname(video_path), name)


def sha256(path):
    """ sha256 of a file, as hex. """

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)

    return h.hexdigest()


def _candidateDays(t_start, t_end):
    """ The day directory names a time range can fall in: its UTC dates and the day on either side (podsky
    names a day by the local solar date).
    """

    epoch = datetime.datetime(1970, 1, 1)
    first = (epoch + datetime.timedelta(seconds=t_start)).date() - datetime.timedelta(days=1)
    last = (epoch + datetime.timedelta(seconds=t_end)).date() + datetime.timedelta(days=1)

    return [(first + datetime.timedelta(days=i)).strftime("%Y%m%d") for i in range((last - first).days + 1)]


def _checkDay(day_dir, day, manifest_name, manifest, key="day", archive_sub=()):
    """ Check a manifest's files. Returns (files, entry): the (path, name in the archive) pairs of the
    manifest and of the files that are there and whole, and the note's entry for the day (or the night:
    key is the entry's key for the directory's name, archive_sub the directories above it in the archive).
    """

    in_archive = lambda name: "/".join([ARCHIVE_DIR] + list(archive_sub) + [day, name])

    files = [(os.path.join(day_dir, manifest_name), in_archive(manifest_name))]
    entry = {key: day, "manifest": in_archive(manifest_name), "podsky": manifest.get("podsky"),
             "health": manifest.get("health"), "files": [], "left_out": []}

    for listed in manifest.get("files", []):

        name = listed.get("name", "")
        path = os.path.join(day_dir, name)

        # A manifest lists names in its own directory only
        if (not name) or (os.path.basename(name) != name):
            why = "not a file name"

        elif not os.path.isfile(path):
            why = "missing"

        elif os.path.getsize(path) != listed.get("bytes"):
            why = "size differs from the manifest"

        elif sha256(path) != listed.get("sha256"):
            why = "checksum differs from the manifest"

        else:
            files.append((path, in_archive(name)))
            entry["files"].append({"name": name, "path": in_archive(name), "kind": listed.get("kind"),
                                   "bytes": listed.get("bytes"), "sha256": listed.get("sha256")})
            continue

        entry["left_out"].append({"name": name, "why": why})

    return files, entry


def podskyFilesForTimelapse(state_dir, station_id, video_path):
    """ The podsky files that belong in a frames timelapse's archive, and the note about them.

    Arguments:
        state_dir: [str] podsky's state directory (config.podsky_state_dir).
        station_id: [str] The camera's station ID.
        video_path: [str] Path of the timelapse .mp4; its name gives the time range.

    Return:
        (files, note): files is a list of (path, name in the archive) of the manifests and of every listed
            file that is there and whole; note is the dictionary to write into the archive. ("present" is
            True when at least one day's manifest was found; "left_out" in a day lists the files that were
            not taken and why.) (None, None) when the station has no podsky state directory: the archive
            is then built as it always was.
    """

    state_dir = os.path.expanduser(state_dir) if state_dir else state_dir
    if (not state_dir) or (not any(os.path.isdir(os.path.join(state_dir, kind[1])) for kind in KINDS)):
        return None, None

    note = {"layout": NOTE_LAYOUT, "station": station_id, "video": os.path.basename(video_path),
            "present": False, "days": [], "nights": []}

    time_range = timelapseTimeRange(video_path)
    if time_range is None:
        note["reason"] = "the timelapse's name holds no time range"
        return [], note

    t_start, t_end = time_range
    note.update({"t_start": t_start, "t_end": t_end})

    files = []
    unreadable = []

    for note_list, sub_dir, suffix, key, archive_sub in KINDS:

        manifest_name = station_id + suffix

        for day in _candidateDays(t_start, t_end):

            day_dir = os.path.join(state_dir, sub_dir, day)
            manifest_path = os.path.join(day_dir, manifest_name)
            if not os.path.isfile(manifest_path):
                continue

            try:
                with open(manifest_path) as f:
                    manifest = json.load(f)
                health = manifest.get("health") or {}
                first, last = health.get("t_first"), health.get("t_last")

            except (IOError, OSError, ValueError, AttributeError):
                unreadable.append(day if sub_dir == "days" else "/".join([sub_dir, day]))
                continue

            # The maps have to fall in the timelapse's time range
            if (first is None) or (last is None) or (last < t_start) or (first > t_end):
                continue

            # A night's range is the pod's, the same for every camera, and the cameras switch one after
            #   another: it reaches a minute or so into this camera's day on either side. The night belongs
            #   to the timelapse that holds its middle, so a day's timelapse never takes one
            if (sub_dir == "nights") and not (t_start <= 0.5*(first + last) <= t_end):
                continue

            day_files, entry = _checkDay(day_dir, day, manifest_name, manifest, key=key, archive_sub=archive_sub)
            files += day_files
            note[note_list].append(entry)

    note["present"] = (len(note["days"]) + len(note["nights"])) > 0

    if unreadable:
        note["unreadable_manifests"] = unreadable

    if not note["present"]:
        note["reason"] = "podsky has no manifest with maps in this time range"

    return files, note


def writeNote(note, video_path):
    """ Write the note next to the video.

    Arguments:
        note: [dict] From podskyFilesForTimelapse.
        video_path: [str] Path of the timelapse .mp4.

    Return:
        [str] Path of the note.
    """

    path = notePath(video_path)
    with open(path, "w") as f:
        json.dump(note, f, indent=1, sort_keys=True)

    return path


def describe(note):
    """ One line about a note, for the log. """

    if not note["present"]:
        return "no podsky files: {}".format(note.get("reason", ""))

    entries = note["days"] + note.get("nights", [])
    n_files = sum(len(d["files"]) for d in entries)
    n_bytes = sum(f["bytes"] for d in entries for f in d["files"])
    left_out = ["{} ({})".format(f["name"], f["why"]) for d in entries for f in d["left_out"]]

    names = [d["day"] for d in note["days"]] + ["the night of " + d["night"] for d in note.get("nights", [])]
    line = "podsky files of {}: {:d} files, {:.0f} MB".format(", ".join(names), n_files, n_bytes/1e6)
    if left_out:
        line += "; left out: " + ", ".join(left_out)

    return line
