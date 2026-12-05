""" podsky's files in the frames timelapse archive: found by time range, checked against the manifest. """

import hashlib
import json
import os
import tarfile

from RMS import PodskyFiles
from RMS.ArchiveDetections import archiveFrameTimelapse


STATION = "XX0001"
# 2026-11-29 14:00:00 to 23:30:00 UTC
VIDEO = STATION + "_20261129-140000_to_20261129-233000_frames_timelapse.mp4"
T_START, T_END = 1795960800.0, 1795995000.0


def _makeDay(state_dir, day="20261129", t_first=T_START + 600, t_last=T_END - 600):
    """ A day of podsky's files with its manifest. """

    day_dir = os.path.join(str(state_dir), "days", day)
    os.makedirs(day_dir)

    files = []
    for name, kind, content in [(STATION + ".sky", "product", b"maps"*1000),
                                (STATION + ".bin", "record", b"record"*100),
                                (STATION + ".json", "record description", b"{}")]:
        with open(os.path.join(day_dir, name), "wb") as f:
            f.write(content)
        files.append({"name": name, "kind": kind, "bytes": len(content),
                      "sha256": hashlib.sha256(content).hexdigest()})

    with open(os.path.join(day_dir, STATION + ".day.json"), "w") as f:
        json.dump({"layout": 1, "station": STATION, "day": day, "podsky": "0.1.0", "files": files,
                   "health": {"records": 3, "missing": 0, "t_first": t_first, "t_last": t_last}}, f)

    return day_dir


def _makeTimelapse(frames_dir):
    """ A timelapse's video and frame times, as generateTimelapseFromFrameBlocks leaves them. """

    os.makedirs(str(frames_dir))
    mp4 = os.path.join(str(frames_dir), VIDEO)
    js = mp4.replace("frames_timelapse.mp4", "frametimes.json")
    with open(mp4, "wb") as f:
        f.write(b"video")
    with open(js, "w") as f:
        f.write("{}")

    return mp4, js


def test_time_range_is_read_from_the_timelapse_name():
    assert PodskyFiles.timelapseTimeRange("/x/" + VIDEO) == (T_START, T_END)
    assert PodskyFiles.timelapseTimeRange("/x/video.mp4") is None


def test_no_state_directory_changes_nothing(tmp_path):
    assert PodskyFiles.podskyFilesForTimelapse(str(tmp_path/"none"), STATION, VIDEO) == (None, None)

    mp4, _ = _makeTimelapse(tmp_path/"FramesFiles")
    archive, = archiveFrameTimelapse(str(tmp_path/"FramesFiles"), [(mp4, _)], station_id=STATION,
                                     podsky_state_dir=str(tmp_path/"none"))
    with tarfile.open(archive) as tar:
        assert sorted(tar.getnames()) == sorted(["FramesFiles/" + VIDEO,
            "FramesFiles/" + VIDEO.replace("frames_timelapse.mp4", "frametimes.json")])
    assert not os.path.exists(PodskyFiles.notePath(mp4))


def test_the_days_files_go_in_under_podsky_with_a_note(tmp_path):
    state = tmp_path/"state"
    day_dir = _makeDay(state)
    _makeDay(state, day="20261128", t_first=T_START - 86400, t_last=T_END - 86400)      # another day's maps
    mp4, js = _makeTimelapse(tmp_path/"FramesFiles")

    archive, = archiveFrameTimelapse(str(tmp_path/"FramesFiles"), [(mp4, js)], station_id=STATION,
                                     podsky_state_dir=str(state))

    with open(archive, "rb") as f:
        assert f.read(2) != b"\x1f\x8b"                         # a plain tar: its contents are compressed already

    with tarfile.open(archive) as tar:
        names = tar.getnames()
        note = json.loads(tar.extractfile("FramesFiles/" + os.path.basename(PodskyFiles.notePath(mp4))).read()
                          .decode())
        sky = tar.extractfile("FramesFiles/podsky/20261129/" + STATION + ".sky").read()

    assert sky == b"maps"*1000
    for name in (".day.json", ".sky", ".bin", ".json"):
        assert "FramesFiles/podsky/20261129/" + STATION + name in names
    assert not any("20261128" in n for n in names)

    assert note["present"] and [d["day"] for d in note["days"]] == ["20261129"]
    assert [f["name"] for f in note["days"][0]["files"]] == [STATION + ".sky", STATION + ".bin", STATION + ".json"]
    assert note["days"][0]["left_out"] == []

    # podsky's own files stay where they were
    assert sorted(os.listdir(day_dir)) == sorted([STATION + s for s in (".day.json", ".sky", ".bin", ".json")])


def test_a_file_the_manifest_does_not_describe_is_left_out_and_noted(tmp_path):
    state = tmp_path/"state"
    day_dir = _makeDay(state)
    with open(os.path.join(day_dir, STATION + ".bin"), "ab") as f:      # grown since the manifest
        f.write(b"more")
    os.remove(os.path.join(day_dir, STATION + ".json"))

    files, note = PodskyFiles.podskyFilesForTimelapse(str(state), STATION, "/x/" + VIDEO)

    assert [name for _, name in files] == ["podsky/20261129/" + STATION + ".day.json",
                                           "podsky/20261129/" + STATION + ".sky"]
    assert note["present"]
    assert note["days"][0]["left_out"] == [{"name": STATION + ".bin", "why": "size differs from the manifest"},
                                           {"name": STATION + ".json", "why": "missing"}]
    assert "left out" in PodskyFiles.describe(note)


def test_no_manifest_in_the_time_range_is_said_in_the_archive(tmp_path):
    state = tmp_path/"state"
    _makeDay(state, day="20261128", t_first=T_START - 86400, t_last=T_END - 86400)
    mp4, js = _makeTimelapse(tmp_path/"FramesFiles")

    archive, = archiveFrameTimelapse(str(tmp_path/"FramesFiles"), [(mp4, js)], station_id=STATION,
                                     podsky_state_dir=str(state))

    with tarfile.open(archive) as tar:
        assert len(tar.getnames()) == 3
        note = json.loads(tar.extractfile("FramesFiles/" + os.path.basename(PodskyFiles.notePath(mp4))).read()
                          .decode())
    assert note["present"] is False and "no manifest" in note["reason"]


def _makeNight(state_dir, night="20261129", t_first=T_END + 900, t_last=T_END + 40000):
    """ A night of podsky's files with its manifest: the camera's night map alone. """

    night_dir = os.path.join(str(state_dir), "nights", night)
    os.makedirs(night_dir)

    content = b"night maps"*500
    with open(os.path.join(night_dir, STATION + ".sky"), "wb") as f:
        f.write(content)
    with open(os.path.join(night_dir, "maps.bin"), "wb") as f:           # the pod's own record: not listed
        f.write(b"pod")

    with open(os.path.join(night_dir, STATION + ".night.json"), "w") as f:
        json.dump({"layout": 1, "station": STATION, "night": night, "podsky": "0.1.0",
                   "files": [{"name": STATION + ".sky", "kind": "product", "bytes": len(content),
                              "sha256": hashlib.sha256(content).hexdigest()}],
                   "health": {"records": 3, "missing": 0, "t_first": t_first, "t_last": t_last}}, f)

    return night_dir


def test_the_nights_timelapse_takes_the_nights_files_and_not_the_days(tmp_path):
    state = tmp_path/"state"
    _makeDay(state)
    _makeNight(state)

    # The night that follows the day: 2026-11-29 23:45:00 to 2026-11-30 11:00:00 UTC
    night_video = STATION + "_20261129-234500_to_20261130-110000_frames_timelapse.mp4"
    files, note = PodskyFiles.podskyFilesForTimelapse(str(state), STATION, "/x/" + night_video)

    assert [name for _, name in files] == ["podsky/nights/20261129/" + STATION + ".night.json",
                                           "podsky/nights/20261129/" + STATION + ".sky"]
    assert note["present"] and note["days"] == [] and [n["night"] for n in note["nights"]] == ["20261129"]
    assert note["nights"][0]["files"][0]["path"] == "podsky/nights/20261129/" + STATION + ".sky"
    assert "the night of 20261129" in PodskyFiles.describe(note)

    # The day's timelapse takes the day's alone
    files, note = PodskyFiles.podskyFilesForTimelapse(str(state), STATION, "/x/" + VIDEO)
    assert all(name.startswith("podsky/20261129/") for _, name in files) and len(files) == 4
    assert note["nights"] == [] and [d["day"] for d in note["days"]] == ["20261129"]


def test_a_state_directory_with_nights_alone_is_read(tmp_path):
    state = tmp_path/"state"
    _makeNight(state)
    night_video = STATION + "_20261129-234500_to_20261130-110000_frames_timelapse.mp4"
    files, note = PodskyFiles.podskyFilesForTimelapse(str(state), STATION, "/x/" + night_video)
    assert note["present"] and len(files) == 2


def test_a_night_that_reaches_into_the_cameras_day_stays_with_the_nights_timelapse(tmp_path):
    # The night's range is the pod's: the cameras switch one after another, so it runs past this camera's
    #   switch to day at one end and starts before its switch to night at the other
    state = tmp_path/"state"
    _makeDay(state)
    _makeNight(state, night="20261128", t_first=T_START - 46700, t_last=T_START + 41)
    _makeNight(state, night="20261129", t_first=T_END - 54, t_last=T_END + 46700)

    files, note = PodskyFiles.podskyFilesForTimelapse(str(state), STATION, "/x/" + VIDEO)
    assert note["nights"] == [] and [d["day"] for d in note["days"]] == ["20261129"]
    assert all(name.startswith("podsky/20261129/") for _, name in files)

    # Each night goes to the timelapse of its own night, whose range it also overruns
    night_video = STATION + "_20261129-234500_to_20261130-110000_frames_timelapse.mp4"
    files, note = PodskyFiles.podskyFilesForTimelapse(str(state), STATION, "/x/" + night_video)
    assert [n["night"] for n in note["nights"]] == ["20261129"] and note["days"] == []
