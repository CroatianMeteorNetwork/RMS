from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")

import RMS.Detection as Detection
import RMS.DetectStarsAndMeteors as DSM


def makeFF(nrows=10, ncols=10, excess=26, std=3):
    """ FF stand-in whose maxpixel sits a constant excess above avepixel. """

    return SimpleNamespace(nrows=nrows, ncols=ncols,
        maxpixel=np.full((nrows, ncols), 50 + excess, dtype=np.uint8),
        avepixel=np.full((nrows, ncols), 50, dtype=np.uint8),
        stdpixel=np.full((nrows, ncols), std, dtype=np.uint8))


def test_check_white_ratio_rejection_is_debug_only(monkeypatch):
    """ A single skipped image is normal and never reaches warning level. """

    warning_messages = []
    debug_messages = []
    monkeypatch.setattr(Detection.log, 'warning', warning_messages.append)
    monkeypatch.setattr(Detection.log, 'debug', debug_messages.append)

    ff = makeFF(nrows=10, ncols=100)
    rejected_image = np.zeros((ff.nrows, ff.ncols), dtype=np.uint8)
    rejected_image.flat[:51] = 1

    assert not Detection.checkWhiteRatio(rejected_image, ff, 0.05)
    assert not warning_messages
    assert len(debug_messages) == 1
    assert "White ratio is 0.0510" in debug_messages[0]
    assert "max_white_ratio threshold: 0.0500" in debug_messages[0]


def test_check_white_ratio_records_diagnostics():
    """ Checks, rejections and the noise floor of the first rejected image are recorded. """

    ff = makeFF(excess=26, std=3)
    rejected_image = np.ones((ff.nrows, ff.ncols), dtype=np.uint8)
    accepted_image = np.zeros((ff.nrows, ff.ncols), dtype=np.uint8)

    diagnostics = {}
    assert Detection.checkWhiteRatio(accepted_image, ff, 0.05, diagnostics=diagnostics)
    assert diagnostics == {'white_ratio_checks': 1, 'white_ratio_max': 0.0}

    assert not Detection.checkWhiteRatio(rejected_image, ff, 0.05, diagnostics=diagnostics)
    assert diagnostics['white_ratio_checks'] == 2
    assert diagnostics['white_ratio_rejections'] == 1
    assert diagnostics['white_ratio_max'] == 1.0
    assert diagnostics['maxpixel_excess_median'] == 26.0
    assert diagnostics['stdpixel_median'] == 3.0

    # The noise floor describes the first rejected image and is not overwritten
    assert not Detection.checkWhiteRatio(rejected_image, makeFF(excess=5, std=2), 0.05,
        diagnostics=diagnostics)
    assert diagnostics['white_ratio_rejections'] == 2
    assert diagnostics['maxpixel_excess_median'] == 26.0


def makeResult(name, skipped=None, ran=True):
    """ Detection result tuple for one image: not run (no stars), run and passed, or run and skipped. """

    if not ran:
        return (name, [[], [], [], []], [], {})

    diagnostics = {'white_ratio_checks': 1, 'white_ratio_max': 0.01}

    if skipped is not None:
        diagnostics.update({'white_ratio_rejections': 1, 'white_ratio_max': skipped,
            'maxpixel_excess_median': 26.0, 'stdpixel_median': 3.0})

    return (name, [[], [], [], []], [], diagnostics)


def test_report_white_ratio_skips_warns_on_mostly_skipped_night(monkeypatch):
    """ A night on which most star-bearing images were skipped is reported once, with the noise floor. """

    warning_messages = []
    monkeypatch.setattr(DSM.log, 'warning', warning_messages.append)

    results = [makeResult('FF{:03d}'.format(i), skipped=0.68) for i in range(8)]
    results += [makeResult('FF{:03d}'.format(i)) for i in range(8, 12)]
    results += [makeResult('FF{:03d}'.format(i), ran=False) for i in range(12, 30)]

    assert DSM.reportWhiteRatioSkips(results) == (8, 12)
    assert len(warning_messages) == 1
    assert "skipped on 8 of 12 images" in warning_messages[0]
    assert "median white ratio 0.68" in warning_messages[0]
    assert "26.0 ADU against a median stdpixel of 3.0 ADU" in warning_messages[0]


def test_report_white_ratio_skips_silent_on_isolated_rejections(monkeypatch):
    """ A few bright images on an otherwise normal night are not a warning. """

    warning_messages = []
    monkeypatch.setattr(DSM.log, 'warning', warning_messages.append)

    results = [makeResult('FF{:03d}'.format(i), skipped=0.07) for i in range(2)]
    results += [makeResult('FF{:03d}'.format(i)) for i in range(2, 40)]

    assert DSM.reportWhiteRatioSkips(results) == (2, 40)
    assert not warning_messages


def test_report_white_ratio_skips_silent_below_minimum_images(monkeypatch):
    """ A handful of skipped twilight images with no real night behind them is not a warning. """

    warning_messages = []
    monkeypatch.setattr(DSM.log, 'warning', warning_messages.append)

    results = [makeResult('FF{:03d}'.format(i), skipped=0.3) for i in range(5)]

    assert DSM.reportWhiteRatioSkips(results) == (5, 5)
    assert not warning_messages


def test_save_detections_accepts_results_without_diagnostics(tmp_path, monkeypatch):
    """ Results restored from backups written before the diagnostics were added still save. """

    monkeypatch.setattr(DSM.log, 'warning', lambda message: None)
    config = SimpleNamespace(stationID='XX0001', height=10, width=10, fps=25, hot_pixels_filter=False)

    results = [('FF_XX0001_a.fits', [[], [], [], []], []), makeResult('FF_XX0001_b.fits')]

    calstars_name, ftpdetectinfo_name, ff_detected = DSM.saveDetections(results, str(tmp_path), config)

    assert ff_detected == []
    assert (tmp_path/calstars_name).exists()
    assert (tmp_path/ftpdetectinfo_name).exists()


def _segment(first_point, second_point, frame_min, frame_max):
    """ A line of the 3D detector: two points (x, y, frame) on it, the point count, the quality and the frame
    range.
    """

    return [first_point, second_point, 10, 10.0, frame_min, frame_max]


def test_merge3DLines_merges_segments_given_later_first():
    """ Two segments of one meteor must merge whatever their order in the list.

    The merge compares each segment with the vector from the start of the first segment to the end of the
    second one. With the later segment first that vector pointed back in time (about 180 deg from both
    segments), so the segments of one meteor stayed apart.
    """

    # A meteor moving 4 px right and 3 px down per frame, found as two segments overlapping in frames 15-20
    early = _segment((0, 0, 0), (40, 30, 10), 0, 20)
    late = _segment((80, 60, 20), (160, 120, 40), 15, 40)

    # Merged into one line covering both frame ranges, in either order
    for line_list in ([early, late], [late, early]):
        merged = Detection.merge3DLines(line_list, 20)
        assert len(merged) == 1
        assert merged[0][4:6] == [0, 40]


def test_merge3DLines_keeps_crossing_meteors_apart():
    """ Two meteors at the same time in different directions must not merge, whatever their order. """

    # One moving right, one moving down, on overlapping frames
    right = _segment((0, 100, 0), (100, 100, 20), 0, 20)
    down = _segment((300, 0, 5), (300, 100, 25), 5, 25)

    for line_list in ([right, down], [down, right]):
        assert len(Detection.merge3DLines(line_list, 20)) == 2


def test_merge3DLines_keeps_parallel_objects_apart():
    """ Two objects moving in similar directions at the same time, far apart in the image, must not merge.

    The vector from the start of one to the end of the other is within the angle threshold of both lines, but
    the merged line has at most one of them in its stripe.
    """

    # Two objects in FF_PL000P_20260625_004317: one along the top of the image, one 150 px below it
    top = _segment((945, 6, 204), (813, 13, 218), 199, 224)
    lower = _segment((562, 156, 225), (491, 189, 231), 221, 237)

    # Merged by the angles alone, kept apart when both have to lie within 15 px of the line through their ends
    assert len(Detection.merge3DLines([top, lower], 20)) == 1
    assert len(Detection.merge3DLines([top, lower], 20, max_distance=15)) == 2

    # The segments of one meteor still merge
    early = _segment((0, 0, 0), (40, 30, 10), 0, 20)
    late = _segment((80, 60, 20), (160, 120, 40), 15, 40)
    assert len(Detection.merge3DLines([early, late], 20, max_distance=15)) == 1


def test_mergeLines_compares_lines_over_the_longer_side():
    """ Two lines at a small angle merge and two at a larger angle don't, on an image of any orientation.

    The ends of the lines are compared, so the angle at which they are still merged depends on the length on which they
    are sampled. Over the shorter side of the image (after #1313), lines up to 7.6 deg apart were merged at the default
    distance, and the averaged line missed the meteor.
    """

    # KHT lines through the middle of the image, overlapping in frames 10-20
    line = (5.0, 45.0, 0, 20)
    close_line = (5.0, 48.0, 10, 30)
    other_line = (5.0, 51.0, 10, 30)

    # The ends of the lines are about 33 and 67 px apart over 1280 px
    for img_w, img_h in [(1280, 720), (720, 1280)]:
        assert len(Detection.mergeLines([line, close_line], 50, img_w, img_h)) == 1
        assert len(Detection.mergeLines([line, other_line], 50, img_w, img_h)) == 2


def test_merge3DLines_merged_line_spans_both_segments():
    """ The merged line runs from the start of the earlier segment to the end of the later one, not along the
    first segment only.
    """

    early = _segment((0, 0, 0), (40, 30, 10), 0, 20)
    late = _segment((80, 60, 20), (160, 120, 40), 15, 40)

    for line_list in ([early, late], [late, early]):
        merged = Detection.merge3DLines(line_list, 20)
        assert tuple(merged[0][0]) == (0, 0, 0)
        assert tuple(merged[0][1]) == (160, 120, 40)


def test_merge3DLines_merged_line_spans_both_segments_with_shared_end_frames():
    """ When both segments end in the same frame, the merged line ends at the end point farther from its start.

    In FF_PL0008_20261118_015549 a short meteor at the edge of the image was found twice, both lines ending in
    frame 101 one pixel apart. The merged line ended at the nearer one and pointed a few degrees off the meteor,
    which was then lost.
    """

    first = _segment((2, 512, 97), (9, 536, 101), 97, 102)
    second = _segment((4, 517, 98), (8, 536, 101), 95, 102)

    for line_list in ([first, second], [second, first]):
        merged = Detection.merge3DLines(line_list, 20)
        assert len(merged) == 1
        assert tuple(merged[0][0]) == (2, 512, 97)
        assert tuple(merged[0][1]) == (9, 536, 101)


def _mergeConfig(**kwargs):
    """ The config values the merging of detections reads. """

    values = dict(merge_detections=True, merge_det_max_distance=10, merge_det_max_gap=25, merge_det_use_fr=True,
        vect_angle_thresh=20)
    values.update(kwargs)

    return SimpleNamespace(**values)


def _piece(x0, y0, vx, vy, frame_beg, frame_end, intensity=100, noise=0.0, seed=0):
    """ Centroids of a piece of a moving object with all columns (frame, sequence number, X, Y, intensity,
    background, SNR, saturated pixels).
    """

    rng = np.random.default_rng(seed)
    frames = np.arange(frame_beg, frame_end + 1, dtype=np.float64)
    x = x0 + vx*(frames - frame_beg) + rng.normal(0, noise, len(frames)) if noise else x0 + vx*(frames - frame_beg)
    y = y0 + vy*(frames - frame_beg) + rng.normal(0, noise, len(frames)) if noise else y0 + vy*(frames - frame_beg)

    return np.column_stack((frames, frames, x, y, np.full(len(frames), intensity), np.full(len(frames), 30),
        np.full(len(frames), 10), np.zeros(len(frames))))


def _track(frame, x0=100.0, y0=100.0, vx=8.0, vy=4.0, frame0=50):
    """ Position of one object moving at a constant speed. """

    return x0 + vx*(frame - frame0), y0 + vy*(frame - frame0)


def _detection(centroids):
    return [0.0, 0.0, centroids]


def test_mergeDetections_joins_pieces_of_one_object():
    """ Pieces of one object (found twice in the same frames, and continued after a gap of 10 frames) end up as
    one detection holding every frame once.
    """

    x0, y0 = _track(50)
    whole = _piece(x0, y0, 8, 4, 50, 80, noise=0.5, seed=1)

    # The same frames found again with a little offset, and the continuation after a gap
    x55, y55 = _track(55)
    twice = _piece(x55 + 1, y55 + 1, 8, 4, 55, 70, intensity=50, noise=0.5, seed=2)
    x1, y1 = _track(91)
    later = _piece(x1, y1, 8, 4, 91, 110, noise=0.5, seed=3)

    merged = Detection.mergeDetections([_detection(c) for c in (later, twice, whole)], _mergeConfig(), 720, 1280)

    assert len(merged) == 1
    centroids = merged[0][2]
    assert list(centroids[:, 0]) == list(range(50, 81)) + list(range(91, 111))

    # The centroids of the brighter piece are kept where both had one
    assert np.all(centroids[:, 4] == 100)


def test_mergeDetections_keeps_pieces_too_far_apart_in_time():
    """ A gap longer than merge_det_max_gap keeps the pieces apart, even on one track. """

    x0, y0 = _track(50)
    x1, y1 = _track(110)
    pieces = [_piece(x0, y0, 8, 4, 50, 80), _piece(x1, y1, 8, 4, 110, 130)]

    assert len(Detection.mergeDetections([_detection(c) for c in pieces], _mergeConfig(), 720, 1280)) == 2


def test_mergeDetections_keeps_simultaneous_meteors_apart():
    """ Two meteors at the same time in different places, also parallel, are not merged. """

    pieces = [_piece(100, 100, 8, 4, 50, 80), _piece(100, 160, 8, 4, 52, 84), _piece(600, 100, -3, 9, 60, 90)]

    assert len(Detection.mergeDetections([_detection(c) for c in pieces], _mergeConfig(), 720, 1280)) == 3


def test_mergeDetections_keeps_different_speeds_apart():
    """ Two long pieces where one would continue the other in place but at twice the speed stay apart. """

    x0, y0 = _track(50)
    slow = _piece(x0, y0, 4, 2, 50, 80)
    fast = _piece(x0 + 4*31, y0 + 2*31, 12, 6, 81, 100)

    assert len(Detection.mergeDetections([_detection(c) for c in (slow, fast)], _mergeConfig(), 720, 1280)) == 2


def test_mergeDetections_keeps_a_slower_meteor_on_the_same_line_apart():
    """ A short piece on the line of a long one, but behind where the long one would be at its frames (a second
    meteor at another speed), is not merged: the motion of the long piece carried over to its frames misses it.
    One fit through both pieces bent to the short one and merged it.
    """

    x0, y0 = _track(50)
    fast = _piece(x0, y0, 8, 4, 50, 90)

    # On the same line, 2 frames after the end of the fast one but where it was then, at half its speed
    x1, y1 = _track(90)
    slow = _piece(x1, y1, 4, 2, 92, 96)

    merged = Detection.mergeDetections([_detection(c) for c in (fast, slow)], _mergeConfig(), 720, 1280)
    assert len(merged) == 2


def _blobConnected(img_thres):
    """ The threshold connection of mergeDetections on a thresholded image, all pixels peaking in frame 60.

    Arguments:
        img_thres: [ndarray] Thresholded image, 1 above the threshold.

    Return:
        [function] connected(frame, x1, y1, x2, y2), see Detection.sameEvent.
    """

    maxframe = np.full(img_thres.shape, 60, dtype=np.uint8)

    def connected(frame, x1, y1, x2, y2):
        """ Fraction of the segment above the threshold (Detection.ffThresholdConnected). """
        return Detection.ffThresholdConnected(img_thres, maxframe, 5, 60, x1, y1, x2, y2)

    return connected


def test_mergeDetections_joins_duplicates_inside_one_bright_object():
    """ Two detections in the same frames, further apart than the merging distance but inside one lit object
    (around different lines of the halo of a bright meteor), are one detection; with dark sky between them
    they stay apart.
    """

    # Both pieces at frame 60 only for the connection, 30 px apart across the track
    pieces = [_piece(100, 100, 0.0, 0.0, 60, 64), _piece(100, 130, 0.0, 0.0, 60, 64, intensity=50)]

    lit = np.zeros((720, 1280), dtype=np.uint8)
    lit[95:136, 95:106] = 1
    merged = Detection.mergeDetections([_detection(c) for c in pieces], _mergeConfig(), 720, 1280,
        connected=_blobConnected(lit))
    assert len(merged) == 1

    # Dark sky between the two pieces
    apart = np.copy(lit)
    apart[110:120, :] = 0
    merged = Detection.mergeDetections([_detection(c) for c in pieces], _mergeConfig(), 720, 1280,
        connected=_blobConnected(apart))
    assert len(merged) == 2


def test_mergeDetections_can_be_turned_off():
    """ With merge_detections off the detections are returned as they are. """

    x0, y0 = _track(50)
    pieces = [_piece(x0, y0, 8, 4, 50, 80), _piece(x0, y0, 8, 4, 50, 80)]

    config = _mergeConfig(merge_detections=False)
    assert len(Detection.mergeDetections([_detection(c) for c in pieces], config, 720, 1280)) == 2


def _frFollowing(frame_beg, frame_end, size=100, line_track=_track):
    """ An FR file with one line whose cutouts follow the object of _track() over the given frames. """

    from RMS.Formats.FRbin import fr_struct

    fr = fr_struct()
    fr.lines = 1
    frames = list(range(frame_beg, frame_end + 1))
    positions = [line_track(frame) for frame in frames]
    fr.t = [frames]
    fr.xc = [[int(round(x)) for x, _ in positions]]
    fr.yc = [[int(round(y)) for _, y in positions]]
    fr.size = [[size]*len(frames)]
    fr.frameNum = [len(frames)]
    fr.frames = [[np.zeros((size, size), np.uint8) for _ in frames]]

    return fr


def test_mergeDetections_joins_pieces_in_one_FR_line():
    """ Pieces too far apart in time to be merged on their own are merged when the cutouts of one FR line
    hold both: the fireball detection of the capture followed them as one object.
    """

    x0, y0 = _track(50)
    x1, y1 = _track(120)
    pieces = [_piece(x0, y0, 8, 4, 50, 80), _piece(x1, y1, 8, 4, 120, 140)]

    # 39 frames apart: kept apart without the FR file
    assert len(Detection.mergeDetections([_detection(c) for c in pieces], _mergeConfig(), 720, 1280)) == 2

    fr = _frFollowing(45, 145)
    merged = Detection.mergeDetections([_detection(c) for c in pieces], _mergeConfig(), 720, 1280, fr=fr)
    assert len(merged) == 1
    assert len(merged[0][2]) == len(pieces[0]) + len(pieces[1])

    # Not with merge_det_use_fr off
    config = _mergeConfig(merge_det_use_fr=False)
    assert len(Detection.mergeDetections([_detection(c) for c in pieces], config, 720, 1280, fr=fr)) == 2


def test_mergeDetections_FR_line_must_hold_both_pieces():
    """ An FR line following only one of the pieces does not merge them. """

    x0, y0 = _track(50)
    x1, y1 = _track(120)
    pieces = [_piece(x0, y0, 8, 4, 50, 80), _piece(x1, y1, 8, 4, 120, 140)]

    fr = _frFollowing(45, 85)
    assert len(Detection.mergeDetections([_detection(c) for c in pieces], _mergeConfig(), 720, 1280, fr=fr)) == 2


def test_mergeDetections_FR_line_does_not_join_other_directions():
    """ Long pieces in one FR line moving in different directions are not merged. """

    x0, y0 = _track(50)
    along = _piece(x0, y0, 8, 4, 50, 80)
    across = _piece(x0, y0, 4, -8, 50, 80)

    # Cutouts large enough to hold both
    fr = _frFollowing(45, 85, size=600)
    assert len(Detection.mergeDetections([_detection(c) for c in (along, across)], _mergeConfig(), 720, 1280,
        fr=fr)) == 2


def test_mergeDetections_FR_line_does_not_join_two_meteors_at_once():
    """ Two meteors at the same time in the cutouts of one FR line, one too short for its direction to count
    (FF_PL0008_20261118_000914: 7 centroids crossing 18 of the other at 77 deg, 100 px away), are not merged:
    one object is not in two places in the same frames. Pieces of one object in the same frames still are.
    """

    x0, y0 = _track(50)
    long_piece = _piece(x0, y0, 4, 2.5, 50, 67)
    short_piece = _piece(x0 + 100, y0 + 70, -2.6, 7.3, 49, 55)

    fr = _frFollowing(45, 85, size=600)
    assert len(Detection.mergeDetections([_detection(c) for c in (long_piece, short_piece)], _mergeConfig(),
        720, 1280, fr=fr)) == 2

    # The same object found twice in the same frames, a few px apart, is one detection
    twice = _piece(x0 + 3, y0 + 2, 4, 2.5, 52, 58, intensity=50)
    assert len(Detection.mergeDetections([_detection(c) for c in (long_piece, twice)], _mergeConfig(),
        720, 1280, fr=fr)) == 1


def test_loadFRFile_reads_the_FR_file_of_the_FF_file(tmp_path):
    """ The FR file of the FF file is found by its name, and its absence or another input type gives None. """

    from RMS.Formats import FRbin

    ff_name = 'FF_XX0001_20261123_000000_000_0000256.fits'
    img_handle = SimpleNamespace(input_type='ff', dir_path=str(tmp_path), name=lambda: ff_name)

    assert Detection.loadFRFile(img_handle) is None

    FRbin.write(_frFollowing(50, 60), str(tmp_path), 'FR_XX0001_20261123_000000_000_0000256.bin')
    fr = Detection.loadFRFile(img_handle)
    assert fr.lines == 1
    assert list(fr.t[0]) == list(range(50, 61))

    img_handle.input_type = 'video'
    assert Detection.loadFRFile(img_handle) is None


def test_split_centroids_scales_the_jump_by_the_frames_missed():
    """ A fast meteor at the image edge (PL000L, 2026-12-17 02:57:22 UTC): about 17 px per frame, no centroid
        in frame 75, so the step 74 -> 76 is 37 px. Split there, the first piece kept only 3 frames after
        filterCentroids (the clipped centroid at y = 0 bends its fit) and the meteor was lost.
    """

    centroids = [[70.0, 70, 870.0, 0.0, 23], [71.0, 71, 875.1, 6.5, 3483], [72.0, 72, 884.3, 21.5, 1566],
        [73.1, 73, 893.2, 36.2, 563], [74.1, 74, 901.4, 49.4, 189], [76.1, 76, 920.0, 81.5, 32]]

    assert Detection.splitCentroids(centroids, 30) == [centroids]

    # The four frames of the meteor survive (frame 70, at the edge, is left to the edge filter)
    kept = Detection.filterCentroids(centroids, 2, 30)
    assert {71, 72, 73, 74} <= {int(c[1]) for c in kept}

    # A jump too long for the frames in between still splits
    far = centroids[:5] + [[76.1, 76, 990.0, 180.0, 32]]
    assert [len(s) for s in Detection.splitCentroids(far, 30)] == [5, 1]


def makeTrackFF(levels, nrows=200, ncols=300, seed=0):
    """ FF stand-in with noise (avepixel 40, std 4) and a 3x3 px object moving 10 px per frame from (50, 100),
        in frame i at the level levels[i] over the background (0 = not there).
    """

    rng = np.random.default_rng(seed)
    avepixel = np.full((nrows, ncols), 40, np.uint8)
    stdpixel = np.full((nrows, ncols), 4, np.uint8)
    maxpixel = (40 + np.clip(rng.normal(4, 2, (nrows, ncols)), 0, None)).astype(np.uint8)
    maxframe = rng.integers(0, 256, (nrows, ncols)).astype(np.uint8)
    for i, level in levels.items():
        if level:
            x, y = 50 + 10*(i - 100), 100
            maxpixel[y - 1:y + 2, x - 1:x + 2] = 40 + level
            maxframe[y - 1:y + 2, x - 1:x + 2] = i

    ff = SimpleNamespace(maxpixel=maxpixel, avepixel=avepixel, stdpixel=stdpixel, maxframe=maxframe, nframes=256)
    return SimpleNamespace(ff=ff, input_type='ff')


def test_extend_track_adds_the_faint_ends_and_gaps():
    """ The frames of a meteor below the detection threshold (k1_det*std + j1_det = 26 over the background) but
        clearly above the noise are added at both ends and in a gap; noise around the track is not.
    """

    import RMS.ConfigReader as cr

    config = cr.Config()
    config.deinterlace_order = -2
    config.gamma = 1.0

    # Faint 102-103, detected 104-110 without 107, faint 111-112, nothing after
    levels = {102: 16, 103: 18, 104: 60, 105: 80, 106: 80, 107: 20, 108: 80, 109: 60, 110: 40, 111: 18, 112: 16}
    img_handle = makeTrackFF(levels)
    detected = [i for i in range(104, 111) if i != 107]
    centroids = np.array([[i, i, 50 + 10*(i - 100), 100, 100, 40, 10, 0] for i in detected], dtype=np.float64)

    extended = Detection.extendTrack(centroids, img_handle, config)
    assert [int(c[1]) for c in extended] == list(range(102, 113))
    assert np.allclose(extended[:, 2], 50 + 10*(extended[:, 1] - 100), atol=0.5)
    assert np.all(extended[:, 7] == 0)

    # Saturated pixels are counted on the maxpixel as recorded, which a dark may have brought below the
    #   saturation level: the object of frame 111 saturated before the dark was subtracted
    raw = np.copy(img_handle.ff.maxpixel)
    raw[99:102, 159:162] = 255
    extended = Detection.extendTrack(centroids, img_handle, config, maxpixel_raw=raw)
    assert int(extended[extended[:, 1] == 111][0, 7]) == 9
    assert np.all(extended[extended[:, 1] != 111][:, 7] == 0)

    # Only noise around the same track: nothing added
    img_handle = makeTrackFF({i: levels[i] for i in detected})
    assert [int(c[1]) for c in Detection.extendTrack(centroids, img_handle, config)] == detected
