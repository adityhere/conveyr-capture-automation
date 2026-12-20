from conveyor_capture.config import DedupeConfig, DetectionConfig, ZoneConfig
from conveyor_capture.detector import Detection
from conveyor_capture.grouping import LabelGroup, group_detections
from conveyor_capture.tracker import CLOSED, LATE, SUPPRESSED, TRIGGER, Tracker

ZONE_RECT = (0, 0, 1000, 600)


def label(x, values=("PABC", "Q10"), y=250, undecoded=0):
    """A label group whose left edge is at x: one 1D barcode per value, stacked."""
    dets = []
    for i, v in enumerate(values):
        dets.append(Detection(v, "Code128", (x, y + i * 50, x + 200, y + i * 50 + 40)))
    for j in range(undecoded):
        k = len(values) + j
        dets.append(Detection(None, "undecoded", (x, y + k * 50, x + 200, y + k * 50 + 40)))
    return group_detections(dets, 1.5)


def make(direction="left_to_right", line=0.5, **dedupe):
    return Tracker(ZoneConfig(direction=direction, trigger_line=line), DetectionConfig(),
                   DedupeConfig(**dedupe), ZONE_RECT)


def run(tracker, frames, dt=1 / 30):
    events = []
    t = 0.0
    for groups in frames:
        events += tracker.update(groups, t)
        t += dt
    events += tracker.update([], t + 5)
    return events


def kinds(events, kind):
    return [e for e in events if e.kind == kind]


def test_one_trigger_per_label_crossing_line():
    tr = make()
    frames = [label(x) for x in range(0, 900, 25)]
    ev = run(tr, frames)
    trig = kinds(ev, TRIGGER)
    assert len(trig) == 1
    assert trig[0].values == ["PABC", "Q10"]
    assert trig[0].reason == "crossed trigger line"
    closed = kinds(ev, CLOSED)
    assert len(closed) == 1 and closed[0].reason == "triggered"


def test_two_cartons_same_part_number_both_trigger():
    tr = make()
    a = [label(x, ("PABC", "Q10", "S001")) for x in range(0, 900, 30)]
    gap = [[] for _ in range(40)]
    b = [label(x, ("PABC", "Q10", "S002")) for x in range(0, 900, 30)]
    ev = run(tr, a + gap + b)
    trig = kinds(ev, TRIGGER)
    assert [t.values[-1] for t in trig] == ["S001", "S002"]


def test_back_to_back_cartons_in_same_frame():
    tr = make()
    frames = []
    for step in range(60):
        x1 = step * 25
        x2 = x1 - 450
        groups = []
        for x, vals in ((x1, ("PA", "S1")), (x2, ("PB", "S2"))):
            if -200 < x < 1000:
                groups += label(x, vals)
        frames.append(groups)
    ev = run(tr, frames)
    assert sorted(v for t in kinds(ev, TRIGGER) for v in t.values if v.startswith("S")) == ["S1", "S2"]


def test_right_to_left_direction():
    tr = make(direction="right_to_left")
    frames = [label(x) for x in range(900, -100, -25)]
    assert len(kinds(run(tr, frames), TRIGGER)) == 1


def test_label_first_seen_past_line_is_late_not_triggered():
    tr = make()
    frames = [label(x) for x in range(700, 900, 25)]  # centre starts at 0.8, line 0.5
    ev = run(tr, frames)
    assert not kinds(ev, TRIGGER)
    assert len(kinds(ev, LATE)) == 1


def test_track_lost_and_reacquired_past_line_does_not_retrigger():
    tr = make()
    first = [label(x, ("PA", "S1")) for x in range(0, 500, 25)]
    gone = [[] for _ in range(40)]  # longer than track_timeout
    again = [label(x, ("PA", "S1")) for x in range(750, 900, 25)]
    ev = run(tr, first + gone + again)
    assert len(kinds(ev, TRIGGER)) == 1
    assert len(kinds(ev, LATE)) == 1


def test_unique_prefix_dedupe_blocks_same_serial():
    tr = make(unique_prefixes=["S"], window_s=30)
    a = [label(x, ("PA", "S1")) for x in range(0, 900, 30)]
    gap = [[] for _ in range(40)]
    ev = run(tr, a + gap + a)
    assert len(kinds(ev, TRIGGER)) == 1
    sup = kinds(ev, SUPPRESSED)
    assert len(sup) == 1 and sup[0].reason.startswith("duplicate of S1")


def test_undecoded_label_still_triggers_once():
    tr = make()
    frames = [label(x, values=(), undecoded=3) for x in range(0, 900, 25)]
    ev = run(tr, frames)
    trig = kinds(ev, TRIGGER)
    assert len(trig) == 1 and trig[0].values == [] and trig[0].n_undecoded == 3


def test_min_frames_blocks_single_frame_flash():
    tr = make()
    ev = run(tr, [label(480)] + [[] for _ in range(30)])
    assert not kinds(ev, TRIGGER)


def test_manual_press_credits_label_and_prevents_auto_capture():
    tr = make()
    t = 0.0
    events = []
    for x in range(0, 300, 25):
        events += tr.update(label(x), t)
        t += 1 / 30
    manual = tr.manual_press(t)
    assert manual.track_id is not None
    for x in range(300, 900, 25):
        events += tr.update(label(x), t)
        t += 1 / 30
    assert not kinds(events, TRIGGER)


def test_manual_press_without_label():
    tr = make()
    ev = tr.manual_press(1.0)
    assert ev.track_id is None


def test_grouping_separates_distant_labels():
    dets = [
        Detection("A", "Code128", (0, 0, 200, 40)),
        Detection("B", "Code128", (0, 60, 200, 100)),   # 20 px below A: same label
        Detection("C", "Code128", (600, 0, 800, 40)),   # far away: other label
    ]
    groups = group_detections(dets, 1.5)
    assert sorted(sorted(g.values) for g in groups) == [["A", "B"], ["C"]]
    assert isinstance(groups[0], LabelGroup)


# --- regressions found with blurred synthetic video ------------------------------------------

def _det(text, x, row, w=200):
    y = 250 + row * 50
    return Detection(text, "Code128" if text else "undecoded", (x, y, x + w, y + 40), via="direct" if text else "")


def test_label_split_by_missed_middle_barcodes_is_one_label():
    tr = make()
    frames = []
    for i, x in enumerate(range(0, 900, 25)):
        if i % 2:  # middle barcodes missed: top and bottom are 3 rows apart -> two groups
            dets = [_det("PABC", x, 0), _det("S1", x, 3)]
        else:
            dets = [_det("PABC", x, 0), _det("Q10", x, 1), _det("1TLOT", x, 2), _det("S1", x, 3)]
        groups = group_detections(dets, 1.5)
        frames.append(groups)
    ev = run(tr, frames)
    assert len(kinds(ev, TRIGGER)) == 1
    assert len([e for e in ev if e.kind == CLOSED]) == 1


def test_shared_part_number_never_bridges_two_cartons():
    """Carton A has passed the line; a fragment of carton B carrying the same part number must
    not be matched to a fragment of carton A far ahead (that caused a double capture)."""
    tr = make()
    t = 0.0
    events = []
    for x in range(0, 700, 25):  # carton A crosses and triggers
        events += tr.update(group_detections([_det("PABC", x, 0), _det("S1", x, 1)], 1.5), t)
        t += 1 / 30
    # carton B enters; only its part-number barcode is read
    events += tr.update(group_detections([_det("PABC", 100, 0), _det("S1", 700, 1)], 1.5), t)
    t += 1 / 30
    # next frame: carton A's label splits into two fragments (middle barcodes missed), 600 px
    # ahead of B's fragment; one of A's fragments carries the shared part number
    events += tr.update(group_detections([_det("PABC", 725, 0), _det("S1", 725, 3),
                                          _det(None, 125, 1)], 1.5), t)
    assert len(kinds(events, TRIGGER)) == 1


def test_stalled_track_does_not_jump_back_onto_next_carton():
    tr = make()
    t = 0.0
    events = []
    for x in range(0, 300, 25):  # a duplicate track that stalls at x=275 with carton 2 values
        events += tr.update(group_detections([_det("S2", x, 0)], 1.5), t)
        t += 1 / 30
    t += 0.3  # within track_timeout
    events += tr.update(group_detections([_det("S3", 0, 0)], 1.5), t)  # next carton enters
    stalled = next(tr_ for tr_ in tr.tracks if "S2" in tr_.values)
    assert "S3" not in stalled.values


def test_overlapping_duplicate_tracks_merge_and_keep_captured_id():
    tr = make()
    a = Detection("PABC", "Code128", (480, 250, 680, 290))
    tr.update(group_detections([a], 1.5), 0.0)
    tr.update(group_detections([Detection("PABC", "Code128", (505, 250, 705, 290))], 1.5), 0.033)
    assert len(tr.tracks) == 1 and tr.tracks[0].state == "triggered"
    captured = tr.tracks[0].id
    # a second track appears on the same label (overlapping box), then they overlap again
    tr.tracks.append(type(tr.tracks[0])(99, (530, 300, 730, 340), (630, 320), 0.6, 0.6, 0.06, 0.06,
                                         values={"S1"}))
    tr.update(group_detections([Detection("PABC", "Code128", (530, 250, 730, 340))], 1.5), 0.066)
    assert [t_.id for t_ in tr.tracks] == [captured]
    assert tr.tracks[0].values == {"PABC", "S1"}
