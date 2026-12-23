"""readable trigger mode: capture when every barcode on the label is read (labels placed under
the camera, e.g. a reel on a scan station), screen-crop speed-up, and button selection."""

import pytest

from conveyor_capture.app import App
from conveyor_capture.config import (ConfigError, DedupeConfig, DetectionConfig, ReadableConfig,
                                     ZoneConfig, apply_screen_crop, load_config)
from conveyor_capture.detector import Detection
from conveyor_capture.grouping import group_detections
from conveyor_capture.pipeline import Pipeline
from conveyor_capture.simulate import SyntheticSource, station_frames
from conveyor_capture.tracker import SUPPRESSED, TRIGGER, Tracker
from conveyor_capture.triggers import LogOnlyTrigger, select_button

ZONE = (0, 0, 1000, 600)
LABEL_A = ["PCC0402KRX7R7BB104", "Q10000", "1TLOT5521", "S77120034"]
LABEL_B = ["PCC0402KRX7R7BB104", "Q10000", "1TLOT5521", "S77120035"]  # same part, next reel


def make(**readable):
    # Most tests check other rules and capture at once; the observe tests set observe_s.
    readable.setdefault("observe_s", 0)
    readable.setdefault("force_capture", False)
    return Tracker(ZoneConfig(trigger_mode="readable"), DetectionConfig(), DedupeConfig(),
                   ZONE, ReadableConfig(**readable))


def label(x, values, unread=0, y=200):
    dets = [Detection(v, "Code128", (x, y + 50 * i, x + 220, y + 50 * i + 40)) for i, v in enumerate(values)]
    dets += [Detection(None, "undecoded", (x, y + 50 * (len(values) + j), x + 220,
                                           y + 50 * (len(values) + j) + 40), via="") for j in range(unread)]
    return group_detections(dets, 1.5)


def feed(tr, frames, t0=0.0, dt=1 / 30):
    events, t = [], t0
    for groups in frames:
        events += tr.update(groups, t)
        t += dt
    return events, t


def kinds(events, kind):
    return [e for e in events if e.kind == kind]


def test_captures_once_when_all_barcodes_read_and_steady():
    tr = make(min_barcodes=4, stable_frames=3)
    placing = [label(400, LABEL_A[:2], unread=2)] * 5          # some barcodes still red
    steady = [label(400, LABEL_A)] * 60                         # all green, label stays
    ev, _ = feed(tr, placing + steady)
    trig = kinds(ev, TRIGGER)
    assert len(trig) == 1
    assert trig[0].values == sorted(LABEL_A)
    assert "all barcodes read" in trig[0].reason


def test_one_red_barcode_blocks_capture():
    tr = make(min_barcodes=3)
    ev, _ = feed(tr, [label(400, LABEL_A[:3], unread=1)] * 40)
    assert not kinds(ev, TRIGGER)


def test_too_few_barcodes_blocks_capture():
    tr = make(min_barcodes=4)
    ev, _ = feed(tr, [label(400, LABEL_A[:3])] * 40)
    assert not kinds(ev, TRIGGER)


def test_label_cut_off_by_zone_edge_is_not_captured():
    tr = make(min_barcodes=2)
    ev, _ = feed(tr, [label(850, LABEL_A[:2])] * 40)  # 850 + 220 > zone width 1000
    assert not kinds(ev, TRIGGER)


def test_stable_frames_must_be_consecutive():
    tr = make(min_barcodes=4, stable_frames=3)
    flicker = []
    for _ in range(10):
        flicker += [label(400, LABEL_A)] * 2 + [label(400, LABEL_A[:3], unread=1)]
    ev, _ = feed(tr, flicker)
    assert not kinds(ev, TRIGGER)


def test_next_reel_with_same_part_number_is_captured():
    tr = make(min_barcodes=4)
    gap = [[] for _ in range(40)]
    ev, _ = feed(tr, [label(400, LABEL_A)] * 30 + gap + [label(400, LABEL_B)] * 30)
    assert [t.values[-1] for t in kinds(ev, TRIGGER)] == ["S77120034", "S77120035"]


def test_same_label_shown_again_is_not_captured_twice():
    tr = make(min_barcodes=4)
    gap = [[] for _ in range(40)]  # longer than track_timeout: the label's track ends
    ev, _ = feed(tr, [label(400, LABEL_A)] * 30 + gap + [label(420, LABEL_A)] * 30)
    assert len(kinds(ev, TRIGGER)) == 1
    sup = kinds(ev, SUPPRESSED)
    assert len(sup) == 1 and "same label" in sup[0].reason


def test_required_prefixes():
    tr = make(min_barcodes=2, required_prefixes=["S"])
    ev, _ = feed(tr, [label(400, LABEL_A[:2])] * 30)
    assert not kinds(ev, TRIGGER)
    tr = make(min_barcodes=2, required_prefixes=["S"])
    ev, _ = feed(tr, [label(400, [LABEL_A[0], LABEL_A[3]])] * 30)
    assert len(kinds(ev, TRIGGER)) == 1


def _station_cfg(tmp_path, **over):
    base = {"calibration_file": None, "zone": {"trigger_mode": "readable"},
            "readable": {"min_barcodes": 4, "cooldown_s": 0.5, "observe_s": 0, "force_capture": False},
            "logging": {"dir": str(tmp_path), "snapshots": False},
            "ui": {"preview": False}}
    base.update(over)
    return load_config(None, base)


def test_station_with_real_images_one_capture_per_reel(tmp_path):
    cfg = _station_cfg(tmp_path)
    p = Pipeline(cfg)
    trig = []
    for frame, t in station_frames([LABEL_A, LABEL_B, LABEL_A]):
        trig += [e for e in p.process(frame, t).events if e.kind in (TRIGGER, SUPPRESSED)]
    # reel A, reel B, then reel A again within dedupe.window_s: suppressed as the same label
    assert [(e.kind, e.values[-1] if e.values else None) for e in trig] == [
        (TRIGGER, "S77120034"), (TRIGGER, "S77120035"), (SUPPRESSED, "S77120034")]
    assert all(len(e.values) == 4 for e in trig)


def test_station_app_saves_best_image_per_reel(tmp_path):
    cfg = _station_cfg(tmp_path, mode="auto")
    trigger = LogOnlyTrigger()
    summary = App(cfg, source=SyntheticSource(frames=station_frames([LABEL_A, LABEL_B])), trigger=trigger).run()
    assert trigger.count == 2 and summary["best_images"] == 2


def test_screen_crop_to_zone():
    cfg = load_config(None, {"calibration_file": None, "source": {"type": "screen"},
                             "zone": {"rect": [100, 50, 640, 480]}})
    assert cfg.source.screen.region == [100, 50, 640, 480] and cfg.zone.rect is None
    cfg = load_config(None, {"calibration_file": None, "source": {"type": "screen", "screen": {
        "region": [10, 20, 1000, 800]}}, "zone": {"rect": [100, 50, 640, 480]}})
    assert cfg.source.screen.region == [110, 70, 640, 480]
    # calibration must see the whole capture
    cfg = load_config(None, {"calibration_file": None, "source": {"type": "screen"},
                             "zone": {"rect": [100, 50, 640, 480]}}, screen_crop=False)
    assert cfg.source.screen.region is None and cfg.zone.rect == [100, 50, 640, 480]
    # camera mode is never cropped this way
    cfg = load_config(None, {"calibration_file": None, "zone": {"rect": [100, 50, 640, 480]}})
    assert not apply_screen_crop(cfg) and cfg.zone.rect == [100, 50, 640, 480]


def test_invalid_trigger_mode():
    with pytest.raises(ConfigError):
        load_config(None, {"calibration_file": None, "zone": {"trigger_mode": "sometimes"}})


class FakeButton:
    def __init__(self, text, auto_id=None):
        self.text = text
        self.element_info = type("Info", (), {"automation_id": auto_id})()

    def window_text(self):
        return self.text


def test_select_button():
    page, dialog, other = FakeButton("Scan sticker"), FakeButton("Scan sticker "), FakeButton("Cancel")
    assert select_button([page, other], "Scan sticker", None, None) is page
    with pytest.raises(RuntimeError, match="button_index"):
        select_button([page, other, dialog], "scan sticker", None, None)
    assert select_button([page, other, dialog], "Scan sticker", None, 1) is dialog
    with pytest.raises(RuntimeError, match="not available"):
        select_button([page], "Scan sticker", None, 1)
    with pytest.raises(RuntimeError, match="No button"):
        select_button([other], "Scan sticker", None, None)
    assert select_button([page, FakeButton("x", "btnScan")], None, "btnScan", None).text == "x"


def test_preview_is_placed_outside_the_captured_area(tmp_path, monkeypatch):
    import conveyor_capture.app as app_mod

    moved = []
    monkeypatch.setattr(app_mod.cv2, "moveWindow", lambda name, x, y: moved.append((x, y)))
    cfg = load_config(None, {"calibration_file": None, "logging": {"dir": str(tmp_path)}})
    app = App(cfg, source=SyntheticSource([]), trigger=LogOnlyTrigger())
    app.source.last_region = {"left": 0, "top": 100, "width": 1300, "height": 600}
    app.source.desktop = {"left": 0, "top": 0, "width": 1920, "height": 1080}
    w = app._place_preview((600, 1300, 3))
    (x, y), = moved
    assert x >= 1300 or y >= 700 or y + w * 600 / 1300 <= 100  # clear of the captured area
    assert x + w <= 1920
    app.logger.close()


# --- cooldown after a capture (two stickers on one material) -------------------------------

STICKER_2 = ["1PRC0402FR-0710KL", "Q10000", "4LTW", "9D2541"]  # second sticker, other barcodes


def test_cooldown_waits_then_captures_second_sticker():
    """The operator flips to the second sticker 1 s after the first capture: no click during the
    3 s cooldown, then one click for the second sticker as soon as the cooldown ends."""
    tr = make(min_barcodes=4, stable_frames=1, cooldown_s=3.0)
    first = [label(400, LABEL_A)] * 15                       # captured at once
    second = [label(400, STICKER_2)] * 120                   # shown from t=0.5 s for 4 s
    ev, _ = feed(tr, first + second)
    trig = kinds(ev, TRIGGER)
    assert [t.values for t in trig] == [sorted(LABEL_A), sorted(STICKER_2)]
    assert trig[1].time - trig[0].time >= 3.0
    assert not kinds(ev, SUPPRESSED)


def test_same_sticker_after_flash_is_not_captured_again():
    """After the click the screen flashes (label gone for a moment); the label comes back as a new
    track and now also reads a barcode that was not read at the capture. Still one capture."""
    tr = make(min_barcodes=3, stable_frames=1, cooldown_s=3.0)
    before = [label(400, LABEL_A[:3])] * 5                   # captured with 3 of its 4 barcodes
    after_capture = [label(400, LABEL_A)] * 10               # 4th barcode read after the click
    flash = [[] for _ in range(30)]                          # 1 s: track ends
    back = [label(405, LABEL_A)] * 120                       # same sticker, 4 s
    ev, _ = feed(tr, before + after_capture + flash + back)
    assert len(kinds(ev, TRIGGER)) == 1
    assert len(kinds(ev, SUPPRESSED)) == 1


def test_extra_barcode_read_only_on_the_returning_label_is_still_the_same_label():
    """Captured with 3 barcodes; after a flash the same label returns and now also the square code
    reads. One barcode list contains the other, so it is the same label."""
    tr = make(min_barcodes=3, stable_frames=1, cooldown_s=1.0)
    ev, _ = feed(tr, [label(400, LABEL_A[:3])] * 5 + [[] for _ in range(30)] + [label(400, LABEL_A)] * 90)
    assert len(kinds(ev, TRIGGER)) == 1 and len(kinds(ev, SUPPRESSED)) == 1


def test_next_reel_in_same_spot_without_gap_is_captured():
    tr = make(min_barcodes=4, stable_frames=1, cooldown_s=1.0)
    ev, _ = feed(tr, [label(400, LABEL_A)] * 20 + [label(400, LABEL_B)] * 60)
    assert [t.values[-1] for t in kinds(ev, TRIGGER)] == ["S77120034", "S77120035"]


def test_zero_cooldown_allows_immediate_next_label():
    tr = make(min_barcodes=4, stable_frames=1, cooldown_s=0.0)
    # only the built-in 0.3 s minimum gap (dedupe.min_interval_ms) remains
    ev, _ = feed(tr, [label(400, LABEL_A)] * 5 + [label(400, STICKER_2)] * 15)
    trig = kinds(ev, TRIGGER)
    assert len(trig) == 2 and trig[1].time - trig[0].time < 0.5


# --- observe, then capture when the live frame matches the best one --------------------------

def feed_sharp(tr, frames, dt=1 / 15):
    """frames: (groups, sharpness) pairs; sharpness is what the camera picture shows."""
    events, t = [], 0.0
    for groups, sharp in frames:
        events += [(round(t, 2), e) for e in tr.update(groups, t, sharpness_fn=lambda box, s=sharp: s)]
        t += dt
    return events


def test_observe_then_capture_when_live_frame_matches_best():
    """4 s observe phase: sharpness peaks at 100 (t=2 s). After 4 s the live frame is only 80,
    so no capture; it is captured the moment it is back to >= 95 % of 100."""
    tr = make(min_barcodes=4, stable_frames=1, observe_s=4.0)
    frames = ([(label(400, LABEL_A), 60)] * 30 + [(label(400, LABEL_A), 100)] * 3
              + [(label(400, LABEL_A), 70)] * 30           # observe phase ends at 4.0 s
              + [(label(400, LABEL_A), 80)] * 15           # not good enough
              + [(label(400, LABEL_A), 97)] * 10)          # matches the best -> capture
    ev = feed_sharp(tr, frames)
    trig = [(t, e) for t, e in ev if e.kind == TRIGGER]
    assert len(trig) == 1
    t, e = trig[0]
    assert t >= 5.2 and "97% as sharp" in e.reason and "4 barcodes" in e.reason


def test_observe_never_matches_never_captures():
    tr = make(min_barcodes=4, stable_frames=1, observe_s=2.0)
    frames = [(label(400, LABEL_A), 100)] * 5 + [(label(400, LABEL_A), 50)] * 100
    assert not [e for _, e in feed_sharp(tr, frames) if e.kind == TRIGGER]
    assert tr.tracks[0].phase.startswith("waiting for best")


def test_observe_needs_as_many_green_barcodes_as_best():
    tr = make(min_barcodes=2, stable_frames=1, observe_s=1.0)
    frames = ([(label(400, LABEL_A), 90)] * 15                # best: 4 green
              + [(label(400, LABEL_A[:3]), 99)] * 20          # sharper, but only 3 visible+green
              + [(label(400, LABEL_A), 95)] * 3)              # 4 green again, 95 >= 0.95*90
    trig = [(t, e) for t, e in feed_sharp(tr, frames) if e.kind == TRIGGER]
    assert len(trig) == 1 and trig[0][1].values == sorted(LABEL_A) and trig[0][0] >= 2.3


def test_moving_label_is_not_captured_until_steady():
    tr = make(min_barcodes=4, stable_frames=1, observe_s=1.0)
    frames = ([(label(400, LABEL_A), 100)] * 15
              + [(label(400 + 10 * k, LABEL_A), 100) for k in range(10)]   # sliding: not steady
              + [(label(500, LABEL_A), 100)] * 5)
    trig = [(t, e) for t, e in feed_sharp(tr, frames) if e.kind == TRIGGER]
    assert len(trig) == 1 and trig[0][0] >= 25 / 15


def test_no_live_picture_no_capture():
    tr = make(min_barcodes=4, stable_frames=1)
    ev = []
    for i in range(30):  # e.g. a still image of a scanned sticker shown on the page
        ev += tr.update(label(400, LABEL_A), i / 15, can_trigger=False)
    assert not kinds(ev, TRIGGER) and tr.tracks[0].phase == "no live picture"
    ev = tr.update(label(400, LABEL_A), 2.0, can_trigger=True)
    assert len(kinds(ev, TRIGGER)) == 1


def test_live_check_on_screen_frames(tmp_path):
    import numpy as np

    cfg = load_config(None, {"calibration_file": None, "source": {"type": "screen"},
                             "logging": {"dir": str(tmp_path)}})
    p = Pipeline(cfg)
    still = np.full((200, 400, 3), 120, np.uint8)
    assert [p.process(still.copy(), i / 15).live for i in range(10)] == [False] * 10
    rng = np.random.default_rng(0)
    live = [p.process((still + rng.integers(0, 3, still.shape)).astype(np.uint8), 1 + i / 15).live
            for i in range(5)]
    assert live[1:] == [True] * 4
    later = [p.process(still.copy(), 3 + i).live for i in range(3)]   # frozen for > 1 s
    assert later[-1] is False


def test_button_near_picture():
    from conveyor_capture.triggers import button_near_picture

    picture = {"left": 380, "top": 600, "width": 1460, "height": 570}      # camera picture
    assert button_near_picture((1683, 1220, 1840, 1275), picture)          # button in the window
    # calibrated without the black bars: the button lies under the bar, right of the picture
    assert button_near_picture((1683, 1220, 1840, 1275), {"left": 585, "top": 600, "width": 1075, "height": 570})
    assert not button_near_picture((60, 1220, 160, 1275), {**picture, "left": 900, "width": 940})
    assert not button_near_picture((1683, 1500, 1840, 1550), picture)      # far below


def test_click_cancelled_when_label_gone(tmp_path):
    cfg = load_config(None, {"calibration_file": None, "source": {"type": "screen"},
                             "logging": {"dir": str(tmp_path)}})
    app = App(cfg, source=SyntheticSource([]), trigger=LogOnlyTrigger())
    app.pipeline.tracker = make()
    app._last_frame_t = 10.0
    assert app._click_guard({"track_id": 1}) == "label no longer in view"
    app.pipeline.tracker.update(label(400, LABEL_A), 9.9)
    assert app._click_guard({"track_id": app.pipeline.tracker.tracks[0].id}) is None
    app.pipeline.live = False
    assert app._click_guard({"track_id": app.pipeline.tracker.tracks[0].id}) == "no live camera picture"
    app.logger.close()


def test_station_real_images_observe_then_capture(tmp_path):
    cfg = _station_cfg(tmp_path, readable={"min_barcodes": 4, "cooldown_s": 0.5, "observe_s": 2.0,
                                          "force_capture": False})
    p = Pipeline(cfg)
    trig = []
    for frame, t in station_frames([LABEL_A, LABEL_B], still_frames=150):  # 5 s still each
        trig += [(t, e) for e in p.process(frame, t).events if e.kind == TRIGGER]
    assert [e.values[-1] for _, e in trig] == ["S77120034", "S77120035"]
    assert all("matches best frame" in e.reason for _, e in trig)
