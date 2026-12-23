"""force_capture: every label is captured observe_s after it is first seen, whatever its quality."""

import numpy as np
import pytest

from conveyor_capture.app import App
from conveyor_capture.config import (DedupeConfig, DetectionConfig, ReadableConfig, TriggerConfig,
                                     ZoneConfig, load_config)
from conveyor_capture.detector import Detection
from conveyor_capture.grouping import group_detections
from conveyor_capture.simulate import SyntheticSource, station_frames
from conveyor_capture.tracker import TRIGGER, Tracker
from conveyor_capture.triggers import LogOnlyTrigger, NotPressed, TriggerWorker, UiaTrigger

A = ["P74HC595D", "Q2500", "1TLOT2291", "S000184421"]
B = ["PRC0402FR", "Q10000", "4LTW", "9D2541"]
FPS = 15


def label(read, unread=0, x=400):
    dets = [Detection(v, "Code128", (x, 100 + 50 * i, x + 220, 140 + 50 * i)) for i, v in enumerate(read)]
    dets += [Detection(None, "undecoded", (x, 100 + 50 * i, x + 220, 140 + 50 * i), via="")
             for i in range(len(read), len(read) + unread)]
    return group_detections(dets, 1.5)


def run(*scenes, live=True, **readable):
    """scenes: (groups or a function of the frame number, seconds). Returns [(time, values, reason)]."""
    tr = Tracker(ZoneConfig(trigger_mode="readable"), DetectionConfig(), DedupeConfig(), (0, 0, 1000, 700),
                 ReadableConfig(**readable))
    t, out = 0.0, []
    for scene, seconds in scenes:
        for i in range(round(seconds * FPS)):
            groups = scene(i) if callable(scene) else scene
            out += [(t, e.values, e.reason) for e in tr.update(groups, t, can_trigger=live,
                                                               sharpness_fn=lambda box: 100.0) if e.kind == TRIGGER]
            t += 1 / FPS
    return out


@pytest.mark.parametrize("scene", [
    label([], 3),                                    # detected, no barcode readable
    label(A[:1], 3),                                 # one of four readable
    label(A[:1]),                                    # fewer than min_barcodes
    label([], 2, x=-50),                             # cut off at the edge of the zone
    lambda i: label(A if i % 2 else [], 0 if i % 2 else 4),   # flickering
    lambda i: label(A, x=400 + 8 * (i % 5)),         # never still
    lambda i: label([], 3) if i % 24 < 3 else [],    # seen only now and then (gaps of 1.4 s)
    lambda i: label(A, x=700 - 4 * min(i, 90)),      # pushed against the belt direction
])
def test_captured_after_4_seconds_whatever_the_quality(scene):
    caps = run((scene, 15))
    assert len(caps) == 1                            # and only once while it stays in view
    assert 4.0 <= caps[0][0] <= 5.0 and caps[0][2].startswith("forced after 4 s")


def test_same_label_shown_again_is_captured_again():
    assert len(run((label(A), 6), ([], 2.5), (label(A), 6))) == 2
    assert len(run((label(A), 6), ([], 1), (label(A), 6))) == 1     # a screen flash or a hand: once


def test_second_label_gets_its_own_4_seconds():
    caps = run((label(A), 6), (label(B), 8))         # swapped in the same place
    assert [c[1] for c in caps] == [sorted(A), sorted(B)] and caps[1][0] - 6 >= 4
    assert [c[1] for c in run((label(A), 2), (label(B), 8))] == [sorted(B)]


def test_no_capture_without_live_picture_or_label():
    assert not run((label(A), 10), live=False)
    assert not run(([], 10))


def test_can_be_switched_off():
    assert not run((label([], 3), 10), force_capture=False)


def test_end_to_end_with_default_settings(tmp_path):
    cfg = load_config(None, {"calibration_file": None, "mode": "auto", "zone": {"trigger_mode": "readable"},
                             "readable": {"observe_s": 1, "cooldown_s": 0.5}, "ui": {"preview": False},
                             "logging": {"dir": str(tmp_path), "snapshots": False}})
    trigger = LogOnlyTrigger()
    rng = np.random.default_rng(0)
    frames = ((np.clip(f + rng.normal(0, 25, f.shape), 0, 255).astype(np.uint8), t)      # very noisy
              for f, t in station_frames([A, B], still_frames=60))
    App(cfg, source=SyntheticSource(frames=frames), trigger=trigger).run()
    assert trigger.count == 2


def test_camera_window_closed_while_the_button_is_searched(monkeypatch):
    """The page's own button opens the camera window: it must not be pressed once that is closed."""
    monkeypatch.setattr("conveyor_capture.winutil.require_windows", lambda feature: None)
    trigger = UiaTrigger(TriggerConfig(method="uia", window_title_re="x", button_title="Scan sticker"))
    state = {"closed": False, "pressed": 0}

    class Button:
        def is_visible(self):
            state["closed"] = True                   # closed after the first check
            return True

        def is_enabled(self):
            return True

        def invoke(self):
            state["pressed"] += 1

    monkeypatch.setattr(trigger, "_find_button", Button)
    results = []
    worker = TriggerWorker(trigger, on_result=results.append,
                           guard=lambda ctx: "no live camera picture" if state["closed"] else None)
    worker.submit(0.0, {"track_id": 1})
    worker.close()
    assert state["pressed"] == 0 and results[0]["not_pressed"] and NotPressed
