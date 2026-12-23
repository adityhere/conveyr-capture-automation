"""Every label keeps its own identity: swaps, identical labels, late click results, missed and stuck
labels, the check around the click, and strict barcode types."""

import json

import cv2
import numpy as np
import pytest

from conveyor_capture.app import App
from conveyor_capture.config import (ConfigError, DedupeConfig, DetectionConfig, ReadableConfig,
                                     ZoneConfig, load_config)
from conveyor_capture.detector import BarcodeDetector, Detection
from conveyor_capture.grouping import group_detections
from conveyor_capture.parsing import parse_value
from conveyor_capture.simulate import SyntheticSource, make_label
from conveyor_capture.tracker import MISSED, PHOTO_CHECK, SUPPRESSED, TIMEOUT, TRIGGER, Tracker
from conveyor_capture.triggers import LogOnlyTrigger

A = ["P74HC595D", "Q2500", "1TLOT2291", "S000184421"]
A2 = ["P74HC595D", "Q2500", "1TLOT2291", "S000184422"]   # next reel: only the serial differs
B = ["PRC0402FR", "Q10000", "4LTW", "9D2541"]
FPS = 15


def label(values, x=400, layout=None):
    """layout: all barcodes of the label, so that those read keep their place when others are not."""
    layout = layout or list(values)
    return group_detections([Detection(v, "Code128", (x, 100 + 50 * i, x + 220, 140 + 50 * i))
                             for i, v in enumerate(layout) if v in values], 1.5)


class Station:
    """Feeds frames to a tracker with the default readable settings."""

    def __init__(self, **readable):
        self.tr = Tracker(ZoneConfig(trigger_mode="readable"), DetectionConfig(min_frames=1), DedupeConfig(),
                          (0, 0, 1000, 700), ReadableConfig(**{"min_barcodes": 1, "stable_frames": 1,
                                             "force_capture": False, **readable}))
        self.t, self.events = 0.0, []

    def show(self, values, seconds, sharp=100.0, x=400, live=True, layout=None):
        for _ in range(round(seconds * FPS)):
            self.events += self.tr.update(label(values, x, layout) if values else [], self.t, can_trigger=live,
                                          sharpness_fn=lambda box: sharp)
            self.t += 1 / FPS
        return self

    def of(self, kind):
        return [e for e in self.events if e.kind == kind]

    def captured(self):
        return [e.values for e in self.of(TRIGGER)]


@pytest.mark.parametrize("first,second", [(A, B), (B, A), (A, A2), (A, B[:3]), (B[:3], A)])
def test_swap_during_the_watch_captures_only_the_second_label_cleanly(first, second):
    s = Station().show(first, 2).show(second, 8)
    assert s.captured() == [sorted(second)]
    assert [e.values for e in s.of(MISSED)] == [sorted(first)]    # and says the first was missed


@pytest.mark.parametrize("second", [B, A2])
def test_swap_after_capture_captures_both(second):
    s = Station().show(A, 5).show(second, 8)
    assert s.captured() == [sorted(A), sorted(second)]
    assert s.of(TRIGGER)[0].track_id != s.of(TRIGGER)[1].track_id
    assert not s.of(MISSED)


def test_both_stickers_visible_for_a_moment_are_not_mixed():
    s = Station().show(A, 2).show(A + B, 2 / FPS).show(B, 8)
    assert s.captured() == [sorted(B)]


def test_single_misread_does_not_split_a_label():
    s = Station().show(A, 2).show([*A[:3], "S999"], 1 / FPS).show(A, 4)
    assert s.captured() == [sorted(A)] and not s.of(MISSED)


def test_flickering_barcodes_never_split_or_mix_labels():
    """Each barcode is read in only 70 % of the frames; the label is swapped once."""
    wrong = 0
    for seed in range(40):
        rng = np.random.default_rng(seed)
        s = Station()
        for values in (A, B):
            for _ in range(12 * FPS):
                s.show([v for v in values if rng.random() < 0.7], 1 / FPS, layout=values)
        wrong += s.captured() != [sorted(A), sorted(B)]
    assert wrong == 0


def test_identical_labels_count_after_an_empty_gap():
    same = A[:3]
    s = Station().show(same, 6).show(None, 2.5).show(same, 6).show(None, 2.5).show(same, 6)
    assert len(s.captured()) == 3
    s = Station().show(same, 6).show(None, 1).show(same, 6)          # a hand covered it
    assert len(s.captured()) == 1 and len(s.of(SUPPRESSED)) == 1
    s = Station().show(same, 6).show(None, 4, live=False).show(same, 6)   # camera window closed
    assert len(s.captured()) == 1


def test_stuck_label_alerts_once_and_is_then_captured():
    s = Station(max_wait_s=5).show(A, 4).show(A, 30, sharp=90)
    assert len(s.of(TIMEOUT)) == 1 and "90% sharp" in s.of(TIMEOUT)[0].reason
    assert s.captured() == [sorted(A)]


def test_label_taken_away_too_early_is_reported():
    s = Station().show(A, 2).show(None, 4)
    assert not s.captured() and [e.values for e in s.of(MISSED)] == [sorted(A)]
    s = Station().show(A, 2).show(None, 1).show(A, 6)                # only covered for a moment
    assert s.captured() == [sorted(A)] and not s.of(MISSED)


def test_late_click_failure_never_touches_the_next_label():
    s = Station(observe_s=0, cooldown_s=0).show(A, 1).show(B, 1)
    first, second = (e.track_id for e in s.of(TRIGGER))
    assert not s.tr.click_failed(first, s.t)
    s.show(B, 6)
    assert s.captured() == [sorted(A), sorted(B)]                    # B not captured again
    assert [e.values for e in s.of(MISSED)] == [sorted(A)]           # A reported as missed
    assert second != first


def test_label_paused_over_is_captured_on_resume():
    s = Station().show(A, 10, live=False)
    assert not s.captured()
    assert s.show(A, 6).captured() == [sorted(A)]


@pytest.mark.parametrize("after,expected", [((400, 100.0), "ok"), ((440, 100.0), "moved"), ((400, 40.0), "sharp")])
def test_picture_is_checked_around_the_click(after, expected):
    s = Station().show(A, 4.2)
    s.tr.click_done(s.of(TRIGGER)[0].track_id, s.t)
    s.show(A, 1, x=after[0], sharp=after[1])
    (check,) = s.of(PHOTO_CHECK)
    assert expected in check.reason and check.reason.startswith("ok" if expected == "ok" else "check photo")


def test_code39_is_not_read_as_a_pharmacy_code():
    values = ["Q10000", "S7712"]
    img = cv2.cvtColor(cv2.copyMakeBorder(make_label(values, fmt="Code39"), 40, 40, 40, 40,
                                          cv2.BORDER_CONSTANT, value=235), cv2.COLOR_GRAY2BGR)
    for formats in (["Code128", "Code39"], ["AllLinear", "DataMatrix", "QRCode"]):
        assert {d.text for d in BarcodeDetector(DetectionConfig(formats=formats)).detect(img)} == set(values)


def test_value_rules_turn_wrong_formats_red():
    img = cv2.cvtColor(cv2.copyMakeBorder(make_label(["Q10O00", "P123"]), 40, 40, 40, 40,
                                          cv2.BORDER_CONSTANT, value=235), cv2.COLOR_GRAY2BGR)
    dets = BarcodeDetector(DetectionConfig(value_rules={"Q": "Q[0-9]+"})).detect(img)
    assert {d.text for d in dets} == {None, "P123"}
    with pytest.raises(ConfigError, match="not a valid pattern"):
        load_config(None, {"calibration_file": None, "detection": {"value_rules": {"Q": "["}}})
    assert parse_value("QUALITY", {"Q": "quantity"}) is None


def test_each_image_matches_its_own_barcodes(tmp_path):
    """Two stickers swapped in place, end to end on real pixels: two images, each with its own data."""
    import zxingcpp

    rng = np.random.default_rng(0)

    def frames():
        for i in range(260):
            lab = make_label(A if i < 130 else B)
            img = np.full((560, 900), 70, np.uint8)
            img[100:100 + lab.shape[0], 250:250 + lab.shape[1]] = lab
            img = (img + rng.normal(0, 2, img.shape)).clip(0, 255).astype(np.uint8)
            yield cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), i / 30

    cfg = load_config(None, {
        "calibration_file": None, "mode": "auto", "zone": {"trigger_mode": "readable"},
        "readable": {"min_barcodes": 3, "observe_s": 1, "force_capture": False}, "ui": {"preview": False},
        "logging": {"dir": str(tmp_path), "snapshots": False},
        "best_image": {"output_dir": str(tmp_path / "ocr"), "sidecar_json": True}})
    summary = App(cfg, source=SyntheticSource(frames=frames()), trigger=LogOnlyTrigger()).run()
    assert summary["fired"] == 2
    assert summary["missed"] == summary["timeout"] == summary["photo_warnings"] == 0   # no false alarms
    pairs = [(sorted(r.text for r in zxingcpp.read_barcodes(cv2.imread(str(f)))),
              sorted(json.loads((f.parent / (f.name + ".json")).read_text())["values"]))
             for f in (tmp_path / "ocr").glob("*.jpg")]
    assert sorted(pairs) == sorted([(sorted(A), sorted(A)), (sorted(B), sorted(B))])
