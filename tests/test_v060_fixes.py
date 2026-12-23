"""Tilted labels, retry after a failed click, duplicate memory, misreads while observing,
readable config errors and photo cleanup."""

from datetime import date

import cv2
import numpy as np
import pytest

from conveyor_capture.app import App
from conveyor_capture.cli import main
from conveyor_capture.config import (ConfigError, DedupeConfig, DetectionConfig, ReadableConfig,
                                     TriggerConfig, ZoneConfig, load_config)
from conveyor_capture.detector import BarcodeDetector, Detection
from conveyor_capture.eventlog import delete_old_photos
from conveyor_capture.grouping import group_detections
from conveyor_capture.simulate import SyntheticSource, make_label, station_frames
from conveyor_capture.tracker import SUPPRESSED, TRIGGER, Tracker
from conveyor_capture.triggers import NotPressed, Trigger, UiaTrigger

LABEL = ["PCC0402KRX7R7BB104", "Q10000", "1TLOT5521", "S77120034"]
FPS = 15


def tilted(angle, size=(620, 1000)):
    label = cv2.copyMakeBorder(make_label(LABEL), 60, 60, 60, 60, cv2.BORDER_CONSTANT, value=235)
    h, w = label.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
    m[0, 2] += size[1] / 2 - w / 2
    m[1, 2] += size[0] / 2 - h / 2
    img = cv2.warpAffine(label, m, (size[1], size[0]), flags=cv2.INTER_LINEAR, borderValue=235)
    noise = np.random.default_rng(0).normal(0, 3, img.shape)
    return cv2.cvtColor(np.clip(img + noise, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


@pytest.mark.parametrize("scale", [1.0, 2.0])
@pytest.mark.parametrize("angle", [0, 10, 20, 45, 70, 90, 180, 183, 200, 315])
def test_label_is_read_at_any_angle(angle, scale):
    # 183 degrees at scale 2: zxing reported one barcode twice, once with a wrong value
    dets = BarcodeDetector(DetectionConfig(scale=scale)).detect(tilted(angle))
    assert sorted(d.text for d in dets if d.text) == sorted(LABEL)
    assert not [d for d in dets if d.text is None]
    assert len(group_detections(dets, 1.5)) == 1


def test_unread_barcode_between_tilted_neighbours_is_reported():
    """At 10 degrees one barcode was neither read nor shown red, so the label looked complete."""
    dets = BarcodeDetector(DetectionConfig(straighten=False)).detect(tilted(10))
    assert len(dets) == len(LABEL)


def label(values, x=400):
    return group_detections([Detection(v, "Code128", (x, 200 + 50 * i, x + 220, 240 + 50 * i))
                             for i, v in enumerate(values)], 1.5)


def make(**readable):
    readable = {"min_barcodes": 1, "stable_frames": 1, "force_capture": False, **readable}
    return Tracker(ZoneConfig(trigger_mode="readable"), DetectionConfig(min_frames=1), DedupeConfig(),
                   (0, 0, 1000, 600), ReadableConfig(**readable))


def feed(tr, frames, t=0.0, sharp=100.0):
    events = []
    for groups in frames:
        events += tr.update(groups, t, sharpness_fn=lambda box: sharp)
        t += 1 / FPS
    return events, t


def kinds(events, kind):
    return [e for e in events if e.kind == kind]


def test_reel_left_in_view_is_never_captured_twice():
    tr = make()
    ev, _ = feed(tr, [label(LABEL)] * 20 * FPS + [[]] * 2 * FPS + [label(LABEL)] * 10 * FPS)
    assert len(kinds(ev, TRIGGER)) == 1 and len(kinds(ev, SUPPRESSED)) == 1


def test_same_reel_again_much_later_is_captured():
    tr = make()
    ev, _ = feed(tr, [label(LABEL)] * 6 * FPS + [[]] * 12 * FPS + [label(LABEL)] * 6 * FPS)
    assert len(kinds(ev, TRIGGER)) == 2


def test_misread_while_observing_does_not_block_the_capture():
    tr = make()
    ev, _ = feed(tr, [label(LABEL)] * 20 + [label([*LABEL, "7"])] + [label(LABEL)] * 5 * FPS)
    trig = kinds(ev, TRIGGER)
    assert len(trig) == 1 and trig[0].values == sorted(LABEL)


def test_one_freak_sharp_frame_does_not_block_the_capture():
    tr = make()
    ev, t = feed(tr, [label(LABEL)] * 20)
    more, t = feed(tr, [label(LABEL)], t, sharp=300.0)
    rest, _ = feed(tr, [label(LABEL)] * 5 * FPS, t)
    assert len(kinds(ev + more + rest, TRIGGER)) == 1


def test_failed_click_is_retried_with_growing_pauses():
    tr = make(observe_s=0, cooldown_s=3.0)
    ev, t = feed(tr, [label(LABEL)] * 3)
    first = kinds(ev, TRIGGER)
    assert len(first) == 1 and tr.click_failed(first[0].track_id, t)
    ev, t = feed(tr, [label(LABEL)] * (FPS - 3), t)
    assert not kinds(ev, TRIGGER)                       # not before 1 s
    ev, t = feed(tr, [label(LABEL)] * 6, t)
    assert len(kinds(ev, TRIGGER)) == 1                 # retried; no 3 s cooldown for a failed click
    tr.click_failed(first[0].track_id, t)
    assert tr.tracks[0].retry_at == pytest.approx(t + 2.0)


def test_label_gone_before_failed_click_is_captured_when_shown_again():
    tr = make(observe_s=0)
    ev, t = feed(tr, [label(LABEL)] * 3 + [[]] * 2 * FPS)
    assert not tr.click_failed(kinds(ev, TRIGGER)[0].track_id, t)
    ev, _ = feed(tr, [label(LABEL)] * 3, t)
    assert len(kinds(ev, TRIGGER)) == 1


class FailsFirst(Trigger):
    def __init__(self, error):
        self.error, self.calls = error, 0

    def fire(self):
        self.calls += 1
        if self.calls == 1:
            raise self.error


@pytest.mark.parametrize("error,calls", [(NotPressed("button not found"), 2), (OSError("unknown"), 1)])
def test_app_retries_only_when_certainly_not_pressed(tmp_path, error, calls):
    import time

    cfg = load_config(None, {"calibration_file": None, "mode": "auto", "zone": {"trigger_mode": "readable"},
                             "readable": {"min_barcodes": 4, "observe_s": 0, "force_capture": False}, "ui": {"preview": False},
                             "logging": {"dir": str(tmp_path), "snapshots": False}})

    def paced():
        for item in station_frames([LABEL], still_frames=90):
            time.sleep(0.005)  # let the click thread answer between frames
            yield item

    trigger = FailsFirst(error)
    summary = App(cfg, source=SyntheticSource(frames=paced()), trigger=trigger).run()
    assert trigger.calls == calls and summary["fired"] == calls - 1 and summary["failed"] == 1


class FakeButton:
    def __init__(self, error=None, visible=True):
        self.error, self.visible, self.presses = error, visible, 0

    def is_visible(self):
        return self.visible

    def is_enabled(self):
        return True

    def invoke(self):
        self.presses += 1
        if self.error:
            raise self.error


def uia(button, monkeypatch):
    monkeypatch.setattr("conveyor_capture.winutil.require_windows", lambda feature: None)
    trigger = UiaTrigger(TriggerConfig(method="uia", window_title_re="x", button_title="Scan sticker"))
    monkeypatch.setattr(trigger, "_find_button", lambda: button)
    return trigger


def test_uia_presses_at_most_once(monkeypatch):
    button = FakeButton(error=OSError("timeout after the page reacted"))
    with pytest.raises(OSError):
        uia(button, monkeypatch).fire()
    assert button.presses == 1
    hidden = FakeButton(visible=False)
    with pytest.raises(NotPressed):
        uia(hidden, monkeypatch).fire()
    assert hidden.presses == 0


def test_config_typing_mistake_gives_a_short_message(tmp_path, capsys):
    bad = tmp_path / "config.yaml"
    bad.write_text("mode: shadow source: type: screen")  # line breaks lost when pasting
    with pytest.raises(ConfigError, match="typing mistake at line 1"):
        load_config(bad)
    assert main(["--config", str(bad), "test-trigger"]) == 2
    err = capsys.readouterr().err
    assert "typing mistake" in err and "Traceback" not in err
    bad.write_text('readable: {min_barcodes: "two"}')
    with pytest.raises(ConfigError, match="wrong kind of value"):
        load_config(bad)


def test_only_old_photo_folders_are_deleted(tmp_path):
    for name in ("snapshots/2026-01-01", "best/2026-01-01", "snapshots/2026-12-20", "snapshots/keep-me"):
        (tmp_path / name).mkdir(parents=True)
        (tmp_path / name / "a.jpg").write_bytes(b"x")
    (tmp_path / "events-2026-01-01.jsonl").write_text("{}")
    assert delete_old_photos(tmp_path, 0, date(2026, 12, 22)) == 0
    assert delete_old_photos(tmp_path, 30, date(2026, 12, 22)) == 2
    left = sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.glob("*/*"))
    assert left == ["snapshots/2026-12-20", "snapshots/keep-me"]
    assert (tmp_path / "events-2026-01-01.jsonl").exists()
