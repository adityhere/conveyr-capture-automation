"""End-to-end on synthetic conveyor video: real barcode decoding, grouping and tracking."""

import json

import pytest

from conveyor_capture.app import App
from conveyor_capture.config import load_config
from conveyor_capture.pipeline import Pipeline
from conveyor_capture.simulate import DEMO_CARTONS, SyntheticSource, conveyor_frames
from conveyor_capture.tracker import TRIGGER
from conveyor_capture.triggers import LogOnlyTrigger


def cfg_for(tmp_path, **over):
    base = {"calibration_file": None, "logging": {"dir": str(tmp_path), "snapshots": False},
            "ui": {"preview": False}}
    base.update(over)
    return load_config(None, base)


def triggers(cfg, **frame_kwargs):
    p = Pipeline(cfg)
    out = []
    for frame, t in conveyor_frames(DEMO_CARTONS, **frame_kwargs):
        out += [e for e in p.process(frame, t).events if e.kind == TRIGGER]
    return out


def test_one_capture_per_carton_and_all_barcodes_decoded(tmp_path):
    trig = triggers(cfg_for(tmp_path))
    assert len(trig) == 3
    assert [t.values for t in trig] == [sorted(c) for c in DEMO_CARTONS]


@pytest.mark.parametrize("blur", [5, 9])
def test_motion_blur_still_one_capture_per_carton(tmp_path, blur):
    trig = triggers(cfg_for(tmp_path), blur_px=blur)
    assert len(trig) == 3


def test_blur_without_undecoded_fallback_misses(tmp_path):
    cfg = cfg_for(tmp_path, detection={"detect_undecoded": False})
    assert len(triggers(cfg, blur_px=9)) < 3


def test_zone_limits_detection(tmp_path):
    # A zone that excludes the belt band where labels travel: nothing triggers.
    cfg = cfg_for(tmp_path, zone={"rect": [0, 0, 1280, 120]})
    assert triggers(cfg) == []


def test_app_fires_and_logs(tmp_path):
    cfg = cfg_for(tmp_path, mode="auto")
    trig = LogOnlyTrigger()
    summary = App(cfg, source=SyntheticSource(DEMO_CARTONS), trigger=trig).run()
    assert trig.count == 3
    assert summary["fired"] == 3 and summary["failed"] == 0
    lines = [json.loads(line) for f in tmp_path.glob("events-*.jsonl") for line in f.read_text().splitlines()]
    kinds = [r["kind"] for r in lines]
    assert kinds[0] == "start" and kinds[-1] == "stop"
    assert kinds.count("trigger") == 3 and kinds.count("fire_result") == 3
    trig_rec = next(r for r in lines if r["kind"] == "trigger")
    assert trig_rec["fields"]["part"] == "74HC595D"
    assert trig_rec["fields"]["serial"] == "000184421"
    assert trig_rec["action"] == "fire"
    fire = next(r for r in lines if r["kind"] == "fire_result")
    assert fire["fired"] is True and "latency_ms" in fire


def test_app_shadow_mode_never_fires(tmp_path):
    cfg = cfg_for(tmp_path, mode="shadow")
    trig = LogOnlyTrigger()
    summary = App(cfg, source=SyntheticSource(DEMO_CARTONS), trigger=trig).run()
    assert trig.count == 0
    assert summary["triggered"] == 3


def test_snapshots_written(tmp_path):
    cfg = cfg_for(tmp_path, mode="shadow", logging={"dir": str(tmp_path), "snapshots": True})
    App(cfg, source=SyntheticSource(DEMO_CARTONS[:1]), trigger=LogOnlyTrigger()).run()
    assert len(list(tmp_path.glob("snapshots/*/*.jpg"))) == 1


def test_manual_press_in_shadow_is_logged_not_credited(tmp_path):
    cfg = cfg_for(tmp_path, mode="shadow")
    app = App(cfg, source=SyntheticSource(DEMO_CARTONS[:1]), trigger=LogOnlyTrigger())
    app._manual_q.put(0.0)
    summary = app.run()
    assert summary["manual"] == 1
    assert summary["triggered"] == 1  # the program's own decision is still recorded
