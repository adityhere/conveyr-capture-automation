"""Deblurring, best-frame selection, and delivery of best images to an OCR folder."""

import json
import time

import cv2
import numpy as np
import zxingcpp

from conveyor_capture.app import App
from conveyor_capture.bestframe import BestFrameKeeper, BestImageWriter, Candidate, write_atomic
from conveyor_capture.config import BestImageConfig, DeblurConfig, DetectionConfig, load_config
from conveyor_capture.deblur import Deblurrer, wiener_deblur
from conveyor_capture.detector import BarcodeDetector, Detection
from conveyor_capture.grouping import group_detections
from conveyor_capture.simulate import DEMO_CARTONS, SyntheticSource, make_label
from conveyor_capture.triggers import LogOnlyTrigger

FMT = zxingcpp.barcode_formats_from_str("Code128")
VALUES = ["P74HC595D", "Q2500", "1TLOT2291", "S000184421"]


def motion_blur(img, length):
    k = np.zeros((1, length), np.float32)
    k[:] = 1.0 / length
    out = cv2.filter2D(img.astype(np.float32), -1, k, borderType=cv2.BORDER_REPLICATE)
    rng = np.random.default_rng(0)
    return np.clip(out + rng.normal(0, 2, out.shape), 0, 255).astype(np.uint8)


def decoded(img):
    return {r.text for r in zxingcpp.read_barcodes(img, formats=FMT)}


def blurred_label(length=5):
    lab = cv2.copyMakeBorder(make_label(VALUES, module=2), 30, 30, 40, 40, cv2.BORDER_CONSTANT, value=150)
    return motion_blur(lab, length)


def test_wiener_recovers_motion_blur():
    img = blurred_label(5)
    assert decoded(img) == set()
    # The best noise setting varies per barcode; the program tries several (deblur.noise_levels).
    assert set().union(*(decoded(wiener_deblur(img, 5, k)) for k in (0.003, 0.01, 0.03))) == set(VALUES)


def test_deblurrer_finds_and_remembers_blur_length():
    d = Deblurrer(DeblurConfig(), "left_to_right", FMT)
    img = blurred_label(5)
    res, via = d.try_decode(img, time.perf_counter() + 5.0)
    assert {r.text for r in res} == set(VALUES) and via == "deblur:5"
    assert d.estimated_length == 5
    # The remembered length is tried first: the next blurred label is decoded quickly.
    t0 = time.perf_counter()
    res, via = d.try_decode(blurred_label(5), time.perf_counter() + 5.0)
    assert res and via == "deblur:5"
    assert time.perf_counter() - t0 < 0.5


def test_vertical_belt_deblurs_along_columns():
    img = cv2.rotate(make_label(VALUES[:1], module=2), cv2.ROTATE_90_CLOCKWISE)
    img = cv2.copyMakeBorder(img, 40, 40, 30, 30, cv2.BORDER_CONSTANT, value=150)
    blurred = motion_blur(img.T, 5).T.copy()  # smear along the columns (belt moves vertically)
    d = Deblurrer(DeblurConfig(), "top_to_bottom", FMT)
    res, _ = d.try_decode(blurred, time.perf_counter() + 5.0)
    assert {r.text for r in res} == {VALUES[0]}


def test_detector_rescues_blurred_barcodes_in_a_frame():
    frame = np.full((600, 900), 70, np.uint8)
    lab = make_label(VALUES, module=2)
    frame[100:100 + lab.shape[0], 200:200 + lab.shape[1]] = lab
    frame = cv2.cvtColor(motion_blur(frame, 5), cv2.COLOR_GRAY2BGR)
    plain = BarcodeDetector(DetectionConfig(), DeblurConfig(enabled=False))
    assert not any(d.text for d in plain.detect(frame))
    rescue = BarcodeDetector(DetectionConfig(), DeblurConfig(time_budget_ms=2000))
    dets = rescue.detect(frame)
    assert {d.text for d in dets if d.text} == set(VALUES)
    assert all(d.via.startswith(("deblur", "sharpen")) for d in dets if d.text)


class FakeTracker:
    zone_rect = (0, 0, 1000, 600)

    def axis_pos(self, center):
        return center[0] / 1000.0


def _group(x, n_decoded, n_undecoded=0):
    dets = [Detection(f"V{i}", "Code128", (x, 100 + 50 * i, x + 200, 140 + 50 * i)) for i in range(n_decoded)]
    dets += [Detection(None, "undecoded", (x, 100 + 50 * (n_decoded + j), x + 200, 140 + 50 * (n_decoded + j)), via="")
             for j in range(n_undecoded)]
    return group_detections(dets, 1.5)


def test_best_frame_prefers_fully_visible_and_most_decoded():
    keeper = BestFrameKeeper(BestImageConfig())
    tr = FakeTracker()
    frame = np.zeros((600, 1000, 3), np.uint8)
    for i, (x, nd, nu) in enumerate([(-100, 2, 2), (300, 2, 2), (450, 4, 0), (700, 3, 1), (900, 4, 0)]):
        groups = _group(x, nd, nu)
        frame[:] = i  # mark which frame was kept
        keeper.update(frame, groups, {0: 7}, tr, float(i))
    best = keeper.pop(7)
    # x=900 is cut off by the zone edge; x=450 is fully visible with all 4 decoded.
    assert best.n_decoded == 4 and best.inside and int(best.frame[0, 0, 0]) == 2
    assert keeper.pop(7) is None


def _cfg(tmp_path, **over):
    base = {"calibration_file": None, "logging": {"dir": str(tmp_path / "logs"), "snapshots": False},
            "ui": {"preview": False}}
    base.update(over)
    return load_config(None, base)


def _records(tmp_path):
    return [json.loads(line) for f in (tmp_path / "logs").glob("events-*.jsonl")
            for line in f.read_text().splitlines()]


def test_best_images_saved_for_every_captured_label(tmp_path):
    cfg = _cfg(tmp_path, mode="shadow")
    summary = App(cfg, source=SyntheticSource(DEMO_CARTONS), trigger=LogOnlyTrigger()).run()
    assert summary["best_images"] == 3
    recs = [r for r in _records(tmp_path) if r["kind"] == "best_image"]
    assert len(recs) == 3
    assert sorted(sorted(r["values"]) for r in recs) == sorted(sorted(c) for c in DEMO_CARTONS)
    for r in recs:
        assert r["n_decoded"] == 4 and r["fully_in_view"] is True
        assert (tmp_path / "logs" / r["file"]).exists()
        assert "delivered" not in r  # shadow mode never delivers


def test_auto_mode_delivers_to_ocr_folder_atomically(tmp_path):
    out = tmp_path / "ocr_in"
    cfg = _cfg(tmp_path, mode="auto", best_image={"output_dir": str(out), "sidecar_json": True})
    summary = App(cfg, source=SyntheticSource(DEMO_CARTONS), trigger=LogOnlyTrigger()).run()
    assert summary["delivered"] == 3
    images = sorted(out.glob("*.jpg"))
    assert len(images) == 3
    assert list((out / ".staging").iterdir()) == []  # nothing half-written left behind
    side = json.loads(next(out.glob("*.json")).read_text())
    assert side["line_id"] == "line-1" and len(side["values"]) == 4
    # The delivered image is readable: all four barcodes decode from it.
    img = cv2.imread(str(images[0]), cv2.IMREAD_GRAYSCALE)
    assert len(decoded(img)) == 4


def test_shadow_mode_never_writes_to_ocr_folder(tmp_path):
    out = tmp_path / "ocr_in"
    cfg = _cfg(tmp_path, mode="shadow", best_image={"output_dir": str(out)})
    App(cfg, source=SyntheticSource(DEMO_CARTONS[:1]), trigger=LogOnlyTrigger()).run()
    assert not out.exists() or not list(out.glob("*.jpg"))


def test_deblurred_copy_and_auto_delivery_of_blurred_best_frame(tmp_path):
    frame = cv2.cvtColor(blurred_label(5), cv2.COLOR_GRAY2BGR)
    h, w = frame.shape[:2]
    cand = Candidate(1, 1000.0, frame, (40, 30, w - 40, h - 30), (0, 0, w, h), 0, 4, 10.0, True, 0.5, 0.0, [])
    records = []
    out = tmp_path / "ocr"
    writer = BestImageWriter(BestImageConfig(deliver="auto", format="png"), tmp_path, "line-1",
                             Deblurrer(DeblurConfig(), "left_to_right", FMT), out, records.append)
    rec = writer.process(cand, deliver=True, track_values=[])
    writer.close()
    assert rec["deblurred_decoded"] == 4 and rec["blur_px"] == 5
    assert (tmp_path / rec["deblurred_file"]).exists()
    assert rec["delivered_version"] == "deblurred"
    assert decoded(cv2.imread(rec["delivered"], cv2.IMREAD_GRAYSCALE)) == set(VALUES)


def test_write_atomic(tmp_path):
    p = write_atomic(tmp_path / "out", "a.jpg", b"123")
    assert p.read_bytes() == b"123" and list((tmp_path / "out" / ".staging").iterdir()) == []
