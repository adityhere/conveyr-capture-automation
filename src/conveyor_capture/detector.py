"""Find 1D barcodes in a frame: decode with zxing-cpp, optionally locate undecodable ones with OpenCV."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional, Sequence

import cv2
import numpy as np
import zxingcpp

from conveyor_capture.config import DetectionConfig

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Detection:
    """One barcode. Box is (x0, y0, x1, y1) in full-frame pixels. text is None if not decoded."""

    text: Optional[str]
    format: str
    box: tuple

    @property
    def center(self) -> tuple:
        x0, y0, x1, y1 = self.box
        return ((x0 + x1) / 2.0, (y0 + y1) / 2.0)

    @property
    def short_side(self) -> float:
        x0, y0, x1, y1 = self.box
        return max(1.0, min(x1 - x0, y1 - y0))


def _box_from_points(points: Sequence[tuple], scale: float, ox: float, oy: float) -> tuple:
    xs = [float(p[0]) for p in points]
    ys = [float(p[1]) for p in points]
    return (min(xs) / scale + ox, min(ys) / scale + oy, max(xs) / scale + ox, max(ys) / scale + oy)


def overlap_ratio(a: tuple, b: tuple) -> float:
    """Intersection area over the smaller box's area."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    if inter == 0:
        return 0.0
    area = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return inter / area if area > 0 else 0.0


def clamp_rect(rect: Optional[Sequence[int]], shape: tuple) -> tuple:
    """Clamp [x, y, w, h] to the frame; None means the whole frame."""
    h, w = shape[:2]
    if rect is None:
        return (0, 0, w, h)
    x, y, rw, rh = (int(v) for v in rect)
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(w, x + rw), min(h, y + rh)
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"Zone {list(rect)} lies outside the {w}x{h} frame; recalibrate")
    return (x0, y0, x1 - x0, y1 - y0)


class BarcodeDetector:
    def __init__(self, cfg: DetectionConfig):
        self.cfg = cfg
        try:
            self.formats = zxingcpp.barcode_formats_from_str(",".join(cfg.formats))
        except Exception as exc:  # zxing raises its own error type
            raise ValueError(f"Unknown barcode format in {cfg.formats}: {exc}") from exc
        self.cv_detector = None
        if cfg.detect_undecoded:
            if hasattr(cv2, "barcode"):
                self.cv_detector = cv2.barcode.BarcodeDetector()
            else:
                log.warning("This OpenCV build has no barcode detector; undecoded barcodes are ignored")

    def detect(self, frame: np.ndarray, zone_rect: Optional[Sequence[int]] = None) -> list[Detection]:
        x, y, w, h = clamp_rect(zone_rect, frame.shape)
        crop = frame[y:y + h, x:x + w]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        scale = self.cfg.scale
        if scale != 1.0:
            gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        gray = np.ascontiguousarray(gray)

        results = zxingcpp.read_barcodes(
            gray,
            formats=self.formats,
            try_rotate=self.cfg.try_rotate,
            try_downscale=self.cfg.try_downscale,
        )
        found: list[Detection] = []
        seen: set = set()
        for r in results:
            if not r.valid or not r.text:
                continue
            pos = r.position
            pts = [(p.x, p.y) for p in (pos.top_left, pos.top_right, pos.bottom_right, pos.bottom_left)]
            box = _box_from_points(pts, scale, x, y)
            key = (r.text, round(box[0] / 8), round(box[1] / 8))
            if key in seen:
                continue
            seen.add(key)
            found.append(Detection(r.text, str(r.format), box))

        if self.cv_detector is not None:
            try:
                ok, quads = self.cv_detector.detect(gray)
            except cv2.error as exc:
                log.debug("OpenCV barcode detect failed: %s", exc)
                ok, quads = False, None
            if ok and quads is not None:
                for quad in quads:
                    box = _box_from_points([tuple(p) for p in quad], scale, x, y)
                    if (box[2] - box[0]) < 4 or (box[3] - box[1]) < 4:
                        continue
                    if any(overlap_ratio(box, d.box) > 0.3 for d in found):
                        continue
                    found.append(Detection(None, "undecoded", box))
        return found
