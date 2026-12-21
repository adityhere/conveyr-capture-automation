"""Find 1D barcodes in a frame: decode with zxing-cpp, optionally locate undecodable ones with OpenCV."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Optional, Sequence

import cv2
import numpy as np
import zxingcpp

from conveyor_capture.config import DeblurConfig, DetectionConfig
from conveyor_capture.deblur import Deblurrer, expand_box

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Detection:
    """One barcode. Box is (x0, y0, x1, y1) in full-frame pixels. text is None if not decoded."""

    text: Optional[str]
    format: str
    box: tuple
    # How it was read: "direct", "sharpen", "deblur:<length>", or "" when not decoded.
    via: str = "direct"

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
    def __init__(self, cfg: DetectionConfig, deblur: Optional[DeblurConfig] = None,
                 direction: str = "left_to_right"):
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
        self.deblurrer = None
        if deblur is not None and deblur.enabled:
            if self.cv_detector is None:
                log.warning("deblur needs detection.detect_undecoded: true; deblurring is off")
            else:
                self.deblurrer = Deblurrer(deblur, direction, self.formats, cfg.try_rotate)
        self._deblur_cfg = deblur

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
            try_invert=self.cfg.try_invert,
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
                    found.append(Detection(None, "undecoded", box, via=""))
        if self.deblurrer is not None and any(d.text is None for d in found):
            found = self._rescue(found, gray, scale, x, y)
        return found

    def _rescue(self, found: list, gray: np.ndarray, scale: float, ox: int, oy: int) -> list:
        """Second attempt on undecoded barcodes: sharpen, then motion deblur."""
        cfg = self._deblur_cfg
        deadline = time.perf_counter() + cfg.time_budget_ms / 1000.0
        known = {d.text for d in found if d.text}
        out = [d for d in found if d.text]
        tried = 0
        for d in found:
            if d.text is not None:
                continue
            if tried >= cfg.max_regions or time.perf_counter() > deadline:
                out.append(d)
                continue
            tried += 1
            # Patch in the scaled zone image, with room for the quiet zone and the smear.
            bx0, by0, bx1, by1 = ((d.box[0] - ox) * scale, (d.box[1] - oy) * scale,
                                  (d.box[2] - ox) * scale, (d.box[3] - oy) * scale)
            bw, bh = bx1 - bx0, by1 - by0
            if bx0 <= 2 or by0 <= 2 or bx1 >= gray.shape[1] - 2 or by1 >= gray.shape[0] - 2:
                out.append(d)  # cut off by the zone edge: cannot decode, do not spend time on it
                continue
            smear = 2 * (self.deblurrer.estimated_length or cfg.max_length // 2)
            px0, py0, px1, py1 = expand_box((bx0, by0, bx1, by1), 0.15 * max(bw, bh) + smear,
                                            0.3 * min(bw, bh) + 4, (gray.shape[1], gray.shape[0]))
            if px1 - px0 < 8 or py1 - py0 < 8:
                out.append(d)
                continue
            patch = np.ascontiguousarray(gray[py0:py1, px0:px1])
            results, via = self.deblurrer.try_decode(patch, deadline)
            new = []
            for r in results:
                if r.text in known:
                    continue
                pos = r.position
                pts = [(p.x + px0, p.y + py0) for p in (pos.top_left, pos.top_right,
                                                        pos.bottom_right, pos.bottom_left)]
                known.add(r.text)
                new.append(Detection(r.text, str(r.format), _box_from_points(pts, scale, ox, oy), via=via))
            if results:
                out.extend(new)  # decoded now (or a duplicate of a value read elsewhere)
            else:
                out.append(d)
        return out
