"""Find 1D barcodes in a frame: decode with zxing-cpp, optionally locate undecodable ones with OpenCV."""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, replace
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
    # How it was read: "direct", "straighten", "sharpen", "deblur:<length>", or "" if not decoded.
    via: str = "direct"
    # The four corners of the (possibly tilted) barcode in full-frame pixels, if known.
    quad: Optional[tuple] = None

    @property
    def center(self) -> tuple:
        x0, y0, x1, y1 = self.box
        return ((x0 + x1) / 2.0, (y0 + y1) / 2.0)

    @property
    def short_side(self) -> float:
        if self.quad is not None:
            # True barcode height: the upright box of a tilted barcode is much taller.
            return max(1.0, min(cv2.minAreaRect(np.float32(self.quad))[1]))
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


def quad_overlap(a: tuple, b: tuple) -> float:
    """Like overlap_ratio, for tilted barcodes given by their corners. (The upright boxes of
    neighbouring tilted barcodes overlap although the barcodes do not.)"""
    pa, pb = cv2.convexHull(np.float32(a)), cv2.convexHull(np.float32(b))
    smaller = min(cv2.contourArea(pa), cv2.contourArea(pb))
    if smaller <= 0:
        return 0.0
    return cv2.intersectConvexConvex(pa, pb)[0] / smaller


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


# Safe replacements for broad format names. zxing's "Code39" also accepts Code 32, an Italian
# pharmacy code: a plain 6-character Code 39 barcode such as Q10000 was read as A739246080.
# AllLinear also contains Code 32 and other rarely used types without a reliable check digit.
_SAFE_FORMATS = {
    "code39": ["Code39Std"],
    "alllinear": ["Code128", "Code39Std", "Code93", "Codabar", "ITF", "EAN13", "EAN8", "UPCA", "UPCE", "DataBar"],
}


def parse_formats(names: Sequence[str]):
    wanted = [f for name in names for f in _SAFE_FORMATS.get(str(name).lower(), [str(name)])]
    return zxingcpp.barcode_formats_from_str(",".join(dict.fromkeys(wanted)))


class BarcodeDetector:
    def __init__(self, cfg: DetectionConfig, deblur: Optional[DeblurConfig] = None,
                 direction: str = "left_to_right"):
        self.cfg = cfg
        try:
            self.formats = parse_formats(cfg.formats)
        except Exception as exc:  # zxing raises its own error type
            raise ValueError(f"Unknown barcode format in {cfg.formats}: {exc}") from exc
        # Longest prefix first, so "1P" is checked before "1".
        self._rules = [(str(p), re.compile(str(cfg.value_rules[p])))
                       for p in sorted(cfg.value_rules, key=lambda p: -len(str(p)))]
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
        read: list[Detection] = []
        for r in results:
            if not r.valid or not r.text:
                continue
            pos = r.position
            pts = [(p.x, p.y) for p in (pos.top_left, pos.top_right, pos.bottom_right, pos.bottom_left)]
            box = _box_from_points(pts, scale, x, y)
            quad = tuple((px / scale + x, py / scale + y) for px, py in pts)
            read.append(Detection(r.text, str(r.format), box, quad=quad))
        # A barcode reported twice, sometimes once with a wrong value: keep the larger reading.
        read.sort(key=lambda d: -cv2.contourArea(np.float32(d.quad)))
        found: list[Detection] = []
        for d in read:
            if not any(quad_overlap(d.quad, other.quad) > 0.3 for other in found):
                found.append(d)

        if self.cv_detector is not None:
            try:
                ok, quads = self.cv_detector.detect(gray)
            except cv2.error as exc:
                log.debug("OpenCV barcode detect failed: %s", exc)
                ok, quads = False, None
            if ok and quads is not None:
                for corners in quads:
                    box = _box_from_points([tuple(p) for p in corners], scale, x, y)
                    if (box[2] - box[0]) < 4 or (box[3] - box[1]) < 4:
                        continue
                    quad = tuple((float(px) / scale + x, float(py) / scale + y) for px, py in corners)
                    same = [i for i, d in enumerate(found) if quad_overlap(quad, d.quad) > 0.3]
                    if same:
                        # Already read. zxing may report only the sliver it read of a tilted
                        # barcode; take the full outline, so the label is grouped correctly.
                        if len(same) == 1 and found[same[0]].text:
                            d = found[same[0]]
                            if cv2.contourArea(np.float32(quad)) > cv2.contourArea(np.float32(d.quad)):
                                found[same[0]] = replace(d, box=box, quad=quad)
                        continue
                    found.append(Detection(None, "undecoded", box, via="", quad=quad))
        if self.cfg.straighten and any(d.text is None for d in found):
            found = self._straighten(found, gray, scale, x, y)
        if self.deblurrer is not None and any(d.text is None for d in found):
            found = self._rescue(found, gray, scale, x, y)
        return [d if self._valid(d.text) else replace(d, text=None, format="undecoded", via="") for d in found]

    def _valid(self, text: Optional[str]) -> bool:
        """detection.value_rules: does the value have the format its prefix promises?"""
        for prefix, pattern in self._rules:
            if text is not None and text.startswith(prefix):
                return pattern.fullmatch(text) is not None
        return True

    def _straighten(self, found: list, gray: np.ndarray, scale: float, ox: int, oy: int) -> list:
        """Turn each unread barcode upright and read it again. zxing only reads 1D barcodes within
        about 10 degrees of horizontal or vertical; labels on round reels lie at any angle."""
        deadline = time.perf_counter() + self.cfg.straighten_budget_ms / 1000.0
        out = []
        for d in found:
            if d.text is not None or time.perf_counter() > deadline:
                out.append(d)
                continue
            pts = np.float32([((px - ox) * scale, (py - oy) * scale) for px, py in d.quad])
            (cx, cy), (w, h), angle = cv2.minAreaRect(pts)
            if w < h:
                w, h, angle = h, w, angle - 90
            hit = None
            for zoom in (2.0, 1.0) if scale < 1.5 else (1.0, 2.0):  # thin bars read better enlarged
                # Room for the quiet zones left and right.
                pw, ph = int((w * 1.25 + 40) * zoom), int((h + 8) * zoom)
                m = cv2.getRotationMatrix2D((cx, cy), angle, zoom)
                m[0, 2] += pw / 2 - cx
                m[1, 2] += ph / 2 - cy
                patch = cv2.warpAffine(gray, m, (pw, ph), flags=cv2.INTER_CUBIC,
                                       borderMode=cv2.BORDER_REPLICATE)
                for r in zxingcpp.read_barcodes(patch, formats=self.formats, try_rotate=False,
                                                try_downscale=False, try_invert=self.cfg.try_invert):
                    pos = r.position
                    mid = (pos.top_left.y + pos.bottom_left.y + pos.top_right.y + pos.bottom_right.y) / 4
                    # Accept only the barcode this patch was cut for, not a sliver of its neighbour.
                    if r.valid and r.text and abs(mid - ph / 2) <= 0.35 * ph:
                        hit = r
                        break
                if hit is not None or time.perf_counter() > deadline:
                    break
            out.append(Detection(hit.text, str(hit.format), d.box, via="straighten", quad=d.quad) if hit else d)
        return out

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
