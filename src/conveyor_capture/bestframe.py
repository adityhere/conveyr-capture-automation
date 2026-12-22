"""Pick the best frame of every label and save or deliver it.

While a label moves through the zone, each frame is scored:

    1000 x label fully inside the zone
   + 100 x barcodes decoded in this frame
   +  50 x sharpness (0..1, variance of the Laplacian on the label)
   +  20 x closeness to the preferred position (best_image.target_pos)

The highest-scoring frame is kept. When the label leaves the view it is cropped, saved to
<logging.dir>/best/<date>/ and, in auto mode with best_image.output_dir set, written to the
folder the OCR application watches. If some barcodes were not readable in the best frame, a
deblurred copy is made as well.
"""

from __future__ import annotations

import json
import logging
import os
import queue
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

from conveyor_capture.config import BestImageConfig
from conveyor_capture.deblur import Deblurrer

log = logging.getLogger(__name__)


@dataclass
class Candidate:
    track_id: int
    score: float
    frame: np.ndarray
    box: tuple
    zone_rect: tuple
    n_decoded: int
    n_barcodes: int
    sharpness: float
    inside: bool
    pos: float
    time: float
    values: list = field(default_factory=list)

    def summary(self) -> dict:
        return {"score": round(self.score, 1), "n_decoded": self.n_decoded, "n_barcodes": self.n_barcodes,
                "sharpness": round(self.sharpness, 1), "fully_in_view": self.inside,
                "position": round(self.pos, 3), "frame_values": self.values}


def label_sharpness(frame: np.ndarray, box: tuple) -> float:
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    if x1 - x0 < 3 or y1 - y0 < 3:
        return 0.0
    crop = frame[y0:y1, x0:x1]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


class BestFrameKeeper:
    """Keeps the best-scoring frame per label while it is in view."""

    def __init__(self, cfg: BestImageConfig):
        self.cfg = cfg
        self._best: dict = {}

    def update(self, frame: np.ndarray, groups: list, assignments: dict, tracker, t: float) -> None:
        for dropped, kept in getattr(tracker, "merged", []):
            cand = self._best.pop(dropped, None)
            if cand is not None and (kept not in self._best or cand.score > self._best[kept].score):
                cand.track_id = kept
                self._best[kept] = cand
        per_track: dict = {}
        for gi, tid in assignments.items():
            per_track.setdefault(tid, []).append(groups[gi])
        zx, zy, zw, zh = tracker.zone_rect
        for tid, gs in per_track.items():
            box = (min(g.box[0] for g in gs), min(g.box[1] for g in gs),
                   max(g.box[2] for g in gs), max(g.box[3] for g in gs))
            dets = [d for g in gs for d in g.detections]
            decoded = sorted({d.text for d in dets if d.text})
            usable = getattr(tracker, "frame_usable", None)
            if usable is not None and not usable(tid, frozenset(decoded)):
                continue  # may show another label
            inside = box[0] >= zx + 2 and box[1] >= zy + 2 and box[2] <= zx + zw - 2 and box[3] <= zy + zh - 2
            pos = tracker.axis_pos(((box[0] + box[2]) / 2, (box[1] + box[3]) / 2))
            sharp = label_sharpness(frame, box)
            centred = 1.0 - min(1.0, 2.0 * abs(pos - self.cfg.target_pos))
            score = 1000 * inside + 100 * len(decoded) + 50 * sharp / (sharp + 200.0) + 20 * centred
            cur = self._best.get(tid)
            if cur is None or score > cur.score:
                self._best[tid] = Candidate(tid, score, frame.copy(), box, tracker.zone_rect, len(decoded),
                                            len(dets), sharp, inside, pos, t, decoded)

    def pop(self, track_id: int) -> Optional[Candidate]:
        return self._best.pop(track_id, None)

    def clear(self) -> None:
        self._best.clear()


def _encode(img: np.ndarray, fmt: str, quality: int) -> bytes:
    params = [cv2.IMWRITE_JPEG_QUALITY, int(quality)] if fmt == "jpg" else [cv2.IMWRITE_PNG_COMPRESSION, 3]
    ok, data = cv2.imencode("." + fmt, img, params)
    if not ok:
        raise RuntimeError("image encoding failed")
    return data.tobytes()


def write_atomic(folder: Path, name: str, data: bytes) -> Path:
    """Write so a folder watcher never sees a half-written file: the file is written in a
    .staging subfolder on the same drive, then moved into place in one step."""
    folder.mkdir(parents=True, exist_ok=True)
    staging = folder / ".staging"
    staging.mkdir(exist_ok=True)
    tmp = staging / f"{uuid.uuid4().hex}.part"
    tmp.write_bytes(data)
    target = folder / name
    os.replace(tmp, target)
    return target


class BestImageWriter:
    """Crops, saves and delivers best images on a background thread."""

    def __init__(self, cfg: BestImageConfig, log_dir: Path, line_id: str,
                 deblurrer: Optional[Deblurrer], output_dir: Optional[Path],
                 on_record: Callable[[dict], None]):
        self.cfg = cfg
        self.log_dir = Path(log_dir)
        self.line_id = line_id
        self.deblurrer = deblurrer
        self.output_dir = output_dir
        self.on_record = on_record
        self._q: queue.Queue = queue.Queue()
        self._thread = threading.Thread(target=self._run, name="best-image", daemon=True)
        self._thread.start()

    def submit(self, cand: Candidate, deliver: bool, track_values: list) -> None:
        self._q.put((cand, deliver, track_values))

    def crop(self, cand: Candidate) -> np.ndarray:
        h, w = cand.frame.shape[:2]
        if self.cfg.crop == "full":
            return cand.frame
        if self.cfg.crop == "zone":
            x, y, zw, zh = cand.zone_rect
            return cand.frame[y:y + zh, x:x + zw]
        x0, y0, x1, y1 = cand.box
        m = self.cfg.crop_margin
        mx, my = (x1 - x0) * m, (y1 - y0) * m
        x0, y0 = max(0, int(x0 - mx)), max(0, int(y0 - my))
        x1, y1 = min(w, int(x1 + mx)), min(h, int(y1 + my))
        return cand.frame[y0:y1, x0:x1]

    def process(self, cand: Candidate, deliver: bool, track_values: list) -> dict:
        img = self.crop(cand)
        rec = {"kind": "best_image", "track_id": cand.track_id, "values": track_values, **cand.summary()}
        deblurred = None
        n_deblurred = 0
        if (self.cfg.deblurred_copy and self.deblurrer is not None
                and cand.n_decoded < max(cand.n_barcodes, len(track_values))):
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            deblurred, n_deblurred, params = self.deblurrer.search(gray)
            if deblurred is not None:
                rec["deblurred_decoded"] = n_deblurred
                rec["blur_px"] = params[0]

        stamp = datetime.now()
        base = f"{self.line_id}_{stamp:%Y%m%d_%H%M%S_%f}"[:-3] + f"_t{cand.track_id}"
        ext = self.cfg.format
        if self.cfg.save:
            folder = self.log_dir / "best" / f"{stamp:%Y-%m-%d}"
            folder.mkdir(parents=True, exist_ok=True)
            (folder / f"{base}.{ext}").write_bytes(_encode(img, ext, self.cfg.quality))
            rec["file"] = str((folder / f"{base}.{ext}").relative_to(self.log_dir))
            if deblurred is not None:
                (folder / f"{base}_deblurred.{ext}").write_bytes(_encode(deblurred, ext, self.cfg.quality))
                rec["deblurred_file"] = str((folder / f"{base}_deblurred.{ext}").relative_to(self.log_dir))

        if deliver and self.output_dir is not None:
            use_deblurred = deblurred is not None and (
                self.cfg.deliver == "deblurred"
                or (self.cfg.deliver == "auto" and n_deblurred > cand.n_decoded))
            out_img = deblurred if use_deblurred else img
            try:
                if self.cfg.sidecar_json:
                    write_atomic(self.output_dir, f"{base}.{ext}.json", json.dumps(
                        {"line_id": self.line_id, "track_id": cand.track_id, "values": track_values},
                        ensure_ascii=False).encode("utf-8"))
                path = write_atomic(self.output_dir, f"{base}.{ext}", _encode(out_img, ext, self.cfg.quality))
                rec["delivered"] = str(path)
                rec["delivered_version"] = "deblurred" if use_deblurred else "original"
            except OSError as exc:
                log.error("Could not deliver best image to %s: %s", self.output_dir, exc)
                rec["delivered"] = None
                rec["deliver_error"] = str(exc)
        return rec

    def _run(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                return
            try:
                rec = self.process(*item)
            except Exception as exc:
                log.exception("Best image failed")
                rec = {"kind": "best_image", "track_id": item[0].track_id, "error": str(exc)}
            try:
                self.on_record(rec)
            except Exception:
                log.exception("Best image record handler failed")

    def close(self) -> None:
        self._q.put(None)
        self._thread.join(timeout=30)
