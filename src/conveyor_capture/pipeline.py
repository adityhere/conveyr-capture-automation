"""Frame -> barcodes -> labels -> capture decisions. No threads, GUI or I/O, so it is easy to test."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from conveyor_capture.bestframe import BestFrameKeeper
from conveyor_capture.config import Config
from conveyor_capture.detector import BarcodeDetector, clamp_rect
from conveyor_capture.grouping import group_detections
from conveyor_capture.tracker import Event, Tracker


@dataclass
class FrameResult:
    time: float
    detections: list
    groups: list
    events: list
    process_ms: float = 0.0
    # False when the zone shows a still image (screen mode): no captures are decided then.
    live: bool = True


class Pipeline:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.detector = BarcodeDetector(cfg.detection, cfg.deblur, cfg.zone.direction)
        self.best = BestFrameKeeper(cfg.best_image) if cfg.best_image.enabled else None
        self.tracker: Optional[Tracker] = None
        self.live = True
        self._shape: Optional[tuple] = None

    def _ensure_tracker(self, frame: np.ndarray) -> None:
        shape = frame.shape[:2]
        if self.tracker is None or shape != self._shape:
            rect = clamp_rect(self.cfg.zone.rect, frame.shape)
            if self.tracker is None:
                self.tracker = Tracker(self.cfg.zone, self.cfg.detection, self.cfg.dedupe, rect,
                                       self.cfg.readable)
            else:
                self.tracker.set_zone_rect(rect)
            self._shape = shape

    @property
    def deblurrer(self):
        return self.detector.deblurrer

    @property
    def zone_rect(self) -> Optional[tuple]:
        return self.tracker.zone_rect if self.tracker else None

    def _check_live(self, frame: np.ndarray, t: float) -> bool:
        """Screen mode: is the zone a live camera picture? A camera picture changes slightly in
        every frame (sensor noise); a still image on the page does not."""
        sc = self.cfg.source.screen
        if self.cfg.source.type != "screen" or not sc.live_check:
            return True
        x, y, w, h = self.tracker.zone_rect
        gray = cv2.cvtColor(frame[y:y + h, x:x + w], cv2.COLOR_BGR2GRAY)
        if gray.shape[1] > 320:
            gray = cv2.resize(gray, (320, max(1, int(gray.shape[0] * 320 / gray.shape[1]))),
                              interpolation=cv2.INTER_AREA)
        prev, self._prev_small = getattr(self, "_prev_small", None), gray
        if prev is not None and prev.shape == gray.shape:
            if np.count_nonzero(cv2.absdiff(prev, gray)) >= sc.live_min_changed * gray.size:
                self._last_change = t
        last = getattr(self, "_last_change", None)
        # The browser may show the camera at a lower rate than we grab: allow 1 s without change.
        return last is not None and t - last <= 1.0

    @staticmethod
    def _sharpness(frame: np.ndarray, box: tuple) -> float:
        """Sharpness of the label: variance of the Laplacian after light smoothing (less noise)."""
        h, w = frame.shape[:2]
        x0, y0, x1, y1 = (int(round(v)) for v in box)
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
        if x1 - x0 < 3 or y1 - y0 < 3:
            return 0.0
        gray = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        return float(cv2.Laplacian(cv2.GaussianBlur(gray, (3, 3), 0), cv2.CV_64F).var())

    def process(self, frame: np.ndarray, t: float, paused: bool = False) -> FrameResult:
        """paused (readable mode): decide nothing, so a label in view is still captured on resume."""
        paused = paused and self.cfg.zone.trigger_mode == "readable"
        started = time.perf_counter()
        self._ensure_tracker(frame)
        live = self._check_live(frame, t)
        self.live = live
        dets = self.detector.detect(frame, self.tracker.zone_rect)
        groups = group_detections(dets, self.cfg.detection.group_gap_factor)
        events = self.tracker.update(groups, t, can_trigger=live and not paused,
                                     why_not="paused" if paused else "no live picture",
                                     sharpness_fn=lambda box: self._sharpness(frame, box))
        groups = self.tracker.last_groups  # split labels joined; assignments refer to this list
        if self.best is not None:
            self.best.update(frame, groups, self.tracker.assignments, self.tracker, t)
        return FrameResult(t, dets, groups, events, (time.perf_counter() - started) * 1000, live)

    def manual_press(self, t: float) -> Optional[Event]:
        return self.tracker.manual_press(t) if self.tracker else None

    def flush(self, t: float) -> list:
        return self.tracker.flush(t) if self.tracker else []


def draw_overlay(frame: np.ndarray, pipeline: Pipeline, result: Optional[FrameResult],
                 status: str, status_color=(0, 220, 255)) -> np.ndarray:
    img = frame.copy()
    tr = pipeline.tracker
    if tr is not None:
        x, y, w, h = tr.zone_rect
        cv2.rectangle(img, (x, y), (x + w, y + h), (255, 160, 0), 2)
        readable_mode = tr.zone.trigger_mode == "readable"
        if not readable_mode:
            (ax, ay), (bx, by) = tr.line_segment()
            cv2.line(img, (int(ax), int(ay)), (int(bx), int(by)), (0, 0, 255), 3)
        for track in tr.tracks:
            x0, y0, x1, y1 = (int(v) for v in track.box)
            color = {"tracking": (0, 220, 255), "triggered": (0, 200, 0), "manual": (0, 200, 0),
                     "suppressed": (128, 128, 128), "late": (128, 128, 128)}.get(track.state, (255, 255, 255))
            cv2.rectangle(img, (x0 - 6, y0 - 6), (x1 + 6, y1 + 6), color, 3)
            label = f"#{track.id} {track.state}"
            if readable_mode and track.state == "tracking":
                label = f"#{track.id} ready {min(track.ready_streak, tr.readable.stable_frames)}" \
                        f"/{tr.readable.stable_frames}"
                if track.phase:
                    label = f"#{track.id} {track.phase}"
                if track.held:
                    label = f"#{track.id} label changing"
                elif track.waiting:
                    label = f"#{track.id} waiting (cooldown)"
            cv2.putText(img, label, (x0, max(15, y0 - 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    if result is not None:
        for d in result.detections:
            x0, y0, x1, y1 = (int(v) for v in d.box)
            # green = read directly, cyan = read after sharpening/deblurring, red = not readable
            color = (0, 0, 255) if not d.text else ((0, 255, 0) if d.via == "direct" else (255, 255, 0))
            cv2.rectangle(img, (x0, y0), (x1, y1), color, 1)
            if d.text:
                cv2.putText(img, d.text[:24], (x0, y1 + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
    cv2.rectangle(img, (0, 0), (img.shape[1], 34), (0, 0, 0), -1)
    cv2.putText(img, status, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, status_color, 2)
    return img
