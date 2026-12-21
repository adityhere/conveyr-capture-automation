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


class Pipeline:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.detector = BarcodeDetector(cfg.detection, cfg.deblur, cfg.zone.direction)
        self.best = BestFrameKeeper(cfg.best_image) if cfg.best_image.enabled else None
        self.tracker: Optional[Tracker] = None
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

    def process(self, frame: np.ndarray, t: float) -> FrameResult:
        started = time.perf_counter()
        self._ensure_tracker(frame)
        dets = self.detector.detect(frame, self.tracker.zone_rect)
        groups = group_detections(dets, self.cfg.detection.group_gap_factor)
        events = self.tracker.update(groups, t)
        groups = self.tracker.last_groups  # split labels joined; assignments refer to this list
        if self.best is not None:
            self.best.update(frame, groups, self.tracker.assignments, self.tracker, t)
        return FrameResult(t, dets, groups, events, (time.perf_counter() - started) * 1000)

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
                if track.waiting:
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
