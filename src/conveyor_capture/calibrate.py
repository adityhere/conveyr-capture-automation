"""Interactive calibration: draw the capture zone, choose the belt direction, click the trigger line."""

from __future__ import annotations

import dataclasses
import logging
import time
from pathlib import Path
from typing import Optional

import cv2

from conveyor_capture.config import Config, save_calibration
from conveyor_capture.detector import clamp_rect
from conveyor_capture.sources import build_source
from conveyor_capture.tracker import Tracker

log = logging.getLogger(__name__)

WINDOW = "Calibrate"
HELP = [
    "Keys: L = belt moves left->right   R = right->left   D = top->bottom   U = bottom->top",
    "Click inside the zone to place the red trigger line.   Enter = save   Esc = cancel",
]


def grab_frame(cfg: Config, timeout: float = 10.0):
    source = build_source(cfg.source)
    source.start()
    try:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            item = source.read(timeout=1.0)
            if item is not None:
                return item[0]
        raise RuntimeError("No picture from the source; check source settings")
    finally:
        source.stop()


def _fit(frame, max_w: int = 1280):
    h, w = frame.shape[:2]
    s = min(1.0, max_w / w)
    return (cv2.resize(frame, (int(w * s), int(h * s))) if s < 1 else frame.copy()), s


def calibrate(cfg: Config, frame=None) -> Optional[Path]:
    if frame is None:
        frame = grab_frame(cfg)
    view, s = _fit(frame)
    r = cv2.selectROI("Draw the capture zone around the camera picture, then press Enter", view, True, False)
    cv2.destroyAllWindows()
    rect = None if r[2] == 0 or r[3] == 0 else [int(v / s) for v in r]
    zone = dataclasses.replace(cfg.zone, rect=rect)
    zrect = clamp_rect(rect, frame.shape)
    if zone.trigger_mode == "readable":
        # No belt direction or trigger line in readable mode: the zone is all that is needed.
        saved = save_calibration(cfg, zone)
        log.info("Calibration saved to %s", saved)
        return saved
    tracker = Tracker(zone, cfg.detection, cfg.dedupe, zrect, cfg.readable)

    def on_mouse(event, mx, my, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN:
            pos = tracker.axis_pos((mx / s, my / s))
            zone.trigger_line = round(min(1.0, max(0.0, pos)), 3)

    cv2.namedWindow(WINDOW)
    cv2.setMouseCallback(WINDOW, on_mouse)
    keymap = {ord("l"): "left_to_right", ord("r"): "right_to_left",
              ord("d"): "top_to_bottom", ord("u"): "bottom_to_top"}
    saved = None
    while True:
        tracker.zone = zone
        img = frame.copy()
        x, y, w, h = zrect
        cv2.rectangle(img, (x, y), (x + w, y + h), (255, 160, 0), 2)
        (ax, ay), (bx, by) = tracker.line_segment()
        cv2.line(img, (int(ax), int(ay)), (int(bx), int(by)), (0, 0, 255), 3)
        cx, cy = x + w // 2, y + h // 2
        dx, dy = {"left_to_right": (1, 0), "right_to_left": (-1, 0),
                  "top_to_bottom": (0, 1), "bottom_to_top": (0, -1)}[zone.direction]
        cv2.arrowedLine(img, (cx - dx * w // 4, cy - dy * h // 4), (cx + dx * w // 4, cy + dy * h // 4),
                        (0, 255, 255), 4, tipLength=0.2)
        disp, _ = _fit(img)
        for i, line in enumerate(HELP + [f"direction={zone.direction}  trigger_line={zone.trigger_line}"]):
            cv2.putText(disp, line, (10, 22 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4)
            cv2.putText(disp, line, (10, 22 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        cv2.imshow(WINDOW, disp)
        key = cv2.waitKey(30) & 0xFF
        if key in keymap:
            zone.direction = keymap[key]
        elif key in (13, 10):
            saved = save_calibration(cfg, zone)
            log.info("Calibration saved to %s", saved)
            break
        elif key == 27:
            log.info("Calibration cancelled")
            break
    cv2.destroyAllWindows()
    return saved
