"""The running application: source -> pipeline -> trigger, with logging, preview and tray."""

from __future__ import annotations

import logging
import os
import queue
import subprocess
import sys
import threading
import time
from typing import Optional

import cv2

from conveyor_capture import __version__
from conveyor_capture.config import Config
from conveyor_capture.eventlog import EventLogger
from conveyor_capture.keyspec import matches, parse_key_spec
from conveyor_capture.parsing import parse_values
from conveyor_capture.pipeline import FrameResult, Pipeline, draw_overlay
from conveyor_capture.sources import FrameSource, SourceFinished, build_source
from conveyor_capture.tracker import CLOSED, LATE, MANUAL, SUPPRESSED, TRIGGER, Event
from conveyor_capture.triggers import Trigger, TriggerWorker, build_trigger

log = logging.getLogger(__name__)

PREVIEW_WINDOW = "Conveyor Capture"


class App:
    def __init__(self, cfg: Config, source: Optional[FrameSource] = None,
                 trigger: Optional[Trigger] = None):
        self.cfg = cfg
        self.pipeline = Pipeline(cfg)
        self.source = source or build_source(cfg.source)
        self.logger = EventLogger(
            cfg.resolve_path(cfg.logging.dir), cfg.line_id, cfg.logging.snapshots,
            cfg.logging.snapshot_quality, cfg.logging.central_url, cfg.logging.central_timeout_s,
        )
        self.mode = cfg.mode
        self.paused = False
        self._stop = threading.Event()
        self._manual_q: queue.Queue = queue.Queue()
        self._trigger = trigger
        self.worker: Optional[TriggerWorker] = None
        self._fire_started: float = -1e9
        self._listener = None
        self._tray = None
        self.fps = 0.0
        self.last_values: list = []
        self.counts = {"triggered": 0, "fired": 0, "failed": 0, "suppressed": 0, "late": 0, "manual": 0}
        if self.mode == "auto":
            self._ensure_worker()

    # --- trigger ------------------------------------------------------------
    def _ensure_worker(self) -> None:
        if self.worker is None:
            trigger = self._trigger or build_trigger(self.cfg.trigger)
            self.worker = TriggerWorker(trigger, self.cfg.trigger.delay_ms, self._on_fire_result)
            log.info("Capture trigger ready: %s", trigger.name)

    def _on_fire_result(self, record: dict) -> None:
        if record.get("fired"):
            self.counts["fired"] += 1
        else:
            self.counts["failed"] += 1
        self.logger.write(record)

    def set_mode(self, mode: str) -> None:
        if mode == "auto":
            self._ensure_worker()
        self.mode = mode
        log.info("Mode: %s", mode)

    def toggle_pause(self) -> None:
        self.paused = not self.paused
        log.info("Paused" if self.paused else "Resumed")

    def fire_now(self) -> None:
        """Press the capture button once by hand (test)."""
        self._ensure_worker()
        self._fire_started = time.monotonic()
        self.worker.submit(time.monotonic(), {"kind": "fire_result", "reason": "test from preview/tray"})

    # --- manual button listener ------------------------------------------------
    def _start_manual_listener(self) -> None:
        if not self.cfg.manual.listen:
            return
        spec = parse_key_spec(self.cfg.manual.key or self.cfg.trigger.key)
        try:
            from pynput import keyboard
        except Exception as exc:
            log.error("Cannot listen for the wireless button: %s", exc)
            return

        def on_press(key):
            if matches(spec, key):
                self._manual_q.put(time.monotonic())

        self._listener = keyboard.Listener(on_press=on_press)
        self._listener.daemon = True
        self._listener.start()
        log.info("Listening for the wireless button (%s)", spec)

    def _drain_manual(self, frame) -> None:
        while True:
            try:
                t = self._manual_q.get_nowait()
            except queue.Empty:
                return
            # Our own key trigger sends the same key: ignore presses right after we fired.
            own = self.worker.last_fire_time if self.worker and self.worker.last_fire_time else -1e9
            if t - max(own, self._fire_started) < 0.6:
                continue
            if self.mode != "auto":
                # Shadow trial: log the operator's press next to the program's own decisions,
                # without letting it change them.
                self.counts["manual"] += 1
                self.logger.write({"kind": MANUAL, "track_id": None, "values": [],
                                   "reason": "operator press (shadow: not credited)"})
                continue
            ev = self.pipeline.manual_press(t)
            if ev:
                self._handle_event(ev, frame)

    # --- events ---------------------------------------------------------------
    def _record(self, ev: Event) -> dict:
        rec = ev.to_dict()
        if self.cfg.parsing.enabled and ev.values:
            fields = parse_values(ev.values, self.cfg.parsing.identifiers)
            if fields:
                rec["fields"] = fields
        return rec

    def _handle_event(self, ev: Event, frame) -> None:
        rec = self._record(ev)
        if ev.kind == TRIGGER:
            self.counts["triggered"] += 1
            self.last_values = ev.values
            rec["snapshot"] = self.logger.save_snapshot(frame, ev.box, f"t{ev.track_id}")
            if self.mode == "auto" and not self.paused:
                rec["action"] = "fire"
                self.logger.write(rec)
                self._fire_started = time.monotonic()
                self.worker.submit(ev.time, {"kind": "fire_result", "track_id": ev.track_id,
                                             "values": ev.values})
            else:
                rec["action"] = "paused" if self.paused else "shadow"
                self.logger.write(rec)
            log.info("Label #%s at trigger line -> %s %s", ev.track_id, rec["action"], ev.values)
            return
        if ev.kind == SUPPRESSED:
            self.counts["suppressed"] += 1
        elif ev.kind == LATE:
            self.counts["late"] += 1
        elif ev.kind == MANUAL:
            self.counts["manual"] += 1
            rec["snapshot"] = self.logger.save_snapshot(frame, ev.box, "manual")
        self.logger.write(rec)
        if ev.kind != CLOSED:
            log.info("Label #%s %s (%s)", ev.track_id, ev.kind, ev.reason)

    # --- UI ---------------------------------------------------------------------
    def status_text(self) -> str:
        mode = "PAUSED" if self.paused else self.mode.upper()
        return (f"{mode} | {self.fps:4.1f} fps | captures {self.counts['triggered']}"
                f" | last {', '.join(self.last_values)[:60]}")

    def _show_preview(self, frame, result: Optional[FrameResult]) -> None:
        color = (0, 0, 255) if self.paused else ((0, 200, 0) if self.mode == "auto" else (0, 220, 255))
        img = draw_overlay(frame, self.pipeline, result, self.status_text(), color)
        w = self.cfg.ui.preview_width
        if img.shape[1] != w:
            img = cv2.resize(img, (w, int(img.shape[0] * w / img.shape[1])))
        cv2.imshow(PREVIEW_WINDOW, img)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            self.stop()
        elif key == ord("p"):
            self.toggle_pause()
        elif key == ord("a"):
            self.set_mode("shadow" if self.mode == "auto" else "auto")
        elif key == ord("c"):
            self.fire_now()

    def _start_tray(self) -> None:
        if not self.cfg.ui.tray:
            return
        try:
            import pystray
            from PIL import Image, ImageDraw
        except Exception as exc:
            log.error("Tray icon unavailable: %s", exc)
            return

        def icon_image():
            img = Image.new("RGB", (64, 64), (30, 30, 30))
            d = ImageDraw.Draw(img)
            for i, x in enumerate(range(10, 54, 6)):
                d.rectangle([x, 14, x + (3 if i % 2 else 1), 50], fill=(255, 255, 255))
            return img

        def open_logs(_icon, _item):
            path = str(self.logger.dir)
            if sys.platform == "win32":
                os.startfile(path)  # noqa: S606 - opens Explorer on the log folder
            else:
                subprocess.Popen(["xdg-open", path])

        menu = pystray.Menu(
            pystray.MenuItem(lambda _i: self.status_text(), None, enabled=False),
            pystray.MenuItem("Pause", lambda _i, _m: self.toggle_pause(), checked=lambda _i: self.paused),
            pystray.MenuItem("Automatic capture (off = shadow)",
                             lambda _i, _m: self.set_mode("shadow" if self.mode == "auto" else "auto"),
                             checked=lambda _i: self.mode == "auto"),
            pystray.MenuItem("Test capture now", lambda _i, _m: self.fire_now()),
            pystray.MenuItem("Open log folder", open_logs),
            pystray.MenuItem("Quit", lambda _i, _m: self.stop()),
        )
        self._tray = pystray.Icon("conveyor-capture", icon_image(),
                                  f"Conveyor Capture {__version__} ({self.cfg.line_id})", menu)
        self._tray.run_detached()

    # --- main loop ----------------------------------------------------------------
    def stop(self) -> None:
        self._stop.set()

    def run(self, max_frames: Optional[int] = None) -> dict:
        log.info("Conveyor Capture %s, line %s, mode %s, source %s", __version__,
                 self.cfg.line_id, self.mode, self.cfg.source.type)
        self.logger.write({"kind": "start", "version": __version__, "mode": self.mode,
                           "source": self.cfg.source.type, "trigger": self.cfg.trigger.method})
        self.source.start()
        self._start_manual_listener()
        self._start_tray()
        frames = 0
        fps_t0, fps_n = time.monotonic(), 0
        last_t = time.monotonic()
        frame = None
        try:
            while not self._stop.is_set():
                try:
                    item = self.source.read(timeout=1.0)
                except SourceFinished:
                    log.info("Video finished")
                    break
                if item is None:
                    continue
                frame, t = item
                last_t = t
                result = self.pipeline.process(frame, t)
                for ev in result.events:
                    self._handle_event(ev, frame)
                self._drain_manual(frame)
                frames += 1
                fps_n += 1
                now = time.monotonic()
                if now - fps_t0 >= 1.0:
                    self.fps = fps_n / (now - fps_t0)
                    fps_t0, fps_n = now, 0
                if self.cfg.ui.preview:
                    self._show_preview(frame, result)
                if max_frames is not None and frames >= max_frames:
                    break
        except KeyboardInterrupt:
            log.info("Stopped by keyboard")
        finally:
            for ev in self.pipeline.flush(last_t + 3600):
                self._handle_event(ev, frame)
            self.source.stop()
            if self.worker:
                self.worker.close()
            if self._listener:
                self._listener.stop()
            if self._tray:
                self._tray.stop()
            if self.cfg.ui.preview:
                cv2.destroyAllWindows()
            summary = {"kind": "stop", "frames": frames, **self.counts}
            self.logger.write(summary)
            self.logger.close()
            log.info("Stopped: %s", summary)
        return summary
