"""The running application: source -> pipeline -> trigger, with logging, preview and tray."""

from __future__ import annotations

import logging
import os
import queue
import subprocess
import sys
import threading
import time
from collections import deque
from typing import Optional

import cv2

from conveyor_capture import __version__
from conveyor_capture.bestframe import BestImageWriter
from conveyor_capture.config import Config
from conveyor_capture.eventlog import EventLogger
from conveyor_capture.keyspec import matches, parse_key_spec
from conveyor_capture.parsing import parse_values
from conveyor_capture.pipeline import FrameResult, Pipeline, draw_overlay
from conveyor_capture.sources import FrameSource, SourceFinished, build_source
from conveyor_capture.tracker import (CLOSED, LATE, MANUAL, MISSED, PHOTO_CHECK, SUPPRESSED, TIMEOUT,
                                      TRIGGER, Event)
from conveyor_capture.triggers import Trigger, TriggerWorker, UiaTrigger, build_trigger

log = logging.getLogger(__name__)

PREVIEW_WINDOW = "Conveyor Capture"
ALERT_S = 8.0  # how long an alert stays on screen


class App:
    def __init__(self, cfg: Config, source: Optional[FrameSource] = None,
                 trigger: Optional[Trigger] = None):
        self.cfg = cfg
        self.pipeline = Pipeline(cfg)
        self.source = source or build_source(cfg.source)
        self.logger = EventLogger(
            cfg.resolve_path(cfg.logging.dir), cfg.line_id, cfg.logging.snapshots,
            cfg.logging.snapshot_quality, cfg.logging.central_url, cfg.logging.central_timeout_s,
            cfg.logging.keep_photos_days,
        )
        self.mode = cfg.mode
        self.paused = False
        self._stop = threading.Event()
        self._manual_q: queue.Queue = queue.Queue()
        # (track id, time pressed or None if certainly not pressed), from the click thread.
        self._click_q: queue.Queue = queue.Queue()
        self._alert_text, self._alert_until = "", 0.0
        self._click_error = ""
        self._trigger = trigger
        self.worker: Optional[TriggerWorker] = None
        self._fire_started: float = -1e9
        self._listener = None
        self._tray = None
        self.fps = 0.0
        self._last_frame_t = 0.0
        # Smoothed time to analyse one frame. Low ms but low fps = the picture source is the
        # bottleneck (camera or screen grab), not the analysis.
        self.proc_ms = 0.0
        self.last_values: list = []
        self.counts = {"triggered": 0, "fired": 0, "failed": 0, "suppressed": 0, "late": 0, "manual": 0,
                       "best_images": 0, "delivered": 0, "missed": 0, "timeout": 0, "photo_warnings": 0}
        # Health check: were barcodes readable on the last captured labels?
        self._readable: deque = deque(maxlen=10)
        self.unreadable_warning = False
        self.best_writer: Optional[BestImageWriter] = None
        if cfg.best_image.enabled:
            out = cfg.resolve_path(cfg.best_image.output_dir) if cfg.best_image.output_dir else None
            self.best_writer = BestImageWriter(cfg.best_image, self.logger.dir, cfg.line_id,
                                               self.pipeline.deblurrer, out, self._on_best_image)
        if self.mode == "auto":
            self._ensure_worker()

    # --- trigger ------------------------------------------------------------
    def _ensure_worker(self) -> None:
        if self.worker is None:
            trigger = self._trigger or build_trigger(self.cfg.trigger)
            if isinstance(trigger, UiaTrigger) and hasattr(self.source, "last_region"):
                trigger.picture_rect = lambda: self.source.last_region
            self.worker = TriggerWorker(trigger, self.cfg.trigger.delay_ms, self._on_fire_result,
                                        guard=self._click_guard)
            log.info("Capture trigger ready: %s", trigger.name)

    def _click_guard(self, context: dict) -> Optional[str]:
        """Last check before pressing (live sources only): is the label still in view and the
        picture still live? Prevents a late press landing on a closed camera window."""
        if self.cfg.source.type not in ("camera", "screen") or context.get("track_id") is None:
            return None
        if not self.pipeline.live:
            return "no live camera picture"
        tracker = self.pipeline.tracker
        track = next((tr for tr in list(tracker.tracks) if tr.id == context["track_id"]), None) if tracker else None
        if track is None or self._last_frame_t - track.last_seen > 0.5:
            return "label no longer in view"
        if track.held:
            return "the label is being changed"
        return None

    def _on_fire_result(self, record: dict) -> None:
        if record.get("fired"):
            self.counts["fired"] += 1
            self._click_error = ""
            if record.get("track_id") is not None:
                self._click_q.put((record["track_id"], self.worker.last_fire_time))
        else:
            self.counts["failed"] += 1
            self._click_error = str(record.get("error", ""))
            if record.get("not_pressed"):
                if record.get("track_id") is not None:
                    self._click_q.put((record["track_id"], None))
            else:
                self._alert("Click failed: check whether a photo was taken")
        self.logger.write(record)

    def _alert(self, text: str) -> None:
        """Tell the operator: red bar in the preview, tray message and a beep."""
        log.warning("ALERT: %s", text)
        self._alert_text, self._alert_until = text, time.monotonic() + ALERT_S
        if self._tray:
            try:
                self._tray.notify(text, "Conveyor Capture")
            except Exception as exc:
                log.debug("Tray message failed: %s", exc)
        if self.cfg.ui.alert_sound and sys.platform == "win32":
            import winsound

            winsound.MessageBeep(winsound.MB_ICONHAND)  # returns at once

    def _drain_click_results(self, t: float) -> None:
        while True:
            try:
                track_id, pressed_at = self._click_q.get_nowait()
            except queue.Empty:
                return
            if self.pipeline.tracker and pressed_at is not None:
                # Frame times of a video or test source do not follow the clock.
                realtime = self.cfg.source.type in ("camera", "screen")
                self.pipeline.tracker.click_done(track_id, pressed_at if realtime else t)
            elif self.pipeline.tracker and self.pipeline.tracker.click_failed(track_id, t):
                log.info("Label #%s was not captured; trying again shortly", track_id)

    def _check_readability(self, readable: bool) -> None:
        """Warn when most recent labels had no readable barcode: the picture is too blurred or
        too small, so captures become unreliable (missed or doubled) until the camera is fixed."""
        self._readable.append(readable)
        bad = len(self._readable) >= 5 and sum(self._readable) <= len(self._readable) // 2
        if bad and not self.unreadable_warning:
            log.warning("Most recent labels had no readable barcode: check focus, exposure and light")
            self.logger.write({"kind": "warning", "reason": "labels unreadable",
                               "readable_last": sum(self._readable), "of": len(self._readable)})
        self.unreadable_warning = bad

    def _on_best_image(self, record: dict) -> None:
        self.counts["best_images"] += 1
        if record.get("delivered"):
            self.counts["delivered"] += 1
        self.logger.write(record)

    def _handle_best(self, ev: Event) -> None:
        """A label left the view: save/deliver its best frame if it was captured."""
        if self.pipeline.best is None:
            return
        cand = self.pipeline.best.pop(ev.track_id)
        if cand is not None and self.cfg.zone.trigger_mode == "readable" and set(cand.values) - set(ev.values):
            log.warning("Best image of label #%s not used: it shows other barcodes", ev.track_id)
            return
        if cand is None or self.best_writer is None or ev.reason not in ("triggered", "manual"):
            return
        deliver = self.mode == "auto" and not self.paused
        self.best_writer.submit(cand, deliver, ev.values)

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
        elif ev.kind == MISSED:
            self.counts["missed"] += 1
            self._alert(f"MISSED LABEL {', '.join(ev.values)[:50]}: show it again")
        elif ev.kind == TIMEOUT:
            self.counts["timeout"] += 1
            self._alert(f"LABEL NOT CAPTURED ({ev.reason.partition(': ')[2]}): move it or click by hand")
        elif ev.kind == PHOTO_CHECK and ev.reason.startswith("check photo"):
            self.counts["photo_warnings"] += 1
            self._alert(ev.reason.capitalize())
        elif ev.kind == MANUAL:
            self.counts["manual"] += 1
            rec["snapshot"] = self.logger.save_snapshot(frame, ev.box, "manual")
        self.logger.write(rec)
        if ev.kind == CLOSED:
            if ev.reason in ("triggered", "manual"):
                self._check_readability(bool(ev.values))
            self._handle_best(ev)
        else:
            log.info("Label #%s %s (%s)", ev.track_id, ev.kind, ev.reason)

    # --- UI ---------------------------------------------------------------------
    def status_text(self) -> str:
        mode = "PAUSED" if self.paused else self.mode.upper()
        deb = self.pipeline.deblurrer
        blur = f" | blur ~{deb.estimated_length}px" if deb is not None and deb.estimated_length else ""
        warn = ("WHOLE SCREEN - set source.screen.window_title_re or use source.type: camera | "
                if getattr(self.source, "unconfigured", False) else "")
        if self.unreadable_warning:
            warn += "LABELS UNREADABLE - check focus/exposure/light | "
        if self._click_error:
            warn += f"LAST CLICK FAILED: {self._click_error[:60]} | "
        if not self.pipeline.live:
            warn += "NO LIVE CAMERA PICTURE (camera window closed?) - not capturing | "
        return (f"{warn}{mode} | {self.fps:4.1f} fps, {self.proc_ms:3.0f} ms/frame | "
                f"captures {self.counts['triggered']}{blur}"
                f" | last {', '.join(self.last_values)[:60]}")

    def _place_preview(self, frame_shape: tuple) -> int:
        """Screen mode: put the preview window next to the captured area, never on it (it would
        capture itself). Returns the preview width to use; shrinks the preview if needed."""
        region = getattr(self.source, "last_region", None)
        desk = getattr(self.source, "desktop", None)
        width = self.cfg.ui.preview_width
        if not region or not desk:
            return width
        rx0, ry0 = region["left"], region["top"]
        rx1, ry1 = rx0 + region["width"], ry0 + region["height"]
        dx0, dy0 = desk["left"], desk["top"]
        dx1, dy1 = dx0 + desk["width"], dy0 + desk["height"]
        fh, fw = frame_shape[:2]
        for w in (width, 720, 560, 420, 320):
            if w > width:
                continue
            h = int(fh * w / fw) + 40  # + title bar
            for x, y in ((rx1 + 12, ry0), (rx0 - w - 12, ry0), (rx0, ry1 + 12), (rx0, ry0 - h - 12),
                         (dx1 - w - 8, dy1 - h - 48), (dx0 + 8, dy0 + 8)):
                inside = x >= dx0 and y >= dy0 and x + w <= dx1 and y + h <= dy1
                clear = x >= rx1 or x + w <= rx0 or y >= ry1 or y + h <= ry0
                if inside and clear:
                    cv2.moveWindow(PREVIEW_WINDOW, int(x), int(y))
                    return w
        log.warning("No room for the preview window outside the captured screen area; it may capture "
                    "itself. Use a second monitor or set ui.preview: false.")
        return width

    def _show_preview(self, frame, result: Optional[FrameResult]) -> None:
        alert = time.monotonic() < self._alert_until
        color = (0, 0, 255) if self.paused or alert else ((0, 200, 0) if self.mode == "auto" else (0, 220, 255))
        img = draw_overlay(frame, self.pipeline, result, self._alert_text if alert else self.status_text(), color)
        if not getattr(self, "_preview_w", None):
            cv2.namedWindow(PREVIEW_WINDOW, cv2.WINDOW_AUTOSIZE)
            self._preview_w = self._place_preview(frame.shape)
        w = self._preview_w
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
                self._last_frame_t = t
                self._drain_click_results(t)
                result = self.pipeline.process(frame, t, self.paused)
                self.proc_ms = result.process_ms if not self.proc_ms else 0.9 * self.proc_ms + 0.1 * result.process_ms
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
            if self.best_writer:
                self.best_writer.close()
            if self._listener:
                self._listener.stop()
            if self._tray:
                self._tray.stop()
            if self.cfg.ui.preview:
                cv2.destroyAllWindows()
            summary = {"kind": "stop", "frames": frames, "ms_per_frame": round(self.proc_ms, 1), **self.counts}
            deb = self.pipeline.deblurrer
            if deb is not None:
                summary["deblur_rescued"] = deb.rescued
                summary["blur_px"] = deb.estimated_length
            self.logger.write(summary)
            self.logger.close()
            log.info("Stopped: %s", summary)
        return summary
