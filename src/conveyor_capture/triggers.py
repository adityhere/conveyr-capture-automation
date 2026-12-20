"""Ways to press the conveyor software's capture button.

uia      click the on-screen button through Windows UI Automation (best: no focus needed)
key      send the key the wireless button sends (conveyor software must have focus)
mouse    click a screen position (last resort)
command  run a program (for a future API / command-line integration)
log_only do nothing; used for testing and shadow trials
"""

from __future__ import annotations

import logging
import queue
import subprocess
import threading
import time
from abc import ABC, abstractmethod
from typing import Callable, Optional

from conveyor_capture.config import TriggerConfig
from conveyor_capture.keyspec import parse_key_spec, to_pynput

log = logging.getLogger(__name__)


class Trigger(ABC):
    name = "trigger"

    @abstractmethod
    def fire(self) -> None:
        """Press the capture button once. Raises on failure."""

    def close(self) -> None:
        pass


class LogOnlyTrigger(Trigger):
    name = "log_only"

    def __init__(self):
        self.count = 0

    def fire(self) -> None:
        self.count += 1


class KeyTrigger(Trigger):
    name = "key"

    def __init__(self, cfg: TriggerConfig):
        self.cfg = cfg
        self.spec = parse_key_spec(cfg.key)
        from pynput.keyboard import Controller

        self.kb = Controller()
        self.mods, self.key = to_pynput(self.spec)

    def fire(self) -> None:
        if self.cfg.window_title_re and self.cfg.focus_window:
            from conveyor_capture.winutil import focus_window

            focus_window(self.cfg.window_title_re)
            time.sleep(0.03)
        for m in self.mods:
            self.kb.press(m)
        try:
            self.kb.press(self.key)
            self.kb.release(self.key)
        finally:
            for m in reversed(self.mods):
                self.kb.release(m)


class UiaTrigger(Trigger):
    name = "uia"

    def __init__(self, cfg: TriggerConfig):
        from conveyor_capture.winutil import require_windows

        require_windows("The uia trigger")
        self.cfg = cfg
        self._button = None

    def _find_button(self):
        from conveyor_capture.winutil import find_window

        win = find_window(self.cfg.window_title_re, backend=self.cfg.uia_backend)
        criteria = {"control_type": self.cfg.button_control_type} if self.cfg.uia_backend == "uia" else {}
        if self.cfg.button_auto_id:
            criteria["auto_id"] = self.cfg.button_auto_id
        if self.cfg.button_title:
            criteria["title"] = self.cfg.button_title
        return win.child_window(**criteria).wrapper_object()

    def fire(self) -> None:
        for attempt in (1, 2):
            try:
                if self._button is None:
                    self._button = self._find_button()
                if hasattr(self._button, "invoke"):
                    self._button.invoke()
                else:
                    self._button.click()
                return
            except Exception:
                # The window may have been restarted; look the button up again once.
                self._button = None
                if attempt == 2:
                    raise


class MouseTrigger(Trigger):
    name = "mouse"

    def __init__(self, cfg: TriggerConfig):
        from pynput.mouse import Button, Controller

        self.cfg = cfg
        self.mouse = Controller()
        self.button = Button.left

    def fire(self) -> None:
        x, y = self.cfg.click_x, self.cfg.click_y
        if self.cfg.window_title_re:
            from conveyor_capture.winutil import window_rect

            rect = window_rect(self.cfg.window_title_re)
            if rect is None:
                raise RuntimeError(f"Window {self.cfg.window_title_re!r} is not open")
            x, y = rect[0] + x, rect[1] + y
        old = self.mouse.position
        self.mouse.position = (x, y)
        self.mouse.click(self.button)
        self.mouse.position = old


class CommandTrigger(Trigger):
    name = "command"

    def __init__(self, cfg: TriggerConfig):
        self.cmd = [str(c) for c in cfg.command]

    def fire(self) -> None:
        subprocess.Popen(self.cmd)


def build_trigger(cfg: TriggerConfig) -> Trigger:
    method = cfg.method
    if method == "log_only":
        return LogOnlyTrigger()
    if method == "key":
        return KeyTrigger(cfg)
    if method == "uia":
        return UiaTrigger(cfg)
    if method == "mouse":
        return MouseTrigger(cfg)
    if method == "command":
        return CommandTrigger(cfg)
    raise ValueError(f"Unknown trigger method {method!r}")


class TriggerWorker:
    """Fires the trigger on its own thread so slow UI calls never stall detection."""

    def __init__(self, trigger: Trigger, delay_ms: int = 0,
                 on_result: Optional[Callable[[dict], None]] = None):
        self.trigger = trigger
        self.delay = max(0, delay_ms) / 1000.0
        self.on_result = on_result
        self._q: queue.Queue = queue.Queue()
        self._thread = threading.Thread(target=self._run, name="trigger", daemon=True)
        self.last_fire_time: Optional[float] = None
        self._thread.start()

    def submit(self, detected_at: float, context: dict) -> None:
        self._q.put((detected_at, context))

    def _run(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                return
            detected_at, context = item
            wait = detected_at + self.delay - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            result = dict(context)
            started = time.monotonic()
            try:
                self.trigger.fire()
                result["fired"] = True
            except Exception as exc:
                log.error("Capture trigger (%s) failed: %s", self.trigger.name, exc)
                result["fired"] = False
                result["error"] = str(exc)
            self.last_fire_time = time.monotonic()
            result["latency_ms"] = round((self.last_fire_time - detected_at) * 1000, 1)
            result["fire_ms"] = round((self.last_fire_time - started) * 1000, 1)
            if self.on_result:
                try:
                    self.on_result(result)
                except Exception:
                    log.exception("Trigger result handler failed")

    def close(self) -> None:
        self._q.put(None)
        self._thread.join(timeout=2)
        self.trigger.close()
