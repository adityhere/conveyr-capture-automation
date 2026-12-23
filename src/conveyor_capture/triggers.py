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
from functools import partial
from typing import Callable, Optional

from conveyor_capture.config import TriggerConfig
from conveyor_capture.keyspec import parse_key_spec, to_pynput

log = logging.getLogger(__name__)


class NotPressed(RuntimeError):
    """The press failed before anything was pressed, so trying again cannot capture twice."""


class Trigger(ABC):
    name = "trigger"

    @abstractmethod
    def fire(self) -> None:
        """Press the capture button once. Raises NotPressed if it certainly was not pressed, any
        other exception if that is unknown."""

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

            try:
                focus_window(self.cfg.window_title_re)
            except Exception as exc:
                raise NotPressed(f"cannot bring the window to the front: {exc}") from exc
            time.sleep(0.03)
        for m in self.mods:
            self.kb.press(m)
        try:
            self.kb.press(self.key)
            self.kb.release(self.key)
        finally:
            for m in reversed(self.mods):
                self.kb.release(m)


def select_button(candidates: list, title: Optional[str], auto_id: Optional[str],
                  index: Optional[int]):
    """Pick the button to press from UI Automation elements (pure logic, testable).

    Raises with a clear message when there is no match, or several and no index was set.
    """
    def name_of(e):
        return (e.window_text() or "").strip().lower()

    def auto_id_of(e):
        return getattr(e.element_info, "automation_id", None)

    found = [e for e in candidates
             if (not title or name_of(e) == title.strip().lower())
             and (not auto_id or auto_id_of(e) == auto_id)]
    label = title or auto_id
    if not found:
        raise RuntimeError(f"No button {label!r} found (is the window or dialog open?)")
    if index is not None:
        if index >= len(found):
            raise RuntimeError(f"Only {len(found)} button(s) {label!r} now, so trigger.button_index {index} "
                               "is not available (is the dialog closed?)")
        return found[index]
    if len(found) > 1:
        raise RuntimeError(f"{len(found)} buttons named {label!r}: set trigger.button_index "
                           "(run `conveyor-capture find-button` to see them)")
    return found[0]


def button_near_picture(button: tuple, picture: dict) -> bool:
    """Is the button (left, top, right, bottom) on, beside or just under the camera picture
    (dict with left, top, width, height)? Camera windows often have black bars beside the
    picture, with the button under one of them."""
    cx, cy = (button[0] + button[2]) / 2, (button[1] + button[3]) / 2
    left, top = picture["left"], picture["top"]
    right, bottom = left + picture["width"], top + picture["height"]
    side = 0.25 * picture["width"]
    return left - side <= cx <= right + side and top <= cy <= bottom + 0.4 * picture["height"]


class UiaTrigger(Trigger):
    name = "uia"

    def __init__(self, cfg: TriggerConfig):
        from conveyor_capture.winutil import require_windows

        require_windows("The uia trigger")
        self.cfg = cfg
        self._button = None
        # Set by the app in screen mode: returns the screen area of the camera picture.
        self.picture_rect: Optional[Callable[[], Optional[dict]]] = None
        # Set for each press: a last look, after the button was found (finding it takes a moment).
        self.last_check: Optional[Callable[[], Optional[str]]] = None

    def _find_button(self):
        from conveyor_capture.winutil import find_window

        win = find_window(self.cfg.window_title_re, backend=self.cfg.uia_backend)
        if self.cfg.uia_backend == "uia":
            candidates = win.descendants(control_type=self.cfg.button_control_type)
        else:
            candidates = win.descendants()
        return select_button(candidates, self.cfg.button_title, self.cfg.button_auto_id, self.cfg.button_index)

    def _ready_button(self):
        """Find the button and check that it is the right one and can be pressed."""
        for attempt in (1, 2):
            try:
                if self._button is None:
                    self._button = self._find_button()
                # A web page may hide or rebuild its dialog between captures: never press a
                # button that is no longer on screen.
                if not self._button.is_visible() or not self._button.is_enabled():
                    raise RuntimeError("the button is not visible or not enabled")
                picture = self.picture_rect() if self.picture_rect else None
                if picture and self.cfg.button_near_picture:
                    r = self._button.rectangle()
                    if not button_near_picture((r.left, r.top, r.right, r.bottom), picture):
                        raise RuntimeError("the button is not near the camera picture (camera window "
                                           "closed?); not pressed")
                return self._button
            except Exception as exc:
                # The window or page may have changed; look the button up again once.
                self._button = None
                if attempt == 2:
                    raise NotPressed(str(exc)) from exc

    def fire(self) -> None:
        button = self._ready_button()
        reason = self.last_check() if self.last_check else None
        if reason:  # e.g. the camera window was closed: never press the page's own button then
            raise NotPressed(f"cancelled: {reason}")
        try:
            # Press exactly once: an error here can come after the page already reacted.
            if hasattr(button, "invoke"):
                button.invoke()
            else:
                button.click()
        except Exception:
            self._button = None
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
                raise NotPressed(f"Window {self.cfg.window_title_re!r} is not open")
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
                 on_result: Optional[Callable[[dict], None]] = None,
                 guard: Optional[Callable[[dict], Optional[str]]] = None):
        """guard(context) is called just before pressing; a returned text cancels the press."""
        self.guard = guard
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
                reason = self.guard(context) if self.guard else None
                if reason:
                    raise NotPressed(f"cancelled: {reason}")
                if isinstance(self.trigger, UiaTrigger):
                    self.trigger.last_check = partial(self.guard, context) if self.guard else None
                self.trigger.fire()
                result["fired"] = True
            except Exception as exc:
                log.error("Capture trigger (%s) failed: %s", self.trigger.name, exc)
                result["fired"] = False
                result["error"] = str(exc)
                result["not_pressed"] = isinstance(exc, NotPressed)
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
