"""Windows helpers built on pywinauto. Imported lazily: only needed on the conveyor PC."""

from __future__ import annotations

import logging
import sys
from typing import Optional

log = logging.getLogger(__name__)


class WindowNotFound(RuntimeError):
    pass


def require_windows(feature: str) -> None:
    if sys.platform != "win32":
        raise RuntimeError(f"{feature} works only on Windows")


def find_window(title_re: str, backend: str = "uia"):
    """Return a pywinauto window wrapper for the first visible top-level window matching title_re."""
    require_windows("Finding the conveyor software window")
    from pywinauto import Desktop
    from pywinauto.findwindows import ElementNotFoundError

    try:
        spec = Desktop(backend=backend).window(title_re=title_re, visible_only=True, found_index=0)
        return spec.wrapper_object()
    except ElementNotFoundError:
        raise WindowNotFound(f"No window with a title matching {title_re!r}") from None


def window_rect(title_re: str) -> Optional[tuple]:
    """(left, top, width, height) of the window on screen, or None if it is not open."""
    try:
        r = find_window(title_re, backend="win32").rectangle()
    except WindowNotFound:
        return None
    return (r.left, r.top, r.width(), r.height())


def focus_window(title_re: str) -> None:
    win = find_window(title_re, backend="win32")
    if win.is_minimized():
        win.restore()
    win.set_focus()


def list_windows() -> list[str]:
    require_windows("Listing windows")
    from pywinauto import Desktop

    titles = []
    for w in Desktop(backend="uia").windows(visible_only=True):
        title = w.window_text()
        if title:
            titles.append(title)
    return titles


def print_controls(title_re: str, backend: str = "uia", depth: Optional[int] = None) -> None:
    """Print the window's control tree, to find the capture button's title or automation id."""
    require_windows("Inspecting a window")
    from pywinauto import Desktop

    spec = Desktop(backend=backend).window(title_re=title_re, visible_only=True, found_index=0)
    spec.print_control_identifiers(depth=depth)


def find_buttons(title_re: str, name: Optional[str] = None, backend: str = "uia",
                 control_type: str = "Button") -> list:
    """All buttons in the window whose name equals `name` (case-insensitive), in tree order.

    Works for web pages in Edge/Chrome too: the browser exposes page buttons to UI Automation.
    """
    win = find_window(title_re, backend=backend)
    elems = win.descendants(control_type=control_type) if backend == "uia" else win.descendants()
    if name is None:
        return elems
    want = name.strip().lower()
    return [e for e in elems if (e.window_text() or "").strip().lower() == want]
