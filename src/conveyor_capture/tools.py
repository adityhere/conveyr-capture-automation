"""Discovery and test tools for setting up a new conveyor PC."""

from __future__ import annotations

import sys
import time

import cv2

from conveyor_capture.config import Config, load_config
from conveyor_capture.keyspec import describe_pynput_key


def probe_key(seconds: float = 30.0) -> int:
    """Print every key pressed, to find out what the wireless button sends."""
    try:
        from pynput import keyboard
    except Exception as exc:
        print(f"Cannot listen to the keyboard here: {exc}")
        return 1
    print(f"Press the wireless capture button a few times (listening for {seconds:.0f} s, Esc to stop).")
    seen: dict = {}

    def on_press(key):
        spec = describe_pynput_key(key)
        seen[spec] = seen.get(spec, 0) + 1
        print(f"  key: {spec!r}   -> config: trigger.key: \"{spec}\"")
        if key == keyboard.Key.esc:
            return False

    with keyboard.Listener(on_press=on_press) as listener:
        listener.join(seconds)
    if not seen:
        print("No key seen. The button may not act as a keyboard; note its make and model.")
    return 0


def list_cameras(max_index: int = 6) -> int:
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    found = 0
    for i in range(max_index):
        cap = cv2.VideoCapture(i, backend)
        if not cap.isOpened():
            continue
        ok, frame = cap.read()
        if ok:
            found += 1
            print(f"camera {i}: {frame.shape[1]}x{frame.shape[0]} @ {cap.get(cv2.CAP_PROP_FPS):.0f} fps")
        else:
            print(f"camera {i}: opens but gives no picture (in use by another program?)")
        cap.release()
    if not found:
        print("No camera could be opened. If the conveyor software holds the webcam, use source.type: screen.")
    return 0


def list_windows() -> int:
    from conveyor_capture.winutil import list_windows as _lw

    for title in _lw():
        print(title)
    return 0


def inspect_window(title_re: str, backend: str = "uia", depth=None) -> int:
    from conveyor_capture.winutil import print_controls

    print_controls(title_re, backend, depth)
    print("\nLook for the capture button above, then set trigger.button_title or trigger.button_auto_id.")
    return 0


def find_button(title_re: str, name: str, backend: str = "uia") -> int:
    """List the buttons with this name in the window, with the number to use as button_index."""
    from conveyor_capture.winutil import find_buttons

    buttons = find_buttons(title_re, name, backend)
    if not buttons:
        print(f"No button named {name!r}. Is the dialog open? Try `conveyor-capture inspect-window`.")
        return 1
    print(f"{len(buttons)} button(s) named {name!r}:")
    for i, b in enumerate(buttons):
        r = b.rectangle()
        state = ("visible" if b.is_visible() else "hidden") + (", enabled" if b.is_enabled() else ", disabled")
        print(f"  button_index: {i}   at x={r.left} y={r.top} size {r.width()}x{r.height()}   {state}")
    if len(buttons) > 1:
        print("\nSet trigger.button_index to the one inside the dialog (usually the visible one that is"
              " lower on the screen), then check with `conveyor-capture test-trigger`.")
    return 0


def test_trigger(cfg: Config, countdown: float = 3.0) -> int:
    from conveyor_capture.triggers import build_trigger

    trigger = build_trigger(cfg.trigger)
    print(f"Pressing the capture button with method '{trigger.name}' in {countdown:.0f} s...")
    time.sleep(countdown)
    t0 = time.perf_counter()
    trigger.fire()
    print(f"Done in {(time.perf_counter() - t0) * 1000:.0f} ms. Check that the conveyor software took a photo.")
    return 0


def selftest(verbose: bool = True) -> int:
    """Run the full pipeline on a synthetic conveyor and check one capture per carton."""
    import tempfile

    from conveyor_capture.app import App
    from conveyor_capture.simulate import DEMO_CARTONS, SyntheticSource
    from conveyor_capture.triggers import LogOnlyTrigger

    with tempfile.TemporaryDirectory() as tmp:
        cfg = load_config(None, {
            "mode": "auto", "calibration_file": None,
            "logging": {"dir": tmp, "snapshots": False},
            "ui": {"preview": False, "tray": False},
            "trigger": {"method": "log_only"},
        })
        trigger = LogOnlyTrigger()
        app = App(cfg, source=SyntheticSource(DEMO_CARTONS), trigger=trigger)
        summary = app.run()
    ok = trigger.count == len(DEMO_CARTONS) and summary["suppressed"] == 0
    if verbose:
        print(f"Synthetic cartons: {len(DEMO_CARTONS)}, captures fired: {trigger.count}, "
              f"suppressed: {summary['suppressed']}, late: {summary['late']}")
        print("SELFTEST PASSED" if ok else "SELFTEST FAILED")
    return 0 if ok else 1
