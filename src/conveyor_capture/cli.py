"""Command line: conveyor-capture <command> [options]."""

from __future__ import annotations

import argparse
import logging
import logging.handlers
import os
import sys
from pathlib import Path
from typing import Optional

from conveyor_capture import __version__
from conveyor_capture.config import ConfigError, load_config

DEFAULT_CONFIG_ENV = "CONVEYOR_CAPTURE_CONFIG"


def _default_config() -> Optional[str]:
    if os.environ.get(DEFAULT_CONFIG_ENV):
        return os.environ[DEFAULT_CONFIG_ENV]
    candidates = [Path("config.yaml")]
    if sys.platform == "win32" and os.environ.get("PROGRAMDATA"):
        candidates.append(Path(os.environ["PROGRAMDATA"]) / "ConveyorCapture" / "config.yaml")
    for c in candidates:
        if c.exists():
            return str(c)
    return None


def _setup_logging(level: str, log_dir: Optional[Path]) -> None:
    root = logging.getLogger()
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    # A windowed (no console) build has no stderr: log to the file only.
    has_console = sys.stderr is not None
    if has_console and not any(isinstance(h, logging.StreamHandler) for h in root.handlers):
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        root.addHandler(sh)
    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)
        fh = logging.handlers.RotatingFileHandler(log_dir / "app.log", maxBytes=5_000_000,
                                                  backupCount=5, encoding="utf-8")
        fh.setFormatter(fmt)
        root.addHandler(fh)


def _report_fatal(message: str) -> None:
    """Show a startup error: on the console, or in a message box for the windowed build."""
    if sys.stderr is not None:
        print(message, file=sys.stderr)
    elif sys.platform == "win32":
        import ctypes

        ctypes.windll.user32.MessageBoxW(None, message, "Conveyor Capture", 0x10)


COMMANDS = ("run", "replay", "calibrate", "probe-key", "list-cameras", "list-windows",
            "inspect-window", "find-button", "test-trigger", "selftest")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="conveyor-capture",
                                description="Automatic capture trigger for conveyor barcode labels.")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    p.add_argument("-c", "--config", help="config file (default: ./config.yaml, then "
                   "%%PROGRAMDATA%%\\ConveyorCapture\\config.yaml, or $CONVEYOR_CAPTURE_CONFIG)")
    sub = p.add_subparsers(dest="command")

    run = sub.add_parser("run", help="watch the conveyor and trigger captures (default)")
    run.add_argument("--auto", action="store_true", help="press the capture button (overrides mode)")
    run.add_argument("--shadow", action="store_true", help="log only, never press (overrides mode)")
    run.add_argument("--no-preview", action="store_true", help="no preview window")
    run.add_argument("--tray", action="store_true", help="show a tray icon")

    rp = sub.add_parser("replay", help="run detection on a recorded video (shadow mode) to tune settings")
    rp.add_argument("video")
    rp.add_argument("--fast", action="store_true", help="process as fast as possible, not real time")
    rp.add_argument("--no-preview", action="store_true")

    sub.add_parser("calibrate", help="draw the capture zone and trigger line")
    sub.add_parser("probe-key", help="show which key the wireless button sends")
    sub.add_parser("list-cameras", help="list webcams that can be opened")
    sub.add_parser("list-windows", help="list open window titles (Windows)")
    iw = sub.add_parser("inspect-window", help="print a window's controls to find the capture button")
    iw.add_argument("title_re", help="regex for the window title")
    iw.add_argument("--backend", default="uia", choices=["uia", "win32"])
    iw.add_argument("--depth", type=int, default=None)
    fb = sub.add_parser("find-button", help="list buttons with a given name in a window (for button_index)")
    fb.add_argument("title_re", help="regex for the window title, e.g. \".*RECOCR.*\"")
    fb.add_argument("name", help="button text, e.g. \"Scan sticker\"")
    fb.add_argument("--backend", default="uia", choices=["uia", "win32"])
    sub.add_parser("test-trigger", help="press the capture button once with the configured method")
    sub.add_parser("selftest", help="check the install with a synthetic conveyor (no camera needed)")
    return p


def main(argv: Optional[list] = None) -> int:
    """Run a command; any error ends in a short message instead of a technical traceback."""
    try:
        return _main(argv)
    except Exception as exc:
        logging.getLogger(__name__).debug("Details", exc_info=True)
        _report_fatal(f"Error: {exc}")
        return 1


def _main(argv: Optional[list] = None) -> int:
    args = build_parser().parse_args(argv)
    command = args.command or "run"

    # Commands that need no config.
    if command in ("probe-key", "list-cameras", "list-windows", "inspect-window", "find-button", "selftest"):
        _setup_logging("WARNING" if command == "selftest" else "INFO", None)
        from conveyor_capture import tools

        if command == "probe-key":
            return tools.probe_key()
        if command == "list-cameras":
            return tools.list_cameras()
        if command == "list-windows":
            return tools.list_windows()
        if command == "inspect-window":
            return tools.inspect_window(args.title_re, args.backend, args.depth)
        if command == "find-button":
            return tools.find_button(args.title_re, args.name, args.backend)
        return tools.selftest()

    overrides: dict = {}
    if command == "run":
        if args.auto and args.shadow:
            print("Use either --auto or --shadow, not both", file=sys.stderr)
            return 2
        if args.auto:
            overrides["mode"] = "auto"
        if args.shadow:
            overrides["mode"] = "shadow"
        if args.no_preview:
            overrides.setdefault("ui", {})["preview"] = False
        if args.tray:
            overrides.setdefault("ui", {})["tray"] = True
    elif command == "replay":
        overrides = {"mode": "shadow",
                     "source": {"type": "video", "video": {"path": args.video, "realtime": not args.fast}}}
        if args.no_preview:
            overrides["ui"] = {"preview": False}

    config_path = args.config or _default_config()
    if sys.stderr is not None:
        logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        # Calibration must see the whole window/screen, not just the previous zone.
        cfg = load_config(config_path, overrides, screen_crop=(command != "calibrate"))
    except (ConfigError, ValueError) as exc:
        _report_fatal(f"Config error: {exc}")
        return 2
    logging.getLogger().handlers.clear()
    _setup_logging(cfg.logging.level, cfg.resolve_path(cfg.logging.dir))
    if config_path is None:
        logging.getLogger(__name__).warning("No config file found; using defaults")

    if command == "calibrate":
        from conveyor_capture.calibrate import calibrate

        return 0 if calibrate(cfg) else 1
    if command == "test-trigger":
        from conveyor_capture import tools

        return tools.test_trigger(cfg)

    from conveyor_capture.app import App

    try:
        app = App(cfg)
        app.run()
    except Exception as exc:
        # e.g. the camera cannot be opened. The windowed build shows this in a message box.
        logging.getLogger(__name__).error("Cannot run: %s", exc)
        _report_fatal(f"Conveyor Capture stopped: {exc}\n\nConfig: {config_path or 'defaults'}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
