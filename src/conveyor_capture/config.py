"""Configuration: one YAML file per conveyor line, plus an optional calibration file.

The calibration file (written by ``conveyor-capture calibrate``) holds only the
``zone`` section and is merged over the main config, so recalibrating never
rewrites the hand-edited config or loses its comments.
"""

from __future__ import annotations

import dataclasses
import logging
import re
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml

log = logging.getLogger(__name__)

DIRECTIONS = ("left_to_right", "right_to_left", "top_to_bottom", "bottom_to_top")
SOURCE_TYPES = ("camera", "screen", "video")
TRIGGER_METHODS = ("uia", "key", "mouse", "command", "log_only")
TRIGGER_MODES = ("line", "readable")
MODES = ("shadow", "auto")


class ConfigError(ValueError):
    pass


@dataclass
class CameraConfig:
    index: int = 0
    # dshow is the most dependable backend on Windows; ignored elsewhere.
    backend: str = "dshow"
    width: int = 1920
    height: int = 1080
    fps: int = 30
    # Most USB webcams only deliver 1080p at a usable frame rate in MJPG.
    fourcc: Optional[str] = "MJPG"
    autofocus: Optional[bool] = None
    focus: Optional[float] = None
    auto_exposure: Optional[bool] = None
    exposure: Optional[float] = None


@dataclass
class ScreenConfig:
    # Regex for the conveyor software's window title. When set, ``region`` is
    # relative to that window and follows it if the window moves.
    window_title_re: Optional[str] = None
    # [x, y, width, height] of the live preview. None = whole window / monitor.
    region: Optional[list] = None
    monitor: int = 1
    fps: int = 20
    # After calibration, grab only the zone instead of the whole window/screen.
    # Much faster; recalibrate if the window is resized.
    crop_to_zone: bool = True
    # Only allow captures while the picture is live (a camera picture changes slightly in
    # every frame; a still image, e.g. a scanned sticker shown on the page, does not).
    live_check: bool = True
    live_min_changed: float = 0.05   # fraction of pixels that must change between frames


@dataclass
class VideoConfig:
    path: Optional[str] = None
    realtime: bool = True
    loop: bool = False


@dataclass
class SourceConfig:
    type: str = "camera"
    camera: CameraConfig = field(default_factory=CameraConfig)
    screen: ScreenConfig = field(default_factory=ScreenConfig)
    video: VideoConfig = field(default_factory=VideoConfig)


@dataclass
class ZoneConfig:
    # [x, y, width, height] in frame pixels. None = whole frame.
    rect: Optional[list] = None
    direction: str = "left_to_right"
    # Position of the trigger line inside the zone, 0.0 = entry edge, 1.0 = exit edge.
    trigger_line: float = 0.5
    # A label first seen further than this past the line is treated as a
    # re-acquired label (already captured) and is not triggered.
    late_margin: float = 0.15
    # line:     capture when a label crosses the trigger line (moving belt).
    # readable: capture when all barcodes on a label are read ("all green") for a
    #           few frames in a row - for labels placed under the camera or held
    #           still. Settings in the readable section.
    trigger_mode: str = "line"


@dataclass
class ReadableConfig:
    # Capture only when at least this many barcodes on the label are read in the
    # same frame. Set it to the number of barcodes on your labels.
    min_barcodes: int = 2
    # No barcode of the label may be unreadable (red) in that frame.
    require_all: bool = True
    # The whole label must be inside the zone (not cut off at an edge).
    require_inside: bool = True
    # Frames in a row the label must meet the conditions (steady, not moving).
    stable_frames: int = 3
    # Barcode prefixes that must have been read, e.g. ["P", "Q"].
    required_prefixes: list = field(default_factory=list)
    # Seconds after a capture during which nothing is captured, so the operator can
    # change to the next label (e.g. the second sticker on the same material). A label
    # that becomes readable during the cooldown is not lost: it is captured as soon as
    # the cooldown ends, if it is still readable then.
    cooldown_s: float = 3.0
    # Observe, then capture at the best moment: for observe_s seconds after the label is
    # first all green, record its best frame (most barcodes green, then sharpest). After that,
    # capture the first live frame that is all green, has as many green barcodes as the best
    # frame, is at least match_ratio as sharp, and is steady. 0 = capture at once.
    observe_s: float = 4.0
    match_ratio: float = 0.95
    # Largest movement of the label between two frames (pixels) that still counts as steady.
    steady_px: float = 3.0
    # ...and it must have been steady for this many frames in a row, because the photo is taken a
    # moment after the click.
    steady_frames: int = 3
    # A barcode value is accepted only after this many identical reads.
    confirm_reads: int = 3
    # Alert the operator when a label could not be captured this long after its observe phase, then
    # watch it afresh (light or focus may have changed). 0 = never.
    max_wait_s: float = 15.0
    # Once the live picture has shown no barcode for this long, forget the captured labels, so the
    # next label counts as a new item even if its barcodes are identical. 0 = never.
    rearm_gap_s: float = 2.0
    # Capture every label observe_s after it is first seen, whatever its quality: barcodes unread,
    # not sharp, moving, or already captured before. Once each time a label is shown. False = wait
    # for a frame as good as the best one and never capture the same label twice.
    force_capture: bool = True


@dataclass
class DetectionConfig:
    formats: list = field(default_factory=lambda: ["Code128", "Code39"])
    # Optional format checks: {prefix: pattern}. A value that starts with the prefix but does not
    # match the whole pattern is treated as unread, e.g. {"Q": "Q[0-9]+"}.
    value_rules: dict = field(default_factory=dict)
    try_rotate: bool = True
    try_downscale: bool = True
    # Also look for light-on-dark barcodes (rare on labels; doubles decoding time).
    try_invert: bool = False
    # Upscale factor before decoding. Use 1.5-2.0 for a small screen preview.
    scale: float = 1.0
    # Also use OpenCV's detector to find barcodes too blurred to decode.
    detect_undecoded: bool = True
    # Turn tilted barcodes upright before reading them (labels at any angle, e.g. on round
    # reels). Needs detect_undecoded.
    straighten: bool = True
    straighten_budget_ms: float = 60.0  # per frame
    # Barcodes closer than gap_factor x barcode height belong to one label.
    group_gap_factor: float = 1.5
    # Frames a label must be seen in before it can trigger.
    min_frames: int = 2
    # Largest move between frames, as a fraction of the zone diagonal.
    max_jump: float = 0.2
    # Seconds a label may go unseen before its track ends.
    track_timeout: float = 0.7


@dataclass
class DeblurConfig:
    # Second attempt on barcodes that are found but too blurred to decode:
    # sharpening, then motion deblurring along the belt direction.
    # Needs detection.detect_undecoded: true (that is how blurred barcodes are found).
    enabled: bool = True
    min_length: int = 2
    max_length: int = 24          # longest motion smear (px) to try
    noise_levels: list = field(default_factory=lambda: [0.003, 0.01, 0.03])
    time_budget_ms: float = 20.0  # per frame; the search continues on the next frames
    max_regions: int = 6          # blurred barcodes tried per frame


@dataclass
class BestImageConfig:
    # Score every frame of each label (barcodes decoded, fully in view, sharpness,
    # centred) and keep the best one. Saved when the label leaves the view.
    enabled: bool = True
    save: bool = True             # save into <logging.dir>/best/<date>/ for comparison
    crop: str = "label"           # label | zone | full
    crop_margin: float = 0.4      # extra space around the label, fraction of its size
    deblurred_copy: bool = True   # also save a deblurred copy if some barcodes did not decode
    format: str = "jpg"           # jpg | png
    quality: int = 95
    target_pos: float = 0.5       # preferred label position in the zone (0 entry - 1 exit)
    # Folder the OCR application watches. When set, the best image of every captured
    # label is ALSO delivered there - only in auto mode, never in shadow mode or paused.
    output_dir: Optional[str] = None
    deliver: str = "original"     # original | deblurred | auto (deblurred only if it decodes more)
    sidecar_json: bool = False    # write <image>.json with the barcode values next to it


@dataclass
class DedupeConfig:
    # Barcode prefixes that are unique per carton (e.g. "S" serial, "1T" lot).
    # When set, a label sharing such a value with a capture in the last
    # window_s seconds is not captured again. Never list the part number
    # prefix: consecutive cartons often carry the same part number.
    unique_prefixes: list = field(default_factory=list)
    window_s: float = 10.0
    # Never fire twice within this many milliseconds.
    min_interval_ms: int = 300


@dataclass
class TriggerConfig:
    method: str = "log_only"
    window_title_re: Optional[str] = None
    delay_ms: int = 0
    # key method: key the wireless button sends, e.g. "enter", "f5",
    # "page_down", "ctrl+shift+c", "vk:0x22".
    key: str = "enter"
    focus_window: bool = True
    # uia method: how to find the capture button.
    uia_backend: str = "uia"
    button_title: Optional[str] = None
    button_auto_id: Optional[str] = None
    button_control_type: str = "Button"
    # Which match to press when several buttons have the same name (0 = first), e.g. a
    # web page with a "Scan sticker" button behind a dialog with another one.
    # Find the number with `conveyor-capture find-button`.
    button_index: Optional[int] = None
    # Screen mode: only press a button that sits under (or on) the captured camera picture,
    # i.e. the one inside the camera window, never a same-named button elsewhere on the page.
    button_near_picture: bool = True
    # mouse method: click position, relative to the window when window_title_re is set.
    click_x: Optional[int] = None
    click_y: Optional[int] = None
    # command method: program and arguments to run.
    command: Optional[list] = None


@dataclass
class ManualConfig:
    # Listen for the wireless button so a manual press counts as the capture
    # for the label in view (prevents a second, automatic capture).
    listen: bool = False
    # Key the wireless button sends; defaults to trigger.key.
    key: Optional[str] = None


@dataclass
class ParsingConfig:
    # Split values like "Q500" into fields using ANSI MH10.8.2 data identifiers.
    enabled: bool = True
    identifiers: dict = field(
        default_factory=lambda: {
            "P": "part",
            "1P": "supplier_part",
            "Q": "quantity",
            "1T": "lot",
            "S": "serial",
            "9D": "date_code",
            "10D": "date_code",
            "4L": "country",
            "V": "supplier",
            "K": "po",
        }
    )


@dataclass
class LoggingConfig:
    dir: str = "logs"
    snapshots: bool = True
    snapshot_quality: int = 80
    # Delete photos (snapshots/ and best/) older than this many days; 0 = keep forever.
    # The event logs are small and are never deleted.
    keep_photos_days: int = 30
    level: str = "INFO"
    # Optional central server: every event is POSTed there as JSON.
    central_url: Optional[str] = None
    central_timeout_s: float = 3.0


@dataclass
class UiConfig:
    preview: bool = True
    preview_width: int = 960
    tray: bool = False
    # Beep when a label was missed, timed out, or its photo may be bad.
    alert_sound: bool = True


@dataclass
class Config:
    line_id: str = "line-1"
    # shadow: detect and log only. auto: press the capture button.
    mode: str = "shadow"
    calibration_file: Optional[str] = "calibration.yaml"
    source: SourceConfig = field(default_factory=SourceConfig)
    zone: ZoneConfig = field(default_factory=ZoneConfig)
    readable: ReadableConfig = field(default_factory=ReadableConfig)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    deblur: DeblurConfig = field(default_factory=DeblurConfig)
    best_image: BestImageConfig = field(default_factory=BestImageConfig)
    dedupe: DedupeConfig = field(default_factory=DedupeConfig)
    trigger: TriggerConfig = field(default_factory=TriggerConfig)
    manual: ManualConfig = field(default_factory=ManualConfig)
    parsing: ParsingConfig = field(default_factory=ParsingConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    ui: UiConfig = field(default_factory=UiConfig)

    # Not part of the YAML: where the config was loaded from.
    base_dir: Path = field(default=Path("."), repr=False, compare=False)

    def resolve_path(self, p: str) -> Path:
        path = Path(p).expanduser()
        return path if path.is_absolute() else (self.base_dir / path)

    @property
    def calibration_path(self) -> Optional[Path]:
        return self.resolve_path(self.calibration_file) if self.calibration_file else None


def _build(cls, data: Any, where: str):
    if data is None:
        return cls()
    if not isinstance(data, dict):
        raise ConfigError(f"{where or 'config'} must be a mapping, got {type(data).__name__}")
    hints = typing.get_type_hints(cls)
    known = {f.name: f for f in dataclasses.fields(cls) if f.name != "base_dir"}
    kwargs = {}
    for key, value in data.items():
        if key not in known:
            log.warning("Unknown config key %s%s (ignored)", f"{where}." if where else "", key)
            continue
        hint = hints[key]
        if dataclasses.is_dataclass(hint):
            kwargs[key] = _build(hint, value, f"{where}.{key}" if where else key)
        else:
            kwargs[key] = value
    return cls(**kwargs)


def _merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def validate(cfg: Config) -> None:
    def check(cond, msg):
        if not cond:
            raise ConfigError(msg)

    check(cfg.mode in MODES, f"mode must be one of {MODES}")
    check(cfg.source.type in SOURCE_TYPES, f"source.type must be one of {SOURCE_TYPES}")
    check(cfg.trigger.method in TRIGGER_METHODS, f"trigger.method must be one of {TRIGGER_METHODS}")
    check(cfg.zone.direction in DIRECTIONS, f"zone.direction must be one of {DIRECTIONS}")
    check(0.0 <= cfg.zone.trigger_line <= 1.0, "zone.trigger_line must be between 0 and 1")
    check(cfg.zone.late_margin >= 0, "zone.late_margin must be >= 0")
    check(cfg.zone.trigger_mode in TRIGGER_MODES, f"zone.trigger_mode must be one of {TRIGGER_MODES}")
    check(cfg.readable.min_barcodes >= 1, "readable.min_barcodes must be >= 1")
    check(cfg.readable.stable_frames >= 1, "readable.stable_frames must be >= 1")
    check(cfg.readable.cooldown_s >= 0, "readable.cooldown_s must be >= 0")
    check(cfg.readable.observe_s >= 0, "readable.observe_s must be >= 0")
    check(0 < cfg.readable.match_ratio <= 1, "readable.match_ratio must be between 0 and 1")
    check(cfg.readable.steady_px > 0, "readable.steady_px must be > 0")
    check(cfg.readable.steady_frames >= 1, "readable.steady_frames must be >= 1")
    check(cfg.readable.confirm_reads >= 1, "readable.confirm_reads must be >= 1")
    check(cfg.readable.max_wait_s >= 0, "readable.max_wait_s must be >= 0")
    check(cfg.readable.rearm_gap_s >= 0, "readable.rearm_gap_s must be >= 0")
    for prefix, pattern in cfg.detection.value_rules.items():
        try:
            re.compile(str(pattern))
        except re.error as exc:
            raise ConfigError(f"detection.value_rules: {prefix}: {pattern!r} is not a valid pattern ({exc})") from exc
    check(0 < cfg.source.screen.live_min_changed < 1, "source.screen.live_min_changed must be between 0 and 1")
    check(cfg.trigger.button_index is None or cfg.trigger.button_index >= 0, "trigger.button_index must be >= 0")
    for name in ("rect",):
        r = getattr(cfg.zone, name)
        check(r is None or (len(r) == 4 and r[2] > 0 and r[3] > 0), "zone.rect must be [x, y, w, h]")
    r = cfg.source.screen.region
    check(r is None or (len(r) == 4 and r[2] > 0 and r[3] > 0), "source.screen.region must be [x, y, w, h]")
    check(cfg.detection.formats, "detection.formats must list at least one format")
    check(cfg.detection.scale > 0, "detection.scale must be > 0")
    check(cfg.detection.min_frames >= 1, "detection.min_frames must be >= 1")
    check(cfg.detection.straighten_budget_ms > 0, "detection.straighten_budget_ms must be > 0")
    check(cfg.logging.keep_photos_days >= 0, "logging.keep_photos_days must be >= 0")
    check(0 < cfg.detection.max_jump <= 2, "detection.max_jump must be in (0, 2]")
    d = cfg.deblur
    check(2 <= d.min_length <= d.max_length <= 80, "deblur lengths must satisfy 2 <= min_length <= max_length <= 80")
    check(bool(d.noise_levels) and all(n > 0 for n in d.noise_levels), "deblur.noise_levels must be positive numbers")
    b = cfg.best_image
    check(b.crop in ("label", "zone", "full"), "best_image.crop must be label, zone or full")
    check(b.format in ("jpg", "png"), "best_image.format must be jpg or png")
    check(b.deliver in ("original", "deblurred", "auto"), "best_image.deliver must be original, deblurred or auto")
    check(b.crop_margin >= 0, "best_image.crop_margin must be >= 0")
    if cfg.source.type == "video":
        check(bool(cfg.source.video.path), "source.video.path is required for a video source")
    t = cfg.trigger
    if t.method == "uia":
        check(bool(t.window_title_re), "trigger.window_title_re is required for the uia method")
        check(bool(t.button_title or t.button_auto_id), "trigger.button_title or trigger.button_auto_id is required for uia")
    if t.method == "mouse":
        check(t.click_x is not None and t.click_y is not None, "trigger.click_x and click_y are required for mouse")
    if t.method == "command":
        check(bool(t.command), "trigger.command is required for the command method")
    if t.method == "key":
        from conveyor_capture.keyspec import parse_key_spec

        parse_key_spec(t.key)
    if cfg.manual.listen:
        from conveyor_capture.keyspec import parse_key_spec

        parse_key_spec(cfg.manual.key or t.key)


def _read_yaml(path: Path) -> dict:
    """Read a settings file; a typing mistake becomes a short, readable ConfigError."""
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        where = f" at line {mark.line + 1}, column {mark.column + 1}" if mark else ""
        what = getattr(exc, "problem", None) or "not valid"
        raise ConfigError(f"{path} has a typing mistake{where}: {what}. Check line breaks, commas, "
                          "brackets and straight quotes (\").") from exc
    except UnicodeDecodeError as exc:
        raise ConfigError(f"{path} is not saved as UTF-8 text") from exc
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path} does not contain settings (expected 'name: value')")
    return data


def apply_screen_crop(cfg: Config) -> bool:
    """In screen mode, grab only the calibrated zone instead of the whole window or screen.

    The zone was drawn on the full capture, so the grab region becomes the zone (offset by any
    region already set) and the zone becomes the whole (smaller) frame. Returns True if applied.
    """
    sc = cfg.source.screen
    if cfg.source.type != "screen" or not sc.crop_to_zone or not cfg.zone.rect:
        return False
    zx, zy, zw, zh = (int(v) for v in cfg.zone.rect)
    ox, oy = (int(sc.region[0]), int(sc.region[1])) if sc.region else (0, 0)
    sc.region = [ox + zx, oy + zy, zw, zh]
    cfg.zone.rect = None
    return True


def load_config(path: Optional[str | Path], overrides: Optional[dict] = None,
                screen_crop: bool = True) -> Config:
    """Load a config file (or defaults when path is None), merge calibration and overrides.

    screen_crop=False keeps the full screen capture (used by calibration, which must see
    the whole window to draw the zone)."""
    data: dict = {}
    base_dir = Path(".").resolve()
    if path is not None:
        p = Path(path).expanduser().resolve()
        if not p.exists():
            raise ConfigError(f"Config file not found: {p}")
        data = _read_yaml(p)
        base_dir = p.parent
    cal_name = data.get("calibration_file", Config.calibration_file)
    if cal_name:
        cal_path = Path(cal_name).expanduser()
        if not cal_path.is_absolute():
            cal_path = base_dir / cal_path
        if cal_path.exists():
            cal = _read_yaml(cal_path)
            data = _merge(data, {"zone": cal.get("zone", {})})
            log.info("Calibration loaded from %s", cal_path)
    if overrides:
        data = _merge(data, overrides)
    try:
        cfg = _build(Config, data, "")
        cfg.base_dir = base_dir
        validate(cfg)
    except TypeError as exc:  # e.g. text where a number belongs
        raise ConfigError(f"a setting has the wrong kind of value ({exc})") from exc
    if screen_crop:
        apply_screen_crop(cfg)
    return cfg


def save_calibration(cfg: Config, zone: ZoneConfig) -> Path:
    path = cfg.calibration_path or cfg.resolve_path("calibration.yaml")
    payload = {
        "zone": {
            "rect": [int(v) for v in zone.rect] if zone.rect else None,
            "direction": zone.direction,
            "trigger_line": round(float(zone.trigger_line), 4),
            "late_margin": zone.late_margin,
        }
    }
    # trigger_mode stays in the main config; the calibration file holds geometry only.
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "# Written by `conveyor-capture calibrate`. Overrides the zone section of the config.\n"
        + yaml.safe_dump(payload, sort_keys=False),
        encoding="utf-8",
    )
    return path
