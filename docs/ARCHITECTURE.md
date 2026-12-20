# Architecture

## Pipeline

```
FrameSource ──frame──► BarcodeDetector ──barcodes──► group_detections ──labels──► Tracker ──events──► App
 screen / camera /      zxing-cpp decode +             barcodes close             follows labels,       logs, fires the
 video file             OpenCV locate-only             together = one label       decides capture       trigger, UI
```

| Module | Role |
|---|---|
| `sources.py` | `ScreenSource` (mss grab of the conveyor software's preview, follows the window), `CameraSource` (threaded, always newest frame, auto-reconnect, MJPG/DirectShow), `VideoSource` (replay) |
| `detector.py` | Decodes the configured 1D formats inside the zone with zxing-cpp; optionally adds OpenCV detections of barcodes that cannot be decoded (motion blur) |
| `grouping.py` | Union-find: barcodes closer than `group_gap_factor` × barcode height form one label |
| `tracker.py` | Associates labels between frames (shared barcode value > box overlap > distance), fires once when a label crosses the trigger line, applies dedupe rules |
| `triggers.py` | `uia`, `key`, `mouse`, `command`, `log_only`; runs on its own thread so a slow UI call never stalls detection; measures latency |
| `eventlog.py` | Daily JSONL file, snapshots, optional central HTTP POST with an on-disk spool |
| `app.py` | Main loop, shadow/auto/pause, preview window, tray icon, wireless-button listener |
| `pipeline.py` | Detector + grouping + tracker without I/O, used by the app, tests and replay |

## Capture decision

A label is captured when **all** hold:
1. it has been seen in at least `min_frames` frames (filters single-frame flashes);
2. its centre is at or past the trigger line;
3. it was first seen before the line, or within `late_margin` after it. A label first seen
   well past the line is treated as one that was lost and re-acquired, so already captured: `late`;
4. it has not triggered before (each track fires once);
5. no capture in the last `min_interval_ms`;
6. if `unique_prefixes` is set, none of its unique values (serial, lot) was captured in the last `window_s`.

Why tracking, not "same barcode value = same carton": consecutive cartons often carry the
same part number, and a value-only rule would miss the second carton. Values are used as
evidence for association and, for per-carton unique fields only, as a secondary dedupe.

A label whose barcodes are too blurred to decode still triggers (OpenCV locates it); its
values are then empty in the trigger event, and whatever is decoded later is in the
`closed` event.

## Event log

`logs/events-YYYY-MM-DD.jsonl`, one JSON object per line:

| kind | when |
|---|---|
| `start` / `stop` | program start / stop (stop carries counters) |
| `trigger` | label reached the line; `action` = `fire`, `shadow` or `paused`; `snapshot` path |
| `fire_result` | button press done: `fired`, `error`, `latency_ms` (detection → press done) |
| `suppressed` | would trigger but blocked: `reason` = `min_interval` or `duplicate of …` |
| `late` | label first seen past the line, not captured |
| `manual` | wireless button pressed (with `manual.listen`) |
| `closed` | label left the view: every value decoded during its life, parsed `fields` |

## Why the button is pressed instead of saving images

The conveyor software owns the camera and the hand-off to OCR/SAP. Pressing its own button
changes nothing in that chain and needs no vendor work. If the vendor later offers a watched
folder, command line or API, switch to `trigger.method: command` (or add a new trigger class);
the detection side stays the same.

## Why a tray app and not a Windows service

Services run in a separate, invisible desktop session. They cannot see the conveyor
software's window, read its preview or click its button. The program therefore runs in the
operator's session, started at login from the Startup folder, with a tray icon for
pause / auto / test / logs / quit.

## Scaling to several lines

```
            ┌───────────── same installer on every conveyor PC ─────────────┐
 line-1 PC  │ config.yaml (line_id, source, trigger) + calibration.yaml     │──┐
 line-2 PC  │ ...                                                            │──┼──► central_url (HTTP POST JSON)
 line-N PC  │ ...                                                            │──┘      → database / dashboard
            └────────────────────────────────────────────────────────────────┘
```

- **One build, per-line config.** Nothing line-specific is compiled in.
- **Central events.** Every event carries `line_id` and a timestamp. The program POSTs each
  event to `logging.central_url` and spools to disk while the server is down, so a dashboard can
  show captures, misses, duplicates and latency per line.
- **Releases.** Tag `vX.Y.Z` → GitHub Actions builds, tests, smoke-tests the packaged exe and
  publishes the installer. Upgrades keep each line's `config.yaml`.
- **Recommended next steps at scale:** code-signing certificate (avoids SmartScreen and
  antivirus warnings); configs kept in a central location or in git, copied by IT;
  a small receiving service for `central_url`; and, long term, a direct integration with the
  conveyor/OCR software instead of pressing its button.
