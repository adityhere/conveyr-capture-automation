
{mode: shadow, source: {type: screen, screen: {window_title_re: "Jabil"}}, zone: {trigger_mode: readable}, readable: {min_barcodes: 2, stable_frames: 1}, detection: {formats: [AllLinear, DataMatrix, QRCode], scale: 2.0, min_frames: 1}, trigger: {...your part...}}


"C:\Program Files\ConveyorCapture\conveyor-capture.exe" find-button "Jabil" "Scan sticker"
 detection: {formats: [AllLinear, DataMatrix, QRCode], scale: 2.0},
{mode: shadow, source: {type: screen, screen: {window_title_re: "Jabil"}}, zone: {trigger_mode: readable}, readable: {min_barcodes: 2}, trigger: {method: uia, button_title: "Scan sticker", button_index: 0, window_title_re: "Jabil"}}
"C:\Program Files\ConveyorCapture\conveyor-capture.exe" --config "C:\ProgramData\ConveyorCapture\config.yaml" test-trigger

"C:\Program Files\ConveyorCapture\conveyor-capture.exe" --config "C:\ProgramData\ConveyorCapture\config.yaml" calibrate

"C:\Program Files\ConveyorCapture\conveyor-capture.exe" list-windows

# Conveyor Capture Automation

Automatic capture trigger for conveyor label photos. It watches the live view of the
conveyor, finds the **1D barcode labels** (several barcodes per label are fine), and
**presses the conveyor software's existing capture button once per label**. The
existing photo → OCR → SAP/GRN workflow does not change, and the wireless button
keeps working as a manual backup.

```
Live view ──► Conveyor Capture (barcode detection + tracking)
                 │ label reaches the trigger line, not captured before
                 ▼
               press capture button ──► conveyor software takes the photo ──► OCR ──► SAP/GRN
Wireless button ─────────────────────► (still works; optionally counted so it is not doubled)
```

> **Status:** pilot software. It is tested with automated tests and a synthetic
> conveyor, **not yet on the real conveyor, webcam, labels or conveyor software**.
> Run it in `shadow` mode first (see [docs/SETUP.md](docs/SETUP.md)).

## What it does

| | |
|---|---|
| **Sees the conveyor** | Reads the conveyor software's live preview off the screen (no camera conflict), or opens a webcam directly |
| **Finds labels** | Decodes 1D barcodes (Code128, Code39, EAN, ITF, …) with zxing-cpp; groups barcodes that sit together into one label; also finds barcodes too blurred to decode, so a blurred label still triggers |
| **Captures once per label** | Follows each label across frames and fires when it crosses a trigger line you place (moving belt), or when every barcode on the label is read ("readable" mode, for labels placed under the camera); never twice for one label, including two labels with the same part number in a row |
| **Presses the button** | Windows UI Automation click on the on-screen button (preferred), the same key the wireless button sends, a mouse click, or a command |
| **Reads blurred barcodes** | Barcodes too blurred to read get a second attempt: sharpening, then motion deblurring along the belt. The blur length that works is remembered, and the measured blur is shown (`blur ~5px`) to guide exposure tuning |
| **Keeps the best image** | Scores every frame of each label (fully in view, barcodes read, sharpness, centred) and saves the best one, plus a deblurred copy if needed. Optionally delivers it to the folder the OCR application watches, instead of or in addition to pressing the button |
| **Logs everything** | One JSON line per event (barcode values, parsed fields such as part, qty, lot and serial, delay, errors) plus a snapshot of each label; optional central server |
| **Safe to trial** | `shadow` mode logs what it *would* capture while operators keep working as today |

## Install

**On the conveyor PC (production):** run `ConveyorCapture-Setup-<version>.exe` from the
[Releases](../../releases) page. It installs to Program Files, puts the config in
`C:\ProgramData\ConveyorCapture\config.yaml`, adds Start-menu shortcuts (Calibrate,
Find wireless button key, Self test, Edit configuration, Open log folder) and can start
automatically at Windows login with a tray icon.

**For development / the pilot:**

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"
conveyor-capture selftest          # synthetic conveyor, no camera needed
```

## Commands

| Command | Purpose |
|---|---|
| `conveyor-capture run` | Watch and trigger (`--auto`, `--shadow`, `--no-preview`, `--tray`) |
| `conveyor-capture calibrate` | Draw the capture zone, set belt direction and trigger line |
| `conveyor-capture probe-key` | Show which key the wireless button sends |
| `conveyor-capture list-windows` | Window titles, to find the conveyor software |
| `conveyor-capture inspect-window "Conveyor.*"` | Controls of that window, to find the capture button |
| `conveyor-capture find-button "Title.*" "Scan sticker"` | Buttons with that name and their `button_index` (web pages often have two) |
| `conveyor-capture list-cameras` | Webcams that can be opened |
| `conveyor-capture test-trigger` | Press the capture button once with the configured method |
| `conveyor-capture replay video.mp4 [--fast]` | Run detection on a recording to tune settings |
| `conveyor-capture selftest` | Check the install end to end |

Preview window keys: **q** quit · **p** pause · **a** auto/shadow · **c** test capture.

Use `-c path\to\config.yaml` to choose a config; otherwise `./config.yaml`, then
`%PROGRAMDATA%\ConveyorCapture\config.yaml` (or `$CONVEYOR_CAPTURE_CONFIG`) is used.

## Configuration

Copy [`config.example.yaml`](config.example.yaml) to `config.yaml`; every setting is
explained there. One config per conveyor line. The capture zone is saved separately in
`calibration.yaml` by `calibrate`.

## Documentation

- [docs/SETUP.md](docs/SETUP.md): commissioning a conveyor PC step by step, tuning, acceptance trial
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): how it works, design decisions, scaling to several lines

## Building the installer

Push a tag `v0.1.0` (version from `src/conveyor_capture/__init__.py`) and GitHub Actions
builds `ConveyorCapture-Setup-<version>.exe` plus a portable zip and attaches them to a
release. Locally on Windows: `.\packaging\build.ps1` (needs Inno Setup 6).

## Tests

```bash
pytest -q
```

Covers tracking (one capture per label, same part number back to back, direction,
re-acquired labels, split labels, dedupe, manual presses), real decoding on synthetic
conveyor video with and without motion blur, deblurring, best-image selection and
delivery, config validation, logging and the central-server spool.

`tools/stress_test.py` runs the full pipeline over a grid of blur, belt speed, carton
spacing and noise, and reports any wrong capture count or wrong barcode value.
