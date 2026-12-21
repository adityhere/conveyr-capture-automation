# Commissioning a conveyor PC

Work through these steps in order. Steps 1–4 take about an hour; the shadow trial runs a week.

## 1. Install and self-test

Run the installer, then Start menu → **Conveyor Capture → Self test**. It must print
`SELFTEST PASSED`. Configuration lives in `C:\ProgramData\ConveyorCapture\config.yaml`
(Start menu → **Edit configuration**).

## 2. Decide how the program sees the conveyor (`source`)

The default is `source.type: camera` (webcam 0). To check:

1. Start the conveyor software as usual.
2. Run `conveyor-capture list-cameras`.
   - If the webcam can be opened, keep `source.type: camera` and set `source.camera.index`.
   - If the webcam **cannot** be opened while the conveyor software runs (the usual case), use
     **`source.type: screen`**: the program reads the conveyor software's live preview.
     Without a window title or region it captures the whole screen (the preview then shows
     itself inside itself): always set one of them, and keep this program's preview window
     away from that area, or turn the preview off (`ui.preview: false`) and use the tray.
     - `conveyor-capture list-windows` → copy the window title into
       `source.screen.window_title_re` (a regex; `"Conveyor.*"` matches any title starting with Conveyor).
     - Set `source.screen.region` to the preview area inside that window: `[x, y, width, height]`
       measured from the window's top-left corner. Leave it `null` at first to grab the whole window,
       then narrow it down.
   - If you add a **second webcam** for detection, use `source.type: camera` with its index.
     Mount it a little *upstream* of the capture camera: it sees each label earlier, which
     covers the trigger delay.

**Resolution check:** the thinnest bar of the barcode must be **at least 2 pixels wide**
in the picture the program sees. On a small screen preview, set `detection.scale: 2.0`; if
barcodes still do not decode, use a second camera.

## 3. Decide how the button is pressed (`trigger`)

Try these in order and keep the first that works:

**a) UI Automation (`method: uia`)**: clicks the on-screen button, works even when another window is in front.
```
conveyor-capture inspect-window "Conveyor.*"
```
Find the capture button in the printed tree; copy its title or `auto_id`:
```yaml
trigger:
  method: uia
  window_title_re: "Conveyor.*"
  button_title: "Capture"        # or button_auto_id: "btnCapture"
```
If nothing useful is printed, try `--backend win32` and set `uia_backend: win32`.

**b) Same key as the wireless button (`method: key`)**: Start menu → **Find wireless button key**
(or `conveyor-capture probe-key`), press the wireless button, copy the key shown:
```yaml
trigger:
  method: key
  key: "page_down"               # what probe-key showed
  window_title_re: "Conveyor.*"  # brought to the front before the key is sent
```
If probe-key shows nothing, the button is not a keyboard device: note its make and model.

**c) Mouse click (`method: mouse`)**: last resort, breaks if the window layout changes.

Then run `conveyor-capture test-trigger` and check that the conveyor software took a photo.

## 4. Calibrate the zone and trigger line

Start menu → **Calibrate capture zone** (or `conveyor-capture calibrate`):
1. Draw a rectangle over the belt where labels pass, press Enter.
2. Press **L / R / D / U** for the belt direction (yellow arrow).
3. Click where the red **trigger line** should be. Put it slightly *upstream* of where the
   label should be centred in the photo, because the button press and the photo take
   100–300 ms while the carton keeps moving (measured later as `latency_ms` in the log).
4. Enter saves to `calibration.yaml`.

Optional: if each label has a per-carton unique barcode (serial `S…` or lot `1T…`), set
`dedupe.unique_prefixes: [S]`. **Never** add the part number prefix `P`.

## 4b. A web application in the browser (camera shown inside a web page)

When the camera picture is shown inside a web page (for example an OCR web app in Edge with a
"Scan sticker" dialog), the browser holds the camera. Read the picture off the screen and
press the page's button:

1. Open the web app and its camera dialog. Maximize the browser and keep its zoom at 100 %.
   Do not move or resize it after calibrating.
2. Labels placed under the camera (not moving through it): use `zone.trigger_mode: readable`,
   so the program presses the button once every barcode on the label is read ("all green").
   Set `readable.min_barcodes` to the number of barcodes on your labels.
3. Config:
   ```yaml
   source:
     type: screen
     screen:
       window_title_re: ".*Part of the tab title.*"   # the browser window while the tab is active
   zone:
     trigger_mode: readable
   readable:
     min_barcodes: 4
   trigger:
     method: key                  # the key the wireless button sends (probe-key), if the page reacts to it
     key: "enter"
     window_title_re: ".*Part of the tab title.*"
   ```
   Or press the button itself: `method: uia`, `button_title: "Scan sticker"`. Web pages often
   have two buttons with the same name (one on the page, one in the dialog):
   `conveyor-capture find-button ".*Part of the tab title.*" "Scan sticker"` lists them; put the
   number of the one in the dialog into `trigger.button_index`.
4. `conveyor-capture calibrate`: draw the rectangle exactly around the camera picture (leave out
   black bars). From then on only that area is grabbed (`source.screen.crop_to_zone`).
5. Run in shadow mode and place a label: boxes turn green as barcodes are read, the label shows
   `ready 1/3, 2/3, 3/3`, then `triggered`. Check with `conveyor-capture test-trigger` that the
   button press works, then switch to auto.

The preview window places itself next to the captured area so that it does not capture itself;
on a small screen use a second monitor or `ui.preview: false` and the tray icon.

If barcodes stay red, they are too small or blurred in the browser's picture. Browsers often run
the camera at only 640x480 unless the page asks for more: open `edge://webrtc-internals` (or
`chrome://webrtc-internals`) while the camera dialog is open to see the real frame size and rate.
Bring the camera closer so the label fills more of the picture, and add light.

## 5. Shadow trial (one week)

Keep `mode: shadow`. Operators work exactly as today; the program logs what it *would* have
captured. Turn on `manual.listen: true` so operator presses are logged too.

Every day, compare in `logs\events-YYYY-MM-DD.jsonl`:
- `trigger` events (the program's decisions) vs `manual` events (the operator's presses)
- `suppressed` and `late` events: each one should have an innocent explanation
- snapshots in `logs\snapshots\`: is the label fully in view at the trigger moment?

Compare the program's best image with the conveyor software's photo for the same cartons:
best images are in `logs\best\<date>\` (with `_deblurred` copies where barcodes were
unreadable); the `best_image` events give score, barcodes read and sharpness.

The status bar and the `stop` event show the measured motion blur (`blur ~Npx`). If it is
more than about twice the width of the thinnest bar, shorten the camera exposure and add
light: deblurring rescues moderate blur, but sharp pictures are the real fix.

Record a few minutes of conveyor video and tune offline with
`conveyor-capture replay recording.mp4` (preview shows boxes, tracks and the trigger line).

### Tuning

| Symptom | Change |
|---|---|
| Barcodes found but values empty | Motion blur or too few pixels: shorter exposure / more light, `detection.scale`, second camera. Check `deblur.enabled` and the measured `blur_px`; raise `deblur.max_length` if the blur is longer than 24 px |
| Low frame rate (status bar `fps`) | The status bar shows `fps` and `ms/frame`. If ms/frame x fps is far below 1000, the picture source is slow: in dim light webcams drop to 5-8 fps by themselves (add light); check the camera's frame rate in the camera software or `webrtc-internals`. If ms/frame is high, the analysis is slow: calibrate a tight zone (in screen mode only the zone is then grabbed), keep `detection.try_invert: false`, try `detection.try_downscale: false`, lower `deblur.time_budget_ms` |
| One label triggers twice | Raise `detection.track_timeout`; raise `detection.max_jump` if the belt is fast; set `dedupe.unique_prefixes` |
| Two labels counted as one | Lower `detection.group_gap_factor` |
| Trigger on things that are not labels | Narrow the zone; set `detection.detect_undecoded: false` if lighting is good; raise `min_frames` |
| Missed labels | Lower `min_frames` to 1; widen the zone; check `late` events (line placed too far upstream?) |
| Photo taken too early / late | Move the trigger line, or `trigger.delay_ms` |

## 6. Optional: deliver the best image to OCR instead of pressing the button

Only if the OCR team confirms that the OCR application picks up images from a folder:

1. Test first with a test folder, not the live one: `best_image.output_dir: "C:/OCR/Test"`,
   `mode: auto`, `trigger.method: log_only`, and have the OCR team run those images.
2. Decide `best_image.deliver`: `original` (default), or `auto` to send the deblurred copy
   only when it reads more barcodes. Deblurred images can show faint ripples: check that
   OCR reads them before using `auto` or `deblurred`.
3. Point `output_dir` at the live folder. Images appear in one step (written in
   `output_dir\.staging` and then moved), so the watcher never sees a half-written file.
   Check that the OCR watcher ignores the `.staging` subfolder.

The best image is written when the label leaves the view, about 1 s after it passes.
Shadow mode and pause never write to `output_dir`.

## 7. Go live

Set `mode: auto` (or tray menu → Automatic capture). Keep the wireless button as backup.
Suggested acceptance criteria over about 500 cartons:
- ≥ 99 % of cartons captured automatically
- < 0.5 % duplicate captures
- 0 captures with no carton present
- OCR first-pass accuracy no worse than the manual process

## Several lines

Install the same version on each conveyor PC; give each its own `line_id`. Point
`logging.central_url` at a central server to collect every line's events in one place
(events are buffered on disk while the server is unreachable). See
[ARCHITECTURE.md](ARCHITECTURE.md#scaling-to-several-lines).
