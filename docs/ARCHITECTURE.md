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
| `deblur.py` | Second attempt on undecoded barcodes: sharpening, then 1D Wiener deconvolution along the belt; remembers the blur length that works |
| `tracker.py` | Joins labels split into fragments, associates labels between frames (forward motion only, within `max_jump`; shared values and box overlap break ties), merges duplicate tracks, fires once when a label crosses the trigger line, applies dedupe rules |
| `bestframe.py` | Scores every frame of each label, keeps the best, crops, saves, makes a deblurred copy and delivers to the OCR folder (background thread) |
| `triggers.py` | `uia`, `key`, `mouse`, `command`, `log_only`; runs on its own thread so a slow UI call never stalls detection; measures latency |
| `eventlog.py` | Daily JSONL file, snapshots, optional central HTTP POST with an on-disk spool |
| `app.py` | Main loop, shadow/auto/pause, preview window, tray icon, wireless-button listener |
| `pipeline.py` | Detector + grouping + tracker without I/O, used by the app, tests and replay |

## Capture decision

Labels are followed with a motion model: each track learns its speed along the belt, and a
label is matched only near where its track should be by now, never backwards. Groups covering
the same stretch of belt are joined into one label (a label whose middle barcodes were missed
splits into pieces), and overlapping duplicate tracks are merged. This assumes a single-lane
belt: two labels side by side across the belt would be treated as one.

### Readable mode (`zone.trigger_mode: readable`)

For labels placed under the camera or held still, a label is captured when, for
`readable.stable_frames` frames in a row, at least `readable.min_barcodes` of its barcodes are
read, none is unreadable, and the label lies fully inside the zone. **Observe, then capture at the best moment** (`readable.observe_s`, default 4 s). The photo is
taken by the application at the moment of the click, so a past frame cannot be handed to it;
instead the program learns how good the label can look and clicks when the live picture is that
good. For `observe_s` after the label is first all green it records the best frame: most barcodes
green, then sharpest (variance of the Laplacian on the label). After that it captures the first
frame that is all green, has as many green barcodes as the best frame, is at least
`readable.match_ratio` (95 %) as sharp, and has moved at most `readable.steady_px` since the
previous frame. If no frame gets that good it keeps waiting and never captures a worse one; the
preview shows why (`waiting for best: 82% sharp`, `hold still`).

A barcode counts towards the best frame only if it was read in at least a fifth of the all-green
frames of the observe phase, and the single sharpest frame is ignored, so one misread or one freak
frame cannot set a target the label never reaches again.

**Capture anyway** (`readable.force_capture`, on by default). Every label is captured `observe_s`
after it is first seen, whatever its quality: unread, blurred, moving, partly in the zone, or
captured before. It is captured once each time it is shown; it counts as gone after `rearm_gap_s`
(2 s) without any barcode in view. The live picture check, the cooldown and the retry after a failed
click still apply. With `force_capture: false` the stricter rules described here decide.

**One identity per label.** A track is one label, not one place in the picture. When another label
appears in the same place, the old track is closed and the new label gets its own id, so barcodes,
best image and click result can never be mixed. The rule: a label's barcodes are those read in at
least 2 frames and 20 % of them; frames that neither contain that set nor are contained in it are
held back; once a foreign barcode was read in 5 of the held frames and one of the label's own in
none, it is another label. Labels whose barcodes are all on the other label cannot be told apart
this way: they need a moment with no barcode in view (`readable.rearm_gap_s`, 2 s), after which the
next label always counts as a new item. The price: a reel hidden or lifted for that long and put
back is captured again.

**Nothing is missed silently.** `missed` (left or replaced before it was captured), `timeout` (in
view but not captured `readable.max_wait_s` after observing; it is then watched afresh, so a lasting
change of light or focus does not block it) and a doubtful `photo_check` are logged and shown as an
alert with a beep. `photo_check` compares the picture from the decision until 0.4 s after the click:
did the label move or blur? It cannot see the photo itself.

**Barcode values.** A value counts after `readable.confirm_reads` (3) identical reads.
`detection.value_rules` optionally checks formats. `Code39` and `AllLinear` never include Code 32:
zxing reads a plain 6-character Code 39 barcode such as Q10000 as that Italian pharmacy code.

**Tilted labels** (`detection.straighten`). zxing reads 1D barcodes only within about 10 degrees of
horizontal or vertical. Barcodes that OpenCV locates but zxing has not read are turned upright
using their corners and read again, so labels are read at any angle.

**Failed clicks.** If the button was certainly not pressed (not found, hidden, click cancelled) the
label is not counted as captured and the click is retried after 1, 2, 4, 8, then every 10 s. If the
press itself reported an error, the page may already have reacted, so it is not repeated; the
status bar shows `LAST CLICK FAILED` with the reason.

**Live picture and click safety** (screen mode). Captures are decided only while the zone shows
a live picture: a camera picture changes slightly in every frame, a still image (for example a
scanned sticker shown on the page) does not. Just before pressing, the click is cancelled if the
label is no longer in view or the picture is no longer live, and a `uia` button is pressed only if
it lies on or just under the camera picture, so a same-named button elsewhere on the page (the
one that opens the camera window) is never pressed.

After a capture nothing is captured for
`readable.cooldown_s` (default 3 s), giving the operator time to show the next label; a label
that becomes readable during the cooldown waits and is captured when it ends.

Because every barcode was read, the values identify the label. Two reads are the *same label*
when one barcode list contains the other (a barcode such as a 2D code may be read in one frame and
not in another); such a label is not captured again until it has been out of view for
`dedupe.window_s`. A label with a barcode the captured one lacks (the second sticker on the
material, the next reel with another serial or lot) is a *different label* and is captured, also
when it appears in exactly the same place. Set `readable.min_barcodes` to the number of barcodes
on the label, so every capture holds the complete list.

### Line mode (`zone.trigger_mode: line`, default)

A label is captured when **all** hold:
1. it has been seen in at least `min_frames` frames (filters single-frame flashes);
2. its centre is at or past the trigger line;
3. it was first seen before the line, or within `late_margin` after it. A label first seen
   well past the line is treated as one that was lost and re-acquired, so already captured: `late`;
4. it has not triggered before (each track fires once);
5. no capture in the last `min_interval_ms`;
6. no captured label still covers the same stretch of belt (its position predicted from its speed);
7. if `unique_prefixes` is set, none of its unique values (serial, lot) was captured in the last `window_s`.

Why tracking, not "same barcode value = same carton": consecutive cartons often carry the
same part number, and a value-only rule would miss the second carton. Values are used as
evidence for association and, for per-carton unique fields only, as a secondary dedupe.

A label whose barcodes are too blurred to decode still triggers (OpenCV locates it); its
values are then empty in the trigger event, and whatever is decoded later is in the
`closed` event.

## Blurred barcodes

Belt speed and exposure are constant, so every frame is smeared by the same length L along
the belt. For barcodes the OpenCV detector finds but zxing cannot read, the detector cuts a
patch and tries sharpening, then Wiener deconvolution for candidate lengths, within
`deblur.time_budget_ms` per frame. The search continues on the next frames while the label
is in view. Lengths that worked are tried first, so after the first success a blurred barcode
usually costs 1-3 attempts. Barcodes cut off by the zone edge are skipped.

Measured with `tools/stress_test.py` on synthetic conveyor video (thinnest bar 2 px,
3 cartons x 4 barcodes, 3 belt speeds, 2 carton spacings, 2 noise seeds, 24 runs per blur level):

| Motion blur | Barcodes read, deblur off → on | Capture count correct |
|---|---|---|
| 0–2 px | 12 → 12 of 12 | all runs |
| 3 px | 3.8 → 12 | all runs |
| 4 px | 0 → 12 | all runs |
| 5 px | 0 → 11.4 | all runs |
| 6 px | 0 → 2 | **no**: labels are barely detected, cartons are missed |
| 8 px | 0 → 0 | all runs |
| 12 px | 0 → 1.4 | **no**: labels are detected in pieces, some extra captures |

**Operating range:** keep motion blur below about 2.5x the width of the thinnest bar. Beyond
that the detector itself loses the labels, and captures become unreliable (missed or doubled)
whatever the software does. The program shows `LABELS UNREADABLE` in the status bar and logs a
`warning` event when most recent labels had no readable barcode; the fix is a shorter exposure,
more light, or a camera closer to the labels. Real images (compression, uneven speed, glare)
will do somewhat worse than synthetic ones.

## Best image

Every frame of each label is scored: fully inside the zone (1000), barcodes decoded (100
each), sharpness (up to 50), closeness to `target_pos` (up to 20). The best frame is kept in
memory and handled when the label leaves the view: cropped, saved under `logs/best/`, a
deblurred copy made if some barcodes were unreadable in it, and in auto mode delivered to
`best_image.output_dir` with an atomic move. Only labels that were captured (triggered or
manual) produce a best image.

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
| `best_image` | best frame of a captured label: `score`, `n_decoded`, `sharpness`, `fully_in_view`, `file`, `deblurred_file`, `blur_px`, `delivered` |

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
