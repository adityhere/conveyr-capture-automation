"""Follow labels across frames and decide when to capture them, once per label.

Two ways to decide (zone.trigger_mode):
  line      the label crosses the trigger line (labels moving on a belt)
  readable  every barcode on the label is read for a few frames in a row (labels placed
            under the camera or held still)
"""

from __future__ import annotations

import itertools
import math
from collections import Counter
from dataclasses import dataclass, field
from statistics import median
from typing import Optional, Sequence

from conveyor_capture.config import DedupeConfig, DetectionConfig, ReadableConfig, ZoneConfig
from conveyor_capture.detector import overlap_ratio
from conveyor_capture.grouping import LabelGroup
from conveyor_capture.parsing import unique_values

# Event kinds
TRIGGER = "trigger"          # capture now
SUPPRESSED = "suppressed"    # would trigger, but a rule blocked it (see reason)
LATE = "late"                # first seen well past the line: treated as already captured
MANUAL = "manual"            # operator pressed the wireless button
CLOSED = "closed"            # label left the view; final list of everything decoded
# readable mode only:
MISSED = "missed"            # label left (or was replaced) without being captured
TIMEOUT = "timeout"          # label is in view but could not be captured in time
PHOTO_CHECK = "photo_check"  # was the label still steady and sharp around the click?

# How far (fraction of the zone length) a label may appear to move backwards between frames.
BACKWARD_TOLERANCE = 0.06
# Two tracks whose boxes overlap more than this (intersection / smaller box) are one label.
MERGE_OVERLAP = 0.5
# ...provided the one not seen this frame was seen within this many seconds. A track that went
# stale longer ago may belong to the previous carton and must never be merged into a new one.
MERGE_RECENT_S = 0.2
# Groups on the same stretch of belt, at most this many barcode heights apart across the belt,
# are one label (covers up to two missed barcodes between them).
JOIN_GAP_FACTOR = 3.5
# A label overlapping a captured label's stretch of belt by this much (of the shorter span)
# is the same carton and is not captured again.
SAME_STRETCH_OVERLAP = 0.3
# readable mode, another label in the same place: a barcode the label does not have must be read in
# this many frames in which at least one of the label's own barcodes never appears.
SPLIT_FRAMES = 5
# A label's barcodes are those read in at least 2 frames and this fraction of them.
IDENTITY_FRACTION = 0.2
# Photo check: look at the label from the decision until this long after the click.
PHOTO_CHECK_S = 0.4
# A label that left uncaptured is reported after this long, unless it is picked up again.
MISSED_AFTER_S = 2.0
# Observe phase: a barcode must be read in this fraction of the all-green frames to count.
CONFIRM_FRACTION = 0.2
# A track not seen this frame whose predicted position is past this point has left the view.
EXIT_POS = 1.15


@dataclass
class Track:
    id: int
    box: tuple
    center: tuple
    first_pos: float
    pos: float
    first_seen: float
    last_seen: float
    frames: int = 1
    values: set = field(default_factory=set)
    max_barcodes: int = 0
    max_undecoded: int = 0
    state: str = "tracking"  # tracking | triggered | suppressed | late | manual
    trigger_time: Optional[float] = None
    # Speed along the belt in zone lengths per second (smoothed), None until measured.
    vel: Optional[float] = None
    # readable mode: frames in a row in which every barcode of the label was read.
    ready_streak: int = 0
    # readable mode: readable, but waiting for the cooldown after the previous capture.
    waiting: bool = False
    # readable mode: how often each barcode was read, in how many frames, and the frames held back
    # because they may show another label in this place.
    counts: Counter = field(default_factory=Counter)
    value_frames: int = 0
    held: list = field(default_factory=list)
    still: int = 0  # frames in a row without movement
    centers: dict = field(default_factory=dict)  # barcode -> centre in the last frame
    watch_ref: Optional[float] = None  # start of the current wait, for the time limit
    alerted: bool = False
    force_from: Optional[float] = None  # force_capture: when the observe time started
    # Around the click: (time, distance moved since the decision, sharpness relative to it).
    at_click: Optional[tuple] = None
    around_click: list = field(default_factory=list)
    pressed_at: Optional[float] = None
    photo_checked: bool = False
    # readable mode: barcodes of the label this track captured (or was found to duplicate).
    record: Optional[frozenset] = None
    # readable mode, observe-then-match: label sharpness and movement in the current frame,
    # the best frame seen during the observe phase, and a status text for the preview.
    sharp: float = 0.0
    motion: Optional[float] = None
    observe_start: Optional[float] = None
    best_green: int = 0
    best_sharp: float = 0.0
    phase: str = ""
    # All-green frames of the observe phase as (barcodes, sharpness); the barcodes confirmed by
    # them (None until the phase has ended).
    observed: list = field(default_factory=list)
    confirmed: Optional[frozenset] = None
    # Clicks that failed before the button was pressed, and when to try again.
    failed_clicks: int = 0
    retry_at: float = 0.0

    def reset_observe(self) -> None:
        self.observe_start, self.best_green, self.best_sharp, self.phase = None, 0, 0.0, ""
        self.observed, self.confirmed = [], None
        self.failed_clicks, self.retry_at = 0, 0.0

    def identity(self) -> frozenset:
        need = max(2, IDENTITY_FRACTION * self.value_frames)
        return frozenset(v for v, c in self.counts.items() if c >= need)

    def predicted_pos(self, t: float) -> float:
        return self.pos + (self.vel or 0.0) * max(0.0, t - self.last_seen)


@dataclass
class Event:
    kind: str
    time: float
    track_id: Optional[int]
    values: list
    box: Optional[tuple] = None
    reason: str = ""
    n_barcodes: int = 0
    n_undecoded: int = 0

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "track_id": self.track_id,
            "values": self.values,
            "box": [round(v, 1) for v in self.box] if self.box else None,
            "reason": self.reason,
            "n_barcodes": self.n_barcodes,
            "n_undecoded": self.n_undecoded,
        }


class Tracker:
    def __init__(self, zone: ZoneConfig, detection: DetectionConfig, dedupe: DedupeConfig,
                 zone_rect: tuple, readable: Optional[ReadableConfig] = None):
        self.zone = zone
        self.readable = readable or ReadableConfig()
        # readable mode: (time, values, track id) of captured labels, for duplicate checks.
        self._recent_labels: list = []
        self.det = detection
        self.dedupe = dedupe
        self.set_zone_rect(zone_rect)
        self.tracks: list[Track] = []
        self._ids = itertools.count(1)
        self._last_fire: Optional[float] = None
        self._previous_fire: Optional[float] = None
        self._last_fire_id: Optional[int] = None
        self._empty_since: Optional[float] = None
        # Labels that left uncaptured, reported unless the same label is picked up again.
        self._maybe_missed: list[Event] = []
        self._recent_unique: list[tuple] = []  # (time, set of unique values)
        # Group index -> track id for the last update (used to score frames per label).
        self.assignments: dict = {}
        # (dropped id, kept id) pairs merged in the last update.
        self.merged: list = []
        # Groups after joining split labels; assignments index into this list.
        self.last_groups: list = []

    def set_zone_rect(self, zone_rect: tuple) -> None:
        self.zone_rect = tuple(zone_rect)
        _, _, w, h = self.zone_rect
        self._diag = math.hypot(w, h)

    # --- geometry ---------------------------------------------------------
    def axis_pos(self, center: tuple) -> float:
        """Normalised position along the belt: 0 = entry edge of the zone, 1 = exit edge."""
        x, y, w, h = self.zone_rect
        cx, cy = center
        d = self.zone.direction
        if d == "left_to_right":
            return (cx - x) / w
        if d == "right_to_left":
            return (x + w - cx) / w
        if d == "top_to_bottom":
            return (cy - y) / h
        return (y + h - cy) / h

    def line_segment(self) -> tuple:
        """Trigger line endpoints in frame pixels, for drawing."""
        x, y, w, h = self.zone_rect
        t = self.zone.trigger_line
        d = self.zone.direction
        if d == "left_to_right":
            lx = x + t * w
            return ((lx, y), (lx, y + h))
        if d == "right_to_left":
            lx = x + w - t * w
            return ((lx, y), (lx, y + h))
        if d == "top_to_bottom":
            ly = y + t * h
            return ((x, ly), (x + w, ly))
        ly = y + h - t * h
        return ((x, ly), (x + w, ly))

    # --- main step ----------------------------------------------------------
    def join_split_groups(self, groups: Sequence[LabelGroup]) -> list[LabelGroup]:
        """Join groups that are one label split in two (e.g. its middle barcodes were missed).

        Two groups belong to one label when they cover the same stretch of belt (their spans
        along the belt overlap by half or more) and lie close together across the belt.
        Different cartons are separated along the belt, so they are never joined.
        """
        n = len(groups)
        if n < 2:
            return list(groups)
        horizontal = self.zone.direction in ("left_to_right", "right_to_left")

        def spans(g):
            x0, y0, x1, y1 = g.box
            return ((x0, x1), (y0, y1)) if horizontal else ((y0, y1), (x0, x1))

        def unit(g):
            return min(d.short_side for d in g.detections)

        parent = list(range(n))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for i in range(n):
            (a0, a1), (c0, c1) = spans(groups[i])
            for j in range(i + 1, n):
                (b0, b1), (d0, d1) = spans(groups[j])
                along = min(a1, b1) - max(a0, b0)
                if along < 0.5 * min(a1 - a0, b1 - b0):
                    continue
                across_gap = max(0.0, max(c0, d0) - min(c1, d1))
                if across_gap <= JOIN_GAP_FACTOR * min(unit(groups[i]), unit(groups[j])):
                    parent[find(i)] = find(j)
        merged: dict = {}
        for i in range(n):
            merged.setdefault(find(i), []).append(groups[i])
        out = []
        for members in merged.values():
            if len(members) == 1:
                out.append(members[0])
                continue
            dets = tuple(d for g in members for d in g.detections)
            box = (min(g.box[0] for g in members), min(g.box[1] for g in members),
                   max(g.box[2] for g in members), max(g.box[3] for g in members))
            out.append(LabelGroup(dets, box))
        out.sort(key=lambda g: (g.box[0], g.box[1]))
        return out

    def update(self, groups: Sequence[LabelGroup], t: float, can_trigger: bool = True,
               sharpness_fn=None, why_not: str = "no live picture") -> list[Event]:
        """can_trigger=False: follow labels but decide nothing (e.g. the picture is not live).
        sharpness_fn(box) -> float: label sharpness in this frame (readable mode)."""
        events: list[Event] = []
        groups = self.join_split_groups(groups)
        self.last_groups = groups
        prev_boxes = [tr.box for tr in self.tracks]
        matched = self._associate(groups, t)
        matched_tracks = set(matched.values())
        used_tracks = set()
        self.assignments = {}
        readable_mode = self.zone.trigger_mode == "readable"
        if readable_mode:
            self._forget_after_gap(groups, t, can_trigger)
        for gi, group in enumerate(groups):
            ti = matched.get(gi)
            if ti is None:
                # A fragment of a label that is already matched this frame (e.g. the label
                # is half out of view and its barcodes split into two groups): fold it in.
                host = next((i for i in matched_tracks
                             if overlap_ratio(group.box, prev_boxes[i]) > 0.3), None)
                if host is not None:
                    if not readable_mode:
                        self.tracks[host].values |= group.values
                    self.assignments[gi] = self.tracks[host].id
                    continue
                pos = self.axis_pos(group.center)
                track = Track(next(self._ids), group.box, group.center, pos, pos, t, t)
                self.tracks.append(track)
                ti = len(self.tracks) - 1
            else:
                track = self.tracks[ti]
                track.motion = self._movement(track, group) if readable_mode else None
                new_pos = self.axis_pos(group.center)
                dt = t - track.last_seen
                if dt > 1e-6 and not readable_mode:  # labels placed by hand have no belt speed
                    inst = max(0.0, (new_pos - track.pos) / dt)
                    track.vel = inst if track.vel is None else 0.5 * track.vel + 0.5 * inst
                track.box, track.center = group.box, group.center
                track.pos = new_pos
                track.last_seen = t
                track.frames += 1
            if readable_mode:
                if self._shows_other_label(track, group):
                    # A new label gets a new identity, although it is in the same place. Barcodes,
                    # best image and click results of the two can then never be mixed.
                    events += self._close(track, t)
                    track = self._successor(track, group, t)
                    self.tracks[ti] = track
                if track.motion is not None:
                    track.still = track.still + 1 if track.motion <= self.readable.steady_px else 0
                track.centers.update({d.text: d.center for d in group.detections if d.text})
            else:
                track.values |= group.values
            used_tracks.add(track.id)
            self.assignments[gi] = track.id
            track.max_barcodes = max(track.max_barcodes, len(group.detections))
            track.max_undecoded = max(track.max_undecoded, group.n_undecoded)
            if sharpness_fn is not None and readable_mode:
                track.sharp = float(sharpness_fn(group.box))
            if not can_trigger:
                track.ready_streak = 0
                track.phase = why_not
                track.watch_ref = t
                track.force_from = None
                continue
            ev = self._check_trigger(track, t, group)
            if ev:
                events.append(ev)
            if readable_mode:
                if track.record is not None:
                    self._refresh_recent(track, t)
                late = self._photo_check(track, t) or self._check_time_limit(track, t)
                if late:
                    events.append(late)

        self._merge_duplicates(used_tracks, t)

        alive = []
        timeout = self.det.track_timeout
        if readable_mode and self.readable.force_capture:
            # A label that is hard to read comes and goes: it is gone only after a longer time, or
            # its observe time would start again and again, or it would be captured twice.
            timeout = max(timeout, self.readable.rearm_gap_s)
        for track in self.tracks:
            gone = track.id not in used_tracks and (
                t - track.last_seen > timeout
                or (track.vel and track.predicted_pos(t) > EXIT_POS))  # has left the view
            if gone:
                events += self._close(track, t)
            else:
                alive.append(track)
        self.tracks = alive
        cutoff = t - self.dedupe.window_s
        self._recent_unique = [(ts, vals) for ts, vals in self._recent_unique if ts >= cutoff]
        self._recent_labels = [r for r in self._recent_labels if r[0] >= cutoff]
        return events + self._report_missed(t)

    def _close(self, track: Track, t: float) -> list[Event]:
        """The label left the view or was replaced by another one."""
        events = []
        if track.state in ("triggered", "manual", "suppressed", "late"):
            # Values decoded after the capture still identify this carton.
            self._remember_unique(track, t)
        if self.zone.trigger_mode == "readable":
            check = self._photo_check(track, t, leaving=True)
            if check:
                events.append(check)
            if track.state == "tracking" and track.identity():
                self._maybe_missed.append(self._event(MISSED, track, t, reason=(
                    f"left before it was captured ({track.phase or 'not all green'})")))
        return [*events, self._event(CLOSED, track, t, reason=track.state)]

    def _report_missed(self, t: float, final: bool = False) -> list[Event]:
        """Labels that really were missed: not picked up again as another track (a hand covered it
        for a moment) and not a repeat of a captured label."""
        out, keep = [], []
        for ev in self._maybe_missed:
            values = frozenset(ev.values)
            if any(self._same_label(values, frozenset(tr.values)) for tr in self.tracks) or any(
                    self._same_label(values, seen) for _, seen, _ in self._recent_labels):
                continue
            (out if final or t - ev.time >= MISSED_AFTER_S else keep).append(ev)
        self._maybe_missed = keep
        return out

    def _forget_after_gap(self, groups: Sequence[LabelGroup], t: float, live: bool) -> None:
        """An empty place means the next label is another item, even with identical barcodes. Only a
        live picture counts: a closed camera window is not an empty place."""
        if groups or not live:
            self._empty_since = None
        elif self._empty_since is None:
            self._empty_since = t
        elif 0 < self.readable.rearm_gap_s <= t - self._empty_since:
            self._recent_labels = []

    @staticmethod
    def _movement(track: Track, group: LabelGroup) -> Optional[float]:
        """Pixels the label moved, None if unknown. Measured on each barcode against where it was
        last seen: the label's outline also jumps when a barcode is missed in one frame."""
        moved = [math.dist(d.center, track.centers[d.text]) for d in group.detections
                 if d.text and d.text in track.centers]
        return median(moved) if moved else None

    def _shows_other_label(self, track: Track, group: LabelGroup) -> bool:
        """Count this frame's barcodes for the label, or hold the frame back if it seems to show
        another one. True once it is certain that another label is in this place."""
        values = group.values
        if not values:
            return False
        own = track.identity()
        if not own or values <= own or values >= own:
            track.held = []
            track.counts.update(values)
            track.value_frames += 1
            track.values = set(track.identity() or track.counts)
            return False
        track.held = [*track.held[-59:], values]
        seen = Counter(v for frame in track.held for v in frame)
        return any(c >= SPLIT_FRAMES and v not in own for v, c in seen.items()) and any(
            v not in seen for v in own)

    def _successor(self, old: Track, group: LabelGroup, t: float) -> Track:
        pos = self.axis_pos(group.center)
        new = Track(next(self._ids), group.box, group.center, pos, pos, t, t, frames=len(old.held))
        for values in old.held:
            new.counts.update(values)
        new.value_frames = len(old.held)
        new.values = set(new.identity() or new.counts)
        return new

    def frame_usable(self, track_id: int, values: frozenset) -> bool:
        """May this frame serve as the label's image? Not while it may show another label, nor if
        it holds a barcode that was read only once."""
        if self.zone.trigger_mode != "readable":
            return True
        track = next((tr for tr in self.tracks if tr.id == track_id), None)
        return track is not None and not track.held and all(track.counts[v] >= 2 for v in values)

    def _check_time_limit(self, track: Track, t: float) -> Optional[Event]:
        """Tell the operator (once) that a label in view is not being captured, and watch it afresh:
        if light or focus changed for good, the old best frame can never be matched again."""
        limit = self.readable.max_wait_s
        if limit <= 0 or track.state != "tracking" or track.waiting or t < track.retry_at:
            track.watch_ref = t
            return None
        if track.watch_ref is None:
            track.watch_ref = t
        if t - track.watch_ref < self.readable.observe_s + limit:
            return None
        why = track.phase or "not all barcodes readable"
        track.reset_observe()
        track.watch_ref = t
        if track.alerted:
            return None
        track.alerted = True
        return self._event(TIMEOUT, track, t, reason=f"in view but not captured: {why}")

    def click_done(self, track_id: int, pressed_at: float) -> None:
        """The button was pressed at this time: check the picture around the click."""
        track = next((tr for tr in self.tracks if tr.id == track_id), None)
        if track is not None:
            track.pressed_at = pressed_at

    def _photo_check(self, track: Track, t: float, leaving: bool = False) -> Optional[Event]:
        """The application takes its photo shortly after the click. Did the label move or blur?"""
        if track.at_click is None or track.photo_checked:
            return None
        t0, centers, sharp = track.at_click
        if not leaving and t > t0:
            moved = [math.dist(c, centers[v]) for v, c in track.centers.items() if v in centers]
            if moved and not track.held:
                track.around_click.append((t, median(moved), track.sharp / sharp if sharp > 0 else 1.0))
        if track.pressed_at is None or not (leaving or t >= track.pressed_at + PHOTO_CHECK_S):
            if t - t0 > 5.0:
                track.photo_checked = True  # no result of the click arrived
            return None
        track.photo_checked = True
        seen = [f for f in track.around_click if f[0] <= track.pressed_at + PHOTO_CHECK_S]
        if not seen:
            return self._event(PHOTO_CHECK, track, t, reason="unknown: label not visible after the click")
        far, sharpness = max(f[1] for f in seen), median(f[2] for f in seen)
        problems = []
        if far > 4 * self.readable.steady_px:
            problems.append(f"label moved {far:.0f} px")
        if sharpness < 0.7:
            problems.append(f"only {100 * sharpness:.0f}% as sharp")
        return self._event(PHOTO_CHECK, track, t, reason=(
            "check photo: " + ", ".join(problems) if problems else
            f"ok: moved {far:.0f} px, {100 * sharpness:.0f}% as sharp"))

    def _merge_duplicates(self, updated: set, t: float) -> None:
        """One label sometimes splits into two tracks (e.g. its middle barcodes were missed in a
        frame, so its barcodes formed two groups). Merge tracks whose boxes overlap."""
        self.merged = []
        changed = True
        while changed:
            changed = False
            for a in self.tracks:
                for b in self.tracks:
                    if a is b or (a.id not in updated and b.id not in updated):
                        continue
                    if t - min(a.last_seen, b.last_seen) > MERGE_RECENT_S:
                        continue
                    if a.state != "tracking" and b.state != "tracking":
                        continue  # both already acted: two different labels
                    if overlap_ratio(a.box, b.box) <= MERGE_OVERLAP:
                        continue
                    keep, drop = self._merge_order(a, b)
                    self._absorb(keep, drop)
                    self.tracks.remove(drop)
                    self.merged.append((drop.id, keep.id))
                    for gi, tid in self.assignments.items():
                        if tid == drop.id:
                            self.assignments[gi] = keep.id
                    if drop.id in updated:
                        updated.add(keep.id)
                    changed = True
                    break
                if changed:
                    break

    _STATE_RANK = {"triggered": 3, "manual": 3, "suppressed": 2, "late": 1, "tracking": 0}

    @classmethod
    def _merge_order(cls, a: Track, b: Track) -> tuple:
        """The captured track survives (so its id stays consistent in the log); otherwise the older."""
        ra, rb = cls._STATE_RANK.get(a.state, 0), cls._STATE_RANK.get(b.state, 0)
        if ra != rb:
            return (a, b) if ra > rb else (b, a)
        return (a, b) if a.first_seen <= b.first_seen else (b, a)

    @staticmethod
    def _absorb(keep: Track, drop: Track) -> None:
        keep.values |= drop.values
        keep.counts.update(drop.counts)
        keep.value_frames = max(keep.value_frames, drop.value_frames)
        keep.frames = max(keep.frames, drop.frames)
        keep.first_pos = min(keep.first_pos, drop.first_pos)
        keep.first_seen = min(keep.first_seen, drop.first_seen)
        if drop.last_seen > keep.last_seen:
            keep.box, keep.center, keep.pos = drop.box, drop.center, drop.pos
        keep.last_seen = max(keep.last_seen, drop.last_seen)
        keep.max_barcodes = max(keep.max_barcodes, drop.max_barcodes)
        keep.max_undecoded = max(keep.max_undecoded, drop.max_undecoded)
        if drop.force_from is not None:
            keep.force_from = min(drop.force_from, keep.force_from or drop.force_from)
        if keep.vel is None:
            keep.vel = drop.vel

    def manual_press(self, t: float) -> Event:
        """Operator pressed the capture button: credit it to the label closest to the line."""
        candidates = [tr for tr in self.tracks if tr.state == "tracking"
                      and t - tr.last_seen <= self.det.track_timeout]
        if not candidates:
            return Event(MANUAL, t, None, [], reason="no label in view")
        line = self.zone.trigger_line
        track = min(candidates, key=lambda tr: abs(tr.pos - line))
        track.state = "manual"
        track.trigger_time = t
        self._register_fire(track, t)
        if self.zone.trigger_mode == "readable":
            track.record = frozenset(track.values)
            self._recent_labels.append((t, track.record, track.id))
        return self._event(MANUAL, track, t, reason="credited to label in view")

    def flush(self, t: float) -> list[Event]:
        """Close every open track (on shutdown)."""
        events = [ev for tr in self.tracks for ev in self._close(tr, t)]
        self.tracks = []
        return events + self._report_missed(t, final=True)

    # --- internals ----------------------------------------------------------
    def _shift(self, center: tuple, d_pos: float) -> tuple:
        """Move a point d_pos zone lengths along the belt direction."""
        _, _, w, h = self.zone_rect
        cx, cy = center
        return {"left_to_right": (cx + d_pos * w, cy), "right_to_left": (cx - d_pos * w, cy),
                "top_to_bottom": (cx, cy + d_pos * h), "bottom_to_top": (cx, cy - d_pos * h)}[self.zone.direction]

    def _associate(self, groups: Sequence[LabelGroup], t: float) -> dict:
        max_dist = self.det.max_jump * self._diag
        pairs = []
        for gi, g in enumerate(groups):
            for ti, tr in enumerate(self.tracks):
                # Labels on a belt only move forward. Rejecting backward jumps stops a stalled
                # track from latching onto the next carton entering the view.
                if (self.zone.trigger_mode != "readable"
                        and self.axis_pos(g.center) < tr.pos - BACKWARD_TOLERANCE):
                    continue
                # Compare with where the label should be by now, not where it was last seen:
                # a track that lost its label must not pick up the next carton's label.
                dist = math.dist(g.center, self._shift(tr.center, tr.predicted_pos(t) - tr.pos))
                shares_value = bool(g.values & tr.values)
                overlap = overlap_ratio(g.box, tr.box)
                if dist > max_dist:
                    continue
                if shares_value:
                    # Supporting evidence only: consecutive cartons often share a part number,
                    # so a shared value never allows a longer jump.
                    cost = dist / (max_dist * 10)
                elif overlap > 0.2:
                    cost = 0.5 - 0.4 * overlap   # boxes overlap: same label, centre may jump at edges
                elif dist <= max_dist:
                    cost = 1.0 + dist / max_dist
                else:
                    continue
                pairs.append((cost, gi, ti))
        pairs.sort()
        matched: dict = {}
        taken = set()
        for _, gi, ti in pairs:
            if gi in matched or ti in taken:
                continue
            matched[gi] = ti
            taken.add(ti)
        return matched

    def _label_readable(self, track: Track, group: Optional[LabelGroup]) -> bool:
        """readable mode: is every barcode of the label read in this frame?"""
        if group is None:
            return False
        r = self.readable
        decoded = {d.text for d in group.detections if d.text}
        if len(decoded) < r.min_barcodes:
            return False
        if r.require_all and group.n_undecoded:
            return False
        if r.require_inside:
            zx, zy, zw, zh = self.zone_rect
            x0, y0, x1, y1 = group.box
            if x0 < zx + 2 or y0 < zy + 2 or x1 > zx + zw - 2 or y1 > zy + zh - 2:
                return False
        return all(any(v.startswith(p) for v in track.values) for p in r.required_prefixes)

    @staticmethod
    def _same_label(a: frozenset, b: frozenset) -> bool:
        """Two complete reads of the same label: one barcode list contains the other (a barcode
        such as the square code may be read in one frame and not in another). Labels that each
        have a barcode the other lacks (another serial, lot or sticker) are different."""
        return bool(a) and bool(b) and (a <= b or a >= b)

    def _check_readable(self, track: Track, t: float, group: Optional[LabelGroup]) -> Optional[Event]:
        readable = self._label_readable(track, group)
        current = frozenset(d.text for d in group.detections if d.text) if group is not None else frozenset()
        if track.record is not None:
            return None  # this label is handled; another label in its place gets its own track
        if track.held:
            track.ready_streak = 0
            track.phase = "label changing"
            return None
        track.ready_streak = track.ready_streak + 1 if readable else 0
        if self.readable.force_capture:
            return self._force(track, t, group)
        if track.ready_streak < self.readable.stable_frames:
            track.waiting = False
            if track.observe_start is not None:
                track.phase = "not all green"
            return None
        match_note = self._observe_and_match(track, t, current)
        if match_note is None:
            track.waiting = False
            return None
        if t < track.retry_at:
            track.phase = f"click failed, retrying in {track.retry_at - t:.0f} s"
            return None
        # Cooldown after the previous capture: wait (the label stays a candidate) instead of
        # giving up on it, so the next sticker shown during the cooldown is captured after it.
        wait = max(self.readable.cooldown_s, self.dedupe.min_interval_ms / 1000.0)
        if self._last_fire is not None and t - self._last_fire < wait:
            track.waiting = True
            return None
        track.waiting = False
        # Only confirmed barcodes count, never a one-off misread.
        values = (track.confirmed or frozenset()) | frozenset(
            v for v in current | frozenset(track.values) if track.counts[v] >= self.readable.confirm_reads)
        track.values = set(values)
        for _, seen, tid in self._recent_labels:
            if self._same_label(values, seen):
                track.state, track.record = "suppressed", seen
                return self._event(SUPPRESSED, track, t, reason=f"same label as #{tid} (same barcodes)")
        return self._capture(track, values, t, match_note)

    def _capture(self, track: Track, values: frozenset, t: float, reason: str) -> Event:
        track.state, track.record = "triggered", values
        track.trigger_time = t
        track.phase = ""
        track.at_click, track.around_click = (t, dict(track.centers), track.sharp), []
        track.pressed_at, track.photo_checked = None, False
        self._register_fire(track, t)
        self._recent_labels.append((t, values, track.id))
        return self._event(TRIGGER, track, t, reason=reason)

    def _force(self, track: Track, t: float, group: LabelGroup) -> Optional[Event]:
        """force_capture: click once observe_s after the label was first seen, whatever its quality
        and even if it was captured before. Only the cooldown and the retry pause still apply."""
        r = self.readable
        if track.force_from is None:
            track.force_from = t
        elapsed = t - track.force_from
        if elapsed < r.observe_s:
            track.phase = f"observing {elapsed:.1f}/{r.observe_s:g} s"
            return None
        if t < track.retry_at:
            track.phase = f"click failed, retrying in {track.retry_at - t:.0f} s"
            return None
        wait = max(r.cooldown_s, self.dedupe.min_interval_ms / 1000.0)
        track.waiting = self._last_fire is not None and t - self._last_fire < wait
        if track.waiting:
            return None
        read = sum(1 for d in group.detections if d.text)
        track.values = set(v for v in track.values if track.counts[v] >= r.confirm_reads)
        return self._capture(track, frozenset(track.values), t, (
            f"forced after {r.observe_s:g} s: {read} of {len(group.detections)} barcodes read"))

    def _learn_best(self, track: Track) -> None:
        """End of the observe phase: what does this label look like at its best?

        A barcode counts only if it was read in several frames, and the sharpest single frame is
        ignored: one misread or one freak frame would set a target the label never reaches again."""
        n = len(track.observed)
        seen = Counter(v for values, _ in track.observed for v in values)
        need = max(self.readable.confirm_reads, math.ceil(CONFIRM_FRACTION * n))
        track.confirmed = frozenset(v for v, c in seen.items() if c >= need)
        track.best_green = max((len(v & track.confirmed) for v, _ in track.observed), default=0)
        sharp = sorted((s for v, s in track.observed
                        if len(v & track.confirmed) == track.best_green), reverse=True)
        track.best_sharp = sharp[min(1, len(sharp) - 1)] if sharp else 0.0
        track.observed = []

    def _observe_and_match(self, track: Track, t: float, current: frozenset) -> Optional[str]:
        """Observe phase, then wait for a frame as good as the best one. Returns the reason text
        when this frame should be captured, None otherwise (track.phase says why)."""
        r = self.readable
        if any(track.counts[v] < r.confirm_reads for v in current):
            track.phase = "confirming barcodes"
            if r.observe_s <= 0:
                return None
        if r.observe_s <= 0:
            return f"all barcodes read for {track.ready_streak} frames"
        if track.observe_start is None:
            track.observe_start = t
        elapsed = t - track.observe_start
        if elapsed < r.observe_s:
            track.observed.append((current, track.sharp))
            track.phase = f"observing {elapsed:.1f}/{r.observe_s:g} s"
            return None
        if track.confirmed is None:
            self._learn_best(track)
        if any(track.counts[v] < r.confirm_reads for v in current):
            return None  # a barcode not yet read often enough: may be a misread
        n_green = len(current & track.confirmed)
        pct = 100.0 * track.sharp / track.best_sharp if track.best_sharp > 0 else 100.0
        if n_green < track.best_green:
            track.phase = f"waiting for best: {n_green}/{track.best_green} barcodes"
            return None
        if pct < 100.0 * r.match_ratio:
            track.phase = f"waiting for best: {pct:.0f}% sharp (need {100 * r.match_ratio:.0f}%)"
            return None
        if track.still < r.steady_frames:
            track.phase = "hold still"
            return None
        track.phase = "matches best"
        return (f"matches best frame of the {r.observe_s:g} s observe phase: {n_green} barcodes, "
                f"{pct:.0f}% as sharp, after {elapsed:.1f} s")

    def _refresh_recent(self, track: Track, t: float) -> None:
        """readable mode: a handled label is still in view. Restart its duplicate memory, so
        dedupe.window_s counts from when it was last seen, however long it stays; and add barcodes
        read after the capture, so its duplicate tracks are recognised."""
        if track.held:
            return  # may be another label
        old = track.record
        if track.state == "triggered":
            track.record = track.record | track.identity()
        self._recent_labels = [
            (t, vals | track.record, tid) if tid == track.id or vals == old else (ts, vals, tid)
            for ts, vals, tid in self._recent_labels]

    def click_failed(self, track_id: int, t: float) -> bool:
        """readable mode: the button was NOT pressed, so the label is not captured after all. Forget
        the capture and try again shortly. Returns False if the label has already left the view (it
        is then captured normally when it is shown again)."""
        if self.zone.trigger_mode != "readable":
            return False
        known = next((sorted(vals) for _, vals, tid in self._recent_labels if tid == track_id), [])
        self._recent_labels = [r for r in self._recent_labels if r[2] != track_id]
        if known and self._last_fire_id == track_id:
            self._last_fire = self._previous_fire
        track = next((tr for tr in self.tracks if tr.id == track_id and tr.state == "triggered"), None)
        if track is None:
            if known:
                self._maybe_missed.append(Event(MISSED, t, track_id, known,
                                                reason="click failed and the label has left"))
            return False
        track.state, track.record, track.trigger_time = "tracking", None, None
        track.at_click = None
        track.failed_clicks += 1
        track.retry_at = t + min(10.0, 2.0 ** (track.failed_clicks - 1))
        return True

    def _check_trigger(self, track: Track, t: float, group: Optional[LabelGroup] = None) -> Optional[Event]:
        if self.zone.trigger_mode == "readable" and track.record is not None:
            return self._check_readable(track, t, group)  # may re-arm for a new label in its place
        if track.state != "tracking" or track.frames < self.det.min_frames:
            if self.zone.trigger_mode == "readable" and track.state == "tracking":
                # Count readable frames from the start; min_frames only delays the decision.
                track.ready_streak = track.ready_streak + 1 if self._label_readable(track, group) else 0
            return None
        if self.zone.trigger_mode == "readable":
            return self._check_readable(track, t, group)
        line = self.zone.trigger_line
        if track.pos < line:
            return None
        if track.first_pos > line + self.zone.late_margin:
            track.state = "late"
            return self._event(LATE, track, t, reason="first seen past the trigger line")

        reason = "crossed trigger line" if track.first_pos < line else "appeared at trigger line"
        if self._last_fire is not None and (t - self._last_fire) * 1000 < self.dedupe.min_interval_ms:
            track.state = "suppressed"
            return self._event(SUPPRESSED, track, t, reason="min_interval")
        twin = self._captured_on_same_stretch(track, t)
        if twin is not None:
            track.state = "suppressed"
            return self._event(SUPPRESSED, track, t, reason=f"same label as #{twin.id} (same stretch of belt)")
        uniq = unique_values(track.values, self.dedupe.unique_prefixes)
        if uniq:
            for _, recent in self._recent_unique:
                if uniq & recent:
                    track.state = "suppressed"
                    return self._event(SUPPRESSED, track, t,
                                       reason="duplicate of " + ",".join(sorted(uniq & recent)))
        track.state = "triggered"
        track.trigger_time = t
        self._register_fire(track, t)
        return self._event(TRIGGER, track, t, reason=reason)

    def _span(self, box: tuple) -> tuple:
        x0, y0, x1, y1 = box
        horizontal = self.zone.direction in ("left_to_right", "right_to_left")
        return (x0, x1) if horizontal else (y0, y1)

    def _captured_on_same_stretch(self, track: Track, t: float) -> Optional[Track]:
        """A captured label whose predicted position still covers the same stretch of belt as
        this one: on a single-lane belt that is the same carton, seen as a separate piece
        (happens with heavy blur, when a label is only detected in fragments)."""
        a0, a1 = self._span(track.box)
        _, _, w, h = self.zone_rect
        length = w if self.zone.direction in ("left_to_right", "right_to_left") else h
        sign = 1 if self.zone.direction in ("left_to_right", "top_to_bottom") else -1
        for other in self.tracks:
            if other is track or other.state not in ("triggered", "manual"):
                continue
            if t - other.last_seen > self.det.track_timeout:
                continue
            shift = sign * (other.predicted_pos(t) - other.pos) * length
            b0, b1 = self._span(other.box)
            b0, b1 = b0 + shift, b1 + shift
            overlap = min(a1, b1) - max(a0, b0)
            if overlap >= SAME_STRETCH_OVERLAP * min(a1 - a0, b1 - b0):
                return other
        return None

    def _register_fire(self, track: Track, t: float) -> None:
        self._previous_fire, self._last_fire, self._last_fire_id = self._last_fire, t, track.id
        self._remember_unique(track, t)

    def _remember_unique(self, track: Track, t: float) -> None:
        uniq = unique_values(track.values, self.dedupe.unique_prefixes)
        if uniq:
            self._recent_unique.append((t, uniq))

    def _event(self, kind: str, track: Track, t: float, reason: str = "") -> Event:
        return Event(kind, t, track.id, sorted(track.values), track.box, reason,
                     track.max_barcodes, track.max_undecoded)
