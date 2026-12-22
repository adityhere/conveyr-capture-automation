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
from typing import Iterable, Optional, Sequence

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
    # readable mode: barcodes of the label this track captured (or was found to duplicate).
    record: Optional[frozenset] = None
    # readable mode, observe-then-match: label sharpness and movement in the current frame,
    # the best frame seen during the observe phase, and a status text for the preview.
    sharp: float = 0.0
    motion: float = 0.0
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
               sharpness_fn=None) -> list[Event]:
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
        for gi, group in enumerate(groups):
            ti = matched.get(gi)
            if ti is None:
                # A fragment of a label that is already matched this frame (e.g. the label
                # is half out of view and its barcodes split into two groups): fold it in.
                host = next((i for i in matched_tracks
                             if overlap_ratio(group.box, prev_boxes[i]) > 0.3), None)
                if host is not None:
                    self.tracks[host].values |= group.values
                    self.assignments[gi] = self.tracks[host].id
                    continue
                pos = self.axis_pos(group.center)
                track = Track(next(self._ids), group.box, group.center, pos, pos, t, t)
                self.tracks.append(track)
            else:
                track = self.tracks[ti]
                track.motion = math.dist(group.center, track.center)
                new_pos = self.axis_pos(group.center)
                dt = t - track.last_seen
                if dt > 1e-6:
                    inst = max(0.0, (new_pos - track.pos) / dt)
                    track.vel = inst if track.vel is None else 0.5 * track.vel + 0.5 * inst
                track.box, track.center = group.box, group.center
                track.pos = new_pos
                track.last_seen = t
                track.frames += 1
            used_tracks.add(track.id)
            self.assignments[gi] = track.id
            if self.zone.trigger_mode == "readable" and track.record is not None and group.values:
                # A captured label: learn barcodes read later (e.g. the square code), but only from
                # frames that are mostly this label, never from the next sticker shown in its place.
                if 2 * len(group.values & track.record) > len(group.values):
                    track.values |= group.values
            else:
                track.values |= group.values
            track.max_barcodes = max(track.max_barcodes, len(group.detections))
            track.max_undecoded = max(track.max_undecoded, group.n_undecoded)
            if sharpness_fn is not None and self.zone.trigger_mode == "readable":
                track.sharp = float(sharpness_fn(group.box))
            if not can_trigger:
                track.ready_streak = 0
                track.phase = "no live picture"
                continue
            ev = self._check_trigger(track, t, group)
            if ev:
                events.append(ev)
            if track.record is not None and self.zone.trigger_mode == "readable":
                self._refresh_recent(track, group.values, t)

        self._merge_duplicates(used_tracks, t)

        alive = []
        for track in self.tracks:
            gone = track.id not in used_tracks and (
                t - track.last_seen > self.det.track_timeout
                or (track.vel and track.predicted_pos(t) > EXIT_POS))  # has left the view
            if gone:
                if track.state in ("triggered", "manual", "suppressed", "late"):
                    # Values decoded after the capture still identify this carton.
                    self._remember_unique(track, t)
                if track.state == "triggered":
                    # readable mode: remember every barcode read while the label was in view.
                    self._recent_labels = [(ts, frozenset(track.values) | vals, tid) if tid == track.id
                                           else (ts, vals, tid) for ts, vals, tid in self._recent_labels]
                events.append(self._event(CLOSED, track, t, reason=track.state))
            else:
                alive.append(track)
        self.tracks = alive
        cutoff = t - self.dedupe.window_s
        self._recent_unique = [(ts, vals) for ts, vals in self._recent_unique if ts >= cutoff]
        self._recent_labels = [r for r in self._recent_labels if r[0] >= cutoff]
        return events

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
        keep.frames = max(keep.frames, drop.frames)
        keep.first_pos = min(keep.first_pos, drop.first_pos)
        keep.first_seen = min(keep.first_seen, drop.first_seen)
        if drop.last_seen > keep.last_seen:
            keep.box, keep.center, keep.pos = drop.box, drop.center, drop.pos
        keep.last_seen = max(keep.last_seen, drop.last_seen)
        keep.max_barcodes = max(keep.max_barcodes, drop.max_barcodes)
        keep.max_undecoded = max(keep.max_undecoded, drop.max_undecoded)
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
        return self._event(MANUAL, track, t, reason="credited to label in view")

    def flush(self, t: float) -> list[Event]:
        """Close every open track (on shutdown)."""
        events = [self._event(CLOSED, tr, t, reason=tr.state) for tr in self.tracks]
        self.tracks = []
        return events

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
                if self.axis_pos(g.center) < tr.pos - BACKWARD_TOLERANCE:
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
            if not (readable and not self._same_label(current, track.record)):
                return None  # still the label already handled
            # Another label in the same place (second sticker, next reel): start over with it.
            track.state, track.record = "tracking", None
            track.values = set(current)
            track.ready_streak = 0
            track.reset_observe()
        track.ready_streak = track.ready_streak + 1 if readable else 0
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
        # After an observe phase only barcodes confirmed by it count, not a one-off misread.
        values = track.confirmed if track.confirmed else frozenset(track.values) | current
        track.values = set(values)
        for _, seen, tid in self._recent_labels:
            if self._same_label(values, seen):
                track.state, track.record = "suppressed", seen
                return self._event(SUPPRESSED, track, t, reason=f"same label as #{tid} (same barcodes)")
        track.state, track.record = "triggered", values
        track.trigger_time = t
        track.phase = ""
        self._register_fire(track, t)
        self._recent_labels.append((t, values, track.id))
        return self._event(TRIGGER, track, t, reason=match_note)

    def _learn_best(self, track: Track) -> None:
        """End of the observe phase: what does this label look like at its best?

        A barcode counts only if it was read in several frames, and the sharpest single frame is
        ignored: one misread or one freak frame would set a target the label never reaches again."""
        n = len(track.observed)
        seen = Counter(v for values, _ in track.observed for v in values)
        need = max(2, math.ceil(CONFIRM_FRACTION * n)) if n > 2 else 1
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
        n_green = len(current & track.confirmed)
        pct = 100.0 * track.sharp / track.best_sharp if track.best_sharp > 0 else 100.0
        if n_green < track.best_green:
            track.phase = f"waiting for best: {n_green}/{track.best_green} barcodes"
            return None
        if pct < 100.0 * r.match_ratio:
            track.phase = f"waiting for best: {pct:.0f}% sharp (need {100 * r.match_ratio:.0f}%)"
            return None
        if track.motion > r.steady_px:
            track.phase = "hold still"
            return None
        track.phase = "matches best"
        return (f"matches best frame of the {r.observe_s:g} s observe phase: {n_green} barcodes, "
                f"{pct:.0f}% as sharp, after {elapsed:.1f} s")

    def _refresh_recent(self, track: Track, seen_now: Iterable[str], t: float) -> None:
        """readable mode: a handled label is still in view. Restart its duplicate memory, so
        dedupe.window_s counts from when it was last seen, however long it stays; and add barcodes
        read after the capture, so its duplicate tracks are recognised."""
        seen_now = frozenset(seen_now)
        if seen_now and 2 * len(seen_now & track.record) <= len(seen_now):
            return  # mostly another label's barcodes
        old = track.record
        if track.state == "triggered":
            track.record = frozenset(track.values)
        self._recent_labels = [
            (t, vals | track.record, tid) if tid == track.id or vals == old else (ts, vals, tid)
            for ts, vals, tid in self._recent_labels]

    def click_failed(self, track_id: int, t: float) -> bool:
        """readable mode: the button was NOT pressed, so the label is not captured after all. Forget
        the capture and try again shortly. Returns False if the label has already left the view (it
        is then captured normally when it is shown again)."""
        if self.zone.trigger_mode != "readable":
            return False
        known = any(tid == track_id for _, _, tid in self._recent_labels)
        self._recent_labels = [r for r in self._recent_labels if r[2] != track_id]
        if known:
            self._last_fire = self._previous_fire
        track = next((tr for tr in self.tracks if tr.id == track_id and tr.state == "triggered"), None)
        if track is None:
            return False
        track.state, track.record, track.trigger_time = "tracking", None, None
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
        self._previous_fire, self._last_fire = self._last_fire, t
        self._remember_unique(track, t)

    def _remember_unique(self, track: Track, t: float) -> None:
        uniq = unique_values(track.values, self.dedupe.unique_prefixes)
        if uniq:
            self._recent_unique.append((t, uniq))

    def _event(self, kind: str, track: Track, t: float, reason: str = "") -> Event:
        return Event(kind, t, track.id, sorted(track.values), track.box, reason,
                     track.max_barcodes, track.max_undecoded)
