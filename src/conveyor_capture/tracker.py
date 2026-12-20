"""Follow labels across frames and decide when to capture: once per label, at the trigger line."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Optional, Sequence

from conveyor_capture.config import DedupeConfig, DetectionConfig, ZoneConfig
from conveyor_capture.detector import overlap_ratio
from conveyor_capture.grouping import LabelGroup
from conveyor_capture.parsing import unique_values

# Event kinds
TRIGGER = "trigger"          # capture now
SUPPRESSED = "suppressed"    # would trigger, but a rule blocked it (see reason)
LATE = "late"                # first seen well past the line: treated as already captured
MANUAL = "manual"            # operator pressed the wireless button
CLOSED = "closed"            # label left the view; final list of everything decoded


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
                 zone_rect: tuple):
        self.zone = zone
        self.det = detection
        self.dedupe = dedupe
        self.set_zone_rect(zone_rect)
        self.tracks: list[Track] = []
        self._ids = itertools.count(1)
        self._last_fire: Optional[float] = None
        self._recent_unique: list[tuple] = []  # (time, set of unique values)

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
    def update(self, groups: Sequence[LabelGroup], t: float) -> list[Event]:
        events: list[Event] = []
        prev_boxes = [tr.box for tr in self.tracks]
        matched = self._associate(groups)
        matched_tracks = set(matched.values())
        used_tracks = set()
        for gi, group in enumerate(groups):
            ti = matched.get(gi)
            if ti is None:
                # A fragment of a label that is already matched this frame (e.g. the label
                # is half out of view and its barcodes split into two groups): fold it in.
                host = next((i for i in matched_tracks
                             if overlap_ratio(group.box, prev_boxes[i]) > 0.3), None)
                if host is not None:
                    self.tracks[host].values |= group.values
                    continue
                pos = self.axis_pos(group.center)
                track = Track(next(self._ids), group.box, group.center, pos, pos, t, t)
                self.tracks.append(track)
            else:
                track = self.tracks[ti]
                track.box, track.center = group.box, group.center
                track.pos = self.axis_pos(group.center)
                track.last_seen = t
                track.frames += 1
            used_tracks.add(track.id)
            track.values |= group.values
            track.max_barcodes = max(track.max_barcodes, len(group.detections))
            track.max_undecoded = max(track.max_undecoded, group.n_undecoded)
            ev = self._check_trigger(track, t)
            if ev:
                events.append(ev)

        alive = []
        for track in self.tracks:
            if track.id not in used_tracks and t - track.last_seen > self.det.track_timeout:
                if track.state in ("triggered", "manual", "suppressed", "late"):
                    # Values decoded after the capture still identify this carton.
                    self._remember_unique(track, t)
                events.append(self._event(CLOSED, track, t, reason=track.state))
            else:
                alive.append(track)
        self.tracks = alive
        cutoff = t - self.dedupe.window_s
        self._recent_unique = [(ts, vals) for ts, vals in self._recent_unique if ts >= cutoff]
        return events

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
    def _associate(self, groups: Sequence[LabelGroup]) -> dict:
        max_dist = self.det.max_jump * self._diag
        pairs = []
        for gi, g in enumerate(groups):
            for ti, tr in enumerate(self.tracks):
                dist = math.dist(g.center, tr.center)
                shares_value = bool(g.values & tr.values)
                overlap = overlap_ratio(g.box, tr.box)
                if shares_value and dist <= 2 * max_dist:
                    cost = dist / (max_dist * 10)  # a shared barcode value is strong evidence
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

    def _check_trigger(self, track: Track, t: float) -> Optional[Event]:
        if track.state != "tracking" or track.frames < self.det.min_frames:
            return None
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

    def _register_fire(self, track: Track, t: float) -> None:
        self._last_fire = t
        self._remember_unique(track, t)

    def _remember_unique(self, track: Track, t: float) -> None:
        uniq = unique_values(track.values, self.dedupe.unique_prefixes)
        if uniq:
            self._recent_unique.append((t, uniq))

    def _event(self, kind: str, track: Track, t: float, reason: str = "") -> Event:
        return Event(kind, t, track.id, sorted(track.values), track.box, reason,
                     track.max_barcodes, track.max_undecoded)
