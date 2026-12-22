"""Group barcodes that sit close together into one label."""

from __future__ import annotations

from dataclasses import dataclass
from statistics import median
from typing import Sequence

from conveyor_capture.detector import Detection


@dataclass(frozen=True)
class LabelGroup:
    detections: tuple
    box: tuple

    @property
    def center(self) -> tuple:
        x0, y0, x1, y1 = self.box
        return ((x0 + x1) / 2.0, (y0 + y1) / 2.0)

    @property
    def values(self) -> frozenset:
        return frozenset(d.text for d in self.detections if d.text)

    @property
    def n_undecoded(self) -> int:
        return sum(1 for d in self.detections if not d.text)


def _near(a: Detection, b: Detection, gap_factor: float, typical: float) -> bool:
    # At least the typical height: a barcode reported as a thin sliver still belongs to its label.
    gap = gap_factor * max(typical, min(a.short_side, b.short_side))
    ax0, ay0, ax1, ay1 = a.box
    bx0, by0, bx1, by1 = b.box
    dx = max(0.0, max(ax0, bx0) - min(ax1, bx1))
    dy = max(0.0, max(ay0, by0) - min(ay1, by1))
    return dx <= gap and dy <= gap


def group_detections(dets: Sequence[Detection], gap_factor: float) -> list[LabelGroup]:
    n = len(dets)
    parent = list(range(n))
    typical = median(d.short_side for d in dets) if dets else 0.0

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            if _near(dets[i], dets[j], gap_factor, typical):
                parent[find(i)] = find(j)

    clusters: dict = {}
    for i in range(n):
        clusters.setdefault(find(i), []).append(dets[i])

    groups = []
    for members in clusters.values():
        box = (
            min(d.box[0] for d in members),
            min(d.box[1] for d in members),
            max(d.box[2] for d in members),
            max(d.box[3] for d in members),
        )
        groups.append(LabelGroup(tuple(members), box))
    groups.sort(key=lambda g: (g.box[0], g.box[1]))
    return groups
