"""Synthetic conveyor: cartons with multi-barcode labels moving through the view.

Used by the test suite and by ``conveyor-capture selftest`` to prove an install works
end to end without a camera.
"""

from __future__ import annotations

from typing import Iterator, Sequence

import cv2
import numpy as np
import zxingcpp

from conveyor_capture.sources import FrameSource, SourceFinished


def make_label(values: Sequence[str], bar_height: int = 46, module: int = 2,
               fmt: str = "Code128") -> np.ndarray:
    """White label (grayscale) with one 1D barcode per value, stacked vertically."""
    bfmt = zxingcpp.barcode_format_from_str(fmt)
    codes = []
    for v in values:
        img = np.array(zxingcpp.create_barcode(v, bfmt).to_image(scale=module))
        img = cv2.resize(img, (img.shape[1], bar_height), interpolation=cv2.INTER_NEAREST)
        codes.append(img)
    pad = 14
    width = max(c.shape[1] for c in codes) + 2 * pad
    height = sum(c.shape[0] + 22 for c in codes) + pad
    label = np.full((height, width), 250, np.uint8)
    y = pad
    for c in codes:
        label[y:y + c.shape[0], pad:pad + c.shape[1]] = c
        y += c.shape[0] + 22
    return label


def conveyor_frames(cartons: Sequence[Sequence[str]], size: tuple = (1280, 720),
                    speed_px: int = 22, spacing_px: int = 260, blur_px: int = 0,
                    fps: float = 30.0, seed: int = 1) -> Iterator[tuple]:
    """Yield (bgr_frame, t) for cartons moving left to right across the frame."""
    w, h = size
    rng = np.random.default_rng(seed)
    items = []
    x = -50
    for values in cartons:
        label = make_label(values)
        lh, lw = label.shape
        box_w, box_h = lw + 120, min(h - 40, lh + 140)
        items.append({"label": label, "box": (box_w, box_h), "x": x - box_w})
        x -= box_w + spacing_px
    background = rng.normal(70, 6, (h, w)).clip(0, 255).astype(np.uint8)
    # Belt edges and rollers give the empty belt some structure.
    background[: h // 10] = 40
    background[-h // 10:] = 40
    frame_i = 0
    while True:
        frame = background.copy()
        visible = False
        for it in items:
            bx = it["x"] + frame_i * speed_px
            box_w, box_h = it["box"]
            by = (h - box_h) // 2
            if bx >= w or bx + box_w <= 0:
                continue
            visible = True
            carton = np.full((box_h, box_w), 150, np.uint8)
            lab = it["label"]
            ly, lx = (box_h - lab.shape[0]) // 2, 60
            carton[ly:ly + lab.shape[0], lx:lx + lab.shape[1]] = lab
            x0, x1 = max(0, bx), min(w, bx + box_w)
            frame[by:by + box_h, x0:x1] = carton[:, x0 - bx:x1 - bx]
        all_left = all(it["x"] + frame_i * speed_px >= w for it in items)
        if all_left:
            return
        if blur_px > 1:
            k = np.zeros((1, blur_px), np.float32)
            k[0, :] = 1.0 / blur_px
            frame = cv2.filter2D(frame, -1, k)
        noise = rng.normal(0, 2, frame.shape)
        frame = (frame + noise).clip(0, 255).astype(np.uint8)
        yield cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR), frame_i / fps
        frame_i += 1
        if not visible and frame_i > 10000:
            return


class SyntheticSource(FrameSource):
    name = "synthetic"

    def __init__(self, cartons: Sequence[Sequence[str]] = (), frames=None, **kwargs):
        """Cartons on a moving belt, or any frame iterator (e.g. station_frames(...))."""
        self._gen = frames if frames is not None else conveyor_frames(cartons, **kwargs)

    def read(self, timeout: float = 1.0):
        try:
            return next(self._gen)
        except StopIteration:
            raise SourceFinished() from None


DEMO_CARTONS = [
    ["P74HC595D", "Q2500", "1TLOT2291", "S000184421"],
    ["P74HC595D", "Q2500", "1TLOT2291", "S000184422"],   # same part, next carton
    ["PLM358DR", "Q1000", "1TLOT9917", "S000771010"],
]


def station_frames(labels: Sequence[Sequence[str]], size: tuple = (1280, 720), move_frames: int = 8,
                   still_frames: int = 30, gap_frames: int = 10, blur_px: int = 7, fps: float = 30.0,
                   seed: int = 1) -> Iterator[tuple]:
    """Labels placed under the camera one at a time: each slides in quickly (motion-blurred),
    stays still, slides out, then the station is empty for a moment. Yields (bgr_frame, t)."""
    w, h = size
    rng = np.random.default_rng(seed)
    background = rng.normal(70, 6, (h, w)).clip(0, 255).astype(np.uint8)
    frame_i = 0

    def render(label, x, blur):
        frame = background.copy()
        if label is not None:
            lh, lw = label.shape
            y = (h - lh) // 2
            x0, x1 = max(0, x), min(w, x + lw)
            if x1 > x0:
                frame[y:y + lh, x0:x1] = label[:, x0 - x:x1 - x]
        if blur > 1:
            k = np.zeros((1, blur), np.float32)
            k[0, :] = 1.0 / blur
            frame = cv2.filter2D(frame, -1, k)
        frame = (frame + rng.normal(0, 2, frame.shape)).clip(0, 255).astype(np.uint8)
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)

    for values in labels:
        label = make_label(values)
        target = (w - label.shape[1]) // 2
        path = ([int(-label.shape[1] + (target + label.shape[1]) * (k + 1) / move_frames) for k in range(move_frames)]
                + [target] * still_frames
                + [int(target + (w - target) * (k + 1) / move_frames) for k in range(move_frames)])
        for k, x in enumerate(path):
            moving = k < move_frames or k >= move_frames + still_frames
            yield render(label, x, blur_px if moving else 0), frame_i / fps
            frame_i += 1
        for _ in range(gap_frames):
            yield render(None, 0, 0), frame_i / fps
            frame_i += 1
