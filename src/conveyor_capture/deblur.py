"""Recover barcodes smeared by conveyor motion.

Motion along the belt blurs every frame by the same amount, because belt speed and camera
exposure are constant. The blur is a 1D smear of length L pixels along the belt direction,
which Wiener deconvolution can largely undo once L is known. L is found by trying lengths
until the barcode decodes; the lengths that worked are remembered and tried first, so after
the first success a blurred barcode usually costs 1-3 attempts (about 1.5 ms each for one
barcode-sized patch).

Deblurring helps when the blur is up to a few times the width of the thinnest bar. It does
not replace a shorter exposure and more light, which remain the real fix.
"""

from __future__ import annotations

import threading
import time
from collections import Counter, deque
from typing import Optional, Sequence

import cv2
import numpy as np
import zxingcpp

from conveyor_capture.config import DeblurConfig

HORIZONTAL = ("left_to_right", "right_to_left")


def wiener_deblur(gray: np.ndarray, length: int, noise: float, horizontal: bool = True) -> np.ndarray:
    """Undo a uniform motion smear of `length` px along rows (horizontal) or columns."""
    if length < 2:
        return gray
    img = gray if horizontal else gray.T
    pad = 2 * length
    f = cv2.copyMakeBorder(img, 0, 0, pad, pad, cv2.BORDER_REPLICATE).astype(np.float32) / 255.0
    w = f.shape[1]
    psf = np.zeros(w, np.float32)
    psf[:length] = 1.0 / length
    psf = np.roll(psf, -(length // 2))
    P = np.fft.rfft(psf)
    G = np.fft.rfft(f, axis=1)
    R = np.fft.irfft(G * (np.conj(P) / (np.abs(P) ** 2 + noise)), n=w, axis=1)
    out = np.clip(R[:, pad:pad + img.shape[1]] * 255.0, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(out if horizontal else out.T)


def sharpen(gray: np.ndarray, amount: float = 1.5) -> np.ndarray:
    blurred = cv2.GaussianBlur(gray, (0, 0), 2)
    return cv2.addWeighted(gray, 1 + amount, blurred, -amount, 0)


class Deblurrer:
    def __init__(self, cfg: DeblurConfig, direction: str, formats, try_rotate: bool = True):
        self.cfg = cfg
        self.horizontal = direction in HORIZONTAL
        self.formats = formats
        self.try_rotate = try_rotate
        self.grid = [(L, k) for L in range(max(2, cfg.min_length), cfg.max_length + 1)
                     for k in cfg.noise_levels]
        self._cursor = 0  # where the full-grid search continues next time
        self._wins: Counter = Counter()
        self._recent: deque = deque(maxlen=50)
        # Used from the detection loop and the best-image thread.
        self._lock = threading.Lock()
        self.attempts = 0
        self.rescued = 0

    @property
    def estimated_length(self) -> Optional[int]:
        """Most common blur length that recently made a barcode decode."""
        with self._lock:
            if not self._recent:
                return None
            return Counter(L for L, _ in self._recent).most_common(1)[0][0]

    def best_params(self) -> Optional[tuple]:
        with self._lock:
            if not self._recent:
                return None
            return Counter(self._recent).most_common(1)[0][0]

    def _decode(self, img: np.ndarray) -> list:
        return [r for r in zxingcpp.read_barcodes(img, formats=self.formats, try_rotate=self.try_rotate,
                                                  try_downscale=False, try_invert=False)
                if r.valid and r.text]

    def _candidates(self) -> list:
        """(params, grid_index) to try: lengths that worked before and their neighbours first
        (grid_index None), then the rest of the grid starting where the last search stopped."""
        with self._lock:
            known = [p for p, _ in self._wins.most_common(6)]
            cursor = self._cursor
        lengths = sorted({L for L, _ in known})
        near = [(L + d, k) for L in lengths for d in (-1, 1) for k in self.cfg.noise_levels
                if self.cfg.min_length <= L + d <= self.cfg.max_length]
        seen, out = set(), []
        for p in known + near:
            if p not in seen:
                seen.add(p)
                out.append((p, None))
        n = len(self.grid)
        for i in range(n):
            gi = (cursor + i) % n
            if self.grid[gi] not in seen:
                out.append((self.grid[gi], gi))
        return out

    def try_decode(self, gray: np.ndarray, deadline: float) -> tuple:
        """Decode a blurred patch. Returns (results, method) with method 'sharpen' or 'deblur:L'."""
        self.attempts += 1
        res = self._decode(sharpen(gray))
        if res:
            return res, "sharpen"
        for (L, k), gi in self._candidates():
            if time.perf_counter() > deadline:
                break
            if gi is not None:
                # The next patch continues the full search where this one stopped.
                self._cursor = (gi + 1) % len(self.grid)
            res = self._decode(wiener_deblur(gray, L, k, self.horizontal))
            if res:
                with self._lock:
                    self._wins[(L, k)] += 1
                    self._recent.append((L, k))
                    self.rescued += 1
                return res, f"deblur:{L}"
        return [], ""

    def search(self, gray: np.ndarray, budget_s: float = 0.5) -> tuple:
        """Thorough search for the parameters that decode the most barcodes in a patch.

        Used once per label for the deblurred copy of the best image (not time-critical).
        Returns (deblurred_image, n_decoded, (L, k)) or (None, 0, None).
        """
        deadline = time.perf_counter() + budget_s
        best = (None, 0, None)
        for (L, k), _ in self._candidates():
            if time.perf_counter() > deadline:
                break
            img = wiener_deblur(gray, L, k, self.horizontal)
            n = len({r.text for r in self._decode(img)})
            if n > best[1]:
                best = (img, n, (L, k))
        if best[0] is None:
            params = self.best_params()
            if params:
                L, k = params
                return wiener_deblur(gray, L, k, self.horizontal), 0, params
        return best


def expand_box(box: Sequence[float], mx: float, my: float, limit: tuple) -> tuple:
    """Grow (x0, y0, x1, y1) by mx/my and clamp to (width, height). Returns ints."""
    w, h = limit
    x0, y0, x1, y1 = box
    return (max(0, int(x0 - mx)), max(0, int(y0 - my)), min(w, int(x1 + mx)), min(h, int(y1 + my)))
