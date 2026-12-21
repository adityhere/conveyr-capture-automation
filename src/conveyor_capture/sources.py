"""Frame sources: a webcam, the conveyor software's preview on screen, or a recorded video."""

from __future__ import annotations

import logging
import sys
import threading
import time
from abc import ABC, abstractmethod
from typing import Optional

import cv2
import numpy as np

from conveyor_capture.config import CameraConfig, ScreenConfig, SourceConfig, VideoConfig

log = logging.getLogger(__name__)


class SourceFinished(Exception):
    """A video file has ended."""


class FrameSource(ABC):
    name = "source"

    def start(self) -> None:
        pass

    @abstractmethod
    def read(self, timeout: float = 1.0) -> Optional[tuple]:
        """Return (frame_bgr, monotonic_time) of a frame not returned before, or None on timeout."""

    def stop(self) -> None:
        pass


_BACKENDS = {"dshow": "CAP_DSHOW", "msmf": "CAP_MSMF", "v4l2": "CAP_V4L2", "any": "CAP_ANY"}


class CameraSource(FrameSource):
    """Webcam read on a background thread; read() always returns the newest frame (no lag build-up)."""

    name = "camera"

    def __init__(self, cfg: CameraConfig):
        self.cfg = cfg
        self._cap = None
        self._lock = threading.Condition()
        self._frame = None
        self._seq = 0
        self._read_seq = 0
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self.actual_size: Optional[tuple] = None
        self.actual_fps: Optional[float] = None

    def _open(self):
        backend_name = self.cfg.backend.lower()
        if backend_name in ("dshow", "msmf") and sys.platform != "win32":
            backend_name = "any"
        backend = getattr(cv2, _BACKENDS.get(backend_name, "CAP_ANY"))
        cap = cv2.VideoCapture(self.cfg.index, backend)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(
                f"Cannot open camera {self.cfg.index}. Close other programs using the webcam "
                "(Camera app, Teams, the conveyor software), check the number with "
                "'conveyor-capture list-cameras', or set source.type: screen in config.yaml."
            )
        if self.cfg.fourcc:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*self.cfg.fourcc[:4]))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.cfg.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.cfg.height)
        cap.set(cv2.CAP_PROP_FPS, self.cfg.fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if self.cfg.autofocus is not None:
            cap.set(cv2.CAP_PROP_AUTOFOCUS, 1 if self.cfg.autofocus else 0)
        if self.cfg.focus is not None:
            cap.set(cv2.CAP_PROP_FOCUS, self.cfg.focus)
        if self.cfg.auto_exposure is not None:
            # DirectShow: 0.75 = auto, 0.25 = manual (OpenCV convention).
            cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75 if self.cfg.auto_exposure else 0.25)
        if self.cfg.exposure is not None:
            cap.set(cv2.CAP_PROP_EXPOSURE, self.cfg.exposure)
        ok, frame = cap.read()
        if not ok:
            cap.release()
            raise RuntimeError(f"Camera {self.cfg.index} opened but returned no picture")
        self.actual_size = (frame.shape[1], frame.shape[0])
        self.actual_fps = cap.get(cv2.CAP_PROP_FPS)
        if self.actual_size != (self.cfg.width, self.cfg.height):
            log.warning("Camera gives %dx%d, not the requested %dx%d", *self.actual_size,
                        self.cfg.width, self.cfg.height)
        log.info("Camera %d open: %dx%d @ %.0f fps", self.cfg.index, *self.actual_size, self.actual_fps or 0)
        return cap

    def start(self) -> None:
        self._cap = self._open()
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="camera", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        backoff = 1.0
        while self._running:
            if self._cap is None:
                try:
                    self._cap = self._open()
                    backoff = 1.0
                except RuntimeError as exc:
                    log.error("%s; retrying in %.0f s", exc, backoff)
                    time.sleep(backoff)
                    backoff = min(backoff * 2, 30.0)
                    continue
            ok, frame = self._cap.read()
            if not ok:
                log.error("Camera stopped sending frames; reconnecting")
                self._cap.release()
                self._cap = None
                continue
            with self._lock:
                self._frame = (frame, time.monotonic())
                self._seq += 1
                self._lock.notify_all()

    def read(self, timeout: float = 1.0) -> Optional[tuple]:
        with self._lock:
            if not self._lock.wait_for(lambda: self._seq != self._read_seq, timeout=timeout):
                return None
            self._read_seq = self._seq
            return self._frame

    def stop(self) -> None:
        self._running = False
        if self._thread:
            self._thread.join(timeout=2)
        if self._cap is not None:
            self._cap.release()
            self._cap = None


class ScreenSource(FrameSource):
    """Grabs the conveyor software's live preview off the screen (no camera conflict)."""

    name = "screen"

    def __init__(self, cfg: ScreenConfig):
        self.cfg = cfg
        self._sct = None
        self._interval = 1.0 / max(1, cfg.fps)
        self._next = 0.0
        self._win_rect: Optional[tuple] = None
        self._win_checked = 0.0
        # Screen area of the last grab and the whole desktop, so the app can keep its own
        # preview window out of the captured area.
        self.last_region: Optional[dict] = None
        self.desktop: Optional[dict] = None

    @property
    def unconfigured(self) -> bool:
        """No window or area set: the whole screen is captured (rarely what is wanted)."""
        return not self.cfg.window_title_re and not self.cfg.region

    def start(self) -> None:
        import mss

        self._sct = mss.mss()
        self.desktop = dict(self._sct.monitors[0])
        if self.unconfigured:
            log.warning("source.type is screen but neither source.screen.window_title_re nor "
                        "source.screen.region is set: capturing the WHOLE screen. Set them to the "
                        "conveyor software's preview, or use source.type: camera.")

    def _region(self) -> dict:
        if self.cfg.window_title_re:
            now = time.monotonic()
            if self._win_rect is None or now - self._win_checked > 2.0:
                from conveyor_capture.winutil import window_rect

                self._win_rect = window_rect(self.cfg.window_title_re)
                self._win_checked = now
            if self._win_rect is None:
                raise RuntimeError(f"Window {self.cfg.window_title_re!r} is not open")
            wl, wt, ww, wh = self._win_rect
            if self.cfg.region:
                x, y, w, h = self.cfg.region
                return {"left": wl + x, "top": wt + y, "width": w, "height": h}
            return {"left": wl, "top": wt, "width": ww, "height": wh}
        if self.cfg.region:
            x, y, w, h = self.cfg.region
            return {"left": x, "top": y, "width": w, "height": h}
        return self._sct.monitors[self.cfg.monitor]

    def read(self, timeout: float = 1.0) -> Optional[tuple]:
        now = time.monotonic()
        if now < self._next:
            time.sleep(min(self._next - now, timeout))
        self._next = max(self._next + self._interval, time.monotonic())
        try:
            region = self._region()
            shot = self._sct.grab(region)
            self.last_region = dict(region)
        except RuntimeError as exc:
            log.warning("%s", exc)
            time.sleep(min(1.0, timeout))
            return None
        frame = np.asarray(shot)[:, :, :3].copy()  # BGRA -> BGR
        return frame, time.monotonic()

    def stop(self) -> None:
        if self._sct is not None:
            self._sct.close()
            self._sct = None


class VideoSource(FrameSource):
    """A recorded video, for tuning thresholds offline. Timestamps follow the video clock."""

    name = "video"

    def __init__(self, cfg: VideoConfig):
        self.cfg = cfg
        self._cap = None
        self._fps = 30.0
        self._index = 0
        self._t0 = 0.0
        self._wall0 = 0.0

    def start(self) -> None:
        self._cap = cv2.VideoCapture(str(self.cfg.path))
        if not self._cap.isOpened():
            raise RuntimeError(f"Cannot open video {self.cfg.path}")
        self._fps = self._cap.get(cv2.CAP_PROP_FPS) or 30.0
        self._t0 = time.monotonic()
        self._wall0 = self._t0

    def read(self, timeout: float = 1.0) -> Optional[tuple]:
        ok, frame = self._cap.read()
        if not ok:
            if self.cfg.loop:
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = self._cap.read()
            if not ok:
                raise SourceFinished()
        t = self._t0 + self._index / self._fps
        self._index += 1
        if self.cfg.realtime:
            wait = t - time.monotonic()
            if wait > 0:
                time.sleep(wait)
        return frame, t

    def stop(self) -> None:
        if self._cap is not None:
            self._cap.release()


def build_source(cfg: SourceConfig) -> FrameSource:
    if cfg.type == "camera":
        return CameraSource(cfg.camera)
    if cfg.type == "screen":
        return ScreenSource(cfg.screen)
    if cfg.type == "video":
        return VideoSource(cfg.video)
    raise ValueError(f"Unknown source type {cfg.type!r}")
