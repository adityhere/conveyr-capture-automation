"""Event log: one JSON line per event in a daily file, optional snapshots, optional central server."""

from __future__ import annotations

import json
import logging
import queue
import shutil
import threading
import time
import urllib.request
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

log = logging.getLogger(__name__)


class CentralSender:
    """POSTs events to a central server in the background. Events that fail are kept in a
    spool file and re-sent later, so a network outage loses nothing."""

    def __init__(self, url: str, spool_path: Path, timeout_s: float = 3.0):
        self.url = url
        self.spool_path = spool_path
        self.timeout = timeout_s
        self._q: queue.Queue = queue.Queue(maxsize=10000)
        self._stop = threading.Event()
        self._spool_lock = threading.Lock()
        self._thread = threading.Thread(target=self._run, name="central", daemon=True)
        self._thread.start()

    def send(self, record: dict) -> None:
        try:
            self._q.put_nowait(record)
        except queue.Full:
            self._spool([record])

    def _post(self, record: dict) -> bool:
        data = json.dumps(record).encode("utf-8")
        req = urllib.request.Request(self.url, data=data, method="POST",
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return 200 <= resp.status < 300
        except Exception as exc:
            log.debug("Central server unreachable: %s", exc)
            return False

    def _spool(self, records: list) -> None:
        with self._spool_lock, self.spool_path.open("a", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")

    def _resend_spool(self) -> None:
        with self._spool_lock:
            self._resend_spool_locked()

    def _resend_spool_locked(self) -> None:
        if not self.spool_path.exists():
            return
        lines = self.spool_path.read_text(encoding="utf-8").splitlines()
        remaining = []
        for i, line in enumerate(lines):
            if not line.strip():
                continue
            if not self._post(json.loads(line)):
                remaining = lines[i:]
                break
        if remaining:
            self.spool_path.write_text("\n".join(remaining) + "\n", encoding="utf-8")
        else:
            self.spool_path.unlink(missing_ok=True)

    def _run(self) -> None:
        next_retry = 0.0
        while not self._stop.is_set():
            try:
                record = self._q.get(timeout=1.0)
            except queue.Empty:
                record = None
            if record is not None and not self._post(record):
                self._spool([record])
            if time.monotonic() >= next_retry:
                next_retry = time.monotonic() + 30.0
                try:
                    self._resend_spool()
                except Exception:
                    log.exception("Could not re-send spooled events")

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=self.timeout + 1)
        while not self._q.empty():
            self._spool([self._q.get_nowait()])


def delete_old_photos(log_dir: Path, keep_days: int, today: Optional[date] = None) -> int:
    """Delete the program's own dated photo folders (snapshots/YYYY-MM-DD, best/YYYY-MM-DD) older
    than keep_days. Anything else in the log folder is left alone. Returns the number deleted."""
    if keep_days <= 0:
        return 0
    oldest = (today or date.today()) - timedelta(days=keep_days)
    deleted = 0
    for kind in ("snapshots", "best"):
        parent = Path(log_dir) / kind
        if not parent.is_dir() or parent.is_symlink():
            continue
        for folder in parent.iterdir():
            try:
                day = datetime.strptime(folder.name, "%Y-%m-%d").date()
            except ValueError:
                continue
            if day < oldest and folder.is_dir() and not folder.is_symlink():
                try:
                    shutil.rmtree(folder)
                    deleted += 1
                except OSError as exc:
                    log.warning("Could not delete old photos in %s: %s", folder, exc)
    if deleted:
        log.info("Deleted %d photo folder(s) older than %d days", deleted, keep_days)
    return deleted


class EventLogger:
    def __init__(self, log_dir: Path, line_id: str, snapshots: bool = True,
                 snapshot_quality: int = 80, central_url: Optional[str] = None,
                 central_timeout_s: float = 3.0, keep_photos_days: int = 0):
        self.keep_photos_days = keep_photos_days
        self._cleaned_on: Optional[date] = None
        self.dir = Path(log_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.line_id = line_id
        self.snapshots = snapshots
        self.quality = int(snapshot_quality)
        self._lock = threading.Lock()
        self.central = (CentralSender(central_url, self.dir / "central-spool.jsonl", central_timeout_s)
                        if central_url else None)
        self.counts: dict = {}

    def _file(self, now: datetime) -> Path:
        return self.dir / f"events-{now:%Y-%m-%d}.jsonl"

    def save_snapshot(self, frame: np.ndarray, box: Optional[tuple], tag: str) -> Optional[str]:
        if not self.snapshots or frame is None:
            return None
        now = datetime.now()
        folder = self.dir / "snapshots" / f"{now:%Y-%m-%d}"
        folder.mkdir(parents=True, exist_ok=True)
        img = frame.copy()
        if box:
            x0, y0, x1, y1 = (int(round(v)) for v in box)
            cv2.rectangle(img, (x0, y0), (x1, y1), (0, 200, 0), 2)
        h, w = img.shape[:2]
        if w > 1280:
            img = cv2.resize(img, (1280, int(h * 1280 / w)))
        path = folder / f"{now:%H%M%S_%f}_{tag}.jpg"
        ok, data = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
        if not ok:
            return None
        path.write_bytes(data.tobytes())
        return str(path.relative_to(self.dir))

    def write(self, record: dict) -> dict:
        now = datetime.now().astimezone()
        full = {"ts": now.isoformat(timespec="milliseconds"), "line_id": self.line_id, **record}
        kind = record.get("kind", "?")
        if self.keep_photos_days > 0 and self._cleaned_on != now.date():  # at start, then daily
            self._cleaned_on = now.date()
            threading.Thread(target=delete_old_photos, args=(self.dir, self.keep_photos_days),
                             name="photo-cleanup", daemon=True).start()
        with self._lock:
            self.counts[kind] = self.counts.get(kind, 0) + 1
            with self._file(now).open("a", encoding="utf-8") as f:
                f.write(json.dumps(full, ensure_ascii=False) + "\n")
        if self.central:
            self.central.send(full)
        return full

    def close(self) -> None:
        if self.central:
            self.central.close()
