"""Event clips: saves a short video around each alert.
"""

import csv
import queue
import re
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from crowd_master.config import Config
from crowd_master.runtime import logger


# ══════════════════════════════════════════════════════════════
#  CROWD HEATMAP
class EventRecorder(threading.Thread):
    """Saves a short clip around each anomaly, with the seconds leading up to it.

    ★ NEW. An anomaly used to produce one line of text in a CSV and nothing
    else, so an alert said "something happened" with no way to check what. The
    footage is the whole point of an alert on a camera system.

    Frames are held in a ring buffer, so when a trigger fires the clip starts
    PRE_SEC *before* it. Encoding happens on this thread; the display loop only
    ever hands over a frame reference.

    Memory is the thing to watch: five seconds of 1080p is about 780 MB. Frames
    are downscaled to CLIP_WIDTH before buffering and the buffer is capped by
    total bytes as well as by frame count, so the footprint stays bounded no
    matter what resolution the camera produces.
    """

    def __init__(self, out_dir: str, fps: float, cfg: Config):
        super().__init__(name="EventRecorder", daemon=True)
        self.cfg      = cfg
        self.fps      = max(1.0, min(float(fps), 60.0))
        self.out_dir  = Path(out_dir)
        self.pre_sec  = float(getattr(cfg, "EVENT_PRE_SEC", 5.0))
        self.post_sec = float(getattr(cfg, "EVENT_POST_SEC", 5.0))
        self.cooldown = float(getattr(cfg, "EVENT_COOLDOWN_SEC", 30.0))
        self.width    = int(getattr(cfg, "EVENT_CLIP_WIDTH", 960))
        self.max_bytes = int(getattr(cfg, "EVENT_BUFFER_MB", 192)) * 1024 * 1024

        self._ring: deque = deque()
        self._bytes = 0
        self._lock  = threading.Lock()
        self._stop  = threading.Event()
        self._jobs: queue.Queue = queue.Queue(maxsize=4)
        self._last_trigger = 0.0
        self._tail: Optional[list] = None
        self._pre_len = 0
        self.saved = 0

        self._index = self.out_dir / "events.csv"
        self._index_ready = False

    # ── called from the display loop ─────────────────────────
    def offer(self, frame: np.ndarray) -> None:
        """Hand over the newest frame. Cheap: one resize at most."""
        if frame is None:
            return
        if frame.shape[1] > self.width:
            scale = self.width / frame.shape[1]
            frame = cv2.resize(frame, (self.width,
                                       int(round(frame.shape[0] * scale))),
                               interpolation=cv2.INTER_AREA)
        else:
            frame = frame.copy()
        nbytes = frame.nbytes
        with self._lock:
            if self._tail is not None:
                self._tail.append(frame)
                # Count only the frames captured AFTER the trigger. The tail
                # starts out holding the pre-roll, so comparing its total length
                # against the post-roll target ended the clip immediately.
                if len(self._tail) - self._pre_len >= int(self.post_sec * self.fps):
                    tail, self._tail = self._tail, None
                    self._submit(tail)
                return
            self._ring.append(frame)
            self._bytes += nbytes
            limit = int(self.pre_sec * self.fps)
            while self._ring and (len(self._ring) > limit
                                  or self._bytes > self.max_bytes):
                self._bytes -= self._ring.popleft().nbytes

    def trigger(self, label: str) -> bool:
        """Start capturing. Returns False while cooling down."""
        now = time.monotonic()
        if now - self._last_trigger < self.cooldown:
            return False
        with self._lock:
            if self._tail is not None:
                return False
            self._last_trigger = now
            self._label = label
            self._tail = list(self._ring)      # pre-roll
            self._pre_len = len(self._tail)
        logger.info(f"Event clip: recording '{label}'")
        return True

    # ── recorder thread ──────────────────────────────────────
    def _submit(self, frames: list) -> None:
        try:
            self._jobs.put_nowait((getattr(self, "_label", "event"), frames))
        except queue.Full:
            logger.warning("Event clip dropped — writer is behind")

    def run(self) -> None:
        while not self._stop.is_set():
            try:
                label, frames = self._jobs.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                self._write(label, frames)
            except Exception as e:
                logger.warning(f"Event clip failed: {e}")

    def _write(self, label: str, frames: list) -> None:
        if not frames:
            return
        self.out_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        slug = re.sub(r"[^0-9a-zA-Z]+", "_", label).strip("_").lower() or "event"
        path = self.out_dir / f"{stamp}_{slug}.mp4"
        h, w = frames[0].shape[:2]
        vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"),
                             self.fps, (w, h))
        if not vw.isOpened():
            logger.warning(f"Event clip: cannot open writer for {path}")
            return
        for f in frames:
            vw.write(f)
        vw.release()
        self.saved += 1

        if not self._index_ready:
            new = not self._index.exists()
            self._index_ready = True
            if new:
                with open(self._index, "w", newline="", encoding="utf-8") as fh:
                    csv.writer(fh).writerow(
                        ["timestamp", "event", "seconds", "file"])
        with open(self._index, "a", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerow([
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"), label,
                f"{len(frames) / self.fps:.1f}", path.name])
        logger.info(f"Event clip saved: {path.name} "
                    f"({len(frames) / self.fps:.1f}s)")

    def stop(self) -> None:
        # Flush whatever has been captured so far rather than losing it.
        with self._lock:
            if self._tail:
                self._submit(self._tail)
                self._tail = None
        # Wait for the queue to drain AND for the writer to finish the job it is
        # on, otherwise the session summary reports one fewer clip than exists.
        deadline = time.time() + 5.0
        while not self._jobs.empty() and time.time() < deadline:
            time.sleep(0.05)
        self._stop.set()
        if self.is_alive():
            self.join(timeout=max(0.5, deadline - time.time()))
