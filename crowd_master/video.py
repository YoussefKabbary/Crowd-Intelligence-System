"""Playback thread: reads frames at the source frame rate, independent of
detection speed.
"""

import queue
import threading
import time

import cv2

from crowd_master.config import Config


# ══════════════════════════════════════════════════════════════
#  VIDEO PLAYER THREAD
# ══════════════════════════════════════════════════════════════
class VideoPlayerThread(threading.Thread):
    def __init__(self, cap, fps: float, cfg: Config):
        super().__init__(name="VideoPlayer", daemon=True)
        self.cap          = cap
        self.fps          = fps
        self.cfg          = cfg
        self.speed        = cfg.DEFAULT_SPEED
        self.paused       = False
        self._stop        = threading.Event()
        self._seek_to     = -1
        self._seek_lock   = threading.Lock()
        self.frame_id     = 0
        # frame_id restarts at 0 every time the clip loops, so it cannot be used
        # to bound a batch run. frames_served counts every frame ever delivered.
        self.frames_served = 0
        self.ended         = threading.Event()
        self.loop          = bool(getattr(cfg, "LOOP_VIDEO", True))
        self.total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.display_queue = queue.Queue(maxsize=2)
        self.detect_queue  = queue.Queue(maxsize=1)

    @property
    def frame_delay(self) -> float:
        return 1.0 / (max(self.speed, 0.01) * self.fps)

    def seek(self, frame_num: int):
        with self._seek_lock:
            self._seek_to = max(0, min(frame_num, self.total_frames - 1))

    def seek_seconds(self, seconds: float):
        self.seek(self.frame_id + int(seconds * self.fps))

    def run(self):
        deadline = time.perf_counter()
        while not self._stop.is_set():
            with self._seek_lock:
                if self._seek_to >= 0:
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, self._seek_to)
                    self.frame_id = self._seek_to
                    self._seek_to = -1
                    deadline = time.perf_counter()

            if self.paused:
                time.sleep(0.015)
                continue

            ret, frame = self.cap.read()
            if not ret or frame is None:
                if not self.loop:
                    self.ended.set()
                    break
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                self.frame_id = 0
                deadline = time.perf_counter()
                continue

            self.frame_id += 1
            self.frames_served += 1
            deadline += self.frame_delay
            st = deadline - time.perf_counter()
            if st > 0:
                time.sleep(st)
            else:
                deadline = time.perf_counter()

            try:
                self.display_queue.put_nowait((self.frame_id, frame))
            except queue.Full:
                try: self.display_queue.get_nowait()
                except queue.Empty: pass
                try: self.display_queue.put_nowait((self.frame_id, frame))
                except queue.Full: pass

            if self.frame_id % self.cfg.DETECT_EVERY == 0:
                try:
                    self.detect_queue.put_nowait((self.frame_id, frame))
                except queue.Full:
                    try: self.detect_queue.get_nowait()
                    except queue.Empty: pass
                    try: self.detect_queue.put_nowait((self.frame_id, frame))
                    except queue.Full: pass

    def stop(self):
        self._stop.set()
