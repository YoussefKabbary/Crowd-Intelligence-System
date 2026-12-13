"""Drift detection on the crowd signal, the adaptive alert threshold and the
feedback loop between them.
"""

import csv
import os
from collections import deque
from datetime import datetime
from typing import Tuple

import numpy as np


# ══════════════════════════════════════════════════════════════
#  DRIFT DETECTOR
# ══════════════════════════════════════════════════════════════
class DriftDetector:
    def __init__(self, window: int = 30, threshold: float = 0.40,
                 log_path: str = "drift_events.csv"):
        self.window    = window
        self.threshold = threshold
        self.bh        = deque(maxlen=window*2)
        self.ch        = deque(maxlen=window*2)
        self.drift_active = False
        self.drift_score  = 0.0
        self.drift_events = 0
        exists = os.path.exists(log_path)
        self._f = open(log_path, "a", newline="", encoding="utf-8")
        self._w = csv.writer(self._f)
        if not exists:
            self._w.writerow(["ts", "type", "score", "detail"])

    def update(self, gray: np.ndarray, count: int) -> bool:
        self.bh.append(float(gray.mean()))
        self.ch.append(count)
        if len(self.bh) < self.window:
            return False
        mid = self.window
        b0 = np.mean(list(self.bh)[:mid]); b1 = np.mean(list(self.bh)[mid:])
        c0 = np.mean(list(self.ch)[:mid]); c1 = np.mean(list(self.ch)[mid:])
        bc = abs(b1-b0)/(b0+1e-5); cc = abs(c1-c0)/(c0+1e-5)
        raw = max(bc, cc)
        self.drift_score = float(raw) if (raw == raw and raw != float("inf")) else 0.0
        if self.drift_score > self.threshold:
            if not self.drift_active:
                self.drift_events += 1
                self._w.writerow([
                    datetime.now().strftime("%H:%M:%S"),
                    "brightness" if bc > cc else "density",
                    f"{self.drift_score:.3f}",
                    f"b={bc:.2f} c={cc:.2f}"])
                self._f.flush()
            self.drift_active = True
            return True
        self.drift_active = False
        return False

    def close(self):
        self._f.close()


# ══════════════════════════════════════════════════════════════
#  ADAPTIVE THRESHOLD
# ══════════════════════════════════════════════════════════════
class AdaptiveThreshold:
    PRAYER_WINDOWS = [(4,6),(11,13),(14,16),(17,19),(19,22)]

    def __init__(self, base_crowd: int, base_alert: int):
        self.bc = base_crowd
        self.ba = base_alert
        self.ch = deque(maxlen=300)
        self.is_ramadan = False

    def update(self, count: int) -> Tuple[int, int]:
        self.ch.append(count)
        now = datetime.now(); f = 1.0
        for h0, h1 in self.PRAYER_WINDOWS:
            if h0 <= now.hour < h1:
                f *= 0.80; break
        if now.weekday() == 4: f *= 0.85
        if self.is_ramadan:    f *= 0.75
        if len(self.ch) >= 60:
            trend = (np.mean(list(self.ch)[-10:]) -
                     np.mean(list(self.ch)[-60:-50]))
            if trend > 3: f *= 0.90
        return max(5, int(self.bc*f)), max(10, int(self.ba*f))


# ══════════════════════════════════════════════════════════════
#  FEEDBACK LOOP
# ══════════════════════════════════════════════════════════════
class FeedbackLoop:
    def __init__(self):
        self.yh = deque(maxlen=100)
        self.ch = deque(maxlen=100)
        self.ph = deque(maxlen=100)
        self.mae_cnn  = 0.0
        self.mae_lstm = 0.0

    def update(self, yolo: int, cnn: int, lstm_5s: int):
        self.yh.append(yolo); self.ch.append(cnn)
        if len(self.ph) >= 5:
            self.mae_lstm = abs(self.ph[-5] - yolo)
        self.ph.append(lstm_5s)
        if len(self.yh) >= 5:
            self.mae_cnn = float(np.mean([
                abs(c-y) for c,y in
                zip(list(self.ch)[-20:], list(self.yh)[-20:])]))
