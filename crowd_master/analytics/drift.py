"""Drift detection on the crowd signal, the adaptive alert threshold and the
feedback loop between them.
"""

import csv
import os
import time
from collections import deque
from datetime import datetime
from typing import Tuple, Optional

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

    # Smallest levels a change is measured against (see _change).
    MIN_COUNT_LEVEL      = 5.0     # people
    MIN_BRIGHTNESS_LEVEL = 10.0    # grey levels, 0-255

    @staticmethod
    def _change(before: float, after: float, floor: float) -> float:
        """Relative change in [0, 1]: the difference over the larger level.

        ★ FIX: this was abs(after - before) / (before + 1e-5). From an empty
        room (before = 0) the first person in divided by 1e-5, so the HUD read
        3333 or 176666 and every arrival into an empty scene was logged as a
        drift event (20 in one minute of a one-person hallway clip).
        Measuring against the larger of the two levels keeps the score in
        [0, 1], which is what the HUD bar and DRIFT_THRESHOLD already assume,
        and the floor stops 0 -> 1 person, or a black frame, from reading as a
        complete change of scene.
        """
        return abs(after - before) / max(before, after, floor)

    def update(self, gray: np.ndarray, count: int) -> bool:
        self.bh.append(float(gray.mean()))
        self.ch.append(count)
        # ★ FIX: was `< self.window`, so from 30 to 59 samples the "recent" half
        # held 0-29 values (an empty slice gave NaN, a single value gave noise).
        # Only two full windows are compared.
        if len(self.bh) < 2 * self.window:
            return False
        mid = self.window
        bh = np.fromiter(self.bh, dtype=np.float64)
        ch = np.fromiter(self.ch, dtype=np.float64)
        bc = self._change(bh[:mid].mean(), bh[mid:].mean(), self.MIN_BRIGHTNESS_LEVEL)
        cc = self._change(ch[:mid].mean(), ch[mid:].mean(), self.MIN_COUNT_LEVEL)
        self.drift_score = float(max(bc, cc))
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
    """Scores the count model and the 5-second forecast against the detector.

    ★ FIX: the forecast error used to be abs(ph[-5] - yolo): ONE sample, and
    ph[-5] was the forecast from five analytics ticks earlier (~0.4 s at the
    usual rate), not five seconds. The report printed it as "Forecast MAE 5s",
    so a single lucky tick read as 0.00. Each forecast is now kept until it
    is actually 5 s old, scored against the count at that moment, and
    mae_lstm is the mean over every forecast scored this session.
    """
    HORIZON_SEC = 5.0

    def __init__(self):
        self.yh = deque(maxlen=100)
        self.ch = deque(maxlen=100)
        self._due: deque = deque()          # (time it falls due, predicted count)
        self._err_sum = 0.0
        self.mae_lstm_n = 0                 # forecasts scored so far
        self.mae_cnn  = 0.0
        self.mae_lstm = 0.0

    def update(self, yolo: int, cnn: int, lstm_5s: int,
               now: Optional[float] = None):
        now = time.monotonic() if now is None else now
        self.yh.append(yolo); self.ch.append(cnn)
        while self._due and self._due[0][0] <= now:
            _, predicted = self._due.popleft()
            self._err_sum += abs(predicted - yolo)
            self.mae_lstm_n += 1
            self.mae_lstm = self._err_sum / self.mae_lstm_n
        # The forecaster moves once a second; one sample a second is enough.
        if not self._due or now + self.HORIZON_SEC - self._due[-1][0] >= 1.0:
            self._due.append((now + self.HORIZON_SEC, lstm_5s))
        if len(self.yh) >= 5:
            self.mae_cnn = float(np.mean([
                abs(c-y) for c,y in
                zip(list(self.ch)[-20:], list(self.yh)[-20:])]))
