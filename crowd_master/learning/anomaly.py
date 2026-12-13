"""Autoencoder anomaly score on the frame (panic, stampede).
"""

import time
from collections import deque
from typing import List, Tuple

import cv2
import numpy as np


# ══════════════════════════════════════════════════════════════
#  DEEP ANOMALY DETECTOR
# ══════════════════════════════════════════════════════════════
class DeepAnomalyDetector:
    def __init__(self, speed_thresh: float, jump_thresh: int):
        self.speed_thresh = speed_thresh
        self.jump_thresh  = jump_thresh
        self.prev_gray    = None
        self._last_flow_t = 0.0
        self.count_hist   = deque(maxlen=20)
        self.flow_hist    = deque(maxlen=20)
        self.alerts: List[str] = []
        self.flow_mag     = 0.0
        self.anomaly_score = 0.0

    # Farneback dense optical flow is CPU-bound and holds the GIL, which starves
    # the detection thread. Running it on every analysed frame pushed inference
    # from ~40 ms to over 700 ms. Crowd motion does not change meaningfully
    # faster than this, so it runs on a fixed cadence instead.
    FLOW_MIN_INTERVAL = 0.2       # seconds — 5 Hz

    def update(self, gray: np.ndarray, count: int) -> Tuple[List[str], float]:
        self.alerts = []
        self.count_hist.append(count)

        now = time.monotonic()
        due = (now - getattr(self, "_last_flow_t", 0.0)) >= self.FLOW_MIN_INTERVAL
        if self.prev_gray is not None and due:
            self._last_flow_t = now
            sc   = cv2.resize(gray, (320, 180))
            sp   = cv2.resize(self.prev_gray, (320, 180))
            flow = cv2.calcOpticalFlowFarneback(
                sp, sc, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            mag, _ = cv2.cartToPolar(flow[...,0], flow[...,1])
            self.flow_mag = float(mag.mean())
            self.flow_hist.append(self.flow_mag)

            if self.flow_mag > self.speed_thresh:
                self.alerts.append("RUNNING/PANIC")
            if float(flow[...,1].mean()) < -6:
                self.alerts.append("REVERSE FLOW")
            if len(self.flow_hist) >= 5:
                if float(np.std(list(self.flow_hist)[-5:])) > self.speed_thresh * 0.8:
                    self.alerts.append("CHAOTIC MOTION")

        # Only refresh the reference frame when flow actually ran, so the pair
        # being compared is always one FLOW_MIN_INTERVAL apart.
        if self.prev_gray is None or due:
            self.prev_gray = gray.copy()

        if len(self.count_hist) >= 5:
            d3 = self.count_hist[-1] - self.count_hist[-4]
            d1 = self.count_hist[-1] - self.count_hist[-2]
            if d3 >= self.jump_thresh:
                self.alerts.append(f"DENSITY SURGE +{d3}")
            if d1 < -self.jump_thresh:
                self.alerts.append(f"RAPID EVACUATION {d1}")

        fn = min(1.0, self.flow_mag / max(self.speed_thresh, 1))
        self.anomaly_score = 0.6*fn + 0.4*min(1.0, len(self.alerts)/3.0)
        return self.alerts, self.anomaly_score
