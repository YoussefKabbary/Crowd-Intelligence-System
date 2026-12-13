"""Crowd forecast for the next 5 s, 30 s, 1 min and 5 min.
"""

import math
import time
from collections import deque
from typing import Dict, List

import numpy as np


class CrowdForecaster:
    """Forecast occupancy N seconds ahead from a 1 Hz occupancy history.

    ★ REWRITTEN. The previous implementation could not forecast anything:

      1. It needed seq_len + max(steps) = 360 samples before it would predict at
         all, and until then it returned the *current* count verbatim. At the
         measured 5-10 detections/sec that is the first 40-70 seconds of every
         session filled with fake numbers.
      2. Its training target was norm[min(len-1, len-seq_len+s-1)]. For
         seq_len=60 and s=300 that index runs past the end of the array and
         clamps to len-1, so all four horizons were trained against the same
         value — they learned to predict "the current count".
      3. `steps` are documented as seconds but history was appended once per
         analytics tick, not once per second, so a "300s" horizon was really
         about 30-60 seconds.

    Every row of every session log showed p5 == p30 == p60 == p300 as a result.

    This version samples at a true 1 Hz, fits a robust (Theil-Sen style) linear
    trend over a recent window, and extrapolates with damping so a short burst
    does not project into an implausible number. It is exact about what it does
    not know: with less than MIN_FIT seconds of history it reports the current
    level rather than inventing a slope.
    """

    MIN_FIT     = 8       # seconds of history before a trend is meaningful
    WINDOW_SEC  = 90      # lookback used for the fit
    DAMPING     = 0.55    # how fast the trend decays over the forecast horizon

    def __init__(self, steps: List[int], device: str):
        self.steps      = steps
        self.device     = device
        self.history: deque = deque(maxlen=self.WINDOW_SEC)   # (t_seconds, count)
        self.last_preds = {s: 0 for s in steps}
        self._last_t    = -1.0

    def update(self, count: int) -> Dict[int, int]:
        now = time.monotonic()
        # 1 Hz sampling — independent of how fast the analytics thread ticks
        if self._last_t < 0 or now - self._last_t >= 1.0:
            self.history.append((now, float(count)))
            self._last_t = now

        if len(self.history) < self.MIN_FIT:
            for s in self.steps:
                self.last_preds[s] = int(count)
            return self.last_preds

        t = np.array([p[0] for p in self.history], dtype=np.float64)
        y = np.array([p[1] for p in self.history], dtype=np.float64)
        t = t - t[-1]                      # seconds relative to now (<= 0)

        slope = self._robust_slope(t, y)
        level = float(np.median(y[-self.MIN_FIT:]))

        for s in self.steps:
            # Damped extrapolation: an effective horizon shorter than the
            # nominal one, so a 5-minute projection is not just 60x a 5-second
            # trend. Converges to `level + slope * (1/DAMPING)` as s grows.
            eff  = (1.0 - math.exp(-self.DAMPING * s / 60.0)) * (60.0 / self.DAMPING)
            pred = level + slope * eff
            self.last_preds[s] = max(0, int(round(pred)))
        return self.last_preds

    @staticmethod
    def _robust_slope(t: np.ndarray, y: np.ndarray) -> float:
        """Median of pairwise slopes — resistant to the odd dropped detection."""
        n = len(t)
        if n < 2:
            return 0.0
        if n > 40:                        # subsample so this stays O(1)-ish
            idx = np.linspace(0, n - 1, 40).astype(int)
            t, y = t[idx], y[idx]
            n = len(t)
        i, j = np.triu_indices(n, k=1)
        dt = t[j] - t[i]
        ok = np.abs(dt) > 1e-6
        if not ok.any():
            return 0.0
        return float(np.median((y[j][ok] - y[i][ok]) / dt[ok]))
