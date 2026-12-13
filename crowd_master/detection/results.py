"""The result object passed from the detection thread to the display.
"""

import threading
from typing import Dict, Optional

import numpy as np


# ══════════════════════════════════════════════════════════════
#  DETECTION RESULT
# ══════════════════════════════════════════════════════════════
class DetectionResult:
    def __init__(self):
        self._lock          = threading.Lock()
        self.body_boxes     = np.zeros((0, 4))
        self.body_ids       = None
        self.body_confs     = None
        self.body_count     = 0
        self.head_centers   = []
        self.head_count     = 0
        self.orphan_heads   = []
        self.raw_fused      = 0
        self.final_count    = 0
        self.density_est    = 0
        self.avg_conf       = 0.0
        self.adaptive_conf  = 0.25
        self.entry_count    = 0
        self.exit_count     = 0
        self.forecasts      = {5: 0, 30: 0, 60: 0, 300: 0}
        self.crowd_thr      = 15
        self.status         = "Normal"
        self.anomalies      = []
        self.anomaly_score  = 0.0
        self.drift_score    = 0.0
        self.cnn_count      = 0
        self.online_loss    = 0.0
        self.online_updates = 0
        self.mae_cnn        = 0.0
        self.mae_lstm       = 0.0
        self.inference_ms   = 0.0
        self.display_fps    = 0.0
        self.frame_id       = 0
        self.accurate_count = 0
        self.smooth_boxes: Dict[int, np.ndarray] = {}
        # Per-zone occupancy, published so the API and the display share one
        # source of truth instead of each recomputing it.
        self.zone_counts: Dict[str, int] = {}
        # Downscaled grayscale of the last analysed frame. AnalyticsThread needs
        # a real image for optical-flow anomaly detection and for the brightness
        # term of drift detection; it used to be handed a constant.
        self.scene_gray: Optional[np.ndarray] = None
        # Non-empty while detection is failing. "Nobody is here" and "nothing
        # is looking" must look different on screen and in the API.
        self.detection_error = ""

    def update(self, **kwargs):
        with self._lock:
            for k, v in kwargs.items():
                if hasattr(self, k):
                    setattr(self, k, v)

    def snapshot(self):
        with self._lock:
            s = DetectionResult.__new__(DetectionResult)
            for attr in vars(self):
                if attr.startswith("_"):
                    continue
                val = getattr(self, attr)
                if isinstance(val, np.ndarray): val = val.copy()
                elif isinstance(val, list):     val = list(val)
                elif isinstance(val, dict):     val = dict(val)
                setattr(s, attr, val)
            s._lock = threading.Lock()
            return s
