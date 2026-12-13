"""The analytics thread: drift, forecast and anomaly once per second.
"""

import threading
import time
from collections import deque
from datetime import datetime
from typing import Tuple, Optional

import numpy as np

from crowd_master.analytics.csv_log import CSVLogger
from crowd_master.analytics.drift import AdaptiveThreshold, DriftDetector, FeedbackLoop
from crowd_master.analytics.peaks import PeakTimeTracker
from crowd_master.analytics.zones import ZoneTracker
from crowd_master.config import Config
from crowd_master.detection.results import DetectionResult
from crowd_master.gates import GateManager
from crowd_master.learning.anomaly import DeepAnomalyDetector
from crowd_master.learning.forecast import CrowdForecaster


# ══════════════════════════════════════════════════════════════
#  ANALYTICS THREAD
# ══════════════════════════════════════════════════════════════
class AnalyticsThread(threading.Thread):
    def __init__(self, result: DetectionResult,
                 drift_det: DriftDetector,
                 forecaster: CrowdForecaster,
                 anomaly_det: DeepAnomalyDetector,
                 adapt_thr: AdaptiveThreshold,
                 feedback: FeedbackLoop,
                 csv_log: CSVLogger,
                 peak_track: PeakTimeTracker,
                 gate_mgr: GateManager,
                 cfg: Config, fps: float,
                 zone_track: Optional["ZoneTracker"] = None,
                 frame_size: Tuple[int, int] = (0, 0)):
        super().__init__(name="Analytics", daemon=True)
        self.result      = result
        self.drift_det   = drift_det
        self.forecaster  = forecaster
        self.anomaly_det = anomaly_det
        self.adapt_thr   = adapt_thr
        self.feedback    = feedback
        self.csv_log     = csv_log
        self.peak_track  = peak_track
        self.gate_mgr    = gate_mgr
        self.cfg         = cfg
        self.fps         = fps
        self.zone_track  = zone_track
        self.frame_w, self.frame_h = frame_size
        self._stop       = threading.Event()
        self._last_fid   = -1
        self._infer_hist = deque(maxlen=100)
        self._fps_hist   = deque(maxlen=30)
        self._last_log_t = 0.0

    def run(self):
        # ★ FIX: this used to pass a constant np.full((100,100),128) to both
        # detectors. Farneback optical flow on an unchanging image is identically
        # zero, so RUNNING/PANIC, REVERSE FLOW and CHAOTIC MOTION could never
        # fire, and DriftDetector's brightness term was always 0. The detection
        # worker now publishes the real downscaled grayscale frame.
        while not self._stop.is_set():
            time.sleep(0.08)
            snap = self.result.snapshot()
            if snap.frame_id == self._last_fid or snap.frame_id is None:
                continue
            self._last_fid = snap.frame_id
            scene_gray = snap.scene_gray
            if scene_gray is None:
                scene_gray = np.full((180, 320), 128, dtype=np.uint8)

            count = snap.final_count or 0
            crowd_thr, _ = self.adapt_thr.update(count)
            forecasts     = self.forecaster.update(count)
            self.feedback.update(count, snap.cnn_count or 0,
                                  forecasts.get(5, 0))
            status = "Crowded" if count >= crowd_thr else "Normal"
            sec    = int((snap.frame_id or 0) / max(self.fps, 1))
            self.peak_track.update(sec, count)

            zone_counts = {}
            if self.zone_track is not None:
                zone_counts = self.zone_track.update(
                    snap.body_boxes, self.frame_w, self.frame_h)
                self.zone_track.record(sec)

            if snap.inference_ms:
                self._infer_hist.append(snap.inference_ms)
            if snap.display_fps:
                self._fps_hist.append(snap.display_fps)

            drift_result           = self.drift_det.update(scene_gray, count)
            anomalies, anom_score  = self.anomaly_det.update(scene_gray, count)

            # ★ FIX: this was `frame_id % LOG_EVERY == 0`, but analytics only sees
            # the frame ids that actually completed detection, so most multiples
            # of 30 were never observed. Measured gaps in one 60-second session:
            # 21s, 3s, 2s, 2s, 6s, 10s. Logging on a wall-clock interval gives an
            # evenly sampled series that can be charted and compared.
            now_log = time.monotonic()
            if now_log - self._last_log_t >= self.cfg.LOG_EVERY_SEC:
                self._last_log_t = now_log
                self.csv_log.write([
                    datetime.now().strftime("%H:%M:%S"),
                    snap.body_count, snap.head_count,
                    snap.raw_fused, count, snap.cnn_count,
                    snap.density_est, len(snap.orphan_heads),
                    self.gate_mgr.total_entry, self.gate_mgr.total_exit,
                    status,
                    forecasts.get(5,0), forecasts.get(30,0),
                    forecasts.get(60,0), forecasts.get(300,0),
                    int(drift_result), ";".join(anomalies),
                    f"{anom_score:.3f}", crowd_thr,
                    f"{snap.adaptive_conf:.3f}",
                    f"{snap.online_loss:.4f}",
                    f"{snap.inference_ms:.1f}",
                ] + [zone_counts.get(n, 0) for n in self.csv_log.zone_names])

            self.result.update(
                forecasts     = forecasts,
                crowd_thr     = crowd_thr,
                status        = status,
                anomalies     = anomalies,
                anomaly_score = anom_score,
                drift_score   = self.drift_det.drift_score,
                mae_cnn       = self.feedback.mae_cnn,
                mae_lstm      = self.feedback.mae_lstm,
                zone_counts   = zone_counts,
            )

    def avg_infer_ms(self) -> float:
        return float(np.mean(self._infer_hist)) if self._infer_hist else 0.0

    def avg_display_fps(self) -> float:
        return float(np.mean(self._fps_hist)) if self._fps_hist else 0.0

    def stop(self):
        self._stop.set()
