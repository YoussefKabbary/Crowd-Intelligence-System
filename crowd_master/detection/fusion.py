"""Confidence threshold that follows crowd size, density estimate, and the
fusion of body and head detections.
"""

import math
from collections import deque
from typing import List, Tuple, Optional

import cv2
import numpy as np


# ══════════════════════════════════════════════════════════════
#  ADAPTIVE CONFIDENCE
# ══════════════════════════════════════════════════════════════
class AdaptiveConfidence:
    def __init__(self, base: float = 0.25):
        self.base    = base
        self.history = deque(maxlen=30)
        self.current = base

    def update(self, count: int, frame_area: int) -> float:
        self.history.append(count)
        avg     = float(np.mean(self.history)) if self.history else count
        density = avg / max(frame_area / 10000, 1)
        if density > 2.0:
            self.current = max(0.12, self.base - 0.13)
        elif density > 1.0:
            self.current = max(0.18, self.base - 0.07)
        else:
            self.current = self.base
        return self.current


# ══════════════════════════════════════════════════════════════
#  DENSITY ESTIMATOR
# ══════════════════════════════════════════════════════════════
class DensityEstimator:
    def __init__(self, crowd_thr: int = 15):
        self.crowd_thr = crowd_thr
        self._history  = deque(maxlen=10)

    def estimate(self, gray: np.ndarray, yolo_count: int) -> int:
        # ★ FIX: old formula gave 173 with only 7 people (supermarket shelves).
        # New: cap rough estimate at yolo_count*2, only blend for truly dense crowds.
        # Below that the estimate is never used, so the edge pass (~1 ms a
        # frame) is skipped and the history restarts, so a later dense spell is
        # not smoothed with numbers from an earlier one.
        if yolo_count < self.crowd_thr * 2:
            self._history.clear()
            return yolo_count
        edges  = cv2.Canny(gray, 60, 180)
        ratio  = float(edges.sum()) / (gray.size * 255)
        h, w   = gray.shape
        rough  = min(int(ratio * h * w / 250), max(1, yolo_count * 2))
        self._history.append(rough)
        smooth = int(np.mean(self._history))
        # Only blend when YOLO itself says crowd is very large (truly dense)
        if yolo_count >= self.crowd_thr * 2 and smooth > yolo_count * 1.5:
            return max(yolo_count, int(yolo_count * 0.75 + smooth * 0.25))
        return yolo_count


# ══════════════════════════════════════════════════════════════
#  DETECTION FUSION
# ══════════════════════════════════════════════════════════════
class DetectionFusion:
    def __init__(self, dist_thresh: int = 55):
        self.dist_thresh = dist_thresh

    def fuse(self, body_boxes: np.ndarray, body_confs: Optional[np.ndarray],
             head_centers: List[Tuple[int,int]], head_count: int,
             body_count: int) -> Tuple[int, List[Tuple[int,int]], float]:
        orphans:  List[Tuple[int,int]] = []
        avg_conf = float(np.mean(body_confs)) if (
            body_confs is not None and len(body_confs) > 0) else 0.5

        if len(body_boxes) == 0:
            return head_count, list(head_centers), avg_conf

        for (hx, hy) in head_centers:
            matched = False
            for box in body_boxes:
                x1, y1, x2, y2 = box
                bcx = (x1 + x2) / 2
                bcy = (y1 + y2) / 2
                dist   = math.hypot(hx - bcx, hy - bcy)
                in_box = (x1-10 <= hx <= x2+10) and (y1-10 <= hy <= y1 + (y2-y1)*0.45)
                if dist < self.dist_thresh or in_box:
                    matched = True
                    break
            if not matched:
                orphans.append((hx, hy))

        base_final = body_count + len(orphans)
        if avg_conf < 0.30:
            final = max(base_final, head_count)
        else:
            final = base_final

        return final, orphans, avg_conf
