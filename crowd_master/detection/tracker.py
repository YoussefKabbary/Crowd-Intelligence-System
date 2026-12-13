"""Centroid tracker: stable IDs for people between detection passes.
"""

from typing import Dict, Tuple, Optional

import numpy as np


# ══════════════════════════════════════════════════════════════
#  CENTER TRACKER  — EMA smoothing per track ID
#  Converts bounding boxes to center points, applies EMA,
#  and predicts positions when detection is temporarily missing.
#  This eliminates "box trailing" because boxes are updated
#  BEFORE drawing, using the smoothed predicted center.
# ══════════════════════════════════════════════════════════════
class CenterTracker:
    """
    Maintains a per-ID dictionary of smoothed (cx, cy) centers.
    Uses EMA:  new = alpha * detected + (1-alpha) * previous
    alpha=0.70 → fast response (~3 frames to converge) + smooth.

    Also stores last-known head offset from body center so head
    can be predicted even when head detector misses.
    """

    def __init__(self, alpha: float = 0.70, max_age: int = 30):
        self.alpha   = alpha
        self.max_age = max_age          # frames before stale track removed
        self._cx:  Dict[int, float] = {}
        self._cy:  Dict[int, float] = {}
        self._age: Dict[int, int]   = {}  # frames since last detection
        # Head offset from body center: {tid: (dx, dy)}
        self._head_off: Dict[int, Tuple[float, float]] = {}

    def update(self, body_boxes: np.ndarray,
               body_ids: Optional[np.ndarray]) -> Dict[int, Tuple[int, int]]:
        """
        Feed new detections. Returns {tid: (cx, cy)} for ALL active
        tracks (including predicted positions for recently-missed IDs).
        """
        if body_ids is None or len(body_boxes) == 0:
            # Advance age; evict stale
            for tid in list(self._age.keys()):
                self._age[tid] += 1
                if self._age[tid] > self.max_age:
                    self._cx.pop(tid, None)
                    self._cy.pop(tid, None)
                    self._age.pop(tid, None)
                    self._head_off.pop(tid, None)
            return {tid: (int(self._cx[tid]), int(self._cy[tid]))
                    for tid in self._cx}

        seen = set()
        for box, tid in zip(body_boxes, body_ids):
            tid = int(tid)
            detected_cx = float((box[0] + box[2]) / 2)
            detected_cy = float((box[1] + box[3]) / 2)
            if tid in self._cx:
                # EMA blend
                self._cx[tid] = self.alpha * detected_cx + (1 - self.alpha) * self._cx[tid]
                self._cy[tid] = self.alpha * detected_cy + (1 - self.alpha) * self._cy[tid]
            else:
                self._cx[tid] = detected_cx
                self._cy[tid] = detected_cy
            self._age[tid] = 0
            seen.add(tid)

        # Age unseen tracks
        for tid in list(self._age.keys()):
            if tid not in seen:
                self._age[tid] += 1
                if self._age[tid] > self.max_age:
                    self._cx.pop(tid, None)
                    self._cy.pop(tid, None)
                    self._age.pop(tid, None)
                    self._head_off.pop(tid, None)

        return {tid: (int(self._cx[tid]), int(self._cy[tid]))
                for tid in self._cx}

    def update_head_offset(self, tid: int, head_cx: float,
                           head_cy: float):
        """Store head-to-body offset so head can be predicted later."""
        if tid in self._cx:
            dx = head_cx - self._cx[tid]
            dy = head_cy - self._cy[tid]
            if tid in self._head_off:
                alpha = 0.5
                ox, oy = self._head_off[tid]
                self._head_off[tid] = (alpha * dx + (1-alpha) * ox,
                                       alpha * dy + (1-alpha) * oy)
            else:
                self._head_off[tid] = (dx, dy)

    def predict_head(self, tid: int) -> Optional[Tuple[int, int]]:
        """Predict head position from last known body center + offset."""
        if tid not in self._cx or tid not in self._head_off:
            return None
        dx, dy = self._head_off[tid]
        return (int(self._cx[tid] + dx), int(self._cy[tid] + dy))

    def get_center(self, tid: int) -> Optional[Tuple[int, int]]:
        if tid in self._cx:
            return (int(self._cx[tid]), int(self._cy[tid]))
        return None
