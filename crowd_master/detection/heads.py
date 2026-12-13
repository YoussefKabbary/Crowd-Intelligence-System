"""Head detection from the pose model, used where bodies are hidden.
"""

import math
from typing import List, Tuple, Optional

import cv2
import numpy as np

from crowd_master.detection.yolo import load_yolo


# ══════════════════════════════════════════════════════════════
#  HEAD DETECTOR
# ══════════════════════════════════════════════════════════════
class HeadDetector:
    HEAD_KPS = [0, 1, 2, 3, 4]

    class _TrackedHead:
        __slots__ = ("x","y","vx","vy","ttl","conf","alpha")
        def __init__(self, x, y, conf=1.0, alpha=0.45):
            self.x  = float(x); self.y  = float(y)
            self.vx = 0.0;      self.vy = 0.0
            self.ttl  = 0
            self.conf = conf
            self.alpha = alpha

        def predict(self):
            return self.x + self.vx * 0.8, self.y + self.vy * 0.8

        def update(self, nx, ny):
            a = self.alpha
            new_vx = nx - self.x
            new_vy = ny - self.y
            self.vx = 0.5 * self.vx + 0.5 * new_vx
            self.vy = 0.5 * self.vy + 0.5 * new_vy
            self.x = a * nx + (1 - a) * self.x
            self.y = a * ny + (1 - a) * self.y
            self.ttl = 0

        def center(self) -> Tuple[int, int]:
            return int(self.x), int(self.y)

    def __init__(self, model_path: str, device: str,
                 conf: float = 0.18, iou: float = 0.30,
                 persist_frames: int = 6, predict_kw: Optional[dict] = None):
        self.model          = load_yolo(model_path, device)
        self.predict_kw     = dict(predict_kw or {})
        self.conf           = conf
        self.iou            = iou
        self.persist_frames = persist_frames
        self._tracks: List["HeadDetector._TrackedHead"] = []
        self._MATCH_DIST   = 50
        self._MIN_CONF_GHOST = 0.15

    def detect(self, frame_bgr: np.ndarray, use_tta: bool = False,
               imgsz: Optional[int] = None) -> Tuple[List[Tuple[int,int]], int]:
        """Head centres for this frame. imgsz overrides the network input size
        given at construction (the detection worker adapts it to load)."""
        raw = self._detect_raw(frame_bgr, imgsz)
        if use_tta:
            w   = frame_bgr.shape[1]
            raw2= self._detect_raw(cv2.flip(frame_bgr, 1), imgsz)
            raw2= [(w - x, y, c) for (x, y, c) in raw2]
            raw = self._dedup_with_conf(raw + raw2)

        matched_track_ids = set()
        unmatched_dets    = []

        for (dx, dy, dc) in raw:
            best_tid  = -1
            best_dist = self._MATCH_DIST * (1.5 if len(self._tracks) > 20 else 1.0)

            for i, t in enumerate(self._tracks):
                px, py = t.predict()
                dist = math.hypot(dx - px, dy - py)
                if dist < best_dist:
                    best_dist = dist
                    best_tid  = i

            if best_tid >= 0:
                self._tracks[best_tid].update(dx, dy)
                self._tracks[best_tid].conf = dc
                matched_track_ids.add(best_tid)
            else:
                unmatched_dets.append((dx, dy, dc))

        new_tracks = []
        for i, t in enumerate(self._tracks):
            if i in matched_track_ids:
                new_tracks.append(t)
            else:
                t.ttl += 1
                if t.ttl <= self.persist_frames:
                    t.x += t.vx * 0.5
                    t.y += t.vy * 0.5
                    t.vx *= 0.5; t.vy *= 0.5
                    t.conf *= 0.85
                    if t.conf >= self._MIN_CONF_GHOST:
                        new_tracks.append(t)

        for (dx, dy, dc) in unmatched_dets:
            nh = HeadDetector._TrackedHead(dx, dy, conf=dc, alpha=0.45)
            new_tracks.append(nh)

        self._tracks = new_tracks
        centers = [t.center() for t in self._tracks]
        return centers, len(centers)

    def _detect_raw(self, frame: np.ndarray,
                    imgsz: Optional[int] = None) -> List[Tuple[int,int,float]]:
        kw = dict(self.predict_kw)
        if imgsz is not None:
            kw["imgsz"] = imgsz
        res = self.model(frame, conf=self.conf, iou=self.iou, verbose=False, **kw)
        out: List[Tuple[int,int,float]] = []
        if res[0].keypoints is None or res[0].keypoints.xy is None:
            return out
        kps_all = res[0].keypoints.xy.cpu().numpy()
        kps_c   = (res[0].keypoints.conf.cpu().numpy()
                   if res[0].keypoints.conf is not None else None)
        person_c = (res[0].boxes.conf.cpu().numpy()
                    if res[0].boxes is not None else None)
        for p_idx, kps in enumerate(kps_all):
            pts: List[Tuple[float,float,float]] = []
            for ki in self.HEAD_KPS:
                x, y = kps[ki]
                if x < 1 and y < 1:
                    continue
                kp_conf = kps_c[p_idx][ki] if kps_c is not None else 1.0
                if kp_conf < 0.18:
                    continue
                pts.append((float(x), float(y), float(kp_conf)))
            if pts:
                cx  = float(np.mean([p[0] for p in pts]))
                cy  = float(np.mean([p[1] for p in pts]))
                conf= float(np.mean([p[2] for p in pts]))
                if person_c is not None and p_idx < len(person_c):
                    conf = (conf + float(person_c[p_idx])) / 2.0
                out.append((int(cx), int(cy), conf))
        return out

    @staticmethod
    def _dedup_with_conf(dets: List[Tuple[int,int,float]],
                          dist: int = 22) -> List[Tuple[int,int,float]]:
        dets = sorted(dets, key=lambda d: d[2], reverse=True)
        out: List[Tuple[int,int,float]] = []
        for (x, y, c) in dets:
            if not any(math.hypot(x-ox, y-oy) < dist for (ox,oy,_) in out):
                out.append((x, y, c))
        return out
