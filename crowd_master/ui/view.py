"""Pan and zoom of the displayed frame.
"""

from typing import Tuple

import cv2
import numpy as np

from crowd_master.config import Config


# ══════════════════════════════════════════════════════════════
#  PAN+ZOOM VIEW
# ══════════════════════════════════════════════════════════════
class PanZoomView:
    def __init__(self, cfg: Config):
        self.cfg    = cfg
        self.zoom   = cfg.DEFAULT_ZOOM
        self._pan_x = 0
        self._pan_y = 0
        self._fw    = 1920
        self._fh    = 1080

    def zoom_in(self):
        self.zoom = min(self.cfg.MAX_ZOOM,
                        round(self.zoom + self.cfg.ZOOM_STEP, 2))
        self._clamp()

    def zoom_out(self):
        self.zoom = max(self.cfg.MIN_ZOOM,
                        round(self.zoom - self.cfg.ZOOM_STEP, 2))
        if self.zoom <= 1.0:
            self._pan_x = self._pan_y = 0
        else:
            self._clamp()

    def pan(self, dx: int, dy: int):
        if self.zoom <= 1.0:
            return
        self._pan_x += dx
        self._pan_y += dy
        self._clamp()

    def reset(self):
        self.zoom = self.cfg.DEFAULT_ZOOM
        self._pan_x = self._pan_y = 0

    def _clamp(self):
        if self.zoom <= 1.0:
            self._pan_x = self._pan_y = 0
            return
        cw = self._fw / self.zoom
        ch = self._fh / self.zoom
        mx = max(0, int((self._fw - cw) / 2))
        my = max(0, int((self._fh - ch) / 2))
        self._pan_x = max(-mx, min(mx, self._pan_x))
        self._pan_y = max(-my, min(my, self._pan_y))

    def _crop_rect(self, w: int, h: int) -> Tuple[int, int, int, int]:
        cw = max(1, int(w / self.zoom))
        ch = max(1, int(h / self.zoom))
        cx = w // 2 + self._pan_x
        cy = h // 2 + self._pan_y
        x1 = max(0, min(cx - cw//2, w - cw))
        y1 = max(0, min(cy - ch//2, h - ch))
        return x1, y1, cw, ch

    def apply(self, frame: np.ndarray, enhance: bool = False) -> np.ndarray:
        h, w = frame.shape[:2]
        self._fw = w; self._fh = h
        self._clamp()

        if self.zoom == 1.0:
            if enhance:
                return self._enhance_pass(frame, strength=0.5)
            return frame

        if self.zoom > 1.0:
            x1, y1, cw, ch = self._crop_rect(w, h)
            roi = frame[y1:y1+ch, x1:x1+cw]
            up = cv2.resize(roi, (w, h), interpolation=cv2.INTER_LANCZOS4)

            if self.zoom >= 2.0:
                d     = 7 if self.zoom >= 4.0 else 5
                sigma = 55
                up = cv2.bilateralFilter(up, d=d, sigmaColor=sigma, sigmaSpace=sigma)

            us_str   = min(0.65, (self.zoom - 1.0) * 0.28)
            us_ksize = 5 if self.zoom >= 3.0 else 3
            up = self._unsharp(up, strength=us_str, ksize=us_ksize)

            if enhance:
                up = self._enhance_pass(up,
                    strength=min(1.2, 0.5 + (self.zoom - 1.0) * 0.25))
            return up

        nw = max(1, int(w * self.zoom))
        nh = max(1, int(h * self.zoom))
        small  = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
        canvas = np.zeros((h, w, 3), dtype=np.uint8)
        ox = (w - nw) // 2; oy = (h - nh) // 2
        canvas[oy:oy+nh, ox:ox+nw] = small
        return canvas

    @staticmethod
    def _unsharp(img: np.ndarray, strength: float, ksize: int = 3) -> np.ndarray:
        if strength < 0.05:
            return img
        blur = cv2.GaussianBlur(img, (ksize, ksize), 0)
        return cv2.addWeighted(img, 1.0 + strength, blur, -strength, 0)

    @staticmethod
    def _enhance_pass(img: np.ndarray, strength: float = 0.8) -> np.ndarray:
        try:
            lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            clip  = min(3.5, 1.6 + strength * 1.1)
            clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8))
            l     = clahe.apply(l)
            img   = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)
        except Exception:
            pass
        try:
            us_str = min(0.55, strength * 0.60)
            img    = PanZoomView._unsharp(img, strength=us_str, ksize=3)
        except Exception:
            pass
        try:
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
            hsv[:,:,1] = np.clip(hsv[:,:,1] * (1.0 + strength * 0.12), 0, 255)
            img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
        except Exception:
            pass
        return img
