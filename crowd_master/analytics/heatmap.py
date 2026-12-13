"""Accumulated position heatmap.
"""

from typing import List, Tuple

import cv2
import numpy as np


# ══════════════════════════════════════════════════════════════
class CrowdHeatmap:
    def __init__(self, w: int, h: int, decay: float = 0.96, radius: int = 45):
        self.w = w; self.h = h
        self.decay  = decay
        self.radius = radius
        self.heat   = np.zeros((h, w), dtype=np.float32)
        r = radius
        g = cv2.getGaussianKernel(2*r+1, r/2.5)
        self._kernel = (g * g.T).astype(np.float32)
        self._kernel /= self._kernel.max()

    def update(self, centers: List[Tuple[int,int]]):
        self.heat *= self.decay
        r = self.radius
        for (cx, cy) in centers:
            sx, sy = int(cx), int(cy)
            x1 = max(0, sx-r); x2 = min(self.w, sx+r+1)
            y1 = max(0, sy-r); y2 = min(self.h, sy+r+1)
            kx1 = x1-(sx-r); kx2 = kx1+(x2-x1)
            ky1 = y1-(sy-r); ky2 = ky1+(y2-y1)
            if x2 > x1 and y2 > y1:
                self.heat[y1:y2, x1:x2] += self._kernel[ky1:ky2, kx1:kx2]

    def render(self, frame: np.ndarray, alpha: float = 0.55) -> np.ndarray:
        if self.heat.max() < 0.001:
            return frame
        norm    = np.clip(self.heat / (self.heat.max()+1e-5), 0, 1)
        # The heat buffer is kept at video resolution while the display frame may
        # have been upscaled for the overlays, so match the target before blending.
        fh, fw = frame.shape[:2]
        if norm.shape != (fh, fw):
            norm = cv2.resize(norm, (fw, fh), interpolation=cv2.INTER_LINEAR)
        colored = cv2.applyColorMap((norm*255).astype(np.uint8), cv2.COLORMAP_JET)
        mask    = np.stack([(norm > 0.05).astype(np.float32)]*3, axis=-1)
        return (colored.astype(np.float32)*alpha*mask +
                frame.astype(np.float32)*(1-alpha*mask)).astype(np.uint8)
