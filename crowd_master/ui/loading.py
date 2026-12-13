"""Loading screen shown while the models load.
"""

from typing import List

import cv2
import numpy as np

from crowd_master.display import highgui_available, safe_wait_key
from crowd_master.runtime import logger


# ══════════════════════════════════════════════════════════════
#  LOADING SCREEN
# ══════════════════════════════════════════════════════════════
class LoadingScreen:
    def __init__(self, title: str, steps: List[str]):
        self.title   = title
        self.steps   = steps
        self.total   = len(steps)
        self.current = 0
        self._w, self._h = 820, 310
        self._win    = "Loading"
        self._enabled = highgui_available()
        if self._enabled:
            cv2.namedWindow(self._win, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self._win, self._w, self._h)
            self._draw(0, "Initializing...")
        else:
            logger.info("Loading: Initializing...")

    def step(self, label: str = ""):
        self.current += 1
        pct = int(self.current / self.total * 100)
        lbl = label or (self.steps[self.current-1]
                        if self.current-1 < len(self.steps) else "")
        self._draw(pct, lbl)
        if self._enabled:
            safe_wait_key(1)

    def _draw(self, pct: int, label: str):
        img = np.full((self._h, self._w, 3), (18,18,18), dtype=np.uint8)
        cv2.putText(img, self.title, (self._w//2-250, 52),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, (200,200,200), 2, cv2.LINE_AA)
        cv2.putText(img, f"{pct}%", (self._w//2-28, 138),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,220,255), 2, cv2.LINE_AA)
        bx1,by1,bx2,by2 = 55,153, self._w-55, 188
        cv2.rectangle(img, (bx1,by1), (bx2,by2), (50,50,50), -1)
        fx = bx1 + int((bx2-bx1)*pct/100)
        if fx > bx1:
            bar = np.zeros((by2-by1, fx-bx1, 3), dtype=np.uint8)
            for x in range(fx-bx1):
                t = x / max(fx-bx1-1, 1)
                bar[:,x] = [int(255*(1-t)), int(220*t), 0]
            img[by1:by2, bx1:fx] = bar
        cv2.rectangle(img, (bx1,by1), (bx2,by2), (80,80,80), 1)
        cv2.putText(img, label,
                    (self._w//2 - min(len(label)*7, 370), 232),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, (150,150,150), 1, cv2.LINE_AA)
        cv2.putText(img, f"Step {self.current}/{self.total}",
                    (self._w-165, 268), cv2.FONT_HERSHEY_SIMPLEX,
                    0.43, (100,100,100), 1, cv2.LINE_AA)
        if self._enabled:
            cv2.imshow(self._win, img)
        else:
            logger.info("Loading %d%% - %s", pct, label)

    def done(self):
        self._draw(100, "Ready!")
        if self._enabled:
            safe_wait_key(700)
            cv2.destroyWindow(self._win)
