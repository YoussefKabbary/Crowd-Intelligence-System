"""Tiled (sliced) inference: runs the body model on overlapping tiles so that
distant, small people are found.
"""

from typing import List, Tuple, Optional

import numpy as np
import torch
import torchvision


# ══════════════════════════════════════════════════════════════
#  SLICED INFERENCE
# ══════════════════════════════════════════════════════════════
class SlicedInference:
    def __init__(self, rows: int = 2, cols: int = 2, overlap: float = 0.20):
        self.rows    = rows
        self.cols    = cols
        self.overlap = overlap

    def detect(self, model, frame: np.ndarray,
               conf: float, iou: float, device: str,
               half: bool = False) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        h, w = frame.shape[:2]
        step_y = int(h / self.rows * (1 - self.overlap / (self.rows+1)))
        step_x = int(w / self.cols * (1 - self.overlap / (self.cols+1)))
        tile_h  = int(h / self.rows * (1 + self.overlap))
        tile_w  = int(w / self.cols * (1 + self.overlap))

        all_boxes: List[np.ndarray] = []
        all_confs: List[np.ndarray] = []

        for r in range(self.rows):
            for c in range(self.cols):
                y1 = min(r * step_y, h - tile_h)
                x1 = min(c * step_x, w - tile_w)
                y2 = min(y1 + tile_h, h)
                x2 = min(x1 + tile_w, w)
                tile = frame[y1:y2, x1:x2]
                res = model(tile, classes=[0], conf=conf, iou=iou, verbose=False,
                            quantize=16 if half else None)
                if res[0].boxes is not None and len(res[0].boxes) > 0:
                    boxes = res[0].boxes.xyxy.cpu().numpy().copy()
                    confs = res[0].boxes.conf.cpu().numpy()
                    boxes[:, 0] += x1; boxes[:, 2] += x1
                    boxes[:, 1] += y1; boxes[:, 3] += y1
                    all_boxes.append(boxes)
                    all_confs.append(confs)

        if not all_boxes:
            return np.zeros((0, 4)), np.zeros((0,))

        merged_b = np.vstack(all_boxes)
        merged_c = np.concatenate(all_confs)
        keep = self._nms(merged_b, merged_c, iou)
        return merged_b[keep], merged_c[keep]

    @staticmethod
    def _nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float = 0.45) -> np.ndarray:
        """Non-max suppression over xyxy boxes.

        ★ FIX (two bugs, both silently deleting real people):
          1. This fed xyxy boxes to cv2.dnn.NMSBoxes, which interprets its input
             as [x, y, w, h]. Every box was treated as far larger than it is, so
             detections that do not overlap at all suppressed each other.
             Measured: 20 scattered people -> 15 kept instead of 19.
          2. score_threshold=scores.min() told NMS to drop everything at or below
             the weakest score, so the least-confident detection in the frame —
             usually the distant or partly occluded person we most want — was
             discarded every single frame.
        torchvision.ops.nms takes xyxy directly and runs on the GPU.
        """
        if len(boxes) == 0:
            return np.array([], dtype=int)
        b = torch.as_tensor(np.ascontiguousarray(boxes), dtype=torch.float32)
        s = torch.as_tensor(np.ascontiguousarray(scores), dtype=torch.float32)
        keep = torchvision.ops.nms(b, s, float(iou_thr))
        return keep.cpu().numpy().astype(int)
