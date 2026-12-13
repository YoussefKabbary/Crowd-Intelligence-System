"""Drawing boxes, heads and zones on a frame; saving snapshots.
"""

from datetime import datetime
from pathlib import Path
from typing import List, Tuple, Optional

import cv2
import numpy as np

from crowd_master.config import Config
from crowd_master.runtime import logger


# ══════════════════════════════════════════════════════════════
#  DRAW HELPERS
# ══════════════════════════════════════════════════════════════
def draw_boxes(frame: np.ndarray, boxes: np.ndarray,
               ids, confs, crowd_thr: int, cfg: Config):
    n = len(boxes)
    c = (cfg.BOX_COLOR_LOW  if n < crowd_thr//2 else
         cfg.BOX_COLOR_MED  if n < crowd_thr    else
         cfg.BOX_COLOR_HIGH)
    for i, box in enumerate(boxes):
        x1,y1,x2,y2 = map(int, box)
        cv2.rectangle(frame, (x1,y1), (x2,y2), c, 2)
        tid  = int(ids[i])     if ids   is not None and i < len(ids)   else i
        conf = float(confs[i]) if confs is not None and i < len(confs) else 0.0
        label = f"id:{tid} {conf:.2f}"
        (tw,th),_ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
        ly = max(th+4, y1)
        cv2.rectangle(frame, (x1,ly-th-4), (x1+tw+4,ly), c, -1)
        cv2.putText(frame, label, (x1+2, ly-2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255,255,255), 1, cv2.LINE_AA)
    return frame


def draw_heads(frame: np.ndarray,
               head_centers: List[Tuple[int,int]],
               orphan_centers: List[Tuple[int,int]],
               cfg: Config):
    r = cfg.HEAD_DOT_RADIUS
    for (hx,hy) in head_centers:
        cv2.circle(frame, (int(hx),int(hy)), r+2, cfg.HEAD_DOT_BORDER, -1)
        cv2.circle(frame, (int(hx),int(hy)), r,   cfg.HEAD_DOT_COLOR,  -1)
    for (hx,hy) in orphan_centers:
        cv2.circle(frame, (int(hx),int(hy)), r+5, (0,255,255), -1)
        cv2.circle(frame, (int(hx),int(hy)), r+3, (0,200,255), -1)
        cv2.putText(frame, "+", (int(hx)-5, int(hy)+4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0,0,0), 1, cv2.LINE_AA)
    return frame


def draw_zones(frame: np.ndarray, zones_dict: dict,
               counts_dict: dict, fw: int, fh: int):
    COLORS = [(200,200,60),(60,200,120),(60,120,200),(200,60,120),(120,60,200)]
    for i, (name,(x1p,y1p,x2p,y2p)) in enumerate(zones_dict.items()):
        px1=int(x1p*fw); py1=int(y1p*fh)
        px2=int(x2p*fw); py2=int(y2p*fh)
        col = COLORS[i % len(COLORS)]
        ov  = frame.copy()
        cv2.rectangle(ov, (px1,py1), (px2,py2), col, -1)
        cv2.addWeighted(ov, 0.12, frame, 0.88, 0, frame)
        cv2.rectangle(frame, (px1,py1), (px2,py2), col, 1)
        cv2.putText(frame, f"{name}:{counts_dict.get(name,0)}",
                    (px1+4, py1+16), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, col, 1, cv2.LINE_AA)
    return frame


# ══════════════════════════════════════════════════════════════
#  TKINTER VIDEO LAUNCHER
#  Simple GUI that lets the user pick a video file before
#  the OpenCV window opens. No config editing required.
# ══════════════════════════════════════════════════════════════


def save_snapshot(frame: np.ndarray, cfg: Config, prefix: str = "snapshot") -> Optional[str]:
    try:
        shot_dir = Path(cfg._data_dir) / "snapshots"
        shot_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = shot_dir / f"{prefix}_{ts}.jpg"
        ok = cv2.imwrite(str(out_path), frame)
        if ok:
            logger.info(f"Snapshot saved: {out_path}")
            return str(out_path)
        logger.error(f"Snapshot save failed: {out_path}")
    except Exception as exc:
        logger.error(f"Snapshot save failed: {exc}")
    return None
