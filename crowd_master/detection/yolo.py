"""Loading YOLO models (TensorRT engine when present) and the arguments every
call shares.
"""

import os
from pathlib import Path
from typing import Tuple, Optional

import numpy as np
from ultralytics import YOLO

from crowd_master.runtime import logger


def load_yolo(path: str, device: str) -> "YOLO":
    """Load a YOLO model from a .pt file or an exported TensorRT .engine.

    A .pt model is moved to the device and its Conv+BN layers fused. An
    engine is already compiled for one GPU (FP16, layers fused), and
    ultralytics refuses .to() and fuse() on it, so it is loaded as is.

    For a .pt path, an engine of the same name next to it (built by
    tools/export_trt.py) is used instead when running on CUDA, unless
    CROWD_MASTER_TRT=0. An engine only runs on the GPU and TensorRT version
    it was built with, so it is tried on a blank image first and the .pt is
    used if that fails.
    """
    engine = Path(path).with_suffix(".engine")
    if (str(path).endswith(".pt") and engine.exists() and str(device).startswith("cuda")
            and os.getenv("CROWD_MASTER_TRT", "1") != "0"):
        try:
            model = YOLO(str(engine), task="pose" if "pose" in engine.name else "detect")
            model.predict(np.zeros((64, 64, 3), np.uint8), imgsz=64, verbose=False)
            logger.info("%s: TensorRT engine %s", path, engine.name)
            model.backend_name = "TensorRT"     # shown in the session report
            return model
        except Exception as e:
            logger.warning("%s: engine %s unusable (%s), using the .pt", path, engine.name, e)
    model = YOLO(path)
    if str(path).endswith(".pt"):
        model.to(device)
        try:
            model.model.fuse()
        except Exception:
            pass
    model.backend_name = "PyTorch" if str(path).endswith(".pt") else Path(path).suffix.lstrip(".")
    return model


def yolo_kw(cfg, imgsz: Optional[int] = None) -> dict:
    """Arguments every YOLO call needs so it runs the way Config says.

    ultralytics 8.4 replaced `half` with `quantize` (16 = FP16, None = FP32)
    and warns on every call that still passes `half`, so it is not used.
    imgsz overrides cfg.IMGSZ (the adaptive size) and is rounded up to the
    network stride of 32, which ultralytics would otherwise do with a warning.
    """
    size = int(cfg.IMGSZ if imgsz is None else imgsz)
    size = max(32, -(-size // 32) * 32)
    return {"quantize": 16 if cfg.USE_FP16 else None, "imgsz": size}


def infer_size(frame_w: int, frame_h: int, long_side: int) -> Tuple[int, int]:
    """Size the detector works at: the frame scaled so its long side is
    long_side, aspect ratio kept, both sides even.

    Frames used to be resized to a fixed 960x540 whatever their shape, which
    squashed a 4:3 picture by a quarter and a portrait phone video to a third
    of its height, so the network saw distorted people.
    """
    s = long_side / max(frame_w, frame_h, 1)
    return (max(2, int(round(frame_w * s / 2)) * 2),
            max(2, int(round(frame_h * s / 2)) * 2))
