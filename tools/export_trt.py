"""Build TensorRT engines for the body and pose models.

    python tools/export_trt.py [imgsz]

Writes yolov8s.engine and yolov8s-pose.engine next to the .pt files. Engines
are FP16 with a dynamic input shape, so the adaptive input size and
non-square frames keep working. An engine only runs on the GPU and the
TensorRT version it was built with, so build it on the machine that uses it.
The app then uses the engines on its own (CROWD_MASTER_TRT=0 turns that
off) and falls back to the .pt files if an engine does not load.
Needs TensorRT 10.x: 11.x builds FP16 only through nvidia-modelopt.
An engine accepts inputs up to twice the size it was built at (1280 px for the
default 640), which covers crowd mode at 960. For a larger CROWD_MASTER_IMGSZ,
build with that size.
"""

import sys
import time

from ultralytics import YOLO

imgsz = int(sys.argv[1]) if len(sys.argv) > 1 else 640

for name in ("yolov8s.pt", "yolov8s-pose.pt"):
    t0 = time.perf_counter()
    path = YOLO(name).export(format="engine", half=True, dynamic=True, imgsz=imgsz,
                             batch=1, device=0, verbose=False)
    print(f"{name} -> {path}  ({time.perf_counter() - t0:.0f} s)")
