"""Measure per-frame detection time on a real clip, the same way the app runs it.

Runs the body tracker and the head (pose) detector exactly as DetectionWorker
calls them, on frames resized to the working size, and prints mean / p50 / p95
milliseconds for each model and for the pair. It also prints the dtype and the
input size the models really ran at, so a README number can be checked instead
of assumed.

    venv\\Scripts\\python.exe tools\\bench_speed.py path\\to\\clip.mp4 [frames]

Settings come from the app's own Config (CROWD_MASTER_* environment variables
still apply), so the numbers match what the app does on this machine. Models
load the way the app loads them: a TensorRT engine next to a .pt is used when
one exists. Set CROWD_MASTER_TRT=0 to measure PyTorch.
"""
import importlib.util
import os
import statistics
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(os.getenv("CM_ROOT") or Path(__file__).resolve().parents[1])
os.chdir(ROOT)                      # weights are resolved relative to the repo
sys.path.insert(0, str(ROOT))

import cv2                          # noqa: E402
import torch                        # noqa: E402

spec = importlib.util.spec_from_file_location("cm", ROOT / "crowd_master_v2.py")
cm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cm)


def pct(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(round(q * (len(values) - 1))))]


def first_param(module):
    """First weight tensor of a torch module, or None (a TensorRT engine has none)."""
    params = getattr(module, "parameters", None)
    return next(params(), None) if callable(params) else None


def dtype_of(yolo):
    """dtype of the weights the predictor actually runs, not the ones we loaded."""
    backend = getattr(getattr(yolo, "predictor", None), "model", None)
    if backend is None:
        p = first_param(yolo.model)
        return p.dtype if p is not None else "TensorRT engine"
    p = first_param(getattr(backend, "model", backend))
    if p is None:
        return "TensorRT engine (precision set when it was built)"
    return f"{p.dtype} (fp16 flag {getattr(backend, 'fp16', '?')})"


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    clip = sys.argv[1]
    n_frames = int(sys.argv[2]) if len(sys.argv) > 2 else 300
    warmup = 20

    cfg = cm.Config()
    # Older versions have no yolo_kw: they called YOLO with no half / imgsz.
    kw = cm.yolo_kw(cfg) if hasattr(cm, "yolo_kw") else {}
    if hasattr(cm, "load_yolo"):    # the app's own loader: engine if built, else .pt
        body = cm.load_yolo(cfg.BODY_MODEL, cfg.DEVICE)
    else:
        body = cm.YOLO(cfg.BODY_MODEL).to(cfg.DEVICE)
        if cfg.USE_FP16 and not kw:
            body.model.half()       # what the old main() did
        try:
            body.model.fuse()
        except Exception:
            pass
    head_args = (cfg.HEAD_MODEL, cfg.DEVICE, cfg.HEAD_CONF_BASE,
                 cfg.HEAD_IOU, cfg.HEAD_PERSIST_FRAMES)
    head = cm.HeadDetector(*head_args, predict_kw=kw) if kw else cm.HeadDetector(*head_args)

    track_kwargs = dict(classes=[0], persist=True, verbose=False,
                        tracker=cfg.TRACKER, conf=0.25, iou=cfg.BODY_IOU, **kw)

    cap = cv2.VideoCapture(clip)
    if not cap.isOpened():
        sys.exit(f"cannot open {clip}")

    t_body, t_head = [], []
    n_boxes = []
    split = {"preprocess": [], "inference": [], "postprocess": []}
    seen = 0
    sync = torch.cuda.synchronize if torch.cuda.is_available() else (lambda: None)
    while seen < n_frames + warmup:
        ok, frame = cap.read()
        if not ok:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue
        if hasattr(cm, "infer_size"):   # the app's working size: long side INFER_W, aspect kept
            small = cv2.resize(frame, cm.infer_size(frame.shape[1], frame.shape[0], cfg.INFER_W))
        else:
            small = cv2.resize(frame, (960, 540))

        sync(); t0 = time.perf_counter()
        res = body.track(small, **track_kwargs)
        sync(); t1 = time.perf_counter()
        head.detect(small)
        sync(); t2 = time.perf_counter()

        if seen >= warmup:
            for k in split:
                split[k].append(res[0].speed.get(k, 0.0))
            n_boxes.append(0 if res[0].boxes is None else len(res[0].boxes))
            t_body.append((t1 - t0) * 1000)
            t_head.append((t2 - t1) * 1000)
        seen += 1
    cap.release()

    total = [a + b for a, b in zip(t_body, t_head)]
    in_shape = tuple(res[0].orig_shape)
    run_shape = getattr(body.predictor, "imgsz", None) if body.predictor else None
    print(f"clip          {Path(clip).name}  ({len(total)} frames after {warmup} warm-up)")
    print(f"device        {cfg.DEVICE}  "
          f"{torch.cuda.get_device_name(0) if torch.cuda.is_available() else ''}")
    print(f"frame given   {in_shape[1]}x{in_shape[0]}")
    print(f"model imgsz   {run_shape}")
    print(f"body dtype    {dtype_of(body)}")
    print(f"head dtype    {dtype_of(head.model)}")
    print(f"people found  {statistics.mean(n_boxes):.1f} per frame (body model, conf 0.25)")
    print("body split    " + "   ".join(
        f"{k} {statistics.mean(v):.1f}" for k, v in split.items()) + "  ms (ultralytics)")
    for name, v in (("body", t_body), ("head", t_head), ("body+head", total)):
        print(f"{name:<12}  mean {statistics.mean(v):6.1f} ms   "
              f"p50 {pct(v, .5):6.1f}   p95 {pct(v, .95):6.1f}")


if __name__ == "__main__":
    main()
