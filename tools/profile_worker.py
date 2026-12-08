"""Time each stage of the real DetectionWorker loop on a clip.

bench_speed.py times the two networks alone. This runs the whole detection
thread the app runs (tracking, head pose, fusion, gates, density, smoothing)
and splits its per-frame time by stage, so the cost outside the networks is
visible too.

    venv\\Scripts\\python.exe tools\\profile_worker.py path\\to\\clip.mp4 [frames]
"""
import importlib.util
import os
import queue
import statistics
import sys
import tempfile
import threading
import time
import warnings
from collections import defaultdict, deque
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(os.getenv("CM_ROOT") or Path(__file__).resolve().parents[1])
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
os.environ.setdefault("CROWD_MASTER_DATA_DIR", tempfile.mkdtemp(prefix="cm_prof_"))

import cv2                          # noqa: E402

spec = importlib.util.spec_from_file_location("cm", ROOT / "crowd_master_v2.py")
cm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cm)

TIMES = defaultdict(list)
_counting = threading.Event()


def timed(name, fn):
    """Wrap fn so its wall time is recorded under name.

    No CUDA sync here: the head model runs on its own thread, and a sync would
    wait for both threads' GPU work and serialise them. The networks' results
    are copied to the CPU before they return, which waits for their own work.
    Stages that run in parallel add up to more than the total.
    """
    def wrapper(*a, **kw):
        t0 = time.perf_counter()
        out = fn(*a, **kw)
        if _counting.is_set():
            TIMES[name].append((time.perf_counter() - t0) * 1000)
        return out
    return wrapper


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    clip = sys.argv[1]
    n_frames = int(sys.argv[2]) if len(sys.argv) > 2 else 300
    warmup = 20

    cfg = cm.Config()
    cfg.API_ENABLED = False
    kw = cm.yolo_kw(cfg) if hasattr(cm, "yolo_kw") else {}
    if hasattr(cm, "load_yolo"):
        body = cm.load_yolo(cfg.BODY_MODEL, cfg.DEVICE)
    else:
        body = cm.YOLO(cfg.BODY_MODEL).to(cfg.DEVICE)
        try:
            body.model.fuse()
        except Exception:
            pass
    head_args = (cfg.HEAD_MODEL, cfg.DEVICE, cfg.HEAD_CONF_BASE,
                 cfg.HEAD_IOU, cfg.HEAD_PERSIST_FRAMES)
    head = cm.HeadDetector(*head_args, predict_kw=kw) if kw else cm.HeadDetector(*head_args)

    cap = cv2.VideoCapture(clip)
    ok, first = cap.read()
    if not ok:
        sys.exit(f"cannot open {clip}")
    h, w = first.shape[:2]

    gm = cm.GateManager(cfg)
    gm.gates = [cm.Gate(0, w // 2, 0, w // 2, h, (0, 220, 255))]
    result = cm.DetectionResult()
    dq = queue.Queue(maxsize=1)
    worker = cm.DetectionWorker(
        dq, result, body, head,
        cm.DetectionFusion(cfg.FUSION_DIST),
        cm.SlicedInference(cfg.SLICE_ROWS, cfg.SLICE_COLS, cfg.SLICE_OVERLAP),
        cm.DensityEstimator(cfg.CROWD_THRESHOLD),
        cm.AdaptiveConfidence(cfg.BODY_CONF_BASE),
        gm, cm.NullOnlineLearner(), cfg, h, warmup_frame=first)

    # Instance-level wrappers: the worker calls these through attributes.
    body.track = timed("body track", body.track)
    head.detect = timed("head detect", head.detect)
    worker.fusion.fuse = timed("fusion", worker.fusion.fuse)
    worker.density_est.estimate = timed("density", worker.density_est.estimate)
    gm.update_tracking = timed("gates", gm.update_tracking)
    worker.learner.inference = timed("cnn", worker.learner.inference)
    result.update = timed("result.update", result.update)
    counts = defaultdict(list)
    publish = result.update

    def record(**kw):
        if _counting.is_set():
            counts["body"].append(kw.get("body_count", 0))
            counts["head"].append(kw.get("head_count", 0))
        return publish(**kw)
    result.update = record
    worker.start()

    seen = 0
    while seen < n_frames + warmup:
        ok, fr = cap.read()
        if not ok:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue
        if seen == warmup:
            time.sleep(0.5)
            worker._infer_times = deque(maxlen=100000)
            _counting.set()
        dq.put((seen, fr))
        seen += 1
    time.sleep(1.0)
    worker.stop()
    worker.join(timeout=5)

    total = list(worker._infer_times)
    print(f"clip   {Path(clip).name}  {w}x{h}  ({len(total)} frames timed)")
    print(f"frame  {worker._cur_w}x{worker._cur_h}, network input "
          f"{getattr(worker, '_imgsz', kw.get('imgsz', 'default'))} px at the end")
    print(f"found  {statistics.mean(counts['body']):.1f} bodies, "
          f"{statistics.mean(counts['head']):.1f} heads per frame")
    print(f"{'stage':<15}{'mean ms':>9}{'p95':>8}")
    for name, v in sorted(TIMES.items(), key=lambda kv: -statistics.mean(kv[1])):
        p95 = sorted(v)[int(0.95 * (len(v) - 1))]
        print(f"{name:<15}{statistics.mean(v):9.2f}{p95:8.2f}")
    p95 = sorted(total)[int(0.95 * (len(total) - 1))]
    print(f"{'TOTAL / frame':<15}{statistics.mean(total):9.2f}{p95:8.2f}"
          "   (head detect runs alongside body track where the worker does that)")


if __name__ == "__main__":
    main()
