"""The logic around the networks: sizes, NMS, fusion, adaptive settings."""
from collections import deque

import numpy as np
import pytest


# ── yolo_kw / infer_size ────────────────────────────────────────────
@pytest.mark.parametrize("asked, sent", [(960, 960), (1000, 1024), (33, 64), (1, 32)])
def test_yolo_kw_rounds_up_to_the_stride(cm, asked, sent):
    assert cm.yolo_kw(cm.Config(), asked)["imgsz"] == sent


def test_yolo_kw_defaults_to_config(cm):
    cfg = cm.Config()
    cfg.IMGSZ, cfg.USE_FP16 = 640, False
    assert cm.yolo_kw(cfg) == {"imgsz": 640, "quantize": None}
    cfg.USE_FP16 = True
    assert cm.yolo_kw(cfg)["quantize"] == 16


@pytest.mark.parametrize("frame, size", [
    ((1280, 720), (960, 540)),     # 16:9 unchanged from the old fixed size
    ((640, 480), (960, 720)),      # 4:3 no longer squashed
    ((1080, 1920), (540, 960)),    # portrait phone video
    ((960, 540), (960, 540)),
])
def test_infer_size_keeps_aspect_ratio(cm, frame, size):
    assert cm.infer_size(*frame, 960) == size


# ── NMS and overlap ─────────────────────────────────────────────────
def test_nms_keeps_the_stronger_of_two_overlapping_boxes(cm):
    boxes = np.array([[0, 0, 100, 200], [5, 5, 105, 205]], dtype=np.float32)
    keep = cm.SlicedInference._nms(boxes, np.array([0.6, 0.9]), 0.45)
    assert keep.tolist() == [1]


def test_nms_keeps_people_who_do_not_overlap(cm):
    # The old cv2.dnn.NMSBoxes call read xyxy as xywh and dropped these.
    boxes = np.array([[i * 50, 0, i * 50 + 40, 100] for i in range(20)], dtype=np.float32)
    scores = np.linspace(0.3, 0.9, 20)
    assert len(cm.SlicedInference._nms(boxes, scores, 0.45)) == 20


def test_nms_keeps_the_weakest_detection_if_it_is_alone(cm):
    boxes = np.array([[0, 0, 40, 100], [500, 0, 540, 100]], dtype=np.float32)
    assert len(cm.SlicedInference._nms(boxes, np.array([0.9, 0.12]), 0.45)) == 2


def test_nms_of_nothing(cm):
    assert len(cm.SlicedInference._nms(np.zeros((0, 4)), np.zeros(0))) == 0


def test_overlaps_any(cm):
    tracked = np.array([[0, 0, 100, 200]], dtype=np.float32)
    cand = np.array([[2, 2, 102, 202], [400, 0, 500, 200]], dtype=np.float32)
    mask = cm.DetectionWorker._overlaps_any(cand, tracked, 0.45)
    assert mask.tolist() == [True, False]
    assert cm.DetectionWorker._overlaps_any(cand, np.zeros((0, 4)), 0.45).tolist() == [False, False]


# ── Fusion, density, confidence ─────────────────────────────────────
def test_fusion_matches_heads_to_bodies_and_counts_orphans(cm):
    fusion = cm.DetectionFusion(dist_thresh=55)
    bodies = np.array([[100, 100, 160, 300]], dtype=np.float32)
    heads = [(130, 120),          # inside the body's top: same person
             (600, 100)]          # nobody's head: an occluded extra person
    final, orphans, avg = fusion.fuse(bodies, np.array([0.8]), heads, 2, 1)
    assert orphans == [(600, 100)]
    assert final == 2
    assert avg == pytest.approx(0.8)


def test_fusion_without_bodies_counts_heads(cm):
    final, orphans, _ = cm.DetectionFusion().fuse(np.zeros((0, 4)), None, [(1, 1), (50, 50)], 2, 0)
    assert final == 2 and len(orphans) == 2


def test_density_is_ignored_below_a_dense_crowd(cm):
    est = cm.DensityEstimator(crowd_thr=15)
    busy = np.random.default_rng(0).integers(0, 255, (180, 320), dtype=np.uint8)
    assert est.estimate(busy, 7) == 7
    assert len(est._history) == 0          # edge pass skipped


def test_density_can_only_raise_a_dense_count(cm):
    est = cm.DensityEstimator(crowd_thr=15)
    busy = np.random.default_rng(0).integers(0, 255, (540, 960), dtype=np.uint8)
    assert est.estimate(busy, 40) >= 40


def test_adaptive_confidence_drops_only_for_crowds(cm):
    ac = cm.AdaptiveConfidence(base=0.25)
    assert ac.update(2, 1280 * 720) == 0.25
    for _ in range(30):
        c = ac.update(250, 1280 * 720)
    assert c < 0.25


# ── Adaptive network size ───────────────────────────────────────────
@pytest.fixture
def worker(cm):
    """A DetectionWorker with only what _adapt_imgsz reads (no models)."""
    w = object.__new__(cm.DetectionWorker)
    w.cfg = cm.Config()
    w.cfg.IMGSZ, w.cfg.IMGSZ_MIN, w.cfg.TARGET_FPS = 960, 320, 25
    w._imgsz = 960
    w._plain_ms = deque(maxlen=8)
    return w


def feed(worker, ms, n=8):
    for _ in range(n):
        worker._plain_ms.append(ms)
    worker._adapt_imgsz()


def test_slow_frames_step_the_network_down(worker):
    feed(worker, 60.0)                 # 16.7 fps < 0.8 * 25
    assert worker._imgsz == 928
    assert len(worker._plain_ms) == 0  # the new size is judged on its own frames


def test_no_change_until_the_window_is_full(worker):
    feed(worker, 60.0, n=7)
    assert worker._imgsz == 960


def test_fast_frames_step_back_up_but_not_past_imgsz(worker):
    worker._imgsz = 640
    feed(worker, 20.0)                 # 50 fps
    assert worker._imgsz == 704
    worker._imgsz = 928
    feed(worker, 20.0)
    assert worker._imgsz == 960


def test_never_below_the_floor(worker):
    worker._imgsz = 320
    feed(worker, 500.0)
    assert worker._imgsz == 320


def test_target_fps_zero_disables_it(worker):
    worker.cfg.TARGET_FPS = 0
    feed(worker, 500.0)
    assert worker._imgsz == 960


def test_a_configured_size_below_the_floor_is_its_own_floor(worker):
    worker.cfg.IMGSZ = worker._imgsz = 256
    feed(worker, 500.0)
    assert worker._imgsz == 256        # "stepping down" must never raise it to 320


# ── The detection loop survives a failing frame ─────────────────────
@pytest.fixture
def looping(cm, worker, monkeypatch):
    """A worker whose loop reads queued frames; _process is swapped per test."""
    import queue
    import threading
    worker.detect_queue = queue.Queue()
    worker._stop = threading.Event()
    worker.result = cm.DetectionResult()
    monkeypatch.setattr(cm.time, "sleep", lambda s: None)
    return worker


def run_loop(w, outcomes):
    """Feed one frame per outcome (an exception to raise, or None) and run
    the loop until they are used up. Returns the frame ids processed."""
    seen = []

    def process(frame_id, frame):
        seen.append(frame_id)
        if len(seen) == len(outcomes):
            w._stop.set()
        if outcomes[frame_id] is not None:
            raise outcomes[frame_id]

    w._process = process
    w._stop.clear()
    for i in range(len(outcomes)):
        w.detect_queue.put((i, None))
    w._loop()
    return seen


def test_a_failing_frame_does_not_stop_detection(looping):
    seen = run_loop(looping, [None, RuntimeError("boom"), None, None])
    assert seen == [0, 1, 2, 3]
    assert looping.result.detection_error == ""


def test_persistent_failure_is_shown_not_hidden(looping):
    run_loop(looping, [RuntimeError("boom")] * 12)
    assert looping.result.detection_error == "DETECTION STOPPED: boom"


def test_the_error_clears_once_detection_recovers(looping):
    run_loop(looping, [RuntimeError("boom")] * 10 + [None])
    assert looping.result.detection_error == ""


def test_out_of_memory_shrinks_the_network_input(looping):
    oom = RuntimeError("CUDA out of memory. Tried to allocate 20.00 MiB")
    run_loop(looping, [oom])
    assert looping._imgsz == 832
    run_loop(looping, [oom] * 8)
    assert looping._imgsz == 320       # never below the floor


# ── Head tracker (no model: detections are injected) ────────────────
@pytest.fixture
def heads(cm):
    h = object.__new__(cm.HeadDetector)
    h.persist_frames = 6
    h._tracks = []
    h._MATCH_DIST = 50
    h._MIN_CONF_GHOST = 0.15
    h.frames = []
    h._detect_raw = lambda frame, imgsz=None: h.frames.pop(0)
    return h


def test_a_head_missed_for_a_few_frames_is_kept(heads):
    heads.frames = [[(100, 100, 0.9)]] + [[]] * 6
    counts = [heads.detect(None)[1] for _ in range(7)]
    assert counts == [1] * 7


def test_a_head_gone_for_good_is_dropped(heads):
    heads.frames = [[(100, 100, 0.9)]] + [[]] * 7
    counts = [heads.detect(None)[1] for _ in range(8)]
    assert counts[-1] == 0


def test_a_moving_head_keeps_one_track(heads):
    heads.frames = [[(100 + 10 * i, 100, 0.9)] for i in range(10)]
    counts = [heads.detect(None)[1] for _ in range(10)]
    assert max(counts) == 1


# ── Report figures ──────────────────────────────────────────────────
def test_a_component_that_did_not_run_reports_off(cm):
    assert cm.fmt_metric(None) == "off"     # not 0.00, which would read as perfect
    assert cm.fmt_metric(1.5) == "1.50"


def test_forecast_error_is_scored_five_seconds_later(cm):
    fb = cm.FeedbackLoop()
    fb.update(10, 0, 12, now=0.0)                 # "in 5 s there will be 12"
    for t in (0.1, 0.5, 2.0, 4.9):                # fast ticks must not score it early
        fb.update(10, 0, 12, now=t)
    assert fb.mae_lstm_n == 0
    fb.update(11, 0, 11, now=5.0)                 # 5 s later there are 11
    assert fb.mae_lstm_n == 1 and fb.mae_lstm == 1.0
    fb.update(11, 0, 11, now=7.0)                 # the 2.0 s forecast (12) vs 11 again
    assert fb.mae_lstm_n == 2 and fb.mae_lstm == 1.0
