"""The detection thread: tracking, pose, tiling, fusion, gates and density for
each frame, off the display thread.
"""

import math
import queue
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Tuple, Optional

import cv2
import numpy as np
import torch
import torchvision

from crowd_master.config import Config
from crowd_master.detection.fusion import AdaptiveConfidence, DensityEstimator, DetectionFusion
from crowd_master.detection.heads import HeadDetector
from crowd_master.detection.results import DetectionResult
from crowd_master.detection.sliced import SlicedInference
from crowd_master.detection.tracker import CenterTracker
from crowd_master.detection.yolo import infer_size, load_yolo, yolo_kw
from crowd_master.gates import GateManager
from crowd_master.learning.online import OnlineLearner
from crowd_master.runtime import logger


# ══════════════════════════════════════════════════════════════
#  DETECTION WORKER
#  ★ BUG FIX: cnn_c is now computed BEFORE accurate_count
#    (was previously computed AFTER, causing NameError on frame 1
#     which silently crashed the thread → all stats stayed at 0,
#     B/H/M keys appeared dead because nothing was detected)
# ══════════════════════════════════════════════════════════════
class DetectionWorker(threading.Thread):
    def __init__(self, detect_queue, result: DetectionResult,
                 body_yolo, head_det: HeadDetector,
                 fusion: DetectionFusion,
                 slicer: SlicedInference,
                 density_est: DensityEstimator,
                 adapt_conf: AdaptiveConfidence,
                 gate_mgr: GateManager,
                 learner: OnlineLearner,
                 cfg: Config, frame_h: int,
                 warmup_frame: Optional[np.ndarray] = None,
                 aux_yolo=None):
        super().__init__(name="DetectionWorker", daemon=True)
        self.warmup_frame = warmup_frame
        # ★ Separate model instance for the slicing / TTA passes.
        # Ultralytics keeps ONE predictor (and its tracker state) per YOLO
        # object. Calling model(...) for a slice tile between model.track()
        # calls re-initialises that predictor and disturbs track persistence,
        # which showed up as dropped gate crossings whenever slicing engaged.
        # The auxiliary passes never touch the tracked model.
        # Built on first use, not at startup: loading a second full network cost
        # ~1.5 s of launch time for a path that only engages once the scene is
        # dense (body_count >= DENSE_FALLBACK_THR) or TTA is switched on.
        self._aux_yolo = aux_yolo
        self._aux_failed = False
        self.detect_queue = detect_queue
        self.result       = result
        self.body_yolo    = body_yolo
        self.head_det     = head_det
        self.fusion       = fusion
        self.slicer       = slicer
        self.density_est  = density_est
        self.adapt_conf   = adapt_conf
        self.gate_mgr     = gate_mgr
        self.learner      = learner
        self.cfg          = cfg
        self.frame_h      = frame_h
        self._stop        = threading.Event()
        self._head_cache  = ([], 0)
        self._head_tick   = 0
        self._last_online = time.time()
        self._smooth      = deque(maxlen=5)
        # tracked-only body counts, drives AdaptiveConfidence
        self._prev_body   = deque(maxlen=5)
        self.use_tta      = cfg.USE_TTA
        self._infer_times = deque(maxlen=60)
        # Whole-session totals for the report. _infer_times keeps only the last
        # 60 passes (it drives live decisions), so its mean is not a session figure.
        self._infer_total_ms = 0.0
        self._infer_passes   = 0
        self._box_ema: Dict[int, np.ndarray] = {}
        self._BOX_ALPHA = 0.88   # ★ FIX: was 0.60 → faster box following
        # Detection toggle (O key)
        self.detection_enabled = True
        # Center tracker for smooth, center-based tracking
        self.center_tracker = CenterTracker(
            alpha=cfg.TRACK_EMA_ALPHA, max_age=30)
        # Adaptive network size: judged on the time of frames where only the
        # plain tracked pass ran (slicing / TTA would drag the figure down and
        # shrink the image exactly when the scene is dense — CM-26).
        self._imgsz = int(cfg.IMGSZ)
        self._plain_ms = deque(maxlen=8)
        self._last_had_extras = False
        self._cur_w, self._cur_h = cfg.INFER_W, cfg.INFER_H
        # The pose (head) model runs on its own thread while the body model
        # tracks on this one: the two networks are independent, and their
        # CPU-side pre/post-processing overlaps the other's GPU work. Measured
        # with tools/profile_worker.py-style runs, 300 frames, RTX 3050:
        # glasgow 47.6-50.8 -> 41.7-43.0 ms, p95 59-70 -> 46-48 ms; same boxes.
        # One worker only: the head tracker's state is not thread-safe, and
        # every call is awaited before the next frame starts.
        self._head_pool = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="HeadDetector")

    def run(self):
        """Drive the detection loop, and never die quietly.

        ★ FIX: an exception in this thread used to end it. The application
        carried on (window, HUD, CSV, API) showing the last result or zeros,
        because a dead detector and an empty scene look the same from the
        outside. A CUDA out-of-memory on a laptop GPU is enough to cause it.
        Now a failure is logged, the GPU cache is dropped, the network input
        shrinks if memory ran out, and the loop carries on with the next frame.
        If failures persist, the HUD and the API say DETECTION STOPPED rather
        than implying an empty room.
        """
        self._warm_up()
        try:
            self._loop()
        finally:
            self._head_pool.shutdown(wait=False)

    def _imgsz_floor(self) -> int:
        """Smallest network input the adaptive size may use: IMGSZ_MIN, or the
        configured size itself when that is already smaller."""
        return min(int(self.cfg.IMGSZ_MIN), int(self.cfg.IMGSZ))

    def _loop(self):
        consecutive = 0
        while not self._stop.is_set():
            try:
                frame_id, frame = self.detect_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                self._process(frame_id, frame)
                if consecutive:
                    logger.info("Detection recovered after %d failed frame(s).",
                                consecutive)
                    consecutive = 0
                    self.result.update(detection_error="")
            except Exception as e:
                consecutive += 1
                msg = str(e).splitlines()[0] if str(e).strip() else repr(e)
                logger.error("Detection failed on frame %s (%d in a row): %s",
                             frame_id, consecutive, msg)
                if "out of memory" in msg.lower():
                    # Shrink the network input as well as clearing the cache:
                    # on a 4 GB laptop GPU, coming back at the same size usually
                    # just fails again.
                    try:
                        torch.cuda.empty_cache()
                    except Exception:
                        pass
                    self._imgsz = max(self._imgsz_floor(), self._imgsz - 128)
                    self._plain_ms.clear()
                    logger.warning(
                        "GPU out of memory: cleared the cache and dropped the "
                        "network input to %d px. Close other GPU applications, "
                        "or set CROWD_MASTER_DEVICE=cpu.", self._imgsz)
                if consecutive >= 10:
                    self.result.update(
                        detection_error=f"DETECTION STOPPED: {msg[:60]}")
                    if consecutive == 10:
                        logger.error(
                            "Detection has failed 10 frames running. Counts from "
                            "here are the absence of detection, not an empty scene.")
                    time.sleep(0.5)

    def _adapt_imgsz(self) -> None:
        """Step the network input size toward what keeps up with TARGET_FPS.

        Down 32 px when plain frames run under 80 % of the target rate, up 64 px
        when there is 10 % headroom (quick to recover, slow to degrade). The
        window restarts after each change so the new size is judged on its own
        frames rather than on the ones that triggered the change.
        """
        target = self.cfg.TARGET_FPS
        if target <= 0 or len(self._plain_ms) < self._plain_ms.maxlen:
            return
        rate = 1000.0 / max(float(np.mean(self._plain_ms)), 1e-3)
        new = self._imgsz
        if rate < target * 0.8:
            new = max(self._imgsz_floor(), self._imgsz - 32)
        elif rate > target * 1.1:
            new = min(int(self.cfg.IMGSZ), self._imgsz + 64)
        if new != self._imgsz:
            logger.debug("Network input %d -> %d px (%.1f fps plain)",
                         self._imgsz, new, rate)
            self._imgsz = new
            self._plain_ms.clear()

    def _process(self, frame_id, frame) -> None:
        """Run the whole detection pipeline on one frame and publish it."""
        t0 = time.perf_counter()
        orig_h, orig_w = frame.shape[:2]

        # ── Adaptive network size ────────────────────────
        # ★ FIX (CM-26, then again here): see Config.TARGET_FPS. The frame
        # keeps one size, so ByteTrack's coordinates never change scale
        # between frames; only the network input size adapts.
        self._adapt_imgsz()
        kw = yolo_kw(self.cfg, self._imgsz)

        self._cur_w, self._cur_h = infer_size(orig_w, orig_h, self.cfg.INFER_W)
        small  = cv2.resize(frame, (self._cur_w, self._cur_h))
        gray   = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        sx     = orig_w / self._cur_w
        sy     = orig_h / self._cur_h

        # ── Skip detection if toggled off (O key) ────────
        if not self.detection_enabled:
            # Still update center tracker with no new data
            self.center_tracker.update(np.zeros((0,4)), None)
            time.sleep(0.02)
            return

        # ★ Drive adaptive confidence from the TRACKED body count, not the
        # fused total. Feeding it the fused count coupled the extra
        # recall passes back into the primary detector: slicing inflated the
        # count, which lowered the confidence threshold, which changed what
        # the tracked pass found on the next frame. That made gate results
        # depend on whether slicing happened to be engaged.
        prev_count = self._prev_body[-1] if self._prev_body else 0
        conf = self.adapt_conf.update(prev_count, orig_w * orig_h)

        # ── BODY DETECTION ───────────────────────────────
        # ★ FIX: the tracked pass ALWAYS runs and is always the source of
        # track IDs. Slicing and TTA used to *replace* it, which returned
        # body_ids=None and silently destroyed gate counting, box EMA and the
        # centre tracker. They are now extra recall layered on top: their
        # boxes are merged in, and any box that does not correspond to a
        # tracked person is carried as an untracked extra (id -1).
        # The head (pose) pass starts first, on its own thread, and is
        # collected below, after the body pass and any extra recall passes.
        head_job = self._head_pool.submit(
            self.head_det.detect, small, False, self._imgsz)
        res = self.body_yolo.track(
            small, classes=[0], persist=True, verbose=False,
            tracker=self.cfg.TRACKER,
            conf=conf, iou=self.cfg.BODY_IOU, **kw)
        bi = np.zeros((0, 4), dtype=np.float32); bc = None; body_ids = None
        if res[0].boxes is not None and len(res[0].boxes) > 0:
            bi = res[0].boxes.xyxy.cpu().numpy()
            bc = res[0].boxes.conf.cpu().numpy()
            if res[0].boxes.id is not None:
                body_ids = res[0].boxes.id.cpu().numpy().astype(int)

        body_count = len(bi)
        self._prev_body.append(body_count)   # before extras are merged in

        # ── EXTRA RECALL PASSES (slicing / TTA) ──────────
        # Slicing is expensive (83-131 ms for a 2x2), so it only engages once
        # the scene is actually dense enough to need it.
        extra_boxes: List[np.ndarray] = []
        extra_confs: List[np.ndarray] = []

        want_slice = (self.cfg.USE_SLICED
                      and body_count >= self.cfg.DENSE_FALLBACK_THR)
        if want_slice:
            sb, sc_ = self.slicer.detect(
                self.aux_yolo, small,
                conf, self.cfg.BODY_IOU, self.cfg.DEVICE,
                half=self.cfg.USE_FP16)
            if len(sb):
                extra_boxes.append(sb)
                extra_confs.append(sc_ if sc_ is not None
                                   else np.full(len(sb), conf, np.float32))

        if self.use_tta:
            fr2 = cv2.flip(small, 1)
            r2  = self.aux_yolo(fr2, classes=[0], conf=conf,
                                iou=self.cfg.BODY_IOU, verbose=False,
                                **kw)
            if r2[0].boxes is not None and len(r2[0].boxes) > 0:
                src = r2[0].boxes.xyxy.cpu().numpy()
                # ★ FIX: the old un-mirror overwrote fb[:,0] and then read it
                # back to compute fb[:,2], producing boxes with x1 > x2. It
                # also used the fixed cfg.INFER_W instead of the adaptive
                # width, so coordinates drifted whenever the resolution
                # scaled down. Both sides are now derived from the original.
                fb = src.copy()
                fb[:, 0] = self._cur_w - src[:, 2]
                fb[:, 2] = self._cur_w - src[:, 0]
                extra_boxes.append(fb)
                extra_confs.append(r2[0].boxes.conf.cpu().numpy())

        self._last_had_extras = bool(extra_boxes)
        if extra_boxes:
            eb = np.vstack(extra_boxes).astype(np.float32)
            ec = np.concatenate(extra_confs).astype(np.float32)
            # Keep only extras that do not already correspond to a tracked box.
            if body_count > 0:
                novel = ~self._overlaps_any(eb, bi, self.cfg.BODY_IOU)
                eb, ec = eb[novel], ec[novel]
            if len(eb):
                keep = SlicedInference._nms(eb, ec, self.cfg.BODY_IOU)
                eb, ec = eb[keep], ec[keep]
            if len(eb):
                bi = np.vstack([bi, eb]).astype(np.float32)
                bc = np.concatenate(
                    [bc if bc is not None else np.zeros(0, np.float32), ec])
                if body_ids is not None:
                    # untracked extras get id -1 so downstream code can tell
                    # them apart and never feeds them to the gate counter
                    body_ids = np.concatenate(
                        [body_ids, np.full(len(eb), -1, dtype=int)])
                body_count = len(bi)

        # ── Scale to original coords ──────────────────────
        bo = bi.copy()
        if len(bo) > 0:
            bo[:, 0] *= sx; bo[:, 2] *= sx
            bo[:, 1] *= sy; bo[:, 3] *= sy

        # (The old "re-run with tracker if gates exist" fallback is gone —
        #  the tracked pass above is now unconditional, so there is nothing
        #  left to recover from.)

        # ── BOX EMA SMOOTHING ─────────────────────────────
        if body_ids is not None and len(bo) > 0:
            smoothed_bo = bo.copy().astype(np.float32)
            alpha = self._BOX_ALPHA
            for i, tid in enumerate(body_ids):
                tid = int(tid)
                if tid < 0:
                    continue        # untracked extra — nothing to smooth against
                if tid in self._box_ema:
                    smoothed_bo[i] = (alpha * bo[i] +
                                      (1.0 - alpha) * self._box_ema[tid])
                self._box_ema[tid] = smoothed_bo[i]
            active_ids = {int(t) for t in body_ids.tolist() if int(t) >= 0}
            for k in list(self._box_ema.keys()):
                if k not in active_ids:
                    del self._box_ema[k]
            bo = smoothed_bo.astype(bo.dtype)

        # ── HEAD DETECTION — every frame (★ FIX: removed % 2 skip) ──
        # Started on the head thread before the body pass; collected here.
        self._head_tick += 1
        hc_i, hcnt = head_job.result()
        hc_o = [(int(x*sx), int(y*sy)) for (x, y) in hc_i]
        self._head_cache = (hc_o, hcnt)

        # ── GATE CROSSING ─────────────────────────────────
        # Update center tracker — this is the source of truth
        # for smooth, center-based positions (no box trailing).
        # Untracked extras (id -1) are excluded: they have no identity, so
        # they cannot be followed across a gate line.
        if body_ids is not None and len(bo) > 0:
            tracked = body_ids >= 0
            bo_t, ids_t = bo[tracked], body_ids[tracked]
        else:
            bo_t, ids_t = bo, body_ids
        smooth_centers = self.center_tracker.update(bo_t, ids_t)

        fused_map: Dict[int, Tuple[int,int]] = {}
        if ids_t is not None and len(bo_t) > 0:
            for _i, _tid in enumerate(ids_t):
                # Use smoothed center if available, else fall back to box center
                _tid_int = int(_tid)
                sc = smooth_centers.get(_tid_int)
                if sc:
                    fused_map[_tid_int] = sc
                else:
                    fused_map[_tid_int] = (
                        int((bo_t[_i][0]+bo_t[_i][2])/2),
                        int((bo_t[_i][1]+bo_t[_i][3])/2)
                    )

        # Update head offsets in center tracker for prediction
        if ids_t is not None and len(hc_o) > 0:
            for _i, _tid in enumerate(ids_t):
                sc = smooth_centers.get(int(_tid))
                if sc:
                    # Find nearest head to this body center
                    best_d = 60; best_h = None
                    for (hx, hy) in hc_o:
                        d = math.hypot(hx - sc[0], hy - sc[1])
                        if d < best_d:
                            best_d = d; best_h = (hx, hy)
                    if best_h:
                        self.center_tracker.update_head_offset(
                            int(_tid), best_h[0], best_h[1])
        self.gate_mgr.update_tracking(
            bo_t, ids_t,
            head_centers=list(hc_o),
            fused_centers=fused_map,
        )

        # ── FUSION ───────────────────────────────────────
        final, orphans, fconf = self.fusion.fuse(
            bo, bc, hc_o, hcnt, body_count)

        # ── DENSITY FALLBACK ─────────────────────────────
        dens = self.density_est.estimate(gray, final)

        # ── TEMPORAL SMOOTHING ────────────────────────────
        self._smooth.append(final)
        smoothed = int(round(np.mean(self._smooth)))

        # ══════════════════════════════════════════════════
        #  ★ FIX: CNN inference BEFORE accurate_count
        #    Previously cnn_c was defined AFTER the block
        #    that used it → NameError → thread crash → all 0
        # ══════════════════════════════════════════════════
        cnn_c = self.learner.inference(small)

        # ── ACCURATE COUNT — 4-signal fusion ─────────────
        # ★ FIX: density weight cut from 10-14% → 3% to stop
        #        inflated ACCURATE counts (e.g. 24 with only 7 bodies).
        if fconf >= 0.45:
            _wb, _wh, _wd, _wc = 0.55, 0.35, 0.03, 0.07
        elif fconf >= 0.30:
            _wb, _wh, _wd, _wc = 0.48, 0.44, 0.03, 0.05
        else:
            _wb, _wh, _wd, _wc = 0.40, 0.53, 0.03, 0.04
        acc_raw = (_wb * body_count + _wh * hcnt +
                   _wd * dens       + _wc * cnn_c)
        accurate = max(int(round(acc_raw)), max(body_count, hcnt))

        # ── ONLINE LEARNING ───────────────────────────────
        if time.time() - self._last_online >= self.cfg.ONLINE_EVERY_SEC:
            avg_c = float(np.mean(bc)) if bc is not None and len(bc) else fconf
            self.learner.push_frame(small, smoothed, avg_c)
            self._last_online = time.time()

        infer_ms = (time.perf_counter() - t0) * 1000
        self._infer_times.append(infer_ms)
        self._infer_total_ms += infer_ms
        self._infer_passes   += 1
        if not self._last_had_extras:
            self._plain_ms.append(infer_ms)

        self.result.update(
            frame_id       = frame_id,
            body_boxes     = bo,
            body_ids       = body_ids,
            body_confs     = bc,
            body_count     = body_count,
            head_centers   = hc_o,
            head_count     = hcnt,
            orphan_heads   = orphans,
            raw_fused      = final,
            final_count    = smoothed,
            accurate_count = accurate,
            density_est    = dens,
            avg_conf       = fconf,
            adaptive_conf  = conf,
            cnn_count      = cnn_c,
            online_loss    = self.learner.last_loss,
            online_updates = self.learner.updates,
            inference_ms   = infer_ms,
            # Real frame for the anomaly / drift detectors. Fixed 320x180 so
            # optical flow cost stays constant as the adaptive resolution
            # moves, and copied so analytics never reads a buffer we reuse.
            scene_gray     = cv2.resize(gray, (320, 180)).copy(),
        )

    @property
    def aux_yolo(self):
        """Second detector for slicing / TTA, loaded the first time it is needed."""
        if self._aux_yolo is not None:
            return self._aux_yolo
        if self._aux_failed:
            return self.body_yolo          # degraded but functional
        try:
            t0 = time.perf_counter()
            m = load_yolo(self.cfg.BODY_MODEL, self.cfg.DEVICE)
            self._aux_yolo = m
            logger.info("Auxiliary detector loaded in %.1fs (slicing/TTA engaged)",
                        time.perf_counter() - t0)
            return m
        except Exception as e:
            self._aux_failed = True
            logger.warning(f"Auxiliary detector unavailable ({e}) — "
                           "slicing/TTA will share the tracked model.")
            return self.body_yolo

    def _warm_up(self):
        """Pay the one-off CUDA/cuDNN setup cost before the first real frame.

        Warming up from the main thread only got the first live inference from
        10.4 s down to 4.1 s — some of the setup is per-thread, so the rest has
        to be paid on the threads that actually run detection: this one for the
        body model, the head thread for the pose model (both at once).
        """
        if self.warmup_frame is None:
            return
        try:
            t0 = time.perf_counter()
            fh, fw = self.warmup_frame.shape[:2]
            w = cv2.resize(self.warmup_frame, infer_size(fw, fh, self.cfg.INFER_W))
            head_job = self._head_pool.submit(
                self.head_det.detect, w, False, self._imgsz)
            # ★ FIX: was persist=False. ultralytics binds `persist` once, on
            # the FIRST track() call of a model, into an on_predict_start
            # callback that runs before every later call — the persist=True
            # passed per frame afterwards is ignored. Warming up with False
            # rebuilt the tracker on every live frame, so ids were handed
            # out 1..N afresh each frame and one id hopped between people.
            # Gate counts, box smoothing and the centre tracker key on them.
            self.body_yolo.track(
                w, classes=[0], persist=True, verbose=False,
                tracker=self.cfg.TRACKER,
                conf=self.cfg.BODY_CONF_BASE, iou=self.cfg.BODY_IOU,
                **yolo_kw(self.cfg, self._imgsz))
            head_job.result()
            self.head_det._tracks.clear()
            self.center_tracker = CenterTracker(
                alpha=self.cfg.TRACK_EMA_ALPHA, max_age=30)
            logger.info("DetectionWorker warm-up: %.1fs",
                        time.perf_counter() - t0)
        except Exception as e:
            logger.warning(f"DetectionWorker warm-up skipped: {e}")

    @staticmethod
    def _overlaps_any(cand: np.ndarray, ref: np.ndarray,
                      iou_thr: float = 0.45) -> np.ndarray:
        """Boolean mask: does each candidate box overlap any reference box?

        Used to keep only the genuinely new detections from the slicing/TTA
        passes, so an already-tracked person is never counted twice.
        """
        if len(cand) == 0:
            return np.zeros(0, dtype=bool)
        if len(ref) == 0:
            return np.zeros(len(cand), dtype=bool)
        c = torch.as_tensor(np.ascontiguousarray(cand), dtype=torch.float32)
        r = torch.as_tensor(np.ascontiguousarray(ref), dtype=torch.float32)
        iou = torchvision.ops.box_iou(c, r)
        return (iou.max(dim=1).values >= float(iou_thr)).cpu().numpy()

    def avg_infer_ms(self) -> float:
        return float(np.mean(self._infer_times)) if self._infer_times else 0.0

    def session_infer_stats(self) -> Tuple[int, float]:
        """(detection passes, mean ms per pass) over the whole session."""
        n = self._infer_passes
        return n, (self._infer_total_ms / n if n else 0.0)

    def stop(self):
        self._stop.set()
