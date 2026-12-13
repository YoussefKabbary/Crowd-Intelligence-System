"""The main loop: reads frames, shows results, handles keys, and writes the
reports at the end. main() is the command-line entry point.
"""

import os
import queue
import sys
import threading
import time
from collections import deque
from typing import Dict, Optional

import cv2
import numpy as np
import torch

from crowd_master.analytics.csv_log import CSVLogger
from crowd_master.analytics.drift import AdaptiveThreshold, DriftDetector, FeedbackLoop
from crowd_master.analytics.heatmap import CrowdHeatmap
from crowd_master.analytics.peaks import PeakTimeTracker
from crowd_master.analytics.recorder import EventRecorder
from crowd_master.analytics.thread import AnalyticsThread
from crowd_master.analytics.zones import ZoneTracker
from crowd_master.api import start_api
from crowd_master.audio import AudioPlayerThread, NullAudioPlayer
from crowd_master.config import (
    APP_VERSION,
    Config,
    is_live_source,
    resolve_video_source,
    source_label,
)
from crowd_master.detection.fusion import AdaptiveConfidence, DensityEstimator, DetectionFusion
from crowd_master.detection.heads import HeadDetector
from crowd_master.detection.results import DetectionResult
from crowd_master.detection.sliced import SlicedInference
from crowd_master.detection.worker import DetectionWorker
from crowd_master.detection.yolo import load_yolo, yolo_kw
from crowd_master.display import WIN_NAME, highgui_available, safe_wait_key
from crowd_master.gates import GateManager
from crowd_master.learning.anomaly import DeepAnomalyDetector
from crowd_master.learning.forecast import CrowdForecaster
from crowd_master.learning.networks import CrowdCNN
from crowd_master.learning.online import NullOnlineLearner, OnlineLearner, ReplayBuffer
from crowd_master.learning.retrain import AutoRetrainer
from crowd_master.report import generate_pdf_report
from crowd_master.runtime import logger
from crowd_master.ui.controls import draw_controls_overlay
from crowd_master.ui.draw import draw_boxes, draw_heads, draw_zones, save_snapshot
from crowd_master.ui.hud import draw_dashboard
from crowd_master.ui.launcher import VideoLauncher
from crowd_master.ui.loading import LoadingScreen
from crowd_master.ui.view import PanZoomView
from crowd_master.util import fmt_metric
from crowd_master.video import VideoPlayerThread


def run(cfg: Config):
    load_steps = [
        "Loading CNN model...",
        f"Loading Body Detector ({cfg.BODY_MODEL})...",
        f"Loading Head Detector ({cfg.HEAD_MODEL})...",
        "Warming up networks...",
        "Loading Replay Buffer...",
        "Starting Online Learner...",
        "Initializing Gate Manager...",
        "Initializing Analytics...",
        "Opening video stream...",
        "Starting Video Player thread...",
        "Starting Detection Worker...",
        "Starting Analytics thread...",
        "Starting REST API...",
        "System ready!",
    ]
    loader = LoadingScreen(f"Crowd Master v{APP_VERSION}  |  Enterprise Edition", load_steps)

    loader.step("Loading CNN model...")
    cnn_model = CrowdCNN().to(cfg.DEVICE)
    if os.path.exists(cfg.MODEL_SAVE):
        try:
            state = torch.load(cfg.MODEL_SAVE, map_location=cfg.DEVICE,
                               weights_only=True)
            cnn_model.load_state_dict(state)
            logger.info(f"CNN loaded: {cfg.MODEL_SAVE}")
        except Exception as e:
            logger.warning(f"CNN load failed ({e}) — starting fresh.")
    cnn_model.eval()

    loader.step(f"Loading Body Detector ({cfg.BODY_MODEL})...")
    body_yolo = load_yolo(cfg.BODY_MODEL, cfg.DEVICE)
    if cfg.USE_FP16:
        logger.info("Body YOLO: FP16 (quantize=16 on every call)")

    loader.step(f"Loading Head Detector ({cfg.HEAD_MODEL})...")
    head_det = HeadDetector(cfg.HEAD_MODEL, cfg.DEVICE,
                            cfg.HEAD_CONF_BASE, cfg.HEAD_IOU,
                            cfg.HEAD_PERSIST_FRAMES,
                            predict_kw=yolo_kw(cfg))
    # Which backend each model really runs on, for the session report.
    cfg.BODY_BACKEND = getattr(body_yolo, "backend_name", "")
    cfg.HEAD_BACKEND = getattr(head_det.model, "backend_name", "")

    fusion      = DetectionFusion(cfg.FUSION_DIST)
    slicer      = SlicedInference(cfg.SLICE_ROWS, cfg.SLICE_COLS, cfg.SLICE_OVERLAP)
    density_est = DensityEstimator(cfg.CROWD_THRESHOLD)
    adapt_conf  = AdaptiveConfidence(cfg.BODY_CONF_BASE)

    loader.step("Loading Replay Buffer...")
    online_on = bool(getattr(cfg, "ENABLE_ONLINE_LEARNING", False))
    # Skip loading the (potentially ~0.5 GB) replay buffer when nothing will train.
    buffer  = ReplayBuffer(cfg.BUFFER_SIZE,
                           cfg.BUFFER_SAVE if online_on else "")

    loader.step("Starting Online Learner...")
    # One lock shared by the learner and the retrainer — they mutate the same
    # weights and used to hold two independent locks.
    model_lock = threading.Lock()
    if online_on:
        learner = OnlineLearner(cnn_model, buffer, cfg, model_lock)
        logger.info("Online learning: ENABLED (costs roughly 40-60%% of frame rate)")
    else:
        learner = NullOnlineLearner()
        logger.info("Online learning: disabled "
                    "(set CROWD_MASTER_ONLINE_LEARNING=1 to enable)")

    loader.step("Initializing Gate Manager...")
    gate_mgr = GateManager(cfg)

    loader.step("Initializing Analytics...")
    drift_det   = DriftDetector(cfg.DRIFT_WINDOW, cfg.DRIFT_THRESHOLD, cfg.DRIFT_LOG)
    forecaster  = CrowdForecaster(cfg.FORECAST_STEPS, cfg.DEVICE)
    anomaly_det = DeepAnomalyDetector(cfg.SPEED_THRESH, cfg.DENSITY_JUMP_THRESH)
    adapt_thr   = AdaptiveThreshold(cfg.CROWD_THRESHOLD, cfg.CROWD_THRESHOLD + 10)
    feedback    = FeedbackLoop()
    zone_track  = ZoneTracker(cfg.ZONES)
    csv_log     = CSVLogger(cfg.LOG_FILE, zone_track.names)
    peak_track  = PeakTimeTracker()
    retrainer   = AutoRetrainer(cnn_model, buffer, cfg, model_lock)
    if online_on:
        retrainer.start()   # pointless without a buffer being filled

    loader.step("Opening video stream...")
    video_source = resolve_video_source(cfg)
    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        logger.error(f"Cannot open source: {source_label(cfg)}")
        loader.done(); return

    fps     = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if is_live_source(cfg):
        cap.set(cv2.CAP_PROP_BUFFERSIZE, cfg.CAMERA_BUFFER_SIZE)
    logger.info(f"Source: {source_label(cfg)}  {frame_w}x{frame_h}  FPS:{fps:.1f}  Device:{cfg.DEVICE}")

    # ── Grab one real frame for the detection worker to warm up on ─────
    # The warm-up itself used to run here as well, on the main thread, and again
    # on the worker thread — about 13 s of startup for one job done twice. Only
    # the worker's copy matters (part of the setup cost is per-thread), so this
    # now just fetches the sample frame; the worker does the work while the rest
    # of the pipeline is still starting.
    _warm = None
    try:
        if not is_live_source(cfg):
            # Read the sample from a SEPARATE capture. Reading from `cap` and
            # seeking back is not reliable across container/codec combinations —
            # doing it truncated playback to roughly the first third of the clip.
            _probe = cv2.VideoCapture(video_source)
            _ok, _wf = _probe.read()
            _probe.release()
            if _ok and _wf is not None:
                _warm = _wf          # the worker sizes it the way it sizes live frames
        if _warm is None:
            _warm = np.random.randint(0, 255, (cfg.INFER_H, cfg.INFER_W, 3),
                                      dtype=np.uint8)
    except Exception as e:
        logger.warning(f"Warm-up frame unavailable: {e}")

    loader.step("Starting Video Player thread...")
    player = VideoPlayerThread(cap, fps, cfg)
    player.start()

    audio_player: NullAudioPlayer = NullAudioPlayer()
    if not is_live_source(cfg):
        _aud_thread = AudioPlayerThread(cfg.VIDEO_PATH, fps=fps)
        _aud_thread.start()
        def _swap_audio():
            nonlocal audio_player
            audio_player = _aud_thread
        threading.Timer(0.3, _swap_audio).start()
    else:
        logger.info("Audio disabled for live camera sources.")

    result = DetectionResult()
    result.crowd_thr = cfg.CROWD_THRESHOLD
    result.forecasts = {5:0, 30:0, 60:0, 300:0}
    result.anomalies = []

    recorder: Optional[EventRecorder] = None
    if cfg.EVENT_CLIPS:
        recorder = EventRecorder(cfg.EVENTS_DIR, fps, cfg)
        recorder.start()
        logger.info(f"Event clips: on ({cfg.EVENT_PRE_SEC:.0f}s before + "
                    f"{cfg.EVENT_POST_SEC:.0f}s after) -> {cfg.EVENTS_DIR}")

    loader.step("Starting Detection Worker...")
    det_worker = DetectionWorker(
        player.detect_queue, result,
        body_yolo, head_det, fusion, slicer,
        density_est, adapt_conf, gate_mgr, learner,
        cfg, frame_h,
        warmup_frame=_warm,
    )
    det_worker.start()

    loader.step("Starting Analytics thread...")
    analytics = AnalyticsThread(
        result, drift_det, forecaster, anomaly_det,
        adapt_thr, feedback, csv_log, peak_track,
        gate_mgr, cfg, fps,
        zone_track=zone_track, frame_size=(frame_w, frame_h),
    )
    analytics.start()

    loader.step("Starting REST API...")
    start_api(result, gate_mgr, cfg)

    loader.step("System ready!")
    loader.done()

    heatmap    = CrowdHeatmap(frame_w, frame_h, cfg.HEATMAP_DECAY, cfg.HEATMAP_RADIUS)
    pz         = PanZoomView(cfg)
    show_boxes    = True
    show_stats    = True
    show_zones    = False
    show_heads    = True
    show_heatmap  = False
    show_controls = bool(getattr(cfg, "SHOW_CONTROLS", True))
    # The controls panel is shown on start so a first-time user sees the keys,
    # then gets out of the way on its own. K pins it open (or closed) for good.
    controls_shown_at = time.monotonic()
    controls_pinned   = False
    fullscreen    = False
    enhance_mode  = False
    quit_flag     = False
    zone_counts: Dict[str, int] = {z: 0 for z in cfg.ZONES}
    last_frame    = None
    needs_redraw  = True   # force the first paint
    fps_hist      = deque(maxlen=30)
    last_draw_t   = time.perf_counter()

    display_enabled = (not getattr(cfg, "HEADLESS", False)) and highgui_available()
    max_frames      = int(getattr(cfg, "MAX_FRAMES", 0))
    if getattr(cfg, "HEADLESS", False):
        logger.info("Headless mode — no window; "
                    + (f"stopping after {max_frames} frames."
                       if max_frames else "stop with Ctrl+C."))
    if display_enabled:
        cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)
    elif not getattr(cfg, "HEADLESS", False):    # asked for a window, cannot open one
        logger.warning(
            "OpenCV HighGUI unavailable — running in headless mode (no video window). "
            "To get the video window: pip uninstall -y opencv-python-headless opencv-python && pip install opencv-python"
        )
        # Don't quit — keep processing and logging, just no display window

    while not quit_flag:
        got_new = False
        try:
            fid, raw = player.display_queue.get_nowait()
            last_frame    = raw
            got_new       = True
        except queue.Empty:
            raw = last_frame

        if raw is None:
            safe_wait_key(10)
            continue

        # ★ FIX: this loop used to redraw and re-imshow on every iteration, even
        # when the player had not produced a new frame — so at 24 fps of video it
        # was rebuilding and pushing the same image hundreds of times a second.
        # All of that is Python-level work on the main thread, and it starved the
        # detection thread through the GIL: measured 43 ms/frame headless versus
        # 98-219 ms with the window open. Redraw only when there is something new
        # to show, or when a keypress changed what is on screen.
        carried_key = None
        if not (got_new or needs_redraw):
            rk = safe_wait_key(4)
            if rk < 0:
                continue                 # nothing new, no input — stay idle
            carried_key = rk             # a key arrived: draw once and handle it
        needs_redraw = False

        snap = result.snapshot()

        if recorder is not None:
            if got_new:
                recorder.offer(raw)
            # One clip per burst: the recorder enforces its own cooldown, so a
            # sustained anomaly does not produce a clip per frame.
            if snap.anomalies:
                recorder.trigger(snap.anomalies[0])

        # Zone occupancy is computed once by the analytics thread (which also
        # logs it) and read from the snapshot here, so the overlay and the CSV
        # can never disagree. It used to be recomputed in this loop and never
        # recorded anywhere.
        zone_counts = snap.zone_counts or {z: 0 for z in cfg.ZONES}

        display = raw.copy()

        # ★ Upscale FIRST, then draw everything at the enlarged size.
        # Overlays used to be painted at the video's own resolution and the
        # window then stretched the result to its size — on a 640x360 clip in a
        # 1920-wide window that is a 3x blow-up of every glyph and every box
        # outline, which is why the readout and the id labels looked so rough.
        # Drawing after the resize means text is rendered at the size it is
        # actually viewed at. Box, head, zone and gate coordinates are in video
        # space, so they are scaled by the same factor. ~2.7 ms for 640x360.
        # Heatmap and enhancement are per-pixel, so they run here at the video's
        # own resolution, before the upscale. Done after it, they processed four
        # times the pixels on a 640x360 clip and the display fell to ~10 fps
        # whenever either was switched on.
        all_centers = (list(snap.head_centers or []) + list(snap.orphan_heads or []))
        heatmap.update(all_centers)
        if show_heatmap:
            display = heatmap.render(display, alpha=0.55)
        if enhance_mode:
            display = PanZoomView._enhance_pass(
                display,
                strength=0.5 if pz.zoom <= 1.0 else min(1.2, 0.5 + (pz.zoom - 1.0) * 0.25))

        vs = 1.0
        if cfg.HUD_MIN_WIDTH and display.shape[1] < cfg.HUD_MIN_WIDTH:
            vs = cfg.HUD_MIN_WIDTH / display.shape[1]
            display = cv2.resize(
                display,
                (cfg.HUD_MIN_WIDTH, int(round(display.shape[0] * vs))),
                interpolation=cv2.INTER_LINEAR)

        if show_boxes and snap.body_boxes is not None and len(snap.body_boxes) > 0:
            draw_boxes(display, np.asarray(snap.body_boxes) * vs,
                       snap.body_ids, snap.body_confs,
                       snap.crowd_thr, cfg)

        if show_heads:
            draw_heads(display,
                       [(int(x * vs), int(y * vs)) for (x, y) in snap.head_centers or []],
                       [(int(x * vs), int(y * vs)) for (x, y) in snap.orphan_heads or []],
                       cfg)

        if show_zones:
            draw_zones(display, cfg.ZONES, zone_counts,
                       display.shape[1], display.shape[0])

        # Gates live in video coordinates, so they are drawn BEFORE the pan/zoom
        # transform and travel with the footage.
        gate_mgr.draw_preview(display, scale=vs)

        display = pz.apply(display, enhance=False)  # enhancement already applied above

        # ★ FIX: the dashboard used to be drawn before pz.apply(), so zooming in
        # magnified and cropped the stats panel along with the video. The HUD is
        # screen furniture — it belongs on top of the transformed frame, at a
        # fixed size. The duplicate second gate_mgr.draw_preview() that used to
        # sit here (re-drawing gates at untransformed coordinates over the zoomed
        # image) is gone.
        draw_dashboard(display, snap, gate_mgr, show_stats,
                       retrainer.status, pz, player.speed,
                       player.paused, det_worker.use_tta,
                       cfg.USE_SLICED, enhance_mode)

        now_t = time.perf_counter()
        fps_hist.append(1.0 / (now_t - last_draw_t + 1e-9))
        last_draw_t = now_t
        result.update(display_fps=float(np.mean(fps_hist)))

        _gsel = (f"[G{gate_mgr.gates[gate_mgr.selected_idx].gate_id} sel | R=rev ESC=desel]  "
                 if 0 <= gate_mgr.selected_idx < len(gate_mgr.gates) else "")
        if display_enabled:
            cv2.setWindowTitle(
                WIN_NAME,
                f"Crowd Master v{APP_VERSION}  |  {frame_w}x{frame_h}  |  "
                f"People:{snap.final_count}  Accurate:{getattr(snap,'accurate_count',snap.final_count)}  "
                f"Gates In:{gate_mgr.total_entry} Out:{gate_mgr.total_exit}  |  "
                f"Spd:{player.speed:.1f}x  Zm:{pz.zoom:.1f}x  |  "
                f"{_gsel}"
                f"{'[PAUSED] ' if player.paused else ''}"
                f"Infer:{snap.inference_ms:.0f}ms"
            )
            _auto_hidden = (not controls_pinned
                            and cfg.CONTROLS_AUTOHIDE_SEC > 0
                            and time.monotonic() - controls_shown_at
                                > cfg.CONTROLS_AUTOHIDE_SEC)
            if show_controls and not _auto_hidden:
                draw_controls_overlay(display, cfg, player, gate_mgr, show_boxes, show_heads,
                                      show_zones, show_heatmap, show_stats, enhance_mode, det_worker)
            cv2.imshow(WIN_NAME, display)

        if max_frames and player.frames_served >= max_frames:
            logger.info(f"Reached CROWD_MASTER_MAX_FRAMES={max_frames} — stopping.")
            quit_flag = True
            continue

        if player.ended.is_set() and player.display_queue.empty():
            logger.info("End of source reached — stopping.")
            quit_flag = True
            continue

        raw_key = carried_key if carried_key is not None else safe_wait_key(1)
        key = (raw_key & 0xFF) if raw_key >= 0 else 255
        if raw_key >= 0:
            needs_redraw = True          # reflect whatever the key changed

        if key == ord("q"):
            quit_flag = True

        elif display_enabled and cv2.getWindowProperty(WIN_NAME, cv2.WND_PROP_VISIBLE) < 1:
            quit_flag = True

        elif key == ord("k"):
            # If the panel faded out on its own, K brings it back rather than
            # toggling an already-hidden panel off again.
            _hidden_now = (not controls_pinned
                           and cfg.CONTROLS_AUTOHIDE_SEC > 0
                           and time.monotonic() - controls_shown_at
                               > cfg.CONTROLS_AUTOHIDE_SEC)
            show_controls   = True if _hidden_now else (not show_controls)
            controls_pinned = True          # user asked: stop auto-hiding

        elif key == ord("p"):
            player.paused = not player.paused
            try:
                if player.paused:
                    audio_player.pause()
                else:
                    cur_sec = player.frame_id / max(fps, 1)
                    audio_player.seek(cur_sec, resume=True)
            except Exception:
                pass

        elif key == ord("g"):
            # ★ FIX: mouse coordinates arrive in the coordinate space of the
            # image handed to imshow, which is now the HUD upscale (vs) on top
            # of any pan/zoom. Passing only pz.zoom placed every drawn gate at
            # vs times its true position — on a 640-wide clip upscaled to 1280
            # that put gates at x>1000 in a frame 640 px wide, so they could
            # never be crossed.
            gate_mgr.toggle_draw_mode(WIN_NAME, vs * pz.zoom)

        elif key == 9:  # TAB
            gate_mgr.select_next()

        elif key == 27:  # ESC
            gate_mgr.selected_idx = -1

        elif key == ord("r"):
            # R reverses the selected gate; with nothing selected it resets the
            # view. (These were two separate branches guarded by conditions that
            # both had to be re-evaluated — the second was unreachable whenever a
            # gate happened to be selected.)
            if gate_mgr.selected_idx >= 0 and len(gate_mgr.gates) > 0:
                gate_mgr.reverse_selected()
            else:
                pz.reset()
                player.speed = cfg.DEFAULT_SPEED
                if fullscreen:
                    fullscreen = False
                    cv2.setWindowProperty(WIN_NAME, cv2.WND_PROP_FULLSCREEN,
                                          cv2.WINDOW_NORMAL)

        elif key == ord("x"):
            if gate_mgr.selected_idx >= 0 and len(gate_mgr.gates) > 0:
                gate_mgr.delete_selected()
            else:
                gate_mgr.clear_all()

        elif key in (ord("+"), ord("=")):
            player.speed = min(cfg.MAX_SPEED, round(player.speed + cfg.SPEED_STEP, 2))

        elif key in (ord("-"), ord("_")):
            player.speed = max(cfg.MIN_SPEED, round(player.speed - cfg.SPEED_STEP, 2))

        elif key == ord("v"):
            try:
                v = getattr(audio_player, "_vol", 1.0)
                audio_player.set_volume(min(1.0, v + 0.1))
            except Exception:
                pass

        # ★ FIX: C was documented as volume-down but bound to snapshot, so there
        # was no way to lower the volume at all. C now lowers volume as
        # documented; snapshots moved to S (and WASD panning uses arrow keys).
        elif key == ord("c"):
            try:
                v = getattr(audio_player, "_vol", 1.0)
                audio_player.set_volume(max(0.0, v - 0.1))
            except Exception:
                pass

        elif key == ord("s"):
            save_snapshot(display, cfg)

        elif key == ord("]"):
            pz.zoom_in()

        elif key == ord("["):
            pz.zoom_out()

        elif key == ord("w") or key == 82 or raw_key in (2490368, 65362):
            pz.pan(0, -cfg.PAN_STEP)
        # S now saves a snapshot (see above), so pan-down is the down arrow.
        elif key == 84 or raw_key in (2621440, 65364):
            pz.pan(0,  cfg.PAN_STEP)
        elif key == ord("a") or key == 81 or raw_key in (2424832, 65361):
            pz.pan(-cfg.PAN_STEP, 0)
        elif key == ord("d") or key == 83 or raw_key in (2555904, 65363):
            pz.pan( cfg.PAN_STEP, 0)

        elif key == ord("."):
            player.seek_seconds(+5.0)
            try: audio_player.seek(player.frame_id / max(fps, 1) + 5.0)
            except Exception: pass

        elif key == ord(","):
            player.seek_seconds(-5.0)
            try: audio_player.seek(max(0.0, player.frame_id / max(fps, 1) - 5.0))
            except Exception: pass

        elif key == ord("f"):
            fullscreen = not fullscreen
            cv2.setWindowProperty(
                WIN_NAME, cv2.WND_PROP_FULLSCREEN,
                cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)

        elif key == ord("t"):
            det_worker.use_tta = not det_worker.use_tta

        elif key == ord("o"):
            # O = toggle detection ON/OFF (tracking continues)
            det_worker.detection_enabled = not det_worker.detection_enabled
            logger.info(
                f"Detection: {'ON' if det_worker.detection_enabled else 'OFF (tracking only)'}")

        elif key == 18:  # Ctrl+R
            retrainer.trigger()

        elif key == ord("i"):
            enhance_mode = not enhance_mode

        elif key == ord("n"):
            show_stats = not show_stats

        elif key == ord("b"):
            show_boxes = not show_boxes

        elif key == ord("h"):
            show_heads = not show_heads

        elif key == ord("z"):
            show_zones = not show_zones

        elif key == ord("m"):
            show_heatmap = not show_heatmap

        elif key == ord("e"):
            try:
                cnn_model.eval()
                dummy = torch.randn(1, 3, 224, 224).to(cfg.DEVICE)
                torch.onnx.export(cnn_model, dummy, cfg.ONNX_PATH,
                                  input_names=["image"],
                                  output_names=["count"],
                                  opset_version=12)
                logger.info(f"ONNX: {cfg.ONNX_PATH}")
            except Exception as ex:
                logger.error(f"ONNX failed: {ex}")

    # ── Cleanup ──────────────────────────────────────────────
    logger.info("Shutting down...")
    gate_mgr.save()
    player.stop()
    try:
        audio_player.stop()
    except Exception:
        pass
    det_worker.stop()
    analytics.stop()
    retrainer.stop()
    learner.stop()
    if recorder is not None:
        recorder.stop()
    drift_det.close()
    csv_log.close()
    # ★ FIX: the model and buffer used to be written out unconditionally on every
    # exit, overwriting a good checkpoint with whatever half-trained state the
    # session happened to end in — even on a run that trained nothing at all.
    if online_on:
        buffer.save()
        torch.save(cnn_model.state_dict(), cfg.model_save_path())
        logger.info(f"CNN checkpoint saved: {cfg.model_save_path()}")
    cap.release()
    if highgui_available():
        cv2.destroyAllWindows()

    # Whole session, not the last 60 passes, and not the clip's frame number,
    # which restarts every time a looping file starts over.
    n_passes, session_ms = det_worker.session_infer_stats()
    session_stats = {
        "frames":       n_passes,
        "updates":      learner.updates,
        "drifts":       drift_det.drift_events,
        # The CNN regressor only runs with online learning on; without it its
        # "error" is just the mean count, which reads like a real error rate.
        "mae_cnn":      feedback.mae_cnn if cfg.ENABLE_ONLINE_LEARNING else None,
        # None until a forecast is 5 s old: "off", not a perfect-looking 0.00.
        "mae_lstm":     feedback.mae_lstm if feedback.mae_lstm_n else None,
        "avg_infer_ms": session_ms,
        "display_fps":  analytics.avg_display_fps(),
        "event_clips":  recorder.saved if recorder is not None else 0,
    }

    peak_track.build_report(cfg.CROWD_THRESHOLD, cfg.REPORT_FILE,
                            session_stats, cfg, gate_mgr, zone_track)
    generate_pdf_report(peak_track, cfg, session_stats, gate_mgr)

    print("\n" + "="*58)
    print(f"       CROWD MASTER v{APP_VERSION}  —  SESSION SUMMARY")
    print("="*58)
    for k, v in session_stats.items():
        val = v if isinstance(v, int) else fmt_metric(v)
        print(f"  {k:<24}: {val}")
    print(f"  {'Gates':<24}: {len(gate_mgr.gates)} gate(s)")
    print(f"  {'Total Entry':<24}: {gate_mgr.total_entry}")
    print(f"  {'Total Exit':<24}: {gate_mgr.total_exit}")
    net = gate_mgr.total_entry - gate_mgr.total_exit
    print(f"  {'Net inside':<24}: {net:+d}")
    print(f"  {'Report':<24}: {cfg.REPORT_FILE}")
    print(f"  {'PDF':<24}: {cfg.PDF_REPORT}")
    print("="*58 + "\n")


# ══════════════════════════════════════════════════════════════
def main():
    """Pick a source (unless one is preset), check it, and start the analysis."""
    cfg = Config()

    # ── Tkinter video selector ─────────────────────────────────
    # Always show GUI launcher unless video is given via env var
    # and it already exists on disk.
    env_video = os.getenv("CROWD_MASTER_VIDEO", "")
    skip_gui  = bool(env_video and os.path.exists(env_video)) \
                or cfg.HEADLESS or is_live_source(cfg)

    if not skip_gui:
        launcher = VideoLauncher(cfg)
        chosen   = launcher.run()
        if not chosen:
            logger.info("No video selected — exiting.")
            sys.exit(0)
        logger.info(f"Source selected: {chosen}")

    # ── Startup validation ─────────────────────────────────────
    logger.info("=" * 70)
    logger.info("CROWD MASTER v%s", APP_VERSION)
    logger.info("=" * 70)
    logger.info(f"Device   : {cfg.DEVICE.upper()}")
    logger.info(f"FP16     : {'ON' if cfg.USE_FP16 else 'OFF'}")
    if cfg.DEVICE == "cuda":
        try:
            logger.info(f"GPU      : {torch.cuda.get_device_name(0)}")
        except Exception:
            logger.info("GPU      : CUDA available")
    logger.info(f"Source   : {source_label(cfg)}")
    logger.info(f"Data dir : {cfg._data_dir}")
    if not is_live_source(cfg) and not os.path.exists(cfg.VIDEO_PATH):
        logger.error("Video file not found: " + cfg.VIDEO_PATH)
        sys.exit(1)

    logger.info("=" * 70)
    logger.info("✅ All checks passed — Starting system...")
    logger.info("=" * 70)

    run(cfg)
