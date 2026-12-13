"""Settings (Config) and the helpers that describe the video source.
"""

import os
from pathlib import Path

import cv2
import torch

from crowd_master.runtime import PROJECT_DIR


# ══════════════════════════════════════════════════════════════
#  CONFIG  — single source of truth for all settings
# ══════════════════════════════════════════════════════════════
class Config:
    # ── Paths - Cross-Platform with Environment Variables ──────
    # Set VIDEO_PATH environment variable or put test_video.mp4 in same folder
    _base_dir = PROJECT_DIR
    _data_dir = Path(os.getenv("CROWD_MASTER_DATA_DIR", _base_dir / "DATA"))
    
    # Create data directory if it doesn't exist
    _data_dir.mkdir(parents=True, exist_ok=True)
    
    # Default video path - can be overridden with CROWD_MASTER_VIDEO env var
    _default_video = _base_dir / "test_video.mp4"
    VIDEO_PATH  = str(Path(os.getenv("CROWD_MASTER_VIDEO", _default_video)))
    INPUT_MODE  = os.getenv("CROWD_MASTER_INPUT_MODE", "file")  # file | webcam | rtsp
    CAMERA_INDEX = int(os.getenv("CROWD_MASTER_CAMERA_INDEX", "0"))
    CAMERA_URL   = os.getenv("CROWD_MASTER_CAMERA_URL", "")
    CAMERA_BUFFER_SIZE = 1
    SHOW_CONTROLS = True

    # ── Event clips ────────────────────────────────────────────
    # Save a short video around each anomaly. Without this an alert is a line of
    # text with nothing to check it against.
    EVENT_CLIPS        = os.getenv("CROWD_MASTER_EVENT_CLIPS", "1") == "1"
    EVENT_PRE_SEC      = float(os.getenv("CROWD_MASTER_EVENT_PRE", "5"))
    EVENT_POST_SEC     = float(os.getenv("CROWD_MASTER_EVENT_POST", "5"))
    EVENT_COOLDOWN_SEC = float(os.getenv("CROWD_MASTER_EVENT_COOLDOWN", "30"))
    EVENT_CLIP_WIDTH   = int(os.getenv("CROWD_MASTER_EVENT_WIDTH", "960"))
    EVENT_BUFFER_MB    = int(os.getenv("CROWD_MASTER_EVENT_BUFFER_MB", "192"))
    # Overlays are drawn at this width minimum, so a small clip's HUD is not
    # stretched by the window. 0 disables the upscale.
    HUD_MIN_WIDTH = int(os.getenv("CROWD_MASTER_HUD_MIN_WIDTH", "1280"))
    # Seconds the controls panel stays up before fading out on its own.
    # Press K to pin it open (or closed). 0 disables auto-hide.
    CONTROLS_AUTOHIDE_SEC = float(os.getenv("CROWD_MASTER_CONTROLS_SEC", "12"))
    
    LOG_FILE    = str(_data_dir / "crowd_log.csv")
    REPORT_FILE = str(_data_dir / "crowd_report.txt")
    PDF_REPORT  = str(_data_dir / "crowd_report.pdf")
    MODEL_SAVE  = str(_data_dir / "best_crowd_model.pth")
    BUFFER_SAVE = str(_data_dir / "replay_buffer.pkl")
    DRIFT_LOG   = str(_data_dir / "drift_events.csv")
    ONNX_PATH   = str(_data_dir / "crowd_model.onnx")
    GATES_FILE  = str(_data_dir / "gates.json")
    EVENTS_DIR  = str(_data_dir / "events")

    # ── Models ─────────────────────────────────────────────────
    # yolov8s benchmarks FASTER than yolov8n on the RTX 3050 (18.6 vs 25.0 ms
    # @960x540 FP16) — the nano model is too small to saturate the GPU.
    BODY_MODEL  = os.getenv("CROWD_MASTER_BODY_MODEL", "yolov8s.pt")
    HEAD_MODEL  = os.getenv("CROWD_MASTER_HEAD_MODEL", "yolov8s-pose.pt")

    # ── Tracker ────────────────────────────────────────────────
    # Measured on this machine (yolov8s @960x540, 60 frames, 6 people):
    #   bytetrack  15.9 ms/frame, 8 distinct IDs
    #   botsort    33.5 ms/frame, 7 distinct IDs
    # botsort is marginally more stable but twice as slow, and its global motion
    # compensation throws on this OpenCV 5.0 build ("GMC failed, falling back to
    # identity") so its main advantage is not actually available. bytetrack it
    # is; set CROWD_MASTER_TRACKER=botsort.yaml to reconsider on a newer OpenCV.
    TRACKER     = os.getenv("CROWD_MASTER_TRACKER", "bytetrack.yaml")

    # ── Inference resolution ────────────────────────────────────
    INFER_W      = 960
    INFER_H      = 540
    DETECT_EVERY = 1         # ★ FIX: was 3 → faster detection per frame

    # ── Adaptive confidence ────────────────────────────────────
    BODY_CONF_BASE = 0.25
    BODY_IOU       = 0.45
    HEAD_CONF_BASE = 0.20
    HEAD_IOU       = 0.35
    CROWD_THRESHOLD = 15

    # ── Sliced inference ────────────────────────────────────────
    # ★ FIX: slicing used to REPLACE the tracked detection pass, which silently
    # destroyed all track IDs (and with them every gate count). It is now an
    # augmentation layered on top of tracking, and it only engages once the
    # scene is genuinely dense — a 2x2 slice costs 83-131 ms, so paying it on an
    # empty corridor is pure waste.
    USE_SLICED    = True
    SLICE_ROWS    = 2
    SLICE_COLS    = 2
    SLICE_OVERLAP = 0.20

    # ── Test-Time Augmentation ─────────────────────────────────
    # Off by default: a horizontal-flip pass costs a full extra inference for a
    # marginal recall gain. Toggle at runtime with the T key.
    USE_TTA = False

    # ── Detection fusion ───────────────────────────────────────
    FUSION_DIST         = 55
    HEAD_PERSIST_FRAMES = 5

    # ── Dense-scene fallback threshold ─────────────────────────
    DENSE_FALLBACK_THR  = 40

    # ── Gate / Door system ─────────────────────────────────────
    GATE_LINE_THICKNESS = 3
    GATE_CROSS_DIST     = 70  # ★ FIX: was 40 → wider zone catches more crossings
    GATE_COLORS         = [
        (0, 220, 255), (0, 255, 100), (255, 150, 0),
        (200, 0, 255), (0, 100, 255), (255, 50, 50),
    ]

    # ── Display ────────────────────────────────────────────────
    HEAD_DOT_RADIUS = 2
    HEAD_DOT_COLOR  = (0, 0, 220)
    HEAD_DOT_BORDER = (255, 255, 255)
    BOX_COLOR_LOW   = (0, 200,   0)
    BOX_COLOR_MED   = (0, 165, 255)
    BOX_COLOR_HIGH  = (0,   0, 255)

    # ── Playback ───────────────────────────────────────────────
    DEFAULT_SPEED = 1.0
    MIN_SPEED     = 0.1
    MAX_SPEED     = 8.0
    SPEED_STEP    = 0.25

    # ── Zoom ─────────────────────────────────────────────────
    DEFAULT_ZOOM = 1.0
    MIN_ZOOM     = 0.3
    MAX_ZOOM     = 10.0
    ZOOM_STEP    = 0.25
    PAN_STEP     = 60
    ZOOM_INTERP  = cv2.INTER_LANCZOS4

    # ── Online learning ────────────────────────────────────────
    # ★ DISABLED BY DEFAULT. Measured cost: 20.0 FPS -> 7.7-12.8 FPS, because the
    # training thread competes with detection for the same GPU (body.track alone
    # went 24 ms -> 81 ms under trainer load).
    # Measured benefit: zero. The CNN column is 0 in every row of every session
    # log, and its labels are YOLO's own output, so the best it can ever learn is
    # to imitate the detector it is supposed to be helping.
    # Set CROWD_MASTER_ONLINE_LEARNING=1 to re-enable.
    ENABLE_ONLINE_LEARNING = os.getenv("CROWD_MASTER_ONLINE_LEARNING", "0") == "1"
    ONLINE_LR           = 3e-5
    ONLINE_BATCH        = 32
    ONLINE_EVERY_SEC    = 2
    BUFFER_SIZE         = 1000
    MIN_BUFFER_TO_TRAIN = 16

    # ── Drift ──────────────────────────────────────────────────
    DRIFT_WINDOW    = 30
    DRIFT_THRESHOLD = 0.40

    # ── Forecasting (Transformer) ──────────────────────────────
    FORECAST_STEPS = [5, 30, 60, 300]

    # ── Zones ──────────────────────────────────────────────────
    # Fractions of frame width/height: (x1, y1, x2, y2).
    # ★ "prayer hall" and "Prayer Hall" used to sit here as separate entries
    # differing only by case — two different rectangles that read as one name in
    # any report. They are the rear strip and the front section, so they are
    # named for what they are. ZoneTracker warns if a case-only clash reappears.
    # Generic by default because the rectangles are meaningless until someone
    # sets them for their own camera — these are a starting shape, not a layout.
    # Name them after what is actually in view; the names appear in the CSV
    # columns and the session report, so they are what a reader sees later.
    #
    # For a prayer hall, for instance:
    #     "Entrance":    (0.17, 0.15, 0.30, 0.60)
    #     "Hall Front":  (0.32, 0.10, 0.90, 0.60)
    #     "Hall Rear":   (0.00, 0.70, 1.00, 1.00)
    #     "Side Aisle":  (0.00, 0.10, 0.10, 0.70)
    #     "Minbar":      (0.90, 0.10, 1.00, 0.70)
    ZONES = {
        "Entrance":    (0.17, 0.15, 0.30, 0.60),
        "Main Area":   (0.32, 0.10, 0.90, 0.60),
        "Far End":     (0.00, 0.70, 1.00, 1.00),
        "Left Aisle":  (0.00, 0.10, 0.10, 0.70),
        "Right Aisle": (0.90, 0.10, 1.00, 0.70),
    }

    # ── Anomaly ────────────────────────────────────────────────
    # Tunable per site: a busy doorway and a quiet prayer hall need different
    # sensitivities, and there was no way to adjust either without editing code.
    SPEED_THRESH        = float(os.getenv("CROWD_MASTER_SPEED_THRESH", "30"))
    DENSITY_JUMP_THRESH = int(os.getenv("CROWD_MASTER_DENSITY_JUMP", "8"))

    # ── Heatmap ────────────────────────────────────────────────
    HEATMAP_DECAY  = 0.96
    HEATMAP_RADIUS = 69

    # ── REST API ────────────────────────────────────────────────
    # ★ FIX: used to bind 0.0.0.0 with allow_origins=["*"] and no auth, exposing
    # live occupancy and gate traffic to every device on the network.
    # Binds to loopback only unless you explicitly opt out, and requires a key
    # whenever it is bound to anything else.
    API_ENABLED = True
    API_PORT    = int(os.getenv("CROWD_MASTER_API_PORT", "5055"))
    API_HOST    = os.getenv("CROWD_MASTER_API_HOST", "127.0.0.1")
    API_KEY     = os.getenv("CROWD_MASTER_API_KEY", "")
    API_ORIGINS = [o for o in
                   os.getenv("CROWD_MASTER_API_ORIGINS", "").split(",") if o]

    # ── Auto retrain ───────────────────────────────────────────
    RETRAIN_HOUR   = 3
    RETRAIN_EPOCHS = 40

    LOG_EVERY = 30            # legacy frame-modulo cadence, no longer used
    LOG_EVERY_SEC = float(os.getenv("CROWD_MASTER_LOG_EVERY_SEC", "2"))

    # ── Headless / batch mode ──────────────────────────────────
    # CROWD_MASTER_HEADLESS=1     -> never open a window, never wait for a key
    # CROWD_MASTER_MAX_FRAMES=N   -> quit automatically after N displayed frames
    # Together these make the app scriptable and testable in CI.
    HEADLESS   = os.getenv("CROWD_MASTER_HEADLESS", "0") == "1"
    MAX_FRAMES = int(os.getenv("CROWD_MASTER_MAX_FRAMES", "0"))
    # Files loop by default so a demo clip keeps playing; a batch run wants the
    # process to end when the footage does.
    LOOP_VIDEO = os.getenv("CROWD_MASTER_LOOP", "0" if HEADLESS else "1") == "1"
    
    # ── Device - Auto-detect with environment override ────────
    _device_env = os.getenv("CROWD_MASTER_DEVICE", "").lower()
    if _device_env in ("cuda", "cpu"):
        DEVICE = _device_env
    else:
        DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    # ── FP16 (half precision) — 2× faster on GPU, no accuracy loss ──
    # Automatically enabled when CUDA is available.
    # Set CROWD_MASTER_FP16=0 to force disable.
    USE_FP16 = (DEVICE == "cuda") and (os.getenv("CROWD_MASTER_FP16", "1") != "0")

    # ── Adaptive resolution ───────────────────────────────────
    # If FPS drops below target, inference resolution is reduced.
    # Set to 0 to disable adaptive scaling.
    TARGET_FPS       = 25       # FPS below this triggers downscale
    INFER_W_MIN      = 320      # minimum adaptive width
    INFER_H_MIN      = 180      # minimum adaptive height

    # ── EMA smoothing alpha for track centers ─────────────────
    TRACK_EMA_ALPHA  = 0.70     # 0.7 = fast response, smooth motion

    def model_save_path(self) -> str:
        return self.MODEL_SAVE


# ══════════════════════════════════════════════════════════════
#  GATE
# ══════════════════════════════════════════════════════════════

def resolve_video_source(cfg: Config):
    mode = str(getattr(cfg, "INPUT_MODE", "file")).lower().strip()
    if mode == "webcam":
        return int(getattr(cfg, "CAMERA_INDEX", 0))
    if mode == "rtsp":
        return str(getattr(cfg, "CAMERA_URL", "")).strip()
    source = str(getattr(cfg, "VIDEO_PATH", "")).strip()
    return int(source) if source.isdigit() else source


def is_live_source(cfg: Config) -> bool:
    return str(getattr(cfg, "INPUT_MODE", "file")).lower().strip() in ("webcam", "rtsp")


def source_label(cfg: Config) -> str:
    mode = str(getattr(cfg, "INPUT_MODE", "file")).lower().strip()
    if mode == "webcam":
        return f"Webcam {getattr(cfg, 'CAMERA_INDEX', 0)}"
    if mode == "rtsp":
        url = str(getattr(cfg, "CAMERA_URL", "")).strip()
        return "IP Camera" if len(url) > 42 else f"IP Camera {url}"
    return Path(str(getattr(cfg, "VIDEO_PATH", ""))).name
