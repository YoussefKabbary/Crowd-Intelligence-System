"""Crowd Master: real-time crowd counting, flow and forecasting from video.

Run it with ``python -m crowd_master``. The names below are the same ones the
single-file version (crowd_master_v2.py) defines, so code written against that
file works with ``import crowd_master as cm``.
"""

# runtime goes first: it checks the dependencies and sets up logging and torch.
from crowd_master.runtime import PROJECT_DIR, logger

from crowd_master.analytics.csv_log import CSVLogger
from crowd_master.analytics.drift import DriftDetector, AdaptiveThreshold, FeedbackLoop
from crowd_master.analytics.heatmap import CrowdHeatmap
from crowd_master.analytics.peaks import PeakTimeTracker
from crowd_master.analytics.recorder import EventRecorder
from crowd_master.analytics.thread import AnalyticsThread
from crowd_master.analytics.zones import ZoneTracker
from crowd_master.api import start_api
from crowd_master.app import run, main
from crowd_master.audio import NullAudioPlayer, AudioPlayerThread
from crowd_master.config import (
    APP_VERSION,
    Config,
    resolve_video_source,
    is_live_source,
    source_label,
)
from crowd_master.detection.fusion import AdaptiveConfidence, DensityEstimator, DetectionFusion
from crowd_master.detection.heads import HeadDetector
from crowd_master.detection.results import DetectionResult
from crowd_master.detection.sliced import SlicedInference
from crowd_master.detection.tracker import CenterTracker
from crowd_master.detection.worker import DetectionWorker
from crowd_master.detection.yolo import load_yolo, yolo_kw, infer_size
from crowd_master.display import highgui_available, safe_wait_key, WIN_NAME
from crowd_master.gates import Gate, GateManager
from crowd_master.learning.anomaly import DeepAnomalyDetector
from crowd_master.learning.forecast import CrowdForecaster
from crowd_master.learning.networks import CrowdCNN, TransformerForecaster
from crowd_master.learning.online import (
    ReplayBuffer,
    CNN_TF,
    CNN_TF_AUG,
    NullOnlineLearner,
    OnlineLearner,
)
from crowd_master.learning.retrain import AutoRetrainer
from crowd_master.report import generate_pdf_report
from crowd_master.ui.controls import draw_controls_overlay
from crowd_master.ui.draw import draw_boxes, draw_heads, draw_zones, save_snapshot
from crowd_master.ui.hud import HudRenderer, draw_dashboard
from crowd_master.ui.launcher import VideoLauncher
from crowd_master.ui.loading import LoadingScreen
from crowd_master.ui.view import PanZoomView
from crowd_master.util import fmt_metric
from crowd_master.video import VideoPlayerThread

__version__ = APP_VERSION

__all__ = [
    "APP_VERSION",
    "AdaptiveConfidence",
    "AdaptiveThreshold",
    "AnalyticsThread",
    "AudioPlayerThread",
    "AutoRetrainer",
    "CNN_TF",
    "CNN_TF_AUG",
    "CSVLogger",
    "CenterTracker",
    "Config",
    "CrowdCNN",
    "CrowdForecaster",
    "CrowdHeatmap",
    "DeepAnomalyDetector",
    "DensityEstimator",
    "DetectionFusion",
    "DetectionResult",
    "DetectionWorker",
    "DriftDetector",
    "EventRecorder",
    "FeedbackLoop",
    "Gate",
    "GateManager",
    "HeadDetector",
    "HudRenderer",
    "LoadingScreen",
    "NullAudioPlayer",
    "NullOnlineLearner",
    "OnlineLearner",
    "PROJECT_DIR",
    "PanZoomView",
    "PeakTimeTracker",
    "ReplayBuffer",
    "SlicedInference",
    "TransformerForecaster",
    "VideoLauncher",
    "VideoPlayerThread",
    "WIN_NAME",
    "ZoneTracker",
    "draw_boxes",
    "draw_controls_overlay",
    "draw_dashboard",
    "draw_heads",
    "draw_zones",
    "fmt_metric",
    "generate_pdf_report",
    "highgui_available",
    "infer_size",
    "is_live_source",
    "load_yolo",
    "logger",
    "main",
    "resolve_video_source",
    "run",
    "safe_wait_key",
    "save_snapshot",
    "source_label",
    "start_api",
    "yolo_kw",
    "__version__",
]
