"""Prometheus metrics for Chess Vision."""
from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram, Info


# Application info
APP_INFO = Info("chess_vision", "Chess Vision application information")


# Pipeline metrics
FRAMES_PROCESSED = Counter(
    "chess_vision_frames_processed_total",
    "Total number of frames processed by the pipeline",
)

PIPELINE_FPS = Gauge(
    "chess_vision_pipeline_fps",
    "Current pipeline frames per second",
)

FRAME_PROCESSING_LATENCY = Histogram(
    "chess_vision_frame_processing_seconds",
    "Time spent processing each frame",
    buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0),
)

DETECTIONS_COUNT = Gauge(
    "chess_vision_detections_current",
    "Current number of piece detections",
)

PIECES_TRACKED = Gauge(
    "chess_vision_pieces_tracked",
    "Number of pieces currently tracked",
)


# Board lock metrics
BOARD_LOCK_STATE = Gauge(
    "chess_vision_board_lock_state",
    "Current board lock state (0=searching, 1=locking, 2=locked, 3=lost, 4=verifying, 5=manual)",
    ["state"],
)

BOARD_FIT_SCORE = Gauge(
    "chess_vision_board_fit_score",
    "Current board fit score (0-1)",
)

BOARD_RELOCK_TOTAL = Counter(
    "chess_vision_board_relock_total",
    "Total number of board relocks",
    ["reason"],
)


# Capture metrics
CAPTURE_ATTEMPTS = Counter(
    "chess_vision_capture_attempts_total",
    "Total number of capture move attempts",
    ["result"],
)

CAPTURE_FRAMES_USED = Histogram(
    "chess_vision_capture_frames_used",
    "Number of frames used in capture voting",
    buckets=(1, 2, 3, 4, 5, 6, 7, 8, 9, 10),
)

CAPTURE_LATENCY = Histogram(
    "chess_vision_capture_seconds",
    "Time spent on capture move",
    buckets=(0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0),
)

CAPTURE_RELAXED = Counter(
    "chess_vision_capture_relaxed_total",
    "Number of captures that needed relaxed thresholds",
)


# Tracker metrics
TRACKER_STABLE_SQUARES = Gauge(
    "chess_vision_tracker_stable_squares",
    "Number of squares with stable occupancy",
)

TRACKER_EMA_ALPHA = Gauge(
    "chess_vision_tracker_ema_alpha",
    "Current EMA alpha value",
)


# Engine metrics
ENGINE_ANALYSIS_LATENCY = Histogram(
    "chess_vision_engine_analysis_seconds",
    "Time spent on engine analysis",
    buckets=(0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0),
)

ENGINE_DEPTH = Gauge(
    "chess_vision_engine_depth",
    "Current engine search depth",
)

ENGINE_MULTIPV = Gauge(
    "chess_vision_engine_multipv",
    "Current engine multipv",
)

ENGINE_AVAILABLE = Gauge(
    "chess_vision_engine_available",
    "Whether engine is available (1) or not (0)",
)


# Camera metrics
CAMERA_FRAMES_READ = Counter(
    "chess_vision_camera_frames_read_total",
    "Total frames read from camera",
)

CAMERA_READ_ERRORS = Counter(
    "chess_vision_camera_read_errors_total",
    "Total camera read errors",
)

CAMERA_FPS = Gauge(
    "chess_vision_camera_fps",
    "Camera frames per second",
)


# API metrics
API_REQUESTS = Counter(
    "chess_vision_api_requests_total",
    "Total API requests",
    ["method", "endpoint", "status"],
)

API_LATENCY = Histogram(
    "chess_vision_api_latency_seconds",
    "API request latency",
    ["method", "endpoint"],
    buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0),
)

WEBSOCKET_CONNECTIONS = Gauge(
    "chess_vision_websocket_connections",
    "Active WebSocket connections",
)


# System metrics
MEMORY_USAGE = Gauge(
    "chess_vision_memory_bytes",
    "Process memory usage in bytes",
)

CPU_USAGE = Gauge(
    "chess_vision_cpu_percent",
    "Process CPU usage percent",
)


def init_metrics(app_version: str = "0.2.0") -> None:
    """Initialize application info metric."""
    APP_INFO.info({"version": app_version})


def set_lock_state(state_name: str) -> None:
    """Set board lock state gauge."""
    states = {
        "searching": 0,
        "locking": 1,
        "locked": 2,
        "lost": 3,
        "verifying": 4,
        "manual": 5,
    }
    for name, value in states.items():
        BOARD_LOCK_STATE.labels(state=name).set(1 if name == state_name else 0)


def record_capture(result: str, frames: int, latency: float, relaxed: bool = False) -> None:
    """Record capture attempt metrics."""
    CAPTURE_ATTEMPTS.labels(result=result).inc()
    CAPTURE_FRAMES_USED.observe(frames)
    CAPTURE_LATENCY.observe(latency)
    if relaxed:
        CAPTURE_RELAXED.inc()


def record_engine_analysis(latency: float, depth: int, multipv: int, available: bool) -> None:
    """Record engine analysis metrics."""
    ENGINE_ANALYSIS_LATENCY.observe(latency)
    ENGINE_DEPTH.set(depth)
    ENGINE_MULTIPV.set(multipv)
    ENGINE_AVAILABLE.set(1 if available else 0)