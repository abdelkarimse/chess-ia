"""Central configuration. Everything tunable lives here, nothing else holds constants."""
from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field, replace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _first_existing(candidates) -> str | None:
    for c in candidates:
        if c and os.path.exists(c):
            return str(c)
    return None


def find_model() -> str | None:
    return _first_existing([
        PROJECT_ROOT / "models" / "best.pt",
        PROJECT_ROOT / "runs" / "chess_yolo11m" / "exp_high_acc" / "weights" / "best.pt",
        PROJECT_ROOT / "best.pt",
        "models/best.pt",
        "best.pt",
    ])


def find_stockfish() -> str | None:
    return _first_existing([
        '/usr/bin/stockfish'
    ])


@dataclass(frozen=True)
class CameraConfig:
    source: str = "http://192.168.42.234:4747/video"
    jpeg_quality: int = 72
    stream_max_width: int = 960

    def validate(self) -> None:
        if not self.source:
            raise ValueError("CameraConfig.source cannot be empty")
        if not 1 <= self.jpeg_quality <= 100:
            raise ValueError("CameraConfig.jpeg_quality must be 1-100")
        if self.stream_max_width <= 0:
            raise ValueError("CameraConfig.stream_max_width must be positive")


@dataclass(frozen=True)
class PieceConfig:
    model_path: str | None = field(default_factory=find_model)
    imgsz: int = 800
    conf: float = 0.38
    iou: float = 0.50
    dedup_radius_px: float = 18.0

    base_lift_ratio: float = 0.28

    def validate(self) -> None:
        if self.model_path and not os.path.exists(self.model_path):
            raise ValueError(f"PieceConfig.model_path not found: {self.model_path}")
        if not 320 <= self.imgsz <= 1920:
            raise ValueError("PieceConfig.imgsz must be 320-1920")
        if not 0.01 <= self.conf <= 0.99:
            raise ValueError("PieceConfig.conf must be 0.01-0.99")
        if not 0.1 <= self.iou <= 0.9:
            raise ValueError("PieceConfig.iou must be 0.1-0.9")
        if self.dedup_radius_px <= 0:
            raise ValueError("PieceConfig.dedup_radius_px must be positive")
        if not 0.05 <= self.base_lift_ratio <= 0.5:
            raise ValueError("PieceConfig.base_lift_ratio must be 0.05-0.5")


@dataclass(frozen=True)
class ShapeConfig:
    """How big the pieces on the table actually are."""


    square_mm: float = 57.0
    calibration_file: str = str(PROJECT_ROOT / "piece_shapes.npz")

    def validate(self) -> None:
        if self.square_mm <= 0:
            raise ValueError("ShapeConfig.square_mm must be positive")


@dataclass(frozen=True)
class AssignConfig:
    """Matching detections to squares once the camera pose is known."""
    enabled: bool = True


    foot_weight: float = 0.75
    occluded_foot_weight: float = 0.15
    knight_scale: float = 0.85
    huber_delta: float = 1.0
    conf_weight: float = 0.35
    size_weight: float = 0.40





    pawn_backrank_penalty: float = 0.90
    tracked_bonus: float = 0.10
    cost_cap: float = 10.0





    cost_limit: float = 1.35
    occlusion_overlap_frac: float = 0.35
    occlusion_pin_frac: float = 0.15

    def validate(self) -> None:
        if not 0.1 <= self.foot_weight <= 2.0:
            raise ValueError("AssignConfig.foot_weight must be 0.1-2.0")
        if not 0.01 <= self.occluded_foot_weight <= 1.0:
            raise ValueError("AssignConfig.occluded_foot_weight must be 0.01-1.0")
        if not 0.5 <= self.knight_scale <= 1.5:
            raise ValueError("AssignConfig.knight_scale must be 0.5-1.5")
        if self.huber_delta <= 0:
            raise ValueError("AssignConfig.huber_delta must be positive")
        if self.cost_cap <= 0:
            raise ValueError("AssignConfig.cost_cap must be positive")
        if self.cost_limit <= 0:
            raise ValueError("AssignConfig.cost_limit must be positive")


@dataclass(frozen=True)
class SlidConfig:
    """Straight LIne Detector -- Czyzewski et al., arXiv:1708.03898, sec. 'SLID'."""

    clahe_presets: tuple = (
        (3.0, (2, 6), 5),
        (3.0, (6, 2), 5),
        (5.0, (3, 3), 5),
        (0.0, (0, 0), 0),
    )
    canny_lo: int = 50
    canny_hi: int = 150
    min_segment_len: float = 12.0

    link_p: float = 0.75
    link_rounds: int = 3
    max_segments: int = 1400





    min_edge_coverage: float = 0.62
    edge_samples: int = 64

    def validate(self) -> None:
        if not 10 <= self.canny_lo < self.canny_hi <= 300:
            raise ValueError("SlidConfig.canny_lo/hi must satisfy 10 <= lo < hi <= 300")
        if self.min_segment_len <= 0:
            raise ValueError("SlidConfig.min_segment_len must be positive")
        if not 0.01 <= self.link_p <= 2.0:
            raise ValueError("SlidConfig.link_p must be 0.01-2.0")
        if self.link_rounds <= 0:
            raise ValueError("SlidConfig.link_rounds must be positive")
        if self.max_segments <= 0:
            raise ValueError("SlidConfig.max_segments must be positive")
        if not 0.1 <= self.min_edge_coverage <= 1.0:
            raise ValueError("SlidConfig.min_edge_coverage must be 0.1-1.0")


@dataclass(frozen=True)
class LapsConfig:
    """LAttice Points Search -- 21x21 patch classifier."""
    patch: int = 21
    max_candidates: int = 3000
    min_quadrant_fill: float = 0.12
    saddle_threshold: float = 0.08

    def validate(self) -> None:
        if self.patch % 2 == 0:
            raise ValueError("LapsConfig.patch must be odd")
        if self.max_candidates <= 0:
            raise ValueError("LapsConfig.max_candidates must be positive")
        if not 0.01 <= self.min_quadrant_fill <= 1.0:
            raise ValueError("LapsConfig.min_quadrant_fill must be 0.01-1.0")
        if self.saddle_threshold < 0:
            raise ValueError("LapsConfig.saddle_threshold must be non-negative")


@dataclass(frozen=True)
class CpsConfig:
    """Chessboard Position Search -- polyscore frame selection."""
    cluster_radius_factor: float = 2.6
    min_lattice_points: int = 8
    max_candidate_lines: int = 26


    pencil_tolerance_deg: float = 4.0

    outer_line_depth: int = 2





    min_line_length_alpha: float = 3.0
    support_tolerance_alpha: float = 0.25
    min_line_support: int = 4
    centroid_clearance_alpha: float = 2.5
    relaxation_ladder: tuple = (1.0, 1.25, 1.6, 2.0)

    def validate(self) -> None:
        if self.min_lattice_points < 4:
            raise ValueError("CpsConfig.min_lattice_points must be >= 4")
        if self.max_candidate_lines <= 0:
            raise ValueError("CpsConfig.max_candidate_lines must be positive")
        if not 0.5 <= self.pencil_tolerance_deg <= 15.0:
            raise ValueError("CpsConfig.pencil_tolerance_deg must be 0.5-15.0")
        if self.outer_line_depth <= 0:
            raise ValueError("CpsConfig.outer_line_depth must be positive")


@dataclass(frozen=True)
class DetectorConfig:
    work_size: int = 500
    max_stages: int = 3
    error_threshold: float = 0.30
    slid: SlidConfig = field(default_factory=SlidConfig)
    laps: LapsConfig = field(default_factory=LapsConfig)
    cps: CpsConfig = field(default_factory=CpsConfig)

    segmentation_fallback: bool = True

    def validate(self) -> None:
        if not 200 <= self.work_size <= 1000:
            raise ValueError("DetectorConfig.work_size must be 200-1000")
        if not 1 <= self.max_stages <= 5:
            raise ValueError("DetectorConfig.max_stages must be 1-5")
        if not 0.05 <= self.error_threshold <= 0.8:
            raise ValueError("DetectorConfig.error_threshold must be 0.05-0.8")
        self.slid.validate()
        self.laps.validate()
        self.cps.validate()


@dataclass(frozen=True)
class LockConfig:
    """Finding the board by itself, and noticing when it moves."""
    enabled: bool = True


    lock_fit: float = 0.70
    good_fit: float = 0.55
    lost_fit: float = 0.35
    bad_streak: int = 4
    validate_period_s: float = 0.5
    detect_period_s: float = 1.0
    detect_backoff_max_s: float = 8.0


    consensus: int = 2
    consensus_tol_px: float = 12.0


    commit_px: float = 2.0
    smoothing_window: int = 5

    def validate(self) -> None:
        if not 0.3 <= self.lock_fit <= 1.0:
            raise ValueError("LockConfig.lock_fit must be 0.3-1.0")
        if not 0.2 <= self.good_fit < self.lock_fit:
            raise ValueError("LockConfig.good_fit must be 0.2 < lock_fit")
        if not 0.1 <= self.lost_fit < self.good_fit:
            raise ValueError("LockConfig.lost_fit must be 0.1 < good_fit")
        if self.bad_streak <= 0:
            raise ValueError("LockConfig.bad_streak must be positive")
        if not 0.05 <= self.validate_period_s <= 5.0:
            raise ValueError("LockConfig.validate_period_s must be 0.05-5.0")
        if not 0.1 <= self.detect_period_s <= 10.0:
            raise ValueError("LockConfig.detect_period_s must be 0.1-10.0")
        if self.detect_backoff_max_s < self.detect_period_s:
            raise ValueError("LockConfig.detect_backoff_max_s must be >= detect_period_s")
        if self.consensus <= 0:
            raise ValueError("LockConfig.consensus must be positive")
        if self.consensus_tol_px <= 0:
            raise ValueError("LockConfig.consensus_tol_px must be positive")
        if self.commit_px < 0:
            raise ValueError("LockConfig.commit_px must be non-negative")


@dataclass(frozen=True)
class TrackerConfig:
    ema_alpha: float = 0.30
    occupancy_threshold: float = 0.44
    square_diff_threshold: float = 14.0

    def validate(self) -> None:
        if not 0.05 <= self.ema_alpha <= 0.95:
            raise ValueError("TrackerConfig.ema_alpha must be 0.05-0.95")
        if not 0.1 <= self.occupancy_threshold <= 0.9:
            raise ValueError("TrackerConfig.occupancy_threshold must be 0.1-0.9")
        if self.square_diff_threshold <= 0:
            raise ValueError("TrackerConfig.square_diff_threshold must be positive")


@dataclass(frozen=True)
class CaptureConfig:
    """Reading a move from one deliberate press.

    The board is tracked continuously; the game is not. A press is how a real
    game is already punctuated, and reading only then means no hand ever has
    to be out of shot at the right millisecond.
    """





    settle_frames: int = 5
    settle_timeout_s: float = 2.0

    vote_fraction: float = 0.5
    # Between presses the detector only has to run often enough to keep the
    # Detected pane honest. 0 stops it entirely: the camera then shows live
    # video and the position only changes when asked. The board lock is
    # unaffected either way -- that keeps watching, at its own cost.
    idle_detect_hz: float = 2.0
    # How often the analysis thread looks for a new position. Cheap: it only
    # compares the detected placement, and runs the engine when it changed.
    analysis_poll_s: float = 0.3





    relaxed_diff_scale: float = 0.55
    relaxed_min_gain: float = 2.0

    def validate(self) -> None:
        if not 0.05 <= self.analysis_poll_s <= 5.0:
            raise ValueError("CaptureConfig.analysis_poll_s must be 0.05-5.0")
        if not 0.0 <= self.idle_detect_hz <= 30.0:
            raise ValueError("CaptureConfig.idle_detect_hz must be 0-30 (0 disables)")
        if not 1 <= self.settle_frames <= 20:
            raise ValueError("CaptureConfig.settle_frames must be 1-20")
        if not 0.1 <= self.settle_timeout_s <= 10.0:
            raise ValueError("CaptureConfig.settle_timeout_s must be 0.1-10.0")
        if not 0.1 <= self.vote_fraction <= 1.0:
            raise ValueError("CaptureConfig.vote_fraction must be 0.1-1.0")
        if not 0.1 <= self.relaxed_diff_scale <= 1.0:
            raise ValueError("CaptureConfig.relaxed_diff_scale must be 0.1-1.0")
        if self.relaxed_min_gain <= 0:
            raise ValueError("CaptureConfig.relaxed_min_gain must be positive")


@dataclass(frozen=True)
class EngineConfig:
    path: str | None = field(default_factory=find_stockfish)
    depth: int = 16
    multipv: int = 3
    timeout_s: float = 8.0

    def validate(self) -> None:
        if self.path and not os.path.exists(self.path) and not shutil.which(os.path.basename(self.path)):
            raise ValueError(f"EngineConfig.path not found: {self.path}")
        if not 1 <= self.depth <= 50:
            raise ValueError("EngineConfig.depth must be 1-50")
        if not 1 <= self.multipv <= 10:
            raise ValueError("EngineConfig.multipv must be 1-10")
        if not 0.5 <= self.timeout_s <= 60.0:
            raise ValueError("EngineConfig.timeout_s must be 0.5-60.0")


@dataclass(frozen=True)
class WebConfig:
    host: str = "127.0.0.1"
    port: int = 8000
    state_hz: float = 8.0

    def validate(self) -> None:
        if not 1 <= self.port <= 65535:
            raise ValueError("WebConfig.port must be 1-65535")
        if not 0.5 <= self.state_hz <= 60.0:
            raise ValueError("WebConfig.state_hz must be 0.5-60.0")


@dataclass(frozen=True)
class Settings:
    calibration_file: str = str(PROJECT_ROOT / "board_corners.npz")
    warp_size: int = 800
    camera: CameraConfig = field(default_factory=CameraConfig)
    pieces: PieceConfig = field(default_factory=PieceConfig)
    shapes: ShapeConfig = field(default_factory=ShapeConfig)
    assign: AssignConfig = field(default_factory=AssignConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    lock: LockConfig = field(default_factory=LockConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    capture: CaptureConfig = field(default_factory=CaptureConfig)
    engine: EngineConfig = field(default_factory=EngineConfig)
    web: WebConfig = field(default_factory=WebConfig)

    @property
    def cell_px(self) -> int:
        return self.warp_size // 8

    def with_camera_source(self, source: str) -> "Settings":
        return replace(self, camera=replace(self.camera, source=source))

    def validate(self) -> None:
        """Validate all config sections. Raises ValueError with clear message on failure."""
        self.camera.validate()
        self.pieces.validate()
        self.shapes.validate()
        self.assign.validate()
        self.detector.validate()
        self.lock.validate()
        self.tracker.validate()
        self.capture.validate()
        self.engine.validate()
        self.web.validate()
        if self.warp_size not in (400, 600, 800, 1000):
            raise ValueError("Settings.warp_size must be one of 400, 600, 800, 1000")
