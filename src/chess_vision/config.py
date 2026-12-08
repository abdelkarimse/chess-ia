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
        shutil.which("stockfish"),
        "/usr/games/stockfish",
        "/usr/local/bin/stockfish",
        "/usr/bin/stockfish",
        "stockfish.exe",
    ])


@dataclass(frozen=True)
class CameraConfig:
    source: str = "http://192.168.42.234:4747/video"
    jpeg_quality: int = 72
    stream_max_width: int = 960


@dataclass(frozen=True)
class PieceConfig:
    model_path: str | None = field(default_factory=find_model)
    imgsz: int = 800
    conf: float = 0.38
    iou: float = 0.50
    dedup_radius_px: float = 18.0

    base_lift_ratio: float = 0.28


@dataclass(frozen=True)
class ShapeConfig:
    """How big the pieces on the table actually are."""


    square_mm: float = 57.0
    calibration_file: str = str(PROJECT_ROOT / "piece_shapes.npz")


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


@dataclass(frozen=True)
class LapsConfig:
    """LAttice Points Search -- 21x21 patch classifier."""
    patch: int = 21
    max_candidates: int = 3000
    min_quadrant_fill: float = 0.12
    saddle_threshold: float = 0.08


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


@dataclass(frozen=True)
class DetectorConfig:
    work_size: int = 500
    max_stages: int = 3
    error_threshold: float = 0.30
    slid: SlidConfig = field(default_factory=SlidConfig)
    laps: LapsConfig = field(default_factory=LapsConfig)
    cps: CpsConfig = field(default_factory=CpsConfig)

    segmentation_fallback: bool = True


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


@dataclass(frozen=True)
class TrackerConfig:
    ema_alpha: float = 0.30
    occupancy_threshold: float = 0.44
    square_diff_threshold: float = 14.0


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


    relaxed_diff_scale: float = 0.55
    relaxed_min_gain: float = 2.0


@dataclass(frozen=True)
class EngineConfig:
    path: str | None = field(default_factory=find_stockfish)
    depth: int = 16
    multipv: int = 3
    timeout_s: float = 8.0


@dataclass(frozen=True)
class ClockConfig:
    base_seconds: int = 300
    increment_seconds: int = 3


@dataclass(frozen=True)
class WebConfig:
    host: str = "127.0.0.1"
    port: int = 8000
    state_hz: float = 8.0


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
    clock: ClockConfig = field(default_factory=ClockConfig)
    web: WebConfig = field(default_factory=WebConfig)

    @property
    def cell_px(self) -> int:
        return self.warp_size // 8

    def with_camera_source(self, source: str) -> "Settings":
        return replace(self, camera=replace(self.camera, source=source))
