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
    # Fraction of the box width lifted off the bottom edge to get the piece "base".
    base_lift_ratio: float = 0.28


@dataclass(frozen=True)
class ShapeConfig:
    """How big the pieces on the table actually are."""
    # One knob instead of twelve: every piece dimension in pieces/shapes.py is
    # in millimetres and divided by this.
    square_mm: float = 57.0
    calibration_file: str = str(PROJECT_ROOT / "piece_shapes.npz")


@dataclass(frozen=True)
class AssignConfig:
    """Matching detections to squares once the camera pose is known."""
    enabled: bool = True
    # Weight of the box's bottom edge when the piece's base is fully visible.
    # Scaled down automatically as the visible fraction of the piece shrinks.
    foot_weight: float = 0.75
    occluded_foot_weight: float = 0.15
    knight_scale: float = 0.85
    huber_delta: float = 1.0
    conf_weight: float = 0.35
    size_weight: float = 0.40
    # Deliberately below cost_limit: this must *steer* a pawn off the back
    # rank, not delete it. A penalty above the limit leaves the detection
    # unassigned, which loses a real piece; under it, overwhelming evidence
    # still places the pawn and build_board_from_detections promotes it to a
    # queen the way it already does.
    pawn_backrank_penalty: float = 0.90
    tracked_bonus: float = 0.10
    cost_cap: float = 10.0
    # Roughly "reject anything worse than two squares off". Costs are divided
    # by the local square size, so this means the same thing at any angle and
    # for near and far squares alike.
    cost_limit: float = 1.35
    occlusion_overlap_frac: float = 0.35
    occlusion_pin_frac: float = 0.15


@dataclass(frozen=True)
class SlidConfig:
    """Straight LIne Detector -- Czyzewski et al., arXiv:1708.03898, sec. 'SLID'."""
    # CLAHE presets targeting (low light, overexposure, underexposure, blur).
    clahe_presets: tuple = (
        (3.0, (2, 6), 5),
        (3.0, (6, 2), 5),
        (5.0, (3, 3), 5),
        (0.0, (0, 0), 0),
    )
    canny_lo: int = 50
    canny_hi: int = 150
    min_segment_len: float = 12.0
    # p in t_delta = p * omega ; omega = (pi/2) * A^(-1/4)
    link_p: float = 0.75
    link_rounds: int = 3
    max_segments: int = 1400
    # A merged line is kept only if this fraction of it lies on a detected edge.
    # Hough happily walks diagonally from corner to corner across a checkerboard;
    # those diagonals pass through lattice points but are not image edges.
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
    # Angular slack when testing whether a line belongs to a vanishing-point
    # pencil. Line fitting is noisy; the two board families are ~90 deg apart.
    pencil_tolerance_deg: float = 4.0
    # Frames are built only from the N outermost lines on each side of each family.
    outer_line_depth: int = 2
    # A frame side must be a long segment. Support is measured against the
    # infinite line, so a 10px stub would otherwise "pass through" half the
    # lattice by accident.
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
    # Fall back to YOLO-World + SAM segmentation when the geometric pipeline fails.
    segmentation_fallback: bool = True


@dataclass(frozen=True)
class LockConfig:
    """Finding the board by itself, and noticing when it moves."""
    enabled: bool = True
    # Thresholds for refine.board_fit. Measured on synthetic boards, empty and
    # populated, tilt 0.05-0.50: a correct quad scores 0.96-0.99, a 20px error
    # at most 0.07, and a quad slid one whole square at most 0.28.
    lock_fit: float = 0.70
    good_fit: float = 0.55          # resets the bad streak (hysteresis)
    lost_fit: float = 0.35
    bad_streak: int = 4             # x validate_period = how long before "moved"
    validate_period_s: float = 0.5
    detect_period_s: float = 1.0
    detect_backoff_max_s: float = 8.0
    # Consecutive detections that must agree before the board is declared
    # locked. The geometric detector takes 0.7-2.5s, so asking for many is a
    # long wait; it is cheap insurance once a fast corner model exists.
    consensus: int = 2
    consensus_tol_px: float = 12.0
    # Corner smoothing. Below this the mapper is left alone entirely: moving
    # it rebuilds the homography, which invalidates the tracker's reference
    # image and quietly stops move detection.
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
    # How many fresh frames the detector votes over when a press asks for a
    # reading. One frame is a coin toss on motion blur; five is ~0.3s.
    settle_frames: int = 5
    settle_timeout_s: float = 2.0
    # A square counts as occupied when it was seen in this fraction of them.
    vote_fraction: float = 0.5
    # Between presses the detector only has to run often enough to keep the
    # Detected pane honest. 0 stops it entirely: the camera then shows live
    # video and the position only changes when asked. The board lock is
    # unaffected either way -- that keeps watching, at its own cost.
    idle_detect_hz: float = 2.0
    # A press that reports nothing is worse than one that says "low
    # confidence", so a failed reading gets one looser second attempt.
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
