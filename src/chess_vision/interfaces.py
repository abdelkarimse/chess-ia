"""Protocol interfaces for Chess Vision components.

These protocols define the contracts between modules, enabling:
- Independent testing with mocks/fakes
- Plugin pattern for detectors
- Clear separation of concerns
"""

from __future__ import annotations

from typing import Protocol, Callable
from dataclasses import dataclass

import chess
import numpy as np






Observation = tuple[int, bool, float]


@dataclass(frozen=True)
class PieceDetection:
    """Single piece detection from a detector."""
    x1: int
    y1: int
    x2: int
    y2: int
    base_x: int
    base_y: int
    conf: float
    label: str
    piece_type: int
    color: bool

    @property
    def symbol(self) -> str:
        return chess.Piece(self.piece_type, self.color).symbol()


@dataclass(frozen=True)
class DetectionResult:
    """Result from board detector."""
    quad: np.ndarray | None
    black_at_bottom: bool = False
    method: str = "none"
    stages: list = None
    elapsed_s: float = 0.0

    @property
    def found(self) -> bool:
        return self.quad is not None


@dataclass(frozen=True)
class LockSnapshot:
    state: str
    fit: float | None
    method: str
    last_locked_at: float | None


@dataclass(frozen=True)
class ClockSnapshot:
    white_ms: int
    black_ms: int
    turn: str
    running: bool
    flagged: str | None


@dataclass(frozen=True)
class MoveAdvice:
    uci: str
    san: str
    from_square: str
    to_square: str
    evaluation: str
    score_cp: int | None
    mate_in: int | None
    line: str






class FrameSource(Protocol):
    """Camera or frame source - provides frames with sequence numbers."""

    def read(self) -> tuple[bool, np.ndarray | None, int]:
        """Returns (success, frame, sequence_number)."""
        ...

    def release(self) -> None:
        """Release camera resources."""
        ...


class PieceDetectorProtocol(Protocol):
    """Detects chess pieces in a frame."""

    def warmup(self) -> None:
        """Run a warmup inference to initialize the model."""
        ...

    def detect(self, frame: np.ndarray, conf: float | None = None) -> list[PieceDetection]:
        """Detect pieces in frame. Returns list of PieceDetection."""
        ...


class BoardDetectorProtocol(Protocol):
    """Detects chessboard corners in a frame."""

    def detect(
        self,
        frame: np.ndarray,
        piece_points: list | None = None
    ) -> DetectionResult:
        """Detect board corners. Returns DetectionResult."""
        ...


class BoardMapperProtocol(Protocol):
    """Maps between camera pixels, warped board, and chess squares."""

    @property
    def is_calibrated(self) -> bool:
        ...

    @property
    def corners(self) -> list[tuple[int, int]]:
        ...

    @property
    def rotation(self) -> int:
        ...

    @property
    def pose(self) -> object | None:
        ...

    @property
    def projections(self) -> object | None:
        ...

    def ensure_pose(self, frame_shape: tuple[int, int], shapes: dict) -> bool:
        """Solve camera pose and build square projections if needed."""
        ...

    def set_corners(self, corners: list, rotation: int | None = None) -> None:
        """Set board corners and optionally rotation."""
        ...

    def add_corner(self, x: float, y: float) -> int:
        """Add a clicked corner. Returns corner count."""
        ...

    def move_corner(self, index: int, x: float, y: float, persist: bool = True) -> None:
        """Move an existing corner."""
        ...

    def clear_calibration(self) -> None:
        """Reset calibration."""
        ...

    def rotate(self, quarter_turns: int = 1) -> int:
        """Rotate board by quarter turns."""
        ...

    def warp_board(self, frame: np.ndarray | None) -> np.ndarray | None:
        """Warp frame to top-down board view."""
        ...

    def pixel_to_square(self, x: float, y: float) -> chess.Square | None:
        """Map pixel coordinates to chess square."""
        ...

    def square_to_pixel(self, square: chess.Square) -> tuple[int, int] | None:
        """Map square to pixel coordinates in original frame."""
        ...

    def _grid_cell(self, square: chess.Square) -> tuple[int, int]:
        """Internal: square -> (col, row) in warped board."""
        ...

    def draw_overlay(self, frame: np.ndarray) -> np.ndarray:
        """Draw grid and corners on frame."""
        ...

    @property
    def corner_labels(self) -> list[str]:
        """Corner square names."""
        ...

    def grid_polylines(self) -> list[list[tuple[float, float]]]:
        """Grid lines in original frame coordinates."""
        ...


class TrackerProtocol(Protocol):
    """Temporal smoothing of per-square observations."""

    def reset(self) -> None:
        """Clear all state."""
        ...

    def capture_reference(self, warped_bgr: np.ndarray | None) -> None:
        """Capture reference image for diff computation."""
        ...

    def update(self, frame_observations: dict[int, Observation], board: chess.Board) -> None:
        """Update tracker with new frame observations."""
        ...

    def stable_squares(self) -> dict[int, Observation]:
        """Return squares with stable occupancy."""
        ...

    def square_differences(
        self, warped_bgr: np.ndarray | None, grid_cell: Callable
    ) -> np.ndarray:
        """Per-square difference against reference image."""
        ...

    @property
    def reference_gray(self) -> np.ndarray | None:
        """Reference grayscale image."""
        ...


class EngineProtocol(Protocol):
    """Chess engine for move evaluation."""

    @property
    def path(self) -> str | None:
        """Engine binary path."""
        ...

    @property
    def available(self) -> bool:
        """Whether engine is available."""
        ...

    def top_moves(self, board: chess.Board, depth: int | None = None) -> list[MoveAdvice]:
        """Get top moves with evaluations."""
        ...

    def close(self) -> None:
        """Shutdown engine."""
        ...


class ClockProtocol(Protocol):
    """Two-sided chess clock with Fischer increment."""

    def reset(
        self,
        base_seconds: int | None = None,
        increment_seconds: int | None = None
    ) -> None:
        """Reset clock to initial state."""
        ...

    def start(self) -> None:
        """Start the clock."""
        ...

    def pause(self) -> None:
        """Pause the clock."""
        ...

    def press(self, side: bool | None = None) -> None:
        """Press clock: end current turn, add increment, switch sides."""
        ...

    def set_turn(self, side: bool) -> None:
        """Set whose turn it is without pressing."""
        ...

    def snapshot(self) -> ClockSnapshot:
        """Get current clock state."""
        ...


class BoardLockProtocol(Protocol):
    """Autonomous board tracking - validates and re-detects board position."""

    def start(self, frame_source: Callable[[], np.ndarray | None]) -> None:
        """Start the lock thread."""
        ...

    def stop(self) -> None:
        """Stop the lock thread."""
        ...

    def pin(self) -> None:
        """User placed corners - stop automatic tracking."""
        ...

    def release(self) -> None:
        """Hand back to automatic tracking."""
        ...

    @property
    def is_locked(self) -> bool:
        """Whether board is currently locked."""
        ...

    def snapshot(self) -> LockSnapshot:
        """Get current lock state."""
        ...






DetectorFactory = Callable[[], PieceDetectorProtocol]
BoardDetectorFactory = Callable[[], BoardDetectorProtocol]