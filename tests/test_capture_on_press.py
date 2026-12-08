"""One press, one reading, at most one move.

A press has exactly one chance at the board, so the two halves that make it
work are pinned here: fusing several frames into one reading, and *not*
following the board between presses -- the board lock keeps tracking, the
game does not.

Runs without a camera, model weights or a network. The piece detector is
replaced by the ground-truth boxes of a synthetically rendered board, which is
the same trick `tools/benchmark_assignment.py` uses: perfect boxes isolate the
pipeline's wiring from the detector's own errors.

    python tests/test_capture_snapshot.py     # or: pytest tests/
"""
from __future__ import annotations

import sys
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path

import chess
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from _scene import board_camera, render_scene                        # noqa: E402
from chess_vision import pipeline as pipeline_module                 # noqa: E402
from chess_vision.config import Settings                             # noqa: E402
from chess_vision.pieces.shapes import shapes_in_squares             # noqa: E402
from chess_vision.pipeline import consolidate_votes                  # noqa: E402

FRAME = (1280, 720)
WHITE, BLACK = chess.WHITE, chess.BLACK


# ----------------------------------------------------------------- unit: votes

def test_a_square_needs_a_majority_of_the_frames():
    votes = {
        chess.E4: [(chess.PAWN, WHITE, 0.9)] * 5,       # every frame
        chess.A1: [(chess.ROOK, WHITE, 0.8)] * 3,       # most of them
        chess.D5: [(chess.PAWN, BLACK, 0.9)] * 2,       # a flicker
    }
    reading = consolidate_votes(votes, frames=5, vote_fraction=0.5)
    assert set(reading) == {chess.E4, chess.A1}
    # Agreement is folded into the confidence, so 3-of-5 is already demoted.
    assert reading[chess.E4][2] > reading[chess.A1][2]


def test_one_blurred_frame_cannot_rename_a_piece():
    votes = {
        chess.C1: [(chess.BISHOP, WHITE, 0.8)] * 4 + [(chess.KNIGHT, WHITE, 0.4)],
        chess.G8: [(chess.KNIGHT, BLACK, 0.7)] * 3 + [(chess.KNIGHT, WHITE, 0.3)],
    }
    reading = consolidate_votes(votes, frames=5, vote_fraction=0.5)
    assert reading[chess.C1][0] == chess.BISHOP
    assert reading[chess.G8][1] == BLACK


def test_no_frames_reads_nothing():
    assert consolidate_votes({chess.E4: [(chess.PAWN, WHITE, 0.9)]}, frames=0) == {}


# ------------------------------------------------- integration: press -> move

@dataclass
class _Det:
    """What PieceDetector would return, built from the renderer's own boxes."""
    x1: int; y1: int; x2: int; y2: int
    base_x: int; base_y: int
    conf: float; label: str; piece_type: int; color: bool

    @property
    def symbol(self) -> str:
        return chess.Piece(self.piece_type, self.color).symbol()


class _SceneCamera:
    """Serves one rendered position until it is told to show another."""

    def __init__(self, shapes, camera):
        self._shapes = shapes
        self._camera = camera
        self.seq = 0
        self.frame = None
        self.boxes: dict = {}
        self.corners = None
        self.board = None

    def show(self, board: chess.Board) -> None:
        placement = {
            square: board.piece_at(square).piece_type
            for square in chess.SQUARES
            if board.piece_at(square)
        }
        self.frame, self.corners, self.boxes = render_scene(
            self._camera, placement, self._shapes, FRAME, seed=3
        )
        self.board = board.copy()

    def read(self):
        self.seq += 1
        return True, self.frame.copy(), self.seq

    def release(self) -> None:
        return

    def detections(self) -> list[_Det]:
        out = []
        for square, (x1, y1, x2, y2) in self.boxes.items():
            piece = self.board.piece_at(square)
            out.append(_Det(
                x1, y1, x2, y2, (x1 + x2) // 2, y2,
                0.9, piece.symbol(), piece.piece_type, piece.color,
            ))
        return out


class _StubDetector:
    """Stands in for the YOLO detector: whatever the camera is showing."""

    camera: _SceneCamera | None = None

    def __init__(self, config=None, device=None):
        self.config = config

    def warmup(self) -> None:
        return

    def detect(self, frame, conf=None):
        return list(_StubDetector.camera.detections())


def _pipeline(tmp: Path):
    """A pipeline reading a synthetic board, with the corners already placed."""
    shapes = shapes_in_squares(57.0)
    camera = _SceneCamera(shapes, board_camera(55, 20, 0, 16.0, FRAME))
    camera.show(chess.Board())
    _StubDetector.camera = camera

    settings = Settings(calibration_file=str(tmp / "corners.npz"))
    settings = replace(settings, capture=replace(
        settings.capture, settle_frames=3, idle_detect_hz=0.0,
    ))

    original = pipeline_module.PieceDetector
    pipeline_module.PieceDetector = _StubDetector
    try:
        pipe = pipeline_module.VisionPipeline(settings, camera=camera, autostart=False)
    finally:
        pipeline_module.PieceDetector = original

    pipe.mapper.set_corners([tuple(c) for c in camera.corners])
    pipe.mapper.ensure_pose((FRAME[1], FRAME[0]), pipe.piece_shapes)
    rotation = pipe.mapper.infer_rotation([
        ((x1 + x2) / 2, y2, chess.square_rank(square) <= 1, 0.9)
        for square, (x1, y1, x2, y2) in camera.boxes.items()
    ])
    assert rotation is not None, "the renderer's start position must be orientable"
    pipe.mapper.set_corners(pipe.mapper.corners, rotation)
    pipe.mapper.ensure_pose((FRAME[1], FRAME[0]), pipe.piece_shapes)

    pipe.lock.pin()                 # corners are ours; nothing automatic touches them
    pipe.tracker.capture_reference(pipe.mapper.warp_board(camera.frame))
    return pipe, camera


def test_a_press_reads_the_move_that_was_played():
    with tempfile.TemporaryDirectory() as tmp:
        pipe, camera = _pipeline(Path(tmp))

        played = chess.Board()
        played.push_san("e4")
        camera.show(played)

        result = pipe.capture_move()

        assert result["committed"], result
        assert result["san"] == "e4"
        assert result["frames"] == 3
        assert pipe.board.board_fen() == played.board_fen()
        assert pipe.board.turn == BLACK
        assert pipe.capture_jpeg() is not None     # the frame it was read from


def test_nothing_is_followed_between_presses():
    """The point of the mode: the board moves and the pipeline does not care."""
    with tempfile.TemporaryDirectory() as tmp:
        pipe, camera = _pipeline(Path(tmp))

        played = chess.Board()
        played.push_san("e4")
        camera.show(played)

        # However many frames go by, the game does not move on its own.
        for _ in range(12):
            pipe._ingest(camera.frame, camera.detections())
        assert pipe.board.board_fen() == chess.Board().board_fen()
        assert pipe._move_history == []

        assert pipe.capture_move()["san"] == "e4"


def test_a_nudged_grid_keeps_the_before_picture_until_the_press():
    """BoardLock re-commits the grid whenever the corners drift, and `reset()`
    clears the reference when it does. Between presses that reference is the
    only record of where the pieces started, so a nudge must not replace it
    with a picture of the move already played -- nor leave it empty.

    (Losing it does not always lose the move -- the piece detector alone often
    identifies one -- but it throws away the signal that disambiguates it.)
    """
    with tempfile.TemporaryDirectory() as tmp:
        pipe, camera = _pipeline(Path(tmp))
        before = pipe.tracker.reference_gray.copy()

        played = chess.Board()
        played.push_san("e4")
        camera.show(played)
        pipe._frame = camera.frame
        pipe._detections = camera.detections()

        pipe._on_board_moved()          # what BoardLock does on every commit

        assert np.array_equal(pipe.tracker.reference_gray, before)


def test_a_press_with_nothing_moved_reads_nothing():
    with tempfile.TemporaryDirectory() as tmp:
        pipe, _camera = _pipeline(Path(tmp))

        result = pipe.capture_move()

        assert not result["committed"]
        assert result["reason"] == "no move read"
        assert pipe.board.board_fen() == chess.Board().board_fen()
        assert pipe.clock.snapshot().turn == "white"       # the clock stayed put


def test_the_press_is_refused_until_the_board_is_locked():
    with tempfile.TemporaryDirectory() as tmp:
        pipe, _camera = _pipeline(Path(tmp))
        pipe.lock.release()

        result = pipe.capture_move()

        assert result == {"committed": False, "reason": "board not locked", "at": result["at"]}


if __name__ == "__main__":
    for name, test in sorted(dict(globals()).items()):
        if name.startswith("test_") and callable(test):
            test()
            print(f"ok  {name}")
