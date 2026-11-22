"""The 90/270 rows of the rotation table transpose the board if they are
wrong, which looks almost right and is maddening to debug. Pin them."""
from __future__ import annotations

import sys
from pathlib import Path

import chess
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from chess_vision.board.mapper import BoardMapper  # noqa: E402

CORNERS = [(100, 60), (900, 90), (960, 640), (60, 600)]


def _mapper(tmp_path, rotation):
    # One file per rotation: `load()` deliberately lets a saved calibration
    # win over the constructor argument, so a shared path would silently
    # hand back whatever the previous mapper saved.
    mapper = BoardMapper(
        str(tmp_path / f"cal{rotation}.npz"), warp_size=800, rotation=rotation
    )
    mapper.set_corners(CORNERS)
    return mapper


def test_cell_roundtrip_all_rotations(tmp_path):
    for rotation in range(4):
        mapper = _mapper(tmp_path, rotation)
        cells = set()
        for square in chess.SQUARES:
            col, row = mapper._grid_cell(square)
            assert 0 <= col < 8 and 0 <= row < 8
            assert mapper._cell_square(col, row) == square
            cells.add((col, row))
        assert len(cells) == 64, f"rotation {rotation} is not a bijection"


def test_pixel_square_roundtrip_all_rotations(tmp_path):
    for rotation in range(4):
        mapper = _mapper(tmp_path, rotation)
        for square in chess.SQUARES:
            x, y = mapper.square_to_pixel(square)
            assert mapper.pixel_to_square(x, y) == square


def test_rotation_two_matches_legacy_black_at_bottom(tmp_path):
    """k=0 and k=2 must reproduce the old two-state behaviour exactly."""
    for rotation, expect in ((0, False), (2, True)):
        mapper = _mapper(tmp_path, rotation)
        assert mapper.black_at_bottom is expect
        for square in chess.SQUARES:
            f, r = chess.square_file(square), chess.square_rank(square)
            legacy = (7 - f, r) if expect else (f, 7 - r)
            assert mapper._grid_cell(square) == legacy


def test_rotation_is_a_quarter_turn(tmp_path):
    """Each step must rotate the grid, not transpose it."""
    previous = _mapper(tmp_path, 0)
    for rotation in range(1, 4):
        current = _mapper(tmp_path, rotation)
        for square in chess.SQUARES:
            col, row = previous._grid_cell(square)
            assert current._grid_cell(square) == (7 - row, col)
        previous = current


def test_corner_labels_name_real_squares(tmp_path):
    for rotation in range(4):
        mapper = _mapper(tmp_path, rotation)
        labels = mapper.corner_labels()
        assert len(set(labels)) == 4
        assert set(labels) <= {"a1", "a8", "h1", "h8"}


def test_legacy_calibration_file_still_loads(tmp_path):
    path = tmp_path / "old.npz"
    np.savez(path, corners=np.array(CORNERS), black_at_bottom=True)
    mapper = BoardMapper(str(path), warp_size=800)
    assert mapper.rotation == 2
    assert mapper.black_at_bottom is True
