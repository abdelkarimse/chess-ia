"""Physical piece dimensions -- the one thing a plane homography cannot know.

Everything else about the board is recoverable from the image. How tall a king
is, is not: it is a property of the set sitting on the table. These numbers are
a standard Staunton tournament set, and they are expressed in millimetres so
the user has exactly one knob -- `square_mm` -- rather than twelve.

Scale matters more than it looks. A FIDE king is 95-102mm on a 50-65mm square,
so it stands about 1.7 squares tall, not 1.0. Guessing 1.0 would under-predict
the apex by 40%, which at a 30-degree camera elevation is roughly 0.7 squares
of error -- worse than not modelling height at all.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import chess
import numpy as np


@dataclass(frozen=True)
class PieceShape:
    height_mm: float
    base_diameter_mm: float


# Staunton tournament set, FIDE-compliant proportions.
PIECE_SHAPES: dict[int, PieceShape] = {
    chess.PAWN: PieceShape(47.0, 30.0),
    chess.ROOK: PieceShape(50.0, 32.0),
    chess.KNIGHT: PieceShape(60.0, 33.0),
    chess.BISHOP: PieceShape(70.0, 32.0),
    chess.QUEEN: PieceShape(85.0, 38.0),
    chess.KING: PieceShape(97.0, 41.0),
}

PIECE_TYPES: tuple[int, ...] = (
    chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING,
)


def shapes_in_squares(
    square_mm: float, overrides: dict[int, PieceShape] | None = None
) -> dict[int, tuple[float, float]]:
    """-> {piece_type: (height, base_radius)}, both in units of one square."""
    table = dict(PIECE_SHAPES)
    if overrides:
        table.update(overrides)
    scale = max(float(square_mm), 1.0)
    return {
        piece: (shape.height_mm / scale, 0.5 * shape.base_diameter_mm / scale)
        for piece, shape in table.items()
    }


def load_calibrated(path: str | None) -> dict[int, PieceShape] | None:
    """Measured dimensions written by tools/calibrate_piece_shapes.py, if any."""
    if not path or not os.path.exists(path):
        return None
    try:
        data = np.load(path)
        heights, diameters = data["height_mm"], data["base_diameter_mm"]
    except Exception:
        return None
    if len(heights) != len(PIECE_TYPES) or len(diameters) != len(PIECE_TYPES):
        return None
    return {
        piece: PieceShape(float(heights[i]), float(diameters[i]))
        for i, piece in enumerate(PIECE_TYPES)
    }
