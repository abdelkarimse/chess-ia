"""The engine as an opponent: Stockfish picks the move, an arm plays it.

The arm is kept behind `ArmDriver` on purpose. Choosing the move, keeping the
game legal and handing the clock back are the same whatever the hardware is,
so none of that belongs in a driver; a driver only has to turn one `chess.Move`
into motions. `SimulatedArm` is the driver used until real hardware arrives --
it performs nothing and records what it would have done.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import chess


@dataclass(frozen=True)
class ArmStep:
    """One motion. `to_square` is None when a piece leaves the board."""

    action: str
    piece: str
    from_square: str
    to_square: str | None = None

    def describe(self) -> str:
        if self.to_square is None:
            preposition = "on" if self.action == "place" else "from"
            return f"{self.action} {self.piece} {preposition} {self.from_square}"
        return f"{self.action} {self.piece} {self.from_square} -> {self.to_square}"


def plan_move(move: chess.Move, board: chess.Board) -> list[ArmStep]:
    """Break a move into the motions an arm has to make, in order.

    A capture has to clear the target square before anything lands on it, and
    castling is two pieces, not one -- an arm that only ever slid one piece
    between two squares would knock the board over on the first of either.
    `board` is the position *before* the move.
    """
    steps: list[ArmStep] = []
    mover = board.piece_at(move.from_square)
    if mover is None:
        return steps

    name = chess.piece_name(mover.piece_type)
    origin = chess.square_name(move.from_square)
    target = chess.square_name(move.to_square)

    if board.is_en_passant(move):
        captured_square = chess.square(
            chess.square_file(move.to_square), chess.square_rank(move.from_square)
        )
        steps.append(ArmStep("remove", "pawn", chess.square_name(captured_square)))
    else:
        captured = board.piece_at(move.to_square)
        if captured is not None:
            steps.append(
                ArmStep("remove", chess.piece_name(captured.piece_type), target)
            )

    steps.append(ArmStep("move", name, origin, target))

    if board.is_castling(move):
        rook_from, rook_to = _castling_rook(move, board)
        steps.append(
            ArmStep("move", "rook", chess.square_name(rook_from), chess.square_name(rook_to))
        )

    if move.promotion is not None:
        steps.append(ArmStep("remove", "pawn", target))
        steps.append(ArmStep("place", chess.piece_name(move.promotion), target))

    return steps


def _castling_rook(move: chess.Move, board: chess.Board) -> tuple[int, int]:
    rank = chess.square_rank(move.from_square)
    if chess.square_file(move.to_square) > chess.square_file(move.from_square):
        return chess.square(7, rank), chess.square(5, rank)
    return chess.square(0, rank), chess.square(3, rank)


@runtime_checkable
class ArmDriver(Protocol):
    """Whatever physically moves the pieces."""

    name: str

    def play(self, move: chess.Move, board: chess.Board) -> list[ArmStep]:
        """Execute `move` on the position `board`, and report the motions made."""
        ...


@dataclass
class SimulatedArm:
    """Driver for when there is no arm yet: plans the motions, performs none.

    The pieces do not actually move, so the camera still sees the position
    from before the engine replied. Read its moves off the Game view, not the
    board.
    """

    name: str = "simulated"
    history: list[list[ArmStep]] = field(default_factory=list)

    def play(self, move: chess.Move, board: chess.Board) -> list[ArmStep]:
        steps = plan_move(move, board)
        self.history.append(steps)
        return steps
