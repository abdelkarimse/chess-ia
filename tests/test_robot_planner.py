"""A capture, a castle, an en passant and a promotion are not one piece
sliding between two squares. An arm told only "from -> to" would leave the
captured piece standing, abandon the rook, or lift the wrong pawn. Pin the
motions each one expands into.
"""
from __future__ import annotations

import sys
from pathlib import Path

import chess

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from chess_vision.game.robot import SimulatedArm, plan_move  # noqa: E402


def _steps(fen: str, uci: str) -> list[str]:
    board = chess.Board(fen)
    return [step.describe() for step in plan_move(chess.Move.from_uci(uci), board)]


def test_quiet_move_is_a_single_motion():
    assert _steps(chess.STARTING_FEN, "e2e4") == ["move pawn e2 -> e4"]


def test_capture_clears_the_target_square_first():
    steps = _steps(
        "rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2", "e4d5"
    )
    assert steps == ["remove pawn from d5", "move pawn e4 -> d5"]


def test_castling_moves_the_rook_too():
    steps = _steps(
        "rnbqk2r/pppp1ppp/5n2/4p3/1bB1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 1", "e1g1"
    )
    assert steps == ["move king e1 -> g1", "move rook h1 -> f1"]


def test_en_passant_lifts_the_pawn_beside_the_target():
    steps = _steps(
        "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3", "e5f6"
    )
    # f5, not the f6 square the pawn lands on.
    assert steps == ["remove pawn from f5", "move pawn e5 -> f6"]


def test_promotion_swaps_the_pawn_for_the_new_piece():
    steps = _steps(
        "rnbqkbnr/pppppp1P/8/8/8/8/PPPPP1PP/RNBQKBNR w KQkq - 0 1", "h7g8q"
    )
    assert steps == [
        "remove knight from g8",
        "move pawn h7 -> g8",
        "remove pawn from g8",
        "place queen on g8",
    ]


def test_simulated_arm_records_what_it_would_have_done():
    arm = SimulatedArm()
    board = chess.Board()
    assert arm.play(chess.Move.from_uci("e2e4"), board) == arm.history[0]
    assert len(arm.history) == 1
