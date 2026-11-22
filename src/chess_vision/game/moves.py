"""Turning a cloud of per-square observations into a legal position / move."""
from __future__ import annotations

import chess
import numpy as np

Observation = tuple[int, bool, float]


def score_board(board: chess.Board, observed: dict[int, Observation]) -> float:
    """How well a hypothetical position explains what the camera sees."""
    score = 0.0
    for square in chess.SQUARES:
        expected = board.piece_at(square)
        obs = observed.get(square)
        if expected is not None and obs is not None:
            if expected.color == obs[1]:
                score += 2.5 * obs[2]
                if expected.piece_type == obs[0]:
                    score += 1.0 * obs[2]
            else:
                score -= 2.0
        elif expected is None and obs is None:
            score += 2.0
        elif expected is not None and obs is None:
            score -= 1.5
    return score


def match_best_legal_move(
    board: chess.Board,
    observed: dict[int, Observation],
    square_diffs: np.ndarray,
    diff_threshold: float = 14.0,
    min_gain: float = 2.8,
) -> chess.Move | None:
    """Pick the legal move that best explains the new observation, or None."""
    base = score_board(board, observed)
    best_move: chess.Move | None = None
    best_gain = 0.0

    for move in board.legal_moves:
        from_obs = observed.get(move.from_square)
        to_obs = observed.get(move.to_square)

        vacated = from_obs is None or square_diffs[move.from_square] > diff_threshold
        if not vacated:
            continue
        if to_obs is None or to_obs[1] != board.turn:
            continue

        board.push(move)
        candidate = score_board(board, observed)
        board.pop()

        moved_pixels = (
            square_diffs[move.from_square] > diff_threshold - 2.0
            and square_diffs[move.to_square] > diff_threshold - 2.0
        )
        gain = (candidate - base) + (1.5 if moved_pixels else 0.0)
        if gain > best_gain:
            best_gain, best_move = gain, move

    return best_move if best_move is not None and best_gain >= min_gain else None


def build_board_from_detections(
    observed: dict[int, Observation], turn: bool = chess.WHITE
) -> chess.Board:
    """Assemble a *legal-enough* position from raw detections.

    Vision gives us a bag of pieces, not a game. This repairs the three things
    that stop python-chess and Stockfish from accepting it: pawns on the back
    rank, a missing or duplicated king, and a side already giving check when it
    is not its move.
    """
    board = chess.Board(None)
    board.turn = turn

    kings: dict[bool, list[tuple[float, int]]] = {chess.WHITE: [], chess.BLACK: []}
    for square, (piece_type, color, conf) in observed.items():
        if piece_type == chess.PAWN and chess.square_rank(square) in (0, 7):
            piece_type = chess.QUEEN
        if piece_type == chess.KING:
            kings[color].append((conf, square))
        board.set_piece_at(square, chess.Piece(piece_type, color))

    for color, fallbacks in ((chess.WHITE, (chess.E1, chess.D1)), (chess.BLACK, (chess.E8, chess.D8))):
        found = kings[color]
        if not found:
            target = next((s for s in fallbacks if board.piece_at(s) is None), fallbacks[0])
            board.set_piece_at(target, chess.Piece(chess.KING, color))
        elif len(found) > 1:
            found.sort(reverse=True)
            for _, square in found[1:]:
                board.set_piece_at(square, chess.Piece(chess.QUEEN, color))

    if board.status() & chess.STATUS_OPPOSITE_CHECK:
        opponent_king = board.king(not turn)
        if opponent_king is not None:
            for attacker in list(board.attackers(turn, opponent_king)):
                board.remove_piece_at(attacker)

    return board
