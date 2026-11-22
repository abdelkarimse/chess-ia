"""Game state: temporal tracking, move matching, engine advice, and the clock."""
from .clock import ChessClock, ClockSnapshot
from .engine import EngineAdvisor, MoveAdvice
from .moves import build_board_from_detections, match_best_legal_move, score_board
from .tracker import BoardStateTracker

__all__ = [
    "ChessClock",
    "ClockSnapshot",
    "EngineAdvisor",
    "MoveAdvice",
    "BoardStateTracker",
    "build_board_from_detections",
    "match_best_legal_move",
    "score_board",
]
