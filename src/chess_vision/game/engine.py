"""Stockfish advisor with a material-count fallback when no engine is present."""
from __future__ import annotations

import threading
from dataclasses import asdict, dataclass

import chess
import chess.engine

from ..config import EngineConfig


@dataclass
class MoveAdvice:
    uci: str
    san: str
    from_square: str
    to_square: str
    evaluation: str
    score_cp: int | None
    mate_in: int | None
    line: str

    def to_dict(self) -> dict:
        return asdict(self)


class EngineAdvisor:
    def __init__(self, config: EngineConfig | None = None):
        self.config = config or EngineConfig()
        self._engine: chess.engine.SimpleEngine | None = None
        self._lock = threading.Lock()
        self._broken = False

    @property
    def path(self) -> str | None:
        return self.config.path

    @property
    def available(self) -> bool:
        return bool(self.config.path) and not self._broken

    def _ensure_engine(self) -> chess.engine.SimpleEngine | None:
        if self._engine is not None or self._broken or not self.config.path:
            return self._engine
        try:
            self._engine = chess.engine.SimpleEngine.popen_uci(self.config.path)
        except Exception as exc:  # noqa: BLE001
            print(f"[engine] could not start {self.config.path}: {exc}")
            self._broken = True
        return self._engine

    # ------------------------------------------------------------------ query
    def top_moves(self, board: chess.Board, depth: int | None = None) -> list[MoveAdvice]:
        if not list(board.legal_moves):
            return []
        with self._lock:
            engine = self._ensure_engine()
            if engine is not None:
                try:
                    return self._analyse(engine, board, depth or self.config.depth)
                except Exception as exc:  # noqa: BLE001
                    print(f"[engine] analysis failed, falling back: {exc}")
                    self._shutdown_locked()
        return self._heuristic(board)

    def _analyse(
        self, engine: chess.engine.SimpleEngine, board: chess.Board, depth: int
    ) -> list[MoveAdvice]:
        infos = engine.analyse(
            board,
            chess.engine.Limit(depth=depth, time=self.config.timeout_s),
            multipv=self.config.multipv,
        )
        if isinstance(infos, dict):
            infos = [infos]

        advice: list[MoveAdvice] = []
        for info in infos:
            pv = info.get("pv") or []
            if not pv:
                continue
            advice.append(self._describe(board, pv, info.get("score")))
        return advice

    @staticmethod
    def _describe(board: chess.Board, pv, score) -> MoveAdvice:
        preview = board.copy()
        sans: list[str] = []
        for move in pv[:6]:
            if move not in preview.legal_moves:
                break
            sans.append(preview.san(move))
            preview.push(move)

        first = pv[0]
        score_cp: int | None = None
        mate_in: int | None = None
        evaluation = "0.00"
        if score is not None:
            relative = score.white() if board.turn == chess.WHITE else score.black()
            if relative.is_mate():
                mate_in = relative.mate()
                evaluation = f"M{mate_in}"
            else:
                score_cp = relative.score()
                evaluation = f"{(score_cp or 0) / 100.0:+.2f}"

        return MoveAdvice(
            uci=first.uci(),
            san=sans[0] if sans else first.uci(),
            from_square=chess.square_name(first.from_square),
            to_square=chess.square_name(first.to_square),
            evaluation=evaluation,
            score_cp=score_cp,
            mate_in=mate_in,
            line=" ".join(sans),
        )

    # --------------------------------------------------------------- fallback
    @staticmethod
    def _heuristic(board: chess.Board) -> list[MoveAdvice]:
        values = {
            chess.PAWN: 1.0, chess.KNIGHT: 3.0, chess.BISHOP: 3.2,
            chess.ROOK: 5.0, chess.QUEEN: 9.0, chess.KING: 100.0,
        }
        centre = {chess.D4, chess.E4, chess.D5, chess.E5}
        scored = []
        for move in board.legal_moves:
            san = board.san(move)
            captured = board.piece_at(move.to_square)
            gain = values.get(captured.piece_type, 0.0) if captured else 0.0
            if move.to_square in centre:
                gain += 0.35
            if board.gives_check(move):
                gain += 0.5
            scored.append((gain, move, san))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            MoveAdvice(
                uci=move.uci(),
                san=san,
                from_square=chess.square_name(move.from_square),
                to_square=chess.square_name(move.to_square),
                evaluation=f"{gain:+.2f}",
                score_cp=int(gain * 100),
                mate_in=None,
                line=san,
            )
            for gain, move, san in scored[:3]
        ]

    # ---------------------------------------------------------------- cleanup
    def _shutdown_locked(self) -> None:
        if self._engine is not None:
            try:
                self._engine.quit()
            except Exception:  # noqa: BLE001
                pass
            self._engine = None

    def close(self) -> None:
        with self._lock:
            self._shutdown_locked()
