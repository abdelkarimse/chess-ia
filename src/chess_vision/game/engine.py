"""Stockfish advisor with a material-count fallback when no engine is present."""
from __future__ import annotations

import threading
import time
from dataclasses import asdict, dataclass

import chess
import chess.engine

from ..config import EngineConfig
from ..logging_config import get_logger

log = get_logger(__name__)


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
        if self.config.path:
            log.info("engine_configured", path=self.config.path, depth=self.config.depth,
                     multipv=self.config.multipv)
        else:
            log.warning(
                "engine_not_found",
                hint="no stockfish binary on PATH -- advice falls back to material counting",
            )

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
        except Exception as exc:
            # The one failure that silently turns every answer into a guess,
            # so it is logged loudly rather than printed into the void.
            log.error("engine_start_failed", path=self.config.path, error=str(exc))
            self._broken = True
        else:
            log.info("engine_started", path=self.config.path)
        return self._engine


    def top_moves(self, board: chess.Board, depth: int | None = None) -> list[MoveAdvice]:
        if not list(board.legal_moves):
            return []
        with self._lock:
            engine = self._ensure_engine()
            if engine is not None:
                wanted = depth or self.config.depth
                started = time.perf_counter()
                try:
                    advice = self._analyse(engine, board, wanted)
                except Exception as exc:
                    log.error("engine_analysis_failed", error=str(exc), depth=wanted)
                    self._shutdown_locked()
                else:
                    best = advice[0] if advice else None
                    log.info(
                        "engine_analysed",
                        source="stockfish",
                        elapsed_ms=round((time.perf_counter() - started) * 1000),
                        depth=wanted,
                        moves=len(advice),
                        best=None if best is None else best.san,
                        evaluation=None if best is None else best.evaluation,
                        fen=board.board_fen(),
                    )
                    return advice

        fallback = self._heuristic(board)
        best = fallback[0] if fallback else None
        log.warning(
            "engine_fallback_used",
            source="heuristic",
            reason="stockfish unavailable" if not self.available else "analysis failed",
            best=None if best is None else best.san,
        )
        return fallback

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


    def _shutdown_locked(self) -> None:
        if self._engine is not None:
            try:
                self._engine.quit()
            except Exception:
                pass
            self._engine = None

    def close(self) -> None:
        with self._lock:
            self._shutdown_locked()
