"""A two-sided chess clock with Fischer increment."""
from __future__ import annotations

import time
from dataclasses import dataclass

import chess

from ..config import ClockConfig


@dataclass
class ClockSnapshot:
    white_ms: int
    black_ms: int
    turn: str
    running: bool
    flagged: str | None


class ChessClock:
    def __init__(self, config: ClockConfig | None = None):
        self.config = config or ClockConfig()
        self.reset()

    def reset(self, base_seconds: int | None = None, increment_seconds: int | None = None) -> None:
        if base_seconds is not None:
            self._base = max(1, int(base_seconds))
        else:
            self._base = self.config.base_seconds
        if increment_seconds is not None:
            self._increment = max(0, int(increment_seconds))
        else:
            self._increment = self.config.increment_seconds

        self._remaining = {chess.WHITE: float(self._base), chess.BLACK: float(self._base)}
        self._turn = chess.WHITE
        self._running = False
        self._last_tick = time.monotonic()
        self._flagged: bool | None = None

    # ------------------------------------------------------------------ ticks
    def _accrue(self) -> None:
        now = time.monotonic()
        if self._running and self._flagged is None:
            elapsed = now - self._last_tick
            self._remaining[self._turn] = max(0.0, self._remaining[self._turn] - elapsed)
            if self._remaining[self._turn] <= 0.0:
                self._flagged = self._turn
                self._running = False
        self._last_tick = now

    # ---------------------------------------------------------------- control
    def start(self) -> None:
        self._accrue()
        if self._flagged is None:
            self._running = True

    def pause(self) -> None:
        self._accrue()
        self._running = False

    def toggle(self) -> None:
        self.pause() if self._running else self.start()

    def press(self, side: bool | None = None) -> None:
        """End the moving side's turn, add the increment, pass the clock over."""
        self._accrue()
        if self._flagged is not None:
            return
        self._remaining[self._turn] += self._increment
        self._turn = (not self._turn) if side is None else side
        self._running = True

    def set_turn(self, side: bool) -> None:
        self._accrue()
        self._turn = side

    # --------------------------------------------------------------- read-out
    def snapshot(self) -> ClockSnapshot:
        self._accrue()
        flagged = None
        if self._flagged is not None:
            flagged = "white" if self._flagged == chess.WHITE else "black"
        return ClockSnapshot(
            white_ms=int(self._remaining[chess.WHITE] * 1000),
            black_ms=int(self._remaining[chess.BLACK] * 1000),
            turn="white" if self._turn == chess.WHITE else "black",
            running=self._running,
            flagged=flagged,
        )
