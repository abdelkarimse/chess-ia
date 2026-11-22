"""Keep the board located, by itself, for as long as the app is running.

Before this, finding the board was something the user did: press Auto-detect,
or click four corners. Whatever it found was then trusted forever -- including
a `board_corners.npz` written days ago, against a camera that has since been
nudged. A stale grid reads the wrong squares silently, and the move tracker
will happily invent moves from it.

So the board is now watched rather than set. One background thread, two very
different cadences:

* While locked, only *validate* -- `refine.board_fit` scores the quad we are
  already using in about 6ms, so twice a second costs nothing.
* Only when that score falls away do we pay for detection, which is 0.7-2.5s
  of OpenCV in the geometric pipeline.

The thread never blocks the frame loop, and it only ever touches the mapper
through `_commit`, which has a deadband: nudging the homography rebuilds the
warp and invalidates the tracker's reference image, so a stream of sub-pixel
corrections would quietly stop move detection. That is the subtlest way this
whole feature can break, and the deadband is what prevents it.
"""
from __future__ import annotations

import threading
import time
from collections import deque
from enum import Enum

import numpy as np

from ..config import LockConfig
from .refine import board_fit


class LockState(str, Enum):
    VERIFYING = "verifying"     # checking a calibration loaded from disk
    SEARCHING = "searching"     # no usable quad
    LOCKING = "locking"         # found one, collecting agreement
    LOCKED = "locked"
    LOST = "lost"               # was locked, validation failing, re-detecting
    MANUAL = "manual"           # the user placed the corners; hands off


STATUS = {
    LockState.VERIFYING: ("Checking the saved board position...", "info"),
    LockState.SEARCHING: ("Looking for the board...", "info"),
    LockState.LOCKING: ("Board found -- confirming...", "info"),
    LockState.LOCKED: ("Board locked.", "success"),
    LockState.LOST: ("Board moved -- re-locking...", "warning"),
    LockState.MANUAL: ("Manual corners.", "info"),
}


class BoardLock:
    """Owns the board's position. Nothing else writes `mapper.corners`."""

    def __init__(self, mapper, detector, config: LockConfig | None = None,
                 on_commit=None, on_state=None):
        self.config = config or LockConfig()
        self.mapper = mapper
        self.detector = detector
        self._on_commit = on_commit      # called after the mapper actually moves
        self._on_state = on_state        # called when the state changes

        self.state = LockState.SEARCHING
        self.fit = float("-inf")
        self.method = "none"
        self.last_locked_at: float | None = None

        self._history: deque = deque(maxlen=self.config.smoothing_window)
        self._candidates: list[np.ndarray] = []
        self._bad = 0
        self._failures = 0
        self._lock = threading.RLock()
        self._thread: threading.Thread | None = None
        self._running = False
        self._frame_source = None

        if self.mapper.is_calibrated:
            # Loaded from disk: plausible, but not yet evidence.
            self.state = LockState.VERIFYING

    # ------------------------------------------------------------- lifecycle
    def start(self, frame_source) -> None:
        """`frame_source()` returns the latest frame, or None."""
        if self._running or not self.config.enabled:
            return
        self._frame_source = frame_source
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="boardlock", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    # ----------------------------------------------------------------- state
    def _set_state(self, state: LockState) -> None:
        if state is self.state:
            return
        self.state = state
        if state is LockState.LOCKED:
            self.last_locked_at = time.time()
        if self._on_state is not None:
            self._on_state(state)

    def pin(self) -> None:
        """The user placed or dragged a corner: stop second-guessing them."""
        with self._lock:
            self._history.clear()
            self._candidates.clear()
            self._bad = 0
            self._set_state(LockState.MANUAL)

    def release(self) -> None:
        """Hand the board back to automatic tracking."""
        with self._lock:
            self._bad = 0
            self._failures = 0
            self._candidates.clear()
            self._set_state(LockState.SEARCHING)

    @property
    def is_locked(self) -> bool:
        return self.state in (LockState.LOCKED, LockState.MANUAL)

    def snapshot(self) -> dict:
        return {
            "state": self.state.value,
            "fit": None if not np.isfinite(self.fit) else round(float(self.fit), 3),
            "method": self.method,
            "last_locked_at": self.last_locked_at,
        }

    # ------------------------------------------------------------------ loop
    def _loop(self) -> None:
        while self._running:
            frame = None
            try:
                frame = self._frame_source()
            except Exception:
                frame = None
            if frame is None:
                time.sleep(0.1)
                continue

            try:
                delay = self._step(frame)
            except Exception as exc:        # a background thread must not die
                print(f"[lock] {type(exc).__name__}: {exc}")
                delay = self.config.detect_period_s
            time.sleep(delay)

    def _step(self, frame) -> float:
        cfg = self.config
        with self._lock:
            state = self.state

        if state is LockState.MANUAL:
            # Still report a score, but never act on it.
            if self.mapper.is_calibrated:
                self.fit = board_fit(frame, np.array(self.mapper.corners, np.float32))
            return cfg.validate_period_s

        if state is LockState.VERIFYING:
            return self._verify_warm_start(frame)

        if state is LockState.LOCKED:
            return self._validate(frame)

        return self._detect(frame)

    def _verify_warm_start(self, frame) -> float:
        """A calibration from disk is a hint, not a fact. Score it first."""
        cfg = self.config
        quad = np.array(self.mapper.corners, dtype=np.float32)
        self.fit = board_fit(frame, quad)
        with self._lock:
            if self.fit >= cfg.lock_fit:
                self.method = "saved"
                self._history.clear()
                self._history.append(quad)
                self._set_state(LockState.LOCKED)
                return cfg.validate_period_s
            # Keep drawing the old grid while we look for a better one, but
            # never delete the file: the user's calibration is theirs.
            self._set_state(LockState.SEARCHING)
        return 0.0

    def _validate(self, frame) -> float:
        cfg = self.config
        self.fit = board_fit(frame, np.array(self.mapper.corners, dtype=np.float32))
        with self._lock:
            if self.fit >= cfg.good_fit:
                self._bad = 0
            elif self.fit < cfg.lost_fit:
                self._bad += 1
                if self._bad >= cfg.bad_streak:
                    self._bad = 0
                    self._failures = 0
                    self._candidates.clear()
                    self._set_state(LockState.LOST)
        return cfg.validate_period_s

    def _detect(self, frame) -> float:
        cfg = self.config
        result = self.detector.detect(frame)
        if not result.found:
            self._failures += 1
            return min(cfg.detect_period_s * (2 ** self._failures), cfg.detect_backoff_max_s)

        quad = np.asarray(result.quad, dtype=np.float32).reshape(4, 2)
        score = board_fit(frame, quad)
        if score < cfg.good_fit:
            self._failures += 1
            return min(cfg.detect_period_s * (2 ** self._failures), cfg.detect_backoff_max_s)

        self._failures = 0
        self.method = result.method
        with self._lock:
            self._candidates.append(quad)
            agree = len(self._candidates) >= cfg.consensus and self._agree(self._candidates)
            if not agree:
                if len(self._candidates) > cfg.consensus:
                    self._candidates = [quad]
                self._set_state(LockState.LOCKING)
                return 0.0

            self._candidates.clear()
            self._history.clear()
            self._history.append(quad)
            self.fit = score
            self._commit(np.asarray(quad, dtype=np.float32), force=True)
            self._set_state(LockState.LOCKED)
        return cfg.validate_period_s

    def _agree(self, quads) -> bool:
        reference = quads[-1]
        return all(
            np.linalg.norm(np.asarray(q) - reference, axis=1).max() <= self.config.consensus_tol_px
            for q in quads[-self.config.consensus:]
        )

    def _commit(self, quad: np.ndarray, force: bool = False) -> None:
        """Move the mapper -- but only when it is worth the disruption.

        Rebuilding the homography invalidates the tracker's reference image,
        so a stream of sub-pixel corrections would keep resetting it and move
        detection would quietly stop firing.
        """
        current = np.array(self.mapper.corners, dtype=np.float32)
        if not force and current.shape == quad.shape:
            if np.linalg.norm(quad - current, axis=1).max() < self.config.commit_px:
                return
        self.mapper.set_corners([tuple(p) for p in quad])
        if self._on_commit is not None:
            self._on_commit()
