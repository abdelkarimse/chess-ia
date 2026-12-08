# Implementation Plan: Chess Vision Architecture Refactor

## Overview

This plan covers four major workstreams:
1. **Enhance README.md** into a comprehensive architectural document
2. **Remove "realtime detection"** — eliminate continuous piece detection in the main loop while keeping BoardLock and on-demand `capture_move`
3. **Strip all comments** from source code (preserve docstrings for public APIs)
4. **Modularize architecture** with clear interfaces, independent testability, and a plugin pattern for detectors

The changes are interdependent: removing realtime detection simplifies the pipeline, which then makes modularization cleaner.

---

## Requirements

- [ ] Pipeline runs at full camera FPS (no idle_detect_hz throttling)
- [ ] BoardLock continues validating/re-locking on its own thread
- [ ] `capture_move()` remains the only way moves enter the game
- [ ] All inline comments removed; public API docstrings preserved
- [ ] Each module has a clear interface (Protocol/ABC) and can be unit-tested in isolation
- [ ] Detector plugins can be swapped without touching pipeline logic
- [ ] README covers architecture, data flow, design decisions, API contracts, config reference, deployment

---

## Architecture Changes

| File | Change Type | Description |
|------|-------------|-------------|
| `src/chess_vision/pipeline.py` | **Major refactor** | Remove `_should_detect`, `_last_detect_at`, idle detection logic; simplify `_loop` to grab→annotate→serve |
| `src/chess_vision/config.py` | **Remove fields** | Delete `CaptureConfig.idle_detect_hz` |
| `src/chess_vision/board/lock.py` | **Keep as-is** | BoardLock is essential and stays |
| `src/chess_vision/pieces/detector.py` | **Add Protocol** | Define `PieceDetectorProtocol` for plugin pattern |
| `src/chess_vision/board/detector.py` | **Add Protocol** | Define `BoardDetectorProtocol` for plugin pattern |
| `src/chess_vision/game/tracker.py` | **Add Protocol** | Define `TrackerProtocol` |
| `src/chess_vision/game/moves.py` | **Add Protocol** | Define `MoveMatcherProtocol` |
| `src/chess_vision/web/server.py` | **Minor** | Update type hints to use protocols |
| All `.py` files | **Comment strip** | Remove all `#` comments; keep `"""` docstrings |
| `README.md` | **Full rewrite** | Comprehensive architectural document |

---

## Implementation Steps

### Phase 1: Strip Comments (All Source Files)
*Do this first — it makes subsequent diffs cleaner and avoids merge conflicts on comment lines.*

1. **Strip comments from `src/chess_vision/pipeline.py`** (File: `src/chess_vision/pipeline.py`)
   - Action: Remove all `#` inline comments; preserve module docstring, class docstrings, method docstrings
   - Why: Clean slate for refactoring; comments often become stale
   - Dependencies: None
   - Risk: Low — mechanical transformation

2. **Strip comments from `src/chess_vision/config.py`** (File: `src/chess_vision/config.py`)
   - Action: Same as above
   - Dependencies: None
   - Risk: Low

3. **Strip comments from `src/chess_vision/board/lock.py`** (File: `src/chess_vision/board/lock.py`)
   - Action: Same as above
   - Dependencies: None
   - Risk: Low

4. **Strip comments from `src/chess_vision/web/server.py`** (File: `src/chess_vision/web/server.py`)
   - Action: Same as above
   - Dependencies: None
   - Risk: Low

5. **Strip comments from remaining modules** (Files: `src/chess_vision/board/detector.py`, `src/chess_vision/pieces/detector.py`, `src/chess_vision/pieces/assign.py`, `src/chess_vision/game/tracker.py`, `src/chess_vision/game/moves.py`, `src/chess_vision/board/mapper.py`, `src/chess_vision/board/pose.py`, `src/chess_vision/board/refine.py`, `src/chess_vision/board/geometry.py`, `src/chess_vision/board/slid.py`, `src/chess_vision/board/laps.py`, `src/chess_vision/board/cps.py`, `src/chess_vision/board/segmenter.py`, `src/chess_vision/pieces/shapes.py`, `src/chess_vision/pieces/labels.py`, `src/chess_vision/game/engine.py`, `src/chess_vision/game/clock.py`, `src/chess_vision/camera.py`, `src/chess_vision/cli.py`, `src/chess_vision/__main__.py`, `src/chess_vision/__init__.py`)
   - Action: Batch remove all `#` comments; preserve docstrings
   - Dependencies: None
   - Risk: Low

---

### Phase 2: Remove Realtime Detection Logic
*Target: `pipeline.py` and `config.py`*

6. **Remove `idle_detect_hz` from `CaptureConfig`** (File: `src/chess_vision/config.py`)
   - Action: Delete the `idle_detect_hz: float = 2.0` field and its docstring comment
   - Why: This config drove the throttling logic we're removing
   - Dependencies: Step 1 (comments stripped)
   - Risk: Low — single field removal

7. **Remove `_should_detect` method** (File: `src/chess_vision/pipeline.py`)
   - Action: Delete the entire `_should_detect` method (lines 221-234)
   - Why: This was the gate that skipped detector on most frames
   - Dependencies: Step 6
   - Risk: Low

8. **Remove `_last_detect_at` field and initialization** (File: `src/chess_vision/pipeline.py`)
   - Action: Delete `self._last_detect_at = 0.0` from `__init__` (line 134) and `self._last_detect_at = now` from `_loop` (line 214)
   - Why: No longer tracking when detector last ran
   - Dependencies: Step 7
   - Risk: Low

9. **Simplify `_loop` to run detector every frame** (File: `src/chess_vision/pipeline.py`)
   - Action: Replace lines 193-219 with simplified loop:
     ```python
     def _loop(self) -> None:
         last_seq = -1
         previous = time.perf_counter()
         while self._running:
             ok, frame, seq = self._camera.read()
             if not ok or frame is None or seq == last_seq:
                 time.sleep(0.002)
                 continue
             last_seq = seq

             started = time.perf_counter()
             detections = self.piece_detector.detect(frame, conf=self.conf_threshold)
             now = time.perf_counter()

             with self._lock:
                 self._frame = frame
                 self._detections = detections
                 self._ingest(frame, detections)
                 instant = 1.0 / max(now - previous, 1e-6)
                 self._fps = instant if self._fps <= 0 else 0.85 * self._fps + 0.15 * instant
                 self._frame_index += 1
             previous = now
     ```
   - Why: Detector now runs on every frame; `_ingest` already handles `None` detections gracefully (but we no longer pass `None`)
   - Dependencies: Steps 7, 8
   - Risk: Medium — changes frame processing cadence; verify FPS doesn't tank

10. **Remove `_capturing` guard from `_loop`** (File: `src/chess_vision/pipeline.py`)
    - Action: The `_capturing` flag was checked in `_should_detect`; now that `_should_detect` is gone, the flag is only used in `capture_move`. Keep `_capturing` for `capture_move` but remove any reference in `_loop`.
    - Dependencies: Step 9
    - Risk: Low

---

### Phase 3: Define Protocols (Plugin/Interface Layer)
*Create `src/chess_vision/interfaces.py` as the single source of truth for module contracts.*

11. **Create `src/chess_vision/interfaces.py`** (File: `src/chess_vision/interfaces.py` — **new file**)
    - Action: Define Protocol classes for each swappable component:
      ```python
      from __future__ import annotations
      from typing import Protocol
      import chess
      import numpy as np
      from .pieces.detector import PieceDetection
      from .board.detector import DetectionResult
      from .game.tracker import Observation
      from .config import Settings
      ```

      - `PieceDetectorProtocol`:
        - `detect(frame: np.ndarray, conf: float | None) -> list[PieceDetection]`
        - `warmup() -> None`
      - `BoardDetectorProtocol`:
        - `detect(frame: np.ndarray, piece_points: list | None) -> DetectionResult`
      - `TrackerProtocol`:
        - `reset() -> None`
        - `capture_reference(warped: np.ndarray | None) -> None`
        - `update(observations: dict[int, Observation], board: chess.Board) -> None`
        - `stable_squares() -> dict[int, Observation]`
        - `square_differences(warped: np.ndarray | None, grid_cell) -> np.ndarray`
      - `MoveMatcherProtocol`:
        - `match_best_legal_move(board: chess.Board, observed: dict[int, Observation], square_diffs: np.ndarray, diff_threshold: float, min_gain: float) -> chess.Move | None`
        - `score_board(board: chess.Board, observed: dict[int, Observation]) -> float`
        - `build_board_from_detections(observed: dict[int, Observation], turn: bool) -> chess.Board`
      - `BoardMapperProtocol`:
        - `is_calibrated: bool`
        - `ensure_pose(frame_shape, shapes) -> bool`
        - `warp_board(frame) -> np.ndarray | None`
        - `pixel_to_square(x, y) -> chess.Square | None`
        - `projections` property
        - `corners`, `rotation`, `cell_px`, `M`, `M_inv`
        - `set_corners`, `add_corner`, `move_corner`, `rotate`, `reset`
        - `grid_polylines`, `corner_labels`, `draw_overlay`
      - `BoardLockProtocol`:
        - `start(frame_source) -> None`
        - `stop() -> None`
        - `pin(), release()`
        - `is_locked: bool`
        - `snapshot() -> dict`
        - `state` property (LockState)
      - `EngineProtocol`:
        - `top_moves(board: chess.Board, depth: int | None) -> list[EngineAdvice]`
        - `close() -> None`
      - `ClockProtocol`:
        - `snapshot() -> ClockSnapshot`
        - `start(), pause(), press(), reset(...)`

    - Why: Single contract file enables dependency injection and testing with fakes
    - Dependencies: Phase 1 complete (clean source)
    - Risk: Medium — must match existing implementations exactly

12. **Update `PieceDetector` to implement `PieceDetectorProtocol`** (File: `src/chess_vision/pieces/detector.py`)
    - Action: Add `from ..interfaces import PieceDetectorProtocol` and verify structural compliance (no code change needed — Protocol is structural)
    - Why: Makes conformance explicit for readers
    - Dependencies: Step 11
    - Risk: Low

13. **Update `ChessboardDetector` to implement `BoardDetectorProtocol`** (File: `src/chess_vision/board/detector.py`)
    - Action: Import and verify
    - Dependencies: Step 11
    - Risk: Low

14. **Update `BoardStateTracker` to implement `TrackerProtocol`** (File: `src/chess_vision/game/tracker.py`)
    - Action: Import and verify
    - Dependencies: Step 11
    - Risk: Low

15. **Update `moves.py` functions to match `MoveMatcherProtocol`** (File: `src/chess_vision/game/moves.py`)
    - Action: Functions already match; add protocol import for documentation
    - Dependencies: Step 11
    - Risk: Low

16. **Update `BoardMapper` to implement `BoardMapperProtocol`** (File: `src/chess_vision/board/mapper.py`)
    - Action: Import and verify
    - Dependencies: Step 11
    - Risk: Low

17. **Update `BoardLock` to implement `BoardLockProtocol`** (File: `src/chess_vision/board/lock.py`)
    - Action: Import `LockState` from lock module; verify
    - Dependencies: Step 11
    - Risk: Low

---

### Phase 4: Refactor Pipeline for Dependency Injection
*Make `VisionPipeline` accept detector/tracker/lock instances rather than constructing them.*

18. **Modify `VisionPipeline.__init__` to accept optional components** (File: `src/chess_vision/pipeline.py`)
    - Action: Change signature to:
      ```python
      def __init__(
          self,
          settings: Settings | None = None,
          camera=None,
          autostart: bool = True,
          piece_detector: PieceDetectorProtocol | None = None,
          board_detector: BoardDetectorProtocol | None = None,
          board_lock: BoardLockProtocol | None = None,
          tracker: TrackerProtocol | None = None,
          mapper: BoardMapperProtocol | None = None,
      ):
      ```
    - Inside, construct defaults only if not provided:
      ```python
      self.piece_detector = piece_detector or PieceDetector(self.settings.pieces)
      self.board_detector = board_detector or ChessboardDetector(self.settings.detector)
      self.mapper = mapper or BoardMapper(...)
      self.tracker = tracker or BoardStateTracker(...)
      self.lock = board_lock or BoardLock(...)
      ```
    - Why: Enables testing with fakes; enables plugin pattern
    - Dependencies: Steps 11-17
    - Risk: Medium — changes construction logic; verify all paths still work

19. **Update `create_app` in `server.py` to pass pipeline** (File: `src/chess_vision/web/server.py`)
    - Action: No change needed — `create_app` already accepts optional `pipeline` parameter
    - Why: Confirms DI works at entry point
    - Dependencies: Step 18
    - Risk: Low

---

### Phase 5: Enhance README.md (Comprehensive Architecture Doc)
*Can be done in parallel with Phases 1-4; no code dependency.*

20. **Rewrite `README.md`** (File: `README.md`)
    - Action: Replace with comprehensive document covering:
      - **System Overview** — one-paragraph summary + ASCII architecture diagram
      - **Module Boundaries** — table of modules, responsibilities, interfaces
      - **Data Flow Diagrams** — text-based (Mermaid or ASCII):
        - Frame loop: Camera → Pipeline → PieceDetector → Mapper → Tracker → Annotated Frame
        - BoardLock: Camera → BoardLock → Detector → Mapper (separate thread)
        - Press flow: `/api/game/capture` → `capture_move` → `_vote_over_frames` → `match_best_legal_move` → Board.push
      - **Key Design Decisions & Trade-offs** — table:
        | Decision | Rationale | Trade-off |
        |---|---|---|
        | On-demand move reading (press) | No drift between moves; clock press is deliberate act | Requires user to press clock |
        | Continuous board validation | Catches camera bumps instantly | Extra thread + CPU |
        | Global assignment (lapjv) | No two pieces on same square | Requires pose estimation |
        | EMA smoothing | Stable squares from flickering detector | Adds latency (~3 frames) |
      - **API Contracts** — table of all HTTP/WS endpoints with request/response schemas
      - **Configuration Reference** — every `Settings` field with type, default, description, valid range
      - **Deployment Guide** — Dockerfile, systemd service, environment variables, model placement, GPU/CPU notes
      - **Testing Strategy** — unit (per module with fakes), integration (pipeline with real camera replay), E2E (Playwright against running server)
    - Why: Single source of truth for architecture; onboards new contributors
    - Dependencies: None (can start anytime)
    - Risk: Low — documentation only

---

### Phase 6: Verify & Test

21. **Run unit tests** (Command: `pytest tests/ -v`)
    - Action: Execute existing test suite; ensure no regressions
    - Why: Validates Phases 1-4
    - Dependencies: All prior steps
    - Risk: High if tests break — fix before proceeding

22. **Manual smoke test** (Command: `uv run chess-vision web --source photo.jpg`)
    - Action: Start server with a still image; verify:
      - Stream loads at `/stream.mjpg`
      - WebSocket pushes state at `/ws`
      - Board auto-detects or manual corners work
      - Press & read captures a move
      - FPS is reasonable (no idle_detect_hz throttling)
    - Why: End-to-end validation
    - Dependencies: Step 21
    - Risk: Medium — integration issues may surface

23. **Verify comment stripping** (Command: `grep -r "#" src/chess_vision/ --include="*.py" | grep -v '^#\|"""\|# type:' | head -20`)
    - Action: Confirm no inline `#` comments remain (except shebang, type ignores, docstring-adjacent)
    - Why: Completeness check for Phase 1
    - Dependencies: Phase 1
    - Risk: Low

---

## Testing Strategy

### Unit Tests (per module, with fakes via Protocols)
- `test_piece_detector.py` — fake `PieceDetectorProtocol` returning known detections
- `test_board_detector.py` — fake `BoardDetectorProtocol` returning known quads
- `test_tracker.py` — fake `TrackerProtocol` with controlled EMA
- `test_moves.py` — pure function tests (already exist)
- `test_mapper.py` — fake `BoardMapperProtocol` with fixed homography
- `test_lock.py` — fake `BoardLockProtocol` with controlled state transitions

### Integration Tests
- `test_pipeline.py` — real `VisionPipeline` with fake camera (replay stills), verify snapshot structure
- `test_capture_move.py` — real `capture_move` flow with synthetic frames

### E2E Tests (Playwright)
- Page loads, stream renders, WebSocket connects
- Auto-detect finds board
- Press & read commits a move
- Clock starts/pauses/resets
- Analysis returns engine moves

---

## Risks & Mitigations

| Risk | Likelihood | Impact | Mitigation |
|------|------------|--------|------------|
| Removing `idle_detect_hz` causes FPS drop | Medium | High | YOLO on CPU at 800px is ~30ms; at 30 FPS that's 90% CPU. If too slow, add optional `max_detect_hz` config with default 0 (unlimited) but allow user to cap. |
| Protocol definitions drift from implementations | Low | Medium | Add `runtime_checkable` protocols and a test that verifies each concrete class passes `isinstance(obj, Protocol)` |
| Comment stripping removes something important | Low | Low | Keep docstrings; only strip `#` lines. Use regex `^\s*#` not in string literal. |
| DI breaks `create_app` lifespan | Low | Medium | `create_app` already accepts `pipeline` parameter; verify in smoke test |
| README becomes outdated | Medium | Low | Add "Last updated" date; link to `config.py` as source of truth for config reference |

---

## Success Criteria

- [ ] `grep -r "idle_detect_hz" src/` returns nothing
- [ ] `grep -r "_should_detect\|_last_detect_at" src/` returns nothing
- [ ] `grep -r "^[^#]*#" src/chess_vision/ --include="*.py" | grep -v '"""\|# type:'` returns only shebang/type-ignore lines
- [ ] `src/chess_vision/interfaces.py` exists and all 8 protocols defined
- [ ] `VisionPipeline.__init__` accepts all 5 optional component parameters
- [ ] `pytest tests/ -v` passes (all existing tests)
- [ ] Manual smoke test: server starts, stream works, press captures move
- [ ] `README.md` contains all 7 required sections (Overview, Modules, Data Flow, Decisions, API, Config, Deployment)
- [ ] No `console.log` / `print` debugging statements in production code paths

---

## Execution Order Summary

```
Phase 1 (Comment Strip):     Steps 1-5      →  All .py files clean
Phase 2 (Realtime Removal):  Steps 6-10     →  Pipeline runs detector every frame
Phase 3 (Protocols):         Steps 11-17    →  Interface contracts defined
Phase 4 (DI Refactor):       Steps 18-19    →  Pipeline accepts injected components
Phase 5 (README):            Step 20        →  Architecture doc complete (parallel)
Phase 6 (Verify):            Steps 21-23    →  All tests pass, smoke test green
```

Each step is independently verifiable. Commit after each phase (user will commit).