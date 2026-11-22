"""The vision pipeline: one background loop, one observable state.

The web front-end drives this object and nothing else. It owns the camera, the
detectors, the tracked game and the clock, and it exposes a plain-dictionary
snapshot that a JSON API can serialise directly.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

import chess
import cv2
import numpy as np

from .board import BoardMapper, ChessboardDetector
from .board.lock import BoardLock, LockState, STATUS
from .camera import open_camera
from .config import Settings
from .game import (
    BoardStateTracker,
    ChessClock,
    EngineAdvisor,
    build_board_from_detections,
    match_best_legal_move,
)
from .pieces import PieceDetector
from .pieces.assign import assign_squares
from .pieces.shapes import load_calibrated, shapes_in_squares

HOLD_SECONDS = 0.95


@dataclass
class PipelineStatus:
    message: str = "Starting up..."
    kind: str = "info"  # info | success | warning
    updated_at: float = field(default_factory=time.time)


class VisionPipeline:
    def __init__(self, settings: Settings | None = None, camera=None, autostart: bool = True):
        self.settings = settings or Settings()

        self.piece_detector = PieceDetector(self.settings.pieces)
        self.board_detector = ChessboardDetector(self.settings.detector)
        self.mapper = BoardMapper(
            self.settings.calibration_file, warp_size=self.settings.warp_size
        )
        self.tracker = BoardStateTracker(self.settings.tracker, warp_size=self.settings.warp_size)
        self.lock = BoardLock(
            self.mapper, self.board_detector, self.settings.lock,
            on_commit=self._on_board_moved, on_state=self._on_lock_state,
        )
        self.engine = EngineAdvisor(self.settings.engine)
        self.clock = ChessClock(self.settings.clock)
        self.board = chess.Board()

        self.piece_shapes = shapes_in_squares(
            self.settings.shapes.square_mm,
            load_calibrated(self.settings.shapes.calibration_file),
        )
        self.conf_threshold = self.settings.pieces.conf
        self.auto_move_detection = True
        message, kind = STATUS[self.lock.state]
        self.status = PipelineStatus(message, kind)

        self._camera = camera
        self._lock = threading.RLock()
        self._thread: threading.Thread | None = None
        self._running = False
        self._detecting = False

        self._frame: np.ndarray | None = None          # raw, un-annotated
        self._annotated: np.ndarray | None = None
        self._warped: np.ndarray | None = None
        self._detections: list = []
        self._observed: dict[int, tuple] = {}
        self._fps = 0.0
        self._frame_index = 0
        self._candidate_move: chess.Move | None = None
        self._candidate_since = 0.0
        self._last_move_san: str | None = None
        self._move_history: list[str] = []
        self._advice: dict = {"white": [], "black": [], "fen": None, "at": None}
        self._assignments: list = []

        self.piece_detector.warmup()
        if autostart:
            self.start()

    # --------------------------------------------------------------- lifetime
    def start(self) -> None:
        if self._running:
            return
        if self._camera is None:
            self._camera = open_camera(self.settings.camera)
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="pipeline", daemon=True)
        self._thread.start()
        self.lock.start(self._latest_frame)

    def _latest_frame(self):
        with self._lock:
            return None if self._frame is None else self._frame.copy()

    def _on_board_moved(self) -> None:
        """The lock moved the grid. Re-seed everything keyed to the old warp."""
        with self._lock:
            frame = self._frame
            if frame is not None:
                self.mapper.ensure_pose(frame.shape[:2], self.piece_shapes)
                rotation = self.mapper.infer_rotation(
                    [(d.base_x, d.base_y, d.color == chess.WHITE, d.conf) for d in self._detections]
                )
                if rotation is not None and rotation != self.mapper.rotation:
                    self.mapper.set_corners(self.mapper.corners, rotation)
                    self.mapper.ensure_pose(frame.shape[:2], self.piece_shapes)
            self.tracker.reset()
            # Never wipe the reference mid-move: that is what move detection
            # is comparing against, and losing it drops the move.
            if self._candidate_move is None:
                self.tracker.capture_reference(self.mapper.warp_board(frame))

    def _on_lock_state(self, state) -> None:
        message, kind = STATUS[state]
        self._set_status(message, kind)

    def stop(self) -> None:
        self._running = False
        self.lock.stop()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self._camera is not None:
            self._camera.release()
        self.engine.close()

    # ------------------------------------------------------------- main loop
    def _loop(self) -> None:
        last_seq = -1
        previous = time.perf_counter()
        while self._running:
            ok, frame, seq = self._camera.read()
            if not ok or frame is None or seq == last_seq:
                time.sleep(0.002)
                continue
            last_seq = seq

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

    def _observations_legacy(self, detections: list) -> dict[int, tuple]:
        """Plane-only fallback: one lifted point per box, most confident wins."""
        observations: dict[int, tuple] = {}
        for d in detections:
            square = self.mapper.pixel_to_square(d.base_x, d.base_y)
            if square is None:
                continue
            if square not in observations or d.conf > observations[square][2]:
                observations[square] = (d.piece_type, d.color, d.conf)
        return observations

    def _observations_from(self, detections: list) -> dict[int, tuple]:
        """Collapse detections onto squares.

        With a usable camera pose this is a global assignment over all 64
        squares, so two pieces can never claim one square and a detection
        nothing supports is dropped rather than overwriting something real.
        Without one, it falls back to the old per-detection mapping.
        """
        projections = self.mapper.projections
        if not self.settings.assign.enabled or projections is None:
            return self._observations_legacy(detections)

        assignments = assign_squares(
            detections, projections, self.settings.assign, self.board
        )
        observations: dict[int, tuple] = {}
        for d, a in zip(detections, assignments):
            if a.square is None:
                continue
            # Fold geometric plausibility into the confidence, so a dubious
            # placement is already demoted everywhere downstream -- the EMA
            # tracker, move matching and the king tiebreak in moves.py all
            # read this number and none of them need to change.
            observations[a.square] = (d.piece_type, d.color, d.conf * a.fit)
        self._assignments = assignments
        return observations

    def _ingest(self, frame: np.ndarray, detections: list) -> None:
        """Runs under the lock: map detections to squares, smooth, follow the game."""
        self.mapper.ensure_pose(frame.shape[:2], self.piece_shapes)
        frame_observations = self._observations_from(detections)

        warped = self.mapper.warp_board(frame)
        self._warped = warped
        if self.mapper.is_calibrated and self.tracker.reference_gray is None:
            self.tracker.capture_reference(warped)

        self.tracker.update(frame_observations, self.board)
        stable = self.tracker.stable_squares()
        self._observed = stable if len(stable) >= len(frame_observations) else frame_observations

        # A bumped camera must not be able to inject a phantom move: while
        # the lock is unsure, keep showing the grid but stop following.
        if self.auto_move_detection and self.mapper.is_calibrated and self.lock.is_locked:
            self._follow_game(warped)

        self._annotated = self._render(frame, detections)

    def _follow_game(self, warped: np.ndarray | None) -> None:
        diffs = self.tracker.square_differences(warped, self.mapper._grid_cell)
        move = match_best_legal_move(
            self.board, self._observed, diffs,
            diff_threshold=self.settings.tracker.square_diff_threshold,
        )
        now = time.monotonic()
        if move is None:
            self._candidate_move = None
            return

        if move != self._candidate_move:
            self._candidate_move, self._candidate_since = move, now
            return

        if now - self._candidate_since >= HOLD_SECONDS:
            san = self.board.san(move)
            self.board.push(move)
            self._move_history.append(san)
            self._last_move_san = san
            self._candidate_move = None
            self.tracker.capture_reference(warped)
            # Only pass the clock over when it is actually ticking: a chrono the
            # user stopped stays stopped until they press again.
            if self.clock.snapshot().running:
                self.clock.press(self.board.turn)
            else:
                self.clock.set_turn(self.board.turn)
            self._set_status(f"Move played: {san}", "success")

    # ---------------------------------------------------------------- drawing
    def _render(self, frame: np.ndarray, detections: list) -> np.ndarray:
        canvas = frame.copy()
        for d in detections:
            color = (255, 214, 102) if d.color == chess.WHITE else (90, 140, 255)
            cv2.rectangle(canvas, (d.x1, d.y1), (d.x2, d.y2), color, 2, cv2.LINE_AA)
            cv2.circle(canvas, (d.base_x, d.base_y), 4, (60, 60, 255), -1, cv2.LINE_AA)
            square = self.mapper.pixel_to_square(d.base_x, d.base_y)
            if square is not None:
                label = f"{d.symbol} {chess.square_name(square)}"
                cv2.putText(
                    canvas, label, (d.x1, max(d.y1 - 6, 16)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.46, color, 2, cv2.LINE_AA,
                )
        return self.mapper.draw_overlay(canvas)

    # ------------------------------------------------------------------ reads
    @property
    def frame_index(self) -> int:
        return self._frame_index

    def jpeg(self, quality: int | None = None) -> bytes | None:
        with self._lock:
            canvas = self._annotated if self._annotated is not None else self._frame
            if canvas is None:
                return None
            canvas = canvas.copy()

        max_width = self.settings.camera.stream_max_width
        if canvas.shape[1] > max_width:
            scale = max_width / canvas.shape[1]
            canvas = cv2.resize(canvas, (max_width, int(canvas.shape[0] * scale)))

        quality = quality or self.settings.camera.jpeg_quality
        ok, buffer = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        return buffer.tobytes() if ok else None

    def observed_fen(self) -> str:
        with self._lock:
            observed = dict(self._observed)
        return build_board_from_detections(observed, chess.WHITE).board_fen()

    def snapshot(self) -> dict:
        with self._lock:
            observed = dict(self._observed)
            frame_shape = None if self._frame is None else self._frame.shape[:2]
            clock = self.clock.snapshot()
            state = {
                "fps": round(self._fps, 1),
                "frame_index": self._frame_index,
                "detections": len(self._detections),
                "pieces": [
                    {
                        "square": chess.square_name(square),
                        "symbol": chess.Piece(piece_type, color).symbol(),
                        "confidence": round(conf, 3),
                    }
                    for square, (piece_type, color, conf) in sorted(observed.items())
                ],
                "board": {
                    "calibrated": self.mapper.is_calibrated,
                    "corners": [list(c) for c in self.mapper.corners],
                    "corner_labels": self.mapper.corner_labels(),
                    "grid": self.mapper.grid_polylines(),
                    "black_at_bottom": self.mapper.black_at_bottom,
                    "rotation": self.mapper.rotation,
                    "detecting": self._detecting,
                    "lock": self.lock.snapshot(),
                    "pose": (
                        None if self.mapper.pose is None
                        else {
                            "elevation_deg": round(self.mapper.pose.elevation_deg, 1),
                            "focal_recovered": self.mapper.pose.focal_recovered,
                            "reprojection_px": round(self.mapper.pose.reprojection_px, 2),
                        }
                    ),
                },
                "frame": {
                    "width": None if frame_shape is None else int(frame_shape[1]),
                    "height": None if frame_shape is None else int(frame_shape[0]),
                },
                "game": {
                    "fen": self.board.fen(),
                    "observed_fen": build_board_from_detections(observed, chess.WHITE).board_fen(),
                    "turn": "white" if self.board.turn == chess.WHITE else "black",
                    "last_move": self._last_move_san,
                    "history": self._move_history[-12:],
                    "check": self.board.is_check(),
                    "outcome": (
                        self.board.outcome().result() if self.board.outcome() else None
                    ),
                    "auto_move_detection": self.auto_move_detection,
                },
                "clock": {
                    "white_ms": clock.white_ms,
                    "black_ms": clock.black_ms,
                    "turn": clock.turn,
                    "running": clock.running,
                    "flagged": clock.flagged,
                },
                "advice": self._advice,
                "status": {
                    "message": self.status.message,
                    "kind": self.status.kind,
                },
                "settings": {
                    "confidence": round(self.conf_threshold, 2),
                    "engine": self.engine.path,
                    "model": self.settings.pieces.model_path,
                    "source": self.settings.camera.source,
                },
            }
        return state

    # --------------------------------------------------------------- commands
    def _set_status(self, message: str, kind: str = "info") -> None:
        self.status = PipelineStatus(message, kind)

    def auto_calibrate(self) -> dict:
        with self._lock:
            frame = None if self._frame is None else self._frame.copy()
            points = [(d.base_x, d.base_y, d.color == chess.WHITE, d.conf) for d in self._detections]
            self._detecting = True

        if frame is None:
            with self._lock:
                self._detecting = False
            self._set_status("No camera frame yet.", "warning")
            return {"found": False, "reason": "no frame"}

        try:
            result = self.board_detector.detect(frame, points)
        finally:
            with self._lock:
                self._detecting = False

        if not result.found:
            self._set_status(
                "Board not found. Try better lighting, or click the four corners.", "warning"
            )
            return {"found": False, "stages": [s.__dict__ for s in result.stages]}

        with self._lock:
            self.mapper.set_corners(result.as_corner_list())
            # Winding first (it needs the pose), then which way round the
            # board is, from the pieces we can already see.
            self.mapper.ensure_pose(frame.shape[:2], self.piece_shapes)
            rotation = self.mapper.infer_rotation(points)
            if rotation is None:
                rotation = 2 if result.black_at_bottom else 0
            self.mapper.set_corners(self.mapper.corners, rotation)
            self.mapper.ensure_pose(frame.shape[:2], self.piece_shapes)
            self.tracker.reset()
            self.tracker.capture_reference(self.mapper.warp_board(frame))

        self._set_status(
            f"Board locked via {result.method} in {result.elapsed_s:.1f}s "
            f"({len(result.stages)} stage{'s' if len(result.stages) != 1 else ''}).",
            "success",
        )
        return {
            "found": True,
            "corners": result.as_corner_list(),
            "method": result.method,
            "rotation": self.mapper.rotation,
            "elapsed_s": round(result.elapsed_s, 2),
            "stages": [s.__dict__ for s in result.stages],
        }

    def add_corner(self, x: float, y: float) -> dict:
        with self._lock:
            count = self.mapper.add_corner(x, y)
            self.lock.pin()
            if count == 4:
                self.tracker.reset()
                self.tracker.capture_reference(self.mapper.warp_board(self._frame))
        if count == 4:
            self._set_status("Corners set manually. Board locked.", "success")
        else:
            self._set_status(f"Corner {count} of 4 placed.", "info")
        return {"corners": [list(c) for c in self.mapper.corners], "count": count}

    def move_corner(self, index: int, x: float, y: float, persist: bool = True) -> dict:
        with self._lock:
            self.mapper.move_corner(index, x, y, persist=persist)
            self.lock.pin()
            if persist and self.mapper.is_calibrated:
                self.tracker.reset()
                self.tracker.capture_reference(self.mapper.warp_board(self._frame))
        return {"corners": [list(c) for c in self.mapper.corners]}

    def clear_calibration(self) -> dict:
        with self._lock:
            self.mapper.reset()
            self.tracker.reset()
        self.lock.release()
        self._set_status("Calibration cleared.", "info")
        return {"calibrated": False}

    def rotate_board(self, quarter_turns: int = 1) -> dict:
        with self._lock:
            rotation = self.mapper.rotate(quarter_turns)
            self.tracker.reset()
        labels = self.mapper.corner_labels()
        self._set_status(f"Board rotated: {labels[3]} nearest the camera.", "info")
        return {"rotation": rotation, "corner_labels": labels}

    def flip_orientation(self) -> dict:
        """The old Flip control: half a turn."""
        return self.rotate_board(2)

    def reset_game(self) -> dict:
        with self._lock:
            self.board.reset()
            self.tracker.reset()
            self.tracker.capture_reference(self._warped)
            self._move_history.clear()
            self._last_move_san = None
            self._candidate_move = None
        self.clock.reset()
        self._set_status("New game.", "success")
        return {"fen": self.board.fen()}

    def set_confidence(self, value: float) -> dict:
        self.conf_threshold = float(min(0.90, max(0.10, value)))
        return {"confidence": self.conf_threshold}

    def set_auto_move_detection(self, enabled: bool) -> dict:
        self.auto_move_detection = bool(enabled)
        return {"auto_move_detection": self.auto_move_detection}

    def analyze(self, depth: int | None = None) -> dict:
        """Ask the engine what each side should play in the position on camera."""
        with self._lock:
            observed = dict(self._observed)
            tracked = self.board.copy()

        if len(observed) >= 4:
            white_board = build_board_from_detections(observed, chess.WHITE)
            black_board = build_board_from_detections(observed, chess.BLACK)
        else:
            white_board, black_board = tracked.copy(), tracked.copy()
            white_board.turn, black_board.turn = chess.WHITE, chess.BLACK

        advice = {
            "white": [a.to_dict() for a in self.engine.top_moves(white_board, depth)],
            "black": [a.to_dict() for a in self.engine.top_moves(black_board, depth)],
            "fen": white_board.fen(),
            "board_fen": white_board.board_fen(),
            "at": time.time(),
            "engine": self.engine.path or "heuristic fallback",
        }
        with self._lock:
            self._advice = advice
        self._set_status("Analysis updated.", "success")
        return advice
