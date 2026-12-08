"""The vision pipeline: one background loop, one observable state.

The web front-end drives this object and nothing else. It owns the camera, the
detectors and the tracked game, and it exposes a plain-dictionary
snapshot that a JSON API can serialise directly.

The board is tracked continuously -- found, validated and re-locked on its own
thread -- but the *game* is not. A move is only ever read when the player
asks for a reading: see `capture_move`.
"""
from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field
from typing import Callable

import chess
import cv2
import numpy as np

from .board import BoardMapper, ChessboardDetector
from .board.lock import BoardLock, LockState, STATUS
from .camera import open_camera
from .interfaces import FrameSource
from .config import Settings
from .game import (
    BoardStateTracker,
    EngineAdvisor,
    build_board_from_detections,
    match_best_legal_move,
)
from .game.robot import ArmDriver, ArmStep, SimulatedArm
from .pieces import PieceDetector
from .pieces.assign import assign_squares
from .pieces.shapes import load_calibrated, shapes_in_squares
from .interfaces import (
    PieceDetectorProtocol,
    BoardDetectorProtocol,
    BoardMapperProtocol,
    TrackerProtocol,
    EngineProtocol,
    BoardLockProtocol,
)
from .logging_config import get_logger, configure_logging
from .metrics import (
    init_metrics,
    FRAMES_PROCESSED,
    PIPELINE_FPS,
    FRAME_PROCESSING_LATENCY,
    DETECTIONS_COUNT,
    PIECES_TRACKED,
    BOARD_LOCK_STATE,
    BOARD_FIT_SCORE,
    BOARD_RELOCK_TOTAL,
    CAPTURE_ATTEMPTS,
    CAPTURE_FRAMES_USED,
    CAPTURE_LATENCY,
    CAPTURE_RELAXED,
    TRACKER_STABLE_SQUARES,
    ENGINE_ANALYSIS_LATENCY,
    ENGINE_DEPTH,
    ENGINE_MULTIPV,
    ENGINE_AVAILABLE,
    CAMERA_FRAMES_READ,
    CAMERA_READ_ERRORS,
    CAMERA_FPS,
    set_lock_state,
    record_capture,
    record_engine_analysis,
)

configure_logging()
log = get_logger(__name__)

# Fewer pieces than this on camera is a half-read board, not a position, and
# analysing it only produces advice about pieces that are not there.
MIN_PIECES_TO_ANALYSE = 4

# The robot is always the black pieces: the human opens, the arm answers. Fixing
# the side keeps the board orientation, the arm's reach and the opening move all
# settled in advance instead of depending on a toggle.
ROBOT_COLOR = chess.BLACK

def consolidate_votes(
    votes: dict[int, list[tuple[int, bool, float]]],
    frames: int,
    vote_fraction: float = 0.5,
) -> dict[int, tuple[int, bool, float]]:
    """Fuse several frames' observations into one reading of the board.

    A square is occupied only if most of the frames said so, and its colour
    and piece type are then whatever those frames agreed on by confidence --
    one blurred frame cannot rename a bishop on its own. Agreement is folded
    back into the confidence, the same trick `_observations_from` uses for
    geometric plausibility, so a square seen in three frames of five is
    already demoted everywhere downstream rather than needing its own
    threshold.

    Ties break toward the higher piece type and toward White, which matters
    only for determinism: a square that close is being thrown away by the
    confidence anyway.
    """
    if frames <= 0:
        return {}
    needed = max(1, math.ceil(frames * vote_fraction))

    reading: dict[int, tuple[int, bool, float]] = {}
    for square, seen in votes.items():
        if len(seen) < needed:
            continue

        by_color: dict[bool, float] = {}
        for _, color, conf in seen:
            by_color[color] = by_color.get(color, 0.0) + conf
        color = max(by_color.items(), key=lambda kv: (kv[1], kv[0]))[0]

        agreeing = [o for o in seen if o[1] == color]
        by_type: dict[int, float] = {}
        for piece_type, _, conf in agreeing:
            by_type[piece_type] = by_type.get(piece_type, 0.0) + conf
        piece_type = max(by_type.items(), key=lambda kv: (kv[1], kv[0]))[0]

        mean_conf = sum(o[2] for o in agreeing) / len(agreeing)
        reading[square] = (piece_type, color, mean_conf * len(seen) / frames)
    return reading


@dataclass
class PipelineStatus:
    message: str = "Starting up..."
    kind: str = "info"
    updated_at: float = field(default_factory=time.time)


class VisionPipeline:
    def __init__(
        self,
        settings: Settings | None = None,
        camera: FrameSource | None = None,
        piece_detector: PieceDetectorProtocol | None = None,
        board_detector: BoardDetectorProtocol | None = None,
        board_mapper: BoardMapperProtocol | None = None,
        tracker: TrackerProtocol | None = None,
        engine: EngineProtocol | None = None,
        board_lock: BoardLockProtocol | None = None,
        autostart: bool = True,
    ):
        self.settings = settings or Settings()
        self.settings.validate()

        self.piece_detector = piece_detector or PieceDetector(self.settings.pieces)
        self.board_detector = board_detector or ChessboardDetector(self.settings.detector)
        self.mapper = board_mapper or BoardMapper(
            self.settings.calibration_file, warp_size=self.settings.warp_size
        )
        self.tracker = tracker or BoardStateTracker(self.settings.tracker, warp_size=self.settings.warp_size)
        self.lock = board_lock or BoardLock(
            self.mapper, self.board_detector, self.settings.lock,
            on_commit=self._on_board_moved, on_state=self._on_lock_state,
        )
        self.engine = engine or EngineAdvisor(self.settings.engine)
        self.arm: ArmDriver = SimulatedArm()
        self.robot_enabled = True
        self._robot_last: dict | None = None
        self.board = chess.Board()

        self.piece_shapes = shapes_in_squares(
            self.settings.shapes.square_mm,
            load_calibrated(self.settings.shapes.calibration_file),
        )
        self.conf_threshold = self.settings.pieces.conf
        message, kind = STATUS[self.lock.state]
        self.status = PipelineStatus(message, kind)

        init_metrics()
        # Otherwise the gauge sits at 0 until the first analysis, and /ready
        # reports a working engine as missing for the whole idle period.
        ENGINE_AVAILABLE.set(1 if self.engine.available else 0)
        log.info("pipeline_initialized", warp_size=self.settings.warp_size, camera_source=self.settings.camera.source)

        self._camera = camera
        self._lock = threading.RLock()
        self._thread: threading.Thread | None = None
        self._running = False
        self._detecting = False
        self._last_detect_at = 0.0

        self._frame: np.ndarray | None = None
        self._annotated: np.ndarray | None = None
        self._warped: np.ndarray | None = None
        self._detections: list = []
        self._observed: dict[int, tuple] = {}
        self._fps = 0.0
        self._frame_gap = 0.0
        self._frame_index = 0
        self._last_move_san: str | None = None
        self._move_history: list[str] = []
        self._advice: dict = {"white": [], "black": [], "fen": None, "at": None}
        self._assignments: list = []
        self._capturing = False
        self._last_capture: dict | None = None
        self._analysis_thread: threading.Thread | None = None
        self._capture_jpeg: bytes | None = None

        self.piece_detector.warmup()
        if autostart:
            self.start()


    def start(self) -> None:
        if self._running:
            return
        if self._camera is None:
            self._camera = open_camera(self.settings.camera)
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="pipeline", daemon=True)
        self._thread.start()
        self._analysis_thread = threading.Thread(
            target=self._analysis_loop, name="analysis", daemon=True
        )
        self._analysis_thread.start()
        self.lock.start(self._latest_frame)

    def _analysis_loop(self) -> None:
        """Re-read the engine whenever the position on camera changes.

        On its own thread because a search takes about as long as a second of
        video, and neither the frame loop nor the request handling it may wait
        for one. Keyed on the detected placement, so a still board is analysed
        once however many frames go by.
        """
        analysed: str | None = None
        while self._running:
            time.sleep(self.settings.capture.analysis_poll_s)
            with self._lock:
                observed = dict(self._observed)
            if len(observed) < MIN_PIECES_TO_ANALYSE:
                continue
            placement = build_board_from_detections(observed, chess.WHITE).board_fen()
            if placement == analysed:
                continue
            try:
                self.analyze()
            except Exception:
                log.exception("analysis_failed")
                continue
            analysed = placement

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





            reference = self.tracker.reference_gray
            self.tracker.reset()
            if reference is not None:
                self.tracker.reference_gray = reference
            else:
                self.tracker.capture_reference(self.mapper.warp_board(frame))

    def _on_lock_state(self, state) -> None:
        message, kind = STATUS[state]
        self._set_status(message, kind)
        set_lock_state(state.value)
        log.info("board_lock_state_changed", state=state.value, fit=self.lock.fit, method=self.lock.method)

    def stop(self) -> None:
        self._running = False
        self.lock.stop()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self._camera is not None:
            self._camera.release()
        self.engine.close()


    def _loop(self) -> None:
        last_seq = -1
        previous = time.perf_counter()
        while self._running:
            ok, frame, seq = self._camera.read()
            if not ok or frame is None or seq == last_seq:
                time.sleep(0.002)
                continue
            last_seq = seq

            frame_start = time.perf_counter()
            detections = (
                self.piece_detector.detect(frame, conf=self.conf_threshold)
                if self._should_detect(frame_start) else None
            )
            now = time.perf_counter()

            with self._lock:
                self._frame = frame
                if detections is not None:
                    self._detections = detections
                    self._last_detect_at = now
                self._ingest(frame, detections)
                # Smooth the interval, not the rate. Frames arrive in bursts,
                # and averaging 1/dt lets the near-zero gaps inside a burst
                # dominate -- the old form read 109 fps on a 9 fps camera.
                gap = max(now - previous, 1e-6)
                self._frame_gap = gap if self._frame_gap <= 0 else 0.85 * self._frame_gap + 0.15 * gap
                self._fps = 1.0 / self._frame_gap
                self._frame_index += 1

            FRAMES_PROCESSED.inc()
            PIPELINE_FPS.set(self._fps)
            FRAME_PROCESSING_LATENCY.observe(time.perf_counter() - frame_start)
            DETECTIONS_COUNT.set(len(self._detections))
            PIECES_TRACKED.set(len(self._observed))
            CAMERA_FRAMES_READ.inc()
            CAMERA_FPS.set(self._fps)

            previous = now

    def _should_detect(self, now: float) -> bool:
        """Whether this frame is worth running the detector on.

        The reading that counts still happens on the press; between presses
        the detector only has to run often enough to keep the Detected pane
        honest. At `idle_detect_hz` zero it does not run at all, and the pane
        then only changes when asked.
        """
        if self._capturing:
            return False        # the press is already detecting, on its own frames
        hz = self.settings.capture.idle_detect_hz
        if hz <= 0:
            return False
        return now - self._last_detect_at >= 1.0 / hz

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




            observations[a.square] = (d.piece_type, d.color, d.conf * a.fit)
        self._assignments = assignments
        return observations

    def _ingest(self, frame: np.ndarray, detections: list | None) -> None:
        """Runs under the lock: map detections to squares, smooth, follow the game.

        `detections` is None on a frame the detector skipped -- most of them,
        between presses. The warp and the overlay still refresh, but nothing
        is fed to the tracker: a frame nobody looked at is not evidence that
        the board emptied.
        """
        self.mapper.ensure_pose(frame.shape[:2], self.piece_shapes)
        warped = self.mapper.warp_board(frame)
        self._warped = warped
        if self.mapper.is_calibrated and self.tracker.reference_gray is None:
            self.tracker.capture_reference(warped)

        if detections is not None:
            frame_observations = self._observations_from(detections)
            self.tracker.update(frame_observations, self.board)
            stable = self.tracker.stable_squares()
            self._observed = (
                stable if len(stable) >= len(frame_observations) else frame_observations
            )



        self._annotated = self._render(frame, self._detections)

    def _commit_move(self, move: chess.Move, warped: np.ndarray | None) -> str:
        """Push a move the camera is sure about.

        Runs under the lock. The caller owns the status line, because what it
        should say depends on how the move was read.
        """
        san = self.board.san(move)
        self.board.push(move)
        self._move_history.append(san)
        self._last_move_san = san
        self.tracker.capture_reference(warped)
        return san


    def capture_move(self) -> dict:
        """Read the board once, now, and commit at most one move.

        The only way a move ever enters the game. The player moves a piece and
        asks for a reading, and *that* is the moment the camera is believed:
        nothing has to be timed against a hand leaving the frame, and nothing
        can drift between moves, because nothing is following between moves.

        A press is a deliberate act, so it can afford what a frame loop could
        not: several frames voted together, and -- when the first pass reads
        nothing -- one looser second attempt, reported as such rather than
        silently.
        """
        config = self.settings.capture
        if not self.mapper.is_calibrated:
            return self._capture_failed("no calibration", "Board is not calibrated yet.")
        if not self.lock.is_locked:
            return self._capture_failed("board not locked", "Board is not locked -- not reading.")

        self._capturing = True
        try:
            observed, frame, detections, frames = self._vote_over_frames(
                config.settle_frames, config.settle_timeout_s, config.vote_fraction
            )
        finally:
            self._capturing = False

        if frame is None:
            return self._capture_failed("no frame", "No camera frame to read.")

        threshold = self.settings.tracker.square_diff_threshold
        with self._lock:
            warped = self.mapper.warp_board(frame)
            diffs = self.tracker.square_differences(warped, self.mapper._grid_cell)

            move = match_best_legal_move(
                self.board, observed, diffs, diff_threshold=threshold
            )
            relaxed = False
            if move is None:
                move = match_best_legal_move(
                    self.board, observed, diffs,
                    diff_threshold=threshold * config.relaxed_diff_scale,
                    min_gain=config.relaxed_min_gain,
                )
                relaxed = move is not None



            self._detections = detections
            self._observed = observed
            self._capture_jpeg = self._encode(self._render(frame, detections))

            if move is None:
                result = {
                    "committed": False,
                    "reason": "no move read",
                    "frames": frames,
                    "pieces": len(observed),
                    "at": time.time(),
                }
                self._last_capture = result
                self._set_status(
                    "Nothing read -- move a piece, or read again.", "warning"
                )
                return result

            san = self._commit_move(move, warped)
            result = {
                "committed": True,
                "san": san,
                "uci": move.uci(),
                "relaxed": relaxed,
                "frames": frames,
                "pieces": len(observed),
                "fen": self.board.fen(),
                "at": time.time(),
            }
            self._last_capture = result

        self._set_status(
            f"Read on press: {san}" + (" (low confidence)" if relaxed else ""),
            "warning" if relaxed else "success",
        )

        reply = self.play_robot_reply()
        if reply is not None:
            result["robot"] = reply
        return result

    def set_robot(self, enabled: bool) -> dict:
        """Switch the black-piece robot on or off."""
        with self._lock:
            self.robot_enabled = enabled
            self._robot_last = None
        if not enabled:
            self._set_status("Robot off -- both sides are yours.", "success")
            return self.robot_state()
        self._set_status(f"Robot plays black via {self.arm.name} arm.", "success")
        self.play_robot_reply()
        return self.robot_state()

    def robot_state(self) -> dict:
        with self._lock:
            return {
                "enabled": self.robot_enabled,
                "color": "black",
                "driver": self.arm.name,
                "last": self._robot_last,
            }

    def play_robot_reply(self) -> dict | None:
        """Answer as the robot, if the engine owns the side to move.

        Deliberately outside the pipeline lock while the engine thinks: a
        search can run for seconds and the frame loop must not stall behind
        it. The position is re-checked afterwards, because a press can land
        in the meantime and would make the chosen move stale.
        """
        with self._lock:
            if not self.robot_enabled or self.board.turn != ROBOT_COLOR:
                return None
            if self.board.is_game_over():
                return None
            before = self.board.copy()

        advice = self.engine.top_moves(before)
        if not advice:
            return None
        move = chess.Move.from_uci(advice[0].uci)

        with self._lock:
            if self.board.fen() != before.fen() or move not in self.board.legal_moves:
                return None
            steps = self.arm.play(move, self.board)
            san = self._commit_move(move, self._warped)
            record = {
                "san": san,
                "uci": move.uci(),
                "evaluation": advice[0].evaluation,
                "driver": self.arm.name,
                "steps": [step.describe() for step in steps],
                "at": time.time(),
            }
            self._robot_last = record

        self._set_status(f"Robot played {san}.", "success")
        return record

    def _capture_failed(self, reason: str, message: str) -> dict:
        result = {"committed": False, "reason": reason, "at": time.time()}
        with self._lock:
            self._last_capture = result
        self._set_status(message, "warning")
        return result

    def _vote_over_frames(
        self, wanted: int, timeout_s: float, vote_fraction: float
    ) -> tuple[dict[int, tuple], np.ndarray | None, list, int]:
        """Detect over several *fresh* frames and keep what most of them saw.

        The frames are pulled straight from the camera rather than from the
        loop, so a press reads the board as it is at the press and not
        whatever the loop last happened to look at.
        """
        votes: dict[int, list[tuple]] = {}
        frame: np.ndarray | None = None
        detections: list = []
        seen = 0
        last_seq = -1
        deadline = time.monotonic() + max(timeout_s, 0.1)

        while seen < max(wanted, 1) and time.monotonic() < deadline:
            ok, candidate, seq = self._camera.read()
            if not ok or candidate is None or seq == last_seq:
                time.sleep(0.004)
                continue
            last_seq, seen = seq, seen + 1

            detections = self.piece_detector.detect(candidate, conf=self.conf_threshold)
            frame = candidate
            with self._lock:
                self.mapper.ensure_pose(candidate.shape[:2], self.piece_shapes)
                observations = self._observations_from(detections)
            for square, observation in observations.items():
                votes.setdefault(square, []).append(observation)

        return consolidate_votes(votes, seen, vote_fraction), frame, detections, seen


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


    @property
    def frame_index(self) -> int:
        return self._frame_index

    def _encode(self, canvas: np.ndarray | None, quality: int | None = None) -> bytes | None:
        if canvas is None:
            return None
        max_width = self.settings.camera.stream_max_width
        if canvas.shape[1] > max_width:
            scale = max_width / canvas.shape[1]
            canvas = cv2.resize(canvas, (max_width, int(canvas.shape[0] * scale)))

        quality = quality or self.settings.camera.jpeg_quality
        ok, buffer = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        return buffer.tobytes() if ok else None

    def jpeg(self, quality: int | None = None) -> bytes | None:
        with self._lock:
            canvas = self._annotated if self._annotated is not None else self._frame
            canvas = None if canvas is None else canvas.copy()
        return self._encode(canvas, quality)

    def capture_jpeg(self) -> bytes | None:
        """The frame the last press was read from, boxes and grid included."""
        with self._lock:
            return self._capture_jpeg

    def observed_fen(self) -> str:
        with self._lock:
            observed = dict(self._observed)
        return build_board_from_detections(observed, chess.WHITE).board_fen()

    def snapshot(self) -> dict:
        with self._lock:
            observed = dict(self._observed)
            frame_shape = None if self._frame is None else self._frame.shape[:2]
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
                },
                "capture": {
                    "capturing": self._capturing,
                    "last": self._last_capture,
                },
                "robot": {
                    "enabled": self.robot_enabled,
                    "color": "black",
                    "driver": self.arm.name,
                    "last": self._robot_last,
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
            self._last_capture = None
            self._robot_last = None
        self._set_status("New game.", "success")
        self.play_robot_reply()
        return {"fen": self.board.fen()}

    def set_confidence(self, value: float) -> dict:
        self.conf_threshold = float(min(0.90, max(0.10, value)))
        return {"confidence": self.conf_threshold}

    def analyze(self, depth: int | None = None) -> dict:
        """Ask the engine what each side should play in the position on camera."""
        with self._lock:
            observed = dict(self._observed)
            tracked = self.board.copy()

        if len(observed) >= MIN_PIECES_TO_ANALYSE:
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
