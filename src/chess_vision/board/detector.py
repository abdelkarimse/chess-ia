"""The iterative chessboard detector of arXiv:1708.03898.

Each stage runs SLID -> LAPS -> CPS on the current working image, measures the
error rate

    E = 1 - A_F / A_0

and, while E is above the threshold, crops to the detected frame with an offset

    P = max( sqrt(E * A_F), sqrt(A_F) / 6 )

warps that crop back to a square, and runs the three sub-processes again. One or
two stages is normally enough, exactly as the paper reports.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from ..config import DetectorConfig
from .cps import ChessboardPositionSearch
from .geometry import order_corners, polygon_area
from .laps import LatticePointDetector
from .refine import guess_black_at_bottom, refine_playable_quad
from .segmenter import BoardSegmenter
from .slid import StraightLineDetector


@dataclass
class StageTrace:
    index: int
    segments: int
    lattice_points: int
    score: float
    error: float


@dataclass
class DetectionResult:
    quad: np.ndarray | None                 # (4, 2) in original frame pixels
    black_at_bottom: bool = False
    method: str = "none"
    stages: list[StageTrace] = field(default_factory=list)
    elapsed_s: float = 0.0

    @property
    def found(self) -> bool:
        return self.quad is not None

    def as_corner_list(self) -> list[tuple[int, int]]:
        if self.quad is None:
            return []
        return [(int(round(p[0])), int(round(p[1]))) for p in self.quad]


class ChessboardDetector:
    def __init__(self, config: DetectorConfig | None = None):
        self.config = config or DetectorConfig()
        self.slid = StraightLineDetector(self.config.slid)
        self.laps = LatticePointDetector(self.config.laps)
        self.cps = ChessboardPositionSearch(self.config.cps)
        self._segmenter: BoardSegmenter | None = None

    # ------------------------------------------------------------------ stage
    def _run_stage(self, image: np.ndarray):
        segments = self.slid.detect(image)
        lattice_points = self.laps.detect(image, segments)
        frame = self.cps.search(segments, lattice_points, image.shape)
        return segments, lattice_points, frame

    @staticmethod
    def _crop_box(
        quad: np.ndarray, offset: float, bounds: tuple[int, int]
    ) -> tuple[float, float, float, float]:
        h, w = bounds
        return (
            max(0.0, float(quad[:, 0].min()) - offset),
            max(0.0, float(quad[:, 1].min()) - offset),
            min(float(w), float(quad[:, 0].max()) + offset),
            min(float(h), float(quad[:, 1].max()) + offset),
        )

    @staticmethod
    def _crop_homography(box: tuple[float, float, float, float], size: int) -> np.ndarray:
        """Warp a crop box onto a `size` x `size` square."""
        x0, y0, x1, y1 = box
        source = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32)
        destination = np.array(
            [[0, 0], [size, 0], [size, size], [0, size]], dtype=np.float32
        )
        return cv2.getPerspectiveTransform(source, destination)

    @staticmethod
    def _apply(homography: np.ndarray, points: np.ndarray) -> np.ndarray:
        pts = np.asarray(points, dtype=np.float32).reshape(1, -1, 2)
        return cv2.perspectiveTransform(pts, homography)[0]

    # ------------------------------------------------------------------- main
    def detect(
        self, frame_bgr: np.ndarray, piece_points: list | None = None
    ) -> DetectionResult:
        started = time.perf_counter()
        if frame_bgr is None or frame_bgr.size == 0:
            return DetectionResult(quad=None)

        cfg = self.config
        size = cfg.work_size
        h, w = frame_bgr.shape[:2]

        source = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
        destination = np.array(
            [[0, 0], [size, 0], [size, size], [0, size]], dtype=np.float32
        )
        # Maps original frame pixels -> current working image pixels.
        to_work = cv2.getPerspectiveTransform(source, destination)
        work = cv2.warpPerspective(frame_bgr, to_work, (size, size))

        traces: list[StageTrace] = []
        last_coarse: np.ndarray | None = None
        best_fit = -np.inf
        best_quad: np.ndarray | None = None

        for stage in range(cfg.max_stages):
            segments, lattice_points, frame = self._run_stage(work)
            if frame is None:
                traces.append(StageTrace(stage, len(segments), len(lattice_points), 0.0, 1.0))
                break

            work_area = float(size * size)
            frame_area = polygon_area(frame.quad)
            error = max(0.0, 1.0 - frame_area / work_area)
            traces.append(
                StageTrace(stage, len(segments), len(lattice_points), frame.score, error)
            )

            last_coarse = order_corners(self._apply(np.linalg.inv(to_work), frame.quad))
            # Stages disagree: a crop can zoom past the board edge and lock onto a
            # sub-grid. Keep whichever stage the grid-lock is most confident about.
            refined, fit = refine_playable_quad(frame_bgr, last_coarse)
            if fit > best_fit:
                best_fit, best_quad = fit, refined

            if error < cfg.error_threshold or stage == cfg.max_stages - 1:
                break

            offset = max(np.sqrt(error * frame_area), np.sqrt(frame_area) / 6.0)
            box = self._crop_box(frame.quad, offset, (size, size))
            crop_area = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
            if crop_area >= 0.97 * work_area:
                break  # the margin already covers the frame; another stage sees the same image

            to_work = self._crop_homography(box, size) @ to_work
            work = cv2.warpPerspective(frame_bgr, to_work, (size, size))

        method = "slid-laps-cps"
        if best_quad is None and cfg.segmentation_fallback:
            if self._segmenter is None:
                self._segmenter = BoardSegmenter()
            if self._segmenter.available:
                try:
                    coarse = self._segmenter.detect_quad(frame_bgr)
                    if coarse is not None:
                        method = "segmentation"
                        best_quad, _ = refine_playable_quad(frame_bgr, order_corners(coarse))
                        last_coarse = order_corners(coarse)
                except Exception as exc:  # noqa: BLE001 - fallback must never crash the app
                    print(f"[board] segmentation fallback failed: {exc}")

        if best_quad is None:
            if last_coarse is None:
                return DetectionResult(
                    quad=None, method="none", stages=traces,
                    elapsed_s=time.perf_counter() - started,
                )
            best_quad, method = last_coarse, f"{method} (unrefined)"

        quad = order_corners(best_quad)
        black_at_bottom = guess_black_at_bottom(frame_bgr, quad, piece_points)

        return DetectionResult(
            quad=quad,
            black_at_bottom=black_at_bottom,
            method=method,
            stages=traces,
            elapsed_s=time.perf_counter() - started,
        )
