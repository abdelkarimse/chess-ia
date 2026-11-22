"""Temporal smoothing of per-square observations.

Detections flicker frame to frame; an exponential moving average over occupancy
and piece type, fused with a prior from the tracked game, turns them into a
stable board state. A reference image of the empty-ish board also lets us tell
which squares physically changed, which is what disambiguates a move from a
mis-detection.
"""
from __future__ import annotations

import chess
import cv2
import numpy as np

from ..config import TrackerConfig

Observation = tuple[int, bool, float]  # piece type, colour, confidence


class BoardStateTracker:
    def __init__(self, config: TrackerConfig | None = None, warp_size: int = 800):
        self.config = config or TrackerConfig()
        self.warp_size = warp_size
        self.cell_px = warp_size // 8
        self.reset()

    def reset(self) -> None:
        # columns: [empty, white, black]
        self.color_ema = np.zeros((64, 3), dtype=np.float32)
        self.color_ema[:, 0] = 1.0
        self.type_ema = np.zeros((64, 7), dtype=np.float32)
        self.reference_gray: np.ndarray | None = None

    def capture_reference(self, warped_bgr: np.ndarray | None) -> None:
        if warped_bgr is None:
            return
        gray = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2GRAY)
        self.reference_gray = cv2.GaussianBlur(gray, (5, 5), 0)

    def update(self, frame_observations: dict[int, Observation], board: chess.Board) -> None:
        alpha = self.config.ema_alpha
        for square in chess.SQUARES:
            observation = frame_observations.get(square)
            target = np.zeros(3, dtype=np.float32)

            if observation is None:
                target[0] = 1.0
                self.type_ema[square] *= 1.0 - alpha * 0.5
            else:
                piece_type, color, conf = observation
                weight = min(1.0, conf * 1.35)
                target[1 if color == chess.WHITE else 2] = weight
                target[0] = 1.0 - weight

                self.type_ema[square] *= 1.0 - alpha
                self.type_ema[square, piece_type] += alpha * conf

                # Chess-rule prior: nudge toward the piece the tracked game expects.
                known = board.piece_at(square)
                if known is not None and known.color == color:
                    self.type_ema[square, known.piece_type] += alpha * 0.25

            self.color_ema[square] = (1.0 - alpha) * self.color_ema[square] + alpha * target

    def stable_squares(self) -> dict[int, Observation]:
        threshold = self.config.occupancy_threshold
        out: dict[int, Observation] = {}
        for square in chess.SQUARES:
            empty_p, white_p, black_p = self.color_ema[square]
            occupied_p = white_p + black_p
            if occupied_p <= threshold or occupied_p <= empty_p:
                continue
            color = chess.WHITE if white_p >= black_p else chess.BLACK
            piece_type = int(np.argmax(self.type_ema[square, 1:])) + 1
            if self.type_ema[square, piece_type] <= 0.01:
                piece_type = chess.PAWN
            out[square] = (piece_type, color, float(max(white_p, black_p)))
        return out

    def square_differences(
        self, warped_bgr: np.ndarray | None, grid_cell
    ) -> np.ndarray:
        """Per-square change against the reference image.

        `grid_cell` is the mapper's own square -> (col, row) mapping. It is
        passed in rather than recomputed here: a second copy of the
        orientation table is exactly how a transposed board ships.
        """
        diffs = np.zeros(64, dtype=np.float32)
        if self.reference_gray is None or warped_bgr is None:
            return diffs

        current = cv2.GaussianBlur(cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        if current.shape != self.reference_gray.shape:
            return diffs
        delta = cv2.absdiff(current, self.reference_gray)

        cell = self.cell_px
        inset = cell // 5
        for square in chess.SQUARES:
            col, row = grid_cell(square)
            x, y = col * cell + inset, row * cell + inset
            patch = delta[y : y + cell - 2 * inset, x : x + cell - 2 * inset]
            diffs[square] = float(patch.mean()) if patch.size else 0.0
        return diffs
