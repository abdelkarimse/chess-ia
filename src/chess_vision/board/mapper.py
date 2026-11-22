"""Homography between camera pixels, the warped top-down board, and chess squares."""
from __future__ import annotations

import os

import chess
import cv2
import numpy as np

from .geometry import order_corners
from .pose import BoardPose, solve_board_pose


class BoardMapper:
    def __init__(self, calibration_file: str, warp_size: int = 800, rotation: int = 0):
        self.calibration_file = calibration_file
        self.warp_size = warp_size
        self.cell_px = warp_size // 8
        # Quarter-turns of the board under the camera, 0..3. `order_corners`
        # sorts the corners clockwise on screen and throws away which one is
        # a1, so the naming has to be carried separately -- and it needs four
        # values, not two: a camera beside the a-file sees the board rotated
        # 90 degrees, which the old `black_at_bottom` flag could not express
        # at all.
        self.rotation = int(rotation) % 4
        self.corners: list[tuple[int, int]] = []
        self.M: np.ndarray | None = None
        self.M_inv: np.ndarray | None = None
        self.dragging_idx: int | None = None
        # Camera pose and the per-square piece predictions built from it. Both
        # are lazy: the pose needs a frame size, and __init__ runs before any
        # frame exists.
        self.pose: BoardPose | None = None
        self._projections = None
        self._pose_key: tuple | None = None
        self.load()

    # ------------------------------------------------------------ persistence
    @property
    def black_at_bottom(self) -> bool:
        """Compatibility shim for the two-state world."""
        return self.rotation == 2

    @black_at_bottom.setter
    def black_at_bottom(self, value: bool) -> None:
        self.rotation = 2 if value else 0

    def save(self) -> None:
        if self.is_calibrated:
            np.savez(
                self.calibration_file,
                corners=np.array(self.corners),
                rotation=self.rotation,
                black_at_bottom=self.black_at_bottom,
                version=2,
            )

    def load(self) -> bool:
        if not os.path.exists(self.calibration_file):
            return False
        try:
            data = np.load(self.calibration_file)
            points = data["corners"]
            if len(points) != 4:
                return False
            self.corners = [(int(p[0]), int(p[1])) for p in points]
            if "rotation" in data:
                self.rotation = int(data["rotation"]) % 4
            else:                                    # calibration from before 4-way rotation
                self.rotation = 2 if bool(data["black_at_bottom"]) else 0
            self._compute()
            return True
        except Exception:
            return False

    # ----------------------------------------------------------------- state
    @property
    def is_calibrated(self) -> bool:
        return self.M is not None

    def _compute(self, src=None) -> None:
        """Rebuild the homography. `src` overrides the geometric ordering,
        which the winding canonicalisation in `ensure_pose` needs."""
        if src is None:
            src = order_corners(np.array(self.corners, dtype=np.float32))
        src = np.asarray(src, dtype=np.float32).reshape(4, 2)
        self.corners = [(int(round(p[0])), int(round(p[1]))) for p in src]
        size = float(self.warp_size)
        dst = np.array([[0, 0], [size, 0], [size, size], [0, size]], dtype=np.float32)
        self.M = cv2.getPerspectiveTransform(src, dst)
        self.M_inv = cv2.getPerspectiveTransform(dst, src)
        self._invalidate_pose()

    # ------------------------------------------------------------------- pose
    def _invalidate_pose(self) -> None:
        self.pose = None
        self._projections = None
        self._pose_key = None

    def ensure_pose(self, frame_shape, shapes) -> bool:
        """Solve the pose and predict every square's piece boxes, if needed.

        Cheap no-op once solved: only a corner move or a frame-size change
        rebuilds it, never the per-frame loop.
        """
        if not self.is_calibrated or frame_shape is None:
            return False
        key = (tuple(self.corners), tuple(frame_shape[:2]))
        if key == self._pose_key:
            return self._projections is not None

        from ..pieces.assign import build_projections

        pose = solve_board_pose(np.array(self.corners, dtype=np.float32), frame_shape)
        # `order_corners` sorts clockwise *on screen*, which for a camera
        # above the board is the opposite handedness from the board's own.
        # That is a reflection, and no rotation can undo a reflection -- it
        # mirrors the files, so a1 reads as h1 and the four rotations cannot
        # express the board at all. The recovered pose already knows: if the
        # camera comes out below the playing surface, the winding is flipped.
        if pose.ok and pose.height_sign < 0:
            mirrored = [self.corners[0], self.corners[3], self.corners[2], self.corners[1]]
            self._compute(np.array(mirrored, dtype=np.float32))
            pose = solve_board_pose(np.array(self.corners, dtype=np.float32), frame_shape)
            key = (tuple(self.corners), tuple(frame_shape[:2]))
            self.save()

        self._pose_key = key
        self.pose = pose if pose.ok else None
        self._projections = (
            build_projections(self, self.pose, shapes) if self.pose is not None else None
        )
        return self._projections is not None

    @property
    def projections(self):
        return self._projections

    def set_corners(self, corners, rotation: int | None = None) -> None:
        self.corners = [(int(round(p[0])), int(round(p[1]))) for p in corners]
        if rotation is not None:
            self.rotation = int(rotation) % 4
        self._compute()
        self.save()

    def add_corner(self, x: float, y: float) -> int:
        """Append one clicked corner; computes the homography once four are in."""
        if len(self.corners) >= 4:
            self.corners = []
        self.corners.append((int(round(x)), int(round(y))))
        if len(self.corners) == 4:
            self._compute()
            self.save()
        return len(self.corners)

    def nearest_corner(self, x: float, y: float, radius: float = 22.0) -> int | None:
        for idx, (cx, cy) in enumerate(self.corners):
            if np.hypot(x - cx, y - cy) < radius:
                return idx
        return None

    def move_corner(self, idx: int, x: float, y: float, persist: bool = False) -> None:
        if not (0 <= idx < len(self.corners)):
            return
        self.corners[idx] = (int(round(x)), int(round(y)))
        if len(self.corners) == 4:
            self._compute()
            if persist:
                self.save()

    def infer_rotation(self, piece_points) -> int | None:
        """Which quarter-turn puts White's army on the low ranks?

        `piece_points` is [(x, y, is_white, conf), ...] in frame pixels -- the
        shape `pipeline.auto_calibrate` already collects. Each point is warped
        into the top-down board once, then the four rotations are scored by
        how well they separate the armies along the rank axis. Returns None
        when the evidence is too thin to call, so the caller can keep whatever
        rotation it already had rather than flip the board on a guess.

        This is the only automatic cue that works for all four rotations. The
        old brightness heuristic compared the top two ranks against the bottom
        two, which cannot distinguish a 90-degree turn and silently returned a
        coin flip on an empty board.
        """
        if not self.is_calibrated or not piece_points:
            return None

        points = np.array([[p[0], p[1]] for p in piece_points], dtype=np.float32)
        is_white = np.array([bool(p[2]) for p in piece_points])
        if is_white.sum() < 3 or (~is_white).sum() < 3:
            return None

        warped = cv2.perspectiveTransform(points.reshape(1, -1, 2), self.M).reshape(-1, 2)
        cols = np.clip((warped[:, 0] // self.cell_px).astype(int), 0, 7)
        rows = np.clip((warped[:, 1] // self.cell_px).astype(int), 0, 7)

        previous, best, margin = self.rotation, None, 0.0
        try:
            for rotation in range(4):
                self.rotation = rotation
                ranks = np.array([
                    chess.square_rank(self._cell_square(c, r)) for c, r in zip(cols, rows)
                ], dtype=np.float32)
                separation = float(ranks[~is_white].mean() - ranks[is_white].mean())
                if best is None or separation > margin:
                    best, margin = rotation, separation
        finally:
            self.rotation = previous

        # Black should sit a good two ranks beyond White. Less than that and
        # the armies are mixed enough that the answer is not trustworthy.
        return best if margin >= 2.0 else None

    def rotate(self, quarter_turns: int = 1) -> int:
        self.rotation = (self.rotation + int(quarter_turns)) % 4
        self.save()
        return self.rotation

    def toggle_orientation(self) -> None:
        """Kept for the old Flip control: half a turn."""
        self.rotate(2)

    def reset(self, delete_file: bool = True) -> None:
        """Forget the calibration. `delete_file` is the user's Clear button;
        anything automatic must pass False or it erases the warm start."""
        self.corners = []
        self.M = None
        self.M_inv = None
        self.dragging_idx = None
        self._invalidate_pose()
        if delete_file and os.path.exists(self.calibration_file):
            os.remove(self.calibration_file)

    # ------------------------------------------------------------- transforms
    def warp_board(self, frame: np.ndarray | None) -> np.ndarray | None:
        if not self.is_calibrated or frame is None:
            return None
        return cv2.warpPerspective(frame, self.M, (self.warp_size, self.warp_size))

    def _grid_cell(self, square: chess.Square) -> tuple[int, int]:
        """Square -> (column, row) of the warped top-down board.

        Each quarter-turn is the grid rotated clockwise: (col, row) becomes
        (7 - row, col). k=0 is white at the bottom and k=2 is the old
        `black_at_bottom`, so both previous behaviours are preserved exactly.
        """
        f, r = chess.square_file(square), chess.square_rank(square)
        return (
            (f, 7 - r),
            (r, f),
            (7 - f, r),
            (7 - r, 7 - f),
        )[self.rotation]

    def _cell_square(self, col: int, row: int) -> chess.Square:
        """(column, row) -> square. The exact inverse of `_grid_cell`."""
        f, r = (
            (col, 7 - row),
            (row, col),
            (7 - col, row),
            (7 - row, 7 - col),
        )[self.rotation]
        return chess.square(f, r)

    def pixel_to_square(self, x: float, y: float) -> chess.Square | None:
        if not self.is_calibrated:
            return None
        warped = cv2.perspectiveTransform(
            np.array([[[x, y]]], dtype=np.float32), self.M
        )[0][0]
        wx, wy = float(warped[0]), float(warped[1])
        if not (0 <= wx < self.warp_size and 0 <= wy < self.warp_size):
            return None
        col, row = int(wx // self.cell_px), int(wy // self.cell_px)
        return self._cell_square(col, row)

    def square_to_pixel(self, square: chess.Square) -> tuple[int, int] | None:
        if not self.is_calibrated:
            return None
        col, row = self._grid_cell(square)
        warped = np.array(
            [[[(col + 0.5) * self.cell_px, (row + 0.5) * self.cell_px]]], dtype=np.float32
        )
        point = cv2.perspectiveTransform(warped, self.M_inv)[0][0]
        return int(point[0]), int(point[1])

    def square_to_topdown_pixel(self, square: chess.Square, cell_px: int | None = None):
        cell = cell_px or self.cell_px
        col, row = self._grid_cell(square)
        return int((col + 0.5) * cell), int((row + 0.5) * cell)

    def grid_polylines(self) -> list[list[tuple[float, float]]]:
        """The 18 grid lines, in original frame coordinates, for overlay drawing."""
        if not self.is_calibrated:
            return []
        size = float(self.warp_size)
        lines = []
        for i in range(9):
            offset = i * self.cell_px
            for a, b in (
                ((offset, 0.0), (offset, size)),
                ((0.0, offset), (size, offset)),
            ):
                pts = cv2.perspectiveTransform(
                    np.array([[a, b]], dtype=np.float32), self.M_inv
                )[0]
                lines.append([(float(pts[0][0]), float(pts[0][1])),
                              (float(pts[1][0]), float(pts[1][1]))])
        return lines

    def corner_labels(self) -> list[str]:
        """Names of the four stored corners, in their stored order."""
        corners_cells = ((0, 0), (7, 0), (7, 7), (0, 7))
        return [chess.square_name(self._cell_square(c, r)) for c, r in corners_cells]

    def draw_overlay(self, frame: np.ndarray) -> np.ndarray:
        """Draw grid + corner handles onto a BGR frame in place."""
        if self.is_calibrated:
            size = float(self.warp_size)
            for i in range(9):
                edge = i in (0, 8)
                color = (255, 214, 102) if edge else (170, 170, 170)
                thickness = 2 if edge else 1
                offset = i * self.cell_px
                for a, b in (
                    ((offset, 0.0), (offset, size)),
                    ((0.0, offset), (size, offset)),
                ):
                    pts = cv2.perspectiveTransform(
                        np.array([[a, b]], dtype=np.float32), self.M_inv
                    )[0]
                    cv2.line(
                        frame,
                        (int(pts[0][0]), int(pts[0][1])),
                        (int(pts[1][0]), int(pts[1][1])),
                        color,
                        thickness,
                        cv2.LINE_AA,
                    )

        labels = self.corner_labels()
        for idx, point in enumerate(self.corners):
            cv2.circle(frame, point, 8, (20, 20, 20), -1, cv2.LINE_AA)
            cv2.circle(frame, point, 6, (90, 220, 255), -1, cv2.LINE_AA)
            if idx < len(labels):
                cv2.putText(
                    frame, labels[idx], (point[0] + 10, point[1] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (90, 220, 255), 2, cv2.LINE_AA,
                )
        return frame
