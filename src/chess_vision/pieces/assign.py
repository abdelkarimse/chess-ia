"""One detection per square, chosen globally rather than greedily.

The old path took each box's bottom-centre, lifted it by a fixed fraction of
the box width, pushed that single point through the board homography and
floor-divided. That is correct looking straight down and wrong from anywhere
else: simulated over six piece classes on all 64 squares, it puts 76% of
pieces on the wrong square at a tilted view and 100% at a steep one.

What it is missing is that a piece is a solid object. Given the camera pose we
can predict, for every (piece type, square) pair, the box that piece would
occupy if it stood there -- and then ask which square best explains the box we
actually saw. Two details carry most of the benefit:

* The *base* of that predicted box comes from the board homography, which is
  exact on the plane whatever the focal length; only the vertical rise comes
  from the pose. See `board.pose.vertical_offsets`.
* The bottom edge is the most informative edge, right up until a piece in
  front hides it -- and then it is actively misleading, because the box bottom
  becomes the occluder's top. So its weight is scaled by how much of the
  expected height is actually visible, which handles the two regimes without
  a threshold to tune.

Assignment is then a rectangular linear assignment problem, which guarantees
what the greedy version could not: two pieces never claim the same square, and
a detection nothing supports is left unassigned rather than overwriting
something real.
"""
from __future__ import annotations

from dataclasses import dataclass

import chess
import lap
import numpy as np

from ..board.pose import BoardPose, vertical_offsets
from .shapes import PIECE_TYPES

# Points sampled around the base and apex discs to get a silhouette box.
_RING = 16
_APEX_RADIUS_RATIO = 0.6


@dataclass(frozen=True)
class SquareProjections:
    """Predicted image box for every (piece type, square). Built once per lock."""

    boxes: np.ndarray        # (7, 64, 4) xyxy; row 0 unused, indexed by piece_type
    heights: np.ndarray      # (7, 64)    predicted box height in pixels
    sigma: np.ndarray        # (64,)      local square size in pixels

    @property
    def ok(self) -> bool:
        # Row 0 is deliberately unused: the array is indexed by chess piece
        # type, which starts at 1.
        return bool(np.isfinite(self.boxes[1:]).all())


@dataclass(frozen=True)
class SquareAssignment:
    square: chess.Square | None
    cost: float
    fit: float               # exp(-cost), a geometric plausibility in (0, 1]
    occluded: bool


def _square_uv(mapper, square: chess.Square) -> tuple[float, float]:
    col, row = mapper._grid_cell(square)
    return col + 0.5, row + 0.5


def build_projections(mapper, pose: BoardPose, shapes) -> SquareProjections | None:
    """Predict the image box of each piece type standing on each square."""
    if pose is None or not pose.ok or not mapper.is_calibrated:
        return None

    angles = np.linspace(0.0, 2.0 * np.pi, _RING, endpoint=False)
    cos, sin = np.cos(angles), np.sin(angles)

    centres = np.array([_square_uv(mapper, sq) for sq in chess.SQUARES], dtype=np.float32)
    boxes = np.full((7, 64, 4), np.nan, dtype=np.float32)
    heights = np.zeros((7, 64), dtype=np.float32)

    # Exact, plane-only: where each square's outline lands in the image.
    # M_inv is in warped-canvas pixels, so board coordinates (which are in
    # units of one square) have to be scaled by the cell size first.
    import cv2

    cell = float(mapper.cell_px)

    def to_image(points_uv: np.ndarray) -> np.ndarray:
        canvas = np.asarray(points_uv, dtype=np.float32).reshape(1, -1, 2) * cell
        return cv2.perspectiveTransform(canvas, mapper.M_inv).reshape(-1, 2)

    # Local square size in pixels, so a cost in pixels can be read in squares.
    corners_uv = np.concatenate(
        [centres + np.array(d, dtype=np.float32) for d in ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5))]
    )
    corners_px = to_image(corners_uv).reshape(4, 64, 2)
    area = 0.5 * np.abs(
        sum(
            corners_px[i][:, 0] * corners_px[(i + 1) % 4][:, 1]
            - corners_px[(i + 1) % 4][:, 0] * corners_px[i][:, 1]
            for i in range(4)
        )
    )
    sigma = np.sqrt(np.maximum(area, 1.0)).astype(np.float32)

    for piece_type in PIECE_TYPES:
        height, radius = shapes[piece_type]

        base_uv = (centres[:, None, :] + np.stack([radius * cos, radius * sin], -1)[None]).reshape(-1, 2)
        apex_uv = (
            centres[:, None, :]
            + np.stack([_APEX_RADIUS_RATIO * radius * cos, _APEX_RADIUS_RATIO * radius * sin], -1)[None]
        ).reshape(-1, 2)

        base_px = to_image(base_uv).reshape(64, _RING, 2)
        # Apex ring: exact plane position, raised by the pose's vertical offset.
        apex_plane = to_image(apex_uv).reshape(64, _RING, 2)
        rise = vertical_offsets(pose, apex_uv, height).reshape(64, _RING, 2)
        apex_px = apex_plane + rise

        silhouette = np.concatenate([base_px, apex_px], axis=1)
        boxes[piece_type, :, 0] = silhouette[:, :, 0].min(axis=1)
        boxes[piece_type, :, 1] = silhouette[:, :, 1].min(axis=1)
        boxes[piece_type, :, 2] = silhouette[:, :, 0].max(axis=1)
        boxes[piece_type, :, 3] = silhouette[:, :, 1].max(axis=1)
        heights[piece_type] = np.maximum(
            boxes[piece_type, :, 3] - boxes[piece_type, :, 1], 1.0
        )

    projections = SquareProjections(boxes=boxes, heights=heights, sigma=sigma)
    return projections if projections.ok else None


def bottom_is_occluded(index: int, detections, overlap_frac: float, pin_frac: float) -> bool:
    """True when another detection in front is clipping this box's bottom edge.

    The signature of real clipping is all three together: something overlaps us
    horizontally, its base is nearer the camera than ours, and our bottom edge
    sits right at its top edge. A genuine base contact would be well below.
    """
    d = detections[index]
    width = max(d.x2 - d.x1, 1)
    height = max(d.y2 - d.y1, 1)
    for j, other in enumerate(detections):
        if j == index:
            continue
        overlap = min(d.x2, other.x2) - max(d.x1, other.x1)
        if overlap < overlap_frac * min(width, max(other.x2 - other.x1, 1)):
            continue
        if other.y2 <= d.y2:
            continue
        if d.y2 - other.y1 <= pin_frac * height:
            return True
    return False


def _huber(error: np.ndarray, delta: float) -> np.ndarray:
    small = error <= delta
    return np.where(small, 0.5 * error * error, delta * (error - 0.5 * delta))


def build_cost_matrix(detections, projections, cfg, tracked_board=None) -> np.ndarray:
    """(len(detections), 64) cost of placing each detection on each square."""
    count = len(detections)
    cost = np.full((count, 64), cfg.cost_cap, dtype=np.float64)
    if count == 0:
        return cost

    sigma = projections.sigma[None, :]
    observed = np.array(
        [[d.x1, d.y1, d.x2, d.y2] for d in detections], dtype=np.float32
    )
    confidence = np.array([d.conf for d in detections], dtype=np.float32)
    occluded = np.array(
        [
            bottom_is_occluded(i, detections, cfg.occlusion_overlap_frac, cfg.occlusion_pin_frac)
            for i in range(count)
        ]
    )

    for i, d in enumerate(detections):
        predicted = projections.boxes[d.piece_type]          # (64, 4)
        predicted_height = projections.heights[d.piece_type]  # (64,)

        observed_height = max(float(d.y2 - d.y1), 1.0)
        # How much of the expected piece is actually visible. Near 1 the bottom
        # edge is a real base contact; small means something is in the way, and
        # then the top of the box is the honest measurement.
        visible = np.clip(observed_height / predicted_height, 0.0, 1.0)
        bottom_weight = cfg.foot_weight * visible * visible
        if occluded[i]:
            bottom_weight = np.minimum(bottom_weight, cfg.occluded_foot_weight)

        scale = sigma[0]
        left = np.abs(observed[i, 0] - predicted[:, 0]) / scale
        top = np.abs(observed[i, 1] - predicted[:, 1]) / scale
        right = np.abs(observed[i, 2] - predicted[:, 2]) / scale
        bottom = np.abs(observed[i, 3] - predicted[:, 3]) / scale

        geometric = (
            _huber(left, cfg.huber_delta)
            + _huber(right, cfg.huber_delta)
            + (1.0 - bottom_weight) * _huber(top, cfg.huber_delta)
            + bottom_weight * _huber(bottom, cfg.huber_delta)
        )
        if d.piece_type == chess.KNIGHT:
            # A knight's head leans off its axis by up to a third of a square
            # and we do not model which way it faces.
            geometric *= cfg.knight_scale

        row = geometric + cfg.conf_weight * (1.0 - confidence[i])
        # One-sided: a box taller than predicted means two pieces merged or a
        # gross mislocalisation. A shorter one just means occlusion, which the
        # bottom weight already handles -- penalising it twice would push a
        # legitimately hidden piece over the limit into "unassigned".
        row = row + cfg.size_weight * np.maximum(
            0.0, np.log(observed_height / predicted_height)
        )

        if d.piece_type == chess.PAWN:
            back_rank = np.array(
                [chess.square_rank(s) in (0, 7) for s in chess.SQUARES]
            )
            row = row + cfg.pawn_backrank_penalty * back_rank

        if tracked_board is not None and cfg.tracked_bonus:
            expected = np.array(
                [
                    tracked_board.piece_at(s) == chess.Piece(d.piece_type, d.color)
                    for s in chess.SQUARES
                ]
            )
            row = row - cfg.tracked_bonus * expected

        cost[i] = np.clip(row, 0.0, cfg.cost_cap)

    return cost


def assign_squares(detections, projections, cfg, tracked_board=None) -> list[SquareAssignment]:
    """Index-aligned with `detections`. `square is None` means unassigned."""
    count = len(detections)
    if count == 0 or projections is None:
        return [SquareAssignment(None, float("inf"), 0.0, False) for _ in range(count)]

    cost = build_cost_matrix(detections, projections, cfg, tracked_board)
    _total, rows, _cols = lap.lapjv(
        np.ascontiguousarray(cost), extend_cost=True, cost_limit=cfg.cost_limit
    )

    results: list[SquareAssignment] = []
    for i in range(count):
        column = int(rows[i])
        if column < 0:
            results.append(SquareAssignment(None, float("inf"), 0.0, False))
            continue
        value = float(cost[i, column])
        results.append(
            SquareAssignment(
                square=chess.SQUARES[column],
                cost=value,
                fit=float(np.exp(-value)),
                occluded=bool(
                    bottom_is_occluded(
                        i, detections, cfg.occlusion_overlap_frac, cfg.occlusion_pin_frac
                    )
                ),
            )
        )
    return results
