"""CPS -- Chessboard Position Search.

Stage 3 of arXiv:1708.03898. Given the merged SLID lines and the LAPS lattice
points, find the tetragonal frame that maximises the paper's density function:

    W_i(x) = 1 / (1 + (x / A_F) ** (1 / i))
    P(F)   = (L ** 4 / A_F ** 2) * W_3(k) * W_5(l)

with L the number of lattice points inside the frame, A_F the frame area, k the
average distance from those points to the nearest frame side, and l the distance
between the point centroid and the frame centroid.

Two departures from a literal reading of the paper, both forced by populated
boards, where pieces hide the lattice points on the outer ranks:

  * the two line families are separated by vanishing-point RANSAC rather than by
    raw angle. A chessboard's diagonals thread plenty of lattice points, and an
    angle window cannot tell them from grid lines under perspective;
  * only the outermost lines of each family are offered to the scoring step, so
    the frame cannot collapse onto the piece-free middle of the board.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import cv2
import numpy as np

from ..config import CpsConfig
from .geometry import (
    distance_to_quad_border,
    intersect,
    is_convex,
    order_corners,
    point_line_distance,
    points_in_quad,
    polygon_area,
    segment_length,
    to_homogeneous,
)


@dataclass
class FrameCandidate:
    quad: np.ndarray        # (4, 2) ordered corners
    score: float
    inside: int             # lattice points captured
    alpha: float            # estimated square width


def _weight(x: float, area: float, i: int) -> float:
    """W_i(x) from the paper."""
    if area <= 0:
        return 0.0
    ratio = max(x, 0.0) / area
    return 1.0 / (1.0 + ratio ** (1.0 / i))


def polyscore(quad: np.ndarray, points: np.ndarray) -> tuple[float, int]:
    """Paper's improved density function for chessboard lattice points."""
    area = polygon_area(quad)
    if area <= 1e-6 or not is_convex(quad):
        return 0.0, 0

    inside = points[points_in_quad(points, quad)]
    count = int(len(inside))
    if count < 4:
        return 0.0, count

    k = float(distance_to_quad_border(inside, quad).mean())
    l = float(np.linalg.norm(inside.mean(axis=0) - quad.mean(axis=0)))
    score = (count ** 4) / (area ** 2) * _weight(k, area, 3) * _weight(l, area, 5)
    return float(score), count


def _directions_and_midpoints(
    segments: np.ndarray, indices: list[int]
) -> tuple[np.ndarray, np.ndarray]:
    chosen = segments[np.array(indices, dtype=int)]
    directions = np.stack(
        [chosen[:, 2] - chosen[:, 0], chosen[:, 3] - chosen[:, 1]], axis=1
    ).astype(np.float64)
    directions /= np.maximum(np.linalg.norm(directions, axis=1, keepdims=True), 1e-9)
    midpoints = np.stack(
        [(chosen[:, 0] + chosen[:, 2]) / 2.0, (chosen[:, 1] + chosen[:, 3]) / 2.0], axis=1
    ).astype(np.float64)
    return directions, midpoints


def _pencil_angles(
    directions: np.ndarray, midpoints: np.ndarray, point: np.ndarray
) -> np.ndarray:
    """Angle between each line and the ray from the candidate vanishing point.

    Scale free, so it behaves the same for a vanishing point two pixels away and
    for one at infinity -- which is what a board seen square on produces.
    """
    if abs(point[2]) > 1e-9:
        rays = midpoints - point[:2] / point[2]
        norms = np.linalg.norm(rays, axis=1, keepdims=True)
        rays = rays / np.maximum(norms, 1e-9)
    else:
        ray = point[:2] / max(np.linalg.norm(point[:2]), 1e-9)
        rays = np.broadcast_to(ray, directions.shape)

    cosine = np.abs(np.einsum("ij,ij->i", directions, rays))
    return np.arccos(np.clip(cosine, 0.0, 1.0))


class ChessboardPositionSearch:
    def __init__(self, config: CpsConfig | None = None):
        self.config = config or CpsConfig()

    # ------------------------------------------------------------- clustering
    def _largest_cluster(self, points: np.ndarray, radius: float) -> np.ndarray:
        n = len(points)
        if n == 0:
            return points
        visited = np.zeros(n, dtype=bool)
        best: list[int] = []
        for seed in range(n):
            if visited[seed]:
                continue
            stack, members = [seed], []
            visited[seed] = True
            while stack:
                i = stack.pop()
                members.append(i)
                distances = np.linalg.norm(points - points[i], axis=1)
                for j in np.nonzero((distances <= radius) & ~visited)[0]:
                    visited[j] = True
                    stack.append(int(j))
            if len(members) > len(best):
                best = members
        return points[np.array(best, dtype=int)]

    @staticmethod
    def _estimate_alpha(cluster: np.ndarray) -> float:
        """alpha = sqrt(A_G) / 7 -- one square's width across the inner grid."""
        if len(cluster) < 3:
            return 1.0
        hull = cv2.convexHull(cluster.astype(np.float32).reshape(-1, 1, 2))
        area = float(cv2.contourArea(hull))
        if area <= 1.0:
            return max(float(np.ptp(cluster, axis=0).max()) / 7.0, 1.0)
        return max(np.sqrt(area) / 7.0, 1.0)

    # ---------------------------------------------------------- frame sources
    def _candidate_lines(
        self, segments: np.ndarray, cluster: np.ndarray, alpha: float, relax: float = 1.0
    ) -> list[int]:
        """Long segments that thread enough lattice points to be grid lines."""
        cfg = self.config
        tolerance = max(alpha * cfg.support_tolerance_alpha * relax, 2.0)
        min_length = alpha * cfg.min_line_length_alpha / relax
        min_support = max(3, int(round(cfg.min_line_support / relax)))

        scored: list[tuple[int, int]] = []
        for idx, seg in enumerate(segments):
            if segment_length(seg) < min_length:
                continue
            support = sum(
                1 for p in cluster if point_line_distance(p.astype(np.float64), seg) <= tolerance
            )
            if support >= min_support:
                scored.append((idx, support))

        scored.sort(key=lambda item: -item[1])
        return [idx for idx, _ in scored]

    def _vanishing_point_family(
        self, segments: np.ndarray, indices: list[int], max_angle: float
    ) -> list[int]:
        """RANSAC the largest pencil of lines meeting at one vanishing point.

        Grid lines of one direction are concurrent; a chessboard diagonal joins
        neither pencil, which is what makes this a reliable family test where a
        plain angle window is not.
        """
        if len(indices) < 2:
            return list(indices)

        directions, midpoints = _directions_and_midpoints(segments, indices)
        homogeneous = np.array(
            [to_homogeneous(segments[i]) for i in indices], dtype=np.float64
        )
        best: list[int] = []

        for i, j in combinations(range(len(indices)), 2):
            point = np.cross(homogeneous[i], homogeneous[j])
            scale = np.linalg.norm(point)
            if scale < 1e-12:
                continue
            angles = _pencil_angles(directions, midpoints, point / scale)
            inliers = [indices[k] for k in np.nonzero(angles <= max_angle)[0]]
            if len(inliers) > len(best):
                best = inliers
        return best

    def _families(
        self, segments: np.ndarray, indices: list[int], max_angle: float
    ) -> tuple[list[int], list[int]]:
        first = self._vanishing_point_family(segments, indices, max_angle)
        remaining = [i for i in indices if i not in set(first)]
        second = self._vanishing_point_family(segments, remaining, max_angle)
        return first, second

    @staticmethod
    def _outer_lines(
        segments: np.ndarray, family: list[int], centroid: np.ndarray, depth: int
    ) -> tuple[list[int], list[int]]:
        """Split one family into the lines on each side of the lattice centroid."""
        if len(family) < 2:
            return family, family

        directions = []
        for idx in family:
            seg = segments[idx]
            direction = np.array([seg[2] - seg[0], seg[3] - seg[1]], dtype=np.float64)
            directions.append(direction / max(np.linalg.norm(direction), 1e-9))

        # Endpoint order is arbitrary, so align every direction with the first
        # one. Without this the normal flips and the two sides of the board end
        # up in the same bucket.
        reference = directions[0]
        offsets = []
        for idx, direction in zip(family, directions):
            if direction @ reference < 0:
                direction = -direction
            normal = np.array([-direction[1], direction[0]])
            seg = segments[idx]
            offsets.append(float(normal @ (np.array([seg[0], seg[1]]) - centroid)))

        order = np.argsort(offsets)
        low = [family[i] for i in order[:depth]]
        high = [family[i] for i in order[::-1][:depth]]
        return low, high

    # -------------------------------------------------------------------- main
    def search(
        self, segments: np.ndarray, lattice_points: np.ndarray, shape: tuple[int, int]
    ) -> FrameCandidate | None:
        cfg = self.config
        if len(lattice_points) < cfg.min_lattice_points or len(segments) < 4:
            return None

        spread = float(np.ptp(lattice_points, axis=0).max())
        cluster = self._largest_cluster(
            lattice_points, radius=max(spread / 7.0 * cfg.cluster_radius_factor, 8.0)
        )
        if len(cluster) < cfg.min_lattice_points:
            cluster = lattice_points

        alpha = self._estimate_alpha(cluster)
        centroid = cluster.mean(axis=0)

        family_a: list[int] = []
        family_b: list[int] = []
        for relax in cfg.relaxation_ladder:
            candidates = self._candidate_lines(segments, cluster, alpha, relax)
            if len(candidates) < 4:
                continue
            candidates = candidates[: cfg.max_candidate_lines]
            family_a, family_b = self._families(
                segments, candidates, max_angle=np.deg2rad(cfg.pencil_tolerance_deg)
            )
            if len(family_a) >= 2 and len(family_b) >= 2:
                break
        if len(family_a) < 2 or len(family_b) < 2:
            return None

        depth = cfg.outer_line_depth
        a_low, a_high = self._outer_lines(segments, family_a, centroid, depth)
        b_low, b_high = self._outer_lines(segments, family_b, centroid, depth)

        h, w = shape[:2]
        image_area = float(h * w)
        best: FrameCandidate | None = None

        for a1 in a_low:
            for a2 in a_high:
                if a1 == a2:
                    continue
                for b1 in b_low:
                    for b2 in b_high:
                        if b1 == b2:
                            continue
                        corners = [
                            intersect(segments[a1], segments[b1]),
                            intersect(segments[a1], segments[b2]),
                            intersect(segments[a2], segments[b2]),
                            intersect(segments[a2], segments[b1]),
                        ]
                        if any(c is None for c in corners):
                            continue
                        pts = np.array(corners, dtype=np.float32)
                        if np.any(pts < -0.35 * max(h, w)) or np.any(
                            pts > 1.35 * np.array([w, h], dtype=np.float32)
                        ):
                            continue

                        quad = order_corners(pts)
                        area = polygon_area(quad)
                        if area < 0.03 * image_area or area > 1.20 * image_area:
                            continue

                        score, inside = polyscore(quad, cluster)
                        if score <= 0.0:
                            continue
                        # Coverage first, polyscore to break ties. The paper
                        # maximises polyscore alone, but its L^4 / A_F^2 term
                        # rewards density, and on a populated board the densest
                        # frame is the piece-free middle rather than the board.
                        if best is None or (inside, score) > (best.inside, best.score):
                            best = FrameCandidate(
                                quad=quad, score=score, inside=inside, alpha=alpha
                            )

        return best
