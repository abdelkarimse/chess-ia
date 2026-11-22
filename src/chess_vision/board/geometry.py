"""Small geometric primitives shared by the SLID / LAPS / CPS stages."""
from __future__ import annotations

import numpy as np

Segment = np.ndarray  # shape (4,) -> x1, y1, x2, y2


def cross2(a: np.ndarray, b: np.ndarray) -> float:
    """2-D cross product. numpy 2 dropped the 2-vector form of np.cross."""
    return float(a[0] * b[1] - a[1] * b[0])


def segment_length(seg: Segment) -> float:
    return float(np.hypot(seg[2] - seg[0], seg[3] - seg[1]))


def segment_angle(seg: Segment) -> float:
    """Undirected angle in [0, pi)."""
    ang = np.arctan2(seg[3] - seg[1], seg[2] - seg[0])
    return float(ang % np.pi)


def to_homogeneous(seg: Segment) -> np.ndarray:
    """Line through the two endpoints as a homogeneous 3-vector."""
    p1 = np.array([seg[0], seg[1], 1.0])
    p2 = np.array([seg[2], seg[3], 1.0])
    return np.cross(p1, p2)


def intersect(seg_a: Segment, seg_b: Segment) -> np.ndarray | None:
    pt = np.cross(to_homogeneous(seg_a), to_homogeneous(seg_b))
    if abs(pt[2]) < 1e-9:
        return None
    return np.array([pt[0] / pt[2], pt[1] / pt[2]], dtype=np.float32)


def point_line_distance(point: np.ndarray, seg: Segment) -> float:
    p1 = np.array([seg[0], seg[1]], dtype=np.float64)
    p2 = np.array([seg[2], seg[3]], dtype=np.float64)
    d = p2 - p1
    norm = np.linalg.norm(d)
    if norm < 1e-9:
        return float(np.linalg.norm(point - p1))
    return float(abs(cross2(d, point - p1)) / norm)


def order_corners(points) -> np.ndarray:
    """Return 4 points ordered clockwise starting from the top-left-most one."""
    pts = np.asarray(points, dtype=np.float32).reshape(4, 2)
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    cyclic = pts[np.argsort(angles)]
    start = int(np.argmin(cyclic[:, 0] + cyclic[:, 1]))
    return np.roll(cyclic, -start, axis=0).astype(np.float32)


def polygon_area(quad: np.ndarray) -> float:
    q = np.asarray(quad, dtype=np.float64).reshape(-1, 2)
    x, y = q[:, 0], q[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def is_convex(quad: np.ndarray) -> bool:
    q = np.asarray(quad, dtype=np.float64).reshape(-1, 2)
    signs = []
    for i in range(4):
        a, b, c = q[i], q[(i + 1) % 4], q[(i + 2) % 4]
        signs.append(np.sign(cross2(b - a, c - b)))
    signs = [s for s in signs if s != 0]
    return len(signs) == 4 and (all(s > 0 for s in signs) or all(s < 0 for s in signs))


def points_in_quad(points: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """Boolean mask of which points fall inside a convex quadrilateral."""
    if len(points) == 0:
        return np.zeros(0, dtype=bool)
    q = np.asarray(quad, dtype=np.float64).reshape(4, 2)
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    inside = np.ones(len(pts), dtype=bool)
    orientation = np.sign(polygon_signed_area(q))
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        edge = b - a
        rel = pts - a
        cross = edge[0] * rel[:, 1] - edge[1] * rel[:, 0]
        inside &= (cross * orientation) >= -1e-6
    return inside


def polygon_signed_area(quad: np.ndarray) -> float:
    q = np.asarray(quad, dtype=np.float64).reshape(-1, 2)
    x, y = q[:, 0], q[:, 1]
    return float(0.5 * (np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def distance_to_quad_border(points: np.ndarray, quad: np.ndarray) -> np.ndarray:
    q = np.asarray(quad, dtype=np.float64).reshape(4, 2)
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    best = np.full(len(pts), np.inf)
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        d = b - a
        norm = np.linalg.norm(d)
        if norm < 1e-9:
            continue
        t = np.clip(((pts - a) @ d) / (norm * norm), 0.0, 1.0)
        proj = a + t[:, None] * d
        best = np.minimum(best, np.linalg.norm(pts - proj, axis=1))
    return best
