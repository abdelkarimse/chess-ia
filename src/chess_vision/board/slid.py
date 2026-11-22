"""SLID -- Straight LIne Detector.

Stage 1 of the chessboard detector in Czyzewski, Laskowski & Wasik,
"Chessboard and chess piece recognition with the support of neural networks",
arXiv:1708.03898.

Three steps, in order:
  boosting  -- run several CLAHE-normalised copies of the image through Canny so
               that low light, overexposure, underexposure and blur each get a
               variant in which the board edges survive;
  grouping  -- union-find over segments that are mutually collinear under the
               paper's linking function;
  merging   -- replace each group by one segment fitted with an M-estimator.
"""
from __future__ import annotations

import cv2
import numpy as np

from ..config import SlidConfig
from .geometry import Segment, point_line_distance, segment_angle, segment_length


class StraightLineDetector:
    def __init__(self, config: SlidConfig | None = None):
        self.config = config or SlidConfig()
        self._lsd = self._make_lsd()

    @staticmethod
    def _make_lsd():
        factory = getattr(cv2, "createLineSegmentDetector", None)
        if factory is None:
            return None
        try:
            return factory()
        except cv2.error:
            return None

    # ---------------------------------------------------------------- boosting
    def _edge_variants(self, gray: np.ndarray) -> list[np.ndarray]:
        cfg = self.config
        variants = []
        for clip, tile, blur in cfg.clahe_presets:
            img = gray
            if clip > 0:
                clahe = cv2.createCLAHE(clipLimit=float(clip), tileGridSize=tuple(tile))
                img = clahe.apply(img)
            if blur > 0:
                img = cv2.medianBlur(img, blur)
            edges = cv2.Canny(img, cfg.canny_lo, cfg.canny_hi, apertureSize=3)
            edges = cv2.morphologyEx(
                edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), iterations=1
            )
            variants.append(edges)
        return variants

    def _raw_segments(self, gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cfg = self.config
        collected: list[np.ndarray] = []
        union = np.zeros_like(gray, dtype=np.uint8)
        for edges in self._edge_variants(gray):
            union = cv2.bitwise_or(union, edges)
            hough = cv2.HoughLinesP(
                edges,
                rho=1,
                theta=np.pi / 360.0,
                threshold=40,
                minLineLength=int(cfg.min_segment_len),
                maxLineGap=8,
            )
            if hough is not None:
                collected.append(hough.reshape(-1, 4).astype(np.float32))

        if self._lsd is not None:
            try:
                lsd_lines = self._lsd.detect(gray)[0]
                if lsd_lines is not None:
                    collected.append(lsd_lines.reshape(-1, 4).astype(np.float32))
            except cv2.error:
                pass

        union = cv2.dilate(union, np.ones((3, 3), np.uint8), iterations=1)
        if not collected:
            return np.zeros((0, 4), dtype=np.float32), union

        segments = np.vstack(collected)
        lengths = np.hypot(segments[:, 2] - segments[:, 0], segments[:, 3] - segments[:, 1])
        segments = segments[lengths >= cfg.min_segment_len]
        if len(segments) > cfg.max_segments:
            lengths = np.hypot(
                segments[:, 2] - segments[:, 0], segments[:, 3] - segments[:, 1]
            )
            segments = segments[np.argsort(-lengths)[: cfg.max_segments]]
        return segments, union

    def edge_coverage(self, segments: np.ndarray, edge_mask: np.ndarray) -> np.ndarray:
        """Fraction of each segment that actually runs along a detected edge."""
        if len(segments) == 0:
            return np.zeros(0, dtype=np.float32)

        n = self.config.edge_samples
        h, w = edge_mask.shape[:2]
        t = np.linspace(0.0, 1.0, n, dtype=np.float32)[None, :]
        xs = segments[:, 0:1] + (segments[:, 2:3] - segments[:, 0:1]) * t
        ys = segments[:, 1:2] + (segments[:, 3:4] - segments[:, 1:2]) * t
        xs = np.clip(np.rint(xs), 0, w - 1).astype(np.int32)
        ys = np.clip(np.rint(ys), 0, h - 1).astype(np.int32)
        return (edge_mask[ys, xs] > 0).mean(axis=1).astype(np.float32)

    # ---------------------------------------------------------------- grouping
    def _should_link(self, a: Segment, b: Segment, t_delta: float) -> bool:
        """Paper's linking function.

        gamma is the mean of the four endpoint-to-opposite-line perpendicular
        distances; two segments link when both are long relative to gamma.
        """
        len_a, len_b = segment_length(a), segment_length(b)
        if len_a < 1e-6 or len_b < 1e-6:
            return False

        x1 = point_line_distance(np.array([a[0], a[1]], dtype=np.float64), b)
        x2 = point_line_distance(np.array([a[2], a[3]], dtype=np.float64), b)
        y1 = point_line_distance(np.array([b[0], b[1]], dtype=np.float64), a)
        y2 = point_line_distance(np.array([b[2], b[3]], dtype=np.float64), a)
        gamma = 0.25 * (x1 + x2 + y1 + y2)
        if gamma < 1e-6:
            return True

        delta = t_delta * (len_a + len_b)
        return (len_a / gamma) > delta and (len_b / gamma) > delta

    @staticmethod
    def _angle_gap(a: float, b: float) -> float:
        gap = abs(a - b) % np.pi
        return min(gap, np.pi - gap)

    def _group(self, segments: np.ndarray, area: float) -> list[list[int]]:
        n = len(segments)
        parent = list(range(n))

        def find(i: int) -> int:
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        def union(i: int, j: int) -> None:
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[rj] = ri

        omega = (np.pi / 2.0) * (1.0 / max(area, 1.0) ** 0.25)
        t_delta = self.config.link_p * omega

        angles = np.array([segment_angle(s) for s in segments])
        centers = np.column_stack(
            [(segments[:, 0] + segments[:, 2]) / 2.0, (segments[:, 1] + segments[:, 3]) / 2.0]
        )
        lengths = np.array([segment_length(s) for s in segments])
        # Only ever test pairs that are plausibly collinear: similar direction and
        # centres no further apart than the two half-lengths plus a slack margin.
        order = np.argsort(angles)
        slack = 0.08 * np.sqrt(area)

        for oi in range(n):
            i = int(order[oi])
            for oj in range(oi + 1, n):
                j = int(order[oj])
                if self._angle_gap(angles[i], angles[j]) > 0.10:
                    break
                reach = 0.5 * (lengths[i] + lengths[j]) + slack
                if np.hypot(*(centers[i] - centers[j])) > reach:
                    continue
                if find(i) == find(j):
                    continue
                if self._should_link(segments[i], segments[j], t_delta):
                    union(i, j)

        groups: dict[int, list[int]] = {}
        for i in range(n):
            groups.setdefault(find(i), []).append(i)
        return list(groups.values())

    # ----------------------------------------------------------------- merging
    @staticmethod
    def _merge_group(segments: np.ndarray, members: list[int]) -> Segment:
        pts = np.vstack(
            [segments[members][:, :2], segments[members][:, 2:]]
        ).astype(np.float32)
        if len(pts) <= 2:
            return segments[members[0]].astype(np.float32)

        vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_HUBER, 0, 0.01, 0.01).flatten()
        direction = np.array([vx, vy], dtype=np.float64)
        origin = np.array([x0, y0], dtype=np.float64)
        t = (pts - origin) @ direction
        p_start = origin + t.min() * direction
        p_end = origin + t.max() * direction
        return np.array([p_start[0], p_start[1], p_end[0], p_end[1]], dtype=np.float32)

    # -------------------------------------------------------------------- main
    def detect(self, image: np.ndarray) -> np.ndarray:
        """Return merged line segments, longest first, as an (N, 4) float array."""
        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        area = float(gray.shape[0] * gray.shape[1])

        segments, edge_mask = self._raw_segments(gray)
        if len(segments) == 0:
            return segments

        for _ in range(max(1, self.config.link_rounds)):
            groups = self._group(segments, area)
            merged = np.array(
                [self._merge_group(segments, g) for g in groups], dtype=np.float32
            )
            if len(merged) == len(segments):
                segments = merged
                break
            segments = merged
            if len(segments) <= 4:
                break

        lengths = np.hypot(segments[:, 2] - segments[:, 0], segments[:, 3] - segments[:, 1])
        keep = lengths >= self.config.min_segment_len
        segments, lengths = segments[keep], lengths[keep]
        if len(segments) == 0:
            return segments

        coverage = self.edge_coverage(segments, edge_mask)
        solid = coverage >= self.config.min_edge_coverage
        if solid.sum() >= 4:
            segments, lengths = segments[solid], lengths[solid]
        return segments[np.argsort(-lengths)]
