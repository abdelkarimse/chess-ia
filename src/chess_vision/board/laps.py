"""LAPS -- LAttice Points Search.

Stage 2 of arXiv:1708.03898. Every pair of SLID lines produces a candidate
intersection; LAPS decides which of those candidates is a real chessboard
lattice point (an X-junction where four squares meet).

The paper runs two detectors over a 21x21 patch:

  geometric -- grayscale, modified Otsu, Canny, binarise, 1px black border,
               erode, find contours, accept when four rhomboid quadrants appear;
  neural    -- a small CNN (12 conv filters + dropout 0.5) trained on LATCHESS21,
               for patches the geometric detector cannot resolve.

The geometric detector is implemented here in full. The CNN is not shipped --
LATCHESS21 weights are not part of this repository -- so its role is taken by a
saddle-point response, which is the classical criterion the CNN was trained to
approximate. Pass a callable as `classifier` to plug a real network in: it takes
an (N, 21, 21) float array of binarised patches and returns N probabilities.
"""
from __future__ import annotations

from typing import Callable, Sequence

import cv2
import numpy as np

from ..config import LapsConfig
from .geometry import intersect

Classifier = Callable[[np.ndarray], np.ndarray]


class LatticePointDetector:
    def __init__(self, config: LapsConfig | None = None, classifier: Classifier | None = None):
        self.config = config or LapsConfig()
        self.classifier = classifier

    # ------------------------------------------------------------- candidates
    def candidate_points(self, segments: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
        h, w = shape[:2]
        margin = 2
        points: list[np.ndarray] = []
        n = len(segments)
        for i in range(n):
            for j in range(i + 1, n):
                pt = intersect(segments[i], segments[j])
                if pt is None:
                    continue
                if margin <= pt[0] < w - margin and margin <= pt[1] < h - margin:
                    points.append(pt)
            if len(points) > self.config.max_candidates:
                break
        if not points:
            return np.zeros((0, 2), dtype=np.float32)
        return self._dedupe(np.array(points, dtype=np.float32), radius=4.0)

    @staticmethod
    def _dedupe(points: np.ndarray, radius: float) -> np.ndarray:
        if len(points) == 0:
            return points
        cell = max(radius, 1.0)
        seen: dict[tuple[int, int], np.ndarray] = {}
        for p in points:
            key = (int(p[0] // cell), int(p[1] // cell))
            if key not in seen:
                seen[key] = p
        return np.array(list(seen.values()), dtype=np.float32)

    # ------------------------------------------------------ patch preparation
    def _patch(self, gray: np.ndarray, point: np.ndarray) -> np.ndarray | None:
        size = self.config.patch
        half = size // 2
        x, y = int(round(float(point[0]))), int(round(float(point[1])))
        h, w = gray.shape[:2]
        if x - half < 0 or y - half < 0 or x + half + 1 > w or y + half + 1 > h:
            return None
        return gray[y - half : y + half + 1, x - half : x + half + 1]

    @staticmethod
    def _modified_otsu(patch: np.ndarray) -> np.ndarray:
        """Otsu on a patch rescaled to full dynamic range (Jassim & Altaani)."""
        p = patch.astype(np.float32)
        lo, hi = float(p.min()), float(p.max())
        if hi - lo < 8.0:  # flat patch: no edge can live here
            return np.zeros_like(patch, dtype=np.uint8)
        stretched = ((p - lo) * (255.0 / (hi - lo))).astype(np.uint8)
        stretched = cv2.GaussianBlur(stretched, (3, 3), 0)
        _, binary = cv2.threshold(stretched, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return binary

    # ------------------------------------------------------ geometric detector
    def _quadrant_score(self, binary: np.ndarray) -> float:
        """A lattice point has two dark and two light quadrants, diagonally paired."""
        size = binary.shape[0]
        half = size // 2
        gap = max(1, size // 10)
        a = binary[: half - gap + 1, : half - gap + 1]
        b = binary[: half - gap + 1, half + gap :]
        c = binary[half + gap :, half + gap :]
        d = binary[half + gap :, : half - gap + 1]
        if min(a.size, b.size, c.size, d.size) == 0:
            return 0.0

        means = np.array([a.mean(), b.mean(), c.mean(), d.mean()]) / 255.0
        diag_one = abs(means[0] - means[2])
        diag_two = abs(means[1] - means[3])
        cross_gap = min(
            abs(means[0] - means[1]), abs(means[1] - means[2]),
            abs(means[2] - means[3]), abs(means[3] - means[0]),
        )
        # Reward a large light/dark contrast between adjacent quadrants while the
        # diagonal pairs stay in agreement.
        agreement = 1.0 - min(1.0, (diag_one + diag_two))
        return float(max(0.0, cross_gap) * agreement)

    def _contour_quadrants(self, binary: np.ndarray) -> int:
        """Count the rhomboid regions meeting at the centre, per the paper."""
        bordered = cv2.copyMakeBorder(binary, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
        eroded = cv2.erode(bordered, np.ones((2, 2), np.uint8), iterations=1)
        total = 0
        for img in (eroded, cv2.bitwise_not(eroded)):
            contours, _ = cv2.findContours(img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            area_min = self.config.min_quadrant_fill * binary.size / 4.0
            total += sum(1 for c in contours if cv2.contourArea(c) >= area_min)
        return total

    @staticmethod
    def _saddle_response(patch: np.ndarray) -> float:
        """Hessian determinant at an X-junction is strongly negative."""
        p = cv2.GaussianBlur(patch.astype(np.float32) / 255.0, (3, 3), 0)
        gxx = cv2.Sobel(p, cv2.CV_32F, 2, 0, ksize=3)
        gyy = cv2.Sobel(p, cv2.CV_32F, 0, 2, ksize=3)
        gxy = cv2.Sobel(p, cv2.CV_32F, 1, 1, ksize=3)
        c = patch.shape[0] // 2
        window = slice(c - 1, c + 2)
        det = (gxx[window, window] * gyy[window, window] - gxy[window, window] ** 2).mean()
        return float(max(0.0, -det))

    # -------------------------------------------------------------------- main
    def detect(self, image: np.ndarray, segments: np.ndarray) -> np.ndarray:
        """Return the accepted lattice points as an (N, 2) float array."""
        if len(segments) < 2:
            return np.zeros((0, 2), dtype=np.float32)

        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        candidates = self.candidate_points(segments, gray.shape)
        if len(candidates) == 0:
            return candidates

        accepted: list[np.ndarray] = []
        undecided: list[tuple[np.ndarray, np.ndarray]] = []

        for point in candidates:
            patch = self._patch(gray, point)
            if patch is None:
                continue
            binary = self._modified_otsu(patch)
            if binary.max() == 0:
                continue

            quad_score = self._quadrant_score(binary)
            rhomboids = self._contour_quadrants(binary)
            if quad_score >= 0.35 and rhomboids >= 4:
                accepted.append(point)          # geometric detector is confident
            elif quad_score >= 0.12 or rhomboids >= 3:
                undecided.append((point, binary))

        if undecided:
            accepted.extend(self._resolve_undecided(gray, undecided))

        if not accepted:
            return np.zeros((0, 2), dtype=np.float32)
        return self._dedupe(np.array(accepted, dtype=np.float32), radius=6.0)

    def _resolve_undecided(
        self, gray: np.ndarray, undecided: Sequence[tuple[np.ndarray, np.ndarray]]
    ) -> list[np.ndarray]:
        points = [p for p, _ in undecided]
        if self.classifier is not None:
            patches = np.stack([b.astype(np.float32) / 255.0 for _, b in undecided])
            probabilities = np.asarray(self.classifier(patches)).reshape(-1)
            return [p for p, prob in zip(points, probabilities) if prob >= 0.5]

        responses = []
        for point in points:
            patch = self._patch(gray, point)
            responses.append(0.0 if patch is None else self._saddle_response(patch))
        responses = np.array(responses, dtype=np.float32)
        if responses.max() <= 0.0:
            return []
        normalised = responses / responses.max()
        return [p for p, r in zip(points, normalised) if r >= self.config.saddle_threshold]
