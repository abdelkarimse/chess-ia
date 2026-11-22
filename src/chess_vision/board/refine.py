"""Snap a coarse board quadrilateral onto the exact 8x8 playable grid.

CPS maximises lattice-point density, so when the outer ranks are hidden under
pieces the winning frame is the empty middle of the board, and when the board has
a painted rim the frame can land on the rim instead of the playing surface. The
paper resolves this by expanding the detected grid outward; this module does it
by locking a 9-line comb onto the image.

The comb search uses three signals, in order of strength:

  on-line energy   -- all 9 lines must sit on gradient peaks;
  off-line quiet   -- the midpoint between consecutive lines must *not* be a line,
                      which rules out a comb that skips every other grid line;
  checkerboard fit -- the 64 cells must alternate light and dark, which rules out
                      a comb shifted by one square onto the rim.
"""
from __future__ import annotations

import cv2
import numpy as np

from .geometry import is_convex, order_corners, polygon_area

CANVAS = 800
QUAD_SIDE = 280          # leaves ~0.9 quad widths of context on every side
MIDPOINT_WEIGHT = 0.9
COMB_CANDIDATES = 12
RING_PENALTY = 0.7
MIN_BOARD_FIT = 0.25

# Geometry for board_fit(): the quad is warped to SCORE_SIDE inside a
# SCORE_CANVAS square, so the one-cell ring that _board_edge_fit needs stays
# inside the image. Scoring a quad warped tight to its own bounds returns 0.0,
# because that ring falls outside and _cell_means degenerates.
SCORE_CANVAS = 640
SCORE_SIDE = 480


def _peak_profile(values: np.ndarray, window: int = 5) -> np.ndarray:
    kernel = np.ones((1, window), dtype=np.uint8)
    dilated = cv2.dilate(values.reshape(1, -1).astype(np.float32), kernel).reshape(-1)
    return dilated / (dilated.max() + 1e-6)


def _gradient_profiles(canvas_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vertical and horizontal edge energy, in CIELAB b plus luminance."""
    gray = cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2GRAY)
    b_channel = cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2LAB)[:, :, 2].astype(np.float32)

    gx = np.abs(cv2.Sobel(b_channel, cv2.CV_32F, 1, 0, ksize=3)) + np.abs(
        cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    )
    gy = np.abs(cv2.Sobel(b_channel, cv2.CV_32F, 0, 1, ksize=3)) + np.abs(
        cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    )

    inset = canvas_bgr.shape[0] // 3
    return gx[inset:-inset, :].mean(axis=0), gy[:, inset:-inset].mean(axis=1)


def _comb_candidates(
    profile: np.ndarray, step_min: int, step_max: int, count: int
) -> list[np.ndarray]:
    """Top `count` evenly spaced 9-line combs, strongest first."""
    peaks = _peak_profile(profile)
    length = len(profile)

    # The board edge can fall just outside the canvas when the coarse quad sits
    # off-centre inside it. Allow the comb to overhang by one square on each
    # side: the warp replicates the border, so those lines simply score nothing.
    overhang = float(step_max)
    starts = np.arange(-overhang, length, 2, dtype=np.float32)
    steps = np.arange(step_min, step_max + 1, 2, dtype=np.float32)

    line_index = np.arange(9, dtype=np.float32)
    mid_index = np.arange(8, dtype=np.float32) + 0.5
    lines = starts[:, None, None] + steps[None, :, None] * line_index[None, None, :]
    mids = starts[:, None, None] + steps[None, :, None] * mid_index[None, None, :]

    valid = lines[:, :, -1] <= length - 1 + overhang
    clipped_lines = np.clip(lines, 0, length - 1).astype(np.int32)
    clipped_mids = np.clip(mids, 0, length - 1).astype(np.int32)

    scores = peaks[clipped_lines].sum(axis=2) - MIDPOINT_WEIGHT * peaks[clipped_mids].sum(axis=2)
    scores[~valid] = -np.inf

    results: list[np.ndarray] = []
    flat_order = np.argsort(scores, axis=None)[::-1]
    for flat in flat_order:
        if len(results) >= count:
            break
        i, j = np.unravel_index(flat, scores.shape)
        if not np.isfinite(scores[i, j]):
            break
        comb = starts[i] + steps[j] * line_index
        # Reject combs that merely nudge one already accepted.
        if any(np.abs(comb - other).max() < steps[j] * 0.3 for other in results):
            continue
        results.append(comb)
    return results


def _cell_means(gray: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray | None:
    """Mean brightness of each cell in a grid, sampled at the cell's four corners.

    Pieces stand in the middle of a square, so a centre sample reads the piece
    rather than the square. The corners stay clear of both piece and grid line.
    """
    integral = cv2.integral(gray.astype(np.float32))
    height, width = gray.shape
    # Corner bands: outside the piece that stands in the middle of the square,
    # inside the grid lines that bound it.
    bands = ((0.08, 0.26), (0.74, 0.92))
    rows, cols = len(ys) - 1, len(xs) - 1
    cells = np.zeros((rows, cols), dtype=np.float32)

    for row in range(rows):
        y0, y1 = float(ys[row]), float(ys[row + 1])
        for col in range(cols):
            x0, x1 = float(xs[col]), float(xs[col + 1])
            samples: list[float] = []
            for ya, yb in bands:
                for xa, xb in bands:
                    iy0 = int(np.clip(y0 + ya * (y1 - y0), 0, height - 1))
                    iy1 = int(np.clip(y0 + yb * (y1 - y0), 0, height - 1))
                    ix0 = int(np.clip(x0 + xa * (x1 - x0), 0, width - 1))
                    ix1 = int(np.clip(x0 + xb * (x1 - x0), 0, width - 1))
                    if iy1 <= iy0 or ix1 <= ix0:
                        continue
                    block = (
                        integral[iy1, ix1] - integral[iy0, ix1]
                        - integral[iy1, ix0] + integral[iy0, ix0]
                    )
                    samples.append(block / float((iy1 - iy0) * (ix1 - ix0)))
            if not samples:
                return None
            # Median, not mean: a piece or its shadow may still reach one corner.
            cells[row, col] = float(np.median(samples))
    return cells


def _checker_correlation(cells: np.ndarray, pattern: np.ndarray) -> float:
    centred = cells - cells.mean()
    spread = np.linalg.norm(centred)
    if spread < 1e-6:
        return 0.0
    return abs(float((centred * pattern).sum())) / (spread * np.sqrt(cells.size))


def _board_edge_fit(gray: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> float:
    """How much this comb looks like a chessboard that *stops* where it says.

    The 64 cells inside must alternate light and dark; the ring of cells just
    outside must not, because beyond the playing surface there is a rim, a
    table, or nothing. The second half is what pins the comb to the board edge
    instead of letting it slide one square outward.
    """
    step_x = float(xs[1] - xs[0])
    step_y = float(ys[1] - ys[0])
    xs_ext = np.concatenate(([xs[0] - step_x], xs, [xs[-1] + step_x]))
    ys_ext = np.concatenate(([ys[0] - step_y], ys, [ys[-1] + step_y]))

    cells = _cell_means(gray, xs_ext, ys_ext)
    if cells is None:
        return 0.0

    parity = np.indices(cells.shape).sum(axis=0) % 2
    pattern = np.where(parity == 0, 1.0, -1.0)

    inner_fit = _checker_correlation(cells[1:9, 1:9], pattern[1:9, 1:9])

    ring_mask = np.ones(cells.shape, dtype=bool)
    ring_mask[1:9, 1:9] = False
    ring_fit = _checker_correlation(cells[ring_mask], pattern[ring_mask])

    return inner_fit - RING_PENALTY * ring_fit


def refine_playable_quad(
    frame_bgr: np.ndarray, coarse_quad: np.ndarray
) -> tuple[np.ndarray, float]:
    """Snap a coarse quad onto the 8x8 playing surface.

    Returns the corners in original frame pixels and the board-edge fit that
    produced them, so a caller running several stages can keep the best one.
    A fit of -inf means the coarse quad was handed back unchanged.
    """
    quad = order_corners(coarse_quad)

    offset = (CANVAS - QUAD_SIDE) // 2
    destination = np.array(
        [
            [offset, offset],
            [offset + QUAD_SIDE, offset],
            [offset + QUAD_SIDE, offset + QUAD_SIDE],
            [offset, offset + QUAD_SIDE],
        ],
        dtype=np.float32,
    )
    to_canvas = cv2.getPerspectiveTransform(quad, destination)
    to_frame = cv2.getPerspectiveTransform(destination, quad)
    # Replicate the border: zero-fill outside the photo would draw a hard edge
    # straight across the canvas and the comb search would lock onto it.
    canvas = cv2.warpPerspective(
        frame_bgr, to_canvas, (CANVAS, CANVAS), borderMode=cv2.BORDER_REPLICATE
    )

    vertical, horizontal = _gradient_profiles(canvas)
    # The true board is somewhere between half and three times the coarse quad.
    step_min = max(8, int(QUAD_SIDE * 0.5 / 8))
    step_max = min((CANVAS - 1) // 8, int(QUAD_SIDE * 2.6 / 8))

    x_combs = _comb_candidates(vertical, step_min, step_max, COMB_CANDIDATES)
    y_combs = _comb_candidates(horizontal, step_min, step_max, COMB_CANDIDATES)
    if not x_combs or not y_combs:
        return quad, -np.inf

    gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    best_fit, best_pair = -np.inf, None
    for xs in x_combs:
        for ys in y_combs:
            aspect = (xs[-1] - xs[0]) / max(ys[-1] - ys[0], 1e-6)
            if not 0.6 <= aspect <= 1.6:
                continue  # a warped board stays roughly square in canvas space
            fit = _board_edge_fit(gray, xs, ys)
            if fit > best_fit:
                best_fit, best_pair = fit, (xs, ys)

    if best_pair is None or best_fit < MIN_BOARD_FIT:
        return quad, -np.inf  # no convincing grid; keep what CPS found

    xs, ys = best_pair
    corners_canvas = np.array(
        [[[xs[0], ys[0]], [xs[8], ys[0]], [xs[8], ys[8]], [xs[0], ys[8]]]], dtype=np.float32
    )
    refined = order_corners(cv2.perspectiveTransform(corners_canvas, to_frame)[0])
    return refined, float(best_fit)


def board_fit(frame_bgr: np.ndarray, quad: np.ndarray) -> float:
    """Score an already-known quad as a chessboard. One comb, no search.

    `refine_playable_quad` costs ~0.7s because it searches 12x12 comb pairs.
    Here the grid is already known, so the nine lines are just linspace and
    there is a single `_board_edge_fit` call -- about 6ms, cheap enough to run
    continuously and ask "is the board still where we think it is?".

    Measured on synthetic boards, empty and fully populated, tilt 0.05 to 0.50:
    a correct quad scores 0.96..0.99, a 20px error at most 0.07, and a quad
    slid one whole square at most 0.28.
    """
    if frame_bgr is None or quad is None:
        return -np.inf
    quad = np.asarray(quad, dtype=np.float32).reshape(4, 2)
    if not is_convex(quad) or polygon_area(quad) < 1.0:
        return -np.inf

    offset = (SCORE_CANVAS - SCORE_SIDE) / 2.0
    destination = np.array(
        [
            [offset, offset],
            [offset + SCORE_SIDE, offset],
            [offset + SCORE_SIDE, offset + SCORE_SIDE],
            [offset, offset + SCORE_SIDE],
        ],
        dtype=np.float32,
    )
    canvas = cv2.warpPerspective(
        frame_bgr,
        cv2.getPerspectiveTransform(order_corners(quad), destination),
        (SCORE_CANVAS, SCORE_CANVAS),
        borderMode=cv2.BORDER_REPLICATE,
    )
    lines = offset + np.arange(9) * (SCORE_SIDE / 8.0)
    gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    return float(_board_edge_fit(gray, lines, lines))


def guess_black_at_bottom(
    frame_bgr: np.ndarray, quad: np.ndarray, piece_points: list | None = None
) -> bool:
    """True when black's army sits on the near (bottom) side of the picture."""
    if piece_points and len(piece_points) >= 6:
        pts = np.array([[p[0], p[1]] for p in piece_points], dtype=np.float32)
        is_white = np.array([bool(p[2]) for p in piece_points])
        whites, blacks = pts[is_white], pts[~is_white]
        if len(whites) >= 2 and len(blacks) >= 2:
            return bool(np.median(blacks[:, 1]) > np.median(whites[:, 1]))

    size = 640
    destination = np.array([[0, 0], [size, 0], [size, size], [0, size]], dtype=np.float32)
    warped = cv2.warpPerspective(
        frame_bgr, cv2.getPerspectiveTransform(order_corners(quad), destination), (size, size)
    )
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    two_ranks = size // 4
    return bool(gray[-two_ranks:, :].mean() < gray[:two_ranks, :].mean())
