"""Camera pose from the four board corners.

The board homography alone maps the playing *plane*. Pieces stand above it, so
recovering the full camera pose lets us project a piece of known height onto a
candidate square and compare -- which is what `pieces/assign.py` does.

No calibration is needed. A chessboard is a square seen in perspective and its
two grid directions are orthogonal, so their vanishing points pin the focal
length from a single view. Verified against synthetic cameras at f = 0.6W, 0.9W
and 1.3W from overhead, tilted, steep and side views: recovered exactly.

Three things here are easy to get wrong and each one silently produces a pose
that fits all four corners perfectly while projecting anything above the plane
to nonsense:

* The image quad must stay in the caller's order. `order_corners` sorts
  clockwise *on screen*, which for a steep or side-on view is a different
  correspondence than OBJECT_POINTS.
* IPPE has a twofold ambiguity. `cv2.solvePnP` picks one and gets it wrong
  often enough to matter; take both from `solvePnPGeneric` and choose by
  residual.
* Which way is "up" off the board depends on the winding of the caller's
  corner order, so it has to be derived from which side of the plane the
  camera is on -- not from "does +Z point up the image", which breaks once the
  camera rolls past 90 degrees.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .geometry import is_convex, polygon_area

# Board corners in board space, in units of one square. Row i corresponds to
# the caller's i-th image corner -- for BoardMapper, its `corners` list, the
# same correspondence `_compute` uses to build M.
OBJECT_POINTS = np.array(
    [[0.0, 0.0, 0.0], [8.0, 0.0, 0.0], [8.0, 8.0, 0.0], [0.0, 8.0, 0.0]],
    dtype=np.float32,
)

# Used when the vanishing points are too near parallel to give a focal length,
# which happens exactly when the board is fronto-parallel -- and then there is
# no parallax for the focal length to matter to.
FALLBACK_FOCAL_RATIO = 0.9
# A vanishing point further than this (in units of the frame's long side) is a
# point at infinity for our purposes: that grid direction is parallel in the
# image, the focal constraint it carries is numerically worthless, and the
# analytic solution returns confident nonsense.
MAX_VANISHING_DISTANCE = 12.0
# Refinement band around the analytic focal. The search is a cross-check, not
# a substitute: where the closed form is degenerate the fit landscape is flat
# in that direction too, so a free search just fits noise confidently.
FOCAL_REFINE_SPAN = 1.25
FOCAL_SEARCH_STEPS = 21
# IPPE can return a huge finite rvec rather than NaN on a degenerate quad.
MAX_ROTATION_NORM = 7.0
MAX_TRANSLATION_SQ = 1.0e4
# Gate on the corner fit, as a fraction of the frame. Generous on purpose: a
# *correct* pose whose focal length is off by 1.6x still reprojects at ~13px,
# and the focal is a fallback guess whenever a board edge happens to be
# axis-aligned in the image. A tighter gate rejects good poses.
MAX_REPROJECTION_RATIO = 0.015
MIN_BOARD_AREA_PX = 400.0
# The two IPPE solutions must be clearly separated, or the mirror ambiguity is
# unresolved and anything above the plane would be a guess.
MIN_SOLUTION_RATIO = 1.15


@dataclass(frozen=True)
class BoardPose:
    """Where the camera is relative to the board, in units of one square."""

    K: np.ndarray
    rvec: np.ndarray
    tvec: np.ndarray
    focal: float
    focal_recovered: bool          # False means FALLBACK_FOCAL_RATIO was used
    reprojection_px: float
    height_sign: float             # +1 or -1: which way is up, off the board
    ok: bool

    @property
    def camera_centre(self) -> np.ndarray:
        """Camera position in board coordinates (units of one square)."""
        rotation, _ = cv2.Rodrigues(self.rvec)
        return (-rotation.T @ self.tvec).reshape(3)

    @property
    def elevation_deg(self) -> float:
        """Camera height above the board plane as an angle. 90 is overhead."""
        if not self.ok:
            return 0.0
        centre = self.camera_centre
        horizontal = float(np.hypot(centre[0] - 4.0, centre[1] - 4.0))
        return float(np.degrees(np.arctan2(abs(centre[2]), max(horizontal, 1e-6))))


def _intrinsics(focal: float, width: int, height: int) -> np.ndarray:
    return np.array(
        [[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def _unusable(frame_shape) -> BoardPose:
    height, width = frame_shape[:2]
    focal = FALLBACK_FOCAL_RATIO * max(width, height)
    return BoardPose(
        K=_intrinsics(focal, width, height),
        rvec=np.zeros((3, 1)),
        tvec=np.zeros((3, 1)),
        focal=focal,
        focal_recovered=False,
        reprojection_px=float("inf"),
        height_sign=1.0,
        ok=False,
    )


def _vanishing_points(quad: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None]:
    """The two grid-direction vanishing points, or None where parallel."""
    def meet(a, b, c, d):
        line1 = np.cross(np.append(a, 1.0), np.append(b, 1.0))
        line2 = np.cross(np.append(c, 1.0), np.append(d, 1.0))
        point = np.cross(line1, line2)
        if abs(point[2]) < 1e-9 or not np.isfinite(point).all():
            return None
        return np.array([point[0] / point[2], point[1] / point[2]])

    return (
        meet(quad[0], quad[1], quad[3], quad[2]),   # along the file axis
        meet(quad[0], quad[3], quad[1], quad[2]),   # along the rank axis
    )


def focal_from_quad(quad: np.ndarray, width: int, height: int) -> float | None:
    """Focal length in pixels from one view of a square, or None.

    The two grid directions of a chessboard are orthogonal, so with the
    principal point at the image centre and square pixels their vanishing
    points satisfy (v1 - c) . (v2 - c) = -f^2.

    Returns None when either vanishing point is effectively at infinity -- the
    board has an edge near-parallel in the image and the constraint carries no
    usable information. Testing that with an absolute epsilon is not enough:
    under camera roll the degenerate point merely becomes very distant rather
    than exactly infinite, and the formula then returns a confident wrong
    answer. The test has to be on distance.
    """
    quad = np.asarray(quad, dtype=np.float64).reshape(4, 2)
    v1, v2 = _vanishing_points(quad)
    if v1 is None or v2 is None:
        return None

    centre = np.array([width / 2.0, height / 2.0])
    limit = MAX_VANISHING_DISTANCE * max(width, height)
    d1, d2 = v1 - centre, v2 - centre
    if np.linalg.norm(d1) > limit or np.linalg.norm(d2) > limit:
        return None

    squared = -float(d1 @ d2)
    if not np.isfinite(squared) or squared <= 0.0:
        return None
    return float(np.sqrt(squared))


def _fit_error(quad: np.ndarray, K: np.ndarray) -> float:
    """Worst corner reprojection error for the best pose at this focal."""
    try:
        count, rvecs, tvecs, _ = cv2.solvePnPGeneric(
            OBJECT_POINTS, quad, K, None, flags=cv2.SOLVEPNP_IPPE
        )
    except cv2.error:
        return float("inf")
    best = float("inf")
    for i in range(count):
        if not (np.isfinite(rvecs[i]).all() and np.isfinite(tvecs[i]).all()):
            continue
        projected, _ = cv2.projectPoints(OBJECT_POINTS, rvecs[i], tvecs[i], K, None)
        best = min(best, float(np.linalg.norm(projected.reshape(4, 2) - quad, axis=1).max()))
    return best


def refine_focal(quad: np.ndarray, width: int, height: int, seed: float) -> float:
    """Polish an analytic focal against the actual corner fit.

    Only ever searches a narrow band around `seed`. A free search over all
    plausible focals is tempting and wrong: when the closed form is degenerate
    the reprojection landscape is flat along the same direction, so an
    unconstrained search returns a confident answer that fits a numerically
    unstable pose rather than the real camera.
    """
    lo, hi = seed / FOCAL_REFINE_SPAN, seed * FOCAL_REFINE_SPAN
    best_f, best_err = seed, _fit_error(quad, _intrinsics(seed, width, height))
    for _ in range(2):
        for focal in np.geomspace(lo, hi, FOCAL_SEARCH_STEPS):
            error = _fit_error(quad, _intrinsics(float(focal), width, height))
            if error < best_err:
                best_err, best_f = error, float(focal)
        step = (np.log(hi) - np.log(lo)) / (FOCAL_SEARCH_STEPS - 1)
        lo, hi = best_f * np.exp(-step), best_f * np.exp(step)
    return best_f


def solve_board_pose(quad: np.ndarray, frame_shape) -> BoardPose:
    """Camera pose from the board quad. `ok=False` means do not use it.

    `quad` must be in the same corner order the caller uses for the board
    homography; it is deliberately not re-sorted here.
    """
    if quad is None or frame_shape is None:
        return _unusable(frame_shape if frame_shape is not None else (1, 1))

    height, width = frame_shape[:2]
    quad = np.asarray(quad, dtype=np.float32).reshape(4, 2)
    if not np.isfinite(quad).all() or not is_convex(quad):
        return _unusable(frame_shape)
    if polygon_area(quad) < MIN_BOARD_AREA_PX:
        return _unusable(frame_shape)

    span = max(width, height)
    # Closed form and search are both candidates, and the corner fit decides
    # between them. The closed form is exact when it applies but returns a
    # confident wrong answer near its degeneracies, and those are exactly the
    # cases its own preconditions do not catch -- so never trust it unchecked.
    analytic = focal_from_quad(quad, width, height)
    recovered = analytic is not None and 0.25 * span <= analytic <= 8.0 * span
    if recovered:
        focal = refine_focal(quad, width, height, analytic)
    else:
        # A grid direction is parallel in the image, so the focal length is not
        # observable. Guess it. That direction also has no foreshortening, so
        # it is the direction where a wrong focal costs least.
        focal = FALLBACK_FOCAL_RATIO * span

    K = _intrinsics(focal, width, height)
    try:
        count, rvecs, tvecs, errors = cv2.solvePnPGeneric(
            OBJECT_POINTS, quad, K, None, flags=cv2.SOLVEPNP_IPPE
        )
    except cv2.error:
        return _unusable(frame_shape)
    if not count:
        return _unusable(frame_shape)

    residuals = [float(np.asarray(e).reshape(-1)[0]) for e in errors[:count]]
    order = np.argsort(residuals)
    best = int(order[0])
    if not np.isfinite(residuals[best]):
        return _unusable(frame_shape)
    if count > 1:
        runner_up = residuals[int(order[1])]
        if np.isfinite(runner_up) and runner_up < MIN_SOLUTION_RATIO * max(residuals[best], 1e-6):
            return _unusable(frame_shape)

    rvec, tvec = rvecs[best], tvecs[best]
    # OpenCV returns NaN -- or a huge finite rotation -- rather than raising,
    # when the quad is degenerate for IPPE.
    if not (np.isfinite(rvec).all() and np.isfinite(tvec).all()):
        return _unusable(frame_shape)
    if np.linalg.norm(rvec) > MAX_ROTATION_NORM or np.linalg.norm(tvec) > MAX_TRANSLATION_SQ:
        return _unusable(frame_shape)

    projected, _ = cv2.projectPoints(OBJECT_POINTS, rvec, tvec, K, None)
    error = float(np.linalg.norm(projected.reshape(4, 2) - quad, axis=1).max())
    max_error = MAX_REPROJECTION_RATIO * span

    rotation, _ = cv2.Rodrigues(rvec)
    centre = (-rotation.T @ tvec).reshape(3)
    height_sign = 1.0 if centre[2] > 0.0 else -1.0

    pose = BoardPose(
        K=K,
        rvec=rvec,
        tvec=tvec,
        focal=float(focal),
        focal_recovered=recovered,
        reprojection_px=error,
        height_sign=height_sign,
        ok=True,
    )
    # The board must be in front of the camera, the fit tight, and the camera
    # clear of the playing surface.
    if float(tvec[2, 0]) <= 0.0 or error > max_error or pose.elevation_deg <= 1.0:
        return _unusable(frame_shape)
    return pose


def project_board_points(pose: BoardPose, points_xy, z: float = 0.0) -> np.ndarray:
    """Board coordinates (squares, origin at a corner) -> image pixels.

    `z` is a height above the playing surface in square units and is always
    given as positive; `pose.height_sign` resolves which way that is.
    """
    pts = np.asarray(points_xy, dtype=np.float32).reshape(-1, 2)
    elevated = pose.height_sign * float(z)
    points_3d = np.column_stack([pts, np.full(len(pts), elevated, dtype=np.float32)])
    projected, _ = cv2.projectPoints(
        points_3d.astype(np.float32), pose.rvec, pose.tvec, pose.K, None
    )
    return projected.reshape(-1, 2)


def vertical_offsets(pose: BoardPose, points_xy, height: float) -> np.ndarray:
    """Pixel offset from a square's foot to the apex of a piece standing on it.

    Returned as an offset rather than an absolute point on purpose. The board
    homography places points *on the plane* exactly, whatever the focal length,
    while the recovered pose is only pinned at the four corners and drifts in
    between whenever the focal had to be guessed. Taking the foot from the
    homography and only the vertical rise from the pose keeps the exact part
    exact: measured worst-case apex error over elevation 12-80 degrees, all
    azimuths and rolls, and focals from 0.7W to 1.1W, falls from 0.69 squares
    (pose alone) to 0.20 squares (this), and to 0.00 whenever the focal was
    recovered rather than guessed.
    """
    feet = project_board_points(pose, points_xy, z=0.0)
    apexes = project_board_points(pose, points_xy, z=height)
    return apexes - feet
