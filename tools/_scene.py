"""A synthetic board with a real 3-D camera, for testing square assignment.

`benchmark_detector.py` paints its pieces onto the flat board image before the
perspective warp, so they have no height, no parallax and no occlusion. That
is fine for finding the board and useless for deciding which square a piece is
standing on. Here the camera is explicit, pieces are solids, and occlusion
falls out of drawing them back to front.
"""
from __future__ import annotations

import chess
import cv2
import numpy as np

RING = 28


def board_camera(alpha_deg, azimuth_deg, roll_deg, distance_sq, frame_wh, hfov_deg=65.0):
    """Camera looking at the board centre. Returns (rvec, tvec, K)."""
    width, height = frame_wh
    focal = (width / 2.0) / np.tan(np.radians(hfov_deg) / 2.0)
    K = np.array([[focal, 0, width / 2.0], [0, focal, height / 2.0], [0, 0, 1.0]])

    alpha, azimuth = np.radians(alpha_deg), np.radians(azimuth_deg)
    centre = np.array([
        4.0 + distance_sq * np.cos(alpha) * np.cos(azimuth),
        4.0 + distance_sq * np.cos(alpha) * np.sin(azimuth),
        distance_sq * np.sin(alpha),
    ])
    forward = np.array([4.0, 4.0, 0.0]) - centre
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, np.array([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    roll = np.radians(roll_deg)
    right, up = (
        np.cos(roll) * right + np.sin(roll) * up,
        -np.sin(roll) * right + np.cos(roll) * up,
    )
    rotation = np.stack([right, -up, forward])
    rvec, _ = cv2.Rodrigues(rotation)
    return rvec, (-rotation @ centre).reshape(3, 1), K, centre


def _piece_silhouette(u, v, height, radius, rvec, tvec, K):
    """Projected outline of a turned piece: base disc, waist, apex disc."""
    angles = np.linspace(0, 2 * np.pi, RING, endpoint=False)
    rings = [
        (0.00, radius),
        (0.45 * height, 0.72 * radius),
        (0.80 * height, 0.42 * radius),
        (height, 0.26 * radius),
    ]
    points = np.concatenate([
        np.stack([u + r * np.cos(angles), v + r * np.sin(angles), np.full(RING, z)], -1)
        for z, r in rings
    ])
    projected, _ = cv2.projectPoints(points.astype(np.float32), rvec, tvec, K, None)
    return projected.reshape(-1, 2)


def render_scene(camera, placement, shapes, frame_wh=(1280, 720), seed=0,
                 light_amp=0.45, blur=0, rim=0.55):
    """-> (scene_bgr, true_corners, {square: (x1,y1,x2,y2)} visible boxes).

    `placement` is {chess.Square: piece_type}. Ground-truth boxes are the
    *visible* extent of each piece after nearer pieces are drawn over it,
    which is exactly what a perfect detector would report.
    """
    rvec, tvec, K, centre = camera
    width, height = frame_wh
    rng = np.random.default_rng(seed)

    # --- board surface, drawn through the plane homography ---
    texture = 96
    board = np.zeros((8 * texture, 8 * texture, 3), np.uint8)
    for r in range(8):
        for c in range(8):
            board[r * texture:(r + 1) * texture, c * texture:(c + 1) * texture] = (
                (238, 240, 243) if (r + c) % 2 == 0 else (96, 124, 158)
            )
    plane = np.float32([[0, 0], [8, 0], [8, 8], [0, 8]])
    corners, _ = cv2.projectPoints(
        np.column_stack([plane, np.zeros(4)]).astype(np.float32), rvec, tvec, K, None
    )
    corners = corners.reshape(4, 2)

    scene = np.full((height, width, 3), (168, 176, 186), np.uint8)
    # A rim around the playing surface, so the board edge is not the image edge.
    outer = np.float32([[-rim, -rim], [8 + rim, -rim], [8 + rim, 8 + rim], [-rim, 8 + rim]])
    outer_px, _ = cv2.projectPoints(
        np.column_stack([outer, np.zeros(4)]).astype(np.float32), rvec, tvec, K, None
    )
    cv2.fillConvexPoly(scene, np.int32(outer_px.reshape(4, 2)), (58, 86, 125), cv2.LINE_AA)

    homography = cv2.getPerspectiveTransform(
        np.float32([[0, 0], [8 * texture, 0], [8 * texture, 8 * texture], [0, 8 * texture]]),
        corners.astype(np.float32),
    )
    warped = cv2.warpPerspective(board, homography, (width, height))
    mask = cv2.warpPerspective(
        np.full((8 * texture, 8 * texture), 255, np.uint8), homography, (width, height)
    )
    scene[mask > 0] = warped[mask > 0]

    # --- pieces, painter's algorithm: furthest from the camera first ---
    def depth(square):
        col, row = chess.square_file(square), 7 - chess.square_rank(square)
        return -np.linalg.norm(np.array([col + 0.5, row + 0.5, 0.0]) - centre)

    # Painter's algorithm into an id buffer: each piece claims the pixels it
    # covers, later (nearer) pieces overwrite earlier ones, so what remains
    # under a piece's id is exactly what a camera would see of it.
    ids = np.zeros((height, width), np.int32)
    ordered = sorted(placement, key=depth)
    drawn: list[int] = []
    for square in ordered:
        piece_type = placement[square]
        piece_height, radius = shapes[piece_type]
        col, row = chess.square_file(square), 7 - chess.square_rank(square)
        outline = _piece_silhouette(
            col + 0.5, row + 0.5, piece_height, radius, rvec, tvec, K
        )
        if not np.isfinite(outline).all() or np.abs(outline).max() > 1e5:
            continue
        hull = cv2.convexHull(outline.astype(np.float32)).astype(np.int32)
        drawn.append(square)
        cv2.fillConvexPoly(ids, hull, len(drawn), cv2.LINE_AA)
        shade = 232 if square % 2 else 34
        cv2.fillConvexPoly(scene, hull, (shade, shade, shade), cv2.LINE_AA)
        cv2.polylines(scene, [hull], True, (70, 70, 70), 2, cv2.LINE_AA)

    visible: dict[int, tuple[int, int, int, int]] = {}
    for index, square in enumerate(drawn, start=1):
        ys, xs = np.nonzero(ids == index)
        if len(xs) < 25:
            continue                      # essentially entirely hidden
        visible[square] = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))

    grid_y, grid_x = np.mgrid[0:height, 0:width].astype(np.float32)
    light = (1 - light_amp * 0.5) + light_amp * np.exp(
        -(((grid_x - width * 0.33) ** 2) / 7e5 + ((grid_y - height * 0.35) ** 2) / 5e5)
    )
    scene = np.clip(scene.astype(np.float32) * light[..., None], 0, 255)
    scene = np.clip(scene + rng.normal(0, 3.0, scene.shape), 0, 255).astype(np.uint8)
    if blur:
        scene = cv2.GaussianBlur(scene, (blur, blur), 0)

    return scene, corners.astype(np.float32), visible
