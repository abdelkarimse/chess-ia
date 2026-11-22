"""Board-corner accuracy on boards whose pieces are solid, not painted on.

`benchmark_detector.py` renders pieces as flat discs on the board surface, so
nothing ever hides the board's edge and the geometric detector scores a 3.6px
median. Real pieces stand up and hide exactly the edges the detector needs.
This measures that gap -- and it is the target the trained corner model has to
beat.

    python tools/benchmark_board3d.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import chess
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from _scene import board_camera, render_scene                # noqa: E402
from chess_vision.board.detector import ChessboardDetector   # noqa: E402
from chess_vision.config import LockConfig                  # noqa: E402
from chess_vision.board.geometry import order_corners        # noqa: E402
from chess_vision.board.refine import board_fit              # noqa: E402
from chess_vision.pieces.shapes import shapes_in_squares     # noqa: E402

FRAME = (1280, 720)
LOCK_FIT = LockConfig().lock_fit
CASES = [
    ("overhead, full", 75, 20, "start"),
    ("high, full", 60, 35, "start"),
    ("tilted, full", 45, 25, "start"),
    ("tilted, sparse", 45, 25, "end"),
    ("low, full", 25, 20, "start"),
    ("low, sparse", 25, 20, "end"),
    ("side on, full", 35, 90, "start"),
]
POSITIONS = {
    "start": chess.Board(),
    "end": chess.Board("8/5k2/3p4/1p1Pp2p/pP2Pp1P/P4P1K/8/8 w - - 0 1"),
}


def main() -> int:
    shapes = shapes_in_squares(57.0)
    detector = ChessboardDetector()
    # A quad under half a square out is fine, whatever board_fit says about
    # it -- comparing scores between two near-identical quads is noise. What
    # matters is whether a quad that IS badly wrong gets rejected.
    print(f"{'case':16s} {'corner err':>11} {'in squares':>11} "
          f"{'fit(found)':>11} {'verdict':>18}")
    rows = []
    for name, alpha, azimuth, position in CASES:
        board = POSITIONS[position]
        placement = {s: board.piece_at(s).piece_type
                     for s in chess.SQUARES if board.piece_at(s)}
        camera = board_camera(alpha, azimuth, 0, 16.0, FRAME)
        scene, corners, _boxes = render_scene(camera, placement, shapes, FRAME)

        result = detector.detect(scene)
        if not result.found:
            print(f"{name:16s} {'NOT FOUND':>11}")
            rows.append((name, np.inf, False))
            continue

        truth = order_corners(corners)
        found = order_corners(result.quad)
        error = float(np.linalg.norm(found - truth, axis=1).mean())
        side = float(np.linalg.norm(truth[1] - truth[0])) / 8.0
        fit_found = board_fit(scene, result.quad)
        fit_true = board_fit(scene, corners)
        squares = error / side
        accurate = squares <= 0.5
        rejected = fit_found < LOCK_FIT
        if accurate:
            verdict = "good" if not rejected else "good but rejected"
        else:
            verdict = "bad, rejected" if rejected else "BAD AND ACCEPTED"
        ok = accurate or rejected
        rows.append((name, squares, ok))
        print(f"{name:16s} {error:10.1f}px {squares:10.2f}sq "
              f"{fit_found:11.3f} {verdict:>18}")

    worst = max(r[1] for r in rows)
    unsafe = [r[0] for r in rows if not r[2]]
    print(f"\nworst corner error: {worst:.2f} squares "
          f"(above 0.5 shifts the whole grid by a square)")
    if unsafe:
        print(f"ACCEPTED WHILE WRONG: {', '.join(unsafe)}")
    else:
        print(f"every quad was either accurate or rejected by board_fit "
              f"(lock_fit = {LOCK_FIT})")
    return 1 if unsafe else 0


if __name__ == "__main__":
    raise SystemExit(main())
