"""How often does a detected piece land on the right square?

Renders boards with a real 3-D camera (tools/_scene.py), hands the *ground
truth* boxes to each mapping method, and counts correct squares. Using perfect
boxes is the point: it isolates the geometry from the detector's own errors.

    python tools/benchmark_assignment.py

Compares the old fixed-lift anchor against pose-based assignment, per camera
elevation. No camera, no model weights, no network.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import chess
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from _scene import board_camera, render_scene                     # noqa: E402
from chess_vision.board.mapper import BoardMapper                 # noqa: E402
from chess_vision.board.pose import solve_board_pose              # noqa: E402
from chess_vision.config import AssignConfig, PieceConfig         # noqa: E402
from chess_vision.pieces.assign import assign_squares, build_projections  # noqa: E402
from chess_vision.pieces.shapes import shapes_in_squares          # noqa: E402

FRAME = (1280, 720)
ELEVATIONS = (75, 60, 45, 35, 25, 18, 12)
AZIMUTHS = (0, 20, 45, 90, 135)
ROLLS = (0, 15, 180)
NOISE_PX = (0.0, 2.0)


@dataclass
class Det:
    x1: int; y1: int; x2: int; y2: int
    base_x: int; base_y: int
    conf: float; piece_type: int; color: bool


def positions():
    start = chess.Board()
    mid = chess.Board("r2q1rk1/pp2bppp/2n1bn2/2pp4/3P4/2N1PN2/PPQ1BPPP/R1B2RK1 w - - 0 1")
    end = chess.Board("8/5k2/3p4/1p1Pp2p/pP2Pp1P/P4P1K/8/8 w - - 0 1")
    for name, board in (("start", start), ("mid", mid), ("end", end)):
        yield name, {s: board.piece_at(s).piece_type for s in chess.SQUARES if board.piece_at(s)}


def legacy_square(mapper, det, lift):
    width = det.x2 - det.x1
    return mapper.pixel_to_square(
        (det.x1 + det.x2) // 2, det.y2 - max(4, width * lift)
    )


def main() -> int:
    shapes = shapes_in_squares(57.0)
    cfg = AssignConfig()
    lift = PieceConfig().base_lift_ratio
    calibration = str(ROOT / ".benchmark_corners.npz")

    per_alpha: dict[int, list[int]] = {a: [0, 0, 0] for a in ELEVATIONS}  # total, legacy, new
    unassigned = 0
    pose_failures = 0
    rng = np.random.default_rng(7)

    for alpha in ELEVATIONS:
        for azimuth in AZIMUTHS:
            for roll in ROLLS:
                for noise in NOISE_PX:
                    for _name, placement in positions():
                        camera = board_camera(alpha, azimuth, roll, 16.0, FRAME)
                        scene, corners, boxes = render_scene(
                            camera, placement, shapes, FRAME, seed=alpha + azimuth
                        )
                        if len(boxes) < 4:
                            continue
                        Path(calibration).unlink(missing_ok=True)
                        mapper = BoardMapper(calibration, warp_size=800)
                        mapper.set_corners([tuple(c) for c in corners])
                        shapes_for_pose = shapes
                        mapper.ensure_pose((FRAME[1], FRAME[0]), shapes_for_pose)
                        rotation = mapper.infer_rotation([
                            ((x1 + x2) / 2, y2, chess.square_rank(sq) <= 1, 0.9)
                            for sq, (x1, y1, x2, y2) in boxes.items()
                        ])
                        if rotation is None:
                            continue           # orientation undecided; not what this measures
                        mapper.set_corners(mapper.corners, rotation)
                        mapper.ensure_pose((FRAME[1], FRAME[0]), shapes_for_pose)

                        detections, truth = [], []
                        for square, (x1, y1, x2, y2) in boxes.items():
                            jitter = rng.normal(0, noise, 4) if noise else np.zeros(4)
                            x1, y1, x2, y2 = (
                                float(x1 + jitter[0]), float(y1 + jitter[1]),
                                float(x2 + jitter[2]), float(y2 + jitter[3]),
                            )
                            if x2 - x1 < 2 or y2 - y1 < 2:
                                continue
                            detections.append(Det(
                                int(x1), int(y1), int(x2), int(y2),
                                int((x1 + x2) // 2), int(y2),
                                0.9, placement[square], True,
                            ))
                            truth.append(square)

                        projections = mapper.projections
                        if projections is None:
                            pose_failures += 1
                        results = (
                            assign_squares(detections, projections, cfg)
                            if projections is not None else None
                        )

                        for i, det in enumerate(detections):
                            per_alpha[alpha][0] += 1
                            if legacy_square(mapper, det, lift) == truth[i]:
                                per_alpha[alpha][1] += 1
                            if results is None:
                                if legacy_square(mapper, det, lift) == truth[i]:
                                    per_alpha[alpha][2] += 1
                            else:
                                if results[i].square is None:
                                    unassigned += 1
                                elif results[i].square == truth[i]:
                                    per_alpha[alpha][2] += 1

    Path(calibration).unlink(missing_ok=True)

    print(f"{'elevation':>10} {'pieces':>8} {'old anchor':>12} {'pose+assign':>13}")
    worst_new = 100.0
    for alpha in ELEVATIONS:
        total, legacy, new = per_alpha[alpha]
        if not total:
            continue
        old_pct, new_pct = 100 * legacy / total, 100 * new / total
        worst_new = min(worst_new, new_pct)
        print(f"{alpha:9d}° {total:8d} {old_pct:11.1f}% {new_pct:12.1f}%")

    grand = [sum(v[i] for v in per_alpha.values()) for i in range(3)]
    print(f"\n{'overall':>10} {grand[0]:8d} {100*grand[1]/grand[0]:11.1f}% {100*grand[2]/grand[0]:12.1f}%")
    print(f"unassigned: {unassigned}   pose unusable in {pose_failures} scenes")
    return 0 if grand[2] > grand[1] else 1


if __name__ == "__main__":
    raise SystemExit(main())
