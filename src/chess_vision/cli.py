"""Command line entry point."""
from __future__ import annotations

import argparse
from dataclasses import replace

from .config import Settings


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="chess-vision",
        description="Detect a physical chessboard from a camera and advise on the position.",
    )
    sub = parser.add_subparsers(dest="command")

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--source", help="camera URL or device index")
    common.add_argument("--model", help="path to the YOLO piece weights")
    common.add_argument("--conf", type=float, help="piece detection confidence threshold")

    web = sub.add_parser("web", parents=[common], help="run the browser interface (default)")
    web.add_argument("--host", default=None)
    web.add_argument("--port", type=int, default=None)

    detect = sub.add_parser("detect", parents=[common], help="detect the board in one image")
    detect.add_argument("image", help="path to a still photo")
    detect.add_argument("--out", help="write an annotated copy here")

    return parser


def settings_from_args(args: argparse.Namespace) -> Settings:
    settings = Settings()
    if getattr(args, "source", None):
        settings = settings.with_camera_source(args.source)
    if getattr(args, "model", None):
        settings = replace(settings, pieces=replace(settings.pieces, model_path=args.model))
    if getattr(args, "conf", None):
        settings = replace(settings, pieces=replace(settings.pieces, conf=args.conf))
    if getattr(args, "host", None) or getattr(args, "port", None):
        settings = replace(
            settings,
            web=replace(
                settings.web,
                host=args.host or settings.web.host,
                port=args.port or settings.web.port,
            ),
        )
    return settings


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    command = args.command or "web"
    settings = settings_from_args(args)

    if command == "web":
        from .web import serve

        print(f"Chess Vision -> http://{settings.web.host}:{settings.web.port}")
        serve(settings)
    elif command == "detect":
        return _detect_still(args, settings)
    return 0


def _detect_still(args, settings: Settings) -> int:
    import cv2

    from .board import ChessboardDetector

    image = cv2.imread(args.image)
    if image is None:
        print(f"Could not read {args.image}")
        return 1

    result = ChessboardDetector(settings.detector).detect(image)
    for stage in result.stages:
        print(
            f"  stage {stage.index}: {stage.segments:4d} lines, "
            f"{stage.lattice_points:4d} lattice points, "
            f"score {stage.score:.3e}, error {stage.error:.3f}"
        )
    if not result.found:
        print("Board not found.")
        return 1

    print(f"method={result.method}  {result.elapsed_s:.2f}s  corners={result.as_corner_list()}")
    print(f"black_at_bottom={result.black_at_bottom}")

    if args.out:
        import numpy as np

        annotated = image.copy()
        quad = np.int32(result.quad).reshape(-1, 1, 2)
        cv2.polylines(annotated, [quad], True, (90, 220, 255), 3, cv2.LINE_AA)
        for point in result.as_corner_list():
            cv2.circle(annotated, point, 7, (60, 60, 255), -1, cv2.LINE_AA)
        cv2.imwrite(args.out, annotated)
        print(f"wrote {args.out}")
    return 0
