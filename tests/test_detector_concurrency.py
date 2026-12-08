"""The board-lock thread and the auto-detect request share one
ChessboardDetector. Without serialisation the two land inside OpenCV at the
same time and the process dies with SIGSEGV -- no traceback, just an empty
HTTP response. Pin that detect() stays safe to call from several threads.
"""
from __future__ import annotations

import sys
import threading
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from chess_vision.board.detector import ChessboardDetector  # noqa: E402

THREADS = 4
ROUNDS = 2


def _board(seed: int) -> np.ndarray:
    """A skewed checkerboard: real edges, so the full detect path runs."""
    square, count = 60, 8
    image = np.zeros((square * count, square * count, 3), np.uint8)
    for row in range(count):
        for col in range(count):
            shade = 235 if (row + col) % 2 == 0 else 70
            image[row * square:(row + 1) * square, col * square:(col + 1) * square] = shade

    rng = np.random.default_rng(seed)
    source = np.float32([[0, 0], [480, 0], [480, 480], [0, 480]])
    skewed = source + rng.uniform(-18, 18, source.shape).astype(np.float32)
    warped = cv2.warpPerspective(
        image, cv2.getPerspectiveTransform(source, skewed), (640, 480)
    )
    return cv2.add(warped, rng.integers(0, 18, warped.shape, dtype=np.uint8))


def test_detect_is_safe_from_several_threads():
    detector = ChessboardDetector()
    frames = [_board(i) for i in range(THREADS)]
    failures: list[BaseException] = []

    def work(index: int) -> None:
        try:
            for _ in range(ROUNDS):
                detector.detect(frames[index])
        except BaseException as exc:  # noqa: BLE001 - reported, not swallowed
            failures.append(exc)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(THREADS)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=120)

    assert not any(t.is_alive() for t in threads), "detect() deadlocked"
    assert not failures, f"concurrent detect() raised: {failures!r}"
