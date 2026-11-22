"""Threaded frame grabber. Always hands out the newest frame, never a stale queue."""
from __future__ import annotations

import threading
import time

import cv2
import numpy as np

from .config import CameraConfig


class ThreadedCamera:
    def __init__(self, config: CameraConfig):
        self.config = config
        source: str | int = config.source
        if isinstance(source, str) and source.isdigit():
            source = int(source)

        self.cap = cv2.VideoCapture(source)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not self.cap.isOpened():
            raise RuntimeError(
                f"Cannot open camera source {config.source!r}. "
                "Check the IP, or run: adb forward tcp:4747 tcp:4747"
            )

        self.ret, self.frame = self.cap.read()
        self.seq = 0
        self.running = True
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._update, name="camera", daemon=True)
        self._thread.start()

    def _update(self) -> None:
        while self.running:
            ret, frame = self.cap.read()
            if ret:
                with self._lock:
                    self.ret, self.frame, self.seq = ret, frame, self.seq + 1
            else:
                time.sleep(0.002)

    def read(self) -> tuple[bool, np.ndarray | None, int]:
        with self._lock:
            frame = self.frame.copy() if self.frame is not None else None
            return self.ret, frame, self.seq

    def release(self) -> None:
        self.running = False
        self._thread.join(timeout=1.0)
        self.cap.release()


class StillCamera:
    """Stand-in for a live camera: replays one image. Useful for tests and demos."""

    def __init__(self, image: np.ndarray, fps: float = 8.0):
        self.ret = True
        self.frame = image
        self.seq = 0
        self._interval = 1.0 / max(fps, 0.1)
        self._next = 0.0

    def read(self) -> tuple[bool, np.ndarray | None, int]:
        now = time.monotonic()
        if now < self._next:
            # Pace a still source so the pipeline does not re-infer flat out.
            time.sleep(min(self._interval, self._next - now))
            now = time.monotonic()
        self._next = now + self._interval
        self.seq += 1
        return True, self.frame.copy(), self.seq

    def release(self) -> None:
        return


IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff")


def open_camera(config: CameraConfig):
    """Open a live source, or replay a still image when the source is a picture.

    A photo as the source makes the whole app testable without a phone on the
    desk, and it is the natural way to demo the board detector.
    """
    source = str(config.source)
    if source.lower().endswith(IMAGE_SUFFIXES):
        image = cv2.imread(source)
        if image is None:
            raise RuntimeError(f"Cannot read image {source!r}")
        print(f"[camera] replaying still image {source}")
        return StillCamera(image)
    return ThreadedCamera(config)
