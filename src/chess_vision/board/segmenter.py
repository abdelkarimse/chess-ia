"""Neural fallback for board localisation: YOLO-World box -> SAM mask -> quad.

Used only when the geometric pipeline of arXiv:1708.03898 fails to converge --
heavy glare, a board filling less than a tenth of the frame, that sort of thing.
Loading the weights is deferred until the first call.
"""
from __future__ import annotations

import glob

import cv2
import numpy as np

from .geometry import order_corners


class BoardSegmenter:
    def __init__(self) -> None:
        self._seg_weights = glob.glob(
            "Chess_Position_Recognition_System/**/yolo_board_seg/**/*.pt", recursive=True
        )
        self._board_seg = None
        self._detector = None
        self._sam = None
        self._ready = False

    @property
    def available(self) -> bool:
        try:
            import ultralytics
        except ImportError:
            return False
        return True

    def _ensure_loaded(self) -> None:
        if self._ready:
            return
        from ultralytics import SAM, YOLO, YOLOWorld

        if self._seg_weights:
            self._board_seg = YOLO(self._seg_weights[0])
        else:
            self._detector = YOLOWorld("yolov8s-worldv2.pt")
            self._detector.set_classes(["chessboard", "board game", "checkerboard"])
            self._sam = SAM("sam_b.pt")
        self._ready = True

    def _mask(self, image: np.ndarray) -> np.ndarray | None:
        h, w = image.shape[:2]
        if self._board_seg is not None:
            result = self._board_seg.predict(image, imgsz=640, conf=0.15, verbose=False)[0]
            if result.masks is None or len(result.masks.data) == 0:
                return None
            raw = result.masks.data[0].cpu().numpy()
            return cv2.resize((raw * 255).astype(np.uint8), (w, h))

        detected = self._detector.predict(image, conf=0.03, verbose=False)[0]
        if len(detected.boxes) > 0:
            bbox = detected.boxes.xyxy[0].cpu().numpy()
        else:
            bbox = np.array([w * 0.08, h * 0.04, w * 0.92, h * 0.96], dtype=np.float32)
        sam_result = self._sam.predict(image, bboxes=np.array([bbox], dtype=np.float32), verbose=False)[0]
        if sam_result.masks is None or len(sam_result.masks.data) == 0:
            return None
        return (sam_result.masks.data[0].cpu().numpy() * 255).astype(np.uint8)

    def detect_quad(self, frame_bgr: np.ndarray) -> np.ndarray | None:
        """Return 4 corners in original frame coordinates, or None."""
        if frame_bgr is None:
            return None
        self._ensure_loaded()

        h, w = frame_bgr.shape[:2]
        scale = 800.0 / float(max(h, w))
        resized = cv2.resize(frame_bgr, (int(w * scale), int(h * scale)))

        mask = self._mask(resized)
        if mask is None or np.count_nonzero(mask) < 0.08 * mask.size:
            return None

        mask = cv2.morphologyEx(
            mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
        )
        tight = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7)))

        contours, _ = cv2.findContours(tight, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            return None
        hull = cv2.convexHull(max(contours, key=cv2.contourArea)).reshape(-1, 2).astype(np.float32)

        perimeter = cv2.arcLength(hull, True)
        quad = None
        for eps in np.linspace(0.01, 0.10, 40):
            approx = cv2.approxPolyDP(hull, eps * perimeter, True)
            if len(approx) == 4:
                quad = order_corners(approx)
                break
        if quad is None:
            quad = order_corners(cv2.boxPoints(cv2.minAreaRect(hull)))

        return (quad / scale).astype(np.float32)
