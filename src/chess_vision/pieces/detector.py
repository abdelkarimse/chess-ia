"""YOLO piece detection, base-point anchoring, and spatial de-duplication."""
from __future__ import annotations

from dataclasses import dataclass

import chess
import numpy as np

from ..config import PieceConfig
from .labels import build_label_map, describe


@dataclass
class PieceDetection:
    x1: int
    y1: int
    x2: int
    y2: int
    base_x: int
    base_y: int
    conf: float
    label: str
    piece_type: int
    color: bool

    @property
    def symbol(self) -> str:
        return chess.Piece(self.piece_type, self.color).symbol()


def deduplicate_by_base_point(
    detections: list[PieceDetection], radius_px: float
) -> list[PieceDetection]:
    """Two boxes whose base points nearly coincide are the same physical piece."""
    kept: list[PieceDetection] = []
    for d in sorted(detections, key=lambda x: x.conf, reverse=True):
        if any(np.hypot(d.base_x - k.base_x, d.base_y - k.base_y) < radius_px for k in kept):
            continue
        kept.append(d)
    return kept


class PieceDetector:
    def __init__(self, config: PieceConfig | None = None, device: str | None = None):
        self.config = config or PieceConfig()
        if not self.config.model_path:
            raise FileNotFoundError(
                "No piece model found. Expected models/best.pt (or best.pt) in the project root."
            )

        import torch
        from ultralytics import YOLO

        torch.backends.cudnn.benchmark = True
        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self.use_half = self.device.startswith("cuda")
        self.quantize = 16 if self.use_half else None

        self.model = YOLO(self.config.model_path, task="detect")
        self.label_map = build_label_map(self.model.names)
        print(
            f"[pieces] {self.config.model_path} on {self.device} "
            f"(fp16={self.use_half}, imgsz={self.config.imgsz}) -- "
            f"{describe(self.model.names, self.label_map)}"
        )

    def warmup(self) -> None:
        size = self.config.imgsz
        blank = np.zeros((size, size, 3), dtype=np.uint8)
        self.model.predict(
            blank, imgsz=size, device=self.device, quantize=self.quantize, verbose=False
        )

    def detect(self, frame: np.ndarray, conf: float | None = None) -> list[PieceDetection]:
        cfg = self.config
        results = self.model.predict(
            frame,
            imgsz=cfg.imgsz,
            conf=cfg.conf if conf is None else conf,
            iou=cfg.iou,
            agnostic_nms=False,
            device=self.device,
            quantize=self.quantize,
            verbose=False,
        )
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return []

        xyxy = boxes.xyxy.cpu().numpy()
        classes = boxes.cls.cpu().numpy().astype(int)
        confidences = boxes.conf.cpu().numpy()

        detections: list[PieceDetection] = []
        for i in range(len(xyxy)):
            label = self.model.names[classes[i]]
            if label not in self.label_map:
                continue
            x1, y1, x2, y2 = xyxy[i].astype(int)
            width = x2 - x1
            piece_type, color = self.label_map[label]
            detections.append(
                PieceDetection(
                    x1=int(x1), y1=int(y1), x2=int(x2), y2=int(y2),
                    base_x=int((x1 + x2) // 2),
                    base_y=int(y2 - max(4, width * cfg.base_lift_ratio)),
                    conf=float(confidences[i]),
                    label=str(label),
                    piece_type=piece_type,
                    color=color,
                )
            )

        return deduplicate_by_base_point(detections, cfg.dedup_radius_px)
