"""Chess piece detection."""
from .detector import PieceDetection, PieceDetector, deduplicate_by_base_point
from .labels import build_label_map

__all__ = [
    "PieceDetection",
    "PieceDetector",
    "deduplicate_by_base_point",
    "build_label_map",
]
