"""Mapping from YOLO class names to python-chess piece types."""
from __future__ import annotations

import chess

BASE_LABELS: dict[str, tuple[int, bool]] = {
    "white-pawn": (chess.PAWN, chess.WHITE),
    "white-knight": (chess.KNIGHT, chess.WHITE),
    "white-bishop": (chess.BISHOP, chess.WHITE),
    "white-rook": (chess.ROOK, chess.WHITE),
    "white-queen": (chess.QUEEN, chess.WHITE),
    "white-king": (chess.KING, chess.WHITE),
    "black-pawn": (chess.PAWN, chess.BLACK),
    "black-knight": (chess.KNIGHT, chess.BLACK),
    "black-bishop": (chess.BISHOP, chess.BLACK),
    "black-rook": (chess.ROOK, chess.BLACK),
    "black-queen": (chess.QUEEN, chess.BLACK),
    "black-king": (chess.KING, chess.BLACK),
}

_PIECE_WORDS = {
    "pawn": chess.PAWN, "knight": chess.KNIGHT, "bishop": chess.BISHOP,
    "rook": chess.ROOK, "queen": chess.QUEEN, "king": chess.KING,
}
_PIECE_LETTERS = {
    "p": chess.PAWN, "n": chess.KNIGHT, "b": chess.BISHOP,
    "r": chess.ROOK, "q": chess.QUEEN, "k": chess.KING,
}


def build_label_map(class_names: dict[int, str]) -> dict[str, tuple[int, bool]]:
    """Resolve a model's own class names against the canonical piece labels.

    Handles the three naming schemes seen in the wild: `white-pawn`,
    `white_pawn`, and single-letter FEN symbols where case carries the colour.
    """
    mapping = dict(BASE_LABELS)
    for raw_name in class_names.values():
        name = str(raw_name).strip()
        if name in mapping:
            continue

        normalised = name.lower().replace("_", "-").replace(" ", "-")
        if normalised in mapping:
            mapping[name] = mapping[normalised]
            continue

        if len(name) == 1 and name.lower() in _PIECE_LETTERS:
            color = chess.WHITE if name.isupper() else chess.BLACK
            mapping[name] = (_PIECE_LETTERS[name.lower()], color)
            continue

        if "white" in normalised or normalised.startswith("w-"):
            color = chess.WHITE
        elif "black" in normalised or normalised.startswith("b-"):
            color = chess.BLACK
        else:
            continue

        for word, piece_type in _PIECE_WORDS.items():
            if word in normalised:
                mapping[name] = (piece_type, color)
                break

    return mapping


def describe(class_names: dict[int, str], mapping: dict[str, tuple[int, bool]]) -> str:
    unmapped = [n for n in class_names.values() if n not in mapping]
    lines = [
        f"classes: {len(class_names)}",
        f"mapped : {len(class_names) - len(unmapped)}",
    ]
    if unmapped:
        lines.append(f"UNMAPPED: {', '.join(map(str, unmapped))}")
    return " | ".join(lines)
