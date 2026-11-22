"""Chess Vision: camera -> board geometry -> position -> engine advice."""
from .cli import main
from .config import Settings

__all__ = ["main", "Settings"]
__version__ = "0.2.0"
