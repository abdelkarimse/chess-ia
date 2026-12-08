"""Model Manager — Auto-download, validate, and manage chess piece detection models."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from .config import PROJECT_ROOT


@dataclass(frozen=True)
class ModelInfo:
    """Metadata for a known model."""
    name: str
    url: str
    sha256: str
    size_bytes: int
    description: str
    classes: int = 12
    imgsz: int = 800
    format: str = "pytorch"  # pytorch, onnx, tensorrt, tflite


# Known pre-trained models (update URLs as needed)
KNOWN_MODELS = {
    "yolov8s-chess": ModelInfo(
        name="yolov8s-chess",
        url="https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8s.pt",  # placeholder
        sha256="",
        size_bytes=22_000_000,
        description="YOLOv8s base model - fine-tune on chess dataset",
        classes=12,
        imgsz=640,
    ),
    "yolov8m-chess": ModelInfo(
        name="yolov8m-chess",
        url="https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8m.pt",  # placeholder
        sha256="",
        size_bytes=52_000_000,
        description="YOLOv8m medium model - better accuracy",
        classes=12,
        imgsz=800,
    ),
    "yolov8l-chess": ModelInfo(
        name="yolov8l-chess",
        url="https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8l.pt",  # placeholder
        sha256="",
        size_bytes=87_000_000,
        description="YOLOv8l large model - best accuracy",
        classes=12,
        imgsz=800,
    ),
    "yolov8x-chess": ModelInfo(
        name="yolov8x-chess",
        url="https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8x.pt",  # placeholder
        sha256="",
        size_bytes=136_000_000,
        description="YOLOv8x extra large - maximum accuracy",
        classes=12,
        imgsz=1280,
    ),
}


@dataclass
class ModelManager:
    """Manages model download, validation, and selection."""
    models_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "models")
    registry_path: Path = field(default_factory=lambda: PROJECT_ROOT / "models" / "registry.json")
    
    def __post_init__(self):
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self._load_registry()
    
    def _load_registry(self):
        """Load local model registry."""
        if self.registry_path.exists():
            try:
                with open(self.registry_path) as f:
                    self._registry = json.load(f)
            except Exception:
                self._registry = {}
        else:
            self._registry = {}
    
    def _save_registry(self):
        """Save local model registry."""
        try:
            with open(self.registry_path, "w") as f:
                json.dump(self._registry, f, indent=2)
        except Exception:
            pass
    
    def list_available(self) -> dict[str, ModelInfo]:
        """List all known models."""
        return KNOWN_MODELS.copy()
    
    def list_downloaded(self) -> list[Path]:
        """List locally downloaded model files."""
        return list(self.models_dir.glob("*.pt")) + list(self.models_dir.glob("*.onnx"))
    
    def get_model_path(self, name: str) -> Optional[Path]:
        """Get path to downloaded model."""
        # Check exact name
        for ext in [".pt", ".onnx", ".engine", ".tflite"]:
            path = self.models_dir / f"{name}{ext}"
            if path.exists():
                return path
        
        # Check registry
        if name in self._registry:
            path = Path(self._registry[name]["path"])
            if path.exists():
                return path
        
        # Fallback: any model with name in it
        for path in self.list_downloaded():
            if name in path.stem:
                return path
        
        return None
    
    def verify_model(self, path: Path, expected_sha256: str = "") -> bool:
        """Verify model file integrity."""
        if not path.exists():
            return False
        
        # Check file size > 1MB
        if path.stat().st_size < 1_000_000:
            return False
        
        # Verify SHA256 if provided
        if expected_sha256:
            sha256 = hashlib.sha256()
            with open(path, "rb") as f:
                for chunk in iter(lambda: f.read(8192), b""):
                    sha256.update(chunk)
            return sha256.hexdigest() == expected_sha256
        
        return True
    
    def download_model(self, name: str, progress: bool = True) -> Optional[Path]:
        """Download a known model."""
        if name not in KNOWN_MODELS:
            raise ValueError(f"Unknown model: {name}. Available: {list(KNOWN_MODELS.keys())}")
        
        model_info = KNOWN_MODELS[name]
        dest = self.models_dir / f"{name}.pt"
        
        if dest.exists() and self.verify_model(dest, model_info.sha256):
            print(f"Model {name} already exists and is valid")
            return dest
        
        print(f"Downloading {name} from {model_info.url}...")
        
        try:
            if progress:
                def show_progress(block_num, block_size, total_size):
                    downloaded = block_num * block_size
                    if total_size > 0:
                        pct = min(100, downloaded * 100 / total_size)
                        print(f"\r  {pct:.1f}% ({downloaded:,}/{total_size:,} bytes)", end="", flush=True)
                urllib.request.urlretrieve(model_info.url, dest, reporthook=show_progress)
                print()
            else:
                urllib.request.urlretrieve(model_info.url, dest)
            
            # Verify
            if not self.verify_model(dest, model_info.sha256):
                dest.unlink(missing_ok=True)
                raise RuntimeError(f"Model verification failed for {name}")
            
            # Update registry
            self._registry[name] = {
                "path": str(dest),
                "sha256": model_info.sha256,
                "size": dest.stat().st_size,
                "info": {
                    "name": model_info.name,
                    "classes": model_info.classes,
                    "imgsz": model_info.imgsz,
                    "format": model_info.format,
                }
            }
            self._save_registry()
            
            print(f"✅ Model {name} downloaded and verified")
            return dest
            
        except Exception as e:
            dest.unlink(missing_ok=True)
            raise RuntimeError(f"Failed to download {name}: {e}")
    
    def install_local_model(self, source_path: Path, name: str) -> Path:
        """Install a local model file."""
        if not source_path.exists():
            raise FileNotFoundError(f"Source model not found: {source_path}")
        
        dest = self.models_dir / f"{name}.pt"
        shutil.copy2(source_path, dest)
        
        # Verify it's a valid model
        try:
            from ultralytics import YOLO
            model = YOLO(str(dest))
            model.predict(np.zeros((640, 640, 3), dtype=np.uint8), verbose=False)
        except Exception as e:
            dest.unlink(missing_ok=True)
            raise RuntimeError(f"Model validation failed: {e}")
        
        # Update registry
        self._registry[name] = {
            "path": str(dest),
            "size": dest.stat().st_size,
        }
        self._save_registry()
        
        print(f"✅ Local model installed as {name}")
        return dest
    
    def convert_to_onnx(self, name: str, imgsz: int = 800) -> Optional[Path]:
        """Convert PyTorch model to ONNX format."""
        model_path = self.get_model_path(name)
        if not model_path:
            raise FileNotFoundError(f"Model {name} not found locally")
        
        onnx_path = model_path.with_suffix(".onnx")
        if onnx_path.exists():
            print(f"ONNX model already exists: {onnx_path}")
            return onnx_path
        
        try:
            from ultralytics import YOLO
            import torch
            
            model = YOLO(str(model_path))
            model.export(format="onnx", imgsz=imgsz, opset=12)
            
            # Find exported file
            exported = model_path.with_suffix(".onnx")
            if exported.exists():
                exported.rename(onnx_path)
            
            print(f"✅ Converted to ONNX: {onnx_path}")
            return onnx_path
            
        except Exception as e:
            raise RuntimeError(f"ONNX conversion failed: {e}")
    
    def benchmark_model(self, name: str, imgsz: int = 800, runs: int = 10) -> dict:
        """Benchmark model inference speed."""
        model_path = self.get_model_path(name)
        if not model_path:
            raise FileNotFoundError(f"Model {name} not found")
        
        import time
        import numpy as np
        from ultralytics import YOLO
        
        model = YOLO(str(model_path))
        dummy = np.random.randint(0, 255, (imgsz, imgsz, 3), dtype=np.uint8)
        
        # Warmup
        for _ in range(3):
            model.predict(dummy, imgsz=imgsz, verbose=False)
        
        # Benchmark
        times = []
        for _ in range(runs):
            start = time.perf_counter()
            model.predict(dummy, imgsz=imgsz, verbose=False)
            times.append(time.perf_counter() - start)
        
        times = np.array(times)
        return {
            "model": name,
            "imgsz": imgsz,
            "runs": runs,
            "mean_ms": float(times.mean() * 1000),
            "median_ms": float(np.median(times) * 1000),
            "min_ms": float(times.min() * 1000),
            "max_ms": float(times.max() * 1000),
            "fps": float(1 / times.mean()),
        }
    
    def select_best_model(self, priority: str = "accuracy") -> Optional[str]:
        """Auto-select best available model based on priority."""
        downloaded = self.list_downloaded()
        if not downloaded:
            return None
        
        if priority == "speed":
            # Prefer smaller models
            for name in ["yolov8s-chess", "yolov8m-chess", "yolov8l-chess", "yolov8x-chess"]:
                if self.get_model_path(name):
                    return name
        elif priority == "accuracy":
            # Prefer larger models
            for name in ["yolov8x-chess", "yolov8l-chess", "yolov8m-chess", "yolov8s-chess"]:
                if self.get_model_path(name):
                    return name
        elif priority == "balanced":
            for name in ["yolov8m-chess", "yolov8l-chess", "yolov8s-chess", "yolov8x-chess"]:
                if self.get_model_path(name):
                    return name
        
        return None


def get_best_model(models_dir: Optional[Path] = None) -> Optional[str]:
    """Convenience function to get best available model path."""
    manager = ModelManager(models_dir or (PROJECT_ROOT / "models"))
    best_name = manager.select_best_model("balanced")
    if best_name:
        path = manager.get_model_path(best_name)
        return str(path) if path else None
    return None