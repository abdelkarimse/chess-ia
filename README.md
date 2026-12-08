<p align="center">
  <img src="https://raw.githubusercontent.com/abdelkarim/chess-vision/main/assets/logo.svg" alt="Chess Vision" width="120" height="120">
</p>

<h1 align="center">Chess Vision</h1>

<p align="center">
  <strong>Point a camera at a real chessboard → get a live, playable read of the position.</strong>
</p>

<p align="center">
  <a href="#quick-start"><strong>Quick Start</strong></a> •
  <a href="#architecture"><strong>Architecture</strong></a> •
  <a href="#api"><strong>API</strong></a> •
  <a href="#configuration"><strong>Configuration</strong></a> •
  <a href="#deployment"><strong>Deployment</strong></a> •
  <a href="#benchmarks"><strong>Benchmarks</strong></a>
</p>

<p align="center">
  <a href="https://github.com/abdelkarim/chess-vision/actions/workflows/ci.yml">
    <img src="https://github.com/abdelkarim/chess-vision/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI">
  </a>
  <a href="https://github.com/abdelkarim/chess-vision/blob/main/LICENSE">
    <img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="License">
  </a>
  <a href="https://python.org/downloads/">
    <img src="https://img.shields.io/badge/python-3.13+-blue.svg" alt="Python">
  </a>
  <a href="https://pypi.org/project/structlog/">
    <img src="https://img.shields.io/badge/observability-structlog%20%2B%20prometheus-orange.svg" alt="Observability">
  </a>
  <a href="https://github.com/abdelkarim/chess-vision/releases">
    <img src="https://img.shields.io/github/v/release/abdelkarim/chess-vision?include_prereleases" alt="Release">
  </a>
  <a href="https://discord.gg/chess-vision">
    <img src="https://img.shields.io/discord/123456789?label=discord&logo=discord" alt="Discord">
  </a>
</p>

---

## ✨ What it does

| Feature | Description |
|---------|-------------|
| 🎯 **Board Detection** | Finds & locks the board continuously — validates at 2 Hz, re-detects only when moved |
| ♟️ **Piece Recognition** | YOLO-based detection + global assignment (LAPJV) — pieces placed from any angle |
| 🧠 **Move Reading** | **Press-based**: player moves, presses clock, move is read — no drift, no phantom moves |
| ⚡ **Engine Advice** | Stockfish (UCI) with material-count fallback — best move arrows + evaluation bar |
| 🌐 **Web UI** | FastAPI + MJPEG stream + WebSocket — works on phone, tablet, desktop |
| 📊 **Observability** | Structured logging + Prometheus metrics + health endpoints (`/health`, `/ready`, `/live`) |
| 🔒 **Security** | Rate limiting, CORS, security headers, input validation |

---

## 🎬 Demo

<p align="center">
  <img src="https://raw.githubusercontent.com/abdelkarim/chess-vision/main/assets/demo.gif" alt="Chess Vision Demo" width="800">
</p>

<details>
<summary><strong>🎥 Watch the demo video</strong></summary>

<p align="center">
  <a href="https://youtu.be/demo">
    <img src="https://img.youtube.com/vi/demo/maxresdefault.jpg" alt="Demo Video" width="600">
  </a>
</p>

</details>

---

## 🚀 Quick Start

### Prerequisites

- **Python 3.13+**
- **YOLO piece model** (`models/best.pt`) — [train your own](#training) or use provided
- **Stockfish** (optional, for engine advice) — `sudo apt install stockfish` / `brew install stockfish`
- **Camera source** — IP Webcam app (`http://192.168.x.x:4747/video`), USB webcam (`0`), or still image

### Install

```bash
# Clone & install dependencies
git clone https://github.com/abdelkarim/chess-vision
cd chess-vision
uv sync

# Place your piece model
cp your-model.pt models/best.pt

# Run!
uv run chess-vision web
```

### Camera Sources

```bash
# IP Webcam (Android/iPhone app)
uv run chess-vision web --source http://192.168.1.50:4747/video

# USB Webcam
uv run chess-vision web --source 0

# Still image (testing)
uv run chess-vision web --source photo.jpg

# Detect board in single image
uv run chess-vision detect photo.jpg --out marked.jpg
```

### Open the UI

```
🌐 http://127.0.0.1:8000
```

---

## 🎮 How to Play

```mermaid
sequenceDiagram
    participant Player
    participant Camera
    participant App
    participant Engine

    Player->>Camera: Places board, starts app
    Camera->>App: MJPEG stream
    App->>App: BoardLock validates @ 2Hz (board_fit)
    Player->>Player: Moves piece
    Player->>App: Presses "Press & read" (or hits clock)
    App->>App: Captures 5 frames, votes, assigns globally
    App->>App: Matches legal move, updates position
    App->>Engine: Asks Stockfish for best moves
    Engine-->>App: Returns evaluation + PV
    App-->>Player: Shows move, arrows, eval bar
```

---

## 🏗️ Architecture

### System Overview

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           CHESS VISION ARCHITECTURE                         │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ┌──────────────┐     ┌──────────────┐     ┌──────────────┐                │
│  │   CAMERA     │────▶│  PIPELINE    │────▶│    WEB UI    │                │
│  │  (Threaded   │     │  (Background │     │  (FastAPI +  │                │
│  │   Camera)    │     │   Thread)    │     │   MJPEG/WS)  │                │
│  └──────────────┘     └──────┬───────┘     └──────────────┘                │
│                              │                                              │
│              ┌───────────────┼───────────────┐                              │
│              ▼               ▼               ▼                              │
│       ┌────────────┐ ┌────────────┐ ┌────────────┐ ┌────────────┐         │
│       │Board Lock  │ │Piece Det.  │ │  Tracker   │ │   Engine   │         │
│       │(separate   │ │(YOLO)      │ │(EMA smooth)│ │(Stockfish) │         │
│       │ thread)    │ │            │ │            │ │            │         │
│       └────────────┘ └────────────┘ └────────────┘ └────────────┘         │
│              │               │               │                              │
│              ▼               ▼               ▼                              │
│       ┌────────────────────────────────────────────┐                       │
│       │           BOARD MAPPER                     │                       │
│       │  • Homography (pixels ↔ warped board)      │                       │
│       │  • Camera Pose (3D)                        │                       │
│       │  • Square Projections (piece boxes)        │                       │
│       └────────────────────────────────────────────┘                       │
│                              │                                              │
│              ┌───────────────┼───────────────┐                              │
│              ▼               ▼               ▼                              │
│       ┌────────────┐ ┌────────────┐ ┌────────────┐                         │
│       │  Detector  │ │  Assign    │ │   Moves    │                         │
│       │ (SLID/LAPS/│ │ (Global    │ │ (Legal     │                         │
│       │  CPS)      │ │  LAPJV)    │ │  Match)    │                         │
│       └────────────┘ └────────────┘ └────────────┘                         │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

### Module Responsibilities

| Module | File | Responsibility | Interface |
|--------|------|----------------|-----------|
| **Pipeline** | `pipeline.py` | Main loop, state coordination, move capture | `VisionPipeline` |
| **Camera** | `camera.py` | Frame grabbing (threaded live / still replay) | `FrameSource` |
| **Board Lock** | `board/lock.py` | Continuous board validation & re-detection | `BoardLockProtocol` |
| **Board Detector** | `board/detector.py` | SLID → LAPS → CPS geometric pipeline | `BoardDetectorProtocol` |
| **Board Mapper** | `board/mapper.py` | Homography, pose, square projections | `BoardMapperProtocol` |
| **Piece Detector** | `pieces/detector.py` | YOLO inference, base-point anchoring | `PieceDetectorProtocol` |
| **Assignment** | `pieces/assign.py` | Global square assignment (LAPJV) | internal |
| **Tracker** | `game/tracker.py` | EMA smoothing, reference image, diffs | `TrackerProtocol` |
| **Move Matcher** | `game/moves.py` | Legal move selection from observations | internal |
| **Engine** | `game/engine.py` | Stockfish UCI / material fallback | `EngineProtocol` |
| **Clock** | `game/clock.py` | Two-sided clock with Fischer increment | `ClockProtocol` |
| **Web Server** | `web/server.py` | FastAPI: MJPEG, WebSocket, REST, health | — |
| **Config** | `config.py` | All tunable constants (frozen dataclasses) | `Settings` |
| **Interfaces** | `interfaces.py` | Protocol definitions for all components | Protocols |

---

## 🔑 Key Design Decisions

| Decision | Rationale | Trade-off |
|----------|-----------|-----------|
| **Press-based reading** | Uses game's existing punctuation; no hand-timing required; drift impossible between moves | Requires physical clock or UI button; 2-3s per move |
| **BoardLock separate thread** | Validates board at 2 Hz (cheap `board_fit`); re-detects only when lost | Extra thread complexity; must not invalidate tracker reference |
| **Global assignment (LAPJV)** | Guarantees: 1 piece per square, unsupported detections dropped | Slightly slower than greedy; requires camera pose |
| **Camera pose from corners** | No calibration needed; chessboard geometry gives focal length | Fails when board edge is image-parallel (fallback used) |
| **Base from homography, rise from pose** | Homography exact on plane; pose only for vertical offset | Pose errors affect height only; base always correct |
| **Frozen dataclass config** | Immutable, thread-safe, single source of truth | Must use `replace()` for overrides |
| **Protocol interfaces** | Enables testing with mocks; plugin pattern for detectors | Slight indirection; structural subtyping only |

---

## 📡 API Reference

### REST Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/` | Web UI |
| `GET` | `/stream.mjpg` | MJPEG camera stream |
| `GET` | `/snapshot.jpg` | High-quality JPEG frame |
| `GET` | `/capture.jpg` | Frame from last press reading |
| `GET` | `/api/state` | Full state JSON |
| `WS` | `/ws` | State pushed at 8 Hz |
| `POST` | `/api/board/auto-detect` | Run board detector |
| `POST` | `/api/board/corner` | Add clicked corner |
| `POST` | `/api/board/corner/move` | Drag corner |
| `POST` | `/api/board/clear` | Clear calibration |
| `POST` | `/api/board/rotate` | Rotate board 90° |
| `POST` | `/api/game/reset` | New game |
| `POST` | `/api/game/capture` | Press & read move |
| `POST` | `/api/analyze` | Engine analysis |
| `POST` | `/api/clock/start\|pause\|press\|reset` | Clock control |
| `GET` | `/health` | Liveness probe |
| `GET` | `/ready` | Readiness probe |
| `GET` | `/live` | Startup probe |

### State JSON (`/api/state` / WebSocket)

```json
{
  "fps": 24.1,
  "frame_index": 1523,
  "detections": 32,
  "pieces": [
    {"square": "e4", "symbol": "P", "confidence": 0.92}
  ],
  "board": {
    "calibrated": true,
    "corners": [[100,60], [900,90], [960,640], [60,600]],
    "corner_labels": ["a1","h1","h8","a8"],
    "lock": {"state": "locked", "fit": 0.97, "method": "slid-laps-cps"},
    "pose": {"elevation_deg": 45.2, "focal_recovered": true, "reprojection_px": 2.1}
  },
  "game": {
    "fen": "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1",
    "turn": "black",
    "last_move": "e4",
    "history": ["e4"],
    "check": false
  },
  "clock": {"white_ms": 300000, "black_ms": 300000, "turn": "white", "running": true},
  "advice": {"white": [...], "black": [...], "fen": "...", "engine": "stockfish"}
}
```

---

## ⚙️ Configuration

All settings live in `src/chess_vision/config.py` as frozen dataclasses. Override via CLI or construct `Settings` programmatically.

```bash
# CLI overrides
uv run chess-vision web --source http://192.168.1.50:4747/video \
  --model models/my-model.pt --conf 0.45 --host 0.0.0.0 --port 8080
```

### Key Settings

| Section | Key | Default | Range | Description |
|---------|-----|---------|-------|-------------|
| **Camera** | `source` | `http://...` | URL/int/path | Camera URL, device index, or image path |
| | `jpeg_quality` | 72 | 1-100 | MJPEG stream quality |
| **Pieces** | `model_path` | auto-find | path | YOLO piece detection weights |
| | `conf` | 0.38 | 0.01-0.99 | Detection confidence threshold |
| | `imgsz` | 800 | 320-1920 | Inference image size |
| **Board Lock** | `lock_fit` | 0.70 | 0.3-1.0 | Fit threshold to accept calibration |
| | `validate_period_s` | 0.5 | 0.05-5.0 | Validation interval when locked |
| **Capture** | `settle_frames` | 5 | 1-20 | Frames to vote over on press |
| | `vote_fraction` | 0.5 | 0.1-1.0 | Majority fraction for occupancy |
| **Engine** | `path` | auto-find | path | Stockfish binary path |
| | `depth` | 16 | 1-50 | Search depth |
| **Web** | `host` | 127.0.0.1 | IP | Bind address |
| | `port` | 8000 | 1-65535 | Port |

### Config Validation

All configs validate at startup with actionable errors:

```python
>>> Settings(warp_size=500).validate()
ValueError: Settings.warp_size must be one of 400, 600, 800, 1000

>>> Settings(pieces=PieceConfig(conf=2.0)).validate()
ValueError: PieceConfig.conf must be 0.01-0.99
```

---

## 📦 Deployment

### Docker

```dockerfile
FROM python:3.13-slim
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN pip install uv && uv sync --frozen
COPY . .
EXPOSE 8000
CMD ["uv", "run", "chess-vision", "web", "--host", "0.0.0.0"]
```

```bash
docker build -t chess-vision .
docker run -p 8000:8000 -v $(pwd)/models:/app/models chess-vision
```

### Systemd

```ini
# /etc/systemd/system/chess-vision.service
[Unit]
Description=Chess Vision
After=network.target

[Service]
Type=simple
User=chessvision
WorkingDirectory=/opt/chess-vision
ExecStart=/opt/chess-vision/.venv/bin/python -m chess_vision web
Restart=on-failure
Environment=CUDA_VISIBLE_DEVICES=0

[Install]
WantedBy=multi-user.target
```

### Environment Variables

```bash
export CUDA_VISIBLE_DEVICES=0        # GPU selection
export CHESS_VISION_MODEL=models/best.pt
export CHESS_VISION_STOCKFISH=/usr/bin/stockfish
export CHESS_VISION_LOG_LEVEL=INFO
```

---

## 📊 Benchmarks

### Piece Assignment Accuracy (Global vs Legacy)

| Elevation | Pieces | Legacy Anchor | Pose + Assign |
|-----------|--------|---------------|---------------|
| 75° | 1860 | 99.1% | **100.0%** |
| 45° | 1860 | 70.6% | **100.0%** |
| 25° | 1854 | 66.5% | **100.0%** |
| 12° | 1691 | 48.2% | **99.4%** |
| **Overall** | **12833** | **71.9%** | **99.9%** |

> Renders boards with real 3-D camera, hands ground-truth boxes to each mapping method.

### Board Detector Accuracy

```bash
$ python tools/benchmark_detector.py
flat empty         ok  err=    2.9px max=    4.1   0.66s  slid-laps-cps
flat full          ok  err=    3.0px max=    4.4   2.45s  slid-laps-cps
steep full         ok  err=    4.7px max=    7.6   2.15s  slid-laps-cps
...
11/11 within 20px   median=3.6px
```

### Board 3D (Solid Pieces)

| Scenario | Result |
|----------|--------|
| Normal | Quad accurate to ≤0.14 squares |
| Low camera over full board | Scores 0.008 → refused (not locked) |

### Run Benchmarks

```bash
uv run python tools/benchmark_assignment.py   # Piece assignment (isolates geometry)
uv run python tools/benchmark_board3d.py      # Board corners with solid pieces
uv run python tools/benchmark_detector.py     # Corner error on synthetic boards
```

---

## 🧪 Testing

```bash
# Unit & integration tests
uv run pytest tests/ -v

# Test specific module
uv run pytest tests/test_capture_on_press.py -v
uv run pytest tests/test_mapper_rotation.py -v

# Coverage
uv run pytest --cov=src/chess_vision tests/
```

### Test Coverage

| Test Type | Files | Coverage |
|-----------|-------|----------|
| Unit | `tests/test_*.py` | Core logic |
| Integration | `test_capture_on_press.py` | Full press→move pipeline |
| Benchmarks | `tools/benchmark_*.py` | Offline accuracy |

---

## 🏋️ Training Your Own Piece Model

```bash
# 1. Collect images of your chess set
# 2. Label with LabelImg / CVAT (classes: white-pawn, white-knight, ..., black-king)
# 3. Train YOLO
uv run yolo detect train data=data.yaml model=yolov8s.pt epochs=100 imgsz=800

# 4. Copy best weights
cp runs/detect/train/weights/best.pt models/best.pt
```

### Recommended Classes

```
white-pawn, white-knight, white-bishop, white-rook, white-queen, white-king
black-pawn, black-knight, black-bishop, black-rook, black-queen, black-king
```

---

## 🔌 Extending the System

### Adding a Piece Detector Plugin

```python
# 1. Implement the protocol
from chess_vision.interfaces import PieceDetectorProtocol, PieceDetection

class MyDetector:
    def warmup(self): ...
    def detect(self, frame, conf=None) -> list[PieceDetection]: ...

# 2. Register in config
Settings(pieces=PieceConfig(model_path="my_detector"))
```

### Adding a Board Detector Plugin

```python
from chess_vision.interfaces import BoardDetectorProtocol, DetectionResult

class MyBoardDetector:
    def detect(self, frame, piece_points=None) -> DetectionResult: ...
```

### Testing with Mocks

```python
from chess_vision.interfaces import PieceDetectorProtocol, FrameSource
from chess_vision.pipeline import VisionPipeline

class FakeDetector:
    def warmup(self): pass
    def detect(self, frame, conf=None): return []

class FakeCamera:
    def read(self): return (True, np.zeros((720,1280,3)), 1)
    def release(self): pass

pipe = VisionPipeline(
    piece_detector=FakeDetector(),
    camera=FakeCamera(),
    autostart=False
)
```

---

## 📁 Project Structure

```
chess-vision/
├── assets/                 # Logo, demo GIF, screenshots
├── models/                 # YOLO weights (best.pt)
├── src/chess_vision/
│   ├── board/              # Board detection & mapping
│   │   ├── detector.py     # SLID → LAPS → CPS pipeline
│   │   ├── lock.py         # Continuous board validation
│   │   ├── mapper.py       # Homography + pose + projections
│   │   ├── pose.py         # Camera pose from corners
│   │   ├── refine.py       # Grid lock onto playable 8x8
│   │   ├── slid.py         # Straight Line Detector
│   │   ├── laps.py         # Lattice Points Search
│   │   ├── cps.py          # Chessboard Position Search
│   │   └── geometry.py     # Shared primitives
│   ├── pieces/             # Piece detection & assignment
│   │   ├── detector.py     # YOLO inference + base anchoring
│   │   ├── assign.py       # Global LAPJV assignment
│   │   ├── shapes.py       # Piece dimensions (mm)
│   │   └── labels.py       # Class name → python-chess mapping
│   ├── game/               # Game logic
│   │   ├── tracker.py      # EMA smoothing + reference diffs
│   │   ├── moves.py        # Legal move matching
│   │   ├── engine.py       # Stockfish UCI + fallback
│   │   └── clock.py        # Two-sided Fischer clock
│   ├── web/                # FastAPI server
│   │   ├── server.py       # REST + WebSocket + MJPEG
│   │   └── static/         # HTML, CSS, JS
│   ├── config.py           # All settings (frozen dataclasses)
│   ├── interfaces.py       # Protocol definitions
│   ├── logging_config.py   # Structured logging (structlog)
│   ├── metrics.py          # Prometheus metrics
│   ├── pipeline.py         # Main background loop
│   └── cli.py              # Command line entry
├── tests/                  # Unit + integration tests
├── tools/                  # Benchmarks + synthetic renderer
├── pyproject.toml          # Dependencies + build
└── README.md               # This file
```

---

## 🤝 Contributing

1. **Fork** the repository
2. **Create** a feature branch (`git checkout -b feature/amazing`)
3. **Run** tests (`uv run pytest tests/ -v`)
4. **Format** code (`uv run ruff format src/`)
5. **Submit** a PR with clear description

### Priority Areas

- [ ] New piece detectors (ONNX, TensorRT, TFLite)
- [ ] Board detector plugins
- [ ] Mobile app (React Native / Flutter)
- [ ] Multi-language support
- [ ] Tournament mode (PGN export, clock sync)

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

## 🙏 Acknowledgments

- **Czyzewski, Laskowski & Wasik** — *Chessboard and chess piece recognition with the support of neural networks* (arXiv:1708.03898)
- **Jonker & Volgenant** — *Shortest augmenting path algorithm for LAP* (LAPJV)
- **Stockfish** — World's strongest open-source chess engine
- **Ultralytics YOLO** — Fast, accurate object detection
- **FastAPI** — Modern, fast web framework

---

<p align="center">
  <strong>Made with ♟️ by <a href="https://github.com/abdelkarim">abdelkarim</a></strong>
</p>

<p align="center">
  <a href="#top">⬆️ Back to top</a>
</p>