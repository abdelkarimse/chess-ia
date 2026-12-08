# Chess Vision

Point a camera at a real chessboard and get a live, playable read of the
position: the board locates itself and keeps checking it is still right, the
pieces are recognised and placed from any angle, the game is followed move by
move, and an engine says what each side should play.

The board is watched continuously. The *game* is not: a move is read when you
press the clock, and only then — see **Reading on a Press**.

One pipeline, one front-end: a browser interface.

```bash
chess-vision web        # browser UI at http://127.0.0.1:8000  (default)
chess-vision detect photo.jpg --out marked.jpg
```

## System Overview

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
│       │  (SLID/    │ │ (Global    │ │ (Legal     │                         │
│       │   LAPS/    │ │  LAPJV)    │ │  Match)    │                         │
│       │   CPS)     │ │            │ │            │                         │
│       └────────────┘ └────────────┘ └────────────┘                         │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

**Key Architectural Decision**: The board is tracked continuously on its own
thread (`BoardLock`), validating the homography at ~2 Hz using a fast
`board_fit` score. Piece detection runs **only on demand** — when the player
presses the clock — via `capture_move()`. This eliminates drift between moves
and avoids the fundamental problem of continuous tracking: a hand in the wrong
place for a second creates phantom moves that corrupt the entire game state.

## Module Architecture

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
| **Web Server** | `web/server.py` | FastAPI: MJPEG, WebSocket, REST endpoints | — |
| **Config** | `config.py` | All tunable constants (frozen dataclasses) | `Settings` |
| **Interfaces** | `interfaces.py` | Protocol definitions for all components | Protocols |

## Data Flow

### Main Loop (Frame Processing)

```
Camera.read() ──▶ frame
     │
     ▼
Pipeline._loop() ──────────────────────────────────▶ annotate frame
     │                                                (grid + piece boxes)
     │
     ├─▶ BoardLock._latest_frame() ──▶ validates board (separate thread)
     │
     ├─▶ BoardMapper.ensure_pose() ──▶ camera pose + square projections
     │
     └─▶ (no piece detection between presses!)
```

### Board Lock (Continuous Validation)

```
BoardLock._loop()  (separate thread, ~2 Hz when locked)
     │
     ├─▶ VERIFYING ──▶ board_fit(score) ──▶ ≥ lock_fit ──▶ LOCKED
     │
     ├─▶ LOCKED ──▶ board_fit(score)
     │     │                    ├─▶ ≥ good_fit ──▶ reset bad streak
     │     │                    └─▶ < lost_fit (4x) ──▶ LOST ──▶ DETECT
     │     │
     │     └─▶ LOST ──▶ full detector (0.7-2.5s) ──▶ consensus ──▶ LOCKED
     │
     └─▶ MANUAL ──▶ user placed corners, never auto-touched
```

### Capture Move (On-Demand Reading)

```
POST /api/game/capture (clock press)
     │
     ▼
capture_move() ──▶ _vote_over_frames(settle_frames=5, timeout=2s)
     │                    │
     │                    ├─▶ Pull fresh frames from camera
     │                    ├─▶ Run piece detector on each
     │                    ├─▶ Map detections → squares (global assignment)
     │                    └─▶ Consolidate votes (majority wins)
     │
     ├─▶ Square diffs vs reference image
     │
     ├─▶ match_best_legal_move() ──▶ scored legal moves
     │     │
     │     ├─▶ diff_threshold=14.0 ──▶ if move found: COMMIT
     │     │
     │     └─▶ relaxed pass (threshold×0.55, min_gain=2.0) ──▶ LOW CONFIDENCE
     │
     └─▶ _commit_move() ──▶ push to board, pass clock, capture new reference
```

## Key Design Decisions & Trade-offs

| Decision | Rationale | Trade-off |
|----------|-----------|-----------|
| **Press-based reading** | Uses game's existing punctuation; no hand-timing required; drift impossible between moves | Requires physical clock or UI button; 2-3s per move |
| **BoardLock separate thread** | Validates board at 2 Hz (cheap `board_fit`); re-detects only when lost | Extra thread complexity; must not invalidate tracker reference |
| **Global assignment (LAPJV)** | Guarantees: 1 piece per square, unsupported detections dropped | Slightly slower than greedy; requires camera pose |
| **Camera pose from corners** | No calibration needed; chessboard geometry gives focal length | Fails when board edge is image-parallel (fallback used) |
| **Base from homography, rise from pose** | Homography exact on plane; pose only for vertical offset | Pose errors affect height only; base always correct |
| **Bottom-edge weighting by visibility** | Handles occlusion without thresholds | Requires piece dimensions (1 knob: `square_mm`) |
| **Reference image carried across grid rebuild** | Preserves "before" picture for move diff | Sub-pixel drift adds diff noise |
| **Frozen dataclass config** | Immutable, thread-safe, single source of truth | Must use `replace()` for overrides |
| **Protocol interfaces** | Enables testing with mocks; plugin pattern for detectors | Slight indirection; structural subtyping only |

## API Contracts

### REST Endpoints

| Method | Path | Request | Response |
|--------|------|---------|----------|
| `GET` | `/` | — | HTML interface |
| `GET` | `/stream.mjpg` | — | MJPEG stream (multipart/x-mixed-replace) |
| `GET` | `/snapshot.jpg` | — | High-quality JPEG frame |
| `GET` | `/capture.jpg` | — | Frame from last press reading |
| `GET` | `/api/state` | — | Full state JSON (see below) |
| `WS` | `/ws` | — | State pushed at 8 Hz (configurable) |
| `POST` | `/api/board/auto-detect` | — | `{found, corners, method, rotation, elapsed_s, stages}` |
| `POST` | `/api/board/corner` | `{x, y}` | `{corners, count}` |
| `POST` | `/api/board/corner/move` | `{index, x, y, persist}` | `{corners}` |
| `POST` | `/api/board/corners` | `{points[4][2], rotation?}` | `{corners}` |
| `POST` | `/api/board/clear` | — | `{calibrated: false}` |
| `POST` | `/api/board/rotate` | `{quarter_turns?}` | `{rotation, corner_labels}` |
| `POST` | `/api/board/flip` | — | `{rotation, corner_labels}` (half turn) |
| `POST` | `/api/game/reset` | — | `{fen}` |
| `POST` | `/api/game/capture` | `{press: true}` | `{committed, san, uci, relaxed, frames, pieces, fen, at}` |
| `POST` | `/api/analyze` | `{depth?}` | `{white[], black[], fen, board_fen, at, engine}` |
| `POST` | `/api/settings/confidence` | `{value: 0.1-0.9}` | `{confidence}` |
| `POST` | `/api/clock/start` | — | `{white_ms, black_ms, turn, running, flagged}` |
| `POST` | `/api/clock/pause` | — | `{white_ms, black_ms, turn, running, flagged}` |
| `POST` | `/api/clock/press` | — | `{white_ms, black_ms, turn, running, flagged}` |
| `POST` | `/api/clock/reset` | `{base_seconds?, increment_seconds?}` | `{white_ms, black_ms, turn, running, flagged}` |

### State JSON (`/api/state` and WebSocket)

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
    "grid": [[[x,y],[x,y]], ...],
    "black_at_bottom": false,
    "rotation": 0,
    "detecting": false,
    "lock": {"state": "locked", "fit": 0.97, "method": "slid-laps-cps"},
    "pose": {"elevation_deg": 45.2, "focal_recovered": true, "reprojection_px": 2.1}
  },
  "frame": {"width": 1280, "height": 720},
  "game": {
    "fen": "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1",
    "observed_fen": "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 1",
    "turn": "black",
    "last_move": "e4",
    "history": ["e4"],
    "check": false,
    "outcome": null
  },
  "capture": {"capturing": false, "last": {...}},
  "clock": {"white_ms": 300000, "black_ms": 300000, "turn": "white", "running": true, "flagged": null},
  "advice": {"white": [...], "black": [...], "fen": "...", "at": 1234567890.123, "engine": "stockfish"},
  "status": {"message": "Board locked.", "kind": "success"},
  "settings": {"confidence": 0.38, "engine": "/usr/bin/stockfish", "model": "models/best.pt", "source": "http://..."}
}
```

### MoveAdvice Object

```json
{
  "uci": "e2e4",
  "san": "e4",
  "from_square": "e2",
  "to_square": "e4",
  "evaluation": "+0.35",
  "score_cp": 35,
  "mate_in": null,
  "line": "e4 e5 Nf3 Nc6 Bb5"
}
```

## Configuration Reference

All settings live in `src/chess_vision/config.py` as frozen dataclasses.
Override via CLI flags or construct `Settings` programmatically.

### CameraConfig
| Field | Default | Description |
|-------|---------|-------------|
| `source` | `http://192.168.42.234:4747/video` | Camera URL, device index, or image path |
| `jpeg_quality` | 72 | MJPEG stream quality (1-100) |
| `stream_max_width` | 960 | Downscale width for stream |

### PieceConfig
| Field | Default | Description |
|-------|---------|-------------|
| `model_path` | auto-find `best.pt` | YOLO piece detection weights |
| `imgsz` | 800 | Inference image size |
| `conf` | 0.38 | Detection confidence threshold |
| `iou` | 0.50 | NMS IoU threshold |
| `dedup_radius_px` | 18.0 | Base-point deduplication radius |
| `base_lift_ratio` | 0.28 | Fraction of box height to lift for piece base |

### ShapeConfig
| Field | Default | Description |
|-------|---------|-------------|
| `square_mm` | 57.0 | Physical square size (one knob for all pieces) |
| `calibration_file` | `piece_shapes.npz` | Optional measured overrides |

### AssignConfig
| Field | Default | Description |
|-------|---------|-------------|
| `enabled` | true | Use global assignment (requires pose) |
| `foot_weight` | 0.75 | Bottom edge weight when fully visible |
| `occluded_foot_weight` | 0.15 | Bottom edge weight when occluded |
| `knight_scale` | 0.85 | Knight geometric cost scale |
| `huber_delta` | 1.0 | Huber loss delta |
| `conf_weight` | 0.35 | Confidence cost weight |
| `size_weight` | 0.40 | Size mismatch cost weight |
| `pawn_backrank_penalty` | 0.90 | Penalty for pawn on back rank |
| `tracked_bonus` | 0.10 | Bonus for matching tracked position |
| `cost_cap` | 10.0 | Max assignment cost |
| `cost_limit` | 1.35 | Rejection threshold (in square units) |
| `occlusion_overlap_frac` | 0.35 | Horizontal overlap for occlusion test |
| `occlusion_pin_frac` | 0.15 | Vertical pin fraction for occlusion test |

### DetectorConfig (SLID/LAPS/CPS)
| Field | Default | Description |
|-------|---------|-------------|
| `work_size` | 500 | Working image size for detection |
| `max_stages` | 3 | Max refinement iterations |
| `error_threshold` | 0.30 | Stop when E < threshold |
| `segmentation_fallback` | true | YOLO-World+SAM when geometry fails |

### LockConfig
| Field | Default | Description |
|-------|---------|-------------|
| `enabled` | true | Enable automatic board tracking |
| `lock_fit` | 0.70 | Fit threshold to accept saved calibration |
| `good_fit` | 0.55 | Fit to reset bad streak (hysteresis) |
| `lost_fit` | 0.35 | Fit below which board is "lost" |
| `bad_streak` | 4 | Consecutive bad fits before LOST |
| `validate_period_s` | 0.5 | Validation interval when locked |
| `detect_period_s` | 1.0 | Detection interval when searching |
| `detect_backoff_max_s` | 8.0 | Max exponential backoff |
| `consensus` | 2 | Consecutive detections to agree |
| `consensus_tol_px` | 12.0 | Pixel tolerance for consensus |
| `commit_px` | 2.0 | Deadband for corner commits |
| `smoothing_window` | 5 | Corner smoothing window |

### TrackerConfig
| Field | Default | Description |
|-------|---------|-------------|
| `ema_alpha` | 0.30 | EMA smoothing factor |
| `occupancy_threshold` | 0.44 | Min occupied probability |
| `square_diff_threshold` | 14.0 | Pixel diff to consider square changed |

### CaptureConfig
| Field | Default | Description |
|-------|---------|-------------|
| `settle_frames` | 5 | Frames to vote over on press |
| `settle_timeout_s` | 2.0 | Max time to collect frames |
| `vote_fraction` | 0.5 | Majority fraction for occupancy |
| `relaxed_diff_scale` | 0.55 | Diff threshold scale for 2nd pass |
| `relaxed_min_gain` | 2.0 | Min gain for relaxed pass |

### EngineConfig
| Field | Default | Description |
|-------|---------|-------------|
| `path` | auto-find `stockfish` | Stockfish binary path |
| `depth` | 16 | Search depth |
| `multipv` | 3 | Multi-PV lines |
| `timeout_s` | 8.0 | Analysis timeout |

### ClockConfig
| Field | Default | Description |
|-------|---------|-------------|
| `base_seconds` | 300 | Initial time per side (5 min) |
| `increment_seconds` | 3 | Fischer increment |

### WebConfig
| Field | Default | Description |
|-------|---------|-------------|
| `host` | 127.0.0.1 | Bind address |
| `port` | 8000 | Port |
| `state_hz` | 8.0 | WebSocket push rate |

### Settings (top-level)
| Field | Default | Description |
|-------|---------|-------------|
| `calibration_file` | `board_corners.npz` | Saved board corners |
| `warp_size` | 800 | Warped board canvas size |

## Deployment Guide

### Requirements
- Python 3.13+
- OpenCV with video I/O support
- PyTorch (CUDA recommended for YOLO)
- Stockfish (optional, for engine advice)

### Installation
```bash
uv sync                    # install dependencies
uv run chess-vision web    # run web server
```

### Model Placement
Place YOLO piece model at one of:
- `models/best.pt`
- `runs/chess_yolo11m/exp_high_acc/weights/best.pt`
- `best.pt` (project root)

### Camera Sources
| Source Type | Example |
|-------------|---------|
| IP Webcam (IP Webcam app) | `http://192.168.1.50:4747/video` |
| USB Webcam | `0` (or `/dev/video0`) |
| Still Image (testing) | `photo.jpg` |
| RTSP Stream | `rtsp://user:pass@192.168.1.100:554/stream` |

### Production Deployment (systemd)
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

## Extending the System

### Adding a Piece Detector Plugin
1. Implement `PieceDetectorProtocol` from `interfaces.py`
2. Register in `detectors/__init__.py`:
   ```python
   from interfaces import PieceDetectorProtocol
   
   def create_my_detector(config) -> PieceDetectorProtocol:
       return MyDetector(config)
   
   PIECE_DETECTORS["my_detector"] = create_my_detector
   ```
3. Select via config: `Settings(pieces=PieceConfig(model_path="my_detector"))`

### Adding a Board Detector Plugin
1. Implement `BoardDetectorProtocol`
2. Register in `detectors/__init__.py`:
   ```python
   BOARD_DETECTORS["my_board_detector"] = create_my_board_detector
   ```
3. Select via `DetectorConfig`

### Testing with Mocks
```python
from chess_vision.interfaces import PieceDetectorProtocol, FrameSource
from chess_vision.pipeline import VisionPipeline

class FakeDetector:
    def warmup(self): pass
    def detect(self, frame, conf=None):
        return []  # empty board

class FakeCamera:
    def read(self): return (True, np.zeros((720,1280,3)), 1)
    def release(self): pass

pipe = VisionPipeline(
    piece_detector=FakeDetector(),
    camera=FakeCamera(),
    autostart=False
)
```

### Benchmarking
```bash
uv run python tools/benchmark_detector.py      # board detector accuracy
uv run python tools/benchmark_assignment.py    # piece assignment accuracy
uv run python tools/benchmark_board3d.py       # corner accuracy with solid pieces
```

## Testing Strategy

| Test Type | Command | Coverage |
|-----------|---------|----------|
| Unit | `uv run pytest tests/` | 14 tests, all passing |
| Integration | `test_capture_on_press.py` | Full press→move pipeline |
| Benchmarks | `tools/benchmark_*.py` | Offline, no camera needed |
| Manual E2E | `chess-vision web` + browser | Visual verification |

## License

MIT