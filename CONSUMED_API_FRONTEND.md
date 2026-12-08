# Chess Vision — Frontend API Specification

**Version:** 1.0.0  
**Base URL:** `http://localhost:8000` (configurable)  
**Content-Type:** `application/json`  
**WebSocket:** `ws://localhost:8000/ws`  

---

## Table of Contents

1. [Overview](#overview)
2. [Authentication](#authentication)
3. [Rate Limiting](#rate-limiting)
4. [Error Handling](#error-handling)
5. [REST Endpoints](#rest-endpoints)
6. [WebSocket Protocol](#websocket-protocol)
8. [Health Checks](#health-checks)
9. [TypeScript Types](#typescript-types)
10. [Usage Examples](#usage-examples)

---

## Overview

Chess Vision exposes a REST API, Server-Sent Events (MJPEG), and a WebSocket for real-time state. This document describes all endpoints so you can build custom frontends (React, Vue, Svelte, mobile, etc.).

### Key Concepts

| Concept | Description |
|---------|-------------|
| **Observed Position** | What the camera currently sees (may be incomplete/wrong) |
| **Tracked Position** | The game state the engine follows (updated only on press) |
| **Board Lock** | Continuous validation of board homography (2 Hz) |
| **Capture Move** | Press-based move reading — the only way moves enter the game |

---

## Authentication

Currently **no authentication** required for local development. For production deployment, add a reverse proxy (nginx, Cloudflare) with API key or JWT validation.

```nginx
# Example: API Key header check
location /api/ {
    if ($http_x_api_key != "your-secret-key") {
        return 401;
    }
    proxy_pass http://localhost:8000;
}
```

---

## Rate Limiting

All mutating endpoints are rate-limited per IP:

| Endpoint Category | Limit | Window |
|-------------------|-------|--------|
| Board calibration | 5 req | minute |
| Move capture | 30 req | minute |
| Analysis | 20 req | minute |
| Clock control | 20-60 req | minute |
| Settings | 10-30 req | minute |

**Response on limit exceeded:**
```json
{
  "detail": "Rate limit exceeded. Try again later."
}
```
HTTP Status: `429 Too Many Requests`

---

## Error Handling

All errors follow a consistent format:

```json
{
  "detail": "Human-readable error message",
  "code": "ERROR_CODE",
  "meta": { "field": "value" }
}
```

### Common HTTP Status Codes

| Code | Meaning |
|------|---------|
| `200` | Success |
| `400` | Bad Request (invalid payload) |
| `404` | Not Found |
| `422` | Validation Error |
| `429` | Rate Limited |
| `500` | Internal Server Error |
| `503` | Service Unavailable (pipeline not ready) |

### Error Codes

| Code | Description |
|------|-------------|
| `PIPELINE_NOT_RUNNING` | Vision pipeline not initialized |
| `BOARD_NOT_CALIBRATED` | No valid board corners |
| `BOARD_NOT_LOCKED` | Board lock state is not `locked` or `manual` |
| `NO_MOVE_DETECTED` | Press captured but no legal move found |
| `CAMERA_UNAVAILABLE` | Cannot open camera source |
| `ENGINE_UNAVAILABLE` | Stockfish not found or failed |
| `INVALID_CONFIG` | Configuration validation failed |

---

## REST Endpoints

### Board Calibration

#### `POST /api/board/auto-detect`
Run the full SLID → LAPS → CPS detector on the current frame.

**Request:** `{}`

**Response:**
```json
{
  "found": true,
  "corners": [[100, 60], [900, 90], [960, 640], [60, 600]],
  "method": "slid-laps-cps",
  "rotation": 0,
  "elapsed_s": 1.23,
  "stages": [
    {"index": 0, "segments": 245, "lattice_points": 89, "score": 1.2e4, "error": 0.15},
    {"index": 1, "segments": 180, "lattice_points": 72, "score": 2.1e4, "error": 0.08}
  ]
}
```

**Errors:** `BOARD_NOT_FOUND`, `CAMERA_UNAVAILABLE`

---

#### `POST /api/board/corner`
Add a manually clicked corner (call 4 times in clockwise order).

**Request:**
```json
{ "x": 100.5, "y": 60.2 }
```

**Response:**
```json
{
  "corners": [[100, 60], [900, 90], [960, 640], [60, 600]],
  "count": 3
}
```

---

#### `POST /api/board/corner/move`
Drag an existing corner.

**Request:**
```json
{ "index": 0, "x": 105.0, "y": 58.0, "persist": true }
```

**Response:**
```json
{ "corners": [[105, 58], [900, 90], [960, 640], [60, 600]] }
```

---

#### `POST /api/board/corners`
Set all 4 corners at once (useful for loading saved calibration).

**Request:**
```json
{
  "points": [[100, 60], [900, 90], [960, 640], [60, 600]],
  "rotation": 0
}
```

**Response:**
```json
{ "corners": [[100, 60], [900, 90], [960, 640], [60, 600]] }
```

---

#### `POST /api/board/clear`
Clear calibration and release board lock.

**Response:**
```json
{ "calibrated": false }
```

---

#### `POST /api/board/rotate`
Rotate board by quarter turns.

**Request:**
```json
{ "quarter_turns": 1 }
```

**Response:**
```json
{
  "rotation": 1,
  "corner_labels": ["h1", "a1", "a8", "h8"]
}
```

---

#### `POST /api/board/flip`
Legacy endpoint — rotates 180° (2 quarter turns).

**Response:** Same as `/api/board/rotate` with `quarter_turns: 2`.

---

### Game Control

#### `POST /api/game/reset`
Start a new game (resets board, clock, history).

**Response:**
```json
{ "fen": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1" }
```

---

#### `POST /api/game/capture`
**The main move-reading endpoint.** Call when player presses clock.

**Request:**
```json
{ "press": true }
```

**Response (success):**
```json
{
  "committed": true,
  "san": "e4",
  "uci": "e2e4",
  "relaxed": false,
  "frames": 5,
  "pieces": 32,
  "fen": "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1",
  "at": 1703123456.789
}
```

**Response (no move read):**
```json
{
  "committed": false,
  "reason": "no move read",
  "frames": 5,
  "pieces": 31,
  "at": 1703123456.789
}
```

**Response (low confidence / relaxed):**
```json
{
  "committed": true,
  "san": "e4",
  "uci": "e2e4",
  "relaxed": true,
  "frames": 5,
  "pieces": 32,
  "fen": "...",
  "at": 1703123456.789
}
```

**Errors:** `BOARD_NOT_CALIBRATED`, `BOARD_NOT_LOCKED`, `NO_MOVE_DETECTED`

---

#### `POST /api/analyze`
Request engine analysis for current position (both sides).

**Request:**
```json
{ "depth": 16 }
```

**Response:**
```json
{
  "white": [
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
  ],
  "black": [
    {
      "uci": "e7e5",
      "san": "e5",
      "from_square": "e7",
      "to_square": "e5",
      "evaluation": "+0.41",
      "score_cp": 41,
      "mate_in": null,
      "line": "e5 Nf3 Nc6 Bb5"
    }
  ],
  "fen": "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1",
  "board_fen": "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR",
  "at": 1703123456.789,
  "engine": "stockfish"
}
```

---

### Clock Control

#### `POST /api/clock/start`
Start the clock for current turn.

**Response:**
```json
{
  "white_ms": 300000,
  "black_ms": 300000,
  "turn": "white",
  "running": true,
  "flagged": null
}
```

---

#### `POST /api/clock/pause`
Pause the clock.

**Response:** Same as `/start`.

---

#### `POST /api/clock/press`
Press clock: end current turn, add increment, switch sides.

**Response:** Same as `/start`.

---

#### `POST /api/clock/reset`
Reset clock to initial or custom time.

**Request:**
```json
{ "base_seconds": 300, "increment_seconds": 3 }
```

**Response:** Same as `/start`.

---

### Settings

#### `POST /api/settings/confidence`
Update piece detection confidence threshold.

**Request:**
```json
{ "value": 0.45 }
```

**Response:**
```json
{ "confidence": 0.45 }
```

---

### State

#### `GET /api/state`
Get full current state as JSON (same as WebSocket payload).

**Response:** See [Full State Schema](#full-state-schema) below.

---

### Media Streams

| Endpoint | Description |
|----------|-------------|
| `GET /stream.mjpg` | MJPEG stream (multipart/x-mixed-replace) |
| `GET /snapshot.jpg` | Single high-quality JPEG (quality=92) |
| `GET /capture.jpg` | Frame from last press reading |

---

## WebSocket Protocol

### Connection

```javascript
const ws = new WebSocket('ws://localhost:8000/ws');
```

### Message Format (Server → Client)

Sent at `state_hz` (default 8 Hz). Identical to `/api/state` response.

```json
{
  "fps": 24.1,
  "frame_index": 1523,
  "detections": 32,
  "pieces": [
    { "square": "e4", "symbol": "P", "confidence": 0.92 }
  ],
  "board": {
    "calibrated": true,
    "corners": [[100,60],[900,90],[960,640],[60,600]],
    "corner_labels": ["a1","h1","h8","a8"],
    "grid": [[[x,y],[x,y]], ...],
    "black_at_bottom": false,
    "rotation": 0,
    "detecting": false,
    "lock": {
      "state": "locked",
      "fit": 0.97,
      "method": "slid-laps-cps",
      "last_locked_at": 1703123456.123
    },
    "pose": {
      "elevation_deg": 45.2,
      "focal_recovered": true,
      "reprojection_px": 2.1
    }
  },
  "frame": { "width": 1280, "height": 720 },
  "game": {
    "fen": "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1",
    "observed_fen": "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR",
    "turn": "black",
    "last_move": "e4",
    "history": ["e4"],
    "check": false,
    "outcome": null
  },
  "capture": {
    "capturing": false,
    "last": {
      "committed": true,
      "san": "e4",
      "uci": "e2e4",
      "relaxed": false,
      "frames": 5,
      "pieces": 32,
      "fen": "...",
      "at": 1703123456.789
    }
  },
  "clock": {
    "white_ms": 300000,
    "black_ms": 300000,
    "turn": "white",
    "running": true,
    "flagged": null
  },
  "advice": {
    "white": [...],
    "black": [...],
    "fen": "...",
    "board_fen": "...",
    "at": 1703123456.789,
    "engine": "stockfish"
  },
  "status": {
    "message": "Board locked.",
    "kind": "success"
  },
  "settings": {
    "confidence": 0.38,
    "engine": "/usr/bin/stockfish",
    "model": "models/best.pt",
    "source": "http://192.168.1.50:4747/video"
  }
}
```

### Client → Server Messages

Currently **none** — all commands use REST POST. WebSocket is read-only.

### Reconnection Logic

```javascript
function connect() {
  const ws = new WebSocket('ws://localhost:8000/ws');
  ws.onclose = () => setTimeout(connect, 1500);
  ws.onerror = () => ws.close();
  // ... handlers
}
```

---

## Health Checks

| Endpoint | Purpose | Response |
|----------|---------|----------|
| `GET /health` | Liveness (process alive) | `{"status": "ok"}` |
| `GET /ready` | Readiness (pipeline ready) | See below |
| `GET /live` | Startup (app started) | `{"status": "started"}` |

### `/ready` Response

```json
{
  "status": "ready",
  "board_locked": true,
  "camera_ok": true,
  "pipeline_fps": 24.1,
  "engine_available": true
}
```

**Status values:** `ready` | `degraded` | `not_ready`

---

## Full State Schema

```typescript
// Complete TypeScript definitions below
interface ChessVisionState {
  fps: number;
  frame_index: number;
  detections: number;
  pieces: PieceObservation[];
  board: BoardState;
  frame: { width: number; height: number };
  game: GameState;
  capture: CaptureState;
  clock: ClockState;
  advice: AdviceState;
  status: StatusState;
  settings: SettingsState;
}

interface PieceObservation {
  square: string;        // e.g., "e4"
  symbol: string;        // "P", "N", "B", "R", "Q", "K" (upper=white)
  confidence: number;    // 0.0 - 1.0
}

interface BoardState {
  calibrated: boolean;
  corners: [number, number][];
  corner_labels: string[];
  grid: [number, number][][];
  black_at_bottom: boolean;
  rotation: 0 | 1 | 2 | 3;
  detecting: boolean;
  lock: LockSnapshot;
  pose: PoseSnapshot | null;
}

interface LockSnapshot {
  state: "verifying" | "searching" | "locking" | "locked" | "lost" | "manual";
  fit: number | null;
  method: string;
  last_locked_at: number | null;
}

interface PoseSnapshot {
  elevation_deg: number;
  focal_recovered: boolean;
  reprojection_px: number;
}

interface GameState {
  fen: string;
  observed_fen: string;
  turn: "white" | "black";
  last_move: string | null;
  history: string[];
  check: boolean;
  outcome: string | null;  // "1-0", "0-1", "1/2-1/2", or null
}

interface CaptureState {
  capturing: boolean;
  last: CaptureResult | null;
}

interface CaptureResult {
  committed: boolean;
  san?: string;
  uci?: string;
  relaxed?: boolean;
  frames: number;
  pieces: number;
  fen?: string;
  reason?: string;  // if !committed
  at: number;
}

interface ClockState {
  white_ms: number;
  black_ms: number;
  turn: "white" | "black";
  running: boolean;
  flagged: "white" | "black" | null;
}

interface AdviceState {
  white: MoveAdvice[];
  black: MoveAdvice[];
  fen: string;
  board_fen: string;
  at: number;
  engine: string;
}

interface MoveAdvice {
  uci: string;
  san: string;
  from_square: string;
  to_square: string;
  evaluation: string;
  score_cp: number | null;
  mate_in: number | null;
  line: string;
}

interface StatusState {
  message: string;
  kind: "info" | "success" | "warning";
}

interface SettingsState {
  confidence: number;
  engine: string;
  model: string;
  source: string;
}
```

---

## TypeScript Types

Copy this into your frontend project:

```typescript
// chess-vision-api.ts

export type Square = string;  // e.g., "e4"
export type Color = "white" | "black";
export type Turn = Color;
export type LockState = "verifying" | "searching" | "locking" | "locked" | "lost" | "manual";
export type StatusKind = "info" | "success" | "warning";
export type Outcome = "1-0" | "0-1" | "1/2-1/2" | null;

export interface PieceObservation {
  square: Square;
  symbol: string;
  confidence: number;
}

export interface BoardState {
  calibrated: boolean;
  corners: [number, number][];
  corner_labels: string[];
  grid: [number, number][][];
  black_at_bottom: boolean;
  rotation: 0 | 1 | 2 | 3;
  detecting: boolean;
  lock: LockSnapshot;
  pose: PoseSnapshot | null;
}

export interface LockSnapshot {
  state: LockState;
  fit: number | null;
  method: string;
  last_locked_at: number | null;
}

export interface PoseSnapshot {
  elevation_deg: number;
  focal_recovered: boolean;
  reprojection_px: number;
}

export interface GameState {
  fen: string;
  observed_fen: string;
  turn: Turn;
  last_move: string | null;
  history: string[];
  check: boolean;
  outcome: Outcome;
}

export interface CaptureState {
  capturing: boolean;
  last: CaptureResult | null;
}

export interface CaptureResult {
  committed: boolean;
  san?: string;
  uci?: string;
  relaxed?: boolean;
  frames: number;
  pieces: number;
  fen?: string;
  reason?: string;
  at: number;
}

export interface ClockState {
  white_ms: number;
  black_ms: number;
  turn: Turn;
  running: boolean;
  flagged: "white" | "black" | null;
}

export interface MoveAdvice {
  uci: string;
  san: string;
  from_square: string;
  to_square: string;
  evaluation: string;
  score_cp: number | null;
  mate_in: number | null;
  line: string;
}

export interface AdviceState {
  white: MoveAdvice[];
  black: MoveAdvice[];
  fen: string;
  board_fen: string;
  at: number;
  engine: string;
}

export interface StatusState {
  message: string;
  kind: StatusKind;
}

export interface SettingsState {
  confidence: number;
  engine: string;
  model: string;
  source: string;
}

export interface ChessVisionState {
  fps: number;
  frame_index: number;
  detections: number;
  pieces: PieceObservation[];
  board: BoardState;
  frame: { width: number; height: number };
  game: GameState;
  capture: CaptureState;
  clock: ClockState;
  advice: AdviceState;
  status: StatusState;
  settings: SettingsState;
}

// API Request/Response Types
export interface AutoDetectResponse {
  found: boolean;
  corners?: [number, number][];
  method?: string;
  rotation?: number;
  elapsed_s?: number;
  stages?: StageTrace[];
}

export interface StageTrace {
  index: number;
  segments: number;
  lattice_points: number;
  score: number;
  error: number;
}

export interface CornerPayload { x: number; y: number; }
export interface CornerMovePayload extends CornerPayload { index: number; persist: boolean; }
export interface CornersPayload { points: [number, number][]; rotation?: number; }
export interface CapturePayload { press: boolean; }
export interface AnalyzePayload { depth?: number; }
export interface ConfidencePayload { value: number; }
export interface ClockPayload { base_seconds?: number; increment_seconds?: number; }

export interface HealthResponse { status: "ok"; }
export interface ReadyResponse {
  status: "ready" | "degraded" | "not_ready";
  board_locked: boolean;
  camera_ok: boolean;
  pipeline_fps: number;
  engine_available: boolean;
}
export interface LiveResponse { status: "started"; }
```

---

## Usage Examples

### React Hook for WebSocket

```tsx
// useChessVision.ts
import { useEffect, useState } from 'react';
import type { ChessVisionState } from './chess-vision-api';

export function useChessVision(url: string = 'ws://localhost:8000/ws') {
  const [state, setState] = useState<ChessVisionState | null>(null);
  const [connected, setConnected] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const ws = new WebSocket(url);
    ws.onopen = () => { setConnected(true); setError(null); };
    ws.onmessage = (e) => setState(JSON.parse(e.data));
    ws.onclose = () => { setConnected(false); setTimeout(() => connect(), 1500); };
    ws.onerror = () => ws.close();
    return () => ws.close();
  }, [url]);

  return { state, connected, error };
}
```

### Capture Move (Press & Read)

```typescript
async function captureMove(): Promise<CaptureResult> {
  const res = await fetch('/api/game/capture', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ press: true })
  });
  
  if (!res.ok) {
    const err = await res.json();
    throw new Error(err.detail || 'Capture failed');
  }
  
  return res.json();
}
```

### Auto-Detect Board

```typescript
async function autoDetect(): Promise<AutoDetectResponse> {
  const res = await fetch('/api/board/auto-detect', { method: 'POST' });
  return res.json();
}
```

### Manual Corner Calibration

```typescript
async function setCorners(corners: [number, number][], rotation = 0) {
  const res = await fetch('/api/board/corners', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ points: corners, rotation })
  });
  return res.json();
}
```

### Analyze Position

```typescript
async function analyze(depth = 16): Promise<AdviceState> {
  const res = await fetch('/api/analyze', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ depth })
  });
  return res.json();
}
```

### Clock Control

```typescript
const clockApi = {
  start: () => fetch('/api/clock/start', { method: 'POST' }),
  pause: () => fetch('/api/clock/pause', { method: 'POST' }),
  press: () => fetch('/api/clock/press', { method: 'POST' }),
  reset: (base = 300, inc = 3) => fetch('/api/clock/reset', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ base_seconds: base, increment_seconds: inc })
  }),
  getState: () => fetch('/api/state').then(r => r.json()).then(s => s.clock)
};
```

### Display MJPEG Stream

```tsx
// In React/Vue/Svelte
<img src="http://localhost:8000/stream.mjpg" alt="Camera" />

// Or with fallback
<video autoPlay playsInline muted>
  <source src="http://localhost:8000/stream.mjpg" type="multipart/x-mixed-replace" />
</video>
```

### Health Checks (for Kubernetes/Load Balancers)

```typescript
async function checkHealth() {
  const [live, ready] = await Promise.all([
    fetch('/health').then(r => r.json()),
    fetch('/ready').then(r => r.json())
  ]);
  return { live: live.status === 'started', ready: ready.status === 'ready' };
}
```

---

## Board Orientation & Coordinates

The simulation canvas always shows **White at bottom** regardless of camera angle. The `board.rotation` field (0-3) indicates how the physical board is rotated relative to the camera:

| Rotation | Description |
|----------|-------------|
| 0 | White at bottom (camera on White's side) |
| 1 | White on left (camera on White's right) |
| 2 | White at top (camera on Black's side) |
| 3 | White on right (camera on White's left) |

The `corner_labels` array maps stored corner index → square name:
```json
["a1", "h1", "h8", "a8"]  // for rotation=0
```

---

## Changelog

| Version | Date | Changes |
|---------|------|---------|
| 1.0.0 | 2024-12-08 | Initial specification |

---

## Support

- **Issues:** [GitHub Issues](https://github.com/abdelkarim/chess-vision/issues)
- **Discord:** [Chess Vision Community](https://discord.gg/chess-vision)
- **Docs:** [Full Documentation](https://github.com/abdelkarim/chess-vision/blob/main/README.md)

---

*Generated for Chess Vision v1.0.0 — Point a camera at a real chessboard and get a live, playable read of the position.*