"""FastAPI front-end: an MJPEG camera stream, a state websocket, and commands."""
from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Response, Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

from ..config import Settings
from ..pipeline import VisionPipeline
from ..metrics import (
    BOARD_LOCK_STATE,
    PIPELINE_FPS,
    ENGINE_AVAILABLE,
)

STATIC_DIR = Path(__file__).parent / "static"
BOUNDARY = "frameboundary"


class CornerPayload(BaseModel):
    x: float
    y: float


class CornerMovePayload(CornerPayload):
    index: int = Field(ge=0, le=3)
    persist: bool = True


class RotatePayload(BaseModel):
    quarter_turns: int = Field(default=1, ge=1, le=3)


class CornersPayload(BaseModel):
    points: list[list[float]] = Field(min_length=4, max_length=4)
    rotation: int | None = Field(default=None, ge=0, le=3)


class ConfidencePayload(BaseModel):
    value: float = Field(ge=0.1, le=0.9)


class ClockPayload(BaseModel):
    base_seconds: int | None = Field(default=None, ge=10, le=10800)
    increment_seconds: int | None = Field(default=None, ge=0, le=180)


class CapturePayload(BaseModel):


    press: bool = True


class AnalyzePayload(BaseModel):
    depth: int | None = Field(default=None, ge=1, le=30)


def create_app(settings: Settings | None = None, pipeline: VisionPipeline | None = None) -> FastAPI:
    settings = settings or Settings()
    state: dict[str, VisionPipeline | None] = {"pipeline": pipeline}

    limiter = Limiter(key_func=get_remote_address)

    @asynccontextmanager
    async def lifespan(_: FastAPI):


        if state["pipeline"] is None:
            state["pipeline"] = await asyncio.to_thread(VisionPipeline, settings)
        yield
        if state["pipeline"] is not None:
            state["pipeline"].stop()
            state["pipeline"] = None

    app = FastAPI(
        title="Chess Vision",
        docs_url="/api/docs",
        openapi_url="/api/openapi.json",
        lifespan=lifespan,
    )

    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:8000", "http://127.0.0.1:8000"],
        allow_credentials=True,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def add_security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["X-XSS-Protection"] = "1; mode=block"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        # Prevent caching of static assets during development
        if request.url.path.startswith("/static/") and request.url.path.endswith(".js"):
            response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
            response.headers["Pragma"] = "no-cache"
            response.headers["Expires"] = "0"
        return response

    def get_pipeline() -> VisionPipeline:
        current = state["pipeline"]
        if current is None:
            raise RuntimeError("Pipeline is not running")
        return current



    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/health", tags=["health"])
    def health() -> dict:
        """Liveness probe - returns 200 if process is alive."""
        return {"status": "ok"}

    @app.get("/ready", tags=["health"])
    def ready() -> dict:
        """Readiness probe - returns 200 if pipeline is ready to serve requests."""
        try:
            pipe = get_pipeline()
            board_locked = pipe.lock.is_locked
            camera_ok = pipe._camera is not None
            return {
                "status": "ready" if (board_locked or True) and camera_ok else "degraded",
                "board_locked": board_locked,
                "camera_ok": camera_ok,
                "pipeline_fps": PIPELINE_FPS._value.get(),
                "engine_available": ENGINE_AVAILABLE._value.get(),
            }
        except RuntimeError:
            return {"status": "not_ready", "reason": "pipeline not running"}

    @app.get("/live", tags=["health"])
    def live() -> dict:
        """Startup probe - returns 200 if application has started."""
        return {"status": "started"}

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


    @app.get("/stream.mjpg", include_in_schema=False)
    def stream() -> StreamingResponse:
        pipeline = get_pipeline()

        def frames():
            last_index = -1
            while True:
                if pipeline.frame_index == last_index:
                    time.sleep(0.01)
                    continue
                last_index = pipeline.frame_index
                payload = pipeline.jpeg()
                if payload is None:
                    time.sleep(0.05)
                    continue
                yield (
                    f"--{BOUNDARY}\r\nContent-Type: image/jpeg\r\n"
                    f"Content-Length: {len(payload)}\r\n\r\n".encode()
                    + payload
                    + b"\r\n"
                )

        return StreamingResponse(
            frames(), media_type=f"multipart/x-mixed-replace; boundary={BOUNDARY}"
        )

    @app.get("/capture.jpg", include_in_schema=False)
    def capture_image():
        payload = get_pipeline().capture_jpeg()
        if payload is None:
            return {"error": "nothing captured yet"}
        return StreamingResponse(iter([payload]), media_type="image/jpeg")

    @app.get("/snapshot.jpg", include_in_schema=False)
    def snapshot_image():
        payload = get_pipeline().jpeg(quality=92)
        if payload is None:
            return {"error": "no frame"}
        return StreamingResponse(iter([payload]), media_type="image/jpeg")


    @app.websocket("/ws")
    async def websocket_state(socket: WebSocket) -> None:
        await socket.accept()
        interval = 1.0 / max(settings.web.state_hz, 1.0)
        try:
            while True:
                await socket.send_json(get_pipeline().snapshot())
                await asyncio.sleep(interval)
        except WebSocketDisconnect:
            return
        except RuntimeError:
            return

    @app.get("/api/state")
    def api_state() -> dict:
        return get_pipeline().snapshot()


    @app.post("/api/board/auto-detect")
    @limiter.limit("5/minute")
    async def api_auto_detect(request: Request) -> dict:

        return await asyncio.to_thread(get_pipeline().auto_calibrate)

    @app.post("/api/board/corner")
    @limiter.limit("20/minute")
    def api_add_corner(request: Request, payload: CornerPayload) -> dict:
        return get_pipeline().add_corner(payload.x, payload.y)

    @app.post("/api/board/corner/move")
    @limiter.limit("30/minute")
    def api_move_corner(request: Request, payload: CornerMovePayload) -> dict:
        return get_pipeline().move_corner(payload.index, payload.x, payload.y, payload.persist)

    @app.post("/api/board/corners")
    @limiter.limit("10/minute")
    def api_set_corners(request: Request, payload: CornersPayload) -> dict:
        pipeline = get_pipeline()
        pipeline.mapper.set_corners(payload.points, payload.rotation)
        return {"corners": [list(c) for c in pipeline.mapper.corners]}

    @app.post("/api/board/clear")
    @limiter.limit("10/minute")
    def api_clear(request: Request) -> dict:
        return get_pipeline().clear_calibration()

    @app.post("/api/board/rotate")
    @limiter.limit("20/minute")
    def api_rotate(request: Request, payload: RotatePayload | None = None) -> dict:
        turns = 1 if payload is None else payload.quarter_turns
        return get_pipeline().rotate_board(turns)

    @app.post("/api/board/flip")
    @limiter.limit("20/minute")
    def api_flip(request: Request) -> dict:
        """Kept for older clients: half a turn."""
        return get_pipeline().rotate_board(2)


    @app.post("/api/game/reset")
    @limiter.limit("10/minute")
    def api_reset_game(request: Request) -> dict:
        return get_pipeline().reset_game()

    @app.post("/api/game/capture")
    @limiter.limit("30/minute")
    async def api_capture(request: Request, payload: CapturePayload | None = None) -> dict:
        """Read the board now and commit at most one move.

        The clock press: it detects over several frames, so keep the event
        loop free.
        """
        press = payload.press if payload else True
        return await asyncio.to_thread(get_pipeline().capture_move, press)

    @app.post("/api/analyze")
    @limiter.limit("20/minute")
    async def api_analyze(request: Request, payload: AnalyzePayload | None = None) -> dict:
        depth = payload.depth if payload else None
        return await asyncio.to_thread(get_pipeline().analyze, depth)

    @app.post("/api/settings/confidence")
    @limiter.limit("30/minute")
    def api_confidence(request: Request, payload: ConfidencePayload) -> dict:
        return get_pipeline().set_confidence(payload.value)


    @app.post("/api/clock/start")
    @limiter.limit("20/minute")
    def api_clock_start(request: Request) -> dict:
        get_pipeline().clock.start()
        return _clock_dict(get_pipeline())

    @app.post("/api/clock/pause")
    @limiter.limit("20/minute")
    def api_clock_pause(request: Request) -> dict:
        get_pipeline().clock.pause()
        return _clock_dict(get_pipeline())

    @app.post("/api/clock/press")
    @limiter.limit("60/minute")
    def api_clock_press(request: Request) -> dict:
        get_pipeline().clock.press()
        return _clock_dict(get_pipeline())

    @app.post("/api/clock/reset")
    @limiter.limit("10/minute")
    def api_clock_reset(request: Request, payload: ClockPayload | None = None) -> dict:
        pipeline = get_pipeline()
        pipeline.clock.reset(
            payload.base_seconds if payload else None,
            payload.increment_seconds if payload else None,
        )
        return _clock_dict(pipeline)

    def _clock_dict(pipeline: VisionPipeline) -> dict:
        snap = pipeline.clock.snapshot()
        return {
            "white_ms": snap.white_ms,
            "black_ms": snap.black_ms,
            "turn": snap.turn,
            "running": snap.running,
            "flagged": snap.flagged,
        }

    return app


def serve(settings: Settings | None = None) -> None:
    import uvicorn

    settings = settings or Settings()
    uvicorn.run(
        create_app(settings),
        host=settings.web.host,
        port=settings.web.port,
        log_level="info",
    )
