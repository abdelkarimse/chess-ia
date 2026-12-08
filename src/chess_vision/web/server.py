"""FastAPI front-end: an MJPEG camera stream, a state websocket, and commands."""
from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ..config import Settings
from ..pipeline import VisionPipeline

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
    # A press is normally both "I have moved" and "your turn"; `press: false`
    # asks only for the reading, which is what a retry wants.
    press: bool = True


class AnalyzePayload(BaseModel):
    depth: int | None = Field(default=None, ge=1, le=30)


def create_app(settings: Settings | None = None, pipeline: VisionPipeline | None = None) -> FastAPI:
    settings = settings or Settings()
    state: dict[str, VisionPipeline | None] = {"pipeline": pipeline}

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        # Loading the model and opening the camera takes seconds; do it once,
        # when the server comes up, not on the first request.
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

    def get_pipeline() -> VisionPipeline:
        current = state["pipeline"]
        if current is None:
            raise RuntimeError("Pipeline is not running")
        return current


    # ------------------------------------------------------------------ pages
    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    # ----------------------------------------------------------------- stream
    @app.get("/stream.mjpg", include_in_schema=False)
    def stream() -> StreamingResponse:
        pipeline = get_pipeline()

        def frames():
            last_index = -1
            while True:
                if pipeline.frame_index == last_index:
                    time.sleep(0.01)      # nothing new yet; do not re-send the frame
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

    # -------------------------------------------------------------- live state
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

    # ------------------------------------------------------------- calibration
    @app.post("/api/board/auto-detect")
    async def api_auto_detect() -> dict:
        # Detection is a few seconds of OpenCV work: keep the event loop free.
        return await asyncio.to_thread(get_pipeline().auto_calibrate)

    @app.post("/api/board/corner")
    def api_add_corner(payload: CornerPayload) -> dict:
        return get_pipeline().add_corner(payload.x, payload.y)

    @app.post("/api/board/corner/move")
    def api_move_corner(payload: CornerMovePayload) -> dict:
        return get_pipeline().move_corner(payload.index, payload.x, payload.y, payload.persist)

    @app.post("/api/board/corners")
    def api_set_corners(payload: CornersPayload) -> dict:
        pipeline = get_pipeline()
        pipeline.mapper.set_corners(payload.points, payload.rotation)
        return {"corners": [list(c) for c in pipeline.mapper.corners]}

    @app.post("/api/board/clear")
    def api_clear() -> dict:
        return get_pipeline().clear_calibration()

    @app.post("/api/board/rotate")
    def api_rotate(payload: RotatePayload | None = None) -> dict:
        turns = 1 if payload is None else payload.quarter_turns
        return get_pipeline().rotate_board(turns)

    @app.post("/api/board/flip")
    def api_flip() -> dict:
        """Kept for older clients: half a turn."""
        return get_pipeline().rotate_board(2)

    # -------------------------------------------------------------------- game
    @app.post("/api/game/reset")
    def api_reset_game() -> dict:
        return get_pipeline().reset_game()

    @app.post("/api/game/capture")
    async def api_capture(payload: CapturePayload | None = None) -> dict:
        """Read the board now and commit at most one move.

        The clock press: it detects over several frames, so keep the event
        loop free.
        """
        press = payload.press if payload else True
        return await asyncio.to_thread(get_pipeline().capture_move, press)

    @app.post("/api/analyze")
    async def api_analyze(payload: AnalyzePayload | None = None) -> dict:
        depth = payload.depth if payload else None
        return await asyncio.to_thread(get_pipeline().analyze, depth)

    @app.post("/api/settings/confidence")
    def api_confidence(payload: ConfidencePayload) -> dict:
        return get_pipeline().set_confidence(payload.value)

    # ------------------------------------------------------------------- clock
    @app.post("/api/clock/start")
    def api_clock_start() -> dict:
        get_pipeline().clock.start()
        return _clock_dict(get_pipeline())

    @app.post("/api/clock/pause")
    def api_clock_pause() -> dict:
        get_pipeline().clock.pause()
        return _clock_dict(get_pipeline())

    @app.post("/api/clock/press")
    def api_clock_press() -> dict:
        get_pipeline().clock.press()
        return _clock_dict(get_pipeline())

    @app.post("/api/clock/reset")
    def api_clock_reset(payload: ClockPayload | None = None) -> dict:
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
