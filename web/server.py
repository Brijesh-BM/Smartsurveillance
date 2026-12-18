from __future__ import annotations

import asyncio
import os
import shutil
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from detector import config
from web.database import DrishtiDatabase
from web.engine import CROPS_DIR, UPLOADS_DIR, DrishtiEngine

STATIC_DIR = Path(__file__).resolve().parent / "static"

db = DrishtiDatabase()
engine = DrishtiEngine(db=db)


def find_media(raw: str) -> Path | None:
    """Find a video/image/folder the user typed, so a short name like 'tt3.mp4' or 'tt3' is enough.

    Looks, in order: exactly as typed (from the folder you ran the command in),
    in the project folder, then in samples/. If no extension was typed, tries
    every video and image extension the app knows. Returns None if nothing matches.
    """
    typed = Path(raw.strip().strip('"')).expanduser()
    places = [Path.cwd(), config.PROJECT_DIR, config.PROJECT_DIR / "samples", config.PROJECT_DIR / "sample"]
    names = [typed]
    if not typed.suffix:
        names += [typed.with_suffix(ext) for ext in sorted(config.VIDEO_EXTENSIONS | config.IMAGE_EXTENSIONS)]
    for name in names:
        if name.is_absolute():
            if name.exists():
                return name.resolve()
            continue
        for place in places:
            if (place / name).exists():
                return (place / name).resolve()
    return None


def _autoload_sources() -> None:
    raw = os.environ.get("DRISHTI_SOURCE", "").strip()
    if raw:
        if raw.isdigit() or raw.startswith(("rtsp://", "http://", "https://")):
            engine.add_to_playlist(
                name=f"Webcam {raw}" if raw.isdigit() else raw,
                source_type="stream",
                source_uri=raw,
                display_uri=raw,
                auto_start=True,
            )
            return
        found = find_media(raw)
        if found is None:
            print(f"Could not find '{raw}'; loading the samples folder instead.")
            targets = [config.PROJECT_DIR / "samples", config.PROJECT_DIR / "sample"]
        else:
            targets = [found]
    else:
        targets = [config.PROJECT_DIR / "samples", config.PROJECT_DIR / "sample"]

    for target in targets:
        if not target.exists():
            continue
        if target.is_file():
            files = [target]
        else:
            all_files = [p for p in target.iterdir() if p.is_file()]
            videos = sorted(p for p in all_files if p.suffix.lower() in config.VIDEO_EXTENSIONS)
            images = sorted(p for p in all_files if p.suffix.lower() in config.IMAGE_EXTENSIONS)
            files = videos + images
        started = False
        for fp in files:
            ext = fp.suffix.lower()
            if ext in config.VIDEO_EXTENSIONS:
                stype = "video"
            elif ext in config.IMAGE_EXTENSIONS:
                stype = "image"
            else:
                continue
            engine.add_to_playlist(
                name=fp.name,
                source_type=stype,
                source_uri=str(fp.resolve()),
                display_uri=str(fp.relative_to(config.PROJECT_DIR))
                if fp.is_relative_to(config.PROJECT_DIR)
                else str(fp),
                auto_start=not started,
            )
            started = True
        if started:
            break


@asynccontextmanager
async def lifespan(_app: FastAPI):
    engine.warmup_async()
    _autoload_sources()
    yield
    engine.shutdown()


app = FastAPI(title="Drishti · Smart Vehicle & Plate Recognition", lifespan=lifespan)

STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.mount("/crops", StaticFiles(directory=str(CROPS_DIR)), name="crops")


class ConnectSourceRequest(BaseModel):
    source_type: str
    uri: str
    name: str | None = None
    auto_start: bool = True


class PlaybackRequest(BaseModel):
    action: str | None = None
    seek: float | None = None
    speed: float | None = None


class ZoneRequest(BaseModel):
    points: list[list[float]]
    zone_filter_only: bool | None = None


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/state")
def get_state() -> dict[str, Any]:
    return engine.get_state_snapshot()


@app.get("/api/stream")
def video_stream() -> StreamingResponse:
    return StreamingResponse(
        engine.iter_mjpeg_frames(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.get("/api/frame/latest")
def latest_frame() -> Response:
    jpeg = engine.get_latest_jpeg()
    if jpeg is None:
        raise HTTPException(status_code=404, detail="No frame available")
    return Response(
        content=jpeg,
        media_type="image/jpeg",
        headers={"Cache-Control": "no-store"},
    )


@app.websocket("/ws/telemetry")
async def telemetry_ws(websocket: WebSocket) -> None:
    await websocket.accept()
    try:
        while True:
            await websocket.send_json(engine.get_state_snapshot())
            await asyncio.sleep(0.35)
    except WebSocketDisconnect:
        return
    except Exception:
        return


@app.post("/api/source/upload")
async def upload_sources(
    files: list[UploadFile] = File(...),
    auto_start: bool = Form(True),
) -> dict[str, Any]:
    if not files:
        raise HTTPException(status_code=400, detail="No files provided")
    added = []
    for idx, upload in enumerate(files):
        original_name = Path(upload.filename or f"upload_{idx}.mp4").name
        ext = Path(original_name).suffix.lower()
        if ext in config.IMAGE_EXTENSIONS or ext == ".avif":
            stype = "image"
        elif ext in config.VIDEO_EXTENSIONS:
            stype = "video"
        else:
            raise HTTPException(status_code=400, detail=f"Unsupported file type: {ext}")

        dest = UPLOADS_DIR / f"{uuid.uuid4().hex[:8]}_{original_name}"
        with dest.open("wb") as out:
            shutil.copyfileobj(upload.file, out)
        item = engine.add_to_playlist(
            name=original_name,
            source_type=stype,
            source_uri=str(dest),
            display_uri=original_name,
            auto_start=(auto_start and idx == 0),
        )
        added.append(item.to_dict())
    return {"added": added, "state": engine.get_state_snapshot()}


@app.post("/api/source/connect")
def connect_source(req: ConnectSourceRequest) -> dict[str, Any]:
    stype = req.source_type.lower().strip()
    uri = req.uri.strip()
    if stype not in {"video", "image", "stream", "youtube"}:
        raise HTTPException(status_code=400, detail="Invalid source_type")
    if not uri:
        raise HTTPException(status_code=400, detail="Source path or URL is required")

    if stype in {"video", "image"}:
        p = Path(uri)
        if not p.is_absolute():
            p = config.PROJECT_DIR / p
        if not p.exists():
            raise HTTPException(status_code=404, detail=f"File not found: {uri}")
        uri = str(p.resolve())
        display_name = req.name or p.name
    elif stype == "stream":
        display_name = req.name or (f"Webcam {uri}" if uri.isdigit() else uri)
    else:
        display_name = req.name or "YouTube Stream"

    item = engine.add_to_playlist(
        name=display_name,
        source_type=stype,
        source_uri=uri,
        display_uri=uri,
        auto_start=req.auto_start,
    )
    return {"item": item.to_dict(), "state": engine.get_state_snapshot()}


@app.post("/api/playlist/{item_id}/start")
def start_playlist_item(item_id: str) -> dict[str, Any]:
    try:
        engine.start_item(item_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return engine.get_state_snapshot()


@app.delete("/api/playlist/{item_id}")
def delete_playlist_item(item_id: str) -> dict[str, Any]:
    engine.remove_from_playlist(item_id)
    return engine.get_state_snapshot()


@app.post("/api/playback")
def control_playback(req: PlaybackRequest) -> dict[str, Any]:
    engine.set_playback(action=req.action, seek=req.seek, speed=req.speed)
    return engine.get_state_snapshot()


@app.post("/api/zone")
def update_zone(req: ZoneRequest) -> dict[str, Any]:
    engine.set_zone(req.points, req.zone_filter_only)
    return engine.get_state_snapshot()


@app.post("/api/settings")
def update_settings(payload: dict[str, Any]) -> dict[str, Any]:
    engine.update_settings(payload)
    return engine.get_state_snapshot()


@app.get("/api/history")
def get_history(
    limit: int = 100,
    offset: int = 0,
    search: str | None = None,
    valid_only: bool | None = None,
    verified_only: bool | None = None,
) -> dict[str, Any]:
    items, total = db.list_events(
        limit=limit, offset=offset, search=search, valid_only=valid_only,
        verified_only=verified_only,
    )
    return {"items": items, "total": total}


@app.delete("/api/history")
def clear_history() -> dict[str, str]:
    db.clear()
    return {"status": "cleared"}


@app.get("/api/analytics")
def get_analytics() -> dict[str, Any]:
    return db.get_analytics()


@app.get("/api/export/csv")
def export_csv() -> Response:
    return Response(
        content=db.export_csv(),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="drishti_detections.csv"'},
    )
