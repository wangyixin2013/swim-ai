"""Single-user local FastAPI app."""

from pathlib import Path
from datetime import datetime, timezone
from uuid import uuid4
from contextlib import asynccontextmanager
from typing import Literal
import os, shutil
from fastapi import FastAPI, UploadFile, Form, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware
from pydantic import BaseModel
from database.store import Store
from .velocity import install
from .chat import install_chat
from .conversations import install_conversations
from vision.inspect_video import probe

ROOT = Path(__file__).resolve().parents[1]
MAX_BYTES = 250 * 1024 * 1024
MODES = Literal["unknown", "fixed", "moving", "flume"]
FORMATS = {
    ".mp4": "video/mp4",
    ".mov": "video/quicktime",
    ".webm": "video/webm",
    ".m4v": "video/mp4",
    ".avi": "video/x-msvideo",
}


class Video(BaseModel):
    id: str
    name: str
    mode: MODES
    created: str
    size: int
    width: int
    height: int
    fps: float
    frames: int
    duration: float


def create_app(directory: Path, url=None):
    store = Store(directory, url)

    @asynccontextmanager
    async def lifespan(app):
        directory.mkdir(parents=True, exist_ok=True)
        store.initialize()
        try:
            yield
        finally:
            store.engine.dispose()

    app = FastAPI(title="SwimAI", version="0.4.0", lifespan=lifespan)
    app.add_middleware(
        TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"]
    )

    def require(key):
        row = store.get(key)
        if not row:
            raise HTTPException(404, "Clip not found.")
        return row

    @app.get("/api/health")
    def health():
        return {"status": "ready", "database": store.engine.dialect.name}

    @app.get("/api/threads")
    def opened():
        return [
            c["id"]
            for c in store.all()
            if (directory / c["id"] / "conversation.json").exists()
        ]

    @app.get("/api/videos", response_model=list[Video])
    def index():
        return store.all()

    @app.post("/api/videos", response_model=Video, status_code=201)
    def upload(file: UploadFile, mode: MODES = Form("unknown")):
        name = Path((file.filename or "").replace(chr(92), "/")).name
        suffix = Path(name).suffix.lower()
        if suffix not in FORMATS:
            raise HTTPException(415, "Choose MP4, MOV, M4V, WebM or AVI.")
        if len(name) > 255:
            raise HTTPException(422, "Please shorten the filename.")
        if file.size and file.size > MAX_BYTES:
            raise HTTPException(413, "Clip exceeds 250 MiB.")
        key = uuid4().hex
        folder = directory / key
        folder.mkdir()
        path = folder / ("source" + suffix)
        size = 0
        try:
            with path.open("xb") as out:
                while chunk := file.file.read(1024**2):
                    size += len(chunk)
                    if size > MAX_BYTES:
                        raise HTTPException(413, "Clip exceeds 250 MiB.")
                    out.write(chunk)
            if not size:
                raise HTTPException(422, "This file is empty.")
            try:
                spec = probe(path, folder / "preview.jpg")
            except ValueError as e:
                raise HTTPException(422, str(e)) from e
            row = dict(
                id=key,
                name=name,
                mode=mode,
                created=datetime.now(timezone.utc).isoformat(),
                size=size,
                **spec,
            )
            store.add(row)
            return row
        except Exception:
            shutil.rmtree(folder, ignore_errors=True)
            raise

    @app.get("/api/videos/{key}", response_model=Video)
    def detail(key: str):
        return require(key)

    @app.get("/api/videos/{key}/preview", response_class=FileResponse)
    def preview(key: str):
        row = require(key)
        return FileResponse(
            directory / row["id"] / "preview.jpg", media_type="image/jpeg"
        )

    @app.get("/api/videos/{key}/media", response_class=FileResponse)
    def media(key: str):
        row = require(key)
        suffix = Path(row["name"]).suffix.lower()
        path = directory / row["id"] / ("source" + suffix)
        if not path.exists():
            raise HTTPException(404, "Source file missing.")
        return FileResponse(
            path,
            media_type=FORMATS[suffix],
            headers={"X-Content-Type-Options": "nosniff"},
        )

    @app.delete("/api/videos/{key}", status_code=204)
    def remove(key: str):
        with safe_delete(key):
            return delete_copy(key)

    def delete_copy(key):
        row = require(key)
        folder = directory / row["id"]
        try:
            if folder.exists():
                shutil.rmtree(folder)
        except OSError as e:
            raise HTTPException(
                409, "Close any open video player and try again."
            ) from e
        store.remove(key)

    install(app, require, directory)
    respond = install_chat(app, require, directory)
    safe_delete = install_conversations(app, require, directory, respond)

    web = ROOT / "frontend" / "dist"
    if web.is_dir():
        app.mount("/", StaticFiles(directory=web, html=True), name="web")
    return app


app = create_app(
    Path(os.getenv("SWIMAI_DATA", str(ROOT / "data"))), os.getenv("SWIMAI_DATABASE_URL")
)
