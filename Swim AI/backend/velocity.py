"""Motion routes for a single-user desktop app. One bounded run at a time."""

import csv
import io
import json
from pathlib import Path
from threading import Lock
from typing import Annotated, Literal

import cv2
from fastapi import HTTPException, Query, Response
from pydantic import BaseModel, Field

from vision.velocity import analyze, frame_jpeg

Fraction = Annotated[float, Field(ge=0, le=1)]
Box = tuple[Fraction, Fraction, Fraction, Fraction]


class Settings(BaseModel):
    camera: Literal["fixed", "moving"]
    start: float = Field(default=0, ge=0, allow_inf_nan=False)
    seconds: float = Field(default=4, ge=1, le=6)
    torso: Box = Field(description="Normalized x, y, width, height of the waist.")
    band: Box | None = Field(
        default=None, description="Pool background strip for a moving camera."
    )


def install(app, require, directory):
    lock = Lock()

    def source(key, seconds):
        row = require(key)
        folder = directory / row["id"]
        path = folder / ("source" + Path(row["name"]).suffix.lower())
        if not path.is_file():
            raise HTTPException(404, "Video file missing.")
        if seconds >= row["duration"] or round(seconds * row["fps"]) >= row["frames"]:
            raise HTTPException(422, "Choose an earlier start time.")
        return row, path

    def latest(key):
        path = directory / require(key)["id"] / "velocity.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None

    @app.get("/api/videos/{key}/frame", response_class=Response)
    def frame(key: str, seconds: float = Query(0, ge=0, allow_inf_nan=False)):
        _, path = source(key, seconds)
        try:
            return Response(frame_jpeg(path, seconds), media_type="image/jpeg")
        except (ValueError, cv2.error) as e:
            raise HTTPException(422, "Frame unavailable. Try an earlier start.") from e

    @app.get("/api/videos/{key}/velocity")
    def last_run(key: str):
        return latest(key)

    @app.post("/api/videos/{key}/velocity")
    def run(key: str, settings: Settings):
        row, path = source(key, settings.start)
        if row["mode"] == "flume":
            raise HTTPException(
                422,
                "Infinite pools require a flow reference to measure water-relative speed.",
            )
        if settings.camera == "moving" and not settings.band:
            raise HTTPException(422, "Draw a second box on stationary pool detail.")
        if not lock.acquire(blocking=False):
            raise HTTPException(
                409, "Another analysis is still running. Try again shortly."
            )
        temp = path.parent / "velocity.tmp"
        try:
            result = analyze(path, settings.model_dump())
            temp.write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
            temp.replace(path.parent / "velocity.json")
            return result
        except ValueError as e:
            raise HTTPException(422, str(e)) from e
        except cv2.error as e:
            raise HTTPException(
                422, "Could not track this clip. Try a different segment."
            ) from e
        except OSError as e:
            raise HTTPException(
                409, "Could not save results. Check the clip folder."
            ) from e
        finally:
            lock.release()

    @app.get("/api/videos/{key}/velocity.csv", response_class=Response)
    def download(key: str):
        data = latest(key)
        if not data:
            raise HTTPException(404, "Run an analysis first.")
        out = io.StringIO()
        writer = csv.DictWriter(
            out,
            fieldnames=[k for k in data["samples"][0] if k != "points"],
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(data["samples"])
        return Response(
            out.getvalue(),
            media_type="text/csv",
            headers={
                "Content-Disposition": f'attachment; filename="velocity-{key}.csv"'
            },
        )
