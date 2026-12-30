r"""SwimAI 0.8 | Linear waist speed interpolation for the 0.7 jump fix build.

Stop SwimAI and put this file beside start.bat. Run python swim_interpolate.py
and then .\start.bat. Open your clip and type "Interpolate speed" in chat.
This creates a new replay using saved data. Future Track waist runs include
the same processing automatically. No package installation, model download
or changes to your existing runs. Backups are in .speed-backup-*.
"""
from pathlib import Path
from base64 import b64decode
from hashlib import sha256
from tempfile import TemporaryDirectory, mkdtemp
import shutil
import sys
import zlib


def project():
    for root in (Path(__file__).resolve().parent, Path.cwd()):
        if all((root / name).is_file() for name in
               ("start.bat", "backend/main.py", "frontend/src/main.tsx",
                "vision/strokelab/tracking.py", "database/store.py")):
            return root.resolve()
    raise ValueError("Put this script beside the original start.bat, then try again.")


def digest(data):
    return sha256(data).hexdigest()


def update():
    root = project()
    print("Project:", root)
    if not (root / "backend" / "chat.py").is_file():
        raise ValueError("Use the Swim AI app folder with the working LangChain integration.")
    if not (root / "backend" / "conversations.py").is_file():
        raise ValueError("This update requires the SwimAI video chat version.")
    if not (root / "vision" / "waist.py").is_file():
        raise ValueError("This update requires the SwimAI per-frame waist tracker with jump repair.")
    changes = {}
    for name, item in PATCH.items():
        path = root / name
        if path.resolve() != path or (path.exists() and not path.is_file()):
            raise ValueError("Unexpected path: " + name)
        old = path.read_bytes() if path.is_file() else None
        if old is not None:
            if digest(old) == item["new"] or digest(old.replace(b"\r\n",b"\n"))==item["new"]:
                continue
            if digest(old.replace(b"\r\n", b"\n")) not in item["old"]:
                raise ValueError("Local changes detected in " + name + ". No files changed.")
        if "source" in item:
            new = item["source"].encode("utf-8")
        else:
            new = zlib.decompress(b64decode(item["asset"]))
        if digest(new) != item["new"]:
            raise ValueError("Incompatible app files. No files changed: " + name)
        changes[name] = (old, new)

    if not changes:
        print("Speed interpolation is already installed. Run .\\start.bat")
        return
    with TemporaryDirectory(prefix=".speed-stage-", dir=root) as tmp:
        stage = Path(tmp)
        backup = Path(mkdtemp(prefix=".speed-backup-", dir=root))
        print("Backup:", backup)
        for name, (old, new) in changes.items():
            target = stage / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(new)
            if old is not None:
                saved = backup / name
                saved.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(root / name, saved)
        (backup / "added.txt").write_text("\n".join(n for n,(old,_) in changes.items() if old is None), encoding="utf-8")
        applied = []
        try:
            for name, (old, new) in changes.items():
                path = root / name
                if (path.read_bytes() if path.exists() else None) != old:
                    raise ValueError("File changed during setup: " + name)
                path.parent.mkdir(parents=True, exist_ok=True)
                (stage / name).replace(path)
                applied.append(name)
                if path.read_bytes() != new:
                    raise OSError("Could not verify " + name)
        except BaseException:
            for name in reversed(applied):
                path = root / name
                if changes[name][0] is None:
                    path.unlink(missing_ok=True)
                else:
                    shutil.copy2(backup / name, path)
            raise
    print("Speed interpolation installed. Run .\\start.bat and open a saved clip.")


PATCH = {}
PATCH['README.md'] = {
    'old': ('8b9f14f682bb3b6fe255e7bc48a9089b5cb507b3afd17ca1ffc0c0997f85f49b',),
    'new': '1a000cd0149ce36c8d2765246f2af6f050998ec8e9978bedf93c157b36bb88b5',
    'source': r'''# SwimAI · Local video workspace

Import several videos at once. Open a clip to start automatic analysis in its own chat. The first result includes a video with a tracking marker, a synchronized speed plot and CSV export. The result plays in the page. No separate rendered video is created.

## Windows quick start

1. In VS Code, open the folder containing `start.bat`.
2. Run `.\start.bat` from the integrated PowerShell terminal. Python 3.11 or 3.12 is recommended. The launcher creates a project-only virtual environment, installs the web dependencies on the first run and opens the app. An internet connection is needed for initial package installation.
3. Open [the local app](http://127.0.0.1:8000) if a tab does not appear. Drop in one or more videos. Click **Analyze** on a row to start. Try a short H.264 MP4 first.
4. Stop the server with Ctrl+C. Run the launcher again to reopen your library. If port 8000 is busy, set `$env:SWIMAI_PORT="8010"` first.

The built React page is included. The launcher leaves your existing Python, PyTorch, model files and previous experiments alone. Select `.venv\Scripts\python.exe` as your VS Code interpreter if using F5.

## Architecture and status

| Directory | Responsibility | Status |
| --- | --- | --- |
| frontend | React and TypeScript UI | Working, built app in dist |
| backend | FastAPI REST routes and upload validation | Working |
| database | SQLAlchemy metadata, SQLite default | Working locally. Optional Postgres configuration below |
| vision | OpenCV previews and automatic motion tracking | Connected |
| vision/strokelab | Previous velocity experiments | CLI experiments and shared motion calculations |
| tests | API, persistence and numerical checks | Run with unittest |
| physics | Force and drag estimates | Design notes only |
| rag | Research retrieval | Design notes only |
| agent | Local LangChain tools and Qwen3 through Ollama | Connected through Ask SwimAI |

## How the video chat works

Opening a new clip starts a background OpenCV pass. Reopening the same clip restores the conversation. Analyze again reruns the entire clip. Selecting earlier results expands their replays. The replay displays projected speed and can seek from the graph.

- Ask “Analyze 2 to 5 seconds” or “Analyze the last 3 seconds” for a fresh run. Use seconds, including decimals. Each run stays in the conversation.
- Ask “What was my speed at 2.5 seconds?” for the nearest available sample in the latest interval.
- Other questions go to the local Qwen3 agent with the last six messages for context. The agent can request computed measurements. It cannot see frames. Direct timestamps and interval commands work without a model.
- The local worker processes one clip at a time. Keep this single-user app running until jobs finish. Interrupted jobs can be repeated with Analyze again.

The tracker follows a compact contrast feature and estimates camera translation from background texture. It works best for a continuous shot of one swimmer. It does not recognize identity, automatically distinguish a flume or separate simultaneous views. A cap, lane line or splash can be mistaken for the swimmer. Check the marker. Working images are resized to at most 720 pixels on the longer edge. The app samples around 15 times per second, up to 3,600 samples. Very long clips may have too few samples per second for the smoothing window. Only image motion is estimated. Gaps are left blank.

## Storage and REST API

SwimAI stores metadata in `data/library.db` and one folder per clip under `data/`. Each clip folder contains conversation.json and individual run JSON files. Old manual results in velocity.json are preserved. Back up the whole folder together. Override its location with `SWIMAI_DATA`. Delete removes the saved copy, chat, measurements and metadata. It leaves the input file intact. This is a single-user localhost app without authentication. Use trusted videos and keep it local.

[Interactive API docs](http://127.0.0.1:8000/docs) are available while running. The docs interface may load assets from a CDN. The app uses bundled assets.

| Method | Route | Behavior |
| --- | --- | --- |
| POST | /api/videos/{id}/open | Open or resume the conversation. Use ?again=true to rerun |
| GET | /api/videos/{id}/thread | Saved messages and job progress |
| POST | /api/videos/{id}/message | Send a question or time range |
| GET | /api/videos/{id}/runs/{run_id} | Get a specific replay |
| GET | /api/health | Storage backend and readiness |
| POST | /api/videos | Multipart file and optional mode (fixed, moving, flume or unknown) |
| GET | /api/videos | Saved videos in reverse chronological order |
| GET | /api/videos/{id} | Clip metadata |
| GET | /api/videos/{id}/preview | JPEG preview |
| GET | /api/videos/{id}/media | Original file, including browser range requests |
| DELETE | /api/videos/{id} | Remove saved copy |
| GET | /api/videos/{id}/tools | Read clip details, tracking coverage and measured speed summaries without a model |
| POST | /api/videos/{id}/ask | Ask the local Qwen3 model a question using the selected clip's tools |

File limit is 250 MiB. Metadata comes from the decoder and duration is estimated from frame count and reported FPS. Variable-frame-rate recordings can differ. No transcoding is performed. Browser codec support varies.

## Ask SwimAI with local Ollama

Use the composer under the analysis to ask about the selected video. Expand **Tools used** to inspect the evidence.

The integration uses `langchain` and `langchain-ollama` in this project's existing `.venv`. Install its dependencies with `.\.venv\Scripts\python.exe -m pip install -r agent/requirements.txt`. Install [Ollama for Windows](https://ollama.com/download/windows), run `ollama pull qwen3:4b` once, and keep Ollama running when asking questions. The app connects to `http://127.0.0.1:11434`; no API key is required. See [agent details](agent/README.md).

Only the question, recent chat context and computed tool results go to the local model. Speed is signed projected point motion in pixels per second over the saved analysis interval. Missing samples are excluded; these measurements do not establish physical swimming speed, forces or technique. A response labeled **Tool output** is a direct measurement fallback, not a model answer.

## Developer setup

After the launcher has created the environment, use these commands from the project root.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pip install -r agent/requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -v
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --reload --port 8000
```

For live frontend edits, run the following commands in a second terminal with Node 22.12+ installed.

```powershell
cd frontend
npm.cmd ci
npm.cmd run dev
```

The dev server forwards API calls to port 8000. Run `npm.cmd run build` in frontend to update the bundled app. The Windows launcher runs the built version.

To access the earlier experiments from the root, run `python -m vision.strokelab --help` in an interpreter with the original dependencies. See [experiment instructions](vision/EXPERIMENTS.md). The calibrated baseline still requires your original video and saved CoTracker results. No videos, weights or private results are bundled.

## Optional PostgreSQL and pgvector

SQLite is sufficient for the video library. The following PowerShell example starts only the database in Docker and uses a local Python server. Install the development requirements first. Use a fresh random password and keep it for future starts with the same volume. The init script runs on first volume creation. Changing databases does not migrate existing records.

```powershell
$env:SWIMAI_DB_PASSWORD = [guid]::NewGuid().ToString("N")
docker compose up -d --wait
$env:SWIMAI_DATABASE_URL = "postgresql+psycopg://swimai:$($env:SWIMAI_DB_PASSWORD)@127.0.0.1:5433/swimai"
.\.venv\Scripts\python.exe start.py
```

To return to SQLite, stop the server, run `Remove-Item Env:SWIMAI_DATABASE_URL` in that terminal and restart. The vector extension is reserved for future retrieval.

## Optional waist tracking

Open one swimmer's video, wait for the first contrast analysis and select **Track waist**. You can also ask "Track my hips from 1 to 4 seconds". Follow-up intervals and **Analyze again** reuse the last target. **Track contrast** switches back. The chat keeps previous replays. The tracker runs in Python even when Ollama is offline.

Run `python swim_jump_fix.py` next to start.bat with the app stopped. It installs ONNX Runtime into .venv if needed, and reuses a compatible ONNX CUDA runtime if available. CPU inference is the fallback. The chat report identifies the runtime used. Supported model weights are the SwimXYZ ViTPose-L FP16 ONNX file from [Nobut1](https://huggingface.co/Nobut1/nobut-swimmer-pose). The updater checks models/swim.onnx and the adjacent vit_test folder before downloading weights. Set SWIMAI_VITPOSE to an absolute path to use another copy of those weights.

Waist speed estimates the projected motion of the hip midpoint. ViTPose runs once on every decoded frame of the selected interval. Only the camera estimate uses optical flow in waist mode. Download the replay CSV for zero-based frame indices, raw hip and shoulder scores, and gap reasons. The scores are heatmap peaks, not calibrated probabilities. The existing background translation estimate and 0.6 second smoothing window apply to both trackers. Values are in working-image pixels per second. The method assumes one visible swimmer and can drift during splashes, occlusion or camera zoom. Inspect the marker before interpreting peaks. A gap means a sample was withheld. The fraction of usable samples does not establish accuracy.


### Running the per-frame version

Reopen a saved clip and type `Track waist` for a new run. Old runs stay unchanged. The contrast tracker still samples at about 15 Hz. A short interval such as `Track my hips from 0 to 3 seconds` is a useful first test.

The optional GPU worker runs in an existing Python environment with OpenCV, NumPy, ONNX Runtime GPU and compatible CUDA libraries. The updater checks its own interpreter, and the app also checks the previous vit_test/.gpuenv installation on Windows. Set SWIMAI_GPU_PYTHON to a specific Python executable to override the selection. Set SWIMAI_POSE_DEVICE to cpu to disable GPU use. Restart SwimAI after changing environment variables. No PyTorch installation is performed.


### Short hip tracking jumps

Run the updater once, restart the app, open a clip, and type `Track waist` to produce a fresh analysis. The updater includes the earlier per-frame tracker. Your saved replays are unchanged.

If the detected hips suddenly jump away for one to three frames and jump back close to the original position, the tracker estimates the intervening positions by linear interpolation in time. It does this before calculating speed. Both jumps must exceed 9.1% of the longer working image dimension, about 66 pixels at 720 px. The two anchors must be within 75% of that threshold. Missing detections, persistent shifts, and camera tracking gaps are left alone. The CSV marks corrected rows in `pose_rejection` as `position jump (interpolated)`. Model scores still refer to the original predictions. The run JSON retains the original coordinates in `raw_point` for corrected samples.

### Linear interpolation of forward waist speed

Install with `python swim_interpolate.py` beside start.bat while the server is stopped, then restart. Type **Interpolate speed** in a clip's chat to create a new replay from its latest saved waist analysis. The original stays in the thread. Future **Track waist** runs apply this automatically. Contrast mode is unchanged.

For continuous forward swimming, negative speed is invalid. Values below 10% of the median of the original finite speeds in the analyzed interval are invalid only within 0.15 seconds of a gap, negative speed, rejected pose or corrected hip jump. Newly flagged lows do not propagate the rule. Linear interpolation uses the nearest valid speed on either side, weighted by timestamps. Only internal gaps shorter than 0.20 seconds are filled. The CSV keeps the original raw_speed_px_s, the resulting speed_px_s, speed_source (tracked, linear or missing) and speed_gap (the reason for the original gap). Interpolation does not invent hip positions.
''',
}
PATCH['agent/tools.py'] = {
    'old': ('38973d3a819782c5530807be23f3ffbd0f67a75efbc58c5ad0a17ee92e4fdd91',),
    'new': '56651e51b4283d251dabee9f11c67c14a0cc1745300e0a7d85cd2f5fa124bfa0',
    'source': r'''"""Compute facts in Python. Each tool is bound to one video by FastAPI."""

from math import isfinite
from statistics import mean, pstdev

from langchain.tools import tool


def make_tools(clip, run):
    rows = run["samples"] if run else []
    valid = [
        s
        for s in rows
        if isinstance(s.get("speed_px_s"), (float, int)) and isfinite(s["speed_px_s"])
    ]
    missing = "No usable speed measurements. Motion analysis has no result. Try a different interval in chat."

    cleanup = (run or {}).get("speed_cleanup")
    quality = (
        f"Includes {cleanup['filled']} linearly interpolated speeds. "
        if cleanup
        else ""
    )

    @tool
    def clip_info() -> str:
        """Read this video's dimensions, frame rate, length and camera label."""
        return (
            f"{clip['width']} x {clip['height']} pixels, {clip['fps']} fps, "
            f"{clip['duration']} seconds. Recording setup: {clip['mode']}."
        )

    @tool
    def tracking_quality() -> str:
        """Check coverage, reliability limits, image resolution and tracking interval."""
        if not rows:
            return missing
        return (
            f"{len(valid)}/{len(rows)} usable speed samples in {rows[0]['seconds']:.2f}–{rows[-1]['seconds']:.2f} s. "
            f"Camera setting: {run['settings']['camera']}. Method: {run.get('method', 'optical flow')}. "
            f"Working image: {run['width']} x {run['height']}. "
            f"{quality}Coverage does not measure accuracy. Check the tracking dots for drift."
        )

    @tool
    def speed_summary() -> str:
        """Find lowest and highest signed projected image speeds, timestamps and variation."""
        if not valid:
            return missing

        def describe(row):
            pct = row.get("relative_percent")
            rel = (
                f" ({pct:.1f}% of interval mean)"
                if pct is not None and len(valid) == len(rows)
                else ""
            )
            return f"{row['speed_px_s']:.2f} px/s{rel} at {row['seconds']:.2f} s"

        speeds = [r["speed_px_s"] for r in valid]
        return (
            (
                "Waist estimate from the hip midpoint. "
                if run["settings"].get("target") == "waist"
                else ""
            )
            + f"Lowest {describe(min(valid, key=lambda r: r['speed_px_s']))}. "
            f"Highest {describe(max(valid, key=lambda r: r['speed_px_s']))}. "
            f"Sample mean {mean(speeds):.2f} px/s. Standard deviation {pstdev(speeds):.2f} px/s. "
            f"{len(valid)}/{len(rows)} samples usable. Gaps excluded. "
            f"{quality}Signed motion in the image only. Physical swimming speed and force are unknown."
        )

    return [clip_info, tracking_quality, speed_summary]
''',
}
PATCH['backend/conversations.py'] = {
    'old': ('56cd82502fb2042b3ad855b7acd0233bb4efcfcfde67f8c65bfe8eb73a3cde2e',),
    'new': '7f98ae5b375e4758aa39818abd87afd7671d889aa54f59edfd61e59b589eb426',
    'source': r'''"""Per-clip history and automatic tracking. One worker keeps CPU use bounded."""

import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from threading import RLock
from uuid import uuid4

from fastapi import HTTPException

from vision.automatic import scan
from vision.speed_gaps import fill_waist_speeds

from .chat import Ask

log = logging.getLogger("swimai.conversations")
PAIR = re.compile(
    r"(?<![\d.\-])(\d+(?:\.\d+)?)\s*(?:s(?:ec(?:ond)?s?)?)?\s*(?:to|through|until|and|[-–—])\s*(\d+(?:\.\d+)?)\s*(?:s(?:ec(?:ond)?s?)?)?(?![\d.])",
    re.IGNORECASE,
)
AT = re.compile(r"\bat\s+(\d+(?:\.\d+)?)\s*(?:s(?:ec(?:ond)?s?)?)?\b", re.IGNORECASE)


def load(path, default=None):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(data, allow_nan=False, ensure_ascii=False), encoding="utf-8"
    )
    tmp.replace(path)


def target_request(text, current):
    """Resolve explicit tracker requests before invoking the language model."""
    if re.search(r"\b(?:don't|do not|stop|never|without)\b", text, re.IGNORECASE):
        return None
    if re.search(r"\b(?:waist|hips?|pelvis|vitpose)\b", text, re.IGNORECASE):
        target = "waist"
    elif re.search(r"\bcontrast\b", text, re.IGNORECASE):
        target = "contrast"
    else:
        return None
    command = re.search(
        r"\b(?:re-?)?(?:track|analy[sz]e|run|scan|switch|use|try|measure|calculate)\b",
        text,
        re.IGNORECASE,
    )
    if command or (
        current != target
        and re.search(
            r"\b(?:speed|fast|velocity|motion|tracking)\b", text, re.IGNORECASE
        )
    ):
        return target
    return None


def last_result(messages):
    return next(
        (m for m in reversed(messages) if m.get("kind") in ("analysis", "notice")),
        {},
    )


def at_time(run, time):
    rows = run["samples"] if run else []
    if not rows or not rows[0]["seconds"] <= time <= run["settings"]["end"]:
        return "That time is outside my latest results. Ask me to analyze an interval containing it."
    row = min(rows, key=lambda s: abs(s["seconds"] - time))
    if row["speed_px_s"] is None:
        return "Tracking was unavailable at that point. I left a gap."
    if row.get("speed_source") == "linear":
        return f"At {row['seconds']:.2f} s, the interpolated waist speed was {row['speed_px_s']:.2f} px/s."
    point = (
        "hip midpoint" if run["settings"].get("target") == "waist" else "contrast point"
    )
    return f"At {row['seconds']:.2f} s, the estimated {point} speed was {row['speed_px_s']:.2f} px/s."


def report(run):
    valid = [r for r in run["samples"] if r["speed_px_s"] is not None]
    low = min(valid, key=lambda s: s["speed_px_s"])
    high = max(valid, key=lambda s: s["speed_px_s"])
    mode = run["settings"]["camera"]
    note = {
        "screen": "I could not verify camera movement. This shows screen motion only.",
        "moving": "I estimated camera movement from background features.",
        "fixed": "I treated the camera as stationary.",
    }[mode]
    waist = run["settings"].get("target") == "waist"
    label = (
        "Waist speed (estimated from the midpoint of both hips)"
        if waist
        else "The contrast point's speed"
    )
    detail = ""
    if waist and "pose_device" in run:
        detail = (
            f"ViTPose ({run['pose_device']}) processed {run['pose_calls']} frames. "
            f"{run['pose_detections']} hip positions passed the checks. "
            f"Frames interpolated after sudden jumps: {run.get('interpolated_frames', 0)}. "
            f"{run['usable']} frames had usable speed estimates. "
        )
    if info := run.get("speed_cleanup"):
        detail += (
            f"Linear interpolation filled {info['filled']} missing speed samples. "
            f"{info['unfilled']} remain missing. "
        )
    return (
        f"{detail}{label} ranged from {low['speed_px_s']:.1f} px/s at {low['seconds']:.2f} s "
        f"to {high['speed_px_s']:.1f} px/s at {high['seconds']:.2f} s. {note} "
        "Check that the marker stays on the swimmer."
    )


def request_range(text, duration):
    pair = PAIR.search(text)
    if pair and re.search(
        r"\b(?:analy[sz]e|scan|check|track|rerun|from|between|during|show|speed|seconds?)\b|\d\s*s\b",
        text,
        re.IGNORECASE,
    ):
        return tuple(float(s) for s in pair.groups())
    relative = re.search(r"\b(first|last)\s+(\d+(?:\.\d+)?)\s*s", text, re.IGNORECASE)
    if relative:
        n = float(relative[2])
        return (0, n) if relative[1].lower() == "first" else (duration - n, duration)
    if re.fullmatch(
        r"(?i)(?:please )?(?:re-?)?(?:analy[sz]e|scan|track|run)(?: the)?(?: whole| full)?(?: video| clip)?(?: again)?[.!? ]*",
        text.strip(),
    ):
        return (0, duration)


def install_conversations(app, require, directory, ask):
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="swim")
    mutex = RLock()
    pending = {}
    chatting = set()

    @contextmanager
    def safe_delete(key):
        with mutex:
            if key in pending or key in chatting:
                raise HTTPException(
                    409,
                    "Wait for the current analysis or reply before deleting this clip.",
                )
            yield

    def history(folder):
        return load(folder / "conversation.json", [])

    def append(folder, *messages):
        write(folder / "conversation.json", history(folder) + list(messages))

    def run_job(key, clip, folder, start, end, target, question):
        def progress(n):
            with mutex:
                pending[key] = {"progress": n, "state": "running", "target": target}

        try:
            progress(0)
            source = folder / ("source" + Path(clip["name"]).suffix.lower())
            run = scan(source, clip, start, end, progress, target)
            name = uuid4().hex
            write(folder / (name + ".json"), run)
            summary = report(run)
            at = AT.search(question or "")
            if at and re.search(r"speed|fast|velocity", question, re.IGNORECASE):
                summary += " " + at_time(run, float(at[1]))
            entry = {
                "role": "assistant",
                "kind": "analysis",
                "run": name,
                "text": summary,
            }
        except ValueError as exc:
            entry = {"role": "assistant", "kind": "notice", "text": str(exc)}
        except Exception:
            log.exception("Analysis failed")
            entry = {
                "role": "assistant",
                "kind": "notice",
                "text": "I couldn't process this recording. You can still ask about its details or retry a shorter interval.",
            }
        entry["target"] = target
        with mutex:
            try:
                append(folder, entry)
            finally:
                pending.pop(key, None)

    def start_job(key, clip, folder, start, end, question=None, target="contrast"):
        if not 0 <= start < end <= clip["duration"] + 0.0001:
            raise HTTPException(
                422,
                f"Use a start and end between 0 and {clip['duration']:.2f} seconds.",
            )
        if question:
            append(folder, {"role": "user", "text": question})
        pending[key] = {"state": "queued", "progress": 0, "target": target}
        pool.submit(run_job, key, clip, folder, start, end, target, question)

    def view(key, folder):
        return {
            "messages": history(folder),
            "job": pending.get(key),
            "replying": key in chatting,
        }

    @app.get("/api/videos/{key}/thread")
    def thread(key: str):
        with mutex:
            folder = directory / require(key)["id"]
            return view(key, folder)

    @app.post("/api/videos/{key}/open")
    def open_chat(key: str, again: bool = False):
        with mutex:
            clip = require(key)
            folder = directory / clip["id"]
            if (
                key not in pending
                and key not in chatting
                and (again or not history(folder))
            ):
                start_job(
                    key,
                    clip,
                    folder,
                    0,
                    clip["duration"],
                    target=last_result(history(folder)).get("target", "contrast"),
                )
            return view(key, folder)

    @app.get("/api/videos/{key}/runs/{run_id}")
    def playback(key: str, run_id: str):
        folder = directory / require(key)["id"]
        if not any(item.get("run") == run_id for item in history(folder)):
            raise HTTPException(404, "No such analysis.")
        data = load(folder / (run_id + ".json"))
        if not data:
            raise HTTPException(404, "Result unavailable.")
        return data

    @app.post("/api/videos/{key}/message")
    def message(key: str, body: Ask):
        with mutex:
            clip = require(key)
            folder = directory / clip["id"]
            if key in pending or key in chatting:
                raise HTTPException(409, "Please wait for the current reply.")
            text = body.question
            messages = history(folder)
            latest = last_result(messages)
            if re.fullmatch(
                r"interpolate(?: (?:waist )?speed(?:s)?| gaps)?[.!]?",
                text.strip(),
                re.IGNORECASE,
            ):
                previous = next(
                    (
                        m
                        for m in reversed(messages)
                        if m.get("target") == "waist" and m.get("run")
                    ),
                    None,
                )
                if not previous:
                    raise HTTPException(
                        422, "Use Track waist first. No saved waist analysis was found."
                    )
                run = load(folder / (previous["run"] + ".json"))
                if not run:
                    raise HTTPException(404, "The saved waist analysis is missing.")
                if "speed_cleanup" in run:
                    raise HTTPException(
                        422,
                        "The latest waist analysis already includes linear interpolation.",
                    )
                try:
                    fill_waist_speeds(run)
                except ValueError as exc:
                    raise HTTPException(422, str(exc)) from exc
                name = uuid4().hex
                write(folder / (name + ".json"), run)
                append(
                    folder,
                    {"role": "user", "text": text},
                    {
                        "role": "assistant",
                        "kind": "analysis",
                        "target": "waist",
                        "run": name,
                        "text": "Updated the last saved waist analysis without rerunning ViTPose. "
                        + report(run),
                    },
                )
                return view(key, folder)
            current = latest.get("target", "contrast")
            requested = target_request(text, current if latest.get("run") else None)
            interval = request_range(text, clip["duration"])
            if interval or requested:
                interval = interval or (0, clip["duration"])
                start_job(
                    key,
                    clip,
                    folder,
                    *interval,
                    question=text,
                    target=requested or current,
                )
                return view(key, folder)
            chatting.add(key)
        try:
            run = (
                load(folder / (latest["run"] + ".json"))
                if latest and latest.get("run")
                else None
            )
            at = AT.search(text)
            evidence = []
            if at and re.search(
                r"speed|fast|slow|velocity|moving|motion", text, re.IGNORECASE
            ):
                reply = at_time(run, float(at[1]))
                source = "measurements"
            else:
                previous = [
                    {"role": m["role"], "content": m["text"][:350]}
                    for m in messages[-6:]
                ]
                if previous and previous[0]["role"] == "assistant":
                    previous.insert(
                        0,
                        {
                            "role": "user",
                            "content": "Review the analysis of this clip.",
                        },
                    )
                try:
                    result = ask(key, body, previous, run)
                except HTTPException as exc:
                    if exc.status_code != 503:
                        raise
                    try:
                        from agent.agent import check_tools
                        from agent.tools import make_tools
                    except ImportError:
                        result = {
                            "source": "tools",
                            "answer": str(exc.detail),
                            "evidence": [],
                        }
                    else:
                        values = check_tools(make_tools(clip, run))
                        result = {
                            "source": "tools",
                            "answer": str(exc.detail)
                            + " Direct results are available below.",
                            "evidence": values,
                        }
                reply = result["answer"]
                evidence = result["evidence"]
                source = result["source"]
            with mutex:
                append(
                    folder,
                    {"role": "user", "text": text},
                    {
                        "role": "assistant",
                        "text": reply,
                        "evidence": evidence,
                        "source": source,
                    },
                )
        finally:
            with mutex:
                chatting.discard(key)
        with mutex:
            return view(key, folder)

    return safe_delete
''',
}
PATCH['frontend/src/Replay.tsx'] = {
    'old': ('ee28d4c0a38d4b4b0d75b4b4117dc34f3622dcf584df0e82636c7da14b6c3696',),
    'new': 'd65306d1645866a27836687324f5a79a88c7a8a32d4e1d59756c53b7e73ef348',
    'source': r'''import { useEffect, useRef, useState, useMemo } from "react";
import { Download, Play, Pause } from "lucide-react";
import { api } from "./api";
import type { Clip } from "./main";
type Sample = {
  frame_index?: number;
  left_hip_score?: number;
  right_hip_score?: number;
  left_shoulder_score?: number;
  right_shoulder_score?: number;
  pose_rejection?: string;
  speed_gap?: string;
  raw_speed_px_s?: number | null;
  speed_source?: "tracked" | "linear" | "missing";
  seconds: number;
  speed_px_s: number | null;
  point: [number, number] | null;
  relative_percent: number | null;
};
type Run = {
  settings: { start: number; end: number; camera: string; target?: string };
  samples: Sample[];
  usable: number;
  width: number;
  height: number;
};
function Summary({ data, clip }: { data: Run; clip: Clip }) {
  const base = "/api/videos/" + clip.id;
  const { start, end } = data.settings;
  const rows = data.samples;
  const [t, setTime] = useState(start),
    [playing, setPlaying] = useState(false),
    [fallback, setFallback] = useState(false);
  const player = useRef<HTMLVideoElement>(null);
  const n = Math.max(
    0,
    Math.min(
      rows.length - 1,
      Math.round(
        ((t - rows[0].seconds) /
          (rows[rows.length - 1].seconds - rows[0].seconds)) *
          (rows.length - 1),
      ),
    ),
  );
  const current = rows[n];
  useEffect(() => {
    if (!playing) return;
    let id = 0,
      prev = performance.now(),
      time = t;
    function tick(now: number) {
      const el = player.current;
      if (fallback) time += (now - prev) / 1000;
      else if (el) time = el.currentTime;
      prev = now;
      if (time >= end) {
        el?.pause();
        setTime(end);
        setPlaying(false);
        return;
      }
      setTime(time);
      id = requestAnimationFrame(tick);
    }
    id = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(id);
  }, [playing, fallback]);
  function seek(time: number) {
    const value = Math.max(start, Math.min(end, time));
    setTime(value);
    if (player.current) player.current.currentTime = value;
    if (fallback) setPlaying(false);
  }
  function toggle() {
    if (t >= end - 0.025) seek(start);
    if (fallback) {
      setPlaying(!playing);
      return;
    }
    const el = player.current;
    if (!el) return;
    if (playing) el.pause();
    else el.play().catch(() => setFallback(true));
  }
  const x = (time: number) => (700 * (time - start)) / (end - start);
  const { path, y } = useMemo(() => {
    const vals = rows.flatMap((r) =>
      r.speed_px_s == null ? [] : [r.speed_px_s],
    );
    const low = Math.min(...vals, 0),
      high = Math.max(...vals, 1);

    const y = (v: number) => 70 - (62 * (v - low)) / (high - low);
    const path = rows
      .map((r, i) =>
        r.speed_px_s === null
          ? ""
          : (rows[i - 1]?.speed_px_s == null ? "M" : "L") +
            x(r.seconds).toFixed(1) +
            " " +
            y(r.speed_px_s).toFixed(1),
      )
      .join(" ");
    return { path, y };
  }, [rows, start, end]);
  function download() {
    const extra = rows[0].frame_index !== undefined;
    const audit = rows[0].speed_source !== undefined;
    const header =
      "seconds,speed_px_s,relative_percent" +
      (extra
        ? ",frame_index,hip_x_fraction,hip_y_fraction,left_hip_score,right_hip_score,left_shoulder_score,right_shoulder_score,pose_rejection,speed_gap"
        : "") +
      (audit ? ",raw_speed_px_s,speed_source" : "");
    const csv =
      header +
      "\n" +
      rows
        .map((r) =>
          [
            r.seconds,
            r.speed_px_s,
            r.relative_percent,
            ...(extra
              ? [
                  r.frame_index,
                  r.point?.[0],
                  r.point?.[1],
                  r.left_hip_score,
                  r.right_hip_score,
                  r.left_shoulder_score,
                  r.right_shoulder_score,
                  r.pose_rejection,
                  r.speed_gap,
                ]
              : []),
            ...(audit ? [r.raw_speed_px_s, r.speed_source] : []),
          ].join(","),
        )
        .join("\n");
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
    a.download =
      (data.settings.target === "waist" ? "waist-" : "motion-") +
      clip.id.slice(0, 8) +
      "-" +
      start +
      ".csv";
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }
  return (
    <div className="replay">
      <div className="movie" onClick={toggle}>
        <div
          className="picture"
          style={{
            aspectRatio: clip.width + "/" + clip.height,
            width: "min(100%, " + (39 * clip.width) / clip.height + "vh)",
          }}
        >
          {fallback ? (
            <img
              alt="Tracked frame"
              src={base + "/frame?seconds=" + current.seconds}
            />
          ) : (
            <video
              playsInline
              muted
              ref={player}
              preload="auto"
              src={base + "/media"}
              onLoadedMetadata={(e) => {
                e.currentTarget.currentTime = start;
              }}
              onPlay={() => setPlaying(true)}
              onPause={() => setPlaying(false)}
              onEnded={() => {
                setTime(end);
                setPlaying(false);
              }}
              onError={() => setFallback(true)}
            />
          )}
          {current.point && (
            <span
              className="reticle"
              style={{
                left: current.point[0] * 100 + "%",
                top: current.point[1] * 100 + "%",
              }}
            />
          )}
        </div>
        <div className="reading">
          {current.speed_px_s === null
            ? "Tracking gap"
            : current.speed_px_s.toFixed(1) +
              " px/s" +
              (current.speed_source === "linear" ? " · Interpolated" : "")}
        </div>
      </div>
      <div className="transport">
        <button onClick={toggle} aria-label={playing ? "Pause" : "Play"}>
          {playing ? (
            <Pause size={17} />
          ) : (
            <Play fill="currentColor" size={17} />
          )}
        </button>
        <span>{t.toFixed(2)} s</span>
        <input
          aria-label="Seek video"
          type="range"
          min={start}
          max={end}
          step={0.01}
          value={t}
          onChange={(e) => seek(+e.target.value)}
        />
        <span>{end.toFixed(2)} s</span>
      </div>
      <div className="graph">
        <div className="statline">
          <b>
            {data.settings.target === "waist"
              ? "Waist speed"
              : "Projected speed"}
          </b>
          <span>
            {data.usable}/{rows.length} samples · {data.width} × {data.height}{" "}
            px
          </span>
          <button aria-label="Download CSV" onClick={download}>
            <Download size={15} /> CSV
          </button>
        </div>
        <svg
          viewBox="0 0 700 80"
          preserveAspectRatio="none"
          role="img"
          aria-label="Signed speed over time"
          onClick={(e) => {
            const rect = e.currentTarget.getBoundingClientRect();
            seek(
              start + ((end - start) * (e.clientX - rect.left)) / rect.width,
            );
          }}
        >
          {[8, 39, 70].map((a) => (
            <path
              key={a}
              d={"M0 " + a + "h700"}
              stroke="#dfebf3"
              strokeDasharray="4 4"
            />
          ))}
          <path d={"M0 " + y(0) + "h700"} stroke="#acc4d5" />
          <path
            d={path}
            stroke="#038d94"
            strokeWidth="2.5"
            vectorEffect="non-scaling-stroke"
            fill="none"
          />
          <path d={"M" + x(t) + " 0v80"} stroke="#1762cb" strokeWidth="2" />
          {current.speed_px_s !== null && (
            <circle cx={x(t)} cy={y(current.speed_px_s)} r={4} fill="#1762cb" />
          )}
        </svg>
        <div className="axis">
          <span>{start.toFixed(2)} s</span>
          <span>Image motion · px/s</span>
          <span>{end.toFixed(2)} s</span>
        </div>
      </div>
    </div>
  );
}
export function Replay({ clip, run }: { clip: Clip; run: string }) {
  const [data, setData] = useState<Run | null>(null),
    [error, setError] = useState("");
  useEffect(() => {
    api<Run>("videos/" + clip.id + "/runs/" + run)
      .then(setData)
      .catch((e) => setError(e.message));
  }, [clip.id, run]);
  return data ? (
    <Summary data={data} clip={clip} />
  ) : (
    <p>{error || "Loading analysis…"}</p>
  );
}
''',
}
PATCH['tests/test_speed_gaps.py'] = {
    'old': (None,),
    'new': 'eb1aea41dc80a5b4772aae81f17b7b94141535654725a8ffb0f3d3f6f81c6bf3',
    'source': r'''from unittest import TestCase
from vision.speed_gaps import fill_waist_speeds


def waist(values, dt=0.05):
    rows = [{"seconds": i * dt, "speed_px_s": v} for i, v in enumerate(values)]
    return {"settings": {"target": "waist"}, "samples": rows}


class SpeedGapTests(TestCase):
    def test_interpolate_internal_only(self):
        run = waist([None, -2, 100, -4, None, 160, 100, None])
        fill_waist_speeds(run)
        rows = run["samples"]
        self.assertEqual(
            [s["speed_px_s"] for s in rows], [None, None, 100, 120, 140, 160, 100, None]
        )
        self.assertEqual(rows[3]["raw_speed_px_s"], -4)
        self.assertEqual(rows[4]["speed_source"], "linear")
        self.assertEqual(run["speed_cleanup"]["filled"], 2)
        self.assertEqual(run["usable"], 5)

    def test_proximity_does_not_cascade(self):
        run = waist([100] * 5 + [None, 100, 100, 9, 8, 100, 100, 100, 100])
        fill_waist_speeds(run)
        self.assertEqual(run["samples"][8]["speed_source"], "linear")
        self.assertEqual(run["samples"][9]["speed_px_s"], 8)

    def test_long_gap_and_exact_cutoff(self):
        run = waist([100] * 5 + [None] * 4 + [10, 100, 100, 100])
        fill_waist_speeds(run)
        self.assertEqual(run["speed_cleanup"]["filled"], 0)
        self.assertEqual(run["samples"][9]["speed_px_s"], 10)

    def test_repeat_and_other_modes(self):
        run = waist([100, None, 140])
        fill_waist_speeds(run)
        fill_waist_speeds(run)
        self.assertIsNone(run["samples"][1]["raw_speed_px_s"])
        self.assertEqual(run["samples"][1]["speed_px_s"], 120)
        run = waist([100, None, 140])
        run["settings"]["target"] = "contrast"
        fill_waist_speeds(run)
        self.assertIsNone(run["samples"][1]["speed_px_s"])
''',
}
PATCH['tests/test_waist.py'] = {
    'old': ('257b13c45b826dfccd40d6d1dc39dd5c30dd28466ab3cf0aae13d9bb06e42d2b',),
    'new': 'bccecd10d622cd93129477eb83d322efca2584a13c467f6ef25329d0ab6f70a7',
    'source': r'''from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from backend.conversations import target_request
from backend.main import create_app
from tests import test_conversations
from tests.test_velocity import fixture
from vision.automatic import interpolate_hip_jumps, scan
from vision.waist import HipTracker, midpoint


class WaistTests(TestCase):
    def test_position(self):
        pts = np.array(
            [
                [120.0, 80.0, 0.7],
                [140.0, 80.0, 0.9],
                [140.0, 30.0, 0.7],
                [125.0, 30.0, 0.8],
            ]
        )
        np.testing.assert_allclose(midpoint(pts, 200, 150)[0], [130, 80])
        pts[1, 2] = 0.1
        self.assertIsNone(midpoint(pts, 200, 150))
        pts[1] = [-10, 80, 0.9]
        self.assertIsNone(midpoint(pts, 200, 150))

    @staticmethod
    def pose(k):
        x = 115 + 2 * k
        return np.array(
            [
                [x - 8, 77, 0.83],
                [x + 8, 77, 0.91],
                [x + 72, 62, 0.89],
                [x + 75, 65, 0.78],
            ]
        )

    def test_jump_corrected_before_velocity(self):
        with TemporaryDirectory() as folder:
            src = Path(folder) / "move.avi"
            fixture(src, True)
            predictions = [self.pose(k) for k in range(60)]
            predictions[24][:, 0] += 180
            with patch.object(HipTracker, "predict", side_effect=predictions):
                data = scan(
                    src,
                    {"fps": 30, "frames": 60, "mode": "fixed"},
                    0,
                    2,
                    target="waist",
                )
            self.assertEqual(data["interpolated_frames"], 1)
            row = data["samples"][24]
            self.assertEqual(row["point_source"], "interpolated")
            self.assertAlmostEqual(row["point"][0], 163 / 640, places=4)
            self.assertAlmostEqual(row["raw_point"][0], 343 / 640, places=4)
            self.assertAlmostEqual(row["speed_px_s"], 60, places=2)

    def test_out_and_back_only(self):
        for count in (1, 2, 3):
            times = np.arange(9, dtype=float) / 30
            expected = np.column_stack((300 + 120 * times, 80 + 30 * times))
            original = expected.copy()
            original[3 : 3 + count] += [150, -50]
            corrected, mask = interpolate_hip_jumps(original, times, 65.52)
            np.testing.assert_allclose(corrected, expected)
            self.assertEqual(mask.sum(), count)
        for x in (
            [0, 3, 102, 105, 108],
            [0, 3, 102, np.nan, 8],
            [0, 120, 120, 120, 120, 0],
        ):
            xy = np.column_stack((x, np.zeros(len(x))))
            corrected, mask = interpolate_hip_jumps(xy, np.arange(len(x)), 65.52)
            self.assertFalse(mask.any())
            np.testing.assert_allclose(corrected, xy, equal_nan=True)

    def test_full_rate_and_rejection(self):
        with TemporaryDirectory() as folder:
            src = Path(folder) / "move.avi"
            fixture(src, True)
            predictions = [self.pose(k) for k in range(60)]
            predictions[16][0, 2] = 0.22
            with (
                patch.object(HipTracker, "predict", side_effect=predictions) as predict,
                patch("vision.automatic.camera_step") as camera,
                patch("cv2.calcOpticalFlowPyrLK") as flow,
            ):
                data = scan(
                    src,
                    {"fps": 30, "frames": 60, "mode": "fixed"},
                    0,
                    2,
                    target="waist",
                )
            self.assertEqual(predict.call_count, 60)
            self.assertEqual(data["pose_calls"], 60)
            camera.assert_not_called()
            flow.assert_not_called()
            self.assertEqual(data["pose_detections"], 59)
            rows = data["samples"]
            self.assertEqual([r["frame_index"] for r in rows], list(range(60)))
            self.assertIsNone(rows[16]["point"])
            self.assertEqual(rows[16]["pose_rejection"], "hip score")
            self.assertEqual(rows[16]["left_hip_score"], 0.22)
            self.assertIsNone(rows[16]["raw_speed_px_s"])
            self.assertEqual(rows[16]["speed_source"], "linear")
            self.assertAlmostEqual(rows[16]["speed_px_s"], 60, delta=0.1)
            self.assertEqual(rows[17]["speed_gap"], "previous pose rejected")
            self.assertEqual(rows[-1]["point_source"], "pose")

    def test_bounded_interval(self):
        with TemporaryDirectory() as folder:
            src = Path(folder) / "move.avi"
            fixture(src, True)
            with patch.object(
                HipTracker, "predict", side_effect=[self.pose(k) for k in range(15, 46)]
            ) as predict:
                data = scan(
                    src,
                    {"fps": 60, "frames": 60, "mode": "fixed"},
                    0.25,
                    0.75,
                    target="waist",
                )
            # SwimAI includes both endpoints when a sample falls exactly on them.
            self.assertEqual(predict.call_count, 31)
            self.assertEqual(data["samples"][0]["frame_index"], 15)
            self.assertEqual(data["samples"][-1]["frame_index"], 45)

    def test_worker_fallback_retries_same_frame(self):
        subject = HipTracker()
        with (
            patch("vision.waist.model_path", return_value="swim.onnx"),
            patch("vision.waist.gpu_python", return_value="python"),
            patch("vision.waist.GPUWorker") as worker,
            patch("vision.waist.session") as session,
            patch("vision.waist.detect", return_value=self.pose(1)) as detect,
        ):
            session.return_value.get_providers.return_value = ["CPUExecutionProvider"]
            worker.return_value.pose.side_effect = [self.pose(0), BrokenPipeError()]
            img = np.zeros((300, 640, 3), np.uint8)
            self.assertEqual(subject.update(img)[0], 115)
            with self.assertLogs("vision.waist", level="WARNING"):
                self.assertEqual(subject.update(img)[0], 117)
            self.assertEqual(subject.calls, 2)
            worker.return_value.close.assert_called_once()
            detect.assert_called_once()
            self.assertEqual(subject.provider, "CUDA then CPU")

    def test_commands(self):
        self.assertEqual(
            target_request("can you analyze but track the speed of waist", "contrast"),
            "waist",
        )
        self.assertEqual(
            target_request("track my hips from 1 to 3", "contrast"), "waist"
        )
        self.assertEqual(target_request("Track contrast", "waist"), "contrast")
        self.assertIsNone(target_request("what was my hip speed at 1 second?", "waist"))
        self.assertIsNone(target_request("don't track hips", "contrast"))

    def test_panning_with_pose(self):
        with TemporaryDirectory() as folder:
            src = Path(folder) / "move.avi"
            fixture(src, True)
            with patch.object(
                HipTracker, "predict", side_effect=[self.pose(k) for k in range(60)]
            ):
                data = scan(
                    src,
                    {"fps": 15, "frames": 60, "mode": "unknown"},
                    0,
                    4,
                    target="waist",
                )
            self.assertEqual(data["settings"]["camera"], "moving")
            self.assertEqual(data["pose_calls"], 60)
            self.assertEqual({"pose"}, {r["point_source"] for r in data["samples"]})
            valid = [
                s["speed_px_s"] for s in data["samples"] if s["speed_px_s"] is not None
            ]
            self.assertGreater(len(valid), 52)
            self.assertAlmostEqual(np.mean(valid), 60, delta=1)

    def test_failed_pose_does_not_relabel_head(self):
        case = test_conversations.ConversationTests()
        case.setUp()
        self.addCleanup(case.doCleanups)
        with TestClient(create_app(case.root)) as client:
            url = case.upload(client)
            client.post(url + "/open")
            original = case.wait(client, url)[0]
            with patch.object(HipTracker, "predict", return_value=np.zeros((4, 3))):
                client.post(url + "/message", json={"question": "Track waist"})
                last = case.wait(client, url)[-1]
                self.assertEqual(last["kind"], "notice")
                self.assertIn("lost the hips", last["text"])
            self.assertEqual(
                client.get(url + "/runs/" + original["run"]).status_code, 200
            )
            with patch(
                "backend.conversations.scan", side_effect=ValueError("test")
            ) as fn:
                client.post(
                    url + "/message", json={"question": "Analyze from 1 to 3 seconds"}
                )
                case.wait(client, url)
                self.assertEqual(fn.call_args.args[-1], "waist")
                client.post(url + "/message", json={"question": "Track contrast"})
                case.wait(client, url)
                self.assertEqual(fn.call_args.args[-1], "contrast")
''',
}
PATCH['vision/automatic.py'] = {
    'old': ('829292601ccfc8cc3e4ce5d2f0f527c04ba9a96c7f2a8a7344366fba48d1b02f',),
    'new': '617f5c26a1334def32b1b79aa058fc01a8871d0d37e98891e5c104d5c6f5ddbe',
    'source': r'''"""Automatic image motion for a short, single-swimmer shot. Optional per-frame ViTPose waist mode."""

from pathlib import Path

import cv2
import numpy as np

from .speed_gaps import fill_waist_speeds
from .strokelab.motion import from_steps


def subject(gray, last):
    """Look for a compact patch of contrast, favouring continuity near the last match."""
    h, w = gray.shape
    r = max(5, round(0.036 * max(h, w)))
    field = cv2.blur(gray, (5, 5)).astype(np.float32)
    # Horizontal and vertical markings should not win over a compact feature.
    wide = cv2.blur(field, (4 * r + 1, 4 * r + 1))
    dark = np.maximum(0, wide - field - 12)
    # Flat regions beside a straight edge can look dark when averaged.
    # Reject them and allow local texture on a lighter suit or cap.
    contrast = cv2.absdiff(gray, cv2.blur(gray, (7, 7))).astype(np.float32)
    texture = cv2.blur(contrast, (9, 9))
    dark *= np.minimum(1, texture / 5)
    dark += np.minimum(36, texture) * 0.6
    dark[gray < 10] = 0
    dark[np.mean(dark > 17, axis=1) > 0.32] = 0
    dark[np.mean(texture > 14, axis=1) > 0.6] = 0
    dark[:, np.mean(dark > 17, axis=0) > 0.42] = 0
    score = cv2.blur(dark, (r + 1, r + 1))
    if last is None:
        yy, xx = np.ogrid[:h, :w]
        score *= np.exp(-4 * ((xx / w - 0.5) ** 2 + (yy / h - 0.5) ** 2))
        score[: int(0.1 * h)] = 0
        score[int(0.85 * h) :] = 0
    else:
        xx, yy = np.meshgrid(
            np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32), sparse=True
        )
        score *= np.maximum(
            0, 1 - ((xx - last[0]) ** 2 + (yy - last[1]) ** 2) / (2.4 * r) ** 2
        )
    _, peak, _, (x, y) = cv2.minMaxLoc(score)
    if peak < 4.5:
        return None
    a, b = max(0, x - r), max(0, y - r)
    patch = dark[b : y + r + 1, a : x + r + 1]
    m = cv2.moments(patch)
    if not m["m00"]:
        return None
    return np.array([a + m["m10"] / m["m00"], b + m["m01"] / m["m00"]])


def background(gray):
    """Prefer a textured horizontal lane divider. Otherwise sample the outer scene."""
    h, w = gray.shape
    gradients = cv2.convertScaleAbs(cv2.Sobel(gray, cv2.CV_16S, 1, 0, ksize=3))
    scores = (gradients > 75).mean(axis=1)
    scores = np.convolve(scores, np.ones(5) / 5, mode="same")
    scores[: max(4, int(0.06 * h))] = 0
    scores[int(0.4 * h) :] = 0
    y = int(np.argmax(scores))
    mask = np.zeros_like(gray)
    if scores[y] > 0.32:
        d = max(10, h // 22)
        mask[max(0, y - d) : y + d, :] = 255
    else:
        mask[: h // 4, :] = 255
        mask[3 * h // 4 :, :] = 255
        mask[:, : w // 10] = 255
        mask[:, 9 * w // 10 :] = 255
    return mask


def camera_step(prev, gray, mask):
    p = cv2.goodFeaturesToTrack(prev, 100, 0.012, 6, mask=mask)
    if p is None or len(p) < 8:
        return [np.nan, np.nan]
    p = p[:, 0]
    q, ok, e = cv2.calcOpticalFlowPyrLK(
        prev, gray, p, None, winSize=(21, 21), maxLevel=3
    )
    good = (ok.ravel() > 0) & (e.ravel() < 24)
    delta = (q - p)[good]
    if len(delta) < 7:
        return [np.nan, np.nan]
    agree = np.linalg.norm(delta[:, None] - delta[None, :], axis=2) < 2.7
    keep = agree[np.argmax(agree.sum(axis=1))]
    if keep.sum() < max(6, 0.50 * len(delta)):
        return [np.nan, np.nan]
    span = np.ptp(p[good][keep], axis=0)
    if max(span / gray.shape[::-1]) < 0.25:
        return [np.nan, np.nan]
    return np.median(delta[keep], axis=0)


def interpolate_hip_jumps(points, times, threshold):
    """Replace short out-and-back spikes. Never use a repaired point as an anchor."""
    corrected = points.copy()
    replaced = np.zeros(len(points), dtype=bool)
    good = np.isfinite(points).all(axis=1)
    jumps = np.linalg.norm(np.diff(points, axis=0), axis=1) > threshold
    skip_until = 0
    for left in np.flatnonzero(jumps):
        if left < skip_until:
            continue
        # Require a jump away and a jump back to a nearby, valid detection.
        # The first returning frame is the right endpoint, not part of the spike.
        for right in range(left + 2, min(left + 5, len(points))):
            if not good[right]:
                break
            if np.linalg.norm(points[right] - points[left]) > 0.75 * threshold:
                continue
            if not jumps[right - 1]:
                break
            inside = slice(left + 1, right)
            fraction = (times[inside] - times[left]) / (times[right] - times[left])
            line = points[left] + fraction[:, None] * (points[right] - points[left])
            if np.any(np.linalg.norm(points[inside] - line, axis=1) < 0.75 * threshold):
                break
            corrected[inside] = line
            replaced[inside] = True
            skip_until = right
            break
    return corrected, replaced


def scan(path: Path, clip, start, end, progress=lambda _: None, target="contrast"):
    if clip["mode"] == "flume":
        raise ValueError(
            "This clip is tagged as an infinite pool. Video alone cannot tell me the current speed. I can still answer questions about the recording."
        )
    if target not in ("contrast", "waist"):
        raise ValueError("Unknown motion target.")
    waist = None
    if target == "waist":
        from .waist import HipTracker

        waist = HipTracker()
    rate = clip["fps"]
    first = int(np.ceil(start * rate - 1e-6))
    stop = min(int(clip["frames"]), int(np.ceil(end * rate + 1e-6)))
    step = 1 if waist else max(1, round(rate / 15), int(np.ceil((stop - first) / 3600)))
    cap = cv2.VideoCapture(str(path))
    prev = mask = last = None
    misses = 0
    ts = []
    points = []
    offsets = []
    try:
        if not cap.isOpened() or (
            first and not cap.set(cv2.CAP_PROP_POS_FRAMES, first)
        ):
            raise ValueError("Could not open this part of the video.")
        for index in range(first, stop):
            if not cap.grab():
                break
            if (index - first) % step:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                break
            scale = min(1, 720 / max(frame.shape[:2]))
            small = cv2.resize(
                frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
            )
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            h, w = gray.shape
            if min(w, h) < 48:
                raise ValueError("This frame is too small to track.")
            if prev is not None and gray.shape != prev.shape:
                raise ValueError("The video changes resolution during the shot.")
            if mask is None or len(ts) % 45 == 0:
                mask = background(gray)
            offsets.append(
                [0.0, 0.0]
                if prev is None or clip["mode"] == "fixed"
                else camera_step(prev, gray, mask)
            )
            if waist:
                p = waist.update(small)
            else:
                p = subject(gray, last)
            if p is not None:
                last = p
                misses = 0
            else:
                misses += 1
                if misses >= 4:
                    last = None
            points.append(p if p is not None else [np.nan, np.nan])
            ts.append(index / rate)
            prev = gray
            if len(ts) % 5 == 1:
                progress(int(95 * (index - first) / max(1, stop - first)))
    finally:
        cap.release()
        if waist:
            waist.close()
    if len(ts) < 6:
        raise ValueError("I need at least six readable frames in this interval.")
    times = np.array(ts)
    points = np.array(points)
    jump_limit = max(w, h) * 0.091
    if waist:
        raw_points = points
        points, repaired = interpolate_hip_jumps(raw_points, times, jump_limit)
        for k in np.flatnonzero(repaired):
            waist.samples[k].update(
                point_source="interpolated",
                pose_rejection="position jump (interpolated)",
                raw_point=(raw_points[k] / [w, h]).round(5).tolist(),
            )
    body = np.vstack([[0.0, 0.0], np.diff(points, axis=0)])
    body[np.linalg.norm(body, axis=1) > jump_limit] = np.nan
    if waist and (waist.detections < 2 or np.isfinite(body[1:, 0]).mean() < 0.35):
        raise ValueError(
            "ViTPose lost the hips too often. Try a shorter side view with one swimmer and the waist visible."
        )
    if np.isfinite(body[1:, 0]).mean() < 0.35:
        raise ValueError(
            "I lost the swimmer too often to estimate speed. I can try a shorter interval in this chat."
        )
    camera = np.array(offsets)
    known = np.isfinite(camera[:, 0])
    observed = known[1:].mean()
    mode = "screen"
    if clip["mode"] == "fixed":
        mode = "fixed"
    elif observed >= 0.45:
        # The original threshold assumed about 15 samples per second.
        cutoff = 0.85 * 15 * step / rate if waist else 0.85
        if np.median(np.linalg.norm(camera[known], axis=1)) > cutoff:
            mode = "moving"
        elif clip["mode"] != "moving":
            mode = "fixed"
    if mode != "moving":
        camera[:] = 0
    data = from_steps(
        times, body, np.isfinite(body[:, 0]).astype(int), camera, known.astype(int), 0.6
    )
    good = int(np.isfinite(data["speed_px_s"]).sum())
    if good < max(3, len(ts) * 0.12):
        raise ValueError(
            "I couldn't establish sustained travel. A stationary swimmer, a camera following the swimmer or a change of view can cause this. I can try a shorter interval."
        )
    rows = []
    for i, t in enumerate(times):

        def num(field, i=i):
            v = data[field][i]
            return round(float(v), 4) if np.isfinite(v) else None

        rows.append(
            {
                "seconds": round(t, 5),
                "speed_px_s": num("speed_px_s"),
                "relative_percent": num("relative_percent")
                if good == len(ts)
                else None,
                "point": (points[i] / [w, h]).round(5).tolist()
                if np.isfinite(points[i]).all()
                else None,
            }
        )
        if waist:
            rows[-1].update(waist.samples[i], frame_index=first + i)
            if not np.isfinite(data["speed_px_s"][i]):
                if not np.isfinite(points[i]).all():
                    reason = "pose rejected"
                elif i > 0 and not np.isfinite(points[i - 1]).all():
                    reason = "previous pose rejected"
                elif not np.isfinite(body[i]).all():
                    reason = "position jump"
                elif mode == "moving" and not known[i]:
                    reason = "camera motion"
                else:
                    reason = "insufficient contiguous samples"
                rows[-1]["speed_gap"] = reason
    run = dict(
        settings={"start": start, "end": end, "camera": mode, "target": target},
        width=w,
        height=h,
        method="ViTPose-L hip midpoint on every frame with short jump interpolation"
        if waist
        else "automatic contrast tracking",
        **(
            {
                "pose_detections": waist.detections - int(repaired.sum()),
                "interpolated_frames": int(repaired.sum()),
                "pose_calls": waist.calls,
                "pose_device": waist.provider,
            }
            if waist
            else {}
        ),
        usable=good,
        samples=rows,
    )
    return fill_waist_speeds(run) if waist else run
''',
}
PATCH['vision/speed_gaps.py'] = {
    'old': (None,),
    'new': '3e92b6d0ed16a15bcb6a1938b0bde8d337528ead0a7abe625775dab6a18300ca',
    'source': r'''"""Linear interpolation of short, bounded gaps in forward waist speed."""

from bisect import bisect_left
from math import isfinite
from statistics import median

NEAR_ERROR_S = 0.15
MAX_GAP_S = 0.20
LOW_FRACTION = 0.10


def fill_waist_speeds(run):
    """Process a fresh or freshly loaded waist run, without changing any hip coordinates."""
    if run["settings"].get("target") != "waist" or "speed_cleanup" in run:
        return run
    rows = run["samples"]
    times = [r["seconds"] for r in rows]
    raw = [r["speed_px_s"] for r in rows]
    finite = [v for v in raw if v is not None and isfinite(v)]
    if not finite:
        raise ValueError("No waist speed samples are available to interpolate.")
    limit = LOW_FRACTION * median(finite)
    # Freeze the original errors so a flagged low cannot invalidate its neighbours.
    errors = [
        t
        for t, v, row in zip(times, raw, rows, strict=True)
        if v is None
        or not isfinite(v)
        or v < 0
        or row.get("pose_rejection")
        or row.get("speed_gap")
        or row.get("point_source") == "interpolated"
    ]
    anchors = []
    for i, (t, v, row) in enumerate(zip(times, raw, rows, strict=True)):
        row["raw_speed_px_s"] = v if v is not None and isfinite(v) else None
        reason = None
        if row["raw_speed_px_s"] is None:
            reason = row.get("speed_gap") or "missing speed"
        elif v < 0:
            reason = "negative speed"
        elif v < limit:
            j = bisect_left(errors, t - NEAR_ERROR_S - 1e-8)
            if j < len(errors) and errors[j] <= t + NEAR_ERROR_S + 1e-8:
                reason = "low speed near tracking error"
        if reason:
            row.update(speed_px_s=None, speed_source="missing", speed_gap=reason)
        else:
            row["speed_source"] = "tracked"
            anchors.append(i)

    if len(anchors) < 2:
        raise ValueError(
            "Too few reliable forward speeds to interpolate. Try another interval."
        )
    filled = 0
    for left, right in zip(anchors, anchors[1:]):
        if right == left + 1:
            continue
        span = times[right] - times[left]
        # Width of the missing samples, excluding half a sample at each anchor.
        gap = span - 0.5 * (
            times[left + 1] - times[left] + times[right] - times[right - 1]
        )
        if span <= 0 or gap >= MAX_GAP_S - 1e-8:
            continue
        for i in range(left + 1, right):
            fraction = (times[i] - times[left]) / span
            value = raw[left] + fraction * (raw[right] - raw[left])
            rows[i].update(speed_px_s=round(value, 4), speed_source="linear")
            filled += 1

    run["usable"] = len(anchors) + filled
    run["speed_cleanup"] = {
        "method": "linear",
        "tracked": len(anchors),
        "filled": filled,
        "unfilled": len(rows) - run["usable"],
        "low_cutoff_px_s": round(limit, 5),
        "near_error_s": NEAR_ERROR_S,
        "max_gap_s": MAX_GAP_S,
    }
    if len(anchors) != len(rows):
        # The previous relative percentages used the uncorrected trajectory.
        avg = (
            sum(r["speed_px_s"] for r in rows) / len(rows)
            if run["usable"] == len(rows)
            else None
        )
        for row in rows:
            row["relative_percent"] = (
                round(row["speed_px_s"] * 100 / avg, 4) if avg else None
            )
    return run
''',
}
PATCH['frontend/dist/assets/index-BStm3-lU.js'] = {
    'old': (None,),
    'new': '5f1c758fff34c0fe576f62dd1b5768fbbc5c43adb5aa9c2190d9510ac3648d1f',
    'asset': '''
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
''',
}
PATCH['frontend/dist/index.html'] = {
    'old': ('d59a30ebe07ca017ece289adba8e28ee74f26a1097aad95e9f94557b772d4122',),
    'new': 'f223b225d15f49cd57f060853eb6f76ca00e22fece88ec6c4f1fe7874738faba',
    'source': r'''<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width,initial-scale=1" />
    <title>SwimAI • Video library</title>
    <script type="module" crossorigin src="/assets/index-BStm3-lU.js"></script>
    <link rel="stylesheet" crossorigin href="/assets/index-hu65rL3c.css">
  </head>
  <body style="margin: 0">
    <div id="root"></div>
  </body>
</html>
''',
}

if __name__ == "__main__":
    try:
        update()
    except (OSError, ValueError) as exc:
        sys.exit("Update stopped. " + str(exc))
