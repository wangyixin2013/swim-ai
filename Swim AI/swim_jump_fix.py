r"""SwimAI 0.7 | Every-frame ViTPose and hip jump repair for video chat 0.4 to 0.6

Stop the SwimAI server. Place this file beside start.bat and run
    python swim_jump_fix.py
    .\start.bat
Open a saved single-swimmer clip, wait for the first analysis, then choose
Track waist or type "Track waist" to start a fresh run.
Try "Track my hips from 1 to 4 seconds" or "Track contrast".
Use Ctrl+F5 after installation if the old page is cached.

CPU ONNX Runtime is installed only in .venv when needed. An existing GPU
runtime can be reused separately. No PyTorch installation. Existing SwimXYZ weights are verified and
reused. When absent, the updater downloads 617 MB once into models/swim.onnx.
Use --files-only for offline source installation without model or package setup.
Local source edits block replacement. The .waist-backup-* folder stores the
originals. The source files are readable below, followed by a compiled JS asset.
"""
from pathlib import Path
from base64 import b64decode
from hashlib import sha256
from tempfile import TemporaryDirectory, mkdtemp
import shutil
import sys
import zlib


import os
import subprocess
from urllib.request import Request, urlopen

MODEL_URL = "https://huggingface.co/Nobut1/nobut-swimmer-pose/resolve/main/vitpose-l-swimxyz-fp16.onnx"
MODEL_HASH = "d0439a65a0d994381795b4a356793c35432d1d3afb1eb825487531f76bc470ab"


def verify_model(path):
    h=sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024**2), b""):
            h.update(chunk)
    if h.hexdigest()!=MODEL_HASH:
        raise ValueError("Unexpected weights at " + str(path) + ". Set SWIMAI_VITPOSE to the SwimXYZ ViTPose-L ONNX file.")
    print("Verified ViTPose-L:", path)


def prepare(root):
    override=os.getenv("SWIMAI_VITPOSE")
    target=root/"models"/"swim.onnx"
    paths=[Path(override)] if override else [target,root.parent/"vit_test"/"swim.onnx",root/"vit_test"/"swim.onnx",root/"swim.onnx"]
    python=root/".venv"/("Scripts/python.exe" if os.name=="nt" else "bin/python")
    if not python.is_file() or not (root/".venv"/"pyvenv.cfg").is_file():
        raise ValueError("Start SwimAI once with start.bat to create the app environment, stop it and rerun the update.")
    for path in paths:
        if path.is_file():
            verify_model(path)
            break
    else:
        if override:
            raise ValueError("SWIMAI_VITPOSE does not point to a file.")
        print("No existing model found. Downloading ViTPose-L (617 MB) to the project's models folder...",flush=True)
        target.parent.mkdir(exist_ok=True)
        if target.parent.resolve()!=target.parent or target.is_symlink():
            raise ValueError("Unexpected model destination.")
        with TemporaryDirectory(dir=target.parent) as tmp:
            part=Path(tmp)/"swim.onnx"
            with urlopen(Request(MODEL_URL,headers={"User-Agent":"SwimAI/0.5"}),timeout=120) as src, part.open("xb") as dst:
                size=0
                while block:=src.read(1024**2):
                    dst.write(block)
                    size+=len(block)
                    if size%(50*1024**2)==0:
                        print(size//1024**2,"MiB downloaded",flush=True)
            verify_model(part)
            if target.exists():
                raise ValueError("A model appeared during setup. Run the updater again.")
            part.replace(target)
    check=[str(python),"-I","-c","import onnxruntime as ort; print('ONNX Runtime',ort.__version__)"]
    if subprocess.run(check,stderr=subprocess.DEVNULL).returncode:
        print("Installing ONNX Runtime in the SwimAI environment only...",flush=True)
        subprocess.run([str(python),"-I","-m","pip","install","--require-virtualenv","onnxruntime>=1.20,<2"],check=True)
        subprocess.run(check,check=True)



def find_gpu(root):
    # Check the installer interpreter without installing packages into it.
    choice=root / ".venv" / "swimai-gpu-python.txt"
    if choice.exists() or choice.is_symlink():
        return
    test="import cv2, numpy, onnxruntime as ort; assert 'CUDAExecutionProvider' in ort.get_available_providers()"
    try:
        result=subprocess.run([sys.executable,"-I","-c",test],capture_output=True,timeout=15)
        if result.returncode==0:
            with choice.open("x",encoding="utf-8") as f:
                f.write(str(Path(sys.executable).absolute()))
            print("Found ONNX Runtime with CUDA in",sys.executable)
        else:
            print("SwimAI will check the existing vit_test GPU environment and otherwise use its own ONNX runtime.")
    except (OSError,subprocess.TimeoutExpired):
        print("Skipping optional GPU environment detection.")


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

    if sys.argv[1:] == []:
        prepare(root)
        find_gpu(root)
    elif sys.argv[1:] != ["--files-only"]:
        raise ValueError("Usage: python swim_jump_fix.py [--files-only]")
    if not changes:
        print("Per-frame ViTPose and jump repair are already installed. Run .\\start.bat")
        return
    with TemporaryDirectory(prefix=".waist-stage-", dir=root) as tmp:
        stage = Path(tmp)
        backup = Path(mkdtemp(prefix=".waist-backup-", dir=root))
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
    print("Per-frame ViTPose and jump repair installed. Run .\\start.bat and open a saved clip.")


PATCH = {}
PATCH['README.md'] = {
    'old': ('8c4055ab7df78e99553274c70609a98847ed06f263b7088e682f193ec9a60eb6', '64778d082ce62511db71efb5f926c1166c4cb4aec1725ee71dd689bfcbc153d9', 'f85358aded80cf9397d2aca5d19d083dbc50fdfa8f38b59097fcf788621f4b5c'),
    'new': '8b9f14f682bb3b6fe255e7bc48a9089b5cb507b3afd17ca1ffc0c0997f85f49b',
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
''',
}
PATCH['agent/tools.py'] = {
    'old': ('fdee9ad0250c0c806b3594fa92a2694584b9f20a42c192b292ad2b446d2195a5', '38973d3a819782c5530807be23f3ffbd0f67a75efbc58c5ad0a17ee92e4fdd91'),
    'new': '38973d3a819782c5530807be23f3ffbd0f67a75efbc58c5ad0a17ee92e4fdd91',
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
            "Coverage does not measure accuracy. Check the tracking dots for drift."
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
            "Signed motion in the image only. Physical swimming speed and force are unknown."
        )

    return [clip_info, tracking_quality, speed_summary]
''',
}
PATCH['backend/conversations.py'] = {
    'old': ('680371c360d2297a0ef22af77af76bfd0963078d84c3bf3c685b7e6399b547ae', 'c6f19411878e92cb96ee77306a52c1eaa29979654c7b9848e7261c626fe62b49', '22332113f7324c32b74aa4fb6b1d932356e7e78861fcbae0b76af59d84314abf'),
    'new': '56cd82502fb2042b3ad855b7acd0233bb4efcfcfde67f8c65bfe8eb73a3cde2e',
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
    'old': ('f5114440600bfe674146c1117c4a5f9776aafb6bf9c8d1c910f3d91a4c9dad87', '60a992c39ef3d1b62d43415279052d5ad57eaffecf5f550e9100f8eec617a00a', 'ee28d4c0a38d4b4b0d75b4b4117dc34f3622dcf584df0e82636c7da14b6c3696'),
    'new': 'ee28d4c0a38d4b4b0d75b4b4117dc34f3622dcf584df0e82636c7da14b6c3696',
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
    const header =
      "seconds,speed_px_s,relative_percent" +
      (extra
        ? ",frame_index,hip_x_fraction,hip_y_fraction,left_hip_score,right_hip_score,left_shoulder_score,right_shoulder_score,pose_rejection,speed_gap"
        : "");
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
            : current.speed_px_s.toFixed(1) + " px/s"}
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
PATCH['frontend/src/Thread.tsx'] = {
    'old': ('ceea3adbb06a0be069754074074367bf122fabc78163f071c5874eff3f8f79dc', '21a26cc71ff95328889e840ceae840c6d66a9d31aa0e3353a5d653b52733cd9d'),
    'new': '21a26cc71ff95328889e840ceae840c6d66a9d31aa0e3353a5d653b52733cd9d',
    'source': r'''import { useEffect, useState, useRef } from "react";
import {
  ArrowLeft,
  ArrowUp,
  RefreshCw,
  Waves,
  LoaderCircle,
  ChevronDown,
} from "lucide-react";
import { api } from "./api";
import type { Clip } from "./main";
import { Replay } from "./Replay";
type Message = {
  role: "user" | "assistant";
  kind?: string;
  text: string;
  run?: string;
  target?: string;
  source?: string;
  evidence?: { name: string; result: string }[];
};
type State = {
  job: null | { state: string; progress: number; target?: string };
  replying: boolean;
  messages: Message[];
};

export function Thread({ clip }: { clip: Clip }) {
  const path = "videos/" + clip.id;
  const [state, setState] = useState<State | null>(null),
    [question, setQuestion] = useState(""),
    [error, setError] = useState(""),
    [pending, setPending] = useState(""),
    [retry, setRetry] = useState(0);

  const job = state?.job;
  const busy = !!job || !!pending || !!state?.replying || !state;
  const messages = state?.messages || [];
  const latest = messages.map((m) => !!m.run).lastIndexOf(true);
  const hipMode =
    [...messages]
      .reverse()
      .find((m) => m.kind === "analysis" || m.kind === "notice")?.target ===
    "waist";
  const showEnd = useRef(false);
  useEffect(() => {
    let active = true;
    async function open() {
      try {
        const res = await api<State>(path + "/open", { method: "POST" });
        if (active) {
          setState(res);
          if (res.messages.length > 1) showEnd.current = true;
        }
      } catch (e) {
        if (active) setError((e as Error).message);
      }
    }
    open();
    return () => {
      active = false;
    };
  }, [path, retry]);
  useEffect(() => {
    if (!job && !state?.replying) return;
    let active = true;
    const id = window.setTimeout(async () => {
      try {
        const res = await api<State>(path + "/thread");
        if (active) setState(res);
      } catch (e) {
        if (active)
          setError("Connection interrupted. Reconnect to see the result.");
      }
    }, 650);
    return () => {
      active = false;
      window.clearTimeout(id);
    };
  }, [state, retry]);
  useEffect(() => {
    if (showEnd.current || messages.length > 1 || pending)
      window.scrollTo(0, document.documentElement.scrollHeight);
  }, [messages.length, pending, !!job]);
  async function send(text: string, again = false) {
    if (busy || (!again && !text.trim())) return;
    setError("");
    setPending(again ? "rerun" : text.trim());
    setQuestion("");
    try {
      const res = await api<State>(
        path + (again ? "/open?again=true" : "/message"),
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: again ? undefined : JSON.stringify({ question: text.trim() }),
        },
      );
      setState(res);
    } catch (e) {
      setError((e as Error).message);
      if (!again) setQuestion(text);
    } finally {
      setPending("");
    }
  }
  return (
    <div className="thread">
      <header>
        <nav>
          <a className="back" href="#">
            <ArrowLeft size={18} />
            Library
          </a>
          <div className="clipTitle">
            {clip.name}
            <small>
              {clip.duration.toFixed(2)} s · {clip.fps.toFixed(2)} fps
            </small>
          </div>
          <button
            className="again"
            disabled={busy}
            onClick={() => send("", true)}
          >
            <RefreshCw size={15} />
            Analyze again
          </button>
        </nav>
      </header>
      <main className="transcript">
        {messages.map((m, i) =>
          m.role === "user" ? (
            <div className="bubble" key={i}>
              {m.text}
            </div>
          ) : (
            <div className="assistant" key={i}>
              <div className="assistantLabel">
                <span>
                  <Waves size={17} />
                </span>
                SwimAI{" "}
                <small>
                  {m.run
                    ? m.target === "waist"
                      ? "Waist · ViTPose"
                      : "Motion · Contrast"
                    : m.source === "tools"
                      ? "Tool output"
                      : m.source === "measurements"
                        ? "Tracking data"
                        : m.source || ""}
                </small>
              </div>
              {m.run &&
                (i === latest ? (
                  <Replay run={m.run} clip={clip} />
                ) : (
                  <details>
                    <summary>
                      Previous analysis <ChevronDown size={14} />
                    </summary>
                    <Previous run={m.run} clip={clip} />
                  </details>
                ))}
              {m.kind === "notice" && (
                <video
                  className="raw"
                  controls
                  playsInline
                  preload="metadata"
                  poster={"/api/" + path + "/preview"}
                  src={"/api/" + path + "/media"}
                />
              )}
              <p>{m.text}</p>
              {!!m.evidence?.length && (
                <details open={m.source === "tools"}>
                  <summary>Tools used · {m.evidence.length}</summary>
                  {m.evidence.map((e, j) => (
                    <div className="fact" key={j}>
                      <b>{e.name}</b> {e.result}
                    </div>
                  ))}
                </details>
              )}
            </div>
          ),
        )}
        {pending && pending !== "rerun" && (
          <div className="bubble">{pending}</div>
        )}
        {busy && !error && (
          <div role="status" className="working">
            <LoaderCircle className="spin" size={18} />
            {job
              ? job.state === "queued"
                ? "Queued for analysis…"
                : (job.target === "waist"
                    ? "Tracking hips with ViTPose · "
                    : "Tracking motion · ") +
                  job.progress +
                  "%"
              : pending === "rerun"
                ? "Starting analysis…"
                : !state
                  ? "Opening chat…"
                  : "Working on your question…"}
          </div>
        )}
        {error && (
          <p role="alert">
            {error}{" "}
            {(!state || job || state.replying) && (
              <button
                onClick={() => {
                  setError("");
                  setRetry((v) => v + 1);
                }}
              >
                Reconnect
              </button>
            )}
          </p>
        )}
      </main>
      <div className="dock">
        <div className="composer">
          {!busy && messages.length > 0 && clip.mode !== "flume" && (
            <div className="ideas">
              <button
                onClick={() => send(hipMode ? "Track contrast" : "Track waist")}
              >
                {hipMode ? "Track contrast" : "Track waist"}
              </button>
              {[
                "When was I slowest?",
                "How reliable is the tracking?",
                "Analyze the first " +
                  Math.min(3, Math.floor(clip.duration) || clip.duration) +
                  " seconds",
              ].map((q) => (
                <button key={q} onClick={() => send(q)}>
                  {q}
                </button>
              ))}
            </div>
          )}
          <form
            onSubmit={(e) => {
              e.preventDefault();
              send(question);
            }}
          >
            <input
              aria-label="Message SwimAI"
              maxLength={600}
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              placeholder="Ask about this video or try “Analyze 2 to 5 seconds”"
            />
            <button aria-label="Send" disabled={busy || !question.trim()}>
              <ArrowUp size={20} />
            </button>
          </form>
          <small>
            Chat saved with this clip · Estimates are in image pixels per second
          </small>
        </div>
      </div>
    </div>
  );
}
function Previous(props: { run: string; clip: Clip }) {
  const ref = useRef<HTMLDivElement>(null);
  const [visible, setVisible] = useState(false);
  useEffect(() => {
    const d = ref.current!.closest("details")!;
    const update = () => setVisible(d.open);
    d.addEventListener("toggle", update);
    return () => d.removeEventListener("toggle", update);
  }, []);
  return <div ref={ref}>{visible && <Replay {...props} />}</div>;
}
''',
}
PATCH['tests/test_waist.py'] = {
    'old': (None, 'c9a0469ca7e21051edf135d34bfc4d6cbb0e51dd011869c58fd9592127fe0275', '4d5bc22d6c0184b7c216b43d0f82838fac043558fa3aa103d4460b64491fe19b'),
    'new': '257b13c45b826dfccd40d6d1dc39dd5c30dd28466ab3cf0aae13d9bb06e42d2b',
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
                data = scan(src, {"fps": 30, "frames": 60, "mode": "fixed"}, 0, 2, target="waist")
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
            original[3:3+count] += [150, -50]
            corrected, mask = interpolate_hip_jumps(original, times, 65.52)
            np.testing.assert_allclose(corrected, expected)
            self.assertEqual(mask.sum(), count)
        for x in ([0, 3, 102, 105, 108], [0, 3, 102, np.nan, 8], [0, 120, 120, 120, 120, 0]):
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
            self.assertIsNone(rows[16]["speed_px_s"])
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
    'old': ('2080ea71a2ea92f5afc92b77e8d0a0af0ce08cae20e26eed0d89fda699cdd400', '51da6073778d2f4a2dbb7391e34d9eeed0f3b23a6e933f71520a6a0cfe5cdb74', 'ab715e170fc273754e217f2951a322b94b82b9f1a890fc2458dd0d01514d3443'),
    'new': '829292601ccfc8cc3e4ce5d2f0f527c04ba9a96c7f2a8a7344366fba48d1b02f',
    'source': r'''"""Automatic image motion for a short, single-swimmer shot. Optional per-frame ViTPose waist mode."""

from pathlib import Path

import cv2
import numpy as np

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
    return dict(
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
''',
}
PATCH['vision/waist.py'] = {
    'old': (None, 'ad6ce9630d356dc950bb5b89b601834cc8fde8cd89db7c064f2235f488a68156', '370213ca8b4bdd9a83f449a5cc3bcb4f18b05edafa211eebdaa659b5e1916a87'),
    'new': '7ccf1b2e2f03f6823e529d82fc35c6b1c5c8a76402d00377b68d4eddaeb1f058',
    'source': r'''"""One swimmer per shot. One independent SwimXYZ ViTPose-L prediction per decoded frame."""

import json
import logging
import os
import subprocess
import sys
from contextlib import redirect_stdout, suppress
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DIGEST = "d0439a65a0d994381795b4a356793c35432d1d3afb1eb825487531f76bc470ab"


def model_path():
    override = os.getenv("SWIMAI_VITPOSE")
    candidates = (
        [Path(override)]
        if override
        else [
            ROOT / "models" / "swim.onnx",
            ROOT.parent / "vit_test" / "swim.onnx",
            ROOT / "vit_test" / "swim.onnx",
            ROOT / "swim.onnx",
        ]
    )
    for path in candidates:
        if path.is_file():
            return path
    raise ValueError(
        "Waist tracking needs swim.onnx. Run python swim_jump_fix.py in the app folder and restart SwimAI."
    )


@lru_cache(maxsize=1)
def session(path, require_cuda=False):
    if require_cuda:
        # Reuse CUDA libraries from an existing GPU environment, if installed.
        with suppress(ImportError, OSError):
            import torch  # noqa: F401
    try:
        import onnxruntime as ort
    except (ImportError, OSError) as exc:
        raise ValueError(
            "ONNX Runtime is missing. Run python swim_jump_fix.py and restart SwimAI."
        ) from exc
    providers = ["CPUExecutionProvider"]
    if (
        "CUDAExecutionProvider" in ort.get_available_providers()
        and os.getenv("SWIMAI_POSE_DEVICE", "auto").lower() != "cpu"
    ):
        if hasattr(ort, "preload_dlls"):
            with suppress(Exception):
                ort.preload_dlls()
        providers.insert(0, "CUDAExecutionProvider")
    if require_cuda and len(providers) == 1:
        raise ValueError("CUDA provider unavailable.")
    digest = sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024**2), b""):
            digest.update(block)
    if digest.hexdigest() != DIGEST:
        raise ValueError(
            "The selected swim.onnx does not match the SwimXYZ ViTPose-L model."
        )
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    try:
        net = ort.InferenceSession(str(path), sess_options=opts, providers=providers)
        if require_cuda and "CUDAExecutionProvider" not in net.get_providers():
            raise ValueError("CUDA provider failed to start.")
        return net
    except Exception as exc:
        raise ValueError(
            "ViTPose failed to load. Check available memory and the ONNX Runtime installation."
        ) from exc


def detect(image, net):
    h, w = image.shape[:2]
    scale = min(192 / w, 256 / h)
    offset = np.array([96 - w * scale / 2, 128 - h * scale / 2])
    mat = np.float32([[scale, 0, offset[0]], [0, scale, offset[1]]])
    crop = cv2.warpAffine(image, mat, (192, 256))
    rgb = crop[:, :, ::-1].astype(np.float32) / 255
    norm = (rgb - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    tensor = norm.transpose(2, 0, 1)[None].astype(np.float32)
    heat = net.run(None, {net.get_inputs()[0].name: tensor})[0][0]
    pts = []
    for i in (11, 12, 5, 6):
        a = heat[i]
        y, x = np.unravel_index(a.argmax(), a.shape)
        xy = np.float64([x, y])
        if 0 < x < a.shape[1] - 1 and 0 < y < a.shape[0] - 1:
            xy += 0.25 * np.sign([a[y, x + 1] - a[y, x - 1], a[y + 1, x] - a[y - 1, x]])
        pts.append([*((4 * xy - offset) / scale), a[y, x]])
    return np.array(pts)


def midpoint(pts, w, h):
    """Both hips and at least one shoulder must support a plausible torso."""
    hips = pts[:2, :2]
    shoulders = pts[2:][pts[2:, 2] >= 0.30, :2]
    if not np.isfinite(pts).all() or min(pts[:2, 2]) < 0.40 or not len(shoulders):
        return None
    if (hips < 0).any() or (hips >= [w, h]).any():
        return None
    center = hips.mean(axis=0)
    length = np.linalg.norm(shoulders.mean(axis=0) - center)
    if (
        not 0.035 * max(w, h) <= length <= 0.60 * max(w, h)
        or np.linalg.norm(hips[0] - hips[1]) > 1.2 * length
    ):
        return None
    return center, float(length)


def gpu_python():
    if os.getenv("SWIMAI_POSE_DEVICE", "auto").lower() == "cpu":
        return None
    override = os.getenv("SWIMAI_GPU_PYTHON")
    if override:
        return Path(override)
    choice = ROOT / ".venv" / "swimai-gpu-python.txt"
    if choice.is_file():
        exe = Path(choice.read_text(encoding="utf-8").strip())
        if exe.is_absolute() and exe.is_file():
            return exe
    # The earlier SwimAI three-model test created this environment on Windows.
    for base in (ROOT.parent, ROOT):
        exe = base / "vit_test" / ".gpuenv" / "Scripts" / "python.exe"
        if exe.is_file():
            return exe
    return None


class GPUWorker:
    """Keep the existing GPU runtime isolated from the FastAPI environment."""

    def __init__(self, python, path):
        self.proc = subprocess.Popen(
            [str(python), "-I", str(Path(__file__).resolve()), str(path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )
        try:
            if self.proc.stdout.readline().strip() != b"CUDA":
                raise OSError("Could not initialize CUDA")
        except BaseException:
            self.close()
            raise

    def pose(self, image):
        pipe = self.proc.stdin
        h, w = image.shape[:2]
        pipe.write(f"{h} {w}\n".encode("ascii"))
        pipe.write(image.tobytes())
        pipe.flush()
        pts = np.array(json.loads(self.proc.stdout.readline()), dtype=np.float64)
        if pts.shape != (4, 3):
            raise ValueError("Unexpected GPU result")
        return pts

    def close(self):
        with suppress(OSError):
            self.proc.stdin.close()
        try:
            self.proc.wait(timeout=4)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        self.proc.stdout.close()


def serve(path):
    output = sys.stdout.buffer
    with redirect_stdout(sys.stderr):
        net = session(path, True)
        output.write(b"CUDA\n")
        output.flush()
        source = sys.stdin.buffer
        while header := source.readline():
            h, w = map(int, header.split())
            frame = np.frombuffer(source.read(h * w * 3), dtype=np.uint8).reshape(
                h, w, 3
            )
            pts = detect(frame, net)
            output.write(json.dumps(pts.tolist()).encode("ascii") + b"\n")
            output.flush()


class HipTracker:
    def __init__(self):
        self.calls = 0
        self.detections = 0
        self.worker = None
        self.net = None
        self.provider = "CPU"
        self.samples = []

    def close(self):
        if self.worker is not None:
            self.worker.close()
            self.worker = None

    def predict(self, image):
        if self.calls == 0:
            python = gpu_python()
            if python:
                try:
                    self.worker = GPUWorker(python, model_path())
                except (OSError, ValueError):
                    logging.getLogger(__name__).warning(
                        "ViTPose GPU worker unavailable. Using the app runtime."
                    )
        if self.worker is not None:
            try:
                pts = self.worker.pose(image)
                self.provider = "CUDA"
                return pts
            except (OSError, ValueError):
                self.close()
                logging.getLogger(__name__).warning(
                    "GPU worker failed. Retrying this frame in the app runtime."
                )
        if self.net is None:
            self.net = session(model_path())
            local = (
                "CUDA" if "CUDAExecutionProvider" in self.net.get_providers() else "CPU"
            )
            self.provider = (
                local if not self.calls or self.provider == local else "CUDA then CPU"
            )
        return detect(image, self.net)

    def update(self, image):
        pts = self.predict(image)
        self.calls += 1
        h, w = image.shape[:2]
        info = {"point_source": None}
        self.samples.append(info)
        for name, pt in zip(
            ("left_hip", "right_hip", "left_shoulder", "right_shoulder"),
            pts,
            strict=True,
        ):
            info[name + "_score"] = (
                round(float(pt[2]), 5) if np.isfinite(pt[2]) else None
            )
        result = midpoint(pts, w, h)
        if result is None:
            if not np.isfinite(pts).all():
                info["pose_rejection"] = "invalid output"
            elif min(pts[:2, 2]) < 0.4:
                info["pose_rejection"] = "hip score"
            elif max(pts[2:, 2]) < 0.3:
                info["pose_rejection"] = "shoulder scores"
            else:
                info["pose_rejection"] = "geometry"
            return None
        self.detections += 1
        info["point_source"] = "pose"
        return result[0]


if __name__ == "__main__":
    serve(Path(sys.argv[1]))
''',
}
PATCH['frontend/dist/assets/index-FUkCz8OM.js'] = {
    'old': (None, 'a4ea22e7c113724f63702d516ccaf012a683bd063f33283f6e7a325536d97274'),
    'new': 'a4ea22e7c113724f63702d516ccaf012a683bd063f33283f6e7a325536d97274',
    'asset': '''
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
''',
}
PATCH['frontend/dist/index.html'] = {
    'old': ('665f9a2859310436b880cb8f9f8248e93221b8da598c6df3d621b5c17b3bae3b', '8799ec37d1f3ac4b19ed1a86782d111dafc9ba786b6c5cb4269eb6f952823c7c', 'd59a30ebe07ca017ece289adba8e28ee74f26a1097aad95e9f94557b772d4122'),
    'new': 'd59a30ebe07ca017ece289adba8e28ee74f26a1097aad95e9f94557b772d4122',
    'source': r'''<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width,initial-scale=1" />
    <title>SwimAI • Video library</title>
    <script type="module" crossorigin src="/assets/index-FUkCz8OM.js"></script>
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
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit("Update stopped. " + str(exc))
