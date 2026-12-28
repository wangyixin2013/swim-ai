r"""SwimAI handoff for Codex in VS Code on Windows

This file contains the project context and the complete add_langchain.py update.
If both files are present, use only one. Read this header and inspect the local
project before running anything. The original chat and account are not needed.

Current task
    Set up a free, local LangChain agent inside the existing SwimAI app. Install
    and test it on this PC. Tell Peter briefly what you are doing. He wants a
    working end-to-end version first, short explanations and hands-on learning.
    Do not spend this step tuning tracking, adding pose detection or building RAG.

Project context
    This is a swimming analysis portfolio project for ML engineering internships.
    The likely root is C:\Users\peter\Documents\Swim AI\Swim AI. Verify it by
    finding start.bat, backend\main.py, frontend\src\main.tsx, backend\velocity.py
    and the existing .venv. The outer folder holds separate prior experiments.
    Use the active project with its existing library. Avoid duplicate project
    trees. The app uses Python, Uvicorn, FastAPI, SQLAlchemy, SQLite, OpenCV,
    React and TypeScript. start.bat launches the compiled UI and API together
    on localhost port 8000. Swagger UI is at /docs. No Node install is needed
    for this update. If you edit React later, rebuild frontend/dist with Vite.

    Upload, playback, history and Motion analysis already worked on Windows.
    An optional dark-swimsuit tracking fix may also be present. Preserve it.
    The old README may describe an earlier release. Check actual files.
    The user's separate CUDA PyTorch environment is already working. No new
    PyTorch install is needed. Keep all current videos, model weights, edits,
    data/library.db and data/<clip-id>/velocity.json. Do not share footage,
    upload the database, commit private files or use a paid API.

How to proceed
    1. Inspect the app and check whether Ask SwimAI is already installed. Look
       for agent/agent.py, agent/tools.py, backend/chat.py and frontend/src/Ask.tsx.
       If installed, verify dependencies and test it. Don't blindly reinstall.
       Check whether a server on port 8000 belongs to this app before stopping
       or restarting it. Never kill all Python processes.
    2. If the app still needs the update, run from the project root in PowerShell
           python .\SwimAI_Handoff.py
       Substitute the actual downloaded path if necessary. The installer uses
       the existing .venv for pip, checks target file versions and creates a
       backup of replaced files. Only built browser assets are compressed.
       The other source files are readable below. If a local file differs,
       inspect the diff and merge only the needed changes. Preserve local work.
       The installer does not install Ollama, download weights or run the server.
    3. Check for Ollama on Windows. If missing, install it from the official
       Windows source https://ollama.com/download/windows and start it. Check
       http://127.0.0.1:11434/api/tags and run ollama pull qwen3:4b if absent.
       The download is about 2.5 GB. Use the local model, no cloud fallback.
       Check ollama ps after a real question and report the actual CPU/GPU split.
       CPU inference is fine for this first test. No GPU setup changes required.
    4. Run the tests with .\.venv\Scripts\python.exe -m unittest tests.test_agent -v
       Install httpx in that environment if required for TestClient. Run the
       existing tests too. Start .\start.bat in a separate terminal. Confirm
       GET /api/health and GET /api/videos on the local server.
    5. Pick a saved clip with usable data from GET /api/videos/{id}/velocity.
       Read GET /api/videos/{id}/tools. Then POST /api/videos/{id}/ask with
       Content-Type application/json and the body
           {"question":"When was my lowest measured waist speed?"}
       Verify that source is qwen3:4b, evidence contains speed_summary and the
       answer agrees with the lowest usable signed speed and timestamp. Source
       "tools" means a fallback, not a successful model test. Also test the
       Ask SwimAI tab and Tools used section if browser access is available.
       If no saved tracking exists, ask about clip FPS and verify clip_info.
       Do not overwrite a user's saved analysis to make the test pass.
    6. Fix setup or integration failures within scope. Report what ran, where
       the UI is, one actual result, and any remaining blockers. If a manual
       Windows installer or permission step is required, explain that step.

Interpretation and limitations
    agent/tools.py exposes clip_info, tracking_quality and speed_summary.
    agent/agent.py uses LangChain create_agent and ChatOllama. Only computed
    facts and the question go to the local model. The agent does not see frames
    or run tracking itself. Each question is independent. Gaps are excluded,
    never counted as zeros. Speed is signed projected waist motion in pixels
    per second. Relative percent is only available for complete runs. Tracking
    coverage is not accuracy. Infinite pools need a separate flow estimate.
    Do not infer physical speed, propulsion, drag or technique from those data.
    Future options include pose tools, research retrieval and physics after
    the local agent works. These are outside this setup task.

Prior testing
    The previous update passed 15 tests and a browser check on Linux using a
    simulated Ollama endpoint for model responses. Real Qwen3 inference and
    Windows installation remain to be verified on this machine.
"""
import subprocess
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


def packages(root):
    if "--files-only" in sys.argv:
        return
    py = root / ".venv" / "Scripts" / "python.exe"
    if not py.is_file():
        raise ValueError("No SwimAI .venv found. Run the original start.bat once first.")
    print("Installing LangChain in the existing SwimAI virtual environment...")
    for_check = ["-c", "from langchain.agents import create_agent; from langchain_ollama import ChatOllama"]
    subprocess.run([str(py), "-m", "pip", "install", *PATCH["agent/requirements.txt"]["source"].splitlines()], check=True, cwd=root)
    subprocess.run([str(py), *for_check], check=True, cwd=root)


def update():
    root = project()
    print("Project:", root)
    if not (root / "backend" / "velocity.py").is_file():
        raise ValueError("This update requires the Motion analysis version of SwimAI.")
    changes = {}
    for name, item in PATCH.items():
        path = root / name
        if path.resolve() != path or (path.exists() and not path.is_file()):
            raise ValueError("Unexpected path: " + name)
        old = path.read_bytes() if path.is_file() else None
        if old is not None:
            if digest(old) == item["new"]:
                continue
            if digest(old.replace(b"\r\n", b"\n")) != item["old"]:
                raise ValueError("Local changes detected in " + name + ". No files changed.")
        if "source" in item:
            new = item["source"].encode("utf-8")
        else:
            new = zlib.decompress(b64decode(item["asset"]))
        if digest(new) != item["new"]:
            raise ValueError("Incompatible app files. No files changed: " + name)
        changes[name] = (old, new)

    packages(root)
    if not changes:
        print("Ask SwimAI is already installed. Run .\\start.bat")
        return
    with TemporaryDirectory(prefix=".ask-stage-", dir=root) as tmp:
        stage = Path(tmp)
        backup = Path(mkdtemp(prefix=".ask-backup-", dir=root))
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
    print("Ask SwimAI installed. Run .\\start.bat and open a saved clip.")


PATCH = {}
PATCH['agent/README.md'] = {
    'old': '5f70c1cc6aef6b538abbae7d4f996fa3f0adf32acc7da5378bbb67086287ec94',
    'new': 'f6c76bf760b33ac9a1ea64e2834ee645079521faf9b2f5ee7eefb72d05528db8',
    'source': r'''# Ask SwimAI

Open a saved clip and select Ask SwimAI. Test tools reads the selected clip and runs three local LangChain tools. It works before you install the model. Without a saved motion run you can still ask about the video properties.

## Local model

Install Ollama from https://ollama.com/download/windows and open it. In a new PowerShell window run `ollama pull qwen3:4b` once. Use `ollama list` to verify. Allow time for the model to load on your first question. No paid API key is needed. Close any old SwimAI server before restarting with the usual start.bat file. If the browser still shows two tabs, use Ctrl+F5.

The updater installs packages in SwimAI's existing virtual environment. To install manually run `.\.venv\Scripts\python.exe -m pip install -r agent/requirements.txt` from the project folder.

## What happens when you ask a question

1. The React component in frontend/src/Ask.tsx sends a POST request to /api/videos/{key}/ask with a question.
2. backend/chat.py looks up this clip and its latest velocity.json. No video frames are sent to the model.
3. agent/tools.py defines three read-only LangChain tools bound to these records. Python calculates statistics over usable measurements.
4. agent/agent.py connects LangChain to Qwen3 via ChatOllama on 127.0.0.1 port 11434. The model selects tools and summarizes their outputs. agent/prompts.py contains the system prompt.
5. Expand Tools used to compare the model's words with actual observations. If a model skips tool calls, the app shows the tool outputs instead. Questions are independent. Chat history is not stored.

Image motion can include camera compensation errors and tracking drift. The lowest signed speed is the lowest sampled forward component, which may be negative. Missing observations are excluded. The app cannot infer force or diagnose swimming technique. Coverage is not an accuracy score.

## Verification

GET /api/videos/{key}/tools needs no model server. For development, install the root requirements-dev.txt and run `python -m unittest tests.test_agent -v`. Tests use a simulated Ollama endpoint and do not download a model.
''',
}
PATCH['agent/__init__.py'] = {
    'old': None,
    'new': 'e7f048a2210ea982ab0f7028e27e7822bc5ed7e9e294a8c8b890b96abf16a50e',
    'source': r'''"""Read-only tools for an individual SwimAI clip."""
''',
}
PATCH['agent/agent.py'] = {
    'old': None,
    'new': '81e1f4230ed52c4e0695d06853689d9a5b539690584e0af09022cb116bffcab9',
    'source': r'''"""Connect LangChain to Ollama on this computer only."""

from langchain.agents import create_agent
from langchain.messages import ToolMessage
from langsmith import tracing_context
from .prompts import SYSTEM

MODEL = "qwen3:4b"
HOST = "http://127.0.0.1:11434"


def local_model():
    from langchain_ollama import ChatOllama

    return ChatOllama(
        model=MODEL,
        base_url=HOST,
        temperature=0,
        reasoning=False,
        num_ctx=4096,
        num_predict=320,
        client_kwargs={"timeout": 120.0, "trust_env": False},
    )


def check_tools(tools):
    with tracing_context(enabled=False):
        return [{"name": tool.name, "result": tool.invoke({})} for tool in tools]


def answer(question, tools, model=None):
    with tracing_context(enabled=False):
        agent = create_agent(
            model if model is not None else local_model(),
            tools=tools,
            system_prompt=SYSTEM,
        )
        state = agent.invoke(
            {"messages": [{"role": "user", "content": question}]},
            config={"recursion_limit": 8},
        )
    messages = state["messages"]
    evidence = [
        {"name": m.name, "result": m.content}
        for m in messages
        if isinstance(m, ToolMessage)
        and m.status == "success"
        and m.name in {t.name for t in tools}
    ]
    text = messages[-1].text.strip()
    if not evidence or not text or messages[-1].type != "ai":
        return {
            "source": "tools",
            "answer": "No verified model answer. Here are the direct tool results.",
            "evidence": check_tools(tools),
        }
    return {"source": MODEL, "answer": text, "evidence": evidence}
''',
}
PATCH['agent/prompts.py'] = {
    'old': None,
    'new': 'ea40523011c5bda23d39335f8c93d33da976049241bf0d4e468918740dd1544f',
    'source': r'''SYSTEM = """You are SwimAI, answering one question about one selected clip.
Always use at least one tool before answering. Call speed_summary for speed, timing
or consistency. Use tracking_quality for confidence or gaps. Use clip_info for
file information. Once you have the relevant tool results, answer in 1–3 sentences.
Use only the observations from the tools. You cannot see frames. Use exact units,
identify gaps when relevant and do not infer a cause, joint positions, stroke
technique, metres per second, efficiency or forces. If no tracking is available,
suggest Motion analysis. Never claim a speed for the whole video from a segment."""
''',
}
PATCH['agent/requirements.txt'] = {
    'old': None,
    'new': 'cff946321bf1ba7656271e9f714a18793c90db1eb643385cdcb2ec70a88cd36c',
    'source': r'''langchain>=1.2,<2
langchain-ollama>=1.0,<2
''',
}
PATCH['agent/tools.py'] = {
    'old': None,
    'new': '33c20dd0cbd1a0a9a80ee0bca68ed2bd5d3419e907a72d4592ab1a8d49a309e0',
    'source': r'''"""Compute facts in Python. Each tool is bound to one video by FastAPI."""

from math import isfinite
from statistics import pstdev, mean
from langchain.tools import tool


def make_tools(clip, run):
    rows = run["samples"] if run else []
    valid = [
        s
        for s in rows
        if isinstance(s.get("speed_px_s"), (float, int)) and isfinite(s["speed_px_s"])
    ]
    missing = (
        "No usable speed measurements. Open Motion analysis and run tracking first."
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
            "Coverage does not measure accuracy. Check the tracking dots for drift."
        )

    @tool
    def speed_summary() -> str:
        """Find lowest and highest signed projected waist speeds, timestamps and variation."""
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
            f"Lowest {describe(min(valid, key=lambda r: r['speed_px_s']))}. "
            f"Highest {describe(max(valid, key=lambda r: r['speed_px_s']))}. "
            f"Sample mean {mean(speeds):.2f} px/s. Standard deviation {pstdev(speeds):.2f} px/s. "
            f"{len(valid)}/{len(rows)} samples usable. Gaps excluded. "
            "Signed waist motion in the image only. Physical swimming speed and force are unknown."
        )

    return [clip_info, tracking_quality, speed_summary]
''',
}
PATCH['backend/chat.py'] = {
    'old': None,
    'new': '4d1c730e01e6d1c33a567027cb08f8ae00772ed53e9c1b3516f803c0e4e93c58',
    'source': r'''"""Selected-clip API. The model cannot choose a file, a URL or another video."""

import json
from threading import Lock
from typing import Annotated
from fastapi import HTTPException
from pydantic import BaseModel, StringConstraints


class Ask(BaseModel):
    question: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=600)
    ]


def install_chat(app, require, directory):
    lock = Lock()

    def load(key):
        clip = require(key)
        try:
            from agent.tools import make_tools
            from agent import agent
        except ImportError as exc:
            raise HTTPException(
                503,
                "Install the agent packages with .\\.venv\\Scripts\\python.exe -m pip install -r agent/requirements.txt",
            ) from exc
        path = directory / clip["id"] / "velocity.json"
        result = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
        return agent, make_tools(clip, result)

    @app.get("/api/videos/{key}/tools")
    def test_tools(key: str):
        agent, tools = load(key)
        return {
            "source": "tools",
            "answer": "Direct results from LangChain tools. No model call.",
            "evidence": agent.check_tools(tools),
        }

    @app.post("/api/videos/{key}/ask")
    def ask(key: str, body: Ask):
        agent, tools = load(key)
        if not lock.acquire(blocking=False):
            raise HTTPException(409, "Wait for the previous answer and try again.")
        try:
            from langgraph.errors import GraphRecursionError
            from httpx import HTTPError
            from ollama import ResponseError

            try:
                return agent.answer(body.question, tools)
            except GraphRecursionError:
                return {
                    "source": "tools",
                    "answer": "Model reached its step limit. Showing direct measurements.",
                    "evidence": agent.check_tools(tools),
                }
            except ResponseError as exc:
                if exc.status_code == 404:
                    raise HTTPException(
                        503, "Model missing. Run ollama pull qwen3:4b in PowerShell."
                    ) from exc
                raise HTTPException(
                    503, "Ollama could not run Qwen3. Check Ollama or use Test tools."
                ) from exc
            except (ConnectionError, HTTPError, TimeoutError) as exc:
                raise HTTPException(
                    503,
                    "Ollama did not respond. Open Ollama on this PC or use Test tools.",
                ) from exc
        finally:
            lock.release()
''',
}
PATCH['backend/main.py'] = {
    'old': '1c27e946f1d1255555778952d872211fce57c6946523b1940fbd42b7e6bd20ba',
    'new': 'adf2771090a7064068309431ff43cb4095848525e3355f30a437f1729663e4d4',
    'source': r'''"""Single-user local FastAPI app."""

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

    app = FastAPI(title="SwimAI", version="0.3.0", lifespan=lifespan)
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
    install_chat(app, require, directory)

    web = ROOT / "frontend" / "dist"
    if web.is_dir():
        app.mount("/", StaticFiles(directory=web, html=True), name="web")
    return app


app = create_app(
    Path(os.getenv("SWIMAI_DATA", str(ROOT / "data"))), os.getenv("SWIMAI_DATABASE_URL")
)
''',
}
PATCH['frontend/src/Ask.tsx'] = {
    'old': None,
    'new': 'a5ae36372fee5772960148cf2d891ce20670ab18daac5b4e02c49f13e246850c',
    'source': r'''import { useState } from "react";
import { Bot, FlaskConical, Send, LoaderCircle } from "lucide-react";
import { api } from "./api";
import "./ask.css";

type Reply = {
  answer: string;
  source: string;
  evidence: { name: string; result: string }[];
};
const examples = [
  "When was I slowest?",
  "How consistent was my speed?",
  "How reliable is the tracking?",
  "What is the video frame rate?",
];
export function Ask({ id }: { id: string }) {
  const [question, setQuestion] = useState("");
  const [submitted, setSubmitted] = useState("");
  const [result, setResult] = useState<Reply | null>(null);
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");
  async function run(prompt?: string) {
    if (busy) return;
    const ask = prompt?.trim();
    setSubmitted(ask || "");
    setError("");
    setResult(null);
    setBusy(ask ? "Asking Qwen3…" : "Checking tools…");
    try {
      const response = await api<Reply>(
        "videos/" + id + (ask ? "/ask" : "/tools"),
        ask
          ? {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ question: ask }),
            }
          : undefined,
      );
      setResult(response);
      if (ask) setQuestion("");
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusy("");
    }
  }
  return (
    <div className="ask-panel">
      <div className="ask-title">
        <Bot size={22} />
        <b>Ask SwimAI</b>
        <span>Local · Qwen3 4B</span>
      </div>
      <p>
        Ask about this clip or its latest tracking run. Each question starts
        fresh.
      </p>
      <div className="questions">
        {examples.map((q) => (
          <button key={q} disabled={!!busy} onClick={() => run(q)}>
            {q}
          </button>
        ))}
      </div>
      <form
        onSubmit={(e) => {
          e.preventDefault();
          if (question.trim()) run(question);
        }}
      >
        <input
          aria-label="Question"
          placeholder="Ask about this clip…"
          value={question}
          disabled={!!busy}
          maxLength={600}
          onChange={(e) => setQuestion(e.target.value)}
        />
        <button disabled={!question.trim() || !!busy} type="submit">
          <Send size={16} />
          Ask
        </button>
      </form>
      <div aria-live="polite">
        {submitted && <b className="asked">{submitted}</b>}
        {busy && (
          <div className="ask-title">
            <LoaderCircle className="spin" size={16} />
            {busy}
          </div>
        )}
        {error && <p role="alert">{error}</p>}
        {result && (
          <div className="answer">
            <strong>
              {result.source === "tools"
                ? "Tool output"
                : "Qwen3 · Local model"}
            </strong>
            <p>{result.answer}</p>
            <details open={result.source === "tools"}>
              <summary>Tools used · {result.evidence.length}</summary>
              {result.evidence.map((item, n) => (
                <div key={n}>
                  <code>{item.name}</code>
                  <p>{item.result}</p>
                </div>
              ))}
            </details>
          </div>
        )}
      </div>
      <div className="test-tools">
        <button disabled={!!busy} onClick={() => run()}>
          <FlaskConical size={16} />
          Test tools
        </button>
        <span>Works without Ollama</span>
      </div>
      <details>
        <summary>Local setup</summary>
        <p>
          Install and open{" "}
          <a
            href="https://ollama.com/download/windows"
            target="_blank"
            rel="noreferrer"
          >
            Ollama for Windows
          </a>
          . In a new PowerShell window run <code>ollama pull qwen3:4b</code>{" "}
          once. The model receives your question and tool results. It cannot see
          the video.
        </p>
      </details>
    </div>
  );
}
''',
}
PATCH['frontend/src/ask.css'] = {
    'old': None,
    'new': '23b775aa1651d957179db873815cebfe3b600eb3fcc098c2e56b9316b4731aa1',
    'source': r'''.ask-panel {
  padding: 6px 4px;
  color: #173757;
  font-size: 14px;
  overflow-wrap: anywhere;
}
.ask-title,
.test-tools,
.questions,
.ask-panel form {
  display: flex;
  gap: 9px;
  align-items: center;
  flex-wrap: wrap;
}
.ask-title svg {
  color: #1261c9;
}
.ask-title b {
  font-size: 19px;
  letter-spacing: -0.5px;
}
.ask-title span,
.test-tools span {
  color: #536b86;
  font-size: 12px;
}
.ask-title span {
  margin-left: auto;
  font-weight: 600;
  background: #eaf8f7;
  color: #066c70;
  border-radius: 16px;
  padding: 5px 10px;
}
.ask-panel p {
  margin: 8px 0 14px;
  line-height: 1.5;
  white-space: pre-line;
}
.questions button {
  font-size: 13px;
  border: 1px solid #d6e4f3;
  color: #09559b;
  padding: 7px 10px;
}
.questions button:hover,
.test-tools button:hover {
  background: #edf6ff;
}
.ask-panel form {
  margin: 16px 0;
  flex-wrap: nowrap;
}
.ask-panel form input {
  border-radius: 10px;
  padding: 11px;
  flex: 1;
  min-width: 0;
  border: 1px solid #afc6df;
}
.ask-panel form button {
  color: white;
  background: #1060c6;
  padding: 12px 16px;
}
.ask-panel button:disabled {
  cursor: default;
  opacity: 0.55;
}
.answer {
  border-radius: 12px;
  background: #f1f7fd;
  padding: 14px;
}
.answer strong,
.answer code {
  color: #075c8d;
  font-size: 13px;
}
.ask-panel summary {
  cursor: pointer;
  font-weight: 600;
  color: #456989;
  font-size: 13px;
}
.answer details div {
  margin-top: 10px;
  border-top: 1px solid #d3e2ef;
  padding-top: 8px;
}
.answer details p {
  margin: 3px 0;
  font-size: 13px;
}
.ask-panel a {
  display: inline;
  color: #1261c9;
}
.test-tools {
  margin: 13px 0 6px;
  gap: 4px;
}
.test-tools button {
  font-weight: 600;
  color: #0d62bf;
}
.asked {
  display: block;
  margin-bottom: 10px;
}
@media (max-width: 500px) {
  .switch {
    gap: 2px;
  }
  .switch button {
    font-size: 12px;
    padding: 6px 3px;
    line-height: 1.2;
  }
  .ask-panel {
    padding: 0;
  }
  .ask-panel form button {
    padding: 12px;
  }
  .ask-title span {
    font-size: 11px;
  }
}
''',
}
PATCH['frontend/src/main.tsx'] = {
    'old': '2071df62e01f69debf6532401ef6e29a5ec13e15f1d603b562ae63acd8b9cceb',
    'new': '3b72bbce471563f84106303b3bc1f1b195095307d0e7acaed12e14a54d23bb36',
    'source': r'''import { Ask } from "./Ask";
import { Motion } from "./Motion";
import { api } from "./api";
import { useState, useEffect, useRef } from "react";
import { createRoot } from "react-dom/client";
import {
  Waves,
  Upload,
  Video,
  MoveHorizontal,
  CircleHelp,
  ArrowUpRight,
  Trash2,
  X,
  Film,
  Search,
  Play,
  Plus,
  Check,
  BookOpen,
  LoaderCircle,
  HardDrive,
} from "lucide-react";
import "./style.css";

type Clip = {
  id: string;
  name: string;
  fps: number;
  duration: number;
  width: number;
  height: number;
  frames: number;
  mode: Mode;
  created: string;
  size: number;
};
const modes = {
  fixed: ["Fixed camera", "Stationary poolside or underwater view", Video],
  moving: ["Moving camera", "Camera follows the swimmer", MoveHorizontal],
  flume: ["Infinite pool", "Stationary camera with flowing water", Waves],
  unknown: ["Unspecified", "Use for unknown or mixed footage", CircleHelp],
} as const;
type Mode = keyof typeof modes;
const bytes = (n: number) =>
  n < 1048576 ? Math.ceil(n / 1024) + " KB" : (n / 1048576).toFixed(1) + " MB";
const duration = (n: number) =>
  Math.floor(n / 60) + ":" + String(Math.floor(n % 60)).padStart(2, "0");
function Pool() {
  return (
    <svg
      className="pool"
      aria-hidden
      viewBox="0 0 700 300"
      preserveAspectRatio="xMidYMid slice"
    >
      <defs>
        <linearGradient id="deep" x1="0" x2="1" y1=".8" y2=".05">
          <stop stopColor="#05306c" />
          <stop offset=".52" stopColor="#055dc0" />
          <stop offset="1" stopColor="#13cacc" />
        </linearGradient>
        <pattern
          id="grid"
          width="26"
          height="26"
          patternUnits="userSpaceOnUse"
          patternTransform="rotate(-41)"
        >
          <path
            d="M26 0H0V26"
            stroke="white"
            fill="none"
            opacity=".14"
            strokeWidth="1.5"
          />
        </pattern>
        <linearGradient id="shade">
          <stop stopColor="#052759" stopOpacity=".86" />
          <stop offset=".52" stopColor="#043480" stopOpacity=".46" />
          <stop offset="1" stopColor="#043480" stopOpacity="0" />
        </linearGradient>
      </defs>
      <path fill="url(#deep)" d="M0 0H700V300H0Z" />
      <path fill="url(#grid)" d="M0 0H700V300H0Z" />
      <g transform="rotate(-41 520 152)">
        {[-198, -66, 66, 198].map((y) => (
          <g key={y}>
            <path
              d={"M100 " + (154 + y) + "h900"}
              stroke="#001f55"
              strokeWidth="12"
              opacity=".3"
            />
            <path
              d={"M100 " + (150 + y) + "h900"}
              stroke="#003679"
              strokeWidth="7"
            />
            <path
              d={"M100 " + (150 + y) + "h900"}
              stroke="#e0fbff"
              strokeWidth="7"
              strokeDasharray="6 2"
            />
            <path
              d={"M100 " + (150 + y) + "h900"}
              stroke="#ff8a45"
              strokeWidth="7"
              strokeDasharray="6 2 6 2 6 2 6 2 6 2 6 138"
            />
          </g>
        ))}
        {[-132, 0, 132].map((y) => (
          <path
            key={y}
            d={"M55 " + (150 + y) + "H646m0 -24v48"}
            stroke="#023c86"
            strokeWidth="11"
            opacity=".6"
          />
        ))}
      </g>
      <path fill="url(#shade)" d="M0 0H700V300H0Z" />
    </svg>
  );
}
function App() {
  const [tab, setTab] = useState("playback");
  const [clips, setClips] = useState<Clip[]>([]),
    [filter, setFilter] = useState(""),
    [error, setError] = useState(""),
    [db, setDb] = useState("");
  const [file, setFile] = useState<File | null>(null),
    [mode, setMode] = useState<Mode>("unknown"),
    [busy, setBusy] = useState(false),
    [drag, setDrag] = useState(false);
  const [selected, setSelected] = useState<Clip | null>(null),
    [failed, setFailed] = useState(false);
  const input = useRef<HTMLInputElement>(null),
    dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    Promise.all([api<Clip[]>("videos"), api<{ database: string }>("health")])
      .then(([items, h]) => {
        setClips(items);
        setDb(h.database);
      })
      .catch(() =>
        setError(
          "Could not reach the local server. Restart SwimAI and refresh this page.",
        ),
      );
  }, []);
  useEffect(() => {
    if (selected) {
      setFailed(false);
      dialog.current?.showModal();
    } else {
      dialog.current?.close();
      setTab("playback");
    }
  }, [selected]);
  function choose(f?: File) {
    if (!f || busy) return;
    setFile(null);
    if (
      !/\.(mp4|mov|webm|avi|m4v)$/i.test(f.name) ||
      !f.size ||
      f.size > 250 * 1048576
    ) {
      setError("Select a non-empty MP4, MOV, M4V, WebM or AVI up to 250 MiB.");
      return;
    }
    setError("");
    setFile(f);
  }
  async function save() {
    if (!file || busy) return;
    setBusy(true);
    setError("");
    const body = new FormData();
    body.append("file", file);
    body.append("mode", mode);
    try {
      const clip = await api<Clip>("videos", { method: "POST", body });
      setClips((prev) => [clip, ...prev.filter((c) => c.id !== clip.id)]);
      setFile(null);
      setMode("unknown");
      setFilter("");
      setSelected(clip);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }
  async function remove(c: Clip) {
    if (
      !confirm(
        "Delete the saved copy of “" +
          c.name +
          "” from SwimAI? The original stays on your computer.",
      )
    )
      return;
    setError("");
    try {
      await api("videos/" + c.id, { method: "DELETE" });
      setClips((prev) => prev.filter((x) => x.id !== c.id));
    } catch (e) {
      setError((e as Error).message);
    }
  }
  const visible = clips.filter((c) =>
    c.name.toLowerCase().includes(filter.trim().toLowerCase()),
  );
  return (
    <>
      <header>
        <nav>
          <div className="brand">
            <span>
              <Waves size={25} />
            </span>
            SwimAI
          </div>
          <span className="status">
            <i className={db ? "on" : ""} />
            {db ? "Local server" : "Connecting"}
          </span>
          <a href="/docs" target="_blank" rel="noreferrer">
            <BookOpen size={16} /> API docs <ArrowUpRight size={15} />
          </a>
        </nav>
      </header>
      <main>
        <h1>Video library</h1>
        <p className="intro">
          Import a swim clip and record how it was filmed.
        </p>
        <div className="workflow">
          <section
            className={"drop " + (drag ? "drag" : "")}
            onDragOver={(e) => {
              e.preventDefault();
              setDrag(true);
            }}
            onDragLeave={() => setDrag(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDrag(false);
              choose(e.dataTransfer.files[0]);
            }}
          >
            <Pool />
            <input
              hidden
              ref={input}
              type="file"
              accept=".mp4,.m4v,.mov,.webm,.avi"
              onChange={(e) => {
                choose(e.target.files?.[0]);
                e.target.value = "";
              }}
            />
            <div className="stage">
              <div className="eyebrow">
                <Upload size={16} /> VIDEO IMPORT
              </div>
              <h2 title={file?.name}>
                {file ? file.name : "Drop a clip here"}
              </h2>
              <p>
                {file
                  ? bytes(file.size)
                  : "MP4, MOV, M4V, WebM or AVI · Up to 250 MiB"}
              </p>
              <div className="actions">
                {file ? (
                  <>
                    <button
                      className="primary"
                      disabled={!db || busy}
                      onClick={save}
                    >
                      {busy ? (
                        <LoaderCircle className="spin" />
                      ) : (
                        <Check size={18} />
                      )}
                      {busy ? "Saving…" : "Save to library"}
                    </button>
                    <button
                      className="cancel"
                      disabled={busy}
                      onClick={() => {
                        setFile(null);
                        setError("");
                      }}
                    >
                      Cancel
                    </button>
                  </>
                ) : (
                  <button
                    className="primary"
                    onClick={() => input.current?.click()}
                  >
                    <Plus size={19} />
                    Choose video
                  </button>
                )}
              </div>
            </div>
          </section>
          <section className="setup">
            <h2>Recording setup</h2>
            {(Object.keys(modes) as Mode[]).map((k) => {
              const [name, desc, Icon] = modes[k];
              return (
                <label key={k} className={mode === k ? "active" : ""}>
                  <Icon size={19} />
                  <span>
                    {name}
                    <small>{desc}</small>
                  </span>
                  <input
                    type="radio"
                    name="mode"
                    checked={k === mode}
                    disabled={busy}
                    onChange={() => setMode(k)}
                  />
                </label>
              );
            })}
          </section>
        </div>
        {error && <p role="alert">{error}</p>}
        <div className="bar">
          <h2>
            Saved clips <em>{clips.length}</em>
          </h2>
          <label className="search">
            <Search size={17} />
            <input
              aria-label="Search clips"
              placeholder="Search clips"
              value={filter}
              onChange={(e) => setFilter(e.target.value)}
            />
          </label>
        </div>
        <section className="list">
          {visible.length === 0 ? (
            <div className="empty">
              <Film size={28} />
              <strong>
                {clips.length ? "No matching videos" : "No clips yet"}
              </strong>
              <span>
                {clips.length
                  ? "Try another filename."
                  : "Your saved videos and recording details will appear here."}
              </span>
            </div>
          ) : (
            visible.map((c) => (
              <article key={c.id}>
                <button className="row" onClick={() => setSelected(c)}>
                  <span className="thumb">
                    <img alt="" src={"/api/videos/" + c.id + "/preview"} />
                    <Play size={17} fill="white" />
                  </span>
                  <span className="name">
                    {c.name}
                    <small>
                      {c.width} × {c.height} · {c.fps.toFixed(2)} fps ·{" "}
                      {bytes(c.size)}
                    </small>
                  </span>
                  <span className="mode">{modes[c.mode][0]}</span>
                  <span>{duration(c.duration)}</span>
                </button>
                <button
                  className="del"
                  title="Delete saved copy"
                  aria-label={"Delete " + c.name}
                  onClick={() => remove(c)}
                >
                  <Trash2 size={17} />
                </button>
              </article>
            ))
          )}
        </section>
        <footer>
          <HardDrive size={16} />{" "}
          {db === "postgresql" ? "PostgreSQL" : "SQLite"} · Video files stay on
          this computer
        </footer>
      </main>
      <dialog ref={dialog} onClose={() => setSelected(null)}>
        {selected && (
          <>
            <div className="detail">
              <h2>{selected.name}</h2>
              <button aria-label="Close" onClick={() => setSelected(null)}>
                <X />
              </button>
            </div>
            <div className="switch">
              <button
                aria-pressed={tab === "playback"}
                onClick={() => setTab("playback")}
              >
                Playback
              </button>
              <button
                aria-pressed={tab === "motion"}
                onClick={() => setTab("motion")}
              >
                Motion analysis
              </button>
              <button
                aria-pressed={tab === "chat"}
                onClick={() => setTab("chat")}
              >
                Ask SwimAI
              </button>
            </div>
            {tab === "chat" ? (
              <Ask key={selected.id} id={selected.id} />
            ) : tab === "motion" ? (
              <Motion key={selected.id} clip={selected} />
            ) : (
              <>
                <video
                  controls
                  preload="metadata"
                  poster={"/api/videos/" + selected.id + "/preview"}
                  src={"/api/videos/" + selected.id + "/media"}
                  onError={() => setFailed(true)}
                />
                {failed && (
                  <p>Browser playback unavailable. Try an H.264 MP4.</p>
                )}
                <dl>
                  {Object.entries({
                    "Recording setup": modes[selected.mode][0],
                    Dimensions: selected.width + " × " + selected.height,
                    Duration: selected.duration.toFixed(2) + " s",
                    "Frame rate": selected.fps.toFixed(2) + " fps",
                    Frames: selected.frames,
                    "File size": bytes(selected.size),
                  }).map(([k, v]) => (
                    <div key={k}>
                      <dt>{k}</dt>
                      <dd>{v}</dd>
                    </div>
                  ))}
                </dl>
              </>
            )}
          </>
        )}
      </dialog>
    </>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
''',
}
PATCH['tests/test_agent.py'] = {
    'old': None,
    'new': 'd5e18b407294f993c6a8633e171038cb6c8ed93e5047627179f8326cdcfcfa4b',
    'source': r'''"""Exercise the real LangChain loop with a local stand-in for the model."""

from contextlib import contextmanager
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import patch
from fastapi.testclient import TestClient
from backend.main import create_app
from agent import agent
from agent.tools import make_tools
from database.store import Store

CLIP = dict(
    id="a" * 32,
    name="private-name.mp4",
    mode="moving",
    created="2026-12-27",
    size=128,
    width=960,
    height=540,
    fps=30,
    frames=300,
    duration=10,
)
RUN = dict(
    settings=dict(camera="moving"),
    width=960,
    height=540,
    samples=[
        dict(seconds=t, speed_px_s=v, relative_percent=None)
        for t, v in [(0, 16), (0.5, None), (1.25, 4)]
    ],
)


@contextmanager
def stub():
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            obj = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(obj)
            msg = {"role": "assistant", "content": ""}
            if obj["messages"][-1]["role"] == "tool":
                msg["content"] = "Lowest observed waist speed was 4.00 px/s at 1.25 s."
            else:
                msg["tool_calls"] = [
                    {"function": {"name": "speed_summary", "arguments": {}}}
                ]
            data = (
                json.dumps(
                    {
                        "model": agent.MODEL,
                        "message": msg,
                        "done": True,
                        "done_reason": "stop",
                    }
                ).encode()
                + b"\n"
            )
            self.send_response(200)
            self.send_header("content-type", "application/x-ndjson")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with patch.object(agent, "HOST", f"http://127.0.0.1:{server.server_port}"):
                yield requests
        finally:
            server.shutdown()
            thread.join()


class AgentTests(unittest.TestCase):
    def test_tools_without_model(self):
        outputs = agent.check_tools(make_tools(CLIP, None))
        self.assertIn("30 fps", outputs[0]["result"])
        self.assertIn("Motion analysis", outputs[-1]["result"])
        self.assertNotIn(CLIP["name"], str(outputs))
        outputs = agent.check_tools(make_tools(CLIP, RUN))
        self.assertIn("2/3", outputs[1]["result"])
        self.assertIn("4.00 px/s at 1.25 s", outputs[2]["result"])
        self.assertNotIn("%", outputs[2]["result"])

    def test_api(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with TestClient(create_app(root)) as c:
                store = Store(root)
                store.add(CLIP)
                store.engine.dispose()
                path = "/api/videos/" + CLIP["id"]
                self.assertEqual(c.get("/api/videos/missing/tools").status_code, 404)
                self.assertEqual(
                    c.post(path + "/ask", json={"question": "  "}).status_code, 422
                )
                self.assertIn("Motion analysis", c.get(path + "/tools").text)
                folder = root / CLIP["id"]
                folder.mkdir()
                (folder / "velocity.json").write_text(json.dumps(RUN))
                with stub() as calls:
                    r = c.post(path + "/ask", json={"question": "When was I slowest?"})
                self.assertEqual(r.status_code, 200, r.text)
                self.assertEqual(len(calls), 2)
                self.assertNotIn(CLIP["name"], str(calls))
                self.assertIn("4.00 px/s", str(calls[-1]["messages"][-1]))
                self.assertEqual(r.json()["evidence"][0]["name"], "speed_summary")
                self.assertIn("1.25 s", r.json()["answer"])
                with patch.object(agent, "local_model", side_effect=ConnectionError):
                    self.assertEqual(
                        c.post(path + "/ask", json={"question": "help"}).status_code,
                        503,
                    )
''',
}
PATCH['frontend/dist/assets/index-CVmUF1jg.css'] = {
    'old': None,
    'new': '04cf832e439634bbc965ee09f410a161c130ef204f45d55f9cfd52bab322f39b',
    'asset': '''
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
''',
}
PATCH['frontend/dist/assets/index-D2sELmxF.js'] = {
    'old': None,
    'new': 'ef8037bab197e9b86719e8d3a25c103415d71584a70298abb8b78234d87391b6',
    'asset': '''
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
cUHYkLx59g8osKuX
''',
}
PATCH['frontend/dist/index.html'] = {
    'old': '24242f7e2b4409ee94ba3691ccfcbc2d8749aaeed94f88cd0c33edcc4d1f2df1',
    'new': '910c8a5bf121ff753d91c832b762104837756609fb4027457e3ec80f8013ead4',
    'source': r'''<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width,initial-scale=1" />
    <title>SwimAI • Video library</title>
    <script type="module" crossorigin src="/assets/index-D2sELmxF.js"></script>
    <link rel="stylesheet" crossorigin href="/assets/index-CVmUF1jg.css">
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
