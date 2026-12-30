r"""SwimAI 0.4 · Automatic video chat for commit 54b7b3e.

Windows or local Codex setup
1. Stop only the running SwimAI server. Place this file next to the active start.bat.
2. Run python video_chat.py and then .\start.bat from that folder.
3. Verify multi-file import, starting analysis on first click, the replay, and a question
   such as "Analyze 2 to 5 seconds" on a long enough clip. Reopen to check history.
   Use Ctrl+F5 if necessary. Test live Qwen3 with the user's existing Ollama configuration.

The updater checks for local edits, backs up files, and leaves data, manual tracking,
Ollama, .venv and model files intact. No new packages or downloads are required.
Only compiled browser assets are compressed. Source files appear below.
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
    changes = {}
    for name, item in PATCH.items():
        path = root / name
        if path.resolve() != path or (path.exists() and not path.is_file()):
            raise ValueError("Unexpected path: " + name)
        old = path.read_bytes() if path.is_file() else None
        if old is not None:
            if digest(old) == item["new"] or digest(old.replace(b"\r\n",b"\n"))==item["new"]:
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

    if not changes:
        print("Video chat is already installed. Run .\\start.bat")
        return
    with TemporaryDirectory(prefix=".videochat-stage-", dir=root) as tmp:
        stage = Path(tmp)
        backup = Path(mkdtemp(prefix=".videochat-backup-", dir=root))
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
    print("Video chat installed. Run .\\start.bat and open a saved clip.")


PATCH = {}
PATCH['README.md'] = {
    'old': '14aba3f43ae42315b33fa8c368eda8056e798b3e8945611f2f93c4dfed599126',
    'new': '8c4055ab7df78e99553274c70609a98847ed06f263b7088e682f193ec9a60eb6',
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
''',
}
PATCH['agent/README.md'] = {
    'old': 'ca50df781d56787cbfba2f0798fa6599f76f6e354b07709b28c0a8064a769c6b',
    'new': '80c0ef4d1a6b9f9d6084616772bd0d30397d8f26232a79b2b00b3d018afef17a',
    'source': r'''# Ask SwimAI

Open a clip for automatic tracking and a saved conversation. Direct time-range requests and timestamp lookups work without a model. For natural-language follow-ups, use the local model described below.

## Local model

Install Ollama from https://ollama.com/download/windows and open it. In a new PowerShell window run `ollama pull qwen3:4b` once. Use `ollama list` to verify. Allow time for the model to load on your first question. No paid API key is needed. Close any old SwimAI server before restarting with the usual start.bat file. If the browser shows the old interface, use Ctrl+F5.

The updater installs packages in SwimAI's existing virtual environment. To install manually run `.\.venv\Scripts\python.exe -m pip install -r agent/requirements.txt` from the project folder.

On this PC, Ollama 0.40.26 needed its alternate prompt renderer for Qwen3 tool calls. Setup saved the Windows user environment variable `OLLAMA_GO_TEMPLATE=false`. Keep that setting when restarting Ollama. To reproduce it on another Windows installation, run `[Environment]::SetEnvironmentVariable('OLLAMA_GO_TEMPLATE', 'false', 'User')`, then quit and reopen Ollama from a fresh terminal or the Start menu. The [upstream issue](https://github.com/ollama/ollama/issues/19377) describes this compatibility workaround. No GPU driver changes are required.

The installed Qwen3 template continues generating reasoning even when the request sets `think: false`. The agent therefore uses `reasoning=True` to preserve that separate field in LangChain's assistant/tool history and allows 2,048 output tokens per model turn, including reasoning. The previous 320-token cap could cut off a tool call or the final answer. Only final answer text and successful tool results are returned to the browser. Token-limit fallbacks are labeled explicitly, with protocol metadata recorded in the server log. Reasoning is not included in that log.

## What happens when you ask a question

1. The React component in frontend/src/Thread.tsx sends a POST request to /api/videos/{key}/message with a question.
2. backend/conversations.py loads the latest run, handles interval and timestamp requests, and passes other questions to backend/chat.py. No video frames are sent to the model.
3. agent/tools.py defines three read-only LangChain tools bound to these records. Python calculates statistics over usable measurements.
4. agent/agent.py connects LangChain to Qwen3 via ChatOllama on 127.0.0.1 port 11434. The model selects tools and summarizes their outputs. agent/prompts.py contains the system prompt.
5. For greetings such as `hi`, Qwen reads clip_info before greeting the user. If it skips a required tool call, LangChain adds a corrective system message and gives it one retry within the same message history. If it still skips tools, the app shows direct tool output. Replies are generated by Qwen. The retry budget resets per question. Conversation history is saved per video. The most recent six messages are sent as context.
6. Expand Tools used to compare the model's words with actual observations.

Image motion can include camera compensation errors and tracking drift. The lowest signed speed is the lowest sampled forward component, which may be negative. Missing observations are excluded. The app cannot infer force or diagnose swimming technique. Coverage is not an accuracy score.

## Verification

GET /api/videos/{key}/tools needs no model server. For development, install the root requirements-dev.txt and run `python -m unittest tests.test_agent -v`. Tests use a simulated Ollama endpoint and do not download a model.
''',
}
PATCH['agent/agent.py'] = {
    'old': 'cf7352354c90eed79cf76c4492409f1f2cfb79635cdb4c33bfd8c253f37a5d60',
    'new': '94880b6c549678bb2b5d245e1e91394901b82ed1f35454ab7cf14e5ca8223c1a',
    'source': r'''"""Connect LangChain to Ollama on this computer only."""

import logging

from langchain.agents import create_agent
from langchain.agents.middleware import AgentState, after_model
from langchain.messages import SystemMessage, ToolMessage
from langsmith import tracing_context
from typing_extensions import NotRequired
from .prompts import EVIDENCE_REMINDER, SYSTEM

MODEL = "qwen3:4b"
HOST = "http://127.0.0.1:11434"
MAX_OUTPUT_TOKENS = 2048
logger = logging.getLogger("swimai.agent")


class EvidenceState(AgentState):
    evidence_retries: NotRequired[int]


@after_model(state_schema=EvidenceState, can_jump_to=["model"])
def require_evidence(state: EvidenceState, runtime):
    """Give Qwen one chance to repair a skipped tool call inside LangChain."""
    messages = state["messages"]
    last = messages[-1]
    if (
        last.type != "ai"
        or getattr(last, "tool_calls", [])
        or last.response_metadata.get("done_reason") == "length"
        or state.get("evidence_retries", 0) >= 1
        or any(isinstance(m, ToolMessage) and m.status == "success" for m in messages)
    ):
        return None
    logger.info("Retrying Qwen once because it skipped required tool evidence.")
    return {
        "messages": [SystemMessage(content=EVIDENCE_REMINDER)],
        "evidence_retries": 1,
        "jump_to": "model",
    }


def local_model():
    from langchain_ollama import ChatOllama

    return ChatOllama(
        model=MODEL,
        base_url=HOST,
        temperature=0,
        # This Qwen template still reasons when think=False. Preserve its
        # separate reasoning field in LangChain's tool-call message history,
        # and budget for reasoning plus the final answer (not just prose).
        reasoning=True,
        num_ctx=4096,
        num_predict=MAX_OUTPUT_TOKENS,
        client_kwargs={"timeout": 120.0, "trust_env": False},
    )


def check_tools(tools):
    with tracing_context(enabled=False):
        return [{"name": tool.name, "result": tool.invoke({})} for tool in tools]


def answer(question, tools, model=None, history=None):
    with tracing_context(enabled=False):
        agent = create_agent(
            model if model is not None else local_model(),
            tools=tools,
            system_prompt=SYSTEM,
            middleware=[require_evidence],
        )
        state = agent.invoke(
            {"messages": [*(history or []), {"role": "user", "content": question}]},
            config={"recursion_limit": 12},
        )
    messages = state["messages"]
    evidence = [
        {"name": m.name, "result": m.content}
        for m in messages
        if isinstance(m, ToolMessage)
        and m.status == "success"
        and m.name in {t.name for t in tools}
    ]
    last = messages[-1]
    text = last.text.strip()
    reason = None
    if last.response_metadata.get("done_reason") == "length":
        reason = "Model reached its token limit before completing an answer."
    elif last.type != "ai" or getattr(last, "tool_calls", []):
        reason = "Model did not finish its tool-call workflow."
    elif not evidence:
        reason = "Model did not return a successful tool call."
    elif not text:
        reason = "Model returned no answer text after reading the tools."
    if reason:
        # Log protocol metadata only, never questions, measurements or reasoning.
        logger.warning(
            "%s History: %s",
            reason,
            [
                {
                    "type": m.type,
                    "tool": m.name,
                    "tool_calls": [c["name"] for c in getattr(m, "tool_calls", [])],
                    "done_reason": m.response_metadata.get("done_reason"),
                    "eval_count": m.response_metadata.get("eval_count"),
                }
                for m in messages
            ],
        )
        return {
            "source": "tools",
            "answer": reason + " Showing direct tool results.",
            "evidence": check_tools(tools),
        }
    return {"source": MODEL, "answer": text, "evidence": evidence}
''',
}
PATCH['agent/prompts.py'] = {
    'old': '0e7d0fcd5ba00ffa1cf3e61a8d57af2260eae80255bf359b2132bc191562940a',
    'new': '441338fbfe17811abea48f4219f0468a1bd154b45797eb174f73d521ebbc1c9e',
    'source': r'''SYSTEM = """You are SwimAI, answering a follow-up about one selected clip. Previous turns are context only. Use fresh tools for the latest analysis. Do not claim to run a new analysis yourself. If tracking is needed suggest typing "Analyze 0 to 3 seconds" with valid times.
Always use at least one tool before answering. Call speed_summary for speed, timing
or consistency. Use tracking_quality for confidence or gaps. Use clip_info for
file information. Once you have the relevant tool results, answer in 1–3 sentences.
For a greeting or a general request for help, first call clip_info, then greet the
user briefly and offer help with the selected clip. Do not invent analysis.
Use only the observations from the tools. You cannot see frames. Use exact units,
identify gaps when relevant and do not infer a cause, joint positions, stroke
technique, metres per second, efficiency or forces. If no tracking is available,
suggest trying a different interval in chat. Never claim a speed for the whole video from a segment."""

EVIDENCE_REMINDER = """Your previous reply did not include a successful tool call.
Before answering the user's original message, make a valid call to a relevant
available tool. For a greeting or a general request for help, call clip_info.
After reading the tool result, answer the original message briefly. Do not merely
say you will use a tool: invoke it. Do not invent observations or measurements."""
''',
}
PATCH['agent/tools.py'] = {
    'old': '33c20dd0cbd1a0a9a80ee0bca68ed2bd5d3419e907a72d4592ab1a8d49a309e0',
    'new': 'fdee9ad0250c0c806b3594fa92a2694584b9f20a42c192b292ad2b446d2195a5',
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
            f"Lowest {describe(min(valid, key=lambda r: r['speed_px_s']))}. "
            f"Highest {describe(max(valid, key=lambda r: r['speed_px_s']))}. "
            f"Sample mean {mean(speeds):.2f} px/s. Standard deviation {pstdev(speeds):.2f} px/s. "
            f"{len(valid)}/{len(rows)} samples usable. Gaps excluded. "
            "Signed motion in the image only. Physical swimming speed and force are unknown."
        )

    return [clip_info, tracking_quality, speed_summary]
''',
}
PATCH['backend/chat.py'] = {
    'old': '4d1c730e01e6d1c33a567027cb08f8ae00772ed53e9c1b3516f803c0e4e93c58',
    'new': 'a23bd29e1ce78200a9abbe773bbbafbf3711bfc4a1e1ff198739d6ea26f32d50',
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

    def load(key, active=...):
        clip = require(key)
        try:
            from agent.tools import make_tools
            from agent import agent
        except ImportError as exc:
            raise HTTPException(
                503,
                "Install the agent packages with .\\.venv\\Scripts\\python.exe -m pip install -r agent/requirements.txt",
            ) from exc
        if active is ...:
            folder = directory / clip["id"]
            path = folder / "velocity.json"
            journal = folder / "conversation.json"
            if journal.exists():
                previous = json.loads(journal.read_text(encoding="utf-8"))
                last = next((m for m in reversed(previous) if m.get("run")), None)
                if last:
                    path = folder / (last["run"] + ".json")
            active = (
                json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
            )
        return agent, make_tools(clip, active)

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
        return respond(key, body)

    def respond(key, body, history=None, active=...):
        agent, tools = load(key, active)
        if not lock.acquire(blocking=False):
            raise HTTPException(409, "Wait for the previous answer and try again.")
        try:
            from langgraph.errors import GraphRecursionError
            from httpx import HTTPError
            from ollama import ResponseError

            try:
                return agent.answer(body.question, tools, history=history)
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
                    503,
                    "Ollama could not run Qwen3. Check Ollama or try a time range such as 'Analyze 0 to 2 seconds'.",
                ) from exc
            except (ConnectionError, HTTPError, TimeoutError) as exc:
                raise HTTPException(
                    503,
                    "Ollama did not respond. Open Ollama on this PC or try a time range such as 'Analyze 0 to 2 seconds'.",
                ) from exc
        finally:
            lock.release()

    return respond
''',
}
PATCH['backend/conversations.py'] = {
    'old': None,
    'new': '680371c360d2297a0ef22af77af76bfd0963078d84c3bf3c685b7e6399b547ae',
    'source': r'''"""Per-clip history and automatic tracking. One worker keeps CPU use bounded."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
import logging
from pathlib import Path
import re
from threading import RLock
from uuid import uuid4
from fastapi import HTTPException
from .chat import Ask
from vision.automatic import scan

log = logging.getLogger("swimai.conversations")
PAIR = re.compile(
    r"(?<![\d.\-])(\d+(?:\.\d+)?)\s*(?:s(?:ec(?:ond)?s?)?)?\s*(?:to|through|until|and|[-–—])\s*(\d+(?:\.\d+)?)\s*(?:s(?:ec(?:ond)?s?)?)?(?![\d.])",
    re.I,
)
AT = re.compile(r"\bat\s+(\d+(?:\.\d+)?)\s*(?:s(?:ec(?:ond)?s?)?)?\b", re.I)


def load(path, default=None):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(data, allow_nan=False, ensure_ascii=False), encoding="utf-8"
    )
    tmp.replace(path)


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
    return (
        f"The tracked point ranged from {low['speed_px_s']:.1f} px/s at {low['seconds']:.2f} s "
        f"to {high['speed_px_s']:.1f} px/s at {high['seconds']:.2f} s. {note} "
        "Check that the marker stays on the swimmer."
    )


def request_range(text, duration):
    pair = PAIR.search(text)
    if pair and re.search(
        r"\b(?:analy[sz]e|scan|check|track|rerun|from|between|during|show|speed|seconds?)\b|\d\s*s\b",
        text,
        re.I,
    ):
        return tuple(float(s) for s in pair.groups())
    relative = re.search(r"\b(first|last)\s+(\d+(?:\.\d+)?)\s*s", text, re.I)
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

    def run_job(key, clip, folder, start, end):
        def progress(n):
            with mutex:
                pending[key] = {"progress": n, "state": "running"}

        try:
            progress(0)
            source = folder / ("source" + Path(clip["name"]).suffix.lower())
            run = scan(source, clip, start, end, progress)
            name = uuid4().hex
            write(folder / (name + ".json"), run)
            entry = {
                "role": "assistant",
                "kind": "analysis",
                "run": name,
                "text": report(run),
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
        with mutex:
            try:
                append(folder, entry)
            finally:
                pending.pop(key, None)

    def start_job(key, clip, folder, start, end, question=None):
        if not 0 <= start < end <= clip["duration"] + 0.0001:
            raise HTTPException(
                422,
                f"Use a start and end between 0 and {clip['duration']:.2f} seconds.",
            )
        if question:
            append(folder, {"role": "user", "text": question})
        pending[key] = {"state": "queued", "progress": 0}
        pool.submit(run_job, key, clip, folder, start, end)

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
                start_job(key, clip, folder, 0, clip["duration"])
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
            interval = request_range(text, clip["duration"])
            if interval:
                start_job(key, clip, folder, *interval, question=text)
                return view(key, folder)
            messages = history(folder)
            chatting.add(key)
        try:
            latest = next(
                (
                    m
                    for m in reversed(messages)
                    if m.get("kind") in ("analysis", "notice")
                ),
                None,
            )
            run = (
                load(folder / (latest["run"] + ".json"))
                if latest and latest.get("run")
                else None
            )
            at = AT.search(text)
            evidence = []
            if at and re.search(r"speed|fast|slow|velocity|moving|motion", text, re.I):
                time = float(at[1])
                rows = run["samples"] if run else []
                if not rows or not rows[0]["seconds"] <= time <= run["settings"]["end"]:
                    reply = "That time is outside my latest results. Ask me to analyze an interval containing it."
                else:
                    row = min(rows, key=lambda s: abs(s["seconds"] - time))
                    reply = (
                        f"At {row['seconds']:.2f} s, the nearest sampled motion was {row['speed_px_s']:.2f} px/s."
                        if row["speed_px_s"] is not None
                        else "Tracking was unavailable at that point. I left a gap."
                    )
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
                        from agent.tools import make_tools
                        from agent.agent import check_tools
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
PATCH['backend/main.py'] = {
    'old': 'adf2771090a7064068309431ff43cb4095848525e3355f30a437f1729663e4d4',
    'new': '70a3c8d3e0a60669762d7b11c7a70ecb372690f6423ba5f42b960bf383264a79',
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
''',
}
PATCH['frontend/src/Replay.tsx'] = {
    'old': None,
    'new': 'f5114440600bfe674146c1117c4a5f9776aafb6bf9c8d1c910f3d91a4c9dad87',
    'source': r'''import { useEffect, useRef, useState, useMemo } from "react";
import { Download, Play, Pause } from "lucide-react";
import { api } from "./api";
import type { Clip } from "./main";
type Sample = {
  seconds: number;
  speed_px_s: number | null;
  point: [number, number] | null;
  relative_percent: number | null;
};
type Run = {
  settings: { start: number; end: number; camera: string };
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
    const csv =
      "seconds,speed_px_s,relative_percent\n" +
      rows
        .map((r) => [r.seconds, r.speed_px_s, r.relative_percent].join(","))
        .join("\n");
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
    a.download = "motion-" + clip.id.slice(0, 8) + "-" + start + ".csv";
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
          <b>Projected speed</b>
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
    'old': None,
    'new': 'ceea3adbb06a0be069754074074367bf122fabc78163f071c5874eff3f8f79dc',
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
  source?: string;
  evidence?: { name: string; result: string }[];
};
type State = {
  job: null | { state: string; progress: number };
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
                    ? "Motion analysis"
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
                : "Tracking motion · " + job.progress + "%"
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
          {!busy && messages.length === 1 && (
            <div className="ideas">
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
PATCH['frontend/src/conversation.css'] = {
    'old': None,
    'new': 'a22e540a0598a044f792efb376308ccac43e10abd84a69c90de562cdc983df0a',
    'source': r'''body {
  margin: 0;
}
.upload-area .stage {
  padding: 27px 36px;
}
.upload-area .stage h2 {
  margin: 12px 0 4px;
}
.upload-area .actions {
  margin-top: 18px;
}
.upload-area .pool {
  width: 100%;
  pointer-events: none;
}
.openclip {
  display: flex;
  align-items: center;
  gap: 2px;
  font-weight: 600;
  color: #1761bd;
}
.thread {
  min-height: 100dvh;
  display: flex;
  flex-direction: column;
  background: white;
}
.thread header {
  background: #fffffffa;
  position: sticky;
  top: 0;
  z-index: 5;
}
.thread nav {
  gap: 20px;
  max-width: 1040px;
  height: 68px;
}
.back,
.again {
  font-size: 14px;
  color: #165db5;
  flex: none;
  font-weight: 600;
  gap: 6px;
}
.again {
  border: 1px solid #d5e3f5;
  padding: 8px 12px;
  background: #f7faff;
}
.thread button:hover:not(:disabled) {
  background: #edf5ff;
}
.thread button:disabled {
  opacity: 0.57;
  cursor: default;
}
.clipTitle {
  margin-right: auto;
  padding-left: 19px;
  border-left: 1px solid #d9e3ef;
  white-space: nowrap;
  text-overflow: ellipsis;
  overflow: hidden;
  font-weight: 680;
}
.transcript,
.composer {
  max-width: 800px;
  width: 100%;
  padding: 0 22px;
  margin: 0 auto;
}
.transcript {
  flex: 1;
  padding-top: 24px;
  padding-bottom: 10px;
}
.assistant {
  margin-bottom: 22px;
  overflow-wrap: anywhere;
}
.assistantLabel {
  display: flex;
  gap: 8px;
  font-weight: 700;
  align-items: center;
  margin-bottom: 10px;
}
.assistantLabel span {
  display: grid;
  place-items: center;
  background: #1166d9;
  border-radius: 9px;
  width: 29px;
  height: 29px;
  color: white;
}
.assistant p {
  line-height: 1.6;
  white-space: pre-wrap;
  margin: 10px 0;
  color: #1d3756;
}
.assistant summary {
  color: #47678a;
  cursor: pointer;
  font-size: 13px;
}
.fact {
  font-size: 13px;
  background: #f4f8fc;
  padding: 10px;
  border-bottom: 1px solid #e6edf6;
}
.bubble {
  margin: 20px 0 22px auto;
  width: fit-content;
  max-width: 86%;
  background: #edf4ff;
  color: #123868;
  padding: 12px 18px;
  border-radius: 19px 19px 4px 19px;
  overflow-wrap: anywhere;
  white-space: pre-wrap;
}
.replay {
  overflow: hidden;
  border: 1px solid #d7e4f0;
  box-shadow: 0 3px 16px #09296209;
  border-radius: 15px;
}
.movie {
  background: #07192e;
  position: relative;
  display: grid;
  place-items: center;
  cursor: pointer;
}
.picture {
  position: relative;
}
.picture video,
.picture img {
  display: block;
  width: 100%;
  height: 100%;
  max-height: none;
  border-radius: 0;
  object-fit: contain;
}
.raw {
  display: block;
  margin: 8px 0;
  max-height: 36vh;
}
.reticle {
  position: absolute;
  width: 18px;
  height: 18px;
  border-radius: 50%;
  border: 2px solid #79ffe0;
  box-shadow:
    0 0 0 2px #082d3dab,
    inset 0 0 0 2px #082d3dab;
  transform: translate(-50%, -50%);
}
.reading {
  position: absolute;
  right: 12px;
  top: 11px;
  color: white;
  font-weight: 650;
  background: #03192ed9;
  border: 1px solid #ffffff38;
  padding: 5px 10px;
  border-radius: 9px;
  font-variant-numeric: tabular-nums;
}
.transport {
  display: flex;
  align-items: center;
  gap: 11px;
  background: #07192e;
  color: white;
  font-variant-numeric: tabular-nums;
  font-size: 12px;
  white-space: nowrap;
  padding: 3px 16px 4px 7px;
}
.transport input {
  flex: 1;
  min-width: 0;
  accent-color: #48ddca;
  cursor: pointer;
}
.thread .transport button:hover:not(:disabled) {
  background: #263b50;
}
.graph {
  padding: 9px 18px 12px;
}
.statline,
.axis,
.working {
  display: flex;
  align-items: center;
  gap: 10px;
  color: #5a728f;
  font-size: 12px;
}
.statline b {
  color: #17385e;
  font-size: 14px;
}
.statline button {
  margin-left: auto;
  color: #1261ba;
  gap: 5px;
}
.graph svg[role="img"] {
  width: 100%;
  height: 72px;
  cursor: crosshair;
  overflow: visible;
}
.axis {
  justify-content: space-between;
  font-variant-numeric: tabular-nums;
}
.working {
  background: #f3f8ff;
  color: #1260bd;
  border-radius: 12px;
  padding: 16px;
  font-size: 14px;
}
.dock {
  position: sticky;
  bottom: 0;
  background: linear-gradient(#ffffff00, #fff 12px);
  padding: 15px 0 13px;
  z-index: 4;
}
.composer form {
  display: flex;
  align-items: center;
  border-radius: 18px;
  border: 1px solid #c4d5e8;
  box-shadow: 0 3px 16px #102b500d;
  padding: 8px;
  background: white;
}
.composer form:focus-within {
  border-color: #3e88d9;
}
.composer input {
  flex: 1;
  min-width: 0;
  border: none;
  outline: 0;
  padding: 7px;
  color: #163154;
}
.composer form button {
  background: #1265d5;
  color: white;
  border-radius: 12px;
  padding: 9px;
}
.thread .composer form button:hover:not(:disabled) {
  background: #084ca6;
}
.composer small {
  text-align: center;
  margin-top: 7px;
  font-size: 11px;
}
.ideas {
  display: flex;
  gap: 7px;
  flex-wrap: wrap;
  margin: 0 0 10px;
}
.ideas button {
  font-size: 13px;
  padding: 7px 11px;
  color: #115ba8;
  border: 1px solid #d9e5f2;
  border-radius: 18px;
}
@media (max-width: 620px) {
  .upload-area .stage {
    padding: 24px 16px;
  }
  .upload-area .stage h2 {
    font-size: 23px;
  }
  .openclip {
    font-size: 11px;
    gap: 0;
    flex-shrink: 0;
  }
  .thread nav {
    height: 60px;
    gap: 9px;
    padding: 0 10px;
  }
  .clipTitle {
    padding-left: 9px;
    font-size: 13px;
  }
  .clipTitle small {
    font-size: 11px;
  }
  .back,
  .again {
    font-size: 12px;
    gap: 3px;
  }
  .again {
    padding: 6px;
  }
  .transcript,
  .composer {
    padding-left: 12px;
    padding-right: 12px;
  }
  .transcript {
    padding-top: 14px;
  }
  .ideas {
    flex-wrap: nowrap;
    overflow-x: auto;
  }
  .ideas button {
    white-space: nowrap;
    font-size: 12px;
  }
  .statline {
    font-size: 10px;
    gap: 5px;
  }
  .statline b {
    font-size: 12px;
  }
  .statline button {
    padding: 5px;
  }
  .graph {
    padding: 8px 10px;
  }
  .transport {
    gap: 6px;
  }
  .reading {
    font-size: 12px;
  }
  .assistant p {
    font-size: 14px;
  }
  .composer small {
    font-size: 10px;
  }
}
''',
}
PATCH['frontend/src/main.tsx'] = {
    'old': '3b72bbce471563f84106303b3bc1f1b195095307d0e7acaed12e14a54d23bb36',
    'new': '2e86e5a194ed6f5f6d8bb5652caf98d879c813b3e5df9a20f023878d6efa6b0e',
    'source': r'''import { Thread } from "./Thread";
import { api } from "./api";
import { useState, useEffect, useRef } from "react";
import { createRoot } from "react-dom/client";
import {
  Waves,
  Upload,
  ArrowUpRight,
  Trash2,
  Film,
  Search,
  Play,
  Plus,
  BookOpen,
  LoaderCircle,
  ChevronRight,
} from "lucide-react";
import "./style.css";
import "./conversation.css";
export type Clip = {
  id: string;
  name: string;
  fps: number;
  duration: number;
  width: number;
  height: number;
  size: number;
  mode: string;
};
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
  const [clips, setClips] = useState<Clip[]>([]),
    [filter, setFilter] = useState(""),
    [db, setDb] = useState(""),
    [error, setError] = useState("");
  const [drag, setDrag] = useState(false),
    [busy, setBusy] = useState("");
  const [opened, setOpened] = useState<string[]>([]);
  const [selected, setSelected] = useState(location.hash.slice(1));
  const input = useRef<HTMLInputElement>(null);
  useEffect(() => {
    function route() {
      setSelected(location.hash.slice(1));
      window.scrollTo(0, 0);
    }
    window.addEventListener("hashchange", route);
    Promise.all([api<Clip[]>("videos"), api<{ database: string }>("health")])
      .then(([v, h]) => {
        setClips(v);
        setDb(h.database);
      })
      .catch(() =>
        setError("Could not reach SwimAI. Restart the local server."),
      );
    return () => window.removeEventListener("hashchange", route);
  }, []);
  async function add(files: File[]) {
    if (!files.length || busy) return;
    setError("");
    setFilter("");
    const errors: string[] = [];
    for (const [i, f] of files.entries()) {
      setBusy("Saving " + (i + 1) + " of " + files.length);
      try {
        if (!f.size || f.size > 250 * 1048576)
          throw new Error("Choose a nonempty clip up to 250 MiB.");
        const body = new FormData();
        body.append("file", f);
        const clip = await api<Clip>("videos", { method: "POST", body });
        setClips((prev) => [clip, ...prev]);
      } catch (e) {
        errors.push(f.name + " · " + (e as Error).message);
      }
    }
    setBusy("");
    setError(errors.join("\n"));
  }
  async function remove(c: Clip) {
    if (
      !confirm(
        "Delete the saved copy of " +
          c.name +
          " and its analysis and chat history? The original file stays on your computer.",
      )
    )
      return;
    try {
      await api("videos/" + c.id, { method: "DELETE" });
      setClips((prev) => prev.filter((x) => x.id !== c.id));
      setError("");
    } catch (e) {
      setError((e as Error).message);
    }
  }
  useEffect(() => {
    if (!selected)
      api<string[]>("threads")
        .then(setOpened)
        .catch(() => {});
  }, [selected]);
  const clip = clips.find((c) => c.id === selected);
  if (clip) return <Thread key={clip.id} clip={clip} />;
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
          Open a clip to analyze motion and start a conversation.
        </p>
        <section
          className={"drop upload-area " + (drag ? "drag" : "")}
          onDragOver={(e) => {
            e.preventDefault();
            setDrag(true);
          }}
          onDragLeave={() => setDrag(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDrag(false);
            add(Array.from(e.dataTransfer.files));
          }}
        >
          <Pool />
          <input
            hidden
            ref={input}
            type="file"
            multiple
            accept=".mp4,.m4v,.mov,.webm,.avi"
            onChange={(e) => {
              add(Array.from(e.target.files || []));
              e.target.value = "";
            }}
          />
          <div className="stage">
            <div className="eyebrow">
              <Upload size={16} /> VIDEO IMPORT
            </div>
            <h2>Drop swim videos here</h2>
            <p>MP4, MOV, M4V, WebM or AVI · 250 MiB per clip</p>
            <div className="actions">
              <button
                className="primary"
                disabled={!!busy || !db}
                onClick={() => input.current?.click()}
              >
                {busy ? (
                  <LoaderCircle className="spin" size={17} />
                ) : (
                  <Plus size={18} />
                )}
                {busy || "Choose videos"}
              </button>
            </div>
          </div>
        </section>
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
          {!visible.length ? (
            <div className="empty">
              <Film size={28} />
              <strong>
                {clips.length ? "No matching videos" : "No clips yet"}
              </strong>
              <span>
                {clips.length
                  ? "Try another filename."
                  : "Each video gets its own saved chat."}
              </span>
            </div>
          ) : (
            visible.map((c) => (
              <article key={c.id}>
                <button
                  className="row"
                  onClick={() => {
                    location.hash = c.id;
                  }}
                >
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
                  <span>{duration(c.duration)}</span>
                  <span className="openclip">
                    {opened.includes(c.id) ? "Open chat" : "Analyze"}{" "}
                    <ChevronRight size={16} />
                  </span>
                </button>
                <button
                  className="del"
                  aria-label={"Delete " + c.name}
                  onClick={() => remove(c)}
                >
                  <Trash2 size={17} />
                </button>
              </article>
            ))
          )}
        </section>
        <footer>Videos and conversations are stored on this computer.</footer>
      </main>
    </>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
''',
}
PATCH['tests/test_conversations.py'] = {
    'old': None,
    'new': '2005af9ff02a7b679d33c8c1131b0e858486f14b3ae8e9db84bb197e6464fcdd',
    'source': r'''from pathlib import Path
from tempfile import TemporaryDirectory
import time
from threading import Event
from unittest import TestCase
from unittest.mock import patch

from fastapi.testclient import TestClient
from backend.main import create_app
from backend.conversations import request_range
from tests.test_velocity import fixture
from tests.test_agent import stub


class ConversationTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        file = self.root / "source.avi"
        fixture(file, True)
        self.raw = file.read_bytes()

    def upload(self, c, mode="unknown"):
        r = c.post(
            "/api/videos",
            files={"file": ("session.avi", self.raw)},
            data={"mode": mode},
        )
        self.assertEqual(r.status_code, 201)
        return "/api/videos/" + r.json()["id"]

    def wait(self, c, url):
        for _ in range(300):
            info = c.get(url + "/thread").json()
            if not info["job"]:
                return info["messages"]
            time.sleep(0.05)
        self.fail("Worker timed out")

    def test_full_workflow(self):
        with TestClient(create_app(self.root)) as c:
            first = self.upload(c)
            other = self.upload(c)
            self.assertFalse(c.get(first + "/thread").json()["messages"])
            self.assertFalse(c.get(first + "/thread").json()["job"])
            c.post(first + "/open")
            c.post(first + "/open")
            messages = self.wait(c, first)
            self.assertEqual(len(messages), 1)
            self.assertEqual(messages[0]["kind"], "analysis", messages)
            path = "/runs/" + messages[0]["run"]
            run = c.get(first + path).json()
            self.assertGreater(run["usable"], 30)
            self.assertEqual(run["settings"]["camera"], "moving")
            self.assertEqual(c.get(other + path).status_code, 404)
            self.assertEqual(c.get(other + "/thread").json()["messages"], [])
            response = c.post(
                first + "/message", json={"question": "What was my speed at 1 second?"}
            )
            self.assertIn("px/s", response.json()["messages"][-1]["text"])
            with stub(tool_name="clip_info", reply="15 fps.") as calls:
                response = c.post(
                    first + "/message", json={"question": "What's the frame rate?"}
                )
                self.assertEqual(response.json()["messages"][-1]["text"], "15 fps.")
                self.assertIn("speed at 1 second", str(calls[0]["messages"]))
            self.assertEqual(
                c.post(
                    first + "/message", json={"question": "Analyze 1 to 3 seconds"}
                ).status_code,
                200,
            )
            messages = self.wait(c, first)
            newer = c.get(first + "/runs/" + messages[-1]["run"]).json()
            self.assertEqual(newer["settings"]["start"], 1)
            self.assertEqual(newer["settings"]["end"], 3)
            self.assertEqual(c.get(first + path).json(), run)
            self.assertEqual(
                c.post(
                    first + "/message", json={"question": "Analyze 3 to 25 seconds"}
                ).status_code,
                422,
            )
        with TestClient(create_app(self.root)) as c:
            state = c.post(first + "/open").json()
            self.assertEqual(state["messages"], messages)
            self.assertIsNone(state["job"])
            self.assertEqual(c.delete(first).status_code, 204)
            self.assertEqual(c.get(first + "/thread").status_code, 404)
            self.assertFalse((self.root / first.split("/")[-1]).exists())

    def test_busy_delete_and_retry(self):
        gate = Event()

        def blocked(*args):
            gate.wait(4)
            raise ValueError("Tracking impossible")

        with TestClient(create_app(self.root)) as c:
            url = self.upload(c)
            with patch("backend.conversations.scan", side_effect=blocked) as fn:
                c.post(url + "/open")
                c.post(url + "/open?again=true")
                self.assertEqual(c.delete(url).status_code, 409)
                gate.set()
                self.assertEqual(self.wait(c, url)[0]["kind"], "notice")
                self.assertEqual(fn.call_count, 1)
            c.post(url + "/open?again=true")
            self.assertEqual(self.wait(c, url)[-1]["kind"], "analysis")

    def test_flume(self):
        with TestClient(create_app(self.root)) as c:
            url = self.upload(c, "flume")
            c.post(url + "/open")
            message = self.wait(c, url)[0]
            self.assertIn("infinite pool", message["text"])
            self.assertNotIn("run", message)

    def test_interval_syntax(self):
        for s, expected in [
            ("Analyze the last 3 seconds", (5, 8)),
            ("analyze 2–4 s", (2, 4)),
            ("from 0.25s to 2.5s", (0.25, 2.5)),
            ("between 2 and 4 seconds", (2, 4)),
            ("when was I slowest?", None),
        ]:
            self.assertEqual(request_range(s, 8), expected)
''',
}
PATCH['vision/automatic.py'] = {
    'old': None,
    'new': '2080ea71a2ea92f5afc92b77e8d0a0af0ce08cae20e26eed0d89fda699cdd400',
    'source': r'''"""Automatic image motion for a short, single-swimmer shot. No GPU or prompts."""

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


def scan(path: Path, clip, start, end, progress=lambda _: None):
    if clip["mode"] == "flume":
        raise ValueError(
            "This clip is tagged as an infinite pool. Video alone cannot tell me the current speed. I can still answer questions about the recording."
        )
    rate = clip["fps"]
    first = int(np.ceil(start * rate - 1e-6))
    stop = min(int(clip["frames"]), int(np.ceil(end * rate + 1e-6)))
    step = max(1, round(rate / 15), int(np.ceil((stop - first) / 3600)))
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
            gray = cv2.cvtColor(
                cv2.resize(
                    frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
                ),
                cv2.COLOR_BGR2GRAY,
            )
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
    if len(ts) < 6:
        raise ValueError("I need at least six readable frames in this interval.")
    times = np.array(ts)
    points = np.array(points)
    body = np.vstack([[0.0, 0.0], np.diff(points, axis=0)])
    body[np.linalg.norm(body, axis=1) > max(w, h) * 0.091] = np.nan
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
        if np.median(np.linalg.norm(camera[known], axis=1)) > 0.85:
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

        def num(field):
            v = data[field][i]
            return round(float(v), 4) if np.isfinite(v) else None

        rows.append(
            dict(
                seconds=round(t, 5),
                speed_px_s=num("speed_px_s"),
                relative_percent=num("relative_percent") if good == len(ts) else None,
                point=(points[i] / [w, h]).round(5).tolist()
                if np.isfinite(points[i]).all()
                else None,
            )
        )
    return dict(
        settings=dict(start=start, end=end, camera=mode),
        width=w,
        height=h,
        method="automatic contrast tracking",
        usable=good,
        samples=rows,
    )
''',
}
PATCH['frontend/dist/assets/index-C7EoQtyJ.js'] = {
    'old': None,
    'new': '54de0fb571c05696109bdfbc8ca40623f8ebb0b6625d8c57265f9792bd3fa7ba',
    'asset': '''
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
''',
}
PATCH['frontend/dist/assets/index-hu65rL3c.css'] = {
    'old': None,
    'new': 'b7465aafd45a4914965e48f8ac6caf0191335da5953016a5a18596942ad130f2',
    'asset': '''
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
qm7f5qf7Rl6k0ybmZQ81/+B+WGugM=
''',
}
PATCH['frontend/dist/index.html'] = {
    'old': '910c8a5bf121ff753d91c832b762104837756609fb4027457e3ec80f8013ead4',
    'new': '665f9a2859310436b880cb8f9f8248e93221b8da598c6df3d621b5c17b3bae3b',
    'source': r'''<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width,initial-scale=1" />
    <title>SwimAI • Video library</title>
    <script type="module" crossorigin src="/assets/index-C7EoQtyJ.js"></script>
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
