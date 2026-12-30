"""Selected-clip API. The model cannot choose a file, a URL or another video."""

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
        return agent, make_tools(clip, active, directory / clip["id"])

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
