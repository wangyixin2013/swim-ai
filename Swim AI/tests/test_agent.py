"""Exercise the real LangChain loop with a local stand-in for the model."""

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
def stub(
    tool_name="speed_summary",
    reply="Lowest observed waist speed was 4.00 px/s at 1.25 s.",
    done_reason="stop",
    call_tool=True,
    skip_first_tool=False,
):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            obj = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(obj)
            msg = {"role": "assistant", "content": ""}
            final = (
                obj["messages"][-1]["role"] == "tool"
                or not call_tool
                or (skip_first_tool and len(requests) == 1)
            )
            if final:
                msg["content"] = reply
            else:
                msg["thinking"] = "Select the requested tool."
                msg["tool_calls"] = [
                    {"function": {"name": tool_name, "arguments": {}}}
                ]
            data = (
                json.dumps(
                    {
                        "model": agent.MODEL,
                        "message": msg,
                        "done": True,
                        "done_reason": done_reason if final else "stop",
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
    def test_greeting_recovers_from_skipped_tool_call(self):
        with stub(
            tool_name="clip_info",
            reply="Hello! I can help with the selected clip.",
            skip_first_tool=True,
        ) as calls:
            result = agent.answer("hi", make_tools(CLIP, RUN))
        self.assertEqual(result["source"], agent.MODEL)
        self.assertEqual(result["evidence"][0]["name"], "clip_info")
        self.assertEqual(len(calls), 3)
        retry_history = calls[1]["messages"]
        self.assertEqual(retry_history[-1]["role"], "system")
        self.assertIn("successful tool call", retry_history[-1]["content"])
        self.assertTrue(any(m["role"] == "user" and m["content"] == "hi" for m in retry_history))
        self.assertEqual(calls[-1]["messages"][-1]["role"], "tool")
        self.assertIn("30 fps", calls[-1]["messages"][-1]["content"])

    def test_evidence_retry_limit_resets_per_question(self):
        with stub(call_tool=False, reply="Hello!") as calls:
            with self.assertLogs("swimai.agent", level="WARNING"):
                for question in ["hi", "hello"]:
                    result = agent.answer(question, make_tools(CLIP, None))
                    self.assertEqual(result["source"], "tools")
        self.assertEqual(len(calls), 4)
        self.assertEqual(len(calls[0]["messages"]), 2)
        self.assertEqual(len(calls[2]["messages"]), 2)

    def test_metadata_preserves_qwen_history_and_token_budget(self):
        with stub(tool_name="clip_info", reply="The frame rate is 30 fps.") as calls:
            result = agent.answer(
                "Use clip_info to tell me the frame rate.", make_tools(CLIP, None)
            )
        self.assertEqual(result["source"], agent.MODEL)
        self.assertEqual(result["answer"], "The frame rate is 30 fps.")
        self.assertEqual(result["evidence"][0]["name"], "clip_info")
        self.assertEqual(len(calls), 2)
        for call in calls:
            self.assertIs(call["think"], True)
            self.assertGreaterEqual(call["options"]["num_predict"], 2048)
        history = calls[1]["messages"]
        self.assertEqual([m["role"] for m in history], ["system", "user", "assistant", "tool"])
        self.assertEqual(history[-2]["thinking"], "Select the requested tool.")
        self.assertEqual(history[-2]["tool_calls"][0]["function"]["name"], "clip_info")
        self.assertIn("30 fps", history[-1]["content"])
        self.assertNotIn("Select the requested tool", str(result))

    def test_truncated_answer_is_not_verified(self):
        with stub(reply="Lowest observed waist speed was", done_reason="length"):
            with self.assertLogs("swimai.agent", level="WARNING") as logs:
                result = agent.answer("When was I slowest?", make_tools(CLIP, RUN))
        self.assertEqual(result["source"], "tools")
        self.assertIn("token limit", result["answer"])
        self.assertIn("done_reason", logs.output[0])
        self.assertNotIn("Select the requested tool", str(logs.output))

    def test_reasoning_only_response_is_not_verified(self):
        with stub(call_tool=False, reply="", done_reason="length"):
            with self.assertLogs("swimai.agent", level="WARNING"):
                result = agent.answer("What is the frame rate?", make_tools(CLIP, None))
        self.assertEqual(result["source"], "tools")
        self.assertIn("token limit", result["answer"])

    def test_answer_without_tool_call_is_not_verified(self):
        with stub(call_tool=False, reply="The frame rate is 30 fps.") as calls:
            with self.assertLogs("swimai.agent", level="WARNING"):
                result = agent.answer("What is the frame rate?", make_tools(CLIP, None))
        self.assertEqual(result["source"], "tools")
        self.assertIn("successful tool call", result["answer"])
        self.assertEqual(len(calls), 2)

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
