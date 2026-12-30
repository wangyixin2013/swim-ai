from pathlib import Path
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
            c.post(first + "/open?motion=true")
            c.post(first + "/open?motion=true")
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
                    first + "/message", json={"question": "Analyze motion 1 to 3 seconds"}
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
            state = c.post(first + "/open?motion=true").json()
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
                c.post(url + "/open?motion=true")
                c.post(url + "/open?again=true&motion=true")
                self.assertEqual(c.delete(url).status_code, 409)
                gate.set()
                self.assertEqual(self.wait(c, url)[0]["kind"], "notice")
                self.assertEqual(fn.call_count, 1)
            c.post(url + "/open?again=true&motion=true")
            self.assertEqual(self.wait(c, url)[-1]["kind"], "analysis")

    def test_flume(self):
        with TestClient(create_app(self.root)) as c:
            url = self.upload(c, "flume")
            c.post(url + "/open?motion=true")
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
