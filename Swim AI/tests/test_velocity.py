import tempfile
from pathlib import Path
import unittest

import cv2
import numpy as np
from fastapi.testclient import TestClient

from backend.main import create_app


def fixture(path, moving):
    # A marker advances 4 px/frame through the scene. The camera pans 2 px/frame.
    rng = np.random.default_rng(17)
    texture = rng.integers(25, 210, (300, 820), dtype=np.uint8)
    marker = rng.integers(0, 255, (64, 90), dtype=np.uint8)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 15, (640, 300))
    for k in range(60):
        camera = 2 * k if moving else 0
        frame = cv2.cvtColor(texture[:, camera : camera + 640], cv2.COLOR_GRAY2BGR)
        frame[:165] = (85, 42, 18)
        x = 70 + 4 * k - camera
        frame[45:109, x : x + 90] = cv2.applyColorMap(marker, cv2.COLORMAP_OCEAN)
        writer.write(frame)
    writer.release()


class MotionTests(unittest.TestCase):
    settings = {"camera": "fixed", "torso": [0.12, 0.17, 0.113, 0.17]}

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.client = TestClient(create_app(self.root / "data"))
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)

    def upload(self, mode):
        path = self.root / "test.avi"
        fixture(path, mode == "moving")
        r = self.client.post(
            "/api/videos",
            files={"file": ("test.avi", path.read_bytes())},
            data={"mode": mode},
        )
        self.assertEqual(r.status_code, 201)
        self.url = "/api/videos/" + r.json()["id"]
        return self.url + "/velocity"

    def test_fixed(self):
        url = self.upload("unknown")
        c = self.client
        self.assertIsNone(c.get(url).json())
        self.assertEqual(c.get(url + ".csv").status_code, 404)
        self.assertEqual(
            c.get(self.url + "/frame?seconds=0").headers["content-type"], "image/jpeg"
        )
        r = c.post(url, json=self.settings)
        self.assertEqual(r.status_code, 200, r.text[:200])
        data = r.json()
        self.assertEqual(data["usable"], 60)
        self.assertAlmostEqual(
            np.mean([s["speed_px_s"] for s in data["samples"]]), 60, delta=1.0
        )
        self.assertEqual(len(c.get(url + ".csv").text.splitlines()), 61)
        with TestClient(create_app(self.root / "data")) as second:
            self.assertEqual(second.get(url).json(), data)
        self.assertEqual(c.delete(self.url).status_code, 204)
        self.assertEqual(c.get(url).status_code, 404)

    def test_moving(self):
        url = self.upload("moving")
        options = dict(
            self.settings,
            camera="moving",
            band=[0.02, 0.65, 0.95, 0.32],
            start=0.2,
            seconds=2,
        )
        r = self.client.post(url, json=options)
        self.assertEqual(r.status_code, 200, r.text[:200])
        samples = r.json()["samples"]
        self.assertEqual(len(samples), 30)
        self.assertAlmostEqual(
            np.mean([s["speed_px_s"] for s in samples]), 60, delta=1.5
        )
        self.assertAlmostEqual(
            np.mean([s["relative_percent"] for s in samples]), 100, delta=1.5
        )
        self.assertAlmostEqual(samples[0]["seconds"], 0.2, places=4)
        self.assertEqual(
            self.client.post(
                url, json=dict(options, band=[0.02, 0.004, 0.8, 0.10])
            ).status_code,
            422,
        )
        self.assertEqual(self.client.get(url).json(), r.json())

    def test_rejections(self):
        url = self.upload("fixed")
        for overrides in [
            dict(torso=[1, 1, 0.5, 0.5]),
            dict(torso=[0.1, 0.1, 0, 0]),
            dict(camera="moving"),
            dict(start=5),
            dict(seconds=20),
            dict(camera="unknown"),
            dict(start=-1),
        ]:
            self.assertEqual(
                self.client.post(url, json={**self.settings, **overrides}).status_code,
                422,
            )
        self.assertEqual(
            self.client.get(self.url + "/frame?seconds=60").status_code, 422
        )
        self.assertEqual(
            self.client.post(self.upload("flume"), json=self.settings).status_code, 422
        )
