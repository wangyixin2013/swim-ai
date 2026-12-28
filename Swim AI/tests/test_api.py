import tempfile
from pathlib import Path
import unittest
import cv2
import numpy as np
from fastapi.testclient import TestClient
from backend.main import create_app


class ApiTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "storage"
        self.source = Path(tmp.name) / "fixture.avi"
        writer = cv2.VideoWriter(
            str(self.source), cv2.VideoWriter_fourcc(*"MJPG"), 20, (160, 120)
        )
        for k in range(20):
            image = np.zeros((120, 160, 3), np.uint8)
            if k > 1:
                image[:] = (240, 122, 25)
                cv2.circle(image, (k * 4, 60), 10, (0, 210, 210), -1)
            writer.write(image)
        writer.release()

    def client(self):
        return TestClient(create_app(self.root))

    def test_round_trip(self):
        raw = self.source.read_bytes()
        with self.client() as c:
            self.assertEqual(c.get("/api/videos").json(), [])
            self.assertEqual(c.get("/api/health").json()["database"], "sqlite")
            r = c.post(
                "/api/videos",
                files={"file": ("../../test.avi", raw)},
                data={"mode": "flume"},
            )
            self.assertEqual(r.status_code, 201, r.text)
            row = r.json()
            self.assertEqual(
                (row["name"], row["frames"], row["width"], row["height"], row["mode"]),
                ("test.avi", 20, 160, 120, "flume"),
            )
            url = "/api/videos/" + row["id"]
        with self.client() as c:
            self.assertEqual(c.get("/api/videos").json(), [row])
            self.assertEqual(c.get(url).json(), row)
            self.assertEqual(c.get(url + "/media").content, raw)
            self.assertEqual(
                c.get(url + "/preview").headers["content-type"], "image/jpeg"
            )
            self.assertEqual(c.delete(url).status_code, 204)
            self.assertEqual(c.get(url).status_code, 404)
            self.assertFalse((self.root / row["id"]).exists())
            self.assertTrue(self.source.exists())

    def test_reject_bad_inputs(self):
        with self.client() as c:
            for name, payload, status in [
                ("bad.mp4", b"test", 422),
                ("bad.exe", b"data", 415),
                ("empty.mov", b"", 422),
            ]:
                self.assertEqual(
                    c.post("/api/videos", files={"file": (name, payload)}).status_code,
                    status,
                )
            self.assertEqual(
                c.post(
                    "/api/videos",
                    files={"file": ("a.avi", self.source.read_bytes())},
                    data={"mode": "invalid"},
                ).status_code,
                422,
            )
            self.assertEqual(c.get("/api/videos").json(), [])
            self.assertFalse(any(p.is_dir() for p in self.root.iterdir()))
