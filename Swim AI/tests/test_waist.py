from pathlib import Path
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
            client.post(url + "/open?motion=true")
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
                    url + "/message", json={"question": "Analyze motion from 1 to 3 seconds"}
                )
                case.wait(client, url)
                self.assertEqual(fn.call_args.args[-1], "waist")
                client.post(url + "/message", json={"question": "Track contrast"})
                case.wait(client, url)
                self.assertEqual(fn.call_args.args[-1], "contrast")
