"""Small synthetic tests. No video, trained model or native executable is run."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep
from unittest import TestCase
from unittest.mock import patch
import numpy as np
from fastapi.testclient import TestClient
from fastapi import FastAPI
from physics import swum
from backend.conversations import install_conversations

CLIP = {
    "id": "a" * 32,
    "name": "pool.mp4",
    "fps": 30,
    "width": 640,
    "height": 360,
    "frames": 180,
    "duration": 6.0,
    "mode": "fixed",
}


from physics import swim3d, retarget
from agent.pose import direct
from agent.tools import make_tools


def sample():
    t = np.arange(180) / 30 * np.pi
    points = np.array(
        [
            [0, -75],
            [2, -76],
            [-2, -76],
            [5, -70],
            [-5, -70],
            [18, -52],
            [-18, -52],
            [34, -35],
            [-34, -35],
            [42, -15],
            [-42, -15],
            [10, 0],
            [-10, 0],
            [12, 38],
            [-12, 38],
            [15, 78],
            [-15, 78],
        ]
    )
    poses = np.empty((180, 17, 3))
    poses[:, :, :2] = points + [300, 160]
    poses[:, :, 2] = 0.9
    poses[:, 0, 1] += 20 * np.sin(t)
    poses[:, 9:11, 1] += 15 * np.sin(t)[:, None]
    return poses


def fake(name, x, outputs):
    if name.startswith("lifter"):
        return [np.dstack([x, np.zeros(x.shape[:2])]) * 3]
    raise AssertionError("Unexpected network: " + name)


@patch.object(swim3d, "infer", new=fake)
class Integration(TestCase):
    def test_project(self):
        p = sample()
        data = swim3d.reconstruct(p, CLIP, lambda n: None)
        axes, a, info = retarget.fit(p, data, CLIP, 0, 6)
        self.assertAlmostEqual(info["period"], 2, places=1)
        self.assertEqual(a.shape, (len(axes), len(info["keyframes"])))
        check = info["check"]
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            swum.project(out, axes, a, info)
            self.assertLess(info["max_direction_error_deg"], 0.001)
            self.assertIn("flagoutf=\n 2", (out / "analysis_settings.dat").read_text())
            actual = retarget.decode(*retarget.parse(out / "joint_motion.dat"))
            for seg in retarget.LIMBS:
                np.testing.assert_allclose(actual[seg], check[0][seg], atol=1e-6)
            path = out / "joint_motion.dat"
            rows = path.read_text().splitlines()
            k = np.flatnonzero((axes == [18, 1]).all(1))[-1]
            pos = 2 + k * (a.shape[1]+1)
            rows[pos] = str(float(rows[pos])+65)
            path.write_text("\n".join(rows))
            with self.assertRaises(ValueError):
                retarget.verify(out, info, check)

    def test_window_and_rotation(self):
        x = np.arange(36).reshape(6, 3, 2)
        w = swim3d.windows(x)
        np.testing.assert_array_equal(w[:, 13], x)
        np.testing.assert_array_equal(w[0, 0], x[0])
        np.testing.assert_array_equal(w[-1, -1], x[-1])
        x = np.array([[1.0, 0.0, 0.0]])
        np.testing.assert_allclose(retarget.rotate(x, 3, 90), [[0, 1, 0]], atol=1e-8)
        for goal in [np.array([[0.0, 0.0, 1.0]]), -x]:
            y = x.copy()
            for k, row in enumerate(retarget.swing_rows(x, goal)):
                y = retarget.rotate(y, k % 3 + 1, row)
            np.testing.assert_allclose(y, goal, atol=1e-8)

    def test_ten_cycles(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "Output_data"
            out.mkdir()
            header = "# header\n" * 5 + "# 2.0\n# 0.75\n# s\n# unit\n"
            for name, offset in (("velocity_x", 1), ("force_x_000whole_body", 0)):
                path = out / (name + ".dat")
                path.write_text(
                    header + "".join(f"{(i + offset) / 72} -2\n" for i in range(720))
                )
            (out / "direction.dat").write_text(header + "1 240\n2 180\n")
            result = swum.results(out)
            self.assertIn("caution", result)
            self.assertEqual(result["mean"], 1.5)
            self.assertEqual(len(result["cycles"]), 10)
            rows = (out.parent / "cycles.csv").read_text().splitlines()
            self.assertEqual(len(rows), 721)
            self.assertEqual(float(rows[1].split(",")[4]), 0.0)
            self.assertAlmostEqual(float(rows[1].split(",")[2]), 2 / 72)
            path.write_text(header + "0 1\n0.1 2\n")
            with self.assertRaises(ValueError):
                swum.results(out)

    def test_no_template_only_result(self):
        with self.assertRaises(ValueError):
            swim3d.reconstruct(np.zeros((180, 17, 3)), CLIP, lambda n: None)

    def test_api(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            folder = base / CLIP["id"]
            folder.mkdir()
            np.savez(folder / "pose17-v1.npz", poses=sample(), provider="test")
            app = FastAPI()
            install_conversations(app, lambda key: CLIP, base, None)
            url = "/api/videos/" + CLIP["id"]
            with (
                TestClient(app) as client,
                patch.object(
                    swum,
                    "simulate",
                    return_value={"mean": 1.0, "velocity": [1.0], "net_force": [0.0]},
                ),
            ):
                res = client.post(url + "/open")
                self.assertEqual(res.status_code, 200)
                for _ in range(150):
                    state = client.get(url + "/thread").json()
                    if not state["job"]:
                        break
                    sleep(0.02)
                obj = state["messages"][-1]["swum"]
                self.assertTrue(obj["cached"])
                self.assertEqual(obj["result"]["mean"], 1)
                path = url + "/swum/" + obj["key"] + "/"
                self.assertEqual(client.get(path + "project.zip").content[:2], b"PK")
                self.assertEqual(len(client.get(path + "skeleton.json").json()[0]), 17)
                self.assertEqual(
                    len(client.get(path + "pose17.csv").text.splitlines()), 181
                )
                self.assertEqual(client.get(path + "engine.log").status_code, 404)

                first = client.get(path + "pose3d.json").json()["xyz"][0]
                np.testing.assert_allclose(np.mean(first[11:13], axis=0), 0, atol=1e-5)
                repairs = client.get(path + "repairs.csv")
                self.assertEqual(len(repairs.text.splitlines()), 17 * 180 + 1)
                self.assertIn(
                    "Frame 102",
                    direct("Which joints did you repair at frame 102?", folder, 30)[1],
                )
                self.assertEqual(obj["pipeline"], "direct-ik-v3")
                self.assertEqual(client.get(path + "smpl.csv").status_code, 404)
                self.assertEqual(
                    client.get(path + "rotation_check.csv").status_code, 200
                )
                for file in ("joints3d.csv", "angles3d.csv"):
                    self.assertEqual(
                        len(client.get(path + file).text.splitlines()), 181
                    )
                report = client.post(
                    url + "/message", json={"question": "Knee angles at frame 25"}
                ).json()
                self.assertIn("Frame 25", report["messages"][-1]["text"])
                self.assertIn("cycles/min", direct("Stroke rate", folder, 30)[1])
                tools = {t.name: t for t in make_tools(CLIP, None, folder)}
                self.assertIn("Frame 12", tools["joint_repairs"].invoke({"frame": 12}))
                self.assertIn("Frame 12", tools["pose_at_frame"].invoke({"frame": 12}))
                self.assertIn("simulated", tools["simulation_summary"].invoke({}))
                self.assertIn(
                    "Use frame", tools["pose_at_frame"].invoke({"frame": 180})
                )
                self.assertIsNone(client.post(url + "/open").json()["job"])

    def test_inference_failure(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            np.savez(folder / "pose17-v1.npz", poses=sample(), provider="test")
            with (
                patch.object(
                    swim3d, "infer", side_effect=ValueError("missing weights")
                ),
                patch.object(swum, "simulate") as solver,
            ):
                obj = swum.run(folder, None, CLIP, 0, 6, lambda n: None)
                self.assertIn("missing weights", obj["warning"])
                self.assertNotIn("fit", obj)
                solver.assert_not_called()

    def test_output_scaling(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "velocity_x.dat"
            path.write_text(
                "# header\n" * 5 + "# 2.0\n# 0.75\n# s\n# m/s\n 0 2\n 1 4\n"
            )
            np.testing.assert_allclose(swum.read_series(path)[1], [1.5, 3.0])

    def test_all_heatmaps_and_original_waist_order(self):
        from types import SimpleNamespace
        from vision.waist import detect, HipTracker

        heat = np.zeros((1, 17, 64, 48), np.float32)
        for joint in range(17):
            heat[0, joint, 27, 12 + joint] = 0.8
        net = SimpleNamespace(
            get_inputs=lambda: [SimpleNamespace(name="pixels")],
            run=lambda *args: [heat],
        )
        image = np.zeros((256, 192, 3), np.uint8)
        pts = detect(image, net)
        self.assertEqual(pts.shape, (17, 3))
        np.testing.assert_allclose(pts[:, 0], np.arange(12, 29) * 4)
        with patch.object(HipTracker, "predict", return_value=pts):
            np.testing.assert_allclose(HipTracker().update(image), [94, 108])
