import unittest

import numpy as np

from vision.strokelab.motion import calculate


class MotionTests(unittest.TestCase):
    def setUp(self):
        self.time = np.arange(61) / 30
        t = self.time
        self.xy = np.zeros((len(t), 24, 2))
        self.xy[:, :12, 0] = -70 * t[:, None]
        self.visible = np.ones((len(t), 24), bool)

    def test_follow_camera_and_outlier(self):
        self.xy[:, :, 0] += self.time[:, None] * 65
        self.xy[:, :, 1] += 50 * np.sin(self.time[:, None] * 5)
        self.xy[:, 0, 0] = 1000 * self.time
        result = calculate(self.time, self.xy, self.visible, 12)
        np.testing.assert_allclose(result["speed_px_s"], 70)
        np.testing.assert_allclose(result["relative_percent"], 100)

    def test_acceleration(self):
        self.xy[:, :12, 0] -= 10 * self.time[:, None] ** 2
        result = calculate(self.time, self.xy, self.visible, 12)
        np.testing.assert_allclose(
            result["speed_px_s"][8:-8], 70 + 20 * self.time[8:-8]
        )

    def test_lost_reference(self):
        self.visible[30, 12:] = False
        result = calculate(self.time, self.xy, self.visible, 12)
        self.assertTrue(np.isnan(result["relative_percent"]).all())
        self.assertTrue(np.isnan(result["speed_px_s"][30]))
        self.assertAlmostEqual(result["speed_px_s"][40], 70)

    def test_no_swimmer_motion(self):
        self.xy[:] = self.time[:, None, None] * 100
        self.assertTrue(
            np.isnan(
                calculate(self.time, self.xy, self.visible, 12)["speed_px_s"]
            ).all()
        )


if __name__ == "__main__":
    unittest.main()
