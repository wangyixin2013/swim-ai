import unittest

import numpy as np

from vision.strokelab.rows import floor_motion, phase_steps, relative_speed


class RowTests(unittest.TestCase):
    def test_known_shift(self):
        offsets = np.arange(12).reshape(1, 3, 4)
        u = np.exp(2j * np.pi * (np.arange(6)[:, None, None] * 0.18 + offsets * 0.29))
        shift, agreement = phase_steps(u)
        np.testing.assert_allclose(shift, 0.18)
        np.testing.assert_allclose(agreement, 1.0)

    def test_no_tile_signal(self):
        with self.assertRaisesRegex(ValueError, "Floor motion uncertain"):
            floor_motion(np.zeros((3, 634, 282, 3), np.uint8))

    def test_constant_speed_in_rows(self):
        t = np.arange(60) / 15
        np.testing.assert_allclose(relative_speed(t, 3 * t), 100)

    def test_still_marker(self):
        with self.assertRaises(ValueError):
            relative_speed(np.arange(60) / 15, np.zeros(60))
