import unittest
import numpy as np
from unittest.mock import patch
from physics import ik, swim3d
from tests.test_swum import sample, CLIP, fake


class TestIK(unittest.TestCase):
    def test_each_joint_can_be_removed_in_isolation(self):
        for j in range(17):
            p = sample()
            original = p.copy()
            p[72, j, 0] += 180
            xy, good, bad, short, _ = ik.clean_image(p, 640, 360, 30)
            self.assertTrue(bad[72, j] and short[72, j], j)
            self.assertEqual(bad.sum(), 1, j)
            self.assertTrue(np.isfinite(xy).all())
            np.testing.assert_allclose(xy[72, j], original[72, j, :2], atol=0.2)

    def test_multi_frame_spike(self):
        p = sample()
        p[41:44, 16, 0] += 190
        xy, ok, bad, short, _ = ik.clean_image(p, 640, 360, 30)
        self.assertTrue(bad[41:44, 16].all())
        self.assertTrue(short[41:44, 16].all())
        self.assertFalse(short[:, 15].any())

    def test_bounded_gaps(self):
        p = sample()
        p[:4, 11, 2] = 0
        p[-3:, 14, 2] = 0
        p[60:81, 10, 2] = 0.12
        p[40:42, 6, :2] = np.nan
        xy, ok, bad, short, _ = ik.clean_image(p, 640, 360, 30)
        self.assertEqual(short.sum(), 2)
        self.assertTrue(short[40:42, 6].all())
        self.assertFalse(ok[60:81, 10].any())
        self.assertTrue(np.isfinite(xy).all())

    def test_pan_is_not_a_spike(self):
        p = sample()
        p[70:73, :, 0] += 80
        self.assertFalse(ik.clean_image(p, 640, 360, 30)[2].any())

    def test_temporal_3d_outlier(self):
        x = np.zeros((60, 17, 3))
        x[20, 16, 2] = 3
        mask = ik.spikes(x, np.ones((60, 17), bool), 0.16, 30)
        self.assertEqual(mask.sum(), 1)
        self.assertTrue(mask[20, 16])

    def test_full_collapse(self):
        def network(name, x, outputs):
            y = fake(name, x, outputs)
            if name.startswith("lifter"):
                y[0][62] *= 0.001
            return y

        with patch.object(swim3d, "infer", side_effect=network):
            data = swim3d.reconstruct(sample(), CLIP, lambda n: None)
        xyz = data["xyz"]
        self.assertTrue(data["collapse"][62] and data["review"][62])
        self.assertTrue(np.isfinite(xyz).all())
        self.assertFalse(data["prior_valid"][62].any())
        for j, length in zip(ik.JOINTS, ik.LENGTHS[7:]):
            np.testing.assert_allclose(
                ik.norm(xyz[:, j] - xyz[:, ik.PARENT[j]]), length, atol=1e-6
            )
        self.assertTrue((data["angles"] <= [155.001, 155.001, 160.001, 160.001]).all())
        np.testing.assert_allclose(xyz[:, 11:13].mean(1), 0, atol=1e-8)

    def test_impossible_input(self):
        p = sample()
        p[:, 16, 2] = 0
        with self.assertRaises(ValueError):
            ik.clean_image(p, 640, 360, 30)
