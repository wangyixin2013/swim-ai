import unittest
from unittest.mock import patch
import numpy as np
from physics import ik
from tests.test_swum import sample


class JointSpeedTests(unittest.TestCase):
    def test_held_wrong_position_before_stats(self):
        p = sample()
        p[60:65, 10, 0] -= 170
        p[60:65, 8, 0] -= 170
        log = {}
        with patch.object(ik, "spikes", wraps=ik.spikes) as detect:
            x, obs, bad, short, _ = ik.clean_image(p, 640, 360, 30, log)
        self.assertTrue(log["speed_outlier"][60:65, 10].all())
        self.assertFalse(detect.call_args_list[0].args[1][60:65, 10].any())
        self.assertTrue(short[60:65, 10].all())
        np.testing.assert_allclose(x[60:65, 10, 0], sample()[60:65, 10, 0], atol=0.01)

    def test_permanent_step_with_no_return(self):
        x = np.zeros((60, 17, 2))
        x[25:, 9, 0] = 300
        ok = np.ones(x.shape[:2], bool)
        dropped = ik.speed_outliers(x, ok, np.ones_like(ok, float), 250, 30)
        self.assertTrue(dropped[24, 9] or dropped[25, 9])
        self.assertFalse(dropped[:, :9].any())
        t = np.flatnonzero(~dropped[:, 9])
        self.assertTrue(
            (np.abs(np.diff(x[t, 9, 0])) <= np.diff(t) * 250 * 8 / 30).all()
        )

    def test_fast_realistic_motion_and_gaps(self):
        t = np.arange(95)
        x = np.zeros((len(t), 17, 2))
        x[:, 9, 0] = 60 * np.sin(t * 0.6)
        ok = np.ones(x.shape[:2], bool)
        ok[35:42, 9] = False
        self.assertFalse(
            ik.speed_outliers(x, ok, np.ones_like(ok, float), 250, 30).any()
        )

    def test_frame_rate_and_scale(self):
        x = np.zeros((30, 17, 3))
        x[5, 10, 2] = 50
        good = np.ones(x.shape[:2], bool)
        mask = lambda s, f: ik.speed_outliers(x, good, good.astype(float), s, f)[5, 10]
        self.assertFalse(mask(250, 30))
        self.assertTrue(mask(250, 60))
        self.assertFalse(mask(500, 60))

    def test_all_retained_pairs_respect_cap(self):
        rng = np.random.default_rng(513)
        x = rng.normal(0, 15, (140, 17, 2))
        x[::13] += rng.normal(0, 150, x[::13].shape)
        ok = rng.random(x.shape[:2]) > 0.08
        bad = ik.speed_outliers(x, ok, rng.uniform(0.3, 1, size=ok.shape), 241, 30)
        self.assertFalse((bad & ~ok).any())
        for j, v in enumerate(ik.SPEED_LIMITS):
            idx = np.flatnonzero(ok[:, j] & ~bad[:, j])
            step = ik.norm(np.diff(x[idx, j], axis=0))
            self.assertTrue((step <= v * 241 / 30 * np.diff(idx) + 1e-8).all())
