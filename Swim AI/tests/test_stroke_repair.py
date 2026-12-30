"""CPU tests using generated joint positions. No video or model files required."""

import unittest
import numpy as np
from physics import stroke_repair as sr, ik


def motion(lengths=(60, 50, 60, 50, 60, 50), fps=30):
    phase = np.concatenate([np.arange(n) / n for n in lengths])
    theta = 2 * np.pi * phase
    x = np.zeros((len(theta), 17, 2))
    x[:, 5:7, 1] = (-40 + 20 * np.cos(theta))[:, None]
    x[:, 5:7, 0] = (60 + 8 * np.sin(theta))[:, None]
    x[:, 7:11, 0] = (60 + 30 * np.sin(theta) + 10 * np.sin(2 * theta))[:, None]
    x[:, 7:11, 1] = (20 * np.cos(theta) + 8 * np.sin(3 * theta))[:, None]
    return x, np.ones(x.shape[:2], bool), fps


class StrokeRepairTests(unittest.TestCase):
    def test_unequal_cycles_and_pan(self):
        for rate in (24, 30, 60):
            x, mask, fps = motion(
                tuple(round(n * rate / 30) for n in (60, 50, 60, 50, 60, 50)), rate
            )
            phase, refs, warp = sr.alignment(x, mask, fps, 150)
            mid = round(140 * rate / 30)
            self.assertAlmostEqual(phase[mid], 0.5, delta=0.035)
            self.assertAlmostEqual(refs[mid, 0], 85 * rate / 30, delta=1.0)
            pan = x + np.arange(len(x))[:, None, None] * [1.5, -0.8]
            pan[:, 7:11] += 1000
            check = sr.alignment(pan, mask, fps, 150)
            np.testing.assert_allclose(check[1], refs, atol=1e-6)
            self.assertTrue((refs < np.arange(len(x))[:, None]).all())

    def test_warp_respects_endpoints_and_order(self):
        u = np.linspace(0, 1, 41)

        def trace(t):
            return np.c_[np.sin(2 * np.pi * t), np.cos(2 * np.pi * t)]

        v = u + 0.11 * np.sin(np.pi * u)
        match, active, err = sr.warp(trace(v), trace(u))
        self.assertTrue(active)
        self.assertEqual((match[0], match[-1]), (0, 40))
        self.assertTrue(np.all(np.diff(match) > 0))
        self.assertLess(err, np.mean((trace(v) - trace(u)) ** 2))
        self.assertFalse(sr.warp(trace(u), trace(u))[1])

    def test_unreliable_torso_and_short_clips(self):
        x, m, fps = motion()
        m[:, 5] = False
        self.assertTrue((sr.alignment(x, m, fps, 150)[1] < 0).all())
        m[:] = True
        self.assertTrue((sr.alignment(x[:30], m[:30], fps, 150)[1] < 0).all())
        self.assertTrue((sr.alignment(x * 0, m, fps, 150)[1] < 0).all())

    def test_does_not_peek_at_hidden_values(self):
        x, m, fps = motion()
        phase = sr.alignment(x, m, fps, 150)
        t = np.array([133, 190, 246])
        j = np.array([7, 8, 10])
        for k in range(len(t)):
            a, b = t[k : k + 1], j[k : k + 1]
            original = sr.features(x, m, phase, a, b, 5)
            altered = x.copy()
            altered[a[0] : a[0] + 5, b[0]] = 5000
            blind = sr.features(altered, m, phase, a, b, 5)
            np.testing.assert_allclose(blind[1], original[1])
            np.testing.assert_allclose(blind[0], original[0])

    def test_model_selection_and_repair(self):
        x, m, fps = motion()
        x += 200
        conf = m.astype(float)
        conf[141:146, [7, 9]] = 0
        conf[:5, 9] = 0
        conf[215:240, 10] = 0
        obs = conf > 0
        updated, short, log = sr.refine(
            x,
            np.zeros((len(x), 2)),
            obs,
            np.zeros_like(m),
            conf,
            fps,
            150,
            ik.SPEED_LIMITS,
            ik.bridge,
            (500, 500),
        )
        self.assertTrue(np.isfinite(updated).all())
        self.assertTrue(short[141:146, 9].all())
        self.assertFalse(short[215:240, 10].any())
        self.assertFalse(short[:5, 9].any())
        self.assertFalse((log["ridge_used"] & ~short).any())
        self.assertTrue(log["ridge_used"].any())
        np.testing.assert_allclose(updated[obs], x[obs])
        for j in (7, 9):
            self.assertTrue(
                (
                    np.linalg.norm(np.diff(updated[140:147, j], axis=0), axis=1)
                    <= ik.SPEED_LIMITS[j] * 150 / fps + 1e-6
                ).all()
            )

    def test_no_improvement_keeps_linear(self):
        x, m, fps = motion()
        x[:, 7:11] = 10
        align = sr.alignment(x, m, fps, 150)
        self.assertEqual(sr.choose(x, m, m.astype(float), [align]), -1)
