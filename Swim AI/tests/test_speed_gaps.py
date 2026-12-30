from unittest import TestCase
from vision.speed_gaps import fill_waist_speeds


def waist(values, dt=0.05):
    rows = [{"seconds": i * dt, "speed_px_s": v} for i, v in enumerate(values)]
    return {"settings": {"target": "waist"}, "samples": rows}


class SpeedGapTests(TestCase):
    def test_interpolate_internal_only(self):
        run = waist([None, -2, 100, -4, None, 160, 100, None])
        fill_waist_speeds(run)
        rows = run["samples"]
        self.assertEqual(
            [s["speed_px_s"] for s in rows], [None, None, 100, 120, 140, 160, 100, None]
        )
        self.assertEqual(rows[3]["raw_speed_px_s"], -4)
        self.assertEqual(rows[4]["speed_source"], "linear")
        self.assertEqual(run["speed_cleanup"]["filled"], 2)
        self.assertEqual(run["usable"], 5)

    def test_proximity_does_not_cascade(self):
        run = waist([100] * 5 + [None, 100, 100, 9, 8, 100, 100, 100, 100])
        fill_waist_speeds(run)
        self.assertEqual(run["samples"][8]["speed_source"], "linear")
        self.assertEqual(run["samples"][9]["speed_px_s"], 8)

    def test_long_gap_and_exact_cutoff(self):
        run = waist([100] * 5 + [None] * 4 + [10, 100, 100, 100])
        fill_waist_speeds(run)
        self.assertEqual(run["speed_cleanup"]["filled"], 0)
        self.assertEqual(run["samples"][9]["speed_px_s"], 10)

    def test_repeat_and_other_modes(self):
        run = waist([100, None, 140])
        fill_waist_speeds(run)
        fill_waist_speeds(run)
        self.assertIsNone(run["samples"][1]["raw_speed_px_s"])
        self.assertEqual(run["samples"][1]["speed_px_s"], 120)
        run = waist([100, None, 140])
        run["settings"]["target"] = "contrast"
        fill_waist_speeds(run)
        self.assertIsNone(run["samples"][1]["speed_px_s"])
