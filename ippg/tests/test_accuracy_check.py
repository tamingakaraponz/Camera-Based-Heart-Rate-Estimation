import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import accuracy_check as ac  # noqa: E402


class AccuracyCheckTests(unittest.TestCase):
    def test_summarise_counts_within_limits(self):
        rows = [{"error": e} for e in (0.0, 2.9, 3.0, 5.0, 5.1)]
        s = ac.summarise(rows)
        self.assertEqual(s["n"], 5)
        self.assertAlmostEqual(s["within5"], 80.0)
        self.assertAlmostEqual(s["within3"], 60.0)
        self.assertAlmostEqual(s["mae"], 16.0 / 5)

    def test_summarise_empty(self):
        self.assertEqual(ac.summarise([])["n"], 0)

    def test_shown_view_drops_poor(self):
        rows = [{"subject": 5, "error": 1.0, "display_error": 1.0, "quality": "good"},
                {"subject": 5, "error": 9.0, "display_error": 9.0, "quality": "poor"}]
        r = ac.report(rows, (5,))
        self.assertEqual(r["shown"]["n"], 1)
        self.assertAlmostEqual(r["shown_pct"], 50.0)
        self.assertAlmostEqual(r["raw"]["within5"], 50.0)

    def test_held_out_refused(self):
        for n in (3, 4, 9, 10, 11, 17, 20, 23, 25):
            with self.assertRaises(ValueError):
                ac.replay_subject(n, 8.0, 8, False, 0.6)

    def test_dev_and_forbidden_do_not_overlap(self):
        self.assertFalse(ac.FORBIDDEN & set(ac.DEV_SUBJECTS))


if __name__ == "__main__":
    unittest.main()
