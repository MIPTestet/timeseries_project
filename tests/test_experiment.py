import unittest

import numpy as np

from tsad.data import LENGTHS, order_for, sample
from tsad.experiment import run
from tsad.metrics import adjust, counts, detection_delays, f1, intervals


class TestMetrics(unittest.TestCase):
    def test_strict_cutoff(self):
        y = np.ones(10, dtype=bool)
        alarm = np.arange(10) == 9
        self.assertAlmostEqual(f1(y, alarm), 2 / 11)
        self.assertEqual(f1(y, adjust(y, alarm)), 1.0)
        np.testing.assert_array_equal(adjust(y, alarm, 10), alarm)
        self.assertEqual(alarm.sum(), 1)

    def test_missed_event_and_false_alarm(self):
        y = np.array([1, 1, 0, 0, 1, 1], bool)
        alarm = np.array([0, 0, 1, 0, 0, 1], bool)
        self.assertEqual(intervals(y), [(0, 2), (4, 6)])
        self.assertEqual(detection_delays(intervals(y), alarm), [1])
        np.testing.assert_array_equal(adjust(y, alarm), [0, 0, 1, 0, 1, 1])
        np.testing.assert_array_equal(adjust(y, alarm, 100), alarm)

    def test_no_events(self):
        y = np.zeros(3, dtype=bool)
        self.assertEqual(intervals(y), [])
        self.assertEqual(f1(y, y), 0.0)

    def test_first_alarm_per_event(self):
        y = np.tile(np.r_[np.ones(10, bool), False], 3)
        alarm = np.zeros_like(y)
        alarm[[9, 14, 16, 21]] = True
        self.assertEqual(detection_delays(intervals(y), alarm), [9, 3])

    def test_pairing(self):
        _, y, alarms = sample(0)
        for length in LENGTHS:
            idx = order_for(length)
            np.testing.assert_array_equal(np.sort(idx), np.arange(y.size))
            self.assertEqual(len(intervals(y[idx])), 5000 // length)
            for raw in alarms.values():
                self.assertEqual(counts(y, raw), counts(y[idx], raw[idx]))

    def test_scores(self):
        rows = run(1)
        self.assertEqual(len(rows), 46)
        for model in ("random", "threshold"):
            scores = [r["f1"] for r in rows if r["L"] == 500 and r["model"] == model]
            self.assertTrue(np.all(np.diff(scores) <= 0))
            single = [r["f1"] for r in rows if r["L"] == 1 and r["model"] == model]
            self.assertEqual(single[0], single[1])
