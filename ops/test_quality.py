import unittest

from src.retrain import LIMITS, passes


class QualityGateTests(unittest.TestCase):
    def test_boundary_is_inclusive(self):
        self.assertTrue(passes(LIMITS))

    def test_each_metric_is_required(self):
        for name in LIMITS:
            for invalid in [0, 1.1, float("inf"), float("nan")]:
                with self.subTest(name=name, invalid=invalid):
                    self.assertFalse(passes({**LIMITS, name: invalid}))
