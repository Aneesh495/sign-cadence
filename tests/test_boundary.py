import unittest
import numpy as np
from cadence.boundary import refine
from cadence.beam import Hit


class Boundary(unittest.TestCase):
    def test_gap(self):
        clock = [(0, 50, "clear"), (50, 100, "clear"), (200, 250, "clear")]
        features = np.ones((3, 1))
        hits = refine([Hit(1, 0, 50, 1)], clock, features, np.array([1, 0]))
        self.assertEqual(hits[0].end, 100)
        clock[1] = (50, 100, "occluded")
        hits = refine([Hit(1, 0, 50, 1)], clock, features, np.array([1, 0]))
        self.assertEqual(hits[0].end, 50)
