import unittest
import numpy as np
from cadence.beam import Beam
from cadence.errors import Fault


class Search(unittest.TestCase):
    def test_repetition(self):
        beam = Beam()
        for i, score in enumerate(([0, 9], [0, 9], [9, 0], [0, 9])):
            hits = beam.push(np.array(score), i * 50, i * 50 + 50)
        self.assertEqual([(h.symbol, h.start, h.end) for h in hits], [(1, 0, 100), (1, 150, 200)])
        self.assertGreater(beam.confidence(), 0.98)
        with self.assertRaises(Fault):
            beam.push(np.array([0, 2]), 190, 210)

    def test_mass(self):
        beam = Beam(12)
        for i in range(3):
            hits = beam.push(np.array([0.0, 0.0]), i, i + 1)
        self.assertEqual(len(hits), 1)
        self.assertAlmostEqual(beam.confidence(), 6 / 8)
