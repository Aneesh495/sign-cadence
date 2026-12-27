import unittest
from types import SimpleNamespace
import numpy as np
from cadence.vision import geometry, SIZE


class Geometry(unittest.TestCase):
    def test_side(self):
        def p(x, y):
            return SimpleNamespace(x=x, y=y, z=0, visibility=1)

        pose = [p(0.5, 0.4)] * 33
        pose[11], pose[12] = p(0.7, 0.4), p(0.3, 0.4)
        pose[15], pose[16] = p(0.6, 0.6), p(0.4, 0.6)
        face = [p(0.5, 0.2)] * 468
        left = np.tile([0.6, 0.6, 0], (21, 1))
        right = np.tile([0.4, 0.6, 0], (21, 1))
        obs = geometry(pose, face, [right, left])
        self.assertEqual(obs.quality, "clear")
        self.assertEqual(obs.vector.size, SIZE)
        np.testing.assert_allclose(obs.vector, geometry(pose, face, [left, right]).vector)
        self.assertEqual(geometry(pose, face, [right]).quality, "missing-hand")
        self.assertEqual(geometry([], face, []).quality, "out-of-frame")
