import unittest
import numpy as np
from cadence.isolated import describe, quality
from cadence.vision import SIZE
from cadence.gesture import describe_motion


class DescriptorTest(unittest.TestCase):
    def test_mirror(self):
        x = np.zeros((12, SIZE))
        x[:, -4:] = [1, 1, 1, 0]
        x[:, 12:15] = [0.5, 0.2, 0.1]
        x[:, 15:18] = [-0.5, 1.0, 0.1]
        x[:, 63:66] = [0.6, 0.2, 0.1]
        x[:, 63 + 27 : 63 + 30] = [0.6, 0, 0.1]
        y = x.copy()
        for a, b in [(0, 3), (6, 9), (12, 15), (18, 21)]:
            y[:, a : a + 3] = x[:, b : b + 3]
            y[:, b : b + 3] = x[:, a : a + 3]
        y[:, 63:126] = 0
        y[:, 126:189] = x[:, 63:126]
        y[:, :189:3] *= -1
        y[:, -2:] = [0, 1]
        np.testing.assert_allclose(describe(x).features, describe(y).features)
        np.testing.assert_allclose(describe_motion(x).features, describe_motion(y).features)
        self.assertEqual(describe_motion(x).features.shape, (96,))
        self.assertIsNone(quality(describe(x)))
        x[:, -2] = 0
        self.assertEqual(quality(describe(x)), "insufficient-hand-detail")
        self.assertIsNone(describe(x[:3]))
