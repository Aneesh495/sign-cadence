import itertools
import unittest
import numpy as np
from cadence.align import ctc, log_softmax
from cadence.errors import Fault


class Alignment(unittest.TestCase):
    def test_exhaustive(self):
        scores = np.random.default_rng(2).normal(size=(5, 3))
        p = np.exp(log_softmax(scores))
        for target in [(1, 1), (1, 2), (2,)]:
            mass = 0
            for path in itertools.product(range(3), repeat=5):
                labels = tuple(x for i, x in enumerate(path) if x and (i == 0 or path[i - 1] != x))
                if labels == target:
                    mass += np.prod(p[range(5), path])
            loss, grad = ctc(scores, target)
            self.assertAlmostEqual(np.exp(-loss), mass)
            for i, j in np.ndindex(scores.shape):
                delta = np.zeros_like(scores)
                delta[i, j] = 1e-5
                estimate = (ctc(scores + delta, target)[0] - ctc(scores - delta, target)[0]) / 2e-5
                self.assertAlmostEqual(grad[i, j], estimate, places=6)

    def test_partial(self):
        scores = np.zeros((3, 3))
        loss, _ = ctc(scores, [1, 1], [(0, 1), None])
        self.assertAlmostEqual(loss, 3 * np.log(3))
        with self.assertRaises(Fault):
            ctc(scores, [1, 1], [(0, 1), (1, 2)])
