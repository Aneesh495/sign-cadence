import unittest
from cadence.corpus import render, features, Case
import numpy as np


class Corpus(unittest.TestCase):
    def test_partial(self):
        data, spans = render(np.random.default_rng(1), ["A", "A"], "occluded")
        samples, clock = features(Case({}, data, spans))
        self.assertEqual(samples["rgb"].target[-1], samples["rgb"].target[0])
        self.assertEqual(samples["landmark"].windows[-1], None)
        self.assertEqual(sum(q == "occluded" for _, _, q in clock), 2)
        self.assertEqual(spans[1][0], clock[samples["landmark"].windows[0][1] + 2][0])
