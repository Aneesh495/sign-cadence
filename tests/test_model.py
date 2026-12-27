import unittest
import numpy as np
from cadence.model import Encoder, Sample, train
from cadence.errors import Fault


class Model(unittest.TestCase):
    def test_stream(self):
        model = Encoder(4, 3, 17)
        x = np.arange(20).reshape(5, 4) / 20
        h, scores = model.sequence(x)
        state = None
        for i, row in enumerate(x):
            state, out = model.step(row, state)
            np.testing.assert_allclose(out, scores[i])
            np.testing.assert_allclose(state, h[i + 1])
        copy = Encoder.load(model.save(), 4, 3)
        np.testing.assert_array_equal(copy.sequence(x)[1], scores)
        with self.assertRaises(Fault):
            Encoder.load(model.save(), 4, 4)

    def test_recurrent_gradient(self):
        model = Encoder(2, 3, 1)
        sample = Sample(np.array([[1, 0], [0, 1], [1, 0], [0, 1]]), (1, 2))
        _, grad = model.loss(sample)
        for key in grad:
            w = model.weights[key]
            w.flat[0] += 1e-5
            plus = model.loss(sample)[0]
            w.flat[0] -= 2e-5
            minus = model.loss(sample)[0]
            w.flat[0] += 1e-5
            self.assertAlmostEqual((plus - minus) / 2e-5, grad[key].flat[0], places=6)

    def test_fit(self):
        samples = [Sample(np.ones((8, 3)), (1,))] * 8
        _, report = train(samples, 2, 7)
        self.assertEqual(report["steps"], 64)
        self.assertLess(report["loss"][-1], report["loss"][0])
