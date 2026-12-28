import unittest
import numpy as np
from cadence.classifier import train, Recognizer, INPUTS
from cadence.isolated import LABELS, Descriptor


class Classification(unittest.TestCase):
    def test_random_fit(self):
        n = len(LABELS)
        x = np.zeros((n, INPUTS))
        x[:, :n] = np.eye(n)
        models = []
        for seed in (17, 43, 109):
            model, trace = train(x, np.arange(n), seed)
            models.append(model)
            self.assertEqual(trace["steps"], 110)
            self.assertLess(trace["loss"][-1], trace["loss"][0])
        classifier = Recognizer(models, 0.6, 0.2)
        for i, label in enumerate(LABELS):
            result = classifier.predict(Descriptor(x[i], 12, 12, 8))
            self.assertEqual(result.label, label)
        self.assertIsNone(classifier.predict(Descriptor(x[1], 12, 12, 0)).label)
        self.assertIsNone(classifier.predict(Descriptor(x.mean(axis=0), 12, 12, 5)).label)
