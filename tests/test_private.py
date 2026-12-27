import unittest
from cadence.private import labels
from cadence.io import encode
from cadence.errors import Fault


class Annotation(unittest.TestCase):
    def test_tasks(self):
        a = {"text": "HELLO", "start": 0, "end": 400}
        b = {"text": "ME", "start": None, "end": None}
        data = encode({"version": 1, "tokens": [a, b]})
        self.assertEqual(len(labels(data, "continuous")), 2)
        with self.assertRaises(Fault):
            labels(data, "isolated")
        with self.assertRaises(Fault):
            labels(encode({"version": 1, "tokens": [dict(a, end=-1)]}), "isolated")
