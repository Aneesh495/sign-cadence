from pathlib import Path
from unittest.mock import Mock
from tempfile import TemporaryDirectory
import unittest
import numpy as np
from cadence.continuous import Trajectory, SCHEMA, UNKNOWN
from cadence.errors import Fault
from cadence.features import Observation
from cadence.io import sha, encode
from cadence.private import load
from cadence.stream import Stream
from cadence.model import Encoder
from cadence.review import Review, Consent
from cadence.video import Frame
from cadence.vision import SIZE


class Continuous(unittest.TestCase):
    def test_visibility(self):
        track = Trajectory()
        vector = np.ones(SIZE)
        track.push(0, vector)
        vector[63:126] = 0
        vector[-2] = 0
        self.assertFalse(track.push(90, vector)[SIZE + 63 : SIZE + 126].any())
        vector[-2] = 1
        vector[63:126] = 1
        self.assertFalse(track.push(180, vector)[SIZE + 63 : SIZE + 126].any())
        self.assertFalse(track.push(900, vector)[SIZE:].any())
        with self.assertRaises(Fault):
            track.push(900, vector)

    def test_review(self):
        net = Encoder(2 * SIZE, 3, 17)
        net.weights["output"][2] = 10
        data = encode(
            {
                "schema": SCHEMA,
                "license": "CC-BY-NC-4.0",
                "scope": "research-only",
                "source": "a" * 64,
                "weights": [net.save().hex()] * 3,
                "seeds": [17, 43, 109],
                "sample_ms": 85,
                "vocabulary": ["", UNKNOWN, "hello"],
                "blank_bias": 0,
            }
        )
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "weights.json"
            path.write_bytes(data)
            with self.assertRaises(Fault):
                load(path, "0" * 64)
            model, vocab = load(path, sha(data))
        detector = Mock()
        detector.observe.return_value = Observation(np.ones(SIZE), "missing-hand", 1, True, True)
        live = Stream("en-US", detector, model, vocab)
        for t in (0, 40, 80, 120, 160, 200, 800, 840, 880):
            live.push(Frame(t, t + 40, np.zeros((4, 4, 3))))
        result = live.result()
        self.assertEqual(result["status"], "uncertain")
        self.assertIn("research-word-review", result["reasons"])
        self.assertIn("gap", result["reasons"])
        self.assertTrue(result["spans"])
        self.assertEqual(result["spans"][0]["end"], 240)
        self.assertTrue(all(h["end"] <= 240 or h["start"] >= 800 for h in result["spans"]))
        self.assertFalse(Review(result, "a" * 64, Consent(True, True)).draft)
