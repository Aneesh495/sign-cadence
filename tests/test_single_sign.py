from unittest.mock import Mock
import unittest
import numpy as np
from cadence.classifier import train, Recognizer, INPUTS
from cadence.errors import Fault
from cadence.features import Observation
from cadence.fixture import clip
from cadence.isolated import describe, LABELS
from cadence.review import Consent, Review
from cadence.speech import speak
from cadence.stream import decode, Stream
from cadence.video import Frame
from cadence.vision import SIZE
from cadence.io import sha


class SingleSign(unittest.TestCase):
    def setUp(self):
        self.detector = Mock()
        vector = np.zeros(SIZE)
        vector[-4:] = [1, 1, 1, 0]
        vector[12:15] = [0.5, 0.2, 0.1]
        vector[15:18] = [-0.5, 1.0, 0.1]
        vector[63:66] = [0.6, 0.2, 0.1]
        self.detector.observe.return_value = Observation(vector, "missing-hand", 1, True, True)
        values = np.zeros((6, INPUTS))
        values[0] = describe([vector] * 12).features
        values[1:, :5] = np.eye(5)
        model, _ = train(values, np.arange(6), 17)
        self.model = Recognizer([model], 0.5, 0.1)

    def test_clip_suggests_but_never_approves(self):
        data = clip()
        obs = decode(data, "en-US", self.detector, self.model)
        self.assertEqual(obs["isolated"]["label"], LABELS[0])
        self.assertEqual(obs["frames"], 40)
        self.assertLess(obs["sampled_frames"], 40)
        self.assertEqual(obs["status"], "uncertain")
        review = Review(obs, sha(data), Consent(True, True))
        self.assertFalse(review.draft)
        with self.assertRaises(Fault):
            speak(review)

    def test_gap(self):
        stream = Stream("en-US", self.detector, self.model)
        for i in range(10):
            stream.push(Frame(i * 90, i * 90 + 90, np.zeros((2, 2, 3))))
        stream.push(Frame(1800, 1900, np.zeros((2, 2, 3))))
        self.assertIsNone(stream.result()["isolated"]["label"])
