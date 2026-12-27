import unittest
from cadence.review import Review, Consent
from cadence.stream import decode
from cadence.fixture import clip
from cadence.errors import Fault
from cadence.io import sha


class Confirmation(unittest.TestCase):
    def setUp(self):
        data = clip()
        self.review = Review(decode(data, "en-US"), sha(data), Consent(True, True, False, True))
        self.cue = {"text": "They do not need help.", "start": 0, "end": 2000, "locale": "en-US"}

    def test_uncertain(self):
        r = self.review
        with self.assertRaises(Fault):
            r.confirm(r.digest())
        self.assertFalse(r.draft)
        r.edit([self.cue], r.digest())
        old = r.digest()
        r.confirm(old)
        self.assertIn(b"do not", r.export())
        r.edit([dict(self.cue, text="They need help.")], old)
        with self.assertRaises(Fault):
            r.confirm(old)
        with self.assertRaises(Fault):
            r.export()

    def test_transactional(self):
        r = self.review
        r.edit([self.cue], r.digest())
        before = r.state()
        with self.assertRaises(Fault):
            r.edit([self.cue, self.cue], r.digest())
        self.assertEqual(before, r.state())

    def test_scope(self):
        with self.assertRaises(Fault):
            Consent(True, 1)
        with self.assertRaises(Fault):
            Consent(False)
        self.review.consent = Consent(True)
        with self.assertRaises(Fault):
            self.review.export()
