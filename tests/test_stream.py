import unittest
from cadence.stream import decode, Stream
from cadence.fixture import clip
from cadence.video import frames, Frame


class Live(unittest.TestCase):
    def test_recovery(self):
        result = decode(clip(), "en-US")
        self.assertIn("occluded", result["reasons"])
        self.assertEqual(result["status"], "uncertain")
        self.assertEqual(result["issues"], [{"start": 890, "end": 1040, "reason": "occluded"}])
        for span in result["spans"]:
            self.assertTrue(span["end"] <= 890 or span["start"] >= 1040)

    def test_long_gap(self):
        live = Stream("en-US")
        img = next(frames(clip())).rgb
        live.push(Frame(0, 60, img))
        live.push(Frame(900, 950, img))
        self.assertEqual(live.result()["issues"], [{"start": 60, "end": 900, "reason": "gap"}])

    def test_determinism(self):
        data = clip()
        self.assertEqual(decode(data, "fr-FR"), decode(data, "fr-FR"))
