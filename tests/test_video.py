import unittest
from cadence.fixture import clip
from cadence.reader import reference
from cadence.errors import Fault
from cadence.video import frames
from cadence.captions import vtt


class VideoTests(unittest.TestCase):
    def test_vfr(self):
        decoded = list(frames(clip()))
        self.assertEqual([f.start for f in decoded[:5]], [0, 40, 100, 150, 190])
        self.assertEqual(len(decoded), 40)
        self.assertEqual(decoded[-1].end, 2150)

    def test_hidden(self):
        rows = reference(clip())
        self.assertIn({"start": 890, "end": 1040, "label": "hidden"}, rows)
        self.assertEqual(rows[0]["label"], "LEFT")

    def test_bad_video(self):
        with self.assertRaises(Fault):
            list(frames(b"invalid"))

    def test_vtt(self):
        self.assertIn(b"&lt;tag&gt; --&gt;", vtt([(1, 20, "<tag> -->")]))
        with self.assertRaises(Fault):
            vtt([(1, 20, "one"), (19, 32, "two")])
