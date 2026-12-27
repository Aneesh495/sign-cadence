import unittest
from unittest.mock import patch
from io import BytesIO
import wave
from cadence.speech import speak, pcm
from cadence.review import Review, Consent
from cadence.errors import Fault
from cadence.io import sha


def tone():
    buf = BytesIO()
    with wave.open(buf, "wb") as w:
        w.setparams((1, 2, 22050, 0, "NONE", "none"))
        w.writeframes(b"\0\1" * 4000)
    return "mock", "test", buf.getvalue()


class Speech(unittest.TestCase):
    def setUp(self):
        self.r = Review({"end": 2000, "reasons": ["occluded"]}, sha(b"clip"), Consent(True, True))
        self.cues = [
            dict(start=0, end=900, text="Hi", locale="en-US"),
            dict(start=1000, end=2000, text="Hola", locale="es-ES"),
        ]

    @patch("cadence.speech.render")
    def test_guard(self, render):
        r = self.r
        r.edit(self.cues, r.digest())
        with self.assertRaises(Fault):
            speak(r)
        render.assert_not_called()
        r.confirm(r.digest())
        render.return_value = tone()
        self.assertEqual(len(pcm(speak(r))), 20410)
        self.assertEqual(speak(r), r.audio)
        self.assertEqual(render.call_count, 2)
        r.edit(self.cues, r.digest())
        self.assertIsNone(r.audio)
        self.assertIsNone(r.receipt)

    @patch("cadence.speech.render")
    def test_partial_failure(self, render):
        r = self.r
        r.edit(self.cues, r.digest())
        r.confirm(r.digest())
        render.side_effect = [tone(), ("broken", "missing", b"")]
        with self.assertRaises(Fault):
            speak(r)
        self.assertIsNone(r.receipt)
        self.assertIsNone(r.audio)
