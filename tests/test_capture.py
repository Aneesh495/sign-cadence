from io import BytesIO
import unittest
from unittest.mock import patch
from PIL import Image
from cadence.capture import Capture
from cadence.review import Consent
from cadence.features import probe
from cadence.errors import Fault


class Camera(unittest.TestCase):
    @patch("cadence.capture.Landmarks")
    def test_pause_and_resume(self, models):
        models.return_value.__enter__.return_value.observe.side_effect = lambda f: probe(f.rgb)
        buf = BytesIO()
        Image.new("RGB", (320, 240)).save(buf, "JPEG")
        data = buf.getvalue()
        cam = Capture(Consent(True), "en-US", None)
        cam.push(0, data)
        cam.paused = True
        with self.assertRaises(Fault):
            cam.push(200, data)
        cam.paused = False
        with self.assertRaises(Fault):
            cam.push(0, data)
        cam.push(800, data)
        review = cam.finish()
        self.assertIn("gap", review.observation["reasons"])
        self.assertEqual(review.observation["frames"], 2)
        self.assertFalse(review.draft)
