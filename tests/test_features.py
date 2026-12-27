import unittest
import numpy as np
from cadence.features import Motion, probe, pixels, PROBE_SIZE, RGB_SIZE
from cadence.video import frames, Frame
from cadence.fixture import clip


class Features(unittest.TestCase):
    def test_masks(self):
        pictures = list(frames(clip()))
        self.assertEqual(probe(pictures[0].rgb).hands, 2)
        self.assertEqual(probe(pictures[17].rgb).quality, "occluded")
        self.assertEqual(probe(np.zeros_like(pictures[0].rgb)).quality, "out-of-frame")
        self.assertEqual(pixels(pictures[0].rgb).size, RGB_SIZE)

    def test_reset(self):
        images = list(frames(clip()))
        motion = Motion()
        for frame in images[:21]:
            row = motion.push(frame, probe(frame.rgb))
            if frame.start == 1040:
                self.assertFalse(row[PROBE_SIZE:].any())
        distant = Frame(3000, 3050, images[0].rgb)
        self.assertFalse(motion.push(distant, probe(distant.rgb))[PROBE_SIZE:].any())
