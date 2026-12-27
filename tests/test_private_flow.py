import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
from cadence.private import fit, load
from cadence.io import sha, encode, create
from cadence.fixture import clip
from cadence.features import Observation
from cadence.vision import SIZE
from cadence.stream import decode
from cadence.errors import Fault


class PrivateFlow(unittest.TestCase):
    @patch("cadence.private.Landmarks")
    def test_fit_and_bind(self, detector):
        # Synthetic stand-in for an offline, permissioned operator workflow.
        def observe(frame):
            feature = np.zeros(SIZE)
            feature[0] = frame.rgb.mean() / 255
            return Observation(feature, "clear", 2, True, True)

        detector.return_value.__enter__.return_value.observe.side_effect = observe
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = clip(occlude=False)
            label = encode(
                {
                    "version": 1,
                    "tokens": [{"text": "X", "start": None, "end": None}],
                    "targets": {"en-US": "I need help."},
                }
            )
            create(root / "one.mp4", data)
            create(root / "one.json", label)
            manifest = encode(
                {
                    "version": 1,
                    "clips": [
                        dict(
                            id="one",
                            source="local",
                            task="continuous",
                            permission="approved",
                            profile="unspecified",
                            license="direct-consent",
                            use="private",
                            signer="S",
                            studio="X",
                            session="A",
                            content="C",
                            split="train",
                            video=sha(data),
                            annotation=sha(label),
                        )
                    ],
                }
            )
            create(root / "plan.json", manifest)
            output = root / "private.json"
            with self.assertRaises(Fault):
                fit(root / "plan.json", sha(b"bad"), root, root, output, 17)
            self.assertFalse(output.exists())
            result = fit(root / "plan.json", sha(manifest), root, root, output, 17)
            model, words = load(output, result["sha256"])
            self.assertEqual(model.phrases[0]["counts"], {"I need help.": 1})
            obs = decode(data, "en-US", detector.return_value.__enter__.return_value, model, words)
            self.assertIn("private-model-review", obs["reasons"])
            with self.assertRaises(Fault):
                load(output, sha(b"bad"))
