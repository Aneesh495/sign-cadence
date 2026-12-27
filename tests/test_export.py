import unittest
from io import BytesIO
from zipfile import ZipFile
from cadence.export import bundle
from cadence.review import Review, Consent
from cadence.io import sha, parse


class Export(unittest.TestCase):
    def test_hashes(self):
        r = Review(
            {"end": 900, "reasons": ["gap"]}, sha(b"private clip"), Consent(True, export=True)
        )
        r.edit([dict(text="Reviewed", locale="en-US", start=0, end=600)], r.digest())
        r.confirm(r.digest())
        with ZipFile(BytesIO(bundle(r))) as z:
            self.assertEqual(set(z.namelist()), {"review.json", "captions.vtt", "sha256.json"})
            self.assertEqual(
                parse(z.read("sha256.json"))["captions.vtt"], sha(z.read("captions.vtt"))
            )
