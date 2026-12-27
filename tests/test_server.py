import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from cadence.server import Session
from cadence.vault import Vault
from cadence.errors import Fault


class Sessions(unittest.TestCase):
    def test_isolation(self):
        with TemporaryDirectory() as path:
            a, b = [Session(None, Vault(Path(path)), (None, None)) for _ in range(2)]
            params = {"version": 1, "locale": "en-US", "consent": {"review": True}}
            first = a.action("demo", b"", params)
            self.assertEqual(first["observation"]["status"], "uncertain")
            with self.assertRaises(Fault):
                b.action("confirm", b"", {"digest": first["digest"]})
            with self.assertRaises(Fault):
                a.action("demo", b"", params)
            a.clear()
            self.assertIsNone(a.review)
            self.assertIsNone(a.sample)
