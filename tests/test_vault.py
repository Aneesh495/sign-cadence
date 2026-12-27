from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from cadence.vault import Vault
from cadence.review import Review, Consent
from cadence.io import sha
from cadence.errors import Fault


class Retention(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = Vault(Path(tmp.name))
        self.review = Review(
            {"end": 500, "reasons": ["occluded"]}, sha(b"video"), Consent(True, retain=True)
        )
        self.review.edit(
            [dict(start=0, end=500, text="Private test text", locale="fr-FR")], self.review.digest()
        )
        self.password = "a demonstration phrase"

    def test_restart_delete(self):
        record = self.store.save(self.review, self.password, 1)
        path = self.store.path(record)
        self.assertNotIn(b"Private test text", path.read_bytes())
        with self.assertRaises(Fault):
            self.store.open(record, "different passphrase", delete=True)
        self.assertTrue(path.exists())
        after = Vault(self.store.directory)
        self.assertEqual(after.open(record, self.password), self.review.state())
        after.open(record, self.password, delete=True)
        self.assertFalse(path.exists())

    def test_expiry(self):
        with patch("cadence.vault.time", return_value=100):
            self.store.save(self.review, self.password, 1)
        self.assertEqual(self.store.purge(), 1)

    def test_tamper(self):
        record = self.store.save(self.review, self.password, 1)
        path = self.store.path(record)
        data = bytearray(path.read_bytes())
        data[-1] ^= 1
        path.write_bytes(data)
        with self.assertRaises(Fault):
            self.store.open(record, self.password)
