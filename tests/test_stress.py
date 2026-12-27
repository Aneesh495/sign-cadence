from tempfile import TemporaryDirectory
from pathlib import Path
import unittest
from cadence.stress import run


class Stress(unittest.TestCase):
    def test_continuity(self):
        with TemporaryDirectory() as tmp:
            rows = run(Path(tmp))
            for row in rows:
                for span in row["spans"]:
                    for a, b, _ in row["issues"]:
                        self.assertTrue(span["end"] <= a or span["start"] >= b)
            self.assertEqual(len(rows), 2)
