import unittest
from cadence.metrics import align, changes


class Metrics(unittest.TestCase):
    def test_edits(self):
        edits = align("ABC", "AXCD")
        self.assertEqual([e.kind for e in edits], ["match", "substitution", "match", "insertion"])
        self.assertEqual(len(align("AB", "")), 2)

    def test_prefix(self):
        self.assertEqual(changes("A", "AB"), 0)
        self.assertEqual(changes("ABC", "AX"), 2)
