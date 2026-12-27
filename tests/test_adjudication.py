import unittest
from cadence.adjudication import blind, adjudicate, CHECKS
from cadence.errors import Fault
from cadence.io import encode


class ReviewBatch(unittest.TestCase):
    def test_disagreement(self):
        a = blind(
            [
                dict(
                    clip="private",
                    system="model1",
                    text="Hello",
                    locale="en-US",
                    profile="fluent",
                    style="conversation",
                )
            ]
        )
        self.assertNotIn(b"model1", encode(a.items))
        self.assertNotIn(b"private", encode(a.items))
        handle = a.items[0]["handle"]
        ratings = [
            dict(
                batch=a.batch,
                reviewer=name,
                qualified=True,
                answers={handle: dict.fromkeys(CHECKS, answer)},
            )
            for name, answer in [("r1", "correct"), ("r2", "wrong")]
        ]
        result = adjudicate(a, ratings)
        checks = result["groups"]["model1/fluent/conversation/en-US"]["checks"]
        self.assertEqual(checks["meaning"]["disagreement"], 1)
        with self.assertRaises(Fault):
            adjudicate(a, [ratings[0]] * 2)
