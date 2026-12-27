import unittest
from cadence.verify import verify_spans
from cadence.errors import Fault


class ReplayPrecision(unittest.TestCase):
    def test_precision(self):
        sample = {
            "symbol": 5,
            "label": "NOT",
            "start": 700,
            "end": 890,
            "confidence": 0.8621393612197575,
        }
        verify_spans([sample], [dict(sample, confidence=0.8621393612197572)])
        for change in (
            {"confidence": 0.86213936121},
            {"confidence": True},
            {"start": 701},
            {"label": "HELP"},
            {"end": 890.0},
        ):
            with self.assertRaises(Fault):
                verify_spans([sample], [dict(sample, **change)])
