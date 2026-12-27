import unittest
from cadence.phrases import decode, fit
from cadence.errors import Fault


class PhraseTests(unittest.TestCase):
    def test_locales(self):
        table = fit([(["A"], {"es-ES": "Sí."}), (["A", "B"], {"es-ES": "Buenos días."})])
        self.assertEqual(decode(["A", "B"], "es-ES", table).text, "Buenos días.")
        self.assertEqual(decode(["A"], "fr-FR", table).reasons, ("unsupported-vocabulary",))
        self.assertIn("composed-phrases", decode(["A", "A"], "es-ES", table).reasons)

    def test_dispute(self):
        table = fit([(["X"], {"en-US": "No."}), (["X"], {"en-US": "Yes."})])
        self.assertIn("ambiguous-translation", decode(["X"], "en-US", table).reasons)
        with self.assertRaises(Fault):
            fit([(["X"], {"en": "Hi"})])
