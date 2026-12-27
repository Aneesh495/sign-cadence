import unittest
from cadence.language import translate, expand
from cadence.errors import Fault


class Language(unittest.TestCase):
    def test_negation_and_identity(self):
        for locale in ("en-US", "es-ES", "fr-FR"):
            a = translate(["LEFT", "NOT", "HELP"], locale)
            b = translate(["RIGHT", "HELP"], locale)
            self.assertTrue(a.complete and a.negative)
            self.assertFalse(b.negative)
            self.assertNotEqual(a.referent, b.referent)
            self.assertNotEqual(a.text, b.text)
        self.assertEqual(translate(["HERE", "HELP"], "fr-FR").text, "J’ai besoin d’aide.")

    def test_incomplete(self):
        self.assertFalse(translate(["LEFT", "NOT"], "en-US").complete)
        self.assertEqual(translate(["A", "B", "B"], "en-US").spelling, "ABB")
        self.assertEqual(expand("A & B", "es-ES"), "A y B")
        with self.assertRaises(Fault):
            translate(["A"], "bogus")
