import unittest
from cadence.rights import freeze
from cadence.errors import Fault
from cadence.io import encode, sha


def manifest():
    row = dict(
        id="i",
        source="how2sign",
        license="CC-BY-NC-4.0",
        task="continuous",
        use="research",
        permission="approved",
        split="train",
        profile="unspecified",
        video=sha(b"clip"),
        annotation=sha(b"words"),
        signer="S",
        session="A",
        studio="B",
        content="C",
    )
    return {"version": 1, "clips": [row]}


class RightsTests(unittest.TestCase):
    def test_hash_binding(self):
        m = manifest()
        plan = freeze(m, sha(encode(m)))
        m["clips"][0]["permission"] = "revoked"
        self.assertEqual(plan.check("i", b"clip", b"words")["permission"], "approved")
        with self.assertRaises(Fault):
            plan.check("i", b"other", b"words")
        with self.assertRaises(Fault):
            freeze(m, sha(encode(m)))

    def test_policy_independent_of_hash(self):
        for change in [
            {"task": "isolated"},
            {"use": "public"},
            {"license": "free"},
            {"source": "asl-citizen", "license": "MSR-ASL-Citizen"},
        ]:
            m = manifest()
            m["clips"][0].update(change)
            with self.assertRaises(Fault):
                freeze(m, sha(encode(m)))

    def test_groups(self):
        for group in ("signer", "studio", "session", "content"):
            m = manifest()
            row = dict(
                m["clips"][0],
                id="j",
                video=sha(b"next"),
                split="test",
                signer="X",
                studio="Y",
                session="Z",
                content="W",
            )
            row[group] = m["clips"][0][group].lower()
            m["clips"].append(row)
            with self.assertRaisesRegex(Fault, group):
                freeze(m, sha(encode(m)))
