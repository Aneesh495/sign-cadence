"""Rehash every tampered artifact before testing a semantic invariant."""

from io import BytesIO
from pathlib import Path
import sys
from zipfile import ZipFile
from .errors import require, Fault
from .io import parse, encode, read, sha
from .verify import verify_record, ANNOTATION, verify_metrics
from .rights import freeze


def rewrite(raw, change):
    with ZipFile(BytesIO(raw)) as original:
        parts = {k: original.read(k) for k in original.namelist() if k != "sha256.json"}
    state = parse(parts["review.json"])
    change(state)
    parts["review.json"] = encode(state)
    parts["sha256.json"] = encode({k: sha(v) for k, v in parts.items()})
    target = BytesIO()
    with ZipFile(target, "w") as out:
        for k, v in parts.items():
            out.writestr(k, v)
    return target.getvalue(), state["receipt"]


def control(out):
    data = read(out / "probe.mkv")
    annotation = parse(read(ANNOTATION))
    original = read(out / "en-US.zip")
    receipt = parse(read(out / "acceptance.json"))["demo"]["matrix"]["en-US"]
    verify_record(data, annotation, original, "en-US", receipt)

    def referent(s):
        s["observation"]["meaning"]["referent"] = "RIGHT"

    def negation(s):
        s["observation"]["meaning"]["negative"] = False

    def shift(s):
        s["observation"]["spans"][2]["start"] = 890

    def phantom(s):
        s["receipt"]["parts"][0]["samples"] += 1

    def confirmation(s):
        s["confirmed"] = sha(b"stale draft")

    def run(expected, operation):
        try:
            operation()
        except Fault as exc:
            require(exc.code == expected, "control", "Unexpected rejection " + exc.code)
            return expected
        raise Fault("control", "Accepted tampering: " + expected)

    results = []
    for name, change in (
        ("referent", referent),
        ("negation", negation),
        ("span", shift),
        ("pcm", phantom),
        ("confirmation", confirmation),
    ):
        raw, modified = rewrite(original, change)
        results.append(run(name, lambda: verify_record(data, annotation, raw, "en-US", modified)))
    manifest = parse(read(out / "continuous.json"))
    manifest["clips"][0].update(
        source="asl-citizen", license="MSR-ASL-Citizen", use="research", profile="unspecified"
    )
    results.append(run("rights", lambda: freeze(manifest, sha(encode(manifest)))))
    manifest = parse(read(out / "continuous.json"))
    manifest["clips"][-1]["signer"] = manifest["clips"][0]["signer"]
    results.append(run("leakage", lambda: freeze(manifest, sha(encode(manifest)))))
    trial = parse(read(out / "report.json"))["experiments"][0]
    trial["summary"]["errors"] += 1
    results.append(run("metrics", lambda: verify_metrics(trial["rows"], trial["summary"])))
    return {"controls": results, "rejected": len(results)}


if __name__ == "__main__":
    print(encode(control(Path(sys.argv[1]))).decode())
