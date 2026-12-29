"""Recompute decisive outcomes from frozen media, annotations and checkpoints."""

from io import BytesIO
from pathlib import Path
import sys
from zipfile import ZipFile
import wave
import numpy as np
from .acceptance import ANNOTATION, revision, extended
from .corpus import TASKS, PATHS, VOCAB, generate, features
from .evaluate import SEEDS, EPOCHS, baseline, score
from .model import Encoder
from .boundary import fit
from .rights import freeze
from .errors import require, Fault
from .io import parse, encode, sha, read
from .language import expand
from .speech import MAC, LINUX
from .fixture import clip
from .stream import decode
from .captions import vtt
from .stress import ANNOTATIONS, render
from .video import frames


def check(value, code):
    require(value, code, "Evidence rejected: " + code)


def verify_spans(recorded, replayed):
    """Permit rounding differences from BLAS, never changes to labels or clock ticks."""
    check(len(recorded) == len(replayed), "span-count")
    for saved, live in zip(recorded, replayed, strict=True):
        value = saved["confidence"]
        check(
            type(value) is float and 0 <= value <= 1 and abs(value - live["confidence"]) <= 1e-12,
            "confidence",
        )
        check(encode(saved) == encode({**live, "confidence": value}), "span-replay")


def verify_record(data, annotation, archive, locale, receipt):
    with ZipFile(BytesIO(archive)) as z:
        check(
            sorted(z.namelist()) == ["captions.vtt", "review.json", "sha256.json", "speech.wav"],
            "members",
        )
        check(sum(f.file_size for f in z.infolist()) <= 20 * 1024**2, "size")
        parts = {k: z.read(k) for k in ("captions.vtt", "review.json", "speech.wav")}
        check(parse(z.read("sha256.json")) == {k: sha(v) for k, v in parts.items()}, "hash")
    state = parse(parts["review.json"])
    obs = state["observation"]
    check(state["source_sha256"] == sha(data) and obs["source"] == "synthetic", "source")
    check(
        obs["frames"] == annotation["frames"] and obs["end"] == annotation["duration_ms"], "clock"
    )
    check(obs["status"] == "uncertain" and "occluded" in obs["reasons"], "abstention")
    check(obs["meaning"]["referent"] == annotation["referent"], "referent")
    check(obs["meaning"]["negative"] is annotation["negative"], "negation")
    check(
        [[s["start"], s["end"], s["label"]] for s in obs["spans"]] == annotation["labels"], "span"
    )
    check(
        [[s["start"], s["end"], s["reason"]] for s in obs["issues"]] == [annotation["issue"]], "gap"
    )
    replayed = decode(data, obs["locale"])
    verify_spans(obs["spans"], replayed["spans"])
    check(encode(obs) == encode({**replayed, "spans": obs["spans"]}), "decode")
    cues = state["cues"]
    expected = (
        [dict(start=0, end=2000, text=annotation["corrected"][locale], locale=locale)]
        if locale != "mixed"
        else [
            dict(start=0, end=800, text="I need help.", locale="en-US"),
            dict(start=1040, end=2000, text="Merci & au revoir.", locale="fr-FR"),
        ]
    )
    check(cues == expected and state["revision"] == 1, "correction")
    check(parts["captions.vtt"] == vtt((c["start"], c["end"], c["text"]) for c in cues), "vtt")
    digest = sha(encode(dict(version=1, revision=1, source=sha(data), cues=cues)))
    check(
        state["confirmed"] == state["digest"] == digest and state["consent"]["speech"] is True,
        "confirmation",
    )
    actual = state["receipt"]
    check(actual == receipt and actual["revision"] == digest, "receipt")
    audio = parts["speech.wav"]
    check(actual["sha256"] == sha(audio) and len(actual["parts"]) == len(cues), "audio")
    with wave.open(BytesIO(audio)) as w:
        check(w.getparams()[:3] == (1, 2, 22050), "format")
        for i, (cue, part) in enumerate(zip(cues, actual["parts"], strict=True)):
            if i:
                check(w.readframes(2205) == b"\0" * 4410, "padding")
            lang = cue["locale"]
            check(
                part["locale"] == lang
                and part["spoken_sha256"] == sha(expand(cue["text"], lang).encode()),
                "speech",
            )
            check(
                (part["engine"], part["voice"]) in (("say", MAC[lang]), ("espeak-ng", LINUX[lang])),
                "voice",
            )
            count = part["samples"]
            check(
                type(count) is int and 2200 <= count <= 8_000_000 and part["elapsed_us"] > 0,
                "samples",
            )
            pcm = w.readframes(count)
            check(
                len(pcm) == 2 * count
                and sha(pcm) == part["pcm_sha256"]
                and max(abs(v) for v in np.frombuffer(pcm, "<i2").astype(int)) > 100,
                "pcm",
            )
        check(not w.readframes(1), "trailing")


def distance(a, b):
    """Independent recursive edit distance, separate from the producer's traceback."""
    from functools import lru_cache

    @lru_cache(None)
    def cost(i, j):
        if not i or not j:
            return i + j
        return min(
            cost(i - 1, j) + 1, cost(i, j - 1) + 1, cost(i - 1, j - 1) + (a[i - 1] != b[j - 1])
        )

    return cost(len(a), len(b))


def verify_metrics(rows, summary):
    errors = sum(distance(r["target"], r["observed"]) for r in rows)
    signs = sum(len(r["target"]) for r in rows)
    boundaries = [v for row in rows for v in row["boundary_ms"]]
    expected = {
        "clips": len(rows),
        "signs": signs,
        "errors": errors,
        "sign_error": round(errors / signs, 6),
        "exact": sum(r["target"] == r["observed"] for r in rows),
        "revisions": sum(r["retractions"] for r in rows),
        "updates": sum(r["updates"] for r in rows),
        "mean_confidence": round(sum(r["confidence"] for r in rows) / len(rows), 6),
        "boundary_mae_ms": round(sum(boundaries) / len(boundaries), 2) if boundaries else None,
    }
    check(summary == expected, "metrics")


def replay(out):
    report = parse(read(out / "report.json"))
    check(
        report["version"] == 1 and report["seeds"] == list(SEEDS) and report["epochs"] == EPOCHS,
        "schedule",
    )
    check(len(report["experiments"]) == 16, "runs")
    runs = iter(report["experiments"])
    for task in TASKS:
        raw = read(out / (task + ".json"))
        plan = freeze(parse(raw))
        manifest, cases = generate(task)
        check(sha(encode(manifest)) == plan.digest, "corpus")
        by_id = {case.row["id"]: features(case) for case in cases}
        for path in PATHS:
            train = [by_id[c.row["id"]][0][path] for c in cases if c.row["split"] == "train"]
            test = [c for c in cases if c.row["split"] == "test"]
            edges = np.array(parse(read(out / f"{task}-{path}-boundary.json")))
            check(np.allclose(edges, fit(train)), "boundary")
            for seed in (None, *SEEDS):
                run = next(runs)
                check(
                    (run["task"], run["path"], run["manifest"]) == (task, path, plan.digest),
                    "partition",
                )
                if seed is None:
                    check(run["method"] == "centroid", "baseline")
                    options = {"centers": baseline(train)}
                else:
                    trace = run["training"]
                    check(
                        run["method"] == "ctc"
                        and trace["seed"] == seed
                        and trace["steps"] == EPOCHS * len(train)
                        and len(trace["loss"]) == EPOCHS
                        and all(x > 0 for x in trace["loss"]),
                        "optimizer",
                    )
                    checkpoint = read(out / f"{task}-{path}-{seed}.npz")
                    check(sha(checkpoint) == run["checkpoint"], "checkpoint")
                    options = {
                        "model": Encoder.load(checkpoint, train[0].features.shape[1], len(VOCAB)),
                        "boundary": edges,
                    }
                rows = run["rows"]
                check(len(rows) == len(test), "rows")
                for case, row in zip(test, rows, strict=True):
                    inputs, clock = by_id[case.row["id"]]
                    predicted = score(case, inputs[path], clock, **options)
                    latency = row["timing_us"]
                    check(
                        len(latency) == len(clock)
                        and all(type(x) is int and x >= 0 for x in latency),
                        "latency",
                    )
                    predicted["timing_us"] = latency
                    check(encode(predicted) == encode(row), "prediction")
                verify_metrics(rows, run["summary"])
                for name in ("clear", "occluded"):
                    verify_metrics([r for r in rows if r["profile"] == name], run["profiles"][name])


def verify(out):
    files = parse(read(out / "sha256.json"))
    observed = {
        p.name: sha(read(p)) for p in out.iterdir() if p.is_file() and p.name != "sha256.json"
    }
    extra = set(observed) - set(files)
    check(extra in (set(), {"browser.zip", "studio.png", "verification.json"}), "package")
    check(files == {name: v for name, v in observed.items() if name not in extra}, "inventory")
    report = parse(read(out / "acceptance.json"))
    check(report["version"] == 1 and report["scope"] == "generated probes only", "schema")
    check(report["source"] == revision(), "revision")
    demo = report["demo"]
    data = read(out / "probe.mkv")
    check(sha(data) == demo["source"] and data == clip(), "video")
    annotation = parse(read(ANNOTATION))
    check(sha(read(ANNOTATION)) == demo["annotation"], "annotation")
    for locale in annotation["corrected"]:
        verify_record(
            data, annotation, read(out / (locale + ".zip")), locale, demo["matrix"][locale]
        )
    if extra:
        packaging = parse(read(out / "verification.json"))
        check(
            packaging["commit"] == report["source"]["commit"]
            and packaging["verified"] is True
            and packaging["browser_sha256"] == observed["browser.zip"]
            and packaging["screenshot_sha256"] == observed["studio.png"],
            "package",
        )
        if "popsign" in packaging:
            from research.pop_verify import verify as verify_pop, EVIDENCE
            from research.continuous_verify import (
                check as verify_continuous,
                EVIDENCE as CONTINUOUS,
            )
            from research.pop_audit import check as verify_comparison, COMPARISON
            from research.pop_wide_verify import check as verify_wide, WIDE

            studies = {"popsign": (verify_pop, EVIDENCE)}
            if "continuous" in packaging or "comparison" in packaging:
                studies.update(
                    continuous=(verify_continuous, CONTINUOUS),
                    comparison=(verify_comparison, COMPARISON),
                )
            if "wide" in packaging:
                studies["wide"] = (verify_wide, WIDE)
            for key, (audit, reference) in studies.items():
                check(audit() == packaging[key], key)
                check(
                    {p.name: sha(read(p)) for p in (out / key).glob("*.json")}
                    == {p.name: sha(read(p)) for p in reference.glob("*.json")},
                    key + "-assets",
                )
        raw = read(out / "browser.zip")
        with ZipFile(BytesIO(raw)) as z:
            receipt = parse(z.read("review.json"))["receipt"]
        verify_record(data, annotation, raw, "en-US", receipt)
    mixed = read(out / "mixed.zip")
    with ZipFile(BytesIO(mixed)) as z:
        receipt = parse(z.read("review.json"))["receipt"]
    verify_record(data, annotation, mixed, "mixed", receipt)
    cases = parse(read(ANNOTATIONS))["cases"]
    check(len(report["clock"]) == len(cases), "clock-coverage")
    for case, row in zip(cases, report["clock"], strict=True):
        raw = read(out / (case["name"] + ".mkv"))
        check(
            row["name"] == case["name"] and sha(raw) == row["sha256"] and raw == render(case),
            "clock-input",
        )
        check(row["clock"] == case["expected"] == [[f.start, f.end] for f in frames(raw)], "clock")
        check(row["issues"] == case["issues"] and row["status"] == "uncertain", "framing")
        obs = decode(raw, "en-US")
        verify_spans(row["spans"], obs["spans"])
        check(obs["status"] == "uncertain", "clock-replay")
        for span in obs["spans"]:
            check(all(span["end"] <= a or span["start"] >= b for a, b, _ in case["issues"]), "span")
    long = extended()
    check(report["extended"]["elapsed_us"] > 0, "duration")
    long["elapsed_us"] = report["extended"]["elapsed_us"]
    verify_spans(report["extended"]["spans"], long["spans"])
    long["spans"] = report["extended"]["spans"]
    check(report["extended"] == long, "extended")
    replay(out)
    return {
        "verified": True,
        "commit": report["source"]["commit"],
        "experiments": 16,
        "voice_routes": 3,
    }


if __name__ == "__main__":
    try:
        print(encode(verify(Path(sys.argv[1]))).decode())
    except (Fault, ValueError, OSError, KeyError, TypeError, IndexError, AssertionError) as exc:
        print(encode({"verified": False, "error": str(exc)}).decode(), file=sys.stderr)
        sys.exit(2)
