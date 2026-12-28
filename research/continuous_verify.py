"""Check the redacted study independently. With a local cache, repeat inference."""

from pathlib import Path
from collections import Counter
import argparse
from cadence.io import read, parse, sha, encode
from cadence.errors import require, Fault
from cadence.rights import is_hash
from cadence.continuous import checkpoint
from cadence.evaluate import SEEDS
from .continuous_data import REVISION, METADATA, LICENSE, COUNTS, SAMPLE_MS
from .continuous_fit import EPOCHS, BIASES, dataset, evaluate, baselines, SentenceModel

EVIDENCE = Path(__file__).with_name("results") / "continuous"


def audit_rows(run, clips, model):
    seen = set()
    errors = words = matches = exact = nonempty = unknown = retractions = updates = 0
    for row in run["rows"]:
        key = row["id"]
        require(key in clips and key not in seen, "coverage", "Repeated or unknown clip.")
        seen.add(key)
        ref = clips[key]
        ops = row["operations"]
        require(
            set(ops) <= {"insertion", "deletion", "substitution", "match"}
            and all(type(x) is int and x > 0 for x in ops.values()),
            "alignment",
            "Invalid counts.",
        )
        correct = ops.get("match", 0)
        sub = ops.get("substitution", 0)
        truth = correct + sub + ops.get("deletion", 0)
        predicted = correct + sub + ops.get("insertion", 0)
        require(
            truth == ref["target_count"] == row["target_count"]
            and predicted == row["output_count"],
            "alignment",
            "Word counts differ.",
        )
        require(
            is_hash(row["hypothesis_sha256"]) and 0 <= row["unknown"] <= predicted,
            "prediction",
            "Invalid output.",
        )
        if model:
            require(
                len(row["spans"]) == len(row["confidence"]) == predicted,
                "span",
                "Span count mismatch.",
            )
            require(
                len(row["decoder_us"]) == ref["frames"] and all(t >= 0 for t in row["decoder_us"]),
                "clock",
                "Invalid timings.",
            )
            end = 0
            for start, stop in row["spans"]:
                require(end <= start < stop <= ref["end_ms"], "span", "Invalid span order.")
                end = stop
            require(
                all(0 <= c <= 1 for c in row["confidence"])
                and 0 <= row["updates"] <= ref["frames"]
                and row["retractions"] >= 0,
                "confidence",
                "Invalid confidence or revision.",
            )
        words += truth
        matches += correct
        errors += sum(ops.values()) - correct
        exact += correct == truth == predicted
        nonempty += predicted > 0
        unknown += row["unknown"]
        retractions += row.get("retractions", 0)
        updates += row.get("updates", 0)
    require(seen == set(clips), "coverage", "Missing prediction.")
    require(
        run["summary"]
        == {
            "clips": len(seen),
            "words": words,
            "errors": errors,
            "wer": round(errors / words, 6),
            "matches": matches,
            "nonempty": nonempty,
            "exact": exact,
            "unknown": unknown,
            "updates": updates,
            "retractions": retractions,
        },
        "metrics",
        "Aggregate mismatch.",
    )


def verify(manifest, report):
    require(
        manifest["license"] == LICENSE
        and manifest["revision"] == REVISION
        and manifest["metadata"] == METADATA
        and manifest["sample_ms"] == SAMPLE_MS
        and report["scope"] == "research-only",
        "rights",
        "Unexpected study policy.",
    )
    require(
        sha(encode(manifest)) == report["manifest"] and is_hash(report["checkpoint"]),
        "source",
        "Binding mismatch.",
    )
    plan = {
        **manifest,
        "clips": [
            {
                k: v
                for k, v in row.items()
                if k in ("parent", "path", "start", "end", "split", "words_sha256")
            }
            for row in manifest["clips"]
        ],
    }
    del plan["plan"]
    require(sha(encode(plan)) == manifest["plan"], "source", "Plan changed.")
    require(
        Counter(r["split"] for r in manifest["clips"]) == COUNTS,
        "coverage",
        "Unexpected partition size.",
    )
    parents = set()
    videos = set()
    refs = {s: {} for s in COUNTS}
    for r in manifest["clips"]:
        require(
            r["parent"] not in parents and is_hash(r["parent"]) and is_hash(r["words_sha256"]),
            "leakage",
            "Parent overlap or invalid annotation.",
        )
        parents.add(r["parent"])
        if "error" in r:
            continue
        require(
            is_hash(r["id"]) and r["id"] not in videos and is_hash(r["features_sha256"]),
            "leakage",
            "Duplicate recording or missing feature digest.",
        )
        videos.add(r["id"])
        refs[r["split"]][r["id"]] = r
    require([t["seed"] for t in report["training"]] == list(SEEDS), "training", "Wrong seeds.")
    for trace in report["training"]:
        require(
            trace["steps"] == EPOCHS * report["training_samples"]
            and len(trace["loss"]) == EPOCHS
            and all(x > 0 for x in trace["loss"])
            and is_hash(trace["weights"]),
            "training",
            "Bad training evidence.",
        )
    require(set(report["dev"]) == set(map(str, BIASES)), "coverage", "Missing development result.")
    for run in report["dev"].values():
        audit_rows(run, refs["dev"], True)
    bias = min(BIASES, key=lambda val: (report["dev"][str(val)]["summary"]["errors"], abs(val)))
    require(report["blank_bias"] == bias, "selection", "Model selected using wrong criteria.")
    require(
        set(report["test"]) == {"empty", "frequency", "retrieval", "ensemble", *map(str, SEEDS)},
        "coverage",
        "Missing comparison.",
    )
    for name, run in report["test"].items():
        audit_rows(run, refs["test"], name not in ("empty", "frequency", "retrieval"))
    return {
        "verified": True,
        "clips": len(videos),
        "test": report["test"]["ensemble"]["summary"],
        "failures": len(parents) - len(videos),
    }


def replay(cache, weights, manifest, report):
    partitions, source = dataset(cache)
    require(source == manifest, "source", "Cache differs.")
    model = checkpoint(weights, report["checkpoint"])
    require(
        [sha(net.save()) for net in model.networks]
        == [item["weights"] for item in report["training"]],
        "checkpoint",
        "Weight mismatch.",
    )
    runs = baselines(partitions["train"], partitions["test"])
    for seed, net in zip(SEEDS, model.networks, strict=True):
        runs[str(seed)] = evaluate(
            partitions["test"], SentenceModel([net], model.vocabulary, model.blank_bias, "")
        )
    runs["ensemble"] = evaluate(partitions["test"], model)
    for key, value in runs.items():
        for a, b in zip(value["rows"], report["test"][key]["rows"], strict=True):
            require(
                {k: v for k, v in a.items() if k != "decoder_us"}
                == {k: v for k, v in b.items() if k != "decoder_us"},
                "replay",
                "Changed prediction.",
            )
    return len(runs)


def controls(manifest, report):
    cases = []
    for key in ("license", "parent", "clock", "edits", "steps"):
        source = parse(encode(manifest))
        result = parse(encode(report))
        if key == "license":
            source["license"] = "public"
        if key == "parent":
            source["clips"][-1]["parent"] = source["clips"][0]["parent"]
        if key == "steps":
            result["training"][0]["steps"] += 1
        if key == "edits":
            result["test"]["ensemble"]["summary"]["errors"] += 1
        if key == "clock":
            row = next(r for r in result["test"]["ensemble"]["rows"] if r["spans"])
            row["spans"][0][0] = -1
        result["manifest"] = sha(encode(source))
        try:
            verify(source, result)
        except Fault as exc:
            cases.append(exc.code)
        else:
            raise Fault("control", "Accepted mutation " + key)
    return cases


def check(directory=EVIDENCE, cache=None, weights=None):
    manifest = parse(read(directory / "manifest.json"))
    report = parse(read(directory / "report.json"))
    result = verify(manifest, report)
    result["rejected"] = controls(manifest, report)
    if (directory / "demo.json").exists():
        trial = parse(read(directory / "demo.json"))
        require(
            trial["version"] == 1
            and trial["scope"] == "research-only"
            and trial["checkpoint"] == report["checkpoint"],
            "demo",
            "Wrong checkpoint.",
        )
        refs = {row["id"]: row for row in report["test"]["ensemble"]["rows"]}
        require(
            len(trial["cli"]) == 6 and len({row["source"] for row in trial["cli"]}) == 6,
            "demo",
            "Incorrect file count.",
        )
        for row in (*trial["cli"], trial["browser"]):
            require(
                row["source"] in refs
                and row["span_count"] == len(refs[row["source"]]["spans"])
                and row["status"] == "uncertain"
                and row["confirmed"] is False
                and row["speech"] is False,
                "demo",
                "Wrong observation or approval.",
            )
        result["file_replays"] = 6
        result["browser_replays"] = 1
    if cache and weights:
        result["replayed"] = replay(cache, weights, manifest, report)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", type=Path, default=EVIDENCE)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--weights", type=Path)
    args = parser.parse_args()
    print(check(args.directory, args.cache, args.weights))
