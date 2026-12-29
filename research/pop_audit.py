"""Verify the development decision, fresh samples and recorded camera replay."""

from collections import Counter
from .pop_extract import NEGATIVES
from cadence.classifier import SEEDS, CATEGORIES
from cadence.io import parse, read, sha
from cadence.isolated import LABELS
from cadence.errors import require
from cadence.rights import is_hash
from .pop_verify import EVIDENCE, check_records
from .pop_fit import evaluate, choose
from .pop_extra import EXTRA, ROOT
from .pop_motion import utility

COMPARISON = EVIDENCE.parent / "comparison"


def audit_run(run, clips, split, config, negatives):
    counts = check_records(run["rows"], clips, split, config, negatives)
    require(
        all(counts[k] == run["summary"][k] for k in counts)
        and run["summary"] == evaluate(run["rows"], config["threshold"], config["margin"]),
        "metrics",
        "Different totals.",
    )
    decisions = Counter()
    for row in run["rows"]:
        scores = row["score"]
        label = None
        if scores and not row["quality"]:
            first, second = sorted(scores, reverse=True)[:2]
            best = CATEGORIES[scores.index(first)]
            if (
                best in LABELS
                and first >= config["threshold"]
                and first - second >= config["margin"]
            ):
                label = best
        decisions[label or "abstain"] += 1
        if "suggested" in row:
            reason = None if label else row["quality"] or "unsupported-or-ambiguous"
            require(
                row["suggested"] == label and row["reason"] == reason,
                "decision",
                "Incorrect suggestion.",
            )
    if "decisions" in run:
        require(decisions == run["decisions"], "decision", "Incorrect counts.")
    return counts


def development(base, original, directory):
    candidates = parse(read(directory / "development.json"))
    require(set(candidates) == {"motion", "shape"}, "model", "Missing comparison.")
    for key, run in candidates.items():
        require(
            run["variant"] == key
            and [t["seed"] for t in run["steps"]] == list(SEEDS)
            and all(
                t["steps"] == 990 and len(t["loss"]) == 110 and is_hash(t["sha256"])
                for t in run["steps"]
            )
            and choose(run["validation"]) == (run["threshold"], run["margin"]),
            "training",
            "Invalid experiment.",
        )
        audit_run({**run, "rows": run["validation"]}, base["clips"], "val", run, NEGATIVES)
    best = max(candidates, key=lambda name: utility(candidates[name]))
    test = parse(read(directory / "test.json"))
    require(
        best == "shape"
        and candidates[best]["validation"] == original["validation"]
        and test["config"] == {**original["config"], "variant": best, "version": 2}
        and test["runs"]
        == {
            str(r["seed"]): {"rows": r["rows"], "summary": r["summary"]}
            for r in original["runs"][:-1]
        },
        "selection",
        "Selected model differs from the published baseline.",
    )
    audit_run(
        {**test["runs"]["ensemble"], "decisions": test["decisions"]},
        base["clips"],
        "test",
        test["config"],
        NEGATIVES,
    )
    return test["config"]


def camera(base, digest, trial, config):
    refs = {r["sha256"]: r["sign"] for r in base["clips"] if r["split"] == "test"}
    require(
        trial["mode"] == "recorded-video-jpeg-replay"
        and trial["input"] == digest
        and Counter(r["target"] for r in trial["records"]) == Counter((*LABELS, *base["unknown"])),
        "camera",
        "Unexpected source.",
    )
    counts = Counter()
    for row in trial["records"]:
        times = row["stamps"]
        require(
            refs[row["id"]] == row["target"]
            and row["confirmed"] is False
            and row["deleted"] is True
            and row["speech"] is False
            and is_hash(row["camera_digest"])
            and len(times) == row["frames"] == row["sampled"]
            and times[0] == 0
            and all(b - a >= 85 for a, b in zip(times, times[1:]))
            and row["paused_at"] in times[1:],
            "camera",
            "Invalid replay.",
        )
        require(row.get("model", config["sha256"]) == config["sha256"], "camera", "Wrong model.")
        result = row["result"]
        label = result["label"]
        if label:
            require(
                label in LABELS
                and result["score"] >= config["threshold"]
                and result["margin"] >= config["margin"],
                "camera",
                "Invalid label.",
            )
        counts["abstained" if not label else "correct" if label == row["target"] else "wrong"] += 1
    return dict(counts)


def check(directory=COMPARISON):
    source = read(EVIDENCE / "manifest.json")
    base = parse(source)
    original = parse(read(EVIDENCE / "report.json"))
    selected = development(base, original, directory)
    fresh = read(directory / "fresh-manifest.json")
    data = parse(fresh)
    report = parse(read(directory / "fresh-report.json"))
    require(
        data["source"] == ROOT
        and data["license"] == "CC-BY-4.0"
        and data["split"] == "test"
        and data["base_manifest"] == sha(source)
        and report["inputs"] == sha(fresh)
        and report["original"] == original["config"]
        and report["selected"] == selected
        and report["results"]["original"] == report["results"]["selected"],
        "source",
        "Invalid comparison.",
    )
    refs = {r["id"]: r for r in data["clips"]}
    require(
        len(refs) == len(data["clips"])
        and not set(refs).intersection(r["sha256"] for r in base["clips"])
        and all(is_hash(k) and is_hash(v["feature_hash"]) for k, v in refs.items())
        and {r["sign"] for r in refs.values()} == set(LABELS + EXTRA)
        and len({r["group"] for r in refs.values()}) == data["signers"],
        "coverage",
        "Unexpected sample.",
    )
    for duplicate in data["repeated"]:
        item = refs[duplicate["id"]]
        require(
            item["offset"] == duplicate["offset"]
            and item["sign"] == duplicate["sign"]
            and item["block"] == 0
            and duplicate["block"] == 1,
            "overlap",
            "Invalid overlap.",
        )
    runs = [{"sha256": r["id"], "sign": r["sign"], "split": "test"} for r in refs.values()]
    counts = audit_run(report["results"]["selected"], runs, "test", selected, {"test": EXTRA})
    return {
        "verified": True,
        "sample": counts,
        "duplicates": len(data["repeated"]),
        "camera": camera(
            base, sha(source), parse(read(directory / "camera.json")), original["config"]
        ),
    }


if __name__ == "__main__":
    print(check())
