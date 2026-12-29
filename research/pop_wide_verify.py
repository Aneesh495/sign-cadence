"""Verify the expanded classifier's selection and both held-out result sets."""

from collections import Counter
from cadence.classifier import ASSETS, CATEGORIES, SEEDS, DEFAULT_MODEL, load
from cadence.io import parse, read, sha
from cadence.rights import is_hash
from cadence.isolated import LABELS
from cadence.errors import require
from .pop_audit import COMPARISON, audit_run, camera
from .pop_verify import EVIDENCE, check_trials
from .pop_extract import NEGATIVES
from .pop_wide import plan, NOVEL
from .pop_motion import utility
from .pop_fit import choose

WIDE = EVIDENCE.parent / "wide"


def scope(manifest, splits, seen):
    expected = [key for key in plan() if key[0] in splits]
    blocks = manifest["blocks"]
    require(
        [(r["split"], r["sign"], r["index"], r["denominator"]) for r in blocks] == expected,
        "coverage",
        "Plan changed.",
    )
    clips = manifest["clips"]
    counts = Counter((r["split"], r["sign"], r["index"]) for r in clips + manifest["skipped"])
    require(
        counts == Counter({(r["split"], r["sign"], r["index"]): r["count"] for r in blocks}),
        "coverage",
        "Missing video.",
    )
    groups = {}
    for row in clips:
        key = row["sha256"]
        require(
            is_hash(key)
            and is_hash(row["features_sha256"])
            and key not in seen
            and groups.setdefault(row["group"], row["split"]) == row["split"],
            "leakage",
            "Duplicate or shared group.",
        )
        seen.add(key)
    require(all(r["id"] in seen for r in manifest["skipped"]), "coverage", "Unexplained exclusion.")
    require(
        Counter(groups.values()) == manifest["groups"], "coverage", "Unexpected participant count."
    )
    for split in splits:
        actual = {r["sign"] for r in clips if r["split"] == split}
        require(
            actual == set(NOVEL[split] + (LABELS if split == "test" else ())),
            "coverage",
            "Missing label.",
        )
    return clips


def check(directory=WIDE):
    base = read(EVIDENCE / "manifest.json")
    fresh = read(COMPARISON / "fresh-manifest.json")
    original = parse(read(EVIDENCE / "report.json"))["config"]
    records = parse(base)["clips"]
    seen = {r["sha256"] for r in records} | {r["id"] for r in parse(fresh)["clips"]}
    development = read(directory / "development.json")
    report = parse(development)
    source = read(directory / "development-manifest.json")
    audit = read(directory / "audit-manifest.json")
    results = parse(read(directory / "audit.json"))
    config = report["config"]
    require(
        config == parse(read(ASSETS / "wide.json"))
        and config["manifest"] == sha(source)
        and config["labels"] == list(CATEGORIES)
        and parse(audit)["development"] == sha(development)
        and results["inputs"] == sha(audit),
        "source",
        "Invalid source binding.",
    )
    require(
        DEFAULT_MODEL == "wide" and load(ASSETS, DEFAULT_MODEL).digest == config["sha256"],
        "model",
        "Active checkpoint changed.",
    )
    for manifest in (parse(source), parse(audit)):
        require(
            manifest["base"] == sha(base) and manifest["fresh"] == sha(fresh),
            "source",
            "Original study changed.",
        )
    dev = scope(parse(source), ("train", "val"), seen)
    held = scope(parse(audit), ("test",), seen)
    negatives = {s: NEGATIVES[s] + NOVEL[s] for s in NOVEL}
    audit_run(report["baseline"], records + dev, "val", original, negatives)
    options = report["candidates"]
    require(set(options) == {"shape", "motion"}, "model", "Missing comparison.")
    for variant, run in options.items():
        require(
            run["variant"] == variant
            and [t["seed"] for t in run["steps"]] == list(SEEDS)
            and all(
                t["steps"] == 110 * ((run["train_samples"] + 23) // 24)
                and len(t["loss"]) == 110
                and all(x > 0 for x in t["loss"])
                and is_hash(t["sha256"])
                for t in run["steps"]
            )
            and choose(run["validation"]) == (run["threshold"], run["margin"]),
            "training",
            "Invalid run.",
        )
        audit_run({**run, "rows": run["validation"]}, records + dev, "val", run, negatives)
    best = max(options, key=lambda name: utility(options[name]))
    choice = options[best]
    winner = "expanded" if utility(choice) > utility(report["baseline"]) else "original"
    require(
        report["decision"] == winner
        and config["variant"] == best
        and all(config[k] == choice[k] for k in ("threshold", "margin")),
        "selection",
        "Wrong selection.",
    )
    earlier = parse(read(directory / "retrospective.json"))
    retrospective = audit_run(earlier, records, "test", config, negatives)
    for name in ("demo", "browser", "correction", "camera"):
        require((directory / (name + ".json")).is_file(), "integration", "Missing trial.")
    check_trials(directory, parse(base), config, earlier["rows"])
    trials = camera(parse(base), sha(base), parse(read(directory / "camera.json")), config)
    runs = results["results"]
    require(set(runs) == {"original", "expanded"}, "coverage", "Missing test.")
    return dict(
        verified=True,
        retrospective=retrospective,
        camera=trials,
        selection=winner,
        variant=best,
        original=audit_run(runs["original"], held, "test", original, negatives),
        expanded=audit_run(runs["expanded"], held, "test", config, negatives),
    )


if __name__ == "__main__":
    print(check())
