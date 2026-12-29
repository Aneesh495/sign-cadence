"""Choose the expanded model on validation only, then open a separate held-out audit."""

import argparse
from collections import Counter
from pathlib import Path
from cadence.classifier import load, CATEGORIES, encode_weights
from cadence.io import read, parse, encode, create, sha
from cadence.errors import require
from cadence.gesture import describe_motion
from cadence.isolated import MAX_CLIP_MS
from .pop_wide import plan, NOVEL
from .pop_verify import EVIDENCE
from .pop_audit import COMPARISON
from .pop_motion import rows, utility, candidate
from .pop_compare import run_one


def collect(folder, splits):
    base = read(EVIDENCE / "manifest.json")
    fresh = read(COMPARISON / "fresh-manifest.json")
    seen = {r["sha256"] for r in parse(base)["clips"]}
    seen.update(r["id"] for r in parse(fresh)["clips"])
    signer_splits = {}
    groups = {}
    data = {key: [] for key in splits}
    refs = []
    skipped = []
    blocks = []
    for split, sign, index, total in plan():
        if split not in splits:
            continue
        filename = f"{split}-{sign}-{index:02}.json"
        block = parse(read(folder / filename))
        blocks.append(
            dict(split=split, sign=sign, index=index, denominator=total, count=len(block))
        )
        for record in block:
            key = record["sha256"]
            require(
                record["sign"] == sign and record["split"] == split, "source", "Incorrect range."
            )
            signer = record["signer"]
            require(
                signer_splits.setdefault(signer, split) == split,
                "leakage",
                "Participant crossover.",
            )
            if key in seen:
                skipped.append(dict(id=key, split=split, sign=sign, index=index))
                continue
            seen.add(key)
            samples = record.get("frames", [])
            ref = {k: v for k, v in record.items() if k not in ("signer", "frames")}
            ref.update(
                features_sha256=sha(encode(samples)),
                frames=len(samples),
                group=groups.setdefault(signer, len(groups) + 1),
                index=index,
            )
            refs.append(ref)
            desc = None
            if (
                "error" not in record
                and record["end"] <= MAX_CLIP_MS
                and not any(f["quality"] == "multiple-people" for f in samples)
            ):
                desc = describe_motion([f["vector"] for f in samples])
            data[split].append((ref, desc))
    for split in splits:
        require(
            set(NOVEL[split]) <= {r["sign"] for r, _ in data[split]},
            "coverage",
            "Missing unfamiliar sign.",
        )
    return data, dict(
        version=1,
        base=sha(base),
        fresh=sha(fresh),
        clips=refs,
        skipped=skipped,
        blocks=blocks,
        groups=dict(Counter(signer_splits.values())),
    )


def fit(cache, folder, out):
    extra, source = collect(folder, ("train", "val"))
    train = rows(cache, "train") + extra["train"]
    val = rows(cache, "val") + extra["val"]
    choices = {}
    nets = {}
    baseline = run_one(load(), val, "shape")
    for variant in ("shape", "motion"):
        nets[variant], choices[variant] = candidate(train, val, variant)
        print(variant, choices[variant]["summary"], utility(choices[variant]), flush=True)
    best = max(choices, key=lambda name: utility(choices[name]))
    weights = encode_weights(nets[best])
    result = choices[best]
    config = dict(
        version=2,
        labels=CATEGORIES,
        sha256=sha(weights),
        variant=best,
        manifest=sha(encode(source)),
        threshold=result["threshold"],
        margin=result["margin"],
    )
    report = dict(
        candidates=choices,
        baseline=baseline,
        config=config,
        decision="expanded" if utility(result) > utility(baseline) else "original",
    )
    out.mkdir(exist_ok=False)
    create(out / "development-manifest.json", encode(source))
    create(out / "development.json", encode(report))
    create(out / "wide.json", encode(config))
    create(out / "wide.npz", weights)
    print("baseline", baseline["summary"], utility(baseline))
    print("choice", best, report["decision"], config)


def audit(cache, folder, out):
    source = read(out / "development-manifest.json")
    report = read(out / "development.json")
    config = parse(report)["config"]
    require(
        sha(source) == config["manifest"] and parse(read(out / "wide.json")) == config,
        "source",
        "Development changed.",
    )
    items, manifest = collect(folder, ("test",))
    require(
        not {r["sha256"] for r in parse(source)["clips"]}.intersection(
            r["sha256"] for r in manifest["clips"]
        ),
        "leakage",
        "Shared video.",
    )
    manifest["development"] = sha(report)
    expanded = load(out, "wide")
    results = dict(
        original=run_one(load(), items["test"], "shape"),
        expanded=run_one(expanded, items["test"], config["variant"]),
    )
    # Re-score the original test population separately from the untouched audit.
    retrospective = run_one(expanded, rows(cache, "test"), config["variant"])
    create(out / "retrospective.json", encode(retrospective))
    create(out / "audit-manifest.json", encode(manifest))
    create(out / "audit.json", encode(dict(inputs=sha(encode(manifest)), results=results)))
    for name, run in results.items():
        print(name, run["summary"], utility(run))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("extra", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--audit", action="store_true")
    args = p.parse_args()
    if args.audit:
        audit(args.base, args.extra, args.output)
    else:
        fit(args.base, args.extra, args.output)
