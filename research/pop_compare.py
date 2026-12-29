"""A second set of clips, with original and motion models scored on the same video."""

from pathlib import Path
from collections import Counter
import argparse
import numpy as np
from cadence.classifier import load, ensemble, CATEGORIES
from cadence.gesture import describe_motion
from cadence.isolated import LABELS, MAX_CLIP_MS
from cadence.io import read, parse, sha, encode, create
from cadence.errors import require
from .pop_extra import EXTRA, ROOT
from .pop_verify import EVIDENCE
from .pop_motion import select
from .pop_fit import predict, evaluate


def secondary(folder):
    manifest = parse(read(EVIDENCE / "manifest.json"))
    known = {r["sha256"] for r in manifest["clips"]}
    group = {}
    items = []
    refs = []
    repeated = []
    unique = {}
    for name in (*LABELS, *EXTRA):
        for n in range(2):
            rows = parse(read(folder / f"{name}-{n}.json"))
            for item in rows:
                require(
                    item["sign"] == name and item["id"] not in known,
                    "leakage",
                    "Duplicate or incorrect extra clip.",
                )
                if item["id"] in unique:
                    require(unique[item["id"]] == item, "leakage", "Conflicting clip metadata.")
                    repeated.append(
                        {"id": item["id"], "sign": name, "block": n, "offset": item["offset"]}
                    )
                    continue
                unique[item["id"]] = item
                ref = {k: v for k, v in item.items() if k not in ("signer", "frames")}
                ref.update(
                    group=group.setdefault(item["signer"], len(group) + 1),
                    block=n,
                    feature_hash=sha(encode(item.get("frames", []))),
                    sampled=len(item.get("frames", [])),
                )
                desc = None
                if (
                    "error" not in item
                    and item["end"] <= MAX_CLIP_MS
                    and not any(f["quality"] == "multiple-people" for f in item["frames"])
                ):
                    desc = describe_motion([f["vector"] for f in item["frames"]])
                items.append(({"sha256": item["id"], "sign": name}, desc))
                refs.append(ref)
    require(
        set(r["sign"] for r in refs) == set(LABELS + EXTRA), "coverage", "Incomplete fresh sample."
    )
    return items, {
        "version": 1,
        "source": ROOT,
        "license": "CC-BY-4.0",
        "split": "test",
        "signers": len(group),
        "base_manifest": sha(read(EVIDENCE / "manifest.json")),
        "clips": refs,
        "repeated": repeated,
    }


def run_one(model, items, variant):
    rows = predict(select(items, variant), lambda d: ensemble(d, model.networks))
    decisions = Counter()
    for (_, d), row in zip(select(items, variant), rows, strict=True):
        match = model.predict(d)
        decisions[match.label or "abstain"] += 1
        row["suggested"] = match.label
        row["reason"] = match.reason
        if match.label:
            require(
                CATEGORIES[np.argmax(row["score"])] == match.label, "model", "Invalid decision."
            )
    return {
        "summary": evaluate(rows, model.threshold, model.margin),
        "decisions": dict(decisions),
        "rows": rows,
    }


def study(folder, selection, out):
    fresh, manifest = secondary(folder)
    config = parse(read(selection / "selected.json"))
    ref = parse(read(EVIDENCE / "report.json"))["config"]
    original = load()
    updated = load(selection, "selected")
    results = {
        "original": run_one(original, fresh, "shape"),
        "selected": run_one(updated, fresh, config["variant"]),
    }
    data = {
        "version": 1,
        "inputs": sha(encode(manifest)),
        "original": ref,
        "selected": config,
        "results": results,
    }
    out.mkdir(exist_ok=False)
    create(out / "manifest.json", encode(manifest))
    create(out / "report.json", encode(data))
    for key, result in results.items():
        print(key, result["summary"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("selection", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    study(a.folder, a.selection, a.out)
