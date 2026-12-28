"""Fit on the official train subset, set rejection rules on validation, score test once."""

from collections import Counter
from pathlib import Path
import argparse
import numpy as np

from cadence.classifier import train, SEEDS, encode_weights, ensemble, probabilities
from cadence.isolated import describe, quality, LABELS, MAX_CLIP_MS
from cadence.io import read, parse, encode, create, sha
from cadence.errors import require
from cadence.vision import TASKS
from .pop_extract import ROOT, UNKNOWN, SPLITS, SAMPLE_MS, NEGATIVES, NEGATIVE_RANGES
from cadence.classifier import CATEGORIES


def dataset(folder):
    splits = {key: [] for key in SPLITS}
    people = {key: set() for key in SPLITS}
    seen = set()
    manifest = []
    groups = {}
    for path in sorted(folder.glob("*.json")):
        for row in parse(read(path)):
            split = row["split"]
            require(
                split in splits and row["sign"] in LABELS + NEGATIVES[split],
                "scope",
                "Unexpected data.",
            )
            require(row["sha256"] not in seen, "leakage", "Duplicate video.")
            seen.add(row["sha256"])
            people[split].add(row["signer"])
            info = {k: v for k, v in row.items() if k not in ("frames", "signer")}
            info["group"] = groups.setdefault(row["signer"], len(groups) + 1)
            info["frames"] = len(row.get("frames", []))
            info["features_sha256"] = sha(encode(row.get("frames", [])))
            manifest.append(info)
            if "error" in row:
                splits[split].append((row, None))
                continue
            descriptor = describe([f["vector"] for f in row["frames"]])
            if row["end"] > MAX_CLIP_MS or any(
                f["quality"] == "multiple-people" for f in row["frames"]
            ):
                descriptor = None
            splits[split].append((row, descriptor))
    for key in splits:
        require(
            people[key] and not any(people[key] & people[k] for k in splits if k != key),
            "leakage",
            "Empty split or signer overlap.",
        )
    return splits, manifest, {k: len(v) for k, v in people.items()}


def data(rows):
    selected = [(r, d) for r, d in rows if d is not None]
    return np.array([d.features for _, d in selected]), np.array(
        [LABELS.index(r["sign"]) if r["sign"] in LABELS else len(LABELS) for r, _ in selected]
    )


def predict(rows, model):
    records = []
    for row, d in rows:
        if d is None:
            score = None
        else:
            score = model(d.features)
        records.append(
            {
                "id": row["sha256"],
                "reference": row["sign"],
                "quality": quality(d),
                "score": None if score is None else score.tolist(),
            }
        )
    return records


def evaluate(records, threshold, margin):
    total = correct = accepted = accurate = unknown = unknown_accepted = 0
    by_class = Counter()
    errors = Counter()
    for row in records:
        target = row["reference"]
        p = row["score"]
        if target in LABELS:
            total += 1
        else:
            unknown += 1
        if p is None:
            continue
        first, second = np.argsort(-np.array(p))[:2]
        label = CATEGORIES[first]
        correct += int(label == target)
        if (
            label == "other"
            or row["quality"]
            or p[first] < threshold
            or p[first] - p[second] < margin
        ):
            continue
        if target in LABELS:
            accepted += 1
            accurate += int(label == target)
            by_class[target] += 1
            if label != target:
                errors[target + "->" + label] += 1
        else:
            unknown_accepted += 1
    return dict(
        known=total,
        correct=correct,
        accepted=accepted,
        correct_accepted=accurate,
        unknown=unknown,
        unknown_accepted=unknown_accepted,
        by_class=dict(by_class),
        errors=dict(errors),
    )


def choose(records):
    best = (float("-inf"), 0, 0)
    for threshold in [0.75, 0.80, 0.85, 0.90, 0.95, 0.97, 0.99]:
        for margin in [0.1, 0.2, 0.3, 0.4]:
            result = evaluate(records, threshold, margin)
            # Penalize an incorrect suggestion three times more than a missed suggestion.
            value = 4 * result["correct_accepted"] - 3 * (
                result["accepted"] + result["unknown_accepted"]
            )
            best = max(best, (value, threshold, margin))
    return best[1:]


def study(folder, out):
    splits, manifest, groups = dataset(folder)
    require(
        all(
            len(list(folder.glob(f"{split}-{sign}-*.json")))
            == (count if sign in LABELS else NEGATIVE_RANGES[split])
            for split, count in SPLITS.items()
            for sign in LABELS + NEGATIVES[split]
        ),
        "coverage",
        "Missing archive blocks.",
    )
    out.mkdir(exist_ok=False)
    declaration = {
        "version": 1,
        "source": ROOT,
        "dataset": "PopSign ASL v1.0",
        "license": "CC-BY-4.0",
        "task": "isolated",
        "known": LABELS,
        "unknown": UNKNOWN,
        "negatives": NEGATIVES,
        "sample_ms": SAMPLE_MS,
        "tasks": TASKS,
        "signers": groups,
        "clips": manifest,
    }
    create(out / "manifest.json", encode(declaration))
    x, y = data(splits["train"])
    networks = []
    traces = []
    for seed in SEEDS:
        model, trace = train(x, y, seed)
        networks.append(model)
        traces.append(trace)
    weights = encode_weights(networks)
    create(out / "isolated.npz", weights)
    validation = predict(splits["val"], lambda x: ensemble(x, networks))
    threshold, margin = choose(validation)
    config = {
        "version": 1,
        "labels": CATEGORIES,
        "sha256": sha(weights),
        "threshold": threshold,
        "margin": margin,
        "manifest": sha(encode(declaration)),
    }
    create(out / "isolated.json", encode(config))
    report = {
        "version": 1,
        "config": config,
        "training": traces,
        "signers": groups,
        "train_samples": len(x),
        "validation_summary": evaluate(validation, threshold, margin),
        "validation": validation,
        "runs": [],
    }
    for seed, model in zip(SEEDS, networks, strict=True):
        rows = predict(splits["test"], lambda x: probabilities(x, model))
        report["runs"].append(
            {"seed": seed, "rows": rows, "summary": evaluate(rows, threshold, margin)}
        )
    test = predict(splits["test"], lambda x: ensemble(x, networks))
    report["runs"].append(
        {"seed": "ensemble", "rows": test, "summary": evaluate(test, threshold, margin)}
    )
    centers = np.stack([x[y == k].mean(axis=0) for k in range(len(CATEGORIES))])
    scale = np.maximum(x.std(axis=0), 0.04)

    def nearest(vector):
        score = -np.mean(((vector - centers) / scale) ** 2, axis=1)
        p = np.exp(score - score.max())
        return p / p.sum()

    base = predict(splits["test"], nearest)
    report["runs"].append(
        {"seed": "centroid", "rows": base, "summary": evaluate(base, threshold, margin)}
    )
    create(out / "report.json", encode(report))
    print(groups, config)
    print("validation", evaluate(validation, threshold, margin))
    for result in report["runs"]:
        print(result["seed"], result["summary"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    study(args.data, args.out)
