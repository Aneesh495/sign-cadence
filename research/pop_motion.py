"""Compare hand shape, path and fused encoders. Choose on development data only."""

from collections import Counter
from pathlib import Path
import argparse
import numpy as np
from cadence.classifier import train, ensemble, probabilities, encode_weights, SEEDS, CATEGORIES
from cadence.gesture import describe_motion
from cadence.isolated import MAX_CLIP_MS, Descriptor
from cadence.io import read, parse, sha, encode, create
from cadence.errors import require
from .pop_verify import EVIDENCE
from .pop_fit import choose, evaluate, predict, data


def rows(cache, split):
    source = parse(read(EVIDENCE / "manifest.json"))
    require(
        source["license"] == "CC-BY-4.0" and source["task"] == "isolated",
        "rights",
        "Unexpected study.",
    )
    data = []
    for row in source["clips"]:
        if row["split"] != split:
            continue
        record = parse(read(cache / (row["sha256"] + ".json")))
        samples = record["frames"]
        require(
            sha(encode(samples)) == row["features_sha256"] and len(samples) == row["frames"],
            "source",
            "Feature mismatch.",
        )
        desc = describe_motion([f["vector"] for f in samples])
        if row["end"] > MAX_CLIP_MS or any(f["quality"] == "multiple-people" for f in samples):
            desc = None
        data.append((row, desc))
    return data


def select(items, shape):
    if shape == "motion":
        return items
    return [
        (r, Descriptor(d.features[:45], d.frames, d.visible, d.hand_frames) if d else None)
        for r, d in items
    ]


def candidate(train_set, validation, variant):
    x, y = data(select(train_set, variant))
    models = []
    traces = []
    for seed in SEEDS:
        net, trace = train(x, y, seed)
        models.append(net)
        traces.append({**trace, "sha256": sha(encode_weights([net]))})
    records = predict(select(validation, variant), lambda v: ensemble(v, models))
    threshold, margin = choose(records)
    result = evaluate(records, threshold, margin)
    return models, {
        "variant": variant,
        "steps": traces,
        "threshold": threshold,
        "margin": margin,
        "train_samples": len(x),
        "validation": records,
        "summary": result,
    }


def utility(record):
    summary = record["summary"]
    return 4 * summary["correct_accepted"] - 3 * (summary["accepted"] + summary["unknown_accepted"])


def fit(cache, out):
    train_set = rows(cache, "train")
    validation = rows(cache, "val")
    metrics = {}
    models = {}
    for variant in ("shape", "motion"):
        models[variant], metrics[variant] = candidate(train_set, validation, variant)
        print(variant, metrics[variant]["summary"], flush=True)
    best = max(metrics, key=lambda key: utility(metrics[key]))
    weights = encode_weights(models[best])
    decision = metrics[best]
    config = {
        "version": 2,
        "variant": best,
        "labels": CATEGORIES,
        "sha256": sha(weights),
        "threshold": decision["threshold"],
        "margin": decision["margin"],
        "manifest": sha(read(EVIDENCE / "manifest.json")),
    }
    out.mkdir(exist_ok=False)
    create(out / "selected.json", encode(config))
    create(out / "selected.npz", weights)
    create(out / "development.json", encode(metrics))
    print("selected", best, flush=True)


def evaluate_test(cache, out):
    from cadence.classifier import load

    config = parse(read(out / "selected.json"))
    require(config["manifest"] == sha(read(EVIDENCE / "manifest.json")), "source", "Study changed.")
    model = load(out, "selected")
    held = select(rows(cache, "test"), config["variant"])
    runs = {}
    for name, net in zip(SEEDS, model.networks, strict=True):
        record = predict(held, lambda x: probabilities(x, net))
        runs[str(name)] = {
            "rows": record,
            "summary": evaluate(record, model.threshold, model.margin),
        }
    record = predict(held, lambda x: ensemble(x, model.networks))
    runs["ensemble"] = {"rows": record, "summary": evaluate(record, model.threshold, model.margin)}
    decisions = Counter()
    for (r, d), row in zip(held, record, strict=True):
        guess = model.predict(d)
        decisions[guess.label or "abstain"] += 1
        require(
            guess.label is None or guess.label == CATEGORIES[np.argmax(row["score"])],
            "decision",
            "Wrong output.",
        )
    create(
        out / "test.json", encode({"config": config, "decisions": dict(decisions), "runs": runs})
    )
    print(runs["ensemble"]["summary"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    (evaluate_test if args.test else fit)(args.cache, args.output)
