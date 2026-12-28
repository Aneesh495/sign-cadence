"""Private How2Sign experiment. The public report contains outcomes and hashes only."""

import argparse
from collections import Counter
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from time import perf_counter_ns
import numpy as np
from cadence.continuous import Decoder, Trajectory, SentenceModel, SCHEMA, UNKNOWN, checkpoint
from cadence.errors import require
from cadence.io import read, parse, encode, sha, create
from cadence.model import Sample, train
from cadence.evaluate import SEEDS
from cadence.metrics import align, changes
from .continuous_data import selection, tokens, LICENSE, SAMPLE_MS

EPOCHS = 22
BIASES = (-4, -3, -2, -1, 0, 1)


@dataclass
class Item:
    key: str
    words: list
    frames: list
    end: int
    features: np.ndarray


def dataset(path):
    import pyarrow.parquet as pq

    plan = read(path / "plan.json")
    raw = read(path / "metadata.parquet")
    spec = selection(raw)
    require(encode(spec) == plan, "source", "Frozen plan mismatch.")
    annotations = {
        r["file_name"]: tokens(r["sentence"]) for r in pq.read_table(BytesIO(raw)).to_pylist()
    }
    splits = {s: [] for s in ("train", "dev", "test")}
    parents = set()
    videos = set()
    manifest = []
    for row in spec["clips"]:
        require(row["parent"] not in parents, "leakage", "Duplicate parent video.")
        parents.add(row["parent"])
        words = annotations[row["path"]]
        require(sha(encode(words)) == row["words_sha256"], "source", "Annotation changed.")
        data = parse(read(path / (sha(row["path"].encode()) + ".json")))
        require(data["row"] == row, "source", "Wrong cached video.")
        if "error" in data:
            manifest.append({**row, "error": data["error"]})
            continue
        key = data["sha256"]
        require(key not in videos, "leakage", "Duplicate video.")
        videos.add(key)
        frames = data["frames"]
        track = Trajectory()
        features = np.stack([track.push(f["start"], f["vector"]) for f in frames])
        require(len(frames) >= 8 and data["end"] > frames[-1]["start"], "clock", "Bad alignment.")
        splits[row["split"]].append(Item(key, words, frames, data["end"], features))
        manifest.append(
            {
                **row,
                "id": key,
                "frames": len(frames),
                "decoded": data["decoded"],
                "end_ms": data["end"],
                "target_count": len(words),
                "features_sha256": sha(encode(frames)),
            }
        )
    require(all(splits.values()), "coverage", "Empty partition.")
    return splits, {**spec, "plan": sha(plan), "clips": manifest}


def vocabulary(items):
    frequencies = Counter(w for item in items for w in item.words)
    words = sorted(frequencies, key=lambda w: (-frequencies[w], w))[:96]
    return ["", UNKNOWN, *words]


def training(items, vocab):
    samples = []
    for item in items:
        target = tuple(vocab.index(w) if w in vocab else 1 for w in item.words)
        required = len(target) + sum(a == b for a, b in zip(target, target[1:]))
        if len(item.frames) >= required:
            samples.append(Sample(item.features, target))
    return samples


def run_sentence(model, item):
    decoder = Decoder(model)
    times = []
    for i, frame in enumerate(item.frames):
        end = item.frames[i + 1]["start"] if i + 1 < len(item.frames) else item.end
        start = perf_counter_ns()
        decoder.push(frame["start"], end, frame["vector"], frame["quality"])
        times.append((perf_counter_ns() - start) // 1000)
    hits = decoder.hits
    guess = [model.vocabulary[h.symbol] for h in hits]
    retractions = 0
    before = []
    for update in decoder.history:
        retractions += changes(before, update["symbols"])
        before = update["symbols"]
    return guess, {
        "spans": [[h.start, h.end] for h in hits],
        "confidence": [round(h.confidence, 7) for h in hits],
        "updates": len(decoder.history),
        "retractions": retractions,
        "decoder_us": times,
    }


def score(item, words, extra):
    edits = Counter(e.kind for e in align(item.words, words))
    return {
        "id": item.key,
        "target_count": len(item.words),
        "output_count": len(words),
        "operations": dict(edits),
        "unknown": words.count(UNKNOWN),
        "hypothesis_sha256": sha(encode(words)),
        **extra,
    }


def summarize(rows):
    edits = Counter()
    for r in rows:
        edits.update(r["operations"])
    total = sum(r["target_count"] for r in rows)
    errors = sum(edits[k] for k in ("insertion", "deletion", "substitution"))
    return {
        "clips": len(rows),
        "words": total,
        "errors": errors,
        "wer": round(errors / total, 6),
        "matches": edits["match"],
        "nonempty": sum(r["output_count"] > 0 for r in rows),
        "exact": sum(set(r["operations"]) == {"match"} for r in rows),
        "retractions": sum(r.get("retractions", 0) for r in rows),
        "updates": sum(r.get("updates", 0) for r in rows),
        "unknown": sum(r["unknown"] for r in rows),
    }


def evaluate(items, model):
    rows = [score(item, *run_sentence(model, item)) for item in items]
    return {"summary": summarize(rows), "rows": rows}


def baselines(train_set, test):
    prior = Counter(w for item in train_set for w in item.words).most_common(1)[0][0]
    features = np.stack([item.features.mean(0) for item in train_set])
    result = {}
    for kind in ("empty", "frequency", "retrieval"):
        rows = []
        for item in test:
            if kind == "empty":
                words = []
            elif kind == "frequency":
                words = [prior]
            else:
                index = np.argmin(np.linalg.norm(features - item.features.mean(0), axis=1))
                words = train_set[index].words
            rows.append(score(item, words, {}))
        result[kind] = {"summary": summarize(rows), "rows": rows}
    return result


def study(folder, dest):
    splits, manifest = dataset(folder)
    dest.mkdir(exist_ok=False)
    create(dest / "manifest.json", encode(manifest))
    vocab = vocabulary(splits["train"])
    samples = training(splits["train"], vocab)
    models = []
    traces = []
    for seed in SEEDS:
        net, trace = train(samples, len(vocab), seed, epochs=EPOCHS, rate=0.002)
        models.append(net)
        traces.append({**trace, "weights": sha(net.save())})
        print(seed, trace["steps"], trace["loss"][-1], flush=True)
    dev = {}
    for bias in BIASES:
        net = SentenceModel(models, vocab, bias, "")
        dev[str(bias)] = evaluate(splits["dev"], net)
    bias = min(BIASES, key=lambda val: (dev[str(val)]["summary"]["errors"], abs(val)))
    model_raw = encode(
        {
            "schema": SCHEMA,
            "source": sha(encode(manifest)),
            "license": LICENSE,
            "scope": "research-only",
            "sample_ms": SAMPLE_MS,
            "seeds": SEEDS,
            "vocabulary": vocab,
            "blank_bias": bias,
            "weights": [net.save().hex() for net in models],
        }
    )
    path = dest / "checkpoint.json"
    create(path, model_raw)
    model = checkpoint(path, sha(model_raw))
    runs = baselines(splits["train"], splits["test"])
    for seed, net in zip(SEEDS, models, strict=True):
        runs[str(seed)] = evaluate(splits["test"], SentenceModel([net], vocab, bias, ""))
    runs["ensemble"] = evaluate(splits["test"], model)
    report = {
        "version": 1,
        "scope": "research-only",
        "manifest": sha(encode(manifest)),
        "checkpoint": sha(model_raw),
        "vocabulary_size": len(vocab) - 2,
        "training": traces,
        "training_samples": len(samples),
        "dev": dev,
        "blank_bias": bias,
        "test": runs,
        "held_out_oov": sum(w not in vocab for item in splits["test"] for w in item.words),
    }
    create(dest / "report.json", encode(report))
    print("candidate", bias, "digest", sha(model_raw))
    for name, run in runs.items():
        print(name, run["summary"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    study(args.input, args.output)
