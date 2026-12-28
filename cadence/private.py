"""Local research fitting. Checkpoint output stays private, outside release inputs."""

from pathlib import Path
import numpy as np
from .errors import require
from .io import parse, encode, sha, read, create
from .rights import freeze
from .vision import Landmarks, SIZE
from .features import Motion
from .video import frames
from .model import Encoder, Sample, train
from .metrics import align
from .beam import Beam
from .captions import clean
from .phrases import fit as phrase_table, validate_targets


def labels(data, task):
    raw = parse(data)
    require(
        isinstance(raw, dict)
        and set(raw) in ({"version", "tokens"}, {"version", "tokens", "targets"})
        and raw["version"] == 1,
        "annotation",
        "Invalid annotation.",
    )
    validate_targets(raw.get("targets", {}))
    tokens = raw["tokens"]
    require(
        isinstance(tokens, list)
        and 1 <= len(tokens) <= 64
        and (task == "continuous" or len(tokens) == 1),
        "annotation",
        "Wrong label count.",
    )
    for item in tokens:
        require(
            isinstance(item, dict)
            and set(item) == {"text", "start", "end"}
            and clean(item["text"]) == item["text"]
            and len(item["text"]) <= 48
            and " " not in item["text"],
            "annotation",
            "Expected one token per item.",
        )
        a, b = item["start"], item["end"]
        require(
            (a is None and b is None)
            or (type(a) is int and type(b) is int and 0 <= a < b <= 120000),
            "annotation",
            "Invalid annotation bounds.",
        )
    return tokens


def sample(data, tokens, vocab, detector):
    motion = Motion()
    vectors = []
    times = []
    for frame in frames(data):
        require(
            not times or frame.start == times[-1][1], "gap", "Segment clips at gaps before fitting."
        )
        obs = detector.observe(frame)
        vectors.append(motion.push(frame, obs))
        times.append((frame.start, frame.end))
    windows = []
    for token in tokens:
        if token["start"] is None:
            windows.append(None)
            continue
        ids = [i for i, (a, b) in enumerate(times) if a < token["end"] and b > token["start"]]
        require(ids and token["end"] <= times[-1][1], "annotation", "Window outside recording.")
        windows.append((ids[0], ids[-1] + 1))
    return Sample(np.stack(vectors), tuple(vocab.index(t["text"]) for t in tokens), tuple(windows))


def fit(manifest, approved, directory, models, destination, seed):
    plan = freeze(parse(read(manifest)), approved)
    require(
        len(plan.rows) <= 96 and all(r["source"] != "probe" for r in plan.rows),
        "budget",
        "Use up to 96 private clips.",
    )
    tasks = {r["task"] for r in plan.rows}
    require(len(tasks) == 1, "task", "Fit one task at a time.")
    task = tasks.pop()
    annotations = {}
    vocabulary = set()
    pairs = []
    for row in plan.rows:
        name = row["id"]
        require(
            Path(name).name == name and name not in (".", ".."), "input", "Invalid recording ID."
        )
        label = read(directory / (name + ".json"), 64 * 1024)
        require(sha(label) == row["annotation"], "input", "Annotation changed.")
        annotations[name] = labels(label, task)
        if row["split"] == "train":
            pairs.append(([t["text"] for t in annotations[name]], parse(label).get("targets", {})))
            vocabulary.update(t["text"] for t in annotations[name])
    vocab = ["", *sorted(vocabulary)]
    require(2 <= len(vocab) <= 512, "model", "Invalid training vocabulary.")
    require(
        all(t["text"] in vocabulary for group in annotations.values() for t in group),
        "model",
        "Evaluation vocabulary contains unseen tokens.",
    )
    partitions = {"train": [], "dev": [], "test": []}
    total = 0
    for row in plan.rows:
        name = row["id"]
        data = read(directory / (name + ".mp4"))
        require(sha(data) == row["video"], "input", "Recording changed.")
        with Landmarks(models) as detector:
            example = sample(data, annotations[name], vocab, detector)
        total += len(example.features)
        require(total <= 12000, "budget", "Training frame budget exceeded.")
        partitions[row["split"]].append(example)
    model, trace = train(partitions["train"], len(vocab), seed)
    scores = {}
    for split, items in partitions.items():
        errors = 0
        for item in items:
            search = Beam()
            for i, score in enumerate(model.sequence(item.features)[1]):
                hits = search.push(score, i, i + 1)
            errors += sum(op.kind != "match" for op in align(item.target, [h.symbol for h in hits]))
        scores[split] = {
            "clips": len(items),
            "tokens": sum(len(item.target) for item in items),
            "edits": errors,
        }
    report = {
        "version": 1,
        "task": task,
        "training": trace,
        "manifest": plan.digest,
        "scores": scores,
        "vocab": vocab,
        "phrases": phrase_table(pairs),
        "private": True,
        "weights": model.save().hex(),
    }
    create(destination, encode(report))
    return {"task": task, "scores": scores, "training": trace, "sha256": sha(encode(report))}


def load(path, digest):
    data = read(path, 8 * 1024**2)
    require(sha(data) == digest, "approval", "Model digest mismatch.")
    report = parse(data)
    from .continuous import SCHEMA, checkpoint

    if report.get("schema") == SCHEMA:
        model = checkpoint(path, digest)
        return model, model.vocabulary
    require(
        report.get("private") is True
        and report.get("task") == "continuous"
        and report.get("version") == 1,
        "model",
        "Expected private continuous checkpoint.",
    )
    vocab = report["vocab"]
    require(
        vocab[0] == "" and all(clean(s) == s for s in vocab[1:]), "model", "Invalid vocabulary."
    )
    model = Encoder.load(bytes.fromhex(report["weights"]), 2 * SIZE, len(vocab))
    model.phrases = report["phrases"]
    return model, vocab
