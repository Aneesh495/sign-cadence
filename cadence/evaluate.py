"""Fit independent probe encoders. Test rows never enter fitting or model selection."""

import argparse
from pathlib import Path
from time import perf_counter_ns
import platform
import resource
import numpy as np

from .corpus import PATHS, TASKS, VOCAB, generate, features
from .beam import Beam
from .boundary import fit, refine
from .metrics import align, changes, summarize
from .model import train
from .io import encode, create, sha
from .errors import require

SEEDS = (17, 43, 109)
EPOCHS = 8


def score(case, sample, clock, model=None, centers=None, boundary=None):
    beam = Beam()
    prior = ()
    changes_count = updates = 0
    state = None
    durations = []
    for row, (start, end, _) in zip(sample.features, clock, strict=True):
        tick = perf_counter_ns()
        if model is not None:
            state, scores = model.step(row, state)
        else:
            scores = -4 * np.mean((centers - row) ** 2, axis=1)
            scores = (scores - scores.mean()) * 30
        hits = beam.push(scores, start, end)
        current = tuple(h.symbol for h in hits)
        if current != prior:
            changes_count += changes(prior, current)
            updates += 1
            prior = current
        durations.append((perf_counter_ns() - tick) // 1000)
    if boundary is not None:
        hits = refine(hits, clock, sample.features, boundary)
    match = align(sample.target, prior)
    deltas = []
    for edit in match:
        if edit.kind == "match":
            start, end, _ = case.annotations[edit.expected]
            hit = hits[edit.observed]
            deltas.extend([abs(start - hit.start), abs(end - hit.end)])
    return dict(
        id=case.row["id"],
        target=sample.target,
        observed=prior,
        spans=[[h.start, h.end] for h in hits],
        boundary_ms=deltas,
        errors=sum(e.kind != "match" for e in match),
        retractions=changes_count,
        updates=updates,
        confidence=round(beam.confidence(), 6),
        profile="occluded" if any(q != "clear" for _, _, q in clock) else "clear",
        timing_us=durations,
    )


def baseline(train_rows):
    """Nearest centroid uses the same visual input. Only timed labels supervise it."""
    vectors = [[] for _ in VOCAB]
    for sample in train_rows:
        labels = np.full(len(sample.features), -1)
        for window, token in zip(sample.windows, sample.target, strict=True):
            if window:
                a, b = window
                labels[a:b] = token
                labels[b : b + 2] = 0
        for k in range(len(VOCAB)):
            vectors[k].extend(sample.features[labels == k])
    return np.stack([np.mean(group, axis=0) for group in vectors])


def campaign(out):
    out.mkdir(exist_ok=False)
    report = {
        "version": 1,
        "seeds": SEEDS,
        "epochs": EPOCHS,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "experiments": [],
    }
    for task in TASKS:
        manifest, cases = generate(task)
        create(out / (task + ".json"), encode(manifest))
        features_by_id = {case.row["id"]: features(case) for case in cases}
        for path in PATHS:
            splits = {key: [] for key in ("train", "dev", "test")}
            for case in cases:
                samples, clock = features_by_id[case.row["id"]]
                splits[case.row["split"]].append((case, samples[path], clock))
            inputs = [sample for _, sample, _ in splits["train"]]
            boundary = fit(inputs)
            create(out / f"{task}-{path}-boundary.json", encode(boundary.tolist()))
            for seed in (None, *SEEDS):
                entry = {"task": task, "path": path, "manifest": sha(encode(manifest))}
                options = {}
                if seed is None:
                    options["centers"] = baseline(inputs)
                    entry["method"] = "centroid"
                else:
                    model, trace = train(inputs, len(VOCAB), seed, epochs=EPOCHS)
                    options["model"] = model
                    options["boundary"] = boundary
                    entry.update(method="ctc", training=trace, checkpoint=sha(model.save()))
                    create(out / f"{task}-{path}-{seed}.npz", model.save())
                entry["rows"] = [score(*record, **options) for record in splits["test"]]
                entry["summary"] = summarize(entry["rows"])
                entry["profiles"] = {
                    p: summarize([r for r in entry["rows"] if r["profile"] == p])
                    for p in ("clear", "occluded")
                }
                report["experiments"].append(entry)
                print(task, path, seed, entry["summary"], flush=True)
    report["peak_rss"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    create(out / "report.json", encode(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    campaign(args.out)
