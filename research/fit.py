"""How2Sign research smoke run. Only training loss and aggregate counts leave memory."""

import argparse
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from time import monotonic
from collections import Counter
import numpy as np
import pyarrow.parquet as pq

from cadence.errors import require
from cadence.io import create, encode, sha, parse
from cadence.features import Motion, pixels
from cadence.model import Sample, train
from cadence.vision import Landmarks, TASKS
from cadence.video import frames
from cadence.evaluate import SEEDS
from cadence.metrics import align
from cadence.beam import Beam


def fetch(url, digest):
    with urlopen(url, timeout=30) as response:
        data = response.read(8_000_001)
    require(len(data) <= 8_000_000 and sha(data) == digest, "input", "Source mismatch.")
    return data


def run(directory):
    manifest = Path(__file__).with_name("how2sign.json").read_bytes()
    config = parse(manifest)
    require(
        config["license"] == "CC-BY-NC-4.0" and len(config["clips"]) == 3,
        "rights",
        "Study changed.",
    )
    base = config["clips"][0]["url"].split("/clips/")[0]
    metadata = fetch(base + "/metadata.parquet", config["metadata_sha256"])
    table = pq.read_table(BytesIO(metadata), columns=["sentence", "file_name", "split"])
    labels = {
        row["file_name"]: row["sentence"].lower().split()
        for row in table.to_pylist()
        if row["split"] == "train"
    }
    paths = [row["url"].removeprefix(base + "/") for row in config["clips"]]
    words = sorted(set(word for path in paths for word in labels[path]))
    rows = {"landmark": [], "rgb": []}
    quality = Counter()
    for path, clip in zip(paths, config["clips"], strict=True):
        video = fetch(clip["url"], clip["sha256"])
        target = tuple(words.index(word) + 1 for word in labels[path])
        motion = Motion()
        vectors = {k: [] for k in rows}
        with Landmarks(directory) as detector:
            for frame in frames(video):
                obs = detector.observe(frame)
                quality[obs.quality] += 1
                vectors["landmark"].append(motion.push(frame, obs))
                vectors["rgb"].append(pixels(frame.rgb))
        for key in rows:
            rows[key].append(Sample(np.stack(vectors[key][::2]), target))
    experiments = []
    for key, samples in rows.items():
        for seed in SEEDS:
            start = monotonic()
            model, trace = train(samples, len(words) + 1, seed, epochs=30)
            errors = 0
            for sample in samples:
                beam = Beam()
                for i, score in enumerate(model.sequence(sample.features)[1]):
                    hits = beam.push(score, i, i + 1)
                errors += sum(
                    op.kind != "match" for op in align(sample.target, [h.symbol for h in hits])
                )
            experiments.append(
                {
                    "path": key,
                    **trace,
                    "training_errors": errors,
                    "seconds": round(monotonic() - start, 3),
                }
            )
            print(key, seed, trace["loss"][-1], errors, flush=True)
    return {
        "version": 1,
        "scope": "train-only; no signer-disjoint evaluation",
        "manifest": sha(manifest),
        "tasks": TASKS,
        "clips": len(paths),
        "quality": dict(quality),
        "vocabulary": len(words),
        "tokens": sum(len(s.target) for s in rows["rgb"]),
        "experiments": experiments,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("models", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    create(args.out, encode(run(args.models)))
