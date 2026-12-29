"""Extra PopSign negatives for rejection. Keep the training, tuning and audit signs disjoint."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from cadence.isolated import LABELS
from cadence.io import parse, read
from cadence.errors import require
from .pop_extract import process, NEGATIVES
from .pop_extra import EXTRA
from .pop_verify import EVIDENCE

NOVEL = {
    "train": (
        "apple",
        "finger",
        "mouth",
        "face",
        "think",
        "listen",
        "kiss",
        "pencil",
        "talk",
        "taste",
        "touch",
        "see",
        "thirsty",
        "bed",
    ),
    "val": ("quiet", "open", "head", "tooth", "lips", "chair", "smile", "night"),
    "test": ("sad", "shhh", "cut", "look", "ear", "wake", "chin", "nose"),
}


def plan():
    names = set(EXTRA)
    for split, labels in NOVEL.items():
        require(
            not names.intersection(labels) and not set(NEGATIVES[split]).intersection(labels),
            "scope",
            "Overlapping signs.",
        )
        names.update(labels)
        for name in labels:
            for index in (1, 3):
                yield split, name, index, 5
    for name in LABELS:
        for index in (1, 3, 5):
            yield "test", name, index, 7


def gather(models, out, split):
    src = parse(read(EVIDENCE / "manifest.json"))
    require(src["license"] == "CC-BY-4.0" and src["task"] == "isolated", "rights", "Wrong study.")
    out.mkdir(exist_ok=True)
    jobs = [(*key, models, out) for key in plan() if key[0] == split]
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(process, job) for job in jobs]
        for job, future in zip(jobs, futures, strict=True):
            if future.exception():
                print("FAILED", job[:3], str(future.exception()), flush=True)
        require(
            all(future.exception() is None for future in futures),
            "source",
            "Incomplete ranges. Retry missing blocks.",
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("models", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("split", choices=NOVEL)
    args = p.parse_args()
    gather(args.models, args.out, args.split)
