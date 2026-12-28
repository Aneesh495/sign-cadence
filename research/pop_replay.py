"""Reacquire individual recordings from a hash-pinned study without storing footage."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from .pop_demo import sample
from .pop_extract import observe
from .pop_verify import EVIDENCE
from cadence.io import sha, read, parse, encode, create
from cadence.errors import Fault, require


def extract(row, models, out):
    path = out / (row["sha256"] + ".json")
    if path.exists():
        record = parse(read(path))
        require(record["sha256"] == row["sha256"], "cache", "Clip changed.")
        return "cached"
    try:
        video = sample(row)
        frames, end = observe(video, models)
        require(len(frames) == row["frames"] and end == row["end"], "clock", "Clock changed.")
        record = {
            **row,
            "frames": frames,
            "original_match": sha(encode(frames)) == row["features_sha256"],
        }
        create(path, encode(record))
        return "same" if record["original_match"] else "updated"
    except (Fault, OSError, ValueError, RuntimeError) as exc:
        return exc.code if isinstance(exc, Fault) else type(exc).__name__


def run(models, out):
    out.mkdir(exist_ok=True)
    data = parse(read(EVIDENCE / "manifest.json"))
    require(
        data["license"] == "CC-BY-4.0" and data["task"] == "isolated", "rights", "Wrong policy."
    )
    rows = sorted(data["clips"], key=lambda r: ("train", "val", "test").index(r["split"]))
    with ThreadPoolExecutor(max_workers=2) as pool:
        for i, status in enumerate(pool.map(lambda row: extract(row, models, out), rows)):
            print(i, rows[i]["split"], status, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("models", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.models, args.out)
