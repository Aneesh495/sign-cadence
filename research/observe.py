"""Noncommercial research only. Single-partition ingest study. No fitting or exports."""

from collections import Counter
from pathlib import Path
from time import perf_counter_ns
from urllib.request import urlopen
import argparse
import platform

from cadence.vision import Landmarks, TASKS
from cadence.io import parse, sha, encode, create
from cadence.errors import require
from cadence.video import frames


def study(directory):
    manifest = Path(__file__).with_name("how2sign.json").read_bytes()
    spec = parse(manifest)
    require(
        spec["license"] == "CC-BY-NC-4.0" and len(spec["clips"]) == 3, "rights", "Unexpected study."
    )
    results = []
    for row in spec["clips"]:
        with urlopen(row["url"], timeout=30) as response:
            data = response.read(8_000_001)
        require(len(data) <= 8_000_000 and sha(data) == row["sha256"], "input", "Video mismatch.")
        quality = Counter()
        times = []
        with Landmarks(directory) as model:
            for frame in frames(data):
                start = perf_counter_ns()
                obs = model.observe(frame)
                times.append((perf_counter_ns() - start) // 1000)
                quality[obs.quality] += 1
        results.append(
            {
                "sha256": sha(data),
                "frames": len(times),
                "quality": dict(quality),
                "end_ms": frame.end,
                "inference_us": times,
            }
        )
    return {
        "version": 1,
        "scope": "single partition, no labels, no fitting",
        "platform": platform.platform(),
        "manifest": sha(manifest),
        "tasks": TASKS,
        "clips": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("models", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    create(args.out, encode(study(args.models)))
