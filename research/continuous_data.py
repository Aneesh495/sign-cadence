"""Bounded, noncommercial How2Sign study. No raw video, transcript or landmarks are published."""

from pathlib import Path
from subprocess import run, PIPE
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import argparse
import re
import time
from cadence.io import sha, encode, parse, create, read
from cadence.errors import require, Fault
from cadence.vision import Landmarks, TASKS
from cadence.video import frames

REVISION = "cfe9b6482aa34d6f6bda1974a7b7cae822c16613"
BASE = f"https://huggingface.co/datasets/martinctl/how2sign-asl-clips/resolve/{REVISION}/"
METADATA = "aea6438dcc61ed45c1a5270afb169eac4c3abe902a530ed78c47923d587a8348"
LICENSE = "CC-BY-NC-4.0"
COUNTS = {"train": 120, "dev": 24, "test": 36}
MAX_CLIP = 8_000_000
SAMPLE_MS = 85


def fetch(path):
    require(
        path == "metadata.parquet"
        or re.fullmatch(r"clips/train/[a-zA-Z0-9_-]+-[0-9]+-rgb_front\.mp4", path),
        "source",
        "Unexpected URL.",
    )
    response = run(
        [
            "curl",
            "-fsSL",
            "--max-time",
            "30",
            "--max-filesize",
            str(MAX_CLIP),
            "--proto",
            "=https",
            "--",
            BASE + path,
        ],
        stdout=PIPE,
        stderr=PIPE,
        timeout=35,
    )
    require(
        response.returncode == 0 and 0 < len(response.stdout) <= MAX_CLIP,
        "download",
        "Remote clip unavailable.",
    )
    return response.stdout


def tokens(text):
    return re.findall(r"[a-z]+(?:'[a-z]+)?|[0-9]+", text.casefold())


def selection(raw):
    import pyarrow.parquet as pq

    require(sha(raw) == METADATA, "source", "Annotation table changed.")
    rows = pq.read_table(BytesIO(raw)).to_pylist()
    grouped = {}
    for item in rows:
        require(item["split"] == "train", "source", "Unexpected provider split.")
        words = tokens(item["sentence"])
        if 1 <= item["duration"] <= 4 and 2 <= len(words) <= 7:
            grouped.setdefault(item["video_id"], []).append(item)
    # Reserve whole parent recordings before reading any frames. The public
    # metadata does not expose signer IDs, so the study cannot claim signer isolation.
    parents = sorted(grouped, key=lambda key: sha(("cadence:split:1:" + key).encode()))
    require(len(parents) >= sum(COUNTS.values()), "source", "Insufficient parent videos.")
    plan = []
    start = 0
    for split, n in COUNTS.items():
        for parent in parents[start : start + n]:
            item = min(grouped[parent], key=lambda row: sha(row["file_name"].encode()))
            plan.append(
                dict(
                    split=split,
                    parent=sha(parent.encode()),
                    path=item["file_name"],
                    start=item["start"],
                    end=item["end"],
                    words_sha256=sha(encode(tokens(item["sentence"]))),
                )
            )
        start += n
    return {
        "version": 1,
        "revision": REVISION,
        "license": LICENSE,
        "metadata": METADATA,
        "sample_ms": SAMPLE_MS,
        "tasks": TASKS,
        "clips": plan,
    }


def extract(row, models, folder):
    key = sha(row["path"].encode())
    path = folder / (key + ".json")
    if path.exists():
        result = parse(read(path))
        require(result["row"] == row, "resume", "Cached clip mismatch.")
        if result.get("error") not in ("source", "download"):
            return result
        path.rename(path.with_suffix(".failed"))
    result = {"row": row}
    try:
        raw = fetch(row["path"])
        result["sha256"] = sha(raw)
        sampled = []
        last = -SAMPLE_MS
        count = 0
        with Landmarks(models) as detector:
            for frame in frames(raw, long_edge=640):
                count += 1
                if frame.start - last >= SAMPLE_MS:
                    obs = detector.observe(frame)
                    sampled.append(
                        {
                            "start": frame.start,
                            "quality": obs.quality,
                            "vector": obs.vector.tolist(),
                        }
                    )
                    last = frame.start
        require(len(sampled) >= 8 and frame.end < 4600, "timing", "Clip outside bounds.")
        result.update(frames=sampled, end=frame.end, decoded=count)
    except (Fault, OSError, ValueError, RuntimeError) as exc:
        result["error"] = exc.code if isinstance(exc, Fault) else type(exc).__name__
    create(path, encode(result))
    return result


def collect(folder, models):
    folder.mkdir(exist_ok=True)
    meta = folder / "metadata.parquet"
    if not meta.exists():
        create(meta, fetch("metadata.parquet"))
    spec = selection(read(meta))
    plan = folder / "plan.json"
    if plan.exists():
        require(parse(read(plan)) == spec, "resume", "Plan changed.")
    else:
        create(plan, encode(spec))
    with ThreadPoolExecutor(max_workers=2) as pool:
        for i, result in enumerate(
            pool.map(lambda row: extract(row, models, folder), spec["clips"])
        ):
            print(
                i,
                result["row"]["split"],
                result.get("error", "ok"),
                len(result.get("frames", [])),
                flush=True,
            )
            if i % 10 == 0:
                time.sleep(0.25)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("models", type=Path)
    args = parser.parse_args()
    collect(args.folder, args.models)
