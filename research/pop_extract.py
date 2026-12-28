"""Bounded sampling from PopSign's official tar archives. No raw clips are written."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from subprocess import run, PIPE
from time import sleep
import re
import tarfile
from cadence.io import sha, encode, create, parse, read
from cadence.vision import Landmarks
from cadence.video import frames
from cadence.errors import require, Fault

ROOT = "https://signdata.cc.gatech.edu/data/popsign_v1_0/game/"
SIGNS = ("hello", "yes", "no", "drink", "sleep", "thankyou")
UNKNOWN = ("milk", "water")
SPLITS = {"train": 12, "val": 6, "test": 6}
NEGATIVES = {"train": ("dad", "book", "hungry", "please"), "val": ("cat", "mom"), "test": UNKNOWN}
NEGATIVE_RANGES = {"train": 6, "val": 4, "test": 6}
BLOCK = 18_000_000
SAMPLE_MS = 85


def request(url, start, count):
    for attempt in range(3):
        response = run(
            [
                "curl",
                "--silent",
                "--show-error",
                "--fail",
                "--max-time",
                "60",
                "--range",
                f"{start}-{start + count - 1}",
                "--max-filesize",
                str(count),
                "--write-out",
                "%{http_code}:%{size_download}",
                "--",
                url,
            ],
            stdout=PIPE,
            stderr=PIPE,
            timeout=65,
        )
        suffix = f"206:{count}".encode()
        if response.returncode == 0 and response.stdout.endswith(suffix):
            return response.stdout[: -len(suffix)]
        sleep(2**attempt)
    raise Fault("range", "Unable to retrieve bounded range.")


def size(url):
    response = run(["curl", "-fsSI", "--max-time", "20", url], stdout=PIPE, check=True)
    m = re.search(rb"content-length: (\d+)", response.stdout, re.I)
    require(m and int(m[1]) > BLOCK, "range", "Missing archive size.")
    return int(m[1])


def members(data, sign):
    # A block can start inside a video. Check aligned tar headers and checksums.
    for pos in range(0, len(data) - 512, 512):
        if not data.startswith((sign + "/").encode(), pos):
            continue
        try:
            header = tarfile.TarInfo.frombuf(data[pos : pos + 512], "utf-8", "strict")
        except tarfile.HeaderError:
            continue
        if not header.isfile() or not header.name.endswith(".mp4"):
            continue
        end = pos + 512 + header.size
        if end > len(data):
            continue
        match = re.search(r"4a\.(\d+)-" + sign + r"-(\d{4}_\d\d_\d\d)_", header.name)
        if not match:
            continue
        signer = sha(("popsign-v1:" + match[1]).encode())[:16]
        yield pos + 512, signer, data[pos + 512 : end]


def observe(data, directory):
    rows = []
    last = -SAMPLE_MS
    with Landmarks(directory) as model:
        for frame in frames(data, long_edge=640):
            if frame.start - last >= SAMPLE_MS:
                obs = model.observe(frame)
                rows.append(
                    {"start": frame.start, "quality": obs.quality, "vector": obs.vector.tolist()}
                )
                last = frame.start
    return rows, frame.end


def process(item):
    split, sign, index, number, models, out = item
    dest = out / f"{split}-{sign}-{index:02}.json"
    if dest.exists():
        return len(parse(read(dest)))
    url = ROOT + split + "/" + sign + ".tar"
    total = size(url)
    start = (index * (total - BLOCK) // number // 512) * 512
    data = request(url, start, BLOCK)
    rows = []
    for offset, signer, video in members(data, sign):
        row = {
            "sign": sign,
            "split": split,
            "offset": start + offset,
            "size": len(video),
            "signer": signer,
            "sha256": sha(video),
        }
        try:
            row["frames"], row["end"] = observe(video, models)
        except Fault as exc:
            row["error"] = exc.code
        rows.append(row)
    create(dest, encode(rows))
    print(dest.name, len(rows), len({r["signer"] for r in rows}), flush=True)
    return len(rows)


def gather(models, out):
    work = []
    for split, number in SPLITS.items():
        names = SIGNS
        for index in range(number):
            for sign in names:
                work.append((split, sign, index, number, models, out))
        for index in range(NEGATIVE_RANGES[split]):
            for sign in NEGATIVES[split]:
                work.append((split, sign, index, NEGATIVE_RANGES[split], models, out))
    with ThreadPoolExecutor(max_workers=2) as pool:
        for job in [pool.submit(process, item) for item in work]:
            try:
                job.result()
            except (Fault, OSError, ValueError) as exc:
                print("FAILED", str(exc), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("models", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    gather(args.models, args.out)
