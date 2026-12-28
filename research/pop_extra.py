"""Evaluate fresh PopSign files from the held-out partition. The sample is fixed before fitting."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from .pop_extract import ROOT, BLOCK, request, size, members, observe
from .pop_verify import EVIDENCE
from cadence.isolated import LABELS
from cadence.io import parse, encode, sha, read, create
from cadence.errors import require, Fault

EXTRA = ("dog", "happy", "bye", "food", "where", "go")


# Only words absent from the training and development sets are used as negatives.
def collect(item, models, out, skip):
    sign, index = item
    url = ROOT + "test/" + sign + ".tar"
    file = out / f"{sign}-{index}.json"
    if file.exists():
        return "cached"
    try:
        total = size(url)
        start = ((total - BLOCK) * (2 * index + 1) // 12 // 512) * 512
        data = request(url, start, BLOCK)
        rows = []
        for offset, signer, video in members(data, sign):
            if sha(video) in skip:
                continue
            row = {
                "id": sha(video),
                "sign": sign,
                "offset": offset + start,
                "size": len(video),
                "signer": signer,
            }
            try:
                row["frames"], row["end"] = observe(video, models)
            except (Fault, ValueError, OSError, RuntimeError) as exc:
                row["error"] = exc.code if isinstance(exc, Fault) else type(exc).__name__
            rows.append(row)
        create(file, encode(rows))
        return len(rows)
    except (Fault, ValueError, OSError, RuntimeError) as exc:
        return exc.code if isinstance(exc, Fault) else type(exc).__name__


def run(models, out):
    out.mkdir(exist_ok=True)
    origin = parse(read(EVIDENCE / "manifest.json"))
    require(
        origin["license"] == "CC-BY-4.0" and origin["source"] == ROOT, "rights", "Wrong source."
    )
    skip = {r["sha256"] for r in origin["clips"]}
    require(set(EXTRA).isdisjoint({r["sign"] for r in origin["clips"]}), "scope", "Not novel.")
    work = [(name, ix) for ix in range(2) for name in (*LABELS, *EXTRA)]
    with ThreadPoolExecutor(max_workers=2) as pool:
        for item, status in zip(
            work, pool.map(lambda x: collect(x, models, out, skip), work), strict=True
        ):
            print(item, status, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("models", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.models, args.out)
