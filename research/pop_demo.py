"""Replay held-out PopSign ranges through the shipped CLI without saving the source."""

from pathlib import Path
import argparse
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic_ns
from cadence.io import parse, read, sha, encode, create
from cadence.errors import require
from cadence.isolated import LABELS
from .pop_verify import EVIDENCE
from .pop_wide_verify import WIDE
from .pop_extract import ROOT, request


def sample(clip):
    url = ROOT + clip["split"] + "/" + clip["sign"] + ".tar"
    data = request(url, clip["offset"], clip["size"])
    require(sha(data) == clip["sha256"], "source", "Movie bytes changed.")
    return data


def run(models, out):
    manifest = parse(read(EVIDENCE / "manifest.json"))
    report = parse(read(WIDE / "development.json"))
    rows = {r["id"]: r for r in parse(read(WIDE / "retrospective.json"))["rows"]}
    results = []
    for name in (*LABELS, *manifest["unknown"]):
        clip = next(v for v in manifest["clips"] if v["split"] == "test" and v["sign"] == name)
        data = sample(clip)
        with TemporaryDirectory(dir=out.parent) as folder:
            video = Path(folder) / "capture.mp4"
            create(video, data)
            start = monotonic_ns()
            raw = subprocess.check_output(
                [
                    sys.executable,
                    "-m",
                    "cadence.cli",
                    "inspect",
                    str(video),
                    "--models",
                    str(models),
                    "--isolated",
                    "--consent",
                ],
                stderr=subprocess.DEVNULL,
                timeout=60,
            )
            elapsed = (monotonic_ns() - start) // 1000
        result = parse(raw)
        require(
            result["source_sha256"] == clip["sha256"]
            and not result["cues"]
            and not result["confirmed"]
            and result["receipt"] is None,
            "review",
            "Invalid state.",
        )
        obs = result["observation"]
        prediction = obs["isolated"]
        require(
            obs["isolated_model"] == report["config"]["sha256"]
            and prediction["label"] == rows[clip["sha256"]]["suggested"],
            "prediction",
            "Wrong model or label.",
        )
        reference = rows[clip["sha256"]]
        score = reference["score"]
        if score and not reference["quality"]:
            require(
                abs(prediction["score"] - max(score)) < 1e-10,
                "prediction",
                "CLI differs from frozen study.",
            )
        results.append(
            {
                "sha256": clip["sha256"],
                "target": name,
                "frames": obs["frames"],
                "sampled": obs["sampled_frames"],
                "duration_ms": obs["end"],
                "elapsed_us": elapsed,
                "prediction": prediction,
                "status": obs["status"],
                "speech": False,
            }
        )
        print(name, prediction["label"], prediction["reason"], flush=True)
    create(out, encode({"version": 1, "model": report["config"]["sha256"], "records": results}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("models", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.models, args.out)
