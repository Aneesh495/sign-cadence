"""Controlled occlusion of a public isolated-sign clip. Keep only a redacted trace."""

from fractions import Fraction
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import argparse
import subprocess
import sys
import av
from cadence.video import frames
from cadence.io import read, parse, sha, encode, create
from cadence.errors import require
from cadence.speech import pcm
from .pop_demo import sample
from .pop_verify import EVIDENCE


def hide(video):
    output = BytesIO()
    with av.open(output, "w", format="matroska") as container:
        container.flags |= av.container.Flags.bitexact.value
        stream = container.add_stream("ffv1", rate=30)
        stream.width, stream.height, stream.pix_fmt = 360, 640, "bgr0"
        stream.time_base = stream.codec_context.time_base = Fraction(1, 1000)
        for frame in frames(video, long_edge=640):
            rgb = frame.rgb
            if 650 <= frame.start < 1050:
                rgb[:] = 0
            picture = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            picture.pts = frame.start
            picture.time_base = Fraction(1, 1000)
            container.mux(stream.encode(picture))
        container.mux(stream.encode())
    return output.getvalue()


def run(models, out):
    manifest = parse(read(EVIDENCE / "manifest.json"))
    source = next(r for r in manifest["clips"] if r["split"] == "test" and r["sign"] == "hello")
    video = hide(sample(source))
    with TemporaryDirectory(dir=out.parent) as folder:
        path = Path(folder)
        create(path / "masked.mkv", video)
        cmd = [
            sys.executable,
            "-m",
            "cadence.cli",
            "inspect",
            str(path / "masked.mkv"),
            "--models",
            str(models),
            "--isolated",
            "--consent",
        ]

        def invoke(*args):
            return parse(
                subprocess.check_output(cmd + list(args), stderr=subprocess.DEVNULL, timeout=45)
            )

        first = invoke()
        obs = first["observation"]
        require(
            first["source_sha256"] == sha(video)
            and obs["status"] == "uncertain"
            and not first["confirmed"]
            and not first["cues"]
            and first["receipt"] is None,
            "review",
            "Unexpected approval.",
        )
        require(
            any(issue["start"] < 1050 and issue["end"] > 650 for issue in obs["issues"]),
            "occlusion",
            "No occlusion recorded.",
        )
        text = "Hello."
        cue = {"start": 0, "end": obs["end"], "text": text, "locale": "en-US"}
        create(path / "cue.json", encode([cue]))
        correction = invoke("--cues", str(path / "cue.json"))
        require(
            correction["revision"] == 1 and correction["confirmed"] is None,
            "draft",
            "Unexpected revision.",
        )
        args = ["--cues", str(path / "cue.json"), "--speech", "--export", str(path / "checked.zip")]
        rejected = subprocess.run(
            cmd + args + ["--confirm", first["digest"]], capture_output=True, timeout=45
        )
        require(
            rejected.returncode == 2 and not (path / "checked.zip").exists(),
            "speech",
            "Stale audio.",
        )
        final = invoke(*args, "--confirm", correction["digest"])
        with ZipFile(path / "checked.zip") as archive:
            wave = archive.read("speech.wav")
            require(
                sha(wave) == final["receipt"]["sha256"]
                and pcm(wave)
                and text.encode() in archive.read("captions.vtt"),
                "output",
                "Bad audio or caption.",
            )
        trace = {
            "version": 1,
            "model": parse(read(EVIDENCE / "report.json"))["config"]["sha256"],
            "input": source["sha256"],
            "masked_input": sha(video),
            "mask_ms": [650, 1050],
            "issues": obs["issues"],
            "prediction": obs["isolated"],
            "initial_status": obs["status"],
            "cue": cue,
            "revision": 1,
            "confirmed": final["confirmed"],
            "stale_rejected": True,
            "audio": final["receipt"],
            "vtt_sha256": sha(archive_vtt(cue)),
        }
    create(out, encode(trace))


def archive_vtt(cue):
    from cadence.captions import vtt

    return vtt([(cue["start"], cue["end"], cue["text"])])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("models", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.models, args.output)
