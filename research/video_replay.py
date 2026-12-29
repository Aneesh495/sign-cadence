"""Run actual ASL frames through the camera adapter with a controlled interruption."""

from pathlib import Path
from io import BytesIO
import argparse
from tempfile import TemporaryDirectory
from PIL import Image
from cadence.server import Session
from cadence.vault import Vault
from cadence.video import frames
from cadence.io import parse, create, read, encode, sha
from cadence.errors import require, Fault
from .pop_verify import EVIDENCE
from .pop_demo import sample


def exercise(models, row):
    raw = sample(row)
    video = list(frames(raw, long_edge=640))
    with TemporaryDirectory() as folder:
        vault = Vault(Path(folder))
        session = Session(models, vault, (None, None))
        options = {
            "version": 1,
            "isolated": True,
            "locale": "en-US",
            "consent": {"review": True, "retain": True},
        }
        session.action("camera", b"", options)
        stamps = []
        paused_at = 0
        try:
            for frame in video:
                if stamps and frame.start - stamps[-1] < 85:
                    continue
                with BytesIO() as buffer:
                    Image.fromarray(frame.rgb).save(buffer, format="JPEG", quality=82)
                    data = buffer.getvalue()
                if not paused_at and frame.start >= video[-1].end // 2:
                    session.action("pause", b"", {})
                    try:
                        session.action("frame", data, {"stamp": frame.start})
                    except Fault as exc:
                        require(exc.code == "paused", "pause", "Unexpected error.")
                    else:
                        raise Fault("pause", "Frame accepted while paused.")
                    session.action("resume", b"", {})
                    paused_at = frame.start
                session.action("frame", data, {"stamp": frame.start})
                stamps.append(frame.start)
            state = session.action("finish", b"", {})
            obs = state["observation"]
            require(
                not state["confirmed"] and not state["receipt"] and not state["cues"],
                "review",
                "Unreviewed output escaped.",
            )
            require(
                obs["status"] == "uncertain" and paused_at and obs["frames"] == len(stamps),
                "clock",
                "Incorrect capture.",
            )
            from secrets import token_urlsafe

            secret = token_urlsafe(24)
            item = session.action("retain", b"", {"password": secret, "hours": 1})
            record = item["record"]
            require(vault.open(record, secret) == state, "retention", "Changed state.")
            result = session.action("delete", b"", {"password": secret, "record": record})
            require(
                result["cleared"] and not vault.path(record).exists(),
                "retention",
                "Review remains.",
            )
            return {
                "id": row["sha256"],
                "target": row["sign"],
                "camera_digest": state["source_sha256"],
                "stamps": stamps,
                "paused_at": paused_at,
                "frames": obs["frames"],
                "sampled": obs["sampled_frames"],
                "result": obs["isolated"],
                "model": obs["isolated_model"],
                "deleted": True,
                "speech": False,
                "confirmed": False,
            }
        finally:
            session.clear()


def main(models, out):
    manifest = parse(read(EVIDENCE / "manifest.json"))
    rows = [
        next(c for c in manifest["clips"] if c["split"] == "test" and c["sign"] == sign)
        for sign in ("hello", "yes", "no", "drink", "sleep", "thankyou", "milk", "water")
    ]
    records = [exercise(models, row) for row in rows]
    create(
        out,
        encode(
            {
                "version": 1,
                "mode": "recorded-video-jpeg-replay",
                "input": sha(read(EVIDENCE / "manifest.json")),
                "records": records,
            }
        ),
    )
    print([(r["target"], r["result"]["label"]) for r in records])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("models", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    main(args.models, args.out)
