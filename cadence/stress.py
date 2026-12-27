"""Frame-clock challenges, independent of the training corpus and sign annotations."""

from fractions import Fraction
from io import BytesIO
from pathlib import Path
import av
from PIL import Image
from .fixture import picture
from .video import frames
from .io import sha, create, read, parse
from .stream import decode
from .errors import require

ANNOTATIONS = Path(__file__).resolve().parent.parent / "research" / "clock.json"


def render(spec):
    stream_bytes = BytesIO()
    with av.open(stream_bytes, "w", format="matroska") as file:
        file.flags |= av.container.Flags.bitexact.value
        video = file.add_stream("ffv1", rate=20)
        video.width, video.height, video.pix_fmt = 240, 180, "bgr0"
        video.time_base = video.codec_context.time_base = Fraction(1, 1000)
        for stamp, pose in spec["frames"]:
            if pose == "empty":
                img = Image.new("RGB", (240, 180))
            elif pose == "single":
                img = picture("HERE", 0)
                img.paste("#182437", (150, 135, 190, 180))
            else:
                img = picture(pose, 0)
            frame = av.VideoFrame.from_image(img)
            frame.pts = stamp
            frame.time_base = Fraction(1, 1000)
            file.mux(video.encode(frame))
        file.mux(video.encode())
    return stream_bytes.getvalue()


def run(out):
    results = []
    spec = parse(read(ANNOTATIONS))
    require(spec["version"] == 1, "clock", "Invalid timing fixture.")
    for case in spec["cases"]:
        data = render(case)
        create(out / (case["name"] + ".mkv"), data)
        clock = [[f.start, f.end] for f in frames(data)]
        obs = decode(data, "en-US")
        issues = [[s["start"], s["end"], s["reason"]] for s in obs["issues"]]
        require(issues == case["issues"] and clock == case["expected"], "clock", "Timing mismatch.")
        require(obs["status"] == "uncertain", "abstention", "Unexpected confident output.")
        results.append(
            {
                "name": case["name"],
                "sha256": sha(data),
                "clock": clock,
                "issues": issues,
                "status": obs["status"],
                "spans": obs["spans"],
            }
        )
    return results
