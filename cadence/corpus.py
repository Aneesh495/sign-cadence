"""Reproducible motion probes. Generate split identities before fitting anything."""

from dataclasses import dataclass
from io import BytesIO
from fractions import Fraction
import av
import numpy as np

from .rights import freeze
from .fixture import TARGETS, picture
from .features import probe, pixels, Motion
from .video import frames
from .io import sha, encode
from .model import Sample

VOCAB = ("", *TARGETS)
SPLITS = {"train": 56, "dev": 14, "test": 28}
TASKS = ("isolated", "continuous")
PATHS = ("landmark", "rgb")


@dataclass(frozen=True)
class Case:
    row: dict
    video: bytes
    annotations: list


def render(rng, tokens, profile):
    output = BytesIO()
    annotations = []
    offset = tuple(rng.integers(-9, 10, size=2))
    scale = rng.uniform(0.89, 1.08)
    clock = 0
    with av.open(output, "w", format="matroska") as container:
        container.flags |= av.container.Flags.bitexact.value
        stream = container.add_stream("ffv1", rate=20)
        stream.width, stream.height, stream.pix_fmt = 240, 180, "bgr0"
        stream.time_base = stream.codec_context.time_base = Fraction(1, 1000)
        for token in tokens:
            begin = clock
            length = int(rng.integers(5, 9))
            for j in range(length + 2):
                hidden = profile == "occluded" and j == length // 2
                image = picture(
                    token if j < length else None,
                    j / length,
                    hidden=hidden,
                    offset=offset,
                    scale=scale,
                    sway=j % 6 - 3,
                )
                frame = av.VideoFrame.from_image(image)
                frame.pts = clock
                frame.time_base = Fraction(1, 1000)
                container.mux(stream.encode(frame))
                clock += int(rng.choice([40, 50, 60, 70]))
                if j == length - 1:
                    annotations.append([begin, clock, token])
        container.mux(stream.encode())
    return output.getvalue(), annotations


def generate(task):
    rng = np.random.default_rng(164 if task == "isolated" else 165)
    result = []
    for split, count in SPLITS.items():
        for i in range(count):
            name = f"{task}-{split}-{i}"
            quality = "occluded" if i % 4 == 0 else "clear"
            tokens = [VOCAB[1 + i % 7]]
            if task == "continuous":
                tokens += rng.choice(VOCAB[1:], int(rng.integers(1, 5))).tolist()
                if i % 5 == 0:
                    tokens[1] = tokens[0]
            data, spans = render(rng, tokens, quality)
            row = dict(
                id=name,
                source="probe",
                task=task,
                use="public",
                license="synthetic-v1",
                permission="approved",
                split=split,
                profile="synthetic",
                signer=name,
                session=name,
                studio=split,
                content=name,
                video=sha(data),
                annotation=sha(encode(spans)),
            )
            result.append(Case(row, data, spans))
    manifest = {"version": 1, "clips": [c.row for c in result]}
    plan = freeze(manifest)
    for case in result:
        plan.check(case.row["id"], case.video, encode(case.annotations))
    return manifest, result


def features(case):
    motion = Motion()
    vectors = {k: [] for k in PATHS}
    clock = []
    for frame in frames(case.video):
        obs = probe(frame.rgb)
        vectors["landmark"].append(motion.push(frame, obs))
        vectors["rgb"].append(pixels(frame.rgb))
        clock.append((frame.start, frame.end, obs.quality))
    target = tuple(VOCAB.index(token) for _, _, token in case.annotations)
    windows = []
    for i, (begin, end, _) in enumerate(case.annotations):
        ids = [j for j, (t, _, _) in enumerate(clock) if begin <= t < end]
        windows.append((ids[0], ids[-1] + 1) if i % 2 == 0 else None)
    samples = {path: Sample(np.stack(v), target, tuple(windows)) for path, v in vectors.items()}
    return samples, clock
