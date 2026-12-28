"""Research-only English word hypotheses from short, continuously signed clips."""

from dataclasses import dataclass
import re
import numpy as np
from .beam import Beam
from .vision import SIZE
from .model import Encoder
from .errors import require
from .io import sha, parse, read
from .rights import is_hash

SAMPLE_MS = 85
UNKNOWN = "…"
SCHEMA = "cadence.research.ctc.v1"
BLOCKS = (slice(0, 24), slice(24, 63), slice(63, 126), slice(126, 189))


class Trajectory:
    """Do not infer velocity across an unobserved joint or a clock gap."""

    def __init__(self):
        self.previous = None
        self.stamp = None

    def push(self, stamp, vector):
        x = np.asarray(vector, dtype=float)
        require(x.shape == (SIZE,) and np.isfinite(x).all(), "features", "Invalid observation.")
        require(self.stamp is None or stamp > self.stamp, "clock", "Invalid sample order.")
        velocity = np.zeros(SIZE)
        if self.previous is not None and stamp - self.stamp <= 180:
            for index, block in enumerate(BLOCKS):
                if x[-4 + index] and self.previous[-4 + index]:
                    velocity[block] = (x[block] - self.previous[block]) * 100 / (stamp - self.stamp)
        self.stamp = stamp
        self.previous = x.copy()
        return np.concatenate((np.clip(x, -4, 4), np.clip(velocity, -2, 2)))


@dataclass
class SentenceModel:
    networks: list
    vocabulary: list
    blank_bias: float
    digest: str

    def step(self, vector, previous):
        states = []
        logits = []
        for i, net in enumerate(self.networks):
            h, score = net.step(vector, None if previous is None else previous[i])
            states.append(h)
            logits.append(score)
        scores = np.mean(logits, axis=0)
        scores[0] += self.blank_bias
        return states, scores


def checkpoint(path, approval):
    raw = read(path, 8 * 1024**2)
    require(sha(raw) == approval, "approval", "Model digest mismatch.")
    spec = parse(raw)
    require(
        set(spec)
        == {
            "schema",
            "license",
            "scope",
            "source",
            "weights",
            "vocabulary",
            "blank_bias",
            "seeds",
            "sample_ms",
        }
        and spec["schema"] == SCHEMA
        and spec["license"] == "CC-BY-NC-4.0"
        and spec["scope"] == "research-only"
        and is_hash(spec["source"])
        and spec["sample_ms"] == SAMPLE_MS,
        "model",
        "Bad research checkpoint.",
    )
    vocab = spec["vocabulary"]
    require(
        type(vocab) is list
        and 3 <= len(vocab) <= 128
        and vocab[:2] == ["", UNKNOWN]
        and len(set(vocab)) == len(vocab)
        and all(re.fullmatch("[a-z0-9']{1,48}", word) for word in vocab[2:]),
        "model",
        "Invalid word set.",
    )
    require(
        spec["seeds"] == [17, 43, 109]
        and len(spec["weights"]) == 3
        and type(spec["blank_bias"]) in (int, float)
        and -5 <= spec["blank_bias"] <= 5,
        "model",
        "Invalid ensemble.",
    )
    networks = [
        Encoder.load(bytes.fromhex(value), SIZE * 2, len(vocab)) for value in spec["weights"]
    ]
    return SentenceModel(networks, vocab, spec["blank_bias"], approval)


class Decoder:
    def __init__(self, model):
        self.model = model
        self.trajectory = Trajectory()
        self.state = None
        self.beam = Beam()
        self.history = []
        self.hits = ()
        self.sealed = ()

    def break_segment(self):
        self.sealed = self.hits
        self.state = None
        self.trajectory = Trajectory()
        self.beam = Beam()

    def push(self, start, end, vector, quality):
        if quality in ("multiple-people", "out-of-frame"):
            self.break_segment()
            return
        obs = self.trajectory.push(start, vector)
        self.state, logits = self.model.step(obs, self.state)
        active = self.beam.push(logits, start, end)
        self.hits = self.sealed + active
        require(len(self.hits) <= 256, "limit", "Too many symbols.")
        symbols = [self.model.vocabulary[hit.symbol] for hit in self.hits]
        if not self.history or self.history[-1]["symbols"] != symbols:
            self.history.append({"at": end, "symbols": symbols})
