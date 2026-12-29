"""Closed-set motion classifier with explicit abstention and a portable NumPy checkpoint."""

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from .align import log_softmax
from .errors import require
from .io import read, sha, parse
from .isolated import LABELS, quality

SEEDS = (17, 43, 109)
WIDTH = 48
INPUTS = 45
CATEGORIES = (*LABELS, "other")
ASSETS = Path(__file__).with_name("weights")
DEFAULT_MODEL = "wide"


@dataclass(frozen=True)
class Prediction:
    label: str | None
    score: float
    margin: float
    reason: str | None
    candidates: tuple


def standardize(x, mean, scale):
    return np.clip((x - mean) / scale, -4, 4)


def train(x, labels, seed, epochs=110):
    """One random-init network. Record all updates and the loss on training data."""
    require(
        x.ndim == 2 and x.shape[1] in (INPUTS, 96) and len(x) == len(labels),
        "model",
        "Invalid samples.",
    )
    inputs = x.shape[1]
    rng = np.random.default_rng(seed)
    mean = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), 0.04)
    samples = standardize(x, mean, scale)
    classes = len(CATEGORIES) if np.max(labels) >= len(LABELS) else len(LABELS)
    target = np.eye(classes)[labels]
    weights = [
        rng.normal(0, inputs**-0.5, (inputs, WIDTH)),
        np.zeros(WIDTH),
        rng.normal(0, WIDTH**-0.5, (WIDTH, classes)),
        np.zeros(classes),
    ]
    velocity = [np.zeros_like(w) for w in weights]
    counts = target.sum(axis=0)
    require(np.all(counts > 0), "labels", "Training needs all six classes.")
    balance = len(x) / classes / counts[labels]
    trace = []
    steps = 0
    for epoch in range(epochs):
        ordering = rng.permutation(len(x))
        for i in range(0, len(x), 24):
            idx = ordering[i : i + 24]
            batch = samples[idx] + rng.normal(0, 0.09, (len(idx), inputs))
            w, b, u, c = weights
            hidden = np.tanh(batch @ w + b)
            scores = hidden @ u + c
            error = (np.exp(log_softmax(scores)) - target[idx]) * balance[idx, None] / len(idx)
            hidden_error = (error @ u.T) * (1 - hidden**2)
            gradients = [
                batch.T @ hidden_error + 0.004 * w,
                hidden_error.sum(axis=0),
                hidden.T @ error + 0.004 * u,
                error.sum(axis=0),
            ]
            for matrix, momentum, grad in zip(weights, velocity, gradients, strict=True):
                momentum *= 0.88
                momentum += grad
                matrix -= 0.025 * momentum
            steps += 1
        logp = log_softmax(np.tanh(samples @ w + b) @ u + c)
        trace.append(round(float(-logp[np.arange(len(x)), labels].mean()), 6))
    return [mean, scale, *weights], dict(seed=seed, epochs=epochs, steps=steps, loss=trace)


def probabilities(x, network):
    mean, scale, w, b, u, c = network
    hidden = np.tanh(standardize(x, mean, scale) @ w + b)
    return np.exp(log_softmax(hidden @ u + c))


def ensemble(x, networks):
    return np.mean([probabilities(x, n) for n in networks], axis=0)


class Recognizer:
    def __init__(self, networks, threshold, margin, digest=None):
        self.digest = digest
        self.networks = networks
        self.threshold = threshold
        self.margin = margin

    def infer(self, samples):
        if len(self.networks[0][0]) == 96:
            from .gesture import describe_motion

            return self.predict(describe_motion(samples))
        from .isolated import describe

        return self.predict(describe(samples))

    def predict(self, desc):
        reason = quality(desc)
        if reason:
            return Prediction(None, 0.0, 0.0, reason, ())
        p = ensemble(desc.features, self.networks)
        order = np.argsort(-p)
        first, second = order[:2]
        score = float(p[first])
        margin = float(p[first] - p[second])
        if first >= len(LABELS) or score < self.threshold or margin < self.margin:
            return Prediction(None, score, margin, "unsupported-or-ambiguous", ())
        return Prediction(
            LABELS[first],
            score,
            margin,
            None,
            tuple((CATEGORIES[i], round(float(p[i]), 5)) for i in order[:3]),
        )


def encode_weights(networks):
    out = BytesIO()
    np.savez_compressed(
        out, **{f"s{i}_{j}": w for i, n in enumerate(networks) for j, w in enumerate(n)}
    )
    return out.getvalue()


def load(root=ASSETS, name="isolated"):
    config = parse(read(root / (name + ".json"), 8192))
    data = read(root / (name + ".npz"), 1_000_000)
    variant = config.get("variant", "shape")
    require(
        (config["version"] == 1 and variant == "shape")
        or (config["version"] == 2 and variant in ("motion", "shape")),
        "model",
        "Unknown feature format.",
    )
    inputs = 96 if variant == "motion" else INPUTS
    require(
        config["labels"] == list(CATEGORIES)
        and 0 <= config["threshold"] <= 1
        and 0 <= config["margin"] <= 1
        and sha(data) == config["sha256"],
        "model",
        "Isolated model mismatch.",
    )
    shape = [
        (inputs,),
        (inputs,),
        (inputs, WIDTH),
        (WIDTH,),
        (WIDTH, len(CATEGORIES)),
        (len(CATEGORIES),),
    ]
    with ZipFile(BytesIO(data)) as z:
        require(sum(x.file_size for x in z.infolist()) <= 2_000_000, "model", "Invalid model size.")
    with np.load(BytesIO(data), allow_pickle=False) as archive:
        networks = []
        for i in range(len(SEEDS)):
            network = [archive[f"s{i}_{j}"] for j in range(len(shape))]
            require(
                all(
                    w.shape == s and np.isfinite(w).all()
                    for w, s in zip(network, shape, strict=True)
                )
                and (network[1] > 0).all(),
                "model",
                "Invalid parameters.",
            )
            networks.append(network)
    return Recognizer(networks, config["threshold"], config["margin"], config["sha256"])
