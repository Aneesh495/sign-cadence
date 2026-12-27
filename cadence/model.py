"""Causal recurrent encoder and an explicit, bounded Adam training loop."""

from dataclasses import dataclass
from io import BytesIO
import numpy as np

from .align import ctc
from .errors import require, Fault


@dataclass(frozen=True)
class Sample:
    features: np.ndarray
    target: tuple
    windows: tuple | None = None


class Encoder:
    def __init__(self, inputs, classes, seed, width=32):
        require(
            1 <= inputs <= 2048 and 2 <= classes <= 512 and 4 <= width <= 128,
            "model",
            "Unsupported shape.",
        )
        rng = np.random.default_rng(seed)

        def init(size, outputs):
            return rng.normal(0, size**-0.5, (size, outputs))

        self.weights = {
            "input": init(inputs, width),
            "recurrent": init(width, width) * 0.6,
            "bias": np.zeros(width),
            "head": init(width, classes),
            "output": np.zeros(classes),
        }

    def step(self, features, previous=None):
        w = self.weights
        state = features @ w["input"] + w["bias"]
        if previous is not None:
            state += previous @ w["recurrent"]
        state = np.tanh(state)
        return state, state @ w["head"] + w["output"]

    def sequence(self, features):
        w = self.weights
        h = np.zeros((len(features) + 1, len(w["bias"])))
        projected = features @ w["input"] + w["bias"]
        for i, row in enumerate(projected):
            h[i + 1] = np.tanh(row + h[i] @ w["recurrent"])
        return h, h[1:] @ w["head"] + w["output"]

    def loss(self, sample):
        h, scores = self.sequence(sample.features)
        loss, ds = ctc(scores, sample.target, sample.windows)
        w = self.weights
        dh = ds @ w["head"].T
        for i in reversed(range(len(dh))):
            dh[i] *= 1 - h[i + 1] ** 2
            if i:
                dh[i - 1] += dh[i] @ w["recurrent"].T
        gradients = {
            "head": h[1:].T @ ds,
            "output": ds.sum(axis=0),
            "input": sample.features.T @ dh,
            "recurrent": h[:-1].T @ dh,
            "bias": dh.sum(axis=0),
        }
        return loss, gradients

    def save(self):
        output = BytesIO()
        np.savez_compressed(output, **self.weights)
        return output.getvalue()

    @classmethod
    def load(cls, data, inputs, classes, width=32):
        model = cls(inputs, classes, 0, width)
        try:
            with np.load(BytesIO(data), allow_pickle=False) as archive:
                require(set(archive.files) == set(model.weights), "model", "Wrong checkpoint keys.")
                for name, tensor in model.weights.items():
                    value = archive[name]
                    require(
                        value.shape == tensor.shape
                        and value.dtype == tensor.dtype
                        and np.isfinite(value).all(),
                        "model",
                        "Invalid checkpoint tensor.",
                    )
                    model.weights[name] = value
        except (KeyError, ValueError, OSError) as exc:
            raise Fault("model", "Unreadable checkpoint.") from exc
        return model


def train(samples, classes, seed, epochs=8, rate=0.006):
    require(1 <= epochs <= 50 and 1 <= len(samples) <= 4096, "budget", "Training budget exceeded.")
    model = Encoder(samples[0].features.shape[1], classes, seed)
    rng = np.random.default_rng(seed + 1)
    first = {k: np.zeros_like(v) for k, v in model.weights.items()}
    second = {k: np.zeros_like(v) for k, v in model.weights.items()}
    history = []
    steps = 0
    for _ in range(epochs):
        total = 0
        for index in rng.permutation(len(samples)):
            loss, gradients = model.loss(samples[index])
            steps += 1
            total += loss
            norm = np.sqrt(sum(np.sum(g * g) for g in gradients.values()))
            require(np.isfinite(norm), "optimizer", "Nonfinite gradient.")
            for name, gradient in gradients.items():
                g = gradient * min(1, 5 / max(norm, 1e-12))
                first[name] = 0.9 * first[name] + 0.1 * g
                second[name] = 0.999 * second[name] + 0.001 * g * g
                m = first[name] / (1 - 0.9**steps)
                v = second[name] / (1 - 0.999**steps)
                model.weights[name] -= rate * m / (np.sqrt(v) + 1e-8)
        history.append(round(total / len(samples), 6))
    return model, {"seed": seed, "steps": steps, "loss": history}
