"""Streaming CTC prefix search. Sum path mass and retain one timed witness per tail."""

from dataclasses import dataclass, replace
import math
import numpy as np
from .align import log_softmax
from .errors import require


@dataclass(frozen=True)
class Hit:
    symbol: int
    start: int
    end: int
    confidence: float


@dataclass
class Tail:
    mass: float = -math.inf
    best: float = -math.inf
    spans: tuple = ()

    def add(self, other, score, spans):
        self.mass = float(np.logaddexp(self.mass, other.mass + score))
        if other.best + score > self.best:
            self.best = other.best + score
            self.spans = spans


class Beam:
    def __init__(self, width=6, top=6):
        require(1 <= width <= 24 and 1 <= top <= 16, "beam", "Unsupported beam size.")
        self.width = width
        self.top = top
        self.paths = {(): (Tail(0, 0), Tail())}
        self.end = -1

    def push(self, scores, start, end):
        require(
            self.end <= start < end and np.isfinite(scores).all(), "clock", "Invalid beam step."
        )
        self.end = end
        logp = log_softmax(scores)
        candidates = np.argsort(-logp[1:], kind="stable")[: self.top] + 1
        updated = {}
        for prefix, (blank, active) in self.paths.items():
            same = updated.setdefault(prefix, (Tail(), Tail()))
            for tail in (blank, active):
                if tail.mass == -math.inf:
                    continue
                same[0].add(tail, logp[0], tail.spans)
                for symbol in candidates:
                    score = logp[symbol]
                    confidence = math.exp(score)
                    if tail is active and prefix[-1] == symbol:
                        last = tail.spans[-1]
                        hit = replace(last, end=end, confidence=min(last.confidence, confidence))
                        same[1].add(tail, score, tail.spans[:-1] + (hit,))
                    else:
                        new = prefix + (int(symbol),)
                        entry = updated.setdefault(new, (Tail(), Tail()))
                        entry[1].add(
                            tail, score, tail.spans + (Hit(int(symbol), start, end, confidence),)
                        )

        def mass(pair):
            return float(np.logaddexp(pair[0].mass, pair[1].mass))

        ranking = sorted(updated, key=lambda k: (-mass(updated[k]), k))[: self.width]
        self.paths = {k: updated[k] for k in ranking}
        best = self.paths[ranking[0]]
        return max(best, key=lambda t: t.best).spans

    def confidence(self):
        masses = [np.logaddexp(a.mass, b.mass) for a, b in self.paths.values()]
        return math.exp(masses[0] - np.logaddexp.reduce(masses))
