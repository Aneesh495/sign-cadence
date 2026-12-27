"""Log-space CTC over partially annotated sequences.

A target may be restricted to a half-open frame window. Blanks remain legal
outside every window. Adjacent equal labels must pass through a blank.
"""

import numpy as np
from .errors import require


def log_softmax(scores):
    shifted = scores - scores.max(axis=-1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))


def ctc(scores, target, windows=None):
    t, classes = scores.shape
    require(
        0 < len(target) <= t and all(0 < k < classes for k in target),
        "alignment",
        "Bad label sequence.",
    )
    expanded = np.zeros(2 * len(target) + 1, dtype=int)
    expanded[1::2] = target
    skip = (expanded != 0) & (expanded != np.roll(expanded, 2))
    skip[:2] = False
    logp = log_softmax(scores)
    emits = logp[:, expanded].copy()
    if windows is not None:
        require(len(windows) == len(target), "alignment", "One window per label.")
        for i, window in enumerate(windows):
            if window is None:
                continue
            start, end = window
            require(0 <= start < end <= t, "alignment", "Invalid label window.")
            emits[:start, 2 * i + 1] = -np.inf
            emits[end:, 2 * i + 1] = -np.inf
    forward = np.full_like(emits, -np.inf)
    forward[0, :2] = emits[0, :2]
    for i in range(1, t):
        last = forward[i - 1]
        step = np.logaddexp(last, np.roll(last, 1))
        step[0] = last[0]
        step[skip] = np.logaddexp(step[skip], np.roll(last, 2)[skip])
        forward[i] = step + emits[i]
    total = np.logaddexp(*forward[-1, -2:])
    require(np.isfinite(total), "alignment", "No valid path through the annotations.")
    backward = np.full_like(emits, -np.inf)
    backward[-1, -2:] = 0
    for i in range(t - 2, -1, -1):
        following = backward[i + 1] + emits[i + 1]
        step = np.logaddexp(following, np.roll(following, -1))
        step[-1] = following[-1]
        step[:-2] = np.logaddexp(step[:-2], np.where(skip[2:], following[2:], -np.inf))
        backward[i] = step
    posterior = np.exp(forward + backward - total)
    gradient = np.exp(logp)
    for column, symbol in enumerate(expanded):
        gradient[:, symbol] -= posterior[:, column]
    return -float(total), gradient
