"""Single-sign recognition from variable-rate, partially observed hand trajectories."""

from dataclasses import dataclass
import numpy as np
from .vision import SIZE
from .errors import require

LABELS = ("hello", "yes", "no", "drink", "sleep", "thankyou")
SAMPLE_MS = 85
MAX_CLIP_MS = 5500
HAND_START = 63
FINGERS = (4, 8, 12, 16, 20)


@dataclass(frozen=True)
class Descriptor:
    features: np.ndarray
    frames: int
    visible: int
    hand_frames: int


def describe(vectors):
    """Use the more active wrist as the primary hand. Mirror only the horizontal axis."""
    x = np.asarray(vectors, dtype=float)
    require(
        x.ndim == 2 and x.shape[1] == SIZE and np.isfinite(x).all(),
        "features",
        "Bad landmark stream.",
    )
    mask = (x[:, -4] > 0) & (x[:, -3] > 0)
    visible = x[mask]
    if len(visible) < 4:
        return None
    body = visible[:, :24].reshape(-1, 8, 3)
    wrists = body[:, 4:6].copy()
    hands = visible[:, HAND_START : HAND_START + 126].reshape(-1, 2, 21, 3)
    detected = visible[:, -2:] > 0
    # Lower y means a higher hand in the camera image.
    active = np.quantile(wrists[:, :, 1], 0.25, axis=0) - 0.25 * detected.mean(axis=0)
    side = int(np.argmin(active))
    found = detected[:, side]
    direction = 1 if side == 0 else -1
    vector = np.zeros(45)
    if found.any():
        palm = hands[found, side].copy()
        palm -= palm[:, :1]
        palm[:, :, 0] *= direction
        scale = np.maximum(np.linalg.norm(palm[:, 9], axis=1), 0.02)
        palm /= scale[:, None, None]
        tips = palm[:, FINGERS]
        base = palm[:, [1, 5, 9, 13, 17]]
        lengths = np.linalg.norm(tips, axis=2)
        reach = np.linalg.norm(tips - base, axis=2)
        spread = np.linalg.norm(np.diff(tips, axis=1), axis=2)
        thumb = np.linalg.norm(tips[:, 0] - tips[:, 1], axis=1)
        vector = np.concatenate(
            [
                np.median(tips, axis=0).ravel(),
                np.median(lengths, axis=0),
                np.median(reach, axis=0),
                np.median(spread, axis=0),
                [np.median(thumb)],
                np.std(tips, axis=0).ravel(),
            ]
        )
    return Descriptor(vector, len(x), len(visible), int(found.sum()))


def quality(desc):
    if desc is None or desc.frames < 6 or desc.visible < desc.frames * 0.65:
        return "poor-framing"
    if desc.hand_frames < 2:
        return "insufficient-hand-detail"
    return None
