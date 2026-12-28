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
    other = 1 - side
    wrist = wrists[:, side]
    elbow = body[:, 2 + side]
    shoulder = body[:, side]
    found = detected[:, side]
    wrist[found] = hands[found, side, 0]
    direction = 1 if side == 0 else -1
    wrist[:, 0] *= direction
    elbow[:, 0] *= direction
    shoulder[:, 0] *= direction
    trajectory = np.column_stack(
        [wrist, elbow[:, :2], wrists[:, other, 1], wrist[:, :2] - shoulder[:, :2]]
    )
    trajectory = np.clip(trajectory, -2, 2)
    focus = np.argsort(trajectory[:, 1])[: max(3, len(trajectory) // 2)]
    quantiles = np.quantile(trajectory, [0.1, 0.5, 0.9], axis=0)
    velocity = np.diff(trajectory[:, :3], axis=0)
    acceleration = np.diff(velocity, axis=0)
    # Ignore idle lead-in and trailing frames when comparing the highest portion.
    ordered = np.sort(focus)
    region = trajectory[ordered]
    progressive = region[np.linspace(0, len(region) - 1, 4).astype(int)]
    shape = np.zeros(20)
    if found.any():
        palm = hands[found, side].copy()
        palm -= palm[:, 0:1, :]
        palm[:, :, 0] *= direction
        scale = np.maximum(np.linalg.norm(palm[:, 9], axis=1), 0.02)
        palm /= scale[:, None, None]
        tips = palm[:, FINGERS]
        lengths = np.linalg.norm(tips, axis=2)
        shape = np.median(np.column_stack((tips.reshape(len(tips), -1), lengths)), axis=0)
    vector = np.concatenate(
        [
            quantiles.ravel(),
            region.mean(axis=0),
            region.std(axis=0),
            progressive[:, :3].ravel(),
            np.abs(velocity).mean(axis=0),
            velocity.std(axis=0),
            np.abs(acceleration).mean(axis=0),
            np.abs(velocity).max(axis=0),
            shape,
        ]
    )
    return Descriptor(vector, len(x), len(visible), int(found.sum()))


def quality(desc):
    if desc is None or desc.frames < 6 or desc.visible < desc.frames * 0.65:
        return "poor-framing"
    if desc.hand_frames < 2:
        return "insufficient-hand-detail"
    return None
