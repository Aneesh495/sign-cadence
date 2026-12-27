"""Visual observations with explicit masks. Motion never bridges an unseen frame."""

from dataclasses import dataclass
import numpy as np
from PIL import Image
from .video import Frame
from .errors import require

RGB_SIZE = 12 * 9 * 3
PROBE_SIZE = 15


@dataclass(frozen=True)
class Observation:
    vector: np.ndarray
    quality: str
    hands: int
    face: bool
    body: bool


def pixels(rgb):
    small = Image.fromarray(rgb).resize((12, 9), Image.Resampling.BOX)
    return np.asarray(small, dtype=float).ravel() / 128 - 0.5


def centroid(mask, minimum=20):
    y, x = np.where(mask)
    if len(y) < minimum:
        return None, 0
    return np.array([x.mean(), y.mean()]), len(x)


def probe(rgb):
    r, g, b = rgb.transpose(2, 0, 1)
    primary, n = centroid((r > 225) & (g > 135) & (g < 201) & (b < 110))
    other, m = centroid((r < 90) & (g > 184) & (b > 150) & (b < 211))
    shoulders, k = centroid((r > 150) & (r < 205) & (g > 200) & (b > 232))
    head, _ = centroid((r > 196) & (r < 235) & (g > 160) & (g < 206) & (b > 133) & (b < 180), 100)
    hands = int(primary is not None) + int(other is not None)
    features = np.zeros(PROBE_SIZE)
    if shoulders is None or head is None or k < 40:
        return Observation(features, "out-of-frame", hands, head is not None, False)
    scale = max(20, np.linalg.norm(head - shoulders))
    for i, (point, area) in enumerate(((primary, n), (other, m))):
        if point is not None:
            features[i * 4 : i * 4 + 2] = (point - shoulders) / scale
            features[i * 4 + 2] = area / scale**2
            features[i * 4 + 3] = 1
    features[8:10] = (head - shoulders) / scale
    features[10] = scale / 35
    features[11:13] = shoulders / [rgb.shape[1], rgb.shape[0]]
    x, y = np.rint(head).astype(int)
    top = max(0, y - round(scale * 0.55))
    bottom = max(top, y - round(scale * 0.12))
    brows = r[top:bottom, max(0, x - 14) : x + 14]
    if brows.size:
        features[13] = float(np.mean(brows < 85)) * 10
        features[14] = float(np.mean(brows[: len(brows) // 2] < 85)) * 10 if len(brows) > 1 else 0
    quality = "clear" if hands == 2 else "missing-hand" if hands else "occluded"
    return Observation(features, quality, hands, True, True)


class Motion:
    def __init__(self):
        self.last = None
        self.end = None

    def push(self, frame: Frame, obs: Observation):
        require(self.end is None or self.end <= frame.start, "clock", "Frames out of order.")
        visible = obs.quality == "clear"
        velocity = np.zeros_like(obs.vector)
        if visible and self.last is not None and self.end == frame.start:
            velocity = np.clip(
                (obs.vector - self.last) * 50 / max(1, frame.end - frame.start), -2, 2
            )
        self.last = obs.vector if visible else None
        self.end = frame.end
        return np.concatenate((obs.vector, velocity))
