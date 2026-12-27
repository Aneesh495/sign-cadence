"""A geometric reference path for the synthetic probes."""

import numpy as np

from .fixture import TARGETS
from .video import frames


def palm(rgb):
    r, g, b = rgb.transpose(2, 0, 1)
    y, x = np.where((r > 225) & (g > 135) & (g < 201) & (b < 110))
    if len(x) < 40:
        return None
    return np.array([x.mean(), y.mean()])


def reference(data):
    spans = []
    for frame in frames(data):
        point = palm(frame.rgb)
        label = "hidden"
        if point is not None:
            distance = {key: np.linalg.norm(point - target) for key, target in TARGETS.items()}
            label = min(distance, key=distance.get)
            if distance[label] > 20:
                label = "idle"
        if spans and spans[-1]["end"] == frame.start and spans[-1]["label"] == label:
            spans[-1]["end"] = frame.end
        else:
            spans.append({"start": frame.start, "end": frame.end, "label": label})
    return spans
