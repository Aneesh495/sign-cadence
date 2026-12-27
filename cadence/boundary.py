"""Learn active vs idle from bounded annotations, independent of CTC spike width."""

from dataclasses import replace
import numpy as np


def fit(samples):
    features = []
    active = []
    for sample in samples:
        for interval in sample.windows or ():
            if interval is None:
                continue
            start, end = interval
            x = sample.features[start : end + 2]
            features.extend(x)
            active.extend([1] * (end - start) + [-1] * (len(x) - end + start))
    x = np.column_stack([features, np.ones(len(features))])
    return np.linalg.solve(x.T @ x + np.eye(x.shape[1]) * 0.5, x.T @ active)


def intervals(clock, features, parameters):
    activity = features @ parameters[:-1] + parameters[-1]
    spans = []
    for index, (start, end, quality) in enumerate(clock):
        if quality != "clear" or activity[index] <= 0:
            continue
        if spans and spans[-1][1] == start:
            spans[-1][1] = end
        else:
            spans.append([start, end])
    return spans


def refine(hits, clock, features, parameters):
    """Only extend isolated witnesses. Never cross absent frames or merge repeats."""
    runs = intervals(clock, features, parameters)
    refined = []
    for hit in hits:
        mid = (hit.start + hit.end) // 2
        run = next(((a, b) for a, b in runs if a <= mid < b), None)
        if run:
            a, b = run
            if sum(other.start < b and other.end > a for other in hits) == 1:
                hit = replace(hit, start=a, end=b)
        refined.append(hit)
    return tuple(refined)
