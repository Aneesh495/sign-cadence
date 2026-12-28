"""Additional features for single signs. Never bridge unobserved samples."""

import numpy as np
from .isolated import describe, Descriptor, HAND_START, FINGERS


def trajectory(x):
    body = x[:, :24].reshape(-1, 8, 3)
    hands = x[:, HAND_START : HAND_START + 126].reshape(-1, 2, 21, 3)
    visible = x[:, -2:] > 0
    active = np.quantile(body[:, 4:6, 1], 0.25, axis=0) - 0.25 * visible.mean(axis=0)
    side = int(np.argmin(active))
    direction = 1 if side == 0 else -1
    found = visible[:, side]
    wrist = body[:, 4 + side].copy()
    wrist[found] = hands[found, side, 0]
    wrist[:, 0] *= direction
    elbow = body[:, 2 + side].copy()
    elbow[:, 0] *= direction
    location = np.concatenate((wrist, elbow, wrist - elbow), axis=1)
    positions = np.quantile(location, [0.1, 0.5, 0.9], axis=0).ravel()
    velocity = np.diff(wrist, axis=0)
    motion = np.concatenate(
        [np.abs(velocity).mean(0), velocity.std(0), np.abs(np.diff(velocity, axis=0)).mean(0)]
    )
    fingertip = np.zeros(15)
    if found.any():
        palm = hands[found, side].copy()
        palm -= palm[:, :1]
        palm[:, :, 0] *= direction
        palm /= np.maximum(np.linalg.norm(palm[:, 9], axis=1), 0.02)[:, None, None]
        fingertip = np.quantile(palm[:, FINGERS], 0.5, axis=0).ravel()
    return np.concatenate([positions, motion, fingertip])


def describe_motion(vectors):
    base = describe(vectors)
    if base is None:
        return None
    x = np.asarray(vectors, dtype=float)
    valid = (x[:, -4] > 0) & (x[:, -3] > 0)
    # Pick the longest visible segment, rather than inventing a jump across a gap.
    indices = np.where(valid)[0]
    segment = max(np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1), key=len)
    motion = trajectory(x[segment]) if len(segment) >= 4 else np.zeros(51)
    return Descriptor(
        np.concatenate([base.features, motion]), base.frames, base.visible, base.hand_frames
    )
