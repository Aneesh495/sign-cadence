"""Offline MediaPipe landmark front end. Task weights are separate from the sequence model."""

from contextlib import ExitStack
from pathlib import Path
from urllib.request import urlopen
import numpy as np

from .io import parse, read, sha, create
from .errors import require, Fault
from .features import Observation

TASKS = parse(Path(__file__).with_name("tasks.json").read_bytes())
MAX_TASK = 16 * 1024**2
BODY = (11, 12, 13, 14, 15, 16, 23, 24)
FACE = (1, 33, 263, 61, 291, 13, 14, 70, 300, 105, 334, 159, 386)
SIZE = (len(BODY) + len(FACE) + 42) * 3 + 4


def weights(directory, fetch=False):
    result = {}
    for name, task in TASKS.items():
        path = directory / (name + ".task")
        if fetch and not path.exists():
            with urlopen(task["url"], timeout=20) as response:
                data = response.read(MAX_TASK + 1)
            require(sha(data) == task["sha256"], "weights", "Task download mismatch.")
            create(path, data)
        require(path.is_file(), "weights", "Install the pinned tasks first.")
        data = read(path, MAX_TASK)
        require(sha(data) == task["sha256"], "weights", "Task digest mismatch.")
        result[name] = data
    return result


def xyz(points, ids):
    return np.array([(points[i].x, points[i].y, points[i].z) for i in ids])


def geometry(pose, face, hands):
    values = np.zeros(SIZE)
    if not pose or min(pose[i].visibility for i in (11, 12)) < 0.5:
        return Observation(values, "out-of-frame", len(hands), bool(face), False)
    body = xyz(pose, BODY)
    origin = body[:2].mean(axis=0)
    scale = np.linalg.norm(body[0, :2] - body[1, :2])
    if scale < 0.08 or (body[:2, :2] < 0.02).any() or (body[:2, :2] > 0.98).any():
        return Observation(values, "out-of-frame", len(hands), bool(face), False)
    values[:24] = ((body - origin) / scale).ravel()
    values[-4] = 1
    if face:
        landmarks = xyz(face, FACE)
        values[24:63] = ((landmarks - landmarks[0]) / scale).ravel()
        values[-3] = 1
    # Use pose wrists for anatomical side, avoiding a selfie handedness assumption.
    pairs = sorted(
        (np.linalg.norm(hand[0, :2] - body[4 + side, :2]), j, side)
        for j, hand in enumerate(hands)
        for side in (0, 1)
    )
    used = set()
    for distance, j, side in pairs:
        if j in used or values[-2 + side] or distance > scale * 0.65:
            continue
        points = hands[j]
        start = 63 + 63 * side
        values[start : start + 63] = ((points - origin) / scale).ravel()
        values[-2 + side] = 1
        used.add(j)
    count = len(used)
    quality = "clear"
    if not face:
        quality = "face-missing"
    elif count < 2:
        quality = "missing-hand" if count else "occluded"
    elif any(np.any((hands[i][:, :2] < 0.01) | (hands[i][:, :2] > 0.99)) for i in used):
        quality = "out-of-frame"
    return Observation(values, quality, count, bool(face), True)


class Landmarks:
    def __init__(self, directory: Path):
        self.assets = weights(directory)
        self.stack = ExitStack()

    def __enter__(self):
        try:
            import mediapipe as mp
        except ImportError as exc:
            raise Fault("vision", "Install the vision dependencies first.") from exc
        self.mp = mp
        v = mp.tasks.vision

        def open_task(kind, name, **options):
            settings = kind[0](
                base_options=mp.tasks.BaseOptions(model_asset_buffer=self.assets[name]),
                running_mode=v.RunningMode.VIDEO,
                **options,
            )
            return self.stack.enter_context(kind[1].create_from_options(settings))

        with self.stack:
            self.pose = open_task(
                (v.PoseLandmarkerOptions, v.PoseLandmarker), "pose_landmarker_lite", num_poses=2
            )
            self.face = open_task(
                (v.FaceLandmarkerOptions, v.FaceLandmarker), "face_landmarker", num_faces=2
            )
            self.hand = open_task(
                (v.HandLandmarkerOptions, v.HandLandmarker), "hand_landmarker", num_hands=2
            )
            self.stack = self.stack.pop_all()
        return self

    def __exit__(self, *args):
        self.stack.close()

    def observe(self, frame):
        image = self.mp.Image(
            image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(frame.rgb)
        )
        pose = self.pose.detect_for_video(image, frame.start).pose_landmarks
        face = self.face.detect_for_video(image, frame.start).face_landmarks
        hands = self.hand.detect_for_video(image, frame.start).hand_landmarks
        if len(pose) > 1 or len(face) > 1:
            return Observation(np.zeros(SIZE), "multiple-people", 0, False, False)
        return geometry(
            pose[0] if pose else [],
            face[0] if face else [],
            [xyz(points, range(21)) for points in hands],
        )
