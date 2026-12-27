"""Bounded camera ingest with one pending frame and a hash of the actual JPEG bytes."""

from hashlib import sha256
from io import BytesIO
from contextlib import ExitStack
from PIL import Image
import numpy as np
from .errors import Fault, require
from .stream import Stream
from .video import Frame
from .limits import MAX_MS, MAX_FRAMES, GAP_MS
from .review import Review
from .vision import Landmarks


def jpeg(data):
    require(len(data) <= 600_000, "size", "Camera frame too large.")
    try:
        with Image.open(BytesIO(data), formats=["JPEG"]) as image:
            require(image.width * image.height <= 1280 * 720, "size", "Camera frame exceeds 720p.")
            return np.asarray(image.convert("RGB"))
    except (OSError, Image.DecompressionBombError) as exc:
        raise Fault("camera", "Invalid frame.") from exc


class Capture:
    def __init__(self, consent, locale, models, model=None, vocab=None):
        self.consent = consent
        self.stack = ExitStack()
        with self.stack:
            detector = self.stack.enter_context(Landmarks(models))
            self.stream = Stream(locale, detector, model, vocab)
            self.stack = self.stack.pop_all()
        self.pending = None
        self.count = 0
        self.hash = sha256(b"cadence-camera-v1")
        self.paused = False

    def push(self, stamp, data):
        require(not self.paused, "paused", "Resume capture first.")
        require(
            type(stamp) is int and 0 <= stamp < MAX_MS and self.count < MAX_FRAMES,
            "limit",
            "Camera limit exceeded.",
        )
        require(self.pending is None or self.pending[0] < stamp, "clock", "Duplicate camera frame.")
        image = jpeg(data)
        if self.pending:
            start, previous = self.pending
            self.stream.push(
                Frame(start, stamp if stamp - start <= GAP_MS else start + 50, previous)
            )
        self.hash.update(stamp.to_bytes(4, "big") + len(data).to_bytes(4, "big") + data)
        self.pending = (stamp, image)
        self.count += 1
        if self.stream.clock:
            return self.stream.result()
        return {"status": "buffering", "frames": 0}

    def finish(self):
        require(self.pending is not None, "empty", "No camera frames.")
        start, previous = self.pending
        self.stream.push(Frame(start, min(MAX_MS, start + 50), previous))
        result = Review(self.stream.result(), self.hash.hexdigest(), self.consent)
        self.close()
        return result

    def close(self):
        self.stack.close()
        self.pending = None
