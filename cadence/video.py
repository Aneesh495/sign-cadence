"""Decode one immutable buffer. Preserve the presentation clock even across gaps."""

from dataclasses import dataclass
from fractions import Fraction
from io import BytesIO

import av
import numpy as np

from .errors import Fault, require
from .limits import GAP_MS, MAX_BYTES, MAX_FRAMES, MAX_MS, MAX_PIXELS


@dataclass(frozen=True)
class Frame:
    start: int
    end: int
    rgb: np.ndarray


def frames(data: bytes, *, long_edge=None):
    require(0 < len(data) <= MAX_BYTES, "size", "Video must fit in 64 MiB.")
    previous = None
    origin = None
    try:
        with av.open(
            BytesIO(data),
            format="mov" if data[4:8] == b"ftyp" else "matroska",
            options={
                "protocol_whitelist": "file,pipe",
                "enable_drefs": "0",
                "max_pixels": str(MAX_PIXELS),
            },
        ) as container:
            require(len(container.streams.video) == 1, "stream", "Use a single video track.")
            stream = container.streams.video[0]
            require(
                stream.codec_context.name in ("h264", "vp8", "vp9", "mpeg4", "ffv1"),
                "codec",
                "Unsupported video codec.",
            )
            stream.codec_context.thread_count = 1
            for index, picture in enumerate(container.decode(stream)):
                require(
                    index < MAX_FRAMES and picture.width * picture.height <= MAX_PIXELS,
                    "limit",
                    "Frame count or dimensions exceeded.",
                )
                require(
                    picture.pts is not None and picture.time_base and not picture.is_corrupt,
                    "clock",
                    "Missing timestamp or corrupt frame.",
                )
                pts = Fraction(picture.pts) * picture.time_base
                if origin is None:
                    origin = pts
                start = round((pts - origin) * 1000)
                require(start < MAX_MS, "duration", "Video exceeds two minutes.")
                if previous:
                    begin, rgb, duration = previous
                    require(start > begin, "clock", "Timestamps must increase in milliseconds.")
                    delta = start - begin
                    end = start if delta <= GAP_MS else begin + min(duration, 100)
                    yield Frame(begin, end, rgb)
                duration = round((picture.duration or 0) * picture.time_base * 1000)
                if long_edge and max(picture.width, picture.height) > long_edge:
                    ratio = long_edge / max(picture.width, picture.height)
                    picture = picture.reformat(
                        width=round(picture.width * ratio),
                        height=round(picture.height * ratio),
                        format="rgb24",
                    )
                previous = (start, picture.to_ndarray(format="rgb24"), max(1, duration or 40))
            require(previous is not None, "empty", "No decodable frames.")
            begin, rgb, duration = previous
            yield Frame(begin, min(MAX_MS, begin + min(GAP_MS, duration)), rgb)
    except (av.error.FFmpegError, OverflowError, OSError) as exc:
        raise Fault("decode", "Cannot decode this MP4 or WebM.") from exc
