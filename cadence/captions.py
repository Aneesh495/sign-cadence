from html import escape
import unicodedata

from .errors import require


def clean(text):
    require(isinstance(text, str), "caption", "Expected a caption.")
    text = unicodedata.normalize("NFC", text).strip()
    require(
        0 < len(text) <= 300 and all(c.isprintable() for c in text),
        "caption",
        "Use 1 to 300 printable characters.",
    )
    return text


def timestamp(ms):
    seconds, ms = divmod(ms, 1000)
    minutes, seconds = divmod(seconds, 60)
    return f"{minutes // 60:02d}:{minutes % 60:02d}:{seconds:02d}.{ms:03d}"


def vtt(cues):
    blocks = ["WEBVTT"]
    previous = 0
    for start, end, text in cues:
        require(previous <= start < end, "span", "Invalid cue interval.")
        blocks.append(
            f"{timestamp(start)} --> {timestamp(end)}\n{escape(clean(text), quote=False)}"
        )
        previous = end
    return ("\n\n".join(blocks) + "\n").encode()
