"""Generated motion probes. These symbols are artificial and have no ASL validity."""

from fractions import Fraction
from io import BytesIO

import av
from PIL import Image, ImageDraw

# The labels refer to movement targets in a controlled synthetic scene.
TARGETS = {
    "LEFT": (54, 86),
    "RIGHT": (186, 86),
    "HERE": (120, 111),
    "HELP": (96, 79),
    "NOT": (164, 130),
    "A": (77, 129),
    "B": (76, 60),
}
DEMO = ("LEFT", "NOT", "HELP")


def picture(token, phase, *, hidden=False, offset=(0, 0), scale=1.0, sway=0):
    image = Image.new("RGB", (240, 180), "#182437")
    draw = ImageDraw.Draw(image)

    def at(x, y):
        return (
            round(120 + (x - 120) * scale + offset[0]),
            round(90 + (y - 90) * scale + offset[1]),
        )

    def circle(x, y, r, color):
        draw.ellipse([at(x - r, y - r), at(x + r, y + r)], fill=color)

    draw.polygon([at(89, 75), at(151, 75), at(165, 180), at(75, 180)], fill="#425978")
    head = 120 + (sway if token == "NOT" else 0)
    circle(head, 47, 24, "#dfb79b")
    for side in (-1, 1):
        circle(head + side * 9, 46, 2, "#202635")
        brow = 36 if token == "HELP" else 40
        draw.line(
            [at(head + side * 5, brow), at(head + side * 13, brow - 1)], fill="#422a2b", width=2
        )
    draw.line([at(head - 6, 59), at(head + 6, 59)], fill="#6f4141", width=2)
    x, y = TARGETS.get(token, (84, 151))
    x += round(phase * 8)
    for shoulder, elbow, palm, color in [
        (88, (64, 120), (x, y), "#f6af47"),
        (152, (176, 120), (144, 86) if token == "HELP" else (162, 151), "#39d8bb"),
    ]:
        draw.line([at(shoulder, 82), at(*elbow), at(*palm)], fill="#68829e", width=10)
        if shoulder == 88 and hidden:
            continue
        circle(*palm, 9, color)
        if token in ("A", "B") and shoulder == 88:
            for finger in range(1 if token == "A" else 4):
                circle(x - 5 + finger * 4, y - 10, 2, color)
    for x in (88, 152):
        circle(x, 82, 4, "#b6dcff")
    if hidden:
        draw.rectangle([at(130, 105), at(194, 166)], fill="#586479")
    return image


def clip(tokens=DEMO, occlude=True):
    """Lossless VFR probe with a deliberate interruption inside the negation."""
    buffer = BytesIO()
    with av.open(buffer, "w", format="matroska") as container:
        container.flags |= av.container.Flags.bitexact.value
        stream = container.add_stream("ffv1", rate=20)
        stream.width, stream.height, stream.pix_fmt = 240, 180, "bgr0"
        stream.time_base = stream.codec_context.time_base = Fraction(1, 1000)
        pts = 0
        for i, token in enumerate(tokens):
            for j in range(12):
                hidden = occlude and i == 1 and j in (4, 5, 6)
                frame = av.VideoFrame.from_image(
                    picture(token, j / 12, hidden=hidden, sway=j % 6 - 3)
                )
                frame.pts = pts
                frame.time_base = Fraction(1, 1000)
                container.mux(stream.encode(frame))
                pts += (40, 60, 50)[j % 3]
            idle = av.VideoFrame.from_image(picture(None, 0))
            idle.pts, idle.time_base = pts, Fraction(1, 1000)
            container.mux(stream.encode(idle))
            pts += 100
        idle.pts = pts
        container.mux(stream.encode(idle))
        container.mux(stream.encode())
    return buffer.getvalue()
