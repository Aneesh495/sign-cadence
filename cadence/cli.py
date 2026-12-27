from argparse import ArgumentParser
from pathlib import Path
import sys

from .captions import vtt
from .errors import Fault
from .fixture import clip
from .io import create, encode, read
from .reader import reference


def main():
    parser = ArgumentParser(prog="cadence")
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo")
    demo.add_argument("out", type=Path)
    inspect = commands.add_parser("inspect")
    inspect.add_argument("video", type=Path)
    inspect.add_argument("--vtt", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "demo":
            create(args.out, clip())
            return
        spans = reference(read(args.video))
        if args.vtt:
            create(args.vtt, vtt((s["start"], s["end"], "[probe] " + s["label"]) for s in spans))
        print(encode({"mode": "synthetic", "spans": spans}).decode())
    except (Fault, OSError) as exc:
        print(
            encode(exc.status() if isinstance(exc, Fault) else {"error": "io"}).decode(),
            file=sys.stderr,
        )
        return 2


if __name__ == "__main__":
    sys.exit(main())
