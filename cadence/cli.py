from argparse import ArgumentParser
from pathlib import Path
from contextlib import ExitStack
import sys
from .errors import Fault, require
from .fixture import clip
from .io import create, encode, read, parse, sha
from .language import LOCALES
from .reader import reference
from .review import Review, Consent
from .speech import speak
from .stream import decode
from .export import bundle
from .vision import Landmarks, weights
from .vault import Vault
from .private import fit, load
from .rights import freeze


def parser():
    root = ArgumentParser(prog="cadence")
    commands = root.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo")
    demo.add_argument("out", type=Path)
    demo.add_argument("--clear", action="store_true")
    inspect = commands.add_parser("inspect")
    inspect.add_argument("video", type=Path)
    inspect.add_argument("--locale", choices=LOCALES, default="en-US")
    inspect.add_argument("--probe", action="store_true", help="Generated movement probes only")
    inspect.add_argument("--consent", action="store_true")
    inspect.add_argument("--models", type=Path)
    inspect.add_argument("--checkpoint", type=Path)
    inspect.add_argument(
        "--isolated", action="store_true", help="Recognize one of six supported ASL signs."
    )
    inspect.add_argument("--digest")
    inspect.add_argument("--cues", type=Path, help="JSON list of corrected, timed captions")
    inspect.add_argument("--confirm", help="Digest of the reviewed revision")
    inspect.add_argument("--speech", action="store_true")
    inspect.add_argument("--export", type=Path)
    inspect.add_argument("--reference", action="store_true")
    tasks = commands.add_parser("models")
    tasks.add_argument("directory", type=Path)
    tasks.add_argument("--fetch", action="store_true")
    manifest = commands.add_parser("manifest")
    manifest.add_argument("path", type=Path)
    manifest.add_argument("--approved")
    training = commands.add_parser("fit")
    training.add_argument("manifest", type=Path)
    training.add_argument("directory", type=Path)
    training.add_argument("models", type=Path)
    training.add_argument("out", type=Path)
    training.add_argument("--approved", required=True)
    training.add_argument("--seed", type=int, default=17)
    serve = commands.add_parser("serve")
    serve.add_argument("--port", type=int, default=8765)
    serve.add_argument("--models", type=Path)
    serve.add_argument("--checkpoint", type=Path)
    serve.add_argument("--digest")
    serve.add_argument("--vault", type=Path, default=Path(".local"))
    purge = commands.add_parser("purge")
    purge.add_argument("vault", type=Path)
    return root


def inspect(args):
    require(args.probe or args.consent, "consent", "Confirm permission with --consent.")
    require(args.probe or args.models, "vision", "Provide --models for a capture.")
    require(not args.probe or not args.checkpoint, "model", "Probe weights are fixed.")
    require(
        not args.isolated or (not args.probe and not args.checkpoint),
        "task",
        "Use a single recognition mode.",
    )
    data = read(args.video)
    with ExitStack() as stack:
        detector = None if args.probe else stack.enter_context(Landmarks(args.models))
        model, words = load(args.checkpoint, args.digest) if args.checkpoint else (None, None)
        if args.isolated:
            from .classifier import DEFAULT_MODEL, load as load_isolated

            model = load_isolated(name=DEFAULT_MODEL)
        result = decode(data, args.locale, detector, model, words)
    review = Review(result, sha(data), Consent(True, args.speech, False, bool(args.export)))
    if args.cues:
        review.edit(parse(read(args.cues, 64 * 1024)), review.digest())
    if args.confirm:
        review.confirm(args.confirm)
    if args.speech:
        require(args.export, "export", "Specify --export for speech.")
        speak(review)
    if args.export:
        create(args.export, bundle(review))
    state = review.state()
    if args.reference:
        require(args.probe, "probe", "Reference available only for probes.")
        state["reference"] = reference(data)
    return state


def run(args):
    if args.command == "demo":
        create(args.out, clip(occlude=not args.clear))
        return {"status": "generated", "source": "synthetic"}
    if args.command == "inspect":
        return inspect(args)
    if args.command == "models":
        args.directory.mkdir(exist_ok=True)
        return {k: sha(v) for k, v in weights(args.directory, args.fetch).items()}
    if args.command == "manifest":
        plan = freeze(parse(read(args.path)), args.approved)
        return {"sha256": plan.digest, "clips": len(plan.rows)}
    if args.command == "fit":
        return fit(args.manifest, args.approved, args.directory, args.models, args.out, args.seed)
    if args.command == "purge":
        return {"deleted": Vault(args.vault).purge()}
    if args.command == "serve":
        from .server import serve

        serve(args)


def main():
    args = parser().parse_args()
    try:
        result = run(args)
        if result is not None:
            print(encode(result).decode())
    except (Fault, OSError, ValueError) as exc:
        print(
            encode(exc.status() if isinstance(exc, Fault) else {"error": "io"}).decode(),
            file=sys.stderr,
        )
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
