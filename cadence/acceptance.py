"""Capture public evidence only from the generated corpus and local speech routes."""

from pathlib import Path
import sys
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from .evaluate import campaign
from .fixture import clip
from .io import encode, create, sha, read, parse
from .review import Consent, Review
from .speech import speak
from .stream import decode
from .vault import Vault
from .errors import require
from .export import bundle
from .limits import storage
from .stress import run as stress

ROOT = Path(__file__).resolve().parent.parent
ANNOTATION = ROOT / "research/annotation.json"


def revision():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT).strip()

    require(
        not git("status", "--porcelain", "--untracked-files=no"), "source", "Commit source first."
    )
    files = (
        git("ls-files", "cadence", "research", "scripts", "pyproject.toml", "requirements.txt")
        .decode()
        .splitlines()
    )
    return {
        "commit": git("rev-parse", "HEAD").decode(),
        "files": {p: sha(read(ROOT / p)) for p in files},
    }


def seal(out):
    files = {f.name: sha(read(f)) for f in out.iterdir() if f.is_file() and f.name != "sha256.json"}
    create(out / "sha256.json", encode(files))


def demonstration(out):
    data = clip()
    create(out / "probe.mkv", data)
    source = sha(data)
    annotation = parse(read(ANNOTATION))
    matrix = {}
    for locale, text in annotation["corrected"].items():
        review = Review(decode(data, locale), source, Consent(True, True, True, True))
        require(
            review.observation["status"] == "uncertain" and not review.draft,
            "review",
            "Uncertain hypotheses must abstain.",
        )
        draft = review.digest()
        review.edit([dict(start=0, end=2000, text=text, locale=locale)], draft)
        review.confirm(review.digest())
        speak(review)
        matrix[locale] = review.receipt
        create(out / (locale + ".zip"), bundle(review))
    review = Review(decode(data, "en-US"), source, Consent(True, True, False, True))
    review.edit(
        [
            dict(start=0, end=800, text="I need help.", locale="en-US"),
            dict(start=1040, end=2000, text="Merci & au revoir.", locale="fr-FR"),
        ],
        review.digest(),
    )
    review.confirm(review.digest())
    speak(review)
    create(out / "mixed.zip", bundle(review))
    with TemporaryDirectory(dir=out) as temp:
        vault = Vault(Path(temp))
        record = vault.save(
            Review(decode(data, "en-US"), source, Consent(True, retain=True)),
            "synthetic retention test",
            1,
        )
        state = Vault(Path(temp)).open(record, "synthetic retention test")
        require(state["source_sha256"] == source, "vault", "Review missing after restart.")
        vault.open(record, "synthetic retention test", delete=True)
        require(not vault.path(record).exists(), "vault", "Delete failed.")
    return {
        "source": source,
        "annotation": sha(read(ANNOTATION)),
        "matrix": matrix,
        "retention": "restart and delete passed",
    }


def extended():
    data = clip(("LEFT", "NOT", "HELP") * 40, occlude=False)
    before = perf_counter_ns()
    outcome = decode(data, "en-US")
    elapsed = (perf_counter_ns() - before) // 1000
    return {
        "source": sha(data),
        "duration_ms": outcome["end"],
        "frames": outcome["frames"],
        "elapsed_us": elapsed,
        "history": outcome["history"],
        "spans": outcome["spans"],
        "reasons": outcome["reasons"],
    }


def run(out):
    storage(out.parent, 256 * 1024**2)
    source = revision()
    campaign(out)
    record = {
        "version": 1,
        "source": source,
        "scope": "generated probes only",
        "demo": demonstration(out),
        "clock": stress(out),
        "extended": extended(),
        "runtime": {"python": sys.version.split()[0], "platform": sys.platform},
    }
    create(out / "acceptance.json", encode(record))
    seal(out)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
