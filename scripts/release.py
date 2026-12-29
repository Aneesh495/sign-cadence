"""Package a verified clean checkout. Publication is handled by the tagged workflow."""

from pathlib import Path
import sys
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED
from cadence.io import read, sha, encode, create
from cadence.verify import verify, verify_record
from cadence.acceptance import ANNOTATION
from cadence.io import parse
from scripts.browser import run as browser_run
from research.pop_verify import verify as verify_pop, EVIDENCE
from research.pop_audit import check as verify_comparison, COMPARISON
from research.pop_wide_verify import check as verify_wide, WIDE
from research.continuous_verify import check as verify_continuous, EVIDENCE as CONTINUOUS
from cadence.controls import control
from cadence.errors import require
from cadence.acceptance import ROOT


def build(evidence, destination):
    result = verify(evidence)
    controls = control(evidence)
    real = verify_pop()
    continuous = verify_continuous()
    comparison = verify_comparison()
    wide = verify_wide()
    destination.mkdir(exist_ok=False)
    subprocess.run(
        [sys.executable, "-m", "build", "--no-isolation", "--wheel", "--outdir", str(destination)],
        check=True,
        cwd=ROOT,
    )
    (wheel,) = destination.glob("*.whl")
    with TemporaryDirectory() as tmp:
        env = Path(tmp) / "venv"
        subprocess.run(["uv", "venv", "--python", sys.executable, str(env)], check=True)
        python = env / "bin/python"
        subprocess.run(
            [
                "uv",
                "pip",
                "sync",
                "--python",
                str(python),
                "--require-hashes",
                str(ROOT / "requirements.txt"),
            ],
            check=True,
        )
        subprocess.run(
            ["uv", "pip", "install", "--python", str(python), "--no-deps", str(wheel)], check=True
        )
        command = env / "bin/cadence"
        subprocess.run([command, "demo", "probe.mkv"], cwd=tmp, check=True)
        subprocess.run(
            [python, "-c", 'from cadence.classifier import load; load(); load(name="wide")'],
            cwd=tmp,
            check=True,
        )
        result_json = subprocess.check_output([command, "inspect", "--probe", "probe.mkv"], cwd=tmp)
        require(b'"occluded"' in result_json, "package", "Uncertainty missing.")
        bad = subprocess.run([command, "inspect", "probe.mkv"], cwd=tmp, capture_output=True)
        require(
            bad.returncode == 2 and b'"consent"' in bad.stderr,
            "package",
            "Missing permission gate.",
        )
    with TemporaryDirectory() as temp:
        browser_run(None, None, Path(temp))
        archive = read(Path(temp) / "browser.zip")
        with ZipFile(Path(temp) / "browser.zip") as z:
            receipt = parse(z.read("review.json"))["receipt"]
        verify_record(
            read(evidence / "probe.mkv"), parse(read(ANNOTATION)), archive, "en-US", receipt
        )
        screenshot = read(Path(temp) / "studio.png")
    with ZipFile(destination / "evidence.zip", "w", compression=ZIP_DEFLATED) as z:
        for item in sorted(EVIDENCE.glob("*.json")):
            z.write(item, "popsign/" + item.name)
        for item in sorted(CONTINUOUS.glob("*.json")):
            z.write(item, "continuous/" + item.name)
        for item in sorted(COMPARISON.glob("*.json")):
            z.write(item, "comparison/" + item.name)
        for item in sorted(WIDE.glob("*.json")):
            z.write(item, "wide/" + item.name)
        z.writestr("browser.zip", archive)
        z.writestr("studio.png", screenshot)
        for path in sorted(evidence.iterdir()):
            z.write(path, path.name)
        z.writestr(
            "verification.json",
            encode(
                {
                    **result,
                    **controls,
                    "popsign": real,
                    "continuous": continuous,
                    "comparison": comparison,
                    "wide": wide,
                    "wheel_sha256": sha(read(wheel)),
                    "browser_sha256": sha(archive),
                    "screenshot_sha256": sha(screenshot),
                }
            ),
        )
    create(destination / "release-notes.md", read(ROOT / "docs/preview.md"))
    create(destination / "requirements.txt", read(ROOT / "requirements.txt"))
    names = sorted(destination.iterdir())
    manifest = "".join(sha(read(p)) + "  " + p.name + "\n" for p in names)
    create(destination / "SHA256SUMS", manifest.encode())


if __name__ == "__main__":
    build(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
