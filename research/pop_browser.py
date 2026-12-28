"""Check a public PopSign sample through the browser without retaining pixels."""

from pathlib import Path
from threading import Thread
from tempfile import TemporaryDirectory
import argparse
from playwright.sync_api import sync_playwright, expect
from cadence.server import Server
from cadence.vault import Vault
from cadence.io import read, parse, create, encode, sha
from cadence.errors import require
from .pop_demo import sample
from .pop_verify import EVIDENCE


def run(models, chrome, out):
    study = parse(read(EVIDENCE / "manifest.json"))
    report = parse(read(EVIDENCE / "report.json"))
    expected = {r["id"]: r for r in report["runs"][3]["rows"]}
    outcomes = []
    with TemporaryDirectory() as temp, Server(0, models, Vault(Path(temp))) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            with sync_playwright() as pw:
                browser = pw.chromium.launch(
                    executable_path=chrome,
                    headless=True,
                    args=["--disable-background-networking", "--no-first-run"],
                )
                page = browser.new_page()
                page.set_default_timeout(25000)
                page.goto(server.origin)
                for name in ("hello", "no", "water"):
                    row = next(
                        c for c in study["clips"] if c["split"] == "test" and c["sign"] == name
                    )
                    data = sample(row)
                    page.locator("#picker").set_input_files(
                        {"name": "sign.mp4", "mimeType": "video/mp4", "buffer": data}
                    )
                    expect(page.locator("#start")).to_be_disabled()
                    page.locator("#singleSign").check()
                    page.locator("#reviewPermission").check()
                    page.locator("#speechPermission").check()
                    page.locator("#start").click()
                    expect(page.locator("#status")).to_have_text("Uncertain")
                    expect(page.locator("#confirm")).to_be_disabled()
                    expect(page.locator("#speak")).to_be_disabled()
                    expect(page.locator("textarea")).to_have_value("")
                    text = page.locator("#output").inner_text()
                    ref = expected[sha(data)]
                    scores = ref["score"]
                    if scores and not ref["quality"]:
                        best = max(range(len(scores)), key=scores.__getitem__)
                        label = report["config"]["labels"][best]
                        if label != "other" and scores[best] >= report["config"]["threshold"]:
                            require(
                                label.replace("thankyou", "thank you") in text,
                                "ui",
                                "Wrong display.",
                            )
                    outcomes.append(
                        {
                            "id": sha(data),
                            "target": name,
                            "display": text,
                            "confirmed": False,
                            "speech": False,
                        }
                    )
                    page.locator("#clear").click()
                browser.close()
        finally:
            server.shutdown()
            worker.join()
    create(out, encode({"version": 1, "model": report["config"]["sha256"], "outcomes": outcomes}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("models", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--chrome")
    args = parser.parse_args()
    run(args.models, args.chrome, args.output)
