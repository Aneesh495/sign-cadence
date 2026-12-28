"""Verify the private continuous checkpoint through ordinary CLI and browser file review."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from time import perf_counter_ns
from cadence.io import read, sha, encode, create, parse
from cadence.errors import require
from cadence.private import load
from cadence.cli import parser
from cadence.cli import inspect
from cadence.server import Server
from cadence.vault import Vault
from .continuous_data import fetch
from .continuous_verify import EVIDENCE


def recording(row):
    data = fetch(row["path"])
    require(sha(data) == row["id"], "source", "Clip changed.")
    return data


def browser(data, models, checkpoint, chrome):
    from playwright.sync_api import sync_playwright, expect

    with TemporaryDirectory() as temp, Server(0, models, Vault(Path(temp)), checkpoint) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with sync_playwright() as pw:
                app = pw.chromium.launch(
                    executable_path=chrome, headless=True, args=["--disable-background-networking"]
                )
                page = app.new_page()
                errors = []
                page.on("pageerror", lambda exc: errors.append(str(exc)))
                page.set_default_timeout(30000)
                page.goto(server.origin)
                page.locator("#picker").set_input_files(
                    {"name": "clip.mp4", "mimeType": "video/mp4", "buffer": data}
                )
                expect(page.locator("#start")).to_be_disabled()
                page.locator("#reviewPermission").check()
                page.locator("#start").click()
                expect(page.locator("#status")).to_have_text("Uncertain")
                expect(page.locator("#speak")).to_be_disabled()
                expect(page.locator("#confirm")).to_be_disabled()
                expect(page.locator("textarea")).to_have_value("")
                expect(page.locator("#reason")).to_contain_text("research word review")
                count = page.locator("#spans button").count()
                require(count > 0, "browser", "No timed hypotheses.")
                page.locator("#spans button").first.click()
                require(not errors, "browser", "Browser error.")
                details = {
                    "source": sha(data),
                    "span_count": count,
                    "status": "uncertain",
                    "confirmed": False,
                    "speech": False,
                }
                page.locator("#clear").click()
                app.close()
                return details
        finally:
            server.shutdown()
            thread.join()


def demo(models, weights, chrome, out):
    report = parse(read(EVIDENCE / "report.json"))
    manifest = parse(read(EVIDENCE / "manifest.json"))
    checkpoint = load(weights, report["checkpoint"])
    refs = {r["id"]: r for r in report["test"]["ensemble"]["rows"]}
    rows = [r for r in manifest["clips"] if r["split"] == "test" and "id" in r][:6]
    results = []
    for row in rows:
        data = recording(row)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "private.mp4"
            create(path, data)
            params = parser().parse_args(
                [
                    "inspect",
                    str(path),
                    "--consent",
                    "--models",
                    str(models),
                    "--checkpoint",
                    str(weights),
                    "--digest",
                    report["checkpoint"],
                ]
            )
            start = perf_counter_ns()
            state = inspect(params)
            elapsed = (perf_counter_ns() - start) // 1000
        obs = state["observation"]
        require(
            state["source_sha256"] == row["id"] and obs["research_model"] == report["checkpoint"],
            "source",
            "Wrong input or model.",
        )
        require(
            not state["cues"]
            and not state["confirmed"]
            and not state["receipt"]
            and obs["status"] == "uncertain",
            "review",
            "Unsafe approval.",
        )
        reference = refs[row["id"]]
        spans = [[hit["start"], hit["end"]] for hit in obs["spans"]]
        require(
            spans == reference["spans"]
            and sha(encode([hit["label"] for hit in obs["spans"]]))
            == reference["hypothesis_sha256"],
            "replay",
            "Inference differs from benchmark.",
        )
        results.append(
            {
                "source": row["id"],
                "span_count": len(spans),
                "frames": obs["frames"],
                "sampled": obs["sampled_frames"],
                "status": "uncertain",
                "confirmed": False,
                "speech": False,
                "elapsed_us": elapsed,
            }
        )
        if len(results) == 1:
            ui = browser(data, models, checkpoint, chrome)
            require(ui["span_count"] == len(spans), "browser", "Different browser result.")
    create(
        out,
        encode(
            {
                "version": 1,
                "scope": "research-only",
                "checkpoint": report["checkpoint"],
                "cli": results,
                "browser": ui,
            }
        ),
    )
    print("Verified six file observations, one browser review and silence.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("models", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--chrome")
    a = p.parse_args()
    demo(a.models, a.weights, a.chrome, a.output)
