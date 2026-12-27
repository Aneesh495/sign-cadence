"""Exercise the same HTTP routes a user invokes. No physical camera or external network."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from zipfile import ZipFile
from playwright.sync_api import sync_playwright, expect
from cadence.server import Server
from cadence.vault import Vault
from cadence.fixture import clip
from cadence.io import parse, sha, create
from cadence.speech import pcm


def run(models, executable, output):
    with TemporaryDirectory() as tmp, Server(0, models, Vault(Path(tmp))) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with sync_playwright() as pw:
                browser = pw.chromium.launch(
                    executable_path=executable,
                    headless=True,
                    args=[
                        "--use-fake-device-for-media-stream",
                        "--use-fake-ui-for-media-stream",
                        "--disable-background-networking",
                        "--no-first-run",
                    ],
                )
                page = browser.new_page(viewport={"width": 1380, "height": 940})
                page.set_default_timeout(10000)
                errors = []
                page.on("pageerror", lambda e: errors.append(str(e)))
                page.goto(server.origin)

                def click(key):
                    return page.locator("#" + key).click()

                click("sample")
                expect(page.locator("#status")).to_have_text("Uncertain")
                expect(page.locator("#speak")).to_be_disabled()
                page.locator(".issue").click()
                expect(page.locator("#quality")).to_have_text("occluded")
                page.locator("textarea").fill("They do not need help.")
                page.locator(".end").fill("2000")
                click("edit")
                expect(page.locator("#revision")).to_have_text("Revision 1")
                expect(page.locator("#speak")).to_be_disabled()
                click("confirm")
                expect(page.locator("#speak")).to_be_enabled()
                click("speak")
                expect(page.locator("#audio")).to_be_visible()
                expect(page.locator("#audioStatus")).to_have_text("Generated")
                expect(page.locator("#quality")).to_have_text("occluded")
                if output:
                    page.screenshot(path=str(output / "studio.png"), full_page=True)
                with page.expect_download() as pending:
                    click("export")
                with ZipFile(pending.value.path()) as archive:
                    state = parse(archive.read("review.json"))
                    assert sha(archive.read("speech.wav")) == state["receipt"]["sha256"]
                    assert pcm(archive.read("speech.wav"))
                    assert b"do not" in archive.read("captions.vtt")
                    assert state["source_sha256"] == sha(clip())
                    if output:
                        create(output / "browser.zip", pending.value.path().read_bytes())
                page.locator("textarea").fill("They need help.")
                expect(page.locator("#audio")).to_be_hidden()
                expect(page.locator("#export")).to_be_disabled()
                click("edit")
                click("retain")
                page.locator("#password").fill("synthetic review secret")
                click("save")
                expect(page.locator("#stored")).to_contain_text("Saved")
                click("closeVault")
                click("vaultBtn")
                page.locator("#password").fill("synthetic review secret")
                click("open")
                expect(page.locator("#stored")).to_contain_text("They need help.")
                click("delete")
                expect(page.locator("#stored")).to_have_text("Deleted")
                click("closeVault")
                expect(page.locator("#sample")).to_be_enabled()
                assert not list(Path(tmp).glob("*.scv"))
                page.set_viewport_size({"width": 375, "height": 812})
                assert page.evaluate("document.documentElement.scrollWidth") <= 375
                if models:
                    page.locator("#picker").set_input_files(
                        {"name": "probe.mkv", "mimeType": "video/x-matroska", "buffer": clip()}
                    )
                    expect(page.locator("#start")).to_be_disabled()
                    click("reviewPermission")
                    click("start")
                    expect(page.locator("#reason")).to_contain_text("no authorized model")
                    click("clear")
                    click("camera")
                    click("reviewPermission")
                    click("start")
                    expect(page.locator("#counts")).to_contain_text("frames")
                    click("pause")
                    expect(page.locator("#pause")).to_have_text("Resume")
                    click("pause")
                    click("finish")
                    expect(page.locator("#reason")).to_contain_text("no authorized model")
                    expect(page.locator("#speak")).to_be_disabled()
                assert not errors, errors
                browser.close()
                print(
                    "Browser passed: occlusion, correction, speech, export, invalidation, retention, deletion, mobile."
                    + (" File and simulated camera passed." if models else "")
                )
        finally:
            server.shutdown()
            thread.join()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=Path)
    parser.add_argument("--chrome")
    parser.add_argument("--out", type=Path)
    config = parser.parse_args()
    run(config.models, config.chrome, config.out)
