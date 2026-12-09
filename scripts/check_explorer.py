"""Exercise benchmark navigation and a synthetic slowdown in the hosted Chrome browser."""
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import re
import shutil
from threading import Thread

from playwright.sync_api import expect, sync_playwright

docs = Path(__file__).resolve().parents[1] / "docs"
server = ThreadingHTTPServer(("127.0.0.1", 0), partial(SimpleHTTPRequestHandler, directory=str(docs)))
Thread(target=server.serve_forever, daemon=True).start()
try:
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=shutil.which("google-chrome"))
        page = browser.new_page(viewport={"width": 320, "height": 740})
        page.goto(f"http://127.0.0.1:{server.server_port}/")
        choices = page.locator("#runs a")
        assert choices.count() == 5
        app = page.locator("#panels .panel").last
        for choice in choices.all():
            choice.focus()
            page.keyboard.press("Enter")
            expect(choice).to_have_attribute("aria-current", "true")
            expect(app).to_contain_text("Program output: identical.")
        # Exercise the CLI's slower direction without presenting synthetic data as a measurement.
        sample = (docs / "assets/demo-apple-m4.txt").read_text()
        slower = (sample.replace("5.24 s  7.16 s", "400 us  500 us")
                  .replace("3.15 s  3.60 s", "600 us  600 us")
                  .replace("1.66x faster", "1.50x SLOWER")
                  .replace("Program output: identical.", "Program output: differs between runs."))
        policy = ("Best dispatch policy: use the port from 65.5 kB of input upward. "
                  "Speedup across the recorded calls: 34.85x")
        slower = slower.replace("The port wins from 65.5 kB of input upward. With that cutoff: 34.85x", policy)
        page.route("**/demo-apple-m4.txt", lambda route: route.fulfill(body=slower))
        page.reload()
        expect(app).to_contain_text("1.50× slower")
        expect(app).to_contain_text("400 us")
        expect(page.locator("#input-sizes")).to_contain_text(policy)
        expect(app).to_contain_text("Program output: differs between runs.")
        width = app.locator(".gpu").evaluate("(e) => e.style.width")
        assert width == "100%", width
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        slower = slower.split("Program output:")[0]
        page.reload()
        expect(app).to_contain_text("1.50× slower")
        expect(app).not_to_contain_text("Program output:")
        card = docs.parent / "examples/sklearn-mds/cuda-anything-card.svg"
        page.goto(card.as_uri())
        result = page.get_by_role("img", name="cuda-anything results on NVIDIA GeForce RTX 4060")
        expect(result).to_have_accessible_description(re.compile(r"_smacof_single: 13.6x speedup.*26,485,428 values match.*Whole program including startup: 41.29 s to 5.21 s, 7.9x speedup, same output"))
        browser.close()
finally:
    server.shutdown()
    server.server_close()
