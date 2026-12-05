"""Render all 6 slides from final/presentation/slides.html at 1920x1080 via headless Playwright Chromium."""

from __future__ import annotations

import functools
import http.server
import socketserver
import threading
from pathlib import Path

from playwright.sync_api import sync_playwright

FINAL_DIR = Path(__file__).resolve().parents[1]
RENDERS_DIR = Path(__file__).resolve().parent / "renders"
NUM_SLIDES = 6


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format, *args):
        return


def main() -> None:
    RENDERS_DIR.mkdir(parents=True, exist_ok=True)
    handler = functools.partial(_QuietHandler, directory=str(FINAL_DIR))
    with socketserver.TCPServer(("127.0.0.1", 0), handler) as httpd:
        port = httpd.server_address[1]
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()

        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            page = browser.new_page(viewport={"width": 1920, "height": 1080})
            for idx in range(1, NUM_SLIDES + 1):
                url = f"http://127.0.0.1:{port}/presentation/slides.html?slide={idx}&print=1"
                page.goto(url, wait_until="networkidle")
                page.wait_for_function("Array.from(document.images).every(img => img.complete && img.naturalWidth > 0)")
                if idx == 5:
                    # Wait for MIDAS video (or fallback GIF), seek to Stage 4 Capstan Hold (~7.85 s / 9.60 s)
                    page.wait_for_function(
                        "() => { const v = document.getElementById('midas-video'); "
                        "return (v && v.readyState >= 2 && isFinite(v.duration) && v.duration > 0) || "
                        "document.getElementById('midas-gif-fallback').style.display !== 'none'; }"
                    )
                    page.evaluate(
                        "() => { const v = document.getElementById('midas-video'); "
                        "if (v && v.style.display !== 'none' && isFinite(v.duration) && v.duration > 0) {"
                        "  v.pause(); v.currentTime = v.duration * (7.85 / 9.60);"
                        "} window.__setMidasStageTime(7.85); }"
                    )
                    page.wait_for_timeout(250)
                out_path = RENDERS_DIR / f"slide_{idx:02d}.png"
                page.screenshot(path=str(out_path))
                print(f"Saved {out_path}")
            browser.close()

        httpd.shutdown()


if __name__ == "__main__":
    main()
