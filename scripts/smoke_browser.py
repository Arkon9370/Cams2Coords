"""Exercise the pinned Gradio UI in Chromium with network requests blocked."""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen
from xml.etree import ElementTree as ET

from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "synthetic-landscape.png"


def wait_until_ready(url: str, server: subprocess.Popen) -> None:
    deadline = time.monotonic() + 40
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"Gradio exited with status {server.returncode}.")
        try:
            with urlopen(url + "/config", timeout=1):
                return
        except (URLError, TimeoutError):
            time.sleep(0.2)
    raise TimeoutError("Gradio did not become ready.")


def workflow(url: str, chromium: str | None) -> None:
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=chromium)
        page = browser.new_page()
        page.route("**/*", lambda route: route.continue_() if route.request.url.startswith(url + "/") else route.abort())
        page.goto(url)
        page.locator("input[type=file]").first.set_input_files(EXAMPLE)
        page.get_by_text(EXAMPLE.name, exact=False).first.wait_for()
        page.get_by_role("button", name="Process Image").click()
        expect(page.locator("#depth-status")).to_contain_text("Synthetic camera", timeout=15_000)

        image = page.locator("#click-image img").first
        expect(image).to_be_visible()
        width, height = image.evaluate("(img) => [img.naturalWidth, img.naturalHeight]")
        assert (width, height) == (2048, 1152), (width, height)
        previous = None
        for index, (x_ratio, y_ratio) in enumerate([(0.62, 0.68), (0.24, 0.38)], start=1):
            image.scroll_into_view_if_needed()
            box = image.bounding_box()
            assert box is not None
            scale = min(box["width"] / width, box["height"] / height, 1.0)
            click_x = box["x"] + box["width"] / 2 + width * scale * (x_ratio - 0.5)
            click_y = box["y"] + box["height"] / 2 + height * scale * (y_ratio - 0.5)
            page.mouse.click(click_x, click_y)
            chosen = page.locator("#selected-pixel")
            if previous is not None:
                expect(chosen).not_to_contain_text(previous)
            expect(chosen).to_contain_text("Selected pixel")
            text = chosen.get_by_text("Selected pixel", exact=False).inner_text().strip()
            previous = text
            x, y = map(int, text.removeprefix("Selected pixel (").removesuffix(")").split(", "))
            # Chromium rounds CSS coordinates to screen pixels before Gradio scales them.
            assert abs(x - width * x_ratio) <= 5 and abs(y - height * y_ratio) <= 5, (text, box)
            page.get_by_role("button", name="Calculate GPS & Add Target").click()
            expect(page.locator("#gps-result")).to_contain_text(f"Target {index}")
            depth = 30 + 0.01 * x + 0.02 * y
            expect(page.locator("#target-table")).to_contain_text(f"{depth:.2f}")

        frame = page.frame_locator("#target-map iframe")
        expect(frame.get_by_text("Target 2", exact=False)).to_be_visible()
        frame.get_by_role("button", name="Zoom in").click()

        for kind in ["GeoJSON", "CSV", "KML"]:
            page.get_by_role("button", name=f"Export {kind}").click()
            link = page.locator(f'#download-export a[download$=".{kind.lower()}"]')
            expect(link).to_be_visible()
            with page.expect_download() as pending:
                link.click()
            download = pending.value
            data = download.path().read_text()
            if kind == "GeoJSON":
                features = json.loads(data)["features"]
                assert len(features) == 2
                assert math.isclose(features[1]["properties"]["depth_m"], depth, abs_tol=1e-4)
            elif kind == "CSV":
                assert len(list(csv.DictReader(io.StringIO(data)))) == 2
            else:
                assert len(ET.fromstring(data).findall(".//{*}Placemark")) == 2

        # A changed setting marks results as out of date. An invalid one leaves them on screen.
        bearing = page.get_by_label("Camera azimuth clockwise from north (°)")
        update = page.get_by_role("button", name="Update targets")
        before = page.locator("#gps-result").inner_text()
        bearing.fill("999")
        expect(page.locator("#stale-note")).to_be_visible()
        update.click()
        expect(page.get_by_text("Azimuth must be between 0 and 360 degrees.")).to_be_visible()
        assert page.locator("#gps-result").inner_text() == before
        assert page.locator("span.error").count() == 0
        bearing.fill("180")
        update.click()
        expect(page.locator("#gps-result")).to_contain_text("Moved 2 earlier targets")
        expect(page.locator("#stale-note")).to_be_hidden()

        page.get_by_text("Lens settings", exact=True).click()
        page.get_by_role("textbox", name="Focal length (px)").fill("1800")
        page.get_by_role("textbox", name="Horizontal field of view (°)").fill("unused")
        page.get_by_role("button", name="Calculate GPS & Add Target").click()
        expect(page.locator("#gps-result")).to_contain_text("Manual focal length")

        page.get_by_role("button", name="Clear targets").click()
        expect(page.locator("#target-table")).not_to_contain_text("Target 1")
        assert page.locator("#target-map iframe").count() == 0
        browser.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chromium", help="Path to an existing Chromium executable.")
    args = parser.parse_args()
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    with subprocess.Popen([sys.executable, "app.py", "--mock", "--port", str(port)], cwd=ROOT) as server:
        try:
            wait_until_ready(url, server)
            workflow(url, args.chromium)
        finally:
            server.terminate()
    print("Browser smoke passed with two points, offline map, and GeoJSON, CSV and KML downloads.")


if __name__ == "__main__":
    main()
