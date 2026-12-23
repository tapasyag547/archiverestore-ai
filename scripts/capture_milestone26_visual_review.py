"""
ArchiveRestore AI — Milestone 2.6 Visual Review Capture Suite
=============================================================
Automates capturing high-resolution verification screenshots for Milestone 2.6:
1. Full UI with 4K photo at fit-to-screen (1.0x)
2. 4K photo at 2.0x zoom with pan preset (Top-Left)
3. 4K photo at 4.0x zoom with manual drawing
4. Multi-step undo/redo toolbar state
5. Manual erasing in zoomed viewport
6. Native-resolution export and side-by-side comparison
"""

import os
import sys
import time
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import requests
from playwright.sync_api import sync_playwright

OUTPUT_DIR = ROOT / "data" / "outputs" / "inspections" / "milestone26_review"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CHROME_PATH = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
PORT = 8507
URL = f"http://localhost:{PORT}"


def wait_for_server(url: str, timeout_sec: int = 25) -> bool:
    start = time.time()
    while time.time() - start < timeout_sec:
        try:
            r = requests.get(url, timeout=1.5)
            if r.status_code == 200:
                return True
        except Exception:
            pass
        time.sleep(0.5)
    return False


def wait_for_streamlit_idle(page, timeout_ms: int = 15000):
    try:
        page.wait_for_selector("[data-testid='stStatusWidget']", state="hidden", timeout=timeout_ms)
    except Exception:
        pass
    page.wait_for_timeout(1500)


def capture_review_suite():
    print("=" * 80)
    print("ARCHIVERESTORE AI — MILESTONE 2.6 VISUAL REVIEW SUITE")
    print("=" * 80)

    server_log = open(ROOT / "data" / "outputs" / "review_server.log", "w", encoding="utf-8")
    server_process = subprocess.Popen(
        [
            str(ROOT / ".venv" / "Scripts" / "python.exe"),
            "-m", "streamlit", "run",
            str(ROOT / "app" / "app.py"),
            "--server.headless", "true",
            "--server.port", str(PORT),
            "--browser.gatherUsageStats", "false"
        ],
        stdout=server_log,
        stderr=server_log,
        cwd=str(ROOT)
    )

    if not wait_for_server(URL, timeout_sec=30):
        print("ERROR: Streamlit review server failed to start.")
        server_process.kill()
        sys.exit(1)
    print(f" Review server active on {URL}")

    try:
        with sync_playwright() as p:
            print("Launching Chrome...")
            browser = p.chromium.launch(
                executable_path=CHROME_PATH,
                headless=True,
                args=["--window-size=1440,1100", "--disable-gpu", "--no-sandbox"]
            )
            context = browser.new_context(viewport={"width": 1440, "height": 1100})
            page = context.new_page()

            page.goto(URL, wait_until="networkidle")
            page.wait_for_selector("[data-testid='stRadio']", timeout=20000)

            # 1. Full UI with 4K photo at Fit-to-Screen (1.0x)
            print("\n[Capture 1] Full UI with 4K photo at fit-to-screen (1.0x)...")
            page.locator("[data-testid='stRadio'] label").filter(has_text="Load Benchmark Sample").click()
            page.wait_for_selector("[data-testid='stSelectbox']", timeout=20000)
            wait_for_streamlit_idle(page, timeout_ms=20000)

            shot1 = OUTPUT_DIR / "review_01_full_ui_fit.png"
            page.screenshot(path=str(shot1), full_page=True)
            print(f" Saved: {shot1.name}")

            # 2. 4K photo at 2.0x Zoom with Pan Preset
            print("\n[Capture 2] 4K photo at 2.0x zoom with pan preset...")
            st_sliders = page.locator("[data-testid='stSlider']").all()
            if len(st_sliders) >= 3:
                zoom_inp = st_sliders[2].locator("input[type='range']").first
                zoom_inp.focus()
                zoom_inp.press("ArrowRight")
                zoom_inp.press("ArrowRight")
                zoom_inp.press("Enter")
                wait_for_streamlit_idle(page, timeout_ms=15000)

                # Set Pan Preset to "Top-Left"
                pan_select = page.locator("[data-testid='stSelectbox']").filter(has_text="Viewport Region")
                if pan_select.count() > 0:
                    pan_select.click()
                    page.wait_for_timeout(500)
                    opt = page.locator("[role='option'], li").filter(has_text="Top-Left").first
                    if opt.is_visible():
                        opt.click()
                        wait_for_streamlit_idle(page)

            shot2 = OUTPUT_DIR / "review_02_zoom_2x_pan.png"
            page.screenshot(path=str(shot2), full_page=True)
            print(f" Saved: {shot2.name}")

            # 3. 4K photo at 4.0x Zoom with Manual Drawing
            print("\n[Capture 3] 4K photo at 4.0x zoom with manual drawing...")
            st_sliders = page.locator("[data-testid='stSlider']").all()
            if len(st_sliders) >= 3:
                zoom_inp = st_sliders[2].locator("input[type='range']").first
                zoom_inp.focus()
                zoom_inp.press("ArrowRight")
                zoom_inp.press("ArrowRight")
                zoom_inp.press("Enter")
                wait_for_streamlit_idle(page, timeout_ms=15000)

            # Paint manual defect stroke on canvas
            iframe_loc = page.frame_locator("iframe").first
            canvas = iframe_loc.locator("canvas").last
            if not canvas.is_visible():
                canvas = page.locator("canvas").first

            if canvas.is_visible():
                cbox = canvas.bounding_box()
                if cbox:
                    print(f" Canvas detected for 4x draw at x={cbox['x']}, y={cbox['y']}")
                    page.mouse.move(cbox["x"] + 100, cbox["y"] + 80)
                    page.mouse.down()
                    page.mouse.move(cbox["x"] + 220, cbox["y"] + 160, steps=8)
                    page.mouse.up()
                    wait_for_streamlit_idle(page, timeout_ms=10000)

            shot3 = OUTPUT_DIR / "review_03_zoom_4x_drawing.png"
            page.screenshot(path=str(shot3), full_page=True)
            print(f" Saved: {shot3.name}")

            # 4. Multi-step Undo / Redo Toolbar
            print("\n[Capture 4] Multi-step Undo/Redo Toolbar...")
            # Scroll to canvas toolbar area
            page.evaluate("window.scrollTo(0, 380)")
            page.wait_for_timeout(1000)

            shot4 = OUTPUT_DIR / "review_04_undo_redo.png"
            page.screenshot(path=str(shot4), full_page=False)
            print(f" Saved: {shot4.name}")

            # 5. Manual Erasing in Zoomed Viewport
            print("\n[Capture 5] Manual Erasing in Zoomed Viewport...")
            erase_radio = page.locator("[data-testid='stRadio'] label").filter(has_text="Erase Defect (Subtract)").first
            if erase_radio.is_visible():
                erase_radio.click()
                wait_for_streamlit_idle(page)

                if canvas.is_visible():
                    cbox = canvas.bounding_box()
                    if cbox:
                        page.mouse.move(cbox["x"] + 140, cbox["y"] + 110)
                        page.mouse.down()
                        page.mouse.move(cbox["x"] + 170, cbox["y"] + 130, steps=5)
                        page.mouse.up()
                        wait_for_streamlit_idle(page, timeout_ms=10000)

            shot5 = OUTPUT_DIR / "review_05_erasing_pan.png"
            page.screenshot(path=str(shot5), full_page=True)
            print(f" Saved: {shot5.name}")

            # 6. Native-Resolution Export & Side-by-Side Comparison
            print("\n[Capture 6] Native-Resolution Export & Comparison...")
            page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
            page.wait_for_timeout(2000)

            overlay_tab = page.get_by_role("tab", name="Overlay Inspection")
            if overlay_tab.count() > 0:
                overlay_tab.scroll_into_view_if_needed()
                overlay_tab.click()
                page.wait_for_timeout(1500)

            shot6 = OUTPUT_DIR / "review_06_exported_native_mask.png"
            page.screenshot(path=str(shot6), full_page=True)
            print(f" Saved: {shot6.name}")

            browser.close()
            print("\nAll 6 review screenshots captured successfully!")

    finally:
        server_process.kill()
        server_log.close()


if __name__ == "__main__":
    capture_review_suite()
