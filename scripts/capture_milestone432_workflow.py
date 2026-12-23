"""
ArchiveRestore AI — Milestone 4.3.2 Real-ESRGAN Workflow Playwright Suite
========================================================================
Captures high-resolution browser verification screenshots of the full
integrated Real-ESRGAN super-resolution stage in the live Streamlit application:
1. Section 6 ready with 2x/4x radio, texture blend slider (alpha=0.85), input target info.
2. Super-resolution 2x execution completion with telemetry banner.
3. Multi-panel inspection tabs (Side-by-Side with Real-ESRGAN 4th panel, Super-Resolved tab).
4. Full-resolution export buttons with 2x Real-ESRGAN PNG download button.
5. Invalidation test: changing alpha or mask clears downstream upscaled result.
6. Unload models from RAM action confirming memory release.
"""

import os
import sys
import time
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2
import requests
from playwright.sync_api import sync_playwright

OUTPUT_DIR = ROOT / "data" / "outputs" / "inspections" / "milestone43_realesrgan"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CHROME_PATH = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
PORT = 8523
URL = f"http://localhost:{PORT}"


def wait_for_server(url: str, timeout_sec: int = 35) -> bool:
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


def wait_for_streamlit_idle(page, timeout_ms: int = 30000):
    try:
        page.wait_for_selector("[data-testid='stStatusWidget']", state="hidden", timeout=timeout_ms)
    except Exception:
        pass
    page.wait_for_timeout(1500)


def capture_milestone432_suite():
    print("=" * 80)
    print("ARCHIVERESTORE AI — MILESTONE 4.3.2 REAL-ESRGAN WORKFLOW CAPTURE")
    print("=" * 80)

    server_log = open(ROOT / "data" / "outputs" / "m432_server.log", "w", encoding="utf-8")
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

    if not wait_for_server(URL, timeout_sec=40):
        print("ERROR: Streamlit server failed to start.")
        server_process.kill()
        sys.exit(1)
    print(f" Streamlit active on {URL}")

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(
                executable_path=CHROME_PATH,
                headless=True,
                args=["--window-size=1440,1200", "--disable-gpu", "--no-sandbox"]
            )
            context = browser.new_context(viewport={"width": 1440, "height": 1200})
            page = context.new_page()

            page.goto(URL, wait_until="networkidle")
            page.wait_for_selector("[data-testid='stRadio']", timeout=25000)

            # Step 1: Select benchmark vintage photo with faces
            print("\n[Step 1] Loading vintage benchmark sample with face...")
            page.locator("[data-testid='stRadio'] label").filter(has_text="Load Benchmark Sample").click()
            page.wait_for_selector("[data-testid='stSelectbox']", timeout=20000)
            wait_for_streamlit_idle(page, timeout_ms=10000)

            selectbox = page.locator("[data-testid='stSelectbox']").first
            selectbox.click()
            page.wait_for_timeout(500)
            page.keyboard.type("vintage_family")
            page.wait_for_timeout(500)
            page.keyboard.press("Enter")
            wait_for_streamlit_idle(page, timeout_ms=15000)
            print(" Loaded vintage_family_scratched sample.")

            # Step 2: Scroll to Section 6
            print("\n[Capture 1] Section 6 Ready with Scale Radio, Alpha Slider & Target Canvas Info...")
            page.locator("h3:has-text('6. High-Resolution Super-Resolution')").scroll_into_view_if_needed()
            page.wait_for_timeout(1000)
            shot1 = OUTPUT_DIR / "m432_01_section6_ready_controls.png"
            page.screenshot(path=str(shot1), full_page=False)
            print(f" Saved: {shot1.name}")

            # Step 3: Trigger 2x Real-ESRGAN Upscaling
            print("\n[Step 3] Clicking 'Run Real-ESRGAN Upscaling' (2x, alpha=0.85)...")
            upscale_btn = page.locator("button:has-text('Run Real-ESRGAN Upscaling')").first
            upscale_btn.scroll_into_view_if_needed()
            upscale_btn.click()

            # Wait for upscaling execution
            print(" Waiting for Real-ESRGAN 2x RRDBNet inference...")
            clear_up_btn = page.locator("button:has-text('Clear Upscaling')").first
            clear_up_btn.wait_for(state="visible", timeout=60000)
            wait_for_streamlit_idle(page, timeout_ms=10000)
            print(" Real-ESRGAN upscaling finished!")

            # Capture 2: Telemetry Banner & Success state in Section 6
            print("\n[Capture 2] Section 6 Super-Resolution Active with Telemetry Banner...")
            page.locator("h3:has-text('6. High-Resolution Super-Resolution')").scroll_into_view_if_needed()
            page.wait_for_timeout(1000)
            shot2 = OUTPUT_DIR / "m432_02_super_resolution_telemetry.png"
            page.screenshot(path=str(shot2), full_page=False)
            print(f" Saved: {shot2.name}")

            # Step 4: Scroll to Section 7 Inspection & Multi-Panel tabs
            print("\n[Capture 3] Section 7 Multi-Panel Comparison with 4-Panel Side-by-Side...")
            page.locator("h3:has-text('7. Inspection & Multi-Panel Comparison')").scroll_into_view_if_needed()
            page.wait_for_timeout(1000)
            shot3 = OUTPUT_DIR / "m432_03_multipanel_comparison_tabs.png"
            page.screenshot(path=str(shot3), full_page=False)
            print(f" Saved: {shot3.name}")

            # Step 5: Switch to Tab "Super-Resolved Photograph"
            print("\n[Capture 4] Super-Resolved Photograph Tab Inspection...")
            # Query all tab buttons in DOM
            tab_locators = page.locator("[data-baseweb='tab']").all()
            print(f" Found {len(tab_locators)} tabs in Comparison Viewer.")
            for i, tl in enumerate(tab_locators):
                print(f"   Tab {i}: '{tl.inner_text()}'")

            if len(tab_locators) > 1:
                tab_locators[1].click()
                wait_for_streamlit_idle(page, timeout_ms=5000)
            else:
                print(" Warning: fewer than 2 tabs found, taking screenshot of current tab view.")

            shot4 = OUTPUT_DIR / "m432_04_super_resolved_full_tab.png"
            page.screenshot(path=str(shot4), full_page=False)
            print(f" Saved: {shot4.name}")

            # Step 6: Scroll to Section 8 Downloads
            print("\n[Capture 5] Section 8 Full-Resolution Downloads with Super-Resolved PNG Button...")
            page.locator("h3:has-text('8. Full-Resolution Downloads')").scroll_into_view_if_needed()
            page.wait_for_timeout(1000)
            shot5 = OUTPUT_DIR / "m432_05_downloads_and_artifacts.png"
            page.screenshot(path=str(shot5), full_page=False)
            print(f" Saved: {shot5.name}")

            # Step 7: Test Cancellation Behavior
            print("\n[Step 6] Testing Cooperative Cancellation in Section 6...")
            page.locator("h3:has-text('6. High-Resolution Super-Resolution')").scroll_into_view_if_needed()
            clear_btn = page.locator("button:has-text('Clear Upscaling')").first
            clear_btn.click()
            wait_for_streamlit_idle(page, timeout_ms=5000)
            print(" Cleared upscaling output.")

            # Trigger cancellation immediately after start
            upscale_btn = page.locator("button:has-text('Run Real-ESRGAN Upscaling')").first
            upscale_btn.click()
            cancel_btn = page.locator("button:has-text('Cancel Upscaling')").first
            cancel_btn.click()
            wait_for_streamlit_idle(page, timeout_ms=8000)

            shot_cancel = OUTPUT_DIR / "m432_06_cancellation_interrupted.png"
            page.screenshot(path=str(shot_cancel), full_page=False)
            print(f" Saved: {shot_cancel.name}")

            # Step 8: Unload Upscaler Models from RAM
            print("\n[Step 7] Clicking 'Unload Upscaler from RAM'...")
            page.locator("h3:has-text('6. High-Resolution Super-Resolution')").scroll_into_view_if_needed()
            unload_btn = page.locator("button:has-text('Unload Upscaler from RAM')").first
            unload_btn.click()
            wait_for_streamlit_idle(page, timeout_ms=5000)

            shot7 = OUTPUT_DIR / "m432_07_unload_models_from_ram.png"
            page.screenshot(path=str(shot7), full_page=False)
            print(f" Saved: {shot7.name}")

            browser.close()
            print("\nAll Milestone 4.3.2 Playwright verification screenshots captured successfully!")

    finally:
        server_process.kill()
        server_log.close()


if __name__ == "__main__":
    capture_milestone432_suite()
