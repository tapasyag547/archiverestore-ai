"""
ArchiveRestore AI — Milestone 4.4.2 Colorization Workflow Playwright Suite
==========================================================================
Captures high-resolution browser verification screenshots of the full
integrated historical colorization stage in the live Streamlit application:
1. Section 7 ready with prominent AI disclosure, model selector (default SIGGRAPH17), and beta slider (default 0.65).
2. Colorization execution with real-time status and persistent telemetry banner.
3. Section 8 Multi-Panel inspection tabs (4-panel side-by-side with Colorized 4th panel, Colorized photograph tab).
4. Section 9 Full-Resolution Downloads with dedicated Colorized PNG export button.
5. Invalidation test: Clearing colorization restores exact upstream canvas.
6. Memory cleanup: Unload colorizer models from RAM.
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

OUTPUT_DIR = ROOT / "data" / "outputs" / "inspections" / "milestone442_colorizer"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CHROME_PATH = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
PORT = 8525
URL = f"http://localhost:{PORT}"


def wait_for_server(url: str, timeout_sec: int = 40) -> bool:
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


def capture_milestone442_suite():
    print("=" * 80)
    print("ARCHIVERESTORE AI — MILESTONE 4.4.2 COLORIZATION WORKFLOW CAPTURE")
    print("=" * 80)

    server_log = open(ROOT / "data" / "outputs" / "m442_server.log", "w", encoding="utf-8")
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

            # Step 2: Scroll to Section 7
            print("\n[Capture 1] Section 7 Ready with AI Disclosure, Model Selector & Beta Slider...")
            page.locator("h3:has-text('7. Historical Photograph Colorization')").scroll_into_view_if_needed()
            page.wait_for_timeout(1000)
            shot1 = OUTPUT_DIR / "m442_01_section7_ready_controls.png"
            page.screenshot(path=str(shot1), full_page=False)
            print(f" Saved: {shot1.name}")

            # Step 3: Trigger Colorization with default SIGGRAPH17 and beta=0.65
            print("\n[Step 3] Clicking 'Run Colorization' (SIGGRAPH17, beta=0.65)...")
            col_btn = page.locator("button:has-text('Run Colorization')").first
            col_btn.scroll_into_view_if_needed()
            col_btn.click()

            # Wait for colorization execution
            print(" Waiting for SIGGRAPH17 colorization inference...")
            clear_col_btn = page.locator("button:has-text('Clear Colorization')").first
            clear_col_btn.wait_for(state="visible", timeout=60000)
            wait_for_streamlit_idle(page, timeout_ms=10000)
            print(" Colorization finished!")

            # Capture 2: Telemetry Banner & Success state in Section 7
            print("\n[Capture 2] Section 7 Colorization Active with Telemetry Banner...")
            page.locator("h3:has-text('7. Historical Photograph Colorization')").scroll_into_view_if_needed()
            page.wait_for_timeout(1000)
            shot2 = OUTPUT_DIR / "m442_02_colorization_telemetry.png"
            page.screenshot(path=str(shot2), full_page=False)
            print(f" Saved: {shot2.name}")

            # Step 4: Scroll to Section 8 Multi-Panel tabs
            print("\n[Capture 3] Section 8 Multi-Panel Comparison with Colorized Tab...")
            page.locator("h3:has-text('8. Inspection & Multi-Panel Comparison')").scroll_into_view_if_needed()
            page.wait_for_timeout(1000)
            shot3 = OUTPUT_DIR / "m442_03_multipanel_comparison_tabs.png"
            page.screenshot(path=str(shot3), full_page=False)
            print(f" Saved: {shot3.name}")

            # Step 5: Switch to Tab "Colorized Photograph"
            print("\n[Capture 4] Colorized Photograph Tab Inspection...")
            tab_locators = page.locator("[data-baseweb='tab']").all()
            if len(tab_locators) > 1:
                tab_locators[1].click()
                wait_for_streamlit_idle(page, timeout_ms=5000)

            shot4 = OUTPUT_DIR / "m442_04_colorized_full_tab.png"
            page.screenshot(path=str(shot4), full_page=False)
            print(f" Saved: {shot4.name}")

            # Step 6: Scroll to Section 9 Downloads
            print("\n[Capture 5] Section 9 Full-Resolution Downloads with Colorized PNG Button...")
            page.locator("h3:has-text('9. Full-Resolution Downloads')").scroll_into_view_if_needed()
            page.wait_for_timeout(1000)
            shot5 = OUTPUT_DIR / "m442_05_downloads_and_artifacts.png"
            page.screenshot(path=str(shot5), full_page=False)
            print(f" Saved: {shot5.name}")

            # Step 7: Test Clearing Colorization (reverts cleanly to upstream)
            print("\n[Step 6] Testing Clear Colorization...")
            page.locator("h3:has-text('7. Historical Photograph Colorization')").scroll_into_view_if_needed()
            clear_btn = page.locator("button:has-text('Clear Colorization')").first
            clear_btn.click()
            wait_for_streamlit_idle(page, timeout_ms=5000)
            print(" Cleared colorization output.")

            shot_cleared = OUTPUT_DIR / "m442_06_cleared_reverted_to_upstream.png"
            page.screenshot(path=str(shot_cleared), full_page=False)
            print(f" Saved: {shot_cleared.name}")

            # Step 8: Unload Colorizer Models from RAM
            print("\n[Step 7] Clicking 'Unload Colorizer from RAM'...")
            page.locator("h3:has-text('7. Historical Photograph Colorization')").scroll_into_view_if_needed()
            unload_btn = page.locator("button:has-text('Unload Colorizer from RAM')").first
            unload_btn.click()
            wait_for_streamlit_idle(page, timeout_ms=5000)

            shot7 = OUTPUT_DIR / "m442_07_unload_models_from_ram.png"
            page.screenshot(path=str(shot7), full_page=False)
            print(f" Saved: {shot7.name}")

            browser.close()
            print("\nAll Milestone 4.4.2 Playwright verification screenshots captured successfully!")

    finally:
        server_process.kill()
        server_log.close()


if __name__ == "__main__":
    capture_milestone442_suite()
