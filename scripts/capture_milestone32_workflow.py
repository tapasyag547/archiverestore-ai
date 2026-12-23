"""
ArchiveRestore AI — Milestone 3.2 Inpainting UI Workflow Capture Suite
======================================================================
Captures high-resolution Playwright verification screenshots of the full
integrated restoration workflow:
1. UI ready for restoration (Section 4 with "Run LaMa Restoration" button)
2. Restoration completion status & telemetry banner
3. Side-by-side comparison (Original | Mask | Restored)
4. Full restored photograph view
5. Difference map (proving bitwise unmasked preservation)
6. Full-resolution PNG download buttons & export controls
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

OUTPUT_DIR = ROOT / "data" / "outputs" / "inspections" / "milestone32_restoration"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CHROME_PATH = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
PORT = 8511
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


def wait_for_streamlit_idle(page, timeout_ms: int = 30000):
    try:
        page.wait_for_selector("[data-testid='stStatusWidget']", state="hidden", timeout=timeout_ms)
    except Exception:
        pass
    page.wait_for_timeout(1500)


def capture_milestone32_suite():
    print("=" * 80)
    print("ARCHIVERESTORE AI — MILESTONE 3.2 INPAINTING WORKFLOW CAPTURE")
    print("=" * 80)

    server_log = open(ROOT / "data" / "outputs" / "m32_server.log", "w", encoding="utf-8")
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
        print("ERROR: Streamlit server failed to start.")
        server_process.kill()
        sys.exit(1)
    print(f" Streamlit active on {URL}")

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(
                executable_path=CHROME_PATH,
                headless=True,
                args=["--window-size=1440,1100", "--disable-gpu", "--no-sandbox"]
            )
            context = browser.new_context(viewport={"width": 1440, "height": 1100})
            page = context.new_page()

            page.goto(URL, wait_until="networkidle")
            page.wait_for_selector("[data-testid='stRadio']", timeout=20000)

            # Load real benchmark sample
            print("\n[Step 1] Loading benchmark sample...")
            page.locator("[data-testid='stRadio'] label").filter(has_text="Load Benchmark Sample").click()
            page.wait_for_selector("[data-testid='stSelectbox']", timeout=20000)
            wait_for_streamlit_idle(page, timeout_ms=25000)

            # 1. Capture UI with Section 4 ready for inpainting
            print("[Capture 1] Section 4 Ready for LaMa Inpainting...")
            page.evaluate("window.scrollTo(0, 700)")
            page.wait_for_timeout(1000)
            shot1 = OUTPUT_DIR / "m32_01_ready_for_restoration.png"
            page.screenshot(path=str(shot1), full_page=False)
            print(f" Saved: {shot1.name}")

            # 2. Click "Run LaMa Restoration" button
            print("\n[Step 2] Clicking 'Run LaMa Restoration'...")
            run_btn = page.locator("button:has-text('Run LaMa Restoration')").first
            run_btn.scroll_into_view_if_needed()
            run_btn.click()

            # Wait for restoration to complete (up to 180s for 4K tiled processing)
            print(" Waiting for 4K tiled inpainting to execute...")
            clear_btn = page.locator("button:has-text('Clear Restoration')").first
            clear_btn.wait_for(state="visible", timeout=180000)
            wait_for_streamlit_idle(page, timeout_ms=10000)
            print(" Inpainting finished successfully!")

            # 2. Capture Completed Status & Telemetry
            shot2 = OUTPUT_DIR / "m32_02_restoration_completed_telemetry.png"
            page.screenshot(path=str(shot2), full_page=False)
            print(f" Saved: {shot2.name}")

            # 3. Side-by-Side Comparison Tab
            print("\n[Capture 3] Side-by-Side Comparison Tab...")
            page.evaluate("window.scrollTo(0, 1100)")
            page.wait_for_timeout(1000)
            shot3 = OUTPUT_DIR / "m32_03_side_by_side_comparison.png"
            page.screenshot(path=str(shot3), full_page=False)
            print(f" Saved: {shot3.name}")

            # 4. Restored Photograph Tab
            print("\n[Capture 4] Restored Photograph Tab...")
            restored_tab = page.get_by_role("tab", name="Restored Photograph")
            if restored_tab.count() > 0:
                restored_tab.click()
                page.wait_for_timeout(1500)
                shot4 = OUTPUT_DIR / "m32_04_restored_photograph_view.png"
                page.screenshot(path=str(shot4), full_page=False)
                print(f" Saved: {shot4.name}")

            # 5. Difference Map Tab
            print("\n[Capture 5] Difference Map (Delta) Tab...")
            diff_tab = page.get_by_role("tab", name="Difference Map (Delta)")
            if diff_tab.count() > 0:
                diff_tab.click()
                page.wait_for_timeout(1500)
                shot5 = OUTPUT_DIR / "m32_05_difference_map_delta.png"
                page.screenshot(path=str(shot5), full_page=False)
                print(f" Saved: {shot5.name}")

            # 6. Full-Resolution Downloads & Artifact Export
            print("\n[Capture 6] Full-Resolution Downloads Section...")
            page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
            page.wait_for_timeout(1500)
            shot6 = OUTPUT_DIR / "m32_06_downloads_and_export.png"
            page.screenshot(path=str(shot6), full_page=False)
            print(f" Saved: {shot6.name}")

            browser.close()
            print("\nAll Milestone 3.2 screenshots captured successfully!")

    finally:
        server_process.kill()
        server_log.close()


if __name__ == "__main__":
    capture_milestone32_suite()
