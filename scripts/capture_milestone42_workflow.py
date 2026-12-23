"""
ArchiveRestore AI — Milestone 4.2 CodeFormer Workflow Playwright Suite
======================================================================
Captures high-resolution browser verification screenshots of the full
integrated facial detail enhancement stage in the live Streamlit application:
1. Section 5 ready with mandatory AI-generated detail disclosure & default w=0.80 slider.
2. Facial detection & enhancement completion with granular face cards (Original, Enhanced, Delta Heatmap).
3. Per-face rejection control strictly restoring baseline LaMa pixels.
4. Per-face acceptance control blending enhancement onto full photograph canvas.
5. Multi-panel comparison tabs including Final Composite and Side-by-Side views.
6. Full-resolution export buttons including Final Composite PNG.
7. Unload face models from RAM action confirming memory release.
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

OUTPUT_DIR = ROOT / "data" / "outputs" / "inspections" / "milestone42_codeformer"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CHROME_PATH = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
PORT = 8522
URL = f"http://localhost:{PORT}"


def wait_for_server(url: str, timeout_sec: int = 30) -> bool:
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


def capture_milestone42_suite():
    print("=" * 80)
    print("ARCHIVERESTORE AI — MILESTONE 4.2 CODEFORMER WORKFLOW CAPTURE")
    print("=" * 80)

    server_log = open(ROOT / "data" / "outputs" / "m42_server.log", "w", encoding="utf-8")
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

    if not wait_for_server(URL, timeout_sec=35):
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
            page.wait_for_selector("[data-testid='stRadio']", timeout=20000)

            # Step 1: Select benchmark vintage photo with faces
            print("\n[Step 1] Loading vintage benchmark sample with face...")
            page.locator("[data-testid='stRadio'] label").filter(has_text="Load Benchmark Sample").click()
            page.wait_for_selector("[data-testid='stSelectbox']", timeout=20000)
            wait_for_streamlit_idle(page, timeout_ms=10000)

            # Choose "Real Vintage Photo: vintage_family_scratched"
            selectbox = page.locator("[data-testid='stSelectbox']").first
            selectbox.click()
            page.wait_for_timeout(500)
            page.keyboard.type("vintage_family")
            page.wait_for_timeout(500)
            page.keyboard.press("Enter")
            wait_for_streamlit_idle(page, timeout_ms=15000)
            print(" Loaded vintage_family_scratched sample.")

            # Step 2: Scroll to Section 5
            print("\n[Capture 1] Section 5 Ready with AI Disclosure & Default w=0.80...")
            page.locator("h3:has-text('5. Optional Facial Detail Enhancement')").scroll_into_view_if_needed()
            page.wait_for_timeout(1000)
            shot1 = OUTPUT_DIR / "m42_01_section5_ready_with_disclosure.png"
            page.screenshot(path=str(shot1), full_page=False)
            print(f" Saved: {shot1.name}")

            # Step 3: Click "Detect & Enhance Faces"
            print("\n[Step 3] Clicking 'Detect & Enhance Faces' (default w=0.80)...")
            detect_btn = page.locator("button:has-text('Detect & Enhance Faces')").first
            detect_btn.scroll_into_view_if_needed()
            detect_btn.click()

            # Wait for CodeFormer enhancement execution
            print(" Waiting for RetinaFace + CodeFormer + ParseNet inference...")
            clear_btn = page.locator("button:has-text('Clear Face Enhancement')").first
            clear_btn.wait_for(state="visible", timeout=60000)
            wait_for_streamlit_idle(page, timeout_ms=10000)
            print(" Face enhancement finished!")

            # Capture 2: Face Cards with Input, Enhanced, Heatmap, and Decision Controls
            print("\n[Capture 2] Face Detection & Enhancement Cards...")
            page.locator("h3:has-text('5. Optional Facial Detail Enhancement')").scroll_into_view_if_needed()
            page.wait_for_timeout(1000)
            shot2 = OUTPUT_DIR / "m42_02_face_enhanced_cards_inspection.png"
            page.screenshot(path=str(shot2), full_page=False)
            print(f" Saved: {shot2.name}")

            # Step 4: Click Reject on Face #1 to verify non-destructive baseline restoration
            print("\n[Step 4] Clicking 'Reject' on Face #1...")
            rej_btn = page.locator("button:has-text('Reject')").first
            rej_btn.scroll_into_view_if_needed()
            rej_btn.click()
            wait_for_streamlit_idle(page, timeout_ms=10000)

            # Capture 3: Rejected Face status badge & baseline restored
            print("\n[Capture 3] Per-Face Rejection Parity...")
            page.locator("h3:has-text('5. Optional Facial Detail Enhancement')").scroll_into_view_if_needed()
            page.wait_for_timeout(1000)
            shot3 = OUTPUT_DIR / "m42_03_per_face_rejection_parity.png"
            page.screenshot(path=str(shot3), full_page=False)
            print(f" Saved: {shot3.name}")

            # Step 5: Click Accept to reinstate enhancement
            print("\n[Step 5] Clicking 'Accept' to reinstate face enhancement...")
            acc_btn = page.locator("button:has-text('Accept')").first
            acc_btn.scroll_into_view_if_needed()
            acc_btn.click()
            wait_for_streamlit_idle(page, timeout_ms=10000)

            # Capture 4: Reinstated Face status
            shot4 = OUTPUT_DIR / "m42_04_accept_reinstated_final_composite.png"
            page.screenshot(path=str(shot4), full_page=False)
            print(f" Saved: {shot4.name}")

            # Step 6: Scroll to Section 6 and inspect Multi-Panel tabs
            print("\n[Capture 5] Section 6 Multi-Panel Comparison Tabs...")
            page.locator("h3:has-text('6. Inspection & Multi-Panel Comparison')").scroll_into_view_if_needed()
            page.wait_for_timeout(1000)
            shot5 = OUTPUT_DIR / "m42_05_multi_panel_tabs_final_composite.png"
            page.screenshot(path=str(shot5), full_page=False)
            print(f" Saved: {shot5.name}")

            # Step 7: Scroll to Downloads section
            print("\n[Capture 6] Full-Resolution Downloads & Export...")
            page.locator("h3:has-text('7. Full-Resolution Downloads & Artifact Export')").scroll_into_view_if_needed()
            page.wait_for_timeout(1000)
            shot6 = OUTPUT_DIR / "m42_06_downloads_and_artifacts.png"
            page.screenshot(path=str(shot6), full_page=False)
            print(f" Saved: {shot6.name}")

            # Step 8: Click "Unload Face Models from RAM"
            print("\n[Step 7] Clicking 'Unload Face Models from RAM'...")
            page.locator("h3:has-text('5. Optional Facial Detail Enhancement')").scroll_into_view_if_needed()
            unload_btn = page.locator("button:has-text('Unload Face Models from RAM')").first
            unload_btn.click()
            wait_for_streamlit_idle(page, timeout_ms=10000)

            shot7 = OUTPUT_DIR / "m42_07_unload_models_from_ram.png"
            page.screenshot(path=str(shot7), full_page=False)
            print(f" Saved: {shot7.name}")

            browser.close()
            print("\nAll Milestone 4.2 Playwright verification screenshots captured successfully!")

    finally:
        server_process.kill()
        server_log.close()


if __name__ == "__main__":
    capture_milestone42_suite()
