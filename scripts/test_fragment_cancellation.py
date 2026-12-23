"""
Diagnostic Test: Verifying Streamlit Mid-Inference Cancellation via Worker Thread & st.fragment
"""

import sys
import time
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import requests
from playwright.sync_api import sync_playwright

CHROME_PATH = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
PORT = 8513
URL = f"http://localhost:{PORT}"


def create_mini_streamlit_app():
    mini_app_path = ROOT / "scripts" / "_mini_app_cancellation.py"
    with open(mini_app_path, "w", encoding="utf-8") as f:
        f.write('''import time
import threading
import streamlit as st
import numpy as np

st.set_page_config(page_title="Cancellation Diagnostic", layout="centered")
st.title("Cancellation Diagnostic")

if "job" not in st.session_state:
    st.session_state["job"] = None

def worker_fn(cancel_event, job_container):
    job_container["status"] = "running"
    total_tiles = 10
    for i in range(total_tiles):
        if cancel_event.is_set():
            job_container["status"] = "cancelled"
            job_container["error"] = f"Cancelled after tile {i} of {total_tiles}"
            return
        # Simulate CPU inference work
        time.sleep(0.6)
        job_container["progress"] = (i + 1) / total_tiles
        job_container["msg"] = f"Processed tile {i + 1} of {total_tiles}"
    job_container["status"] = "complete"
    job_container["result"] = "RESTORATION_DONE"

@st.fragment(run_every=0.3 if (st.session_state.get("job") and st.session_state["job"]["status"] == "running") else None)
def restoration_panel():
    job = st.session_state.get("job")
    
    col1, col2 = st.columns(2)
    with col1:
        if st.button("Start 10-Tile Restoration", type="primary", disabled=(job is not None and job["status"] == "running")):
            cancel_event = threading.Event()
            job_container = {
                "status": "starting",
                "progress": 0.0,
                "msg": "Initializing...",
                "result": None,
                "error": None,
                "cancel_event": cancel_event
            }
            st.session_state["job"] = job_container
            t = threading.Thread(target=worker_fn, args=(cancel_event, job_container), daemon=True)
            t.start()
            st.rerun()

    with col2:
        if st.button("🛑 Cancel Restoration", disabled=(job is None or job["status"] != "running")):
            if job and job["status"] == "running":
                job["cancel_event"].set()
                st.rerun()

    if job is not None:
        st.write(f"**Status:** `{job['status']}`")
        st.progress(job.get("progress", 0.0))
        st.write(job.get("msg", ""))
        
        if job["status"] == "cancelled":
            st.warning(f"🛑 {job.get('error')}")
        elif job["status"] == "complete":
            st.success("✨ Restoration complete!")

restoration_panel()
''')
    return mini_app_path


def run_diagnostic():
    mini_app_path = create_mini_streamlit_app()
    import subprocess
    server_process = subprocess.Popen(
        [
            str(ROOT / ".venv" / "Scripts" / "python.exe"),
            "-m", "streamlit", "run",
            str(mini_app_path),
            "--server.headless", "true",
            "--server.port", str(PORT),
            "--browser.gatherUsageStats", "false"
        ],
        cwd=str(ROOT)
    )

    # Wait for server
    start = time.time()
    ready = False
    while time.time() - start < 15:
        try:
            r = requests.get(URL, timeout=1.0)
            if r.status_code == 200:
                ready = True
                break
        except Exception:
            pass
        time.sleep(0.5)

    if not ready:
        server_process.kill()
        print("Server failed to start")
        sys.exit(1)

    print("Streamlit test server ready. Launching Playwright...")
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(executable_path=CHROME_PATH, headless=True)
            page = browser.new_page()
            page.goto(URL, wait_until="networkidle")

            # Click start
            print("[Step 1] Clicking Start 10-Tile Restoration...")
            page.locator("button:has-text('Start 10-Tile Restoration')").click()
            
            # Wait for tile 2 to start running
            print("[Step 2] Waiting for at least 1-2 tiles to complete...")
            page.wait_for_timeout(1500)
            
            # Click cancel mid-inference!
            print("[Step 3] Clicking Cancel Restoration mid-inference...")
            cancel_btn = page.locator("button:has-text('Cancel Restoration')")
            cancel_btn.click()
            
            # Wait a moment for fragment tick
            page.wait_for_timeout(800)
            
            # Verify status is cancelled!
            page_content = page.content()
            assert "Cancelled after tile" in page_content, f"Expected cancellation message not found! Page content: {page_content}"
            print(" [SUCCESS] Mid-inference cancellation verified in live Streamlit DOM!")
            
            # Capture screenshot
            out_img = ROOT / "data" / "outputs" / "mid_inference_cancellation_verified.png"
            page.screenshot(path=str(out_img))
            print(f" [SUCCESS] Verification screenshot saved to {out_img}")
            
            browser.close()
    finally:
        server_process.terminate()
        try:
            server_process.wait(timeout=5)
        except Exception:
            server_process.kill()


if __name__ == "__main__":
    run_diagnostic()
