import time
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
