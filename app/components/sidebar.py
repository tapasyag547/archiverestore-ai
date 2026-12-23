"""
ArchiveRestore AI — Sidebar & Control Panel Component
=====================================================
Manages user image upload, sample selection, detection sensitivity parameters,
and brush configuration.
"""

import streamlit as st
from pathlib import Path
from typing import Tuple, Dict, Any, Optional


def render_sidebar(sample_dir: Path) -> Dict[str, Any]:
    """Renders the Streamlit sidebar controls and returns configuration state."""
    st.sidebar.title("ArchiveRestore AI")
    st.sidebar.markdown("**Film & Photo Archive Restorer**")
    st.sidebar.caption("Stage 1: Damage Detection & Interactive Mask Editor")
    st.sidebar.divider()

    # 1. Image Source Selection
    st.sidebar.subheader("1. Photographic Source")
    input_source = st.sidebar.radio(
        "Select Image Input Mode:",
        ["Upload Your Photograph", "Load Benchmark Sample"],
        help="Upload an authentic antique photograph or pick from verified 4K archival scans."
    )

    uploaded_file = None
    selected_sample_path = None

    if input_source == "Upload Your Photograph":
        uploaded_file = st.sidebar.file_uploader(
            "Upload Image (JPG, JPEG, PNG, TIFF):",
            type=["jpg", "jpeg", "png", "tif", "tiff"],
            help="High-resolution film scans and vintage photographs supported."
        )
    else:
        # Discover available sample files
        available_samples = {}
        # Real 4K film scans
        real_dir = sample_dir / "datasets" / "film_damage_restoration" / "damaged"
        if real_dir.exists():
            for f in sorted(real_dir.glob("*.jpg")):
                available_samples[f"Real 4K Film Scan: {f.stem}"] = f

        # Real-world vintage antique photos
        vintage_dir = sample_dir / "samples" / "real_world"
        if vintage_dir.exists():
            for f in sorted(list(vintage_dir.glob("*.png")) + list(vintage_dir.glob("*.jpg"))):
                available_samples[f"Real Vintage Photo: {f.stem}"] = f

        # Synthetic benchmark samples
        for ds_name in ["openphoto_restore", "film_damage_simulator"]:
            d_dir = sample_dir / "datasets" / ds_name / "damaged"
            if d_dir.exists():
                for f in sorted(d_dir.glob("*.png")):
                    available_samples[f"{ds_name}: {f.stem}"] = f

        if available_samples:
            sample_label = st.sidebar.selectbox("Choose Sample Image:", list(available_samples.keys()))
            selected_sample_path = available_samples[sample_label]
        else:
            st.sidebar.warning("No sample images discovered in data/datasets/.")

    st.sidebar.divider()

    # 2. Automated Detection Controls
    st.sidebar.subheader("2. Automated Detection")
    sensitivity = st.sidebar.slider(
        "Detection Sensitivity:",
        min_value=0.1,
        max_value=0.95,
        value=0.55,
        step=0.05,
        help="Higher sensitivity captures faint hairline cracks; lower sensitivity limits detection to deep tears."
    )

    detect_light = st.sidebar.checkbox("Detect Light Scratches (Top-Hat)", value=True)
    detect_dark = st.sidebar.checkbox("Detect Dark Cracks (Black-Hat)", value=True)
    detect_dust = st.sidebar.checkbox("Detect Dust & Chemical Spots", value=True)

    st.sidebar.divider()

    # 3. Interactive Mask Correction Tools
    st.sidebar.subheader("3. Manual Mask Correction")
    current_mode_state = st.session_state.get("canvas_tool_mode", "Add Defects")
    st.sidebar.caption(f"Active Mode: **{current_mode_state}** (Toggle above canvas)")

    brush_size = st.sidebar.slider(
        "Brush Radius (px):",
        min_value=2,
        max_value=50,
        value=12,
        step=2
    )

    # 4. Viewport Zoom & Pan for High-Resolution Imagery
    st.sidebar.subheader("4. Viewport Zoom & Pan")
    zoom_level = st.sidebar.select_slider(
        "Magnification Zoom:",
        options=[1.0, 1.5, 2.0, 3.0, 4.0],
        value=1.0,
        format_func=lambda z: f"{z:.1f}x (Fit Window)" if z == 1.0 else f"{z:.1f}x Zoom"
    )

    pan_x, pan_y = 0.5, 0.5
    if zoom_level > 1.0:
        pan_preset = st.sidebar.selectbox(
            "Viewport Region:",
            ["Center", "Top-Left", "Top-Right", "Bottom-Left", "Bottom-Right", "Custom Pan"]
        )
        preset_coords = {
            "Center": (0.5, 0.5),
            "Top-Left": (0.25, 0.25),
            "Top-Right": (0.75, 0.25),
            "Bottom-Left": (0.25, 0.75),
            "Bottom-Right": (0.75, 0.75),
        }
        if pan_preset in preset_coords:
            pan_x, pan_y = preset_coords[pan_preset]
        else:
            pan_x = st.sidebar.slider("Pan X (Horizontal):", 0.0, 1.0, 0.5, 0.05)
            pan_y = st.sidebar.slider("Pan Y (Vertical):", 0.0, 1.0, 0.5, 0.05)

    st.sidebar.divider()
    st.sidebar.caption("System: Intel Core i5-1340P (CPU) | 16 GB RAM")

    return {
        "input_source": input_source,
        "uploaded_file": uploaded_file,
        "selected_sample_path": selected_sample_path,
        "sensitivity": sensitivity,
        "detect_light": detect_light,
        "detect_dark": detect_dark,
        "detect_dust": detect_dust,
        "tool_mode": current_mode_state,
        "brush_size": brush_size,
        "zoom_level": zoom_level,
        "pan_x": pan_x,
        "pan_y": pan_y
    }
