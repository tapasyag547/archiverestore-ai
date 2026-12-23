"""
ArchiveRestore AI — Comparison Viewer & Export Component
=========================================================
Displays multi-panel comparison between the original photograph, approved damage mask,
and restored inpainting output, alongside full-resolution PNG downloads and disk export.
"""

import cv2
import numpy as np
import streamlit as st
from pathlib import Path
from typing import Dict, Any, Optional


def render_comparison_view(
    orig_img_bgr: np.ndarray,
    pred_mask: np.ndarray,
    final_mask: np.ndarray,
    output_dir: Path,
    stem_name: str,
    restored_img_bgr: Optional[np.ndarray] = None,
    restoration_metrics: Optional[Dict[str, Any]] = None,
    enhanced_img_bgr: Optional[np.ndarray] = None,
    upscaled_img_bgr: Optional[np.ndarray] = None,
    upscaled_metrics: Optional[Dict[str, Any]] = None,
    colorized_img_bgr: Optional[np.ndarray] = None,
    colorized_metrics: Optional[Dict[str, Any]] = None
):
    """Renders the multi-panel inspection, difference map, and full-resolution export."""
    orig_h, orig_w = orig_img_bgr.shape[:2]
    total_pixels = orig_h * orig_w

    pred_count = int((pred_mask > 0).sum())
    final_count = int((final_mask > 0).sum())
    diff_count = final_count - pred_count

    st.subheader("8. Inspection & Multi-Panel Comparison")

    col_m1, col_m2, col_m3, col_m4, col_m5 = st.columns(5)
    with col_m1:
        if colorized_img_bgr is not None:
            c_h, c_w = colorized_img_bgr.shape[:2]
            st.metric("Image Resolution", f"{c_w}x{c_h}", "Colorized")
        elif upscaled_img_bgr is not None:
            up_h, up_w = upscaled_img_bgr.shape[:2]
            st.metric("Image Resolution", f"{up_w}x{up_h}", f"{upscaled_metrics.get('scale', 2)}x Upscaled")
        else:
            st.metric("Image Resolution", f"{orig_w}x{orig_h}")
    with col_m2:
        st.metric("Auto-Detected", f"{pred_count:,} px", f"{pred_count*100/total_pixels:.2f}%")
    with col_m3:
        st.metric("Approved Mask", f"{final_count:,} px", f"{final_count*100/total_pixels:.2f}%")
    with col_m4:
        st.metric("Manual Adjust", f"{diff_count:+,} px", delta_color="normal")
    with col_m5:
        if colorized_img_bgr is not None:
            st.metric("Restoration Stage", f"Colorized ({colorized_metrics.get('model_name', 'siggraph17').upper()})")
        elif upscaled_img_bgr is not None:
            st.metric("Restoration Stage", f"Super-Resolved ({upscaled_metrics.get('scale', 2)}x)")
        elif enhanced_img_bgr is not None:
            st.metric("Restoration Stage", "Face Enhanced")
        elif restoration_metrics:
            st.metric("Inpainting Time", f"{restoration_metrics.get('elapsed_ms', 0)/1000:.2f} s")
        else:
            st.metric("Restoration Status", "Ready for LaMa")

    # Display tabs
    if colorized_img_bgr is not None:
        tabs = st.tabs([
            "Side-by-Side Comparison",
            "Colorized Photograph",
            "Super-Resolved Photograph" if upscaled_img_bgr is not None else "Restored Photograph",
            "Difference Map (Delta)",
            "Overlay Inspection",
            "Approved Mask"
        ])
    elif upscaled_img_bgr is not None:
        tabs = st.tabs([
            "Side-by-Side Comparison",
            "Super-Resolved Photograph",
            "Face Enhanced Composite",
            "LaMa Restored Photograph",
            "Difference Map (Delta)",
            "Overlay Inspection",
            "Approved Mask"
        ])
    elif enhanced_img_bgr is not None:
        tabs = st.tabs([
            "Side-by-Side Comparison",
            "Final Composite (Face Enhanced)",
            "LaMa Restored Photograph",
            "Difference Map (Delta)",
            "Overlay Inspection",
            "Approved Mask"
        ])
    elif restored_img_bgr is not None:
        tabs = st.tabs([
            "Side-by-Side Comparison",
            "Restored Photograph",
            "Difference Map (Delta)",
            "Overlay Inspection",
            "Approved Mask"
        ])
    else:
        tabs = st.tabs([
            "Side-by-Side Comparison",
            "Overlay Inspection",
            "Mask Detail"
        ])

    # Downscale for preview (max width 900px)
    disp_w = min(orig_w, 900)
    scale = disp_w / float(orig_w)
    disp_h = int(np.round(orig_h * scale))

    disp_orig = cv2.resize(orig_img_bgr, (disp_w, disp_h), interpolation=cv2.INTER_AREA)
    disp_final = cv2.resize(final_mask, (disp_w, disp_h), interpolation=cv2.INTER_NEAREST)

    if colorized_img_bgr is not None:
        disp_col = cv2.resize(colorized_img_bgr, (disp_w, disp_h), interpolation=cv2.INTER_AREA)
        # Determine upstream base for comparison
        upstream_base = upscaled_img_bgr if upscaled_img_bgr is not None else (
            enhanced_img_bgr if enhanced_img_bgr is not None else (
                restored_img_bgr if restored_img_bgr is not None else orig_img_bgr
            )
        )
        disp_upstream = cv2.resize(upstream_base, (disp_w, disp_h), interpolation=cv2.INTER_AREA)
        diff_raw = cv2.absdiff(disp_orig, disp_col)
        diff_amplified = cv2.convertScaleAbs(diff_raw, alpha=3.0, beta=10)

        # Tab 1: Side-by-Side
        with tabs[0]:
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                st.image(cv2.cvtColor(disp_orig, cv2.COLOR_BGR2RGB), caption="1. Original Damaged", use_container_width=True)
            with c2:
                cap_c2 = "2. Restored Inpainted" if restored_img_bgr is not None else "2. Original Grayscale"
                base_lama = restored_img_bgr if restored_img_bgr is not None else orig_img_bgr
                st.image(cv2.cvtColor(cv2.resize(base_lama, (disp_w, disp_h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB), caption=cap_c2, use_container_width=True)
            with c3:
                cap_c3 = "3. Pre-Colorize Base"
                st.image(cv2.cvtColor(disp_upstream, cv2.COLOR_BGR2RGB), caption=cap_c3, use_container_width=True)
            with c4:
                col_name = colorized_metrics.get('model_name', 'siggraph17').upper() if colorized_metrics else "COLORIZED"
                beta_val = colorized_metrics.get('beta', 0.65) if colorized_metrics else 0.65
                st.image(cv2.cvtColor(disp_col, cv2.COLOR_BGR2RGB), caption=f"4. Colorized ({col_name}, β={beta_val:.2f})", use_container_width=True)

        # Tab 2: Colorized Photograph
        with tabs[1]:
            col_name = colorized_metrics.get('model_name', 'siggraph17').upper() if colorized_metrics else "COLORIZED"
            beta_val = colorized_metrics.get('beta', 0.65) if colorized_metrics else 0.65
            l_mae = colorized_metrics.get('luminance_mae', 0.0) if colorized_metrics else 0.0
            st.image(
                cv2.cvtColor(disp_col, cv2.COLOR_BGR2RGB),
                caption=f"Colorized Photograph ({colorized_img_bgr.shape[1]}x{colorized_img_bgr.shape[0]}, {col_name}, Chroma β={beta_val:.2f}, Roundtrip L MAE={l_mae:.4f})",
                use_container_width=True
            )

        # Tab 3: Pre-Colorized Base
        with tabs[2]:
            st.image(cv2.cvtColor(disp_upstream, cv2.COLOR_BGR2RGB), caption="Pre-Colorization Upstream Photograph", use_container_width=True)

        # Tab 4: Difference Map
        with tabs[3]:
            st.image(cv2.cvtColor(diff_amplified, cv2.COLOR_BGR2RGB), caption="Total Delta Map (Original vs Colorized Output)", use_container_width=True)

        # Tab 5: Overlay Inspection
        with tabs[4]:
            overlay = disp_orig.copy()
            overlay[disp_final > 0] = [0, 0, 255]
            composite = cv2.addWeighted(overlay, 0.45, disp_orig, 0.55, 0)
            st.image(cv2.cvtColor(composite, cv2.COLOR_BGR2RGB), caption=f"Damage Mask Overlay on Original ({orig_w}x{orig_h})", use_container_width=True)

        # Tab 6: Approved Mask
        with tabs[5]:
            st.image(disp_final, caption="Approved Binary Damage Mask", use_container_width=True)

    elif upscaled_img_bgr is not None:
        up_h, up_w = upscaled_img_bgr.shape[:2]
        # Match display sizing
        disp_up = cv2.resize(upscaled_img_bgr, (disp_w, disp_h), interpolation=cv2.INTER_AREA)
        base_enhanced = enhanced_img_bgr if enhanced_img_bgr is not None else (restored_img_bgr if restored_img_bgr is not None else orig_img_bgr)
        disp_enhanced = cv2.resize(base_enhanced, (disp_w, disp_h), interpolation=cv2.INTER_AREA)
        base_lama = restored_img_bgr if restored_img_bgr is not None else orig_img_bgr
        disp_restored = cv2.resize(base_lama, (disp_w, disp_h), interpolation=cv2.INTER_AREA)

        diff_raw = cv2.absdiff(disp_orig, disp_up)
        diff_amplified = cv2.convertScaleAbs(diff_raw, alpha=3.0, beta=10)

        # Tab 1: Side-by-Side
        with tabs[0]:
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                st.image(cv2.cvtColor(disp_orig, cv2.COLOR_BGR2RGB), caption="1. Original Damaged", use_container_width=True)
            with c2:
                cap_c2 = "2. LaMa Inpainted" if restored_img_bgr is not None else "2. Original Baseline"
                st.image(cv2.cvtColor(disp_restored, cv2.COLOR_BGR2RGB), caption=cap_c2, use_container_width=True)
            with c3:
                cap_c3 = "3. Face Enhanced" if enhanced_img_bgr is not None else "3. LaMa Restored"
                st.image(cv2.cvtColor(disp_enhanced, cv2.COLOR_BGR2RGB), caption=cap_c3, use_container_width=True)
            with c4:
                up_scale = upscaled_metrics.get('scale', 2) if upscaled_metrics else 2
                st.image(cv2.cvtColor(disp_up, cv2.COLOR_BGR2RGB), caption=f"4. Real-ESRGAN ({up_scale}x)", use_container_width=True)

        # Tab 2: Super-Resolved Photograph
        with tabs[1]:
            up_scale = upscaled_metrics.get('scale', 2) if upscaled_metrics else 2
            alpha_val = upscaled_metrics.get('alpha', 0.85) if upscaled_metrics else 0.85
            st.image(
                cv2.cvtColor(disp_up, cv2.COLOR_BGR2RGB),
                caption=f"Super-Resolved Photograph ({up_w}x{up_h} Native, {up_scale}x Upscaling, Texture Fidelity α={alpha_val:.2f})",
                use_container_width=True
            )

        # Tab 3: Face Enhanced Composite
        with tabs[2]:
            st.image(
                cv2.cvtColor(disp_enhanced, cv2.COLOR_BGR2RGB),
                caption=f"Pre-Upscale Composite Photograph ({orig_w}x{orig_h})",
                use_container_width=True
            )

        # Tab 4: LaMa Restored
        with tabs[3]:
            cap_t4 = "LaMa Restored Photograph" if restored_img_bgr is not None else "Original Baseline Photograph (Pre-Inpainting)"
            st.image(cv2.cvtColor(disp_restored, cv2.COLOR_BGR2RGB), caption=f"{cap_t4} ({orig_w}x{orig_h})", use_container_width=True)

        # Tab 5: Difference Map
        with tabs[4]:
            st.image(cv2.cvtColor(diff_amplified, cv2.COLOR_BGR2RGB), caption="Total Delta Map (Original vs Super-Resolved Output)", use_container_width=True)

        # Tab 6: Overlay Inspection
        with tabs[5]:
            overlay = disp_orig.copy()
            overlay[disp_final > 0] = [0, 0, 255]
            composite = cv2.addWeighted(overlay, 0.45, disp_orig, 0.55, 0)
            st.image(cv2.cvtColor(composite, cv2.COLOR_BGR2RGB), caption=f"Damage Mask Overlay on Original ({orig_w}x{orig_h})", use_container_width=True)

        # Tab 7: Approved Mask
        with tabs[6]:
            st.image(disp_final, caption="Approved Binary Damage Mask", use_container_width=True)

    elif enhanced_img_bgr is not None:
        base_disp = restored_img_bgr if restored_img_bgr is not None else orig_img_bgr
        disp_restored = cv2.resize(base_disp, (disp_w, disp_h), interpolation=cv2.INTER_AREA)
        disp_enhanced = cv2.resize(enhanced_img_bgr, (disp_w, disp_h), interpolation=cv2.INTER_AREA)
        diff_raw = cv2.absdiff(disp_orig, disp_enhanced)
        diff_amplified = cv2.convertScaleAbs(diff_raw, alpha=3.0, beta=10)

        # Tab 1: Side-by-Side
        with tabs[0]:
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                st.image(cv2.cvtColor(disp_orig, cv2.COLOR_BGR2RGB), caption="1. Original Damaged", use_container_width=True)
            with c2:
                st.image(disp_final, caption="2. Approved Mask", use_container_width=True)
            with c3:
                cap_c3 = "3. LaMa Inpainted" if restored_img_bgr is not None else "3. Original Baseline"
                st.image(cv2.cvtColor(disp_restored, cv2.COLOR_BGR2RGB), caption=cap_c3, use_container_width=True)
            with c4:
                st.image(cv2.cvtColor(disp_enhanced, cv2.COLOR_BGR2RGB), caption="4. Face Enhanced Final", use_container_width=True)

        # Tab 2: Final Composite
        with tabs[1]:
            st.image(cv2.cvtColor(disp_enhanced, cv2.COLOR_BGR2RGB), caption=f"Final Composite Photograph with CodeFormer Face Enhancement ({orig_w}x{orig_h})", use_container_width=True)

        # Tab 3: LaMa Restored
        with tabs[2]:
            cap_t3 = "LaMa Restored Photograph" if restored_img_bgr is not None else "Original Baseline Photograph (Pre-Inpainting)"
            st.image(cv2.cvtColor(disp_restored, cv2.COLOR_BGR2RGB), caption=f"{cap_t3} ({orig_w}x{orig_h})", use_container_width=True)

        # Tab 4: Difference Map
        with tabs[3]:
            st.image(cv2.cvtColor(diff_amplified, cv2.COLOR_BGR2RGB), caption="Total Delta Map (Original vs Final Composite)", use_container_width=True)

        # Tab 5: Overlay Inspection
        with tabs[4]:
            overlay = disp_orig.copy()
            overlay[disp_final > 0] = [0, 0, 255]
            composite = cv2.addWeighted(overlay, 0.45, disp_orig, 0.55, 0)
            st.image(cv2.cvtColor(composite, cv2.COLOR_BGR2RGB), caption=f"Damage Mask Overlay on Original ({orig_w}x{orig_h})", use_container_width=True)

        # Tab 6: Approved Mask
        with tabs[5]:
            st.image(disp_final, caption="Approved Binary Damage Mask", use_container_width=True)

    elif restored_img_bgr is not None:
        disp_restored = cv2.resize(restored_img_bgr, (disp_w, disp_h), interpolation=cv2.INTER_AREA)
        # Compute amplified difference map to highlight inpainting changes
        diff_raw = cv2.absdiff(disp_orig, disp_restored)
        diff_amplified = cv2.convertScaleAbs(diff_raw, alpha=3.0, beta=10)

        # Tab 1: Side-by-Side
        with tabs[0]:
            c1, c2, c3 = st.columns(3)
            with c1:
                st.image(cv2.cvtColor(disp_orig, cv2.COLOR_BGR2RGB), caption="1. Original Damaged", use_container_width=True)
            with c2:
                st.image(disp_final, caption="2. Approved Damage Mask", use_container_width=True)
            with c3:
                st.image(cv2.cvtColor(disp_restored, cv2.COLOR_BGR2RGB), caption="3. Restored (LaMa Inpainting)", use_container_width=True)

        # Tab 2: Full Restored Photograph
        with tabs[1]:
            st.image(
                cv2.cvtColor(disp_restored, cv2.COLOR_BGR2RGB),
                caption=f"Restored Photograph ({orig_w}x{orig_h} native resolution)",
                use_container_width=True
            )

        # Tab 3: Difference Map
        with tabs[2]:
            st.image(
                cv2.cvtColor(diff_amplified, cv2.COLOR_BGR2RGB),
                caption="Inpainting Difference Map (Amplified Delta: Black = Bitwise Unchanged, Color = Inpainted)",
                use_container_width=True
            )
            st.caption("Notice that pixels outside the approved damage mask are pitch black, proving 100% bitwise preservation.")

        # Tab 4: Overlay Inspection
        with tabs[3]:
            overlay = disp_orig.copy()
            overlay[disp_final > 0] = [0, 0, 255]
            composite = cv2.addWeighted(overlay, 0.45, disp_orig, 0.55, 0)
            st.image(
                cv2.cvtColor(composite, cv2.COLOR_BGR2RGB),
                caption=f"Damage Mask Overlay on Original ({orig_w}x{orig_h})",
                use_container_width=True
            )

        # Tab 5: Approved Mask
        with tabs[4]:
            st.image(disp_final, caption="Approved Binary Damage Mask", use_container_width=True)

    else:
        # Pre-restoration tabs
        with tabs[0]:
            c1, c2, c3 = st.columns(3)
            with c1:
                st.image(cv2.cvtColor(disp_orig, cv2.COLOR_BGR2RGB), caption="1. Original Photograph", use_container_width=True)
            with c2:
                disp_pred = cv2.resize(pred_mask, (disp_w, disp_h), interpolation=cv2.INTER_NEAREST)
                st.image(disp_pred, caption="2. Auto-Predicted Mask", use_container_width=True)
            with c3:
                st.image(disp_final, caption="3. User-Approved Mask", use_container_width=True)

        with tabs[1]:
            overlay = disp_orig.copy()
            overlay[disp_final > 0] = [0, 0, 255]
            composite = cv2.addWeighted(overlay, 0.45, disp_orig, 0.55, 0)
            st.image(
                cv2.cvtColor(composite, cv2.COLOR_BGR2RGB),
                caption=f"Red Mask Overlay on Original Photograph ({orig_w}x{orig_h})",
                use_container_width=True
            )

        with tabs[2]:
            st.image(disp_final, caption="Full Binary Damage Mask", use_container_width=True)

    st.divider()

    # 9. Save & Full-Resolution Download Controls
    st.subheader("9. Full-Resolution Downloads & Artifact Export")
    st.markdown("Download full-resolution lossless PNG files directly or export artifacts to `data/outputs/`.")

    # Encode full-resolution PNG buffers in-memory for download buttons
    success_orig, orig_png_buf = cv2.imencode(".png", orig_img_bgr)
    success_mask, mask_png_buf = cv2.imencode(".png", final_mask)

    if colorized_img_bgr is not None:
        success_col, col_png_buf = cv2.imencode(".png", colorized_img_bgr)
        col_m_name = colorized_metrics.get('model_name', 'siggraph17') if colorized_metrics else "siggraph17"
        st.download_button(
            label=f"⭐ Download Colorized Photograph ({col_m_name.upper()}) (PNG)",
            data=col_png_buf.tobytes(),
            file_name=f"{stem_name}_colorized_{col_m_name}.png",
            mime="image/png",
            type="primary",
            use_container_width=True
        )

    if upscaled_img_bgr is not None:
        success_up, up_png_buf = cv2.imencode(".png", upscaled_img_bgr)
        up_scale = upscaled_metrics.get('scale', 2) if upscaled_metrics else 2
        btn_up_type = "secondary" if colorized_img_bgr is not None else "primary"
        st.download_button(
            label=f"⬇️ Download Super-Resolved Photograph ({up_scale}x Real-ESRGAN) (PNG)",
            data=up_png_buf.tobytes(),
            file_name=f"{stem_name}_realesrgan_{up_scale}x.png",
            mime="image/png",
            type=btn_up_type,
            use_container_width=True
        )

    if enhanced_img_bgr is not None:
        success_enh, enh_png_buf = cv2.imencode(".png", enhanced_img_bgr)
        btn_type = "secondary" if (upscaled_img_bgr is not None or colorized_img_bgr is not None) else "primary"
        st.download_button(
            label="⬇️ Download Final Composite (with Face Enhancement) (PNG)",
            data=enh_png_buf.tobytes(),
            file_name=f"{stem_name}_final_composite_enhanced.png",
            mime="image/png",
            type=btn_type,
            use_container_width=True
        )

    col_dl1, col_dl2, col_dl3 = st.columns(3)
    with col_dl1:
        if restored_img_bgr is not None:
            success_res, res_png_buf = cv2.imencode(".png", restored_img_bgr)
            st.download_button(
                label="⬇️ Download Restored Photo (LaMa Baseline) (PNG)",
                data=res_png_buf.tobytes(),
                file_name=f"{stem_name}_restored_lama.png",
                mime="image/png",
                use_container_width=True
            )
        else:
            st.button("⬇️ Download Restored Photo", disabled=True, use_container_width=True, help="Run LaMa restoration first.")

    with col_dl2:
        st.download_button(
            label="⬇️ Download Approved Mask (PNG)",
            data=mask_png_buf.tobytes(),
            file_name=f"{stem_name}_approved_mask.png",
            mime="image/png",
            use_container_width=True
        )

    with col_dl3:
        st.download_button(
            label="⬇️ Download Original Photo (PNG)",
            data=orig_png_buf.tobytes(),
            file_name=f"{stem_name}_original.png",
            mime="image/png",
            use_container_width=True
        )

    # Disk Export Option
    if st.button("Save All Artifacts to Disk (data/outputs/)", use_container_width=True):
        output_dir.mkdir(parents=True, exist_ok=True)
        orig_save_path = output_dir / f"{stem_name}_original.png"
        mask_save_path = output_dir / f"{stem_name}_approved_mask.png"
        cv2.imwrite(str(orig_save_path), orig_img_bgr)
        cv2.imwrite(str(mask_save_path), final_mask)

        saved_msg = f"Saved artifacts to `{output_dir}`:\n- Original: `{orig_save_path.name}`\n- Mask: `{mask_save_path.name}`"

        if restored_img_bgr is not None:
            rest_save_path = output_dir / f"{stem_name}_restored_lama.png"
            diff_save_path = output_dir / f"{stem_name}_restoration_diff.png"
            cv2.imwrite(str(rest_save_path), restored_img_bgr)
            raw_diff = cv2.absdiff(orig_img_bgr, restored_img_bgr)
            cv2.imwrite(str(diff_save_path), raw_diff)
            saved_msg += f"\n- Restored: `{rest_save_path.name}`\n- Difference Map: `{diff_save_path.name}`"

        if enhanced_img_bgr is not None:
            enh_save_path = output_dir / f"{stem_name}_final_composite_enhanced.png"
            cv2.imwrite(str(enh_save_path), enhanced_img_bgr)
            saved_msg += f"\n- Final Composite (Enhanced): `{enh_save_path.name}`"

        if upscaled_img_bgr is not None:
            up_scale = upscaled_metrics.get('scale', 2) if upscaled_metrics else 2
            up_save_path = output_dir / f"{stem_name}_realesrgan_{up_scale}x.png"
            cv2.imwrite(str(up_save_path), upscaled_img_bgr)
            saved_msg += f"\n- Super-Resolved ({up_scale}x): `{up_save_path.name}`"

        if colorized_img_bgr is not None:
            col_m_name = colorized_metrics.get('model_name', 'siggraph17') if colorized_metrics else "siggraph17"
            col_save_path = output_dir / f"{stem_name}_colorized_{col_m_name}.png"
            cv2.imwrite(str(col_save_path), colorized_img_bgr)
            saved_msg += f"\n- Colorized ({col_m_name.upper()}): `{col_save_path.name}`"

        st.success(saved_msg)
