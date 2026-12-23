"""
ArchiveRestore AI — Milestone 4.4.3 Final Comprehensive Workflow Verification
=============================================================================
Exhaustively tests:
1. Complete 5-stage sequence:
   Upload -> Defect Detect & Mask -> LaMa Inpainting -> CodeFormer Face -> Real-ESRGAN -> Colorization -> Export
2. Multiple stage combination permutation tests:
   - Combo A: Inpainting only
   - Combo B: Inpainting + Face Restoration
   - Combo C: Inpainting + Super-Resolution (2x / 4x)
   - Combo D: Inpainting + Colorization
   - Combo E: Inpainting + Face + Super-Res + Colorization (Full Pipeline)
   - Combo F: Direct Super-Res + Colorization (Skipping Inpainting & Face)
3. Large photograph handling & non-standard dimensions.
4. Consecutive execution, memory recovery via unload(), and PNG export bitwise parity.
"""

import os
import gc
import sys
import time
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from src.core.defect_detector import DefectDetector
from src.core.inpainter import LaMaInpainter
from src.core.face_restorer import CodeFormerRestorer
from src.core.upscaler import RealESRGANUpscaler
from src.core.colorization_engine import HistoricalColorizer, get_process_memory_mb

OUTPUT_DIR = ROOT / "data" / "outputs" / "final_verification"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def run_final_workflow_verification():
    print("=" * 80)
    print("ARCHIVERESTORE AI — MILESTONE 4.4.3 FINAL COMPREHENSIVE WORKFLOW TEST")
    print("=" * 80)

    # Weights paths
    lama_ckpt = ROOT / "weights" / "lama" / "big-lama.pt"
    cf_ckpt = ROOT / "weights" / "codeformer" / "codeformer.pth"
    cf_det_ckpt = ROOT / "weights" / "codeformer" / "detection_Resnet50_Final.pth"
    cf_parse_ckpt = ROOT / "weights" / "codeformer" / "parsing_parsenet.pth"
    esr_2x_ckpt = ROOT / "weights" / "realesrgan" / "RealESRGAN_x2plus.pth"
    col_sig_ckpt = ROOT / "weights" / "colorizer" / "siggraph17-df00044c.pth"

    # Load authentic vintage test photo
    sample_path = ROOT / "data" / "samples" / "real_world" / "vintage_family_scratched.png"
    if not sample_path.exists():
        sample_path = ROOT / "data" / "scratches" / "sample_01.png"
    orig_bgr = cv2.imread(str(sample_path), cv2.IMREAD_COLOR)
    assert orig_bgr is not None
    h_orig, w_orig = orig_bgr.shape[:2]
    orig_hash = hash(orig_bgr.tobytes())
    print(f"\n[Test Photo Loaded]: {sample_path.name} ({w_orig}x{h_orig})")

    # -------------------------------------------------------------------------
    # PART 1: Full 5-Stage End-to-End Pipeline Execution
    # -------------------------------------------------------------------------
    print("\n--- 1. Full 5-Stage Sequential Pipeline Execution ---")
    t0_pipeline = time.time()

    # Stage 1: Defect Detection
    print("  [Stage 1] Automated Defect Detection...")
    detector = DefectDetector(sensitivity=0.85, detect_light_scratches=True, detect_dark_cracks=True, detect_dust_spots=True)
    mask = detector(orig_bgr)
    assert mask.shape == (h_orig, w_orig)
    defect_pixels = int((mask > 0).sum())
    print(f"    Defect pixels detected: {defect_pixels:,} ({(defect_pixels/(h_orig*w_orig))*100:.2f}%)")

    # Stage 2: LaMa Inpainting
    print("  [Stage 2] LaMa Deep Inpainting...")
    inpainter = LaMaInpainter(weights_path=str(lama_ckpt), num_threads=8)
    restored_bgr = inpainter.process(orig_bgr, mask)
    assert restored_bgr.shape == orig_bgr.shape
    # Verify bitwise preservation outside mask
    unmasked = (mask == 0)
    assert np.array_equal(orig_bgr[unmasked], restored_bgr[unmasked]), "Unmasked pixels were modified during LaMa inpainting!"
    inpainter.unload()
    print("    LaMa inpainting verified (100% bitwise preservation outside mask).")

    # Stage 3: CodeFormer Facial Enhancement
    print("  [Stage 3] CodeFormer Face Prior Restoration...")
    face_restorer = CodeFormerRestorer(
        codeformer_weights=str(cf_ckpt),
        detection_weights=str(cf_det_ckpt),
        parsing_weights=str(cf_parse_ckpt),
        num_threads=8
    )
    detected_faces = face_restorer.detect_all_faces(restored_bgr)
    print(f"    Faces detected by RetinaFace: {len(detected_faces)}")
    if len(detected_faces) > 0:
        enhanced_faces = face_restorer.enhance_faces(restored_bgr, detected_faces, fidelity=0.80)
        decisions = {f["face_id"]: True for f in enhanced_faces}
        face_composite_bgr = face_restorer.composite_faces(restored_bgr, enhanced_faces, decisions)
    else:
        face_composite_bgr = restored_bgr.copy()
    assert face_composite_bgr.shape == restored_bgr.shape
    face_restorer.unload()
    print("    CodeFormer facial prior restoration complete.")

    # Stage 4: Real-ESRGAN Super-Resolution (2x)
    print("  [Stage 4] Real-ESRGAN Super-Resolution (2x, alpha=0.85)...")
    upscaler = RealESRGANUpscaler(scale=2, weights_path=str(esr_2x_ckpt), num_threads=8)
    upscaled_bgr = upscaler.upscale(face_composite_bgr, tile_size=384, tile_pad=32, alpha=0.85)
    assert upscaled_bgr.shape == (h_orig * 2, w_orig * 2, 3)
    upscaler.unload()
    print(f"    Real-ESRGAN 2x complete ({upscaled_bgr.shape[1]}x{upscaled_bgr.shape[0]}).")

    # Stage 5: Historical Colorization (SIGGRAPH17, beta=0.65)
    print("  [Stage 5] Historical Colorization (SIGGRAPH17, beta=0.65)...")
    colorizer = HistoricalColorizer(model_name="siggraph17", weights_path=str(col_sig_ckpt), num_threads=8)
    colorized_bgr, col_metrics = colorizer.colorize(upscaled_bgr, beta=0.65)
    assert colorized_bgr.shape == upscaled_bgr.shape
    colorizer.unload()
    gc.collect()

    t_total = time.time() - t0_pipeline
    print(f"  ✓ Full 5-stage sequential pipeline finished in {t_total:.2f} s.")
    print(f"    Luminance roundtrip MAE: {col_metrics['luminance_mae']:.4f} levels.")

    # Verify original immutability
    assert hash(orig_bgr.tobytes()) == orig_hash, "Original photograph was modified during the 5-stage run!"

    # Save end-to-end comparative artifact
    disp_w = 400
    scale_d = disp_w / float(w_orig)
    disp_h = int(np.round(h_orig * scale_d))

    p1 = cv2.resize(orig_bgr, (disp_w, disp_h))
    p2 = cv2.resize(restored_bgr, (disp_w, disp_h))
    p3 = cv2.resize(face_composite_bgr, (disp_w, disp_h))
    p4 = cv2.resize(upscaled_bgr, (disp_w, disp_h))
    p5 = cv2.resize(colorized_bgr, (disp_w, disp_h))

    cv2.putText(p1, "1. Original Damaged", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    cv2.putText(p2, "2. LaMa Inpainted", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(p3, "3. Face Enhanced", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.putText(p4, "4. 2x Super-Resolved", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
    cv2.putText(p5, "5. Historical Color", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)

    strip_5stage = np.hstack([p1, p2, p3, p4, p5])
    cv2.imwrite(str(OUTPUT_DIR / "final_01_5stage_pipeline_strip.png"), strip_5stage)
    cv2.imwrite(str(OUTPUT_DIR / "final_02_full_resolution_colorized.png"), colorized_bgr)
    print("  Saved 5-stage comparison strip to final_01_5stage_pipeline_strip.png")

    # -------------------------------------------------------------------------
    # PART 2: Stage Combination Permutation Matrix
    # -------------------------------------------------------------------------
    print("\n--- 2. Stage Combination Permutation Matrix ---")
    combos = [
        ("Combo A: Inpaint Only", True, False, False, False),
        ("Combo B: Inpaint + Face", True, True, False, False),
        ("Combo C: Inpaint + SuperRes", True, False, True, False),
        ("Combo D: Inpaint + Colorize", True, False, False, True),
        ("Combo E: Full Pipeline", True, True, True, True),
        ("Combo F: Direct SuperRes + Colorize", False, False, True, True),
    ]

    combo_results = {}

    for label, use_inp, use_face, use_res, use_col in combos:
        t0 = time.time()
        cur = orig_bgr.copy()

        if use_inp:
            inp = LaMaInpainter(weights_path=str(lama_ckpt))
            cur = inp.process(cur, mask)
            inp.unload()

        if use_face:
            fr = CodeFormerRestorer(str(cf_ckpt), str(cf_det_ckpt), str(cf_parse_ckpt))
            df = fr.detect_all_faces(cur)
            if len(df) > 0:
                ef = fr.enhance_faces(cur, df, fidelity=0.80)
                cur = fr.composite_faces(cur, ef, {f["face_id"]: True for f in ef})
            fr.unload()

        if use_res:
            up = RealESRGANUpscaler(scale=2, weights_path=str(esr_2x_ckpt))
            cur = up.upscale(cur, tile_size=384, alpha=0.85)
            up.unload()

        if use_col:
            cl = HistoricalColorizer(model_name="siggraph17", weights_path=str(col_sig_ckpt))
            cur, _ = cl.colorize(cur, beta=0.65)
            cl.unload()

        t_elapsed = time.time() - t0
        gc.collect()
        ram_now = get_process_memory_mb()
        print(f"  ✓ {label}: Output {cur.shape[1]}x{cur.shape[0]} in {t_elapsed:.2f} s | RAM: {ram_now:.1f} MB")
        combo_results[label] = {
            "output_w": cur.shape[1],
            "output_h": cur.shape[0],
            "elapsed_s": t_elapsed,
            "ram_mb": ram_now
        }

    # -------------------------------------------------------------------------
    # PART 3: Large Photograph Stability & Memory Recovery
    # -------------------------------------------------------------------------
    print("\n--- 3. Large Photograph Stability & Memory Recovery ---")
    large_test = cv2.resize(orig_bgr, (1024, 1024), interpolation=cv2.INTER_CUBIC)
    ram_init = get_process_memory_mb()
    print(f"  Testing on 1024x1024 photograph (RAM start: {ram_init:.1f} MB)...")

    # Run Real-ESRGAN tiled
    up_large = RealESRGANUpscaler(scale=2, weights_path=str(esr_2x_ckpt))
    out_large = up_large.upscale(large_test, tile_size=384, tile_pad=32, alpha=0.85)
    assert out_large.shape == (2048, 2048, 3)
    ram_peak = up_large.last_metrics.get("ram_after_mb", 0.0)
    up_large.unload()
    gc.collect()
    ram_recovered = get_process_memory_mb()
    print(f"  2x Tiled Output: {out_large.shape[1]}x{out_large.shape[0]} | Peak RAM: {ram_peak:.1f} MB | Post-Unload RAM: {ram_recovered:.1f} MB")
    assert ram_recovered < ram_peak, "Memory was not recovered after model unload!"

    # -------------------------------------------------------------------------
    # PART 4: PNG Export Lossless Fidelity
    # -------------------------------------------------------------------------
    print("\n--- 4. Full-Resolution PNG Export Bitwise Verification ---")
    png_path = OUTPUT_DIR / "final_export_lossless_test.png"
    success, buf = cv2.imencode(".png", colorized_bgr)
    assert success
    decoded = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    assert np.array_equal(colorized_bgr, decoded), "Exported PNG buffer was not 100% bitwise lossless!"
    with open(png_path, "wb") as f:
        f.write(buf.tobytes())
    print(f"  ✓ Exported PNG verified: {png_path.name} ({len(buf)/1024/1024:.2f} MB, exact bitwise match).")

    # Save summary metadata
    with open(OUTPUT_DIR / "final_verification_summary.json", "w") as f:
        json.dump({
            "combos": combo_results,
            "large_photo": {
                "input": "1024x1024",
                "output": "2048x2048",
                "peak_ram_mb": ram_peak,
                "recovered_ram_mb": ram_recovered
            }
        }, f, indent=2)

    print("\nMilestone 4.4.3 final comprehensive workflow verification complete!")


if __name__ == "__main__":
    run_final_workflow_verification()
