#!/usr/bin/env python
"""
ArchiveRestore AI — Real Film Defect Evaluation Script
======================================================
Evaluates the automated DefectDetector on authentic 4K historical film scans
from the Film Damage Restoration Dataset against approximate derived masks.

Calculates:
- Precision, Recall, F1-Score
- False Positive Rate (FPR)
- Memory consumption and CPU latency on 4K imagery
- Produces 4-panel visual comparison grids for human inspection
"""

import os
import sys
import cv2
import numpy as np
from pathlib import Path

# Add project root to sys.path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.core.defect_detector import DefectDetector


def evaluate_real_samples():
    base_dir = project_root / "data" / "datasets" / "film_damage_restoration"
    output_dir = project_root / "data" / "outputs" / "inspections"
    output_dir.mkdir(parents=True, exist_ok=True)

    samples = [
        ("cinestill50d_half_1", "Dust, hairline scratches & emulsion specks"),
        ("cinestill800t_half_10", "Major paper tears, silver bleaching & cracks")
    ]

    detector = DefectDetector(
        kernel_sizes=[5, 11, 21],
        angles=[0, 30, 45, 60, 90, 120, 135, 150],
        sensitivity=0.55,
        min_defect_area=8,
        min_scratch_aspect_ratio=2.5,
        min_scratch_eccentricity=0.75,
        detect_light_scratches=True,
        detect_dark_cracks=True,
        detect_dust_spots=True,
        bilateral_filter=True,
        dilate_mask_radius=1
    )

    print("\n" + "=" * 96)
    print("ARCHIVERESTORE AI — REAL FILM DEFECT EVALUATION (STAGE 2)")
    print("=" * 96)
    print("NOTE: Reference masks are APPROXIMATE DERIVED MASKS computed from human-inpainted master")
    print("restorations. Human inpainting feathers background grain and adjusts local tones, which")
    print("causes approximate reference masks to include diffuse boundaries beyond actual physical cracks.")
    print("-" * 96)

    results = []

    for sample_id, desc in samples:
        d_path = base_dir / "damaged" / f"{sample_id}.jpg"
        r_path = base_dir / "restored" / f"{sample_id}.jpg"
        m_path = base_dir / "masks" / f"{sample_id}.png"

        if not (d_path.exists() and r_path.exists()):
            print(f"[!] Missing sample files for {sample_id}. Skipping.")
            continue

        damaged = cv2.imread(str(d_path))
        restored = cv2.imread(str(r_path))
        h, w = damaged.shape[:2]

        # 1. Obtain or generate approximate reference mask from expert restoration
        if m_path.exists():
            ref_mask = cv2.imread(str(m_path), cv2.IMREAD_GRAYSCALE)
        else:
            diff = cv2.absdiff(damaged, restored)
            diff_gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
            _, ref_mask = cv2.threshold(diff_gray, 12, 255, cv2.THRESH_BINARY)

        # 2. Run automated DefectDetector with telemetry
        pred_mask = detector(damaged)
        telemetry = detector.last_metrics

        # 3. Compute accuracy metrics against approximate derived mask
        pred_pos = (pred_mask > 0)
        ref_pos = (ref_mask > 0)

        # Apply 5-pixel morphological dilation tolerance for boundary alignment
        kernel_tol = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
        ref_pos_dilated = cv2.dilate(ref_pos.astype(np.uint8), kernel_tol).astype(bool)
        pred_pos_dilated = cv2.dilate(pred_pos.astype(np.uint8), kernel_tol).astype(bool)

        tp = int(np.logical_and(pred_pos, ref_pos_dilated).sum())
        fp = int(np.logical_and(pred_pos, ~ref_pos_dilated).sum())
        fn = int(np.logical_and(ref_pos, ~pred_pos_dilated).sum())
        tn = int(np.logical_and(~pred_pos, ~ref_pos).sum())

        precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = float(2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

        # 4. Generate 4-panel visual comparison grid
        scale = 800.0 / w
        disp_w, disp_h = 800, int(h * scale)
        d_disp = cv2.resize(damaged, (disp_w, disp_h))
        pred_disp = cv2.cvtColor(cv2.resize(pred_mask, (disp_w, disp_h)), cv2.COLOR_GRAY2BGR)
        ref_disp = cv2.cvtColor(cv2.resize(ref_mask, (disp_w, disp_h)), cv2.COLOR_GRAY2BGR)
        overlay = detector.create_overlay(damaged, pred_mask)
        ov_disp = cv2.resize(overlay, (disp_w, disp_h))

        banner_h = 32
        def add_banner(img, title):
            b = img.copy()
            cv2.rectangle(b, (0, 0), (disp_w, banner_h), (25, 25, 25), -1)
            cv2.putText(b, title, (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (240, 240, 240), 1, cv2.LINE_AA)
            return b

        row1 = np.hstack([add_banner(d_disp, "1. Real 4K Damaged Scan"), add_banner(pred_disp, "2. Automated Predicted Mask (DefectDetector)")])
        row2 = np.hstack([add_banner(ref_disp, "3. Approximate Reference Mask (Human Inpainted)"), add_banner(ov_disp, "4. Red Overlay on Damaged Scan")])
        grid = np.vstack([row1, row2])

        eval_out = output_dir / f"real_eval_{sample_id}_4panel.png"
        cv2.imwrite(str(eval_out), grid)

        rec = {
            "sample_id": sample_id,
            "resolution": f"{w}x{h}",
            "desc": desc,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "fpr": fpr,
            "pred_pixels": int(pred_pos.sum()),
            "ref_pixels": int(ref_pos.sum()),
            "elapsed_ms": telemetry["elapsed_ms"],
            "ram_mb": telemetry["ram_after_mb"],
            "out_file": str(eval_out)
        }
        results.append(rec)

    # Print summary table
    print(f"{'Sample ID':<22} | {'Resolution':<11} | {'Recall':<8} | {'Precision':<9} | {'F1':<7} | {'FPR':<8} | {'Latency':<9} | {'RAM (MB)':<8}")
    print("-" * 96)
    for r in results:
        print(
            f"{r['sample_id']:<22} | "
            f"{r['resolution']:<11} | "
            f"{r['recall']:<8.4f} | "
            f"{r['precision']:<9.4f} | "
            f"{r['f1']:<7.4f} | "
            f"{r['fpr']:<8.5f} | "
            f"{r['elapsed_ms']:>6.1f} ms | "
            f"{r['ram_mb']:>7.1f}"
        )
    print("=" * 96)
    return results


if __name__ == "__main__":
    evaluate_real_samples()
