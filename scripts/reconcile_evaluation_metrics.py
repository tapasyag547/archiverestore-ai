"""
ArchiveRestore AI — Metric Reconciliation & Dual Evaluation Benchmark
====================================================================
Reconciles evaluation metrics across the real 4K dataset by computing and comparing:
1. Strict Exact-Pixel Metrics (Zero boundary tolerance)
2. Boundary-Tolerant Metrics (7x7 window, +/- 3px tolerance)
Explains the exact mathematical differences and dependencies on human inpainting annotation boundaries.
"""

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
from src.core.defect_detector import DefectDetector


def evaluate_dual(pred_mask: np.ndarray, ref_mask: np.ndarray):
    """
    Computes both Strict Pixel-for-Pixel and Boundary-Tolerant metrics.
    """
    pred_bin = (pred_mask > 0).astype(np.uint8)
    ref_bin = (ref_mask > 0).astype(np.uint8)

    # 1. STRICT EXACT-PIXEL METRICS (Zero tolerance)
    tp_strict = int(np.logical_and(pred_bin == 1, ref_bin == 1).sum())
    fp_strict = int(np.logical_and(pred_bin == 1, ref_bin == 0).sum())
    fn_strict = int(np.logical_and(pred_bin == 0, ref_bin == 1).sum())
    tn_strict = int(np.logical_and(pred_bin == 0, ref_bin == 0).sum())

    rec_strict = float(tp_strict / (tp_strict + fn_strict)) if (tp_strict + fn_strict) > 0 else 0.0
    prec_strict = float(tp_strict / (tp_strict + fp_strict)) if (tp_strict + fp_strict) > 0 else 0.0
    f1_strict = float(2 * prec_strict * rec_strict / (prec_strict + rec_strict)) if (prec_strict + rec_strict) > 0 else 0.0
    fpr_strict = float(fp_strict / (fp_strict + tn_strict)) if (fp_strict + tn_strict) > 0 else 0.0

    # 2. BOUNDARY-TOLERANT METRICS (7x7 dilation, +/- 3px boundary tolerance)
    kernel_tol = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    ref_dilated = cv2.dilate(ref_bin, kernel_tol)
    pred_dilated = cv2.dilate(pred_bin, kernel_tol)

    tp_tol = int(np.logical_and(pred_bin == 1, ref_dilated == 1).sum())
    fp_tol = int(np.logical_and(pred_bin == 1, ref_dilated == 0).sum())
    fn_tol = int(np.logical_and(ref_bin == 1, pred_dilated == 0).sum())
    tn_tol = int(np.logical_and(pred_bin == 0, ref_bin == 0).sum())

    rec_tol = float(tp_tol / (tp_tol + fn_tol)) if (tp_tol + fn_tol) > 0 else 0.0
    prec_tol = float(tp_tol / (tp_tol + fp_tol)) if (tp_tol + fp_tol) > 0 else 0.0
    f1_tol = float(2 * prec_tol * rec_tol / (prec_tol + rec_tol)) if (prec_tol + rec_tol) > 0 else 0.0
    fpr_tol = float(fp_tol / (fp_tol + tn_tol)) if (fp_tol + tn_tol) > 0 else 0.0

    return {
        "strict": {"recall": rec_strict, "precision": prec_strict, "f1": f1_strict, "fpr": fpr_strict},
        "tolerant": {"recall": rec_tol, "precision": prec_tol, "f1": f1_tol, "fpr": fpr_tol}
    }


def run_reconciliation():
    print("=" * 115)
    print("ARCHIVERESTORE AI — EVALUATION METRIC RECONCILIATION BENCHMARK")
    print("=" * 115)
    print("Standardized Configuration: DefectDetector(kernel_sizes=[5, 11, 21, 27], sensitivity=0.55)")
    print("-" * 115)

    detector = DefectDetector(
        kernel_sizes=[5, 11, 21, 27],
        sensitivity=0.55,
        detect_light_scratches=True,
        detect_dark_cracks=True,
        detect_dust_spots=True,
        bilateral_filter=True,
        dilate_mask_radius=1
    )

    sample_ids = [
        "cinestill50d_half_1",
        "cinestill800t_half_10",
        "cinestill800t_half_1",
        "ektachrome100_135_1",
        "portra400_135_1",
    ]

    print(f"{'Sample ID':<22} | {'Resolution':<11} | {'Method':<16} | {'Recall':<8} | {'Precision':<10} | {'F1':<8} | {'FPR':<8} | {'Latency':<8}")
    print("-" * 115)

    base_dir = ROOT / "data" / "datasets" / "film_damage_restoration"

    for stem in sample_ids:
        d_path = base_dir / "damaged" / f"{stem}.jpg"
        m_path = base_dir / "masks" / f"{stem}.png"

        assert d_path.exists(), f"Missing damaged image: {d_path}"
        assert m_path.exists(), f"Missing mask: {m_path}"

        img = cv2.imread(str(d_path))
        ref = cv2.imread(str(m_path), cv2.IMREAD_GRAYSCALE)
        h, w = img.shape[:2]

        t0 = time.perf_counter()
        pred = detector(img)
        latency = (time.perf_counter() - t0) * 1000

        metrics = evaluate_dual(pred, ref)
        s = metrics["strict"]
        t = metrics["tolerant"]

        print(f"{stem:<22} | {f'{w}x{h}':<11} | {'Strict (Exact)':<16} | {s['recall']:<8.4f} | {s['precision']:<10.4f} | {s['f1']:<8.4f} | {s['fpr']:<8.5f} | {latency:>5.1f} ms")
        print(f"{'':<22} | {'':<11} | {'Tolerant (+/-3px)':<16} | {t['recall']:<8.4f} | {t['precision']:<10.4f} | {t['f1']:<8.4f} | {t['fpr']:<8.5f} | {'':<8}")
        print("-" * 115)


if __name__ == "__main__":
    run_reconciliation()
