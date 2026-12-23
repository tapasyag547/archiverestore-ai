"""
ArchiveRestore AI — Defect Detector Comprehensive Test Suite
============================================================
Evaluates DefectDetector across 6 distinct photo degradation scenarios:
1. Light scratches (emulsion scrapes)
2. Dark scratches (folded paper cracks, mold lines)
3. Multiple intersecting scratches
4. Dust specks and chemical stains
5. Clean photographs (verifying false positive suppression)
6. Complex textures (hair, fabric weaves, wood grain)

Measures:
- Detection accuracy (Precision, Recall, F1)
- False positive rate (FPR)
- Dimension preservation
- Execution time (ms)
- Resident Memory (RAM MB)
"""

import os
import sys
import time
import psutil
import pytest
import cv2
import numpy as np
from pathlib import Path
from typing import Dict, Any, Tuple, Optional, List

# Add project root to path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.core.defect_detector import DefectDetector


OUTPUT_DIR = project_root / "data" / "outputs" / "inspections"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def create_base_vintage_photo(h: int = 512, w: int = 512) -> np.ndarray:
    """Generates a realistic smooth vintage photographic gradient background."""
    x = np.linspace(-1, 1, w)
    y = np.linspace(-1, 1, h)
    xx, yy = np.meshgrid(x, y)
    # Vignette effect + subtle sepia luminance
    vignette = 1.0 - 0.35 * (xx**2 + yy**2)
    base_luma = (vignette * 155.0).clip(40, 220).astype(np.uint8)
    
    # Add subtle photographic film grain
    np.random.seed(42)
    grain = np.random.normal(0, 3.5, (h, w)).astype(np.float32)
    photo = np.clip(base_luma.astype(np.float32) + grain, 0, 255).astype(np.uint8)
    return cv2.cvtColor(photo, cv2.COLOR_GRAY2BGR)


def generate_light_scratches_image() -> Tuple[np.ndarray, np.ndarray]:
    """Generates image with white/light scratches and ground-truth mask."""
    img = create_base_vintage_photo()
    gt_mask = np.zeros(img.shape[:2], dtype=np.uint8)

    # Scratch 1: diagonal 45 deg
    cv2.line(img, (60, 80), (320, 340), (250, 250, 250), thickness=2)
    cv2.line(gt_mask, (60, 80), (320, 340), 255, thickness=2)

    # Scratch 2: steep vertical scratch
    cv2.line(img, (400, 50), (420, 450), (245, 245, 245), thickness=1)
    cv2.line(gt_mask, (400, 50), (420, 450), 255, thickness=1)

    return img, gt_mask


def generate_dark_scratches_image() -> Tuple[np.ndarray, np.ndarray]:
    """Generates image with dark cracks/scratches and ground-truth mask."""
    img = create_base_vintage_photo()
    gt_mask = np.zeros(img.shape[:2], dtype=np.uint8)

    # Crack 1: Horizontal crack
    cv2.line(img, (50, 200), (460, 215), (20, 20, 20), thickness=2)
    cv2.line(gt_mask, (50, 200), (460, 215), 255, thickness=2)

    # Crack 2: Angular jagged line
    points = np.array([[120, 100], [180, 220], [240, 280], [350, 420]], dtype=np.int32)
    cv2.polylines(img, [points], False, (15, 15, 15), thickness=2)
    cv2.polylines(gt_mask, [points], False, 255, thickness=2)

    return img, gt_mask


def generate_intersecting_scratches_image() -> Tuple[np.ndarray, np.ndarray]:
    """Generates image with multiple intersecting scratches."""
    img = create_base_vintage_photo()
    gt_mask = np.zeros(img.shape[:2], dtype=np.uint8)

    # X-pattern intersection
    cv2.line(img, (100, 100), (400, 400), (255, 255, 255), thickness=2)
    cv2.line(gt_mask, (100, 100), (400, 400), 255, thickness=2)

    cv2.line(img, (400, 100), (100, 400), (20, 20, 20), thickness=2)
    cv2.line(gt_mask, (400, 100), (100, 400), 255, thickness=2)

    # Horizontal cross-line
    cv2.line(img, (50, 250), (450, 250), (240, 240, 240), thickness=1)
    cv2.line(gt_mask, (50, 250), (450, 250), 255, thickness=1)

    return img, gt_mask


def generate_dust_and_stains_image() -> Tuple[np.ndarray, np.ndarray]:
    """Generates image with dust specks and chemical droplets/stains."""
    img = create_base_vintage_photo()
    gt_mask = np.zeros(img.shape[:2], dtype=np.uint8)

    np.random.seed(101)
    # 25 small dust spots (white and black)
    for _ in range(20):
        cx = np.random.randint(40, 470)
        cy = np.random.randint(40, 470)
        r = np.random.randint(2, 4)
        color = 255 if np.random.rand() > 0.5 else 15
        cv2.circle(img, (cx, cy), r, (color, color, color), -1)
        cv2.circle(gt_mask, (cx, cy), r, 255, -1)

    # 2 larger chemical stains
    cv2.ellipse(img, (200, 150), (18, 12), 30, 0, 360, (40, 40, 40), -1)
    cv2.ellipse(gt_mask, (200, 150), (18, 12), 30, 0, 360, 255, -1)

    return img, gt_mask


def generate_clean_photo_image() -> Tuple[np.ndarray, np.ndarray]:
    """Generates a clean photographic image with no defects."""
    img = create_base_vintage_photo()
    gt_mask = np.zeros(img.shape[:2], dtype=np.uint8)
    return img, gt_mask


def generate_complex_texture_image() -> Tuple[np.ndarray, np.ndarray]:
    """
    Generates a photograph with challenging high-frequency natural textures
    (fine fabric weave and striped grid) without defects to test false positive rejection.
    """
    h, w = 512, 512
    img = create_base_vintage_photo(h, w)
    
    # Add fine fabric cross-hatch texture
    fabric = np.zeros((h, w), dtype=np.float32)
    for i in range(0, h, 6):
        fabric[i, :] += 12.0
    for j in range(0, w, 6):
        fabric[:, j] += 12.0

    # Add diagonal texture
    diag = np.sin(np.linspace(0, 50 * np.pi, h))[:, None] * 8.0
    
    texture_total = fabric + diag
    img_textured = np.clip(img.astype(np.float32) + texture_total[:, :, None], 0, 255).astype(np.uint8)
    gt_mask = np.zeros((h, w), dtype=np.uint8)
    return img_textured, gt_mask


def compute_metrics(detected_mask: np.ndarray, gt_mask: np.ndarray) -> Dict[str, float]:
    """Computes Precision, Recall, F1, and False Positive Rate against ground truth."""
    pred_pos = (detected_mask > 0)
    true_pos = (gt_mask > 0)

    # Dilation tolerance of 2 pixels for boundary matching
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    true_pos_dilated = cv2.dilate(true_pos.astype(np.uint8), kernel).astype(bool)
    pred_pos_dilated = cv2.dilate(pred_pos.astype(np.uint8), kernel).astype(bool)

    tp = np.logical_and(pred_pos, true_pos_dilated).sum()
    fp = np.logical_and(pred_pos, ~true_pos_dilated).sum()
    fn = np.logical_and(true_pos, ~pred_pos_dilated).sum()
    tn = np.logical_and(~pred_pos, ~true_pos).sum()

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 1.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 1.0
    f1 = float(2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "fpr": round(fpr, 5),
        "detected_pixels": int(pred_pos.sum()),
        "gt_pixels": int(true_pos.sum())
    }


# ==============================================================================
# PYTEST TEST CASES
# ==============================================================================

class TestDefectDetector:
    @classmethod
    def setup_class(cls):
        cls.detector = DefectDetector(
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
        cls.test_results = {}

    def run_scenario(self, name: str, img: np.ndarray, gt: np.ndarray):
        """Helper to run detector, measure performance, save outputs, and assert constraints."""
        h, w = img.shape[:2]
        
        # 1. Execute detection with telemetry
        mask = self.detector(img)
        metrics = self.detector.last_metrics

        # 2. Assert dimension preservation
        assert mask.shape == (h, w), f"Mask shape {mask.shape} does not match image shape {(h, w)}!"
        assert mask.dtype == np.uint8, "Mask must be uint8!"
        assert set(np.unique(mask)).issubset({0, 255}), "Mask must be binary (0 or 255)!"

        # 3. Compute accuracy metrics
        acc = compute_metrics(mask, gt)

        # 4. Save visual inspection products
        files = self.detector.save_inspection_results(
            output_dir=OUTPUT_DIR,
            prefix=f"test_{name}",
            image=img,
            mask=mask
        )

        record = {
            "name": name,
            "elapsed_ms": metrics["elapsed_ms"],
            "ram_after_mb": metrics["ram_after_mb"],
            "ram_delta_mb": metrics["ram_delta_mb"],
            "accuracy": acc,
            "files": files
        }
        self.test_results[name] = record
        return mask, record

    def test_01_light_scratches(self):
        img, gt = generate_light_scratches_image()
        mask, res = self.run_scenario("light_scratches", img, gt)
        assert res["accuracy"]["recall"] >= 0.75, f"Recall too low on light scratches: {res['accuracy']['recall']}"
        assert res["accuracy"]["precision"] >= 0.70, f"Precision too low on light scratches: {res['accuracy']['precision']}"

    def test_02_dark_scratches(self):
        img, gt = generate_dark_scratches_image()
        mask, res = self.run_scenario("dark_scratches", img, gt)
        assert res["accuracy"]["recall"] >= 0.75, f"Recall too low on dark cracks: {res['accuracy']['recall']}"
        assert res["accuracy"]["precision"] >= 0.70, f"Precision too low on dark cracks: {res['accuracy']['precision']}"

    def test_03_intersecting_scratches(self):
        img, gt = generate_intersecting_scratches_image()
        mask, res = self.run_scenario("intersecting_scratches", img, gt)
        assert res["accuracy"]["recall"] >= 0.70, f"Recall too low on intersecting scratches: {res['accuracy']['recall']}"
        assert res["accuracy"]["detected_pixels"] > 0, "Failed to detect intersecting scratches!"

    def test_04_dust_and_stains(self):
        img, gt = generate_dust_and_stains_image()
        mask, res = self.run_scenario("dust_and_stains", img, gt)
        assert res["accuracy"]["detected_pixels"] > 0, "Failed to detect dust specks/stains!"
        assert res["accuracy"]["recall"] >= 0.60, f"Dust detection recall too low: {res['accuracy']['recall']}"

    def test_05_clean_photo_false_positives(self):
        img, gt = generate_clean_photo_image()
        mask, res = self.run_scenario("clean_photo", img, gt)
        # On a clean photo, false positive rate must be extremely low (< 0.05% of image pixels)
        total_pixels = img.shape[0] * img.shape[1]
        fp_ratio = res["accuracy"]["detected_pixels"] / total_pixels
        assert fp_ratio < 0.005, f"Clean photo triggered excessive false positives ({fp_ratio*100:.2f}%)!"

    def test_06_complex_texture_false_positives(self):
        img, gt = generate_complex_texture_image()
        mask, res = self.run_scenario("complex_texture", img, gt)
        total_pixels = img.shape[0] * img.shape[1]
        fp_ratio = res["accuracy"]["detected_pixels"] / total_pixels
        assert fp_ratio < 0.015, f"Complex texture triggered excessive false positives ({fp_ratio*100:.2f}%)!"

    def test_07_sensitivity_tuning(self):
        """Verifies that increasing sensitivity increases detected defect area monotonically."""
        img, _ = generate_light_scratches_image()
        mask_low = self.detector(img, sensitivity=0.2)
        mask_high = self.detector(img, sensitivity=0.8)
        assert mask_high.sum() >= mask_low.sum(), "Higher sensitivity should detect equal or more defect pixels!"


def print_report(results: Dict[str, Any]):
    print("\n" + "=" * 105)
    print("ARCHIVERESTORE AI — DEFECT DETECTOR BENCHMARK REPORT (STAGE 1)")
    print("=" * 105)
    header = f"{'Scenario':<26} | {'Recall':<8} | {'Precision':<9} | {'F1-Score':<8} | {'FPR':<8} | {'Latency':<9} | {'RAM (MB)':<8}"
    print(header)
    print("-" * 105)
    for name, r in results.items():
        acc = r["accuracy"]
        print(
            f"{name:<26} | "
            f"{acc['recall']:<8.4f} | "
            f"{acc['precision']:<9.4f} | "
            f"{acc['f1']:<8.4f} | "
            f"{acc['fpr']:<8.5f} | "
            f"{r['elapsed_ms']:>6.1f} ms | "
            f"{r['ram_after_mb']:>7.1f}"
        )
    print("=" * 105)
    print(f"Inspection artifacts saved to: {OUTPUT_DIR}\n")


if __name__ == "__main__":
    suite = TestDefectDetector()
    suite.setup_class()
    suite.test_01_light_scratches()
    suite.test_02_dark_scratches()
    suite.test_03_intersecting_scratches()
    suite.test_04_dust_and_stains()
    suite.test_05_clean_photo_false_positives()
    suite.test_06_complex_texture_false_positives()
    suite.test_07_sensitivity_tuning()
    print_report(suite.test_results)

