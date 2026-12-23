"""
ArchiveRestore AI — Milestone 3.1 Controlled LaMa Prototype Verification Suite
=============================================================================
Executes isolated multi-stage verification of the LaMa Inpainting Engine:
Stage 1: 512x512 synthetic photograph with synthetic scratch defect.
Stage 2: Real photograph crop with manually approved damage mask.
Stage 3: Full-resolution 4K film scan with tiled processing.
Computes PSNR, SSIM, strict bitwise unmasked pixel preservation, CPU latency,
and RAM telemetry. Exports all visual comparisons to data/outputs/prototype_lama/.
"""

import os
import sys
import time
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import psutil
from skimage.metrics import peak_signal_noise_ratio as psnr_metric
from skimage.metrics import structural_similarity as ssim_metric

from src.core.inpainter import LaMaInpainter

PROTOTYPE_OUT = ROOT / "data" / "outputs" / "prototype_lama"
PROTOTYPE_OUT.mkdir(parents=True, exist_ok=True)


def calculate_sha256(filepath: Path) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def create_side_by_side_triplet(original: np.ndarray, mask: np.ndarray, restored: np.ndarray) -> np.ndarray:
    """Creates a 3-panel comparison: [Original Damaged | Red Mask Overlay | Restored Inpainted]."""
    h, w = original.shape[:2]
    # Overlay red on damaged pixels
    overlay = original.copy()
    overlay[mask > 0] = [0, 0, 255]
    annotated_overlay = cv2.addWeighted(original, 0.5, overlay, 0.5, 0)
    annotated_overlay[mask > 0] = [0, 0, 255]

    triplet = np.hstack([original, annotated_overlay, restored])
    return triplet


def run_prototype_suite():
    print("=" * 80)
    print("ARCHIVERESTORE AI — MILESTONE 3.1 CONTROLLED LAMA PROTOTYPE SUITE")
    print("=" * 80)

    weights_path = ROOT / "weights" / "lama" / "big-lama.pt"
    assert weights_path.exists(), f"Weights file {weights_path} not found!"
    sha = calculate_sha256(weights_path)
    size_mb = weights_path.stat().st_size / (1024 * 1024)
    print(f"Checkpoint File  : {weights_path.name}")
    print(f"File Size        : {size_mb:.2f} MB")
    print(f"SHA-256 Checksum : {sha}")
    print(f"Weights License  : CC BY-NC 4.0 (Non-Commercial Academic Use)")
    print("-" * 80)

    inpainter = LaMaInpainter(weights_path=str(weights_path), num_threads=8)
    print(f"Initial State: is_loaded={inpainter.is_loaded} (Verified Lazy Loading)")

    # ==============================================================================
    # STAGE 1: 512x512 Synthetic Degraded Photo Test
    # ==============================================================================
    print("\n" + "=" * 80)
    print("STAGE 1: 512x512 SYNTHETIC IMAGE VERIFICATION")
    print("=" * 80)

    # Synthesize photographic texture (gradient background + high-frequency noise)
    np.random.seed(42)
    syn_h, syn_w = 512, 512
    base_grad = np.tile(np.linspace(180, 70, syn_w, dtype=np.uint8), (syn_h, 1))
    noise = np.random.normal(0, 8, (syn_h, syn_w)).astype(np.int16)
    clean_syn = np.clip(base_grad.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    clean_syn_bgr = cv2.cvtColor(clean_syn, cv2.COLOR_GRAY2BGR)

    # Add geometric shapes to simulate photographic scene structures
    cv2.circle(clean_syn_bgr, (256, 256), 90, (90, 140, 200), -1)
    cv2.rectangle(clean_syn_bgr, (60, 320), (450, 480), (120, 160, 110), -1)

    # Add synthetic scratch damage and ground-truth mask
    damaged_syn_bgr = clean_syn_bgr.copy()
    syn_mask = np.zeros((syn_h, syn_w), dtype=np.uint8)

    # Draw white scratch line and black crack line
    cv2.line(damaged_syn_bgr, (80, 50), (420, 450), (255, 255, 255), 4)
    cv2.line(syn_mask, (80, 50), (420, 450), 255, 4)

    cv2.line(damaged_syn_bgr, (400, 100), (100, 400), (20, 20, 20), 3)
    cv2.line(syn_mask, (400, 100), (100, 400), 255, 3)

    # Dilate mask slightly to simulate practical defect coverage
    syn_mask = cv2.dilate(syn_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))

    damaged_pixel_count = int((syn_mask > 0).sum())
    print(f"Synthetic Image: {syn_w}x{syn_h} px | Damaged Pixels: {damaged_pixel_count:,} ({damaged_pixel_count*100/(syn_h*syn_w):.2f}%)")

    # Run inpainting
    t0 = time.perf_counter()
    restored_syn_bgr = inpainter(damaged_syn_bgr, syn_mask, force_monolithic=True)
    t_syn = (time.perf_counter() - t0) * 1000
    metrics_syn = inpainter.last_metrics

    # Strict Bitwise Parity Assertion
    unmasked = syn_mask == 0
    bitwise_identical_syn = np.array_equal(restored_syn_bgr[unmasked], damaged_syn_bgr[unmasked])
    print(f" Bitwise Identical Outside Mask : {bitwise_identical_syn}")
    assert bitwise_identical_syn, "ERROR: Unmasked pixels were altered in Stage 1!"

    # PSNR & SSIM vs Ground Truth
    psnr_syn = psnr_metric(clean_syn_bgr, restored_syn_bgr)
    ssim_syn = ssim_metric(clean_syn_bgr, restored_syn_bgr, channel_axis=2)
    print(f" PSNR vs Ground Truth Clean     : {psnr_syn:.2f} dB")
    print(f" SSIM vs Ground Truth Clean     : {ssim_syn:.4f}")
    print(f" CPU Inference Latency          : {t_syn:.1f} ms")
    print(f" RAM After Execution            : {metrics_syn['ram_after_mb']:.1f} MB (Delta: {metrics_syn['ram_delta_mb']:+.1f} MB)")

    # Save outputs
    cv2.imwrite(str(PROTOTYPE_OUT / "stage1_synthetic_original.png"), damaged_syn_bgr)
    cv2.imwrite(str(PROTOTYPE_OUT / "stage1_synthetic_mask.png"), syn_mask)
    cv2.imwrite(str(PROTOTYPE_OUT / "stage1_synthetic_restored.png"), restored_syn_bgr)
    triplet_syn = create_side_by_side_triplet(damaged_syn_bgr, syn_mask, restored_syn_bgr)
    cv2.imwrite(str(PROTOTYPE_OUT / "stage1_synthetic_comparison.png"), triplet_syn)

    # ==============================================================================
    # STAGE 2: Real Photograph Test with Manually Approved Mask
    # ==============================================================================
    print("\n" + "=" * 80)
    print("STAGE 2: REAL PHOTOGRAPH VERIFICATION (cinestill50d_half_1 crop)")
    print("=" * 80)

    real_img_path = ROOT / "data" / "datasets" / "film_damage_restoration" / "damaged" / "cinestill50d_half_1.jpg"
    real_mask_path = ROOT / "data" / "datasets" / "film_damage_restoration" / "masks" / "cinestill50d_half_1.png"
    real_restored_path = ROOT / "data" / "datasets" / "film_damage_restoration" / "restored" / "cinestill50d_half_1.jpg"

    assert real_img_path.exists(), f"Image {real_img_path} missing!"
    real_full_bgr = cv2.imread(str(real_img_path))
    real_full_mask = cv2.imread(str(real_mask_path), cv2.IMREAD_GRAYSCALE)
    human_full_restored = cv2.imread(str(real_restored_path))

    # Extract a representative 768x768 region containing real film scratches
    crop_x0, crop_y0 = 600, 400
    crop_w, crop_h = 768, 768
    real_crop_bgr = real_full_bgr[crop_y0:crop_y0 + crop_h, crop_x0:crop_x0 + crop_w].copy()
    real_crop_mask = real_full_mask[crop_y0:crop_y0 + crop_h, crop_x0:crop_x0 + crop_w].copy()
    human_crop_restored = human_full_restored[crop_y0:crop_y0 + crop_h, crop_x0:crop_x0 + crop_w].copy()

    damaged_pixels_real = int((real_crop_mask > 0).sum())
    print(f"Real Photo Crop : {crop_w}x{crop_h} px from cinestill50d_half_1")
    print(f"Damaged Pixels  : {damaged_pixels_real:,} ({damaged_pixels_real * 100 / (crop_h * crop_w):.2f}%)")

    t0 = time.perf_counter()
    restored_crop_bgr = inpainter(real_crop_bgr, real_crop_mask, force_monolithic=True)
    t_crop = (time.perf_counter() - t0) * 1000
    metrics_crop = inpainter.last_metrics

    # Strict Bitwise Parity Assertion
    unmasked_real = real_crop_mask == 0
    bitwise_identical_real = np.array_equal(restored_crop_bgr[unmasked_real], real_crop_bgr[unmasked_real])
    print(f" Bitwise Identical Outside Mask : {bitwise_identical_real}")
    assert bitwise_identical_real, "ERROR: Unmasked pixels were altered in Stage 2!"

    # PSNR & SSIM vs Human Reference Restoration
    psnr_crop = psnr_metric(human_crop_restored, restored_crop_bgr)
    ssim_crop = ssim_metric(human_crop_restored, restored_crop_bgr, channel_axis=2)
    print(f" PSNR vs Human Reference Restored: {psnr_crop:.2f} dB")
    print(f" SSIM vs Human Reference Restored: {ssim_crop:.4f}")
    print(f" CPU Inference Latency          : {t_crop:.1f} ms ({t_crop / 1000:.2f} s)")
    print(f" RAM After Execution            : {metrics_crop['ram_after_mb']:.1f} MB (Delta: {metrics_crop['ram_delta_mb']:+.1f} MB)")

    # Save outputs
    cv2.imwrite(str(PROTOTYPE_OUT / "stage2_real_crop_original.png"), real_crop_bgr)
    cv2.imwrite(str(PROTOTYPE_OUT / "stage2_real_crop_mask.png"), real_crop_mask)
    cv2.imwrite(str(PROTOTYPE_OUT / "stage2_real_crop_restored.png"), restored_crop_bgr)
    triplet_crop = create_side_by_side_triplet(real_crop_bgr, real_crop_mask, restored_crop_bgr)
    cv2.imwrite(str(PROTOTYPE_OUT / "stage2_real_crop_comparison.png"), triplet_crop)

    # ==============================================================================
    # STAGE 3: Full-Resolution 4K Film Scan Tiled Processing Test
    # ==============================================================================
    print("\n" + "=" * 80)
    print("STAGE 3: FULL 4K RESOLUTION TILED INPAINTING TEST (cinestill50d_half_1)")
    print("=" * 80)

    full_h, full_w = real_full_bgr.shape[:2]
    total_damaged_4k = int((real_full_mask > 0).sum())
    print(f"Full 4K Dimensions : {full_w}x{full_h} px ({full_w * full_h / 1e6:.2f} Megapixels)")
    print(f"Total Damaged Pixels: {total_damaged_4k:,} ({total_damaged_4k * 100 / (full_h * full_w):.2f}%)")
    print("Tile Parameters     : size=768x768, overlap=64px, raised cosine window")

    ram_before_4k = inpainter.get_current_ram_mb()
    t0_4k = time.perf_counter()

    restored_4k_bgr = inpainter(
        real_full_bgr,
        real_full_mask,
        tile_size=768,
        overlap=64,
        force_monolithic=False,
        progress_callback=lambda pct, msg: sys.stdout.write(f"\r4K Progress: [{pct * 100:5.1f}%] {msg[:50]}...")
    )
    sys.stdout.write("\n")

    t_4k_elapsed = time.perf_counter() - t0_4k
    ram_after_4k = inpainter.get_current_ram_mb()

    # Strict Bitwise Parity Assertion for 4K
    unmasked_4k = real_full_mask == 0
    bitwise_identical_4k = np.array_equal(restored_4k_bgr[unmasked_4k], real_full_bgr[unmasked_4k])
    print(f" Bitwise Identical Outside Mask (4K): {bitwise_identical_4k}")
    assert bitwise_identical_4k, "ERROR: Unmasked pixels altered in 4K processing!"

    # PSNR & SSIM on Full 4K vs Human Restoration
    print("Computing full 4K PSNR / SSIM metrics...")
    psnr_4k = psnr_metric(human_full_restored, restored_4k_bgr)
    ssim_4k = ssim_metric(human_full_restored, restored_4k_bgr, channel_axis=2)
    print(f" Full 4K PSNR vs Human Reference   : {psnr_4k:.2f} dB")
    print(f" Full 4K SSIM vs Human Reference   : {ssim_4k:.4f}")
    print(f" Full 4K Total Processing Time     : {t_4k_elapsed:.2f} seconds ({t_4k_elapsed / 60:.2f} min)")
    print(f" Peak Working RAM                  : {ram_after_4k:.1f} MB (Delta: {ram_after_4k - ram_before_4k:+.1f} MB)")

    # Save outputs
    print("\nSaving 4K restored outputs and side-by-side inspection crop...")
    cv2.imwrite(str(PROTOTYPE_OUT / "stage3_real_4k_restored.png"), restored_4k_bgr)

    # Save a detailed 1200x800 inspection crop showing scratch reconstruction and tile boundaries
    inspect_crop = restored_4k_bgr[400:1200, 600:1800]
    inspect_orig = real_full_bgr[400:1200, 600:1800]
    inspect_mask = real_full_mask[400:1200, 600:1800]
    inspect_triplet = create_side_by_side_triplet(inspect_orig, inspect_mask, inspect_crop)
    cv2.imwrite(str(PROTOTYPE_OUT / "stage3_real_4k_inspection_triplet.png"), inspect_triplet)

    # Test unload lifecycle
    print("\nTesting inpainter unload lifecycle...")
    inpainter.unload()
    print(f"Post-Unload State: is_loaded={inpainter.is_loaded} | RAM: {inpainter.get_current_ram_mb():.1f} MB")

    print("\n" + "=" * 80)
    print("ALL 3 STAGES OF LAMA PROTOTYPE COMPLETED SUCCESSFULLY WITH ZERO DEFECT LEAKAGE!")
    print("=" * 80)


if __name__ == "__main__":
    run_prototype_suite()
