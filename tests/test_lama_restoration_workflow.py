"""
ArchiveRestore AI — End-to-End LaMa Restoration Workflow Tests
==============================================================
Validates the integrated inpainting workflow:
1. Restoration with user-approved mask.
2. Bitwise preservation across synthetic, real photograph, and 4K scans.
3. Native dimensions parity and dtype preservation.
4. Handling of empty masks and error conditions.
"""

import cv2
import numpy as np
import pytest
from pathlib import Path

# Compatibility shim
import src.utils.compatibility

from src.core.defect_detector import DefectDetector
from src.core.inpainter import LaMaInpainter

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WEIGHTS_FILE = PROJECT_ROOT / "weights" / "lama" / "big-lama.pt"


@pytest.fixture(scope="module")
def inpainter_instance():
    """Shared inpainter fixture with lazy initialization."""
    if not WEIGHTS_FILE.exists():
        pytest.skip("LaMa checkpoint not found")
    inpainter = LaMaInpainter(weights_path=str(WEIGHTS_FILE), num_threads=8)
    return inpainter


def test_synthetic_workflow_end_to_end(inpainter_instance):
    """Tests full pipeline on a synthetic degraded image."""
    h, w = 512, 512
    orig = np.full((h, w, 3), 160, dtype=np.uint8)
    # Add scratch
    damaged = orig.copy()
    cv2.line(damaged, (50, 50), (450, 450), (255, 255, 255), 4)

    # Detect damage
    detector = DefectDetector(sensitivity=0.55)
    pred_mask = detector(damaged)
    assert (pred_mask > 0).sum() > 0

    # User modifies mask (simulating manual drawing/erasing)
    approved_mask = pred_mask.copy()
    cv2.circle(approved_mask, (256, 256), 20, 255, -1)  # manual add
    approved_mask[50:80, 50:80] = 0  # manual erase

    # Run inpainting
    restored = inpainter_instance.process(damaged, approved_mask, force_monolithic=True)

    assert restored.shape == (h, w, 3)
    assert restored.dtype == np.uint8

    # Strict Bitwise Preservation
    unmasked = approved_mask == 0
    assert np.array_equal(restored[unmasked], damaged[unmasked]), "Unmasked pixels were modified!"

    # Verified damage was reconstructed
    masked = approved_mask > 0
    assert not np.array_equal(restored[masked], damaged[masked]), "Masked pixels were not reconstructed!"


def test_real_photo_workflow(inpainter_instance):
    """Tests real film photo crop restoration."""
    real_img_path = PROJECT_ROOT / "data" / "datasets" / "film_damage_restoration" / "damaged" / "cinestill50d_half_1.jpg"
    real_mask_path = PROJECT_ROOT / "data" / "datasets" / "film_damage_restoration" / "masks" / "cinestill50d_half_1.png"

    if not real_img_path.exists():
        pytest.skip("Real sample not found")

    full_img = cv2.imread(str(real_img_path))
    full_mask = cv2.imread(str(real_mask_path), cv2.IMREAD_GRAYSCALE)

    crop_img = full_img[200:600, 200:600].copy()
    crop_mask = full_mask[200:600, 200:600].copy()

    restored_crop = inpainter_instance.process(crop_img, crop_mask, force_monolithic=True)

    assert restored_crop.shape == crop_img.shape
    unmasked = crop_mask == 0
    assert np.array_equal(restored_crop[unmasked], crop_img[unmasked])


def test_4k_tiled_workflow(inpainter_instance):
    """Tests 4K tiled processing with bitwise verification."""
    # Synthesize a 4K frame (2400 x 1800) with localized damage
    h, w = 1800, 2400
    img_4k = np.full((h, w, 3), 140, dtype=np.uint8)
    cv2.circle(img_4k, (1200, 900), 400, (80, 120, 180), -1)

    mask_4k = np.zeros((h, w), dtype=np.uint8)
    cv2.line(img_4k, (200, 300), (2200, 1500), (255, 255, 255), 5)
    cv2.line(mask_4k, (200, 300), (2200, 1500), 255, 5)

    restored_4k = inpainter_instance.process(
        img_4k,
        mask_4k,
        tile_size=768,
        overlap=64,
        force_monolithic=False
    )

    assert restored_4k.shape == (h, w, 3)
    unmasked = mask_4k == 0
    assert np.array_equal(restored_4k[unmasked], img_4k[unmasked]), "4K unmasked pixel violation!"


def test_empty_mask_handling(inpainter_instance):
    """Ensures empty mask returns original copy with zero overhead."""
    img = np.full((128, 128, 3), 100, dtype=np.uint8)
    mask = np.zeros((128, 128), dtype=np.uint8)
    out = inpainter_instance.process(img, mask)
    assert np.array_equal(out, img)


def test_dimension_mismatch_exception(inpainter_instance):
    """Ensures dimension mismatch raises ValueError cleanly."""
    img = np.full((128, 128, 3), 100, dtype=np.uint8)
    mask = np.zeros((100, 100), dtype=np.uint8)
    with pytest.raises(ValueError, match="Dimension mismatch"):
        inpainter_instance.process(img, mask)


def test_cooperative_cancellation_before_execution(inpainter_instance):
    """Verifies immediate InterruptedError if cancellation is requested prior to start."""
    img = np.full((128, 128, 3), 100, dtype=np.uint8)
    mask = np.zeros((128, 128), dtype=np.uint8)
    mask[20:50, 20:50] = 255
    orig_copy = img.copy()

    with pytest.raises(InterruptedError, match="cancelled by user before execution"):
        inpainter_instance.process(img, mask, is_cancelled=lambda: True)

    assert np.array_equal(img, orig_copy), "Original image was modified on cancellation!"


def test_cooperative_cancellation_after_at_least_one_tile(inpainter_instance):
    """Verifies cooperative cancellation after at least one tile has completed."""
    # Create an image that spans at least 2 distinct active tiles
    h, w = 1500, 800
    img = np.full((h, w, 3), 120, dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.uint8)

    # Damage in tile 1 (top) and tile 2 (bottom)
    cv2.line(mask, (100, 100), (700, 300), 255, 6)
    cv2.line(mask, (100, 1000), (700, 1400), 255, 6)

    orig_copy = img.copy()
    mask_copy = mask.copy()

    completed_tiles = 0

    def progress_tracker(pct, msg):
        nonlocal completed_tiles
        completed_tiles += 1

    def cancel_after_first_tile():
        # Cancel only after at least 1 tile has completed processing
        return completed_tiles >= 1

    with pytest.raises(InterruptedError, match="after 1 of .* tiles completed"):
        inpainter_instance.process(
            img,
            mask,
            tile_size=768,
            overlap=64,
            progress_callback=progress_tracker,
            is_cancelled=cancel_after_first_tile
        )

    # Confirm original image and mask were completely preserved without in-place modification
    assert np.array_equal(img, orig_copy), "Original image was modified on cancellation!"
    assert np.array_equal(mask, mask_copy), "Original mask was modified on cancellation!"

