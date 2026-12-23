"""
ArchiveRestore AI — LaMa Inpainting Engine Unit Tests
=====================================================
Automated tests for the isolated LaMa inpainter engine:
1. Lazy loading contract.
2. Empty mask short-circuiting.
3. Strict bitwise preservation of unmasked pixels.
4. Non-standard dimensions with modulo-8 reflection padding.
5. Memory deallocation on unload.
"""

import gc
import numpy as np
import pytest
from pathlib import Path

from src.core.inpainter import LaMaInpainter, compute_raised_cosine_window

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WEIGHTS_PATH = PROJECT_ROOT / "weights" / "lama" / "big-lama.pt"


def test_lazy_loading_contract():
    """Confirms LaMa does not load weights into memory upon initialization."""
    inpainter = LaMaInpainter(weights_path=str(WEIGHTS_PATH))
    assert not inpainter.is_loaded
    assert inpainter.model is None


def test_empty_mask_passthrough():
    """Confirms an all-zero mask returns the original image immediately without running neural forward pass."""
    inpainter = LaMaInpainter(weights_path=str(WEIGHTS_PATH))
    h, w = 256, 256
    dummy_img = np.full((h, w, 3), 128, dtype=np.uint8)
    empty_mask = np.zeros((h, w), dtype=np.uint8)

    t0 = pytest.importorskip("time").perf_counter()
    result = inpainter.process(dummy_img, empty_mask)
    elapsed_ms = (pytest.importorskip("time").perf_counter() - t0) * 1000

    assert not inpainter.is_loaded, "Model should NOT have been loaded for an empty mask!"
    assert elapsed_ms < 50.0, f"Empty mask passthrough was too slow ({elapsed_ms:.1f} ms)!"
    assert np.array_equal(result, dummy_img)


def test_strict_bitwise_preservation_synthetic():
    """Asserts that pixels outside the damage mask remain 100% bitwise identical."""
    if not WEIGHTS_PATH.exists():
        pytest.skip("LaMa checkpoint not found")

    inpainter = LaMaInpainter(weights_path=str(WEIGHTS_PATH))
    h, w = 256, 256

    # Random textured image
    np.random.seed(123)
    img = np.random.randint(50, 200, (h, w, 3), dtype=np.uint8)

    # Scratch mask covering a diagonal region
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[50:150, 100:120] = 255

    restored = inpainter.process(img, mask, force_monolithic=True)

    unmasked_indices = mask == 0
    assert np.array_equal(restored[unmasked_indices], img[unmasked_indices]), (
        "Bitwise integrity violation: Unmasked pixels were altered during inpainting!"
    )

    # Verify that masked pixels were indeed reconstructed/modified
    masked_indices = mask > 0
    assert not np.array_equal(restored[masked_indices], img[masked_indices]), (
        "Inpainting failure: Damaged pixels were not modified by the model!"
    )


def test_arbitrary_dimensions_modulo_8():
    """Validates that non-modulo-8 dimensions (e.g. 257x313) pad and unpad to exact original size."""
    if not WEIGHTS_PATH.exists():
        pytest.skip("LaMa checkpoint not found")

    inpainter = LaMaInpainter(weights_path=str(WEIGHTS_PATH))
    h, w = 257, 313  # Neither is divisible by 8

    img = np.full((h, w, 3), 100, dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[40:80, 50:90] = 255

    restored = inpainter.process(img, mask, force_monolithic=True)

    assert restored.shape == (h, w, 3), f"Expected shape {(h, w, 3)}, got {restored.shape}"
    assert restored.dtype == np.uint8
    assert np.array_equal(restored[mask == 0], img[mask == 0])


def test_raised_cosine_window_properties():
    """Validates properties of the 2D raised cosine blend window."""
    h, w = 128, 128
    overlap = 32
    window = compute_raised_cosine_window(h, w, overlap)

    assert window.shape == (h, w)
    assert np.all(window >= 0.0) and np.all(window <= 1.0)
    # The center of the window should have weight 1.0
    assert window[h // 2, w // 2] == 1.0
    # The extreme corners should have weight 0.0
    assert np.isclose(window[0, 0], 0.0, atol=1e-3)


def test_unload_lifecycle():
    """Validates that calling unload() frees model memory and resets loading state."""
    if not WEIGHTS_PATH.exists():
        pytest.skip("LaMa checkpoint not found")

    inpainter = LaMaInpainter(weights_path=str(WEIGHTS_PATH))
    inpainter.load_model()
    assert inpainter.is_loaded

    inpainter.unload()
    assert not inpainter.is_loaded
    assert inpainter.model is None
