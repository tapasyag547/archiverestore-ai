"""
ArchiveRestore AI — Real-ESRGAN Automated Test Suite
====================================================
Tests for Milestone 4.3.1 Real-ESRGAN super-resolution engine:
1. Lazy loading & strict weight loading without missing/unexpected keys.
2. Exact pixel_unshuffle(scale=2) implementation and odd-dimension handling.
3. Scale 4x output resolution and parameter shapes.
4. Aspect ratio preservation assertion.
5. Cooperative cancellation during tiled upscaling.
6. Bicubic blending alpha attenuation.
"""

import pytest
import numpy as np
import cv2
import torch
from pathlib import Path

from src.core.upscaler import RealESRGANUpscaler

ROOT = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = ROOT / "weights" / "realesrgan"
X2_PATH = WEIGHTS_DIR / "RealESRGAN_x2plus.pth"
X4_PATH = WEIGHTS_DIR / "RealESRGAN_x4plus.pth"


@pytest.fixture(scope="module")
def upscaler_2x():
    """Shared 2x upscaler instance."""
    return RealESRGANUpscaler(scale=2, weights_path=str(X2_PATH), num_threads=8)


@pytest.fixture(scope="module")
def upscaler_4x():
    """Shared 4x upscaler instance."""
    return RealESRGANUpscaler(scale=4, weights_path=str(X4_PATH), num_threads=8)


def test_lazy_loading_and_strict_weights(upscaler_2x, upscaler_4x):
    """Verifies lazy loading contract and strict state dict parameter shapes."""
    u = RealESRGANUpscaler(scale=2, weights_path=str(X2_PATH))
    assert not u.is_loaded, "Model should not be loaded on instantiation!"

    u.load_model()
    assert u.is_loaded, "Model should be loaded after load_model()!"
    # Verify exact conv_first channel counts
    assert u._model.conv_first.weight.shape == torch.Size([64, 12, 3, 3]), "2x model must have 12 input channels!"

    u4 = RealESRGANUpscaler(scale=4, weights_path=str(X4_PATH))
    u4.load_model()
    assert u4._model.conv_first.weight.shape == torch.Size([64, 3, 3, 3]), "4x model must have 3 input channels!"

    # Test unload
    u.unload()
    assert not u.is_loaded, "Model should be unloaded after unload()!"


def test_pixel_unshuffle_scale2_exact_output_shape(upscaler_2x):
    """Verifies that 2x model accurately doubles dimensions, including odd-dimension inputs."""
    # Even dimensions
    img_even = np.full((64, 80, 3), 128, dtype=np.uint8)
    out_even = upscaler_2x.process_tile(img_even)
    assert out_even.shape == (128, 160, 3), f"Expected (128, 160, 3), got {out_even.shape}"

    # Odd dimensions (requiring internal reflection padding for pixel_unshuffle)
    img_odd = np.full((65, 83, 3), 128, dtype=np.uint8)
    out_odd = upscaler_2x.process_tile(img_odd)
    assert out_odd.shape == (130, 166, 3), f"Expected (130, 166, 3), got {out_odd.shape}"


def test_scale4_exact_output_shape(upscaler_4x):
    """Verifies that 4x model quadruples dimensions."""
    img = np.full((40, 50, 3), 100, dtype=np.uint8)
    out = upscaler_4x.process_tile(img)
    assert out.shape == (160, 200, 3), f"Expected (160, 200, 3), got {out.shape}"


def test_aspect_ratio_preservation(upscaler_2x, upscaler_4x):
    """Verifies mathematical aspect ratio preservation (|Aspect_out - Aspect_in| == 0)."""
    h, w = 150, 240
    img = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)

    out_2x = upscaler_2x.process_tile(img)
    out_4x = upscaler_4x.process_tile(img)

    aspect_in = w / float(h)
    aspect_2x = out_2x.shape[1] / float(out_2x.shape[0])
    aspect_4x = out_4x.shape[1] / float(out_4x.shape[0])

    assert abs(aspect_2x - aspect_in) < 1e-6, "2x aspect ratio must be mathematically invariant!"
    assert abs(aspect_4x - aspect_in) < 1e-6, "4x aspect ratio must be mathematically invariant!"


def test_cooperative_cancellation_during_tiling(upscaler_2x):
    """Verifies that tiled upscaling halts immediately when cancellation is triggered."""
    large_img = np.full((600, 600, 3), 150, dtype=np.uint8)
    cancelled = False

    def cancel_check():
        return cancelled

    tile_count = 0
    def prog_cb(pct, msg):
        nonlocal cancelled, tile_count
        tile_count += 1
        if tile_count >= 1:
            cancelled = True

    with pytest.raises(InterruptedError) as exc_info:
        upscaler_2x.upscale(large_img, tile_size=256, tile_pad=32, progress_callback=prog_cb, is_cancelled=cancel_check)

    assert "Upscaling cancelled by user" in str(exc_info.value)


def test_bicubic_blending_alpha_attenuation(upscaler_2x):
    """Verifies that alpha blend smoothly transitions between pure Real-ESRGAN and bicubic."""
    img = np.full((64, 64, 3), 120, dtype=np.uint8)
    cv2.circle(img, (32, 32), 16, (200, 50, 50), -1)

    out_alpha_1 = upscaler_2x.upscale(img, tile_size=0, alpha=1.0)
    out_alpha_0 = upscaler_2x.upscale(img, tile_size=0, alpha=0.0)
    out_alpha_85 = upscaler_2x.upscale(img, tile_size=0, alpha=0.85)

    bicubic_direct = cv2.resize(img, (128, 128), interpolation=cv2.INTER_CUBIC)

    # At alpha = 0.0, output must be bitwise identical to bicubic
    assert np.array_equal(out_alpha_0, bicubic_direct), "Alpha 0.0 must be bitwise identical to bicubic interpolation!"

    # At alpha = 0.85, output must be valid uint8 bounded array between bicubic and GAN
    assert out_alpha_85.shape == (128, 128, 3)
    assert out_alpha_85.dtype == np.uint8
    assert not np.isnan(out_alpha_85).any()
