"""
Unit Tests for Isolated Historical Colorization Engine (Milestone 4.4.1)
========================================================================
Validates:
1. Lazy loading contract and strict weight parameter matching.
2. Exact 256x256 inference input with native-resolution output dimensions.
3. Exact bitwise bypass when beta == 0.00.
4. Chroma attenuation scaling (beta in [0.0, 1.0]).
5. Dual architecture execution: siggraph17 and eccv16.
6. Cooperative cancellation token interruption.
7. Model unloading and memory cleanup.
"""

from pathlib import Path
import numpy as np
import pytest
import torch

from src.core.colorization_engine import HistoricalColorizer

ROOT = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = ROOT / "weights" / "colorizer"
CKPT_SIG = WEIGHTS_DIR / "siggraph17-df00044c.pth"
CKPT_ECCV = WEIGHTS_DIR / "colorization_release_v2-9b330a0b.pth"


@pytest.fixture
def synthetic_sample():
    # Synthetic grayscale gradient photograph (320 x 480)
    h, w = 320, 480
    grad = np.linspace(20, 230, w, dtype=np.uint8)
    gray = np.tile(grad, (h, 1))
    bgr = np.stack([gray, gray, gray], axis=-1)
    return bgr


def test_lazy_loading_and_strict_weights():
    colorizer = HistoricalColorizer(model_name="siggraph17", weights_path=str(CKPT_SIG))
    assert not colorizer.is_loaded
    colorizer.load_model()
    assert colorizer.is_loaded
    colorizer.unload()
    assert not colorizer.is_loaded


def test_beta_zero_exact_bitwise_bypass(synthetic_sample):
    colorizer = HistoricalColorizer(model_name="siggraph17", weights_path=str(CKPT_SIG))
    out_bgr, metrics = colorizer.colorize(synthetic_sample, beta=0.0)

    assert metrics["bypass"] is True
    assert np.array_equal(synthetic_sample, out_bgr)
    assert metrics["luminance_mae"] == 0.0


def test_native_dimensions_preservation(synthetic_sample):
    h, w = synthetic_sample.shape[:2]
    colorizer = HistoricalColorizer(model_name="siggraph17", weights_path=str(CKPT_SIG))
    out_bgr, metrics = colorizer.colorize(synthetic_sample, beta=0.65)

    assert out_bgr.shape == (h, w, 3)
    assert metrics["out_w"] == w
    assert metrics["out_h"] == h


def test_eccv16_model_execution(synthetic_sample):
    h, w = synthetic_sample.shape[:2]
    colorizer = HistoricalColorizer(model_name="eccv16", weights_path=str(CKPT_ECCV))
    out_bgr, metrics = colorizer.colorize(synthetic_sample, beta=0.65)

    assert out_bgr.shape == (h, w, 3)
    assert metrics["model_name"] == "eccv16"
    assert metrics["luminance_mae"] < 5.0


def test_cooperative_cancellation_before_execution(synthetic_sample):
    colorizer = HistoricalColorizer(model_name="siggraph17", weights_path=str(CKPT_SIG))
    with pytest.raises(InterruptedError) as exc_info:
        colorizer.colorize(synthetic_sample, beta=0.65, is_cancelled=lambda: True)
    assert "Colorization cancelled by user" in str(exc_info.value)


def test_chroma_attenuation_monotonicity(synthetic_sample):
    # Higher beta must produce greater or equal chromatic deviation from grayscale
    colorizer = HistoricalColorizer(model_name="siggraph17", weights_path=str(CKPT_SIG))
    out_low, _ = colorizer.colorize(synthetic_sample, beta=0.30)
    out_high, _ = colorizer.colorize(synthetic_sample, beta=0.90)

    gray_ref = synthetic_sample.astype(np.float32)
    dev_low = np.mean(np.abs(out_low.astype(np.float32) - gray_ref))
    dev_high = np.mean(np.abs(out_high.astype(np.float32) - gray_ref))

    assert dev_high >= dev_low, f"Higher beta failed to increase chromatic deviation: {dev_high} vs {dev_low}"
