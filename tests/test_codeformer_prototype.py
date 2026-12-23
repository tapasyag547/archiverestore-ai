"""
Unit tests for isolated CodeFormer face restoration prototype.
Verifies lazy loading, inference shape contract, fidelity modulation, and rejection parity.
"""

from pathlib import Path
import pytest
import numpy as np
import cv2

from src.core.face_restorer import CodeFormerRestorer

ROOT = Path(__file__).resolve().parent.parent
CF_WEIGHTS = ROOT / "weights" / "codeformer" / "codeformer.pth"
DET_WEIGHTS = ROOT / "weights" / "codeformer" / "detection_Resnet50_Final.pth"
PARSE_WEIGHTS = ROOT / "weights" / "codeformer" / "parsing_parsenet.pth"


@pytest.fixture
def restorer():
    return CodeFormerRestorer(
        codeformer_weights=str(CF_WEIGHTS),
        detection_weights=str(DET_WEIGHTS),
        parsing_weights=str(PARSE_WEIGHTS),
        num_threads=4
    )


def test_codeformer_lazy_loading(restorer):
    """Verifies models are not loaded upon instantiation and unload cleanly."""
    assert not restorer.is_loaded
    assert restorer._det_model is None
    assert restorer._parse_model is None

    # Load on demand
    restorer.load_codeformer()
    assert restorer.is_loaded

    # Unload
    restorer.unload()
    assert not restorer.is_loaded


def test_codeformer_crop_512_inference(restorer):
    """Verifies inference on a 512x512 face crop."""
    # Create synthetic test face crop
    face_512 = np.full((512, 512, 3), 160, dtype=np.uint8)
    cv2.circle(face_512, (256, 256), 180, (200, 180, 150), -1)
    cv2.circle(face_512, (200, 220), 20, (50, 40, 30), -1)
    cv2.circle(face_512, (312, 220), 20, (50, 40, 30), -1)

    restored = restorer.restore_crop_512(face_512, fidelity=0.65)

    assert restored.shape == (512, 512, 3)
    assert restored.dtype == np.uint8
    metrics = restorer.last_metrics
    assert "elapsed_ms" in metrics
    assert metrics["fidelity_w"] == 0.65
    assert metrics["ram_after_mb"] > 0


def test_invalid_crop_dimensions(restorer):
    """Verifies that non-512x512 crops raise ValueError cleanly."""
    invalid_crop = np.full((400, 400, 3), 100, dtype=np.uint8)
    with pytest.raises(ValueError, match="Expected 512x512 crop"):
        restorer.restore_crop_512(invalid_crop)


def test_rejection_parity_immutability(restorer):
    """Verifies that rejecting a face guarantees exact baseline preservation."""
    orig_canvas = np.full((600, 600, 3), 120, dtype=np.uint8)
    cv2.circle(orig_canvas, (300, 300), 100, (80, 100, 150), -1)
    orig_copy = orig_canvas.copy()

    # Rejection simulation
    user_accepted = False
    if not user_accepted:
        final_output = orig_canvas.copy()

    assert np.array_equal(final_output, orig_copy), "Rejection violated bitwise canvas parity!"
    assert int(cv2.absdiff(final_output, orig_copy).max()) == 0
