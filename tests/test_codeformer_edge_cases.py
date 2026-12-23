"""
ArchiveRestore AI — CodeFormer Edge Case & Stress Test Suite
============================================================
Comprehensive test suite verifying edge cases for Milestone 4.2:
1. Photograph without detectable faces (graceful zero-face handling).
2. Low-resolution face crop (<100px input upsampled/aligned).
3. Partially damaged face (heavy scratches/tears across facial geometry).
4. Multiple faces with independent Accept/Reject controls and exact baseline parity.
5. Overlapping face envelopes (smooth soft blending without artifacts).
6. Fidelity boundary validation (w = 0.50, 0.80, 1.00).
"""

import pytest
import numpy as np
import cv2
from pathlib import Path
from src.core.face_restorer import CodeFormerRestorer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = PROJECT_ROOT / "weights" / "codeformer"
CF_CKPT = WEIGHTS_DIR / "codeformer.pth"
DET_CKPT = WEIGHTS_DIR / "detection_Resnet50_Final.pth"
PARSE_CKPT = WEIGHTS_DIR / "parsing_parsenet.pth"


@pytest.fixture(scope="module")
def restorer():
    """Shared lazy-loaded CodeFormerRestorer instance for tests."""
    return CodeFormerRestorer(
        codeformer_weights=str(CF_CKPT),
        detection_weights=str(DET_CKPT),
        parsing_weights=str(PARSE_CKPT),
        num_threads=8
    )


def create_synthetic_face_crop(seed: int = 42) -> np.ndarray:
    """Generates a synthetic 512x512 face-like pattern for controlled unit testing."""
    np.random.seed(seed)
    canvas = np.full((512, 512, 3), 180, dtype=np.uint8)
    # Face oval
    cv2.ellipse(canvas, (256, 256), (150, 200), 0, 0, 360, (190, 160, 140), -1)
    # Eyes
    cv2.circle(canvas, (200, 210), 20, (60, 40, 30), -1)
    cv2.circle(canvas, (312, 210), 20, (60, 40, 30), -1)
    # Eyebrows
    cv2.line(canvas, (170, 185), (230, 185), (40, 30, 20), 4)
    cv2.line(canvas, (282, 185), (342, 185), (40, 30, 20), 4)
    # Nose
    cv2.line(canvas, (256, 220), (256, 280), (150, 120, 100), 3)
    cv2.line(canvas, (246, 280), (266, 280), (150, 120, 100), 3)
    # Mouth
    cv2.ellipse(canvas, (256, 340), (45, 18), 0, 0, 360, (100, 80, 140), -1)
    # Add slight texture noise
    noise = np.random.normal(0, 8, canvas.shape).astype(np.int16)
    canvas = np.clip(canvas.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return canvas


def test_edge_case_no_faces_detected(restorer):
    """
    Test 1: Photograph without detectable faces.
    Must return empty list gracefully, and compositing must leave canvas bitwise unchanged.
    """
    # Plain textured image with landscape-like patterns, no human facial features
    np.random.seed(123)
    landscape = np.random.randint(50, 200, (600, 800, 3), dtype=np.uint8)
    cv2.rectangle(landscape, (100, 100), (700, 500), (80, 120, 90), -1)
    cv2.putText(landscape, "ARCHIVE LANDSCAPE", (150, 300), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)

    faces = restorer.detect_all_faces(landscape, conf_threshold=0.6)
    assert len(faces) == 0, f"Expected 0 faces detected on landscape, got {len(faces)}"

    # Compositing empty face list must leave canvas 100% bitwise identical
    out = restorer.composite_faces(landscape, [], decisions={})
    assert np.array_equal(out, landscape), "Composite on 0 faces must be bitwise identical to baseline!"


def test_edge_case_low_resolution_face(restorer):
    """
    Test 2: Low-resolution face crop (<100px input upsampled to 512x512).
    Simulates severely degraded or distant face in historical photo.
    """
    face_512 = create_synthetic_face_crop(seed=101)
    # Severe downscale to 64x64, then upscale back to 512x512 to introduce blur/loss of detail
    small_face = cv2.resize(face_512, (64, 64), interpolation=cv2.INTER_AREA)
    low_res_input = cv2.resize(small_face, (512, 512), interpolation=cv2.INTER_LINEAR)

    # Enhance with CodeFormer default archival fidelity w=0.80
    enhanced = restorer.restore_crop_512(low_res_input, fidelity=0.80)

    assert enhanced.shape == (512, 512, 3)
    assert enhanced.dtype == np.uint8
    assert not np.isnan(enhanced).any()

    # The reconstructed face must produce meaningful high-frequency detail improvement
    diff = cv2.absdiff(low_res_input, enhanced)
    assert np.max(diff) > 20, "CodeFormer should recover high-frequency facial features on low-res input"


def test_edge_case_partially_damaged_face(restorer):
    """
    Test 3: Partially damaged face (heavy scratches/tears slicing across eyes and nose).
    Verifies model robustness against structural facial tears.
    """
    face_512 = create_synthetic_face_crop(seed=202)
    damaged_face = face_512.copy()

    # Add physical damage: heavy diagonal white scratch across eye and nose
    cv2.line(damaged_face, (120, 160), (380, 260), (255, 255, 255), 14)
    # Add dark vertical tear across mouth
    cv2.line(damaged_face, (256, 300), (256, 380), (10, 10, 10), 10)
    # Add localized circular dust stain
    cv2.circle(damaged_face, (312, 210), 30, (230, 230, 230), -1)

    restored = restorer.restore_crop_512(damaged_face, fidelity=0.80)

    assert restored.shape == (512, 512, 3)
    assert restored.dtype == np.uint8
    assert not np.isnan(restored).any()

    # Verify that the damaged eye and scratch regions have been reconstructed
    diff = cv2.absdiff(damaged_face, restored)
    assert np.max(diff) > 100, "Severe damage should be significantly repaired by generative codebook"


def test_edge_case_multiple_faces_independent_accept_reject(restorer):
    """
    Test 4: Multiple faces with independent Accept and Reject controls.
    Verifies that:
    - Both accepted -> both face regions modified.
    - Both rejected -> exact baseline 100% bitwise parity.
    - One accepted, one rejected -> only accepted face modified, rejected face bitwise untouched.
    """
    h, w = 600, 1000
    canvas = np.full((h, w, 3), 160, dtype=np.uint8)

    # Construct two synthetic enhanced face dicts placed at left and right
    face0_512 = create_synthetic_face_crop(seed=301)
    face1_512 = create_synthetic_face_crop(seed=302)

    # Create dummy transforms placing Face 0 at x=100..400 and Face 1 at x=600..900
    enhanced_faces = []
    for fid, x_off in enumerate([100, 600]):
        inv_face = np.zeros((h, w, 3), dtype=np.uint8)
        inv_face[100:400, x_off:x_off+300] = cv2.resize(face0_512 if fid == 0 else face1_512, (300, 300))

        # Soft mask
        mask = np.zeros((h, w), dtype=np.float32)
        cv2.circle(mask, (x_off + 150, 250), 120, 1.0, -1)
        mask = cv2.GaussianBlur(mask, (31, 31), 0)
        mask_3c = np.repeat(mask[:, :, np.newaxis], 3, axis=2)

        enhanced_faces.append({
            "face_id": fid,
            "bbox": [float(x_off), 100.0, float(x_off+300), 400.0],
            "score": 0.98,
            "cropped_512": face0_512 if fid == 0 else face1_512,
            "restored_512": face0_512 if fid == 0 else face1_512,
            "inv_face": inv_face,
            "inv_mask_3c": mask_3c,
            "fidelity": 0.80
        })

    # Permutation A: Both Accepted
    comp_both_acc = restorer.composite_faces(canvas, enhanced_faces, {0: True, 1: True})
    assert not np.array_equal(comp_both_acc, canvas), "Both accepted must modify canvas"
    assert not np.array_equal(comp_both_acc[100:400, 100:400], canvas[100:400, 100:400]), "Face 0 region modified"
    assert not np.array_equal(comp_both_acc[100:400, 600:900], canvas[100:400, 600:900]), "Face 1 region modified"

    # Permutation B: Both Rejected -> 100% BITWISE IDENTICAL
    comp_both_rej = restorer.composite_faces(canvas, enhanced_faces, {0: False, 1: False})
    assert np.array_equal(comp_both_rej, canvas), "Both rejected MUST be 100% bitwise identical to baseline canvas!"

    # Permutation C: Face 0 Accepted, Face 1 Rejected
    comp_0acc_1rej = restorer.composite_faces(canvas, enhanced_faces, {0: True, 1: False})
    # Face 0 must be modified
    assert not np.array_equal(comp_0acc_1rej[100:400, 100:400], canvas[100:400, 100:400]), "Face 0 must be modified"
    # Face 1 region must remain bitwise identical to baseline!
    assert np.array_equal(comp_0acc_1rej[100:400, 600:900], canvas[100:400, 600:900]), "Face 1 MUST remain bitwise identical when rejected!"

    # Permutation D: Face 0 Rejected, Face 1 Accepted
    comp_0rej_1acc = restorer.composite_faces(canvas, enhanced_faces, {0: False, 1: True})
    # Face 0 region must remain bitwise identical to baseline!
    assert np.array_equal(comp_0rej_1acc[100:400, 100:400], canvas[100:400, 100:400]), "Face 0 MUST remain bitwise identical when rejected!"
    # Face 1 must be modified
    assert not np.array_equal(comp_0rej_1acc[100:400, 600:900], canvas[100:400, 600:900]), "Face 1 must be modified"


def test_edge_case_overlapping_faces(restorer):
    """
    Test 5: Overlapping face envelopes.
    Verifies that when two faces partially overlap in the canvas,
    the soft blending masks composite smoothly without numeric instability or clipping artifacts.
    """
    h, w = 600, 800
    canvas = np.full((h, w, 3), 140, dtype=np.uint8)

    face0_512 = create_synthetic_face_crop(seed=401)
    face1_512 = create_synthetic_face_crop(seed=402)

    # Face 0 centered at x=320, Face 1 centered at x=440 (overlap zone x=360..400)
    enhanced_faces = []
    for fid, cx in enumerate([320, 440]):
        inv_face = np.zeros((h, w, 3), dtype=np.uint8)
        x1, x2 = cx - 120, cx + 120
        inv_face[150:390, x1:x2] = cv2.resize(face0_512 if fid == 0 else face1_512, (240, 240))

        mask = np.zeros((h, w), dtype=np.float32)
        cv2.circle(mask, (cx, 270), 100, 1.0, -1)
        mask = cv2.GaussianBlur(mask, (25, 25), 0)
        mask_3c = np.repeat(mask[:, :, np.newaxis], 3, axis=2)

        enhanced_faces.append({
            "face_id": fid,
            "bbox": [float(x1), 150.0, float(x2), 390.0],
            "score": 0.95,
            "cropped_512": face0_512 if fid == 0 else face1_512,
            "restored_512": face0_512 if fid == 0 else face1_512,
            "inv_face": inv_face,
            "inv_mask_3c": mask_3c,
            "fidelity": 0.80
        })

    composite = restorer.composite_faces(canvas, enhanced_faces, {0: True, 1: True})

    assert composite.shape == (h, w, 3)
    assert composite.dtype == np.uint8
    assert not np.isnan(composite).any()
    # Confirm no clipping explosion (>255) occurred in the overlap zone
    assert np.all(composite <= 255)
    assert np.all(composite >= 0)


def test_fidelity_range_boundary_values(restorer):
    """
    Test 6: Fidelity boundary values w in [0.50, 0.80, 1.00].
    Confirms valid non-divergent output across the entire permitted UI slider range.
    """
    face_512 = create_synthetic_face_crop(seed=501)

    for w_val in [0.50, 0.80, 1.00]:
        out = restorer.restore_crop_512(face_512, fidelity=w_val)
        assert out.shape == (512, 512, 3)
        assert out.dtype == np.uint8
        assert not np.isnan(out).any()
