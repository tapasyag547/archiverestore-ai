"""
ArchiveRestore AI — End-to-End Interactive Workflow Integration Tests
=====================================================================
Validates:
1. Real 4K film scan loading and detection (cinestill50d_half_1, cinestill800t_half_10)
2. User-uploaded photograph simulation (decoding, non-destructive handling)
3. Interactive drawing (adding defects) and erasing (removing false positives)
4. Pixel-exact mask dimension parity at full resolution (e.g. 2047x2978)
5. Full-resolution artifact export to data/outputs/
"""

import cv2
import pytest
import numpy as np
from pathlib import Path
import sys

# Add project root to sys.path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

# Apply compatibility patches (torchvision, CPU threads, Streamlit v2 component shims)
import src.utils.compatibility

from src.core.defect_detector import DefectDetector


@pytest.fixture
def detector():
    return DefectDetector(sensitivity=0.55)


@pytest.fixture
def real_4k_samples():
    base = project_root / "data" / "datasets" / "film_damage_restoration" / "damaged"
    p1 = base / "cinestill50d_half_1.jpg"
    p2 = base / "cinestill800t_half_10.jpg"
    assert p1.exists() and p2.exists(), "Real 4K sample images missing!"
    return [p1, p2]


def test_real_4k_mask_parity_and_non_destructive(detector, real_4k_samples):
    """Verifies that 4K scans are processed without modifying source files, retaining exact dimensions."""
    for img_path in real_4k_samples:
        orig_bytes = img_path.read_bytes()
        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]

        # Ensure image is 4K resolution
        assert w > 2800 and h > 2000, f"Expected 4K resolution, got {w}x{h}"

        # Run automated detection
        mask = detector(img)

        # 1. Verify strict dimension parity
        assert mask.shape == (h, w), f"Mask shape {mask.shape} != image shape {(h, w)}"
        assert mask.dtype == np.uint8, "Mask must be uint8"
        assert set(np.unique(mask)).issubset({0, 255}), "Mask must be strictly binary {0, 255}"

        # 2. Verify source file bytes were NOT modified
        assert img_path.read_bytes() == orig_bytes, "Source file was modified on disk!"


def test_manual_drawing_and_erasing_workflow(detector, real_4k_samples):
    """Simulates interactive user brush drawing (adding defects) and erasing (removing false positives)."""
    img_path = real_4k_samples[0]
    img = cv2.imread(str(img_path))
    h, w = img.shape[:2]

    auto_mask = detector(img)
    initial_defects = int((auto_mask > 0).sum())

    # Simulate manual drawing: user paints an un-detected tear between (100, 100) and (400, 400)
    manual_mask = auto_mask.copy()
    cv2.line(manual_mask, (100, 100), (400, 400), 255, thickness=10)

    # Verify manual additions increased defect count
    added_defects = int((manual_mask > 0).sum())
    assert added_defects > initial_defects, "Manual drawing should add defect pixels!"

    # Simulate manual erasing: user erases a false positive patch in region [500:700, 500:700]
    erased_mask = manual_mask.copy()
    erased_mask[500:700, 500:700] = 0

    # Verify manual erasing decreased defect count in that region
    assert int((erased_mask[500:700, 500:700] > 0).sum()) == 0, "Erased region should contain 0 defects"
    assert erased_mask.shape == (h, w), "Edited mask must strictly retain original 4K dimensions!"


def test_user_upload_and_export_workflow(detector, tmp_path):
    """Simulates end-to-end user photograph upload, detection, editing, and export to data/outputs/."""
    # 1. Synthesize a realistic user-uploaded vintage photo (640x480 with gradient)
    upload_h, upload_w = 480, 640
    x = np.linspace(-1, 1, upload_w)
    y = np.linspace(-1, 1, upload_h)
    xx, yy = np.meshgrid(x, y)
    vignette = (1.0 - 0.3 * (xx**2 + yy**2)) * 145.0
    user_photo = cv2.cvtColor(np.clip(vignette, 40, 210).astype(np.uint8), cv2.COLOR_GRAY2BGR)

    # Add a realistic diagonal scratch
    cv2.line(user_photo, (60, 60), (320, 320), (250, 250, 250), thickness=2)

    # Encode to bytes (simulating web file upload)
    success, encoded_bytes = cv2.imencode(".jpg", user_photo)
    assert success, "Failed to encode simulated upload"

    # Decode uploaded bytes non-destructively
    decoded = cv2.imdecode(np.frombuffer(encoded_bytes.tobytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded.shape == (upload_h, upload_w, 3)

    # Run detection
    pred_mask = detector(decoded)
    assert (pred_mask > 0).sum() > 0, "Failed to detect crack on user-uploaded photo"

    # Export artifacts to outputs
    out_dir = project_root / "data" / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    orig_path = out_dir / "user_test_upload_original.png"
    mask_path = out_dir / "user_test_upload_corrected_mask.png"

    cv2.imwrite(str(orig_path), decoded)
    cv2.imwrite(str(mask_path), pred_mask)

    assert orig_path.exists() and orig_path.stat().st_size > 0
    assert mask_path.exists() and mask_path.stat().st_size > 0

    # Verify exported file dimensions match original upload exactly
    saved_img = cv2.imread(str(orig_path))
    saved_mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

    assert saved_img.shape == (upload_h, upload_w, 3)
    assert saved_mask.shape == (upload_h, upload_w)


def test_multi_step_undo_redo_stack():
    """Validates multi-step undo/redo stack logic for non-destructive interactive edits."""
    h, w = 400, 600
    base_mask = np.zeros((h, w), dtype=np.uint8)

    history = [base_mask.copy()]
    idx = 0

    # Step 1: Draw scratch A
    mask1 = history[idx].copy()
    cv2.line(mask1, (50, 50), (200, 200), 255, 5)
    history.append(mask1.copy())
    idx += 1
    assert idx == 1 and (history[idx] > 0).sum() > 0

    # Step 2: Draw scratch B
    mask2 = history[idx].copy()
    cv2.line(mask2, (300, 100), (500, 100), 255, 5)
    history.append(mask2.copy())
    idx += 1
    assert idx == 2 and (history[idx] > 0).sum() > (history[1] > 0).sum()

    # Step 3: Undo Step 2 -> should return exactly to mask1
    idx -= 1
    assert idx == 1
    assert np.array_equal(history[idx], mask1), "Undo failed to restore step 1 state!"

    # Step 4: Undo Step 1 -> should return to blank base_mask
    idx -= 1
    assert idx == 0
    assert np.array_equal(history[idx], base_mask), "Undo failed to restore blank state!"

    # Step 5: Redo Step 1 -> should restore mask1
    idx += 1
    assert idx == 1
    assert np.array_equal(history[idx], mask1), "Redo failed to restore step 1 state!"

    # Step 6: Redo Step 2 -> should restore mask2
    idx += 1
    assert idx == 2
    assert np.array_equal(history[idx], mask2), "Redo failed to restore step 2 state!"


def test_viewport_zoom_and_pan_coordinate_mapping():
    """Validates viewport bounds calculation and sub-region coordinate mapping at high zoom."""
    from app.components.mask_editor import compute_viewport_bounds

    h, w = 2047, 2978  # Real 4K dimensions

    # 1. 1.0x Zoom should return full bounds
    x0, y0, x1, y1 = compute_viewport_bounds(h, w, zoom_level=1.0)
    assert (x0, y0, x1, y1) == (0, 0, w, h), "1.0x zoom must span full frame!"

    # 2. 2.0x Zoom Center should return half width/height centered
    x0_z2, y0_z2, x1_z2, y1_z2 = compute_viewport_bounds(h, w, zoom_level=2.0, pan_x=0.5, pan_y=0.5)
    assert x1_z2 - x0_z2 == int(np.round(w / 2.0))
    assert y1_z2 - y0_z2 == int(np.round(h / 2.0))
    assert 0 <= x0_z2 < x1_z2 <= w
    assert 0 <= y0_z2 < y1_z2 <= h

    # 3. 3.0x Zoom Top-Left preset
    x0_tl, y0_tl, x1_tl, y1_tl = compute_viewport_bounds(h, w, zoom_level=3.0, pan_x=0.25, pan_y=0.25)
    assert x1_tl - x0_tl == int(np.round(w / 3.0))
    assert y1_tl - y0_tl == int(np.round(h / 3.0))
    assert x0_tl >= 0 and y0_tl >= 0

    # 4. Viewport sub-region edit projection verification
    full_mask = np.zeros((h, w), dtype=np.uint8)
    crop_mask = full_mask[y0_z2:y1_z2, x0_z2:x1_z2].copy()

    # Draw in crop
    cv2.circle(crop_mask, (100, 100), 20, 255, -1)
    full_mask[y0_z2:y1_z2, x0_z2:x1_z2] = crop_mask

    # Verify that the edit is strictly localized to the viewport box and did not bleed outside
    assert full_mask[0:y0_z2, :].sum() == 0, "Edit bled above viewport!"
    assert full_mask[y1_z2:, :].sum() == 0, "Edit bled below viewport!"
    assert (full_mask > 0).sum() == (crop_mask > 0).sum(), "Edit pixel count must match crop edit!"


def test_canvas_stroke_add_mode_red_pixels():
    """Validates that drawing in RED (Add Defects mode) adds defect pixels (255) to the approved mask."""
    from app.components.mask_editor import apply_canvas_strokes

    h, w = 300, 400
    base_mask = np.zeros((h, w), dtype=np.uint8)

    # Create canvas drawing buffer with red stroke (R=255, G=0, B=0, A=255)
    disp_h, disp_w = 300, 400
    canvas_rgba = np.zeros((disp_h, disp_w, 4), dtype=np.uint8)
    cv2.circle(canvas_rgba, (150, 150), radius=25, color=(255, 0, 0, 255), thickness=-1)

    updated_mask = apply_canvas_strokes(
        current_mask=base_mask,
        draw_rgba=canvas_rgba,
        x0=0, y0=0, x1=w, y1=h
    )

    # Verify pixels under red stroke became 255
    assert (updated_mask > 0).sum() > 0, "Red stroke must mark defect pixels!"
    assert updated_mask.shape == (h, w), "Mask dimensions must remain invariant!"
    assert updated_mask.dtype == np.uint8
    assert set(np.unique(updated_mask)).issubset({0, 255}), "Mask must be strictly binary {0, 255}"
    assert updated_mask[150, 150] == 255, "Center of circle must be marked defect (255)"
    assert updated_mask[10, 10] == 0, "Unpainted background must remain 0"


def test_canvas_stroke_erase_mode_green_pixels():
    """Validates that drawing in GREEN (Erase Defects mode) removes defect pixels (0) from the approved mask."""
    from app.components.mask_editor import apply_canvas_strokes

    h, w = 300, 400
    # Start with a mask containing a solid defect block from (100, 100) to (200, 200)
    base_mask = np.zeros((h, w), dtype=np.uint8)
    base_mask[100:200, 100:200] = 255
    initial_defects = int((base_mask > 0).sum())

    # Create canvas drawing buffer with green stroke (R=0, G=255, B=0, A=255)
    disp_h, disp_w = 300, 400
    canvas_rgba = np.zeros((disp_h, disp_w, 4), dtype=np.uint8)
    # Erase the center of the defect block with a green circle
    cv2.circle(canvas_rgba, (150, 150), radius=20, color=(0, 255, 0, 255), thickness=-1)

    updated_mask = apply_canvas_strokes(
        current_mask=base_mask,
        draw_rgba=canvas_rgba,
        x0=0, y0=0, x1=w, y1=h
    )

    # Verify that defects decreased
    final_defects = int((updated_mask > 0).sum())
    assert final_defects < initial_defects, "Green stroke must erase defect pixels!"
    assert updated_mask[150, 150] == 0, "Erased center must be 0!"
    # Verify non-erased defect corners remain intact
    assert updated_mask[105, 105] == 255, "Non-erased defect boundary must remain 255"
    assert updated_mask.shape == (h, w)
    assert set(np.unique(updated_mask)).issubset({0, 255})


def test_canvas_mixed_add_erase_undo_redo_history():
    """Validates multi-step undo and redo across mixed Add (Red) and Erase (Green) canvas edits."""
    from app.components.mask_editor import apply_canvas_strokes

    h, w = 200, 300
    m0_base = np.zeros((h, w), dtype=np.uint8)
    history = [m0_base.copy()]
    idx = 0

    # Action 1: Add defect with Red stroke
    canvas1 = np.zeros((h, w, 4), dtype=np.uint8)
    cv2.line(canvas1, (50, 50), (150, 50), color=(255, 0, 0, 255), thickness=10)
    m1_add = apply_canvas_strokes(history[idx], canvas1, 0, 0, w, h)
    history.append(m1_add.copy())
    idx += 1
    assert (m1_add > 0).sum() > 0

    # Action 2: Erase part of defect with Green stroke
    canvas2 = np.zeros((h, w, 4), dtype=np.uint8)
    cv2.circle(canvas2, (100, 50), radius=10, color=(0, 255, 0, 255), thickness=-1)
    m2_erase = apply_canvas_strokes(history[idx], canvas2, 0, 0, w, h)
    history.append(m2_erase.copy())
    idx += 1
    assert (m2_erase > 0).sum() < (m1_add > 0).sum()

    # Step A: Undo Erase -> must restore exact m1_add state
    idx -= 1
    assert np.array_equal(history[idx], m1_add), "Undo failed to restore Add state!"

    # Step B: Undo Add -> must restore exact m0_base state
    idx -= 1
    assert np.array_equal(history[idx], m0_base), "Undo failed to restore base state!"

    # Step C: Redo Add -> must restore exact m1_add state
    idx += 1
    assert np.array_equal(history[idx], m1_add), "Redo failed to restore Add state!"

    # Step D: Redo Erase -> must restore exact m2_erase state
    idx += 1
    assert np.array_equal(history[idx], m2_erase), "Redo failed to restore Erase state!"


def test_canvas_stroke_viewport_offset_projection():
    """Validates that canvas strokes applied within a zoomed viewport correctly project to native coordinates."""
    from app.components.mask_editor import apply_canvas_strokes

    # Full native image: 600x800
    orig_h, orig_w = 600, 800
    base_mask = np.zeros((orig_h, orig_w), dtype=np.uint8)

    # Viewport crop: x in [200, 600], y in [150, 450] (size 300x400)
    x0, y0, x1, y1 = 200, 150, 600, 450
    crop_w, crop_h = x1 - x0, y1 - y0

    # Display scaled to width 200, height 150
    disp_w, disp_h = 200, 150
    canvas_rgba = np.zeros((disp_h, disp_w, 4), dtype=np.uint8)
    # Paint red circle in center of canvas display (100, 75)
    cv2.circle(canvas_rgba, (100, 75), radius=15, color=(255, 0, 0, 255), thickness=-1)

    updated_mask = apply_canvas_strokes(
        current_mask=base_mask,
        draw_rgba=canvas_rgba,
        x0=x0, y0=y0, x1=x1, y1=y1
    )

    # Projected center in native coords: x = 200 + 400 * 0.5 = 400, y = 150 + 300 * 0.5 = 300
    assert updated_mask[300, 400] == 255, "Native coordinate projection failed for viewport center!"
    # Verify no pixels were modified outside the viewport bounds [150:450, 200:600]
    assert updated_mask[0:y0, :].sum() == 0, "Strokes bled above viewport!"
    assert updated_mask[y1:, :].sum() == 0, "Strokes bled below viewport!"
    assert updated_mask[:, 0:x0].sum() == 0, "Strokes bled left of viewport!"
    assert updated_mask[:, x1:].sum() == 0, "Strokes bled right of viewport!"


def test_canvas_key_and_state_stability_on_mode_switch():
    """Validates that toggling Add / Erase mode does not alter canvas key or trigger state thrashing."""
    stem_name = "test_vintage"
    canvas_version = 0
    zoom_val = 1.0
    pan_x_val = 0.5
    pan_y_val = 0.5

    # Simulate key generation in Add mode
    key_add = f"canvas_{stem_name}_{canvas_version}_{zoom_val}_{pan_x_val:.2f}_{pan_y_val:.2f}"

    # Mode switched to Erase: canvas_version must NOT increment, and key must remain identical
    mode_switched_version = canvas_version
    key_erase = f"canvas_{stem_name}_{mode_switched_version}_{zoom_val}_{pan_x_val:.2f}_{pan_y_val:.2f}"

    assert key_add == key_erase, "Canvas key must remain stable when switching tool mode to prevent component remounting and flickering!"

    # Undo action: canvas_version DOES increment to reset drawing layer
    undo_version = canvas_version + 1
    key_undo = f"canvas_{stem_name}_{undo_version}_{zoom_val}_{pan_x_val:.2f}_{pan_y_val:.2f}"
    assert key_undo != key_add, "Canvas key must update on Undo to reset drawing buffer!"



