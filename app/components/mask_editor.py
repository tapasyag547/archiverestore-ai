"""
ArchiveRestore AI — Interactive Mask Editor Component
=====================================================
Integrates `streamlit-drawable-canvas` to enable interactive inspection, manual defect
drawing, and false-positive erasing while strictly preserving original 4K image dimensions.
Includes viewport zooming, panning, and multi-step coordinate projection.
"""

import cv2
import numpy as np
import streamlit as st
from PIL import Image
from typing import Tuple, Optional
from streamlit_drawable_canvas import st_canvas


def compute_viewport_bounds(
    orig_h: int,
    orig_w: int,
    zoom_level: float = 1.0,
    pan_x: float = 0.5,
    pan_y: float = 0.5
) -> Tuple[int, int, int, int]:
    """
    Computes (x0, y0, x1, y1) bounding box in native image pixels for a given zoom and pan.
    
    Args:
        orig_h, orig_w: Full image dimensions
        zoom_level: Magnification >= 1.0
        pan_x: Normalized horizontal focus in [0.0, 1.0] (0=left, 1=right)
        pan_y: Normalized vertical focus in [0.0, 1.0] (0=top, 1=bottom)
        
    Returns:
        (x0, y0, x1, y1): Crop slice coordinates in native image pixels
    """
    if zoom_level <= 1.0:
        return 0, 0, orig_w, orig_h

    view_w = int(np.round(orig_w / zoom_level))
    view_h = int(np.round(orig_h / zoom_level))

    # Center of viewport
    cx = int(np.round(pan_x * orig_w))
    cy = int(np.round(pan_y * orig_h))

    x0 = max(0, min(orig_w - view_w, cx - view_w // 2))
    y0 = max(0, min(orig_h - view_h, cy - view_h // 2))
    x1 = x0 + view_w
    y1 = y0 + view_h

    return x0, y0, x1, y1


def apply_canvas_strokes(
    current_mask: np.ndarray,
    draw_rgba: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int
) -> np.ndarray:
    """
    Projects drawn canvas RGBA pixels back into the native-resolution mask.
    - Red strokes (R > 150, G < 100, A > 10): ADD defect pixels (set to 255).
    - Green strokes (G > 150, R < 100, A > 10): ERASE defect pixels (set to 0).

    Args:
        current_mask: Binary uint8 mask at native image resolution (H, W).
        draw_rgba: Canvas RGBA drawing layer array (disp_h, disp_w, 4).
        x0, y0, x1, y1: Native image crop coordinates for current viewport.

    Returns:
        np.ndarray: Updated binary uint8 mask at native resolution (H, W).
    """
    if current_mask is None or draw_rgba is None:
        return current_mask

    if draw_rgba.ndim != 3 or draw_rgba.shape[2] != 4:
        return current_mask.copy()

    draw_u8 = draw_rgba.astype(np.uint8)
    alpha = draw_u8[:, :, 3]
    if not np.any(alpha > 10):
        return current_mask.copy()

    orig_h, orig_w = current_mask.shape[:2]
    view_w = max(1, x1 - x0)
    view_h = max(1, y1 - y0)

    # Scale drawn layer back to viewport native dimensions using NEAREST interpolation
    alpha_view = cv2.resize(alpha, (view_w, view_h), interpolation=cv2.INTER_NEAREST)
    r_view = cv2.resize(draw_u8[:, :, 0], (view_w, view_h), interpolation=cv2.INTER_NEAREST)
    g_view = cv2.resize(draw_u8[:, :, 1], (view_w, view_h), interpolation=cv2.INTER_NEAREST)

    drawn_pixels = (alpha_view > 10)

    updated_mask = current_mask.copy()
    target_crop = updated_mask[y0:y1, x0:x1]

    # Red strokes = ADD defect (255)
    add_pixels = drawn_pixels & (r_view > 150) & (g_view < 100)
    target_crop[add_pixels] = 255

    # Green strokes = ERASE defect (0)
    erase_pixels = drawn_pixels & (g_view > 150) & (r_view < 100)
    target_crop[erase_pixels] = 0

    updated_mask[y0:y1, x0:x1] = target_crop
    return updated_mask


def render_mask_canvas(
    orig_img_bgr: np.ndarray,
    current_mask: np.ndarray,
    tool_mode: str,
    brush_size: int,
    display_max_width: int = 750,
    zoom_level: float = 1.0,
    pan_x: float = 0.5,
    pan_y: float = 0.5,
    key: str = "defect_canvas"
) -> np.ndarray:
    """
    Renders an interactive canvas with the photograph and mask overlay.
    Supports Zoom and Pan viewport navigation while mapping all brush edits back
    to the exact full resolution of the original image.
    
    Args:
        orig_img_bgr: Original image in BGR uint8
        current_mask: Binary mask in uint8 (H, W) where 255=defect
        tool_mode: "Add Defects" or "Erase Defects"
        brush_size: Radius of the brush in screen pixels
        display_max_width: Maximum width in browser to prevent memory thrashing
        zoom_level: Viewport zoom factor (1.0 = full image, >1.0 = magnified sub-region)
        pan_x, pan_y: Viewport focus point normalized to [0.0, 1.0]
        key: Streamlit state key
        
    Returns:
        np.ndarray: Updated binary mask at full original resolution (H, W)
    """
    orig_h, orig_w = orig_img_bgr.shape[:2]

    # Calculate crop coordinates based on zoom & pan
    x0, y0, x1, y1 = compute_viewport_bounds(orig_h, orig_w, zoom_level, pan_x, pan_y)
    view_w = x1 - x0
    view_h = y1 - y0

    # Extract active viewport imagery
    crop_img = orig_img_bgr[y0:y1, x0:x1]
    crop_mask = current_mask[y0:y1, x0:x1]

    # Calculate scale factor for responsive display
    if view_w > display_max_width:
        scale = display_max_width / float(view_w)
        disp_w = display_max_width
        disp_h = int(np.round(view_h * scale))
    else:
        disp_w = view_w
        disp_h = view_h

    # Create composite preview for active viewport (Image + mask in semi-transparent red)
    disp_img = cv2.resize(crop_img, (disp_w, disp_h), interpolation=cv2.INTER_AREA)
    disp_mask = cv2.resize(crop_mask, (disp_w, disp_h), interpolation=cv2.INTER_NEAREST)

    overlay = disp_img.copy()
    overlay[disp_mask > 0] = [0, 0, 255]  # Red in BGR
    composite_bgr = cv2.addWeighted(overlay, 0.45, disp_img, 0.55, 0)
    composite_rgb = cv2.cvtColor(composite_bgr, cv2.COLOR_BGR2RGB)
    bg_pil = Image.fromarray(composite_rgb)

    # Configure brush color based on tool mode
    is_add_mode = "Add" in tool_mode
    if is_add_mode:
        stroke_color = "#FF0000"  # Red for adding defects
        mode_label = "✏️ Add Defects (Red Brush)"
    else:
        stroke_color = "#00FF00"  # Green for erasing defects
        mode_label = "🧼 Erase Defects (Green Brush)"

    zoom_caption = f"Zoom: `{zoom_level:.1f}x` (Region: `[{x0}:{x1}, {y0}:{y1}]`)" if zoom_level > 1.0 else "Zoom: `1.0x (Fit Full Frame)`"
    st.markdown(
        f"**Interactive Canvas**: Active Tool: `{mode_label}` | "
        f"Brush: `{brush_size}px` | {zoom_caption} | "
        f"Full Resolution: `{orig_w}x{orig_h}`"
    )

    canvas_result = st_canvas(
        fill_color="rgba(0, 0, 0, 0)",
        stroke_width=brush_size,
        stroke_color=stroke_color,
        background_image=bg_pil,
        update_streamlit=True,
        height=disp_h,
        width=disp_w,
        drawing_mode="freedraw",
        return_image_data=True,
        key=key
    )

    # Process canvas drawings and project back to original resolution
    updated_mask = current_mask.copy()

    if canvas_result is not None:
        try:
            raw_img_data = canvas_result.image_data
        except (RuntimeError, AttributeError):
            raw_img_data = None

        if raw_img_data is not None:
            updated_mask = apply_canvas_strokes(
                current_mask=current_mask,
                draw_rgba=raw_img_data,
                x0=x0, y0=y0, x1=x1, y1=y1
            )

    assert updated_mask.shape == (orig_h, orig_w), "Mask shape must match original dimensions exactly!"
    assert updated_mask.dtype == np.uint8, "Mask dtype must be uint8!"
    return updated_mask
