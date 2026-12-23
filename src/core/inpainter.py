"""
ArchiveRestore AI — Deep Inpainting Engine (LaMa / Fast Fourier Convolutions)
=============================================================================
Modular, CPU-first, isolated deep inpainting engine leveraging pre-trained
TorchScript big-lama weights. Features lazy weight loading, strict bitwise
unmasked pixel preservation, modulo-8 reflection padding, and seamless
sparse tiled inpainting with raised cosine boundary feathering.
"""

import os
import gc
import sys
import time
import logging
from pathlib import Path
from typing import Dict, Any, Tuple, Optional, Callable, List

import cv2
import numpy as np
import torch

from src.core.base_engine import BaseEngine

logger = logging.getLogger("ArchiveRestore.Inpainter")


def compute_raised_cosine_window(height: int, width: int, overlap: int) -> np.ndarray:
    """
    Computes a 2D separable raised cosine (Hanning-like) blend window
    for seamless feathering across overlapping tile boundaries.
    """
    if overlap <= 0:
        return np.ones((height, width), dtype=np.float32)

    def ramp(length: int, edge: int) -> np.ndarray:
        w = np.ones(length, dtype=np.float32)
        if edge * 2 >= length:
            edge = length // 2
        if edge > 0:
            ramp_up = 0.5 * (1.0 - np.cos(np.linspace(0, np.pi, edge, endpoint=False)))
            w[:edge] = ramp_up
            w[-edge:] = ramp_up[::-1]
        return w

    wx = ramp(width, overlap)
    wy = ramp(height, overlap)
    return np.outer(wy, wx).astype(np.float32)


class LaMaInpainter(BaseEngine):
    """
    Independent deep inpainting engine wrapping the big-lama TorchScript checkpoint.
    Preserves existing defect detection/masking pipelines and strictly enforces
    non-destructive restoration on unmasked pixels.
    """

    def __init__(
        self,
        weights_path: Optional[str] = None,
        enabled: bool = True,
        num_threads: int = 8
    ):
        super().__init__(name="LaMaInpainter", enabled=enabled)
        project_root = Path(__file__).resolve().parent.parent.parent
        self.weights_path = Path(weights_path) if weights_path else project_root / "weights" / "lama" / "big-lama.pt"
        self.num_threads = num_threads
        self.model = None
        self._is_loaded = False

    @property
    def is_loaded(self) -> bool:
        """Returns True if the TorchScript checkpoint is loaded in memory."""
        return self._is_loaded and self.model is not None

    def load_model(self):
        """Lazily loads the TorchScript checkpoint onto CPU."""
        if self.is_loaded:
            return

        if not self.weights_path.exists():
            raise FileNotFoundError(
                f"LaMa checkpoint not found at: {self.weights_path}. "
                f"Please ensure big-lama.pt has been acquired."
            )

        self.logger.info(f"Loading LaMa TorchScript model from: {self.weights_path}...")
        t0 = time.perf_counter()

        # Configure CPU thread limits to prevent thread thrashing
        avail_cores = os.cpu_count() or 4
        safe_threads = min(self.num_threads, avail_cores)
        torch.set_num_threads(safe_threads)

        # Load TorchScript model
        self.model = torch.jit.load(str(self.weights_path), map_location="cpu")
        self.model.eval()
        self._is_loaded = True

        elapsed = (time.perf_counter() - t0) * 1000
        ram_mb = self.get_current_ram_mb()
        self.logger.info(f"LaMa loaded successfully in {elapsed:.1f} ms | Working RAM: {ram_mb:.1f} MB (threads={safe_threads})")

    def unload(self):
        """Purges model weights from memory and invokes garbage collection."""
        if self.model is not None:
            self.logger.info("Unloading LaMa model and clearing CPU buffers...")
            del self.model
            self.model = None
            self._is_loaded = False
            gc.collect()
            if hasattr(torch, "cpu") and hasattr(torch.cpu, "empty_cache"):
                torch.cpu.empty_cache()
            self.logger.info(f"Model unloaded. Current RAM: {self.get_current_ram_mb():.1f} MB")

    def _pad_modulo_8(self, img_rgb: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray, int, int]:
        """Pads height and width to multiples of 8 using reflection padding."""
        h, w = img_rgb.shape[:2]
        pad_h = (8 - (h % 8)) % 8
        pad_w = (8 - (w % 8)) % 8

        if pad_h > 0 or pad_w > 0:
            padded_img = cv2.copyMakeBorder(img_rgb, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT)
            padded_mask = cv2.copyMakeBorder(mask, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT)
            return padded_img, padded_mask, pad_h, pad_w
        return img_rgb, mask, 0, 0

    def _inpaint_tensor_patch(self, patch_rgb: np.ndarray, patch_mask: np.ndarray) -> np.ndarray:
        """
        Executes a single forward pass through LaMa for a small patch/tile.
        Expects RGB uint8 image and binary uint8 mask (0 or 255).
        Returns RGB uint8 inpainted patch.
        """
        self.load_model()

        pad_img, pad_mask, pad_h, pad_w = self._pad_modulo_8(patch_rgb, patch_mask)
        h_pad, w_pad = pad_img.shape[:2]

        # Prepare image [1, 3, H, W] and mask [1, 1, H, W]
        img_t = torch.from_numpy(pad_img).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        mask_t = (torch.from_numpy(pad_mask).unsqueeze(0).unsqueeze(0) > 0).float()

        with torch.inference_mode():
            # big-lama.pt JITWrapper forward signature: (image: Tensor, mask: Tensor) -> Tensor
            output_t = self.model(img_t, mask_t)

        out_rgb = output_t[0].permute(1, 2, 0).cpu().numpy()
        out_rgb = np.clip(out_rgb * 255.0, 0, 255).astype(np.uint8)

        # Crop out padding
        if pad_h > 0 or pad_w > 0:
            out_rgb = out_rgb[:pad_img.shape[0] - pad_h, :pad_img.shape[1] - pad_w]

        return out_rgb

    def _inpaint_tiled(
        self,
        img_rgb: np.ndarray,
        mask: np.ndarray,
        tile_size: int = 768,
        overlap: int = 64,
        progress_callback: Optional[Callable[[float, str], None]] = None,
        is_cancelled: Optional[Callable[[], bool]] = None
    ) -> np.ndarray:
        """
        Tiled inpainting with sparse damage evaluation, raised cosine boundary blending,
        and cooperative cancellation check before starting each tile.
        """
        h, w = img_rgb.shape[:2]
        stride = tile_size - overlap

        x_starts = list(range(0, max(1, w - tile_size + 1), stride))
        if len(x_starts) == 0 or x_starts[-1] + tile_size < w:
            x_starts.append(max(0, w - tile_size))

        y_starts = list(range(0, max(1, h - tile_size + 1), stride))
        if len(y_starts) == 0 or y_starts[-1] + tile_size < h:
            y_starts.append(max(0, h - tile_size))

        # Accumulator buffers for weighted blending
        accum_rgb = np.zeros((h, w, 3), dtype=np.float32)
        weight_sum = np.zeros((h, w, 1), dtype=np.float32)

        # Find tiles that contain damage
        active_tiles = []
        for y0 in y_starts:
            for x0 in x_starts:
                y1 = min(h, y0 + tile_size)
                x1 = min(w, x0 + tile_size)
                tile_m = mask[y0:y1, x0:x1]
                if np.any(tile_m > 0):
                    active_tiles.append((y0, y1, x0, x1))

        total_active = len(active_tiles)
        self.logger.info(f"Tiled Inpainting: {total_active} active damaged tiles out of {len(y_starts) * len(x_starts)} total grid tiles.")

        if total_active == 0:
            return img_rgb.copy()

        # Initialize base accumulator with original image for un-evaluated regions
        accum_rgb[:] = img_rgb.astype(np.float32)
        weight_sum[:] = 1.0

        for idx, (y0, y1, x0, x1) in enumerate(active_tiles):
            # Cooperative cancellation check before processing tile
            if is_cancelled is not None and is_cancelled():
                self.logger.warning(
                    f"Inpainting cancelled cooperatively before tile {idx + 1} of {total_active} (completed {idx} tiles)."
                )
                raise InterruptedError(f"Restoration cancelled by user after {idx} of {total_active} tiles completed.")

            th = y1 - y0
            tw = x1 - x0
            tile_img = img_rgb[y0:y1, x0:x1]
            tile_mask = mask[y0:y1, x0:x1]

            if progress_callback:
                progress_callback(
                    (idx + 1) / total_active,
                    f"Inpainting damaged tile {idx + 1} of {total_active} ({tw}x{th}px)..."
                )

            # Inpaint the tile
            inpainted_tile = self._inpaint_tensor_patch(tile_img, tile_mask)

            # Compute blending weight
            w_tile = compute_raised_cosine_window(th, tw, overlap)[..., np.newaxis]

            # Inpaint region mask weighting
            accum_rgb[y0:y1, x0:x1] = (
                accum_rgb[y0:y1, x0:x1] * (1.0 - w_tile) + inpainted_tile.astype(np.float32) * w_tile
            )

        result_rgb = np.clip(accum_rgb, 0, 255).astype(np.uint8)
        return result_rgb

    def process(
        self,
        image_bgr: np.ndarray,
        mask: np.ndarray,
        tile_size: int = 768,
        overlap: int = 64,
        force_monolithic: bool = False,
        progress_callback: Optional[Callable[[float, str], None]] = None,
        is_cancelled: Optional[Callable[[], bool]] = None
    ) -> np.ndarray:
        """
        Executes deep inpainting reconstruction on damaged regions.

        Guarantees:
        - Strict Bitwise Preservation: Pixels where mask == 0 are strictly identical
          to the original input image.
        - Non-Destructive: Original image input is never modified in-place.
        - Robust Padding: Handles arbitrary dimensions without cropping loss.
        - Cooperative Cancellation: Checks is_cancelled before each tile and raises
          InterruptedError without modifying outputs if cancelled.
        """
        if is_cancelled is not None and is_cancelled():
            raise InterruptedError("Restoration cancelled by user before execution.")

        if image_bgr is None or mask is None:
            raise ValueError("image_bgr and mask cannot be None.")

        orig_h, orig_w = image_bgr.shape[:2]
        if mask.shape[:2] != (orig_h, orig_w):
            raise ValueError(
                f"Dimension mismatch between image ({orig_w}x{orig_h}) and mask ({mask.shape[1]}x{mask.shape[0]})."
            )

        # Binary normalization
        binary_mask = (mask > 0).astype(np.uint8) * 255

        # Short-circuit if no defect pixels exist
        damaged_pixel_count = int((binary_mask > 0).sum())
        if damaged_pixel_count == 0:
            self.logger.info("Mask contains 0 damaged pixels. Returning original image directly.")
            return image_bgr.copy()

        # Convert BGR -> RGB for LaMa inference
        img_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

        # Decide whether to use tiled processing
        use_tiling = not force_monolithic and (orig_w > 1024 or orig_h > 1024)

        if use_tiling:
            self.logger.info(f"Image dimensions ({orig_w}x{orig_h}) exceed 1024px. Executing tiled inpainting (size={tile_size}, overlap={overlap}).")
            reconstructed_rgb = self._inpaint_tiled(
                img_rgb,
                binary_mask,
                tile_size=tile_size,
                overlap=overlap,
                progress_callback=progress_callback,
                is_cancelled=is_cancelled
            )
        else:
            self.logger.info(f"Executing direct single-pass inpainting on {orig_w}x{orig_h} image.")
            reconstructed_rgb = self._inpaint_tensor_patch(img_rgb, binary_mask)

        # Convert back to BGR
        reconstructed_bgr = cv2.cvtColor(reconstructed_rgb, cv2.COLOR_RGB2BGR)

        # ==============================================================================
        # STRICT BITWISE UNMASKED PIXEL PRESERVATION COMPOSITING
        # ==============================================================================
        final_bgr = image_bgr.copy()
        damage_locs = binary_mask > 0
        final_bgr[damage_locs] = reconstructed_bgr[damage_locs]

        # Verify bitwise parity assertion
        assert np.array_equal(final_bgr[~damage_locs], image_bgr[~damage_locs]), (
            "FATAL ASSERTION ERROR: Unmasked pixels were altered during inpainting!"
        )

        return final_bgr
