"""
ArchiveRestore AI — Real-ESRGAN Super-Resolution Engine
========================================================
Provides an isolated, lazily-loaded super-resolution engine:
1. Native 2x upscaling via RealESRGAN_x2plus (with pixel_unshuffle).
2. 4x upscaling via RealESRGAN_x4plus (flagship general photo model).
3. Bounded memory tiled execution with linear/cosine seam blending.
4. Cooperative cancellation between tiles.
5. Continuous bicubic blending attenuation (alpha in [0.50, 1.00]) to eliminate GAN over-sharpening.
6. Strict bitwise aspect ratio preservation: Aspect_out == Aspect_in.
"""

import os
import gc
import logging
from pathlib import Path
from typing import Optional, Dict, Any, Callable

import cv2
import numpy as np
import torch

from .realesrgan.rrdbnet_arch import RRDBNet

logger = logging.getLogger(__name__)


def get_process_memory_mb() -> float:
    """Returns current process RSS memory in megabytes."""
    try:
        import psutil
        process = psutil.Process(os.getpid())
        return process.memory_info().rss / (1024.0 * 1024.0)
    except Exception:
        return 0.0


class RealESRGANUpscaler:
    """
    Isolated, lazily-loaded Real-ESRGAN super-resolution engine for ArchiveRestore AI.
    """

    def __init__(
        self,
        scale: int = 4,
        weights_path: Optional[str] = None,
        num_threads: int = 8,
        device: str = "cpu"
    ):
        if scale not in (2, 4):
            raise ValueError(f"Supported scale factors are 2 and 4, got {scale}")

        self.scale = scale
        self.weights_path = Path(weights_path) if weights_path else None
        self.num_threads = num_threads
        self.device = torch.device(device)

        self._model: Optional[RRDBNet] = None
        self._last_metrics: Dict[str, Any] = {}

    @property
    def is_loaded(self) -> bool:
        """Returns True if model weights are resident in memory."""
        return self._model is not None

    @property
    def last_metrics(self) -> Dict[str, Any]:
        """Telemetry metadata from the most recent upscaling call."""
        return dict(self._last_metrics)

    def load_model(self) -> None:
        """Loads RRDBNet weights into memory with strict parameter matching."""
        if self._model is not None:
            return

        if not self.weights_path or not self.weights_path.exists():
            raise FileNotFoundError(f"Real-ESRGAN weights not found at: {self.weights_path}")

        torch.set_num_threads(self.num_threads)
        model = RRDBNet(
            num_in_ch=3,
            num_out_ch=3,
            scale=self.scale,
            num_feat=64,
            num_block=23,
            num_grow_ch=32
        )

        ckpt = torch.load(str(self.weights_path), map_location=self.device, weights_only=False)
        sd = ckpt['params_ema'] if 'params_ema' in ckpt else ckpt['params'] if 'params' in ckpt else ckpt

        # Strict loading ensures 0 missing keys and 0 unexpected keys
        model.load_state_dict(sd, strict=True)
        model.to(self.device).eval()
        self._model = model

    def unload(self) -> None:
        """Frees model instance and triggers garbage collection."""
        self._model = None
        gc.collect()

    def process_tile(self, tile_bgr: np.ndarray) -> np.ndarray:
        """
        Processes a single BGR tile through RRDBNet.
        Handles odd-dimension reflection padding for scale=2 pixel_unshuffle.
        """
        self.load_model()
        torch.set_num_threads(self.num_threads)

        h, w = tile_bgr.shape[:2]

        # In scale=2, pixel_unshuffle requires even dimensions (divisible by 2)
        pad_h = 1 if (self.scale == 2 and h % 2 != 0) else 0
        pad_w = 1 if (self.scale == 2 and w % 2 != 0) else 0

        if pad_h > 0 or pad_w > 0:
            tile_in = cv2.copyMakeBorder(tile_bgr, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT)
        else:
            tile_in = tile_bgr

        # Preprocessing: BGR -> RGB, [0, 255] uint8 -> [0.0, 1.0] float tensor
        tile_rgb = cv2.cvtColor(tile_in, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(tile_rgb).float() / 255.0
        tensor = tensor.permute(2, 0, 1).unsqueeze(0).to(self.device)

        with torch.no_grad():
            output = self._model(tensor)

        # Postprocessing: [0.0, 1.0] -> [0, 255] uint8 RGB -> BGR
        out_np = output.squeeze(0).permute(1, 2, 0).clamp(0.0, 1.0).cpu().numpy()
        out_uint8 = (out_np * 255.0).round().astype(np.uint8)
        out_bgr = cv2.cvtColor(out_uint8, cv2.COLOR_RGB2BGR)

        # Crop back to exact target dimensions if padded
        target_h = h * self.scale
        target_w = w * self.scale
        return out_bgr[:target_h, :target_w]

    def upscale(
        self,
        img_bgr: np.ndarray,
        tile_size: int = 384,
        tile_pad: int = 32,
        alpha: float = 1.0,
        progress_callback: Optional[Callable[[float, str], None]] = None,
        is_cancelled: Optional[Callable[[], bool]] = None
    ) -> np.ndarray:
        """
        Super-resolves an image using bounded tiled processing with cosine blending.
        
        Args:
            img_bgr: Input BGR image array of arbitrary resolution.
            tile_size: Base tile dimension (e.g. 384). If 0 or larger than image, processes in one pass.
            tile_pad: Overlap padding around each tile (e.g. 32).
            alpha: Bicubic blend attenuation factor in [0.0, 1.0].
                   1.0 = pure Real-ESRGAN (maximum sharpness).
                   0.85 = recommended archival default (softens synthetic GAN textures).
            progress_callback: Optional callback receiving (progress_pct, status_text).
            is_cancelled: Optional cooperative cancellation check returning True to interrupt.
            
        Returns:
            Super-resolved BGR uint8 array of shape (scale * H, scale * W, 3).
        """
        if img_bgr is None or img_bgr.size == 0:
            raise ValueError("Input image is empty or None")

        h, w = img_bgr.shape[:2]
        scale = self.scale
        out_h = h * scale
        out_w = w * scale

        ram_before = get_process_memory_mb()
        t0 = cv2.getTickCount()

        # If image is smaller than tile_size, execute direct forward pass
        if tile_size <= 0 or (h <= tile_size and w <= tile_size):
            if is_cancelled and is_cancelled():
                raise InterruptedError("Upscaling cancelled by user.")
            if progress_callback:
                progress_callback(0.5, f"Upscaling {w}x{h} directly ({scale}x)...")

            out_bgr = self.process_tile(img_bgr)

            if progress_callback:
                progress_callback(1.0, "Upscaling complete.")
        else:
            # Tiled execution with linear/cosine overlap blending
            # Generate grid coordinates
            y_starts = list(range(0, h, tile_size))
            x_starts = list(range(0, w, tile_size))
            total_tiles = len(y_starts) * len(x_starts)
            tile_idx = 0

            # Output accumulators in float32
            output_accum = np.zeros((out_h, out_w, 3), dtype=np.float32)
            weight_accum = np.zeros((out_h, out_w, 1), dtype=np.float32)

            for y_start in y_starts:
                for x_start in x_starts:
                    # Cooperative cancellation check before each tile
                    if is_cancelled and is_cancelled():
                        # Explicitly free partial accumulators
                        del output_accum
                        del weight_accum
                        gc.collect()
                        raise InterruptedError(f"Upscaling cancelled by user at tile {tile_idx}/{total_tiles}.")

                    tile_idx += 1
                    pct = float(tile_idx) / float(total_tiles)
                    if progress_callback:
                        progress_callback(pct, f"Processing tile {tile_idx}/{total_tiles} ({scale}x)...")

                    # Tile coordinates with padding
                    y0 = max(y_start - tile_pad, 0)
                    y1 = min(y_start + tile_size + tile_pad, h)
                    x0 = max(x_start - tile_pad, 0)
                    x1 = min(x_start + tile_size + tile_pad, w)

                    tile_crop = img_bgr[y0:y1, x0:x1]
                    tile_out = self.process_tile(tile_crop)

                    # Compute 2D raised-cosine / linear taper weight window
                    cur_th = y1 - y0
                    cur_tw = x1 - x0
                    cur_out_th = cur_th * scale
                    cur_out_tw = cur_tw * scale

                    # 1D weight ramps along Y and X
                    wy = np.ones(cur_out_th, dtype=np.float32)
                    wx = np.ones(cur_out_tw, dtype=np.float32)

                    pad_sc = tile_pad * scale

                    # Top and bottom ramps
                    if y_start > 0 and pad_sc > 0:
                        ramp_len = min(pad_sc, cur_out_th)
                        wy[:ramp_len] = np.linspace(0.0, 1.0, ramp_len, endpoint=False)
                    if (y_start + tile_size) < h and pad_sc > 0:
                        ramp_len = min(pad_sc, cur_out_th)
                        wy[-ramp_len:] = np.linspace(1.0, 0.0, ramp_len, endpoint=False)

                    # Left and right ramps
                    if x_start > 0 and pad_sc > 0:
                        ramp_len = min(pad_sc, cur_out_tw)
                        wx[:ramp_len] = np.linspace(0.0, 1.0, ramp_len, endpoint=False)
                    if (x_start + tile_size) < w and pad_sc > 0:
                        ramp_len = min(pad_sc, cur_out_tw)
                        wx[-ramp_len:] = np.linspace(1.0, 0.0, ramp_len, endpoint=False)

                    w2d = (wy[:, np.newaxis] * wx[np.newaxis, :])[:, :, np.newaxis]

                    out_y0, out_y1 = y0 * scale, y1 * scale
                    out_x0, out_x1 = x0 * scale, x1 * scale

                    output_accum[out_y0:out_y1, out_x0:out_x1] += tile_out.astype(np.float32) * w2d
                    weight_accum[out_y0:out_y1, out_x0:out_x1] += w2d

            # Normalize output by accumulated weights
            out_bgr = (output_accum / np.maximum(weight_accum, 1e-6)).clip(0, 255).round().astype(np.uint8)
            del output_accum
            del weight_accum

        # Bicubic attenuation blending if alpha < 1.0
        alpha_clamped = float(np.clip(alpha, 0.0, 1.0))
        if alpha_clamped < 1.0:
            bicubic = cv2.resize(img_bgr, (out_w, out_h), interpolation=cv2.INTER_CUBIC)
            blended = (alpha_clamped * out_bgr.astype(np.float32) + (1.0 - alpha_clamped) * bicubic.astype(np.float32))
            out_bgr = blended.clip(0, 255).round().astype(np.uint8)

        elapsed_sec = (cv2.getTickCount() - t0) / cv2.getTickFrequency()
        ram_after = get_process_memory_mb()

        # Telemetry metrics
        aspect_in = w / float(h)
        aspect_out = out_w / float(out_h)
        aspect_err = abs(aspect_out - aspect_in)

        self._last_metrics = {
            "scale": scale,
            "in_resolution": (w, h),
            "out_resolution": (out_w, out_h),
            "aspect_error": aspect_err,
            "alpha": alpha_clamped,
            "elapsed_s": elapsed_sec,
            "ram_before_mb": ram_before,
            "ram_after_mb": ram_after,
            "tiled": tile_size > 0 and (h > tile_size or w > tile_size)
        }

        return out_bgr
