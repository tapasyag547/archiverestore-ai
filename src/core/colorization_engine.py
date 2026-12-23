"""
ArchiveRestore AI — Historical Photograph Colorization Engine
=============================================================
Provides an isolated, lazily-loaded historical colorization engine:
1. Native CIELAB processing preserving 100% of the input luminance channel in intermediate LAB.
2. Official 256x256 inference resolution with smooth native-resolution chrominance upsampling.
3. Continuous Chroma Saturation Attenuation (beta in [0.00, 1.00]).
4. Exact bitwise bypass when beta == 0 (zero roundtrip error).
5. Dual architecture support:
   - 'siggraph17' (Default): Continuous regression, natural skin tones, low hallucination.
   - 'eccv16': Quantized classification, rich warm vintage tones.
6. Empirical luminance conversion delta measurement (MAE and Max |Delta L|).
7. Memory tracking, lazy loading, cooperative cancellation, and explicit model unloading.
"""

import os
import gc
import logging
from pathlib import Path
from typing import Optional, Dict, Any, Tuple, Callable

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .colorizer.colorizer_arch import ECCVGenerator, SIGGRAPHGenerator, BaseColor

logger = logging.getLogger(__name__)


def get_process_memory_mb() -> float:
    """Returns current process RSS memory in megabytes."""
    try:
        import psutil
        process = psutil.Process(os.getpid())
        return process.memory_info().rss / (1024.0 * 1024.0)
    except Exception:
        return 0.0


class HistoricalColorizer:
    """
    Isolated, lazily-loaded historical photograph colorization engine.
    """

    SUPPORTED_MODELS = ("siggraph17", "eccv16")

    def __init__(
        self,
        model_name: str = "siggraph17",
        weights_path: Optional[str] = None,
        num_threads: int = 8,
        device: str = "cpu"
    ):
        if model_name not in self.SUPPORTED_MODELS:
            raise ValueError(f"Supported models are {self.SUPPORTED_MODELS}, got '{model_name}'")

        self.model_name = model_name
        self.weights_path = Path(weights_path) if weights_path else None
        self.num_threads = num_threads
        self.device = torch.device(device)

        self._model: Optional[BaseColor] = None
        self._last_metrics: Dict[str, Any] = {}

    @property
    def is_loaded(self) -> bool:
        """Returns True if model weights are resident in memory."""
        return self._model is not None

    @property
    def last_metrics(self) -> Dict[str, Any]:
        """Telemetry metadata from the most recent colorization call."""
        return dict(self._last_metrics)

    def load_model(self) -> None:
        """Loads official generator weights with strict parameter verification."""
        if self._model is not None:
            return

        if not self.weights_path or not self.weights_path.exists():
            raise FileNotFoundError(f"Colorizer weights not found at: {self.weights_path}")

        torch.set_num_threads(self.num_threads)

        if self.model_name == "siggraph17":
            model = SIGGRAPHGenerator()
        else:
            model = ECCVGenerator()

        ckpt = torch.load(str(self.weights_path), map_location=self.device, weights_only=False)
        sd = ckpt["state_dict"] if "state_dict" in ckpt else ckpt

        # Strict loading ensures 0 missing keys and 0 unexpected keys
        model.load_state_dict(sd, strict=True)
        model.to(self.device).eval()
        self._model = model

    def unload(self) -> None:
        """Frees model instance and triggers garbage collection."""
        self._model = None
        gc.collect()

    def colorize(
        self,
        img_bgr: np.ndarray,
        beta: float = 0.65,
        inference_size: Tuple[int, int] = (256, 256),
        is_cancelled: Optional[Callable[[], bool]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Colorizes a black-and-white or desaturated photograph.

        Args:
            img_bgr: Input BGR image array (uint8).
            beta: Chroma saturation factor in [0.00, 1.00].
                  beta=0.00: Exact bitwise grayscale bypass (zero roundtrip error).
                  beta=0.65: Archival default (natural, non-oversaturated historical palette).
                  beta=1.00: Full model color saturation.
            inference_size: Low-resolution inference grid, default (256, 256).
            is_cancelled: Optional cooperative cancellation check returning True to interrupt.

        Returns:
            Tuple of (colorized_bgr uint8, metrics_dict).
        """
        if img_bgr is None or img_bgr.size == 0:
            raise ValueError("Input image is empty or None")

        h_orig, w_orig = img_bgr.shape[:2]
        ram_before = get_process_memory_mb()
        t0 = cv2.getTickCount()

        # Cancellation check before start
        if is_cancelled and is_cancelled():
            raise InterruptedError("Colorization cancelled by user before execution.")

        # Correction 4: Exact bitwise bypass when beta == 0
        if beta <= 1e-4:
            elapsed = (cv2.getTickCount() - t0) / cv2.getTickFrequency()
            metrics = {
                "elapsed_s": elapsed,
                "model_name": self.model_name,
                "beta": 0.0,
                "bypass": True,
                "luminance_mae": 0.0,
                "luminance_max_delta": 0.0,
                "ram_after_mb": get_process_memory_mb()
            }
            self._last_metrics = metrics
            return img_bgr.copy(), metrics

        self.load_model()
        torch.set_num_threads(self.num_threads)

        # Step 1: Convert BGR -> Float32 CIELAB
        # cv2.COLOR_BGR2Lab on float32 [0.0, 1.0] produces:
        # L in [0.0, 100.0], a in [-127.0, 127.0], b in [-127.0, 127.0]
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_rgb_f32 = img_rgb.astype(np.float32) / 255.0
        img_lab = cv2.cvtColor(img_rgb_f32, cv2.COLOR_RGB2Lab)

        l_orig = img_lab[:, :, 0]  # Exact original native resolution luminance

        # Step 2: Resize luminance to 256x256 for inference
        l_rs = cv2.resize(l_orig, inference_size, interpolation=cv2.INTER_CUBIC)
        tens_l_rs = torch.from_numpy(l_rs).unsqueeze(0).unsqueeze(0).to(self.device)

        if is_cancelled and is_cancelled():
            raise InterruptedError("Colorization cancelled by user prior to model inference.")

        # Step 3: Model forward pass (predicts low-res unnormalized ab)
        with torch.no_grad():
            pred_ab_256 = self._model(tens_l_rs)  # Shape: (1, 2, 256, 256)

        if is_cancelled and is_cancelled():
            raise InterruptedError("Colorization cancelled by user after model inference.")

        # Step 4: Upsample chromaticity back to native resolution via smooth bilinear/bicubic
        pred_ab_native = F.interpolate(pred_ab_256, size=(h_orig, w_orig), mode="bilinear", align_corners=False)
        pred_ab_np = pred_ab_native.squeeze(0).permute(1, 2, 0).cpu().numpy()  # (H, W, 2)

        # Step 5: Continuous Chroma Attenuation (beta) in float32 CIELAB
        # In float32 LAB, neutral chromaticity is exactly 0.0 (zero offset)
        ab_attenuated = pred_ab_np * float(beta)

        # Step 6: Assemble native CIELAB buffer preserving original L channel exactly
        lab_final = np.zeros((h_orig, w_orig, 3), dtype=np.float32)
        lab_final[:, :, 0] = l_orig
        lab_final[:, :, 1] = ab_attenuated[:, :, 0]
        lab_final[:, :, 2] = ab_attenuated[:, :, 1]

        # Step 7: Convert CIELAB back to RGB -> BGR [0, 255] uint8
        rgb_reconstructed = cv2.cvtColor(lab_final, cv2.COLOR_Lab2RGB)
        rgb_clipped = np.clip(rgb_reconstructed, 0.0, 1.0)
        out_uint8_rgb = (rgb_clipped * 255.0).round().astype(np.uint8)
        out_bgr = cv2.cvtColor(out_uint8_rgb, cv2.COLOR_RGB2BGR)

        # Step 8: Measure actual luminance differences after conversion
        # Re-extract L from the converted RGB to verify roundtrip fidelity
        recon_lab = cv2.cvtColor(out_uint8_rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab)
        recon_l = recon_lab[:, :, 0]
        l_diff = np.abs(l_orig - recon_l)
        l_mae = float(np.mean(l_diff))
        l_max_delta = float(np.max(l_diff))

        elapsed = (cv2.getTickCount() - t0) / cv2.getTickFrequency()
        ram_after = get_process_memory_mb()

        metrics = {
            "elapsed_s": elapsed,
            "model_name": self.model_name,
            "beta": beta,
            "bypass": False,
            "luminance_mae": l_mae,
            "luminance_max_delta": l_max_delta,
            "ram_before_mb": ram_before,
            "ram_after_mb": ram_after,
            "out_w": w_orig,
            "out_h": h_orig
        }
        self._last_metrics = metrics
        return out_bgr, metrics
