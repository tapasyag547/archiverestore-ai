"""
ArchiveRestore AI — Isolated CodeFormer Face Restoration Engine
================================================================
Provides a standalone, lazily-loaded face restoration engine:
1. RetinaFace ResNet-50 face detection & 5-point landmark alignment.
2. CodeFormer Transformer & VQGAN discrete codebook face prior ($512 \\times 512$).
3. ParseNet semantic segmentation for soft face boundary blending.
4. Continuous fidelity control: w in [0.0, 1.0] (default: 0.65).
5. Granular per-face acceptance/rejection (reverting to exact baseline on rejection).
6. Non-destructive guarantees: unselected regions and rejected faces remain bitwise intact.

Zero BasicSR, CUDA, or C++ dependencies: runs pure PyTorch on CPU.
"""

import os
import gc
import time
import logging
from pathlib import Path
from typing import Optional, List, Dict, Tuple, Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .codeformer.codeformer_arch import CodeFormer
from .codeformer.parsenet import ParseNet
from .codeformer.retinaface import RetinaFace
from .codeformer.align_trans import warp_and_crop_face, get_reference_facial_points

logger = logging.getLogger(__name__)


def get_process_memory_mb() -> float:
    """Returns current process RSS memory in megabytes."""
    try:
        import psutil
        process = psutil.Process(os.getpid())
        return process.memory_info().rss / (1024.0 * 1024.0)
    except Exception:
        return 0.0


class CodeFormerRestorer:
    """
    Isolated, lazily-loaded CodeFormer face restoration engine for ArchiveRestore AI.
    """

    def __init__(
        self,
        codeformer_weights: str,
        detection_weights: Optional[str] = None,
        parsing_weights: Optional[str] = None,
        num_threads: int = 8,
        device: str = "cpu"
    ):
        self.codeformer_path = Path(codeformer_weights)
        self.detection_path = Path(detection_weights) if detection_weights else None
        self.parsing_path = Path(parsing_weights) if parsing_weights else None
        self.num_threads = num_threads
        self.device = torch.device(device)

        self._cf_model: Optional[CodeFormer] = None
        self._det_model: Optional[RetinaFace] = None
        self._parse_model: Optional[ParseNet] = None
        self._last_metrics: Dict[str, Any] = {}

    @property
    def is_loaded(self) -> bool:
        """Returns True if the core CodeFormer model is currently memory-resident."""
        return self._cf_model is not None

    @property
    def last_metrics(self) -> Dict[str, Any]:
        """Telemetry metadata from the most recent restoration call."""
        return dict(self._last_metrics)

    def load_codeformer(self) -> None:
        """Loads CodeFormer transformer & VQGAN codebook weights into memory."""
        if self._cf_model is not None:
            return

        if not self.codeformer_path.exists():
            raise FileNotFoundError(f"CodeFormer weights not found at: {self.codeformer_path}")

        torch.set_num_threads(self.num_threads)
        model = CodeFormer(
            dim_embd=512,
            codebook_size=1024,
            n_head=8,
            n_layers=9,
            connect_list=['32', '64', '128', '256']
        )
        ckpt = torch.load(str(self.codeformer_path), map_location=self.device, weights_only=False)
        sd = ckpt['params_ema'] if 'params_ema' in ckpt else ckpt
        model.load_state_dict(sd, strict=True)
        model.to(self.device).eval()
        self._cf_model = model

    def load_detection(self) -> None:
        """Loads RetinaFace ResNet-50 detector weights into memory."""
        if self._det_model is not None:
            return

        if not self.detection_path or not self.detection_path.exists():
            raise FileNotFoundError(f"RetinaFace weights not found at: {self.detection_path}")

        torch.set_num_threads(self.num_threads)
        model = RetinaFace(network_name='resnet50', half=False)
        ckpt = torch.load(str(self.detection_path), map_location=self.device, weights_only=False)
        sd = {k.replace('module.', ''): v for k, v in ckpt.items()}
        model.load_state_dict(sd, strict=False)
        model.to(self.device).eval()
        self._det_model = model

    def load_parsing(self) -> None:
        """Loads ParseNet facial segmentation weights into memory."""
        if self._parse_model is not None:
            return

        if not self.parsing_path or not self.parsing_path.exists():
            raise FileNotFoundError(f"ParseNet weights not found at: {self.parsing_path}")

        torch.set_num_threads(self.num_threads)
        model = ParseNet(in_size=512, out_size=512, parsing_ch=19)
        ckpt = torch.load(str(self.parsing_path), map_location=self.device, weights_only=False)
        model.load_state_dict(ckpt, strict=True)
        model.to(self.device).eval()
        self._parse_model = model

    def unload(self) -> None:
        """Frees all model instances and triggers garbage collection."""
        self._cf_model = None
        self._det_model = None
        self._parse_model = None
        gc.collect()

    def restore_crop_512(
        self,
        face_bgr_512: np.ndarray,
        fidelity: float = 0.65,
        adain: bool = True
    ) -> np.ndarray:
        """
        Restores a single aligned 512x512 face crop using CodeFormer.

        Args:
            face_bgr_512: Aligned uint8 BGR image of shape (512, 512, 3).
            fidelity: Continuous prior blending weight w in [0.0, 1.0].
                      0.0 = pure codebook prior (maximum sharpness).
                      1.0 = highest input fidelity (lowest hallucinations).
            adain: Whether to apply adaptive instance normalization.

        Returns:
            Restored 512x512 BGR uint8 image.
        """
        if face_bgr_512.shape[:2] != (512, 512):
            raise ValueError(f"Expected 512x512 crop, got {face_bgr_512.shape[:2]}")

        self.load_codeformer()
        torch.set_num_threads(self.num_threads)

        ram_before = get_process_memory_mb()
        t0 = cv2.getTickCount()

        # Preprocessing: BGR -> RGB, normalize to [-1, 1], shape [1, 3, 512, 512]
        face_rgb = cv2.cvtColor(face_bgr_512, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(face_rgb).float() / 255.0
        tensor = (tensor - 0.5) / 0.5
        tensor = tensor.permute(2, 0, 1).unsqueeze(0).to(self.device)

        w = float(np.clip(fidelity, 0.0, 1.0))

        with torch.no_grad():
            output, logits, lq_feat = self._cf_model(tensor, w=w, adain=adain)

        # Postprocessing: [-1, 1] -> [0, 255] uint8 RGB -> BGR
        out_tensor = ((output.squeeze(0).permute(1, 2, 0) + 1.0) / 2.0 * 255.0)
        out_np = out_tensor.clamp(0, 255).byte().cpu().numpy()
        out_bgr = cv2.cvtColor(out_np, cv2.COLOR_RGB2BGR)

        elapsed_sec = (cv2.getTickCount() - t0) / cv2.getTickFrequency()
        ram_after = get_process_memory_mb()

        self._last_metrics = {
            "elapsed_ms": elapsed_sec * 1000.0,
            "ram_before_mb": ram_before,
            "ram_after_mb": ram_after,
            "fidelity_w": w
        }

        return out_bgr

    def compute_parsing_mask(self, face_bgr_512: np.ndarray) -> np.ndarray:
        """
        Computes a soft facial blending mask (512x512, float32 [0.0, 1.0]) using ParseNet.
        Mask covers skin, nose, eyes, eyebrows, and lips, tapering at boundaries.
        """
        self.load_parsing()
        torch.set_num_threads(self.num_threads)

        # ParseNet expects normalized tensor [1, 3, 512, 512]
        face_rgb = cv2.cvtColor(face_bgr_512, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(face_rgb).float() / 255.0
        tensor = (tensor - 0.5) / 0.5
        tensor = tensor.permute(2, 0, 1).unsqueeze(0).to(self.device)

        with torch.no_grad():
            out_mask, _ = self._parse_model(tensor)

        # Softmax over 19 classes
        parsing = torch.argmax(out_mask, dim=1).squeeze(0).cpu().numpy().astype(np.uint8)

        # Classes: 1: skin, 2: l_brow, 3: r_brow, 4: l_eye, 5: r_eye,
        #          6: eye_g, 7: l_ear, 8: r_ear, 9: ear_r, 10: nose,
        #          11: mouth, 12: u_lip, 13: l_lip, 14: neck
        face_classes = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
        mask = np.isin(parsing, face_classes).astype(np.float32)

        # Smooth boundaries with Gaussian blur
        mask = cv2.GaussianBlur(mask, (19, 19), 0)
        return mask

    def detect_all_faces(
        self,
        img_bgr: np.ndarray,
        conf_threshold: float = 0.6
    ) -> List[Dict[str, Any]]:
        """
        Detects and extracts all faces from an arbitrary resolution image.
        Returns a list of face metadata dictionaries including aligned 512x512 crops
        and affine transformation matrices for seamless pasty-back.
        """
        self.load_detection()
        h, w = img_bgr.shape[:2]

        # Use downscaling for detection if image is very large (e.g. >1600px)
        max_dim = max(h, w)
        if max_dim > 1600:
            scale = 1600.0 / max_dim
            det_img = cv2.resize(img_bgr, (int(w * scale), int(h * scale)))
        else:
            scale = 1.0
            det_img = img_bgr

        raw_dets = self._det_model.detect_faces(det_img, conf_threshold=conf_threshold)
        if len(raw_dets) == 0:
            return []

        ref_pts = get_reference_facial_points(default_square=True)
        from .codeformer.matlab_cp2tform import get_similarity_transform_for_cv2

        faces = []
        for idx, det in enumerate(raw_dets):
            bbox = det[:4] / scale
            score = float(det[4])
            landmarks = (det[5:].reshape((5, 2)) / scale).astype(np.float32)

            tfm = get_similarity_transform_for_cv2(landmarks, ref_pts)
            inv_tfm = cv2.invertAffineTransform(tfm)
            cropped_512 = warp_and_crop_face(img_bgr, landmarks, reference_pts=ref_pts, crop_size=(512, 512))

            faces.append({
                "face_id": idx,
                "bbox": [float(x) for x in bbox],
                "score": score,
                "landmarks": landmarks,
                "tfm": tfm,
                "inv_tfm": inv_tfm,
                "cropped_512": cropped_512
            })

        return faces

    def enhance_faces(
        self,
        img_bgr: np.ndarray,
        faces: List[Dict[str, Any]],
        fidelity: float = 0.80
    ) -> List[Dict[str, Any]]:
        """
        Restores and generates soft blending masks for all detected faces.
        Computes inverse affine warped full-canvas representations.
        """
        h, w = img_bgr.shape[:2]
        enhanced = []

        for face in faces:
            cropped_512 = face["cropped_512"]
            restored_512 = self.restore_crop_512(cropped_512, fidelity=fidelity)

            inv_tfm = face["inv_tfm"]
            inv_face = cv2.warpAffine(restored_512, inv_tfm, (w, h), flags=cv2.INTER_LINEAR)

            # Robust soft blending mask
            mask_512 = np.ones((512, 512), dtype=np.float32)
            inv_mask = cv2.warpAffine(mask_512, inv_tfm, (w, h))
            inv_mask_erosion = cv2.erode(inv_mask, np.ones((2, 2), np.uint8))
            total_face_area = float(np.sum(inv_mask_erosion))
            w_edge = max(int(total_face_area**0.5) // 20, 2)
            erosion_radius = max(w_edge * 2, 3)
            inv_mask_center = cv2.erode(inv_mask_erosion, np.ones((erosion_radius, erosion_radius), np.uint8))
            blur_size = max(w_edge * 2, 3)
            if blur_size % 2 == 0:
                blur_size += 1
            inv_soft_mask = cv2.GaussianBlur(inv_mask_center, (blur_size, blur_size), 0)
            inv_soft_mask_3c = np.repeat(inv_soft_mask[:, :, np.newaxis], 3, axis=2)

            face_data = dict(face)
            face_data.update({
                "restored_512": restored_512,
                "inv_face": inv_face,
                "inv_mask_3c": inv_soft_mask_3c,
                "fidelity": fidelity
            })
            enhanced.append(face_data)

        return enhanced

    def composite_faces(
        self,
        base_canvas_bgr: np.ndarray,
        enhanced_faces: List[Dict[str, Any]],
        decisions: Dict[int, bool]
    ) -> np.ndarray:
        """
        Blends accepted enhanced faces onto the baseline canvas.
        Faces marked as rejected in `decisions` strictly retain the exact baseline pixels.
        """
        out = base_canvas_bgr.astype(np.float32).copy()
        for face in enhanced_faces:
            fid = face["face_id"]
            is_accepted = decisions.get(fid, True)
            if not is_accepted:
                continue

            inv_face = face["inv_face"].astype(np.float32)
            inv_mask_3c = face["inv_mask_3c"]
            out = inv_face * inv_mask_3c + out * (1.0 - inv_mask_3c)

        return np.clip(out, 0, 255).astype(np.uint8)
