"""
ArchiveRestore AI — Hybrid Defect & Damage Detector
===================================================
Detects physical photograph degradations (light scratches, dark cracks, folds,
chemical stains, and dust specks) using multi-scale, multi-directional morphological
Top-Hat / Black-Hat operators combined with geometric contour filtering.
"""

import os
import cv2
import numpy as np
from pathlib import Path
from typing import Tuple, List, Dict, Any, Optional

from src.core.base_engine import BaseEngine


class DefectDetector(BaseEngine):
    """
    Automated damage detector for vintage photographs and scanned film emulsions.
    """

    def __init__(
        self,
        kernel_sizes: List[int] = [5, 11, 21, 27],
        angles: List[int] = [0, 30, 45, 60, 90, 120, 135, 150],
        sensitivity: float = 0.5,
        min_defect_area: int = 8,
        max_defect_area: int = 100000,
        min_scratch_aspect_ratio: float = 2.5,
        min_scratch_eccentricity: float = 0.75,
        detect_light_scratches: bool = True,
        detect_dark_cracks: bool = True,
        detect_dust_spots: bool = True,
        bilateral_filter: bool = True,
        dilate_mask_radius: int = 1,
        enabled: bool = True
    ):
        super().__init__(name="DefectDetector", enabled=enabled)
        self.kernel_sizes = kernel_sizes
        self.angles = angles
        self.sensitivity = max(0.05, min(1.0, sensitivity))
        self.min_defect_area = min_defect_area
        self.max_defect_area = max_defect_area
        self.min_scratch_aspect_ratio = min_scratch_aspect_ratio
        self.min_scratch_eccentricity = min_scratch_eccentricity
        self.detect_light_scratches = detect_light_scratches
        self.detect_dark_cracks = detect_dark_cracks
        self.detect_dust_spots = detect_dust_spots
        self.bilateral_filter = bilateral_filter
        self.dilate_mask_radius = dilate_mask_radius

        # Precompute directional linear kernels and isotropic spot/stain kernels
        self._directional_kernels = self._build_directional_kernels()
        self._isotropic_kernels = [
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)) for k in [3, 5, 9, 15, 25]
        ]

    def _build_directional_kernels(self) -> List[np.ndarray]:
        """Constructs binary linear structuring elements for each angle and length."""
        kernels = []
        for length in self.kernel_sizes:
            for angle in self.angles:
                k = np.zeros((length, length), dtype=np.uint8)
                center = length // 2
                rad = np.deg2rad(angle)
                
                # Compute endpoints centered in kernel box
                dx = int(np.round(np.cos(rad) * (length / 2.0 - 0.5)))
                dy = int(np.round(np.sin(rad) * (length / 2.0 - 0.5)))
                
                pt1 = (center - dx, center - dy)
                pt2 = (center + dx, center + dy)
                
                cv2.line(k, pt1, pt2, 1, thickness=1)
                if k.sum() > 0:
                    kernels.append(k)
        return kernels

    def _preprocess(self, image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Validates input image, ensures uint8, and extracts grayscale luminance.
        Returns: (original_bgr, preprocessed_gray)
        """
        if image is None or image.size == 0:
            raise ValueError("Input image is empty or invalid.")

        if image.ndim == 2:
            gray = image.copy()
            bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        elif image.ndim == 3:
            bgr = image.copy()
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            raise ValueError(f"Unsupported image dimensions: {image.shape}")

        if gray.dtype != np.uint8:
            gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        if bgr.dtype != np.uint8:
            bgr = cv2.normalize(bgr, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

        # Bilateral filtering: removes photographic noise/grain while preserving scratch edges
        if self.bilateral_filter:
            smooth_gray = cv2.bilateralFilter(gray, d=7, sigmaColor=50, sigmaSpace=50)
        else:
            smooth_gray = gray

        return bgr, smooth_gray

    def _compute_tophat_response(self, gray: np.ndarray) -> np.ndarray:
        """Computes maximum response for bright/white scratches on darker backgrounds."""
        max_response = np.zeros_like(gray, dtype=np.uint8)
        for k in self._directional_kernels:
            tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, k)
            max_response = np.maximum(max_response, tophat)
            
        if self.detect_dust_spots:
            for k in self._isotropic_kernels:
                tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, k)
                max_response = np.maximum(max_response, tophat)
        return max_response

    def _compute_blackhat_response(self, gray: np.ndarray) -> np.ndarray:
        """Computes maximum response for dark cracks, mold lines, and chemical stains."""
        max_response = np.zeros_like(gray, dtype=np.uint8)
        for k in self._directional_kernels:
            blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, k)
            max_response = np.maximum(max_response, blackhat)
            
        if self.detect_dust_spots:
            for k in self._isotropic_kernels:
                blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, k)
                max_response = np.maximum(max_response, blackhat)
        return max_response

    def _threshold_response(self, response: np.ndarray, sensitivity: float) -> np.ndarray:
        """
        Applies dynamic thresholding based on sensitivity parameter S in [0.05, 1.0].
        Higher sensitivity captures subtle faint scratches; lower sensitivity retains only deep cracks.
        """
        non_zero = response[response > 2]
        if non_zero.size == 0:
            return np.zeros_like(response, dtype=np.uint8)

        mean_val = np.mean(non_zero)
        std_val = np.std(non_zero)

        # Dynamic cutoff: sensitivity=1.0 -> lower cutoff, sensitivity=0.1 -> higher cutoff
        cutoff_multiplier = max(0.2, (1.1 - sensitivity) * 1.8)
        thresh_val = int(np.clip(mean_val + cutoff_multiplier * std_val, 22, 240))

        _, binary = cv2.threshold(response, thresh_val, 255, cv2.THRESH_BINARY)
        return binary

    def _filter_contours(self, binary_mask: np.ndarray, gray_img: np.ndarray) -> np.ndarray:
        """
        Filters out false positives (texture grain, clothing patterns, facial features)
        by analyzing geometric properties: area, elongation, eccentricity, and contrast.
        """
        contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        clean_mask = np.zeros_like(binary_mask, dtype=np.uint8)

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self.min_defect_area or area > self.max_defect_area:
                continue

            # Compute rotated bounding rectangle to determine elongation
            rect = cv2.minAreaRect(cnt)
            (cx, cy), (rw, rh), angle = rect
            major_axis = max(rw, rh)
            minor_axis = max(1.0, min(rw, rh))
            aspect_ratio = major_axis / minor_axis

            # Calculate eccentricity
            eccentricity = np.sqrt(max(0.0, 1.0 - (minor_axis / major_axis) ** 2))

            # Case A: Linear scratch (high elongation or high eccentricity)
            is_linear_scratch = (
                aspect_ratio >= self.min_scratch_aspect_ratio or 
                eccentricity >= self.min_scratch_eccentricity
            )

            # Case B: Small isotropic speck/dust (small compact shape)
            is_dust_spot = (
                self.detect_dust_spots and
                area <= 120 and
                aspect_ratio <= 2.2
            )

            # Case C: Medium to large chemical stains & tears (requires high contrast against background)
            is_stain = False
            if self.detect_dust_spots and (120 < area <= 5000) and aspect_ratio <= 3.2:
                bx, by, bw, bh = cv2.boundingRect(cnt)
                pad = 4
                x0, y0 = max(0, bx - pad), max(0, by - pad)
                x1, y1 = min(gray_img.shape[1], bx + bw + pad), min(gray_img.shape[0], by + bh + pad)
                roi_gray = gray_img[y0:y1, x0:x1]
                roi_cnt = np.zeros_like(roi_gray, dtype=np.uint8)
                cv2.drawContours(roi_cnt, [cnt - np.array([x0, y0])], -1, 255, -1)
                ring_k = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
                roi_ring = cv2.dilate(roi_cnt, ring_k) - roi_cnt
                if roi_cnt.sum() > 0 and roi_ring.sum() > 0:
                    contrast_delta = abs(float(roi_gray[roi_cnt > 0].mean()) - float(roi_gray[roi_ring > 0].mean()))
                    is_stain = (contrast_delta >= 20.0)

            # Case D: Branched irregular crack (moderate area, high perimeter relative to area)
            perimeter = cv2.arcLength(cnt, True)
            circularity = (4 * np.pi * area) / (perimeter ** 2 + 1e-5)
            is_irregular_crack = (circularity < 0.25 and major_axis >= 12)

            if is_linear_scratch or is_dust_spot or is_stain or is_irregular_crack:
                cv2.drawContours(clean_mask, [cnt], -1, 255, thickness=-1)

        # Optional slight dilation to fully envelope anti-aliased scratch borders
        if self.dilate_mask_radius > 0:
            kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, 
                (2 * self.dilate_mask_radius + 1, 2 * self.dilate_mask_radius + 1)
            )
            clean_mask = cv2.dilate(clean_mask, kernel, iterations=1)

        return clean_mask

    def process(
        self,
        image: np.ndarray,
        sensitivity: Optional[float] = None
    ) -> np.ndarray:
        """
        Executes hybrid defect detection on an input photograph.
        
        Args:
            image (np.ndarray): Input photo (BGR or Grayscale, uint8)
            sensitivity (Optional[float]): Overrides default sensitivity in [0.05, 1.0]
            
        Returns:
            np.ndarray: Binary damage mask (H, W) uint8 (255=defect, 0=clean)
        """
        bgr, gray = self._preprocess(image)
        curr_sens = self.sensitivity if sensitivity is None else max(0.05, min(1.0, sensitivity))

        combined_response = np.zeros_like(gray, dtype=np.uint8)

        # 1. Light scratch detection (Top-Hat)
        if self.detect_light_scratches:
            top_resp = self._compute_tophat_response(gray)
            combined_response = np.maximum(combined_response, top_resp)

        # 2. Dark crack detection (Black-Hat)
        if self.detect_dark_cracks:
            black_resp = self._compute_blackhat_response(gray)
            combined_response = np.maximum(combined_response, black_resp)

        # 3. Dynamic Thresholding
        initial_binary = self._threshold_response(combined_response, sensitivity=curr_sens)

        # 4. Geometric Contour Filtering
        final_mask = self._filter_contours(initial_binary, gray)

        # Guarantee dimensions match original image exactly
        assert final_mask.shape[:2] == image.shape[:2], "Mask dimensions must match input image exactly!"
        return final_mask

    @staticmethod
    def create_overlay(
        image: np.ndarray,
        mask: np.ndarray,
        color: Tuple[int, int, int] = (0, 0, 255),
        alpha: float = 0.55
    ) -> np.ndarray:
        """
        Renders the detected binary damage mask as a colored semi-transparent overlay.
        
        Args:
            image (np.ndarray): Original BGR or Grayscale photograph
            mask (np.ndarray): Binary damage mask (H, W) uint8
            color (Tuple[int, int, int]): Overlay color in BGR (default: Red (0, 0, 255))
            alpha (float): Blending transparency in [0.0, 1.0]
            
        Returns:
            np.ndarray: BGR composite with highlighted damage regions
        """
        if image.ndim == 2:
            base = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        else:
            base = image.copy()

        overlay = base.copy()
        mask_binary = (mask > 0).astype(bool)
        overlay[mask_binary] = color

        composite = cv2.addWeighted(overlay, alpha, base, 1.0 - alpha, 0)
        return composite

    @staticmethod
    def create_visual_comparison(
        image: np.ndarray,
        mask: np.ndarray,
        overlay: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Generates a 3-panel horizontal composite: [Original Image | Binary Mask | Red Overlay]
        with clear label banners for visual inspection.
        """
        if image.ndim == 2:
            img_bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        else:
            img_bgr = image.copy()

        h, w = img_bgr.shape[:2]
        mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        if overlay is None:
            overlay = DefectDetector.create_overlay(img_bgr, mask)

        banner_height = 36
        panels = []
        titles = ["Original Photograph", "Detected Damage Mask", "Overlay Inspection"]

        for panel, title in zip([img_bgr, mask_bgr, overlay], titles):
            p = panel.copy()
            # Top banner bar
            cv2.rectangle(p, (0, 0), (w, banner_height), (24, 24, 24), -1)
            cv2.putText(
                p, title, (12, banner_height - 11),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (240, 240, 240), 1, cv2.LINE_AA
            )
            panels.append(p)

        composite = np.hstack(panels)
        return composite

    def save_inspection_results(
        self,
        output_dir: Path,
        prefix: str,
        image: np.ndarray,
        mask: np.ndarray
    ) -> Dict[str, str]:
        """Saves mask, overlay, and 3-panel comparison to disk for inspection."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        mask_path = output_dir / f"{prefix}_mask.png"
        overlay_path = output_dir / f"{prefix}_overlay.png"
        comp_path = output_dir / f"{prefix}_comparison.png"

        overlay = self.create_overlay(image, mask)
        comparison = self.create_visual_comparison(image, mask, overlay)

        cv2.imwrite(str(mask_path), mask)
        cv2.imwrite(str(overlay_path), overlay)
        cv2.imwrite(str(comp_path), comparison)

        return {
            "mask_path": str(mask_path),
            "overlay_path": str(overlay_path),
            "comparison_path": str(comp_path)
        }
