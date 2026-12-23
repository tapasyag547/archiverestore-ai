"""
ArchiveRestore AI — Dataset Loader & Validation Engine
======================================================
Manages dataset discovery, paired loading (damaged/clean/mask), dimension verification,
image integrity validation, and automated CSV summary generation.
"""

import os
import csv
import cv2
import numpy as np
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Any


@dataclass
class DatasetSample:
    """Represents a single paired sample in an archive dataset."""
    dataset_name: str
    sample_id: str
    damaged_path: Path
    clean_path: Optional[Path] = None
    mask_path: Optional[Path] = None
    height: Optional[int] = None
    width: Optional[int] = None
    channels: Optional[int] = None
    file_size_kb: Optional[float] = None
    is_valid: bool = False
    status: str = "PENDING"
    notes: str = ""


class ArchiveDatasetLoader:
    """
    Scans, validates, and loads vintage photograph datasets.
    Supports paired damaged/clean restoration benchmarks and binary damage masks.
    """

    # Provenance classifications
    DATASET_METADATA = {
        "film_damage_restoration": {
            "type": "REAL_DOWNLOADED",
            "source": "Figshare (DOI: 10.6084/m9.figshare.21803304)",
            "paper": "Ivanova, Williamson, & Henderson (Eurographics 2023 / CGF 2022)",
            "license": "CC BY 4.0",
            "official_status": "Verified Real 4K Archival Film Scans (Masks are Approximate Derived Masks)"
        },
        "openphoto_restore": {
            "type": "UNVERIFIED",
            "source": "Unverified (No official standalone 5,000 paired dataset repository established)",
            "paper": "N/A (Wan et al. CVPR 2020 used unpaired synthesis, not a 5k paired ground-truth download)",
            "license": "Unverified",
            "official_status": "Unverified Remote Dataset (Local: Synthetic Smoke Test Only)"
        },
        "film_damage_simulator": {
            "type": "SYNTHETIC_TEST_SAMPLE",
            "source": "GitHub: daniela997/FilmDamageSimulator (Figshare: 21815844)",
            "paper": "Ivanova, Williamson, & Henderson (Eurographics 2023)",
            "license": "MIT / CC BY 4.0",
            "official_status": "Verified Simulation Framework (Local: Synthetic Smoke Test Only)"
        },
        "sidl": {
            "type": "SYNTHETIC_TEST_SAMPLE",
            "source": "GitHub: scy1225/SIDL (AAAI 2025)",
            "paper": "Choi, Park, Kim et al. (AAAI 2025)",
            "license": "Academic Research Use",
            "official_status": "Verified Dirty-Lens Benchmark (Local: Synthetic Smoke Test Only)"
        },
        "mlrn": {
            "type": "UNVERIFIED_CONCEPTUAL",
            "source": "Conceptual Multi-Level Real Noise / Vintage Grain Archive",
            "paper": "N/A (Conceptual category; literature uses SIDD/DND/PolyU)",
            "license": "Public Domain / Research",
            "official_status": "Unverified Standalone Acronym (Local: Synthetic Smoke Test Only)"
        }
    }

    KNOWN_DATASETS = list(DATASET_METADATA.keys())
    FOLDER_MAP = {
        "film_damage_restoration": {"damaged": "damaged", "clean": "restored", "mask": "masks"},
        "openphoto_restore":       {"damaged": "damaged", "clean": "clean",    "mask": "masks"},
        "film_damage_simulator":   {"damaged": "damaged", "clean": "clean",    "mask": "masks"},
        "sidl":                    {"damaged": "damaged", "clean": "clean",    "mask": "masks"},
        "mlrn":                    {"damaged": "noisy",   "clean": "reference","mask": "masks"},
    }

    def __init__(self, data_root: Path):
        self.data_root = Path(data_root)
        self.samples: Dict[str, List[DatasetSample]] = {d: [] for d in self.DATASET_METADATA.keys()}

    def scan_dataset(self, dataset_name: str) -> List[DatasetSample]:
        """Scans a specific dataset folder, discovers pairs, and validates integrity."""
        dataset_dir = self.data_root / dataset_name
        if not dataset_dir.exists():
            return []

        folder_cfg = self.FOLDER_MAP.get(dataset_name, {
            "damaged": "damaged", "clean": "clean", "mask": "masks"
        })

        damaged_dir = dataset_dir / folder_cfg["damaged"]
        clean_dir = dataset_dir / folder_cfg["clean"]
        mask_dir = dataset_dir / folder_cfg.get("mask", "masks")

        if not damaged_dir.exists():
            return []

        discovered = []
        valid_exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}

        damaged_files = sorted([
            f for f in damaged_dir.iterdir()
            if f.is_file() and f.suffix.lower() in valid_exts
        ])

        for d_file in damaged_files:
            stem = d_file.stem
            # Locate matching clean file
            c_file = None
            if clean_dir.exists():
                for ext in valid_exts:
                    candidate = clean_dir / f"{stem}{ext}"
                    if candidate.exists():
                        c_file = candidate
                        break

            # Locate matching mask file
            m_file = None
            if mask_dir.exists():
                for ext in [".png", ".bmp", ".tif", ".tiff"]:
                    candidate = mask_dir / f"{stem}{ext}"
                    if candidate.exists():
                        m_file = candidate
                        break
                    # Also check for _mask suffix
                    candidate_suffix = mask_dir / f"{stem}_mask{ext}"
                    if candidate_suffix.exists():
                        m_file = candidate_suffix
                        break

            sample = self.validate_and_build_sample(
                dataset_name=dataset_name,
                sample_id=stem,
                damaged_path=d_file,
                clean_path=c_file,
                mask_path=m_file
            )
            discovered.append(sample)

        self.samples[dataset_name] = discovered
        return discovered

    def scan_all(self) -> Dict[str, List[DatasetSample]]:
        """Scans all known datasets in the data root."""
        for ds in self.KNOWN_DATASETS:
            self.scan_dataset(ds)
        return self.samples

    def validate_and_build_sample(
        self,
        dataset_name: str,
        sample_id: str,
        damaged_path: Path,
        clean_path: Optional[Path],
        mask_path: Optional[Path]
    ) -> DatasetSample:
        """Validates file integrity, dimensions, channel depth, and mask values."""
        sample = DatasetSample(
            dataset_name=dataset_name,
            sample_id=sample_id,
            damaged_path=damaged_path,
            clean_path=clean_path,
            mask_path=mask_path
        )

        # 1. Inspect damaged file
        if not damaged_path.exists():
            sample.status = "ERROR"
            sample.notes = "Damaged file missing"
            return sample

        sample.file_size_kb = round(damaged_path.stat().st_size / 1024.0, 1)

        d_img = cv2.imread(str(damaged_path), cv2.IMREAD_UNCHANGED)
        if d_img is None:
            sample.status = "CORRUPT"
            sample.notes = "Damaged image file unreadable/corrupt"
            return sample

        h, w = d_img.shape[:2]
        c = 1 if d_img.ndim == 2 else d_img.shape[2]
        sample.height = h
        sample.width = w
        sample.channels = c

        notes = []

        # 2. Inspect clean reference file (if expected)
        if clean_path is not None and clean_path.exists():
            c_img = cv2.imread(str(clean_path), cv2.IMREAD_UNCHANGED)
            if c_img is None:
                sample.status = "CORRUPT_CLEAN"
                sample.notes = "Clean reference file unreadable/corrupt"
                return sample
            if c_img.shape[:2] != (h, w):
                sample.status = "DIMENSION_MISMATCH"
                sample.notes = f"Clean dimension {c_img.shape[:2]} != damaged {(h, w)}"
                return sample
        elif clean_path is None:
            notes.append("Unpaired (No ground truth)")

        # 3. Inspect mask file (if present)
        if mask_path is not None and mask_path.exists():
            m_img = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if m_img is None:
                sample.status = "CORRUPT_MASK"
                sample.notes = "Mask file unreadable/corrupt"
                return sample
            if m_img.shape[:2] != (h, w):
                sample.status = "MASK_DIMENSION_MISMATCH"
                sample.notes = f"Mask dimension {m_img.shape[:2]} != damaged {(h, w)}"
                return sample

            # Validate binary range
            unique_vals = set(np.unique(m_img))
            if not unique_vals.issubset({0, 255}):
                notes.append("Non-binary mask (values outside {0, 255})")

        sample.is_valid = True
        sample.status = "VALID"
        if dataset_name == "film_damage_restoration":
            notes.append("Real 4K scan (mask is approximate derived mask from pixel diff)")
        sample.notes = "; ".join(notes) if notes else "Verified clean/valid"
        return sample

    def load_pair(
        self,
        sample: DatasetSample
    ) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Loads the actual image arrays for a validated sample.
        Returns: (damaged_bgr, clean_bgr_or_None, mask_or_None)
        """
        if not sample.is_valid:
            raise ValueError(f"Cannot load invalid sample {sample.sample_id}: {sample.notes}")

        damaged = cv2.imread(str(sample.damaged_path), cv2.IMREAD_COLOR)
        clean = cv2.imread(str(sample.clean_path), cv2.IMREAD_COLOR) if sample.clean_path else None
        mask = cv2.imread(str(sample.mask_path), cv2.IMREAD_GRAYSCALE) if sample.mask_path else None

        return damaged, clean, mask

    def export_summary_csv(self, output_csv_path: Path) -> Path:
        """Exports a full summary of all discovered samples to CSV."""
        output_csv_path = Path(output_csv_path)
        output_csv_path.parent.mkdir(parents=True, exist_ok=True)

        fieldnames = [
            "dataset",
            "provenance_type",
            "provenance_source",
            "sample_id",
            "damaged_file",
            "clean_file",
            "mask_file",
            "resolution",
            "channels",
            "file_size_kb",
            "status",
            "notes"
        ]

        with open(output_csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()

            for ds_name, sample_list in self.samples.items():
                meta = self.DATASET_METADATA.get(ds_name, {})
                for s in sample_list:
                    res_str = f"{s.width}x{s.height}" if s.width and s.height else "N/A"
                    writer.writerow({
                        "dataset": ds_name,
                        "provenance_type": meta.get("type", "UNKNOWN"),
                        "provenance_source": meta.get("source", "N/A"),
                        "sample_id": s.sample_id,
                        "damaged_file": s.damaged_path.name,
                        "clean_file": s.clean_path.name if s.clean_path else "None",
                        "mask_file": s.mask_path.name if s.mask_path else "None",
                        "resolution": res_str,
                        "channels": s.channels or "N/A",
                        "file_size_kb": s.file_size_kb or 0.0,
                        "status": s.status,
                        "notes": s.notes
                    })

        return output_csv_path
