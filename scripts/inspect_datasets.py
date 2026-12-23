#!/usr/bin/env python
"""
ArchiveRestore AI — Dataset Inspection & Management Utility
============================================================
Scans dataset directories, validates sample pairs, checks dimension parity,
verifies binary masks, and generates summary CSV reports.

Usage:
  python scripts/inspect_datasets.py
  python scripts/inspect_datasets.py --generate-samples
  python scripts/inspect_datasets.py --dataset openphoto_restore
"""

import sys
import argparse
import cv2
import numpy as np
from pathlib import Path

# Add project root to sys.path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.utils.dataset_loader import ArchiveDatasetLoader


def generate_initial_test_subset(data_root: Path):
    """
    Generates small representative test samples for each of the 5 datasets
    to populate directory schemas and test verification pipelines without
    auto-downloading large multi-gigabyte archives.
    """
    print("\n[*] Initializing small test subset across all 5 datasets...")
    np.random.seed(42)

    def _make_base_scene(h=512, w=512):
        img = np.zeros((h, w, 3), dtype=np.uint8)
        # Gradient background
        for i in range(h):
            val = int(50 + 130 * (i / h))
            img[i, :, :] = (val, val, val)
        # Add scene structures (e.g. vintage building silhouette)
        cv2.rectangle(img, (80, 200), (220, 500), (90, 80, 70), -1)
        cv2.rectangle(img, (260, 150), (440, 500), (110, 100, 90), -1)
        cv2.circle(img, (150, 120), 40, (220, 220, 200), -1)
        return img

    datasets_config = {
        "film_damage_restoration": {
            "damaged_dir": "damaged", "clean_dir": "restored", "mask_dir": "masks",
            "samples": [
                ("film_archive_001", "tears_and_bleach"),
                ("film_archive_002", "perforation_crack")
            ]
        },
        "openphoto_restore": {
            "damaged_dir": "damaged", "clean_dir": "clean", "mask_dir": "masks",
            "samples": [
                ("openphoto_0001", "cross_scratch"),
                ("openphoto_0002", "dust_and_scrapes")
            ]
        },
        "film_damage_simulator": {
            "damaged_dir": "damaged", "clean_dir": "clean", "mask_dir": "masks",
            "samples": [
                ("sim_frame_0100", "multi_line_scratches"),
                ("sim_frame_0200", "emulsion_blotches")
            ]
        },
        "sidl": {
            "damaged_dir": "damaged", "clean_dir": "clean", "mask_dir": None,
            "samples": [
                ("sidl_lens_dirt_01", "water_dust_spots"),
                ("sidl_lens_dirt_02", "smudge_occlusion")
            ]
        },
        "mlrn": {
            "damaged_dir": "noisy", "clean_dir": "reference", "mask_dir": None,
            "samples": [
                ("mlrn_vintage_001", "heavy_silver_grain"),
                ("mlrn_vintage_002", "paper_texture_noise")
            ]
        }
    }

    for ds_name, cfg in datasets_config.items():
        base_dir = data_root / ds_name
        d_dir = base_dir / cfg["damaged_dir"]
        c_dir = base_dir / cfg["clean_dir"]
        m_dir = base_dir / cfg["mask_dir"] if cfg["mask_dir"] else None

        d_dir.mkdir(parents=True, exist_ok=True)
        c_dir.mkdir(parents=True, exist_ok=True)
        if m_dir:
            m_dir.mkdir(parents=True, exist_ok=True)

        for s_id, s_type in cfg["samples"]:
            clean = _make_base_scene(512, 512)
            damaged = clean.copy()
            mask = np.zeros((512, 512), dtype=np.uint8)

            if "scratch" in s_type or "crack" in s_type or "tears" in s_type:
                cv2.line(damaged, (60, 80), (450, 420), (245, 245, 245), 2)
                cv2.line(mask, (60, 80), (450, 420), 255, 2)
                cv2.line(damaged, (400, 70), (120, 440), (20, 20, 20), 2)
                cv2.line(mask, (400, 70), (120, 440), 255, 2)

            if "dust" in s_type or "spots" in s_type or "blotches" in s_type:
                for _ in range(15):
                    cx, cy = np.random.randint(50, 450), np.random.randint(50, 450)
                    r = np.random.randint(2, 6)
                    cv2.circle(damaged, (cx, cy), r, (15, 15, 15), -1)
                    cv2.circle(mask, (cx, cy), r, 255, -1)

            if "grain" in s_type or "noise" in s_type:
                noise = np.random.normal(0, 18.0, clean.shape).astype(np.float32)
                damaged = np.clip(clean.astype(np.float32) + noise, 0, 255).astype(np.uint8)

            cv2.imwrite(str(c_dir / f"{s_id}.png"), clean)
            cv2.imwrite(str(d_dir / f"{s_id}.png"), damaged)
            if m_dir:
                cv2.imwrite(str(m_dir / f"{s_id}.png"), mask)

    print("[+] Test sample subsets successfully created.")


def main():
    parser = argparse.ArgumentParser(description="ArchiveRestore AI Dataset Inspector")
    parser.add_argument("--data-dir", type=str, default="data/datasets", help="Path to datasets root")
    parser.add_argument("--dataset", type=str, default=None, help="Inspect a specific dataset only")
    parser.add_argument("--export-csv", type=str, default="data/datasets/dataset_summary.csv", help="Path to export CSV")
    parser.add_argument("--generate-samples", action="store_true", help="Populate initial test subset")

    args = parser.parse_args()
    data_root = project_root / args.data_dir

    if args.generate_samples:
        generate_initial_test_subset(data_root)

    loader = ArchiveDatasetLoader(data_root=data_root)

    print("\n" + "=" * 90)
    print("ARCHIVERESTORE AI — DATASET INFRASTRUCTURE INSPECTION REPORT")
    print("=" * 90)

    if args.dataset:
        datasets_to_scan = [args.dataset]
        loader.scan_dataset(args.dataset)
    else:
        datasets_to_scan = loader.KNOWN_DATASETS
        loader.scan_all()

    header = f"{'Dataset Name':<25} | {'Category':<22} | {'Samples':<7} | {'Paired':<7} | {'Masks':<6} | {'Avg Resolution':<14} | {'Status':<7}"
    print(header)
    print("-" * 105)

    total_samples = 0
    total_valid = 0

    for ds_name in datasets_to_scan:
        meta = loader.DATASET_METADATA.get(ds_name, {})
        cat_str = meta.get("type", "UNKNOWN")
        samples = loader.samples.get(ds_name, [])
        num_samples = len(samples)
        num_paired = sum(1 for s in samples if s.clean_path is not None)
        num_masks = sum(1 for s in samples if s.mask_path is not None)
        valid_samples = [s for s in samples if s.is_valid]

        if valid_samples and valid_samples[0].width and valid_samples[0].height:
            res_str = f"{valid_samples[0].width}x{valid_samples[0].height}"
        else:
            res_str = "None"

        ds_status = "VALID" if (num_samples > 0 and len(valid_samples) == num_samples) else ("EMPTY" if num_samples == 0 else "PARTIAL")

        print(
            f"{ds_name:<25} | "
            f"{cat_str:<22} | "
            f"{num_samples:<7} | "
            f"{num_paired:<7} | "
            f"{num_masks:<6} | "
            f"{res_str:<14} | "
            f"{ds_status:<7}"
        )

        total_samples += num_samples
        total_valid += len(valid_samples)

    print("=" * 90)
    print(f"Total Discovered Samples: {total_samples} (Valid: {total_valid})")

    csv_out = project_root / args.export_csv
    loader.export_summary_csv(csv_out)
    print(f"Exported Dataset Registry CSV: {csv_out}\n")


if __name__ == "__main__":
    main()
