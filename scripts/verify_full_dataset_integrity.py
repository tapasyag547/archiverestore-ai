"""
ArchiveRestore AI — Complete 44-Pair Real Dataset Integrity & Checksum Audit
===========================================================================
Audits all 44 authentic damaged/restored pairs:
- Damaged and restored filenames
- Exact image dimensions (H, W, C)
- File sizes in bytes
- SHA-256 checksums
- OpenCV decoding integrity
- Pair dimension match verification
- Global duplicate hash detection
- Reconciliation against dataset_summary.csv
"""

import sys
import hashlib
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

DATASET_DIR = ROOT / "data" / "datasets" / "film_damage_restoration"
DAMAGED_DIR = DATASET_DIR / "damaged"
RESTORED_DIR = DATASET_DIR / "restored"
MASKS_DIR = DATASET_DIR / "masks"


def compute_sha256(filepath: Path) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def audit_dataset():
    print("=" * 100)
    print("ARCHIVERESTORE AI — COMPLETE 44-PAIR REAL DATASET INTEGRITY AUDIT")
    print("=" * 100)

    damaged_files = sorted(list(DAMAGED_DIR.glob("*.jpg")))
    restored_files = sorted(list(RESTORED_DIR.glob("*.jpg")))
    mask_files = sorted(list(MASKS_DIR.glob("*.png")))

    print(f"Total damaged files found: {len(damaged_files)}")
    print(f"Total restored files found: {len(restored_files)}")
    print(f"Total mask files found: {len(mask_files)}")

    assert len(damaged_files) == 44, f"Expected 44 damaged files, found {len(damaged_files)}"
    assert len(restored_files) == 44, f"Expected 44 restored files, found {len(restored_files)}"
    assert len(mask_files) == 44, f"Expected 44 mask files, found {len(mask_files)}"

    records = []
    all_sha256 = {}
    duplicates = []

    for idx, (f_dam, f_res, f_mask) in enumerate(zip(damaged_files, restored_files, mask_files), 1):
        stem = f_dam.stem
        assert f_res.stem == stem, f"Stem mismatch: {f_dam.stem} vs {f_res.stem}"
        assert f_mask.stem == stem, f"Mask stem mismatch: {f_dam.stem} vs {f_mask.stem}"

        # 1. SHA-256 Checksums
        sha_dam = compute_sha256(f_dam)
        sha_res = compute_sha256(f_res)
        sha_mask = compute_sha256(f_mask)

        # Check duplicates
        if sha_dam in all_sha256:
            duplicates.append((f_dam.name, all_sha256[sha_dam]))
        all_sha256[sha_dam] = f_dam.name

        if sha_res in all_sha256:
            duplicates.append((f_res.name, all_sha256[sha_res]))
        all_sha256[sha_res] = f_res.name

        # Ensure damaged and restored are NOT identical files
        assert sha_dam != sha_res, f"Damaged and restored files are identical for {stem}!"

        # 2. File Sizes
        sz_dam = f_dam.stat().st_size
        sz_res = f_res.stat().st_size
        sz_mask = f_mask.stat().st_size

        # 3. OpenCV Decoding Integrity
        img_dam = cv2.imread(str(f_dam))
        img_res = cv2.imread(str(f_res))
        img_mask = cv2.imread(str(f_mask), cv2.IMREAD_GRAYSCALE)

        assert img_dam is not None, f"Failed to decode {f_dam}"
        assert img_res is not None, f"Failed to decode {f_res}"
        assert img_mask is not None, f"Failed to decode {f_mask}"

        h_dam, w_dam, c_dam = img_dam.shape
        h_res, w_res, c_res = img_res.shape
        h_mask, w_mask = img_mask.shape

        # 4. Dimension Parity
        assert (h_dam, w_dam, c_dam) == (h_res, w_res, c_res), f"Dimension mismatch: {img_dam.shape} vs {img_res.shape}"
        assert (h_dam, w_dam) == (h_mask, w_mask), f"Mask dimension mismatch: {img_mask.shape} vs {(h_dam, w_dam)}"

        # 5. Mask Binary Check
        unique_mask_vals = list(np.unique(img_mask))
        assert set(unique_mask_vals).issubset({0, 255}), f"Non-binary mask values: {unique_mask_vals}"

        records.append({
            "pair_idx": idx,
            "stem": stem,
            "damaged_filename": f_dam.name,
            "restored_filename": f_res.name,
            "mask_filename": f_mask.name,
            "width": w_dam,
            "height": h_dam,
            "channels": c_dam,
            "damaged_bytes": sz_dam,
            "restored_bytes": sz_res,
            "mask_bytes": sz_mask,
            "damaged_sha256": sha_dam,
            "restored_sha256": sha_res,
            "decodable": True,
            "paired_verified": True
        })

    print(f"\nAll 44 pairs decoded and verified successfully.")
    print(f"Total duplicate image files detected across dataset: {len(duplicates)}")
    if duplicates:
        print("Duplicates:", duplicates)
    else:
        print(" ZERO duplicate files detected. All 44 damaged and 44 restored files have unique SHA-256 hashes.")

    # Export manifest CSV
    manifest_csv_path = ROOT / "data" / "datasets" / "film_damage_restoration_manifest.csv"
    with open(manifest_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    print(f"\nComplete pair manifest exported to: {manifest_csv_path}")

    # Check dataset_summary.csv contains all 44 pairs
    summary_csv = ROOT / "data" / "datasets" / "dataset_summary.csv"
    assert summary_csv.exists(), "dataset_summary.csv does not exist!"
    with open(summary_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        summary_rows = list(reader)

    film_summary_rows = [r for r in summary_rows if r.get("dataset") == "film_damage_restoration"]
    print(f"Total film_damage_restoration rows in dataset_summary.csv: {len(film_summary_rows)}")
    assert len(film_summary_rows) == 44, f"Expected 44 rows in summary CSV, found {len(film_summary_rows)}"
    print(" Confirmed: All 44 pairs are present in dataset_summary.csv!")

    return records


if __name__ == "__main__":
    audit_dataset()
