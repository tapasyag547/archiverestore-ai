"""
ArchiveRestore AI — Real Film Damage Restoration Dataset Complete Downloader
===========================================================================
Downloads and verifies all 44 authentic 4K damaged/restored pairs from Figshare Article 21803304.
Preserves existing verified pairs, generates approximate derived masks, and validates dimensions.
"""

import sys
import time
import requests
from pathlib import Path

# Add project root to path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

DATASET_DIR = ROOT / "data" / "datasets" / "film_damage_restoration"
DAMAGED_DIR = DATASET_DIR / "damaged"
RESTORED_DIR = DATASET_DIR / "restored"
MASKS_DIR = DATASET_DIR / "masks"

for d in [DAMAGED_DIR, RESTORED_DIR, MASKS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

ARTICLE_URL = "https://api.figshare.com/v2/articles/21803304"


def fetch_file_registry():
    """Queries Figshare API and maps all 44 pairs (damaged and restored)."""
    r = requests.get(ARTICLE_URL, timeout=15)
    r.raise_for_status()
    all_files = r.json().get("files", [])

    damaged_map = {}
    restored_map = {}

    for f in all_files:
        name = f["name"]
        if name.endswith("_restored.jpg"):
            stem = name[:-len("_restored.jpg")]
            restored_map[stem] = f
        elif name.endswith(".jpg"):
            stem = name[:-len(".jpg")]
            damaged_map[stem] = f

    pairs = {}
    for stem in sorted(damaged_map.keys()):
        if stem in restored_map:
            pairs[stem] = {
                "stem": stem,
                "damaged_file": damaged_map[stem],
                "restored_file": restored_map[stem],
            }
        else:
            print(f"Warning: No matching restored file found for {stem}")

    return pairs


def download_file(url: str, dest_path: Path, expected_size: int = None, retries: int = 3):
    """Downloads a file in streaming chunks with retries."""
    if dest_path.exists() and dest_path.stat().st_size > 100000:
        if expected_size is None or dest_path.stat().st_size == expected_size:
            # Check OpenCV decodable
            test_img = cv2.imread(str(dest_path))
            if test_img is not None:
                return True

    for attempt in range(retries):
        try:
            r = requests.get(url, stream=True, timeout=30)
            r.raise_for_status()
            with open(dest_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=1024 * 512):
                    if chunk:
                        f.write(chunk)
            # Verify file decodable
            test_img = cv2.imread(str(dest_path))
            if test_img is not None:
                return True
        except Exception as e:
            print(f"  Attempt {attempt + 1} failed for {dest_path.name}: {e}")
            time.sleep(2)

    return False


def compute_derived_mask(dam_img: np.ndarray, res_img: np.ndarray, threshold: int = 12) -> np.ndarray:
    """Computes approximate derived difference mask."""
    diff = cv2.absdiff(dam_img, res_img)
    diff_gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(diff_gray, threshold, 255, cv2.THRESH_BINARY)
    # Morphological clean
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_DILATE, kernel, iterations=1)
    return mask


def main():
    print("=" * 80)
    print("ARCHIVERESTORE AI — COMPLETE 44-PAIR REAL FILM DATASET DOWNLOAD & VERIFICATION")
    print("=" * 80)

    pairs = fetch_file_registry()
    print(f"Discovered {len(pairs)} pairs in Figshare Article 21803304.")
    assert len(pairs) == 44, f"Expected 44 pairs, found {len(pairs)}"

    total_downloaded = 0
    total_skipped = 0
    verification_records = []

    for idx, (stem, pair_info) in enumerate(pairs.items(), 1):
        dam_dest = DAMAGED_DIR / f"{stem}.jpg"
        res_dest = RESTORED_DIR / f"{stem}.jpg"
        mask_dest = MASKS_DIR / f"{stem}.png"

        dam_f = pair_info["damaged_file"]
        res_f = pair_info["restored_file"]

        # Download damaged image
        dam_exists = dam_dest.exists() and dam_dest.stat().st_size > 100000
        if not dam_exists:
            print(f"[{idx:02d}/44] Downloading Damaged: {stem}.jpg ({dam_f['size'] / 1024 / 1024:.2f} MB)...")
            ok_dam = download_file(dam_f["download_url"], dam_dest, dam_f["size"])
            assert ok_dam, f"Failed to download damaged image {dam_dest}"
            total_downloaded += 1
        else:
            total_skipped += 1

        # Download restored image
        res_exists = res_dest.exists() and res_dest.stat().st_size > 100000
        if not res_exists:
            print(f"[{idx:02d}/44] Downloading Restored: {stem}.jpg ({res_f['size'] / 1024 / 1024:.2f} MB)...")
            ok_res = download_file(res_f["download_url"], res_dest, res_f["size"])
            assert ok_res, f"Failed to download restored image {res_dest}"
            total_downloaded += 1
        else:
            total_skipped += 1

        # Read images and verify
        img_dam = cv2.imread(str(dam_dest))
        img_res = cv2.imread(str(res_dest))

        assert img_dam is not None, f"Corrupted damaged image: {dam_dest}"
        assert img_res is not None, f"Corrupted restored image: {res_dest}"
        assert img_dam.shape == img_res.shape, f"Dimension mismatch for {stem}: {img_dam.shape} vs {img_res.shape}"

        h, w = img_dam.shape[:2]

        # Generate or verify approximate mask
        if not mask_dest.exists() or mask_dest.stat().st_size == 0:
            mask = compute_derived_mask(img_dam, img_res)
            cv2.imwrite(str(mask_dest), mask)
        else:
            mask = cv2.imread(str(mask_dest), cv2.IMREAD_GRAYSCALE)

        assert mask.shape == (h, w), f"Mask dimension mismatch for {stem}: {mask.shape} vs {(h, w)}"
        mask_pixels = int((mask > 0).sum())
        total_pixels = h * w
        mask_pct = (mask_pixels * 100.0) / total_pixels

        # Difference check: Confirm damaged and restored images are genuinely different
        diff = cv2.absdiff(img_dam, img_res)
        diff_max = int(diff.max())
        diff_mean = float(diff.mean())
        diff_changed_pixels = int((diff > 10).sum())
        assert diff_max > 10 and diff_changed_pixels > 20, (
            f"Images appear identical for {stem}! Max diff: {diff_max}, changed pixels: {diff_changed_pixels}"
        )

        verification_records.append({
            "idx": idx,
            "stem": stem,
            "width": w,
            "height": h,
            "megapixels": (w * h) / 1_000_000,
            "dam_bytes": dam_dest.stat().st_size,
            "res_bytes": res_dest.stat().st_size,
            "diff_mean": diff_mean,
            "mask_pct": mask_pct
        })

        if idx % 5 == 0 or idx == 44:
            print(f" Verified {idx}/44 pairs: {stem} ({w}x{h}, {mask_pct:.2f}% defect mask, delta={diff_mean:.2f})")

    print("\n" + "=" * 80)
    print("VERIFICATION SUMMARY FOR ALL 44 REAL FILM PAIRS")
    print("=" * 80)
    print(f"Total pairs verified: {len(verification_records)}")
    print(f"Files downloaded this run: {total_downloaded}")
    print(f"Files preserved from cache: {total_skipped}")

    total_dam_mb = sum(r["dam_bytes"] for r in verification_records) / (1024 * 1024)
    total_res_mb = sum(r["res_bytes"] for r in verification_records) / (1024 * 1024)
    total_mb = total_dam_mb + total_res_mb
    print(f"Total dataset disk footprint: {total_mb:.2f} MB (Damaged: {total_dam_mb:.2f} MB, Restored: {total_res_mb:.2f} MB)")

    print("\nResolution Distribution:")
    resolutions = set((r["width"], r["height"]) for r in verification_records)
    for res in sorted(resolutions):
        count = sum(1 for r in verification_records if (r["width"], r["height"]) == res)
        print(f"  {res[0]}x{res[1]}: {count} pairs")

    print("\nAll 44 authentic real film pairs successfully downloaded, verified, and indexed!")


if __name__ == "__main__":
    main()
