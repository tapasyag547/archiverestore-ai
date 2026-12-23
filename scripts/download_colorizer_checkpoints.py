"""
ArchiveRestore AI — Milestone 4.4 Checkpoint Acquisition & Hash Verification
============================================================================
Downloads the official Richard Zhang colorization checkpoints:
1. siggraph17-df00044c.pth
2. colorization_release_v2-9b330a0b.pth
Calculates and records local SHA-256 checksums, byte counts, and metadata in
weights/colorizer/checkpoint_manifest.json.
"""

import os
import sys
import hashlib
import json
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = ROOT / "weights" / "colorizer"
WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

CHECKPOINTS = {
    "siggraph17": {
        "filename": "siggraph17-df00044c.pth",
        "url": "https://colorizers.s3.us-east-2.amazonaws.com/siggraph17-df00044c.pth",
        "expected_hash_prefix": "df00044c",
        "description": "Real-Time User-Guided Image Colorization (SIGGRAPH 2017) continuous regression model"
    },
    "eccv16": {
        "filename": "colorization_release_v2-9b330a0b.pth",
        "url": "https://colorizers.s3.us-east-2.amazonaws.com/colorization_release_v2-9b330a0b.pth",
        "expected_hash_prefix": "9b330a0b",
        "description": "Colorful Image Colorization (ECCV 2016) quantized classification model"
    }
}


def compute_sha256(filepath: Path) -> str:
    sha = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(1024 * 1024):
            sha.update(chunk)
    return sha.hexdigest()


def download_checkpoints():
    print("=" * 80)
    print("ARCHIVERESTORE AI — COLORIZATION CHECKPOINT ACQUISITION")
    print("=" * 80)

    manifest = {}

    for key, info in CHECKPOINTS.items():
        dst = WEIGHTS_DIR / info["filename"]
        url = info["url"]

        if not dst.exists() or dst.stat().st_size == 0:
            print(f"\nDownloading {info['filename']} from {url}...")
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req) as resp, open(dst, "wb") as out_file:
                total_len = resp.getheader("content-length")
                total_size = int(total_len) if total_len else 0
                downloaded = 0
                while chunk := resp.read(64 * 1024):
                    out_file.write(chunk)
                    downloaded += len(chunk)
                    if total_size > 0:
                        pct = (downloaded / total_size) * 100
                        print(f"\r  Progress: {pct:.1f}% ({downloaded / 1024 / 1024:.1f} MB)", end="", flush=True)
            print()
        else:
            print(f"\n{info['filename']} already exists locally ({dst.stat().st_size / 1024 / 1024:.1f} MB).")

        local_size = dst.stat().st_size
        local_hash = compute_sha256(dst)
        print(f"  File size: {local_size:,} bytes ({local_size / 1024 / 1024:.2f} MB)")
        print(f"  SHA-256:   {local_hash}")

        # Verify hash suffix match
        prefix = info["expected_hash_prefix"]
        assert prefix in local_hash, f"Hash prefix {prefix} not found in computed SHA-256 {local_hash}!"
        print(f"  Integrity: Verified against official filename hash component '{prefix}'.")

        manifest[key] = {
            "filename": info["filename"],
            "url": info["url"],
            "bytes": local_size,
            "sha256": local_hash,
            "description": info["description"]
        }

    manifest_path = WEIGHTS_DIR / "checkpoint_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nManifest successfully written to {manifest_path}")


if __name__ == "__main__":
    download_checkpoints()
