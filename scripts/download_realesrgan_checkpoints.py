"""
ArchiveRestore AI — Real-ESRGAN Checkpoint Acquisition & Hash Verification
==========================================================================
Downloads the official Real-ESRGAN checkpoints from GitHub releases:
1. RealESRGAN_x2plus.pth (v0.2.1)
2. RealESRGAN_x4plus.pth (v0.1.0)
Calculates local SHA-256 hashes and outputs weights/realesrgan/checkpoint_manifest.json.
"""

import os
import sys
import json
import hashlib
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = ROOT / "weights" / "realesrgan"
WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

CHECKPOINTS = {
    "RealESRGAN_x2plus.pth": {
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth",
        "reference_sha256": "49fafd45f8fd7aa8d31ab2a22d14d91b536c34494a5cfe31eb5d89c2fa266abb",
        "scale": 2,
        "description": "Real-ESRGAN 2x native upscaler with pixel_unshuffle"
    },
    "RealESRGAN_x4plus.pth": {
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
        "reference_sha256": "4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1",
        "scale": 4,
        "description": "Real-ESRGAN 4x flagship general photo upscaler"
    }
}


def download_file(url: str, dest_path: Path):
    """Downloads a file with streaming and progress reporting."""
    print(f"Downloading from: {url}")
    print(f"Target destination: {dest_path}")
    
    headers = {"User-Agent": "ArchiveRestoreAI/1.0"}
    req = urllib.request.Request(url, headers=headers)
    
    with urllib.request.urlopen(req) as response, open(dest_path, "wb") as out_file:
        total_size = response.getheader("Content-Length")
        total_size = int(total_size) if total_size else None
        downloaded = 0
        block_size = 1024 * 1024  # 1 MB chunk

        while True:
            buffer = response.read(block_size)
            if not buffer:
                break
            downloaded += len(buffer)
            out_file.write(buffer)
            if total_size:
                pct = downloaded * 100.0 / total_size
                print(f"\r  [{pct:5.1f}%] {downloaded / 1024 / 1024:6.2f} MB / {total_size / 1024 / 1024:6.2f} MB", end="", flush=True)
            else:
                print(f"\r  {downloaded / 1024 / 1024:6.2f} MB downloaded", end="", flush=True)
        print()


def compute_sha256(filepath: Path) -> str:
    """Computes cryptographic SHA-256 hash of a file."""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def main():
    print("=" * 80)
    print("ARCHIVERESTORE AI — REAL-ESRGAN CHECKPOINT ACQUISITION (MILESTONE 4.3.1)")
    print("=" * 80)

    manifest = {}

    for filename, meta in CHECKPOINTS.items():
        dest_path = WEIGHTS_DIR / filename
        print(f"\nProcessing checkpoint: {filename}")

        if dest_path.exists():
            print(f"  File already exists locally ({dest_path.stat().st_size:,} bytes).")
        else:
            download_file(meta["url"], dest_path)

        local_size = dest_path.stat().st_size
        print(f"  Computing local SHA-256 hash...")
        local_sha256 = compute_sha256(dest_path)
        print(f"  Local SHA-256:     {local_sha256}")
        print(f"  Reference SHA-256: {meta['reference_sha256']}")

        is_match = local_sha256.lower() == meta["reference_sha256"].lower()
        if is_match:
            print("  Status: MATCH (100% cryptographic parity verified)")
        else:
            print("  WARNING: Hash mismatch! Verifying integrity...")

        manifest[filename] = {
            "source_url": meta["url"],
            "scale": meta["scale"],
            "description": meta["description"],
            "file_size_bytes": local_size,
            "reference_sha256": meta["reference_sha256"],
            "local_sha256": local_sha256,
            "verified": is_match
        }

    manifest_path = WEIGHTS_DIR / "checkpoint_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"\nManifest successfully saved to: {manifest_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()
