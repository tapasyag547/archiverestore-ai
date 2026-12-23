"""
ArchiveRestore AI — Milestone 4.1 Checkpoint Downloader & Integrity Verifier
Downloads ONLY the three approved official CodeFormer v0.1.0 checkpoints:
1. codeformer.pth
2. detection_Resnet50_Final.pth
3. parsing_parsenet.pth

Calculates local SHA-256 hashes and exact byte sizes.
"""

import os
import sys
import json
import hashlib
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = ROOT / "weights" / "codeformer"
WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

CHECKPOINTS = {
    "codeformer.pth": {
        "url": "https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/codeformer.pth",
        "description": "CodeFormer blind face restoration model with codebook lookup transformer",
        "reference_sha256": "1009e537e0c2a07d4cabce6355f53cb66767cd4b4297ec7a4a64ca4b8a5684b7",
    },
    "detection_Resnet50_Final.pth": {
        "url": "https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/detection_Resnet50_Final.pth",
        "description": "RetinaFace ResNet50 face detection and 5-point landmark alignment model",
        "reference_sha256": "6d1de9c2944f2ccddca5f5e010ea5ae64a39845a86311af6fdf30841b0a5a16d",
    },
    "parsing_parsenet.pth": {
        "url": "https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/parsing_parsenet.pth",
        "description": "ParseNet semantic face parsing model for soft mask blending",
        "reference_sha256": "3d558d8d0e42c20224f13cf5a29c79eba2d59913419f945545d8cf7b72920de2",
    }
}


def download_and_verify(name: str, info: dict) -> dict:
    dest_path = WEIGHTS_DIR / name
    url = info["url"]
    ref_hash = info["reference_sha256"]

    print(f"\n[{name}]")
    print(f"  URL: {url}")
    print(f"  Target: {dest_path}")

    if dest_path.exists():
        print(f"  Existing file found. Computing local SHA-256...")
        hasher = hashlib.sha256()
        with open(dest_path, "rb") as f:
            while chunk := f.read(1024 * 1024):
                hasher.update(chunk)
        calc_hash = hasher.hexdigest()
        file_size = dest_path.stat().st_size
        print(f"  Local SHA-256: {calc_hash}")
        print(f"  File size: {file_size:,} bytes")
        if calc_hash == ref_hash:
            print("  [MATCH] Verified against reference hash.")
            return {
                "filename": name,
                "local_path": str(dest_path.relative_to(ROOT)),
                "size_bytes": file_size,
                "sha256": calc_hash,
                "reference_sha256": ref_hash,
                "status": "VERIFIED_EXISTING"
            }
        else:
            print("  [MISMATCH] Checksum does not match. Re-downloading...")
            dest_path.unlink()

    print(f"  Downloading from official GitHub release...")
    req = urllib.request.Request(url, headers={"User-Agent": "ArchiveRestoreAI-Downloader/1.0"})
    
    t0 = time.time()
    hasher = hashlib.sha256()
    total_bytes = 0

    with urllib.request.urlopen(req) as response, open(dest_path, "wb") as out_file:
        content_length = response.headers.get("Content-Length")
        expected_size = int(content_length) if content_length else None
        
        while chunk := response.read(1024 * 512):
            out_file.write(chunk)
            hasher.update(chunk)
            total_bytes += len(chunk)
            if expected_size:
                pct = total_bytes * 100.0 / expected_size
                print(f"\r  Progress: {total_bytes / (1024*1024):.1f} MB / {expected_size / (1024*1024):.1f} MB ({pct:.1f}%)", end="", flush=True)

    elapsed = time.time() - t0
    calc_hash = hasher.hexdigest()
    print(f"\n  Download complete in {elapsed:.1f}s ({total_bytes / (1024*1024) / elapsed:.2f} MB/s)")
    print(f"  Local SHA-256: {calc_hash}")
    print(f"  File Size: {total_bytes:,} bytes")

    match = (calc_hash == ref_hash)
    print(f"  Match reference hash: {match}")

    return {
        "filename": name,
        "local_path": str(dest_path.relative_to(ROOT)),
        "size_bytes": total_bytes,
        "sha256": calc_hash,
        "reference_sha256": ref_hash,
        "status": "VERIFIED_DOWNLOADED" if match else "DOWNLOADED_HASH_MISMATCH"
    }


def main():
    print("=" * 80)
    print("ARCHIVERESTORE AI — MILESTONE 4.1 CODEFORMER CHECKPOINT ACQUISITION")
    print("=" * 80)

    results = {}
    for name, info in CHECKPOINTS.items():
        results[name] = download_and_verify(name, info)

    manifest_path = WEIGHTS_DIR / "checkpoint_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 80)
    print(f"Summary manifest saved to: {manifest_path}")
    print("=" * 80)
    for name, r in results.items():
        print(f"• {name}: {r['size_bytes']:,} B | SHA-256: {r['sha256']} | Status: {r['status']}")


if __name__ == "__main__":
    main()
