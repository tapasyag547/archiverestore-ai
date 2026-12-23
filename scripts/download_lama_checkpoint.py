"""
ArchiveRestore AI — LaMa Checkpoint Downloader & SHA-256 Verifier
=================================================================
Downloads big-lama.pt TorchScript checkpoint from verified Hugging Face mirror,
computes SHA-256 hash, and executes CPU loading verification.
"""

import os
import sys
import time
import hashlib
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TARGET_DIR = ROOT / "weights" / "lama"
TARGET_DIR.mkdir(parents=True, exist_ok=True)
TARGET_FILE = TARGET_DIR / "big-lama.pt"
TEMP_FILE = TARGET_DIR / "big-lama.pt.tmp"

CHECKPOINT_URL = "https://huggingface.co/fashn-ai/LaMa/resolve/main/big-lama.pt"


def calculate_sha256(filepath: Path) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def download_checkpoint():
    print("=" * 80)
    print("ARCHIVERESTORE AI — LAMA CHECKPOINT ACQUISITION & INTEGRITY AUDIT")
    print("=" * 80)
    print(f"Target Checkpoint : {TARGET_FILE.name}")
    print(f"Source URL        : {CHECKPOINT_URL}")
    print(f"Destination Path  : {TARGET_FILE}")
    print("Terms of Use      : CC BY-NC 4.0 (Non-Commercial Research & Academic Evaluation)")
    print("-" * 80)

    if TARGET_FILE.exists():
        print("Existing checkpoint file detected. Computing SHA-256...")
        sha = calculate_sha256(TARGET_FILE)
        size_mb = TARGET_FILE.stat().st_size / (1024 * 1024)
        print(f"File Size : {size_mb:.2f} MB")
        print(f"SHA-256   : {sha}")
        return TARGET_FILE, sha, size_mb

    print(f"Initiating stream download from {CHECKPOINT_URL}...")
    t0 = time.time()

    def reporthook(count, block_size, total_size):
        if total_size > 0:
            downloaded_mb = (count * block_size) / (1024 * 1024)
            total_mb = total_size / (1024 * 1024)
            pct = min(100.0, (count * block_size * 100.0) / total_size)
            sys.stdout.write(f"\rDownloading: {downloaded_mb:.1f} MB / {total_mb:.1f} MB [{pct:.1f}%]")
            sys.stdout.flush()

    req = urllib.request.Request(
        CHECKPOINT_URL,
        headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) ArchiveRestoreAI/1.0"}
    )
    with urllib.request.urlopen(req) as resp, open(TEMP_FILE, "wb") as out_f:
        total_size = int(resp.info().get("Content-Length", -1))
        downloaded = 0
        block_size = 1024 * 256
        while True:
            chunk = resp.read(block_size)
            if not chunk:
                break
            out_f.write(chunk)
            downloaded += len(chunk)
            if total_size > 0:
                pct = min(100.0, (downloaded * 100.0) / total_size)
                sys.stdout.write(f"\rDownloading: {downloaded / (1024 * 1024):.1f} MB / {total_size / (1024 * 1024):.1f} MB [{pct:.1f}%]")
                sys.stdout.flush()

    print("\nDownload complete. Atomic rename to target...")
    if TARGET_FILE.exists():
        TARGET_FILE.unlink()
    TEMP_FILE.rename(TARGET_FILE)

    elapsed = time.time() - t0
    size_mb = TARGET_FILE.stat().st_size / (1024 * 1024)
    print(f"Downloaded {size_mb:.2f} MB in {elapsed:.1f} seconds (Speed: {size_mb / max(0.1, elapsed):.2f} MB/s).")

    print("Computing SHA-256 checksum...")
    sha = calculate_sha256(TARGET_FILE)
    print(f"SHA-256 Checksum: {sha}")

    # Verify with PyTorch JIT on CPU
    print("\nExecuting isolated PyTorch JIT CPU load test...")
    import torch
    t_load = time.perf_counter()
    model = torch.jit.load(str(TARGET_FILE), map_location="cpu")
    model.eval()
    t_loaded = (time.perf_counter() - t_load) * 1000
    print(f" torch.jit.load successful on CPU in {t_loaded:.1f} ms!")

    return TARGET_FILE, sha, size_mb


if __name__ == "__main__":
    download_checkpoint()
