"""
ArchiveRestore AI — Model Weight Downloader & Integrity Verifier
===============================================================
Parses `configs/models_config.yaml`, checks checkpoint presence and SHA-256 hashes,
and selectively downloads pretrained checkpoints on demand.
"""

import os
import sys
import yaml
import hashlib
import logging
import urllib.request
from pathlib import Path
from typing import Dict, Any, Optional

logger = logging.getLogger("ArchiveRestore.Downloader")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def calculate_sha256(filepath: Path, chunk_size: int = 1024 * 1024) -> str:
    """Calculates SHA-256 checksum of a file in chunks."""
    sha256 = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(chunk_size):
            sha256.update(chunk)
    return sha256.hexdigest()


class ModelDownloader:
    def __init__(self, config_path: str = "configs/models_config.yaml", project_root: Optional[Path] = None):
        self.project_root = project_root or Path(__file__).resolve().parent.parent.parent
        self.config_file = self.project_root / config_path
        if not self.config_file.exists():
            raise FileNotFoundError(f"Configuration file not found: {self.config_file}")

        with open(self.config_file, "r", encoding="utf-8") as f:
            self.config = yaml.safe_load(f)
        self.models = self.config.get("models", {})

    def check_status(self) -> Dict[str, Dict[str, Any]]:
        """
        Inspects the status of all configured models without downloading.
        Returns a dictionary mapping model keys to their presence, path, and license details.
        """
        status_report = {}
        for key, info in self.models.items():
            target_dir = self.project_root / info["target_directory"]
            target_path = target_dir / info["filename"]
            exists = target_path.exists()
            size_bytes = target_path.stat().st_size if exists else 0
            size_mb = round(size_bytes / (1024 * 1024), 2)

            sha_valid = None
            if exists and info.get("sha256"):
                computed = calculate_sha256(target_path)
                sha_valid = (computed.lower() == info["sha256"].lower())

            status_report[key] = {
                "name": info.get("name"),
                "exists": exists,
                "path": str(target_path),
                "size_mb": size_mb,
                "expected_size_mb": info.get("approx_size_mb"),
                "sha256_match": sha_valid,
                "code_license": info.get("code_license"),
                "weights_license": info.get("weights_license"),
                "permitted_use": info.get("permitted_use"),
                "required_for_core": info.get("required_for_core", True),
                "url": info.get("url")
            }
        return status_report

    def download_model(self, model_key: str, force: bool = False, dry_run: bool = False) -> bool:
        """
        Selectively downloads a specific model checkpoint.
        
        Args:
            model_key (str): Key identifying the model in models_config.yaml
            force (bool): Overwrite existing file if True
            dry_run (bool): Only verify URL and path without downloading bytes
        """
        if model_key not in self.models:
            logger.error(f"Unknown model key: '{model_key}'. Available: {list(self.models.keys())}")
            return False

        info = self.models[model_key]
        target_dir = self.project_root / info["target_directory"]
        target_dir.mkdir(parents=True, exist_ok=True)
        target_path = target_dir / info["filename"]

        if target_path.exists() and not force:
            logger.info(f"Checkpoint already exists: {target_path} ({round(target_path.stat().st_size / (1024*1024), 2)} MB). Skipping.")
            return True

        url = info["url"]
        logger.info(f"Target: {info['name']}")
        logger.info(f"File:   {target_path}")
        logger.info(f"URL:    {url}")
        logger.info(f"Approx Size: {info.get('approx_size_mb')} MB | License: {info.get('weights_license')}")

        if dry_run:
            logger.info("[DRY-RUN] Target verified. No download performed.")
            return True

        # Perform secure download with streaming progress
        try:
            logger.info(f"Starting download of {info['name']}...")
            def _progress_hook(count, block_size, total_size):
                if total_size > 0:
                    percent = int(count * block_size * 100 / total_size)
                    mb_downloaded = round(count * block_size / (1024 * 1024), 1)
                    mb_total = round(total_size / (1024 * 1024), 1)
                    sys.stdout.write(f"\rDownloading: {percent}% ({mb_downloaded}/{mb_total} MB)")
                    sys.stdout.flush()

            urllib.request.urlretrieve(url, str(target_path), reporthook=_progress_hook)
            sys.stdout.write("\n")
            logger.info(f"Download complete: {target_path}")

            # Verify checksum if provided
            if info.get("sha256"):
                logger.info("Verifying SHA-256 integrity...")
                computed_hash = calculate_sha256(target_path)
                if computed_hash.lower() != info["sha256"].lower():
                    logger.error(f"SHA-256 MISMATCH for {target_path}!")
                    logger.error(f"Expected: {info['sha256']}")
                    logger.error(f"Computed: {computed_hash}")
                    return False
                logger.info("SHA-256 integrity check PASSED.")
            return True

        except Exception as e:
            logger.error(f"Failed to download {model_key}: {e}")
            if target_path.exists():
                target_path.unlink()  # Remove incomplete corrupt file
            return False
