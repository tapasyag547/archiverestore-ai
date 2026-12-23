#!/usr/bin/env python
"""
ArchiveRestore AI — Model Weight Downloader CLI
================================================
Command-line interface to inspect, verify, and selectively download pretrained models.

Usage:
  python scripts/download_weights.py --status
  python scripts/download_weights.py --model lama --dry-run
  python scripts/download_weights.py --model codeformer
"""

import sys
import argparse
from pathlib import Path

# Ensure src is on sys.path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.utils.model_downloader import ModelDownloader


def main():
    parser = argparse.ArgumentParser(description="ArchiveRestore AI Pretrained Model Manager")
    parser.add_argument("--status", action="store_true", help="Print local status of all configured checkpoints")
    parser.add_argument("--model", type=str, help="Specific model key to download (e.g. lama, codeformer, realesrgan_x4plus)")
    parser.add_argument("--all", action="store_true", help="Download all required core models")
    parser.add_argument("--dry-run", action="store_true", help="Inspect and verify URLs and targets without downloading bytes")
    parser.add_argument("--force", action="store_true", help="Re-download and overwrite existing checkpoints")

    args = parser.parse_args()
    downloader = ModelDownloader(project_root=project_root)

    # Default action if no arguments provided: show status
    if not (args.model or args.all):
        args.status = True

    if args.status:
        print("\n" + "="*80)
        print("ArchiveRestore AI — Model Checkpoint Status")
        print("="*80)
        report = downloader.check_status()
        for key, item in report.items():
            status_symbol = "[READY]" if item["exists"] else "[MISSING]"
            req_tag = "(Core Required)" if item["required_for_core"] else "(Optional)"
            print(f"\n{status_symbol} {item['name']} {req_tag}")
            print(f"   Model Key:   {key}")
            print(f"   Local Path:  {item['path']}")
            print(f"   Local Size:  {item['size_mb']} MB (Expected ~{item['expected_size_mb']} MB)")
            print(f"   License:     Code: {item['code_license']} | Weights: {item['weights_license']}")
            print(f"   Permitted:   {item['permitted_use']}")
            if item["exists"] and item["sha256_match"] is not None:
                sha_str = "PASSED" if item["sha256_match"] else "FAILED (Corrupt)"
                print(f"   SHA-256:     {sha_str}")
        print("\n" + "="*80)
        print("Note: In accordance with Milestone 1 specifications, models are NOT auto-downloaded.")
        print("Use: python scripts/download_weights.py --model <key> in subsequent milestones.\n")
        return

    if args.model:
        downloader.download_model(args.model, force=args.force, dry_run=args.dry_run)
    elif args.all:
        for key, item in downloader.models.items():
            if item.get("required_for_core", True):
                downloader.download_model(key, force=args.force, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
