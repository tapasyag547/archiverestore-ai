"""
ArchiveRestore AI — Dataset Loader Unit Tests
=============================================
Verifies dataset discovery, pair loading, mask alignment, dimension parity,
and summary CSV generation.
"""

import pytest
import numpy as np
from pathlib import Path
import sys

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.utils.dataset_loader import ArchiveDatasetLoader


@pytest.fixture
def data_loader():
    return ArchiveDatasetLoader(data_root=project_root / "data" / "datasets")


def test_dataset_discovery(data_loader):
    data_loader.scan_all()
    for ds_name in ArchiveDatasetLoader.KNOWN_DATASETS:
        samples = data_loader.samples.get(ds_name, [])
        assert len(samples) > 0, f"No samples discovered for {ds_name}!"
        for s in samples:
            assert s.is_valid, f"Sample {s.sample_id} failed validation: {s.notes}"
            assert s.height >= 512, f"Sample {s.sample_id} height mismatch: {s.height}!"
            assert s.width >= 512, f"Sample {s.sample_id} width mismatch: {s.width}!"
            assert s.channels == 3, f"Sample {s.sample_id} channel mismatch!"


def test_load_pair_with_mask(data_loader):
    data_loader.scan_dataset("openphoto_restore")
    samples = data_loader.samples["openphoto_restore"]
    sample = samples[0]

    d, c, m = data_loader.load_pair(sample)
    assert d is not None and d.shape == (512, 512, 3)
    assert c is not None and c.shape == (512, 512, 3)
    assert m is not None and m.shape == (512, 512)
    assert set(np.unique(m)).issubset({0, 255})


def test_csv_export(data_loader, tmp_path):
    data_loader.scan_all()
    csv_file = tmp_path / "test_summary.csv"
    data_loader.export_summary_csv(csv_file)

    assert csv_file.exists()
    lines = csv_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) >= 11  # Header + 10 samples
