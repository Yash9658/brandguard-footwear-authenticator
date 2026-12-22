"""Unit tests for BrandGuard data defects, leakage-free splitting, and metrics."""
from pathlib import Path

import pytest
from PIL import Image

from data_generation.generate_data import (
    POST_DEFECTS,
    TYPO_VARIANTS,
    generate_authentic_variations,
    make_image_low_quality,
)
from model_training.train import collect_samples, compute_binary_metrics, extract_group_id, split_indices


def test_typo_variants_have_no_duplicates_or_merged_entries():
    for brand, variants in TYPO_VARIANTS.items():
        assert len(variants) == len(set(variants)), f"Duplicate typo for {brand}"
        for text in variants:
            assert "," not in text, f"Merged typo entry '{text}' in {brand}"


def test_extract_group_id_groups_derived_variants():
    assert extract_group_id("Nike11_fake_37_HIGH_s0.70_doubleprint_typo-NKE.jpg") == "nike11"
    assert extract_group_id("r_12_Nike11_real_aug_3.jpg") == "nike11"
    assert extract_group_id("NewBalance22_ai_fake_1.jpg") == "newbalance22"
    assert extract_group_id("Converse2_real_bad_quality_0.jpg") == "converse2"


def test_group_split_prevents_logo_leakage():
    pytest.importorskip("sklearn")
    filenames = []
    targets = []
    for logo_id in range(10):
        filenames.extend([f"Brand{logo_id}_real_aug_0.jpg", f"Brand{logo_id}_fake_0_LOW_s0.50_blur.jpg"])
        targets.extend([1, 0])

    train_idx, val_idx = split_indices(filenames, targets, val_ratio=0.2, seed=42, mode="group")
    train_groups = {extract_group_id(filenames[i]) for i in train_idx}
    val_groups = {extract_group_id(filenames[i]) for i in val_idx}
    assert train_groups.isdisjoint(val_groups)
    assert len(val_groups) == 2


def test_collect_samples_and_binary_metrics(tmp_path):
    pytest.importorskip("sklearn")
    real_dir = tmp_path / "real"
    fake_dir = tmp_path / "fake"
    real_dir.mkdir()
    fake_dir.mkdir()
    Image.new("RGB", (64, 64), (255, 255, 255)).save(real_dir / "a.jpg")
    Image.new("RGB", (64, 64), (0, 0, 0)).save(fake_dir / "b.jpg")

    paths, targets = collect_samples(real_dir, fake_dir)
    assert len(paths) == 2
    assert set(targets) == {0, 1}

    metrics = compute_binary_metrics([0, 0, 1, 1], [0, 1, 1, 1], [0.1, 0.7, 0.8, 0.9])
    assert metrics["accuracy"] == 0.75
    assert metrics["fake_precision"] == 1.0
    assert metrics["roc_auc"] == 1.0


def test_post_defects_and_authentic_variations_preserve_image_size(tmp_path):
    sample = Image.new("RGB", (96, 96), (255, 255, 255))
    sample.paste(Image.new("RGB", (40, 20), (20, 20, 20)), (28, 38))

    assert make_image_low_quality(sample).size == (96, 96)
    for _, defect_fn in POST_DEFECTS:
        out = defect_fn(sample)
        assert out.size == (96, 96)
        assert out.mode == "RGB"

    generated = generate_authentic_variations(sample, tmp_path / "out", "Logo1", num_variations=2, num_low_quality=1)
    assert len(generated) == 3
    assert all(Path(p).exists() for p, _ in generated)
