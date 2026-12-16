"""Unit tests for training augmentation invariants and leak-free dataset splits."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from config import DATASET_DIR
from training.augmentation import GarmentTrainAugmentor


def test_train_augmentor_keeps_mask_strictly_binary():
    img = np.full((256, 256, 3), 240, dtype=np.uint8)
    mask = np.zeros((256, 256), dtype=np.uint8)
    img[50:210, 60:196] = [180, 40, 60]
    mask[50:210, 60:196] = 255

    aug = GarmentTrainAugmentor(
        hflip_prob=1.0,
        geom_prob=1.0,
        bg_replace_prob=1.0,
        photo_prob=1.0,
        noise_prob=1.0,
        seed=123,
    )
    for _ in range(10):
        out_img, out_mask = aug(img, mask)
        assert out_img.shape == (256, 256, 3) and out_img.dtype == np.uint8
        assert out_mask.shape == (256, 256) and out_mask.dtype == np.uint8
        assert set(np.unique(out_mask).tolist()).issubset({0, 255})


def test_dataset_splits_zero_leakage_if_present():
    splits_path = DATASET_DIR / "splits.json"
    if not splits_path.exists():
        return
    data = json.loads(splits_path.read_text(encoding="utf-8"))
    splits = data["splits"]

    train_ids = {r["id"] for r in splits["train"]}
    val_ids = {r["id"] for r in splits["val"]}
    test_ids = {r["id"] for r in splits["test"]}
    assert len(train_ids & val_ids) == 0
    assert len(train_ids & test_ids) == 0
    assert len(val_ids & test_ids) == 0

    train_grp = {r["product_group"] for r in splits["train"]}
    val_grp = {r["product_group"] for r in splits["val"]}
    test_grp = {r["product_group"] for r in splits["test"]}
    assert len(train_grp & val_grp) == 0
    assert len(train_grp & test_grp) == 0
    assert len(val_grp & test_grp) == 0
