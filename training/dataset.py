"""PyTorch Dataset and DataLoader factory for garment segmentation training.

Enforces:
- Strict split separation (`train`, `val`, `test`) loaded from `dataset/splits.json`
- Aspect-ratio-preserving letterbox resize to `image_size x image_size`
- Nearest-neighbor interpolation strictly for binary ground-truth masks
- Augmentation ONLY on `train` split
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from config import DATASET_DIR
from processing.preprocessing import letterbox_image, load_image_rgb
from training.augmentation import GarmentTrainAugmentor


def letterbox_image_and_mask(
    image_rgb: np.ndarray,
    binary_mask: np.ndarray,
    target_size: int = 256,
) -> Tuple[np.ndarray, np.ndarray]:
    """Synchronously letterbox RGB image (linear/area) and binary mask (NEAREST)."""
    canvas_img, meta = letterbox_image(image_rgb, target_size=target_size)
    mask_resized = cv2.resize(
        ((binary_mask > 127).astype(np.uint8)) * 255,
        (meta.scaled_w, meta.scaled_h),
        interpolation=cv2.INTER_NEAREST,
    )
    canvas_mask = np.zeros((target_size, target_size), dtype=np.uint8)
    canvas_mask[
        meta.pad_top : meta.pad_top + meta.scaled_h,
        meta.pad_left : meta.pad_left + meta.scaled_w,
    ] = mask_resized
    canvas_mask = ((canvas_mask > 127).astype(np.uint8)) * 255
    return canvas_img, canvas_mask


class GarmentSegmentationDataset(Dataset):
    """Dataset of paired garment RGB images and binary foreground masks."""

    def __init__(
        self,
        records: List[Dict[str, str]],
        dataset_root: Path = DATASET_DIR,
        image_size: int = 256,
        split: str = "train",
        aug_mode: str = "v3_near_color",
        train_bg_dir: Optional[Path] = None,
        seed: int = 42,
    ) -> None:
        self.records = records
        self.dataset_root = Path(dataset_root)
        self.image_size = int(image_size)
        self.split = split
        self.augmentor = (
            GarmentTrainAugmentor(
                aug_mode=aug_mode,
                train_bg_dir=train_bg_dir,
                seed=seed,
            )
            if split == "train"
            else None
        )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str]:
        rec = self.records[idx]
        img_path = self.dataset_root / rec["image"]
        mask_path = self.dataset_root / rec["mask"]

        img_rgb = load_image_rgb(img_path)
        mask_raw = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask_raw is None:
            raise FileNotFoundError(f"Mask image unreadable: {mask_path}")

        if img_rgb.shape[:2] != mask_raw.shape[:2]:
            mask_raw = cv2.resize(
                mask_raw,
                (img_rgb.shape[1], img_rgb.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )

        img_sq, mask_sq = letterbox_image_and_mask(
            img_rgb, mask_raw, target_size=self.image_size
        )

        if self.augmentor is not None:
            img_sq, mask_sq = self.augmentor(img_sq, mask_sq)

        img_t = torch.from_numpy(
            np.transpose(img_sq.astype(np.float32) / 255.0, (2, 0, 1))
        )
        mask_t = torch.from_numpy(
            ((mask_sq > 127).astype(np.float32))[np.newaxis, ...]
        )
        return img_t, mask_t, rec["id"]


def load_splits(splits_path: Path = DATASET_DIR / "splits.json") -> Dict[str, List[Dict[str, str]]]:
    """Load precomputed train/val/test split definitions."""
    path = Path(splits_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Split manifest not found at {path}. Run `python -m training.prepare_dataset` first."
        )
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return data["splits"]


def build_dataloaders(
    dataset_root: Path = DATASET_DIR,
    image_size: int = 256,
    batch_size: int = 4,
    num_workers: int = 0,
    aug_mode: str = "v3_near_color",
    train_bg_dir: Optional[Path] = None,
    seed: int = 42,
) -> Dict[str, DataLoader]:
    """Create Train, Validation, and Test DataLoaders with deterministic shuffling."""
    splits = load_splits(Path(dataset_root) / "splits.json")

    generator = torch.Generator()
    generator.manual_seed(seed)

    train_ds = GarmentSegmentationDataset(
        splits["train"],
        dataset_root=dataset_root,
        image_size=image_size,
        split="train",
        aug_mode=aug_mode,
        train_bg_dir=train_bg_dir,
        seed=seed,
    )
    val_ds = GarmentSegmentationDataset(
        splits["val"], dataset_root=dataset_root, image_size=image_size, split="val", seed=seed
    )
    test_ds = GarmentSegmentationDataset(
        splits["test"], dataset_root=dataset_root, image_size=image_size, split="test", seed=seed
    )

    return {
        "train": DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=False,
            generator=generator,
            drop_last=False,
        ),
        "val": DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=False,
        ),
        "test": DataLoader(
            test_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=False,
        ),
    }
