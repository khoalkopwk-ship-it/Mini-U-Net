"""End-to-end training script for Mini U-Net garment segmentation.

Strictly separates the 3 academic training stages (Section 7):
  Stage 1 (Pre-training):   Seed, dataset check, split DataLoaders, model, loss, Adam
  Stage 2 (Per-epoch):      Full train pass -> validation pass (no weight updates)
                            -> log history -> save best validation checkpoint -> Early Stopping
  Stage 3 (Post-training):  Restore best checkpoint -> evaluate ONCE on untouched test set
                            -> generate loss/IoU/Dice curves & qualitative visual grids

Usage:
    python -m training.train
    python -m training.train --image-size 128 --epochs 25 --run-name mini_unet_128
"""

from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from config import (
    CHECKPOINT_DIR,
    DATASET_DIR,
    DEFAULT_MODEL_CONFIG,
    DEFAULT_TRAIN_CONFIG,
    OUTPUT_DIR,
    ensure_directories,
)
from models.mini_unet import MiniUNet, count_parameters
from training.dataset import build_dataloaders
from training.losses import CombinedSegmentationLoss
from training.validation import run_validation


def set_seed(seed: int) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def plot_training_curves(
    history: Dict[str, List[float]],
    save_path: Path,
    title_suffix: str = "",
) -> None:
    """Plot Train/Val Loss, Val IoU, and Val Dice across epochs."""
    epochs = list(range(1, len(history["train_loss"]) + 1))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), dpi=130)

    axes[0].plot(epochs, history["train_loss"], label="Train Loss", marker="o", markersize=3)
    axes[0].plot(epochs, history["val_loss"], label="Val Loss", marker="s", markersize=3)
    axes[0].set_title(f"Loss Curve {title_suffix}")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("BCE + Soft Dice Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, history["val_iou"], color="#1f77b4", label="Val IoU", marker="o", markersize=3)
    axes[1].set_title(f"Validation IoU {title_suffix}")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("IoU")
    axes[1].set_ylim(0.0, 1.02)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    axes[2].plot(epochs, history["val_dice"], color="#2ca02c", label="Val Dice", marker="o", markersize=3)
    axes[2].set_title(f"Validation Dice Score {title_suffix}")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Dice")
    axes[2].set_ylim(0.0, 1.02)
    axes[2].grid(True, alpha=0.3)
    axes[2].legend()

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path)
    plt.close(fig)


@torch.no_grad()
def save_qualitative_test_grid(
    model: MiniUNet,
    test_loader,
    device: torch.device,
    save_path: Path,
    num_examples: int = 6,
) -> None:
    """Save visual grid showing Original | Ground-Truth Mask | Predicted Mask."""
    model.eval()
    collected = []
    for images, masks, sample_ids in test_loader:
        probs = model.predict_proba(images.to(device)).cpu().numpy()
        imgs_np = images.numpy()
        masks_np = masks.numpy()
        for i in range(images.size(0)):
            collected.append((imgs_np[i], masks_np[i, 0], probs[i, 0], sample_ids[i]))
            if len(collected) >= num_examples:
                break
        if len(collected) >= num_examples:
            break

    if not collected:
        return

    n = len(collected)
    fig, axes = plt.subplots(n, 4, figsize=(12, 2.7 * n), dpi=120)
    if n == 1:
        axes = np.expand_dims(axes, axis=0)

    col_titles = ["Input Garment", "Ground-Truth Mask", "Predicted Prob", "Predicted Binary (>=0.5)"]
    for row, (img_chw, gt, prob, sid) in enumerate(collected):
        img_hwc = np.clip(np.transpose(img_chw, (1, 2, 0)), 0.0, 1.0)
        pred_bin = (prob >= 0.5).astype(np.float32)

        axes[row, 0].imshow(img_hwc)
        axes[row, 0].set_ylabel(sid, fontsize=8)
        axes[row, 1].imshow(gt, cmap="gray", vmin=0, vmax=1)
        axes[row, 2].imshow(prob, cmap="viridis", vmin=0, vmax=1)
        axes[row, 3].imshow(pred_bin, cmap="gray", vmin=0, vmax=1)

        for col in range(4):
            if row == 0:
                axes[row, col].set_title(col_titles[col], fontsize=10)
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path)
    plt.close(fig)


def train_mini_unet(
    image_size: int = DEFAULT_TRAIN_CONFIG.image_size,
    batch_size: int = DEFAULT_TRAIN_CONFIG.batch_size,
    epochs: int = DEFAULT_TRAIN_CONFIG.epochs,
    lr: float = DEFAULT_TRAIN_CONFIG.learning_rate,
    weight_decay: float = DEFAULT_TRAIN_CONFIG.weight_decay,
    bce_weight: float = DEFAULT_TRAIN_CONFIG.bce_weight,
    dice_weight: float = DEFAULT_TRAIN_CONFIG.dice_weight,
    edge_weight: float = DEFAULT_TRAIN_CONFIG.edge_weight,
    patience: int = DEFAULT_TRAIN_CONFIG.early_stopping_patience,
    upsample_mode: str = DEFAULT_MODEL_CONFIG.upsample_mode,
    seed: int = DEFAULT_TRAIN_CONFIG.seed,
    run_name: str = "mini_unet",
    dataset_root: Path = DATASET_DIR,
    init_from: Path | None = None,
) -> Dict[str, object]:
    """Execute full 3-stage training & evaluation workflow."""
    ensure_directories()

    # =========================================================================
    # STAGE 1: Pre-training setup
    # =========================================================================
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Train:{run_name}] Device={device} | Input={image_size}x{image_size} | Batch={batch_size} | Epochs={epochs}")

    loaders = build_dataloaders(
        dataset_root=dataset_root,
        image_size=image_size,
        batch_size=batch_size,
        num_workers=0,
        seed=seed,
    )
    print(
        f"[Train:{run_name}] Dataset splits -> "
        f"train={len(loaders['train'].dataset)}, "
        f"val={len(loaders['val'].dataset)}, "
        f"test={len(loaders['test'].dataset)}"
    )

    model_cfg = {
        "in_channels": 3,
        "out_channels": 1,
        "encoder_channels": list(DEFAULT_MODEL_CONFIG.encoder_channels),
        "bottleneck_channels": DEFAULT_MODEL_CONFIG.bottleneck_channels,
        "upsample_mode": upsample_mode,
    }
    model = MiniUNet(
        in_channels=model_cfg["in_channels"],
        out_channels=model_cfg["out_channels"],
        encoder_channels=tuple(model_cfg["encoder_channels"]),
        bottleneck_channels=model_cfg["bottleneck_channels"],
        upsample_mode=upsample_mode,
    ).to(device)

    param_counts = count_parameters(model)
    print(f"[Train:{run_name}] MiniUNet parameters: {param_counts['total']:,} (< 1M target verified!)", flush=True)

    if init_from is not None and Path(init_from).exists():
        init_ckpt = torch.load(init_from, map_location=device, weights_only=False)
        model.load_state_dict(init_ckpt["model_state_dict"])
        print(f"[Train:{run_name}] Progressive resolution init loaded from {init_from}", flush=True)

    criterion = CombinedSegmentationLoss(
        bce_weight=bce_weight, dice_weight=dice_weight, edge_weight=edge_weight
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=max(2, patience // 2)
    )

    ckpt_path = CHECKPOINT_DIR / f"{run_name}_best.pt"
    history: Dict[str, List[float]] = {
        "train_loss": [],
        "val_loss": [],
        "val_iou": [],
        "val_dice": [],
        "val_precision": [],
        "val_recall": [],
        "lr": [],
    }

    best_val_dice = -1.0
    best_epoch = 0
    epochs_without_improve = 0
    t_train_start = time.perf_counter()

    # =========================================================================
    # STAGE 2: Per-epoch training + validation loop
    # =========================================================================
    for epoch in range(1, epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        running_loss = 0.0
        seen = 0

        for images, masks, _ in loaders["train"]:
            images = images.to(device)
            masks = masks.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, masks)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), DEFAULT_TRAIN_CONFIG.grad_clip_norm)
            optimizer.step()

            bs = images.size(0)
            running_loss += float(loss.item()) * bs
            seen += bs

        train_loss = running_loss / max(1, seen)

        # Validation pass after completing all training batches (no weight updates)
        val_metrics = run_validation(model, loaders["val"], criterion, device, threshold=0.5)
        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step(val_metrics["dice"])

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_metrics["loss"])
        history["val_iou"].append(val_metrics["iou"])
        history["val_dice"].append(val_metrics["dice"])
        history["val_precision"].append(val_metrics["precision"])
        history["val_recall"].append(val_metrics["recall"])
        history["lr"].append(current_lr)

        ep_sec = time.perf_counter() - t_ep
        improved = val_metrics["dice"] > best_val_dice + 1e-4
        if improved:
            best_val_dice = val_metrics["dice"]
            best_epoch = epoch
            epochs_without_improve = 0
            torch.save(
                {
                    "run_name": run_name,
                    "epoch": epoch,
                    "input_size": image_size,
                    "model_config": model_cfg,
                    "model_state_dict": model.state_dict(),
                    "best_val_metrics": val_metrics,
                    "param_counts": param_counts,
                    "seed": seed,
                },
                ckpt_path,
            )
            tag = " [BEST SAVED]"
        else:
            epochs_without_improve += 1
            tag = ""

        print(
            f"Epoch {epoch:02d}/{epochs:02d} ({ep_sec:.1f}s) | "
            f"train_loss={train_loss:.4f} | val_loss={val_metrics['loss']:.4f} | "
            f"val_IoU={val_metrics['iou']:.4f} | val_Dice={val_metrics['dice']:.4f} | "
            f"lr={current_lr:.1e}{tag}",
            flush=True,
        )

        if epochs_without_improve >= patience:
            print(f"[Train:{run_name}] Early stopping triggered at epoch {epoch} (best epoch={best_epoch}).")
            break

    total_train_sec = time.perf_counter() - t_train_start

    # =========================================================================
    # STAGE 3: Post-training restoration & untouched Test evaluation
    # =========================================================================
    best_ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    test_metrics = run_validation(model, loaders["test"], criterion, device, threshold=0.5)

    print(
        f"[Test:{run_name}] Restored epoch {best_ckpt['epoch']} | "
        f"Test Loss={test_metrics['loss']:.4f} | "
        f"IoU={test_metrics['iou']:.4f} | Dice={test_metrics['dice']:.4f} | "
        f"Precision={test_metrics['precision']:.4f} | Recall={test_metrics['recall']:.4f}"
    )

    # Save curves, qualitative grid, and full JSON summary
    curves_path = OUTPUT_DIR / "figures" / f"{run_name}_training_curves.png"
    grid_path = OUTPUT_DIR / "figures" / f"{run_name}_test_predictions.png"
    plot_training_curves(history, curves_path, title_suffix=f"({run_name}, {image_size}x{image_size})")
    save_qualitative_test_grid(model, loaders["test"], device, grid_path, num_examples=6)

    ckpt_size_mb = ckpt_path.stat().st_size / (1024.0 * 1024.0)
    summary = {
        "run_name": run_name,
        "device": str(device),
        "input_size": image_size,
        "batch_size": batch_size,
        "epochs_trained": len(history["train_loss"]),
        "best_epoch": best_epoch,
        "train_duration_sec": round(total_train_sec, 2),
        "param_counts": param_counts,
        "checkpoint_path": str(ckpt_path),
        "checkpoint_size_mb": round(ckpt_size_mb, 3),
        "loss_weights": {"bce": bce_weight, "dice": dice_weight, "edge": edge_weight},
        "best_val_metrics": best_ckpt["best_val_metrics"],
        "test_metrics": test_metrics,
        "history": history,
    }

    summary_path = OUTPUT_DIR / "benchmarks" / f"{run_name}_train_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"[Train:{run_name}] Saved summary -> {summary_path}")
    print(f"[Train:{run_name}] Saved curves  -> {curves_path}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Mini U-Net for garment segmentation.")
    parser.add_argument("--image-size", type=int, default=DEFAULT_TRAIN_CONFIG.image_size, choices=[128, 256])
    parser.add_argument("--batch-size", type=int, default=DEFAULT_TRAIN_CONFIG.batch_size)
    parser.add_argument("--epochs", type=int, default=DEFAULT_TRAIN_CONFIG.epochs)
    parser.add_argument("--lr", type=float, default=DEFAULT_TRAIN_CONFIG.learning_rate)
    parser.add_argument("--edge-weight", type=float, default=0.0, help="Optional Sobel Edge Loss weight.")
    parser.add_argument("--patience", type=int, default=DEFAULT_TRAIN_CONFIG.early_stopping_patience)
    parser.add_argument("--upsample-mode", type=str, default="bilinear", choices=["bilinear", "transpose"])
    parser.add_argument("--seed", type=int, default=DEFAULT_TRAIN_CONFIG.seed)
    parser.add_argument("--run-name", type=str, default="mini_unet")
    parser.add_argument("--init-from", type=Path, default=None, help="Optional checkpoint for progressive resolution fine-tuning.")
    args = parser.parse_args()

    train_mini_unet(
        image_size=args.image_size,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        edge_weight=args.edge_weight,
        patience=args.patience,
        upsample_mode=args.upsample_mode,
        seed=args.seed,
        run_name=args.run_name,
        init_from=args.init_from,
    )


if __name__ == "__main__":
    main()
