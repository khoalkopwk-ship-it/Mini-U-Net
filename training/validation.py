"""Validation loop for Mini U-Net (strictly no gradient updates)."""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from evaluation.metrics import (
    aggregate_metric_dicts,
    compute_binary_segmentation_metrics,
)


@torch.no_grad()
def run_validation(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Evaluate model on validation or test DataLoader without updating weights."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    per_sample_metrics = []

    for images, masks, _ in dataloader:
        images = images.to(device)
        masks = masks.to(device)

        logits = model(images)
        loss = criterion(logits, masks)
        batch_size = images.size(0)
        total_loss += float(loss.item()) * batch_size
        total_samples += batch_size

        probs = torch.sigmoid(logits).cpu().numpy()
        gt_np = masks.cpu().numpy()
        for i in range(batch_size):
            m = compute_binary_segmentation_metrics(
                probs[i, 0], gt_np[i, 0], threshold=threshold
            )
            per_sample_metrics.append(m)

    agg = aggregate_metric_dicts(per_sample_metrics)
    agg["loss"] = total_loss / max(1, total_samples)
    return agg
