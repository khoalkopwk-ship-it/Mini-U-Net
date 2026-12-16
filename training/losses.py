"""Loss functions for Mini U-Net binary garment segmentation.

Implements:
- BCEWithLogitsLoss (pixel-wise binary cross entropy on raw logits)
- SoftDiceLoss (region-overlap loss resilient to foreground/background imbalance)
- Optional SobelEdgeLoss (lightweight boundary/high-frequency gradient loss
  inspired by FitDiT's Frequency Distance Loss, adapted for segmentation)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SoftDiceLoss(nn.Module):
    """Differentiable Soft Dice Loss operating directly on raw logits."""

    def __init__(self, smooth: float = 1.0) -> None:
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        dims = (1, 2, 3)
        intersection = (probs * targets).sum(dim=dims)
        union = probs.sum(dim=dims) + targets.sum(dim=dims)
        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        return (1.0 - dice).mean()


class SobelEdgeLoss(nn.Module):
    """Boundary-sharpening gradient loss using fixed 3x3 Sobel convolution filters.

    DIP Connection: Applies classical horizontal/vertical Sobel edge kernels
    to both predicted probability maps and binary ground-truth masks, penalizing
    blurred or misaligned garment boundaries via L1 distance.
    """

    def __init__(self) -> None:
        super().__init__()
        kx = torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
            dtype=torch.float32,
        ).view(1, 1, 3, 3)
        ky = torch.tensor(
            [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
            dtype=torch.float32,
        ).view(1, 1, 3, 3)
        self.register_buffer("kx", kx)
        self.register_buffer("ky", ky)

    def _edge_magnitude(self, x: torch.Tensor) -> torch.Tensor:
        gx = F.conv2d(x, self.kx, padding=1)
        gy = F.conv2d(x, self.ky, padding=1)
        return torch.sqrt(gx * gx + gy * gy + 1e-6)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        pred_edges = self._edge_magnitude(probs)
        gt_edges = self._edge_magnitude(targets)
        return F.l1_loss(pred_edges, gt_edges)


class CombinedSegmentationLoss(nn.Module):
    """Weighted sum of BCEWithLogitsLoss + SoftDiceLoss (+ optional SobelEdgeLoss)."""

    def __init__(
        self,
        bce_weight: float = 0.5,
        dice_weight: float = 0.5,
        edge_weight: float = 0.0,
    ) -> None:
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.edge_weight = edge_weight
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = SoftDiceLoss(smooth=1.0)
        self.edge = SobelEdgeLoss() if edge_weight > 0.0 else None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        loss = self.bce_weight * self.bce(logits, targets) + self.dice_weight * self.dice(
            logits, targets
        )
        if self.edge is not None and self.edge_weight > 0.0:
            loss = loss + self.edge_weight * self.edge(logits, targets)
        return loss
