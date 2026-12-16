"""Loss functions for Mini U-Net binary garment segmentation.

Implements:
- BCEWithLogitsLoss (operates directly on raw logits for numerical stability)
- SoftDiceLoss (operates on probabilities; smooth=1.0, per-sample mean)
- SobelEdgeLoss (3x3 fixed horizontal/vertical Sobel gradient L1 loss on
  probabilities vs binary ground-truth mask)
- CombinedSegmentationLoss: computes `probs = torch.sigmoid(logits)` ONCE and
  reuses it for both SoftDiceLoss and SobelEdgeLoss while feeding raw `logits`
  directly to `BCEWithLogitsLoss`!
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SoftDiceLoss(nn.Module):
    """Differentiable Soft Dice Loss (per-sample average across batch)."""

    def __init__(self, smooth: float = 1.0) -> None:
        super().__init__()
        self.smooth = float(smooth)

    def forward_from_probs(
        self, probs: torch.Tensor, targets: torch.Tensor
    ) -> torch.Tensor:
        """Compute Soft Dice Loss directly from precomputed probabilities in [0, 1]."""
        dims = (1, 2, 3)
        intersection = (probs * targets).sum(dim=dims)
        union = probs.sum(dim=dims) + targets.sum(dim=dims)
        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        return (1.0 - dice).mean()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.forward_from_probs(torch.sigmoid(logits), targets)


class SobelEdgeLoss(nn.Module):
    """Boundary-sharpening gradient loss using fixed 3x3 Sobel convolution filters.

    Computes:
        Gx(u) = u * K_x,   Gy(u) = u * K_y
        |grad(u)| = sqrt(Gx(u)^2 + Gy(u)^2 + eps)   (eps = 1e-6)
        L_sobel = mean(| |grad(p)| - |grad(y)| |)
    """

    def __init__(self, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)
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

    def edge_magnitude(self, x: torch.Tensor) -> torch.Tensor:
        gx = F.conv2d(x, self.kx, padding=1)
        gy = F.conv2d(x, self.ky, padding=1)
        return torch.sqrt(gx * gx + gy * gy + self.eps)

    def forward_from_probs(
        self, probs: torch.Tensor, targets: torch.Tensor
    ) -> torch.Tensor:
        """Compute Sobel Edge L1 Loss directly from precomputed probabilities."""
        pred_edges = self.edge_magnitude(probs)
        gt_edges = self.edge_magnitude(targets)
        return F.l1_loss(pred_edges, gt_edges)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.forward_from_probs(torch.sigmoid(logits), targets)


class CombinedSegmentationLoss(nn.Module):
    """Combined loss: w_bce * BCEWithLogits(logits) + w_dice * SoftDice(p) + w_edge * Sobel(p).

    Computes Sigmoid ONCE so SoftDiceLoss and SobelEdgeLoss share the same
    probability tensor without redundant activation passes.
    """

    def __init__(
        self,
        bce_weight: float = 0.5,
        dice_weight: float = 0.5,
        edge_weight: float = 0.0,
        dice_smooth: float = 1.0,
    ) -> None:
        super().__init__()
        self.bce_weight = float(bce_weight)
        self.dice_weight = float(dice_weight)
        self.edge_weight = float(edge_weight)
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = SoftDiceLoss(smooth=dice_smooth)
        self.edge = SobelEdgeLoss() if edge_weight > 0.0 else None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        loss = self.bce_weight * self.bce(logits, targets)
        probs = torch.sigmoid(logits)
        loss = loss + self.dice_weight * self.dice.forward_from_probs(probs, targets)
        if self.edge is not None and self.edge_weight > 0.0:
            loss = loss + self.edge_weight * self.edge.forward_from_probs(probs, targets)
        return loss
