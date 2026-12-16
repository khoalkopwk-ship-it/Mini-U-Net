"""Unit tests for Mini U-Net architecture and segmentation loss functions."""

from __future__ import annotations

import torch

from models.mini_unet import MiniUNet, count_parameters
from training.losses import CombinedSegmentationLoss, SobelEdgeLoss, SoftDiceLoss


def test_mini_unet_parameter_budget_and_shapes():
    for mode in ("bilinear", "transpose"):
        model = MiniUNet(upsample_mode=mode)
        params = count_parameters(model)
        assert params["total"] < 1_000_000, f"Exceeded 1M param budget: {params['total']}"
        assert params["total"] == params["trainable"]

        for size in (128, 256):
            x = torch.randn(2, 3, size, size)
            logits = model(x)
            assert logits.shape == (2, 1, size, size)
            probs = model.predict_proba(x)
            assert probs.shape == (2, 1, size, size)
            assert float(probs.min()) >= 0.0
            assert float(probs.max()) <= 1.0


def test_combined_segmentation_loss_backward():
    model = MiniUNet()
    x = torch.randn(2, 3, 128, 128)
    y = (torch.rand(2, 1, 128, 128) > 0.5).float()

    criterion = CombinedSegmentationLoss(bce_weight=0.5, dice_weight=0.5, edge_weight=0.1)
    logits = model(x)
    loss = criterion(logits, y)
    assert torch.isfinite(loss)
    loss.backward()

    grad_norm = sum(
        float(p.grad.abs().sum()) for p in model.parameters() if p.grad is not None
    )
    assert grad_norm > 0.0


def test_soft_dice_and_sobel_edge_loss():
    logits = torch.full((1, 1, 64, 64), 10.0)
    targets = torch.ones((1, 1, 64, 64))
    dice_loss = SoftDiceLoss()(logits, targets)
    edge_loss = SobelEdgeLoss()(logits, targets)
    assert float(dice_loss) < 0.01
    assert float(edge_loss) < 0.01
