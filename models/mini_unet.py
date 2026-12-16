"""Mini U-Net architecture for lightweight binary garment segmentation.

Designed specifically for CPU-friendly Virtual Try-On (< 1M parameters):
- Encoder: 16 -> 32 -> 64 channels (3 downsampling stages with MaxPool2d)
- Bottleneck: 128 channels
- Decoder: 64 -> 32 -> 16 channels with Skip Connections
- Output: 1-channel raw logits (Sigmoid applied outside forward for stability)

Academic Note (Digital Image Processing <-> CNN Connection):
Each 3x3 Conv2d layer performs 2D spatial discrete convolution (cross-correlation
in PyTorch) with learnable kernels. Classical DIP uses hand-crafted fixed
kernels (Gaussian for smoothing, Sobel/Laplacian for edges); Mini U-Net learns
hierarchical banks of 3x3 filters across multiple spatial resolutions to
separate garment texture/contours from complex backgrounds.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """Two consecutive [Conv2d(3x3) -> BatchNorm2d -> ReLU] blocks."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UpBlock(nn.Module):
    """Decoder upsampling stage + skip-connection fusion + DoubleConv."""

    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
        upsample_mode: str = "bilinear",
    ) -> None:
        super().__init__()
        self.upsample_mode = upsample_mode
        if upsample_mode == "transpose":
            self.up: nn.Module = nn.ConvTranspose2d(
                in_channels, out_channels, kernel_size=2, stride=2
            )
            conv_in_channels = out_channels + skip_channels
        elif upsample_mode == "bilinear":
            self.up = nn.Sequential(
                nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            )
            conv_in_channels = out_channels + skip_channels
        else:
            raise ValueError(
                f"Unsupported upsample_mode '{upsample_mode}'. Use 'bilinear' or 'transpose'."
            )

        self.conv = DoubleConv(conv_in_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        # Handle odd spatial dimensions safely if input size is not a power of 2
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(
                x, size=skip.shape[-2:], mode="bilinear", align_corners=False
            )
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


class MiniUNet(nn.Module):
    """Lightweight U-Net (< 1M params) for binary garment segmentation.

    Architecture:
        Input (3, H, W)
        -> enc1: DoubleConv(3 -> 16)         -> skip1 (16, H, W)     -> pool (16, H/2, W/2)
        -> enc2: DoubleConv(16 -> 32)        -> skip2 (32, H/2, W/2) -> pool (32, H/4, W/4)
        -> enc3: DoubleConv(32 -> 64)        -> skip3 (64, H/4, W/4) -> pool (64, H/8, W/8)
        -> bottleneck: DoubleConv(64 -> 128) -> (128, H/8, W/8)
        -> dec3: Up(128->64) + skip3         -> (64, H/4, W/4)
        -> dec2: Up(64->32)  + skip2         -> (32, H/2, W/2)
        -> dec1: Up(32->16)  + skip1         -> (16, H, W)
        -> head: Conv2d(16 -> 1, k=1)        -> logits (1, H, W)
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 1,
        encoder_channels: Tuple[int, int, int] = (16, 32, 64),
        bottleneck_channels: int = 128,
        upsample_mode: str = "bilinear",
    ) -> None:
        super().__init__()
        c1, c2, c3 = encoder_channels
        cb = bottleneck_channels

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.encoder_channels = encoder_channels
        self.bottleneck_channels = bottleneck_channels
        self.upsample_mode = upsample_mode

        # Encoder path (spatial downsampling + semantic feature extraction)
        self.enc1 = DoubleConv(in_channels, c1)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.enc2 = DoubleConv(c1, c2)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.enc3 = DoubleConv(c2, c3)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Bottleneck (widest receptive field, global garment context)
        self.bottleneck = DoubleConv(c3, cb)

        # Decoder path (spatial recovery + skip connection fusion)
        self.dec3 = UpBlock(cb, c3, c3, upsample_mode=upsample_mode)
        self.dec2 = UpBlock(c3, c2, c2, upsample_mode=upsample_mode)
        self.dec1 = UpBlock(c2, c1, c1, upsample_mode=upsample_mode)

        # Output 1x1 projection to raw binary logits
        self.head = nn.Conv2d(c1, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass returning raw logits of shape (B, 1, H, W)."""
        s1 = self.enc1(x)
        s2 = self.enc2(self.pool1(s1))
        s3 = self.enc3(self.pool2(s2))

        b = self.bottleneck(self.pool3(s3))

        d3 = self.dec3(b, s3)
        d2 = self.dec2(d3, s2)
        d1 = self.dec1(d2, s1)

        logits = self.head(d1)
        return logits

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Return foreground probability map in [0, 1] via Sigmoid."""
        return torch.sigmoid(self.forward(x))

    def trace_shapes(self, input_size: int = 256) -> List[Tuple[str, Tuple[int, ...]]]:
        """Trace exact tensor dimensions through every architectural stage."""
        was_training = self.training
        self.eval()
        shapes: List[Tuple[str, Tuple[int, ...]]] = []
        with torch.no_grad():
            x = torch.zeros(1, self.in_channels, input_size, input_size)
            shapes.append(("Input", tuple(x.shape)))
            s1 = self.enc1(x)
            shapes.append(("Encoder 1 (DoubleConv 3->16)", tuple(s1.shape)))
            p1 = self.pool1(s1)
            shapes.append(("MaxPool 1", tuple(p1.shape)))
            s2 = self.enc2(p1)
            shapes.append(("Encoder 2 (DoubleConv 16->32)", tuple(s2.shape)))
            p2 = self.pool2(s2)
            shapes.append(("MaxPool 2", tuple(p2.shape)))
            s3 = self.enc3(p2)
            shapes.append(("Encoder 3 (DoubleConv 32->64)", tuple(s3.shape)))
            p3 = self.pool3(s3)
            shapes.append(("MaxPool 3", tuple(p3.shape)))
            b = self.bottleneck(p3)
            shapes.append(("Bottleneck (DoubleConv 64->128)", tuple(b.shape)))
            d3 = self.dec3(b, s3)
            shapes.append(("Decoder 3 (Up + Skip3 -> 64)", tuple(d3.shape)))
            d2 = self.dec2(d3, s2)
            shapes.append(("Decoder 2 (Up + Skip2 -> 32)", tuple(d2.shape)))
            d1 = self.dec1(d2, s1)
            shapes.append(("Decoder 1 (Up + Skip1 -> 16)", tuple(d1.shape)))
            out = self.head(d1)
            shapes.append(("Output Head (Conv 1x1 -> 1 logit)", tuple(out.shape)))
        if was_training:
            self.train()
        return shapes


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """Count exact total and trainable parameters of a PyTorch model."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}


if __name__ == "__main__":
    for mode in ("bilinear", "transpose"):
        net = MiniUNet(upsample_mode=mode)
        params = count_parameters(net)
        print(f"=== MiniUNet (upsample_mode={mode}) ===")
        print(f"Total parameters:     {params['total']:,}")
        print(f"Trainable parameters: {params['trainable']:,}")
        for name, shape in net.trace_shapes(256):
            print(f"  {name:<36} -> {shape}")
        print()
