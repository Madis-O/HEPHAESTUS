#model.py  PyTorch 3D Residual U-Net & ONNX exporter (training-only; never imported at runtime)
# predicts residual logit corrections over trilinear upsampled coarse density, conditioned on strain energy & masks.

from __future__ import annotations

import copy
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from hephaestus.surrogate.features import DEFAULT_TILE_SIZE, NUM_INPUT_CHANNELS


class ResBlock3d(nn.Module):
    """Residual 3D conv block with GroupNorm + SiLU (smooth, batch-size independent)."""

    def __init__(self, in_ch: int, out_ch: int, groups: int = 8) -> None:
        super().__init__()
        g = math.gcd(int(groups), int(out_ch)) or 1
        self.conv1 = nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(g, out_ch)
        self.conv2 = nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(g, out_ch)
        self.act = nn.SiLU(inplace=True)
        self.skip: nn.Module = (
            nn.Identity()
            if in_ch == out_ch
            else nn.Conv3d(in_ch, out_ch, kernel_size=1, bias=False)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        return self.act(h + self.skip(x))


class ResidualUNet3D(nn.Module):
    """Lightweight 3D Residual U-Net returning refined logits (B, 1, D, H, W)."""

    def __init__(
        self,
        in_channels: int = NUM_INPUT_CHANNELS,
        base_channels: tuple[int, int, int] = (24, 48, 72),
        eps_logit: float = 0.01,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.base_channels = tuple(int(c) for c in base_channels)
        self.eps_logit = float(eps_logit)
        c0, c1, c2 = self.base_channels

        self.stem = nn.Sequential(
            nn.Conv3d(self.in_channels, c0, kernel_size=3, padding=1, bias=True),
            ResBlock3d(c0, c0),
        )
        self.down1 = nn.Sequential(
            nn.Conv3d(c0, c1, kernel_size=3, stride=2, padding=1, bias=False),
            ResBlock3d(c1, c1),
        )
        self.down2 = nn.Sequential(
            nn.Conv3d(c1, c2, kernel_size=3, stride=2, padding=1, bias=False),
            ResBlock3d(c2, c2),
            ResBlock3d(c2, c2),
        )
        self.up2 = ResBlock3d(c2 + c1, c1)
        self.up1 = ResBlock3d(c1 + c0, c0)
        self.head = nn.Conv3d(c0, 1, kernel_size=1, bias=True)

        # Zero-init final head so initial forward pass matches exact trilinear upsample
        nn.init.zeros_(self.head.weight)
        if self.head.bias is not None:
            nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e0 = self.stem(x)
        e1 = self.down1(e0)
        b = self.down2(e1)

        u2 = F.interpolate(b, scale_factor=2, mode="trilinear", align_corners=False)
        d1 = self.up2(torch.cat([u2, e1], dim=1))

        u1 = F.interpolate(d1, scale_factor=2, mode="trilinear", align_corners=False)
        d0 = self.up1(torch.cat([u1, e0], dim=1))

        delta = self.head(d0)
        base = torch.clamp(x[:, 0:1], self.eps_logit, 1.0 - self.eps_logit)
        base_logit = torch.log(base / (1.0 - base))
        return base_logit + delta


class SurrogateExportWrapper(nn.Module):
    """Wraps ResidualUNet3D with Sigmoid + hard passive void/solid clamping for ONNX export."""

    def __init__(self, net: ResidualUNet3D) -> None:
        super().__init__()
        self.net = net

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.net(x)
        prob = torch.sigmoid(logits)
        pv = torch.clamp(x[:, 2:3], 0.0, 1.0)
        ps = torch.clamp(x[:, 3:4], 0.0, 1.0)
        return prob * (1.0 - pv) * (1.0 - ps) + ps


def export_to_onnx(
    model: ResidualUNet3D,
    out_path: str | Path,
    tile_size: int = DEFAULT_TILE_SIZE,
    opset: int = 17,
) -> Path:
    """Export trained ResidualUNet3D wrapped with passive clamping to a single FP32 ONNX file."""
    import onnx

    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    cpu_net = copy.deepcopy(model).to(device="cpu", dtype=torch.float32)
    cpu_net.eval()
    wrapper = SurrogateExportWrapper(cpu_net)
    wrapper.eval()

    t = int(tile_size)
    dummy = torch.zeros((1, model.in_channels, t, t, t), dtype=torch.float32, device="cpu")
    dummy[:, 0] = 0.25
    dummy[:, 4] = 0.25
    dummy[:, 5] = 0.5

    torch.onnx.export(
        wrapper,
        (dummy,),
        str(dest),
        export_params=True,
        opset_version=int(opset),
        do_constant_folding=True,
        input_names=["input"],
        output_names=["rho_pred"],
        dynamic_axes={"input": {0: "batch"}, "rho_pred": {0: "batch"}},
        dynamo=False,
    )
    onnx_model = onnx.load(str(dest))
    onnx.checker.check_model(onnx_model)
    return dest
