"""DropLocator-FPN-1M: lightweight multi-task droplet locator (1,010,676 params).

Pure Conv3x3+BN+ReLU encoder + 1x1 FPN + nearest-2x Add decoder exporting cleanly
to opset-13 single-file FP32 ONNX for OpenCV 5.1.0 ``cv2.dnn.readNetFromONNX``.

Input:
    ``image``: ``[B, 3, 256, 320]`` float32 (gray/127.5 - 1, CoordConv X, Y).
Outputs:
    ``seg_logits``:  ``[B, 4, 128, 160]`` (0=bg, 1=drop, 2=substrate, 3=needle)
    ``loc_logits``:  ``[B, 3, 128, 160]`` (0=left contact, 1=right contact, 2=baseline ridge)
    ``valid_logit``: ``[B, 1, 1, 1]``     (measurability logit)
"""
from __future__ import annotations

import inspect
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

EXPECTED_PARAMS = 1_010_676
NET_H = 256
NET_W = 320


def _conv_bn_relu(in_ch: int, out_ch: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=False),
    )


def _lat_conv_bn(in_ch: int, out_ch: int = 16) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1, padding=0, bias=False),
        nn.BatchNorm2d(out_ch),
    )


class DropLocatorFPN1M(nn.Module):
    """Exact 1,010,676-parameter FPN locator from the Stage 2 architecture spec."""

    def __init__(self, use_coordconv: bool = True) -> None:
        super().__init__()
        self.use_coordconv = bool(use_coordconv)

        # Encoder: E1(12, 128x160), E2(24, 64x80), E3(48, 32x40), E4(96, 16x20), E5(192, 8x10)
        self.e1 = _conv_bn_relu(3, 12, stride=2)
        self.e2 = nn.Sequential(
            _conv_bn_relu(12, 24, stride=2),
            _conv_bn_relu(24, 24, stride=1),
        )
        self.e3 = nn.Sequential(
            _conv_bn_relu(24, 48, stride=2),
            _conv_bn_relu(48, 48, stride=1),
        )
        self.e4 = nn.Sequential(
            _conv_bn_relu(48, 96, stride=2),
            _conv_bn_relu(96, 96, stride=1),
        )
        self.e5 = nn.Sequential(
            _conv_bn_relu(96, 192, stride=2),
            _conv_bn_relu(192, 192, stride=1),
            _conv_bn_relu(192, 192, stride=1),
        )

        # FPN lateral 1x1 + BN projections to 16 channels
        self.l1 = _lat_conv_bn(12, 16)
        self.l2 = _lat_conv_bn(24, 16)
        self.l3 = _lat_conv_bn(48, 16)
        self.l4 = _lat_conv_bn(96, 16)
        self.l5 = _lat_conv_bn(192, 16)

        # FPN smooth 3x3 + BN + ReLU blocks
        self.s4 = _conv_bn_relu(16, 16, stride=1)
        self.s3 = _conv_bn_relu(16, 16, stride=1)
        self.s2 = _conv_bn_relu(16, 16, stride=1)
        self.s1 = _conv_bn_relu(16, 16, stride=1)

        # Output heads (all with bias=True)
        self.seg_head = nn.Conv2d(16, 4, kernel_size=1, bias=True)
        self.loc_head = nn.Conv2d(16, 3, kernel_size=1, bias=True)
        self.valid_pool = nn.AvgPool2d(kernel_size=(8, 10), stride=(8, 10))
        self.valid_head = nn.Conv2d(192, 1, kernel_size=1, bias=True)

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if not self.use_coordconv:
            # Keep fixed 3-channel input signature while zeroing X, Y channels
            g = image[:, :1, :, :]
            z = torch.zeros_like(image[:, 1:3, :, :])
            image = torch.cat([g, z], dim=1)

        e1 = self.e1(image)
        e2 = self.e2(e1)
        e3 = self.e3(e2)
        e4 = self.e4(e3)
        e5 = self.e5(e4)

        p5 = self.l5(e5)
        p4 = self.s4(self.l4(e4) + F.interpolate(p5, scale_factor=2.0, mode="nearest"))
        p3 = self.s3(self.l3(e3) + F.interpolate(p4, scale_factor=2.0, mode="nearest"))
        p2 = self.s2(self.l2(e2) + F.interpolate(p3, scale_factor=2.0, mode="nearest"))
        p1 = self.s1(self.l1(e1) + F.interpolate(p2, scale_factor=2.0, mode="nearest"))

        seg_logits = self.seg_head(p1)
        loc_logits = self.loc_head(p1)
        valid_logit = self.valid_head(self.valid_pool(e5))
        return seg_logits, loc_logits, valid_logit


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def export_onnx(model: nn.Module, out_path: str | Path) -> Path:
    """Export ``DropLocatorFPN1M`` to single-file opset-13 FP32 ONNX."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    data_sidecar = out.with_name(out.name + ".data")
    if data_sidecar.exists():
        data_sidecar.unlink()

    model_cpu = model.cpu().float().eval()
    dummy = torch.zeros(1, 3, NET_H, NET_W, dtype=torch.float32)

    kwargs: dict = dict(
        input_names=["image"],
        output_names=["seg_logits", "loc_logits", "valid_logit"],
        opset_version=13,
        do_constant_folding=True,
        dynamic_axes=None,
        export_params=True,
    )
    sig = inspect.signature(torch.onnx.export)
    if "dynamo" in sig.parameters:
        kwargs["dynamo"] = False
    if "external_data" in sig.parameters:
        kwargs["external_data"] = False

    torch.onnx.export(model_cpu, (dummy,), str(out), **kwargs)
    if data_sidecar.exists():
        raise RuntimeError(f"Unexpected external ONNX data sidecar created: {data_sidecar}")
    return out


if __name__ == "__main__":
    m = DropLocatorFPN1M()
    n = count_parameters(m)
    assert n == EXPECTED_PARAMS, f"Expected {EXPECTED_PARAMS} params, got {n}"
    with torch.no_grad():
        s, l, v = m(torch.zeros(1, 3, NET_H, NET_W))
    print(f"DropLocatorFPN1M params={n:,} seg={tuple(s.shape)} loc={tuple(l.shape)} valid={tuple(v.shape)}")
