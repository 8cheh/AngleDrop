"""Intel Arc B580 XPU smoke check and 200-step DropLocatorFPN1M benchmark."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.model import DropLocatorFPN1M, EXPECTED_PARAMS, NET_H, NET_W, count_parameters


def pick_xpu_device() -> torch.device:
    if not hasattr(torch, "xpu") or not torch.xpu.is_available():
        raise RuntimeError("torch.xpu is not available")
    n = torch.xpu.device_count()
    names = [torch.xpu.get_device_name(i) for i in range(n)]
    print(f"PyTorch {torch.__version__} | XPU count={n} | devices={names}", flush=True)
    idx = next((i for i, name in enumerate(names) if "B580" in name), 0)
    return torch.device(f"xpu:{idx}")


def tiny_check(dev: torch.device, amp: bool) -> float:
    net = nn.Sequential(
        nn.Conv2d(3, 16, 3, 2, 1),
        nn.BatchNorm2d(16),
        nn.ReLU(),
        nn.Conv2d(16, 4, 1),
    ).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, foreach=False, fused=False)
    x = torch.randn(4, 3, NET_H, NET_W, device=dev)
    target = torch.randint(4, (4, 128, 160), device=dev)
    last_loss = 0.0
    for _ in range(10):
        opt.zero_grad(set_to_none=True)
        with torch.autocast("xpu", dtype=torch.bfloat16, enabled=amp):
            logits = net(x)
        loss = F.cross_entropy(logits.float(), target)
        loss.backward()
        if not torch.isfinite(loss).item():
            raise RuntimeError(f"Non-finite loss in tiny check (amp={amp})")
        for p in net.parameters():
            if p.grad is not None and not torch.isfinite(p.grad).all().item():
                raise RuntimeError(f"Non-finite grad in tiny check (amp={amp})")
        opt.step()
        last_loss = float(loss.item())
    torch.xpu.synchronize(dev)
    return last_loss


def full_bench(dev: torch.device, amp: bool, batch_size: int, steps: int = 200) -> dict:
    torch.manual_seed(0)
    model = DropLocatorFPN1M().to(dev)
    n_params = count_parameters(model)
    assert n_params == EXPECTED_PARAMS, f"param mismatch: {n_params} != {EXPECTED_PARAMS}"
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, foreach=False, fused=False)

    x = torch.randn(batch_size, 3, NET_H, NET_W, device=dev)
    seg_t = torch.randint(4, (batch_size, 128, 160), device=dev)
    loc_t = torch.softmax(torch.randn(batch_size, 3, 128 * 160, device=dev), dim=-1)
    val_t = torch.randint(2, (batch_size, 1, 1, 1), device=dev).float()

    torch.xpu.reset_peak_memory_stats(dev) if hasattr(torch.xpu, "reset_peak_memory_stats") else None

    # Warmup 10 steps
    for _ in range(10):
        opt.zero_grad(set_to_none=True)
        with torch.autocast("xpu", dtype=torch.bfloat16, enabled=amp):
            seg_l, loc_l, val_l = model(x)
        loss = (
            F.cross_entropy(seg_l.float(), seg_t)
            + 2.0 * (-(loc_t * F.log_softmax(loc_l.float().flatten(2), dim=-1)).sum(dim=-1).mean())
            + 0.3 * F.binary_cross_entropy_with_logits(val_l.float(), val_t)
        )
        loss.backward()
        opt.step()
    torch.xpu.synchronize(dev)

    t0 = time.perf_counter()
    last_loss = 0.0
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        with torch.autocast("xpu", dtype=torch.bfloat16, enabled=amp):
            seg_l, loc_l, val_l = model(x)
        loss = (
            F.cross_entropy(seg_l.float(), seg_t)
            + 2.0 * (-(loc_t * F.log_softmax(loc_l.float().flatten(2), dim=-1)).sum(dim=-1).mean())
            + 0.3 * F.binary_cross_entropy_with_logits(val_l.float(), val_t)
        )
        loss.backward()
        if step in (0, 50, 100, steps - 1):
            if not torch.isfinite(loss).item():
                raise RuntimeError(f"Non-finite loss at step {step} (amp={amp})")
            for name, p in model.named_parameters():
                if p.grad is not None and not torch.isfinite(p.grad).all().item():
                    raise RuntimeError(f"Non-finite grad in {name} at step {step} (amp={amp})")
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        last_loss = float(loss.item())
    torch.xpu.synchronize(dev)
    elapsed = time.perf_counter() - t0
    peak_mb = (
        torch.xpu.max_memory_allocated(dev) / (1024 * 1024)
        if hasattr(torch.xpu, "max_memory_allocated")
        else -1.0
    )
    img_per_s = (steps * batch_size) / elapsed
    ms_per_step = 1000.0 * elapsed / steps
    return {
        "mode": "BF16" if amp else "FP32",
        "batch": batch_size,
        "steps": steps,
        "elapsed_s": round(elapsed, 2),
        "ms_per_step": round(ms_per_step, 2),
        "img_per_s": round(img_per_s, 1),
        "peak_vram_mb": round(peak_mb, 1),
        "last_loss": round(last_loss, 4),
    }


def main() -> int:
    dev = pick_xpu_device()
    print(f"Using device: {dev} ({torch.xpu.get_device_name(dev.index)})", flush=True)

    for amp in (False, True):
        tag = "BF16" if amp else "FP32"
        try:
            l = tiny_check(dev, amp)
            print(f"[tiny {tag}] PASS loss={l:.4f}", flush=True)
        except Exception as exc:
            print(f"[tiny {tag}] FAIL: {exc}", flush=True)
            if not amp:
                return 1
            continue

        bs = 16 if amp else 8
        try:
            res = full_bench(dev, amp, batch_size=bs, steps=200)
            print(f"[full {tag}] PASS {res}", flush=True)
        except Exception as exc:
            print(f"[full {tag}] FAIL: {exc}", flush=True)
            if not amp:
                return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
