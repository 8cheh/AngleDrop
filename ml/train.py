"""Training loop for DropLocator-FPN-1M (supports XPU, CUDA, and CPU).

Exact loss spec (all computed in FP32):
    L_seg   = 0.65 * WCE([0.5, 1.0, 0.8, 3.0]) + 0.35 * PresentForegroundDice
    L_loc   = 0.5 * (L_L + L_R) + 0.5 * L_base   (masked strictly to valid labels)
    L_valid = BCEWithLogitsLoss
    L       = L_seg + 2.0 * L_loc + 0.3 * L_valid
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.model import DropLocatorFPN1M, EXPECTED_PARAMS, NET_H, NET_W, count_parameters


# Fallback constants if model.py doesn't export HM_H/HM_W
_HM_H = 128
_HM_W = 160
_NET_H = 256
_NET_W = 320

_X_GRID = np.broadcast_to(np.linspace(-1.0, 1.0, _NET_W, dtype=np.float32)[None, :], (_NET_H, _NET_W)).copy()
_Y_GRID = np.broadcast_to(np.linspace(-1.0, 1.0, _NET_H, dtype=np.float32)[:, None], (_NET_H, _NET_W)).copy()
_SEG_WEIGHTS = torch.tensor([0.5, 1.0, 0.8, 3.0], dtype=torch.float32)

_UU_T = torch.arange(_HM_W, dtype=torch.float32).view(1, 1, _HM_W)
_VV_T = torch.arange(_HM_H, dtype=torch.float32).view(1, _HM_H, 1)


def load_split(split_dir: Path, max_samples: int | None = None) -> dict[str, np.ndarray]:
    shards = sorted(split_dir.glob("*.npz"))
    if not shards:
        raise FileNotFoundError(f"No .npz shards found in {split_dir}")
    parts = [dict(np.load(s)) for s in shards]
    data = {k: np.concatenate([p[k] for p in parts], axis=0) for k in parts[0]}
    if max_samples is not None and max_samples < data["images"].shape[0]:
        data = {k: v[:max_samples] for k, v in data.items()}
    return data


def _resolve_device(choice: str) -> torch.device:
    if choice == "auto":
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            names = [torch.xpu.get_device_name(i) for i in range(torch.xpu.device_count())]
            idx = next((i for i, n in enumerate(names) if "B580" in n), 0)
            return torch.device(f"xpu:{idx}")
        if torch.cuda.is_available():
            return torch.device("cuda:0")
        return torch.device("cpu")
    if choice == "xpu":
        names = [torch.xpu.get_device_name(i) for i in range(torch.xpu.device_count())]
        idx = next((i for i, n in enumerate(names) if "B580" in n), 0)
        return torch.device(f"xpu:{idx}")
    if choice == "cuda":
        return torch.device("cuda:0")
    return torch.device("cpu")


def _build_batch(
    data: dict[str, np.ndarray],
    idxs: np.ndarray,
    augment: bool,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    imgs = data["images"][idxs].astype(np.float32)  # [B, H, W]
    masks = data["masks"][idxs].copy()
    contacts = data["contacts_hm"][idxs].copy()
    base_cols = data["baseline_cols"][idxs].copy()
    valid = data["valid"][idxs].astype(np.float32)
    hc = data["has_contacts"][idxs].astype(np.float32)
    hb = data["has_baseline"][idxs].astype(np.float32)
    abox = data["active_box"][idxs].copy()

    if augment:
        b = imgs.shape[0]
        # 50% exact horizontal flip (safe for symmetric padding)
        flips = rng.random(b) < 0.5
        for i in range(b):
            if not flips[i]:
                continue
            imgs[i] = imgs[i, :, ::-1]
            masks[i] = masks[i, :, ::-1]
            base_cols[i] = base_cols[i, ::-1]
            if hc[i] > 0.5:
                ul, vl = contacts[i, 0]
                ur, vr = contacts[i, 1]
                # Swap left <-> right after horizontal mirror u' = (W-1) - u
                contacts[i, 0] = (_HM_W - 1.0 - ur, vr)
                contacts[i, 1] = (_HM_W - 1.0 - ul, vl)
            u0, v0, u1, v1 = abox[i]
            abox[i] = (_HM_W - u1, v0, _HM_W - u0, v1)

        # Brightness / contrast / mild noise jitter
        scale = rng.uniform(0.88, 1.12, size=(b, 1, 1)).astype(np.float32)
        shift = rng.uniform(-16.0, 16.0, size=(b, 1, 1)).astype(np.float32)
        noise_sig = rng.uniform(0.0, 4.0, size=(b, 1, 1)).astype(np.float32)
        imgs = imgs * scale + shift + rng.normal(0.0, 1.0, size=imgs.shape).astype(np.float32) * noise_sig
        imgs = np.clip(imgs, 0.0, 255.0)

    b = imgs.shape[0]
    blobs = np.empty((b, 3, _NET_H, _NET_W), dtype=np.float32)
    blobs[:, 0] = imgs / 127.5 - 1.0
    blobs[:, 1] = _X_GRID
    blobs[:, 2] = _Y_GRID
    return blobs, masks, contacts, base_cols, valid, hc, hb, abox


def compute_losses(
    seg_logits: torch.Tensor,
    loc_logits: torch.Tensor,
    valid_logit: torch.Tensor,
    masks: torch.Tensor,
    contacts: torch.Tensor,
    base_cols: torch.Tensor,
    valid: torch.Tensor,
    has_contacts: torch.Tensor,
    has_baseline: torch.Tensor,
    seg_weights: torch.Tensor,
    uu_t: torch.Tensor,
    vv_t: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    seg_l = seg_logits.float()
    loc_l = loc_logits.float()
    val_l = valid_logit.float().view(-1)

    # 1. Segmentation: 0.65 * WCE + 0.35 * Present Foreground Dice
    l_wce = F.cross_entropy(seg_l, masks, weight=seg_weights)
    probs = F.softmax(seg_l, dim=1)
    dice_terms = []
    for cls in (1, 2, 3):
        tgt = (masks == cls).float()
        t_sum = tgt.sum(dim=(1, 2))
        present = t_sum > 0.5
        if present.any():
            p_c = probs[:, cls]
            inter = (p_c * tgt).sum(dim=(1, 2))[present]
            denom = p_c.sum(dim=(1, 2))[present] + t_sum[present]
            dice_c = (1.0 - (2.0 * inter + 1.0) / (denom + 1.0)).mean()
            dice_terms.append(dice_c)
    l_dice = torch.stack(dice_terms).mean() if dice_terms else seg_l.new_tensor(0.0)
    l_seg = 0.65 * l_wce + 0.35 * l_dice

    # 2. Contact heatmaps (sigma=1.5 hm px) — strictly masked to has_contacts == 1
    hc_mask = has_contacts > 0.5
    if hc_mask.any():
        c_sub = contacts[hc_mask]  # [M, 2, 2]
        l_sub = loc_l[hc_mask, :2]  # [M, 2, H, W]
        log_p = F.log_softmax(l_sub.flatten(2), dim=-1).view(-1, 2, _HM_H, _HM_W)

        loss_lr = []
        for side in (0, 1):
            u_s = c_sub[:, side, 0].view(-1, 1, 1)
            v_s = c_sub[:, side, 1].view(-1, 1, 1)
            g = torch.exp(-((uu_t - u_s) ** 2 + (vv_t - v_s) ** 2) / (2.0 * 1.5 ** 2))
            g = g / g.flatten(1).sum(dim=1, keepdim=True).view(-1, 1, 1).clamp_min(1e-12)
            ce = -(g * log_p[:, side]).flatten(1).sum(dim=1).mean()
            loss_lr.append(ce)
        l_contacts = 0.5 * (loss_lr[0] + loss_lr[1])
    else:
        l_contacts = loc_l.new_tensor(0.0)

    # 3. Baseline ridge (sigma=1.0 hm px) — strictly masked to finite cols where has_baseline == 1
    valid_cols = (has_baseline[:, None] > 0.5) & torch.isfinite(base_cols)  # [B, W]
    if valid_cols.any():
        b_safe = torch.where(valid_cols, base_cols, torch.zeros_like(base_cols))  # [B, W]
        v_rows = torch.arange(_HM_H, device=loc_l.device, dtype=torch.float32).view(1, _HM_H, 1)
        g_b = torch.exp(-((v_rows - b_safe[:, None, :]) ** 2) / (2.0 * 1.0 ** 2))
        g_b = g_b / g_b.sum(dim=1, keepdim=True).clamp_min(1e-12)
        log_pb = F.log_softmax(loc_l[:, 2], dim=1)  # [B, H, W]
        col_ce = -(g_b * log_pb).sum(dim=1)  # [B, W]
        l_base = col_ce[valid_cols].mean()
    else:
        l_base = loc_l.new_tensor(0.0)

    l_loc = 0.5 * l_contacts + 0.5 * l_base

    # 4. Measurability logit
    l_valid = F.binary_cross_entropy_with_logits(val_l, valid)

    total = l_seg + 2.0 * l_loc + 0.3 * l_valid
    stats = {
        "loss": float(total.item()),
        "seg": float(l_seg.item()),
        "loc": float(l_loc.item()),
        "contacts": float(l_contacts.item()),
        "base": float(l_base.item()),
        "valid": float(l_valid.item()),
    }
    return total, stats


def _binary_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if pos.size == 0 or neg.size == 0:
        return 0.5
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=np.float64)
    pos_ranks = ranks[labels == 1].sum()
    n_p = float(pos.size)
    n_n = float(neg.size)
    return float((pos_ranks - n_p * (n_p + 1.0) / 2.0) / (n_p * n_n))


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    val_data: dict[str, np.ndarray],
    dev: torch.device,
    batch_size: int = 32,
) -> dict[str, float]:
    model.eval()
    n = val_data["images"].shape[0]
    rng = np.random.default_rng(0)

    c_errs_orig: list[float] = []
    b_errs_orig: list[float] = []
    v_scores: list[float] = []
    v_labels: list[int] = []
    seg_correct = 0
    seg_total = 0

    for start in range(0, n, batch_size):
        idxs = np.arange(start, min(n, start + batch_size))
        blobs, masks, contacts, base_cols, valid, hc, hb, abox = _build_batch(val_data, idxs, False, rng)
        x = torch.from_numpy(blobs).to(dev)
        seg_l, loc_l, val_l = model(x)
        seg_pred = seg_l.float().argmax(dim=1).cpu().numpy()
        loc_np = loc_l.float().cpu().numpy()
        val_prob = torch.sigmoid(val_l.float().view(-1)).cpu().numpy()

        v_scores.extend(val_prob.tolist())
        v_labels.extend(valid.astype(int).tolist())

        # Quick seg accuracy inside active box
        for i in range(len(idxs)):
            u0, v0, u1, v1 = abox[i]
            p_m = seg_pred[i, v0:v1, u0:u1]
            t_m = masks[i, v0:v1, u0:u1]
            seg_correct += int((p_m == t_m).sum())
            seg_total += int(t_m.size)

            # Original-scale factor (map hm px -> orig px: 2.0 / scale)
            scale = float(val_data["meta"][idxs[i], 4])
            hm_to_px = 2.0 / max(scale, 1e-6)

            if hc[i] > 0.5:
                for side in (0, 1):
                    roi = loc_np[i, side, v0:v1, u0:u1].astype(np.float64)
                    pk_r, pk_c = np.unravel_index(int(np.argmax(roi)), roi.shape)
                    pv, pu = v0 + pk_r, u0 + pk_c
                    r0, r1 = max(v0, pv - 3), min(v1, pv + 4)
                    c0, c1 = max(u0, pu - 3), min(u1, pu + 4)
                    win = loc_np[i, side, r0:r1, c0:c1].astype(np.float64)
                    w = np.exp(win - win.max())
                    w /= w.sum()
                    uu = np.arange(c0, c1, dtype=np.float64)[None, :]
                    vv = np.arange(r0, r1, dtype=np.float64)[:, None]
                    pu_sub = float((w * uu).sum())
                    pv_sub = float((w * vv).sum())
                    tu, tv = float(contacts[i, side, 0]), float(contacts[i, side, 1])
                    c_errs_orig.append(math.hypot(pu_sub - tu, pv_sub - tv) * hm_to_px)

            if hb[i] > 0.5:
                finite_u = np.where(np.isfinite(base_cols[i]))[0]
                if finite_u.size >= 8:
                    col_errs = []
                    for u in finite_u[::4]:
                        col = loc_np[i, 2, v0:v1, u].astype(np.float64)
                        pk = int(np.argmax(col)) + v0
                        r0, r1 = max(v0, pk - 3), min(v1, pk + 4)
                        win = loc_np[i, 2, r0:r1, u].astype(np.float64)
                        w = np.exp(win - win.max())
                        w /= w.sum()
                        pv_sub = float((w * np.arange(r0, r1, dtype=np.float64)).sum())
                        col_errs.append(abs(pv_sub - float(base_cols[i, u])) * hm_to_px)
                    b_errs_orig.append(float(np.median(col_errs)))

    vs = np.asarray(v_scores, dtype=np.float64)
    vl = np.asarray(v_labels, dtype=np.int32)
    ood_fa = float(np.mean(vs[vl == 0] >= 0.90)) if np.any(vl == 0) else 0.0
    pos_rec = float(np.mean(vs[vl == 1] >= 0.90)) if np.any(vl == 1) else 0.0
    return {
        "seg_acc": round(seg_correct / max(1, seg_total), 4),
        "contact_med_px": round(float(np.median(c_errs_orig)), 3) if c_errs_orig else 999.0,
        "contact_mean_px": round(float(np.mean(c_errs_orig)), 3) if c_errs_orig else 999.0,
        "base_med_px": round(float(np.median(b_errs_orig)), 3) if b_errs_orig else 999.0,
        "ood_fa_at_090": round(ood_fa, 4),
        "pos_rec_at_090": round(pos_rec, 4),
        "valid_auroc": round(_binary_auroc(vs, vl), 4),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default=str(ROOT / "_dev" / "stage2_data"))
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "_dev" / "stage2_runs" / "fpn1m"))
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "xpu", "cuda", "cpu"])
    parser.add_argument("--amp", type=str, default="bf16", choices=["none", "bf16"])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--max-train", type=int, default=None)
    parser.add_argument("--max-val", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use-coordconv", type=int, default=1)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = _resolve_device(args.device)
    amp_enabled = (args.amp == "bf16") and (dev.type in ("xpu", "cuda"))
    print(f"Device={dev} | amp={'bf16' if amp_enabled else 'fp32'} | epochs={args.epochs} | bs={args.batch_size}x{args.grad_accum}", flush=True)

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_data = load_split(data_dir / "train", max_samples=args.max_train)
    val_data = load_split(data_dir / "val", max_samples=args.max_val)
    n_train = train_data["images"].shape[0]
    print(f"Loaded train={n_train}, val={val_data['images'].shape[0]}", flush=True)

    model = DropLocatorFPN1M(use_coordconv=bool(args.use_coordconv)).to(dev)
    assert count_parameters(model) == EXPECTED_PARAMS
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, foreach=False, fused=False)

    steps_per_epoch = math.ceil(n_train / (args.batch_size * args.grad_accum))
    total_steps = max(1, steps_per_epoch * args.epochs)
    warmup_steps = max(1, int(0.05 * total_steps))

    def _lr_scale(step_idx: int) -> float:
        if step_idx < warmup_steps:
            return float(step_idx + 1) / float(warmup_steps)
        prog = float(step_idx - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    seg_w = _SEG_WEIGHTS.to(dev)
    uu_t = _UU_T.to(dev)
    vv_t = _VV_T.to(dev)
    rng = np.random.default_rng(args.seed)

    history = []
    best_score = float("inf")
    global_step = 0
    t_all = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        t_ep = time.perf_counter()
        perm = rng.permutation(n_train)
        ep_losses = []
        opt.zero_grad(set_to_none=True)

        micro_count = 0
        for start in range(0, n_train, args.batch_size):
            idxs = perm[start : start + args.batch_size]
            if idxs.size < 2:
                continue
            blobs, masks, contacts, base_cols, valid, hc, hb, abox = _build_batch(train_data, idxs, True, rng)
            _ = abox

            x_t = torch.from_numpy(blobs).to(dev)
            m_t = torch.from_numpy(masks).long().to(dev)
            c_t = torch.from_numpy(contacts).to(dev)
            b_t = torch.from_numpy(base_cols).to(dev)
            v_t = torch.from_numpy(valid).to(dev)
            hc_t = torch.from_numpy(hc).to(dev)
            hb_t = torch.from_numpy(hb).to(dev)

            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp_enabled):
                seg_l, loc_l, val_l = model(x_t)

            loss, st = compute_losses(
                seg_l, loc_l, val_l, m_t, c_t, b_t, v_t, hc_t, hb_t, seg_w, uu_t, vv_t
            )
            if not math.isfinite(st["loss"]):
                raise RuntimeError(f"Non-finite loss at epoch {epoch}: {st}")
            (loss / float(args.grad_accum)).backward()
            ep_losses.append(st)
            micro_count += 1

            if micro_count % args.grad_accum == 0 or (start + args.batch_size >= n_train):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                cur_lr = args.lr * _lr_scale(global_step)
                for pg in opt.param_groups:
                    pg["lr"] = cur_lr
                opt.step()
                opt.zero_grad(set_to_none=True)
                global_step += 1

        if dev.type == "xpu":
            torch.xpu.synchronize(dev)
        elif dev.type == "cuda":
            torch.cuda.synchronize(dev)
        train_s = time.perf_counter() - t_ep

        val_metrics = evaluate(model, val_data, dev, batch_size=32)
        mean_loss = float(np.mean([r["loss"] for r in ep_losses]))
        mean_seg = float(np.mean([r["seg"] for r in ep_losses]))
        mean_loc = float(np.mean([r["loc"] for r in ep_losses]))
        mean_val = float(np.mean([r["valid"] for r in ep_losses]))

        # Selection score balances contact accuracy, baseline accuracy, and OOD refusal
        sel_score = (
            val_metrics["contact_med_px"]
            + 0.8 * val_metrics["base_med_px"]
            + 20.0 * val_metrics["ood_fa_at_090"]
            + 5.0 * (1.0 - val_metrics["pos_rec_at_090"])
        )
        is_best = sel_score < best_score
        if is_best:
            best_score = sel_score
            state_cpu = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            torch.save(
                {"model": state_cpu, "epoch": epoch, "val": val_metrics, "args": vars(args)},
                out_dir / "best.pt",
            )

        rec = {
            "epoch": epoch,
            "train_s": round(train_s, 2),
            "loss": round(mean_loss, 4),
            "seg_loss": round(mean_seg, 4),
            "loc_loss": round(mean_loc, 4),
            "valid_loss": round(mean_val, 4),
            "val": val_metrics,
            "sel_score": round(sel_score, 4),
            "best": is_best,
        }
        history.append(rec)
        print(
            f"Epoch {epoch:2d}/{args.epochs} ({train_s:5.1f}s) "
            f"loss={mean_loss:.3f} (seg={mean_seg:.3f} loc={mean_loc:.3f} val={mean_val:.3f}) | "
            f"segAcc={val_metrics['seg_acc']:.3f} cMed={val_metrics['contact_med_px']:.2f}px "
            f"bMed={val_metrics['base_med_px']:.2f}px oodFA={val_metrics['ood_fa_at_090']:.3f} "
            f"posRec={val_metrics['pos_rec_at_090']:.3f} AUROC={val_metrics['valid_auroc']:.3f}"
            f"{' *BEST*' if is_best else ''}",
            flush=True,
        )

    total_s = time.perf_counter() - t_all
    summary = {"device": str(dev), "amp": amp_enabled, "total_s": round(total_s, 2), "best_score": round(best_score, 4), "history": history}
    (out_dir / "history.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"TRAINING DONE in {total_s:.1f}s | best_score={best_score:.4f} | ckpt={out_dir / 'best.pt'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
