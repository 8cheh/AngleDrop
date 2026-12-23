"""Training loop for DropLocator-FPN-1M Stage 2.2 (XPU, CUDA, CPU).

Loss spec (all computed in FP32):
    L_seg      = 0.65 * WCE([0.5, 1.0, 0.8, 3.0]) + 0.35 * PresentForegroundDice
    L_contacts = 0.5 * (L_L + L_R)   (2D Gaussian CE sigma=1.5, masked to has_contacts)
    L_phys     = visibility-weighted column CE (sigma=1.0) on ch 2 using phys_base_w
    L_opt      = visibility-weighted column CE (sigma=1.0) on ch 3 using opt_base_w
    L_valid    = BCE(val[:,0], valid) + masked_BCE(val[:,1:5], quality_targets, quality_masks)
    L_align    = Huber(beta=1.5) in hm px: soft-argmax contact v_hat vs P_hat(u_hat)
    L_offset   = Huber(beta=1.5) in hm px: (P_hat - O_hat)/hypot(1, k_gt) vs horizon_offset_hm
    L          = L_seg + 1.0*L_contacts + 0.5*L_phys + 0.5*L_opt + 1.5*L_valid + 0.10*L_align + 0.10*L_offset
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.model import DropLocatorFPN1M, EXPECTED_PARAMS, count_parameters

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
    parts = []
    for s in shards:
        with np.load(s) as d:
            parts.append({k: d[k].copy() for k in d.files})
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
) -> dict[str, np.ndarray]:
    imgs = data["images"][idxs].astype(np.float32)
    masks = data["masks"][idxs].copy()
    contacts = data["contacts_hm"][idxs].copy()
    phys_cols = data["phys_base_cols"][idxs].copy()
    phys_w = data["phys_base_w"][idxs].copy()
    opt_cols = data["opt_base_cols"][idxs].copy()
    opt_w = data["opt_base_w"][idxs].copy()
    valid = data["valid"][idxs].astype(np.float32)
    q_tgt = data["quality_targets"][idxs].astype(np.float32)
    q_msk = data["quality_masks"][idxs].astype(np.float32)
    hc = data["has_contacts"][idxs].astype(np.float32)
    hp = data["has_phys_base"][idxs].astype(np.float32)
    ho = data["has_opt_base"][idxs].astype(np.float32)
    h_off = data["horizon_offset_hm"][idxs].astype(np.float32)
    abox = data["active_box"][idxs].copy()
    meta_b = data["meta"][idxs].copy()

    if augment:
        b = imgs.shape[0]
        flips = rng.random(b) < 0.5
        for i in range(b):
            if not flips[i]:
                continue
            imgs[i] = imgs[i, :, ::-1]
            masks[i] = masks[i, :, ::-1]
            phys_cols[i] = phys_cols[i, ::-1]
            phys_w[i] = phys_w[i, ::-1]
            opt_cols[i] = opt_cols[i, ::-1]
            opt_w[i] = opt_w[i, ::-1]
            if hc[i] > 0.5:
                ul, vl = contacts[i, 0]
                ur, vr = contacts[i, 1]
                contacts[i, 0] = (_HM_W - 1.0 - ur, vr)
                contacts[i, 1] = (_HM_W - 1.0 - ul, vl)
            if np.isfinite(meta_b[i, 2]):
                meta_b[i, 2] = -meta_b[i, 2]
            u0, v0, u1, v1 = abox[i]
            abox[i] = (_HM_W - u1, v0, _HM_W - u0, v1)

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
    return {
        "blobs": blobs,
        "masks": masks,
        "contacts": contacts,
        "phys_cols": phys_cols,
        "phys_w": phys_w,
        "opt_cols": opt_cols,
        "opt_w": opt_w,
        "valid": valid,
        "q_tgt": q_tgt,
        "q_msk": q_msk,
        "hc": hc,
        "hp": hp,
        "ho": ho,
        "h_off": h_off,
        "abox": abox,
        "meta": meta_b,
    }


def _col_weighted_ce(logits_2d: torch.Tensor, cols_t: torch.Tensor, weights_t: torch.Tensor, has_flag: torch.Tensor) -> torch.Tensor:
    valid_w = torch.where((has_flag[:, None] > 0.5) & torch.isfinite(cols_t), weights_t, torch.zeros_like(weights_t))
    w_sum = valid_w.sum()
    if float(w_sum.item()) <= 1e-6:
        return logits_2d.new_tensor(0.0)
    c_safe = torch.where(valid_w > 0.0, cols_t, torch.zeros_like(cols_t))
    v_rows = torch.arange(_HM_H, device=logits_2d.device, dtype=torch.float32).view(1, _HM_H, 1)
    g = torch.exp(-((v_rows - c_safe[:, None, :]) ** 2) / (2.0 * 1.0 ** 2))
    g = g / g.sum(dim=1, keepdim=True).clamp_min(1e-12)
    log_p = F.log_softmax(logits_2d, dim=1)
    col_ce = -(g * log_p).sum(dim=1)
    return (col_ce * valid_w).sum() / w_sum.clamp_min(1e-6)


def _sample_ridge_at_u(v_ridge: torch.Tensor, u_pos: torch.Tensor) -> torch.Tensor:
    """Differentiable linear interpolation of ``v_ridge [M, W]`` at continuous ``u_pos [M]``."""
    u_c = u_pos.clamp(0.0, float(_HM_W - 1))
    u0 = torch.floor(u_c).long()
    u1 = torch.clamp(u0 + 1, max=_HM_W - 1)
    frac = u_c - u0.float()
    b_idx = torch.arange(v_ridge.shape[0], device=v_ridge.device)
    return v_ridge[b_idx, u0] * (1.0 - frac) + v_ridge[b_idx, u1] * frac


def compute_losses(
    seg_logits: torch.Tensor,
    loc_logits: torch.Tensor,
    valid_logit: torch.Tensor,
    batch_t: dict[str, torch.Tensor],
    seg_weights: torch.Tensor,
    uu_t: torch.Tensor,
    vv_t: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    seg_l = seg_logits.float()
    loc_l = loc_logits.float()
    val_l = valid_logit.float().view(seg_l.shape[0], -1)

    masks = batch_t["masks"]
    contacts = batch_t["contacts"]
    hc = batch_t["hc"]
    hp = batch_t["hp"]
    ho = batch_t["ho"]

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
            dice_terms.append((1.0 - (2.0 * inter + 1.0) / (denom + 1.0)).mean())
    l_dice = torch.stack(dice_terms).mean() if dice_terms else seg_l.new_tensor(0.0)
    l_seg = 0.65 * l_wce + 0.35 * l_dice

    # 2. Contact heatmaps (sigma=1.5 hm px)
    hc_mask = hc > 0.5
    if hc_mask.any():
        c_sub = contacts[hc_mask]
        l_sub = loc_l[hc_mask, :2]
        p_sub = F.softmax(l_sub.flatten(2), dim=-1).view(-1, 2, _HM_H, _HM_W)
        log_p = F.log_softmax(l_sub.flatten(2), dim=-1).view(-1, 2, _HM_H, _HM_W)
        loss_lr = []
        for side in (0, 1):
            u_s = c_sub[:, side, 0].view(-1, 1, 1)
            v_s = c_sub[:, side, 1].view(-1, 1, 1)
            g = torch.exp(-((uu_t - u_s) ** 2 + (vv_t - v_s) ** 2) / (2.0 * 1.5 ** 2))
            g = g / g.flatten(1).sum(dim=1, keepdim=True).view(-1, 1, 1).clamp_min(1e-12)
            loss_lr.append(-(g * log_p[:, side]).flatten(1).sum(dim=1).mean())
        l_contacts = 0.5 * (loss_lr[0] + loss_lr[1])
    else:
        l_contacts = loc_l.new_tensor(0.0)
        p_sub = None

    # 3. Dual baseline ridges (visibility-weighted)
    l_phys = _col_weighted_ce(loc_l[:, 2], batch_t["phys_cols"], batch_t["phys_w"], hp)
    l_opt = _col_weighted_ce(loc_l[:, 3], batch_t["opt_cols"], batch_t["opt_w"], ho)

    # 4. Measurability + masked pos-weighted 4-attribute quality BCE (upweight has_drop==0 by 2.5x)
    l_valid_main = F.binary_cross_entropy_with_logits(val_l[:, 0], batch_t["valid"])
    q_pos_w = torch.tensor([1.0, 4.0, 4.0, 4.0], device=val_l.device, dtype=torch.float32)
    q_bce = F.binary_cross_entropy_with_logits(val_l[:, 1:5], batch_t["q_tgt"], pos_weight=q_pos_w, reduction="none")
    q_msk = batch_t["q_msk"].clone()
    has_drop_w = torch.where(batch_t["q_tgt"][:, 0] < 0.5, 2.5, 1.0)
    q_msk[:, 0] = q_msk[:, 0] * has_drop_w
    l_qual = (q_bce * q_msk).sum() / q_msk.sum().clamp_min(1.0)
    l_valid = l_valid_main + l_qual

    # 5. Consistency losses in hm px: L_align & L_offset
    v_rows = torch.arange(_HM_H, device=loc_l.device, dtype=torch.float32).view(1, _HM_H, 1)
    v_phys_hat = (F.softmax(loc_l[:, 2], dim=1) * v_rows).sum(dim=1)  # [B, W]
    v_opt_hat = (F.softmax(loc_l[:, 3], dim=1) * v_rows).sum(dim=1)   # [B, W]

    align_m = hc_mask & (hp > 0.5)
    if align_m.any():
        l_a = loc_l[align_m, :2]
        pa = F.softmax(l_a.flatten(2), dim=-1).view(-1, 2, _HM_H, _HM_W)
        vp_a = v_phys_hat[align_m]
        terms_a = []
        for side in (0, 1):
            u_hat = (pa[:, side] * uu_t).sum(dim=(1, 2))
            v_hat = (pa[:, side] * vv_t).sum(dim=(1, 2))
            v_line = _sample_ridge_at_u(vp_a, u_hat)
            terms_a.append(F.smooth_l1_loss(v_hat, v_line, beta=1.5))
        l_align = 0.5 * (terms_a[0] + terms_a[1])
    else:
        l_align = loc_l.new_tensor(0.0)

    off_m = hc_mask & (hp > 0.5) & (ho > 0.5)
    if off_m.any():
        c_o = contacts[off_m].detach()
        vp_o = v_phys_hat[off_m]
        vo_o = v_opt_hat[off_m]
        k_gt = batch_t["k_gt"][off_m]
        k_safe = torch.where(torch.isfinite(k_gt), k_gt, torch.zeros_like(k_gt))
        q_gt = torch.hypot(torch.ones_like(k_safe), k_safe)
        d_l = (_sample_ridge_at_u(vp_o, c_o[:, 0, 0]) - _sample_ridge_at_u(vo_o, c_o[:, 0, 0])) / q_gt
        d_r = (_sample_ridge_at_u(vp_o, c_o[:, 1, 0]) - _sample_ridge_at_u(vo_o, c_o[:, 1, 0])) / q_gt
        l_offset = 0.5 * (
            F.smooth_l1_loss(d_l, batch_t["h_off"][off_m], beta=1.5)
            + F.smooth_l1_loss(d_r, batch_t["h_off"][off_m], beta=1.5)
        )
    else:
        l_offset = loc_l.new_tensor(0.0)

    total = l_seg + 1.0 * l_contacts + 0.5 * l_phys + 0.5 * l_opt + 1.5 * l_valid + 0.10 * l_align + 0.10 * l_offset
    _ = p_sub
    stats = {
        "loss": float(total.item()),
        "seg": float(l_seg.item()),
        "contacts": float(l_contacts.item()),
        "phys": float(l_phys.item()),
        "opt": float(l_opt.item()),
        "valid": float(l_valid.item()),
        "align": float(l_align.item()),
        "offset": float(l_offset.item()),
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


def _col_subpixel_err(ch_2d: np.ndarray, col_t: np.ndarray, col_w: np.ndarray, v0: int, v1: int, hm_to_px: float) -> tuple[float | None, float | None]:
    use_u = np.where((col_w >= 0.99) & np.isfinite(col_t))[0]
    if use_u.size < 4:
        use_u = np.where((col_w > 0.0) & np.isfinite(col_t))[0]
    if use_u.size < 4:
        return None, None
    errs = []
    for u in use_u[::2]:
        col = ch_2d[v0:v1, u].astype(np.float64)
        pk = int(np.argmax(col)) + v0
        r0, r1 = max(v0, pk - 3), min(v1, pk + 4)
        win = ch_2d[r0:r1, u].astype(np.float64)
        w = np.exp(win - win.max())
        w /= w.sum()
        pv_sub = float((w * np.arange(r0, r1, dtype=np.float64)).sum())
        errs.append((pv_sub - float(col_t[u])) * hm_to_px)
    ea = np.asarray(errs, dtype=np.float64)
    return float(np.median(np.abs(ea))), float(np.median(ea))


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
    p_errs_abs: list[float] = []
    p_errs_signed: list[float] = []
    p_errs_off0: list[float] = []
    p_errs_offpos: list[float] = []
    o_errs_abs: list[float] = []
    v_scores: list[float] = []
    v_labels: list[int] = []
    needle_scores: list[float] = []
    cf_fixed_p: dict[int, list[float]] = defaultdict(list)
    seg_correct = 0
    seg_total = 0

    for start in range(0, n, batch_size):
        idxs = np.arange(start, min(n, start + batch_size))
        b_np = _build_batch(val_data, idxs, False, rng)
        x = torch.from_numpy(b_np["blobs"]).to(dev)
        seg_l, loc_l, val_l = model(x)
        seg_pred = seg_l.float().argmax(dim=1).cpu().numpy()
        loc_np = loc_l.float().cpu().numpy()
        val_prob = torch.sigmoid(val_l.float().view(len(idxs), -1)[:, 0]).cpu().numpy()

        v_scores.extend(val_prob.tolist())
        v_labels.extend(b_np["valid"].astype(int).tolist())

        for i in range(len(idxs)):
            g_idx = int(idxs[i])
            if int(val_data["needle_flag"][g_idx]) == 1 and int(val_data["valid"][g_idx]) == 1:
                needle_scores.append(float(val_prob[i]))

            u0, v0, u1, v1 = b_np["abox"][i]
            p_m = seg_pred[i, v0:v1, u0:u1]
            t_m = b_np["masks"][i, v0:v1, u0:u1]
            seg_correct += int((p_m == t_m).sum())
            seg_total += int(t_m.size)

            scale = float(val_data["meta"][g_idx, 4])
            hm_to_px = 2.0 / max(scale, 1e-6)

            if b_np["hc"][i] > 0.5:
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
                    tu, tv = float(b_np["contacts"][i, side, 0]), float(b_np["contacts"][i, side, 1])
                    c_errs_orig.append(math.hypot(pu_sub - tu, pv_sub - tv) * hm_to_px)

            if b_np["hp"][i] > 0.5:
                pa, ps = _col_subpixel_err(loc_np[i, 2], b_np["phys_cols"][i], b_np["phys_w"][i], v0, v1, hm_to_px)
                if pa is not None and ps is not None:
                    p_errs_abs.append(pa)
                    p_errs_signed.append(ps)
                    if float(b_np["h_off"][i]) <= 0.1:
                        p_errs_off0.append(pa)
                    else:
                        p_errs_offpos.append(pa)
                    if int(val_data["cohort_type"][g_idx]) == 2:
                        cf_fixed_p[int(val_data["cohort_id"][g_idx])].append(ps)

            if b_np["ho"][i] > 0.5:
                oa, _os = _col_subpixel_err(loc_np[i, 3], b_np["opt_cols"][i], b_np["opt_w"][i], v0, v1, hm_to_px)
                if oa is not None:
                    o_errs_abs.append(oa)

    vs = np.asarray(v_scores, dtype=np.float64)
    vl = np.asarray(v_labels, dtype=np.int32)
    ood_fa = float(np.mean(vs[vl == 0] >= 0.90)) if np.any(vl == 0) else 0.0
    pos_rec = float(np.mean(vs[vl == 1] >= 0.90)) if np.any(vl == 1) else 0.0
    tn_fr = float(np.mean(np.asarray(needle_scores) < 0.90)) if needle_scores else 0.0
    drifts = [max(v) - min(v) for v in cf_fixed_p.values() if len(v) >= 2]

    return {
        "seg_acc": round(seg_correct / max(1, seg_total), 4),
        "contact_med_px": round(float(np.median(c_errs_orig)), 3) if c_errs_orig else 999.0,
        "phys_med_px": round(float(np.median(p_errs_abs)), 3) if p_errs_abs else 999.0,
        "phys_signed_bias_px": round(float(np.median(p_errs_signed)), 3) if p_errs_signed else 0.0,
        "opt_med_px": round(float(np.median(o_errs_abs)), 3) if o_errs_abs else 999.0,
        "phys_med_off0_px": round(float(np.median(p_errs_off0)), 3) if p_errs_off0 else 999.0,
        "phys_med_offpos_px": round(float(np.median(p_errs_offpos)), 3) if p_errs_offpos else 999.0,
        "thick_needle_false_reject": round(tn_fr, 4),
        "ood_fa_at_090": round(ood_fa, 4),
        "pos_rec_at_090": round(pos_rec, 4),
        "valid_auroc": round(_binary_auroc(vs, vl), 4),
        "cf_fixed_P_drift_px": round(float(np.median(drifts)), 3) if drifts else 0.0,
    }


def _compute_sel_score(vm: dict[str, float]) -> float:
    return (
        vm["contact_med_px"]
        + 0.7 * vm["phys_med_px"]
        + 0.5 * vm["opt_med_px"]
        + 1.5 * abs(vm["phys_signed_bias_px"])
        + 30.0 * max(0.0, vm["ood_fa_at_090"] - 0.01)
        + 15.0 * vm["thick_needle_false_reject"]
        + 5.0 * (1.0 - vm["pos_rec_at_090"])
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default=str(ROOT / "_dev" / "stage2_2_data"))
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "_dev" / "stage2_2_runs" / "fpn1m_v22"))
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "xpu", "cuda", "cpu"])
    parser.add_argument("--amp", type=str, default="bf16", choices=["none", "bf16"])
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--max-train", type=int, default=None)
    parser.add_argument("--max-val", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use-coordconv", type=int, default=1)
    parser.add_argument("--init-weights", type=str, default=None)
    parser.add_argument("--min-lr-ratio", type=float, default=0.05)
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

    model = DropLocatorFPN1M(use_coordconv=bool(args.use_coordconv), loc_channels=4, valid_channels=5).to(dev)
    assert count_parameters(model) == EXPECTED_PARAMS
    best_score = float("inf")
    if args.init_weights:
        ckpt = torch.load(args.init_weights, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"], strict=True)
        if isinstance(ckpt, dict) and "val" in ckpt:
            best_score = _compute_sel_score(ckpt["val"])
            torch.save(
                {
                    "model": ckpt["model"],
                    "epoch": int(ckpt.get("epoch", 0)),
                    "val": ckpt["val"],
                    "args": vars(args),
                    "init_from": str(args.init_weights),
                },
                out_dir / "best.pt",
            )
            print(
                f"Initialized weights from {args.init_weights} (src_epoch={ckpt.get('epoch')}, baseline_sel_score={best_score:.4f})",
                flush=True,
            )
        else:
            print(f"Initialized weights from {args.init_weights}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, foreach=False, fused=False)

    steps_per_epoch = math.ceil(n_train / (args.batch_size * args.grad_accum))
    total_steps = max(1, steps_per_epoch * args.epochs)
    warmup_steps = max(1, int(0.05 * total_steps))
    min_lr = float(args.min_lr_ratio)

    def _lr_scale(step_idx: int) -> float:
        if step_idx < warmup_steps:
            return float(step_idx + 1) / float(warmup_steps)
        prog = float(step_idx - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return min_lr + (1.0 - min_lr) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    seg_w = _SEG_WEIGHTS.to(dev)
    uu_t = _UU_T.to(dev)
    vv_t = _VV_T.to(dev)
    rng = np.random.default_rng(args.seed)

    history = []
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
            b_np = _build_batch(train_data, idxs, True, rng)
            batch_t = {
                "masks": torch.from_numpy(b_np["masks"]).long().to(dev),
                "contacts": torch.from_numpy(b_np["contacts"]).to(dev),
                "phys_cols": torch.from_numpy(b_np["phys_cols"]).to(dev),
                "phys_w": torch.from_numpy(b_np["phys_w"]).to(dev),
                "opt_cols": torch.from_numpy(b_np["opt_cols"]).to(dev),
                "opt_w": torch.from_numpy(b_np["opt_w"]).to(dev),
                "valid": torch.from_numpy(b_np["valid"]).to(dev),
                "q_tgt": torch.from_numpy(b_np["q_tgt"]).to(dev),
                "q_msk": torch.from_numpy(b_np["q_msk"]).to(dev),
                "hc": torch.from_numpy(b_np["hc"]).to(dev),
                "hp": torch.from_numpy(b_np["hp"]).to(dev),
                "ho": torch.from_numpy(b_np["ho"]).to(dev),
                "h_off": torch.from_numpy(b_np["h_off"]).to(dev),
                "k_gt": torch.from_numpy(b_np["meta"][:, 2].astype(np.float32)).to(dev),
            }
            x_t = torch.from_numpy(b_np["blobs"]).to(dev)

            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp_enabled):
                seg_l, loc_l, val_l = model(x_t)

            loss, st = compute_losses(seg_l, loc_l, val_l, batch_t, seg_w, uu_t, vv_t)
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

        vm = evaluate(model, val_data, dev, batch_size=32)
        mean_loss = float(np.mean([r["loss"] for r in ep_losses]))
        sel_score = _compute_sel_score(vm)
        state_cpu = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        torch.save(
            {"model": state_cpu, "epoch": epoch, "val": vm, "sel_score": sel_score, "args": vars(args)},
            out_dir / "last.pt",
        )
        is_best = sel_score < best_score
        if is_best:
            best_score = sel_score
            torch.save(
                {"model": state_cpu, "epoch": epoch, "val": vm, "args": vars(args)},
                out_dir / "best.pt",
            )

        rec = {"epoch": epoch, "train_s": round(train_s, 2), "loss": round(mean_loss, 4), "val": vm, "sel_score": round(sel_score, 4), "best": is_best}
        history.append(rec)
        print(
            f"Ep {epoch:2d}/{args.epochs} ({train_s:5.1f}s) L={mean_loss:.3f} | "
            f"c={vm['contact_med_px']:.2f} p={vm['phys_med_px']:.2f}(bias={vm['phys_signed_bias_px']:+.2f}) "
            f"o={vm['opt_med_px']:.2f} off0={vm['phys_med_off0_px']:.2f} off+={vm['phys_med_offpos_px']:.2f} | "
            f"tnFR={vm['thick_needle_false_reject']:.3f} oodFA={vm['ood_fa_at_090']:.3f} "
            f"posR={vm['pos_rec_at_090']:.3f} AUROC={vm['valid_auroc']:.3f} cfP={vm['cf_fixed_P_drift_px']:.2f}"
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
