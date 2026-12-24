"""Parallel domain-randomized + counterfactual-pair dataset generator (Stage 2.2).

Generates compact ``.npz`` shards strictly from ``drop3d.simulator`` (ZERO real
images!) using the exact pixel-center letterbox helpers in ``drop3d.locator``.

Upgrades over Stage 2.1:
* Post-render geometric truth strictly from rendered pixels (zero fake negatives).
* 10% geometrically solved single-side off-bottom tilted positive stages.
* Scale-aware substrate defocus distribution (incl. sharp drop + heavy dark blur).
* Counterfactual pair cohorts (all members strictly inside the same split!):
    - cohort_type=1 (25%): (base, thick_inserted, thick_hover, pendant_ood,
                            occluding_needle_ood, near_contact_smudge)
    - cohort_type=2 (10%): fixed-P varying horizon offset {0, 3, 8, 14}
    - cohort_type=3 (10%): fixed-O varying physical baseline P = O + {0, 3, 8, 14}
* Visibility-weighted dual baseline targets (``phys_base_cols/w``, ``opt_base_cols/w``)
  and 4-attr masked quality targets (``has_drop, extra_drop, drop_clipped, contact_occluded``).

Usage (from repo root):
    python ml/dataset.py --out _dev/stage2_2_data --train 36000 --val 2400 --test 1000 --workers 12
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from drop3d import locator as loc  # noqa: E402
from drop3d import simulator as sim  # noqa: E402

ASPECT_SHAPES: tuple[tuple[int, int], ...] = (
    (240, 320),
    (256, 320),
    (192, 320),
    (256, 256),
)

SHARD_SIZE = 2500


def _sample_sub_blur(rng: np.random.Generator) -> float:
    """Scale-aware substrate defocus distribution for 320-px-wide frames."""
    u = float(rng.random())
    if u < 0.35:
        return float(rng.uniform(0.0, 1.2))
    if u < 0.75:
        return float(rng.uniform(1.2, 3.5))
    if u < 0.95:
        return float(rng.uniform(3.5, 6.0))
    return float(rng.uniform(6.0, 9.0))


def _solve_single_side_offbottom(
    rng: np.random.Generator,
    h: int,
    w: int,
    theta: float,
    bond: float,
    asym: float,
) -> tuple[float, float, float, float] | None:
    """Solve ``(tilt_k, cx, base_y, radius_px)`` so drop is intact while one substrate side exits bottom."""
    for _ in range(16):
        sign = 1.0 if int(rng.integers(0, 2)) == 0 else -1.0
        tilt_k = sign * float(rng.uniform(0.10, 0.25))
        q = math.hypot(1.0, tilt_k)
        radius_px = float(rng.uniform(28.0, 0.28 * w))
        try:
            mer = sim.sessile_meridian(theta, bond=bond, radius_px=radius_px, asymmetry=asym)
        except ValueError:
            continue
        r_c = max(float(mer["contact_r_left"]), float(mer["contact_r_right"]))
        h_px = float(mer["height_px"])
        max_r = float(mer["max_r_px"])
        # Keep drop horizontally with >= 14% W clear substrate on the higher side
        if sign > 0:
            cx_lo = max(0.22 * w, max_r + 0.14 * w)
            cx_hi = min(0.82 * w, w - max_r - 6.0)
        else:
            cx_lo = max(0.18 * w, max_r + 6.0)
            cx_hi = min(0.78 * w, w - max_r - 0.14 * w)
        if cx_hi <= cx_lo + 4.0:
            continue
        cx = float(rng.uniform(cx_lo, cx_hi))
        # Contact offsets relative to base_y
        dy_low = abs(tilt_k) * r_c / q
        by_max = h - 5.0 - dy_low
        # Require lower edge of substrate (at x=w for k>0, x=0 for k<0) to exit y >= h
        dist_exit = (w - cx) if sign > 0 else cx
        by_min_exit = h + 2.0 - abs(tilt_k) * dist_exit
        by_min_top = h_px / q + 6.0
        by_lo = max(by_min_exit, by_min_top, 0.55 * h)
        if by_max > by_lo + 2.0:
            base_y = float(rng.uniform(by_lo, by_max))
            return tilt_k, cx, base_y, radius_px
    return None


def _sample_wide_spec(
    seed: int,
    stress: bool = False,
    force_ood_mode: str | None = None,
    force_valid: bool = False,
) -> tuple[sim.SessileSpec, bool, bool]:
    """Sample a wide domain-randomized sessile spec (labels finalized post-render!)."""
    rng = np.random.default_rng(int(seed))
    h, w = ASPECT_SHAPES[int(rng.integers(0, len(ASPECT_SHAPES)))]
    if force_ood_mode is not None:
        is_ood = force_ood_mode != "none"
    elif force_valid:
        is_ood = False
    else:
        is_ood = float(rng.random()) < 0.35

    polarity = "dark" if float(rng.random()) < 0.65 else "bright"
    theta = float(rng.uniform(12.0, 168.0))
    bond = float(rng.uniform(0.0, 0.55))
    asym = float(rng.uniform(-0.10, 0.10))

    # 10% geometrically solved single-side off-bottom tilted positive stages
    single_side_solved = None
    if (not is_ood) and float(rng.random()) < 0.10:
        single_side_solved = _solve_single_side_offbottom(rng, h, w, max(35.0, min(160.0, theta)), bond, asym)

    if single_side_solved is not None:
        tilt_k, cx, base_y, radius_px = single_side_solved
        theta = max(35.0, min(160.0, theta))
        t_rad = math.radians(theta)
        est_h = radius_px * (1.0 - math.cos(t_rad))
        stage_lip = float(rng.random()) < 0.35
    else:
        tilt_lim = 0.25 if stress else 0.22
        tilt_k = float(rng.uniform(-tilt_lim, tilt_lim))
        base_y = float(rng.uniform(0.45 * h, 0.94 * h))
        cx = float(rng.uniform(0.24 * w, 0.76 * w))

        target_w_px = float(rng.uniform(0.14 * w, 0.66 * w))
        t_rad = math.radians(theta)
        sin_max = 1.0 if theta >= 90.0 else math.sin(t_rad)
        r_target = target_w_px / max(2.0 * sin_max, 0.30)
        max_r_left = (cx - 0.05 * w) / max(sin_max * (1.0 + abs(asym)), 0.20)
        max_r_right = (0.95 * w - cx) / max(sin_max * (1.0 + abs(asym)), 0.20)
        max_r_top = (base_y - 0.08 * h) / max(1.0 - math.cos(t_rad), 0.10)
        radius_px = float(max(18.0, min(r_target, max_r_left, max_r_right, max_r_top)))

        q_t = math.hypot(1.0, tilt_k)
        est_cr = radius_px * math.sin(t_rad) * (1.0 + abs(asym))
        est_h = radius_px * (1.0 - math.cos(t_rad))
        if not is_ood:
            while radius_px > 20.0:
                dy_max = abs(tilt_k) * est_cr / q_t
                if (base_y + dy_max <= h - 6.0) and (base_y - dy_max >= 14.0) and (base_y - est_h / q_t >= 6.0):
                    break
                radius_px *= 0.88
                est_cr = radius_px * math.sin(t_rad) * (1.0 + abs(asym))
                est_h = radius_px * (1.0 - math.cos(t_rad))
        if est_h < 5.0:
            theta = float(max(theta, 22.0))
            t_rad = math.radians(theta)
            est_h = radius_px * (1.0 - math.cos(t_rad))
        if not is_ood and base_y - est_h < 0.06 * h:
            base_y = float(min(0.94 * h, est_h + 0.08 * h))
        stage_lip = abs(tilt_k) > 0.06 and float(rng.random()) < 0.18

    if polarity == "dark":
        bg_level = float(rng.uniform(175.0, 248.0))
        sub_level = float(rng.uniform(18.0, bg_level - 48.0))
        drop_level = float(rng.uniform(8.0, bg_level - 58.0))
    else:
        bg_level = float(rng.uniform(8.0, 72.0))
        sub_level = float(rng.uniform(bg_level + 48.0, 200.0))
        drop_level = float(rng.uniform(bg_level + 58.0, 248.0))

    finite_sub = float(rng.random()) < 0.55
    thickness = float(rng.uniform(6.0, 0.26 * h)) if finite_sub else None
    double_rim = bool(finite_sub and float(rng.random()) < 0.45)

    # Explicit coverage of heavy defocused dark substrate + weak reflection + sharp drop
    heavy_dark_case = float(rng.random()) < 0.18
    if heavy_dark_case:
        reflection = float(rng.uniform(0.0, 0.25))
        sub_blur_sigma = float(rng.uniform(3.5, 8.5))
        psf_sigma = float(rng.uniform(0.4, 1.4))
        off_prob = 0.20
    else:
        reflection = float(rng.uniform(0.25, 0.90)) if float(rng.random()) < 0.70 else float(rng.uniform(0.0, 0.20))
        sub_blur_sigma = _sample_sub_blur(rng)
        psf_sigma = float(rng.uniform(0.4, 3.2 if stress else 2.6))
        off_prob = 0.30

    if float(rng.random()) < off_prob and est_h > 10.0:
        max_off = max(2.0, min(16.0, 0.45 * est_h))
        horizon_offset_px = float(rng.uniform(2.0, max_off)) if max_off > 2.0 else 0.0
    else:
        horizon_offset_px = 0.0

    stage_dust = int(rng.integers(1, 5)) if float(rng.random()) < 0.50 else 0
    caustic = float(rng.uniform(0.20, 0.85)) if float(rng.random()) < 0.55 else 0.0

    needle_choices = ("none", "none", "hover", "touch", "inserted", "off_axis")
    needle_mode = str(needle_choices[int(rng.integers(0, len(needle_choices)))])
    needle_w = float(rng.uniform(0.03 * w, 0.18 * w))
    needle_off = float(rng.uniform(-0.08 * w, 0.08 * w)) if needle_mode == "off_axis" else 0.0
    meniscus_flare = float(rng.uniform(0.20, 0.80)) if (needle_mode == "inserted" and float(rng.random()) < 0.60) else 0.0

    motion_len = int(rng.choice([3, 5, 7])) if float(rng.random()) < (0.28 if stress else 0.18) else 0
    motion_ang = float(rng.uniform(-30.0, 30.0))
    noise_sigma = float(rng.uniform(0.5, 11.0 if stress else 8.5))
    shot_noise = float(rng.uniform(0.0, 0.06)) if float(rng.random()) < 0.35 else 0.0
    bg_grad = (float(rng.uniform(-45.0, 45.0)), float(rng.uniform(-35.0, 35.0)))
    vignette = float(rng.uniform(0.0, 0.38))
    jpeg_q = int(rng.integers(45, 96)) if float(rng.random()) < 0.45 else None

    ood_mode = "none"
    if is_ood:
        ood_pool = sim.OOD_MODES + ("empty_substrate",)
        ood_mode = force_ood_mode if force_ood_mode is not None else str(ood_pool[int(rng.integers(0, len(ood_pool)))])
        if ood_mode == "empty_substrate" and float(rng.random()) < 0.75:
            stage_dust = int(rng.integers(2, 6))
        if ood_mode == "clipped_drop":
            cx = float(0.02 * w if int(rng.integers(0, 2)) == 0 else 0.98 * w)
        elif ood_mode == "border_touch_drop":
            # Use exact meridian max_r_px so outer flank reliably crosses frame border!
            r_bt = max(24.0, min(radius_px, 0.28 * w))
            try:
                mer_bt = sim.sessile_meridian(theta, bond=bond, radius_px=r_bt, asymmetry=asym)
                max_r_bt = float(mer_bt["max_r_px"])
                radius_px = r_bt
            except ValueError:
                max_r_bt = r_bt
            cx = float(max_r_bt * 0.80 if int(rng.integers(0, 2)) == 0 else w - max_r_bt * 0.80)
        elif ood_mode == "needle_blocks_contact":
            needle_mode = "blocks_contact"
            needle_off = -1.0 if int(rng.integers(0, 2)) == 0 else 1.0
            needle_w = float(rng.uniform(0.08 * w, 0.18 * w))
        elif ood_mode == "pendant_plus_sessile":
            needle_mode = "hover"
            # Guarantee generous headroom above sessile apex so pendant is visibly drawn
            radius_px = float(min(radius_px, 0.22 * w))
            t_rad = math.radians(theta)
            est_h = radius_px * (1.0 - math.cos(t_rad))
            if base_y - est_h < 0.30 * h:
                base_y = float(min(0.95 * h, max(base_y, est_h + 0.32 * h)))
                if base_y - est_h < 0.26 * h:
                    radius_px *= 0.65
            needle_w = float(np.clip(needle_w, 0.04 * w, 0.12 * w))

    spec = sim.SessileSpec(
        theta_deg=theta,
        bond=bond,
        radius_px=radius_px,
        asymmetry=asym,
        shape=(h, w),
        cx=cx,
        base_y=base_y,
        tilt_k=tilt_k,
        polarity=polarity,
        substrate_thickness=thickness,
        double_rim=double_rim,
        reflection_strength=reflection,
        internal_caustic=caustic,
        caustic_offset_x=float(rng.uniform(-0.20, 0.20)),
        bg_level=bg_level,
        drop_level=drop_level,
        substrate_level=sub_level,
        bg_gradient=bg_grad,
        vignette=vignette,
        needle_mode=needle_mode,
        needle_width_px=needle_w,
        needle_offset_px=needle_off,
        psf_sigma=psf_sigma,
        motion_blur_len=motion_len,
        motion_blur_angle_deg=motion_ang,
        noise_sigma=noise_sigma,
        shot_noise=shot_noise,
        jpeg_quality=jpeg_q,
        supersample=2,
        horizon_offset_px=horizon_offset_px,
        sub_blur_sigma=sub_blur_sigma,
        meniscus_flare=meniscus_flare,
        stage_dust=stage_dust,
        stage_lip=stage_lip,
        ood_mode=ood_mode,
        tier="stage2_2_stress" if stress else "stage2_2_train",
        seed=int(seed),
    )
    has_contacts = (ood_mode == "none")
    has_baseline = ood_mode not in ("flat_blank", "noise_only")
    return spec, has_contacts, has_baseline


def _generate_cohort_entries(seed: int, cohort_id: int, stress: bool) -> list[tuple[sim.SessileSpec, int, int, int]]:
    """Return list of ``(spec, cohort_id, cohort_type, needle_flag)``."""
    if stress:
        sp, _hc, _hb = _sample_wide_spec(seed, stress=True)
        n_flag = 1 if (sp.ood_mode == "none" and sp.needle_mode in ("hover", "touch", "inserted", "off_axis") and sp.needle_width_px >= 0.08 * sp.shape[1]) else 0
        return [(sp, cohort_id, 0, n_flag)]

    rng = np.random.default_rng(int(seed) + 7919)
    u = float(rng.random())
    # Rebalanced by FINAL sample share (~68% type0 IID, ~17% type1, ~7.5% type2, ~7.5% type3)
    if u < 0.912:
        sp, _hc, _hb = _sample_wide_spec(seed, stress=False)
        n_flag = 1 if (sp.ood_mode == "none" and sp.needle_mode in ("hover", "touch", "inserted", "off_axis") and sp.needle_width_px >= 0.08 * sp.shape[1]) else 0
        return [(sp, cohort_id, 0, n_flag)]

    if u < 0.950:
        # Counterfactual cohort_type=1 (6 balanced variants, ZERO needle-presence shortcut):
        # P(valid=1 | no_needle) = 1/2 = 50%, P(valid=1 | thick_needle) = 2/4 = 50%
        base_sp, _hc, _hb = _sample_wide_spec(seed, stress=False, force_valid=True)
        h, w = base_sp.shape
        t_rad = math.radians(base_sp.theta_deg)
        est_h = base_sp.radius_px * (1.0 - math.cos(t_rad))
        if base_sp.base_y is not None and (base_sp.base_y - est_h < 0.30 * h):
            base_sp.radius_px = max(18.0, base_sp.radius_px * 0.65)
        thick_w = float(rng.uniform(0.09 * w, 0.17 * w))

        v_base = copy.copy(base_sp)
        v_base.needle_mode = "none"
        v_base.meniscus_flare = 0.0
        v_base.stage_dust = int(rng.integers(1, 5)) if float(rng.random()) < 0.50 else 0

        v_multi = copy.copy(v_base)
        v_multi.ood_mode = "multi_drop"
        v_multi.needle_mode = "none"

        v_ins = copy.copy(v_base)
        v_ins.needle_mode = "inserted"
        v_ins.needle_width_px = thick_w
        v_ins.meniscus_flare = float(rng.uniform(0.25, 0.75))

        v_hov = copy.copy(v_base)
        v_hov.needle_mode = "hover"
        v_hov.needle_width_px = thick_w

        v_pend = copy.copy(v_base)
        v_pend.ood_mode = "pendant_plus_sessile"
        v_pend.needle_mode = "hover"
        v_pend.needle_width_px = min(thick_w, 0.12 * w)

        v_occ = copy.copy(v_base)
        v_occ.ood_mode = "needle_blocks_contact"
        v_occ.needle_mode = "blocks_contact"
        v_occ.needle_width_px = thick_w
        v_occ.needle_offset_px = -1.0 if int(rng.integers(0, 2)) == 0 else 1.0

        return [
            (v_base, cohort_id, 1, 0),
            (v_multi, cohort_id, 1, 0),
            (v_ins, cohort_id, 1, 1),
            (v_hov, cohort_id, 1, 1),
            (v_pend, cohort_id, 1, 0),
            (v_occ, cohort_id, 1, 0),
        ]

    # Horizon-offset counterfactual cohorts (deltas in {0, 2, 6, 12})
    base_sp, _hc, _hb = _sample_wide_spec(seed, stress=False, force_valid=True)
    deltas = (0.0, 2.0, 6.0, 12.0)
    h, _w = base_sp.shape
    q = math.hypot(1.0, base_sp.tilt_k)
    if u < 0.975:
        # cohort_type=2: fixed physical baseline P, vary optical horizon offset
        out = []
        for d in deltas:
            sp_i = copy.copy(base_sp)
            sp_i.horizon_offset_px = float(d)
            out.append((sp_i, cohort_id, 2, 0))
        return out

    # cohort_type=3: fixed optical horizon O, shift P = O + d downwards
    opt_b0 = float((base_sp.base_y or 0.72 * h) - base_sp.horizon_offset_px * q)
    # Clamp so max shifted drop stays safely inside frame
    if opt_b0 + 14.0 * q > h - 10.0:
        opt_b0 = max(0.45 * h, h - 10.0 - 14.0 * q)
    out = []
    for d in deltas:
        sp_i = copy.copy(base_sp)
        sp_i.base_y = float(opt_b0 + d * q)
        sp_i.horizon_offset_px = float(d)
        out.append((sp_i, cohort_id, 3, 0))
    return out


def _render_chunk(args: tuple[list[tuple[sim.SessileSpec, int, int, int]],]) -> dict[str, np.ndarray]:
    (entries,) = args
    cv2.setNumThreads(1)
    n = len(entries)

    images = np.empty((n, loc.NET_H, loc.NET_W), dtype=np.uint8)
    masks = np.zeros((n, loc.HM_H, loc.HM_W), dtype=np.uint8)
    contacts_hm = np.full((n, 2, 2), np.nan, dtype=np.float32)
    phys_base_cols = np.full((n, loc.HM_W), np.nan, dtype=np.float32)
    phys_base_w = np.zeros((n, loc.HM_W), dtype=np.float32)
    opt_base_cols = np.full((n, loc.HM_W), np.nan, dtype=np.float32)
    opt_base_w = np.zeros((n, loc.HM_W), dtype=np.float32)
    valid = np.zeros(n, dtype=np.uint8)
    quality_targets = np.zeros((n, 4), dtype=np.float32)
    quality_masks = np.zeros((n, 4), dtype=np.float32)
    has_contacts = np.zeros(n, dtype=np.uint8)
    has_phys_base = np.zeros(n, dtype=np.uint8)
    has_opt_base = np.zeros(n, dtype=np.uint8)
    horizon_offset_hm = np.zeros(n, dtype=np.float32)
    cohort_id_arr = np.zeros(n, dtype=np.int32)
    cohort_type_arr = np.zeros(n, dtype=np.uint8)
    needle_flag_arr = np.zeros(n, dtype=np.uint8)
    active_box = np.zeros((n, 4), dtype=np.int16)
    meta_arr = np.zeros((n, 9), dtype=np.float32)
    opt_kb_arr = np.full((n, 2), np.nan, dtype=np.float32)

    for i, (spec, cid, ctype, nflag) in enumerate(entries):
        sample = sim.simulate_sessile(spec)
        t = sample.truth
        blob, meta = loc.preprocess_letterbox(sample.image)
        images[i] = np.clip(np.round((blob[0, 0] + 1.0) * 127.5), 0, 255).astype(np.uint8)

        m_resized = cv2.resize(sample.mask, (meta.new_w, meta.new_h), interpolation=cv2.INTER_NEAREST)
        m_full = np.zeros((loc.NET_H, loc.NET_W), dtype=np.uint8)
        m_full[meta.pad_y : meta.pad_y + meta.new_h, meta.pad_x : meta.pad_x + meta.new_w] = m_resized
        m_hm = cv2.resize(m_full, (loc.HM_W, loc.HM_H), interpolation=cv2.INTER_NEAREST)
        masks[i] = m_hm

        u0, v0, u1, v1 = meta.active_hm_box
        active_box[i] = (u0, v0, u1, v1)
        cohort_id_arr[i] = int(cid)
        cohort_type_arr[i] = int(ctype)
        needle_flag_arr[i] = int(nflag and bool(t["measurable"]))

        has_drop_b = bool(t.get("has_drop", False))
        extra_b = bool(t.get("extra_drop", False))
        clip_b = bool(t.get("drop_clipped", False))
        occ_b = bool(t.get("contact_occluded", False))
        meas_b = bool(t.get("measurable", False))

        valid[i] = 1 if meas_b else 0
        quality_targets[i] = (
            1.0 if has_drop_b else 0.0,
            1.0 if extra_b else 0.0,
            1.0 if clip_b else 0.0,
            1.0 if occ_b else 0.0,
        )
        # Masked BCE: extra/clip/occ are undefined ("not applicable") when has_drop == 0
        quality_masks[i] = (1.0, 1.0, 1.0, 1.0) if has_drop_b else (1.0, 0.0, 0.0, 0.0)

        has_c = bool(meas_b and t.get("left_contact") is not None and t.get("right_contact") is not None)
        has_contacts[i] = 1 if has_c else 0
        if has_c:
            lx, ly = t["left_contact"]
            rx, ry = t["right_contact"]
            ul, vl = loc.orig_to_hm(lx, ly, meta)
            ur, vr = loc.orig_to_hm(rx, ry, meta)
            contacts_hm[i, 0] = (ul, vl)
            contacts_hm[i, 1] = (ur, vr)

        drop_hm_cols = np.any(m_hm == sim.MASK_DROP, axis=0)
        needle_hm_cols = np.any(m_hm == sim.MASK_NEEDLE, axis=0)

        if t.get("baseline_k") is not None:
            kp = float(t["baseline_k"])
            bp = float(t["baseline_b"])
            us = np.arange(u0, u1, dtype=np.float64)
            xs, _ = loc.hm_to_orig(us, np.zeros_like(us), meta)
            _, vs_p = loc.orig_to_hm(xs, kp * xs + bp, meta)
            in_rng_p = (vs_p >= v0) & (vs_p <= v1 - 1)
            u_int = us[in_rng_p].astype(np.int32)
            phys_base_cols[i, u_int] = vs_p[in_rng_p].astype(np.float32)

            if has_drop_b:
                w_row = np.full(loc.HM_W, 0.0, dtype=np.float32)
                w_row[u_int] = 0.2
                if has_c:
                    ul_i, ur_i = float(contacts_hm[i, 0, 0]), float(contacts_hm[i, 1, 0])
                    for u_c in u_int:
                        if abs(u_c - ul_i) <= 16.0 or abs(u_c - ur_i) <= 16.0:
                            w_row[u_c] = 1.0
                phys_base_w[i] = w_row
                if float(w_row.sum()) > 0.0:
                    has_phys_base[i] = 1

        if t.get("optical_baseline_k") is not None:
            ko = float(t["optical_baseline_k"])
            bo = float(t["optical_baseline_b"])
            opt_kb_arr[i] = (ko, bo)
            us = np.arange(u0, u1, dtype=np.float64)
            xs, _ = loc.hm_to_orig(us, np.zeros_like(us), meta)
            _, vs_o = loc.orig_to_hm(xs, ko * xs + bo, meta)
            in_rng_o = (vs_o >= v0) & (vs_o <= v1 - 1)
            u_int = us[in_rng_o].astype(np.int32)
            opt_base_cols[i, u_int] = vs_o[in_rng_o].astype(np.float32)

            w_opt = np.zeros(loc.HM_W, dtype=np.float32)
            for u_c in u_int:
                if (not drop_hm_cols[u_c]) and (not needle_hm_cols[u_c]):
                    w_opt[u_c] = 1.0
            opt_base_w[i] = w_opt
            if float(w_opt.sum()) > 0.0:
                has_opt_base[i] = 1

        h_off_orig = float(t.get("horizon_offset_px", 0.0))
        horizon_offset_hm[i] = float(h_off_orig * meta.scale * 0.5)

        meta_arr[i] = (
            float(t["theta_left_deg"]) if t.get("theta_left_deg") is not None else np.nan,
            float(t["theta_right_deg"]) if t.get("theta_right_deg") is not None else np.nan,
            float(t["baseline_k"]) if t.get("baseline_k") is not None else np.nan,
            float(t["baseline_b"]) if t.get("baseline_b") is not None else np.nan,
            float(meta.scale),
            float(meta.pad_x),
            float(meta.pad_y),
            float(meta.orig_h),
            float(meta.orig_w),
        )

    return {
        "images": images,
        "masks": masks,
        "contacts_hm": contacts_hm,
        "phys_base_cols": phys_base_cols,
        "phys_base_w": phys_base_w,
        "opt_base_cols": opt_base_cols,
        "opt_base_w": opt_base_w,
        "valid": valid,
        "quality_targets": quality_targets,
        "quality_masks": quality_masks,
        "has_contacts": has_contacts,
        "has_phys_base": has_phys_base,
        "has_opt_base": has_opt_base,
        "horizon_offset_hm": horizon_offset_hm,
        "cohort_id": cohort_id_arr,
        "cohort_type": cohort_type_arr,
        "needle_flag": needle_flag_arr,
        "active_box": active_box,
        "meta": meta_arr,
        "opt_kb": opt_kb_arr,
    }


def generate_split(
    out_dir: Path,
    split: str,
    n_samples: int,
    seed_base: int,
    workers: int,
    stress: bool = False,
) -> dict[str, Any]:
    split_dir = out_dir / split
    split_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    # Build cohort-grouped entries up to n_samples (never splits a cohort across shards/splits!)
    entries: list[tuple[sim.SessileSpec, int, int, int]] = []
    cid = 0
    while len(entries) < n_samples:
        c_seed = seed_base + cid * 101 + 17
        cohort = _generate_cohort_entries(c_seed, cid, stress=stress)
        if len(entries) + len(cohort) <= n_samples or not entries:
            entries.extend(cohort)
        else:
            # Fill tail with iid samples so total == n_samples cleanly
            while len(entries) < n_samples:
                sp, _hc, _hb = _sample_wide_spec(seed_base + cid * 101 + 17, stress=stress)
                n_flag = 1 if (sp.ood_mode == "none" and sp.needle_mode in ("hover", "touch", "inserted", "off_axis") and sp.needle_width_px >= 0.08 * sp.shape[1]) else 0
                entries.append((sp, cid, 0, n_flag))
                cid += 1
            break
        cid += 1
    entries = entries[:n_samples]

    shard_paths = []
    n_valid = 0
    n_ood = 0
    ctype_counts = {0: 0, 1: 0, 2: 0, 3: 0}

    for s_idx, start in enumerate(range(0, n_samples, SHARD_SIZE)):
        shard_entries = entries[start : start + SHARD_SIZE]
        chunk_sz = max(1, math.ceil(len(shard_entries) / max(1, workers)))
        chunks = [(shard_entries[j : j + chunk_sz],) for j in range(0, len(shard_entries), chunk_sz)]
        if workers <= 1 or len(chunks) == 1:
            parts = [_render_chunk(c) for c in chunks]
        else:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                parts = list(ex.map(_render_chunk, chunks))

        merged = {k: np.concatenate([p[k] for p in parts], axis=0) for k in parts[0]}
        n_valid += int(merged["valid"].sum())
        n_ood += int((merged["valid"] == 0).sum())
        for ct in (0, 1, 2, 3):
            ctype_counts[ct] += int(np.sum(merged["cohort_type"] == ct))
        shard_path = split_dir / f"{split}_{s_idx:03d}.npz"
        np.savez(shard_path, **merged)
        shard_paths.append(shard_path.name)
        print(f"  [{split}] shard {s_idx:03d}: {len(shard_entries)} samples -> {shard_path.name} ({time.perf_counter() - t0:.1f}s)", flush=True)

    info = {
        "split": split,
        "n_samples": len(entries),
        "n_valid": n_valid,
        "n_ood": n_ood,
        "cohort_types": ctype_counts,
        "seed_base": seed_base,
        "stress": stress,
        "shards": shard_paths,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (split_dir / "index.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default=str(ROOT / "_dev" / "stage2_2_data"))
    parser.add_argument("--train", type=int, default=36000)
    parser.add_argument("--val", type=int, default=2400)
    parser.add_argument("--test", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.train > 0:
        print(f"Generating train={args.train} (workers={args.workers})...", flush=True)
        generate_split(out_dir, "train", args.train, seed_base=1_000_000, workers=args.workers, stress=False)
    if args.val > 0:
        print(f"Generating val={args.val} (workers={args.workers})...", flush=True)
        generate_split(out_dir, "val", args.val, seed_base=11_000_000, workers=args.workers, stress=False)
    if args.test > 0:
        print(f"Generating test_synth={args.test} (workers={args.workers}, stress=True)...", flush=True)
        generate_split(out_dir, "test_synth", args.test, seed_base=21_000_000, workers=args.workers, stress=True)
    print("DATASET GENERATION COMPLETE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
