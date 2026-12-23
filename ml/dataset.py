"""Parallel domain-randomized synthetic dataset generator for DropLocator-FPN-1M.

Generates compact ``.npz`` shards strictly from ``drop3d.simulator`` (ZERO real
images!) using the exact pixel-center letterbox helpers in ``drop3d.locator``.

Usage (from repo root):
    python ml/dataset.py --out _dev/stage2_data --train 30000 --val 2000 --test 1000 --workers 12
"""
from __future__ import annotations

import argparse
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


def _sample_wide_spec(seed: int, stress: bool = False) -> tuple[sim.SessileSpec, bool, bool]:
    """Sample a wide domain-randomized sessile spec (70% valid, 30% OOD)."""
    rng = np.random.default_rng(int(seed))
    h, w = ASPECT_SHAPES[int(rng.integers(0, len(ASPECT_SHAPES)))]
    is_ood = float(rng.random()) < 0.30
    polarity = "dark" if float(rng.random()) < 0.65 else "bright"

    tilt_lim = 0.25 if stress else 0.22
    tilt_k = float(rng.uniform(-tilt_lim, tilt_lim))
    base_y = float(rng.uniform(0.42 * h, 0.96 * h))
    cx = float(rng.uniform(0.24 * w, 0.76 * w))

    theta = float(rng.uniform(10.0, 168.0))
    bond = float(rng.uniform(0.0, 0.55))
    asym = float(rng.uniform(-0.10, 0.10))

    # Choose target footprint width 14%..68% of W while keeping unclipped margins
    target_w_px = float(rng.uniform(0.14 * w, 0.68 * w))
    t_rad = math.radians(theta)
    sin_max = 1.0 if theta >= 90.0 else math.sin(t_rad)
    r_target = target_w_px / max(2.0 * sin_max, 0.30)

    # Keep apex & contacts safely inside frame for non-clipped drops (even when tilted!)
    max_r_left = (cx - 0.05 * w) / max(sin_max * (1.0 + abs(asym)), 0.20)
    max_r_right = (0.95 * w - cx) / max(sin_max * (1.0 + abs(asym)), 0.20)
    max_r_top = (base_y - 0.06 * h) / max(1.0 - math.cos(t_rad), 0.10)
    radius_px = float(max(18.0, min(r_target, max_r_left, max_r_right, max_r_top)))

    # Ensure tilted true contact points stay strictly inside [2, w-3] x [2, h-3] for positives
    q_t = math.hypot(1.0, tilt_k)
    est_cr = radius_px * math.sin(t_rad) * (1.0 + abs(asym))
    est_h = radius_px * (1.0 - math.cos(t_rad))
    if not is_ood:
        while radius_px > 20.0:
            dy_max = abs(tilt_k) * est_cr / q_t
            if (base_y + dy_max <= h - 4.0) and (base_y - dy_max >= 12.0) and (base_y - est_h / q_t >= 4.0):
                break
            radius_px *= 0.88
            est_cr = radius_px * math.sin(t_rad) * (1.0 + abs(asym))
            est_h = radius_px * (1.0 - math.cos(t_rad))

    # Avoid ultra-flat indistinguishable droplets (< 5 px tall at 320px width)
    if est_h < 5.0:
        theta = float(max(theta, 22.0))
        t_rad = math.radians(theta)
        est_h = radius_px * (1.0 - math.cos(t_rad))
    if not is_ood and base_y - est_h < 0.04 * h:
        base_y = float(min(0.95 * h, est_h + 0.06 * h))

    # Randomize optical properties identically for valid and OOD (prevents shortcuts)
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

    # Decouple reflection strength from perspective horizon_offset_px (prevents shortcuts!)
    if float(rng.random()) < 0.70:
        reflection = float(rng.uniform(0.25, 0.90))
    else:
        reflection = float(rng.uniform(0.0, 0.20))

    # 40% offset=0 (including strong reflection + 0 offset!), 60% positive offset
    # (including ~15% weak reflection + positive offset!)
    if float(rng.random()) < 0.60 and est_h > 10.0:
        max_off = max(2.0, min(18.0, 0.45 * est_h))
        horizon_offset_px = float(rng.uniform(2.0, max_off)) if max_off > 2.0 else 0.0
    else:
        horizon_offset_px = 0.0
    sub_blur_sigma = float(rng.uniform(0.8, 4.8)) if float(rng.random()) < 0.65 else 0.0
    stage_dust = int(rng.integers(0, 4)) if float(rng.random()) < 0.45 else 0

    caustic = float(rng.uniform(0.20, 0.85)) if float(rng.random()) < 0.55 else 0.0

    needle_choices = ("none", "none", "hover", "touch", "inserted", "off_axis")
    needle_mode = str(needle_choices[int(rng.integers(0, len(needle_choices)))])
    needle_w = float(rng.uniform(0.03 * w, 0.18 * w))
    needle_off = float(rng.uniform(-0.08 * w, 0.08 * w)) if needle_mode == "off_axis" else 0.0
    meniscus_flare = float(rng.uniform(0.20, 0.80)) if (needle_mode == "inserted" and float(rng.random()) < 0.60) else 0.0

    psf_hi = 3.2 if stress else 2.6
    psf_sigma = float(rng.uniform(0.4, psf_hi))
    motion_len = int(rng.choice([3, 5, 7])) if float(rng.random()) < (0.28 if stress else 0.18) else 0
    motion_ang = float(rng.uniform(-30.0, 30.0))
    noise_hi = 11.0 if stress else 8.5
    noise_sigma = float(rng.uniform(0.5, noise_hi))
    shot_noise = float(rng.uniform(0.0, 0.06)) if float(rng.random()) < 0.35 else 0.0
    bg_grad = (float(rng.uniform(-45.0, 45.0)), float(rng.uniform(-35.0, 35.0)))
    vignette = float(rng.uniform(0.0, 0.38))
    jpeg_q = int(rng.integers(45, 96)) if float(rng.random()) < 0.45 else None

    ood_mode = "none"
    has_contacts = True
    has_baseline = True
    if is_ood:
        ood_mode = str(sim.OOD_MODES[int(rng.integers(0, len(sim.OOD_MODES)))])
        has_contacts = False
        if ood_mode in ("flat_blank", "noise_only"):
            has_baseline = False
        elif ood_mode == "clipped_drop":
            cx = float(0.02 * w if int(rng.integers(0, 2)) == 0 else 0.98 * w)
        elif ood_mode == "border_touch_drop":
            est_r_bt = min(radius_px, 0.28 * w)
            cx = float(est_r_bt * 0.72 if int(rng.integers(0, 2)) == 0 else w - est_r_bt * 0.72)
        elif ood_mode == "needle_blocks_contact":
            needle_mode = "blocks_contact"
            needle_off = -1.0 if int(rng.integers(0, 2)) == 0 else 1.0
            needle_w = float(rng.uniform(0.08 * w, 0.18 * w))
        elif ood_mode == "pendant_plus_sessile":
            needle_mode = "hover"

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
        ood_mode=ood_mode,
        tier="stage2_1_stress" if stress else "stage2_1_train",
        seed=int(seed),
    )
    return spec, has_contacts, has_baseline


def _render_chunk(args: tuple[list[int], bool]) -> dict[str, np.ndarray]:
    seeds, stress = args
    cv2.setNumThreads(1)
    n = len(seeds)

    images = np.empty((n, loc.NET_H, loc.NET_W), dtype=np.uint8)
    masks = np.zeros((n, loc.HM_H, loc.HM_W), dtype=np.uint8)
    contacts_hm = np.full((n, 2, 2), np.nan, dtype=np.float32)
    baseline_cols = np.full((n, loc.HM_W), np.nan, dtype=np.float32)
    valid = np.zeros(n, dtype=np.uint8)
    has_contacts = np.zeros(n, dtype=np.uint8)
    has_baseline = np.zeros(n, dtype=np.uint8)
    active_box = np.zeros((n, 4), dtype=np.int16)
    meta_arr = np.zeros((n, 9), dtype=np.float32)

    for i, seed in enumerate(seeds):
        spec, hc, hb = _sample_wide_spec(seed, stress=stress)
        sample = sim.simulate_sessile(spec)
        blob, meta = loc.preprocess_letterbox(sample.image)
        # Store compact uint8 letterboxed grayscale matching blob[0,0] = gray/127.5 - 1
        img_lb = np.clip(np.round((blob[0, 0] + 1.0) * 127.5), 0, 255).astype(np.uint8)
        images[i] = img_lb

        # Letterbox semantic mask with identical geometry using INTER_NEAREST
        m_resized = cv2.resize(sample.mask, (meta.new_w, meta.new_h), interpolation=cv2.INTER_NEAREST)
        m_full = np.zeros((loc.NET_H, loc.NET_W), dtype=np.uint8)
        m_full[meta.pad_y : meta.pad_y + meta.new_h, meta.pad_x : meta.pad_x + meta.new_w] = m_resized
        masks[i] = cv2.resize(m_full, (loc.HM_W, loc.HM_H), interpolation=cv2.INTER_NEAREST)

        u0, v0, u1, v1 = meta.active_hm_box
        active_box[i] = (u0, v0, u1, v1)
        valid[i] = 1 if sample.truth["measurable"] else 0
        has_contacts[i] = 1 if (hc and sample.truth["left_contact"] is not None) else 0
        has_baseline[i] = 1 if (hb and sample.truth["baseline_k"] is not None) else 0

        if has_contacts[i]:
            lx, ly = sample.truth["left_contact"]
            rx, ry = sample.truth["right_contact"]
            ul, vl = loc.orig_to_hm(lx, ly, meta)
            ur, vr = loc.orig_to_hm(rx, ry, meta)
            contacts_hm[i, 0] = (ul, vl)
            contacts_hm[i, 1] = (ur, vr)

        if has_baseline[i]:
            k = float(sample.truth["baseline_k"])
            b = float(sample.truth["baseline_b"])
            us = np.arange(u0, u1, dtype=np.float64)
            xs, _ = loc.hm_to_orig(us, np.zeros_like(us), meta)
            ys = k * xs + b
            _, vs = loc.orig_to_hm(xs, ys, meta)
            in_range = (vs >= v0) & (vs <= v1 - 1)
            row = baseline_cols[i]
            row[us[in_range].astype(np.int32)] = vs[in_range].astype(np.float32)

        meta_arr[i] = (
            float(sample.truth["theta_left_deg"]) if sample.truth["theta_left_deg"] is not None else np.nan,
            float(sample.truth["theta_right_deg"]) if sample.truth["theta_right_deg"] is not None else np.nan,
            float(sample.truth["baseline_k"]) if sample.truth["baseline_k"] is not None else np.nan,
            float(sample.truth["baseline_b"]) if sample.truth["baseline_b"] is not None else np.nan,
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
        "baseline_cols": baseline_cols,
        "valid": valid,
        "has_contacts": has_contacts,
        "has_baseline": has_baseline,
        "active_box": active_box,
        "meta": meta_arr,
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

    all_seeds = [seed_base + i * 101 + 17 for i in range(n_samples)]
    shard_paths = []
    n_valid = 0
    n_ood = 0

    for s_idx, start in enumerate(range(0, n_samples, SHARD_SIZE)):
        shard_seeds = all_seeds[start : start + SHARD_SIZE]
        chunk_sz = max(1, math.ceil(len(shard_seeds) / max(1, workers)))
        chunks = [(shard_seeds[j : j + chunk_sz], stress) for j in range(0, len(shard_seeds), chunk_sz)]
        if workers <= 1 or len(chunks) == 1:
            parts = [_render_chunk(c) for c in chunks]
        else:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                parts = list(ex.map(_render_chunk, chunks))

        merged = {k: np.concatenate([p[k] for p in parts], axis=0) for k in parts[0]}
        n_valid += int(merged["valid"].sum())
        n_ood += int((merged["valid"] == 0).sum())
        shard_path = split_dir / f"{split}_{s_idx:03d}.npz"
        np.savez(shard_path, **merged)
        shard_paths.append(shard_path.name)
        print(f"  [{split}] shard {s_idx:03d}: {len(shard_seeds)} samples -> {shard_path.name} ({time.perf_counter() - t0:.1f}s)", flush=True)

    info = {
        "split": split,
        "n_samples": n_samples,
        "n_valid": n_valid,
        "n_ood": n_ood,
        "seed_base": seed_base,
        "stress": stress,
        "shards": shard_paths,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (split_dir / "index.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default=str(ROOT / "_dev" / "stage2_data"))
    parser.add_argument("--train", type=int, default=30000)
    parser.add_argument("--val", type=int, default=2000)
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
