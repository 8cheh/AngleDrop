"""Stress benchmark comparing AngleDrop & Drop-3D across synthetic tiers.

Run from repo root:
    python validation/sim_benchmark.py --n 10
    python validation/sim_benchmark.py --n 10 --json _dev/sim_bench.json

Note: Synthetic benchmarks verify numerical pipelines, domain robustness, and
OOD refusal behaviour. They do NOT substitute for validation on calibrated real
instrument samples.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
YL_DIR = ROOT / "Y-L and other methods"
if str(YL_DIR) not in sys.path:
    sys.path.insert(0, str(YL_DIR))

import drop3d  # noqa: E402
from drop3d import simulator as sim  # noqa: E402
from drop3d.contact_angle import measure_contact  # noqa: E402
import precision as pr  # noqa: E402

ANGLES = (25.0, 45.0, 70.0, 95.0, 120.0, 145.0)
TIERS = ("clean", "realistic", "harsh")


def _summarize_errors(errs: list[float], base_errs: list[float], total: int) -> dict[str, Any]:
    ok = len(errs)
    if ok == 0:
        return {
            "ok": 0,
            "total": total,
            "coverage": 0.0,
            "mae_deg": None,
            "max_err_deg": None,
            "bias_deg": None,
            "base_mae_px": None,
        }
    arr = np.asarray(errs, dtype=float)
    barr = np.asarray(base_errs, dtype=float) if base_errs else np.array([], dtype=float)
    return {
        "ok": ok,
        "total": total,
        "coverage": round(ok / total, 4),
        "mae_deg": round(float(np.mean(np.abs(arr))), 4),
        "max_err_deg": round(float(np.max(np.abs(arr))), 4),
        "bias_deg": round(float(np.mean(arr)), 4),
        "base_mae_px": round(float(np.mean(np.abs(barr))), 4) if barr.size else None,
    }


def eval_sessile_tiers(n_per_angle: int, seed: int) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for t_idx, tier in enumerate(TIERS):
        errs: list[float] = []
        base_errs: list[float] = []
        total = 0
        for a_idx, theta in enumerate(ANGLES):
            for k in range(n_per_angle):
                total += 1
                s_seed = seed + t_idx * 100_000 + a_idx * 1_000 + k * 17
                spec = sim.sample_spec(tier, seed=s_seed, theta_deg=theta)
                sample = sim.simulate_sessile(spec)
                true_avg = 0.5 * (sample.truth["theta_left_deg"] + sample.truth["theta_right_deg"])
                true_by = sample.truth["baseline_y_center"]
                try:
                    res = pr.measure(sample.image)
                except pr.Unmeasurable:
                    continue
                errs.append(float(res["avg"]) - true_avg)
                pred_by = float(res["k"]) * (0.5 * sample.image.shape[1]) + float(res["b"])
                base_errs.append(pred_by - true_by)
        results[tier] = _summarize_errors(errs, base_errs, total)
    return results


def eval_drop3d_geometry(n_per_angle: int, seed: int, noise_px: float = 0.25) -> dict[str, Any]:
    rng = np.random.default_rng(seed + 424_242)
    errs: list[float] = []
    total = 0
    for theta in ANGLES:
        for _ in range(n_per_angle):
            total += 1
            bond = float(rng.uniform(0.0, 0.35))
            radius = 175.0 if theta < 35.0 else 130.0
            mer = sim.sessile_meridian(theta, bond=bond, radius_px=radius, n_pts=180)
            # Build noisy contour branches (drop contact point at z=0, r<=0 left, r>=0 right)
            left_pts = np.column_stack([mer["r_left"][::-1], mer["z_left"][::-1]])
            right_pts = np.column_stack([mer["r_right"][::-1], mer["z_right"][::-1]])
            left_pts = left_pts + rng.normal(0.0, noise_px, size=left_pts.shape)
            right_pts = right_pts + rng.normal(0.0, noise_px, size=right_pts.shape)
            res = measure_contact(left_pts, right_pts, baseline_z=0.0, method="circle")
            if res.ok and res.angle_deg is not None:
                errs.append(float(res.angle_deg) - theta)
    return _summarize_errors(errs, [], total)


def eval_ood(n_total: int, seed: int) -> dict[str, Any]:
    rejected = 0
    false_accepts = 0
    by_mode: dict[str, dict[str, int]] = {}
    for i in range(n_total):
        mode = sim.OOD_MODES[i % len(sim.OOD_MODES)]
        s_seed = seed + 500_000 + i * 31
        spec = sim.sample_spec("ood", seed=s_seed)
        spec.ood_mode = mode
        if mode == "clipped_drop":
            spec.cx = 0.03 * spec.shape[1] if (i % 2 == 0) else 0.97 * spec.shape[1]
        elif mode == "needle_blocks_contact":
            spec.needle_mode = "blocks_contact"
            spec.needle_offset_px = -1.0 if (i % 2 == 0) else 1.0
        sample = sim.simulate_sessile(spec)
        slot = by_mode.setdefault(mode, {"total": 0, "rejected": 0, "accepted": 0})
        slot["total"] += 1
        try:
            pr.measure(sample.image)
        except pr.Unmeasurable:
            rejected += 1
            slot["rejected"] += 1
        else:
            false_accepts += 1
            slot["accepted"] += 1
    return {
        "total": n_total,
        "rejected": rejected,
        "false_accepts": false_accepts,
        "rejection_rate": round(rejected / max(1, n_total), 4),
        "by_mode": by_mode,
    }


def eval_pendant(n_per_bo: int, seed: int) -> dict[str, Any]:
    delta_rho = 998.2
    px_mm = 0.025
    radius_px = 60.0
    valid_total = 0
    valid_ok = 0
    rel_errs: list[float] = []

    for b_idx, bo in enumerate((0.15, 0.30, 0.45)):
        true_gamma = float(drop3d.surface_tension(delta_rho, radius_px, px_mm, bo))
        for k in range(n_per_bo):
            valid_total += 1
            degraded = k >= max(1, n_per_bo // 2)
            sample = sim.simulate_pendant(
                bond=bo,
                radius_px=radius_px,
                noise=4.5 if degraded else 2.5,
                illumination=0.12 if degraded else 0.0,
                psf_sigma=0.6 if degraded else 0.0,
                seed=seed + 700_000 + b_idx * 1000 + k * 19,
            )
            seg = drop3d.segment_drop(sample.image)
            if not seg.ok:
                continue
            pts = drop3d.extract_profile(sample.image, seg)
            fit = drop3d.young_laplace_fit(pts)
            rep = drop3d.assess(pts, fit, px_size_mm=px_mm, delta_rho=delta_rho)
            if fit.ok and rep.ok:
                valid_ok += 1
                gamma = float(drop3d.surface_tension(delta_rho, fit.radius_px, px_mm, fit.bond))
                rel_errs.append(100.0 * abs(gamma - true_gamma) / true_gamma)

    # Low-Bond ill-conditioned drops must be rejected 100% of the time
    low_bo_total = max(3, n_per_bo)
    low_bo_rejected = 0
    for k in range(low_bo_total):
        sample = sim.simulate_pendant(
            bond=0.03,
            radius_px=radius_px,
            noise=2.5,
            seed=seed + 800_000 + k * 23,
        )
        seg = drop3d.segment_drop(sample.image)
        if not seg.ok:
            low_bo_rejected += 1
            continue
        pts = drop3d.extract_profile(sample.image, seg)
        fit = drop3d.young_laplace_fit(pts)
        rep = drop3d.assess(pts, fit, px_size_mm=px_mm, delta_rho=delta_rho)
        if not (fit.ok and rep.ok):
            low_bo_rejected += 1

    return {
        "valid_ok": valid_ok,
        "valid_total": valid_total,
        "valid_pass_rate": round(valid_ok / max(1, valid_total), 4),
        "gamma_mape_pct": round(float(np.mean(rel_errs)), 4) if rel_errs else None,
        "gamma_max_rel_pct": round(float(np.max(rel_errs)), 4) if rel_errs else None,
        "low_bo_rejected": low_bo_rejected,
        "low_bo_total": low_bo_total,
        "low_bo_reject_rate": round(low_bo_rejected / max(1, low_bo_total), 4),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="AngleDrop & Drop-3D synthetic stress benchmark")
    parser.add_argument("--n", type=int, default=10, help="Samples per angle / Bo")
    parser.add_argument("--seed", type=int, default=2026, help="Base random seed")
    parser.add_argument("--json", type=str, default=None, help="Optional output JSON path")
    args = parser.parse_args()

    cv2.setNumThreads(1)
    t0 = time.perf_counter()

    sessile = eval_sessile_tiers(args.n, args.seed)
    geometry = eval_drop3d_geometry(args.n, args.seed)
    ood = eval_ood(args.n * 3, args.seed)
    pendant = eval_pendant(max(2, args.n // 2), args.seed)
    elapsed = round(time.perf_counter() - t0, 2)

    report = {
        "n_per_angle": args.n,
        "seed": args.seed,
        "angles_deg": list(ANGLES),
        "elapsed_s": elapsed,
        "sessile_precision": sessile,
        "drop3d_geometry_circle": geometry,
        "ood_refusal": ood,
        "pendant_tensiometry": pendant,
        "caveat": "Synthetic stress benchmark only; does not substitute for real calibrated sample validation.",
    }

    print(f"=== AngleDrop Synthetic Stress Benchmark (n={args.n}, elapsed={elapsed}s) ===")
    print("Sessile precision.measure():")
    for tier, row in sessile.items():
        print(
            f"  {tier:10s} ok={row['ok']:2d}/{row['total']:2d} "
            f"cov={row['coverage']*100:5.1f}%  MAE={row['mae_deg']}°  "
            f"Max={row['max_err_deg']}°  Bias={row['bias_deg']}°  BaseMAE={row['base_mae_px']}px"
        )
    print(
        f"Drop-3D contact_angle (noisy contour 0.25px): ok={geometry['ok']}/{geometry['total']} "
        f"cov={geometry['coverage']*100:.1f}%  MAE={geometry['mae_deg']}°  Max={geometry['max_err_deg']}°"
    )
    print(
        f"OOD refusal (precision.measure): rejected={ood['rejected']}/{ood['total']} "
        f"({ood['rejection_rate']*100:.1f}%)  false_accepts={ood['false_accepts']}"
    )
    for mode, slot in ood["by_mode"].items():
        print(f"  {mode:24s} rejected={slot['rejected']}/{slot['total']}  accepted={slot['accepted']}")
    print(
        f"Pendant Y-L: pass={pendant['valid_ok']}/{pendant['valid_total']} "
        f"({pendant['valid_pass_rate']*100:.1f}%)  gamma_MAPE={pendant['gamma_mape_pct']}%  "
        f"low_Bo_reject={pendant['low_bo_rejected']}/{pendant['low_bo_total']} "
        f"({pendant['low_bo_reject_rate']*100:.1f}%)"
    )

    if args.json:
        out_p = Path(args.json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved JSON report to {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
