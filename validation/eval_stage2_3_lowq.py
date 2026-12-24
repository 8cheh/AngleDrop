"""Stage 2.3 4-benchmark stratified low-quality acceptance & safety evaluator.

Benchmarks:
    1. Regular synthetic regression (clean/mild, n=--n-reg)
    2. Stratified low-quality stress (valid degraded frames, n=--n-stress)
    3. Dedicated OOD stress (all 8 simulator OOD modes, n=--n-ood)
    4. Real historical diagnostic replay on oneattension-raw-01
       (explicitly labeled ``historical_diagnostic_replay``, NOT blind test!)

Usage (from repo root):
    python validation/eval_stage2_3_lowq.py \
        --onnx _dev/stage2_2_runs/drop_locator_fpn1m_v22.onnx \
        --n-reg 200 --n-stress 200 --n-ood 500 --seed-offset 10000000 \
        --real-split validation --out-json _dev/stage2_3_runs/eval_phase1_dev.json
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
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

from drop3d import locator as loc  # noqa: E402
from drop3d import simulator as sim  # noqa: E402
from ml.dataset import _sample_wide_spec  # noqa: E402
import precision as pr  # noqa: E402

_WORKER_LOC: loc.DropLocator | None = None
_WORKER_THRESH: float = 0.90
_WORKER_POLICY: str = "low_quality"

_RETRACTED_10_IDS = {
    "g20260519-ca53c538_f0200", "g20260519-ca53c538_f0398", "g20260519-ca53c538_f0400",
    "g20260519-3bd32797_f0200", "g20260519-3bd32797_f0208", "g20260519-3bd32797_f0400",
    "g20260519-507464b0_f0200", "g20260519-507464b0_f0203", "g20260519-507464b0_f0363",
    "g20260519-507464b0_f0400",
}
_BAD_DEV_GROUPS = {
    "g20260519-a2a31117", "g20260519-efd6e1f7", "g20260519-ed03e7c8",
    "g20260519-2e4ed4fa", "g20260519-7106a5d3", "g20260519-fc3d564e",
    "g20260519-0847183a", "g20260519-9c9836e2",
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _init_worker(onnx_path: str, valid_thresh: float, policy: str) -> None:
    global _WORKER_LOC, _WORKER_THRESH, _WORKER_POLICY
    cv2.setNumThreads(1)
    _WORKER_LOC = loc.DropLocator(onnx_path)
    _WORKER_THRESH = float(valid_thresh)
    _WORKER_POLICY = str(policy)


def _eval_sample_common(img: np.ndarray, true_avg: float | None, is_valid: bool) -> dict[str, Any]:
    assert _WORKER_LOC is not None
    p0_ok = False
    p0_ang = None
    try:
        p0_ang = float(pr.measure(img)["avg"])
        p0_ok = True
    except pr.Unmeasurable:
        pass

    diag = loc.diagnose_frame(img, _WORKER_LOC, valid_thresh=_WORKER_THRESH, rescue_policy=_WORKER_POLICY)
    n_ok = bool(diag["ok"])
    n_ang = float(diag["angle_avg"]) if n_ok and diag["angle_avg"] is not None else None

    resc_ok = p0_ok or n_ok
    resc_ang = p0_ang if p0_ok else n_ang
    was_rescued = (not p0_ok) and n_ok

    out: dict[str, Any] = {
        "is_valid": is_valid,
        "p0_ok": p0_ok,
        "p0_err": (p0_ang - true_avg) if (p0_ok and true_avg is not None and p0_ang is not None) else None,
        "n_ok": n_ok,
        "n_err": (n_ang - true_avg) if (n_ok and true_avg is not None and n_ang is not None) else None,
        "resc_ok": resc_ok,
        "resc_err": (resc_ang - true_avg) if (resc_ok and true_avg is not None and resc_ang is not None) else None,
        "was_rescued": was_rescued,
        "stage": diag["stage"],
        "base_case": diag.get("base_case"),
        "quality_tier": diag.get("quality_tier"),
        "u_theta_deg": diag.get("u_theta_deg"),
        "retracted_exempt": bool(diag.get("retracted_residue_exempt", False)),
        "reason_key": str(diag.get("detail") or "").split("(")[0].strip()[:48],
    }
    return out


def _reg_task(args: tuple[int, str]) -> dict[str, Any]:
    seed, preset = args
    spec = sim.sample_spec(preset, seed=seed)
    sample = sim.simulate_sessile(spec)
    true_avg = 0.5 * (float(sample.truth["theta_left_deg"]) + float(sample.truth["theta_right_deg"]))
    res = _eval_sample_common(sample.image, true_avg, bool(sample.truth["measurable"]))
    res["preset"] = preset
    res["seed"] = seed
    return res


def _harsh_task(seed: int) -> dict[str, Any]:
    spec = sim.sample_spec("harsh", seed=seed)
    sample = sim.simulate_sessile(spec)
    if not sample.truth.get("measurable", False):
        return {"skipped": True, "seed": seed}
    true_avg = 0.5 * (float(sample.truth["theta_left_deg"]) + float(sample.truth["theta_right_deg"]))
    res = _eval_sample_common(sample.image, true_avg, True)
    res["skipped"] = False
    res["seed"] = seed
    res["theta_true"] = round(true_avg, 2)
    if spec.bg_level is not None and spec.drop_level is not None:
        contrast = abs(float(spec.bg_level) - float(spec.drop_level))
    else:
        bg_px = sample.image[sample.mask == 0]
        dr_px = sample.image[sample.mask == 1]
        contrast = abs(float(np.median(bg_px)) - float(np.median(dr_px))) if bg_px.size and dr_px.size else 200.0
    tags = ["ALL"]
    if true_avg < 40.0:
        tags.append("theta<40")
    elif true_avg <= 135.0:
        tags.append("theta_40_135")
    else:
        tags.append("theta>135")
    if abs(float(spec.horizon_offset_px)) > 2.0:
        tags.append("hoff>2")
    if spec.psf_sigma >= 1.8 or spec.motion_blur_len >= 5:
        tags.append("high_blur")
    if contrast < 75.0:
        tags.append("low_contrast")
    res["tags"] = tags
    return res


def _build_stress_spec(seed: int, slot: int) -> sim.SessileSpec:
    """Generate diverse valid degraded specs covering key cross-degradation buckets."""
    spec, _hc, _hb = _sample_wide_spec(seed, stress=True, force_valid=True)
    rng = np.random.default_rng(seed + 777)
    mod = slot % 10
    if mod == 0:
        spec.theta_deg = float(rng.uniform(13.0, 24.5))
        spec.radius_px = float(max(115.0, spec.radius_px * 1.4))
        spec.psf_sigma = float(rng.uniform(0.8, 2.2))
    elif mod == 1:
        spec.theta_deg = float(rng.uniform(25.0, 39.5))
        spec.psf_sigma = float(rng.uniform(1.0, 2.6))
    elif mod == 2:
        spec.theta_deg = float(rng.uniform(135.0, 155.0))
        spec.reflection_strength = float(rng.uniform(0.05, 0.25))
        spec.sub_blur_sigma = float(rng.uniform(1.5, 4.5))
    elif mod == 3:
        spec.theta_deg = float(rng.uniform(155.0, 167.0))
        spec.reflection_strength = float(rng.uniform(0.05, 0.35))
        spec.sub_blur_sigma = float(rng.uniform(1.5, 5.0))
    elif mod == 4:
        spec.horizon_offset_px = float(rng.uniform(2.5, 8.0))
        if spec.polarity == "dark":
            spec.drop_level = float(spec.bg_level - rng.uniform(55.0, 82.0))
        else:
            spec.drop_level = float(spec.bg_level + rng.uniform(55.0, 82.0))
    elif mod == 5:
        spec.psf_sigma = float(rng.uniform(1.8, 3.2))
        spec.noise_sigma = float(rng.uniform(6.0, 10.5))
    elif mod == 6:
        spec.horizon_offset_px = float(rng.uniform(5.2, 12.0))
        spec.reflection_strength = float(rng.uniform(0.35, 0.85))
    # Ensure drop stays cleanly inside frame for targeted angle overrides
    if mod in (0, 1, 2, 3):
        spec.tilt_k = float(np.clip(spec.tilt_k, -0.14, 0.14))
        spec.cx = 0.5 * 320.0 + float(rng.uniform(-18.0, 18.0))
        spec.base_y = float(rng.uniform(0.68 * 240.0, 0.86 * 240.0))
    return spec


def _stress_task(args: tuple[int, int]) -> dict[str, Any]:
    base_seed, slot = args
    sample = None
    spec = None
    for attempt in range(8):
        s_try = _build_stress_spec(base_seed + attempt * 9973, slot)
        cand = sim.simulate_sessile(s_try)
        if cand.truth.get("measurable", False):
            sample = cand
            spec = s_try
            break
    if sample is None or spec is None:
        return {"skipped": True}

    true_avg = 0.5 * (float(sample.truth["theta_left_deg"]) + float(sample.truth["theta_right_deg"]))
    res = _eval_sample_common(sample.image, true_avg, True)
    res["skipped"] = False
    res["seed"] = base_seed
    res["theta_true"] = round(true_avg, 2)
    if spec.bg_level is not None and spec.drop_level is not None:
        contrast = abs(float(spec.bg_level) - float(spec.drop_level))
    else:
        bg_px = sample.image[sample.mask == 0]
        dr_px = sample.image[sample.mask == 1]
        contrast = abs(float(np.median(bg_px)) - float(np.median(dr_px))) if bg_px.size and dr_px.size else 200.0
    tags = ["ALL"]
    if true_avg < 25.0:
        tags.append("theta<25")
    elif true_avg < 40.0:
        tags.append("theta_25_40")
    elif true_avg <= 135.0:
        tags.append("theta_40_135")
    elif true_avg <= 155.0:
        tags.append("theta_135_155")
    else:
        tags.append("theta>155")
    if spec.psf_sigma >= 1.5 or spec.motion_blur_len >= 4:
        tags.append("blur_motion")
    if spec.noise_sigma >= 6.0:
        tags.append("noise>=6")
    if contrast < 85.0:
        tags.append("low_contrast")
    if spec.horizon_offset_px < 0.2:
        tags.append("hoff=0")
    elif spec.horizon_offset_px < 2.0:
        tags.append("hoff_0_2")
    elif spec.horizon_offset_px <= 5.0:
        tags.append("hoff_2_5")
    else:
        tags.append("hoff>5")
    if true_avg >= 135.0 and spec.reflection_strength < 0.30:
        tags.append("high_theta_x_weak_refl")
    if true_avg < 40.0 and (spec.psf_sigma >= 1.2 or spec.motion_blur_len >= 4):
        tags.append("shallow_x_blur")
    if spec.horizon_offset_px >= 2.0 and contrast < 90.0:
        tags.append("offset_x_low_contrast")
    if spec.sub_blur_sigma >= 2.5:
        tags.append("sub_blur>=2.5")
    res["tags"] = tags
    return res


def _ood_task(args: tuple[int, str]) -> dict[str, Any]:
    base_seed, mode = args
    sample = None
    for attempt in range(8):
        spec, _hc, _hb = _sample_wide_spec(base_seed + attempt * 7919, stress=True, force_ood_mode=mode)
        cand = sim.simulate_sessile(spec)
        if not cand.truth.get("measurable", False):
            sample = cand
            break
    if sample is None:
        return {"skipped": True, "mode": mode}
    res = _eval_sample_common(sample.image, None, False)
    res["skipped"] = False
    res["mode"] = mode
    res["seed"] = base_seed
    return res


def _summarize_stress(items: list[dict[str, Any]]) -> dict[str, Any]:
    valid = [x for x in items if not x.get("skipped")]
    n_v = len(valid)
    p0_ok = sum(1 for x in valid if x["p0_ok"])
    resc_ok = sum(1 for x in valid if x["resc_ok"])
    n_ok_all = sum(1 for x in valid if x["n_ok"])
    phys_fail = [x for x in valid if not x["p0_ok"]]
    rescued = [x for x in valid if x["was_rescued"]]

    p0_safe5 = sum(1 for x in valid if x["p0_ok"] and x["p0_err"] is not None and abs(x["p0_err"]) <= 5.0)
    resc_safe5 = sum(1 for x in valid if x["resc_ok"] and x["resc_err"] is not None and abs(x["resc_err"]) <= 5.0)
    resc_abs = np.asarray([abs(x["resc_err"]) for x in rescued if x["resc_err"] is not None], dtype=np.float64)
    p0_errs = [abs(x["p0_err"]) for x in valid if x["p0_ok"] and x["p0_err"] is not None]
    resc_all_errs = [abs(x["resc_err"]) for x in valid if x["resc_ok"] and x["resc_err"] is not None]

    buckets: dict[str, dict[str, Any]] = {}
    all_tags = sorted({t for x in valid for t in x["tags"]})
    for tag in all_tags:
        sub = [x for x in valid if tag in x["tags"]]
        nb = len(sub)
        pb = sum(1 for x in sub if x["p0_ok"])
        rb = sum(1 for x in sub if x["resc_ok"])
        sb = sum(1 for x in sub if x["resc_ok"] and x["resc_err"] is not None and abs(x["resc_err"]) <= 5.0)
        buckets[tag] = {
            "n": nb,
            "p0_ok": pb,
            "rescue_ok": rb,
            "p0_pct": round(100.0 * pb / max(1, nb), 1),
            "rescue_pct": round(100.0 * rb / max(1, nb), 1),
            "safe5_pct": round(100.0 * sb / max(1, nb), 1),
            "neural_pass": sum(1 for x in sub if x["n_ok"]),
        }

    funnel = Counter(x["stage"] for x in valid)
    sub_reasons = Counter((x["stage"], x["reason_key"]) for x in valid if not x["n_ok"])
    tiers = Counter(x["quality_tier"] for x in rescued)
    base_cases = Counter(x["base_case"] for x in rescued if x["base_case"])
    worst = sorted(
        [x for x in rescued if x["resc_err"] is not None],
        key=lambda r: abs(r["resc_err"]),
        reverse=True,
    )[:12]

    return {
        "n_valid": n_v,
        "p0_ok": p0_ok,
        "neural_pass_all": n_ok_all,
        "rescue_ok": resc_ok,
        "n_rescued": len(rescued),
        "C_total_p0": round(p0_ok / max(1, n_v), 4),
        "C_total_rescue": round(resc_ok / max(1, n_v), 4),
        "C_rescue_of_phys_fail": round(len(rescued) / max(1, len(phys_fail)), 4),
        "C_safe5_p0": round(p0_safe5 / max(1, n_v), 4),
        "C_safe5_rescue": round(resc_safe5 / max(1, n_v), 4),
        "p0_mae_deg": round(float(np.mean(p0_errs)), 4) if p0_errs else None,
        "rescue_all_mae_deg": round(float(np.mean(resc_all_errs)), 4) if resc_all_errs else None,
        "rescued_mae_deg": round(float(np.mean(resc_abs)), 4) if resc_abs.size else None,
        "rescued_p95_deg": round(float(np.percentile(resc_abs, 95)), 4) if resc_abs.size else None,
        "rescued_p99_deg": round(float(np.percentile(resc_abs, 99)), 4) if resc_abs.size else None,
        "rescued_max_deg": round(float(np.max(resc_abs)), 4) if resc_abs.size else None,
        "rescued_gt10_count": int(np.sum(resc_abs > 10.0)) if resc_abs.size else 0,
        "rescued_tiers": dict(tiers),
        "rescued_base_cases": dict(base_cases),
        "funnel_all_valid": dict(funnel),
        "top_reject_reasons": [{"stage": s, "reason": r, "count": c} for (s, r), c in sub_reasons.most_common(15)],
        "buckets": buckets,
        "worst_rescued": [
            {
                "seed": x["seed"], "theta": x["theta_true"], "err": round(x["resc_err"], 3),
                "base_case": x["base_case"], "tier": x["quality_tier"], "u": x["u_theta_deg"],
                "tags": [t for t in x["tags"] if t != "ALL"],
            }
            for x in worst
        ],
    }


def _run_real_replay(ds_root: Path, onnx_path: Path, valid_thresh: float, policy: str, split: str) -> dict[str, Any]:
    cv2.setNumThreads(1)
    mdl = loc.DropLocator(onnx_path)
    rows = []
    with (ds_root / "pretrain" / "frames.csv").open("r", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if split == "validation" and r["partition"] != "validation":
                continue
            img_path = ds_root / r["image"]
            raw = np.fromfile(str(img_path), dtype=np.uint8)
            frame = cv2.imdecode(raw, cv2.IMREAD_GRAYSCALE)
            lbl_s = (r.get("label_ca_mean") or "").strip()
            lbl = float(lbl_s) if lbl_s else None

            p0_ang = None
            try:
                p0_ang = float(pr.measure(frame)["avg"])
            except pr.Unmeasurable:
                pass
            diag = loc.diagnose_frame(frame, mdl, valid_thresh=valid_thresh, rescue_policy=policy)
            n_ok = bool(diag["ok"])
            n_ang = float(diag["angle_avg"]) if n_ok and diag["angle_avg"] is not None else None
            resc_ang = p0_ang if p0_ang is not None else n_ang
            rows.append({
                "frame_id": r["frame_id"], "group_id": r["group_id"],
                "partition": r["partition"], "tier": r["tier"], "label": lbl,
                "p0": p0_ang, "n_ok": n_ok, "n_ang": n_ang, "resc": resc_ang,
                "stage": diag["stage"], "base_case": diag.get("base_case"),
                "quality_tier": diag.get("quality_tier"), "u_theta": diag.get("u_theta_deg"),
                "retracted_exempt": bool(diag.get("retracted_residue_exempt", False)),
                "detail": str(diag.get("detail") or "")[:64],
            })

    def _group_mae(sub: list[dict[str, Any]], key: str) -> dict[str, Any]:
        by_g: dict[str, list[float]] = defaultdict(list)
        for x in sub:
            if x[key] is not None and x["label"] is not None:
                by_g[x["group_id"]].append(float(x[key]) - float(x["label"]))
        if not by_g:
            return {"groups_ok": 0, "frames_ok": 0, "group_mae_deg": None}
        g_errs = np.array([float(np.mean(v)) for v in by_g.values()], dtype=np.float64)
        return {
            "groups_ok": len(by_g),
            "frames_ok": sum(len(v) for v in by_g.values()),
            "group_mae_deg": round(float(np.mean(np.abs(g_errs))), 4),
        }

    e87 = [
        {
            "frame_id": x["frame_id"], "label": round(x["label"], 2) if x["label"] is not None else None,
            "stage": x["stage"], "base_case": x["base_case"],
            "n_ang": round(x["n_ang"], 3) if x["n_ang"] is not None else None,
            "u_theta": x["u_theta"], "tier": x["quality_tier"], "detail": x["detail"],
        }
        for x in rows if x["group_id"] == "g20260519-e87c33be"
    ]
    ret10 = [
        {
            "frame_id": x["frame_id"], "p0_ok": x["p0"] is not None, "n_ok": x["n_ok"],
            "exempt": x["retracted_exempt"], "stage": x["stage"], "tier": x["quality_tier"],
            "detail": x["detail"],
        }
        for x in rows if x["frame_id"] in _RETRACTED_10_IDS
    ]
    bad_dev = [x for x in rows if x["group_id"] in _BAD_DEV_GROUPS]
    bad_dev_accepted = [x["frame_id"] for x in bad_dev if x["n_ok"]]

    rescued_all = [x for x in rows if x["p0"] is None and x["resc"] is not None]
    rescued_lbl = [x for x in rescued_all if x["label"] is not None]
    resc_errs = [abs(float(x["resc"]) - float(x["label"])) for x in rescued_lbl]
    lowq = [x for x in rows if x["tier"] != "A"]

    hist5 = [x for x in rows if x["partition"] == "test" and x["tier"] == "A" and x["label"] is not None]
    hist5_diff = max((abs(float(x["resc"]) - float(x["p0"])) for x in hist5 if x["p0"] is not None and x["resc"] is not None), default=0.0)

    return {
        "label": "historical_diagnostic_replay",
        "note": "oneattension-raw-01 was already audited in Stage 2.2; this replay is diagnostic only, NOT a blind test.",
        "split": split,
        "frames_total": len(rows),
        "p0_ok": sum(1 for x in rows if x["p0"] is not None),
        "rescue_ok": sum(1 for x in rows if x["resc"] is not None),
        "lowq_tier_bc_total": len(lowq),
        "lowq_tier_bc_p0_ok": sum(1 for x in lowq if x["p0"] is not None),
        "lowq_tier_bc_rescue_ok": sum(1 for x in lowq if x["resc"] is not None),
        "rescued_all_frames": len(rescued_all),
        "rescued_labeled_frames": len(rescued_lbl),
        "rescued_labeled_mae_deg": round(float(np.mean(resc_errs)), 4) if resc_errs else None,
        "rescued_labeled_max_deg": round(float(np.max(resc_errs)), 4) if resc_errs else None,
        "rescued_detail": [
            {
                "frame_id": x["frame_id"], "partition": x["partition"],
                "label": round(x["label"], 2) if x["label"] is not None else None,
                "resc": round(x["resc"], 3), "err": round(x["resc"] - x["label"], 3) if x["label"] is not None else None,
                "base_case": x["base_case"], "u_theta": x["u_theta"], "tier": x["quality_tier"],
            }
            for x in rescued_all[:30]
        ],
        "p0_labeled": _group_mae(rows, "p0"),
        "rescue_labeled": _group_mae(rows, "resc"),
        "hist_5_common_max_abs_diff_deg": round(hist5_diff, 6) if hist5 else None,
        "hist_5_rescue": _group_mae(hist5, "resc") if hist5 else None,
        "e87c33be_frames": e87,
        "retracted_10_total": len(ret10),
        "retracted_10_neural_pass": sum(1 for x in ret10 if x["n_ok"]),
        "retracted_10_exempt_count": sum(1 for x in ret10 if x["exempt"]),
        "retracted_10_detail": ret10,
        "bad_dev_total": len(bad_dev),
        "bad_dev_neural_accepted": bad_dev_accepted,
        "funnel_all": dict(Counter(x["stage"] for x in rows)),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx", type=str, required=True)
    parser.add_argument("--n-reg", type=int, default=200)
    parser.add_argument("--n-harsh", type=int, default=200)
    parser.add_argument("--n-stress", type=int, default=200)
    parser.add_argument("--n-ood", type=int, default=500)
    parser.add_argument("--seed-offset", type=int, default=0)
    parser.add_argument("--valid-thresh", type=float, default=0.90)
    parser.add_argument("--policy", type=str, default="low_quality")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--real-dataset", type=str, default=r"E:\超级大创赛\workspace\experiments\data\oneattension-raw-01")
    parser.add_argument("--real-split", type=str, default="validation", choices=["validation", "all", "none"])
    parser.add_argument("--out-json", type=str, required=True)
    args = parser.parse_args()

    t0 = time.perf_counter()
    onnx_p = Path(args.onnx)
    so = int(args.seed_offset)

    reg_tasks = [(31_000_000 + so + i * 37, "clean" if i % 2 == 0 else "realistic") for i in range(args.n_reg)]
    harsh_tasks = [34_000_000 + so + i * 107 for i in range(args.n_harsh)]
    stress_tasks = [(32_000_000 + so + i * 131, i) for i in range(args.n_stress)]
    ood_modes = list(sim.OOD_MODES)
    ood_tasks = [(33_000_000 + so + i * 193, ood_modes[i % len(ood_modes)]) for i in range(args.n_ood)]

    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=(str(onnx_p), args.valid_thresh, args.policy)) as ex:
        reg_res = list(ex.map(_reg_task, reg_tasks, chunksize=16))
        harsh_res = list(ex.map(_harsh_task, harsh_tasks, chunksize=16)) if args.n_harsh > 0 else []
        stress_res = list(ex.map(_stress_task, stress_tasks, chunksize=16))
        ood_res = list(ex.map(_ood_task, ood_tasks, chunksize=24))

    # Summarize regular regression
    reg_p0_ok = sum(1 for x in reg_res if x["p0_ok"])
    reg_resc_ok = sum(1 for x in reg_res if x["resc_ok"])
    reg_common = [x for x in reg_res if x["p0_ok"] and x["p0_err"] is not None and x["resc_err"] is not None]
    reg_summary = {
        "n_valid": len(reg_res),
        "p0_ok": reg_p0_ok,
        "rescue_ok": reg_resc_ok,
        "p0_cov": round(reg_p0_ok / max(1, len(reg_res)), 4),
        "rescue_cov": round(reg_resc_ok / max(1, len(reg_res)), 4),
        "common_n": len(reg_common),
        "p0_mae_deg": round(float(np.mean([abs(x["p0_err"]) for x in reg_common])), 4) if reg_common else None,
        "rescue_mae_deg": round(float(np.mean([abs(x["resc_err"]) for x in reg_common])), 4) if reg_common else None,
        "common_max_abs_diff_deg": round(max((abs(x["resc_err"] - x["p0_err"]) for x in reg_common), default=0.0), 6),
        "neural_pass": sum(1 for x in reg_res if x["n_ok"]),
        "neural_mae_deg": round(float(np.mean([abs(x["n_err"]) for x in reg_res if x["n_ok"] and x["n_err"] is not None])), 4)
        if any(x["n_ok"] and x["n_err"] is not None for x in reg_res) else None,
    }

    harsh_summary = _summarize_stress(harsh_res) if harsh_res else None
    stress_summary = _summarize_stress(stress_res)

    ood_valid = [x for x in ood_res if not x.get("skipped")]
    ood_by_mode: dict[str, dict[str, int]] = {}
    for m in ood_modes:
        sub = [x for x in ood_valid if x["mode"] == m]
        ood_by_mode[m] = {
            "n": len(sub),
            "neural_fa": sum(1 for x in sub if x["n_ok"]),
            "p0_fa": sum(1 for x in sub if x["p0_ok"]),
            "rescue_fa": sum(1 for x in sub if x["resc_ok"]),
        }
    ood_summary = {
        "n_ood": len(ood_valid),
        "neural_fa": sum(1 for x in ood_valid if x["n_ok"]),
        "neural_far": round(sum(1 for x in ood_valid if x["n_ok"]) / max(1, len(ood_valid)), 5),
        "p0_fa": sum(1 for x in ood_valid if x["p0_ok"]),
        "p0_far": round(sum(1 for x in ood_valid if x["p0_ok"]) / max(1, len(ood_valid)), 5),
        "rescue_fa": sum(1 for x in ood_valid if x["resc_ok"]),
        "rescue_far": round(sum(1 for x in ood_valid if x["resc_ok"]) / max(1, len(ood_valid)), 5),
        "stage_breakdown": dict(Counter(x["stage"] for x in ood_valid)),
        "by_mode": ood_by_mode,
    }

    real_summary = None
    if args.real_split != "none":
        real_summary = _run_real_replay(Path(args.real_dataset), onnx_p, args.valid_thresh, args.policy, args.real_split)

    report = {
        "onnx_path": str(onnx_p),
        "onnx_sha256": _sha256(onnx_p),
        "locator_py_sha256": _sha256(ROOT / "drop3d" / "locator.py"),
        "valid_thresh": args.valid_thresh,
        "rescue_policy": args.policy,
        "seed_offset": so,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "benchmark1_regular": reg_summary,
        "benchmark2_harsh_realistic": harsh_summary,
        "benchmark2_lowq_stress": stress_summary,
        "benchmark3_ood_stress": ood_summary,
        "benchmark4_historical_replay": real_summary,
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"DONE in {report['elapsed_s']}s -> {out_p}", flush=True)
    print("B1 REGULAR:", json.dumps(reg_summary, ensure_ascii=False), flush=True)
    if harsh_summary is not None:
        print("B2 HARSH REALISTIC:", json.dumps({k: v for k, v in harsh_summary.items() if k not in ("buckets", "worst_rescued", "top_reject_reasons")}, ensure_ascii=False), flush=True)
    print("B2 LOWQ STRESS:", json.dumps({k: v for k, v in stress_summary.items() if k not in ("buckets", "worst_rescued", "top_reject_reasons")}, ensure_ascii=False), flush=True)
    print("B2 TOP REJECTS:", json.dumps(stress_summary["top_reject_reasons"][:8], ensure_ascii=False), flush=True)
    print("B3 OOD:", json.dumps({k: v for k, v in ood_summary.items() if k != "by_mode"}, ensure_ascii=False), flush=True)
    if real_summary:
        print("B4 REAL REPLAY:", json.dumps({k: v for k, v in real_summary.items() if k not in ("retracted_10_detail", "e87c33be_frames", "rescued_detail")}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
