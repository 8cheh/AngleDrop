"""Strict frozen Zero-Shot evaluation on oneattension-raw-01.

ZERO real images are ever used for training, BN updates, or threshold tuning.
Logs SHA-256 of the frozen ONNX weights and this script, then compares:
    1. Historical CNN reference (+33.684 deg on the 5 test Tier-A groups)
    2. geom_theta_cap from frames.csv (matched frames)
    3. Pure precision.measure()
    4. Stage 2 hybrid measure_with_locator() (ONNX + original-res refinement + hard fallback)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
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
import precision as pr  # noqa: E402

HISTORICAL_CNN_TEST5_MAE = 33.684
HISTORICAL_CNN_TEST5_BIAS = 33.684


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_float(val: str | None) -> float | None:
    if val is None or val.strip() == "":
        return None
    try:
        x = float(val)
    except ValueError:
        return None
    return x if math.isfinite(x) else None


def _group_metrics(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    by_g: dict[str, list[float]] = defaultdict(list)
    total_frames = 0
    ok_frames = 0
    groups_total = set()
    for r in rows:
        gid = r["group_id"]
        groups_total.add(gid)
        total_frames += 1
        pred = r.get(key)
        lbl = r.get("label_ca_mean")
        if pred is not None and lbl is not None:
            ok_frames += 1
            by_g[gid].append(float(pred) - float(lbl))
    if not by_g:
        return {
            "groups_ok": 0,
            "groups_total": len(groups_total),
            "frames_ok": 0,
            "frames_total": total_frames,
            "group_mae_deg": None,
            "group_bias_deg": None,
            "ci95_mae": None,
            "per_group": {},
        }
    g_errs = np.asarray([float(np.mean(v)) for v in by_g.values()], dtype=np.float64)
    rng = np.random.default_rng(2026)
    boot = []
    for _ in range(2000):
        idx = rng.integers(0, len(g_errs), size=len(g_errs))
        boot.append(float(np.mean(np.abs(g_errs[idx]))))
    ci95 = [round(float(np.percentile(boot, 2.5)), 3), round(float(np.percentile(boot, 97.5)), 3)]
    return {
        "groups_ok": len(by_g),
        "groups_total": len(groups_total),
        "frames_ok": ok_frames,
        "frames_total": total_frames,
        "group_mae_deg": round(float(np.mean(np.abs(g_errs))), 4),
        "group_bias_deg": round(float(np.mean(g_errs)), 4),
        "ci95_mae": ci95,
        "per_group": {
            gid: {"n_frames": len(v), "mean_err_deg": round(float(np.mean(v)), 4)}
            for gid, v in sorted(by_g.items())
        },
    }


def _paired_common_mae(rows: list[dict[str, Any]], key_a: str, key_b: str) -> dict[str, Any]:
    common = [r for r in rows if r.get(key_a) is not None and r.get(key_b) is not None and r.get("label_ca_mean") is not None]
    ma = _group_metrics(common, key_a)
    mb = _group_metrics(common, key_b)
    return {
        "n_common_frames": len(common),
        "n_common_groups": ma["groups_ok"],
        f"{key_a}_group_mae": ma["group_mae_deg"],
        f"{key_b}_group_mae": mb["group_mae_deg"],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=str, required=True)
    parser.add_argument("--onnx", type=str, required=True)
    parser.add_argument("--valid-thresh", type=float, default=0.90)
    parser.add_argument("--out-json", type=str, default=str(ROOT / "_dev" / "stage2_runs" / "zero_shot_report.json"))
    args = parser.parse_args()

    cv2.setNumThreads(1)
    ds_root = Path(args.dataset_root)
    csv_path = ds_root / "pretrain" / "frames.csv"
    onnx_path = Path(args.onnx)
    locator = loc.DropLocator(onnx_path)

    print(f"ZERO-SHOT FREEZE | onnx_sha256={_sha256(onnx_path)}", flush=True)
    print(f"ZERO-SHOT FREEZE | eval_sha256={_sha256(Path(__file__))}", flush=True)
    print(f"ZERO-SHOT FREEZE | valid_thresh={args.valid_thresh}", flush=True)

    rows: list[dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for rec in reader:
            img_path = ds_root / rec["image"]
            raw = np.fromfile(str(img_path), dtype=np.uint8)
            frame = cv2.imdecode(raw, cv2.IMREAD_GRAYSCALE) if raw.size else None
            if frame is None:
                raise FileNotFoundError(f"Cannot read image {img_path}")

            lbl = _parse_float(rec.get("label_ca_mean"))
            geom_cap = _parse_float(rec.get("geom_theta_cap"))

            # Path 3: pure precision.measure()
            pure_ang = None
            try:
                rp = pr.measure(frame)
                pure_ang = float(rp["avg"])
            except pr.Unmeasurable:
                pass

            # Path 4: Stage 2 hybrid measure_with_locator()
            hyb_ang = None
            used_mode = "unmeasurable"
            valid_prob = None
            fb_reason = None
            try:
                rh = loc.measure_with_locator(frame, locator=locator, valid_thresh=args.valid_thresh)
                hyb_ang = float(rh["avg"])
                used_mode = str(rh.get("locator", "onnx"))
                valid_prob = rh.get("valid_prob")
                fb_reason = rh.get("fallback_reason")
            except pr.Unmeasurable as exc:
                fb_reason = str(exc)

            # Independent neural-only acceptance check (diagnostic)
            neural_only_ok = False
            try:
                pred = locator.predict(frame)
                valid_prob = float(pred.valid_prob)
                loc.validate_priors(pred, valid_thresh=args.valid_thresh)
                neural_only_ok = True
            except (loc.LocatorRejected, loc.LocatorUnavailable):
                pass

            rows.append({
                "frame_id": rec["frame_id"],
                "group_id": rec["group_id"],
                "partition": rec["partition"],
                "tier": rec["tier"],
                "label_ca_mean": lbl,
                "geom_cap": geom_cap,
                "pure": pure_ang,
                "hybrid": hyb_ang,
                "used_mode": used_mode,
                "neural_only_ok": neural_only_ok,
                "valid_prob": valid_prob,
                "fallback_reason": fb_reason,
            })

    total_frames = len(rows)
    all_groups = {r["group_id"] for r in rows}
    onnx_used_frames = sum(1 for r in rows if r["used_mode"] == "onnx")
    fallback_frames = sum(1 for r in rows if r["used_mode"] == "physics_fallback")
    refused_frames = sum(1 for r in rows if r["used_mode"] == "unmeasurable")
    neural_ok_frames = sum(1 for r in rows if r["neural_only_ok"])
    rescued_frames = sum(1 for r in rows if r["pure"] is None and r["hybrid"] is not None)
    rescued_groups = sorted({r["group_id"] for r in rows if r["pure"] is None and r["hybrid"] is not None})

    labeled = [r for r in rows if r["label_ca_mean"] is not None]
    tier_a = [r for r in rows if r["tier"] == "A" and r["label_ca_mean"] is not None]
    test_all = [r for r in rows if r["partition"] == "test" and r["label_ca_mean"] is not None]
    test_5 = [r for r in rows if r["partition"] == "test" and r["tier"] == "A" and r["label_ca_mean"] is not None]

    report = {
        "onnx_sha256": _sha256(onnx_path),
        "eval_sha256": _sha256(Path(__file__)),
        "valid_thresh": args.valid_thresh,
        "historical_cnn_test5_ref": {
            "group_mae_deg": HISTORICAL_CNN_TEST5_MAE,
            "group_bias_deg": HISTORICAL_CNN_TEST5_BIAS,
        },
        "all_150_groups_663_frames": {
            "groups": len(all_groups),
            "frames": total_frames,
            "onnx_used_frames": onnx_used_frames,
            "onnx_used_rate": round(onnx_used_frames / max(1, total_frames), 4),
            "fallback_frames": fallback_frames,
            "fallback_rate": round(fallback_frames / max(1, total_frames), 4),
            "final_refused_frames": refused_frames,
            "final_refused_rate": round(refused_frames / max(1, total_frames), 4),
            "neural_only_ok_frames": neural_ok_frames,
            "neural_only_ok_rate": round(neural_ok_frames / max(1, total_frames), 4),
            "pure_ok_frames": sum(1 for r in rows if r["pure"] is not None),
            "hybrid_ok_frames": sum(1 for r in rows if r["hybrid"] is not None),
            "rescued_frames": rescued_frames,
            "rescued_groups": rescued_groups,
        },
        "labeled_89_groups": {
            "geom_cap": _group_metrics(labeled, "geom_cap"),
            "pure": _group_metrics(labeled, "pure"),
            "hybrid": _group_metrics(labeled, "hybrid"),
            "paired_pure_vs_hybrid": _paired_common_mae(labeled, "pure", "hybrid"),
        },
        "tier_a_28_groups": {
            "geom_cap": _group_metrics(tier_a, "geom_cap"),
            "pure": _group_metrics(tier_a, "pure"),
            "hybrid": _group_metrics(tier_a, "hybrid"),
            "paired_pure_vs_hybrid": _paired_common_mae(tier_a, "pure", "hybrid"),
        },
        "test_all_8_groups": {
            "geom_cap": _group_metrics(test_all, "geom_cap"),
            "pure": _group_metrics(test_all, "pure"),
            "hybrid": _group_metrics(test_all, "hybrid"),
        },
        "test_hist_5_groups": {
            "geom_cap": _group_metrics(test_5, "geom_cap"),
            "pure": _group_metrics(test_5, "pure"),
            "hybrid": _group_metrics(test_5, "hybrid"),
            "paired_geom_vs_hybrid": _paired_common_mae(test_5, "geom_cap", "hybrid"),
        },
    }

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # Compact console summary (drop per_group clutter except test_hist_5_groups)
    print("\n=== ALL 150 GROUPS / 663 FRAMES ===", flush=True)
    print(json.dumps(report["all_150_groups_663_frames"], indent=2), flush=True)
    for sec in ("labeled_89_groups", "tier_a_28_groups", "test_all_8_groups", "test_hist_5_groups"):
        print(f"\n=== {sec.upper()} ===", flush=True)
        for k, v in report[sec].items():
            if isinstance(v, dict) and "per_group" in v and sec != "test_hist_5_groups":
                v_short = {kk: vv for kk, vv in v.items() if kk != "per_group"}
                print(f"  {k}: {v_short}", flush=True)
            else:
                print(f"  {k}: {json.dumps(v, ensure_ascii=False)}", flush=True)
    print(f"\nSaved full report to {args.out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
