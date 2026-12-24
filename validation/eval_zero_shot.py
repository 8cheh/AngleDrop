"""Stage 2.2 frozen evaluation across strictly separated splits of oneattension-raw-01.

Evaluates and reports side-by-side in ONE frozen pass:
    * ``P0``: pure ``precision.measure()``
    * ``P1``: no-network enhanced physics rescue (same refactored operators)
    * ``N1``: frozen Stage 2.0 ONNX + refactored operators (rescue & shadow hybrid)
    * ``N3``: frozen Stage 2.2 ONNX + refactored operators (rescue & shadow hybrid)

Attribution metrics:
    * ``ProductGain``  = N3 - P0
    * ``NeuralGain``   = N3 - P1
    * ``TrainingGain`` = N3 - N1

Partition disclosure:
    * ``dev_validation_19``: DISCLOSED as sim-to-real development set.
    * ``holdout_train_117``: Unseen by Stage 2.2 training and diagnosis.
    * ``blind_test_14``: Strictly blind final test partition (8 labeled groups / 31 frames).
    * ``blind_test_hist_5``: Strictly blind historical 5-group regression subset
      of ``blind_test_14`` (reported separately for common-set 0.0000 deg check
      AND full-accepted-set; NOT double-counted).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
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
from validation.enhanced_physics_p1 import measure_p1_rescue  # noqa: E402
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
    ok_frames = 0
    groups_total = set()
    for r in rows:
        gid = r["group_id"]
        groups_total.add(gid)
        pred = r.get(key)
        lbl = r.get("label_ca_mean")
        if pred is not None and lbl is not None:
            ok_frames += 1
            by_g[gid].append(float(pred) - float(lbl))
    if not by_g:
        return {
            "groups_ok": 0, "groups_total": len(groups_total),
            "frames_ok": 0, "frames_total": len(rows),
            "group_mae_deg": None, "group_bias_deg": None, "ci95_mae": None,
            "per_group": {},
        }
    g_errs = np.asarray([float(np.mean(v)) for v in by_g.values()], dtype=np.float64)
    rng = np.random.default_rng(2026)
    boot = [float(np.mean(np.abs(g_errs[rng.integers(0, len(g_errs), size=len(g_errs))]))) for _ in range(2000)]
    return {
        "groups_ok": len(by_g),
        "groups_total": len(groups_total),
        "frames_ok": ok_frames,
        "frames_total": len(rows),
        "group_mae_deg": round(float(np.mean(np.abs(g_errs))), 4),
        "group_bias_deg": round(float(np.mean(g_errs)), 4),
        "ci95_mae": [round(float(np.percentile(boot, 2.5)), 3), round(float(np.percentile(boot, 97.5)), 3)],
        "per_group": {gid: {"n_frames": len(v), "mean_err_deg": round(float(np.mean(v)), 4)} for gid, v in sorted(by_g.items())},
    }


def _paired_common(rows: list[dict[str, Any]], key_a: str, key_b: str) -> dict[str, Any]:
    common = [r for r in rows if r.get(key_a) is not None and r.get(key_b) is not None and r.get("label_ca_mean") is not None]
    ma = _group_metrics(common, key_a)
    mb = _group_metrics(common, key_b)
    max_diff = max((abs(float(r[key_a]) - float(r[key_b])) for r in common), default=0.0)
    return {
        "n_common_frames": len(common),
        "n_common_groups": ma["groups_ok"],
        f"{key_a}_group_mae": ma["group_mae_deg"],
        f"{key_b}_group_mae": mb["group_mae_deg"],
        "max_abs_diff_deg": round(max_diff, 6),
    }


def _summarize_model(rows: list[dict[str, Any]], prefix: str, include_per_group: bool = False) -> dict[str, Any]:
    labeled = [r for r in rows if r["label_ca_mean"] is not None]
    tier_b_unlbl = [r for r in rows if r["tier"] == "B" and r["label_ca_mean"] is None]
    resc_key = f"{prefix}_rescue"
    hyb_key = f"{prefix}_hybrid"
    added_all = [r for r in rows if r["p0"] is None and r.get(resc_key) is not None]
    added_lbl = [r for r in labeled if r["p0"] is None and r.get(resc_key) is not None]
    added_unlbl = [r for r in rows if r["label_ca_mean"] is None and r["p0"] is None and r.get(resc_key) is not None]
    added_errs = [abs(float(r[resc_key]) - float(r["label_ca_mean"])) for r in added_lbl]
    lost_pure = sum(1 for r in rows if r["p0"] is not None and r.get(resc_key) is None)

    def _strip(d: dict[str, Any]) -> dict[str, Any]:
        return d if include_per_group else {k: v for k, v in d.items() if k != "per_group"}

    out: dict[str, Any] = {
        "rescue_ok_frames": sum(1 for r in rows if r.get(resc_key) is not None),
        "lost_pure_frames": lost_pure,
        "rescued_all_frames": len(added_all),
        "rescued_all_groups": sorted({r["group_id"] for r in added_all}),
        "rescued_labeled_frames": len(added_lbl),
        "rescued_labeled_groups": sorted({r["group_id"] for r in added_lbl}),
        "rescued_labeled_frame_mae_deg": round(float(np.mean(added_errs)), 4) if added_errs else None,
        "rescued_labeled_max_err_deg": round(float(max(added_errs)), 4) if added_errs else None,
        "unlabeled_incremental_accepts": len(added_unlbl),
        "unlabeled_incremental_ids": [r["frame_id"] for r in added_unlbl[:30]],
        "tier_b_unlabeled_rescue_added": sum(1 for r in tier_b_unlbl if r["p0"] is None and r.get(resc_key) is not None),
        "rescue_full_accepted": _strip(_group_metrics(labeled, resc_key)),
        "paired_p0_vs_rescue_common": _paired_common(labeled, "p0", resc_key),
    }
    if hyb_key in rows[0]:
        out["hybrid_ok_frames"] = sum(1 for r in rows if r.get(hyb_key) is not None)
        out["onnx_used_hybrid"] = sum(1 for r in rows if r.get(f"{prefix}_hybrid_mode") == "onnx")
        out["hybrid_full_accepted"] = _strip(_group_metrics(labeled, hyb_key))
        out["paired_p0_vs_hybrid_common"] = _paired_common(labeled, "p0", hyb_key)
    if f"{prefix}_diag_stage" in rows[0]:
        out["diag_stages"] = dict(Counter(r[f"{prefix}_diag_stage"] for r in rows))
        out["diag_base_cases"] = dict(Counter(r[f"{prefix}_diag_base_case"] for r in rows if r.get(f"{prefix}_diag_base_case")))
    return out


def _summarize_split(rows: list[dict[str, Any]], include_per_group: bool = False) -> dict[str, Any]:
    labeled = [r for r in rows if r["label_ca_mean"] is not None]
    p1_ids = {r["frame_id"] for r in rows if r["p0"] is None and r["p1_rescue"] is not None}
    n1_ids = {r["frame_id"] for r in rows if r["p0"] is None and r["n1_rescue"] is not None}
    n3_ids = {r["frame_id"] for r in rows if r["p0"] is None and r["n3_rescue"] is not None}

    def _strip(d: dict[str, Any]) -> dict[str, Any]:
        return d if include_per_group else {k: v for k, v in d.items() if k != "per_group"}

    return {
        "groups_total": len({r["group_id"] for r in rows}),
        "frames_total": len(rows),
        "p0_ok_frames": sum(1 for r in rows if r["p0"] is not None),
        "geom_cap": _strip(_group_metrics(labeled, "geom_cap")),
        "P0_pure": _strip(_group_metrics(labeled, "p0")),
        "P1_enh_physics": _summarize_model(rows, "p1", include_per_group=include_per_group),
        "N1_v20": _summarize_model(rows, "n1", include_per_group=include_per_group),
        "N3_v22": _summarize_model(rows, "n3", include_per_group=include_per_group),
        "attribution": {
            "ProductGain_N3_minus_P0_frames": len(n3_ids),
            "P1_rescued_frames": len(p1_ids),
            "NeuralGain_N3_not_in_P1_frames": len(n3_ids - p1_ids),
            "NeuralGain_frame_ids": sorted(n3_ids - p1_ids)[:30],
            "TrainingGain_N3_not_in_N1_frames": len(n3_ids - n1_ids),
            "TrainingGain_lost_vs_N1_frames": len(n1_ids - n3_ids),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=str, required=True)
    parser.add_argument("--n1-onnx", type=str, default=str(ROOT / "_dev/stage2_runs/drop_locator_fpn1m.onnx"))
    parser.add_argument("--onnx", type=str, required=True, help="Stage 2.2 (N3) ONNX path")
    parser.add_argument("--valid-thresh", type=float, default=0.90)
    parser.add_argument("--out-json", type=str, default=str(ROOT / "_dev/stage2_2_runs/eval_v22_report.json"))
    args = parser.parse_args()

    cv2.setNumThreads(1)
    ds_root = Path(args.dataset_root)
    n1_path = Path(args.n1_onnx)
    n3_path = Path(args.onnx)
    loc_n1 = loc.DropLocator(n1_path)
    loc_n3 = loc.DropLocator(n3_path)

    hashes = {
        "n1_v20_onnx_sha256": _sha256(n1_path),
        "n3_v22_onnx_sha256": _sha256(n3_path),
        "locator_py_sha256": _sha256(ROOT / "drop3d" / "locator.py"),
        "p1_py_sha256": _sha256(ROOT / "validation" / "enhanced_physics_p1.py"),
        "eval_py_sha256": _sha256(Path(__file__)),
    }
    print(f"FROZEN STAGE 2.2 EVAL | valid_thresh={args.valid_thresh} | {hashes}", flush=True)

    rows: list[dict[str, Any]] = []
    with (ds_root / "pretrain" / "frames.csv").open("r", encoding="utf-8") as fh:
        for rec in csv.DictReader(fh):
            img_path = ds_root / rec["image"]
            raw = np.fromfile(str(img_path), dtype=np.uint8)
            frame = cv2.imdecode(raw, cv2.IMREAD_GRAYSCALE) if raw.size else None
            if frame is None:
                raise FileNotFoundError(f"Cannot read image {img_path}")

            lbl = _parse_float(rec.get("label_ca_mean"))
            geom_cap = _parse_float(rec.get("geom_theta_cap"))

            p0_ang = None
            try:
                p0_ang = float(pr.measure(frame)["avg"])
            except pr.Unmeasurable:
                pass

            p1_resc = p0_ang
            if p1_resc is None:
                try:
                    p1_resc = float(measure_p1_rescue(frame)["avg"])
                except pr.Unmeasurable:
                    p1_resc = None

            def _eval_loc(model: loc.DropLocator):
                hyb_a, hyb_m = None, "unmeasurable"
                try:
                    rh = loc.measure_with_locator(frame, locator=model, valid_thresh=args.valid_thresh, mode="hybrid")
                    hyb_a = float(rh["avg"])
                    hyb_m = str(rh.get("locator", "onnx"))
                except pr.Unmeasurable:
                    pass
                resc_a = p0_ang
                if resc_a is None:
                    try:
                        rr = loc.measure_with_locator(frame, locator=model, valid_thresh=args.valid_thresh, mode="rescue")
                        resc_a = float(rr["avg"])
                    except pr.Unmeasurable:
                        resc_a = None
                diag = loc.diagnose_frame(frame, model, valid_thresh=args.valid_thresh)
                return hyb_a, hyb_m, resc_a, diag["stage"], diag.get("base_case")

            n1_h, n1_hm, n1_r, n1_st, n1_bc = _eval_loc(loc_n1)
            n3_h, n3_hm, n3_r, n3_st, n3_bc = _eval_loc(loc_n3)

            rows.append({
                "frame_id": rec["frame_id"],
                "group_id": rec["group_id"],
                "partition": rec["partition"],
                "tier": rec["tier"],
                "label_ca_mean": lbl,
                "geom_cap": geom_cap,
                "p0": p0_ang,
                "p1_rescue": p1_resc,
                "n1_hybrid": n1_h,
                "n1_hybrid_mode": n1_hm,
                "n1_rescue": n1_r,
                "n1_diag_stage": n1_st,
                "n1_diag_base_case": n1_bc,
                "n3_hybrid": n3_h,
                "n3_hybrid_mode": n3_hm,
                "n3_rescue": n3_r,
                "n3_diag_stage": n3_st,
                "n3_diag_base_case": n3_bc,
            })

    dev_val = [r for r in rows if r["partition"] == "validation"]
    holdout_tr = [r for r in rows if r["partition"] == "train"]
    blind_test = [r for r in rows if r["partition"] == "test"]
    blind_test_5 = [r for r in rows if r["partition"] == "test" and r["tier"] == "A" and r["label_ca_mean"] is not None]
    tier_a_all = [r for r in rows if r["tier"] == "A" and r["label_ca_mean"] is not None]

    # Extra per-frame listing of rescued labeled frames on unseen splits (for Astra audit)
    rescued_unseen_labeled = [
        {
            "frame_id": r["frame_id"],
            "group_id": r["group_id"],
            "partition": r["partition"],
            "label": round(float(r["label_ca_mean"]), 3),
            "n3_rescue": round(float(r["n3_rescue"]), 3),
            "err": round(float(r["n3_rescue"]) - float(r["label_ca_mean"]), 3),
            "in_p1": r["p1_rescue"] is not None,
            "in_n1": r["n1_rescue"] is not None,
            "base_case": r["n3_diag_base_case"],
        }
        for r in rows
        if r["partition"] != "validation" and r["label_ca_mean"] is not None and r["p0"] is None and r["n3_rescue"] is not None
    ]

    report = {
        **hashes,
        "valid_thresh": args.valid_thresh,
        "disclosure": "dev_validation_19 was disclosed as dev set; holdout_train_117 and blind_test_14 (incl. blind_test_hist_5) were strictly blind prior to this frozen evaluation.",
        "historical_cnn_test5_ref": {"group_mae_deg": HISTORICAL_CNN_TEST5_MAE, "group_bias_deg": HISTORICAL_CNN_TEST5_BIAS},
        "all_150_groups_663_frames": _summarize_split(rows),
        "dev_validation_19": _summarize_split(dev_val),
        "holdout_train_117": _summarize_split(holdout_tr),
        "blind_test_14": _summarize_split(blind_test),
        "blind_test_hist_5": _summarize_split(blind_test_5, include_per_group=True),
        "tier_a_28_groups": _summarize_split(tier_a_all),
        "unseen_rescued_labeled_detail": rescued_unseen_labeled,
    }

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    for sec in ("all_150_groups_663_frames", "dev_validation_19", "holdout_train_117", "blind_test_14", "blind_test_hist_5", "tier_a_28_groups"):
        print(f"\n=== {sec.upper()} ===", flush=True)
        print(json.dumps(report[sec], indent=2, ensure_ascii=False), flush=True)
    print(f"\nUnseen rescued labeled frames: {len(rescued_unseen_labeled)}", flush=True)
    print(f"Saved report to {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
