"""Stage 2.1 frozen evaluation across strictly separated splits of oneattension-raw-01.

Partition disclosure:
    * ``dev_validation_19``: DISCLOSED as sim-to-real development set (inspected
      during Stage 2.1 diagnosis of horizon offset, shallow-DOF blur, and OOD).
    * ``holdout_train_117``: Unseen by Stage 2.1 training and diagnosis.
    * ``blind_test_14``: Strictly blind final test partition (8 labeled groups / 31 frames).
    * ``blind_test_hist_5``: Strictly blind historical 5-group regression subset
      of ``blind_test_14`` (reported separately, NOT double-counted).

Compares ``geom_cap``, pure ``precision.measure()``, ``hybrid`` (neural-first
with independent physics fallback), and ``rescue`` (pure-physics-first, neural
operators invoked ONLY when pure physics fails).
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
    return {
        "n_common_frames": len(common),
        "n_common_groups": ma["groups_ok"],
        f"{key_a}_group_mae": ma["group_mae_deg"],
        f"{key_b}_group_mae": mb["group_mae_deg"],
    }


def _summarize_split(rows: list[dict[str, Any]], include_per_group: bool = False) -> dict[str, Any]:
    labeled = [r for r in rows if r["label_ca_mean"] is not None]
    tier_b = [r for r in rows if r["tier"] == "B"]
    tier_b_unlbl = [r for r in tier_b if r["label_ca_mean"] is None]
    added_rescued = [r for r in labeled if r["pure"] is None and r["rescue"] is not None]
    added_errs = [abs(float(r["rescue"]) - float(r["label_ca_mean"])) for r in added_rescued]

    def _strip(d: dict[str, Any]) -> dict[str, Any]:
        return d if include_per_group else {k: v for k, v in d.items() if k != "per_group"}

    stage_counts = dict(Counter(r["diag_stage"] for r in rows))
    base_cases = dict(Counter(r["diag_base_case"] for r in rows if r["diag_base_case"]))
    return {
        "groups_total": len({r["group_id"] for r in rows}),
        "frames_total": len(rows),
        "pure_ok_frames": sum(1 for r in rows if r["pure"] is not None),
        "hybrid_ok_frames": sum(1 for r in rows if r["hybrid"] is not None),
        "rescue_ok_frames": sum(1 for r in rows if r["rescue"] is not None),
        "onnx_used_hybrid": sum(1 for r in rows if r["hybrid_mode"] == "onnx"),
        "onnx_rescued_frames_all": sum(1 for r in rows if r["pure"] is None and r["rescue"] is not None),
        "onnx_rescued_groups_all": sorted({r["group_id"] for r in rows if r["pure"] is None and r["rescue"] is not None}),
        "tier_b_unlabeled_total": len(tier_b_unlbl),
        "tier_b_unlabeled_pure_ok": sum(1 for r in tier_b_unlbl if r["pure"] is not None),
        "tier_b_unlabeled_rescue_added": sum(1 for r in tier_b_unlbl if r["pure"] is None and r["rescue"] is not None),
        "added_labeled_count": len(added_rescued),
        "added_labeled_frame_mae_deg": round(float(np.mean(added_errs)), 4) if added_errs else None,
        "diag_stages": stage_counts,
        "diag_base_cases": base_cases,
        "geom_cap": _strip(_group_metrics(labeled, "geom_cap")),
        "pure": _strip(_group_metrics(labeled, "pure")),
        "hybrid": _strip(_group_metrics(labeled, "hybrid")),
        "rescue": _strip(_group_metrics(labeled, "rescue")),
        "paired_pure_vs_hybrid": _paired_common(labeled, "pure", "hybrid"),
        "paired_pure_vs_rescue": _paired_common(labeled, "pure", "rescue"),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=str, required=True)
    parser.add_argument("--onnx", type=str, required=True)
    parser.add_argument("--valid-thresh", type=float, default=0.90)
    parser.add_argument("--out-json", type=str, default=str(ROOT / "_dev" / "stage2_1_runs" / "eval_v21_report.json"))
    args = parser.parse_args()

    cv2.setNumThreads(1)
    ds_root = Path(args.dataset_root)
    onnx_path = Path(args.onnx)
    locator_py = ROOT / "drop3d" / "locator.py"
    locator = loc.DropLocator(onnx_path)

    hashes = {
        "onnx_sha256": _sha256(onnx_path),
        "locator_py_sha256": _sha256(locator_py),
        "eval_py_sha256": _sha256(Path(__file__)),
    }
    print(f"FROZEN EVAL | valid_thresh={args.valid_thresh} | {hashes}", flush=True)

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

            pure_ang = None
            try:
                pure_ang = float(pr.measure(frame)["avg"])
            except pr.Unmeasurable:
                pass

            hyb_ang, hyb_mode = None, "unmeasurable"
            try:
                rh = loc.measure_with_locator(frame, locator=locator, valid_thresh=args.valid_thresh, mode="hybrid")
                hyb_ang = float(rh["avg"])
                hyb_mode = str(rh.get("locator", "onnx"))
            except pr.Unmeasurable:
                pass

            resc_ang, resc_mode = None, "unmeasurable"
            if pure_ang is not None:
                resc_ang, resc_mode = pure_ang, "physics_primary"
            else:
                try:
                    rr = loc.measure_with_locator(frame, locator=locator, valid_thresh=args.valid_thresh, mode="rescue")
                    resc_ang = float(rr["avg"])
                    resc_mode = str(rr.get("locator", "onnx_rescue"))
                except pr.Unmeasurable:
                    pass

            diag = loc.diagnose_frame(frame, locator, valid_thresh=args.valid_thresh)
            rows.append({
                "frame_id": rec["frame_id"],
                "group_id": rec["group_id"],
                "partition": rec["partition"],
                "tier": rec["tier"],
                "label_ca_mean": lbl,
                "geom_cap": geom_cap,
                "pure": pure_ang,
                "hybrid": hyb_ang,
                "hybrid_mode": hyb_mode,
                "rescue": resc_ang,
                "rescue_mode": resc_mode,
                "diag_stage": diag["stage"],
                "diag_base_case": diag.get("base_case"),
            })

    dev_val = [r for r in rows if r["partition"] == "validation"]
    holdout_tr = [r for r in rows if r["partition"] == "train"]
    blind_test = [r for r in rows if r["partition"] == "test"]
    blind_test_5 = [r for r in rows if r["partition"] == "test" and r["tier"] == "A" and r["label_ca_mean"] is not None]
    tier_a_all = [r for r in rows if r["tier"] == "A" and r["label_ca_mean"] is not None]

    report = {
        **hashes,
        "valid_thresh": args.valid_thresh,
        "disclosure": "validation-19 was used as dev set for Stage 2.1 optical gap diagnosis; train-117 and test-14 (incl. test-hist-5) were strictly blind.",
        "historical_cnn_test5_ref": {"group_mae_deg": HISTORICAL_CNN_TEST5_MAE, "group_bias_deg": HISTORICAL_CNN_TEST5_BIAS},
        "all_150_groups_663_frames": _summarize_split(rows),
        "dev_validation_19": _summarize_split(dev_val),
        "holdout_train_117": _summarize_split(holdout_tr),
        "blind_test_14": _summarize_split(blind_test),
        "blind_test_hist_5": _summarize_split(blind_test_5, include_per_group=True),
        "tier_a_28_groups": _summarize_split(tier_a_all),
    }

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    for sec in ("all_150_groups_663_frames", "dev_validation_19", "holdout_train_117", "blind_test_14", "blind_test_hist_5", "tier_a_28_groups"):
        print(f"\n=== {sec.upper()} ===", flush=True)
        print(json.dumps(report[sec], indent=2, ensure_ascii=False), flush=True)
    print(f"\nSaved report to {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
