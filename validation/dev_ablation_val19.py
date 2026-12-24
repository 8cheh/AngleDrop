"""Dev-only ablation on disclosed ``dev_validation_19`` (81 frames / 19 groups).

STRICT ISOLATION: filters ``partition == 'validation'`` BEFORE reading or
decoding any image bytes from disk. Never touches ``train`` or ``test``.

Compares:
    P0: pure ``precision.measure()``
    P1: no-network enhanced physics rescue (same refactored operators)
    N1: v2.0 ONNX + refactored operators (rescue & shadow hybrid)
    N2: v2.1 ONNX + refactored operators (rescue & shadow hybrid)
    [optional N3: any extra ONNX checkpoint passed via --n3]
"""
from __future__ import annotations

import argparse
import csv
import json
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


def _parse_float(val: str | None) -> float | None:
    if val is None or val.strip() == "":
        return None
    try:
        x = float(val)
    except ValueError:
        return None
    return x if np.isfinite(x) else None


def _load_validation_only(ds_root: Path) -> list[dict[str, Any]]:
    records = []
    with (ds_root / "pretrain" / "frames.csv").open("r", encoding="utf-8") as fh:
        for rec in csv.DictReader(fh):
            # Strict partition filter BEFORE touching any image file!
            if rec.get("partition", "").strip() != "validation":
                continue
            img_path = ds_root / rec["image"]
            raw = np.fromfile(str(img_path), dtype=np.uint8)
            frame = cv2.imdecode(raw, cv2.IMREAD_GRAYSCALE) if raw.size else None
            if frame is None:
                raise FileNotFoundError(f"Cannot read validation image {img_path}")
            records.append({
                "frame_id": rec["frame_id"],
                "group_id": rec["group_id"],
                "tier": rec["tier"],
                "label": _parse_float(rec.get("label_ca_mean")),
                "frame": frame,
            })
    return records


def _group_mae(items: list[tuple[str, float, float]]) -> float | None:
    by_g: dict[str, list[float]] = defaultdict(list)
    for gid, pred, lbl in items:
        by_g[gid].append(pred - lbl)
    if not by_g:
        return None
    return round(float(np.mean([abs(np.mean(v)) for v in by_g.values()])), 4)


def _eval_model(tag: str, records: list[dict[str, Any]], pure_map: dict[str, float | None], model: loc.DropLocator | None, valid_thresh: float) -> dict[str, Any]:
    resc_map: dict[str, float | None] = {}
    hyb_map: dict[str, float | None] = {}
    hyb_onnx = 0
    stages: Counter[str] = Counter()
    rescued_labeled = []
    rescued_unlabeled = []
    vp_labeled_ok = []
    vp_unlabeled_fail = []

    for r in records:
        fid = r["frame_id"]
        frame = r["frame"]
        p_val = pure_map[fid]
        if model is None:
            # P1 enhanced physics rescue
            try:
                rp1 = measure_p1_rescue(frame)
                resc_map[fid] = float(rp1["avg"])
                hyb_map[fid] = float(rp1["avg"])
                stages[str(rp1.get("locator", "p1"))] += 1
            except pr.Unmeasurable:
                resc_map[fid] = None
                hyb_map[fid] = None
                stages["P1_FAIL"] += 1
        else:
            d = loc.diagnose_frame(frame, model, valid_thresh=valid_thresh)
            stages[d["stage"]] += 1
            if r["label"] is not None and p_val is not None:
                vp_labeled_ok.append(d["valid_prob"])
            if r["label"] is None and p_val is None:
                vp_unlabeled_fail.append(d["valid_prob"])
            try:
                rr = loc.measure_with_locator(frame, locator=model, valid_thresh=valid_thresh, mode="rescue")
                resc_map[fid] = float(rr["avg"])
            except pr.Unmeasurable:
                resc_map[fid] = None
            try:
                rh = loc.measure_with_locator(frame, locator=model, valid_thresh=valid_thresh, mode="hybrid")
                hyb_map[fid] = float(rh["avg"])
                if rh.get("locator") == "onnx":
                    hyb_onnx += 1
            except pr.Unmeasurable:
                hyb_map[fid] = None

        if p_val is None and resc_map[fid] is not None:
            entry = {
                "frame_id": fid,
                "group_id": r["group_id"],
                "pred": round(resc_map[fid], 2),
                "label": r["label"],
                "err": round(resc_map[fid] - r["label"], 2) if r["label"] is not None else None,
            }
            if r["label"] is not None:
                rescued_labeled.append(entry)
            else:
                rescued_unlabeled.append(entry)

    # Pure-ok paired metrics
    paired_hyb_p = [(r["group_id"], pure_map[r["frame_id"]], r["label"]) for r in records if r["label"] is not None and pure_map[r["frame_id"]] is not None and hyb_map[r["frame_id"]] is not None]
    paired_hyb_n = [(r["group_id"], hyb_map[r["frame_id"]], r["label"]) for r in records if r["label"] is not None and pure_map[r["frame_id"]] is not None and hyb_map[r["frame_id"]] is not None]
    lbl_ok_resc = [(r["group_id"], resc_map[r["frame_id"]], r["label"]) for r in records if r["label"] is not None and resc_map[r["frame_id"]] is not None]

    # Per-frame diagnostic detail on the 11 labeled pure-fail frames
    fail_detail = []
    for r in records:
        if r["label"] is not None and pure_map[r["frame_id"]] is None:
            row_d: dict[str, Any] = {"frame_id": r["frame_id"], "group_id": r["group_id"], "label": round(r["label"], 2), "resc": resc_map[r["frame_id"]]}
            if model is not None:
                d = loc.diagnose_frame(r["frame"], model, valid_thresh=valid_thresh)
                row_d.update({
                    "stage": d["stage"], "vp": d["valid_prob"], "base_case": d["base_case"],
                    "opt_mode": d["opt_mode"], "angle_est": d["angle_avg"],
                    "e_extra": d["e_extra_deg"], "u_theta": d["u_theta_deg"],
                    "detail": d["detail"][:90],
                })
            fail_detail.append(row_d)

    return {
        "tag": tag,
        "total_ok_rescue": sum(1 for v in resc_map.values() if v is not None),
        "rescued_labeled_n": len(rescued_labeled),
        "rescued_labeled_groups": sorted({e["group_id"] for e in rescued_labeled}),
        "rescued_labeled_mae": round(float(np.mean([abs(e["err"]) for e in rescued_labeled])), 3) if rescued_labeled else None,
        "rescued_unlabeled_n": len(rescued_unlabeled),
        "rescued_unlabeled": rescued_unlabeled,
        "labeled_all_rescue_mae": _group_mae(lbl_ok_resc),
        "paired_pure_mae": _group_mae(paired_hyb_p),
        "paired_hybrid_mae": _group_mae(paired_hyb_n),
        "hybrid_onnx_used": hyb_onnx,
        "stages": dict(stages),
        "vp_labeled_ok_min_med": [round(min(vp_labeled_ok), 3), round(float(np.median(vp_labeled_ok)), 3)] if vp_labeled_ok else None,
        "vp_unlbl_fail_med_max": [round(float(np.median(vp_unlabeled_fail)), 3), round(max(vp_unlabeled_fail), 3)] if vp_unlabeled_fail else None,
        "labeled_pure_fail_detail": fail_detail,
        "resc_map": resc_map,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=str, default=r"E:\超级大创赛\workspace\experiments\data\oneattension-raw-01")
    parser.add_argument("--v20", type=str, default=str(ROOT / "_dev/stage2_runs/drop_locator_fpn1m.onnx"))
    parser.add_argument("--v21", type=str, default=str(ROOT / "_dev/stage2_1_runs/drop_locator_fpn1m_v21.onnx"))
    parser.add_argument("--n3", type=str, default=None)
    parser.add_argument("--n3-tag", type=str, default="N3_v22")
    parser.add_argument("--valid-thresh", type=float, default=0.90)
    parser.add_argument("--out-json", type=str, default=None)
    args = parser.parse_args()

    cv2.setNumThreads(1)
    records = _load_validation_only(Path(args.dataset_root))
    print(f"Loaded dev_validation_19 ONLY: {len(records)} frames, {len({r['group_id'] for r in records})} groups", flush=True)

    pure_map: dict[str, float | None] = {}
    for r in records:
        try:
            pure_map[r["frame_id"]] = float(pr.measure(r["frame"])["avg"])
        except pr.Unmeasurable:
            pure_map[r["frame_id"]] = None

    p0_ok = sum(1 for v in pure_map.values() if v is not None)
    lbl_fail = [r for r in records if r["label"] is not None and pure_map[r["frame_id"]] is None]
    unlbl_fail = [r for r in records if r["label"] is None and pure_map[r["frame_id"]] is None]
    print(f"P0 (pure): {p0_ok}/{len(records)} ok | labeled_pure_fail={len(lbl_fail)} | unlabeled_pure_fail={len(unlbl_fail)}", flush=True)

    results = []
    results.append(_eval_model("P1_enh_physics", records, pure_map, None, args.valid_thresh))
    if Path(args.v20).is_file():
        results.append(_eval_model("N1_v20", records, pure_map, loc.DropLocator(args.v20), args.valid_thresh))
    if Path(args.v21).is_file():
        results.append(_eval_model("N2_v21", records, pure_map, loc.DropLocator(args.v21), args.valid_thresh))
    if args.n3 and Path(args.n3).is_file():
        results.append(_eval_model(args.n3_tag, records, pure_map, loc.DropLocator(args.n3), args.valid_thresh))

    print("\n=== SUMMARY (dev_validation_19 ONLY) ===", flush=True)
    for res in results:
        print(
            f"{res['tag']:15s} | ok={res['total_ok_rescue']:2d}/{len(records)} | "
            f"resc_lbl={res['rescued_labeled_n']:2d} (mae={res['rescued_labeled_mae']}, g={res['rescued_labeled_groups']}) | "
            f"resc_unlbl={res['rescued_unlabeled_n']:2d} | "
            f"paired_hyb={res['paired_pure_mae']}->{res['paired_hybrid_mae']} (onnx={res['hybrid_onnx_used']}) | "
            f"vp_ok={res['vp_labeled_ok_min_med']} vp_fail={res['vp_unlbl_fail_med_max']} | "
            f"stages={res['stages']}",
            flush=True,
        )

    print("\n=== 11 LABELED PURE-FAIL FRAMES DETAIL ===", flush=True)
    for res in results:
        print(f"\n[{res['tag']}]", flush=True)
        for d in res["labeled_pure_fail_detail"]:
            print(" ", d, flush=True)

    # Attribution summary
    p1_resc = {r["frame_id"] for r in records if pure_map[r["frame_id"]] is None and results[0]["resc_map"][r["frame_id"]] is not None}
    for res in results[1:]:
        n_resc = {r["frame_id"] for r in records if pure_map[r["frame_id"]] is None and res["resc_map"][r["frame_id"]] is not None}
        print(f"\nATTRIBUTION {res['tag']}: total_resc={len(n_resc)}, p1_resc={len(p1_resc)}, neural_only_resc={len(n_resc - p1_resc)} ({sorted(n_resc - p1_resc)})", flush=True)

    if args.out_json:
        clean = [{k: v for k, v in res.items() if k != "resc_map"} for res in results]
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps({"p0_ok": p0_ok, "results": clean}, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
