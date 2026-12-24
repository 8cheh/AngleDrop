"""Evaluate Stage 2 DropLocator-FPN-1M ONNX on unseen synthetic test set.

Calibrates ``valid_thresh`` on ``val`` ONLY (never on ``test_synth``), then
compares pure ``precision.measure()`` vs ``measure_with_locator()`` on full
freshly rendered ``test_synth`` images.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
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


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def calibrate_threshold_on_val(locator: loc.DropLocator, val_npz_dir: Path) -> float:
    shards = sorted(val_npz_dir.glob("*.npz"))
    probs, labels = [], []
    for sh in shards:
        d = np.load(sh)
        imgs = d["images"]
        valid = d["valid"]
        for i in range(imgs.shape[0]):
            pred = locator.predict(imgs[i])
            probs.append(pred.valid_prob)
            labels.append(int(valid[i]))
    vp = np.asarray(probs, dtype=np.float64)
    vl = np.asarray(labels, dtype=np.int32)
    # Pick lowest threshold achieving <= 1.0% OOD false accept rate on val
    chosen = 0.99
    for th in np.linspace(0.50, 0.99, 50):
        fa = float(np.mean(vp[vl == 0] >= th)) if np.any(vl == 0) else 0.0
        if fa <= 0.01:
            chosen = float(round(th, 2))
            break
    print(f"Calibrated valid_thresh={chosen:.2f} on val (n={len(vl)}, OOD_FA={float(np.mean(vp[vl==0]>=chosen)):.4f}, pos_rec={float(np.mean(vp[vl==1]>=chosen)):.4f})", flush=True)
    return chosen


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx", type=str, required=True)
    parser.add_argument("--data-dir", type=str, default=str(ROOT / "_dev" / "stage2_data"))
    parser.add_argument("--n-test", type=int, default=400)
    parser.add_argument("--valid-thresh", type=float, default=None)
    parser.add_argument("--out-json", type=str, default=None)
    args = parser.parse_args()

    cv2.setNumThreads(1)
    onnx_path = Path(args.onnx)
    locator = loc.DropLocator(onnx_path)

    if args.valid_thresh is None:
        v_th = calibrate_threshold_on_val(locator, Path(args.data_dir) / "val")
    else:
        v_th = float(args.valid_thresh)

    pure_errs, hyb_errs, resc_errs = [], [], []
    pure_ok = hyb_ok = resc_ok = 0
    ood_total = pure_ood_fa = hyb_ood_fa = resc_ood_fa = neural_used = 0
    contact_errs = []
    phys_bias_errs = []
    valid_total = 0

    for i in range(args.n_test):
        seed = 21_000_000 + i * 101 + 17
        spec, _hc, _hb = _sample_wide_spec(seed, stress=True)
        sample = sim.simulate_sessile(spec)
        is_valid = bool(sample.truth["measurable"])

        if is_valid:
            valid_total += 1
            true_avg = 0.5 * (sample.truth["theta_left_deg"] + sample.truth["theta_right_deg"])
            pred = locator.predict(sample.image)
            lc = sample.truth["left_contact"]
            rc = sample.truth["right_contact"]
            contact_errs.append(math.hypot(pred.left_contact.x - lc[0], pred.left_contact.y - lc[1]))
            contact_errs.append(math.hypot(pred.right_contact.x - rc[0], pred.right_contact.y - rc[1]))
            pk_t, pb_t = float(sample.truth["baseline_k"]), float(sample.truth["baseline_b"])
            for pt in (lc, rc):
                phys_bias_errs.append((pred.baseline.k * pt[0] + pred.baseline.b) - (pk_t * pt[0] + pb_t))

            try:
                rp = pr.measure(sample.image)
                pure_ok += 1
                pure_errs.append(float(rp["avg"]) - true_avg)
            except pr.Unmeasurable:
                pass

            try:
                rh = loc.measure_with_locator(sample.image, locator=locator, valid_thresh=v_th, mode="hybrid")
                hyb_ok += 1
                hyb_errs.append(float(rh["avg"]) - true_avg)
                if rh.get("locator") == "onnx":
                    neural_used += 1
            except pr.Unmeasurable:
                pass

            try:
                rr = loc.measure_with_locator(sample.image, locator=locator, valid_thresh=v_th, mode="rescue")
                resc_ok += 1
                resc_errs.append(float(rr["avg"]) - true_avg)
            except pr.Unmeasurable:
                pass
        else:
            ood_total += 1
            pure_passed = False
            try:
                pr.measure(sample.image)
                pure_ood_fa += 1
                pure_passed = True
            except pr.Unmeasurable:
                pass

            neural_passed = False
            try:
                pred = locator.predict(sample.image)
                loc.validate_priors(pred, valid_thresh=v_th)
                hyb_ood_fa += 1
                neural_passed = True
            except (loc.LocatorRejected, loc.LocatorUnavailable):
                pass
            if pure_passed:
                resc_ood_fa += 1
            elif neural_passed:
                try:
                    loc.measure_with_locator(sample.image, locator=locator, valid_thresh=v_th, mode="rescue")
                    resc_ood_fa += 1
                except pr.Unmeasurable:
                    pass

    report: dict[str, Any] = {
        "onnx_path": str(onnx_path),
        "onnx_sha256": _sha256(onnx_path),
        "valid_thresh": v_th,
        "n_test": args.n_test,
        "valid_total": valid_total,
        "ood_total": ood_total,
        "contact_med_px": round(float(np.median(contact_errs)), 3) if contact_errs else None,
        "phys_signed_bias_px": round(float(np.median(phys_bias_errs)), 3) if phys_bias_errs else None,
        "pure_valid_cov": round(pure_ok / max(1, valid_total), 4),
        "pure_mae_deg": round(float(np.mean(np.abs(pure_errs))), 4) if pure_errs else None,
        "pure_ood_fa_rate": round(pure_ood_fa / max(1, ood_total), 4),
        "hybrid_valid_cov": round(hyb_ok / max(1, valid_total), 4),
        "hybrid_mae_deg": round(float(np.mean(np.abs(hyb_errs))), 4) if hyb_errs else None,
        "hybrid_onnx_used": neural_used,
        "rescue_valid_cov": round(resc_ok / max(1, valid_total), 4),
        "rescue_mae_deg": round(float(np.mean(np.abs(resc_errs))), 4) if resc_errs else None,
        "rescue_ood_fa_rate": round(resc_ood_fa / max(1, ood_total), 4),
        "neural_ood_fa_rate": round(hyb_ood_fa / max(1, ood_total), 4),
    }
    print(json.dumps(report, indent=2), flush=True)
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
