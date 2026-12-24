"""Audit simulator post-render geometric consistency and label contradictions.

Generates N deterministic samples from ``ml.dataset._sample_wide_spec`` and
``drop3d.simulator.simulate_sessile`` and measures exact defect rates:
- ``pendant_plus_sessile`` where no separate upper pendant bulb was actually drawn
- ``border_touch_drop`` / ``clipped_drop`` where drop mask didn't touch left/right border
- ``needle_blocks_contact`` where needle mask didn't overlap a contact neighborhood
- positive (``ood_mode == 'none'``) where drop mask accidentally touched a border
- ``stage_dust`` visible median intensity contrast vs dust-free reference render
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from drop3d import simulator as sim  # noqa: E402
from ml.dataset import _sample_wide_spec  # noqa: E402


def _has_border_touch(drop_bin: np.ndarray) -> bool:
    return bool(np.any(drop_bin[:, 0]) or np.any(drop_bin[:, -1]) or np.any(drop_bin[0, :]) or np.any(drop_bin[-1, :]))


def _has_lr_border_touch(drop_bin: np.ndarray) -> bool:
    return bool(np.any(drop_bin[:, 0]) or np.any(drop_bin[:, -1]))


def _count_pendant_above(drop_bin: np.ndarray, needle_bin: np.ndarray) -> int:
    n_labels, _labels, stats, _ = cv2.connectedComponentsWithStats(drop_bin, connectivity=8)
    if n_labels < 3:
        return 0
    areas = sorted(((int(stats[i, cv2.CC_STAT_AREA]), i) for i in range(1, n_labels)), reverse=True)
    main_id = areas[0][1]
    main_top = int(stats[main_id, cv2.CC_STAT_TOP])
    pendants = 0
    for area, cid in areas[1:]:
        y_c = int(stats[cid, cv2.CC_STAT_TOP])
        h_c = int(stats[cid, cv2.CC_STAT_HEIGHT])
        if area >= 20 and y_c + h_c <= main_top + 6:
            pendants += 1
    _ = needle_bin
    return pendants


def _contact_occluded_check(needle_bin: np.ndarray, truth: dict) -> bool:
    h, w = needle_bin.shape
    for key in ("left_contact", "right_contact"):
        pt = truth.get(key)
        if pt is None:
            continue
        x, y = int(round(float(pt[0]))), int(round(float(pt[1])))
        if not (1 <= x <= w - 2 and 1 <= y <= h - 2):
            return True
        y0, y1 = max(0, y - 3), min(h, y + 4)
        x0, x1 = max(0, x - 3), min(w, x + 4)
        if np.any(needle_bin[y0:y1, x0:x1] > 0):
            return True
    return False


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=2000)
    parser.add_argument("--seed-base", type=int, default=31_000_000)
    parser.add_argument("--out-json", type=str, default=None)
    args = parser.parse_args()

    counts = {
        "n_total": args.n,
        "pos_total": 0,
        "pos_accidental_border_touch": 0,
        "pos_label_contradiction": 0,
        "ood_total": 0,
        "pendant_total": 0,
        "pendant_invisible": 0,
        "border_touch_total": 0,
        "border_touch_not_touching": 0,
        "clipped_total": 0,
        "clipped_not_touching": 0,
        "needle_block_total": 0,
        "needle_block_not_occluding": 0,
        "multi_drop_total": 0,
        "multi_drop_single_cc": 0,
        "dust_samples": 0,
        "post_render_mismatch_total": 0,
    }
    dust_contrasts: list[float] = []
    dust_sample_cap = 150

    for i in range(args.n):
        seed = args.seed_base + i * 101 + 17
        spec, _hc, _hb = _sample_wide_spec(seed, stress=False)
        sample = sim.simulate_sessile(spec)
        t = sample.truth
        drop_bin = (sample.mask == sim.MASK_DROP).astype(np.uint8)
        needle_bin = (sample.mask == sim.MASK_NEEDLE).astype(np.uint8)
        touches_lr = _has_lr_border_touch(drop_bin)
        touches_any = _has_border_touch(drop_bin)
        n_labels, _lab, stats, _ = cv2.connectedComponentsWithStats(drop_bin, connectivity=8)
        n_big_cc = sum(1 for cid in range(1, n_labels) if int(stats[cid, cv2.CC_STAT_AREA]) >= 20)
        occ = _contact_occluded_check(needle_bin, t)
        measurable_lbl = bool(t["measurable"])

        if spec.ood_mode == "none":
            counts["pos_total"] += 1
            if touches_any:
                counts["pos_accidental_border_touch"] += 1
            if ("drop_clipped" in t) and (bool(t["drop_clipped"]) or bool(t["extra_drop"]) or bool(t["contact_occluded"]) or not bool(t["has_drop"])):
                if measurable_lbl:
                    counts["pos_label_contradiction"] += 1
            if touches_any or occ or n_big_cc != 1:
                if measurable_lbl:
                    counts["post_render_mismatch_total"] += 1
        else:
            counts["ood_total"] += 1
            if spec.ood_mode == "pendant_plus_sessile":
                counts["pendant_total"] += 1
                if _count_pendant_above(drop_bin, needle_bin) == 0:
                    counts["pendant_invisible"] += 1
                    if not measurable_lbl:
                        counts["post_render_mismatch_total"] += 1
            elif spec.ood_mode == "border_touch_drop":
                counts["border_touch_total"] += 1
                if not touches_lr:
                    counts["border_touch_not_touching"] += 1
                    if not measurable_lbl:
                        counts["post_render_mismatch_total"] += 1
            elif spec.ood_mode == "clipped_drop":
                counts["clipped_total"] += 1
                if not touches_lr:
                    counts["clipped_not_touching"] += 1
                    if not measurable_lbl:
                        counts["post_render_mismatch_total"] += 1
            elif spec.ood_mode == "needle_blocks_contact":
                counts["needle_block_total"] += 1
                if not occ:
                    counts["needle_block_not_occluding"] += 1
                    if not measurable_lbl:
                        counts["post_render_mismatch_total"] += 1
            elif spec.ood_mode == "multi_drop":
                counts["multi_drop_total"] += 1
                if n_big_cc < 2:
                    counts["multi_drop_single_cc"] += 1
                    if not measurable_lbl:
                        counts["post_render_mismatch_total"] += 1

        if int(spec.stage_dust) > 0 and counts["dust_samples"] < dust_sample_cap and spec.ood_mode not in ("flat_blank", "noise_only"):
            counts["dust_samples"] += 1
            spec_clean = copy.copy(spec)
            spec_clean.stage_dust = 0
            clean = sim.simulate_sessile(spec_clean)
            diff = np.abs(sample.image.astype(np.float32) - clean.image.astype(np.float32))
            dust_contrasts.append(float(np.max(diff)))

    def _rate(num: int, den: int) -> float:
        return round(num / max(1, den), 4)

    summary = {
        **counts,
        "rates": {
            "pos_accidental_border_touch": _rate(counts["pos_accidental_border_touch"], counts["pos_total"]),
            "pendant_invisible": _rate(counts["pendant_invisible"], counts["pendant_total"]),
            "border_touch_not_touching": _rate(counts["border_touch_not_touching"], counts["border_touch_total"]),
            "clipped_not_touching": _rate(counts["clipped_not_touching"], counts["clipped_total"]),
            "needle_block_not_occluding": _rate(counts["needle_block_not_occluding"], counts["needle_block_total"]),
            "multi_drop_single_cc": _rate(counts["multi_drop_single_cc"], counts["multi_drop_total"]),
            "post_render_mismatch_rate": _rate(counts["post_render_mismatch_total"], counts["n_total"]),
        },
        "dust_max_diff_median": round(float(np.median(dust_contrasts)), 2) if dust_contrasts else None,
        "dust_max_diff_p10": round(float(np.percentile(dust_contrasts, 10)), 2) if dust_contrasts else None,
    }
    print(json.dumps(summary, indent=2), flush=True)
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
