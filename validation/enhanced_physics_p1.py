"""No-network enhanced physics control (P1) for Stage 2.2 attribution.

Uses the EXACT same refactored operators from ``drop3d.locator`` (multi-scale
+ half-height optical horizon, un-locked single-side consensus line, main CC
propagation, top-down continuous flank tracker, G4 arc-length fit, G5-A/G5-B
QC), replacing the ONNX neural prior with classical thresholding / Otsu
foreground segmentation and Hough-free strip edge candidates.

Zero neural models, zero torch/onnx imports.
"""
from __future__ import annotations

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
import precision as pr  # noqa: E402


def _classical_horizon_guess(gray: np.ndarray, polarity: str) -> dict[str, Any] | None:
    """Scan full-height vertical strips on both margins to locate substrate horizon without NN."""
    h, w = gray.shape[:2]
    if min(h, w) < 64:
        return None
    r_strip = max(1, int(round(w / 225.0)))
    xs_l = np.rint(np.linspace(max(r_strip + 2, 0.03 * w), 0.24 * w, 14)).astype(int)
    xs_r = np.rint(np.linspace(0.76 * w, min(w - r_strip - 3, 0.97 * w), 14)).astype(int)
    xs = np.concatenate([xs_l, xs_r])
    n_l = int(xs_l.size)

    gf = gray.astype(np.float32)
    y_lo = int(round(0.32 * h))
    y_hi = int(round(0.96 * h))
    ox, oy, osgn, ola = [], [], [], []
    for idx, xi in enumerate(xs):
        strip = gf[:, xi - r_strip : xi + r_strip + 1].mean(axis=1)
        hit = loc._strip_edge_multiscale(strip, y_lo, y_hi, h, polarity)  # noqa: SLF001
        if hit is None:
            continue
        yy, _sc, sgn, _dk = hit
        ox.append(float(xi))
        oy.append(float(yy))
        osgn.append(float(sgn))
        ola.append(idx < n_l)
    if len(ox) < 4:
        return None
    xa = np.asarray(ox, dtype=np.float64)
    ya = np.asarray(oy, dtype=np.float64)
    sa = np.asarray(osgn, dtype=np.float64)
    la = np.asarray(ola, dtype=bool)
    maj = 1.0 if np.sum(sa > 0) >= np.sum(sa < 0) else -1.0
    keep = sa == maj
    xa, ya, la = xa[keep], ya[keep], la[keep]
    if xa.size < 4:
        return None
    return loc._fit_consensus_line(xa, ya, la, h, w, k_ref=0.0, x_l=0.30 * w, x_r=0.70 * w, allow_single_side=True)  # noqa: SLF001


def _classical_main_drop(gray_proc: np.ndarray, k_b: float, b_b: float) -> tuple[np.ndarray, np.ndarray, float, float] | None:
    """Classical Otsu/contrast main connected component above baseline (no neural mask)."""
    h, w = gray_proc.shape[:2]
    yy, xx = np.ogrid[:h, :w]
    above_base = yy < (k_b * xx + b_b - 2.0)
    vals = gray_proc[above_base]
    if vals.size < 200:
        return None
    bg = float(np.percentile(vals, 85))
    lo = float(np.percentile(vals, 5))
    if bg - lo < 45.0:
        return None
    thresh = 0.5 * (bg + lo)
    fg = ((gray_proc.astype(np.float32) < thresh) & above_base).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    if n_labels < 2:
        return None
    # Pick largest component that isn't a thin top-border needle strip
    best = None
    best_area = 0
    for cid in range(1, n_labels):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        x_c = int(stats[cid, cv2.CC_STAT_LEFT])
        y_c = int(stats[cid, cv2.CC_STAT_TOP])
        w_c = int(stats[cid, cv2.CC_STAT_WIDTH])
        h_c = int(stats[cid, cv2.CC_STAT_HEIGHT])
        if area < 120:
            continue
        if x_c <= 2 or x_c + w_c >= w - 2:
            continue
        # Reject purely hanging top-border needle that does not approach baseline
        yb_mid = k_b * (x_c + 0.5 * w_c) + b_b
        if y_c + h_c < yb_mid - 16.0:
            continue
        if area > best_area:
            best_area = area
            best = cid
    if best is None:
        return None

    main_drop = (labels == best).astype(np.uint8)
    # Approximate contact span near baseline
    ys, xs = np.where(main_drop > 0)
    dist = (k_b * xs + b_b) - ys
    near = (dist >= 0.0) & (dist <= max(18.0, 0.06 * h))
    if int(np.sum(near)) < 8:
        return None
    x_l = float(np.percentile(xs[near], 2))
    x_r = float(np.percentile(xs[near], 98))
    if x_r - x_l < max(14.0, 0.045 * w):
        return None
    # Reject obvious secondary large drop
    for cid in range(1, n_labels):
        if cid == best:
            continue
        area = int(stats[cid, cv2.CC_STAT_AREA])
        h_c = int(stats[cid, cv2.CC_STAT_HEIGHT])
        w_c = int(stats[cid, cv2.CC_STAT_WIDTH])
        if area >= 0.12 * best_area and h_c >= 10 and (area / float(max(1, w_c * h_c))) >= 0.42:
            return None
    empty_needle = np.zeros((h, w), dtype=np.uint8)
    return main_drop, empty_needle, x_l, x_r


def measure_p1_enhanced(frame: np.ndarray) -> dict[str, Any]:
    """Run enhanced pure-physics pipeline (same new operators as N1/N3, zero NN)."""
    gray = loc.to_gray_u8(frame)
    h, w = gray.shape[:2]
    if min(h, w) < 96:
        raise pr.Unmeasurable("图像过小，请使用原始分辨率。")

    # Infer polarity from image border vs center
    border = np.concatenate([gray[: max(2, h // 10), :].ravel(), gray[:, : max(2, w // 10)].ravel()])
    polarity = "bright" if float(np.median(border)) < 80.0 else "dark"
    opt = _classical_horizon_guess(gray, polarity)
    if opt is None:
        raise pr.Unmeasurable("P1: no multi-scale optical horizon")

    k_base, b_base = opt["k"], opt["b"]
    gray_proc = cv2.bitwise_not(gray) if polarity == "bright" else gray
    comp = _classical_main_drop(gray_proc, k_base, b_base)
    if comp is None:
        raise pr.Unmeasurable("P1: no valid main drop component")
    main_drop, needle_m, x_l, x_r = comp
    x0 = 0.5 * (x_l + x_r)
    w_contact, _wb, h_drop, w_ref = loc._body_scales(main_drop, x_l, x_r, k_base, b_base)  # noqa: SLF001

    # Refine covariance uncertainty at actual contact coordinates
    sig_far = max(loc._line_sigma_y(opt, x_l), loc._line_sigma_y(opt, x_r))  # noqa: SLF001
    if opt["mode"] == "single_side" and sig_far > 4.0:
        raise pr.Unmeasurable(f"P1: single-side uncertainty {sig_far:.2f} > 4.0 px")

    try:
        res = loc._fit_masked_rotated(  # noqa: SLF001
            gray_proc, main_drop, needle_m, k_base, b_base,
            x0, w_ref, h_drop, polarity, f"p1_horizon_{opt['mode']}", sig_far,
            w_contact=w_contact,
        )
        g5 = loc._check_perturbation_qc(  # noqa: SLF001
            gray_proc, main_drop, needle_m, res, k_base, b_base,
            x0, w_ref, h_drop, polarity, f"p1_horizon_{opt['mode']}", sig_far,
            w_contact=w_contact,
        )
    except loc.LocatorRejected as exc:
        raise pr.Unmeasurable(f"P1: {exc}") from exc

    for side in ("left", "right"):
        res[side].pop("model", None)
    res["locator"] = "p1_physics"
    res["u_baseline_deg"] = g5["u_theta_deg"]
    res["e_extra_deg"] = g5["e_extra_deg"]
    res["baseline_case"] = f"p1_horizon_{opt['mode']}"
    return res


def measure_p1_rescue(frame: np.ndarray) -> dict[str, Any]:
    """Pure ``precision.measure`` primary, falling back to enhanced P1 physics on failure."""
    try:
        res = pr.measure(frame, plane=None)
        res["locator"] = "physics_primary"
        return res
    except pr.Unmeasurable as phys_exc:
        try:
            r1 = measure_p1_enhanced(frame)
            r1["locator"] = "p1_rescue"
            r1["physics_error"] = str(phys_exc)
            return r1
        except pr.Unmeasurable:
            raise phys_exc
