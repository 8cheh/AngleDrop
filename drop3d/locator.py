"""Pure NumPy/OpenCV runtime bridge for DropLocator-FPN-1M ONNX models.

ZERO PyTorch or ``onnx`` imports — runs inside the lightweight product venv.
Provides letterbox preprocessing (exact pixel-center convention shared with
``ml/dataset.py``), 7x7 local soft-argmax decoding, hard topological & geometric
prior validation, original-resolution baseline refinement + 5-gate sessile QC,
and strict independent fallback to pure ``precision.measure()``.
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

NET_H = 256
NET_W = 320
HM_H = 128
HM_W = 160

# Cached CoordConv grids matching [-1, 1] at network pixel centers
_X_GRID = np.linspace(-1.0, 1.0, NET_W, dtype=np.float32)[None, :]
_Y_GRID = np.linspace(-1.0, 1.0, NET_H, dtype=np.float32)[:, None]
_COORD_X = np.broadcast_to(_X_GRID, (NET_H, NET_W)).copy()
_COORD_Y = np.broadcast_to(_Y_GRID, (NET_H, NET_W)).copy()

_YL_DIR = Path(__file__).resolve().parents[1] / "Y-L and other methods"


def _import_precision():
    if str(_YL_DIR) not in sys.path:
        sys.path.insert(0, str(_YL_DIR))
    import precision as pr  # type: ignore[import-not-found]
    return pr


class LocatorUnavailable(RuntimeError):
    """ONNX model missing, failed to load, or returned invalid/non-finite tensors."""


class LocatorRejected(ValueError):
    """Decoded neural priors failed measurability, topology, or consistency gates."""


@dataclass(frozen=True)
class LetterboxMeta:
    orig_h: int
    orig_w: int
    scale: float
    new_h: int
    new_w: int
    pad_x: int
    pad_y: int
    pad_val: float

    @property
    def active_hm_box(self) -> tuple[int, int, int, int]:
        """Inclusive-exclusive ``(u0, v0, u1, v1)`` active region on ``128x160`` heatmap."""
        u0 = max(0, int(math.floor(self.pad_x / 2.0)))
        v0 = max(0, int(math.floor(self.pad_y / 2.0)))
        u1 = min(HM_W, int(math.ceil((self.pad_x + self.new_w) / 2.0)))
        v1 = min(HM_H, int(math.ceil((self.pad_y + self.new_h) / 2.0)))
        return u0, v0, max(u0 + 1, u1), max(v0 + 1, v1)


@dataclass
class ContactDecode:
    x: float
    y: float
    u_hm: float
    v_hm: float
    sigma_hm: float
    peak_prob: float
    second_peak_ratio: float


@dataclass
class BaselineDecode:
    k: float
    b: float
    n_cols: int
    mad_px: float
    col_u: np.ndarray
    col_v: np.ndarray


@dataclass
class LocatorPrediction:
    seg_mask: np.ndarray
    seg_probs: np.ndarray
    left_contact: ContactDecode
    right_contact: ContactDecode
    baseline: BaselineDecode
    valid_logit: float
    valid_prob: float
    meta: LetterboxMeta


def to_gray_u8(frame: np.ndarray) -> np.ndarray:
    gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if gray.dtype != np.uint8:
        gray = np.clip(np.round(gray), 0, 255).astype(np.uint8)
    return gray


def preprocess_letterbox(frame: np.ndarray) -> tuple[np.ndarray, LetterboxMeta]:
    """Resize preserving aspect ratio + symmetric letterbox into ``[1,3,256,320]`` float32."""
    gray = to_gray_u8(frame)
    h, w = gray.shape[:2]
    if h < 1 or w < 1:
        raise LocatorUnavailable("empty input image")
    scale = min(NET_W / float(w), NET_H / float(h))
    new_w = max(1, min(NET_W, int(round(w * scale))))
    new_h = max(1, min(NET_H, int(round(h * scale))))
    pad_x = (NET_W - new_w) // 2
    pad_y = (NET_H - new_h) // 2

    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(gray, (new_w, new_h), interpolation=interp)

    # Constant border value = median of outer border pixels (avoids artificial bright/dark frame edge)
    border_pixels = np.concatenate([resized[0, :], resized[-1, :], resized[:, 0], resized[:, -1]])
    pad_val = float(np.median(border_pixels))
    canvas = np.full((NET_H, NET_W), pad_val, dtype=np.float32)
    canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized.astype(np.float32)

    norm_g = canvas / 127.5 - 1.0
    blob = np.empty((1, 3, NET_H, NET_W), dtype=np.float32)
    blob[0, 0] = norm_g
    blob[0, 1] = _COORD_X
    blob[0, 2] = _COORD_Y
    meta = LetterboxMeta(
        orig_h=int(h),
        orig_w=int(w),
        scale=float(scale),
        new_h=int(new_h),
        new_w=int(new_w),
        pad_x=int(pad_x),
        pad_y=int(pad_y),
        pad_val=pad_val,
    )
    return blob, meta


def orig_to_hm(x: float | np.ndarray, y: float | np.ndarray, meta: LetterboxMeta):
    """Map original pixel-center coords ``(x, y)`` to ``128x160`` heatmap coords ``(u, v)``."""
    sx = meta.new_w / float(meta.orig_w)
    sy = meta.new_h / float(meta.orig_h)
    x_net = (x + 0.5) * sx + meta.pad_x - 0.5
    y_net = (y + 0.5) * sy + meta.pad_y - 0.5
    u = (x_net + 0.5) * 0.5 - 0.5
    v = (y_net + 0.5) * 0.5 - 0.5
    return u, v


def hm_to_orig(u: float | np.ndarray, v: float | np.ndarray, meta: LetterboxMeta):
    """Exact inverse of ``orig_to_hm``."""
    sx = meta.new_w / float(meta.orig_w)
    sy = meta.new_h / float(meta.orig_h)
    x_net = (u + 0.5) * 2.0 - 0.5
    y_net = (v + 0.5) * 2.0 - 0.5
    x = (x_net + 0.5 - meta.pad_x) / sx - 0.5
    y = (y_net + 0.5 - meta.pad_y) / sy - 0.5
    return x, y


def _sigmoid(x: float) -> float:
    x = float(np.clip(x, -60.0, 60.0))
    return 1.0 / (1.0 + math.exp(-x))


def _softmax_axis(arr: np.ndarray, axis: int) -> np.ndarray:
    m = np.max(arr, axis=axis, keepdims=True)
    e = np.exp(arr - m)
    return e / np.maximum(np.sum(e, axis=axis, keepdims=True), 1e-12)


def local_soft_argmax_2d(
    logits_2d: np.ndarray,
    active_box: tuple[int, int, int, int],
    meta: LetterboxMeta,
    half_win: int = 3,
) -> ContactDecode:
    """7x7 local soft-argmax around peak inside ``active_box``."""
    u0, v0, u1, v1 = active_box
    roi = logits_2d[v0:v1, u0:u1].astype(np.float64)
    flat_probs = _softmax_axis(roi.ravel(), axis=0).reshape(roi.shape)
    pk_r, pk_c = np.unravel_index(int(np.argmax(flat_probs)), flat_probs.shape)
    pv = v0 + pk_r
    pu = u0 + pk_c
    peak_prob = float(flat_probs[pk_r, pk_c])

    # Local window (clipped to active ROI)
    r0 = max(v0, pv - half_win)
    r1 = min(v1, pv + half_win + 1)
    c0 = max(u0, pu - half_win)
    c1 = min(u1, pu + half_win + 1)

    win = logits_2d[r0:r1, c0:c1].astype(np.float64)
    w_prob = _softmax_axis(win.ravel(), axis=0).reshape(win.shape)
    uu = np.arange(c0, c1, dtype=np.float64)[None, :]
    vv = np.arange(r0, r1, dtype=np.float64)[:, None]
    u_hm = float(np.sum(w_prob * uu))
    v_hm = float(np.sum(w_prob * vv))
    var = float(np.sum(w_prob * ((uu - u_hm) ** 2 + (vv - v_hm) ** 2)))
    sigma_hm = math.sqrt(max(0.0, var))

    # Secondary peak ratio outside 7x7 window
    outside = flat_probs.copy()
    outside[r0 - v0 : r1 - v0, c0 - u0 : c1 - u0] = 0.0
    second_ratio = float(np.max(outside)) / max(peak_prob, 1e-12)

    x_orig, y_orig = hm_to_orig(u_hm, v_hm, meta)
    return ContactDecode(
        x=float(x_orig),
        y=float(y_orig),
        u_hm=u_hm,
        v_hm=v_hm,
        sigma_hm=sigma_hm,
        peak_prob=peak_prob,
        second_peak_ratio=second_ratio,
    )


def _irls_line_fit(xs: np.ndarray, ys: np.ndarray, iters: int = 5) -> tuple[float, float, float]:
    """Robust Huber/IRLS fit ``y = k*x + b`` returning ``(k, b, mad_px)``."""
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    if x.size < 4:
        return 0.0, float(np.median(y)) if y.size else 0.0, float("inf")
    M = np.column_stack([x, np.ones_like(x)])
    # Initial robust slope from quartile medians
    q = max(1, x.size // 4)
    order = np.argsort(x)
    x_s, y_s = x[order], y[order]
    x1, y1 = float(np.median(x_s[:q])), float(np.median(y_s[:q]))
    x2, y2 = float(np.median(x_s[-q:])), float(np.median(y_s[-q:]))
    k = (y2 - y1) / max(x2 - x1, 1e-6)
    b = y1 - k * x1
    for _ in range(iters):
        res = y - (k * x + b)
        mad = float(np.median(np.abs(res)))
        scale = max(0.75, 1.4826 * mad)
        w = 1.0 / np.sqrt(1.0 + (res / (2.0 * scale)) ** 2)
        sw = np.sqrt(w)
        k_new, b_new = np.linalg.lstsq(M * sw[:, None], y * sw, rcond=None)[0]
        k, b = float(k_new), float(b_new)
    res_final = np.abs(y - (k * x + b))
    return k, b, float(np.median(res_final))


def decode_baseline_ridge(
    base_logits: np.ndarray,
    active_box: tuple[int, int, int, int],
    meta: LetterboxMeta,
    half_win: int = 3,
) -> BaselineDecode:
    """Decode per-column baseline ridge via 7-row local soft-argmax + IRLS fit."""
    u0, v0, u1, v1 = active_box
    roi = base_logits[v0:v1, u0:u1].astype(np.float64)
    probs = _softmax_axis(roi, axis=0)
    col_u = np.arange(u0, u1, dtype=np.float64)
    v_vals = np.empty_like(col_u)
    p_vals = np.empty_like(col_u)

    for idx in range(roi.shape[1]):
        col_p = probs[:, idx]
        pk = int(np.argmax(col_p))
        r0 = max(0, pk - half_win)
        r1 = min(roi.shape[0], pk + half_win + 1)
        win = roi[r0:r1, idx]
        wp = _softmax_axis(win, axis=0)
        vs = np.arange(v0 + r0, v0 + r1, dtype=np.float64)
        v_vals[idx] = float(np.sum(wp * vs))
        p_vals[idx] = float(col_p[pk])

    # Keep columns with confident vertical peaks
    p_thresh = max(0.08, 0.35 * float(np.median(p_vals)))
    keep = p_vals >= p_thresh
    if int(keep.sum()) < 8:
        keep = np.ones_like(keep, dtype=bool)

    xs, ys = hm_to_orig(col_u[keep], v_vals[keep], meta)
    k, b, mad_px = _irls_line_fit(xs, ys)
    return BaselineDecode(
        k=k,
        b=b,
        n_cols=int(keep.sum()),
        mad_px=mad_px,
        col_u=col_u[keep],
        col_v=v_vals[keep],
    )


def decode_outputs(
    seg_logits: np.ndarray,
    loc_logits: np.ndarray,
    valid_logit: float,
    meta: LetterboxMeta,
) -> LocatorPrediction:
    if seg_logits.shape != (4, HM_H, HM_W):
        raise LocatorUnavailable(f"unexpected seg_logits shape {seg_logits.shape}")
    if loc_logits.shape != (3, HM_H, HM_W):
        raise LocatorUnavailable(f"unexpected loc_logits shape {loc_logits.shape}")
    if not (np.all(np.isfinite(seg_logits)) and np.all(np.isfinite(loc_logits)) and math.isfinite(valid_logit)):
        raise LocatorUnavailable("non-finite ONNX outputs")

    seg_probs = _softmax_axis(seg_logits.astype(np.float32), axis=0)
    seg_mask = np.argmax(seg_probs, axis=0).astype(np.uint8)
    box = meta.active_hm_box
    left_c = local_soft_argmax_2d(loc_logits[0], box, meta)
    right_c = local_soft_argmax_2d(loc_logits[1], box, meta)
    base = decode_baseline_ridge(loc_logits[2], box, meta)
    return LocatorPrediction(
        seg_mask=seg_mask,
        seg_probs=seg_probs,
        left_contact=left_c,
        right_contact=right_c,
        baseline=base,
        valid_logit=float(valid_logit),
        valid_prob=_sigmoid(valid_logit),
        meta=meta,
    )


class DropLocator:
    """OpenCV DNN CPU inference wrapper for ``DropLocator-FPN-1M`` ONNX."""

    OUT_NAMES = ("seg_logits", "loc_logits", "valid_logit")

    def __init__(self, model_path: str | Path) -> None:
        p = Path(model_path)
        if not p.is_file():
            raise LocatorUnavailable(f"ONNX model not found: {p}")
        try:
            self.net = cv2.dnn.readNetFromONNX(str(p))
            self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        except Exception as exc:
            raise LocatorUnavailable(f"failed to load ONNX model {p}: {exc}") from exc
        self.model_path = p

    def predict(self, frame: np.ndarray) -> LocatorPrediction:
        blob, meta = preprocess_letterbox(frame)
        try:
            self.net.setInput(blob)
            seg_l, loc_l, val_l = self.net.forward(list(self.OUT_NAMES))
        except Exception as exc:
            raise LocatorUnavailable(f"ONNX forward failed: {exc}") from exc
        return decode_outputs(seg_l[0], loc_l[0], float(np.asarray(val_l).ravel()[0]), meta)


def validate_priors(pred: LocatorPrediction, valid_thresh: float = 0.90) -> dict[str, Any]:
    """Hard topological, peak-quality, and geometric gates (Astra Section 7)."""
    meta = pred.meta
    h, w = meta.orig_h, meta.orig_w
    if pred.valid_prob < float(valid_thresh):
        raise LocatorRejected(f"valid_prob {pred.valid_prob:.3f} < {valid_thresh:.3f}")

    u0, v0, u1, v1 = meta.active_hm_box
    roi_mask = pred.seg_mask[v0:v1, u0:u1]
    drop_bin = (roi_mask == 1).astype(np.uint8)
    n_drop = int(drop_bin.sum())
    if n_drop < 12:
        raise LocatorRejected(f"insufficient drop area ({n_drop} hm px)")

    # Connected component dominance + no second significant drop
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(drop_bin, connectivity=8)
    if n_labels < 2:
        raise LocatorRejected("no connected drop component")
    areas = sorted((int(stats[i, cv2.CC_STAT_AREA]), i) for i in range(1, n_labels))
    main_area, main_id = areas[-1]
    if main_area / float(n_drop) < 0.90:
        raise LocatorRejected(f"fragmented drop mask (main={main_area / n_drop:.2f})")
    if len(areas) >= 2 and areas[-2][0] / float(main_area) > 0.10:
        raise LocatorRejected(f"secondary drop detected ({areas[-2][0] / main_area:.2f})")

    # Reject drop clipped by left or right active borders
    main_cc = labels == main_id
    if np.any(main_cc[:, 0]) or np.any(main_cc[:, -1]):
        raise LocatorRejected("drop mask touches left/right frame border")

    # Contact point geometry & peak confidence
    lc, rc = pred.left_contact, pred.right_contact
    for tag, c in (("left", lc), ("right", rc)):
        if not (-1.0 <= c.x <= w and -1.0 <= c.y <= h):
            raise LocatorRejected(f"{tag} contact out of bounds ({c.x:.1f}, {c.y:.1f})")
        if c.sigma_hm > 2.5:
            raise LocatorRejected(f"{tag} contact heatmap too diffuse (sigma={c.sigma_hm:.2f})")
        if c.second_peak_ratio > 0.65:
            raise LocatorRejected(f"{tag} contact peak ambiguous (ratio={c.second_peak_ratio:.2f})")

    if rc.x <= lc.x or (rc.x - lc.x) < 0.10 * w:
        raise LocatorRejected(f"invalid contact span ({lc.x:.1f}..{rc.x:.1f}, w={w})")

    # Baseline slope & contact-to-baseline agreement
    k, b = pred.baseline.k, pred.baseline.b
    if not (math.isfinite(k) and math.isfinite(b)) or abs(k) > 0.36:
        raise LocatorRejected(f"invalid neural baseline slope k={k:.4f}")
    tol_sub = max(4.0, 0.01 * h)
    for tag, c in (("left", lc), ("right", rc)):
        dist = abs(c.y - (k * c.x + b)) / math.hypot(1.0, k)
        if dist > tol_sub:
            raise LocatorRejected(f"{tag} contact off neural baseline by {dist:.2f} px > {tol_sub:.2f}")

    return {
        "main_drop_area_hm": main_area,
        "drop_frac_dominant": main_area / float(n_drop),
        "span_px": rc.x - lc.x,
    }


def _refine_baseline_original(
    gray: np.ndarray,
    pred: LocatorPrediction,
) -> tuple[float, float, float]:
    """Refine substrate top-edge line on original-resolution vertical gradients.

    Excludes the neural drop region and a dilated needle mask, searching only
    within ``+-max(8, 0.025*H)`` px of the neural baseline.
    """
    h, w = gray.shape[:2]
    k0, b0 = pred.baseline.k, pred.baseline.b
    band = max(8, int(round(0.025 * h)))

    # Upsample semantic exclusion mask (drop + dilated needle) to original size
    drop_small = (pred.seg_mask == 1).astype(np.uint8)
    needle_small = (pred.seg_mask == 3).astype(np.uint8)
    u0, v0, u1, v1 = pred.meta.active_hm_box
    drop_crop = cv2.resize(drop_small[v0:v1, u0:u1], (w, h), interpolation=cv2.INTER_NEAREST)
    needle_crop = cv2.resize(needle_small[v0:v1, u0:u1], (w, h), interpolation=cv2.INTER_NEAREST)
    if np.any(needle_crop):
        needle_crop = cv2.dilate(needle_crop, np.ones((7, 7), np.uint8))
    excluded = (drop_crop > 0) | (needle_crop > 0)

    lc_x, rc_x = pred.left_contact.x, pred.right_contact.x
    margin = max(6.0, 0.02 * w)

    left_xs = np.linspace(max(4.0, 0.03 * w), max(5.0, lc_x - margin), 12)
    right_xs = np.linspace(min(w - 5.0, rc_x + margin), min(w - 4.0, 0.97 * w), 12)
    smooth = cv2.GaussianBlur(gray.astype(np.float32), (5, 0), sigmaX=1.0, sigmaY=max(0.7, min(1.4, h / 820.0)))
    grad = np.diff(smooth, axis=0)
    abs_grad = np.abs(grad)

    def _sample_side(xs_cand: np.ndarray) -> tuple[list[float], list[float], list[float]]:
        ox, oy, osgn = [], [], []
        for xf in xs_cand:
            xi = int(round(xf))
            if xi < 2 or xi >= w - 2:
                continue
            y_pred = k0 * xi + b0
            y_lo = max(2, int(math.floor(y_pred - band)))
            y_hi = min(h - 3, int(math.ceil(y_pred + band)))
            if y_hi - y_lo < 4:
                continue
            # Skip columns overlapped by drop or needle near the baseline
            if np.mean(excluded[y_lo : y_hi + 1, xi]) > 0.25:
                continue
            strip = abs_grad[y_lo:y_hi, xi]
            j = int(np.argmax(strip))
            pk_mag = float(strip[j])
            if pk_mag < 4.0:
                continue
            yp = y_lo + j
            a, b_v, c_v = float(abs_grad[yp - 1, xi]), float(abs_grad[yp, xi]), float(abs_grad[yp + 1, xi])
            delta = 0.5 * (a - c_v) / min(-0.001, a - 2.0 * b_v + c_v)
            y_sub = yp + 0.5 + float(np.clip(delta, -0.5, 0.5))
            ox.append(float(xi))
            oy.append(y_sub)
            osgn.append(1.0 if grad[yp, xi] >= 0 else -1.0)
        return ox, oy, osgn

    lx, ly, ls = _sample_side(left_xs)
    rx, ry, rs = _sample_side(right_xs)
    if len(lx) < 3 or len(rx) < 3:
        raise LocatorRejected(f"insufficient substrate support outside drop (L={len(lx)}, R={len(rx)})")

    xs_all = np.asarray(lx + rx, dtype=np.float64)
    ys_all = np.asarray(ly + ry, dtype=np.float64)
    s_all = np.asarray(ls + rs, dtype=np.float64)
    # Enforce consistent gradient polarity with majority
    maj_sign = 1.0 if np.sum(s_all > 0) >= np.sum(s_all < 0) else -1.0
    keep = s_all == maj_sign
    if int(np.sum(keep[: len(lx)])) < 3 or int(np.sum(keep[len(lx) :])) < 3:
        raise LocatorRejected("inconsistent substrate gradient polarity across sides")

    k_ref, b_ref, mad_px = _irls_line_fit(xs_all[keep], ys_all[keep])
    if not (math.isfinite(k_ref) and math.isfinite(b_ref)) or abs(k_ref) > 0.36:
        raise LocatorRejected(f"refined baseline slope invalid: {k_ref:.4f}")

    # Check agreement between neural baseline and refined optical baseline at both contacts
    tol_agree = max(3.0, 0.008 * h)
    for tag, x_c in (("left", lc_x), ("right", rc_x)):
        diff_y = abs((k_ref * x_c + b_ref) - (k0 * x_c + b0))
        if diff_y > tol_agree:
            raise LocatorRejected(
                f"neural/optical baseline conflict at {tag} contact: {diff_y:.2f} px > {tol_agree:.2f}"
            )
    return k_ref, b_ref, mad_px


def measure_with_locator(
    frame: np.ndarray,
    locator: DropLocator | None = None,
    plane: tuple[float, float, str, float] | None = None,
    valid_thresh: float = 0.90,
) -> dict[str, Any]:
    """Measure sessile contact angle using ONNX priors + original-res physics + hard fallback.

    * User-provided ``plane`` always bypasses the neural locator.
    * Never passes ``source="onnx"`` to ``precision.measure`` (uses ``"upper_auto"``).
    * Any neural failure/rejection discards ALL neural priors and runs an independent
      pure ``precision.measure(frame, plane=None)``. If that also fails, raises
      ``precision.Unmeasurable`` — never returns neural angles or zeros.
    """
    pr = _import_precision()
    if plane is not None:
        res = pr.measure(frame, plane=plane)
        res["locator"] = "manual"
        res["fallback_reason"] = None
        return res

    valid_prob: float | None = None
    fallback_reason: str | None = None

    if locator is None:
        fallback_reason = "no_locator"
    else:
        try:
            gray = to_gray_u8(frame)
            h, w = gray.shape[:2]
            pred = locator.predict(gray)
            valid_prob = float(pred.valid_prob)
            validate_priors(pred, valid_thresh=valid_thresh)
            k_ref, b_ref, noise_ref = _refine_baseline_original(gray, pred)

            # Critical Astra Section 6.3 invariant: pass "upper_auto", NEVER "onnx"!
            res = pr.measure(gray, plane=(k_ref, b_ref, "upper_auto", noise_ref))

            # Verify 5-gate sessile consistency between physics fit and neural contact priors
            tol_c = max(14.0, 0.05 * w)
            dl = abs(float(res["left"]["x"]) - pred.left_contact.x)
            dr = abs(float(res["right"]["x"]) - pred.right_contact.x)
            if dl > tol_c or dr > tol_c:
                raise LocatorRejected(f"physics/neural contact mismatch (dL={dl:.1f}, dR={dr:.1f} > {tol_c:.1f})")

            # Baseline perturbation sensitivity (+-0.5 px)
            sens_vals = []
            for dy in (-0.5, 0.5):
                try:
                    rp = pr.measure(gray, plane=(k_ref, b_ref + dy, "upper_auto", noise_ref))
                    sens_vals.append(float(rp["avg"]))
                except pr.Unmeasurable:
                    pass
            u_base_deg = 0.5 * abs(sens_vals[1] - sens_vals[0]) if len(sens_vals) == 2 else None

            res["locator"] = "onnx"
            res["valid_prob"] = valid_prob
            res["fallback_reason"] = None
            res["u_baseline_deg"] = u_base_deg
            res["neural_baseline"] = {"k": pred.baseline.k, "b": pred.baseline.b, "mad_px": pred.baseline.mad_px}
            res["neural_contacts"] = {
                "left": [pred.left_contact.x, pred.left_contact.y],
                "right": [pred.right_contact.x, pred.right_contact.y],
            }
            return res
        except (LocatorUnavailable, LocatorRejected, pr.Unmeasurable) as exc:
            fallback_reason = f"{type(exc).__name__}: {exc}"

    # Hard fallback: discard ALL neural priors and run pure independent physics
    res = pr.measure(frame, plane=None)
    res["locator"] = "physics_fallback"
    res["valid_prob"] = valid_prob
    res["fallback_reason"] = fallback_reason
    return res
