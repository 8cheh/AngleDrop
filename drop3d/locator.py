"""Pure NumPy/OpenCV runtime bridge for DropLocator-FPN-1M ONNX models (Stage 2.2).

ZERO PyTorch or ``onnx`` imports — runs inside the lightweight product venv.
Backward compatible with legacy 3-ch/1-val ONNX (v2.0/v2.1) and Stage 2.2
4-ch/5-val ONNX (physical + optical baseline ridges + 4-attr quality head).

Implements:
* Exact pixel-center letterbox preprocessing shared with ``ml/dataset.py``.
* Main connected-component propagation across EVERY downstream operator.
* Separate geometric scales ``W_body``, ``W_contact``, ``H_drop``.
* Operator 1: Multi-scale + blur-robust 50% half-height optical horizon detector,
  un-locked single-side tilted horizon with covariance propagation, signed
  inward/outward reflection cusp detector, and independent flank-termination
  evidence (``E_img``) combined in a conservative anti-hallucination G3 selector.
* Operator 2: Substrate-normal top-down continuous flank tracker with EMA
  velocity prediction, Huber continuity penalty, smudge-ignoring mask soft
  guidance, and strict needle exclusion.
* Physics-aware QC gates G1..G5 (G5-A algorithmic stability vs fixed-circle
  normal perturbation; G5-B propagated angle uncertainty) plus ``hybrid``,
  ``rescue``, and rich non-throwing ``diagnose_frame()``.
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
    """Decoded neural priors or refined operators failed a QC gate."""

    def __init__(self, message: str, stage: str = "S1_VALIDATE") -> None:
        super().__init__(message)
        self.stage = stage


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
    col_span_frac: float = 1.0
    saturated_frac: float = 0.0


@dataclass
class QualityDecode:
    has_drop: float
    extra_drop: float
    drop_clipped: float
    contact_occluded: float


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
    optical_baseline: BaselineDecode | None = None
    quality: QualityDecode | None = None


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

    border_pixels = np.concatenate([resized[0, :], resized[-1, :], resized[:, 0], resized[:, -1]])
    pad_val = float(np.median(border_pixels))
    canvas = np.full((NET_H, NET_W), pad_val, dtype=np.float32)
    canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized.astype(np.float32)

    blob = np.empty((1, 3, NET_H, NET_W), dtype=np.float32)
    blob[0, 0] = canvas / 127.5 - 1.0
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
    sx = meta.new_w / float(meta.orig_w)
    sy = meta.new_h / float(meta.orig_h)
    x_net = (x + 0.5) * sx + meta.pad_x - 0.5
    y_net = (y + 0.5) * sy + meta.pad_y - 0.5
    return (x_net + 0.5) * 0.5 - 0.5, (y_net + 0.5) * 0.5 - 0.5


def hm_to_orig(u: float | np.ndarray, v: float | np.ndarray, meta: LetterboxMeta):
    sx = meta.new_w / float(meta.orig_w)
    sy = meta.new_h / float(meta.orig_h)
    x_net = (u + 0.5) * 2.0 - 0.5
    y_net = (v + 0.5) * 2.0 - 0.5
    return (x_net + 0.5 - meta.pad_x) / sx - 0.5, (y_net + 0.5 - meta.pad_y) / sy - 0.5


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-float(np.clip(x, -60.0, 60.0))))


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
    u0, v0, u1, v1 = active_box
    roi = logits_2d[v0:v1, u0:u1].astype(np.float64)
    flat_probs = _softmax_axis(roi.ravel(), axis=0).reshape(roi.shape)
    pk_r, pk_c = np.unravel_index(int(np.argmax(flat_probs)), flat_probs.shape)
    pv, pu = v0 + pk_r, u0 + pk_c
    peak_prob = float(flat_probs[pk_r, pk_c])

    r0, r1 = max(v0, pv - half_win), min(v1, pv + half_win + 1)
    c0, c1 = max(u0, pu - half_win), min(u1, pu + half_win + 1)
    win = logits_2d[r0:r1, c0:c1].astype(np.float64)
    w_prob = _softmax_axis(win.ravel(), axis=0).reshape(win.shape)
    uu = np.arange(c0, c1, dtype=np.float64)[None, :]
    vv = np.arange(r0, r1, dtype=np.float64)[:, None]
    u_hm = float(np.sum(w_prob * uu))
    v_hm = float(np.sum(w_prob * vv))
    sigma_hm = math.sqrt(max(0.0, float(np.sum(w_prob * ((uu - u_hm) ** 2 + (vv - v_hm) ** 2)))))

    outside = flat_probs.copy()
    outside[r0 - v0 : r1 - v0, c0 - u0 : c1 - u0] = 0.0
    second_ratio = float(np.max(outside)) / max(peak_prob, 1e-12)

    x_orig, y_orig = hm_to_orig(u_hm, v_hm, meta)
    return ContactDecode(
        x=float(x_orig), y=float(y_orig), u_hm=u_hm, v_hm=v_hm,
        sigma_hm=sigma_hm, peak_prob=peak_prob, second_peak_ratio=second_ratio,
    )


def _irls_line_fit(xs: np.ndarray, ys: np.ndarray, iters: int = 5) -> tuple[float, float, float]:
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    if x.size < 4:
        return 0.0, float(np.median(y)) if y.size else 0.0, float("inf")
    M = np.column_stack([x, np.ones_like(x)])
    q = max(1, x.size // 4)
    order = np.argsort(x)
    x_s, y_s = x[order], y[order]
    x1, y1 = float(np.median(x_s[:q])), float(np.median(y_s[:q]))
    x2, y2 = float(np.median(x_s[-q:])), float(np.median(y_s[-q:]))
    k = (y2 - y1) / max(x2 - x1, 1e-6)
    b = y1 - k * x1
    for _ in range(iters):
        res = y - (k * x + b)
        scale = max(0.75, 1.4826 * float(np.median(np.abs(res))))
        sw = np.sqrt(1.0 / np.sqrt(1.0 + (res / (2.0 * scale)) ** 2))
        k_new, b_new = np.linalg.lstsq(M * sw[:, None], y * sw, rcond=None)[0]
        k, b = float(k_new), float(b_new)
    return k, b, float(np.median(np.abs(y - (k * x + b))))


def _line_covariance_centered(xs: np.ndarray, ys: np.ndarray, k: float, b: float, mad: float) -> tuple[float, np.ndarray]:
    """2x2 covariance of ``[b_centered, k]`` around ``x_bar`` scaled by robust variance."""
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    x_bar = float(np.mean(x))
    res = y - (k * x + b)
    scale = max(0.75, 1.4826 * float(np.median(np.abs(res))))
    w = 1.0 / np.sqrt(1.0 + (res / (2.0 * scale)) ** 2)
    dx = x - x_bar
    X = np.column_stack([np.ones_like(dx), dx])
    xtwx = X.T @ (X * w[:, None])
    sigma2 = max(mad * 1.4826, 0.4) ** 2
    try:
        cov = np.linalg.inv(xtwx) * sigma2
    except np.linalg.LinAlgError:
        cov = np.array([[4.0, 0.0], [0.0, 0.01]], dtype=np.float64)
    return x_bar, cov


def _line_sigma_y(opt: dict[str, Any], x: float, sys_sigma: float = 0.25) -> float:
    x_bar = float(opt.get("x_bar", 0.0))
    cov = opt.get("cov_kb")
    if cov is None:
        return max(float(opt.get("mad", 0.5)), 0.35)
    v = np.array([1.0, float(x) - x_bar], dtype=np.float64)
    var = float(max(0.0, v @ np.asarray(cov, dtype=np.float64) @ v)) + sys_sigma * sys_sigma
    return math.sqrt(var)


_RESCUE_POLICIES: dict[str, dict[str, float]] = {
    "standard": {"max_e_extra": 1.2, "max_e_px": 0.80, "max_u_theta": 2.5, "max_win_gap": 2.0},
    "low_quality": {"max_e_extra": 2.0, "max_e_px": 1.20, "max_u_theta": 3.5, "max_win_gap": 3.5},
    "exploratory": {"max_e_extra": 2.8, "max_e_px": 1.60, "max_u_theta": 5.0, "max_win_gap": 5.0},
}


def decode_baseline_ridge(
    base_logits: np.ndarray,
    active_box: tuple[int, int, int, int],
    meta: LetterboxMeta,
    half_win: int = 3,
) -> BaselineDecode:
    u0, v0, u1, v1 = active_box
    roi = base_logits[v0:v1, u0:u1].astype(np.float64)
    probs = _softmax_axis(roi, axis=0)
    col_u = np.arange(u0, u1, dtype=np.float64)
    v_vals = np.empty_like(col_u)
    p_vals = np.empty_like(col_u)
    for idx in range(roi.shape[1]):
        col_p = probs[:, idx]
        pk = int(np.argmax(col_p))
        r0, r1 = max(0, pk - half_win), min(roi.shape[0], pk + half_win + 1)
        wp = _softmax_axis(roi[r0:r1, idx], axis=0)
        v_vals[idx] = float(np.sum(wp * np.arange(v0 + r0, v0 + r1, dtype=np.float64)))
        p_vals[idx] = float(col_p[pk])
    p_thresh = max(0.08, 0.35 * float(np.median(p_vals)))
    keep = p_vals >= p_thresh
    if int(keep.sum()) < 8:
        keep = np.ones_like(keep, dtype=bool)
    unsat = (v_vals > v0 + 2.0) & (v_vals < v1 - 2.0)
    saturated_frac = 1.0 - float(np.mean(unsat)) if unsat.size else 0.0
    keep_fit = keep & unsat
    if int(keep_fit.sum()) < 8:
        return BaselineDecode(
            k=float("nan"), b=float("nan"), n_cols=int(keep_fit.sum()), mad_px=float("inf"),
            col_u=col_u[keep_fit], col_v=v_vals[keep_fit],
            col_span_frac=0.0, saturated_frac=saturated_frac,
        )
    col_span_frac = float(np.ptp(col_u[keep_fit])) / max(1.0, float(u1 - u0)) if int(keep_fit.sum()) >= 2 else 0.0
    xs, ys = hm_to_orig(col_u[keep_fit], v_vals[keep_fit], meta)
    k, b, mad_px = _irls_line_fit(xs, ys)
    return BaselineDecode(
        k=k, b=b, n_cols=int(keep_fit.sum()), mad_px=mad_px,
        col_u=col_u[keep_fit], col_v=v_vals[keep_fit],
        col_span_frac=col_span_frac, saturated_frac=saturated_frac,
    )


def decode_outputs(
    seg_logits: np.ndarray,
    loc_logits: np.ndarray,
    valid_logit: float | np.ndarray,
    meta: LetterboxMeta,
) -> LocatorPrediction:
    if seg_logits.shape != (4, HM_H, HM_W):
        raise LocatorUnavailable(f"unexpected seg_logits shape {seg_logits.shape}")
    if loc_logits.shape not in ((3, HM_H, HM_W), (4, HM_H, HM_W)):
        raise LocatorUnavailable(f"unexpected loc_logits shape {loc_logits.shape}")
    val_arr = np.asarray(valid_logit, dtype=np.float64).ravel()
    if val_arr.size not in (1, 5):
        raise LocatorUnavailable(f"unexpected valid_logit size {val_arr.size}")
    if not (np.all(np.isfinite(seg_logits)) and np.all(np.isfinite(loc_logits)) and np.all(np.isfinite(val_arr))):
        raise LocatorUnavailable("non-finite ONNX outputs")

    seg_probs = _softmax_axis(seg_logits.astype(np.float32), axis=0)
    seg_mask = np.argmax(seg_probs, axis=0).astype(np.uint8)
    box = meta.active_hm_box
    phys_base = decode_baseline_ridge(loc_logits[2], box, meta)
    opt_base = decode_baseline_ridge(loc_logits[3], box, meta) if loc_logits.shape[0] == 4 else None

    v0_val = float(val_arr[0])
    quality = None
    if val_arr.size == 5:
        quality = QualityDecode(
            has_drop=_sigmoid(float(val_arr[1])),
            extra_drop=_sigmoid(float(val_arr[2])),
            drop_clipped=_sigmoid(float(val_arr[3])),
            contact_occluded=_sigmoid(float(val_arr[4])),
        )
    return LocatorPrediction(
        seg_mask=seg_mask,
        seg_probs=seg_probs,
        left_contact=local_soft_argmax_2d(loc_logits[0], box, meta),
        right_contact=local_soft_argmax_2d(loc_logits[1], box, meta),
        baseline=phys_base,
        optical_baseline=opt_base,
        valid_logit=v0_val,
        valid_prob=_sigmoid(v0_val),
        quality=quality,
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
        return decode_outputs(seg_l[0], loc_l[0], np.asarray(val_l, dtype=np.float32).ravel(), meta)


def _extract_components(pred: LocatorPrediction) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]], np.ndarray, np.ndarray]:
    """Upsample semantic masks and isolate the main drop connected component."""
    h, w = pred.meta.orig_h, pred.meta.orig_w
    u0, v0, u1, v1 = pred.meta.active_hm_box
    crop = cv2.resize(pred.seg_mask[v0:v1, u0:u1], (w, h), interpolation=cv2.INTER_NEAREST)
    drop_prob = cv2.resize(pred.seg_probs[1, v0:v1, u0:u1].astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    raw_drop = (crop == 1).astype(np.uint8)
    needle_m = (crop == 3).astype(np.uint8)
    if np.any(needle_m):
        needle_m = cv2.dilate(needle_m, np.ones((7, 7), np.uint8))

    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(raw_drop, connectivity=8)
    if n_labels < 2:
        return crop, raw_drop, [], needle_m, drop_prob
    order = sorted(((int(stats[i, cv2.CC_STAT_AREA]), i) for i in range(1, n_labels)), reverse=True)
    main_id = order[0][1]
    main_drop_m = (labels == main_id).astype(np.uint8)
    secondary = []
    for area, cid in order[1:]:
        x_c = int(stats[cid, cv2.CC_STAT_LEFT])
        y_c = int(stats[cid, cv2.CC_STAT_TOP])
        w_c = int(stats[cid, cv2.CC_STAT_WIDTH])
        h_c = int(stats[cid, cv2.CC_STAT_HEIGHT])
        secondary.append({
            "area": area,
            "bbox": (x_c, y_c, w_c, h_c),
            "fill_ratio": area / float(max(1, w_c * h_c)),
        })
    return crop, main_drop_m, secondary, needle_m, drop_prob


def _upsample_masks(pred: LocatorPrediction) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Backward-compatible helper returning ``(full_mask, main_drop_mask, needle_mask)``."""
    crop, main_drop_m, _sec, needle_m, _prob = _extract_components(pred)
    return crop, main_drop_m, needle_m


def _body_scales(main_drop_mask: np.ndarray, lc_x: float, rc_x: float, k_base: float, b_base: float) -> tuple[float, float, float, float]:
    """Compute separate ``(W_contact, W_body, H_drop, W_ref)`` in substrate-normal coordinates."""
    w_contact = max(16.0, float(rc_x - lc_x))
    ys, xs = np.where(main_drop_mask > 0)
    if ys.size < 16:
        return w_contact, w_contact, max(12.0, 0.5 * w_contact), w_contact
    q = math.hypot(1.0, k_base)
    x0 = 0.5 * (lc_x + rc_x)
    y0 = k_base * x0 + b_base
    t_vals = (ys - (k_base * xs + b_base)) / q
    r_vals = ((xs - x0) + k_base * (ys - y0)) / q
    above = t_vals < 0.0
    if int(np.sum(above)) < 16:
        h_drop = max(12.0, float(np.ptp(t_vals)))
        w_body = max(w_contact, float(np.percentile(r_vals, 98) - np.percentile(r_vals, 2)))
    else:
        t_a = t_vals[above]
        r_a = r_vals[above]
        h_drop = max(12.0, float(-np.percentile(t_a, 1)))
        # Compute 95th-percentile row span across binned normal rows
        t_int = np.rint(t_a).astype(np.int32)
        spans = []
        for rv in np.unique(t_int):
            rs = r_a[t_int == rv]
            if rs.size >= 2:
                spans.append(float(rs.max() - rs.min()))
        w_body = max(w_contact, float(np.percentile(spans, 95))) if spans else w_contact
    return w_contact, w_body, h_drop, max(w_body, w_contact)


# --------------------------------------------------------------------------- #
# Gate G1 + G2: Neural topology, quality attrs & contact peak checks
# --------------------------------------------------------------------------- #
def _is_retracted_tip_residue(
    sec_cc: np.ndarray,
    area_s: int,
    st_sec: np.ndarray,
    area_m: int,
    st_main: np.ndarray,
    needle_bin: np.ndarray,
    roi_mask: np.ndarray,
    h_hm: int,
    w_hm: int,
    v_l_rel: float,
    v_r_rel: float,
) -> bool:
    """Strictly verify a small residual bead hanging from a high retracted needle."""
    if area_s / float(max(1, area_m)) > 0.25:
        return False
    sec_x = int(st_sec[cv2.CC_STAT_LEFT])
    sec_y = int(st_sec[cv2.CC_STAT_TOP])
    sec_w = int(st_sec[cv2.CC_STAT_WIDTH])
    sec_h = int(st_sec[cv2.CC_STAT_HEIGHT])
    sec_bottom = sec_y + sec_h
    main_y_top = int(st_main[cv2.CC_STAT_TOP])
    main_w = int(st_main[cv2.CC_STAT_WIDTH])
    main_h = int(st_main[cv2.CC_STAT_HEIGHT])

    if sec_bottom > 0.35 * h_hm:
        return False
    if main_y_top - sec_bottom < max(0.10 * h_hm, 0.35 * main_h):
        return False
    if sec_bottom >= min(v_l_rel, v_r_rel) - 0.30 * h_hm:
        return False

    if not np.any(needle_bin):
        return False
    needle_dil = cv2.dilate(needle_bin, np.ones((5, 5), np.uint8))
    attached_needle = bool(np.any(sec_cc & (needle_dil > 0)))
    ny0, ny1 = max(0, sec_y - 4), min(h_hm, sec_y + 1)
    nx0, nx1 = max(0, sec_x - 2), min(w_hm, sec_x + sec_w + 2)
    needle_above = bool(ny1 > ny0 and np.any(needle_bin[ny0:ny1, nx0:nx1]))
    if not (attached_needle or needle_above):
        return False

    # Require continuous air gap (zero drop or needle pixels bridging down to main drop)
    gap_y0 = sec_bottom + 2
    gap_y1 = main_y_top - 1
    if gap_y1 <= gap_y0:
        return False
    gx0 = max(0, sec_x - 2)
    gx1 = min(w_hm, sec_x + sec_w + 2)
    gap_patch = roi_mask[gap_y0:gap_y1, gx0:gx1]
    if np.any(gap_patch == 1) or np.any(gap_patch == 3):
        return False
    return True


def validate_priors(
    pred: LocatorPrediction,
    valid_thresh: float = 0.90,
    has_drop_min: float = 0.85,
    max_defect_prob: float = 0.35,
) -> dict[str, Any]:
    meta = pred.meta
    h, w = meta.orig_h, meta.orig_w
    if pred.valid_prob < float(valid_thresh):
        raise LocatorRejected(f"valid_prob {pred.valid_prob:.3f} < {valid_thresh:.3f}", stage="S1_VALIDATE")

    if pred.quality is not None:
        q_attr = pred.quality
        if q_attr.has_drop < has_drop_min:
            raise LocatorRejected(f"quality.has_drop {q_attr.has_drop:.3f} < {has_drop_min:.2f}", stage="S1_VALIDATE")
        if q_attr.drop_clipped > max_defect_prob:
            raise LocatorRejected(f"quality.drop_clipped {q_attr.drop_clipped:.3f} > {max_defect_prob:.2f}", stage="S1_VALIDATE")
        if q_attr.contact_occluded > max_defect_prob:
            raise LocatorRejected(f"quality.contact_occluded {q_attr.contact_occluded:.3f} > {max_defect_prob:.2f}", stage="S1_VALIDATE")

    u0, v0, u1, v1 = meta.active_hm_box
    h_hm, w_hm = v1 - v0, u1 - u0
    roi_mask = pred.seg_mask[v0:v1, u0:u1]
    drop_bin = (roi_mask == 1).astype(np.uint8)
    needle_bin = (roi_mask == 3).astype(np.uint8)
    n_drop = int(drop_bin.sum())
    if n_drop < 12:
        raise LocatorRejected(f"insufficient drop area ({n_drop} hm px)", stage="S1_VALIDATE")

    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(drop_bin, connectivity=8)
    if n_labels < 2:
        raise LocatorRejected("no connected drop component", stage="S1_VALIDATE")
    order = sorted(((int(stats[i, cv2.CC_STAT_AREA]), i) for i in range(1, n_labels)), reverse=True)
    main_area, main_id = order[0]
    main_cc = labels == main_id

    if np.any(main_cc[:, 0]) or np.any(main_cc[:, -1]):
        raise LocatorRejected("drop mask touches left/right frame border", stage="S1_VALIDATE")

    lc, rc = pred.left_contact, pred.right_contact
    v_l_rel = lc.v_hm - v0
    v_r_rel = rc.v_hm - v0

    # Separate real secondary drops / approaching pendants from at most ONE verified retracted-needle residue bead
    main_y_top = int(stats[main_id, cv2.CC_STAT_TOP])
    sec_area_total = 0
    other_secondary_count = 0
    retracted_residue_exempt = False
    for area, cid in order[1:]:
        sec_cc = labels == cid
        if (not retracted_residue_exempt) and _is_retracted_tip_residue(
            sec_cc, area, stats[cid], main_area, stats[main_id],
            needle_bin, roi_mask, h_hm, w_hm, v_l_rel, v_r_rel,
        ):
            retracted_residue_exempt = True
            continue
        sec_area_total += area
        y_c = int(stats[cid, cv2.CC_STAT_TOP])
        w_c = int(stats[cid, cv2.CC_STAT_WIDTH])
        h_c = int(stats[cid, cv2.CC_STAT_HEIGHT])
        fill_r = area / float(max(1, w_c * h_c))
        is_non_noise_sec = (area >= 4 and min(w_c, h_c) >= 2) or area >= 10
        if is_non_noise_sec:
            other_secondary_count += 1
        is_compact_drop = (area >= max(10, int(round(0.12 * main_area)))) and (h_c >= 5) and (fill_r >= 0.42)
        is_pendant_above = (area >= max(10, int(round(0.06 * main_area)))) and (y_c + h_c <= main_y_top + 4)
        if is_compact_drop or is_pendant_above:
            raise LocatorRejected(
                f"secondary drop/pendant detected (area={area}, main={main_area}, fill={fill_r:.2f})",
                stage="S1_VALIDATE",
            )
    if sec_area_total / float(max(1, n_drop)) > 0.35:
        raise LocatorRejected(f"fragmented drop mask (main={main_area / n_drop:.2f})", stage="S1_VALIDATE")

    # Defer quality.extra_drop ONLY when a verified high retracted-needle residue exists and no other secondary remains
    if pred.quality is not None and pred.quality.extra_drop > max_defect_prob:
        if not (retracted_residue_exempt and other_secondary_count == 0 and sec_area_total <= 12):
            raise LocatorRejected(f"quality.extra_drop {pred.quality.extra_drop:.3f} > {max_defect_prob:.2f}", stage="S1_VALIDATE")

    for tag, c in (("left", lc), ("right", rc)):
        if not (1.0 <= c.x <= w - 2.0 and 1.0 <= c.y <= h - 2.0):
            raise LocatorRejected(f"{tag} contact out of safe frame bounds ({c.x:.1f}, {c.y:.1f})", stage="S1_VALIDATE")
        if c.sigma_hm > 2.6:
            raise LocatorRejected(f"{tag} contact heatmap diffuse (sigma={c.sigma_hm:.2f})", stage="S1_VALIDATE")
        if c.second_peak_ratio > 0.70:
            raise LocatorRejected(f"{tag} contact peak ambiguous (ratio={c.second_peak_ratio:.2f})", stage="S1_VALIDATE")

    main_cols = np.where(np.any(main_cc, axis=0))[0]
    w_body_hm = int(main_cols[-1] - main_cols[0] + 1) if main_cols.size else 0
    if rc.x <= lc.x or (rc.x - lc.x) < max(14.0, 0.045 * w) or w_body_hm < 0.10 * w_hm:
        raise LocatorRejected(
            f"invalid contact/body span (contact={rc.x - lc.x:.1f}px, body_hm={w_body_hm}, w={w})",
            stage="S1_VALIDATE",
        )

    for b_tag, b_dec in (("physical", pred.baseline), ("optical", pred.optical_baseline)):
        if b_dec is None:
            continue
        if b_dec.n_cols < 8 or b_dec.col_span_frac < 0.25 or b_dec.saturated_frac > 0.60:
            raise LocatorRejected(
                f"unreliable {b_tag} neural baseline ridge (n={b_dec.n_cols}, span={b_dec.col_span_frac:.2f}, sat={b_dec.saturated_frac:.2f})",
                stage="S1_VALIDATE",
            )
        if not (math.isfinite(b_dec.k) and math.isfinite(b_dec.b)) or abs(b_dec.k) > 0.36:
            raise LocatorRejected(f"invalid {b_tag} neural baseline slope k={b_dec.k:.4f}", stage="S1_VALIDATE")

    k, b = pred.baseline.k, pred.baseline.b
    tol_soft = max(6.0, 0.012 * h)
    tol_hard = max(22.0, 0.05 * h)
    prior_conflict = False
    max_off = 0.0
    for tag, c in (("left", lc), ("right", rc)):
        dist = abs(c.y - (k * c.x + b)) / math.hypot(1.0, k)
        max_off = max(max_off, dist)
        if dist > tol_hard:
            raise LocatorRejected(f"{tag} contact severely off neural baseline by {dist:.2f} px > {tol_hard:.2f}", stage="S1_VALIDATE")
        if dist > tol_soft:
            prior_conflict = True

    return {
        "main_drop_area_hm": main_area,
        "drop_frac_dominant": main_area / float(n_drop),
        "span_px": rc.x - lc.x,
        "W_body_hm": w_body_hm,
        "prior_conflict": prior_conflict,
        "max_contact_off_px": round(float(max_off), 3),
        "retracted_residue_exempt": retracted_residue_exempt,
    }


# --------------------------------------------------------------------------- #
# Operator 1: Multi-scale + half-height optical horizon, cusp & E_img
# --------------------------------------------------------------------------- #
def _detect_polarity(gray: np.ndarray, full_mask: np.ndarray) -> str:
    d_pix = gray[full_mask == 1]
    b_pix = gray[full_mask == 0]
    if d_pix.size < 20 or b_pix.size < 20:
        return "dark"
    return "bright" if float(np.median(d_pix)) > float(np.median(b_pix)) + 15.0 else "dark"


def _strip_edge_multiscale(
    strip: np.ndarray,
    y_lo: int,
    y_hi: int,
    h: int,
    polarity: str,
    y_pred: float | None = None,
) -> tuple[float, float, int, str] | None:
    """Detect optical horizon edge via polarity-locked multi-scale step score or 50% crossing."""
    o1, o2, o3 = max(3, round(h * 0.022)), max(6, round(h * 0.045)), max(9, round(h * 0.068))
    y_lo_c = max(o3 + 2, y_lo)
    y_hi_c = min(h - 12, y_hi)
    if y_hi_c - y_lo_c < 6:
        return None
    expected_sgn = 1.0 if polarity == "bright" else -1.0

    # 1. Polarity-locked multi-scale step scoring + unbiased inflection-peak refinement
    best_sc = -1.0
    best_y = None
    prox_sig = max(14.0, 0.035 * h)
    for sigma_y, span in ((1.0, max(2, round(0.004 * h))), (2.2, max(5, round(0.010 * h))), (4.0, max(10, round(0.020 * h)))):
        hi_s = min(h - span - 2, y_hi_c)
        if hi_s <= y_lo_c + 2:
            continue
        smooth = cv2.GaussianBlur(strip[:, None], (1, 0), 0, sigmaY=sigma_y).ravel()
        grad = np.diff(smooth)
        signed_grad = grad * expected_sgn
        ys = np.arange(y_lo_c, hi_s)
        above = np.median(np.stack([smooth[ys - o1], smooth[ys - o2], smooth[ys - o3]]), axis=0)
        jump = (smooth[ys + span] - above) * expected_sgn
        contrast = np.maximum(0.0, jump)
        scale_mag = np.maximum(0.0, signed_grad[ys]) * math.sqrt(sigma_y)
        prox = np.exp(-0.5 * ((ys - float(y_pred)) / prox_sig) ** 2) if y_pred is not None else 1.0
        score = np.minimum(scale_mag, contrast * 0.55) * prox
        score /= 1.0 + np.abs(smooth[ys - span] - above) / np.maximum(15.0, contrast)
        score = np.where(signed_grad[ys] > 0.0, score, 0.0)
        j = int(np.argmax(score))
        if float(score[j]) > 3.5 and float(contrast[j]) > 14.0:
            if float(score[j]) > best_sc:
                # Refine to unbiased local peak of signed_grad clamped to local edge
                yp0 = int(ys[j])
                lim = min(span, max(2, int(round(sigma_y))))
                p0 = max(1, y_lo_c, yp0 - lim)
                p1 = min(signed_grad.size - 1, hi_s, yp0 + lim + 1)
                yp = p0 + int(np.argmax(signed_grad[p0:p1]))
                a, bv, cv_ = float(signed_grad[yp - 1]), float(signed_grad[yp]), float(signed_grad[yp + 1])
                delta = 0.5 * (a - cv_) / min(-0.001, a - 2.0 * bv + cv_)
                best_y = yp + 0.5 + float(np.clip(delta, -0.5, 0.5))
                best_sc = float(score[j])

    if best_y is not None:
        return best_y, best_sc, int(expected_sgn), "multiscale"

    # 2. Blur-robust 50% half-height crossing fallback (shallow-DOF dark/bright stages)
    up0 = max(0, y_lo_c - max(18, round(0.04 * h)))
    up1 = max(up0 + 4, y_lo_c + 4)
    lo0 = max(y_lo_c + 6, y_hi_c - 6)
    lo1 = min(h, y_hi_c + max(22, round(0.05 * h)))
    if lo1 - lo0 < 4:
        return None
    upper = float(np.percentile(strip[up0:up1], 80 if polarity == "dark" else 20))
    lower = float(np.percentile(strip[lo0:lo1], 20 if polarity == "dark" else 80))
    amp = (lower - upper) * expected_sgn
    bg_diff = np.diff(strip[up0:up1])
    sig_strip = 1.4826 * float(np.median(np.abs(bg_diff - np.median(bg_diff)))) / math.sqrt(2.0) if bg_diff.size >= 4 else 1.5
    if amp < 24.0 and not (amp >= 10.0 and amp / max(sig_strip, 1.0) >= 5.0):
        return None

    smooth_b = cv2.GaussianBlur(strip[:, None], (1, 0), 0, sigmaY=5.0).ravel()
    seg = smooth_b[y_lo_c : y_hi_c + 1]
    mid = 0.5 * (upper + lower)
    if expected_sgn < 0:
        cross = np.where((seg[:-1] >= mid) & (seg[1:] < mid))[0]
    else:
        cross = np.where((seg[:-1] <= mid) & (seg[1:] > mid))[0]
    if cross.size == 0:
        return None
    grad_b = np.diff(smooth_b)[y_lo_c : y_hi_c] * expected_sgn
    j_broad = int(np.argmax(grad_b))
    y_broad = y_lo_c + j_broad + 0.5
    ref_y = 0.5 * (y_broad + float(y_pred)) if y_pred is not None else y_broad
    k_idx = int(cross[int(np.argmin(np.abs((y_lo_c + cross) - ref_y)))])
    v0_i, v1_i = float(seg[k_idx]), float(seg[k_idx + 1])
    denom = v1_i - v0_i
    frac = 0.5 if abs(denom) < 1e-6 else float(np.clip((mid - v0_i) / denom, 0.0, 1.0))
    y_half = y_lo_c + k_idx + frac
    if abs(y_half - y_broad) > 8.0:
        return None
    return y_half, float(amp * 0.15), int(expected_sgn), "half_height"


def _fit_consensus_line(
    xa: np.ndarray,
    ya: np.ndarray,
    la: np.ndarray,
    h: int,
    w: int,
    k_ref: float,
    x_l: float,
    x_r: float,
    allow_single_side: bool = True,
    k_contact: float | None = None,
) -> dict[str, Any] | None:
    """Consensus line fitter: bilateral first, then un-locked single-side tilted IRLS."""
    nL_all, nR_all = int(np.sum(la)), int(np.sum(~la))
    tol_in = max(1.8, 0.004 * h)

    if nL_all >= 3 and nR_all >= 3:
        best_mask = None
        best_score = -1
        idx_l = np.where(la)[0]
        idx_r = np.where(~la)[0]
        for il in idx_l:
            for ir in idx_r:
                dx = xa[ir] - xa[il]
                if dx < 10.0:
                    continue
                kk = (ya[ir] - ya[il]) / dx
                if abs(kk) > 0.36:
                    continue
                res = np.abs(ya - (ya[il] + kk * (xa - xa[il])))
                m = res < tol_in
                nl_m, nr_m = int(np.sum(m & la)), int(np.sum(m & ~la))
                if nl_m >= 3 and nr_m >= 3:
                    sc = nl_m + nr_m + min(nl_m, nr_m)
                    if sc > best_score:
                        best_score = sc
                        best_mask = m
        if best_mask is not None:
            xm, ym = xa[best_mask], ya[best_mask]
            k_opt, b_opt, mad_opt = _irls_line_fit(xm, ym)
            if math.isfinite(k_opt) and math.isfinite(b_opt) and abs(k_opt) <= 0.36 and mad_opt <= 2.2:
                x_bar, cov = _line_covariance_centered(xm, ym, k_opt, b_opt, mad_opt)
                opt_d = {
                    "k": float(k_opt), "b": float(b_opt), "mad": float(mad_opt),
                    "mode": "bilateral",
                    "n_left": int(np.sum(best_mask & la)),
                    "n_right": int(np.sum(best_mask & ~la)),
                    "x_bar": x_bar, "cov_kb": cov,
                }
                opt_d["sigma_y_l"] = _line_sigma_y(opt_d, x_l)
                opt_d["sigma_y_r"] = _line_sigma_y(opt_d, x_r)
                return opt_d

    if not allow_single_side:
        return None

    # Un-locked single-side tilted horizon (Astra 4.3: DO NOT overwrite k_img with k_nn!)
    c_span = max(20.0, x_r - x_l)
    tol_s = max(1.6, 0.0038 * h)
    k_c = k_contact if k_contact is not None else k_ref
    for is_left_flag, side_mask in ((True, la), (False, ~la)):
        n_s = int(np.sum(side_mask))
        if n_s < 6:
            continue
        xs_s, ys_s = xa[side_mask], ya[side_mask]
        if float(np.ptp(xs_s)) < 0.10 * w:
            continue
        # Pairwise line-segment consensus (rejects foreground stage lips/protrusions)
        best_m = None
        best_n = 0
        best_span = 0.0
        for i in range(n_s):
            for j in range(i + 1, n_s):
                dx = xs_s[j] - xs_s[i]
                if abs(dx) < 12.0:
                    continue
                kk = (ys_s[j] - ys_s[i]) / dx
                if abs(kk) > 0.34:
                    continue
                m = np.abs(ys_s - (ys_s[i] + kk * (xs_s - xs_s[i]))) < tol_s
                nm = int(np.sum(m))
                sp = float(np.ptp(xs_s[m])) if nm >= 2 else 0.0
                if nm >= 6 and sp >= 0.09 * w:
                    if (nm, sp) > (best_n, best_span):
                        best_n = nm
                        best_span = sp
                        best_m = m
        if best_m is None:
            continue
        xm, ym = xs_s[best_m], ys_s[best_m]
        k_img, b_img, mad_img = _irls_line_fit(xm, ym)
        if not (math.isfinite(k_img) and math.isfinite(b_img)) or abs(k_img) > 0.34 or mad_img > 1.8:
            continue
        # Agree with either contact-chord slope or neural slope
        tol_k_px = max(10.0, 0.025 * h)
        if abs(k_img - k_c) * c_span > tol_k_px and abs(k_img - k_ref) * c_span > tol_k_px:
            continue
        x_bar, cov = _line_covariance_centered(xm, ym, k_img, b_img, mad_img)
        opt_d = {
            "k": float(k_img), "b": float(b_img), "mad": float(mad_img),
            "mode": "single_side",
            "n_left": int(best_n) if is_left_flag else 0,
            "n_right": 0 if is_left_flag else int(best_n),
            "x_bar": x_bar, "cov_kb": cov,
        }
        sig_l = _line_sigma_y(opt_d, x_l)
        sig_r = _line_sigma_y(opt_d, x_r)
        opt_d["sigma_y_l"] = sig_l
        opt_d["sigma_y_r"] = sig_r
        if max(sig_l, sig_r) <= 4.0:
            return opt_d
    return None


def _refine_optical_horizon(
    gray: np.ndarray,
    pred: LocatorPrediction,
    main_drop_mask: np.ndarray,
    needle_mask: np.ndarray,
    polarity: str | None = None,
) -> dict[str, Any] | None:
    """Estimate optical substrate horizon ``O_img`` outside ``main_drop_mask``."""
    h, w = gray.shape[:2]
    search_line = pred.optical_baseline if pred.optical_baseline is not None else pred.baseline
    k0, b0 = search_line.k, search_line.b
    if polarity is None:
        polarity = _detect_polarity(gray, cv2.resize(pred.seg_mask, (w, h), interpolation=cv2.INTER_NEAREST))

    d_cols = np.where(np.any(main_drop_mask > 0, axis=0))[0]
    if d_cols.size == 0:
        excl_l = int(max(0, pred.left_contact.x - 10))
        excl_r = int(min(w - 1, pred.right_contact.x + 10))
    else:
        margin = max(6, int(round(0.02 * w)))
        excl_l = max(0, int(d_cols[0]) - margin)
        excl_r = min(w - 1, int(d_cols[-1]) + margin)

    r_strip = max(1, int(round(w / 225.0)))
    xs_l = np.rint(np.linspace(max(r_strip + 2, 0.03 * w), excl_l - r_strip - 2, 14)).astype(int) if excl_l > 0.06 * w else np.array([], dtype=int)
    xs_r = np.rint(np.linspace(excl_r + r_strip + 2, min(w - r_strip - 3, 0.97 * w), 14)).astype(int) if (w - excl_r) > 0.06 * w else np.array([], dtype=int)
    xs_l = np.unique(xs_l[(xs_l >= r_strip + 1) & (xs_l < excl_l)])
    xs_r = np.unique(xs_r[(xs_r > excl_r) & (xs_r < w - r_strip - 1)])
    xs = np.concatenate([xs_l, xs_r])
    n_left_cand = int(xs_l.size)
    if xs.size < 4:
        return None

    gf = gray.astype(np.float32)
    has_opt_head = pred.optical_baseline is not None
    if has_opt_head:
        win_up = max(20.0, 0.05 * h)
        win_dn = max(20.0, 0.05 * h)
    else:
        win_up = max(32.0, 0.075 * h)
        win_dn = max(20.0, 0.045 * h)
    ox, oy, osgn, ois_left, odet = [], [], [], [], []
    for idx, xi in enumerate(xs):
        y_pred = k0 * float(xi) + b0
        y_lo = max(12, int(math.floor(y_pred - win_up)))
        y_hi = min(h - 6, int(math.ceil(y_pred + win_dn)))
        if y_hi - y_lo < 8:
            continue
        if np.any(needle_mask[y_lo : y_hi + 1, max(0, xi - r_strip) : min(w, xi + r_strip + 1)]):
            continue
        strip = gf[:, xi - r_strip : xi + r_strip + 1].mean(axis=1)
        hit = _strip_edge_multiscale(strip, y_lo, y_hi, h, polarity, y_pred=(y_pred if has_opt_head else None))
        if hit is None:
            continue
        yy, _sc, sgn, det_kind = hit
        ox.append(float(xi))
        oy.append(float(yy))
        osgn.append(float(sgn))
        ois_left.append(idx < n_left_cand)
        odet.append(det_kind)

    if len(ox) < 4:
        return None
    xa = np.asarray(ox, dtype=np.float64)
    ya = np.asarray(oy, dtype=np.float64)
    sa = np.asarray(osgn, dtype=np.float64)
    la = np.asarray(ois_left, dtype=bool)
    maj = 1.0 if np.sum(sa > 0) >= np.sum(sa < 0) else -1.0
    keep = sa == maj
    xa, ya, la = xa[keep], ya[keep], la[keep]
    if xa.size < 4:
        return None

    k_contact = (pred.right_contact.y - pred.left_contact.y) / max(1.0, pred.right_contact.x - pred.left_contact.x)
    res = _fit_consensus_line(
        xa, ya, la, h, w,
        k_ref=pred.baseline.k,
        x_l=pred.left_contact.x,
        x_r=pred.right_contact.x,
        allow_single_side=True,
        k_contact=k_contact,
    )
    if res is not None:
        res["detector"] = "mixed" if len(set(odet)) > 1 else odet[0]
    return res


def _rotated_grid(
    gray_proc: np.ndarray,
    main_drop_mask: np.ndarray,
    needle_mask: np.ndarray,
    k_base: float,
    b_base: float,
    x0: float,
    t_min: int,
    t_max: int,
    r_half: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample image and neural masks into substrate-normal ``(t, r)`` coordinates."""
    h, w = gray_proc.shape[:2]
    q = math.hypot(1.0, k_base)
    y0 = k_base * x0 + b_base
    t_vals = np.arange(t_min, t_max + 1, dtype=np.float32)
    r_vals = np.arange(-r_half, r_half + 1, dtype=np.float32)
    map_x = (x0 + r_vals[None, :] / q - t_vals[:, None] * (k_base / q)).astype(np.float32)
    map_y = (y0 + r_vals[None, :] * (k_base / q) + t_vals[:, None] / q).astype(np.float32)
    in_bounds = (map_x >= 1.0) & (map_x <= w - 2.0) & (map_y >= 1.0) & (map_y <= h - 2.0)

    smooth = cv2.GaussianBlur(gray_proc.astype(np.float32), (3, 3), 0.8)
    im_rot = cv2.remap(smooth, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    drop_rot = cv2.remap(main_drop_mask, map_x, map_y, interpolation=cv2.INTER_NEAREST, borderValue=0)
    needle_rot = cv2.remap(needle_mask, map_x, map_y, interpolation=cv2.INTER_NEAREST, borderValue=0)
    return im_rot, drop_rot, needle_rot, in_bounds, t_vals, r_vals


def _huber(x: np.ndarray, delta: float = 2.5) -> np.ndarray:
    ax = np.abs(x)
    return np.where(ax <= delta, 0.5 * ax * ax / delta, ax - 0.5 * delta)


def _subpixel_log_peak(gr_row: np.ndarray, pk: int, sign: int) -> tuple[float, float] | None:
    if pk <= 1 or pk >= gr_row.size - 1:
        return None
    w3 = np.array([gr_row[pk - 1], gr_row[pk], gr_row[pk + 1]], dtype=np.float64) * sign
    w3 = np.maximum(0.0, w3)
    if w3[1] <= 0.5:
        return None
    a, v, c_v = np.log(np.maximum(w3, 0.05))
    off = float(np.clip(0.5 * (a - c_v) / min(a - 2.0 * v + c_v, -0.01), -0.5, 0.5))
    return off, float(w3[1]) * 0.5


def _extract_flanks_tracked(
    im_rot: np.ndarray,
    drop_rot: np.ndarray,
    needle_rot: np.ndarray,
    in_bounds: np.ndarray,
    t_vals: np.ndarray,
    r_vals: np.ndarray,
    w_ref: float,
    h_drop: float,
    allow_below_baseline: bool = False,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Top-down continuous flank tracker anchored in clean mid-upper zone."""
    n_t, n_r = im_rot.shape
    r0_idx = int(np.searchsorted(r_vals, 0.0))
    gr = im_rot[:, 2:] - im_rot[:, :-2]  # cols 1..n_r-2
    seed_band = max(6, int(round(0.08 * w_ref)))
    t_seed_lo = -0.72 * max(16.0, h_drop)
    t_seed_hi = -0.22 * max(16.0, h_drop)
    traces = []

    for sign in (-1, 1):
        r_pos = np.zeros(n_t, dtype=np.float64)
        power = np.zeros(n_t, dtype=np.float64)

        # Stage A: find clean 5-row contiguous seed inside mid-upper body
        cand_rows: dict[int, tuple[float, float]] = {}
        for i in range(n_t):
            tc = float(t_vals[i])
            if tc < t_seed_lo or tc > t_seed_hi:
                continue
            row_d = drop_rot[i]
            if sign == -1:
                hits = np.where(row_d[: max(1, r0_idx + int(0.15 * w_ref))] > 0)[0]
                m_idx = int(hits[0]) if hits.size else -1
            else:
                st_r = max(0, r0_idx - int(0.15 * w_ref))
                hits = np.where(row_d[st_r:] > 0)[0]
                m_idx = int(st_r + hits[-1]) if hits.size else -1
            if m_idx < 0:
                continue
            if np.any(needle_rot[i, max(0, m_idx - 6) : min(n_r, m_idx + 7)] > 0):
                continue
            c0 = max(2, m_idx - seed_band)
            c1 = min(n_r - 2, m_idx + seed_band + 1)
            if c1 - c0 < 3:
                continue
            rg = gr[i, c0 - 1 : c1 - 1] * sign
            vc = in_bounds[i, c0:c1]
            if not np.any(vc):
                continue
            rg = np.where(vc, rg, -1e9)
            pk = c0 + int(np.argmax(rg))
            if not in_bounds[i, pk]:
                continue
            sp = _subpixel_log_peak(gr[i], pk - 1, sign)
            if sp is not None and sp[1] >= 1.5:
                cand_rows[i] = (float(r_vals[pk]) + sp[0], sp[1])

        best_run: list[int] = []
        best_score = -1.0
        sorted_i = sorted(cand_rows.keys())
        cur_run: list[int] = []
        for idx_i in sorted_i:
            if not cur_run:
                cur_run = [idx_i]
            elif idx_i == cur_run[-1] + 1 and abs(cand_rows[idx_i][0] - cand_rows[cur_run[-1]][0]) < 1.8:
                cur_run.append(idx_i)
            else:
                if len(cur_run) >= 5:
                    sc = len(cur_run) * float(np.median([cand_rows[j][1] for j in cur_run]))
                    if sc > best_score:
                        best_score = sc
                        best_run = cur_run
                cur_run = [idx_i]
        if len(cur_run) >= 5:
            sc = len(cur_run) * float(np.median([cand_rows[j][1] for j in cur_run]))
            if sc > best_score:
                best_run = cur_run

        if not best_run:
            traces.append((r_pos, power, t_vals.astype(np.float64)))
            continue

        # Initialize seed rows and EMA velocity
        for j in best_run:
            r_val, p_val = cand_rows[j]
            r_pos[j] = sign * r_val
            power[j] = p_val
        p_seed = max(4.0, float(np.median([cand_rows[j][1] for j in best_run])))

        def _row_mask_edge(row_i: int) -> float | None:
            row_d = drop_rot[row_i]
            if sign == -1:
                hits = np.where(row_d[: max(1, r0_idx + int(0.15 * w_ref))] > 0)[0]
                return float(r_vals[hits[0]]) if hits.size else None
            st_r = max(0, r0_idx - int(0.15 * w_ref))
            hits = np.where(row_d[st_r:] > 0)[0]
            return float(r_vals[st_r + hits[-1]]) if hits.size else None

        def _track_dir(start_i: int, end_i: int, step: int, v_init: float) -> None:
            r_prev = cand_rows[start_i][0]
            v_ema = float(np.clip(v_init, -5.5, 5.5))
            miss = 0
            for i in range(start_i + step, end_i, step):
                tc = float(t_vals[i])
                if (not allow_below_baseline) and step > 0 and tc >= 0.0:
                    break
                if step < 0 and tc < -0.85 * max(24.0, h_drop):
                    break
                r_hat = r_prev + v_ema
                band = max(4, min(9, int(round(3.5 + 1.2 * abs(v_ema)))))
                c_ctr = int(np.searchsorted(r_vals, r_hat))
                c0 = max(2, c_ctr - band)
                c1 = min(n_r - 2, c_ctr + band + 1)
                if c1 - c0 < 3:
                    break
                cols = np.arange(c0, c1)
                r_cands = r_vals[cols].astype(np.float64)
                vc = in_bounds[i, c0:c1] & (needle_rot[i, c0:c1] == 0)
                if not np.any(vc):
                    miss += 1
                    if miss > 2:
                        break
                    r_prev = r_hat
                    continue

                g_signed = gr[i, c0 - 1 : c1 - 1].astype(np.float64) * sign
                cost = (g_signed / max(p_seed * 0.25, 4.0)) - 0.35 * _huber(r_cands - r_hat, 2.5)
                r_mask = _row_mask_edge(i)
                # Soft mask guidance ONLY when mask row isn't smudge-hijacked (>15 px away)
                if r_mask is not None and abs(r_mask - r_hat) <= 15.0:
                    cost -= 0.12 * np.minimum(np.abs(r_cands - r_mask), 12.0)
                cost = np.where(vc & (g_signed > 0.5), cost, -1e9)
                pk_rel = int(np.argmax(cost))
                if cost[pk_rel] <= -1e8:
                    miss += 1
                    if miss > 2:
                        break
                    r_prev = r_hat
                    continue
                pk = c0 + pk_rel
                sp = _subpixel_log_peak(gr[i], pk - 1, sign)
                if sp is None:
                    miss += 1
                    if miss > 2:
                        break
                    r_prev = r_hat
                    continue
                r_new = float(r_vals[pk]) + sp[0]
                max_jump = max(5.0, 1.8 * abs(v_ema) + 3.0)
                if abs(r_new - r_hat) > max_jump:
                    miss += 1
                    if miss > 2:
                        break
                    r_prev = r_hat
                    continue
                # Stop tracking upward if hitting needle shoulder
                if step < 0 and np.any(needle_rot[i, max(0, pk - 5) : min(n_r, pk + 6)] > 0):
                    break
                r_pos[i] = sign * r_new
                power[i] = sp[1]
                v_new = (r_new - r_prev)
                v_ema = float(np.clip(0.65 * v_ema + 0.35 * v_new, -5.5, 5.5))
                r_prev = r_new
                miss = 0

        # Estimate initial slope from seed run
        r_s = np.array([cand_rows[j][0] for j in best_run], dtype=np.float64)
        v_dn = float(np.median(np.diff(r_s))) if r_s.size >= 2 else 0.0
        _track_dir(best_run[-1], n_t, 1, v_dn)
        _track_dir(best_run[0], -1, -1, -v_dn)
        traces.append((r_pos, power, t_vals.astype(np.float64)))

    return traces


def _extract_flanks_from_grid(
    im_rot: np.ndarray,
    drop_rot: np.ndarray,
    needle_rot: np.ndarray,
    in_bounds: np.ndarray,
    t_vals: np.ndarray,
    r_vals: np.ndarray,
    width: float,
    allow_below_baseline: bool = False,
    r_anchor_lr: tuple[float, float] | None = None,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Backward-compatible wrapper delegating to continuous top-down tracker."""
    _ = r_anchor_lr
    ys = np.where(np.any(drop_rot > 0, axis=1))[0]
    h_est = float(max(20.0, -t_vals[ys[0]])) if ys.size else max(24.0, 0.5 * width)
    return _extract_flanks_tracked(im_rot, drop_rot, needle_rot, in_bounds, t_vals, r_vals, width, h_est, allow_below_baseline)


def _cusp_junction(
    traces: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    h: int,
) -> tuple[float, float, float, float, bool, bool, str]:
    """Signed inward/outward reflection cusp detector (no negative*negative bug!)."""
    r = max(4, round(0.014 * h))
    grid = np.arange(-round(0.055 * h), round(0.055 * h) + 1, dtype=np.float64)
    in_scores, out_scores = [], []
    in_dy, out_dy = [], []
    for r_pos, p, t_vals in traces:
        mid = np.arange(r, len(r_pos) - r)
        mid = mid[np.abs(t_vals[mid]) < 0.065 * h]
        if len(mid) < 3:
            return 0.0, 0.0, 0.0, 0.0, False, False, "none"
        prev = r_pos[mid] - r_pos[mid - r]
        nxt = r_pos[mid] - r_pos[mid + r]
        support = cv2.erode(p.astype(np.float32)[:, None], np.ones((2 * r + 1, 1), np.uint8)).ravel()[mid]
        jump = cv2.dilate(np.abs(np.gradient(r_pos)).astype(np.float32)[:, None], np.ones((2 * r + 1, 1), np.uint8)).ravel()[mid]
        # Positive inward turn (prev < 0 & nxt < 0) vs outward turn (prev > 0 & nxt > 0)
        # Allow faint mirror reflections against dark/blurred substrates (support down to 0.25)
        wt = np.clip((support - 0.25) / 3.0, 0.0, 1.0) * (jump < 6.0)
        sc_in = np.where((prev < 0) & (nxt < 0), np.minimum(np.abs(prev), np.abs(nxt)), 0.0) * wt
        sc_out = np.where((prev > 0) & (nxt > 0), np.minimum(np.abs(prev), np.abs(nxt)), 0.0) * wt

        order = np.argsort(t_vals[mid])
        t_ord = t_vals[mid][order]
        si = np.convolve(np.interp(grid, t_ord, sc_in[order], left=0.0, right=0.0), [0.10, 0.23, 0.34, 0.23, 0.10], mode="same")
        so = np.convolve(np.interp(grid, t_ord, sc_out[order], left=0.0, right=0.0), [0.10, 0.23, 0.34, 0.23, 0.10], mode="same")
        in_scores.append(si)
        out_scores.append(so)
        in_dy.append(float(grid[int(np.argmax(si))]))
        out_dy.append(float(grid[int(np.argmax(so))]))

    gauss_prior = np.exp(-0.5 * (grid / (0.038 * h)) ** 2)
    j_in_arr = np.sqrt(np.maximum(0.0, in_scores[0] * in_scores[1])) * gauss_prior
    j_out_arr = np.sqrt(np.maximum(0.0, out_scores[0] * out_scores[1])) * gauss_prior
    ji, jo = int(np.argmax(j_in_arr)), int(np.argmax(j_out_arr))
    if float(j_in_arr[ji]) >= float(j_out_arr[jo]):
        joint, j, kind, indiv = j_in_arr, ji, "inward", in_dy
    else:
        joint, j, kind, indiv = j_out_arr, jo, "outward", out_dy

    strength = float(joint[j])
    if strength < 0.06:
        return 0.0, strength, indiv[0], indiv[1], False, False, "none"
    m = np.abs(grid - grid[j]) <= max(2.0, r // 2)
    off = float(np.average(grid[m], weights=joint[m]))

    has_mirror = []
    for _r_pos, p, t_vals in traces:
        below = (t_vals > off + 2.0) & (t_vals <= off + max(7.0, 0.025 * h))
        has_mirror.append(int(np.sum(p[below] > 0.35)) >= 4)
    return off, strength, indiv[0], indiv[1], has_mirror[0], has_mirror[1], kind


def _detect_flank_termination(
    im_rot: np.ndarray,
    drop_rot: np.ndarray,
    needle_rot: np.ndarray,
    traces: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    opt: dict[str, Any] | None,
    k_ref: float,
    b_ref: float,
    x0: float,
    r_vals: np.ndarray,
    t_vals: np.ndarray,
    h_drop: float,
) -> dict[str, Any] | None:
    """Reflection-safe ``E_img`` flank-termination evidence below optical horizon ``O_img``.

    Requires strong pre-termination normal gradient, sharp sustained step-down
    (never flat weak reflection), continuous support from ``O_img`` to ``d_E``,
    and tight bilateral symmetry (``|dE_L - dE_R| <= 1.25 px``).
    """
    if opt is None:
        return None
    pr = _import_precision()
    q_ref = math.hypot(1.0, k_ref)
    t_ends = []
    n_t, n_r = im_rot.shape
    gr = np.zeros_like(im_rot, dtype=np.float64)
    gt = np.zeros_like(im_rot, dtype=np.float64)
    gr[:, 1:-1] = 0.5 * (im_rot[:, 2:].astype(np.float64) - im_rot[:, :-2].astype(np.float64))
    gt[1:-1, :] = 0.5 * (im_rot[2:, :].astype(np.float64) - im_rot[:-2, :].astype(np.float64))

    bg_m = (drop_rot == 0) & (needle_rot == 0) & (t_vals[:, None] < -4.0)
    if int(np.sum(bg_m)) >= 64:
        sigma_bg = max(0.35, 1.4826 * 0.5 * (float(np.median(np.abs(gr[bg_m]))) + float(np.median(np.abs(gt[bg_m])))))
    else:
        sigma_bg = 1.5

    for sign, (r_pos, pwr, t_arr) in zip((-1, 1), traces):
        valid = (t_arr <= -0.22 * max(16.0, h_drop)) & (t_arr >= -0.72 * max(16.0, h_drop)) & (pwr > 2.0)
        ids = np.flatnonzero(valid)
        if ids.size < 10:
            return None
        try:
            _th, _c, _rms, model = pr._arc(t_arr[ids], r_pos[ids], np.clip(np.sqrt(pwr[ids] / 30.0), 0.3, 1.0))  # noqa: SLF001
        except Exception:
            return None
        if model is None:
            return None
        rc, tc, R = model
        x_side = x0 + sign * float(np.median(r_pos[ids])) / q_ref
        y_opt = opt["k"] * x_side + opt["b"]
        y_ref = k_ref * x_side + b_ref
        t_opt = (y_opt - y_ref) / q_ref

        # Upper-flank reference signed outward normal gradient
        g_up = []
        for idx_u in ids:
            tp_u = float(t_arr[idx_u])
            rad_u = R * R - (tp_u - tc) ** 2
            if rad_u <= 1.0:
                continue
            rp_u = sign * (rc + math.sqrt(rad_u))
            v_u = -sign * (tp_u - tc) / math.sqrt(rad_u)
            nq = math.hypot(1.0, v_u)
            nt_u, nr_u = sign * (-v_u) / nq, sign / nq
            ri = int(np.searchsorted(t_vals, tp_u))
            ci = int(np.searchsorted(r_vals, rp_u))
            if 1 <= ri < n_t - 1 and 2 <= ci < n_r - 2:
                loc_gn = gr[ri, max(1, ci - 2) : min(n_r - 1, ci + 3)] * nr_u + gt[ri, max(1, ci - 2) : min(n_r - 1, ci + 3)] * nt_u
                if loc_gn.size:
                    g_up.append(float(np.max(loc_gn)))
        if len(g_up) < 6:
            return None
        g_ref = float(np.median(g_up))
        if g_ref < 4.0 * max(sigma_bg, 0.5):
            return None

        t_probe = np.arange(math.floor(t_opt - 2.0), math.ceil(t_opt + 22.0) + 1, dtype=np.float64)
        g_prof = []
        t_prof = []
        for tp in t_probe:
            rad = R * R - (tp - tc) ** 2
            if rad <= 1.0:
                break
            rp = sign * (rc + math.sqrt(rad))
            v_p = -sign * (tp - tc) / math.sqrt(rad)
            nq = math.hypot(1.0, v_p)
            nt_p, nr_p = sign * (-v_p) / nq, sign / nq
            ri = int(np.searchsorted(t_vals, tp))
            ci = int(np.searchsorted(r_vals, rp))
            if not (1 <= ri < n_t - 1 and 2 <= ci < n_r - 2):
                break
            loc_gn = gr[ri, max(1, ci - 2) : min(n_r - 1, ci + 3)] * nr_p + gt[ri, max(1, ci - 2) : min(n_r - 1, ci + 3)] * nt_p
            if loc_gn.size == 0:
                break
            g_prof.append(float(np.max(loc_gn)))
            t_prof.append(float(tp))
        if len(g_prof) < 10:
            return None
        ga = np.asarray(g_prof, dtype=np.float64)
        ta = np.asarray(t_prof, dtype=np.float64)

        found = None
        for idx in range(3, len(ga) - 4):
            d_e = float(ta[idx])
            if d_e < t_opt + 2.0:
                continue
            g_pre = float(np.median(ga[idx - 3 : idx]))
            g_post = float(np.median(ga[idx : idx + 4]))
            z_pre = g_pre / max(sigma_bg, 0.5)
            ratio = g_pre / max(g_post, 2.0 * sigma_bg, 1.0)
            if g_pre >= 0.55 * g_ref and g_post <= 0.30 * g_ref and ratio >= 2.0 and z_pre >= 4.0:
                # Continuous flank support between O_img and d_E (rejects weak reflections)
                span_m = (ta >= t_opt) & (ta < d_e - 0.5)
                if int(np.sum(span_m)) >= 2 and float(np.mean(ga[span_m] >= 0.45 * g_ref)) >= 0.70:
                    found = d_e
                    break
        if found is None:
            return None
        t_ends.append(found - t_opt)

    if len(t_ends) != 2 or abs(t_ends[0] - t_ends[1]) > 1.25:
        return None
    drop_off = 0.5 * (t_ends[0] + t_ends[1])
    if not (2.0 <= drop_off <= 22.0):
        return None
    return {"offset_below_opt_px": float(drop_off), "lr_offsets": [round(t_ends[0], 2), round(t_ends[1], 2)]}


def _estimate_init_sensitivity(traces: list[tuple[np.ndarray, np.ndarray, np.ndarray]], h_drop: float) -> tuple[float | None, float | None]:
    """Quick mid-upper arc fit for high-angle / high-sensitivity baseline guard."""
    pr = _import_precision()
    thetas, sens = [], []
    for r_pos, pwr, t_arr in traces:
        valid = (t_arr <= -0.18 * max(16.0, h_drop)) & (t_arr >= -0.78 * max(16.0, h_drop)) & (pwr > 2.0)
        ids = np.flatnonzero(valid)
        if ids.size < 8:
            continue
        try:
            th, _c, _rms, model = pr._arc(t_arr[ids], r_pos[ids], np.clip(np.sqrt(pwr[ids] / 30.0), 0.3, 1.0))  # noqa: SLF001
        except Exception:
            continue
        if model is None:
            continue
        _rc, _tc, R = model
        s_th = max(0.08, math.sin(math.radians(min(max(float(th), 5.0), 175.0))))
        thetas.append(float(th))
        sens.append(math.degrees(1.0 / max(1.0, R * s_th)))
    if not thetas:
        return None, None
    return float(max(thetas)), float(max(sens))


def _select_dual_hypothesis_baseline(
    gray_proc: np.ndarray,
    gray_orig: np.ndarray,
    pred: LocatorPrediction,
    main_drop_mask: np.ndarray,
    needle_mask: np.ndarray,
    polarity: str,
    prior_conflict: bool = False,
) -> tuple[float, float, float, str, dict[str, Any]]:
    """Conservative G3 baseline selector combining ``O_img``, ``C_img``, hardened ``E_img``, and ``P_delta``."""
    h, w = gray_orig.shape[:2]
    k_nn, b_nn = pred.baseline.k, pred.baseline.b
    x_l, x_r = pred.left_contact.x, pred.right_contact.x
    y_l, y_r = pred.left_contact.y, pred.right_contact.y
    x0 = 0.5 * (x_l + x_r)
    w_contact, w_body, h_drop, w_ref = _body_scales(main_drop_mask, x_l, x_r, k_nn, b_nn)

    opt = _refine_optical_horizon(gray_orig, pred, main_drop_mask, needle_mask, polarity=polarity)
    if opt is not None:
        d_l = (k_nn * x_l + b_nn) - (opt["k"] * x_l + opt["b"])
        d_r = (k_nn * x_r + b_nn) - (opt["k"] * x_r + opt["b"])
        D = 0.5 * (d_l + d_r)
    else:
        d_l = d_r = D = 0.0

    # Dual-baseline neural relative offset delta_N in optical-horizon normal px
    delta_n = None
    dn_l = dn_r = None
    if pred.optical_baseline is not None:
        k_on, b_on = pred.optical_baseline.k, pred.optical_baseline.b
        q_on = math.hypot(1.0, k_on)
        dn_l = ((k_nn * x_l + b_nn) - (k_on * x_l + b_on)) / q_on
        dn_r = ((k_nn * x_r + b_nn) - (k_on * x_r + b_on)) / q_on
        delta_n = 0.5 * (dn_l + dn_r)

    t_lo = -max(28, int(round(max(0.14 * h, 0.78 * h_drop))))
    t_hi = max(24, int(round(0.08 * h)))
    r_half = int(min(w, round(0.60 * w_ref + max(20.0, 0.06 * w))))
    im_c, d_c, n_c, ib_c, tv_c, rv_c = _rotated_grid(gray_proc, main_drop_mask, needle_mask, k_nn, b_nn, x0, t_lo, t_hi, r_half)
    cusp_traces = _extract_flanks_tracked(im_c, d_c, n_c, ib_c, tv_c, rv_c, w_ref, h_drop, allow_below_baseline=True)
    dy, strength, dy_l, dy_r, mir_l, mir_r, cusp_kind = _cusp_junction(cusp_traces, h)
    e_img = _detect_flank_termination(im_c, d_c, n_c, cusp_traces, opt, k_nn, b_nn, x0, rv_c, tv_c, h_drop)
    theta_init, s_geo_init = _estimate_init_sensitivity(cusp_traces, h_drop)
    unknown_sens = s_geo_init is None
    s_eff = float(s_geo_init) if s_geo_init is not None else max(1.8, 57.3 / max(10.0, 0.5 * w_ref))
    high_sens = unknown_sens or (theta_init is not None and theta_init >= 135.0) or (s_eff > 1.5)

    info: dict[str, Any] = {
        "opt": opt,
        "d_l": round(float(d_l), 3),
        "d_r": round(float(d_r), 3),
        "D": round(float(D), 3),
        "delta_n": round(float(delta_n), 3) if delta_n is not None else None,
        "dn_lr": [round(float(dn_l), 3), round(float(dn_r), 3)] if dn_l is not None and dn_r is not None else None,
        "cusp_dy": round(float(dy), 3),
        "cusp_strength": round(float(strength), 3),
        "cusp_kind": cusp_kind,
        "cusp_dy_lr": [round(float(dy_l), 2), round(float(dy_r), 2)],
        "mirror_lr": [bool(mir_l), bool(mir_r)],
        "e_img": e_img,
        "high_sens": bool(high_sens),
        "unknown_sens": bool(unknown_sens),
        "s_geo_init": round(float(s_eff), 3),
        "W_body": round(w_body, 2),
        "W_contact": round(w_contact, 2),
        "H_drop": round(h_drop, 2),
        "prior_conflict": bool(prior_conflict),
    }

    q_nn = math.hypot(1.0, k_nn)
    max_dy = max(18.0, 0.038 * h)
    c_ok_geom = (
        cusp_kind != "none"
        and strength >= 0.08
        and abs(dy_l - dy_r) <= 2.5
        and mir_l and mir_r
        and abs(dy) <= max_dy
    )
    b_c = b_nn + dy * q_nn if c_ok_geom else None

    c_valid_vs_opt = False
    c_off_mean = None
    chosen: tuple[float, float, float, str] | None = None
    if b_c is not None and opt is not None:
        co_l = (k_nn * x_l + b_c) - (opt["k"] * x_l + opt["b"])
        co_r = (k_nn * x_r + b_c) - (opt["k"] * x_r + opt["b"])
        if 2.0 <= co_l <= 24.0 and 2.0 <= co_r <= 24.0:
            c_valid_vs_opt = True
            c_off_mean = 0.5 * (co_l + co_r)
        elif max(abs(co_l), abs(co_r)) < 2.0:
            info["cusp_near_opt"] = True
    elif b_c is not None and strength >= 0.22:
        chosen = (k_nn, b_c, max(0.55, float(pred.baseline.mad_px)), "neural_cusp_no_opt")

    # Case 1: Validated bilateral reflection cusp below optical horizon
    if chosen is None and c_valid_vs_opt and b_c is not None:
        if e_img is not None and c_off_mean is not None:
            e_off = float(e_img["offset_below_opt_px"])
            if abs(e_off - c_off_mean) > 3.5 and strength < 0.25:
                raise LocatorRejected(f"candidate_ambiguity (cusp={c_off_mean:.1f} vs e_img={e_off:.1f})", stage="S2_BASELINE")
        if high_sens and strength < 0.20:
            corrob_dn = (delta_n is not None and c_off_mean is not None and abs(c_off_mean - float(delta_n)) <= 2.0)
            if corrob_dn:
                chosen = (k_nn, b_c, max(0.55, float(pred.baseline.mad_px)), "neural_cusp")
            elif pred.optical_baseline is None or delta_n is None:
                raise LocatorRejected(f"candidate_ambiguity (high_sens weak cusp={c_off_mean:.2f} vs opt)", stage="S2_BASELINE")
        else:
            chosen = (k_nn, b_c, max(0.55, float(pred.baseline.mad_px)), "neural_cusp")

    # Case 2: Hardened independent flank termination E_img (blocked from acting alone under high_sens)
    if chosen is None and e_img is not None and opt is not None:
        e_off = float(e_img["offset_below_opt_px"])
        q_opt = math.hypot(1.0, opt["k"])
        ref_off = float(delta_n) if delta_n is not None else (D / q_opt)
        corroborated = abs(e_off - ref_off) <= 2.2
        if corroborated and not high_sens:
            b_e = opt["b"] + e_off * q_opt
            chosen = (opt["k"], b_e, max(0.60, _line_sigma_y(opt, x0)), "neural_termination_eimg")
        elif corroborated and high_sens and delta_n is not None and abs(e_off - float(delta_n)) <= 1.5:
            b_e = opt["b"] + e_off * q_opt
            chosen = (opt["k"], b_e, max(0.65, _line_sigma_y(opt, x0)), "neural_termination_eimg")

    # Case 3 + 3b: Optical horizon O_img or controlled Dual-Baseline Anchor P_delta
    if chosen is None and opt is not None:
        q_opt = math.hypot(1.0, opt["k"])
        sig_far = max(float(opt.get("sigma_y_l", 0.5)), float(opt.get("sigma_y_r", 0.5)))
        d_opt_norm = None
        if pred.optical_baseline is not None:
            k_on, b_on = pred.optical_baseline.k, pred.optical_baseline.b
            d_opt_norm = max(
                abs((k_on * x_l + b_on) - (opt["k"] * x_l + opt["b"])),
                abs((k_on * x_r + b_on) - (opt["k"] * x_r + opt["b"])),
            ) / q_opt
            info["d_opt"] = round(float(d_opt_norm), 3)

        if opt["mode"] == "single_side":
            if sig_far <= 4.0 and not c_valid_vs_opt:
                if delta_n is not None and d_opt_norm is not None:
                    if not (d_opt_norm <= 4.0 and abs(delta_n) <= 5.0 and e_img is None):
                        raise LocatorRejected(
                            f"single_side optical disagrees with dual-base (d_opt={d_opt_norm:.2f}, delta_N={delta_n:.2f})",
                            stage="S2_BASELINE",
                        )
                chosen = (opt["k"], opt["b"], max(0.45, sig_far), "neural_horizon_single_side")
        else:
            # Bilateral optical horizon
            d_opt_lim = 2.5 if opt.get("detector") == "half_height" else 2.0
            near_zero_dn = (
                delta_n is not None and dn_l is not None and dn_r is not None
                and d_opt_norm is not None and d_opt_norm <= 3.0
                and abs(delta_n) <= 0.75 and max(abs(dn_l), abs(dn_r)) <= 1.25
                and e_img is None and not c_valid_vs_opt
            )
            near_zero_d = (delta_n is None and max(abs(d_l), abs(d_r)) <= 4.0 and e_img is None)
            strong_opt_override = (
                prior_conflict
                and opt["n_left"] >= 6
                and opt["n_right"] >= 6
                and opt["mad"] <= 1.5
                and (delta_n is None or (d_opt_norm is not None and d_opt_norm <= 4.0 and abs(delta_n) <= 5.0))
                and e_img is None
                and not c_valid_vs_opt
            )
            if near_zero_dn or near_zero_d or strong_opt_override:
                chosen = (opt["k"], opt["b"], max(0.35, sig_far), f"neural_horizon_{opt['mode']}")
            elif (
                pred.optical_baseline is not None
                and delta_n is not None
                and dn_l is not None
                and dn_r is not None
                and d_opt_norm is not None
                and (not prior_conflict)
                and opt["n_left"] >= 4
                and opt["n_right"] >= 4
                and (opt["n_left"] + opt["n_right"]) >= 10
                and sig_far <= 1.0
                and 0.75 < delta_n <= 22.0
            ):
                k_d = float(opt["k"])
                b_d = float(opt["b"]) + float(delta_n) * q_opt
                p_vs_n = max(
                    abs((k_d * x_l + b_d) - (k_nn * x_l + b_nn)),
                    abs((k_d * x_r + b_d) - (k_nn * x_r + b_nn)),
                ) / q_opt
                c_to_pd_l = abs(y_l - (k_d * x_l + b_d)) / q_opt
                c_to_pd_r = abs(y_r - (k_d * x_r + b_d)) / q_opt
                cusp_conflict = (c_valid_vs_opt and strength >= 0.18 and c_off_mean is not None and abs(c_off_mean - float(delta_n)) > 2.5)
                e_conflict = (e_img is not None and abs(float(e_img["offset_below_opt_px"]) - float(delta_n)) > 2.5)
                if (
                    d_opt_norm <= d_opt_lim
                    and abs(dn_l - dn_r) <= 1.8
                    and p_vs_n <= 1.8
                    and c_to_pd_l <= 2.5
                    and c_to_pd_r <= 2.5
                    and pred.baseline.mad_px <= 2.5
                    and pred.optical_baseline.mad_px <= 1.5
                    and pred.baseline.col_span_frac >= 0.40
                    and pred.optical_baseline.col_span_frac >= 0.40
                    and pred.baseline.saturated_frac <= 0.35
                    and pred.optical_baseline.saturated_frac <= 0.35
                    and (not cusp_conflict)
                    and (not e_conflict)
                ):
                    u_anchor = max(0.85, _line_sigma_y(opt, x0), 0.5 * abs(dn_l - dn_r))
                    info["p_delta_offset_px"] = round(float(delta_n), 3)
                    chosen = (k_d, b_d, u_anchor, "neural_dual_anchor")

    # Unified global high-sensitivity & candidate-divergence guard across ALL exits
    if chosen is not None:
        k_out, b_out, u_out, case_out = chosen

        def _lr_diff_px(k1: float, b1: float, k2: float, b2: float) -> float:
            return max(
                abs((k1 * x_l + b1) - (k2 * x_l + b2)),
                abs((k1 * x_r + b1) - (k2 * x_r + b2)),
            ) / math.hypot(1.0, k1)

        if high_sens:
            if case_out.startswith("neural_horizon_"):
                dn_max = max(abs(dn_l), abs(dn_r)) if (dn_l is not None and dn_r is not None) else 0.0
                comp_px = max(dn_max, _lr_diff_px(k_out, b_out, k_nn, b_nn))
                if c_valid_vs_opt and b_c is not None:
                    comp_px = max(comp_px, _lr_diff_px(k_out, b_out, k_nn, b_c))
                if comp_px > 0.75 and comp_px * s_eff > 3.0:
                    raise LocatorRejected(
                        f"candidate_ambiguity (high_sens {case_out} comp={comp_px:.2f}px*{s_eff:.2f}={comp_px * s_eff:.2f}deg > 3.0)",
                        stage="S2_BASELINE",
                    )
            elif case_out == "neural_dual_anchor":
                assert dn_l is not None and dn_r is not None and opt is not None
                comp_px = max(abs(dn_l), abs(dn_r), _lr_diff_px(k_out, b_out, k_nn, b_nn))
                if b_c is not None and strength >= 0.18:
                    comp_px = max(comp_px, _lr_diff_px(k_out, b_out, k_nn, b_c))
                if e_img is not None:
                    b_e_cmp = opt["b"] + float(e_img["offset_below_opt_px"]) * math.hypot(1.0, opt["k"])
                    comp_px = max(comp_px, _lr_diff_px(k_out, b_out, opt["k"], b_e_cmp))
                if comp_px * s_eff > 3.0:
                    raise LocatorRejected(
                        f"candidate_ambiguity (high_sens dual_anchor comp={comp_px:.2f}px*{s_eff:.2f}={comp_px * s_eff:.2f}deg > 3.0)",
                        stage="S2_BASELINE",
                    )
            elif case_out in ("neural_cusp", "neural_cusp_no_opt") and strength < 0.20:
                if opt is not None:
                    c_diff = _lr_diff_px(k_out, b_out, opt["k"], opt["b"])
                    corrob_dn = (delta_n is not None and c_off_mean is not None and abs(c_off_mean - float(delta_n)) <= 2.0)
                    if (not corrob_dn) and c_diff * s_eff > 3.0:
                        raise LocatorRejected(
                            f"candidate_ambiguity (high_sens weak cusp diff={c_diff:.2f}px*{s_eff:.2f}={c_diff * s_eff:.2f}deg > 3.0)",
                            stage="S2_BASELINE",
                        )
        return k_out, b_out, u_out, case_out, info

    raise LocatorRejected(
        f"baseline uncertain (opt={opt['mode'] if opt else None}, D={D:.2f}, dL={d_l:.2f}, dR={d_r:.2f}, "
        f"dN={delta_n}, cusp={dy:.2f}/{cusp_kind}, str={strength:.2f}, e_img={e_img})",
        stage="S2_BASELINE",
    )


# --------------------------------------------------------------------------- #
# Operator 2: Multi-scale normal flank tracker + adaptive arc fit (Stage 2.3)
# --------------------------------------------------------------------------- #
_FLANK_SIGMAS: tuple[float, ...] = (0.8, 1.4, 2.2, 3.2)


def _cumulative_arc_length(t_arr: np.ndarray, r_arr: np.ndarray) -> float:
    if t_arr.size < 2:
        return 0.0
    dt = np.diff(t_arr)
    dr = np.diff(r_arr)
    return float(np.sum(np.hypot(dt, dr)))


def _rotated_grid_multiscale(
    gray_proc: np.ndarray,
    main_drop_mask: np.ndarray,
    needle_mask: np.ndarray,
    drop_prob: np.ndarray,
    k_base: float,
    b_base: float,
    x0: float,
    t_min: int,
    t_max: int,
    r_half: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample unblurred image and soft ``drop_prob`` into substrate-normal ``(t, r)`` coordinates."""
    h, w = gray_proc.shape[:2]
    q = math.hypot(1.0, k_base)
    y0 = k_base * x0 + b_base
    t_vals = np.arange(t_min, t_max + 1, dtype=np.float32)
    r_vals = np.arange(-r_half, r_half + 1, dtype=np.float32)
    map_x = (x0 + r_vals[None, :] / q - t_vals[:, None] * (k_base / q)).astype(np.float32)
    map_y = (y0 + r_vals[None, :] * (k_base / q) + t_vals[:, None] / q).astype(np.float32)
    in_bounds = (map_x >= 1.0) & (map_x <= w - 2.0) & (map_y >= 1.0) & (map_y <= h - 2.0)

    im_raw = cv2.remap(gray_proc.astype(np.float32), map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    drop_rot = cv2.remap(main_drop_mask, map_x, map_y, interpolation=cv2.INTER_NEAREST, borderValue=0)
    needle_rot = cv2.remap(needle_mask, map_x, map_y, interpolation=cv2.INTER_NEAREST, borderValue=0)
    prob_rot = cv2.remap(drop_prob.astype(np.float32), map_x, map_y, interpolation=cv2.INTER_LINEAR, borderValue=0.0)
    return im_raw, drop_rot, needle_rot, prob_rot, in_bounds, t_vals, r_vals


def _bilinear_sample(arr: np.ndarray, ty: float, rx: float) -> float:
    h, w = arr.shape
    if ty < 0.0 or ty > h - 1.001 or rx < 0.0 or rx > w - 1.001:
        return 0.0
    y0 = int(ty)
    x0 = int(rx)
    fy = ty - y0
    fx = rx - x0
    return float(
        (arr[y0, x0] * (1.0 - fx) + arr[y0, x0 + 1] * fx) * (1.0 - fy)
        + (arr[y0 + 1, x0] * (1.0 - fx) + arr[y0 + 1, x0 + 1] * fx) * fy
    )


def _bilinear_sample_vec(arr: np.ndarray, ty: np.ndarray, rx: np.ndarray) -> np.ndarray:
    h, w = arr.shape
    ty_c = np.clip(ty, 0.0, h - 1.001)
    rx_c = np.clip(rx, 0.0, w - 1.001)
    y0 = ty_c.astype(np.int32)
    x0 = rx_c.astype(np.int32)
    fy = ty_c - y0
    fx = rx_c - x0
    v00 = arr[y0, x0]
    v01 = arr[y0, x0 + 1]
    v10 = arr[y0 + 1, x0]
    v11 = arr[y0 + 1, x0 + 1]
    return (v00 * (1.0 - fx) + v01 * fx) * (1.0 - fy) + (v10 * (1.0 - fx) + v11 * fx) * fy


_IMMERKAER_KERNEL = np.array([[1.0, -2.0, 1.0], [-2.0, 4.0, -2.0], [1.0, -2.0, 1.0]], dtype=np.float32)


def _build_grad_pyramid(
    im_raw: np.ndarray,
    drop_rot: np.ndarray,
    needle_rot: np.ndarray,
    prob_rot: np.ndarray,
    in_bounds: np.ndarray,
    t_vals: np.ndarray,
) -> tuple[list[tuple[float, np.ndarray, np.ndarray, float]], float]:
    """Build 4-scale Gaussian derivative stack + unblurred Immerkær pixel noise ``sigma_I``."""
    bg_raw = ((drop_rot == 0) & (needle_rot == 0) & (prob_rot < 0.15) & in_bounds & (t_vals[:, None] < -4.0)).astype(np.uint8)
    bg_clean = cv2.erode(bg_raw, np.ones((7, 7), np.uint8)) > 0
    if int(np.sum(bg_clean)) < 80:
        bg_clean = bg_raw > 0

    if int(np.sum(bg_clean)) >= 40:
        lap = cv2.filter2D(im_raw, cv2.CV_32F, _IMMERKAER_KERNEL, borderType=cv2.BORDER_REPLICATE)
        sigma_i = max(0.4, 1.4826 * float(np.median(np.abs(lap[bg_clean]))) / 6.0)
    else:
        sigma_i = 1.5

    pyr = []
    for s in _FLANK_SIGMAS:
        sm = cv2.GaussianBlur(im_raw, (0, 0), sigmaX=s, sigmaY=s)
        gr = np.zeros_like(sm, dtype=np.float32)
        gt = np.zeros_like(sm, dtype=np.float32)
        gr[:, 1:-1] = 0.5 * (sm[:, 2:] - sm[:, :-2])
        gt[1:-1, :] = 0.5 * (sm[2:, :] - sm[:-2, :])
        if int(np.sum(bg_clean)) >= 40:
            mad_r = float(np.median(np.abs(gr[bg_clean])))
            mad_t = float(np.median(np.abs(gt[bg_clean])))
            sig_bg = max(0.35, 1.4826 * 0.5 * (mad_r + mad_t))
        else:
            sig_bg = 1.5
        pyr.append((s, gr, gt, sig_bg))
    return pyr, sigma_i


def _prob_contour_row(prob_rot: np.ndarray, r_vals: np.ndarray, row_i: int, r0_idx: int, sign: int, w_ref: float) -> float | None:
    """Subpixel ``P_drop = 0.5`` outermost crossing on row ``row_i``."""
    row = prob_rot[row_i]
    pad_in = int(round(0.15 * w_ref))
    if sign == -1:
        end_c = min(row.size, r0_idx + pad_in)
        sub = row[:end_c]
        hits = np.where(sub >= 0.5)[0]
        if hits.size == 0:
            return None
        j = int(hits[0])
        if j > 0 and sub[j] > sub[j - 1]:
            frac = float((0.5 - sub[j - 1]) / (sub[j] - sub[j - 1]))
            return float(r_vals[j - 1] + frac * (r_vals[j] - r_vals[j - 1]))
        return float(r_vals[j])
    st_c = max(0, r0_idx - pad_in)
    sub = row[st_c:]
    hits = np.where(sub >= 0.5)[0]
    if hits.size == 0:
        return None
    j = int(hits[-1])
    if j + 1 < sub.size and sub[j] > sub[j + 1]:
        frac = float((sub[j] - 0.5) / (sub[j] - sub[j + 1]))
        return float(r_vals[st_c + j] + frac * (r_vals[st_c + j + 1] - r_vals[st_c + j]))
    return float(r_vals[st_c + j])


def _robust_line_tv_r(ts: np.ndarray, rs: np.ndarray) -> tuple[float, float, np.ndarray]:
    """Fit ``r(t) = v * t + c`` robustly and return ``(v, c, perp_residuals)``."""
    v, c, _mad = _irls_line_fit(ts, rs, iters=4)
    perp = np.abs(rs - (v * ts + c)) / math.hypot(1.0, v)
    return float(v), float(c), perp


def _normal_profile_peak(
    gr: np.ndarray,
    gt: np.ndarray,
    prob_rot: np.ndarray,
    sig_bg: float,
    t_idx0: float,
    r_idx0: float,
    t_c: float,
    r_c: float,
    v_ema: float,
    sign: int,
    band: float,
    r_mask_ref: float | None,
    kappa_ref: float,
    z_min: float,
    cos_min: float = 0.70,
    step: float = 0.5,
) -> tuple[float, float, float, float] | None:
    """Search 1D normal line through ``(t_c, r_c)`` for a verified directional gradient peak."""
    n_t, n_r = gr.shape
    nq = math.hypot(1.0, v_ema)
    nt = sign * (-v_ema) / nq
    nr = sign / nq

    us = np.arange(-band, band + 0.01, step, dtype=np.float64)
    ty = (t_c + us * nt) - t_idx0
    rx = (r_c + us * nr) - r_idx0
    ok = (ty >= 1.0) & (ty <= n_t - 2.001) & (rx >= 1.0) & (rx <= n_r - 2.001)
    if not np.any(ok):
        return None
    g_r = _bilinear_sample_vec(gr, ty, rx)
    g_t = _bilinear_sample_vec(gt, ty, rx)
    gn = g_r * nr + g_t * nt
    gmag = np.hypot(g_r, g_t) + 1e-6
    cos_a = gn / gmag
    zn = gn / max(sig_bg, 0.35)

    score = zn - 0.6 * _huber(us / 1.5, delta=1.5) - 0.3 * min(abs(kappa_ref), 1.5)
    if r_mask_ref is not None:
        d_seg = np.abs((r_c + us * nr) - r_mask_ref) / nq
        score = score - 0.2 * np.minimum(d_seg / 3.0, 2.0)

    valid = ok & (zn >= z_min) & (cos_a >= cos_min)
    if not np.any(valid):
        return None
    sc_v = np.where(valid, score, -1e9)
    j = int(np.argmax(sc_v))
    u_best = float(us[j])
    # Subpixel quadratic refinement strictly inside valid gradient support
    if 0 < j < us.size - 1 and valid[j - 1] and valid[j + 1]:
        a, v_m, c_v = float(zn[j - 1]), float(zn[j]), float(zn[j + 1])
        denom = a - 2.0 * v_m + c_v
        if denom < -1e-4:
            u_best += float(np.clip(0.5 * (a - c_v) / denom, -0.5, 0.5)) * step
    t_hit = t_c + u_best * nt
    r_hit = r_c + u_best * nr
    g_hit = float(gn[j])
    z_hit = float(zn[j])
    return t_hit, r_hit, z_hit, g_hit


def _normal_profile_peak_vec(
    gr: np.ndarray,
    gt: np.ndarray,
    sig_bg: float,
    t_idx0: float,
    r_idx0: float,
    t_c: float,
    r_c: float,
    nt: float,
    nr: float,
    band: float,
    u_center: float,
    z_min: float,
    cos_min: float = 0.70,
    step: float = 0.5,
) -> tuple[float, float, float, float, float] | None:
    """Singularity-free 1D normal search along explicit unit normal ``(nt, nr)``."""
    n_t, n_r = gr.shape
    us = np.arange(u_center - band, u_center + band + 0.01, step, dtype=np.float64)
    ty = (t_c + us * nt) - t_idx0
    rx = (r_c + us * nr) - r_idx0
    ok = (ty >= 1.0) & (ty <= n_t - 2.001) & (rx >= 1.0) & (rx <= n_r - 2.001)
    if not np.any(ok):
        return None
    g_r = _bilinear_sample_vec(gr, ty, rx)
    g_t = _bilinear_sample_vec(gt, ty, rx)
    gn = g_r * nr + g_t * nt
    gmag = np.hypot(g_r, g_t) + 1e-6
    cos_a = gn / gmag
    zn = gn / max(sig_bg, 0.35)

    score = zn - 0.6 * _huber((us - u_center) / 1.5, delta=1.5) - 0.2 * np.minimum(np.abs(us) / 3.0, 2.0)
    valid = ok & (zn >= z_min) & (cos_a >= cos_min)
    if not np.any(valid):
        return None
    sc_v = np.where(valid, score, -1e9)
    j = int(np.argmax(sc_v))
    u_best = float(us[j])
    if 0 < j < us.size - 1 and valid[j - 1] and valid[j + 1]:
        a, v_m, c_v = float(zn[j - 1]), float(zn[j]), float(zn[j + 1])
        denom = a - 2.0 * v_m + c_v
        if denom < -1e-4:
            u_best += float(np.clip(0.5 * (a - c_v) / denom, -0.5, 0.5)) * step
    return u_best, t_c + u_best * nt, r_c + u_best * nr, float(zn[j]), float(gn[j])


def _extract_contour_flank_chain(
    prob_rot: np.ndarray,
    needle_rot: np.ndarray,
    in_bounds: np.ndarray,
    t_vals: np.ndarray,
    r_vals: np.ndarray,
    h_drop: float,
    sign: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Extract uniform ``ds=1.0 px`` arc-length resampled ``P_drop=0.5`` contour chain for one flank."""
    t0 = float(t_vals[0])
    r0 = float(r_vals[0])
    above_m = (t_vals <= 1.5)[:, None]
    bin_m = ((prob_rot >= 0.5) & above_m).astype(np.uint8)
    contours, _ = cv2.findContours(bin_m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    main_cnt = max(contours, key=cv2.contourArea)
    pts = main_cnt[:, 0, :]  # (col, row)
    n_pts = pts.shape[0]
    if n_pts < 10:
        return None

    t_top_cut = -0.92 * max(8.0, h_drop)
    n_t, n_r = prob_rot.shape
    ndl_dil = cv2.dilate(needle_rot, np.ones((11, 11), np.uint8)) if np.any(needle_rot) else needle_rot

    cols = pts[:, 0]
    rows = pts[:, 1]
    t_c = t0 + rows.astype(np.float64)
    r_c = r0 + cols.astype(np.float64)
    keep = (
        (sign * r_c > 2.0)
        & (t_c <= -1.0)
        & (t_c >= t_top_cut)
        & in_bounds[rows, cols]
        & (ndl_dil[rows, cols] == 0)
    )
    if not np.any(keep):
        return None

    # Longest contiguous cyclic run of keep==True
    doubled = np.concatenate([keep, keep])
    best_st = 0
    best_len = 0
    cur_st = 0
    cur_len = 0
    for i in range(len(doubled)):
        if doubled[i]:
            if cur_len == 0:
                cur_st = i
            cur_len += 1
            if cur_len > best_len and cur_len <= n_pts:
                best_len = cur_len
                best_st = cur_st
        else:
            cur_len = 0
    if best_len < 6:
        return None

    idxs = (np.arange(best_st, best_st + best_len) % n_pts)
    tc_r = t_c[idxs]
    rc_r = r_c[idxs]
    # Split on any jump > 3.5 px and keep longest continuous sub-chain
    jumps = np.where(np.hypot(np.diff(tc_r), np.diff(rc_r)) > 3.5)[0]
    if jumps.size:
        chunks = np.split(np.arange(len(tc_r)), jumps + 1)
        longest = max(chunks, key=len)
        tc_r = tc_r[longest]
        rc_r = rc_r[longest]
    if tc_r.size < 6:
        return None
    # Orient strictly from top (more negative t) downward toward baseline (less negative t)
    if tc_r[0] > tc_r[-1]:
        tc_r = tc_r[::-1]
        rc_r = rc_r[::-1]

    seg_ds = np.hypot(np.diff(tc_r), np.diff(rc_r))
    cum_s = np.concatenate([[0.0], np.cumsum(seg_ds)])
    if cum_s[-1] < 8.0:
        return None
    s_grid = np.arange(0.0, cum_s[-1] + 1e-6, 1.0, dtype=np.float64)
    if s_grid.size < 6:
        return None
    t_u = np.interp(s_grid, cum_s, tc_r)
    r_u = np.interp(s_grid, cum_s, rc_r)

    # Smooth 2D unit tangents and verified outward unit normals (dark drop -> bright background)
    dt_raw = np.gradient(t_u)
    dr_raw = np.gradient(r_u)
    if t_u.size >= 5:
        ker = np.array([0.15, 0.20, 0.30, 0.20, 0.15], dtype=np.float64)
        dt_s = np.convolve(np.pad(dt_raw, 2, mode="edge"), ker, mode="valid")
        dr_s = np.convolve(np.pad(dr_raw, 2, mode="edge"), ker, mode="valid")
    else:
        dt_s, dr_s = dt_raw, dr_raw
    tmag = np.maximum(np.hypot(dt_s, dr_s), 1e-6)
    dt_s /= tmag
    dr_s /= tmag
    nt = -dr_s * float(sign)
    nr = dt_s * float(sign)

    # Verify outward orientation using prob_rot (must decrease moving outward along +n)
    votes = []
    for k in range(0, t_u.size, max(1, t_u.size // 9)):
        po = _bilinear_sample(prob_rot, (t_u[k] + 1.5 * nt[k]) - t0, (r_u[k] + 1.5 * nr[k]) - r0)
        pi = _bilinear_sample(prob_rot, (t_u[k] - 1.5 * nt[k]) - t0, (r_u[k] - 1.5 * nr[k]) - r0)
        votes.append(pi - po)
    if votes and float(np.median(votes)) < 0.0:
        nt = -nt
        nr = -nr
    # Truncate any flat bottom-chord tail if prob_rot>=0.5 ends above t=-1
    t_max_u = float(np.max(t_u))
    is_bot_chord = (t_u >= t_max_u - 4.5) & (nt > 0.90) & (sign * nr <= 0.05)
    run = 0
    cut = t_u.size
    for k in range(5, t_u.size):
        if is_bot_chord[k]:
            run += 1
            if run >= 3:
                cut = k - 2
                break
        else:
            run = 0
    if cut < 6:
        return None
    return t_u[:cut], r_u[:cut], nt[:cut], nr[:cut]


def _track_side_multiscale(
    pyr: list[tuple[float, np.ndarray, np.ndarray, float]],
    sigma_i: float,
    drop_rot: np.ndarray,
    needle_rot: np.ndarray,
    prob_rot: np.ndarray,
    in_bounds: np.ndarray,
    t_vals: np.ndarray,
    r_vals: np.ndarray,
    w_ref: float,
    h_drop: float,
    sign: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """2D arc-length ``P_drop=0.5`` contour normal refinement (singularity-free across 12..170 deg)."""
    _ = drop_rot
    n_t, n_r = prob_rot.shape
    t0 = float(t_vals[0])
    r0 = float(r_vals[0])
    chain = _extract_contour_flank_chain(prob_rot, needle_rot, in_bounds, t_vals, r_vals, h_drop, sign)
    if chain is None:
        empty = np.array([], dtype=np.float64)
        return empty, empty, empty, empty, {"reason": "no_prob_seed"}
    t_u, r_u, nt_u, nr_u = chain
    n_ch = t_u.size

    # Segment-level scale selection in mid-upper body (NOT per-pixel max!)
    mid_idx = np.flatnonzero((t_u >= -0.85 * max(8.0, h_drop)) & (t_u <= -0.10 * max(8.0, h_drop)))
    if mid_idx.size < 3:
        mid_idx = np.arange(n_ch)
    sample_idx = mid_idx[:: max(1, mid_idx.size // 20)]
    scale_zs = []
    for _s_val, gr_s, gt_s, sig_bg in pyr:
        zs = []
        for k in sample_idx:
            hit = _normal_profile_peak_vec(
                gr_s, gt_s, sig_bg, t0, r0,
                float(t_u[k]), float(r_u[k]), float(nt_u[k]), float(nr_u[k]),
                band=4.5, u_center=0.0, z_min=1.0, cos_min=0.60, step=0.5,
            )
            if hit is not None:
                zs.append(hit[3])
        scale_zs.append(float(np.median(zs)) if len(zs) >= 2 else 0.0)

    z_max = max(scale_zs)
    if z_max < 2.5:
        empty = np.array([], dtype=np.float64)
        return empty, empty, empty, empty, {"reason": "weak_normal_gradient"}
    best_idx = next(i for i, z in enumerate(scale_zs) if z >= 0.85 * z_max)
    alt_idx = best_idx + 1 if best_idx + 1 < len(pyr) else max(0, best_idx - 1)
    sigma_best, gr_b, gt_b, sig_bg_b = pyr[best_idx]

    # Seed stage along arc-length contour: contiguous 5-point (or 3-point) window with consistent normal offset
    seed_band = max(6.0, min(14.0, 0.08 * w_ref))
    seed_hits: list[tuple[int, float, float, float, float, float]] = []
    for k in range(n_ch):
        hit = _normal_profile_peak_vec(
            gr_b, gt_b, sig_bg_b, t0, r0,
            float(t_u[k]), float(r_u[k]), float(nt_u[k]), float(nr_u[k]),
            band=seed_band, u_center=0.0, z_min=3.5, cos_min=0.68, step=0.5,
        )
        if hit is not None:
            seed_hits.append((k, hit[0], hit[1], hit[2], hit[3], hit[4]))

    min_seed_n = 5 if n_ch >= 10 else 3
    best_seed = None
    best_seed_sc = -1.0
    if len(seed_hits) >= min_seed_n:
        for st in range(len(seed_hits) - min_seed_n + 1):
            win = seed_hits[st : min(len(seed_hits), st + 7)]
            if len(win) < min_seed_n:
                continue
            if win[-1][0] - win[0][0] > len(win) + 2:
                continue
            us_w = np.array([x[1] for x in win], dtype=np.float64)
            u_med = float(np.median(us_w))
            mad_u = float(np.median(np.abs(us_w - u_med)))
            if mad_u <= 0.85 and float(np.max(np.abs(np.diff(us_w)))) <= 1.8:
                sc = len(win) * float(np.median([x[4] for x in win])) / (0.25 + mad_u)
                if sc > best_seed_sc:
                    best_seed_sc = sc
                    best_seed = (win, u_med)

    if best_seed is None:
        empty = np.array([], dtype=np.float64)
        return empty, empty, empty, empty, {"reason": "no_continuous_edge_seed", "sigma": sigma_best}

    seed_win, u_seed = best_seed
    seed_ks = {x[0] for x in seed_win}

    def _expand(start_k: int, end_k: int, step_k: int) -> tuple[list[tuple[int, float, float, float, float, float]], int]:
        obs: list[tuple[int, float, float, float, float, float]] = []
        u_ema = float(np.clip(u_seed, -6.0, 6.0))
        gap = 0
        steps_since_hit = 0
        total_steps = 0
        for k in range(start_k, end_k, step_k):
            ri = int(round(t_u[k] - t0))
            ci = int(round(r_u[k] - r0))
            if not (1 <= ri < n_t - 1 and 1 <= ci < n_r - 1) or not in_bounds[ri, ci]:
                break
            hit = _normal_profile_peak_vec(
                gr_b, gt_b, sig_bg_b, t0, r0,
                float(t_u[k]), float(r_u[k]), float(nt_u[k]), float(nr_u[k]),
                band=5.0, u_center=u_ema, z_min=2.5, cos_min=0.70, step=0.5,
            )
            total_steps += 1
            if hit is None or abs(hit[0] - u_ema) > 3.5:
                gap += 1
                steps_since_hit += 1
                if gap > 4:
                    break
                continue
            uh, th, rh, zh, gh = hit
            obs.append((k, uh, th, rh, zh, gh))
            u_ema = float(np.clip(0.70 * u_ema + 0.30 * uh, -6.0, 6.0))
            gap = 0
            steps_since_hit = 0
        return obs, max(len(obs), total_steps - steps_since_hit)

    dn_obs, dn_steps = _expand(seed_win[-1][0] + 1, n_ch, 1)
    up_obs, up_steps = _expand(seed_win[0][0] - 1, -1, -1)

    all_rec = sorted(seed_win + dn_obs + up_obs, key=lambda x: x[0])
    # Deduplicate by index k just in case
    dedup = {}
    for rec in all_rec:
        dedup[rec[0]] = rec
    all_rec = [dedup[k] for k in sorted(dedup)]
    _ = seed_ks
    total_active = len(seed_win) + dn_steps + up_steps
    support_frac = len(all_rec) / float(max(1, total_active))

    t_obs = np.array([x[2] for x in all_rec], dtype=np.float64)
    r_pos_obs = np.array([sign * x[3] for x in all_rec], dtype=np.float64)
    z_obs = np.array([x[4] for x in all_rec], dtype=np.float64)
    g_obs = np.array([x[5] for x in all_rec], dtype=np.float64)

    # Alternate-scale edge check using exact contour unit normals at emitted points
    _sa, gr_a, gt_a, sig_bg_a = pyr[alt_idx]
    alt_t, alt_r, alt_dists = [], [], []
    for k_i, _u_i, tk, rk, _zk, _gk in all_rec:
        hit_a = _normal_profile_peak_vec(
            gr_a, gt_a, sig_bg_a, t0, r0,
            tk, rk, float(nt_u[k_i]), float(nr_u[k_i]),
            band=2.5, u_center=0.0, z_min=2.5, cos_min=0.70, step=0.5,
        )
        if hit_a is not None and abs(hit_a[0]) <= 2.0:
            alt_t.append(hit_a[1])
            alt_r.append(sign * hit_a[2])
            alt_dists.append(abs(hit_a[0]))

    # True unblurred Immerkær pixel noise + blur/scale localization uncertainty
    g_peak_med = float(np.median(g_obs)) if g_obs.size else 1.5
    d_alt_med = float(np.median(alt_dists)) if alt_dists else 0.0
    sigma_edge = float(np.clip(max(sigma_i / max(g_peak_med, 1.5), 0.14 * max(0.0, sigma_best - 0.8), d_alt_med * 1.2), 0.10, 0.85))

    meta_side: dict[str, Any] = {
        "sigma_chosen": sigma_best,
        "sigma_alt": _sa,
        "sigma_edge": round(sigma_edge, 4),
        "sigma_i": round(sigma_i, 4),
        "support_fraction": round(support_frac, 4),
        "use_arc_step": True,
        "alt_t": np.asarray(alt_t, dtype=np.float64),
        "alt_r_pos": np.asarray(alt_r, dtype=np.float64),
        "d_alt_med": round(d_alt_med, 4),
    }
    return t_obs, r_pos_obs, z_obs, g_obs, meta_side


def _sidefit_obs(
    pr,
    t_obs: np.ndarray,
    r_pos_obs: np.ndarray,
    z_obs: np.ndarray,
    w_ref: float,
    h_drop: float,
    scale: float,
    w_contact: float | None = None,
    eps_shift: float = 0.0,
    frozen_idx: np.ndarray | None = None,
):
    """Weighted circle/line blend on real-gradient-supported observations with 1-pass robust trimming."""
    t_s = t_obs - float(eps_shift)
    wc = w_contact if w_contact is not None else w_ref
    w_fit = min(w_ref, max(wc, 0.55 * w_ref))
    if h_drop < 45.0:
        span = max(24.0, min(0.85 * max(20.0, h_drop), w_fit * 0.35 * scale))
        near = max(1.2, min(4.5, 0.08 * max(16.0, h_drop), w_ref * 0.013))
    else:
        span = max(24.0, min(0.45 * max(40.0, h_drop), w_fit * 0.29 * scale))
        near = max(2.0, min(6.0, w_ref * 0.013))

    if frozen_idx is not None:
        idx = frozen_idx
        if idx.size < 7:
            raise LocatorRejected("short frozen contact arc", stage="S3_FLANKS")
        weight = np.clip(np.sqrt(np.maximum(z_obs[idx], 0.5) / 8.0), 0.36, 1.0)
        weight *= np.clip((span + t_s[idx]) / (span * 0.17), 0.05, 1.0) * np.clip((-t_s[idx] - near) / max(0.04 * span, 0.5), 0.05, 1.0)
        return pr._arc(t_s[idx], r_pos_obs[idx], weight), idx, weight  # noqa: SLF001

    good = (t_s < -near) & (t_s > -span)
    ids = np.flatnonzero(good)
    if ids.size < 7:
        good = (t_s < -max(0.8, 0.5 * near)) & (t_s > -max(span, 0.90 * h_drop))
        ids = np.flatnonzero(good)
    if ids.size < 7:
        raise LocatorRejected("no continuous edge near contact", stage="S3_FLANKS")

    arc_len = _cumulative_arc_length(t_s[ids], r_pos_obs[ids])
    t_max_lim = -max(14.0, 0.14 * max(20.0, h_drop))
    if ids.size < 7 or arc_len < 14.0 or float(np.max(t_s[ids])) < t_max_lim:
        raise LocatorRejected(
            f"short contact arc (n={ids.size}, arc={arc_len:.1f}, t_max={np.max(t_s[ids]):.1f})",
            stage="S3_FLANKS",
        )
    weight = np.clip(np.sqrt(np.maximum(z_obs[ids], 0.5) / 8.0), 0.36, 1.0)
    weight *= np.clip((span + t_s[ids]) / (span * 0.17), 0.0, 1.0) * np.clip((-t_s[ids] - near) / max(0.04 * span, 0.5), 0.0, 1.0)
    if float(np.sum(weight > 0.05)) < 7:
        weight = np.clip(np.sqrt(np.maximum(z_obs[ids], 0.5) / 8.0), 0.36, 1.0)

    fit0 = pr._arc(t_s[ids], r_pos_obs[ids], weight)  # noqa: SLF001
    # 1-pass robust outlier trimming (max 15% dropped, preserves >= 7 pts and >= 14 px arc)
    if ids.size >= 11 and fit0[3] is not None:
        res0 = _circle_signed_residuals(t_s[ids], r_pos_obs[ids], fit0[3])
        if res0 is not None:
            mad_r = max(0.35, 1.4826 * float(np.median(np.abs(res0))))
            inlier = np.abs(res0) <= max(1.8, 3.0 * mad_r)
            n_drop = int(np.sum(~inlier))
            if 0 < n_drop <= int(math.floor(0.15 * ids.size)) and int(np.sum(inlier)) >= 7:
                ids_t = ids[inlier]
                wt_t = weight[inlier]
                if _cumulative_arc_length(t_s[ids_t], r_pos_obs[ids_t]) >= 14.0:
                    return pr._arc(t_s[ids_t], r_pos_obs[ids_t], wt_t), ids_t, wt_t  # noqa: SLF001
    return fit0, ids, weight


def _sidefit_masked(
    pr,
    t: np.ndarray,
    r_pos: np.ndarray,
    p: np.ndarray,
    w_ref: float,
    h_drop: float,
    scale: float,
    w_contact: float | None = None,
):
    """Backward-compatible wrapper for dense trace arrays."""
    wc = w_contact if w_contact is not None else w_ref
    w_fit = min(w_ref, max(wc, 0.55 * w_ref))
    span = max(24.0, min(0.45 * max(40.0, h_drop), w_fit * 0.29 * scale))
    near = max(2.0, min(6.0, w_ref * 0.013))
    upper_p = p[(t < -max(near, 0.12 * h_drop)) & (t > -span) & (p > 1.0)]
    p_th = max(1.5, min(4.0, 0.22 * float(np.median(upper_p)))) if upper_p.size >= 5 else 4.0
    grad_r = np.abs(np.gradient(r_pos))
    good = (t < -near) & (t > -span) & (p > p_th) & (grad_r < 6.5)
    ids = np.flatnonzero(good)
    if ids.size == 0:
        raise LocatorRejected("no continuous edge near contact", stage="S3_FLANKS")
    idx = max(np.split(ids, np.where(np.diff(ids) > 3)[0] + 1), key=len)
    arc_len = _cumulative_arc_length(t[idx], r_pos[idx])
    t_max_lim = -max(14.0, 0.14 * max(20.0, h_drop))
    if len(idx) < 7 or arc_len < 14.0 or float(np.max(t[idx])) < t_max_lim:
        raise LocatorRejected(
            f"short contact arc (n={len(idx)}, arc={arc_len:.1f}, t_max={np.max(t[idx]):.1f})",
            stage="S3_FLANKS",
        )
    weight = np.clip(np.sqrt(p[idx] / 35.0), 0.36, 1.0)
    weight *= np.clip((span + t[idx]) / (span * 0.17), 0.0, 1.0) * np.clip((-t[idx] - near) / (0.04 * span), 0.0, 1.0)
    return pr._arc(t[idx], r_pos[idx], weight), idx  # noqa: SLF001


def _block_bootstrap_u_fit(pr, t_s: np.ndarray, r_s: np.ndarray, w_s: np.ndarray, n_blocks: int = 5, n_boot: int = 32) -> tuple[float, bool]:
    """Spatially-blocked cyclic jackknife SE of fitted angle plus evidence flag.

    Groups consecutive observations into small correlated chunks (``chunk=3``)
    assigned round-robin across ``K`` folds so blur-correlated neighbors drop
    together without amputating the entire contact endpoint on shallow drops.
    """
    _ = n_boot
    n = t_s.size
    if n < 10:
        return 1.8, False
    k_blk = min(n_blocks, max(3, n // 5))
    chunk = max(2, min(4, n // (2 * k_blk)))
    fold_ids = (np.arange(n) // chunk) % k_blk
    vals = []
    for drop_i in range(k_blk):
        ii = np.flatnonzero(fold_ids != drop_i)
        if ii.size < 7:
            continue
        try:
            th, _c, _rms, mdl = pr._arc(t_s[ii], r_s[ii], w_s[ii])  # noqa: SLF001
            if mdl is not None and math.isfinite(th) and 2.0 < th < 178.0:
                vals.append(float(th))
        except Exception:
            continue
    if len(vals) < 3:
        return 2.2, False
    arr = np.asarray(vals, dtype=np.float64)
    m = float(np.mean(arr))
    jk_se = math.sqrt(((len(arr) - 1.0) / len(arr)) * float(np.sum((arr - m) ** 2)))
    return float(min(jk_se, 6.0)), True


def _circle_signed_residuals(t_s: np.ndarray, r_s: np.ndarray, model: tuple[float, float, float] | None) -> np.ndarray | None:
    if model is None:
        return None
    rc, tc, R = model
    if R <= 1e-6:
        return None
    return np.hypot(r_s - rc, t_s - tc) - R


def _fit_masked_rotated(
    gray_proc: np.ndarray,
    main_drop_mask: np.ndarray,
    needle_mask: np.ndarray,
    k_base: float,
    b_base: float,
    x0: float,
    w_ref: float,
    h_drop: float,
    polarity: str,
    source: str,
    u_baseline_px: float,
    w_contact: float | None = None,
    drop_prob: np.ndarray | None = None,
    policy_cfg: dict[str, float] | None = None,
) -> dict[str, Any]:
    pr = _import_precision()
    cfg = policy_cfg or _RESCUE_POLICIES["low_quality"]
    h, w = gray_proc.shape[:2]
    d_ys, d_xs = np.where(main_drop_mask > 0)
    q = math.hypot(1.0, k_base)
    if d_ys.size:
        t_drop = (d_ys - (k_base * d_xs + b_base)) / q
        t_top = int(max(-0.90 * h, math.floor(float(np.min(t_drop)) - 6.0)))
        r_drop = ((d_xs - x0) + k_base * (d_ys - (k_base * x0 + b_base))) / q
        r_half = int(min(w, max(abs(float(np.min(r_drop))), abs(float(np.max(r_drop)))) + max(24.0, 0.08 * w_ref)))
    else:
        t_top = -max(32, int(round(0.5 * h)))
        r_half = int(round(0.65 * w_ref + 24.0))

    if drop_prob is None:
        drop_prob = cv2.GaussianBlur(main_drop_mask.astype(np.float32), (5, 5), 1.2)

    im_raw, d_rot, n_rot, p_rot, ib_rot, tv, rv = _rotated_grid_multiscale(
        gray_proc, main_drop_mask, needle_mask, drop_prob, k_base, b_base, x0, t_top, 2, r_half,
    )
    pyr, sigma_i = _build_grad_pyramid(im_raw, d_rot, n_rot, p_rot, ib_rot, tv)

    side_data = []
    for sign in (-1, 1):
        t_obs, r_pos_obs, z_obs, _g_obs, smeta = _track_side_multiscale(
            pyr, sigma_i, d_rot, n_rot, p_rot, ib_rot, tv, rv, w_ref, h_drop, sign,
        )
        if t_obs.size < 7:
            raise LocatorRejected(f"no continuous edge near contact ({smeta.get('reason', 'short')})", stage="S3_FLANKS")
        if float(smeta["support_fraction"]) < 0.70:
            raise LocatorRejected(f"low edge support fraction ({smeta['support_fraction']:.2f} < 0.70)", stage="S3_FLANKS")
        fit_w, ids_w, wt_w = _sidefit_obs(pr, t_obs, r_pos_obs, z_obs, w_ref, h_drop, 1.18, w_contact=w_contact)
        side_data.append((sign, t_obs, r_pos_obs, z_obs, fit_w, ids_w, wt_w, smeta))

    err = max(a[4][2] for a in side_data) / max(1.0, w_ref / 300.0)
    alpha = float(np.clip((err - 0.25) / 0.38, 0.0, 1.0))
    alpha = alpha * alpha * (3.0 - 2.0 * alpha)

    l_0 = max(0.48, w_ref * 0.0024)
    results = []
    warnings = []
    for sign, t_obs, r_pos_obs, z_obs, fit_w, ids_w, wt_w, smeta in side_data:
        theta_w, c_w, rms_w, model_w = fit_w
        fit_n = None
        ids_n = None
        wt_n = None
        theta = float(theta_w)
        contact_r_pos = float(c_w)
        rms = float(rms_w)
        model_n = None
        u_win_deg = 0.0
        if alpha > 0.0:
            fit_n, ids_n, wt_n = _sidefit_obs(pr, t_obs, r_pos_obs, z_obs, w_ref, h_drop, 0.78, w_contact=w_contact)
            win_gap = abs(float(theta_w) - float(fit_n[0]))
            if win_gap > cfg["max_win_gap"]:
                raise LocatorRejected(f"wide/near angle gap {win_gap:.2f} deg > {cfg['max_win_gap']:.2f}", stage="S4_FIT_QC")
            u_win_deg = 0.5 * win_gap
            theta = (1.0 - alpha) * float(theta_w) + alpha * float(fit_n[0])
            contact_r_pos = (1.0 - alpha) * float(c_w) + alpha * float(fit_n[1])
            rms = (1.0 - alpha) * float(rms_w) + alpha * float(fit_n[2])
            model_n = fit_n[3]
            warnings.append("宽窗偏离圆弧，已增加近端权重")

        sigma_edge = float(smeta["sigma_edge"])
        l_rms = max(l_0, min(1.20, math.hypot(l_0, 1.5 * sigma_edge)))
        if not (6.0 < theta < 174.0):
            raise LocatorRejected(f"angle out of range (theta={theta:.1f})", stage="S4_FIT_QC")
        r_signed = sign * contact_r_pos
        xc = x0 + r_signed / q
        yc = k_base * xc + b_base
        if not (0.0 < xc < w and 0.0 < yc < h):
            raise LocatorRejected(f"contact out of range (x={xc:.1f}, y={yc:.1f})", stage="S4_FIT_QC")
        if rms > l_rms:
            raise LocatorRejected(f"arc fit RMS {rms:.3f} > {l_rms:.3f} (L0={l_0:.3f}, se={sigma_edge:.2f})", stage="S4_FIT_QC")

        # Structural residual bias check (catches wrong-edge / reflection lock even at moderate RMS)
        res_signed = _circle_signed_residuals(t_obs[ids_w], r_pos_obs[ids_w], model_w)
        if res_signed is not None and res_signed.size >= 10:
            same_sign_frac = max(float(np.mean(res_signed >= 0.0)), float(np.mean(res_signed <= 0.0)))
            if same_sign_frac >= 0.85 and float(np.mean(np.abs(res_signed))) > 0.65 * l_rms:
                raise LocatorRejected(f"systematic arc residual bias (frac={same_sign_frac:.2f})", stage="S4_FIT_QC")

        use_ids = ids_n if (alpha >= 0.5 and ids_n is not None) else ids_w
        use_wt = wt_n if (alpha >= 0.5 and wt_n is not None) else wt_w
        use_model = model_n if (alpha >= 0.5 and model_n is not None) else model_w
        u_fit_deg, jk_ok = _block_bootstrap_u_fit(pr, t_obs[use_ids], r_pos_obs[use_ids], use_wt)

        # Alternate-scale angle difference check using matched wide window (missing evidence is conservative)
        e_scale_deg = 2.0
        e_scale_ok = False
        alt_t, alt_r = smeta["alt_t"], smeta["alt_r_pos"]
        if alt_t.size >= 7:
            try:
                fit_a, _ia, _wa = _sidefit_obs(pr, alt_t, alt_r, np.full(alt_t.size, 8.0), w_ref, h_drop, 1.18, w_contact=w_contact)
                e_scale_deg = abs(float(fit_a[0]) - float(theta_w))
                e_scale_ok = True
            except LocatorRejected:
                e_scale_deg = 2.0
                e_scale_ok = False

        sens = None if use_model is None else math.degrees(1.0 / max(1.0, math.sqrt(max(0.0, use_model[2] ** 2 - use_model[1] ** 2))))
        r_ids = sign * r_pos_obs[use_ids]
        t_ids = t_obs[use_ids]
        tx = x0 + r_ids / q - t_ids * (k_base / q)
        ty = (k_base * x0 + b_base) + r_ids * (k_base / q) + t_ids / q
        results.append({
            "angle": float(theta), "x": float(xc), "y": float(yc),
            "rms": float(rms), "rms_lim": round(l_rms, 3), "n": int(len(use_ids)),
            "sensitivity": sens,
            "model": use_model,
            "model_wide": model_w,
            "model_near": model_n,
            "alpha": float(alpha),
            "obs_t": t_obs,
            "obs_r_pos": r_pos_obs,
            "obs_z": z_obs,
            "ids_wide": ids_w,
            "ids_near": ids_n,
            "u_fit_deg": round(u_fit_deg, 4),
            "u_window_deg": round(u_win_deg, 4),
            "win_gap_deg": round(float(2.0 * u_win_deg), 4),
            "e_scale_deg": round(e_scale_deg, 4),
            "evidence_incomplete": bool((not jk_ok) or (not e_scale_ok)),
            "support_fraction": float(smeta["support_fraction"]),
            "sigma_chosen": float(smeta["sigma_chosen"]),
            "trace": np.column_stack([tx, ty]),
        })

    l_res, r_res = results
    return {
        "left": l_res, "right": r_res,
        "avg": 0.5 * (l_res["angle"] + r_res["angle"]),
        "k": float(k_base), "b": float(b_base),
        "width": float(abs(r_res["x"] - l_res["x"])),
        "source": source, "polarity": polarity,
        "warning": "；".join(dict.fromkeys(warnings)), "pooled": False,
        "noise": float(u_baseline_px),
    }


def _fixed_model_dtheta(model: tuple[float, float, float] | None, eps_normal: float) -> float | None:
    """Exact circle-intersection angle shift under normal baseline shift ``eps_normal``.

    Returns ``None`` if the circle ceases to intersect the perturbed baseline
    (never masks geometric instability as ``0.0``).
    """
    if model is None:
        return None
    _rc, tc, R = model
    if R <= 1e-6 or abs(tc) >= R or abs(tc - eps_normal) >= R:
        return None
    t0 = math.degrees(math.acos(np.clip(tc / R, -1.0, 1.0)))
    t1 = math.degrees(math.acos(np.clip((tc - eps_normal) / R, -1.0, 1.0)))
    return float(t1 - t0)


def _check_perturbation_qc(
    res: dict[str, Any],
    w_ref: float,
    h_drop: float,
    u_baseline_px: float,
    w_contact: float | None = None,
    policy_cfg: dict[str, float] | None = None,
) -> dict[str, Any]:
    """G5-A1 exact blended fixed-model sensitivity, G5-A2 smooth-taper refit, & honest G5-B uncertainty."""
    pr = _import_precision()
    cfg = policy_cfg or _RESCUE_POLICIES["low_quality"]
    eps_vals = (-0.5, 0.5)
    e_extras = []
    s_lr = []
    u_lr = []
    e_scales = []
    u_p = max(0.35, float(u_baseline_px))

    for side in ("left", "right"):
        sd = res[side]
        alpha = float(sd["alpha"])
        mw = sd.get("model_wide")
        mn = sd.get("model_near")
        d_refits = []
        side_extras = []
        for eps in eps_vals:
            df_w = _fixed_model_dtheta(mw, eps)
            if df_w is None:
                raise LocatorRejected(f"G5-A1 geometric non-intersection ({side}, eps={eps:+.1f})", stage="S5_PERTURB_QC")
            if alpha > 0.0:
                df_n = _fixed_model_dtheta(mn, eps)
                if df_n is None:
                    raise LocatorRejected(f"G5-A1 near geometric non-intersection ({side}, eps={eps:+.1f})", stage="S5_PERTURB_QC")
                d_fixed = (1.0 - alpha) * df_w + alpha * df_n
            else:
                d_fixed = df_w

            # G5-A2: smooth-taper refit on frozen original-coordinate observation pool
            try:
                fw_e, _, _ = _sidefit_obs(
                    pr, sd["obs_t"], sd["obs_r_pos"], sd["obs_z"], w_ref, h_drop, 1.18,
                    w_contact=w_contact, eps_shift=eps, frozen_idx=sd["ids_wide"],
                )
                th_e = float(fw_e[0])
                if alpha > 0.0 and sd.get("ids_near") is not None:
                    fn_e, _, _ = _sidefit_obs(
                        pr, sd["obs_t"], sd["obs_r_pos"], sd["obs_z"], w_ref, h_drop, 0.78,
                        w_contact=w_contact, eps_shift=eps, frozen_idx=sd["ids_near"],
                    )
                    th_e = (1.0 - alpha) * th_e + alpha * float(fn_e[0])
            except Exception as exc:
                raise LocatorRejected(f"G5-A2 smooth refit failed ({side}): {exc}", stage="S5_PERTURB_QC") from exc

            d_smooth = th_e - float(sd["angle"])
            side_extras.append(abs(d_smooth - d_fixed))
            d_refits.append(th_e)

        e_ex_side = max(side_extras)
        e_extras.append(e_ex_side)
        s_side = abs(d_refits[1] - d_refits[0])
        s_lr.append(s_side)
        e_sc = float(sd.get("e_scale_deg", 0.0))
        e_scales.append(e_sc)
        if e_sc > 4.5:
            raise LocatorRejected(f"multi-scale edge jump ({side}: {e_sc:.2f} deg > 4.50)", stage="S5_PERTURB_QC")

        u_alg = math.hypot(e_ex_side, 0.35 * e_sc)
        u_side = math.sqrt((s_side * u_p) ** 2 + float(sd["u_fit_deg"]) ** 2 + float(sd["u_window_deg"]) ** 2 + u_alg ** 2)
        u_lr.append(u_side)

    e_extra = float(max(e_extras))
    s_max = float(max(s_lr))
    e_px = float(max(e / max(s, 0.5) for e, s in zip(e_extras, s_lr)))
    if e_extra > cfg["max_e_extra"] or e_px > cfg["max_e_px"]:
        raise LocatorRejected(
            f"G5-A perturbation jump e_extra={e_extra:.2f} deg (lim {cfg['max_e_extra']:.2f}), e_px={e_px:.2f} (lim {cfg['max_e_px']:.2f})",
            stage="S5_PERTURB_QC",
        )

    u_theta = float(max(u_lr))
    if u_theta > cfg["max_u_theta"]:
        raise LocatorRejected(
            f"G5-B uncertainty u_theta={u_theta:.2f} deg > {cfg['max_u_theta']:.2f} (S={s_max:.2f}, uP={u_p:.2f})",
            stage="S5_PERTURB_QC",
        )

    win_gap_max = max(
        float(res["left"].get("win_gap_deg", 2.0 * float(res["left"]["u_window_deg"]))),
        float(res["right"].get("win_gap_deg", 2.0 * float(res["right"]["u_window_deg"]))),
    )
    evidence_incomplete = bool(res["left"].get("evidence_incomplete", False) or res["right"].get("evidence_incomplete", False))
    return {
        "e_extra_deg": round(e_extra, 4),
        "e_px": round(e_px, 4),
        "e_scale_deg": round(float(max(e_scales)), 4),
        "win_gap_max_deg": round(win_gap_max, 4),
        "evidence_incomplete": evidence_incomplete,
        "u_theta_deg": round(u_theta, 4),
        "u_left_deg": round(float(u_lr[0]), 4),
        "u_right_deg": round(float(u_lr[1]), 4),
        "sensitivity_deg_per_px": round(s_max, 4),
        "u_baseline_px": round(u_p, 4),
    }


def _strip_internal_fit_fields(res: dict[str, Any]) -> None:
    for side in ("left", "right"):
        for k_int in ("model", "model_wide", "model_near", "alpha", "obs_t", "obs_r_pos", "obs_z", "ids_wide", "ids_near"):
            res[side].pop(k_int, None)


def _quality_tier_for_qc(g5: dict[str, Any]) -> tuple[str, str]:
    std = _RESCUE_POLICIES["standard"]
    u_theta = float(g5["u_theta_deg"])
    meets_std = (
        u_theta <= std["max_u_theta"]
        and float(g5["e_extra_deg"]) <= std["max_e_extra"]
        and float(g5["e_px"]) <= std["max_e_px"]
        and float(g5.get("win_gap_max_deg", 0.0)) <= std["max_win_gap"]
        and not bool(g5.get("evidence_incomplete", False))
    )
    if meets_std:
        return "rescue_standard", ""
    if u_theta <= 3.5:
        return "rescue_low_quality", "低质量图救回，建议复核"
    return "rescue_exploratory", "探索性低质量救回（u_theta > 3.5°），必须人工复核"


def _resolve_policy(rescue_policy: str) -> dict[str, float]:
    if rescue_policy not in _RESCUE_POLICIES:
        raise ValueError(f"unknown rescue_policy {rescue_policy!r}; expected one of {tuple(_RESCUE_POLICIES)}")
    return _RESCUE_POLICIES[rescue_policy]


def _run_neural_pipeline(
    frame: np.ndarray,
    locator: DropLocator,
    valid_thresh: float,
    rescue_policy: str = "low_quality",
) -> tuple[dict[str, Any], float, dict[str, Any]]:
    cfg = _resolve_policy(rescue_policy)
    gray_orig = to_gray_u8(frame)
    h, w = gray_orig.shape[:2]
    pred = locator.predict(gray_orig)
    valid_prob = float(pred.valid_prob)
    v_info = validate_priors(pred, valid_thresh=valid_thresh)

    full_mask, main_drop_mask, _sec, needle_mask, drop_prob = _extract_components(pred)
    polarity = _detect_polarity(gray_orig, full_mask)
    gray_proc = cv2.bitwise_not(gray_orig) if polarity == "bright" else gray_orig

    k_base, b_base, u_base_px, base_case, base_info = _select_dual_hypothesis_baseline(
        gray_proc, gray_orig, pred, main_drop_mask, needle_mask,
        polarity=polarity, prior_conflict=bool(v_info.get("prior_conflict", False)),
    )

    x_l, x_r = pred.left_contact.x, pred.right_contact.x
    x0 = 0.5 * (x_l + x_r)
    w_contact, _w_body, h_drop, w_ref = _body_scales(main_drop_mask, x_l, x_r, k_base, b_base)

    res = _fit_masked_rotated(
        gray_proc, main_drop_mask, needle_mask, k_base, b_base,
        x0, w_ref, h_drop, polarity, base_case, u_base_px,
        w_contact=w_contact, drop_prob=drop_prob, policy_cfg=cfg,
    )

    sin_th = max(0.25, math.sin(math.radians(min(max(float(res["avg"]), 10.0), 170.0))))
    tol_c = min(10.0, max(4.0, 0.025 * w_ref)) + min(8.0, u_base_px / sin_th)
    for tag_c, side_k, x_nn in (("L", "left", x_l), ("R", "right", x_r)):
        xf, yf = float(res[side_k]["x"]), float(res[side_k]["y"])
        if not (2.0 <= xf <= w - 3.0 and 2.0 <= yf <= h - 3.0):
            raise LocatorRejected(f"refined {tag_c} contact outside safe frame ({xf:.1f}, {yf:.1f})", stage="S5_PERTURB_QC")
        if abs(xf - x_nn) > tol_c:
            raise LocatorRejected(f"contact prior mismatch ({tag_c}={abs(xf - x_nn):.1f} > {tol_c:.1f})", stage="S5_PERTURB_QC")

    g5 = _check_perturbation_qc(res, w_ref, h_drop, u_base_px, w_contact=w_contact, policy_cfg=cfg)
    edge_sup = [round(float(res["left"]["support_fraction"]), 4), round(float(res["right"]["support_fraction"]), 4)]
    _strip_internal_fit_fields(res)

    q_tier, tier_warn = _quality_tier_for_qc(g5)
    if tier_warn:
        res["warning"] = f"{res['warning']}；{tier_warn}" if res["warning"] else tier_warn

    res["locator"] = "onnx"
    res["quality_tier"] = q_tier
    res["valid_prob"] = valid_prob
    res["fallback_reason"] = None
    res["u_theta_deg"] = g5["u_theta_deg"]
    res["u_left_deg"] = g5["u_left_deg"]
    res["u_right_deg"] = g5["u_right_deg"]
    res["u_baseline_px"] = g5["u_baseline_px"]
    res["u_baseline_deg"] = g5["u_theta_deg"]
    res["sensitivity_deg_per_px"] = g5["sensitivity_deg_per_px"]
    res["e_extra_deg"] = g5["e_extra_deg"]
    res["e_px"] = g5["e_px"]
    res["evidence_incomplete"] = bool(g5.get("evidence_incomplete", False))
    res["edge_support_fraction"] = edge_sup
    res["uncertainty_calibrated"] = False
    res["baseline_case"] = base_case
    res["baseline_info"] = base_info
    res["retracted_residue_exempt"] = bool(v_info.get("retracted_residue_exempt", False))
    res["neural_baseline"] = {"k": pred.baseline.k, "b": pred.baseline.b, "mad_px": pred.baseline.mad_px}
    if pred.optical_baseline is not None:
        res["neural_optical_baseline"] = {"k": pred.optical_baseline.k, "b": pred.optical_baseline.b, "mad_px": pred.optical_baseline.mad_px}
    res["neural_contacts"] = {"left": [pred.left_contact.x, pred.left_contact.y], "right": [pred.right_contact.x, pred.right_contact.y]}
    return res, valid_prob, {"stage": "PASS_ONNX", "base_case": base_case, "quality_tier": q_tier, "g5": g5}


def diagnose_frame(
    frame: np.ndarray,
    locator: DropLocator,
    valid_thresh: float = 0.90,
    rescue_policy: str = "low_quality",
) -> dict[str, Any]:
    """Return rich stage-by-stage diagnostic telemetry WITHOUT swallowing fields on failure."""
    cfg = _resolve_policy(rescue_policy)
    gray_orig = to_gray_u8(frame)
    diag: dict[str, Any] = {
        "stage": "S0_UNAVAILABLE", "ok": False, "quality_tier": "rejected",
        "valid_prob": None, "quality": None,
        "base_case": None, "angle_avg": None, "detail": "", "W_body": None, "W_contact": None,
        "H_drop": None, "opt_mode": None, "cusp_dy": None, "cusp_strength": None,
        "e_img": None, "fit_rms": None, "e_extra_deg": None, "e_px": None,
        "u_theta_deg": None, "edge_support_fraction": None,
        "prior_conflict": None, "retracted_residue_exempt": False,
        "n_phys_kb": None, "n_opt_kb": None,
    }
    try:
        pred = locator.predict(gray_orig)
    except LocatorUnavailable as exc:
        diag["detail"] = str(exc)
        return diag

    diag["valid_prob"] = round(float(pred.valid_prob), 4)
    if pred.quality is not None:
        diag["quality"] = {
            "has_drop": round(pred.quality.has_drop, 3),
            "extra_drop": round(pred.quality.extra_drop, 3),
            "drop_clipped": round(pred.quality.drop_clipped, 3),
            "contact_occluded": round(pred.quality.contact_occluded, 3),
        }
    diag["n_phys_kb"] = [round(pred.baseline.k, 4), round(pred.baseline.b, 2)]
    if pred.optical_baseline is not None:
        diag["n_opt_kb"] = [round(pred.optical_baseline.k, 4), round(pred.optical_baseline.b, 2)]

    try:
        v_info = validate_priors(pred, valid_thresh=valid_thresh)
        diag["prior_conflict"] = bool(v_info.get("prior_conflict", False))
        diag["retracted_residue_exempt"] = bool(v_info.get("retracted_residue_exempt", False))
    except LocatorRejected as exc:
        diag["stage"] = exc.stage
        diag["detail"] = str(exc)
        try:
            _fm, md, _sc, _nm, _pr = _extract_components(pred)
            wc, wb, hd, _wr = _body_scales(md, pred.left_contact.x, pred.right_contact.x, pred.baseline.k, pred.baseline.b)
            diag["W_contact"], diag["W_body"], diag["H_drop"] = round(wc, 1), round(wb, 1), round(hd, 1)
        except Exception:
            pass
        return diag

    full_mask, main_drop_mask, _sec, needle_mask, drop_prob = _extract_components(pred)
    polarity = _detect_polarity(gray_orig, full_mask)
    gray_proc = cv2.bitwise_not(gray_orig) if polarity == "bright" else gray_orig
    x_l, x_r = pred.left_contact.x, pred.right_contact.x
    x0 = 0.5 * (x_l + x_r)

    try:
        k_base, b_base, u_base_px, base_case, base_info = _select_dual_hypothesis_baseline(
            gray_proc, gray_orig, pred, main_drop_mask, needle_mask,
            polarity=polarity, prior_conflict=bool(diag["prior_conflict"]),
        )
        diag["base_case"] = base_case
        diag["opt_mode"] = base_info["opt"]["mode"] if base_info.get("opt") else None
        diag["cusp_dy"] = base_info.get("cusp_dy")
        diag["cusp_strength"] = base_info.get("cusp_strength")
        diag["e_img"] = base_info.get("e_img")
        diag["W_body"] = base_info.get("W_body")
        diag["W_contact"] = base_info.get("W_contact")
        diag["H_drop"] = base_info.get("H_drop")
    except LocatorRejected as exc:
        diag["stage"] = exc.stage
        diag["detail"] = str(exc)
        return diag

    w_contact, _wb, h_drop, w_ref = _body_scales(main_drop_mask, x_l, x_r, k_base, b_base)
    try:
        res = _fit_masked_rotated(
            gray_proc, main_drop_mask, needle_mask, k_base, b_base,
            x0, w_ref, h_drop, polarity, base_case, u_base_px,
            w_contact=w_contact, drop_prob=drop_prob, policy_cfg=cfg,
        )
        diag["fit_rms"] = [round(res["left"]["rms"], 3), round(res["right"]["rms"], 3)]
        diag["angle_avg"] = round(float(res["avg"]), 3)
        diag["edge_support_fraction"] = [round(float(res["left"]["support_fraction"]), 4), round(float(res["right"]["support_fraction"]), 4)]
    except LocatorRejected as exc:
        diag["stage"] = exc.stage
        diag["detail"] = str(exc)
        return diag

    h, w = gray_orig.shape[:2]
    sin_th = max(0.25, math.sin(math.radians(min(max(float(res["avg"]), 10.0), 170.0))))
    tol_c = min(10.0, max(4.0, 0.025 * w_ref)) + min(8.0, u_base_px / sin_th)
    for tag_c, side_k, x_nn in (("L", "left", x_l), ("R", "right", x_r)):
        xf, yf = float(res[side_k]["x"]), float(res[side_k]["y"])
        if not (2.0 <= xf <= w - 3.0 and 2.0 <= yf <= h - 3.0):
            diag["stage"] = "S5_PERTURB_QC"
            diag["detail"] = f"refined {tag_c} contact outside safe frame ({xf:.1f}, {yf:.1f})"
            return diag
        if abs(xf - x_nn) > tol_c:
            diag["stage"] = "S5_PERTURB_QC"
            diag["detail"] = f"contact prior mismatch ({tag_c}={abs(xf - x_nn):.1f} > {tol_c:.1f})"
            return diag

    try:
        g5 = _check_perturbation_qc(res, w_ref, h_drop, u_base_px, w_contact=w_contact, policy_cfg=cfg)
        diag["e_extra_deg"] = g5["e_extra_deg"]
        diag["e_px"] = g5["e_px"]
        diag["u_theta_deg"] = g5["u_theta_deg"]
        diag["u_baseline_deg"] = g5["u_theta_deg"]
        diag["evidence_incomplete"] = bool(g5.get("evidence_incomplete", False))
        diag["quality_tier"], _tw = _quality_tier_for_qc(g5)
        diag["stage"] = "PASS_ONNX"
        diag["ok"] = True
        return diag
    except LocatorRejected as exc:
        diag["stage"] = exc.stage
        diag["detail"] = str(exc)
        return diag


def measure_with_locator(
    frame: np.ndarray,
    locator: DropLocator | None = None,
    plane: tuple[float, float, str, float] | None = None,
    valid_thresh: float = 0.90,
    mode: str = "hybrid",
    rescue_policy: str = "low_quality",
) -> dict[str, Any]:
    """Measure sessile contact angle in ``hybrid`` (neural-first) or ``rescue`` (physics-first) mode."""
    pr = _import_precision()
    if plane is not None:
        res = pr.measure(frame, plane=plane)
        res["locator"] = "manual"
        res["quality_tier"] = "manual"
        res["fallback_reason"] = None
        return res

    if mode == "rescue":
        try:
            res = pr.measure(frame, plane=None)
            res["locator"] = "physics_primary"
            res["quality_tier"] = "precision_primary"
            res["u_theta_deg"] = None
            res["uncertainty_calibrated"] = False
            res["fallback_reason"] = None
            return res
        except pr.Unmeasurable as phys_exc:
            if locator is None:
                raise
            try:
                res_n, _vp, _info = _run_neural_pipeline(frame, locator, valid_thresh=valid_thresh, rescue_policy=rescue_policy)
                res_n["locator"] = "onnx_rescue"
                res_n["physics_error"] = str(phys_exc)
                return res_n
            except (LocatorUnavailable, LocatorRejected, pr.Unmeasurable):
                raise phys_exc

    if mode != "hybrid":
        raise ValueError(f"unknown mode {mode!r}; expected 'hybrid' or 'rescue'")

    valid_prob: float | None = None
    fallback_reason: str | None = None
    if locator is None:
        fallback_reason = "no_locator"
    else:
        try:
            res_n, _vp, _info = _run_neural_pipeline(frame, locator, valid_thresh=valid_thresh, rescue_policy=rescue_policy)
            return res_n
        except (LocatorUnavailable, LocatorRejected, pr.Unmeasurable) as exc:
            stage = getattr(exc, "stage", type(exc).__name__)
            fallback_reason = f"{stage}: {exc}"

    res = pr.measure(frame, plane=None)
    res["locator"] = "physics_fallback"
    res["quality_tier"] = "precision_primary"
    res["u_theta_deg"] = None
    res["uncertainty_calibrated"] = False
    res["valid_prob"] = valid_prob
    res["fallback_reason"] = fallback_reason
    return res
