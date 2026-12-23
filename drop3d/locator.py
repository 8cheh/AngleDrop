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
    xs, ys = hm_to_orig(col_u[keep], v_vals[keep], meta)
    k, b, mad_px = _irls_line_fit(xs, ys)
    return BaselineDecode(k=k, b=b, n_cols=int(keep.sum()), mad_px=mad_px, col_u=col_u[keep], col_v=v_vals[keep])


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
        if q_attr.extra_drop > max_defect_prob:
            raise LocatorRejected(f"quality.extra_drop {q_attr.extra_drop:.3f} > {max_defect_prob:.2f}", stage="S1_VALIDATE")
        if q_attr.drop_clipped > max_defect_prob:
            raise LocatorRejected(f"quality.drop_clipped {q_attr.drop_clipped:.3f} > {max_defect_prob:.2f}", stage="S1_VALIDATE")
        if q_attr.contact_occluded > max_defect_prob:
            raise LocatorRejected(f"quality.contact_occluded {q_attr.contact_occluded:.3f} > {max_defect_prob:.2f}", stage="S1_VALIDATE")

    u0, v0, u1, v1 = meta.active_hm_box
    roi_mask = pred.seg_mask[v0:v1, u0:u1]
    drop_bin = (roi_mask == 1).astype(np.uint8)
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

    # Separate real secondary drops / hanging pendants from flat horizon smudges
    main_y_top = int(stats[main_id, cv2.CC_STAT_TOP])
    sec_area_total = 0
    secondary_suspect = False
    for area, cid in order[1:]:
        sec_area_total += area
        y_c = int(stats[cid, cv2.CC_STAT_TOP])
        w_c = int(stats[cid, cv2.CC_STAT_WIDTH])
        h_c = int(stats[cid, cv2.CC_STAT_HEIGHT])
        fill_r = area / float(max(1, w_c * h_c))
        is_compact_drop = (area >= max(10, int(round(0.12 * main_area)))) and (h_c >= 5) and (fill_r >= 0.42)
        is_pendant_above = (area >= max(10, int(round(0.06 * main_area)))) and (y_c + h_c <= main_y_top + 4)
        if is_compact_drop or is_pendant_above:
            secondary_suspect = True
            raise LocatorRejected(
                f"secondary drop/pendant detected (area={area}, main={main_area}, fill={fill_r:.2f})",
                stage="S1_VALIDATE",
            )
    if sec_area_total / float(max(1, n_drop)) > 0.35:
        raise LocatorRejected(f"fragmented drop mask (main={main_area / n_drop:.2f})", stage="S1_VALIDATE")

    lc, rc = pred.left_contact, pred.right_contact
    for tag, c in (("left", lc), ("right", rc)):
        if not (-1.0 <= c.x <= w and -1.0 <= c.y <= h):
            raise LocatorRejected(f"{tag} contact out of bounds ({c.x:.1f}, {c.y:.1f})", stage="S1_VALIDATE")
        if c.sigma_hm > 2.6:
            raise LocatorRejected(f"{tag} contact heatmap diffuse (sigma={c.sigma_hm:.2f})", stage="S1_VALIDATE")
        if c.second_peak_ratio > 0.70:
            raise LocatorRejected(f"{tag} contact peak ambiguous (ratio={c.second_peak_ratio:.2f})", stage="S1_VALIDATE")

    main_cols = np.where(np.any(main_cc, axis=0))[0]
    w_body_hm = int(main_cols[-1] - main_cols[0] + 1) if main_cols.size else 0
    if rc.x <= lc.x or (rc.x - lc.x) < max(14.0, 0.045 * w) or w_body_hm < 0.10 * (u1 - u0):
        raise LocatorRejected(
            f"invalid contact/body span (contact={rc.x - lc.x:.1f}px, body_hm={w_body_hm}, w={w})",
            stage="S1_VALIDATE",
        )

    k, b = pred.baseline.k, pred.baseline.b
    if not (math.isfinite(k) and math.isfinite(b)) or abs(k) > 0.36:
        raise LocatorRejected(f"invalid neural baseline slope k={k:.4f}", stage="S1_VALIDATE")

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
        "secondary_suspect": secondary_suspect,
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
) -> tuple[float, float, int, str] | None:
    """Detect optical horizon edge via multi-scale step score or blur-robust 50% crossing."""
    o1, o2, o3 = max(3, round(h * 0.022)), max(6, round(h * 0.045)), max(9, round(h * 0.068))
    y_lo_c = max(o3 + 2, y_lo)
    y_hi_c = min(h - 12, y_hi)
    if y_hi_c - y_lo_c < 6:
        return None
    expected_sgn = 1.0 if polarity == "bright" else -1.0

    # 1. Multi-scale step scoring (handles sharp AND moderately defocused horizons)
    best_sc = -1.0
    best_y = None
    best_sgn = 0
    for sigma_y, span in ((1.0, max(2, round(0.004 * h))), (2.2, max(5, round(0.010 * h))), (4.0, max(10, round(0.020 * h)))):
        hi_s = min(h - span - 2, y_hi_c)
        if hi_s <= y_lo_c + 2:
            continue
        smooth = cv2.GaussianBlur(strip[:, None], (1, 0), 0, sigmaY=sigma_y).ravel()
        grad = np.diff(smooth)
        mag = np.abs(grad)
        ys = np.arange(y_lo_c, hi_s)
        above = np.median(np.stack([smooth[ys - o1], smooth[ys - o2], smooth[ys - o3]]), axis=0)
        jump = smooth[ys + span] - above
        contrast = jump * np.sign(grad[ys])
        # Only accept transitions matching polarity or strong contrast
        scale_mag = mag[ys] * math.sqrt(sigma_y)
        score = np.minimum(scale_mag, np.maximum(0.0, contrast) * 0.55)
        score /= 1.0 + np.abs(smooth[ys - span] - above) / np.maximum(15.0, np.abs(jump))
        j = int(np.argmax(score))
        yp = int(ys[j])
        if float(score[j]) > 3.5 and float(contrast[j]) > 14.0:
            if float(score[j]) > best_sc:
                a, bv, cv_ = float(mag[yp - 1]), float(mag[yp]), float(mag[yp + 1])
                delta = 0.5 * (a - cv_) / min(-0.001, a - 2.0 * bv + cv_)
                best_y = yp + 0.5 + float(np.clip(delta, -0.5, 0.5))
                best_sc = float(score[j])
                best_sgn = 1 if grad[yp] >= 0 else -1

    if best_y is not None:
        return best_y, best_sc, best_sgn, "multiscale"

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
    if amp < 24.0:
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
    # Pick crossing closest to broad derivative peak with expected polarity
    grad_b = np.diff(smooth_b)[y_lo_c : y_hi_c] * expected_sgn
    j_broad = int(np.argmax(grad_b))
    y_broad = y_lo_c + j_broad + 0.5
    k_idx = int(cross[int(np.argmin(np.abs((y_lo_c + cross) - y_broad)))])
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
        hit = _strip_edge_multiscale(strip, y_lo, y_hi, h, polarity)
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
    traces: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    opt: dict[str, Any] | None,
    k_ref: float,
    b_ref: float,
    x0: float,
    r_vals: np.ndarray,
    t_vals: np.ndarray,
    h_drop: float,
) -> dict[str, Any] | None:
    """Independent ``E_img`` flank-termination evidence below optical horizon ``O_img``."""
    if opt is None:
        return None
    pr = _import_precision()
    q_ref = math.hypot(1.0, k_ref)
    t_ends = []
    n_t, n_r = im_rot.shape
    gr = im_rot[:, 2:] - im_rot[:, :-2]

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
        # Extrapolate downward from optical horizon across [O - 4, O + 22] px
        x_side = x0 + sign * float(np.median(r_pos[ids])) / q_ref
        y_opt = opt["k"] * x_side + opt["b"]
        y_ref = k_ref * x_side + b_ref
        t_opt = (y_opt - y_ref) / q_ref
        t_probe = np.arange(math.floor(t_opt - 4.0), math.ceil(t_opt + 22.0) + 1, dtype=np.float64)
        g_prof = []
        t_prof = []
        for tp in t_probe:
            rad = R * R - (tp - tc) ** 2
            if rad <= 1.0:
                break
            rp = sign * (rc + math.sqrt(rad))
            ri = int(np.searchsorted(t_vals, tp))
            ci = int(np.searchsorted(r_vals, rp))
            if not (0 <= ri < n_t and 2 <= ci < n_r - 2):
                break
            local = gr[ri, max(0, ci - 3) : min(n_r - 2, ci + 2)] * sign
            if local.size == 0:
                break
            g_prof.append(float(np.max(local)))
            t_prof.append(float(tp))
        if len(g_prof) < 8:
            return None
        ga = np.asarray(g_prof, dtype=np.float64)
        ta = np.asarray(t_prof, dtype=np.float64)
        g_hi = float(np.median(pwr[ids]))
        if g_hi < 6.0:
            return None
        # Sustained drop below 35% of upper flank gradient
        below_t = ga < 0.35 * g_hi
        found = None
        for idx in range(len(below_t) - 3):
            if np.all(below_t[idx : idx + 3]) and ta[idx] >= t_opt + 1.5:
                found = float(ta[idx])
                break
        if found is None:
            return None
        t_ends.append(found - t_opt)  # offset BELOW optical horizon (px)

    if len(t_ends) != 2 or abs(t_ends[0] - t_ends[1]) > 3.0:
        return None
    drop_off = 0.5 * (t_ends[0] + t_ends[1])
    if not (2.0 <= drop_off <= 22.0):
        return None
    return {"offset_below_opt_px": float(drop_off), "lr_offsets": [round(t_ends[0], 2), round(t_ends[1], 2)]}


def _select_dual_hypothesis_baseline(
    gray_proc: np.ndarray,
    gray_orig: np.ndarray,
    pred: LocatorPrediction,
    main_drop_mask: np.ndarray,
    needle_mask: np.ndarray,
    polarity: str,
    prior_conflict: bool = False,
) -> tuple[float, float, float, str, dict[str, Any]]:
    """Conservative G3 baseline selector combining ``O_img``, ``C_img``, ``E_img``, and dual-baseline priors."""
    h, w = gray_orig.shape[:2]
    k_nn, b_nn = pred.baseline.k, pred.baseline.b
    x_l, x_r = pred.left_contact.x, pred.right_contact.x
    x0 = 0.5 * (x_l + x_r)
    w_contact, w_body, h_drop, w_ref = _body_scales(main_drop_mask, x_l, x_r, k_nn, b_nn)

    opt = _refine_optical_horizon(gray_orig, pred, main_drop_mask, needle_mask, polarity=polarity)
    if opt is not None:
        d_l = (k_nn * x_l + b_nn) - (opt["k"] * x_l + opt["b"])
        d_r = (k_nn * x_r + b_nn) - (opt["k"] * x_r + opt["b"])
        D = 0.5 * (d_l + d_r)
    else:
        d_l = d_r = D = 0.0

    # Dual-baseline neural relative offset delta_N (when Stage 2.2 4-ch model is present)
    delta_n = None
    if pred.optical_baseline is not None:
        k_on, b_on = pred.optical_baseline.k, pred.optical_baseline.b
        q_on = math.hypot(1.0, k_on)
        dn_l = ((k_nn * x_l + b_nn) - (k_on * x_l + b_on)) / q_on
        dn_r = ((k_nn * x_r + b_nn) - (k_on * x_r + b_on)) / q_on
        delta_n = 0.5 * (dn_l + dn_r)

    # Cusp + termination rotated grid sized by W_ref/H_drop (NOT narrow contact chord!)
    t_lo = -max(28, int(round(max(0.14 * h, 0.78 * h_drop))))
    t_hi = max(24, int(round(0.08 * h)))
    r_half = int(min(w, round(0.60 * w_ref + max(20.0, 0.06 * w))))
    im_c, d_c, n_c, ib_c, tv_c, rv_c = _rotated_grid(gray_proc, main_drop_mask, needle_mask, k_nn, b_nn, x0, t_lo, t_hi, r_half)
    cusp_traces = _extract_flanks_tracked(im_c, d_c, n_c, ib_c, tv_c, rv_c, w_ref, h_drop, allow_below_baseline=True)
    dy, strength, dy_l, dy_r, mir_l, mir_r, cusp_kind = _cusp_junction(cusp_traces, h)
    e_img = _detect_flank_termination(im_c, cusp_traces, opt, k_nn, b_nn, x0, rv_c, tv_c, h_drop)

    info: dict[str, Any] = {
        "opt": opt,
        "d_l": round(float(d_l), 3),
        "d_r": round(float(d_r), 3),
        "D": round(float(D), 3),
        "delta_n": round(float(delta_n), 3) if delta_n is not None else None,
        "cusp_dy": round(float(dy), 3),
        "cusp_strength": round(float(strength), 3),
        "cusp_kind": cusp_kind,
        "cusp_dy_lr": [round(float(dy_l), 2), round(float(dy_r), 2)],
        "mirror_lr": [bool(mir_l), bool(mir_r)],
        "e_img": e_img,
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

    # Candidate C_img (strong bilateral reflection cusp)
    c_valid_vs_opt = False
    if b_c is not None and opt is not None:
        co_l = (k_nn * x_l + b_c) - (opt["k"] * x_l + opt["b"])
        co_r = (k_nn * x_r + b_c) - (opt["k"] * x_r + opt["b"])
        if 2.0 <= co_l <= 24.0 and 2.0 <= co_r <= 24.0:
            c_valid_vs_opt = True
        elif max(abs(co_l), abs(co_r)) < 2.0:
            return opt["k"], opt["b"], _line_sigma_y(opt, x0), f"neural_horizon_{opt['mode']}", info
    elif b_c is not None and strength >= 0.22:
        return k_nn, b_c, max(0.6, float(pred.baseline.mad_px)), "neural_cusp_no_opt", info

    # Case 1: Validated bilateral cusp below optical horizon
    if c_valid_vs_opt and b_c is not None:
        # Guard against strong disagreement with independent E_img (> 3.5 px)
        if e_img is not None:
            e_off = e_img["offset_below_opt_px"]
            c_off = 0.5 * (((k_nn * x_l + b_c) - (opt["k"] * x_l + opt["b"])) + ((k_nn * x_r + b_c) - (opt["k"] * x_r + opt["b"])))  # type: ignore[index]
            if abs(e_off - c_off) > 4.0 and strength < 0.25:
                raise LocatorRejected(f"candidate_ambiguity (cusp={c_off:.1f} vs e_img={e_off:.1f})", stage="S2_BASELINE")
        return k_nn, b_c, max(0.55, float(pred.baseline.mad_px)), "neural_cusp", info

    # Case 2: Independent flank termination E_img corroborated by P_delta / N_phys
    if e_img is not None and opt is not None:
        e_off = float(e_img["offset_below_opt_px"])
        q_opt = math.hypot(1.0, opt["k"])
        ref_off = float(delta_n) if delta_n is not None else (D / q_opt)
        if abs(e_off - ref_off) <= 3.5:
            b_e = opt["b"] + e_off * q_opt
            return opt["k"], b_e, max(0.6, _line_sigma_y(opt, x0)), "neural_termination_eimg", info

    # Case 3: Optical horizon O_img (bilateral or validated un-locked single-side)
    if opt is not None:
        sig_far = max(float(opt.get("sigma_y_l", 0.5)), float(opt.get("sigma_y_r", 0.5)))
        d_opt = None
        if pred.optical_baseline is not None:
            k_on, b_on = pred.optical_baseline.k, pred.optical_baseline.b
            d_opt = max(
                abs((k_on * x_l + b_on) - (opt["k"] * x_l + opt["b"])),
                abs((k_on * x_r + b_on) - (opt["k"] * x_r + opt["b"])),
            )
            info["d_opt"] = round(float(d_opt), 3)
        if opt["mode"] == "single_side":
            if sig_far <= 4.0 and not c_valid_vs_opt:
                if delta_n is not None and d_opt is not None:
                    if not (d_opt <= 4.0 and abs(delta_n) <= 5.0 and e_img is None):
                        raise LocatorRejected(
                            f"single_side optical disagrees with dual-base (d_opt={d_opt:.2f}, delta_N={delta_n:.2f})",
                            stage="S2_BASELINE",
                        )
                return opt["k"], opt["b"], sig_far, "neural_horizon_single_side", info
        else:
            # Bilateral optical horizon
            near_zero_dn = (delta_n is not None and d_opt is not None and d_opt <= 4.0 and abs(delta_n) <= 5.0 and e_img is None)
            near_zero_d = (max(abs(d_l), abs(d_r)) <= 4.0)
            strong_opt_override = (
                prior_conflict
                and opt["n_left"] >= 6
                and opt["n_right"] >= 6
                and opt["mad"] <= 1.5
                and (delta_n is None or (d_opt is not None and d_opt <= 4.0 and abs(delta_n) <= 5.0))
                and e_img is None
                and not c_valid_vs_opt
            )
            if near_zero_dn or near_zero_d or strong_opt_override:
                return opt["k"], opt["b"], sig_far, f"neural_horizon_{opt['mode']}", info

    raise LocatorRejected(
        f"baseline uncertain (opt={opt['mode'] if opt else None}, D={D:.2f}, dL={d_l:.2f}, dR={d_r:.2f}, "
        f"dN={delta_n}, cusp={dy:.2f}/{cusp_kind}, str={strength:.2f}, e_img={e_img})",
        stage="S2_BASELINE",
    )


# --------------------------------------------------------------------------- #
# Operator 2: Physics-aware arc fit with cumulative arc length support
# --------------------------------------------------------------------------- #
def _cumulative_arc_length(t_arr: np.ndarray, r_arr: np.ndarray) -> float:
    if t_arr.size < 2:
        return 0.0
    dt = np.diff(t_arr)
    dr = np.diff(r_arr)
    return float(np.sum(np.hypot(dt, dr)))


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
    """Weighted circle/line blend supporting superhydrophobic >165 deg and shallow <25 deg drops.

    Uses a local capillary fitting span bounded by ``h_drop`` and ``w_fit`` so
    large ``Bo > 0`` superhydrophobic drops are not flattened by the equator,
    plus an adaptive per-side gradient floor ``p_th in [1.5, 4.0]``.
    """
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
) -> dict[str, Any]:
    pr = _import_precision()
    h, w = gray_proc.shape[:2]
    d_ys, d_xs = np.where(main_drop_mask > 0)
    q = math.hypot(1.0, k_base)
    if d_ys.size:
        t_drop = (d_ys - (k_base * d_xs + b_base)) / q
        t_top = int(max(-0.88 * h, math.floor(float(np.min(t_drop)) - 4.0)))
        r_drop = ((d_xs - x0) + k_base * (d_ys - (k_base * x0 + b_base))) / q
        r_half = int(min(w, max(abs(float(np.min(r_drop))), abs(float(np.max(r_drop)))) + max(20.0, 0.08 * w_ref)))
    else:
        t_top = -max(32, int(round(0.5 * h)))
        r_half = int(round(0.65 * w_ref + 24.0))

    im_rot, d_rot, n_rot, ib_rot, tv, rv = _rotated_grid(gray_proc, main_drop_mask, needle_mask, k_base, b_base, x0, t_top, 2, r_half)
    traces = _extract_flanks_tracked(im_rot, d_rot, n_rot, ib_rot, tv, rv, w_ref, h_drop, allow_below_baseline=False)

    pairs = []
    for sign, (r_pos, p, t_arr) in zip((-1, 1), traces):
        fit, ids = _sidefit_masked(pr, t_arr, r_pos, p, w_ref, h_drop, 1.18, w_contact=w_contact)
        pairs.append((sign, t_arr, r_pos, p, fit, ids))

    err = max(a[4][2] for a in pairs) / max(1.0, w_ref / 300.0)
    alpha = float(np.clip((err - 0.25) / 0.38, 0.0, 1.0))
    alpha = alpha * alpha * (3.0 - 2.0 * alpha)

    results = []
    warnings = []
    rms_lim = max(0.48, w_ref * 0.0024)
    for sign, t_arr, r_pos, p, fit, ids in pairs:
        theta, contact_r_pos, rms, model = fit
        if alpha > 0.0:
            near, short = _sidefit_masked(pr, t_arr, r_pos, p, w_ref, h_drop, 0.78, w_contact=w_contact)
            theta, contact_r_pos, rms = [(1.0 - alpha) * a + alpha * z for a, z in zip(fit[:3], near[:3])]
            if alpha >= 0.5:
                model, ids = near[3], short
            warnings.append("宽窗偏离圆弧，已增加近端权重")

        r_signed = sign * contact_r_pos
        xc = x0 + r_signed / q
        yc = k_base * xc + b_base
        if not (6.0 < theta < 174.0) or not (0.0 < xc < w) or not (0.0 < yc < h):
            raise LocatorRejected(f"angle/contact out of range (theta={theta:.1f}, x={xc:.1f}, y={yc:.1f})", stage="S4_FIT_QC")
        if rms > rms_lim:
            raise LocatorRejected(f"arc fit RMS {rms:.3f} > {rms_lim:.3f}", stage="S4_FIT_QC")
        sens = None if model is None else math.degrees(1.0 / max(1.0, math.sqrt(max(0.0, model[2] ** 2 - model[1] ** 2))))
        r_ids = sign * r_pos[ids]
        t_ids = t_arr[ids]
        tx = x0 + r_ids / q - t_ids * (k_base / q)
        ty = (k_base * x0 + b_base) + r_ids * (k_base / q) + t_ids / q
        results.append({
            "angle": float(theta), "x": float(xc), "y": float(yc),
            "rms": float(rms), "n": int(len(ids)), "sensitivity": sens,
            "model": model,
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


def _fixed_model_dtheta(model: tuple[float, float, float] | None, eps_normal: float) -> float:
    """Exact circle-intersection angle shift under normal baseline shift ``eps_normal``."""
    if model is None:
        return 0.0
    _rc, tc, R = model
    if R <= 1e-6 or abs(tc) >= R or abs(tc - eps_normal) >= R:
        return 0.0
    t0 = math.degrees(math.acos(np.clip(tc / R, -1.0, 1.0)))
    t1 = math.degrees(math.acos(np.clip((tc - eps_normal) / R, -1.0, 1.0)))
    return float(t1 - t0)


def _check_perturbation_qc(
    gray_proc: np.ndarray,
    main_drop_mask: np.ndarray,
    needle_mask: np.ndarray,
    res: dict[str, Any],
    k_base: float,
    b_base: float,
    x0: float,
    w_ref: float,
    h_drop: float,
    polarity: str,
    base_case: str,
    u_baseline_px: float,
    max_e_extra: float = 0.8,
    max_u_theta: float = 2.5,
    w_contact: float | None = None,
) -> dict[str, float]:
    """G5-A algorithmic stability vs fixed-circle + G5-B propagated uncertainty."""
    q_b = math.hypot(1.0, k_base)
    eps_vals = (-0.5, 0.5)
    e_extras = []
    d_refit_lr: list[list[float]] = [[], []]
    for eps in eps_vals:
        b_pert = b_base + eps * q_b
        rp = _fit_masked_rotated(
            gray_proc, main_drop_mask, needle_mask, k_base, b_pert,
            x0, w_ref, h_drop, polarity, base_case, u_baseline_px,
            w_contact=w_contact,
        )
        for s_idx, side in enumerate(("left", "right")):
            d_refit = float(rp[side]["angle"]) - float(res[side]["angle"])
            d_fixed = _fixed_model_dtheta(res[side].get("model"), eps)
            e_extras.append(abs(d_refit - d_fixed))
            d_refit_lr[s_idx].append(float(rp[side]["angle"]))

    e_extra = float(max(e_extras)) if e_extras else 0.0
    if e_extra > max_e_extra:
        raise LocatorRejected(f"G5-A perturbation jump e_extra={e_extra:.2f} deg > {max_e_extra:.2f}", stage="S5_PERTURB_QC")

    s_l = abs(d_refit_lr[0][1] - d_refit_lr[0][0])
    s_r = abs(d_refit_lr[1][1] - d_refit_lr[1][0])
    s_max = max(s_l, s_r)
    u_p = max(0.35, float(u_baseline_px))
    max_rms = max(float(res["left"]["rms"]), float(res["right"]["rms"]))
    u_theta = math.hypot(s_max * u_p, 0.5 * max_rms * s_max)
    if u_theta > max_u_theta:
        raise LocatorRejected(f"G5-B uncertainty u_theta={u_theta:.2f} deg > {max_u_theta:.2f} (S={s_max:.2f}, uP={u_p:.2f})", stage="S5_PERTURB_QC")

    return {"e_extra_deg": round(e_extra, 4), "u_theta_deg": round(u_theta, 4), "sensitivity_deg_per_px": round(s_max, 4), "u_baseline_px": round(u_p, 4)}


def _run_neural_pipeline(frame: np.ndarray, locator: DropLocator, valid_thresh: float) -> tuple[dict[str, Any], float, dict[str, Any]]:
    gray_orig = to_gray_u8(frame)
    h, w = gray_orig.shape[:2]
    pred = locator.predict(gray_orig)
    valid_prob = float(pred.valid_prob)
    v_info = validate_priors(pred, valid_thresh=valid_thresh)

    full_mask, main_drop_mask, _sec, needle_mask, _prob = _extract_components(pred)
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
        w_contact=w_contact,
    )

    tol_c = max(18.0, 0.07 * w)
    dl = abs(float(res["left"]["x"]) - x_l)
    dr = abs(float(res["right"]["x"]) - x_r)
    if dl > tol_c or dr > tol_c:
        raise LocatorRejected(f"contact prior mismatch (dL={dl:.1f}, dR={dr:.1f} > {tol_c:.1f})", stage="S5_PERTURB_QC")

    g5 = _check_perturbation_qc(
        gray_proc, main_drop_mask, needle_mask, res, k_base, b_base,
        x0, w_ref, h_drop, polarity, base_case, u_base_px,
        w_contact=w_contact,
    )

    # Strip internal circle tuple before returning public dict
    for side in ("left", "right"):
        res[side].pop("model", None)

    res["locator"] = "onnx"
    res["valid_prob"] = valid_prob
    res["fallback_reason"] = None
    res["u_baseline_deg"] = g5["u_theta_deg"]
    res["e_extra_deg"] = g5["e_extra_deg"]
    res["baseline_case"] = base_case
    res["baseline_info"] = base_info
    res["neural_baseline"] = {"k": pred.baseline.k, "b": pred.baseline.b, "mad_px": pred.baseline.mad_px}
    if pred.optical_baseline is not None:
        res["neural_optical_baseline"] = {"k": pred.optical_baseline.k, "b": pred.optical_baseline.b, "mad_px": pred.optical_baseline.mad_px}
    res["neural_contacts"] = {"left": [pred.left_contact.x, pred.left_contact.y], "right": [pred.right_contact.x, pred.right_contact.y]}
    return res, valid_prob, {"stage": "PASS_ONNX", "base_case": base_case, "g5": g5}


def diagnose_frame(frame: np.ndarray, locator: DropLocator, valid_thresh: float = 0.90) -> dict[str, Any]:
    """Return rich stage-by-stage diagnostic telemetry WITHOUT swallowing fields on failure."""
    gray_orig = to_gray_u8(frame)
    diag: dict[str, Any] = {
        "stage": "S0_UNAVAILABLE", "ok": False, "valid_prob": None, "quality": None,
        "base_case": None, "angle_avg": None, "detail": "", "W_body": None, "W_contact": None,
        "H_drop": None, "opt_mode": None, "cusp_dy": None, "cusp_strength": None,
        "e_img": None, "fit_rms": None, "e_extra_deg": None, "u_theta_deg": None,
        "prior_conflict": None, "n_phys_kb": None, "n_opt_kb": None,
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
    except LocatorRejected as exc:
        diag["stage"] = exc.stage
        diag["detail"] = str(exc)
        # Still record component scales for offline diagnostics
        try:
            _fm, md, _sc, _nm, _pr = _extract_components(pred)
            wc, wb, hd, _wr = _body_scales(md, pred.left_contact.x, pred.right_contact.x, pred.baseline.k, pred.baseline.b)
            diag["W_contact"], diag["W_body"], diag["H_drop"] = round(wc, 1), round(wb, 1), round(hd, 1)
        except Exception:
            pass
        return diag

    full_mask, main_drop_mask, _sec, needle_mask, _prob = _extract_components(pred)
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
            w_contact=w_contact,
        )
        diag["fit_rms"] = [round(res["left"]["rms"], 3), round(res["right"]["rms"], 3)]
        diag["angle_avg"] = round(float(res["avg"]), 3)
    except LocatorRejected as exc:
        diag["stage"] = exc.stage
        diag["detail"] = str(exc)
        return diag

    h, w = gray_orig.shape[:2]
    tol_c = max(18.0, 0.07 * w)
    dl = abs(float(res["left"]["x"]) - x_l)
    dr = abs(float(res["right"]["x"]) - x_r)
    if dl > tol_c or dr > tol_c:
        diag["stage"] = "S5_PERTURB_QC"
        diag["detail"] = f"contact prior mismatch (dL={dl:.1f}, dR={dr:.1f} > {tol_c:.1f})"
        return diag

    try:
        g5 = _check_perturbation_qc(
            gray_proc, main_drop_mask, needle_mask, res, k_base, b_base,
            x0, w_ref, h_drop, polarity, base_case, u_base_px,
            w_contact=w_contact,
        )
        diag["e_extra_deg"] = g5["e_extra_deg"]
        diag["u_theta_deg"] = g5["u_theta_deg"]
        diag["u_baseline_deg"] = g5["u_theta_deg"]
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
) -> dict[str, Any]:
    """Measure sessile contact angle in ``hybrid`` (neural-first) or ``rescue`` (physics-first) mode."""
    pr = _import_precision()
    if plane is not None:
        res = pr.measure(frame, plane=plane)
        res["locator"] = "manual"
        res["fallback_reason"] = None
        return res

    if mode == "rescue":
        try:
            res = pr.measure(frame, plane=None)
            res["locator"] = "physics_primary"
            res["fallback_reason"] = None
            return res
        except pr.Unmeasurable as phys_exc:
            if locator is None:
                raise
            try:
                res_n, _vp, _info = _run_neural_pipeline(frame, locator, valid_thresh=valid_thresh)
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
            res_n, _vp, _info = _run_neural_pipeline(frame, locator, valid_thresh=valid_thresh)
            return res_n
        except (LocatorUnavailable, LocatorRejected, pr.Unmeasurable) as exc:
            stage = getattr(exc, "stage", type(exc).__name__)
            fallback_reason = f"{stage}: {exc}"

    res = pr.measure(frame, plane=None)
    res["locator"] = "physics_fallback"
    res["valid_prob"] = valid_prob
    res["fallback_reason"] = fallback_reason
    return res
