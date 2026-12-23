"""Pure NumPy/OpenCV runtime bridge for DropLocator-FPN-1M ONNX models (Stage 2.1).

ZERO PyTorch or ``onnx`` imports — runs inside the lightweight product venv.
Implements:
* Exact pixel-center letterbox preprocessing shared with ``ml/dataset.py``.
* 7x7 local soft-argmax decoding + robust IRLS baseline decoding.
* Operator 1: Dual-hypothesis baseline selector separating the optical horizon
  ``O`` (air-vs-substrate persistent jump scoring outside the full drop
  projection, bilateral or slope-locked single-side IRLS) from the physical
  contact plane ``N`` / reflection-cusp candidate ``C = N + dy``.
* Operator 2: Substrate-normal rotated-frame mask-guided flank extraction
  (supports superhydrophobic >140 deg overhangs and steep tilt ``|k|<=0.32``,
  strictly excludes dilated needle pixels without interpolating across them,
  retains 1-px spacing, and uses ``precision._arc`` dual-window smoothstep).
* Five QC gates + two execution modes (``hybrid`` neural-first with full
  independent fallback, and ``rescue`` pure-physics-first rescuing failures).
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
    return LocatorPrediction(
        seg_mask=seg_mask,
        seg_probs=seg_probs,
        left_contact=local_soft_argmax_2d(loc_logits[0], box, meta),
        right_contact=local_soft_argmax_2d(loc_logits[1], box, meta),
        baseline=decode_baseline_ridge(loc_logits[2], box, meta),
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


def _upsample_masks(pred: LocatorPrediction) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h, w = pred.meta.orig_h, pred.meta.orig_w
    u0, v0, u1, v1 = pred.meta.active_hm_box
    crop = cv2.resize(pred.seg_mask[v0:v1, u0:u1], (w, h), interpolation=cv2.INTER_NEAREST)
    drop_m = (crop == 1).astype(np.uint8)
    needle_m = (crop == 3).astype(np.uint8)
    if np.any(needle_m):
        needle_m = cv2.dilate(needle_m, np.ones((7, 7), np.uint8))
    return crop, drop_m, needle_m


# --------------------------------------------------------------------------- #
# Gate G1 + G2: Neural topology & contact peak checks
# --------------------------------------------------------------------------- #
def validate_priors(pred: LocatorPrediction, valid_thresh: float = 0.90) -> dict[str, Any]:
    meta = pred.meta
    h, w = meta.orig_h, meta.orig_w
    if pred.valid_prob < float(valid_thresh):
        raise LocatorRejected(f"valid_prob {pred.valid_prob:.3f} < {valid_thresh:.3f}", stage="S1_VALIDATE")

    u0, v0, u1, v1 = meta.active_hm_box
    roi_mask = pred.seg_mask[v0:v1, u0:u1]
    drop_bin = (roi_mask == 1).astype(np.uint8)
    n_drop = int(drop_bin.sum())
    if n_drop < 12:
        raise LocatorRejected(f"insufficient drop area ({n_drop} hm px)", stage="S1_VALIDATE")

    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(drop_bin, connectivity=8)
    if n_labels < 2:
        raise LocatorRejected("no connected drop component", stage="S1_VALIDATE")
    areas = sorted((int(stats[i, cv2.CC_STAT_AREA]), i) for i in range(1, n_labels))
    main_area, main_id = areas[-1]
    if main_area / float(n_drop) < 0.88:
        raise LocatorRejected(f"fragmented drop mask (main={main_area / n_drop:.2f})", stage="S1_VALIDATE")
    if len(areas) >= 2 and areas[-2][0] / float(main_area) > 0.12:
        raise LocatorRejected(f"secondary drop detected ({areas[-2][0] / main_area:.2f})", stage="S1_VALIDATE")

    main_cc = labels == main_id
    if np.any(main_cc[:, 0]) or np.any(main_cc[:, -1]):
        raise LocatorRejected("drop mask touches left/right frame border", stage="S1_VALIDATE")

    lc, rc = pred.left_contact, pred.right_contact
    for tag, c in (("left", lc), ("right", rc)):
        if not (-1.0 <= c.x <= w and -1.0 <= c.y <= h):
            raise LocatorRejected(f"{tag} contact out of bounds ({c.x:.1f}, {c.y:.1f})", stage="S1_VALIDATE")
        if c.sigma_hm > 2.6:
            raise LocatorRejected(f"{tag} contact heatmap diffuse (sigma={c.sigma_hm:.2f})", stage="S1_VALIDATE")
        if c.second_peak_ratio > 0.70:
            raise LocatorRejected(f"{tag} contact peak ambiguous (ratio={c.second_peak_ratio:.2f})", stage="S1_VALIDATE")

    if rc.x <= lc.x or (rc.x - lc.x) < 0.095 * w:
        raise LocatorRejected(f"invalid contact span ({lc.x:.1f}..{rc.x:.1f}, w={w})", stage="S1_VALIDATE")

    k, b = pred.baseline.k, pred.baseline.b
    if not (math.isfinite(k) and math.isfinite(b)) or abs(k) > 0.36:
        raise LocatorRejected(f"invalid neural baseline slope k={k:.4f}", stage="S1_VALIDATE")

    tol_sub = max(5.5, 0.012 * h)
    for tag, c in (("left", lc), ("right", rc)):
        dist = abs(c.y - (k * c.x + b)) / math.hypot(1.0, k)
        if dist > tol_sub:
            raise LocatorRejected(f"{tag} contact off neural baseline by {dist:.2f} px > {tol_sub:.2f}", stage="S1_VALIDATE")

    return {"main_drop_area_hm": main_area, "drop_frac_dominant": main_area / float(n_drop), "span_px": rc.x - lc.x}


# --------------------------------------------------------------------------- #
# Operator 1: Polarity/continuity optical horizon + reflection cusp selector
# --------------------------------------------------------------------------- #
def _detect_polarity(gray: np.ndarray, full_mask: np.ndarray) -> str:
    d_pix = gray[full_mask == 1]
    b_pix = gray[full_mask == 0]
    if d_pix.size < 20 or b_pix.size < 20:
        return "dark"
    return "bright" if float(np.median(d_pix)) > float(np.median(b_pix)) + 15.0 else "dark"


def _refine_optical_horizon(
    gray: np.ndarray,
    pred: LocatorPrediction,
    drop_mask: np.ndarray,
    needle_mask: np.ndarray,
) -> dict[str, Any] | None:
    """Estimate optical substrate horizon ``O`` ABOVE ``N`` excluding full drop projection."""
    h, w = gray.shape[:2]
    k0, b0 = pred.baseline.k, pred.baseline.b
    d_cols = np.where(np.any(drop_mask > 0, axis=0))[0]
    if d_cols.size == 0:
        excl_l = int(max(0, pred.left_contact.x - 10))
        excl_r = int(min(w - 1, pred.right_contact.x + 10))
    else:
        margin = max(6, int(round(0.02 * w)))
        excl_l = max(0, int(d_cols[0]) - margin)
        excl_r = min(w - 1, int(d_cols[-1]) + margin)

    # Sample strips across both sides outside the full drop projection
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
    span = max(2, round(0.004 * h))
    o1, o2, o3 = max(3, round(h * 0.022)), max(6, round(h * 0.045)), max(9, round(h * 0.068))
    sigma_y = max(0.7, min(1.5, h / 820.0))

    ox, oy, osgn, ois_left = [], [], [], []
    for idx, xi in enumerate(xs):
        y_nn = k0 * float(xi) + b0
        y_lo = max(o3 + 1, int(math.floor(y_nn - 28.0)))
        y_hi = min(h - span - 2, int(math.ceil(y_nn + 12.0)))
        if y_hi - y_lo < 5:
            continue
        if np.any(needle_mask[y_lo : y_hi + 1, max(0, xi - r_strip) : min(w, xi + r_strip + 1)]):
            continue
        strip = gf[:, xi - r_strip : xi + r_strip + 1].mean(axis=1)
        smooth = cv2.GaussianBlur(strip[:, None], (1, 0), 0, sigmaY=sigma_y).ravel()
        grad = np.diff(smooth)
        mag = np.abs(grad)
        ys = np.arange(y_lo, y_hi)
        above = np.median(np.stack([smooth[ys - o1], smooth[ys - o2], smooth[ys - o3]]), axis=0)
        jump = smooth[ys + span] - above
        contrast = jump * np.sign(grad[ys])
        score = np.minimum(mag[ys], np.maximum(0.0, contrast) * 0.55)
        score /= 1.0 + np.abs(smooth[ys - span] - above) / np.maximum(15.0, np.abs(jump))
        j = int(np.argmax(score))
        yp = int(ys[j])
        if float(score[j]) <= 4.0 or float(contrast[j]) <= 14.0:
            continue
        a, bv, cv_ = float(mag[yp - 1]), float(mag[yp]), float(mag[yp + 1])
        delta = 0.5 * (a - cv_) / min(-0.001, a - 2.0 * bv + cv_)
        yy = yp + 0.5 + float(np.clip(delta, -0.5, 0.5))
        ox.append(float(xi))
        oy.append(yy)
        osgn.append(1.0 if grad[yp] >= 0 else -1.0)
        ois_left.append(idx < n_left_cand)

    if len(ox) < 4:
        return None
    xa = np.asarray(ox, dtype=np.float64)
    ya = np.asarray(oy, dtype=np.float64)
    sa = np.asarray(osgn, dtype=np.float64)
    la = np.asarray(ois_left, dtype=bool)
    maj = 1.0 if np.sum(sa > 0) >= np.sum(sa < 0) else -1.0
    keep = sa == maj
    xa, ya, la = xa[keep], ya[keep], la[keep]
    nL_all, nR_all = int(np.sum(la)), int(np.sum(~la))
    if nL_all == 0 and nR_all == 0:
        return None

    # Pairwise consensus before IRLS to reject stray rims/dust
    tol_in = max(1.8, 0.004 * h)
    best_mask = None
    best_score = -1
    if nL_all >= 3 and nR_all >= 3:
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
            k_opt, b_opt, mad_opt = _irls_line_fit(xa[best_mask], ya[best_mask])
            if math.isfinite(k_opt) and math.isfinite(b_opt) and abs(k_opt) <= 0.36 and mad_opt <= 2.2:
                return {
                    "k": float(k_opt), "b": float(b_opt), "mad": float(mad_opt),
                    "mode": "bilateral", "n_left": int(np.sum(best_mask & la)), "n_right": int(np.sum(best_mask & ~la)),
                }

    # Single-side fallback (steep/corner tilted stages): lock slope to neural k0
    c_span = max(20.0, pred.right_contact.x - pred.left_contact.x)
    for side_mask in (la, ~la):
        if int(np.sum(side_mask)) < 8:
            continue
        xs_s, ys_s = xa[side_mask], ya[side_mask]
        if float(np.ptp(xs_s)) < 0.15 * w:
            continue
        k_s, b_s, mad_s = _irls_line_fit(xs_s, ys_s)
        if mad_s <= 1.5 and abs(k_s - k0) * c_span <= 3.5:
            # Lock slope to neural slope k0 per Astra Rule 2
            res_lock = ys_s - k0 * xs_s
            b_lock = float(np.median(res_lock))
            mad_lock = float(np.median(np.abs(res_lock - b_lock)))
            if mad_lock <= 1.8:
                return {
                    "k": float(k0), "b": b_lock, "mad": mad_lock,
                    "mode": "single_side",
                    "n_left": int(np.sum(side_mask)) if side_mask is la else 0,
                    "n_right": int(np.sum(side_mask)) if side_mask is ~la else 0,
                }
    return None


def _rotated_grid(
    gray_proc: np.ndarray,
    drop_mask: np.ndarray,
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
    drop_rot = cv2.remap(drop_mask, map_x, map_y, interpolation=cv2.INTER_NEAREST, borderValue=0)
    needle_rot = cv2.remap(needle_mask, map_x, map_y, interpolation=cv2.INTER_NEAREST, borderValue=0)
    return im_rot, drop_rot, needle_rot, in_bounds, t_vals, r_vals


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
    """Trace left/right sub-pixel log-gradient peaks anchored to neural drop mask."""
    n_t, n_r = im_rot.shape
    r0_idx = int(np.searchsorted(r_vals, 0.0))
    band_px = max(6, int(round(0.08 * width)))
    gr = im_rot[:, 2:] - im_rot[:, :-2]  # corresponds to cols 1..n_r-2
    delta = np.arange(-1, 2)
    traces = []

    for side_idx, sign in enumerate((-1, 1)):
        r_pos = np.zeros(n_t, dtype=np.float64)
        power = np.zeros(n_t, dtype=np.float64)
        last_anchor = (
            r_anchor_lr[side_idx]
            if r_anchor_lr is not None
            else (sign * 0.5 * width)
        )

        for i in range(n_t):
            t_cur = float(t_vals[i])
            if (not allow_below_baseline) and t_cur >= 0.0:
                continue

            row_d = drop_rot[i]
            if sign == -1:
                hits = np.where(row_d[: max(1, r0_idx + int(0.15 * width))] > 0)[0]
                m_idx = int(hits[0]) if hits.size else -1
            else:
                start_r = max(0, r0_idx - int(0.15 * width))
                hits = np.where(row_d[start_r:] > 0)[0]
                m_idx = int(start_r + hits[-1]) if hits.size else -1

            if m_idx >= 0:
                r_target = float(r_vals[m_idx])
                last_anchor = r_target
                # Truncate needle-contaminated shoulder cleanly (no interpolation across needle!)
                nc0, nc1 = max(0, m_idx - 4), min(n_r, m_idx + 5)
                if np.any(needle_rot[i, nc0:nc1] > 0):
                    continue
            elif allow_below_baseline and t_cur >= -4.0:
                r_target = last_anchor
            else:
                continue

            c_ctr = int(np.searchsorted(r_vals, r_target))
            c0 = max(2, c_ctr - band_px)
            c1 = min(n_r - 2, c_ctr + band_px + 1)
            if c1 - c0 < 3:
                continue
            row_grad = gr[i, c0 - 1 : c1 - 1] * sign
            # Suppress pixels outside original image bounds
            valid_c = in_bounds[i, c0:c1]
            if not np.any(valid_c):
                continue
            row_grad = np.where(valid_c, row_grad, -1e9)
            pk_rel = int(np.argmax(row_grad))
            pk = c0 + pk_rel
            if pk <= 1 or pk >= n_r - 2:
                continue
            if not in_bounds[i, pk]:
                continue
            weights = np.maximum(0.0, gr[i, pk - 1 + delta] * sign)
            if weights[1] <= 0.5:
                continue
            a, v, c_v = np.log(np.maximum(weights, 0.05))
            off = float(np.clip(0.5 * (a - c_v) / min(a - 2.0 * v + c_v, -0.01), -0.5, 0.5))
            r_sub = float(r_vals[pk]) + off
            r_pos[i] = sign * r_sub
            power[i] = float(weights[1]) * 0.5

        traces.append((r_pos, power, t_vals.astype(np.float64)))
    return traces


def _cusp_junction(
    traces: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    h: int,
) -> tuple[float, float, float, float, bool, bool]:
    """Find symmetric reflection cusp around ``t=0`` with left/right turn agreement."""
    r = max(4, round(0.014 * h))
    grid = np.arange(-round(0.055 * h), round(0.055 * h) + 1, dtype=np.float64)
    scores = []
    indiv_dy = []
    has_mirror = []
    for r_pos, p, t_vals in traces:
        mid = np.arange(r, len(r_pos) - r)
        mid = mid[np.abs(t_vals[mid]) < 0.065 * h]
        if len(mid) < 3:
            return 0.0, 0.0, 0.0, 0.0, False, False
        prev = r_pos[mid] - r_pos[mid - r]
        nxt = r_pos[mid] - r_pos[mid + r]
        support = cv2.erode(p.astype(np.float32)[:, None], np.ones((2 * r + 1, 1), np.uint8)).ravel()[mid]
        jump = cv2.dilate(np.abs(np.gradient(r_pos)).astype(np.float32)[:, None], np.ones((2 * r + 1, 1), np.uint8)).ravel()[mid]
        # In positive r_pos outward coords, both sides pinch INWARD at the cusp (prev < 0 and nxt < 0)
        signed = np.sign(prev) * np.where(prev * nxt > 0, np.minimum(np.abs(prev), np.abs(nxt)), 0.0)
        # Allow faint mirror reflections against dark substrates (pwr ~ 0.8..3.0) and steep >150 deg slopes
        sc = (-signed) * np.clip((support - 0.6) / 3.5, 0.0, 1.0) * (jump < 6.0)
        order = np.argsort(t_vals[mid])
        s = np.interp(grid, t_vals[mid][order], sc[order], left=0.0, right=0.0)
        sm = np.convolve(s, [0.10, 0.23, 0.34, 0.23, 0.10], mode="same")
        scores.append(sm)
        j_s = int(np.argmax(sm))
        indiv_dy.append(float(grid[j_s]))

    a, b = scores
    joint = np.sqrt(np.maximum(0.0, a * b)) * np.exp(-0.5 * (grid / (0.038 * h)) ** 2)
    j = int(np.argmax(joint))
    strength = float(joint[j])
    if strength < 0.06:
        return 0.0, strength, indiv_dy[0], indiv_dy[1], False, False
    m = np.abs(grid - grid[j]) <= max(2.0, r // 2)
    off = float(np.average(grid[m], weights=joint[m]))

    # Check continuous mirror edge strictly below the detected cusp
    for _r_pos, p, t_vals in traces:
        below = (t_vals > off + 2.0) & (t_vals <= off + max(7.0, 0.025 * h))
        has_mirror.append(int(np.sum(p[below] > 0.8)) >= 4)

    return off, strength, indiv_dy[0], indiv_dy[1], has_mirror[0], has_mirror[1]


def _select_dual_hypothesis_baseline(
    gray_proc: np.ndarray,
    gray_orig: np.ndarray,
    pred: LocatorPrediction,
    drop_mask: np.ndarray,
    needle_mask: np.ndarray,
) -> tuple[float, float, float, str, dict[str, Any]]:
    """Astra dual-hypothesis baseline selector separating ``O`` and ``N``/``C``."""
    h, w = gray_orig.shape[:2]
    k_nn, b_nn = pred.baseline.k, pred.baseline.b
    x_l, x_r = pred.left_contact.x, pred.right_contact.x
    x0 = 0.5 * (x_l + x_r)
    width = max(20.0, x_r - x_l)

    opt = _refine_optical_horizon(gray_orig, pred, drop_mask, needle_mask)
    if opt is not None:
        d_l = (k_nn * x_l + b_nn) - (opt["k"] * x_l + opt["b"])
        d_r = (k_nn * x_r + b_nn) - (opt["k"] * x_r + opt["b"])
        D = 0.5 * (d_l + d_r)
    else:
        d_l = d_r = D = 0.0

    # Dedicated across-baseline flank traces for reflection cusp detection centered on N
    t_lo = -max(24, int(round(0.14 * h)))
    t_hi = max(18, int(round(0.08 * h)))
    r_half = int(round(0.65 * width + max(18.0, 0.06 * w)))
    im_c, d_c, n_c, ib_c, tv_c, rv_c = _rotated_grid(gray_proc, drop_mask, needle_mask, k_nn, b_nn, x0, t_lo, t_hi, r_half)
    cusp_traces = _extract_flanks_from_grid(
        im_c, d_c, n_c, ib_c, tv_c, rv_c, width,
        allow_below_baseline=True,
        r_anchor_lr=(-(x0 - x_l), x_r - x0),
    )
    dy, strength, dy_l, dy_r, mir_l, mir_r = _cusp_junction(cusp_traces, h)

    info: dict[str, Any] = {
        "opt": opt,
        "d_l": round(float(d_l), 3),
        "d_r": round(float(d_r), 3),
        "D": round(float(D), 3),
        "cusp_dy": round(float(dy), 3),
        "cusp_strength": round(float(strength), 3),
        "cusp_dy_lr": [round(float(dy_l), 2), round(float(dy_r), 2)],
        "mirror_lr": [bool(mir_l), bool(mir_r)],
    }

    # Case A: Reflection contact plane C = N + dy (NEVER add dy onto O!)
    # C is localized directly from image-space bilateral pinching + mirror edges,
    # so allow dy to correct neural/perspective bias up to +-max(18, 0.038*H) px.
    # Require bilateral turn agreement (|dy_l-dy_r|<=2.5) + mirror continuity on
    # BOTH sides; against dark/blurred substrates, cusp strength can be ~0.08..0.2.
    max_dy = max(18.0, 0.038 * h)
    c_ok_geom = (
        strength >= 0.08
        and abs(dy_l - dy_r) <= 2.5
        and mir_l and mir_r
        and abs(dy) <= max_dy
    )
    if c_ok_geom:
        q_nn = math.hypot(1.0, k_nn)
        b_c = b_nn + dy * q_nn
        if opt is not None:
            co_l = (k_nn * x_l + b_c) - (opt["k"] * x_l + opt["b"])
            co_r = (k_nn * x_r + b_c) - (opt["k"] * x_r + opt["b"])
            if 2.0 <= co_l <= 24.0 and 2.0 <= co_r <= 24.0:
                return k_nn, b_c, float(pred.baseline.mad_px), "neural_cusp", info
            if max(abs(co_l), abs(co_r)) < 2.0:
                return opt["k"], opt["b"], opt["mad"], f"neural_horizon_{opt['mode']}", info
        elif strength >= 0.20:
            return k_nn, b_c, float(pred.baseline.mad_px), "neural_cusp_no_opt", info

    # Case B: No strong reflection offset & neural baseline agrees with optical horizon O
    if opt is not None and max(abs(d_l), abs(d_r)) <= 3.0:
        return opt["k"], opt["b"], opt["mad"], f"neural_horizon_{opt['mode']}", info

    raise LocatorRejected(
        f"baseline uncertain (opt={opt['mode'] if opt else None}, D={D:.2f}, "
        f"dL={d_l:.2f}, dR={d_r:.2f}, cusp={dy:.2f}, str={strength:.2f}, mir={mir_l}/{mir_r})",
        stage="S2_BASELINE",
    )


# --------------------------------------------------------------------------- #
# Operator 2: Rotated-frame mask-guided flank fitting (supports >140 deg)
# --------------------------------------------------------------------------- #
def _sidefit_masked(pr, t: np.ndarray, r_pos: np.ndarray, p: np.ndarray, width: float, scale: float):
    """Same weighted circle/line blend as ``precision.sidefit`` with >164 deg slope room."""
    span = width * 0.29 * scale
    near = max(2.0, width * 0.013)
    grad_r = np.abs(np.gradient(r_pos))
    good = (t < -near) & (t > -span) & (p > 4.0) & (grad_r < 6.5)
    ids = np.flatnonzero(good)
    if ids.size == 0:
        raise LocatorRejected("no continuous edge near contact", stage="S3_FLANKS")
    idx = max(np.split(ids, np.where(np.diff(ids) > 3)[0] + 1), key=len)
    if len(idx) < 10 or float(np.max(t[idx])) < -0.12 * width or float(np.ptp(t[idx])) < min(14.0, 0.28 * span):
        raise LocatorRejected(f"short contact arc (n={len(idx)}, t_max={np.max(t[idx]):.1f})", stage="S3_FLANKS")
    weight = np.clip(np.sqrt(p[idx] / 35.0), 0.36, 1.0)
    weight *= np.clip((span + t[idx]) / (span * 0.17), 0.0, 1.0) * np.clip((-t[idx] - near) / (0.04 * span), 0.0, 1.0)
    return pr._arc(t[idx], r_pos[idx], weight), idx  # noqa: SLF001


def _fit_masked_rotated(
    gray_proc: np.ndarray,
    drop_mask: np.ndarray,
    needle_mask: np.ndarray,
    pred: LocatorPrediction,
    k_base: float,
    b_base: float,
    polarity: str,
    source: str,
    noise: float,
) -> dict[str, Any]:
    pr = _import_precision()
    h, w = gray_proc.shape[:2]
    x_l, x_r = pred.left_contact.x, pred.right_contact.x
    x0 = 0.5 * (x_l + x_r)
    width = max(20.0, x_r - x_l)

    d_ys, d_xs = np.where(drop_mask > 0)
    q = math.hypot(1.0, k_base)
    if d_ys.size:
        t_drop = (d_ys - (k_base * d_xs + b_base)) / q
        t_top = int(max(-0.85 * h, math.floor(float(np.min(t_drop)) - 4.0)))
        r_drop = ((d_xs - x0) + k_base * (d_ys - (k_base * x0 + b_base))) / q
        r_half = int(min(w, max(abs(float(np.min(r_drop))), abs(float(np.max(r_drop)))) + max(18.0, 0.08 * width)))
    else:
        t_top = -max(32, int(round(0.5 * h)))
        r_half = int(round(0.65 * width + 24.0))

    im_rot, d_rot, n_rot, ib_rot, tv, rv = _rotated_grid(gray_proc, drop_mask, needle_mask, k_base, b_base, x0, t_top, 2, r_half)
    traces = _extract_flanks_from_grid(im_rot, d_rot, n_rot, ib_rot, tv, rv, width, allow_below_baseline=False)

    pairs = []
    for sign, (r_pos, p, t_arr) in zip((-1, 1), traces):
        fit, ids = _sidefit_masked(pr, t_arr, r_pos, p, width, 1.18)
        pairs.append((sign, t_arr, r_pos, p, fit, ids))

    err = max(a[4][2] for a in pairs) / max(1.0, width / 300.0)
    alpha = float(np.clip((err - 0.25) / 0.38, 0.0, 1.0))
    alpha = alpha * alpha * (3.0 - 2.0 * alpha)

    results = []
    warnings = []
    rms_lim = max(0.45, width * 0.0022)
    for sign, t_arr, r_pos, p, fit, ids in pairs:
        theta, contact_r_pos, rms, model = fit
        if alpha > 0.0:
            near, short = _sidefit_masked(pr, t_arr, r_pos, p, width, 0.78)
            theta, contact_r_pos, rms = [(1.0 - alpha) * a + alpha * z for a, z in zip(fit[:3], near[:3])]
            if alpha >= 0.5:
                model, ids = near[3], short
            warnings.append("宽窗偏离圆弧，已增加近端权重")

        # Convert contact point back from rotated (r, t=0) to original image (x, y)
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
        "noise": float(noise),
    }


def _run_neural_pipeline(frame: np.ndarray, locator: DropLocator, valid_thresh: float) -> tuple[dict[str, Any], float, dict[str, Any]]:
    gray_orig = to_gray_u8(frame)
    h, w = gray_orig.shape[:2]
    pred = locator.predict(gray_orig)
    valid_prob = float(pred.valid_prob)
    validate_priors(pred, valid_thresh=valid_thresh)

    full_mask, drop_mask, needle_mask = _upsample_masks(pred)
    polarity = _detect_polarity(gray_orig, full_mask)
    gray_proc = cv2.bitwise_not(gray_orig) if polarity == "bright" else gray_orig

    k_base, b_base, noise_ref, base_case, base_info = _select_dual_hypothesis_baseline(
        gray_proc, gray_orig, pred, drop_mask, needle_mask
    )

    res = _fit_masked_rotated(gray_proc, drop_mask, needle_mask, pred, k_base, b_base, polarity, base_case, noise_ref)

    # Gate G5: Contact agreement with neural priors + +-0.5 px baseline perturbation QC
    tol_c = max(16.0, 0.06 * w)
    dl = abs(float(res["left"]["x"]) - pred.left_contact.x)
    dr = abs(float(res["right"]["x"]) - pred.right_contact.x)
    if dl > tol_c or dr > tol_c:
        raise LocatorRejected(f"contact prior mismatch (dL={dl:.1f}, dR={dr:.1f} > {tol_c:.1f})", stage="S5_PERTURB_QC")

    deltas = []
    for dy in (-0.5, 0.5):
        rp = _fit_masked_rotated(gray_proc, drop_mask, needle_mask, pred, k_base, b_base + dy, polarity, base_case, noise_ref)
        deltas.append((float(rp["left"]["angle"]), float(rp["right"]["angle"])))
    dl_ang = max(abs(deltas[0][0] - res["left"]["angle"]), abs(deltas[1][0] - res["left"]["angle"]))
    dr_ang = max(abs(deltas[0][1] - res["right"]["angle"]), abs(deltas[1][1] - res["right"]["angle"]))
    if max(dl_ang, dr_ang) > 1.5:
        raise LocatorRejected(f"baseline perturbation unstable (dL={dl_ang:.2f} deg, dR={dr_ang:.2f} deg)", stage="S5_PERTURB_QC")

    res["locator"] = "onnx"
    res["valid_prob"] = valid_prob
    res["fallback_reason"] = None
    res["u_baseline_deg"] = round(0.5 * abs((deltas[1][0] + deltas[1][1]) - (deltas[0][0] + deltas[0][1])) * 0.5, 4)
    res["baseline_case"] = base_case
    res["baseline_info"] = base_info
    res["neural_baseline"] = {"k": pred.baseline.k, "b": pred.baseline.b, "mad_px": pred.baseline.mad_px}
    res["neural_contacts"] = {"left": [pred.left_contact.x, pred.left_contact.y], "right": [pred.right_contact.x, pred.right_contact.y]}
    return res, valid_prob, {"stage": "PASS_ONNX", "base_case": base_case}


def diagnose_frame(frame: np.ndarray, locator: DropLocator, valid_thresh: float = 0.90) -> dict[str, Any]:
    """Return stage-separated diagnostic telemetry without throwing on QC failure."""
    try:
        res, vp, info = _run_neural_pipeline(frame, locator, valid_thresh=valid_thresh)
        return {
            "stage": "PASS_ONNX",
            "ok": True,
            "valid_prob": vp,
            "base_case": info["base_case"],
            "angle_avg": float(res["avg"]),
            "detail": "",
            "u_baseline_deg": res.get("u_baseline_deg"),
        }
    except LocatorRejected as exc:
        return {"stage": exc.stage, "ok": False, "valid_prob": None, "base_case": None, "angle_avg": None, "detail": str(exc)}
    except LocatorUnavailable as exc:
        return {"stage": "S0_UNAVAILABLE", "ok": False, "valid_prob": None, "base_case": None, "angle_avg": None, "detail": str(exc)}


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

    # Hard fallback: discard ALL neural priors and run pure independent physics
    res = pr.measure(frame, plane=None)
    res["locator"] = "physics_fallback"
    res["valid_prob"] = valid_prob
    res["fallback_reason"] = fallback_reason
    return res
