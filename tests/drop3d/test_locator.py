"""Unit tests for pure NumPy/OpenCV drop3d.locator bridge."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
YL_DIR = ROOT / "Y-L and other methods"
if str(YL_DIR) not in sys.path:
    sys.path.insert(0, str(YL_DIR))

from drop3d import locator as loc  # noqa: E402
from drop3d import simulator as sim  # noqa: E402
import precision as pr  # noqa: E402


def _make_pred(
    h: int = 480,
    w: int = 640,
    valid_logit: float = 4.0,
    two_drops: bool = False,
    clipped: bool = False,
    left_xy: tuple[float, float] = (200.0, 350.0),
    right_xy: tuple[float, float] = (440.0, 350.0),
    base_y: float = 350.0,
) -> loc.LocatorPrediction:
    dummy = np.full((h, w), 220, dtype=np.uint8)
    _, meta = loc.preprocess_letterbox(dummy)
    seg_logits = np.full((4, loc.HM_H, loc.HM_W), -5.0, dtype=np.float32)
    seg_logits[0] = 2.0  # background

    u0, v0, u1, v1 = meta.active_hm_box
    u_l, v_l = loc.orig_to_hm(left_xy[0], left_xy[1], meta)
    u_r, v_r = loc.orig_to_hm(right_xy[0], right_xy[1], meta)
    _, v_b = loc.orig_to_hm(0.5 * w, base_y, meta)

    # Substrate below baseline
    vv = np.arange(loc.HM_H)[:, None]
    uu = np.arange(loc.HM_W)[None, :]
    sub_rows = (vv.ravel() >= int(round(v_b)))
    seg_logits[2, sub_rows, :] = 5.0
    seg_logits[0, sub_rows, :] = -5.0

    # Primary drop
    cx_h = u0 + 4 if clipped else 0.5 * (u_l + u_r)
    cy_h = v_b - 18.0
    rx = 26.0
    d1 = ((uu - cx_h) / rx) ** 2 + ((vv - cy_h) / 18.0) ** 2 <= 1.0
    d1 &= vv < int(round(v_b))
    seg_logits[1, d1] = 5.0
    seg_logits[0, d1] = -5.0

    if two_drops:
        d2 = ((uu - (u1 - 24.0)) / 18.0) ** 2 + ((vv - cy_h) / 14.0) ** 2 <= 1.0
        d2 &= vv < int(round(v_b))
        seg_logits[1, d2] = 5.0
        seg_logits[0, d2] = -5.0

    loc_logits = np.full((3, loc.HM_H, loc.HM_W), -8.0, dtype=np.float32)
    loc_logits[0] = -((uu - u_l) ** 2 + (vv - v_l) ** 2) / (2.0 * 1.5 ** 2) * 4.0
    loc_logits[1] = -((uu - u_r) ** 2 + (vv - v_r) ** 2) / (2.0 * 1.5 ** 2) * 4.0
    loc_logits[2] = -((vv - v_b) ** 2) / (2.0 * 1.0 ** 2) * 4.0
    return loc.decode_outputs(seg_logits, loc_logits, valid_logit, meta)


@pytest.mark.parametrize("shape", [(480, 640), (740, 1200), (300, 300), (240, 320)])
def test_letterbox_round_trip(shape: tuple[int, int]):
    h, w = shape
    frame = np.zeros((h, w), dtype=np.uint8)
    blob, meta = loc.preprocess_letterbox(frame)
    assert blob.shape == (1, 3, loc.NET_H, loc.NET_W)
    assert blob.dtype == np.float32

    xs = np.array([0.0, 0.25 * w, 0.5 * w, 0.75 * w, w - 1.0])
    ys = np.array([0.0, 0.3 * h, 0.5 * h, 0.7 * h, h - 1.0])
    u, v = loc.orig_to_hm(xs, ys, meta)
    xr, yr = loc.hm_to_orig(u, v, meta)
    assert np.max(np.abs(xr - xs)) < 1e-6
    assert np.max(np.abs(yr - ys)) < 1e-6


def test_local_soft_argmax_subpixel_recovery():
    dummy = np.zeros((256, 320), dtype=np.uint8)
    _, meta = loc.preprocess_letterbox(dummy)
    uu = np.arange(loc.HM_W, dtype=np.float32)[None, :]
    vv = np.arange(loc.HM_H, dtype=np.float32)[:, None]
    u_true, v_true = 42.37, 88.63
    logits = -((uu - u_true) ** 2 + (vv - v_true) ** 2) / (2.0 * 1.5 ** 2)
    dec = loc.local_soft_argmax_2d(logits, meta.active_hm_box, meta)
    assert abs(dec.u_hm - u_true) < 0.05
    assert abs(dec.v_hm - v_true) < 0.05


def test_validate_priors_accepts_clean_and_rejects_bad():
    good = _make_pred()
    info = loc.validate_priors(good, valid_thresh=0.90)
    assert info["drop_frac_dominant"] > 0.99

    with pytest.raises(loc.LocatorRejected, match="valid_prob"):
        loc.validate_priors(_make_pred(valid_logit=0.0), valid_thresh=0.90)

    with pytest.raises(loc.LocatorRejected, match="secondary drop|fragmented"):
        loc.validate_priors(_make_pred(two_drops=True), valid_thresh=0.90)

    with pytest.raises(loc.LocatorRejected, match="border"):
        loc.validate_priors(_make_pred(clipped=True), valid_thresh=0.90)


def test_measure_with_locator_fallback_and_unmeasurable():
    cv2.setNumThreads(1)
    spec = sim.sample_spec("clean", seed=55, theta_deg=82.0)
    sample = sim.simulate_sessile(spec)
    pure = pr.measure(sample.image)

    # Unavailable locator -> falls back cleanly to pure physics
    fb = loc.measure_with_locator(sample.image, locator=None)
    assert fb["locator"] == "physics_fallback"
    assert abs(fb["avg"] - pure["avg"]) < 1e-6

    # Rejecting locator -> discards priors and falls back cleanly
    class _RejectingLocator:
        def predict(self, _frame):
            return _make_pred(valid_logit=-5.0)

    fb2 = loc.measure_with_locator(sample.image, locator=_RejectingLocator())
    assert fb2["locator"] == "physics_fallback"
    assert "LocatorRejected" in str(fb2["fallback_reason"])
    assert abs(fb2["avg"] - pure["avg"]) < 1e-6

    # Blank image -> must raise Unmeasurable (never return neural angle or 0)
    blank = np.full((480, 640), 120, dtype=np.uint8)
    with pytest.raises(pr.Unmeasurable):
        loc.measure_with_locator(blank, locator=_RejectingLocator())
