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
    assert "S1_VALIDATE" in str(fb2["fallback_reason"])
    assert abs(fb2["avg"] - pure["avg"]) < 1e-6

    # Blank image -> must raise Unmeasurable (never return neural angle or 0)
    blank = np.full((480, 640), 120, dtype=np.uint8)
    with pytest.raises(pr.Unmeasurable):
        loc.measure_with_locator(blank, locator=_RejectingLocator())


def _oracle_pred(sample: sim.SimSample, horizon_bias: float = 0.0) -> loc.LocatorPrediction:
    """Construct an exact oracle LocatorPrediction from simulator ground truth."""
    h, w = sample.image.shape[:2]
    _, meta = loc.preprocess_letterbox(sample.image)
    m_small = cv2.resize(sample.mask, (meta.new_w, meta.new_h), interpolation=cv2.INTER_NEAREST)
    m_full = np.zeros((loc.NET_H, loc.NET_W), dtype=np.uint8)
    m_full[meta.pad_y : meta.pad_y + meta.new_h, meta.pad_x : meta.pad_x + meta.new_w] = m_small
    seg_mask = cv2.resize(m_full, (loc.HM_W, loc.HM_H), interpolation=cv2.INTER_NEAREST)
    seg_probs = np.eye(4, dtype=np.float32)[seg_mask].transpose(2, 0, 1)

    lx, ly = sample.truth["left_contact"]
    rx, ry = sample.truth["right_contact"]
    k = float(sample.truth["baseline_k"])
    b = float(sample.truth["baseline_b"]) + horizon_bias
    ul, vl = loc.orig_to_hm(lx, ly + horizon_bias, meta)
    ur, vr = loc.orig_to_hm(rx, ry + horizon_bias, meta)
    return loc.LocatorPrediction(
        seg_mask=seg_mask,
        seg_probs=seg_probs,
        left_contact=loc.ContactDecode(lx, ly + horizon_bias, float(ul), float(vl), 0.7, 0.95, 0.01),
        right_contact=loc.ContactDecode(rx, ry + horizon_bias, float(ur), float(vr), 0.7, 0.95, 0.01),
        baseline=loc.BaselineDecode(k=k, b=b, n_cols=100, mad_px=0.2, col_u=np.zeros(1), col_v=np.zeros(1)),
        valid_logit=6.0,
        valid_prob=0.9975,
        meta=meta,
    )


def test_dual_hypothesis_baseline_nonreflective_vs_reflective():
    cv2.setNumThreads(1)
    # Non-reflective flat horizon -> selects optical horizon O
    s_dry = sim.simulate_sessile(sim.SessileSpec(theta_deg=92.0, radius_px=110.0, reflection_strength=0.0, horizon_offset_px=0.0, seed=31))
    p_dry = _oracle_pred(s_dry)
    res_dry = loc.measure_with_locator(s_dry.image, locator=type("L", (), {"predict": lambda self, _: p_dry})(), mode="hybrid")
    assert res_dry["locator"] == "onnx"
    assert str(res_dry["baseline_case"]).startswith("neural_horizon")
    assert abs(res_dry["avg"] - 92.0) < 1.5

    # Reflective drop with perspective horizon_offset=10 px -> selects reflection cusp C
    s_ref = sim.simulate_sessile(sim.SessileSpec(theta_deg=118.0, radius_px=110.0, reflection_strength=0.75, horizon_offset_px=10.0, sub_blur_sigma=2.0, seed=32))
    p_ref = _oracle_pred(s_ref)
    res_ref = loc.measure_with_locator(s_ref.image, locator=type("L", (), {"predict": lambda self, _: p_ref})(), mode="hybrid")
    assert res_ref["locator"] == "onnx"
    assert str(res_ref["baseline_case"]).startswith("neural_cusp")
    assert abs(res_ref["avg"] - 118.0) < 2.0


def test_rotated_masked_superhydrophobic_and_steep_tilt_rescue():
    cv2.setNumThreads(1)
    # 152 deg superhydrophobic drop with off-contact stage dust + hazy horizon offset
    s_sh = sim.simulate_sessile(sim.SessileSpec(
        theta_deg=152.0, radius_px=100.0, reflection_strength=0.65, horizon_offset_px=8.0,
        sub_blur_sigma=2.0, stage_dust=3, seed=48,
    ))
    p_sh = _oracle_pred(s_sh)
    r_sh = loc.measure_with_locator(s_sh.image, locator=type("L", (), {"predict": lambda self, _: p_sh})(), mode="hybrid")
    assert r_sh["locator"] == "onnx"
    assert abs(r_sh["avg"] - 152.0) < 4.5
    assert str(r_sh["baseline_case"]).startswith("neural_cusp")

    # Steeply tilted substrate (|k|=0.19 > precision.py limit 0.18) -> rescue mode saves it!
    s_tilt = sim.simulate_sessile(sim.SessileSpec(
        theta_deg=105.0, radius_px=100.0, tilt_k=0.19, reflection_strength=0.5, horizon_offset_px=0.0, seed=45,
    ))
    p_tilt = _oracle_pred(s_tilt)
    with pytest.raises(pr.Unmeasurable):
        pr.measure(s_tilt.image)
    r_tilt = loc.measure_with_locator(s_tilt.image, locator=type("L", (), {"predict": lambda self, _: p_tilt})(), mode="rescue")
    assert r_tilt["locator"] == "onnx_rescue"
    assert abs(r_tilt["avg"] - 105.0) < 2.5

    # Rescue mode matches pure physics bit-for-bit on clean measurable frame
    s_clean = sim.simulate_sessile(sim.sample_spec("clean", seed=55, theta_deg=82.0))
    pure = pr.measure(s_clean.image)
    r_resc = loc.measure_with_locator(s_clean.image, locator=type("L", (), {"predict": lambda self, _: p_tilt})(), mode="rescue")
    assert r_resc["locator"] == "physics_primary"
    assert r_resc["avg"] == pure["avg"]


def test_decode_outputs_4ch_5attr_and_quality_gate():
    dummy = np.full((480, 640), 220, dtype=np.uint8)
    _, meta = loc.preprocess_letterbox(dummy)
    seg_logits = np.full((4, loc.HM_H, loc.HM_W), -5.0, dtype=np.float32)
    seg_logits[0] = 2.0
    u_l, v_l = loc.orig_to_hm(200.0, 350.0, meta)
    u_r, v_r = loc.orig_to_hm(440.0, 350.0, meta)
    _, v_phys = loc.orig_to_hm(320.0, 350.0, meta)
    _, v_opt = loc.orig_to_hm(320.0, 342.0, meta)
    vv = np.arange(loc.HM_H)[:, None]
    uu = np.arange(loc.HM_W)[None, :]
    sub = vv.ravel() >= int(round(v_opt))
    seg_logits[2, sub, :] = 5.0
    seg_logits[0, sub, :] = -5.0
    d1 = (((uu - 0.5 * (u_l + u_r)) / 26.0) ** 2 + ((vv - (v_phys - 18.0)) / 18.0) ** 2 <= 1.0) & (vv < int(round(v_phys)))
    seg_logits[1, d1] = 5.0
    seg_logits[0, d1] = -5.0

    loc_logits = np.full((4, loc.HM_H, loc.HM_W), -8.0, dtype=np.float32)
    loc_logits[0] = -((uu - u_l) ** 2 + (vv - v_l) ** 2) / (2.0 * 1.5 ** 2) * 4.0
    loc_logits[1] = -((uu - u_r) ** 2 + (vv - v_r) ** 2) / (2.0 * 1.5 ** 2) * 4.0
    loc_logits[2] = -((vv - v_phys) ** 2) / (2.0 * 1.0 ** 2) * 4.0
    loc_logits[3] = -((vv - v_opt) ** 2) / (2.0 * 1.0 ** 2) * 4.0

    # Valid sample: valid=1, has_drop=1, extra_drop=0, drop_clipped=0, contact_occluded=0
    val_good = np.array([5.0, 5.0, -5.0, -5.0, -5.0], dtype=np.float32)
    pred = loc.decode_outputs(seg_logits, loc_logits, val_good, meta)
    assert pred.optical_baseline is not None
    assert pred.quality is not None
    assert abs(pred.baseline.b - 350.0) < 0.5
    assert abs(pred.optical_baseline.b - 342.0) < 0.5
    info = loc.validate_priors(pred, valid_thresh=0.90)
    assert info["prior_conflict"] is False

    # Defect head rejects extra_drop even if valid_prob is high
    val_bad = np.array([5.0, 5.0, 3.0, -5.0, -5.0], dtype=np.float32)
    pred_bad = loc.decode_outputs(seg_logits, loc_logits, val_bad, meta)
    with pytest.raises(loc.LocatorRejected, match="extra_drop"):
        loc.validate_priors(pred_bad, valid_thresh=0.90)

