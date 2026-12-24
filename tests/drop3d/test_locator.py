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


def test_shallow_angle_blur_noise_rescue():
    cv2.setNumThreads(1)
    s_sh = sim.simulate_sessile(sim.SessileSpec(
        theta_deg=22.0, radius_px=150.0, psf_sigma=1.6, noise_sigma=4.0,
        reflection_strength=0.4, horizon_offset_px=0.0, seed=71,
    ))
    p_sh = _oracle_pred(s_sh)
    r_sh = loc.measure_with_locator(s_sh.image, locator=type("L", (), {"predict": lambda self, _: p_sh})(), mode="hybrid")
    assert r_sh["locator"] == "onnx"
    assert abs(r_sh["avg"] - 22.0) < 3.5
    assert r_sh["quality_tier"] in ("rescue_standard", "rescue_low_quality")


def test_heavy_blur_noise_rescue_and_output_contract():
    cv2.setNumThreads(1)
    s_hn = sim.simulate_sessile(sim.SessileSpec(
        theta_deg=96.0, radius_px=110.0, psf_sigma=2.4, noise_sigma=9.5,
        reflection_strength=0.5, horizon_offset_px=0.0, seed=72,
    ))
    p_hn = _oracle_pred(s_hn)
    r_hn = loc.measure_with_locator(s_hn.image, locator=type("L", (), {"predict": lambda self, _: p_hn})(), mode="hybrid")
    assert r_hn["locator"] == "onnx"
    assert abs(r_hn["avg"] - 96.0) < 4.0
    assert r_hn["quality_tier"] in ("rescue_standard", "rescue_low_quality")
    assert isinstance(r_hn["u_theta_deg"], float)
    assert len(r_hn["edge_support_fraction"]) == 2
    assert r_hn["uncertainty_calibrated"] is False


def test_superhydrophobic_weak_reflection_blocks_false_eimg():
    cv2.setNumThreads(1)
    s_sh = sim.simulate_sessile(sim.SessileSpec(
        theta_deg=158.0, radius_px=95.0, reflection_strength=0.18,
        horizon_offset_px=0.0, sub_blur_sigma=2.0, seed=73,
    ))
    p_sh = _oracle_pred(s_sh)
    r_sh = loc.measure_with_locator(s_sh.image, locator=type("L", (), {"predict": lambda self, _: p_sh})(), mode="hybrid")
    assert r_sh["locator"] == "onnx"
    assert r_sh["baseline_case"] != "neural_termination_eimg"
    assert abs(r_sh["avg"] - 158.0) < 4.0


def test_retracted_tip_residue_exemption_vs_ood_negatives():
    h, w = 480, 640
    dummy = np.full((h, w), 220, dtype=np.uint8)
    _, meta = loc.preprocess_letterbox(dummy)
    u0, v0, u1, v1 = meta.active_hm_box
    u_l, v_l = loc.orig_to_hm(220.0, 410.0, meta)
    u_r, v_r = loc.orig_to_hm(420.0, 410.0, meta)
    _, v_b = loc.orig_to_hm(320.0, 410.0, meta)
    vv = np.arange(loc.HM_H)[:, None]
    uu = np.arange(loc.HM_W)[None, :]

    def _build_scene(sec_cy: float, with_needle: bool, sec_cx: float = 80.0, sec_rx: float = 8.0, sec_ry: float = 7.0, extra_logit: float = -5.0):
        seg = np.full((4, loc.HM_H, loc.HM_W), -5.0, dtype=np.float32)
        seg[0] = 2.0
        sub = vv.ravel() >= int(round(v_b))
        seg[2, sub, :] = 5.0
        seg[0, sub, :] = -5.0
        main_d = (((uu - 80.0) / 26.0) ** 2 + ((vv - (v_b - 16.0)) / 16.0) ** 2 <= 1.0) & (vv < int(round(v_b)))
        seg[1, main_d] = 5.0
        seg[0, main_d] = -5.0
        sec_d = (((uu - sec_cx) / sec_rx) ** 2 + ((vv - sec_cy) / sec_ry) ** 2 <= 1.0)
        seg[1, sec_d] = 5.0
        seg[0, sec_d] = -5.0
        if with_needle:
            nd = (np.abs(uu - sec_cx) <= 5.0) & (vv <= sec_cy - sec_ry + 2.0) & (vv >= v0)
            seg[3, nd] = 5.0
            seg[0, nd] = -5.0
        ll = np.full((4, loc.HM_H, loc.HM_W), -8.0, dtype=np.float32)
        ll[0] = -((uu - u_l) ** 2 + (vv - v_l) ** 2) / (2.0 * 1.5 ** 2) * 4.0
        ll[1] = -((uu - u_r) ** 2 + (vv - v_r) ** 2) / (2.0 * 1.5 ** 2) * 4.0
        ll[2] = -((vv - v_b) ** 2) / (2.0 * 1.0 ** 2) * 4.0
        ll[3] = ll[2]
        val = np.array([5.0, 5.0, extra_logit, -5.0, -5.0], dtype=np.float32)
        return loc.decode_outputs(seg, ll, val, meta)

    # High retracted needle + small bead with large air gap -> exempted (even if extra_drop logit high!)
    p_ok = _build_scene(sec_cy=v0 + 18.0, with_needle=True, extra_logit=3.0)
    info = loc.validate_priors(p_ok, valid_thresh=0.90)
    assert info["retracted_residue_exempt"] is True

    # Low approaching pendant (small air gap) -> rejected!
    p_low = _build_scene(sec_cy=v_b - 42.0, with_needle=True)
    with pytest.raises(loc.LocatorRejected, match="secondary drop|pendant|extra_drop"):
        loc.validate_priors(p_low, valid_thresh=0.90)

    # Secondary sessile drop on substrate -> rejected!
    p_multi = _build_scene(sec_cy=v_b - 10.0, with_needle=False, sec_cx=130.0, sec_rx=12.0, sec_ry=10.0)
    with pytest.raises(loc.LocatorRejected, match="secondary drop|pendant"):
        loc.validate_priors(p_multi, valid_thresh=0.90)


def test_perturbation_non_intersection_rejects_instead_of_zero():
    assert loc._fixed_model_dtheta((0.0, 9.8, 10.0), -0.5) is None  # noqa: SLF001
    fake_res = {
        "left": {
            "angle": 165.0, "alpha": 0.0, "model_wide": (0.0, 9.8, 10.0), "model_near": None,
            "obs_t": np.linspace(-20.0, -2.0, 12), "obs_r_pos": np.linspace(10.0, 20.0, 12),
            "obs_z": np.full(12, 8.0), "ids_wide": np.arange(12), "ids_near": None,
            "u_fit_deg": 0.5, "u_window_deg": 0.0, "e_scale_deg": 0.0,
        },
        "right": {
            "angle": 165.0, "alpha": 0.0, "model_wide": (0.0, 9.8, 10.0), "model_near": None,
            "obs_t": np.linspace(-20.0, -2.0, 12), "obs_r_pos": np.linspace(10.0, 20.0, 12),
            "obs_z": np.full(12, 8.0), "ids_wide": np.arange(12), "ids_near": None,
            "u_fit_deg": 0.5, "u_window_deg": 0.0, "e_scale_deg": 0.0,
        },
    }
    with pytest.raises(loc.LocatorRejected, match="non-intersection"):
        loc._check_perturbation_qc(fake_res, w_ref=100.0, h_drop=60.0, u_baseline_px=0.5)  # noqa: SLF001


def test_decode_baseline_ridge_excludes_bottom_saturated_cols():
    dummy = np.full((480, 640), 220, dtype=np.uint8)
    _, meta = loc.preprocess_letterbox(dummy)
    u0, v0, u1, v1 = meta.active_hm_box
    logits = np.full((loc.HM_H, loc.HM_W), -10.0, dtype=np.float32)
    vv = np.arange(loc.HM_H)[:, None]
    for u in range(u0, u1):
        # True line at v=90 on left 100 cols; saturated at bottom border on right cols
        v_t = v1 - 1 if u >= u0 + 100 else 90
        logits[:, u] = -((vv.ravel() - v_t) ** 2) / 2.0
    dec = loc.decode_baseline_ridge(logits, meta.active_hm_box, meta)
    assert dec.saturated_frac > 0.20
    assert abs(dec.k) < 0.01
    _, y_expected = loc.hm_to_orig(float(u0 + 50), 90.0, meta)
    assert abs(dec.b - y_expected) < 1.5


def test_strip_edge_multiscale_no_secondary_bevel_jump():
    y = np.arange(480, dtype=np.float32)
    # Crisp optical horizon at y=423 (210 -> 85) above stronger secondary bevel at y=436 (85 -> 10)
    strip = 210.0 - 62.5 * (1.0 + np.tanh((y - 423.0) / 1.2)) - 37.5 * (1.0 + np.tanh((y - 436.0) / 1.2))
    hit = loc._strip_edge_multiscale(strip.astype(np.float32), y_lo=407, y_hi=455, h=480, polarity="dark", y_pred=431.0)  # noqa: SLF001
    assert hit is not None
    assert abs(hit[0] - 423.0) <= 1.8


def test_extract_contour_flank_chain_excludes_bottom_chord():
    t_vals = np.arange(-100, 3, dtype=np.float32)
    r_vals = np.arange(-120, 121, dtype=np.float32)
    tt, rr = np.meshgrid(t_vals, r_vals, indexing="ij")
    in_bounds = np.ones((t_vals.size, r_vals.size), dtype=bool)
    needle_rot = np.zeros_like(in_bounds, dtype=np.uint8)

    # Case 1: mask extending cleanly past t=0 to t=+2
    prob_ext = (((rr ** 2 + tt ** 2) <= 80.0 ** 2) | ((np.abs(rr) <= 80.0) & (tt >= 0.0))).astype(np.float32)
    # Case 2: mask ending early at t=-3
    prob_early = prob_ext.copy()
    prob_early[tt > -3.0] = 0.0

    for prob in (prob_ext, prob_early):
        for sign in (-1, 1):
            chain = loc._extract_contour_flank_chain(prob, needle_rot, in_bounds, t_vals, r_vals, h_drop=80.0, sign=sign)  # noqa: SLF001
            assert chain is not None
            t_u, r_u, _nt, _nr = chain
            bottom = t_u > -8.0
            assert np.any(bottom)
            assert np.all(sign * r_u[bottom] >= 72.0)


def test_saturated_ridge_without_unsaturated_cols_rejects_s1():
    dummy = np.full((480, 640), 220, dtype=np.uint8)
    _, meta = loc.preprocess_letterbox(dummy)
    u0, v0, u1, v1 = meta.active_hm_box
    vv = np.arange(loc.HM_H)[:, None]
    uu = np.arange(loc.HM_W)[None, :]
    seg = np.full((4, loc.HM_H, loc.HM_W), -5.0, dtype=np.float32)
    seg[0] = 2.0
    main_d = (((uu - 80.0) / 26.0) ** 2 + ((vv - 80.0) / 16.0) ** 2 <= 1.0)
    seg[1, main_d] = 5.0
    seg[0, main_d] = -5.0
    ll = np.full((4, loc.HM_H, loc.HM_W), -10.0, dtype=np.float32)
    ll[0] = -((uu - 54.0) ** 2 + (vv - 96.0) ** 2) / 4.0
    ll[1] = -((uu - 106.0) ** 2 + (vv - 96.0) ** 2) / 4.0
    # Bottom-border saturated ridge on >95% of active columns
    for u in range(u0, u1):
        v_t = 90 if u < u0 + 4 else v1 - 1
        ll[2, :, u] = -((vv.ravel() - v_t) ** 2) / 2.0
    ll[3] = ll[2]
    dec = loc.decode_baseline_ridge(ll[2], meta.active_hm_box, meta)
    assert dec.n_cols < 8
    assert math.isnan(dec.k)
    assert dec.saturated_frac > 0.90
    pred = loc.decode_outputs(seg, ll, np.array([5.0, 5.0, -5.0, -5.0, -5.0], dtype=np.float32), meta)
    with pytest.raises(loc.LocatorRejected, match="unreliable physical neural baseline ridge"):
        loc.validate_priors(pred, valid_thresh=0.90)


def test_retracted_residue_requires_needle_and_blocks_second_drop():
    h, w = 480, 640
    dummy = np.full((h, w), 220, dtype=np.uint8)
    _, meta = loc.preprocess_letterbox(dummy)
    u0, v0, _u1, _v1 = meta.active_hm_box
    u_l, v_l = loc.orig_to_hm(220.0, 410.0, meta)
    u_r, v_r = loc.orig_to_hm(420.0, 410.0, meta)
    _, v_b = loc.orig_to_hm(320.0, 410.0, meta)
    vv = np.arange(loc.HM_H)[:, None]
    uu = np.arange(loc.HM_W)[None, :]

    def _build(with_needle: bool, add_small_drop: bool):
        seg = np.full((4, loc.HM_H, loc.HM_W), -5.0, dtype=np.float32)
        seg[0] = 2.0
        sub = vv.ravel() >= int(round(v_b))
        seg[2, sub, :] = 5.0
        seg[0, sub, :] = -5.0
        main_d = (((uu - 80.0) / 26.0) ** 2 + ((vv - (v_b - 16.0)) / 16.0) ** 2 <= 1.0) & (vv < int(round(v_b)))
        seg[1, main_d] = 5.0
        seg[0, main_d] = -5.0
        # Top narrow blob at y=v0..v0+10
        top_b = (np.abs(uu - 80.0) <= 5.0) & (vv >= v0) & (vv <= v0 + 10)
        seg[1, top_b] = 5.0
        seg[0, top_b] = -5.0
        if with_needle:
            nd = (np.abs(uu - 80.0) <= 4.0) & (vv >= v0) & (vv <= v0 + 2)
            seg[3, nd] = 5.0
            seg[1, nd] = -5.0
            seg[0, nd] = -5.0
        if add_small_drop:
            sd = (uu >= u0 + 130) & (uu <= u0 + 132) & (vv >= int(round(v_b)) - 4) & (vv <= int(round(v_b)) - 2)
            seg[1, sd] = 5.0
            seg[0, sd] = -5.0
        ll = np.full((4, loc.HM_H, loc.HM_W), -8.0, dtype=np.float32)
        ll[0] = -((uu - u_l) ** 2 + (vv - v_l) ** 2) / (2.0 * 1.5 ** 2) * 4.0
        ll[1] = -((uu - u_r) ** 2 + (vv - v_r) ** 2) / (2.0 * 1.5 ** 2) * 4.0
        ll[2] = -((vv - v_b) ** 2) / 2.0 * 4.0
        ll[3] = ll[2]
        return loc.decode_outputs(seg, ll, np.array([5.0, 5.0, 3.0, -5.0, -5.0], dtype=np.float32), meta)

    # Sanity check: verified needle residue WITHOUT small 2nd drop passes exemption
    assert loc.validate_priors(_build(with_needle=True, add_small_drop=False), valid_thresh=0.90)["retracted_residue_exempt"] is True

    # Case A: top narrow blob WITHOUT needle evidence + high extra_drop -> MUST reject
    with pytest.raises(loc.LocatorRejected, match="secondary drop|pendant|extra_drop"):
        loc.validate_priors(_build(with_needle=False, add_small_drop=False), valid_thresh=0.90)

    # Case B: verified needle residue + small 3x3 real second drop + high extra_drop -> MUST reject
    with pytest.raises(loc.LocatorRejected, match="extra_drop"):
        loc.validate_priors(_build(with_needle=True, add_small_drop=True), valid_thresh=0.90)


def test_high_sens_baseline_guard_blocks_uncorroborated_ambiguity(monkeypatch):
    s = sim.simulate_sessile(sim.SessileSpec(theta_deg=90.0, radius_px=80.0, horizon_offset_px=0.0, seed=19))
    base_pred = _oracle_pred(s)
    # Construct tilted N_phys giving dn_l=-2.0, dn_r=+2.0 (mean delta_n == 0.0!)
    opt_b = base_pred.optical_baseline if base_pred.optical_baseline is not None else base_pred.baseline
    xl, xr = base_pred.left_contact.x, base_pred.right_contact.x
    xm = 0.5 * (xl + xr)
    y0 = opt_b.k * xm + opt_b.b
    k_tilt = opt_b.k + 4.0 / max(10.0, xr - xl)
    b_tilt = y0 - k_tilt * xm
    tilted_phys = loc.BaselineDecode(
        k=k_tilt, b=b_tilt, n_cols=base_pred.baseline.n_cols, mad_px=0.4,
        col_u=base_pred.baseline.col_u, col_v=base_pred.baseline.col_v,
        col_span_frac=0.9, saturated_frac=0.0,
    )
    pred = loc.LocatorPrediction(
        seg_probs=base_pred.seg_probs,
        seg_mask=base_pred.seg_mask,
        left_contact=base_pred.left_contact,
        right_contact=base_pred.right_contact,
        baseline=tilted_phys,
        valid_logit=base_pred.valid_logit,
        valid_prob=0.99,
        optical_baseline=opt_b,
        quality=base_pred.quality,
        meta=base_pred.meta,
    )
    fm, md, _sec, ndl, _dp = loc._extract_components(pred)  # noqa: SLF001
    pol = loc._detect_polarity(s.image, fm)  # noqa: SLF001
    gproc = cv2.bitwise_not(s.image) if pol == "bright" else s.image

    # Test 1: dn_l=-2.0, dn_r=+2.0 (mean 0.0) blocked by tightened near_zero_dn -> S2_BASELINE
    for fake_sens in ((None, None), (145.0, 2.8)):
        monkeypatch.setattr(loc, "_estimate_init_sensitivity", lambda _t, _h, fs=fake_sens: fs)
        with pytest.raises(loc.LocatorRejected, match="baseline uncertain|candidate_ambiguity"):
            loc._select_dual_hypothesis_baseline(gproc, s.image, pred, md, ndl, polarity=pol)  # noqa: SLF001

    # Test 2a: dn_l=-1.2, dn_r=+1.2 passes near_zero_dn but MUST be blocked by unified high_sens guard
    k_tilt2 = opt_b.k + 2.4 / max(10.0, xr - xl)
    tilted_phys2 = loc.BaselineDecode(
        k=k_tilt2, b=y0 - k_tilt2 * xm, n_cols=base_pred.baseline.n_cols, mad_px=0.4,
        col_u=base_pred.baseline.col_u, col_v=base_pred.baseline.col_v,
        col_span_frac=0.9, saturated_frac=0.0,
    )
    pred2 = loc.LocatorPrediction(
        seg_probs=base_pred.seg_probs, seg_mask=base_pred.seg_mask,
        left_contact=base_pred.left_contact, right_contact=base_pred.right_contact,
        baseline=tilted_phys2, valid_logit=base_pred.valid_logit, valid_prob=0.99,
        optical_baseline=opt_b, quality=base_pred.quality, meta=base_pred.meta,
    )
    monkeypatch.setattr(loc, "_estimate_init_sensitivity", lambda _t, _h: (145.0, 2.8))
    with pytest.raises(loc.LocatorRejected, match="candidate_ambiguity"):
        loc._select_dual_hypothesis_baseline(gproc, s.image, pred2, md, ndl, polarity=pol)  # noqa: SLF001

    # Test 2b: unknown sensitivity (None, None) MUST treat prior_conflict + 2.0 px offset as high_sens ambiguity
    monkeypatch.setattr(loc, "_estimate_init_sensitivity", lambda _t, _h: (None, None))
    with pytest.raises(loc.LocatorRejected, match="candidate_ambiguity"):
        loc._select_dual_hypothesis_baseline(gproc, s.image, pred, md, ndl, polarity=pol, prior_conflict=True)  # noqa: SLF001


def test_g5_missing_evidence_and_strict_standard_tier(monkeypatch):
    # 1. Missing jackknife evidence on short arc returns conservative SE + False flag
    u_se, ok = loc._block_bootstrap_u_fit(pr, np.linspace(-15.0, -2.0, 8), np.linspace(10.0, 18.0, 8), np.ones(8))  # noqa: SLF001
    assert ok is False and u_se >= 1.8

    # 2. Per-side e_px catches bad side 0 (e=1.0, s=0.8 -> 1.25 > 1.20) despite high-sens side 1 (s=4.0)
    r0 = 0.5 / math.sin(math.radians(0.4))
    r1 = 0.5 / math.sin(math.radians(2.0))
    res_mock = {
        "left": {
            "angle": 90.0, "alpha": 0.0, "model_wide": (0.0, 0.0, r0), "model_near": None,
            "obs_t": np.linspace(-20.0, -2.0, 12), "obs_r_pos": np.full(12, r0), "obs_z": np.full(12, 8.0),
            "ids_wide": np.arange(12), "ids_near": None, "u_fit_deg": 0.3, "u_window_deg": 0.0,
            "win_gap_deg": 0.0, "e_scale_deg": 0.0, "evidence_incomplete": False,
        },
        "right": {
            "angle": 90.0, "alpha": 0.0, "model_wide": (0.0, 0.0, r1), "model_near": None,
            "obs_t": np.linspace(-20.0, -2.0, 12), "obs_r_pos": np.full(12, r1), "obs_z": np.full(12, 8.0),
            "ids_wide": np.arange(12), "ids_near": None, "u_fit_deg": 0.3, "u_window_deg": 0.0,
            "win_gap_deg": 0.0, "e_scale_deg": 0.0, "evidence_incomplete": False,
        },
    }

    def _fake_sidefit(_pr, _t, r_pos, _z, _wr, _hd, _sc, w_contact=None, eps_shift=0.0, frozen_idx=None):
        _ = (w_contact, frozen_idx)
        if abs(float(r_pos[0]) - r0) < 1.0:
            th = (89.6 - 1.0) if eps_shift < 0 else (90.4 - 1.0)
        else:
            th = (88.0 - 0.1) if eps_shift < 0 else (92.0 - 0.1)
        return (th, 0.0, 0.0, None), np.arange(12), np.ones(12)

    monkeypatch.setattr(loc, "_sidefit_obs", _fake_sidefit)
    with pytest.raises(loc.LocatorRejected, match="e_px=1.25"):
        loc._check_perturbation_qc(res_mock, w_ref=100.0, h_drop=60.0, u_baseline_px=0.5)  # noqa: SLF001

    # 3. _quality_tier_for_qc rejects standard tier when any standard gate or evidence flag fails
    base_g5 = {"u_theta_deg": 2.0, "e_extra_deg": 0.8, "e_px": 0.5, "win_gap_max_deg": 1.0, "evidence_incomplete": False}
    assert loc._quality_tier_for_qc(base_g5)[0] == "rescue_standard"  # noqa: SLF001
    assert loc._quality_tier_for_qc({**base_g5, "e_extra_deg": 1.5})[0] == "rescue_low_quality"  # noqa: SLF001
    assert loc._quality_tier_for_qc({**base_g5, "win_gap_max_deg": 2.5})[0] == "rescue_low_quality"  # noqa: SLF001
    assert loc._quality_tier_for_qc({**base_g5, "evidence_incomplete": True})[0] == "rescue_low_quality"  # noqa: SLF001


def test_measure_with_locator_rescue_mode_exact_physics_identity():
    s = sim.simulate_sessile(sim.SessileSpec(theta_deg=82.0, radius_px=90.0, seed=5))
    phys = pr.measure(s.image)

    class _ExplodingLocator:
        def predict(self, _img):
            raise AssertionError("rescue mode must not call locator.predict when physics succeeds")

    resc = loc.measure_with_locator(s.image, locator=_ExplodingLocator(), mode="rescue")
    assert resc["locator"] == "physics_primary"
    assert resc["quality_tier"] == "precision_primary"
    assert resc["avg"] == phys["avg"]

