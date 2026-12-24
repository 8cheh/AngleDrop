"""Unit tests for drop3d.simulator."""
from __future__ import annotations

import json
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

import drop3d  # noqa: E402
from drop3d import simulator as sim  # noqa: E402
import precision as pr  # noqa: E402


def test_determinism_identical_bytes():
    spec1 = sim.sample_spec("realistic", seed=12345, theta_deg=88.0)
    spec2 = sim.sample_spec("realistic", seed=12345, theta_deg=88.0)
    s1 = sim.simulate_sessile(spec1)
    s2 = sim.simulate_sessile(spec2)
    assert np.array_equal(s1.image, s2.image)
    assert np.array_equal(s1.mask, s2.mask)
    assert s1.truth == s2.truth


@pytest.mark.parametrize("bond", [0.0, 0.25])
@pytest.mark.parametrize("theta", [30.0, 90.0, 135.0])
def test_sessile_meridian_angles_and_overhang(bond: float, theta: float):
    mer = sim.sessile_meridian(theta, bond=bond, radius_px=120.0, asymmetry=0.0, n_pts=200)
    assert mer["theta_left_deg"] == pytest.approx(theta, abs=1e-6)
    assert mer["theta_right_deg"] == pytest.approx(theta, abs=1e-6)
    assert mer["z_left"][-1] == pytest.approx(0.0, abs=1e-9)
    assert mer["z_right"][-1] == pytest.approx(0.0, abs=1e-9)
    if theta > 90.0:
        assert mer["max_r_px"] > mer["contact_r_right"] + 1.0
    else:
        assert mer["max_r_px"] == pytest.approx(mer["contact_r_right"], abs=1e-6)


def test_sessile_meridian_asymmetry_formula():
    theta = 110.0
    asym = 0.08
    mer = sim.sessile_meridian(theta, bond=0.2, radius_px=120.0, asymmetry=asym)
    t_rad = math.radians(theta)
    exp_r = math.degrees(math.atan2(math.sin(t_rad), (1.0 + asym) * math.cos(t_rad)))
    exp_l = math.degrees(math.atan2(math.sin(t_rad), (1.0 - asym) * math.cos(t_rad)))
    assert mer["theta_right_deg"] == pytest.approx(exp_r, abs=1e-9)
    assert mer["theta_left_deg"] == pytest.approx(exp_l, abs=1e-9)


def test_reflection_caustic_and_needle_mask_invariants():
    spec = sim.SessileSpec(
        theta_deg=118.0,
        bond=0.15,
        radius_px=110.0,
        tilt_k=0.03,
        reflection_strength=0.8,
        internal_caustic=0.6,
        needle_mode="inserted",
        needle_width_px=16.0,
        seed=7,
    )
    sample = sim.simulate_sessile(spec)
    h, w = sample.mask.shape
    yy, xx = np.ogrid[:h, :w]
    k = sample.truth["baseline_k"]
    b = sample.truth["baseline_b"]
    below = yy > (k * xx + b + 1.5)
    # Mirror reflection pixels below the tilted baseline must NEVER be class 1 (drop)
    assert not np.any(sample.mask[below] == sim.MASK_DROP)
    assert np.any(sample.mask[below] == sim.MASK_SUBSTRATE)
    # Needle class present
    assert np.any(sample.mask == sim.MASK_NEEDLE)
    # Internal caustic stays inside drop (class 1)
    assert np.count_nonzero(sample.mask == sim.MASK_DROP) > 1000


@pytest.mark.parametrize("theta", [45.0, 90.0, 125.0])
def test_clean_sessile_measured_by_precision(theta: float):
    cv2.setNumThreads(1)
    spec = sim.sample_spec("clean", seed=900 + int(theta), theta_deg=theta)
    sample = sim.simulate_sessile(spec)
    res = pr.measure(sample.image)
    assert abs(float(res["avg"]) - theta) < 1.5


def test_simulate_pendant_recovers_bond():
    sample = sim.simulate_pendant(bond=0.30, radius_px=60.0, psf_sigma=0.4, vignette=0.05, seed=0)
    assert sample.image.dtype == np.uint8
    seg = drop3d.segment_drop(sample.image)
    assert seg.ok
    pts = drop3d.extract_profile(sample.image, seg)
    fit = drop3d.young_laplace_fit(pts)
    assert fit.ok
    assert abs(fit.bond - 0.30) / 0.30 < 0.05


def test_generate_dataset_and_disjoint_seeds(tmp_path: Path):
    train_dir = tmp_path / "train"
    val_dir = tmp_path / "val"
    m_train = sim.generate_dataset(train_dir, n_samples=4, split="train", seed=42, shape=(120, 160))
    m_val = sim.generate_dataset(val_dir, n_samples=4, split="val", seed=42, shape=(120, 160))

    train_recs = [json.loads(line) for line in m_train.read_text(encoding="utf-8").splitlines() if line]
    val_recs = [json.loads(line) for line in m_val.read_text(encoding="utf-8").splitlines() if line]
    assert len(train_recs) == 4
    assert len(val_recs) == 4
    assert set(r["seed"] for r in train_recs).isdisjoint(r["seed"] for r in val_recs)

    for rec in train_recs:
        img = cv2.imread(str(train_dir / rec["image"]), cv2.IMREAD_GRAYSCALE)
        msk = cv2.imread(str(train_dir / rec["mask"]), cv2.IMREAD_GRAYSCALE)
        assert img is not None and img.shape == (120, 160)
        assert msk is not None and msk.shape == (120, 160)
        assert set(np.unique(msk).tolist()).issubset({0, 1, 2, 3})


def test_horizon_offset_separates_render_from_physical_labels():
    base_spec = sim.SessileSpec(
        theta_deg=110.0,
        bond=0.10,
        radius_px=100.0,
        tilt_k=0.02,
        reflection_strength=0.70,
        horizon_offset_px=0.0,
        sub_blur_sigma=0.0,
        seed=101,
    )
    off_spec = sim.SessileSpec(
        theta_deg=110.0,
        bond=0.10,
        radius_px=100.0,
        tilt_k=0.02,
        reflection_strength=0.70,
        horizon_offset_px=12.0,
        sub_blur_sigma=3.0,
        stage_dust=2,
        seed=101,
    )
    s0 = sim.simulate_sessile(base_spec)
    s1 = sim.simulate_sessile(off_spec)
    # Physical drop/needle masks and contact/physical baseline labels MUST be identical
    # despite optical horizon shift & stage blur (substrate mask aligns with visible optical horizon!)
    assert np.array_equal(s0.mask == sim.MASK_DROP, s1.mask == sim.MASK_DROP)
    assert np.array_equal(s0.mask == sim.MASK_NEEDLE, s1.mask == sim.MASK_NEEDLE)
    assert s0.truth["left_contact"] == s1.truth["left_contact"]
    assert s0.truth["right_contact"] == s1.truth["right_contact"]
    assert s0.truth["baseline_b"] == s1.truth["baseline_b"]
    expected_opt_b = s0.truth["baseline_b"] - 12.0 * (1.0 + 0.02 ** 2) ** 0.5
    assert abs(s1.truth["optical_baseline_b"] - expected_opt_b) < 1e-6
    assert s0.truth["measurable"] is True and s1.truth["measurable"] is True
    # Rendered image pixels MUST differ
    assert not np.array_equal(s0.image, s1.image)


@pytest.mark.parametrize("ood_mode", ["border_touch_drop", "pendant_plus_sessile"])
def test_new_ood_modes_marked_unmeasurable(ood_mode: str):
    spec = sim.SessileSpec(theta_deg=115.0, radius_px=100.0, ood_mode=ood_mode, needle_width_px=18.0, seed=19)
    sample = sim.simulate_sessile(spec)
    assert sample.truth["measurable"] is False
    assert sample.image.dtype == np.uint8
    assert sample.image.shape == (480, 640)
    assert np.any(sample.mask == sim.MASK_DROP)
