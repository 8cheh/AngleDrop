"""Physics-optical droplet simulator for AngleDrop benchmarking and ML data generation.

Pure ``numpy + scipy + opencv-python`` implementation (zero PyTorch dependency).
Generates deterministic synthetic sessile and pendant drop frames with exact
continuous geometry truth, 4-class semantic masks, and realistic optical
degradations:

* Exact spherical cap (``Bo = 0``) and sessile Young-Laplace (``Bo > 0``,
  ``SESSILE = +1``) meridians with optional left/right asymmetry.
* Supersampled anti-aliased rasterization (default ``4x``) preserving
  hydrophobic ``> 90 deg`` overhangs and sub-pixel triple-point geometry.
* Tilted finite-thickness or half-plane substrates with optional bright double
  lower rim and vertically decaying mirror reflection (reflection pixels stay
  in class ``2 = substrate``, never class ``1 = drop``).
* Dark/bright backlight polarity, internal caustic transmission highlight
  (class ``1 = drop``), background gradient, radial vignetting, syringe needle
  modes (``none``, ``hover``, ``touch``, ``inserted``, ``off_axis``; class ``3``),
  Gaussian PSF blur, motion blur, sensor noise, and optional JPEG compression.
* OOD negative modes (``empty_substrate``, ``flat_blank``, ``noise_only``,
  ``multi_drop``, ``clipped_drop``, ``needle_blocks_contact``) with varied
  lighting/polarity/tilt so downstream detectors cannot learn trivial shortcuts.
* Seed-disjoint ``generate_dataset()`` exporter writing PNG frames, 4-class
  uint8 masks, and ``manifest.jsonl``.

Mask class convention (``uint8``):
    0 = background
    1 = drop (includes internal caustic highlights; strictly above baseline)
    2 = substrate (includes mirror reflections below baseline)
    3 = needle

Note: synthetic accuracy validates numerical pipelines, edge cases, and
rejection logic; it does NOT substitute for calibration on real instrument data.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.optimize import brentq

from .segmentation import synthesise_drop_image
from .younglaplace import YoungLaplaceShape

__all__ = [
    "SessileSpec",
    "SimSample",
    "PRESETS",
    "SPLIT_SEED_OFFSETS",
    "sessile_meridian",
    "simulate_sessile",
    "simulate_pendant",
    "sample_spec",
    "generate_dataset",
]

MASK_BACKGROUND = 0
MASK_DROP = 1
MASK_SUBSTRATE = 2
MASK_NEEDLE = 3

SPLIT_SEED_OFFSETS: dict[str, int] = {
    "train": 0,
    "val": 10_000_000,
    "test": 20_000_000,
}

OOD_MODES: tuple[str, ...] = (
    "empty_substrate",
    "flat_blank",
    "noise_only",
    "multi_drop",
    "clipped_drop",
    "needle_blocks_contact",
    "border_touch_drop",
    "pendant_plus_sessile",
)

PRESETS: dict[str, dict[str, Any]] = {
    "clean": {
        "bond_range": (0.0, 0.0),
        "asymmetry_range": (0.0, 0.0),
        "tilt_k_range": (-0.005, 0.005),
        "polarities": ("dark",),
        "reflection_range": (0.0, 0.0),
        "caustic_prob": 0.0,
        "double_rim_prob": 0.0,
        "finite_thickness_prob": 0.0,
        "needle_modes": ("none",),
        "psf_sigma_range": (0.95, 1.25),
        "motion_blur_prob": 0.0,
        "noise_sigma_range": (0.8, 1.6),
        "bg_grad_range": (0.0, 0.0),
        "vignette_range": (0.0, 0.0),
        "jpeg_prob": 0.0,
    },
    "realistic": {
        "bond_range": (0.0, 0.35),
        "asymmetry_range": (-0.04, 0.04),
        "tilt_k_range": (-0.04, 0.04),
        "polarities": ("dark", "bright"),
        "reflection_range": (0.0, 0.45),
        "caustic_prob": 0.45,
        "double_rim_prob": 0.35,
        "finite_thickness_prob": 0.45,
        "needle_modes": ("none", "none", "hover", "touch"),
        "psf_sigma_range": (0.8, 1.8),
        "motion_blur_prob": 0.08,
        "noise_sigma_range": (1.0, 4.0),
        "bg_grad_range": (-18.0, 18.0),
        "vignette_range": (0.0, 0.18),
        "jpeg_prob": 0.25,
    },
    "harsh": {
        "bond_range": (0.0, 0.55),
        "asymmetry_range": (-0.10, 0.10),
        "tilt_k_range": (-0.08, 0.08),
        "polarities": ("dark", "bright"),
        "reflection_range": (0.20, 0.85),
        "caustic_prob": 0.70,
        "double_rim_prob": 0.65,
        "finite_thickness_prob": 0.65,
        "needle_modes": ("none", "hover", "touch", "inserted", "off_axis"),
        "psf_sigma_range": (1.2, 2.8),
        "motion_blur_prob": 0.25,
        "noise_sigma_range": (2.5, 9.0),
        "bg_grad_range": (-38.0, 38.0),
        "vignette_range": (0.10, 0.35),
        "jpeg_prob": 0.55,
    },
    "ood": {
        "bond_range": (0.0, 0.40),
        "asymmetry_range": (-0.06, 0.06),
        "tilt_k_range": (-0.06, 0.06),
        "polarities": ("dark", "bright"),
        "reflection_range": (0.0, 0.55),
        "caustic_prob": 0.40,
        "double_rim_prob": 0.40,
        "finite_thickness_prob": 0.50,
        "needle_modes": ("none", "hover", "touch"),
        "psf_sigma_range": (0.9, 2.2),
        "motion_blur_prob": 0.10,
        "noise_sigma_range": (1.2, 6.0),
        "bg_grad_range": (-24.0, 24.0),
        "vignette_range": (0.0, 0.25),
        "jpeg_prob": 0.30,
    },
}


@dataclass
class SessileSpec:
    """Parameters describing one synthetic sessile-drop frame."""

    theta_deg: float = 85.0
    bond: float = 0.0
    radius_px: float = 130.0
    asymmetry: float = 0.0
    shape: tuple[int, int] = (480, 640)
    cx: float | None = None
    base_y: float | None = None
    tilt_k: float = 0.0
    polarity: str = "dark"
    substrate_thickness: float | None = None
    double_rim: bool = False
    reflection_strength: float = 0.0
    internal_caustic: float = 0.0
    caustic_offset_x: float = 0.08
    bg_level: float | None = None
    drop_level: float | None = None
    substrate_level: float | None = None
    bg_gradient: tuple[float, float] = (0.0, 0.0)
    vignette: float = 0.0
    needle_mode: str = "none"
    needle_width_px: float = 16.0
    needle_offset_px: float = 0.0
    psf_sigma: float = 1.1
    motion_blur_len: int = 0
    motion_blur_angle_deg: float = 0.0
    noise_sigma: float = 1.2
    shot_noise: float = 0.0
    jpeg_quality: int | None = None
    supersample: int = 4
    horizon_offset_px: float = 0.0
    sub_blur_sigma: float = 0.0
    meniscus_flare: float = 0.0
    stage_dust: int = 0
    stage_lip: bool = False
    ood_mode: str = "none"
    tier: str = "custom"
    seed: int = 0


@dataclass
class SimSample:
    """Rendered synthetic droplet image, semantic mask, and exact truth."""

    image: np.ndarray
    mask: np.ndarray
    truth: dict[str, Any] = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Geometry
# --------------------------------------------------------------------------- #
def _sessile_branch(bond: float, theta_rad: float, n_pts: int) -> tuple[np.ndarray, np.ndarray, float, float, float]:
    """Return dimensionless ``(r, z, s_c, r_c, z_c)`` from apex to contact line."""
    if bond == 0.0:
        s = np.linspace(0.0, theta_rad, n_pts)
        r = np.sin(s)
        z = 1.0 - np.cos(s)
        return r, z, float(theta_rad), float(math.sin(theta_rad)), float(1.0 - math.cos(theta_rad))

    sh = YoungLaplaceShape(bond=bond, invert=False)
    s_arr = sh._s  # noqa: SLF001 - cached solver knots
    phi_arr = sh.phi

    # Restrict strictly to the first monotonic prefix where phi climbs 0 -> pi.
    # For SESSILE (sigma=+1) with Bo > 0, phi keeps climbing past pi to 600+ deg.
    stop_idx = len(phi_arr)
    for i in range(1, len(phi_arr)):
        if phi_arr[i] < phi_arr[i - 1]:
            stop_idx = i
            break
    s_mono = s_arr[:stop_idx]
    phi_mono = phi_arr[:stop_idx]

    hit = np.where(phi_mono >= theta_rad)[0]
    if hit.size == 0:
        raise ValueError(
            f"sessile Y-L profile (Bo={bond}) did not reach theta={math.degrees(theta_rad):.2f} deg"
        )
    idx = int(hit[0])
    if idx == 0:
        s_c = float(s_mono[0])
    else:
        s_a = float(s_mono[idx - 1])
        s_b = float(s_mono[idx])
        s_c = float(
            brentq(lambda s: float(sh.profile(s)[2][0]) - theta_rad, s_a, s_b, xtol=1e-12)
        )

    s = np.linspace(0.0, s_c, n_pts)
    r, z, _phi = sh.profile(s)
    r_c = float(r[-1])
    z_c = float(z[-1])
    return np.asarray(r, dtype=float), np.asarray(z, dtype=float), s_c, r_c, z_c


def sessile_meridian(
    theta_deg: float,
    bond: float = 0.0,
    radius_px: float = 130.0,
    asymmetry: float = 0.0,
    n_pts: int = 240,
) -> dict[str, Any]:
    """Compute local substrate-centered sessile drop meridian and exact angles.

    Local frame has origin at the center of the contact line projected onto the
    baseline, ``z_up >= 0`` pointing into the liquid, left branch ``r <= 0``,
    and right branch ``r >= 0``.
    """
    theta_deg = float(theta_deg)
    bond = float(bond)
    radius_px = float(radius_px)
    asymmetry = float(asymmetry)
    if not (5.0 <= theta_deg <= 175.0):
        raise ValueError(f"theta_deg must be in [5, 175], got {theta_deg}")
    if not (0.0 <= bond <= 0.6):
        raise ValueError(f"bond must be in [0, 0.6], got {bond}")
    if not (math.isfinite(radius_px) and radius_px > 0.0):
        raise ValueError(f"radius_px must be finite and > 0, got {radius_px}")
    if abs(asymmetry) > 0.15:
        raise ValueError(f"asymmetry must be in [-0.15, 0.15], got {asymmetry}")
    n_pts = max(32, int(n_pts))

    theta_rad = math.radians(theta_deg)
    r_dim, z_dim, s_c, r_c, z_c = _sessile_branch(bond, theta_rad, n_pts)

    z_up = radius_px * (z_c - z_dim)
    z_up[-1] = 0.0
    z_up = np.maximum(z_up, 0.0)

    sx_right = 1.0 + asymmetry
    sx_left = 1.0 - asymmetry
    r_right = radius_px * sx_right * r_dim
    r_left = -radius_px * sx_left * r_dim

    # Closed polygon: left contact -> apex -> right contact
    r_closed = np.concatenate([r_left[::-1], r_right[1:]])
    z_closed = np.concatenate([z_up[::-1], z_up[1:]])

    sin_t = math.sin(theta_rad)
    cos_t = math.cos(theta_rad)
    theta_right_deg = math.degrees(math.atan2(sin_t, sx_right * cos_t))
    theta_left_deg = math.degrees(math.atan2(sin_t, sx_left * cos_t))

    return {
        "r_left": r_left,
        "z_left": z_up.copy(),
        "r_right": r_right,
        "z_right": z_up.copy(),
        "r_closed": r_closed,
        "z_closed": z_closed,
        "theta_deg": theta_deg,
        "theta_left_deg": float(theta_left_deg),
        "theta_right_deg": float(theta_right_deg),
        "bond": bond,
        "radius_px": radius_px,
        "asymmetry": asymmetry,
        "contact_r_left": float(abs(r_left[-1])),
        "contact_r_right": float(abs(r_right[-1])),
        "height_px": float(z_up[0]),
        "max_r_px": float(max(np.max(np.abs(r_left)), np.max(np.abs(r_right)))),
        "s_c": float(s_c),
        "r_c": float(r_c),
        "z_c": float(z_c),
    }


def _local_to_image(r: np.ndarray, z_up: np.ndarray, cx: float, base_y: float, tilt_k: float) -> tuple[np.ndarray, np.ndarray]:
    """Map local ``(r, z_up)`` coordinates to image ``(x, y)``."""
    q = math.hypot(1.0, tilt_k)
    x = cx + (r + tilt_k * z_up) / q
    y = base_y + (tilt_k * r - z_up) / q
    return x, y


def _to_ss_poly(x: np.ndarray, y: np.ndarray, ss: int) -> np.ndarray:
    """Convert continuous image coords to OpenCV supersampled integer polygon."""
    x_ss = (x + 0.5) * ss - 0.5
    y_ss = (y + 0.5) * ss - 0.5
    return np.round(np.column_stack([x_ss, y_ss])).astype(np.int32)


def _motion_blur_kernel(length: int, angle_deg: float) -> np.ndarray:
    ksize = max(3, int(length) | 1)
    kern = np.zeros((ksize, ksize), dtype=np.float32)
    c = (ksize - 1) / 2.0
    ang = math.radians(angle_deg)
    dx = c * math.cos(ang)
    dy = c * math.sin(ang)
    cv2.line(
        kern,
        (int(round(c - dx)), int(round(c - dy))),
        (int(round(c + dx)), int(round(c + dy))),
        1.0,
        1,
    )
    total = float(kern.sum())
    return kern / total if total > 0.0 else kern


def _draw_drop_and_mirror(
    drop_cov_ss: np.ndarray,
    mirror_cov_ss: np.ndarray,
    caustic_ss: np.ndarray,
    meridian: dict[str, Any],
    cx: float,
    base_y: float,
    tilt_k: float,
    ss: int,
    internal_caustic: float,
    caustic_offset_x: float,
    reflection_strength: float,
) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
    """Fill drop polygon, optional caustic highlight, and mirrored reflection."""
    rx, ry = _local_to_image(meridian["r_closed"], meridian["z_closed"], cx, base_y, tilt_k)
    poly = _to_ss_poly(rx, ry, ss)
    cv2.fillPoly(drop_cov_ss, [poly], 1.0)

    if internal_caustic > 0.0:
        height = max(2.0, float(meridian["height_px"]))
        max_r = max(2.0, float(meridian["max_r_px"]))
        c_r = caustic_offset_x * max_r
        c_z = 0.44 * height
        a_px = max(1.5, 0.34 * max_r)
        b_px = max(1.5, 0.28 * height)
        ang_t = np.linspace(0.0, 2.0 * math.pi, 48, endpoint=False)
        er = c_r + a_px * np.cos(ang_t)
        ez = c_z + b_px * np.sin(ang_t)
        ex, ey = _local_to_image(er, ez, cx, base_y, tilt_k)
        c_poly = _to_ss_poly(ex, ey, ss)
        local_c = np.zeros_like(caustic_ss)
        cv2.fillPoly(local_c, [c_poly], 1.0)
        k_blur = max(3, int(round(max(2.0, 0.14 * min(a_px, b_px)) * ss)) | 1)
        local_c = cv2.GaussianBlur(local_c, (k_blur, k_blur), 0.22 * min(a_px, b_px) * ss)
        np.maximum(caustic_ss, float(internal_caustic) * local_c * (drop_cov_ss > 0.5), out=caustic_ss)

    if reflection_strength > 0.0:
        mx, my = _local_to_image(meridian["r_closed"], -meridian["z_closed"], cx, base_y, tilt_k)
        mpoly = _to_ss_poly(mx, my, ss)
        cv2.fillPoly(mirror_cov_ss, [mpoly], 1.0)

    lx, ly = _local_to_image(
        np.array([meridian["r_left"][-1]]), np.array([0.0]), cx, base_y, tilt_k
    )
    rx_c, ry_c = _local_to_image(
        np.array([meridian["r_right"][-1]]), np.array([0.0]), cx, base_y, tilt_k
    )
    ax, ay = _local_to_image(
        np.array([0.0]), np.array([meridian["height_px"]]), cx, base_y, tilt_k
    )
    return (
        (float(lx[0]), float(ly[0])),
        (float(rx_c[0]), float(ry_c[0])),
        (float(ax[0]), float(ay[0])),
    )


def _needle_rect(
    apex_xy: tuple[float, float],
    left_xy: tuple[float, float],
    right_xy: tuple[float, float],
    height_px: float,
    mode: str,
    width_px: float,
    offset_px: float,
    tilt_k: float,
    h_img: int,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return image-space ``(x, y)`` polygon of syringe needle or ``None``."""
    if mode == "none":
        return None
    ax, ay = apex_xy
    half_w = max(2.5, 0.5 * float(width_px))
    q = math.hypot(1.0, tilt_k)

    # Normal pointing up (from substrate toward top of frame) is (tilt_k, -1)/q.
    # For a realistic goniometer, the syringe needle is vertical in image space.
    cx_n = ax + float(offset_px)
    if mode == "hover":
        y_bot = ay - max(10.0, 0.22 * height_px)
    elif mode == "touch":
        y_bot = ay + 1.0
    elif mode == "inserted":
        y_bot = ay + min(0.45 * height_px, max(12.0, 0.35 * height_px))
    elif mode == "off_axis":
        shift = offset_px if abs(offset_px) > 1.0 else max(18.0, 0.35 * abs(right_xy[0] - left_xy[0]))
        cx_n = ax + shift
        y_bot = ay + min(0.38 * height_px, max(8.0, 0.28 * height_px))
    elif mode == "blocks_contact":
        side = -1.0 if offset_px < 0 else 1.0
        target_x, target_y = (left_xy if side < 0 else right_xy)
        cx_n = target_x
        y_bot = target_y + 2.0
        half_w = max(half_w, 12.0)
    else:
        raise ValueError(f"unknown needle_mode: {mode!r}")

    y_bot = float(min(y_bot, h_img - 1.0))
    _ = q
    xs = np.array([cx_n - half_w, cx_n + half_w, cx_n + half_w, cx_n - half_w], dtype=float)
    ys = np.array([-20.0, -20.0, y_bot, y_bot], dtype=float)
    return xs, ys


def _resolve_levels(spec: SessileSpec, rng: np.random.Generator) -> tuple[float, float, float]:
    if spec.polarity == "dark":
        bg = float(spec.bg_level) if spec.bg_level is not None else float(rng.uniform(208.0, 240.0))
        sub = float(spec.substrate_level) if spec.substrate_level is not None else float(rng.uniform(35.0, 108.0))
        drp = float(spec.drop_level) if spec.drop_level is not None else float(rng.uniform(18.0, 56.0))
    elif spec.polarity == "bright":
        bg = float(spec.bg_level) if spec.bg_level is not None else float(rng.uniform(18.0, 44.0))
        sub = float(spec.substrate_level) if spec.substrate_level is not None else float(rng.uniform(122.0, 166.0))
        drp = float(spec.drop_level) if spec.drop_level is not None else float(rng.uniform(202.0, 242.0))
    else:
        raise ValueError(f"polarity must be 'dark' or 'bright', got {spec.polarity!r}")
    return bg, sub, drp


def simulate_sessile(spec: SessileSpec) -> SimSample:
    """Render one deterministic synthetic sessile-drop image with mask & truth."""
    h, w = int(spec.shape[0]), int(spec.shape[1])
    if h < 64 or w < 64:
        raise ValueError(f"shape must be at least (64, 64), got {spec.shape}")
    ss = max(1, min(8, int(spec.supersample)))
    rng = np.random.default_rng(int(spec.seed))

    bg_level, sub_level, drop_level = _resolve_levels(spec, rng)
    tilt_k = float(spec.tilt_k)
    q = math.hypot(1.0, tilt_k)

    # Pure flat/noise OOD cases short-circuit before geometry
    if spec.ood_mode in ("flat_blank", "noise_only"):
        base_val = float(rng.uniform(55.0, 200.0))
        img = np.full((h, w), base_val, dtype=np.float32)
        if spec.ood_mode == "noise_only":
            sigma = max(8.0, float(spec.noise_sigma) * 3.0)
            img += rng.normal(0.0, sigma, size=(h, w)).astype(np.float32)
        else:
            img += rng.normal(0.0, max(0.2, float(spec.noise_sigma) * 0.3), size=(h, w)).astype(np.float32)
        img_u8 = np.clip(np.round(img), 0, 255).astype(np.uint8)
        mask = np.zeros((h, w), dtype=np.uint8)
        return SimSample(
            image=img_u8,
            mask=mask,
            truth={
                "kind": "sessile",
                "tier": spec.tier,
                "seed": int(spec.seed),
                "measurable": False,
                "ood_mode": spec.ood_mode,
                "polarity": spec.polarity,
                "shape": [h, w],
                "theta_deg": None,
                "theta_left_deg": None,
                "theta_right_deg": None,
                "baseline_k": None,
                "baseline_b": None,
                "optical_baseline_k": None,
                "optical_baseline_b": None,
                "has_drop": False,
                "extra_drop": False,
                "drop_clipped": False,
                "contact_occluded": False,
                "left_contact": None,
                "right_contact": None,
                "apex": None,
                "bond": None,
                "radius_px": None,
                "needle_mode": "none",
            },
        )

    base_y = float(spec.base_y) if spec.base_y is not None else float(round(0.735 * h) + rng.uniform(-0.5, 0.5))
    cx = float(spec.cx) if spec.cx is not None else float(0.5 * w + rng.uniform(-0.5, 0.5))
    if spec.ood_mode == "clipped_drop" and spec.cx is None:
        side = -1.0 if int(rng.integers(0, 2)) == 0 else 1.0
        cx = 0.03 * w if side < 0 else 0.97 * w
    elif spec.ood_mode == "border_touch_drop" and spec.cx is None:
        # Nearly full drop whose outer flank crosses the left or right edge
        side = -1.0 if int(rng.integers(0, 2)) == 0 else 1.0
        est_r = min(spec.radius_px, 0.28 * w)
        cx = est_r * 0.72 if side < 0 else w - est_r * 0.72
    base_b = base_y - tilt_k * cx

    hs, ws = h * ss, w * ss
    # Supersampled pixel center coordinates mapped back to original pixel frame
    xs_1d = ((np.arange(ws, dtype=np.float32) + 0.5) / ss - 0.5)[None, :]
    ys_1d = ((np.arange(hs, dtype=np.float32) + 0.5) / ss - 0.5)[:, None]
    # Signed normal distance below physical contact plane (d > 0 inside/below substrate)
    dist_below = ((ys_1d - (tilt_k * xs_1d + base_b)) / q).astype(np.float32)

    horizon_off = max(0.0, float(spec.horizon_offset_px))
    sub_above = dist_below >= 0.0
    if spec.substrate_thickness is not None:
        thickness = max(2.0, float(spec.substrate_thickness))
        physical_sub_ss = sub_above & (dist_below <= thickness)
        optical_sub_ss = (dist_below >= -horizon_off) & (dist_below <= thickness)
    else:
        thickness = None
        physical_sub_ss = sub_above
        optical_sub_ss = dist_below >= -horizon_off

    sub_cov_ss = physical_sub_ss.astype(np.float32)
    opt_sub_cov_ss = optical_sub_ss.astype(np.float32)
    drop_cov_ss = np.zeros((hs, ws), dtype=np.float32)
    mirror_cov_ss = np.zeros((hs, ws), dtype=np.float32)
    caustic_ss = np.zeros((hs, ws), dtype=np.float32)
    needle_cov_ss = np.zeros((hs, ws), dtype=np.float32)

    measurable = spec.ood_mode == "none"
    truth: dict[str, Any] = {
        "kind": "sessile",
        "tier": spec.tier,
        "seed": int(spec.seed),
        "measurable": measurable,
        "ood_mode": spec.ood_mode,
        "polarity": spec.polarity,
        "shape": [h, w],
        "baseline_k": float(tilt_k),
        "baseline_b": float(base_b),
        "baseline_y_center": float(tilt_k * (0.5 * w) + base_b),
        "optical_baseline_k": float(tilt_k),
        "optical_baseline_b": float(base_b - horizon_off * q),
        "horizon_offset_px": float(horizon_off),
        "sub_blur_sigma": float(spec.sub_blur_sigma),
        "substrate_thickness": thickness,
        "double_rim": bool(spec.double_rim),
        "reflection_strength": float(spec.reflection_strength),
        "internal_caustic": float(spec.internal_caustic),
        "needle_mode": spec.needle_mode,
        "theta_deg": None,
        "theta_left_deg": None,
        "theta_right_deg": None,
        "bond": None,
        "radius_px": None,
        "asymmetry": float(spec.asymmetry),
        "left_contact": None,
        "right_contact": None,
        "apex": None,
    }

    if spec.ood_mode == "multi_drop":
        r_multi = min(spec.radius_px, 0.16 * w)
        m1 = sessile_meridian(spec.theta_deg, bond=spec.bond, radius_px=r_multi, asymmetry=0.0)
        theta2 = float(np.clip(spec.theta_deg + rng.uniform(-22.0, 22.0), 30.0, 150.0))
        m2 = sessile_meridian(theta2, bond=spec.bond, radius_px=r_multi * float(rng.uniform(0.8, 1.05)), asymmetry=0.0)
        dx = max(m1["max_r_px"] + m2["max_r_px"] + 28.0, 0.34 * w)
        cx1 = max(m1["max_r_px"] + 22.0, 0.5 * w - 0.5 * dx)
        cx2 = min(w - m2["max_r_px"] - 22.0, 0.5 * w + 0.5 * dx)
        by1 = tilt_k * cx1 + base_b
        by2 = tilt_k * cx2 + base_b
        _draw_drop_and_mirror(
            drop_cov_ss, mirror_cov_ss, caustic_ss, m1, cx1, by1, tilt_k, ss,
            spec.internal_caustic, spec.caustic_offset_x, spec.reflection_strength,
        )
        _draw_drop_and_mirror(
            drop_cov_ss, mirror_cov_ss, caustic_ss, m2, cx2, by2, tilt_k, ss,
            spec.internal_caustic, -spec.caustic_offset_x, spec.reflection_strength,
        )
    elif spec.ood_mode != "empty_substrate":
        meridian = sessile_meridian(
            spec.theta_deg,
            bond=spec.bond,
            radius_px=spec.radius_px,
            asymmetry=spec.asymmetry,
        )
        left_xy, right_xy, apex_xy = _draw_drop_and_mirror(
            drop_cov_ss, mirror_cov_ss, caustic_ss, meridian, cx, base_y, tilt_k, ss,
            spec.internal_caustic, spec.caustic_offset_x, spec.reflection_strength,
        )
        truth.update({
            "theta_deg": float(meridian["theta_deg"]),
            "theta_left_deg": float(meridian["theta_left_deg"]),
            "theta_right_deg": float(meridian["theta_right_deg"]),
            "bond": float(meridian["bond"]),
            "radius_px": float(meridian["radius_px"]),
            "height_px": float(meridian["height_px"]),
            "left_contact": [left_xy[0], left_xy[1]],
            "right_contact": [right_xy[0], right_xy[1]],
            "apex": [apex_xy[0], apex_xy[1]],
        })

        n_mode = "blocks_contact" if spec.ood_mode == "needle_blocks_contact" else spec.needle_mode
        if spec.ood_mode == "pendant_plus_sessile":
            n_mode = "hover"
        n_poly = _needle_rect(
            apex_xy, left_xy, right_xy, meridian["height_px"],
            n_mode, spec.needle_width_px, spec.needle_offset_px, tilt_k, h,
        )
        if n_poly is not None:
            # Optional upper meniscus shoulder flare where inserted needle meets drop
            if n_mode == "inserted" and float(spec.meniscus_flare) > 0.0 and meridian["height_px"] > 18.0:
                ax_n, ay_n = apex_xy
                half_nw = max(2.5, 0.5 * float(spec.needle_width_px))
                flare_w = half_nw + float(spec.meniscus_flare) * min(0.32 * meridian["max_r_px"], 26.0)
                y_bot_n = float(n_poly[1][2])
                y_top_f = max(0.0, ay_n - float(spec.meniscus_flare) * min(0.28 * meridian["height_px"], 22.0))
                f_xs = np.array([ax_n - half_nw, ax_n + half_nw, ax_n + flare_w, ax_n - flare_w], dtype=float)
                f_ys = np.array([y_top_f, y_top_f, min(base_y - 0.35 * meridian["height_px"], y_bot_n), min(base_y - 0.35 * meridian["height_px"], y_bot_n)], dtype=float)
                cv2.fillPoly(drop_cov_ss, [_to_ss_poly(f_xs, f_ys, ss)], 1.0)
            cv2.fillPoly(needle_cov_ss, [_to_ss_poly(n_poly[0], n_poly[1], ss)], 1.0)
            truth["needle_mode"] = n_mode

            if spec.ood_mode == "pendant_plus_sessile":
                # Hanging pendant bulb strictly inside frame above the sessile apex;
                # shorten needle so it terminates at the top of the pendant bulb without bisecting it.
                tip_y = float(n_poly[1][2])
                avail_h = float(apex_xy[1]) - 8.0
                if avail_h >= 16.0:
                    max_ry = max(7.0, min(0.11 * h, 0.42 * avail_h))
                    p_ry = float(min(max_ry, max(8.0, float(spec.needle_width_px) * 1.35)))
                    p_rx = float(max(7.0, min(0.10 * w, p_ry * 0.85)))
                    p_cy = float(np.clip(max(tip_y + p_ry * 0.55, p_ry + 2.0), p_ry + 2.0, apex_xy[1] - p_ry - 6.0))
                    if (p_cy - p_ry >= 1.0) and (p_cy + p_ry <= apex_xy[1] - 4.0):
                        ang_p = np.linspace(0.0, 2.0 * math.pi, 40, endpoint=False)
                        px_p = apex_xy[0] + p_rx * np.cos(ang_p)
                        py_p = p_cy + p_ry * np.sin(ang_p)
                        cv2.fillPoly(drop_cov_ss, [_to_ss_poly(px_p, py_p, ss)], 1.0)
                        y_cut = max(0, int(round((p_cy - p_ry + 3.0) * ss)))
                        needle_cov_ss[y_cut:, :] = 0.0

    # Strictly keep drop above PHYSICAL substrate contact plane (never shifted by horizon_offset!)
    drop_cov_ss *= (1.0 - sub_above.astype(np.float32))
    caustic_ss *= drop_cov_ss

    # Compose image in supersampled space — strict Astra render order:
    # 1. Background -> 2. Optical substrate (independently blurred) + stage dust
    # -> 3. Mirror reflection (STRICTLY inside physical_sub) -> 4. Drop -> 5. Needle
    canvas_ss = np.full((hs, ws), bg_level, dtype=np.float32)

    gx, gy = float(spec.bg_gradient[0]), float(spec.bg_gradient[1])
    if gx != 0.0 or gy != 0.0:
        nx = (xs_1d / max(1.0, w - 1.0)) - 0.5
        ny = (ys_1d / max(1.0, h - 1.0)) - 0.5
        canvas_ss += (gx * nx + gy * ny).astype(np.float32)

    # 2. Optical substrate (with optional shallow-DOF blur & faint stage dust outside drop)
    if np.any(opt_sub_cov_ss > 0.0):
        opt_alpha = opt_sub_cov_ss
        if float(spec.sub_blur_sigma) > 0.0:
            sb = float(spec.sub_blur_sigma) * ss
            opt_alpha = cv2.GaussianBlur(opt_alpha, (0, 0), sb)
        canvas_ss = canvas_ss * (1.0 - opt_alpha) + sub_level * opt_alpha
        if spec.double_rim and thickness is not None and thickness > 10.0:
            rim = (dist_below > thickness - 5.0) & (dist_below < thickness - 2.0)
            rim_val = 240.0 if spec.polarity == "bright" else 15.0
            canvas_ss[rim] = rim_val

    if spec.stage_lip and abs(tilt_k) > 0.05:
        # Foreground stage lip protrusion on the higher side margin (image-only distractor)
        lip_w = float(rng.uniform(0.06 * w, 0.14 * w))
        lip_h = float(rng.uniform(3.0, max(5.0, 0.03 * h)))
        if tilt_k > 0:
            y_lip = float(base_b - lip_h)
            l_xs = np.array([0.0, lip_w, lip_w, 0.0], dtype=float)
            l_ys = np.array([y_lip, y_lip, y_lip + lip_h + 12.0, y_lip + lip_h + 12.0], dtype=float)
        else:
            y_lip = float(tilt_k * w + base_b - lip_h)
            l_xs = np.array([w - lip_w, w, w, w - lip_w], dtype=float)
            l_ys = np.array([y_lip, y_lip, y_lip + lip_h + 12.0, y_lip + lip_h + 12.0], dtype=float)
        lip_mask = np.zeros((hs, ws), dtype=np.float32)
        cv2.fillPoly(lip_mask, [_to_ss_poly(l_xs, l_ys, ss)], 1.0)
        lip_mask = cv2.GaussianBlur(lip_mask, (0, 0), 0.9 * ss) * (1.0 - drop_cov_ss)
        canvas_ss = canvas_ss * (1.0 - lip_mask) + sub_level * lip_mask

    if int(spec.stage_dust) > 0:
        # High-contrast out-of-focus dust/smudge blobs (incl. near-contact distractors; image only)
        dust_ss = np.zeros((hs, ws), dtype=np.float32)
        n_d = int(spec.stage_dust)
        for di in range(n_d):
            rx_d = float(rng.uniform(0.014 * w, 0.055 * w))
            ry_d = float(rng.uniform(2.0, max(3.5, 0.028 * h)))
            if di == 0 and truth.get("left_contact") is not None and float(rng.random()) < 0.65:
                side_xy = truth["left_contact"] if int(rng.integers(0, 2)) == 0 else truth["right_contact"]
                sgn_out = -1.0 if side_xy is truth["left_contact"] else 1.0
                dx_d = float(np.clip(float(side_xy[0]) + sgn_out * (rx_d + rng.uniform(0.02 * w, 0.12 * w)), 0.03 * w, 0.97 * w))
            else:
                dx_d = float(rng.uniform(0.04 * w, 0.96 * w))
            dy_d = float(tilt_k * dx_d + base_b - rng.uniform(0.0, 0.035 * h))
            cv2.ellipse(
                dust_ss,
                (int(round(dx_d * ss)), int(round(dy_d * ss))),
                (max(2, int(round(rx_d * ss))), max(2, int(round(ry_d * ss)))),
                0.0,
                0.0,
                360.0,
                float(rng.uniform(0.32, 0.72)),
                -1,
            )
        dust_ss = cv2.GaussianBlur(dust_ss, (0, 0), float(rng.uniform(1.2, 2.8)) * ss)
        dust_ss *= (1.0 - drop_cov_ss)
        # Ensure genuine visible contrast (>= 32 gray levels vs background)
        if spec.polarity == "dark":
            smudge_val = float(min(sub_level, bg_level - rng.uniform(45.0, 120.0)))
        else:
            smudge_val = float(max(sub_level, bg_level + rng.uniform(45.0, 120.0)))
        smudge_val = float(np.clip(smudge_val, 0.0, 255.0))
        canvas_ss = canvas_ss * (1.0 - dust_ss) + smudge_val * dust_ss

    # 3. Vertically fading mirror reflection strictly inside PHYSICAL substrate (dist_below >= 0)
    if spec.reflection_strength > 0.0 and np.any(mirror_cov_ss > 0.0) and np.any(sub_cov_ss > 0.0):
        fade_len = max(16.0, 0.55 * max(20.0, spec.radius_px))
        ref_blur_sigma = 1.6 * ss
        ref_k = max(3, int(round(3.0 * ref_blur_sigma)) | 1)
        ref_soft = cv2.GaussianBlur(mirror_cov_ss, (ref_k, ref_k), ref_blur_sigma)
        atten = np.exp(-np.maximum(dist_below, 0.0) / fade_len)
        alpha_ref = float(spec.reflection_strength) * ref_soft * atten * sub_cov_ss
        canvas_ss = canvas_ss * (1.0 - alpha_ref) + drop_level * alpha_ref

    # 4. Drop (and internal caustic highlight) composited ON TOP of optical substrate haze
    if np.any(drop_cov_ss > 0.0):
        canvas_ss = canvas_ss * (1.0 - drop_cov_ss) + drop_level * drop_cov_ss
        if spec.internal_caustic > 0.0:
            caustic_target = bg_level if spec.polarity == "dark" else sub_level
            delta_c = caustic_target - drop_level
            canvas_ss += np.clip(caustic_ss, 0.0, 1.0) * 0.65 * delta_c

    # 5. Needle (opaque silhouette slightly darker/brighter like drop)
    if np.any(needle_cov_ss > 0.0):
        needle_val = max(0.0, drop_level - 6.0) if spec.polarity == "dark" else min(255.0, drop_level + 6.0)
        canvas_ss = canvas_ss * (1.0 - needle_cov_ss) + needle_val * needle_cov_ss

    # Downsample to original resolution (box-area pixel integration)
    if ss > 1:
        img = cv2.resize(canvas_ss, (w, h), interpolation=cv2.INTER_AREA)
        opt_sub_cov = cv2.resize(opt_sub_cov_ss, (w, h), interpolation=cv2.INTER_AREA)
        drop_cov = cv2.resize(drop_cov_ss, (w, h), interpolation=cv2.INTER_AREA)
        needle_cov = cv2.resize(needle_cov_ss, (w, h), interpolation=cv2.INTER_AREA)
    else:
        img = canvas_ss
        opt_sub_cov = opt_sub_cov_ss
        drop_cov = drop_cov_ss
        needle_cov = needle_cov_ss

    # Build 4-class uint8 mask aligned with visible optical substrate, drop, and needle.
    mask = np.full((h, w), MASK_BACKGROUND, dtype=np.uint8)
    mask[opt_sub_cov >= 0.5] = MASK_SUBSTRATE
    mask[drop_cov >= 0.5] = MASK_DROP
    mask[needle_cov >= 0.5] = MASK_NEEDLE

    # Post-render geometric truth (Astra 1.2): labels follow RENDERED pixels, NEVER ood_mode intent!
    drop_bin = (mask == MASK_DROP).astype(np.uint8)
    needle_bin = (mask == MASK_NEEDLE).astype(np.uint8)
    nl_d, lab_d, st_d, _ = cv2.connectedComponentsWithStats(drop_bin, connectivity=8)
    if nl_d >= 2:
        order_d = sorted(((int(st_d[i, cv2.CC_STAT_AREA]), i) for i in range(1, nl_d)), reverse=True)
        main_area, main_id = order_d[0]
        has_drop = main_area >= 20
    else:
        order_d = []
        main_area, main_id = 0, -1
        has_drop = False

    if has_drop:
        main_cc = lab_d == main_id
        # Drop clipping checks ONLY main drop CC (substrate exiting bottom edge never clips drop!)
        drop_clipped = bool(
            np.any(main_cc[:, 0]) or np.any(main_cc[:, -1])
            or np.any(main_cc[0, :]) or np.any(main_cc[-1, :])
        )
        # Secondary real drop / visible hanging pendant (ignore thin 1-3px slivers)
        extra_drop = any(
            area >= 20 and int(st_d[cid, cv2.CC_STAT_WIDTH]) >= 4 and int(st_d[cid, cv2.CC_STAT_HEIGHT]) >= 4
            for area, cid in order_d[1:]
        )
    else:
        drop_clipped = False
        extra_drop = False

    contact_occluded = False
    if has_drop and (truth["left_contact"] is not None or truth["right_contact"] is not None):
        for key in ("left_contact", "right_contact"):
            pt = truth.get(key)
            if pt is None:
                contact_occluded = True
                break
            cx_i, cy_i = int(round(float(pt[0]))), int(round(float(pt[1])))
            if not (1 <= cx_i <= w - 2 and 1 <= cy_i <= h - 2):
                contact_occluded = True
                break
            if np.any(needle_bin[max(0, cy_i - 3) : min(h, cy_i + 4), max(0, cx_i - 3) : min(w, cx_i + 4)] > 0):
                contact_occluded = True
                break

    measurable = bool(has_drop and (not extra_drop) and (not drop_clipped) and (not contact_occluded))
    truth["has_drop"] = bool(has_drop)
    truth["extra_drop"] = bool(extra_drop)
    truth["drop_clipped"] = bool(drop_clipped)
    truth["contact_occluded"] = bool(contact_occluded)
    truth["measurable"] = measurable

    # Post-geometry optical imaging degradations
    if spec.vignette > 0.0:
        yy, xx = np.ogrid[:h, :w]
        rn2 = ((xx - 0.5 * w) / max(1.0, 0.5 * w)) ** 2 + ((yy - 0.5 * h) / max(1.0, 0.5 * h)) ** 2
        img *= np.clip(1.0 - float(spec.vignette) * 0.5 * rn2, 0.35, 1.0).astype(np.float32)

    if spec.psf_sigma > 0.0:
        img = cv2.GaussianBlur(img, (0, 0), float(spec.psf_sigma))

    if spec.motion_blur_len >= 3:
        kern = _motion_blur_kernel(spec.motion_blur_len, spec.motion_blur_angle_deg)
        img = cv2.filter2D(img, -1, kern, borderType=cv2.BORDER_REPLICATE)

    if spec.shot_noise > 0.0:
        sigma_shot = np.sqrt(np.maximum(img, 0.0)) * float(spec.shot_noise)
        img += rng.normal(0.0, 1.0, size=(h, w)).astype(np.float32) * sigma_shot

    if spec.noise_sigma > 0.0:
        img += rng.normal(0.0, float(spec.noise_sigma), size=(h, w)).astype(np.float32)

    img_u8 = np.clip(np.round(img), 0, 255).astype(np.uint8)

    if spec.jpeg_quality is not None:
        q_val = int(np.clip(spec.jpeg_quality, 35, 100))
        ok, buf = cv2.imencode(".jpg", img_u8, [cv2.IMWRITE_JPEG_QUALITY, q_val])
        if ok:
            decoded = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
            if decoded is not None:
                img_u8 = decoded

    return SimSample(image=img_u8, mask=mask, truth=truth)


# --------------------------------------------------------------------------- #
# Pendant wrapper
# --------------------------------------------------------------------------- #
def simulate_pendant(
    bond: float = 0.30,
    radius_px: float = 60.0,
    shape: tuple[int, int] = (320, 240),
    noise: float = 3.0,
    illumination: float = 0.0,
    psf_sigma: float = 0.0,
    vignette: float = 0.0,
    jpeg_quality: int | None = None,
    seed: int = 0,
) -> SimSample:
    """Wrap ``drop3d.synthesise_drop_image`` with optional optical degradations."""
    out = synthesise_drop_image(
        bond=bond,
        radius_px=radius_px,
        shape=shape,
        noise=noise,
        illumination=illumination,
        seed=seed,
    )
    img = np.asarray(out["image"], dtype=np.float32)
    h, w = img.shape[:2]

    if vignette > 0.0:
        yy, xx = np.ogrid[:h, :w]
        rn2 = ((xx - 0.5 * w) / max(1.0, 0.5 * w)) ** 2 + ((yy - 0.5 * h) / max(1.0, 0.5 * h)) ** 2
        img *= np.clip(1.0 - float(vignette) * 0.5 * rn2, 0.4, 1.0).astype(np.float32)

    if psf_sigma > 0.0:
        img = cv2.GaussianBlur(img, (0, 0), float(psf_sigma))

    img_u8 = np.clip(np.round(img), 0, 255).astype(np.uint8)
    if jpeg_quality is not None:
        q_val = int(np.clip(jpeg_quality, 35, 100))
        ok, buf = cv2.imencode(".jpg", img_u8, [cv2.IMWRITE_JPEG_QUALITY, q_val])
        if ok:
            decoded = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
            if decoded is not None:
                img_u8 = decoded

    # Approximate binary drop mask (dark pendant drop against bright backlight)
    thresh = 0.5 * (float(np.percentile(img_u8, 10)) + float(np.percentile(img_u8, 90)))
    mask = np.where(img_u8 < thresh, MASK_DROP, MASK_BACKGROUND).astype(np.uint8)

    apex_raw = out.get("apex")
    apex = [float(apex_raw[0]), float(apex_raw[1])] if apex_raw is not None else None
    return SimSample(
        image=img_u8,
        mask=mask,
        truth={
            "kind": "pendant",
            "seed": int(seed),
            "measurable": True,
            "bond": float(out["bond"]),
            "radius_px": float(out["radius_px"]),
            "apex": apex,
            "shape": [h, w],
            "noise": float(noise),
            "illumination": float(illumination),
            "psf_sigma": float(psf_sigma),
            "vignette": float(vignette),
            "jpeg_quality": jpeg_quality,
        },
    )


# --------------------------------------------------------------------------- #
# Tier sampling & dataset generation
# --------------------------------------------------------------------------- #
def _radius_for_angle(theta_deg: float, shape: tuple[int, int], rng: np.random.Generator) -> float:
    """Pick radius_px so shallow caps (< 35 deg) stay well resolved above noise."""
    h, w = shape
    if theta_deg < 35.0:
        r_lo, r_hi = 175.0, 225.0
    elif theta_deg < 60.0:
        r_lo, r_hi = 135.0, 175.0
    elif theta_deg <= 125.0:
        r_lo, r_hi = 100.0, 140.0
    else:
        r_lo, r_hi = 88.0, 122.0
    r = float(rng.uniform(r_lo, r_hi))
    # Ensure drop width stays safely within frame margins
    sin_max = 1.0 if theta_deg >= 90.0 else math.sin(math.radians(theta_deg))
    max_r_allowed = 0.30 * w / max(sin_max, 0.25)
    max_h_allowed = 0.56 * h / max(1.0 - math.cos(math.radians(theta_deg)), 0.08)
    return float(max(45.0, min(r, max_r_allowed, max_h_allowed)))


def sample_spec(
    tier: str,
    seed: int,
    theta_deg: float | None = None,
    shape: tuple[int, int] = (480, 640),
) -> SessileSpec:
    """Sample a deterministic ``SessileSpec`` from one of ``PRESETS``."""
    if tier not in PRESETS:
        raise ValueError(f"unknown tier {tier!r}; expected one of {tuple(PRESETS)}")
    cfg = PRESETS[tier]
    rng = np.random.default_rng(int(seed))
    h, w = int(shape[0]), int(shape[1])

    if theta_deg is None:
        theta = float(rng.uniform(22.0, 152.0))
    else:
        theta = float(theta_deg)

    bond_lo, bond_hi = cfg["bond_range"]
    bond = float(rng.uniform(bond_lo, bond_hi)) if bond_hi > bond_lo else float(bond_lo)
    asym_lo, asym_hi = cfg["asymmetry_range"]
    asym = float(rng.uniform(asym_lo, asym_hi)) if asym_hi > asym_lo else float(asym_lo)
    tilt_lo, tilt_hi = cfg["tilt_k_range"]
    tilt_k = float(rng.uniform(tilt_lo, tilt_hi))
    polarity = str(cfg["polarities"][int(rng.integers(0, len(cfg["polarities"])))])

    radius_px = _radius_for_angle(theta, (h, w), rng)

    # Keep apex cleanly below the top border for hydrophobic tall drops
    approx_h = radius_px * (1.0 - math.cos(math.radians(theta)))
    if tier == "clean":
        base_y = float(round(0.74 * h) + rng.uniform(-0.5, 0.5))
        cx = float(0.5 * w + rng.uniform(-0.5, 0.5))
    else:
        base_min = max(0.62 * h, approx_h + 0.12 * h)
        base_max = 0.84 * h
        base_y = float(rng.uniform(min(base_min, base_max), base_max))
        cx = float(0.5 * w + rng.uniform(-0.08 * w, 0.08 * w))

    ref_lo, ref_hi = cfg["reflection_range"]
    reflection = float(rng.uniform(ref_lo, ref_hi)) if ref_hi > ref_lo else float(ref_lo)
    caustic = float(rng.uniform(0.25, 0.78)) if float(rng.random()) < cfg["caustic_prob"] else 0.0

    finite_sub = float(rng.random()) < cfg["finite_thickness_prob"]
    thickness = float(rng.uniform(14.0, 75.0)) if finite_sub else None
    double_rim = bool(finite_sub and (float(rng.random()) < cfg["double_rim_prob"]))

    needle_modes = cfg["needle_modes"]
    needle_mode = str(needle_modes[int(rng.integers(0, len(needle_modes)))])
    needle_width = float(rng.uniform(10.0, 22.0))
    needle_offset = float(rng.uniform(-14.0, 14.0)) if needle_mode == "off_axis" else 0.0

    psf_lo, psf_hi = cfg["psf_sigma_range"]
    psf_sigma = float(rng.uniform(psf_lo, psf_hi))
    motion_len = int(rng.choice([3, 5, 7])) if float(rng.random()) < cfg["motion_blur_prob"] else 0
    motion_ang = float(rng.uniform(-25.0, 25.0))
    noise_lo, noise_hi = cfg["noise_sigma_range"]
    noise_sigma = float(rng.uniform(noise_lo, noise_hi))
    g_lo, g_hi = cfg["bg_grad_range"]
    bg_grad = (
        float(rng.uniform(g_lo, g_hi)),
        float(rng.uniform(g_lo, g_hi)),
    )
    vig_lo, vig_hi = cfg["vignette_range"]
    vignette = float(rng.uniform(vig_lo, vig_hi)) if vig_hi > vig_lo else float(vig_lo)
    jpeg_q = int(rng.integers(55, 93)) if float(rng.random()) < cfg["jpeg_prob"] else None

    ood_mode = "none"
    if tier == "ood":
        ood_mode = str(OOD_MODES[int(rng.integers(0, len(OOD_MODES)))])
        if ood_mode == "clipped_drop":
            cx = float(0.03 * w if int(rng.integers(0, 2)) == 0 else 0.97 * w)
        elif ood_mode == "needle_blocks_contact":
            needle_mode = "blocks_contact"
            needle_offset = -1.0 if int(rng.integers(0, 2)) == 0 else 1.0

    return SessileSpec(
        theta_deg=theta,
        bond=bond,
        radius_px=radius_px,
        asymmetry=asym,
        shape=(h, w),
        cx=cx,
        base_y=base_y,
        tilt_k=tilt_k,
        polarity=polarity,
        substrate_thickness=thickness,
        double_rim=double_rim,
        reflection_strength=reflection,
        internal_caustic=caustic,
        caustic_offset_x=float(rng.uniform(-0.18, 0.18)),
        bg_gradient=bg_grad,
        vignette=vignette,
        needle_mode=needle_mode,
        needle_width_px=needle_width,
        needle_offset_px=needle_offset,
        psf_sigma=psf_sigma,
        motion_blur_len=motion_len,
        motion_blur_angle_deg=motion_ang,
        noise_sigma=noise_sigma,
        shot_noise=0.04 if tier == "harsh" else 0.0,
        jpeg_quality=jpeg_q,
        supersample=4,
        ood_mode=ood_mode,
        tier=tier,
        seed=int(seed),
    )


def generate_dataset(
    out_dir: str | Path,
    n_samples: int,
    split: str = "train",
    seed: int = 0,
    tier_weights: dict[str, float] | None = None,
    save_masks: bool = True,
    shape: tuple[int, int] = (480, 640),
) -> Path:
    """Export a seed-disjoint synthetic sessile dataset with ``manifest.jsonl``."""
    if split not in SPLIT_SEED_OFFSETS:
        raise ValueError(f"split must be one of {tuple(SPLIT_SEED_OFFSETS)}, got {split!r}")
    if n_samples < 1:
        raise ValueError(f"n_samples must be >= 1, got {n_samples}")

    weights = tier_weights or {"clean": 0.15, "realistic": 0.40, "harsh": 0.20, "ood": 0.25}
    tiers = list(weights.keys())
    probs = np.asarray([float(weights[t]) for t in tiers], dtype=float)
    probs /= probs.sum()

    out_path = Path(out_dir)
    img_dir = out_path / "images"
    mask_dir = out_path / "masks"
    img_dir.mkdir(parents=True, exist_ok=True)
    if save_masks:
        mask_dir.mkdir(parents=True, exist_ok=True)

    base_seed = int(seed) + SPLIT_SEED_OFFSETS[split]
    chooser = np.random.default_rng(base_seed + 999_983)
    manifest_path = out_path / "manifest.jsonl"

    with manifest_path.open("w", encoding="utf-8") as fh:
        for idx in range(int(n_samples)):
            tier = str(tiers[int(chooser.choice(len(tiers), p=probs))])
            sample_seed = base_seed + idx * 97 + 13
            spec = sample_spec(tier=tier, seed=sample_seed, shape=shape)
            sample = simulate_sessile(spec)

            stem = f"{split}_{idx:06d}"
            img_rel = f"images/{stem}.png"
            cv2.imwrite(str(out_path / img_rel), sample.image)

            mask_rel = None
            if save_masks:
                mask_rel = f"masks/{stem}.png"
                cv2.imwrite(str(out_path / mask_rel), sample.mask)

            record = {
                "id": stem,
                "split": split,
                "image": img_rel,
                "mask": mask_rel,
                "seed": sample_seed,
                "tier": tier,
                "truth": sample.truth,
                "spec": asdict(spec),
            }
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    return manifest_path
